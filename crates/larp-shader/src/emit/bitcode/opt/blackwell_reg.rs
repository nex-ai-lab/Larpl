//! Automated Blackwell (`sm_120` / `GB202`) register-pressure & uniform-register
//! relief passes (`LARP_BLACKWELL_REG_OPT`).
//!
//! Combines four bit-exact (`0` ULP) SSA passes targeting the `1.5x-5.1x` RDNA 2
//! VGPR+SGPR -> Blackwell vector GPR inflation across the 2,527-shader corpus:
//!
//! 1. `sink_stage_inputs`: Sinks `dx.op.loadInput.*` (and their immediate
//!    `Bitcast`/`ZExt` casts) down to the dominator-tree LCA of their uses
//!    without entering deeper loops or moving across derivative/wave ops.
//! 2. `fuse_cbuffer_rows`: Decomposes row-aligned constant-buffer byte
//!    addresses into 16-byte-aligned base terms + constant offset, folds
//!    dynamic dword-lane extracts (`ubfe(2,2,at)` / `(at >> 2) & 3`) to
//!    constants, and CSEs dominated `dx.op.cbufferLoadLegacy.*` row loads.
//! 3. `relieve_pressure_remat`: Uses exact liveness peak analysis
//!    (`pressure::Pressure`) to rematerialize cheap 32-bit integer arithmetic
//!    across long intra-block live ranges (`split_integer_lifetime`) without
//!    extending any operand's lifetime, plus high-pressure host-CBV remat.
//! 4. `promote_uniform_registers`: On high-pressure shaders (`peak >= 80` GPRs),
//!    inserts canonical `dx.op.waveReadLaneFirst.{i32,f32}` at proven
//!    wave-uniform (`UniformAnalysis`) non-CBV load / uniform-PHI boundaries
//!    feeding divergent or cross-block consumers so NVVM promotes those chains
//!    into Blackwell's 64 hardware Uniform Registers (`UR0..UR63`) instead of
//!    burning per-lane vector GPRs (capped at 24 promotions per shader).

use crate::det::{HashMap, HashSet};

use super::pressure::{HALF_REG, Pressure};
use super::*;

/// Hardware-verified per-shader Blackwell `sm_120` optimization profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlackwellRegProfile {
    Stock,
    NoUr,
    I32Ur,
    F32I32Ur,
    UrOnly,
    SinkRematHigh,
    F32UrAggr,
    UrRematCombo,
}

impl BlackwellRegProfile {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::NoUr => "no-ur",
            Self::I32Ur => "i32-ur",
            Self::F32I32Ur => "f32-i32-ur",
            Self::UrOnly => "ur-only",
            Self::SinkRematHigh => "sink-remat-high",
            Self::F32UrAggr => "f32-ur-aggr",
            Self::UrRematCombo => "ur-remat-combo",
        }
    }

    pub(crate) fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stock" | "off" | "0" => Some(Self::Stock),
            "no-ur" | "no_ur" | "nour" => Some(Self::NoUr),
            "i32-ur" | "i32_ur" | "i32ur" | "all" => Some(Self::I32Ur),
            "f32-i32-ur" | "f32_i32_ur" | "f32i32ur" | "v1" => Some(Self::F32I32Ur),
            "ur-only" | "ur_only" | "ur" => Some(Self::UrOnly),
            "sink-remat-high" | "sink_remat_high" => Some(Self::SinkRematHigh),
            "f32-ur-aggr" | "f32_ur_aggr" => Some(Self::F32UrAggr),
            "ur-remat-combo" | "ur_remat_combo" => Some(Self::UrRematCombo),
            _ => None,
        }
    }

    pub(crate) const fn config(self) -> BlackwellRegConfig {
        match self {
            Self::Stock => BlackwellRegConfig::OFF,
            Self::NoUr => BlackwellRegConfig {
                sink_inputs: true,
                sink_deep: false,
                fuse_cbv: true,
                remat: true,
                remat_high: false,
                ur_promote: false,
                ur_allow_f32: false,
                ur_aggr: false,
                ur_cap: 0,
                auto_table: false,
            },
            Self::I32Ur => BlackwellRegConfig {
                sink_inputs: true,
                sink_deep: false,
                fuse_cbv: true,
                remat: true,
                remat_high: false,
                ur_promote: true,
                ur_allow_f32: false,
                ur_aggr: false,
                ur_cap: UR_MAX_PROMOTIONS_I32,
                auto_table: false,
            },
            Self::F32I32Ur => BlackwellRegConfig {
                sink_inputs: true,
                sink_deep: false,
                fuse_cbv: true,
                remat: true,
                remat_high: false,
                ur_promote: true,
                ur_allow_f32: true,
                ur_aggr: false,
                ur_cap: UR_MAX_PROMOTIONS_F32_I32,
                auto_table: false,
            },
            Self::UrOnly => BlackwellRegConfig {
                sink_inputs: false,
                sink_deep: false,
                fuse_cbv: false,
                remat: false,
                remat_high: false,
                ur_promote: true,
                ur_allow_f32: true,
                ur_aggr: false,
                ur_cap: UR_MAX_PROMOTIONS_F32_I32,
                auto_table: false,
            },
            Self::SinkRematHigh => BlackwellRegConfig {
                sink_inputs: true,
                sink_deep: true,
                fuse_cbv: true,
                remat: true,
                remat_high: true,
                ur_promote: false,
                ur_allow_f32: false,
                ur_aggr: false,
                ur_cap: 0,
                auto_table: false,
            },
            Self::F32UrAggr => BlackwellRegConfig {
                sink_inputs: false,
                sink_deep: false,
                fuse_cbv: false,
                remat: false,
                remat_high: false,
                ur_promote: true,
                ur_allow_f32: true,
                ur_aggr: true,
                ur_cap: UR_MAX_PROMOTIONS_AGGR,
                auto_table: false,
            },
            Self::UrRematCombo => BlackwellRegConfig {
                sink_inputs: true,
                sink_deep: true,
                fuse_cbv: true,
                remat: true,
                remat_high: true,
                ur_promote: true,
                ur_allow_f32: true,
                ur_aggr: true,
                ur_cap: UR_MAX_PROMOTIONS_AGGR,
                auto_table: false,
            },
        }
    }
}

/// Hardware-verified Blackwell `sm_120` (RTX PRO 6000 / `GB202`, driver `595.97`,
/// `nv-sass-runner.exe` + `dxv` PASS) per-shader profile table consulted by
/// `LARP_BLACKWELL_REG_OPT=auto` (and `=1`).
///
/// Strictly sorted by ascending 64-bit shader hash (`by_hash::hash`). Unlisted
/// shaders stay at [`BlackwellRegProfile::Stock`] (0 byte diff, 0 regression).
pub(crate) const BLACKWELL_CLIFF_TABLE: &[(u64, BlackwellRegProfile)] = include!("blackwell_cliff_table.rs");

struct OverrideCliffTable {
    entries: Vec<(u64, BlackwellRegProfile)>,
    digest: [u8; 32],
}

impl OverrideCliffTable {
    fn from_entries(mut entries: Vec<(u64, BlackwellRegProfile)>) -> Self {
        entries.sort_by_key(|&(h, _)| h);
        let mut dedup: Vec<(u64, BlackwellRegProfile)> = Vec::with_capacity(entries.len());
        for (h, prof) in entries {
            if let Some(last) = dedup.last_mut()
                && last.0 == h
            {
                last.1 = prof;
            } else {
                dedup.push((h, prof));
            }
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"larp-blackwell-reg-table-v1");
        for &(h, prof) in &dedup {
            hasher.update(&h.to_le_bytes());
            hasher.update(prof.as_str().as_bytes());
            hasher.update(&[0]);
        }
        Self {
            entries: dedup,
            digest: *hasher.finalize().as_bytes(),
        }
    }

    fn parse_tsv(text: &str) -> Self {
        let mut entries = Vec::new();
        for raw_line in text.trim_start_matches('\u{feff}').lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let (Some(h_str), Some(p_str)) = (parts.next(), parts.next()) else {
                continue;
            };
            let hex = h_str
                .strip_prefix("0x")
                .or_else(|| h_str.strip_prefix("0X"))
                .unwrap_or(h_str)
                .replace('_', "");
            let Ok(hash) = u64::from_str_radix(&hex, 16) else {
                continue;
            };
            let Some(prof) = BlackwellRegProfile::parse_name(p_str) else {
                continue;
            };
            entries.push((hash, prof));
        }
        Self::from_entries(entries)
    }

    fn lookup(&self, hash: u64) -> BlackwellRegProfile {
        match self.entries.binary_search_by_key(&hash, |&(h, _)| h) {
            Ok(idx) => self.entries[idx].1,
            Err(_) => BlackwellRegProfile::Stock,
        }
    }
}

thread_local! {
    static BLACKWELL_REG_TABLE_TLS: std::cell::RefCell<Option<std::sync::Arc<OverrideCliffTable>>> =
        const { std::cell::RefCell::new(None) };
}

fn env_override_cliff_table() -> Option<&'static OverrideCliffTable> {
    static TABLE: std::sync::OnceLock<Option<OverrideCliffTable>> = std::sync::OnceLock::new();
    TABLE
        .get_or_init(|| {
            let path = std::env::var_os("LARP_BLACKWELL_REG_TABLE")?;
            if path.is_empty() {
                return None;
            }
            let text = std::fs::read_to_string(&path).ok()?;
            Some(OverrideCliffTable::parse_tsv(&text))
        })
        .as_ref()
}

/// Digest of the active `LARP_BLACKWELL_REG_TABLE=<path.tsv>` runtime override
/// (or thread-local test override), or `None` when using the compiled-in table.
pub fn blackwell_reg_table_digest() -> Option<[u8; 32]> {
    if let Some(d) = BLACKWELL_REG_TABLE_TLS.with(|c| c.borrow().as_ref().map(|t| t.digest)) {
        return Some(d);
    }
    env_override_cliff_table().map(|t| t.digest)
}

/// Scoped runtime override of the `LARP_BLACKWELL_REG_TABLE` lookup table for tests.
pub fn with_blackwell_reg_table<R>(tsv: Option<&str>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<std::sync::Arc<OverrideCliffTable>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            BLACKWELL_REG_TABLE_TLS.with(|c| {
                *c.borrow_mut() = self.0.take();
            });
        }
    }
    let next = tsv.map(|s| std::sync::Arc::new(OverrideCliffTable::parse_tsv(s)));
    let prev = BLACKWELL_REG_TABLE_TLS.with(|c| std::mem::replace(&mut *c.borrow_mut(), next));
    let _guard = Guard(prev);
    f()
}

#[inline]
pub(crate) fn lookup_cliff_profile(hash: u64) -> BlackwellRegProfile {
    if let Some(prof) = BLACKWELL_REG_TABLE_TLS.with(|c| c.borrow().as_ref().map(|t| t.lookup(hash)))
    {
        return prof;
    }
    if let Some(table) = env_override_cliff_table() {
        return table.lookup(hash);
    }
    match BLACKWELL_CLIFF_TABLE.binary_search_by_key(&hash, |&(h, _)| h) {
        Ok(idx) => BLACKWELL_CLIFF_TABLE[idx].1,
        Err(_) => BlackwellRegProfile::Stock,
    }
}

/// Returns `(hash, profile_name)` pairs for every entry in [`BLACKWELL_CLIFF_TABLE`].
pub fn blackwell_cliff_table_entries() -> Vec<(u64, &'static str)> {
    BLACKWELL_CLIFF_TABLE
        .iter()
        .map(|&(h, prof)| (h, prof.as_str()))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct BlackwellRegConfig {
    pub sink_inputs: bool,
    pub sink_deep: bool,
    pub fuse_cbv: bool,
    pub remat: bool,
    pub remat_high: bool,
    pub ur_promote: bool,
    pub ur_allow_f32: bool,
    pub ur_aggr: bool,
    pub ur_cap: usize,
    pub auto_table: bool,
}

impl BlackwellRegConfig {
    pub(crate) const OFF: Self = Self {
        sink_inputs: false,
        sink_deep: false,
        fuse_cbv: false,
        remat: false,
        remat_high: false,
        ur_promote: false,
        ur_allow_f32: false,
        ur_aggr: false,
        ur_cap: 0,
        auto_table: false,
    };

    pub(crate) const AUTO: Self = Self {
        sink_inputs: false,
        sink_deep: false,
        fuse_cbv: false,
        remat: false,
        remat_high: false,
        ur_promote: false,
        ur_allow_f32: false,
        ur_aggr: false,
        ur_cap: 0,
        auto_table: true,
    };

    pub(crate) const fn any(self) -> bool {
        self.sink_inputs || self.sink_deep || self.fuse_cbv || self.remat || self.ur_promote
    }

    pub(crate) fn resolve_for_hash(self, hash: u64) -> Self {
        if self.auto_table {
            return lookup_cliff_profile(hash).config();
        }
        self
    }

    pub(crate) fn parse(raw: Option<&str>) -> Self {
        let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::AUTO;
        };
        let lower = val.to_ascii_lowercase();
        match lower.as_str() {
            "0" | "off" | "false" | "no" | "stock" => Self::OFF,
            "auto" | "1" | "on" | "true" | "yes" => Self::AUTO,
            _ => {
                if let Some(prof) = BlackwellRegProfile::parse_name(&lower) {
                    return prof.config();
                }
                let mut cfg = Self::OFF;
                for tok in lower.split(',') {
                    match tok.trim() {
                        "auto" | "1" => return Self::AUTO,
                        "stock" | "off" | "0" => return Self::OFF,
                        "sink" | "sink_inputs" => cfg.sink_inputs = true,
                        "deep" | "sink_deep" | "sink-deep" => {
                            cfg.sink_inputs = true;
                            cfg.sink_deep = true;
                        }
                        "cbv" | "fuse_cbv" => cfg.fuse_cbv = true,
                        "remat" => cfg.remat = true,
                        "remat-high" | "remat_high" => {
                            cfg.remat = true;
                            cfg.remat_high = true;
                        }
                        "ur" | "ur_promote" => {
                            cfg.ur_promote = true;
                            if cfg.ur_cap == 0 {
                                cfg.ur_cap = UR_MAX_PROMOTIONS_I32;
                            }
                        }
                        "f32" | "ur_f32" => {
                            cfg.ur_promote = true;
                            cfg.ur_allow_f32 = true;
                            cfg.ur_cap = cfg.ur_cap.max(UR_MAX_PROMOTIONS_F32_I32);
                        }
                        "ur-aggr" | "ur_aggr" => {
                            cfg.ur_promote = true;
                            cfg.ur_allow_f32 = true;
                            cfg.ur_aggr = true;
                            cfg.ur_cap = UR_MAX_PROMOTIONS_AGGR;
                        }
                        other => {
                            if let Some(prof) = BlackwellRegProfile::parse_name(other) {
                                return prof.config();
                            }
                        }
                    }
                }
                cfg
            }
        }
    }
}

const UR_PEAK_THRESHOLD_I32: usize = 100 * HALF_REG;
const UR_MESH_PEAK_THRESHOLD_I32: usize = 72 * HALF_REG;
const UR_PEAK_THRESHOLD_F32: usize = 80 * HALF_REG;
const UR_MESH_PEAK_THRESHOLD_F32: usize = 64 * HALF_REG;
const UR_PEAK_THRESHOLD_AGGR: usize = 56 * HALF_REG;
const UR_MESH_PEAK_THRESHOLD_AGGR: usize = 48 * HALF_REG;
const UR_MAX_PROMOTIONS_I32: usize = 16;
const UR_MAX_PROMOTIONS_F32_I32: usize = 48;
const UR_MAX_PROMOTIONS_AGGR: usize = 60;
const CBV_REMAT_HIGH_THRESHOLD: usize = 56 * HALF_REG;

impl Module {
    /// Returns true if the instruction is provably a multiple of `2^bits`.
    fn bw_low_bits_zero(&self, v: V, bits: u32, depth: u32) -> bool {
        if bits == 0 {
            return true;
        }
        if let Some((_, k)) = self.int_k(v) {
            return (k & ((1u64 << bits) - 1)) == 0;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(id) = v else {
            return false;
        };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, by, _) => self
                .int_k(by)
                .is_some_and(|(_, s)| s >= u64::from(bits) && s < 32),
            Op::Bin(Bin::And, a, b, _) => {
                self.bw_low_bits_zero(a, bits, depth - 1)
                    || self.bw_low_bits_zero(b, bits, depth - 1)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b, _) => {
                self.bw_low_bits_zero(a, bits, depth - 1)
                    && self.bw_low_bits_zero(b, bits, depth - 1)
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                self.bw_low_bits_zero(a, bits, depth - 1)
                    || self.bw_low_bits_zero(b, bits, depth - 1)
            }
            Op::Select(_, t, f) => {
                self.bw_low_bits_zero(t, bits, depth - 1)
                    && self.bw_low_bits_zero(f, bits, depth - 1)
            }
            _ => false,
        }
    }

    fn bw_split_wrapping_sum(&self, v: V, depth: u32, terms: &mut Vec<V>, offset: &mut u32) {
        if let Some((32, k)) = self.int_k(v) {
            *offset = offset.wrapping_add(k as u32);
            return;
        }
        if depth > 0
            && let V::Inst(id) = v
        {
            match self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b, _) => {
                    self.bw_split_wrapping_sum(a, depth - 1, terms, offset);
                    self.bw_split_wrapping_sum(b, depth - 1, terms, offset);
                    return;
                }
                Op::Bin(Bin::Or, a, b, _) => {
                    if let Some((32, k)) = self.int_k(b)
                        && k != 0
                        && k < 16
                        && self.bw_low_bits_zero(a, 4, depth - 1)
                    {
                        *offset = offset.wrapping_add(k as u32);
                        self.bw_split_wrapping_sum(a, depth - 1, terms, offset);
                        return;
                    }
                    if let Some((32, k)) = self.int_k(a)
                        && k != 0
                        && k < 16
                        && self.bw_low_bits_zero(b, 4, depth - 1)
                    {
                        *offset = offset.wrapping_add(k as u32);
                        self.bw_split_wrapping_sum(b, depth - 1, terms, offset);
                        return;
                    }
                }
                _ => {}
            }
        }
        terms.push(v);
    }

    fn bw_row_aligned_address(&self, at: V) -> Option<(Vec<V>, u32)> {
        let mut terms = Vec::new();
        let mut offset = 0u32;
        self.bw_split_wrapping_sum(at, 6, &mut terms, &mut offset);
        if terms.is_empty() || !terms.iter().all(|&t| self.bw_low_bits_zero(t, 4, 6)) {
            return None;
        }
        terms.sort_unstable();
        Some((terms, offset))
    }

    /// Pass 2: Fuses row-aligned `dx.op.cbufferLoadLegacy.*` loads across
    /// dominated blocks and folds constant dword-lane extracts (`ubfe(2,2,at)` /
    /// `(at >> 2) & 3`).
    pub(super) fn fuse_cbuffer_rows(&mut self, cross_block: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let is_row_read: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.cbufferLoadLegacy."))
            .collect();
        if !is_row_read.iter().any(|&r| r) {
            return false;
        }
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut seen: HashMap<(u32, V, Vec<V>, u32), Vec<(u32, usize)>> = HashMap::default();
        let mut dwords: Vec<(u32, u32)> = Vec::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                match &self.insts[i as usize].op {
                    Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.tertiary.i32" => {
                        if let &[opcode, width, by, at] = args.as_slice()
                            && self.int_k(opcode) == Some((32, 52))
                            && self.int_k(width) == Some((32, 2))
                            && self.int_k(by) == Some((32, 2))
                            && let Some((_, offset)) = self.bw_row_aligned_address(at)
                        {
                            dwords.push((i, (offset >> 2) & 3));
                        }
                    }
                    Op::Call(f, args) if is_row_read[*f as usize] => {
                        let &[_, handle, row] = args.as_slice() else {
                            continue;
                        };
                        let at = match row {
                            V::Inst(rid) => match &self.insts[rid as usize].op {
                                &Op::Bin(Bin::LShr, at, by, _)
                                    if self.int_k(by) == Some((32, 4)) =>
                                {
                                    at
                                }
                                Op::Call(g, a)
                                    if self.funcs[*g as usize].name == "dx.op.tertiary.i32"
                                        && a.len() == 4
                                        && self.int_k(a[0]) == Some((32, 52))
                                        && self.int_k(a[1]) == Some((32, 28))
                                        && self.int_k(a[2]) == Some((32, 4)) =>
                                {
                                    a[3]
                                }
                                _ => continue,
                            },
                            _ => continue,
                        };
                        let Some((terms, offset)) = self.bw_row_aligned_address(at) else {
                            continue;
                        };
                        let reads = seen.entry((*f, handle, terms, offset >> 4)).or_default();
                        let earlier = reads.iter().find(|&&(_, at_b)| {
                            at_b == b || (cross_block && Self::dominates(&tree.idom, at_b, b))
                        });
                        match earlier {
                            Some(&(first, _)) => repl[i as usize] = Some(V::Inst(first)),
                            None => reads.push((i, b)),
                        }
                    }
                    &Op::Bin(Bin::And, x, y, _) => {
                        let (shifted, mask) =
                            if self.int_k(y).is_some() { (x, y) } else { (y, x) };
                        if self.int_k(mask) != Some((32, 3)) {
                            continue;
                        }
                        let V::Inst(sid) = shifted else { continue };
                        let Op::Bin(Bin::LShr, at, by, _) = self.insts[sid as usize].op else {
                            continue;
                        };
                        if self.int_k(by) != Some((32, 2)) {
                            continue;
                        }
                        if let Some((_, offset)) = self.bw_row_aligned_address(at) {
                            dwords.push((i, (offset >> 2) & 3));
                        }
                    }
                    _ => {}
                }
            }
        }
        for (i, dword) in dwords {
            repl[i as usize] = Some(self.i32(dword));
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.apply_replacements(&repl);
        true
    }

    fn apply_replacements(&mut self, repl: &[Option<V>]) {
        let resolve_v = |mut v: V| -> V {
            let mut hops = 0;
            while let V::Inst(id) = v {
                if hops >= 32 {
                    break;
                }
                if let Some(next) = repl.get(id as usize).and_then(|r| *r) {
                    v = next;
                    hops += 1;
                } else {
                    break;
                }
            }
            v
        };
        for blk in &mut self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[id as usize].op, |v| resolve_v(v));
            }
            if let Some(Term::CondBr(ref mut c, _, _)) = blk.term {
                *c = resolve_v(*c);
            }
        }
    }

    fn bw_loop_depths(&self, tree: &Tree) -> Vec<u32> {
        let nb = self.blocks.len();
        let mut depth = vec![0u32; nb];
        let mut preds = vec![Vec::new(); nb];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !Self::dominates(&tree.idom, s, b) {
                    continue;
                }
                let mut in_loop = vec![false; nb];
                in_loop[s] = true;
                let mut work = Vec::new();
                if !in_loop[b] {
                    in_loop[b] = true;
                    work.push(b);
                }
                while let Some(cur) = work.pop() {
                    for &p in &preds[cur] {
                        if !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                for (blk, &inside) in in_loop.iter().enumerate() {
                    if inside {
                        depth[blk] += 1;
                    }
                }
            }
        }
        depth
    }

    fn bw_lane_local_use(&self, id: u32) -> bool {
        match &self.insts[id as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                name.starts_with("dx.op.storeOutput.")
                    || name.starts_with("dx.op.unary.")
                    || name.starts_with("dx.op.binary.")
                    || name.starts_with("dx.op.tertiary.")
                    || name.starts_with("dx.op.dot")
                    || name.starts_with("dx.op.isSpecialFloat.")
                    || name.starts_with("dx.op.saturate.")
                    || name.starts_with("dx.op.makeDouble.")
                    || name.starts_with("dx.op.splitDouble.")
            }
            _ => false,
        }
    }

    /// Pass 1: Sinks `dx.op.loadInput.*` (and their immediate `Bitcast`/`ZExt`
    /// casts) down to the LCA of their uses without entering deeper loops or
    /// crossing derivative/wave/memory uses.
    pub(super) fn sink_stage_inputs(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let is_input: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.loadInput."))
            .collect();
        if !is_input.iter().any(|&r| r) {
            return false;
        }
        let tree = self.dominator_tree();
        let loop_depth = self.bw_loop_depths(&tree);
        let reached = |b: usize| b == 0 || tree.idom.get(b).is_some_and(|&d| d != usize::MAX);
        let mut any_changed = false;
        for round in 0..2 {
            let ni = self.insts.len();
            let input_call = |m: &Self, v: V| {
                matches!(v, V::Inst(u) if matches!(m.insts[u as usize].op, Op::Call(f, _) if is_input[f as usize]))
            };
            let movable = |m: &Self, id: u32| match &m.insts[id as usize].op {
                Op::Call(f, args) => {
                    round == 1
                        && is_input[*f as usize]
                        && args.iter().all(|v| matches!(v, V::Const(_)))
                }
                &Op::Cast(Cast::Bitcast | Cast::ZExt, src) => round == 0 && input_call(m, src),
                _ => false,
            };
            let mut lca = vec![usize::MAX; ni];
            let mut pinned = vec![false; ni];
            let add_use = |lca: &mut [usize], v: V, at: usize| {
                if let V::Inst(u) = v {
                    let cur = lca[u as usize];
                    lca[u as usize] = if cur == usize::MAX {
                        at
                    } else {
                        let mut x = cur;
                        while x != at && !Self::dominates(&tree.idom, x, at) {
                            let next = tree.idom[x];
                            if next == usize::MAX || next == x {
                                break;
                            }
                            x = next;
                        }
                        x
                    };
                }
            };
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(v, from) in incoming {
                            if reached(from) {
                                add_use(&mut lca, v, from);
                            } else if let V::Inst(u) = v {
                                pinned[u as usize] = true;
                            }
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    let local = self.bw_lane_local_use(id);
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        add_use(&mut lca, v, b);
                        if !local
                            && let V::Inst(u) = v
                        {
                            pinned[u as usize] = true;
                        }
                    });
                }
                if let Some(Term::CondBr(v, _, _)) = self.blocks[b].term {
                    add_use(&mut lca, v, b);
                }
            }
            for (b, blk) in self.blocks.iter().enumerate() {
                if reached(b) {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            pinned[u as usize] = true;
                        }
                    });
                }
            }
            let mut moved = vec![false; ni];
            let mut prefix: Vec<Vec<u32>> = vec![Vec::new(); self.blocks.len()];
            let mut round_changed = false;
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    if pinned[id as usize] || lca[id as usize] == usize::MAX || !movable(self, id) {
                        continue;
                    }
                    let mut dst = lca[id as usize];
                    while dst != b && loop_depth[dst] > loop_depth[b] {
                        dst = tree.idom[dst];
                    }
                    if dst == b || !Self::dominates(&tree.idom, b, dst) {
                        continue;
                    }
                    moved[id as usize] = true;
                    prefix[dst].push(id);
                    round_changed = true;
                }
            }
            if !round_changed {
                continue;
            }
            any_changed = true;
            for &b in &tree.order {
                let mut body = std::mem::take(&mut prefix[b]);
                for id in self.blocks[b].body.drain(..) {
                    if !moved[id as usize] {
                        body.push(id);
                    }
                }
                self.blocks[b].body = body;
            }
        }
        any_changed
    }

    fn bw_cheap_remat(&self, id: u32, high: bool) -> bool {
        let inst = &self.insts[id as usize];
        match inst.op {
            Op::Bin(
                Bin::Add
                | Bin::Sub
                | Bin::Or
                | Bin::And
                | Bin::Xor
                | Bin::Shl
                | Bin::LShr
                | Bin::AShr,
                a,
                b,
                _,
            ) => {
                self.int_bits(inst.ty) == Some(32)
                    || (high
                        && matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                        && (!matches!(a, V::Inst(_)) || !matches!(b, V::Inst(_))))
            }
            Op::Bin(Bin::Mul, a, b, _) if high => {
                matches!(self.types[inst.ty.0 as usize], TypeDef::Int(32) | TypeDef::Float)
                    && (!matches!(a, V::Inst(_)) || !matches!(b, V::Inst(_)))
            }
            Op::Cmp(_, a, _) => self.int_bits(self.type_of(a)) == Some(32),
            Op::Cast(Cast::Trunc | Cast::ZExt | Cast::SExt | Cast::Bitcast, _) if high => true,
            _ => false,
        }
    }

    fn bw_split_integer_lifetime(
        &mut self,
        b: usize,
        min_gap: usize,
        high: bool,
        live_out: &HashSet<u32>,
    ) -> bool {
        let body = std::mem::take(&mut self.blocks[b].body);
        let mut last: HashMap<V, usize> = HashMap::default();
        let mut def_in_block: HashSet<u32> = HashSet::default();
        for (pos, &id) in body.iter().enumerate() {
            def_in_block.insert(id);
            for_each_operand(&self.insts[id as usize].op, |v| {
                last.insert(v, pos);
            });
        }
        let mut pinned: HashSet<V> = HashSet::default();
        let mut previous: HashMap<V, usize> = HashMap::default();
        let mut out = Vec::with_capacity(body.len());
        let mut changed = false;

        for (pos, id) in body.into_iter().enumerate() {
            let mut operands = Vec::new();
            for_each_operand(&self.insts[id as usize].op, |v| {
                if matches!(v, V::Inst(_)) && !operands.contains(&v) {
                    operands.push(v);
                }
            });
            for v in operands {
                let V::Inst(src) = v else { continue };
                let Some(prev) = previous.insert(v, pos) else {
                    continue;
                };
                if pos - prev < min_gap
                    || last.get(&v).copied() != Some(pos)
                    || live_out.contains(&src)
                    || pinned.contains(&v)
                    || !def_in_block.contains(&src)
                    || !self.bw_cheap_remat(src, high)
                {
                    continue;
                }
                let mut operands_still_live = true;
                let mut src_inputs = Vec::new();
                for_each_operand(&self.insts[src as usize].op, |input| {
                    if let V::Inst(in_id) = input {
                        let still_live = live_out.contains(&in_id)
                            || last.get(&input).is_some_and(|&end| end > pos);
                        operands_still_live &= still_live;
                        src_inputs.push(input);
                    }
                });
                if !operands_still_live {
                    continue;
                }
                for input in src_inputs {
                    pinned.insert(input);
                }
                let copy = self.insts.len() as u32;
                self.insts.push(self.insts[src as usize].clone());
                out.push(copy);
                map_operands(&mut self.insts[id as usize].op, |x| {
                    if x == v { V::Inst(copy) } else { x }
                });
                changed = true;
            }
            out.push(id);
        }
        self.blocks[b].body = out;
        changed
    }

    pub(super) fn relieve_pressure_remat_cfg(&mut self, high: bool) -> bool {
        let Some(pressure) = Pressure::new(self) else {
            return false;
        };
        let high_shader = pressure.peak >= 128 * HALF_REG;
        let threshold = if high {
            32 * HALF_REG
        } else if high_shader {
            48 * HALF_REG
        } else {
            64 * HALF_REG
        };
        let mut changed = false;
        for &b in &pressure.tree.order {
            if self.blocks[b].body.len() < 12 || pressure.peaks[b] < threshold {
                continue;
            }
            let mut live_out: HashSet<u32> = HashSet::default();
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                live_out.insert(c);
            }
            for &succ in successors(self.blocks[b].term).iter() {
                for &v in &pressure.live_in[succ] {
                    live_out.insert(v);
                }
                for &p in &self.blocks[succ].phis {
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(val, pred_b) in incoming {
                            if pred_b == b
                                && let V::Inst(u) = val
                            {
                                live_out.insert(u);
                            }
                        }
                    }
                }
            }
            let min_gap = if high {
                if pressure.peaks[b] >= 64 * HALF_REG { 8 } else { 12 }
            } else if pressure.peaks[b] >= 80 * HALF_REG {
                16
            } else {
                24
            };
            changed |= self.bw_split_integer_lifetime(b, min_gap, high, &live_out);
        }
        if high {
            if pressure.peak >= CBV_REMAT_HIGH_THRESHOLD {
                changed |= self.pass_w32_cbv_remat_threshold(CBV_REMAT_HIGH_THRESHOLD);
            }
        } else if pressure.peak >= 120 * HALF_REG {
            changed |= self.pass_w32_cbv_remat();
        }
        changed
    }

    /// Pass 4: Uniform-Register (`UR0..UR63`) provenance preservation on
    /// high-pressure shaders (`peak >= 80` GPRs).
    ///
    /// Emits canonical `dx.op.waveReadLaneFirst.{i32,f32}` at proven
    /// wave-uniform non-CBV load (`rawBufferLoad`/`bufferLoad`/`textureLoad`)
    /// or uniform-PHI boundaries that feed divergent or cross-block consumers,
    /// signaling NVVM to allocate Blackwell's 64 hardware Uniform Registers
    /// (`UR0..UR63`) instead of burning vector GPRs.
    pub(super) fn promote_uniform_registers(&mut self, ctx: &OptContext, cfg: BlackwellRegConfig) -> bool {
        // Pixel shaders incur helper-lane convergence guards around WaveReadLaneFirst
        // (measured +21% SASS / +16B spill on 48e74d16 sm_120); restrict to CS/MS.
        if self.blocks.is_empty() || (!ctx.is_compute && !ctx.is_mesh) || cfg.ur_cap == 0 {
            return false;
        }
        let Some(pressure) = Pressure::new(self) else {
            return false;
        };
        let ur_threshold = if cfg.ur_aggr {
            if ctx.is_mesh {
                UR_MESH_PEAK_THRESHOLD_AGGR
            } else {
                UR_PEAK_THRESHOLD_AGGR
            }
        } else {
            match (ctx.is_mesh, cfg.ur_allow_f32) {
                (true, true) => UR_MESH_PEAK_THRESHOLD_F32,
                (true, false) => UR_MESH_PEAK_THRESHOLD_I32,
                (false, true) => UR_PEAK_THRESHOLD_F32,
                (false, false) => UR_PEAK_THRESHOLD_I32,
            }
        };
        if pressure.peak < ur_threshold {
            return false;
        }
        let ua = self.uniform_analysis(Scope::of_context(ctx));
        if !ua.reducible() { return false; }
        let pc_gate = if ctx.pc_mode {
            let pc_ua = self.uniform_analysis(Scope::pc_bindless());
            let reached = self.reached();
            let module_has_writes =
                crate::emit::pc_uniform::module_has_uav_or_memory_writes(self, &reached);
            Some((pc_ua, module_has_writes))
        } else {
            None
        };
        let is_uniform_v = |v: V| ua.is_wave(v);

        // Identify candidate provenance: Extract from rawBufferLoad/bufferLoad/textureLoad,
        // or uniform Phi, of scalar i32/f32 type.
        let is_non_cbv_load_extract = |id: u32| -> bool {
            let mut cur = id;
            if let Op::Cast(Cast::Bitcast, V::Inst(inner)) = self.insts[cur as usize].op {
                cur = inner;
            }
            let Op::Extract(V::Inst(agg), _) = self.insts[cur as usize].op else {
                return false;
            };
            let Op::Call(f, _) = &self.insts[agg as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            name.starts_with("dx.op.rawBufferLoad.")
                || name.starts_with("dx.op.bufferLoad.")
                || name.starts_with("dx.op.textureLoad.")
        };

        // Score every uniform candidate by (cross_block_uses, divergent_uses, total_uses).
        let ni = self.insts.len();
        let mut cross_block = vec![0u32; ni];
        let mut divergent_uses = vec![0u32; ni];
        let mut total_uses = vec![0u32; ni];
        let mut already_promoted: HashSet<u32> = HashSet::default();

        for &b in &pressure.tree.order {
            for &id in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize]
                        .name
                        .starts_with("dx.op.waveReadLaneFirst.")
                    && let Some(&V::Inst(src)) = args.get(1)
                {
                    already_promoted.insert(src);
                    already_promoted.insert(id);
                }
                let user_divergent = ua.level(V::Inst(id)) == Level::Divergent;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        total_uses[u as usize] += 1;
                        if pressure.defs[u as usize] != b {
                            cross_block[u as usize] += 1;
                        }
                        if user_divergent {
                            divergent_uses[u as usize] += 1;
                        }
                    }
                });
            }
            for &p in &self.blocks[b].phis {
                if let Op::Phi(incoming) = &self.insts[p as usize].op {
                    let phi_div = ua.level(V::Inst(p)) == Level::Divergent;
                    for &(v, _) in incoming {
                        if let V::Inst(u) = v {
                            total_uses[u as usize] += 1;
                            if pressure.defs[u as usize] != b {
                                cross_block[u as usize] += 1;
                            }
                            if phi_div {
                                divergent_uses[u as usize] += 1;
                            }
                        }
                    }
                }
            }
        }

        // Collect candidates `(score, id, def_block, is_phi, is_f32)`.
        let mut cands: Vec<(u32, u32, usize, bool, bool)> = Vec::new();
        for &b in &pressure.tree.order {
            let _ = b;
            for (is_phi, &id) in self.blocks[b]
                .phis
                .iter()
                .map(|x| (true, x))
                .chain(self.blocks[b].body.iter().map(|x| (false, x)))
            {
                if already_promoted.contains(&id) || !is_uniform_v(V::Inst(id)) {
                    continue;
                }
                if let Some((ref pc_ua, module_has_writes)) = pc_gate
                    && !crate::emit::pc_uniform::is_pc_uniform_value(
                        self,
                        pc_ua,
                        module_has_writes,
                        b,
                        V::Inst(id),
                    )
                {
                    continue;
                }
                let ty = &self.types[self.insts[id as usize].ty.0 as usize];
                let is_f32 = match ty {
                    TypeDef::Int(32) => false,
                    TypeDef::Float if cfg.ur_allow_f32 => true,
                    _ => continue,
                };
                let is_primary = is_phi || is_non_cbv_load_extract(id);
                let is_aggr_expr = if !is_primary && cfg.ur_aggr {
                    match &self.insts[id as usize].op {
                        Op::Bin(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) => true,
                        Op::Call(f, _) => !self.funcs[*f as usize].name.starts_with("dx.op.wave"),
                        _ => false,
                    }
                } else {
                    false
                };
                if !is_primary && !is_aggr_expr {
                    continue;
                }
                let cb = cross_block[id as usize];
                let dv = divergent_uses[id as usize];
                let tot = total_uses[id as usize];
                let worthy = if is_aggr_expr {
                    cb >= 1 && dv >= 1
                } else if cfg.ur_aggr {
                    cb >= 1 || dv >= 1
                } else if is_phi {
                    dv >= 1 && tot >= 2
                } else if ctx.is_mesh {
                    cb >= 1 || dv >= 1
                } else {
                    (cb >= 1 && tot >= 2) || dv >= 2
                };
                if !worthy {
                    continue;
                }
                let prio_bonus = if cfg.ur_aggr && is_primary { 64 } else { 0 };
                let score = prio_bonus + cb * 4 + dv * 3 + tot;
                cands.push((score, id, b, is_phi, is_f32));
            }
        }
        if cands.is_empty() {
            return false;
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cands.truncate(cfg.ur_cap);

        let i32_ty = self.int(32);
        let f32_ty = self.float();
        let op118 = self.i32(118);
        let rlf_i32_ty = self.func_ty(i32_ty, vec![i32_ty, i32_ty]);
        let rlf_f32_ty = self.func_ty(f32_ty, vec![i32_ty, f32_ty]);
        let mut rlf_i32_fn = None;
        let mut rlf_f32_fn = None;

        // Emit `waveReadLaneFirst` right after each candidate definition and
        // redirect all downstream uses (except the new `waveReadLaneFirst` itself).
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len() + cands.len()];
        let mut new_calls: HashSet<u32> = HashSet::default();
        let mut insertions: HashMap<usize, Vec<(Option<u32>, u32)>> = HashMap::default();

        for &(_, src_id, def_b, is_phi, is_f32) in &cands {
            let (func_v, ret_ty) = if is_f32 {
                let f = *rlf_f32_fn.get_or_insert_with(|| {
                    if ctx.pc_mode {
                        self.ptr(rlf_f32_ty);
                    }
                    self.function(
                        "dx.op.waveReadLaneFirst.f32",
                        rlf_f32_ty,
                        Some(Attr::NoUnwind),
                        false,
                    )
                });
                (f, f32_ty)
            } else {
                let f = *rlf_i32_fn.get_or_insert_with(|| {
                    if ctx.pc_mode {
                        self.ptr(rlf_i32_ty);
                    }
                    self.function(
                        "dx.op.waveReadLaneFirst.i32",
                        rlf_i32_ty,
                        Some(Attr::NoUnwind),
                        false,
                    )
                });
                (f, i32_ty)
            };
            let V::Func(fid) = func_v else { continue };
            let rlf_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: ret_ty,
                op: Op::Call(fid, vec![op118, V::Inst(src_id)]),
            });
            new_calls.insert(rlf_id);
            repl[src_id as usize] = Some(V::Inst(rlf_id));
            insertions
                .entry(def_b)
                .or_default()
                .push((if is_phi { None } else { Some(src_id) }, rlf_id));
        }

        // Redirect existing uses (leaving each new `waveReadLaneFirst` reading `src_id`).
        for blk in &mut self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                if new_calls.contains(&id) {
                    continue;
                }
                map_operands(&mut self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && let Some(next) = repl[u as usize]
                    {
                        next
                    } else {
                        v
                    }
                });
            }
            if let Some(Term::CondBr(ref mut c, _, _)) = blk.term
                && let V::Inst(u) = *c
                && let Some(next) = repl[u as usize]
            {
                *c = next;
            }
        }

        // Splice new `waveReadLaneFirst` calls into their defining blocks
        // (at start of body for PHIs, immediately after `src_id` for body defs).
        for (b, items) in insertions {
            let mut phi_prefix = Vec::new();
            let mut after_def: HashMap<u32, Vec<u32>> = HashMap::default();
            for (after, rlf_id) in items {
                match after {
                    None => phi_prefix.push(rlf_id),
                    Some(src) => after_def.entry(src).or_default().push(rlf_id),
                }
            }
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + phi_prefix.len() + after_def.len());
            new_body.extend(phi_prefix);
            for id in old_body {
                new_body.push(id);
                if let Some(rlfs) = after_def.remove(&id) {
                    new_body.extend(rlfs);
                }
            }
            self.blocks[b].body = new_body;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_profiles_and_auto_resolution() {
        assert!(BlackwellRegConfig::parse(None).auto_table);
        assert!(!BlackwellRegConfig::parse(None).any());
        assert!(BlackwellRegConfig::parse(Some("")).auto_table);
        assert!(!BlackwellRegConfig::parse(Some("0")).any());
        assert!(!BlackwellRegConfig::parse(Some("0")).auto_table);
        assert!(!BlackwellRegConfig::parse(Some("off")).any());
        assert!(!BlackwellRegConfig::parse(Some("stock")).any());

        // `auto` and `1` resolve via BLACKWELL_CLIFF_TABLE; unlisted hashes stay Stock.
        for mode in ["auto", "1", "on", "true", "yes"] {
            let cfg = BlackwellRegConfig::parse(Some(mode));
            assert!(cfg.auto_table, "{mode} must enable auto_table");
            assert!(!cfg.resolve_for_hash(0xdead_beef_cafe_babe).any());
            for &(h, prof) in BLACKWELL_CLIFF_TABLE {
                assert_eq!(cfg.resolve_for_hash(h), prof.config());
            }
        }

        // Explicit blanket profiles resolve identically for any hash.
        assert_eq!(BlackwellRegConfig::parse(Some("no-ur")), BlackwellRegProfile::NoUr.config());
        assert_eq!(BlackwellRegConfig::parse(Some("i32-ur")), BlackwellRegProfile::I32Ur.config());
        assert_eq!(BlackwellRegConfig::parse(Some("all")), BlackwellRegProfile::I32Ur.config());
        assert_eq!(
            BlackwellRegConfig::parse(Some("f32-i32-ur")),
            BlackwellRegProfile::F32I32Ur.config()
        );
        assert_eq!(
            BlackwellRegConfig::parse(Some("ur-only")),
            BlackwellRegProfile::UrOnly.config()
        );
        assert_eq!(
            BlackwellRegConfig::parse(Some("sink-remat-high")),
            BlackwellRegProfile::SinkRematHigh.config()
        );
        assert_eq!(
            BlackwellRegConfig::parse(Some("f32-ur-aggr")),
            BlackwellRegProfile::F32UrAggr.config()
        );
        assert_eq!(
            BlackwellRegConfig::parse(Some("ur-remat-combo")),
            BlackwellRegProfile::UrRematCombo.config()
        );

        assert!(!BLACKWELL_CLIFF_TABLE.is_empty());
        for w in BLACKWELL_CLIFF_TABLE.windows(2) {
            assert!(w[0].0 < w[1].0, "unsorted table: {:016x} >= {:016x}", w[0].0, w[1].0);
        }
    }

    #[test]
    fn override_table_tsv_parsing_and_digest() {
        assert!(blackwell_reg_table_digest().is_none());
        let tsv_a = "# comment
0xdead_beef_0000_0001	sink-remat-high
deadbeef00000002 f32-ur-aggr
";
        let tsv_b = "deadbeef00000001	ur-remat-combo
deadbeef00000001	no-ur
";
        let (da, db) = with_blackwell_reg_table(Some(tsv_a), || {
            let d = blackwell_reg_table_digest().expect("digest set");
            assert_eq!(
                lookup_cliff_profile(0xdead_beef_0000_0001),
                BlackwellRegProfile::SinkRematHigh
            );
            assert_eq!(
                lookup_cliff_profile(0xdead_beef_0000_0002),
                BlackwellRegProfile::F32UrAggr
            );
            assert_eq!(
                lookup_cliff_profile(BLACKWELL_CLIFF_TABLE[0].0),
                BlackwellRegProfile::Stock
            );
            let d2 = with_blackwell_reg_table(Some(tsv_b), || {
                assert_eq!(
                    lookup_cliff_profile(0xdead_beef_0000_0001),
                    BlackwellRegProfile::NoUr
                );
                blackwell_reg_table_digest().expect("inner digest")
            });
            assert_eq!(
                lookup_cliff_profile(0xdead_beef_0000_0001),
                BlackwellRegProfile::SinkRematHigh
            );
            (d, d2)
        });
        assert_ne!(da, db);
        assert!(blackwell_reg_table_digest().is_none());
    }
}
