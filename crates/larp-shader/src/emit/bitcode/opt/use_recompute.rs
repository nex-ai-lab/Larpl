use std::collections::{BTreeMap, BTreeSet};

use crate::det::{HashMap, HashSet};

use super::cbv_remat::{can_revisit_without, is_immutable_host_cbv_handle};
use super::pressure::{HALF_REG, Pressure, natural_loops};
use super::*;

mod measured;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecomputeConfig {
    pub loads: bool,
    pub max_nodes: usize,
    pub max_sites: usize,
    pub min_cross: usize,
    pub hot: usize,
}

impl RecomputeConfig {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let mut it = raw.trim().split(':').map(|t| t.trim().parse::<usize>());
        let mut next = || it.next()?.ok();
        let cfg = Self {
            loads: next()? != 0,
            max_nodes: next()?,
            max_sites: next()?,
            min_cross: next()?,
            hot: next()?,
        };
        (cfg.max_nodes != 0 && cfg.max_sites != 0 && cfg.min_cross != 0).then_some(cfg)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    Tables,
    TablesWide,
    Lanes,
    LanesWide,
    LanesFar,
    LanesPeak,
}

impl Reach {
    pub(crate) const fn config(self) -> RecomputeConfig {
        let (loads, max_nodes, max_sites, min_cross, hot) = match self {
            Self::Tables => (false, 12, 8, 4, 96),
            Self::TablesWide => (false, 12, 32, 2, 64),
            Self::Lanes => (true, 12, 8, 4, 64),
            Self::LanesWide => (true, 16, 32, 2, 64),
            Self::LanesFar => (true, 32, 64, 1, 48),
            Self::LanesPeak => (true, 8, 4, 8, 128),
        };
        RecomputeConfig {
            loads,
            max_nodes,
            max_sites,
            min_cross,
            hot,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecomputeSwitch {
    Off,
    Measured,
    Everywhere(RecomputeConfig),
}

impl RecomputeSwitch {
    pub(crate) fn parse(raw: Option<&str>) -> Self {
        let Some(raw) = raw.map(str::trim) else {
            return Self::Measured;
        };
        match raw.to_ascii_lowercase().as_str() {
            "" | "auto" | "1" | "on" => Self::Measured,
            _ => RecomputeConfig::parse(raw).map_or(Self::Off, Self::Everywhere),
        }
    }

    pub(crate) fn resolve(self, blackwell: bool, hash: u64) -> Option<RecomputeConfig> {
        match self {
            Self::Off => None,
            Self::Measured if blackwell => measured_reach(hash).map(Reach::config),
            Self::Measured => None,
            Self::Everywhere(cfg) => Some(cfg),
        }
    }
}

fn measured_reach(hash: u64) -> Option<Reach> {
    let at = measured::MEASURED
        .binary_search_by_key(&hash, |&(listed, _)| listed)
        .ok()?;
    Some(measured::MEASURED[at].1)
}

pub(crate) fn recompute_config(hash: u64) -> Option<RecomputeConfig> {
    static SWITCH: std::sync::OnceLock<RecomputeSwitch> = std::sync::OnceLock::new();
    SWITCH
        .get_or_init(|| RecomputeSwitch::parse(std::env::var("LARP_USE_RECOMPUTE").ok().as_deref()))
        .resolve(crate::emit::host_blackwell(), hash)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Fixed,
    Alu,
    Handle,
    StaticHandle,
    TableLoad,
    BufferLoad,
    Lane,
}

impl Kind {
    fn aggregate(self) -> bool {
        matches!(self, Self::TableLoad | Self::BufferLoad)
    }
}

struct Plan {
    roots: HashSet<(usize, u32)>,
    clones: HashSet<(usize, u32)>,
}

impl Module {
    fn stores_to_no_resource(&self, effects: &[Effect]) -> bool {
        let reached = self.reached();
        self.blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| reached[b])
            .all(|(_, blk)| {
                blk.body.iter().all(|&i| match &self.insts[i as usize].op {
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    Op::Call(f, _) if effects[*f as usize] == Effect::Writes => matches!(
                        write_kind(&self.funcs[*f as usize]),
                        WriteKind::OutputOnly | WriteKind::Barrier
                    ),
                    _ => true,
                })
            })
    }

    fn recompute_kinds(&self, p: &Pressure, loads: bool) -> Vec<Kind> {
        let mut kinds = vec![Kind::Fixed; self.insts.len()];
        for &b in &p.tree.order {
            for &id in &self.blocks[b].body {
                kinds[id as usize] = self.recompute_kind(id, &kinds, loads);
            }
        }
        kinds
    }

    fn recompute_kind(&self, id: u32, kinds: &[Kind], loads: bool) -> Kind {
        let inst = &self.insts[id as usize];
        let of = |v: V| match v {
            V::Inst(i) => Some(kinds[i as usize]),
            _ => None,
        };
        match &inst.op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => Kind::Fixed,
            Op::Bin(..) if self.int_bits(inst.ty).is_some() => Kind::Alu,
            Op::Cmp(_, a, _) if self.int_bits(self.type_of(*a)).is_some() => Kind::Alu,
            Op::Select(..) => Kind::Alu,
            Op::Cast(Cast::Trunc | Cast::ZExt | Cast::SExt | Cast::Bitcast, _) => Kind::Alu,
            Op::Extract(agg, _) if of(*agg).is_some_and(Kind::aggregate) => Kind::Lane,
            Op::Call(f, args) => {
                let func = &self.funcs[*f as usize];
                let name = func.name.strip_prefix("dx.op.").unwrap_or("");
                let constant = |v: &V| !matches!(v, V::Inst(_));
                match name {
                    "createHandleFromBinding" if args.iter().all(constant) => Kind::StaticHandle,
                    "createHandleFromHeap" if args.iter().all(constant) => Kind::StaticHandle,
                    "createHandleFromHeap" => Kind::Handle,
                    "annotateHandle" if !self.store_handles.contains_key(&V::Inst(id)) => {
                        match args.get(1).copied().and_then(of) {
                            Some(k @ (Kind::StaticHandle | Kind::Handle)) => k,
                            _ => Kind::Fixed,
                        }
                    }
                    _ if name.starts_with("cbufferLoadLegacy.") => {
                        if args
                            .get(1)
                            .is_some_and(|&h| is_immutable_host_cbv_handle(self, h))
                        {
                            Kind::TableLoad
                        } else {
                            Kind::Fixed
                        }
                    }
                    _ if name.starts_with("rawBufferLoad.") || name.starts_with("bufferLoad.") => {
                        let read_only = args
                            .get(1)
                            .and_then(|&h| self.handle_annotation(h))
                            .is_some_and(|(props, _)| {
                                props & 0x1000 == 0 && matches!(props & 0xff, 10..=12)
                            });
                        if loads && read_only && func.attr == Some(Attr::ReadOnly) {
                            Kind::BufferLoad
                        } else {
                            Kind::Fixed
                        }
                    }
                    _ if func.attr == Some(Attr::ReadNone)
                        && self.int_bits(inst.ty).is_some()
                        && ["binary.", "tertiary.", "unaryBits."]
                            .iter()
                            .any(|p| name.starts_with(p)) =>
                    {
                        Kind::Alu
                    }
                    _ => Kind::Fixed,
                }
            }
            _ => Kind::Fixed,
        }
    }

    pub(super) fn split_recomputable(&mut self, cfg: RecomputeConfig) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let Some(p) = Pressure::new(self) else {
            return false;
        };
        let hot = cfg.hot * HALF_REG;
        let effects = self.effects();
        let kinds = self.recompute_kinds(&p, cfg.loads && self.stores_to_no_resource(&effects));
        let plan = self.plan_recompute(&p, &kinds, cfg, hot);
        if plan.roots.is_empty() {
            return false;
        }
        self.apply_recompute(&plan);
        self.drop_dead_insts();
        true
    }

    fn plan_recompute(
        &self,
        p: &Pressure,
        kinds: &[Kind],
        cfg: RecomputeConfig,
        hot: usize,
    ) -> Plan {
        let n = self.insts.len();
        let loops = natural_loops(&p.tree);
        let loops_of: Vec<Vec<usize>> = (0..self.blocks.len())
            .map(|b| (0..loops.len()).filter(|&l| loops[l][b]).collect())
            .collect();
        let mut revisit: HashMap<(usize, usize), bool> = HashMap::default();
        let mut as_often = |def_b: usize, use_b: usize| -> bool {
            loops_of[use_b]
                .iter()
                .all(|l| loops_of[def_b].binary_search(l).is_ok())
                && !*revisit
                    .entry((use_b, def_b))
                    .or_insert_with(|| can_revisit_without(self, use_b, def_b))
        };

        let mut crossed = vec![0usize; n];
        for &b in &p.tree.order {
            if p.peaks[b] >= hot {
                for &v in &p.live_in[b] {
                    crossed[v as usize] += 1;
                }
            }
        }

        let mut closed = vec![false; n];
        for &b in &p.tree.order {
            for &id in &self.blocks[b].body {
                if matches!(kinds[id as usize], Kind::Fixed) {
                    continue;
                }
                let mut all = true;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(o) = v {
                        all &= closed[o as usize];
                    }
                });
                closed[id as usize] = all;
            }
        }

        let mut plan = Plan {
            roots: HashSet::default(),
            clones: HashSet::default(),
        };
        for &def_b in &p.tree.order {
            for &root in &self.blocks[def_b].body {
                let kind = kinds[root as usize];
                if matches!(kind, Kind::Fixed | Kind::StaticHandle)
                    || kind.aggregate()
                    || crossed[root as usize] < cfg.min_cross
                {
                    continue;
                }
                let sites: BTreeSet<usize> = p.uses[root as usize]
                    .iter()
                    .filter(|u| u.instruction.is_some() && u.block != def_b)
                    .map(|u| u.block)
                    .collect();
                if sites.is_empty() || sites.len() > cfg.max_sites {
                    continue;
                }
                for use_b in sites {
                    if !as_often(def_b, use_b) {
                        continue;
                    }
                    let mut nodes = Vec::new();
                    if self.plan_chain(
                        p,
                        kinds,
                        &closed,
                        cfg,
                        &plan,
                        &mut as_often,
                        root,
                        use_b,
                        &mut nodes,
                    ) {
                        plan.roots.insert((use_b, root));
                        plan.clones.extend(nodes.into_iter().map(|x| (use_b, x)));
                    }
                }
            }
        }
        plan
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_chain(
        &self,
        p: &Pressure,
        kinds: &[Kind],
        closed: &[bool],
        cfg: RecomputeConfig,
        plan: &Plan,
        as_often: &mut impl FnMut(usize, usize) -> bool,
        x: u32,
        use_b: usize,
        nodes: &mut Vec<u32>,
    ) -> bool {
        if nodes.contains(&x) || plan.clones.contains(&(use_b, x)) {
            return true;
        }
        if nodes.len() >= cfg.max_nodes {
            return false;
        }
        nodes.push(x);
        let mut operands = Vec::new();
        for_each_operand(&self.insts[x as usize].op, |v| {
            if let V::Inst(o) = v
                && !operands.contains(&o)
            {
                operands.push(o);
            }
        });
        for o in operands {
            let kind = kinds[o as usize];
            if kind == Kind::StaticHandle {
                continue;
            }
            let live = p.live_in[use_b].contains(&o);
            let prefers_clone = kind.aggregate() || closed[o as usize] || !live;
            if kind != Kind::Fixed && prefers_clone && as_often(p.defs[o as usize], use_b) {
                let mark = nodes.len();
                if self.plan_chain(p, kinds, closed, cfg, plan, as_often, o, use_b, nodes) {
                    continue;
                }
                nodes.truncate(mark);
            }
            if !live || kind.aggregate() {
                return false;
            }
        }
        true
    }

    fn apply_recompute(&mut self, plan: &Plan) {
        let blocks: BTreeSet<usize> = plan.roots.iter().map(|&(b, _)| b).collect();
        for use_b in blocks {
            let old = std::mem::take(&mut self.blocks[use_b].body);
            let mut body = Vec::with_capacity(old.len() + 16);
            let mut made: BTreeMap<u32, u32> = BTreeMap::new();
            for id in old {
                let mut wanted = Vec::new();
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(o) = v
                        && plan.roots.contains(&(use_b, o))
                    {
                        wanted.push(o);
                    }
                });
                for o in wanted {
                    self.recompute_here(plan, use_b, o, &mut made, &mut body);
                }
                map_operands(&mut self.insts[id as usize].op, |v| match v {
                    V::Inst(o) if plan.roots.contains(&(use_b, o)) => V::Inst(made[&o]),
                    _ => v,
                });
                body.push(id);
            }
            self.blocks[use_b].body = body;
        }
    }

    fn recompute_here(
        &mut self,
        plan: &Plan,
        use_b: usize,
        x: u32,
        made: &mut BTreeMap<u32, u32>,
        body: &mut Vec<u32>,
    ) -> u32 {
        if let Some(&copy) = made.get(&x) {
            return copy;
        }
        let mut inst = self.insts[x as usize].clone();
        let mut inputs = Vec::new();
        for_each_operand(&inst.op, |v| {
            if let V::Inst(o) = v
                && plan.clones.contains(&(use_b, o))
            {
                inputs.push(o);
            }
        });
        for o in inputs {
            self.recompute_here(plan, use_b, o, made, body);
        }
        map_operands(&mut inst.op, |v| match v {
            V::Inst(o) if plan.clones.contains(&(use_b, o)) => V::Inst(made[&o]),
            _ => v,
        });
        let copy = self.insts.len() as u32;
        self.insts.push(inst);
        body.push(copy);
        made.insert(x, copy);
        copy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    const EVERYWHERE: RecomputeConfig = RecomputeConfig {
        loads: true,
        max_nodes: 16,
        max_sites: 8,
        min_cross: 1,
        hot: 0,
    };

    fn calls(m: &Module, block: usize, name: &str) -> usize {
        m.blocks[block]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == name))
            .count()
    }

    fn bins(m: &Module, block: usize, op: Bin) -> usize {
        m.blocks[block]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Bin(o, ..) if *o == op))
            .count()
    }

    fn table_word(s: &mut Shader, block: usize, table: V, lane: u32) -> V {
        let row = s.m.i32(1);
        let words = s.op(
            block,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[table, row],
        );
        s.m.extract(block, words, lane)
    }

    fn buffer_word(s: &mut Shader, block: usize, buffer: V, byte: V) -> V {
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let raw = s.op(
            block,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ret,
            139,
            &[buffer, byte, undef, mask, align],
        );
        s.m.extract(block, raw, 0)
    }

    fn buffer_store(s: &mut Shader, block: usize, buffer: V, word: V) {
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        s.op(
            block,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[buffer, zero, undef, word, undef, undef, undef, mask, align],
        );
    }

    fn output(s: &mut Shader, block: usize, word: V) {
        let zero = s.m.i32(0);
        let col = s.m.i8(0);
        s.op(
            block,
            "storeOutput.i32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[zero, zero, col, word],
        );
    }

    fn thread(s: &mut Shader, block: usize) -> V {
        let zero = s.m.i32(0);
        s.op(block, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero])
    }

    fn table_indexed_buffer(s: &mut Shader, block: usize, table: V) -> V {
        let word = table_word(s, block, table, 2);
        let mask = s.m.i32(0x1fff_ffff);
        let index = s.m.bin(block, Bin::And, word, mask);
        s.heap_handle(block, index, false, false, (11, 0))
    }

    #[test]
    fn parses_the_five_fields_and_rejects_empty_budgets() {
        assert_eq!(
            RecomputeConfig::parse("1:16:32:2:64"),
            Some(RecomputeConfig {
                loads: true,
                max_nodes: 16,
                max_sites: 32,
                min_cross: 2,
                hot: 64
            })
        );
        assert_eq!(
            RecomputeConfig::parse("0:12:8:4:96").map(|c| c.loads),
            Some(false)
        );
        assert_eq!(RecomputeConfig::parse("1:0:8:4:96"), None);
        assert_eq!(RecomputeConfig::parse("1:12:0:4:96"), None);
        assert_eq!(RecomputeConfig::parse("1:12:8:0:96"), None);
        assert_eq!(RecomputeConfig::parse("1:12:8:4"), None);
        assert_eq!(RecomputeConfig::parse("on"), None);
    }

    #[test]
    fn switch_defaults_to_the_measured_table_and_takes_one_setting_for_every_program() {
        for unset in [None, Some(""), Some("auto"), Some("1"), Some(" ON ")] {
            assert_eq!(
                RecomputeSwitch::parse(unset),
                RecomputeSwitch::Measured,
                "{unset:?}"
            );
        }
        for off in ["0", "off", "false", "no", "1:2"] {
            assert_eq!(
                RecomputeSwitch::parse(Some(off)),
                RecomputeSwitch::Off,
                "{off}"
            );
        }
        assert_eq!(
            RecomputeSwitch::parse(Some("1:16:32:2:64")),
            RecomputeSwitch::Everywhere(Reach::LanesWide.config())
        );
    }

    #[test]
    fn measured_table_is_strictly_ascending() {
        assert!(!measured::MEASURED.is_empty());
        assert!(
            measured::MEASURED
                .windows(2)
                .all(|pair| pair[0].0 < pair[1].0)
        );
    }

    #[test]
    fn measured_programs_get_their_reach_on_blackwell() {
        for &(hash, reach) in measured::MEASURED {
            assert_eq!(
                RecomputeSwitch::Measured.resolve(true, hash),
                Some(reach.config()),
                "{hash:#018x}"
            );
        }
    }

    #[test]
    fn unmeasured_programs_keep_their_lowering_on_blackwell() {
        let listed = |hash| measured::MEASURED.iter().any(|&(h, _)| h == hash);
        for hash in [0, u64::MAX, measured::MEASURED[0].0 + 1] {
            assert!(!listed(hash));
            assert_eq!(
                RecomputeSwitch::Measured.resolve(true, hash),
                None,
                "{hash:#018x}"
            );
        }
    }

    #[test]
    fn measured_programs_keep_their_lowering_away_from_blackwell() {
        for &(hash, _) in measured::MEASURED {
            assert_eq!(
                RecomputeSwitch::Measured.resolve(false, hash),
                None,
                "{hash:#018x}"
            );
        }
    }

    #[test]
    fn off_switch_overrides_the_measured_table() {
        let (hash, _) = measured::MEASURED[0];
        assert_eq!(RecomputeSwitch::Off.resolve(true, hash), None);
    }

    #[test]
    fn one_setting_reaches_unmeasured_programs_on_any_host() {
        let cfg = Reach::Tables.config();
        for blackwell in [false, true] {
            assert_eq!(
                RecomputeSwitch::Everywhere(cfg).resolve(blackwell, 0),
                Some(cfg)
            );
        }
    }

    #[test]
    fn rebuilds_a_table_word_heap_handle_at_its_far_use() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let table = s.flat_table_handle(0, 4);
        let buffer = table_indexed_buffer(&mut s, entry, table);
        s.m.terminate(entry, Term::Br(far));
        let zero = s.m.i32(0);
        let word = buffer_word(&mut s, far, buffer, zero);
        output(&mut s, far, word);
        s.m.terminate(far, Term::Ret);

        assert!(s.m.split_recomputable(EVERYWHERE));
        assert!(s.m.well_formed().is_ok());
        for name in ["dx.op.createHandleFromHeap", "dx.op.cbufferLoadLegacy.i32"] {
            assert_eq!(calls(&s.m, entry, name), 0, "{name}");
            assert_eq!(calls(&s.m, far, name), 1, "{name}");
        }
        assert_eq!(
            (bins(&s.m, entry, Bin::And), bins(&s.m, far, Bin::And)),
            (0, 1)
        );
    }

    #[test]
    fn shares_one_rebuilt_chain_between_the_users_of_a_block() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let table = s.flat_table_handle(0, 4);
        let buffer = table_indexed_buffer(&mut s, entry, table);
        s.m.terminate(entry, Term::Br(far));
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let first = buffer_word(&mut s, far, buffer, zero);
        let second = buffer_word(&mut s, far, buffer, four);
        let both = s.m.bin(far, Bin::Xor, first, second);
        output(&mut s, far, both);
        s.m.terminate(far, Term::Ret);

        assert!(s.m.split_recomputable(EVERYWHERE));
        assert!(s.m.well_formed().is_ok());
        assert_eq!(calls(&s.m, far, "dx.op.createHandleFromHeap"), 1);
        assert_eq!(calls(&s.m, far, "dx.op.rawBufferLoad.i32"), 2);
    }

    #[test]
    fn leaves_a_guest_constant_buffer_word_where_it_was_read() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let guest = s.root_cbv_handle(0);
        let word = table_word(&mut s, entry, guest, 2);
        let mask = s.m.i32(0x1fff_ffff);
        let index = s.m.bin(entry, Bin::And, word, mask);
        s.m.terminate(entry, Term::Br(far));
        let mixed = s.m.bin(far, Bin::Xor, index, word);
        output(&mut s, far, mixed);
        s.m.terminate(far, Term::Ret);

        assert!(s.m.split_recomputable(EVERYWHERE));
        assert!(s.m.well_formed().is_ok());
        let load = "dx.op.cbufferLoadLegacy.i32";
        assert_eq!((calls(&s.m, entry, load), calls(&s.m, far, load)), (1, 0));
        assert_eq!(
            (bins(&s.m, entry, Bin::And), bins(&s.m, far, Bin::And)),
            (0, 1)
        );
    }

    #[test]
    fn keeps_pc_pass_and_material_rows_at_entry() {
        for register in [5, 6] {
            let mut s = Shader::new_pc(false);
            let entry = s.entry;
            let far = s.m.new_block();
            let word = s.pc_id_dword(register, 2, 16);
            s.m.terminate(entry, Term::Br(far));
            output(&mut s, far, word);
            s.m.terminate(far, Term::Ret);

            assert!(!s.m.split_recomputable(EVERYWHERE));
            let load = "dx.op.cbufferLoadLegacy.i32";
            assert_eq!((calls(&s.m, entry, load), calls(&s.m, far, load)), (1, 0));
            assert!(s.m.well_formed().is_ok());
        }
    }

    #[test]
    fn keeps_a_chain_out_of_a_loop_its_definition_is_not_in() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let [header, exit] = std::array::from_fn(|_| s.m.new_block());
        let table = s.flat_table_handle(0, 4);
        let buffer = table_indexed_buffer(&mut s, entry, table);
        s.m.terminate(entry, Term::Br(header));
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let end = s.m.i32(64);
        let at = s.m.phi(header, s.t.i32);
        let word = buffer_word(&mut s, header, buffer, at);
        output(&mut s, header, word);
        let next = s.m.bin(header, Bin::Add, at, four);
        s.m.set_phi(at, vec![(zero, entry), (next, header)]);
        let more = s.m.cmp(header, pred::IULT, next, end);
        s.m.terminate(header, Term::CondBr(more, header, exit));
        s.m.terminate(exit, Term::Ret);

        assert!(!s.m.split_recomputable(EVERYWHERE));
        assert_eq!(calls(&s.m, entry, "dx.op.createHandleFromHeap"), 1);
    }

    fn far_buffer_lane(reads: bool, stores: bool, writable_source: bool) -> (Shader, usize, usize) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let source = if writable_source {
            s.root_uav_handle(2)
        } else {
            s.root_srv_handle(1)
        };
        let zero = s.m.i32(0);
        let lane = buffer_word(&mut s, entry, source, zero);
        s.m.terminate(entry, Term::Br(far));
        let four = s.m.i32(4);
        let near = buffer_word(&mut s, far, source, four);
        let sum = s.m.bin(far, Bin::Add, lane, near);
        if stores {
            let target = s.root_uav_handle(3);
            buffer_store(&mut s, far, target, sum);
        } else {
            output(&mut s, far, sum);
        }
        s.m.terminate(far, Term::Ret);
        let changed = s.m.split_recomputable(RecomputeConfig {
            loads: reads,
            ..EVERYWHERE
        });
        assert!(s.m.well_formed().is_ok());
        let load = "dx.op.rawBufferLoad.i32";
        assert_eq!(calls(&s.m, entry, load), usize::from(!changed));
        assert_eq!(calls(&s.m, far, load), 1 + usize::from(changed));
        (s, entry, far)
    }

    #[test]
    fn reads_a_buffer_lane_again_at_its_far_use_in_a_program_without_stores() {
        let (s, entry, far) = far_buffer_lane(true, false, false);
        assert_eq!(calls(&s.m, far, "dx.op.rawBufferLoad.i32"), 2);
        assert_eq!(calls(&s.m, entry, "dx.op.rawBufferLoad.i32"), 0);
    }

    #[test]
    fn keeps_buffer_lanes_when_the_program_stores_to_a_resource() {
        let (s, entry, _) = far_buffer_lane(true, true, false);
        assert_eq!(calls(&s.m, entry, "dx.op.rawBufferLoad.i32"), 1);
    }

    #[test]
    fn keeps_buffer_lanes_read_through_a_writable_view() {
        let (s, entry, _) = far_buffer_lane(true, false, true);
        assert_eq!(calls(&s.m, entry, "dx.op.rawBufferLoad.i32"), 1);
    }

    #[test]
    fn keeps_buffer_lanes_when_reads_are_not_asked_for() {
        let (s, entry, _) = far_buffer_lane(false, false, false);
        assert_eq!(calls(&s.m, entry, "dx.op.rawBufferLoad.i32"), 1);
    }

    #[test]
    fn never_copies_float_arithmetic() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let one = s.m.f32(1.0f32.to_bits());
        let root = s.op(entry, "unary.f32", Attr::ReadNone, s.t.f32, 24, &[one]);
        let sum = s.m.bin(entry, Bin::Add, root, root);
        s.m.terminate(entry, Term::Br(far));
        let product = s.m.bin(far, Bin::Mul, sum, root);
        let zero = s.m.i32(0);
        let col = s.m.i8(0);
        s.op(
            far,
            "storeOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[zero, zero, col, product],
        );
        s.m.terminate(far, Term::Ret);

        assert!(!s.m.split_recomputable(EVERYWHERE));
        assert_eq!(
            (bins(&s.m, entry, Bin::Add), bins(&s.m, far, Bin::Add)),
            (1, 0)
        );
    }

    fn far_masked_thread(leaf_used_far: bool) -> (Shader, usize, usize, bool) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let leaf = thread(&mut s, entry);
        let mask = s.m.i32(0xff);
        let masked = s.m.bin(entry, Bin::And, leaf, mask);
        s.m.terminate(entry, Term::Br(far));
        let word = if leaf_used_far {
            s.m.bin(far, Bin::Xor, masked, leaf)
        } else {
            s.m.bin(far, Bin::Xor, masked, mask)
        };
        output(&mut s, far, word);
        s.m.terminate(far, Term::Ret);
        let changed = s.m.split_recomputable(EVERYWHERE);
        assert!(s.m.well_formed().is_ok());
        (s, entry, far, changed)
    }

    #[test]
    fn recomputes_integer_math_from_a_leaf_already_live_at_the_use() {
        let (s, entry, far, changed) = far_masked_thread(true);
        assert!(changed);
        assert_eq!(
            (bins(&s.m, entry, Bin::And), bins(&s.m, far, Bin::And)),
            (0, 1)
        );
    }

    #[test]
    fn never_stretches_a_leaf_to_reach_the_use() {
        let (s, entry, far, changed) = far_masked_thread(false);
        assert!(!changed);
        assert_eq!(
            (bins(&s.m, entry, Bin::And), bins(&s.m, far, Bin::And)),
            (1, 0)
        );
    }

    #[test]
    fn keeps_the_original_for_a_merge_and_recomputes_for_the_far_block() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let [far, join] = std::array::from_fn(|_| s.m.new_block());
        let leaf = thread(&mut s, entry);
        let mask = s.m.i32(0xff);
        let masked = s.m.bin(entry, Bin::And, leaf, mask);
        let odd = s.m.cmp(entry, pred::IULT, leaf, mask);
        s.m.terminate(entry, Term::CondBr(odd, far, join));
        let mixed = s.m.bin(far, Bin::Xor, masked, leaf);
        s.m.terminate(far, Term::Br(join));
        let merged = s.m.phi(join, s.t.i32);
        s.m.set_phi(merged, vec![(masked, entry), (mixed, far)]);
        output(&mut s, join, merged);
        s.m.terminate(join, Term::Ret);

        assert!(s.m.split_recomputable(EVERYWHERE));
        assert!(s.m.well_formed().is_ok());
        assert_eq!(
            (bins(&s.m, entry, Bin::And), bins(&s.m, far, Bin::And)),
            (1, 1)
        );
    }

    #[test]
    fn keeps_a_handle_that_carries_store_provenance() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let table = s.flat_table_handle(0, 4);
        let word = table_word(&mut s, entry, table, 2);
        let target = s.heap_handle(entry, word, false, false, (11 | 0x1000, 0));
        s.m.note_store_handle(target, crate::emit::StoreProvenance::no_stores());
        let value = thread(&mut s, entry);
        s.m.terminate(entry, Term::Br(far));
        buffer_store(&mut s, far, target, value);
        s.m.terminate(far, Term::Ret);

        assert!(!s.m.split_recomputable(EVERYWHERE));
        assert_eq!(calls(&s.m, entry, "dx.op.annotateHandle"), 2);
    }

    #[test]
    fn stays_idle_below_the_pressure_floor() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let far = s.m.new_block();
        let table = s.flat_table_handle(0, 4);
        let buffer = table_indexed_buffer(&mut s, entry, table);
        s.m.terminate(entry, Term::Br(far));
        let zero = s.m.i32(0);
        let word = buffer_word(&mut s, far, buffer, zero);
        output(&mut s, far, word);
        s.m.terminate(far, Term::Ret);

        assert!(!s.m.split_recomputable(RecomputeConfig {
            hot: 64,
            ..EVERYWHERE
        }));
        assert_eq!(calls(&s.m, entry, "dx.op.createHandleFromHeap"), 1);
    }

    #[test]
    fn leaves_a_value_used_in_more_far_blocks_than_the_site_budget() {
        let build = |max_sites| {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let [left, right] = std::array::from_fn(|_| s.m.new_block());
            let leaf = thread(&mut s, entry);
            let mask = s.m.i32(0xff);
            let masked = s.m.bin(entry, Bin::And, leaf, mask);
            let low = s.m.cmp(entry, pred::IULT, leaf, mask);
            s.m.terminate(entry, Term::CondBr(low, left, right));
            for side in [left, right] {
                let mixed = s.m.bin(side, Bin::Xor, masked, leaf);
                output(&mut s, side, mixed);
                s.m.terminate(side, Term::Ret);
            }
            let changed = s.m.split_recomputable(RecomputeConfig {
                max_sites,
                ..EVERYWHERE
            });
            assert!(s.m.well_formed().is_ok());
            (changed, bins(&s.m, entry, Bin::And))
        };
        assert_eq!(build(2), (true, 0));
        assert_eq!(build(1), (false, 1));
    }

    #[test]
    fn gives_up_on_a_chain_longer_than_the_node_budget() {
        let build = |max_nodes| {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let far = s.m.new_block();
            let table = s.flat_table_handle(0, 4);
            let word = table_word(&mut s, entry, table, 2);
            s.m.terminate(entry, Term::Br(far));
            let one = s.m.i32(1);
            let next = s.m.bin(far, Bin::Add, word, one);
            output(&mut s, far, next);
            s.m.terminate(far, Term::Ret);
            let changed = s.m.split_recomputable(RecomputeConfig {
                max_nodes,
                ..EVERYWHERE
            });
            assert!(s.m.well_formed().is_ok());
            (changed, calls(&s.m, entry, "dx.op.cbufferLoadLegacy.i32"))
        };
        assert_eq!(build(2), (true, 0));
        assert_eq!(build(1), (false, 1));
    }
}
