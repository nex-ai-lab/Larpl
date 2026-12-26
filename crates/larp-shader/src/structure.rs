//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives and quad reads.
//!
//! A pixel program's kill is the exception to "each lane can decide alone"
//! ([`live_quad_sources`]): the console clears the killed lanes from its live
//! mask, leaves when no lane of the wave is live, and otherwise goes on in
//! whole-quad mode (`s_wqm` of the live mask into EXEC), so a killed lane of a
//! quad that still has a live lane runs on and its quad reads its values. The
//! lane's condition for leaving is that no lane of its quad is live
//! ([`Atom::QuadLive`]), not that its own bit is clear.

use crate::det::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// Some lane of the quad has its bit of this mask value set: a pixel program's live
    /// mask after a kill, which `s_wqm` widens into EXEC ([`live_quad_sources`]). The
    /// branch that leaves where SCC of the kill says no lane is live is taken by the
    /// lanes of the quads without a live lane.
    QuadLive(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// as it is read where the mask is used, (low dword, high dword); in
    /// wave32 both are the one dword. Lanes 32-63 take theirs from the high
    /// dword, whichever instruction wrote it: the halves of a mask moved
    /// apart (two `s_mov_b32`, a parked pair restored as two scalars) are
    /// still the pair the use reads.
    Opaque(Value, Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
}

impl Atom {
    /// The values the atom's lane bit is read from: one, both dwords of an
    /// opaque mask, none for a constant.
    pub fn values(self) -> impl Iterator<Item = Value> {
        let (a, b) = match self {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::QuadLive(v) => (Some(v), None),
            Atom::Opaque(lo, hi) => (Some(lo), (hi != lo).then_some(hi)),
            Atom::Constant(_) => (None, None),
        };
        a.into_iter().chain(b)
    }
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    unique: Vec<u32>,
    memo: Vec<[u32; 4]>,
    memo_stored: usize,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    /// Memo of forced literals per BDD node: `(start, len)` in `forced_pool` (`FORCED_NONE` = unsat).
    forced: Vec<(u32, u32)>,
    forced_pool: Vec<(u32, bool)>,
    forgotten: Scratch,
    forgotten_from: usize,
    decided: Scratch,
    decided_by: Bool,
    literals: Vec<(u32, bool)>,
    visited: Scratch,
    overflow: bool,
    node_limit: usize,
    spacing: u32,
    newest: Option<u32>,
    named: Vec<bool>,
    reordered: bool,
}

#[derive(Debug)]
struct Scratch {
    stamp: u32,
    slots: Vec<(u32, Bool)>,
}

impl Clone for Scratch {
    fn clone(&self) -> Self {
        Scratch {
            stamp: self.stamp,
            slots: Vec::new(),
        }
    }
}

impl Scratch {
    fn new() -> Self {
        Scratch {
            stamp: 1,
            slots: Vec::new(),
        }
    }

    fn restart(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.slots.fill((0, Bool::FALSE));
            self.stamp = 1;
        }
    }

    #[inline]
    fn get(&self, b: Bool) -> Option<Bool> {
        match self.slots.get(b.0 as usize) {
            Some(&(stamp, r)) if stamp == self.stamp => Some(r),
            _ => None,
        }
    }

    #[inline]
    fn set(&mut self, b: Bool, r: Bool) {
        let at = b.0 as usize;
        if at >= self.slots.len() {
            self.slots.resize((at + 1).next_power_of_two(), (0, Bool::FALSE));
        }
        self.slots[at] = (self.stamp, r);
    }
}

/// The tables below have small integer keys; SipHash dominated run time.
type Map<K, V> = crate::det::HashMapWith<K, V, BuildHasherDefault<Fx>>;
type Set<K> = crate::det::HashSetWith<K, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
// A whole-program RT proof can need more nodes than translation after the walks are replaced.
const MAX_RT_NODES: usize = 1 << 25;
const RT_NODES_PER_BLOCK_PAIR: usize = 8;
const FORCED_NONE: (u32, u32) = (u32::MAX, 0);
const FORCED_UNKNOWN: (u32, u32) = (u32::MAX, u32::MAX);
const NOTHING_FORGOTTEN: usize = usize::MAX;
const IMPLIES: u32 = u32::MAX - 1;
const EXCLUDES: u32 = u32::MAX - 2;
const MAX_FORCED: usize = 1 << 24;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
const MAX_MEETS: usize = 1 << 18;

/// What [`Bools::meet`] found out about one [`Bools`], for its later calls:
/// the conditions no lane satisfies.
#[derive(Debug, Default)]
pub struct Meets {
    words: Vec<u32>,
    spans: Vec<(usize, usize)>,
    slots: Vec<(u32, u32)>,
}

impl Meets {
    fn len(&self) -> usize {
        self.spans.len()
    }

    fn hash(set: &[u32]) -> u64 {
        let mut h = Fx::default();
        h.write_usize(set.len());
        for &w in set {
            h.write_u32(w);
        }
        h.finish()
    }

    fn kept(&self, n: u32) -> &[u32] {
        let (start, len) = self.spans[n as usize];
        &self.words[start..start + len]
    }

    fn slot(&self, set: &[u32], h: u64) -> Result<usize, usize> {
        let mask = self.slots.len() - 1;
        let tag = (h >> 32) as u32;
        let mut at = h as usize & mask;
        loop {
            let (t, n) = self.slots[at];
            if n == 0 {
                return Err(at);
            }
            if t == tag && self.kept(n - 1) == set {
                return Ok(at);
            }
            at = (at + 1) & mask;
        }
    }

    fn contains(&self, set: &[u32], h: u64) -> bool {
        !self.slots.is_empty() && self.slot(set, h).is_ok()
    }

    fn insert(&mut self, set: &[u32], h: u64) {
        if 2 * (self.spans.len() + 1) > self.slots.len() {
            self.grow();
        }
        if let Err(at) = self.slot(set, h) {
            self.spans.push((self.words.len(), set.len()));
            self.words.extend_from_slice(set);
            self.slots[at] = ((h >> 32) as u32, self.spans.len() as u32);
        }
    }

    fn grow(&mut self) {
        let slots = (2 * self.slots.len()).max(64);
        self.slots.clear();
        self.slots.resize(slots, (0, 0));
        for n in 0..self.spans.len() as u32 {
            let h = Self::hash(self.kept(n));
            let mut at = h as usize & (slots - 1);
            while self.slots[at].1 != 0 {
                at = (at + 1) & (slots - 1);
            }
            self.slots[at] = ((h >> 32) as u32, n + 1);
        }
    }
}

const NODE_BITS: u32 = MAX_NODES.trailing_zeros();
const RT_NODE_BITS: u32 = MAX_RT_NODES.trailing_zeros();
const _: () = assert!(MAX_RT_NODES.is_power_of_two() && RT_NODE_BITS < 32);
const _: () = assert!(MAX_NODES.is_power_of_two() && NODE_BITS < 32);
const UNIQUE_MIN: usize = 1 << 8;

#[inline]
fn unique_hash<const NODE_BITS: u32>(v: u32, lo: Bool, hi: Bool) -> u64 {
    let k = u64::from(lo.0) | u64::from(hi.0) << NODE_BITS | u64::from(v) << (2 * NODE_BITS);
    let k = (k ^ k >> 33).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    let k = (k ^ k >> 33).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    k ^ k >> 33
}

#[inline]
fn unique_slot<const NODE_BITS: u32>(h: u64, b: Bool) -> u32 {
    ((h >> (32 + NODE_BITS)) as u32) << NODE_BITS | b.0
}

const UNNAMED: Atom = Atom::Constant(0);
const ATOM_SPACING: u32 = 16;
const MEMO_MIN: usize = 1 << 8;
const MEMO_MAX: usize = 1 << 20;

#[inline]
fn memo_slot(f: u32, g: u32, h: u32, len: usize) -> usize {
    let x = (u64::from(f) | u64::from(g) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(h).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((x ^ x >> 29) as usize) & (len - 1)
}

impl Bools {
    fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            unique: vec![0; UNIQUE_MIN],
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            forced: Vec::new(),
            forced_pool: Vec::new(),
            forgotten: Scratch::new(),
            forgotten_from: NOTHING_FORGOTTEN,
            decided: Scratch::new(),
            decided_by: Bool::TRUE,
            literals: Vec::new(),
            visited: Scratch::new(),
            overflow: false,
            node_limit: MAX_NODES,
            spacing: 1,
            newest: None,
            named: Vec::new(),
            reordered: false,
        }
    }

    fn clear(&mut self) {
        self.nodes.truncate(2);
        self.unique.fill(0);
        self.memo.fill([u32::MAX; 4]);
        self.memo_stored = 0;
        self.atoms.clear();
        self.born.clear();
        self.ids.clear();
        self.newest = None;
        self.named.clear();
        self.reordered = false;
        self.forced.clear();
        self.forced_pool.clear();
        self.forgotten_from = NOTHING_FORGOTTEN;
        self.decided_by = Bool::TRUE;
        self.overflow = false;
    }

    /// An empty table that has a variable for each atom of `self`, a later atom nearer
    /// the root (here, it is the other way round).
    fn reversed(&self) -> Self {
        let mut b = Bools::new();
        b.node_limit = self.node_limit;
        b.atoms = self.atoms.iter().rev().copied().collect();
        b.born = self.born.iter().rev().copied().collect();
        b.ids = b
            .atoms
            .iter()
            .enumerate()
            .filter(|&(_, &a)| a != UNNAMED)
            .map(|(v, &a)| (a, v as u32))
            .collect();
        b
    }

    /// A table with the nodes and variables of `self`, without its memo of results.
    fn same_nodes(&self) -> Self {
        Bools {
            nodes: self.nodes.clone(),
            unique: self.unique.clone(),
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            atoms: self.atoms.clone(),
            born: self.born.clone(),
            ids: self.ids.clone(),
            forced: Vec::new(),
            forced_pool: Vec::new(),
            forgotten: Scratch::new(),
            forgotten_from: NOTHING_FORGOTTEN,
            decided: Scratch::new(),
            decided_by: Bool::TRUE,
            literals: Vec::new(),
            visited: Scratch::new(),
            overflow: self.overflow,
            node_limit: self.node_limit,
            spacing: self.spacing,
            newest: self.newest,
            named: self.named.clone(),
            reordered: self.reordered,
        }
    }

    /// `x`, a node of `other`, as a node here: its Shannon expansion rebuilt in this
    /// table's order, so the same function. `memo` holds the nodes of `other` this
    /// made before. Every atom of `other` has a variable here.
    fn import(&mut self, other: &Bools, x: Bool, memo: &mut Scratch) -> Bool {
        if x == Bool::TRUE || x == Bool::FALSE {
            return x;
        }
        if self.overflow {
            return Bool::FALSE;
        }
        if let Some(r) = memo.get(x) {
            return r;
        }
        let (v, lo, hi) = other.nodes[x.0 as usize];
        let lo = self.import(other, lo, memo);
        let hi = self.import(other, hi, memo);
        let var = self.ids[&other.atoms[v as usize]];
        let var = self.mk(var, Bool::FALSE, Bool::TRUE);
        let r = self.ite(var, hi, lo);
        memo.set(x, r);
        r
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        vars.into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    fn vars(&self, b: Bool) -> Vec<u32> {
        let mut seen: Set<Bool> = Set::default();
        let mut have: Set<u32> = Set::default();
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if have.insert(v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = match self.ids.get(&atom) {
            Some(&v) if self.named[v as usize] => v,
            known => {
                let v = known.copied().unwrap_or_else(|| self.after_newest());
                self.name(v, atom, born);
                v
            }
        };
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn after_newest(&self) -> u32 {
        let low = self.newest.map_or(0, |v| v + 1);
        match (low as usize..self.atoms.len()).find(|&v| self.atoms[v] != UNNAMED) {
            Some(next) => low + (next as u32 - low) / 2,
            None => self.newest.map_or(self.spacing - 1, |v| v + self.spacing),
        }
    }

    fn name(&mut self, v: u32, atom: Atom, born: usize) {
        let at = v as usize;
        if at >= self.atoms.len() {
            self.atoms.resize(at + 1, UNNAMED);
            self.born.resize(at + 1, 0);
            self.named.resize(at + 1, false);
        }
        if self.newest.is_some_and(|newest| v <= newest) || self.atoms[at] != UNNAMED && self.atoms[at] != atom {
            self.reordered = true;
            return;
        }
        self.atoms[at] = atom;
        self.born[at] = born;
        self.named[at] = true;
        self.newest = Some(v);
        self.ids.insert(atom, v);
    }

    fn spaced() -> Self {
        Bools {
            spacing: ATOM_SPACING,
            ..Bools::new()
        }
    }

    fn recycled(mut self) -> Self {
        if self.overflow {
            self.clear();
        }
        self.newest = None;
        self.named.fill(false);
        self.reordered = false;
        self.forgotten_from = NOTHING_FORGOTTEN;
        self
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if self.node_limit == MAX_NODES {
            self.mk_in::<NODE_BITS>(v, lo, hi)
        } else {
            self.mk_in::<RT_NODE_BITS>(v, lo, hi)
        }
    }

    #[inline]
    fn mk_in<const NODE_BITS: u32>(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        let h = unique_hash::<NODE_BITS>(v, lo, hi);
        let tag = unique_slot::<NODE_BITS>(h, Bool::FALSE);
        let mask = self.unique.len() - 1;
        let mut at = h as usize & mask;
        loop {
            let slot = self.unique[at];
            if slot == 0 {
                break;
            }
            let b = Bool(slot & ((1 << NODE_BITS) - 1));
            if slot ^ b.0 == tag && self.nodes[b.0 as usize] == (v, lo, hi) {
                return b;
            }
            at = (at + 1) & mask;
        }
        if self.nodes.len() >= self.node_limit {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let b = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        if 2 * (self.nodes.len() - 2) > self.unique.len() {
            self.remake_unique::<NODE_BITS>(2 * self.unique.len());
        } else {
            self.unique[at] = unique_slot::<NODE_BITS>(h, b);
        }
        b
    }

    fn remake_unique<const NODE_BITS: u32>(&mut self, slots: usize) {
        self.unique.clear();
        self.unique.resize(slots, 0);
        let mask = slots - 1;
        for (b, &(v, lo, hi)) in self.nodes.iter().enumerate().skip(2) {
            let h = unique_hash::<NODE_BITS>(v, lo, hi);
            let mut at = h as usize & mask;
            while self.unique[at] != 0 {
                at = (at + 1) & mask;
            }
            self.unique[at] = unique_slot::<NODE_BITS>(h, Bool(b as u32));
        }
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    #[inline]
    fn recall(&self, f: u32, g: u32, h: u32) -> Option<u32> {
        let slot = memo_slot(f, g, h, self.memo.len());
        for at in [slot, slot ^ 1] {
            let e = &self.memo[at];
            if e[0] == f && e[1] == g && e[2] == h {
                return Some(e[3]);
            }
        }
        None
    }

    #[inline]
    fn remember(&mut self, f: u32, g: u32, h: u32, r: u32) {
        self.memo_stored += 1;
        if self.memo_stored * 8 > self.memo.len() && self.memo.len() < MEMO_MAX {
            self.grow_memo();
        }
        self.place([f, g, h, r]);
    }

    #[inline]
    fn place(&mut self, e: [u32; 4]) {
        let slot = memo_slot(e[0], e[1], e[2], self.memo.len());
        if self.memo[slot][0] != u32::MAX {
            self.memo[slot ^ 1] = self.memo[slot];
        }
        self.memo[slot] = e;
    }

    #[cold]
    fn grow_memo(&mut self) {
        let grown = (self.memo.len() * 4).min(MEMO_MAX);
        let old = std::mem::replace(&mut self.memo, vec![[u32::MAX; 4]; grown]);
        for e in old.into_iter().filter(|e| e[0] != u32::MAX) {
            self.place(e);
        }
        self.memo_stored = 0;
    }

    #[inline]
    fn split_both(&self, a: Bool, b: Bool) -> (u32, (Bool, Bool), (Bool, Bool)) {
        let (x, y) = (self.nodes[a.0 as usize], self.nodes[b.0 as usize]);
        let v = x.0.min(y.0);
        let of = |n: (u32, Bool, Bool), whole: Bool| if n.0 == v { (n.1, n.2) } else { (whole, whole) };
        (v, of(x, a), of(y, b))
    }

    fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if g == Bool::TRUE || f == g {
            return self.or(f, h);
        }
        if h == Bool::FALSE || f == h {
            return self.and(f, g);
        }
        if let Some(r) = self.recall(f.0, g.0, h.0) {
            return Bool(r);
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        if self.overflow {
            return Bool::FALSE;
        }
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        self.remember(f.0, g.0, h.0, r.0);
        r
    }

    pub(crate) fn and(&mut self, a: Bool, b: Bool) -> Bool {
        let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        if a == b || a == Bool::FALSE {
            return a;
        }
        if a == Bool::TRUE {
            return b;
        }
        if self.overflow {
            return Bool::FALSE;
        }
        if let Some(r) = self.recall(a.0, b.0, Bool::FALSE.0) {
            return Bool(r);
        }
        let (v, (a0, a1), (b0, b1)) = self.split_both(a, b);
        let lo = self.and(a0, b0);
        if self.overflow {
            return Bool::FALSE;
        }
        let hi = self.and(a1, b1);
        let r = self.mk(v, lo, hi);
        self.remember(a.0, b.0, Bool::FALSE.0, r.0);
        r
    }

    pub(crate) fn or(&mut self, a: Bool, b: Bool) -> Bool {
        let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        if a == b || a == Bool::TRUE {
            return a;
        }
        if a == Bool::FALSE {
            return b;
        }
        if self.overflow {
            return Bool::FALSE;
        }
        if let Some(r) = self.recall(a.0, Bool::TRUE.0, b.0) {
            return Bool(r);
        }
        let (v, (a0, a1), (b0, b1)) = self.split_both(a, b);
        let lo = self.or(a0, b0);
        if self.overflow {
            return Bool::FALSE;
        }
        let hi = self.or(a1, b1);
        let r = self.mk(v, lo, hi);
        self.remember(a.0, Bool::TRUE.0, b.0, r.0);
        r
    }

    pub(crate) fn not(&mut self, a: Bool) -> Bool {
        self.ite(a, Bool::FALSE, Bool::TRUE)
    }

    fn and_not(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(b, Bool::FALSE, a)
    }

    fn or_not(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(b, a, Bool::TRUE)
    }

    pub(crate) fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// [`Self::meet`], which looks up in `seen` what earlier calls on these
    /// `Bools` found out and adds what it finds. Where `meet` answers that no
    /// lane satisfies them, so does this; it can also answer so where `meet`
    /// gives up.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    /// [`Self::meet_seen`] with `budget` case splits.
    fn meet_within(&self, all: &[(Bool, bool)], mut budget: usize, seen: &mut Meets) -> bool {
        let mut work = all
            .iter()
            .map(|&(b, holds)| b.0 << 1 | u32::from(holds))
            .collect();
        self.meet_in(0, &mut work, &mut budget, seen)
    }

    /// The search of [`Self::meet`] for the conditions `work[at..]` (a node
    /// doubled, plus one where it must hold), which it takes off `work`.
    ///
    /// The search is a case split on the top variable, and the cofactors of
    /// a few large functions come down to the same conditions over and over
    /// (a block's reach under a mask and under its negation share most of
    /// their nodes), so splitting each anew is exponential where the
    /// distinct conditions are few. `seen` keeps the conditions that no lane
    /// satisfies, and meeting one of them again costs nothing: the budget
    /// counts the splits this search makes, and it gives up only when the
    /// distinct conditions are that many. A search that splitting everything
    /// anew gives up for the paths through one large condition (a block's
    /// reach beside two small masks that exclude each other) finishes; and
    /// where splitting anew finds that no lane satisfies the conditions,
    /// this one finds the same.
    fn meet_in(
        &self,
        at: usize,
        work: &mut Vec<u32>,
        budget: &mut usize,
        seen: &mut Meets,
    ) -> bool {
        // Constants either fail or say nothing.
        let mut kept = at;
        for i in at..work.len() {
            let (b, holds) = (work[i] >> 1, work[i] & 1 != 0);
            if b > Bool::TRUE.0 {
                work[kept] = work[i];
                kept += 1;
            } else if (b == Bool::TRUE.0) != holds {
                work.truncate(at);
                return false;
            }
        }
        work.truncate(kept);
        if kept == at || *budget == 0 {
            work.truncate(at);
            return true;
        }
        // As a set: neither order nor repeats change the search.
        work[at..].sort_unstable();
        let mut end = at + 1;
        for i in at + 1..kept {
            if work[i] != work[end - 1] {
                work[end] = work[i];
                end += 1;
            }
        }
        work.truncate(end);
        let h = Meets::hash(&work[at..]);
        if seen.contains(&work[at..], h) {
            work.truncate(at);
            return false;
        }
        *budget -= 1;
        let top = |code: u32| self.nodes[(code >> 1) as usize].0;
        let v = work[at..].iter().map(|&c| top(c)).min().expect("not empty");
        let mut found = false;
        for value in [false, true] {
            for i in at..end {
                let (lo, hi) = self.split(Bool(work[i] >> 1), v);
                work.push((if value { hi } else { lo }).0 << 1 | work[i] & 1);
            }
            if self.meet_in(end, work, budget, seen) {
                found = true;
                break;
            }
        }
        if !found && seen.len() < MAX_MEETS {
            seen.insert(&work[at..end], h);
        }
        work.truncate(at);
        found
    }

    pub(crate) fn implies(&mut self, a: Bool, b: Bool) -> bool {
        if a == b || a == Bool::FALSE || b == Bool::TRUE {
            return true;
        }
        if a == Bool::TRUE || b == Bool::FALSE {
            return false;
        }
        if let Some(r) = self.recall(a.0, b.0, IMPLIES) {
            return r != 0;
        }
        let (_, (a0, a1), (b0, b1)) = self.split_both(a, b);
        let r = self.implies(a0, b0) && self.implies(a1, b1);
        self.remember(a.0, b.0, IMPLIES, u32::from(r));
        r
    }

    fn excludes(&mut self, a: Bool, b: Bool) -> bool {
        let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        if a == Bool::FALSE {
            return true;
        }
        if a == b || a == Bool::TRUE {
            return false;
        }
        if let Some(r) = self.recall(a.0, b.0, EXCLUDES) {
            return r != 0;
        }
        let (_, (a0, a1), (b0, b1)) = self.split_both(a, b);
        let r = self.excludes(a0, b0) && self.excludes(a1, b1);
        self.remember(a.0, b.0, EXCLUDES, u32::from(r));
        r
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    fn forget(&mut self, b: Bool, from: usize) -> Bool {
        if self.forgotten_from != from {
            self.forgotten.restart();
            self.forgotten_from = from;
        }
        self.forget_from(b, from)
    }

    fn forget_from(&mut self, b: Bool, from: usize) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if self.overflow {
            return Bool::FALSE;
        }
        if let Some(r) = self.forgotten.get(b) {
            return r;
        }
        let lo = self.forget_from(lo, from);
        let hi = self.forget_from(hi, from);
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        self.forgotten.set(b, r);
        r
    }

    fn restrict(&mut self, b: Bool, v: u32, value: bool) -> Bool {
        self.visited.restart();
        self.restrict_in(b, v, value)
    }

    fn restrict_in(&mut self, b: Bool, v: u32, value: bool) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || bv > v {
            return b;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if self.overflow {
            return Bool::FALSE;
        }
        if let Some(r) = self.visited.get(b) {
            return r;
        }
        let l = self.restrict_in(lo, v, value);
        let h = self.restrict_in(hi, v, value);
        let r = self.mk(bv, l, h);
        self.visited.set(b, r);
        r
    }

    /// Whether more nodes were asked for than the table holds: every result since is wrong.
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// The variable of `atom` as a boolean, if any function so far depends on it.
    pub(crate) fn var(&mut self, atom: Atom) -> Option<Bool> {
        let v = *self.ids.get(&atom).filter(|&&v| self.named[v as usize])?;
        Some(self.mk(v, Bool::FALSE, Bool::TRUE))
    }

    /// `b` with the variable `var` (a [`Self::var`]) replaced by the function `f`.
    pub(crate) fn compose(&mut self, b: Bool, var: Bool, f: Bool) -> Bool {
        let v = self.nodes[var.0 as usize].0;
        if v == TERMINAL {
            return b;
        }
        let hi = self.restrict(b, v, true);
        let lo = self.restrict(b, v, false);
        self.ite(f, hi, lo)
    }

    /// `b` with every atom born at a reverse-postorder index for which `gone` holds
    /// existentially quantified: what still holds for some value of those atoms.
    pub(crate) fn forget_where(&mut self, b: Bool, gone: &dyn Fn(usize) -> bool) -> Bool {
        fn go(s: &mut Bools, b: Bool, gone: &dyn Fn(usize) -> bool) -> Bool {
            let (v, lo, hi) = s.nodes[b.0 as usize];
            if v == TERMINAL {
                return b;
            }
            if s.overflow {
                return Bool::FALSE;
            }
            if let Some(r) = s.visited.get(b) {
                return r;
            }
            let lo = go(s, lo, gone);
            let hi = go(s, hi, gone);
            let r = if gone(s.born[v as usize]) { s.or(lo, hi) } else { s.mk(v, lo, hi) };
            s.visited.set(b, r);
            r
        }
        self.visited.restart();
        go(self, b, gone)
    }

    /// The literals that hold in every lane satisfying `b`, as `(start, len)` in `forced_pool`
    /// in variable order, or `FORCED_NONE` when `b` is unsatisfiable (`Bools::forced`).
    fn forced(&mut self, b: Bool) -> (u32, u32) {
        if b == Bool::FALSE {
            return FORCED_NONE;
        }
        if b == Bool::TRUE {
            return (0, 0);
        }
        if let Some(&r) = self.forced.get(b.0 as usize)
            && r != FORCED_UNKNOWN
        {
            return r;
        }
        let (v, lo, hi) = self.nodes[b.0 as usize];
        let (l, h) = (self.forced(lo), self.forced(hi));
        let start = self.forced_pool.len();
        match (l == FORCED_NONE, h == FORCED_NONE) {
            (true, false) => {
                self.forced_pool.push((v, true));
                self.forced_pool.extend_from_within(h.0 as usize..(h.0 + h.1) as usize);
            }
            (false, true) => {
                self.forced_pool.push((v, false));
                self.forced_pool.extend_from_within(l.0 as usize..(l.0 + l.1) as usize);
            }
            (false, false) => {
                let (mut i, mut j) = (l.0 as usize, h.0 as usize);
                let (iend, jend) = (i + l.1 as usize, j + h.1 as usize);
                while i < iend && j < jend {
                    let (a, c) = (self.forced_pool[i], self.forced_pool[j]);
                    match a.0.cmp(&c.0) {
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                        std::cmp::Ordering::Equal => {
                            if a.1 == c.1 {
                                self.forced_pool.push(a);
                            }
                            i += 1;
                            j += 1;
                        }
                    }
                }
            }
            (true, true) => return FORCED_NONE,
        }
        let r = (start as u32, (self.forced_pool.len() - start) as u32);
        let at = b.0 as usize;
        if at >= self.forced.len() {
            self.forced.resize((at + 1).next_power_of_two(), FORCED_UNKNOWN);
        }
        self.forced[at] = r;
        r
    }

    fn decide(&mut self, b: Bool, last: u32) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || bv > last {
            return b;
        }
        if self.overflow {
            return Bool::FALSE;
        }
        if let Some(r) = self.decided.get(b) {
            return r;
        }
        let r = match self.literals.get(bv as usize) {
            Some(&(stamp, value)) if stamp == self.decided.stamp => self.decide(if value { hi } else { lo }, last),
            _ => {
                let l = self.decide(lo, last);
                let h = self.decide(hi, last);
                self.mk(bv, l, h)
            }
        };
        self.decided.set(b, r);
        r
    }

    /// `b` with each atom that `known` decides replaced by its value.
    fn given(&mut self, b: Bool, known: Bool) -> Bool {
        if b == Bool::FALSE || b == Bool::TRUE {
            return b;
        }
        if self.forced_pool.len() > MAX_FORCED {
            self.forced.clear();
            self.forced_pool.clear();
        }
        let (start, len) = self.forced(known);
        if (start, len) == FORCED_NONE {
            let mut cur = b;
            while cur != Bool::FALSE && cur != Bool::TRUE {
                cur = self.nodes[cur.0 as usize].2;
            }
            return cur;
        }
        if len == 0 {
            return b;
        }
        let known_literals = start as usize..(start + len) as usize;
        let last = self.forced_pool[known_literals.end - 1].0;
        if self.decided_by != known {
            self.decided_by = known;
            self.decided.restart();
            if self.decided.stamp == 1 {
                self.literals.clear();
            }
            if self.literals.len() <= last as usize {
                self.literals.resize(last as usize + 1, (0, false));
            }
            for &(v, value) in &self.forced_pool[known_literals] {
                self.literals[v as usize] = (self.decided.stamp, value);
            }
        }
        self.decide(b, last)
    }
}

/// The lane booleans of a [`Bools`] in the opposite variable order, the latest atom at
/// the root: the form they are lowered to code from.
///
/// The structurisation creates a branch's condition after the conditions it is nested
/// in, and its table puts a later atom further from the root. A nested guard (its
/// parent's and one atom more) then tests that atom at the bottom of every path: it
/// shares no node with its parent's guard, and code made node by node repeats the whole
/// parent for each nested guard and each test of one. In this order the nested guard is
/// a node on the new atom whose other branch is the parent's guard itself, and its code
/// is the parent's and one instruction. A reduced ordered decision diagram is the
/// function under any variable order, so a guard imported here holds in the same lanes
/// (in diagnostics builds, [`Self::import`] imports each result back and checks that it
/// is the node it came from).
pub(crate) struct Reordered {
    b: Bools,
    /// The nodes of the structurisation's table imported so far, and theirs here.
    from: Scratch,
    /// Diagnostics builds: a table with the structurisation's nodes, and the nodes of
    /// this one imported back into it.
    back: Option<(Bools, Scratch)>,
}

impl Reordered {
    /// An empty table over the atoms of `of`.
    pub(crate) fn new(of: &Bools) -> Self {
        Reordered {
            b: of.reversed(),
            from: Scratch::new(),
            back: None,
        }
    }

    /// `x`, a node of `of` (the table this was made for), as a node here; `None` once
    /// this table is full.
    pub(crate) fn import(&mut self, of: &Bools, x: Bool) -> Option<Bool> {
        let r = self.b.import(of, x, &mut self.from);
        if self.b.overflowed() {
            return None;
        }
        if cfg!(feature = "diagnostics") {
            let (back, memo) = self.back.get_or_insert_with(|| (of.same_nodes(), Scratch::new()));
            let again = back.import(&self.b, r, memo);
            // (a copy too full to finish proves nothing either way)
            assert!(
                back.overflowed() || again == x,
                "a lane boolean reordered for lowering is another function"
            );
        }
        Some(r)
    }

    /// [`Bools::node`] of a node of this table.
    pub(crate) fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        self.b.node(b)
    }
}

#[derive(Default)]
struct Paired {
    of: Map<Bool, Bool>,
}

impl Paired {
    fn alike(&mut self, x: &Bools, a: Bool, y: &Bools, b: Bool) -> bool {
        if let Some(&known) = self.of.get(&a) {
            return known == b;
        }
        let same = match (x.node(a), y.node(b)) {
            (None, None) => a == b,
            (Some((v, lo, hi)), Some((w, l, h))) => v == w && self.alike(x, lo, y, l) && self.alike(x, hi, y, h),
            _ => false,
        };
        if same {
            self.of.insert(a, b);
        }
        same
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: HashMap<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: HashMap<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data. No split low dword, as in
    /// `masks`.
    pub active: HashSet<Value>,
    /// Incoming lane boolean per predecessor edge (in block predecessor order)
    /// for each [`Atom::Phi`] id.
    pub phi_masks: HashMap<Value, Vec<Bool>>,
    /// Blocks whose closing branch the whole wave takes together ([`structure_wide`]): its
    /// `when` is still the lane's own bit; the wave goes by all of them.
    pub wide: HashSet<usize>,
    /// Some of [`Self::wide`] is the test of a loop each lane leaves on its own
    /// (`emit::lower::own_latches`): lanes that left walk the loop on outside EXEC.
    pub latched: bool,
    /// Per block closed by a branch on a lane mask: whether the console takes it when some
    /// lane's `when` holds (`true`) or when every lane's does (`false`).
    pub wave_any: Vec<Option<bool>>,
    /// SCC values a mask operation sets when some lane's bit of its result is set, with that
    /// lane bit: as data such an SCC is "some lane of the wave has it".
    pub scc_some: HashMap<Value, Bool>,
    /// Per block closed by an `s_cbranch_execz` a stripped form left out
    /// ([`crate::ir::left`]): the lane's own condition for it (its EXEC bit is clear there).
    /// The console's wave takes the branch when that holds in every lane.
    pub left: HashMap<usize, Bool>,
    /// Instructions (block, index) inside the region of such a branch whose EXEC is not
    /// known to hold only lanes that were in EXEC at the branch: a wave the console takes
    /// past the region must be kept from them by more than their guard.
    pub revived: HashSet<(usize, usize)>,
    /// Such branches (by block) whose region may hand on an EXEC with lanes that were not
    /// in EXEC at the branch: after the region a wave the console took past it would have
    /// lanes it does not have on the console.
    pub leaks: HashSet<usize>,
    joins: Joins,
}

#[derive(Debug, Clone, Default)]
pub struct Joins {
    unresolved: HashSet<Value>,
    derived: HashSet<Value>,
}

impl Joins {
    fn is_empty(&self) -> bool {
        self.unresolved.is_empty() && self.derived.is_empty()
    }
}

impl Structured {
    fn same_lanes(&self, other: &Structured) -> bool {
        let mut pairs = Paired::default();
        let mut alike = |a: Bool, b: Bool| pairs.alike(&self.bools, a, &other.bools, b);
        self.reach.len() == other.reach.len()
            && self.reach.iter().zip(&other.reach).all(|(&a, &b)| alike(a, b))
            && self.guards.iter().flatten().zip(other.guards.iter().flatten()).all(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => alike(*a, *b),
                (a, b) => a == b,
            })
            && self.exits.iter().zip(&other.exits).all(|(a, b)| match (*a, *b) {
                (
                    LaneExit::Branch { when: a, taken, not_taken },
                    LaneExit::Branch { when: b, taken: t, not_taken: n },
                ) => (taken, not_taken) == (t, n) && alike(a, b),
                (a, b) => a == b,
            })
            && self.masks.len() == other.masks.len()
            && self.masks.iter().all(|(v, &a)| other.masks.get(v).is_some_and(|&b| alike(a, b)))
            && self.phi_masks.len() == other.phi_masks.len()
            && self.phi_masks.iter().all(|(v, a)| {
                other.phi_masks.get(v).is_some_and(|b| a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| alike(a, b)))
            })
    }

    pub(crate) fn joins(&self) -> &Joins {
        &self.joins
    }

    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }
}

/// The mask values an `s_wqm` reads (low and high dwords): a pixel program's live mask,
/// whose quads go on in whole-quad mode. SCC of the mask operation that writes such a value
/// (`s_andn2 live, live, exec`, the kill) is "some lane is live", and the branch on it that
/// leaves when none is ([`Atom::QuadLive`]) is not the lane's own bit's to take: past it
/// the console's EXEC is `wqm(live)`, which holds the killed lanes of every quad with a
/// live lane. The quad reads (`ds_swizzle` and DPP quad permutations, derivatives) after
/// it take those lanes' values.
pub fn live_quad_sources(program: &Program) -> HashSet<Value> {
    let mut sources = HashSet::default();
    for inst in program.blocks.iter().flat_map(|b| &b.insts) {
        if inst.name().starts_with("s_wqm_b") {
            sources.extend(inst.reads.iter().filter(|r| matches!(r.0, Reg::S(_))).map(|r| r.1));
        }
    }
    sources
}

thread_local! {
    /// Off inside [`without_live_quads`].
    static LIVE_QUADS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// `f` with a pixel program's killed lanes leaving at the kill on their own bit, as every
/// lane-mask branch is taken ([`Atom::QuadLive`] not made): for a program whose form with
/// them going on with their quad does not translate.
pub fn without_live_quads<T>(f: impl FnOnce() -> T) -> T {
    crate::with_translation_setting(&LIVE_QUADS, false, f)
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_wide(program, &HashSet::default())
}

/// [`structure`], with the branches that close the blocks of `wide` kept as the console has
/// them: one decision for the whole wave (`s_cbranch_execz` and `vccz`: taken when no lane's
/// bit is set; `execnz` and `vccnz`: when some lane's is; SCC of a mask operation likewise,
/// [`Structured::wave_any`]), which every lane follows. A lane
/// then learns nothing about its own bit from the way it went, so past such a branch EXEC
/// stays a guard on every vector instruction, as it is on the console. For a console wave
/// run as two host waves, which exchange that decision and can then meet (a group barrier)
/// inside the branch.
pub fn structure_wide(program: &Program, wide: &HashSet<usize>) -> Result<Structured, ShaderError> {
    let _zone = larp_tracy::zone!("shader: structurise");
    Lanes::over(program, wide)?.settle()
}

/// Structures the original walks for the RT site proof, with capacity sized for the
/// combined lane-liveness checks across all the walks. Lowering retains the ordinary budget.
pub(crate) fn structure_rt_sites(program: &Program) -> Result<Structured, ShaderError> {
    let _zone = larp_tracy::zone!("shader: structurise RT sites");
    let blocks = program.blocks.len();
    let mut lanes = Lanes::new(program)?;
    lanes.b.node_limit = blocks.saturating_mul(blocks)
        .saturating_mul(RT_NODES_PER_BLOCK_PAIR)
        .clamp(MAX_NODES, MAX_RT_NODES);
    lanes.settle()
}

pub(crate) fn structure_wide_tests(
    program: &Program,
    wide: &HashSet<usize>,
    tests: &HashSet<usize>,
) -> Result<Structured, ShaderError> {
    let _zone = larp_tracy::zone!("shader: structurise");
    let mut lanes = Lanes::over(program, wide)?;
    lanes.tests.clone_from(tests);
    lanes.settle()
}

pub(crate) fn structure_wide_after(
    program: &Program,
    wide: &HashSet<usize>,
    earlier: &Joins,
) -> Result<Structured, ShaderError> {
    structure_wide_reusing(program, wide, earlier, None)
}

pub(crate) fn structure_reusing(program: &Program, table: Bools) -> Result<Structured, ShaderError> {
    structure_wide_reusing(program, &HashSet::default(), &Joins::default(), Some(table))
}

pub(crate) fn structure_wide_reusing(
    program: &Program,
    wide: &HashSet<usize>,
    earlier: &Joins,
    table: Option<Bools>,
) -> Result<Structured, ShaderError> {
    let _zone = larp_tracy::zone!("shader: structurise");
    let mut seeded = None;
    if let Some(table) = table {
        let mut lanes = Lanes::over(program, wide)?;
        lanes.b = table.recycled();
        seeded = lanes.settled_from(earlier);
    }
    if seeded.is_none() && !earlier.is_empty() {
        seeded = Lanes::over(program, wide)?.settled_from(earlier);
    }
    let Some(seeded) = seeded else {
        return Lanes::over(program, wide)?.settle();
    };
    if checking_seeds() {
        let plain = Lanes::over(program, wide)?.settle()?;
        assert!(
            plain.joins.unresolved == seeded.joins.unresolved && plain.joins.derived == seeded.joins.derived,
            "joins settled otherwise from an earlier structure"
        );
        assert!(plain.same_lanes(&seeded), "lane conditions otherwise in a table used before");
    }
    Ok(seeded)
}

fn checking_seeds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(test)
        || *ON.get_or_init(|| {
            std::env::var("LARP_VERIFY").is_ok_and(|v| matches!(v.as_str(), "1" | "on" | "true" | "yes"))
        })
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    /// Phi ids whose joins depend on EXEC or VALU results (including along
    /// back edges), carried across resets so their joins stay in `masks`.
    derived_phis: HashSet<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// Pairs read as masks that `mask` does not see: carry-ins, and pairs
    /// joins take over back edges.
    seen: Vec<Key>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// [`Atom::Phi`] joins created in the current pass, resolved in
    /// `check_joins` and exported in `finish`.
    phi_joins: Vec<PhiJoin>,
    phi_join_ids: HashSet<Value>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: HashSet<Value>,
    /// See [`Structured::wide`].
    wide: HashSet<usize>,
    /// Dense O(1) lookup mirror of [`Self::wide`] for [`Self::edge`].
    wide_bits: Vec<bool>,
    tests: HashSet<usize>,
    /// SCC values of [`Self::scc_lane`] that are set when EVERY lane's bit is (`s_cmp_eq` of
    /// two masks: "no lane differs"); the others are set when some lane's is.
    scc_every: HashSet<Value>,
    /// See [`Structured::wave_any`].
    wave_any: Vec<Option<bool>>,
    /// See [`Structured::left`].
    left: Vec<Option<Bool>>,
    /// [`live_quad_sources`]; empty inside [`without_live_quads`].
    quad_sources: HashSet<Value>,
    /// For branches: SCC of a kill ([`Atom::QuadLive`]), in place of [`Self::scc_lane`]'s.
    scc_quad: Map<Value, Bool>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    derived: bool,
    args: Vec<Key>,
}

/// A mask join represented as [`Atom::Phi`], whose incoming edge masks are
/// resolved once every block (including loop back edges) has been visited.
struct PhiJoin {
    block: usize,
    id: Value,
    derived: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn new(p: &'a Program) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        Ok(Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: HashSet::default(),
            derived_phis: HashSet::default(),
            b: Bools::spaced(),
            masks: Map::default(),
            other: Map::default(),
            seen: Vec::new(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            phi_joins: Vec::new(),
            phi_join_ids: HashSet::default(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: HashSet::default(),
            wide: HashSet::default(),
            wide_bits: vec![false; blocks.len()],
            tests: HashSet::default(),
            scc_every: HashSet::default(),
            wave_any: vec![None; blocks.len()],
            left: vec![None; blocks.len()],
            quad_sources: if LIVE_QUADS.get() { live_quad_sources(p) } else { HashSet::default() },
            scc_quad: Map::default(),
        })
    }

    fn over(p: &'a Program, wide: &HashSet<usize>) -> Result<Self, ShaderError> {
        let mut l = Lanes::new(p)?;
        l.wide = wide.clone();
        for &b in wide {
            if let Some(slot) = l.wide_bits.get_mut(b) {
                *slot = true;
            }
        }
        Ok(l)
    }

    fn settle(mut self) -> Result<Structured, ShaderError> {
        loop {
            let execs = self.masks_in_order();
            let cond = self.paths()?;
            let (wrong, new_derived) = self.check_joins(&cond);
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if wrong.is_empty() && new_derived.is_empty() {
                return self.finish(&execs, &cond);
            }
            self.unresolved.extend(wrong);
            self.derived_phis.extend(new_derived);
            self.reset();
        }
    }

    fn settled_from(mut self, earlier: &Joins) -> Option<Structured> {
        self.unresolved.clone_from(&earlier.unresolved);
        self.derived_phis.clone_from(&earlier.derived);
        let execs = self.masks_in_order();
        let cond = self.paths().ok()?;
        let (wrong, new_derived) = self.check_joins(&cond);
        if self.b.overflow || self.b.reordered || !wrong.is_empty() || !new_derived.is_empty() {
            return None;
        }
        self.finish(&execs, &cond).ok().filter(|st| !st.bools.reordered)
    }

    fn reset(&mut self) {
        self.b.clear();
        self.masks.clear();
        self.other.clear();
        self.seen.clear();
        self.scc_lane.clear();
        self.scc_quad.clear();
        self.scc_every.clear();
        self.wave_any.fill(None);
        self.joins.clear();
        self.phi_joins.clear();
        self.phi_join_ids.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.left.fill(None);
        self.active.clear();
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it.
    fn masks_in_order(&mut self) -> Vec<Vec<Option<Bool>>> {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            self.masks.insert((lo, hi), Bool::TRUE);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.read(Reg::S(EXEC)).is_some() {
                    let e = self.exec(inst);
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                }
            }
            if let Exit::Branch { .. } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                self.when[b] = Some(self.branch(b, last));
                self.wave_any[b] = self.wave_kind(last);
            }
            // A branch a stripped form left out: the block only goes on, and the lane's
            // condition for it (its EXEC bit clear, whether the console's branch was
            // `s_cbranch_execz` or the `s_cbranch_execnz` over a far jump) is kept beside
            // the path conditions (it narrows no edge).
            if let Exit::Jump(_) = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
                && matches!(last.name(), "s_cbranch_execz" | "s_cbranch_execnz")
            {
                let exec = self.exec(last);
                self.left[b] = Some(self.b.not(exec));
            }
        }
        execs
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        if self.wide_bits.get(q).copied().unwrap_or(false) {
            // the wave's decision: it says nothing about this lane's own bit
            return c;
        }
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => self.b.and_not(c, w),
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, and joins that need another
    /// pass because a later edge turned out to derive from EXEC or VALU.
    fn check_joins(&mut self, cond: &[Bool]) -> (Vec<Value>, Vec<Value>) {
        let mut wrong = Vec::new();
        let mut new_derived = Vec::new();
        let mut seen_derived = HashSet::default();
        let mut j = 0;
        let mut p = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() || p < self.phi_joins.len() {
            while j < self.joins.len() {
                let (block, id, value, was_derived) = (
                    self.joins[j].block,
                    self.joins[j].id,
                    self.joins[j].value,
                    self.joins[j].derived,
                );
                let mut failed = false;
                for (n, a) in self.joins[j].args.clone().into_iter().enumerate() {
                    let (q, taken) = self.incoming[block][n];
                    let e = self.edge(cond[q], q, taken);
                    let (m, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                    if !failed && !if value { self.b.implies(e, m) } else { self.b.excludes(e, m) } {
                        wrong.push(id);
                        failed = true;
                    }
                }
                j += 1;
            }
            while p < self.phi_joins.len() {
                let (id, was_derived) = (self.phi_joins[p].id, self.phi_joins[p].derived);
                for a in self.phi_joins[p].args.clone() {
                    let (_, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                }
                p += 1;
            }
        }
        (wrong, new_derived)
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let phi_joins = std::mem::take(&mut self.phi_joins);
        let mut phi_masks = HashMap::with_capacity_and_hasher(phi_joins.len(), Default::default());
        // (per joined mask: its block, and what each edge brings where the edge is taken;
        // only where a stripped form left a branch out)
        let sites = crate::ir::left(self.p);
        let mut joined: Vec<(Value, usize, Vec<Bool>)> = Vec::new();
        for pj in phi_joins {
            let mut brought = Vec::new();
            let incoming: Vec<Bool> = pj
                .args
                .into_iter()
                .enumerate()
                .map(|(n, a)| {
                    let (q, taken) = self.incoming[pj.block][n];
                    let e = self.edge(cond[q], q, taken);
                    let m = self.mask(a).0;
                    if !sites.is_empty() {
                        brought.push(self.b.and(m, e));
                    }
                    self.b.given(m, e)
                })
                .collect();
            if !sites.is_empty() {
                joined.push((pj.id, pj.block, brought));
            }
            phi_masks.insert(pj.id, incoming);
        }
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let mut gcache: Map<(Bool, Bool), Option<Bool>> = Map::default();
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                let cn = cond[n];
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), _) => *gcache.entry((e, cn)).or_insert_with(|| {
                            if b.implies(cn, e) {
                                None
                            } else {
                                Some(b.given(e, cn))
                            }
                        }),
                    })
                    .collect()
            })
            .collect();
        let mut when_cache: Map<(Bool, Bool), Bool> = Map::default();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => {
                    let w = self.when[n].unwrap_or(Bool::FALSE);
                    let cn = cond[n];
                    let when = *when_cache.entry((w, cn)).or_insert_with(|| b.given(w, cn));
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    }
                }
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        // Exports go by low dword. A low dword read with two high dwords
        // (one rewritten alone) names no one mask: it is left out, so
        // lowering refuses what reads it instead of taking the other
        // pair's lanes 32-63. Not where the low dword holds a number: see
        // the shortcut in `mask`.
        let (mut high, mut split) = (Map::default(), HashSet::default());
        let keys = self.masks.keys().chain(self.other.keys());
        for &(lo, hi) in keys.chain(&self.seen) {
            if *high.entry(lo).or_insert(hi) != hi {
                split.insert(lo);
            }
        }
        self.masks.retain(|k, _| !split.contains(&k.0));
        self.active.retain(|lo| !split.contains(lo));
        let mut left = HashMap::default();
        let mut revived = HashSet::default();
        let mut leaks = HashSet::default();
        for site in &sites {
            let Some(gone) = self.left[site.block] else { continue };
            let stayed = self.b.not(gone);
            // Masks joined inside the region (the lanes still in a loop, the lanes of
            // either arm of a branch) hold only lanes that stayed if every edge brings
            // only such lanes, taking the same of the other joins: the largest set of
            // joins for which that holds, found by dropping the ones that fail.
            let mut tame: Vec<usize> =
                (0..joined.len()).filter(|&j| site.region[joined[j].1]).collect();
            let mut known;
            loop {
                known = Bool::TRUE;
                for &j in &tame {
                    let born = self.index[joined[j].1];
                    let phi = self.b.atom(Atom::Phi(joined[j].0), born);
                    let not = self.b.not(phi);
                    let within = self.b.or(not, stayed);
                    known = self.b.and(known, within);
                }
                let before = tame.len();
                tame.retain(|&j| {
                    joined[j].2.iter().all(|&m| {
                        let m = self.b.and(m, known);
                        self.b.implies(m, stayed)
                    })
                });
                if tame.len() == before {
                    break;
                }
            }
            for x in (0..blocks.len()).filter(|&x| site.region[x]) {
                for (i, e) in execs[x].iter().enumerate() {
                    let &Some(e) = e else { continue };
                    let e = self.b.and(e, cond[x]);
                    let e = self.b.and(e, known);
                    if !self.b.implies(e, stayed) {
                        revived.insert((x, i));
                    }
                }
            }
            // EXEC as the region leaves it: joined after the region from one of its blocks, or
            // written in it and read after it. (A pair no instruction reads as a mask is no
            // one's EXEC.)
            let wave64 = self.p.wave64;
            let mut handed: Vec<(Key, Bool)> = Vec::new();
            for (t, block) in blocks.iter().enumerate().filter(|(t, _)| !site.region[*t]) {
                let arg = |reg: Reg, n: usize| block.phis.iter().find(|f| f.reg == reg).map(|f| f.args[n]);
                for n in 0..self.incoming[t].len() {
                    let (q, taken) = self.incoming[t][n];
                    if !site.region[q] {
                        continue;
                    }
                    let Some(lo) = arg(Reg::S(EXEC), n) else { continue };
                    let hi = if wave64 { arg(Reg::S(EXEC + 1), n).unwrap_or(lo) } else { lo };
                    let e = self.edge(cond[q], q, taken);
                    handed.push(((lo, hi), e));
                }
                for inst in &block.insts {
                    let Some(k) = self.key(|r| inst.read(r), EXEC) else { continue };
                    let made = self.defs.get(&k.0).or(self.phis.get(&k.0)).map(|d| d.0);
                    if made.is_some_and(|x| site.region[x]) {
                        handed.push((k, Bool::TRUE));
                    }
                }
            }
            for (k, e) in handed {
                let Some(&m) = self.masks.get(&k).or(self.other.get(&k)) else { continue };
                let m = self.b.and(m, e);
                let m = self.b.and(m, known);
                if !self.b.implies(m, stayed) {
                    leaks.insert(site.block);
                }
            }
            left.insert(site.block, self.b.given(gone, cond[site.block]));
        }
        if !sites.is_empty() && self.b.overflow {
            return Err(TOO_LARGE);
        }
        Ok(Structured {
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 { self.masks } else { Map::default() },
            active: self.active,
            wide: self.wide,
            latched: false,
            wave_any: self.wave_any,
            scc_some: self
                .scc_lane
                .iter()
                .filter(|(scc, _)| !self.scc_every.contains(scc))
                .map(|(&scc, &m)| (scc, m))
                .collect(),
            phi_masks,
            left,
            revived,
            leaks,
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
            joins: Joins {
                unresolved: self.unresolved,
                derived: self.derived_phis,
            },
        })
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let (m, derived) = match self.join(k) {
            Some(join) => join,
            None => {
                let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write the pass does not follow leaves there.
                let exec_write = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    })
                };
                let derived = exec_write(lo, k.0) || exec_write(hi, k.1);
                // The atom holds both dwords as read here, so each lane
                // tests its own half however the two were written.
                let m = m.unwrap_or_else(|| {
                    let born = self.born(k.0).max(self.born(k.1));
                    self.b.atom(Atom::Opaque(k.0, k.1), born)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let block = match (lo, hi) {
            (Some((a, _)), Some((b, _))) if a != b => return None,
            (Some((b, _)), _) | (_, Some((b, _))) => b,
            _ => return None,
        };
        let target = &p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)))
            .collect();
        let id = lo.map_or(k.1, |_| k.0);
        let mut derived = self.derived_phis.contains(&id);
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            } else {
                self.seen.push(a);
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            for value in [true, false] {
                let b = &mut self.b;
                let holds = forward
                    .iter()
                    .all(|&(e, m)| if value { b.implies(e, m) } else { b.excludes(e, m) });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        derived,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        if self.phi_join_ids.insert(id) {
            self.phi_joins.push(PhiJoin {
                block,
                id,
                derived,
                args,
            });
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        let wave64 = self.p.wave64;
        let constant = |b: &mut Bools, v: u64| {
            let v = if wave64 { v } else { v & 0xFFFF_FFFF };
            match v {
                0 => Bool::FALSE,
                _ if v == u64::MAX >> (32 * u8::from(!wave64)) => Bool::TRUE,
                _ => b.atom(Atom::Constant(v), 0),
            }
        };
        Some(match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let k = self.key(|r| inst.read(r), code)?;
                self.mask(k)
            }
            Operand::Const(c @ 128..=208) => {
                let v = if c <= 192 {
                    i64::from(c) - 128
                } else {
                    192 - i64::from(c)
                };
                (constant(&mut self.b, v as u64), false)
            }
            Operand::Literal(x) => (constant(&mut self.b, u64::from(x)), false),
            _ => return None,
        })
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return None;
        };
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let dst = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                self.key(|r| inst.write(r), *code)
            }
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => (arg(0, self)?, None),
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            "wqm" => {
                let a = arg(0, self)?;
                let lo = dst.or(exec_out)?.0;
                let born = self.born(lo);
                let q = self.b.atom(Atom::Quad(lo), born);
                let r = self.b.or(a, q);
                (r, Some(r))
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                if self.clear_after_loop(scc) {
                    (c, None)
                } else {
                    let born = self.born(scc);
                    let u = self.b.atom(Atom::Uniform(scc), born);
                    (self.b.ite(u, a, c), None)
                }
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    /// Whether SCC value `scc` is clear wherever it is read: the instruction before an
    /// `s_cbranch_execnz` that closes a loop wrote it as "the EXEC it leaves is not
    /// empty" (`s_andn2_wrexec`, say), and the wave leaves `do { .. } while (EXEC)`
    /// with EXEC empty. A read inside the loop or behind another way out of it sees a
    /// join of this value, not the value itself.
    fn clear_after_loop(&self, scc: Value) -> bool {
        let Some(&(b, i)) = self.defs.get(&scc) else {
            return false;
        };
        let block = &self.p.blocks[b];
        let (Some(writer), Some(last)) = (block.insts.get(i), block.insts.last()) else {
            return false;
        };
        let exec = writer.write(Reg::S(EXEC));
        let back = match block.exit {
            Exit::Branch { taken, .. } => self.index[taken] <= self.index[b],
            _ => false,
        };
        back && i + 2 == block.insts.len()
            && exec.is_some()
            && last.name() == "s_cbranch_execnz"
            && last.read(Reg::S(EXEC)) == exec
            && (!self.p.wave64 || last.read(Reg::S(EXEC + 1)) == writer.write(Reg::S(EXEC + 1)))
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => b.and_not(a, c),
            "orn2" => b.or_not(a, c),
            "andn1" => b.and_not(c, a),
            "orn1" => b.or_not(c, a),
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => {
                let mut takes_mask = false;
                for s in src {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let phi = self.phis.contains_key(&k.0) || self.phis.contains_key(&k.1);
                        takes_mask |= self.masks.contains_key(&k) || phi && self.mask(k).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e))
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        self.scc_lane.insert(scc, m);
                        // A kill: SCC is "the result is not zero", and `s_wqm` widens the
                        // result into EXEC past the branch on it.
                        if let (Some((k, d)), None) = (r.dst, r.exec)
                            && d == m
                            && self.quad_sources.contains(&k.0)
                        {
                            let born = self.born(k.0);
                            let q = self.b.atom(Atom::QuadLive(k.0), born);
                            self.scc_quad.insert(scc, q);
                        }
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest
                        .strip_suffix(width)
                        .is_some_and(|r| r == "eq_u" || r == "lg_u")
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                    if rest.starts_with("eq") {
                        self.scc_every.insert(scc);
                    }
                }
                // `s_bcnt1` of a mask every running lane sees alike (EXEC under a scalar
                // condition, or EXEC itself): its SCC, "some lane is set", is each lane's own
                // bit. A branch on it then reads no ballot.
                if takes_mask
                    && name.starts_with("s_bcnt1_i32_b")
                    && let Some(scc) = inst.write(Reg::Scc)
                    && let [a] = &src[..]
                    && let Some((m, true)) = self.operand(inst, a)
                {
                    let e = exec.unwrap_or(Bool::TRUE);
                    let own = self.b.given(m, e);
                    if self.b.implies(m, e)
                        && self.b.support(own).iter().all(|a| matches!(a, Atom::Uniform(_)))
                    {
                        self.scc_lane.insert(scc, own);
                    }
                }
            }
            Fields::Valu(v) => {
                let exec = self.exec(inst);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select reads a mask nothing else may: a join of compare
                // results is resolved here, as for EXEC. A carry-in is only
                // recorded for `finish`: resolving its join would turn a
                // refusal into a per-lane phi, wrong after a divergent branch.
                if (name == "v_cndmask_b32" || name.contains("_co_ci_"))
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    if name == "v_cndmask_b32" {
                        self.mask(k);
                    } else {
                        self.seen.push(k);
                    }
                }
                if matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64")
                    && let Some(k) = self.key(|r| inst.read(r), VCC)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// The per-lane condition under which a block's closing branch is taken.
    /// How the console decides the branch `inst` on a lane mask, in terms of the lanes' own
    /// `when` ([`Self::branch`]): taken when some lane's holds (`true`) or when every lane's
    /// does (`false`). `execnz`/`vccnz` ask for some set bit, `execz`/`vccz` for none; SCC
    /// of a mask operation is "some lane's bit is set", SCC of `s_cmp_eq` of two masks is
    /// "every lane's is" ([`Self::scc_every`]), and `scc0` branches on the opposite. None
    /// for a branch on a scalar condition.
    fn wave_kind(&self, inst: &Inst) -> Option<bool> {
        match inst.name() {
            "s_cbranch_execnz" | "s_cbranch_vccnz" => Some(true),
            "s_cbranch_execz" | "s_cbranch_vccz" => Some(false),
            n @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                let scc = inst.read(Reg::Scc)?;
                self.scc_lane.get(&scc)?;
                // set: SCC is 1 when some lane's bit is set (every lane's, for a compare)
                let every = self.scc_every.contains(&scc);
                Some((n == "s_cbranch_scc1") != every)
            }
            _ => None,
        }
    }

    fn branch(&mut self, b: usize, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => self.b.not(exec),
            "s_cbranch_execnz" => exec,
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let any = match self.key(|r| inst.read(r), VCC) {
                    Some(k) if self.tests.contains(&b) => {
                        let born = self.born(k.0);
                        self.b.atom(Atom::Uniform(k.0), born)
                    }
                    Some(k) => {
                        let vcc = self.mask(k).0;
                        self.b.and(vcc, exec)
                    }
                    None => Bool::FALSE,
                };
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let set = match self.scc_quad.get(&scc).or(self.scc_lane.get(&scc)) {
                    Some(&m) => m,
                    None => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let n = self.p.blocks.len();
        let mut cond = vec![Bool::FALSE; n];
        let mut changed_at = vec![0u32; n];
        let mut done_at = vec![0u32; n];
        let mut stamp = 1u32;
        if let Some(&entry) = self.order.first() {
            cond[entry] = Bool::TRUE;
            changed_at[entry] = stamp;
        }
        let mut forget_cache: Map<(Bool, usize), Bool> = Map::default();
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for i in 1..self.order.len() {
                let s = self.order[i];
                let d = done_at[s];
                if d != 0 && self.incoming[s].iter().all(|&(q, _)| changed_at[q] < d) {
                    continue;
                }
                let mut c = Bool::FALSE;
                for k in 0..self.incoming[s].len() {
                    let (q, taken) = self.incoming[s][k];
                    let mut e = self.edge(cond[q], q, taken);
                    if i <= self.index[q] {
                        e = *forget_cache.entry((e, i)).or_insert_with(|| self.b.forget(e, i));
                    }
                    c = self.b.or(c, e);
                }
                stamp = stamp.wrapping_add(1);
                done_at[s] = stamp;
                if c != cond[s] {
                    cond[s] = c;
                    changed = true;
                    stamp = stamp.wrapping_add(1);
                    changed_at[s] = stamp;
                }
            }
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    struct Reference {
        nodes: Vec<(u32, u32, u32)>,
        unique: HashMap<(u32, u32, u32), u32>,
        memo: HashMap<(u32, u32, u32), u32>,
    }

    impl Reference {
        fn new() -> Self {
            Reference {
                nodes: vec![(TERMINAL, 0, 0), (TERMINAL, 1, 1)],
                unique: HashMap::default(),
                memo: HashMap::default(),
            }
        }

        fn mk(&mut self, v: u32, lo: u32, hi: u32) -> u32 {
            if lo == hi {
                return lo;
            }
            if let Some(&b) = self.unique.get(&(v, lo, hi)) {
                return b;
            }
            let b = self.nodes.len() as u32;
            self.nodes.push((v, lo, hi));
            self.unique.insert((v, lo, hi), b);
            b
        }

        fn ite(&mut self, f: u32, g: u32, h: u32) -> u32 {
            if f == 1 || g == h {
                return g;
            }
            if f == 0 {
                return h;
            }
            if (g, h) == (1, 0) {
                return f;
            }
            if let Some(&r) = self.memo.get(&(f, g, h)) {
                return r;
            }
            let top = |b: u32| self.nodes[b as usize].0;
            let v = top(f).min(top(g)).min(top(h));
            let split = |s: &Self, b: u32| match s.nodes[b as usize] {
                (bv, lo, hi) if bv == v => (lo, hi),
                _ => (b, b),
            };
            let ((f0, f1), (g0, g1), (h0, h1)) = (split(self, f), split(self, g), split(self, h));
            let lo = self.ite(f0, g0, h0);
            let hi = self.ite(f1, g1, h1);
            let r = self.mk(v, lo, hi);
            self.memo.insert((f, g, h), r);
            r
        }
    }

    fn same_as_reference(b: &mut Bools, seed: u64, atoms: u32, steps: usize, wipe: usize) {
        let mut state = seed;
        let mut r = Reference::new();
        let mut pool: Vec<Bool> = vec![Bool::FALSE, Bool::TRUE];
        for a in 0..atoms {
            let x = b.atom(Atom::Lane(Value(a)), a as usize);
            assert_eq!(x.0, r.mk(a, 0, 1));
            pool.push(x);
        }
        for step in 1..=steps {
            let mut pick = || pool[next(&mut state) as usize % pool.len()];
            let (f, g, h) = (pick(), pick(), pick());
            let (got, want) = match next(&mut state) % 4 {
                0 => (b.and(f, g), r.ite(f.0, g.0, 0)),
                1 => (b.or(f, g), r.ite(f.0, 1, g.0)),
                2 => {
                    let ng = r.ite(g.0, 0, 1);
                    (b.xor(f, g), r.ite(f.0, ng, g.0))
                }
                _ => (b.ite(f, g, h), r.ite(f.0, g.0, h.0)),
            };
            assert_eq!(got.0, want, "step {step}");
            pool.push(got);
            if step % wipe == 0 {
                b.memo.fill([u32::MAX; 4]);
            }
            if r.nodes.len() > MAX_NODES / 8 {
                break;
            }
        }
        let nodes: Vec<(u32, u32, u32)> =
            b.nodes.iter().map(|&(v, lo, hi)| (v, lo.0, hi.0)).collect();
        assert_eq!(nodes, r.nodes);
        assert!(!b.overflowed());
    }

    fn unique_holds_every_node(b: &mut Bools) {
        let count = b.nodes.len();
        for n in 2..count {
            let (v, lo, hi) = b.nodes[n];
            assert_eq!(b.mk(v, lo, hi), Bool(n as u32));
        }
        assert_eq!(b.nodes.len(), count, "a node made again");
        let mut held = vec![false; count];
        for &slot in b.unique.iter().filter(|&&s| s != 0) {
            let n = (slot & ((1 << NODE_BITS) - 1)) as usize;
            let (v, lo, hi) = b.nodes[n];
            let want = unique_slot::<NODE_BITS>(unique_hash::<NODE_BITS>(v, lo, hi), Bool(n as u32));
            assert_eq!(slot, want, "node {n} mistagged");
            let again = std::mem::replace(&mut held[n], true);
            assert!(!again, "node {n} held twice");
        }
        assert!(!held[0] && !held[1], "a constant held");
        assert!(held[2..].iter().all(|&h| h), "a node not held");
        let (used, slots) = (count - 2, b.unique.len());
        assert!(2 * used <= slots, "{used} nodes in {slots} slots");
    }

    #[test]
    fn nodes_are_numbered_as_with_maps() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0x9E37_79B9_7F4A_7C15, 12, 20_000, usize::MAX);
        assert!(b.nodes.len() > 16 * UNIQUE_MIN, "{} nodes", b.nodes.len());
        assert!(b.memo.len() > MEMO_MIN);
        unique_holds_every_node(&mut b);
    }

    #[test]
    fn a_memo_that_forgets_makes_no_other_node() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0xD1B5_4A32_D192_ED03, 10, 5_000, 7);
        unique_holds_every_node(&mut b);
    }

    #[test]
    fn cleared_is_new() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0xA076_1D64_78BD_642F, 12, 10_000, usize::MAX);
        b.clear();
        assert_eq!(b.nodes.len(), 2);
        assert!(b.unique.iter().all(|&s| s == 0) && b.memo.iter().all(|e| e[0] == u32::MAX));
        same_as_reference(&mut b, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        unique_holds_every_node(&mut b);
        let mut fresh = Bools::new();
        same_as_reference(&mut fresh, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        assert_eq!(b.nodes, fresh.nodes);
    }

    #[test]
    fn same_nodes_keeps_the_numbering() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0x8EBC_6AF0_9C88_C6E3, 8, 3_000, usize::MAX);
        let mut c = b.same_nodes();
        unique_holds_every_node(&mut c);
        let n = b.nodes.len() as u32;
        let (x, y) = (Bool(n - 1), Bool(n - 2));
        assert_eq!(b.xor(x, y), c.xor(x, y));
        assert_eq!(b.nodes, c.nodes);
    }

    fn functions(b: &mut Bools, order: &[u32], born: fn(u32) -> usize, seed: u64, steps: usize) -> Vec<Bool> {
        let mut state = seed;
        let mut pool: Vec<Bool> = order.iter().map(|&a| b.atom(Atom::Lane(Value(a)), born(a))).collect();
        for _ in 0..steps {
            let mut pick = || pool[next(&mut state) as usize % pool.len()];
            let (f, g, h) = (pick(), pick(), pick());
            let made = match next(&mut state) % 6 {
                0 => b.and(f, g),
                1 => b.or(f, g),
                2 => b.xor(f, g),
                3 => b.forget(f, order.len() / 2),
                4 => b.given(f, g),
                _ => b.ite(f, g, h),
            };
            pool.push(made);
        }
        pool
    }

    #[test]
    fn a_table_used_before_makes_the_same_functions() {
        let before: Vec<u32> = (0..12).filter(|a| a % 3 != 1).collect();
        let after: Vec<u32> = (0..12).filter(|a| a % 4 != 0).collect();
        let mut used = Bools::spaced();
        functions(&mut used, &before, |a| 12 - a as usize, 0xD1B5_4A32_D192_ED03, 2_000);
        let mut used = used.recycled();
        let got = functions(&mut used, &after, |a| a as usize, 0xA076_1D64_78BD_642F, 2_000);
        let mut fresh = Bools::new();
        let want = functions(&mut fresh, &after, |a| a as usize, 0xA076_1D64_78BD_642F, 2_000);
        assert!(!used.reordered && !used.overflowed());
        let mut pairs = Paired::default();
        assert!(got.iter().zip(&want).all(|(&a, &b)| pairs.alike(&used, a, &fresh, b)));
        for (&a, &b) in got.iter().zip(&want) {
            assert_eq!(used.support(a), fresh.support(b));
        }
        for (x, y) in got.windows(2).zip(want.windows(2)) {
            assert_eq!(used.implies(x[0], x[1]), fresh.implies(y[0], y[1]));
            assert_eq!(used.excludes(x[0], x[1]), fresh.excludes(y[0], y[1]));
            assert_eq!(used.meet(&[(x[0], true), (x[1], false)]), fresh.meet(&[(y[0], true), (y[1], false)]));
        }
    }

    #[test]
    fn a_table_used_in_another_order_says_so() {
        let mut used = Bools::spaced();
        functions(&mut used, &[0, 1, 2], |a| a as usize, 7, 0);
        let mut used = used.recycled();
        functions(&mut used, &[2, 1, 0], |a| a as usize, 7, 0);
        assert!(used.reordered);
        let mut again = used.recycled();
        functions(&mut again, &[0, 1, 2], |a| a as usize, 7, 0);
        assert!(!again.reordered);
    }

    #[test]
    fn questions_answer_as_the_functions_they_ask_about() {
        let order: Vec<u32> = (0..9).collect();
        let mut b = Bools::new();
        let pool = functions(&mut b, &order, |a| a as usize, 0x8EBC_6AF0_9C88_C6E3, 600);
        for (n, &x) in pool.iter().enumerate() {
            for &y in &pool[n.saturating_sub(40)..n] {
                let count = b.nodes.len();
                let (implied, excluded) = (b.implies(x, y), b.excludes(x, y));
                assert_eq!(b.nodes.len(), count, "a question made a node");
                let ny = b.not(y);
                assert_eq!(implied, b.and(x, ny) == Bool::FALSE);
                assert_eq!(excluded, b.and(x, y) == Bool::FALSE);
            }
        }
    }

    #[test]
    fn a_full_table_says_so_and_stops() {
        let mut b = Bools::new();
        b.node_limit = 64;
        let order: Vec<u32> = (0..12).collect();
        functions(&mut b, &order, |a| a as usize, 0xE703_7ED1_A0B4_28DB, 400);
        assert!(b.overflowed());
        assert!(b.nodes.len() <= 64);
        b.node_limit = MAX_NODES;
        let mut b = b.recycled();
        let got = functions(&mut b, &order, |a| a as usize, 0xE703_7ED1_A0B4_28DB, 400);
        let mut fresh = Bools::new();
        let want = functions(&mut fresh, &order, |a| a as usize, 0xE703_7ED1_A0B4_28DB, 400);
        assert_eq!(got, want);
    }

    #[test]
    fn meets_keep_each_condition_set_by_its_words() {
        let work: Vec<u32> = (0..9).map(|n| 0x9E37_79B9u32.wrapping_mul(n + 1)).collect();
        let mut seen = Meets::default();
        for len in 0..=6 {
            let cut = &work[3..3 + len];
            assert!(!seen.contains(cut, Meets::hash(cut)), "length {len}");
            seen.insert(cut, Meets::hash(cut));
            seen.insert(cut, Meets::hash(cut));
            assert!(seen.contains(cut, Meets::hash(cut)), "length {len}");
        }
        assert_eq!(seen.len(), 7);
        for len in 0..=6 {
            let padded: Vec<u32> = work[3..3 + len].iter().copied().chain([0]).collect();
            assert!(!seen.contains(&padded, Meets::hash(&padded)), "length {len} and a zero");
        }
        let many: Vec<Vec<u32>> = (0..500u32).map(|n| vec![n, n.wrapping_mul(0x9E37_79B9), 7]).collect();
        for set in &many {
            seen.insert(set, Meets::hash(set));
        }
        assert_eq!(seen.len(), 507);
        assert!(many.iter().all(|set| seen.contains(set, Meets::hash(set))));
        let absent = [500, 500u32.wrapping_mul(0x9E37_79B9), 7];
        assert!(!seen.contains(&absent, Meets::hash(&absent)));
    }
}

#[cfg(test)]
mod live_quads_tls_tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    fn without_live_quads_restores_on_unwind() {
        assert!(LIVE_QUADS.get());
        let r = catch_unwind(AssertUnwindSafe(|| {
            without_live_quads(|| {
                assert!(!LIVE_QUADS.get());
                panic!("live quads unwind");
            })
        }));
        assert!(r.is_err());
        assert!(LIVE_QUADS.get());
    }
}
