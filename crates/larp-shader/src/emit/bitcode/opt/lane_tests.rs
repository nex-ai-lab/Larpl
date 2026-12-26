use super::super::uniform_analysis::Scope;
use super::super::{Attr, Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};
use super::{OptContext, dominates};
use super::mask_demand::{ALL, ANY, BALLOT};
use crate::emit::lower::TEST_HOST_WAVE;
use crate::emit::shader::Shader;

const LANES: usize = 32;
const READ_AT: &str = "dx.op.waveReadLaneAt.i32";
const READ_FIRST: &str = "dx.op.waveReadLaneFirst.i32";
const LANE_INDEX: &str = "dx.op.waveGetLaneIndex";
const WAVE_SUM: &str = "dx.op.waveActiveOp.i32";
const UNARY_BITS: &str = "dx.op.unaryBits.i32";
const DERIVATIVE: &str = "dx.op.unary.f32";
const SAMPLE: &str = "dx.op.sample.f32";
const STORE: &str = "dx.op.bufferStore.i32";
const GROUP: &str = "dx.op.groupId.i32";
const SAMPLE_LEVEL: &str = "dx.op.sampleLevel.f32";
const THREAD: &str = "dx.op.flattenedThreadIdInGroup.i32";
const BARRIER: &str = "dx.op.barrier";
const GRID: [u32; 4] = [0, 1, 0x3f80_0000, 7];
const SEEDS: u64 = 96;

fn mix(a: u64, b: u64) -> u64 {
    let h = (a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 31)
}

struct Wave<'a> {
    m: &'a Module,
    seed: u64,
    first: u64,
    values: Vec<[u64; LANES]>,
    loads: Vec<u64>,
    stored: Vec<Vec<u64>>,
}

impl Wave<'_> {
    fn get(&self, v: V, lane: usize) -> u64 {
        match v {
            V::Inst(i) => self.values[i as usize][lane],
            V::Const(c) => match &self.m.consts[c as usize] {
                (ty, Const::Int(k)) if self.m.int_bits(*ty) == Some(1) => *k as u64 & 1,
                (_, Const::Int(k)) => *k as u64 & 0xffff_ffff,
                (_, Const::Float(bits)) => u64::from(*bits),
                _ => 0xdead_beef,
            },
            V::Global(g) => 0x1_0000_0000 | u64::from(g),
            V::Func(f) => 0x2_0000_0000 | u64::from(f),
        }
    }

    fn voters(&self, p: V, running: &[usize]) -> u64 {
        running.iter().filter(|&&l| self.get(p, l) & 1 == 1).fold(0, |all, &l| all | 1 << l)
    }

    fn call(&self, i: u32, name: &str, args: &[V], lane: usize, running: &[usize]) -> u64 {
        let own = |k: usize| self.get(args[k], lane);
        let quad = |k: usize| {
            let peers = running.iter().filter(|&&l| l / 4 == lane / 4);
            peers.fold(0, |all, &l| mix(all, mix(l as u64, self.get(args[k], l))))
        };
        match name {
            ANY => u64::from(self.voters(args[1], running) != 0),
            ALL => u64::from(running.iter().all(|&l| self.get(args[1], l) & 1 == 1)),
            BALLOT => self.voters(args[1], running),
            LANE_INDEX => lane as u64,
            READ_FIRST => self.get(args[1], running[0]),
            READ_AT => match own(2) as usize {
                at if running.contains(&at) => self.get(args[1], at),
                _ => 0xdead_beef,
            },
            WAVE_SUM => running.iter().fold(0, |all, &l| all + self.get(args[1], l)),
            UNARY_BITS => u64::from((own(1) as u32).trailing_zeros()) | if own(1) == 0 { 0xffff_ffff } else { 0 },
            DERIVATIVE | SAMPLE => quad(1),
            SAMPLE_LEVEL => mix(77, own(1)),
            GROUP => mix(self.seed, 94),
            THREAD => self.first + lane as u64,
            _ => panic!("{name} at {i}"),
        }
    }

    fn step(&mut self, i: u32, running: &[usize]) {
        let m = self.m;
        let inst = &m.insts[i as usize];
        let float = matches!(m.types[inst.ty.0 as usize], TypeDef::Float);
        let mut out = self.values[i as usize];
        for &l in running {
            let value = match &inst.op {
                &Op::Bin(op, a, b, _) => {
                    let (x, y) = (self.get(a, l), self.get(b, l));
                    match op {
                        _ if float => mix(op as u64, mix(x, y)),
                        Bin::Add => x.wrapping_add(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        _ => panic!("{op:?}"),
                    }
                }
                &Op::Cmp(p, a, b) => {
                    let (x, y) = (self.get(a, l), self.get(b, l));
                    u64::from(match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IULT => x < y,
                        _ => panic!("predicate {p}"),
                    })
                }
                &Op::Select(c, t, f) => self.get(if self.get(c, l) & 1 == 1 { t } else { f }, l),
                &Op::Cast(Cast::Bitcast, v) => self.get(v, l),
                &Op::Extract(v, at) => if at == 0 { self.get(v, l) } else { 0 },
                Op::Load(_) => {
                    let site = mix(self.seed, mix(self.loads[i as usize], u64::from(i)));
                    let read = mix(site, self.first + l as u64);
                    let zeros = [2, 50, 98][(site % 3) as usize];
                    let rest = if read % 100 < zeros { 0 } else { 1 + read / 100 % 3 };
                    u64::from(GRID[rest as usize])
                }
                Op::Call(f, args) if m.funcs[*f as usize].name == STORE => {
                    let v = self.get(args[1], l);
                    self.stored[l].push(v);
                    0
                }
                Op::Call(f, args) => self.call(i, &m.funcs[*f as usize].name, args, l, running),
                op => panic!("unsupported {op:?}"),
            };
            out[l] = if m.int_bits(inst.ty) == Some(1) { value & 1 } else { value & 0xffff_ffff };
        }
        if matches!(inst.op, Op::Load(_)) {
            self.loads[i as usize] += 1;
        }
        self.values[i as usize] = out;
    }
}

enum Halt {
    Returned,
    Waiting(u32, usize),
}

struct Walk<'a> {
    wave: Wave<'a>,
    rpo: Vec<usize>,
    at: [Option<usize>; LANES],
    from: [usize; LANES],
    resume: Option<(Vec<usize>, usize)>,
}

impl<'a> Walk<'a> {
    fn new(m: &'a Module, seed: u64, first: u64) -> Self {
        let count = m.insts.len();
        Self {
            wave: Wave {
                m,
                seed,
                first,
                values: vec![[0xdead_beef; LANES]; count],
                loads: vec![0; count],
                stored: vec![Vec::new(); LANES],
            },
            rpo: m.dominator_tree().rpo,
            at: [Some(0); LANES],
            from: [usize::MAX; LANES],
            resume: None,
        }
    }

    fn enter(&mut self, b: usize, running: &[usize]) {
        let m = self.wave.m;
        let mut joined = Vec::new();
        for &p in &m.blocks[b].phis {
            let Op::Phi(inc) = &m.insts[p as usize].op else { unreachable!() };
            for &l in running {
                let &(v, _) = inc.iter().find(|&&(_, pred)| pred == self.from[l]).expect("phi edge");
                joined.push((p, l, self.wave.get(v, l)));
            }
        }
        for (p, l, v) in joined {
            self.wave.values[p as usize][l] = v;
        }
    }

    fn on(&mut self) -> Halt {
        let m = self.wave.m;
        for _ in 0..400 {
            let (running, start) = match self.resume.take() {
                Some(held) => held,
                None => {
                    let next = self.at.iter().flatten().copied().min_by_key(|&b| self.rpo[b]);
                    let Some(b) = next else { return Halt::Returned };
                    let running: Vec<usize> = (0..LANES).filter(|&l| self.at[l] == Some(b)).collect();
                    self.enter(b, &running);
                    (running, 0)
                }
            };
            let b = self.at[running[0]].expect("a running lane");
            for (n, &i) in m.blocks[b].body.iter().enumerate().skip(start) {
                if m.barrier_mode(i).is_some() {
                    let lanes = running.len();
                    self.resume = Some((running, n + 1));
                    return Halt::Waiting(i, lanes);
                }
                self.wave.step(i, &running);
            }
            for &l in &running {
                self.from[l] = b;
                self.at[l] = match m.blocks[b].term.expect("terminated block") {
                    Term::Ret => None,
                    Term::Br(next) => Some(next),
                    Term::CondBr(c, yes, no) => Some(if self.wave.get(c, l) & 1 == 1 { yes } else { no }),
                };
            }
        }
        panic!("no return");
    }
}

fn run(m: &Module, seed: u64) -> Vec<Vec<u64>> {
    let (stored, _) = run_group(m, seed, 1);
    stored
}

fn run_group(m: &Module, seed: u64, waves: usize) -> (Vec<Vec<u64>>, bool) {
    let mut walks: Vec<Walk> = (0..waves).map(|w| Walk::new(m, seed, (w * LANES) as u64)).collect();
    let mut met = true;
    loop {
        let halts: Vec<Halt> = walks.iter_mut().map(Walk::on).collect();
        let barriers: Vec<(u32, usize)> = halts
            .iter()
            .filter_map(|halt| match *halt {
                Halt::Waiting(barrier, lanes) => Some((barrier, lanes)),
                Halt::Returned => None,
            })
            .collect();
        let Some(&(first, _)) = barriers.first() else {
            return (walks.into_iter().flat_map(|walk| walk.wave.stored).collect(), met);
        };
        met &= barriers.len() == waves && barriers.iter().all(|&arrived| arrived == (first, LANES));
    }
}

fn same_stores(a: &Module, b: &Module) -> bool {
    (0..SEEDS).all(|seed| run(a, seed) == run(b, seed))
}

fn on_wave32<T>(f: impl FnOnce() -> T) -> T {
    let before = TEST_HOST_WAVE.replace(Some(32));
    let out = f();
    TEST_HOST_WAVE.set(before);
    out
}

struct Program {
    s: Shader,
    ptr: V,
}

impl Program {
    fn new(pixel: bool) -> Self {
        let mut s = Shader::new(pixel);
        s.m.pixel = pixel;
        let ptr = s.m.global("v", s.t.i32, 3);
        Self { s, ptr }
    }

    fn block(&mut self) -> usize {
        self.s.m.new_block()
    }

    fn word(&mut self, b: usize) -> V {
        let ptr = self.ptr;
        self.s.m.load(b, ptr)
    }

    fn flag(&mut self, b: usize) -> V {
        let word = self.word(b);
        let zero = self.s.m.i32(0);
        self.s.m.cmp(b, pred::NE, word, zero)
    }

    fn store(&mut self, b: usize, v: V) {
        self.op(b, STORE, 69, &[v]);
    }

    fn not(&mut self, b: usize, v: V) -> V {
        let set = self.s.m.bool(true);
        self.s.m.bin(b, Bin::Xor, v, set)
    }

    fn op(&mut self, b: usize, name: &str, code: u32, args: &[V]) -> V {
        let m = &mut self.s.m;
        let (bit, word, float) = (m.int(1), m.int(32), m.float());
        let ret = match name {
            ANY | ALL => bit,
            STORE | BARRIER => m.void(),
            BALLOT => m.named_struct("dx.types.fouri32", vec![word; 4]),
            DERIVATIVE | SAMPLE | SAMPLE_LEVEL => float,
            _ => word,
        };
        let attr = match name {
            UNARY_BITS | DERIVATIVE | GROUP | THREAD => Attr::ReadNone,
            LANE_INDEX | SAMPLE | SAMPLE_LEVEL => Attr::ReadOnly,
            _ => Attr::NoUnwind,
        };
        let mut params = vec![word];
        params.extend(args.iter().map(|&v| m.type_of(v)));
        let ty = m.func_ty(ret, params);
        let f = m.function(name, ty, Some(attr), false);
        let mut all = vec![m.i32(code)];
        all.extend_from_slice(args);
        m.call(b, f, all)
    }

    fn barrier(&mut self, b: usize) {
        let mode = self.s.m.i32(9);
        self.op(b, BARRIER, 80, &[mode]);
    }

    fn elected(&mut self, b: usize, p: V) -> V {
        let ballot = self.op(b, BALLOT, 116, &[p]);
        let word = self.s.m.extract(b, ballot, 0);
        self.op(b, UNARY_BITS, 32, &[word])
    }
}

struct Voted {
    p: Program,
    body: usize,
    mask: V,
    other: V,
    old: V,
    new: V,
}

fn voted(pixel: bool, extra: impl Fn(&mut Voted) -> V, keep_old: bool) -> (Module, [V; 3], [usize; 3]) {
    let mut p = Program::new(pixel);
    let entry = p.s.entry;
    let (body, join) = (p.block(), p.block());
    let mask = p.flag(entry);
    let other = p.flag(entry);
    let old = p.word(entry);
    let any = p.op(entry, ANY, 113, &[mask]);
    p.s.m.terminate(entry, Term::CondBr(any, body, join));
    let new = p.word(body);
    let mut at = Voted { p, body, mask, other, old, new };
    let added = extra(&mut at);
    let Voted { mut p, new, .. } = at;
    let sum = p.s.m.bin(body, Bin::Add, new, added);
    let left = if keep_old { old } else { new };
    let picked = p.s.m.select(body, mask, sum, left);
    p.s.m.terminate(body, Term::Br(join));
    let out = p.s.m.phi(join, p.s.t.i32);
    p.s.m.set_phi(out, vec![(old, entry), (picked, body)]);
    p.store(join, out);
    p.s.m.terminate(join, Term::Ret);
    (p.s.m, [mask, sum, out], [entry, body, join])
}

fn condition(m: &Module, b: usize) -> V {
    let Some(Term::CondBr(c, ..)) = m.blocks[b].term else { panic!("no branch at {b}") };
    c
}

fn refuses(extra: impl Fn(&mut Voted) -> V + Copy, keep_old: bool) {
    on_wave32(|| {
        let (before, ..) = voted(false, extra, keep_old);
        let (mut after, ..) = voted(false, extra, keep_old);
        assert!(!after.branch_on_lanes(0));
        assert!(same_stores(&before, &after));
        let (mut forced, [mask, ..], [entry, body, join]) = voted(false, extra, keep_old);
        forced.blocks[entry].term = Some(Term::CondBr(mask, body, join));
        assert!(!same_stores(&before, &forced));
    });
}

#[test]
fn a_voted_update_branches_on_its_mask() {
    on_wave32(|| {
        let nothing = |at: &mut Voted| at.old;
        let (before, ..) = voted(false, nothing, true);
        let (mut after, [mask, sum, out], [entry, body, _]) = voted(false, nothing, true);
        assert!(after.branch_on_lanes(0));
        assert_eq!(condition(&after, entry), mask);
        assert!(same_stores(&before, &after));
        assert!(after.narrow_masked_demand());
        let V::Inst(out) = out else { unreachable!() };
        let Op::Phi(ref inc) = after.insts[out as usize].op else { unreachable!() };
        assert!(inc.contains(&(sum, body)));
        assert!(same_stores(&before, &after));
    });
}

#[test]
fn a_condition_beside_the_vote_still_decides() {
    on_wave32(|| {
        let build = || {
            let (mut m, [mask, ..], [entry, body, join]) = voted(false, |at| at.old, true);
            let other = m.blocks[entry].body.iter().copied().map(V::Inst);
            let other = other.filter(|&v| matches!(m.op_of(v), Some(Op::Cmp(..)))).nth(1);
            let other = other.expect("a second flag");
            let both = m.bin(entry, Bin::And, condition(&m, entry), other);
            m.blocks[entry].term = Some(Term::CondBr(both, body, join));
            (m, mask, entry)
        };
        let (before, ..) = build();
        let (mut after, mask, entry) = build();
        assert!(after.branch_on_lanes(0));
        assert_ne!(condition(&after, entry), mask);
        assert!(same_stores(&before, &after));
    });
}

#[test]
fn a_region_smaller_than_asked_stays_voted() {
    on_wave32(|| {
        let (mut m, ..) = voted(false, |at| at.old, true);
        assert!(!m.branch_on_lanes(1000));
        assert!(m.branch_on_lanes(1));
    });
}

#[test]
fn pixel_regions_stay_voted() {
    on_wave32(|| {
        let (mut m, ..) = voted(true, |at| at.old, true);
        assert!(!m.branch_on_lanes(0));
    });
}

#[test]
fn a_store_every_lane_makes_stays_voted() {
    refuses(
        |at| {
            let (b, old) = (at.body, at.old);
            at.p.store(b, old);
            old
        },
        true,
    );
}

#[test]
fn a_store_only_mask_lanes_reach_is_no_obstacle() {
    on_wave32(|| {
        let build = || {
            let mut p = Program::new(false);
            let entry = p.s.entry;
            let (body, inner, join) = (p.block(), p.block(), p.block());
            let mask = p.flag(entry);
            let any = p.op(entry, ANY, 113, &[mask]);
            p.s.m.terminate(entry, Term::CondBr(any, body, join));
            let word = p.word(body);
            p.s.m.terminate(body, Term::CondBr(mask, inner, join));
            p.store(inner, word);
            p.s.m.terminate(inner, Term::Br(join));
            p.s.m.terminate(join, Term::Ret);
            (p.s.m, mask, entry)
        };
        let (before, ..) = build();
        let (mut after, mask, entry) = build();
        assert!(after.branch_on_lanes(0));
        assert_eq!(condition(&after, entry), mask);
        assert!(same_stores(&before, &after));
    });
}

#[test]
fn a_vote_idle_lanes_can_carry_stays_voted() {
    refuses(
        |at| {
            let (b, other, old, new) = (at.body, at.other, at.old, at.new);
            let vote = at.p.op(b, ANY, 113, &[other]);
            at.p.s.m.select(b, vote, old, new)
        },
        true,
    );
}

#[test]
fn a_unanimous_vote_idle_lanes_can_break_stays_voted() {
    refuses(
        |at| {
            let (b, other, old, new) = (at.body, at.other, at.old, at.new);
            let vote = at.p.op(b, ALL, 114, &[other]);
            at.p.s.m.select(b, vote, old, new)
        },
        true,
    );
}

#[test]
fn votes_only_mask_lanes_can_carry_are_no_obstacle() {
    on_wave32(|| {
        let extra = |at: &mut Voted| {
            let (b, mask, other, old, new) = (at.body, at.mask, at.other, at.old, at.new);
            let both = at.p.s.m.bin(b, Bin::And, mask, other);
            let idle = at.p.not(b, mask);
            let either = at.p.s.m.bin(b, Bin::Or, idle, other);
            let any = at.p.op(b, ANY, 113, &[both]);
            let all = at.p.op(b, ALL, 114, &[either]);
            let first = at.p.s.m.select(b, any, old, new);
            let second = at.p.s.m.select(b, all, old, new);
            at.p.s.m.bin(b, Bin::Add, first, second)
        };
        let (before, ..) = voted(false, extra, true);
        let (mut after, [mask, ..], [entry, ..]) = voted(false, extra, true);
        assert!(after.branch_on_lanes(0));
        assert_eq!(condition(&after, entry), mask);
        assert!(same_stores(&before, &after));
    });
}

#[test]
fn a_first_lane_read_by_mask_lanes_stays_voted() {
    refuses(
        |at| {
            let (b, old) = (at.body, at.old);
            at.p.op(b, READ_FIRST, 118, &[old])
        },
        true,
    );
}

#[test]
fn a_read_of_a_lane_elected_from_everyone_stays_voted() {
    refuses(
        |at| {
            let (entry, b, old, other) = (at.p.s.entry, at.body, at.old, at.other);
            let lane = at.p.elected(entry, other);
            let read = at.p.op(b, READ_AT, 117, &[old, lane]);
            at.p.s.m.select(b, other, read, old)
        },
        true,
    );
}

#[test]
fn a_read_of_a_lane_elected_from_the_mask_is_no_obstacle() {
    on_wave32(|| {
        let extra = |at: &mut Voted| {
            let (b, old, mask) = (at.body, at.old, at.mask);
            let lane = at.p.elected(b, mask);
            at.p.op(b, READ_AT, 117, &[old, lane])
        };
        let (before, ..) = voted(false, extra, true);
        let (mut after, [mask, ..], [entry, ..]) = voted(false, extra, true);
        assert!(after.branch_on_lanes(0));
        assert_eq!(condition(&after, entry), mask);
        assert!(same_stores(&before, &after));
    });
}

#[test]
fn a_derivative_stays_voted() {
    refuses(
        |at| {
            let (b, old, word, float) = (at.body, at.old, at.p.s.t.i32, at.p.s.t.f32);
            let x = at.p.s.m.cast(b, Cast::Bitcast, old, float);
            let slope = at.p.op(b, DERIVATIVE, 83, &[x]);
            at.p.s.m.cast(b, Cast::Bitcast, slope, word)
        },
        true,
    );
}

#[test]
fn a_wave_sum_stays_voted() {
    refuses(
        |at| {
            let (b, old) = (at.body, at.old);
            at.p.op(b, WAVE_SUM, 119, &[old])
        },
        true,
    );
}

#[test]
fn a_value_idle_lanes_change_stays_voted() {
    refuses(|at| at.old, false);
}

#[test]
fn a_value_shared_with_the_group_stays_voted() {
    on_wave32(|| {
        let (mut m, [_, _, out], [entry, _, join]) = voted(false, |at| at.old, true);
        let load = m.blocks[entry].body[0];
        let Op::Load(ptr) = m.insts[load as usize].op else { unreachable!() };
        m.store(join, ptr, out);
        assert!(!m.branch_on_lanes(0));
    });
}

fn elected_read(uniform: bool) -> (Module, V, V) {
    let mut p = Program::new(false);
    let entry = p.s.entry;
    let word = p.word(entry);
    let group = p.op(entry, GROUP, 94, &[]);
    let value = if uniform { group } else { word };
    let mask = p.flag(entry);
    let stale = p.word(entry);
    let mixed = p.s.m.select(entry, mask, value, stale);
    let lane = p.elected(entry, mask);
    let read = p.op(entry, READ_AT, 117, &[mixed, lane]);
    let zero = p.s.m.i32(0);
    let shown = p.s.m.select(entry, mask, read, zero);
    p.store(entry, shown);
    p.s.m.terminate(entry, Term::Ret);
    (p.s.m, value, shown)
}

#[test]
fn an_elected_read_of_a_wave_uniform_value_is_the_value() {
    let read = |m: &Module, shown: V| {
        let Some(&Op::Select(_, read, _)) = m.op_of(shown) else { unreachable!() };
        read
    };
    on_wave32(|| {
        let (mut m, value, shown) = elected_read(true);
        assert!(m.branch_on_lanes(0));
        assert_eq!(read(&m, shown), value);
        let (mut m, value, shown) = elected_read(false);
        assert!(!m.branch_on_lanes(0));
        assert_ne!(read(&m, shown), value);
    });
}

fn narrowed(build: impl Fn() -> Module) -> Module {
    let before = build();
    let mut after = build();
    for _ in 0..8 {
        if !after.narrow_masked_demand() {
            break;
        }
    }
    assert!(same_stores(&before, &after));
    after
}

#[test]
fn a_shared_mask_keeps_the_demand_of_every_reader() {
    on_wave32(|| {
        let build = || {
            let mut p = Program::new(false);
            let b = p.s.entry;
            let (x, y) = (p.flag(b), p.flag(b));
            let first = p.s.m.bin(b, Bin::And, x, y);
            let (nx, ny) = (p.not(b, x), p.not(b, y));
            let either = p.s.m.bin(b, Bin::Or, nx, ny);
            let second = p.not(b, either);
            let (five, seven, zero) = (p.s.m.i32(5), p.s.m.i32(7), p.s.m.i32(0));
            let narrow = p.s.m.select(b, first, five, seven);
            let narrow = p.s.m.select(b, x, narrow, zero);
            p.store(b, narrow);
            let wide = p.s.m.select(b, second, five, seven);
            p.store(b, wide);
            p.s.m.terminate(b, Term::Ret);
            p.s.m
        };
        narrowed(build);
    });
}

#[test]
fn a_mask_does_not_speak_for_the_iteration_before() {
    on_wave32(|| {
        let build = || {
            let mut p = Program::new(false);
            let entry = p.s.entry;
            let (head, exit) = (p.block(), p.block());
            let (zero, one, end) = (p.s.m.i32(0), p.s.m.i32(1), p.s.m.i32(4));
            let first = p.word(entry);
            p.s.m.terminate(entry, Term::Br(head));
            let carried = p.s.m.phi(head, p.s.t.i32);
            let count = p.s.m.phi(head, p.s.t.i32);
            let mask = p.flag(head);
            let fresh = p.word(head);
            let next = p.s.m.select(head, mask, fresh, carried);
            let shown = p.s.m.select(head, mask, zero, carried);
            p.store(head, shown);
            let counted = p.s.m.bin(head, Bin::Add, count, one);
            let more = p.s.m.cmp(head, pred::IULT, counted, end);
            p.s.m.terminate(head, Term::CondBr(more, head, exit));
            p.s.m.terminate(exit, Term::Ret);
            p.s.m.set_phi(carried, vec![(first, entry), (next, head)]);
            p.s.m.set_phi(count, vec![(zero, entry), (counted, head)]);
            p.s.m
        };
        narrowed(build);
    });
}

fn updated_at_the_latch(aside: bool) -> (Module, V, [usize; 3]) {
    let mut p = Program::new(false);
    let entry = p.s.entry;
    let [head, latch, update, skip, exit] = std::array::from_fn(|_| p.block());
    let zero = p.s.m.i32(0);
    let first = p.word(entry);
    p.s.m.terminate(entry, Term::Br(head));
    let carried = p.s.m.phi(head, p.s.t.i32);
    let mask = p.flag(head);
    let shown = p.s.m.select(head, mask, carried, zero);
    p.store(head, shown);
    let more = p.flag(head);
    p.s.m.terminate(head, Term::CondBr(more, latch, exit));
    p.s.m.terminate(exit, Term::Ret);
    let vote = p.op(latch, ANY, 113, &[mask]);
    let other = if aside { skip } else { head };
    p.s.m.terminate(latch, Term::CondBr(vote, update, other));
    let fresh = p.word(update);
    p.s.m.terminate(update, Term::Br(head));
    p.s.m.terminate(skip, Term::Br(head));
    let left = if aside { skip } else { latch };
    p.s.m.set_phi(carried, vec![(first, entry), (carried, left), (fresh, update)]);
    (p.s.m, mask, [latch, update, other])
}

#[test]
fn an_update_voted_at_the_latch_stays_voted_for_lanes_idle_until_the_next_turn() {
    on_wave32(|| {
        for aside in [false, true] {
            let (before, ..) = updated_at_the_latch(aside);
            let (mut after, ..) = updated_at_the_latch(aside);
            let (mut forced, mask, [latch, update, other]) = updated_at_the_latch(aside);
            forced.blocks[latch].term = Some(Term::CondBr(mask, update, other));
            assert!(!same_stores(&before, &forced));
            assert!(!after.branch_on_lanes(0));
            assert!(same_stores(&before, &after));
        }
    });
}

fn vote_beside_its_voter(pixel: bool) -> (Module, V, V) {
    let mut p = Program::new(pixel);
    let b = p.s.entry;
    let mask = p.flag(b);
    let vote = p.op(b, ANY, 113, &[mask]);
    let (x, y, zero) = (p.word(b), p.word(b), p.s.m.i32(0));
    let picked = p.s.m.select(b, vote, x, y);
    let shown = p.s.m.select(b, mask, picked, zero);
    p.store(b, shown);
    p.s.m.terminate(b, Term::Ret);
    (p.s.m, x, shown)
}

#[test]
fn a_voter_knows_its_vote_except_beside_helper_lanes() {
    on_wave32(|| {
        let picked = |m: &Module, shown: V| {
            let Some(&Op::Select(_, picked, _)) = m.op_of(shown) else { unreachable!() };
            picked
        };
        let (_, x, shown) = vote_beside_its_voter(false);
        let m = narrowed(|| vote_beside_its_voter(false).0);
        let known = m.op_of(picked(&m, shown));
        let set = |v: V| m.int_k(v).is_some_and(|(_, k)| k & 1 == 1);
        assert!(picked(&m, shown) == x || matches!(known, Some(&Op::Select(c, ..)) if set(c)));
        let m = narrowed(|| vote_beside_its_voter(true).0);
        let kept = m.op_of(picked(&m, shown));
        assert!(matches!(kept, Some(&Op::Select(c, ..)) if m.call_args(c, ANY).is_some()));
    });
}

#[test]
fn only_a_fixed_level_sample_narrows_its_coordinate() {
    on_wave32(|| {
        let build = |name: &'static str, code: u32| {
            let mut p = Program::new(false);
            let b = p.s.entry;
            let mask = p.flag(b);
            let (x, y) = (p.word(b), p.word(b));
            let (word, float) = (p.s.t.i32, p.s.t.f32);
            let (x, y) = (p.s.m.cast(b, Cast::Bitcast, x, float), p.s.m.cast(b, Cast::Bitcast, y, float));
            let at = p.s.m.select(b, mask, x, y);
            let texel = p.op(b, name, code, &[at]);
            let (texel, zero) = (p.s.m.cast(b, Cast::Bitcast, texel, word), p.s.m.i32(0));
            let shown = p.s.m.select(b, mask, texel, zero);
            p.store(b, shown);
            p.s.m.terminate(b, Term::Ret);
            p.s.m
        };
        let selects = |m: &Module| {
            let body = m.blocks.iter().flat_map(|b| &b.body);
            body.filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..))).count()
        };
        let reads = |m: &Module, name: &str| {
            let body = m.blocks.iter().flat_map(|b| &b.body);
            let mut calls = body.filter_map(|&i| m.call_args(V::Inst(i), name));
            calls.next().is_some_and(|args| matches!(m.op_of(args[1]), Some(Op::Select(..))))
        };
        assert_eq!(selects(&build(SAMPLE, 60)), 2);
        assert!(!reads(&narrowed(|| build(SAMPLE_LEVEL, 62)), SAMPLE_LEVEL));
        assert!(reads(&narrowed(|| build(SAMPLE, 60)), SAMPLE));
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Odd {
    Nothing,
    Operation,
    Stores,
    Sums,
    StoreAfterRead,
    ReadsBoth,
    Constant,
    Input,
    Quotient,
    Texel,
    Loop,
    Earlier,
    Choice,
    LongTurn,
    Wasteful,
    Fresh,
}

struct Steps {
    looped: bool,
    odd: Odd,
    seed: u64,
}

impl Steps {
    fn one(&self, p: &mut Program, b: usize, inputs: [V; 4], second: bool) -> (usize, [V; 3]) {
        let [at, sum, other, earlier] = inputs;
        let (word, float) = (p.s.t.i32, p.s.t.f32);
        let (body, skip, join) = (p.block(), p.block(), p.block());
        let zero = p.s.m.i32(0);
        let read = |p: &mut Program, b: usize, v: V| {
            let x = p.s.m.cast(b, Cast::Bitcast, v, float);
            let texel = p.op(b, SAMPLE_LEVEL, 62, &[x]);
            p.s.m.cast(b, Cast::Bitcast, texel, word)
        };
        let mut at = at;
        for n in 1..if self.odd == Odd::Wasteful { 80 } else { 1 } {
            let k = p.s.m.i32(n);
            at = p.s.m.bin(b, Bin::Add, at, k);
        }
        let first = read(p, b, at);
        if self.odd == Odd::StoreAfterRead && second {
            p.store(b, sum);
        }
        let early = p.s.m.bin(b, Bin::Xor, at, other);
        let enters = p.s.m.cmp(b, pred::NE, first, zero);
        p.s.m.terminate(b, Term::CondBr(enters, body, skip));
        let mut known = vec![at, sum, other, first];
        for n in 0..12u64 {
            let r = mix(self.seed, n);
            let pick = |k: u64| known[(mix(r, k) % known.len() as u64) as usize];
            let (x, y) = (pick(1), pick(2));
            let next = match r % 5 {
                0 => p.s.m.bin(body, Bin::Add, x, y),
                1 => p.s.m.bin(body, Bin::Xor, x, y),
                2 => read(p, body, x),
                3 => {
                    let c = p.s.m.cmp(body, pred::IULT, x, y);
                    p.s.m.select(body, c, x, first)
                }
                _ => {
                    let k = p.s.m.i32((r >> 8) as u32 & 0xffff);
                    p.s.m.bin(body, Bin::Add, x, k)
                }
            };
            known.push(next);
        }
        let mut last = known[known.len() - 1];
        let mut body = body;
        let extra = match (self.odd, second) {
            (Odd::Constant, _) => {
                let k = p.s.m.i32(if second { 9 } else { 5 });
                Some(p.s.m.bin(body, Bin::Xor, first, k))
            }
            (Odd::Texel, _) => {
                let k = p.s.m.f32(if second { 9 } else { 5 });
                let texel = p.op(body, SAMPLE_LEVEL, 62, &[k]);
                Some(p.s.m.cast(body, Cast::Bitcast, texel, word))
            }
            (Odd::Operation, _) => {
                let texel = read(p, body, last);
                let bin = if second { Bin::Or } else { Bin::Add };
                Some(p.s.m.bin(body, bin, texel, sum))
            }
            (Odd::Input | Odd::Wasteful | Odd::Quotient, false) => Some(p.s.m.bin(body, Bin::Xor, at, other)),
            (Odd::Input | Odd::Wasteful, true) => Some(p.s.m.bin(body, Bin::Add, at, other)),
            (Odd::Quotient, true) => Some(p.s.m.bin(body, Bin::UDiv, at, other)),
            (Odd::Earlier, _) => {
                let seen = if second { earlier } else { early };
                let both = p.s.m.bin(body, Bin::Xor, early, first);
                Some(p.s.m.bin(body, Bin::Add, both, seen))
            }
            (Odd::Choice, _) => {
                let (x, y) = if second { (other, earlier) } else { (earlier, other) };
                let k = p.s.m.i32(if second { 9 } else { 5 });
                let c = p.s.m.cmp(body, pred::IULT, at, k);
                Some(p.s.m.select(body, c, x, y))
            }
            (Odd::Loop, _) => {
                let (head, exit) = (p.block(), p.block());
                p.s.m.terminate(body, Term::Br(head));
                let [count, sum] = [0; 2].map(|_| p.s.m.phi(head, word));
                let (one, end) = (p.s.m.i32(1), p.s.m.i32(3));
                let counted = p.s.m.bin(head, Bin::Add, count, one);
                let mixed = p.s.m.bin(head, Bin::Xor, sum, counted);
                let next = read(p, head, mixed);
                let more = p.s.m.cmp(head, pred::IULT, counted, end);
                p.s.m.terminate(head, Term::CondBr(more, head, exit));
                p.s.m.set_phi(count, vec![(zero, body), (counted, head)]);
                p.s.m.set_phi(sum, vec![(last, body), (next, head)]);
                body = exit;
                Some(next)
            }
            _ => None,
        };
        if let Some(extra) = extra {
            last = p.s.m.bin(body, Bin::Add, last, extra);
        }
        let mut total = p.s.m.bin(body, Bin::Add, last, sum);
        if self.odd == Odd::Stores {
            p.store(body, total);
        }
        if self.odd == Odd::Sums {
            total = p.op(body, WAVE_SUM, 119, &[total]);
        }
        p.s.m.terminate(body, Term::Br(join));
        p.s.m.terminate(skip, Term::Br(join));
        let out = [(last, at), (total, sum)].map(|(new, old)| {
            let phi = p.s.m.phi(join, word);
            p.s.m.set_phi(phi, vec![(new, body), (old, skip)]);
            phi
        });
        (join, [out[0], out[1], early])
    }

    fn build(&self) -> Module {
        let mut p = Program::new(false);
        let entry = p.s.entry;
        let word = p.s.t.i32;
        let [at, start, other, away] = [0; 4].map(|_| p.word(entry));
        let (zero, one, end) = (p.s.m.i32(0), p.s.m.i32(1), p.s.m.i32(3));
        let (head, exit) = (p.block(), p.block());
        p.s.m.terminate(entry, Term::Br(head));
        let [count, now, sum] = [0; 3].map(|_| p.s.m.phi(head, word));
        let mut turn = if self.odd == Odd::Fresh { p.word(head) } else { count };
        for n in 1..if self.odd == Odd::LongTurn { 20 } else { 1 } {
            let k = p.s.m.i32(n);
            turn = p.s.m.bin(head, Bin::Add, turn, k);
        }
        let shifted = p.s.m.bin(head, Bin::Xor, now, turn);
        let (join, [near, one_sum, early]) = self.one(&mut p, head, [shifted, sum, other, away], false);
        let between = p.s.m.bin(join, Bin::Add, near, away);
        let kept = p.s.m.bin(join, Bin::Xor, one_sum, away);
        let (last, [far, both, _]) = self.one(&mut p, join, [between, one_sum, other, early], true);
        let counted = p.s.m.bin(last, Bin::Add, count, one);
        let more = p.s.m.cmp(last, pred::IULT, counted, end);
        let mixed = p.s.m.bin(last, Bin::Add, far, kept);
        if self.odd == Odd::ReadsBoth {
            p.store(last, near);
        }
        p.store(last, mixed);
        if self.looped {
            p.s.m.terminate(last, Term::CondBr(more, head, exit));
        } else {
            p.s.m.terminate(last, Term::Br(exit));
        }
        p.store(exit, both);
        p.s.m.terminate(exit, Term::Ret);
        for (phi, first, next) in [(count, zero, counted), (now, at, mixed), (sum, start, both)] {
            let mut inc = vec![(first, entry)];
            if self.looped {
                inc.push((next, last));
            }
            p.s.m.set_phi(phi, inc);
        }
        p.s.m
    }
}

fn size(m: &Module) -> usize {
    m.dominator_tree().order.iter().map(|&b| m.blocks[b].body.len()).sum()
}

fn back_edges(m: &Module) -> usize {
    let tree = m.dominator_tree();
    let edges = tree.order.iter().flat_map(|&b| tree.preds[b].iter().map(move |&p| (p, b)));
    edges.filter(|&(p, b)| dominates(&tree.idom, b, p)).count()
}

#[test]
fn twin_steps_roll_into_one_loop() {
    let kinds = [
        Odd::Nothing,
        Odd::ReadsBoth,
        Odd::Constant,
        Odd::Input,
        Odd::Loop,
        Odd::Earlier,
        Odd::Choice,
        Odd::LongTurn,
        Odd::Fresh,
    ];
    for looped in [false, true] {
        for odd in kinds {
            let mut rolled = 0;
            for seed in 0..24 {
                let steps = Steps { looped, odd, seed };
                let (before, mut after) = (steps.build(), steps.build());
                if after.roll_twins(4) {
                    rolled += 1;
                    let nested = looped && matches!(odd, Odd::Fresh | Odd::LongTurn);
                    let loops = 1 + usize::from(nested || odd == Odd::Loop);
                    assert_eq!(back_edges(&after), loops, "seed {seed}");
                    assert!(size(&after) < size(&before), "seed {seed}");
                }
                assert!(same_stores(&before, &after), "seed {seed}");
            }
            assert!(rolled >= 18, "{rolled}");
        }
    }
}

#[test]
fn steps_shorter_than_asked_stay_apart() {
    let steps = Steps { looped: true, odd: Odd::Nothing, seed: 1 };
    assert!(!steps.build().roll_twins(100));
    assert!(steps.build().roll_twins(4));
}

fn stays_apart(odd: Odd) {
    for seed in 0..20 {
        let steps = Steps { looped: true, odd, seed };
        assert!(!steps.build().roll_twins(4), "seed {seed}");
    }
}

#[test]
fn steps_that_compute_differently_stay_apart() {
    stays_apart(Odd::Operation);
}

#[test]
fn a_choice_between_differing_values_enters_as_one_value() {
    let entering = |odd: Odd| {
        let mut m = Steps { looped: false, odd, seed: 1 }.build();
        assert!(m.roll_twins(4));
        let tree = m.dominator_tree();
        let head = tree.order.iter().find(|&&b| tree.preds[b].len() == 2 && back_edges(&m) == 1);
        m.blocks[*head.expect("a loop")].phis.len()
    };
    assert_eq!(entering(Odd::Choice), entering(Odd::Nothing) + 1);
}

#[test]
fn steps_whose_inputs_cost_more_than_they_share_stay_apart() {
    stays_apart(Odd::Wasteful);
}

#[test]
fn a_span_is_entered_and_left_once() {
    let mut p = Program::new(false);
    let entry = p.s.entry;
    let flag = p.flag(entry);
    let [head, latch, exit] = [0; 3].map(|_| p.block());
    p.s.m.terminate(entry, Term::Br(head));
    p.s.m.terminate(head, Term::Br(latch));
    p.s.m.terminate(latch, Term::CondBr(flag, head, exit));
    p.s.m.terminate(exit, Term::Ret);
    let tree = p.s.m.dominator_tree();
    assert_eq!(p.s.m.enclosed(&tree, entry, exit), Some(vec![head, latch]));
    assert_eq!(p.s.m.enclosed(&tree, head, latch), Some(vec![]));
    assert_eq!(p.s.m.enclosed(&tree, head, exit), None);
    assert_eq!(p.s.m.enclosed(&tree, entry, latch), None);
}

#[test]
fn steps_that_differ_in_a_quotient_stay_apart() {
    stays_apart(Odd::Quotient);
}

#[test]
fn steps_that_differ_in_a_fixed_operand_stay_apart() {
    stays_apart(Odd::Texel);
}

#[test]
fn steps_that_store_stay_apart() {
    stays_apart(Odd::Stores);
}

#[test]
fn steps_that_ask_other_lanes_stay_apart() {
    stays_apart(Odd::Sums);
}

#[test]
fn a_store_after_a_shared_read_keeps_the_steps_apart() {
    stays_apart(Odd::StoreAfterRead);
}

const GROUP_WAVES: usize = 8;

#[derive(Clone, Copy, PartialEq)]
enum Meets {
    Plainly,
    WithIdleBranchTaken,
    TwiceInABlock,
    AfterAGroupWideSkip,
    AfterBothSkips,
    Never,
    BehindALaneBranch,
    InALoop,
    CarryingABallot,
    RematerializingAcrossBarriers,
}

fn skipped_barriers(kind: Meets) -> Module {
    let mut p = Program::new(false);
    let mut entry = p.s.entry;
    let [body, side, join, late, last, end] = std::array::from_fn(|_| p.block());
    let (float, last_thread) = (p.s.t.f32, p.s.m.i32(255));
    let thread = p.op(entry, THREAD, 96, &[]);
    let group = p.op(entry, GROUP, 94, &[]);
    let limit = p.s.m.bin(entry, Bin::And, group, last_thread);
    let tested = if kind == Meets::AfterAGroupWideSkip { last_thread } else { thread };
    let runs = p.s.m.cmp(entry, pred::IULT, tested, limit);
    p.s.m.terminate(end, Term::Ret);
    if kind == Meets::AfterBothSkips {
        let inner = p.block();
        let small = p.s.m.i32(40);
        let empty = p.s.m.cmp(entry, pred::IULT, limit, small);
        p.s.m.terminate(entry, Term::CondBr(empty, end, inner));
        entry = inner;
    }
    if kind == Meets::WithIdleBranchTaken {
        let idle = p.not(entry, runs);
        p.s.m.terminate(entry, Term::CondBr(idle, end, body));
    } else {
        p.s.m.terminate(entry, Term::CondBr(runs, body, end));
    }
    let (early, flag) = (p.word(body), p.flag(body));
    let bits = p.s.m.cast(body, Cast::Bitcast, early, float);
    p.s.m.terminate(body, Term::CondBr(flag, side, join));
    let fresh = p.word(side);
    if kind == Meets::BehindALaneBranch {
        p.barrier(side);
    }
    p.s.m.terminate(side, Term::Br(join));
    let merged = p.s.m.phi(join, p.s.t.i32);
    p.s.m.set_phi(merged, vec![(early, body), (fresh, side)]);
    let ballot = p.op(join, BALLOT, 116, &[flag]);
    let word = p.s.m.extract(join, ballot, 0);
    if kind != Meets::Never {
        p.barrier(join);
    }
    let between = p.word(join);
    let bits = if kind == Meets::RematerializingAcrossBarriers {
        p.s.m.cast(join, Cast::Bitcast, early, float)
    } else {
        bits
    };
    if kind == Meets::TwiceInABlock {
        p.barrier(join);
    }
    let shown = if kind == Meets::CarryingABallot { p.s.m.extract(join, ballot, 0) } else { word };
    p.store(join, shown);
    let again = if kind == Meets::InALoop { p.flag(join) } else { flag };
    p.s.m.terminate(join, Term::CondBr(again, late, last));
    p.store(late, merged);
    if kind == Meets::InALoop {
        let inc = vec![(early, body), (fresh, side), (between, late)];
        p.s.m.set_phi(merged, inc);
        p.s.m.terminate(late, Term::Br(join));
    } else {
        p.s.m.terminate(late, Term::Br(last));
    }
    if kind != Meets::Never {
        p.barrier(last);
    }
    let summed = p.s.m.bin(last, Bin::Add, between, merged);
    let picked = p.s.m.select(last, flag, summed, early);
    p.store(last, picked);
    p.store(last, bits);
    p.s.m.terminate(last, Term::Ret);
    p.s.m
}

fn barriers_in_lane_arms(both: bool) -> Module {
    let mut p = Program::new(false);
    let entry = p.s.entry;
    let [body, left, right, end] = std::array::from_fn(|_| p.block());
    let (runs, flag) = (p.flag(entry), p.flag(entry));
    p.s.m.terminate(entry, Term::CondBr(runs, body, end));
    p.s.m.terminate(body, Term::CondBr(flag, left, right));
    p.barrier(left);
    if both {
        p.barrier(right);
    }
    p.s.m.terminate(left, Term::Ret);
    p.store(right, flag);
    p.s.m.terminate(right, Term::Ret);
    p.s.m.terminate(end, Term::Ret);
    p.s.m
}

fn group_context() -> OptContext {
    OptContext {
        is_compute: true,
        threads: Some([256, 1, 1]),
        wave_size: Some(32),
        host_wave: 32,
        ..OptContext::default()
    }
}

fn everyone_meets(m: &Module) -> bool {
    (0..SEEDS).all(|seed| run_group(m, seed, GROUP_WAVES).1)
}

#[test]
fn threads_with_nothing_to_do_still_meet_the_group_at_every_barrier() {
    on_wave32(|| {
        let scope = Scope::of_context(&group_context());
        let kinds = [Meets::Plainly, Meets::WithIdleBranchTaken, Meets::TwiceInABlock,
            Meets::AfterBothSkips, Meets::RematerializingAcrossBarriers];
        for kind in kinds {
            let before = skipped_barriers(kind);
            let mut after = skipped_barriers(kind);
            assert!(!before.group_barriers_meet(scope) && !everyone_meets(&before));
            assert!(after.meet_at_group_barriers(scope));
            assert!(after.well_formed().is_ok());
            assert!(after.group_barriers_meet(scope) && everyone_meets(&after));
            for seed in 0..SEEDS {
                let stores = |m: &Module| run_group(m, seed, GROUP_WAVES).0;
                assert_eq!(stores(&before), stores(&after));
            }
        }
    });
}

#[test]
fn a_skip_no_thread_leaves_a_barrier_by_is_left_alone() {
    on_wave32(|| {
        let scope = Scope::of_context(&group_context());
        for kind in [Meets::AfterAGroupWideSkip, Meets::Never] {
            let mut m = skipped_barriers(kind);
            let before = m.fingerprint();
            assert!(everyone_meets(&m) && m.group_barriers_meet(scope));
            assert!(!m.meet_at_group_barriers(scope));
            assert_eq!(m.fingerprint(), before);
        }
    });
}

#[test]
fn barriers_that_cannot_be_met_leave_the_program_as_it_was_and_are_reported() {
    on_wave32(|| {
        let ctx = group_context();
        let scope = Scope::of_context(&ctx);
        let kinds = [Meets::BehindALaneBranch, Meets::InALoop, Meets::CarryingABallot];
        let programs = kinds.map(skipped_barriers).into_iter();
        for mut m in programs.chain([false, true].map(barriers_in_lane_arms)) {
            let before = m.fingerprint();
            assert!(!everyone_meets(&m));
            assert!(!m.meet_at_group_barriers(scope));
            assert_eq!(m.fingerprint(), before);
            assert!(!m.splits_at_group_barriers(&ctx));
            let _hash = crate::emit::by_hash::enter_hash(0x191e_caed_66ee_a3b1);
            assert!(m.splits_at_group_barriers(&ctx));
        }
    });
}
