use std::collections::HashMap;
use std::ops::Range;

pub(super) const CELLS: usize = 2048;
pub(super) const PARTS: usize = 8;
const PASSES: usize = 16;
const LEVELS: usize = 8;
const MATRICES: usize = 40;
const TO_TRUNK: u32 = 0x8000;
const NO_ADDEND: u32 = 0xffff;
const SHAPE_BYTES: usize = 32 + 16 * (PASSES + LEVELS) + 32 * (MATRICES + PARTS);
const OPERATIONS_AT: usize = SHAPE_BYTES.next_multiple_of(256);
const FAR_INPUTS_MOST: usize = 160;
const NEAR_INPUTS_MOST: usize = 128;
const SKIP_INPUTS_MOST: usize = 64;
const FEATURE_THREADS: usize = 1024;
const FEATURE_LANES_MOST: usize = 64;

const SCRATCH: u32 = 3;
const WEIGHTS: u32 = 2;
const RESULT: u32 = 5;

const CLAMP: u8 = 0x0b;
const CLEAR: u8 = 0x01;
const GATHER: u8 = 0x3c;
const SLICE: u8 = 0x36;
const FAR_PRODUCT: u8 = 0x2e;
const NEAR_PRODUCT: u8 = 0x2f;
const JOIN: u8 = 0x35;
const COPY: u8 = 0x43;
const ADD: u8 = 0x44;
const FEATURES: u8 = 0x4e;

const TOPOLOGY: [(u8, u8, usize); 27] = [
    (CLAMP, 0, 1),
    (CLEAR, 0, 1),
    (GATHER, 1, 1),
    (SLICE, 2, 16),
    (FAR_PRODUCT, 3, 16),
    (JOIN, 4, 4),
    (FAR_PRODUCT, 4, 8),
    (FAR_PRODUCT, 5, 4),
    (JOIN, 6, 2),
    (FAR_PRODUCT, 6, 4),
    (FAR_PRODUCT, 7, 2),
    (JOIN, 8, 1),
    (FAR_PRODUCT, 8, 2),
    (ADD, 9, 2),
    (SLICE, 10, 2),
    (NEAR_PRODUCT, 11, 2),
    (COPY, 12, 4),
    (ADD, 13, 4),
    (SLICE, 14, 4),
    (NEAR_PRODUCT, 15, 4),
    (COPY, 16, 8),
    (ADD, 17, 8),
    (SLICE, 18, 8),
    (NEAR_PRODUCT, 19, 8),
    (COPY, 20, 8),
    (ADD, 21, 8),
    (GATHER, 22, 1),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Clamp { target: u32, count: u32 },
    Clear { count: u32 },
    Gather { target: u32, source: u32, ids: u32, count: u32, last: bool },
    Slice { target: u32, source: u32, width: u32, start: u32, count: u32 },
    Product { target: u32, source: u32, weights: u32, inputs: u32, outputs: u32, near: bool },
    Join { target: u32, first: u32, second: u32, counts: [u32; 2] },
    Move { target: u32, source: u32, start: u32, count: u32, add: bool },
}

fn scratch(half: u32) -> u32 {
    half / 8 << 7 | SCRATCH
}

fn units(field: u32) -> u32 {
    field >> 7
}

impl Step {
    pub(super) fn words(self, level: u8) -> Vec<u32> {
        let (kind, fields) = match self {
            Self::Clamp { target, count } => (CLAMP, vec![scratch(target), 0, count, 0f32.to_bits(), 1f32.to_bits()]),
            Self::Clear { count } => (CLEAR, vec![SCRATCH, SCRATCH, count]),
            Self::Gather { target, source, ids, count: n, last } => {
                let target = if last { RESULT } else { scratch(target) };
                let ids = ids / 16 << 7 | WEIGHTS;
                (GATHER, vec![target, scratch(source), ids, 2, 1, n, 0, 0, 0, 1, n, 0, 0, 0, 0, 2, 1, n, 0, 0, 0, 1, n, 1])
            }
            Self::Slice { target, source, width: w, start: s, count: n } => {
                let mut fields = vec![scratch(target), scratch(source), 2, w, 1, 0, 0, 0, 1, w, 0, 0, 0, 0, s, 0, 0, 0, 1, n];
                fields.extend([0, 0, 0, 2, 1, w, 0, 0, 0, 1, n, 0, 0, 0, 0, s, 0, 0, 0]);
                (SLICE, fields)
            }
            Self::Product { target, source, weights, inputs: i, outputs: o, near } => {
                let mut fields = vec![scratch(target), scratch(source), weights / 16 << 7 | WEIGHTS, 1, i, o, 2];
                fields.resize(23, 0);
                if near {
                    fields.extend([1, 0, 0, 0, 0, i, o, 0, 0, 0, i, 1, 0, 0, 0]);
                }
                (if near { NEAR_PRODUCT } else { FAR_PRODUCT }, fields)
            }
            Self::Join { target, first, second, counts: [a, b] } => {
                (JOIN, vec![scratch(target), 2, 0x12, 1, 1, scratch(first), scratch(second), 1, a + b, a, b])
            }
            Self::Move { target, source, start, count, add } => {
                (if add { ADD } else { COPY }, vec![SCRATCH, scratch(source), target, start, count])
            }
        };
        let mut words = vec![u32::from(kind) | u32::from(level) << 8];
        words.extend(fields);
        words
    }

    fn read(kind: u8, last: bool, at: &[u32]) -> Option<(Self, usize)> {
        let length = match kind {
            CLAMP | COPY | ADD => 6,
            CLEAR => 4,
            GATHER => 25,
            SLICE => 40,
            FAR_PRODUCT => 24,
            NEAR_PRODUCT => 39,
            JOIN => 12,
            _ => return None,
        };
        let words = at.get(..length)?;
        let half = |i: usize| units(words[i]) * 8;
        Some((
            match kind {
                CLAMP => Self::Clamp { target: half(1), count: words[3] },
                CLEAR => Self::Clear { count: words[3] },
                GATHER => Self::Gather { target: half(1), source: half(2), ids: units(words[3]) * 16, count: words[6], last },
                SLICE => Self::Slice { target: half(1), source: half(2), width: words[4], start: words[15], count: words[20] },
                JOIN => Self::Join { target: half(1), first: half(6), second: half(7), counts: [words[10], words[11]] },
                COPY | ADD => {
                    Self::Move { target: words[3], source: half(2), start: words[4], count: words[5], add: kind == ADD }
                }
                _ => Self::Product {
                    target: half(1),
                    source: half(2),
                    weights: units(words[3]) * 16,
                    inputs: words[5],
                    outputs: words[6],
                    near: kind == NEAR_PRODUCT,
                },
            },
            length,
        ))
    }
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn steps(program: &[u8]) -> Option<Vec<Step>> {
    let words = words_of(program);
    let mut at = 0;
    let mut steps = Vec::new();
    for (kind, level, count) in TOPOLOGY {
        for _ in 0..count {
            let rest = words.get(at..)?;
            let (step, length) = Step::read(kind, level == 22, rest)?;
            if step.words(level) != rest[..length] {
                return None;
            }
            at += length;
            steps.push(step);
        }
    }
    (*words.get(at)? & 0xff == 0).then_some(steps)
}

type Symbol = u32;
const UNKNOWN: Symbol = 0;
const ZERO: Symbol = 1;

struct Trace {
    cells: Vec<Symbol>,
    sums: HashMap<(Symbol, Symbol), Symbol>,
    next: Symbol,
}

impl Trace {
    fn new(cells: usize) -> Self {
        Self { cells: vec![UNKNOWN; cells], sums: HashMap::new(), next: 2 }
    }

    fn fresh(&mut self, count: u32) -> Vec<Symbol> {
        let first = self.next;
        self.next += count;
        (first..self.next).collect()
    }

    fn read(&self, at: u32, count: u32) -> Option<Vec<Symbol>> {
        let at = at as usize;
        let cells = self.cells.get(at..at.checked_add(count as usize)?)?;
        (!cells.contains(&UNKNOWN)).then(|| cells.to_vec())
    }

    fn write(&mut self, at: u32, values: &[Symbol]) -> Option<()> {
        let at = at as usize;
        self.cells.get_mut(at..at.checked_add(values.len())?)?.copy_from_slice(values);
        Some(())
    }

    fn sum(&mut self, a: Symbol, b: Symbol) -> Symbol {
        if a == ZERO {
            return b;
        }
        if b == ZERO {
            return a;
        }
        let next = &mut self.next;
        *self.sums.entry((a.min(b), a.max(b))).or_insert_with(|| {
            *next += 1;
            *next - 1
        })
    }

    fn sum_all(&mut self, a: &[Symbol], b: &[Symbol]) -> Option<Vec<Symbol>> {
        (a.len() == b.len()).then(|| a.iter().zip(b).map(|(&a, &b)| self.sum(a, b)).collect())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Product {
    pub(super) weights: u32,
    pub(super) inputs: u32,
    pub(super) outputs: u32,
    near: bool,
    source: Vec<Symbol>,
    result: Vec<Symbol>,
}

impl Product {
    fn fits(&self, weight_bytes: u64) -> bool {
        let bytes = u64::from(self.inputs) * u64::from(self.outputs) * 2;
        let most = if self.near { NEAR_INPUTS_MOST } else { FAR_INPUTS_MOST };
        self.inputs != 0
            && self.outputs != 0
            && self.inputs as usize <= most
            && (!self.near || self.inputs.is_multiple_of(4))
            && u64::from(self.weights) + bytes <= weight_bytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Network {
    pub(super) small: u32,
    pub(super) gathered: u32,
    pub(super) outputs: u32,
    pub(super) input_ids: u32,
    pub(super) output_ids: u32,
    pub(super) products: Vec<Product>,
}

const ENCODE: usize = 0;
const SKIP: usize = 8;
const SIDE: usize = 16;
const JOINED: usize = 24;
const JOINED_SIDE: usize = 28;
const DEEP: usize = 32;
const TURN: usize = 34;
const RISE: usize = 36;
const SPREAD: usize = 38;
const EXPAND: usize = 42;
const PRODUCTS: usize = 50;

pub(super) fn recognise(program: &[u8], scratch_halves: usize, weight_bytes: u64) -> Option<Network> {
    let mut trace = Trace::new(scratch_halves);
    let mut products: Vec<Product> = Vec::with_capacity(PRODUCTS);
    let (mut small, mut gathered, mut input_ids) = (0, Vec::new(), 0);
    let mut ended = None;
    let mut clamped = Vec::new();
    for step in steps(program)? {
        match step {
            Step::Clamp { target, count } => {
                small = count;
                clamped = trace.fresh(count);
                trace.write(target, &clamped)?;
            }
            Step::Clear { count } => trace.write(0, &vec![ZERO; count as usize])?,
            Step::Gather { target, source, ids, count, last } => {
                let held = trace.read(source, count)?;
                if last {
                    ended = Some((held, ids, count));
                    continue;
                }
                if held[..] != *clamped.get(..count as usize)? {
                    return None;
                }
                gathered = trace.fresh(count);
                trace.write(target, &gathered)?;
                input_ids = ids;
            }
            Step::Slice { target, source, width, start, count } => {
                if start.checked_add(count)? > width {
                    return None;
                }
                let held = trace.read(source.checked_add(start)?, count)?;
                trace.write(target, &held)?;
            }
            Step::Product { target, source, weights, inputs, outputs, near } => {
                let source = trace.read(source, inputs)?;
                let result = trace.fresh(outputs);
                trace.write(target, &result)?;
                products.push(Product { weights, inputs, outputs, near, source, result });
            }
            Step::Join { target, first, second, counts } => {
                let mut held = trace.read(first, counts[0])?;
                held.extend(trace.read(second, counts[1])?);
                trace.write(target, &held)?;
            }
            Step::Move { target, source, start, count, add } => {
                let mut held = trace.read(source.checked_add(start)?, count)?;
                if add {
                    let before = trace.read(target, count)?;
                    held = trace.sum_all(&before, &held)?;
                }
                trace.write(target, &held)?;
            }
        }
    }
    let (ended, output_ids, outputs) = ended?;
    let table = |at: u32, count: u32| u64::from(at) + u64::from(count) * 4 <= weight_bytes;
    let network = Network { small, gathered: gathered.len() as u32, outputs, input_ids, output_ids, products };
    (network.products.iter().all(|product| product.fits(weight_bytes))
        && network.connected(&mut trace, &gathered, &ended)?
        && table(input_ids, network.gathered)
        && table(output_ids, outputs)
        && u64::from(outputs) <= 1 << 16)
        .then_some(network)
}

impl Network {
    fn result(&self, at: usize) -> &[Symbol] {
        &self.products[at].result
    }

    fn pair(&self, first: usize) -> Vec<Symbol> {
        [self.result(first), self.result(first + 1)].concat()
    }

    fn takes(&self, at: usize, want: &[Symbol]) -> bool {
        self.products[at].source == want
    }

    fn sided(&self, trace: &mut Trace, parents: usize, side: usize, part: usize) -> Option<Vec<Symbol>> {
        let parent = self.result(parents + part / 2);
        let twin = self.result(side + (part ^ 1));
        let split = self.result(side + (part | 1)).len();
        let half = if part.is_multiple_of(2) { parent.get(..split)? } else { parent.get(split..)? };
        trace.sum_all(half, twin)
    }

    fn connected(&self, trace: &mut Trace, gathered: &[Symbol], ended: &[Symbol]) -> Option<bool> {
        let mut from = 0;
        for part in 0..PARTS {
            let inputs = self.products[ENCODE + part].inputs as usize;
            let slice = gathered.get(from..from + inputs)?;
            if !from.is_multiple_of(4) || inputs > SKIP_INPUTS_MOST || !self.takes(ENCODE + part, slice) || !self.takes(SKIP + part, slice) {
                return Some(false);
            }
            from += inputs;
        }
        let chained = from == gathered.len()
            && (0..8).all(|i| self.takes(SIDE + i, self.result(ENCODE + i)))
            && (0..4).all(|i| self.takes(JOINED + i, &self.pair(ENCODE + i * 2)))
            && (0..4).all(|i| self.takes(JOINED_SIDE + i, self.result(JOINED + i)))
            && (0..2).all(|i| self.takes(DEEP + i, &self.pair(JOINED + i * 2)))
            && (0..2).all(|i| self.takes(TURN + i, self.result(DEEP + i)))
            && (0..2).all(|i| self.takes(RISE + i, self.result(TURN + 1 - i)));
        if !chained {
            return Some(false);
        }
        for part in 0..4 {
            let want = self.sided(trace, RISE, JOINED_SIDE, part)?;
            if !self.takes(SPREAD + part, &want) {
                return Some(false);
            }
        }
        let mut whole = Vec::with_capacity(ended.len());
        let mut at = 0u32;
        let width = self.products[EXPAND].outputs;
        for part in 0..PARTS {
            let want = self.sided(trace, SPREAD, SIDE, part)?;
            let (expand, skip) = (&self.products[EXPAND + part], &self.products[SKIP + part]);
            let even = part + 1 == PARTS && expand.outputs >= width || expand.outputs == width;
            if !at.is_multiple_of(4) || !even || expand.outputs != skip.outputs || !self.takes(EXPAND + part, &want) {
                return Some(false);
            }
            at += expand.inputs;
            whole.extend(trace.sum_all(&expand.result, &skip.result)?);
        }
        Some(whole == ended)
    }
}

#[derive(Default)]
struct Arena {
    held: Vec<Range<usize>>,
    peak: usize,
}

impl Arena {
    fn take(&mut self, count: usize) -> usize {
        let mut at = 0;
        let mut index = 0;
        for (i, range) in self.held.iter().enumerate() {
            if range.start >= at + count {
                break;
            }
            at = range.end;
            index = i + 1;
        }
        self.held.insert(index, at..at + count);
        self.peak = self.peak.max(at + count);
        at
    }

    fn free(&mut self, at: usize) {
        self.held.retain(|range| range.start != at);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Operation {
    kind: u16,
    target: u16,
    a: u16,
    b: u16,
}

#[derive(Clone, Copy)]
enum Source {
    Input(u16),
    Constant(u16),
    Value(usize),
}

struct Value {
    kind: u16,
    sources: [Source; 2],
    pass: usize,
}

const ONE_SOURCE: [u16; 2] = [8, 11];
const TWO_SOURCES: [u16; 6] = [3, 4, 5, 6, 9, 10];
const TAKE: u16 = 2;

pub(super) struct Features {
    pub(super) inputs: u32,
    passes: usize,
    values: Vec<Value>,
    small: Vec<Option<Source>>,
}

fn packed(table: &[u16], at: usize) -> Option<u16> {
    Some(*table.get(at)? >> 8 | *table.get(at + 1)? << 8)
}

impl Features {
    pub(super) fn read(table: &[u16], header: usize, small: usize) -> Option<Self> {
        let [inputs, constants, lanes, passes] = *table.get(header..header + 4)? else { return None };
        let (lanes, passes) = (usize::from(lanes), usize::from(passes));
        if lanes == 0 || lanes > FEATURE_LANES_MOST || !lanes.is_power_of_two() || passes == 0 || passes + 2 > PASSES {
            return None;
        }
        let (inputs, constants) = (usize::from(inputs), usize::from(constants));
        let first_constant = inputs.next_multiple_of(4);
        let mut held = HashMap::<usize, Source>::new();
        held.extend((0..inputs).map(|i| (i, Source::Input(i as u16))));
        for i in 0..constants {
            held.insert(first_constant + i, Source::Constant(*table.get(i)?));
        }
        let programs = FEATURE_THREADS / lanes;
        let mut cursors = Vec::with_capacity(programs);
        for program in 0..programs {
            let at = usize::from(*table.get(header + 8 + program)?);
            cursors.push((at + 1, usize::from(*table.get(header + at)?)));
        }
        let mut out = Self { inputs: inputs as u32, passes, values: Vec::new(), small: vec![None; small] };
        for pass in 0..passes {
            let mut written = HashMap::new();
            let mut taken = Vec::new();
            for cursor in cursors.iter_mut().filter(|(_, count)| pass < *count).map(|(cursor, _)| cursor) {
                let instructions = *table.get(header + *cursor)?;
                *cursor += 1;
                for _ in 0..instructions {
                    let aligned = cursor.next_multiple_of(8);
                    let at = header + aligned;
                    let kind = *table.get(at)? & 0xff;
                    let target = usize::from(packed(table, at)?);
                    let count = usize::from(packed(table, at + 1)?);
                    let sources = if kind == TAKE || TWO_SOURCES.contains(&kind) {
                        2
                    } else if ONE_SOURCE.contains(&kind) {
                        1
                    } else {
                        return None;
                    };
                    if count == 0 || count > lanes {
                        return None;
                    }
                    for lane in 0..count {
                        let word = |i: usize| packed(table, at + 2 + lane * sources + i).map(usize::from);
                        if kind == TAKE {
                            let source = *held.get(&word(1)?)?;
                            taken.push((word(0)?, source));
                            continue;
                        }
                        let first = *held.get(&word(0)?)?;
                        let second = if sources == 2 { *held.get(&word(1)?)? } else { first };
                        let value = out.values.len();
                        out.values.push(Value { kind, sources: [first, second], pass });
                        if written.insert(target + 4 * lane, value).is_some() {
                            return None;
                        }
                    }
                    *cursor = sources * count + (aligned | 3);
                }
            }
            for value in out.values.iter().filter(|value| value.pass == pass) {
                let same_pass = |source: &Source| matches!(source, Source::Value(at) if out.values[*at].pass == pass);
                if value.sources.iter().any(same_pass) {
                    return None;
                }
            }
            for (to, source) in taken {
                *out.small.get_mut(to)? = Some(source);
            }
            held.extend(written.into_iter().map(|(at, value)| (at, Source::Value(value))));
        }
        Some(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub(super) bytes: Vec<u8>,
    pub(super) cells: usize,
    pub(super) trunk_halves: u32,
    pub(super) outputs: u32,
}

struct Matrix {
    product: usize,
    source: usize,
    target: u32,
    addend: u32,
}

#[derive(Default)]
struct Schedule {
    arena: Arena,
    levels: Vec<Vec<Matrix>>,
}

impl Schedule {
    fn block(&mut self, network: &Network, products: &[usize]) -> Vec<(usize, usize)> {
        let count = products.iter().map(|&at| network.products[at].outputs as usize).sum();
        let mut at = self.arena.take(count);
        let mut placed = Vec::new();
        for &product in products {
            placed.push((product, at));
            at += network.products[product].outputs as usize;
        }
        placed
    }
}

fn place(placed: &[(usize, usize)], product: usize) -> usize {
    placed.iter().find(|(at, _)| *at == product).map_or(0, |(_, cell)| *cell)
}

fn first(placed: &[(usize, usize)]) -> usize {
    placed.first().map_or(0, |(_, cell)| *cell)
}

fn swapped(first: usize, count: usize) -> Vec<usize> {
    (0..count).map(|i| first + (i ^ 1)).collect()
}

fn trunk(network: &Network, arena: Arena, features_at: usize, spread_at: u32) -> Schedule {
    let mut out = Schedule { arena, levels: Vec::new() };
    let inside = |placed: &[(usize, usize)], source: &dyn Fn(usize) -> usize, addend: Option<usize>| -> Vec<Matrix> {
        let mut at = 0;
        placed
            .iter()
            .map(|&(product, target)| {
                let addend = addend.map_or(NO_ADDEND, |cell| (cell + at) as u32);
                at += network.products[product].outputs as usize;
                Matrix { product, source: source(product), target: target as u32, addend }
            })
            .collect()
    };
    let in_order = |first: usize, count: usize| (first..first + count).collect::<Vec<_>>();
    let mut starts = vec![0];
    for part in 0..PARTS {
        starts.push(starts[part] + network.products[ENCODE + part].inputs as usize);
    }

    let encode = out.block(network, &in_order(ENCODE, 8));
    out.levels.push(inside(&encode, &|product| features_at + starts[product - ENCODE], None));
    out.arena.free(features_at);

    let side = out.block(network, &swapped(SIDE, 8));
    let joined = out.block(network, &in_order(JOINED, 4));
    let mut level = inside(&side, &|product| place(&encode, product - SIDE + ENCODE), None);
    level.extend(inside(&joined, &|product| place(&encode, (product - JOINED) * 2 + ENCODE), None));
    out.levels.push(level);
    out.arena.free(first(&encode));

    let joined_side = out.block(network, &swapped(JOINED_SIDE, 4));
    let deep = out.block(network, &in_order(DEEP, 2));
    let mut level = inside(&joined_side, &|product| place(&joined, product - JOINED_SIDE + JOINED), None);
    level.extend(inside(&deep, &|product| place(&joined, (product - DEEP) * 2 + JOINED), None));
    out.levels.push(level);
    out.arena.free(first(&joined));

    let turn = out.block(network, &swapped(TURN, 2));
    out.levels.push(inside(&turn, &|product| place(&deep, product - TURN + DEEP), None));
    out.arena.free(first(&deep));

    let rise = out.block(network, &in_order(RISE, 2));
    let turned = |product: usize| place(&turn, TURN + 1 - (product - RISE));
    out.levels.push(inside(&rise, &turned, Some(first(&joined_side))));
    out.arena.free(first(&turn));
    out.arena.free(first(&joined_side));

    let mut from = first(&rise);
    let mut target = TO_TRUNK + spread_at;
    let mut addend = first(&side);
    let mut level = Vec::new();
    for product in SPREAD..SPREAD + 4 {
        level.push(Matrix { product, source: from, target, addend: addend as u32 });
        from += network.products[product].inputs as usize;
        addend += network.products[product].outputs as usize;
        target += network.products[product].outputs;
    }
    out.levels.push(level);
    out
}

fn order(table: &[u8], count: usize) -> Option<Vec<usize>> {
    let ids: Vec<usize> = words_of(table.get(..count * 4)?).into_iter().map(|id| id as usize).collect();
    let mut seen = vec![false; count];
    for &id in &ids {
        if std::mem::replace(seen.get_mut(id)?, true) {
            return None;
        }
    }
    Some(ids)
}

struct Placed {
    arena: Arena,
    passes: Vec<Vec<Operation>>,
    features_at: usize,
}

fn place_features(features: &Features, ids: &[usize]) -> Option<Placed> {
    let wanted: Vec<Source> = ids.iter().map(|&id| features.small.get(id).copied().flatten()).collect::<Option<_>>()?;
    let last_pass = features.passes + 1;
    let mut loaded = HashMap::<(bool, u16), usize>::new();
    let mut lives: Vec<usize> = vec![0; features.values.len()];
    let mut loads: Vec<(Operation, usize)> = Vec::new();
    let mut touch = |source: Source, pass: usize, lives: &mut Vec<usize>| match source {
        Source::Value(at) => lives[at] = lives[at].max(pass),
        Source::Input(a) | Source::Constant(a) => {
            let constant = matches!(source, Source::Constant(_));
            let index = *loaded.entry((constant, a)).or_insert_with(|| {
                loads.push((Operation { kind: u16::from(constant), target: 0, a, b: 0 }, 0));
                loads.len() - 1
            });
            loads[index].1 = loads[index].1.max(pass);
        }
    };
    for &source in &wanted {
        touch(source, last_pass, &mut lives);
    }
    for (at, value) in features.values.iter().enumerate().rev() {
        if lives[at] != 0 {
            value.sources.iter().for_each(|&source| touch(source, value.pass + 1, &mut lives));
        }
    }
    let mut arena = Arena::default();
    let mut passes: Vec<Vec<Operation>> = vec![Vec::new(); last_pass + 1];
    let mut ending: Vec<Vec<usize>> = vec![Vec::new(); last_pass + 1];
    for (operation, last) in &mut loads {
        let cell = arena.take(1);
        operation.target = cell as u16;
        ending[*last].push(cell);
        passes[0].push(*operation);
    }
    let mut cells = vec![0usize; features.values.len()];
    let cell_of = |source: Source, cells: &[usize]| match source {
        Source::Value(at) => cells[at] as u16,
        Source::Input(a) => loads[loaded[&(false, a)]].0.target,
        Source::Constant(a) => loads[loaded[&(true, a)]].0.target,
    };
    for pass in 1..last_pass {
        for (at, value) in features.values.iter().enumerate().filter(|(_, value)| value.pass + 1 == pass) {
            if lives[at] == 0 {
                continue;
            }
            cells[at] = arena.take(1);
            ending[lives[at]].push(cells[at]);
            let [a, b] = value.sources.map(|source| cell_of(source, &cells));
            passes[pass].push(Operation { kind: value.kind, target: cells[at] as u16, a, b });
        }
        for cell in std::mem::take(&mut ending[pass]) {
            arena.free(cell);
        }
    }
    let features_at = arena.take(wanted.len());
    for (i, &source) in wanted.iter().enumerate() {
        passes[last_pass].push(Operation { kind: TAKE, target: (features_at + i) as u16, a: cell_of(source, &cells), b: i as u16 });
    }
    for cell in std::mem::take(&mut ending[last_pass]) {
        arena.free(cell);
    }
    Some(Placed { arena, passes, features_at })
}

pub(super) fn plan(network: &Network, features: &Features, input_ids: &[u8], output_ids: &[u8]) -> Option<Plan> {
    if network.products.len() != PRODUCTS || features.small.len() != network.small as usize {
        return None;
    }
    let ids = order(input_ids, network.gathered as usize)?;
    let picks = order(output_ids, network.outputs as usize)?;
    let placed = place_features(features, &ids)?;
    let spread_at = network.gathered.next_multiple_of(4);
    let schedule = trunk(network, placed.arena, placed.features_at, spread_at);
    if schedule.arena.peak > CELLS || schedule.levels.len() > LEVELS || schedule.levels.iter().map(Vec::len).sum::<usize>() > MATRICES {
        return None;
    }

    let operations = placed.passes.iter().map(Vec::len).sum::<usize>();
    let scatter_at = OPERATIONS_AT + operations * 8;
    let mut words = vec![
        placed.passes.len() as u32,
        schedule.levels.len() as u32,
        network.outputs,
        network.products[EXPAND].outputs,
        OPERATIONS_AT as u32,
        scatter_at as u32,
        0,
        0,
    ];
    let mut start = 0;
    for pass in &placed.passes {
        words.extend([start, pass.len() as u32, 0, 0]);
        start += pass.len() as u32;
    }
    words.resize(8 + PASSES * 4, 0);
    let mut start = 0;
    let mut matrices = Vec::new();
    for level in &schedule.levels {
        let mut outputs = 0;
        for matrix in level {
            let product = &network.products[matrix.product];
            matrices.extend([
                product.weights,
                product.inputs,
                product.outputs,
                u32::from(product.near),
                matrix.source as u32,
                matrix.target,
                matrix.addend,
                outputs,
            ]);
            outputs += product.outputs;
        }
        words.extend([start, level.len() as u32, outputs, 0]);
        start += level.len() as u32;
    }
    words.resize(8 + (PASSES + LEVELS) * 4, 0);
    words.extend(matrices);
    words.resize(8 + (PASSES + LEVELS) * 4 + MATRICES * 8, 0);
    let (mut skip_at, mut expand_at, mut output_at) = (0, spread_at, 0);
    for part in 0..PARTS {
        let (skip, expand) = (&network.products[SKIP + part], &network.products[EXPAND + part]);
        words.extend([skip.weights, skip.inputs, skip_at, skip.outputs, expand.weights, expand.inputs, expand_at, output_at]);
        skip_at += skip.inputs;
        expand_at += expand.inputs;
        output_at += expand.outputs;
    }
    let mut bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    bytes.resize(OPERATIONS_AT, 0);
    for operation in placed.passes.iter().flatten() {
        for half in [operation.kind, operation.target, operation.a, operation.b] {
            bytes.extend(half.to_le_bytes());
        }
    }
    let mut scatter = vec![0u16; picks.len()];
    for (to, &from) in picks.iter().enumerate() {
        scatter[from] = to as u16;
    }
    bytes.extend(scatter.into_iter().flat_map(u16::to_le_bytes));
    bytes.resize(bytes.len().next_multiple_of(16), 0);
    Some(Plan { bytes, cells: schedule.arena.peak, trunk_halves: expand_at, outputs: network.outputs })
}

pub(super) fn feature_table(program: &[u8]) -> Option<usize> {
    let words = words_of(program.get(..28)?);
    let table = words[4];
    let want = [u32::from(FEATURES), RESULT, 0, WEIGHTS, units(table) << 7 | WEIGHTS, SCRATCH];
    (words[..6] == want && words[6] & 0xff == 0).then(|| units(table) as usize * 8)
}
