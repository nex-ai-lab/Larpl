use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};

use larp_gpu::char_graph::{self as fused, Bound, Found, JOBS, Job, Key, Model, Outcome, Range, Reserved, Slot, count};

use crate::hooks::PHASE_BASE;

const CALLBACK: usize = 0xd3_ac60;
const JOB_BANKS: usize = 0x98f_c320;
const JOB_BANK_BYTES: usize = 0x1_a000;
const JOB_BYTES: usize = 0x68;
const JOB_COUNTS: usize = 0x993_0320;
const JOB_WRITER: usize = 0x993_032c;
const RUNNING_BANK: usize = 0x993_0330;
const RUNNING_COUNT: usize = 0x993_0334;
const RUNNING_ASYNC: usize = 0x993_0500;
const WEIGHT_SLOTS: usize = 0x98f_b700;
const WEIGHT_SLOT_BYTES: usize = 0x30;
const WEIGHT_SLOTS_MOST: u32 = 0x40;
const WEIGHTS_A_JOB: usize = 4;
const SPANS_MOST: usize = 2 * JOBS;
const VIEW_TRANSITIONS: usize = 0x3ef_c9f0;
const CONTEXT: usize = 0x12a8;
const PROGRAM_MOST: usize = 1 << 16;
const HALVES: u32 = 0x7_0007;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on(std::env::var("LARP_CHARGRAPH_FUSE").ok().as_deref());
        if on {
            larp_hle::modules::lifecycle::log_at_exit(fused::report);
        }
        tracing::info!(on, "character graph: two dispatches (LARP_CHARGRAPH_FUSE)");
        on
    })
}

fn on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|value| !["0", "off", "false", "no"].iter().any(|off| value.eq_ignore_ascii_case(off)))
}

unsafe fn read<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

unsafe fn write<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

pub(crate) fn claim(task: usize) {
    let base = PHASE_BASE.load(Relaxed);
    if task == 0 || base == 0 || !enabled() {
        return;
    }
    unsafe { claim_record(read(task), base + CALLBACK) }
}

unsafe fn claim_record(record: usize, callback: usize) {
    if record != 0 && unsafe { read::<usize>(record + 8) } == callback {
        unsafe { write(record + 8, phase as extern "system" fn(usize) as usize) };
    }
}

macro_rules! title {
    ($base:expr, $rva:literal, ($($kind:ty),*) $(-> $result:ty)?, $($argument:expr),*) => {
        std::mem::transmute::<usize, unsafe extern "system" fn($($kind),*) $(-> $result)?>($base + $rva)($($argument),*)
    };
}

extern "system" fn phase(this: usize) {
    let base = PHASE_BASE.load(Relaxed);
    let Some(tls) = larp_loader::title_tls_block() else {
        return unsafe { title!(base, 0xd3_ac60, (usize), this) };
    };
    unsafe {
        title!(base, 0x36_9a80, (usize, u32, u8), this, 0x24, 1);
        let context: usize = read(tls + CONTEXT);
        title!(base, 0x500_3ee0, (usize), this + 0x780);
        title!(base, 0x36_9a50, (usize, u32), read(tls + CONTEXT), 0x15);
        if read::<u8>(base + 0x852_84b4) == 0 {
            title!(base, 0x52d_22e0, (usize, u32), context, 0xf);
            let view = read::<i32>(base + 0xa21_0d14) as isize as usize;
            let scale: f32 = read((base + 0x918_8cd0 + 0x228).wrapping_add(view.wrapping_mul(0x1_1e50)));
            title!(base, 0x28f_9850, (f32), scale);
            title!(base, 0x4fa_7ab0, (usize), context);
            write(base + 0x852_84b4, 1u8);
        }
        let texture = title!(base, 0x50c_c950, () -> usize,);
        if read::<u16>(texture + 0x12).wrapping_sub(1) < read::<u16>(base + 0xa94_3ab8) {
            let view: usize = read(texture + 0x28);
            let mut range = [0u16; 4];
            range[..3].copy_from_slice(&read::<[u16; 3]>(view + 0x12));
            let list: usize = read(tls + CONTEXT);
            write(list + 0x1_21a4, 1u8);
            title!(base, 0x4db_ce00, (usize, usize, usize, *const u16, u16), list, 0, texture, range.as_ptr(), 0x103);
        }
        title!(base, 0x10_25a0, (),);
        title!(base, 0x3c_9760, (u32), 0);
        title!(base, 0x249_d0f0, (u8, usize, u32), 1, context, 0x6555_5136);
        let asynchronous = title!(base, 0x1f9_1a10, () -> u8,);
        graph(base, tls, asynchronous);
        title!(base, 0x249_d1a0, (usize, u32), context, 0x6555_5136);
        let view = read::<i32>(base + 0xa21_0d14) as isize as usize;
        title!(base, 0x500_3f30, (usize, u8), (base + 0xa94_bbb0).wrapping_add(view.wrapping_mul(0x730)), 1);
        title!(base, 0x545_bfa0, (),);
        title!(base, 0x337_c5d0, (),);
        title!(base, 0x52d_22e0, (usize, u32), context, 1);
        title!(base, 0x35d_6320, (u32), 0);
        title!(base, 0x4fa_7ab0, (usize), context);
        title!(base, 0x121_7ca0, (),);
        title!(base, 0x1d2_6950, (),);
        title!(base, 0x25e_4f60, (),);
        title!(base, 0x39e_a440, (),);
        title!(base, 0x338_2da0, (),);
        title!(base, 0xcf_d9e0, (),);
        title!(base, 0x117_07d0, (),);
        title!(base, 0x11_f840, (),);
        title!(base, 0xb5_c790, (),);
        title!(base, 0x32a_f080, (),);
        title!(base, 0x500_4160, (),);
    }
}

unsafe fn graph(base: usize, tls: usize, asynchronous: u8) {
    if unsafe { !fuse(base, tls, asynchronous) } {
        unsafe { title!(base, 0x4e7_f410, (u8), asynchronous) };
    }
}

unsafe fn fuse(base: usize, tls: usize, asynchronous: u8) -> bool {
    unsafe {
        let checked = fused::keep_live(|index| read(weight_slot(base, index) + 0x10));
        let bank = read::<u32>(base + JOB_WRITER) ^ 1;
        if bank > 1 {
            return false;
        }
        let jobs: u32 = read(base + JOB_COUNTS + bank as usize * 4);
        if jobs == 0 {
            return false;
        }
        let context: usize = read(tls + CONTEXT);
        let refused = if asynchronous != 0 {
            Some(Outcome::AsyncList)
        } else if !matches!(read::<u8>(context + 0x1_2295), 1 | 2) {
            Some(Outcome::OtherContext)
        } else {
            (!checked).then_some(Outcome::ModelLockContended)
        };
        if let Some(outcome) = refused {
            count(outcome, jobs);
            return false;
        }
        let first = base + JOB_BANKS + bank as usize * JOB_BANK_BYTES;
        let taken = take(base, first, jobs as usize, |shape, key| known(base, context, shape, key));
        if taken.count == 0 {
            return false;
        }
        let outcome = record(base, context, [bank, jobs], taken.jobs, &taken.places[..taken.count]);
        count(outcome, taken.count as u32);
        outcome == Outcome::Fused && taken.count == jobs as usize
    }
}

struct Taken<M> {
    jobs: [Option<Bind<M>>; JOBS],
    places: [usize; JOBS],
    count: usize,
}

struct Bind<M> {
    model: M,
    input: Range,
    output: Range,
}

unsafe fn take<M>(base: usize, first: usize, jobs: usize, mut find: impl FnMut(&Shape, Key) -> Result<M, Outcome>) -> Taken<M> {
    let mut taken = Taken { jobs: [const { None }; JOBS], places: [0; JOBS], count: 0 };
    let mut earlier = Earlier::new();
    for place in (0..jobs).map(|at| first + at * JOB_BYTES) {
        if let Some(outcome) = unsafe { passed_over(place) } {
            count(outcome, 1);
            continue;
        }
        let spans = unsafe { Spans::of(base, place) };
        let clear = spans.as_ref().is_some_and(|spans| earlier.apart_from(spans));
        let full = taken.count == JOBS;
        let find_when_clear = |shape: &Shape, key| match (full, clear) {
            (true, _) => Err(Outcome::TooManyJobs),
            (_, false) => Err(Outcome::OverlappingOrAliasedJobs),
            _ => find(shape, key),
        };
        let job = unsafe { resolve(base, place, find_when_clear) };
        match job {
            Ok(job) => {
                taken.jobs[taken.count] = Some(job);
                taken.places[taken.count] = place;
                taken.count += 1;
            }
            Err(outcome) => count(outcome, 1),
        }
        earlier.add(spans);
    }
    taken
}

unsafe fn passed_over(job: usize) -> Option<Outcome> {
    unsafe {
        if read::<usize>(job) == 0 {
            Some(Outcome::NoModel)
        } else if read::<u8>(job + 0x64) != 0 {
            Some(Outcome::JobAlreadyStarted)
        } else if read::<usize>(job + 0x10) == 0 || read::<usize>(job + 0x28) == 0 {
            Some(Outcome::MissingJobViews)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Spans {
    input: Range,
    weights: [Range; WEIGHTS_A_JOB],
    output: Range,
}

impl Spans {
    unsafe fn of(base: usize, job: usize) -> Option<Self> {
        unsafe {
            let model: usize = read(job);
            let used = |view: usize, declared: usize| {
                let mut range = place(view)?;
                let bytes = u64::from(read::<[u32; 2]>(model + declared).into_iter().max()?);
                range.bytes = if bytes == 0 { range.bytes } else { range.bytes.min(bytes) };
                Some(range)
            };
            let mut spans = Self { input: used(job + 0x10, 0x40)?, output: used(job + 0x28, 0x48)?, ..Self::default() };
            let ids: usize = read(model + 0x98);
            let count = read::<u32>(model + 0x60) as usize;
            for (at, weights) in spans.weights.get_mut(..count)?.iter_mut().enumerate() {
                *weights = weights_of(base, (ids != 0).then(|| read(ids + at * 4))?).ok()?.1;
            }
            Some(spans)
        }
    }

    fn apart(&self, other: &Self) -> bool {
        let touches = |output: &Range, job: &Self| {
            job.weights.iter().chain([&job.input, &job.output]).any(|range| range.overlaps(output))
        };
        !touches(&self.output, other) && !touches(&other.output, self)
    }
}

struct Earlier {
    jobs: [Spans; SPANS_MOST],
    count: usize,
    unclear: bool,
}

impl Earlier {
    fn new() -> Self {
        Self { jobs: [Spans::default(); SPANS_MOST], count: 0, unclear: false }
    }

    fn apart_from(&self, spans: &Spans) -> bool {
        !self.unclear && self.jobs[..self.count].iter().all(|earlier| earlier.apart(spans))
    }

    fn add(&mut self, spans: Option<Spans>) {
        match (spans, self.jobs.get_mut(self.count)) {
            (Some(spans), Some(to)) => {
                *to = spans;
                self.count += 1;
            }
            _ => self.unclear = true,
        }
    }
}

unsafe fn record(
    base: usize,
    context: usize,
    [bank, count]: [u32; 2],
    jobs: [Option<Bind<Arc<Bound>>>; JOBS],
    places: &[usize],
) -> Outcome {
    unsafe {
        let jobs = jobs.map(|job| job.map(|Bind { model, input, output }| Job { model, input, output }));
        let reserved = match Reserved::new(jobs) {
            Ok(reserved) => reserved,
            Err(outcome) => return outcome,
        };
        if !fused::takes(open(base, context)) {
            return Outcome::NoDirectList;
        }
        write(base + RUNNING_ASYNC, 0u8);
        write(base + RUNNING_BANK, bank);
        write(base + RUNNING_COUNT, count);
        let commands = title!(base, 0x4e6_b090, (usize) -> usize, context);
        let banks = base + JOB_BANKS;
        title!(base, 0x8c_f630, (usize, *const usize, usize), context, &raw const banks, base + VIEW_TRANSITIONS);
        let started = places.iter().all(|&job| {
            let (mut scratch, mut small) = (0u32, 0u32);
            title!(base, 0x4e8_9820, (usize, usize, *mut u32, *mut u32) -> u8, commands, job, &raw mut scratch, &raw mut small) != 0
        });
        if !started || !reserved.record(open(base, context)) {
            places.iter().for_each(|job| write(job + 0x64, 0u8));
            return if started { Outcome::ListClosed } else { Outcome::TitleRefusedJob };
        }
        title!(base, 0x5_75f0, (usize), context);
        Outcome::Fused
    }
}

unsafe fn open(base: usize, context: usize) -> usize {
    unsafe {
        title!(base, 0x4e3_4020, (usize), context + 0x1_2780);
        if read::<usize>(context + 0x1_27c8) == 0 {
            title!(base, 0x18_8430, (usize), context + 0x1_2780);
        }
        read(context + 0x1_27c8)
    }
}

unsafe fn place(view: usize) -> Option<Range> {
    unsafe {
        let object: usize = read(view);
        if object == 0 {
            return None;
        }
        let buffer: usize = read(object + 8);
        if buffer == 0 {
            return None;
        }
        let offset = u64::from(read::<u32>(view + 0x10) & 0x3fff_ffff);
        let bytes = u64::from(read::<u32>(buffer + 8)) * u64::from(read::<u16>(buffer + 0xc));
        let address: u64 = read(buffer + 0x18);
        let left = bytes.checked_sub(offset).filter(|left| *left != 0 && address != 0)?;
        Some(Range { address: address + offset, bytes: left })
    }
}

fn weight_slot(base: usize, index: u32) -> usize {
    base + WEIGHT_SLOTS + index as usize * WEIGHT_SLOT_BYTES
}

unsafe fn weights_of(base: usize, index: u32) -> Result<(Slot, Range), Outcome> {
    if index >= WEIGHT_SLOTS_MOST {
        return Err(Outcome::WeightIdOutOfRange);
    }
    let slot = weight_slot(base, index);
    let (asset, range) = unsafe { (read(slot + 0x10), place(slot + 0x18)) };
    match range {
        Some(range) if asset != 0 => Ok((Slot { index, asset }, range)),
        _ => Err(Outcome::MissingJobViews),
    }
}

unsafe fn resolve<M>(base: usize, job: usize, find: impl FnOnce(&Shape, Key) -> Result<M, Outcome>) -> Result<Bind<M>, Outcome> {
    unsafe {
        let input = place(job + 0x10).ok_or(Outcome::MissingJobViews)?;
        let output = place(job + 0x28).ok_or(Outcome::MissingJobViews)?;
        let shape = Shape::of(read(job)).ok_or(Outcome::OtherModelShape)?;
        let (features, table) = weights_of(base, shape.weights[0])?;
        let (matrices, weights) = weights_of(base, shape.weights[1])?;
        let key = Key { identity: read(shape.program + 0x48), slots: [features, matrices], weights, table };
        Ok(Bind { model: find(&shape, key)?, input, output })
    }
}

unsafe fn known(base: usize, context: usize, shape: &Shape, key: Key) -> Result<Arc<Bound>, Outcome> {
    match fused::find(&key) {
        Found::Ready(model) => Ok(model),
        Found::Left(outcome) => Err(outcome),
        Found::Unknown => unsafe {
            let list = open(base, context);
            if !fused::takes(list) {
                return Err(Outcome::NoDirectList);
            }
            let outcome = fused::bind(list, shape.model(key).ok_or(Outcome::OtherModelShape)?);
            if outcome == Outcome::FirstSightQueued {
                title!(base, 0x5_75f0, (usize), context);
            }
            Err(outcome)
        },
    }
}

struct Shape {
    features: usize,
    program: usize,
    weights: [u32; 2],
    scratch_bytes: u32,
    input_bytes: u32,
    output_bytes: u32,
}

impl Shape {
    unsafe fn of(model: usize) -> Option<Self> {
        unsafe {
            let nodes = model + 0x10;
            let last: usize = read(nodes + 0x20);
            if last == 0 || read::<usize>(last + 0x20) != 0 {
                return None;
            }
            let [features, program]: [usize; 2] = [read(nodes), read(last)];
            let halves = read::<u32>(model + 0x50) == HALVES;
            if features == 0 || program == 0 || !halves || read::<u32>(model + 0x60) != 2 {
                return None;
            }
            let (scratch, weights): (usize, usize) = (read(model + 0x80), read(model + 0x98));
            if scratch == 0 || weights == 0 || read::<[u32; 2]>(scratch) != [u32::MAX; 2] {
                return None;
            }
            Some(Self {
                features,
                program,
                weights: read(weights),
                scratch_bytes: read(model + 0x54),
                input_bytes: read(model + 0x40),
                output_bytes: read(model + 0x48),
            })
        }
    }

    unsafe fn model(&self, key: Key) -> Option<Model> {
        unsafe {
            Some(Model {
                key,
                features: bytes_of(self.features)?,
                program: bytes_of(self.program)?,
                scratch_halves: self.scratch_bytes as usize / 2,
                inputs: self.input_bytes / 2,
                outputs: self.output_bytes / 2,
            })
        }
    }
}

unsafe fn bytes_of(blob: usize) -> Option<Vec<u8>> {
    unsafe {
        let bytes = read::<u32>(blob + 0x10) as usize;
        let from: usize = read(blob + 0x18);
        (from != 0 && bytes <= PROGRAM_MOST).then(|| std::slice::from_raw_parts(from as *const u8, bytes).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at<T>(held: &T) -> usize {
        std::ptr::from_ref(held) as usize
    }

    #[test]
    fn only_the_switched_off_values_turn_it_off() {
        assert!([None, Some("1"), Some("on"), Some("")].into_iter().all(on));
        assert!(![Some("0"), Some("0 "), Some("OFF"), Some("false"), Some("no")].into_iter().any(on));
    }

    #[test]
    fn only_the_graph_callback_is_taken_over() {
        let mut record = [7usize, 0x1000, 9, 10];
        let place = record.as_mut_ptr() as usize;
        unsafe { claim_record(place, 0x2000) };
        assert_eq!(record, [7, 0x1000, 9, 10]);
        unsafe { claim_record(place, 0x1000) };
        assert_eq!(record, [7, phase as extern "system" fn(usize) as usize, 9, 10]);
        unsafe { claim_record(0, 0x1000) };
    }

    #[test]
    fn a_view_is_the_rest_of_its_buffer_from_its_offset() {
        let mut buffer = [0u64, 100 | 2 << 32, 0, 0x5000];
        let object = [0u64, at(&buffer) as u64];
        let view = |offset: u64| [at(&object) as u64, 0, offset | 0xc000_0000];
        assert_eq!(unsafe { place(at(&view(0))) }, Some(Range { address: 0x5000, bytes: 200 }));
        assert_eq!(unsafe { place(at(&view(64))) }, Some(Range { address: 0x5040, bytes: 136 }));
        assert_eq!(unsafe { place(at(&view(200))) }, None);
        assert_eq!(unsafe { place(at(&view(201))) }, None);
        assert_eq!(unsafe { place(at(&[0u64; 3])) }, None);
        buffer[3] = 0;
        let object = [0u64, at(&buffer) as u64];
        assert_eq!(unsafe { place(at(&[at(&object) as u64, 0, 0])) }, None);
    }

    fn model(node: &[u64; 5], blob: &[u64; 10], ids: &[[u32; 2]; 2]) -> [u32; 56] {
        let mut model = [0u32; 56];
        let mut long = |at: usize, value: usize| {
            model[at / 4] = value as u32;
            model[at / 4 + 1] = (value as u64 >> 32) as u32;
        };
        long(0x10, at(blob));
        long(0x30, at(node));
        long(0x80, at(&ids[0]));
        long(0x98, at(&ids[1]));
        model[0x40 / 4] = 318;
        model[0x48 / 4] = 30_924;
        model[0x50 / 4] = HALVES;
        model[0x54 / 4] = 95_712;
        model[0x60 / 4] = 2;
        model
    }

    #[test]
    fn a_model_of_another_shape_is_left_to_the_title() {
        let code = [1u32, 2, 3];
        let blob = [0u64, 0, 12, at(&code) as u64, 0, 0, 0, 0, 0, 77];
        let node = [at(&blob) as u64, 0, 0, 0, 0];
        let ids = [[u32::MAX; 2], [0, 5]];
        let right = model(&node, &blob, &ids);
        let shape = unsafe { Shape::of(at(&right)) }.unwrap();
        assert_eq!((shape.weights, shape.program, unsafe { read::<u64>(shape.program + 0x48) }), ([0, 5], at(&blob), 77));
        let made = unsafe { shape.model(Key::default()) }.unwrap();
        assert_eq!((made.scratch_halves, made.inputs, made.outputs), (47_856, 159, 15_462));
        assert_eq!(made.program, code.map(u32::to_le_bytes).concat());
        for (word, value) in [(0x60 / 4, 1), (0x50 / 4, 0x7_0006), (0x30 / 4, 0)] {
            let mut other = right;
            other[word] = value;
            if word == 0x30 / 4 {
                other[word + 1] = 0;
            }
            assert!(unsafe { Shape::of(at(&other)) }.is_none(), "word {word}");
        }
        let longer = [at(&blob) as u64, 0, 0, 0, at(&node) as u64];
        assert!(unsafe { Shape::of(at(&model(&longer, &blob, &ids))) }.is_none());
        let shared = [[3, u32::MAX], [0, 5]];
        assert!(unsafe { Shape::of(at(&model(&node, &blob, &shared))) }.is_none());
    }

    const PAGE: u64 = 0x10_0000;

    struct View {
        _buffer: Box<[u64; 4]>,
        object: Box<[u64; 2]>,
    }

    impl View {
        fn new(address: u64, bytes: u64) -> Self {
            let buffer = Box::new([0, bytes / 4 | 4 << 32, 0, address]);
            let object = Box::new([0, at(&*buffer) as u64]);
            Self { _buffer: buffer, object }
        }

        fn from(&self, offset: u64) -> [u64; 3] {
            [at(&*self.object) as u64, 0, offset]
        }
    }

    struct Title {
        image: Vec<u64>,
        shared: View,
        weights: Vec<View>,
        blob: Box<[u64; 10]>,
        node: Box<[u64; 5]>,
        ids: Vec<Box<[[u32; 2]; 2]>>,
        models: Vec<Box<[u32; 56]>>,
        jobs: Vec<[u64; JOB_BYTES / 8]>,
    }

    const CHARACTER: ([u32; 4], u32) = ([318, 320, 30_924, 30_928], 2);
    const SECOND_FAMILY: ([u32; 4], u32) = ([316, 320, 7_722, 7_744], 1);

    impl Title {
        fn new() -> Self {
            let blob = Box::new([0u64, 0, 0, 0, 0, 0, 0, 0, 0, 77]);
            let mut title = Self {
                image: vec![0; (WEIGHT_SLOTS + WEIGHT_SLOTS_MOST as usize * WEIGHT_SLOT_BYTES) / 8],
                shared: View::new(PAGE, PAGE),
                weights: (0..4).map(|slot| View::new((10 + slot) * PAGE, 4096)).collect(),
                node: Box::new([at(&*blob) as u64, 0, 0, 0, 0]),
                blob,
                ids: Vec::new(),
                models: Vec::new(),
                jobs: Vec::new(),
            };
            (0..4).for_each(|slot| title.fill(slot, 0x7000 + slot as u64));
            title
        }

        fn base(&self) -> usize {
            self.image.as_ptr() as usize
        }

        fn fill(&mut self, slot: usize, asset: u64) {
            let place = (WEIGHT_SLOTS + slot * WEIGHT_SLOT_BYTES) / 8;
            self.image[place + 2] = asset;
            self.image[place + 3..place + 6].copy_from_slice(&self.weights[slot].from(0));
        }

        fn job(&mut self, (sizes, count): ([u32; 4], u32), weights: [u32; 2], input: u64, output: u64) {
            self.ids.push(Box::new([[u32::MAX; 2], weights]));
            let mut made = Box::new(model(&self.node, &self.blob, &self.ids[self.ids.len() - 1]));
            for (word, size) in [0x40, 0x44, 0x48, 0x4c].into_iter().zip(sizes) {
                made[word / 4] = size;
            }
            made[0x60 / 4] = count;
            let mut job = [0u64; JOB_BYTES / 8];
            job[0] = at(&*made) as u64;
            job[2..5].copy_from_slice(&self.shared.from(input));
            job[5..8].copy_from_slice(&self.shared.from(output));
            self.models.push(made);
            self.jobs.push(job);
        }

        fn taken(&self) -> Vec<usize> {
            let first = self.jobs.as_ptr() as usize;
            let taken = unsafe { take(self.base(), first, self.jobs.len(), |_, _| Ok(())) };
            taken.places[..taken.count].iter().map(|place| (place - first) / JOB_BYTES).collect()
        }

        fn first_sight_queued(&self) -> usize {
            let (first, mut queued) = (self.jobs.as_ptr() as usize, 0);
            let taken = unsafe {
                take(self.base(), first, self.jobs.len(), |_, _| {
                    queued += 1;
                    Err::<(), _>(Outcome::FirstSightQueued)
                })
            };
            assert_eq!(taken.count, 0);
            queued
        }

        fn resolved(&self, job: usize) -> Result<Key, Outcome> {
            unsafe { resolve(self.base(), at(&self.jobs[job]), |_, key| Ok(key)) }.map(|bind| bind.model)
        }
    }

    #[test]
    fn jobs_packed_into_one_buffer_are_all_taken_beside_a_job_of_the_second_family() {
        let mut title = Title::new();
        title.job(CHARACTER, [0, 1], 0x8_0000, 0);
        title.job(SECOND_FAMILY, [2, 0], 0x8_0140, 30_928);
        title.job(CHARACTER, [0, 1], 0x8_0280, 38_672);
        assert_eq!(title.taken(), [0, 2]);
        title.jobs.rotate_left(1);
        assert_eq!(title.taken(), [1, 2], "a job of the second family ahead of both");
    }

    #[test]
    fn a_job_that_touches_an_earlier_job_is_left_in_its_place() {
        let far = 0x4_0000;
        for (name, input, output, first, second) in [
            ("both write the same bytes", 0x8_0280, 30_000, CHARACTER, CHARACTER),
            ("reads what the earlier one writes", 30_600, far, CHARACTER, CHARACTER),
            ("writes what the earlier one reads", 0x8_0280, 0x8_0000 - 30_000, CHARACTER, CHARACTER),
            ("writes over an unfused job's output", 0x8_0280, 7_000, SECOND_FAMILY, CHARACTER),
            ("reads an unfused job's output", 7_000, far, SECOND_FAMILY, CHARACTER),
            ("writes over an unfused job's input", 0x8_0280, 0x8_0000 - 30_000, SECOND_FAMILY, CHARACTER),
        ] {
            let mut title = Title::new();
            title.job(first, [2, 3], 0x8_0000, 0);
            title.job(second, [0, 1], input, output);
            title.job(CHARACTER, [0, 1], 0x8_0800, 0x9_0000);
            let earlier = usize::from(first == SECOND_FAMILY);
            assert_eq!(title.taken(), [0, 2][earlier..], "{name}");
        }
    }

    #[test]
    fn a_job_that_writes_an_unfused_jobs_weights_is_left_in_its_place() {
        let mut title = Title::new();
        title.weights[2] = View::new(PAGE + 0x100, 4096);
        title.fill(2, 0x7002);
        title.job(SECOND_FAMILY, [2, 0], 0x8_0000, 0x4_0000);
        title.job(CHARACTER, [0, 1], 0x8_0280, 0);
        assert!(title.taken().is_empty());
    }

    #[test]
    fn a_first_sight_copy_waits_for_a_bank_where_no_earlier_job_writes_its_tables() {
        for (name, table, earlier_weights, output, queued) in [
            ("writes the feature table", 0, [2, 3], 0, 0),
            ("writes the matrices", 1, [2, 3], 0, 0),
            ("has buffers that cannot be told", 0, [64, 3], 0x4_0000, 0),
            ("touches neither table", 0, [2, 3], 0x4_0000, 1),
        ] {
            let mut title = Title::new();
            title.weights[table] = View::new(PAGE + 0x100, 4096);
            title.fill(table, 0x7000 + table as u64);
            title.job(SECOND_FAMILY, earlier_weights, 0x8_0000, output);
            title.job(CHARACTER, [0, 1], 0x8_0280, 0x5_0000);
            assert_eq!(title.first_sight_queued(), queued, "an earlier job {name}");
            title.jobs.remove(0);
            assert_eq!(title.first_sight_queued(), 1, "the next bank, after an earlier job that {name}");
        }
    }

    #[test]
    fn nothing_is_taken_past_a_job_whose_buffers_cannot_be_told() {
        for (job, weights) in [(SECOND_FAMILY, 64), ((SECOND_FAMILY.0, WEIGHTS_A_JOB as u32 + 1), 2)] {
            let mut title = Title::new();
            title.job(CHARACTER, [0, 1], 0x8_0000, 0);
            title.job(job, [weights, 0], 0x8_0140, 0x4_0000);
            title.job(CHARACTER, [0, 1], 0x8_0280, 0x5_0000);
            assert_eq!(title.taken(), [0]);
        }
    }

    #[test]
    fn a_job_the_title_passes_over_holds_nothing_back() {
        let mut title = Title::new();
        for _ in 0..4 {
            title.job(CHARACTER, [0, 1], 0x8_0000, 0);
        }
        title.jobs[0][0] = 0;
        title.jobs[1][0x64 / 8] = 1 << 32;
        title.jobs[2][0x28 / 8] = 0;
        let outcomes = [0, 1, 2, 3].map(|job| unsafe { passed_over(at(&title.jobs[job])) });
        assert_eq!(outcomes, [Some(Outcome::NoModel), Some(Outcome::JobAlreadyStarted), Some(Outcome::MissingJobViews), None]);
        assert_eq!(title.taken(), [3]);
    }

    #[test]
    fn a_weight_id_outside_the_table_is_refused_before_its_slot_is_read() {
        for ids in [[0, u32::MAX], [0, 64], [u32::MAX, 1], [64, 1]] {
            let mut title = Title::new();
            title.job(CHARACTER, ids, 0x8_0000, 0);
            assert_eq!(title.resolved(0), Err(Outcome::WeightIdOutOfRange), "{ids:?}");
        }
    }

    #[test]
    fn a_released_weight_slot_is_refused_and_a_refilled_one_is_named_by_its_asset() {
        let mut title = Title::new();
        title.job(CHARACTER, [0, 1], 0x8_0000, 0);
        let key = title.resolved(0).unwrap();
        assert_eq!(key.slots, [Slot { index: 0, asset: 0x7000 }, Slot { index: 1, asset: 0x7001 }]);
        assert_eq!((key.table.address, key.weights.address, key.identity), (10 * PAGE, 11 * PAGE, 77));
        title.fill(1, 0);
        assert_eq!(title.resolved(0), Err(Outcome::MissingJobViews));
        title.fill(1, 0x7009);
        assert_eq!(title.resolved(0), Ok(Key { slots: [key.slots[0], Slot { index: 1, asset: 0x7009 }], ..key }));
    }
}
