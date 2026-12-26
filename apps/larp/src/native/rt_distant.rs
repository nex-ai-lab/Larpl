use super::{
    reflection_cut::read,
    rt_scene::{Edge, place},
};
use anyhow::Result;
use larp_gpu::pipeline::PipelineState;
use larp_hle::rt_distant;
use std::sync::{
    Mutex,
    atomic::{
        AtomicBool, AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    },
};

const CHOOSE_CALL: usize = 0x15cd1cb;
const CHOOSE: usize = 0x3283fc0;
const MANAGER: usize = 0x8fdc570;
const TILE_LISTS: usize = 0x8d7aad0;

const QUARTER_RATE: i32 = 2;
const QUARTER_RATE_VARIANT: u32 = 1;
const FULL_RATE_VARIANT: u32 = 0;
const FULL_RATE_PASSES: [usize; 2] = [0, 2];
const PROGRAMS: [u64; 4] = [0xa1b2_0bc4_7e3c_9597, 0x1782_9ac7_1aab_4e8d, 0xe8c9_6235_8d86_2e3f, 0xafee_a48b_bb99_13ad];
const TILE_LIST_OF: [u32; 4] = [19, 18, 21, 20];
const PASS_BYTES: usize = 24;

static BASE: AtomicUsize = AtomicUsize::new(0);
static LOG: AtomicBool = AtomicBool::new(false);
static LOGGED: Mutex<Option<(Verdict, Option<[u64; 4]>)>> = Mutex::new(None);
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Choice {
    Full,
    NotQuarterRate,
    NotTiled,
    OtherPrograms,
    Off,
    Making,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Verdict {
    choice: Choice,
    pipelines: Option<[PipelineState; 2]>,
}

impl From<Choice> for Verdict {
    fn from(choice: Choice) -> Self {
        Self { choice, pipelines: None }
    }
}

impl From<[PipelineState; 2]> for Verdict {
    fn from(pipelines: [PipelineState; 2]) -> Self {
        let choice = if pipelines.contains(&PipelineState::Failed) {
            Choice::Failed
        } else if pipelines.contains(&PipelineState::Making) {
            Choice::Making
        } else {
            Choice::Full
        };
        Self { choice, pipelines: Some(pipelines) }
    }
}

fn choose(
    mode: i32,
    variant: u32,
    tiled: bool,
    programs: Option<[u64; 4]>,
    full: bool,
    request: impl Fn(usize) -> PipelineState,
) -> Verdict {
    if mode != QUARTER_RATE || variant != QUARTER_RATE_VARIANT {
        Choice::NotQuarterRate.into()
    } else if !tiled {
        Choice::NotTiled.into()
    } else if programs != Some(PROGRAMS) {
        Choice::OtherPrograms.into()
    } else if !full {
        Choice::Off.into()
    } else {
        FULL_RATE_PASSES.map(request).into()
    }
}

unsafe fn tiled(lists: usize) -> bool {
    lists != 0 && unsafe { read::<u8>(lists + 0x108) } == 1
}

unsafe fn pipelines(manager: usize, mode: i32) -> Option<[usize; 4]> {
    unsafe {
        if manager == 0 || read::<i32>(manager + 8) != mode {
            return None;
        }
        let effect = read::<usize>(manager + 0x240);
        let technique = read::<u8>(manager + 0x309);
        if effect == 0 || technique == 0xff {
            return None;
        }
        let tables = [0xc60, 0xc68, 0xc70].map(|at| read::<usize>(effect + at));
        if tables.contains(&0) {
            return None;
        }
        let [shaders, techniques, passes] = tables;
        let packed = read::<u32>(techniques + 4 * usize::from(technique));
        if packed >> 24 < PROGRAMS.len() as u32 {
            return None;
        }
        let first = passes + PASS_BYTES * (packed >> 15 & 0x1ff) as usize;
        let mut found = [0; 4];
        for (i, pipeline) in found.iter_mut().enumerate() {
            let shader: usize = read(shaders + 8 * usize::from(read::<u8>(first + PASS_BYTES * i + 5)));
            if shader == 0 || read::<u64>(shader + 0x50) >> 56 & 3 == 2 {
                return None;
            }
            *pipeline = read(shader + 0x120);
            if *pipeline == 0 {
                return None;
            }
        }
        Some(found)
    }
}

fn log(verdict: Verdict, programs: Option<[u64; 4]>) {
    let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    if *logged == Some((verdict, programs)) {
        return;
    }
    *logged = Some((verdict, programs));
    let Verdict { choice, pipelines } = verdict;
    for (pass, state) in FULL_RATE_PASSES.into_iter().zip(pipelines.into_iter().flatten()) {
        let program = format_args!("{:016x}", PROGRAMS[pass]);
        tracing::info!(?state, pass, %program, "distant shadow full-rate pipeline");
    }
    let variant = if choice == Choice::Full { FULL_RATE_VARIANT } else { QUARTER_RATE_VARIANT } as usize;
    let Some(programs) = programs.filter(|_| choice != Choice::NotTiled) else {
        tracing::info!(?choice, "distant shadow trace: no tiled passes to name");
        return;
    };
    for (tile_list, pass) in TILE_LIST_OF.into_iter().zip([0, variant, 2, 2 + variant]) {
        let program = format_args!("{:016x}", programs[pass]);
        tracing::info!(?choice, tile_list, pass, %program, "distant shadow trace");
    }
}

unsafe extern "system" fn chosen(mode: i32, distant: *mut u8) -> u32 {
    unsafe {
        let base = BASE.load(Acquire);
        let original: unsafe extern "system" fn(i32, *mut u8) -> u32 = std::mem::transmute(base + CHOOSE);
        let variant = original(mode, distant);
        let (full, logs) = (rt_distant::is_full(), LOG.load(Relaxed));
        if !full && !logs {
            return variant;
        }
        let tiled = tiled(read(base + TILE_LISTS));
        let pipelines =
            if mode == QUARTER_RATE && tiled { pipelines(read(base + MANAGER), mode) } else { None };
        let programs = pipelines.and_then(|found| {
            let [a, b, c, d] = found.map(|pipeline| larp_gpu::pipeline::title_program(pipeline));
            Some([a?, b?, c?, d?])
        });
        let request = |pass: usize| {
            pipelines.map_or(PipelineState::Failed, |found| larp_gpu::pipeline::request_distant_pipeline(found[pass]))
        };
        let verdict = choose(mode, variant, tiled, programs, full, request);
        COUNTS[verdict.choice as usize].fetch_add(1, Relaxed);
        if verdict.pipelines.is_some() || logs && mode == QUARTER_RATE {
            log(verdict, programs);
        }
        if verdict.choice == Choice::Full { FULL_RATE_VARIANT } else { variant }
    }
}

fn report_exit() {
    let counts: [u64; 7] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    if counts == [0; 7] {
        return;
    }
    let [full, not_quarter_rate, not_tiled, other_programs, off, making, failed] = counts;
    tracing::info!(
        full, making, failed, off, not_quarter_rate, not_tiled, other_programs, "distant shadow traces"
    );
}

fn edge() -> Edge {
    Edge { at: CHOOSE_CALL, to: CHOOSE, hook: chosen as *const () as usize, jump: false }
}

pub(super) unsafe fn install(image: usize) -> Result<()> {
    let log = std::env::var_os("LARP_RT_DISTANT_LOG").is_some_and(|value| value == "1");
    let full = rt_distant::is_full();
    BASE.store(image, Release);
    LOG.store(log, Relaxed);
    if let Err(why) = unsafe { place(image, &[edge()]) } {
        if full || log {
            return Err(why);
        }
        tracing::warn!(%why, "distant shadow trace hook not placed; the title's own rate stays");
        return Ok(());
    }
    rt_distant::hooked();
    larp_hle::modules::lifecycle::log_at_exit(report_exit);
    tracing::info!(full, log, "distant shadow trace hook in place");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hook_goes_over_the_one_choice_of_the_trace() {
        let edge = edge();
        assert_eq!((edge.at, edge.bytes(), edge.jump), (CHOOSE_CALL, [0xe8, 0xf0, 0x6d, 0xcb, 0x01], false));
    }

    #[test]
    fn the_title_choice_passes_through_untouched_while_the_full_rate_is_off() {
        use std::sync::atomic::AtomicU32;
        static ASKED: AtomicU32 = AtomicU32::new(0);
        unsafe extern "system" fn title(mode: i32, distant: *mut u8) -> u32 {
            ASKED.fetch_add(1, Relaxed);
            mode as u32 * 10 + unsafe { distant.read() } as u32
        }
        let mut distant = 7u8;
        assert!(!rt_distant::is_full() && !LOG.load(Relaxed));
        BASE.store((title as *const () as usize).wrapping_sub(CHOOSE), Release);
        for mode in [0, 1, QUARTER_RATE, 5] {
            assert_eq!(unsafe { chosen(mode, &mut distant) }, mode as u32 * 10 + 7);
        }
        BASE.store(0, Release);
        assert_eq!(ASKED.load(Relaxed), 4);
        assert!(COUNTS.iter().all(|count| count.load(Relaxed) == 0), "the title's pipelines are not looked up");
    }

    const READY: fn(usize) -> PipelineState = |_| PipelineState::Ready;

    #[test]
    fn only_a_verified_quarter_rate_tiled_trace_becomes_full_rate() {
        let programs = Some(PROGRAMS);
        let choice = |mode, variant, tiled, programs| choose(mode, variant, tiled, programs, true, READY).choice;
        assert_eq!(choice(2, 1, true, programs), Choice::Full);
        for (mode, variant) in [(0, u32::MAX), (1, 0), (3, 2), (4, 3), (5, 0), (6, 1), (7, 2)] {
            assert_eq!(choice(mode, variant, true, programs), Choice::NotQuarterRate, "{mode}");
        }
        assert_eq!(choice(2, 1, false, programs), Choice::NotTiled);
        assert_eq!(choice(2, 1, true, None), Choice::OtherPrograms);
        for (a, b) in [(0, 1), (0, 2), (2, 3)] {
            let mut swapped = PROGRAMS;
            swapped.swap(a, b);
            assert_eq!(choice(2, 1, true, Some(swapped)), Choice::OtherPrograms);
        }
    }

    #[test]
    fn both_full_rate_passes_are_asked_for_in_the_first_frame_that_wants_them() {
        let asked = std::cell::RefCell::new(Vec::new());
        let state = std::cell::Cell::new(PipelineState::Making);
        let request = |pass| {
            asked.borrow_mut().push(pass);
            state.get()
        };
        let choice = |programs, full| choose(2, 1, true, programs, full, request).choice;
        assert_eq!(choice(Some(PROGRAMS), true), Choice::Making);
        assert_eq!(*asked.borrow(), FULL_RATE_PASSES);
        state.set(PipelineState::Ready);
        assert_eq!(choice(Some(PROGRAMS), true), Choice::Full);
        asked.borrow_mut().clear();
        assert_eq!(choice(None, true), Choice::OtherPrograms);
        assert_eq!(choice(Some(PROGRAMS), false), Choice::Off);
        assert!(asked.borrow().is_empty(), "nothing is queued for other programs or while the setting is off");
    }

    #[test]
    fn a_frame_counts_as_off_making_or_failed_by_what_holds_the_full_rate_back() {
        use PipelineState::{Failed, Making, Ready};
        for (states, expected) in [
            ([Ready, Ready], Choice::Full),
            ([Making, Ready], Choice::Making),
            ([Ready, Making], Choice::Making),
            ([Failed, Ready], Choice::Failed),
            ([Ready, Failed], Choice::Failed),
            ([Making, Failed], Choice::Failed),
        ] {
            let state_of = |pass| if pass == FULL_RATE_PASSES[0] { states[0] } else { states[1] };
            let on = choose(2, 1, true, Some(PROGRAMS), true, state_of);
            assert_eq!(on, Verdict { choice: expected, pipelines: Some(states) });
            let off = choose(2, 1, true, Some(PROGRAMS), false, state_of);
            assert_eq!(off, Verdict { choice: Choice::Off, pipelines: None }, "{states:?}");
        }
    }

    struct Memory(Vec<u64>);

    impl Memory {
        fn new() -> Self {
            Self(vec![0; 0x200])
        }

        fn at(&self) -> usize {
            self.0.as_ptr() as usize
        }

        fn put<T: Copy>(&mut self, at: usize, value: T) {
            assert!(at + size_of::<T>() <= self.0.len() * 8);
            unsafe { self.0.as_mut_ptr().cast::<u8>().add(at).cast::<T>().write_unaligned(value) };
        }
    }

    #[test]
    fn the_passes_are_found_through_the_technique_of_the_running_mode() {
        let mut shaders: [Memory; 4] = std::array::from_fn(|_| Memory::new());
        let [mut manager, mut effect, mut techniques, mut passes, mut table] =
            std::array::from_fn(|_| Memory::new());
        for (i, shader) in shaders.iter_mut().enumerate() {
            shader.put(0x120, 0x1000 * (i + 1));
            passes.put(PASS_BYTES * (6 + i) + 5, 9 - i as u8);
            table.put(8 * (9 - i), shader.at());
        }
        techniques.put(4 * 3, 4u32 << 24 | 6 << 15 | 0x7fff);
        effect.put(0xc60, table.at());
        effect.put(0xc68, techniques.at());
        effect.put(0xc70, passes.at());
        manager.put(8, 2i32);
        manager.put(0x240, effect.at());
        manager.put(0x309, 3u8);
        let found = |manager: &Memory| unsafe { pipelines(manager.at(), 2) };
        assert_eq!(found(&manager), Some([0x1000, 0x2000, 0x3000, 0x4000]));
        assert_eq!(unsafe { pipelines(manager.at(), 1) }, None);
        assert_eq!(unsafe { pipelines(0, 2) }, None);
        for at in [0xc60, 0xc68, 0xc70] {
            let table = unsafe { read::<usize>(effect.at() + at) };
            effect.put(at, 0usize);
            assert_eq!(found(&manager), None, "{at:#x}");
            effect.put(at, table);
        }
        manager.put(0x309, 0xffu8);
        assert_eq!(found(&manager), None);
        manager.put(0x309, 3u8);
        techniques.put(4 * 3, 3u32 << 24 | 6 << 15);
        assert_eq!(found(&manager), None);
        techniques.put(4 * 3, 4u32 << 24 | 6 << 15);
        shaders[2].put(0x50, 2u64 << 56);
        assert_eq!(found(&manager), None);
        shaders[2].put(0x50, 1u64 << 56);
        assert_eq!(found(&manager), Some([0x1000, 0x2000, 0x3000, 0x4000]));
        shaders[1].put(0x120, 0usize);
        assert_eq!(found(&manager), None);
    }

    #[test]
    fn only_a_live_tile_list_counts_as_tiled() {
        let mut lists = Memory::new();
        assert!(!unsafe { tiled(0) });
        assert!(!unsafe { tiled(lists.at()) });
        lists.put(0x108, 1u8);
        assert!(unsafe { tiled(lists.at()) });
    }
}
