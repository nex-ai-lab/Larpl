use std::sync::atomic::AtomicBool;

use super::segment::Draw;
use super::*;

pub(super) const MAX_EXPECTED: usize = 4096;
pub(super) const REPORTED_MISMATCHES: u32 = 8;
pub(super) const REPORTED_EXTRA_PER_SOURCE: u32 = 4;

static VERIFYING: AtomicBool = AtomicBool::new(false);
static REPORTED: AtomicU32 = AtomicU32::new(0);
static REPORTED_EXTRA: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

thread_local! {
    static OBSERVER: Cell<*mut Observer> = const { Cell::new(std::ptr::null_mut()) };
    static IN_VERIFIED_CALL: Cell<bool> = const { Cell::new(false) };
    static OUTSIDE_SCOPE: Cell<u64> = const { Cell::new(0) };
}

pub(super) fn takes_report(reported: &AtomicU32, limit: u32) -> bool {
    reported.load(Relaxed) < limit && reported.fetch_add(1, Relaxed) < limit
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Source {
    #[default]
    Instanced,
    Static,
}

pub(super) fn take_outside_scope() -> u64 {
    OUTSIDE_SCOPE.take()
}

#[repr(C)]
pub(super) struct Observer {
    expected: [Draw; MAX_EXPECTED],
    source: Source,
    len: usize,
    at: usize,
    lost: bool,
    leaves: u64,
    matched: u64,
    arguments: u64,
    programs: u64,
    states: u64,
    views: u64,
    words: u64,
    extra: [u64; 2],
    extra_in_run: usize,
}

impl Observer {
    pub(super) fn begin(&mut self, source: Source) {
        self.source = source;
        self.extra_in_run = 0;
        self.len = 0;
        self.at = 0;
        self.lost = false;
    }

    pub(super) fn lose_track(&mut self) {
        self.lost = true;
    }

    pub(super) fn is_lost(&self) -> bool {
        self.lost
    }

    pub(super) fn expect(&mut self, draw: &Draw) {
        if self.len == MAX_EXPECTED {
            self.lost = true;
            return;
        }
        self.expected[self.len] = *draw;
        self.len += 1;
    }

    unsafe fn see(&mut self, ctx: usize, leaf: LeafCall) {
        unsafe {
            if self.lost {
                return;
            }
            self.leaves += 1;
            if self.at == self.len {
                self.see_extra(ctx, leaf);
                return;
            }
            let want = &self.expected[self.at];
            self.at += 1;
            let seen = super::segment::PipelineInputs::read(ctx);
            let (inputs, program) = (want.inputs, want.inputs.program);
            let word_at = ctx + ctx_field::GFX_ROOT_CONSTANTS + 4 * usize::from(want.word_index);
            let view: u64 = read(ctx + ctx_field::GFX_ROOT_SRVS);
            let word: u32 = read(word_at);
            let differs = [
                leaf != want.leaf,
                seen.program != program,
                super::segment::PipelineInputs { program, ..seen } != inputs,
                view != want.view,
                word != want.word,
            ];
            if differs.contains(&true) && takes_report(&REPORTED, REPORTED_MISMATCHES) {
                tracing::warn!(
                    "mesh_producer verify mismatch source={:?} kind={:?} expected_view={:#x} actual_view={view:#x} \
                     expected_word={:#x} actual_word={word:#x} expected_prog={program:#x} \
                     actual_prog={:#x} expected_args={:?} actual_args={leaf:?} \
                     expected_state={inputs:?} actual_state={seen:?}",
                    self.source,
                    leaf.kind,
                    want.view,
                    want.word,
                    seen.program,
                    want.leaf,
                );
            }
            let counts = [
                &mut self.arguments,
                &mut self.programs,
                &mut self.states,
                &mut self.views,
                &mut self.words,
            ];
            for (count, differs) in counts.into_iter().zip(differs) {
                *count += u64::from(differs);
            }
            self.matched += u64::from(!differs.contains(&true));
        }
    }

    unsafe fn see_extra(&mut self, ctx: usize, leaf: LeafCall) {
        let source = self.source;
        if takes_report(&REPORTED_EXTRA[source as usize], REPORTED_EXTRA_PER_SOURCE) {
            let seen = unsafe { super::segment::PipelineInputs::read(ctx) };
            let view: u64 = unsafe { read(ctx + ctx_field::GFX_ROOT_SRVS) };
            tracing::warn!(
                "mesh_producer verify extra source={source:?} expected_len={} at_extra={} \
                 actual_prog={:#x} actual_view={view:#x} actual_args={leaf:?} actual_state={seen:?}",
                self.len,
                self.extra_in_run,
                seen.program,
            );
        }
        self.extra_in_run += 1;
        self.extra[source as usize] += 1;
    }

    pub(super) fn settle(&mut self) -> [(Stat, u64); 14] {
        use std::mem::take;
        let (expected, missing) = if self.lost {
            (0, 0)
        } else {
            (self.len, self.len - self.at)
        };
        let expected = expected as u64;
        let [expected_instanced, expected_static] = match self.source {
            Source::Instanced => [expected, 0],
            Source::Static => [0, expected],
        };
        let [extra_instanced, extra_static] = take(&mut self.extra);
        [
            (Stat::verify_expected, expected),
            (Stat::verify_expected_instanced, expected_instanced),
            (Stat::verify_expected_static, expected_static),
            (Stat::verify_leaves, take(&mut self.leaves)),
            (Stat::verify_matched, take(&mut self.matched)),
            (Stat::verify_args_mismatches, take(&mut self.arguments)),
            (Stat::verify_program_mismatches, take(&mut self.programs)),
            (Stat::verify_state_mismatches, take(&mut self.states)),
            (Stat::verify_view_mismatches, take(&mut self.views)),
            (Stat::verify_word_mismatches, take(&mut self.words)),
            (Stat::verify_missing, missing as u64),
            (Stat::verify_extra, extra_instanced + extra_static),
            (Stat::verify_extra_instanced, extra_instanced),
            (Stat::verify_extra_static, extra_static),
        ]
    }
}

pub(super) fn start_verifying() {
    VERIFYING.store(true, Relaxed);
}

pub(super) unsafe fn observing<R>(observer: *mut Observer, run: impl FnOnce() -> R) -> R {
    let outer = OBSERVER.replace(observer);
    let nested = IN_VERIFIED_CALL.replace(true);
    let result = run();
    IN_VERIFIED_CALL.set(nested);
    OBSERVER.set(outer);
    result
}

/// Compares the mesh leaf the title is entering with the draw `verify` resolved for it. The
/// title's leaves call this first, with the arguments they were given.
///
/// # Safety
/// `ctx` is the live title graphics context of the calling thread.
#[inline]
pub unsafe fn observe_leaf(ctx: *const u8, leaf: LeafCall) {
    if VERIFYING.load(Relaxed) {
        if IN_VERIFIED_CALL.get() {
            unsafe { (*OBSERVER.get()).see(ctx as usize, leaf) };
        } else {
            OUTSIDE_SCOPE.set(OUTSIDE_SCOPE.get() + 1);
        }
    }
}
