use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, PoisonError};

use windows::Win32::Graphics::Direct3D12::{ID3D12GraphicsCommandList, ID3D12PipelineState};
use windows::core::Interface;

const TURNS: usize = 64;
static FIRST_TURNS: [Mutex<()>; TURNS] = [const { Mutex::new(()) }; TURNS];

fn turn_of(pipeline: usize) -> &'static Mutex<()> {
    let spread = (pipeline >> 4) ^ (pipeline >> 10) ^ (pipeline >> 16);
    &FIRST_TURNS[spread % TURNS]
}

#[derive(Default)]
pub(crate) struct FirstBind {
    finished: AtomicBool,
}

impl FirstBind {
    #[inline]
    pub(crate) fn set(&self, list: &ID3D12GraphicsCommandList, pipeline: &ID3D12PipelineState) {
        // SAFETY: an open list and a live pipeline.
        self.run(pipeline.as_raw() as usize, || unsafe { list.SetPipelineState(pipeline) });
    }

    #[inline]
    fn run(&self, pipeline: usize, set: impl FnOnce()) {
        if self.finished.load(Acquire) {
            set();
        } else {
            self.run_in_turn(pipeline, set);
        }
    }

    #[cold]
    #[inline(never)]
    fn run_in_turn(&self, pipeline: usize, set: impl FnOnce()) {
        let turn = turn_of(pipeline).lock().unwrap_or_else(PoisonError::into_inner);
        if self.finished.load(Relaxed) {
            drop(turn);
            set();
            return;
        }
        set();
        self.finished.store(true, Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::time::Duration;

    const PIPELINE: usize = 0x7f3a_1240;

    #[test]
    fn racing_first_binds_of_one_pipeline_wait_for_the_first_even_across_its_variants() {
        const THREADS: usize = 8;
        let variants = [FirstBind::default(), FirstBind::default()];
        let start = Barrier::new(THREADS);
        let (entered, early) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let first_done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (variants, start, entered, early, first_done) = (&variants, &start, &entered, &early, &first_done);
                scope.spawn(move || {
                    start.wait();
                    variants[thread % variants.len()].run(PIPELINE, || {
                        if entered.fetch_add(1, SeqCst) == 0 {
                            std::thread::sleep(Duration::from_millis(50));
                            first_done.store(true, SeqCst);
                        } else if !first_done.load(SeqCst) {
                            early.fetch_add(1, SeqCst);
                        }
                    });
                });
            }
        });
        assert_eq!(entered.load(SeqCst), THREADS);
        assert_eq!(early.load(SeqCst), 0);
        assert!(variants.iter().all(|variant| variant.finished.load(SeqCst)));
    }

    #[test]
    fn a_pipeline_bound_before_never_waits_for_a_turn() {
        let bound = FirstBind::default();
        bound.run(PIPELINE, || {});
        let turn = turn_of(PIPELINE).lock().unwrap_or_else(PoisonError::into_inner);
        std::thread::scope(|scope| {
            let (done, wait) = std::sync::mpsc::channel();
            let (bound, fresh) = (&bound, FirstBind::default());
            let again = done.clone();
            scope.spawn(move || bound.run(PIPELINE, || again.send("bound").unwrap()));
            assert_eq!(wait.recv_timeout(Duration::from_secs(5)), Ok("bound"));
            scope.spawn(move || fresh.run(PIPELINE, || done.send("fresh").unwrap()));
            assert!(wait.recv_timeout(Duration::from_millis(50)).is_err());
            drop(turn);
            assert_eq!(wait.recv_timeout(Duration::from_secs(5)), Ok("fresh"));
        });
    }
}
