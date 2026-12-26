use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;

use anyhow::{Context, Result};

const STACK_BYTES: usize = 16 << 20;
const RESULTS_IN_FLIGHT: usize = 4;

pub fn thread_count(asked: Option<usize>) -> usize {
    asked.filter(|&count| count > 0).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, usize::from))
}

pub fn in_order<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    work: impl Fn(&T) -> R + Sync,
    mut sink: impl FnMut(usize, R) -> Result<()>,
) -> Result<()> {
    let threads = threads.clamp(1, items.len().max(1));
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let (send, results) = sync_channel(threads * RESULTS_IN_FLIGHT);
        for _ in 0..threads {
            let send = send.clone();
            let (next, work) = (&next, &work);
            std::thread::Builder::new()
                .stack_size(STACK_BYTES)
                .spawn_scoped(scope, move || {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { return };
                        if send.send((index, work(item))).is_err() {
                            return;
                        }
                    }
                })
                .context("starting a shader worker")?;
        }
        drop(send);
        let mut waiting = BTreeMap::new();
        let mut due = 0;
        for (index, result) in results {
            waiting.insert(index, result);
            while let Some(result) = waiting.remove(&due) {
                sink(due, result)?;
                due += 1;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_arrive_once_and_in_item_order() {
        let items: Vec<usize> = (0..1000).collect();
        let mut seen = Vec::new();
        in_order(&items, 8, |&item| item * 3, |index, result| {
            seen.push((index, result));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, items.iter().map(|&item| (item, item * 3)).collect::<Vec<_>>());
    }

    #[test]
    fn a_failing_sink_stops_the_workers() {
        let items: Vec<usize> = (0..10_000).collect();
        let failed = in_order(&items, 4, |&item| item, |index, _| {
            anyhow::ensure!(index < 5, "stop");
            Ok(())
        });
        assert_eq!(failed.unwrap_err().to_string(), "stop");
    }

    #[test]
    fn no_items_and_no_threads_are_fine() {
        in_order(&[] as &[u8], 0, |_| (), |_, ()| panic!("nothing to report")).unwrap();
        assert_eq!(thread_count(Some(3)), 3);
        assert!(thread_count(Some(0)) > 0);
    }
}
