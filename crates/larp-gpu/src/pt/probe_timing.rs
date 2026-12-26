use super::gpu::Timestamps;
use crate::host::{QueueFence, capture_completed, capture_timestamp_freq};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering::Relaxed},
};

const SITES: [(usize, &str); 8] = [
    (0x15b4b7b, "constants"),
    (0x15b571c, "downsample_activate_prefilter"),
    (0x15b5758, "ray_setup_bent_cone_dilate"),
    (0x15b62dc, "trace"),
    (0x15b62f5, "hit_shading_inject_spatial_filter"),
    (0x15b6333, "final_gather_1"),
    (0x15b6338, "final_gather_2"),
    (0x15b633d, "temporal_resolve"),
];

struct Pair {
    stamps: Timestamps<2>,
    fence: Mutex<Option<QueueFence>>,
}

struct Stats {
    slots: Vec<Arc<Pair>>,
    samples: [u64; 2],
    ticks: [u64; 2],
}

static POOLS: [Mutex<Stats>; SITES.len()] = [const {
    Mutex::new(Stats {
        slots: Vec::new(),
        samples: [0; 2],
        ticks: [0; 2],
    })
}; SITES.len()];
static MISSED_BEGIN: [AtomicU64; SITES.len()] = [const { AtomicU64::new(0) }; SITES.len()];
static SPLIT: [AtomicU64; SITES.len()] = [const { AtomicU64::new(0) }; SITES.len()];

impl Stats {
    fn retire(&mut self) {
        let completed: [u64; 2] = std::array::from_fn(capture_completed);
        for pair in &self.slots {
            let mut fence = pair.fence.lock().unwrap_or_else(|e| e.into_inner());
            let Some(point) = fence.filter(|point| point.reached(|queue| completed[queue])) else {
                continue;
            };
            let [start, end] = pair.stamps.read();
            if start != 0
                && let Some(ticks) = end.checked_sub(start)
            {
                self.samples[point.queue] += 1;
                self.ticks[point.queue] += ticks;
            }
            *fence = None;
        }
    }

    fn take(&mut self) -> Option<Arc<Pair>> {
        self.retire();
        if let Some(pair) = self.slots.iter().find(|pair| {
            Arc::strong_count(pair) == 1
                && pair
                    .fence
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_none()
        }) {
            return Some(Arc::clone(pair));
        }
        const MAX_IN_FLIGHT_PER_SITE: usize = 12;
        if self.slots.len() >= MAX_IN_FLIGHT_PER_SITE {
            return None;
        }
        let stamps = Timestamps::new(crate::host::host()?)?;
        let pair = Arc::new(Pair {
            stamps,
            fence: Mutex::new(None),
        });
        self.slots.push(Arc::clone(&pair));
        Some(pair)
    }
}

pub struct Timestamp {
    list_id: u64,
    site: usize,
    pair: Arc<Pair>,
}

pub fn begin(command: usize, site: usize) -> Option<Timestamp> {
    let pool = POOLS.get(site)?;
    let start = crate::list::with_recording(command as crate::object::This, |list, _| {
        let pair = pool.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        pair.stamps.mark(list.list(), 0);
        list.mark_dispatch_without_resources();
        list.hold(Box::new(Arc::clone(&pair)));
        Some(Timestamp {
            list_id: list.id(),
            site,
            pair,
        })
    })
    .flatten();
    if start.is_none() {
        MISSED_BEGIN[site].fetch_add(1, Relaxed);
    }
    start
}

impl Timestamp {
    pub fn end(self, command: usize) {
        let finished = crate::list::with_recording(command as crate::object::This, |list, _| {
            if list.id() != self.list_id {
                return false;
            }
            self.pair.stamps.mark(list.list(), 1);
            self.pair.stamps.resolve(list.list());
            let pair = Arc::clone(&self.pair);
            list.after_signal(move |fence| {
                *pair.fence.lock().unwrap_or_else(|e| e.into_inner()) = Some(fence);
            });
            true
        });
        if finished != Some(true) {
            SPLIT[self.site].fetch_add(1, Relaxed);
        }
    }
}

pub fn report_exit() {
    for (site, &(rva, pass)) in SITES.iter().enumerate() {
        let mut stats = POOLS[site].lock().unwrap_or_else(|e| e.into_inner());
        stats.retire();
        let millis: [f64; 2] = std::array::from_fn(|queue| {
            let frequency = capture_timestamp_freq(queue);
            if frequency == 0 || stats.samples[queue] == 0 {
                return 0.0;
            }
            stats.ticks[queue] as f64 * 1_000.0 / frequency as f64 / stats.samples[queue] as f64
        });
        tracing::info!(
            site = format_args!("{rva:#x}"),
            pass,
            direct_samples = stats.samples[crate::queues::GRAPHICS],
            direct_ms = millis[crate::queues::GRAPHICS],
            compute_samples = stats.samples[crate::queues::COMPUTE],
            compute_ms = millis[crate::queues::COMPUTE],
            missed_begin = MISSED_BEGIN[site].load(Relaxed),
            split_list = SPLIT[site].load(Relaxed),
            "screen probe GPU timing"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hostmem::Pool;

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn every_probe_site_reports_fenced_gpu_time_and_rejects_a_different_list() {
        let host = crate::host::host().expect("D3D12 host");
        let begin_list = crate::list::test_direct_list();
        let other_list = crate::list::test_direct_list();
        let command = begin_list.as_this() as usize;
        let list = begin_list.host();
        let bytes = 4 * 1024 * 1024;
        let (source, data) = host.upload_buffer(Pool::Upload, bytes).unwrap();
        let target = host.read_back_buffer(Pool::ReadBack, bytes).unwrap();
        unsafe { data.write_bytes(0x5a, bytes as usize) };
        for site in 0..SITES.len() {
            let sample = begin(command, site).expect("begin on direct list");
            unsafe { list.list().CopyBufferRegion(&target, 0, &source, 0, bytes) };
            sample.end(command);
        }
        begin(command, 0)
            .expect("begin before split")
            .end(other_list.as_this() as usize);
        assert_eq!(SPLIT[0].load(Relaxed), 1);
        list.close();
        host.execute(&[list]);
        for (site, pool) in POOLS.iter().enumerate() {
            let mut stats = pool.lock().unwrap_or_else(|e| e.into_inner());
            stats.retire();
            assert_eq!(stats.samples, [1, 0], "{site:#x}");
            assert!(stats.ticks[crate::queues::GRAPHICS] > 0, "{site:#x}");
            stats.retire();
            assert_eq!(stats.samples, [1, 0], "{site:#x}");
        }
    }
}
