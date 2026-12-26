//! Deterministic audio scheduling checks. Time advances only to a producer
//! wake, worker completion, or device deadline.

const MIX_BLOCK: usize = 256;
const DEVICE_FRAMES: usize = 480;
const MIX_PERIOD_US: u64 = 5_333;
const DEVICE_PERIOD_US: u64 = 10_000;
const DSP_PERIOD_US: u64 = 21_333;

#[derive(Clone, Copy)]
enum Pacing {
    Exact,
    CoarseSleep,
    HighResDeadline,
    Preempted,
}

impl Pacing {
    fn wake(self, block: u64) -> u64 {
        match self {
            Self::Exact => block * MIX_PERIOD_US,
            Self::CoarseSleep => block * 8_200,
            Self::HighResDeadline => block * MIX_PERIOD_US,
            Self::Preempted => block * MIX_PERIOD_US + if block % 4 == 3 { 3_000 } else { 0 },
        }
    }
}

#[derive(Default)]
struct DeviceRun {
    missing: usize,
    zero: usize,
    partial: usize,
}

fn render(pacing: Pacing, initial_buffer: usize, periods: u64) -> DeviceRun {
    let mut next = 0;
    let mut buffered = initial_buffer;
    let mut run = DeviceRun::default();
    for period in 1..=periods {
        while pacing.wake(next) <= period * DEVICE_PERIOD_US {
            buffered += MIX_BLOCK;
            next += 1;
        }
        let frames = buffered.min(DEVICE_FRAMES);
        buffered -= frames;
        run.missing += DEVICE_FRAMES - frames;
        run.zero += usize::from(frames == 0);
        run.partial += usize::from((1..DEVICE_FRAMES).contains(&frames));
    }
    run
}

#[test]
fn high_resolution_pacing_preserves_device_frame_continuity() {
    let baseline = render(Pacing::Exact, 0, 200);
    let precise = render(Pacing::HighResDeadline, 0, 200);
    let coarse = render(Pacing::CoarseSleep, 0, 200);
    assert_eq!(
        (
            baseline.missing,
            precise.missing,
            precise.partial,
            precise.zero
        ),
        (0, 0, 0, 0)
    );
    let fraction = coarse.missing as f64 / (DEVICE_FRAMES * 200) as f64;
    assert!(
        (0.34..0.37).contains(&fraction),
        "coarse sleep missing frames: {fraction}"
    );
    // A spatial writer may substitute an entirely silent update. This fake
    // endpoint consumes partially filled periods and counts missing frames.
    assert!(coarse.partial > 0);
}

#[test]
fn bounded_device_buffer_absorbs_scripted_mixer_preemption() {
    let need = (0..=DEVICE_FRAMES)
        .find(|&frames| render(Pacing::Preempted, frames, 200).missing == 0)
        .expect("buffer able to mask the scripted wake delays");
    assert!(need > 0 && need <= MIX_BLOCK);
    assert!(render(Pacing::Preempted, need - 1, 200).missing > 0);
}

fn find_clicks(pcm: &[f32]) -> Vec<usize> {
    let second: Vec<_> = pcm.windows(3).map(|p| p[2] - 2.0 * p[1] + p[0]).collect();
    let mut clicks = Vec::new();
    let mut last = None;
    for (i, current) in second.iter().enumerate() {
        let lo = i.saturating_sub(32);
        let hi = (i + 33).min(second.len());
        let avg = second[lo..hi].iter().map(|d| d * d).sum::<f32>() / (hi - lo) as f32;
        if current.abs() > (5.0 * avg.sqrt()).max(1e-5) {
            // The two edges of one missing block are one dropout.
            if last.is_none_or(|previous| i - previous > MIX_BLOCK + 2) {
                clicks.push(i + 1);
            }
            last = Some(i);
        }
    }
    clicks
}

fn tone(frame: usize) -> f32 {
    (frame as f32 * std::f32::consts::TAU * (440.0 / 48_000.0)).sin()
}

#[test]
fn discontinuity_detector_has_step_and_dropout_positive_controls() {
    let pcm: Vec<_> = (0..2_048).map(tone).collect();
    assert!(find_clicks(&pcm).is_empty());
    let mut step = pcm.clone();
    step[1_028..].iter_mut().for_each(|v| *v += 0.5);
    assert_eq!(find_clicks(&step).len(), 1);
    let mut dropped = pcm.clone();
    dropped[1_028..1_028 + MIX_BLOCK].fill(0.0);
    assert_eq!(find_clicks(&dropped).len(), 1);
    assert_eq!((step.len(), dropped.len()), (pcm.len(), pcm.len()));
}

fn completion_times(workers: usize, streams: usize, submitted: u64, work_us: u64) -> Vec<u64> {
    let mut free = vec![submitted; workers];
    (0..streams)
        .map(|stream| {
            let queue = &mut free[stream % workers];
            *queue += work_us;
            *queue
        })
        .collect()
}

#[test]
fn two_dsp_workers_keep_four_reverb_streams_within_the_next_block() {
    const WORK_US: u64 = 6_000;
    let missed = |workers| {
        completion_times(workers, 4, 0, WORK_US)
            .into_iter()
            .filter(|&done| done > DSP_PERIOD_US)
            .count()
    };
    assert_eq!(missed(1), 1);
    #[cfg(windows)]
    let workers = crate::modules::apu::workers::Pool::Dsp.count(12);
    #[cfg(not(windows))]
    let workers = 2;
    assert_eq!(missed(workers), 0);
}

#[test]
fn opus_queue_preserves_packet_order_when_a_deadline_poll_is_pending() {
    use std::collections::VecDeque;

    let mut done = 0;
    let mut pending = 0;
    let mut queue = VecDeque::new();
    let mut pcm = Vec::new();
    let mut consume = |packet| pcm.extend((packet * MIX_BLOCK..(packet + 1) * MIX_BLOCK).map(tone));
    for packet in 0..12 {
        let submitted = packet as u64 * MIX_PERIOD_US;
        let work = if packet % 4 == 3 { 6_000 } else { 2_000 };
        done = done.max(submitted) + work;
        queue.push_back((packet, done));
        let poll = submitted + MIX_PERIOD_US;
        while queue.front().is_some_and(|&(_, ready)| ready <= poll) {
            consume(queue.pop_front().unwrap().0);
        }
        pending += usize::from(!queue.is_empty());
    }
    queue.into_iter().for_each(|(packet, _)| consume(packet));
    assert_eq!(pending, 3);
    assert_eq!(pcm, (0..12 * MIX_BLOCK).map(tone).collect::<Vec<_>>());
    assert!(find_clicks(&pcm).is_empty());
}
