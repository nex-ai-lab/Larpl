//! A frame-rate governor: holds a target frame rate (`LARP_TARGET_FPS`) by
//! stepping the upscaler's render size down when frames are slow and back
//! up when there is room, and the streamed textures' detail down when the
//! card's memory is past its budget.
//!
//! **Why.** A card well below the consoles' (a GTX 1660 Ti: no ray tracing,
//! 6 GB) is held by its pixels and by its memory: the render size sets the
//! first, and memory past the budget is moved to the PC's, which the card
//! reads at a fraction of the speed (frames of 100 ms and more).
//!
//! **When it runs.** With `LARP_TARGET_FPS` set to a rate (0 or `off`: never);
//! unset, at 25 when the host does not trace (`crate::rt` off: the cards
//! this is for). It acts only where DLSS or FSR answers and the title's frame
//! reset is hooked (`crate::dlss::live`): a render size is taken at a frame
//! reset, which the title makes its targets again in (a hitch of its own).
//!
//! **The render size.** Measured at each of the render thread's frame begins
//! ([`render_frame_begins`]), averaged over windows of [`WINDOW`]:
//! - slower than the target in [`DOWN_AFTER`] windows in a row: one step
//!   down ([`STEPS`], to the floor `LARP_TARGET_MIN_SCALE`, default 1/3);
//! - faster than the target by a sixth in `up_after` windows in a row: one
//!   step up, never past the size the settings ask (the ceiling);
//! - after a change, [`SETTLE`] with no measuring (the reset, its shaders);
//! - a step up undone by a step down soon after ([`BOUNCE`]) doubles the
//!   windows a step up waits for (to [`UP_MOST`]): a size that cannot hold
//!   the rate is not tried every few seconds.
//!
//! **The textures.** The card's use past its budget for [`OVER_FOR`] steps
//! the streamed textures one level coarser (to two levels), on top of what
//! the settings ask (`crate::cardmem` `texture_drop`). Never stepped back:
//! a level given back and taken again is the paging this is to stop.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The render sizes the governor steps through, as parts of the output's.
const STEPS: [f32; 7] = [1.0, 0.75, 2.0 / 3.0, 0.58, 0.5, 0.42, 1.0 / 3.0];
/// A window of frames averaged.
const WINDOW: Duration = Duration::from_secs(2);
/// Slow windows in a row before a step down.
const DOWN_AFTER: u32 = 2;
/// Fast windows in a row before a step up, at first.
const UP_FIRST: u32 = 4;
/// The most fast windows in a row a step up waits for.
const UP_MOST: u32 = 64;
/// No measuring after a change.
const SETTLE: Duration = Duration::from_secs(3);
/// A step down this soon after a step up undoes it.
const BOUNCE: Duration = Duration::from_secs(20);
/// The card's use past its budget this long steps the textures down.
const OVER_FOR: Duration = Duration::from_secs(4);
/// A frame longer than this is a load or a pause, not counted.
const LONGEST: Duration = Duration::from_millis(500);

/// The render size the governor asks for (an `f32`'s bits); 0: none, the
/// settings' alone ([`crate::dlss`] takes the lower).
static SCALE: AtomicU32 = AtomicU32::new(0);
/// Levels the governor takes off the streamed textures.
static TEXTURE_DROP: AtomicU32 = AtomicU32::new(0);

struct State {
    target: Option<f64>,
    floor: f32,
    last: Option<Instant>,
    window_start: Option<Instant>,
    frames: u32,
    spent: Duration,
    slow: u32,
    fast: u32,
    up_after: u32,
    settle_until: Option<Instant>,
    last_up: Option<Instant>,
    over_since: Option<Instant>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn env_f64(name: &str) -> Option<Option<f64>> {
    let v = std::env::var(name).ok()?;
    let v = v.trim().to_ascii_lowercase();
    Some(match v.as_str() {
        "" | "0" | "off" | "no" | "false" => None,
        _ => v.parse::<f64>().ok().filter(|f| *f > 0.0),
    })
}

fn state() -> State {
    let target = env_f64("LARP_TARGET_FPS").unwrap_or_else(|| (!crate::rt::host_queries()).then_some(25.0));
    let floor = env_f64("LARP_TARGET_MIN_SCALE").flatten().map_or(1.0 / 3.0, |f| f.clamp(1.0 / 3.0, 1.0) as f32);
    match target {
        Some(fps) => tracing::info!(
            fps,
            floor,
            "governor: holds {fps} fps by the render size (down to {floor:.2} of the output) and the textures' \
             detail (LARP_TARGET_FPS, LARP_TARGET_MIN_SCALE)"
        ),
        None => tracing::info!("governor: off (LARP_TARGET_FPS)"),
    }
    State {
        target,
        floor,
        last: None,
        window_start: None,
        frames: 0,
        spent: Duration::ZERO,
        slow: 0,
        fast: 0,
        up_after: UP_FIRST,
        settle_until: None,
        last_up: None,
        over_since: None,
    }
}

/// The render size the governor asks for, if any: [`crate::dlss`] takes the
/// lower of it and the settings'.
pub(crate) fn scale() -> Option<f32> {
    match SCALE.load(Relaxed) {
        0 => None,
        bits => Some(f32::from_bits(bits)),
    }
}

/// Levels the governor takes off the streamed textures, on top of the
/// settings' (`crate::cardmem` `texture_drop`).
pub(crate) fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed)
}

/// The render thread begins a frame (`crate::dlss` `render_frame_begins`,
/// before it compares what is asked with what was taken).
pub(crate) fn render_frame_begins(ceiling: f32) {
    let mut guard = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let st = guard.get_or_insert_with(state);
    let Some(fps) = st.target else { return };
    let now = Instant::now();
    memory(st, now);
    if !crate::dlss::live() || !crate::dlss::on() {
        st.last = Some(now);
        return;
    }
    let last = st.last.replace(now);
    if st.settle_until.is_some_and(|until| now < until) {
        st.window_start = None;
        return;
    }
    let Some(last) = last else { return };
    let frame = now - last;
    if frame > LONGEST {
        return;
    }
    let start = *st.window_start.get_or_insert(now);
    st.frames += 1;
    st.spent += frame;
    if now - start < WINDOW {
        return;
    }
    let average_ms = st.spent.as_secs_f64() * 1000.0 / f64::from(st.frames);
    (st.window_start, st.frames, st.spent) = (None, 0, Duration::ZERO);
    let target_ms = 1000.0 / fps;
    let current = scale().unwrap_or(ceiling).min(ceiling);
    if average_ms > target_ms {
        st.fast = 0;
        st.slow += 1;
        if st.slow >= DOWN_AFTER {
            st.slow = 0;
            if let Some(&next) = STEPS.iter().find(|&&s| s < current - 0.001 && s >= st.floor - 0.001) {
                if st.last_up.is_some_and(|up| now - up < BOUNCE) {
                    st.up_after = (st.up_after * 2).min(UP_MOST);
                }
                set(st, now, next, average_ms, "down");
            }
        }
    } else if average_ms < target_ms * 5.0 / 6.0 {
        st.slow = 0;
        st.fast += 1;
        if st.fast >= st.up_after {
            st.fast = 0;
            if let Some(&next) = STEPS.iter().rev().find(|&&s| s > current + 0.001) {
                let next = next.min(ceiling);
                if next > current + 0.001 {
                    st.last_up = Some(now);
                    set(st, now, next, average_ms, "up");
                }
            }
        }
    } else {
        (st.slow, st.fast) = (0, 0);
    }
}

fn set(st: &mut State, now: Instant, scale: f32, average_ms: f64, way: &str) {
    SCALE.store(scale.to_bits(), Relaxed);
    st.settle_until = Some(now + SETTLE);
    tracing::info!(
        scale,
        average_ms = %format!("{average_ms:.1}"),
        up_after = st.up_after,
        "governor: render size {way} to {scale:.3} of the output"
    );
}

/// The card's memory past its budget for [`OVER_FOR`]: the textures one level
/// coarser.
fn memory(st: &mut State, now: Instant) {
    let Some(f) = crate::cardmem::figures() else { return };
    if f.used <= f.budget {
        st.over_since = None;
        return;
    }
    let since = *st.over_since.get_or_insert(now);
    if now - since < OVER_FOR {
        return;
    }
    st.over_since = None;
    let had = TEXTURE_DROP.load(Relaxed);
    if crate::cardmem::texture_drop() < 2 && had < 2 {
        TEXTURE_DROP.store(had + 1, Relaxed);
        tracing::info!(
            used_mb = f.used >> 20,
            budget_mb = f.budget >> 20,
            "governor: the card's memory past its budget; streamed textures {} level(s) coarser",
            had + 1
        );
    }
}
