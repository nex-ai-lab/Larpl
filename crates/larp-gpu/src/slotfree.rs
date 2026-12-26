//! The title's view slots go back to its pool only when no list in flight
//! can name them, and their host slots keep what they showed until then.
//!
//! The title gives a view slot back with `desc_view_pool_free`, a lock-free
//! push onto a list that is last in, first out, with no frame count and no
//! fence: the slot freed last is the next one handed out.
//! Two of its paths free a slot
//! while frames in flight still pick it by the index in their data (a
//! material's parameter change, the mip record's release): lists recorded
//! before the free, and for the mip record's release lists of the frame
//! being recorded at the free, recorded after it, carry the index (the same
//! section). On the console that shows nothing: at most one frame is in
//! flight, and a slot handed out again names nothing until its texture's
//! reads are complete, then complete memory. Here the slot's next view is of
//! a host texture whose bytes are copied in at the next submission, and a
//! list sent before reads the texture's piece of the heap as it was left.
//!
//! So the push waits: [`defer`] (from the detour of `desc_view_pool_free`,
//! on the title's thread) queues the slot, and it is pushed ([`send`], and
//! at each later free) when [`FRAMES`] frames have begun since and every
//! submission started by then has finished. The frames counted are the
//! title's submit thread's (`crate::frame::current`: the frame-begin items it
//! has processed), not its render thread's, and a frame's lists are all
//! submitted once the submit thread begins the next frame. While the render
//! thread records frame M, the last frame whose lists can name the slot is
//! M, and the count is M-2 at least: the render thread waits for the present
//! before the last, no more.
//! Once it has recorded M, that last frame is M+1, which the update thread
//! builds then and whose draw data may name the slot, and the count is M-1
//! at least. Either way the count rises by three before every such list is
//! submitted. Until the
//! push no view can be written in the slot: the pool does not have it. The
//! layer's own state is as before: the detour tells it at the title's call
//! that the slot is freed (`crate::descriptor` `view_slot_freeing`,
//! `view_slot_freed`), and its record reads as no view from then
//! ([`defer`] clears the word the push will overwrite with the list's link;
//! no title code reads a freed slot's record).
//!
//! The same wait keeps the host slot: a slot freed while it showed a texture
//! of `crate::texevents`' registry keeps showing it while the slot waits here
//! (`crate::texevents::freed_held`), for the lists above, which may run up to
//! the push. Just before the push [`send`] ends that hold, and the host slot
//! is made from its record, null (`crate::texevents::slot_returning`): after
//! the push the pool may give the slot to a view on any thread at once, and
//! that view's making must find the hold over. So no record is ever written
//! in a slot whose hold stands, and one clock, this module's, ends both.
//!
//! The pool has no count of its own and `desc_view_pool_alloc` returns 0
//! from an empty list, untested by its callers. More than [`LIMIT`] slots
//! waiting is taken as a fault of this module's: the oldest are pushed
//! early, their holds ended first all the same, counted and said once.
//!
//! What the push calls is the title's function as it was, which is a
//! compare-and-exchange loop on the pool's globals and may run on any
//! thread.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

/// Frames the submit thread must have begun since a free before its stamp
/// is taken (module comment).
const FRAMES: u64 = 3;

/// Slots waiting at most. The pool holds 327,680; a driven run frees up to
/// some 2,800 a frame.
const LIMIT: usize = 65_536;

/// Max ready slots returned inline on a single title `defer` call. Keeps
/// per-free work O(1) while still draining at 2x the free rate under
/// sustained streaming storms (overflow above [`LIMIT`] bypasses this cap).
const DEFER_DRAIN_CAP: usize = 2;

/// Max ready slots returned per `Host::submit` `send` call. Spreads a
/// burst of thousands of `+3 frame` frees smoothly across submissions
/// instead of hitching a single frame (overflow above [`LIMIT`] bypasses
/// this cap).
const SEND_DRAIN_CAP: usize = 128;
const BACKLOG_SHARE: usize = 64;
const RECLAIM_CAP: usize = 4096;

fn send_cap(waiting: usize) -> usize {
    SEND_DRAIN_CAP.max(waiting / BACKLOG_SHARE)
}

struct Waiting {
    slot: u64,
    /// The frame of the free.
    frame: u64,
    /// The last submission started when [`FRAMES`] frames had begun since
    /// the free; 0 until then.
    stamp: u64,
    ticket: u64,
}

struct Queue {
    entries: VecDeque<Waiting>,
    /// Length of the stamped prefix `entries[0..stamped]` whose entries all
    /// have `stamp != 0`; every entry at `stamped..` still has `stamp == 0`.
    /// Advancing this cursor avoids rescanning thousands of already-stamped
    /// entries on every `defer` / `send`.
    stamped: usize,
    horizon: u64,
}

impl Queue {
    const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            stamped: 0,
            horizon: u64::MAX,
        }
    }

    #[cfg(test)]
    fn push(&mut self, slot: u64, frame: u64) {
        self.push_ticketed(slot, frame, 0);
    }

    fn push_ticketed(&mut self, slot: u64, frame: u64, ticket: u64) {
        self.entries.push_back(Waiting { slot, frame, stamp: 0, ticket });
    }

    fn stamp_unlisted(&mut self, started: u64) {
        while let Some(w) = self.entries.get_mut(self.stamped) {
            if w.ticket == 0 || w.ticket >= self.horizon {
                break;
            }
            w.stamp = started.max(1);
            self.stamped += 1;
        }
    }

    fn held_past_limit(&self) -> bool {
        self.entries.len() > LIMIT && self.entries.front().is_some_and(|w| w.ticket != 0 && w.ticket >= self.horizon)
    }

    /// Stamps newly eligible entries starting at `self.stamped` and drains all
    /// entries whose wait is over (or that exceed `LIMIT`).
    #[cfg(test)]
    fn take_ready(&mut self, frame: u64, started: u64, finished: u64) -> (Vec<u64>, u64, u64) {
        self.take_ready_bounded(frame, started, finished, usize::MAX)
    }

    /// Stamps newly eligible entries starting at `self.stamped` and drains up
    /// to `max_normal` entries whose wait is over. Any backlog exceeding
    /// [`LIMIT`] is drained immediately regardless of `max_normal` so the
    /// title's view pool cannot starve.
    fn take_ready_bounded(
        &mut self,
        frame: u64,
        started: u64,
        finished: u64,
        max_normal: usize,
    ) -> (Vec<u64>, u64, u64) {
        if self.entries.is_empty() {
            return (Vec::new(), 0, 0);
        }
        // Oldest first, so the frames and the stamps rise along the queue.
        let stamp_value = started.max(1);
        while let Some(w) = self.entries.get_mut(self.stamped) {
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = stamp_value;
            self.stamped += 1;
        }
        let mut ready = Vec::new();
        let mut early = 0u64;
        let mut waited_frames = 0u64;
        while let Some(w) = self.entries.front() {
            let held = w.ticket != 0 && w.ticket >= self.horizon;
            let over = self.entries.len() > LIMIT && !held;
            if !over && (held || ready.len() >= max_normal || w.stamp == 0 || finished < w.stamp) {
                break;
            }
            let was_stamped = w.stamp != 0;
            early += u64::from(over && (!was_stamped || finished < w.stamp));
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            self.entries.pop_front();
            if was_stamped {
                self.stamped -= 1;
            }
        }
        (ready, early, waited_frames)
    }
}

#[repr(align(64))]
struct Aligned<T>(T);

impl<T> std::ops::Deref for Aligned<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
/// Lock-free mirror of `!QUEUE.entries.is_empty()` so [`send`] skips locking
/// `QUEUE` when idle. Isolated on its own cache line away from [`FRAME`].
static HAS_WAITING: Aligned<AtomicBool> = Aligned(AtomicBool::new(false));

/// `desc_view_pool_free` as it was (`apps/larp` `hooks`), as an address;
/// 0 until the detour is placed. Write-once, isolated from hot counters.
static PUSH: Aligned<AtomicUsize> = Aligned(AtomicUsize::new(0));

const DEFERRED: usize = 0;
const PUSHED: usize = 1;
const EARLY: usize = 2;
const WAITED_FRAMES: usize = 3;
/// Host slots made null while their slot waits here: of texture and other
/// views (must be 0: `crate::texevents::freed_held` keeps a registry
/// texture's), of buffer views (the draws' pass over the buffer views picked
/// by index, `crate::draw`, looks at a freed one again and makes it null).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const NULLED_WAITING: usize = 4;
const COUNTS: usize = 6;
static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static MOST: AtomicU64 = AtomicU64::new(0);
static RECLAIMED: AtomicU64 = AtomicU64::new(0);
static EARLY_SAID: AtomicU64 = AtomicU64::new(0);
static HELD_SAID: AtomicBool = AtomicBool::new(false);
static MISSING_PUSH_SAID: AtomicBool = AtomicBool::new(false);
/// Diagnostics: the slots in [`QUEUE`], by their record's address, for
/// [`nulled`].
#[cfg(feature = "diagnostics")]
static WAITING: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// Diagnostics: whether the slot at `slot` (its record's address) waits
/// here for its push.
#[cfg(feature = "diagnostics")]
pub(crate) fn waits(slot: u64) -> bool {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&slot))
}

/// The detour is placed: `push` is `desc_view_pool_free` as it was.
pub fn placed(push: usize) {
    PUSH.store(push, Release);
}

/// The registered `desc_view_pool_free` trampoline, or `0` if [`placed`] was never called.
pub fn push_target() -> usize {
    PUSH.load(Acquire)
}

/// The title freed the view slot at `slot` (its record's address), and the
/// layer has been told: the record reads as no view from here on, and the
/// slot goes back to the title's pool when no list in flight can name it
/// (module comment). The slots that can go back now do.
fn native_marks(freeing: bool) -> (u64, u64) {
    if !crate::pc_bindless::native_emit() {
        return (0, u64::MAX);
    }
    let ticket = if freeing { crate::draw::native_free_ticket() } else { 0 };
    (ticket, crate::draw::native_free_horizon())
}

pub fn defer(slot: u64) {
    crate::descriptor::invalidate_record(slot);
    FRAME[DEFERRED].fetch_add(1, Relaxed);
    #[cfg(feature = "diagnostics")]
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(slot);
    let push = PUSH.load(Acquire);
    if push == 0 && !MISSING_PUSH_SAID.swap(true, Relaxed) {
        tracing::error!(
            "freed view slots: desc_view_pool_free original was not registered via slotfree::placed; freed slots cannot return to the title pool"
        );
    }
    let (ticket, horizon) = native_marks(true);
    let (ready, early, waited_frames) = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let frame = crate::frame::current();
        q.horizon = horizon;
        q.push_ticketed(slot, frame, ticket);
        MOST.fetch_max(q.entries.len() as u64, Relaxed);
        let out = if push != 0 {
            let (started, finished) = (crate::host::started(), crate::host::finished());
            q.take_ready_bounded(frame, started, finished, DEFER_DRAIN_CAP)
        } else {
            (Vec::new(), 0, 0)
        };
        HAS_WAITING.store(!q.entries.is_empty(), Release);
        out
    };
    if push != 0 {
        finish_send(push, ready, early, waited_frames);
    }
}

/// Pushes the slots whose wait is over (module comment), each after the
/// layer's hold on its host slot is ended; from [`defer`] and once a
/// submission (`Host::submit`). The holds are ended outside the queue's
/// lock: ending one takes the registry's lock and makes the host slot.
pub(crate) fn send() {
    drain(send_cap, false);
}

/// Gives the title's empty pool every waiting slot no list can name, up to a bounded batch; how many went back.
pub fn reclaim() -> usize {
    let returned = drain(|_| RECLAIM_CAP, true);
    RECLAIMED.fetch_add(returned as u64, Relaxed);
    returned
}

fn drain(cap: impl FnOnce(usize) -> usize, starved: bool) -> usize {
    let push = PUSH.load(Acquire);
    if push == 0 || !HAS_WAITING.load(Acquire) {
        return 0;
    }
    let (_, horizon) = native_marks(false);
    let (ready, early, waited_frames) = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
            return 0;
        }
        q.horizon = horizon;
        let frame = crate::frame::current();
        let (started, finished) = (crate::host::started(), crate::host::finished());
        if starved {
            q.stamp_unlisted(started);
        }
        if q.held_past_limit() && !HELD_SAID.swap(true, Relaxed) {
            let lists = crate::draw::native_view_tracker();
            tracing::warn!(
                waiting = q.entries.len(),
                horizon,
                recording = lists.recording_count(),
                submitted = lists.submitted_count(),
                "freed view slots: more than {LIMIT} wait for a command list that is still held (said once)"
            );
        }
        let cap = cap(q.entries.len());
        let out = q.take_ready_bounded(frame, started, finished, cap);
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
        }
        out
    };
    let returned = ready.len();
    finish_send(push, ready, early, waited_frames);
    returned
}

/// Logs the largest backlog of freed view slots and how many an empty pool took back.
pub fn log_exit_summary() {
    let waiting = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
    tracing::info!(
        most_waiting = MOST.load(Relaxed),
        waiting,
        reclaimed = RECLAIMED.load(Relaxed),
        "freed view slots: held back from the title's pool"
    );
}

fn finish_send(push: usize, ready: Vec<u64>, early: u64, waited_frames: u64) {
    if waited_frames > 0 {
        FRAME[WAITED_FRAMES].fetch_add(waited_frames, Relaxed);
    }
    if early > 0 {
        FRAME[EARLY].fetch_add(early, Relaxed);
        if EARLY_SAID.swap(1, Relaxed) == 0 {
            tracing::warn!(
                "freed view slots: more than {LIMIT} wait to go back to the title's pool; the oldest go back before \
                 their lists have finished (said once; counted in the periodic line)"
            );
        }
    }
    if ready.is_empty() {
        return;
    }
    FRAME[PUSHED].fetch_add(ready.len() as u64, Relaxed);
    #[cfg(feature = "diagnostics")]
    if let Some(w) = WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for &slot in &ready {
            w.remove(&slot);
        }
    }
    // SAFETY: `desc_view_pool_free(slot)` as it was, for a slot the title
    // freed and nothing has taken since; a compare-and-exchange loop on the
    // pool's list, on any thread.
    let push: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    for slot in ready {
        // Before the push: once the pool has the slot, a view written there
        // on another thread is made at once and must find no hold.
        crate::texevents::slot_returning(slot);
        crate::descriptor::view_slot_returning(slot);
        // The original push stores the link over the tag. Bracket it too,
        // without holding the stripe while notifying host slot users above.
        let _changing = crate::pc_bindless::watch::changing_at(slot);
        let _writing = crate::descriptor::writing(slot);
        push(slot);
    }
}

/// Diagnostics: the host slot of the title slot at `handle` was made null;
/// `buffer`: it held a buffer view. Counted if the slot waits here; of
/// texture and other views, counted by `what` it showed (the texture's
/// description) for the periodic line, and the first [`SAID`] since the
/// start or the title's last frame reset ([`frame_reset`]) said with `how`
/// (who made it null). What it showed, if it was so counted.
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
pub(crate) fn nulled(handle: u64, buffer: bool, what: impl FnOnce() -> String, how: impl FnOnce() -> String) -> Option<String> {
    #[cfg(feature = "diagnostics")]
    if PUSH.load(Relaxed) != 0
        && WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&handle))
    {
        FRAME[NULLED_WAITING + usize::from(buffer)].fetch_add(1, Relaxed);
        if !buffer {
            let what = what();
            if NULLED_SAID.fetch_add(1, Relaxed) < SAID {
                tracing::trace!(
                    "freed view slots: the host slot of {handle:#x} made null while the slot is held back: it showed \
                     {what}; {} (frame {})",
                    how(),
                    crate::frame::current()
                );
            }
            *NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(what.clone()).or_insert(0) += 1;
            return Some(what);
        }
    }
    None
}

/// The title's frame reset begins (`crate::dlss::resetting`): diagnostics
/// builds say the next [`SAID`] nulls of [`nulled`] again, those of what the
/// reset releases.
pub(crate) fn frame_reset() {
    #[cfg(feature = "diagnostics")]
    {
        NULLED_SAID.store(0, Relaxed);
        tracing::debug!("freed view slots: the title's frame reset begins (frame {})", crate::frame::current());
    }
}

/// The nulls [`nulled`] says at most, from the start and from each frame
/// reset.
#[cfg(feature = "diagnostics")]
const SAID: u64 = 200;
#[cfg(feature = "diagnostics")]
static NULLED_SAID: AtomicU64 = AtomicU64::new(0);
/// Since the last line: the nulls [`nulled`] counted of texture and other
/// views, by what the slot showed.
#[cfg(feature = "diagnostics")]
static NULLED_BY: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// The periodic line (diagnostics builds): per frame, the frees held back
/// and the slots pushed, how long they waited, those pushed early for the
/// limit (must be 0), and the host slots made null while they waited
/// ([`nulled`]), then those of texture and other views by what they showed.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64);
        let waiting = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
        if c[DEFERRED] > 0.0 || waiting > 0 {
            tracing::debug!(
                "freed view slots per frame: {:.1} held back from the title's pool, {:.1} given back (after {:.1} frames \
                 on average), {:.2} given back early for the limit of {LIMIT} waiting (expected 0); host slots made \
                 null while their slot was held back: of texture and other views {:.2} (expected 0), of buffer views \
                 {:.2}; now {waiting} wait, the most since the start {}",
                c[DEFERRED] / frames,
                c[PUSHED] / frames,
                if c[PUSHED] > 0.0 { c[WAITED_FRAMES] / c[PUSHED] } else { 0.0 },
                c[EARLY] / frames,
                c[NULLED_WAITING] / frames,
                c[NULLED_WAITING + 1] / frames,
                MOST.load(Relaxed),
            );
        }
        let by = NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        if !by.is_empty() {
            let mut by: Vec<(String, u64)> = by.into_iter().collect();
            by.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let kinds = by.len();
            let most: Vec<String> = by.iter().take(16).map(|(what, n)| format!("{n} of {what}")).collect();
            tracing::debug!(
                "freed view slots: host slots of texture and other views made null while held back since the last \
                 line, by what they showed ({kinds} kinds, the 16 most): {}",
                most.join("; ")
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_take_ready(
        q: &mut VecDeque<Waiting>,
        frame: u64,
        started: u64,
        finished: u64,
    ) -> (Vec<u64>, u64, u64) {
        if q.is_empty() {
            return (Vec::new(), 0, 0);
        }
        for w in q.iter_mut() {
            if w.stamp != 0 {
                continue;
            }
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = started.max(1);
        }
        let mut ready = Vec::new();
        let mut early = 0u64;
        let mut waited_frames = 0u64;
        while let Some(w) = q.front() {
            let over = q.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            early += u64::from(over && (w.stamp == 0 || finished < w.stamp));
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            q.pop_front();
        }
        (ready, early, waited_frames)
    }

    #[test]
    fn queue_stamp_cursor_matches_full_scan_and_limit_eviction() {
        let mut fast = Queue::new();
        let mut reference: VecDeque<Waiting> = VecDeque::new();
        let mut slot = 0x1000u64;
        let mut frame = 1u64;
        let mut started = 1u64;
        let mut finished = 0u64;

        let check_invariant = |q: &Queue, r: &VecDeque<Waiting>| {
            assert_eq!(q.entries.len(), r.len());
            assert!(q.stamped <= q.entries.len());
            for (i, (a, b)) in q.entries.iter().zip(r.iter()).enumerate() {
                assert_eq!((a.slot, a.frame, a.stamp), (b.slot, b.frame, b.stamp));
                if i < q.stamped {
                    assert_ne!(a.stamp, 0, "prefix index {i} must be stamped");
                } else {
                    assert_eq!(a.stamp, 0, "suffix index {i} must be unstamped");
                }
            }
        };

        // Steady-state frames with staggered submissions & finishes.
        for step in 0..400u64 {
            if step % 20 == 0 {
                frame += 1;
            }
            if step % 7 == 0 {
                started += 1;
            }
            if step % 11 == 0 && finished < started {
                finished += 1;
            }
            for _ in 0..5 {
                slot += 0x20;
                fast.push(slot, frame);
                reference.push_back(Waiting { slot, frame, stamp: 0, ticket: 0 });
                let got = fast.take_ready(frame, started, finished);
                let exp = ref_take_ready(&mut reference, frame, started, finished);
                assert_eq!(got, exp);
                check_invariant(&fast, &reference);
            }
        }

        // Drain everything.
        frame += FRAMES + 1;
        started += 1;
        finished = started;
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert!(fast.entries.is_empty());
        assert_eq!(fast.stamped, 0);

        // Exceed LIMIT while stamped == 0 (all unstamped -> early eviction must not underflow stamped).
        for _ in 0..=LIMIT + 10 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0, ticket: 0 });
        }
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.1, 11);
        assert_eq!(fast.stamped, 0);
        check_invariant(&fast, &reference);

        // Exceed LIMIT with a mix of stamped (unfinished) and unstamped entries.
        frame += FRAMES;
        started += 10;
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(fast.stamped, LIMIT);
        for _ in 0..5 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0, ticket: 0 });
        }
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.1, 5);
        assert_eq!(fast.stamped, LIMIT - 5);
        check_invariant(&fast, &reference);
    }

    #[test]
    fn take_ready_bounded_spreads_burst_and_bypasses_cap_over_limit() {
        let mut q = Queue::new();
        let burst = 2_800usize;
        for i in 0..burst {
            q.push(0x1000 + (i as u64) * 0x20, 1);
        }
        // Frame 1 + FRAMES (=4) stamps all 2,800 entries; once finished >= stamp,
        // bounded calls drain strictly in FIFO order without exceeding the cap.
        let (first_defer, early, _) = q.take_ready_bounded(4, 10, 10, DEFER_DRAIN_CAP);
        assert_eq!(early, 0);
        assert_eq!(first_defer.len(), DEFER_DRAIN_CAP);
        assert_eq!(q.entries.len(), burst - DEFER_DRAIN_CAP);
        assert_eq!(q.stamped, q.entries.len());

        let (first_send, early, _) = q.take_ready_bounded(4, 10, 10, SEND_DRAIN_CAP);
        assert_eq!(early, 0);
        assert_eq!(first_send.len(), SEND_DRAIN_CAP);
        assert_eq!(q.entries.len(), burst - DEFER_DRAIN_CAP - SEND_DRAIN_CAP);
        assert_eq!(q.stamped, q.entries.len());

        let mut drained = Vec::with_capacity(burst);
        drained.extend(first_defer);
        drained.extend(first_send);
        while !q.entries.is_empty() {
            let (batch, early, _) = q.take_ready_bounded(4, 10, 10, SEND_DRAIN_CAP);
            assert_eq!(early, 0);
            assert!(!batch.is_empty() && batch.len() <= SEND_DRAIN_CAP);
            drained.extend(batch);
            assert_eq!(q.stamped, q.entries.len());
        }
        assert_eq!(drained.len(), burst);
        for (i, &slot) in drained.iter().enumerate() {
            assert_eq!(slot, 0x1000 + (i as u64) * 0x20);
        }

        // Overflow above LIMIT bypasses the normal cap immediately so the pool cannot starve.
        for i in 0..(LIMIT + 17) {
            q.push(0x10_0000 + (i as u64) * 0x20, 10);
        }
        let (overflow, early, _) = q.take_ready_bounded(10, 20, 20, DEFER_DRAIN_CAP);
        assert_eq!(overflow.len(), 17);
        assert_eq!(early, 17);
        assert_eq!(q.entries.len(), LIMIT);
        assert_eq!(q.stamped, 0);
    }

    #[test]
    fn a_world_of_freed_slots_returns_within_a_load() {
        const WORLD: usize = 190_000;
        const LEFT: usize = 10_000;
        let submissions = |cap: fn(usize) -> usize| {
            let mut q = Queue::new();
            q.horizon = 2;
            for i in 0..WORLD {
                q.push_ticketed(0x1000 + (i as u64) * 0x20, 1, 1);
            }
            let held = std::mem::replace(&mut q.horizon, 1);
            let (ready, early, _) = q.take_ready_bounded(1 + FRAMES, 10, 10, cap(WORLD));
            assert_eq!((ready.len(), early, q.entries.len()), (0, 0, WORLD));
            q.horizon = held;
            let mut sent = 0;
            while q.entries.len() > LEFT {
                let waiting = q.entries.len();
                sent += 1;
                let (ready, early, _) = q.take_ready_bounded(1 + FRAMES, 10, 10, cap(waiting));
                assert_eq!(early, 0);
                assert!(ready.len() >= cap(waiting), "submission {sent}");
            }
            sent
        };
        assert!(submissions(send_cap) < 200);
        assert_eq!(send_cap(2_800), SEND_DRAIN_CAP);
    }

    #[test]
    fn a_ticketed_slot_is_never_released_early_under_pressure() {
        let mut q = Queue::new();
        q.horizon = 7;
        q.push_ticketed(0x40, 10, 7);
        for i in 0..(LIMIT + 17) {
            q.push(0x10_0000 + (i as u64) * 0x20, 10);
        }
        let (ready, early, _) = q.take_ready_bounded(10, 20, 20, DEFER_DRAIN_CAP);
        assert_eq!((ready.len(), early), (0, 0));
        assert_eq!(q.entries.len(), LIMIT + 18);
        let (ready, early, _) = q.take_ready_bounded(10 + FRAMES, 20, 20, usize::MAX);
        assert_eq!((ready.len(), early), (0, 0));

        q.horizon = 8;
        let (ready, early, _) = q.take_ready_bounded(10 + FRAMES, 20, 20, SEND_DRAIN_CAP);
        assert_eq!(ready[0], 0x40);
        assert_eq!(early, 0);
        assert_eq!(ready.len(), 18.max(SEND_DRAIN_CAP));
    }

    #[test]
    fn a_ticketed_slot_past_its_lists_waits_out_its_frames_like_any_other() {
        let mut q = Queue::new();
        q.horizon = 9;
        q.push_ticketed(0x40, 10, 3);
        q.push(0x60, 10);
        let (ready, ..) = q.take_ready_bounded(10, 20, 20, usize::MAX);
        assert!(ready.is_empty());
        let (ready, early, _) = q.take_ready_bounded(10 + FRAMES, 20, 19, usize::MAX);
        assert_eq!((ready.len(), early), (0, 0));
        let (ready, early, _) = q.take_ready_bounded(10 + FRAMES, 20, 20, usize::MAX);
        assert_eq!((ready, early), (vec![0x40, 0x60], 0));
    }

    #[test]
    fn a_starved_pool_gets_unlisted_slots_back_while_no_frame_begins() {
        let mut q = Queue::new();
        q.horizon = 8;
        for (slot, ticket) in [(0x40, 5), (0x60, 7), (0x80, 8), (0xa0, 5)] {
            q.push_ticketed(slot, 10, ticket);
        }
        assert!(q.take_ready_bounded(10, 20, 20, usize::MAX).0.is_empty());

        q.stamp_unlisted(20);
        assert_eq!(q.stamped, 2);
        assert!(q.take_ready_bounded(10, 20, 19, usize::MAX).0.is_empty());
        assert_eq!(q.take_ready_bounded(10, 20, 20, usize::MAX), (vec![0x40, 0x60], 0, 0));
        assert_eq!((q.stamped, q.entries.len()), (0, 2));

        q.horizon = 9;
        q.stamp_unlisted(20);
        assert_eq!(q.take_ready_bounded(10, 20, 20, usize::MAX), (vec![0x80, 0xa0], 0, 0));
    }

    #[test]
    fn a_starved_pool_leaves_slots_without_a_ticket_to_their_frames() {
        let mut q = Queue::new();
        q.push(0x40, 10);
        q.stamp_unlisted(20);
        assert!(q.take_ready_bounded(12, 20, 20, usize::MAX).0.is_empty());
        assert_eq!(q.take_ready_bounded(13, 20, 20, usize::MAX).0, [0x40]);
    }

    #[test]
    fn a_backlog_past_the_limit_is_reported_only_behind_a_held_list() {
        let mut q = Queue::new();
        q.horizon = 5;
        (0..=LIMIT as u64).for_each(|i| q.push_ticketed(0x40 + i * 0x20, 10, 5));
        assert!(q.held_past_limit());
        q.horizon = 6;
        assert!(!q.held_past_limit());
        q.horizon = 5;
        q.entries.pop_back();
        assert!(!q.held_past_limit());
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_slotfree_cursor_vs_full_scan() {
        use std::time::Instant;

        // Driven run: ~2,800 frees/frame x 3+ frames queued (~8,400 entries, first 2,800 stamped waiting on GPU finish).
        let mut fast = Queue::new();
        let mut old: VecDeque<Waiting> = VecDeque::new();
        for f in 1..=4u64 {
            for i in 0..2_800u64 {
                let s = (f << 20) + i * 32;
                fast.push(s, f);
                old.push_back(Waiting { slot: s, frame: f, stamp: 0, ticket: 0 });
            }
        }
        // Frame 4: frame-1 entries get stamped with stamp=10 (still in flight, finished=9).
        let _ = fast.take_ready(4, 10, 9);
        let _ = ref_take_ready(&mut old, 4, 10, 9);

        let defers = 2_800u64;
        let t0 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            old.push_back(Waiting { slot: s, frame: 4, stamp: 0, ticket: 0 });
            let (ready, _, _) = ref_take_ready(&mut old, 4, 10, 9);
            std::hint::black_box(ready);
        }
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            fast.push(s, 4);
            let (ready, _, _) = fast.take_ready(4, 10, 9);
            std::hint::black_box(ready);
        }
        let new_dt = t1.elapsed();

        eprintln!(
            "{defers} defers in one frame (2,800 stamped + 8,400 queued): old(O(N^2) rescan)={:.3} ms -> new(O(1) cursor)={:.3} ms, speedup={:.1}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }

    #[test]
    fn defer_and_send_drain_only_after_placed_registers_original() {
        let exe = std::env::current_exe().unwrap();
        let output = std::process::Command::new(&exe)
            .args(["--exact", "slotfree::tests::defer_and_send_drain_child", "--nocapture"])
            .env("LARP_TEST_SLOTFREE_DRAIN", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "stdout={stdout}\nstderr={stderr}");
        assert!(stdout.contains("1 passed"), "child test did not run: {stdout}");
        assert!(stdout.contains("SLOTFREE_DRAIN_OK"), "missing marker: {stdout}");
    }

    #[test]
    fn defer_and_send_drain_child() {
        use std::sync::atomic::AtomicU64;

        if std::env::var_os("LARP_TEST_SLOTFREE_DRAIN").is_none() {
            return;
        }

        static PUSHED_SLOTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        static PUSH_CALLS: AtomicU64 = AtomicU64::new(0);

        extern "system" fn mock_push(slot: u64) -> u64 {
            PUSH_CALLS.fetch_add(1, Relaxed);
            PUSHED_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).push(slot);
            0
        }

        assert_eq!(push_target(), 0);
        let sub = crate::host::test_begin_in_flight();

        let mut slot_mem = [0x55u64; 4];
        let slot = slot_mem.as_mut_ptr() as u64;

        // Without placed(), defer() queues the slot and send() never drains it.
        defer(slot);
        for _ in 0..FRAMES {
            crate::frame::begin_next();
        }
        send();
        assert_eq!(PUSH_CALLS.load(Relaxed), 0);
        assert!(HAS_WAITING.load(Acquire));
        assert_eq!(QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.len(), 1);

        // After placed(), send() stamps the entry but waits for submission completion.
        let target = mock_push as *const () as usize;
        placed(target);
        assert_eq!(push_target(), target);
        send();
        assert_eq!(PUSH_CALLS.load(Relaxed), 0);
        assert!(HAS_WAITING.load(Acquire));
        {
            let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(q.entries.len(), 1);
            assert_eq!(q.stamped, 1);
        }

        // Completing the stamped submission lets send() drain the queue once.
        crate::host::test_finish_in_flight(sub);
        send();
        assert_eq!(PUSH_CALLS.load(Relaxed), 1);
        assert_eq!(*PUSHED_SLOTS.lock().unwrap_or_else(|e| e.into_inner()), vec![slot]);
        assert!(!HAS_WAITING.load(Acquire));
        {
            let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(q.entries.is_empty());
            assert_eq!(q.stamped, 0);
        }

        // A second send() must not push a duplicate.
        send();
        assert_eq!(PUSH_CALLS.load(Relaxed), 1);
        assert!(!HAS_WAITING.load(Acquire));
        assert!(QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.is_empty());

        let sub = crate::host::test_begin_in_flight();
        let mut starved_mem = vec![[0x55u64; 4]; SEND_DRAIN_CAP * 2];
        let starved: Vec<u64> = starved_mem.iter_mut().map(|record| record.as_mut_ptr() as u64).collect();
        starved.iter().for_each(|&slot| defer(slot));
        for _ in 0..FRAMES {
            crate::frame::begin_next();
        }
        assert_eq!(reclaim(), 0);
        crate::host::test_finish_in_flight(sub);
        assert_eq!(reclaim(), starved.len());
        assert_eq!(RECLAIMED.load(Relaxed), starved.len() as u64);
        assert_eq!(PUSHED_SLOTS.lock().unwrap_or_else(|e| e.into_inner())[1..], starved);
        assert!(!HAS_WAITING.load(Acquire));
        assert_eq!(reclaim(), 0);

        println!("SLOTFREE_DRAIN_OK");
    }
}
