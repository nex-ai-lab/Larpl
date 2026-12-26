//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice, and the streaming pressure
//!   ([`Pressure`]) thins the far bands first while the pool refuses loads or
//!   the use is past the target;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

pub(crate) mod commit;
pub(crate) mod trim;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// Share of the card's dedicated memory the budget is held to (`LARP_CARD_BUDGET_PERCENT`,
/// `vram_limit` in settings.ini): 0 = none, else 50..=95.
static PERCENT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Holds the layer's VRAM budget to `percent` of dedicated VRAM (0 = none, else clamped 50..=95).
pub fn ask_percent(percent: u32) {
    let p = if percent == 0 { 0 } else { percent.clamp(50, 95) };
    if PERCENT.swap(p, Relaxed) != p {
        tracing::info!(
            percent = p,
            "card memory: video memory limit (0: none); caps the budget to a share of dedicated VRAM"
        );
    }
}

fn percent_cap() -> u64 {
    let percent = u64::from(PERCENT.load(Relaxed));
    if percent == 0 {
        return 0;
    }
    static TOTAL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let total = match TOTAL.get() {
        Some(t) => *t,
        None => {
            let Some(t) = crate::host::host().and_then(|h| h.dedicated_video_memory()) else {
                return 0;
            };
            *TOTAL.get_or_init(|| t)
        }
    };
    total / 100 * percent
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
    pub(crate) non_local: [u64; 2],
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }

    /// Whether DXGI-reported usage currently exceeds the active budget.
    pub(crate) fn over_budget(&self) -> bool {
        self.budget != 0 && self.used > self.budget
    }

    /// A budget under [`TIGHT_BUDGET`]: the 6 to 8 GB cards, where the idle
    /// and scratch pools start trimming at [`compaction_threshold_for`].
    pub(crate) fn tight_budget(&self) -> bool {
        self.budget < TIGHT_BUDGET
    }

    /// Whether the idle and scratch pools trim now: the use within the
    /// [`reserve`](Self::reserve) of the target, or past the compaction
    /// threshold on a tight budget.
    pub(crate) fn idle_trim_due(&self) -> bool {
        self.near_target() || self.used > compaction_threshold_for(*self, self.tight_budget())
    }

    pub(crate) fn near_target(&self) -> bool {
        self.used.saturating_add(self.reserve()) >= self.target()
    }

    // Small DXGI budgets keep the reserve as recovery hysteresis.
    fn pressure_near_target(self) -> bool {
        self.system < PRESSURE_HYSTERESIS_BUDGET && self.near_target()
    }
}

/// The budget under which [`Figures::tight_budget`] holds.
const TIGHT_BUDGET: u64 = 10 << 30;

/// The use past which the idle and scratch pools trim: on a tight budget
/// 85% of it, at most the target, so they give room back before the system
/// starts paging; otherwise the target. Ported from livingprism.
pub(crate) fn compaction_threshold_for(f: Figures, tight: bool) -> u64 {
    if tight { (f.budget.saturating_mul(85) / 100).min(f.target()) } else { f.target() }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    slabs: u64,
    placed: u64,
    looked: u64,
}

impl Look {
    fn record_memory(&mut self, figures: Option<Figures>, heap_bytes: Option<[u64; 2]>, room_word: &AtomicU64) {
        self.figures = figures;
        self.heaps = heap_bytes.map_or(0, |[heaps, _]| heaps);
        publish_room(room_word, figures.map(room_under_target));
    }
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0, slabs: 0, placed: 0, looked: 0 });

/// The card's room under the target at the last look, with the count of
/// looks it is from, in one word ([`room`]): the count in the high 32 bits,
/// the room in the low 32 in [`ROOM_UNIT`]s, [`NO_FIGURES`] where the system
/// reports none.
static ROOM_LOOK: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
const ROOM_UNIT: u64 = 64 << 10;
const NO_FIGURES: u32 = u32::MAX;

fn publish_room(word: &AtomicU64, room: Option<u64>) {
    let units = room.map_or(NO_FIGURES, |r| (r / ROOM_UNIT).min(u64::from(NO_FIGURES - 1)) as u32);
    let _ = word.fetch_update(std::sync::atomic::Ordering::Release, Relaxed, |w| {
        Some(((w >> 32).wrapping_add(1) & 0xFFFF_FFFF) << 32 | u64::from(units))
    });
}

fn read_room(word: &AtomicU64) -> (u64, Option<u64>) {
    let w = word.load(std::sync::atomic::Ordering::Acquire);
    let units = w as u32;
    (w >> 32, (units != NO_FIGURES).then(|| u64::from(units) * ROOM_UNIT))
}

/// The card's room under the target as of the last look ([`ROOM_LOOK`]),
/// lock-free so `crate::pager`'s loan can read it under title locks. Committed
/// texture heap slack stays in DXGI usage.
pub(crate) fn room() -> (u64, Option<u64>) {
    read_room(&ROOM_LOOK)
}

fn room_under_target(f: Figures) -> u64 {
    f.target().saturating_sub(f.used)
}

#[cfg(test)]
pub(crate) fn set_room(room: Option<u64>) {
    publish_room(&ROOM_LOOK, room);
}

#[cfg(test)]
pub(crate) fn hold_look_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none.
struct RefreshedLook {
    figures: Option<Figures>,
    budget_moved: bool,
}

fn look() -> (std::sync::MutexGuard<'static, Look>, Option<RefreshedLook>) {
    look_with(false)
}

fn look_with(force: bool) -> (std::sync::MutexGuard<'static, Look>, Option<RefreshedLook>) {
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !force && l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l, None);
    }
    let prev_figures = l.figures;
    let asked = match (percent_cap(), ASKED.load(Relaxed)) {
        (0, a) => a,
        (p, 0) => p,
        (p, a) => p.min(a),
    };
    let figures = video_memory().map(|[system, used, shared_budget, shared_used]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
        non_local: [shared_budget, shared_used],
    });
    l.record_memory(figures, crate::texheap::bytes(), &ROOM_LOOK);
    l.slabs = crate::ownedslab::stats().1;
    LEDGER.observe(l.figures.map(|f| (f.target(), f.budget, f.used)));
    let prev_state = LookState::of(prev_figures);
    let next_state = LookState::of(l.figures);
    LOOK_STATE.store(next_state as u8, Relaxed);
    LOOK_PRESSURE_NEAR_TARGET.store(l.figures.is_some_and(Figures::pressure_near_target), Relaxed);
    let budget_moved = match (prev_figures, l.figures) {
        (Some(prev), Some(curr)) => {
            curr.budget < prev.budget
                || (next_state as u8) > (prev_state as u8)
        }
        (None, Some(curr)) => curr.used > curr.target(),
        _ => false,
    };
    l.placed = 0;
    l.looked += 1;
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    let refreshed = RefreshedLook { figures: l.figures, budget_moved };
    (l, Some(refreshed))
}

/// Side-effect-free VRAM figures snapshot for the background trimmer and
/// synchronous OOM reclaim:
/// - `fresh == false`: reads the latest cached `LOOK` figures via `try_lock()`
///   without issuing extra DXGI queries, flipping `EMPTY_TRIM_ASKED`,
///   advancing `WDDM_SPILL_GUARD`, or blocking render threads.
/// - `fresh == true`: queries `video_memory()` directly without mutating
///   `LOOK` or deferred-trim flags.
pub(crate) fn figures_readonly(fresh: bool) -> Option<Figures> {
    if !fresh {
        return LOOK.try_lock().ok().and_then(|l| l.figures);
    }
    let asked = match (percent_cap(), ASKED.load(Relaxed)) {
        (0, a) => a,
        (p, 0) => p,
        (p, a) => p.min(a),
    };
    video_memory().map(|[system, used, shared_budget, shared_used]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
        non_local: [shared_budget, shared_used],
    })
}

/// The WDDM spill guard applies from 7 through 17 GiB of dedicated VRAM.
const SPILL_GUARD_MIN_DEDICATED: u64 = crate::heaps::TINY_CARD;
const SPILL_GUARD_MAX_DEDICATED: u64 = 17 << 30;
const SPILL_SUSTAINED_LOOKS: u32 = 12;
const SPILL_TRIM_COOLDOWN_LOOKS: u32 = 30;
const SPILL_CARD_POOL_KEEP_EMPTY: usize = 2;

#[inline]
const fn spill_guard_eligible(dedicated: u64) -> bool {
    dedicated >= SPILL_GUARD_MIN_DEDICATED && dedicated <= SPILL_GUARD_MAX_DEDICATED
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct WddmSpillAction {
    warn: bool,
    trim: bool,
    sustained: u32,
}

#[derive(Default)]
struct WddmSpillGuard {
    over_streak: u32,
    cooldown: u32,
    warned: bool,
}

impl WddmSpillGuard {
    const fn new() -> Self {
        Self { over_streak: 0, cooldown: 0, warned: false }
    }

    fn observe(&mut self, dedicated: u64, figures: Figures) -> WddmSpillAction {
        if !spill_guard_eligible(dedicated) {
            self.over_streak = 0;
            return WddmSpillAction::default();
        }
        if figures.system > 0 && figures.used > figures.system {
            self.over_streak = self.over_streak.saturating_add(1);
            if self.over_streak >= SPILL_SUSTAINED_LOOKS {
                let warn = !self.warned;
                self.warned = true;
                let trim = self.cooldown == 0;
                if trim {
                    self.cooldown = SPILL_TRIM_COOLDOWN_LOOKS;
                } else {
                    self.cooldown -= 1;
                }
                return WddmSpillAction { warn, trim, sustained: self.over_streak };
            }
        } else {
            self.over_streak = 0;
            self.cooldown = self.cooldown.saturating_sub(1);
        }
        WddmSpillAction { warn: false, trim: false, sustained: self.over_streak }
    }
}

static WDDM_SPILL_GUARD: Mutex<WddmSpillGuard> = Mutex::new(WddmSpillGuard::new());
static SPILL_TRIM_ASKED: AtomicBool = AtomicBool::new(false);
static EMPTY_TRIM_ASKED: AtomicBool = AtomicBool::new(false);
static DRAINING: AtomicBool = AtomicBool::new(false);
static RELEASED_LOOK: AtomicU64 = AtomicU64::new(0);
static SPILL_TRIM_RUNNING: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
static TEST_CARD: Mutex<Option<[u64; 3]>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn card_for_test(card: Option<[u64; 3]>) {
    *TEST_CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = card;
}

#[cfg(test)]
fn test_card() -> Option<[u64; 3]> {
    *TEST_CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
pub(crate) fn spill_one_look_short(card: [u64; 3]) {
    use_test_card(card);
    for _ in 1..SPILL_SUSTAINED_LOOKS {
        crate::frame::begin_next();
        assert!(figures().is_some());
    }
    crate::frame::begin_next();
}

pub(crate) fn empty_trim_pending() -> bool {
    EMPTY_TRIM_ASKED.load(std::sync::atomic::Ordering::SeqCst) || DRAINING.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) fn spill_state() -> (bool, bool) {
    let cooling = WDDM_SPILL_GUARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner).cooldown > 0;
    (cooling, SPILL_TRIM_ASKED.load(std::sync::atomic::Ordering::Acquire))
}

#[cfg(test)]
pub(crate) fn empty_trim_asked() -> bool {
    EMPTY_TRIM_ASKED.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(test)]
pub(crate) fn hold_drain_for_test(f: impl FnOnce()) {
    let owner = Draining::take().expect("no drain running");
    f();
    drop(owner);
}

#[cfg(test)]
pub(crate) fn ask_empty_trim_again_for_test() {
    EMPTY_TRIM_ASKED.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
pub(crate) fn use_test_card(card: [u64; 3]) {
    *TEST_CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(card);
}

fn video_memory() -> Option<[u64; 4]> {
    #[cfg(test)]
    if let Some([_, system, used]) = test_card() {
        return Some([system, used, 0, 0]);
    }
    crate::host::host().and_then(|h| h.video_memory())
}

fn spill_dedicated() -> u64 {
    #[cfg(test)]
    if let Some([dedicated, ..]) = test_card() {
        return dedicated;
    }
    card_dedicated()
}

fn card_dedicated() -> u64 {
    static DEDICATED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&bytes) = DEDICATED.get() {
        return bytes;
    }
    match crate::host::host_if_initialized().map(crate::host::Host::adapter_memory) {
        Some(bytes) if bytes > 0 => *DEDICATED.get_or_init(|| bytes),
        _ => 0,
    }
}

fn check_wddm_spill_guard(figures: Option<Figures>) {
    let Some(figures) = figures else { return };
    let dedicated = spill_dedicated();
    if !spill_guard_eligible(dedicated) {
        return;
    }
    let action = WDDM_SPILL_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .observe(dedicated, figures);
    if action.warn {
        tracing::warn!(
            used_mb = figures.used >> 20,
            budget_mb = figures.system >> 20,
            dedicated_mb = dedicated >> 20,
            sustained_looks = action.sustained,
            "WDDM VRAM budget exceeded; consider lowering RT/GI/streaming settings"
        );
    }
    if action.trim {
        SPILL_TRIM_ASKED.store(true, std::sync::atomic::Ordering::Release);
    }
}

fn trim_spill_caches() {
    // Only the layer's spare caches, with two of the card's blocks kept for late reads.
    crate::texheap::keep_empty(spare_least());
    crate::rt::trim_spare_slabs();
    crate::mips::trim_kept_if_tight();
    crate::heaps::trim_idle();
    crate::card_pool::trim(SPILL_CARD_POOL_KEEP_EMPTY);
}

struct SpillTrimRunning;

impl Drop for SpillTrimRunning {
    fn drop(&mut self) {
        SPILL_TRIM_RUNNING.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpillTrim {
    Started,
    StillRunning,
    NoThread,
}

pub(crate) fn trim_spill_now() -> SpillTrim {
    if SPILL_TRIM_RUNNING.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return SpillTrim::StillRunning;
    }
    let running = SpillTrimRunning;
    let spawned = std::thread::Builder::new().name("larp-spill-trim".into()).spawn(move || {
        let _running = running;
        let started = Instant::now();
        trim_spill_caches();
        tracing::info!("card memory: the stalled submission's trim took {} ms", started.elapsed().as_millis());
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "card memory: no thread for the stalled submission's trim");
        return SpillTrim::NoThread;
    }
    SpillTrim::Started
}

#[cfg(test)]
pub(crate) fn spill_trim_running() -> bool {
    SPILL_TRIM_RUNNING.load(std::sync::atomic::Ordering::Acquire)
}

fn near_or_over_budget(system: u64, used: u64) -> bool {
    system > 0 && used > Figures { budget: system, system, used, non_local: [0, 0] }.target()
}

pub(crate) fn past_target_now() -> Option<bool> {
    #[cfg(test)]
    if let Some([_, system, used]) = test_card() {
        return Some(near_or_over_budget(system, used));
    }
    crate::host::made_host()?.video_memory_groups().map(|[own, _]| near_or_over_budget(own[0], own[1]))
}

fn taken(asked: &AtomicBool) -> bool {
    asked.load(Relaxed) && asked.swap(false, std::sync::atomic::Ordering::SeqCst)
}

pub(crate) fn run_deferred_trims() {
    let Some(_owner) = Draining::take() else { return };
    drain_deferred_trims();
}

struct Draining;

impl Draining {
    fn take() -> Option<Self> {
        (!DRAINING.swap(true, std::sync::atomic::Ordering::Acquire)).then(|| Self)
    }
}

impl Drop for Draining {
    fn drop(&mut self) {
        DRAINING.store(false, std::sync::atomic::Ordering::Release);
    }
}

fn drain_deferred_trims() {
    if taken(&EMPTY_TRIM_ASKED) {
        let _unfinished = AskAgainOnUnwind;
        let (figures, looked) = {
            let l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (l.figures, l.looked)
        };
        if RELEASED_LOOK.load(std::sync::atomic::Ordering::Acquire) != looked {
            crate::texheap::keep_empty(spare_bytes(figures, crate::texheap::empty_bytes()));
            RELEASED_LOOK.store(looked, std::sync::atomic::Ordering::Release);
        }
    }
    if taken(&SPILL_TRIM_ASKED) {
        trim_spill_caches();
    }
}

struct AskAgainOnUnwind;

impl Drop for AskAgainOnUnwind {
    fn drop(&mut self) {
        if std::thread::panicking() {
            EMPTY_TRIM_ASKED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

pub(crate) fn look_then_drain() {
    figures();
    run_deferred_trims();
}

fn ask_deferred_trims(refreshed: Option<RefreshedLook>) {
    if let Some(refreshed) = refreshed {
        EMPTY_TRIM_ASKED.store(true, std::sync::atomic::Ordering::SeqCst);
        check_wddm_spill_guard(refreshed.figures);
        if refreshed.budget_moved {
            trim::budget_moved();
        }
    }
}

/// The most bytes of empty heaps the streamed textures' pools keep
/// together, however much room the card has.
pub(crate) const SPARE_MOST: u64 = 1 << 30;
pub(crate) const fn spare_least_for(block: u64) -> u64 {
    2 * block
}

pub(crate) fn spare_least() -> u64 {
    spare_least_for(crate::texheap::block())
}

pub(crate) fn spare_bytes(figures: Option<Figures>, kept: u64) -> u64 {
    spare_bytes_with(figures, kept, spare_least(), non_local_counts())
}

fn spare_bytes_with(figures: Option<Figures>, kept: u64, least: u64, non_local_counts: bool) -> u64 {
    if let Some(f) = figures
        && non_local_counts
        && f.non_local_tight()
        && f.used.saturating_mul(4) >= f.budget.saturating_mul(3)
    {
        return least;
    }
    let room = figures.map_or(0, |f| {
        f.target().saturating_sub(f.used.saturating_sub(kept))
    });
    (room / 2).clamp(least, SPARE_MOST)
}

const NON_LOCAL_MARGIN_DIVISOR: u64 = 20;

impl Figures {
    pub(crate) fn non_local_tight(&self) -> bool {
        let [budget, used] = self.non_local;
        budget != 0
            && u128::from(used) * u128::from(NON_LOCAL_MARGIN_DIVISOR)
                >= u128::from(budget) * u128::from(NON_LOCAL_MARGIN_DIVISOR - 1)
    }
}

fn non_local_counts() -> bool {
    !crate::host::is_uma_if_ready() && !crate::heaps::large_card(spill_dedicated())
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    let (l, refreshed) = look();
    let figures = l.figures;
    drop(l);
    ask_deferred_trims(refreshed);
    figures
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The levels below the title's choice for a texture the title put in
/// `band` (0 the coarsest, 3 the finest and nearest): the player's texture
/// detail, or the streaming pressure's where that asks for more
/// ([`Pressure`]). Read at every band the title chooses; at pressure level 0
/// it is one load more than [`texture_drop`], with the same answer.
pub fn band_drop(band: u32) -> u32 {
    match PRESSURE_LEVEL.load(Relaxed) {
        0 => texture_drop(),
        level => band_drop_with(texture_drop(), level, band),
    }
}

fn band_drop_with(user: u32, level: u32, band: u32) -> u32 {
    user.max(adaptive_drop(level, band))
}

/// The levels the streaming pressure `level` takes off a texture in `band`:
/// the farthest bands first, the nearest last, so what is in front of the
/// camera keeps its detail longest.
///
/// | level | bands 0-1 (far) | band 2 | band 3 (near) |
/// |-------|-----------------|--------|---------------|
/// | 0     | 0               | 0      | 0             |
/// | 1     | 1               | 0      | 0             |
/// | 2     | 1               | 1      | 0             |
/// | 3     | 2               | 1      | 1             |
/// | 4     | 2               | 2      | 2             |
fn adaptive_drop(level: u32, band: u32) -> u32 {
    let far = band <= 1;
    match level {
        0 => 0,
        1 => u32::from(far),
        2 => u32::from(band <= 2),
        3 => 1 + u32::from(far),
        _ => MOST_TEXTURE_DROP,
    }
}

/// The streaming pressure: how far the streamed textures are thinned below
/// the title's choice, by distance ([`adaptive_drop`]), so the title's
/// streamed pool and the card hold what is near and needed now.
///
/// The title's streaming is sized for a console's memory. On a small card
/// its pool fills and the title retries the loads refused at the pool's
/// budget without end, or the card's use passes the system's budget and the
/// system moves the excess to the PC's memory. Thinning far textures gives
/// that room back to what is near, which the title then streams by its own
/// jobs.
///
/// Stepped once a frame ([`pressure_tick`]): up one level after
/// [`RAISE_FRAMES`] frames in a row with refusals or the use past the target,
/// up to [`CARD_OVER_MOST`], so the nearest band stays whole on a card with
/// room whose pool refuses; past [`CARD_OVER_MOST`] up to [`MOST_PRESSURE`]
/// only while the use is past the budget; down one after a calm of [`LOWER_FRAMES`] frames, the
/// calm asked for doubling each time a lowering is undone within
/// [`BOUNCE_FRAMES`], up to [`MOST_BOUNCES`] doublings. A card with room
/// stays at level 0, where nothing changes.
///
/// Ported from larpcity (#6865), with livingprism's step past the budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pressure {
    pub(crate) level: u32,
    hot: u32,
    calm: u32,
    bounces: u32,
    since_lower: u32,
}

/// One frame's figures for [`Pressure::step`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    /// Hand-outs refused by the streamed pool since the last step.
    pub(crate) refused: u64,
    /// The card's use is past the layer's target.
    pub(crate) card_over_target: bool,
    /// The card's use is past the budget, where the system starts paging.
    pub(crate) card_over_budget: bool,
    /// The card is within the target reserve and has a small DXGI budget.
    pub(crate) card_near_target: bool,
}

const MOST_PRESSURE: u32 = 4;
/// The most refusals or the use past the target raise the pressure to: the
/// far and middle bands thinned, the nearest whole. Only the use past the
/// budget, where the system pages, thins the nearest band.
const CARD_OVER_MOST: u32 = 2;
const RAISE_FRAMES: u32 = 8;
const LOWER_FRAMES: u32 = 150;
const BOUNCE_FRAMES: u32 = 300;
const PRESSURE_HYSTERESIS_BUDGET: u64 = 12 << 30;
const MOST_BOUNCES: u32 = 3;

impl Default for Pressure {
    fn default() -> Self {
        Self::NEW
    }
}

impl Pressure {
    const NEW: Pressure = Pressure { level: 0, hot: 0, calm: 0, bounces: 0, since_lower: u32::MAX };

    /// Steps by one frame's figures; the new level if it changed.
    pub(crate) fn step(&mut self, s: Sample) -> Option<u32> {
        self.since_lower = self.since_lower.saturating_add(1);
        let cap = if s.card_over_budget { MOST_PRESSURE } else { CARD_OVER_MOST };
        let pressed = s.refused > 0 || s.card_over_target || s.card_over_budget;
        if pressed && self.level < cap {
            self.calm = 0;
            self.hot += 1;
            if self.hot >= RAISE_FRAMES {
                self.hot = 0;
                if self.since_lower <= BOUNCE_FRAMES {
                    self.bounces = (self.bounces + 1).min(MOST_BOUNCES);
                }
                self.level += 1;
                return Some(self.level);
            }
            return None;
        }
        self.hot = 0;
        if pressed && self.level <= cap {
            self.calm = 0;
            return None;
        }
        if s.card_near_target && self.level > 0 && self.level <= CARD_OVER_MOST {
            self.calm = 0;
            return None;
        }
        self.calm += 1;
        if self.level > 0 && self.calm >= LOWER_FRAMES << self.bounces {
            self.calm = 0;
            self.level -= 1;
            self.since_lower = 0;
            if self.level == 0 {
                self.bounces = self.bounces.saturating_sub(1);
            }
            return Some(self.level);
        }
        None
    }
}

/// [`Pressure::level`], read at every band ([`band_drop`]).
static PRESSURE_LEVEL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The frame the pressure was last stepped in.
static PRESSURE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// The pressure and the refusal count at its last step.
static PRESSURE: Mutex<(Pressure, u64)> = Mutex::new((Pressure::NEW, 0));

fn parse_pressure(value: Option<&std::ffi::OsStr>) -> bool {
    !matches!(
        larp_core::switch::word_in("LARP_VRAM_PRESSURE", value, &["0", "off", "false", "no", "1", "on", "true", "yes"]),
        Some("0" | "off" | "false" | "no")
    )
}

/// `LARP_VRAM_PRESSURE=0` (or `off`/`false`/`no`): the pressure is never
/// stepped and every band keeps the player's texture detail alone.
fn pressure_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let on = parse_pressure(std::env::var_os("LARP_VRAM_PRESSURE").as_deref());
        tracing::info!(on, "card memory: streaming pressure (LARP_VRAM_PRESSURE)");
        on
    });
    *ON
}

/// Steps the pressure once for the title's frame `frame`, as the frame
/// begins (`crate::frame`), by the streamed pool's refusals
/// (`crate::pager::pressure_sample`) and the last look's state
/// ([`look_state`]), with no call into the system. A second call for the
/// same frame does nothing.
fn look_state_for_pressure(state: LookState, alias_draining: bool) -> LookState {
    if alias_draining && matches!(state, LookState::PastTarget | LookState::PastBudget) {
        LookState::UnderTarget
    } else {
        state
    }
}

fn look_for_pressure(state: LookState, near_target: bool, alias_draining: bool) -> (LookState, bool) {
    (look_state_for_pressure(state, alias_draining), near_target && !alias_draining)
}

pub(crate) fn pressure_tick(frame: u64) {
    pressure_tick_with(
        pressure_on(),
        frame,
        &PRESSURE_FRAME,
        &PRESSURE,
        &PRESSURE_LEVEL,
        crate::pager::pressure_sample,
        || look_for_pressure(look_state(), LOOK_PRESSURE_NEAR_TARGET.load(Relaxed), crate::poolheap::has_replaced()),
        trim::wake,
    );
}

#[allow(clippy::too_many_arguments)]
fn pressure_tick_with(
    enabled: bool,
    frame: u64,
    last_frame: &AtomicU64,
    pressure: &Mutex<(Pressure, u64)>,
    level_out: &std::sync::atomic::AtomicU32,
    sample_refused: impl FnOnce() -> Option<u64>,
    sample_state: impl FnOnce() -> (LookState, bool),
    on_pressure_rise: impl FnOnce(),
) {
    if !enabled {
        return;
    }
    let last = last_frame.load(Relaxed);
    if last == frame || last_frame.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let Ok(mut g) = pressure.try_lock() else { return };
    let Some(refused_total) = sample_refused() else { return };
    let (p, seen) = &mut *g;
    let refused = refusals_since(seen, refused_total);
    let (state, card_near_target) = sample_state();
    let card_over_budget = state == LookState::PastBudget;
    let card_over_target = card_over_budget || state == LookState::PastTarget;
    let prev_level = p.level;
    if let Some(level) = p.step(Sample { refused, card_over_target, card_over_budget, card_near_target }) {
        level_out.store(level, Relaxed);
        if level > prev_level {
            on_pressure_rise();
        }
        tracing::info!(
            level,
            refused,
            card_over_target,
            card_over_budget,
            "card memory: far streamed textures thinned to pressure level {level} of {MOST_PRESSURE}; the nearest keep \
             their detail longest"
        );
    }
}

fn refusals_since(seen: &mut u64, total: u64) -> u64 {
    let refused = total.saturating_sub(*seen);
    *seen = (*seen).max(total);
    refused
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
fn may_grow_with(
    figures: Option<Figures>,
    heaps_at_look: u64,
    slabs_at_look: u64,
    placed: u64,
    heaps_now: Option<u64>,
    slabs_reserved: u64,
    bytes: u64,
) -> bool {
    let Some(f) = figures else {
        return true;
    };
    let grown = heaps_now.map_or(0, |heaps| heaps.saturating_sub(heaps_at_look));
    let slabs = slabs_reserved.saturating_sub(slabs_at_look);
    bytes <= growth_room(f, placed, grown, slabs)
}

pub(crate) fn may_grow(bytes: u64) -> bool {
    let (l, refreshed) = look();
    let res = may_grow_with(
        l.figures,
        l.heaps,
        l.slabs,
        l.placed,
        crate::texheap::bytes().map(|[heaps, _]| heaps),
        crate::ownedslab::reserved(),
        bytes,
    );
    drop(l);
    ask_deferred_trims(refreshed);
    res
}

fn slabs_since(l: &Look) -> u64 {
    crate::ownedslab::reserved().saturating_sub(l.slabs)
}

fn growth_room(f: Figures, placed: u64, grown: u64, slabs: u64) -> u64 {
    f.target().saturating_sub(f.used).saturating_sub(placed).saturating_sub(grown).saturating_sub(slabs)
}

/// Headroom inside the 80% placement cap for frame-generation input copies
/// and runtime working memory (PR #150). Phase 1 extends the default to
/// budgets under 16 GiB; LARP_UPSCALER_ROOM_MB can set it at any budget.
const UPSCALER_ROOM: u64 = 512 << 20;

fn upscaler_room(budget: u64, asked: Option<u64>) -> u64 {
    asked.unwrap_or(if budget < SHARE_BY_NEED_UNDER { UPSCALER_ROOM } else { 0 })
}

fn placement_cap(budget: u64, upscaler: bool, asked_room: Option<u64>, non_local_tight: bool) -> u64 {
    let cap = if non_local_tight { budget / 4 * 3 } else { budget / 10 * 8 };
    if upscaler { cap.saturating_sub(upscaler_room(budget, asked_room)) } else { cap }
}

fn parse_upscaler_room_mb(value: Option<&std::ffi::OsStr>) -> Option<u64> {
    value?.to_str()?.trim().parse::<u64>().ok().map(|mb| mb.checked_mul(1 << 20).unwrap_or(u64::MAX))
}

fn upscaler_room_asked() -> Option<u64> {
    static ASKED: std::sync::LazyLock<Option<u64>> = std::sync::LazyLock::new(|| {
        let value = std::env::var_os("LARP_UPSCALER_ROOM_MB");
        let asked = parse_upscaler_room_mb(value.as_deref());
        match (&value, asked) {
            (Some(_), Some(bytes)) => tracing::info!(
                room_mb = bytes >> 20,
                "card memory: frame generation headroom under the placement cap (LARP_UPSCALER_ROOM_MB)"
            ),
            (Some(v), None) => tracing::warn!(
                value = ?v,
                "card memory: LARP_UPSCALER_ROOM_MB is not a whole number of MB; the default headroom holds"
            ),
            (None, _) => {}
        }
        asked
    });
    *ASKED
}

fn fg_active() -> bool {
    crate::dlssfg::generated_each() > 0 || crate::slfg::shown_per_frame() > 1 || crate::xefg::presents()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget ([`placement_cap`]). Copies are made as
/// the world loads, before its textures and targets are on the card: the
/// fifth is theirs. With no figures, it may. What was allowed since the
/// frame's look is counted with the use: a load makes many copies between
/// two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let (mut l, refreshed) = look();
    let res = match l.figures {
        None => true,
        Some(f) => {
            let tight = non_local_counts() && f.non_local_tight();
            let headroom = placement_cap(f.budget, fg_active(), upscaler_room_asked(), tight).saturating_sub(f.used);
            if bytes > headroom.saturating_sub(l.placed).saturating_sub(slabs_since(&l)) {
                false
            } else {
                l.placed += bytes;
                true
            }
        }
    };
    drop(l);
    ask_deferred_trims(refreshed);
    res
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LedgerMode {
    Off,
    Warn,
    Enforce,
}

fn parse_ledger_mode(value: Option<&std::ffi::OsStr>) -> LedgerMode {
    match larp_core::switch::word_in("LARP_VRAM_LEDGER", value, &["0", "off", "false", "no", "warn", "enforce", "1", "on"]) {
        Some("0" | "off" | "false" | "no") => LedgerMode::Off,
        Some("warn") => LedgerMode::Warn,
        _ => LedgerMode::Enforce,
    }
}

fn mode_for_card(asked: LedgerMode, large: bool) -> LedgerMode {
    if large && asked == LedgerMode::Enforce { LedgerMode::Warn } else { asked }
}

pub(crate) fn ledger_mode() -> LedgerMode {
    static MODE: std::sync::OnceLock<LedgerMode> = std::sync::OnceLock::new();
    if let Some(&mode) = MODE.get() {
        return mode;
    }
    let asked = parse_ledger_mode(std::env::var_os("LARP_VRAM_LEDGER").as_deref());
    let dedicated = spill_dedicated();
    if dedicated == 0 && asked != LedgerMode::Off {
        return asked;
    }
    *MODE.get_or_init(|| {
        let mode = mode_for_card(asked, crate::heaps::large_card(dedicated));
        tracing::info!(?mode, dedicated_mb = dedicated >> 20, "card memory: growth ledger (LARP_VRAM_LEDGER=0|warn|enforce)");
        mode
    })
}

fn parse_mid_tier(value: Option<&std::ffi::OsStr>) -> bool {
    !matches!(
        larp_core::switch::word_in("LARP_MID_TIER_COMPACT", value, &["0", "off", "false", "no", "1", "on", "true", "yes"]),
        Some("0" | "off" | "false" | "no")
    )
}

pub(crate) fn mid_tier() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| parse_mid_tier(std::env::var_os("LARP_MID_TIER_COMPACT").as_deref()));
    *ON
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    Required,
    Emergency,
}

pub(crate) struct Ledger {
    aq: AtomicU64,
    a: AtomicU64,
    e: AtomicU64,
    c: AtomicU64,
}

fn take_from(word: &AtomicU64, n: u64) {
    let _ = word.fetch_update(std::sync::atomic::Ordering::AcqRel, Relaxed, |v| Some(v.saturating_sub(n)));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Admitted {
    pub(crate) past_target: bool,
    pub(crate) past_budget: bool,
}

impl Ledger {
    pub(crate) const fn new() -> Self {
        Self { aq: AtomicU64::new(0), a: AtomicU64::new(0), e: AtomicU64::new(u64::MAX), c: AtomicU64::new(u64::MAX) }
    }

    fn observe(&self, card: Option<(u64, u64, u64)>) {
        let a = self.a.load(std::sync::atomic::Ordering::Acquire);
        let ceiling = |limit: u64, used: u64| a.saturating_add(limit).saturating_sub(used);
        let (e, c) = card.map_or((u64::MAX, u64::MAX), |(target, budget, used)| (ceiling(target, used), ceiling(budget, used)));
        self.e.store(e, std::sync::atomic::Ordering::Release);
        self.c.store(c, std::sync::atomic::Ordering::Release);
    }

    fn admit(&self, n: u64, need: Need, mode: LedgerMode) -> Option<Admitted> {
        let e = self.e.load(std::sync::atomic::Ordering::Acquire);
        let c = self.c.load(std::sync::atomic::Ordering::Acquire);
        let mut admitted = None;
        let _ = self.aq.fetch_update(std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire, |aq| {
            let next = aq.saturating_add(n);
            let past = Admitted { past_target: next > e, past_budget: next > c };
            let admit = !past.past_target || mode != LedgerMode::Enforce || need == Need::Emergency;
            admitted = admit.then_some(past);
            admit.then_some(next)
        });
        admitted
    }

    fn settle(&self, n: u64, grown: u64) {
        self.a.fetch_add(grown, std::sync::atomic::Ordering::AcqRel);
        if grown >= n {
            self.aq.fetch_add(grown - n, std::sync::atomic::Ordering::AcqRel);
        } else {
            take_from(&self.aq, n - grown);
        }
    }

    fn refund(&self, n: u64) {
        take_from(&self.aq, n);
    }

    fn credit(&self, n: u64) {
        take_from(&self.a, n);
        take_from(&self.aq, n);
    }

    pub(crate) fn figures(&self) -> [u64; 4] {
        let load = |w: &AtomicU64| w.load(std::sync::atomic::Ordering::Acquire);
        [load(&self.a), load(&self.aq), load(&self.e), load(&self.c)]
    }
}

static LEDGER: Ledger = Ledger::new();

pub(crate) struct Reservation {
    n: u64,
    past: bool,
    tracked: bool,
    settled: bool,
}

impl Reservation {
    pub(crate) fn past_target(&self) -> bool {
        self.past
    }

    pub(crate) fn tracked(&self) -> bool {
        self.tracked
    }

    pub(crate) fn commit(mut self, grown: u64) -> u64 {
        self.settled = true;
        if !self.tracked {
            return 0;
        }
        LEDGER.settle(self.n, grown);
        if self.past && grown > 0 {
            add(LEDGER_DEBT, 1);
            add(LEDGER_DEBT_BYTES, grown);
        }
        grown
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.settled && self.tracked {
            LEDGER.refund(self.n);
        }
    }
}

pub(crate) fn reserve(n: u64, need: Need) -> Option<Reservation> {
    let mode = ledger_mode();
    if mode == LedgerMode::Off {
        return Some(Reservation { n, past: !may_grow(n), tracked: false, settled: false });
    }
    let (l, refreshed) = look();
    drop(l);
    ask_deferred_trims(refreshed);
    let Some(admitted) = LEDGER.admit(n, need, mode) else {
        add(LEDGER_DENIED, 1);
        trim::wake();
        return None;
    };
    if admitted.past_target {
        if admitted.past_budget {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                let [a, aq, e, c] = LEDGER.figures();
                tracing::warn!(
                    ?mode, ?need, bytes = n, held_mb = a >> 20, held_and_asked_mb = aq >> 20,
                    target_mb = e >> 20, budget_mb = c >> 20,
                    "card memory: growth admitted past the card's budget (said once)"
                );
            });
        }
    }
    Some(Reservation { n, past: admitted.past_target, tracked: true, settled: false })
}

pub(crate) fn credit(n: u64) {
    if n != 0 && ledger_mode() != LedgerMode::Off {
        LEDGER.credit(n);
    }
}

pub(crate) fn relieve() {
    add(LEDGER_RELIEF, 1);
    EMPTY_TRIM_ASKED.store(true, std::sync::atomic::Ordering::SeqCst);
    if crate::mips::held_here() {
        return;
    }
    crate::mips::trim_kept_now();
    crate::texheap::drain_spare(spare_least());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum LookState {
    Unknown = 0,
    UnderTarget = 1,
    PastTarget = 2,
    PastBudget = 3,
}

impl LookState {
    fn of(figures: Option<Figures>) -> Self {
        match figures {
            None => Self::Unknown,
            Some(f) if f.used > f.budget => Self::PastBudget,
            Some(f) if f.used > f.target() => Self::PastTarget,
            Some(_) => Self::UnderTarget,
        }
    }
}

static LOOK_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(LookState::Unknown as u8);

pub(crate) fn look_state() -> LookState {
    match LOOK_STATE.load(Relaxed) {
        1 => LookState::UnderTarget,
        2 => LookState::PastTarget,
        3 => LookState::PastBudget,
        _ => LookState::Unknown,
    }
}

static LOOK_PRESSURE_NEAR_TARGET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Current streaming pressure level (`0..=MOST_PRESSURE`), lock-free.
pub(crate) fn pressure_level() -> u32 {
    PRESSURE_LEVEL.load(Relaxed)
}

/// Whether the active card budget is tight (`< 10 GiB`), using the cached look
/// without triggering a DXGI query or deferred trim.
pub(crate) fn tight_budget() -> bool {
    figures_readonly(false)
        .filter(|f| f.budget != 0)
        .is_some_and(|f| f.tight_budget())
}

/// Lock-free / try_lock check for tight budget AND currently over budget,
/// safe to call from destructor paths (`ownedslab::Slot::drop`).
pub(crate) fn tight_over_budget() -> bool {
    look_state() == LookState::PastBudget && tight_budget()
}

pub(crate) fn large_card_now() -> bool {
    crate::heaps::large_card(spill_dedicated())
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`), as far as is known
/// now: on a UMA host (its card memory is the system's), on a card whose
/// budget is under [`share_under`], and from the first placement of the pool
/// whose members need it ([`share_pool_of`]). Sharing saves memory and
/// nothing else, so a card with room keeps a host copy of its own for each
/// resource. `LARP_ALIAS_SHARE=1` or `0` (also `true`/`on`/`yes` or
/// `false`/`off`/`no`) says it for the run, whatever the card.
pub fn share_pool() -> bool {
    share_pool_why().is_some()
}

/// As [`share_pool`], with the reason.
pub(crate) fn share_pool_why() -> Option<&'static str> {
    by_card().or_else(|| BY_NEED.get().copied())
}

/// Read the live decision without initializing the device or freezing a budget.
pub(crate) fn sharing_active() -> bool {
    DECIDED.get().is_some_and(Option::is_some) || BY_NEED.get().is_some()
}

// By the first figures there are, and then for the run: the budget moves
// while the title runs, and a pool laid out is not taken apart.
static DECIDED: std::sync::OnceLock<Option<&str>> = std::sync::OnceLock::new();

/// Why the pool shares by the card alone ([`share_decision`]), if it does.
fn by_card() -> Option<&'static str> {
    if let Some(&why) = DECIDED.get() {
        return why;
    }
    let asked = share_asked();
    // The look at the system is taken only when nothing above it decides.
    let budget = if asked.is_none() && !crate::host::is_uma_if_ready() {
        // This can create the host at raw-title arm time, when UMA was not
        // yet known. Check the selected device again before using its budget.
        figures().map(|f| f.budget).or_else(|| {
            let cap = ASKED.load(Relaxed);
            (cap != 0 && cap < share_under(crate::host::on_wine())).then_some(cap)
        })
    } else {
        None
    };
    let uma = asked.is_none() && crate::host::is_uma_if_ready();
    let decision = share_decision(asked, uma, budget, crate::host::on_wine())?;
    *DECIDED.get_or_init(|| {
        match decision.source {
            ShareSource::Override => tracing::info!(
                "alias pool: host memory sharing {} (LARP_ALIAS_SHARE)",
                if decision.share { "on" } else { "off" }
            ),
            ShareSource::Uma => {
                tracing::info!("alias pool: host memory sharing on (UMA host); LARP_ALIAS_SHARE=0 turns it off");
            }
            ShareSource::Budget { budget, threshold } => tracing::info!(
                "alias pool: host memory sharing {} (card budget {} MB, threshold {} MB, wine {}){};                  LARP_ALIAS_SHARE=1 or 0 sets it",
                if decision.share { "on" } else { "off" },
                budget >> 20,
                threshold >> 20,
                crate::host::on_wine(),
                if !decision.share && by_need_budget(!crate::host::on_wine() && asked.is_none(), budget) {
                    if !shares_by_size(budget) {
                        "; sharing can still turn on under local memory pressure".to_owned()
                    } else {
                        format!("; sharing can still turn on above {SHARE_OVER}% of budget or under local memory pressure")
                    }
                } else {
                    String::new()
                }
            ),
        }
        decision.share.then(|| decision.source.why())
    })
}

/// What `LARP_ALIAS_SHARE` says, if anything.
fn share_asked() -> Option<bool> {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| parse_alias_share_override(std::env::var_os("LARP_ALIAS_SHARE").as_deref()));
    *ASKED
}

/// Whether a native Windows card may still share based on the pool's size
/// or its remaining local memory, when there is no explicit override.
pub(crate) fn may_share_by_need() -> bool {
    share_asked().is_none()
        && !crate::host::on_wine()
        && figures().is_some_and(|f| f.budget < SHARE_BY_NEED_UNDER)
}

pub(crate) fn share_pool_of(own: u64, figures: Option<Figures>, non_alias_local: u64) -> Option<&'static str> {
    share_pool_why().or_else(|| {
        let native_auto = !crate::host::on_wine() && share_asked().is_none();
        let budget = figures?.budget;
        let need = shares_by_need(native_auto, budget, own, non_alias_local, shares_by_size(budget))?;
        let why = need.why();
        // Member size is stable across placements. A pressure sample can
        // include transient caches and own backing from the previous layout.
        // It chooses this placement without changing policy for the run.
        Some(if need == ShareNeed::Size { *BY_NEED.get_or_init(|| why) } else { why })
    })
}

// Once the pool shares by member size, every later placement shares.
static BY_NEED: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

fn by_need_budget(native_auto: bool, budget: u64) -> bool {
    native_auto && budget < SHARE_BY_NEED_UNDER
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShareNeed {
    Size,
    Headroom,
    WorldReserve,
}

impl ShareNeed {
    pub(crate) fn why(self) -> &'static str {
        match self {
            Self::Size => "unshared members exceed their share of the local budget",
            Self::Headroom => "unshared members leave too little local budget headroom",
            Self::WorldReserve => "unshared members leave less than 3 GiB for world data",
        }
    }
}

fn shares_by_size(budget: u64) -> bool {
    by_size_with(budget, crate::upscaler::control::rr_active(), rr_alias_share())
}

fn by_size_with(budget: u64, rr_active: bool, rr_alias_share: bool) -> bool {
    !rr_active || (rr_alias_share && budget < RR_SHARE_BY_SIZE_UNDER)
}

fn rr_alias_share() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| parse_rr_alias_share(std::env::var("LARP_RR_ALIAS_SHARE").ok().as_deref()));
    *ON
}

fn parse_rr_alias_share(value: Option<&str>) -> bool {
    value.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

pub(crate) fn shares_by_need(native_auto: bool, budget: u64, own: u64, non_alias_local: u64, by_size: bool) -> Option<ShareNeed> {
    if !by_need_budget(native_auto, budget) {
        return None;
    }
    if by_size && own > budget * SHARE_OVER / 100 {
        return Some(ShareNeed::Size);
    }
    let total = own.saturating_add(non_alias_local);
    if total > budget * 85 / 100 {
        return Some(ShareNeed::Headroom);
    }
    if budget < 9 << 30 && total.saturating_add(3 << 30) > budget {
        return Some(ShareNeed::WorldReserve);
    }
    None
}

/// What decided [`share_pool`], for the log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShareSource {
    Override,
    Uma,
    Budget { budget: u64, threshold: u64 },
}

impl ShareSource {
    fn why(self) -> &'static str {
        match self {
            ShareSource::Override => "LARP_ALIAS_SHARE",
            ShareSource::Uma => "the card's memory is the system's",
            ShareSource::Budget { threshold: SHARE_UNDER_WINE, .. } => "the card's budget is under 16 GB",
            ShareSource::Budget { .. } => "the card's budget is under 10 GB",
        }
    }
}

/// [`share_pool`]'s answer and what decided it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShareDecision {
    share: bool,
    source: ShareSource,
}

fn share_decision(asked: Option<bool>, uma: bool, budget: Option<u64>, wine: bool) -> Option<ShareDecision> {
    if let Some(share) = asked {
        return Some(ShareDecision { share, source: ShareSource::Override });
    }
    if uma {
        return Some(ShareDecision { share: true, source: ShareSource::Uma });
    }
    let budget = budget?;
    let threshold = share_under(wine);
    Some(ShareDecision { share: budget < threshold, source: ShareSource::Budget { budget, threshold } })
}

fn parse_alias_share_override(value: Option<&std::ffi::OsStr>) -> Option<bool> {
    match larp_core::switch::word_in("LARP_ALIAS_SHARE", value, &["1", "true", "on", "yes", "0", "false", "off", "no"]) {
        Some("1" | "true" | "on" | "yes") => Some(true),
        Some("0" | "false" | "off" | "no") => Some(false),
        _ => None,
    }
}

/// The budget under which the alias pool's host copies share memory natively
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The budget under which the alias pool's host copies share memory under
/// Wine ([`share_pool`]). A 16 GB card's budget is under this line and shares.
const SHARE_UNDER_WINE: u64 = 16 << 30;

/// The percentage of the budget past which the members of the alias pool
/// share memory on a constrained native Windows card ([`shares_by_need`]).
const SHARE_OVER: u64 = 20;

/// The budget from which the alias pool no longer shares by what it needs
/// ([`shares_by_need`]): 16 GB cards have budgets under this line; 20/24/32 GB
/// cards are at or above it.
const SHARE_BY_NEED_UNDER: u64 = 16 << 30;

const RR_SHARE_BY_SIZE_UNDER: u64 = 14 << 30;

fn share_under(wine: bool) -> u64 {
    if wine { SHARE_UNDER_WINE } else { SHARE_UNDER }
}

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
pub(crate) const REUSED_HEAP: usize = 9;
pub(crate) const REUSED_ALLOCATION_INFO: usize = 10;
pub(crate) const LEDGER_DENIED: usize = 11;
pub(crate) const LEDGER_DEBT: usize = 12;
pub(crate) const LEDGER_DEBT_BYTES: usize = 13;
pub(crate) const LEDGER_RELIEF: usize = 14;
const COUNTS: usize = 15;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let [held, held_and_asked, ..] = LEDGER.figures();
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let (slab_live, slab_kept) = crate::ownedslab::stats();
    let owned_slabs = if slab_kept != 0 {
        format!("; copy slabs: {} of {} MB live", mb(slab_live), mb(slab_kept))
    } else {
        String::new()
    };
    let heaps = crate::texheap::blocks().zip(crate::texheap::empty_since_line()).map_or(
        String::new(),
        |([blocks, pooled, all, spare], [most, ceiling, oldest])| {
            format!(
                "; the streamed textures' heaps: {blocks} of {} MB, {spare} of them empty and kept (the oldest for {} s; \
                 at most {} MB of empty heaps at a look since the last line, under a ceiling of {} MB now), {} MB in \
                 heaps of one texture",
                mb(crate::texheap::BLOCK),
                oldest / 1000,
                mb(most),
                mb(ceiling),
                mb(all.saturating_sub(pooled))
            )
        },
    );
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}{owned_slabs}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} reused existing heaps without a budget check, {} reused allocation requirements, {} on 4 KiB, {} MB less than at 64 KiB; \
         the growth ledger ({:?}): {} MB held, {} MB held and asked, {} growths refused, {} admitted past the target ({} MB), {} reliefs",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[REUSED_HEAP],
        c[REUSED_ALLOCATION_INFO],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
        ledger_mode(),
        mb(held),
        mb(held_and_asked),
        c[LEDGER_DENIED],
        c[LEDGER_DEBT],
        mb(c[LEDGER_DEBT_BYTES]),
        c[LEDGER_RELIEF],
    ) + &trim::summary_line() + &commit::summary_line()
}

#[cfg(test)]
mod share_tests {
    use std::ffi::OsStr;

    use super::{
        RR_SHARE_BY_SIZE_UNDER, ShareNeed, by_size_with, parse_alias_share_override, parse_rr_alias_share, share_decision,
        shares_by_need,
    };

    fn need_with(rr_active: bool, switch: Option<&str>, budget: u64, own: u64, non_alias_local: u64) -> Option<ShareNeed> {
        let by_size = by_size_with(budget, rr_active, parse_rr_alias_share(switch));
        shares_by_need(true, budget, own, non_alias_local, by_size)
    }

    #[test]
    fn ray_reconstruction_shares_by_size_on_a_12_gb_card_unless_opted_out() {
        let mb = |n: u64| n << 20;
        for (budget, own) in [(mb(11_059), mb(2_774)), (mb(11_325), mb(2_774)), (RR_SHARE_BY_SIZE_UNDER - 1, mb(3_441))] {
            assert_eq!(need_with(true, None, budget, own, 0), Some(ShareNeed::Size));
            assert_eq!(need_with(true, Some("1"), budget, own, 0), Some(ShareNeed::Size));
            assert_eq!(need_with(true, Some("0"), budget, own, 0), None);
            assert_eq!(need_with(true, Some("0"), budget, own, budget * 85 / 100), Some(ShareNeed::Headroom));
        }
        assert_eq!(need_with(true, Some("0"), mb(8192), mb(2048), mb(3200)), Some(ShareNeed::WorldReserve));
    }

    #[test]
    fn ray_reconstruction_shares_on_a_16_gb_card_only_without_headroom() {
        let mb = |n: u64| n << 20;
        for (budget, own) in [
            (RR_SHARE_BY_SIZE_UNDER, mb(3_441)),
            (mb(14_745), mb(3_441)),
            (mb(15_104), mb(3_441)),
            (mb(15_209), 3_441_229_824),
        ] {
            let room = budget * 85 / 100 - own;
            for switch in [None, Some("1"), Some("0")] {
                assert_eq!(need_with(true, switch, budget, own, 0), None);
                assert_eq!(need_with(true, switch, budget, own, room), None);
                assert_eq!(need_with(true, switch, budget, own, room + 1), Some(ShareNeed::Headroom));
            }
        }
        assert_eq!(need_with(true, None, mb(31_419), mb(8_000), 0), None);
    }

    #[test]
    fn without_ray_reconstruction_every_card_under_16_gib_shares_by_size() {
        let mb = |n: u64| n << 20;
        for budget in [mb(11_325), RR_SHARE_BY_SIZE_UNDER, mb(15_104), mb(16_383)] {
            for switch in [None, Some("1"), Some("0")] {
                assert_eq!(need_with(false, switch, budget, mb(3_441), 0), Some(ShareNeed::Size));
                assert_eq!(need_with(false, switch, mb(16_384), mb(3_441), 0), None);
            }
        }
    }

    #[test]
    fn the_ray_reconstruction_sharing_switch_defaults_on() {
        for on in [None, Some(""), Some("1"), Some("on")] {
            assert!(parse_rr_alias_share(on), "{on:?}");
        }
        for off in ["0", " false ", "OFF", "no"] {
            assert!(!parse_rr_alias_share(Some(off)), "{off}");
        }
    }

    #[test]
    fn a_larger_card_shares_its_pool_only_where_the_pool_takes_much_of_it() {
        let mb = |n: u64| n << 20;
        // A 2,774 MiB layout at this budget exceeds 20%.
        assert_eq!(shares_by_need(true, mb(11229), mb(2774), 0, true), Some(ShareNeed::Size));
        assert!(shares_by_need(true, mb(31419), mb(7000), mb(30000), true).is_none());
        assert!(shares_by_need(true, mb(14500), mb(1000), mb(11325), true).is_none());
        assert_eq!(shares_by_need(true, mb(14500), mb(1000), mb(11325) + 1, true), Some(ShareNeed::Headroom));
        assert!(shares_by_need(true, mb(8192), mb(1000), mb(4120), true).is_none());
        assert_eq!(shares_by_need(true, mb(8192), mb(1000), mb(4120) + 1, true), Some(ShareNeed::WorldReserve));
        assert!(shares_by_need(true, mb(9216), mb(1000), mb(5400), true).is_none());
        assert!(shares_by_need(true, mb(11323), mb(5500), 0, true).is_some());
        assert!(shares_by_need(true, mb(11323), mb(3400), 0, true).is_some());
        assert!(shares_by_need(true, mb(12200), mb(3400), 0, true).is_some());
        assert!(shares_by_need(true, mb(11323), mb(1800), 0, true).is_none());
        // The by-need gate ends at a 16 GiB process budget.
        assert!(shares_by_need(true, mb(14400), mb(3800), 0, true).is_some());
        assert!(shares_by_need(true, mb(15200), mb(5855), 0, true).is_some());
        assert!(shares_by_need(true, mb(16383), mb(5855), 0, true).is_some());
        assert!(shares_by_need(true, mb(16384), mb(5855), 0, true).is_none());
        assert!(shares_by_need(true, mb(16384), u64::MAX, 0, true).is_none());
        assert!(shares_by_need(true, mb(23400), mb(5855), 0, true).is_none());
        assert!(shares_by_need(true, mb(31000), mb(5855), 0, true).is_none());
        // An explicit override or Wine bypasses the by-need policy.
        assert!(shares_by_need(false, mb(11323), mb(5500), 0, true).is_none());
        assert!(shares_by_need(false, mb(15500), mb(15000), 0, true).is_none());
    }

    #[test]
    fn native_headroom_and_wine_budget_policy_keep_their_own_lifetimes() {
        use super::{Figures, isolated_gpu_test_env, may_share_by_need, share_pool, share_pool_of, use_test_card};
        isolated_gpu_test_env(
            concat!(module_path!(), "::native_headroom_and_wine_budget_policy_keep_their_own_lifetimes"),
            None,
            &[("LARP_ALIAS_SHARE", None), ("LARP_UMA", Some("0"))],
            || {
                let wine = crate::host::on_wine();
                let budget = 14_500 << 20;
                use_test_card([budget, budget, 0]);
                let figures = Some(Figures { budget, system: budget, used: 0, non_local: [0, 0] });
                assert_eq!(may_share_by_need(), !wine);
                let decision = |own: u64, local: u64| share_pool_of(own << 20, figures, local << 20);
                if wine {
                    assert!(share_pool());
                    assert_eq!(decision(1000, 0), Some("the card's budget is under 16 GB"));
                } else {
                    assert!(!share_pool());
                    assert_eq!(decision(1000, 12_000), Some(ShareNeed::Headroom.why()));
                    assert_eq!(decision(1000, 0), None);
                    assert!(!share_pool());
                    assert_eq!(decision(4200, 0), Some(ShareNeed::Size.why()));
                    assert!(share_pool());
                }
            },
        );
    }

    #[test]
    fn a_sharing_decision_gives_its_reason_in_words() {
        let gib = |n: u64| n << 30;
        let why = |asked, uma, budget, wine| {
            share_decision(asked, uma, budget, wine).filter(|d| d.share).map(|d| d.source.why())
        };
        assert_eq!(why(Some(true), false, None, false), Some("LARP_ALIAS_SHARE"));
        assert_eq!(why(None, true, None, false), Some("the card's memory is the system's"));
        assert_eq!(why(None, false, Some(gib(8)), false), Some("the card's budget is under 10 GB"));
        assert_eq!(why(None, false, Some(gib(12)), true), Some("the card's budget is under 16 GB"));
        assert_eq!(why(None, false, Some(gib(12)), false), None);
        assert_eq!(why(Some(false), true, Some(gib(8)), true), None);
    }

    #[test]
    fn alias_share_override_parses_words_case_insensitively() {
        assert_eq!(parse_alias_share_override(Some(OsStr::new("1"))), Some(true));
        assert_eq!(parse_alias_share_override(Some(OsStr::new(" On "))), Some(true));
        assert_eq!(parse_alias_share_override(Some(OsStr::new("0"))), Some(false));
        assert_eq!(parse_alias_share_override(Some(OsStr::new("FALSE"))), Some(false));
        assert_eq!(parse_alias_share_override(Some(OsStr::new("auto"))), None);
        assert_eq!(parse_alias_share_override(None), None);
    }

    #[test]
    fn wddm_spill_guard_covers_seven_through_seventeen_gib() {
        use super::{SPILL_CARD_POOL_KEEP_EMPTY, spill_guard_eligible};
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        assert_eq!(SPILL_CARD_POOL_KEEP_EMPTY, 2);

        let min = 7 * GIB;
        let max = 17 * GIB;
        for dedicated in [0, 4 * GIB, 6 * GIB, min - 1, max + 1, 18 * GIB, 24 * GIB, 32 * GIB] {
            assert!(!spill_guard_eligible(dedicated), "{dedicated} bytes");
        }
        for dedicated in [
            min, 8017 * MIB, 8 * GIB, 9 * GIB + 512 * MIB, 10 * GIB,
            12 * GIB, 16 * GIB, 16_048 * MIB, max,
        ] {
            assert!(spill_guard_eligible(dedicated), "{dedicated} bytes");
        }
    }

    #[test]
    fn ownedslab_growth_and_in_flight_capacity_are_priced_once_in_may_grow() {
        use super::{Figures, may_grow_with};
        const GIB: u64 = 1 << 30;
        let slab = 8 << 20;
        let mut f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 0, non_local: [0, 0] };
        f.used = f.target() - slab - 3;
        assert!(may_grow_with(Some(f), GIB, GIB, 1, Some(GIB + 2), GIB, slab));
        assert!(!may_grow_with(Some(f), GIB, GIB, 1, Some(GIB + 2), GIB + slab, slab));
        assert!(may_grow_with(Some(f), GIB, GIB, 1, Some(GIB + 2), GIB + slab, 0));
        assert!(!may_grow_with(Some(f), GIB, GIB, 1, Some(GIB + 2), GIB + slab, 1));
        assert!(may_grow_with(Some(f), GIB, GIB, 1, Some(GIB + 2), 0, slab));
        assert!(may_grow_with(None, GIB, GIB, u64::MAX, Some(GIB), u64::MAX, u64::MAX));
    }

    #[test]
    fn pressure_is_the_use_past_the_target_under_the_system_budget() {
        use super::near_or_over_budget;
        const MIB: u64 = 1 << 20;
        let budget = 6860 * MIB;
        assert!(!near_or_over_budget(0, 1));
        assert!(!near_or_over_budget(budget, budget - 512 * MIB));
        assert!(!near_or_over_budget(budget, budget - 429 * MIB));
        assert!(near_or_over_budget(budget, budget - 428 * MIB));
        assert!(near_or_over_budget(budget, budget + 256 * MIB));
    }

    #[test]
    fn wddm_spill_guard_waits_for_sustained_spill_and_honors_cooldown() {
        use super::{
            Figures, SPILL_SUSTAINED_LOOKS, SPILL_TRIM_COOLDOWN_LOOKS, WddmSpillAction, WddmSpillGuard,
        };
        const MIB: u64 = 1 << 20;
        for (card, budget) in [(8017 * MIB, 6860 * MIB), (16_048 * MIB, 15 << 30)] {
            let over = Figures { budget, system: budget, used: budget + 256 * MIB, non_local: [0, 0] };
            let under = Figures { used: budget, ..over };
            let mut guard = WddmSpillGuard::new();
            let mut excluded = WddmSpillGuard::new();

            for _ in 0..(SPILL_SUSTAINED_LOOKS - 1) {
                let action = guard.observe(card, over);
                assert!(!action.warn && !action.trim);
            }
            assert_eq!(guard.observe(card, under), WddmSpillAction::default());

            for sustained in 1..SPILL_SUSTAINED_LOOKS {
                let action = guard.observe(card, over);
                assert_eq!(action, WddmSpillAction { sustained, ..WddmSpillAction::default() });
            }
            assert_eq!(
                guard.observe(card, over),
                WddmSpillAction { warn: true, trim: true, sustained: SPILL_SUSTAINED_LOOKS }
            );
            for _ in 0..SPILL_TRIM_COOLDOWN_LOOKS {
                let action = guard.observe(card, over);
                assert!(!action.warn && !action.trim);
                assert_eq!(excluded.observe(6 << 30, over), WddmSpillAction::default());
                assert_eq!(excluded.observe(32 << 30, over), WddmSpillAction::default());
            }
            let next_trim = guard.observe(card, over);
            assert!(!next_trim.warn && next_trim.trim);
        }
    }
}

#[cfg(test)]
mod room_tests {
    use std::ffi::OsStr;

    use super::{
        Figures, LOOK, ROOM_LOOK, SPARE_MOST, isolated_gpu_test, parse_upscaler_room_mb, placement_cap, room, spare_bytes,
        spare_least_for, upscaler_room,
    };

    const MB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn published_room_preserves_budget_pressure_with_committed_heap_slack() {
        isolated_gpu_test(
            concat!(module_path!(), "::published_room_preserves_budget_pressure_with_committed_heap_slack"),
            None,
            || {
                let mut look = LOOK.lock().unwrap();
                let at = |used: u64| Figures { budget: 8 * GIB, system: 8 * GIB, used, non_local: [0, 0] };
                let heap_bytes = Some([1000 * MB, 700 * MB]);
                assert_eq!(at(0).target(), 7680 * MB);
                look.record_memory(Some(at(7600 * MB)), heap_bytes, &ROOM_LOOK);
                assert_eq!(room().1, Some(80 * MB));
                look.record_memory(Some(at(7800 * MB)), heap_bytes, &ROOM_LOOK);
                assert_eq!(room().1, Some(0));
                look.record_memory(Some(at(8500 * MB)), heap_bytes, &ROOM_LOOK);
                assert_eq!(room().1, Some(0));
            },
        );
    }

    #[test]
    fn spare_least_keeps_two_heaps_of_the_cards_block() {
        let block = crate::texheap::block_for;
        assert_eq!(spare_least_for(block(6 * GIB)), 32 * MB);
        assert_eq!(spare_least_for(block(7 * GIB - 1)), 32 * MB);
        assert_eq!(spare_least_for(block(7 * GIB)), 64 * MB);
        assert_eq!(spare_least_for(block(8 * GIB)), 64 * MB);
        assert_eq!(spare_least_for(block(10 * GIB - 1)), 64 * MB);
        assert_eq!(spare_least_for(block(10 * GIB)), 64 * MB);
        assert_eq!(spare_least_for(block(12 * GIB)), 64 * MB);
        assert_eq!(spare_least_for(block(16 * GIB)), 128 * MB);
        assert_eq!(spare_least_for(block(32 * GIB)), 128 * MB);
        assert_eq!(spare_least_for(crate::texheap::BLOCK), 128 * MB);
        assert_eq!(super::spare_least(), spare_least_for(crate::texheap::block()));
        assert!(super::spare_least() <= SPARE_MOST);
        assert_eq!(spare_bytes(None, 0), super::spare_least());
    }

    #[test]
    fn frame_generation_reserves_512_mib_below_16_gib_budgets_only() {
        let cap = |budget: u64| budget / 10 * 8;
        for budget in [6 * GIB, 8 * GIB, 10 * GIB, 12 * GIB, 14 * GIB + 512 * MB, 16 * GIB - 1] {
            assert_eq!(upscaler_room(budget, None), 512 * MB, "{budget}");
            assert_eq!(placement_cap(budget, true, None, false), cap(budget) - 512 * MB, "fg on at {budget}");
            assert_eq!(placement_cap(budget, false, None, false), cap(budget), "fg off at {budget}");
        }
        for budget in [16 * GIB, 23 * GIB + 400 * MB, 31 * GIB + 400 * MB, 32 * GIB] {
            assert_eq!(upscaler_room(budget, None), 0, "{budget}");
            assert_eq!(placement_cap(budget, true, None, false), cap(budget), "fg on at {budget}");
            assert_eq!(placement_cap(budget, false, None, false), cap(budget), "fg off at {budget}");
        }
    }

    #[test]
    fn the_upscaler_room_override_applies_at_every_budget_and_zero_disables_it() {
        let cap = |budget: u64| budget / 10 * 8;
        for budget in [8 * GIB, 12 * GIB, 14 * GIB + 512 * MB] {
            assert_eq!(placement_cap(budget, true, Some(0), false), cap(budget), "disabled at {budget}");
        }
        let flagship = 31 * GIB + 400 * MB;
        assert_eq!(placement_cap(flagship, true, Some(256 * MB), false), cap(flagship) - 256 * MB);
        assert_eq!(placement_cap(flagship, false, Some(256 * MB), false), cap(flagship));
        assert_eq!(placement_cap(12 * GIB, true, Some(1024 * MB), false), cap(12 * GIB) - 1024 * MB);
        assert_eq!(placement_cap(GIB, true, Some(u64::MAX), false), 0);
    }

    #[test]
    fn upscaler_room_mb_parses_whole_megabytes_only() {
        assert_eq!(parse_upscaler_room_mb(None), None);
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new(""))), None);
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new("512"))), Some(512 * MB));
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new(" 0 "))), Some(0));
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new("768\r\n"))), Some(768 * MB));
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new("-1"))), None);
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new("1.5"))), None);
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new("off"))), None);
        assert_eq!(parse_upscaler_room_mb(Some(OsStr::new("18446744073709551615"))), Some(u64::MAX));
    }

    #[test]
    fn the_upscaler_room_override_is_read_from_its_variable() {
        super::isolated_gpu_test_env(
            concat!(module_path!(), "::the_upscaler_room_override_is_read_from_its_variable"),
            None,
            &[("LARP_UPSCALER_ROOM_MB", Some("256"))],
            || assert_eq!(super::upscaler_room_asked(), Some(256 * MB)),
        );
    }

    #[test]
    fn the_upscaler_room_default_holds_with_the_variable_unset() {
        super::isolated_gpu_test_env(
            concat!(module_path!(), "::the_upscaler_room_default_holds_with_the_variable_unset"),
            None,
            &[("LARP_UPSCALER_ROOM_MB", None)],
            || assert_eq!(super::upscaler_room_asked(), None),
        );
    }

    #[test]
    fn an_unwound_empty_heap_release_is_asked_again() {
        use std::sync::atomic::Ordering::SeqCst;
        super::isolated_gpu_test(
            concat!(module_path!(), "::an_unwound_empty_heap_release_is_asked_again"),
            None,
            || {
                super::EMPTY_TRIM_ASKED.store(true, SeqCst);
                let unwound = std::panic::catch_unwind(|| {
                    assert!(super::taken(&super::EMPTY_TRIM_ASKED));
                    let _unfinished = super::AskAgainOnUnwind;
                    panic!("the release unwound partway");
                });
                assert!(unwound.is_err());
                assert!(super::EMPTY_TRIM_ASKED.load(SeqCst), "the unfinished release is asked again");
                assert!(super::taken(&super::EMPTY_TRIM_ASKED));
                drop(super::AskAgainOnUnwind);
                assert!(!super::EMPTY_TRIM_ASKED.load(SeqCst), "a finished release asks nothing");
            },
        );
    }
}

/// Dedicated VRAM reported to tier policies and the optional percentage cap.
/// DXGI still reports the real adapter's system budget and usage.
pub(crate) fn effective_dedicated_vram(actual: u64) -> u64 {
    #[cfg(test)]
    if let Some(bytes) = std::env::var("LARP_SIM_VRAM_MB").ok().as_deref().and_then(dedicated_mb_to_bytes) {
        return bytes;
    }

    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    OVERRIDE.get_or_init(|| {
        let value = std::env::var_os("LARP_TEST_DEDICATED_MB")?;
        let Some(bytes) = value.to_str().and_then(|mb| dedicated_mb_to_bytes(mb.trim())) else {
            tracing::warn!("card memory: ignoring invalid LARP_TEST_DEDICATED_MB; expected whole MiB");
            return None;
        };
        if bytes == 0 {
            return None;
        }
        tracing::warn!(
            dedicated_mb = bytes >> 20,
            "card memory: LARP_TEST_DEDICATED_MB is emulating the adapter's dedicated VRAM"
        );
        Some(bytes)
    }).unwrap_or(actual)
}

fn dedicated_mb_to_bytes(value: &str) -> Option<u64> {
    value.parse::<u64>().ok()?.checked_mul(1 << 20)
}

/// Run a test that changes GPU policy in a fresh process with its own globals.
#[cfg(test)]
pub(crate) fn isolated_gpu_test(name: &str, simulated_mb: Option<&str>, test: impl FnOnce()) {
    isolated_gpu_test_env(name, simulated_mb, &[], test);
}

#[cfg(test)]
pub(crate) fn isolated_gpu_test_env(
    name: &str,
    simulated_mb: Option<&str>,
    env: &[(&str, Option<&str>)],
    test: impl FnOnce(),
) {
    const CHILD: &str = "LARP_TEST_GPU_POLICY_CHILD";
    // libtest names omit the crate prefix included by module_path!().
    let name = name.split_once("::").expect("fully qualified test name").1;
    if std::env::var(CHILD).as_deref() == Ok(name) {
        test();
        return;
    }
    let mut child = std::process::Command::new(std::env::current_exe().expect("test executable"));
    child.args(["--exact", name, "--include-ignored", "--nocapture"]).env(CHILD, name);
    child.env_remove("LARP_SIM_VRAM_MB").env_remove("LARP_TEST_DEDICATED_MB");
    if let Some(mb) = simulated_mb {
        child.env("LARP_SIM_VRAM_MB", mb);
    }
    for &(key, value) in env {
        match value {
            Some(value) => child.env(key, value),
            None => child.env_remove(key),
        };
    }
    let output = child.output().expect("run isolated GPU policy test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{name}: {}\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[cfg(test)]
mod sim_vram_tests {
    use super::*;

    #[test]
    fn sim_vram_unset_preserves_real_bytes() {
        isolated_gpu_test(concat!(module_path!(), "::sim_vram_unset_preserves_real_bytes"), None, || {
            assert_eq!(effective_dedicated_vram((96 << 30) + 159), (96 << 30) + 159);
        });
    }

    #[test]
    fn dedicated_mb_override_preserves_actual_or_emulates_the_requested_tier() {
        const ACTUAL: u64 = (32 << 30) + 159;
        const EXPECTED: &str = "LARP_TEST_EXPECTED_DEDICATED_BYTES";
        if let Ok(expected) = std::env::var(EXPECTED) {
            let expected = expected.parse::<u64>().unwrap();
            assert_eq!(effective_dedicated_vram(ACTUAL), expected);
            return;
        }

        for (input, expected) in [
            (None, ACTUAL),
            (Some("0"), ACTUAL),
            (Some("invalid"), ACTUAL),
            (Some("-8192"), ACTUAL),
            (Some("17592186044416"), ACTUAL),
            (Some("8192"), 8 << 30),
            (Some(" 8192 "), 8 << 30),
            (Some("12288"), 12 << 30),
            (Some("16384"), 16 << 30),
        ] {
            isolated_gpu_test_env(
                concat!(module_path!(), "::dedicated_mb_override_preserves_actual_or_emulates_the_requested_tier"),
                None,
                &[("LARP_TEST_DEDICATED_MB", input), (EXPECTED, Some(&expected.to_string()))],
                || unreachable!("child checks the expected bytes before starting another process"),
            );
        }
    }

    #[test]
    fn sim_vram_set_uses_exact_mib_in_bytes() {
        isolated_gpu_test(concat!(module_path!(), "::sim_vram_set_uses_exact_mib_in_bytes"), Some("6144"), || {
            assert_eq!(effective_dedicated_vram(96 << 30), 6144 << 20);
        });
    }
}

#[cfg(test)]
mod share_hardware_tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
    use windows::core::{IUnknown, Interface};

    const PART: usize = 1 << 30;
    const BASE: usize = 0x7000_0000_0000;

    fn same_pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
        out.extend((from..to).step_by(64 << 10).map(|at| (at, [1, (at - BASE) % PART])));
        true
    }

    fn title_texture(device: &ID3D12Device, address: usize, side: u32) -> IUnknown {
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(side), Height: side, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut raw = std::ptr::null();
        assert_eq!(crate::resource::create_at_address(
            device.as_raw().cast_const().cast(), address as u64, (&raw const desc).cast(),
            crate::barriers::LAYOUT_UNDEFINED, std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0], &mut raw,
        ), crate::object::S_OK);
        assert!(!raw.is_null());
        // SAFETY: the successful title call handed back an owning interface.
        unsafe { IUnknown::from_raw(raw.cast_mut().cast()) }
    }

    #[test]
    #[ignore = "requires a discrete NVIDIA D3D12 adapter with a DXGI budget above 16 GiB"]
    fn d3d12_alias_pool_shares_by_need_under_12gb_budget() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::d3d12_alias_pool_shares_by_need_under_12gb_budget"), None, || {
                // SAFETY: changes belong to this isolated child, before host setup.
                unsafe { std::env::remove_var("LARP_ALIAS_SHARE") };
                crate::cardmem::ask(Some(12 << 30));
                let host = crate::host::host().expect("real D3D12 host");
                let figures = crate::cardmem::figures().expect("DXGI video-memory info");
                assert!((10 << 30..16 << 30).contains(&figures.budget), "effective budget {}", figures.budget);
                assert_eq!(figures.budget, 12 << 30);
                assert!(host.video_memory().unwrap()[0] > 16 << 30);
                assert!(crate::cardmem::may_share_by_need());

                let many = (figures.budget / 3).div_ceil(512 << 20) as usize;
                let (kind, flags, protect) = crate::regions::POOL;
                let place = || crate::regions::reserved(BASE, (many + 2) * PART, kind, flags, protect, false);
                crate::regions::mapped_pages_from(same_pages);
                place();
                let small = title_texture(&host.device, BASE, 64);
                let copy = crate::resource::host_copy(small.as_raw().cast()).expect("small texture");
                assert!(!copy.pooled() && !crate::cardmem::share_pool());
                let large: Vec<_> = (2..many + 2).map(|i| title_texture(&host.device, BASE + i * PART, 8192)).collect();
                let second = title_texture(&host.device, BASE + PART, 64);
                let second_copy = crate::resource::host_copy(second.as_raw().cast()).expect("second texture");
                assert!(!second_copy.pooled() && !crate::cardmem::share_pool(), "late members preserve first placement");
                drop((small, copy, second, second_copy));

                place();
                let small = title_texture(&host.device, BASE, 64);
                let copy = crate::resource::host_copy(small.as_raw().cast()).expect("shared texture");
                assert!(copy.pooled() && crate::cardmem::share_pool());
                drop((small, copy, large));

                place();
                let small = title_texture(&host.device, BASE, 64);
                let copy = crate::resource::host_copy(small.as_raw().cast()).expect("next shared texture");
                assert!(copy.pooled() && crate::cardmem::share_pool());
            },
        );
    }
}

#[cfg(test)]
mod ledger_tests {
    use std::ffi::OsStr;

    use super::{
        Figures, Ledger, LedgerMode, LookState, Need, mode_for_card, parse_ledger_mode, parse_mid_tier, placement_cap,
        spare_bytes_with,
    };

    const MB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn ledger_with_room(target: u64, budget: u64) -> Ledger {
        let ledger = Ledger::new();
        ledger.observe(Some((target, budget, 0)));
        ledger
    }

    #[test]
    fn enforce_refuses_growth_past_the_target_unless_it_is_an_emergency() {
        let ledger = ledger_with_room(96 * MB, 160 * MB);
        assert_eq!(ledger.admit(64 * MB, Need::Required, LedgerMode::Enforce).map(|a| a.past_target), Some(false));
        assert_eq!(ledger.admit(32 * MB, Need::Required, LedgerMode::Enforce).map(|a| a.past_target), Some(false));
        assert!(ledger.admit(1, Need::Required, LedgerMode::Enforce).is_none());
        assert!(ledger.admit(1, Need::Required, LedgerMode::Enforce).is_none());
        assert_eq!(ledger.figures()[1], 96 * MB, "a refusal holds nothing");
        let debt = ledger.admit(32 * MB, Need::Emergency, LedgerMode::Enforce).expect("an emergency is never refused");
        assert!(debt.past_target && !debt.past_budget);
        let past_budget = ledger.admit(64 * MB, Need::Emergency, LedgerMode::Enforce).expect("never null");
        assert!(past_budget.past_target && past_budget.past_budget);
        assert_eq!(ledger.figures()[1], 192 * MB);
    }

    #[test]
    fn warn_admits_everything_and_flags_what_goes_past_the_target() {
        let ledger = ledger_with_room(16 * MB, 32 * MB);
        assert_eq!(ledger.admit(16 * MB, Need::Required, LedgerMode::Warn).map(|a| a.past_target), Some(false));
        assert_eq!(ledger.admit(16 * MB, Need::Required, LedgerMode::Warn).map(|a| a.past_target), Some(true));
        assert_eq!(ledger.admit(16 * MB, Need::Required, LedgerMode::Warn).map(|a| a.past_budget), Some(true));
    }

    #[test]
    fn a_settled_reservation_becomes_held_and_a_credit_or_refund_gives_it_back() {
        let ledger = ledger_with_room(64 * MB, 128 * MB);
        ledger.admit(32 * MB, Need::Required, LedgerMode::Enforce).unwrap();
        assert_eq!(ledger.figures()[..2], [0, 32 * MB]);
        ledger.settle(32 * MB, 32 * MB);
        assert_eq!(ledger.figures()[..2], [32 * MB, 32 * MB]);
        ledger.admit(32 * MB, Need::Required, LedgerMode::Enforce).unwrap();
        ledger.settle(32 * MB, 0);
        assert_eq!(ledger.figures()[..2], [32 * MB, 32 * MB], "a growth that made nothing refunds its bytes");
        ledger.admit(16 * MB, Need::Required, LedgerMode::Enforce).unwrap();
        ledger.refund(16 * MB);
        assert_eq!(ledger.figures()[..2], [32 * MB, 32 * MB]);
        ledger.credit(32 * MB);
        assert_eq!(ledger.figures()[..2], [0, 0]);
        ledger.credit(1);
        assert_eq!(ledger.figures()[..2], [0, 0], "a credit never wraps");
    }

    #[test]
    fn the_ceilings_follow_what_is_held_at_the_look() {
        let ledger = Ledger::new();
        assert_eq!(ledger.figures()[2..], [u64::MAX, u64::MAX]);
        ledger.admit(64 * MB, Need::Required, LedgerMode::Enforce).unwrap();
        ledger.settle(64 * MB, 64 * MB);
        ledger.observe(Some((96 * MB, 160 * MB, 64 * MB)));
        assert_eq!(ledger.figures()[2..], [96 * MB, 160 * MB]);
        assert!(ledger.admit(32 * MB, Need::Required, LedgerMode::Enforce).is_some());
        assert!(ledger.admit(1, Need::Required, LedgerMode::Enforce).is_none());
        ledger.observe(None);
        assert!(ledger.admit(GIB, Need::Required, LedgerMode::Enforce).is_some());
    }

    #[test]
    fn a_look_past_the_target_keeps_the_overage_owed_after_a_release() {
        let ledger = Ledger::new();
        ledger.admit(64 * MB, Need::Required, LedgerMode::Enforce).unwrap();
        ledger.settle(64 * MB, 64 * MB);
        ledger.observe(Some((32 * MB, 96 * MB, 160 * MB)));
        assert_eq!(ledger.figures()[2..], [0, 0]);
        ledger.credit(32 * MB);
        assert!(ledger.admit(32 * MB, Need::Required, LedgerMode::Enforce).is_none());
        assert_eq!(ledger.figures()[..2], [32 * MB, 32 * MB]);
    }

    #[test]
    fn settling_a_reservation_never_counts_its_bytes_twice() {
        let ledger = ledger_with_room(64 * MB, 128 * MB);
        ledger.admit(32 * MB, Need::Required, LedgerMode::Enforce).unwrap();
        ledger.settle(32 * MB, 32 * MB);
        let most = std::sync::atomic::AtomicU64::new(0);
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..20_000 {
                    if ledger.admit(32 * MB, Need::Required, LedgerMode::Enforce).is_some() {
                        ledger.settle(32 * MB, 32 * MB);
                        ledger.credit(32 * MB);
                    }
                }
                done.store(true, std::sync::atomic::Ordering::Release);
            });
            scope.spawn(|| {
                while !done.load(std::sync::atomic::Ordering::Acquire) {
                    most.fetch_max(ledger.figures()[1], std::sync::atomic::Ordering::Relaxed);
                }
            });
        });
        assert!(most.into_inner() <= 64 * MB);
        assert_eq!(ledger.figures()[..2], [32 * MB, 32 * MB]);
    }

    #[test]
    fn concurrent_reservations_never_admit_more_than_the_room() {
        let ledger = ledger_with_room(64 * MB, 128 * MB);
        let admitted = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..32 {
                        if ledger.admit(MB, Need::Required, LedgerMode::Enforce).is_some() {
                            admitted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(admitted.into_inner(), 64);
        assert_eq!(ledger.figures()[1], 64 * MB);
    }

    #[test]
    fn the_ledger_and_mid_tier_switches_parse_their_words() {
        assert_eq!(parse_ledger_mode(None), LedgerMode::Enforce);
        assert_eq!(parse_ledger_mode(Some(OsStr::new("enforce"))), LedgerMode::Enforce);
        assert_eq!(parse_ledger_mode(Some(OsStr::new(" WARN "))), LedgerMode::Warn);
        for off in ["0", "off", "False", "no"] {
            assert_eq!(parse_ledger_mode(Some(OsStr::new(off))), LedgerMode::Off, "{off}");
        }
        assert_eq!(parse_ledger_mode(Some(OsStr::new("maybe"))), LedgerMode::Enforce);
        assert!(parse_mid_tier(None));
        assert!(parse_mid_tier(Some(OsStr::new("1"))));
        for off in ["0", "OFF", "false", "no"] {
            assert!(!parse_mid_tier(Some(OsStr::new(off))), "{off}");
        }
        assert_eq!(mode_for_card(LedgerMode::Enforce, true), LedgerMode::Warn);
        assert_eq!(mode_for_card(LedgerMode::Enforce, false), LedgerMode::Enforce);
        assert_eq!(mode_for_card(LedgerMode::Off, true), LedgerMode::Off);
    }

    fn figures(budget: u64, used: u64, non_local: [u64; 2]) -> Figures {
        Figures { budget, system: budget, used, non_local }
    }

    #[test]
    fn a_nearly_full_non_local_budget_lowers_the_placement_cap_to_three_quarters() {
        let shared = 16 * GIB;
        let tight = (shared * 19).div_ceil(20);
        assert!(!figures(8 * GIB, 0, [0, 0]).non_local_tight());
        assert!(!figures(8 * GIB, 0, [shared, tight - 1]).non_local_tight());
        assert!(figures(8 * GIB, 0, [shared, tight]).non_local_tight());
        assert!(figures(8 * GIB, 0, [shared, shared + GIB]).non_local_tight());
        for budget in [6 * GIB, 8 * GIB, 12 * GIB] {
            assert_eq!(placement_cap(budget, false, None, true), budget / 4 * 3);
            assert_eq!(placement_cap(budget, false, None, false), budget / 10 * 8);
            assert_eq!(placement_cap(budget, true, Some(0), true), budget / 4 * 3);
        }
    }

    #[test]
    fn a_tight_non_local_budget_holds_the_spare_heaps_at_their_least_once_local_use_is_three_quarters() {
        let least = 64 * MB;
        let budget = 8 * GIB;
        let tight = [16 * GIB, 16 * GIB];
        let roomy = [16 * GIB, 0];
        let used = budget / 4 * 3;
        assert_eq!(spare_bytes_with(Some(figures(budget, used, tight)), 0, least, true), least);
        assert!(spare_bytes_with(Some(figures(budget, used - MB, tight)), 0, least, true) > least);
        assert!(spare_bytes_with(Some(figures(budget, used, roomy)), 0, least, true) > least);
        assert!(spare_bytes_with(Some(figures(budget, used, tight)), 0, least, false) > least);
        assert_eq!(spare_bytes_with(None, 0, least, true), least);
    }

    #[test]
    fn the_look_state_orders_target_and_budget() {
        let budget = 8 * GIB;
        let target = figures(budget, 0, [0, 0]).target();
        assert_eq!(LookState::of(None), LookState::Unknown);
        assert_eq!(LookState::of(Some(figures(budget, target, [0, 0]))), LookState::UnderTarget);
        assert_eq!(LookState::of(Some(figures(budget, target + 1, [0, 0]))), LookState::PastTarget);
        assert_eq!(LookState::of(Some(figures(budget, budget, [0, 0]))), LookState::PastTarget);
        assert_eq!(LookState::of(Some(figures(budget, budget + 1, [0, 0]))), LookState::PastBudget);
    }

    #[test]
    fn a_reservation_refunds_unless_committed() {
        super::isolated_gpu_test_env(
            concat!(module_path!(), "::a_reservation_refunds_unless_committed"),
            None,
            &[("LARP_VRAM_LEDGER", Some("enforce"))],
            || {
                let budget = 8 * GIB;
                let target = figures(budget, 0, [0, 0]).target();
                super::use_test_card([8 * GIB, budget, target - 64 * MB]);
                crate::frame::begin_next();
                assert!(super::figures().is_some());
                assert_eq!(super::ledger_mode(), LedgerMode::Enforce);
                let first = super::reserve(32 * MB, Need::Required).expect("within the target");
                assert!(first.tracked() && !first.past_target());
                drop(first);
                assert_eq!(super::LEDGER.figures()[1], 0);
                let held = super::reserve(64 * MB, Need::Required).expect("within the target");
                assert_eq!(held.commit(64 * MB), 64 * MB);
                super::use_test_card([8 * GIB, budget, target]);
                assert!(super::reserve(MB, Need::Required).is_none());
                assert!(super::reserve(MB, Need::Required).is_none());
                let debt = super::reserve(MB, Need::Emergency).expect("an emergency");
                assert!(debt.past_target());
                drop(debt);
                super::credit(64 * MB);
                assert_eq!(super::LEDGER.figures()[..2], [0, 0]);
            },
        );
    }

    #[test]
    fn a_large_card_ledger_warns_and_never_refuses() {
        super::isolated_gpu_test_env(
            concat!(module_path!(), "::a_large_card_ledger_warns_and_never_refuses"),
            None,
            &[("LARP_VRAM_LEDGER", None)],
            || {
                let budget = 30 * GIB;
                super::use_test_card([32 * GIB, budget, budget]);
                crate::frame::begin_next();
                assert!(super::figures().is_some());
                assert_eq!(super::ledger_mode(), LedgerMode::Warn);
                let past = super::reserve(GIB, Need::Required).expect("a large card is never refused");
                assert!(past.past_target());
            },
        );
    }
}

#[cfg(test)]
mod pressure_tests {
    use std::ffi::OsStr;

    use super::{
        BOUNCE_FRAMES, CARD_OVER_MOST, Figures, LOWER_FRAMES, MOST_BOUNCES, MOST_PRESSURE, Pressure,
        RAISE_FRAMES, Sample, adaptive_drop, band_drop_with, compaction_threshold_for, growth_room,
        parse_pressure, refusals_since, slabs_since,
    };

    const GIB: u64 = 1 << 30;
    const PRESSED: Sample = Sample { refused: 1000, card_over_target: false, card_over_budget: false, card_near_target: false };
    const CALM: Sample = Sample { refused: 0, card_over_target: false, card_over_budget: false, card_near_target: false };
    const NEAR: Sample = Sample { refused: 0, card_over_target: false, card_over_budget: false, card_near_target: true };
    const OVER_TARGET: Sample = Sample { refused: 0, card_over_target: true, card_over_budget: false, card_near_target: true };
    const OVER_BUDGET: Sample = Sample { refused: 0, card_over_target: true, card_over_budget: true, card_near_target: true };

    fn run(p: &mut Pressure, s: Sample, frames: u32) -> Vec<u32> {
        (0..frames).filter_map(|_| p.step(s)).collect()
    }

    fn card(budget: u64, used: u64) -> Figures {
        Figures { budget, system: budget, used, non_local: [0, 0] }
    }

    #[test]
    fn far_bands_are_thinned_first_and_the_nearest_last() {
        for level in 0..=MOST_PRESSURE {
            for band in 0..3 {
                assert!(adaptive_drop(level, band) >= adaptive_drop(level, band + 1), "level {level} band {band}");
            }
            if level < MOST_PRESSURE {
                for band in 0..=3 {
                    assert!(adaptive_drop(level, band) <= adaptive_drop(level + 1, band));
                }
            }
        }
        let table: Vec<Vec<u32>> =
            (0..=MOST_PRESSURE).map(|level| (0..=3).map(|band| adaptive_drop(level, band)).collect()).collect();
        assert_eq!(table, [[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [2, 2, 1, 1], [2, 2, 2, 2]]);
    }

    #[test]
    fn the_band_drop_is_the_players_detail_or_the_pressures_where_larger() {
        for user in 0..=2 {
            for band in 0..=3 {
                assert_eq!(band_drop_with(user, 0, band), user, "level 0 keeps the player's detail");
            }
        }
        assert_eq!((0..=3).map(|b| band_drop_with(0, 1, b)).collect::<Vec<_>>(), [1, 1, 0, 0]);
        assert_eq!((0..=3).map(|b| band_drop_with(1, 1, b)).collect::<Vec<_>>(), [1, 1, 1, 1]);
        assert_eq!((0..=3).map(|b| band_drop_with(1, 3, b)).collect::<Vec<_>>(), [2, 2, 1, 1]);
        assert_eq!((0..=3).map(|b| band_drop_with(2, 2, b)).collect::<Vec<_>>(), [2, 2, 2, 2]);
    }

    #[test]
    fn the_pressure_switch_is_on_unless_turned_off() {
        for on in [None, Some(""), Some("1"), Some("on"), Some("yes"), Some("junk")] {
            assert!(parse_pressure(on.map(OsStr::new)), "{on:?}");
        }
        for off in ["0", "off", "false", "no"] {
            assert!(!parse_pressure(Some(OsStr::new(off))), "{off:?}");
        }
    }

    #[test]
    fn a_card_with_room_is_never_thinned() {
        let mut p = Pressure::default();
        assert!(run(&mut p, CALM, 100_000).is_empty());
        assert_eq!(p.level, 0);
    }

    #[test]
    fn refusals_raise_fast_to_the_card_over_most_and_calm_lowers_slowly() {
        let mut p = Pressure::default();
        assert!(run(&mut p, PRESSED, RAISE_FRAMES - 1).is_empty());
        assert_eq!(run(&mut p, PRESSED, 1), [1]);
        assert_eq!(run(&mut p, PRESSED, 1_000_000), [CARD_OVER_MOST]);
        assert_eq!(p.level, CARD_OVER_MOST);
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [1]);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [0]);
        assert!(run(&mut p, CALM, 100_000).is_empty());
        assert_eq!(p.level, 0);
    }

    #[test]
    fn refusals_on_a_card_with_room_keep_the_nearest_band_whole() {
        let mut p = Pressure::default();
        let levels = run(&mut p, PRESSED, 1_000_000);
        assert!(levels.iter().all(|&l| l <= CARD_OVER_MOST));
        assert_eq!(p.level, 2);
        assert_eq!((0..=3).map(|b| adaptive_drop(p.level, b)).collect::<Vec<_>>(), [1, 1, 1, 0]);
        let hot_over_target = Sample { refused: 5, ..OVER_TARGET };
        assert!(run(&mut p, hot_over_target, 1_000_000).is_empty());
        assert_eq!(p.level, CARD_OVER_MOST);
    }

    #[test]
    fn only_the_use_past_the_budget_thins_the_nearest_band() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * 2), [1, 2]);
        let hot_over_budget = Sample { refused: 5, ..OVER_BUDGET };
        assert_eq!(run(&mut p, hot_over_budget, RAISE_FRAMES * 2), [3, 4]);
        assert!(run(&mut p, hot_over_budget, 10_000).is_empty());
        assert_eq!((0..=3).map(|b| adaptive_drop(p.level, b)).collect::<Vec<_>>(), [2, 2, 2, 2]);
        assert_eq!(run(&mut p, PRESSED, 1_000_000), [3, 2]);
        assert_eq!(p.level, CARD_OVER_MOST);
        assert_eq!(run(&mut p, CALM, 1_000_000), [1, 0]);
    }

    #[test]
    fn a_pressed_frame_restarts_the_count_of_calm_and_hot_frames() {
        let mut p = Pressure::default();
        for _ in 0..100 {
            assert!(run(&mut p, PRESSED, RAISE_FRAMES - 1).is_empty());
            assert!(run(&mut p, CALM, 1).is_empty());
        }
        assert_eq!(p.level, 0);
    }

    #[test]
    fn the_card_past_its_target_thins_far_bands_only_and_holds() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, OVER_TARGET, 100_000), (1..=CARD_OVER_MOST).collect::<Vec<_>>());
        assert_eq!(run(&mut p, OVER_BUDGET, RAISE_FRAMES * 2), [3, 4]);
        let levels = run(&mut p, OVER_TARGET, 1_000_000);
        assert_eq!(levels, [3, CARD_OVER_MOST]);
        assert_eq!(run(&mut p, CALM, 1_000_000).last(), Some(&0));
    }

    #[test]
    fn the_card_past_its_budget_steps_to_the_most_and_recovers() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, OVER_BUDGET, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        assert!(run(&mut p, OVER_BUDGET, 10_000).is_empty());
        assert_eq!(run(&mut p, OVER_TARGET, 1_000_000).last(), Some(&CARD_OVER_MOST));
        assert_eq!(run(&mut p, CALM, 1_000_000).last(), Some(&0));
        assert_eq!(p.level, 0);
    }

    #[test]
    fn a_lowering_undone_soon_after_asks_for_a_longer_calm() {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * 2);
        assert_eq!(p.level, 2);
        for bounce in 1..=MOST_BOUNCES + 2 {
            let calm = LOWER_FRAMES << p.bounces;
            assert!(run(&mut p, CALM, calm - 1).is_empty());
            assert_eq!(run(&mut p, CALM, 1), [1]);
            assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [2]);
            assert_eq!(p.bounces, bounce.min(MOST_BOUNCES));
        }
        assert!(run(&mut p, CALM, (LOWER_FRAMES << MOST_BOUNCES) - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [1]);
        assert_eq!(run(&mut p, CALM, 1_000_000), [0]);
        assert_eq!(p.bounces, MOST_BOUNCES - 1);
    }

    #[test]
    fn a_raise_long_after_a_lowering_is_no_bounce() {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * 2);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
        assert!(run(&mut p, NEAR, BOUNCE_FRAMES).is_empty());
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [2]);
        assert_eq!(p.bounces, 0);
    }

    #[test]
    fn an_8_gib_card_within_the_reserve_holds_the_level() {
        let f = card(8 * GIB, 7 * GIB);
        assert!(f.near_target() && f.used < f.target());
        let near = Sample { card_near_target: f.pressure_near_target(), ..CALM };
        let mut p = Pressure::default();
        assert!(run(&mut p, near, 100_000).is_empty());
        assert_eq!(p.level, 0);
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * 2), [1, 2]);
        assert!(run(&mut p, near, 100_000).is_empty());
        assert_eq!(p.level, CARD_OVER_MOST);
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
        assert!(run(&mut p, near, 1).is_empty());
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
    }

    #[test]
    fn a_budget_of_at_least_12_gib_recovers_within_the_reserve() {
        for budget in [12 * GIB - 1, 12 * GIB, 16 * GIB] {
            let f = card(budget, 0);
            let f = card(budget, f.target() - f.reserve());
            assert!(f.near_target() && f.used < f.target());
            let near = Sample { card_near_target: f.pressure_near_target(), ..CALM };
            let mut p = Pressure::default();
            assert_eq!(run(&mut p, OVER_TARGET, RAISE_FRAMES * 2), [1, 2]);
            assert!(run(&mut p, near, LOWER_FRAMES - 1).is_empty());
            assert_eq!(p.step(near), (budget >= 12 * GIB).then_some(1));
        }
    }

    #[test]
    fn the_use_below_the_reserve_under_the_target_steps_down_one_level_per_calm() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * 2), [1, 2]);
        assert!(run(&mut p, NEAR, 10_000).is_empty());
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [1]);
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [0]);
        assert_eq!(p.bounces, 0);
        assert!(run(&mut p, CALM, 100_000).is_empty());
    }

    #[test]
    fn the_use_near_the_target_holds_no_level_past_the_card_over_most() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, OVER_BUDGET, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        assert_eq!(run(&mut p, NEAR, 1_000_000), [3, CARD_OVER_MOST]);
        assert_eq!(p.level, CARD_OVER_MOST);
    }

    #[test]
    fn a_lowering_undone_at_the_bounce_deadline_is_a_bounce() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [1]);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [0]);
        assert!(run(&mut p, CALM, BOUNCE_FRAMES - RAISE_FRAMES).is_empty());
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [1]);
        assert_eq!(p.bounces, 1);
        assert!(run(&mut p, CALM, (LOWER_FRAMES << 1) - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [0]);
    }

    #[test]
    fn the_near_target_flag_is_the_use_within_the_reserve_of_the_target() {
        for budget in [6 * GIB, 10 * GIB, 16 * GIB] {
            let f = card(budget, 0);
            let edge = f.target() - f.reserve();
            assert!(!card(budget, edge - 1).near_target());
            assert!(card(budget, edge).near_target());
            assert!(card(budget, f.target() + 1).near_target());
        }
    }

    #[test]
    fn the_near_target_flag_is_dropped_while_alias_pools_drain() {
        use super::{LookState, look_for_pressure};

        assert_eq!(look_for_pressure(LookState::UnderTarget, true, false), (LookState::UnderTarget, true));
        assert_eq!(look_for_pressure(LookState::UnderTarget, true, true), (LookState::UnderTarget, false));
        assert_eq!(look_for_pressure(LookState::PastTarget, true, true), (LookState::UnderTarget, false));
        assert_eq!(look_for_pressure(LookState::PastTarget, true, false), (LookState::PastTarget, true));
    }

    #[test]
    fn slab_growth_since_the_look_is_charged_once() {
        let f = card(8 * GIB, 4 * GIB);
        let room = f.target() - f.used;
        assert_eq!(growth_room(f, 0, 0, 0), room);
        assert_eq!(growth_room(f, 1, 2, 3), room - 6);
        assert_eq!(growth_room(f, room, 0, 1), 0);
        let mut l = super::LOOK.lock().unwrap_or_else(|e| e.into_inner());
        let kept = l.slabs;
        l.slabs = u64::MAX;
        assert_eq!(slabs_since(&l), 0);
        l.slabs = 0;
        assert_eq!(slabs_since(&l), crate::ownedslab::reserved());
        l.slabs = kept;
    }

    #[test]
    fn the_compaction_threshold_is_earlier_only_on_a_tight_budget() {
        for budget in [6 * GIB, 8 * GIB, 10 * GIB - 1] {
            let f = card(budget, 0);
            assert!(f.tight_budget());
            assert_eq!(compaction_threshold_for(f, true), (budget * 85 / 100).min(f.target()));
            assert!(compaction_threshold_for(f, true) < f.target(), "{budget}");
        }
        for budget in [10 * GIB, 12 * GIB, 16 * GIB, 32 * GIB] {
            let f = card(budget, 0);
            assert!(!f.tight_budget());
            assert_eq!(compaction_threshold_for(f, false), f.target());
        }
        let small = card(GIB, 0);
        assert!(small.target() < GIB * 85 / 100);
        assert_eq!(compaction_threshold_for(small, true), small.target());
    }

    #[test]
    fn a_stale_refusal_total_never_moves_the_baseline_back_or_counts_twice() {
        let mut seen = 10;
        assert_eq!(refusals_since(&mut seen, 15), 5);
        assert_eq!(seen, 15);
        assert_eq!(refusals_since(&mut seen, 12), 0);
        assert_eq!(seen, 15);
        assert_eq!(refusals_since(&mut seen, 15), 0);
        assert_eq!(refusals_since(&mut seen, 21), 6);
        assert_eq!(seen, 21);
    }

    #[test]
    fn the_idle_trim_starts_at_eighty_five_percent_on_six_and_eight_gb_cards() {
        for budget in [6 * GIB, 8 * GIB] {
            let threshold = budget * 85 / 100;
            let f = card(budget, threshold);
            assert!(f.used + f.reserve() < f.target(), "the reserve rule alone would not trim at {budget}");
            assert!(!f.idle_trim_due());
            assert!(card(budget, threshold + 1).idle_trim_due());
        }
        for budget in [12 * GIB, 16 * GIB] {
            let f = card(budget, 0);
            let edge = f.target() - f.reserve();
            assert!(!card(budget, edge - 1).idle_trim_due());
            assert!(card(budget, edge).idle_trim_due());
        }
    }

    #[test]
    fn larp_vram_pressure_zero_gates_pressure_tick_and_enabled_wakes_trim_on_rise() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
        use super::{LookState, Pressure, RAISE_FRAMES, pressure_tick_with};

        // Disabled (LARP_VRAM_PRESSURE=0): 100 frames of PastBudget + refusals do nothing.
        let last_off = AtomicU64::new(u64::MAX);
        let pressure_off = Mutex::new((Pressure::NEW, 0u64));
        let level_off = AtomicU32::new(0);
        let mut wakes_off = 0u32;
        for frame in 1..=100u64 {
            pressure_tick_with(
                false,
                frame,
                &last_off,
                &pressure_off,
                &level_off,
                || Some(frame * 10),
                || (LookState::PastBudget, true),
                || wakes_off += 1,
            );
        }
        assert_eq!(level_off.load(Relaxed), 0, "LARP_VRAM_PRESSURE=0 must hold level at 0");
        assert_eq!(pressure_off.lock().unwrap().0.level, 0);
        assert_eq!(wakes_off, 0, "LARP_VRAM_PRESSURE=0 must never wake trim");

        // Enabled: RAISE_FRAMES of PastBudget steps to level 1 and wakes trim immediately.
        let last_on = AtomicU64::new(u64::MAX);
        let pressure_on = Mutex::new((Pressure::NEW, 0u64));
        let level_on = AtomicU32::new(0);
        let mut wakes_on = 0u32;
        for frame in 1..=u64::from(RAISE_FRAMES) {
            pressure_tick_with(
                true,
                frame,
                &last_on,
                &pressure_on,
                &level_on,
                || Some(frame),
                || (LookState::PastBudget, true),
                || wakes_on += 1,
            );
        }
        assert_eq!(level_on.load(Relaxed), 1);
        assert_eq!(wakes_on, 1, "pressure step-up must wake proactive VRAM trimmer");
    }

    #[test]
    fn look_state_for_pressure_suppresses_overload_while_alias_drains() {
        use super::{LookState, look_state_for_pressure};

        // While a replaced alias pool is draining, transient PastTarget/PastBudget
        // readings must not escalate VRAM pressure / mip-band drops.
        assert_eq!(look_state_for_pressure(LookState::PastTarget, true), LookState::UnderTarget);
        assert_eq!(look_state_for_pressure(LookState::PastBudget, true), LookState::UnderTarget);
        assert_eq!(look_state_for_pressure(LookState::UnderTarget, true), LookState::UnderTarget);
        assert_eq!(look_state_for_pressure(LookState::Unknown, true), LookState::Unknown);

        // Once alias pools have drained, real pressure passes through unchanged.
        assert_eq!(look_state_for_pressure(LookState::PastTarget, false), LookState::PastTarget);
        assert_eq!(look_state_for_pressure(LookState::PastBudget, false), LookState::PastBudget);
        assert_eq!(look_state_for_pressure(LookState::UnderTarget, false), LookState::UnderTarget);
        assert_eq!(look_state_for_pressure(LookState::Unknown, false), LookState::Unknown);
    }
}
