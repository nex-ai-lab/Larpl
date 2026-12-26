//! Opt-in graphics recording counts and presentation markers for flicker captures.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::list::indirect_drops::Reason;
use crate::object::This;

type Key = (u128, u64);
const MAX_EVENTS: usize = 128;

#[derive(Clone, Copy, Default)]
struct Counts {
    draws: u32,
    indirect: u32,
    compiling: u32,
    failed: u32,
    shader_class: Option<&'static str>,
}

impl Counts {
    fn unbound(&self) -> impl Iterator<Item = (&'static str, u32)> {
        [("pso_unready", self.compiling), ("pso_failed", self.failed)]
            .into_iter()
            .filter(|&(_, lost)| lost > 0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Slot(&'static str, u64);

#[derive(Default)]
struct Frame {
    number: u64,
    qpc: u64,
    counts: HashMap<Key, Counts>,
    slots: HashMap<(Key, Slot), [u32; 2]>,
    events: HashMap<(Option<Key>, Slot), u32>,
    overflow: u32,
    culls: Vec<(u64, u64, crate::flicker_indirect::CullDispatch)>,
}

#[derive(Default)]
struct Recorder {
    current: Frame,
    previous: Frame,
    older: Frame,
}

fn recorder() -> MutexGuard<'static, Recorder> {
    static RECORDER: OnceLock<Mutex<Recorder>> = OnceLock::new();
    RECORDER
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

const RECORDER: u8 = 1;
const MARKER: u8 = 2;
const TELEMETRY: u8 = 4;

fn flag_bits(set: impl Fn(&str) -> bool) -> u8 {
    [
        ("LARP_FLICKER_RECORDER", RECORDER),
        ("LARP_FLICKER_MARKER", MARKER),
        ("LARP_QA_TELEMETRY", TELEMETRY),
    ]
    .into_iter()
    .filter(|(name, _)| set(name))
    .fold(0, |bits, (_, bit)| bits | bit)
}

#[inline]
fn flags() -> u8 {
    static FLAGS: OnceLock<u8> = OnceLock::new();
    *FLAGS.get_or_init(|| flag_bits(|name| std::env::var_os(name).is_some_and(|s| s == "1")))
}

#[inline]
pub(crate) fn enabled() -> bool {
    flags() & RECORDER != 0
}

#[derive(Default)]
struct Notes {
    active: bool,
    slots: Vec<(Slot, bool)>,
    events: Vec<Slot>,
    overflow: u32,
    missing: Option<Reason>,
}

thread_local! {
    static NOTES: RefCell<Notes> = RefCell::default();
}

/// Collect binding observations until the draw is actually emitted.
pub(crate) struct Draw;

impl Draw {
    #[inline]
    pub(crate) fn begin() -> Option<Self> {
        if !enabled() {
            return None;
        }
        NOTES.with_borrow_mut(|notes| {
            if notes.active {
                return None;
            }
            notes.active = true;
            notes.slots.clear();
            notes.events.clear();
            notes.overflow = 0;
            notes.missing = None;
            Some(Self)
        })
    }

    pub(crate) fn finish(&self, pipeline: This, indirect: bool, result: Result<(), Reason>) {
        self.finish_many(pipeline, indirect, result, 1);
    }

    pub(crate) fn finish_many(&self, pipeline: This, indirect: bool, result: Result<(), Reason>, n: u32) {
        let (key, shader) = crate::pipeline::indirect_drop_identity(pipeline);
        let Some(key) = key.map(|key| (key, shader.unwrap_or_default())) else {
            return;
        };
        NOTES.with_borrow(|notes| {
            let mut recorder = recorder();
            let frame = &mut recorder.current;
            let counts = frame.counts.entry(key).or_default();
            counts.shader_class = crate::pipeline::flicker_shader_class(pipeline);
            let result = result.map_err(|reason| notes.missing.unwrap_or(reason));
            match result {
                Ok(()) if indirect => counts.indirect += n,
                Ok(()) => counts.draws += n,
                Err(Reason::BeingMade) => counts.compiling += n,
                Err(_) => counts.failed += n,
            }
            if result.is_ok() {
                for &(slot, null) in &notes.slots {
                    frame.slots.entry((key, slot)).or_default()[usize::from(null)] += n;
                }
                for &slot in &notes.events {
                    add_event(frame, Some(key), slot, n);
                }
                frame.overflow += notes.overflow * n;
            }
        });
    }
}

impl Drop for Draw {
    fn drop(&mut self) {
        NOTES.with_borrow_mut(|notes| notes.active = false);
    }
}

pub(crate) fn missing(reason: impl FnOnce() -> Reason) {
    if enabled() {
        NOTES.with_borrow_mut(|notes| {
            if notes.active {
                notes.missing = Some(reason());
            }
        });
    }
}

pub(crate) fn slot(kind: &'static str, id: u64, null: bool) {
    NOTES.with_borrow_mut(|notes| {
        if notes.active {
            if notes.slots.len() < MAX_EVENTS {
                notes.slots.push((Slot(kind, id), null));
            } else {
                notes.overflow += 1;
            }
        }
    });
}

pub(crate) fn binding_event(kind: &'static str, id: u64) {
    if enabled() {
        NOTES.with_borrow_mut(|notes| {
            if notes.active {
                if notes.events.len() < MAX_EVENTS {
                    notes.events.push(Slot(kind, id));
                } else {
                    notes.overflow += 1;
                }
            }
        });
    }
}

pub(crate) fn late_rewrite(src: usize) {
    add_event(
        &mut recorder().current,
        None,
        Slot("cbv_late_rewrite", src as u64),
        1,
    );
}

fn add_event(frame: &mut Frame, key: Option<Key>, slot: Slot, count: u32) {
    let key = (key, slot);
    if let Some(total) = frame.events.get_mut(&key) {
        *total += count;
    } else if frame.events.len() < MAX_EVENTS {
        frame.events.insert(key, count);
    } else {
        frame.overflow += count;
    }
}

fn dip(a: u32, b: u32, c: u32) -> bool {
    a != 0 && b == 0 && c != 0
}

fn uniform_null(counts: [u32; 2]) -> Option<bool> {
    match counts {
        [0, n] if n > 0 => Some(true),
        [n, 0] if n > 0 => Some(false),
        _ => None,
    }
}

pub(crate) fn submitted_culls(
    submit: u64,
    qpc: u64,
    culls: &[crate::flicker_indirect::CullDispatch],
) {
    recorder()
        .current
        .culls
        .extend(culls.iter().cloned().map(|cull| (submit, qpc, cull)));
}

#[inline]
pub(crate) fn state_enabled() -> bool {
    flags() != 0
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Upscale {
    evals: u32,
    reconstructed: u32,
    fell_back: u32,
    reason: Option<&'static str>,
    hit_bound: u32,
    hit_null: u32,
    title_frame: Option<u64>,
    jitter_query: Option<(i32, i32)>,
    jitter_offset: Option<[f32; 2]>,
}

impl Upscale {
    fn evaluated(
        &mut self,
        title_frame: u64,
        wanted_rr: bool,
        reconstructed: Option<bool>,
        why: Option<&'static str>,
    ) {
        self.evals += 1;
        self.title_frame = Some(title_frame);
        if reconstructed == Some(true) {
            self.reconstructed += 1;
        } else if wanted_rr {
            self.fell_back += 1;
            self.reason = Some(why.unwrap_or(if reconstructed.is_none() {
                "evaluation_failed"
            } else {
                "ray_reconstruction_evaluation_failed"
            }));
        }
    }

    fn hit_guide(&mut self, bound: bool) {
        if bound {
            self.hit_bound += 1;
        } else {
            self.hit_null += 1;
        }
    }

    fn hit_guide_bound(&self) -> Option<bool> {
        (self.hit_bound + self.hit_null > 0).then_some(self.hit_null == 0)
    }

    fn jitter_phase(&self) -> Option<(i32, i32)> {
        self.jitter_query
            .filter(|&(_, count)| count > 0)
            .map(|(index, count)| (index.rem_euclid(count), count))
    }
}

fn upscale_latch() -> MutexGuard<'static, Upscale> {
    static UPSCALE: Mutex<Upscale> = Mutex::new(Upscale {
        evals: 0,
        reconstructed: 0,
        fell_back: 0,
        reason: None,
        hit_bound: 0,
        hit_null: 0,
        title_frame: None,
        jitter_query: None,
        jitter_offset: None,
    });
    UPSCALE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn upscaled(wanted_rr: bool, reconstructed: Option<bool>, why: Option<&'static str>) {
    if state_enabled() {
        upscale_latch().evaluated(crate::frame::current(), wanted_rr, reconstructed, why);
    }
}

pub(crate) fn specular_hit_guide(bound: bool) {
    if state_enabled() {
        upscale_latch().hit_guide(bound);
    }
}

pub(crate) fn jitter_query(index: i32, count: i32) {
    if state_enabled() {
        upscale_latch().jitter_query = Some((index, count));
    }
}

pub(crate) fn jitter_offset(offset: [f32; 2]) {
    if state_enabled() {
        upscale_latch().jitter_offset = Some(offset);
    }
}

struct Or<T>(Option<T>);

impl<T: std::fmt::Display> std::fmt::Display for Or<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("none"),
        }
    }
}

struct Token(&'static str);

impl std::fmt::Display for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for c in self.0.chars() {
            let c = if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Generation {
    generator: &'static str,
    generated: u32,
    streamline: bool,
    xefg: bool,
    native_armed: bool,
    hudless_armed: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Sources {
    streamline_live: bool,
    streamline_on: bool,
    streamline_shown: u32,
    xefg_presents: bool,
    xefg_shown: u32,
    native: Option<&'static str>,
    native_generated: u32,
    native_armed: bool,
    hudless_armed: bool,
}

impl Sources {
    fn now() -> Self {
        let running = crate::dlssfg::running();
        let native_generated = crate::dlssfg::generated_each();
        Self {
            streamline_live: crate::slfg::live(),
            streamline_on: crate::slfg::is_on(),
            streamline_shown: crate::slfg::shown_per_frame(),
            xefg_presents: crate::xefg::presents(),
            xefg_shown: crate::xefg::shown_each(),
            native: running.map(crate::dlssfg::Generator::name),
            native_generated,
            native_armed: crate::dlssfg::native_armed(),
            hudless_armed: crate::hudless::wanted(),
        }
    }
}

impl Generation {
    fn from_sources(s: Sources) -> Self {
        let (generator, generated) = if s.streamline_live && s.streamline_on {
            ("streamline", s.streamline_shown.saturating_sub(1))
        } else if s.xefg_presents && s.xefg_shown > 1 {
            ("xess", s.xefg_shown - 1)
        } else if let Some(native) = s.native {
            (native, s.native_generated)
        } else {
            ("none", 0)
        };
        Self {
            generator,
            generated,
            streamline: s.streamline_live,
            xefg: s.xefg_presents,
            native_armed: s.native_armed,
            hudless_armed: s.hudless_armed,
        }
    }

    fn now() -> Self {
        Self::from_sources(Sources::now())
    }
}

fn upscaler_name(upscaler: u32) -> &'static str {
    match upscaler {
        crate::dlss::OWN => "own",
        crate::dlss::DLSS => "dlss",
        crate::dlss::FSR => "fsr",
        crate::dlss::DITTO => "ditto",
        crate::dlss::XESS => "xess",
        crate::dlss::DLSS_RR => "dlss_rr",
        _ => "unknown",
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BiasToken {
    offset: f32,
    nvidia: bool,
}

impl std::fmt::Display for BiasToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&crate::sampler::format_bias_state(self.offset, self.nvidia))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PresentState {
    present: u64,
    qpc: u64,
    generation: Generation,
    upscaler: &'static str,
    rr_active: bool,
    rr_denoising: bool,
    upscale: Upscale,
    title_frame_at_present: u64,
    hot_swap_seq: u64,
    rr_mask: &'static str,
    rr_hit_filter: &'static str,
    texture_bias: BiasToken,
}

impl PresentState {
    fn anomaly(&self) -> Option<&'static str> {
        if self.upscale.fell_back > 0 {
            Some("rr_fallback")
        } else if self.upscaler == upscaler_name(crate::dlss::DLSS_RR) && self.upscale.hit_guide_bound() == Some(false) {
            Some("null_specular_guide")
        } else {
            None
        }
    }
}

impl std::fmt::Display for PresentState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            present,
            qpc,
            generation: g,
            upscaler,
            rr_active,
            rr_denoising,
            upscale: u,
            title_frame_at_present,
            hot_swap_seq,
            rr_mask,
            rr_hit_filter,
            texture_bias,
        } = *self;
        let (jitter_phase, jitter_period) = u.jitter_phase().unzip();
        let [jitter_x, jitter_y] = u
            .jitter_offset
            .map(|[x, y]| [Some(x), Some(y)])
            .unwrap_or_default();
        write!(
            f,
            "flicker_present_state frame={present} present_id={} qpc={qpc} fg_active={} fg_mode={} \
             fg_generated={} fg_streamline={} fg_xefg={} fg_native_armed={} hudless_armed={} upscaler_mode={upscaler} \
             upscale_evals={} title_frame={} rr_active={rr_active} rr_denoising={rr_denoising} rr_reconstructed={} \
             rr_fallback_this_frame={} rr_fallback_reason={} specular_hit_guide_bound={} specular_hit_null_binds={} \
             jitter_phase={} jitter_period={} jitter_x={} jitter_y={} title_frame_at_present={title_frame_at_present} hot_swap_seq={hot_swap_seq} rr_mask={rr_mask} rr_hit_filter={rr_hit_filter} texture_bias={texture_bias}",
            present & 0xffff,
            g.generated > 0,
            Token(g.generator),
            g.generated,
            g.streamline,
            g.xefg,
            g.native_armed,
            g.hudless_armed,
            u.evals,
            Or(u.title_frame),
            u.reconstructed,
            u.fell_back > 0,
            Or(u.reason.map(Token)),
            Or(u.hit_guide_bound()),
            u.hit_null,
            Or(jitter_phase),
            Or(jitter_period),
            Or(jitter_x),
            Or(jitter_y),
        )
    }
}

fn present_state(number: u64) {
    let upscale = std::mem::take(&mut *upscale_latch());
    let (bias_offset, bias_nvidia) = crate::sampler::effective_bias_state();
    let state = PresentState {
        present: number,
        qpc: larp_core::flight::qpc_now(),
        generation: Generation::now(),
        upscaler: upscaler_name(crate::dlss::upscaler()),
        rr_active: crate::dlss::rr_active(),
        rr_denoising: crate::dlss::rr_denoising(),
        upscale,
        title_frame_at_present: crate::frame::current(),
        hot_swap_seq: crate::hot_swap::current_seq(),
        rr_mask: crate::dlss::rr_mask_mode_name(crate::dlss::rr_mask_mode()),
        rr_hit_filter: crate::rrdecode::hit_filter_name(crate::rrdecode::hit_filter()),
        texture_bias: BiasToken { offset: bias_offset, nvidia: bias_nvidia },
    };
    tracing::info!("{state}");
    if let Some(reason) = state.anomaly() {
        crate::mini_pix::request_anomaly_dump(reason);
    }
}

pub(crate) fn present(number: u64) {
    let flags = flags();
    if flags == 0 {
        return;
    }
    present_state(number);
    if flags & RECORDER == 0 {
        return;
    }
    let mut recorder = recorder();
    let Recorder {
        current,
        previous,
        older,
    } = &mut *recorder;
    current.number = number;
    current.qpc = larp_core::flight::qpc_now();
    let qpc = current.qpc;
    let pending = crate::pipeline::making();
    tracing::info!(
        frame = number,
        qpc,
        pending,
        overflow = current.overflow,
        "flicker_frame"
    );
    for (submit, submit_qpc, cull) in current.culls.drain(..) {
        cull.emit(number, qpc, submit, submit_qpc);
    }
    for (&(pso, shader), count) in &current.counts {
        if let Some(class) = count.shader_class {
            tracing::info!(frame = number, qpc, pso = %format_args!("{pso:032x}"),
                shader = %format_args!("{shader:016x}"), class, draws = count.draws, indirect = count.indirect,
                compiling = count.compiling, failed = count.failed, "flicker_foliage_count");
        }
    }
    for (&(key, Slot(kind, slot)), &count) in &current.events {
        emit(number, qpc, key, kind, slot, count);
    }
    for (&(key, Slot(kind, slot)), &now) in &current.slots {
        if let Some(a) = previous
            .slots
            .get(&(key, Slot(kind, slot)))
            .copied()
            .and_then(uniform_null)
            && let Some(b) = uniform_null(now)
            && a != b
        {
            emit(number, qpc, Some(key), kind, slot, u32::from(b));
        }
    }
    for (&key, &c) in &current.counts {
        let Some(a) = older.counts.get(&key) else {
            continue;
        };
        let b = previous.counts.get(&key).copied().unwrap_or_default();
        let (pso, shader) = key;
        for (kind, a, zero, c) in [
            ("draw_dip", a.draws, b.draws, c.draws),
            ("indirect_dip", a.indirect, b.indirect, c.indirect),
        ] {
            if dip(a, zero, c) {
                tracing::info!(frame = previous.number, qpc = previous.qpc, kind,
                    pso = %format_args!("{pso:032x}"), shader = %format_args!("{shader:016x}"),
                    before = a, after = c, compiling = b.compiling, failed = b.failed,
                    "flicker_event");
            }
        }
    }
    for (&key, count) in &current.counts {
        for (kind, lost) in count.unbound() {
            emit(number, qpc, Some(key), kind, 0, lost);
        }
    }
    std::mem::swap(older, previous);
    std::mem::swap(previous, current);
    current.counts.clear();
    current.slots.clear();
    current.events.clear();
    current.overflow = 0;
}

fn emit(frame: u64, qpc: u64, key: Option<Key>, kind: &'static str, slot: u64, count: u32) {
    let (pso, shader) = key.unwrap_or_default();
    tracing::info!(frame, qpc, kind, pso = %format_args!("{pso:032x}"),
        shader = %format_args!("{shader:016x}"), slot, count, "flicker_event");
}

/// Check the first 16 bytes of a transient CBV from record time against
/// the same bytes actually copied on the submission thread.
pub(crate) fn sample(src: usize, len: usize) -> Option<[u8; 16]> {
    if enabled() && len >= 16 && crate::regions::in_execute_read(src, len) {
        let mut bytes = [0; 16];
        if crate::safecopy::read(src as *const u8, bytes.as_mut_ptr(), bytes.len()) {
            return Some(bytes);
        }
    }
    None
}

#[inline]
pub(crate) fn force_barrier_flush() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    enabled()
        && *FORCE.get_or_init(|| {
            std::env::var_os("LARP_FLICKER_BARRIER_FLUSH").is_some_and(|s| s == "1")
        })
}

#[inline]
pub(crate) fn marker_enabled() -> bool {
    flags() & MARKER != 0
}

const MARKER_SYNC: u8 = 0xa7;
const MARKER_CHECK: u8 = 0x5c;
const MARKER_BITS: u32 = 32;

fn marker_word(present: u64) -> u32 {
    let [lo, hi] = (present as u16).to_le_bytes();
    u32::from_le_bytes([MARKER_SYNC, lo, hi, lo ^ hi ^ MARKER_CHECK])
}

fn marker_band(width: u32, height: u32, first: u32, last: u32) -> [i32; 4] {
    let cell = |i: u32| (width * (200 + 75 * i) / 10_000) as i32;
    [
        cell(first),
        (height * 3 / 100) as i32,
        cell(last),
        (height * 6 / 100) as i32,
    ]
}

fn marker_set_bits(word: u32) -> impl Iterator<Item = u32> {
    (0..MARKER_BITS).filter(move |i| word & (1 << i) != 0)
}

/// Paint a black strip and one white cell per set bit. The first byte is
/// the sync word, the next 16 bits are the present ID, and the last byte is
/// an XOR check. The strip occupies y < 6% and stays outside the detector.
pub(crate) fn marker(
    host: &crate::host::Host,
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    back: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    width: u32,
    height: u32,
    frame: u64,
) {
    use windows::Win32::Foundation::RECT;
    let rtv = host.rtv(0, Some(back), None);
    let rect = |[left, top, right, bottom]: [i32; 4]| RECT {
        left,
        top,
        right,
        bottom,
    };
    let background = rect(marker_band(width, height, 0, MARKER_BITS));
    let mut bands = [RECT::default(); MARKER_BITS as usize];
    let mut count = 0;
    for i in marker_set_bits(marker_word(frame)) {
        bands[count] = rect(marker_band(width, height, i, i + 1));
        count += 1;
    }
    // SAFETY: the caller put the live swap-chain buffer in RENDER_TARGET.
    unsafe {
        list.ClearRenderTargetView(rtv, &[0., 0., 0., 1.], Some(&[background]));
        list.ClearRenderTargetView(rtv, &[1., 1., 1., 1.], Some(&bands[..count]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_must_recover_after_zero() {
        assert!(dip(12, 0, 8));
        assert!(!dip(12, 1, 8));
        assert!(!dip(12, 0, 0));
        assert!(!dip(0, 0, 8));
    }

    #[test]
    fn compiling_and_failed_draws_are_separate_counted_losses() {
        let lost = |compiling, failed| {
            let counts = Counts {
                draws: 9,
                compiling,
                failed,
                ..Counts::default()
            };
            counts.unbound().collect::<Vec<_>>()
        };
        assert_eq!(lost(0, 0), []);
        assert_eq!(lost(2, 0), [("pso_unready", 2)]);
        assert_eq!(lost(0, 3), [("pso_failed", 3)]);
        assert_eq!(lost(2, 3), [("pso_unready", 2), ("pso_failed", 3)]);
    }

    #[test]
    fn mixed_slots_do_not_indicate_a_frame_flip() {
        assert_eq!(uniform_null([0, 3]), Some(true));
        assert_eq!(uniform_null([6, 0]), Some(false));
        assert_eq!(uniform_null([1, 1]), None);
        assert_eq!(uniform_null([0, 0]), None);
    }

    fn painted(width: u32, height: u32, present: u64) -> Vec<u8> {
        let mut luma = vec![128u8; (width * height) as usize];
        let mut fill = |[left, top, right, bottom]: [i32; 4], value: u8| {
            for y in top..bottom {
                let row = y as usize * width as usize;
                luma[row + left as usize..row + right as usize].fill(value);
            }
        };
        fill(marker_band(width, height, 0, MARKER_BITS), 0);
        for i in marker_set_bits(marker_word(present)) {
            fill(marker_band(width, height, i, i + 1), 255);
        }
        luma
    }

    fn visual_gate_present_marker(luma: &[u8], width: u32, height: u32) -> Option<u16> {
        let (y0, y1) = (
            (height as f64 * 0.040).round() as usize,
            (height as f64 * 0.051).round() as usize,
        );
        if y1 <= y0 {
            return None;
        }
        let samples: Vec<f64> = (0..MARKER_BITS)
            .map(|i| {
                let x =
                    ((200.0 + 75.0 * (f64::from(i) + 0.5)) * f64::from(width) / 10_000.0) as usize;
                let mut column: Vec<u8> = (y0..y1).map(|y| luma[y * width as usize + x]).collect();
                column.sort_unstable();
                let n = column.len();
                if n % 2 == 1 {
                    f64::from(column[n / 2])
                } else {
                    (f64::from(column[n / 2 - 1]) + f64::from(column[n / 2])) / 2.0
                }
            })
            .collect();
        let (lo, hi) = samples
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &s| (a.min(s), b.max(s)));
        if hi - lo < 52.0 {
            return None;
        }
        let mut bytes = [0u8; 4];
        for (i, &s) in samples.iter().enumerate() {
            if s > (hi + lo) / 2.0 {
                bytes[i / 8] |= 1 << (i % 8);
            }
        }
        let [sync, lo, hi, check] = bytes;
        (sync == MARKER_SYNC && check == lo ^ hi ^ MARKER_CHECK)
            .then(|| u16::from_le_bytes([lo, hi]))
    }

    #[test]
    fn marker_decodes_with_the_visual_gate_reader_at_common_and_odd_sizes() {
        let sizes = [
            (1280, 720),
            (1366, 768),
            (1920, 1080),
            (1921, 1081),
            (2560, 1440),
            (3440, 1440),
            (3840, 2160),
        ];
        let presents = [0, 1, 0xa7, 0x1234, 0x5c5c, 0xffff, 0x1_0005, u64::MAX];
        for (width, height) in sizes {
            for present in presents {
                let luma = painted(width, height, present);
                assert_eq!(
                    visual_gate_present_marker(&luma, width, height),
                    Some(present as u16),
                    "{width}x{height} present {present:#x}"
                );
            }
        }
    }

    #[test]
    fn every_visual_gate_sample_lands_inside_its_own_cell() {
        for (width, height) in [(1280, 720), (1921, 1081), (3840, 2160)] {
            let rows = (
                (height as f64 * 0.040).round() as i32,
                (height as f64 * 0.051).round() as i32,
            );
            for i in 0..MARKER_BITS {
                let [left, top, right, bottom] = marker_band(width, height, i, i + 1);
                let x =
                    ((200.0 + 75.0 * (f64::from(i) + 0.5)) * f64::from(width) / 10_000.0) as i32;
                assert!(
                    left <= x && x < right,
                    "{width}x{height} bit {i}: {x} outside {left}..{right}"
                );
                assert!(
                    top <= rows.0 && rows.1 <= bottom,
                    "{width}x{height}: rows {rows:?} outside {top}..{bottom}"
                );
            }
        }
    }

    #[test]
    fn marker_word_carries_sync_low_sixteen_bits_and_check() {
        assert_eq!(
            marker_word(0x1_2345).to_le_bytes(),
            [0xa7, 0x45, 0x23, 0x45 ^ 0x23 ^ 0x5c]
        );
        assert_eq!(marker_set_bits(0b1010_0001).collect::<Vec<_>>(), [0, 5, 7]);
    }

    #[test]
    fn upscale_latch_counts_fallbacks_and_names_their_reason() {
        let mut u = Upscale::default();
        u.evaluated(40, true, Some(true), None);
        assert_eq!(
            (u.evals, u.reconstructed, u.fell_back, u.reason),
            (1, 1, 0, None)
        );
        u.evaluated(
            41,
            true,
            Some(false),
            Some("a guide has no defined layout this frame"),
        );
        assert_eq!((u.evals, u.fell_back, u.title_frame), (2, 1, Some(41)));
        assert_eq!(u.reason, Some("a guide has no defined layout this frame"));
        let mut runtime = Upscale::default();
        runtime.evaluated(7, true, Some(false), None);
        assert_eq!(runtime.reason, Some("ray_reconstruction_evaluation_failed"));
        let mut failed = Upscale::default();
        failed.evaluated(7, true, None, None);
        assert_eq!(failed.reason, Some("evaluation_failed"));
        let mut sr = Upscale::default();
        sr.evaluated(7, false, Some(false), None);
        assert_eq!((sr.evals, sr.fell_back, sr.reason), (1, 0, None));
    }

    #[test]
    fn specular_hit_guide_is_bound_only_when_every_bind_had_a_texture() {
        let mut u = Upscale::default();
        assert_eq!(u.hit_guide_bound(), None);
        u.hit_guide(true);
        assert_eq!(u.hit_guide_bound(), Some(true));
        u.hit_guide(false);
        assert_eq!(u.hit_guide_bound(), Some(false));
        assert_eq!((u.hit_bound, u.hit_null), (1, 1));
    }

    #[test]
    fn jitter_phase_wraps_the_queried_index_into_the_period() {
        let phase = |query| {
            Upscale {
                jitter_query: query,
                ..Upscale::default()
            }
            .jitter_phase()
        };
        assert_eq!(phase(None), None);
        assert_eq!(phase(Some((19, 8))), Some((3, 8)));
        assert_eq!(phase(Some((-1, 8))), Some((7, 8)));
        assert_eq!(phase(Some((5, 0))), None);
    }

    fn sample_state() -> PresentState {
        PresentState {
            present: 0x1_0002,
            qpc: 99,
            generation: Generation {
                generator: "dlss",
                generated: 1,
                streamline: false,
                xefg: false,
                native_armed: true,
                hudless_armed: true,
            },
            upscaler: upscaler_name(crate::dlss::DLSS_RR),
            rr_active: true,
            rr_denoising: false,
            upscale: Upscale {
                evals: 1,
                reconstructed: 0,
                fell_back: 1,
                reason: Some("a guide has no defined layout this frame"),
                hit_bound: 0,
                hit_null: 1,
                title_frame: Some(65_538),
                jitter_query: Some((9, 8)),
                jitter_offset: Some([0.25, -0.125]),
            },
            title_frame_at_present: 65_540,
            hot_swap_seq: 0,
            rr_mask: "bias",
            rr_hit_filter: "bilateral3",
            texture_bias: BiasToken { offset: -1.0, nvidia: false },
        }
    }

    #[test]
    fn present_state_names_the_anomaly_that_asks_for_a_mini_pix_burst() {
        let fell_back = sample_state();
        assert_eq!(fell_back.anomaly(), Some("rr_fallback"));
        let mut null_guide = sample_state();
        null_guide.upscale.fell_back = 0;
        assert_eq!(null_guide.anomaly(), Some("null_specular_guide"));
        let mut bound_guide = null_guide;
        bound_guide.upscale.hit_bound = 1;
        bound_guide.upscale.hit_null = 0;
        assert_eq!(bound_guide.anomaly(), None);
        let mut no_guide = null_guide;
        no_guide.upscale.hit_null = 0;
        assert_eq!(no_guide.anomaly(), None);
        let mut not_rr = null_guide;
        not_rr.upscaler = upscaler_name(crate::dlss::DLSS);
        assert_eq!(not_rr.anomaly(), None);
    }

    #[test]
    fn present_state_row_is_one_space_free_token_per_field() {
        let row = sample_state().to_string();
        assert_eq!(
            row,
            "flicker_present_state frame=65538 present_id=2 qpc=99 fg_active=true fg_mode=dlss fg_generated=1 \
             fg_streamline=false fg_xefg=false fg_native_armed=true hudless_armed=true upscaler_mode=dlss_rr upscale_evals=1 \
             title_frame=65538 rr_active=true rr_denoising=false rr_reconstructed=0 rr_fallback_this_frame=true \
             rr_fallback_reason=a_guide_has_no_defined_layout_this_frame specular_hit_guide_bound=false \
             specular_hit_null_binds=1 jitter_phase=1 jitter_period=8 jitter_x=0.25 jitter_y=-0.125 \
             title_frame_at_present=65540 hot_swap_seq=0 rr_mask=bias rr_hit_filter=bilateral3 texture_bias=auto"
        );
        let mut tokens = row.split(' ');
        assert_eq!(tokens.next(), Some("flicker_present_state"));
        assert!(
            tokens.all(|t| t.split('=').count() == 2 && !t.starts_with('=') && !t.ends_with('='))
        );
        assert!(!row.contains("flicker_mesh_record") && !row.contains("flicker_indirect_read"));
    }

    #[test]
    fn every_flag_off_is_a_zero_mask_and_each_flag_sets_its_own_bit() {
        assert_eq!(flag_bits(|_| false), 0);
        for (name, bit) in [
            ("LARP_FLICKER_RECORDER", RECORDER),
            ("LARP_FLICKER_MARKER", MARKER),
            ("LARP_QA_TELEMETRY", TELEMETRY),
        ] {
            assert_eq!(flag_bits(|n| n == name), bit, "{name}");
        }
        assert_eq!(flag_bits(|_| true), RECORDER | MARKER | TELEMETRY);
    }

    fn generation(sources: Sources) -> (bool, String, u32) {
        let row = PresentState {
            generation: Generation::from_sources(sources),
            ..sample_state()
        }
        .to_string();
        let field = |name: &str| {
            row.split(' ')
                .find_map(|t| t.strip_prefix(name)?.strip_prefix('='))
                .unwrap_or_else(|| panic!("{name} missing from {row}"))
                .to_owned()
        };
        (
            field("fg_active") == "true",
            field("fg_mode"),
            field("fg_generated").parse().unwrap(),
        )
    }

    #[test]
    fn streamline_reports_its_live_multiplier_as_active_generation() {
        for (shown, generated) in [(2, 1), (3, 2), (4, 3)] {
            let streamline = Sources {
                streamline_live: true,
                streamline_on: true,
                streamline_shown: shown,
                ..Sources::default()
            };
            assert_eq!(
                generation(streamline),
                (true, "streamline".to_owned(), generated),
                "{shown}x"
            );
        }
        let switched_off = Sources {
            streamline_live: true,
            streamline_shown: 1,
            ..Sources::default()
        };
        assert_eq!(generation(switched_off), (false, "none".to_owned(), 0));
    }

    #[test]
    fn xess_and_native_generators_report_lowercase_modes() {
        let xess = Sources {
            xefg_presents: true,
            xefg_shown: 3,
            ..Sources::default()
        };
        assert_eq!(generation(xess), (true, "xess".to_owned(), 2));
        for (name, mode) in [("DLSS", "dlss"), ("FSR", "fsr"), ("DittoSR", "dittosr"), ("Skodar", "skodar")] {
            let native = Sources {
                native: Some(name),
                native_generated: 1,
                ..Sources::default()
            };
            assert_eq!(generation(native), (true, mode.to_owned(), 1), "{name}");
        }
        let armed_idle = Sources {
            native: Some("DLSS"),
            native_armed: true,
            ..Sources::default()
        };
        assert_eq!(generation(armed_idle), (false, "dlss".to_owned(), 0));
        assert_eq!(generation(Sources::default()), (false, "none".to_owned(), 0));
    }

    #[test]
    fn present_state_without_an_upscale_says_none() {
        let state = PresentState {
            upscale: Upscale::default(),
            ..sample_state()
        };
        let row = state.to_string();
        for field in [
            "upscale_evals=0",
            "title_frame=none",
            "rr_fallback_this_frame=false",
            "rr_fallback_reason=none",
            "specular_hit_guide_bound=none",
            "jitter_phase=none",
            "jitter_period=none",
            "jitter_x=none",
        ] {
            assert!(
                row.split(' ').any(|t| t == field),
                "{field} missing from {row}"
            );
        }
    }
}
