//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        self.host_with_aniso16(crate::pipeline::samplers::aniso16_enabled())
    }

    fn host_with_aniso16(&self, aniso16: bool) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let point_1x = self.mag == 2 && self.min == 2 && self.anisotropy == 1;
        let aniso = !point_1x && (self.mag >= 2 || self.min >= 2);
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: legal_mip_bias(self.bias),
            MaxAnisotropy: if !aniso {
                1
            } else if aniso16 && reduction == 0 {
                16
            } else {
                self.anisotropy.clamp(1, 16)
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

fn legal_mip_bias(bias: f32) -> f32 {
    if bias.is_nan() { 0.0 } else { bias.clamp(-16.0, 15.99) }
}

#[test]
fn final_sampler_bias_is_finite_and_legal() {
    for (raw, expected) in [
        (f32::NAN, 0.0), (f32::INFINITY, 15.99), (f32::NEG_INFINITY, -16.0),
        (16.0, 15.99), (-19.0, -16.0), (-0.585, -0.585),
    ] {
        assert_eq!(legal_mip_bias(raw), expected);
    }
}

/// The title has already applied any upscaler bias to word 12.
fn level_bias(first: f32, second: f32) -> f32 {
    let number = |v: f32| if v.is_finite() { v } else { 0.0 };
    legal_mip_bias(number(first) + number(second))
}

/// Auto by default (`-1.0f32`).
static OFFSET_BITS: AtomicU32 = AtomicU32::new(0xBF80_0000);
static MANUAL_MIP_BIAS_BITS: AtomicU32 = AtomicU32::new(0);
static NVIDIA_CURVE: AtomicBool = AtomicBool::new(false);
static NYQUIST_CURVE: AtomicBool = AtomicBool::new(false);
static SOFT_CURVE: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq)]
enum AutoCurve {
    Nvidia,
    Nyquist,
    Rr,
    Sr,
    Other,
}

impl AutoCurve {
    fn select(nvidia_asked: bool, nyquist_asked: bool, soft_asked: bool, rr_selected: bool) -> Self {
        match (nvidia_asked, nyquist_asked, rr_selected, soft_asked) {
            (true, _, _, _) => Self::Nvidia,
            (false, true, _, _) => Self::Nyquist,
            (false, false, true, _) => Self::Rr,
            (false, false, false, true) => Self::Sr,
            (false, false, false, false) => Self::Nvidia,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::Nyquist | Self::Rr => "nyquist",
            Self::Sr | Self::Other => "nvidia-soft",
        }
    }
}

fn parse_nvidia_curve(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("nvidia"))
}

fn parse_nyquist_curve(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| v.eq_ignore_ascii_case("nyquist") || v.eq_ignore_ascii_case("soft"))
}

fn parse_soft_curve(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("nvidia-soft"))
}

fn parse_fixed_offset(value: Option<&str>) -> Option<f32> {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 2.0))
}

fn startup_curve(value: Option<&str>, rr_selected: bool) -> AutoCurve {
    AutoCurve::select(parse_nvidia_curve(value), parse_nyquist_curve(value), parse_soft_curve(value), rr_selected)
}

fn auto_curve() -> AutoCurve {
    let _ = upscaler_bias_offset();
    let kind = crate::dlss::selected_for_sampler();
    let curve = AutoCurve::select(
        NVIDIA_CURVE.load(Ordering::Relaxed),
        NYQUIST_CURVE.load(Ordering::Relaxed),
        SOFT_CURVE.load(Ordering::Relaxed),
        kind == crate::dlss::DLSS_RR,
    );
    if curve == AutoCurve::Sr && kind != crate::dlss::DLSS { AutoCurve::Other } else { curve }
}

fn upscaler_bias_offset() -> f32 {
    static FROM_ENV: std::sync::Once = std::sync::Once::new();
    FROM_ENV.call_once(|| {
        let v = std::env::var("LARP_TEXTURE_BIAS").ok();
        let v = v.as_deref();
        if parse_nvidia_curve(v) {
            NVIDIA_CURVE.store(true, Ordering::Relaxed);
        }
        if parse_nyquist_curve(v) {
            NYQUIST_CURVE.store(true, Ordering::Relaxed);
        }
        if parse_soft_curve(v) {
            SOFT_CURVE.store(true, Ordering::Relaxed);
        }
        let fixed = parse_fixed_offset(v);
        if let Some(n) = fixed {
            OFFSET_BITS.store(n.to_bits(), Ordering::Relaxed);
        }
        if let Some(offset) = fixed {
            tracing::info!(offset, "samplers: explicit upscaler mip LOD bias offset active (LARP_TEXTURE_BIAS)");
        } else {
            let curve = startup_curve(v, crate::dlss::selected_for_sampler() == crate::dlss::DLSS_RR);
            tracing::info!(curve = curve.name(), "samplers: auto upscaler mip LOD bias curve active");
        }
    });
    f32::from_bits(OFFSET_BITS.load(Ordering::Relaxed))
}

/// Optional explicit secondary mip bias override (`LARP_SECONDARY_MIP_BIAS`):
/// - `"raw"` / `"native"` -> `Some(0.0)` (restores console's full negative secondary mip bias without softening)
/// - finite float in `[-2.0, 2.0]` -> `Some(v)` (negative values deepen negative secondary mip bias for sharper DLSS textures)
/// - unset / empty -> `None` (follows `LARP_TEXTURE_BIAS` / `auto`)
#[doc(hidden)]
pub fn parse_secondary_mip_bias(raw: Option<&str>) -> Option<f32> {
    let v = raw.map(str::trim).filter(|s| !s.is_empty())?;
    if v.eq_ignore_ascii_case("raw") || v.eq_ignore_ascii_case("native") {
        return Some(0.0);
    }
    v.parse::<f32>().ok().filter(|n| n.is_finite()).map(|n| n.clamp(-2.0, 2.0))
}

fn secondary_mip_bias_override() -> Option<f32> {
    static OVERRIDE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let parsed = parse_secondary_mip_bias(std::env::var("LARP_SECONDARY_MIP_BIAS").ok().as_deref());
        if let Some(v) = parsed {
            tracing::info!(offset = v, "samplers: secondary mip LOD bias override active (LARP_SECONDARY_MIP_BIAS)");
        }
        parsed
    })
}

#[doc(hidden)]
pub const DLSS_MIP_BIAS_EPSILON: f32 = 0.05;
const DLAA_SCALE: f32 = 0.99;
const FULL_BIAS_SCALE: f32 = 0.85;
#[doc(hidden)]
pub const AUTO_BIAS_FLOOR: f32 = -1.0;
const SR_QUALITY_SCALE: f32 = 2.0 / 3.0;
const SR_PERFORMANCE_SCALE: f32 = 0.5;
const SR_ULTRA_PERFORMANCE_SCALE: f32 = 1.0 / 3.0;
const SR_QUALITY_SOFTENING: f32 = 0.385;
const SR_PERFORMANCE_SOFTENING: f32 = 0.475;
const SR_ULTRA_PERFORMANCE_SOFTENING: f32 = 0.7675;
const SHARPEST_BIAS: f32 = -3.0;

fn mip_bias(curve: AutoCurve, offset: Option<f32>, render_w: i32, output_w: i32) -> f32 {
    if render_w <= 0 || output_w <= 0 {
        return 0.0;
    }
    let scale = render_w as f32 / output_w as f32;
    let log2 = scale.log2();
    if let Some(offset) = offset {
        return ((log2 - 1.0).clamp(-2.0, 0.0) + offset).clamp(-3.0, 0.0);
    }
    if scale >= DLAA_SCALE {
        return 0.0;
    }
    let ramp = ((DLAA_SCALE - scale) / (DLAA_SCALE - FULL_BIAS_SCALE)).clamp(0.0, 1.0);
    let nyquist = log2.max(AUTO_BIAS_FLOOR);
    let nvidia = log2 - ramp * (1.0 - DLSS_MIP_BIAS_EPSILON);
    match curve {
        AutoCurve::Nyquist | AutoCurve::Rr => nyquist,
        AutoCurve::Nvidia => nvidia.max(SHARPEST_BIAS),
        AutoCurve::Other => (nvidia + sr_softening(scale)).max(SHARPEST_BIAS),
        AutoCurve::Sr if scale >= 0.75 => nyquist,
        AutoCurve::Sr => {
            // Above Quality, ease back to Nyquist by 3/4 scale. At high
            // render scales, extra detail on cutouts beats with the jitter
            // period. Keep the established lower-scale and manual curves.
            let sr = (nvidia + sr_softening(scale)).max(SHARPEST_BIAS);
            let blend = ((scale - SR_QUALITY_SCALE) / (0.75 - SR_QUALITY_SCALE)).clamp(0.0, 1.0);
            sr + (nyquist - sr) * blend
        }
    }
}

fn sr_softening(scale: f32) -> f32 {
    let between = |from: f32, to: f32| ((from - scale) / (from - to)).clamp(0.0, 1.0);
    SR_QUALITY_SOFTENING * between(DLAA_SCALE, SR_QUALITY_SCALE)
        + (SR_PERFORMANCE_SOFTENING - SR_QUALITY_SOFTENING) * between(SR_QUALITY_SCALE, SR_PERFORMANCE_SCALE)
        + (SR_ULTRA_PERFORMANCE_SOFTENING - SR_PERFORMANCE_SOFTENING)
            * between(SR_PERFORMANCE_SCALE, SR_ULTRA_PERFORMANCE_SCALE)
}

fn with_manual_bias(bias: f32, manual: f32, render_w: i32, output_w: i32) -> f32 {
    if manual == 0.0 || render_w <= 0 || output_w <= 0 { bias } else { (bias + manual).max(SHARPEST_BIAS) }
}

// The title's bias calculator has no per-sampler eligibility or authored value.
static NATIVE_AUTO_BIAS: AtomicBool = AtomicBool::new(false);

fn native_auto_bias(offset: Option<f32>, manual: f32, render_w: i32, output_w: i32) -> bool {
    offset.is_none() && manual == 0.0 && render_w > 0 && render_w == output_w
}

/// Apply the title's eligible-key policy before it removes the eligibility bits
/// and passes the secondary value to the console sampler decoder.
pub fn title_secondary_mip_bias(authored: f32, global: f32) -> f32 {
    eligible_secondary_mip_bias(authored, global, NATIVE_AUTO_BIAS.load(Ordering::Relaxed))
}

fn eligible_secondary_mip_bias(authored: f32, global: f32, native_auto: bool) -> f32 {
    if global != 0.0 {
        global
    } else if native_auto && authored.is_finite() && authored < 0.0 {
        // The former host policy first clamped the console's six-bit signed
        // secondary field, then added one mip at native scale.
        (authored.max(-2.0) + 1.0).min(0.0)
    } else {
        authored
    }
}

fn replacing_authored_bias(bias: f32, render_w: i32, output_w: i32) -> f32 {
    if bias == 0.0 && render_w > 0 && output_w > 0 { -f32::MIN_POSITIVE } else { bias }
}

#[doc(hidden)]
pub fn mip_bias_for_env(value: Option<&str>, rr: bool, render_w: i32, output_w: i32) -> f32 {
    mip_bias(startup_curve(value, rr), parse_fixed_offset(value), render_w, output_w)
}

/// The title asks for this bias before building the affected samplers.
pub extern "system" fn upscaler_mip_bias(render_w: i32, output_w: i32) -> f32 {
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    let set = upscaler_bias_offset();
    let offset = secondary_mip_bias_override().or((set >= 0.0).then_some(set));
    let manual = manual_mip_bias();
    let bias = with_manual_bias(mip_bias(auto_curve(), offset, render_w, output_w), manual, render_w, output_w);
    STREAM_RATIO.store((output_w as f32 / render_w.max(1) as f32).to_bits(), Ordering::Relaxed);
    if LAST.swap(bias.to_bits(), Ordering::Relaxed) != bias.to_bits() {
        tracing::info!(render_w, output_w, bias, manual, "samplers: upscaler texture mip LOD bias");
    }
    let native_auto = native_auto_bias(offset, manual, render_w, output_w);
    NATIVE_AUTO_BIAS.store(native_auto, Ordering::Relaxed);
    if native_auto { 0.0 } else { replacing_authored_bias(bias, render_w, output_w) }
}

static STREAM_RATIO: AtomicU32 = AtomicU32::new(0x3F80_0000);

fn parse_stream_output_mips(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn stream_band_scale(output_mips: bool, ratio: f32, bias: f32, bypassed: bool) -> f32 {
    let sampled = (-bias).exp2();
    match (output_mips, bypassed) {
        (true, _) => ratio.min(sampled).max(1.0),
        (false, true) => 1.0,
        (false, false) => sampled,
    }
}

pub fn stream_scale(bias: f32, bypassed: bool) -> f32 {
    static OUTPUT_MIPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    let output_mips =
        *OUTPUT_MIPS.get_or_init(|| parse_stream_output_mips(std::env::var("LARP_STREAM_OUTPUT_MIPS").ok().as_deref()));
    let ratio = f32::from_bits(STREAM_RATIO.load(Ordering::Relaxed));
    let scale = stream_band_scale(output_mips, ratio, bias, bypassed);
    if LAST.swap(scale.to_bits(), Ordering::Relaxed) != scale.to_bits() {
        tracing::info!(scale, ratio, bias, bypassed, output_mips, "texture streaming: band scale (LARP_STREAM_OUTPUT_MIPS)");
    }
    scale
}

static HEAPS: Mutex<Vec<Noted<ID3D12DescriptorHeap>>> = Mutex::new(Vec::new());
static NEXT_REGISTRATION: AtomicU64 = AtomicU64::new(1);
static IMMEDIATE: Mutex<Vec<(u32, D3D12_SAMPLER_DESC)>> = Mutex::new(Vec::new());

struct Noted<H> {
    token: u64,
    start: usize,
    end: usize,
    heap: H,
}

#[must_use]
pub(crate) struct Registration(u64);

impl Drop for Registration {
    fn drop(&mut self) {
        unregister(&HEAPS, self.0, crate::host::retire);
    }
}

fn unregister<H>(heaps: &Mutex<Vec<Noted<H>>>, token: u64, retire: impl FnOnce(H)) {
    if let Some(heap) = forget(heaps, token) {
        retire(heap);
    }
}

/// Records a host sampler heap of `slots` descriptors `step` bytes apart from CPU descriptor handle `start`, first
/// writing every published immediate sampler that fits into it.
pub(crate) fn note_heap(device: &ID3D12Device, heap: &ID3D12DescriptorHeap, start: usize, slots: usize, step: usize) -> Registration {
    let immediate = IMMEDIATE.lock().unwrap_or_else(|e| e.into_inner());
    for (slot, desc) in immediate.iter().filter(|(slot, _)| (*slot as usize) < slots) {
        unsafe { device.CreateSampler(desc, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + *slot as usize * step }) };
    }
    Registration(note(&HEAPS, heap.clone(), start, slots * step))
}

/// Writes `desc` at `slot` of every live host sampler heap and of every heap recorded later.
#[allow(dead_code)]
pub(crate) fn publish_immediate(device: &ID3D12Device, slot: u32, desc: D3D12_SAMPLER_DESC) {
    let mut immediate = IMMEDIATE.lock().unwrap_or_else(|e| e.into_inner());
    let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) } as usize;
    let at = slot as usize * step;
    for noted in HEAPS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|noted| noted.start + at + step <= noted.end) {
        unsafe { device.CreateSampler(&desc, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: noted.start + at }) };
    }
    immediate.push((slot, desc));
}

fn note<H>(heaps: &Mutex<Vec<Noted<H>>>, heap: H, start: usize, bytes: usize) -> u64 {
    let token = NEXT_REGISTRATION.fetch_add(1, Ordering::Relaxed);
    heaps
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Noted { token, start, end: start + bytes, heap });
    token
}

fn forget<H>(heaps: &Mutex<Vec<Noted<H>>>, token: u64) -> Option<H> {
    let mut heaps = heaps.lock().unwrap_or_else(|e| e.into_inner());
    let at = heaps.iter().position(|noted| noted.token == token)?;
    Some(heaps.swap_remove(at).heap)
}

/// Sets the offset for the next evaluation. Negative or non-finite values select auto.
pub fn set_upscaler_bias(offset: f32) {
    let _ = upscaler_bias_offset();
    let v = if !offset.is_finite() || offset < 0.0 {
        -1.0
    } else {
        offset.clamp(0.0, 2.0)
    };
    OFFSET_BITS.store(v.to_bits(), Ordering::Relaxed);
}

/// Signed bias added to the upscaler's mip bias.
pub fn manual_mip_bias() -> f32 {
    f32::from_bits(MANUAL_MIP_BIAS_BITS.load(Ordering::Relaxed))
}

/// Sets the signed bias for the next evaluation, clamped to `-2.0..=1.0`. Non-finite values clear it.
pub fn set_manual_mip_bias(bias: f32) {
    let bias = if bias.is_finite() && bias != 0.0 { bias.clamp(-2.0, 1.0) } else { 0.0 };
    MANUAL_MIP_BIAS_BITS.store(bias.to_bits(), Ordering::Relaxed);
}

/// Selects the NVIDIA curve for the next evaluation in auto mode.
pub fn set_nvidia_curve(enabled: bool) {
    let _ = upscaler_bias_offset();
    NVIDIA_CURVE.store(enabled, Ordering::Relaxed);
}

/// Returns `(offset, nvidia_curve)` representing the live upscaler mip LOD bias state:
/// `offset < 0.0` means auto (`nvidia_curve == true` -> `"nvidia"`, `false` -> `"auto"`);
/// `offset >= 0.0` is an explicit numeric bias in `0.0..=2.0`.
pub fn effective_bias_state() -> (f32, bool) {
    let offset = upscaler_bias_offset();
    (offset, NVIDIA_CURVE.load(Ordering::Relaxed))
}

/// Formats an `(offset, nvidia_curve)` pair into the canonical string label (`"auto"`, `"nvidia"`, or float).
pub fn format_bias_state(offset: f32, nvidia_curve: bool) -> String {
    if offset < 0.0 || !offset.is_finite() {
        if nvidia_curve {
            "nvidia".to_owned()
        } else {
            "auto".to_owned()
        }
    } else {
        let rounded = (offset * 1000.0).round() / 1000.0;
        if (rounded - rounded.round()).abs() < 1e-4 {
            format!("{rounded:.1}")
        } else {
            let s = format!("{rounded:.3}");
            s.trim_end_matches('0').to_owned()
        }
    }
}

/// Canonical string representation of the live texture mip LOD bias state.
pub fn effective_bias_label() -> String {
    let (offset, nvidia) = effective_bias_state();
    format_bias_state(offset, nvidia)
}

/// The console's sampler description (27 words).
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: level_bias(f(11), f(12)),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

#[cfg(test)]
mod registration_tests {
    use super::{Mutex, Noted, forget, note, unregister};
    use std::cell::Cell;
    use std::rc::Rc;

    struct HeapClone(&'static str, Rc<Cell<u32>>);

    impl Drop for HeapClone {
        fn drop(&mut self) {
            self.1.set(self.1.get() + 1);
        }
    }

    fn left(heaps: &Mutex<Vec<Noted<HeapClone>>>) -> Vec<&'static str> {
        let mut names: Vec<&str> = heaps.lock().unwrap().iter().map(|noted| noted.heap.0).collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn forgetting_a_token_leaves_every_other_heap_noted() {
        let dropped = Rc::new(Cell::new(0));
        let heaps: Mutex<Vec<Noted<HeapClone>>> = Mutex::new(Vec::new());
        let first = note(&heaps, HeapClone("first", dropped.clone()), 0, 1);
        let again = note(&heaps, HeapClone("again", dropped.clone()), 0, 1);
        let other = note(&heaps, HeapClone("other", dropped.clone()), 0, 1);
        assert!(first != again && again != other && first != other);

        let gone = forget(&heaps, again).expect("again is noted");
        assert_eq!(gone.0, "again");
        assert_eq!(dropped.get(), 0, "the removed clone is handed out for retirement, not dropped under the lock");
        drop(gone);
        assert_eq!(dropped.get(), 1);
        assert_eq!(left(&heaps), ["first", "other"]);
        assert!(forget(&heaps, again).is_none());

        let third = note(&heaps, HeapClone("third", dropped.clone()), 0, 1);
        assert_eq!(forget(&heaps, first).expect("first is noted").0, "first");
        assert_eq!(left(&heaps), ["other", "third"]);
        assert!(forget(&heaps, first).is_none());

        assert_eq!(forget(&heaps, third).expect("third is noted").0, "third");
        assert_eq!(forget(&heaps, other).expect("other is noted").0, "other");
        assert!(heaps.lock().unwrap().is_empty());
        assert_eq!(dropped.get(), 4);
    }

    #[test]
    fn an_unknown_token_removes_nothing() {
        let dropped = Rc::new(Cell::new(0));
        let heaps: Mutex<Vec<Noted<HeapClone>>> = Mutex::new(Vec::new());
        let token = note(&heaps, HeapClone("kept", dropped.clone()), 0, 1);
        assert!(forget(&heaps, token + 1_000_000).is_none());
        assert_eq!(heaps.lock().unwrap().len(), 1);
        assert_eq!(dropped.get(), 0);
    }

    #[test]
    fn an_unregistered_heap_is_handed_to_retirement_with_the_lock_free() {
        let dropped = Rc::new(Cell::new(0));
        let heaps: Mutex<Vec<Noted<HeapClone>>> = Mutex::new(Vec::new());
        let token = note(&heaps, HeapClone("retired", dropped.clone()), 0, 1);
        let mut retired = Vec::new();
        unregister(&heaps, token, |heap: HeapClone| {
            assert!(heaps.try_lock().is_ok());
            retired.push(heap);
        });
        assert_eq!(retired.iter().map(|heap| heap.0).collect::<Vec<_>>(), ["retired"]);
        assert_eq!(dropped.get(), 0);
        assert!(heaps.lock().unwrap().is_empty());
        unregister(&heaps, token, |_: HeapClone| panic!("a token is unregistered once"));
    }

    fn noted(heap: &windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap) -> usize {
        super::HEAPS.lock().unwrap().iter().filter(|noted| noted.heap == *heap).count()
    }

    fn host_sampler_heap() -> crate::descriptor::host::HostHeap {
        larp_core::logging::init();
        crate::host::host().expect("software D3D12 device");
        crate::descriptor::host::HostHeap::new(true, 16).expect("host sampler heap")
    }

    #[test]
    fn a_dropped_host_sampler_heap_leaves_the_live_rewrite_set() {
        let host = host_sampler_heap();
        let kept = host.heap.clone();
        assert_eq!(noted(&kept), 1);
        drop(host);
        assert_eq!(noted(&kept), 0);
    }

    #[test]
    fn a_retired_host_sampler_heap_leaves_the_live_rewrite_set_before_its_fence() {
        let host = host_sampler_heap();
        let kept = host.heap.clone();
        assert_eq!(noted(&kept), 1);
        let mut waiting = Vec::new();
        crate::descriptor::retire_host_heap(Box::new(host), |host| waiting.push(host));
        assert_eq!(waiting.len(), 1);
        assert_eq!(noted(&kept), 0);
        drop(waiting);
        assert_eq!(noted(&kept), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AutoCurve, level_bias, mip_bias, mip_bias_for_env, parse_fixed_offset,
        parse_secondary_mip_bias, startup_curve, upscaler_mip_bias,
    };

    const DLAA: f32 = 1.0;
    const QUALITY: f32 = 2.0 / 3.0;
    const BALANCED: f32 = 0.58;
    const PERFORMANCE: f32 = 0.50;
    const ULTRA_PERFORMANCE: f32 = 1.0 / 3.0;
    const SOFT: &str = "nvidia-soft";

    fn sampler_bias(texture: Option<&str>, secondary: Option<&str>, scale: f32) -> f32 {
        let offset = parse_secondary_mip_bias(secondary).or_else(|| parse_fixed_offset(texture));
        mip_bias(startup_curve(texture, false), offset, (scale * 30_000.0).round() as i32, 30_000)
    }

    fn assert_bias(got: f32, want: f32, what: &str) {
        assert!((got - want).abs() < 2e-3, "{what}: got {got}, want {want}");
    }

    #[test]
    fn the_default_auto_curve_outside_rr_follows_the_nvidia_dlss_guide() {
        for env in [None, Some(""), Some("  "), Some("auto"), Some(" AUTO "), Some("nv"), Some("nvidia"), Some("Nvidia\r\n")] {
            assert_eq!(startup_curve(env, false), AutoCurve::Nvidia, "{env:?}");
            assert_eq!(parse_fixed_offset(env), None, "{env:?}");
            assert_eq!(sampler_bias(env, None, DLAA), 0.0, "{env:?}");
            assert_bias(sampler_bias(env, None, 0.6667), -1.535, "Quality 0.6667x");
            assert_bias(sampler_bias(env, None, QUALITY), -1.535, "Quality 2/3");
            assert_bias(sampler_bias(env, None, BALANCED), -1.736, "Balanced");
            assert_bias(sampler_bias(env, None, PERFORMANCE), -1.95, "Performance");
            assert_bias(sampler_bias(env, None, ULTRA_PERFORMANCE), -2.535, "Ultra Performance");
        }
        assert_eq!(startup_curve(Some("0.5"), false), AutoCurve::Nvidia);
        assert_eq!(AutoCurve::select(false, false, false, false), AutoCurve::Nvidia);
        assert_eq!(AutoCurve::select(true, true, true, false), AutoCurve::Nvidia);
        assert_eq!(AutoCurve::Nvidia.name(), "nvidia");
    }

    #[test]
    fn the_soft_curve_is_opt_in_and_eases_the_nvidia_guide() {
        for env in [Some(SOFT), Some(" NVIDIA-SOFT "), Some("Nvidia-Soft\r\n")] {
            assert_eq!(startup_curve(env, false), AutoCurve::Sr, "{env:?}");
            assert_eq!(startup_curve(env, true), AutoCurve::Rr, "{env:?}");
            assert_eq!(parse_fixed_offset(env), None, "{env:?}");
            assert_eq!(sampler_bias(env, None, DLAA), 0.0, "{env:?}");
            for (render, want) in [(3840, 0.0), (2560, -1.150), (2227, -1.304), (1920, -1.475), (1280, -1.7675)] {
                assert_bias(mip_bias_for_env(env, false, render, 3840), want, "4K");
            }
        }
        assert_eq!(AutoCurve::Sr.name(), "nvidia-soft");
    }

    #[test]
    fn the_soft_curve_matches_rr_at_high_scale_without_overriding_manual_sharpness() {
        let bias = |setting| mip_bias_for_env(setting, false, 2960, 3840);
        assert_bias(bias(Some(SOFT)), -0.3755, "soft SR");
        assert_bias(bias(Some(SOFT)), mip_bias_for_env(None, true, 2960, 3840), "RR off");
        assert!(bias(Some("0.5")) < bias(Some(SOFT)));
        assert!(bias(Some("1.5")) > bias(Some(SOFT)));
        assert!(mip_bias(AutoCurve::Other, None, 2960, 3840) < -1.0);
    }

    #[test]
    fn nyquist_or_soft_selects_nyquist_outside_rr() {
        for env in [Some("nyquist"), Some(" NYQUIST "), Some("soft"), Some("Soft\r\n")] {
            assert_eq!(startup_curve(env, false), AutoCurve::Nyquist, "{env:?}");
            assert_eq!(parse_fixed_offset(env), None, "{env:?}");
            assert_eq!(sampler_bias(env, None, DLAA), 0.0, "{env:?}");
            assert_bias(sampler_bias(env, None, 0.6667), -0.585, "Quality 0.6667x");
            assert_bias(sampler_bias(env, None, QUALITY), -0.58496, "Quality 2/3");
            assert_bias(sampler_bias(env, None, BALANCED), -0.7859, "Balanced");
            assert_bias(sampler_bias(env, None, PERFORMANCE), -1.0, "Performance");
            assert_bias(sampler_bias(env, None, ULTRA_PERFORMANCE), -1.0, "Ultra Performance");
        }
        assert_eq!(AutoCurve::select(false, true, true, false), AutoCurve::Nyquist);
        assert_eq!(AutoCurve::Nyquist.name(), "nyquist");
    }

    #[test]
    fn same_scale_upscaler_switch_changes_the_sampler_bias_immediately() {
        use crate::dlss;

        const CHILD: &str = "LARP_TEST_SAMPLER_UPSCALER_CHILD";
        let Ok(mode) = std::env::var(CHILD) else {
            for mode in ["auto", "nvidia", "nvidia-soft", "nyquist"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap()])
                    .env(CHILD, mode)
                    .env("LARP_TEXTURE_BIAS", mode)
                    .env_remove("LARP_SECONDARY_MIP_BIAS")
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(output.status.success() && stdout.contains("1 passed"), "{mode}: {stdout}");
            }
            return;
        };

        dlss::ask_scale(f64::from(QUALITY));
        dlss::ask_rr_scale(Some(f64::from(QUALITY)));
        dlss::set_taken_for_test(Some(dlss::DLSS_RR), Some(QUALITY));
        crate::gbuffer::watch(true);

        let check = |curve, bias| {
            assert_eq!(dlss::render_scale(), QUALITY);
            assert_eq!(super::auto_curve(), curve);
            assert_bias(upscaler_mip_bias(2560, 3840), bias, curve.name());
        };

        if mode == "nvidia" {
            dlss::ask_upscaler(Some(dlss::DLSS_RR));
            check(AutoCurve::Nvidia, -1.535);
            return;
        }
        if mode == "nyquist" {
            dlss::ask_upscaler(Some(dlss::DLSS));
            check(AutoCurve::Nyquist, -0.585);
            return;
        }

        let (sr, sr_bias, sr_performance) =
            if mode == "nvidia-soft" { (AutoCurve::Sr, -1.150, -1.475) } else { (AutoCurve::Nvidia, -1.535, -1.95) };
        let rr_bias = -0.585;
        check(AutoCurve::Rr, rr_bias);
        dlss::ask_upscaler(Some(dlss::DLSS));
        assert!(dlss::rr_requested());
        check(sr, sr_bias);
        assert_bias(upscaler_mip_bias(1920, 3840), sr_performance, "SR Performance");
        super::set_nvidia_curve(true);
        assert_bias(upscaler_mip_bias(1920, 3840), -1.95, "explicit Performance");
        super::set_nvidia_curve(false);
        dlss::ask_upscaler(Some(dlss::DLSS_RR));
        check(AutoCurve::Rr, rr_bias);

        super::set_nvidia_curve(true);
        check(AutoCurve::Nvidia, -1.535);
        super::set_nvidia_curve(false);
        check(AutoCurve::Rr, rr_bias);

        super::set_upscaler_bias(0.5);
        for upscaler in [dlss::DLSS, dlss::DLSS_RR] {
            dlss::ask_upscaler(Some(upscaler));
            assert_bias(upscaler_mip_bias(2560, 3840), -1.085, "fixed offset");
        }
    }

    #[test]
    fn native_auto_eases_only_negative_eligible_secondary_biases() {
        use super::eligible_secondary_mip_bias;

        for (authored, eased) in [(-3.0, -1.0), (-2.0, -1.0), (-1.5, -0.5), (-0.5, 0.0), (0.0, 0.0), (0.5, 0.5), (3.0, 3.0)] {
            let secondary = eligible_secondary_mip_bias(authored, 0.0, true);
            assert_eq!(secondary, eased);
            assert_eq!(eligible_secondary_mip_bias(authored, 0.0, false), authored);
            assert_eq!(eligible_secondary_mip_bias(authored, -1.95, false), -1.95);

            let mut words = [0; 27];
            words[11] = 0.25_f32.to_bits();
            words[12] = secondary.to_bits();
            assert_eq!(super::console(&words).MipLODBias, 0.25 + eased);
        }
        assert!(super::native_auto_bias(None, 0.0, 3840, 3840));
        assert!(!super::native_auto_bias(None, 0.0, 1920, 3840));
        assert!(!super::native_auto_bias(None, 0.0, 0, 0));
        assert!(!super::native_auto_bias(None, 0.5, 3840, 3840));
        assert!(!super::native_auto_bias(Some(1.0), 0.0, 3840, 3840));
    }

    #[test]
    fn a_manual_bias_moves_the_next_evaluation_after_any_curve_or_offset_and_clears_exactly() {
        const CHILD: &str = "LARP_TEST_MANUAL_MIP_BIAS_CHILD";
        let Ok(texture) = std::env::var(CHILD) else {
            for texture in ["auto", "nvidia", "nvidia-soft", "nyquist", "0.5"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap()])
                    .env(CHILD, texture)
                    .env("LARP_TEXTURE_BIAS", texture)
                    .env_remove("LARP_SECONDARY_MIP_BIAS")
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(output.status.success() && stdout.contains("1 passed"), "{texture}: {stdout}");
            }
            return;
        };
        const WIDTHS: [(i32, i32); 5] = [(3840, 3840), (2560, 3840), (2227, 3840), (1920, 3840), (1280, 3840)];
        let evaluated = || WIDTHS.map(|(render, output)| upscaler_mip_bias(render, output));
        let baseline = evaluated();
        for (asked, manual) in [(-0.5, -0.5), (1.0, 1.0), (-1.0, -1.0), (-8.0, -2.0), (4.0, 1.0)] {
            super::set_manual_mip_bias(asked);
            assert_eq!(super::manual_mip_bias(), manual);
            let moved = baseline.map(|bias| super::replacing_authored_bias((bias + manual).max(-3.0), 1, 1));
            assert_eq!(evaluated(), moved, "{texture}: {asked}");
            for (render, output) in [(0, 3840), (1920, 0), (-1, 1), (1, -1)] {
                assert_eq!(upscaler_mip_bias(render, output), 0.0);
            }
        }
        for cleared in [0.0, -0.0, f32::NAN, f32::INFINITY] {
            super::set_manual_mip_bias(-1.0);
            super::set_manual_mip_bias(cleared);
            assert_eq!(super::manual_mip_bias().to_bits(), 0);
            assert_eq!(evaluated().map(f32::to_bits), baseline.map(f32::to_bits), "{texture}: {cleared}");
        }
    }

    #[test]
    fn the_nvidia_curve_stays_below_nyquist_and_both_fall_with_render_scale() {
        let mut prev = [0.0, 0.0];
        for w in (100..=1000).rev() {
            let sr = mip_bias_for_env(Some("nvidia"), false, w, 1000);
            let rr = mip_bias_for_env(None, true, w, 1000);
            assert!(sr <= rr && sr >= -3.0 && rr >= super::AUTO_BIAS_FLOOR);
            assert!(sr <= prev[0] && rr <= prev[1], "width={w}");
            if w <= 850 {
                let log = (w as f32 / 1000.0).log2();
                assert_bias(sr, (log - 0.95).max(-3.0), "guide");
                assert_bias(rr, log.max(super::AUTO_BIAS_FLOOR), "nyquist");
            }
            prev = [sr, rr];
        }
    }

    #[test]
    fn the_soft_sr_curve_falls_strictly_and_without_a_step_from_dlaa_to_ultra_performance() {
        assert_eq!(mip_bias_for_env(Some(SOFT), false, 10_000, 10_000), 0.0);
        let mut prev = 0.0;
        for w in (3_000..9_900).rev() {
            let [soft, nvidia, nyquist] = [Some(SOFT), Some("nvidia"), Some("nyquist")].map(|env| mip_bias_for_env(env, false, w, 10_000));
            assert!(nvidia <= soft && soft <= nyquist, "width={w}");
            assert!(soft < prev, "width={w}: {prev} to {soft}");
            assert!(prev - soft < if w > 9_890 { 0.02 } else { 0.002 }, "width={w}: {prev} to {soft}");
            if w == 5_000 {
                assert_bias(soft - nvidia, 0.475, "Performance softening");
            }
            if w == 4_000 {
                assert_bias(soft - nvidia, 0.6505, "softening between Performance and Ultra Performance");
            }
            if w <= 3_333 {
                assert_bias(soft - nvidia, 0.7675, "held below Ultra Performance");
            }
            prev = soft;
        }
    }

    #[test]
    fn the_streaming_bands_follow_the_output_only_when_asked_and_never_past_the_sampled_level() {
        let bands = |output_mips, render: f32, bias| super::stream_band_scale(output_mips, 3840.0 / render, bias, true);
        for (render, want) in [(3840.0, 1.0), (2560.0, 1.5), (1920.0, 2.0)] {
            let bias = mip_bias_for_env(None, false, render as i32, 3840);
            assert_eq!(bands(true, render, bias), want, "{render}");
            assert_eq!(bands(false, render, bias), 1.0, "{render}");
        }
        assert_eq!(bands(true, 1280.0, -1.0), 2.0, "Ray Reconstruction reads one level finer at most");
        assert_eq!(bands(true, 2560.0, 0.0), 1.0, "a stale ratio without a bias asks for nothing");
        assert_eq!(super::stream_band_scale(true, 0.5, -1.0, false), 1.0);
        assert_eq!(super::stream_band_scale(false, 1.5, -1.5, false), 1.5_f32.exp2());
        for on in ["1", " on ", "TRUE", "yes"] {
            assert!(super::parse_stream_output_mips(Some(on)), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert!(!super::parse_stream_output_mips(off), "{off:?}");
        }
    }

    #[test]
    fn an_explicit_offset_and_the_secondary_override_outrank_either_curve() {
        for env in [None, Some("auto"), Some("nvidia"), Some("nyquist"), Some("soft")] {
            assert_eq!(sampler_bias(env, Some("raw"), QUALITY), QUALITY.log2() - 1.0, "{env:?}");
            assert_eq!(sampler_bias(env, Some("NATIVE"), PERFORMANCE), -2.0, "{env:?}");
            assert_eq!(sampler_bias(env, Some("-0.5"), PERFORMANCE), -2.5, "{env:?}");
        }
        assert_eq!(sampler_bias(Some("1.5"), Some("raw"), PERFORMANCE), -2.0);

        assert_eq!(parse_fixed_offset(Some(" 0.25 ")), Some(0.25));
        assert_eq!(parse_fixed_offset(Some("3")), Some(2.0));
        assert_eq!(parse_fixed_offset(Some("-1")), Some(0.0));
        assert_eq!(parse_fixed_offset(Some("nan")), None);
        assert_eq!(parse_fixed_offset(Some("inf")), None);
        assert_eq!(sampler_bias(Some("0"), None, PERFORMANCE), -2.0);
        assert_eq!(sampler_bias(Some("0"), None, QUALITY), QUALITY.log2() - 1.0);
        assert_bias(sampler_bias(Some("0.5"), None, QUALITY), -1.085, "0.5 at Quality");
        assert_eq!(sampler_bias(Some("1"), None, PERFORMANCE), -1.0);
        assert_eq!(sampler_bias(Some("2"), None, PERFORMANCE), 0.0);
    }

    #[test]
    fn invalid_widths_and_near_native_auto_scales_have_zero_bias() {
        for rr in [false, true] {
            for (w, out) in [(0, 3840), (1920, 0), (-1, 1), (1, -1), (1360, 1366), (990, 1000), (4096, 3840)] {
                assert_eq!(mip_bias_for_env(None, rr, w, out), 0.0);
            }
            assert_eq!(mip_bias_for_env(Some("0.5"), rr, 0, 3840), 0.0);
        }
    }

    #[test]
    fn word_twelve_reaches_the_host_without_a_second_adjustment() {
        let mut words = [0; 27];
        for bias in [-2.535_f32, -1.585, -0.5, 0.0, 3.0] {
            words[12] = bias.to_bits();
            assert_eq!(super::console(&words).MipLODBias, bias);
        }
        assert_eq!(level_bias(0.5, -1.5), -1.0);
        assert_eq!(level_bias(-15.0, -2.0), -16.0);
        assert_eq!(level_bias(15.0, 1.0), 15.99);
        assert_eq!(level_bias(f32::NAN, -2.0), -2.0);
        assert_eq!(level_bias(0.5, f32::INFINITY), 0.5);
    }

    #[test]
    fn secondary_mip_bias_override_restores_raw_or_applies_negative_boost() {
        assert_eq!(parse_secondary_mip_bias(None), None);
        assert_eq!(parse_secondary_mip_bias(Some("  ")), None);
        assert_eq!(parse_secondary_mip_bias(Some("raw")), Some(0.0));
        assert_eq!(parse_secondary_mip_bias(Some("NATIVE")), Some(0.0));
        assert_eq!(parse_secondary_mip_bias(Some("-0.5")), Some(-0.5));
        assert_eq!(parse_secondary_mip_bias(Some("-5.0")), Some(-2.0));
        assert_eq!(parse_secondary_mip_bias(Some("3.0")), Some(2.0));
        assert_eq!(parse_secondary_mip_bias(Some("nan")), None);

        assert_eq!(sampler_bias(None, Some("-0.5"), DLAA), -1.5);
        assert_eq!(sampler_bias(None, Some("-2"), PERFORMANCE), -3.0);
    }

    #[test]
    fn aniso16_promotes_anisotropic_samplers_by_default_and_not_when_opted_out() {
        assert!(crate::pipeline::samplers::parse_aniso16(None));
        for off in ["0", "off", "false", "no", "", "  ", "garbage"] {
            assert!(!crate::pipeline::samplers::parse_aniso16(Some(off)), "{off:?}");
        }
        for on in ["1", "on", "true", "yes", " ON ", "True"] {
            assert!(crate::pipeline::samplers::parse_aniso16(Some(on)), "{on:?}");
        }

        let aniso4 = super::Fields {
            mag: 3,
            min: 3,
            mip: 2,
            mode: 0,
            address: [1, 1, 1],
            anisotropy: 4,
            compare: 1,
            min_lod: 0.0,
            max_lod: 12.0,
            bias: 0.0,
            border: [0.0; 4],
        };
        assert_eq!(aniso4.host_with_aniso16(false).MaxAnisotropy, 4);
        assert_eq!(aniso4.host_with_aniso16(true).MaxAnisotropy, 16);

        let linear = super::Fields { mag: 1, min: 1, anisotropy: 4, ..aniso4 };
        assert_eq!(linear.host_with_aniso16(true).MaxAnisotropy, 1);
    }

    fn plain_aniso(anisotropy: u32) -> super::Fields {
        super::Fields {
            mag: 3,
            min: 3,
            mip: 2,
            mode: 0,
            address: [1, 1, 1],
            anisotropy,
            compare: 1,
            min_lod: 0.0,
            max_lod: 12.0,
            bias: 0.0,
            border: [0.0; 4],
        }
    }

    #[test]
    fn one_tap_anisotropic_point_samplers_stay_point_samplers_with_aniso16() {
        for aniso16 in [false, true] {
            for mip in [0, 1, 2] {
                let point = super::Fields { mag: 2, min: 2, mip, ..plain_aniso(1) };
                let desc = point.host_with_aniso16(aniso16);
                assert_eq!(desc.MaxAnisotropy, 1, "aniso16={aniso16} mip={mip}");
                assert_eq!(desc.Filter.0 & 0x7f, i32::from(mip == 2), "aniso16={aniso16} mip={mip}");
            }
        }
    }

    #[test]
    fn anisotropic_point_samplers_above_one_tap_are_still_anisotropic() {
        let point = super::Fields { mag: 2, min: 2, ..plain_aniso(4) };
        assert_eq!(point.host_with_aniso16(false).Filter.0 & 0x7f, 0x55);
        assert_eq!(point.host_with_aniso16(false).MaxAnisotropy, 4);
        assert_eq!(point.host_with_aniso16(true).MaxAnisotropy, 16);
        let mixed = super::Fields { mag: 2, min: 1, ..plain_aniso(1) };
        assert_eq!(mixed.host_with_aniso16(true).MaxAnisotropy, 16);
    }

    #[test]
    fn comparison_and_reduction_samplers_keep_the_titles_ratio_with_aniso16() {
        let compare = super::Fields { compare: 4, ..plain_aniso(4) };
        let desc = compare.host_with_aniso16(true);
        assert_eq!(desc.Filter.0 >> 7, 1);
        assert_eq!(desc.MaxAnisotropy, 4);
        for mode in [1, 2] {
            let reduced = super::Fields { mode, ..plain_aniso(8) };
            let desc = reduced.host_with_aniso16(true);
            assert_eq!(desc.Filter.0 >> 7, mode as i32 + 1, "mode {mode}");
            assert_eq!(desc.MaxAnisotropy, 8, "mode {mode}");
        }
        assert_eq!(plain_aniso(8).host_with_aniso16(true).MaxAnisotropy, 16);
    }
}
