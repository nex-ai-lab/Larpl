//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::collections::HashMap;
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
            MipLODBias: self.bias,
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

/// The host's level bias for the console description's two bias words: LOD bias (word 11) and
/// secondary LOD bias (word 12). When the secondary bias is negative (marked by the title for its
/// upscaler), `offset` eases it toward `0.0` (never past `0.0`) so textures stay sharp under
/// DLSS/FSR without fine-pattern moire.
#[doc(hidden)]
pub fn level_bias_with_offset(first: f32, second: f32, offset: f32) -> f32 {
    /// `LOD_BIAS_SEC`'s range: six bits, four of them fraction.
    const SECOND: (f32, f32) = (-2.0, 31.0 / 16.0);
    let number = |v: f32| if v.is_finite() { v } else { 0.0 };
    let second = number(second).clamp(SECOND.0, SECOND.1);
    let second = if second < 0.0 {
        if offset < 0.0 {
            (second + offset).clamp(-3.0, 0.0)
        } else {
            (second + offset).min(0.0)
        }
    } else {
        second
    };
    let sum = number(first) + second;
    sum.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

fn level_bias(first: f32, second: f32) -> f32 {
    let number = |v: f32| if v.is_finite() { v } else { 0.0 };
    let sec_clamped = number(second).clamp(-2.0, 31.0 / 16.0);
    let off = if sec_clamped < 0.0 {
        offset_for(sec_clamped)
    } else {
        0.0
    };
    level_bias_with_offset(first, second, off)
}

/// Auto by default (`-1.0f32`).
static OFFSET_BITS: AtomicU32 = AtomicU32::new(0xBF80_0000);
static NVIDIA_CURVE: AtomicBool = AtomicBool::new(false);
static NYQUIST_CURVE: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq)]
enum AutoCurve {
    Nvidia,
    Nyquist,
}

impl AutoCurve {
    fn select(nvidia_asked: bool, nyquist_asked: bool) -> Self {
        if nyquist_asked && !nvidia_asked { Self::Nyquist } else { Self::Nvidia }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::Nyquist => "nyquist",
        }
    }

    fn offset_for_scale(self, scale: f32, second: f32) -> f32 {
        match self {
            Self::Nvidia => nvidia_offset_for_scale(scale, second),
            Self::Nyquist => nyquist_offset_for_scale(scale, second),
        }
    }

    /// The secondary mip LOD bias the auto offset gives a sampler the console biased for `scale`.
    fn effective_bias(self, scale: f32) -> f32 {
        let second = if scale.is_finite() && scale > 0.0 {
            (scale.log2() - 1.0).clamp(-2.0, 31.0 / 16.0)
        } else {
            -1.0
        };
        level_bias_with_offset(0.0, second, self.offset_for_scale(scale, second))
    }
}

fn parse_nvidia_curve(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("nvidia"))
}

fn parse_nyquist_curve(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| v.eq_ignore_ascii_case("nyquist") || v.eq_ignore_ascii_case("soft"))
}

fn parse_fixed_offset(value: Option<&str>) -> Option<f32> {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 2.0))
}

fn startup_curve(value: Option<&str>) -> AutoCurve {
    AutoCurve::select(parse_nvidia_curve(value), parse_nyquist_curve(value))
}

#[doc(hidden)]
pub fn auto_offset_for_env(value: Option<&str>, scale: f32, second: f32) -> f32 {
    startup_curve(value).offset_for_scale(scale, second)
}

fn auto_curve() -> AutoCurve {
    let _ = upscaler_bias_offset();
    AutoCurve::select(NVIDIA_CURVE.load(Ordering::Relaxed), NYQUIST_CURVE.load(Ordering::Relaxed))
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
        let fixed = parse_fixed_offset(v);
        if let Some(n) = fixed {
            OFFSET_BITS.store(n.to_bits(), Ordering::Relaxed);
        }
        match (fixed, startup_curve(v)) {
            (Some(offset), curve) => tracing::info!(
                offset,
                auto_curve = curve.name(),
                "samplers: explicit upscaler mip LOD bias offset active (LARP_TEXTURE_BIAS)"
            ),
            (None, AutoCurve::Nvidia) => {
                tracing::info!("samplers: auto mip LOD bias follows the NVIDIA DLSS guide curve (default)")
            }
            (None, AutoCurve::Nyquist) => {
                tracing::info!("samplers: auto mip LOD bias follows the soft Nyquist curve (LARP_TEXTURE_BIAS=nyquist opt-in)")
            }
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

fn offset_for(second: f32) -> f32 {
    resolve_offset(secondary_mip_bias_override(), upscaler_bias_offset(), || auto_offset(second))
}

fn resolve_offset(secondary: Option<f32>, set: f32, auto: impl FnOnce() -> f32) -> f32 {
    match secondary {
        Some(explicit) => explicit,
        None if set >= 0.0 => set,
        None => auto(),
    }
}

#[doc(hidden)]
pub const DLSS_MIP_BIAS_EPSILON: f32 = 0.05;
const DLAA_SCALE: f32 = 0.99;
const FULL_BIAS_SCALE: f32 = 0.85;
#[doc(hidden)]
pub const AUTO_BIAS_FLOOR: f32 = -1.0;

fn effective_scale_for(scale: f32, second: f32) -> f32 {
    if scale.is_finite() && scale > 0.2 {
        scale
    } else if second.is_finite() {
        2.0f32.powf((second.clamp(-2.0, 0.0) + 1.0).min(0.0))
    } else {
        1.0
    }
}

/// Nyquist-matched auto mip LOD bias offset: targets `scale.log2().clamp(AUTO_BIAS_FLOOR, 0.0)`
/// (`0.0` at DLAA `1.0x`, `-0.585` at Quality `0.6667x`, `-0.786` at Balanced `0.58x`,
/// `-1.0` at Performance `0.50x` and below), avoiding `-0.415`-mip oversharpening on Quality
/// architectural window mullions.
#[doc(hidden)]
pub fn nyquist_offset_for_scale(scale: f32, second: f32) -> f32 {
    let effective_scale = effective_scale_for(scale, second);
    if effective_scale >= DLAA_SCALE {
        return 1.0;
    }
    let log2_s = effective_scale.log2();
    let target = log2_s.clamp(AUTO_BIAS_FLOOR, 0.0);
    let console_sec = (log2_s - 1.0).clamp(-2.0, 0.0);
    (target - console_sec).clamp(-1.0, 1.0)
}

#[doc(hidden)]
pub fn nvidia_offset_for_scale(scale: f32, second: f32) -> f32 {
    offset_for_curve(scale, second, f32::NEG_INFINITY)
}

fn offset_for_curve(scale: f32, second: f32, floor: f32) -> f32 {
    let effective_scale = effective_scale_for(scale, second);
    if effective_scale >= DLAA_SCALE {
        return 1.0;
    }
    let log2_s = effective_scale.log2();
    let ramp = ((DLAA_SCALE - effective_scale) / (DLAA_SCALE - FULL_BIAS_SCALE)).clamp(0.0, 1.0);
    let target = (log2_s - ramp * (1.0 - DLSS_MIP_BIAS_EPSILON)).max(floor);
    let console_sec = (log2_s - 1.0).clamp(-2.0, 0.0);
    (target - console_sec).clamp(-1.0, 1.0)
}

pub(crate) fn auto_offset(second: f32) -> f32 {
    auto_curve().offset_for_scale(crate::dlss::render_scale(), second)
}

/// Upscaler-marked host sampler slots and their console descriptions, for live rewriting when
/// `texture_bias` or render scale changes.
static MARKED: Mutex<Option<HashMap<usize, [u32; 27]>>> = Mutex::new(None);
/// Active host sampler heaps (start, end, kept alive) so live rewrites stay within valid heaps.
static HEAPS: Mutex<Vec<Noted<ID3D12DescriptorHeap>>> = Mutex::new(Vec::new());
static NEXT_REGISTRATION: AtomicU64 = AtomicU64::new(1);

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
        unregister(&HEAPS, &MARKED, self.0, crate::host::retire);
    }
}

fn unregister<H>(heaps: &Mutex<Vec<Noted<H>>>, marked: &Mutex<Option<HashMap<usize, [u32; 27]>>>, token: u64, retire: impl FnOnce(H)) {
    if let Some(heap) = forget(heaps, marked, token) {
        retire(heap);
    }
}

/// Records a host sampler heap of `bytes` starting at CPU descriptor handle `start`.
pub(crate) fn note_heap(heap: &ID3D12DescriptorHeap, start: usize, bytes: usize) -> Registration {
    Registration(note(&HEAPS, heap.clone(), start, bytes))
}

fn note<H>(heaps: &Mutex<Vec<Noted<H>>>, heap: H, start: usize, bytes: usize) -> u64 {
    let token = NEXT_REGISTRATION.fetch_add(1, Ordering::Relaxed);
    heaps
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Noted { token, start, end: start + bytes, heap });
    token
}

fn forget<H>(heaps: &Mutex<Vec<Noted<H>>>, marked: &Mutex<Option<HashMap<usize, [u32; 27]>>>, token: u64) -> Option<H> {
    let mut heaps = heaps.lock().unwrap_or_else(|e| e.into_inner());
    let at = heaps.iter().position(|noted| noted.token == token)?;
    let gone = heaps.swap_remove(at);
    let still_noted = |slot: usize| heaps.iter().any(|noted| (noted.start..noted.end).contains(&slot));
    if let Some(marked) = marked.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        marked.retain(|&slot, _| !(gone.start..gone.end).contains(&slot) || still_noted(slot));
    }
    Some(gone.heap)
}

/// Records or clears an upscaler-marked console sampler at CPU descriptor handle `at`.
pub(crate) fn written(at: usize, words: Option<&[u32; 27]>) {
    let marked = words.filter(|w| f32::from_bits(w[12]).is_finite() && f32::from_bits(w[12]) < 0.0);
    let mut m = MARKED.lock().unwrap_or_else(|e| e.into_inner());
    let m = m.get_or_insert_with(HashMap::new);
    match marked {
        Some(w) => {
            m.insert(at, *w);
        }
        None => {
            m.remove(&at);
        }
    }
}

/// Sets the upscaler mip LOD bias offset (`0.0..=2.0`, or `< 0.0` / non-finite for `auto`) and
/// immediately rewrites every tracked upscaler sampler in our host sampler heaps.
pub fn set_upscaler_bias(offset: f32) {
    let _ = upscaler_bias_offset();
    let v = if !offset.is_finite() || offset < 0.0 {
        -1.0
    } else {
        offset.clamp(0.0, 2.0)
    };
    if OFFSET_BITS.swap(v.to_bits(), Ordering::Relaxed) == v.to_bits() {
        return;
    }
    remake(v);
}

/// Live-toggles the NVIDIA DLSS guide auto mip LOD bias curve. When currently in `auto` mode
/// (`offset < 0.0`) and the flag changes, immediately rewrites every tracked upscaler sampler.
pub fn set_nvidia_curve(enabled: bool) {
    let offset = upscaler_bias_offset();
    if NVIDIA_CURVE.swap(enabled, Ordering::Relaxed) == enabled {
        return;
    }
    if offset < 0.0 {
        remake(-1.0);
    }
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

/// Rewrites tracked upscaler samplers whenever render scale changes under `auto` mode.
pub(crate) fn render_scale_changed() {
    if upscaler_bias_offset() < 0.0 {
        remake(-1.0);
    }
}

fn remake(v: f32) {
    let Some(host) = crate::host::host_if_initialized() else { return };
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let marked = MARKED.lock().unwrap_or_else(|e| e.into_inner());
    let mut made = 0;
    for (&at, words) in marked.iter().flatten() {
        if !heaps.iter().any(|noted| (noted.start..noted.end).contains(&at)) {
            continue;
        }
        // SAFETY: slot lies inside a live host sampler heap held in `HEAPS`.
        unsafe {
            host.device
                .CreateSampler(&console(words), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at });
        }
        made += 1;
    }
    if v < 0.0 {
        let scale = crate::dlss::render_scale();
        let curve = auto_curve();
        tracing::info!(
            mode = if NVIDIA_CURVE.load(Ordering::Relaxed) { "nvidia" } else { "auto" },
            curve = curve.name(),
            scale,
            bias = curve.effective_bias(scale),
            samplers = made,
            "samplers: upscaler texture mip LOD bias updated live"
        );
    } else {
        tracing::info!(
            offset = v,
            samplers = made,
            "samplers: upscaler texture mip LOD bias updated live"
        );
    }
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
    use super::{HashMap, Mutex, Noted, forget, note, unregister};
    use std::cell::Cell;
    use std::rc::Rc;

    struct HeapClone(&'static str, Rc<Cell<u32>>);

    impl Drop for HeapClone {
        fn drop(&mut self) {
            self.1.set(self.1.get() + 1);
        }
    }

    type Marked = Mutex<Option<HashMap<usize, [u32; 27]>>>;

    fn marked_at(slots: &[usize]) -> Marked {
        Mutex::new(Some(slots.iter().map(|&slot| (slot, [0; 27])).collect()))
    }

    fn marked_slots(marked: &Marked) -> Vec<usize> {
        let mut slots: Vec<usize> = marked.lock().unwrap().as_ref().unwrap().keys().copied().collect();
        slots.sort_unstable();
        slots
    }

    fn left(heaps: &Mutex<Vec<Noted<HeapClone>>>) -> Vec<&'static str> {
        let mut names: Vec<&str> = heaps.lock().unwrap().iter().map(|noted| noted.heap.0).collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn forgetting_a_token_leaves_a_heap_noted_again_over_the_same_range() {
        let dropped = Rc::new(Cell::new(0));
        let heaps: Mutex<Vec<Noted<HeapClone>>> = Mutex::new(Vec::new());
        let marked = marked_at(&[0x1010, 0x1200, 0x2010]);
        let first = note(&heaps, HeapClone("first", dropped.clone()), 0x1000, 0x100);
        let again = note(&heaps, HeapClone("again", dropped.clone()), 0x1000, 0x100);
        let other = note(&heaps, HeapClone("other", dropped.clone()), 0x2000, 0x100);
        assert!(first != again && again != other && first != other);

        let gone = forget(&heaps, &marked, again).expect("again is noted");
        assert_eq!(gone.0, "again");
        assert_eq!(dropped.get(), 0, "the removed clone is handed out for retirement, not dropped under the lock");
        drop(gone);
        assert_eq!(dropped.get(), 1);
        assert_eq!(left(&heaps), ["first", "other"]);
        assert_eq!(marked_slots(&marked), [0x1010, 0x1200, 0x2010]);
        assert!(forget(&heaps, &marked, again).is_none());

        let third = note(&heaps, HeapClone("third", dropped.clone()), 0x1000, 0x100);
        assert_eq!(forget(&heaps, &marked, first).expect("first is noted").0, "first");
        assert_eq!(left(&heaps), ["other", "third"]);
        assert_eq!(marked_slots(&marked), [0x1010, 0x1200, 0x2010]);
        assert!(forget(&heaps, &marked, first).is_none());

        assert_eq!(forget(&heaps, &marked, third).expect("third is noted").0, "third");
        assert_eq!(marked_slots(&marked), [0x1200, 0x2010]);
        assert_eq!(forget(&heaps, &marked, other).expect("other is noted").0, "other");
        assert_eq!(marked_slots(&marked), [0x1200]);
        assert!(heaps.lock().unwrap().is_empty());
        assert_eq!(dropped.get(), 4);
    }

    #[test]
    fn an_unknown_token_removes_nothing() {
        let dropped = Rc::new(Cell::new(0));
        let heaps: Mutex<Vec<Noted<HeapClone>>> = Mutex::new(Vec::new());
        let marked = marked_at(&[0x3008]);
        let token = note(&heaps, HeapClone("kept", dropped.clone()), 0x3000, 0x40);
        assert!(forget(&heaps, &marked, token + 1_000_000).is_none());
        assert_eq!(heaps.lock().unwrap().len(), 1);
        assert_eq!(marked_slots(&marked), [0x3008]);
        assert_eq!(dropped.get(), 0);
    }

    #[test]
    fn an_unregistered_heap_is_handed_to_retirement_with_both_locks_free() {
        let dropped = Rc::new(Cell::new(0));
        let heaps: Mutex<Vec<Noted<HeapClone>>> = Mutex::new(Vec::new());
        let marked = marked_at(&[0x4010]);
        let token = note(&heaps, HeapClone("retired", dropped.clone()), 0x4000, 0x40);
        let mut retired = Vec::new();
        unregister(&heaps, &marked, token, |heap: HeapClone| {
            assert!(heaps.try_lock().is_ok() && marked.try_lock().is_ok());
            retired.push(heap);
        });
        assert_eq!(retired.iter().map(|heap| heap.0).collect::<Vec<_>>(), ["retired"]);
        assert_eq!(dropped.get(), 0);
        assert!(heaps.lock().unwrap().is_empty());
        assert!(marked_slots(&marked).is_empty());
        unregister(&heaps, &marked, token, |_: HeapClone| panic!("a token is unregistered once"));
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
        AutoCurve, auto_offset_for_env, format_bias_state, level_bias_with_offset, nyquist_offset_for_scale,
        parse_fixed_offset, parse_nvidia_curve, parse_secondary_mip_bias, resolve_offset, startup_curve,
    };

    const DLAA: f32 = 1.0;
    const QUALITY: f32 = 2.0 / 3.0;
    const BALANCED: f32 = 0.58;
    const PERFORMANCE: f32 = 0.50;
    const ULTRA_PERFORMANCE: f32 = 1.0 / 3.0;

    fn console_second(scale: f32) -> f32 {
        (scale.log2() - 1.0).clamp(-2.0, 31.0 / 16.0)
    }

    fn sampler_bias(texture_bias: Option<&str>, secondary_mip_bias: Option<&str>, scale: f32) -> f32 {
        let second = console_second(scale);
        let offset = resolve_offset(
            parse_secondary_mip_bias(secondary_mip_bias),
            parse_fixed_offset(texture_bias).unwrap_or(-1.0),
            || auto_offset_for_env(texture_bias, scale, second),
        );
        level_bias_with_offset(0.0, second, offset)
    }

    fn assert_bias(got: f32, want: f32, what: &str) {
        assert!((got - want).abs() < 2e-3, "{what}: got {got}, want {want}");
    }

    #[test]
    fn the_default_auto_curve_follows_the_nvidia_dlss_guide() {
        for env in [None, Some(""), Some("  "), Some("auto"), Some(" AUTO "), Some("nvidia"), Some("Nvidia\r\n"), Some("nv")] {
            assert_eq!(startup_curve(env), AutoCurve::Nvidia, "{env:?}");
            assert_eq!(parse_fixed_offset(env), None, "{env:?}");
            assert_eq!(sampler_bias(env, None, DLAA), 0.0, "{env:?}");
            assert_bias(sampler_bias(env, None, 0.6667), -1.535, "Quality 0.6667x");
            assert_bias(sampler_bias(env, None, QUALITY), -1.535, "Quality 2/3");
            assert_bias(sampler_bias(env, None, BALANCED), -1.736, "Balanced");
            assert_bias(sampler_bias(env, None, PERFORMANCE), -1.95, "Performance");
            assert_bias(sampler_bias(env, None, ULTRA_PERFORMANCE), -2.535, "Ultra Performance");
        }
        assert_eq!(startup_curve(Some("0.5")), AutoCurve::Nvidia);
        assert_eq!(AutoCurve::select(false, false), AutoCurve::Nvidia);
        assert_eq!(AutoCurve::select(true, false), AutoCurve::Nvidia);
        assert_eq!(AutoCurve::select(true, true), AutoCurve::Nvidia);
        assert_eq!(AutoCurve::Nvidia.name(), "nvidia");
        assert_eq!(AutoCurve::Nvidia.effective_bias(DLAA), 0.0);
        assert_eq!(AutoCurve::Nvidia.effective_bias(f32::NAN), 0.0);
    }

    #[test]
    fn nyquist_or_soft_opts_the_auto_curve_back_into_nyquist() {
        for env in [Some("nyquist"), Some(" NYQUIST "), Some("soft"), Some("Soft\r\n")] {
            assert_eq!(startup_curve(env), AutoCurve::Nyquist, "{env:?}");
            assert_eq!(parse_fixed_offset(env), None, "{env:?}");
            assert_eq!(sampler_bias(env, None, DLAA), 0.0, "{env:?}");
            assert_bias(sampler_bias(env, None, 0.6667), -0.585, "Quality 0.6667x");
            assert_bias(sampler_bias(env, None, QUALITY), -0.58496, "Quality 2/3");
            assert_bias(sampler_bias(env, None, BALANCED), -0.7859, "Balanced");
            assert_bias(sampler_bias(env, None, PERFORMANCE), -1.0, "Performance");
            assert_bias(sampler_bias(env, None, ULTRA_PERFORMANCE), -1.0, "Ultra Performance");
        }
        assert_eq!(AutoCurve::select(false, true), AutoCurve::Nyquist);
        assert_eq!(AutoCurve::Nyquist.name(), "nyquist");
        assert_eq!(AutoCurve::Nyquist.effective_bias(DLAA), 0.0);
        assert_eq!(AutoCurve::Nyquist.effective_bias(f32::NAN), 0.0);
    }

    #[test]
    fn the_nvidia_curve_stays_below_the_nyquist_curve_and_falls_with_the_render_scale() {
        for scale in [0.85_f32, 0.77, QUALITY, BALANCED, PERFORMANCE, ULTRA_PERFORMANCE] {
            let guide = AutoCurve::Nvidia.effective_bias(scale);
            assert_bias(guide, scale.log2() - 0.95, "guide");
            assert!(guide < AutoCurve::Nyquist.effective_bias(scale), "scale={scale}");
        }
        let mut prev = 0.0_f32;
        for step in (330..=1000).rev() {
            let scale = step as f32 / 1000.0;
            let eff = AutoCurve::Nvidia.effective_bias(scale);
            assert!(eff <= prev + 1e-4, "non-monotonic at scale={scale}: {eff} > {prev}");
            assert!(eff <= AutoCurve::Nyquist.effective_bias(scale) + 1e-4, "scale={scale}");
            prev = eff;
        }
    }

    #[test]
    fn an_explicit_offset_and_the_secondary_override_outrank_either_curve() {
        for env in [None, Some("auto"), Some("nvidia"), Some("nyquist"), Some("soft")] {
            assert_eq!(sampler_bias(env, Some("raw"), QUALITY), console_second(QUALITY), "{env:?}");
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
        assert_eq!(sampler_bias(Some("0"), None, QUALITY), console_second(QUALITY));
        assert_bias(sampler_bias(Some("0.5"), None, QUALITY), -1.085, "0.5 at Quality");
        assert_eq!(sampler_bias(Some("1"), None, PERFORMANCE), -1.0);
        assert_eq!(sampler_bias(Some("2"), None, PERFORMANCE), 0.0);

        assert_eq!(resolve_offset(Some(0.0), 0.5, || unreachable!()), 0.0);
        assert_eq!(resolve_offset(None, 0.5, || unreachable!()), 0.5);
        assert_eq!(resolve_offset(None, 0.0, || unreachable!()), 0.0);
        assert_eq!(resolve_offset(None, -1.0, || 0.75), 0.75);
    }

    #[test]
    fn only_the_explicit_nvidia_token_takes_the_nvidia_label() {
        for on in [Some("nvidia"), Some(" NVIDIA "), Some("Nvidia\r\n")] {
            assert_eq!(format_bias_state(-1.0, parse_nvidia_curve(on)), "nvidia", "{on:?}");
        }
        for off in [None, Some(""), Some("auto"), Some("nyquist"), Some("soft"), Some("0.5"), Some("nv")] {
            assert_eq!(format_bias_state(-1.0, parse_nvidia_curve(off)), "auto", "{off:?}");
        }
    }

    #[test]
    fn the_secondary_bias_reaches_the_host_sampler() {
        // Zero softening offset reproduces raw console secondary bias.
        assert_eq!(level_bias_with_offset(0.0, -2.0, 0.0), -2.0);
        assert_eq!(level_bias_with_offset(0.0, -1.585, 0.0), -1.585);
        assert_eq!(level_bias_with_offset(0.0, 0.0, 0.0), 0.0);
        assert_eq!(level_bias_with_offset(0.5, 0.0, 0.0), 0.5);
        assert_eq!(level_bias_with_offset(0.5, -1.5, 0.0), -1.0);
    }

    #[test]
    fn a_bias_stays_within_what_the_hardware_and_the_host_take() {
        assert_eq!(level_bias_with_offset(0.0, -2.585, 0.0), -2.0);
        assert_eq!(level_bias_with_offset(0.0, 3.0, 0.0), 1.9375);
        assert_eq!(level_bias_with_offset(-15.0, -2.0, 0.0), -16.0);
        assert_eq!(level_bias_with_offset(15.0, 1.0, 0.0), 15.99);
        assert_eq!(level_bias_with_offset(f32::NAN, -2.0, 0.0), -2.0);
        assert_eq!(level_bias_with_offset(0.5, f32::INFINITY, 0.0), 0.5);
    }

    #[test]
    fn nyquist_mip_bias_holds_dlss_scales_at_the_floor_and_dlaa_at_zero() {
        let effective = |scale: f32| {
            let second = console_second(scale);
            level_bias_with_offset(0.0, second, nyquist_offset_for_scale(scale, second))
        };

        // DLAA (1.0x): +1.0 offset yields 0.0 effective secondary bias.
        assert_eq!(nyquist_offset_for_scale(1.0, -1.0), 1.0);
        assert_eq!(nyquist_offset_for_scale(0.99, console_second(0.99)), 1.0);
        assert_eq!(effective(1.0), 0.0);

        for scale in [0.85_f32, 0.77, 2.0 / 3.0, 0.67, 0.58, 0.50, 1.0 / 3.0, 0.33] {
            let eff = effective(scale);
            let want = scale.log2().clamp(super::AUTO_BIAS_FLOOR, 0.0);
            assert!((eff - want).abs() < 1e-4, "scale={scale}: eff={eff} vs nyquist={want}");
        }

        let ramp = effective(0.9);
        assert!(ramp < 0.0 && ramp > super::AUTO_BIAS_FLOOR, "scale=0.9: eff={ramp}");
        // Offset eases negative secondary bias without pushing it past 0.0.
        assert_eq!(level_bias_with_offset(0.0, -0.5, 1.0), 0.0);
    }

    #[test]
    fn nyquist_mip_bias_remains_monotonic_and_handles_out_of_range_scales() {
        let mut prev = 0.0_f32;
        for step in (330..=1000).rev() {
            let scale = step as f32 / 1000.0;
            let second = console_second(scale);
            let eff = level_bias_with_offset(0.0, second, nyquist_offset_for_scale(scale, second));
            if scale < 0.99 {
                let ceiling = scale.log2().max(super::AUTO_BIAS_FLOOR);
                assert!(eff <= ceiling + 1e-4, "scale={scale}: eff={eff} > {ceiling}");
            }
            assert!(eff >= super::AUTO_BIAS_FLOOR - 1e-4, "scale={scale}: eff={eff} under the floor");
            assert!(eff <= prev + 1e-4, "non-monotonic at scale={scale}: {eff} > {prev}");
            prev = eff;
        }

        // Fallback when scale is 0.0 or > 1.0 derives implied scale from console word 12.
        assert_eq!(nyquist_offset_for_scale(0.0, -1.0), 1.0);
        assert_eq!(nyquist_offset_for_scale(1.5, -1.0), 1.0);
        assert!((nyquist_offset_for_scale(0.0, -1.585) - 1.0).abs() < 1e-3);
        assert!((level_bias_with_offset(0.0, -1.585, nyquist_offset_for_scale(0.0, -1.585)) - -0.585).abs() < 1e-3);
        assert_eq!(level_bias_with_offset(0.0, -1.0, 0.0), -1.0);
        assert_eq!(level_bias_with_offset(0.0, -1.0, nyquist_offset_for_scale(1.0, -1.0)), 0.0);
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

        // Raw console negative secondary bias preserved with offset 0.0.
        assert_eq!(level_bias_with_offset(0.0, -1.585, 0.0), -1.585);
        // Negative override deepens negative secondary bias without affecting non-negative samplers.
        assert!((level_bias_with_offset(0.0, -1.0, -0.5) - -1.5).abs() < 1e-6);
        assert_eq!(level_bias_with_offset(0.0, -2.0, -2.0), -3.0);
        assert_eq!(level_bias_with_offset(0.0, 0.0, -0.5), 0.0);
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
