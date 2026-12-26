/// Whether the host device supports SM 6.2 native 16-bit shader ops
/// (`D3D12_OPTIONS4::Native16BitShaderOpsSupported`).
/// 0 = unknown (offline translator: assumed off unless set), 1 = yes, 2 = no.
static HOST_NATIVE_16BIT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Records whether the host device supports native 16-bit shader operations.
pub fn set_host_native_16bit(on: bool) {
    HOST_NATIVE_16BIT.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host device reported native 16-bit shader ops support.
pub fn host_native_16bit() -> bool {
    HOST_NATIVE_16BIT.load(std::sync::atomic::Ordering::Relaxed) == 1
}

pub fn host_native_16bit_refused() -> bool {
    HOST_NATIVE_16BIT.load(std::sync::atomic::Ordering::Relaxed) == 2
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether the host GPU is NVIDIA's; see [`set_host_nvidia`].
static HOST_NVIDIA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the host GPU is AMD's; see [`set_host_amd`].
static HOST_AMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records whether the host GPU is AMD's (`VendorId == 0x1002`).
pub fn set_host_amd(amd: bool) {
    HOST_AMD.store(amd, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host GPU is AMD's ([`set_host_amd`]).
pub fn host_is_amd() -> bool {
    HOST_AMD.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the host GPU is NVIDIA's: its graphics stages add `USER_ZERO` to user-data rows (#2811).
pub fn set_host_nvidia(nvidia: bool) {
    HOST_NVIDIA.store(nvidia, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host GPU is NVIDIA's ([`set_host_nvidia`]).
pub fn host_nvidia() -> bool {
    HOST_NVIDIA.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

pub fn host_max_wave() -> u32 {
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn host_uses_wave32() -> bool {
    host_max_wave() == 32
}

thread_local! {
    static CS_BANK0_OVERRIDE: std::cell::Cell<Option<CsBank0>> = const { std::cell::Cell::new(None) };
}

pub fn cs_bank0_override() -> Option<CsBank0> {
    CS_BANK0_OVERRIDE.get()
}

/// The compute-only `space3`/`space2` stack and the single compute root as bank 0 runs them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsBank0 {
    s23: bool,
    single_root: bool,
}

impl CsBank0 {
    /// Bank 0 takes the single compute root only together with the rest of the stack.
    pub const fn resolve(single_bank: bool, single_root: bool) -> Self {
        Self { s23: single_bank, single_root: single_bank && single_root }
    }

    pub const fn s23(self) -> bool {
        self.s23
    }

    pub const fn single_root(self) -> bool {
        self.single_root
    }
}

static CS_BANK0: std::sync::OnceLock<CsBank0> = std::sync::OnceLock::new();

/// Settles what bank 0 runs, before the first translation; the first call stands.
pub fn set_cs_bank0(bank0: CsBank0) -> CsBank0 {
    *CS_BANK0.get_or_init(|| bank0)
}

/// What bank 0 runs ([`set_cs_bank0`]), nothing of it until that is settled.
pub fn cs_bank0() -> CsBank0 {
    CS_BANK0_OVERRIDE.get().or_else(|| CS_BANK0.get().copied()).unwrap_or_default()
}

/// Temporarily overrides [`cs_bank0`] on the current thread.
pub fn with_cs_bank0<R>(bank0: CsBank0, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<CsBank0>);
    impl Drop for Guard {
        fn drop(&mut self) {
            CS_BANK0_OVERRIDE.set(self.0);
        }
    }
    let _guard = Guard(CS_BANK0_OVERRIDE.replace(Some(bank0)));
    f()
}

pub static HOST_BLACKWELL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// An unknown adapter must not opt into architecture-specific scheduling.
pub fn set_host_blackwell(available: bool) {
    HOST_BLACKWELL.store(available, std::sync::atomic::Ordering::Relaxed);
}

pub fn host_blackwell() -> bool {
    HOST_BLACKWELL.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host is an NVIDIA card on Windows' own D3D12 (set when the host device is made, before any
/// program is translated): [`tiled_shadows_mode`]'s default.
static HOST_NVIDIA_WINDOWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Called by the GPU layer when its device is made.
pub fn set_host_nvidia_windows(on: bool) {
    HOST_NVIDIA_WINDOWS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn host_nvidia_windows() -> bool {
    HOST_NVIDIA_WINDOWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Native Blackwell wave32 profile for capped views and measured schedules.
/// Part of the shader cache key even when the general W4 pass is off.
pub fn native_blackwell_wave32() -> bool {
    host_blackwell() && host_nvidia_windows() && host_uses_wave32()
}
