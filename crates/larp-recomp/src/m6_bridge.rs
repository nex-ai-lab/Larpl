//! Binds the three M6 manifest tables to the optional Native VI HAL ABI v2.
#![cfg(any(windows, test))]

use std::ffi::c_void;

// A callback may panic inside a nested non-unwinding Win64 host call.
// catch_unwind at the outer boundary is too late in that case (and in
// panic=abort builds). Report at the panic hook, before the ABI abort.
thread_local! {
    static SEED_FAILURE: std::cell::Cell<Option<String>> = const { std::cell::Cell::new(None) };
    static CURRENT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn report(index: usize, reason: impl std::fmt::Display) {
    use std::io::Write;
    let (rva, handler) = MANIFEST_ORDER[index];
    {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(
            stderr,
            "M6 FATAL slot={index} rva={rva:#x} handler={handler} reason={reason}"
        );
        let _ = stderr.flush();
    }
    tracing::error!(index, rva = format_args!("{rva:#x}"), handler, %reason, "M6 FATAL");
}

#[cfg(any(windows, test))]
fn install_diagnostics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if let Some(index) = CURRENT.try_with(|c| c.replace(None)).ok().flatten() {
                report(index, info);
            }
            previous(info);
        }));
    });
}

#[inline]
pub(crate) fn entry<T>(index: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static ENTERED: AtomicU32 = AtomicU32::new(0);
    let outer = CURRENT.replace(Some(index));
    let bit = 1 << index;
    if ENTERED.load(Relaxed) & bit == 0 && ENTERED.fetch_or(bit, Relaxed) & bit == 0 {
        let (rva, handler) = MANIFEST_ORDER[index];
        tracing::info!(
            index,
            rva = format_args!("{rva:#x}"),
            handler,
            "M6 first entry"
        );
    }
    // Only the enabled HAL table enters these functions. Windows Instant
    // uses QPC. Keep sub-microsecond calls until the final conversion.
    let start = std::time::Instant::now();
    let result = f();
    SLOTS[index].record(start.elapsed().as_nanos() as u64);
    CURRENT.set(outer);
    result
}

#[repr(align(64))]
#[derive(Default)]
struct Slot {
    calls: std::sync::atomic::AtomicU64,
    total_ns: std::sync::atomic::AtomicU64,
    max_ns: std::sync::atomic::AtomicU64,
}

static SLOTS: std::sync::LazyLock<[Slot; 22]> = std::sync::LazyLock::new(Default::default);
static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

impl Slot {
    fn record(&self, ns: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.calls.fetch_add(1, Relaxed);
        self.total_ns.fetch_add(ns, Relaxed);
        if ns > self.max_ns.load(Relaxed) {
            self.max_ns.fetch_max(ns, Relaxed);
        }
    }
}

pub fn timing_summary() -> String {
    render(
        &SLOTS,
        START.get().map_or(0., |t| t.elapsed().as_secs_f64()),
    )
}

fn render(slots: &[Slot; 22], seconds: f64) -> String {
    use std::{fmt::Write, sync::atomic::Ordering::Relaxed};
    let mut rows = std::array::from_fn::<_, 22, _>(|i| {
        let s = &slots[i];
        (
            i,
            s.calls.load(Relaxed),
            s.total_ns.load(Relaxed),
            s.max_ns.load(Relaxed),
        )
    });
    rows.sort_by_key(|row| std::cmp::Reverse(row.2));
    let mut table =
        format!("elapsed_s={seconds:.3} inclusive\nslot rva handler calls total_us max_us ms/s");
    for (i, calls, total, max) in rows {
        if calls != 0 {
            let (rva, path) = MANIFEST_ORDER[i];
            let name = path.rsplit("::").next().unwrap_or(path);
            let rate = total as f64 / 1e6 / seconds.max(1e-9);
            let _ = write!(
                table,
                "\n{i:2} {rva:x} {name} {calls} {:.3} {:.3} {rate:.3}",
                total as f64 / 1e3,
                max as f64 / 1e3
            );
        }
    }
    table
}

#[test]
fn m6_slot_totals_rank_and_keep_sub_microsecond_calls() {
    let slots = <[Slot; 22]>::default();
    slots[1].record(500);
    slots[1].record(600);
    slots[6].record(8_000_000);
    let rows = render(&slots, 2.);
    assert_eq!(rows.lines().count(), 4);
    assert!(
        rows.lines()
            .nth(2)
            .unwrap()
            .contains("6 501ea20 m6_escaped_rmw_501ea20 1 8000.000 8000.000 4.000")
    );
    assert!(rows.contains("1 1f50b0 m6_ring_rmw_1f50b0 2 1.100 0.600"));
}

/// Keep the selected member's error while the caller releases partial locks.
#[cold]
pub fn seed_failure(detail: String) -> u8 {
    SEED_FAILURE.set(Some(detail));
    0
}

#[cold]
pub(crate) fn fatal(reason: impl std::fmt::Display) -> ! {
    if let Some(index) = CURRENT.replace(None) {
        if let Some(detail) = SEED_FAILURE.take() {
            report(index, format_args!("{reason} {detail}"));
        } else {
            report(index, reason);
        }
    } else {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "M6 FATAL outside callback: {reason}");
        let _ = std::io::stderr().flush();
        tracing::error!(%reason, "M6 FATAL outside callback");
    }
    std::process::abort()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallError {
    InvalidBase,
    AlreadyInstalled,
    UnsupportedAbi(u32),
    Rejected(i32),
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Binding {
    pub title_rva: u32,
    pub continuation_rva: u32,
    pub entry: *const c_void,
}

#[repr(C)]
pub struct Registration {
    pub abi_version: u32,
    pub struct_size: u32,
    pub count: usize,
    pub slots: *const Binding,
}

const ABI: u32 = 2;
const _: () = {
    assert!(size_of::<Binding>() == 16);
    assert!(size_of::<Registration>() == 24);
};

macro_rules! manifest_order {
    ($($rva:literal => $path:path),+ $(,)?) => {
        #[cfg(windows)]
        fn bindings() -> &'static [Binding] {
            &[$(Binding { title_rva: $rva, continuation_rva: 0, entry: $path as *const c_void }),+]
        }

        const MANIFEST_ORDER: &[(u32, &str)] = &[$(($rva, stringify!($path))),+];
    };
}

// The order is the concatenation of the three manifest arrays, including
// interior relays and closes. No row requests an original continuation.
manifest_order! {
    0xff9680 => crate::m6_ring_rmw::m6_ring_rmw_ff9680,
    0x1f50b0 => crate::m6_ring_rmw::m6_ring_rmw_1f50b0,
    0x2bc4b30 => crate::m6_ring_rmw::m6_ring_rmw_2bc4b30,
    0x1f48c0 => crate::m6_ring_rmw::m6_ring_rmw_1f48c0,
    0x1cc900 => crate::m6_escaped_rmw::m6_escaped_rmw_1cc900,
    0x1ccd50 => crate::m6_escaped_rmw::m6_escaped_rmw_1ccd50,
    0x501ea20 => crate::m6_escaped_rmw::m6_escaped_rmw_501ea20,
    0x527ace0 => crate::m6_escaped_rmw::m6_escaped_rmw_527ace0,
    0x3dc0a0 => crate::m6_readbacks::native::m6_volume_3dc0a0,
    0x3dc0bf => crate::m6_readbacks::native::m6_volume_copy_1f4c70,
    0x3dc0cf => crate::m6_readbacks::native::m6_volume_close_1f4c78,
    0x51aab0 => crate::m6_readbacks::native::m6_read_51aab0,
    0x51aac7 => crate::m6_readbacks::native::m6_rows_3a08719,
    0x51aade => crate::m6_readbacks::native::m6_snapshot_13a0dbd,
    0x51aaf2 => crate::m6_readbacks::native::m6_clear_15d673c,
    0xb9705f => crate::m6_readbacks::native::m6_result_b9705f,
    0xb97080 => crate::m6_readbacks::native::m6_close_b97080,
    0x15db7f0 => crate::m6_readbacks::native::m6_destroy_format_15db7f0,
    0x1f79b60 => crate::m6_readbacks::native::m6_seed_1f79b60,
    0x33657f0 => crate::m6_readbacks::native::m6_vfx_33657f0,
    0x43a4ba0 => crate::m6_readbacks::native::m6_format_43a4ba0,
    0x5f0b800 => crate::m6_readbacks::native::m6_end_format_5f0b800,
}

#[cfg(windows)]
mod native {
    use super::*;
    use crate::{
        m6_escaped_rmw,
        m6_readbacks::{self, ReadbackHost},
        m6_ring_rmw::{self, NativeRingHost, ReadbackSite},
    };
    use std::sync::OnceLock;

    type Copy = unsafe extern "win64" fn(ReadbackSite, usize, *mut u8, usize) -> u8;
    type Close = unsafe extern "win64" fn(ReadbackSite, usize);

    static DISPATCH: OnceLock<(Copy, Close)> = OnceLock::new();

    unsafe extern "win64" fn copy(
        site: ReadbackSite,
        token: usize,
        dst: *mut u8,
        len: usize,
    ) -> u8 {
        // For CachedVolume, M6.1 passed owner+0x138 as token. M6.2 retained
        // the exact record and expects the destination first.
        unsafe {
            match site {
                ReadbackSite::CachedVolume => {
                    m6_readbacks::native::m6_volume_copy_1f4c70(dst, token, len)
                }
                ReadbackSite::DispatchResults => (DISPATCH.get().unwrap().0)(site, token, dst, len),
            }
        }
    }

    unsafe extern "win64" fn close(site: ReadbackSite, token: usize) {
        unsafe {
            match site {
                ReadbackSite::CachedVolume => m6_readbacks::native::m6_volume_close_1f4c78(token),
                ReadbackSite::DispatchResults => (DISPATCH.get().unwrap().1)(site, token),
            }
        }
    }

    pub struct Hosts {
        pub ring: NativeRingHost,
        pub escaped: m6_escaped_rmw::Host,
        pub readbacks: &'static dyn ReadbackHost,
    }

    /// Install all hosts and return process-lifetime table rows. The host
    /// factory is skipped entirely with the feature off.
    ///
    /// # Safety
    /// All three hosts must uphold their install contracts for the same
    /// image. Call once before publishing the HAL table or entering the title.
    pub unsafe fn install_and_table(
        enabled: bool,
        make_hosts: impl FnOnce() -> Result<Hosts, InstallError>,
    ) -> Result<Option<&'static [Binding]>, InstallError> {
        when_enabled(enabled, || {
            install_diagnostics();
            let Hosts {
                mut ring,
                escaped,
                readbacks,
            } = make_hosts()?;
            if ring.title_base == 0 || ring.title_base != escaped.title_base {
                return Err(InstallError::InvalidBase);
            }
            DISPATCH
                .set((ring.copy_completed, ring.close_readback))
                .map_err(|_| InstallError::AlreadyInstalled)?;
            ring.copy_completed = copy;
            ring.close_readback = close;
            // No entry is published to HAL until every installation succeeds.
            if unsafe { !m6_readbacks::native::install(ring.title_base, readbacks) } {
                return Err(InstallError::AlreadyInstalled);
            }
            unsafe { m6_ring_rmw::install(ring) }.map_err(|_| InstallError::AlreadyInstalled)?;
            unsafe { m6_escaped_rmw::install(escaped) }
                .map_err(|_| InstallError::AlreadyInstalled)?;
            START.get_or_init(std::time::Instant::now);
            Ok(bindings())
        })
        .transpose()
    }

    /// # Safety
    /// These callbacks must be the version and registration exports from the
    /// pinned HAL module. Table entries must remain callable for process life.
    pub unsafe fn register(
        version: unsafe extern "system" fn() -> u32,
        publish: unsafe extern "system" fn(*const Registration) -> i32,
        table: &'static [Binding],
    ) -> Result<(), InstallError> {
        let version = unsafe { version() };
        if version != ABI {
            return Err(InstallError::UnsupportedAbi(version));
        }
        let registration = Registration {
            abi_version: ABI,
            struct_size: size_of::<Registration>() as u32,
            count: table.len(),
            slots: table.as_ptr(),
        };
        match unsafe { publish(&registration) } {
            0 => Ok(()),
            status => Err(InstallError::Rejected(status)),
        }
    }
    #[cfg(test)]
    #[test]
    fn sends_the_complete_v2_registration() {
        unsafe extern "system" fn version() -> u32 {
            ABI
        }
        unsafe extern "system" fn publish(reg: *const Registration) -> i32 {
            let reg = unsafe { &*reg };
            let table = bindings();
            if reg.abi_version == ABI
                && reg.struct_size == 24
                && reg.count == table.len()
                && unsafe { std::slice::from_raw_parts(reg.slots, reg.count) }
                    .iter()
                    .zip(table)
                    .all(|(a, b)| {
                        a.title_rva == b.title_rva
                            && a.continuation_rva == b.continuation_rva
                            && !a.entry.is_null()
                            && a.entry == b.entry
                    })
            {
                0
            } else {
                -1
            }
        }
        unsafe extern "system" fn bad_version() -> u32 {
            1
        }
        unsafe extern "system" fn reject(_: *const Registration) -> i32 {
            -1
        }
        assert_eq!(unsafe { register(version, publish, bindings()) }, Ok(()));
        assert_eq!(
            unsafe { register(bad_version, publish, bindings()) },
            Err(InstallError::UnsupportedAbi(1))
        );
        assert_eq!(
            unsafe { register(version, reject, bindings()) },
            Err(InstallError::Rejected(-1))
        );
    }
}

#[cfg(windows)]
pub use native::*;

fn when_enabled<T>(enabled: bool, install: impl FnOnce() -> T) -> Option<T> {
    enabled.then(install)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m6_nested_calls_restore_the_outer_diagnostic_site() {
        install_diagnostics();
        entry(3, || {
            entry(9, || assert_eq!(CURRENT.get(), Some(9)));
            assert_eq!(CURRENT.get(), Some(3));
        });
        assert_eq!(CURRENT.get(), None);
    }

    #[test]
    #[ignore = "subprocess-only check of fatal stderr before abort"]
    fn m6_fatal_stderr_fixture() {
        install_diagnostics();
        entry(1, || fatal("forced staging failure"));
    }

    #[test]
    #[ignore = "subprocess-only check of seed refusal before abort"]
    fn m6_seed_stderr_fixture() {
        install_diagnostics();
        entry(1, || {
            seed_failure("ring_addr=0x123 buf_addr=0x456 no_backing".into());
            fatal("ring boundary MissingCpuSeed")
        });
    }

    #[test]
    #[ignore = "subprocess-only check of panic stderr before ABI abort"]
    fn m6_panic_stderr_fixture() {
        install_diagnostics();
        unsafe extern "win64" fn nested() {
            panic!("forced nested host panic");
        }
        entry(13, || unsafe { nested() });
    }

    #[test]
    fn off_path_skips_the_host_factory_and_registration() {
        assert_eq!(when_enabled(false, || panic!("installed while disabled")), None::<()>);
        assert_eq!(when_enabled(true, || 42), Some(42));
    }

    #[test]
    fn binding_order_matches_each_manifest() {
        let manifest = [
            include_str!("../manifests/m6_1_ring_rmw_detours.json"),
            include_str!("../manifests/m6_1b_escaped_rmw_detours.json"),
            include_str!("../manifests/m6_2_readbacks_detours.json"),
        ];
        let entries: Vec<_> = manifest
            .into_iter()
            .flat_map(|text| {
                text.split("\"hal_export_name\":")
                    .skip(1)
                    .map(|entry| entry.trim_start().split('"').nth(1).unwrap())
            })
            .collect();
        assert_eq!(MANIFEST_ORDER.len(), entries.len());
        for ((_, path), export) in MANIFEST_ORDER.iter().zip(entries) {
            assert_eq!(path.rsplit("::").next(), Some(export));
        }
    }
}
