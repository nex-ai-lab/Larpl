//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Set `<FLAG>=0` / `<FLAG>=off` or `<FLAG>=1` / `<FLAG>=on` to override
//! the defaults for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    if let Some(&on) = cell.get() {
        return on;
    }
    env_bool_init(cell, var, label)
}

#[cold]
#[inline(never)]
fn env_bool_init(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

pub(crate) fn flag_on_default_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        v != "0"
            && !v.eq_ignore_ascii_case("off")
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("no")
    })
}

/// Resolves a boolean env flag whose default depends on the host environment
/// (e.g., native Windows vs Wine/Proton). When `default_on` is true, unset
/// defaults ON and `0`/`off`/`false`/`no` disable; when `default_on` is false,
/// unset defaults OFF and `1`/`on`/`true`/`yes` enable.
pub(crate) fn flag_on_with_default(value: Option<&str>, default_on: bool) -> bool {
    if default_on {
        flag_on_default_on(value)
    } else {
        value.is_some_and(|v| {
            let v = v.trim();
            v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
        })
    }
}

/// Whether a default-OFF opt-in flag is explicitly enabled (`1`/`on`/`true`/`yes`).
fn flag_on_default_off(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| {
            v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
        })
}

pub(crate) const PRECISE_COPY_WAIT: &str = "LARP_PRECISE_COPY_WAIT";
pub(crate) const FAST_VALUE_WATCH: &str = "LARP_FAST_VALUE_WATCH";
pub(crate) const INLINE_GFX_PIECES: &str = "LARP_INLINE_GFX_PIECES";
pub(crate) const PLANE_MAIN_HEAP: &str = "LARP_PLANE_MAIN_HEAP";
pub(crate) const BIND_PLAN: &str = "LARP_BIND_PLAN";
pub(crate) const DESC_BATCH_32: &str = "LARP_DESC_BATCH_32";
pub(crate) const CONST_RAW_SRV_CACHE: &str = "LARP_CONST_RAW_SRV_CACHE";
pub(crate) const PLACED_WORDS_FAST: &str = "LARP_PLACED_WORDS_FAST";
pub(crate) const RT_NVAPI_NATIVE: &str = "LARP_RT_NVAPI_NATIVE";
pub(crate) const RT_NVAPI_ELIDE_COPIES: &str = "LARP_RT_NVAPI_ELIDE_COPIES";
pub(crate) const PLACED_BUFFER_FAST: &str = "LARP_PLACED_BUFFER_FAST";
pub(crate) const BATCH_REMAKE: &str = "LARP_BATCH_REMAKE";
pub(crate) const CARD_SUBHEAPS: &str = "LARP_CARD_SUBHEAPS";
pub(crate) const DXCACHE_PROBE: &str = "LARP_DXCACHE_PROBE";
pub(crate) const OWNED_SLAB: &str = "LARP_OWNED_SLAB";
pub(crate) const OWNED_SLAB_BUDGET: &str = "LARP_OWNED_SLAB_BUDGET";
pub(crate) const BARRIERS_SORTED_RT: &str = "LARP_BARRIERS_SORTED_RT";
pub(crate) const ASYNC_RESIDENT: &str = "LARP_ASYNC_RESIDENT";
pub(crate) const REBAR_UPLOADED: &str = "LARP_REBAR_UPLOADED";

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::RefCell<Vec<(&'static str, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn with_forced<R>(var: &'static str, on: bool, f: impl FnOnce() -> R) -> R {
    struct Unforce(&'static str);
    impl Drop for Unforce {
        fn drop(&mut self) {
            FORCED.with_borrow_mut(|forced| {
                if let Some(at) = forced.iter().rposition(|(name, _)| *name == self.0) {
                    forced.remove(at);
                }
            });
        }
    }
    FORCED.with_borrow_mut(|forced| forced.push((var, on)));
    let _unforce = Unforce(var);
    f()
}

#[cfg(test)]
fn forced_flag(var: &str) -> Option<bool> {
    FORCED
        .try_with(|forced| {
            forced
                .borrow()
                .iter()
                .rev()
                .find(|(name, _)| *name == var)
                .map(|&(_, on)| on)
        })
        .ok()
        .flatten()
}

#[inline]
pub(crate) fn env_bool_default_on(cell: &OnceLock<bool>, var: &'static str, label: &str) -> bool {
    #[cfg(test)]
    if let Some(on) = forced_flag(var) {
        return on;
    }
    if let Some(&on) = cell.get() {
        return on;
    }
    env_bool_default_on_init(cell, var, label)
}

#[cold]
#[inline(never)]
fn env_bool_default_on_init(cell: &OnceLock<bool>, var: &'static str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on_default_on(std::env::var(var).ok().as_deref());
        tracing::info!(on, "perf: {label} ({var}, default on)");
        on
    })
}

#[inline]
pub(crate) fn env_bool_default_off(cell: &OnceLock<bool>, var: &'static str, label: &str) -> bool {
    #[cfg(test)]
    if let Some(on) = forced_flag(var) {
        return on;
    }
    if let Some(&on) = cell.get() {
        return on;
    }
    env_bool_default_off_init(cell, var, label)
}

#[cold]
#[inline(never)]
fn env_bool_default_off_init(cell: &OnceLock<bool>, var: &'static str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on_default_off(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var}, default off)");
        on
    })
}

#[inline]
pub(crate) fn env_bool_default_if(
    cell: &OnceLock<bool>,
    var: &'static str,
    default_on: bool,
    label: &str,
) -> bool {
    #[cfg(test)]
    if let Some(on) = forced_flag(var) {
        return on;
    }
    if let Some(&on) = cell.get() {
        return on;
    }
    env_bool_default_if_init(cell, var, default_on, label)
}

#[cold]
#[inline(never)]
fn env_bool_default_if_init(
    cell: &OnceLock<bool>,
    var: &'static str,
    default_on: bool,
    label: &str,
) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on_with_default(std::env::var(var).ok().as_deref(), default_on);
        let default_note = if default_on { "default on" } else { "default off on wine" };
        tracing::info!(on, "perf: {label} ({var}, {default_note})");
        on
    })
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

pub(crate) fn host_bounded_reap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, "LARP_HOST_BOUNDED_REAP", "bounded completion reaping")
}

pub(crate) fn host_offlock_prep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_HOST_OFFLOCK_PREP",
        "immutable submission planning before the host lock",
    )
}

pub(crate) fn submit_phase_clocks_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_SUBMIT_PHASE_CLOCKS", "host submit phase timings")
}

/// Order submitted queue fence producers on the GPU while the relay publishes them.
pub(crate) fn native_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_NATIVE_FENCE_WAIT", "GPU ordering for queue fence waits")
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_bufobj_dirty_upload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_BUFOBJ_DIRTY_UPLOAD",
        "write-watch partial dirty-page uploads for buffer objects",
    )
}

#[inline]
pub(crate) fn heap_pass_claim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_HEAP_PASS_CLAIM",
        "atomic heap-pass frame claim before HEAP_PICKS lock (#5664)",
    )
}

#[inline]
pub(crate) fn wddm_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_WDDM_BATCH",
        "batch graphics prelude lists into ExecuteCommandLists (Loom C63)",
    )
}

#[inline]
pub(crate) fn upload_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_UPLOAD_POOL",
        "per-bucket pooled upload arenas (Loom C60)",
    )
}

#[inline]
pub(crate) fn rt_live_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_RT_LIVE_CACHE",
        "cached GPU_UPLOAD LiveBuffer for RT bottom-level tables (Wave 15G-57)",
    )
}

#[inline]
pub(crate) fn rt_parallel_blas() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_RT_PARALLEL_BLAS",
        "parallel BLAS/TLAS batches & deferred RT barriers (Loom C50A/C66/C67A)",
    )
}

#[inline]
pub(crate) fn store_provenance() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_STORE_PROVENANCE",
        "shader store provenance for UAV tracking",
    )
}

#[inline]
pub(crate) fn deep_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_DEEP_BARRIERS",
        "narrowed Enhanced Barriers sync/access scopes (Loom C51/C67B)",
    )
}

#[inline]
pub(crate) fn copy_batch_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_COPY_BATCH_BARRIERS",
        "collapsed copy-after batch barriers (Loom C56)",
    )
}

#[inline]
pub(crate) fn smart_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_SMART_SPLIT",
        "resolution-aware indirect split & clamp elision (Loom C53)",
    )
}

#[inline]
pub(crate) fn rt_fast_read() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_RT_FAST_READ",
        "VEH-protected in-place reads for RT build descriptors & packed indices",
    )
}

#[inline]
pub(crate) fn rt_transient_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_RT_TRANSIENT_POOL",
        "pooled transient UAV buffers for RT instances, decodes & scratch",
    )
}

#[inline]
pub(crate) fn rt_live_chunked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_RT_LIVE_CHUNKED",
        "incremental 4 MiB bucketed RT Live BLAS snapshot table",
    )
}

#[inline]
pub(crate) fn barriers_sorted_rt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        BARRIERS_SORTED_RT,
        "sorted/coalesced O(M log K) RT range overlap tracking",
    )
}

/// Replace the global `WHOLE` mutex in `draw::update_heap_buffers` with per-`Shadow`
/// lock-free `AtomicU64` CAS frame claim (`LARP_WHOLE_ATOMIC`, default OFF).
#[inline]
pub(crate) fn whole_atomic() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_WHOLE_ATOMIC",
        "per-shadow atomic whole-frame claim (drop global WHOLE mutex)",
    )
}

/// 1-descent `shadow::holding_entry` + lazy `until` + uninitialized spare-capacity
/// title read buffers (`LARP_SHADOW_FAST_LOOKUP`, default OFF).
#[inline]
pub(crate) fn shadow_fast_lookup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_SHADOW_FAST_LOOKUP",
        "1-descent shadow BTree lookup and zero-fill-free title reads",
    )
}

/// Bounded `yield_now()` (`SwitchToThread`) stage before 1 ms sleep in
/// `descriptor::read_record` (`LARP_DESC_READ_YIELD`, default ON).
#[inline]
pub(crate) fn desc_read_yield() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_DESC_READ_YIELD",
        "short yield_now backoff before 1 ms sleep in descriptor::read_record",
    )
}

/// Move the 5-second frame-meter report onto a dedicated background thread so
/// `Present` never waits on DXGI memory queries, shadow locks, or stderr flush
/// (`LARP_ASYNC_METER`, default OFF).
#[inline]
pub(crate) fn async_meter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_ASYNC_METER",
        "async 5-second frame-meter writer thread",
    )
}

/// Pass live DLSS/upscaler internal render dimensions (e.g. `1920x1088`) to
/// `LARP_SMART_SPLIT` instead of swapchain output dimensions (`3840x2160`)
/// (`LARP_FIX_BOUND_SPLIT_RENDER_RES`, default OFF).
#[inline]
pub(crate) fn fix_bound_split_render_res() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_FIX_BOUND_SPLIT_RENDER_RES",
        "use live DLSS internal render resolution for LARP_SMART_SPLIT",
    )
}

/// Wait on the copy queue only up to the copies a submission names, and carry
/// copy waits transitively across inter-queue fences (`LARP_PRECISE_COPY_WAIT`, default OFF).
#[inline]
pub(crate) fn precise_copy_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        PRECISE_COPY_WAIT,
        "a host queue waits for the copy queue only up to the copies it names",
    )
}

/// Spin-poll the memory value a queue stands at for up to 250 us before
/// falling back to 100 us sleeps (`LARP_FAST_VALUE_WATCH`, default OFF).
#[inline]
pub(crate) fn fast_value_watch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        FAST_VALUE_WATCH,
        "spin-poll the memory value a queue stands at before sleeping",
    )
}

/// Record pieces' uploads inline on the graphics queue instead of the copy
/// queue for graphics submissions (`LARP_INLINE_GFX_PIECES`, default OFF).
#[inline]
pub(crate) fn inline_gfx_pieces() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        INLINE_GFX_PIECES,
        "pieces' copies on the graphics queue instead of the copy queue",
    )
}

/// Draw depth-plane passes from a submission-guarded 256-slot ring carved out
/// of the bound view heap instead of swapping descriptor heaps
/// (`LARP_PLANE_MAIN_HEAP`, default ON).
#[inline]
pub(crate) fn plane_main_heap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(
        &ON,
        PLANE_MAIN_HEAP,
        "depth plane pass views in the bound view heap",
    )
}

/// Logs startup state of opt-in Crown CPU hot-path switches once per process.
pub(crate) fn log_crown_cpu_flags() {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        let _ = whole_atomic();
        let _ = shadow_fast_lookup();
        let _ = desc_read_yield();
        let _ = async_meter();
        let _ = fix_bound_split_render_res();
        let _ = precise_copy_wait();
        let _ = fast_value_watch();
        let _ = inline_gfx_pieces();
        let _ = plane_main_heap();
        let card_times = crate::cardzones::times();
        tracing::info!(
            card_times,
            "perf: inline AtomicU8 cardzones::times initialized (LARP_CARD_TIMES)"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }

    #[test]
    fn default_off_flags_require_explicit_enable() {
        use super::flag_on_default_off;
        assert!(!flag_on_default_off(None));
        for off in ["", "0", "off", "false", "no", "maybe"] {
            assert!(!flag_on_default_off(Some(OsStr::new(off))), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", "true", "YES"] {
            assert!(flag_on_default_off(Some(OsStr::new(on))), "{on:?}");
        }
        if std::env::var_os(super::PRECISE_COPY_WAIT).is_none() {
            assert!(!super::precise_copy_wait());
        }
        if std::env::var_os(super::FAST_VALUE_WATCH).is_none() {
            assert!(!super::fast_value_watch());
        }
        if std::env::var_os(super::INLINE_GFX_PIECES).is_none() {
            assert!(!super::inline_gfx_pieces());
        }
    }

    #[test]
    fn host_submit_flags_use_the_default_off_parser() {
        for (var, enabled) in [
            (
                "LARP_SUBMIT_PHASE_CLOCKS",
                super::submit_phase_clocks_enabled as fn() -> bool,
            ),
            ("LARP_HOST_OFFLOCK_PREP", super::host_offlock_prep),
            ("LARP_STORE_PROVENANCE", super::store_provenance),
            ("LARP_HEAP_PASS_CLAIM", super::heap_pass_claim),
            ("LARP_DEEP_BARRIERS", super::deep_barriers),
            ("LARP_COPY_BATCH_BARRIERS", super::copy_batch_barriers),
            ("LARP_SMART_SPLIT", super::smart_split),
            (super::PLACED_BUFFER_FAST, super::placed_buffer_fast),
            (super::OWNED_SLAB_BUDGET, super::owned_slab_budget),
        ] {
            let raw = std::env::var_os(var);
            assert_eq!(enabled(), super::flag_on_default_off(raw.as_deref()), "{var}");
        }
    }

    #[test]
    fn default_on_flags_allow_explicit_disable() {
        use super::flag_on_default_on;
        assert!(flag_on_default_on(None));
        for off in ["0", " OFF ", "\tFaLsE\n", "No"] {
            assert!(!flag_on_default_on(Some(off)), "{off:?}");
        }
        for on in ["1", "on", "TRUE", "yes", "", "maybe"] {
            assert!(flag_on_default_on(Some(on)), "{on:?}");
        }
        if std::env::var_os(super::PLANE_MAIN_HEAP).is_none() {
            assert!(super::plane_main_heap());
        }
        super::with_forced(super::PLANE_MAIN_HEAP, false, || assert!(!super::plane_main_heap()));
    }

    #[test]
    fn default_on_work_reducers_use_the_default_on_parser_and_can_be_switched_off() {
        for (var, enabled) in [
            (super::BATCH_REMAKE, super::batch_remake as fn() -> bool),
            (super::BIND_PLAN, super::bind_plan),
            (super::DESC_BATCH_32, super::desc_batch_32),
            (super::CONST_RAW_SRV_CACHE, super::const_raw_srv_cache),
            (super::PLACED_WORDS_FAST, super::placed_words_fast),
            (super::CARD_SUBHEAPS, super::card_subheaps),
            (super::DXCACHE_PROBE, super::dxcache_probe),
            (super::OWNED_SLAB, super::owned_slab),
        ] {
            let raw = std::env::var(var).ok();
            assert_eq!(enabled(), super::flag_on_default_on(raw.as_deref()), "{var}");
            super::with_forced(var, false, || assert!(!enabled(), "{var}"));
        }
    }

    #[test]
    fn fast_heap_tables_uses_the_default_on_parser() {
        let raw = std::env::var("LARP_FAST_HEAP_TABLES").ok();
        assert_eq!(
            super::fast_heap_tables(),
            super::flag_on_default_on(raw.as_deref())
        );
    }

    #[test]
    fn rt_nvapi_flags_default_by_wine_and_honor_overrides() {
        let default_on = !crate::host::on_wine();
        for (var, getter) in [
            (super::RT_NVAPI_NATIVE, super::rt_nvapi_native as fn() -> bool),
            (super::RT_NVAPI_ELIDE_COPIES, super::rt_nvapi_elide_copies as fn() -> bool),
        ] {
            let raw = std::env::var(var).ok();
            assert_eq!(getter(), super::flag_on_with_default(raw.as_deref(), default_on), "{var}");
            if raw.is_none() {
                assert_eq!(getter(), default_on, "{var} default mismatch (on_wine={})", !default_on);
            }
            super::with_forced(var, false, || assert!(!getter(), "{var} forced off"));
            super::with_forced(var, true, || assert!(getter(), "{var} forced on"));
        }

        // Pure parser matrix: Wine/Proton (default_on=false) defaults OFF and honors explicit =1.
        for unset_or_off in [None, Some(""), Some("  "), Some("0"), Some("off"), Some("FALSE"), Some("no"), Some("auto")] {
            assert!(!super::flag_on_with_default(unset_or_off, false), "wine {unset_or_off:?}");
        }
        for explicit_on in ["1", " 1 ", "on", "ON", "true", "True", "yes"] {
            assert!(super::flag_on_with_default(Some(explicit_on), false), "wine override {explicit_on}");
        }
        // Native Windows (default_on=true) defaults ON and honors explicit =0.
        for unset_or_on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes")] {
            assert!(super::flag_on_with_default(unset_or_on, true), "native {unset_or_on:?}");
        }
        for explicit_off in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert!(!super::flag_on_with_default(Some(explicit_off), true), "native override {explicit_off}");
        }
    }

    #[test]
    fn rt_nvapi_flags_honor_explicit_env_override_under_wine() {
        const CHILD: &str = "LARP_TEST_RT_NVAPI_WINE_CHILD";
        match std::env::var(CHILD).ok().as_deref() {
            Some("unset") => {
                let expect = !crate::host::on_wine();
                assert_eq!(super::rt_nvapi_native(), expect);
                assert_eq!(super::rt_nvapi_elide_copies(), expect);
            }
            Some("on") => {
                assert!(super::rt_nvapi_native());
                assert!(super::rt_nvapi_elide_copies());
            }
            Some("off") => {
                assert!(!super::rt_nvapi_native());
                assert!(!super::rt_nvapi_elide_copies());
            }
            _ => {
                let exe = std::env::current_exe().unwrap();
                for (mode, envs) in [
                    ("unset", vec![]),
                    ("on", vec![(super::RT_NVAPI_NATIVE, "1"), (super::RT_NVAPI_ELIDE_COPIES, "1")]),
                    ("off", vec![(super::RT_NVAPI_NATIVE, "0"), (super::RT_NVAPI_ELIDE_COPIES, "0")]),
                ] {
                    let mut cmd = std::process::Command::new(&exe);
                    cmd.args(["--exact", "perf_flags::tests::rt_nvapi_flags_honor_explicit_env_override_under_wine"])
                        .env(CHILD, mode)
                        .env_remove(super::RT_NVAPI_NATIVE)
                        .env_remove(super::RT_NVAPI_ELIDE_COPIES);
                    for (k, v) in envs {
                        cmd.env(k, v);
                    }
                    let out = cmd.output().unwrap();
                    assert!(
                        out.status.success(),
                        "mode={mode}: {} {}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
            }
        }
    }

    #[test]
    fn pack4_subrender_flags_default_on_and_honor_opt_out() {
        for (var, getter) in [
            (super::BIND_PLAN, super::bind_plan as fn() -> bool),
            (super::DESC_BATCH_32, super::desc_batch_32 as fn() -> bool),
            (super::CONST_RAW_SRV_CACHE, super::const_raw_srv_cache as fn() -> bool),
            (super::PLACED_WORDS_FAST, super::placed_words_fast as fn() -> bool),
        ] {
            let raw = std::env::var(var).ok();
            assert_eq!(getter(), super::flag_on_default_on(raw.as_deref()), "{var}");
            if raw.is_none() {
                assert!(getter(), "{var} must default ON when unset");
            }
            super::with_forced(var, false, || assert!(!getter(), "{var} forced off"));
            super::with_forced(var, true, || assert!(getter(), "{var} forced on"));
        }
    }

    #[test]
    fn sorted_rt_barriers_and_async_resident_default_off_and_honor_opt_in() {
        for (var, getter) in [
            (super::BARRIERS_SORTED_RT, super::barriers_sorted_rt as fn() -> bool),
            (super::ASYNC_RESIDENT, super::async_resident),
        ] {
            let raw = std::env::var_os(var);
            assert_eq!(getter(), super::flag_on_default_off(raw.as_deref()), "{var}");
            if raw.is_none() {
                assert!(!getter(), "{var} must default OFF when unset");
            }
            super::with_forced(var, true, || assert!(getter(), "{var} forced on"));
            super::with_forced(var, false, || assert!(!getter(), "{var} forced off"));
            let entry = super::snapshot()
                .into_iter()
                .find(|e| e.name == var)
                .unwrap_or_else(|| panic!("{var} missing from perf_flag_entries"));
            assert!(!entry.default_on, "{var} PerfFlagEntry.default_on");
        }
    }

    #[test]
    fn rebar_uploaded_defaults_off_and_honors_opt_in() {
        let var = super::REBAR_UPLOADED;
        let raw = std::env::var_os(var);
        assert_eq!(super::rebar_uploaded(), super::flag_on_default_off(raw.as_deref()));
        if raw.is_none() {
            assert!(!super::rebar_uploaded(), "{var} must default OFF when unset");
        }
        for on in ["1", "on", "TRUE", " yes "] {
            assert!(super::flag_on_default_off(Some(std::ffi::OsStr::new(on))), "{on:?}");
        }
        for off in ["", "0", "off", "false"] {
            assert!(!super::flag_on_default_off(Some(std::ffi::OsStr::new(off))), "{off:?}");
        }
        super::with_forced(var, true, || assert!(super::rebar_uploaded()));
        super::with_forced(var, false, || assert!(!super::rebar_uploaded()));
        let entry = super::snapshot()
            .into_iter()
            .find(|e| e.name == var)
            .unwrap_or_else(|| panic!("{var} missing from perf_flag_entries"));
        assert!(!entry.default_on, "{var} PerfFlagEntry.default_on");
    }

    #[test]
    fn forced_flags_are_scoped_to_the_closure_and_nest() {
        let outside = super::fast_value_watch();
        super::with_forced(super::FAST_VALUE_WATCH, true, || {
            assert!(super::fast_value_watch());
            super::with_forced(super::FAST_VALUE_WATCH, false, || assert!(!super::fast_value_watch()));
            assert!(super::fast_value_watch());
        });
        assert_eq!(super::fast_value_watch(), outside);
    }
}

#[inline]
pub(crate) fn ecl_coalesce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_ECL_COALESCE", "append independent DIRECT preludes in place")
}

#[inline]
pub(crate) fn sendprep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_SENDPREP", "split large late submissions into closed groups")
}

#[inline]
pub(crate) fn submit_post_offload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_SUBMIT_POST_OFFLOAD", "return completed submit allocator leases off-thread")
}

#[inline]
pub(crate) fn submit_spare_prefill() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_SUBMIT_SPARE_PREFILL", "prefill one texture upload arena")
}

/// Pooled mip-read staging buffers (`crate::mips`, `LARP_MIPS_READ_POOL`, default on):
/// reuses power-of-two blocks up to 128 MiB outside the handles' lock.
#[inline]
pub(crate) fn mips_read_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_MIPS_READ_POOL", "pooled mip read buffers")
}

/// Narrowed D3D12MA TLSF worst-case search (`d3d12ma/D3D12MemAlloc.cpp`,
/// `LARP_TEXHEAP_FAST_SEARCH`, default on): skips empty and too-small free lists.
#[inline]
pub(crate) fn texheap_fast_search() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_TEXHEAP_FAST_SEARCH", "placed textures' heap search narrowed")
}

/// Read-only committed title textures created not resident and paged by the
/// paging queue (`crate::residency`, `LARP_ASYNC_RESIDENT`).
#[inline]
pub(crate) fn async_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, ASYNC_RESIDENT, "asynchronous residency of new read-only textures")
}

#[inline]
pub(crate) fn bind_plan() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, BIND_PLAN, "bind from hoisted stage plan metadata")

}

#[inline]
pub(crate) fn desc_batch_32() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, DESC_BATCH_32, "batched 32-slot descriptor record reads")
}

#[inline]
pub(crate) fn const_raw_srv_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, CONST_RAW_SRV_CACHE, "per-list constant raw SRV dedup cache")
}

#[inline]
pub(crate) fn placed_words_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, PLACED_WORDS_FAST, "single-hash placed view record words")
}

/// Native NVAPI op98 RT triangle-vertex fetch (`LARP_RT_NVAPI_NATIVE`, default ON on
/// native Windows, default OFF under Wine/Proton; auto-gated in `nvapi::qualify_rt_positions`
/// on native NVIDIA D3D12 + RT + 0-ULP probe).
#[inline]
pub(crate) fn rt_nvapi_native() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_if(
        &ON,
        RT_NVAPI_NATIVE,
        !crate::host::on_wine(),
        "native NVAPI op98 RT triangle-vertex fetch",
    )
}

/// Elide BLAS triangle-position copies when NVAPI op98 is active and shader replacements are off
/// (`LARP_RT_NVAPI_ELIDE_COPIES`, default ON on native Windows, default OFF under Wine/Proton;
/// still requires active op98 + `LARP_SHADER_REPLACE=0`).
#[inline]
pub(crate) fn rt_nvapi_elide_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_if(
        &ON,
        RT_NVAPI_ELIDE_COPIES,
        !crate::host::on_wine(),
        "elide BLAS position copies under NVAPI op98",
    )
}

#[inline]
pub(crate) fn placed_buffer_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, PLACED_BUFFER_FAST, "zero-Arc placed buffer view writes")
}

#[inline]
pub(crate) fn batch_remake() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, BATCH_REMAKE, "batched texture slot remakes")
}

#[inline]
pub(crate) fn card_subheaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, CARD_SUBHEAPS, "stationary card subheaps on large cards")
}

pub(crate) fn dxcache_probe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, DXCACHE_PROBE, "driver shader cache compile probe")
}

#[inline]
pub(crate) fn owned_slab() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_on(&ON, OWNED_SLAB, "place small host copies in reusable heaps")
}

#[inline]
pub(crate) fn rebar_uploaded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, REBAR_UPLOADED, "direct GPU_UPLOAD first fills of small uploaded buffer objects")
}

#[inline]
pub(crate) fn owned_slab_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, OWNED_SLAB_BUDGET, "gate owned slab growth on the card budget")
}

/// Snapshot entry for `state/runtime_truth.json` describing every `perf_flags` toggle.
#[derive(Clone, Debug)]
pub(crate) struct PerfFlagEntry {
    pub(crate) name: &'static str,
    pub(crate) label: &'static str,
    pub(crate) default_on: bool,
    pub(crate) value: bool,
}

/// Evaluates all `perf_flags` switches without mutating any runtime state.
pub(crate) fn snapshot() -> Vec<PerfFlagEntry> {
    vec![
        PerfFlagEntry { name: "LARP_FAST_HEAP_TABLES", label: "fast heap table cache", default_on: true, value: fast_heap_tables() },
        PerfFlagEntry { name: "LARP_OPT_COPY_BATCH", label: "copy-upload batching & coalescing", default_on: true, value: opt_copy_batch() },
        PerfFlagEntry { name: "LARP_OPT_VIEW_MIRROR", label: "descriptor view mirror fast path", default_on: true, value: opt_view_mirror() },
        PerfFlagEntry { name: "LARP_OPT_LIST_REUSE", label: "command-list reset/recycle fast path", default_on: true, value: opt_list_reuse() },
        PerfFlagEntry { name: "LARP_OPT_RELEASE_HELD", label: "non-blocking release_held + bounded COM reaper", default_on: true, value: opt_release_held() },
        PerfFlagEntry { name: "LARP_HOST_BOUNDED_REAP", label: "bounded completion reaping", default_on: true, value: host_bounded_reap() },
        PerfFlagEntry { name: "LARP_HOST_OFFLOCK_PREP", label: "immutable submission planning before host lock", default_on: false, value: host_offlock_prep() },
        PerfFlagEntry { name: "LARP_SUBMIT_PHASE_CLOCKS", label: "host submit phase timings", default_on: false, value: submit_phase_clocks_enabled() },
        PerfFlagEntry { name: "LARP_NATIVE_FENCE_WAIT", label: "GPU ordering for queue fence waits", default_on: false, value: native_fence_wait() },
        PerfFlagEntry { name: "LARP_OPT_FENCE_WAIT", label: "title fence wait", default_on: false, value: opt_fence_wait() },
        PerfFlagEntry { name: "LARP_BUFOBJ_DIRTY_UPLOAD", label: "write-watch partial dirty-page uploads", default_on: true, value: opt_bufobj_dirty_upload() },
        PerfFlagEntry { name: "LARP_HEAP_PASS_CLAIM", label: "atomic heap-pass frame claim", default_on: false, value: heap_pass_claim() },
        PerfFlagEntry { name: "LARP_WDDM_BATCH", label: "batch graphics prelude lists", default_on: true, value: wddm_batch() },
        PerfFlagEntry { name: "LARP_UPLOAD_POOL", label: "per-bucket pooled upload arenas", default_on: true, value: upload_pool() },
        PerfFlagEntry { name: "LARP_RT_LIVE_CACHE", label: "cached GPU_UPLOAD LiveBuffer for RT", default_on: true, value: rt_live_cache() },
        PerfFlagEntry { name: "LARP_RT_PARALLEL_BLAS", label: "parallel BLAS/TLAS batches & deferred RT barriers", default_on: true, value: rt_parallel_blas() },
        PerfFlagEntry { name: "LARP_STORE_PROVENANCE", label: "shader store provenance for UAV tracking", default_on: false, value: store_provenance() },
        PerfFlagEntry { name: "LARP_DEEP_BARRIERS", label: "narrowed Enhanced Barriers sync/access scopes", default_on: false, value: deep_barriers() },
        PerfFlagEntry { name: "LARP_COPY_BATCH_BARRIERS", label: "collapsed copy-after batch barriers", default_on: false, value: copy_batch_barriers() },
        PerfFlagEntry { name: "LARP_SMART_SPLIT", label: "resolution-aware indirect split & clamp elision", default_on: false, value: smart_split() },
        PerfFlagEntry { name: "LARP_RT_FAST_READ", label: "VEH-protected in-place reads for RT descriptors", default_on: true, value: rt_fast_read() },
        PerfFlagEntry { name: "LARP_RT_TRANSIENT_POOL", label: "transient pool for RT scratch/instance buffers", default_on: true, value: rt_transient_pool() },
        PerfFlagEntry { name: "LARP_RT_LIVE_CHUNKED", label: "chunked RT live buffer uploads", default_on: true, value: rt_live_chunked() },
        PerfFlagEntry { name: "LARP_BARRIERS_SORTED_RT", label: "sorted RT barrier coalescing", default_on: false, value: barriers_sorted_rt() },
        PerfFlagEntry { name: "LARP_WHOLE_ATOMIC", label: "per-shadow atomic whole-frame claim", default_on: false, value: whole_atomic() },
        PerfFlagEntry { name: "LARP_SHADOW_FAST_LOOKUP", label: "1-descent shadow BTree lookup", default_on: false, value: shadow_fast_lookup() },
        PerfFlagEntry { name: "LARP_DESC_READ_YIELD", label: "short yield_now backoff before 1 ms sleep", default_on: true, value: desc_read_yield() },
        PerfFlagEntry { name: "LARP_ASYNC_METER", label: "async 5-second frame-meter writer thread", default_on: false, value: async_meter() },
        PerfFlagEntry { name: "LARP_FIX_BOUND_SPLIT_RENDER_RES", label: "live DLSS internal render res for smart_split", default_on: false, value: fix_bound_split_render_res() },
        PerfFlagEntry { name: PRECISE_COPY_WAIT, label: "precise copy queue wait", default_on: false, value: precise_copy_wait() },
        PerfFlagEntry { name: FAST_VALUE_WATCH, label: "spin-poll memory value watch", default_on: false, value: fast_value_watch() },
        PerfFlagEntry { name: INLINE_GFX_PIECES, label: "pieces copies on graphics queue", default_on: false, value: inline_gfx_pieces() },
        PerfFlagEntry { name: PLANE_MAIN_HEAP, label: "depth plane pass views in bound view heap", default_on: true, value: plane_main_heap() },
        PerfFlagEntry { name: "LARP_ECL_COALESCE", label: "ExecuteCommandLists coalescing", default_on: false, value: ecl_coalesce() },
        PerfFlagEntry { name: "LARP_SENDPREP", label: "send-prep fast path", default_on: false, value: sendprep() },
        PerfFlagEntry { name: "LARP_SUBMIT_POST_OFFLOAD", label: "submit post offload", default_on: false, value: submit_post_offload() },
        PerfFlagEntry { name: "LARP_SUBMIT_SPARE_PREFILL", label: "submit spare prefill", default_on: false, value: submit_spare_prefill() },
        PerfFlagEntry { name: "LARP_MIPS_READ_POOL", label: "mips read pool", default_on: true, value: mips_read_pool() },
        PerfFlagEntry { name: "LARP_TEXHEAP_FAST_SEARCH", label: "texheap fast search", default_on: true, value: texheap_fast_search() },
        PerfFlagEntry { name: "LARP_ASYNC_RESIDENT", label: "async MakeResident", default_on: false, value: async_resident() },
        PerfFlagEntry { name: BIND_PLAN, label: "bind from hoisted stage plan metadata", default_on: true, value: bind_plan() },
        PerfFlagEntry { name: DESC_BATCH_32, label: "batched 32-slot descriptor record reads", default_on: true, value: desc_batch_32() },
        PerfFlagEntry { name: CONST_RAW_SRV_CACHE, label: "per-list constant raw SRV dedup cache", default_on: true, value: const_raw_srv_cache() },
        PerfFlagEntry { name: PLACED_WORDS_FAST, label: "single-hash placed view record words", default_on: true, value: placed_words_fast() },
        PerfFlagEntry { name: RT_NVAPI_NATIVE, label: "native NVAPI op98 RT triangle-vertex fetch", default_on: !crate::host::on_wine(), value: rt_nvapi_native() },
        PerfFlagEntry { name: RT_NVAPI_ELIDE_COPIES, label: "elide BLAS position copies under NVAPI op98", default_on: !crate::host::on_wine(), value: rt_nvapi_elide_copies() },
        PerfFlagEntry { name: PLACED_BUFFER_FAST, label: "zero-Arc placed buffer view writes", default_on: false, value: placed_buffer_fast() },
        PerfFlagEntry { name: BATCH_REMAKE, label: "batched texture slot remakes", default_on: true, value: batch_remake() },
        PerfFlagEntry { name: CARD_SUBHEAPS, label: "stationary card subheaps on large cards", default_on: true, value: card_subheaps() },
        PerfFlagEntry { name: DXCACHE_PROBE, label: "driver shader cache compile probe", default_on: true, value: dxcache_probe() },
        PerfFlagEntry { name: OWNED_SLAB, label: "place small host copies in reusable heaps", default_on: true, value: owned_slab() },
        PerfFlagEntry { name: OWNED_SLAB_BUDGET, label: "gate owned slab growth on the card budget", default_on: false, value: owned_slab_budget() },
        PerfFlagEntry { name: REBAR_UPLOADED, label: "direct GPU_UPLOAD first fills of small uploaded buffer objects", default_on: false, value: rebar_uploaded() },
    ]
}

#[cfg(test)]
mod snapshot_tests {
    #[test]
    fn every_snapshot_default_matches_its_getter_default() {
        const CHILD: &str = "LARP_TEST_PERF_FLAG_DEFAULTS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "perf_flags::snapshot_tests::every_snapshot_default_matches_its_getter_default"]).env(CHILD, "1");
            for (name, _) in std::env::vars_os() {
                if name.to_str().is_some_and(|n| n.starts_with("LARP_")) {
                    child.env_remove(name);
                }
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "{} {}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        let wrong: Vec<String> = super::snapshot()
            .into_iter()
            .filter(|e| e.value != e.default_on)
            .map(|e| format!("{} default_on={} getter={}", e.name, e.default_on, e.value))
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
