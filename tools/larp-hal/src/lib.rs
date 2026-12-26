//! Standalone `native_vi_hal.dll` for Project Native-VI (Wave 6E).
//!
//! Exports all 49 rehosted Xbox DLL symbols required by `Native-VI.exe` / `Native-VI-baketls.exe`,
//! plus (under default feature `detours`) all 30 Step 1+2 `nvi_sga_*` baked detours and the
//! `nvi_on_clwb_range` / `nvi_clwb_publish` CLWB hook, plus standalone PC implementations for
//! `XSystemGetDeviceType`, `XSystemGetAnalyticsInfo`, and `XMemVirtualAlloc`/`XMemAlloc`/`XMemFree`.

pub mod abi;
pub mod bink;
#[cfg(nvi_boot_cells)]
pub mod boot;
#[cfg(nvi_extra)]
pub mod extra;
#[cfg(feature = "full-sga157")]
pub mod direct;
pub mod dispatch;
pub mod exports;
pub mod hc;
pub mod pc_fallback;
mod typed;

#[cfg(test)]
mod tests {
    use super::abi::{
        E_INVALIDARG, E_NOTIMPL, FFX_API_RETURN_NO_PROVIDER, HAL_SLOT_COUNT, HResult, HalVtable,
        NVI_HAL_ABI_VERSION, S_OK, XMemWorkingSetStatistics,
        XSYSTEM_DEVICE_TYPE_XBOX_SCARLETT_ANACONDA, XSystemAnalyticsInfo,
    };
    use super::dispatch::{
        EXPORT_NAMES, Slot, nvi_hal_abi_version, nvi_hal_export_count, nvi_hal_export_name,
        nvi_hal_is_backend_registered, nvi_hal_register_backend, nvi_hal_reset_telemetry,
        nvi_hal_set_stub_log_callback, nvi_hal_stub_hit_count, nvi_hal_total_call_count,
    };
    use super::exports;
    use core::ffi::{CStr, c_char, c_void};
    use core::ptr;
    use std::sync::Mutex;
    #[cfg(all(feature = "detours", not(feature = "full-sga157")))]
    use std::sync::atomic::AtomicI32;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn abi_struct_layouts_and_counts_match_spec() {
        assert_eq!(nvi_hal_abi_version(), NVI_HAL_ABI_VERSION);
        assert_eq!(nvi_hal_export_count() as usize, HAL_SLOT_COUNT);
        assert_eq!(core::mem::size_of::<XSystemAnalyticsInfo>(), 144);
        assert_eq!(core::mem::size_of::<XMemWorkingSetStatistics>(), 80);
        // Header (8 bytes) + 82 pointer-sized Option<fn> slots = 8 + 82*8 = 664 bytes on x86-64.
        assert_eq!(
            core::mem::size_of::<HalVtable>(),
            8 + HAL_SLOT_COUNT * core::mem::size_of::<usize>()
        );
        for (idx, expected) in EXPORT_NAMES.iter().enumerate() {
            let p = nvi_hal_export_name(idx as u32);
            assert!(!p.is_null());
            let name = unsafe { CStr::from_ptr(p) }.to_str().unwrap();
            assert_eq!(name, expected.to_str().unwrap());
        }
        assert!(nvi_hal_export_name(HAL_SLOT_COUNT as u32).is_null());
    }

    #[test]
    fn standalone_pc_fallbacks_work_without_registered_backend() {
        let _guard = TEST_LOCK.lock().unwrap();
        unsafe {
            assert_eq!(nvi_hal_register_backend(ptr::null()), S_OK);
            assert_eq!(nvi_hal_is_backend_registered(), 0);
            nvi_hal_reset_telemetry();

            assert_eq!(
                exports::XSystemGetDeviceType(),
                XSYSTEM_DEVICE_TYPE_XBOX_SCARLETT_ANACONDA
            );

            let mut info = XSystemAnalyticsInfo::default();
            let ret = exports::XSystemGetAnalyticsInfo(&mut info);
            assert_eq!(ret, &mut info as *mut XSystemAnalyticsInfo);
            assert_eq!(info.os.major, 10);
            assert_eq!(info.os.build, 26100);
            assert!(info.family.starts_with(b"Xbox\0"));
            assert!(info.form.starts_with(b"Xbox Series X\0"));

            // XMemVirtualAlloc -> write -> read -> XMemFree
            let mem = exports::XMemVirtualAlloc(ptr::null_mut(), 8192, 0x3000, 0, 0x04);
            assert!(!mem.is_null());
            let slice = core::slice::from_raw_parts_mut(mem.cast::<u8>(), 8192);
            slice[0] = 0xAA;
            slice[8191] = 0x55;
            assert_eq!(slice[0], 0xAA);
            assert_eq!(slice[8191], 0x55);
            exports::XMemFree(mem, 0);

            // XMemAlloc / XMemAllocDefault / XMemFreeDefault
            let blk = exports::XMemAlloc(4096, 0);
            assert!(!blk.is_null());
            *blk.cast::<u64>() = 0xDEAD_BEEF_CAFE_BABEu64;
            assert_eq!(*blk.cast::<u64>(), 0xDEAD_BEEF_CAFE_BABEu64);
            exports::XMemFreeDefault(blk, 0);

            // XMemGetWorkingSetStatistics + XMemIsToolsMemAvailable + XMemTransferMemory
            assert_eq!(exports::XMemIsToolsMemAvailable(), 0);
            let mut ws = XMemWorkingSetStatistics::default();
            assert_eq!(exports::XMemGetWorkingSetStatistics(0, &mut ws), 1);
            assert!(ws.title_limit > ws.gpu_optimal_limit);
            assert_eq!(exports::XMemTransferMemory(0, 0), 1);
            assert_eq!(exports::XMemTransferMemory(0, 4 * 1024 * 1024), 1);

            // Backed PC primitives must not increment stub-hit counters.
            assert_eq!(nvi_hal_stub_hit_count(Slot::XMemVirtualAlloc as u32), 0);
            assert_eq!(nvi_hal_total_call_count(Slot::XMemVirtualAlloc as u32), 1);
        }
    }

    #[test]
    fn loader_allocations_keep_their_owner_after_backend_registration() {
        static BACKEND_FREES: AtomicU32 = AtomicU32::new(0);

        unsafe extern "system" fn alloc(_: usize, _: u64) -> *mut c_void {
            Box::into_raw(Box::new(0_u8)).cast()
        }
        unsafe extern "system" fn free(address: *mut c_void, _: u64) {
            BACKEND_FREES.fetch_add(1, Ordering::Relaxed);
            unsafe { drop(Box::from_raw(address.cast::<u8>())) };
        }

        let _guard = TEST_LOCK.lock().unwrap();
        let backend = HalVtable {
            xmem_alloc: Some(alloc),
            xmem_free: Some(free),
            xmem_free_default: Some(free),
            ..HalVtable::default()
        };
        unsafe {
            assert_eq!(nvi_hal_register_backend(ptr::null()), S_OK);
            nvi_hal_reset_telemetry();
            let early = exports::XMemAlloc(23, 0);
            let early_default = exports::XMemAllocDefault(19, 0);
            assert!(!early.is_null() && !early_default.is_null());
            assert_eq!(early as usize % 4096, 0);
            early.cast::<u8>().write(7);
            assert_eq!(nvi_hal_register_backend(&backend), S_OK);
            assert_eq!(early.cast::<u8>().read(), 7);
            exports::XMemFree(early, 0);
            exports::XMemFreeDefault(early_default, 0);
            assert_eq!(BACKEND_FREES.load(Ordering::Relaxed), 0);
            assert_eq!(nvi_hal_stub_hit_count(Slot::XMemAlloc as u32), 0);
            assert_eq!(nvi_hal_stub_hit_count(Slot::XMemFree as u32), 0);
            exports::XMemFree(exports::XMemAlloc(1, 0), 0);
            assert_eq!(BACKEND_FREES.load(Ordering::Relaxed), 1);
            assert_eq!(nvi_hal_register_backend(ptr::null()), S_OK);
        }
    }

    static LOG_CB_HITS: AtomicU64 = AtomicU64::new(0);
    unsafe extern "system" fn test_log_cb(name: *const c_char, _hit_count: u64) {
        if !name.is_null() {
            LOG_CB_HITS.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn unbacked_stubs_record_telemetry_and_return_deterministic_codes() {
        let _guard = TEST_LOCK.lock().unwrap();
        LOG_CB_HITS.store(0, Ordering::Relaxed);
        unsafe {
            assert_eq!(nvi_hal_register_backend(ptr::null()), S_OK);
            nvi_hal_reset_telemetry();
            nvi_hal_set_stub_log_callback(Some(test_log_cb));

            assert_eq!(exports::GameInputCreate(ptr::null_mut()), E_NOTIMPL);
            assert_eq!(
                exports::D3D12XboxCreateDevice(
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                E_NOTIMPL
            );
            assert_eq!(
                exports::ffxCreateContext(ptr::null_mut(), ptr::null_mut(), ptr::null()),
                FFX_API_RETURN_NO_PROVIDER
            );
            let dummy_this = 0x1234_5678usize as *mut c_void;
            assert_eq!(
                exports::nvi_bvh_ctor(dummy_this, ptr::null_mut(), 1),
                dummy_this
            );
            assert_eq!(
                exports::nvi_bvh_rehydrate_batched_2x(
                    dummy_this,
                    ptr::null_mut(),
                    4,
                    ptr::null(),
                    ptr::null()
                ),
                E_NOTIMPL
            );

            assert_eq!(nvi_hal_stub_hit_count(Slot::GameInputCreate as u32), 1);
            assert_eq!(
                nvi_hal_stub_hit_count(Slot::D3D12XboxCreateDevice as u32),
                1
            );
            assert_eq!(nvi_hal_stub_hit_count(Slot::FfxCreateContext as u32), 1);
            assert_eq!(nvi_hal_stub_hit_count(Slot::BvhCtor as u32), 1);
            assert_eq!(
                nvi_hal_stub_hit_count(Slot::BvhRehydrateBatched2X as u32),
                1
            );
            assert_eq!(LOG_CB_HITS.load(Ordering::Relaxed), 5);

            nvi_hal_set_stub_log_callback(None);
        }
    }

    static CAPTURED_GAMEINPUT_OUT: AtomicU64 = AtomicU64::new(0);
    static CAPTURED_BVH_CPU: AtomicU64 = AtomicU64::new(0);
    static CAPTURED_BVH_COUNT: AtomicU32 = AtomicU32::new(0);
    #[cfg(all(feature = "detours", not(feature = "full-sga157")))]
    static CAPTURED_DRAW_BASE_VERTEX: AtomicI32 = AtomicI32::new(0);
    #[cfg(all(feature = "detours", not(feature = "full-sga157")))]
    static CAPTURED_CLWB_SUM: AtomicU64 = AtomicU64::new(0);

    unsafe extern "system" fn mock_game_input_create(out: *mut *mut c_void) -> HResult {
        CAPTURED_GAMEINPUT_OUT.store(out as usize as u64, Ordering::Relaxed);
        if !out.is_null() {
            unsafe { *out = 0xCAFE_1234usize as *mut c_void };
        }
        0x1337
    }

    unsafe extern "system" fn mock_bvh_rehydrate(
        _this: *mut c_void,
        _list: *mut c_void,
        count: u32,
        _descs: *const c_void,
        cpu: *const u64,
    ) -> HResult {
        CAPTURED_BVH_COUNT.store(count, Ordering::Relaxed);
        CAPTURED_BVH_CPU.store(cpu as usize as u64, Ordering::Relaxed);
        0x2468
    }

    #[cfg(all(feature = "detours", not(feature = "full-sga157")))]
    unsafe extern "system" fn mock_sga_draw_indexed(
        _ctx: *mut u8,
        _index_count: u32,
        _instance_count: u32,
        _start_index: u32,
        base_vertex: i32,
    ) {
        CAPTURED_DRAW_BASE_VERTEX.store(base_vertex, Ordering::Relaxed);
    }

    #[cfg(all(feature = "detours", not(feature = "full-sga157")))]
    unsafe extern "system" fn mock_clwb(base: u64, limit: u64) {
        CAPTURED_CLWB_SUM.fetch_add(limit.wrapping_sub(base), Ordering::Relaxed);
    }

    #[test]
    fn register_backend_hot_swaps_and_validates_abi_version() {
        let _guard = TEST_LOCK.lock().unwrap();
        unsafe {
            assert_eq!(nvi_hal_register_backend(ptr::null()), S_OK);
            nvi_hal_reset_telemetry();

            // Reject invalid ABI version and undersized struct without changing state.
            let mut bad_ver = HalVtable::zeroed();
            bad_ver.abi_version = 999;
            assert_eq!(nvi_hal_register_backend(&bad_ver), E_INVALIDARG);
            assert_eq!(nvi_hal_is_backend_registered(), 0);

            let mut bad_sz = HalVtable::zeroed();
            bad_sz.struct_size = 16;
            assert_eq!(nvi_hal_register_backend(&bad_sz), E_INVALIDARG);
            assert_eq!(nvi_hal_is_backend_registered(), 0);

            // Install partial vtable and verify exact 5-arg ABI forwarding + fallback preservation.
            let mut vt = HalVtable::zeroed();
            vt.game_input_create = Some(mock_game_input_create);
            vt.bvh_rehydrate_batched_2x = Some(mock_bvh_rehydrate);
            #[cfg(all(feature = "detours", not(feature = "full-sga157")))]
            {
                vt.sga_draw_indexed_248ce00 = Some(mock_sga_draw_indexed);
                vt.on_clwb_range = Some(mock_clwb);
            }
            assert_eq!(nvi_hal_register_backend(&vt), S_OK);
            assert_eq!(nvi_hal_is_backend_registered(), 1);

            let mut gi_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(exports::GameInputCreate(&mut gi_ptr), 0x1337);
            assert_eq!(gi_ptr as usize, 0xCAFE_1234);
            assert_eq!(
                CAPTURED_GAMEINPUT_OUT.load(Ordering::Relaxed),
                (&mut gi_ptr as *mut *mut c_void) as usize as u64
            );

            let cpu_va = 0x0000_7FFF_1234_5678usize as *const u64;
            assert_eq!(
                exports::nvi_bvh_rehydrate_batched_2x(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    17,
                    ptr::null(),
                    cpu_va
                ),
                0x2468
            );
            assert_eq!(CAPTURED_BVH_COUNT.load(Ordering::Relaxed), 17);
            assert_eq!(CAPTURED_BVH_CPU.load(Ordering::Relaxed), cpu_va as u64);

            #[cfg(all(feature = "detours", not(feature = "full-sga157")))]
            {
                CAPTURED_DRAW_BASE_VERTEX.store(0, Ordering::Relaxed);
                exports::nvi_sga_draw_indexed_248ce00(ptr::null_mut(), 300, 4, 12, -77);
                assert_eq!(CAPTURED_DRAW_BASE_VERTEX.load(Ordering::Relaxed), -77);

                CAPTURED_CLWB_SUM.store(0, Ordering::Relaxed);
                exports::nvi_on_clwb_range(0x1000, 0x1400);
                exports::nvi_clwb_publish(0x2000, 0x2200);
                assert_eq!(CAPTURED_CLWB_SUM.load(Ordering::Relaxed), 0x600);
            }

            // Unspecified XSystem slot still uses built-in PC implementation.
            assert_eq!(
                exports::XSystemGetDeviceType(),
                XSYSTEM_DEVICE_TYPE_XBOX_SCARLETT_ANACONDA
            );

            // Unregister reverts cleanly to stubs.
            assert_eq!(nvi_hal_register_backend(ptr::null()), S_OK);
            assert_eq!(nvi_hal_is_backend_registered(), 0);
            assert_eq!(exports::GameInputCreate(ptr::null_mut()), E_NOTIMPL);
        }
    }

    #[test]
    fn def_files_cover_every_expected_export_and_ordinal_one() {
        let base_def = include_str!("../def/native_vi_hal_base.def");
        let full_def = include_str!("../def/native_vi_hal_legacy_detours.def");

        assert!(base_def.contains("GameInputCreate @1"));
        assert!(full_def.contains("GameInputCreate @1"));
        assert!(full_def.contains("nvi_on_clwb_range"));
        assert!(full_def.contains("nvi_clwb_publish"));

        for (i, name) in EXPORT_NAMES.iter().enumerate() {
            let s = name.to_str().unwrap();
            assert!(
                full_def.contains(s),
                "full .def missing slot {i} export {s}"
            );
            if i < 51 {
                assert!(
                    base_def.contains(s),
                    "base .def missing slot {i} export {s}"
                );
            }
        }
    }
}
