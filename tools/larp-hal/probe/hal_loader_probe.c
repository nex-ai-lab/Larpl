#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "native_vi_hal.h"

/* --- Function pointer types for HAL control API --- */
typedef uint32_t (__stdcall *FnAbiVersion)(void);
typedef int32_t  (__stdcall *FnRegisterBackend)(const NviHalVtable *);
typedef int32_t  (__stdcall *FnIsBackendRegistered)(void);
typedef uint32_t (__stdcall *FnExportCount)(void);
typedef const char *(__stdcall *FnExportName)(uint32_t);
typedef uint64_t (__stdcall *FnStubHitCount)(uint32_t);
typedef uint64_t (__stdcall *FnTotalCallCount)(uint32_t);
typedef void     (__stdcall *FnResetTelemetry)(void);
typedef void     (__stdcall *FnSetStubLogCallback)(NviStubLogCallback);

/* --- All 49 base Xbox rehosted symbols --- */
static const char *BASE_49[49] = {
    "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
    "??1XboxBvhBuilder@@QEAA@XZ",
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
    "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
    "AcpHalAllocateShapeContexts",
    "AcpHalCreate",
    "AcpHalReleaseShapeContexts",
    "ApuAlloc",
    "ApuCreateHeap",
    "ApuFree",
    "ApuIsVirtualAddressValid",
    "ApuMapApuAddress",
    "ApuMapVirtualAddress",
    "D3D12ConfigureVirtualMemoryX",
    "D3D12SerializeVersionedRootSignature",
    "D3D12XboxCreateDevice",
    "DStorageGetFactory",
    "GameInputCreate",
    "XApuConnect",
    "XApuDequeueResult",
    "XApuDisconnect",
    "XApuEnqueueCommand",
    "XApuGetResultCount",
    "XDspActivate",
    "XDspConnectWithMaximumStreamLimit",
    "XDspDeactivate",
    "XDspDisconnect",
    "XDspSubmitCommand",
    "XGCreateTextureComputer",
    "XGSuggestSwizzleMode",
    "XMemAlloc",
    "XMemAllocDefault",
    "XMemAllocatePhysicalPages",
    "XMemFree",
    "XMemFreeDefault",
    "XMemFreePhysicalPages",
    "XMemGetWorkingSetStatistics",
    "XMemIsToolsMemAvailable",
    "XMemMapPhysicalPages",
    "XMemMapPhysicalPagesScatter",
    "XMemTransferMemory",
    "XMemVirtualAlloc",
    "ffxCreateContext",
    "ffxDestroyContext",
    "ffxDispatch",
    "ffxQuery",
};

/* --- All 30 Step 1+2 baked SGA detour symbols --- */
static const char *DETOURS_30[30] = {
    "nvi_sga_bind_draw_vertex_streams_33cc0",
    "nvi_sga_bind_shader_params_4da8bd0",
    "nvi_sga_clear_bound_slots_4da9ec0",
    "nvi_sga_copy_cbv_gated_4fd2bf0",
    "nvi_sga_copy_srv_gated_4fd2b50",
    "nvi_sga_copy_uav_gated_4fd2c60",
    "nvi_sga_dispatch_cmp_list_13e340",
    "nvi_sga_dispatch_gfx_list_56a20",
    "nvi_sga_dispatch_mesh_555e640",
    "nvi_sga_draw_bfa70",
    "nvi_sga_draw_indexed_248ce00",
    "nvi_sga_draw_indexed_single_274750",
    "nvi_sga_fill_cmp_tables_4eec8e0",
    "nvi_sga_fill_gfx_tables_4d9efd0",
    "nvi_sga_flush_cmp_state_cmp_list_248c6b0",
    "nvi_sga_flush_cmp_state_gfx_list_248c2a0",
    "nvi_sga_flush_gfx_root_args_32130",
    "nvi_sga_flush_gfx_state_32520",
    "nvi_sga_indirect_dispatch_cmp_heap_248cd20",
    "nvi_sga_indirect_dispatch_cmp_item_94360",
    "nvi_sga_indirect_dispatch_heap_248cbe0",
    "nvi_sga_indirect_dispatch_item_248ca90",
    "nvi_sga_indirect_draw_heap_248d1b0",
    "nvi_sga_indirect_draw_indexed_heap_248d500",
    "nvi_sga_indirect_draw_indexed_item_248d350",
    "nvi_sga_indirect_draw_item_248d000",
    "nvi_sga_indirect_mesh_heap_555e800",
    "nvi_sga_indirect_mesh_item_4e33e10",
    "nvi_sga_reapply_cached_state_575f0",
    "nvi_sga_set_cached_resource_248c140",
};

static const char *XBOX_DLLS[10] = {
    "xmem.dll",
    "d3d12_xs.dll",
    "XboxBvhBuilder.dll",
    "AcpHal.dll",
    "xapu.dll",
    "chad.dll",
    "xg_xs.dll",
    "XCRDAPI.dll",
    "GameInput.dll",
    "amd_fidelityfx_loader_xbox.dll",
};

static int is_xbox_dll(const char *name) {
    for (int i = 0; i < 10; i++) {
        if (_stricmp(name, XBOX_DLLS[i]) == 0) return 1;
    }
    return 0;
}

/* --- Stub telemetry capture + mock backend callbacks --- */
static uint64_t g_stub_cb_count = 0;
static char g_last_stub_name[256] = {0};

static void __stdcall on_stub_hit(const char *name, uint64_t hit_count) {
    (void)hit_count;
    g_stub_cb_count++;
    if (name) {
        strncpy(g_last_stub_name, name, sizeof(g_last_stub_name) - 1);
    }
}

static int g_gi_calls = 0;
static int32_t __stdcall mock_game_input_create(void **out) {
    g_gi_calls++;
    if (out) *out = (void *)(uintptr_t)0xCAFEBABE11223344ULL;
    return 0x0055AA11;
}

static uintptr_t g_d3d_adapter = 0, g_d3d_params = 0, g_d3d_iid = 0;
static int32_t __stdcall mock_d3d12_create(const void *a, const void *p, const void *iid, void **out) {
    g_d3d_adapter = (uintptr_t)a;
    g_d3d_params = (uintptr_t)p;
    g_d3d_iid = (uintptr_t)iid;
    if (out) *out = (void *)(uintptr_t)0xD3D12000D3D12000ULL;
    return 0x00123456;
}

static uintptr_t g_bvh_this = 0, g_bvh_list = 0, g_bvh_descs = 0, g_bvh_cpu = 0;
static uint32_t  g_bvh_count = 0;
static int32_t __stdcall mock_bvh_rehydrate(void *t, void *l, uint32_t c, const void *d, const uint64_t *cpu) {
    g_bvh_this = (uintptr_t)t;
    g_bvh_list = (uintptr_t)l;
    g_bvh_count = c;
    g_bvh_descs = (uintptr_t)d;
    g_bvh_cpu = (uintptr_t)cpu;
    return 0x00778899;
}

static uint32_t g_xmem_protect = 0;
static uint64_t g_xmem_flags = 0;
static void * __stdcall mock_xmem_valloc(void *base, size_t size, uint32_t kind, uint64_t flags, uint32_t protect) {
    (void)base; (void)size; (void)kind;
    g_xmem_flags = flags;
    g_xmem_protect = protect;
    return (void *)(uintptr_t)0x0000010000020000ULL;
}

static uintptr_t g_draw_ctx = 0;
static uint32_t  g_draw_idx = 0, g_draw_inst = 0, g_draw_start = 0;
static int32_t   g_draw_base_vtx = 0;
static void __stdcall mock_sga_draw_indexed(uint8_t *ctx, uint32_t idx, uint32_t inst, uint32_t start, int32_t base_vtx) {
    g_draw_ctx = (uintptr_t)ctx;
    g_draw_idx = idx;
    g_draw_inst = inst;
    g_draw_start = start;
    g_draw_base_vtx = base_vtx;
}

static uint64_t g_clwb_base = 0, g_clwb_limit = 0;
static int g_clwb_calls = 0;
static void __stdcall mock_clwb(uint64_t base, uint64_t limit) {
    g_clwb_base = base;
    g_clwb_limit = limit;
    g_clwb_calls++;
}

static int verify_suspended_process(const wchar_t *exe_name, int expect_nvid) {
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);

    SetLastError(0);
    BOOL ok = CreateProcessW(
        exe_name, NULL, NULL, NULL, FALSE,
        CREATE_SUSPENDED, NULL, NULL, &si, &pi
    );
    DWORD gle = GetLastError();
    if (!ok) {
        fprintf(stderr, "FAIL: CreateProcessW(%ls, CREATE_SUSPENDED) failed gle=%lu\n",
                exe_name, (unsigned long)gle);
        return 0;
    }

    CONTEXT ctx;
    ZeroMemory(&ctx, sizeof(ctx));
    ctx.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
    if (!GetThreadContext(pi.hThread, &ctx)) {
        fprintf(stderr, "FAIL: GetThreadContext(%ls) gle=%lu\n", exe_name, (unsigned long)GetLastError());
        TerminateProcess(pi.hProcess, 0);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 0;
    }

    /* On Win64 initial suspended thread, Rdx holds PEB address; PEB+0x10 is ImageBaseAddress. */
    uint64_t image_base = 0;
    SIZE_T nread = 0;
    if (!ReadProcessMemory(pi.hProcess, (LPCVOID)(uintptr_t)(ctx.Rdx + 0x10), &image_base, sizeof(image_base), &nread) || nread != 8 || image_base == 0) {
        fprintf(stderr, "FAIL: ReadProcessMemory(PEB.ImageBaseAddress) for %ls failed\n", exe_name);
        TerminateProcess(pi.hProcess, 0);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 0;
    }

    /* Read PE headers from remote suspended process to locate .nvi and optional .nvid sections */
    uint8_t hdr_buf[4096];
    if (!ReadProcessMemory(pi.hProcess, (LPCVOID)(uintptr_t)image_base, hdr_buf, sizeof(hdr_buf), &nread) || nread < 1024) {
        fprintf(stderr, "FAIL: ReadProcessMemory(PE headers) for %ls failed\n", exe_name);
        TerminateProcess(pi.hProcess, 0);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 0;
    }
    PIMAGE_DOS_HEADER dos = (PIMAGE_DOS_HEADER)hdr_buf;
    PIMAGE_NT_HEADERS64 nt = (PIMAGE_NT_HEADERS64)(hdr_buf + dos->e_lfanew);
    PIMAGE_SECTION_HEADER sec = IMAGE_FIRST_SECTION(nt);
    int nvi_ok = 0, nvid_ok = !expect_nvid;
    DWORD nvi_prot = 0, nvid_prot = 0;
    uint32_t nvi_rva = 0, nvid_rva = 0;
    for (WORD i = 0; i < nt->FileHeader.NumberOfSections; i++) {
        char sname[9] = {0};
        memcpy(sname, sec[i].Name, 8);
        if (strcmp(sname, ".nvi") == 0) {
            MEMORY_BASIC_INFORMATION mbi;
            if (VirtualQueryEx(pi.hProcess, (LPCVOID)(uintptr_t)(image_base + sec[i].VirtualAddress), &mbi, sizeof(mbi))) {
                nvi_rva = sec[i].VirtualAddress;
                nvi_prot = mbi.Protect;
                if (mbi.State == MEM_COMMIT && mbi.Protect == PAGE_EXECUTE_READ) nvi_ok = 1;
            }
        } else if (strcmp(sname, ".nvid") == 0) {
            MEMORY_BASIC_INFORMATION mbi;
            if (VirtualQueryEx(pi.hProcess, (LPCVOID)(uintptr_t)(image_base + sec[i].VirtualAddress), &mbi, sizeof(mbi))) {
                nvid_rva = sec[i].VirtualAddress;
                nvid_prot = mbi.Protect;
                if (mbi.State == MEM_COMMIT && (mbi.Protect == PAGE_READWRITE || mbi.Protect == PAGE_WRITECOPY)) nvid_ok = 1;
            }
        }
    }

    TerminateProcess(pi.hProcess, 0);
    WaitForSingleObject(pi.hProcess, 5000);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    printf("CREATE_PROCESS_SUSPENDED[%ls]: pid=%lu image_base=0x%016llX entry_rcx=0x%016llX rip=0x%016llX .nvi=(rva=0x%X prot=0x%lX ok=%d) .nvid=(rva=0x%X prot=0x%lX ok=%d)\n",
           exe_name, (unsigned long)pi.dwProcessId,
           (unsigned long long)image_base,
           (unsigned long long)ctx.Rcx,
           (unsigned long long)ctx.Rip,
           nvi_rva, (unsigned long)nvi_prot, nvi_ok,
           nvid_rva, (unsigned long)nvid_prot, nvid_ok);

    if (!nvi_ok || !nvid_ok) {
        fprintf(stderr, "FAIL: section protection check failed for %ls\n", exe_name);
        return 0;
    }
    return 1;
}

static int verify_loadlibrary_and_iat_walk(const wchar_t *exe_name, HMODULE h_hal, int expected_hal_imports) {
    SetLastError(0);
    HMODULE h_exe = LoadLibraryExW(exe_name, NULL, 0);
    DWORD gle = GetLastError();
    if (!h_exe) {
        fprintf(stderr, "FAIL: LoadLibraryExW(%ls, 0) failed gle=%lu\n", exe_name, (unsigned long)gle);
        return 0;
    }

    uint8_t *base = (uint8_t *)h_exe;
    PIMAGE_DOS_HEADER dos = (PIMAGE_DOS_HEADER)base;
    PIMAGE_NT_HEADERS64 nt = (PIMAGE_NT_HEADERS64)(base + dos->e_lfanew);
    DWORD imp_rva = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress;
    PIMAGE_IMPORT_DESCRIPTOR desc = (PIMAGE_IMPORT_DESCRIPTOR)(base + imp_rva);

    int xbox_dlls = 0;
    int hal_total = 0;
    int hal_resolved = 0;
    int total_descs = 0;
    for (; desc->Name != 0; desc++) {
        total_descs++;
        const char *dll_name = (const char *)(base + desc->Name);
        if (is_xbox_dll(dll_name)) {
            xbox_dlls++;
            fprintf(stderr, "FAIL: %ls still imports Xbox DLL %s\n", exe_name, dll_name);
        }
        if (_stricmp(dll_name, "larp_hal.dll") == 0) {
            DWORD oft_rva = desc->OriginalFirstThunk ? desc->OriginalFirstThunk : desc->FirstThunk;
            PIMAGE_THUNK_DATA64 thunk = (PIMAGE_THUNK_DATA64)(base + oft_rva);
            for (; thunk->u1.AddressOfData != 0; thunk++) {
                hal_total++;
                FARPROC fp = NULL;
                if (IMAGE_SNAP_BY_ORDINAL64(thunk->u1.Ordinal)) {
                    WORD ord = (WORD)IMAGE_ORDINAL64(thunk->u1.Ordinal);
                    fp = GetProcAddress(h_hal, MAKEINTRESOURCEA(ord));
                } else {
                    PIMAGE_IMPORT_BY_NAME ibn = (PIMAGE_IMPORT_BY_NAME)(base + thunk->u1.AddressOfData);
                    fp = GetProcAddress(h_hal, ibn->Name);
                }
                if (fp != NULL) {
                    hal_resolved++;
                } else {
                    fprintf(stderr, "FAIL: unresolved HAL import in %ls\n", exe_name);
                }
            }
        }
    }

    FreeLibrary(h_exe);

    printf("LOADLIBRARY_EX_IAT_WALK[%ls]: hmod=%p gle=%lu descs=%d xbox_dlls=%d hal_resolved=%d/%d\n",
           exe_name, (void *)h_exe, (unsigned long)gle, total_descs, xbox_dlls, hal_resolved, hal_total);

    if (xbox_dlls != 0 || hal_total != expected_hal_imports || hal_resolved != expected_hal_imports) {
        fprintf(stderr, "FAIL: IAT walk mismatch for %ls (expected %d)\n", exe_name, expected_hal_imports);
        return 0;
    }
    return 1;
}

int main(void) {
    printf("=== Wave 6E Real Windows NT Loader Proof ===\n");
    printf("ABI_CHECK: sizeof(NviHalVtable)=%zu expected=%zu\n",
           sizeof(NviHalVtable), (size_t)(8 + NVI_HAL_SLOT_COUNT * sizeof(void *)));
    if (sizeof(NviHalVtable) != 8 + NVI_HAL_SLOT_COUNT * sizeof(void *)) {
        fprintf(stderr, "FAIL: NviHalVtable size mismatch!\n");
        return 1;
    }

    /* 1. LoadLibraryW("larp_hal.dll") + resolve all 80+ exports */
    SetLastError(0);
    HMODULE h_hal = LoadLibraryW(L"larp_hal.dll");
    if (!h_hal) {
        fprintf(stderr, "FAIL: LoadLibraryW(larp_hal.dll) gle=%lu\n", (unsigned long)GetLastError());
        return 2;
    }
    printf("LOAD_HAL_DLL: hmod=%p gle=%lu\n", (void *)h_hal, (unsigned long)GetLastError());

    int base_ok = 0;
    for (int i = 0; i < 49; i++) {
        FARPROC p = GetProcAddress(h_hal, BASE_49[i]);
        if (!p) {
            fprintf(stderr, "FAIL: GetProcAddress(base %d: %s) returned NULL\n", i, BASE_49[i]);
            return 3;
        }
        base_ok++;
    }
    FARPROC p_gi_name = GetProcAddress(h_hal, "GameInputCreate");
    FARPROC p_gi_ord1 = GetProcAddress(h_hal, MAKEINTRESOURCEA(1));
    if (!p_gi_name || !p_gi_ord1 || p_gi_name != p_gi_ord1) {
        fprintf(stderr, "FAIL: GameInputCreate ordinal @1 mismatch: by_name=%p by_ord1=%p\n",
                (void *)p_gi_name, (void *)p_gi_ord1);
        return 4;
    }

    int detours_ok = 0;
    for (int i = 0; i < 30; i++) {
        FARPROC p = GetProcAddress(h_hal, DETOURS_30[i]);
        if (!p) {
            fprintf(stderr, "FAIL: GetProcAddress(detour %d: %s) returned NULL\n", i, DETOURS_30[i]);
            return 5;
        }
        detours_ok++;
    }
    FARPROC p_clwb_range = GetProcAddress(h_hal, "nvi_on_clwb_range");
    FARPROC p_clwb_pub   = GetProcAddress(h_hal, "nvi_clwb_publish");
    if (!p_clwb_range || !p_clwb_pub) {
        fprintf(stderr, "FAIL: CLWB exports missing: range=%p publish=%p\n",
                (void *)p_clwb_range, (void *)p_clwb_pub);
        return 6;
    }

    printf("EXPORT_RESOLUTION_PASS: base=%d/49 detours=%d/30 clwb_range=%p clwb_publish=%p GameInputCreate@1=%p (exact_match=1)\n",
           base_ok, detours_ok, (void *)p_clwb_range, (void *)p_clwb_pub, (void *)p_gi_ord1);

    /* 2. Standalone PC fallbacks + stub telemetry + live backend hot-swap */
    FnAbiVersion abi_ver = (FnAbiVersion)GetProcAddress(h_hal, "nvi_hal_abi_version");
    FnRegisterBackend reg_backend = (FnRegisterBackend)GetProcAddress(h_hal, "nvi_hal_register_backend");
    FnIsBackendRegistered is_reg = (FnIsBackendRegistered)GetProcAddress(h_hal, "nvi_hal_is_backend_registered");
    FnExportCount exp_cnt = (FnExportCount)GetProcAddress(h_hal, "nvi_hal_export_count");
    FnStubHitCount stub_hits = (FnStubHitCount)GetProcAddress(h_hal, "nvi_hal_stub_hit_count");
    FnResetTelemetry reset_tel = (FnResetTelemetry)GetProcAddress(h_hal, "nvi_hal_reset_telemetry");
    FnSetStubLogCallback set_log_cb = (FnSetStubLogCallback)GetProcAddress(h_hal, "nvi_hal_set_stub_log_callback");
    if (!abi_ver || !reg_backend || !is_reg || !exp_cnt || !stub_hits || !reset_tel || !set_log_cb) {
        fprintf(stderr, "FAIL: Missing HAL control ABI exports\n");
        return 7;
    }
    if (abi_ver() != NVI_HAL_ABI_VERSION || exp_cnt() != NVI_HAL_SLOT_COUNT) {
        fprintf(stderr, "FAIL: Control ABI version/count mismatch\n");
        return 8;
    }

    /* Standalone PC primitives */
    uint32_t (__stdcall *fn_dev_type)(void) = (uint32_t (__stdcall *)(void))GetProcAddress(h_hal, "XSystemGetDeviceType");
    NviXSystemAnalyticsInfo *(__stdcall *fn_analytics)(NviXSystemAnalyticsInfo *) =
        (NviXSystemAnalyticsInfo *(__stdcall *)(NviXSystemAnalyticsInfo *))GetProcAddress(h_hal, "XSystemGetAnalyticsInfo");
    void *(__stdcall *fn_valloc)(void *, size_t, uint32_t, uint64_t, uint32_t) =
        (void *(__stdcall *)(void *, size_t, uint32_t, uint64_t, uint32_t))GetProcAddress(h_hal, "XMemVirtualAlloc");
    void (__stdcall *fn_xfree)(void *, uint64_t) =
        (void (__stdcall *)(void *, uint64_t))GetProcAddress(h_hal, "XMemFree");
    int32_t (__stdcall *fn_ws)(uint32_t, NviXMemWorkingSetStatistics *) =
        (int32_t (__stdcall *)(uint32_t, NviXMemWorkingSetStatistics *))GetProcAddress(h_hal, "XMemGetWorkingSetStatistics");

    uint32_t dev_type = fn_dev_type();
    NviXSystemAnalyticsInfo ainfo;
    ZeroMemory(&ainfo, sizeof(ainfo));
    NviXSystemAnalyticsInfo *aret = fn_analytics(&ainfo);
    if (dev_type != NVI_XSYSTEM_DEVICE_TYPE_SCARLETT_ANACONDA || aret != &ainfo ||
        strcmp(ainfo.family, "Xbox") != 0 || strcmp(ainfo.form, "Xbox Series X") != 0) {
        fprintf(stderr, "FAIL: XSystem standalone PC fallback mismatch\n");
        return 9;
    }

    void *mem = fn_valloc(NULL, 65536, MEM_COMMIT | MEM_RESERVE, 0, PAGE_READWRITE);
    MEMORY_BASIC_INFORMATION mbi;
    ZeroMemory(&mbi, sizeof(mbi));
    if (!mem || !VirtualQuery(mem, &mbi, sizeof(mbi)) || mbi.Protect != PAGE_READWRITE) {
        fprintf(stderr, "FAIL: XMemVirtualAlloc standalone VirtualAlloc fallback failed\n");
        return 10;
    }
    ((uint8_t *)mem)[0] = 0xDE;
    ((uint8_t *)mem)[65535] = 0xAD;
    if (((uint8_t *)mem)[0] != 0xDE || ((uint8_t *)mem)[65535] != 0xAD) {
        fprintf(stderr, "FAIL: XMemVirtualAlloc RW memory check failed\n");
        return 11;
    }
    fn_xfree(mem, 0);

    NviXMemWorkingSetStatistics ws;
    ZeroMemory(&ws, sizeof(ws));
    if (fn_ws(0, &ws) != 1 || ws.title_limit == 0 || ws.gpu_optimal_limit == 0) {
        fprintf(stderr, "FAIL: XMemGetWorkingSetStatistics fallback failed\n");
        return 12;
    }
    printf("PC_FALLBACK_PASS: device_type=%u analytics=(%s/%s %u.%u.%u) XMemVirtualAlloc_RW=PASS ws_title_gib=%.1f\n",
           dev_type, ainfo.family, ainfo.form, ainfo.os.major, ainfo.os.minor, ainfo.os.build,
           (double)ws.title_limit / (1024.0 * 1024.0 * 1024.0));

    /* Unbacked stub telemetry check */
    int32_t (__stdcall *fn_gi_name)(void **) = (int32_t (__stdcall *)(void **))p_gi_name;
    int32_t (__stdcall *fn_gi_ord1)(void **) = (int32_t (__stdcall *)(void **))p_gi_ord1;
    int32_t (__stdcall *fn_d3d)(const void *, const void *, const void *, void **) =
        (int32_t (__stdcall *)(const void *, const void *, const void *, void **))GetProcAddress(h_hal, "D3D12XboxCreateDevice");
    int32_t (__stdcall *fn_bvh_rehydrate)(void *, void *, uint32_t, const void *, const uint64_t *) =
        (int32_t (__stdcall *)(void *, void *, uint32_t, const void *, const uint64_t *))GetProcAddress(
            h_hal, "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z");
    void (__stdcall *fn_draw_idx)(uint8_t *, uint32_t, uint32_t, uint32_t, int32_t) =
        (void (__stdcall *)(uint8_t *, uint32_t, uint32_t, uint32_t, int32_t))GetProcAddress(h_hal, "nvi_sga_draw_indexed_248ce00");
    void (__stdcall *fn_clwb_r)(uint64_t, uint64_t) = (void (__stdcall *)(uint64_t, uint64_t))p_clwb_range;
    void (__stdcall *fn_clwb_p)(uint64_t, uint64_t) = (void (__stdcall *)(uint64_t, uint64_t))p_clwb_pub;

    reset_tel();
    set_log_cb(on_stub_hit);
    if (fn_gi_name(NULL) != NVI_E_NOTIMPL || fn_d3d(NULL, NULL, NULL, NULL) != NVI_E_NOTIMPL) {
        fprintf(stderr, "FAIL: unbacked stub did not return E_NOTIMPL\n");
        return 13;
    }
    set_log_cb(NULL);
    if (g_stub_cb_count != 2 || stub_hits(20) != 1 || stub_hits(18) != 1) {
        fprintf(stderr, "FAIL: stub telemetry mismatch cb=%llu gi=%llu d3d=%llu\n",
                (unsigned long long)g_stub_cb_count,
                (unsigned long long)stub_hits(20),
                (unsigned long long)stub_hits(18));
        return 14;
    }
    printf("STUB_TELEMETRY_PASS: cb_hits=%llu last_stub=%s gi_hits=%llu d3d_hits=%llu\n",
           (unsigned long long)g_stub_cb_count, g_last_stub_name,
           (unsigned long long)stub_hits(20), (unsigned long long)stub_hits(18));

    /* Live hot-swap via nvi_hal_register_backend proving exact Win64 reg + 5th stack arg ABI */
    NviHalVtable vt;
    ZeroMemory(&vt, sizeof(vt));
    vt.abi_version = NVI_HAL_ABI_VERSION;
    vt.struct_size = (uint32_t)sizeof(vt);
    vt.game_input_create = mock_game_input_create;
    vt.d3d12_xbox_create_device = mock_d3d12_create;
    vt.bvh_rehydrate_batched_2x = mock_bvh_rehydrate;
    vt.xmem_virtual_alloc = mock_xmem_valloc;
    vt.on_clwb_range = mock_clwb;
    vt.sga_draw_indexed_248ce00 = mock_sga_draw_indexed;

    if (reg_backend(&vt) != NVI_S_OK || is_reg() != 1) {
        fprintf(stderr, "FAIL: nvi_hal_register_backend failed\n");
        return 15;
    }

    void *gi_out = NULL;
    int32_t hr_gi1 = fn_gi_name(&gi_out);
    void *gi_out2 = NULL;
    int32_t hr_gi2 = fn_gi_ord1(&gi_out2);
    void *d3d_out = NULL;
    int32_t hr_d3d = fn_d3d((const void *)0x1111, (const void *)0x2222, (const void *)0x3333, &d3d_out);
    int32_t hr_bvh = fn_bvh_rehydrate((void *)0xA1, (void *)0xB2, 42u, (const void *)0xC3, (const uint64_t *)0xD4D4D4D4ULL);
    void *va_ret = fn_valloc((void *)0x1000, 8192, 0x3000, 0x5566778899AABBCCULL, 0x40u);
    fn_draw_idx((uint8_t *)0x7777, 1200u, 8u, 64u, -12345);
    fn_clwb_r(0x10000ULL, 0x10400ULL);
    fn_clwb_p(0x20000ULL, 0x20800ULL);

    if (hr_gi1 != 0x0055AA11 || hr_gi2 != 0x0055AA11 || g_gi_calls != 2 ||
        gi_out != (void *)(uintptr_t)0xCAFEBABE11223344ULL || gi_out2 != gi_out ||
        hr_d3d != 0x00123456 || g_d3d_adapter != 0x1111 || g_d3d_params != 0x2222 || g_d3d_iid != 0x3333 ||
        d3d_out != (void *)(uintptr_t)0xD3D12000D3D12000ULL ||
        hr_bvh != 0x00778899 || g_bvh_this != 0xA1 || g_bvh_list != 0xB2 || g_bvh_count != 42u ||
        g_bvh_descs != 0xC3 || g_bvh_cpu != 0xD4D4D4D4ULL ||
        va_ret != (void *)(uintptr_t)0x0000010000020000ULL || g_xmem_flags != 0x5566778899AABBCCULL || g_xmem_protect != 0x40u ||
        g_draw_ctx != 0x7777 || g_draw_idx != 1200u || g_draw_inst != 8u || g_draw_start != 64u || g_draw_base_vtx != -12345 ||
        g_clwb_calls != 2 || g_clwb_base != 0x20000ULL || g_clwb_limit != 0x20800ULL) {
        fprintf(stderr, "FAIL: Backend hot-swap ABI dispatch mismatch!\n");
        return 16;
    }

    if (reg_backend(NULL) != NVI_S_OK || is_reg() != 0 || fn_gi_name(NULL) != NVI_E_NOTIMPL) {
        fprintf(stderr, "FAIL: Backend unregister/revert failed!\n");
        return 17;
    }
    printf("BACKEND_HOTSWAP_WIN64_ABI_PASS: GameInput@1=0x%X D3D12=0x%X BvhRehydrate5Arg(cpu=0x%llX)=0x%X XMemVAlloc5Arg(prot=0x%X) SgaDrawIdx5Arg(base_vtx=%d) ClwbCalls=%d UnregisterRevert=PASS\n",
           hr_gi1, hr_d3d, (unsigned long long)g_bvh_cpu, hr_bvh, g_xmem_protect, g_draw_base_vtx, g_clwb_calls);

    /* 3. Real Windows NT kernel process creation (CREATE_SUSPENDED) + section protection verification */
    if (!verify_suspended_process(L"Native-VI.exe", 0)) return 20;
    if (!verify_suspended_process(L"Native-VI-baketls.exe", 0)) return 21;
    if (!verify_suspended_process(L"Native-VI-step2.exe", 1)) return 22;
    if (!verify_suspended_process(L"Native-VI-clwbhook.exe", 1)) return 23;

    /* 4. LoadLibraryExW(..., 0) + live in-memory IAT walk confirming 0 Xbox DLLs & 100% HAL resolution */
    if (!verify_loadlibrary_and_iat_walk(L"Native-VI.exe", h_hal, 49)) return 30;
    if (!verify_loadlibrary_and_iat_walk(L"Native-VI-baketls.exe", h_hal, 49)) return 31;
    if (!verify_loadlibrary_and_iat_walk(L"Native-VI-step2.exe", h_hal, 79)) return 32;
    if (!verify_loadlibrary_and_iat_walk(L"Native-VI-clwbhook.exe", h_hal, 50)) return 33;

    FreeLibrary(h_hal);
    printf("WAVE6E_WIN_NT_LOADER_PROOF_ALL_PASS\n");
    return 0;
}
