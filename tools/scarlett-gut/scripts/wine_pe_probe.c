#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <string.h>

static int is_xbox_dll(const char *name) {
    static const char *const xbox[] = {
        "xmem.dll", "d3d12_xs.dll", "XboxBvhBuilder.dll", "AcpHal.dll",
        "xapu.dll", "chad.dll", "xg_xs.dll", "XCRDAPI.dll",
        "GameInput.dll", "amd_fidelityfx_loader_xbox.dll"
    };
    for (int i = 0; i < 10; i++) {
        if (_stricmp(name, xbox[i]) == 0) return 1;
    }
    return 0;
}

int wmain(int argc, wchar_t **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: wine_pe_probe.exe <path-to-pe>\n");
        return 2;
    }
    HMODULE h = LoadLibraryExW(argv[1], NULL, DONT_RESOLVE_DLL_REFERENCES);
    if (!h) {
        fprintf(stderr, "FAIL: LoadLibraryExW failed, GetLastError=%lu\n", GetLastError());
        return 1;
    }
    const BYTE *base = (const BYTE *)h;
    const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) {
        fprintf(stderr, "FAIL: bad MZ signature\n");
        return 1;
    }
    const IMAGE_NT_HEADERS64 *nt = (const IMAGE_NT_HEADERS64 *)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
        fprintf(stderr, "FAIL: bad PE64 signature\n");
        return 1;
    }

    WORD nsec = nt->FileHeader.NumberOfSections;
    const IMAGE_SECTION_HEADER *secs = IMAGE_FIRST_SECTION(nt);
    const IMAGE_SECTION_HEADER *nvi = NULL;
    for (WORD i = 0; i < nsec; i++) {
        if (strncmp((const char *)secs[i].Name, ".nvi", 8) == 0) {
            nvi = &secs[i];
        }
    }
    if (!nvi) {
        fprintf(stderr, "FAIL: .nvi section not mapped\n");
        return 1;
    }

    MEMORY_BASIC_INFORMATION mbi_text = {0}, mbi_nvi = {0};
    VirtualQuery(base + secs[0].VirtualAddress, &mbi_text, sizeof(mbi_text));
    VirtualQuery(base + nvi->VirtualAddress, &mbi_nvi, sizeof(mbi_nvi));

    const IMAGE_DATA_DIRECTORY *imp_dd = &nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    const IMAGE_IMPORT_DESCRIPTOR *desc = (const IMAGE_IMPORT_DESCRIPTOR *)(base + imp_dd->VirtualAddress);

    int total_dlls = 0, hal_dlls = 0, xbox_dlls = 0, total_syms = 0, hal_syms = 0, saw_gameinput = 0;
    for (; desc->Name != 0; desc++) {
        const char *dll = (const char *)(base + desc->Name);
        total_dlls++;
        if (is_xbox_dll(dll)) xbox_dlls++;
        int is_hal = (_stricmp(dll, "larp_hal.dll") == 0);
        if (is_hal) hal_dlls++;

        DWORD thunk_rva = desc->OriginalFirstThunk ? desc->OriginalFirstThunk : desc->FirstThunk;
        const ULONGLONG *thunks = (const ULONGLONG *)(base + thunk_rva);
        DWORD iat_rva = desc->FirstThunk;
        for (int k = 0; thunks[k] != 0; k++, iat_rva += 8) {
            total_syms++;
            if (is_hal) hal_syms++;
            if (!(thunks[k] & IMAGE_ORDINAL_FLAG64)) {
                const IMAGE_IMPORT_BY_NAME *ibn = (const IMAGE_IMPORT_BY_NAME *)(base + (DWORD)(thunks[k] & 0x7fffffff));
                if (is_hal && iat_rva == 0x6793f10 && strcmp((const char *)ibn->Name, "GameInputCreate") == 0) {
                    saw_gameinput = 1;
                }
            }
        }
    }

    printf("WINE_LOAD_OK base=%p nsec=%u nvi_va=0x%lx nvi_prot=0x%lx text_prot=0x%lx "
           "dlls=%d hal_descs=%d xbox_descs=%d total_syms=%d hal_syms=%d gameinput_at_0x6793f10=%d\n",
           (void *)base, (unsigned)nsec, (unsigned long)nvi->VirtualAddress,
           (unsigned long)mbi_nvi.Protect, (unsigned long)mbi_text.Protect,
           total_dlls, hal_dlls, xbox_dlls, total_syms, hal_syms, saw_gameinput);

    int ok = (xbox_dlls == 0 && saw_gameinput == 1 && mbi_nvi.Protect == PAGE_EXECUTE_READ && mbi_text.Protect == PAGE_EXECUTE_READ);
    FreeLibrary(h);
    return ok ? 0 : 1;
}
