use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, OpKind, Register};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use crate::{ConsoleInsnCounts, counters, entry_shim, extra, sga_continuation};

use crate::pe::{
    DD_EXCEPTION, DD_IMPORT, IMAGE_SCN_CNT_CODE, IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, Pe64, SCARLETT_SHA256, align_up, sha256_hex,
};
use crate::scan::{ConsoleInsnKind, ScanResult, TlsSiteKind, gpr_family, gpr64_num, scan_text};
use crate::stubs::{
    CLWB_HOOK_EXPORT, GAMEINPUT_ORD1_NAME, HAL_DLL_NAME, HalExportSpec, collect_hal_exports,
};
use crate::thunks::{
    TLS_THUNK_SLOT, emit_clwb_hook_trampoline, emit_clzero_trampoline, emit_indirect_jmp_stub,
    emit_insertq_thunk, emit_nops, emit_tls_consumer_trampoline, emit_tls_load_both_thunk,
    emit_tls_thunk_table, encode_rel32_branch, match_clwb_loop, match_clzero_loop,
};

#[derive(Debug, Clone, Copy, ValueEnum, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ClwbMode {
    Nop,
    Clflushopt,
    Hook,
}

#[derive(Debug, Clone, Copy, ValueEnum, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum TlsMode {
    KeepIndex0,
    BakeThunks,
}

pub(crate) fn deserialize_rva<'de, D>(de: D) -> std::result::Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RvaVal {
        Int(u32),
        Str(String),
    }
    match RvaVal::deserialize(de)? {
        RvaVal::Int(v) => Ok(v),
        RvaVal::Str(s) => {
            let trimmed = s.trim();
            if let Some(hex_str) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u32::from_str_radix(hex_str, 16).map_err(serde::de::Error::custom)
            } else {
                trimmed.parse::<u32>().map_err(serde::de::Error::custom)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetourEntry {
    #[serde(deserialize_with = "deserialize_rva")]
    pub rva: u32,
    pub expected_prologue_hex: String,
    pub hal_export_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PatchedRange {
    pub rva: u32,
    pub len: u32,
    pub kind: String,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_rva: Option<u32>,
}

fn is_false(value: &bool) -> bool {
    !value
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchSummary {
    pub input_sha256: String,
    pub output_sha256: String,
    pub input_size: usize,
    pub output_size: usize,
    pub output_checksum: u32,
    pub clwb_mode: ClwbMode,
    pub tls_mode: TlsMode,
    pub nvi_rva: u32,
    pub nvi_virtual_size: u32,
    pub nvi_raw_offset: u32,
    pub nvi_raw_size: u32,
    pub nvi_characteristics: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvid_rva: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvid_virtual_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvid_raw_offset: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvid_raw_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvid_characteristics: Option<u32>,
    pub new_import_dir_rva: u32,
    pub new_import_dir_size: u32,
    pub clzero_patched: usize,
    pub clwb_patched: usize,
    pub insertq_patched: usize,
    pub insertq_unique_thunks: usize,
    pub monitorx_patched: usize,
    pub mwaitx_patched: usize,
    #[serde(default)]
    pub rdpru_patched: usize,
    #[serde(default)]
    pub rdpid_patched: usize,
    #[serde(default)]
    pub remaining_console_insns: ConsoleInsnCounts,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_detours: Vec<extra::Extra>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_continuations: BTreeMap<u32, u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_detours: Vec<DetourEntry>,
    pub detours_baked: usize,
    #[serde(default)]
    pub byte_patches_baked: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrender: Option<crate::subrender::Summary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_patches_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sga_continuation_rva: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_entry_rva: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_shim_rva: Option<u32>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub entry_shim_tls_index0_guarded: bool,
    pub tls_sites_found: usize,
    pub tls_sites_patched: usize,
    pub tls_index0_patched: usize,
    pub tls_already_indexed_preserved: usize,
    pub tls_dual_use_preserved: usize,
    #[serde(default)]
    pub tls_dual_use_consumers_rewritten: usize,
    #[serde(default)]
    pub tls_dual_use_adjacent_merged: usize,
    #[serde(default)]
    pub tls_dual_use_trampolines: usize,
    #[serde(default)]
    pub tls_unresolved_slot0_sites: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub rehost_http: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub rehost_bink: bool,
    pub xbox_dlls_rehosted: usize,
    pub xbox_symbols_rehosted: usize,
    pub patched_ranges: Vec<PatchedRange>,
    pub hal_exports: Vec<HalExportSpec>,
}

pub struct PatchOptions {
    pub clwb_mode: ClwbMode,
    pub tls_mode: TlsMode,
    pub detours: Vec<DetourEntry>,
    pub extra_detours: Vec<extra::Extra>,
    pub byte_patches: crate::byte_patches::BytePatches,
    pub allow_unpinned: bool,
    pub entry_shim: bool,
    pub bake_subrender_arrays: bool,
    pub rehost_http: bool,
    pub rehost_bink: bool,
}

fn align_buf(buf: &mut Vec<u8>, align: usize, fill: u8) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), fill);
    }
}

fn append_cstr(buf: &mut Vec<u8>, base_rva: u32, s: &str) -> u32 {
    let rva = base_rva + buf.len() as u32;
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
    rva
}

fn append_ibn(buf: &mut Vec<u8>, base_rva: u32, hint: u16, name: &str) -> u32 {
    align_buf(buf, 2, 0);
    let rva = base_rva + buf.len() as u32;
    buf.extend_from_slice(&hint.to_le_bytes());
    buf.extend_from_slice(name.as_bytes());
    buf.push(0);
    align_buf(buf, 2, 0);
    rva
}


struct DecodedRange {
    insns: Vec<Instruction>,
    idx_by_rva: BTreeMap<u32, usize>,
    branch_targets: BTreeSet<u32>,
}

fn decode_text_range(
    orig_text: &[u8],
    text_rva: u32,
    range_start: u32,
    range_end: u32,
    in_pdata: bool,
) -> DecodedRange {
    let s_off = (range_start - text_rva) as usize;
    let e_off = (range_end - text_rva) as usize;
    let slice = &orig_text[s_off..e_off];
    let mut insns = Vec::new();
    let mut idx_by_rva = BTreeMap::new();
    let mut branch_targets = BTreeSet::new();
    branch_targets.insert(range_start);

    visit_text_range(slice, range_start, in_pdata, |ins, _| {
        let rva = ins.ip() as u32;
        idx_by_rva.insert(rva, insns.len());
        if matches!(
            ins.flow_control(),
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        ) {
            let tgt = ins.near_branch_target() as u32;
            if tgt >= range_start && tgt < range_end {
                branch_targets.insert(tgt);
            }
        }
        insns.push(ins);
    });

    DecodedRange {
        insns,
        idx_by_rva,
        branch_targets,
    }
}

pub(crate) fn visit_text_range(
    slice: &[u8],
    range_start: u32,
    in_pdata: bool,
    mut each: impl FnMut(Instruction, &Decoder<'_>),
) {
    let mut pos = 0usize;
    while pos < slice.len() {
        if !in_pdata && slice[pos] == 0xCC {
            pos += 1;
            continue;
        }
        let mut dec = Decoder::with_ip(
            64,
            &slice[pos..],
            (range_start as usize + pos) as u64,
            DecoderOptions::NONE,
        );
        let mut progressed = false;
        while dec.can_decode() {
            let ins_off = pos + dec.position();
            if !in_pdata && ins_off < slice.len() && slice[ins_off] == 0xCC {
                pos = ins_off + 1;
                progressed = true;
                break;
            }
            let ins = dec.decode();
            if ins.code() == Code::INVALID || ins.len() == 0 {
                pos = ins_off + 1;
                progressed = true;
                break;
            }
            each(ins, &dec);
        }
        if !progressed {
            pos += dec.position().max(1);
        }
    }
}

fn spans_overlap(spans: &[(u32, u32)], start: u32, end: u32) -> bool {
    spans.iter().any(|&(s, e)| start < e && s < end)
}

fn is_safe_trampoline_neighbor(ins: &Instruction, reserved: &[(u32, u32)]) -> bool {
    if ins.code() == Code::INVALID || ins.len() == 0 {
        return false;
    }
    if ins.flow_control() != FlowControl::Next {
        return false;
    }
    if ins.segment_prefix() == Register::GS && ins.memory_displacement64() == 0x58 {
        return false;
    }
    let s = ins.ip() as u32;
    let e = s + ins.len() as u32;
    !spans_overlap(reserved, s, e)
}

pub fn patch_pe(input: &[u8], opts: &PatchOptions) -> Result<(Vec<u8>, PatchSummary, ScanResult)> {
    let input_sha256 = sha256_hex(input);
    if !opts.allow_unpinned && input_sha256 != SCARLETT_SHA256 {
        bail!(
            "input SHA-256 mismatch: got {input_sha256}, expected pinned {SCARLETT_SHA256} (pass --allow-unpinned to override)"
        );
    }

    let mut pe = Pe64::parse(input)?;
    if pe.section(".nvi").is_some() || pe.section(".nvid").is_some() {
        bail!("input PE already contains a .nvi or .nvid section");
    }
    anyhow::ensure!(
        pe.section(".nvsr").is_none(),
        "input already contains .nvsr"
    );
    let cut = crate::cut10c::select(opts, input)?;
    let mut detours = opts.detours.clone();
    detours.extend(opts.extra_detours.iter().filter(|d| !d.custom()).map(extra::Extra::entry));
    opts.byte_patches.validate(&pe, input, &detours)?;
    let pdata = pe.parse_pdata(input)?;
    let mut imports = pe.parse_imports(input)?;
    anyhow::ensure!(
        !opts.rehost_bink || opts.rehost_http,
        "--rehost-bink requires --rehost-http"
    );
    for (enabled, rehost) in [
        (opts.rehost_http, &crate::http_rehost::HTTP),
        (opts.rehost_bink, &crate::bink_rehost::BINK),
    ] {
        if enabled {
            let index = rehost.select(&imports, &input_sha256)?;
            imports[index].is_xbox = true;
        }
    }
    let tls_dir = pe.parse_tls(input)?;
    let scan = scan_text(&pe, input, &pdata)?;

    let mut windows = Vec::new();
    for site in counters::sites(&scan) {
        let len = counters::bytes(&pe, input, site.rva)?.len() as u32;
        windows.push((site.rva, site.rva + len));
    }
    extra::validate(&pe, input, &pdata, &scan, opts, &mut windows)?;
    let has_counters = scan.rdpru_count + scan.rdpid_count != 0;

    // Verify zero symbol name collisions across all Xbox DLLs before rehosting to native_vi_hal.dll
    let mut xbox_seen = BTreeMap::<String, String>::new();
    let mut xbox_dlls_rehosted = 0usize;
    let mut xbox_symbols_rehosted = 0usize;
    for desc in &imports {
        if !desc.is_xbox {
            continue;
        }
        xbox_dlls_rehosted += 1;
        for sym in &desc.symbols {
            xbox_symbols_rehosted += 1;
            let key = if sym.by_ordinal {
                if desc.dll_name.eq_ignore_ascii_case("GameInput.dll") && sym.ordinal == Some(1) {
                    GAMEINPUT_ORD1_NAME.to_owned()
                } else {
                    bail!(
                        "unexpected ordinal import {} ord {:?} in Xbox DLL",
                        desc.dll_name,
                        sym.ordinal
                    );
                }
            } else {
                sym.name
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("missing symbol name in {}", desc.dll_name))?
            };
            if let Some(prev) = xbox_seen.insert(key.clone(), desc.dll_name.clone()) {
                bail!("Xbox symbol name collision: {key} in both {prev} and {}", desc.dll_name);
            }
        }
    }

    let text_sec = pe.section(".text").cloned().context("missing .text")?;
    let text_rva = text_sec.virtual_address;
    let text_raw_off = text_sec.pointer_to_raw_data as usize;
    let text_end_rva = text_rva + text_sec.virtual_size;

    // Validate detours fail-closed against original bytes BEFORE mutating anything.
    let mut detour_export_names: Vec<String> = Vec::new();
    for d in &detours {
        let expected = hex::decode(d.expected_prologue_hex.trim())
            .with_context(|| format!("invalid hex in detour at {:#x}", d.rva))?;
        if expected.len() < 5 {
            bail!(
                "detour at {:#x} expected_prologue_hex has only {} bytes (need >= 5)",
                d.rva,
                expected.len()
            );
        }
        if d.rva < text_rva
            || d.rva
                .checked_add(u32::try_from(expected.len())?)
                .is_none_or(|end| end > text_end_rva)
        {
            bail!("detour RVA {:#x} outside .text", d.rva);
        }
        let off = pe
            .rva_to_offset(d.rva)
            .with_context(|| format!("detour RVA {:#x} unmapped", d.rva))?;
        let actual = input
            .get(off..off + expected.len())
            .context("truncated detour prologue")?;
        if actual != expected.as_slice() {
            bail!(
                "detour prologue mismatch at {:#x}: expected {}, got {}",
                d.rva,
                hex::encode(&expected),
                hex::encode(actual)
            );
        }
        anyhow::ensure!(
            !xbox_seen.contains_key(&d.hal_export_name) || opts.extra_detours.is_empty(),
            "HAL export collision"
        );
        detour_export_names.push(d.hal_export_name.clone());
    }

    let mut out = input.to_vec();
    let mut link = crate::cut10c::Link::default();
    if let Some(set) = &cut {
        link.symbols = set.section(&mut pe, &mut out)?;
        for d in opts.extra_detours.iter().filter(|d| d.custom()) {
            anyhow::ensure!(!xbox_seen.contains_key(&d.hal_export_name), "duplicate HAL name");
            detour_export_names.push(d.hal_export_name.clone());
        }
    }

    // Extra HAL imports (for --clwb-mode=hook and/or --detours)
    let mut extra_names = BTreeSet::<String>::new();
    if opts.clwb_mode == ClwbMode::Hook && scan.clwb_count > 0 {
        extra_names.insert(CLWB_HOOK_EXPORT.to_owned());
    }
    extra_names.extend(detour_export_names.iter().cloned());
    let extra_list: Vec<String> = extra_names.into_iter().collect();

    let continuation_requested = opts.detours.iter().any(|d| {
        d.rva == sga_continuation::FLUSH_RVA && d.hal_export_name == sga_continuation::FLUSH_EXPORT
    });
    if opts.entry_shim {
        if !opts.extra_detours.is_empty() {
            for expected in crate::byte_patches::sga157()? {
                anyhow::ensure!(
                    opts.detours.iter().any(|d| d.rva == expected.rva
                        && d.hal_export_name == expected.hal_export_name
                        && d.expected_prologue_hex
                            .eq_ignore_ascii_case(&expected.expected_prologue_hex)),
                    "missing or changed SGA detour at {:#x}",
                    expected.rva
                );
            }
        }
        anyhow::ensure!(
            pe.entry_point_rva == entry_shim::ORIGINAL_RVA
                && continuation_requested
                && opts.detours.len() == 157,
            "--entry-shim requires the supported retail entry and all 157 SGA detours"
        );
        if opts.tls_mode == TlsMode::KeepIndex0 {
            entry_shim::validate_tls_index_rva(&pe, input)?;
        }
        anyhow::ensure!(!xbox_seen.contains_key(entry_shim::EXPORT)
            && !detour_export_names.iter().any(|name| name == entry_shim::EXPORT),
            "entry shim import name is reserved");
    }
    let mut extra_list = extra_list;
    if opts.entry_shim {
        extra_list.push(entry_shim::EXPORT.to_owned());
        extra_list.sort_unstable();
    }

    // Keep the extra IAT at the start of writable, non-executable .nvid.
    // SGA continuation builds keep the import metadata there too, away from
    // the instruction scan of .nvi. Keep the layout of other builds intact.
    let nvid_base_rva_opt = (has_counters || !extra_list.is_empty()).then(|| pe.next_section_rva());
    let code_rva = |nvid_len: usize| match nvid_base_rva_opt {
        Some(base) => {
            let raw_size = align_up((nvid_len as u32).max(1), pe.file_alignment);
            align_up(base + (nvid_len as u32).max(raw_size), pe.section_alignment)
        }
        None => pe.next_section_rva(),
    };
    let iat_size = nvid_base_rva_opt.map_or(0, |_| (extra_list.len() + 1) * 8);
    let mut nvid = vec![0; iat_size];
    let counter_iat = if has_counters {
        nvid.resize(iat_size + 24, 0);
        nvid_base_rva_opt.context("counter IAT")? + iat_size as u32
    } else {
        0
    };
    let mut nvi = Vec::with_capacity(64 * 1024);
    let separate_data = continuation_requested || !opts.extra_detours.is_empty() || has_counters;
    let (import_data, import_rva) = if separate_data {
        nvi.resize(sga_continuation::HEADER_LEN + if opts.entry_shim { entry_shim::HEADER_LEN } else { 0 }, 0);
        (&mut nvid, nvid_base_rva_opt.context("SGA continuation requires a HAL IAT")?)
    } else {
        (&mut nvi, code_rva(nvid.len()))
    };

    // === 1. Build metadata + rewritten Import Directory ===
    let hal_dll_name_rva = append_cstr(import_data, import_rva, HAL_DLL_NAME);

    // Normalized GameInput.dll INT -> IMAGE_IMPORT_BY_NAME("GameInputCreate")
    let gameinput_ibn_rva = append_ibn(import_data, import_rva, 0, GAMEINPUT_ORD1_NAME);
    align_buf(import_data, 8, 0);
    let gameinput_int_rva = import_rva + import_data.len() as u32;
    import_data.extend_from_slice(&(gameinput_ibn_rva as u64).to_le_bytes());
    import_data.extend_from_slice(&0u64.to_le_bytes());

    let extra_ibn_rvas: Vec<_> = extra_list
        .iter()
        .map(|sym| append_ibn(import_data, import_rva, 0, sym))
        .collect();
    let extra_import_thunks = nvid_base_rva_opt
        .filter(|_| !extra_list.is_empty())
        .map(|iat_rva| {
            align_buf(import_data, 8, 0);
            let int_rva = import_rva + import_data.len() as u32;
            for &ibn in &extra_ibn_rvas {
                import_data.extend_from_slice(&(ibn as u64).to_le_bytes());
            }
            import_data.extend_from_slice(&0u64.to_le_bytes());
            (int_rva, iat_rva)
        });

    let counter_imports = has_counters.then(|| {
        let dll = append_cstr(import_data, import_rva, counters::DLL);
        let names = counters::API.map(|name| append_ibn(import_data, import_rva, 0, name));
        align_buf(import_data, 8, 0);
        let int = import_rva + import_data.len() as u32;
        for (i, rva) in names.into_iter().enumerate() {
            let slot = u64::from(rva).to_le_bytes();
            import_data.extend(slot);
            import_data[iat_size + i * 8..iat_size + i * 8 + 8].copy_from_slice(&slot);
        }
        import_data.extend([0; 8]);
        (int, dll)
    });

    // Emit the rewritten IMAGE_IMPORT_DESCRIPTOR array
    align_buf(import_data, 4, 0);
    let new_import_dir_rva = import_rva + import_data.len() as u32;
    let mut emit_desc = |oft: u32, tds: u32, fwd: u32, name_rva: u32, ft: u32| {
        import_data.extend_from_slice(&oft.to_le_bytes());
        import_data.extend_from_slice(&tds.to_le_bytes());
        import_data.extend_from_slice(&fwd.to_le_bytes());
        import_data.extend_from_slice(&name_rva.to_le_bytes());
        import_data.extend_from_slice(&ft.to_le_bytes());
    };
    for desc in &imports {
        if desc.is_xbox {
            let oft = if desc.dll_name.eq_ignore_ascii_case("GameInput.dll") {
                gameinput_int_rva
            } else {
                desc.original_first_thunk
            };
            // Keep exact original FirstThunk RVA in .rdata so 0 IAT RVAs shift!
            emit_desc(oft, 0, 0, hal_dll_name_rva, desc.first_thunk);
        } else {
            emit_desc(
                desc.original_first_thunk,
                desc.time_date_stamp,
                desc.forwarder_chain,
                desc.name_rva,
                desc.first_thunk,
            );
        }
    }
    if let Some((ext_int, ext_iat)) = extra_import_thunks {
        emit_desc(ext_int, 0, 0, hal_dll_name_rva, ext_iat);
    }
    if let Some((int, dll)) = counter_imports {
        emit_desc(int, 0, 0, dll, counter_iat);
    }
    // Null terminator descriptor
    emit_desc(0, 0, 0, 0, 0);
    let new_import_dir_size = (import_rva + import_data.len() as u32) - new_import_dir_rva;

    let mut extra_iat_map = BTreeMap::<String, u32>::new();
    if let Some(iat_rva) = nvid_base_rva_opt {
        for (i, (sym, ibn)) in extra_list.iter().zip(extra_ibn_rvas).enumerate() {
            let offset = i * 8;
            extra_iat_map.insert(sym.clone(), iat_rva + offset as u32);
            nvid[offset..offset + 8].copy_from_slice(&(ibn as u64).to_le_bytes());
        }
    }
    let nvi_base_rva = code_rva(nvid.len());

    // === 2. Emit executable thunks & patch .text ===
    align_buf(&mut nvi, 16, 0xCC);
    let mut patched_ranges: Vec<PatchedRange> = Vec::new();
    let mut occupied = Vec::<(u32, u32)>::new();
    let mut claim_range = |rva: u32, len: u32, kind: &str, detail: String, target: Option<u32>| -> Result<()> {
        let end = rva + len;
        for &(s, e) in &occupied {
            if rva < e && s < end {
                bail!(
                    "overlapping patch ranges: [{rva:#x}..{end:#x}) ({kind}) overlaps [{s:#x}..{e:#x})"
                );
            }
        }
        occupied.push((rva, end));
        patched_ranges.push(PatchedRange {
            rva,
            len,
            kind: kind.to_owned(),
            detail,
            target_rva: target,
        });
        Ok(())
    };

    for p in &opts.byte_patches.entries {
        claim_range(p.rva, p.len(), "byte_patch", p.name.clone(), None)?;
    }
    opts.byte_patches.apply(&pe, &mut out)?;

    let orig_text = &input[text_raw_off..text_raw_off + text_sec.virtual_size as usize];

    // 2a. insertq (deduplicated by (dst, src, len, index))
    let mut insertq_thunks = BTreeMap::<(u8, u8, u8, u8), u32>::new();
    let mut insertq_patched = 0usize;
    for site in scan
        .console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Insertq)
    {
        let iq = site
            .insertq
            .as_ref()
            .with_context(|| format!("non-immediate insertq at {:#x}", site.rva))?;
        let key = (iq.dst, iq.src, iq.len, iq.index);
        let thunk_rva = if let Some(&rva) = insertq_thunks.get(&key) {
            rva
        } else {
            align_buf(&mut nvi, 16, 0xCC);
            let rva = nvi_base_rva + nvi.len() as u32;
            let bytes = emit_insertq_thunk(iq.dst, iq.src, iq.len, iq.index)?;
            nvi.extend_from_slice(&bytes);
            insertq_thunks.insert(key, rva);
            rva
        };

        let slen = site.len as usize;
        if slen != 6 && slen != 7 {
            bail!("unexpected insertq length {slen} at {:#x}", site.rva);
        }
        let call = encode_rel32_branch(0xE8, site.rva, thunk_rva)?;
        let mut repl = Vec::with_capacity(slen);
        repl.extend_from_slice(&call);
        emit_nops(&mut repl, slen - 5);
        let off = pe.rva_to_offset(site.rva).unwrap();
        out[off..off + slen].copy_from_slice(&repl);
        claim_range(
            site.rva,
            slen as u32,
            "insertq",
            format!(
                "insertq xmm{}, xmm{}, {:#x}, {:#x} -> call {thunk_rva:#x}",
                iq.dst, iq.src, iq.len, iq.index
            ),
            Some(thunk_rva),
        )?;
        insertq_patched += 1;
    }

    // 2b. clzero loops (Form A and Form B)
    let mut clzero_patched = 0usize;
    for site in scan
        .console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Clzero)
    {
        let m = match_clzero_loop(orig_text, text_rva, site.rva)?;
        align_buf(&mut nvi, 16, 0xCC);
        let tramp_rva = nvi_base_rva + nvi.len() as u32;
        let tramp = emit_clzero_trampoline(&m, tramp_rva)?;
        nvi.extend_from_slice(&tramp);

        let (patch_rva, patch_len, form_name) = match &m {
            crate::thunks::ClzeroLoopMatch::FormA {
                patch_rva,
                patch_len,
                ..
            } => (*patch_rva, *patch_len, "FormA"),
            crate::thunks::ClzeroLoopMatch::FormB {
                patch_rva,
                patch_len,
                ..
            } => (*patch_rva, *patch_len, "FormB"),
        };
        let jmp = encode_rel32_branch(0xE9, patch_rva, tramp_rva)?;
        let mut repl = Vec::with_capacity(patch_len);
        repl.extend_from_slice(&jmp);
        emit_nops(&mut repl, patch_len - 5);
        let off = pe.rva_to_offset(patch_rva).unwrap();
        out[off..off + patch_len].copy_from_slice(&repl);
        claim_range(
            patch_rva,
            patch_len as u32,
            "clzero",
            format!("clzero {form_name} loop (insn at {:#x}) -> jmp {tramp_rva:#x}", site.rva),
            Some(tramp_rva),
        )?;
        clzero_patched += 1;
    }

    // 2c. clwb (nop | clflushopt | hook)
    let mut clwb_patched = 0usize;
    for site in scan
        .console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Clwb)
    {
        let slen = site.len as usize;
        let off = pe.rva_to_offset(site.rva).unwrap();
        match opts.clwb_mode {
            ClwbMode::Nop => {
                let mut repl = Vec::with_capacity(slen);
                emit_nops(&mut repl, slen);
                out[off..off + slen].copy_from_slice(&repl);
                claim_range(
                    site.rva,
                    slen as u32,
                    "clwb_nop",
                    format!("clwb ({slen}B) -> canonical NOP"),
                    None,
                )?;
            }
            ClwbMode::Clflushopt => {
                let mut repl = out[off..off + slen].to_vec();
                // Find 0F AE <modrm> and flip ModRM /6 (0b110) -> /7 (0b111)
                let pos = repl
                    .windows(2)
                    .position(|w| w == [0x0F, 0xAE])
                    .with_context(|| format!("missing 0F AE in clwb at {:#x}", site.rva))?;
                let modrm_idx = pos + 2;
                if (repl[modrm_idx] >> 3) & 7 != 6 {
                    bail!("unexpected ModRM in clwb at {:#x}: {:#x}", site.rva, repl[modrm_idx]);
                }
                repl[modrm_idx] |= 0x08;
                let mut dec = Decoder::with_ip(64, &repl, site.rva as u64, DecoderOptions::NONE);
                let ins = dec.decode();
                if ins.code() != Code::Clflushopt_m8 || ins.len() != slen {
                    bail!("clwb -> clflushopt re-decode failed at {:#x}", site.rva);
                }
                out[off..off + slen].copy_from_slice(&repl);
                claim_range(
                    site.rva,
                    slen as u32,
                    "clwb_clflushopt",
                    format!("clwb -> clflushopt ({slen}B)"),
                    None,
                )?;
            }
            ClwbMode::Hook => {
                let m = match_clwb_loop(orig_text, text_rva, site.rva)?;
                let hook_iat = *extra_iat_map
                    .get(CLWB_HOOK_EXPORT)
                    .context("missing clwb hook IAT slot")?;
                align_buf(&mut nvi, 16, 0xCC);
                let tramp_rva = nvi_base_rva + nvi.len() as u32;
                let tramp = emit_clwb_hook_trampoline(&m, tramp_rva, hook_iat)?;
                nvi.extend_from_slice(&tramp);

                let jmp = encode_rel32_branch(0xE9, m.patch_rva, tramp_rva)?;
                let mut repl = Vec::with_capacity(m.patch_len);
                repl.extend_from_slice(&jmp);
                emit_nops(&mut repl, m.patch_len - 5);
                out[off..off + m.patch_len].copy_from_slice(&repl);
                claim_range(
                    m.patch_rva,
                    m.patch_len as u32,
                    "clwb_hook",
                    format!("clwb loop -> hook {CLWB_HOOK_EXPORT} via {tramp_rva:#x}"),
                    Some(tramp_rva),
                )?;
            }
        }
        clwb_patched += 1;
    }

    // 2d. monitorx & mwaitx
    let mut monitorx_patched = 0usize;
    let mut mwaitx_patched = 0usize;
    for site in scan.console_insns.iter().filter(|s| {
        matches!(
            s.kind,
            ConsoleInsnKind::Monitorx | ConsoleInsnKind::Mwaitx
        )
    }) {
        if site.len != 3 {
            bail!(
                "unexpected {:?} length {} at {:#x}",
                site.kind,
                site.len,
                site.rva
            );
        }
        let off = pe.rva_to_offset(site.rva).unwrap();
        match site.kind {
            ConsoleInsnKind::Monitorx => {
                out[off..off + 3].copy_from_slice(&[0x0F, 0x1F, 0x00]); // 3-byte NOP
                claim_range(
                    site.rva,
                    3,
                    "monitorx",
                    "monitorx -> 3B NOP (0f 1f 00)".to_owned(),
                    None,
                )?;
                monitorx_patched += 1;
            }
            ConsoleInsnKind::Mwaitx => {
                out[off..off + 3].copy_from_slice(&[0xF3, 0x90, 0x90]); // pause; nop
                claim_range(
                    site.rva,
                    3,
                    "mwaitx",
                    "mwaitx -> pause; nop (f3 90 90)".to_owned(),
                    None,
                )?;
                mwaitx_patched += 1;
            }
            _ => unreachable!(),
        }
    }

    for site in counters::sites(&scan) {
        let raw = counters::bytes(&pe, input, site.rva)?;
        align_buf(&mut nvi, 16, 0xcc);
        let stub = nvi_base_rva + nvi.len() as u32;
        nvi.extend(counters::emit(raw, site.rva, stub, counter_iat)?);
        let off = pe.rva_to_offset(site.rva).context("counter patch offset")?;
        out[off..off + 5].copy_from_slice(&encode_rel32_branch(0xe9, site.rva, stub)?);
        out[off + 5..off + raw.len()].fill(0x90);
        claim_range(
            site.rva,
            raw.len() as u32,
            "counter",
            site.bytes_hex.clone(),
            Some(stub),
        )?;
    }

    // 2e. Baked Detours (Transform 3)
    let mut detours_baked = 0usize;
    for d in &detours {
        let iat_rva = *extra_iat_map
            .get(&d.hal_export_name)
            .with_context(|| format!("missing IAT for detour {}", d.hal_export_name))?;
        align_buf(&mut nvi, 16, 0xCC);
        let stub_rva = nvi_base_rva + nvi.len() as u32;
        let stub = emit_indirect_jmp_stub(stub_rva, iat_rva)?;
        nvi.extend_from_slice(&stub);

        let jmp = encode_rel32_branch(0xE9, d.rva, stub_rva)?;
        let off = pe.rva_to_offset(d.rva).unwrap();
        out[off..off + 5].copy_from_slice(&jmp);
        claim_range(
            d.rva,
            5,
            "detour",
            format!("detour -> {} via stub {stub_rva:#x} (IAT {iat_rva:#x})", d.hal_export_name),
            Some(stub_rva),
        )?;
        detours_baked += 1;
    }

    if let Some(set) = &cut {
        let slots: BTreeMap<_, _> = opts.extra_detours.iter().filter(|d| d.custom())
            .map(|d| (d.rva, extra_iat_map[&d.hal_export_name])).collect();
        for w in &set.writes {
            let (r, bytes) = link.emit(w, nvi_base_rva, &mut nvi, &slots)?;
            claim_range(r.rva, r.len, &r.kind, r.detail, r.target_rva)?;
            let off = pe.rva_to_offset(r.rva).context("adapter write")?;
            out[off..off + bytes.len()].copy_from_slice(&bytes);
        }
        detours_baked += slots.len();
    }
    // 2f. Optional Static TLS Mode (Transform 4)
    // - Pure `Index0` sites: patch 9B `mov r<reg>, gs:[0x58]` -> `call tls_thunk[reg]; nop4`.
    // - Pure `AlreadyIndexed` sites: preserve untouched (`[reg + idx*8]` already indexes `_tls_index`).
    // - `DualUseOrEscaped` sites: preserve `gs:[0x58]` base (so `[reg + idx*8]` / spills never double-index)
    //   AND rewrite every `[reg]` index-0 consumer via Strategy A (adjacent merge `call tls_load_both`)
    //   or Strategy B (basic-block consumer trampoline `jmp tramp_rva`) so 0 unpatched slot-0 reads remain!
    let mut tls_index0_patched = 0usize;
    let mut tls_already_indexed_preserved =
        scan.tls_already_indexed_count + scan.tls_dual_use_count;
    let mut tls_dual_use_preserved = scan.tls_dual_use_count;
    let mut tls_dual_use_consumers_rewritten = 0usize;
    let mut tls_dual_use_adjacent_merged = 0usize;
    let mut tls_dual_use_trampolines = 0usize;
    let tls_unresolved_slot0_sites = 0usize;

    if opts.tls_mode == TlsMode::BakeThunks {
        let tls = tls_dir
            .as_ref()
            .context("--tls-mode=bake-thunks requires a PE TLS directory")?;
        align_buf(&mut nvi, 16, 0xCC);
        let table_rva = nvi_base_rva + nvi.len() as u32;
        let table = emit_tls_thunk_table(table_rva, tls.index_rva)?;
        nvi.extend_from_slice(&table);

        // Collect all consumer RVAs reachable from DualUseOrEscaped sites, and check for unresolved sites.
        // Map: consumer_rva -> (site_reg, (range_start, range_end, in_pdata), Vec<source_site_rva>)
        #[allow(clippy::type_complexity)]
        let mut consumer_map: BTreeMap<u32, (u8, (u32, u32, bool), Vec<u32>)> = BTreeMap::new();
        let mut unresolved_rvas: Vec<u32> = Vec::new();

        for site in &scan.tls_sites {
            if site.kind != TlsSiteKind::DualUseOrEscaped {
                continue;
            }
            if site.index0_consumers.is_empty() && site.indexed_consumers.is_empty() {
                unresolved_rvas.push(site.rva);
                continue;
            }
            for &c_rva in &site.index0_consumers {
                let entry = consumer_map.entry(c_rva).or_insert_with(|| {
                    (
                        site.reg,
                        (site.range_start_rva, site.range_end_rva, site.in_pdata),
                        Vec::new(),
                    )
                });
                if entry.0 != site.reg {
                    bail!(
                        "conflicting TLS base regs ({} vs {}) at shared consumer {c_rva:#x}",
                        entry.0,
                        site.reg
                    );
                }
                entry.2.push(site.rva);
            }
        }

        // Diamond-merge guard: if any `Index0` site shares a consumer RVA with a preserved site,
        // demote that `Index0` site to preserved so it never flows shifted into a rewritten consumer!
        let mut demoted_index0 = BTreeSet::<u32>::new();
        loop {
            let mut changed = false;
            for site in &scan.tls_sites {
                if site.kind != TlsSiteKind::Index0 || demoted_index0.contains(&site.rva) {
                    continue;
                }
                if site
                    .index0_consumers
                    .iter()
                    .any(|c| consumer_map.contains_key(c))
                {
                    demoted_index0.insert(site.rva);
                    changed = true;
                    for &c_rva in &site.index0_consumers {
                        let entry = consumer_map.entry(c_rva).or_insert_with(|| {
                            (
                                site.reg,
                                (site.range_start_rva, site.range_end_rva, site.in_pdata),
                                Vec::new(),
                            )
                        });
                        entry.2.push(site.rva);
                    }
                }
            }
            if !changed {
                break;
            }
        }

        if !demoted_index0.is_empty() {
            tls_already_indexed_preserved += demoted_index0.len();
            tls_dual_use_preserved += demoted_index0.len();
        }

        if !unresolved_rvas.is_empty() {
            let sample: Vec<String> = unresolved_rvas
                .iter()
                .take(16)
                .map(|r| format!("{r:#x}"))
                .collect();
            bail!(
                "bake-thunks fail-closed: {} undecidable/escaped TLS site(s) with no proven consumer (sample: {:?})",
                unresolved_rvas.len(),
                sample
            );
        }

        // Build reserved spans so Strategy B neighbor selection never overlaps any console patch,
        // detour, TLS load site, or other consumer instruction.
        let mut reserved_spans: Vec<(u32, u32)> = opts.byte_patches.entries.iter()
            .map(|p| (p.rva, p.rva + p.len())).collect();
        reserved_spans.extend_from_slice(&windows);
        for site in &scan.console_insns {
            reserved_spans.push((site.rva, site.rva + site.len as u32));
        }
        for d in &detours {
            reserved_spans.push((d.rva, d.rva + 5));
        }
        for site in &scan.tls_sites {
            reserved_spans.push((site.rva, site.rva + 9));
        }
        for &c_rva in consumer_map.keys() {
            reserved_spans.push((c_rva, c_rva + 1));
        }

        // Patch all pure Index0 sites (not demoted).
        for site in &scan.tls_sites {
            if site.kind != TlsSiteKind::Index0 || demoted_index0.contains(&site.rva) {
                continue;
            }
            if site.reg == 4 {
                bail!("unexpected TLS load into RSP at {:#x}", site.rva);
            }
            let target_rva = table_rva + (site.reg as u32) * (TLS_THUNK_SLOT as u32);
            let call = encode_rel32_branch(0xE8, site.rva, target_rva)?;
            let mut repl = [0u8; 9];
            repl[0..5].copy_from_slice(&call);
            repl[5..9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]); // 4-byte NOP
            let off = pe.rva_to_offset(site.rva).unwrap();
            out[off..off + 9].copy_from_slice(&repl);
            claim_range(
                site.rva,
                9,
                "tls_thunk",
                format!(
                    "mov r{}, gs:[0x58] (index0) -> call {target_rva:#x}",
                    site.reg
                ),
                Some(target_rva),
            )?;
            tls_index0_patched += 1;
        }

        // Rewrite all dual-use/escaped `[site_reg]` consumers (Strategy A adjacent merge, else Strategy B trampoline).
        let mut range_cache: BTreeMap<(u32, u32, bool), DecodedRange> = BTreeMap::new();
        let mut load_both_thunks: BTreeMap<(u8, u8), u32> = BTreeMap::new();
        let mut failed_consumers: Vec<String> = Vec::new();

        for (&consumer_rva, &(site_reg, range_key, ref source_sites)) in &consumer_map {
            let (r_start, r_end, in_pdata) = range_key;
            let func = range_cache.entry(range_key).or_insert_with(|| {
                decode_text_range(orig_text, text_sec.virtual_address, r_start, r_end, in_pdata)
            });

            let Some(&u_idx) = func.idx_by_rva.get(&consumer_rva) else {
                failed_consumers.push(format!("{consumer_rva:#x} (not decoded in range)"));
                continue;
            };
            let u_ins = func.insns[u_idx];
            let Some(dst_reg) = (if u_ins.code() == Code::Mov_r64_rm64
                && u_ins.op0_kind() == OpKind::Register
                && u_ins.op1_kind() == OpKind::Memory
                && gpr_family(u_ins.memory_base()) == Some(site_reg)
                && u_ins.memory_index() == Register::None
                && u_ins.memory_displacement64() == 0
            {
                gpr64_num(u_ins.op0_register()).filter(|&r| r != 4)
            } else {
                None
            }) else {
                failed_consumers.push(format!(
                    "{consumer_rva:#x} (unsupported consumer opcode {:?})",
                    u_ins.code()
                ));
                continue;
            };

            // Strategy A: consumer immediately follows a single `mov site_reg, gs:[0x58]` and is not a branch target.
            if source_sites.len() == 1
                && consumer_rva == source_sites[0] + 9
                && !func.branch_targets.contains(&consumer_rva)
            {
                let site_rva = source_sites[0];
                let thunk_rva = if let Some(&rva) = load_both_thunks.get(&(site_reg, dst_reg)) {
                    rva
                } else {
                    align_buf(&mut nvi, 16, 0xCC);
                    let rva = nvi_base_rva + nvi.len() as u32;
                    let bytes =
                        emit_tls_load_both_thunk(rva, tls.index_rva, site_reg, dst_reg)?;
                    nvi.extend_from_slice(&bytes);
                    load_both_thunks.insert((site_reg, dst_reg), rva);
                    rva
                };

                let patch_len = 9 + u_ins.len();
                let call = encode_rel32_branch(0xE8, site_rva, thunk_rva)?;
                let mut repl = Vec::with_capacity(patch_len);
                repl.extend_from_slice(&call);
                emit_nops(&mut repl, patch_len - 5);
                let off = pe.rva_to_offset(site_rva).unwrap();
                out[off..off + patch_len].copy_from_slice(&repl);
                claim_range(
                    site_rva,
                    patch_len as u32,
                    "tls_dual_merge",
                    format!(
                        "dual-use merge mov r{site_reg},gs:[0x58]; mov r{dst_reg},[r{site_reg}] -> call {thunk_rva:#x}"
                    ),
                    Some(thunk_rva),
                )?;
                reserved_spans.push((site_rva, site_rva + patch_len as u32));
                tls_dual_use_adjacent_merged += 1;
                tls_dual_use_consumers_rewritten += 1;
                continue;
            }

            // Strategy B: find contiguous >=5B basic-block window containing `u_idx` (forward first, then backward).
            let mut chosen_window: Option<(usize, usize)> = None;
            {
                let mut bytes = u_ins.len();
                let mut k = u_idx + 1;
                while bytes < 5 && k < func.insns.len() {
                    let prev = &func.insns[k - 1];
                    let next = &func.insns[k];
                    let next_rva = next.ip() as u32;
                    if next_rva != (prev.ip() as u32) + (prev.len() as u32)
                        || func.branch_targets.contains(&next_rva)
                        || (opts.bake_subrender_arrays && crate::subrender::references_array(next))
                        || !is_safe_trampoline_neighbor(next, &reserved_spans)
                    {
                        break;
                    }
                    bytes += next.len();
                    k += 1;
                }
                if bytes >= 5 {
                    chosen_window = Some((u_idx, k));
                }
            }
            if chosen_window.is_none() {
                let mut bytes = u_ins.len();
                let mut j = u_idx;
                while bytes < 5 && j > 0 {
                    let cur_rva = func.insns[j].ip() as u32;
                    if func.branch_targets.contains(&cur_rva) {
                        break;
                    }
                    let prev = &func.insns[j - 1];
                    let prev_end = (prev.ip() as u32) + (prev.len() as u32);
                    if prev_end != cur_rva
                        || (opts.bake_subrender_arrays && crate::subrender::references_array(prev))
                        || !is_safe_trampoline_neighbor(prev, &reserved_spans)
                    {
                        break;
                    }
                    bytes += prev.len();
                    j -= 1;
                }
                if bytes >= 5 {
                    chosen_window = Some((j, u_idx + 1));
                }
            }

            let Some((win_start_idx, win_end_idx)) = chosen_window else {
                failed_consumers.push(format!(
                    "{consumer_rva:#x} (no safe >=5B basic-block window)"
                ));
                continue;
            };

            let bundle = &func.insns[win_start_idx..win_end_idx];
            let win_start = bundle[0].ip() as u32;
            let last_ins = &bundle[bundle.len() - 1];
            let win_end = (last_ins.ip() as u32) + (last_ins.len() as u32);
            let win_len = (win_end - win_start) as usize;

            align_buf(&mut nvi, 16, 0xCC);
            let tramp_rva = nvi_base_rva + nvi.len() as u32;
            let tramp_bytes = emit_tls_consumer_trampoline(
                tramp_rva,
                tls.index_rva,
                site_reg,
                dst_reg,
                consumer_rva,
                bundle,
                orig_text,
                text_sec.virtual_address,
                win_end,
            )?;
            nvi.extend_from_slice(&tramp_bytes);

            let jmp = encode_rel32_branch(0xE9, win_start, tramp_rva)?;
            let mut repl = Vec::with_capacity(win_len);
            repl.extend_from_slice(&jmp);
            emit_nops(&mut repl, win_len - 5);
            let off = pe.rva_to_offset(win_start).unwrap();
            out[off..off + win_len].copy_from_slice(&repl);
            claim_range(
                win_start,
                win_len as u32,
                "tls_consumer_tramp",
                format!(
                    "dual-use consumer mov r{dst_reg},[r{site_reg}] at {consumer_rva:#x} (window {win_start:#x}..{win_end:#x}) -> jmp {tramp_rva:#x}"
                ),
                Some(tramp_rva),
            )?;
            reserved_spans.push((win_start, win_end));
            tls_dual_use_trampolines += 1;
            tls_dual_use_consumers_rewritten += 1;
        }

        if !failed_consumers.is_empty() {
            let sample: Vec<&str> = failed_consumers.iter().take(16).map(|s| s.as_str()).collect();
            bail!(
                "bake-thunks fail-closed: {} dual-use index-0 consumer(s) could not be rewritten safely (sample: {:?})",
                failed_consumers.len(),
                sample
            );
        }
    }
    let tls_sites_patched = tls_index0_patched + tls_dual_use_adjacent_merged;

    let shim_tls_index_rva = if opts.entry_shim && opts.tls_mode == TlsMode::KeepIndex0 {
        Some(entry_shim::validate_tls_index_rva(&pe, input)?)
    } else {
        None
    };
    let shim = opts.entry_shim
        .then(|| {
            entry_shim::append(
                &mut nvi,
                nvi_base_rva,
                extra_iat_map[entry_shim::EXPORT],
                shim_tls_index_rva,
            )
        })
        .transpose()?;
    let mut fragments = std::mem::take(&mut link.fragments);
    if let Some(rva) = shim {
        fragments.extend(sga_continuation::Fragment::shim_records(
            rva,
            cut.is_some(),
            shim_tls_index_rva.is_some(),
        ));
    }
    let mut extra_continuations = BTreeMap::new();
    for d in opts.extra_detours.iter().filter(|d| d.needs_continuation) {
        let fragment = sga_continuation::append_stub(
            &mut nvi,
            nvi_base_rva,
            &pe,
            input,
            d.rva,
            d.displaced_len(),
        )?;
        extra_continuations.insert(d.rva, fragment.start);
        fragments.push(fragment);
    }
    let continuation = if continuation_requested {
        let f = sga_continuation::append_stub(
            &mut nvi,
            nvi_base_rva,
            &pe,
            input,
            sga_continuation::FLUSH_RVA,
            6,
        )?;
        let start = f.start;
        fragments.push(f);
        Some(start)
    } else {
        None
    };
    extra::check_writes(&opts.extra_detours, &patched_ranges)?;
    // === 3. Append sections and update the directories and checksum ===
    let nvid_sec = if let Some(expected_nvid_va) = nvid_base_rva_opt {
        let nvid_chars = IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE;
        let sec = pe.append_section(&mut out, ".nvid", &nvid, nvid_chars)?;
        if sec.virtual_address != expected_nvid_va {
            bail!(
                ".nvid VA mismatch: planned {expected_nvid_va:#x}, got {:#x}",
                sec.virtual_address
            );
        }
        Some(sec)
    } else {
        None
    };

    let mut nvi_chars = IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ;
    if !separate_data {
        nvi_chars |= IMAGE_SCN_CNT_INITIALIZED_DATA;
    }
    let nvi_sec = pe.append_section(&mut out, ".nvi", &nvi, nvi_chars)?;
    if nvi_sec.virtual_address != nvi_base_rva {
        bail!(
            ".nvi VA mismatch: planned {nvi_base_rva:#x}, got {:#x}",
            nvi_sec.virtual_address
        );
    }
    pe.set_data_dir(&mut out, DD_IMPORT, new_import_dir_rva, new_import_dir_size)?;
    if !fragments.is_empty() {
        let nvpd_rva = pe.next_section_rva();
        let (payload, table_len) =
            sga_continuation::exception_data(&pe, input, &fragments, nvpd_rva)?;
        let section = pe.append_section(
            &mut out, ".nvpd", &payload, sga_continuation::NVPD_CHARACTERISTICS,
        )?;
        pe.set_data_dir(&mut out, DD_EXCEPTION, section.virtual_address, table_len)?;
    }
    if let Some(rva) = shim {
        crate::pe::write_u32(&mut out, pe.opt_offset + 16, rva);
    }
    let subrender = if opts.bake_subrender_arrays {
        let orig = Pe64::parse(input)?;
        let bake = crate::subrender::prepare(&orig, input, &pdata, pe.next_section_rva())?;
        bake.check_conflicts(&patched_ranges, &detours)?;
        pe.append_section(&mut out, ".nvsr", &bake.payload, crate::subrender::FLAGS)?;
        bake.apply(&orig, &mut out)?;
        link.reset(&pe, &mut out, &bake.summary)?;
        bake.verify(&pe, input, &out)?;
        patched_ranges.extend(bake.ranges());
        Some(bake.summary)
    } else {
        None
    };
    // Reserve the pinned Cut 9 instruction spans even on a retail build
    // without arrays so the same manifests remain stackable.
    if !opts.bake_subrender_arrays
        && !opts.extra_detours.is_empty()
        && input_sha256 == SCARLETT_SHA256
    {
        let orig = Pe64::parse(input)?;
        let bake = crate::subrender::prepare(&orig, input, &pdata, pe.next_section_rva())?;
        for d in &opts.extra_detours {
            bake.reserve(
                d.rva,
                u32::try_from(hex::decode(&d.expected_prologue_hex)?.len())?,
            )?;
        }
    }
    opts.byte_patches.verify(&pe, &out, None)?;
    let output_checksum = pe.recompute_checksum(&mut out);
    let output_sha256 = sha256_hex(&out);
    let final_pe = Pe64::parse(&out)?;
    let post = scan_text(&final_pe, &out, &final_pe.parse_pdata(&out)?)?;
    let remaining_console_insns = ConsoleInsnCounts::from(&post);
    anyhow::ensure!(
        remaining_console_insns.total == 0,
        "remaining console instructions: {remaining_console_insns:?}"
    );

    patched_ranges.sort_by_key(|r| r.rva);
    let mut hal_exports = collect_hal_exports(
        &imports,
        &detour_export_names,
        opts.clwb_mode == ClwbMode::Hook && scan.clwb_count > 0,
    );
    if shim.is_some() {
        hal_exports.push(HalExportSpec {
            symbol: entry_shim::EXPORT.to_owned(),
            source_dll: "entry_shim".to_owned(),
            ordinal: None,
            kind: "entry_shim".to_owned(),
        });
        hal_exports.sort_unstable_by(|a, b| a.symbol.cmp(&b.symbol));
    }

    let summary = PatchSummary {
        input_sha256,
        output_sha256,
        input_size: input.len(),
        output_size: out.len(),
        output_checksum,
        clwb_mode: opts.clwb_mode,
        tls_mode: opts.tls_mode,
        nvi_rva: nvi_sec.virtual_address,
        nvi_virtual_size: nvi_sec.virtual_size,
        nvi_raw_offset: nvi_sec.pointer_to_raw_data,
        nvi_raw_size: nvi_sec.size_of_raw_data,
        nvi_characteristics: nvi_sec.characteristics,
        nvid_rva: nvid_sec.as_ref().map(|s| s.virtual_address),
        nvid_virtual_size: nvid_sec.as_ref().map(|s| s.virtual_size),
        nvid_raw_offset: nvid_sec.as_ref().map(|s| s.pointer_to_raw_data),
        nvid_raw_size: nvid_sec.as_ref().map(|s| s.size_of_raw_data),
        nvid_characteristics: nvid_sec.as_ref().map(|s| s.characteristics),
        new_import_dir_rva,
        new_import_dir_size,
        clzero_patched,
        clwb_patched,
        insertq_patched,
        insertq_unique_thunks: insertq_thunks.len(),
        monitorx_patched,
        mwaitx_patched,
        rdpru_patched: scan.rdpru_count,
        rdpid_patched: scan.rdpid_count,
        remaining_console_insns,
        extra_detours: opts.extra_detours.clone(),
        base_detours: if opts.extra_detours.is_empty() {
            vec![]
        } else {
            opts.detours.clone()
        },
        extra_continuations,
        detours_baked,
        subrender,
        byte_patches_baked: opts.byte_patches.entries.len(),
        byte_patches_sha256: opts.byte_patches.sha256.clone(),
        sga_continuation_rva: continuation,
        original_entry_rva: shim.map(|_| entry_shim::ORIGINAL_RVA),
        entry_shim_rva: shim,
        entry_shim_tls_index0_guarded: shim.is_some() && shim_tls_index_rva.is_some(),
        tls_sites_found: scan.tls_count,
        tls_sites_patched,
        tls_index0_patched,
        tls_already_indexed_preserved,
        tls_dual_use_preserved,
        tls_dual_use_consumers_rewritten,
        tls_dual_use_adjacent_merged,
        tls_dual_use_trampolines,
        tls_unresolved_slot0_sites,
        rehost_http: opts.rehost_http,
        rehost_bink: opts.rehost_bink,
        xbox_dlls_rehosted,
        xbox_symbols_rehosted,
        patched_ranges,
        hal_exports,
    };

    Ok((out, summary, scan))
}
