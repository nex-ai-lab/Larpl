//! Replaces selected `scarlett.exe` `.text` entry points with zero-clobber
//! 5-byte `E9 <rel32>` tail-jumps into a single near `PAGE_EXECUTE_READ` relay
//! slab (`ff 25 00 00 00 00 <u64 func_ptr>` + `cc cc`).

use std::collections::BTreeSet;
use std::env::VarError;

use iced_x86::{Code, Decoder, DecoderOptions, FlowControl};
use larp_recomp::xbox_rip::{EXPLICIT_ONLY_RVAS, RipEntry};

const MIN_TEXT_BYTES: usize = 16;
#[cfg(windows)]
const PROLOGUE_READ_BYTES: usize = 32;
#[cfg(windows)]
const LEAF_BRANCH_SCAN_BYTES: usize = 64;
const MAX_PATCH_WINDOW: usize = 24;
pub(crate) const RELAY_STRIDE: usize = 16;
const DEFAULT_SPEC: &str = "winners";
const PRERENDER_WORKER_RVA: u32 = 0x4eea9a0;
const PRERENDER_WORKER_BODY_LEN: usize = 205;
const PRERENDER_WORKER_BODY_HASH: &str =
    "45f47cb8dab55d69db4cbedb32a0707c35425df3fa9306bf026103bbe8940e01";

fn required_body_hash(rva: u32) -> Option<(usize, &'static str)> {
    match rva {
        PRERENDER_WORKER_RVA => Some((PRERENDER_WORKER_BODY_LEN, PRERENDER_WORKER_BODY_HASH)),
        _ => None,
    }
}

fn verify_body_fingerprint(
    body: &[u8],
    expected_len: usize,
    expected_hash: &str,
) -> Result<(), &'static str> {
    if body.len() != expected_len {
        return Err("function body length mismatch");
    }
    if blake3::hash(body).to_hex().as_str() != expected_hash {
        return Err("function body hash mismatch");
    }
    Ok(())
}

pub(crate) fn verify_body_hash(rva: u32, body: &[u8]) -> Result<(), &'static str> {
    match required_body_hash(rva) {
        Some((expected_len, expected_hash)) => {
            verify_body_fingerprint(body, expected_len, expected_hash)
        }
        None => Ok(()),
    }
}

fn resolve_spec(var: Result<String, VarError>) -> Result<(String, bool), VarError> {
    match var {
        Ok(spec) => Ok((spec, false)),
        Err(VarError::NotPresent) => Ok((DEFAULT_SPEC.to_owned(), true)),
        Err(error) => Err(error),
    }
}

pub(crate) fn is_disabled_spec(spec: Option<&str>) -> bool {
    let Some(spec) = spec else {
        return true;
    };
    let trimmed = spec.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("none")
}

fn parse_hex_rva(token: &str) -> Option<u32> {
    let hex = token
        .strip_prefix("0x")
        .or_else(|| token.strip_prefix("0X"))
        .unwrap_or(token);
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

pub(crate) fn parse_spec(spec: &str, catalog: &[RipEntry]) -> Result<Vec<RipEntry>, String> {
    if is_disabled_spec(Some(spec)) {
        return Ok(Vec::new());
    }

    let mut included = BTreeSet::<u32>::new();
    let mut excluded = BTreeSet::<u32>::new();

    for raw in spec
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
    {
        let (is_exclude, body) = match raw.strip_prefix('-') {
            Some(rest) => (true, rest.trim()),
            None => (false, raw),
        };
        if body.is_empty() {
            return Err(format!("empty exclusion token in LARP_XBOX_RIP: {raw:?}"));
        }
        let target = if is_exclude {
            &mut excluded
        } else {
            &mut included
        };
        if body.eq_ignore_ascii_case("winners") {
            for entry in catalog.iter().filter(|e| e.live_verified_winner) {
                target.insert(entry.rva);
            }
        } else if body.eq_ignore_ascii_case("all") {
            for entry in catalog.iter().filter(|e| is_exclude || !EXPLICIT_ONLY_RVAS.contains(&e.rva)) {
                target.insert(entry.rva);
            }
        } else if catalog.iter().any(|e| e.group == body) {
            for entry in catalog.iter().filter(|e| e.group == body && (is_exclude || !EXPLICIT_ONLY_RVAS.contains(&e.rva))) {
                target.insert(entry.rva);
            }
        } else if let Some(rva) = parse_hex_rva(body) {
            if !catalog.iter().any(|e| e.rva == rva) {
                return Err(format!(
                    "unknown RVA {rva:#x} in LARP_XBOX_RIP (token {raw:?})"
                ));
            }
            target.insert(rva);
        } else {
            return Err(format!("unknown token in LARP_XBOX_RIP: {raw:?}"));
        }
    }

    let mut seen = BTreeSet::new();
    let mut selected = Vec::new();
    for &entry in catalog {
        if included.contains(&entry.rva)
            && !excluded.contains(&entry.rva)
            && seen.insert(entry.rva)
        {
            selected.push(entry);
        }
    }
    Ok(selected)
}

pub(crate) fn encode_relay(target: u64) -> [u8; RELAY_STRIDE] {
    let mut out = [0xccu8; RELAY_STRIDE];
    // jmp qword ptr [rip + 0]
    out[0..6].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    out[6..14].copy_from_slice(&target.to_le_bytes());
    out
}

pub(crate) fn rel32(target: u64, next: u64) -> Result<[u8; 4], &'static str> {
    i32::try_from(i128::from(target) - i128::from(next))
        .map(i32::to_le_bytes)
        .map_err(|_| "displacement outside rel32 reach")
}

pub(crate) fn encode_entry_patch(
    entry_ip: u64,
    relay_ip: u64,
    patch_len: usize,
) -> Result<Vec<u8>, &'static str> {
    if patch_len < 5 {
        return Err("patch window shorter than 5 bytes");
    }
    let disp = rel32(relay_ip, entry_ip + 5)?;
    let mut patch = vec![0x90u8; patch_len];
    patch[0] = 0xe9;
    patch[1..5].copy_from_slice(&disp);
    Ok(patch)
}

pub(crate) fn validate_patch_window(bytes: &[u8], entry_ip: u64) -> Result<usize, &'static str> {
    if bytes.len() < MIN_TEXT_BYTES {
        return Err("fewer than 16 bytes available at target");
    }
    match bytes[0] {
        0xe9 => return Err("first byte is E9 (existing detour or jump)"),
        0xeb => return Err("first byte is EB (short jump)"),
        0xff => return Err("first byte is FF (indirect jump or call)"),
        0xcc => return Err("first byte is CC (breakpoint or padding)"),
        0xc3 => return Err("first byte is C3 (return)"),
        0x0f if bytes[1] == 0x0b => return Err("starts with 0F 0B (ud2)"),
        _ => {}
    }

    let mut decoder = Decoder::with_ip(64, bytes, entry_ip, DecoderOptions::NONE);
    while decoder.position() < 5 {
        if !decoder.can_decode() {
            return Err("truncated instruction in 5-byte patch window");
        }
        let instruction = decoder.decode();
        if instruction.is_invalid() || instruction.code() == Code::INVALID {
            return Err("invalid instruction in displaced bytes");
        }
    }
    let patch_len = decoder.position();
    if patch_len > MAX_PATCH_WINDOW || patch_len > bytes.len() {
        return Err("displaced prologue exceeds safe patch window");
    }
    Ok(patch_len)
}

pub(crate) fn check_internal_branches(
    code: &[u8],
    entry_ip: u64,
    patch_len: usize,
) -> Result<(), &'static str> {
    if patch_len >= code.len() {
        return Ok(());
    }
    let mut decoder = Decoder::with_ip(
        64,
        &code[patch_len..],
        entry_ip + patch_len as u64,
        DecoderOptions::NONE,
    );
    let interior = (entry_ip + 1)..(entry_ip + patch_len as u64);
    while decoder.can_decode() {
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            continue;
        }
        match instruction.flow_control() {
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch | FlowControl::Call
                if interior.contains(&instruction.near_branch_target()) =>
            {
                return Err("internal branch or call targets interior of patch window");
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) use windows::{install, log_exit_summary};

#[cfg(windows)]
mod windows {
    use super::*;

    use std::io;

    use anyhow::{Context, Result};
    use larp_loader::LoadedImage;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        FlushInstructionCache, RtlLookupFunctionEntry,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READWRITE,
        VirtualFree, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const PAGE_BYTES: usize = 4096;

    struct Allocation(usize);

    impl Allocation {
        fn near(anchor: usize, size: usize) -> Result<Self> {
            Ok(Self(larp_loader::near_data(anchor, size)?))
        }
    }

    impl Drop for Allocation {
        fn drop(&mut self) {
            // SAFETY: this allocation is still owned and has not been published.
            unsafe { VirtualFree(self.0 as _, 0, MEM_RELEASE) };
        }
    }

    struct TextWriteGuard {
        address: usize,
        size: usize,
        restored: bool,
    }

    impl TextWriteGuard {
        fn new(address: usize, size: usize) -> io::Result<Self> {
            protect(address, size, PAGE_READWRITE)?;
            Ok(Self {
                address,
                size,
                restored: false,
            })
        }

        fn finish(mut self) -> io::Result<()> {
            protect(self.address, self.size, PAGE_EXECUTE_READ)?;
            flush_icache(self.address, self.size)?;
            self.restored = true;
            Ok(())
        }
    }

    impl Drop for TextWriteGuard {
        fn drop(&mut self) {
            if !self.restored {
                let _ = protect(self.address, self.size, PAGE_EXECUTE_READ);
                let _ = flush_icache(self.address, self.size);
            }
        }
    }

    struct Candidate {
        entry: RipEntry,
        entry_addr: usize,
        patch_len: usize,
    }

    struct PreparedPatch {
        entry: RipEntry,
        entry_addr: usize,
        relay_addr: usize,
        relay_bytes: [u8; RELAY_STRIDE],
        entry_patch: Vec<u8>,
    }

    fn text_remaining(image: &larp_pe::ImageInfo, rva: u32) -> Option<usize> {
        let section = image.sections.iter().find(|s| s.name == ".text")?;
        let sec_end = section
            .rva
            .checked_add(section.virtual_size)?
            .min(image.size_of_image);
        if rva < section.rva || rva >= sec_end {
            return None;
        }
        let remaining = (sec_end - rva) as usize;
        (remaining >= MIN_TEXT_BYTES).then_some(remaining)
    }

    fn mapped_with(address: usize, len: usize, protection: u32) -> bool {
        let end = match address.checked_add(len) {
            Some(end) => end,
            None => return false,
        };
        for page in (address & !(PAGE_BYTES - 1)..end).step_by(PAGE_BYTES) {
            let mut memory = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: VirtualQuery writes to the local struct on success.
            let found = unsafe { VirtualQuery(page as _, &mut memory, size_of_val(&memory)) };
            if found != size_of_val(&memory)
                || memory.State != MEM_COMMIT
                || memory.Protect != protection
            {
                return false;
            }
        }
        true
    }

    fn verify_mapped_body_hash(
        rva: u32,
        entry_addr: usize,
        remaining: usize,
    ) -> Result<(), &'static str> {
        let Some((expected_len, expected_hash)) = required_body_hash(rva) else {
            return Ok(());
        };
        if remaining < expected_len || !mapped_with(entry_addr, expected_len, PAGE_EXECUTE_READ) {
            return Err("function body exceeds committed PAGE_EXECUTE_READ .text");
        }
        let body = unsafe { std::slice::from_raw_parts(entry_addr as *const u8, expected_len) };
        verify_body_fingerprint(body, expected_len, expected_hash)
    }

    fn validate_candidate(
        image: &LoadedImage,
        entry: RipEntry,
    ) -> Result<Candidate, &'static str> {
        if entry.func_ptr == 0 {
            return Err("null replacement function pointer");
        }
        if larp_recomp::bridge::host_claimed(entry.rva as usize) {
            return Err("entry is host-claimed in larp_recomp::bridge");
        }
        if larp_recomp::bridge::recomp_owns(entry.rva as usize) {
            return Err("entry is already owned by larp_recomp::bridge");
        }
        let remaining = text_remaining(image.info(), entry.rva)
            .ok_or("RVA outside .text or fewer than 16 bytes remaining")?;
        let entry_addr = image
            .code_address(entry.rva)
            .map_err(|_| "not an executable RVA")?;
        let read_len = remaining.min(PROLOGUE_READ_BYTES);
        if !mapped_with(entry_addr, read_len, PAGE_EXECUTE_READ) {
            return Err("patch window is not mapped PAGE_EXECUTE_READ");
        }
        // SAFETY: verified committed PAGE_EXECUTE_READ within the image's .text section.
        let prologue_bytes = unsafe { std::slice::from_raw_parts(entry_addr as *const u8, read_len) };
        let patch_len = validate_patch_window(prologue_bytes, entry_addr as u64)?;

        let mut func_base = 0u64;
        // SAFETY: image is mapped and Windows owns its runtime function table.
        let func_entry =
            unsafe { RtlLookupFunctionEntry(entry_addr as u64, &mut func_base, std::ptr::null_mut()) };
        if func_entry.is_null() {
            // Leaf function with no .pdata entry: scan up to 64 bytes within committed RX .text.
            let leaf_len = remaining.min(LEAF_BRANCH_SCAN_BYTES);
            let scan_len = if mapped_with(entry_addr, leaf_len, PAGE_EXECUTE_READ) {
                leaf_len
            } else {
                read_len
            };
            // SAFETY: verified committed PAGE_EXECUTE_READ.
            let scan_bytes =
                unsafe { std::slice::from_raw_parts(entry_addr as *const u8, scan_len) };
            check_internal_branches(scan_bytes, entry_addr as u64, patch_len)?;
            verify_mapped_body_hash(entry.rva, entry_addr, remaining)?;
        } else {
            // SAFETY: Windows returned a valid pointer into the image's .pdata table.
            let func = unsafe { *func_entry };
            if func_base != image.base() as u64 || func.BeginAddress != entry.rva {
                return Err("RVA is inside an unwind-described function, away from its entry");
            }
            let length = func
                .EndAddress
                .checked_sub(entry.rva)
                .ok_or("invalid .pdata function bounds")? as usize;
            if length < patch_len
                || func.EndAddress > image.info().size_of_image
                || !mapped_with(entry_addr, length, PAGE_EXECUTE_READ)
            {
                return Err("function body exceeds committed PAGE_EXECUTE_READ .text");
            }
            // SAFETY: verified committed PAGE_EXECUTE_READ across the entire .pdata function range.
            let body_bytes =
                unsafe { std::slice::from_raw_parts(entry_addr as *const u8, length) };
            check_internal_branches(body_bytes, entry_addr as u64, patch_len)?;
            verify_body_hash(entry.rva, body_bytes)?;
        }

        Ok(Candidate {
            entry,
            entry_addr,
            patch_len,
        })
    }

    fn protect(address: usize, size: usize, protection: u32) -> io::Result<()> {
        let mut old = 0;
        // SAFETY: callers pass committed allocations or validated title .text.
        if unsafe { VirtualProtect(address as _, size, protection, &mut old) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn flush_icache(address: usize, size: usize) -> io::Result<()> {
        // SAFETY: target region is executable and belongs to the current process.
        if unsafe { FlushInstructionCache(GetCurrentProcess(), address as _, size) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn replace_text(address: usize, bytes: &[u8]) -> io::Result<()> {
        let guard = TextWriteGuard::new(address, bytes.len())?;
        // SAFETY: single-threaded startup before title threads run; patch covers complete
        // validated instructions and restores PAGE_EXECUTE_READ via guard.finish()/Drop.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), address as *mut u8, bytes.len());
        }
        guard.finish()
    }

    struct SavedText {
        address: usize,
        bytes: Vec<u8>,
    }

    impl SavedText {
        fn read(address: usize, len: usize) -> Self {
            let bytes = unsafe { std::slice::from_raw_parts(address as *const u8, len) }.to_vec();
            Self { address, bytes }
        }

        fn intact(&self) -> bool {
            Self::read(self.address, self.bytes.len()).bytes == self.bytes
                && mapped_with(self.address, self.bytes.len(), PAGE_EXECUTE_READ)
        }
    }

    #[derive(Debug)]
    struct PatchFailure {
        index: usize,
        source: io::Error,
        unrestored: Vec<usize>,
    }

    fn patch_all(
        patches: &[PreparedPatch],
        mut replace: impl FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> Result<(), PatchFailure> {
        let mut saved = Vec::with_capacity(patches.len());
        for (index, patch) in patches.iter().enumerate() {
            saved.push(SavedText::read(patch.entry_addr, patch.entry_patch.len()));
            if let Err(source) = replace(patch.entry_addr, &patch.entry_patch) {
                let unrestored = saved
                    .iter()
                    .rev()
                    .filter(|text| {
                        !text.intact()
                            && (replace(text.address, &text.bytes).is_err() || !text.intact())
                    })
                    .map(|text| text.address)
                    .collect();
                return Err(PatchFailure { index, source, unrestored });
            }
        }
        Ok(())
    }

    fn banner(spec: &str, default_on: bool, installed_rvas: &[String], skipped_rvas: &[String]) {
        tracing::info!(
            "LARP_XBOX_RIP active: installed={} skipped={} default_on={} spec={} installed_rvas={:?} skipped_rvas={:?}",
            installed_rvas.len(),
            skipped_rvas.len(),
            default_on,
            spec,
            installed_rvas,
            skipped_rvas
        );
    }

    pub(crate) fn log_exit_summary() {
        let (cached, streamed) = larp_recomp::xbox_rip::skin_counters();
        if cached != 0 || streamed != 0 {
            tracing::info!(
                cached_calls = cached,
                stream_calls = streamed,
                "xbox_rip skinning summary"
            );
        }
        let occlusion = larp_recomp::occlusion::counts();
        if occlusion.meshes != 0 || occlusion.tris_binned != 0 || occlusion.large_subtiles != 0 {
            tracing::info!(
                meshes = occlusion.meshes,
                tris_binned = occlusion.tris_binned,
                tile_writes = occlusion.tile_writes,
                large_subtiles = occlusion.large_subtiles,
                depth_blocks_written = occlusion.depth_blocks_written,
                depth_blocks_skipped = occlusion.depth_blocks_skipped,
                "xbox_rip occlusion summary"
            );
        }
    }

    pub(crate) fn install(image: &LoadedImage) -> Result<()> {
        let (spec, default_on) =
            resolve_spec(std::env::var("LARP_XBOX_RIP")).context("reading LARP_XBOX_RIP")?;
        if is_disabled_spec(Some(&spec)) {
            tracing::info!("LARP_XBOX_RIP off: installed=0 default_on=false spec={spec:?}");
            return Ok(());
        }

        let catalog = larp_recomp::xbox_rip::all_entries();
        let mut selected = match parse_spec(&spec, &catalog) {
            Ok(selected) => selected,
            Err(reason) => {
                tracing::warn!(spec = %spec, error = %reason, "LARP_XBOX_RIP: invalid spec");
                return Err(anyhow::anyhow!("{reason}")).context("LARP_XBOX_RIP");
            }
        };
        if selected.is_empty() {
            banner(&spec, default_on, &[], &[]);
            return Ok(());
        }

        selected.sort_by_key(|entry| entry.rva);

        let mut candidates = Vec::with_capacity(selected.len());
        let mut skipped_rvas = Vec::<String>::new();
        let mut last_end = 0usize;

        for entry in selected {
            match validate_candidate(image, entry) {
                Ok(candidate) => {
                    if candidate.entry_addr < last_end {
                        tracing::info!(
                            rva = format_args!("{:#x}", entry.rva),
                            name = entry.name,
                            reason = "overlaps a preceding patch window",
                            "LARP_XBOX_RIP: skipped"
                        );
                        skipped_rvas.push(format!("{:#x}", entry.rva));
                        continue;
                    }
                    last_end = candidate.entry_addr + candidate.patch_len;
                    candidates.push(candidate);
                }
                Err(reason) => {
                    tracing::info!(
                        rva = format_args!("{:#x}", entry.rva),
                        name = entry.name,
                        reason,
                        "LARP_XBOX_RIP: skipped"
                    );
                    skipped_rvas.push(format!("{:#x}", entry.rva));
                }
            }
        }

        if candidates.is_empty() {
            banner(&spec, default_on, &[], &skipped_rvas);
            return Ok(());
        }

        let slab_size = (candidates.len() * RELAY_STRIDE).next_multiple_of(PAGE_BYTES);
        let midpoint = candidates[candidates.len() / 2].entry_addr;
        let slab = Allocation::near(midpoint, slab_size)
            .context("allocating near RX relay slab for LARP_XBOX_RIP")?;

        // Pre-validate every rel32 displacement BEFORE mutating any .text byte.
        let mut prepared = Vec::with_capacity(candidates.len());
        for (idx, candidate) in candidates.into_iter().enumerate() {
            let relay_addr = slab.0 + idx * RELAY_STRIDE;
            let entry_patch = encode_entry_patch(
                candidate.entry_addr as u64,
                relay_addr as u64,
                candidate.patch_len,
            )
            .map_err(|reason| {
                anyhow::anyhow!(
                    "LARP_XBOX_RIP relay out of rel32 reach for {:#x} ({}): {reason}",
                    candidate.entry.rva,
                    candidate.entry.name
                )
            })?;
            prepared.push(PreparedPatch {
                entry: candidate.entry,
                entry_addr: candidate.entry_addr,
                relay_addr,
                relay_bytes: encode_relay(candidate.entry.func_ptr as u64),
                entry_patch,
            });
        }

        // Publish image base to larp-recomp BEFORE patching any .text entry.
        larp_recomp::xbox_rip::set_image_base(image.base());

        // Write relay stubs into the private RW slab, seal RX, and flush icache.
        // SAFETY: slab is a private writable allocation sized for all prepared entries.
        unsafe {
            for patch in &prepared {
                std::ptr::copy_nonoverlapping(
                    patch.relay_bytes.as_ptr(),
                    patch.relay_addr as *mut u8,
                    RELAY_STRIDE,
                );
            }
        }
        protect(slab.0, slab_size, PAGE_EXECUTE_READ)
            .context("sealing LARP_XBOX_RIP relay slab PAGE_EXECUTE_READ")?;
        flush_icache(slab.0, slab_size).context("flushing LARP_XBOX_RIP relay slab icache")?;

        if let Err(failure) = patch_all(&prepared, replace_text) {
            let patch = &prepared[failure.index];
            let rolled_back = failure.unrestored.is_empty();
            if !rolled_back {
                std::mem::forget(slab);
            }
            return Err(failure.source).with_context(|| {
                format!(
                    "patching .text for LARP_XBOX_RIP at {:#x} ({}): rolled_back={rolled_back} unrestored={:x?}",
                    patch.entry.rva, patch.entry.name, failure.unrestored
                )
            });
        }
        std::mem::forget(slab);

        let installed_rvas: Vec<String> =
            prepared.iter().map(|patch| format!("{:#x}", patch.entry.rva)).collect();
        banner(&spec, default_on, &installed_rvas, &skipped_rvas);
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use larp_recomp::xbox_rip::ReturnAbi;
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, VirtualAlloc};

        const STOCK: u8 = 0x53;

        struct Text(Allocation);

        impl Text {
            fn new(pages: usize) -> Self {
                let size = pages * PAGE_BYTES;
                let at = unsafe {
                    VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                } as usize;
                assert_ne!(at, 0);
                unsafe { std::ptr::write_bytes(at as *mut u8, STOCK, size) };
                protect(at, size, PAGE_EXECUTE_READ).unwrap();
                Self(Allocation(at))
            }

            fn at(&self, offset: usize) -> usize {
                self.0.0 + offset
            }

            fn patch(&self, offset: usize) -> PreparedPatch {
                PreparedPatch {
                    entry: RipEntry {
                        rva: offset as u32,
                        func_key: "test",
                        group: "test",
                        name: "test",
                        func_ptr: 1,
                        return_abi: ReturnAbi::Void,
                        needs_image_base: false,
                        live_verified_winner: false,
                    },
                    entry_addr: self.at(offset),
                    relay_addr: 0,
                    relay_bytes: [0; RELAY_STRIDE],
                    entry_patch: vec![0xe9, 1, 2, 3, 4, 0x90, 0x90],
                }
            }

            fn bytes(&self, pages: usize) -> Vec<u8> {
                SavedText::read(self.at(0), pages * PAGE_BYTES).bytes
            }
        }

        #[test]
        fn text_is_never_writable_and_executable() {
            let text = Text::new(2);
            let at = text.at(PAGE_BYTES - 3);
            let guard = TextWriteGuard::new(at, 7).unwrap();
            assert!(mapped_with(at, 7, PAGE_READWRITE));
            guard.finish().unwrap();
            assert!(mapped_with(at, 7, PAGE_EXECUTE_READ));
            drop(TextWriteGuard::new(at, 7).unwrap());
            assert!(mapped_with(at, 7, PAGE_EXECUTE_READ));
        }

        #[test]
        fn patches_every_entry_and_reseals_straddled_pages() {
            let text = Text::new(2);
            let patches = [text.patch(16), text.patch(PAGE_BYTES - 3), text.patch(PAGE_BYTES + 64)];
            patch_all(&patches, replace_text).unwrap();
            let mut expected = vec![STOCK; 2 * PAGE_BYTES];
            for patch in &patches {
                let offset = patch.entry_addr - text.at(0);
                expected[offset..offset + 7].copy_from_slice(&patch.entry_patch);
            }
            assert_eq!(text.bytes(2), expected);
            assert!(mapped_with(text.at(0), 2 * PAGE_BYTES, PAGE_EXECUTE_READ));
        }

        #[test]
        fn failure_at_any_entry_rolls_back_every_byte() {
            for failing in 0..3 {
                for written in [false, true] {
                    let text = Text::new(2);
                    let patches =
                        [text.patch(16), text.patch(PAGE_BYTES - 3), text.patch(PAGE_BYTES + 64)];
                    let mut calls = 0;
                    let failure = patch_all(&patches, |address, bytes| {
                        calls += 1;
                        if calls - 1 != failing {
                            return replace_text(address, bytes);
                        }
                        if written {
                            replace_text(address, bytes)?;
                        }
                        Err(io::Error::other("injected"))
                    })
                    .unwrap_err();
                    assert_eq!(failure.index, failing);
                    assert!(failure.unrestored.is_empty());
                    assert_eq!(calls, 1 + 2 * failing + usize::from(written));
                    assert_eq!(text.bytes(2), vec![STOCK; 2 * PAGE_BYTES]);
                    assert!(mapped_with(text.at(0), 2 * PAGE_BYTES, PAGE_EXECUTE_READ));
                }
            }
        }

        #[test]
        fn mapped_body_hash_refuses_mutated_rx_page_and_short_span() {
            let text = Text::new(1);
            assert!(verify_mapped_body_hash(PRERENDER_WORKER_RVA, text.at(0), PRERENDER_WORKER_BODY_LEN).is_err());
            assert!(verify_mapped_body_hash(PRERENDER_WORKER_RVA, text.at(0), PRERENDER_WORKER_BODY_LEN - 1).is_err());
            assert!(verify_mapped_body_hash(0x4de9760, text.at(0), 16).is_ok());
        }

        #[test]
        fn failed_rollback_names_the_entry_left_patched() {
            let text = Text::new(1);
            let patches = [text.patch(16), text.patch(64)];
            let mut calls = 0;
            let failure = patch_all(&patches, |address, bytes| {
                calls += 1;
                if calls == 1 { replace_text(address, bytes) } else { Err(io::Error::other("injected")) }
            })
            .unwrap_err();
            assert_eq!((failure.index, failure.unrestored), (1, vec![text.at(16)]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_recomp::xbox_rip::ReturnAbi;

    fn sample_catalog() -> Vec<RipEntry> {
        vec![
            RipEntry {
                rva: 0x4e8f440,
                func_key: "GAME+0x4e8f440",
                group: "wave1_live",
                name: "w1_live_a",
                func_ptr: 0x1000,
                return_abi: ReturnAbi::U64,
                needs_image_base: false,
                live_verified_winner: true,
            },
            RipEntry {
                rva: 0x4e94350,
                func_key: "GAME+0x4e94350",
                group: "wave1_live",
                name: "w1_live_b",
                func_ptr: 0x2000,
                return_abi: ReturnAbi::U8,
                needs_image_base: false,
                live_verified_winner: true,
            },
            RipEntry {
                rva: 0x47dc0,
                func_key: "GAME+0x47dc0",
                group: "recomp_lookup",
                name: "recomp_open_hash_lookup_u32",
                func_ptr: 0x3000,
                return_abi: ReturnAbi::U8,
                needs_image_base: false,
                live_verified_winner: false,
            },
            RipEntry {
                rva: 0x4de9760,
                func_key: "GAME+0x4de9760",
                group: "recomp_occlusion",
                name: "recomp_occ_transform_and_bin_mesh",
                func_ptr: 0x4000,
                return_abi: ReturnAbi::Void,
                needs_image_base: true,
                live_verified_winner: false,
            },
        ]
    }

    #[test]
    fn disabled_specs_return_empty() {
        let cat = sample_catalog();
        assert!(is_disabled_spec(None));
        for spec in ["", "  ", "0", " 0 ", "off", "OFF", "false", "FALSE", "none", "None"] {
            assert!(is_disabled_spec(Some(spec)), "spec={spec:?}");
            assert!(parse_spec(spec, &cat).unwrap().is_empty());
        }
        assert!(!is_disabled_spec(Some("winners")));
    }

    #[test]
    fn unset_defaults_to_winners_and_explicit_values_win() {
        assert_eq!(resolve_spec(Err(VarError::NotPresent)), Ok(("winners".to_owned(), true)));
        for spec in ["", "0", "off", "false", "none", "winners", "0x47dc0"] {
            assert_eq!(resolve_spec(Ok(spec.to_owned())), Ok((spec.to_owned(), false)));
        }
        let broken = VarError::NotUnicode("winners".into());
        assert_eq!(resolve_spec(Err(broken.clone())), Err(broken));
    }

    #[test]
    fn parse_spec_supports_winners_all_groups_hex_and_exclusions() {
        let cat = sample_catalog();

        let winners: Vec<u32> = parse_spec("winners", &cat)
            .unwrap()
            .into_iter()
            .map(|e| e.rva)
            .collect();
        assert_eq!(winners, vec![0x4e8f440, 0x4e94350]);

        let winners_excl: Vec<u32> = parse_spec("winners,-0x4e94350", &cat)
            .unwrap()
            .into_iter()
            .map(|e| e.rva)
            .collect();
        assert_eq!(winners_excl, vec![0x4e8f440]);

        let all_minus_occ: Vec<u32> = parse_spec("all,-recomp_occlusion", &cat)
            .unwrap()
            .into_iter()
            .map(|e| e.rva)
            .collect();
        assert_eq!(all_minus_occ, vec![0x4e8f440, 0x4e94350, 0x47dc0]);

        let union_hex: Vec<u32> = parse_spec("recomp_lookup,4de9760,0x4e8f440,-47dc0", &cat)
            .unwrap()
            .into_iter()
            .map(|e| e.rva)
            .collect();
        assert_eq!(union_hex, vec![0x4e8f440, 0x4de9760]);
    }

    #[test]
    fn parse_spec_reaches_explicit_only_bodies_by_rva_alone() {
        let mut cat = sample_catalog();
        cat.push(RipEntry {
            rva: 0x4e53470,
            func_key: "GAME+0x4e53470",
            group: "wave8a_live",
            name: "submit_ready_jobs",
            func_ptr: 0x5000,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        });
        let picks = |spec: &str| parse_spec(spec, &cat).unwrap().iter().any(|e| e.rva == 0x4e53470);
        for spec in ["winners", "all", "wave8a_live", "all,wave8a_live"] {
            assert!(!picks(spec), "{spec}");
        }
        assert!(picks("0x4e53470"));
        assert!(!picks("0x4e53470,-wave8a_live"));
    }

    #[test]
    fn default_catalog_resolves_winners_and_rejects_the_scheduler_body() {
        let catalog = larp_recomp::xbox_rip::all_entries();
        let (spec, default_on) = resolve_spec(Err(VarError::NotPresent)).unwrap();
        assert!(default_on && !is_disabled_spec(Some(&spec)));
        let mut winners: Vec<u32> = parse_spec(&spec, &catalog).unwrap().iter().map(|e| e.rva).collect();
        winners.sort_unstable();
        assert_eq!(winners, [0x4de9760, 0x4de98b0, 0x5283bf0, 0x534dba0]);
        assert_eq!(parse_spec("0x4e53470", &catalog).is_ok(), cfg!(feature = "experimental-xbox-rip"));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn parse_spec_selects_the_prerender_worker_with_winners_only_when_requested() {
        let catalog = larp_recomp::xbox_rip::all_entries();
        let winners = parse_spec("winners", &catalog).unwrap();
        assert!(winners.iter().all(|entry| entry.rva != 0x4eea9a0));
        let requested = parse_spec("winners,0x4eea9a0", &catalog).unwrap();
        assert_eq!(requested.len(), winners.len() + 1);
        assert!(requested.iter().any(|entry| entry.rva == 0x4eea9a0));
    }

    #[test]
    fn parse_spec_rejects_unknown_tokens_and_unknown_rvas() {
        let cat = sample_catalog();
        assert!(parse_spec("bogus_group", &cat).is_err());
        assert!(parse_spec("winners,typo", &cat).is_err());
        assert!(parse_spec("0xdeadbeef", &cat).is_err());
        assert!(parse_spec("winners,-0xdeadbeef", &cat).is_err());
        assert!(parse_spec("-", &cat).is_err());
    }

    #[test]
    fn relay_encoding_and_entry_patch_decode_cleanly() {
        let target = 0x7ff6_abcd_1234_5678u64;
        let relay = encode_relay(target);
        assert_eq!(&relay[0..6], &[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(&relay[6..14], &target.to_le_bytes());
        assert_eq!(&relay[14..16], &[0xcc, 0xcc]);

        let relay_ip = 0x1_4aa0_0000u64;
        let mut dec = Decoder::with_ip(64, &relay[..14], relay_ip, DecoderOptions::NONE);
        let instr = dec.decode();
        assert_eq!(instr.code(), Code::Jmp_rm64);
        assert_eq!(instr.ip_rel_memory_address(), relay_ip + 6);

        let entry_ip = 0x1_4050_0000u64;
        let patch = encode_entry_patch(entry_ip, relay_ip, 7).unwrap();
        assert_eq!(patch.len(), 7);
        assert_eq!(patch[0], 0xe9);
        assert_eq!(&patch[5..7], &[0x90, 0x90]);

        let mut entry_dec = Decoder::with_ip(64, &patch, entry_ip, DecoderOptions::NONE);
        let jmp = entry_dec.decode();
        assert_eq!(jmp.code(), Code::Jmp_rel32_64);
        assert_eq!(jmp.near_branch_target(), relay_ip);
        assert_eq!(entry_dec.decode().code(), Code::Nopd);
        assert_eq!(entry_dec.decode().code(), Code::Nopd);

        // Out-of-reach rel32 must fail cleanly.
        assert!(encode_entry_patch(0x1_0000_0000, 0x3_0000_0000, 5).is_err());
    }

    #[test]
    fn validate_patch_window_checks_unsafe_first_bytes_and_instruction_boundaries() {
        let entry = 0x1_4010_0000u64;
        // Normal prologue: push rbx (1); sub rsp, 0x20 (4) => exact 5 bytes, padded to 16.
        let mut good = vec![0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0x01];
        good.resize(16, 0x90);
        assert_eq!(validate_patch_window(&good, entry).unwrap(), 5);

        // 4-byte + 3-byte instruction boundary => 7-byte patch window.
        let mut seven = vec![0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x01];
        seven.resize(16, 0x90);
        assert_eq!(validate_patch_window(&seven, entry).unwrap(), 7);

        // Too short (< 16 bytes) rejected.
        assert!(validate_patch_window(&good[..15], entry).is_err());

        // Unsafe first bytes rejected.
        for bad_prefix in [
            [0xe9, 0x00, 0x00, 0x00, 0x00],
            [0xeb, 0x05, 0x90, 0x90, 0x90],
            [0xff, 0x25, 0x00, 0x00, 0x00],
            [0xcc, 0x90, 0x90, 0x90, 0x90],
            [0xc3, 0x90, 0x90, 0x90, 0x90],
            [0x0f, 0x0b, 0x90, 0x90, 0x90],
        ] {
            let mut buf = bad_prefix.to_vec();
            buf.resize(16, 0x90);
            assert!(
                validate_patch_window(&buf, entry).is_err(),
                "expected rejection for prefix {bad_prefix:02x?}"
            );
        }

        // Invalid x86-64 opcode (0x06 = push es, invalid in 64-bit mode) inside bytes 0..5.
        let mut invalid = vec![0x53, 0x06, 0x90, 0x90, 0x90];
        invalid.resize(16, 0x90);
        assert!(validate_patch_window(&invalid, entry).is_err());
    }

    #[test]
    fn check_internal_branches_rejects_jump_into_patch_interior_and_allows_entry_loop() {
        let entry = 0x1_4020_0000u64;
        // Bytes 0..5: push rbx (1); sub rsp, 0x20 (4) => patch_len = 5.
        // Byte 5..7: je -6 (0x74, 0xfa) -> target = (entry + 7) - 6 = entry + 1 (interior!)
        let mut bad = vec![0x53, 0x48, 0x83, 0xec, 0x20, 0x74, 0xfa];
        bad.resize(16, 0x90);
        let patch_len = validate_patch_window(&bad, entry).unwrap();
        assert_eq!(patch_len, 5);
        assert!(check_internal_branches(&bad, entry, patch_len).is_err());

        // Byte 5..7: jne -7 (0x75, 0xf9) -> target = (entry + 7) - 7 = entry (entry itself is OK).
        let mut loop_to_entry = vec![0x53, 0x48, 0x83, 0xec, 0x20, 0x75, 0xf9];
        loop_to_entry.resize(16, 0x90);
        assert!(check_internal_branches(&loop_to_entry, entry, patch_len).is_ok());

        // Byte 5..7: jmp +2 (0xeb, 0x02) -> forward jump outside patch window is OK.
        let mut forward = vec![0x53, 0x48, 0x83, 0xec, 0x20, 0xeb, 0x02];
        forward.resize(16, 0x90);
        assert!(check_internal_branches(&forward, entry, patch_len).is_ok());
    }

    #[test]
    fn prerender_worker_body_hash_rejects_mutated_bytes_and_wrong_length() {
        let body = [0x90u8; PRERENDER_WORKER_BODY_LEN];
        let digest = blake3::hash(&body).to_hex().to_string();
        assert!(verify_body_fingerprint(&body, PRERENDER_WORKER_BODY_LEN, &digest).is_ok());
        assert!(verify_body_fingerprint(&body[..PRERENDER_WORKER_BODY_LEN - 1], PRERENDER_WORKER_BODY_LEN, &digest).is_err());
        for index in [0, PRERENDER_WORKER_BODY_LEN / 2, PRERENDER_WORKER_BODY_LEN - 1] {
            let mut mutated = body;
            mutated[index] ^= 1;
            assert!(verify_body_fingerprint(&mutated, PRERENDER_WORKER_BODY_LEN, &digest).is_err());
        }
        assert!(verify_body_hash(PRERENDER_WORKER_RVA, &body).is_err());
        assert!(verify_body_hash(PRERENDER_WORKER_RVA, &body[..PRERENDER_WORKER_BODY_LEN - 1]).is_err());
        assert!(verify_body_hash(0x4de9760, &body).is_ok());
    }
}
