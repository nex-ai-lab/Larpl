#[path = "byte_patches.rs"]
mod byte_patches;
pub use byte_patches::BytePatches;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Audit {
    pub xbox_dll_imports: usize,
    pub hal_imports: usize,
    pub hal_descriptors: usize,
    pub bink_title_dll_imports: usize,
    pub nvi_section: bool,
}

fn take(bytes: &[u8], at: usize, len: usize) -> Result<&[u8]> {
    bytes
        .get(at..at.checked_add(len).context("PE offset overflow")?)
        .with_context(|| format!("truncated PE field at {at:#x} (size {len:#x})"))
}

fn word(bytes: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(take(bytes, at, 2)?.try_into()?))
}

fn dword(bytes: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(take(bytes, at, 4)?.try_into()?))
}

struct Section {
    va: u32,
    raw: usize,
    raw_size: u32,
    mapped_size: u32,
}

struct Pe<'a> {
    bytes: &'a [u8],
    sections: Vec<Section>,
    headers_size: u32,
    imports: (u32, u32),
    exports: (u32, u32),
    delay_imports: (u32, u32),
    text: Option<std::ops::Range<u32>>,
    nvpd: Option<std::ops::Range<u32>>,
    nvsr: Option<u32>,
    nvi_rva: Option<u32>,
    entry_rva: u32,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Import<T> {
    Name(T),
    Ordinal(u32),
}

struct Dependency<'a> {
    name: &'a str,
    lookup: u32,
    iat: u32,
}

struct Exports<'a> {
    base: u32,
    forwarders: std::ops::Range<u32>,
    addresses: &'a [u8],
    names: BTreeMap<&'a str, usize>,
}

impl Exports<'_> {
    fn address(&self, import: &Import<impl AsRef<str>>) -> Result<Option<u32>> {
        let index = match import {
            Import::Name(name) => self.names.get(name.as_ref()).copied(),
            Import::Ordinal(ordinal) => ordinal.checked_sub(self.base).map(|n| n as usize),
        };
        index.filter(|&index| index < self.addresses.len() / 4)
            .map(|index| dword(self.addresses, index * 4))
            .transpose()
    }
}

impl<'a> Pe<'a> {
    fn parse(bytes: &'a [u8], dll: bool) -> Result<Self> {
        ensure!(take(bytes, 0, 2)? == b"MZ", "missing MZ header");
        let pe = dword(bytes, 0x3c)? as usize;
        ensure!(take(bytes, pe, 4)? == b"PE\0\0", "missing PE signature");
        ensure!(word(bytes, pe + 4)? == 0x8664, "PE machine is not AMD64");
        let count = usize::from(word(bytes, pe + 6)?);
        ensure!(
            (1..=96).contains(&count),
            "invalid PE section count {count}"
        );
        let flags = word(bytes, pe + 22)?;
        ensure!(
            flags & 2 != 0 && (flags & 0x2000 != 0) == dll,
            "PE characteristics do not describe an AMD64 {}",
            if dll { "DLL" } else { "EXE" }
        );
        let opt_len = usize::from(word(bytes, pe + 20)?);
        let opt = take(bytes, pe + 24, opt_len)?;
        ensure!(
            opt.len() >= 112 && word(opt, 0)? == 0x20b,
            "missing PE32+ optional header"
        );
        let headers_size = dword(opt, 60)?;
        let table = pe + 24 + opt_len;
        ensure!(
            table + count * 40 <= headers_size as usize && headers_size as usize <= bytes.len(),
            "invalid SizeOfHeaders"
        );
        let dirs = dword(opt, 108)? as usize;
        ensure!(
            dirs <= (opt.len() - 112) / 8,
            "truncated PE data directories"
        );
        let imports = if dirs > 1 {
            (dword(opt, 120)?, dword(opt, 124)?)
        } else {
            (0, 0)
        };
        let exports = if dirs > 0 {
            (dword(opt, 112)?, dword(opt, 116)?)
        } else {
            (0, 0)
        };
        let delay_imports = if dirs > 13 {
            (dword(opt, 216)?, dword(opt, 220)?)
        } else {
            (0, 0)
        };
        let mut sections = Vec::with_capacity(count);
        let mut nvi_rva = None;
        let mut text = None;
        let mut nvpd = None;
        let mut nvsr = None;
        for idx in 0..count {
            let sec = take(bytes, table + idx * 40, 40)?;
            let va = dword(sec, 12)?;
            let raw_size = dword(sec, 16)?;
            let raw = dword(sec, 20)? as usize;
            let mapped_size = dword(sec, 8)?.max(raw_size);
            if raw_size != 0 {
                ensure!(raw >= headers_size as usize, "PE section overlaps headers");
                take(bytes, raw, raw_size as usize)?;
            }
            ensure!(
                va >= headers_size && va.checked_add(mapped_size).is_some(),
                "invalid PE section range at RVA {va:#x}"
            );
            if &sec[..8] == b".nvi\0\0\0\0" {
                let characteristics = dword(sec, 36)?;
                ensure!(
                    nvi_rva.is_none() && raw_size > 0 && characteristics & 0xe000_0000 == 0x6000_0000,
                    "invalid .nvi executable section"
                );
                nvi_rva = Some(va);
            }
            let backed = va..va + dword(sec, 8)?.min(raw_size);
            if &sec[..8] == b".text\0\0\0" {
                ensure!(text.replace(backed).is_none(), "duplicate .text");
            } else if &sec[..8] == b".nvpd\0\0\0" && dword(sec, 36)? == 0x4000_0040 {
                ensure!(nvpd.replace(backed).is_none(), "duplicate .nvpd");
            } else if &sec[..8] == b".nvsr\0\0\0" {
                ensure!(
                    nvsr.replace(va).is_none()
                        && dword(sec, 36)? == 0xc000_0040
                        && va.is_multiple_of(64)
                        && (16..=raw_size).contains(&dword(sec, 8)?),
                    "invalid .nvsr data section"
                );
            }
            sections.push(Section {
                va,
                raw,
                raw_size,
                mapped_size,
            });
        }
        sections.sort_by_key(|sec| sec.va);
        for pair in sections.windows(2) {
            ensure!(
                pair[0].va + pair[0].mapped_size <= pair[1].va,
                "overlapping PE sections"
            );
        }
        Ok(Self {
            bytes,
            sections,
            headers_size,
            imports,
            exports,
            delay_imports,
            text,
            nvpd,
            nvsr,
            nvi_rva,
            entry_rva: dword(opt, 16)?,
        })
    }

    fn mapped(&self, rva: u32) -> Result<&'a [u8]> {
        if rva < self.headers_size {
            return take(self.bytes, rva as usize, (self.headers_size - rva) as usize);
        }
        for sec in &self.sections {
            if let Some(delta) = rva.checked_sub(sec.va).filter(|&n| n < sec.raw_size) {
                return take(
                    self.bytes,
                    sec.raw + delta as usize,
                    (sec.raw_size - delta) as usize,
                );
            }
        }
        bail!("PE RVA {rva:#x} is not file-backed")
    }

    fn name(&self, rva: u32, skip: usize) -> Result<&'a str> {
        ensure!(rva != 0, "zero PE name RVA");
        let bytes = self.mapped(rva)?;
        let bytes = bytes.get(skip..).context("truncated PE import name")?;
        let end = bytes
            .iter()
            .take(4096)
            .position(|&x| x == 0)
            .context("unterminated PE import name")?;
        let name = &bytes[..end];
        ensure!(
            !name.is_empty() && name.iter().all(u8::is_ascii_graphic),
            "invalid PE import name"
        );
        Ok(std::str::from_utf8(name)?)
    }

    fn descriptors<const N: usize>(&self, (rva, size): (u32, u32)) -> Result<&'a [[u8; N]]> {
        if (rva, size) == (0, 0) {
            return Ok(&[]);
        }
        ensure!(rva != 0 && size as usize >= N, "invalid PE import directory");
        let table = take(self.mapped(rva)?, 0, size as usize)?.as_chunks::<N>().0;
        let end = table.iter().position(|row| row.iter().all(|&byte| byte == 0))
            .context("unterminated PE import descriptor table")?;
        Ok(&table[..end])
    }

    fn dll_name(&self, rva: u32) -> Result<&'a str> {
        let name = self.name(rva, 0)?;
        ensure!(!name.contains(['/', '\\', ':']), "invalid imported DLL name {name:?}");
        Ok(name)
    }

    fn dependencies(&self) -> Result<Vec<Dependency<'a>>> {
        let mut dependencies = Vec::new();
        for desc in self.descriptors::<20>(self.imports)? {
            dependencies.push(Dependency {
                name: self.dll_name(dword(desc, 12)?)?,
                lookup: dword(desc, 0)?,
                iat: dword(desc, 16)?,
            });
        }
        for desc in self.descriptors::<32>(self.delay_imports)? {
            ensure!(dword(desc, 0)? == 1, "PE64 delay-import descriptor must use RVAs");
            dependencies.push(Dependency {
                name: self.dll_name(dword(desc, 4)?)?,
                lookup: dword(desc, 16)?,
                iat: dword(desc, 12)?,
            });
        }
        Ok(dependencies)
    }

    fn import_symbols(&self, name: &str, ilt: u32, iat: u32) -> Result<Vec<Import<&'a str>>> {
        ensure!(iat != 0, "{name} has a zero FirstThunk");
        // The ILT is authoritative when present. The IAT may hold bound addresses.
        let entries = self.mapped(if ilt == 0 { iat } else { ilt })?;
        let mut imports = Vec::new();
        for entry in entries.as_chunks::<8>().0 {
            let thunk = u64::from_le_bytes(*entry);
            if thunk == 0 {
                ensure!(!imports.is_empty(), "{name} has an empty PE thunk table");
                take(self.mapped(iat)?, 0, (imports.len() + 1) * 8)?;
                return Ok(imports);
            }
            let import = if thunk >> 63 == 0 {
                Import::Name(self.name(u32::try_from(thunk).context("invalid import-name RVA")?, 2)?)
            } else {
                ensure!(thunk & 0x7fff_ffff_ffff_0000 == 0, "invalid ordinal import");
                Import::Ordinal(u32::from(thunk as u16))
            };
            imports.push(import);
        }
        bail!("{name} has an unterminated PE thunk table")
    }

    fn audit(&self, hal: &str) -> Result<(Audit, Vec<Import<&'a str>>)> {
        ensure!(self.nvi_rva.is_some(), "missing baked .nvi executable section");
        let mut forbidden = Vec::new();
        let mut hal_descriptors = 0;
        let mut hal_symbols = Vec::new();
        let mut bink_title_dll_imports = 0;
        for desc in self.descriptors::<20>(self.imports)? {
            let name = self.dll_name(dword(desc, 12)?)?;
            let name_lower = name.to_ascii_lowercase();
            if name_lower == "bink2scarlett.dll" {
                bink_title_dll_imports += 1;
            } else if is_xbox(&name_lower) {
                forbidden.push(name);
            }
            let imports = self.import_symbols(name, dword(desc, 0)?, dword(desc, 16)?)?;
            if name_lower == hal {
                hal_descriptors += 1;
                hal_symbols.extend(imports);
            }
        }
        ensure!(
            forbidden.is_empty(),
            "Xbox/Scarlett static DLL imports: {}",
            forbidden.join(", ")
        );
        ensure!(
            !hal_symbols.is_empty(),
            "missing {hal} static imports"
        );
        Ok((
            Audit {
                xbox_dll_imports: 0,
                hal_imports: hal_symbols.len(),
                hal_descriptors,
                bink_title_dll_imports,
                nvi_section: true,
            },
            hal_symbols,
        ))
    }

    fn export_table(&self) -> Result<Exports<'a>> {
        let (rva, size) = self.exports;
        ensure!(rva != 0 && size >= 40, "missing PE export directory");
        let end = rva
            .checked_add(size)
            .context("PE export directory range overflow")?;
        let dir = take(self.mapped(rva)?, 0, size as usize)?;
        let base = dword(dir, 16)?;
        let function_count = dword(dir, 20)? as usize;
        let name_count = dword(dir, 24)? as usize;
        ensure!(function_count > 0, "empty PE export address table");
        let functions = take(self.mapped(dword(dir, 28)?)?, 0, function_count * 4)?;
        let names = take(self.mapped(dword(dir, 32)?)?, 0, name_count * 4)?;
        let ordinals = take(self.mapped(dword(dir, 36)?)?, 0, name_count * 2)?;
        let mut by_name = BTreeMap::new();
        for i in 0..name_count {
            let ordinal_index = usize::from(word(ordinals, i * 2)?);
            let name = self.name(dword(names, i * 4)?, 0)?;
            ensure!(
                ordinal_index < function_count && by_name.insert(name, ordinal_index).is_none(),
                "invalid PE export {name:?}"
            );
        }
        Ok(Exports { base, forwarders: rva..end, addresses: functions, names: by_name })
    }

    fn verify_exports(&self, imports: &[Import<&str>]) -> Result<()> {
        let exports = self.export_table()?;
        for import in imports {
            let addr = exports.address(import)?
                .with_context(|| format!("the HAL is missing export {import:?}"))?;
            ensure!(
                addr != 0 && !exports.forwarders.contains(&addr),
                "HAL export {import:?} is absent or forwarded"
            );
            self.mapped(addr)
                .with_context(|| format!("invalid HAL export address for {import:?}"))?;
        }
        Ok(())
    }
}

fn is_xbox(name: &str) -> bool {
    // scarlett-gut's ten source DLLs plus known console aliases.
    matches!(
        name,
        "xmem.dll"
            | "d3d12_xs.dll"
            | "xboxbvhbuilder.dll"
            | "acphal.dll"
            | "xapu.dll"
            | "chad.dll"
            | "xg_xs.dll"
            | "xcrdapi.dll"
            | "gameinput.dll"
            | "amd_fidelityfx_loader_xbox.dll"
            | "xg.dll"
            | "xgameplatform.dll"
            | "pixevents.dll"
            | "xsystem.dll"
            | "xam.dll"
            | "xboxkrnl.dll"
    ) || (name.ends_with(".dll")
        && (name.contains("scarlett") || name.contains("xbox") || name.ends_with("_xs.dll")))
}

fn local_dependency<'a>(dlls: &'a BTreeMap<String, PathBuf>, importer: &Path, name: &str, rehost_http: bool, rehost_bink: bool) -> Result<Option<&'a PathBuf>> {
    let lower = name.to_ascii_lowercase();
    ensure!(!rehost_http || !name.eq_ignore_ascii_case(crate::manifest::HTTP),
        "{} imports prohibited HTTP DLL {name}", importer.display());
    ensure!(!is_xbox(&lower) || (!rehost_bink && lower == "bink2scarlett.dll"),
        "{} imports Xbox platform DLL {name}", importer.display());
    Ok(dlls.get(&lower))
}

fn forwarder(value: &str) -> Result<(String, Import<String>)> {
    let (module, symbol) = value.rsplit_once('.').context("invalid PE export forwarder")?;
    ensure!(!module.is_empty() && !module.contains(['/', '\\', ':']) && !symbol.is_empty(),
        "invalid PE export forwarder {value:?}");
    let dll = if module.to_ascii_lowercase().ends_with(".dll") {
        module.to_owned()
    } else {
        format!("{module}.dll")
    };
    let symbol = if let Some(ordinal) = symbol.strip_prefix('#') {
        Import::Ordinal(ordinal.parse().context("invalid PE forwarder ordinal")?)
    } else {
        Import::Name(symbol.to_owned())
    };
    Ok((dll, symbol))
}

/// Traverse ordinary and delay-load imports. The direct runtime is also a root
/// because the HAL opens it explicitly after Windows finishes loader startup.
pub fn audit_app_local(root: &Path, title: &str, runtime: Option<&str>, rehost_http: bool, rehost_bink: bool) -> Result<()> {
    let mut dlls = BTreeMap::new();
    let mut directories = vec![root.to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let meta = fs::symlink_metadata(entry.path())?;
            if meta.is_dir() && crate::manifest::is_plain(&meta) {
                directories.push(entry.path());
            }
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            ensure!(!rehost_http || !name.eq_ignore_ascii_case(crate::manifest::HTTP),
                "HTTP DLL in installation: {}", entry.path().display());
            ensure!(!is_xbox(&name) || (!rehost_bink && name == "bink2scarlett.dll"),
                "Xbox platform DLL in installation: {}", entry.path().display());
            if directory == root && name.ends_with(".dll") {
                ensure!(dlls.insert(name, entry.path()).is_none(),
                    "ambiguous case-insensitive app-local DLL name: {}", entry.path().display());
            }
        }
    }

    let mut visited = BTreeSet::new();
    let mut visited_bindings = BTreeSet::new();
    let mut pending = vec![(root.join(title), false, Vec::new())];
    if let Some(runtime) = runtime {
        pending.push((root.join(runtime), true, Vec::new()));
    }
    while let Some((path, dll, mut bindings)) = pending.pop() {
        let first_visit = visited.insert(path.clone());
        bindings.retain(|binding: &Import<String>| visited_bindings.insert((path.clone(), binding.clone())));
        if !first_visit && bindings.is_empty() {
            continue;
        }
        let meta = fs::symlink_metadata(&path)?;
        ensure!(meta.is_file() && crate::manifest::is_plain(&meta),
            "app-local dependency is not a plain file: {}", path.display());
        let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let pe = Pe::parse(&bytes, dll).with_context(|| format!("parsing {}", path.display()))?;
        if first_visit {
            let deps = pe.dependencies().with_context(|| format!("reading imports of {}", path.display()))?;
            for dep in deps {
                if let Some(local) = local_dependency(&dlls, &path, dep.name, rehost_http, rehost_bink)? {
                    let symbols = pe.import_symbols(dep.name, dep.lookup, dep.iat)?
                        .into_iter().map(|import| match import {
                            Import::Name(name) => Import::Name(name.to_owned()),
                            Import::Ordinal(ordinal) => Import::Ordinal(ordinal),
                        }).collect();
                    pending.push((local.clone(), true, symbols));
                }
            }
        }
        if !bindings.is_empty() && pe.exports != (0, 0) {
            let exports = pe.export_table().with_context(|| format!("reading exports of {}", path.display()))?;
            for import in bindings {
                if let Some(address) = exports.address(&import)?
                    && exports.forwarders.contains(&address)
                {
                    let (name, symbol) = forwarder(pe.name(address, 0)?)?;
                    if let Some(local) = local_dependency(&dlls, &path, &name, rehost_http, rehost_bink)? {
                        pending.push((local.clone(), true, vec![symbol]));
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn check_bink_rehost(bink: &Path, hal: &Path, hal_name: &str) -> Result<()> {
    let bytes = fs::read(bink)?;
    let pe = Pe::parse(&bytes, true)?;
    let mut bindings = Vec::new();
    for desc in pe.descriptors::<20>(pe.imports)? {
        let name = pe.dll_name(dword(desc, 12)?)?;
        if name.eq_ignore_ascii_case(hal_name) {
            bindings.extend(pe.import_symbols(name, dword(desc, 0)?, dword(desc, 16)?)?);
        }
    }
    ensure!(
        bindings.iter().any(|entry| matches!(entry, Import::Name("XMemAlloc")))
            && bindings.iter().any(|entry| matches!(entry, Import::Name("XMemFree"))),
        "Bink2Scarlett.dll must import XMemAlloc and XMemFree from {hal_name}"
    );
    Pe::parse(&fs::read(hal)?, true)?.verify_exports(&bindings)
}

pub fn audit_exe(path: &Path, hal: &str) -> Result<Audit> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Pe::parse(&bytes, false)
        .and_then(|pe| pe.audit(hal).map(|(summary, _)| summary))
        .with_context(|| format!("auditing {}", path.display()))
}

pub fn baked_subrender_arrays(title: &Path) -> Result<Option<(u32, usize)>> {
    let bytes = fs::read(title).with_context(|| format!("reading {}", title.display()))?;
    let pe = Pe::parse(&bytes, false)?;
    let Some(rva) = pe.nvsr else { return Ok(None) };
    let marker = take(pe.mapped(rva)?, 0, 16)?;
    ensure!(&marker[..8] == b"NVISR01\0" && dword(marker, 8)? == 8, "invalid .nvsr marker");
    Ok(Some((rva, dword(marker, 12)? as usize)))
}

pub fn audit_hal_bindings(title: &Path, hal: &Path, hal_name: &str) -> Result<BTreeSet<String>> {
    let exe = fs::read(title).with_context(|| format!("reading {}", title.display()))?;
    let (_, imports) = Pe::parse(&exe, false)?.audit(hal_name)?;
    let dll = fs::read(hal).with_context(|| format!("reading {}", hal.display()))?;
    Pe::parse(&dll, true)?
        .verify_exports(&imports)
        .with_context(|| format!("checking all HAL imports against {}", hal.display()))?;
    Ok(imports
        .into_iter()
        .filter_map(|import| match import {
            Import::Name(name) if name.starts_with("nvi_sga_") => Some(name.to_owned()),
            _ => None,
        })
        .collect())
}

pub fn check_sga_registrar(hal: &Path) -> Result<()> {
    check_export(hal, "nvi_hal_register_sga157_v1")
        .context("the full SGA package requires the HAL registration ABI")
}

// These are resolved by the runtime at startup, outside the EXE import table.
pub fn check_cut1_registration(hal: &Path) -> Result<()> {
    let dll = fs::read(hal).with_context(|| format!("reading {}", hal.display()))?;
    Pe::parse(&dll, true)?.verify_exports(&[
        "nvi_hal_register_sga154_v1",
        "nvi_hal_extra_abi_version",
        "nvi_hal_extra_slot_count",
        "nvi_hal_extra_continuation_rva",
        "nvi_hal_register_extra_detours",
        "nvi_hal_configure_boot_v1",
        "nvi_hal_register_backend",
        "nvi_hal_register_hc_v1",
        "nvi_hal_register_bink_v1",
    ].map(Import::Name)).context("Cut 1 HAL registration ABI mismatch")
}

pub fn check_direct_hal(hal: &Path) -> Result<()> {
    check_export(hal, "nvi_hal_init_direct")
}

pub fn check_direct_runtime(runtime: &Path) -> Result<()> {
    check_export(runtime, "nvi_runtime_init_v1")
}

fn check_export(path: &Path, symbol: &str) -> Result<()> {
    let dll = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Pe::parse(&dll, true)?.verify_exports(&[Import::Name(symbol)])
        .with_context(|| format!("checking {symbol} in {}", path.display()))
}

pub fn check_direct_title(
    title: &Path,
    hal: &str,
    readonly: bool,
    rehost_http: bool,
    rehost_bink: bool,
    keep_tls_index0: bool,
    pc_cut1: bool,
) -> Result<()> {
    let bytes = fs::read(title).with_context(|| format!("reading {}", title.display()))?;
    let pe = Pe::parse(&bytes, false)?;
    let (audit, imports) = pe.audit(hal)?;
    let expected = if rehost_http {
        ensure!(readonly && audit.hal_descriptors == 12 + usize::from(rehost_bink)
            && audit.bink_title_dll_imports == usize::from(!rehost_bink),
            "unexpected offline HTTP image layout");
        let deps = pe.dependencies()?;
        let http = deps.iter().find(|dep| dep.iat == 0x0679_3ff0)
            .context("missing HTTP import table")?;
        ensure!(http.name.eq_ignore_ascii_case(hal) && http.lookup == 0x0679_2b78,
            "HTTP imports do not bind to the HAL at their retail slots");
        let symbols = pe.import_symbols(http.name, http.lookup, http.iat)?;
        ensure!(symbols.len() == 38 && symbols.iter().collect::<BTreeSet<_>>().len() == 38
            && symbols.iter().all(|s| matches!(s, Import::Name(name) if name.starts_with("HC"))),
            "expected 38 distinct named HC imports");
        if rehost_bink {
            let bink = deps.iter().find(|dep| dep.iat == 0x0679_41c0)
                .context("missing Bink import table")?;
            ensure!(bink.name.eq_ignore_ascii_case(hal) && bink.lookup == 0x0679_2d48,
                "Bink imports do not bind to the HAL at their retail slots");
            let symbols = pe.import_symbols(bink.name, bink.lookup, bink.iat)?;
            ensure!(symbols.len() == 23 && symbols.iter().collect::<BTreeSet<_>>().len() == 23
                && symbols.iter().all(|s| matches!(s, Import::Name(name) if name.starts_with("Bink"))),
                "expected 23 distinct named Bink imports");
            if pc_cut1 { 657 } else { 655 }
        } else {
            632
        }
    } else if readonly {
        594
    } else {
        207
    };
    ensure!(audit.hal_imports == expected && imports.iter().filter(|import|
        matches!(import, Import::Name("nvi_hal_init_direct"))).count() == 1,
        "direct image requires {expected} HAL imports including nvi_hal_init_direct");
    let nvi = pe.nvi_rva.context("missing direct .nvi section")?;
    let section = pe.sections.iter().find(|sec| sec.va == nvi).context("missing .nvi range")?;
    let header = take(pe.mapped(nvi)?, 16, 16)?;
    let shim_len = if keep_tls_index0 { 37 } else { 28 };
    ensure!(&header[..8] == b"NVIENT01" && dword(header, 8)? == 0x56a1ec8
        && dword(header, 12)? == pe.entry_rva && pe.entry_rva.is_multiple_of(16)
        && pe.entry_rva.checked_sub(nvi).and_then(|off| off.checked_add(shim_len))
            .is_some_and(|end| end <= section.raw_size),
        "direct image entry header differs from the PE entry");
    if keep_tls_index0 {
        let shim_off = (pe.entry_rva - nvi) as usize;
        let shim = take(pe.mapped(nvi)?, shim_off, 37)?;
        ensure!(
            shim[0..6] == [0x48, 0x83, 0xec, 0x28, 0x83, 0x3d]
                && shim[10..13] == [0x00, 0x75, 0x15]
                && shim[34..37] == [0xcc, 0x0f, 0x0b],
            "keep-index0 direct image entry shim is missing the _tls_index == 0 startup guard"
        );
    }
    Ok(())
}

pub fn check_header(path: &Path, dll: bool) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Pe::parse(&bytes, dll)
        .with_context(|| format!("checking PE64 header of {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{pe_fixture, sga_hal_fixture, sga_title_fixture, subrender_title_fixture};

    #[test]
    fn cut1_rejects_a_legacy_or_incomplete_registrar() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("larp_hal.dll");
        fs::write(&path, sga_hal_fixture("nvi_hal_register_sga157_v1")).unwrap();
        check_sga_registrar(&path).unwrap();
        let err = check_cut1_registration(&path).unwrap_err();
        assert!(format!("{err:#}").contains("nvi_hal_register_sga154_v1"));
        fs::write(&path, sga_hal_fixture("nvi_hal_register_sga154_v1")).unwrap();
        let err = check_cut1_registration(&path).unwrap_err();
        assert!(format!("{err:#}").contains("nvi_hal_extra_abi_version"));
    }

    fn subrender_arrays(title: &[u8]) -> Result<Option<(u32, usize)>> {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("larp.exe");
        fs::write(&path, title).unwrap();
        baked_subrender_arrays(&path)
    }

    #[test]
    fn reads_the_nvsr_marker_and_rejects_a_malformed_section_or_marker() {
        let valid = subrender_title_fixture(0xc000_0040, 52);
        assert_eq!(subrender_arrays(&pe_fixture(&[], false)).unwrap(), None);
        assert_eq!(subrender_arrays(&valid).unwrap(), Some((0x2000, 52)));

        let section = 0x1b0;
        let mut duplicate = valid.clone();
        duplicate[0x86..0x88].copy_from_slice(&3_u16.to_le_bytes());
        duplicate.copy_within(section..section + 40, section + 40);
        let mut unbacked = valid.clone();
        unbacked[section + 8..section + 12].copy_from_slice(&0x201_u32.to_le_bytes());
        let mut headerless = valid.clone();
        headerless[section + 8..section + 12].copy_from_slice(&15_u32.to_le_bytes());
        let mut misaligned = valid.clone();
        misaligned[section + 12..section + 16].copy_from_slice(&0x2020_u32.to_le_bytes());
        for title in [
            duplicate,
            unbacked,
            headerless,
            misaligned,
            subrender_title_fixture(0x6000_0020, 52),
            subrender_title_fixture(0x4000_0040, 52),
            subrender_title_fixture(0xe000_0040, 52),
        ] {
            let error = subrender_arrays(&title).unwrap_err();
            assert!(error.to_string().contains("invalid .nvsr data section"), "{error}");
        }

        let mut magic = valid.clone();
        magic[0x1206] = b'2';
        let mut capacity = valid.clone();
        capacity[0x1208] = 16;
        for title in [magic, capacity] {
            let error = subrender_arrays(&title).unwrap_err();
            assert!(error.to_string().contains("invalid .nvsr marker"), "{error}");
        }
    }

    #[test]
    fn follows_a_bound_export_forwarder_to_an_app_local_dll() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::write(root.join("larp.exe"), pe_fixture(&["First.dll"], false)).unwrap();
        let mut first = sga_hal_fixture("Dummy");
        first[0x430..0x434].copy_from_slice(&0x1270_u32.to_le_bytes());
        first[0x470..0x47d].copy_from_slice(b"Second.Dummy\0");
        fs::write(root.join("First.dll"), first).unwrap();
        fs::write(root.join("Second.dll"), pe_fixture(&["xmem.dll"], true)).unwrap();
        let error = audit_app_local(root, "larp.exe", None, false, false).unwrap_err();
        assert!(error.to_string().contains("Second.dll imports Xbox platform DLL xmem.dll"));
    }

    #[test]
    fn validates_present_export_and_rejects_forwarder() {
        let title = sga_title_fixture();
        let (_, imports) = Pe::parse(&title, false).unwrap().audit("larp_hal.dll").unwrap();
        let mut hal = sga_hal_fixture("nvi_sga_a1");
        Pe::parse(&hal, true)
            .unwrap()
            .verify_exports(&imports)
            .unwrap();
        hal[0x430..0x434].copy_from_slice(&0x1270_u32.to_le_bytes());
        let error = Pe::parse(&hal, true)
            .unwrap()
            .verify_exports(&imports)
            .unwrap_err();
        assert!(error.to_string().contains("forwarded"));
    }

    #[test]
    fn clean_hal_and_system_imports() {
        let data = pe_fixture(
            &["KERNEL32.dll", "LARP_HAL.DLL", "Bink2Scarlett.dll"],
            false,
        );
        let (audit, _) = Pe::parse(&data, false).unwrap().audit("larp_hal.dll").unwrap();
        assert_eq!((audit.xbox_dll_imports, audit.hal_imports), (0, 1));
        assert_eq!(audit.bink_title_dll_imports, 1);
    }

    #[test]
    fn a_title_is_audited_against_the_hal_name_of_its_own_generation() {
        for (imported, other) in [("larp_hal.dll", "native_vi_hal.dll"), ("native_vi_hal.dll", "larp_hal.dll")] {
            let title = pe_fixture(&[imported], false);
            let pe = Pe::parse(&title, false).unwrap();
            assert_eq!(pe.audit(imported).unwrap().0.hal_imports, 1);
            assert!(pe.audit(other).unwrap_err().to_string().contains(&format!("missing {other}")));
        }
    }

    #[test]
    fn rejects_forbidden_dlls_case_insensitively() {
        for dll in [
            "xg.dll",
            "D3D12_XS.DLL",
            "xgameplatform.dll",
            "pixevents.dll",
            "foo_scarlett.dll",
        ] {
            let data = pe_fixture(&["larp_hal.dll", dll], false);
            let error = Pe::parse(&data, false).unwrap().audit("larp_hal.dll").unwrap_err();
            assert!(error.to_string().contains(dll));
        }
    }

    #[test]
    fn rejects_missing_hal_and_invalid_descriptor_name_rva() {
        let mut data = pe_fixture(&["kernel32.dll"], false);
        assert!(
            Pe::parse(&data, false)
                .unwrap()
                .audit("larp_hal.dll")
                .unwrap_err()
                .to_string()
                .contains("missing larp_hal.dll")
        );
        data[0x20c..0x210].copy_from_slice(&0xffff_fff0_u32.to_le_bytes());
        assert!(
            Pe::parse(&data, false)
                .unwrap()
                .audit("larp_hal.dll")
                .unwrap_err()
                .to_string()
                .contains("not file-backed")
        );
    }

    #[test]
    fn rehost_rejects_http_dependencies_and_leftover_files_only_when_requested() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let title = "larp.exe";
        fs::write(root.join(title), pe_fixture(&["First.dll"], false)).unwrap();
        fs::write(root.join("First.dll"), pe_fixture(&["libHTTPclient.gdk.DLL"], true)).unwrap();
        audit_app_local(root, title, None, false, false).unwrap();
        let error = audit_app_local(root, title, None, true, false).unwrap_err();
        assert!(error.to_string().contains("imports prohibited HTTP DLL"));
        fs::write(root.join("First.dll"), pe_fixture(&["kernel32.dll"], true)).unwrap();
        audit_app_local(root, title, None, true, false).unwrap();
        fs::create_dir(root.join("game")).unwrap();
        fs::write(root.join("game/LIBHTTPCLIENT.GDK.DLL"), []).unwrap();
        let error = audit_app_local(root, title, None, true, false).unwrap_err();
        assert!(error.to_string().contains("HTTP DLL in installation"));
    }

    #[test]
    fn rehost_bink_rejects_transitive_imports_and_nested_leftovers() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let title = "larp.exe";
        fs::write(root.join(title), pe_fixture(&["First.dll"], false)).unwrap();
        fs::write(root.join("First.dll"), pe_fixture(&["BINK2SCARLETT.dll"], true)).unwrap();
        audit_app_local(root, title, None, true, false).unwrap();
        let error = audit_app_local(root, title, None, true, true).unwrap_err();
        assert!(error.to_string().contains("imports Xbox platform DLL BINK2SCARLETT.dll"));
        fs::write(root.join("First.dll"), pe_fixture(&["kernel32.dll"], true)).unwrap();
        audit_app_local(root, title, None, true, true).unwrap();
        fs::create_dir(root.join("game")).unwrap();
        fs::write(root.join("game/Bink2Scarlett.DLL"), []).unwrap();
        let error = audit_app_local(root, title, None, true, true).unwrap_err();
        assert!(error.to_string().contains("Xbox platform DLL in installation"));
    }

    #[test]
    fn walks_case_insensitive_import_cycles_and_delay_loads() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let first = pe_fixture(&["BASE.dll"], false);
        fs::write(root.join("larp.exe"), first).unwrap();
        fs::write(root.join("base.DLL"), pe_fixture(&["Next.DlL"], true)).unwrap();
        fs::write(root.join("Next.dll"), pe_fixture(&["base.dll", "kernel32.dll"], true)).unwrap();
        audit_app_local(root, "larp.exe", None, false, false).unwrap();

        let mut next = pe_fixture(&["base.dll"], true);
        let opt = 0x98;
        for (offset, value) in [(opt + 216, 0x1600_u32), (opt + 220, 64), (0x800, 1), (0x804, 0x1680)] {
            next[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        next[0x880..0x890].copy_from_slice(b"D3D12_XS.DLL\0\0\0\0");
        fs::write(root.join("Next.dll"), next).unwrap();
        let error = audit_app_local(root, "larp.exe", None, false, false).unwrap_err();
        assert!(error.to_string().contains("Next.dll imports Xbox platform DLL D3D12_XS.DLL"));
    }
}
