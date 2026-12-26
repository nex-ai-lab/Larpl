#![allow(dead_code)]
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const SCARLETT_SHA256: &str =
    "e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993";

pub const XBOX_DLLS: [&str; 10] = [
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
];

pub const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
pub const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
pub const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
pub const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
pub const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

pub const DD_EXPORT: usize = 0;
pub const DD_IMPORT: usize = 1;
pub const DD_EXCEPTION: usize = 3;
pub const DD_BASERELOC: usize = 5;
pub const DD_TLS: usize = 9;
pub const DD_IAT: usize = 12;

pub fn is_xbox_dll(name: &str) -> bool {
    XBOX_DLLS.iter().any(|x| x.eq_ignore_ascii_case(name))
}

const WINDOWS_DLLS: [&str; 9] = [
    "ADVAPI32.dll",
    "bcrypt.dll",
    "MFPlat.DLL",
    "MFReadWrite.dll",
    "MSVCP140.dll",
    "VCRUNTIME140.dll",
    "VCRUNTIME140_1.dll",
    "WINHTTP.dll",
    "WS2_32.dll",
];

pub fn is_windows_dll(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("api-ms-win-")
        || lower.starts_with("ext-ms-win-")
        || WINDOWS_DLLS.iter().any(|x| x.eq_ignore_ascii_case(name))
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionHeader {
    pub name: String,
    pub raw_name: [u8; 8],
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub size_of_raw_data: u32,
    pub pointer_to_raw_data: u32,
    pub characteristics: u32,
    pub header_offset: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct DataDir {
    pub rva: u32,
    pub size: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeFunction {
    pub begin_rva: u32,
    pub end_rva: u32,
    pub unwind_rva: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TlsDirectory {
    pub start_address_of_raw_data: u64,
    pub end_address_of_raw_data: u64,
    pub address_of_index: u64,
    pub index_rva: u32,
    pub address_of_callbacks: u64,
    pub callbacks_rva: Vec<u32>,
    pub size_of_zero_fill: u32,
    pub characteristics: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImportSymbol {
    pub iat_rva: u32,
    pub by_ordinal: bool,
    pub ordinal: Option<u16>,
    pub hint: Option<u16>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportDescriptor {
    pub original_first_thunk: u32,
    pub time_date_stamp: u32,
    pub forwarder_chain: u32,
    pub name_rva: u32,
    pub first_thunk: u32,
    pub dll_name: String,
    pub is_xbox: bool,
    pub symbols: Vec<ImportSymbol>,
}

#[derive(Debug, Clone)]
pub struct Pe64 {
    pub e_lfanew: usize,
    pub coff_offset: usize,
    pub opt_offset: usize,
    pub sec_table_offset: usize,
    pub machine: u16,
    pub num_sections: u16,
    pub size_of_optional_header: u16,
    pub characteristics: u16,
    pub entry_point_rva: u32,
    pub image_base: u64,
    pub section_alignment: u32,
    pub file_alignment: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub checksum: u32,
    pub num_rva_and_sizes: u32,
    pub data_dirs: Vec<DataDir>,
    pub sections: Vec<SectionHeader>,
}

#[inline]
pub fn read_u16(b: &[u8], off: usize) -> Result<u16> {
    let s: [u8; 2] = b
        .get(off..off + 2)
        .with_context(|| format!("u16 OOB at {off:#x}"))?
        .try_into()?;
    Ok(u16::from_le_bytes(s))
}

#[inline]
pub fn read_u32(b: &[u8], off: usize) -> Result<u32> {
    let s: [u8; 4] = b
        .get(off..off + 4)
        .with_context(|| format!("u32 OOB at {off:#x}"))?
        .try_into()?;
    Ok(u32::from_le_bytes(s))
}

#[inline]
pub fn read_u64(b: &[u8], off: usize) -> Result<u64> {
    let s: [u8; 8] = b
        .get(off..off + 8)
        .with_context(|| format!("u64 OOB at {off:#x}"))?
        .try_into()?;
    Ok(u64::from_le_bytes(s))
}

#[inline]
pub fn write_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

pub fn align_up(val: u32, align: u32) -> u32 {
    if align == 0 {
        return val;
    }
    (val + align - 1) & !(align - 1)
}

impl Pe64 {
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 0x100 || &data[0..2] != b"MZ" {
            bail!("not a PE file (missing MZ)");
        }
        let e_lfanew = read_u32(data, 0x3c)? as usize;
        if data.get(e_lfanew..e_lfanew + 4) != Some(b"PE\0\0") {
            bail!("invalid PE signature at {e_lfanew:#x}");
        }
        let coff_offset = e_lfanew + 4;
        let machine = read_u16(data, coff_offset)?;
        if machine != 0x8664 {
            bail!("unsupported COFF machine {machine:#x} (expected AMD64 0x8664)");
        }
        let num_sections = read_u16(data, coff_offset + 2)?;
        let size_of_optional_header = read_u16(data, coff_offset + 16)?;
        let characteristics = read_u16(data, coff_offset + 18)?;

        let opt_offset = coff_offset + 20;
        let opt_end = opt_offset + usize::from(size_of_optional_header);
        ensure!(size_of_optional_header >= 112 && opt_end <= data.len(),
            "truncated PE32+ optional header");
        let magic = read_u16(data, opt_offset)?;
        if magic != 0x20b {
            bail!("not PE32+ (magic {magic:#x})");
        }
        let entry_point_rva = read_u32(data, opt_offset + 16)?;
        let image_base = read_u64(data, opt_offset + 24)?;
        let section_alignment = read_u32(data, opt_offset + 32)?;
        let file_alignment = read_u32(data, opt_offset + 36)?;
        let size_of_image = read_u32(data, opt_offset + 56)?;
        let size_of_headers = read_u32(data, opt_offset + 60)?;
        let checksum = read_u32(data, opt_offset + 64)?;
        let num_rva_and_sizes = read_u32(data, opt_offset + 108)?;
        ensure!(num_rva_and_sizes as usize <= (opt_end - opt_offset - 112) / 8,
            "truncated PE data directories");

        let mut data_dirs = Vec::with_capacity(num_rva_and_sizes as usize);
        for i in 0..num_rva_and_sizes as usize {
            let off = opt_offset + 112 + i * 8;
            data_dirs.push(DataDir {
                rva: read_u32(data, off)?,
                size: read_u32(data, off + 4)?,
            });
        }

        let sec_table_offset = opt_offset + size_of_optional_header as usize;
        let mut sections = Vec::with_capacity(num_sections as usize);
        for i in 0..num_sections as usize {
            let off = sec_table_offset + i * 40;
            let raw_name: [u8; 8] = data
                .get(off..off + 8)
                .context("section header OOB")?
                .try_into()?;
            let name = String::from_utf8_lossy(
                &raw_name[..raw_name.iter().position(|&c| c == 0).unwrap_or(8)],
            )
            .into_owned();
            sections.push(SectionHeader {
                name,
                raw_name,
                virtual_size: read_u32(data, off + 8)?,
                virtual_address: read_u32(data, off + 12)?,
                size_of_raw_data: read_u32(data, off + 16)?,
                pointer_to_raw_data: read_u32(data, off + 20)?,
                characteristics: read_u32(data, off + 36)?,
                header_offset: off,
            });
        }

        Ok(Self {
            e_lfanew,
            coff_offset,
            opt_offset,
            sec_table_offset,
            machine,
            num_sections,
            size_of_optional_header,
            characteristics,
            entry_point_rva,
            image_base,
            section_alignment,
            file_alignment,
            size_of_image,
            size_of_headers,
            checksum,
            num_rva_and_sizes,
            data_dirs,
            sections,
        })
    }

    pub fn checksum_offset(&self) -> usize {
        self.opt_offset + 64
    }

    pub fn section(&self, name: &str) -> Option<&SectionHeader> {
        self.sections.iter().find(|s| s.name == name)
    }

    pub fn section_containing_rva(&self, rva: u32) -> Option<&SectionHeader> {
        self.sections.iter().find(|s| {
            let span = s.virtual_size.max(s.size_of_raw_data);
            rva >= s.virtual_address && rva < s.virtual_address.saturating_add(span)
        })
    }

    pub fn rva_to_offset(&self, rva: u32) -> Option<usize> {
        if rva < self.size_of_headers {
            return Some(rva as usize);
        }
        for s in &self.sections {
            let span = s.virtual_size.max(s.size_of_raw_data);
            if rva >= s.virtual_address && rva < s.virtual_address.saturating_add(span) {
                let delta = rva - s.virtual_address;
                if delta < s.size_of_raw_data {
                    return s.pointer_to_raw_data.checked_add(delta).map(|off| off as usize);
                }
                return None;
            }
        }
        None
    }

    pub fn read_cstr(&self, data: &[u8], rva: u32) -> Result<String> {
        let off = self
            .rva_to_offset(rva)
            .with_context(|| format!("cstr RVA {rva:#x} unmapped"))?;
        let remaining = if rva < self.size_of_headers {
            self.size_of_headers - rva
        } else {
            let section = self.section_containing_rva(rva).context("unmapped string section")?;
            section.size_of_raw_data - (rva - section.virtual_address)
        };
        let bytes = data.get(off..off + remaining as usize).context("truncated PE string section")?;
        let end = bytes
            .iter()
            .position(|&b| b == 0)
            .with_context(|| format!("unterminated cstr at RVA {rva:#x}"))?;
        Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
    }

    pub fn parse_pdata(&self, data: &[u8]) -> Result<Vec<RuntimeFunction>> {
        let dd = self
            .data_dirs
            .get(DD_EXCEPTION)
            .copied()
            .unwrap_or(DataDir { rva: 0, size: 0 });
        if dd.rva == 0 || dd.size == 0 {
            return Ok(Vec::new());
        }
        if dd.size % 12 != 0 {
            bail!(".pdata size {:#x} not multiple of 12", dd.size);
        }
        let off = self
            .rva_to_offset(dd.rva)
            .context(".pdata RVA unmapped")?;
        let count = (dd.size / 12) as usize;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = off + i * 12;
            out.push(RuntimeFunction {
                begin_rva: read_u32(data, base)?,
                end_rva: read_u32(data, base + 4)?,
                unwind_rva: read_u32(data, base + 8)?,
            });
        }
        Ok(out)
    }

    pub fn count_relocs(&self, data: &[u8]) -> Result<(usize, usize)> {
        self.visit_dir64(data, |_| Ok(()))
    }

    pub fn visit_dir64(&self, data: &[u8], mut visit: impl FnMut(u32) -> Result<()>) -> Result<(usize, usize)> {
        let dd = self
            .data_dirs
            .get(DD_BASERELOC)
            .copied()
            .unwrap_or(DataDir { rva: 0, size: 0 });
        if dd.rva == 0 || dd.size == 0 {
            return Ok((0, 0));
        }
        let start = self
            .rva_to_offset(dd.rva)
            .context(".reloc RVA unmapped")?;
        let end = start + dd.size as usize;
        let mut cur = start;
        let mut blocks = 0usize;
        let mut dir64 = 0usize;
        while cur + 8 <= end {
            let page_rva = read_u32(data, cur)?;
            let block_size = read_u32(data, cur + 4)? as usize;
            if block_size < 8 || cur + block_size > end {
                bail!("malformed .reloc block at off {cur:#x} size {block_size:#x}");
            }
            blocks += 1;
            let entries = (block_size - 8) / 2;
            for i in 0..entries {
                let word = read_u16(data, cur + 8 + i * 2)?;
                let kind = word >> 12;
                if kind == 10 {
                    visit(page_rva.checked_add(u32::from(word & 0xfff)).context("DIR64 overflow")?)?;
                    dir64 += 1;
                } else if kind != 0 {
                    bail!("unexpected reloc kind {kind} at off {cur:#x}");
                }
            }
            cur += block_size;
        }
        Ok((blocks, dir64))
    }

    pub fn parse_tls(&self, data: &[u8]) -> Result<Option<TlsDirectory>> {
        let dd = self
            .data_dirs
            .get(DD_TLS)
            .copied()
            .unwrap_or(DataDir { rva: 0, size: 0 });
        if dd.rva == 0 || dd.size == 0 {
            return Ok(None);
        }
        let off = self.rva_to_offset(dd.rva).context("TLS dir unmapped")?;
        let start_address_of_raw_data = read_u64(data, off)?;
        let end_address_of_raw_data = read_u64(data, off + 8)?;
        let address_of_index = read_u64(data, off + 16)?;
        let address_of_callbacks = read_u64(data, off + 24)?;
        let size_of_zero_fill = read_u32(data, off + 32)?;
        let characteristics = read_u32(data, off + 36)?;

        let index_rva = u32::try_from(address_of_index.wrapping_sub(self.image_base))
            .context("TLS AddressOfIndex outside image")?;
        let mut callbacks_rva = Vec::new();
        if address_of_callbacks >= self.image_base {
            let cb_rva = (address_of_callbacks - self.image_base) as u32;
            if let Some(mut cb_off) = self.rva_to_offset(cb_rva) {
                loop {
                    let va = read_u64(data, cb_off)?;
                    if va == 0 {
                        break;
                    }
                    callbacks_rva.push((va.wrapping_sub(self.image_base)) as u32);
                    cb_off += 8;
                }
            }
        }
        Ok(Some(TlsDirectory {
            start_address_of_raw_data,
            end_address_of_raw_data,
            address_of_index,
            index_rva,
            address_of_callbacks,
            callbacks_rva,
            size_of_zero_fill,
            characteristics,
        }))
    }

    pub fn parse_imports(&self, data: &[u8]) -> Result<Vec<ImportDescriptor>> {
        let dd = self
            .data_dirs
            .get(DD_IMPORT)
            .copied()
            .unwrap_or(DataDir { rva: 0, size: 0 });
        if dd.rva == 0 {
            return Ok(Vec::new());
        }
        let mut cur = self
            .rva_to_offset(dd.rva)
            .context("import directory RVA unmapped")?;
        let mut out = Vec::new();
        loop {
            let oft = read_u32(data, cur)?;
            let tds = read_u32(data, cur + 4)?;
            let fwd = read_u32(data, cur + 8)?;
            let name_rva = read_u32(data, cur + 12)?;
            let ft = read_u32(data, cur + 16)?;
            if oft == 0 && tds == 0 && fwd == 0 && name_rva == 0 && ft == 0 {
                break;
            }
            let dll_name = self.read_cstr(data, name_rva)?;
            let is_xbox = is_xbox_dll(&dll_name);
            let thunk_rva = if oft != 0 { oft } else { ft };
            let mut thunk_off = self
                .rva_to_offset(thunk_rva)
                .with_context(|| format!("thunk RVA {thunk_rva:#x} unmapped for {dll_name}"))?;
            let mut iat_rva = ft;
            let mut symbols = Vec::new();
            loop {
                let entry = read_u64(data, thunk_off)?;
                if entry == 0 {
                    break;
                }
                if (entry & (1u64 << 63)) != 0 {
                    symbols.push(ImportSymbol {
                        iat_rva,
                        by_ordinal: true,
                        ordinal: Some((entry & 0xffff) as u16),
                        hint: None,
                        name: None,
                    });
                } else {
                    let ibn_rva = (entry & 0x7fff_ffff) as u32;
                    let ibn_off = self
                        .rva_to_offset(ibn_rva)
                        .with_context(|| format!("IBN RVA {ibn_rva:#x} unmapped"))?;
                    let hint = read_u16(data, ibn_off)?;
                    let sym_name = self.read_cstr(data, ibn_rva + 2)?;
                    symbols.push(ImportSymbol {
                        iat_rva,
                        by_ordinal: false,
                        ordinal: None,
                        hint: Some(hint),
                        name: Some(sym_name),
                    });
                }
                thunk_off += 8;
                iat_rva += 8;
            }
            out.push(ImportDescriptor {
                original_first_thunk: oft,
                time_date_stamp: tds,
                forwarder_chain: fwd,
                name_rva,
                first_thunk: ft,
                dll_name,
                is_xbox,
                symbols,
            });
            cur += 20;
        }
        Ok(out)
    }

    pub fn next_section_rva(&self) -> u32 {
        let mut max_end = self.size_of_image;
        for s in &self.sections {
            let end = align_up(
                s.virtual_address + s.virtual_size.max(s.size_of_raw_data),
                self.section_alignment,
            );
            if end > max_end {
                max_end = end;
            }
        }
        align_up(max_end, self.section_alignment)
    }

    pub fn append_section(
        &mut self,
        data: &mut Vec<u8>,
        name: &str,
        payload: &[u8],
        characteristics: u32,
    ) -> Result<SectionHeader> {
        if name.len() > 8 {
            bail!("section name {name:?} > 8 bytes");
        }
        let new_hdr_off = self.sec_table_offset + (self.num_sections as usize) * 40;
        let first_section = self.sections.iter().filter(|sec| sec.size_of_raw_data != 0)
            .map(|sec| sec.pointer_to_raw_data as usize).min().unwrap_or(data.len());
        let header_limit = (self.size_of_headers as usize).min(data.len()).min(first_section);
        if new_hdr_off + 40 > header_limit {
            bail!(
                "no room in PE headers for new section ({new_hdr_off:#x} + 40 > {:#x})",
                header_limit
            );
        }
        if data[new_hdr_off..new_hdr_off + 40].iter().any(|&b| b != 0) {
            bail!("non-zero bytes at new section header offset {new_hdr_off:#x}");
        }
        ensure!(self.num_sections < 96, "no free Windows section slot");
        ensure!(self.file_alignment.is_power_of_two() && self.section_alignment.is_power_of_two(),
            "invalid PE section or file alignment");
        let raw_off = u32::try_from(data.len())?.checked_next_multiple_of(self.file_alignment)
            .context("PE file offset overflow")?;
        let virtual_size = u32::try_from(payload.len())?;
        let raw_size = virtual_size.max(1).checked_next_multiple_of(self.file_alignment)
            .context("PE raw size overflow")?;
        let mut end_rva = self.size_of_image;
        for section in &self.sections {
            let span = section.virtual_size.max(section.size_of_raw_data);
            end_rva = end_rva.max(section.virtual_address.checked_add(span).context("section RVA overflow")?);
        }
        let virtual_address = end_rva.checked_next_multiple_of(self.section_alignment)
            .context("new section RVA overflow")?;
        let new_size_of_image = virtual_address.checked_add(virtual_size.max(raw_size))
            .and_then(|end| end.checked_next_multiple_of(self.section_alignment))
            .context("SizeOfImage overflow")?;
        let raw_end = raw_off.checked_add(raw_size).context("new section raw end overflow")?;

        data.resize(raw_off as usize, 0);
        data.extend_from_slice(payload);
        data.resize(raw_end as usize, 0);

        let mut raw_name = [0u8; 8];
        raw_name[..name.len()].copy_from_slice(name.as_bytes());
        data[new_hdr_off..new_hdr_off + 8].copy_from_slice(&raw_name);
        write_u32(data, new_hdr_off + 8, virtual_size);
        write_u32(data, new_hdr_off + 12, virtual_address);
        write_u32(data, new_hdr_off + 16, raw_size);
        write_u32(data, new_hdr_off + 20, raw_off);
        write_u32(data, new_hdr_off + 24, 0);
        write_u32(data, new_hdr_off + 28, 0);
        write_u16(data, new_hdr_off + 32, 0);
        write_u16(data, new_hdr_off + 34, 0);
        write_u32(data, new_hdr_off + 36, characteristics);

        write_u16(data, self.coff_offset + 2, self.num_sections + 1);
        write_u32(data, self.opt_offset + 56, new_size_of_image);

        let sec = SectionHeader {
            name: name.to_owned(),
            raw_name,
            virtual_size,
            virtual_address,
            size_of_raw_data: raw_size,
            pointer_to_raw_data: raw_off,
            characteristics,
            header_offset: new_hdr_off,
        };
        self.num_sections += 1;
        self.size_of_image = new_size_of_image;
        self.sections.push(sec.clone());
        Ok(sec)
    }

    pub fn set_data_dir(&self, data: &mut [u8], idx: usize, rva: u32, size: u32) -> Result<()> {
        if idx >= self.num_rva_and_sizes as usize {
            bail!("data directory index {idx} out of range");
        }
        let off = self.opt_offset + 112 + idx * 8;
        write_u32(data, off, rva);
        write_u32(data, off + 4, size);
        Ok(())
    }

    pub fn recompute_checksum(&self, data: &mut [u8]) -> u32 {
        let off = self.checksum_offset();
        write_u32(data, off, 0);
        let sum = compute_pe_checksum(data, off);
        write_u32(data, off, sum);
        sum
    }
}

pub fn compute_pe_checksum(data: &[u8], checksum_off: usize) -> u32 {
    let mut sum: u64 = 0;
    let words = data.len().div_ceil(2);
    for i in 0..words {
        let off = i * 2;
        if off == checksum_off || off == checksum_off + 2 {
            continue;
        }
        let lo = data[off] as u64;
        let hi = if off + 1 < data.len() {
            data[off + 1] as u64
        } else {
            0
        };
        sum += lo | (hi << 8);
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum = (sum & 0xffff) + (sum >> 16);
    (sum as u32).wrapping_add(data.len() as u32)
}
