//! Offline port of larp-loader::relocate for the pinned retail subrender table.
mod table;

use anyhow::{Context, Result, bail, ensure};
use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind, Register};
use serde::{Deserialize, Serialize};

use crate::{
    byte_patches::{BytePatches, sga157},
    patcher::{DetourEntry, PatchedRange, visit_text_range},
    pe::{
        IMAGE_SCN_MEM_EXECUTE, Pe64, RuntimeFunction, SCARLETT_SHA256, read_u32, read_u64,
        sha256_hex, write_u32,
    },
};
use table::TABLES;

pub const FLAGS: u32 = 0xc0000040;
const CAPACITY: u32 = 8;
const MAGIC: &[u8; 8] = b"NVISR01\0";

enum By {
    Slot,
    Worker,
    Thread,
    Rank,
}

struct Table {
    name: &'static str,
    rva: u32,
    len: u32,
    stride: u32,
    by: By,
    sites: u32,
    extra: &'static [u32],
    fields: &'static [(u32, i32)],
}

impl Table {
    fn room(&self) -> u32 {
        // apps/larp uses the highest *available* index (21..=25), even
        // though at most three added workers are active. Only grow the last row.
        let (built, all) = match self.by {
            By::Slot => (6, 25 + 2),
            By::Worker => (5, 25 + 1),
            By::Thread | By::Rank => (5, 16),
        };
        self.len + (all - built) * self.stride
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Array {
    name: String,
    original_rva: u32,
    new_rva: u32,
    len: u32,
    room: u32,
    sites: u32,
    expected: u32,
    extra: usize,
    fields: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Summary {
    pub rva: u32,
    pub capacity: u32,
    pub arrays: Vec<Array>,
    pub displacements: usize,
}

impl Summary {
    pub fn reset_array(&self) -> Result<u32> {
        self.arrays.iter().find(|a| a.original_rva == 0x9c3b770 && a.room == 104)
            .map(|a| a.new_rva).context("missing expanded reset table")
    }
}

pub struct Bake {
    pub payload: Vec<u8>,
    pub summary: Summary,
    sites: Vec<Site>,
}

#[derive(Debug)]
struct Site {
    ip: u32,
    len: u32,
    field: u32,
    table: usize,
    // None for the explicit object-relative fields.
    target: Option<u32>,
    before: i32,
    after: i32,
}

fn displacement(before: i32, old: u32, new: u32) -> Result<i32> {
    i32::try_from(i64::from(before) + i64::from(new) - i64::from(old))
        .context("subrender displacement outside signed disp32")
}

fn holder(sorted: &[(u32, u32, usize)], rva: u32) -> Option<usize> {
    let n = sorted.partition_point(|&(start, ..)| start <= rva);
    let &(_, end, i) = sorted.get(n.checked_sub(1)?)?;
    (rva < end).then_some(i)
}

// The pinned title has a large zero-filled .data tail. Reading the flat file
// at an RVA in that tail would silently copy unrelated sections or fail.
fn copy_mapped(pe: &Pe64, data: &[u8], rva: u32, dest: &mut [u8]) -> Result<()> {
    let s = pe.section_containing_rva(rva).context("unmapped array")?;
    let delta = rva - s.virtual_address;
    ensure!(
        s.name == ".data" && delta as usize + dest.len() <= s.virtual_size as usize,
        "subrender array outside .data at {rva:#x}"
    );
    let n = dest
        .len()
        .min(s.size_of_raw_data.saturating_sub(delta) as usize);
    if n > 0 {
        let off = s.pointer_to_raw_data as usize + delta as usize;
        dest[..n].copy_from_slice(data.get(off..off + n).context("truncated array")?);
    }
    dest[n..].fill(0);
    Ok(())
}

fn layout(pe: &Pe64, data: &[u8], base: u32) -> Result<(Vec<u8>, Vec<Array>)> {
    ensure!(base.is_multiple_of(64), "misaligned .nvsr");
    // Little endian: magic[8], capacity, count, then (old,new,len,room)
    // per table. All addresses are RVAs. First span starts at a 64B boundary.
    let mut bytes = Vec::from(*MAGIC);
    bytes.extend(CAPACITY.to_le_bytes());
    bytes.extend(u32::try_from(TABLES.len())?.to_le_bytes());
    let mut arrays = Vec::new();
    let mut cursor = (16 + TABLES.len() as u32 * 16).next_multiple_of(64);
    for t in TABLES {
        let low = t.rva & 63;
        let new = base
            .checked_add(cursor + low)
            .context("array RVA overflow")?;
        cursor += (low + t.room()).next_multiple_of(64);
        for word in [t.rva, new, t.len, t.room()] {
            bytes.extend(word.to_le_bytes());
        }
        arrays.push(Array {
            name: t.name.into(),
            original_rva: t.rva,
            new_rva: new,
            len: t.len,
            room: t.room(),
            sites: 0,
            expected: t.sites,
            extra: t.extra.len(),
            fields: t.fields.len(),
        });
    }
    base.checked_add(cursor).context(".nvsr end overflow")?;
    bytes.resize(cursor as usize, 0);
    for a in &arrays {
        let off = (a.new_rva - base) as usize;
        copy_mapped(
            pe,
            data,
            a.original_rva,
            &mut bytes[off..off + a.len as usize],
        )?;
    }
    Ok((bytes, arrays))
}

fn site(
    ins: &Instruction,
    dec: &Decoder<'_>,
    index: usize,
    arrays: &[Array],
    data: &[u8],
    pe: &Pe64,
) -> Result<Site> {
    let ip = u32::try_from(ins.ip())?;
    let offsets = dec.get_constant_offsets(ins);
    ensure!(
        !ins.is_invalid() && offsets.displacement_size() == 4,
        "invalid subrender operand at {ip:#x}"
    );
    let field = ip + offsets.displacement_offset() as u32;
    let before = read_u32(data, pe.rva_to_offset(field).context("unmapped disp32")?)? as i32;
    let a = &arrays[index];
    let after = displacement(before, a.original_rva, a.new_rva)?;
    let target = if ins.memory_base() == Register::RIP {
        let old = i64::try_from(ins.ip_rel_memory_address())?;
        Some(u32::try_from(
            old + i64::from(a.new_rva) - i64::from(a.original_rva),
        )?)
    } else {
        ensure!(
            !ins.is_ip_rel_memory_operand() && TABLES[index].fields.contains(&(field, before)),
            "unexpected register-relative field at {field:#x}"
        );
        None
    };
    Ok(Site {
        ip,
        len: ins.len() as u32,
        field,
        table: index,
        target,
        before,
        after,
    })
}

fn discover(
    pe: &Pe64,
    data: &[u8],
    pdata: &[RuntimeFunction],
    arrays: &mut [Array],
) -> Result<Vec<Site>> {
    let mut sorted: Vec<_> = TABLES
        .iter()
        .enumerate()
        .map(|(i, t)| (t.rva, t.rva + t.len, i))
        .collect();
    sorted.sort_unstable();
    ensure!(
        sorted.windows(2).all(|w| w[0].1 <= w[1].0),
        "overlapping source arrays"
    );
    let low = sorted[0].0;
    let high = sorted.last().unwrap().1;
    let find = |rva| holder(&sorted, rva);
    pe.visit_dir64(data, |at| {
        let va = read_u64(data, pe.rva_to_offset(at).context("unmapped DIR64")?)?;
        ensure!(
            va.checked_sub(pe.image_base)
                .and_then(|x| u32::try_from(x).ok())
                .and_then(find)
                .is_none(),
            "absolute pointer at {at:#x} addresses a subrender array"
        );
        // A pointer inside the copy would need its own new base relocation.
        ensure!(
            find(at).is_none(),
            "DIR64 inside subrender array at {at:#x}"
        );
        Ok(())
    })?;
    let mut funcs: Vec<_> = pdata
        .iter()
        .filter(|f| f.begin_rva < f.end_rva)
        .map(|f| (f.begin_rva, f.end_rva))
        .collect();
    funcs.sort_unstable();
    let mut sites = Vec::new();
    for s in pe
        .sections
        .iter()
        .filter(|s| s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0)
    {
        let start = s.virtual_address;
        let end = start.checked_add(s.virtual_size).context("code overflow")?;
        let raw = s.pointer_to_raw_data as usize;
        ensure!(
            s.virtual_size <= s.size_of_raw_data,
            "unbacked executable section"
        );
        let code = data
            .get(raw..raw + s.virtual_size as usize)
            .context("short code section")?;
        // As in move_data, use a sliding disp32 filter, then decode from
        // .pdata boundaries (including gaps). Inject known fields as candidates
        // so even their enclosing register-relative instructions are decoded.
        let mut candidates = Vec::new();
        for (i, w) in code.windows(4).enumerate() {
            let value = u32::from_le_bytes(w.try_into().unwrap());
            let at = start + i as u32;
            let next = (at + 4).wrapping_add(value);
            if next.wrapping_sub(low - 4) >= high - low + 4 && value.wrapping_sub(low) >= high - low
            {
                continue;
            }
            if [0, 1, 2, 4]
                .iter()
                .any(|&tail| find(next.wrapping_add(tail)).is_some())
                || find(value).is_some()
            {
                candidates.push(at);
            }
        }
        for t in TABLES {
            candidates.extend(
                t.fields
                    .iter()
                    .map(|x| x.0)
                    .filter(|f| (start..end).contains(f)),
            );
        }
        candidates.sort_unstable();
        let mut done = start;
        for at in candidates {
            if at < done {
                continue;
            }
            let n = funcs.partition_point(|&(b, _)| b <= at);
            let (b, e) = match n.checked_sub(1).map(|j| funcs[j]) {
                Some((b, e)) if at < e => (b, e),
                prev => (
                    prev.map_or(start, |(_, e)| e.max(start)),
                    funcs.get(n).map_or(end, |&(b, _)| b.min(end)),
                ),
            };
            ensure!(
                start <= b && b <= at && at < e && e <= end,
                "invalid function bounds at {at:#x}"
            );
            let mut err = None;
            visit_text_range(
                &code[(b - start) as usize..(e - start) as usize],
                b,
                false,
                |ins, dec| {
                    if err.is_some() || !ins.op_kinds().any(|k| k == OpKind::Memory) {
                        return;
                    }
                    let offsets = dec.get_constant_offsets(&ins);
                    if offsets.displacement_size() != 4 {
                        return;
                    }
                    let index = if ins.memory_base() == Register::RIP {
                        let Some(index) = u32::try_from(ins.ip_rel_memory_address())
                            .ok()
                            .and_then(find)
                        else {
                            return;
                        };
                        arrays[index].sites += 1;
                        index
                    } else if !ins.is_ip_rel_memory_operand()
                        && (ins.memory_base() != Register::None
                            || ins.memory_index() != Register::None)
                    {
                        let value = ins.memory_displacement64() as u32;
                        if find(value).is_some() {
                            err = Some(anyhow::anyhow!(
                                "possible image-relative array reference at {:#x}",
                                ins.ip()
                            ));
                            return;
                        }
                        let field = ins.ip() as u32 + offsets.displacement_offset() as u32;
                        let Some(index) = TABLES
                            .iter()
                            .position(|t| t.fields.contains(&(field, value as i32)))
                        else {
                            return;
                        };
                        index
                    } else {
                        return;
                    };
                    match site(&ins, dec, index, arrays, data, pe) {
                        Ok(s) => sites.push(s),
                        Err(e) => err = Some(e),
                    }
                },
            );
            if let Some(error) = err {
                return Err(error);
            }
            done = e;
        }
    }
    for (i, t) in TABLES.iter().enumerate() {
        check_count(&arrays[i])?;
        for &(field, old) in t.fields {
            ensure!(
                sites.iter().any(|s| s.field == field
                    && s.before == old
                    && s.table == i
                    && s.target.is_none()),
                "missing subrender object field at {field:#x}"
            );
        }
        for &at in t.extra {
            let off = pe.rva_to_offset(at).context("unmapped extra site")?;
            let mut dec =
                Decoder::with_ip(64, &data[off..off + 15], at.into(), DecoderOptions::NONE);
            let ins = dec.decode();
            ensure!(
                ins.memory_base() == Register::RIP,
                "bad extra site at {at:#x}"
            );
            sites.push(site(&ins, &dec, i, arrays, data, pe)?);
        }
    }
    sites.sort_unstable_by_key(|s| s.ip);
    ensure!(
        sites.windows(2).all(|w| w[0].ip + w[0].len <= w[1].ip),
        "duplicate or overlapping subrender instructions"
    );
    Ok(sites)
}

fn check_count(a: &Array) -> Result<()> {
    ensure!(
        a.sites == a.expected,
        "{} at {:#x}: found {} sites, expected {}",
        a.name,
        a.original_rva,
        a.sites,
        a.expected
    );
    Ok(())
}

pub fn prepare(pe: &Pe64, data: &[u8], pdata: &[RuntimeFunction], base: u32) -> Result<Bake> {
    ensure!(
        sha256_hex(data) == SCARLETT_SHA256,
        "subrender relocation requires pinned retail input"
    );
    let (payload, mut arrays) = layout(pe, data, base)?;
    let sites = discover(pe, data, pdata, &mut arrays)?;
    let summary = Summary {
        rva: base,
        capacity: CAPACITY,
        arrays,
        displacements: sites.len(),
    };
    Ok(Bake {
        payload,
        summary,
        sites,
    })
}
impl Bake {
    pub fn ranges(&self) -> impl Iterator<Item = PatchedRange> + '_ {
        self.sites.iter().map(|s| PatchedRange {
            rva: s.field,
            len: 4,
            kind: "subrender".into(),
            detail: TABLES[s.table].name.into(),
            target_rva: s.target,
        })
    }

    pub fn reserve(&self, start: u32, len: u32) -> Result<()> {
        let end = start.checked_add(len).context("patch range overflow")?;
        let i = self.sites.partition_point(|s| s.ip + s.len <= start);
        if let Some(s) = self.sites.get(i)
            && s.ip < end
        {
            bail!(
                "subrender instruction at {:#x} overlaps patch at {start:#x}",
                s.ip
            )
        }
        Ok(())
    }

    pub fn check_conflicts(&self, others: &[PatchedRange], detours: &[DetourEntry]) -> Result<()> {
        // Reserve full instructions, including opcodes and trailing immediates,
        // and the complete pinned prologues even if a detour only writes E9.
        for d in sga157()?.iter().chain(detours) {
            self.reserve(
                d.rva,
                u32::try_from(hex::decode(&d.expected_prologue_hex)?.len())?,
            )?;
        }
        let fixed = BytePatches::parse(include_bytes!("../manifests/static_byte_patches.json"))?;
        for p in fixed.entries {
            self.reserve(p.rva, p.len())?;
        }
        for r in others {
            self.reserve(r.rva, r.len)?;
        }
        Ok(())
    }

    pub fn apply(&self, pe: &Pe64, data: &mut [u8]) -> Result<()> {
        for s in &self.sites {
            let off = pe
                .rva_to_offset(s.field)
                .context("unmapped subrender field")?;
            ensure!(
                read_u32(data, off)? as i32 == s.before,
                "changed subrender field at {:#x}",
                s.field
            );
            write_u32(data, off, s.after as u32);
        }
        Ok(())
    }

    pub fn verify(&self, pe: &Pe64, input: &[u8], output: &[u8]) -> Result<()> {
        let sec = pe.section(".nvsr").context("missing .nvsr")?;
        let start = sec.pointer_to_raw_data as usize;
        let size = self.payload.len() as u32;
        let raw = size
            .checked_next_multiple_of(pe.file_alignment)
            .context("bad file alignment")?;
        ensure!(
            sec.virtual_address == self.summary.rva
                && sec.characteristics == FLAGS
                && sec.virtual_size == size
                && sec.size_of_raw_data == raw
                && sec.pointer_to_raw_data.is_multiple_of(pe.file_alignment)
                && sec.virtual_address.is_multiple_of(pe.section_alignment)
                && start + raw as usize == output.len(),
            "invalid .nvsr section"
        );
        for other in pe
            .sections
            .iter()
            .filter(|s| s.header_offset != sec.header_offset)
        {
            ensure!(
                other.name != ".nvsr"
                    && other
                        .virtual_address
                        .checked_add(other.virtual_size.max(other.size_of_raw_data))
                        .is_some_and(|end| end <= sec.virtual_address)
                    && other.pointer_to_raw_data as usize + other.size_of_raw_data as usize
                        <= start,
                ".nvsr overlaps or precedes {}",
                other.name
            );
        }
        let data = &output[start..];
        ensure!(
            data.starts_with(&self.payload) && data[self.payload.len()..].iter().all(|&b| b == 0),
            ".nvsr marker, mapping, original bytes or zero fill mismatch"
        );
        for s in &self.sites {
            let off = pe
                .rva_to_offset(s.ip)
                .context("unmapped subrender instruction")?;
            let end = off + s.len as usize;
            let old = input.get(off..end).context("original instruction OOB")?;
            let new = output.get(off..end).context("patched instruction OOB")?;
            check_instruction(s, old, new)?;
        }
        Ok(())
    }
}

fn check_instruction(s: &Site, old: &[u8], new: &[u8]) -> Result<()> {
    let mut dec = Decoder::with_ip(64, new, s.ip.into(), DecoderOptions::NONE);
    let ins = dec.decode();
    let offsets = dec.get_constant_offsets(&ins);
    let d = (s.field - s.ip) as usize;
    ensure!(
        !ins.is_invalid()
            && ins.len() == new.len()
            && offsets.displacement_offset() == d
            && offsets.displacement_size() == 4
            && new[..d] == old[..d]
            && new[d + 4..] == old[d + 4..],
        "subrender instruction changed at {:#x}",
        s.ip
    );
    let value = read_u32(new, d)? as i32;
    ensure!(
        value == s.after,
        "wrong subrender displacement at {:#x}",
        s.field
    );
    if let Some(target) = s.target {
        ensure!(
            ins.memory_base() == Register::RIP
                && ins.ip_rel_memory_address() == u64::from(target)
                && ins.next_ip().checked_add_signed(value.into()) == Some(u64::from(target)),
            "wrong subrender RIP target at {:#x}",
            s.ip
        );
    } else {
        ensure!(
            !ins.is_ip_rel_memory_operand() && ins.memory_displacement64() as i32 == value,
            "wrong object-relative displacement at {:#x}",
            s.ip
        );
    }
    Ok(())
}

// Keep referenced instructions in .text. Strategy B otherwise borrows a
// neighboring LEA and moves its only copy into the generated TLS trampoline.
pub fn references_array(ins: &Instruction) -> bool {
    let ip = ins.ip() as u32;
    TABLES.iter().any(|t| {
        (ins.memory_base() == Register::RIP
            && ins.ip_rel_memory_address().wrapping_sub(t.rva.into()) < u64::from(t.len))
            || t.extra.contains(&ip)
            || t.fields
                .iter()
                .any(|&(field, _)| (ip..ip + ins.len() as u32).contains(&field))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_layout_and_count_guard() {
        assert_eq!(TABLES.len(), 52);
        assert_eq!(TABLES.iter().map(|t| t.sites).sum::<u32>(), 4224);
        assert_eq!(TABLES[40].room(), 0x48 + 21 * 4); // three dirty rows
        assert_eq!(TABLES[13].room(), 16 * 8);
        assert_eq!(TABLES[2].room(), 26 * 1840);
        let mut a = Array {
            name: "test".into(),
            original_rva: 1,
            new_rva: 2,
            len: 1,
            room: 2,
            sites: 0,
            expected: 1,
            extra: 1,
            fields: 0,
        };
        assert!(check_count(&a).is_err()); // extra cannot make up the difference
        a.sites = 1;
        check_count(&a).unwrap();
        a.sites = 2;
        assert!(check_count(&a).is_err());
    }

    #[test]
    fn displacement_boundaries() {
        assert_eq!(displacement(-10, 0x100, 0x20).unwrap(), -234);
        assert_eq!(displacement(i32::MAX - 1, 0, 1).unwrap(), i32::MAX);
        assert_eq!(displacement(i32::MIN + 1, 1, 0).unwrap(), i32::MIN);
        assert!(displacement(i32::MAX, 0, 1).is_err());
        assert!(displacement(i32::MIN, 1, 0).is_err());
    }

    #[test]
    fn rip_includes_trailing_immediate_and_checks_entire_instruction() -> Result<()> {
        // cmp byte ptr [rip+disp32], imm8
        let old = [0x80, 0x3d, 0, 0, 0, 0, 42];
        let mut new = old;
        new[2] = 16;
        let mut s = Site {
            ip: 0x100,
            len: 7,
            field: 0x102,
            table: 0,
            target: Some(0x117),
            before: 0,
            after: 16,
        };
        check_instruction(&s, &old, &new)?;
        s.target = Some(0x116);
        assert!(check_instruction(&s, &old, &new).is_err());
        s.target = Some(0x117);
        for i in [0, 2, 6] {
            let mut corrupt = new;
            corrupt[i] ^= 1;
            assert!(check_instruction(&s, &old, &corrupt).is_err());
        }
        let bake = Bake {
            payload: vec![],
            summary: Summary {
                rva: 0x200,
                capacity: 8,
                arrays: vec![],
                displacements: 1,
            },
            sites: vec![s],
        };
        for at in [0x100, 0x102, 0x106] {
            assert!(bake.reserve(at, 1).is_err());
        }
        bake.reserve(0xff, 1)?;
        bake.reserve(0x107, 1)?;
        Ok(())
    }

    #[test]
    fn retail_relocation_and_tamper_controls() -> Result<()> {
        use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !path.exists() {
            return Ok(());
        }
        let data = std::fs::read(path)?;
        let orig = Pe64::parse(&data)?;
        let opts = PatchOptions {
            extra_detours: Vec::new(),
            bake_subrender_arrays: true,
            rehost_http: false,
            rehost_bink: false,
            entry_shim: true,
            allow_unpinned: false,
            clwb_mode: ClwbMode::Nop,
            tls_mode: TlsMode::BakeThunks,
            detours: sga157()?,
            byte_patches: BytePatches::parse(include_bytes!(
                "../manifests/static_byte_patches.json"
            ))?,
        };
        let (mut out, plan, _) = patch_pe(&data, &opts)?;
        let pe = Pe64::parse(&out)?;
        let sec = pe.section(".nvsr").unwrap();
        let bake = prepare(&orig, &data, &orig.parse_pdata(&data)?, sec.virtual_address)?;
        assert_eq!(plan.subrender.as_ref(), Some(&bake.summary));
        assert_eq!(bake.sites.len(), 4228);
        assert_eq!(bake.sites.iter().filter(|s| s.target.is_none()).count(), 3);
        assert!(bake.sites.iter().any(|s| s.ip == 0x4ecbdd5)); // must stay outside TLS trampoline
        assert_eq!(pe.parse_pdata(&out)?.len(), 299259);
        let hal: usize = pe
            .parse_imports(&out)?
            .iter()
            .filter(|d| d.dll_name == crate::stubs::HAL_DLL_NAME)
            .map(|d| d.symbols.len())
            .sum();
        assert_eq!(hal, 207);
        for a in &bake.summary.arrays {
            assert_eq!(a.new_rva % 64, a.original_rva % 64);
            let off = pe.rva_to_offset(a.new_rva).unwrap();
            let bytes = &out[off..off + a.room as usize];
            for j in 0..a.len {
                let old = orig
                    .rva_to_offset(a.original_rva + j)
                    .map_or(0, |o| data[o]);
                assert_eq!(bytes[j as usize], old);
            }
            assert!(bytes[a.len as usize..].iter().all(|&x| x == 0));
        }
        let first = &bake.summary.arrays[0];
        for rva in [
            sec.virtual_address,
            sec.virtual_address + 8,
            sec.virtual_address + 20,
            first.new_rva,
            first.new_rva + first.len,
            bake.sites[0].field,
            0x53755e,
            0x5338d1a + 3,
        ] {
            let off = pe.rva_to_offset(rva).unwrap();
            out[off] ^= 1;
            pe.recompute_checksum(&mut out);
            assert!(
                bake.verify(&pe, &data, &out).is_err(),
                "accepted tamper at {rva:#x}"
            );
            out[off] ^= 1;
        }
        let mut damaged = pe.clone();
        damaged.sections.last_mut().unwrap().characteristics |= IMAGE_SCN_MEM_EXECUTE;
        assert!(bake.verify(&damaged, &data, &out).is_err());
        bake.verify(&pe, &data, &out)?;
        Ok(())
    }
}
