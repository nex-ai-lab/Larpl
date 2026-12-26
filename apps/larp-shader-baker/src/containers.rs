use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use memchr::memmem;

use crate::workers::in_order;

const PACKED_MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
const CONTAINER_MAGIC: &[u8; 4] = b"DXBC";
const MAX_UNPACKED: usize = 64 << 20;
const MAX_CONTAINER: usize = 16 << 20;
const MAX_PARTS: u32 = 64;
const CONTAINER_HEADER: usize = 32;

pub type Containers = BTreeMap<u64, Vec<u8>>;

enum Found<'a> {
    Packed(&'a [u8]),
    Raw(&'a [u8]),
}

pub fn program_hash(container: &[u8]) -> u64 {
    let [a, b, c, d, e, f, g, h, ..] = *blake3::hash(container).as_bytes();
    u64::from_be_bytes([a, b, c, d, e, f, g, h])
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    bytes.get(at..)?.first_chunk().map(|word| u32::from_le_bytes(*word))
}

fn packed_at(file: &[u8], marker: usize) -> Option<&[u8]> {
    let length = u32_at(file, marker.checked_sub(4)?)? as usize;
    let repeated = u32_at(file, marker + 4)? as usize;
    let unpacked = u32_at(file, marker + 8)? as usize;
    (length == repeated && length >= 12 && unpacked <= MAX_UNPACKED).then_some(())?;
    file.get(marker + 12..marker + length)
}

fn raw_at(file: &[u8], magic: usize) -> Option<&[u8]> {
    let version = u32_at(file, magic + 20)?;
    let size = u32_at(file, magic + 24)? as usize;
    let parts = u32_at(file, magic + 28)?;
    (version == 1 && (CONTAINER_HEADER + 4..=MAX_CONTAINER).contains(&size) && (1..=MAX_PARTS).contains(&parts))
        .then_some(())?;
    file.get(magic..magic + size)
}

fn unpack(packed: &[u8]) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    flate2::read::DeflateDecoder::new(packed).take(MAX_UNPACKED as u64).read_to_end(&mut bytes).ok()?;
    (bytes.len() >= CONTAINER_HEADER && bytes.starts_with(CONTAINER_MAGIC)).then_some(bytes)
}

fn candidates(file: &[u8]) -> Vec<Found<'_>> {
    let packed = memmem::find_iter(file, &PACKED_MARKER).filter_map(|at| packed_at(file, at).map(Found::Packed));
    let raw = memmem::find_iter(file, CONTAINER_MAGIC).filter_map(|at| raw_at(file, at).map(Found::Raw));
    packed.chain(raw).collect()
}

fn collect_from(file: &[u8], needed: &HashSet<u64>, threads: usize, held: &mut Containers) -> Result<()> {
    let open = |found: &Found<'_>| {
        let bytes = match found {
            Found::Packed(packed) => unpack(packed)?,
            Found::Raw(raw) => raw.to_vec(),
        };
        let program = program_hash(&bytes);
        needed.contains(&program).then_some((program, bytes))
    };
    in_order(&candidates(file), threads, open, |_, found| {
        held.extend(found);
        Ok(())
    })
}

pub fn collect(files: &[&Path], needed: &HashSet<u64>, threads: usize) -> Result<Containers> {
    let mut held = Containers::new();
    for path in files {
        if held.len() == needed.len() {
            break;
        }
        let file = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        collect_from(&file, needed, threads, &mut held)?;
    }
    Ok(held)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn container(fill: u8) -> Vec<u8> {
        let mut bytes = CONTAINER_MAGIC.to_vec();
        bytes.extend([fill; 16]);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(64u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.resize(64, fill);
        bytes
    }

    fn packed(container: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(container).unwrap();
        let body = encoder.finish().unwrap();
        let length = (body.len() + 12) as u32;
        let mut record = length.to_le_bytes().to_vec();
        record.extend(PACKED_MARKER);
        record.extend(length.to_le_bytes());
        record.extend((container.len() as u32).to_le_bytes());
        record.extend(body);
        record
    }

    #[test]
    fn packed_and_raw_containers_are_found_and_the_rest_is_dropped() {
        let (first, second, unneeded) = (container(1), container(2), container(3));
        let file = [&b"junk"[..], &packed(&first), b"DXBC", &second, &packed(&unneeded), &unneeded].concat();
        let needed = HashSet::from([program_hash(&first), program_hash(&second), 7]);
        let mut held = Containers::new();
        collect_from(&file, &needed, 2, &mut held).unwrap();
        assert_eq!(held, Containers::from([(program_hash(&first), first), (program_hash(&second), second)]));
    }

    #[test]
    fn cut_off_records_are_ignored() {
        let whole = container(4);
        let needed = HashSet::from([program_hash(&whole)]);
        for file in [packed(&whole), whole.clone()] {
            for cut in 0..file.len() {
                let mut held = Containers::new();
                collect_from(&file[..cut], &needed, 1, &mut held).unwrap();
                assert_eq!(held, Containers::new(), "cut at {cut}");
            }
        }
    }
}
