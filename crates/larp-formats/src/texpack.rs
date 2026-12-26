//! Packs of untiled textures, made once from the title's archives
//! ([`crate::ttpf`]) for DirectStorage: a unit holds the levels the title
//! reads together of one slice, laid out as D3D12's
//! `GetCopyableFootprints` gives them, compressed on its own. A request can
//! then name the unit as its source and those levels of the texture as its
//! destination.
//!
//! [`places`] and [`untile`] are ported from `skuza-oss/vodka` PR #4240
//! (`crates/larp-formats/src/texpack.rs` at commit `b1201b5`) by
//! NightHammer1000. The `NVTXP001` file below replaces that PR's `VODKATXP`
//! file.
//!
//! # `NVTXP001` (`.txp`), one per `.ttpf` archive
//!
//! Every number is little-endian. The file is a 128-byte header, the units'
//! GDeflate streams back to back from byte 128, then the index.
//!
//! | Offset | Bytes | Header field |
//! |---|---|---|
//! | 0 | 8 | magic `NVTXP001` |
//! | 8 | 4 | [`VERSION`] |
//! | 12 | 4 | texture rows |
//! | 16 | 4 | unit rows |
//! | 20 | 1 | GDeflate level, 1..=12 |
//! | 21 | 3 | zero |
//! | 24 | 8 | archive length in bytes |
//! | 32 | 8 | archive last-write time in Windows FILETIME ticks |
//! | 40 | 32 | BLAKE3 of the archive's table and records, as read |
//! | 72 | 8 | payload end, where the index starts |
//! | 80 | 8 | file length: payload end + 32 × (textures + units) |
//! | 88 | 8 | zero |
//! | 96 | 32 | BLAKE3 of the payload, then the index, then header bytes 0..96 |
//!
//! The table digest hashes each read [`crate::ttpf::Archive::read`] makes,
//! in order: the read's offset as a `u64`, then its bytes.
//!
//! Texture rows (32 bytes each) come first, by strictly rising
//! [`Record::position`]: the record's four words, its index among the
//! archive's records, its first unit row, its unit count (at least 1), and
//! zero. Unit rows (32 bytes each) follow, each texture's in
//! [`Record::parts`] order: payload offset (`u64`), stored bytes, unpacked
//! bytes (at most [`MOST`]), the CRC-32 (IEEE) of the unpacked bytes,
//! slice (`u16`), entry (`u8`), first level (`u8`), level count (`u8`) and
//! seven zero bytes. The units tile the payload: the first starts at 128,
//! each one starts where the previous one ends, and the last ends at the
//! payload end.
//!
//! A unit's stored bytes are one DirectStorage GDeflate stream of 64 KiB
//! tiles; a tile the compressor cannot fit in a page is kept as stored
//! deflate blocks inside the stream. Unpacked, a unit is the levels
//! `first..first + count` of its slice exactly as [`places`] lays them out,
//! so a DirectStorage request takes the file range `[offset, offset +
//! stored)` with `DSTORAGE_COMPRESSION_FORMAT_GDEFLATE` and an unpacked
//! size, into a `DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES_RANGE`
//! destination whose `FirstSubresource` is `first + slice × mips` (a
//! volume's slice is 0) and whose `NumSubresources` is `count`. A reader
//! without the GPU path unpacks the same stream on the CPU and copies rows
//! from the [`places`] offsets.

use crate::texture::{Dimension, Error, format};
use crate::ttpf::{Part, Placed, Record};

pub const MAGIC: [u8; 8] = *b"NVTXP001";
pub const VERSION: u32 = 1;
pub const HEADER: usize = 128;
/// Header bytes under the file's digest; the digest itself follows them.
pub const SEALED: usize = 96;
pub const TEXTURE_ROW: usize = 32;
pub const UNIT_ROW: usize = 32;
/// A unit's most unpacked bytes.
pub const MOST: u32 = 128 << 20;

/// One level's place in a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub offset: u64,
    pub row_pitch: u32,
    pub rows: u32,
    pub depth: u32,
    pub row_bytes: u32,
}

/// The places of `levels` and their bytes together, as
/// `GetCopyableFootprints` counts them: rows a multiple of 256 bytes
/// apart, each level at a multiple of 512, the last row not padded.
pub fn places(record: &Record, levels: std::ops::Range<u32>) -> Option<(Vec<Level>, u64)> {
    let f = format(record.format())?;
    let round = |v: u32| v.next_multiple_of(f.block);
    let (width, height) = (round(record.width()), round(record.height()));
    let volume = record.dimension() == Dimension::Tex3d;
    let mut end = 0u64;
    let mut out = Vec::with_capacity(levels.len());
    for level in levels {
        let offset = end.next_multiple_of(512);
        let row_bytes = (width >> level).max(1).div_ceil(f.block) * f.bytes;
        let rows = (height >> level).max(1).div_ceil(f.block);
        let depth = if volume {
            (record.depth() >> level).max(1)
        } else {
            1
        };
        let row_pitch = row_bytes.next_multiple_of(256);
        end = offset
            + u64::from(row_pitch) * (u64::from(rows) * u64::from(depth) - 1)
            + u64::from(row_bytes);
        out.push(Level {
            offset,
            row_pitch,
            rows,
            depth,
            row_bytes,
        });
    }
    Some((out, end))
}

/// Writes the levels of `part` into `out` as [`places`] lays them out, from
/// the texture's unpacked bytes.
pub fn untile(
    record: &Record,
    placed: &Placed,
    part: &Part,
    texture: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let (levels, size) = places(record, part.levels.clone()).ok_or(Error::Unsupported)?;
    out.clear();
    out.resize(usize::try_from(size).map_err(|_| Error::Invalid)?, 0);
    let flat;
    let mut layout = placed.layouts.get(part.layout).ok_or(Error::Invalid)?;
    if layout.slices > 1 && layout.desc.dimension != Dimension::Tex3d {
        let mut one = *record;
        one.words[1] &= !(0x7FF << 10);
        flat = one.layout(part.first).ok_or(Error::Unsupported)?;
        layout = &flat;
    }
    let image = usize::try_from(part.image).map_err(|_| Error::Invalid)?;
    let tiled = texture.get(image..).ok_or(Error::TooSmall)?;
    for (level, at) in part.levels.clone().zip(&levels) {
        let pitch = at.row_pitch as usize;
        let to = out.get_mut(at.offset as usize..).ok_or(Error::TooSmall)?;
        layout.detile(
            tiled,
            level - part.first,
            0,
            to,
            pitch,
            pitch * at.rows as usize,
        )?;
    }
    Ok(())
}

/// CRC-32 (IEEE 802.3, reflected, as zlib's `crc32`).
pub fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut n = 0;
        while n < 256 {
            let mut c = n as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            table[n] = c;
            n += 1;
        }
        table
    };
    !bytes.iter().fold(!0u32, |c, &b| {
        TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8)
    })
}

/// Why a pack's header or index is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackError(pub &'static str);

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for PackError {}

/// What a pack was made from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Source {
    pub len: u64,
    /// Windows FILETIME ticks.
    pub time: u64,
    /// BLAKE3 of the archive's table and records.
    pub table: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub level: u8,
    pub textures: u32,
    pub units: u32,
    pub source: Source,
    pub payload_end: u64,
    pub file_len: u64,
    pub seal: [u8; 32],
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap_or_default())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap_or_default())
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER] {
        let mut h = [0u8; HEADER];
        h[..8].copy_from_slice(&MAGIC);
        h[8..12].copy_from_slice(&VERSION.to_le_bytes());
        h[12..16].copy_from_slice(&self.textures.to_le_bytes());
        h[16..20].copy_from_slice(&self.units.to_le_bytes());
        h[20] = self.level;
        h[24..32].copy_from_slice(&self.source.len.to_le_bytes());
        h[32..40].copy_from_slice(&self.source.time.to_le_bytes());
        h[40..72].copy_from_slice(&self.source.table);
        h[72..80].copy_from_slice(&self.payload_end.to_le_bytes());
        h[80..88].copy_from_slice(&self.file_len.to_le_bytes());
        h[96..].copy_from_slice(&self.seal);
        h
    }

    /// A header of this format whose sizes agree with each other. The
    /// digest is the caller's to check.
    pub fn decode(h: &[u8]) -> Result<Header, PackError> {
        if h.len() < HEADER || h[..8] != MAGIC {
            return Err(PackError("not an NVTXP001 pack"));
        }
        if u32_at(h, 8) != VERSION {
            return Err(PackError("an NVTXP001 version this reader does not know"));
        }
        if h[21..24] != [0; 3] || h[88..96] != [0; 8] {
            return Err(PackError("reserved header bytes are not zero"));
        }
        let header = Header {
            level: h[20],
            textures: u32_at(h, 12),
            units: u32_at(h, 16),
            source: Source {
                len: u64_at(h, 24),
                time: u64_at(h, 32),
                table: h[40..72].try_into().unwrap_or_default(),
            },
            payload_end: u64_at(h, 72),
            file_len: u64_at(h, 80),
            seal: h[96..128].try_into().unwrap_or_default(),
        };
        if !(1..=12).contains(&header.level) {
            return Err(PackError("a GDeflate level outside 1..=12"));
        }
        let index = u64::from(header.textures) * TEXTURE_ROW as u64
            + u64::from(header.units) * UNIT_ROW as u64;
        if header.payload_end < HEADER as u64
            || header.payload_end.checked_add(index) != Some(header.file_len)
        {
            return Err(PackError("header sizes do not add up"));
        }
        Ok(header)
    }

    pub fn index_len(&self) -> usize {
        (self.file_len - self.payload_end) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub at: u64,
    pub stored: u32,
    pub size: u32,
    /// CRC-32 of the unpacked bytes.
    pub crc: u32,
    pub slice: u16,
    pub entry: u8,
    pub first: u8,
    pub levels: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture {
    pub record: Record,
    /// Its place among the archive's records.
    pub index: u32,
    pub first: u32,
    pub units: u32,
}

/// A pack's index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pack {
    pub level: u8,
    pub source: Source,
    /// By position in the unpacked archive.
    pub textures: Vec<Texture>,
    pub units: Vec<Unit>,
}

impl Pack {
    pub fn index(&self) -> Vec<u8> {
        let mut index =
            Vec::with_capacity(self.textures.len() * TEXTURE_ROW + self.units.len() * UNIT_ROW);
        for t in &self.textures {
            t.record
                .words
                .iter()
                .for_each(|w| index.extend_from_slice(&w.to_le_bytes()));
            for w in [t.index, t.first, t.units, 0] {
                index.extend_from_slice(&w.to_le_bytes());
            }
        }
        for u in &self.units {
            index.extend_from_slice(&u.at.to_le_bytes());
            for w in [u.stored, u.size, u.crc] {
                index.extend_from_slice(&w.to_le_bytes());
            }
            index.extend_from_slice(&u.slice.to_le_bytes());
            index.extend_from_slice(&[u.entry, u.first, u.levels, 0, 0, 0, 0, 0, 0, 0]);
        }
        index
    }

    /// The header for this index behind a payload ending at `payload_end`.
    pub fn header(&self, payload_end: u64, seal: [u8; 32]) -> Header {
        let index = (self.textures.len() * TEXTURE_ROW + self.units.len() * UNIT_ROW) as u64;
        Header {
            level: self.level,
            textures: self.textures.len() as u32,
            units: self.units.len() as u32,
            source: self.source,
            payload_end,
            file_len: payload_end + index,
            seal,
        }
    }

    /// The index under `header`, if every row agrees with the format: the
    /// units tile the payload, the textures rise by position and own their
    /// units in order, and each unit is one part of its record with the
    /// size [`places`] gives it.
    pub fn decode(header: &Header, index: &[u8]) -> Result<Pack, PackError> {
        let (textures, units) = (header.textures as usize, header.units as usize);
        if header.file_len.checked_sub(header.payload_end) != Some(index.len() as u64)
            || index.len() != textures * TEXTURE_ROW + units * UNIT_ROW
        {
            return Err(PackError("index length does not match the header"));
        }
        let (t, u) = index.split_at(textures * TEXTURE_ROW);
        let mut pack = Pack {
            level: header.level,
            source: header.source,
            ..Default::default()
        };
        for c in t.chunks_exact(TEXTURE_ROW) {
            if u32_at(c, 28) != 0 {
                return Err(PackError("reserved texture row bytes are not zero"));
            }
            let words = [u32_at(c, 0), u32_at(c, 4), u32_at(c, 8), u32_at(c, 12)];
            pack.textures.push(Texture {
                record: Record { words },
                index: u32_at(c, 16),
                first: u32_at(c, 20),
                units: u32_at(c, 24),
            });
        }
        let mut at = HEADER as u64;
        for c in u.chunks_exact(UNIT_ROW) {
            if c[25..] != [0; 7] {
                return Err(PackError("reserved unit row bytes are not zero"));
            }
            let unit = Unit {
                at: u64_at(c, 0),
                stored: u32_at(c, 8),
                size: u32_at(c, 12),
                crc: u32_at(c, 16),
                slice: u16_at(c, 20),
                entry: c[22],
                first: c[23],
                levels: c[24],
            };
            if unit.at != at || unit.stored == 0 || !(1..=MOST).contains(&unit.size) {
                return Err(PackError("a unit outside the payload's order"));
            }
            at += u64::from(unit.stored);
            if at > header.payload_end {
                return Err(PackError("a unit past the payload"));
            }
            pack.units.push(unit);
        }
        if at != header.payload_end {
            return Err(PackError("the units do not cover the payload"));
        }
        let mut next = 0u64;
        let mut last = None;
        for t in &pack.textures {
            let position = t.record.position();
            if last.is_some_and(|p| p >= position) {
                return Err(PackError("textures out of order"));
            }
            last = Some(position);
            if u64::from(t.first) != next || t.units == 0 {
                return Err(PackError("a texture's units out of order"));
            }
            next += u64::from(t.units);
            if next > units as u64 {
                return Err(PackError("a texture's units past the last one"));
            }
            let placed = t
                .record
                .parts()
                .ok_or(PackError("a record with no places"))?;
            if placed.parts.len() != t.units as usize {
                return Err(PackError("a texture's unit count is not its part count"));
            }
            for (part, unit) in placed.parts.iter().zip(pack.units_of(t)) {
                let same = u32::from(unit.entry) == part.entry
                    && u32::from(unit.slice) == part.slice
                    && u32::from(unit.first) == part.levels.start
                    && u32::from(unit.first) + u32::from(unit.levels) == part.levels.end;
                if !same {
                    return Err(PackError("a unit is not its record's part"));
                }
                let size = places(&t.record, part.levels.clone()).map(|p| p.1);
                if size != Some(u64::from(unit.size)) {
                    return Err(PackError("a unit's size is not its footprint"));
                }
            }
        }
        if next != units as u64 {
            return Err(PackError("units no texture owns"));
        }
        Ok(pack)
    }

    /// The texture whose unpacked bytes hold `position`.
    pub fn texture_at(&self, position: u64) -> Option<&Texture> {
        let after = self
            .textures
            .partition_point(|t| t.record.position() <= position);
        self.textures.get(after.checked_sub(1)?)
    }

    pub fn units_of(&self, texture: &Texture) -> &[Unit] {
        let first = texture.first as usize;
        self.units
            .get(first..first + texture.units as usize)
            .unwrap_or_default()
    }
}

/// The D3D12 subresource a unit's first level lands in, for a texture of
/// `record`'s mips: `first + slice × mips`.
pub fn first_subresource(record: &Record, unit: &Unit) -> u32 {
    u32::from(unit.first) + u32::from(unit.slice) * record.mips()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ttpf::tests::{RETAIL, at_page};

    #[test]
    fn crc32_matches_the_ieee_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(&[0u8; 32]), 0x190A_55AD);
    }

    #[test]
    fn places_follow_d3d12_footprint_rules() {
        let bc7 = Record { words: RETAIL[0] };
        let (levels, size) = places(&bc7, 0..1).unwrap();
        assert_eq!(
            levels,
            [Level {
                offset: 0,
                row_pitch: 4096,
                rows: 256,
                depth: 1,
                row_bytes: 4096
            }]
        );
        assert_eq!(size, 1 << 20);
        let (levels, size) = places(&bc7, 3..9).unwrap();
        let rows: Vec<(u64, u32, u32, u32)> = levels
            .iter()
            .map(|l| (l.offset, l.row_pitch, l.rows, l.row_bytes))
            .collect();
        assert_eq!(
            rows,
            [
                (0, 512, 32, 512),
                (16384, 256, 16, 256),
                (20480, 256, 8, 128),
                (22528, 256, 4, 64),
                (23552, 256, 2, 32),
                (24064, 256, 1, 16)
            ]
        );
        assert_eq!(size, 24064 + 16);
        for words in RETAIL {
            let r = Record { words };
            let f = format(r.format()).unwrap();
            for part in r.parts().unwrap().parts {
                let (levels, size) = places(&r, part.levels.clone()).unwrap();
                let mut end = 0;
                for (level, l) in part.levels.clone().zip(&levels) {
                    assert_eq!(l.offset % 512, 0);
                    assert!(l.offset >= end);
                    assert_eq!(l.row_pitch % 256, 0);
                    assert!(l.row_pitch >= l.row_bytes && l.row_pitch - l.row_bytes < 256);
                    let texels = ((r.width().next_multiple_of(f.block)) >> level).max(1);
                    assert_eq!(l.row_bytes, texels.div_ceil(f.block) * f.bytes);
                    end = l.offset
                        + u64::from(l.row_pitch) * u64::from(l.rows * l.depth - 1)
                        + u64::from(l.row_bytes);
                }
                assert_eq!(end, size);
            }
        }
        let mut odd = Record { words: RETAIL[0] };
        odd.words[0] = (odd.words[0] & !0x0FFF_FFFF) | 2 | (2 << 14);
        odd.words[1] = (odd.words[1] & !(0x7F << 3)) | 71 << 3;
        let (levels, size) = places(&odd, 0..1).unwrap();
        assert_eq!(
            (
                levels[0].row_bytes,
                levels[0].row_pitch,
                levels[0].rows,
                size
            ),
            (8, 256, 1, 8)
        );
        let mut volume = Record { words: RETAIL[0] };
        volume.words[1] = (volume.words[1] & !(3 << 21 | 0x7FF << 10)) | 3 << 21 | 3 << 10;
        let (levels, size) = places(&volume, 0..2).unwrap();
        assert_eq!(
            (levels[0].depth, levels[1].depth, levels[1].offset),
            (4, 2, 4096 * (256 * 4 - 1) + 4096)
        );
        assert_eq!(size, levels[1].offset + 2048 * (128 * 2 - 1) + 2048);
        let mut unknown = Record { words: RETAIL[0] };
        unknown.words[1] |= 0x7F << 3;
        assert!(places(&unknown, 0..1).is_none());
    }

    #[test]
    fn every_storage_form_is_untiled_level_by_level() {
        for words in RETAIL {
            let r = Record { words };
            let Some(p) = r.parts() else {
                panic!("no places for {words:x?}")
            };
            let mut texture = vec![
                0u8;
                p.regions
                    .iter()
                    .map(|r| (r.0 + r.1) as usize)
                    .max()
                    .unwrap()
            ];
            let mut want = Vec::new();
            for (n, part) in p.parts.iter().enumerate() {
                let (levels, size) = places(&r, part.levels.clone()).unwrap();
                let mut linear = vec![0u8; size as usize];
                for (k, l) in levels.iter().enumerate() {
                    for row in 0..(l.rows * l.depth) as usize {
                        let at = l.offset as usize + row * l.row_pitch as usize;
                        for (x, b) in linear[at..at + l.row_bytes as usize].iter_mut().enumerate() {
                            *b = (x * 7 + row * 13 + k * 31 + n * 97 + x / 251) as u8;
                        }
                    }
                }
                let mut one = r;
                one.words[1] &= !(0x7FF << 10);
                let layout = one.layout(part.first).unwrap();
                for (level, l) in part.levels.clone().zip(&levels) {
                    let pitch = l.row_pitch as usize;
                    let tiled = &mut texture[part.image as usize..];
                    layout
                        .tile(
                            tiled,
                            level - part.first,
                            0,
                            &linear[l.offset as usize..],
                            pitch,
                            pitch * l.rows as usize,
                        )
                        .unwrap();
                }
                want.push(linear);
            }
            for (part, want) in p.parts.iter().zip(&want) {
                let mut out = Vec::new();
                untile(&r, &p, part, &texture, &mut out).unwrap();
                assert!(out == *want, "{words:x?} {part:?}");
            }
        }
    }

    fn sample() -> Pack {
        let mut pack = Pack {
            level: 6,
            source: Source {
                len: 9,
                time: 8,
                table: [3; 32],
            },
            ..Default::default()
        };
        let mut at = HEADER as u64;
        for (k, (words, page)) in [(RETAIL[2], 0x10u32), (RETAIL[0], 0x40), (RETAIL[3], 0x99)]
            .into_iter()
            .enumerate()
        {
            let record = at_page(words, page);
            let parts = record.parts().unwrap().parts;
            pack.textures.push(Texture {
                record,
                index: 2 - k as u32,
                first: pack.units.len() as u32,
                units: parts.len() as u32,
            });
            for part in parts {
                let size = places(&record, part.levels.clone()).unwrap().1 as u32;
                let stored = 40 + part.entry * 3 + part.slice;
                pack.units.push(Unit {
                    at,
                    stored,
                    size,
                    crc: size ^ 0x5A5A,
                    slice: part.slice as u16,
                    entry: part.entry as u8,
                    first: part.levels.start as u8,
                    levels: part.levels.len() as u8,
                });
                at += u64::from(stored);
            }
        }
        pack
    }

    fn fnv(parts: &[&[u8]]) -> [u8; 32] {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        let mut out = [0u8; 32];
        for (i, b) in parts.iter().flat_map(|p| p.iter()).enumerate() {
            h = (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01B3);
            out[i % 32] ^= h as u8;
        }
        out[..8].copy_from_slice(&h.to_le_bytes());
        out
    }

    fn sealed(pack: &Pack, payload: &[u8]) -> (Vec<u8>, [u8; HEADER]) {
        let index = pack.index();
        let open = pack
            .header(HEADER as u64 + payload.len() as u64, [0; 32])
            .encode();
        let seal = fnv(&[payload, &index, &open[..SEALED]]);
        (
            index,
            pack.header(HEADER as u64 + payload.len() as u64, seal)
                .encode(),
        )
    }

    fn accepted(h: &[u8], payload: &[u8], index: &[u8]) -> Result<Pack, PackError> {
        let header = Header::decode(h)?;
        if fnv(&[payload, index, &h[..SEALED]]) != header.seal {
            return Err(PackError("digest"));
        }
        Pack::decode(&header, index)
    }

    #[test]
    fn a_pack_comes_back_as_written_and_every_changed_byte_is_refused() {
        let pack = sample();
        let end = pack
            .units
            .last()
            .map(|u| u.at + u64::from(u.stored))
            .unwrap();
        let payload: Vec<u8> = (0..end - HEADER as u64).map(|i| i as u8).collect();
        let (index, h) = sealed(&pack, &payload);
        let header = Header::decode(&h).unwrap();
        assert_eq!(header.file_len, end + index.len() as u64);
        assert_eq!(header.index_len(), index.len());
        assert_eq!(accepted(&h, &payload, &index).unwrap(), pack);
        assert_eq!(pack.texture_at(0x10 << 12).unwrap().index, 2);
        assert_eq!(pack.texture_at((0x40 << 12) + 5).unwrap().index, 1);
        assert!(pack.texture_at(0xFFFF).is_none());
        let cube = pack.texture_at(0x99 << 12).unwrap();
        assert_eq!(pack.units_of(cube).len(), 12);
        let last = pack.units_of(cube).last().unwrap();
        assert_eq!(
            first_subresource(&cube.record, last),
            last.slice as u32 * cube.record.mips()
        );
        for i in 0..HEADER {
            let mut m = h;
            m[i] ^= 0x01;
            assert!(accepted(&m, &payload, &index).is_err(), "header byte {i}");
        }
        for i in 0..index.len() {
            let mut m = index.clone();
            m[i] ^= 0x01;
            assert!(accepted(&h, &payload, &m).is_err(), "index byte {i}");
        }
        let mut m = payload.clone();
        m[17] ^= 0x80;
        assert!(accepted(&h, &m, &index).is_err());
    }

    #[test]
    fn decode_refuses_rows_that_break_the_format_behind_a_valid_digest() {
        let base = sample();
        let end = base
            .units
            .last()
            .map(|u| u.at + u64::from(u.stored))
            .unwrap();
        let payload = vec![7u8; (end - HEADER as u64) as usize];
        let cases: [(&str, fn(&mut Pack)); 9] = [
            ("gap", |p| p.units[1].at += 1),
            ("size", |p| p.units[0].size += 512),
            ("huge", |p| p.units[0].size = MOST + 1),
            ("empty", |p| p.units[2].stored = 0),
            ("order", |p| p.textures.swap(0, 1)),
            ("count", |p| p.textures[0].units += 1),
            ("first", |p| p.textures[1].first += 1),
            ("part", |p| p.units[0].slice = 1),
            ("levels", |p| p.units[0].levels += 1),
        ];
        for (name, edit) in cases {
            let mut pack = base.clone();
            edit(&mut pack);
            let mut end = HEADER as u64;
            for u in &pack.units {
                end = end.max(u.at + u64::from(u.stored));
            }
            let payload = vec![7u8; (end - HEADER as u64) as usize];
            let (index, h) = sealed(&pack, &payload);
            assert!(accepted(&h, &payload, &index).is_err(), "{name}");
        }
        let (index, h) = sealed(&base, &payload);
        assert!(accepted(&h, &payload, &index).is_ok());
        let empty = Pack {
            level: 6,
            ..Default::default()
        };
        let (index, h) = sealed(&empty, &[]);
        assert_eq!(accepted(&h, &[], &index).unwrap(), empty);
        let mut wrong = h;
        wrong[20] = 13;
        assert!(Header::decode(&wrong).is_err());
        assert!(Header::decode(&h[..HEADER - 1]).is_err());
    }
}
