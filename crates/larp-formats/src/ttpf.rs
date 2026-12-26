//! The title's texture archives (`.ttpf`): where each texture's blocks lie
//! and what they hold, read from the archive alone.
//!
//! The title addresses a position in the unpacked archive; the table turns
//! it into packed blocks (`04FFD520`). The records after it describe the
//! textures (`03BDD340`, and `051FB680`, which makes a class of a record).
//!
//! Ported from `skuza-oss/vodka` PR #4240 (`crates/larp-formats/src/ttpf.rs`
//! at commit `b1201b5`) by NightHammer1000, with block encodings and the
//! texture checks of its `ttpf-check` example added here.
//!
//! An archive holds no keys and no encryption:
//!
//! | Offset | Bytes | Field |
//! |---|---|---|
//! | 0 | 4 | `RDS5` |
//! | 4 | 4 | table entries + 1 |
//! | 8 | 4 | unpacked size, low 32 bits |
//! | 12 | 4 | unpacked size, bits 32..56 in the low 24 bits |
//! | 24 | 8 × n | table entries; the last one marks the archive's end |
//! | table end rounded up to 256 | 16 | `ETPF`, then the record count at +8 |
//! | + 16 | 16 × records | [`Record`] words |
//!
//! A table entry `e` places a block at file offset `(e & 0xFF_FFFF) << 8`
//! and unpacked position `((e >> 30) & 0x3F_FFFF) << 12`. Bit 29 marks zlib,
//! bits 26..29 a BCPack format, and an encoded block's last `e >> 52` packed
//! bytes are padding.

use crate::texture::{Dimension, Layout, Swizzle, Texture, TextureDesc, format};

/// A packed block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// Where its packed bytes lie in the file, and how many.
    pub at: u64,
    pub packed: u32,
    /// Its place in the unpacked archive, and its unpacked bytes.
    pub position: u64,
    pub size: u32,
    /// The storage request's decoding bits: 1 zlib, 2-14 BCPack's format.
    pub options: u32,
}

/// How a block's packed bytes become its unpacked bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Stored: the first `size` packed bytes, zero past the packed end.
    Raw,
    /// One zlib stream, zero past its end.
    Zlib,
    /// A BCPack stream of the given BC format (1..=7).
    Bcpack(u8),
    /// A zlib stream holding a BCPack stream of the given BC format.
    ZlibBcpack(u8),
}

impl Block {
    pub fn zlib(&self) -> bool {
        self.options & 1 != 0
    }

    /// The BC format a BCPack block holds, none for a block without BCPack.
    pub fn bcpack_format(&self) -> Option<u8> {
        let bc = ((self.options >> 1) & 0xF) as u8;
        (bc != 0).then_some(bc)
    }

    pub fn encoding(&self) -> Encoding {
        match (self.zlib(), self.bcpack_format()) {
            (false, None) => Encoding::Raw,
            (true, None) => Encoding::Zlib,
            (false, Some(bc)) => Encoding::Bcpack(bc),
            (true, Some(bc)) => Encoding::ZlibBcpack(bc),
        }
    }

    pub fn end(&self) -> u64 {
        self.position + u64::from(self.size)
    }
}

/// How a texture's bytes lie in the archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// Filled in place: per entry, from the smallest levels on, each
    /// slice's tiles of that entry.
    Levels,
    /// Per entry a complete image of the levels from it on, every slice.
    Images,
    /// One image of the whole texture, which every entry's end cuts.
    Prefixes,
}

/// The levels of one entry and slice, in the texture's unpacked bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub entry: u32,
    pub slice: u32,
    pub levels: std::ops::Range<u32>,
    /// Their layout in [`Placed::layouts`], and the level it starts at.
    pub layout: usize,
    pub first: u32,
    /// Where the layout's slice would start (before the texture's bytes,
    /// where only a part of it is stored).
    pub image: i64,
    /// The bytes the part lies in.
    pub from: u64,
    pub to: u64,
}

#[derive(Clone, Debug)]
pub struct Placed {
    pub layouts: Vec<Layout>,
    pub parts: Vec<Part>,
    /// The stretches read together, in the archive's order.
    pub regions: Vec<(u64, u64)>,
}

impl Placed {
    /// Where level `level` of `part` lies: its bytes' start and end.
    pub fn level(&self, part: &Part, level: u32) -> (i64, i64) {
        let l = &self.layouts[part.layout];
        let m = &l.mips[(level - part.first) as usize];
        let len = match m.tail {
            Some(_) => l.alignment,
            None if l.desc.dimension == Dimension::Tex3d => l.size - m.offset,
            None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(l.desc.element_bytes),
        };
        let at = part.image + m.offset as i64;
        (at, at + len as i64)
    }

    /// The bytes every region together spans, from the texture's start.
    pub fn bytes(&self) -> u64 {
        self.regions.iter().map(|r| r.0 + r.1).max().unwrap_or(0)
    }
}

const ENTRY_BYTES: [u64; 32] = [
    0, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 0xB000, 0xC000, 0x10000,
    0x18000, 0x20000, 0x30000, 0x40000, 0x80000, 0x100000, 0x200000, 0x400000, 0x16000, 0x12000,
    0x50000, 0x60000, 0x90000, 0xC0000, 0x110000, 0x180000, 0x210000, 0, 0, 0,
];

/// A texture's record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub words: [u32; 4],
}

impl Record {
    pub fn width(&self) -> u32 {
        (self.words[0] & 0x3FFF) + 1
    }
    pub fn height(&self) -> u32 {
        ((self.words[0] >> 14) & 0x3FFF) + 1
    }
    fn tail_levels(&self) -> u32 {
        self.words[0] >> 28
    }
    fn own_levels(&self) -> u32 {
        self.words[1] & 7
    }
    pub fn mips(&self) -> u32 {
        self.tail_levels() + self.own_levels()
    }
    /// How many blocks the title reads the texture in.
    pub fn entries(&self) -> u32 {
        self.own_levels() + u32::from(self.tail_levels() != 0)
    }
    /// Levels in block `entry`: each of the larger ones alone, then the rest.
    pub fn levels_of(&self, entry: u32) -> std::ops::Range<u32> {
        if entry < self.own_levels() {
            entry..entry + 1
        } else {
            self.own_levels()..self.mips()
        }
    }
    pub fn format(&self) -> u32 {
        (self.words[1] >> 3) & 0x7F
    }
    /// Slices of an array or a cube, depth of a volume.
    pub fn depth(&self) -> u32 {
        ((self.words[1] >> 10) & 0x7FF) + 1
    }
    pub fn dimension(&self) -> Dimension {
        match (self.words[1] >> 21) & 3 {
            0 => Dimension::Tex1d,
            3 => Dimension::Tex3d,
            _ => Dimension::Tex2d,
        }
    }
    /// The finest levels whose sets the title reads whole.
    pub fn whole_sets(&self) -> u32 {
        (self.words[1] >> 24) & 7
    }
    pub fn position(&self) -> u64 {
        u64::from(self.words[2] & 0x1F_FFFF) << 12
    }
    /// Slices with parts of their own: 1 for a volume, else the depth.
    pub fn slices(&self) -> u32 {
        if self.dimension() == Dimension::Tex3d {
            1
        } else {
            self.depth()
        }
    }
    /// How the texture's bytes lie in the archive.
    pub fn storage(&self) -> Storage {
        if self.words[3] & 0x18_0000 == 0 && self.whole_sets() == 0 {
            Storage::Levels
        } else if self.words[1] & 0x800_0000 != 0 {
            Storage::Images
        } else {
            Storage::Prefixes
        }
    }
    fn entry_bytes(&self, entry: u32) -> u64 {
        let w = (u64::from(self.words[3]) << 32) | u64::from(self.words[2]);
        let i = self.entries() - 1 - entry;
        if i < 4 {
            ENTRY_BYTES[(w >> (21 + 5 * i)) as usize & 31]
        } else {
            0
        }
    }
    /// Every level and slice of the texture: where its tiled bytes lie. The
    /// parts of one entry and slice follow each other, finest level first.
    /// `None` for a form the title does not use.
    pub fn parts(&self) -> Option<Placed> {
        let storage = self.storage();
        let full = self.layout(0)?;
        let (entries, slices) = (self.entries(), u64::from(self.slices()));
        let mut layouts = vec![full];
        let mut parts = Vec::new();
        let mut regions = Vec::new();
        let page = |v: u64| v.next_multiple_of(4096);
        match storage {
            Storage::Levels => {
                let l = &layouts[0];
                for entry in (0..entries).rev() {
                    let levels = self.levels_of(entry);
                    let start = if levels.end == self.mips() {
                        0
                    } else {
                        l.mips[levels.start as usize].offset
                    };
                    let end = if entry == 0 {
                        l.slice_size
                    } else {
                        l.mips[entry as usize - 1].offset
                    };
                    let len = end.checked_sub(start)?;
                    for slice in 0..slices {
                        let at = slices * start + slice * len;
                        regions.push((at, len));
                        parts.push(Part {
                            entry,
                            slice: slice as u32,
                            levels: levels.clone(),
                            layout: 0,
                            first: 0,
                            image: at as i64 - start as i64,
                            from: at,
                            to: at + len,
                        });
                    }
                }
            }
            Storage::Images => {
                if self.whole_sets() != entries {
                    return None;
                }
                let mut at = 0;
                for entry in (0..entries).rev() {
                    let first = self.levels_of(entry).start;
                    let l = self.layout(first)?;
                    let len = self.entry_bytes(entry);
                    if len < l.size {
                        return None;
                    }
                    regions.push((at, len));
                    for slice in 0..slices {
                        let image = at + slice * l.slice_size;
                        parts.push(Part {
                            entry,
                            slice: slice as u32,
                            levels: self.levels_of(entry),
                            layout: layouts.len(),
                            first,
                            image: image as i64,
                            from: at,
                            to: at + len,
                        });
                    }
                    layouts.push(l);
                    at += len;
                }
            }
            Storage::Prefixes => {
                if slices != 1 && entries != 1 {
                    return None;
                }
                let mut at = 0;
                for entry in (0..entries).rev() {
                    let len = if entries == 1 {
                        page(layouts[0].size)
                    } else {
                        self.entry_bytes(entry)
                    };
                    regions.push((at, len));
                    for slice in 0..slices {
                        let image = slice * layouts[0].slice_size;
                        parts.push(Part {
                            entry,
                            slice: slice as u32,
                            levels: self.levels_of(entry),
                            layout: 0,
                            first: 0,
                            image: image as i64,
                            from: at,
                            to: at + len,
                        });
                    }
                    at += len;
                }
            }
        }
        Some(Placed {
            layouts,
            parts,
            regions,
        })
    }
    /// As the title describes it to the console (`04ECC940`): tile mode 10
    /// for a texture whose levels are filled in place, else 5.
    pub fn desc(&self) -> TextureDesc {
        TextureDesc {
            dimension: self.dimension(),
            width: self.width(),
            height: self.height(),
            depth_or_array: self.depth(),
            mips: self.mips(),
            format: self.format(),
            samples: 1,
            swizzle: if self.storage() == Storage::Levels {
                Swizzle::SW_64KB_D
            } else {
                Swizzle::SW_4KB_S
            },
        }
    }
    /// The console's layout of the levels from `first` on.
    pub fn layout(&self, first: u32) -> Option<Layout> {
        let mut d = self.desc();
        if format(d.format)?.block == 4 {
            d.width = d.width.next_multiple_of(4);
            d.height = d.height.next_multiple_of(4);
        }
        d.width = (d.width >> first).max(1);
        d.height = (d.height >> first).max(1);
        d.mips = d.mips.checked_sub(first).filter(|&m| m != 0)?;
        Some(Texture::new(&d).ok()?.planes.swap_remove(0).layout)
    }
}

/// An archive's table and records.
#[derive(Clone, Debug, Default)]
pub struct Archive {
    /// In the order of their positions.
    pub blocks: Vec<Block>,
    /// In the file's order: a texture's index is its place here.
    pub records: Vec<Record>,
    /// Bytes of the unpacked archive.
    pub size: u64,
}

/// One texture's unpacked bytes: its record's index and `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub index: u32,
    pub start: u64,
    pub end: u64,
}

/// Why a texture's record does not match its archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    NoPlaces,
    LayoutLarger,
    LayoutSmaller,
    BlocksMissing,
    BlocksCutElsewhere,
    LevelOutsidePart,
    LevelsMissing,
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Fault::NoPlaces => "no places",
            Fault::LayoutLarger => "layout larger than archive",
            Fault::LayoutSmaller => "layout smaller than archive",
            Fault::BlocksMissing => "blocks do not cover the texture",
            Fault::BlocksCutElsewhere => "blocks cut elsewhere",
            Fault::LevelOutsidePart => "level outside its part",
            Fault::LevelsMissing => "levels missing",
        })
    }
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

impl Archive {
    /// Reads an archive of `len` bytes through `read(position, bytes)`.
    pub fn read(
        len: u64,
        mut read: impl FnMut(u64, &mut [u8]) -> std::io::Result<()>,
    ) -> std::io::Result<Archive> {
        let bad = |why: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, why.to_owned());
        let mut head = [0u8; 24];
        if len < 24 {
            return Err(bad("not a texture archive"));
        }
        read(0, &mut head)?;
        if &head[..4] != b"RDS5" {
            return Err(bad("not a texture archive"));
        }
        let word = |b: &[u8], at| u32_at(b, at).ok_or_else(|| bad("a short table"));
        let count = word(&head, 4)?.saturating_sub(1) as usize;
        let size = (u64::from(word(&head, 12)? & 0xFF_FFFF) << 32) | u64::from(word(&head, 8)?);
        let table = 24 + 8 * count as u64;
        if table + 16 > len {
            return Err(bad("a table past the end"));
        }
        let mut bytes = vec![0u8; 8 * count];
        read(24, &mut bytes)?;
        let raw: Vec<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default()))
            .collect();
        let (at, position) = (
            |e: u64| (e & 0xFF_FFFF) << 8,
            |e: u64| ((e >> 30) & 0x3F_FFFF) << 12,
        );
        if raw
            .last()
            .is_none_or(|&e| position(e) != size || at(e) > len)
        {
            return Err(bad("the table does not end at the archive's end"));
        }
        let mut blocks = Vec::with_capacity(count);
        for pair in raw.windows(2) {
            let (e, next_at, next_position) = (pair[0], at(pair[1]), position(pair[1]));
            let options = ((e >> 29) & 1 | ((e >> 26) & 7) << 1) as u32;
            let unpacked = next_position
                .checked_sub(position(e))
                .filter(|&s| s != 0 && s <= 1 << 30);
            let packed = next_at
                .checked_sub(at(e))
                .and_then(|s| s.checked_sub(if options == 0 { 0 } else { e >> 52 }));
            let (Some(unpacked), Some(packed)) =
                (unpacked, packed.filter(|&p| p != 0 && p <= 1 << 30))
            else {
                return Err(bad("blocks out of order"));
            };
            blocks.push(Block {
                at: at(e),
                packed: packed as u32,
                position: position(e),
                size: unpacked as u32,
                options,
            });
        }
        let records_at = table.next_multiple_of(256);
        let mut head = [0u8; 16];
        if records_at + 16 > len {
            return Err(bad("no texture records"));
        }
        read(records_at, &mut head)?;
        if &head[..4] != b"ETPF" {
            return Err(bad("no texture records"));
        }
        let count = word(&head, 8)? as usize;
        if records_at + 16 + 16 * count as u64 > len {
            return Err(bad("records past the end"));
        }
        let mut bytes = vec![0u8; 16 * count];
        read(records_at + 16, &mut bytes)?;
        let records = bytes
            .chunks_exact(16)
            .map(|c| Record {
                words: std::array::from_fn(|i| u32_at(c, 4 * i).unwrap_or_default()),
            })
            .collect();
        Ok(Archive {
            blocks,
            records,
            size,
        })
    }

    /// The blocks in `[from, to)` of the unpacked archive.
    pub fn blocks_in(&self, from: u64, to: u64) -> &[Block] {
        let a = self.blocks.partition_point(|b| b.position < from);
        let b = self.blocks.partition_point(|b| b.position < to);
        &self.blocks[a..b.max(a)]
    }

    /// Every texture by position (ties by index): each one's bytes end where
    /// the next one's start, the last one's at the archive's end.
    pub fn spans(&self) -> Vec<Span> {
        let mut order: Vec<u32> = (0..self.records.len() as u32).collect();
        order.sort_by_key(|&i| (self.records[i as usize].position(), i));
        let mut spans = Vec::with_capacity(order.len());
        for (k, &index) in order.iter().enumerate() {
            let start = self.records[index as usize].position();
            let end = order
                .get(k + 1)
                .map_or(self.size, |&j| self.records[j as usize].position());
            spans.push(Span {
                index,
                start,
                end: end.max(start),
            });
        }
        spans
    }

    /// The texture's places, if they fit its bytes in the archive: the
    /// layout covers them exactly, every region starts and ends on a block,
    /// every level lies inside its part, and every level of every slice has
    /// a part.
    pub fn check(&self, span: &Span) -> Result<Placed, Fault> {
        let r = &self.records[span.index as usize];
        let p = r.parts().ok_or(Fault::NoPlaces)?;
        let bytes = span.end - span.start;
        match p.bytes().cmp(&bytes) {
            std::cmp::Ordering::Greater => return Err(Fault::LayoutLarger),
            std::cmp::Ordering::Less => return Err(Fault::LayoutSmaller),
            std::cmp::Ordering::Equal => {}
        }
        let blocks = self.blocks_in(span.start, span.end);
        let covered = blocks.first().is_some_and(|b| b.position == span.start)
            && blocks.last().is_some_and(|b| b.end() == span.end);
        if !covered {
            return Err(Fault::BlocksMissing);
        }
        let on_block = |v: u64| {
            let at = span.start + v;
            at == span.end || blocks.binary_search_by_key(&at, |b| b.position).is_ok()
        };
        if p.regions
            .iter()
            .any(|&(at, len)| !on_block(at) || !on_block(at + len))
        {
            return Err(Fault::BlocksCutElsewhere);
        }
        let mut seen = std::collections::BTreeSet::new();
        for part in &p.parts {
            for level in part.levels.clone() {
                let (from, to) = p.level(part, level);
                let before = from < part.from as i64 && r.storage() != Storage::Prefixes;
                if before || from < 0 || to > part.to as i64 {
                    return Err(Fault::LevelOutsidePart);
                }
                seen.insert((level, part.slice));
            }
        }
        if seen.len() as u64 != u64::from(r.mips()) * u64::from(r.slices()) {
            return Err(Fault::LevelsMissing);
        }
        Ok(p)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const RETAIL: [[u32; 4]; 4] = [
        [0x60FF_C3FF, 0x0020_031B, 0xA9E, 0],
        [0x607F_C1FF, 0x00A0_0A9A, 0x1B63, 0],
        [0x60FF_C3FF, 0x0220_0243, 0xA060_0737, 0x00B0_0106],
        [0x600F_C03F, 0x0A40_1711, 0x28C0_0570, 0],
    ];

    pub(crate) fn at_page(words: [u32; 4], page: u32) -> Record {
        let mut r = Record { words };
        r.words[2] = (r.words[2] & !0x1F_FFFF) | page;
        r
    }

    pub(crate) struct Built {
        pub file: Vec<u8>,
        pub records: Vec<Record>,
        pub textures: Vec<Vec<u8>>,
    }

    pub(crate) fn entry(at: u64, position: u64, options: u32, padding: u64) -> u64 {
        assert_eq!(at % 256, 0);
        assert_eq!(position % 4096, 0);
        let zlib = u64::from(options & 1);
        let bc = u64::from((options >> 1) & 7);
        (at >> 8) | zlib << 29 | bc << 26 | (position >> 12) << 30 | padding << 52
    }

    pub(crate) fn archive(textures: &[(Record, Vec<u8>, Vec<u64>)]) -> Built {
        let mut blocks: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut records = Vec::new();
        let mut position = 0u64;
        for (record, bytes, cuts) in textures {
            let page = (position >> 12) as u32;
            let r = at_page(record.words, page);
            assert_eq!(bytes.len() % 4096, 0);
            let mut from = 0;
            for &cut in cuts.iter().chain(std::iter::once(&(bytes.len() as u64))) {
                if cut > from {
                    blocks.push((position + from, bytes[from as usize..cut as usize].to_vec()));
                    from = cut;
                }
            }
            records.push(r);
            position += bytes.len() as u64;
        }
        let count = blocks.len() + 1;
        let table = 24 + 8 * count as u64;
        let records_at = table.next_multiple_of(256);
        let mut data_at = (records_at + 16 + 16 * records.len() as u64).next_multiple_of(256);
        let mut file = vec![0u8; data_at as usize];
        file[..4].copy_from_slice(b"RDS5");
        file[4..8].copy_from_slice(&((count + 1) as u32).to_le_bytes());
        file[8..12].copy_from_slice(&(position as u32).to_le_bytes());
        file[12..16].copy_from_slice(&((position >> 32) as u32).to_le_bytes());
        let mut entries = Vec::new();
        for (at, bytes) in &blocks {
            entries.push(entry(data_at, *at, 0, 0));
            file.resize(data_at as usize, 0);
            file.extend_from_slice(bytes);
            data_at = (data_at + bytes.len() as u64).next_multiple_of(256);
        }
        entries.push(entry(data_at, position, 0, 0));
        file.resize(data_at as usize, 0);
        for (i, e) in entries.iter().enumerate() {
            file[24 + 8 * i..32 + 8 * i].copy_from_slice(&e.to_le_bytes());
        }
        let r = records_at as usize;
        file[r..r + 4].copy_from_slice(b"ETPF");
        file[r + 8..r + 12].copy_from_slice(&(records.len() as u32).to_le_bytes());
        for (i, rec) in records.iter().enumerate() {
            for (k, w) in rec.words.iter().enumerate() {
                let at = r + 16 + 16 * i + 4 * k;
                file[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        let textures = textures.iter().map(|t| t.1.clone()).collect();
        Built {
            file,
            records,
            textures,
        }
    }

    pub(crate) fn read(file: &[u8]) -> std::io::Result<Archive> {
        Archive::read(file.len() as u64, |at, out| {
            let from = usize::try_from(at).map_err(|_| std::io::ErrorKind::UnexpectedEof)?;
            let src = file
                .get(from..from + out.len())
                .ok_or(std::io::ErrorKind::UnexpectedEof)?;
            out.copy_from_slice(src);
            Ok(())
        })
    }

    pub(crate) fn sized(r: &Record) -> (Vec<u8>, Vec<u64>) {
        let p = r.parts().unwrap();
        let bytes = p.bytes();
        let mut cuts: Vec<u64> = p.regions.iter().flat_map(|&(a, l)| [a, a + l]).collect();
        cuts.sort_unstable();
        cuts.dedup();
        let data = (0..bytes).map(|i| (i * 31 + i / 4099) as u8).collect();
        (data, cuts)
    }

    #[test]
    fn retail_records_decode_their_fields_and_forms() {
        let rs: Vec<Record> = RETAIL.iter().map(|&words| Record { words }).collect();
        assert_eq!(
            (rs[0].width(), rs[0].height(), rs[0].depth(), rs[0].mips()),
            (1024, 1024, 1, 9)
        );
        assert_eq!(
            (rs[0].format(), rs[0].dimension(), rs[0].storage()),
            (99, Dimension::Tex2d, Storage::Levels)
        );
        assert_eq!((rs[0].entries(), rs[0].position()), (4, 0xA9E << 12));
        assert_eq!(rs[0].levels_of(0), 0..1);
        assert_eq!(rs[0].levels_of(3), 3..9);
        assert_eq!(
            (
                rs[1].width(),
                rs[1].height(),
                rs[1].depth(),
                rs[1].storage()
            ),
            (512, 512, 3, Storage::Levels)
        );
        assert_eq!(rs[2].storage(), Storage::Prefixes);
        assert_eq!(rs[2].position(), 0x737 << 12);
        assert_eq!(
            (rs[3].storage(), rs[3].depth(), rs[3].whole_sets()),
            (Storage::Images, 6, 2)
        );
        assert_eq!(rs[0].desc().swizzle, Swizzle::SW_64KB_D);
        assert_eq!(rs[3].desc().swizzle, Swizzle::SW_4KB_S);
        for r in &rs {
            let p = r.parts().unwrap();
            let mut seen = std::collections::BTreeSet::new();
            for part in &p.parts {
                assert!(part.from < part.to && part.to <= p.bytes());
                seen.extend(part.levels.clone().map(|l| (l, part.slice)));
            }
            assert_eq!(seen.len() as u32, r.mips() * r.slices(), "{:x?}", r.words);
        }
    }

    #[test]
    fn three_slices_in_place_lie_slice_after_slice_per_entry() {
        let r = Record { words: RETAIL[1] };
        let p = r.parts().unwrap();
        assert_eq!(p.parts.len() as u32, r.entries() * 3);
        for pair in p.parts.windows(2) {
            assert_eq!(pair[0].to, pair[1].from, "{pair:?}");
        }
        assert_eq!(p.parts[0].levels.end, r.mips());
        assert_eq!(p.parts.last().unwrap().levels, 0..1);
        assert_eq!(p.parts.last().unwrap().slice, 2);
    }

    #[test]
    fn block_encodings_cover_all_four_modes() {
        let block = |options| Block {
            at: 0,
            packed: 1,
            position: 0,
            size: 1,
            options,
        };
        assert_eq!(block(0).encoding(), Encoding::Raw);
        assert_eq!(block(1).encoding(), Encoding::Zlib);
        assert_eq!(block(4 << 1).encoding(), Encoding::Bcpack(4));
        assert_eq!(block(1 | 7 << 1).encoding(), Encoding::ZlibBcpack(7));
        assert_eq!(block(1 | 1 << 1).bcpack_format(), Some(1));
        assert!(block(1).zlib() && !block(2).zlib());
    }

    #[test]
    fn table_entries_carry_offsets_positions_encodings_and_padding() {
        let mut file = vec![0u8; 0x2000];
        file[..4].copy_from_slice(b"RDS5");
        file[4..8].copy_from_slice(&6u32.to_le_bytes());
        file[8..12].copy_from_slice(&0x4000u32.to_le_bytes());
        let entries = [
            entry(0x100, 0, 0, 0),
            entry(0x300, 0x1000, 1, 3),
            entry(0x500, 0x2000, 1 | 5 << 1, 0x10),
            entry(0x700, 0x3000, 3 << 1, 0),
            entry(0x900, 0x4000, 0, 0),
        ];
        for (i, e) in entries.iter().enumerate() {
            file[24 + 8 * i..32 + 8 * i].copy_from_slice(&e.to_le_bytes());
        }
        file[0x100..0x104].copy_from_slice(b"ETPF");
        let a = read(&file).unwrap();
        let got: Vec<(u64, u32, u64, u32, Encoding)> = a
            .blocks
            .iter()
            .map(|b| (b.at, b.packed, b.position, b.size, b.encoding()))
            .collect();
        assert_eq!(
            got,
            [
                (0x100, 0x200, 0, 0x1000, Encoding::Raw),
                (0x300, 0x200 - 3, 0x1000, 0x1000, Encoding::Zlib),
                (0x500, 0x200 - 0x10, 0x2000, 0x1000, Encoding::ZlibBcpack(5)),
                (0x700, 0x200, 0x3000, 0x1000, Encoding::Bcpack(3)),
            ]
        );
        assert_eq!((a.size, a.records.len()), (0x4000, 0));
        assert_eq!(a.blocks_in(0x1000, 0x3000).len(), 2);
        assert_eq!(a.blocks_in(0x1001, 0x3000).len(), 1);
        assert!(a.blocks_in(0x3000, 0x1000).is_empty());
    }

    #[test]
    fn broken_archives_are_refused() {
        let built = archive(&[(
            Record { words: RETAIL[2] },
            sized(&Record { words: RETAIL[2] }).0,
            vec![],
        )]);
        let good = built.file.clone();
        read(&good).unwrap();
        let refused = |f: &[u8]| read(f).unwrap_err().kind();
        let mut f = good.clone();
        f[0] = b'X';
        assert_eq!(refused(&f), std::io::ErrorKind::InvalidData);
        assert!(read(&good[..20]).is_err());
        let mut f = good.clone();
        f[4..8].copy_from_slice(&0x0100_0000u32.to_le_bytes());
        assert!(read(&f).is_err());
        let mut f = good.clone();
        f[8] ^= 0x10;
        assert!(read(&f).is_err());
        let mut f = good.clone();
        let first = u64::from_le_bytes(f[24..32].try_into().unwrap());
        let second = u64::from_le_bytes(f[32..40].try_into().unwrap());
        f[24..32].copy_from_slice(&second.to_le_bytes());
        f[32..40].copy_from_slice(&first.to_le_bytes());
        assert!(read(&f).is_err());
        let mut f = good.clone();
        let records_at = (24 + 8 * 2u64).next_multiple_of(256) as usize;
        f[records_at] = b'X';
        assert!(read(&f).is_err());
        let mut f = good.clone();
        f[records_at + 8..records_at + 12].copy_from_slice(&0x1000_0000u32.to_le_bytes());
        assert!(read(&f).is_err());
        assert!(read(&good[..good.len() - 256]).is_err());
    }

    #[test]
    fn built_archives_read_back_with_every_texture_checked() {
        let textures: Vec<(Record, Vec<u8>, Vec<u64>)> = RETAIL
            .iter()
            .map(|&words| {
                let r = Record { words };
                let (data, cuts) = sized(&r);
                (r, data, cuts)
            })
            .collect();
        let built = archive(&textures);
        let a = read(&built.file).unwrap();
        assert_eq!(a.records, built.records);
        let spans = a.spans();
        assert_eq!(spans.len(), 4);
        for (k, span) in spans.iter().enumerate() {
            assert_eq!(span.index as usize, k);
            assert_eq!(span.end - span.start, built.textures[k].len() as u64);
            let p = a.check(span).unwrap();
            assert_eq!(p.bytes(), span.end - span.start);
            let blocks = a.blocks_in(span.start, span.end);
            let mut joined = Vec::new();
            for b in blocks {
                joined.extend_from_slice(&built.file[b.at as usize..][..b.size as usize]);
            }
            assert!(joined == built.textures[k]);
        }
        assert_eq!(spans.last().unwrap().end, a.size);
    }

    #[test]
    fn checks_name_each_way_a_texture_misses_its_bytes() {
        let r = Record { words: RETAIL[0] };
        let (data, cuts) = sized(&r);
        let built = archive(&[(r, data.clone(), cuts.clone())]);
        let a = read(&built.file).unwrap();
        let span = a.spans()[0];
        assert!(a.check(&span).is_ok());
        let longer = Span {
            end: span.end + 4096,
            ..span
        };
        assert_eq!(a.check(&longer).unwrap_err(), Fault::LayoutSmaller);
        let shorter = Span {
            end: span.end - 4096,
            ..span
        };
        assert_eq!(a.check(&shorter).unwrap_err(), Fault::LayoutLarger);
        let whole = archive(&[(r, data.clone(), vec![])]);
        let a = read(&whole.file).unwrap();
        assert_eq!(
            a.check(&a.spans()[0]).unwrap_err(),
            Fault::BlocksCutElsewhere
        );
        let mut a = read(&built.file).unwrap();
        a.blocks.remove(0);
        assert_eq!(a.check(&span).unwrap_err(), Fault::BlocksMissing);
        let mut a = read(&built.file).unwrap();
        a.records[0].words[1] = (a.records[0].words[1] & !(0x7F << 3)) | 0x7F << 3;
        assert_eq!(a.check(&span).unwrap_err(), Fault::NoPlaces);
    }

    #[test]
    fn spans_order_by_position_and_end_at_the_next_texture() {
        let mut a = Archive {
            size: 0x9000,
            ..Default::default()
        };
        a.records = vec![
            at_page(RETAIL[0], 5),
            at_page(RETAIL[0], 1),
            at_page(RETAIL[0], 5),
        ];
        let spans = a.spans();
        assert_eq!(
            spans,
            [
                Span {
                    index: 1,
                    start: 0x1000,
                    end: 0x5000
                },
                Span {
                    index: 0,
                    start: 0x5000,
                    end: 0x5000
                },
                Span {
                    index: 2,
                    start: 0x5000,
                    end: 0x9000
                },
            ]
        );
    }
}
