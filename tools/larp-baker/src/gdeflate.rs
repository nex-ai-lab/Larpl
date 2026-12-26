//! DirectStorage TileStream, as in microsoft/DirectStorage GDeflate/GDeflate/TileStream.h.
//! The NVIDIA compressor emits one 32-lane GDeflate page per tile, including
//! stored blocks for incompressible data. Empty input has no DirectStorage stream.
use anyhow::{Context, Result, bail, ensure};
use std::{
    cell::RefCell,
    ffi::{c_int, c_void},
    ops::RangeInclusive,
    ptr::null_mut,
    sync::OnceLock,
};
const TILE: usize = 65536;
const SCRATCH: usize = 3 * TILE;
pub const LEVELS: RangeInclusive<u8> = 1..=12;
pub const DEFAULT_LEVEL: u8 = 9;
unsafe extern "C" {
    fn page_bound() -> usize;
    fn page_compressor_new(level: c_int) -> *mut c_void;
    fn page_compressor_free(c: *mut c_void);
    fn page_encode(c: *mut c_void, src: *const u8, n: usize, out: *mut u8, cap: usize) -> usize;
    fn page_decompressor_new() -> *mut c_void;
    fn page_decompressor_free(d: *mut c_void);
    fn page_decode(
        d: *mut c_void,
        src: *const u8,
        n: usize,
        out: *mut u8,
        cap: usize,
    ) -> usize;
}
static READY: OnceLock<bool> = OnceLock::new();

fn ready() -> bool {
    *READY.get_or_init(|| {
        let probe = [0x5a_u8; 64];
        let mut page = vec![0_u8; SCRATCH];
        let mut back = [0_u8; 64];
        unsafe {
            let c = page_compressor_new(0);
            let d = page_decompressor_new();
            let n = if c.is_null() {
                0
            } else {
                page_encode(
                    c,
                    probe.as_ptr(),
                    probe.len(),
                    page.as_mut_ptr(),
                    page.len(),
                )
            };
            let decoded = (1..=page.len()).contains(&n)
                && page_decode(d, page.as_ptr(), n, back.as_mut_ptr(), back.len()) == back.len();
            page_compressor_free(c);
            page_decompressor_free(d);
            decoded && back == probe
        }
    })
}

struct Compressor {
    lazy: *mut c_void,
    stored: *mut c_void,
}

impl Compressor {
    fn new(level: u8) -> Self {
        if !ready() {
            return Self {
                lazy: null_mut(),
                stored: null_mut(),
            };
        }
        unsafe {
            Self {
                lazy: page_compressor_new(c_int::from(level)),
                stored: page_compressor_new(0),
            }
        }
    }

    fn tile(&self, tile: &[u8], scratch: &mut [u8]) -> Result<usize> {
        debug_assert!(READY.get().is_some());
        let bound = unsafe { page_bound() };
        for level in [self.lazy, self.stored] {
            // SAFETY: source and output slices are disjoint, live and sized as passed.
            let n = unsafe {
                page_encode(
                    level,
                    tile.as_ptr(),
                    tile.len(),
                    scratch.as_mut_ptr(),
                    scratch.len(),
                )
            };
            if (1..=bound).contains(&n) {
                return Ok(n);
            }
        }
        bail!("GDeflate compression failed")
    }
}

impl Drop for Compressor {
    fn drop(&mut self) {
        unsafe {
            page_compressor_free(self.lazy);
            page_compressor_free(self.stored);
        }
    }
}

struct Encoder {
    levels: [Option<Compressor>; 13],
    scratch: Vec<u8>,
}

impl Encoder {
    fn new() -> Self {
        Self {
            levels: Default::default(),
            scratch: vec![0; SCRATCH],
        }
    }

    fn encode(&mut self, data: &[u8], level: u8, verify_tiles: bool) -> Result<Vec<u8>> {
        ensure!(
            LEVELS.contains(&level),
            "GDeflate level {level} is outside 1..=12"
        );
        let c = self.levels[usize::from(level)].get_or_insert_with(|| Compressor::new(level));
        ensure!(
            !c.lazy.is_null() && !c.stored.is_null(),
            "GDeflate compressor allocation failed"
        );
        let count = u16::try_from(data.len().div_ceil(TILE))?;
        ensure!(count != 0, "empty GDeflate input");
        let mut out = vec![4, 251];
        out.extend(count.to_le_bytes());
        out.extend((1 | ((data.len() % TILE) as u32) << 2).to_le_bytes());
        let header = 8 + 4 * usize::from(count);
        out.resize(header, 0);
        for (i, tile) in data.chunks(TILE).enumerate() {
            let n = c.tile(tile, &mut self.scratch)?;
            if i != 0 {
                let off = u32::try_from(out.len() - header)?;
                out[8 + i * 4..12 + i * 4].copy_from_slice(&off.to_le_bytes());
            }
            out[8..12].copy_from_slice(&(n as u32).to_le_bytes());
            out.extend_from_slice(&self.scratch[..n]);
        }
        if verify_tiles {
            matches(&out, data).context("GDeflate verification failed")?;
        }
        Ok(out)
    }
}

struct Decoder {
    raw: *mut c_void,
    tile: Vec<u8>,
}

impl Decoder {
    fn new() -> Self {
        Self {
            raw: if ready() {
                unsafe { page_decompressor_new() }
            } else {
                null_mut()
            },
            tile: vec![0; TILE],
        }
    }

    fn page(&self, page: &[u8], out: &mut [u8]) -> Result<()> {
        debug_assert!(READY.get().is_some());
        // SAFETY: validated input range and a disjoint writable tile.
        let n = unsafe {
            page_decode(
                self.raw,
                page.as_ptr(),
                page.len(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        ensure!(n == out.len(), "bad GDeflate page");
        Ok(())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe { page_decompressor_free(self.raw) }
    }
}

thread_local! {
    static ENCODER: RefCell<Encoder> = RefCell::new(Encoder::new());
    static DECODER: RefCell<Decoder> = RefCell::new(Decoder::new());
}

pub fn encode(data: &[u8], level: u8) -> Result<Vec<u8>> {
    encode_tiles(data, level, true)
}

pub(crate) fn encode_tiles(data: &[u8], level: u8, verify_tiles: bool) -> Result<Vec<u8>> {
    ENCODER.with_borrow_mut(|e| e.encode(data, level, verify_tiles))
}

fn pages(src: &[u8], size: usize, mut page: impl FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
    let count = size.div_ceil(TILE);
    let header = 8 + 4 * count;
    ensure!(
        count > 0
            && src.len() > header
            && src[..2] == [4, 251]
            && usize::from(u16::from_le_bytes(src[2..4].try_into()?)) == count,
        "bad GDeflate header"
    );
    let word = |i| u32::from_le_bytes(src[i..i + 4].try_into().unwrap()) as usize;
    ensure!(word(4) == 1 | ((size % TILE) << 2), "bad tile length");
    let mut start = header;
    for i in 0..count {
        let end = if i + 1 == count {
            start + word(8)
        } else {
            header + word(12 + 4 * i)
        };
        ensure!(end > start && end <= src.len(), "bad tile range");
        page(i, &src[start..end])?;
        start = end;
    }
    ensure!(start == src.len(), "trailing bytes");
    Ok(())
}

pub fn decode(src: &[u8], size: usize) -> Result<Vec<u8>> {
    let mut out = vec![0; size];
    DECODER.with_borrow(|d| {
        pages(src, size, |i, page| {
            d.page(page, &mut out[i * TILE..size.min((i + 1) * TILE)])
        })
    })?;
    Ok(out)
}

pub fn matches(src: &[u8], data: &[u8]) -> Result<()> {
    DECODER.with_borrow_mut(|d| {
        let mut scratch = std::mem::take(&mut d.tile);
        let checked = pages(src, data.len(), |i, page| {
            let expected = &data[i * TILE..data.len().min((i + 1) * TILE)];
            let tile = &mut scratch[..expected.len()];
            d.page(page, tile)?;
            ensure!(tile == expected, "GDeflate page decodes to different bytes");
            Ok(())
        });
        d.tile = scratch;
        checked
    })
}

pub fn inspect(src: &[u8], size: usize, decode_pages: bool) -> Result<()> {
    DECODER.with_borrow_mut(|d| {
        let mut scratch = std::mem::take(&mut d.tile);
        let checked = pages(src, size, |i, page| {
            if decode_pages {
                d.page(page, &mut scratch[..TILE.min(size - i * TILE)])?;
            }
            Ok(())
        });
        d.tile = scratch;
        checked
    })
}
#[cfg(test)]
pub(crate) mod noise {
    pub const SIZES: [usize; 9] = [
        1, 65_535, 65_536, 65_537, 80_104, 150_368, 1_525_984, 1_922_208, 4_370_688,
    ];
    pub const LIVE: [usize; 6] = [65_536, 80_104, 150_368, 1_525_984, 1_922_208, 4_370_688];
    pub const ALPHABETS: [u64; 3] = [256, 254, 253];

    pub fn bytes(n: usize, symbols: u64) -> Vec<u8> {
        let mut state = n as u64 ^ symbols << 32;
        (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) % symbols) as u8
            })
            .collect()
    }

    pub fn prose(n: usize) -> Vec<u8> {
        const WORDS: [&str; 8] = [
            "archive ", "request ", "texture ", "stream ", "tile ", "page ", "mip ", "lane ",
        ];
        let picks = bytes(n, WORDS.len() as u64);
        let mut out: Vec<u8> = picks
            .iter()
            .flat_map(|&i| WORDS[usize::from(i)].bytes())
            .take(n)
            .collect();
        out.resize(n, b' ');
        out
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn tile_lengths(stream: &[u8], size: usize) -> Vec<usize> {
        let count = size.div_ceil(TILE);
        let word = |i: usize| u32::from_le_bytes(stream[i..i + 4].try_into().unwrap()) as usize;
        let mut starts: Vec<usize> = (1..count).map(|i| word(8 + 4 * i)).collect();
        starts.insert(0, 0);
        starts.push(starts[count - 1] + word(8));
        assert_eq!(starts[count], stream.len() - 8 - 4 * count);
        starts.windows(2).map(|w| w[1] - w[0]).collect()
    }
    fn lazy(level: u8) -> usize {
        ENCODER.with_borrow(|e| e.levels[usize::from(level)].as_ref().unwrap().lazy as usize)
    }
    fn scratch() -> usize {
        ENCODER.with_borrow(|e| {
            assert_eq!(e.scratch.len(), SCRATCH);
            e.scratch.as_ptr() as usize
        })
    }
    #[test]
    fn near_incompressible_noise_round_trips_inside_the_page_bound() {
        let bound = unsafe { page_bound() };
        for level in [6, 9] {
            for symbols in noise::ALPHABETS {
                for n in noise::SIZES {
                    let input = noise::bytes(n, symbols);
                    let stream = encode(&input, level).unwrap();
                    assert!(
                        decode(&stream, n).unwrap() == input,
                        "level {level}, {symbols} symbols, {n} bytes"
                    );
                    let longest = tile_lengths(&stream, n).into_iter().max().unwrap();
                    assert!(
                        longest <= bound,
                        "level {level}, {symbols} symbols, {n} bytes: {longest}"
                    );
                }
            }
        }
    }
    #[test]
    fn live_incompressible_lengths_fall_back_to_stored_tiles_at_levels_6_and_9() {
        let bound = unsafe { page_bound() };
        for level in [6, 9] {
            for symbols in [254, 253] {
                for n in noise::LIVE {
                    let input = noise::bytes(n, symbols);
                    let stream = encode(&input, level).unwrap();
                    assert!(stream.len() > n, "level {level}, {symbols} symbols, {n} bytes");
                    assert!(tile_lengths(&stream, n).into_iter().all(|t| t <= bound));
                    matches(&stream, &input).unwrap();
                    assert!(decode(&stream, n).unwrap() == input);
                }
            }
        }
    }
    #[test]
    fn tile_encoder_stays_inside_its_scratch() {
        const GUARD: usize = 4096;
        let bound = unsafe { page_bound() };
        for (level, sizes) in [
            (1, &noise::SIZES[..6]),
            (6, &noise::SIZES[..]),
            (9, &noise::SIZES[..]),
            (12, &noise::SIZES[..6]),
        ] {
            let c = Compressor::new(level);
            let mut lazy_past_bound = 0;
            for symbols in noise::ALPHABETS {
                for &n in sizes {
                    for tile in noise::bytes(n, symbols).chunks(TILE) {
                        let mut buf = vec![0xA5u8; SCRATCH + GUARD];
                        let lazy = unsafe {
                            page_encode(
                                c.lazy,
                                tile.as_ptr(),
                                tile.len(),
                                buf.as_mut_ptr(),
                                SCRATCH,
                            )
                        };
                        lazy_past_bound += usize::from(lazy > bound);
                        let n = c.tile(tile, &mut buf[..SCRATCH]).unwrap();
                        assert!(n <= bound);
                        assert!(buf[SCRATCH..].iter().all(|&b| b == 0xA5));
                    }
                }
            }
            assert!(lazy_past_bound > 0, "level {level}");
        }
    }
    #[test]
    fn compressor_and_scratch_live_for_the_baking_thread() {
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let worker = || {
                encode(&[5; TILE + 1], 9).unwrap();
                let first = (lazy(9), scratch());
                barrier.wait();
                encode(&[9; 17], 9).unwrap();
                encode(&noise::bytes(TILE * 3, 254), 9).unwrap();
                assert_eq!(first, (lazy(9), scratch()));
                encode(&[9; 17], 6).unwrap();
                assert_ne!(lazy(6), lazy(9));
                assert_eq!(first, (lazy(9), scratch()));
                first
            };
            let a = scope.spawn(worker);
            let b = scope.spawn(worker);
            let (a, b) = (a.join().unwrap(), b.join().unwrap());
            assert_ne!(a.0, b.0);
            assert_ne!(a.1, b.1);
        });
    }
    #[test]
    fn level_reaches_the_compressor_and_is_bounded() {
        let input = noise::prose(TILE * 2 + 311);
        let fast = encode(&input, 1).unwrap();
        let default = encode(&input, DEFAULT_LEVEL).unwrap();
        let best = encode(&input, 12).unwrap();
        assert!(best.len() < default.len() && default.len() < fast.len());
        assert_eq!(default, encode(&input, 9).unwrap());
        for stream in [&fast, &default, &best] {
            assert_eq!(decode(stream, input.len()).unwrap(), input);
        }
        for level in [0, 13, u8::MAX] {
            let err = encode(&input, level).unwrap_err();
            assert!(err.to_string().contains("outside 1..=12"), "{err}");
        }
    }
    #[test]
    fn fresh_threads_wait_for_the_one_time_setup_and_agree() {
        let data = noise::prose(TILE + 900);
        let gate = std::sync::Barrier::new(16);
        let streams: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..16)
                .map(|_| {
                    scope.spawn(|| {
                        gate.wait();
                        let stream = encode(&data, 6).unwrap();
                        inspect(&stream, data.len(), true).unwrap();
                        stream
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        assert_eq!(READY.get(), Some(&true));
        assert!(streams.iter().all(|stream| *stream == streams[0]));
        assert_eq!(decode(&streams[0], data.len()).unwrap(), data);
    }
    #[test]
    fn gdeflate_round_trip() {
        for level in [1, 6, 9, 12] {
            assert!(encode(&[], level).is_err());
            for n in [1, 17, TILE - 1, TILE, TILE + 1, TILE * 4 + 317] {
                let mut seed = 373u32;
                let noise: Vec<u8> = (0..n)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed as u8
                    })
                    .collect();
                for input in [vec![0x56; n], noise] {
                    let stream = encode(&input, level).unwrap();
                    assert_eq!(decode(&stream, n).unwrap(), input);
                    assert!(decode(&stream[..stream.len() - 1], n).is_err());
                    inspect(&stream, n, true).unwrap();
                    assert!(inspect(&stream[..stream.len() - 1], n, false).is_err());
                    assert!(inspect(&stream, n + 1, false).is_err());
                }
            }
        }
    }
    #[test]
    fn matches_and_inspect_reject_wrong_pages() {
        let input = noise::prose(TILE + 900);
        let stream = encode(&input, 6).unwrap();
        matches(&stream, &input).unwrap();
        let mut other = input.clone();
        *other.last_mut().unwrap() ^= 1;
        assert!(matches(&stream, &other).is_err());
        let header = 8 + 4 * 2;
        let mut garbage = stream.clone();
        garbage[header..].fill(0xFF);
        inspect(&garbage, input.len(), false).unwrap();
        assert!(inspect(&garbage, input.len(), true).is_err());
        assert!(matches(&garbage, &input).is_err());
        assert!(decode(&garbage, input.len()).is_err());
    }
}
