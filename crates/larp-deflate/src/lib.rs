//! libdeflate's whole-buffer zlib decompression (libdeflate 1.27, Eric Biggers, MIT), built from its source folder
//! by `build.rs`, behind a small safe type: one decompressor per thread.

use std::ffi::c_void;
use std::mem::MaybeUninit;

unsafe extern "C" {
    fn libdeflate_alloc_decompressor() -> *mut c_void;
    fn libdeflate_free_decompressor(d: *mut c_void);
    fn libdeflate_zlib_decompress_ex(
        d: *mut c_void,
        input: *const c_void,
        in_nbytes: usize,
        out: *mut c_void,
        out_nbytes_avail: usize,
        actual_in_nbytes_ret: *mut usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
}

/// What a decompression ended with (`enum libdeflate_result`): 1 bad data, 2 short output (not given when the
/// actual size is asked for), 3 insufficient space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub i32);

/// A decompressor (a few KB of tables); not shared between threads.
pub struct Decompressor(*mut c_void);

impl Decompressor {
    pub fn new() -> Option<Decompressor> {
        // SAFETY: a plain call; null when out of memory.
        let d = unsafe { libdeflate_alloc_decompressor() };
        (!d.is_null()).then_some(Decompressor(d))
    }

    /// Decompresses the zlib stream at the start of `input` into `out`: the bytes written (the stream may be
    /// shorter than `out`; bytes after the stream in `input` are left alone). Its Adler-32 is checked.
    pub fn zlib(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        let len = out.len();
        let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), len) };
        self.zlib_uninit(input, out)
    }

    /// Like [`Self::zlib`] over uninitialized storage: only `Ok(n)` guarantees the first `n` bytes are written.
    pub fn zlib_uninit(
        &mut self,
        input: &[u8],
        out: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        let (mut used, mut written) = (0usize, 0usize);
        // SAFETY: a live decompressor; the input and output hold what is passed.
        let r = unsafe {
            libdeflate_zlib_decompress_ex(
                self.0,
                input.as_ptr().cast(),
                input.len(),
                out.as_mut_ptr().cast(),
                out.len(),
                &mut used,
                &mut written,
            )
        };
        if r == 0 { Ok(written) } else { Err(Error(r)) }
    }
}

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: the decompressor this owns.
        unsafe { libdeflate_free_decompressor(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &[u8] = b"hello hello hello hello";
    const HELLO: [u8; 20] = [
        0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x01, 0x68, 0x03, 0x08,
        0xb1, 0x00, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn zlib_uninit_matches_zlib_and_rejects_corrupt_or_short_streams() {
        let mut d = Decompressor::new().unwrap();
        let mut bad_adler = HELLO;
        bad_adler[15] ^= 1;
        let mut bad_header = HELLO;
        bad_header[1] ^= 1;
        let len = TEXT.len();
        for (input, size, expected) in [
            (&HELLO[..], len, Ok(len)),
            (&HELLO[..16], 64, Ok(len)),
            (&HELLO[..15], 64, Err(Error(1))),
            (&HELLO[..], len - 1, Err(Error(3))),
            (&bad_adler[..], 64, Err(Error(1))),
            (&bad_header[..], 64, Err(Error(1))),
            (&[][..], 64, Err(Error(1))),
        ] {
            let mut initialized = vec![0xa5; size];
            assert_eq!(d.zlib(input, &mut initialized), expected);
            let mut data = Vec::<u8>::with_capacity(size);
            let result = d.zlib_uninit(input, &mut data.spare_capacity_mut()[..size]);
            assert_eq!(result, expected);
            if let Ok(n) = result {
                assert_eq!(&initialized[..n], TEXT);
                assert!(initialized[n..].iter().all(|&b| b == 0xa5));
                unsafe { data.set_len(n) };
                assert_eq!(data, TEXT);
            }
        }
    }

    #[test]
    fn zlib_uninit_round_trips_a_large_stream_into_spare_capacity() {
        let mut d = Decompressor::new().unwrap();
        let text: Vec<u8> = (0..300_000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 27) as u8)
            .collect();
        let mut out = Vec::<u8>::with_capacity(text.len());
        let mut reference = vec![0u8; text.len()];
        let compressed = store_only_zlib(&text);
        let n = d
            .zlib_uninit(&compressed, out.spare_capacity_mut())
            .unwrap();
        unsafe { out.set_len(n) };
        assert_eq!(d.zlib(&compressed, &mut reference), Ok(text.len()));
        assert_eq!(out, text);
        assert_eq!(reference, text);
    }

    fn store_only_zlib(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let blocks = data.chunks(65_535);
        let count = blocks.len();
        for (i, block) in data.chunks(65_535).enumerate() {
            out.push(u8::from(i + 1 == count));
            let len = block.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(block);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in data {
            a = (a + u32::from(byte)) % 65_521;
            b = (b + a) % 65_521;
        }
        out.extend_from_slice(&((b << 16) | a).to_be_bytes());
        out
    }
}
