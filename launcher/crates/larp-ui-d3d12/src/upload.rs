use std::ops::Range;

use larp_ui::primitives::FramePacket;

use crate::ring::{CLIP_BYTES, SLOT_BYTES, SLOTS, TOTAL_BYTES, UploadRing};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadError {
    Empty,
    BadSlot(usize),
    RingSize {
        expected: usize,
        got: usize,
    },
    QuadBytes {
        max: usize,
        got: usize,
    },
    ClipBytes {
        max: usize,
        got: usize,
    },
    SourceSize {
        expected: usize,
        got: usize,
    },
    PitchTooSmall {
        pitch: usize,
        row: usize,
    },
    OutOfBounds {
        end: usize,
        len: usize,
    },
    Overflow,
    Dimensions {
        expected: (u32, u32),
        got: (u32, u32),
    },
    StaleGeneration {
        expected: u64,
        got: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotWrite {
    pub quads: u32,
    pub clips: u32,
}

fn window(len: usize, start: usize, size: usize) -> Result<Range<usize>, UploadError> {
    let end = start.checked_add(size).ok_or(UploadError::Overflow)?;
    if end > len {
        return Err(UploadError::OutOfBounds { end, len });
    }
    Ok(start..end)
}

pub fn write_slot(
    ring_bytes: &mut [u8],
    slot: usize,
    packet: &FramePacket,
) -> Result<SlotWrite, UploadError> {
    if ring_bytes.len() != TOTAL_BYTES {
        return Err(UploadError::RingSize {
            expected: TOTAL_BYTES,
            got: ring_bytes.len(),
        });
    }
    if slot >= SLOTS {
        return Err(UploadError::BadSlot(slot));
    }
    let quads = packet.quad_bytes();
    let clips = packet.clip_bytes();
    if quads.len() > SLOT_BYTES {
        return Err(UploadError::QuadBytes {
            max: SLOT_BYTES,
            got: quads.len(),
        });
    }
    if clips.is_empty() {
        return Err(UploadError::Empty);
    }
    if clips.len() > CLIP_BYTES {
        return Err(UploadError::ClipBytes {
            max: CLIP_BYTES,
            got: clips.len(),
        });
    }
    let len = ring_bytes.len();
    let q = window(len, UploadRing::quad_offset(slot), quads.len())?;
    let c = window(len, UploadRing::clip_offset(slot), clips.len())?;
    ring_bytes[q].copy_from_slice(quads);
    ring_bytes[c].copy_from_slice(clips);
    Ok(SlotWrite {
        quads: packet.quads().len() as u32,
        clips: packet.clips().len() as u32,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    pub offset: u64,
    pub row_pitch: u32,
    pub width: u32,
    pub height: u32,
    pub bytes_per_pixel: u32,
    pub total: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rows {
    offset: usize,
    pitch: usize,
    row: usize,
    count: usize,
}

impl Footprint {
    fn rows(&self, mapped_len: usize) -> Result<Rows, UploadError> {
        let row = (self.width as usize)
            .checked_mul(self.bytes_per_pixel as usize)
            .ok_or(UploadError::Overflow)?;
        let pitch = self.row_pitch as usize;
        let count = self.height as usize;
        if row == 0 || count == 0 {
            return Err(UploadError::Empty);
        }
        if pitch < row {
            return Err(UploadError::PitchTooSmall { pitch, row });
        }
        let offset = usize::try_from(self.offset).map_err(|_| UploadError::Overflow)?;
        let total = usize::try_from(self.total).map_err(|_| UploadError::Overflow)?;
        let end = pitch
            .checked_mul(count - 1)
            .and_then(|v| v.checked_add(row))
            .and_then(|v| v.checked_add(offset))
            .ok_or(UploadError::Overflow)?;
        let limit = mapped_len.min(total);
        if end > limit {
            return Err(UploadError::OutOfBounds { end, len: limit });
        }
        Ok(Rows {
            offset,
            pitch,
            row,
            count,
        })
    }

    pub fn packed_len(&self) -> Result<usize, UploadError> {
        (self.width as usize)
            .checked_mul(self.bytes_per_pixel as usize)
            .and_then(|v| v.checked_mul(self.height as usize))
            .ok_or(UploadError::Overflow)
    }
}

pub fn copy_rows_in(mapped: &mut [u8], fp: &Footprint, src: &[u8]) -> Result<(), UploadError> {
    let rows = fp.rows(mapped.len())?;
    let expected = rows.row * rows.count;
    if src.len() != expected {
        return Err(UploadError::SourceSize {
            expected,
            got: src.len(),
        });
    }
    for (y, line) in src.chunks_exact(rows.row).enumerate() {
        let at = rows.offset + y * rows.pitch;
        mapped[at..at + rows.row].copy_from_slice(line);
    }
    Ok(())
}

pub fn copy_rows_out(mapped: &[u8], fp: &Footprint, dst: &mut [u8]) -> Result<(), UploadError> {
    let rows = fp.rows(mapped.len())?;
    let expected = rows.row * rows.count;
    if dst.len() != expected {
        return Err(UploadError::SourceSize {
            expected,
            got: dst.len(),
        });
    }
    for (y, line) in dst.chunks_exact_mut(rows.row).enumerate() {
        let at = rows.offset + y * rows.pitch;
        line.copy_from_slice(&mapped[at..at + rows.row]);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizedResource {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
}

impl SizedResource {
    pub fn check(&self, width: u32, height: u32, generation: u64) -> Result<(), UploadError> {
        if generation != self.generation {
            return Err(UploadError::StaleGeneration {
                expected: self.generation,
                got: generation,
            });
        }
        if (width, height) != (self.width, self.height) {
            return Err(UploadError::Dimensions {
                expected: (self.width, self.height),
                got: (width, height),
            });
        }
        Ok(())
    }

    pub fn resized(self, width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            generation: self.generation + 1,
        }
    }
}

pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let (kept, shift) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        (man | 0x80_0000, (14 - e) as u32)
    } else {
        (((e as u32) << 23) | man, 13)
    };
    let half = kept >> shift;
    let rem = kept & ((1 << shift) - 1);
    let mid = 1 << (shift - 1);
    let rounded = if rem > mid || (rem == mid && half & 1 == 1) {
        half + 1
    } else {
        half
    };
    sign | rounded as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => sign * m * 2f32.powi(-24),
        31 if m == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::AUX_BYTES;
    use larp_ui::primitives::{
        GlassRegion, MAX_CLIPS, MAX_GLASS, MAX_QUADS, OutputSpec, PacketError, QuadInstance,
        SLOT_MIDDLE,
    };

    const GUARD: u8 = 0xA5;

    fn packet(quads: usize, clips: usize, glass: usize) -> FramePacket {
        let mut p = FramePacket::with_capacity();
        p.reset(OutputSpec::new(1920, 1080, 1), 1);
        let mut q: QuadInstance = bytemuck::Zeroable::zeroed();
        q.color[0] = 0x1234_5678;
        p.force_quads(&vec![q; quads]);
        p.force_clips(clips);
        p.force_glass(&vec![
            GlassRegion {
                rect: [0, 0, 64, 64],
                slot: SLOT_MIDDLE,
            };
            glass
        ]);
        p
    }

    fn guarded() -> Vec<u8> {
        vec![GUARD; TOTAL_BYTES]
    }

    fn untouched_outside(buf: &[u8], slot: usize, quad_len: usize, clip_len: usize) -> bool {
        let q = UploadRing::quad_offset(slot);
        let c = UploadRing::clip_offset(slot);
        buf.iter().enumerate().all(|(i, &b)| {
            let inside = (q..q + quad_len).contains(&i) || (c..c + clip_len).contains(&i);
            inside || b == GUARD
        })
    }

    #[test]
    fn quad_bounds_are_enforced_in_every_slot_with_guards_intact() {
        let spec = OutputSpec::new(1920, 1080, 1);
        for slot in 0..SLOTS {
            for n in [16_383usize, MAX_QUADS] {
                let p = packet(n, 1, 0);
                assert!(p.validate(spec).is_ok());
                let mut buf = guarded();
                let w = write_slot(&mut buf, slot, &p).unwrap();
                assert_eq!(w.quads as usize, n);
                assert!(untouched_outside(&buf, slot, n * 64, 16));
                let q = UploadRing::quad_offset(slot);
                assert_eq!(&buf[q..q + n * 64], p.quad_bytes());
            }
            for n in [MAX_QUADS + 1, 16_457] {
                let p = packet(n, 1, 0);
                assert_eq!(p.validate(spec), Err(PacketError::QuadsFull));
                let mut buf = guarded();
                assert_eq!(
                    write_slot(&mut buf, slot, &p),
                    Err(UploadError::QuadBytes {
                        max: SLOT_BYTES,
                        got: n * 64
                    })
                );
                assert!(buf.iter().all(|&b| b == GUARD));
            }
        }
    }

    #[test]
    fn clip_bounds_are_enforced_in_every_slot_with_guards_intact() {
        let spec = OutputSpec::new(1920, 1080, 1);
        for slot in 0..SLOTS {
            for n in [63usize, MAX_CLIPS] {
                let p = packet(4, n, 0);
                assert!(p.validate(spec).is_ok());
                let mut buf = guarded();
                assert_eq!(write_slot(&mut buf, slot, &p).unwrap().clips as usize, n);
                assert!(untouched_outside(&buf, slot, 4 * 64, n * 16));
                assert!(n * 16 <= AUX_BYTES);
            }
            let p = packet(4, MAX_CLIPS + 1, 0);
            assert_eq!(p.validate(spec), Err(PacketError::ClipsFull));
            let mut buf = guarded();
            assert_eq!(
                write_slot(&mut buf, slot, &p),
                Err(UploadError::ClipBytes {
                    max: CLIP_BYTES,
                    got: (MAX_CLIPS + 1) * 16
                })
            );
            assert!(buf.iter().all(|&b| b == GUARD));
        }
    }

    #[test]
    fn glass_bounds_are_enforced_before_any_slot_is_written() {
        let spec = OutputSpec::new(1920, 1080, 1);
        for n in [7usize, MAX_GLASS] {
            assert!(packet(4, 1, n).validate(spec).is_ok());
        }
        for n in [MAX_GLASS + 1, 11] {
            assert_eq!(packet(4, 1, n).validate(spec), Err(PacketError::GlassFull));
        }
    }

    #[test]
    fn write_slot_rejects_a_wrong_ring_and_a_bad_slot() {
        let p = packet(1, 1, 0);
        let mut small = vec![0u8; TOTAL_BYTES - 1];
        assert_eq!(
            write_slot(&mut small, 0, &p),
            Err(UploadError::RingSize {
                expected: TOTAL_BYTES,
                got: TOTAL_BYTES - 1
            })
        );
        let mut buf = guarded();
        assert_eq!(
            write_slot(&mut buf, SLOTS, &p),
            Err(UploadError::BadSlot(SLOTS))
        );
        assert_eq!(
            write_slot(&mut buf, 0, &packet(1, 0, 0)),
            Err(UploadError::Empty)
        );
    }

    fn fp(width: u32, height: u32, pitch: u32) -> Footprint {
        Footprint {
            offset: 512,
            row_pitch: pitch,
            width,
            height,
            bytes_per_pixel: 4,
            total: 512 + pitch as u64 * height as u64,
        }
    }

    #[test]
    fn row_copies_are_checked_against_the_footprint() {
        let f = fp(5, 3, 256);
        let mut mapped = vec![GUARD; f.total as usize];
        let src: Vec<u8> = (0..60u8).collect();
        assert_eq!(
            copy_rows_in(&mut mapped, &f, &[]),
            Err(UploadError::SourceSize {
                expected: 60,
                got: 0
            })
        );
        assert_eq!(
            copy_rows_in(&mut mapped, &f, &src[..59]),
            Err(UploadError::SourceSize {
                expected: 60,
                got: 59
            })
        );
        let stale: Vec<u8> = vec![1; 4 * 4 * 3];
        assert_eq!(
            copy_rows_in(&mut mapped, &f, &stale),
            Err(UploadError::SourceSize {
                expected: 60,
                got: 48
            })
        );
        assert!(mapped.iter().all(|&b| b == GUARD));
        copy_rows_in(&mut mapped, &f, &src).unwrap();
        for y in 0..3 {
            let at = 512 + y * 256;
            assert_eq!(&mapped[at..at + 20], &src[y * 20..y * 20 + 20]);
            assert!(mapped[at + 20..at + 256].iter().all(|&b| b == GUARD));
        }
        let mut back = vec![0u8; 60];
        copy_rows_out(&mapped, &f, &mut back).unwrap();
        assert_eq!(back, src);
    }

    #[test]
    fn row_copies_reject_bad_footprints() {
        let mut mapped = vec![0u8; 4096];
        assert_eq!(
            copy_rows_in(&mut mapped, &fp(0, 3, 256), &[]),
            Err(UploadError::Empty)
        );
        assert_eq!(
            copy_rows_in(&mut mapped, &fp(100, 2, 256), &[0; 800]),
            Err(UploadError::PitchTooSmall {
                pitch: 256,
                row: 400
            })
        );
        let tall = fp(16, 32, 256);
        assert!(matches!(
            copy_rows_in(&mut mapped, &tall, &vec![0; 16 * 4 * 32]),
            Err(UploadError::OutOfBounds { .. })
        ));
        let huge = Footprint {
            offset: u64::MAX,
            ..fp(1, 1, 256)
        };
        assert!(copy_rows_in(&mut mapped, &huge, &[0; 4]).is_err());
    }

    #[test]
    fn a_resized_resource_rejects_uploads_prepared_for_the_old_generation() {
        let r = SizedResource {
            width: 1920,
            height: 1080,
            generation: 3,
        };
        assert_eq!(r.check(1920, 1080, 3), Ok(()));
        assert_eq!(
            r.check(1280, 720, 3),
            Err(UploadError::Dimensions {
                expected: (1920, 1080),
                got: (1280, 720)
            })
        );
        let resized = r.resized(1280, 720);
        assert_eq!(
            resized.check(1280, 720, 3),
            Err(UploadError::StaleGeneration {
                expected: 4,
                got: 3
            })
        );
        assert_eq!(resized.check(1280, 720, 4), Ok(()));
    }

    #[test]
    fn half_floats_round_trip_and_round_to_nearest_even() {
        for (v, bits) in [
            (0.0f32, 0x0000u16),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (0.5, 0x3800),
            (65504.0, 0x7bff),
            (1e6, 0x7c00),
            (2f32.powi(-24), 0x0001),
            (2f32.powi(-14), 0x0400),
            (1.0 + 2f32.powi(-11), 0x3c00),
            (1.0 + 3.0 * 2f32.powi(-11), 0x3c02),
        ] {
            assert_eq!(f32_to_f16(v), bits, "{v}");
        }
        for h in (0u16..0x7c00).step_by(7) {
            assert_eq!(f32_to_f16(f16_to_f32(h)), h);
        }
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    }
}
