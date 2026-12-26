use bytemuck::{Pod, Zeroable};

use crate::hits::{HitMap, MAX_HITS};
use crate::theme::Rgba;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Solid = 0,
    Gradient = 1,
    Border = 2,
    Glass = 3,
    Glyph = 4,
    SparklineSeg = 5,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    RoundRect = 0,
    Octagon = 1,
    TriangleRight = 2,
    TriangleLeft = 3,
    TriangleUp = 4,
    TriangleDown = 5,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct QuadInstance {
    pub rect: [f32; 4],
    pub radii: [u16; 4],
    pub uv: [u16; 4],
    pub color: [u32; 3],
    pub stroke: f32,
    pub param: f32,
    pub kind: u8,
    pub shape: u8,
    pub sheen: u8,
    pub opacity: u8,
    pub clip: u32,
    pub aux: f32,
}

pub const QUAD_BYTES: usize = 64;
pub const CLIP_BYTES_EACH: usize = 16;
pub const RADIUS_UNITS_PER_PX: f32 = 4.0;
pub const MAX_QUADS: usize = 16_384;
pub const MAX_CLIPS: usize = 64;
pub const MAX_GLASS: usize = 8;
pub const MAX_OUTPUT_DIM: u32 = 16_384;

impl QuadInstance {
    pub fn kind(&self) -> Kind {
        match self.kind {
            0 => Kind::Solid,
            1 => Kind::Gradient,
            2 => Kind::Border,
            3 => Kind::Glass,
            4 => Kind::Glyph,
            _ => Kind::SparklineSeg,
        }
    }

    pub fn radius_px(&self, corner: usize) -> f32 {
        self.radii[corner] as f32 / RADIUS_UNITS_PER_PX
    }

    pub fn colors(&self) -> [Rgba; 3] {
        self.color.map(Rgba::unpack)
    }

    pub fn raster_bounds(&self) -> [i32; 4] {
        let (x0, y0, x1, y1) = match self.kind() {
            Kind::SparklineSeg => {
                let pad = self.stroke * 0.5 + 2.0;
                (
                    self.rect[0].min(self.rect[2]) - pad,
                    self.rect[1].min(self.rect[3]) - pad,
                    self.rect[0].max(self.rect[2]) + pad,
                    self.rect[1].max(self.rect[3]) + pad,
                )
            }
            Kind::Glyph => (self.rect[0], self.rect[1], self.rect[2], self.rect[3]),
            Kind::Border => {
                let pad = 2.0 + self.param.max(0.0);
                (
                    self.rect[0] - pad,
                    self.rect[1] - pad,
                    self.rect[2] + pad,
                    self.rect[3] + pad,
                )
            }
            _ => (
                self.rect[0] - 1.0,
                self.rect[1] - 1.0,
                self.rect[2] + 1.0,
                self.rect[3] + 1.0,
            ),
        };
        [
            x0.floor() as i32,
            y0.floor() as i32,
            x1.ceil() as i32,
            y1.ceil() as i32,
        ]
    }
}

pub fn pack_radius(px: f32) -> u16 {
    (px.max(0.0) * RADIUS_UNITS_PER_PX)
        .round()
        .min(u16::MAX as f32) as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    pub fn inset(&self, dx: f32, dy: f32) -> Rect {
        Rect::new(
            self.x + dx,
            self.y + dy,
            self.w - 2.0 * dx,
            self.h - 2.0 * dy,
        )
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && y >= self.y && x < self.right() && y < self.bottom()
    }

    pub fn scaled(&self, s: f32) -> Rect {
        Rect::new(self.x * s, self.y * s, self.w * s, self.h * s)
    }

    pub fn snapped(&self) -> Rect {
        let (x0, y0) = (self.x.round(), self.y.round());
        Rect::new(
            x0,
            y0,
            self.right().round() - x0,
            self.bottom().round() - y0,
        )
    }

    pub fn union(&self, o: &Rect) -> Rect {
        let (x0, y0) = (self.x.min(o.x), self.y.min(o.y));
        Rect::new(
            x0,
            y0,
            self.right().max(o.right()) - x0,
            self.bottom().max(o.bottom()) - y0,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GlassRegion {
    pub rect: [i32; 4],
    pub slot: u32,
}

pub const SLOT_MIDDLE: u32 = 1;
pub const SLOT_CORNER: u32 = 2;
pub const SLOT_TOP: u32 = 4;
pub const SLOT_ALL: u32 = SLOT_MIDDLE | SLOT_CORNER | SLOT_TOP;
pub const SLOT_BITS: [u32; 3] = [SLOT_MIDDLE, SLOT_CORNER, SLOT_TOP];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct OutputSpec {
    pub width: u32,
    pub height: u32,
    pub epoch: u32,
}

impl OutputSpec {
    pub const fn new(width: u32, height: u32, epoch: u32) -> Self {
        Self {
            width,
            height,
            epoch,
        }
    }

    pub fn resized(self, width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            epoch: self.epoch.wrapping_add(1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct Stamp {
    pub epoch: u32,
    pub revision: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PacketSequencer {
    last: u64,
}

impl PacketSequencer {
    pub const fn new() -> Self {
        Self { last: 0 }
    }

    #[expect(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.last += 1;
        self.last
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketError {
    ZeroOutput,
    OutputTooLarge {
        width: u32,
        height: u32,
    },
    OutputMismatch {
        expected: OutputSpec,
        got: OutputSpec,
    },
    QuadsFull,
    ClipsFull,
    GlassFull,
    HitsFull,
    ClipIndex {
        quad: u32,
        clip: u32,
        clips: u32,
    },
    ClipDepth,
    ClipUnderflow,
    NoSlot,
    BadSlot(u32),
    SlotReopened(u32),
    SlotRange,
    GlassOutside {
        index: u32,
    },
    Stale {
        displayed: Stamp,
        got: Stamp,
    },
    AtlasGeneration {
        expected: u64,
        got: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SlotRange {
    pub start: u32,
    pub len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketCounts {
    pub quads: usize,
    pub clips: usize,
    pub glass: usize,
}

#[derive(Clone, Debug, Default)]
pub struct FramePacket {
    spec: OutputSpec,
    stamp: Stamp,
    slot_mask: u32,
    open_slot: Option<usize>,
    ranges: [SlotRange; 3],
    atlas_generation: u64,
    atlas_revision: u64,
    clips: Vec<[f32; 4]>,
    quads: Vec<QuadInstance>,
    glass: Vec<GlassRegion>,
    hits: HitMap,
}

pub fn slot_index(bit: u32) -> Result<usize, PacketError> {
    SLOT_BITS
        .iter()
        .position(|&b| b == bit)
        .ok_or(PacketError::BadSlot(bit))
}

impl FramePacket {
    pub fn with_capacity() -> Self {
        let mut clips = Vec::with_capacity(MAX_CLIPS);
        clips.push([0.0, 0.0, 0.0, 0.0]);
        Self {
            clips,
            quads: Vec::with_capacity(MAX_QUADS),
            glass: Vec::with_capacity(MAX_GLASS),
            hits: HitMap::with_capacity(MAX_HITS),
            ..Default::default()
        }
    }

    pub fn reset(&mut self, spec: OutputSpec, revision: u64) {
        self.spec = spec;
        self.atlas_generation = 0;
        self.atlas_revision = 0;
        self.stamp = Stamp {
            epoch: spec.epoch,
            revision,
        };
        self.slot_mask = 0;
        self.open_slot = None;
        self.ranges = [SlotRange::default(); 3];
        self.clips.clear();
        self.clips
            .push([0.0, 0.0, spec.width as f32, spec.height as f32]);
        self.quads.clear();
        self.glass.clear();
        self.hits.reset(self.stamp);
    }

    pub fn set_revision(&mut self, revision: u64) {
        self.stamp.revision = revision;
        self.hits.restamp(self.stamp);
    }

    pub fn spec(&self) -> OutputSpec {
        self.spec
    }

    pub fn width(&self) -> u32 {
        self.spec.width
    }

    pub fn height(&self) -> u32 {
        self.spec.height
    }

    pub fn stamp(&self) -> Stamp {
        self.stamp
    }

    pub fn slot_mask(&self) -> u32 {
        self.slot_mask
    }

    pub fn ranges(&self) -> &[SlotRange; 3] {
        &self.ranges
    }

    pub fn atlas_revision(&self) -> u64 {
        self.atlas_revision
    }
    pub fn require_atlas(&mut self, atlas: &crate::text::GlyphAtlas) {
        self.atlas_generation = atlas.generation();
        self.atlas_revision = atlas.revision();
    }
    pub fn atlas_generation(&self) -> u64 {
        self.atlas_generation
    }

    pub fn set_atlas_generation(&mut self, generation: u64) {
        self.atlas_generation = generation;
    }

    pub fn clips(&self) -> &[[f32; 4]] {
        &self.clips
    }

    pub fn quads(&self) -> &[QuadInstance] {
        &self.quads
    }

    pub fn glass(&self) -> &[GlassRegion] {
        &self.glass
    }

    pub fn hits(&self) -> &HitMap {
        &self.hits
    }

    pub fn hits_mut(&mut self) -> &mut HitMap {
        &mut self.hits
    }

    pub fn current_slot(&self) -> Option<u32> {
        self.open_slot.map(|i| SLOT_BITS[i])
    }

    pub fn begin_slot(&mut self, bit: u32) -> Result<(), PacketError> {
        let index = slot_index(bit)?;
        if self.slot_mask & bit != 0 {
            return Err(PacketError::SlotReopened(bit));
        }
        self.close_slot();
        self.slot_mask |= bit;
        self.open_slot = Some(index);
        self.hits.set_slot(bit);
        self.ranges[index] = SlotRange {
            start: self.quads.len() as u32,
            len: 0,
        };
        Ok(())
    }

    fn close_slot(&mut self) {
        if let Some(i) = self.open_slot.take() {
            self.ranges[i].len = self.quads.len() as u32 - self.ranges[i].start;
        }
    }

    pub fn finish(&mut self) {
        self.close_slot();
    }

    pub fn push_quad(&mut self, quad: QuadInstance) -> Result<(), PacketError> {
        if self.open_slot.is_none() {
            return Err(PacketError::NoSlot);
        }
        if self.quads.len() >= MAX_QUADS {
            return Err(PacketError::QuadsFull);
        }
        if quad.clip as usize >= self.clips.len() {
            return Err(PacketError::ClipIndex {
                quad: self.quads.len() as u32,
                clip: quad.clip,
                clips: self.clips.len() as u32,
            });
        }
        self.quads.push(quad);
        Ok(())
    }

    pub fn push_clip(&mut self, rect: [f32; 4]) -> Result<u32, PacketError> {
        if self.clips.len() >= MAX_CLIPS {
            return Err(PacketError::ClipsFull);
        }
        self.clips.push(rect);
        Ok(self.clips.len() as u32 - 1)
    }

    pub fn push_glass(&mut self, rect: [i32; 4]) -> Result<(), PacketError> {
        let Some(index) = self.open_slot else {
            return Err(PacketError::NoSlot);
        };
        if self.glass.len() >= MAX_GLASS {
            return Err(PacketError::GlassFull);
        }
        let (w, h) = (self.spec.width as i32, self.spec.height as i32);
        if rect[0] < 0
            || rect[1] < 0
            || rect[2] > w
            || rect[3] > h
            || rect[2] <= rect[0]
            || rect[3] <= rect[1]
        {
            return Err(PacketError::GlassOutside {
                index: self.glass.len() as u32,
            });
        }
        self.glass.push(GlassRegion {
            rect,
            slot: SLOT_BITS[index],
        });
        Ok(())
    }

    pub fn quad_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.quads)
    }

    pub fn clip_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.clips)
    }

    pub fn without_glyphs(&self) -> FramePacket {
        let mut out = self.clone();
        out.quads.clear();
        let mut ranges = [SlotRange::default(); 3];
        for (i, r) in self.ranges.iter().enumerate() {
            let start = out.quads.len() as u32;
            out.quads.extend(
                self.quads[r.start as usize..(r.start + r.len) as usize]
                    .iter()
                    .filter(|q| q.kind() != Kind::Glyph),
            );
            ranges[i] = SlotRange {
                start,
                len: out.quads.len() as u32 - start,
            };
        }
        out.ranges = ranges;
        out
    }

    pub fn validate(&self, expected: OutputSpec) -> Result<PacketCounts, PacketError> {
        let spec = self.spec;
        if spec.width == 0 || spec.height == 0 {
            return Err(PacketError::ZeroOutput);
        }
        if spec.width > MAX_OUTPUT_DIM || spec.height > MAX_OUTPUT_DIM {
            return Err(PacketError::OutputTooLarge {
                width: spec.width,
                height: spec.height,
            });
        }
        if spec != expected || self.stamp.epoch != expected.epoch {
            return Err(PacketError::OutputMismatch {
                expected,
                got: spec,
            });
        }
        if self.quads.len() > MAX_QUADS {
            return Err(PacketError::QuadsFull);
        }
        if self.clips.is_empty() || self.clips.len() > MAX_CLIPS {
            return Err(PacketError::ClipsFull);
        }
        if self.glass.len() > MAX_GLASS {
            return Err(PacketError::GlassFull);
        }
        if self.open_slot.is_some() {
            return Err(PacketError::SlotRange);
        }
        let clips = self.clips.len() as u32;
        if let Some((i, q)) = self.quads.iter().enumerate().find(|(_, q)| q.clip >= clips) {
            return Err(PacketError::ClipIndex {
                quad: i as u32,
                clip: q.clip,
                clips,
            });
        }
        let mut covered = 0u64;
        for (i, r) in self.ranges.iter().enumerate() {
            let end = r.start as u64 + r.len as u64;
            if end > self.quads.len() as u64 || (r.len > 0 && self.slot_mask & SLOT_BITS[i] == 0) {
                return Err(PacketError::SlotRange);
            }
            covered += r.len as u64;
        }
        if covered != self.quads.len() as u64 {
            return Err(PacketError::SlotRange);
        }
        for (i, a) in self.ranges.iter().enumerate() {
            for b in &self.ranges[i + 1..] {
                let overlap = a.len > 0
                    && b.len > 0
                    && a.start < b.start + b.len
                    && b.start < a.start + a.len;
                if overlap {
                    return Err(PacketError::SlotRange);
                }
            }
        }
        let (w, h) = (spec.width as i32, spec.height as i32);
        for (i, g) in self.glass.iter().enumerate() {
            let r = g.rect;
            if r[0] < 0
                || r[1] < 0
                || r[2] > w
                || r[3] > h
                || r[2] <= r[0]
                || r[3] <= r[1]
                || self.slot_mask & g.slot == 0
            {
                return Err(PacketError::GlassOutside { index: i as u32 });
            }
        }
        for (i, range) in self.ranges.iter().enumerate() {
            for idx in range.start..range.start + range.len {
                let q = &self.quads[idx as usize];
                if q.kind() != Kind::Glass {
                    continue;
                }
                let clip = self.clips[q.clip as usize];
                let invalid = || PacketError::GlassOutside { index: idx };
                if !clip.iter().chain(&q.rect).all(|x| x.is_finite()) {
                    return Err(invalid());
                }
                let x = q.rect[0].max(clip[0]).max(0.);
                let y = q.rect[1].max(clip[1]).max(0.);
                let right = q.rect[2].min(clip[2]).min(w as f32);
                let bottom = q.rect[3].min(clip[3]).min(h as f32);
                if x < right
                    && y < bottom
                    && !self.glass.iter().any(|g| {
                        g.slot == SLOT_BITS[i]
                            && g.rect[0] <= x.floor() as i32
                            && g.rect[1] <= y.floor() as i32
                            && g.rect[2] >= right.ceil() as i32
                            && g.rect[3] >= bottom.ceil() as i32
                    })
                {
                    return Err(invalid());
                }
            }
        }
        Ok(PacketCounts {
            quads: self.quads.len(),
            clips: self.clips.len(),
            glass: self.glass.len(),
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn force_quads(&mut self, quads: &[QuadInstance]) {
        self.quads.clear();
        self.quads.extend_from_slice(quads);
        self.slot_mask |= SLOT_MIDDLE;
        self.ranges = [
            SlotRange {
                start: 0,
                len: quads.len() as u32,
            },
            SlotRange::default(),
            SlotRange::default(),
        ];
        self.open_slot = None;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn force_clips(&mut self, n: usize) {
        self.clips.resize(n, [0.0; 4]);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn force_glass(&mut self, regions: &[GlassRegion]) {
        self.glass.clear();
        self.glass.extend_from_slice(regions);
        for g in regions {
            self.slot_mask |= g.slot;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mislocated_glass_is_rejected() {
        let mut p = FramePacket::with_capacity();
        let spec = OutputSpec::new(100, 100, 1);
        p.reset(spec, 1);
        p.begin_slot(SLOT_MIDDLE).unwrap();
        let mut q = QuadInstance::zeroed();
        q.kind = Kind::Glass as u8;
        q.rect = [60., 0., 90., 30.];
        p.push_quad(q).unwrap();
        p.push_glass([0, 0, 30, 30]).unwrap();
        p.finish();
        assert!(matches!(
            p.validate(spec),
            Err(PacketError::GlassOutside { .. })
        ));
    }
    #[test]
    fn quad_instance_is_64_bytes_and_64_aligned() {
        assert_eq!(std::mem::size_of::<QuadInstance>(), QUAD_BYTES);
        assert_eq!(std::mem::align_of::<QuadInstance>(), 64);
        let mut q = QuadInstance::zeroed();
        q.kind = Kind::Glass as u8;
        q.sheen = 20;
        let bytes: &[u8] = bytemuck::bytes_of(&q);
        assert_eq!(bytes[52], Kind::Glass as u8);
        assert_eq!(bytes[54], 20);
    }

    #[test]
    fn ring_slot_holds_sixteen_thousand_quads_in_one_mib() {
        assert_eq!(MAX_QUADS * QUAD_BYTES, 1 << 20);
    }

    #[test]
    fn raster_bounds_are_whole_pixels_around_the_shape() {
        let mut q = QuadInstance::zeroed();
        q.rect = [10.2, 20.7, 30.5, 40.1];
        assert_eq!(q.raster_bounds(), [9, 19, 32, 42]);
        q.kind = Kind::SparklineSeg as u8;
        q.rect = [0.0, 10.0, 8.0, 4.0];
        q.stroke = 2.0;
        assert_eq!(q.raster_bounds(), [-3, 1, 11, 13]);
    }

    fn fresh(w: u32, h: u32) -> FramePacket {
        let mut p = FramePacket::with_capacity();
        p.reset(OutputSpec::new(w, h, 1), 1);
        p.begin_slot(SLOT_MIDDLE).unwrap();
        p
    }

    #[test]
    fn builder_caps_quads_at_sixteen_thousand_three_hundred_eighty_four() {
        let mut p = fresh(64, 64);
        let q = QuadInstance::zeroed();
        for _ in 0..MAX_QUADS {
            p.push_quad(q).unwrap();
        }
        assert_eq!(p.push_quad(q), Err(PacketError::QuadsFull));
        assert_eq!(p.quads().len(), MAX_QUADS);
        p.finish();
        assert!(p.validate(p.spec()).is_ok());
    }

    #[test]
    fn builder_caps_clips_and_glass() {
        let mut p = fresh(64, 64);
        for _ in 1..MAX_CLIPS {
            p.push_clip([0.0; 4]).unwrap();
        }
        assert_eq!(p.push_clip([0.0; 4]), Err(PacketError::ClipsFull));
        for _ in 0..MAX_GLASS {
            p.push_glass([0, 0, 8, 8]).unwrap();
        }
        assert_eq!(p.push_glass([0, 0, 8, 8]), Err(PacketError::GlassFull));
    }

    #[test]
    fn builder_rejects_bad_clip_index_glass_outside_and_unslotted_quads() {
        let mut p = FramePacket::with_capacity();
        p.reset(OutputSpec::new(64, 64, 1), 1);
        assert_eq!(
            p.push_quad(QuadInstance::zeroed()),
            Err(PacketError::NoSlot)
        );
        p.begin_slot(SLOT_CORNER).unwrap();
        let mut q = QuadInstance::zeroed();
        q.clip = 1;
        assert_eq!(
            p.push_quad(q),
            Err(PacketError::ClipIndex {
                quad: 0,
                clip: 1,
                clips: 1
            })
        );
        assert_eq!(
            p.push_glass([0, 0, 65, 8]),
            Err(PacketError::GlassOutside { index: 0 })
        );
        assert_eq!(
            p.push_glass([4, 4, 4, 8]),
            Err(PacketError::GlassOutside { index: 0 })
        );
        assert_eq!(
            p.begin_slot(SLOT_CORNER),
            Err(PacketError::SlotReopened(SLOT_CORNER))
        );
        assert_eq!(p.begin_slot(3), Err(PacketError::BadSlot(3)));
    }

    #[test]
    fn validate_catches_forced_overflows_with_adjacent_guards() {
        let spec = OutputSpec::new(64, 64, 1);
        for (n, ok) in [
            (MAX_QUADS - 1, true),
            (MAX_QUADS, true),
            (MAX_QUADS + 1, false),
            (16_457, false),
        ] {
            let mut p = fresh(64, 64);
            p.force_quads(&vec![QuadInstance::zeroed(); n]);
            assert_eq!(p.validate(spec).is_ok(), ok, "{n} quads");
        }
        for (n, ok) in [
            (MAX_CLIPS - 1, true),
            (MAX_CLIPS, true),
            (MAX_CLIPS + 1, false),
        ] {
            let mut p = fresh(64, 64);
            p.finish();
            p.force_clips(n);
            assert_eq!(p.validate(spec).is_ok(), ok, "{n} clips");
        }
        let g = GlassRegion {
            rect: [0, 0, 8, 8],
            slot: SLOT_MIDDLE,
        };
        for (n, ok) in [(7, true), (MAX_GLASS, true), (9, false), (11, false)] {
            let mut p = fresh(64, 64);
            p.finish();
            p.force_glass(&vec![g; n]);
            assert_eq!(p.validate(spec).is_ok(), ok, "{n} glass");
        }
    }

    #[test]
    fn validate_rejects_clip_reference_past_the_table_and_mismatched_output() {
        let mut p = fresh(64, 64);
        let mut q = QuadInstance::zeroed();
        q.clip = 1;
        p.force_quads(&[QuadInstance::zeroed(), q]);
        assert_eq!(
            p.validate(p.spec()),
            Err(PacketError::ClipIndex {
                quad: 1,
                clip: 1,
                clips: 1
            })
        );
        let mut p = fresh(64, 64);
        p.finish();
        let other = OutputSpec::new(64, 64, 2);
        assert!(matches!(
            p.validate(other),
            Err(PacketError::OutputMismatch { .. })
        ));
        assert!(matches!(
            p.validate(OutputSpec::new(32, 64, 1)),
            Err(PacketError::OutputMismatch { .. })
        ));
        let mut z = FramePacket::with_capacity();
        z.reset(OutputSpec::new(0, 64, 1), 1);
        assert_eq!(z.validate(z.spec()), Err(PacketError::ZeroOutput));
    }

    #[test]
    fn slot_ranges_partition_the_quads() {
        let mut p = FramePacket::with_capacity();
        p.reset(OutputSpec::new(64, 64, 1), 7);
        p.begin_slot(SLOT_TOP).unwrap();
        p.push_quad(QuadInstance::zeroed()).unwrap();
        p.begin_slot(SLOT_CORNER).unwrap();
        p.push_quad(QuadInstance::zeroed()).unwrap();
        p.push_quad(QuadInstance::zeroed()).unwrap();
        p.finish();
        assert_eq!(p.slot_mask(), SLOT_TOP | SLOT_CORNER);
        assert_eq!(
            p.ranges()[slot_index(SLOT_TOP).unwrap()],
            SlotRange { start: 0, len: 1 }
        );
        assert_eq!(
            p.ranges()[slot_index(SLOT_CORNER).unwrap()],
            SlotRange { start: 1, len: 2 }
        );
        assert_eq!(
            p.ranges()[slot_index(SLOT_MIDDLE).unwrap()],
            SlotRange::default()
        );
        assert_eq!(
            p.stamp(),
            Stamp {
                epoch: 1,
                revision: 7
            }
        );
        assert!(p.validate(p.spec()).is_ok());
    }

    #[test]
    fn sequencer_is_monotone_across_epochs() {
        let mut s = PacketSequencer::new();
        let a = s.next();
        let b = s.next();
        assert!(b > a);
        let spec = OutputSpec::new(1920, 1080, 3).resized(3840, 2160);
        assert_eq!(spec.epoch, 4);
    }
}
