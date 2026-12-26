use super::Lane;
use super::config::{Override, Params};

pub(super) const WORDS: usize = 56;
#[cfg(test)]
pub(crate) const TITLE_VIEW_BYTES: usize = 0x54;

pub(super) const DEPTH_INVERTED: u32 = 1;
pub(super) const FAR_BOUND: u32 = 2;
pub(super) const STOCK_HITS: u32 = 4;
#[allow(dead_code)]
pub(super) const IC_BOUND: u32 = 8;
#[allow(dead_code)]
pub(super) const ALBEDO_BOUND: u32 = 16;
pub(super) const NEAR_POSITIONS: u32 = 32;
pub(super) const FAR_POSITIONS: u32 = 64;
pub(super) const BOUNCE_SUN: u32 = 128;
#[allow(dead_code)]
pub(super) const SUN_LIGHT_BOUND: u32 = 256;
#[allow(dead_code)]
pub(super) const SUN_SCALE_BOUND: u32 = 512;
#[allow(dead_code)]
pub(super) const SUN_CLOUDS_BOUND: u32 = 1024;
pub(super) const AO_SR_HISTORY: u32 = 2048;
pub(super) const AO_HISTORY_SHIFT: u32 = 12;
pub(super) const BLOCK_OFFSETS: [[u32; 2]; 4] = [[0, 0], [1, 1], [1, 0], [0, 1]];

pub(super) type Matrices = [[[f32; 4]; 4]; 2];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Lens {
    pub(super) rays: [[f32; 3]; 3],
    pub(super) depth: [f32; 3],
    pub(super) inv_size: [f32; 2],
    pub(super) jitter: [f32; 2],
    pub(super) depth_inverted: bool,
}

impl Lens {
    pub(super) fn of_matrices(
        [to_view, to_clip]: &Matrices,
        render: [u32; 2],
        jitter: [f32; 2],
        depth_inverted: bool,
    ) -> Option<Self> {
        let axis = |c: usize, scale: f32| {
            [
                to_view[0][c] * scale,
                to_view[1][c] * scale,
                to_view[2][c] * scale,
            ]
        };
        let lens = Self {
            rays: [
                axis(0, to_clip[0][0].recip()),
                axis(1, to_clip[1][1].recip()),
                axis(2, 1.0),
            ],
            depth: [to_clip[3][2], 1.0, -to_clip[2][2]],
            inv_size: render.map(|n| (n as f32).recip()),
            jitter,
            depth_inverted,
        };
        lens.sane().then_some(lens)
    }

    #[cfg(test)]
    pub(super) fn of_title(constants: &[u8; TITLE_VIEW_BYTES]) -> Option<Self> {
        let f = |at: usize| {
            f32::from_le_bytes([
                constants[at],
                constants[at + 1],
                constants[at + 2],
                constants[at + 3],
            ])
        };
        let column = |at: usize| [f(at), f(at + 0x0c), f(at + 0x18)];
        let (near, far) = (f(0x34), f(0x38));
        let lens = Self {
            rays: [column(0x10), column(0x14), column(0x18)],
            depth: [near * far, far - near, near],
            inv_size: [f(0x4c), f(0x50)],
            jitter: [0.0; 2],
            depth_inverted: far > near,
        };
        lens.usable().then_some(lens)
    }

    fn sane(&self) -> bool {
        let length = |v: &[f32; 3]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let [num, mul, add] = self.depth;
        self.rays
            .iter()
            .all(|ray| (1e-3..=1e3).contains(&length(ray)))
            && num != 0.0
            && mul != 0.0
            && [num, mul, add].iter().all(|v| v.is_finite())
            && self
                .inv_size
                .iter()
                .all(|v| (1.0 / 16384.0..0.1).contains(v))
    }

    #[cfg(test)]
    fn usable(&self) -> bool {
        let [num, _, add] = self.depth;
        self.sane() && num > 0.0 && add > 0.0
    }

    pub(super) fn width(&self) -> u32 {
        self.inv_size[0].recip().round() as u32
    }
}

pub(super) struct Frame<'a> {
    pub(super) lane: Lane,
    pub(super) lens: Lens,
    pub(super) size: [u32; 2],
    pub(super) to_sun: [f32; 3],
    pub(super) sun_color: [f32; 3],
    pub(super) bound: u32,
    pub(super) index: u32,
    pub(super) seconds: f32,
    pub(super) params: &'a Params,
    pub(super) shifts: Shifts,
    pub(super) near_radius: f32,
    pub(super) eye: Option<[f32; 3]>,
    pub(super) standalone: Option<NearSphere>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Shifts {
    pub(crate) constants: u32,
    pub(crate) harmonics: u32,
    pub(crate) exposure: u32,
    pub(crate) sun_light: u32,
    pub(crate) sun_scale: u32,
    pub(crate) sun_clouds: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct NearSphere(f32);

impl NearSphere {
    const UNREADABLE: f32 = 250.0;
    const USABLE: std::ops::RangeInclusive<f32> = 32.0..=4096.0;
    const FADE_SHARE: f32 = 2.0 / 15.0;
    const BIAS_SHARE: f32 = 0.0005 + 0.0018;
    const HORIZON_WIDTH: f32 = 0.1;

    pub(super) fn of_live(radius: Option<f32>) -> Self {
        Self(radius.filter(|radius| Self::USABLE.contains(radius)).unwrap_or(Self::UNREADABLE))
    }

    pub(super) fn fade(self, reach: f32) -> [f32; 3] {
        let end = self.0 * (1.0 - Self::BIAS_SHARE) - reach;
        [end * (1.0 - Self::FADE_SHARE), end, Self::HORIZON_WIDTH]
    }

    pub(super) fn ao_receiver_fade(self, reach: f32, begin: f32, end: f32) -> [f32; 2] {
        let near_end = self.fade(reach)[1];
        let clamped_end = end.min(near_end).max(1.0);
        let clamped_begin = begin.min(clamped_end * (1.0 - Self::FADE_SHARE)).max(0.0);
        [clamped_begin, clamped_end]
    }
}

pub(super) fn block_offset(frame_index: u32) -> [u32; 2] {
    BLOCK_OFFSETS[(frame_index & 3) as usize]
}

pub(super) fn trace_size(render: [u32; 2]) -> [u32; 2] {
    [render[0].div_ceil(2), render[1].div_ceil(2)]
}

pub(super) fn near_edge(radius: f32) -> [f32; 2] {
    [radius * (1.0 - NearSphere::FADE_SHARE), radius]
}

pub(super) fn cone_height(radius_deg: f32) -> f32 {
    let half = (f64::from(radius_deg).to_radians() * 0.5).sin();
    (2.0 * half * half) as f32
}

impl Frame<'_> {
    pub(super) fn divider(&self) -> f32 {
        self.params.divider(self.seconds, self.lens.width())
    }

    pub(super) fn words(&self) -> [u32; WORDS] {
        let mut words = [0u32; WORDS];
        let mut put = |at: usize, values: &[f32]| {
            for (word, value) in words[at..].iter_mut().zip(values) {
                *word = value.to_bits();
            }
        };
        let (lens, params) = (&self.lens, self.params);
        for (i, ray) in lens.rays.iter().enumerate() {
            put(i * 4, ray);
            put(i * 4 + 3, &[lens.depth[i]]);
        }
        put(12, &lens.inv_size);
        put(14, &lens.jitter);
        put(16, &self.to_sun);
        put(19, &[cone_height(params.sun_radius_deg)]);
        put(25, &[self.divider(), params.gi_radius, params.gi_strength]);
        put(30, &[params.guide_roughness, params.gi_bounce_strength]);
        put(35, &[params.gi_bounce_albedo]);
        put(36, &self.sun_color);
        put(39, &[params.gi_bounce_radius]);
        put(44, &near_edge(self.near_radius));
        let spp = match self.lane {
            Lane::Sun => params.sun_spp,
            Lane::Indirect => params.gi_spp,
            Lane::Guide => 1,
        };
        let flag = |on: bool, bit: u32| if on { bit } else { 0 };
        let flags = flag(lens.depth_inverted, DEPTH_INVERTED) | self.bound;
        words[20..25].copy_from_slice(&[self.size[0], self.size[1], self.index, flags, spp]);
        let force = |set: Override| set as u32;
        words[28..30].copy_from_slice(&[force(params.sun_override), force(params.gi_override)]);
        words[32..35].copy_from_slice(&[
            self.shifts.constants,
            self.shifts.harmonics,
            self.shifts.exposure,
        ]);
        words[40..43].copy_from_slice(&[
            self.shifts.sun_light,
            self.shifts.sun_scale,
            self.shifts.sun_clouds,
        ]);
        if let Some(near) = self.standalone {
            words[44..47].copy_from_slice(&near.fade(params.gi_radius).map(f32::to_bits));
            words[47] = params.contact_mask;
            let [ao_begin, ao_end] = near.ao_receiver_fade(
                params.gi_radius,
                params.ao_receiver_begin,
                params.ao_receiver_end,
            );
            words[48..50].copy_from_slice(&[ao_begin.to_bits(), ao_end.to_bits()]);
            words[50..52].copy_from_slice(&trace_size(self.size));
            words[52..54].copy_from_slice(&block_offset(self.index));
            words[54..56].copy_from_slice(&[0, 0]);
        }
        words
    }
}
