//! Night lighting for the globe lamp family in the 1.0.2.1 distant-light atlas.
//! Limit the high-detail lamp to the near field. When streaming is busy, the detailed
//! light can alternate in and out even while the camera is stationary.
//! Only use the static records for the distance-based replacement.
use super::{At, get};
use std::sync::Mutex;

const POOL_END_M: f32 = 850.0;
const POOL_FADE_M: f32 = POOL_END_M - 200.0;

#[inline]
fn pool_fade(distance_sq: f32) -> f32 {
    if distance_sq >= POOL_END_M * POOL_END_M {
        return 0.0;
    }
    if distance_sq <= POOL_FADE_M * POOL_FADE_M {
        return 1.0;
    }
    let v = (POOL_END_M - distance_sq.sqrt()) / (POOL_END_M - POOL_FADE_M);
    v * v * (3.0 - 2.0 * v)
}

#[repr(C, align(16))]
#[derive(Default)]
struct Vector([f32; 4]);

// The far atlas does not contain prop model IDs. Match point-light profiles
// observed on globe children (RGB, light power, preset). Exclude unpowered
// variants, spots, traffic signals and non-static lights.
fn profile(rgb: u32, power: f32, preset: u16) -> bool {
    match (rgb, preset) {
        (0xffe5f2ff, 0) => matches!(power, 64.0 | 120.0 | 218.0 | 250.0 | 500.0),
        (0xffffddcb, 0) => (power - 368.63).abs() < 0.01,
        // Amber globes on divided streets and lilac path lamps.
        (0xff0e89ff, 7) => power == 800.0,
        (0xfff2e1ff, 7) => power == 160.0,
        (0xff57a7ff, 7) => power == 636.0,
        (0xff005aff, 6) | (0xffd7fff9, 0) => power == 325.0,
        (0xfff2e1ff, 4) => power == 500.0,
        (0xffd0fff0, 0) => power == 320.0,
        (0xffb5f6ff, 0) => power == 40.0,
        _ => false,
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Span {
    base: usize,
    len: usize,
}

impl Span {
    unsafe fn at(data: usize, array: usize) -> Self {
        unsafe { Span { base: get(data + 16 * array), len: get::<u16>(data + 16 * array + 8) as usize } }
    }

    fn holds(self, n: usize) -> bool {
        self.base != 0 && self.len >= n
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Source {
    data: usize,
    count: usize,
    row: usize,
    positions: Span,
    rgb: Span,
    power: Span,
}

impl Source {
    unsafe fn read(data: usize, count: usize, row: usize) -> Self {
        unsafe {
            Source { data, count, row, positions: Span::at(data, 0), rgb: Span::at(data, 1), power: Span::at(data, 2) }
        }
    }

    fn arrays(&self) -> [Span; 3] {
        [self.positions, self.rgb, self.power]
    }

    fn usable(&self) -> bool {
        self.arrays().iter().all(|a| a.holds(self.count))
    }

    unsafe fn light(&self, j: usize) -> Option<([f32; 3], u32, f32)> {
        if j >= self.count || self.arrays().iter().any(|a| a.base == 0 || j >= a.len) {
            return None;
        }
        unsafe {
            Some((get(self.positions.base + 12 * j), get(self.rgb.base + 4 * j), get(self.power.base + 4 * j)))
        }
    }
}

#[derive(Default)]
struct Tile {
    source: Option<Source>,
    slots: Vec<u16>,
}

impl Tile {
    // All reads take place in the game's synchronous update. Cache indices
    // only. Revalidate each array on registry growth, compaction or reload.
    unsafe fn index(&mut self, data: usize, n: usize, id: usize) -> Option<Source> {
        unsafe {
            let source = Source::read(data, n, id);
            if !source.usable() {
                self.source = None;
                self.slots.clear();
                return None;
            }
            if self.source == Some(source) {
                return Some(source);
            }
            self.source = None;
            self.slots.clear();
            for a in [0, 1, 2, 6, 8, 9, 10] {
                if get::<u16>(data + 16 * a + 8) as usize != n || get::<usize>(data + 16 * a) == 0 {
                    return None;
                }
            }
            let flags = get::<usize>(data + 96);
            let preset = get::<usize>(data + 128);
            let kind = get::<usize>(data + 144);
            let extra = get::<usize>(data + 160);
            for j in 0..n {
                if get::<u8>(kind + j) == 1
                    && get::<u8>(extra + j) == 0
                    && get::<u16>(flags + 2 * j) == 0
                    && profile(get(source.rgb.base + 4 * j), get(source.power.base + 4 * j), get(preset + 2 * j))
                {
                    self.slots.push(j as u16);
                }
            }
            self.source = Some(source);
            Some(source)
        }
    }
}

// SAFETY: game thread only, after the build hash and game clock have been
// verified. This is the live table used by the title's LOD light renderer.
pub(super) unsafe fn draw(t: &At, night: u32) {
    if !t.globe_model || night == 0 {
        return;
    }
    static CACHE: Mutex<Vec<Tile>> = Mutex::new(Vec::new());
    unsafe {
        if get::<u8>(t.g(0x6b526ec)) != 1 {
            return;
        }
        let table = t.g(0x8982230);
        let capacity = get::<u32>(table);
        let count = get::<u32>(table + 4);
        let rows = get::<usize>(table + 8);
        if count == 0 || count > capacity || capacity > 65535 || rows == 0 {
            return;
        }
        let cam: extern "system" fn(&mut Vector) = std::mem::transmute(t.f(0x208dc20));
        let rotation: extern "system" fn(&mut Vector, i32) = std::mem::transmute(t.f(0x3ce1a50));
        let fov: extern "system" fn() -> f32 = std::mem::transmute(t.f(0x3ce1a90));
        let light: extern "system" fn(&Vector, i32, i32, i32, f32, f32) =
            std::mem::transmute(t.f(0x3c34b80));
        let mut eye = Vector::default();
        let mut angles = Vector::default();
        cam(&mut eye);
        rotation(&mut angles, 2);
        let [x, y, z, _] = eye.0;
        let (sp, cp) = angles.0[0].sin_cos();
        let (sy, cy) = angles.0[2].sin_cos();
        let half = (fov().clamp(5.0, 160.0).to_radians() * 0.5).tan();
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.resize_with(count as usize, Tile::default);
        for (i, tile) in cache.iter_mut().enumerate() {
            let row = rows + i * 64;
            let data = get::<usize>(row + 32);
            if data == 0 {
                continue;
            }
            let n = get::<u16>(data + 88) as usize;
            if n == 0 {
                continue;
            }
            let Some(source) = tile.index(data, n, get::<u32>(row + 48) as usize) else {
                continue;
            };
            for &slot in &tile.slots {
                let Some(([a, b, c], rgb, power)) = source.light(slot as usize) else {
                    continue;
                };
                let (dx, dy, dz) = (a - x, b - y, c - z);
                let ahead = dy * cy - dx * sy;
                let depth = ahead * cp + dz * sp;
                // Conservative view cone including roll, ultrawide and light radius.
                let side = dx * cy + dy * sy;
                let up = dz * cp - ahead * sp;
                if depth < -15.0
                    || side * side + up * up > ((depth + 15.0) * half * 3.0 + 15.0).powi(2)
                {
                    continue;
                }
                // Use the full 3D camera distance. Only the added pool has
                // this cap. The title still owns its distant sprite.
                let d2 = dx * dx + dy * dy + dz * dz;
                let pool = pool_fade(d2);
                if pool == 0.0 {
                    continue;
                }
                // Overlap the 32 m prop handoff. A streaming
                // flag must never switch a whole street on and off.
                let u = ((d2 - 24.0 * 24.0) / (38.0 * 38.0 - 24.0 * 24.0)).clamp(0.0, 1.0);
                let blend = u * u * (3.0 - 2.0 * u);
                if blend == 0.0 {
                    continue;
                }
                let coverage = 1.0 / (1.0 + d2 * half * half / 1300000.0);
                let gain = night as f32 * blend * pool * coverage / 255.0;
                light(
                    &Vector([a, b, c, 0.0]),
                    (rgb & 255) as i32,
                    ((rgb >> 8) & 255) as i32,
                    ((rgb >> 16) & 255) as i32,
                    12.0,
                    power * 0.65 * gain,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Tile, pool_fade, profile};

    const LAMPS: usize = 4;
    const SPARE: usize = 4;
    const SENTINEL_POWER: f32 = 9999.0;
    const SENTINEL_XYZ: [f32; 3] = [-7777.0; 3];

    struct Row {
        header: Box<[u64; 22]>,
        positions: Vec<[f32; 3]>,
        rgb: Vec<u32>,
        power: Vec<f32>,
        flags: Vec<u16>,
        preset: Vec<u16>,
        kind: Vec<u8>,
        extra: Vec<u8>,
    }

    impl Row {
        fn new() -> Self {
            let mut positions: Vec<[f32; 3]> = (0..LAMPS).map(|i| [i as f32, 10.0 + i as f32, 1.0]).collect();
            positions.extend([SENTINEL_XYZ; SPARE]);
            let mut power = vec![64.0; LAMPS];
            power.extend([SENTINEL_POWER; SPARE]);
            let mut row = Row {
                header: Box::new([0; 22]),
                positions,
                rgb: vec![0xffe5f2ff; LAMPS + SPARE],
                power,
                flags: vec![0; LAMPS + SPARE],
                preset: vec![0; LAMPS + SPARE],
                kind: vec![1; LAMPS + SPARE],
                extra: vec![0; LAMPS + SPARE],
            };
            row.header[11] = LAMPS as u64;
            row.bind();
            row
        }

        fn bind(&mut self) {
            let arrays = [
                (0, self.positions.as_ptr() as u64),
                (1, self.rgb.as_ptr() as u64),
                (2, self.power.as_ptr() as u64),
                (6, self.flags.as_ptr() as u64),
                (8, self.preset.as_ptr() as u64),
                (9, self.kind.as_ptr() as u64),
                (10, self.extra.as_ptr() as u64),
            ];
            for (a, base) in arrays {
                self.header[2 * a] = base;
                self.header[2 * a + 1] = LAMPS as u64;
            }
        }

        fn data(&self) -> usize {
            self.header.as_ptr() as usize
        }

        fn set(&mut self, array: usize, base: Option<u64>, len: Option<u64>) {
            if let Some(base) = base {
                self.header[2 * array] = base;
            }
            if let Some(len) = len {
                self.header[2 * array + 1] = len;
            }
        }

        fn lights(&self, tile: &mut Tile) -> Vec<([f32; 3], u32, f32)> {
            unsafe {
                let Some(source) = tile.index(self.data(), LAMPS, 7) else {
                    return Vec::new();
                };
                tile.slots.iter().filter_map(|&slot| source.light(slot as usize)).collect()
            }
        }
    }

    fn assert_no_sentinel(lights: &[([f32; 3], u32, f32)]) {
        for &(xyz, _, power) in lights {
            assert_ne!(xyz, SENTINEL_XYZ, "read a position past the array");
            assert_ne!(power, SENTINEL_POWER, "read a power past the array");
        }
    }

    fn primed() -> (Row, Tile) {
        let row = Row::new();
        let mut tile = Tile::default();
        let lights = row.lights(&mut tile);
        assert_eq!(lights.len(), LAMPS);
        assert_eq!(tile.slots, [0, 1, 2, 3]);
        assert_no_sentinel(&lights);
        (row, tile)
    }

    #[test]
    fn a_cached_tile_with_a_null_rgb_or_power_array_draws_nothing() {
        for array in [1, 2] {
            let (mut row, mut tile) = primed();
            row.set(array, Some(0), None);
            assert!(row.lights(&mut tile).is_empty(), "array {array}");
            assert!(tile.slots.is_empty() && tile.source.is_none(), "array {array}");
            row.bind();
            assert_eq!(row.lights(&mut tile).len(), LAMPS, "array {array} restored");
        }
    }

    #[test]
    fn a_cached_tile_never_reads_past_a_shorter_array() {
        for array in [0, 1, 2] {
            let (mut row, mut tile) = primed();
            row.set(array, None, Some(LAMPS as u64 - 2));
            let lights = row.lights(&mut tile);
            assert_no_sentinel(&lights);
            assert!(lights.is_empty(), "array {array}: {lights:?}");
            row.bind();
            assert_eq!(row.lights(&mut tile).len(), LAMPS, "array {array} restored");
        }
    }

    #[test]
    fn a_cached_slot_past_the_current_array_is_skipped() {
        let (_row, tile) = primed();
        let mut source = tile.source.expect("primed");
        source.power.len = 2;
        let lights: Vec<_> = tile.slots.iter().filter_map(|&j| unsafe { source.light(j as usize) }).collect();
        assert_eq!(lights.len(), 2);
        assert_no_sentinel(&lights);
        source.power.base = 0;
        assert!(unsafe { source.light(0) }.is_none());
    }

    #[test]
    fn a_moved_rgb_or_power_array_rebuilds_the_cached_slots() {
        let (mut row, mut tile) = primed();
        let dark = vec![0u32; LAMPS + SPARE];
        row.set(1, Some(dark.as_ptr() as u64), None);
        assert!(row.lights(&mut tile).is_empty(), "unpowered colours match no globe profile");
        assert!(tile.slots.is_empty());

        row.bind();
        assert_eq!(row.lights(&mut tile).len(), LAMPS);
        let mut moved = vec![SENTINEL_POWER; LAMPS + SPARE];
        moved[2] = 120.0;
        row.set(2, Some(moved.as_ptr() as u64), None);
        let lights = row.lights(&mut tile);
        assert_eq!(tile.slots, [2]);
        assert_eq!(lights, [([2.0, 12.0, 1.0], 0xffe5f2ff, 120.0)]);
    }

    #[test]
    fn globe_pool_uses_a_smooth_850_metre_limit() {
        assert_eq!(pool_fade(650.0 * 650.0), 1.0);
        assert_eq!(pool_fade(750.0 * 750.0), 0.5);
        assert_eq!(pool_fade(510.0 * 510.0 + 680.0 * 680.0), 0.0);
        let mut previous = 1.0;
        for i in 0..=200_000 {
            let metres = i as f32 * 0.005;
            let gain = pool_fade(metres * metres);
            assert!((0.0..=1.0).contains(&gain));
            assert!(gain <= previous + 1e-6 && previous - gain < 0.00004);
            if metres >= 850.0 {
                assert_eq!(gain, 0.0);
            }
            previous = gain;
        }
    }

    #[test]
    fn globe_profiles_require_rgb_power_and_preset() {
        for power in [64.0, 120.0, 218.0, 250.0, 500.0] {
            assert!(profile(0xffe5f2ff, power, 0));
        }
        for (rgb, power, preset) in [
            (0xffffddcb, 368.63, 0),
            (0xff0e89ff, 800.0, 7),
            (0xfff2e1ff, 160.0, 7),
            (0xff57a7ff, 636.0, 7),
            (0xff005aff, 325.0, 6),
            (0xffd7fff9, 325.0, 0),
            (0xfff2e1ff, 500.0, 4),
            (0xffd0fff0, 320.0, 0),
            (0xffb5f6ff, 40.0, 0),
        ] {
            assert!(profile(rgb, power, preset));
            assert!(!profile(rgb, 0.0, preset));
            assert!(!profile(rgb, power, 99));
            assert!(!profile(0, power, preset));
        }
    }
}
