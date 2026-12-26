mod probe_step1;
mod reuse;

use super::super::camera::{NEAR_POSITIONS, SUN_CLOUDS_BOUND, SUN_LIGHT_BOUND, SUN_SCALE_BOUND};
use super::super::gpu::{BOUNCE_VIEWS, Bounce, Counts};
use super::*;
use std::f64::consts::PI;

type Coefficients = [[f32; 3]; 9];

const GEOMETRY_DEPTH: f64 = 10.0;
const SHEET_DEPTH: f64 = 9.955;
const RECORD_BYTES: usize = 56;
const CONSTANT_BYTES: usize = 2048;
const TILE: usize = 10;
const ATLAS: [usize; 2] = [128, 2];
const VISIBLE: f32 = 60000.0;
const EXPOSURE: [f32; 4] = [1.0, 1.0, 8.0, 1.0 / 8.0];
const STOCK_FROM_CACHE: f32 = EXPOSURE[2] / EXPOSURE[0];
const ALBEDO: f32 = 1.0 / 64.0;
const STRENGTH: f32 = 1e6;
const BOUNCE_RADIUS: f32 = 64.0;
const STOCK_FROM_IRRADIANCE: f64 = ALBEDO as f64 * STOCK_FROM_CACHE as f64 / PI;
const LUMA_FLOOR: f64 = 0.68;
const AIR: [[f32; 4]; 2] = [[0.5, 0.25, 1.0, 1.0], [8.0, 16.0, 32.0, 1.0]];
const EMPTY_CELL: u32 = u32::MAX;
const VIEWS: usize = 4 + BOUNCE_VIEWS;

const HIT: usize = 0;
const EXACT_NORMAL: usize = 3;
const FALLBACK_NORMAL: usize = 4;
const LIT: usize = 5;
const OUTSIDE: usize = 6;
const UNLIT: usize = 7;
const HIDDEN: usize = 8;
const SCREEN_ALBEDO: usize = 9;
const FIREFLY: usize = 10;
const TESTED: usize = 11;
const SUN_LIT: usize = 12;
const STOCK_LUMA: usize = 13;
const FINAL_LUMA: usize = 14;

const COEFFICIENT_HALVES: [[usize; 3]; 9] = [
    [0, 1, 2],
    [3, 7, 11],
    [4, 5, 6],
    [8, 9, 10],
    [12, 13, 14],
    [16, 17, 18],
    [20, 21, 22],
    [15, 19, 23],
    [24, 25, 26],
];

fn record(coefficients: &Coefficients) -> [u8; RECORD_BYTES] {
    let mut bytes = [0; RECORD_BYTES];
    for (values, places) in coefficients.iter().zip(COEFFICIENT_HALVES) {
        for (&value, place) in values.iter().zip(places) {
            bytes[2 * place..][..2].copy_from_slice(&half(value).to_le_bytes());
        }
    }
    bytes
}

fn constant_light(irradiance: [f32; 3]) -> Coefficients {
    let mut coefficients = Coefficients::default();
    coefficients[0] = irradiance.map(|e| e / 0.886_227_5);
    coefficients
}

fn irradiance(coefficients: &Coefficients, [x, y, z]: [f64; 3]) -> [f64; 3] {
    let (flat, linear) = (
        PI * (1.0 / (4.0 * PI)).sqrt(),
        2.0 * PI / 3.0 * (3.0 / (4.0 * PI)).sqrt(),
    );
    let (mixed, squares, up) = (
        PI / 4.0 * (15.0 / (4.0 * PI)).sqrt(),
        PI / 4.0 * (15.0 / (16.0 * PI)).sqrt(),
        PI / 4.0 * (5.0 / (16.0 * PI)).sqrt(),
    );
    let basis = [
        flat,
        linear * x,
        linear * y,
        linear * z,
        mixed * x * z,
        mixed * y * z,
        mixed * x * y,
        squares * (x * x - y * y),
        up * (3.0 * z * z - 1.0),
    ];
    std::array::from_fn(|c| {
        coefficients
            .iter()
            .zip(basis)
            .map(|(values, basis)| f64::from(unhalf(half(values[c]))) * basis)
            .sum()
    })
}

#[derive(Clone, Copy)]
struct Cascade {
    centre: [f64; 3],
    half: [f64; 2],
}

fn cache_constants(resolution: [u32; 2], cascades: &[Cascade]) -> Vec<u8> {
    let mut bytes = vec![0u8; CONSTANT_BYTES];
    let mut put = |at: usize, word: u32| bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    put(1420, resolution[0]);
    put(1424, resolution[1]);
    put(1748, (1.0 / (ATLAS[0] * TILE) as f32).to_bits());
    put(1752, (1.0 / (ATLAS[1] * TILE) as f32).to_bits());
    put(1840, cascades.len() as u32);
    for (
        c,
        Cascade {
            centre,
            half: [across, up],
        },
    ) in cascades.iter().enumerate()
    {
        let mut float = |at: usize, value: f64| put(at + 16 * c, (value as f32).to_bits());
        for (axis, half) in [across, across, up].into_iter().enumerate() {
            float(1428 + 4 * axis, centre[axis]);
            float(1588 + 4 * axis, -centre[axis] / half);
        }
        float(1440, *across);
        float(1520, *up);
        float(1600, across.recip());
        float(1680, up.recip());
    }
    bytes
}

fn along(from: [f64; 3], by: f64, axis: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| from[i] + by * axis[i])
}

struct World {
    near: u64,
    pool: u64,
    instances: u64,
}

struct Cache {
    constants: Vec<u8>,
    table: Vec<u32>,
    records: Vec<u8>,
    seen: Box<dyn Fn(usize, [usize; 2]) -> f32>,
    exposure: Vec<f32>,
    albedo: Box<dyn Fn(usize, usize) -> [u8; 4]>,
}

impl Cache {
    fn one_probe(coefficients: &[Coefficients]) -> Self {
        let cascade = Cascade {
            centre: [0.0; 3],
            half: [1e6; 2],
        };
        Self {
            constants: cache_constants([1, 1], &[cascade]),
            table: vec![0],
            records: coefficients.iter().flat_map(record).collect(),
            seen: Box::new(|_, _| VISIBLE),
            exposure: EXPOSURE.to_vec(),
            albedo: Box::new(|_, _| [255; 4]),
        }
    }

    fn around(mut self, camera: &TestCamera) -> Self {
        let centre = along([0.0; 3], 60.0, camera.axes[2]);
        self.constants = cache_constants(
            [1, 1],
            &[Cascade {
                centre,
                half: [1e6; 2],
            }],
        );
        self
    }
}

struct Bound {
    constants: ID3D12Resource,
    table: ID3D12Resource,
    table_cells: u32,
    records: ID3D12Resource,
    seen: ID3D12Resource,
    albedo: ID3D12Resource,
    exposure: ID3D12Resource,
    air: ID3D12Resource,
}

struct Rig {
    bench: Bench,
    passes: Passes,
    ring: Ring,
    params: Params,
    to_sun: [f32; 3],
    sun_color: [f32; 3],
    sun_buffers: [Option<ID3D12Resource>; 3],
}

struct Look<'a> {
    camera: TestCamera,
    pictures: &'a [ID3D12Resource; 3],
    world: &'a World,
    cache: &'a Bound,
    bound: u32,
    shifts: Shifts,
}

pub(super) fn buffer_view(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    table: Option<u32>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let bytes = unsafe { buffer.GetDesc() }.Width;
    let (format, elements, flags) = match table {
        Some(cells) => (DXGI_FORMAT_R32_UINT, cells, D3D12_BUFFER_SRV_FLAG_NONE),
        None => (
            DXGI_FORMAT_R32_TYPELESS,
            (bytes / 4) as u32,
            D3D12_BUFFER_SRV_FLAG_RAW,
        ),
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: elements,
                Flags: flags,
                ..Default::default()
            },
        },
    };
    unsafe { device.CreateShaderResourceView(buffer, Some(&desc), at) };
}

fn typed_view(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    format: DXGI_FORMAT,
    elements: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { NumElements: elements, ..Default::default() },
        },
    };
    unsafe { device.CreateShaderResourceView(buffer, Some(&desc), at) };
}

fn line_view(device: &ID3D12Device, line: &ID3D12Resource, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture1D: D3D12_TEX1D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    unsafe { device.CreateShaderResourceView(line, Some(&desc), at) };
}

impl Rig {
    fn new(shots: usize) -> Self {
        let bench = bench();
        Self {
            passes: test_passes(&bench.host.device),
            ring: Ring::new(Lane::Indirect, [SIDE; 2], shots),
            params: Params {
                gi_spp: 1,
                gi_radius: 12.0,
                gi_strength: 0.0,
                gi_bounce_strength: STRENGTH,
                gi_bounce_albedo: ALBEDO,
                gi_bounce_radius: BOUNCE_RADIUS,
                ..Params::default()
            },
            to_sun: [0.0; 3],
            sun_color: [0.0; 3],
            sun_buffers: [const { None }; 3],
            bench,
        }
    }

    fn upload(&mut self, bytes: &[u8]) -> ID3D12Resource {
        let (buffer, data) = self
            .bench
            .host
            .upload_buffer(crate::hostmem::Pool::Bind, bytes.len() as u64)
            .unwrap();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
        self.bench.alive.push(buffer.clone());
        buffer
    }

    fn shader_writable(&mut self, words: &[u32]) -> u64 {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let from = self.upload(&bytes);
        let made = self
            .bench
            .host
            .uav_buffer(crate::hostmem::Pool::Bind, bytes.len() as u64)
            .unwrap();
        let (common, copied) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        let list = self.bench.list.list();
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&made, common, copied)]);
            list.CopyBufferRegion(&made, 0, &from, 0, bytes.len() as u64);
            list.ResourceBarrier(&[crate::host::transition(
                &made,
                copied,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        let at = unsafe { made.GetGPUVirtualAddress() };
        self.bench.alive.push(made);
        at
    }

    fn pictures(
        &mut self,
        camera: &TestCamera,
        stock: impl Fn(usize, usize) -> [f32; 4],
    ) -> [ID3D12Resource; 3] {
        let depth = (camera.depth_of(GEOMETRY_DEPTH) as f32).to_le_bytes();
        let normal = title_normal(camera.axes[2].map(|v| -v));
        [
            self.bench
                .picture(DXGI_FORMAT_R32_FLOAT, |_, _| depth.to_vec()),
            self.bench
                .picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| normal.to_vec()),
            self.bench
                .picture(DXGI_FORMAT_R16G16B16A16_FLOAT, |x, y| halves(stock(x, y))),
        ]
    }

    fn world(&mut self, sheets: &[Sheet], entries: &[(usize, u32)]) -> World {
        let mut pool = vec![0xDEAD_BEEFu32; 5];
        let mut instances = Vec::new();
        for sheet in sheets {
            instances.push(4 * pool.len() as u32);
            pool.push(sheet.geometries.len() as u32);
            let mut triangles = 0;
            pool.push(triangles);
            for geometry in &sheet.geometries {
                triangles += geometry.len() as u32;
                pool.push(triangles);
            }
            let corners = sheet.geometries.iter().flatten().flatten().flatten();
            pool.extend(corners.map(|v| v.to_bits()));
        }
        for &(instance, entry) in entries {
            instances[instance] = entry;
        }
        World {
            near: self.bench.scene(sheets),
            pool: self.shader_writable(&pool),
            instances: self.shader_writable(&instances),
        }
    }

    fn cache(&mut self, cache: &Cache) -> Bound {
        let table: Vec<u8> = cache
            .table
            .iter()
            .flat_map(|cell| cell.to_le_bytes())
            .collect();
        let exposure: Vec<u8> = cache
            .exposure
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let atlas = ATLAS.map(|tiles| (tiles * TILE) as u32);
        Bound {
            constants: self.upload(&cache.constants),
            table: self.upload(&table),
            table_cells: cache.table.len() as u32,
            records: self.upload(&cache.records),
            seen: self
                .bench
                .sized_picture(atlas, DXGI_FORMAT_R16_FLOAT, |x, y| {
                    half((cache.seen)(
                        x / TILE + ATLAS[0] * (y / TILE),
                        [x % TILE, y % TILE],
                    ))
                    .to_le_bytes()
                    .to_vec()
                }),
            albedo: self.bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, |x, y| {
                (cache.albedo)(x, y).to_vec()
            }),
            exposure: self.upload(&exposure),
            air: self.bench.picture_of(
                D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                [AIR.len() as u32, 1],
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                |x, _| halves(AIR[x]),
            ),
        }
    }

    fn shoot(&mut self, look: &Look<'_>, params: &Params, bounces: bool) -> Shot {
        let slot = self.ring.take(self.bench.host).expect("a free slot");
        let [depth, normals, stock] = look.pictures;
        let reads = [
            Source {
                resource: depth,
                format: DXGI_FORMAT_R32_FLOAT,
            },
            Source {
                resource: normals,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
            },
            Source {
                resource: stock,
                format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            },
        ];
        let cache = look.cache;
        let sun_buffers = &self.sun_buffers;
        let fill_bounce =
            |device: &ID3D12Device, at: &dyn Fn(usize) -> D3D12_CPU_DESCRIPTOR_HANDLE| {
                let picture = |of, format, i| {
                    gpu::write_srv(
                        device,
                        of,
                        format,
                        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        at(i),
                    );
                };
                buffer_view(device, &cache.constants, None, at(0));
                buffer_view(device, &cache.table, Some(cache.table_cells), at(1));
                buffer_view(device, &cache.records, None, at(2));
                picture(&cache.seen, DXGI_FORMAT_R16_FLOAT, 3);
                picture(&cache.albedo, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 4);
                buffer_view(device, &cache.exposure, None, at(5));
                line_view(device, &cache.air, at(6));
                for (i, buffer) in sun_buffers.iter().enumerate() {
                    let shown = buffer.as_ref().unwrap_or(&cache.exposure);
                    buffer_view(device, shown, None, at(7 + i));
                }
            };
        let shown: [_; VIEWS] = self.bench.title_views_and(&slot, reads, |device, heap| {
            fill_bounce(device, &|i| gpu::handle_at(device, heap, 4 + i));
        });
        let size = [SIDE; 2];
        let bounce = Bounce {
            pool: look.world.pool,
            near_positions: Some(look.world.instances),
            far_positions: None,
            views: std::array::from_fn(|i| shown[4 + i]),
        };
        let frame = Frame {
            bound: look.bound,
            shifts: look.shifts,
            to_sun: self.to_sun,
            sun_color: self.sun_color,
            ..frame(Lane::Indirect, look.camera.title_lens(size), size, params)
        };
        Dispatch {
            pass: self.passes.of(Lane::Indirect, bounces),
            slot: &slot,
            views: std::array::from_fn(|i| shown[i]),
            scene: Scene {
                near: look.world.near,
                far: None,
            },
            sun_records: None,
            sun_stats: true,
            bounce: bounces.then_some(bounce),
            size,
            words: frame.words(),
        }
        .encode(&self.bench.list);
        slot.lend(&self.bench.list);
        let data = self
            .bench
            .read_back(slot.texture(), Lane::Indirect.format());
        Shot { slot, data }
    }

    fn develop(&self) {
        self.bench.list.close();
        self.bench.host.wait_for_t4_test(&[&self.bench.list]);
        let errors = debug_errors(&self.bench.host.device);
        assert!(errors.is_empty(), "{errors:#?}");
    }
}

fn title_normal([x, y, z]: [f64; 3]) -> [u8; 4] {
    let sum = x.abs() + y.abs() + z.abs();
    let [x, y] = [x / sum, y / sum];
    let folded = |a: f64, b: f64| {
        if z < 0.0 {
            (1.0 - b.abs()).copysign(a)
        } else {
            a
        }
    };
    let [x, y] = [folded(x, y), folded(y, x)].map(|v| ((v * 0.5 + 0.5) * 4095.0).round() as u32);
    let bits = x | y << 12;
    [0xAB, bits as u8, (bits >> 8) as u8, (bits >> 16) as u8]
}

fn facing_sheet(camera: &TestCamera, distance: f64, pose: [f64; 3]) -> Triangle {
    let [right, up, forward] = camera.axes;
    [(-500.0, -500.0), (500.0, -500.0), (0.0, 700.0)].map(|(x, y)| {
        let at = along(along(along([0.0; 3], distance, forward), x, right), y, up);
        std::array::from_fn(|i| (at[i] / pose[i]) as f32)
    })
}

fn posed(geometries: Vec<Vec<Triangle>>, scale: [f64; 3]) -> Sheet {
    let mut pose = UPRIGHT;
    for (axis, scale) in scale.into_iter().enumerate() {
        pose[axis][axis] = scale as f32;
    }
    Sheet {
        geometries,
        pose,
        opaque: true,
        mask: BOUNCE_INSTANCE,
        contribution: 0,
    }
}

fn plain_sheet(camera: &TestCamera, distance: f64) -> Sheet {
    posed(
        vec![vec![facing_sheet(camera, distance, [1.0; 3])]],
        [1.0; 3],
    )
}

fn colours(shot: &Shot) -> Vec<[f64; 3]> {
    let values = unhalf_all(&shot.texels(Lane::Indirect));
    values
        .chunks_exact(4)
        .map(|v| [0, 1, 2].map(|c| f64::from(v[c])))
        .collect()
}

fn near(found: [f64; 3], expected: [f64; 3], tolerance: f64) -> bool {
    found
        .iter()
        .zip(expected)
        .all(|(found, expected)| (found - expected).abs() <= tolerance * expected.abs())
}

fn assert_lit(shot: &Shot, expected: [f64; 3], tolerance: f64, name: &str) -> Counts {
    let expected = expected.map(|e| e * STOCK_FROM_IRRADIANCE);
    let (lit, unlit): (Vec<_>, Vec<_>) = colours(shot)
        .into_iter()
        .partition(|colour| *colour != [0.0; 3]);
    let counts = shot.slot.counts();
    assert!(
        unlit.len() <= 4,
        "{name}: {} unlit pixels, counts {counts:?}",
        unlit.len()
    );
    for colour in lit {
        assert!(
            near(colour, expected, tolerance),
            "{name}: {colour:?} is not {expected:?}, counts {counts:?}"
        );
    }
    assert!(
        counts[HIT] >= 15 && counts[LIT] == counts[HIT],
        "{name}: {counts:?}"
    );
    counts
}

fn assert_dark(shot: &Shot, name: &str) -> Counts {
    assert!(
        colours(shot).iter().all(|colour| *colour == [0.0; 3]),
        "{name}"
    );
    let counts = shot.slot.counts();
    assert!(counts[HIT] >= 15 && counts[LIT] == 0, "{name}: {counts:?}");
    counts
}

fn northward() -> TestCamera {
    TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0)
}

const CACHED: u32 = IC_BOUND | NEAR_POSITIONS;

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn every_cell_of_both_cascades_lights_a_hit_with_its_own_probe() {
    let [width, height] = [4usize, 2];
    let halves = [[2e6, 1e6], [1.6e7, 8e6]];
    let camera = TestCamera::looking([1.0, 2.0, 3.0], TITLE_PLANES, 60.0, 1.0);
    let forward = camera.axes[2];
    let hit = along([0.0; 3], SHEET_DEPTH, forward);
    let cells: Vec<[usize; 4]> = (0..2 * width * width * height)
        .map(|i| {
            [
                i / (width * width * height),
                i / (width * height) % width,
                i / height % width,
                i % height,
            ]
        })
        .collect();
    let light =
        |[c, x, y, z]: [usize; 4]| constant_light([c + 1, 1 + x + 4 * y, z + 1].map(|v| v as f32));

    let mut constants = Vec::new();
    for &[c, x, y, z] in &cells {
        let [across, up] = halves[c];
        let probe = along(hit, 6e-5 * 2.0 * across / width as f64, forward);
        let centre = [(x, width, across), (y, width, across), (z, height, up)]
            .map(|(at, cells, half)| ((at as f64 + 0.5) / cells as f64 * 2.0 - 1.0) * half);
        let centre = std::array::from_fn(|i| probe[i] - centre[i]);
        constants.extend(cache_constants(
            [width as u32, height as u32],
            &halves.map(|half| Cascade { centre, half }),
        ));
    }
    let away = along(hit, 1e8, [1.0, 0.0, 0.0]);
    let resolution = [width as u32, height as u32];
    constants.extend(cache_constants(
        resolution,
        &halves.map(|half| Cascade { centre: away, half }),
    ));

    let probe_of = |cell: usize| 3 + 3 * cell;
    let mut records = vec![0u8; 28 + RECORD_BYTES * probe_of(cells.len())];
    for (cell, &at) in cells.iter().enumerate() {
        records[28 + RECORD_BYTES * probe_of(cell)..][..RECORD_BYTES]
            .copy_from_slice(&record(&light(at)));
    }
    let probes = cells.len();
    let cache = Cache {
        constants,
        table: (0..probes).map(|cell| probe_of(cell) as u32).collect(),
        records,
        seen: Box::new(move |tile, _| {
            if (0..probes).any(|cell| probe_of(cell) == tile) {
                VISIBLE
            } else {
                0.0
            }
        }),
        ..Cache::one_probe(&[])
    };

    let mut rig = Rig::new(cells.len() + 1);
    let params = rig.params;
    let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
    let world = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let cache = rig.cache(&cache);
    let shots: Vec<Shot> = (0..=cells.len())
        .map(|shot| {
            let shifts = Shifts {
                constants: (CONSTANT_BYTES * shot) as u32,
                harmonics: 28,
                ..Shifts::default()
            };
            let look = Look {
                camera,
                pictures: &pictures,
                world: &world,
                cache: &cache,
                bound: CACHED,
                shifts,
            };
            rig.shoot(&look, &params, true)
        })
        .collect();
    rig.develop();
    for (shot, &cell) in shots.iter().zip(&cells) {
        let expected = irradiance(&light(cell), forward);
        let counts = assert_lit(shot, expected, 3e-3, &format!("cascade, x, y, z {cell:?}"));
        assert_eq!((counts[EXACT_NORMAL], counts[OUTSIDE]), (counts[HIT], 0));
    }
    let counts = assert_dark(&shots[cells.len()], "outside both cascades");
    assert_eq!(counts[OUTSIDE], counts[HIT]);
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn every_harmonic_is_read_at_the_exact_normal_of_the_hit_triangle() {
    let lights: [Coefficients; 9] = std::array::from_fn(|k| {
        let mut light = constant_light([1.0, 1.5, 2.0]);
        if k > 0 {
            light[k] = [0.25, -0.375, 0.5];
        }
        light
    });
    let straight = [1.0; 3];
    let mut rig = Rig::new(27);
    let params = rig.params;
    let elsewhere = [[-900.0, 0.0, 0.0], [-900.0, 9.0, 1.0], [-900.0, 2.0, 7.0]];
    let tilted = [[0.0, -900.0, 0.0], [9.0, -900.0, 4.0], [2.0, -905.0, 7.0]];
    let decoy = posed(vec![vec![elsewhere], vec![tilted]], straight);
    let scales = [
        ("mirrored", [-1.0, 1.0, 1.0]),
        ("stretched", [2.0, 0.5, 3.0]),
        ("decoyed", straight),
    ];
    let scenes = [[1.0, 2.0, 3.0], [-3.0, 1.0, 2.0]].map(|forward| {
        let camera = TestCamera::looking(forward, TITLE_PLANES, 60.0, 1.0);
        let posed_worlds = scales.map(|(_, scale)| {
            let sheet = facing_sheet(&camera, SHEET_DEPTH, scale);
            let hit = posed(
                vec![vec![elsewhere, tilted], vec![tilted, elsewhere, sheet]],
                scale,
            );
            rig.world(&[decoy.clone(), hit], &[])
        });
        (
            forward,
            camera,
            rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]),
            posed_worlds,
        )
    });
    let mut shots = Vec::new();
    for (forward, camera, world, posed_worlds) in &scenes {
        let camera = *camera;
        let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
        let cache = rig.cache(&Cache::one_probe(&lights).around(&camera));
        for (k, light) in lights.iter().enumerate() {
            let shifts = Shifts {
                harmonics: (RECORD_BYTES * k) as u32,
                ..Shifts::default()
            };
            let look = Look {
                camera,
                pictures: &pictures,
                world,
                cache: &cache,
                bound: CACHED,
                shifts,
            };
            shots.push((
                format!("harmonic {k} toward {forward:?}"),
                rig.shoot(&look, &params, true),
                *light,
                camera,
            ));
        }
        for ((name, _), world) in scales.iter().zip(posed_worlds) {
            let shifts = Shifts {
                harmonics: 2 * RECORD_BYTES as u32,
                ..Shifts::default()
            };
            let look = Look {
                camera,
                pictures: &pictures,
                world,
                cache: &cache,
                bound: CACHED,
                shifts,
            };
            shots.push((
                format!("{name} toward {forward:?}"),
                rig.shoot(&look, &params, true),
                lights[2],
                camera,
            ));
        }
    }
    rig.develop();
    for (name, shot, light, camera) in &shots {
        let counts = assert_lit(shot, irradiance(light, camera.axes[2]), 1.5e-3, name);
        assert_eq!(counts[EXACT_NORMAL], counts[HIT], "{name}");
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_hit_without_positions_uses_the_ray_and_is_counted() {
    let camera = northward();
    let light = constant_light([1.0, 2.0, 3.0]);
    let mut rig = Rig::new(3);
    let params = rig.params;
    let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
    let cache = rig.cache(&Cache::one_probe(&[light]).around(&camera));
    let sheets = [
        plain_sheet(&camera, -500.0),
        plain_sheet(&camera, SHEET_DEPTH),
    ];
    let entries = [None, Some(0xFFFF_FFFF), Some(0x7FFF_0000)];
    let worlds = entries.map(|entry| rig.world(&sheets, entry.map(|entry| (1, entry)).as_slice()));
    let mut shots = Vec::new();
    for (entry, world) in entries.into_iter().zip(&worlds) {
        let look = Look {
            camera,
            pictures: &pictures,
            world,
            cache: &cache,
            bound: CACHED,
            shifts: Shifts::default(),
        };
        shots.push((entry, rig.shoot(&look, &params, true)));
    }
    rig.develop();
    for (entry, shot) in &shots {
        let counts = shot.slot.counts();
        let (exact, fallback) = if entry.is_some() {
            (0, counts[HIT])
        } else {
            (counts[HIT], 0)
        };
        assert_eq!(
            (counts[EXACT_NORMAL], counts[FALLBACK_NORMAL]),
            (exact, fallback),
            "{entry:x?}"
        );
        assert!(counts[HIT] >= 15);
        let expected = irradiance(&light, camera.axes[2]).map(|e| e * STOCK_FROM_IRRADIANCE);
        for colour in colours(shot) {
            assert!(
                colour == [0.0; 3] || near(colour, expected, 3e-3),
                "{entry:x?}: {colour:?} {expected:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn no_strength_or_no_cache_leaves_the_contact_light_untouched() {
    let camera = northward();
    let mut rig = Rig::new(5);
    let contact = Params {
        gi_strength: 1.0,
        gi_spp: 4,
        gi_radius: 3.5,
        gi_bounce_albedo: 0.3,
        ..rig.params
    };
    let off = Params {
        gi_bounce_strength: 0.0,
        ..contact
    };
    let nothing = Params {
        gi_strength: 0.0,
        ..off
    };
    let stock = |x: usize, y: usize| [0.1 + x as f32 / 64.0, 0.2 + y as f32 / 64.0, 0.5, 0.25];
    let pictures = rig.pictures(&camera, stock);
    let cache = rig.cache(&Cache::one_probe(&[constant_light([1.0, 2.0, 3.0])]).around(&camera));
    let mut opening = facing_sheet(&camera, SHEET_DEPTH - 0.5, [1.0; 3]);
    opening[1][0] = 0.0;
    let world = rig.world(&[posed(vec![vec![opening]], [1.0; 3])], &[]);
    let shifts = Shifts::default();
    let cached = Look {
        camera,
        pictures: &pictures,
        world: &world,
        cache: &cache,
        bound: CACHED,
        shifts,
    };
    let alone = Look {
        bound: NEAR_POSITIONS,
        ..cached
    };
    let untouched = rig.shoot(&cached, &nothing, true);
    let no_strength = rig.shoot(&cached, &off, true);
    let no_cache = rig.shoot(&alone, &contact, true);
    let lit = rig.shoot(&cached, &contact, true);
    rig.develop();
    let stock: Vec<u8> = (0..PIXELS)
        .flat_map(|i| halves(stock(column(i), row(i))))
        .collect();
    assert!(
        untouched.texels(Lane::Indirect) == stock,
        "no strength at all changes the light"
    );
    let unlit = no_strength.texels(Lane::Indirect);
    let mut darkest = 1.0f32;
    for (found, stock) in unhalf_all(&unlit)
        .chunks_exact(4)
        .zip(unhalf_all(&stock).chunks_exact(4))
    {
        let kept = found[2] / stock[2];
        let same_hue = (0..3).all(|c| (found[c] - stock[c] * kept).abs() <= 0.003 * stock[c]);
        assert!(same_hue && found[3] == stock[3], "{found:?} {stock:?}");
        assert!((0.679..=1.0).contains(&kept), "{kept}");
        darkest = darkest.min(kept);
    }
    assert!(darkest < 0.8, "{darkest}");
    assert!(
        lit.texels(Lane::Indirect) != unlit,
        "the bounce adds nothing"
    );
    let [hits, misses, total, ..] = no_strength.slot.counts();
    assert!(hits > 0 && misses > 0 && hits + misses == total);
    assert_eq!(no_strength.slot.counts()[LIT], 0);
    let counts = no_cache.slot.counts();
    assert_eq!((counts[HIT] + counts[1], counts[LIT]), (total, 0));
    assert!(
        no_cache.texels(Lane::Indirect) == unlit,
        "a missing cache changes the light"
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_dark_bounce_takes_the_stock_light_down_to_its_floor_and_no_further() {
    const STOCK: [f32; 3] = [4.0, 2.0, 1.0];
    let camera = northward();
    let mut rig = Rig::new(1);
    let params = rig.params;
    let pictures = rig.pictures(&camera, |_, _| [STOCK[0], STOCK[1], STOCK[2], 1.0]);
    let world = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let cache = rig.cache(&Cache::one_probe(&[constant_light([0.0; 3])]).around(&camera));
    let look = Look {
        camera,
        pictures: &pictures,
        world: &world,
        cache: &cache,
        bound: CACHED,
        shifts: Shifts::default(),
    };
    let shot = rig.shoot(&look, &params, true);
    rig.develop();
    let counts = shot.slot.counts();
    assert!(
        counts[HIT] >= 15 && counts[LIT] == counts[HIT],
        "{counts:?}"
    );
    let (stock, least) = (
        STOCK.map(f64::from),
        STOCK.map(|v| f64::from(v) * LUMA_FLOOR),
    );
    let found = colours(&shot);
    let floored = found
        .iter()
        .filter(|colour| near(**colour, least, 2e-3))
        .count();
    let kept = found
        .iter()
        .filter(|colour| near(**colour, stock, 2e-3))
        .count();
    assert!(
        floored + 4 >= PIXELS && floored + kept == PIXELS,
        "{floored} {kept}"
    );
    let gain = f64::from(counts[FINAL_LUMA]) / f64::from(counts[STOCK_LUMA]);
    let missed = f64::from(counts[1]) / f64::from(counts[2]);
    let expected = LUMA_FLOOR + (1.0 - LUMA_FLOOR) * missed;
    assert!(
        (gain - expected).abs() < 5e-3,
        "{gain} {expected} {counts:?}"
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_hit_beyond_the_bounce_radius_replaces_no_light() {
    let camera = northward();
    let mut rig = Rig::new(2);
    let pictures = rig.pictures(&camera, |_, _| [0.5, 0.5, 0.5, 1.0]);
    let world = rig.world(&[plain_sheet(&camera, 5.0)], &[]);
    let cache = rig.cache(&Cache::one_probe(&[constant_light([1.0; 3])]).around(&camera));
    let look = Look {
        camera,
        pictures: &pictures,
        world: &world,
        cache: &cache,
        bound: CACHED,
        shifts: Shifts::default(),
    };
    let shots = [4.0, 8.0].map(|gi_bounce_radius| {
        let params = Params {
            gi_bounce_radius,
            ..rig.params
        };
        rig.shoot(&look, &params, true)
    });
    rig.develop();
    let [beyond, within] = &shots;
    assert!(beyond.slot.counts()[HIT] > 0 && beyond.slot.counts()[LIT] == 0);
    assert!(colours(beyond).iter().all(|colour| *colour == [0.5; 3]));
    assert!(within.slot.counts()[LIT] > 0);
    assert!(
        colours(within)
            .iter()
            .filter(|colour| **colour != [0.5; 3])
            .count()
            * 4
            > PIXELS
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn the_sun_lights_a_hit_that_faces_it_with_nothing_between() {
    const SUN: [f32; 3] = [8.0, 24.0, 4.0];
    const SLANTED: [f32; 3] = [0.6, 0.8, 0.0];
    let camera = northward();
    let light = constant_light([1.0, 2.0, 3.0]);
    let mut rig = Rig::new(5);
    let params = rig.params;
    let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
    let cache = rig.cache(&Cache::one_probe(&[light]).around(&camera));
    let struck = plain_sheet(&camera, SHEET_DEPTH);
    let blocker = Sheet {
        mask: SUN_INSTANCE,
        ..plain_sheet(&camera, 20.0)
    };
    let open = rig.world(std::slice::from_ref(&struck), &[]);
    let blocked = rig.world(&[struck, blocker], &[]);
    let sunny = CACHED | BOUNCE_SUN;
    let cases = [
        ("straight", &open, sunny, [0.0, 1.0, 0.0], SUN, 1.0),
        ("slanted", &open, sunny, SLANTED, SUN, 0.8),
        ("behind", &open, sunny, [0.0, -1.0, 0.0], SUN, 0.0),
        ("blocked", &blocked, sunny, SLANTED, SUN, 0.0),
        ("not bound", &open, CACHED, SLANTED, SUN, 0.0),
    ];
    let shots = cases.map(|(name, world, bound, to_sun, sun_color, facing)| {
        (rig.to_sun, rig.sun_color) = (to_sun, sun_color);
        let look = Look {
            camera,
            pictures: &pictures,
            world,
            cache: &cache,
            bound,
            shifts: Shifts::default(),
        };
        (name, rig.shoot(&look, &params, true), facing)
    });
    rig.develop();
    let cached = irradiance(&light, camera.axes[2]);
    for (name, shot, facing) in &shots {
        let expected = std::array::from_fn(|c| {
            cached[c] + facing * f64::from(SUN[c] * AIR[0][c]) / f64::from(EXPOSURE[2])
        });
        let counts = assert_lit(shot, expected, 3e-3, name);
        let lit = if *facing > 0.0 { counts[HIT] } else { 0 };
        assert_eq!(
            (counts[SUN_LIT], counts[FIREFLY]),
            (lit, 0),
            "{name}: {counts:?}"
        );
    }
}

const SUN_BITS: [u32; 3] = [SUN_LIGHT_BOUND, SUN_SCALE_BOUND, SUN_CLOUDS_BOUND];
const SUN_SHIFTS: [usize; 3] = [48, 80, 112];

#[derive(Clone, Copy, Debug)]
struct SunFactors {
    rgb: [f32; 3],
    scale: f32,
    share: f32,
    visibility: f32,
}

impl SunFactors {
    fn placed(&self) -> [Vec<u8>; 3] {
        let [red, green, blue] = self.rgb;
        let light = [(0x12c, red), (0x130, green), (0x134, blue)];
        let clouds = [(0x114, self.share), (0x244, self.visibility)];
        let factors: [&[(usize, f32)]; 3] = [&light, &[(0x54, self.scale)], &clouds];
        std::array::from_fn(|buffer| {
            let decoy = 1.0f32.to_le_bytes();
            let mut bytes = decoy.repeat(256);
            for (at, value) in factors[buffer] {
                bytes[SUN_SHIFTS[buffer] + at..][..4].copy_from_slice(&value.to_le_bytes());
            }
            bytes
        })
    }

    fn folded_without(&self, on_card: u32) -> [f32; 3] {
        let folded = |i: usize| on_card & SUN_BITS[i] == 0;
        let scale = if folded(1) { self.scale } else { 1.0 };
        let through = if folded(2) {
            1.0 - self.share * (1.0 - self.visibility)
        } else {
            1.0
        };
        let rgb = if folded(0) { self.rgb } else { [1.0; 3] };
        rgb.map(|value| value * scale * through)
    }
}

fn sunlit_shots(rig: &mut Rig, cases: &[(SunFactors, u32)]) -> Vec<Shot> {
    let camera = northward();
    let params = rig.params;
    let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
    let light = constant_light([1.0, 2.0, 3.0]);
    let cache = rig.cache(&Cache::one_probe(&[light]).around(&camera));
    let world = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let [sun_light, sun_scale, sun_clouds] = SUN_SHIFTS.map(|shift| shift as u32);
    let mut shots = Vec::new();
    for (factors, on_card) in cases {
        let mut buffers = factors.placed().map(|bytes| Some(rig.upload(&bytes)));
        for (buffer, bit) in buffers.iter_mut().zip(SUN_BITS) {
            buffer.take_if(|_| on_card & bit == 0);
        }
        rig.sun_buffers = buffers;
        (rig.to_sun, rig.sun_color) = ([0.0, 1.0, 0.0], factors.folded_without(*on_card));
        let look = Look {
            camera,
            pictures: &pictures,
            world: &world,
            cache: &cache,
            bound: CACHED | BOUNCE_SUN | on_card,
            shifts: Shifts {
                sun_light,
                sun_scale,
                sun_clouds,
                ..Shifts::default()
            },
        };
        shots.push(rig.shoot(&look, &params, true));
    }
    rig.develop();
    shots
}

const SUNNY: SunFactors = SunFactors {
    rgb: [2.0, 6.0, 1.0],
    scale: 8.0,
    share: 0.5,
    visibility: 0.5,
};

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_sun_read_from_the_card_is_the_sun_folded_on_the_cpu() {
    let every_split: Vec<u32> = (0..8u32)
        .map(|split| (0..3).map(|i| (split >> i & 1) * SUN_BITS[i]).sum())
        .collect();
    let cases: Vec<_> = every_split.iter().map(|&split| (SUNNY, split)).collect();
    let mut rig = Rig::new(cases.len());
    let shots = sunlit_shots(&mut rig, &cases);
    let folded = &shots[0];
    let cached = irradiance(&constant_light([1.0, 2.0, 3.0]), northward().axes[2]);
    let sun = SUNNY.folded_without(0);
    assert_eq!(sun, [12.0, 36.0, 6.0]);
    let expected =
        std::array::from_fn(|c| cached[c] + f64::from(sun[c] * AIR[0][c]) / f64::from(EXPOSURE[2]));
    for (shot, split) in shots.iter().zip(every_split) {
        let counts = assert_lit(shot, expected, 3e-3, &format!("on the card {split}"));
        assert_eq!(counts[SUN_LIT], counts[HIT], "on the card {split}");
        assert!(
            shot.texels(Lane::Indirect) == folded.texels(Lane::Indirect),
            "on the card {split}"
        );
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_dark_or_unreadable_sun_on_the_card_adds_no_light() {
    let every = SUN_BITS.iter().sum();
    let mut cases = vec![(SUNNY, every)];
    for bad in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let scale = SunFactors {
            scale: bad,
            ..SUNNY
        };
        let rgb = SunFactors {
            rgb: [bad; 3],
            ..SUNNY
        };
        cases.extend([(scale, SUN_SCALE_BOUND), (rgb, SUN_LIGHT_BOUND)]);
    }
    let one_channel = SunFactors {
        rgb: [2.0, f32::NAN, 1.0],
        ..SUNNY
    };
    let unread_clouds = SunFactors {
        visibility: f32::NAN,
        ..SUNNY
    };
    let overcast = SunFactors {
        share: 1.0,
        visibility: 0.0,
        ..SUNNY
    };
    cases.extend([
        (one_channel, SUN_LIGHT_BOUND),
        (unread_clouds, SUN_CLOUDS_BOUND),
        (overcast, SUN_CLOUDS_BOUND),
    ]);
    let mut rig = Rig::new(cases.len());
    let shots = sunlit_shots(&mut rig, &cases);
    let cached = irradiance(&constant_light([1.0, 2.0, 3.0]), northward().axes[2]);
    let counts = shots[0].slot.counts();
    assert!(
        counts[SUN_LIT] == counts[HIT] && counts[HIT] >= 15,
        "{counts:?}"
    );
    for (shot, case) in shots.iter().zip(&cases).skip(1) {
        let counts = assert_lit(shot, cached, 3e-3, &format!("{case:?}"));
        assert_eq!(counts[SUN_LIT], 0, "{case:?}");
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_probe_behind_a_wall_does_not_leak_its_light() {
    const CELL: f64 = 5e4;
    let camera = northward();
    let forward = camera.axes[2];
    let hit = along([0.0; 3], SHEET_DEPTH, forward);
    let first_row = Cascade {
        centre: along(hit, CELL / 2.0, forward),
        half: [CELL, CELL / 2.0],
    };
    let across = cache_constants([2, 1], &[first_row]);
    let upward = cache_constants(
        [1, 2],
        &[Cascade {
            centre: hit,
            half: [CELL / 2.0, CELL],
        }],
    );
    type Seen = fn(usize, [usize; 2]) -> f32;
    let open: Seen = |_, _| VISIBLE;
    let second_walled: Seen = |tile, _| if tile == 5 { 1000.0 } else { VISIBLE };
    let all_walled: Seen = |_, _| 1000.0;
    let roofed: Seen = |_, [x, y]| {
        if (3..7).contains(&x) && (3..7).contains(&y) {
            1000.0
        } else {
            VISIBLE
        }
    };
    let floored: Seen = |_, [x, y]| {
        if (3..7).contains(&x) && (3..7).contains(&y) {
            VISIBLE
        } else {
            1000.0
        }
    };
    let mixed = |first: f64, second: f64| ((first + 2.0 * second) / (first + second)).powi(2);
    let row = |first, second| vec![first, second, second, EMPTY_CELL];
    let cases: [(&str, &Vec<u8>, Vec<u32>, Seen, Option<f64>, u32); 7] = [
        (
            "both seen",
            &across,
            row(2, 5),
            open,
            Some(mixed(1.0, 1.0)),
            0,
        ),
        (
            "the second is behind a wall",
            &across,
            row(2, 5),
            second_walled,
            Some(mixed(1.0, 0.001)),
            1,
        ),
        (
            "the first is behind a wall",
            &across,
            row(5, 2),
            second_walled,
            Some(mixed(0.001, 1.0)),
            1,
        ),
        (
            "the second cell is empty",
            &across,
            row(2, EMPTY_CELL),
            open,
            Some(1.0),
            0,
        ),
        (
            "both are behind walls",
            &across,
            row(2, 5),
            all_walled,
            None,
            2,
        ),
        (
            "a roof over each probe hides the lower one",
            &upward,
            vec![2, 5],
            roofed,
            Some(mixed(0.001, 1.0)),
            1,
        ),
        (
            "a floor under each probe hides the upper one",
            &upward,
            vec![2, 5],
            floored,
            Some(mixed(1.0, 0.001)),
            1,
        ),
    ];
    let mut rig = Rig::new(cases.len());
    let params = rig.params;
    let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
    let world = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let mut shots = Vec::new();
    for (name, constants, table, seen, expected, leaks) in cases {
        let mut records = vec![0u8; 6 * RECORD_BYTES];
        let probes = table.iter().filter(|probe| **probe != EMPTY_CELL);
        for (&probe, light) in probes.zip([1.0, 4.0]) {
            let light = record(&constant_light([light; 3]));
            records[RECORD_BYTES * probe as usize..][..RECORD_BYTES].copy_from_slice(&light);
        }
        let cache = Cache {
            constants: constants.clone(),
            table,
            records,
            seen: Box::new(seen),
            ..Cache::one_probe(&[])
        };
        let cache = rig.cache(&cache);
        let look = Look {
            camera,
            pictures: &pictures,
            world: &world,
            cache: &cache,
            bound: CACHED,
            shifts: Shifts::default(),
        };
        shots.push((name, rig.shoot(&look, &params, true), expected, leaks));
    }
    rig.develop();
    for (name, shot, expected, leaks) in &shots {
        let counts = match expected {
            Some(light) => assert_lit(shot, [*light; 3], 4e-3, name),
            None => assert_dark(shot, name),
        };
        assert_eq!(
            counts[UNLIT],
            if expected.is_none() { counts[HIT] } else { 0 },
            "{name}"
        );
        assert!(
            counts[HIDDEN] >= leaks * counts[HIT] && (*leaks != 0) == (counts[HIDDEN] != 0),
            "{name}: {counts:?}"
        );
        assert!(
            counts[TESTED] >= counts[HIT] && counts[TESTED] >= counts[HIDDEN],
            "{name}: {counts:?}"
        );
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn the_bounce_takes_the_cache_scale_up_and_the_shaded_scale_back_down() {
    let camera = northward();
    let light = constant_light([1.0, 2.0, 3.0]);
    let scales = [(256.0f32, 8.0f32), (64.0, 2.0), (256.0, 64.0), (2.0, 64.0)];
    let mut exposure = vec![7.0, 9.0, 11.0, 13.0];
    for (shaded, cached) in scales {
        exposure.extend([shaded, shaded.recip(), cached, cached.recip()]);
    }
    exposure.extend([0.0; 4]);
    let mut rig = Rig::new(scales.len() + 1);
    let params = rig.params;
    let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
    let world = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let cache = rig.cache(&Cache {
        exposure,
        ..Cache::one_probe(&[light]).around(&camera)
    });
    let shots: Vec<Shot> = (0..=scales.len())
        .map(|shot| {
            let shifts = Shifts {
                exposure: 16 * (shot as u32 + 1),
                ..Shifts::default()
            };
            let look = Look {
                camera,
                pictures: &pictures,
                world: &world,
                cache: &cache,
                bound: CACHED,
                shifts,
            };
            rig.shoot(&look, &params, true)
        })
        .collect();
    rig.develop();
    for ((shaded, cached), shot) in scales.into_iter().zip(&shots) {
        let stock_light = f64::from(cached) / f64::from(shaded) / f64::from(STOCK_FROM_CACHE);
        let expected = irradiance(&light, camera.axes[2]).map(|e| e * stock_light);
        assert_lit(shot, expected, 3e-3, &format!("scales {shaded} {cached}"));
    }
    let unexposed = colours(&shots[scales.len()]);
    assert!(unexposed.iter().all(|colour| *colour == [0.0; 3]));
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_bounce_as_bright_as_the_stock_light_replaces_it_and_is_not_a_firefly() {
    let camera = northward();
    let stock = [0.02f32, 0.015, 0.01];
    let params = |rig: &Rig| Params {
        gi_bounce_strength: 1.0,
        gi_bounce_albedo: 0.25,
        ..rig.params
    };
    let cached = stock.map(|v| v / STOCK_FROM_CACHE * std::f32::consts::PI / 0.25);
    let light = constant_light(cached);
    let mut rig = Rig::new(1);
    let params = params(&rig);
    let pictures = rig.pictures(&camera, |_, _| [stock[0], stock[1], stock[2], 1.0]);
    let world = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let cache = rig.cache(&Cache::one_probe(&[light]).around(&camera));
    let look = Look {
        camera,
        pictures: &pictures,
        world: &world,
        cache: &cache,
        bound: CACHED,
        shifts: Shifts::default(),
    };
    let shot = rig.shoot(&look, &params, true);
    rig.develop();
    let counts = shot.slot.counts();
    assert!(
        counts[HIT] >= 15 && counts[LIT] == counts[HIT],
        "{counts:?}"
    );
    assert_eq!(counts[FIREFLY], 0, "{counts:?}");
    let kept = stock.map(f64::from);
    for colour in colours(&shot) {
        assert!(
            near(colour, kept, 4e-3),
            "{colour:?} is not the light it replaces {kept:?}"
        );
    }
}

fn linear(byte: u8) -> f64 {
    let value = f64::from(byte) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_hit_seen_on_screen_takes_its_own_albedo_and_a_hidden_one_the_neutral_one() {
    let quarter = |x: usize, y: usize| -> [u8; 4] {
        match (x < 32, y < 32) {
            (true, true) => [200, 60, 90, 255],
            (false, true) => [70, 180, 110, 255],
            (true, false) => [80, 100, 220, 255],
            (false, false) => [130, 140, 60, 255],
        }
    };
    let camera = northward();
    let light = constant_light([0.1, 0.2, 0.3]);
    let mut rig = Rig::new(3);
    let params = Params {
        gi_bounce_albedo: 0.25,
        ..rig.params
    };
    let pictures = rig.pictures(&camera, |_, _| [0.0; 4]);
    let cache = Cache {
        albedo: Box::new(quarter),
        ..Cache::one_probe(&[light]).around(&camera)
    };
    let cache = rig.cache(&cache);
    let shown = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let hidden = rig.world(&[plain_sheet(&camera, 5.0)], &[]);
    let mut shoot = |world, bound| {
        let look = Look {
            camera,
            pictures: &pictures,
            world,
            cache: &cache,
            bound,
            shifts: Shifts::default(),
        };
        rig.shoot(&look, &params, true)
    };
    let on_screen = shoot(&shown, CACHED | ALBEDO_BOUND);
    let unbound = shoot(&shown, CACHED);
    let behind = shoot(&hidden, CACHED | ALBEDO_BOUND);
    rig.develop();

    let sent = irradiance(&light, camera.axes[2]).map(|e| e * f64::from(STOCK_FROM_CACHE) / PI);
    let neutral = sent.map(|e| e * 0.25);
    let coloured = |x, y| {
        let albedo = quarter(x, y);
        std::array::from_fn(|c| sent[c] * linear(albedo[c]))
    };
    let palette = [(0, 0), (40, 0), (0, 40), (40, 40)].map(|(x, y)| coloured(x, y));
    let mut own = 0;
    for (i, colour) in colours(&on_screen).into_iter().enumerate() {
        own += usize::from(near(colour, coloured(column(i), row(i)), 1e-2));
        let known = colour == [0.0; 3]
            || near(colour, neutral, 5e-3)
            || palette.iter().any(|expected| near(colour, *expected, 1e-2));
        assert!(known, "{},{}: {colour:?}", column(i), row(i));
    }
    assert!(
        own * 100 > PIXELS * 90,
        "{own} of {PIXELS} pixels take the albedo beside them"
    );
    let counts = on_screen.slot.counts();
    assert!(counts[SCREEN_ALBEDO] * 10 >= counts[HIT] * 8, "{counts:?}");
    for shot in [&unbound, &behind] {
        let counts = shot.slot.counts();
        assert!(counts[HIT] > 0 && counts[SCREEN_ALBEDO] == 0, "{counts:?}");
        let lit: Vec<_> = colours(shot)
            .into_iter()
            .filter(|colour| *colour != [0.0; 3])
            .collect();
        assert!(lit.len() * 2 > PIXELS && lit.iter().all(|colour| near(*colour, neutral, 5e-3)));
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_firefly_is_dimmed_without_changing_its_hue() {
    let camera = northward();
    let mut rig = Rig::new(2);
    let params = rig.params;
    let world = rig.world(&[plain_sheet(&camera, SHEET_DEPTH)], &[]);
    let cache =
        rig.cache(&Cache::one_probe(&[constant_light([4000.0, 2000.0, 1000.0])]).around(&camera));
    let mut shots = Vec::new();
    let twice_the_least = 2.0 * STOCK_FROM_CACHE / 32.0;
    for stock in [0.0f32, twice_the_least] {
        let pictures = rig.pictures(&camera, |_, _| [stock * 0.5, stock, 0.0, 0.0]);
        let shifts = Shifts::default();
        let look = Look {
            camera,
            pictures: &pictures,
            world: &world,
            cache: &cache,
            bound: CACHED,
            shifts,
        };
        shots.push((stock, rig.shoot(&look, &params, true)));
    }
    rig.develop();
    for (stock, shot) in &shots {
        let brightest = stock.max(twice_the_least / 2.0);
        let most = 5.0 * f64::from(brightest);
        let stock = f64::from(*stock);
        let expected = [most, most * 0.5, most * 0.25];
        let counts = shot.slot.counts();
        assert_eq!(counts[FIREFLY], counts[HIT]);
        let kept = [stock * 0.5, stock, 0.0];
        for colour in colours(shot) {
            assert!(
                colour == kept || near(colour, expected, 3e-3),
                "{colour:?} is not {expected:?}"
            );
        }
        assert!(counts[HIT] >= 15);
    }
}


#[test]
fn real_bounce_bound_flags_and_key_light_radiance_pack_into_frame_words() {
    use crate::pt::camera::FAR_POSITIONS;
    let lens = Lens {
        rays: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        depth: [1.0, 1.0, 0.0],
        inv_size: [1.0 / 64.0; 2],
        jitter: [0.0; 2],
        depth_inverted: true,
    };
    let params = Params::of_profile(ProfileMode::Full);
    let f = Frame {
        lane: Lane::Indirect,
        lens,
        size: [64, 64],
        to_sun: [0.0, 0.6, 0.8],
        sun_color: [12.5, 10.25, 8.0],
        bound: FAR_BOUND | NEAR_POSITIONS | FAR_POSITIONS | BOUNCE_SUN,
        index: 5,
        seconds: 1.0,
        params: &params,
        shifts: Shifts::default(),
        near_radius: 0.0,
        eye: None,
        standalone: None,
    };
    let words = f.words();
    assert_eq!(f32::from_bits(words[36]), 12.5);
    assert_eq!(f32::from_bits(words[37]), 10.25);
    assert_eq!(f32::from_bits(words[38]), 8.0);
    assert_ne!(words[23] & NEAR_POSITIONS, 0);
    assert_ne!(words[23] & FAR_POSITIONS, 0);
    assert_ne!(words[23] & BOUNCE_SUN, 0);
}

#[test]
#[ignore = "needs a D3D12 host device"]
fn full_bindless_hit_probe_and_real_bounce_shaders_create_valid_psos() {
    let host = crate::host::host().expect("D3D12 host");
    let probe_pass = gpu::make_single_pass(&host.device, gpu::HIT_PROBE_SHADER)
        .expect("pt_hit_probe.dxil root signature and PSO must succeed");
    let bounce_pass = gpu::make_single_pass(&host.device, gpu::REAL_BOUNCE_SHADER)
        .expect("pt_gi_real_bounce.dxil root signature and PSO must succeed");
    drop((probe_pass, bounce_pass));
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn full_bindless_hit_probe_and_real_bounce_trace_real_hits_and_bounce_light() {
    use crate::pt::lights::{PC_LIGHT_TYPE_SPOT, PcLightRecord};
    use crate::pt::scene::{
        PT_DIAG_BINS, PT_DIAG_STRIDE, PT_HIT_PACKED_53_TAG, PT_HIT_RECORD_BYTES,
        PT_SCENE_FLAG_EXPOSURE_BOUND, PT_SCENE_FLAG_LIGHTS_BOUND, PT_SCENE_FLAG_POSITIONS_NEAR,
        PT_SLOT_KIND_RAW_BUFFER, PT_SLOT_KIND_TEX2D, PT_SLOT_KIND_TYPED_UINT, PtSceneMetaCbv, PtSlotMeta,
        supported_bins_all,
    };

    let mut rig = Rig::new(3);
    let camera = northward();
    // Receiver surface is at GEOMETRY_DEPTH (20 m) facing -Y (toward camera).
    // Place a giant blocker wall at GEOMETRY_DEPTH - 4.0 (16 m) directly in front of the receiver
    // (between camera at y=0 and receiver at y=20, facing +Y toward the receiver AND toward sun).
    // Wait: hit-probe primary ray shoots from origin (0,0,0) in +Y -> hits wall at 16 m!
    // Bounce ray from receiver at y=20 with Ns = (0,-1,0) shoots in -Y -> hits wall at 16 m!
    let wall = Sheet::new(
        [
            [-5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [0.0, (GEOMETRY_DEPTH - 4.0) as f32, 5000.0],
        ],
        true,
        0x58, // matches PROBE_MASK/DIFFUSE_MASK (0xDA) & SUN_MASK (0xE5)
    );
    let mut reverse = wall.clone();
    reverse.geometries[0][0].swap(1, 2);
    let world = rig.world(&[wall.clone(), reverse.clone()], &[(0, 4 * 5)]);
    let one_sided = rig.world(std::slice::from_ref(&wall), &[(0, 4 * 5)]);
    let other_side = rig.world(std::slice::from_ref(&reverse), &[(0, 4 * 5)]);
    let mut half_wall = wall.clone();
    for corner in &mut half_wall.geometries[0][0] {
        corner[0] = corner[0].max(0.0);
    }
    let mut reverse_half = half_wall.clone();
    reverse_half.geometries[0][0].swap(1, 2);
    let mixed_world = rig.world(&[half_wall, reverse_half], &[]);
    let mut overlay_a = wall;
    overlay_a.opaque = false;
    reverse.opaque = false;
    let overlay = rig.world(&[overlay_a, reverse], &[(0, 4 * 5)]);
    let pics = rig.pictures(&camera, |_, _| [2.0, 2.0, 2.0, 1.0]);

    // 1. Packed format-53 index buffer (1 block, 1 triangle -> vertices [0, 1, 2]).
    let mut ib_bytes = vec![0u8; 40];
    ib_bytes[0..4].copy_from_slice(&1u32.to_le_bytes()); // blocks = 1
    ib_bytes[4..8].copy_from_slice(&1u32.to_le_bytes()); // words = 1
    // block 0 at offset 12: d0=0, d1=0 -> base=0
    // F = 12 + 16*1 = 28; T = (0<<21)|(2<<14)|(1<<7)|0
    let t0 = (2u32 << 14) | (1u32 << 7);
    ib_bytes[28..32].copy_from_slice(&t0.to_le_bytes());
    // idx_base = 28 + 4 = 32; 3 u16 indices = [0, 1, 2]
    ib_bytes[32..34].copy_from_slice(&0u16.to_le_bytes());
    ib_bytes[34..36].copy_from_slice(&1u16.to_le_bytes());
    ib_bytes[36..38].copy_from_slice(&2u16.to_le_bytes());
    let ib_buf = rig.upload(&ib_bytes);

    // 2. Vertex buffer:
    //    - VB+12 UV0 header: float2 mode ((H&15)==2), base_off=32, stride=16 -> (32<<7)|(16<<3)|2
    //    - Normals (dw9=32+8=40, dw10=16, dw12=1): 10:10:10 encoded (0, +1, 0) -> x=512, y=1023, z=512
    let mut vb_bytes = vec![0u8; 128];
    let uv_hdr = (32u32 << 7) | (16u32 << 3) | 2u32;
    vb_bytes[12..16].copy_from_slice(&uv_hdr.to_le_bytes());
    let n_word = 512u32 | (1023u32 << 10) | (512u32 << 20);
    for v in 0..3usize {
        let base = 32 + v * 16;
        vb_bytes[base..base + 4].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 4..base + 8].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 8..base + 12].copy_from_slice(&n_word.to_le_bytes());
    }
    let vb_buf = rig.upload(&vb_bytes);

    // 3. Albedo texture (bright green: R=26/255 ~0.102, G=204/255 =0.800, B=51/255 =0.200)
    let green_tex = rig
        .bench
        .picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![26, 204, 51, 255]);

    let mut mat_bytes = vec![0u8; 96];
    mat_bytes[80..84].copy_from_slice(&7u32.to_le_bytes());
    for parameter in mat_bytes[32..72].chunks_exact_mut(4) {
        parameter.copy_from_slice(&900.0f32.to_le_bytes());
    }
    let mat_buf = rig.upload(&mat_bytes);

    // 5. 116-byte hit record (index 0): bin=0, dw3=4 (IB), dw4=5 (VB), dw6=0x80000000 (packed-53),
    let mut hit_rec = [0u32; PT_HIT_RECORD_BYTES / 4];
    hit_rec[0] = 0; // bin = 0
    hit_rec[1] = 0; // ordinary layout, no swap
    hit_rec[3] = 4; // IB slot
    hit_rec[4] = 5; // VB slot
    hit_rec[6] = PT_HIT_PACKED_53_TAG;
    hit_rec[9] = 40; // normal byte offset in VB
    hit_rec[10] = 16; // normal stride in VB
    hit_rec[12] = 1; // primary 10:10:10 normal branch
    hit_rec[16] = 80; // material texture offset
    hit_rec[24] = 32; // material param offset
    let hit_rec_bytes: Vec<u8> = hit_rec.iter().flat_map(|w| w.to_le_bytes()).collect();
    let hit_rec_buf = rig.upload(&hit_rec_bytes);
    hit_rec[13] = 7; // Opaque alpha texel with valid UVs and a 0.5 threshold.
    hit_rec[17] = 1.0f32.to_bits();
    hit_rec[18] = 1.0f32.to_bits();
    hit_rec[21] = 0.5f32.to_bits();
    let alpha_record = rig.upload(&hit_rec.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    hit_rec[0] = 0x3DA00;
    let non_occluder = rig.upload(&hit_rec.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());

    let short_indices = rig.upload(&[9u16, 9, 9, 0, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
    let long_indices = rig.upload(&[9u32, 9, 9, 0, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
    let toward_wall_front = 0x8000_0000u32 | 512 | 1023 << 10;
    let other_normals = rig.upload(&[toward_wall_front; 3].iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>());

    let slot_metas = [
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ib_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, vb_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, mat_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0),
        PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 2, 12),
        PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 4, 24),
        PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 4, 12),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, false, 1, 0, 128),
    ];
    let slot_meta_bytes: Vec<u8> = slot_metas
        .iter()
        .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slot_meta_buf = rig.upload(&slot_meta_bytes);

    // 7. Exposure buffer: word 1 (byte offset 4) = STOCK_FROM_SHADED = 1.0
    let exp_words = [1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()];
    let exp_bytes: Vec<u8> = exp_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let exp_buf = rig.upload(&exp_bytes);

    // 8. Uncapped 96-byte PC spot light placed at (0, 18, 0) shining -Y onto the green wall at y=16!
    let spot = PcLightRecord {
        pos_radius: [0.0, (GEOMETRY_DEPTH - 2.0) as f32, 0.0, 20.0],
        dir_cos_outer: [0.0, -1.0, 0.0, 0.2],
        basis_inv_width: [1.0, 0.0, 0.0, 2.0],
        rgb_intensity: [1.0, 1.0, 1.0, 16.0],
        clip_plane: [0.0; 4],
        meta: [PC_LIGHT_TYPE_SPOT, 2, 1, 255],
    };
    let light_bytes: Vec<u8> = unsafe {
        std::slice::from_raw_parts((&spot as *const PcLightRecord).cast::<u8>(), std::mem::size_of::<PcLightRecord>()).to_vec()
    };
    let light_buf = rig.upload(&light_bytes);

    let probe_pass = gpu::make_single_pass(&rig.bench.host.device, gpu::HIT_PROBE_SHADER).expect("probe pass");
    let bounce_pass = gpu::make_single_pass(&rig.bench.host.device, gpu::REAL_BOUNCE_SHADER).expect("bounce pass");

    let device = rig.bench.host.device.clone();
    let run_pass = |rig: &mut Rig,
                    pass: &gpu::Pass,
                    meta: PtSceneMetaCbv,
                    world: &World,
                    hit_rec_buf: &ID3D12Resource,
                    to_sun: [f32; 3],
                    sun_color: [f32; 3]|
     -> (Shot, std::sync::Arc<gpu::DiagBuffers>) {
        let slot = rig.ring.take(rig.bench.host).expect("slot");
        let diag = slot.diag_buffers(rig.bench.host, true).expect("diag");
        diag.write_meta(&meta);

        // Build one shader-visible descriptor heap containing both table views (0..3)
        // and bindless ResourceDescriptorHeap views (4..7).
        let heap = gpu::views(&device, 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).expect("heap");
        let reads = [
            Source { resource: &pics[0], format: DXGI_FORMAT_R32_FLOAT },
            Source { resource: &pics[1], format: DXGI_FORMAT_R8G8B8A8_UNORM },
            Source { resource: &pics[2], format: DXGI_FORMAT_R16G16B16A16_FLOAT },
        ];
        for (i, r) in reads.iter().enumerate() {
            gpu::write_srv(&device, r.resource, r.format, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, gpu::handle_at(&device, &heap, i));
        }
        gpu::write_uav(&device, slot.texture(), Lane::Indirect.format(), gpu::handle_at(&device, &heap, 3));
        buffer_view(&device, &ib_buf, None, gpu::handle_at(&device, &heap, 4));
        buffer_view(&device, &vb_buf, None, gpu::handle_at(&device, &heap, 5));
        buffer_view(&device, &mat_buf, None, gpu::handle_at(&device, &heap, 6));
        gpu::write_srv(&device, &green_tex, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, gpu::handle_at(&device, &heap, 7));
        typed_view(&device, &short_indices, DXGI_FORMAT_R16_UINT, 6, gpu::handle_at(&device, &heap, 8));
        typed_view(&device, &long_indices, DXGI_FORMAT_R32_UINT, 6, gpu::handle_at(&device, &heap, 9));
        typed_view(&device, &other_normals, DXGI_FORMAT_R32_UINT, 3, gpu::handle_at(&device, &heap, 10));

        let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as u64 };
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start + i as u64 * step });
        unsafe { rig.bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
        rig.bench.heaps.push(heap);

        let size = [SIDE; 2];
        let params = Params { gi_spp: rig.params.gi_spp, ..Params::of_profile(ProfileMode::Full) };
        let frame = Frame {
            lane: Lane::Indirect,
            lens: camera.title_lens(size),
            size,
            to_sun,
            sun_color,
            bound: NEAR_POSITIONS,
            index: 1,
            seconds: 0.0,
            params: &params,
            shifts: Shifts::default(),
            near_radius: 0.0,
            eye: None,
            standalone: None,
        };
        let bindings = gpu::BindlessSceneBindings {
            pool: world.pool,
            near_positions: Some(world.instances),
            far_positions: None,
            meta_cbv: diag.meta_gpu(),
            hit_records: unsafe { hit_rec_buf.GetGPUVirtualAddress() },
            slot_meta: unsafe { slot_meta_buf.GetGPUVirtualAddress() },
            pc_lights: unsafe { light_buf.GetGPUVirtualAddress() },
            exposure: unsafe { exp_buf.GetGPUVirtualAddress() },
            diag_uav: diag.diag_gpu(),
        };
        let bd = gpu::BindlessDispatch {
            pass,
            slot: &slot,
            views,
            scene: Scene { near: world.near, far: None },
            bindings,
            diag: Some(&diag),
            size,
            words: frame.words(),
        };
        bd.keep(&rig.bench.list);
        bd.encode(&rig.bench.list);
        slot.lend(&rig.bench.list);
        let data = rig.bench.read_back(slot.texture(), Lane::Indirect.format());
        (Shot { slot, data }, diag)
    };

    // Dispatch 1: Hit probe (albedo mode 0)
    let probe_meta = PtSceneMetaCbv {
        hit_record_count: 1,
        slot_meta_count: slot_metas.len() as u32,
        material_buf_slot: 6,
        pc_light_count: 0,
        near_radius: 150.0,
        far_overlap_scale: 0.92195445,
        probe_mode: 0,
        diag_enabled: 1,
        exposure_word_offset: 0,
        scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR,
        supported_bins: supported_bins_all(),
        ..PtSceneMetaCbv::default()
    };
    let (probe_shot, probe_diag) = run_pass(&mut rig, &probe_pass, probe_meta, &world, &hit_rec_buf, [0.0; 3], [0.0; 3]);

    // Dispatch 2: Real 1-bounce PT (lit by sun + uncapped PC spot light)
    let lit_meta = PtSceneMetaCbv {
        hit_record_count: 1,
        slot_meta_count: slot_metas.len() as u32,
        material_buf_slot: 6,
        pc_light_count: 1,
        near_radius: 150.0,
        far_overlap_scale: 0.92195445,
        probe_mode: 0,
        diag_enabled: 1,
        exposure_word_offset: 0,
        scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR | PT_SCENE_FLAG_EXPOSURE_BOUND | PT_SCENE_FLAG_LIGHTS_BOUND,
        supported_bins: supported_bins_all(),
        ..PtSceneMetaCbv::default()
    };
    let (lit_shot, _) = run_pass(&mut rig, &bounce_pass, lit_meta, &world, &hit_rec_buf, [0.0, 1.0, 0.0], [3.0, 3.0, 3.0]);

    // Dispatch 3: Real 1-bounce PT (dark wall, 0 sun, 0 lights, bright stock=(2,2,2)) -> MUST be ~0 (NO 0.68 floor!)
    let dark_meta = PtSceneMetaCbv {
        pc_light_count: 0,
        scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR | PT_SCENE_FLAG_EXPOSURE_BOUND,
        ..lit_meta
    };
    let (dark_shot, _) = run_pass(&mut rig, &bounce_pass, dark_meta, &world, &hit_rec_buf, [0.0; 3], [0.0; 3]);

    rig.develop();
    rig.bench.list = rig.bench.host.new_list().expect("second bindless fixture list");
    rig.bench.list.mark_work();
    rig.ring = Ring::new(Lane::Indirect, [SIDE; 2], 5);

    let (front_or_back_a, _) = run_pass(&mut rig, &probe_pass, probe_meta, &one_sided, &hit_rec_buf, [0.0; 3], [0.0; 3]);
    let (front_or_back_b, _) = run_pass(&mut rig, &probe_pass, probe_meta, &other_side, &hit_rec_buf, [0.0; 3], [0.0; 3]);
    let (alpha_accepted, alpha_diag) = run_pass(&mut rig, &probe_pass, probe_meta, &overlay, &alpha_record, [0.0; 3], [0.0; 3]);
    let (alpha_rejected, rejected_diag) = run_pass(&mut rig, &probe_pass, probe_meta, &overlay, &non_occluder, [0.0; 3], [0.0; 3]);
    let first_spp = std::mem::replace(&mut rig.params.gi_spp, 8);
    let (mixed, _) = run_pass(&mut rig, &bounce_pass, dark_meta, &mixed_world, &hit_rec_buf, [0.0; 3], [0.0; 3]);
    rig.develop();

    rig.params.gi_spp = first_spp;
    rig.bench.list = rig.bench.host.new_list().expect("third bindless fixture list");
    rig.bench.list.mark_work();
    rig.ring = Ring::new(Lane::Indirect, [SIDE; 2], 16);
    let mut plain = [0u32; PT_HIT_RECORD_BYTES / 4];
    plain.copy_from_slice(&hit_rec);
    plain[0] = 0;
    plain[2] = 0x00AB_CDEF;
    plain[3] = 8;
    plain[6] = 3;
    let with = |from: &[u32; PT_HIT_RECORD_BYTES / 4], changes: &[(usize, u32)]| {
        let mut record = *from;
        for &(at, value) in changes {
            record[at] = value;
        }
        record
    };
    let packed = with(&plain, &[(2, 0), (3, 4), (6, PT_HIT_PACKED_53_TAG)]);
    let bounce = |rig: &mut Rig, record: &[u32], world: &World, meta: PtSceneMetaCbv| {
        let record = rig.upload(&record.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        run_pass(rig, &bounce_pass, meta, world, &record, [0.0, 1.0, 0.0], [3.0, 3.0, 3.0]).0
    };
    let surfaces = [
        ("16-bit indices after the first index", plain),
        ("32-bit indices after the first index", with(&plain, &[(3, 9)])),
        ("tagged slots", with(&packed, &[(3, 4 | 1 << 27), (4, 5 | 1 << 27)])),
        ("skinned normals", with(&packed, &[(12, 0), (5, 10), (7, 0), (8, 1), (11, 2)])),
    ]
    .map(|(name, record)| (name, bounce(&mut rig, &record, &world, lit_meta)));
    const MISSING: Option<usize> = Some(10);
    let no_records = PtSceneMetaCbv { hit_record_count: 0, ..lit_meta };
    let refusals = [
        ("record", 0, None, packed, &world, no_records),
        ("special layout", 1, None, with(&packed, &[(1, 0x100)]), &world, lit_meta),
        ("no material", 1, None, with(&packed, &[(0, 0x3ff << 22)]), &world, lit_meta),
        ("missing slot", 2, MISSING, with(&packed, &[(4, 60)]), &world, lit_meta),
        ("stale slot", 2, Some(11), with(&packed, &[(4, 11)]), &world, lit_meta),
        ("typed slot read as raw", 2, Some(12), with(&packed, &[(3, 8)]), &world, lit_meta),
        ("index range", 3, None, with(&plain, &[(6, 100)]), &world, lit_meta),
        ("vertex range", 4, None, with(&packed, &[(9, 4000)]), &world, lit_meta),
        ("material range", 5, None, with(&packed, &[(16, 4096)]), &world, lit_meta),
        ("no textures", 6, None, with(&packed, &[(16, 0)]), &world, lit_meta),
        ("texture slot", 7, MISSING, with(&packed, &[(16, 84)]), &world, lit_meta),
        ("alpha", 8, None, with(&packed, &[(13, 60)]), &overlay, lit_meta),
    ]
    .map(|(name, reason, detail, record, world, meta)| {
        (name, reason, detail, bounce(&mut rig, &record, world, meta))
    });
    rig.develop();

    for (name, shot) in &surfaces {
        let counts = shot.slot.counts();
        assert!(counts[0] > 0 && counts[2] == 0 && counts[3] == 0, "{name}: {counts:?}");
        let [found, expected] = [shot, &lit_shot].map(|shot| {
            let light = colours(shot);
            light.iter().fold([0.0; 3], |sum, c| std::array::from_fn(|i| sum[i] + c[i] / light.len() as f64))
        });
        assert!(near(found, expected, 0.02), "{name}: {found:?} for {expected:?}");
    }
    for (name, reason, detail, shot) in &refusals {
        let counts = shot.slot.counts();
        let mut expected = [0u32; 16];
        expected[*reason] = counts[2];
        if let Some(detail) = detail {
            expected[*detail] = counts[2];
        }
        assert!(counts[2] > 0 && counts[0] == 0, "{name}: {counts:?}");
        assert_eq!(counts[16..29], expected[..13], "{name}: every unknown ray has one reason");
    }

    let mixed_counts = mixed.slot.counts();
    assert!(
        mixed_counts[0] > 0 && mixed_counts[8] > 0 && mixed_counts[1] > 8 * mixed_counts[3],
        "pixels with both misses and hits must contribute to the replacement: {mixed_counts:?}"
    );
    assert_eq!(mixed_counts[8] + mixed_counts[3], mixed_counts[7]);

    let mut opposite_faces = [front_or_back_a.slot.counts(), front_or_back_b.slot.counts()];
    opposite_faces.sort_by_key(|counts| counts[0]);
    assert!(opposite_faces[0][0] == 0 && opposite_faces[0][1] > 0 && opposite_faces[1][0] > 0, "{opposite_faces:?}");
    assert!(alpha_accepted.slot.counts()[0] > 0 && alpha_diag.read_diag().unwrap()[2] > 0);
    let rejected = alpha_rejected.slot.counts();
    assert!(rejected[0] == 0 && rejected[1] > 0 && rejected_diag.read_diag().unwrap()[3] > 0, "{rejected:?}");

    // Verify Dispatch 1 (pt_hit_probe): hits > 0, zero invalid/stale/oob, exact green albedo decoded!
    let probe_counts = probe_shot.slot.counts();
    assert!(probe_counts[0] > 0, "pt_hit_probe must record STAT_PROBE_HIT > 0: {probe_counts:?}");
    let diag_words = probe_diag.read_diag().expect("diag readback");
    assert!(diag_words[0] > 0 && diag_words[1] > 0, "pt_diag bin0 must have attempted & succeeded > 0: {:?}", &diag_words[..PT_DIAG_STRIDE]);
    for b in 0..PT_DIAG_BINS {
        let row = &diag_words[b * PT_DIAG_STRIDE..(b + 1) * PT_DIAG_STRIDE];
        assert_eq!(&row[4..10], &[0, 0, 0, 0, 0, 0], "bin {b} had invalid/unknown/stale/wrong_kind/missing/oob: {row:?}");
    }
    let probe_rgb = colours(&probe_shot);
    let expected_green = [26.0 / 255.0, 204.0 / 255.0, 51.0 / 255.0];
    assert!(
        probe_rgb.iter().all(|&c| near(c, expected_green, 0.02)),
        "hit probe decoded albedo mismatch: first={:?} expected={expected_green:?}",
        probe_rgb[0]
    );

    // Verify Dispatch 2 (pt_gi_real_bounce lit): hits > 0, sun_lit > 0, ris_lit > 0, fallback == 0, green-dominant bounce!
    let lit_counts = lit_shot.slot.counts();
    assert!(lit_counts[0] > 0, "real bounce STAT_REAL_HIT must be > 0: {lit_counts:?}");
    assert!(lit_counts[7] > 0 && lit_counts[8] > 0, "real bounce must replace pixels with valid exposure: {lit_counts:?}");
    assert_eq!(lit_counts[3], 0, "real bounce STAT_REAL_FALLBACK must be 0: {lit_counts:?}");
    assert!(lit_counts[4] > 0, "real bounce STAT_REAL_SUN_LIT must be > 0: {lit_counts:?}");
    assert!(lit_counts[5] > 0, "real bounce STAT_REAL_RIS_LIT must be > 0: {lit_counts:?}");
    let lit_rgb = colours(&lit_shot);
    let avg_lit = lit_rgb.iter().fold([0.0; 3], |acc, c| [acc[0] + c[0], acc[1] + c[1], acc[2] + c[2]]).map(|v| v / lit_rgb.len() as f64);
    assert!(
        avg_lit[1] > 0.2 && avg_lit[1] > avg_lit[0] * 3.0,
        "real 1-bounce must be nonzero & reflect true green hit albedo (not 0.3 gray): avg={avg_lit:?}"
    );

    // Verify Dispatch 3 (pt_gi_real_bounce dark): hits > 0, fallback == 0, output ~0 (ZERO 0.68 floor!)
    let dark_counts = dark_shot.slot.counts();
    assert!(dark_counts[0] > 0 && dark_counts[3] == 0, "dark bounce must hit without fallback: {dark_counts:?}");
    let dark_rgb = colours(&dark_shot);
    assert!(
        dark_rgb.iter().all(|c| c[0] < 0.01 && c[1] < 0.01 && c[2] < 0.01),
        "dark real bounce must NOT clamp to 0.68 stock floor (stock=2.0): first={:?}",
        dark_rgb[0]
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn full_bindless_w2_unk_index_oob_full_estimator_and_1024_bin_gate() {
    use crate::pt::scene::{
        PT_HIT_PACKED_53_TAG, PT_HIT_RECORD_BYTES, PT_SCENE_FLAG_EXPOSURE_BOUND,
        PT_SCENE_FLAG_FULL_ESTIMATOR, PT_SCENE_FLAG_POSITIONS_NEAR, PT_SCENE_FLAG_SKY_FALLBACK,
        PT_SLOT_KIND_RAW_BUFFER, PT_SLOT_KIND_TEX2D, PtSceneMetaCbv, PtSlotMeta,
        supported_bins_all, supported_bins_empty, supported_bins_from_slice,
    };

    let mut rig = Rig::new(12);
    let camera = northward();
    let mut wall = Sheet::new(
        [
            [-5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [0.0, (GEOMETRY_DEPTH - 4.0) as f32, 5000.0],
        ],
        true,
        0x58,
    );
    wall.contribution = 0x4000;
    let mut reverse = wall.clone();
    reverse.geometries[0][0].swap(1, 2);
    let bit14_world = rig.world(&[wall.clone(), reverse.clone()], &[(0, 4 * 5)]);

    let far_away = Sheet::new(
        [
            [50000.0, 50000.0, 50000.0],
            [50001.0, 50000.0, 50000.0],
            [50000.0, 50000.0, 50001.0],
        ],
        true,
        0x58,
    );
    let empty_world = rig.world(&[far_away], &[]);
    let pics = rig.pictures(&camera, |_, _| [2.0, 2.0, 2.0, 1.0]);

    let mut ib_bytes = vec![0u8; 40];
    ib_bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
    ib_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    let t0 = (2u32 << 14) | (1u32 << 7);
    ib_bytes[28..32].copy_from_slice(&t0.to_le_bytes());
    ib_bytes[32..34].copy_from_slice(&0u16.to_le_bytes());
    ib_bytes[34..36].copy_from_slice(&1u16.to_le_bytes());
    ib_bytes[36..38].copy_from_slice(&2u16.to_le_bytes());
    let ib_buf = rig.upload(&ib_bytes);

    let bad_ib_bytes = vec![0u8; 16];
    let bad_ib_buf = rig.upload(&bad_ib_bytes);

    let mut vb_bytes = vec![0u8; 128];
    let uv_hdr = (32u32 << 7) | (16u32 << 3) | 2u32;
    vb_bytes[12..16].copy_from_slice(&uv_hdr.to_le_bytes());
    let n_word = 512u32 | (1023u32 << 10) | (512u32 << 20);
    for v in 0..3usize {
        let base = 32 + v * 16;
        vb_bytes[base..base + 4].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 4..base + 8].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 8..base + 12].copy_from_slice(&n_word.to_le_bytes());
    }
    let vb_buf = rig.upload(&vb_bytes);

    let green_tex = rig
        .bench
        .picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![26, 204, 51, 255]);

    let mut mat_bytes = vec![0u8; 128];
    mat_bytes[64..68].copy_from_slice(&7u32.to_le_bytes());
    let mat_buf = rig.upload(&mat_bytes);

    let mut rec0 = [0u32; PT_HIT_RECORD_BYTES / 4];
    rec0[0] = 300u32 << 22;
    rec0[3] = 4;
    rec0[4] = 5;
    rec0[6] = PT_HIT_PACKED_53_TAG;
    rec0[9] = 40;
    rec0[10] = 16;
    rec0[12] = 1;
    rec0[16] = 64;

    let mut rec_bad = rec0;
    rec_bad[3] = 8;

    let total_recs = 16_385usize;
    let mut recs_bytes = vec![0u8; total_recs * PT_HIT_RECORD_BYTES];
    for (i, w) in rec0.iter().enumerate() {
        recs_bytes[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    let off_16384 = 16_384 * PT_HIT_RECORD_BYTES;
    for (i, w) in rec_bad.iter().enumerate() {
        recs_bytes[off_16384 + 4 * i..off_16384 + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    let recs_buf = rig.upload(&recs_bytes);

    let mut non_indexed_rec = rec0;
    non_indexed_rec[3] = 0;
    non_indexed_rec[6] = 0;
    let non_indexed_buf = rig.upload(
        &non_indexed_rec
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    );

    let exp_bytes: Vec<u8> = [1.0f32, 1.0f32, 1.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let exp_buf = rig.upload(&exp_bytes);
    let zeros_buf = rig.upload(&[0u8; 256]);

    let slot_metas = [
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ib_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, vb_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, mat_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, bad_ib_bytes.len() as u32),
    ];
    let slot_meta_bytes: Vec<u8> = slot_metas
        .iter()
        .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slot_meta_buf = rig.upload(&slot_meta_bytes);

    let bounce_pass = gpu::make_single_pass(&rig.bench.host.device, gpu::REAL_BOUNCE_SHADER)
        .expect("pt_gi_real_bounce.dxil");
    let device = rig.bench.host.device.clone();

    let run_one = |rig: &mut Rig,
                   meta: PtSceneMetaCbv,
                   world: &World,
                   records: &ID3D12Resource,
                   spp: u32,
                   extra_bound: u32,
                   to_sun: [f32; 3],
                   sun_color: [f32; 3]| {
        let slot = rig.ring.take(rig.bench.host).expect("slot");
        let diag = slot.diag_buffers(rig.bench.host, true).expect("diag");
        diag.write_meta(&meta);

        let heap = gpu::views(&device, 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).expect("heap");
        let reads = [
            Source { resource: &pics[0], format: DXGI_FORMAT_R32_FLOAT },
            Source { resource: &pics[1], format: DXGI_FORMAT_R8G8B8A8_UNORM },
            Source { resource: &pics[2], format: DXGI_FORMAT_R16G16B16A16_FLOAT },
        ];
        for (i, r) in reads.iter().enumerate() {
            gpu::write_srv(
                &device,
                r.resource,
                r.format,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                gpu::handle_at(&device, &heap, i),
            );
        }
        gpu::write_uav(&device, slot.texture(), Lane::Indirect.format(), gpu::handle_at(&device, &heap, 3));
        buffer_view(&device, &ib_buf, None, gpu::handle_at(&device, &heap, 4));
        buffer_view(&device, &vb_buf, None, gpu::handle_at(&device, &heap, 5));
        buffer_view(&device, &mat_buf, None, gpu::handle_at(&device, &heap, 6));
        gpu::write_srv(
            &device,
            &green_tex,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            gpu::handle_at(&device, &heap, 7),
        );
        buffer_view(&device, &bad_ib_buf, None, gpu::handle_at(&device, &heap, 8));

        let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as u64 };
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start + i as u64 * step });
        unsafe { rig.bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
        rig.bench.heaps.push(heap);

        let size = [SIDE; 2];
        let params = Params { gi_spp: spp, ..Params::of_profile(ProfileMode::Full) };
        let frame = Frame {
            lane: Lane::Indirect,
            lens: camera.title_lens(size),
            size,
            to_sun,
            sun_color,
            bound: NEAR_POSITIONS | extra_bound,
            index: 1,
            seconds: 0.0,
            params: &params,
            shifts: Shifts::default(),
            near_radius: 0.0,
            eye: None,
            standalone: None,
        };
        let bindings = gpu::BindlessSceneBindings {
            pool: world.pool,
            near_positions: Some(world.instances),
            far_positions: None,
            meta_cbv: diag.meta_gpu(),
            hit_records: unsafe { records.GetGPUVirtualAddress() },
            slot_meta: unsafe { slot_meta_buf.GetGPUVirtualAddress() },
            pc_lights: unsafe { zeros_buf.GetGPUVirtualAddress() },
            exposure: unsafe { exp_buf.GetGPUVirtualAddress() },
            diag_uav: diag.diag_gpu(),
        };
        let bd = gpu::BindlessDispatch {
            pass: &bounce_pass,
            slot: &slot,
            views,
            scene: Scene { near: world.near, far: None },
            bindings,
            diag: Some(&diag),
            size,
            words: frame.words(),
        };
        bd.keep(&rig.bench.list);
        bd.encode(&rig.bench.list);
        slot.lend(&rig.bench.list);
        let data = rig.bench.read_back(slot.texture(), Lane::Indirect.format());
        Shot { slot, data }
    };

    let base_meta = PtSceneMetaCbv {
        hit_record_count: total_recs as u32,
        slot_meta_count: slot_metas.len() as u32,
        material_buf_slot: 6,
        pc_light_count: 0,
        near_radius: 150.0,
        far_overlap_scale: 0.92195445,
        probe_mode: 0,
        diag_enabled: 1,
        exposure_word_offset: 0,
        scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR | PT_SCENE_FLAG_EXPOSURE_BOUND | PT_SCENE_FLAG_FULL_ESTIMATOR,
        supported_bins: supported_bins_from_slice(&[300]),
        ..PtSceneMetaCbv::default()
    };

    let bit14_shot = run_one(&mut rig, base_meta, &bit14_world, &recs_buf, 2, 0, [0.0, 1.0, 0.0], [3.0, 3.0, 3.0]);

    let non_idx_meta = PtSceneMetaCbv { hit_record_count: 1, ..base_meta };
    let non_idx_shot = run_one(&mut rig, non_idx_meta, &bit14_world, &non_indexed_buf, 2, 0, [0.0, 1.0, 0.0], [3.0, 3.0, 3.0]);

    let empty_bin_meta = PtSceneMetaCbv {
        supported_bins: supported_bins_empty(),
        ..base_meta
    };
    let empty_bin_shot = run_one(&mut rig, empty_bin_meta, &bit14_world, &recs_buf, 2, 0, [0.0, 1.0, 0.0], [3.0, 3.0, 3.0]);

    let wrong_bin_meta = PtSceneMetaCbv {
        supported_bins: supported_bins_from_slice(&[15, 299, 301]),
        ..base_meta
    };
    let wrong_bin_shot = run_one(&mut rig, wrong_bin_meta, &bit14_world, &recs_buf, 2, 0, [0.0, 1.0, 0.0], [3.0, 3.0, 3.0]);

    let furnace_meta = PtSceneMetaCbv {
        scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR
            | PT_SCENE_FLAG_EXPOSURE_BOUND
            | PT_SCENE_FLAG_FULL_ESTIMATOR
            | PT_SCENE_FLAG_SKY_FALLBACK,
        sky_rgb: [1.0, 1.0, 1.0],
        supported_bins: supported_bins_all(),
        ..base_meta
    };
    let furnace_1spp = run_one(&mut rig, furnace_meta, &empty_world, &recs_buf, 1, 0, [0.0; 3], [0.0; 3]);
    let furnace_4spp = run_one(&mut rig, furnace_meta, &empty_world, &recs_buf, 4, 0, [0.0; 3], [0.0; 3]);

    let sun_refused_meta = PtSceneMetaCbv {
        sun_clouds_slot: 0,
        ..base_meta
    };
    let sun_refused_shot = run_one(
        &mut rig,
        sun_refused_meta,
        &bit14_world,
        &recs_buf,
        2,
        BOUNCE_SUN | SUN_CLOUDS_BOUND,
        [0.0, 1.0, 0.0],
        [3.0, 3.0, 3.0],
    );

    rig.develop();

    let assert_identity = |label: &str, c: &Counts| {
        let sum = c[0] + c[1] + c[2] + c[10] + c[11];
        assert_eq!(sum, c[6], "{label}: hits+misses+unknown+invalid+below_horizon != total: {c:?}");
        assert_eq!(c[3], 0, "{label}: full estimator stock_fallback must be 0: {c:?}");
    };

    let c_bit14 = bit14_shot.slot.counts();
    assert_identity("bit14_hit_record_and_raw_bin_300", &c_bit14);
    assert!(c_bit14[0] > 0, "bit14 contribution & raw bin 300 must hit: {c_bit14:?}");
    assert_eq!(c_bit14[16 + 3], 0, "unk_index_oob must be 0 when bit14 is masked: {c_bit14:?}");
    let bit14_rgb = colours(&bit14_shot);
    let bit14_avg = bit14_rgb
        .iter()
        .fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        .map(|v| v / bit14_rgb.len() as f64);
    assert!(bit14_avg[1] > 0.2, "bit14 bounce must decode green albedo: {bit14_avg:?}");

    let c_non_idx = non_idx_shot.slot.counts();
    assert_identity("non_indexed_geometry", &c_non_idx);
    assert!(c_non_idx[0] > 0 && c_non_idx[16 + 3] == 0, "non-indexed ib_slot==0 must hit: {c_non_idx:?}");

    let c_empty = empty_bin_shot.slot.counts();
    assert_identity("empty_1024_bin_set", &c_empty);
    assert_eq!(c_empty[0], 0, "empty 1024-bit bin set must admit 0 hits: {c_empty:?}");
    assert!(c_empty[2] > 0 && c_empty[16 + 1] == c_empty[2], "empty bin set must classify all hits as bin_or_flags: {c_empty:?}");

    let c_wrong = wrong_bin_shot.slot.counts();
    assert_identity("unadmitted_raw_bin_300", &c_wrong);
    assert_eq!(c_wrong[0], 0, "raw bin 300 must not be admitted when only 15/299/301 are set: {c_wrong:?}");
    assert!(c_wrong[2] > 0 && c_wrong[16 + 1] == c_wrong[2], "{c_wrong:?}");

    for (label, shot) in [("white_furnace_1spp", &furnace_1spp), ("white_furnace_4spp", &furnace_4spp)] {
        let c = shot.slot.counts();
        assert_identity(label, &c);
        assert!(c[1] > 0 && c[0] == 0 && c[2] == 0, "{label}: {c:?}");
        let px = colours(shot);
        let avg = px
            .iter()
            .fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
            .map(|v| v / px.len() as f64);
        assert!(
            near(avg, [1.0, 1.0, 1.0], 0.02),
            "{label}: uniform 1.0 sky must integrate to 1.0 within 2%: avg={avg:?}"
        );
    }

    let c_refused = sun_refused_shot.slot.counts();
    assert_identity("sun_refused_missing_clouds", &c_refused);
    assert!(c_refused[14] > 0, "missing bound sun clouds slot must increment STAT_REAL_SUN_REFUSED: {c_refused:?}");
    assert_eq!(c_refused[4], 0, "refused sun must add 0 sun_lit samples: {c_refused:?}");
}

#[test]
#[ignore = "requires offline D3D12 inline raytracing"]
fn full_bindless_w2_fix_2b3_oob_subcases_and_with_slack_typed_ib_parity() {
    packed53_oob_cases(false);
}

#[test]
#[ignore = "requires offline D3D12 inline raytracing"]
fn packed53_split_and_first_failure_preserve_exact_gpu_sample_totals() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::packed53_split_and_first_failure_preserve_exact_gpu_sample_totals"),
        None,
        &[("LARP_RT_TELEMETRY", Some("1"))],
        || packed53_oob_cases(true),
    );
}

fn packed53_oob_cases(capture: bool) {
    use crate::pt::scene::{
        PT_HIT_PACKED_53_TAG, PT_HIT_RECORD_BYTES, PT_SCENE_FLAG_EXPOSURE_BOUND,
        PT_SCENE_FLAG_FULL_ESTIMATOR, PT_SCENE_FLAG_POSITIONS_NEAR, PT_SLOT_KIND_RAW_BUFFER,
        PT_SLOT_KIND_TEX2D, PT_SLOT_KIND_TYPED_UINT, PtSceneMetaCbv, PtSlotMeta,
        supported_bins_all,
    };

    let mut rig = Rig::new(10);
    let camera = northward();
    let wall = Sheet::new(
        [
            [-5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [0.0, (GEOMETRY_DEPTH - 4.0) as f32, 5000.0],
        ],
        true,
        0x58,
    );
    let mut reverse = wall.clone();
    reverse.geometries[0][0].swap(1, 2);
    let world = rig.world(&[wall, reverse], &[(0, 4 * 5)]);
    let pics = rig.pictures(&camera, |_, _| [2.0, 2.0, 2.0, 1.0]);

    let mut typed_ib_bytes = vec![0u8; 64];
    typed_ib_bytes[0..2].copy_from_slice(&0u16.to_le_bytes());
    typed_ib_bytes[2..4].copy_from_slice(&1u16.to_le_bytes());
    typed_ib_bytes[4..6].copy_from_slice(&2u16.to_le_bytes());
    let typed_ib_buf = rig.upload(&typed_ib_bytes);

    let mut srv_words = [0u32; 10];
    srv_words[0] = 57;
    srv_words[1] = 1;
    srv_words[2] = 0x1688;
    srv_words[6] = 2;
    let host_typed_len = crate::descriptor::host::srv_host_bytes(&srv_words, 0, 64, 0);
    assert_eq!(host_typed_len, 64);

    let mut p53_tri_oob_bytes = vec![0u8; 40];
    p53_tri_oob_bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
    p53_tri_oob_bytes[4..8].copy_from_slice(&0u32.to_le_bytes());
    let p53_tri_oob_buf = rig.upload(&p53_tri_oob_bytes);

    let mut p53_blk_oob_bytes = vec![0u8; 40];
    p53_blk_oob_bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
    p53_blk_oob_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    let bad_t = (5u32 << 21) | (2u32 << 14) | (1u32 << 7);
    p53_blk_oob_bytes[28..32].copy_from_slice(&bad_t.to_le_bytes());
    let p53_blk_oob_buf = rig.upload(&p53_blk_oob_bytes);

    let p53_null_bytes = vec![0u8; 16];
    let p53_null_buf = rig.upload(&p53_null_bytes);
    let p53_short_bytes: Vec<_> = [0_u32, 1, 2, 0, 0, 0, 0, 0, (2 << 14) | (1 << 7), 0]
        .into_iter().flat_map(u32::to_le_bytes).collect();
    let p53_short_buf = rig.upload(&p53_short_bytes);

    let mut vb_bytes = vec![0u8; 128];
    let uv_hdr = (32u32 << 7) | (16u32 << 3) | 2u32;
    vb_bytes[12..16].copy_from_slice(&uv_hdr.to_le_bytes());
    let n_word = 512u32 | (1023u32 << 10) | (512u32 << 20);
    for v in 0..3usize {
        let base = 32 + v * 16;
        vb_bytes[base..base + 4].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 4..base + 8].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 8..base + 12].copy_from_slice(&n_word.to_le_bytes());
    }
    let vb_buf = rig.upload(&vb_bytes);

    let tex = rig
        .bench
        .picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![204, 204, 204, 255]);
    let mut mat_bytes = vec![0u8; 128];
    mat_bytes[64..68].copy_from_slice(&7u32.to_le_bytes());
    let mat_buf = rig.upload(&mat_bytes);
    let exp_bytes: Vec<u8> = [1.0f32, 1.0f32, 1.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let exp_buf = rig.upload(&exp_bytes);
    let zeros_buf = rig.upload(&[0u8; 256]);

    let make_rec = |ib_slot: u32, dw6: u32| -> Vec<u8> {
        let mut r = [0u32; PT_HIT_RECORD_BYTES / 4];
        r[0] = 300u32 << 22;
        r[3] = ib_slot;
        r[4] = 5;
        r[6] = dw6;
        r[9] = 40;
        r[10] = 16;
        r[12] = 1;
        r[16] = 64;
        r.iter().flat_map(|w| w.to_le_bytes()).collect()
    };

    let rec_typed_unfixed = rig.upload(&make_rec(4, 0));
    let rec_typed_fixed = rig.upload(&make_rec(8, 0));
    let rec_p53_tri = rig.upload(&make_rec(9, PT_HIT_PACKED_53_TAG));
    let rec_p53_f = rig.upload(&make_rec(12, PT_HIT_PACKED_53_TAG));
    let rec_p53_cap = rig.upload(&make_rec(13, PT_HIT_PACKED_53_TAG));
    let rec_p53_words = rig.upload(&make_rec(14, PT_HIT_PACKED_53_TAG));
    let rec_p53_blk = rig.upload(&make_rec(10, PT_HIT_PACKED_53_TAG));
    let rec_p53_null = rig.upload(&make_rec(11, PT_HIT_PACKED_53_TAG));
    let rec_nonidx_oob = rig.upload(&make_rec(0, 0x7FFF_FFFF));

    let slot_metas = [
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 2, 4),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, vb_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, mat_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0),
        PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 2, host_typed_len),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, p53_tri_oob_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, p53_blk_oob_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, 8),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 17, 4, 24),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 18, 4, 28),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 19, 4, 32),
    ];
    let slot_meta_bytes: Vec<u8> = slot_metas
        .iter()
        .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slot_meta_buf = rig.upload(&slot_meta_bytes);

    let bounce_pass = gpu::make_single_pass(&rig.bench.host.device, gpu::REAL_BOUNCE_SHADER)
        .expect("pt_gi_real_bounce.dxil");
    let device = rig.bench.host.device.clone();

    let run_shot = |rig: &mut Rig, records: &ID3D12Resource| {
        let slot = rig.ring.take(rig.bench.host).expect("slot");
        let diag = slot.diag_buffers(rig.bench.host, true).expect("diag");
        let scene_flags = if capture {
            assert!(slot.prepare_packed53_sample(crate::pt::Packed53Context {
                scene: Default::default(), tlas: [world.near, 0], tlas_builds: [1, 0],
                records_gpu: unsafe { records.GetGPUVirtualAddress() },
                meta_gpu: unsafe { slot_meta_buf.GetGPUVirtualAddress() }, frame: 1,
            }));
            crate::pt::scene::PT_SCENE_FLAG_PACKED53_SAMPLE
        } else {
            0
        };
        let meta = PtSceneMetaCbv {
            hit_record_count: 1,
            slot_meta_count: slot_metas.len() as u32,
            material_buf_slot: 6,
            pc_light_count: 0,
            near_radius: 150.0,
            far_overlap_scale: 0.92195445,
            probe_mode: 0,
            diag_enabled: 1,
            exposure_word_offset: 0,
            scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR
                | PT_SCENE_FLAG_EXPOSURE_BOUND
                | PT_SCENE_FLAG_FULL_ESTIMATOR | scene_flags,
            supported_bins: supported_bins_all(),
            ..PtSceneMetaCbv::default()
        };
        diag.write_meta(&meta);

        let heap = gpu::views(&device, 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).expect("heap");
        let reads = [
            Source { resource: &pics[0], format: DXGI_FORMAT_R32_FLOAT },
            Source { resource: &pics[1], format: DXGI_FORMAT_R8G8B8A8_UNORM },
            Source { resource: &pics[2], format: DXGI_FORMAT_R16G16B16A16_FLOAT },
        ];
        for (i, r) in reads.iter().enumerate() {
            gpu::write_srv(
                &device,
                r.resource,
                r.format,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                gpu::handle_at(&device, &heap, i),
            );
        }
        gpu::write_uav(&device, slot.texture(), Lane::Indirect.format(), gpu::handle_at(&device, &heap, 3));
        typed_view(&device, &typed_ib_buf, DXGI_FORMAT_R16_UINT, 32, gpu::handle_at(&device, &heap, 4));
        buffer_view(&device, &vb_buf, None, gpu::handle_at(&device, &heap, 5));
        buffer_view(&device, &mat_buf, None, gpu::handle_at(&device, &heap, 6));
        gpu::write_srv(
            &device,
            &tex,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            gpu::handle_at(&device, &heap, 7),
        );
        typed_view(&device, &typed_ib_buf, DXGI_FORMAT_R16_UINT, 32, gpu::handle_at(&device, &heap, 8));
        buffer_view(&device, &p53_tri_oob_buf, None, gpu::handle_at(&device, &heap, 9));
        buffer_view(&device, &p53_blk_oob_buf, None, gpu::handle_at(&device, &heap, 10));
        buffer_view(&device, &p53_null_buf, None, gpu::handle_at(&device, &heap, 11));
        for index in 12..=14 {
            buffer_view(&device, &p53_short_buf, None, gpu::handle_at(&device, &heap, index));
        }

        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as u64
        };
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + i as u64 * step,
        });
        unsafe { rig.bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
        rig.bench.heaps.push(heap);

        let size = [SIDE; 2];
        let params = Params { gi_spp: 1, ..Params::of_profile(ProfileMode::Full) };
        let frame = Frame {
            lane: Lane::Indirect,
            lens: camera.title_lens(size),
            eye: None,
            size,
            to_sun: [0.0, 1.0, 0.0],
            sun_color: [2.0, 2.0, 2.0],
            bound: NEAR_POSITIONS | BOUNCE_SUN,
            index: 1,
            seconds: 0.0,
            params: &params,
            shifts: Shifts::default(),
            near_radius: 0.0,
            standalone: None,
        };
        let bindings = gpu::BindlessSceneBindings {
            pool: world.pool,
            near_positions: Some(world.instances),
            far_positions: None,
            meta_cbv: diag.meta_gpu(),
            hit_records: unsafe { records.GetGPUVirtualAddress() },
            slot_meta: unsafe { slot_meta_buf.GetGPUVirtualAddress() },
            pc_lights: unsafe { zeros_buf.GetGPUVirtualAddress() },
            exposure: unsafe { exp_buf.GetGPUVirtualAddress() },
            diag_uav: diag.diag_gpu(),
        };
        let bd = gpu::BindlessDispatch {
            pass: &bounce_pass,
            slot: &slot,
            views,
            scene: Scene { near: world.near, far: None },
            bindings,
            diag: Some(&diag),
            size,
            words: frame.words(),
        };
        bd.keep(&rig.bench.list);
        bd.encode(&rig.bench.list);
        slot.lend(&rig.bench.list);
        let data = rig.bench.read_back(slot.texture(), Lane::Indirect.format());
        Shot { slot, data }
    };

    let s_unfixed = run_shot(&mut rig, &rec_typed_unfixed);
    let s_fixed = run_shot(&mut rig, &rec_typed_fixed);
    let s_tri = run_shot(&mut rig, &rec_p53_tri);
    let s_f = run_shot(&mut rig, &rec_p53_f);
    let s_cap = run_shot(&mut rig, &rec_p53_cap);
    let s_words = run_shot(&mut rig, &rec_p53_words);
    let s_blk = run_shot(&mut rig, &rec_p53_blk);
    let s_null = run_shot(&mut rig, &rec_p53_null);
    let s_nonidx = run_shot(&mut rig, &rec_nonidx_oob);
    rig.develop();

    let check_identity = |c: &Counts, name: &str| {
        assert_eq!(c[0] + c[1] + c[2] + c[10] + c[11], c[6], "{name}: sample identity");
        assert_eq!(c[29..34].iter().sum::<u32>(), c[19], "{name}: oob subcase identity");
        assert_eq!(c[34..38].iter().sum::<u32>(), c[30], "{name}: packed-53 split identity");
    };

    let c_unfixed = s_unfixed.slot.counts();
    check_identity(&c_unfixed, "typed_ib_unfixed");
    assert!(c_unfixed[19] > 0 && c_unfixed[29] == c_unfixed[19], "unfixed typed IB must hit oob_plain_ib: {c_unfixed:?}");

    let c_fixed = s_fixed.slot.counts();
    check_identity(&c_fixed, "typed_ib_fixed");
    assert_eq!(c_fixed[19], 0, "fixed with_slack typed IB must have 0 unk_index_oob: {c_fixed:?}");
    assert!(c_fixed[0] > 0, "fixed with_slack typed IB must decode real hits: {c_fixed:?}");

    for (i, (shot, slot)) in [(&s_f, 12), (&s_tri, 9), (&s_cap, 13), (&s_words, 14)].into_iter().enumerate() {
        let c = shot.slot.counts();
        check_identity(&c, "p53_tri");
        assert!(c[30] > 0 && c[34 + i] == c[30] && c[30] == c[19], "packed-53 test {i}: {c:?}");
        if capture {
            let sample = shot.slot.packed53_sample_for_test().expect("first failure sample");
            let meta = slot_metas[slot];
            let header1 = if slot == 9 { 0 } else { 2 };
            assert_eq!(sample[0], 5 + i as u32);
            assert_eq!(&sample[1..2], &[0]);
            assert_eq!(&sample[3..], &[
                0, 0, 0, 0, 0, slot as u32, PT_HIT_PACKED_53_TAG, meta.raw_bias,
                meta.byte_length, 1, header1, meta.word0, 40, 0,
            ]);
        }
    }
    assert!(s_fixed.slot.packed53_sample_for_test().is_none());

    let c_blk = s_blk.slot.counts();
    check_identity(&c_blk, "p53_blk");
    assert!(c_blk[31] > 0 && c_blk[31] == c_blk[19], "expected oob_packed53_blk: {c_blk:?}");

    let c_nonidx = s_nonidx.slot.counts();
    check_identity(&c_nonidx, "nonindexed");
    assert!(c_nonidx[32] > 0 && c_nonidx[32] == c_nonidx[19], "expected oob_nonindexed: {c_nonidx:?}");

    let c_null = s_null.slot.counts();
    check_identity(&c_null, "p53_null");
    assert!(c_null[33] > 0 && c_null[33] == c_null[19], "expected oob_null_ib: {c_null:?}");
}

#[test]
#[ignore = "requires offline D3D12 inline raytracing"]
fn full_bindless_w2_fix_2b3_live_ic_bound_radiance_known_and_unknown_hits() {
    use crate::pt::scene::{
        PT_HIT_PACKED_53_TAG, PT_HIT_RECORD_BYTES, PT_SCENE_FLAG_EXPOSURE_BOUND,
        PT_SCENE_FLAG_FULL_ESTIMATOR, PT_SCENE_FLAG_IC_BOUND, PT_SCENE_FLAG_POSITIONS_NEAR,
        PT_SLOT_KIND_RAW_BUFFER, PT_SLOT_KIND_TEX2D, PT_SLOT_KIND_TYPED_UINT, PtSceneMetaCbv,
        PtSlotMeta, supported_bins_all, supported_bins_empty,
    };

    let mut rig = Rig::new(6);
    let camera = northward();
    let wall = Sheet::new(
        [
            [-5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
            [0.0, (GEOMETRY_DEPTH - 4.0) as f32, 5000.0],
        ],
        true,
        0x58,
    );
    let mut reverse = wall.clone();
    reverse.geometries[0][0].swap(1, 2);
    let world = rig.world(&[wall, reverse], &[(0, 4 * 5)]);
    let pics = rig.pictures(&camera, |_, _| [2.0, 2.0, 2.0, 1.0]);

    let ic_spec = Cache::one_probe(&[constant_light([3.0, 6.0, 9.0])]).around(&camera);
    let ic_consts_len = ic_spec.constants.len() as u32;
    let ic_table_len = (ic_spec.table.len() * 4) as u32;
    let ic_sh_len = ic_spec.records.len() as u32;
    let ic_bound = rig.cache(&ic_spec);

    let mut ib_bytes = vec![0u8; 40];
    ib_bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
    ib_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    let t0 = (2u32 << 14) | (1u32 << 7);
    ib_bytes[28..32].copy_from_slice(&t0.to_le_bytes());
    ib_bytes[32..34].copy_from_slice(&0u16.to_le_bytes());
    ib_bytes[34..36].copy_from_slice(&1u16.to_le_bytes());
    ib_bytes[36..38].copy_from_slice(&2u16.to_le_bytes());
    let ib_buf = rig.upload(&ib_bytes);

    let mut vb_bytes = vec![0u8; 128];
    let uv_hdr = (32u32 << 7) | (16u32 << 3) | 2u32;
    vb_bytes[12..16].copy_from_slice(&uv_hdr.to_le_bytes());
    let n_word = 512u32 | (1023u32 << 10) | (512u32 << 20);
    for v in 0..3usize {
        let base = 32 + v * 16;
        vb_bytes[base..base + 4].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 4..base + 8].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 8..base + 12].copy_from_slice(&n_word.to_le_bytes());
    }
    let vb_buf = rig.upload(&vb_bytes);

    let tex = rig
        .bench
        .picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![204, 204, 204, 255]);
    let mut mat_bytes = vec![0u8; 128];
    mat_bytes[64..68].copy_from_slice(&7u32.to_le_bytes());
    let mat_buf = rig.upload(&mat_bytes);

    let mut rec = [0u32; PT_HIT_RECORD_BYTES / 4];
    rec[0] = 300u32 << 22;
    rec[3] = 4;
    rec[4] = 5;
    rec[6] = PT_HIT_PACKED_53_TAG;
    rec[9] = 40;
    rec[10] = 16;
    rec[12] = 1;
    rec[16] = 64;
    let rec_buf = rig.upload(&rec.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    let exp_bytes: Vec<u8> = [1.0f32, 1.0f32, 1.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let exp_buf = rig.upload(&exp_bytes);
    let zeros_buf = rig.upload(&[0u8; 256]);

    let slot_metas = [
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ib_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, vb_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, mat_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ic_consts_len),
        PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 4, ic_table_len),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ic_sh_len),
        PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0),
    ];
    let slot_meta_bytes: Vec<u8> = slot_metas
        .iter()
        .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slot_meta_buf = rig.upload(&slot_meta_bytes);

    let bounce_pass = gpu::make_single_pass(&rig.bench.host.device, gpu::REAL_BOUNCE_SHADER)
        .expect("pt_gi_real_bounce.dxil");
    let device = rig.bench.host.device.clone();

    let run_ic_shot = |rig: &mut Rig, meta: PtSceneMetaCbv| {
        let slot = rig.ring.take(rig.bench.host).expect("slot");
        let diag = slot.diag_buffers(rig.bench.host, true).expect("diag");
        diag.write_meta(&meta);

        let heap = gpu::views(&device, 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).expect("heap");
        let reads = [
            Source { resource: &pics[0], format: DXGI_FORMAT_R32_FLOAT },
            Source { resource: &pics[1], format: DXGI_FORMAT_R8G8B8A8_UNORM },
            Source { resource: &pics[2], format: DXGI_FORMAT_R16G16B16A16_FLOAT },
        ];
        for (i, r) in reads.iter().enumerate() {
            gpu::write_srv(
                &device,
                r.resource,
                r.format,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                gpu::handle_at(&device, &heap, i),
            );
        }
        gpu::write_uav(&device, slot.texture(), Lane::Indirect.format(), gpu::handle_at(&device, &heap, 3));
        buffer_view(&device, &ib_buf, None, gpu::handle_at(&device, &heap, 4));
        buffer_view(&device, &vb_buf, None, gpu::handle_at(&device, &heap, 5));
        buffer_view(&device, &mat_buf, None, gpu::handle_at(&device, &heap, 6));
        gpu::write_srv(
            &device,
            &tex,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            gpu::handle_at(&device, &heap, 7),
        );
        buffer_view(&device, &ic_bound.constants, None, gpu::handle_at(&device, &heap, 8));
        typed_view(&device, &ic_bound.table, DXGI_FORMAT_R32_UINT, ic_bound.table_cells, gpu::handle_at(&device, &heap, 9));
        buffer_view(&device, &ic_bound.records, None, gpu::handle_at(&device, &heap, 10));
        gpu::write_srv(
            &device,
            &ic_bound.seen,
            DXGI_FORMAT_R16_FLOAT,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            gpu::handle_at(&device, &heap, 11),
        );

        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as u64
        };
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + i as u64 * step,
        });
        unsafe { rig.bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
        rig.bench.heaps.push(heap);

        let size = [SIDE; 2];
        let params = Params { gi_spp: 1, ..Params::of_profile(ProfileMode::Full) };
        let frame = Frame {
            lane: Lane::Indirect,
            lens: camera.title_lens(size),
            eye: None,
            size,
            to_sun: [0.0; 3],
            sun_color: [0.0; 3],
            bound: NEAR_POSITIONS,
            index: 1,
            seconds: 0.0,
            params: &params,
            shifts: Shifts::default(),
            near_radius: 0.0,
            standalone: None,
        };
        let bindings = gpu::BindlessSceneBindings {
            pool: world.pool,
            near_positions: Some(world.instances),
            far_positions: None,
            meta_cbv: diag.meta_gpu(),
            hit_records: unsafe { rec_buf.GetGPUVirtualAddress() },
            slot_meta: unsafe { slot_meta_buf.GetGPUVirtualAddress() },
            pc_lights: unsafe { zeros_buf.GetGPUVirtualAddress() },
            exposure: unsafe { exp_buf.GetGPUVirtualAddress() },
            diag_uav: diag.diag_gpu(),
        };
        let bd = gpu::BindlessDispatch {
            pass: &bounce_pass,
            slot: &slot,
            views,
            scene: Scene { near: world.near, far: None },
            bindings,
            diag: Some(&diag),
            size,
            words: frame.words(),
        };
        bd.keep(&rig.bench.list);
        bd.encode(&rig.bench.list);
        slot.lend(&rig.bench.list);
        let data = rig.bench.read_back(slot.texture(), Lane::Indirect.format());
        Shot { slot, data }
    };

    let base_meta = PtSceneMetaCbv {
        hit_record_count: 1,
        slot_meta_count: slot_metas.len() as u32,
        material_buf_slot: 6,
        pc_light_count: 0,
        near_radius: 150.0,
        far_overlap_scale: 0.92195445,
        probe_mode: 0,
        diag_enabled: 1,
        exposure_word_offset: 0,
        scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR
            | PT_SCENE_FLAG_EXPOSURE_BOUND
            | PT_SCENE_FLAG_FULL_ESTIMATOR
            | PT_SCENE_FLAG_IC_BOUND,
        ic_consts_slot: 8,
        ic_table_slot: 9,
        ic_sh_slot: 10,
        ic_depth_slot: 11,
        supported_bins: supported_bins_all(),
        ..PtSceneMetaCbv::default()
    };

    let unknown_ic = run_ic_shot(
        &mut rig,
        PtSceneMetaCbv { supported_bins: supported_bins_empty(), ..base_meta },
    );
    let known_ic = run_ic_shot(&mut rig, base_meta);
    let known_no_ic = run_ic_shot(
        &mut rig,
        PtSceneMetaCbv {
            scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR
                | PT_SCENE_FLAG_EXPOSURE_BOUND
                | PT_SCENE_FLAG_FULL_ESTIMATOR,
            ic_consts_slot: 0,
            ic_table_slot: 0,
            ic_sh_slot: 0,
            ic_depth_slot: 0,
            ..base_meta
        },
    );
    rig.develop();

    let c_unk = unknown_ic.slot.counts();
    assert!(c_unk[2] > 0, "unknown hit shot must classify hits as unknown: {c_unk:?}");
    assert!(c_unk[13] > 0, "unknown hit shot with IC bound must record ic_fallback > 0: {c_unk:?}");
    let unk_cols = colours(&unknown_ic);
    assert!(
        unk_cols.iter().any(|rgb| rgb[0] > 0.1 && rgb[1] > rgb[0] && rgb[2] > rgb[1]),
        "unknown hit shot with IC bound must produce non-zero indirect radiance: {:?}",
        &unk_cols[..4]
    );

    let c_known = known_ic.slot.counts();
    assert!(c_known[0] > 0 && c_known[19] == 0, "known hit shot must decode cleanly: {c_known:?}");
    let known_cols = colours(&known_ic);
    assert!(
        known_cols.iter().any(|rgb| rgb[0] > 0.1 && rgb[1] > rgb[0] && rgb[2] > rgb[1]),
        "known hit shot with IC bound must produce non-zero indirect radiance: {:?}",
        &known_cols[..4]
    );

    let c_no_ic = known_no_ic.slot.counts();
    assert_eq!(c_no_ic[13], 0, "without IC bound ic_fallback must stay 0: {c_no_ic:?}");
    let no_ic_cols = colours(&known_no_ic);
    assert!(
        no_ic_cols.iter().all(|rgb| rgb[0] == 0.0 && rgb[1] == 0.0 && rgb[2] == 0.0),
        "without IC bound and no direct lights output must be zero: {:?}",
        &no_ic_cols[..4]
    );
}

#[test]
#[ignore = "requires offline D3D12 inline raytracing"]
fn far_partition_live_ring_slot_beats_stale_published_hit_scene() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::far_partition_live_ring_slot_beats_stale_published_hit_scene"),
        None,
        &[("LARP_RT_TELEMETRY", Some("1"))],
        far_partition_live_ring_slot_case,
    );
}

fn far_partition_live_ring_slot_case() {
    use crate::pt::scene::{
        PT_HIT_PACKED_53_TAG, PT_HIT_RECORD_BYTES, PT_SCENE_FLAG_EXPOSURE_BOUND,
        PT_SCENE_FLAG_FULL_ESTIMATOR, PT_SCENE_FLAG_PACKED53_SAMPLE, PT_SCENE_FLAG_POSITIONS_FAR,
        PT_SLOT_KIND_RAW_BUFFER, PT_SLOT_KIND_TEX2D, PinnedHitScene, PtSceneMetaCbv, PtSlotMeta,
        pinned_hit_scene, publish_hit_scene, select_hit_scene, supported_bins_all,
    };

    let mut rig = Rig::new(4);
    let camera = northward();
    let offscreen: Triangle = [
        [9000.0, 9000.0, 9000.0],
        [9001.0, 9000.0, 9000.0],
        [9000.0, 9001.0, 9000.0],
    ];
    let wall_tri: Triangle = [
        [-5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
        [5000.0, (GEOMETRY_DEPTH - 4.0) as f32, -5000.0],
        [0.0, (GEOMETRY_DEPTH - 4.0) as f32, 5000.0],
    ];
    let mut wall_rev = wall_tri;
    wall_rev.swap(1, 2);
    let make_far_sheet = |tri: Triangle| {
        let mut geom4 = vec![offscreen; 7];
        geom4.push(tri);
        Sheet {
            geometries: vec![
                vec![offscreen],
                vec![offscreen],
                vec![offscreen],
                vec![offscreen],
                geom4,
            ],
            pose: UPRIGHT,
            opaque: true,
            mask: 0x58,
            contribution: 1,
        }
    };
    let far_world = rig.world(&[make_far_sheet(wall_tri), make_far_sheet(wall_rev)], &[]);
    let empty_near = rig.bench.scene(&[]);
    let pics = rig.pictures(&camera, |_, _| [2.0, 2.0, 2.0, 1.0]);

    let make_packed53 = |words: u32, tri_count_for_bytes: usize| -> Vec<u8> {
        let mut bytes = vec![0u8; 12 + 16 + 4 * tri_count_for_bytes + 40];
        bytes[0..4].copy_from_slice(&0x8000_0001u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&words.to_le_bytes());
        let tri_word = (2u32 << 14) | (1u32 << 7);
        for t in 0..tri_count_for_bytes {
            let off = 28 + 4 * t;
            bytes[off..off + 4].copy_from_slice(&tri_word.to_le_bytes());
        }
        let idx_off = 28 + 4 * tri_count_for_bytes;
        bytes[idx_off..idx_off + 2].copy_from_slice(&0u16.to_le_bytes());
        bytes[idx_off + 2..idx_off + 4].copy_from_slice(&1u16.to_le_bytes());
        bytes[idx_off + 4..idx_off + 6].copy_from_slice(&2u16.to_le_bytes());
        bytes
    };
    let p53_stale_bytes = make_packed53(7, 7);
    assert_eq!(p53_stale_bytes.len(), 96);
    let p53_live_bytes = make_packed53(8, 8);
    let p53_stale_buf = rig.upload(&p53_stale_bytes);
    let p53_live_buf = rig.upload(&p53_live_bytes);

    let mut vb_bytes = vec![0u8; 128];
    let uv_hdr = (32u32 << 7) | (16u32 << 3) | 2u32;
    vb_bytes[12..16].copy_from_slice(&uv_hdr.to_le_bytes());
    let n_word = 512u32 | (1023u32 << 10) | (512u32 << 20);
    for v in 0..3usize {
        let base = 32 + v * 16;
        vb_bytes[base..base + 4].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 4..base + 8].copy_from_slice(&0.5f32.to_le_bytes());
        vb_bytes[base + 8..base + 12].copy_from_slice(&n_word.to_le_bytes());
    }
    let vb_buf = rig.upload(&vb_bytes);

    let tex = rig
        .bench
        .picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![204, 204, 204, 255]);
    let mut mat_bytes = vec![0u8; 128];
    mat_bytes[64..68].copy_from_slice(&7u32.to_le_bytes());
    let mat_buf = rig.upload(&mat_bytes);
    let exp_bytes: Vec<u8> = [1.0f32, 1.0f32, 1.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let exp_buf = rig.upload(&exp_bytes);
    let zeros_buf = rig.upload(&[0u8; 256]);

    let make_ring = |ib_slot: u32, record_count: usize| -> Vec<u8> {
        let mut table = vec![0u8; record_count * PT_HIT_RECORD_BYTES];
        let mut r = [0u32; PT_HIT_RECORD_BYTES / 4];
        r[0] = 300u32 << 22;
        r[1] = 0x9000_0000;
        r[3] = ib_slot;
        r[4] = 5;
        r[6] = PT_HIT_PACKED_53_TAG;
        r[9] = 40;
        r[10] = 16;
        r[12] = 1;
        r[16] = 64;
        let rec_bytes: Vec<u8> = r.iter().flat_map(|w| w.to_le_bytes()).collect();
        let off = 5 * PT_HIT_RECORD_BYTES;
        table[off..off + PT_HIT_RECORD_BYTES].copy_from_slice(&rec_bytes);
        table
    };
    let ring0_buf = rig.upload(&make_ring(8, 16));
    let ring1_buf = rig.upload(&make_ring(9, 16));
    let ring_gpus = [
        unsafe { ring0_buf.GetGPUVirtualAddress() },
        unsafe { ring1_buf.GetGPUVirtualAddress() },
    ];

    let epoch = crate::pt::current_epoch();
    let stale_scene = PinnedHitScene {
        generation: 3,
        reset_epoch: epoch,
        tlas_roots: [empty_near, far_world.near],
        hit_records_title_va: 0x1000_0000,
        hit_records_bytes: (16 * PT_HIT_RECORD_BYTES) as u64,
        hit_record_count: 6,
        ring_index: 0,
        material_table_title_va: 0x2000_0000,
    };
    let live_scene = PinnedHitScene {
        generation: 4,
        ring_index: 1,
        hit_records_title_va: 0x1020_0000,
        hit_record_count: 16,
        ..stale_scene
    };
    publish_hit_scene(stale_scene);
    let chosen_stale = pinned_hit_scene().expect("stale published scene");
    assert_eq!(chosen_stale.ring_index, 0);
    let chosen_live = select_hit_scene(Some(live_scene)).expect("live consumer ring scene");
    assert_eq!(chosen_live.ring_index, 1);
    assert_eq!(
        select_hit_scene(Some(PinnedHitScene { reset_epoch: epoch.wrapping_add(1), ..live_scene })),
        None
    );

    let slot_metas = [
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::invalid(),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, vb_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, mat_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, p53_stale_bytes.len() as u32),
        PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, p53_live_bytes.len() as u32),
    ];
    let slot_meta_bytes: Vec<u8> = slot_metas
        .iter()
        .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slot_meta_buf = rig.upload(&slot_meta_bytes);

    let bounce_pass = gpu::make_single_pass(&rig.bench.host.device, gpu::REAL_BOUNCE_SHADER)
        .expect("pt_gi_real_bounce.dxil");
    let device = rig.bench.host.device.clone();

    let run_shot = |rig: &mut Rig, selected: PinnedHitScene| {
        let slot = rig.ring.take(rig.bench.host).expect("slot");
        let diag = slot.diag_buffers(rig.bench.host, true).expect("diag");
        let records_gpu = ring_gpus[selected.ring_index as usize];
        assert!(slot.prepare_packed53_sample(crate::pt::Packed53Context {
            scene: selected,
            tlas: [empty_near, far_world.near],
            tlas_builds: [1, 2],
            records_gpu,
            meta_gpu: unsafe { slot_meta_buf.GetGPUVirtualAddress() },
            frame: 389,
        }));
        let meta = PtSceneMetaCbv {
            hit_record_count: u32::from(selected.hit_record_count),
            slot_meta_count: slot_metas.len() as u32,
            material_buf_slot: 6,
            pc_light_count: 0,
            near_radius: 1.0,
            far_overlap_scale: 0.92195445,
            probe_mode: 0,
            diag_enabled: 1,
            exposure_word_offset: 0,
            scene_flags: PT_SCENE_FLAG_POSITIONS_FAR
                | PT_SCENE_FLAG_EXPOSURE_BOUND
                | PT_SCENE_FLAG_FULL_ESTIMATOR
                | PT_SCENE_FLAG_PACKED53_SAMPLE,
            supported_bins: supported_bins_all(),
            ..PtSceneMetaCbv::default()
        };
        diag.write_meta(&meta);

        let heap = gpu::views(&device, 12, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).expect("heap");
        let reads = [
            Source { resource: &pics[0], format: DXGI_FORMAT_R32_FLOAT },
            Source { resource: &pics[1], format: DXGI_FORMAT_R8G8B8A8_UNORM },
            Source { resource: &pics[2], format: DXGI_FORMAT_R16G16B16A16_FLOAT },
        ];
        for (i, r) in reads.iter().enumerate() {
            gpu::write_srv(
                &device,
                r.resource,
                r.format,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                gpu::handle_at(&device, &heap, i),
            );
        }
        gpu::write_uav(&device, slot.texture(), Lane::Indirect.format(), gpu::handle_at(&device, &heap, 3));
        buffer_view(&device, &vb_buf, None, gpu::handle_at(&device, &heap, 5));
        buffer_view(&device, &mat_buf, None, gpu::handle_at(&device, &heap, 6));
        gpu::write_srv(
            &device,
            &tex,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            gpu::handle_at(&device, &heap, 7),
        );
        buffer_view(&device, &p53_stale_buf, None, gpu::handle_at(&device, &heap, 8));
        buffer_view(&device, &p53_live_buf, None, gpu::handle_at(&device, &heap, 9));

        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as u64
        };
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + i as u64 * step,
        });
        unsafe { rig.bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
        rig.bench.heaps.push(heap);

        let size = [SIDE; 2];
        let params = Params { gi_spp: 1, ..Params::of_profile(ProfileMode::Full) };
        let frame = Frame {
            lane: Lane::Indirect,
            lens: camera.title_lens(size),
            eye: None,
            size,
            to_sun: [0.0, 1.0, 0.0],
            sun_color: [2.0, 2.0, 2.0],
            bound: FAR_BOUND | crate::pt::camera::FAR_POSITIONS | BOUNCE_SUN,
            index: 389,
            seconds: 0.0,
            params: &params,
            shifts: Shifts::default(),
            near_radius: 1.0,
            standalone: None,
        };
        let bindings = gpu::BindlessSceneBindings {
            pool: far_world.pool,
            near_positions: None,
            far_positions: Some(far_world.instances),
            meta_cbv: diag.meta_gpu(),
            hit_records: records_gpu,
            slot_meta: unsafe { slot_meta_buf.GetGPUVirtualAddress() },
            pc_lights: unsafe { zeros_buf.GetGPUVirtualAddress() },
            exposure: unsafe { exp_buf.GetGPUVirtualAddress() },
            diag_uav: diag.diag_gpu(),
        };
        let bd = gpu::BindlessDispatch {
            pass: &bounce_pass,
            slot: &slot,
            views,
            scene: Scene { near: empty_near, far: Some(far_world.near) },
            bindings,
            diag: Some(&diag),
            size,
            words: frame.words(),
        };
        bd.keep(&rig.bench.list);
        bd.encode(&rig.bench.list);
        slot.lend(&rig.bench.list);
        let data = rig.bench.read_back(slot.texture(), Lane::Indirect.format());
        Shot { slot, data }
    };

    let s_stale = run_shot(&mut rig, chosen_stale);
    let s_live = run_shot(&mut rig, chosen_live);
    rig.develop();

    let c_stale = s_stale.slot.counts();
    assert_eq!(c_stale[0], 0, "stale ring slot must not decode hits: {c_stale:?}");
    assert!(
        c_stale[35] > 0 && c_stale[35] == c_stale[19],
        "stale ring slot must reproduce oob_p53_prim_ge_words: {c_stale:?}"
    );
    let sample = s_stale.slot.packed53_sample_for_test().expect("stale first failure sample");
    assert_eq!(sample[0], 6);
    assert_eq!(sample[1], 1);
    assert_eq!(sample[3], 1);
    assert_eq!(sample[4], 4);
    assert_eq!(sample[5], 7);
    assert_eq!(sample[6], 5);
    assert_eq!(sample[13], 7);

    let c_live = s_live.slot.counts();
    assert!(c_live[0] > 0, "live consumer ring slot must decode partition=1 hits: {c_live:?}");
    assert_eq!(c_live[10], 0, "live consumer ring slot must have zero invalid: {c_live:?}");
    assert_eq!(c_live[16], 0, "live consumer ring slot must have zero unk_record_oob: {c_live:?}");
    assert_eq!(c_live[19], 0, "live consumer ring slot must have zero unk_index_oob: {c_live:?}");
    assert_eq!(c_live[35], 0, "live consumer ring slot must have zero oob_p53_prim_ge_words: {c_live:?}");
    assert!(s_live.slot.packed53_sample_for_test().is_none());
}
