use super::super::scene::{PT_HIT_PACKED_53_TAG, PT_HIT_RECORD_BYTES, PT_SLOT_KIND_RAW_BUFFER};
use super::bounce::buffer_view;
use super::*;

const GROUND: f32 = -8.0;
const STOCK: u8 = 89;
const LIT: u8 = 255;
const SHADOWED: u8 = 0;
const RAY_SLOPE: f32 = 0.05;
const INDEX_SLOT: u32 = 4;
const VERTEX_SLOT: u32 = 5;
const LEAF_SLOT: u32 = 6;
const TYPE_MASKED: u32 = 3;
const TWO_SIDED: u32 = 0x100;
const NO_SHADOW: u32 = 0x200;
const LAYERED: u32 = 0x4000;
const TESTED: usize = 7;
const COMMITTED: usize = 8;
const SKIPPED: usize = 9;
const UNKNOWN: usize = 10;
const LIMIT: usize = 11;

type HitRecord = [u32; PT_HIT_RECORD_BYTES / 4];

struct Stage<'a> {
    depth: &'a dyn Fn(usize) -> f32,
    elevation: f32,
    sheets: &'a [Sheet],
    record: HitRecord,
}

fn uploaded(bench: &mut Bench, words: &[u32]) -> ID3D12Resource {
    let bytes = size_of_val(words);
    let (buffer, data) = bench.host.upload_buffer(crate::hostmem::Pool::Bind, bytes as u64).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data, bytes) };
    bench.alive.push(buffer.clone());
    buffer
}

fn one_packed_triangle() -> [u32; 10] {
    let corners = 1 << 7 | 2 << 14;
    [1, 1, 0, 0, 0, 0, 0, corners, 1 << 16, 2]
}

fn leaf_vertices() -> [u32; 32] {
    let mut words = [0; 32];
    words[3] = 32 << 7 | 16 << 3 | 2;
    for vertex in 0..3 {
        words[8 + 4 * vertex] = 0.25f32.to_bits();
        words[9 + 4 * vertex] = 0.5f32.to_bits();
    }
    words
}

fn shine(stage: &Stage<'_>) -> (Vec<u8>, Vec<u32>) {
    let size = [SIDE; 2];
    let lens = Lens {
        rays: [[RAY_SLOPE, 0.0, 0.0], [0.0, RAY_SLOPE, 0.0], [0.0, 0.0, -1.0]],
        depth: [1.0, 1.0, 0.0],
        inv_size: size.map(|side| 1.0 / side as f32),
        jitter: [0.0; 2],
        depth_inverted: true,
    };
    let params = Params { sun_radius_deg: 0.0, sun_spp: 1, ..Params::of_profile(ProfileMode::Full) };
    let elevation = stage.elevation.to_radians();
    let mut bench = bench();
    let host = bench.host;
    let passes = test_passes(&host.device);
    let depth = bench.picture(DXGI_FORMAT_R32_FLOAT, |x, _| (1.0 / (stage.depth)(x)).to_le_bytes().to_vec());
    let normal = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![0, 0, 8, 128]);
    let stock = bench.picture(DXGI_FORMAT_R8_UNORM, |_, _| vec![STOCK]);
    let leaf = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |x, _| {
        let coverage = if x < SIDE as usize / 2 { 0 } else { 255 };
        vec![255 - coverage, 255 - coverage, 255 - coverage, coverage]
    });
    let indices = uploaded(&mut bench, &one_packed_triangle());
    let vertices = uploaded(&mut bench, &leaf_vertices());
    let near = bench.scene(stage.sheets);
    let mut ring = Ring::new(Lane::Sun, size, 1);
    let slot = ring.take(host).unwrap();
    let heap = gpu::views(&host.device, 7, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).unwrap();
    let at = |index: u32| gpu::handle_at(&host.device, &heap, index as usize);
    for (index, texture, format) in [
        (0, &depth, DXGI_FORMAT_R32_FLOAT),
        (1, &normal, DXGI_FORMAT_R8G8B8A8_UNORM),
        (2, &stock, DXGI_FORMAT_R8_UNORM),
        (LEAF_SLOT, &leaf, DXGI_FORMAT_R8G8B8A8_UNORM),
    ] {
        gpu::write_srv(&host.device, texture, format, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, at(index));
    }
    gpu::write_uav(&host.device, slot.texture(), Lane::Sun.format(), at(3));
    buffer_view(&host.device, &indices, None, at(INDEX_SLOT));
    buffer_view(&host.device, &vertices, None, at(VERTEX_SLOT));
    let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
    let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as u64;
    let views = std::array::from_fn(|index| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start + index as u64 * step });
    unsafe { bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
    bench.heaps.push(heap);
    let mut metas = [PtSlotMeta::invalid(); 7];
    metas[INDEX_SLOT as usize] = PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, 40);
    metas[VERTEX_SLOT as usize] = PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, 128);
    metas[LEAF_SLOT as usize] = PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0);
    let metas: Vec<u32> = metas.iter().flat_map(|meta| [meta.word0, meta.raw_bias, meta.byte_length]).collect();
    let metas = shadow_words(&mut bench, &metas);
    let records = shadow_words(&mut bench, &stage.record);
    let constants = shadow_words(&mut bench, &[0; 53]);
    let instances = shadow_words(&mut bench, &[0; 17]);
    let projections = shadow_words(&mut bench, &[0; 8]);
    let to_sun = [elevation.cos(), 0.0, elevation.sin()];
    let frame = Frame { to_sun, index: 1, ..frame(Lane::Sun, lens, size, &params) };
    Dispatch {
        pass: passes.of(Lane::Sun, false),
        slot: &slot,
        views,
        scene: Scene { near, far: None },
        sun_stats: true,
        sun_records: Some(gpu::SunRecords {
            gpu: records,
            count: 1,
            slots: Some((metas, 7)),
            live: super::super::sun::Bound {
                textures: [0; 3],
                buffers: [constants, 0, instances, projections],
                planar_bytes: [68, 32],
            },
        }),
        bounce: None,
        size,
        words: frame.words(),
    }
    .encode(&bench.list);
    slot.lend(&bench.list);
    let data = bench.read_back(slot.texture(), Lane::Sun.format());
    bench.list.close();
    host.wait_for_t4_test(&[&bench.list]);
    let errors = debug_errors(&host.device);
    assert!(errors.is_empty(), "{errors:#?}");
    let counts = slot.counts().to_vec();
    (Shot { slot, data }.texels(Lane::Sun), counts)
}

fn opaque(triangles: Vec<Triangle>) -> Sheet {
    Sheet { geometries: vec![triangles.clone()], ..Sheet::new(triangles[0], true, SUN_INSTANCE) }
}

fn valley_road(tilt: f32, half_width: f32) -> Sheet {
    let rim = GROUND + tilt * half_width;
    let slab = |from: [f32; 2], to: [f32; 2]| {
        let [a, b] = [from, to].map(|[x, z]| [[x, -5.0, z], [x, 5.0, z]]);
        [[a[0], b[0], b[1]], [a[0], b[1], a[1]]]
    };
    let falling = slab([-half_width, rim], [0.0, GROUND]);
    let rising = slab([0.0, GROUND], [half_width, rim]);
    opaque(falling.into_iter().chain(rising).collect())
}

fn wall(distance: f32) -> Sheet {
    opaque(vec![
        [[distance, -50.0, -9.0], [distance, 50.0, -9.0], [distance, 50.0, 9.0]],
        [[distance, -50.0, -9.0], [distance, 50.0, 9.0], [distance, -50.0, 9.0]],
    ])
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_sun_low_sun_shades_road_facets_tilted_toward_and_away_alike() {
    let tilt = 3.5f32.to_radians().tan();
    let depth = |x: usize| {
        let ray = RAY_SLOPE * ((x as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0);
        -GROUND / (1.0 + tilt * ray.abs())
    };
    let mut mismatches = Vec::new();
    for (name, sheets, expected) in [
        ("open road", vec![valley_road(tilt, 0.45)], LIT),
        ("road behind a wall", vec![valley_road(tilt, 0.45), wall(20.0)], SHADOWED),
        ("road rising above the sun", vec![valley_road(tilt, 10.0)], SHADOWED),
    ] {
        let (pixels, counts) = shine(&Stage { depth: &depth, elevation: 2.5, sheets: &sheets, record: [0; 29] });
        let wrong = pixels.iter().filter(|&&pixel| pixel != expected).count();
        if wrong != 0 {
            mismatches.push((name, expected, wrong, pixels[8], pixels[SIDE as usize - 8], counts));
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_sun_leaves_cast_their_own_texture_alpha() {
    let below = [[-50.0, -50.0, -6.0], [50.0, -50.0, -6.0], [0.0, 50.0, -6.0]];
    let above = [below[0], below[2], below[1]];
    let clear = 0.0;
    let covered = 0.5;
    let mut mismatches = Vec::new();
    for (name, triangle, surface, layout, shift, threshold, expected) in [
        ("covered leaf", above, 0, 0, covered, 0.5, SHADOWED),
        ("clear leaf", above, 0, 0, clear, 0.5, LIT),
        ("covered leaf with extra surface bits", above, 0x1800, 0, covered, 0.5, SHADOWED),
        ("covered leaf with swapped corners", above, 0, 0x40, covered, 0.5, SHADOWED),
        ("clear leaf with a type in the layout word", above, 0, TYPE_MASKED, clear, 0.5, LIT),
        ("one sided leaf from behind", below, 0, 0, covered, 0.5, LIT),
        ("two sided leaf from behind", below, TWO_SIDED, 0, covered, 0.5, SHADOWED),
        ("leaf that casts nothing", above, NO_SHADOW, 0, covered, 0.5, LIT),
        ("masked leaf that casts nothing", above, NO_SHADOW | TYPE_MASKED, 0, covered, 0.5, SHADOWED),
        ("masked covered leaf from behind", below, TYPE_MASKED, 0, covered, 0.5, SHADOWED),
        ("masked clear leaf", above, TYPE_MASKED, 0, clear, 0.5, LIT),
        ("layered surface", above, LAYERED, 0, covered, 0.5, LIT),
        ("masked layered surface", above, LAYERED | TYPE_MASKED, 0, clear, 0.5, SHADOWED),
        ("no threshold", above, 0, 0, covered, 0.0, LIT),
        ("masked without a threshold", above, TYPE_MASKED, 0, clear, 0.0, SHADOWED),
    ] {
        let mut record: HitRecord = [0; 29];
        record[0] = surface;
        record[1] = layout;
        record[3] = INDEX_SLOT;
        record[4] = VERTEX_SLOT;
        record[6] = PT_HIT_PACKED_53_TAG;
        record[13] = LEAF_SLOT;
        record[17] = 1.0f32.to_bits();
        record[18] = 1.0f32.to_bits();
        record[19] = f32::to_bits(shift);
        record[21] = f32::to_bits(threshold);
        let leaf = Sheet { geometries: vec![vec![triangle]], ..Sheet::new(triangle, false, SUN_INSTANCE) };
        let (pixels, counts) = shine(&Stage { depth: &|_| -GROUND, elevation: 60.0, sheets: &[leaf], record });
        let wrong = pixels.iter().filter(|&&pixel| pixel != expected).count();
        let counted = counts[TESTED] > 0
            && counts[TESTED] == counts[COMMITTED] + counts[SKIPPED]
            && (counts[COMMITTED] > 0) == (expected == SHADOWED)
            && counts[UNKNOWN] + counts[LIMIT] == 0;
        if wrong != 0 || !counted {
            mismatches.push((name, expected, wrong, pixels[0], counts));
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}
