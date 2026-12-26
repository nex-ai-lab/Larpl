use super::super::super::lights::{PC_LIGHT_TYPE_SPOT, PcLightFrame, PcLightRecord};
use super::super::super::reuse::{
    Camera, Inputs, LIVE, Live, Mode, ProbeInputs, Refused, STEPS, SplitKey, Stage, Step, tally, timed_stages, trace,
};
use super::super::super::scene::{
    PT_HIT_PACKED_53_TAG, PT_HIT_RECORD_BYTES, PT_SCENE_FLAG_EXPOSURE_BOUND,
    PT_SCENE_FLAG_FULL_ESTIMATOR, PT_SCENE_FLAG_LIGHTS_BOUND, PT_SCENE_FLAG_PACKED53_SAMPLE,
    PT_SCENE_FLAG_POSITIONS_NEAR,
    PT_SCENE_FLAG_SKY_FALLBACK, PT_SLOT_KIND_RAW_BUFFER, PT_SLOT_KIND_TEX2D, PtSceneMetaCbv,
    PtSlotMeta, supported_bins_all,
};
use super::super::super::{
    FIRST_OOB_SUBCASE, FIRST_UNKNOWN_REASON, OOB_SUBCASES, Packed53Context, frontdoor, lights,
    set_pt_radiance_cache_enabled, set_pt_reservoirs_enabled,
};
use super::*;

const GREEN: [f64; 3] = [26.0 / 255.0, 204.0 / 255.0, 51.0 / 255.0];
const FAR_WALL: f64 = 4.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Around {
    Wall,
    HalfWall,
    CloseWall,
}

#[derive(Clone)]
struct Look {
    around: Around,
    size: [u32; 2],
    eye: [f32; 3],
    index: u32,
    spp: u32,
    sun: f32,
    sky: f32,
    lights: Vec<PcLightRecord>,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            around: Around::Wall,
            size: [SIDE; 2],
            eye: [0.0; 3],
            index: 1,
            spp: 1,
            sun: 0.0,
            sky: 0.0,
            lights: Vec::new(),
        }
    }
}

struct Seen {
    colours: Vec<[f64; 3]>,
    rays: Counts,
    failure: Option<[u32; gpu::PACKED53_SAMPLE_WORDS]>,
    tally: Option<Counts>,
    steps: Vec<Step>,
}

impl Seen {
    fn mean(&self) -> [f64; 3] {
        mean(&self.colours)
    }

    fn count(&self, index: usize) -> u32 {
        self.tally.expect("a frame the reuse passes traced")[index]
    }

    fn is_dark(&self) -> bool {
        self.colours.iter().all(|colour| *colour == [0.0; 3])
    }
}

fn mean(colours: &[[f64; 3]]) -> [f64; 3] {
    let sum = colours
        .iter()
        .fold([0.0; 3], |a, b| std::array::from_fn(|c| a[c] + b[c]));
    sum.map(|v| v / colours.len() as f64)
}

struct Room {
    rig: Rig,
    camera: TestCamera,
    worlds: Vec<(Around, World)>,
    pictures: [ID3D12Resource; 3],
    tables: [ID3D12Resource; 3],
    texture: ID3D12Resource,
    records: ID3D12Resource,
    slot_meta: ID3D12Resource,
    exposure: ID3D12Resource,
    zeros: ID3D12Resource,
    stock: gpu::Pass,
    slots: Vec<Arc<Slot>>,
}

enum Tracer<'a> {
    Switches,
    Direct(&'a mut Live, Mode, bool),
    Split(&'a mut Live, SplitLists),
}

#[derive(Clone, Copy)]
enum SplitLists {
    Same,
    Separate,
    Cancel,
}

impl Room {
    fn new() -> Self {
        Self::with_indices(1, 40)
    }

    fn with_indices(triangles: u32, index_bytes: u32) -> Self {
        let mut rig = Rig::new(1);
        let camera = northward();
        let sheets = |distance: f64, from: f32| {
            let y = (GEOMETRY_DEPTH - distance) as f32;
            let corners = [
                [(-5000.0f32).max(from), y, -5000.0],
                [5000.0, y, -5000.0],
                [0.0f32.max(from), y, 5000.0],
            ];
            let front = Sheet::new(corners, true, 0x58);
            let mut back = front.clone();
            back.geometries[0][0].swap(1, 2);
            [front, back]
        };
        let worlds = [
            (Around::Wall, sheets(FAR_WALL, -5000.0)),
            (Around::HalfWall, sheets(FAR_WALL, 0.0)),
            (Around::CloseWall, sheets(0.3, -5000.0)),
        ]
        .map(|(around, sheets)| (around, rig.world(&sheets, &[])))
        .into();
        let pictures = rig.pictures(&camera, |_, _| [2.0, 2.0, 2.0, 1.0]);

        let words = |values: &[u32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let indices = words(&[1, triangles, 0, 0, 0, 0, 0, 2 << 14 | 1 << 7, 1 << 16, 2]);
        let normal = 512u32 | 1023 << 10 | 512 << 20;
        let half = 0.5f32.to_bits();
        let mut vertices = vec![0u32; 32];
        vertices[3] = 32 << 7 | 16 << 3 | 2;
        for vertex in 0..3 {
            vertices[8 + 4 * vertex..][..3].copy_from_slice(&[half, half, normal]);
        }
        let mut material = [0u32; 32];
        material[16] = 7;
        let mut record = [0u32; PT_HIT_RECORD_BYTES / 4];
        for (at, value) in [
            (3, 4),
            (4, 5),
            (6, PT_HIT_PACKED_53_TAG),
            (9, 40),
            (10, 16),
            (12, 1),
            (16, 64),
        ] {
            record[at] = value;
        }
        let raw = |bytes: u32| PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, bytes);
        let none = PtSlotMeta::invalid();
        let image = PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0);
        let metas: Vec<u32> = [none, none, none, none, raw(index_bytes), raw(128), raw(128), image]
            .iter()
            .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
            .collect();
        let tables = [indices, words(&vertices), words(&material)].map(|bytes| rig.upload(&bytes));
        let texture = rig
            .bench
            .picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![26, 204, 51, 255]);
        let device = rig.bench.host.device.clone();
        let mut room = Self {
            camera,
            worlds,
            pictures,
            tables,
            texture,
            records: rig.upload(&words(&record)),
            slot_meta: rig.upload(&words(&metas)),
            exposure: rig.upload(&words(&[1.0f32.to_bits(); 4])),
            zeros: rig.upload(&[0; 256]),
            stock: gpu::make_single_pass(&device, gpu::REAL_BOUNCE_SHADER)
                .expect("the stock bounce"),
            slots: Vec::new(),
            rig,
        };
        room.send();
        room
    }

    fn send(&mut self) {
        self.rig.develop();
        self.renew_list();
    }

    fn renew_list(&mut self) {
        let list = self.rig.bench.host.new_list().expect("a list");
        list.mark_work();
        self.rig.bench.list = list;
    }

    fn record(
        &mut self,
        look: &Look,
        tracer: Tracer<'_>,
    ) -> Result<(Arc<Slot>, *const u8, bool), Refused> {
        let host = self.rig.bench.host;
        let device = &host.device;
        let mut ring = Ring::new(Lane::Indirect, look.size, 1);
        let slot = ring.take(host).expect("a slot");
        self.slots.push(slot.clone());
        let heap =
            gpu::views(device, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).expect("a heap");
        let at = |i| gpu::handle_at(device, &heap, i);
        let formats = [
            DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ];
        let shown = self.pictures.iter().zip(formats).zip([0, 1, 2]);
        for ((picture, format), i) in
            shown.chain([((&self.texture, DXGI_FORMAT_R8G8B8A8_UNORM), 7)])
        {
            gpu::write_srv(
                device,
                picture,
                format,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                at(i),
            );
        }
        gpu::write_uav(device, slot.texture(), Lane::Indirect.format(), at(3));
        for (i, table) in self.tables.iter().enumerate() {
            buffer_view(device, table, None, at(4 + i));
        }
        let step = u64::from(unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        });
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + i as u64 * step,
        });

        let params = Params {
            gi_spp: look.spp,
            ..Params::of_profile(ProfileMode::Full)
        };
        let lens = self.camera.title_lens(look.size);
        let frame = Frame {
            to_sun: [0.0, 1.0, 0.0],
            sun_color: [look.sun; 3],
            bound: NEAR_POSITIONS,
            index: look.index,
            near_radius: 0.0,
            ..frame(Lane::Indirect, lens, look.size, &params)
        };
        let world = &self
            .worlds
            .iter()
            .find(|(around, _)| *around == look.around)
            .expect("a world")
            .1;
        let address = |buffer: &ID3D12Resource| unsafe { buffer.GetGPUVirtualAddress() };
        let mut meta = PtSceneMetaCbv {
            hit_record_count: 1,
            slot_meta_count: 8,
            material_buf_slot: 6,
            near_radius: 150.0,
            far_overlap_scale: 0.92195445,
            scene_flags: PT_SCENE_FLAG_POSITIONS_NEAR
                | PT_SCENE_FLAG_EXPOSURE_BOUND
                | PT_SCENE_FLAG_FULL_ESTIMATOR
                | PT_SCENE_FLAG_SKY_FALLBACK,
            sky_rgb: [look.sky; 3],
            supported_bins: supported_bins_all(),
            ..PtSceneMetaCbv::default()
        };
        if slot.prepare_packed53_sample(Packed53Context {
            scene: Default::default(),
            tlas: [world.near, 0],
            tlas_builds: [1, 0],
            records_gpu: address(&self.records),
            meta_gpu: address(&self.slot_meta),
            frame: look.index,
        }) {
            meta.scene_flags |= PT_SCENE_FLAG_PACKED53_SAMPLE;
        }
        let mut bindings = gpu::BindlessSceneBindings {
            pool: world.pool,
            near_positions: Some(world.instances),
            far_positions: None,
            meta_cbv: address(&self.zeros),
            hit_records: address(&self.records),
            slot_meta: address(&self.slot_meta),
            pc_lights: address(&self.zeros),
            exposure: address(&self.exposure),
            diag_uav: address(&self.zeros),
        };
        let scene = Scene {
            near: world.near,
            far: None,
        };
        let words = frame.words();
        let light_frame = PcLightFrame {
            generation: 1,
            frame: crate::frame::current(),
            camera_origin: [0.0; 3],
            records: look.lights.clone(),
        };
        let inputs = Inputs {
            slot: &slot,
            views,
            scene,
            bindings,
            meta,
            size: look.size,
            words,
            camera: Some(Camera {
                eye: look.eye,
                lens,
            }),
            sun: [frame.to_sun, frame.sun_color],
        };
        STEPS.with_borrow_mut(Vec::clear);
        let list = &self.rig.bench.list;
        unsafe { list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
        self.rig.bench.heaps.push(heap.clone());
        let split = matches!(&tracer, Tracer::Split(..));
        let reused = match tracer {
            Tracer::Switches => {
                lights::publish_pc_lights(light_frame.records, light_frame.camera_origin, 1, 0);
                trace(host, list, Mode::asked(), &inputs)
            }
            Tracer::Direct(live, mode, int64_ops) => {
                live.run(host, list, mode, int64_ops, Some(&light_frame), &inputs)?;
                true
            }
            Tracer::Split(live, lists) => {
                let key = SplitKey { viewport: 0, render_id: u64::from(look.index), size: look.size };
                let early = ProbeInputs {
                    scene, bindings, meta, size: look.size, words, camera: inputs.camera, sun: inputs.sun,
                };
                live.start_split(host, list, key, &early, [views[0], views[1]], Some(&light_frame))?;
                assert!(live.split_slot_held_for_test());
                assert!(matches!(STEPS.with_borrow(|steps| steps.last().copied()), Some(Step::Barrier)));
                assert!(!STEPS.with_borrow(|steps| steps.contains(&Step::Run(Stage::WriteGi))));
                assert_eq!(list.waits_for_builds(), [true; 2]);
                match lists {
                    SplitLists::Separate => {
                        self.send();
                        assert!(live.split_slot_held_for_test(), "first submit released the pending slot");
                        unsafe { self.rig.bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
                    }
                    SplitLists::Cancel => {
                        self.renew_list();
                        assert!(live.split_slot_held_for_test(), "the pending token lost its loan");
                        live.cancel_split_for_test();
                        assert!(!live.split_slot_held_for_test(), "a discarded gather pinned the slot");
                        return Ok((slot, std::ptr::null(), false));
                    }
                    SplitLists::Same => {}
                }
                live.record_split_write_for_test(&self.rig.bench.list, key, &slot, views, bindings.exposure);
                assert!(live.split_slot_held_for_test(), "recording WriteGi released the in-flight slot");
                true
            }
        };
        if !reused {
            let diag = slot.diag_buffers(host, false).expect("constants");
            if !look.lights.is_empty() {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        look.lights.as_ptr().cast::<u8>(),
                        size_of_val(&look.lights[..]),
                    )
                };
                let uploaded = self.rig.upload(bytes);
                bindings.pc_lights = address(&uploaded);
                meta.pc_light_count = look.lights.len() as u32;
                meta.scene_flags |= PT_SCENE_FLAG_LIGHTS_BOUND;
            }
            diag.write_meta(&meta);
            bindings.meta_cbv = diag.meta_gpu();
            bindings.diag_uav = diag.diag_gpu();
            let stock = gpu::BindlessDispatch {
                pass: &self.stock,
                slot: &slot,
                views,
                scene,
                bindings,
                diag: Some(&diag),
                size: look.size,
                words,
            };
            stock.keep(&self.rig.bench.list);
            stock.encode(&self.rig.bench.list);
        }
        if !split {
            slot.lend(&self.rig.bench.list);
        }
        let data = self
            .rig
            .bench
            .read_back(slot.texture(), Lane::Indirect.format());
        Ok((slot, data, reused))
    }

    fn see(&mut self, look: &Look, tracer: Tracer<'_>) -> Result<Seen, Refused> {
        let mut own = None;
        let separate = matches!(&tracer, Tracer::Split(_, SplitLists::Separate));
        let (slot, data, reused) = match tracer {
            Tracer::Direct(live, mode, int64_ops) => {
                let recorded = self.record(look, Tracer::Direct(live, mode, int64_ops))?;
                own = Some(live);
                recorded
            }
            Tracer::Switches => self.record(look, Tracer::Switches)?,
            Tracer::Split(live, lists) => {
                let recorded = self.record(look, Tracer::Split(live, lists))?;
                own = Some(live);
                recorded
            }
        };
        let steps = STEPS.with_borrow_mut(std::mem::take);
        assert_eq!(
            self.rig.bench.list.waits_for_builds(),
            [!separate; 2],
            "only the list recording rays waits for builds"
        );
        self.send();
        let tally = reused.then(|| match own {
            Some(live) => live.last_tally(),
            None => LIVE.lock().unwrap().last_tally(),
        });
        let texels = unhalf_all(&texels(data, Lane::Indirect.format()));
        let [width, height] = look.size.map(|n| n as usize);
        let colours = (0..height)
            .flat_map(|y| (0..width).map(move |x| 4 * (y * SIDE as usize + x)))
            .map(|at| std::array::from_fn(|c| f64::from(texels[at + c])))
            .collect();
        Ok(Seen {
            colours,
            rays: slot.counts(),
            failure: slot.packed53_sample_for_test(),
            tally,
            steps,
        })
    }

    fn look(&mut self, look: &Look) -> Seen {
        self.see(look, Tracer::Switches)
            .expect("the switches refuse nothing here")
    }

    fn stock_mean(&mut self, look: &Look, frames: u32) -> [f64; 3] {
        switch(false, false);
        let means: Vec<_> = (0..frames)
            .map(|n| {
                self.look(&Look {
                    spp: 8,
                    index: 5000 + n,
                    ..look.clone()
                })
                .mean()
            })
            .collect();
        mean(&means)
    }
}

fn switch(reservoirs: bool, cache: bool) {
    set_pt_reservoirs_enabled(reservoirs);
    set_pt_radiance_cache_enabled(cache);
}

fn on_its_own(name: &str, test: impl FnOnce()) {
    on_its_own_with(name, None, test);
}

fn on_its_own_with(name: &str, telemetry: Option<&str>, test: impl FnOnce()) {
    let vars = [
        ("LARP_RT_TELEMETRY", telemetry),
        ("LARP_PT_GI_ONLY", Some("1")),
        ("LARP_ASYNC_BLAS", Some("1")),
        ("LARP_PT_RESERVOIRS", None),
        ("LARP_PT_RADIANCE_CACHE", None),
        ("LARP_PT_REAL_BOUNCE", None),
        ("LARP_PT_UNCAPPED_LIGHTS", None),
    ];
    crate::cardmem::isolated_gpu_test_env(
        &format!("{}::{name}", module_path!()),
        None,
        &vars,
        test,
    );
}

fn stages(steps: &[Step]) -> Vec<Stage> {
    steps
        .iter()
        .filter_map(|step| match step {
            Step::Run(stage) => Some(*stage),
            Step::Barrier => None,
        })
        .collect()
}

fn assert_every_pass_is_fenced_by_barriers(steps: &[Step]) {
    assert_eq!(steps.first(), Some(&Step::Barrier));
    assert_eq!(steps.last(), Some(&Step::Barrier));
    for pair in steps.windows(2) {
        assert!(
            pair.contains(&Step::Barrier),
            "{pair:?} have no barrier between them"
        );
    }
}

fn traced_pixels(reservoirs: bool) -> usize {
    if reservoirs { PIXELS / 4 } else { PIXELS }
}

fn assert_rays_add_up(rays: &Counts, traced: usize, pixels: usize) {
    assert_eq!(
        rays[0] + rays[1] + rays[2] + rays[10] + rays[11],
        rays[6],
        "{rays:?}"
    );
    assert_eq!(rays[6] as usize, traced, "{rays:?}");
    assert_eq!([rays[7], rays[8]], [pixels as u32; 2], "{rays:?}");
    assert_eq!([rays[3], rays[9]], [0; 2], "{rays:?}");
}

fn spot(x: f32, z: f32, intensity: f32, id: u32) -> PcLightRecord {
    PcLightRecord {
        pos_radius: [x, (GEOMETRY_DEPTH - 1.0) as f32, z, 12.0],
        dir_cos_outer: [0.0, -1.0, 0.0, 0.2],
        basis_inv_width: [1.0, 0.0, 0.0, 2.0],
        rgb_intensity: [1.0, 1.0, 1.0, intensity],
        clip_plane: [0.0; 4],
        meta: [PC_LIGHT_TYPE_SPOT, 2, id, 255],
    }
}

const DISPATCHES: [usize; 6] = [
    tally::LIGHT_CELLS,
    tally::INITIAL_PATH,
    tally::TEMPORAL_GI,
    tally::SPATIAL_GI,
    tally::CACHE_RESOLVE,
    tally::WRITE_GI,
];

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn probe_resolve_split_records_matching_gpu_work_on_same_and_separate_lists() {
    on_its_own("probe_resolve_split_records_matching_gpu_work_on_same_and_separate_lists", || {
        let mut room = Room::new();
        let look = Look { sky: 1.0, ..Look::default() };
        let one = room.see(&look, Tracer::Split(&mut Live::new(), SplitLists::Same)).unwrap();
        let two = room.see(&look, Tracer::Split(&mut Live::new(), SplitLists::Separate)).unwrap();
        assert!(one.count(tally::RESERVOIR_RESET) > 0);
        assert_eq!(one.count(tally::CACHE_RESOLVE), 1);
        assert_eq!(two.count(tally::CACHE_RESOLVE), 1);
        assert_eq!(one.count(tally::WRITE_GI), 1);
        assert_eq!(two.count(tally::WRITE_GI), 1);
        assert_eq!(one.count(tally::SERIAL), one.count(tally::SPLIT_SERIAL));
        assert_eq!(two.count(tally::SERIAL), two.count(tally::SPLIT_SERIAL));
        assert_eq!(one.steps, two.steps);
        for (a, b) in one.mean().into_iter().zip(two.mean()) {
            assert!((a - b).abs() < 0.12, "same-list mean {a}, split-list mean {b}");
        }
    });
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn probe_resolve_cancelled_gather_reclaims_and_restarts_the_slot() {
    on_its_own("probe_resolve_cancelled_gather_reclaims_and_restarts_the_slot", || {
        let mut room = Room::new();
        let look = Look { sky: 1.0, ..Look::default() };
        let mut live = Live::new();
        assert!(!room.record(&look, Tracer::Split(&mut live, SplitLists::Cancel)).unwrap().2);
        assert!(!live.split_slot_held_for_test());
        let next = room.see(&look, Tracer::Split(&mut live, SplitLists::Same)).unwrap();
        assert_eq!(next.count(tally::CACHE_RESET), 1);
        assert_eq!(next.count(tally::WRITE_GI), 1);
        assert!(!live.split_slot_held_for_test());
    });
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn shortened_packed_indices_report_oob_in_every_reuse_mode() {
    on_its_own("shortened_packed_indices_report_oob_in_every_reuse_mode", || {
        let mut room = Room::with_indices(1, 8);
        for (reservoirs, cache) in [(true, false), (false, true), (true, true)] {
            switch(reservoirs, cache);
            let seen = room.look(&Look::default());
            let index_oob = seen.rays[FIRST_UNKNOWN_REASON + 3];
            assert!(index_oob > 0, "{:?}", seen.rays);
            assert_eq!(
                seen.rays[FIRST_OOB_SUBCASE..FIRST_OOB_SUBCASE + OOB_SUBCASES],
                [0, 0, 0, 0, index_oob, 0, 0, 0, 0]
            );
            assert_eq!(seen.count(tally::INITIAL_PATH), 1);
            assert_eq!(seen.count(tally::WRITE_GI), 1);
        }
    });
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn packed_triangle_failures_split_four_ways_in_the_stock_and_every_reuse_mode() {
    let name = "packed_triangle_failures_split_four_ways_in_the_stock_and_every_reuse_mode";
    on_its_own_with(name, Some("1"), || {
        let modes = [(false, false), (true, false), (false, true), (true, true)];
        for (split, (triangles, index_bytes)) in [(1, 24), (0, 40), (1, 28), (2, 32)].into_iter().enumerate() {
            let mut room = Room::with_indices(triangles, index_bytes);
            for (reservoirs, cache) in modes {
                switch(reservoirs, cache);
                let seen = room.look(&Look::default());
                assert_eq!(seen.tally.is_some(), reservoirs || cache);
                assert_rays_add_up(&seen.rays, traced_pixels(reservoirs), PIXELS);
                let failed = seen.rays[FIRST_UNKNOWN_REASON + 3];
                assert!(failed > 0, "{:?}", seen.rays);
                let mut expected = [0; OOB_SUBCASES];
                expected[1] = failed;
                expected[5 + split] = failed;
                assert_eq!(seen.rays[FIRST_OOB_SUBCASE..FIRST_OOB_SUBCASE + OOB_SUBCASES], expected);
                let sample = seen.failure.expect("the first failure");
                assert_eq!(sample[0] as usize, 5 + split);
                assert_eq!(sample[8..14], [4, PT_HIT_PACKED_53_TAG, 0, index_bytes, 1, triangles]);
            }
        }
        let mut room = Room::new();
        for (reservoirs, cache) in modes {
            switch(reservoirs, cache);
            let seen = room.look(&Look::default());
            assert_rays_add_up(&seen.rays, traced_pixels(reservoirs), PIXELS);
            assert!(seen.rays[0] > 0 && seen.failure.is_none(), "{:?}", seen.rays);
            assert_eq!(seen.rays[FIRST_OOB_SUBCASE..FIRST_OOB_SUBCASE + OOB_SUBCASES], [0; OOB_SUBCASES]);
        }
    });
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn all_six_passes_run_behind_barriers_and_keep_the_light_of_the_stock_bounce() {
    on_its_own(
        "all_six_passes_run_behind_barriers_and_keep_the_light_of_the_stock_bounce",
        || {
            use Stage::*;
            let mut room = Room::new();
            let look = Look {
                sun: 3.0,
                lights: vec![spot(0.0, 0.0, 16.0, 9), spot(6.0, 2.0, 16.0, 4)],
                ..Look::default()
            };
            let expected = room.stock_mean(&look, 6);
            switch(true, true);
            let mut means = Vec::new();
            for n in 0..12u32 {
                let seen = room.look(&Look {
                    index: 1 + n,
                    ..look.clone()
                });
                let ran = [
                    LightCells,
                    InitialPath,
                    TemporalGi,
                    SpatialGi,
                    ResolveCache,
                    WriteGi,
                ];
                let skipped = usize::from(n != 0);
                assert_eq!(
                    stages(&seen.steps),
                    [&[ClearCache][skipped..], &ran].concat(),
                    "frame {n}"
                );
                assert_every_pass_is_fenced_by_barriers(&seen.steps);
                assert_eq!(DISPATCHES.map(|pass| seen.count(pass)), [1; 6], "frame {n}");
                assert_rays_add_up(&seen.rays, PIXELS / 4, PIXELS);
                let first = u32::from(n == 0);
                assert_eq!(
                    [tally::RESERVOIR_RESET, tally::CACHE_RESET].map(|i| seen.count(i)),
                    [first; 2],
                    "frame {n}"
                );
                assert_eq!(seen.count(tally::STALE_REFUSED), 0);
                assert!(
                    seen.count(tally::CELL_LIT) > 0 && seen.count(tally::CACHE_TRAINED) > 0,
                    "frame {n}"
                );
                assert!(
                    seen.count(tally::SPATIAL_REUSED) > 0 && seen.count(tally::LIT_PIXELS) > 0,
                    "frame {n}"
                );
                if n != 0 {
                    assert!(
                        seen.count(tally::TEMPORAL_REUSED) as usize > PIXELS / 8,
                        "{:?}",
                        seen.tally
                    );
                    assert!(
                        seen.count(tally::CACHE_HIT) > 0 && seen.count(tally::LIGHT_REUSED) > 0,
                        "{:?}",
                        seen.tally
                    );
                }
                println!("frame {n}: {:?} {:?}", seen.mean(), seen.tally);
                means.push(seen.mean());
            }
            LIVE.lock().unwrap().keep_only(Mode::OFF);
            let (frames, stage_ns) = timed_stages();
            println!("{frames} timed frames, {stage_ns:?} ns");
            assert_eq!(frames, 12);
            assert!(stage_ns.iter().all(|ns| *ns > 0), "{stage_ns:?}");
            let found = mean(&means);
            println!("found {found:?}, expected {expected:?}");
            assert!(near(found, expected, 0.06), "{found:?} is not {expected:?}");
        },
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn each_switch_runs_only_its_own_passes_and_none_leaves_the_stock_bounce_alone() {
    on_its_own(
        "each_switch_runs_only_its_own_passes_and_none_leaves_the_stock_bounce_alone",
        || {
            use Stage::*;
            let mut room = Room::new();
            let look = Look {
                sun: 3.0,
                index: 7,
                ..Look::default()
            };
            let resident = || LIVE.lock().unwrap().resident_bytes();

            let stock = room.look(&look);
            assert!(stock.steps.is_empty() && stock.tally.is_none());
            assert_eq!(resident(), 0);
            assert_rays_add_up(&stock.rays, PIXELS, PIXELS);

            switch(false, true);
            let cached = room.look(&look);
            assert_eq!(
                stages(&cached.steps),
                [ClearCache, InitialPath, ResolveCache, WriteGi]
            );
            assert_eq!(
                DISPATCHES.map(|pass| cached.count(pass)),
                [0, 1, 0, 0, 1, 1]
            );
            assert_eq!(
                cached.rays[..STOCK_RAY_COUNTS],
                stock.rays[..STOCK_RAY_COUNTS]
            );
            for (pixel, (found, expected)) in cached.colours.iter().zip(&stock.colours).enumerate()
            {
                assert!(
                    near(*found, *expected, 0.02),
                    "pixel {pixel}: {found:?} is not {expected:?}"
                );
            }
            assert!(cached.mean()[1] > 0.1);
            let cache_bytes = resident();
            assert!(
                cache_bytes >= 160 << 20 && cache_bytes < 161 << 20,
                "{cache_bytes}"
            );

            switch(true, false);
            let reservoirs = room.look(&look);
            assert_eq!(
                stages(&reservoirs.steps),
                [LightCells, InitialPath, TemporalGi, SpatialGi, WriteGi]
            );
            assert_eq!(
                DISPATCHES.map(|pass| reservoirs.count(pass)),
                [1, 1, 1, 1, 0, 1]
            );
            assert_eq!(
                [tally::CACHE_HIT, tally::CACHE_MISS, tally::CACHE_TRAINED]
                    .map(|i| reservoirs.count(i)),
                [0; 3]
            );
            let reservoir_bytes = resident();
            assert!(
                reservoir_bytes >= 32 << 20 && reservoir_bytes < 33 << 20,
                "{reservoir_bytes}"
            );

            switch(true, true);
            assert_eq!(DISPATCHES.map(|pass| room.look(&look).count(pass)), [1; 6]);

            switch(false, false);
            assert_eq!(resident(), 0);
            let again = room.look(&look);
            assert!(
                again.steps.is_empty()
                    && again.colours == stock.colours
                    && again.rays == stock.rays
            );
        },
    );
}

const STOCK_RAY_COUNTS: usize = 15;

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn the_half_resolution_filter_keeps_light_off_the_other_side_of_a_depth_edge() {
    on_its_own("the_half_resolution_filter_keeps_light_off_the_other_side_of_a_depth_edge", || {
        let mut room = Room::new();
        let edge = SIDE / 2 - 1;
        let depths = [GEOMETRY_DEPTH - FAR_WALL - 2.0, GEOMETRY_DEPTH]
            .map(|z| (room.camera.depth_of(z) as f32).to_le_bytes());
        room.pictures[0] = room.rig.bench.picture(DXGI_FORMAT_R32_FLOAT, |x, _| {
            depths[usize::from(x >= edge as usize)].to_vec()
        });
        room.texture = room.rig.bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![0, 0, 0, 255]);
        room.send();
        switch(true, true);
        for index in 1..=4 {
            let seen = room.look(&Look { index, sky: 1.0, ..Look::default() });
            assert_eq!(seen.rays[6] as usize, PIXELS / 4);
            for y in 4..SIDE - 4 {
                let lit = seen.colours[(y * SIDE + edge - 1) as usize];
                let shadow = seen.colours[(y * SIDE + edge) as usize];
                assert!(lit[1] > 0.85, "frame {index}, row {y}: {lit:?}");
                assert!(shadow[1] < 0.01, "frame {index}, row {y}: {shadow:?}");
            }
        }
    });
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn the_cache_returns_the_light_that_reaches_a_hit() {
    on_its_own("the_cache_returns_the_light_that_reaches_a_hit", || {
        let mut room = Room::new();
        switch(false, true);
        let look = |index| Look {
            sky: 1.0,
            index,
            ..Look::default()
        };
        let first = room.look(&look(1));
        assert_eq!(first.count(tally::CACHE_HIT), 0);
        assert!(
            first.is_dark(),
            "a wall in front of every ray and nothing cached yet"
        );
        let mut last = first;
        for index in 2..10 {
            last = room.look(&look(index));
        }
        let lit: Vec<_> = last
            .colours
            .iter()
            .filter(|colour| **colour != [0.0; 3])
            .copied()
            .collect();
        println!(
            "{} lit pixels, {:?}, {:?}",
            lit.len(),
            mean(&lit),
            last.tally
        );
        assert!(lit.len() > PIXELS / 20);
        assert!(
            near(mean(&lit), GREEN, 0.05),
            "{:?} is not {GREEN:?}",
            mean(&lit)
        );
    });
}

struct Event {
    name: &'static str,
    before: Look,
    after: Look,
    happens: fn(&mut Room),
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn no_light_from_before_a_reset_is_ever_seen_again() {
    on_its_own("no_light_from_before_a_reset_is_ever_seen_again", || {
        let mut room = Room::new();
        let bright = Look {
            around: Around::HalfWall,
            sky: 1.0,
            ..Look::default()
        };
        let dark = Look {
            sky: 0.0,
            ..bright.clone()
        };
        let at = |look: &Look, x: f32| Look {
            eye: [x, 0.0, 0.0],
            ..look.clone()
        };
        let small = |look: &Look| Look {
            size: [SIDE / 2; 2],
            ..look.clone()
        };
        let light_up = |room: &mut Room, look: &Look| {
            for index in 0..5 {
                let seen = room.look(&Look {
                    index: 100 + index,
                    ..look.clone()
                });
                assert!(
                    seen.mean()[1] > 0.1,
                    "{:?} {:?} {:?}",
                    seen.mean(),
                    seen.rays,
                    seen.tally
                );
            }
        };

        switch(true, true);
        light_up(&mut room, &bright);
        let kept = room.look(&Look {
            index: 200,
            ..dark.clone()
        });
        assert!(
            !kept.is_dark(),
            "without a reset the light before stays in the history"
        );
        assert!(kept.count(tally::TEMPORAL_REUSED) > 0 && kept.count(tally::CACHE_HIT) > 0);

        let nothing: fn(&mut Room) = |_| ();
        let events = [
            Event {
                name: "reset",
                before: bright.clone(),
                after: dark.clone(),
                happens: |_| frontdoor::reset(),
            },
            Event {
                name: "off and on",
                before: bright.clone(),
                after: dark.clone(),
                happens: |_| {
                    switch(false, false);
                    switch(true, true);
                },
            },
            Event {
                name: "off, a stock frame, and on",
                before: bright.clone(),
                after: dark.clone(),
                happens: |room| {
                    switch(false, false);
                    assert_eq!(LIVE.lock().unwrap().resident_bytes(), 0);
                    assert!(room.look(&Look::default()).steps.is_empty());
                    switch(true, true);
                },
            },
            Event {
                name: "smaller",
                before: bright.clone(),
                after: small(&dark),
                happens: nothing,
            },
            Event {
                name: "larger",
                before: small(&bright),
                after: dark.clone(),
                happens: nothing,
            },
            Event {
                name: "cut",
                before: bright.clone(),
                after: at(&dark, 11.0),
                happens: nothing,
            },
            Event {
                name: "rebase",
                before: at(&bright, 1023.0),
                after: at(&dark, 1025.0),
                happens: nothing,
            },
            Event {
                name: "a list thrown away",
                before: at(&bright, 1025.0),
                after: at(&dark, 1025.0),
                happens: |room| {
                    let look = Look {
                        eye: [1025.0, 0.0, 0.0],
                        sky: 1.0,
                        index: 300,
                        ..Look::default()
                    };
                    room.record(&look, Tracer::Switches).expect("recorded");
                    room.renew_list();
                },
            },
        ];
        let resident = LIVE.lock().unwrap().resident_bytes();
        for Event {
            name,
            before,
            after,
            happens,
        } in events
        {
            light_up(&mut room, &before);
            happens(&mut room);
            let seen = room.look(&Look {
                index: 400,
                ..after
            });
            println!("{name}: {:?}", seen.tally);
            assert!(seen.is_dark(), "{name}: {:?}", seen.mean());
            assert_eq!(
                [tally::RESERVOIR_RESET, tally::CACHE_RESET].map(|i| seen.count(i)),
                [1; 2],
                "{name}"
            );
            assert_eq!(
                [
                    tally::TEMPORAL_REUSED,
                    tally::CACHE_HIT,
                    tally::LIGHT_REUSED
                ]
                .map(|i| seen.count(i)),
                [0; 3],
                "{name}"
            );
            assert!(LIVE.lock().unwrap().resident_bytes() <= resident, "{name}");
        }
    });
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_history_the_card_never_wrote_is_refused_on_the_card() {
    on_its_own(
        "a_history_the_card_never_wrote_is_refused_on_the_card",
        || {
            let mut room = Room::new();
            let mode = Mode {
                reservoirs: true,
                cache: true,
            };
            let mut live = Live::new();
            let look = |index, sky| Look {
                around: Around::HalfWall,
                sky,
                index,
                ..Look::default()
            };
            for index in 0..4 {
                room.see(&look(index, 1.0), Tracer::Direct(&mut live, mode, true))
                    .expect("a frame");
            }
            live.expect_unwritten_history();
            let seen = room
                .see(&look(9, 0.0), Tracer::Direct(&mut live, mode, true))
                .expect("a frame");
            assert!(seen.is_dark(), "{:?}", seen.mean());
            assert_eq!(seen.count(tally::STALE_REFUSED), 1);
            let unused = [
                tally::RESERVOIR_RESET,
                tally::CACHE_RESET,
                tally::TEMPORAL_REUSED,
                tally::CACHE_HIT,
                tally::CACHE_TRAINED,
            ];
            assert_eq!(unused.map(|i| seen.count(i)), [0; 5]);
        },
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_card_without_64_bit_operations_keeps_its_reservoirs_and_makes_no_cache() {
    on_its_own(
        "a_card_without_64_bit_operations_keeps_its_reservoirs_and_makes_no_cache",
        || {
            let mut room = Room::new();
            let look = Look {
                sun: 3.0,
                ..Look::default()
            };
            let mut live = Live::new();
            let cache = Mode {
                reservoirs: false,
                cache: true,
            };
            let refused = room
                .see(&look, Tracer::Direct(&mut live, cache, false))
                .err();
            assert_eq!(refused, Some(Refused::CacheNoInt64Ops));
            assert_eq!(live.resident_bytes(), 0);
            let both = Mode {
                reservoirs: true,
                cache: true,
            };
            let seen = room
                .see(&look, Tracer::Direct(&mut live, both, false))
                .expect("reservoirs");
            assert_eq!(DISPATCHES.map(|pass| seen.count(pass)), [1, 1, 1, 1, 0, 1]);
            assert!(live.resident_bytes() < 33 << 20);
        },
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn many_lights_keep_their_brightness_and_the_gone_ones_are_dropped() {
    on_its_own(
        "many_lights_keep_their_brightness_and_the_gone_ones_are_dropped",
        || {
            let mut room = Room::new();
            let lights: Vec<_> = (0..300u32)
                .map(|n| {
                    spot(
                        (n % 25) as f32 * 2.0 - 24.0,
                        (n / 25) as f32 * 3.0 - 18.0,
                        1.0 + (n % 7) as f32,
                        1000 - n,
                    )
                })
                .collect();
            let look = Look {
                lights,
                ..Look::default()
            };
            let expected = room.stock_mean(&look, 24);
            switch(true, false);
            let means: Vec<_> = (0..40u32)
                .map(|n| {
                    let mut look = Look {
                        index: 1 + n,
                        ..look.clone()
                    };
                    look.lights.rotate_left(n as usize % 5);
                    let seen = room.look(&look);
                    assert_eq!(seen.count(tally::LIGHT_VANISHED), 0);
                    seen.mean()
                })
                .collect();
            let found = mean(&means);
            println!("found {found:?}, expected {expected:?}");
            assert!(near(found, expected, 0.08), "{found:?} is not {expected:?}");

            let fewer = Look {
                lights: look.lights[..100].to_vec(),
                index: 90,
                ..look.clone()
            };
            let seen = room.look(&fewer);
            assert!(
                seen.count(tally::LIGHT_VANISHED) > 0 && seen.count(tally::DIRTY_CELLS) > 0,
                "{:?}",
                seen.tally
            );
            let none = Look {
                lights: Vec::new(),
                ..look
            };
            let faded = (0..40)
                .map(|n| {
                    room.look(&Look {
                        index: 100 + n,
                        ..none.clone()
                    })
                })
                .last()
                .unwrap();
            assert!(faded.mean()[1] < 0.02 * expected[1], "{:?}", faded.mean());
        },
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn a_hit_too_close_to_shift_is_rejected_and_the_light_stays_even() {
    on_its_own(
        "a_hit_too_close_to_shift_is_rejected_and_the_light_stays_even",
        || {
            let mut room = Room::new();
            let look = Look {
                around: Around::CloseWall,
                sun: 3.0,
                ..Look::default()
            };
            let expected = room.stock_mean(&look, 6);
            switch(true, false);
            let frames: Vec<_> = (0..12u32)
                .map(|n| {
                    room.look(&Look {
                        index: 1 + n,
                        eye: [0.1 * n as f32, 0.0, 0.0],
                        ..look.clone()
                    })
                })
                .collect();
            assert!(
                frames
                    .iter()
                    .map(|seen| seen.count(tally::JACOBIAN_REJECT))
                    .sum::<u32>()
                    > 0
            );
            let greens: Vec<_> = frames[4..]
                .iter()
                .flat_map(|seen| &seen.colours)
                .map(|colour| colour[1])
                .collect();
            let above = |times: f64| {
                greens
                    .iter()
                    .filter(|green| **green > times * expected[1])
                    .count() as f64
                    / greens.len() as f64
            };
            println!(
                "above 3, 12, 50 and 200 times: {:?}",
                [3.0, 12.0, 50.0, 200.0].map(above)
            );
            let found = mean(&frames.iter().map(Seen::mean).collect::<Vec<_>>());
            println!("found {found:?}, expected {expected:?}");
            assert!(near(found, expected, 0.15), "{found:?} is not {expected:?}");
            assert!(
                above(12.0) < 0.002 && above(200.0) == 0.0,
                "too many sparks: {}",
                above(12.0)
            );
        },
    );
}
