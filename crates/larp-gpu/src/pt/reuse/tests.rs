use super::*;

const BOTH: Mode = Mode {
    reservoirs: true,
    cache: true,
};
const RESERVOIRS_ONLY: Mode = Mode {
    reservoirs: true,
    cache: false,
};
const CACHE_ONLY: Mode = Mode {
    reservoirs: false,
    cache: true,
};

fn bytes(mode: Mode, size: [u32; 2]) -> u64 {
    wanted(mode, size).into_iter().map(cost).sum()
}

#[test]
fn each_switch_asks_only_for_its_own_buffers_and_fits_its_ceiling() {
    assert_eq!(wanted(Mode::OFF, [3840, 2160]), [NO_BUFFERS; 3]);
    for size in [[1919, 1079], [1920, 1080], [2560, 1440], [3840, 2160]] {
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let [w, h] = super::super::camera::trace_size(size);
        let traced = u64::from(w) * u64::from(h);
        let [reservoirs, cache, path] = wanted(BOTH, size);
        assert_eq!(
            reservoirs,
            [(traced + 1) * 32, (traced + 1) * 32, 16_777_232, 16_777_232]
        );
        assert_eq!(cache, [33_554_440, 67_108_864, 67_108_864, 0]);
        assert_eq!(path, [traced * 4, 0, 0, 0]);
        assert_eq!(
            wanted(RESERVOIRS_ONLY, size),
            [reservoirs, NO_BUFFERS, path]
        );
        assert_eq!(
            wanted(CACHE_ONLY, size),
            [NO_BUFFERS, cache, [pixels * 4, 0, 0, 0]]
        );
        assert!(
            bytes(BOTH, size) <= budget(size).bytes(),
            "{size:?}: {}",
            bytes(BOTH, size)
        );
    }
    assert_eq!(budget([2560, 1440]).bytes(), 1 << 30);
    assert_eq!(budget([1920, 1080]).bytes(), 768 << 20);
    assert!(bytes(BOTH, [7680, 4320]) <= budget([7680, 4320]).bytes());
    assert!(bytes(BOTH, [15360, 8640]) > budget([15360, 8640]).bytes());
}

#[test]
fn every_mode_runs_its_own_stages_in_order() {
    use Stage::*;
    let stages = |mode, clears| {
        STAGES
            .into_iter()
            .filter(|stage| stage.runs(mode, clears))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        stages(BOTH, false),
        [
            LightCells,
            InitialPath,
            TemporalGi,
            SpatialGi,
            ResolveCache,
            WriteGi
        ]
    );
    assert_eq!(stages(BOTH, true)[0], ClearCache);
    assert_eq!(
        stages(RESERVOIRS_ONLY, true),
        [LightCells, InitialPath, TemporalGi, SpatialGi, WriteGi]
    );
    assert_eq!(
        stages(CACHE_ONLY, false),
        [InitialPath, ResolveCache, WriteGi]
    );
}

#[test]
fn the_cache_is_refused_by_name_without_64_bit_shader_operations() {
    let refused = || REFUSED[Refused::CacheNoInt64Ops as usize].load(Relaxed);
    let before = refused();
    assert_eq!(BOTH.supported(true), Ok(BOTH));
    assert_eq!(RESERVOIRS_ONLY.supported(false), Ok(RESERVOIRS_ONLY));
    assert_eq!(refused(), before);
    assert_eq!(BOTH.supported(false), Ok(RESERVOIRS_ONLY));
    assert_eq!(CACHE_ONLY.supported(false), Err(Refused::CacheNoInt64Ops));
    assert_eq!(refused(), before + 2);
}

fn past() -> Past {
    let lens = Lens {
        rays: [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        depth: [1.0, 1.0, 0.0],
        inv_size: [1.0 / 1920.0, 1.0 / 1080.0],
        jitter: [0.0; 2],
        depth_inverted: true,
    };
    Past {
        serial: 5,
        index: 0,
        epoch: 3,
        lost: 0,
        switch: [1, 1],
        size: [1920, 1080],
        frame: 100,
        anchor: [0.0; 3],
        camera: Camera {
            eye: [10.0, 20.0, 30.0],
            lens,
        },
        sun: [[0.0, 0.0, 1.0], [2.0; 3]],
        first_cell: [0; 3],
    }
}

#[test]
fn history_survives_a_steady_frame_and_ends_for_each_reason_of_its_own() {
    let old = past();
    let next = |change: fn(&mut Past)| {
        let mut next = past();
        next.frame += 1;
        next.camera.eye[0] += 0.5;
        change(&mut next);
        [RESERVOIRS, CACHE].map(|part| Past::reset_for(Some(&old), &next, part))
    };
    assert_eq!(next(|_| ()), [None; 2]);
    assert_eq!(Past::reset_for(None, &old, CACHE), Some(Reset::First));
    let both = |why| [Some(why); 2];
    assert_eq!(next(|p| p.epoch += 1), both(Reset::Epoch));
    assert_eq!(next(|p| p.lost += 1), both(Reset::Lost));
    assert_eq!(next(|p| p.size = [1080, 1920]), both(Reset::Resized));
    assert_eq!(next(|p| p.anchor[1] = 256.0), both(Reset::Rebased));
    assert_eq!(next(|p| p.frame += 60), both(Reset::Stalled));
    assert_eq!(next(|p| p.camera.eye[2] += 11.0), both(Reset::Cut));
    assert_eq!(next(|p| p.camera.eye[2] = f32::NAN), both(Reset::Cut));
    assert_eq!(
        next(|p| p.camera.lens.rays[2] = [0.0, -1.0, 0.0]),
        both(Reset::Cut)
    );
    assert_eq!(
        next(|p| p.switch[RESERVOIRS] = 3),
        [Some(Reset::Switched), None]
    );
    assert_eq!(next(|p| p.switch[CACHE] = 3), [None, Some(Reset::Switched)]);
    assert_eq!(next(|p| p.sun[1] = [0.5; 3]), [Some(Reset::Relit), None]);
    assert_eq!(
        next(|p| p.sun[0] = [0.0, 1.0, 0.0]),
        [Some(Reset::Relit), None]
    );
    assert_eq!(next(|p| p.sun[1] = [1.9; 3]), [None; 2]);
}

#[test]
fn the_anchor_moves_only_when_the_eye_is_far_from_it() {
    let start = anchor_for(None, [1000.0, -10.0, 5.0]);
    assert_eq!(start, [768.0, -256.0, 0.0]);
    assert_eq!(anchor_for(Some(start), [1700.0, 700.0, 900.0]), start);
    assert_eq!(
        anchor_for(Some(start), [1792.0, -10.0, 5.0]),
        [1792.0, -256.0, 0.0]
    );
    assert_eq!(first_cell([4.0, -4.0, 80.0]), [-32, -33, 2]);
}

fn light(id: u32, x: f32, intensity: f32) -> PcLightRecord {
    PcLightRecord {
        pos_radius: [x, 0.0, 0.0, 10.0],
        rgb_intensity: [1.0, 1.0, 1.0, intensity],
        meta: [2, 0, id, 255],
        ..Default::default()
    }
}

#[test]
fn lights_are_followed_by_id_through_reordering_and_the_gone_ones_are_named() {
    let mut book = LightBook::default();
    let first = [
        light(70, 0.0, 1.0),
        light(10, 50.0, 1.0),
        light(40, 100.0, 1.0),
        light(90, 150.0, 1.0),
    ];
    book.follow(&first, [0.0; 3], true);
    assert_eq!(book.is_new, [true; 4]);
    assert!(book.remap.is_empty());

    let second = [
        light(90, 150.0, 1.0),
        light(40, 101.0, 1.0),
        light(20, 7.0, 1.0),
        light(10, 90.0, 1.0),
    ];
    book.follow(&second, [0.0; 3], true);
    assert_eq!(book.remap, [GONE, GONE, 1, 0]);
    assert_eq!(book.is_new, [false, false, true, true]);
    let mut disturbed: Vec<_> = book
        .listed_disturbed()
        .iter()
        .map(|sphere| sphere[0])
        .collect();
    disturbed.sort_by(f32::total_cmp);
    assert_eq!(disturbed, [0.0, 7.0, 50.0, 90.0, 100.0, 101.0]);

    book.follow(&second, [0.0; 3], true);
    assert_eq!(book.remap, [0, 1, 2, 3]);
    assert!(book.listed_disturbed().is_empty() && !book.all_disturbed());

    let dimmed = second.map(|mut l| {
        l.rgb_intensity[3] *= 0.5;
        l
    });
    book.follow(&dimmed, [0.0; 3], true);
    assert_eq!(book.is_new, [false; 4]);
    assert_eq!(book.listed_disturbed().len(), 8);

    book.follow(&dimmed, [0.0; 3], false);
    assert_eq!(book.is_new, [true; 4]);
    assert!(book.remap.is_empty() && book.listed_disturbed().is_empty());
}

#[test]
fn twin_ids_stay_paired_and_too_many_changes_disturb_everything() {
    let mut book = LightBook::default();
    let twins = [light(5, 0.0, 1.0), light(5, 9.0, 1.0)];
    book.follow(&twins, [0.0; 3], true);
    book.follow(&twins, [0.0; 3], true);
    assert_eq!(book.remap, [0, 1]);
    assert_eq!(book.is_new, [false; 2]);

    let crowd: Vec<_> = (0..1000).map(|n| light(100 + n, n as f32, 1.0)).collect();
    book.follow(&crowd, [0.0; 3], true);
    assert!(book.all_disturbed() && book.listed_disturbed().is_empty());
    assert!(book.disturbed.len() <= MOST_DISTURBED + 2);
}
