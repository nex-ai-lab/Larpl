mod bounce;
mod live_inputs;
mod sun_retail;

use super::Lane;
use super::camera::{
    ALBEDO_BOUND, BOUNCE_SUN, DEPTH_INVERTED, FAR_BOUND, Frame, IC_BOUND, Lens, Matrices,
    AO_HISTORY_SHIFT, AO_SR_HISTORY, BLOCK_OFFSETS, NearSphere, STOCK_HITS, Shifts,
    TITLE_VIEW_BYTES, WORDS, block_offset, cone_height, trace_size,
};
use super::config::{Mode, Override, POLL_FRAMES, Params, ProfileMode, Watched, opted_in};
use super::gpu::{self, Dispatch, Passes, Ring, Scene, Slot, Source};
use super::scene::{PT_SLOT_KIND_TEX2D, PtSlotMeta};
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;
const BRIGHTEST_SUN: f32 = 65504.0;
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TitleSun {
    pub(crate) rgb: [f32; 3],
    pub(crate) scale: f32,
    pub(crate) gate: u32,
    pub(crate) cloud_share: f32,
    pub(crate) cloud_visibility: f32,
}

impl TitleSun {
    pub(crate) fn color(&self) -> [f32; 3] {
        self.unclamped_color()
            .map(|value| value.clamp(0.0, BRIGHTEST_SUN))
    }

    fn unclamped_color(&self) -> [f32; 3] {
        let through = 1.0 - self.cloud_share * (1.0 - self.cloud_visibility);
        let color = self.rgb.map(|value| value * self.scale);
        let readable = through.is_finite() && color.iter().all(|value| value.is_finite());
        if !readable {
            return [0.0; 3];
        }
        color.map(|value| value * through.clamp(0.0, 1.0))
    }
}

fn no_env(_: &str) -> Option<String> {
    None
}

struct Settings(PathBuf);

impl Settings {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("pt-lite-{}-{name}.ini", std::process::id()));
        let _ = std::fs::remove_file(&path);
        Self(path)
    }

    fn write(&self, text: &str, at: u64) {
        std::fs::write(&self.0, text).unwrap();
        let file = std::fs::File::options().write(true).open(&self.0).unwrap();
        file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000 + at))
            .unwrap();
    }
}

impl Drop for Settings {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn only_an_exact_one_opts_in() {
    let on = |value: Option<&str>| opted_in(value.map(OsStr::new));
    assert!(on(Some("1")));
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("true"),
        Some("on"),
        Some(" 1"),
        Some("1 "),
        Some("01"),
    ] {
        assert!(!on(off), "{off:?}");
    }
}

#[test]
fn a_file_sets_every_parameter() {
    let text = "\u{feff}# showcase\n[pt]\nmode = \"Sweep\"\nENABLE_SUN = on\nsun_spp=9 ; note\nsun_radius_deg = 1.5\n\
                sun_override = zero\nenable_gi = 0\ngi_spp = 2\ngi_radius = 8\ngi_strength = 0.25\n\
                gi_override = ONE\ncontact_mask = 0x58\ngi_bounce_strength = 1.25\ngi_bounce_albedo = 0.5\n\
                gi_bounce_radius = 5\nbounce_sun = off\n\
                enable_guide_fill = no\nguide_roughness = 0.5\nsplit_x = 0.125\n\
                rtao_radius = 1.6\nrtao_strength = 0.75\nao_receiver_begin = 50\nao_receiver_end = 80\n";
    assert_eq!(
        Params::default().with_file(text),
        Ok(Params {
            mode: Mode::Sweep,
            enable_sun: true,
            sun_spp: 9,
            sun_radius_deg: 1.5,
            sun_override: Override::Zero,
            enable_gi: false,
            gi_spp: 2,
            gi_radius: 8.0,
            gi_strength: 0.25,
            gi_override: Override::One,
            contact_mask: 0x58,
            gi_bounce_strength: 1.25,
            gi_bounce_albedo: 0.5,
            gi_bounce_radius: 5.0,
            bounce_sun: false,
            enable_guide_fill: false,
            guide_roughness: 0.5,
            split_x: 0.125,
            rtao_radius: 1.6,
            rtao_strength: 0.75,
            ao_receiver_begin: 50.0,
            ao_receiver_end: 80.0,
        })
    );
}

#[test]
fn the_defaults_are_the_shipped_settings() {
    assert_eq!(
        Params::default(),
        Params {
            mode: Mode::Final,
            enable_sun: false,
            sun_spp: 2,
            sun_radius_deg: 0.27,
            sun_override: Override::None,
            enable_gi: true,
            gi_spp: 2,
            gi_radius: 1.75,
            gi_strength: 0.42,
            gi_override: Override::None,
            contact_mask: 0xDA,
            gi_bounce_strength: 0.0,
            gi_bounce_albedo: 0.3,
            gi_bounce_radius: 8.0,
            bounce_sun: true,
            enable_guide_fill: true,
            guide_roughness: 0.25,
            split_x: 0.5,
            rtao_radius: 1.5,
            rtao_strength: 0.70,
            ao_receiver_begin: 60.0,
            ao_receiver_end: 90.0,
        }
    );
}

#[test]
fn every_number_is_clamped_to_its_range() {
    let ranges: [(&str, fn(&Params) -> f32, f32, f32); 14] = [
        ("sun_spp", |p| p.sun_spp as f32, 1.0, 16.0),
        ("sun_radius_deg", |p| p.sun_radius_deg, 0.05, 3.0),
        ("gi_spp", |p| p.gi_spp as f32, 1.0, 8.0),
        ("gi_radius", |p| p.gi_radius, 0.25, 12.0),
        ("gi_strength", |p| p.gi_strength, 0.0, 1.0),
        ("gi_bounce_strength", |p| p.gi_bounce_strength, 0.0, 4.0),
        ("gi_bounce_albedo", |p| p.gi_bounce_albedo, 0.0, 1.0),
        ("gi_bounce_radius", |p| p.gi_bounce_radius, 0.5, 32.0),
        ("guide_roughness", |p| p.guide_roughness, 0.0, 1.0),
        ("split_x", |p| p.split_x, 0.0, 1.0),
        ("rtao_radius", |p| p.rtao_radius, 0.25, 12.0),
        ("rtao_strength", |p| p.rtao_strength, 0.0, 1.0),
        ("ao_receiver_begin", |p| p.ao_receiver_begin, 0.0, 4096.0),
        ("ao_receiver_end", |p| p.ao_receiver_end, 1.0, 4096.0),
    ];
    for (key, read, least, most) in ranges {
        let set = |value: &str| {
            Params::default()
                .with_file(&format!("{key} = {value}"))
                .unwrap()
        };
        assert_eq!(read(&set("0")), least, "{key}");
        assert_eq!(read(&set("10000")), most, "{key}");
    }
}

#[test]
fn values_that_are_not_usable_are_refused() {
    for text in [
        "contact_mask = 0",
        "contact_mask = 0x100",
        "contact_mask = 0xzz",
        "gi_strength = nan",
        "gi_radius = inf",
        "sun_spp = -1",
        "gi_spp = 1.5",
        "mode = best",
        "enable_gi = 2",
        "sun_override = half",
        "x = 1",
        "mode",
    ] {
        assert!(Params::default().with_file(text).is_err(), "{text}");
    }
}

#[test]
fn every_named_environment_value_reaches_its_parameter() {
    let env = |name: &str| {
        let value = match name {
            "LARP_PT_MODE" => "split",
            "LARP_PT_SUN_SPP" => "3",
            "LARP_PT_GI_SPP" => "5",
            "LARP_PT_SUN_RADIUS" => "0.5",
            "LARP_PT_ENABLE_SUN" => "1",
            "LARP_PT_GI_BOUNCE_STRENGTH" => "0.75",
            "LARP_PT_GI_BOUNCE_ALBEDO" => "0.125",
            "LARP_PT_GI_BOUNCE_RADIUS" => "6",
            "LARP_PT_BOUNCE_SUN" => "0",
            "LARP_PT_GUIDE_ROUGHNESS" => "0.5",
            "LARP_PT_GI_STRENGTH" => "0.5",
            "LARP_PT_CONTACT_MASK" => "88",
            _ => return None,
        };
        Some(value.to_owned())
    };
    let expected = Params {
        mode: Mode::Split,
        sun_spp: 3,
        gi_spp: 5,
        sun_radius_deg: 0.5,
        enable_sun: true,
        gi_strength: 0.5,
        contact_mask: 0x58,
        gi_bounce_strength: 0.75,
        gi_bounce_albedo: 0.125,
        gi_bounce_radius: 6.0,
        bounce_sun: false,
        guide_roughness: 0.5,
        ..Params::default()
    };
    assert_eq!(Params::default().with_env(env), expected);
}

#[test]
fn the_file_wins_over_the_environment_at_boot_and_after_every_edit() {
    let settings = Settings::new("boot");
    settings.write("mode = split\ngi_radius = 2\nenable_sun = 0", 0);
    let env = |name: &str| match name {
        "LARP_PT_MODE" => Some("sweep".to_owned()),
        "LARP_PT_ENABLE_SUN" => Some("1".to_owned()),
        "LARP_PT_SUN_SPP" => Some("99".to_owned()),
        "LARP_PT_GI_STRENGTH" => Some("strong".to_owned()),
        _ => None,
    };
    let environment = Params {
        mode: Mode::Sweep,
        enable_sun: true,
        sun_spp: 16,
        ..Params::default()
    };
    let mut watched = Watched::boot(Some(settings.0.clone()), env, 0);
    let booted = Params {
        mode: Mode::Split,
        gi_radius: 2.0,
        enable_sun: false,
        ..environment
    };
    assert_eq!(watched.poll(0, ProfileMode::Lite), booted);
    settings.write("sun_spp = 3", 10);
    assert_eq!(watched.poll(POLL_FRAMES - 1, ProfileMode::Lite), booted);
    assert_eq!(
        watched.poll(POLL_FRAMES, ProfileMode::Lite),
        Params {
            sun_spp: 3,
            ..environment
        }
    );
    settings.write("", 20);
    assert_eq!(watched.poll(2 * POLL_FRAMES, ProfileMode::Lite), environment);
}

#[test]
fn an_edit_is_seen_only_at_the_next_poll_and_bad_or_missing_files_keep_the_last_settings() {
    let settings = Settings::new("reload");
    let mut watched = Watched::boot(Some(settings.0.clone()), no_env, 100);
    assert_eq!(watched.poll(100, ProfileMode::Lite), Params::default());

    settings.write("gi_strength = 1", 0);
    assert_eq!(watched.poll(100 + POLL_FRAMES - 1, ProfileMode::Lite), Params::default());
    let first = Params {
        gi_strength: 1.0,
        ..Params::default()
    };
    assert_eq!(watched.poll(100 + POLL_FRAMES, ProfileMode::Lite), first);

    settings.write("gi_strength = lots", 1);
    assert_eq!(watched.poll(200, ProfileMode::Lite), first);
    std::fs::remove_file(&settings.0).unwrap();
    assert_eq!(watched.poll(300, ProfileMode::Lite), first);

    settings.write("gi_strength = 0.5\ngi_bounce_strength = 1", 2);
    assert_eq!(
        watched.poll(500, ProfileMode::Lite),
        Params {
            gi_strength: 0.5,
            gi_bounce_strength: 1.0,
            ..Params::default()
        }
    );
    settings.write("gi_strength = 0.5", 3);
    assert_eq!(
        watched.poll(600, ProfileMode::Lite),
        Params {
            gi_strength: 0.5,
            ..Params::default()
        }
    );
}

#[test]
fn an_explicit_lever_outranks_the_profile_in_both_modes() {
    let settings = Settings::new("levers");
    let env = |name: &str| match name {
        "LARP_PT_ENABLE_SUN" => Some("0".to_owned()),
        "LARP_PT_GI_SPP" => Some("7".to_owned()),
        _ => None,
    };
    let mut watched = Watched::boot(Some(settings.0.clone()), env, 0);
    let full = watched.poll(0, ProfileMode::Full);
    assert!(!full.enable_sun, "the environment turned the sun lane off");
    assert_eq!(full.gi_bounce_strength, 0.75, "the profile fills in what nothing named");
    assert_eq!(full.gi_spp, 7);
    let lite = watched.poll(0, ProfileMode::Lite);
    assert!(!lite.enable_sun);
    assert_eq!(lite.gi_bounce_strength, 0.0);

    settings.write("gi_bounce_strength = 1.5\nenable_guide_fill = 0", 0);
    for mode in [ProfileMode::Lite, ProfileMode::Full] {
        let now = watched.poll(POLL_FRAMES * (1 + mode as u64), mode);
        assert_eq!(now.gi_bounce_strength, 1.5, "{mode:?}");
        assert!(!now.enable_guide_fill && now.enable_gi, "{mode:?}");
    }
    let off = watched.poll(POLL_FRAMES * 4, ProfileMode::Off);
    assert!(!off.enable_gi && !off.enable_sun && !off.enable_guide_fill && !off.bounces());
}

#[test]
fn a_value_the_startup_took_from_the_profile_does_not_hold_a_live_switch() {
    use super::config::current_for_mode;
    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::a_value_the_startup_took_from_the_profile_does_not_hold_a_live_switch"
        ),
        None,
        &[
            ("LARP_PT_LITE", Some("1")),
            ("LARP_PT_ENABLE_SUN", Some("0")),
            ("LARP_PT_GI_BOUNCE_STRENGTH", Some("0.5")),
        ],
        || {
            super::note_profile_var("LARP_PT_ENABLE_SUN");
            let full = current_for_mode(0, 2);
            assert!(full.enable_sun, "the saved Lite profile's sun value is replaced");
            assert_eq!(full.gi_bounce_strength, 0.5, "the explicit value is kept");
            assert!(!current_for_mode(0, 1).enable_sun);
        },
    );
}

#[test]
fn the_divider_is_off_in_final_follows_the_split_and_sweeps_inside_the_picture() {
    let split = Params {
        mode: Mode::Split,
        split_x: 0.25,
        ..Params::default()
    };
    assert_eq!(
        Params {
            mode: Mode::Final,
            ..split
        }
        .divider(3.0, 1920),
        0.0
    );
    assert_eq!(split.divider(0.0, 1920), 480.0);
    assert_eq!(split.divider(7.0, 1920), 480.0);
    let sweep = Params {
        mode: Mode::Sweep,
        ..split
    };
    let at: Vec<f32> = (0..1100)
        .map(|i| sweep.divider(i as f32 * 0.01, 1000))
        .collect();
    assert_eq!(at[0], 500.0);
    let (least, most) = at
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, m), &v| (l.min(v), m.max(v)));
    assert!(
        (least - 50.0).abs() < 0.1 && (most - 950.0).abs() < 0.1,
        "{least} {most}"
    );
}

const NOON: TitleSun = TitleSun {
    rgb: [2.0, 1.5, 1.0],
    scale: 4.0,
    gate: 1,
    cloud_share: 0.5,
    cloud_visibility: 0.25,
};

#[test]
fn the_sun_light_is_the_title_colour_at_its_scale_through_the_clouds() {
    assert_eq!(NOON.color(), [5.0, 3.75, 2.5]);
    let clear = TitleSun {
        cloud_share: 0.0,
        cloud_visibility: 1.0,
        ..NOON
    };
    assert_eq!(clear.color(), [8.0, 6.0, 4.0]);
    assert_eq!(
        TitleSun {
            cloud_share: 9.0,
            ..NOON
        }
        .color(),
        [0.0; 3]
    );
    assert_eq!(
        TitleSun {
            cloud_visibility: 9.0,
            ..NOON
        }
        .color(),
        clear.color()
    );
    assert_eq!(
        TitleSun {
            rgb: [-1.0, 0.5, 1e9],
            ..clear
        }
        .color(),
        [0.0, 2.0, 65504.0]
    );
}

#[test]
fn a_reading_that_is_not_finite_gives_no_sun_light_while_gate_zero_keeps_daylight() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for title in [
            TitleSun {
                rgb: [bad, 1.0, 1.0],
                ..NOON
            },
            TitleSun {
                rgb: [1.0, 1.0, bad],
                ..NOON
            },
            TitleSun { scale: bad, ..NOON },
            TitleSun {
                cloud_share: bad,
                ..NOON
            },
            TitleSun {
                cloud_visibility: bad,
                ..NOON
            },
        ] {
            assert_eq!(title.color(), [0.0; 3], "{title:?}");
        }
    }
    assert_eq!(TitleSun { gate: 0, ..NOON }.color(), NOON.color());
    assert_eq!(
        TitleSun {
            rgb: [f32::MAX; 3],
            ..NOON
        }
        .color(),
        [0.0; 3]
    );
}

#[derive(Clone, Copy)]
struct TestCamera {
    axes: [[f64; 3]; 3],
    eye: [f64; 3],
    planes: [f32; 2],
    fov_degrees: f64,
    aspect: f64,
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    v.map(|x| x / dot(v, v).sqrt())
}

impl TestCamera {
    fn looking(forward: [f64; 3], planes: [f32; 2], fov_degrees: f64, aspect: f64) -> Self {
        let forward = unit(forward);
        let right = unit(cross(forward, [0.0, 0.0, 1.0]));
        Self {
            axes: [right, cross(right, forward), forward],
            eye: [0.0; 3],
            planes,
            fov_degrees,
            aspect,
        }
    }

    fn scales(&self) -> [f64; 3] {
        let up = (self.fov_degrees.to_radians() * 0.5).tan();
        [up * self.aspect, up, 1.0]
    }

    fn depth_of(&self, distance: f64) -> f64 {
        let [near, far] = self.planes.map(f64::from);
        near * (far / distance - 1.0) / (far - near)
    }

    fn matrices(&self) -> Matrices {
        let mut to_view = [[0.0; 4]; 4];
        for (c, axis) in self.axes.iter().enumerate() {
            for r in 0..3 {
                to_view[r][c] = axis[r];
            }
            to_view[3][c] = -dot(self.eye, *axis);
        }
        to_view[3][3] = 1.0;
        let [near, far] = self.planes.map(f64::from);
        let [across, up, _] = self.scales().map(f64::recip);
        let to_clip = [
            [across, 0.0, 0.0, 0.0],
            [0.0, up, 0.0, 0.0],
            [0.0, 0.0, -near / (far - near), 1.0],
            [0.0, 0.0, near * far / (far - near), 0.0],
        ];
        [to_view, to_clip].map(|m| m.map(|row| row.map(|v| v as f32)))
    }

    fn project(&self, world: [f64; 3]) -> ([f64; 2], f64) {
        let from_eye = [0, 1, 2].map(|i| world[i] - self.eye[i]);
        let [x, y, z] = self.axes.map(|axis| dot(from_eye, axis));
        let [across, up, _] = self.scales();
        (
            [(x / (z * across) + 1.0) * 0.5, (1.0 - y / (z * up)) * 0.5],
            self.depth_of(z),
        )
    }

    fn title_view(&self, size: [u32; 2]) -> [u8; TITLE_VIEW_BYTES] {
        let mut bytes = [0u8; TITLE_VIEW_BYTES];
        let mut put = |at: usize, value: f64| {
            bytes[at..at + 4].copy_from_slice(&(value as f32).to_le_bytes())
        };
        for (row, (axis, scale)) in self.axes.iter().zip(self.scales()).enumerate() {
            for (i, v) in axis.iter().enumerate() {
                put(0x10 + row * 4 + i * 0x0c, v * scale);
            }
        }
        put(0x34, f64::from(self.planes[0]));
        put(0x38, f64::from(self.planes[1]));
        put(0x4c, f64::from(size[0]).recip());
        put(0x50, f64::from(size[1]).recip());
        bytes
    }

    fn title_lens(&self, size: [u32; 2]) -> Lens {
        Lens::of_title(&self.title_view(size)).expect("usable constants")
    }
}

fn turned_camera(yaw: f64, pitch: f64, eye: [f64; 3]) -> TestCamera {
    let ((sy, cy), (sp, cp)) = (yaw.sin_cos(), pitch.sin_cos());
    TestCamera {
        eye,
        ..TestCamera::looking([-sy * cp, cy * cp, sp], [0.1, 8000.0], 55.0, 1.5)
    }
}

const RENDER: [u32; 2] = [1536, 1024];

fn frame<'a>(lane: Lane, lens: Lens, size: [u32; 2], params: &'a Params) -> Frame<'a> {
    Frame {
        lane,
        lens,
        size,
        to_sun: [0.0, -1.0, 0.0],
        sun_color: [0.0; 3],
        bound: 0,
        index: 77,
        seconds: 0.0,
        params,
        shifts: Shifts::default(),
        near_radius: 150.0,
        eye: None,
        standalone: None,
    }
}

struct Shader([u32; WORDS]);

impl Shader {
    fn f(&self, at: usize) -> f64 {
        f64::from(f32::from_bits(self.0[at]))
    }

    fn position(&self, pixel: [f64; 2], depth: f64) -> [f64; 3] {
        let uv = [0, 1].map(|i| (pixel[i] - self.f(14 + i)) * self.f(12 + i));
        let z = self.f(3) / (self.f(7) * depth + self.f(11));
        [0, 1, 2].map(|i| {
            z * (self.f(i) * (2.0 * uv[0] - 1.0)
                + self.f(4 + i) * (1.0 - 2.0 * uv[1])
                + self.f(8 + i))
        })
    }
}

#[test]
fn both_lenses_rebuild_the_positions_the_camera_projected() {
    let camera = turned_camera(0.6, -0.2, [1500.25, -820.5, 31.75]);
    let jitter = [0.375, -0.25];
    let title = camera.title_lens(RENDER);
    let upscale = Lens::of_matrices(&camera.matrices(), RENDER, jitter, true).expect("a camera");
    let (eye, axes) = (camera.eye, camera.axes);
    let params = Params::default();
    for (lens, jitter) in [(title, [0.0; 2]), (upscale, jitter)] {
        assert_eq!(lens.width(), RENDER[0]);
        let shader = Shader(frame(Lane::Sun, lens, RENDER, &params).words());
        for distance in [2.0, 25.0, 400.0] {
            for (x, y) in [(0.0, 0.0), (-0.3, 0.2), (0.35, -0.25)] {
                let world: [f64; 3] = [0, 1, 2]
                    .map(|i| eye[i] + distance * (axes[2][i] + x * axes[0][i] + y * axes[1][i]));
                let (uv, depth) = camera.project(world);
                let pixel = [0, 1].map(|i| uv[i] * f64::from(RENDER[i]) + f64::from(jitter[i]));
                let position = shader.position(pixel, depth);
                for i in 0..3 {
                    assert!(
                        (position[i] - (world[i] - eye[i])).abs() < 2e-4 * distance,
                        "{position:?} {world:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn title_constants_that_are_not_a_camera_are_refused() {
    let camera = turned_camera(0.6, -0.2, [0.0; 3]);
    let good = camera.title_view(RENDER);
    assert!(Lens::of_title(&good).is_some());
    assert!(Lens::of_title(&[0; TITLE_VIEW_BYTES]).is_none());
    for (at, value) in [
        (0x10, f32::NAN),
        (0x34, 0.0),
        (0x34, -0.1),
        (0x38, camera.planes[0]),
        (0x4c, 0.0),
        (0x50, 1.0),
    ] {
        let mut bad = good;
        bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
        assert!(Lens::of_title(&bad).is_none(), "{at:#x} {value}");
    }
}

#[test]
fn packed_words_carry_the_frame_settings_at_the_shader_offsets() {
    let camera = turned_camera(0.0, 0.0, [0.0; 3]);
    let lens = Lens::of_matrices(&camera.matrices(), RENDER, [0.25, 0.5], true).expect("a camera");
    let shifts = Shifts {
        constants: 16,
        harmonics: 28,
        exposure: 672,
        sun_light: 48,
        sun_scale: 80,
        sun_clouds: 112,
    };
    let params = Params {
        mode: Mode::Split,
        sun_override: Override::One,
        gi_override: Override::Zero,
        gi_bounce_strength: 1.5,
        ..Params::default()
    };
    for (lane, spp) in [(Lane::Sun, 2), (Lane::Indirect, 2), (Lane::Guide, 1)] {
        for bound in [
            0,
            FAR_BOUND,
            STOCK_HITS | IC_BOUND | ALBEDO_BOUND | BOUNCE_SUN,
        ] {
            let words = Frame {
                bound,
                shifts,
                sun_color: [1.5, 2.5, 3.5],
                ..frame(lane, lens, RENDER, &params)
            }
            .words();
            let floats = |at: std::ops::Range<usize>| {
                words[at]
                    .iter()
                    .map(|&w| f32::from_bits(w))
                    .collect::<Vec<_>>()
            };
            assert_eq!(floats(12..16), [1.0 / 1536.0, 1.0 / 1024.0, 0.25, 0.5]);
            assert_eq!(floats(16..20), [0.0, -1.0, 0.0, cone_height(0.27)]);
            assert_eq!(
                &words[20..25],
                &[1536, 1024, 77, DEPTH_INVERTED | bound, spp]
            );
            assert_eq!(floats(25..28), [768.0, 1.75, 0.42]);
            assert_eq!(&words[28..30], &[2, 1]);
            assert_eq!(floats(30..32), [0.25, 1.5]);
            assert_eq!(&words[32..35], &[16, 28, 672]);
            assert_eq!(floats(35..40), [0.3, 1.5, 2.5, 3.5, 8.0]);
            assert_eq!(&words[40..48], &[48, 80, 112, 0, 130.0f32.to_bits(), 150.0f32.to_bits(), 0, 0]);
            assert_eq!(&words[48..], &[0; 8]);
        }
    }
}

#[test]
fn the_cone_height_keeps_the_precision_of_a_small_sun() {
    for degrees in [0.05f32, 0.27, 3.0] {
        let exact = 1.0 - f64::from(degrees).to_radians().cos();
        assert!(
            (f64::from(cone_height(degrees)) / exact - 1.0).abs() < 1e-6,
            "{degrees}"
        );
    }
}

#[test]
fn unknown_guide_formats_get_no_view() {
    assert_eq!(
        gpu::guide_view(DXGI_FORMAT_R16G16B16A16_FLOAT),
        Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
    );
    assert_eq!(
        gpu::guide_view(DXGI_FORMAT_R16_FLOAT),
        Some(DXGI_FORMAT_R16_FLOAT)
    );
    assert_eq!(gpu::guide_view(DXGI_FORMAT_R8G8B8A8_TYPELESS), None);
    assert_eq!(gpu::guide_view(DXGI_FORMAT_UNKNOWN), None);
}

const SIDE: u32 = 64;
const PIXELS: usize = (SIDE * SIDE) as usize;
const SKY_ROWS: usize = 8;
const WALL: f32 = 10.0;
const BLOCKERS: f32 = 9.0;
const TITLE_PLANES: [f32; 2] = [0.1, 1000.0];
const SUN_INSTANCE: u32 = 0xA0;
const BOUNCE_INSTANCE: u32 = 0x5D;

fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 112;
    if exponent <= 0 {
        return sign;
    }
    sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

fn unhalf(half: u16) -> f32 {
    let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (i32::from((half >> 10) & 0x1f), f32::from(half & 0x3ff));
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}

fn halves(values: [f32; 4]) -> Vec<u8> {
    values.iter().flat_map(|&v| half(v).to_le_bytes()).collect()
}

fn unhalf_all(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| unhalf(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

fn shared_exponent(mantissas: [u32; 3], exponent: u32) -> [u8; 4] {
    (mantissas[0] | mantissas[1] << 9 | mantissas[2] << 18 | exponent << 27).to_le_bytes()
}

fn from_shared_exponent(bytes: &[u8]) -> [f32; 4] {
    let bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let scale = 2f32.powi((bits >> 27) as i32 - 24);
    let part = |shift: u32| (bits >> shift & 0x1ff) as f32 * scale;
    [part(0), part(9), part(18), 1.0]
}

fn texel_bytes(format: DXGI_FORMAT) -> usize {
    match format {
        DXGI_FORMAT_R16G16B16A16_FLOAT => 8,
        DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_R8G8_UINT => 2,
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_R8_UINT => 1,
        _ => 4,
    }
}

fn footprint(format: DXGI_FORMAT) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    footprint_of([SIDE; 2], format)
}

fn footprint_of(
    [width, height]: [u32; 2],
    format: DXGI_FORMAT,
) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: format,
            Width: width,
            Height: height,
            Depth: 1,
            RowPitch: (width * texel_bytes(format) as u32).next_multiple_of(256),
        },
    }
}

fn texels(data: *const u8, format: DXGI_FORMAT) -> Vec<u8> {
    let pitch = footprint(format).Footprint.RowPitch as usize;
    let row = SIDE as usize * texel_bytes(format);
    (0..SIDE as usize)
        .flat_map(|y| unsafe { std::slice::from_raw_parts(data.add(y * pitch), row) }.to_vec())
        .collect()
}

type Triangle = [[f32; 3]; 3];
type Pose = [[f32; 4]; 3];

const UPRIGHT: Pose = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

#[derive(Clone)]
struct Sheet {
    geometries: Vec<Vec<Triangle>>,
    pose: Pose,
    opaque: bool,
    mask: u32,
    contribution: u32,
}

impl Sheet {
    fn new(corners: Triangle, opaque: bool, mask: u32) -> Self {
        Self::facing(corners, mask != SUN_INSTANCE, opaque, mask)
    }

    fn facing(corners: Triangle, front_to_the_wall: bool, opaque: bool, mask: u32) -> Self {
        let [a, b, c] = corners;
        let front = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]) > 0.0;
        let corners = if front == front_to_the_wall {
            corners
        } else {
            [a, c, b]
        };
        Self {
            geometries: vec![vec![corners]],
            pose: UPRIGHT,
            opaque,
            mask,
            contribution: 0,
        }
    }
}

struct Bench {
    host: &'static crate::host::Host,
    list: crate::host::HostList,
    alive: Vec<ID3D12Resource>,
    heaps: Vec<ID3D12DescriptorHeap>,
}

impl Bench {
    fn copy(&self, to: D3D12_TEXTURE_COPY_LOCATION, from: D3D12_TEXTURE_COPY_LOCATION) {
        unsafe { self.list.list().CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        for mut place in [to, from] {
            unsafe { std::mem::ManuallyDrop::drop(&mut place.pResource) };
        }
    }

    fn picture(
        &mut self,
        format: DXGI_FORMAT,
        texel: impl Fn(usize, usize) -> Vec<u8>,
    ) -> ID3D12Resource {
        self.sized_picture([SIDE; 2], format, texel)
    }

    fn sized_picture(
        &mut self,
        size: [u32; 2],
        format: DXGI_FORMAT,
        texel: impl Fn(usize, usize) -> Vec<u8>,
    ) -> ID3D12Resource {
        self.picture_of(D3D12_RESOURCE_DIMENSION_TEXTURE2D, size, format, texel)
    }

    fn picture_of(
        &mut self,
        dimension: D3D12_RESOURCE_DIMENSION,
        size: [u32; 2],
        format: DXGI_FORMAT,
        texel: impl Fn(usize, usize) -> Vec<u8>,
    ) -> ID3D12Resource {
        let layout = footprint_of(size, format);
        let pitch = layout.Footprint.RowPitch as usize;
        let [width, height] = size.map(|n| n as usize);
        let (upload, data) = self
            .host
            .upload_buffer(crate::hostmem::Pool::Upload, (pitch * height) as u64)
            .unwrap();
        for y in 0..height {
            let row: Vec<u8> = (0..width).flat_map(|x| texel(x, y)).collect();
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), data.add(y * pitch), row.len()) };
        }
        let mut made: Option<ID3D12Resource> = None;
        unsafe {
            self.host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: dimension,
                    Width: u64::from(size[0]),
                    Height: size[1],
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut made,
            )
        }
        .unwrap();
        let made = made.unwrap();
        self.copy(whole(&made), laid_out(&upload, layout));
        unsafe {
            self.list.list().ResourceBarrier(&[crate::host::transition(
                &made,
                D3D12_RESOURCE_STATE_COPY_DEST,
                gpu::READ,
            )]);
        }
        self.alive.extend([upload, made.clone()]);
        made
    }

    fn read_back(&mut self, picture: &ID3D12Resource, format: DXGI_FORMAT) -> *const u8 {
        let layout = footprint(format);
        let bytes = u64::from(layout.Footprint.RowPitch * SIDE);
        let (buffer, data) = self
            .host
            .shared_buffer(crate::hostmem::Pool::ReadBack, bytes)
            .unwrap();
        let (list, source) = (self.list.list(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        unsafe { list.ResourceBarrier(&[crate::host::transition(picture, gpu::READ, source)]) };
        self.copy(laid_out(&buffer, layout), whole(picture));
        unsafe { list.ResourceBarrier(&[crate::host::transition(picture, source, gpu::READ)]) };
        self.alive.push(buffer);
        data
    }

    fn structure(&mut self, inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> u64 {
        let device: ID3D12Device5 = self.host.device.cast().unwrap();
        let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut sizes) };
        let mut made: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: sizes.ResultDataMaxSizeInBytes.max(256),
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                None,
                &mut made,
            )
        }
        .unwrap();
        let made = made.unwrap();
        let scratch = self
            .host
            .uav_buffer(
                crate::hostmem::Pool::Bind,
                sizes.ScratchDataSizeInBytes.max(256),
            )
            .unwrap();
        let at = unsafe { made.GetGPUVirtualAddress() };
        let list: ID3D12GraphicsCommandList4 = self.list.list().cast().unwrap();
        unsafe {
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: at,
                    Inputs: *inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
        }
        unsafe { crate::barriers::t4_order_builds(self.list.list()) };
        self.alive.extend([made, scratch]);
        at
    }

    fn geometry(
        &mut self,
        triangles: &[Triangle],
        kind: D3D12_RAYTRACING_GEOMETRY_FLAGS,
    ) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        let bytes = size_of_val(triangles);
        let (vertices, data) = self
            .host
            .upload_buffer(crate::hostmem::Pool::Bind, bytes as u64)
            .unwrap();
        unsafe { std::ptr::copy_nonoverlapping(triangles.as_ptr().cast::<u8>(), data, bytes) };
        let start = unsafe { vertices.GetGPUVirtualAddress() };
        self.alive.push(vertices);
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: kind,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexCount: triangles.len() as u32 * 3,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: start,
                        StrideInBytes: 12,
                    },
                    ..Default::default()
                },
            },
        }
    }

    fn scene(&mut self, sheets: &[Sheet]) -> u64 {
        let mut instances = Vec::new();
        for sheet in sheets {
            let kind = if sheet.opaque {
                D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
            } else {
                D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
            };
            let geometries: Vec<_> = sheet
                .geometries
                .iter()
                .map(|triangles| self.geometry(triangles, kind))
                .collect();
            let bottom = self.structure(&D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: geometries.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: geometries.as_ptr(),
                },
            });
            let mut instance = [0u32; 16];
            for (at, value) in sheet.pose.as_flattened().iter().enumerate() {
                instance[at] = value.to_bits();
            }
            instance[12] = sheet.mask << 24;
            instance[13] = sheet.contribution & 0x00FF_FFFF;
            instance[14] = bottom as u32;
            instance[15] = (bottom >> 32) as u32;
            instances.extend(instance);
        }
        let bytes = instances.len() * 4;
        let (buffer, data) = self
            .host
            .upload_buffer(crate::hostmem::Pool::Bind, bytes as u64)
            .unwrap();
        unsafe { std::ptr::copy_nonoverlapping(instances.as_ptr().cast::<u8>(), data, bytes) };
        let top = self.structure(&D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: sheets.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: unsafe { buffer.GetGPUVirtualAddress() },
            },
        });
        self.alive.push(buffer);
        top
    }

    fn title_views_and<const N: usize>(
        &mut self,
        slot: &Slot,
        reads: [Source<'_>; 3],
        more: impl FnOnce(&ID3D12Device, &ID3D12DescriptorHeap),
    ) -> [D3D12_GPU_DESCRIPTOR_HANDLE; N] {
        let device = &self.host.device;
        let heap = gpu::views(device, N as u32, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).unwrap();
        more(device, &heap);
        for (index, read) in reads.iter().enumerate() {
            let at = gpu::handle_at(device, &heap, index);
            gpu::write_srv(
                device,
                read.resource,
                read.format,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                at,
            );
        }
        let handles = unsafe {
            let write = gpu::handle_at(device, &heap, 3);
            device.CopyDescriptorsSimple(
                1,
                write,
                slot.uav(),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            self.list.list().SetDescriptorHeaps(&[Some(heap.clone())]);
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let start = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: start + i as u64 * u64::from(step),
            })
        };
        self.heaps.push(heap);
        handles
    }
}

fn whole(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(texture.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    }
}

fn laid_out(
    buffer: &ID3D12Resource,
    layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(buffer.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: layout,
        },
    }
}

pub(crate) fn clear_debug_messages(device: &ID3D12Device) {
    if let Ok(queue) = device.cast::<ID3D12InfoQueue>() {
        unsafe { queue.ClearStoredMessages() };
    }
}

pub(crate) fn debug_errors(device: &ID3D12Device) -> Vec<String> {
    let Ok(queue) = device.cast::<ID3D12InfoQueue>() else {
        return Vec::new();
    };
    let mut errors = Vec::new();
    unsafe {
        for i in 0..queue.GetNumStoredMessages() {
            let mut len = 0usize;
            let _ = queue.GetMessage(i, None, &mut len);
            let mut storage = vec![0u64; len.div_ceil(8)];
            let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if len == 0 || queue.GetMessage(i, Some(message), &mut len).is_err() {
                continue;
            }
            if (*message).ID == D3D12_MESSAGE_ID_SET_BACKGROUND_PROCESSING_MODE_INVALID_ARGUMENT {
                continue;
            }
            if matches!(
                (*message).Severity,
                D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR
            ) {
                errors.push(
                    std::ffi::CStr::from_ptr((*message).pDescription.cast())
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    errors
}

struct Shot {
    slot: Arc<Slot>,
    data: *const u8,
}

impl Shot {
    fn texels(&self, lane: Lane) -> Vec<u8> {
        texels(self.data, lane.format())
    }
}

fn test_passes(device: &ID3D12Device) -> Passes {
    let Some(folder) = std::env::var_os("LARP_PT_TEST_SHADERS").map(PathBuf::from) else {
        return Passes::new(device).expect("the pipelines");
    };
    let names = [
        "pt_sun_shadow",
        "pt_contact_ao",
        "pt_guide_fill",
        "pt_gi_bounce",
    ];
    let files = names
        .map(|name| std::fs::read(folder.join(format!("{name}.dxil"))).expect("a shader to test"));
    Passes::of_shaders(
        device,
        std::array::from_fn(|i| (names[i], files[i].as_slice())),
    )
    .expect("the pipelines")
}

fn bench() -> Bench {
    let host = crate::host::host().expect("a D3D12 device");
    match gpu::supported(&host.device) {
        Err("the device has no shader model 6.6") if crate::host::on_wine() => {
            eprintln!("Wine did not advertise SM 6.6, testing signed PSOs directly");
        }
        result => result.expect("ray tracing tier 1.1 and shader model 6.6"),
    }
    if std::env::var("LARP_D3D12_DEBUG").as_deref() == Ok("1") {
        assert!(host.debug_layer(), "the debug layer was asked for");
    }
    clear_debug_messages(&host.device);
    let bench = Bench {
        host,
        list: host.new_list().unwrap(),
        alive: Vec::new(),
        heaps: Vec::new(),
    };
    bench.list.mark_work();
    bench
}

struct Studio<'a> {
    passes: &'a Passes,
    standalone: Option<(&'a gpu::Pass, NearSphere)>,
    lens: Lens,
    scene: Scene,
    reads: [Source<'a>; 3],
    bound: u32,
}

impl Studio<'_> {
    fn shoot(
        &self,
        bench: &mut Bench,
        ring: &mut Ring,
        params: &Params,
        to_sun: [f32; 3],
        index: u32,
    ) -> Shot {
        let size = [SIDE; 2];
        let slot = ring.take(bench.host).expect("a free slot");
        let views = slot
            .bind_own_views(bench.list.list(), self.reads)
            .expect("private views");
        let bound = self.bound
            | if self.scene.far.is_some() {
                FAR_BOUND
            } else {
                0
            };
        let frame = Frame {
            to_sun,
            bound,
            index,
            standalone: self.standalone.map(|(_, near)| near),
            ..frame(ring.lane, self.lens, size, params)
        };
        Dispatch {
            pass: self.standalone.map_or_else(|| self.passes.of(ring.lane, false), |(pass, _)| pass),
            slot: &slot,
            views,
            scene: self.scene,
            sun_records: None,
            sun_stats: true,
            bounce: None,
            size,
            words: frame.words(),
        }
        .encode(&bench.list);
        slot.lend(&bench.list);
        let data = bench.read_back(slot.texture(), ring.lane.format());
        Shot { slot, data }
    }
}

#[test]
fn a_pass_on_a_compute_list_is_refused_and_counted() {
    let host = crate::host::host().expect("a D3D12 device");
    let refused = || crate::queues::compute_fallback_direct_counts()[crate::queues::FALLBACK_PT_PASS];
    let direct = host.new_list().unwrap();
    let compute = host.new_list_for(crate::allocators::COMPUTE).unwrap();
    assert!(gpu::on_the_direct_queue(&direct).is_ok());
    let before = refused();
    assert!(gpu::on_the_direct_queue(&compute).is_err());
    assert!(refused() > before);
    direct.close();
    compute.close();
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_sun_shadow_grazing_receivers() {
    let size = [SIDE; 2];
    let lens = Lens {
        rays: [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, -1.0]],
        depth: [1.0, 1.0, 0.0],
        inv_size: size.map(|side| 1.0 / side as f32),
        jitter: [0.0; 2],
        depth_inverted: true,
    };
    let params = Params { sun_radius_deg: 0.0, sun_spp: 1, ..Params::of_profile(ProfileMode::Full) };
    let angle = 6.0f32.to_radians();
    let to_sun = [angle.cos(), 0.0, angle.sin()];
    let sheet = |z, back| {
        let a = [-50.0, -50.0, z];
        let b = [50.0, -50.0, z];
        let c = [0.0, 50.0, z];
        Sheet::new(if back { [a, b, c] } else { [a, c, b] }, true, SUN_INSTANCE)
    };
    let near_back = sheet(-7.96, true);
    let near_front = sheet(-7.96, false);
    let distant_back = sheet(-7.90, true);
    let behind = sheet(-7.95, false);
    let cases = [
        ("flagged back", vec![near_back.clone()], 1u32 << 13, true, 255, true),
        ("unflagged back", vec![near_back.clone()], 0, true, 0, false),
        ("flagged front", vec![near_front], 1 << 13, true, 0, false),
        ("flagged back beyond 0.4 m", vec![distant_back], 1 << 13, true, 0, false),
        ("flagged back with caster", vec![near_back.clone(), behind], 1 << 13, true, 0, true),
        ("unknown record", vec![near_back], 0, false, 89, false),
    ];

    // Keep each case on its own submission and report all visibility mismatches.
    let mut mismatches = Vec::new();
    for (name, sheets, flags, bound, expected, skipped) in cases {
        eprintln!("sun receiver: {name}");
        let mut bench = bench();
        let host = bench.host;
        let passes = test_passes(&host.device);
        let depth = bench.picture(DXGI_FORMAT_R32_FLOAT, |_, _| 0.125f32.to_le_bytes().to_vec());
        let normal = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![0, 0, 8, 128]);
        let stock = bench.picture(DXGI_FORMAT_R8_UNORM, |_, _| vec![89]);
        let reads = [
            Source { resource: &depth, format: DXGI_FORMAT_R32_FLOAT },
            Source { resource: &normal, format: DXGI_FORMAT_R8G8B8A8_UNORM },
            Source { resource: &stock, format: DXGI_FORMAT_R8_UNORM },
        ];
        let near = bench.scene(&sheets);
        let (records, data) = host.upload_buffer(crate::hostmem::Pool::Bind, 256).unwrap();
        unsafe {
            data.write_bytes(0, 256);
            data.cast::<u32>().write(flags);
        }
        let record_gpu = unsafe { records.GetGPUVirtualAddress() };
        bench.alive.push(records);

        let mut ring = Ring::new(Lane::Sun, size, 1);
        let slot = ring.take(host).expect("a free slot");
        let views = slot.bind_own_views(bench.list.list(), reads).expect("private views");
        let frame = Frame { to_sun, ..frame(Lane::Sun, lens, size, &params) };
        Dispatch {
            pass: passes.of(Lane::Sun, false),
            slot: &slot,
            views,
            scene: Scene { near, far: None },
            sun_stats: true,
            sun_records: bound.then_some(gpu::SunRecords { gpu: record_gpu, count: 1, slots: None, live: Default::default() }),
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
        let pixels = Shot { slot: slot.clone(), data }.texels(Lane::Sun);
        let counts = slot.counts();
        if !pixels.iter().all(|&value| value == expected) {
            mismatches.push((name, expected, pixels[SIDE as usize / 2], counts));
        }
        if std::env::var_os("LARP_PT_TEST_SHADERS").is_none() {
            assert_eq!(counts[5] > 0, skipped, "{name}: {counts:?}");
            assert_eq!(counts[6] > 0, name == "unknown record", "{name}: {counts:?}");
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

fn shadow_words(bench: &mut Bench, words: &[u32]) -> u64 {
    let bytes = size_of_val(words);
    let (buffer, data) = bench.host.upload_buffer(crate::hostmem::Pool::Bind, bytes as u64).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data, bytes) };
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    bench.alive.push(buffer);
    gpu
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_sun_cutout_commits_coverage_and_live_bias_clears_grazing_receivers() {
    let size = [SIDE; 2];
    let lens = Lens {
        rays: [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, -1.0]],
        depth: [1.0, 1.0, 0.0],
        inv_size: size.map(|side| 1.0 / side as f32),
        jitter: [0.0; 2],
        depth_inverted: true,
    };
    let params = Params { sun_radius_deg: 0.0, sun_spp: 1, ..Params::of_profile(ProfileMode::Full) };
    let slope = 6.0f32.to_radians();
    let sun = [slope.cos(), 0.0, slope.sin()];
    let cases = [
        (0, false, None, false, -7.96, 255),
        (128, false, None, false, -7.96, 0),
        (255, false, None, false, -7.96, 0),
        (0, true, Some(0.0), false, -7.96, 0),
        (0, true, Some(0.025), false, -7.96, 255),
        (0, true, Some(0.0), true, -7.97, 255),
        (0, true, Some(0.025), false, -7.88, 0),
    ];
    let runs = [true, false].into_iter().flat_map(|sun_stats| cases.map(|case| (sun_stats, case)));
    for (sun_stats, (coverage, opaque, k, parallax, height, expected)) in runs {
        let mut bench = bench();
        let host = bench.host;
        let pass = gpu::make_single_pass(&host.device, gpu::SHADERS[0]).unwrap();
        let depth = bench.picture(DXGI_FORMAT_R32_FLOAT, |_, _| 0.125f32.to_le_bytes().to_vec());
        let normal = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![0, 0, 8, 128]);
        let stock = bench.picture(DXGI_FORMAT_R8_UNORM, |_, _| vec![89]);
        let coverage_map = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |x, _| {
            let texel = if x + 1 == SIDE as usize { coverage } else { 255 - coverage };
            vec![0, texel, 0, 255 - texel]
        });
        let original_depth = bench.picture(DXGI_FORMAT_R32_FLOAT, |_, _| 0.1f32.to_le_bytes().to_vec());
        let relief = bench.picture(DXGI_FORMAT_R32_FLOAT, |_, _| 1.0f32.to_le_bytes().to_vec());
        let surface_flags = bench.picture(DXGI_FORMAT_R8G8B8A8_UINT, |_, _| vec![0; 4]);
        let sheet = Sheet::new([[-50.0, -50.0, height], [50.0, -50.0, height], [0.0, 50.0, height]], opaque, SUN_INSTANCE);
        let near = bench.scene(&[sheet]);
        let mut ring = Ring::new(Lane::Sun, size, 1);
        let slot = ring.take(host).unwrap();
        let heap = gpu::views(&host.device, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).unwrap();
        let desc = |i| gpu::handle_at(&host.device, &heap, i);
        for (index, (texture, format)) in [
            (&depth, DXGI_FORMAT_R32_FLOAT),
            (&normal, DXGI_FORMAT_R8G8B8A8_UNORM),
            (&stock, DXGI_FORMAT_R8_UNORM),
            (&coverage_map, DXGI_FORMAT_R8G8B8A8_UNORM),
            (&original_depth, DXGI_FORMAT_R32_FLOAT),
            (&relief, DXGI_FORMAT_R32_FLOAT),
            (&surface_flags, DXGI_FORMAT_R8G8B8A8_UINT),
        ].into_iter().enumerate() {
            let at = if index < 3 { index } else { index + 1 };
            gpu::write_srv(&host.device, texture, format, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, desc(at));
        }
        gpu::write_uav(&host.device, slot.texture(), Lane::Sun.format(), desc(3));
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as u64;
        let views = std::array::from_fn(|index| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start + index as u64 * step });
        unsafe { bench.list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
        bench.heaps.push(heap);
        let mut records = [0; 29];
        records[1] = 32;
        records[21] = 0.5f32.to_bits();
        let mut instances = [0; 17];
        instances[12] = 4;
        let mut meta = [0; 24];
        meta[12] = PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0).word0;
        let mut constants = [0; 53];
        constants[52] = k.unwrap_or(0.0f32).to_bits();
        let mut material = [0; 78];
        material[77] = 0.4f32.to_bits();
        let records = shadow_words(&mut bench, &records);
        let meta = shadow_words(&mut bench, &meta);
        let instances = shadow_words(&mut bench, &instances);
        let projections = shadow_words(&mut bench, &[0, 0, 0, 1.25f32.to_bits(), 0, 0, 0, 0.5f32.to_bits()]);
        let constants = if k.is_some() { shadow_words(&mut bench, &constants) } else { 0 };
        let material = if parallax { shadow_words(&mut bench, &material) } else { 0 };
        let frame = Frame { to_sun: sun, index: 1, ..frame(Lane::Sun, lens, size, &params) };
        Dispatch {
            pass: &pass,
            slot: &slot,
            views,
            scene: Scene { near, far: None },
            sun_stats,
            sun_records: Some(gpu::SunRecords {
                gpu: records,
                count: 1,
                slots: Some((meta, 8)),
                live: super::sun::Bound {
                    textures: if parallax { [5, 6, 7] } else { [0; 3] },
                    buffers: [constants, material, instances, projections],
                    planar_bytes: [68, 32],
                },
            }),
            bounce: None,
            size,
            words: frame.words(),
        }.encode(&bench.list);
        slot.lend(&bench.list);
        let data = bench.read_back(slot.texture(), Lane::Sun.format());
        bench.list.close();
        host.wait_for_t4_test(&[&bench.list]);
        let pixels = Shot { slot: slot.clone(), data }.texels(Lane::Sun);
        let counts = slot.counts();
        assert!(pixels.iter().all(|&pixel| pixel == expected), "{coverage}, {opaque}, {k:?}, {parallax}: {counts:?}");
        assert!(debug_errors(&host.device).is_empty());
        if !sun_stats {
            assert!(counts.iter().all(|&count| count == 0), "{counts:?}");
            continue;
        }
        assert_eq!(counts[7] > 0, !opaque);
        assert_eq!(counts[8] > 0, !opaque && coverage >= 128);
        assert_eq!(counts[9] > 0, !opaque && coverage < 128);
        assert_eq!(counts[7], counts[8] + counts[9]);
        assert_eq!(counts[12] > 0, k.is_some());
        assert_eq!(counts[13] > 0, parallax);
    }
}

fn at_wall(column: usize) -> f32 {
    let half_width = WALL * 30f32.to_radians().tan();
    ((column as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0) * half_width
}

fn is_sky(i: usize) -> bool {
    i / (SIDE as usize) < SKY_ROWS
}

fn column(i: usize) -> usize {
    i % SIDE as usize
}

fn row(i: usize) -> usize {
    i / SIDE as usize
}

const EDGE: usize = 24;
const CARDS: usize = 44;
const TOWARD_THE_SUN: [f32; 3] = [0.0, -1.0, 0.0];

const UNDER_THE_BLOCKER: usize = 15;
const CONTACT_LEVELS: [f32; 3] = [1.0, 0.8295, 0.6];

fn contact_share(height: f64, radius: f64) -> f64 {
    const STEPS: u32 = 4096;
    let reaches = |cosine: f64| {
        let along = ((height / cosine - 0.05) / (radius - 0.05)).clamp(0.0, 1.0);
        1.0 - along * along * (3.0 - 2.0 * along)
    };
    let squares = (0..STEPS).map(|step| (f64::from(step) + 0.5) / f64::from(STEPS));
    squares.map(|square| reaches(square.sqrt())).sum::<f64>() / f64::from(STEPS)
}

fn nearest_share(height: f64, radius: f64) -> f64 {
    const STEPS: u32 = 4096;
    let smooth = |from: f64, to: f64, at: f64| {
        let along = ((at - from) / (to - from)).clamp(0.0, 1.0);
        along * along * (3.0 - 2.0 * along)
    };
    let reaches = |cosine: f64| {
        (1.0 - smooth(0.05, radius, height / cosine)) * smooth(0.0, 0.1, cosine)
    };
    let squares = (0..STEPS).map(|step| (f64::from(step) + 0.5) / f64::from(STEPS));
    squares.map(|square| reaches(square.sqrt())).sum::<f64>() / f64::from(STEPS)
}

fn half_plane(y: f32, edge: f32, to: f32) -> [[f32; 3]; 3] {
    [[edge, y, -400.0], [edge, y, 400.0], [to, y, 0.0]]
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device; run alone with LARP_D3D12_DEBUG=1 LARP_D3D12_GBV=1 LARP_D3D12_DRED=1"]
fn pt_hw_rayquery_smoke() {
    let mut bench = bench();
    let host = bench.host;
    let passes = test_passes(&host.device);
    let size = [SIDE; 2];
    let camera = TestCamera {
        eye: [100.0, 200.0, 50.0],
        ..TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0)
    };
    let lens = camera.title_lens(size);
    let [num, mul, add] = lens.depth;
    let wall_depth = (num / WALL - add) / mul;

    let stock_mask = |i: usize| -> u8 { 40 + (i * 7 % 200) as u8 };
    let stock_light = |i: usize| {
        let word = i as u32;
        shared_exponent(
            [256 | word * 37 % 256, word * 101 % 512, word * 13 % 512],
            4 + word * 5 % 26,
        )
    };
    let band = |i: usize| (row(i) - SKY_ROWS) / 14;
    let guide_roughness = |i: usize| {
        if is_sky(i) {
            0.1
        } else {
            [0.2, 0.2, 0.6, 0.3][band(i)]
        }
    };
    let guide_stock = |i: usize| {
        if is_sky(i) {
            0.0
        } else {
            [0.0, 7.0, 0.0, 0.0][band(i)]
        }
    };
    let index = |x: usize, y: usize| y * SIDE as usize + x;

    let depth = bench.picture(DXGI_FORMAT_R32_FLOAT, |x, y| {
        (if is_sky(index(x, y)) { 0.0 } else { wall_depth })
            .to_le_bytes()
            .to_vec()
    });
    let title_normals = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
        vec![0xAB, 0x00, 0x08, 0x00]
    });
    let guide_normals = bench.picture(DXGI_FORMAT_R16G16B16A16_FLOAT, |x, y| {
        halves([0.0, -1.0, 0.0, guide_roughness(index(x, y))])
    });
    let mask = bench.picture(DXGI_FORMAT_R8_UNORM, |x, y| vec![stock_mask(index(x, y))]);
    let light = bench.picture(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, |x, y| {
        stock_light(index(x, y)).to_vec()
    });
    let hit = bench.picture(DXGI_FORMAT_R16_FLOAT, |x, y| {
        half(guide_stock(index(x, y))).to_le_bytes().to_vec()
    });

    let left = half_plane(BLOCKERS, at_wall(EDGE), -600.0);
    let right = half_plane(BLOCKERS, (at_wall(CARDS) + at_wall(CARDS - 1)) * 0.5, 600.0);
    let near = bench.scene(&[
        Sheet::new(left, true, SUN_INSTANCE),
        Sheet::new(left, true, BOUNCE_INSTANCE),
        Sheet::new(right, false, SUN_INSTANCE),
        Sheet::new(right, false, BOUNCE_INSTANCE),
    ]);
    let upper = |y: f32| [[-900.0, y, 0.0], [900.0, y, 0.0], [0.0, y, 900.0]];
    let lower = |y: f32| [[-900.0, y, 0.0], [900.0, y, 0.0], [0.0, y, -900.0]];
    let far = bench.scene(&[
        Sheet::new(upper(-200.0), true, SUN_INSTANCE),
        Sheet::new(lower(-100.0), true, SUN_INSTANCE),
    ]);
    let scene = Scene {
        near,
        far: Some(far),
    };

    let whole = |resource, format| Source { resource, format };
    let scene_depth = Source::new(&depth, gpu::depth_view, size).unwrap();
    let packed = whole(&title_normals, DXGI_FORMAT_R8G8B8A8_UNORM);
    let studio = |scene: Scene, reads| Studio {
        passes: &passes,
        standalone: None,
        lens,
        scene,
        reads,
        bound: STOCK_HITS,
    };
    let sun_reads = [scene_depth, packed, whole(&mask, DXGI_FORMAT_R8_UNORM)];
    let light_reads = [
        scene_depth,
        packed,
        whole(&light, DXGI_FORMAT_R9G9B9E5_SHAREDEXP),
    ];
    let guide = |resource| Source::new(resource, gpu::guide_view, size).unwrap();
    let guide_reads = [scene_depth, guide(&guide_normals), guide(&hit)];

    let traced = Params::default();
    let wide = Params {
        sun_radius_deg: 3.0,
        ..traced
    };
    let zero = Params {
        sun_override: Override::Zero,
        gi_override: Override::Zero,
        ..traced
    };
    let one = Params {
        sun_override: Override::One,
        gi_override: Override::One,
        ..traced
    };
    let split = Params {
        mode: Mode::Split,
        split_x: 0.25,
        ..traced
    };
    let weak = Params {
        gi_strength: 0.0,
        ..traced
    };

    let mut suns = Ring::new(Lane::Sun, size, 8);
    let sun = studio(scene, sun_reads);
    let near_sun = studio(Scene { near, far: None }, sun_reads);
    let sun_traced = sun.shoot(&mut bench, &mut suns, &traced, TOWARD_THE_SUN, 5);
    let sun_later = sun.shoot(&mut bench, &mut suns, &traced, TOWARD_THE_SUN, 6);
    let sun_near_only = near_sun.shoot(&mut bench, &mut suns, &wide, TOWARD_THE_SUN, 5);
    let sun_zero = sun.shoot(&mut bench, &mut suns, &zero, TOWARD_THE_SUN, 5);
    let sun_one = sun.shoot(&mut bench, &mut suns, &one, TOWARD_THE_SUN, 5);
    let sun_split = sun.shoot(&mut bench, &mut suns, &split, TOWARD_THE_SUN, 5);
    let sun_behind = sun.shoot(&mut bench, &mut suns, &traced, [0.0, 1.0, 0.0], 5);

    let mut lights = Ring::new(Lane::Indirect, size, 8);
    let indirect = studio(scene, light_reads);
    let light_traced = indirect.shoot(&mut bench, &mut lights, &traced, [0.0; 3], 5);
    let light_zero = indirect.shoot(&mut bench, &mut lights, &zero, [0.0; 3], 5);
    let light_one = indirect.shoot(&mut bench, &mut lights, &one, [0.0; 3], 5);
    let light_split = indirect.shoot(&mut bench, &mut lights, &split, [0.0; 3], 5);
    let light_weak = indirect.shoot(&mut bench, &mut lights, &weak, [0.0; 3], 5);

    let standalone_pass = gpu::make_pass(&host.device, gpu::STANDALONE_SHADER).expect("the pipeline");
    let mut alone = Ring::new(Lane::Indirect, size, 8);
    let within = Studio {
        standalone: Some((&standalone_pass, NearSphere::of_live(Some(250.0)))),
        ..studio(scene, light_reads)
    };
    let alone_traced = within.shoot(&mut bench, &mut alone, &traced, [0.0; 3], 5);
    let alone_zero = within.shoot(&mut bench, &mut alone, &zero, [0.0; 3], 5);
    let alone_one = within.shoot(&mut bench, &mut alone, &one, [0.0; 3], 5);
    let alone_weak = within.shoot(&mut bench, &mut alone, &weak, [0.0; 3], 5);

    let mut guides = Ring::new(Lane::Guide, size, 5);
    let glossy = Params {
        guide_roughness: 0.5,
        ..traced
    };
    let filled = studio(scene, guide_reads).shoot(&mut bench, &mut guides, &traced, [0.0; 3], 5);
    let next_frame = studio(scene, guide_reads).shoot(&mut bench, &mut guides, &traced, [0.0; 3], 6);
    let filled_split =
        studio(scene, guide_reads).shoot(&mut bench, &mut guides, &split, [0.0; 3], 5);
    let filled_glossy =
        studio(scene, guide_reads).shoot(&mut bench, &mut guides, &glossy, [0.0; 3], 5);
    let without_stock = Studio {
        bound: 0,
        ..studio(scene, guide_reads)
    };
    let filled_alone = without_stock.shoot(&mut bench, &mut guides, &traced, [0.0; 3], 5);
    assert!(guides.take(host).is_err() && guides.finished_counts().is_none());
    assert_ne!(filled_alone.slot.texture(), filled.slot.texture());
    bench.list.close();
    host.wait_for_t4_test(&[&bench.list]);

    let errors = debug_errors(&host.device);
    assert!(errors.is_empty(), "{errors:#?}");

    let steps: Vec<u8> = (0..=6)
        .map(|k| ((k as f32 / 6.0).sqrt() * 255.0).round() as u8)
        .collect();
    let stock_masks: Vec<u8> = (0..PIXELS).map(stock_mask).collect();
    let sun_pixels = sun_traced.texels(Lane::Sun);
    let near_pixels = sun_near_only.texels(Lane::Sun);
    let mut penumbra = std::collections::BTreeSet::new();
    for i in 0..PIXELS {
        let (found, x, y) = (sun_pixels[i], column(i), row(i));
        let near_found = near_pixels[i];
        match x {
            _ if is_sky(i) => assert_eq!([found, near_found], [stock_masks[i]; 2], "sky {x},{y}"),
            _ if x < EDGE => assert_eq!([found, near_found], [0; 2], "opaque {x},{y}"),
            EDGE => {
                assert!(
                    steps.contains(&near_found),
                    "penumbra {x},{y}: {near_found}"
                );
                penumbra.insert(near_found);
            }
            _ if x >= CARDS => {
                assert_eq!(near_found, stock_masks[i], "cards {x},{y}");
                if (26..38).contains(&y) {
                    continue;
                }
                assert_eq!(
                    found,
                    if y < 26 { 0 } else { stock_masks[i] },
                    "cards before the far scene {x},{y}"
                );
            }
            _ => {
                assert_eq!(near_found, 255, "clear {x},{y}");
                match y {
                    ..26 => assert_eq!(found, 0, "far blocker {x},{y}"),
                    38.. => assert_eq!(found, 255, "far scene inside the near sphere {x},{y}"),
                    _ => {}
                }
            }
        }
    }
    assert!(penumbra.iter().any(|&v| v != 0 && v != 255), "{penumbra:?}");
    assert_ne!(
        sun_pixels,
        sun_later.texels(Lane::Sun),
        "each frame has its own noise"
    );
    assert_eq!(sun_one.texels(Lane::Sun), stock_masks);
    assert_eq!(sun_behind.texels(Lane::Sun), stock_masks);
    let sky_only: Vec<u8> = (0..PIXELS)
        .map(|i| if is_sky(i) { stock_masks[i] } else { 0 })
        .collect();
    assert_eq!(sun_zero.texels(Lane::Sun), sky_only);
    let halved: Vec<u8> = (0..PIXELS)
        .map(|i| {
            if column(i) < 16 {
                stock_masks[i]
            } else {
                sun_pixels[i]
            }
        })
        .collect();
    assert_eq!(sun_split.texels(Lane::Sun), halved);
    let [opaque, candidate, clear, total, dark_but_clear, ..] = sun_traced.slot.counts();
    assert!(
        opaque > 0 && candidate > 0 && clear > 0,
        "{opaque} {candidate} {clear}"
    );
    assert_eq!(
        (opaque + candidate + clear, total, dark_but_clear),
        (total, 12 * 2, 0)
    );

    let stock_lights: Vec<f32> = (0..PIXELS)
        .flat_map(|i| from_shared_exponent(&stock_light(i)))
        .collect();
    let light_pixels = unhalf_all(&light_traced.texels(Lane::Indirect));
    let mut darkest = 1f32;
    let (mut blocked, mut rays) = (0, 0);
    for i in 0..PIXELS {
        let (found, stock) = (&light_pixels[i * 4..][..4], &stock_lights[i * 4..][..4]);
        let clear_of_blockers = at_wall(column(i)) - at_wall(EDGE) > traced.gi_radius;
        if is_sky(i) || clear_of_blockers {
            assert_eq!(found, stock, "kept {},{}", column(i), row(i));
            continue;
        }
        let kept = found[0] / stock[0];
        for (found, stock) in found.iter().zip(stock).take(3) {
            assert!(
                (found - stock * kept).abs() <= stock * 0.004 + 1e-6,
                "{found} {stock} {kept}"
            );
        }
        assert_eq!(found[3], 1.0);
        let hits = CONTACT_LEVELS
            .iter()
            .position(|level| (kept - level).abs() < 0.005);
        let hits = hits.unwrap_or_else(|| panic!("contact {},{}: {kept}", column(i), row(i)));
        darkest = darkest.min(kept);
        if column(i) < UNDER_THE_BLOCKER {
            blocked += hits;
            rays += CONTACT_LEVELS.len() - 1;
        }
    }
    let (blocked, expected) = (
        blocked as f64 / rays as f64,
        contact_share(0.977, f64::from(traced.gi_radius)),
    );
    assert!(
        (blocked - expected).abs() < 0.04,
        "{blocked} of the contact rays are blocked, not {expected}"
    );
    let kept_whole = |shot: &Shot| unhalf_all(&shot.texels(Lane::Indirect));
    assert_eq!(kept_whole(&light_one), stock_lights);
    assert_eq!(kept_whole(&light_weak), stock_lights);
    let blacked: Vec<f32> = (0..PIXELS * 4)
        .map(|c| {
            if is_sky(c / 4) || c % 4 == 3 {
                stock_lights[c]
            } else {
                0.0
            }
        })
        .collect();
    assert_eq!(kept_whole(&light_zero), blacked);
    let halved: Vec<f32> = (0..PIXELS * 4)
        .map(|c| {
            if column(c / 4) < 16 {
                stock_lights[c]
            } else {
                light_pixels[c]
            }
        })
        .collect();
    assert_eq!(kept_whole(&light_split), halved);
    let [hits, misses, total, ..] = light_traced.slot.counts();
    assert!(hits > 0 && misses > 0, "{hits} {misses}");
    assert_eq!((hits + misses, total), (total, 12 * 2));

    let alone_pixels = kept_whole(&alone_traced);
    let (mut occluded, mut pixels) = (0.0, 0u32);
    for i in 0..PIXELS {
        let (found, stock) = (&alone_pixels[i * 4..][..4], &stock_lights[i * 4..][..4]);
        let clear_of_blockers = at_wall(column(i)) - at_wall(EDGE) > traced.gi_radius;
        if is_sky(i) || clear_of_blockers {
            assert_eq!(found, stock, "kept {},{}", column(i), row(i));
            continue;
        }
        let kept = found[0] / stock[0];
        for (found, stock) in found.iter().zip(stock).take(3) {
            assert!(
                (found - stock * kept).abs() <= stock * 0.004 + 1e-6,
                "{found} {stock} {kept}"
            );
        }
        assert_eq!(found[3], 1.0);
        assert!((1.0 - traced.gi_strength..=1.004).contains(&kept), "contact {},{}: {kept}", column(i), row(i));
        if column(i) < UNDER_THE_BLOCKER {
            occluded += f64::from((1.0 - kept) / traced.gi_strength);
            pixels += 1;
        }
    }
    let (occluded, expected) = (
        occluded / f64::from(pixels),
        nearest_share(0.977, f64::from(traced.gi_radius)),
    );
    assert!(
        (occluded - expected).abs() < 0.02,
        "{occluded} of the light is occluded, not {expected}"
    );
    assert_eq!(kept_whole(&alone_one), stock_lights);
    assert_eq!(kept_whole(&alone_weak), stock_lights);
    assert_eq!(kept_whole(&alone_zero), blacked);
    let [hits, misses, total, ..] = alone_traced.slot.counts();
    assert!(hits > 0 && misses > 0, "{hits} {misses}");
    assert_eq!((hits + misses, total), (total, 12 * 2));

    let distances = unhalf_all(&filled.texels(Lane::Guide));
    assert_eq!(distances, unhalf_all(&next_frame.texels(Lane::Guide)));
    for i in 0..PIXELS {
        let (found, x, y) = (distances[i], column(i), row(i));
        if is_sky(i) {
            assert_eq!(found, 65504.0, "sky {x},{y}");
            continue;
        }
        let [across, up] = [x, y].map(|p| at_wall(p) / WALL);
        let slant = (1.0 + across * across + up * up).sqrt();
        let mirrored = 0.977 * slant;
        match (band(i), x) {
            (0, _) if x < EDGE - 2 => assert!(
                (found / mirrored - 1.0).abs() < 0.03,
                "{x},{y}: {found} {mirrored}"
            ),
            (0, _) if x > EDGE + 2 && x < CARDS - 3 => assert_eq!(found, 65504.0, "miss {x},{y}"),
            (0, _) if x > CARDS + 2 => assert_eq!(found, 0.0, "a card may be in the way {x},{y}"),
            (1, _) => assert_eq!(found, 7.0, "decoded {x},{y}"),
            (2 | 3, _) => assert_eq!(found, 0.0, "rough {x},{y}"),
            _ => {}
        }
    }
    let halved: Vec<f32> = (0..PIXELS)
        .map(|i| {
            if column(i) < 16 {
                guide_stock(i)
            } else {
                distances[i]
            }
        })
        .collect();
    assert_eq!(unhalf_all(&filled_split.texels(Lane::Guide)), halved);
    let [hits, misses, total, unknown, ..] = filled.slot.counts();
    assert!(
        hits > 0 && misses > 0 && unknown > 0,
        "{hits} {misses} {unknown}"
    );
    assert_eq!(hits + misses + unknown, total);

    let glossy = unhalf_all(&filled_glossy.texels(Lane::Guide));
    let (glossy_band, others): (Vec<usize>, Vec<usize>) =
        (0..PIXELS).partition(|&i| !is_sky(i) && band(i) == 3);
    assert!(others.iter().all(|&i| glossy[i] == distances[i]));
    assert!(
        glossy_band
            .iter()
            .all(|&i| glossy[i] == 0.0 || (0.9..=65504.0).contains(&glossy[i]))
    );
    assert!(glossy_band.iter().filter(|&&i| glossy[i] != 0.0).count() * 2 > glossy_band.len());
    let alone = unhalf_all(&filled_alone.texels(Lane::Guide));
    for i in 0..PIXELS {
        if is_sky(i) || band(i) != 1 {
            assert_eq!(alone[i], distances[i], "{},{}", column(i), row(i));
        } else {
            assert_ne!(
                alone[i],
                7.0,
                "an unwritten hit distance is not read {},{}",
                column(i),
                row(i)
            );
        }
    }

    assert!(guides.finished_counts().is_some());
    let abandoned = guides.take(host).expect("finished slots are free again");
    assert!(abandoned.reads_back());
    let never_sent = host.new_list().unwrap();
    abandoned.lend(&never_sent);
    assert!(!abandoned.discarded());
    drop(never_sent);
    assert!(abandoned.discarded());
    eprintln!(
        "pt smoke: sun {:?}, indirect {:?}, guide {:?}, penumbra {penumbra:?}, darkest {darkest}, debug layer {}",
        sun_traced.slot.counts(),
        light_traced.slot.counts(),
        filled.slot.counts(),
        host.debug_layer()
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn sun_and_mirror_rays_have_no_blind_gap_and_take_the_title_masks() {
    let mut bench = bench();
    let passes = test_passes(&bench.host.device);
    let size = [SIDE; 2];
    let camera = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0);
    let depth = bench.picture(DXGI_FORMAT_R32_FLOAT, |_, _| {
        (camera.depth_of(f64::from(WALL)) as f32)
            .to_le_bytes()
            .to_vec()
    });
    let title_normals = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
        vec![0xAB, 0x00, 0x08, 0x00]
    });
    let guide_normals = bench.picture(DXGI_FORMAT_R16G16B16A16_FLOAT, |_, _| {
        halves([0.0, -1.0, 0.0, 0.0])
    });
    const DARK: u8 = 20;
    let mask = bench.picture(DXGI_FORMAT_R8_UNORM, |_, _| vec![DARK]);
    let holes = bench.picture(DXGI_FORMAT_R16_FLOAT, |_, _| vec![0; 2]);
    let source = |resource, format| Source { resource, format };
    let scene_depth = source(&depth, DXGI_FORMAT_R32_FLOAT);
    let sun_reads = [
        scene_depth,
        source(&title_normals, DXGI_FORMAT_R8G8B8A8_UNORM),
        source(&mask, DXGI_FORMAT_R8_UNORM),
    ];
    let guide_reads = [
        scene_depth,
        source(&guide_normals, DXGI_FORMAT_R16G16B16A16_FLOAT),
        source(&holes, DXGI_FORMAT_R16_FLOAT),
    ];
    let studio = |scene, reads| Studio {
        passes: &passes,
        standalone: None,
        lens: camera.title_lens(size),
        scene,
        reads,
        bound: 0,
    };
    let params = Params::default();
    let mut suns = Ring::new(Lane::Sun, size, 64);
    let mut guides = Ring::new(Lane::Guide, size, 8);

    let across = |y: f32| {
        [
            [-9000.0, y, -9000.0],
            [9000.0, y, -9000.0],
            [0.0, y, 9000.0],
        ]
    };
    let blocker = |away: f32| Sheet::new(across(WALL - away), true, BOUNCE_INSTANCE);
    let gap_scenes = [155.0, 165.0, 200.0, 250.0, 295.0, 320.0].map(|away| {
        (
            away,
            Scene {
                near: bench.scene(&[blocker(away)]),
                far: None,
            },
        )
    });
    let empty = bench.scene(&[Sheet::new(across(5000.0), true, 0)]);
    let mut mask_scenes = Vec::new();
    for bit in 0..8 {
        for front in [false, true] {
            let sheet = |away: f32| [Sheet::facing(across(WALL - away), front, true, 1 << bit)];
            let near = Scene {
                near: bench.scene(&sheet(5.0)),
                far: None,
            };
            let far = Scene {
                near: empty,
                far: Some(bench.scene(&sheet(400.0))),
            };
            mask_scenes.push((bit, front, near, far));
        }
    }

    let mut gaps = Vec::new();
    for (away, near) in gap_scenes {
        let sun = studio(near, sun_reads).shoot(&mut bench, &mut suns, &params, TOWARD_THE_SUN, 5);
        let guide = studio(near, guide_reads).shoot(&mut bench, &mut guides, &params, [0.0; 3], 5);
        gaps.push((away, sun, guide));
    }

    let mut masks = Vec::new();
    for (bit, front, near, far) in mask_scenes {
        let mut shot = |scene| {
            studio(scene, sun_reads).shoot(&mut bench, &mut suns, &params, TOWARD_THE_SUN, 5)
        };
        masks.push((bit, front, shot(near), shot(far)));
    }
    bench.list.close();
    bench.host.wait_for_t4_test(&[&bench.list]);
    let errors = debug_errors(&bench.host.device);
    assert!(errors.is_empty(), "{errors:#?}");

    for (away, sun, guide) in &gaps {
        assert!(
            sun.texels(Lane::Sun).iter().all(|&v| v == 0),
            "a blocker {away} m from the wall"
        );
        let mut strays = 0;
        for (i, found) in unhalf_all(&guide.texels(Lane::Guide))
            .into_iter()
            .enumerate()
        {
            let [x, y] = [column(i), row(i)].map(|p| at_wall(p) / WALL);
            let mirrored = away * (1.0 + x * x + y * y).sqrt();
            assert!(
                found > 0.5 * away && found < 2.0 * away,
                "{away} m, pixel {i}: {found} {mirrored}"
            );
            strays += usize::from((found / mirrored - 1.0).abs() >= 0.02);
        }
        assert!(
            strays <= 4,
            "{away} m: {strays} pixels leave the mirror direction"
        );
    }
    for (bit, front, near, far) in &masks {
        let near_blocks = 0xE5 >> bit & 1 != 0;
        let far_blocks = 0xA0 >> bit & 1 != 0 && !front;
        for (scene, shot, blocks) in [("near", near, near_blocks), ("far", far, far_blocks)] {
            let expected = if blocks { 0 } else { 255 };
            let seen = shot.texels(Lane::Sun);
            assert!(
                seen.iter().all(|&v| v == expected),
                "{scene} bit {bit}, front {front}: {:?}",
                &seen[..4]
            );
            let [_, _, _, total, dark_but_clear, ..] = shot.slot.counts();
            assert_eq!(
                (total, dark_but_clear),
                (16 * 2, if blocks { 0 } else { 16 }),
                "{scene} bit {bit}"
            );
        }
    }
}

#[test]
#[ignore = "needs a D3D12 host device"]
fn a_warmed_ring_hands_out_its_first_slots_without_making_any() {
    let host = crate::host::host().expect("D3D12 host");
    for lane in [Lane::Sun, Lane::Indirect, Lane::Guide] {
        let mut ring = Ring::new(lane, [64, 32], gpu::RING);
        ring.warm(host, 3).unwrap();
        assert_eq!(ring.made(), 3);
        ring.warm(host, 3).unwrap();
        assert_eq!(ring.made(), 3, "warming twice makes nothing");
        let list = host.new_list().unwrap();
        let slots: Vec<_> = (0..3)
            .map(|_| {
                let slot = ring.take(host).unwrap();
                slot.lend(&list);
                slot
            })
            .collect();
        assert_eq!(ring.made(), 3, "three frames in flight reuse the warmed slots");
        assert!(!Arc::ptr_eq(&slots[0], &slots[1]) && !Arc::ptr_eq(&slots[1], &slots[2]));
    }
    let mut short = Ring::new(Lane::Sun, [64, 32], 2);
    short.warm(host, 3).unwrap();
    assert_eq!(short.made(), 2, "a ring never grows past its cap");
}

#[test]
fn sun_rays_need_a_lit_sun_above_the_horizon() {
    use super::frontdoor::{KeyLight, skips_sun};
    let full = Params::of_profile(ProfileMode::Full);
    let noon = KeyLight {
        direction: [0.4277, -0.3309, 0.8412],
        radiance: [96660.14; 3],
        is_sun: true,
    };
    let skips = |light| skips_sun(&full, Some(light));
    assert!(!skips(noon));
    assert!(!skips_sun(&full, None), "an unreadable light is refused by the pass, not skipped");
    assert!(!skips(KeyLight { direction: [0.8, 0.5999, 0.01], ..noon }), "dawn still traces");
    assert!(skips(KeyLight { direction: [0.8, 0.6, 0.0], ..noon }));
    assert!(skips(KeyLight { direction: [0.4277, -0.3309, -0.8412], ..noon }));
    assert!(skips(KeyLight { is_sun: false, ..noon }), "the moon leaves the stock mask");
    assert!(skips(KeyLight { radiance: [0.0; 3], ..noon }));
    assert!(!skips(KeyLight { radiance: [0.0, 0.0, 1.0], ..noon }));
    assert!(!skips(KeyLight { radiance: [f32::NAN; 3], ..noon }));
    let below = KeyLight { direction: [0.0, 0.0, -1.0], ..noon };
    let shown = Params { sun_override: Override::One, ..full };
    assert!(!skips_sun(&shown, Some(below)), "an override is a debug view at any hour");
    assert!(!skips_sun(&Params::of_profile(ProfileMode::Lite), Some(below)), "no sun pass, nothing to skip");
}

#[test]
fn exhausted_ring_refuses_without_overwriting_a_pending_lease() {
    let mut slots = vec![Arc::new(5u64)];
    let full = gpu::free_or_new(&mut slots, 1, |_| false, |_| panic!("allocated over cap"));
    assert!(full.is_err());
    let free = gpu::free_or_new(&mut slots, 1, |_| true, |_| panic!("failed reuse")).unwrap();
    assert!(Arc::ptr_eq(&free, &slots[0]));
}

#[test]
fn guide_holes_misses_and_unknown_geometry_have_distinct_outcomes() {
    let src = include_str!("shaders/pt_guide_fill.hlsl");
    for guard in [
        "HOLE = 0.001",
        "stock > HOLE",
        "uncertain < t ? FOUND_UNKNOWN",
        "found == FOUND_NOTHING && Has(FAR_BOUND)",
        "found == FOUND_NOTHING) hit_out[px] = SKY_HIT",
        "reflect(-to_eye, N)",
        "0xD5u",
    ] {
        assert!(src.contains(guard), "{guard}");
    }
    let common = include_str!("shaders/pt_common.hlsli");
    assert!(common.contains("SKY_HIT       = 65504.0"));
    assert_eq!(unhalf(half(65504.)), 65504.);
    for (distance, expected) in [(129., 1.), (140., 0.5), (151., 0.)] {
        let t = ((distance - 130.) / 20.0f32).clamp(0., 1.);
        assert_eq!(1. - t * t * (3. - 2. * t), expected);
    }
}

#[test]
fn the_near_fade_follows_the_live_radius_and_ends_inside_it() {
    for reach in [0.25f32, 1.75, 12.0] {
        for radius in [32.0f32, 150.0, 200.0, 250.0, 300.0, 600.0, 4096.0] {
            let [begin, end, horizon] = NearSphere::of_live(Some(radius)).fade(reach);
            assert!([begin, end, horizon].iter().all(|v| v.is_finite()));
            assert!(0.0 < begin && begin < end, "{radius} {reach}: {begin} {end}");
            let farthest_origin = end * 1.0005 + 0.0018 * end + 0.015;
            assert!(farthest_origin + reach <= radius + 0.02, "{radius} {reach}: {end}");
            assert!(horizon > 0.0);
        }
    }
    let [begin, end, _] = NearSphere::of_live(Some(300.0)).fade(1.75);
    assert!(begin > 250.0 && end > 295.0, "a wider sphere is used in full: {begin} {end}");
    for unreadable in [None, Some(f32::NAN), Some(f32::INFINITY), Some(0.0), Some(-300.0), Some(1e9)] {
        assert_eq!(NearSphere::of_live(unreadable), NearSphere::of_live(Some(250.0)), "{unreadable:?}");
    }
}

#[test]
fn only_standalone_occlusion_sends_its_own_words() {
    let params = Params { contact_mask: 0x5A, gi_radius: 2.0, ..Params::default() };
    let near = NearSphere::of_live(Some(300.0));
    let lens = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0).title_lens(RENDER);
    let words = |standalone| Frame { standalone, ..frame(Lane::Indirect, lens, RENDER, &params) }.words();
    let (path_traced, alone) = (words(None), words(Some(near)));
    assert_eq!(
        path_traced[43..48],
        [0, 130.0f32.to_bits(), 150.0f32.to_bits(), 0, 0],
        "path tracing sends the edge of the near scene"
    );
    assert_eq!(path_traced[48..], [0; 8]);
    assert_eq!(path_traced[..44], alone[..44]);
    assert_eq!(alone[44..47], near.fade(2.0).map(f32::to_bits));
    assert_eq!(alone[47], 0x5A);
    assert_eq!(alone[48..50], [60.0f32.to_bits(), 90.0f32.to_bits()]);
    assert_eq!(alone[50..52], trace_size(RENDER));
    assert_eq!(alone[52..54], block_offset(77));
    assert_eq!(alone[54..56], [0, 0]);
}

#[test]
fn standalone_occlusion_settings_trace_the_indirect_lane_alone() {
    let loud = Params {
        enable_gi: false,
        enable_sun: true,
        enable_guide_fill: true,
        gi_bounce_strength: 0.75,
        gi_radius: 2.5,
        gi_strength: 0.6,
        ..Params::default()
    };
    let alone = loud.indirect_only();
    assert_eq!(
        alone,
        Params {
            enable_gi: true,
            enable_sun: false,
            enable_guide_fill: false,
            gi_bounce_strength: 0.0,
            ..loud
        }
    );
    assert_eq!(
        [Lane::Sun, Lane::Indirect, Lane::Guide].map(|lane| lane.enabled(&alone)),
        [false, true, false]
    );
    assert!(!alone.bounces());
    for (value, on) in [
        (None, false),
        (Some("0"), false),
        (Some("off"), false),
        (Some("maybe"), false),
        (Some("1"), true),
        (Some(" true "), true),
    ] {
        assert_eq!(super::config::boot_rtao(value), on, "{value:?}");
    }
}

#[test]
#[ignore = "requires a D3D12 device"]
fn pt_halfres_rtao_warm_allocates_no_full_outputs_and_off_detaches_histories() {
    use super::frontdoor;
    use crate::upscaler::control;
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::pt_halfres_rtao_warm_allocates_no_full_outputs_and_off_detaches_histories"),
        None,
        &[("LARP_STANDALONE_RTAO", Some("1")), ("LARP_PT_ENABLE_GI", Some("1"))],
        || {
            let _ = bench();
            assert!(frontdoor::install(|| Some((0, 500))));
            control::TAKEN.store(u64::from(control::DLSS) << control::UPSCALER_SHIFT, std::sync::atomic::Ordering::Release);
            super::set_rtao_half_res_enabled(true);
            frontdoor::publish();
            frontdoor::on_frame_reset(false);
            assert_eq!(frontdoor::indirect_owner(), Some(super::config::Owner::Rtao), "{:?}", frontdoor::rtao_held());
            let size = [SIDE; 2];
            super::warm_targets(size);
            let (full, half) = super::reset_memory();
            assert_eq!(full, [0; 2]);
            assert_eq!(half[0], 2);

            let history = || {
                let mut state = super::HALF_AO_STATE.lock().unwrap();
                let (_, history) = state.as_mut().unwrap();
                let step = history.advance(frontdoor::current_epoch(), super::switches::rtao_half_epoch(), false);
                [step.curr, step.prev]
            };
            let before = history();
            frontdoor::on_frame_reset(false);
            super::warm_targets(size);
            let after = history();
            assert!(before.iter().all(|resident| after.contains(resident)));

            frontdoor::ask_rtao(false).unwrap();
            assert_eq!(super::reset_memory().1[0], 2);
            frontdoor::on_frame_reset(false);
            assert_eq!(super::reset_memory(), ([0; 2], [0; 2]));
        },
    );
}

#[test]
fn standalone_occlusion_runs_without_path_tracing_and_yields_to_it() {
    use super::frontdoor;
    use crate::upscaler::control;
    fn view() -> Option<(u32, u64)> {
        Some((0, 500))
    }
    fn answered_by(upscaler: u32) {
        control::TAKEN.store(u64::from(upscaler) << control::UPSCALER_SHIFT, std::sync::atomic::Ordering::Release);
    }
    #[track_caller]
    fn nothing_but_indirect_light() {
        assert!(frontdoor::owns_indirect() && !frontdoor::is_active(),
            "owner={:?} rtao_held={:?}", frontdoor::indirect_owner(), frontdoor::rtao_held());
        assert_eq!(frontdoor::lighting_enabled(500), [true, false]);
        let noon = super::KeyLight {
            direction: [0.0, 0.0, 1.0],
            radiance: [1.0; 3],
            is_sun: true,
        };
        assert_eq!(frontdoor::lighting_policy(500, Some(noon)), [true, false]);
        assert!(!frontdoor::reads_material(), "standalone occlusion with DLSS SR captures no RR guides");
    }
    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::standalone_occlusion_runs_without_path_tracing_and_yields_to_it"
        ),
        None,
        &[
            ("LARP_PT_LITE", None),
            ("LARP_PT_ENABLE_GI", Some("0")),
            ("LARP_PT_ENABLE_SUN", Some("1")),
            ("LARP_STANDALONE_RTAO", Some("1")),
        ],
        || {
            assert!(frontdoor::ask_rtao(true).is_err(), "the hooks are not there yet");
            assert!(!frontdoor::rtao_asked() && !frontdoor::owns_indirect());
            assert!(frontdoor::install(view));
            answered_by(control::OWN);
            frontdoor::publish();
            assert_eq!(frontdoor::runtime_mode(), 0);
            for _ in 0..2 {
                assert_eq!(frontdoor::rtao_held(), Some("standalone RTAO needs DLSS, DLAA, FSR or XeSS running"));
                assert!(!frontdoor::owns_indirect() && frontdoor::indirect_owner().is_none());
                assert!(!frontdoor::wants_targets() && !frontdoor::wants_lighting());
                assert_eq!(frontdoor::lighting_enabled(500), [false, false]);
                assert_eq!(frontdoor::lighting_policy(500, None), [false, false]);
                frontdoor::on_frame_reset(false);
            }
            answered_by(control::DLSS);
            nothing_but_indirect_light();

            frontdoor::on_frame_reset(false);
            nothing_but_indirect_light();

            frontdoor::ask_mode(1).unwrap();
            nothing_but_indirect_light();
            frontdoor::on_frame_reset(true);
            assert_eq!(frontdoor::runtime_mode(), 1);
            assert_eq!(frontdoor::rtao_held(), Some("path tracing already traces the indirect light"));
            assert!(matches!(frontdoor::indirect_owner(), Some(super::config::Owner::PathTracing(1))));

            frontdoor::on_frame_reset(false);
            assert!(frontdoor::suspended().is_some(), "path tracing waits for ray reconstruction");
            nothing_but_indirect_light();

            let epoch = frontdoor::current_epoch();
            frontdoor::ask_rtao(false).unwrap();
            nothing_but_indirect_light();
            assert_eq!(frontdoor::rtao_held(), None);
            frontdoor::on_frame_reset(false);
            assert!(frontdoor::current_epoch() > epoch);
            assert!(!frontdoor::owns_indirect() && frontdoor::indirect_owner().is_none());
            assert!(!frontdoor::wants_targets() && !frontdoor::wants_lighting());
            assert_eq!(frontdoor::lighting_policy(500, None), [false, false]);

            frontdoor::ask_rtao(true).unwrap();
            assert!(!frontdoor::owns_indirect(), "it starts at the frame reset");
            frontdoor::on_frame_reset(false);
            nothing_but_indirect_light();
        },
    );
}

#[test]
fn gi_passthrough_converts_rgb9e5_to_rgba16f_without_tlas() {
    let mut bench = bench();
    let size = [SIDE; 2];
    let stock_fmt = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    let stock = bench.picture(stock_fmt, |x, y| {
        shared_exponent([64 + x as u32 * 8, 128 + y as u32 * 4, 256], 18).to_vec()
    });
    let depth = bench.picture(DXGI_FORMAT_R32_TYPELESS, |_, _| 0.0f32.to_le_bytes().to_vec());
    let normal = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![0, 0, 0, 255]);
    let reads = [
        Source::new(&depth, gpu::depth_view, size).unwrap(),
        Source {
            resource: &normal,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
        },
        Source {
            resource: &stock,
            format: stock_fmt,
        },
    ];
    let passes = test_passes(&bench.host.device);
    let out = super::dispatch_gi_passthrough_with(&bench.list, size, reads, None, Some(&passes))
        .expect("0-ray GI pass-through must succeed without TLAS");
    let data = bench.read_back(&out, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let host = bench.host;
    bench.list.close();
    host.wait_for_t4_test(&[&bench.list]);
    let got_bytes = texels(data, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let got = unhalf_all(&got_bytes);
    for y in 0..SIDE as usize {
        for x in 0..SIDE as usize {
            let expected = from_shared_exponent(&shared_exponent(
                [64 + x as u32 * 8, 128 + y as u32 * 4, 256],
                18,
            ));
            let base = (y * SIDE as usize + x) * 4;
            for c in 0..3 {
                assert!(
                    (got[base + c] - expected[c]).abs() < 1e-3,
                    "({x},{y}) ch {c}: got {} expected {}",
                    got[base + c],
                    expected[c]
                );
            }
        }
    }
}

#[test]
fn refusal_variants_have_distinct_indices() {
    let all = [
        super::Refusal::NoContext,
        super::Refusal::NoView,
        super::Refusal::NoTarget,
        super::Refusal::GiGatesOff,
        super::Refusal::NoScene,
        super::Refusal::TlasUnready,
        super::Refusal::Format,
        super::Refusal::Surface,
        super::Refusal::Layout,
        super::Refusal::SunDir,
        super::Refusal::BounceUnwired,
        super::Refusal::Dispatch,
    ];
    for (i, r) in all.iter().enumerate() {
        assert_eq!(*r as usize, i);
    }
}

#[test]
fn ticket_pairs_after_material_and_guards_dry_overwrite() {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static VP: AtomicU32 = AtomicU32::new(0);
    static ID: AtomicU64 = AtomicU64::new(1);
    fn view() -> Option<(u32, u64)> {
        Some((VP.load(Relaxed), ID.load(Relaxed)))
    }
    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::ticket_pairs_after_material_and_guards_dry_overwrite"
        ),
        None,
        &[("LARP_PT_LITE", Some("1"))],
        || {
            assert!(super::install(view));
            assert!(!super::is_installed(), "a reserved view alone does not offer path tracing");
            super::publish();
            let frame_for = |depth| crate::upscaler::TitleFrame {
                camera: None,
                render: [64, 64],
                output_size: [64, 64],
                depth,
                jitter: [0.25, -0.25],
                reset: false,
                color: 0,
                vectors: 0,
                exposure: 0,
                scene_exposure: 0,
                output: 0,
                near: 0.1,
                far: 1000.0,
                vectors_scale: [1.0, 1.0],
                frame_ms: 16.0,
                pre_exposure: 1.0,
                vfov_rad: 1.0,
                readable: [false; 4],
            };
            let mat = |viewport, depth, coat, flags| super::Material {
                viewport,
                size: [64, 64],
                ids: [depth, coat, flags],
                index: 0,
            };
            let stream = crate::rrdecode::frontdoor::GuideStream::default;

            VP.store(0, Relaxed);
            ID.store(10, Relaxed);
            let m0 = mat(0, 100, 101, 102);
            super::read_wet(|| Some(m0));
            let t0 = super::ticket(&frame_for(100), false).expect("ticket before material");
            assert!(unsafe { super::frontdoor::store_material(0, 10, 0, m0, Some(stream())) });
            let w0 = super::claim(t0).expect("claim pairs after material");
            assert!(w0.wet.is_some() && w0.readable);

            ID.store(11, Relaxed);
            let t1 = super::ticket(&frame_for(100), false).expect("ticket for 11");
            let before = super::frontdoor::pairing_counts();
            ID.store(12, Relaxed);
            assert!(unsafe { super::frontdoor::store_material(0, 12, 0, m0, Some(stream())) });
            assert!(super::claim(t1).is_none());
            let after = super::frontdoor::pairing_counts();
            assert_eq!(after.0, before.0 + 1);

            VP.store(1, Relaxed);
            ID.store(20, Relaxed);
            let m1 = mat(1, 200, 201, 202);
            super::read_wet(|| Some(m1));
            let t_vp1 = super::ticket(&frame_for(200), false).expect("ticket vp1");
            assert!(unsafe { super::frontdoor::store_material(1, 20, 0, m1, Some(stream())) });
            let epoch = super::current_epoch();
            super::begin(0);
            assert_eq!(super::current_epoch(), epoch);
            let w1 = super::claim(t_vp1).expect("begin(0) preserves slot 1");
            assert!(w1.wet.is_some());

            VP.store(0, Relaxed);
            ID.store(30, Relaxed);
            super::read_wet(|| Some(m0));
            let t30 = super::ticket(&frame_for(100), false).expect("ticket 30");
            assert!(unsafe { super::frontdoor::store_material(0, 30, 0, m0, Some(stream())) });
            let dry = mat(0, 100, 0, 0);
            assert!(unsafe { super::frontdoor::store_material(0, 30, 0, dry, None) });
            let w30 = super::claim(t30).expect("dry material must not overwrite wet");
            assert!(w30.wet.is_some());

            ID.store(31, Relaxed);
            let before_unreadable = super::frontdoor::pairing_counts().1;
            let t31 = super::ticket(&frame_for(100), false).expect("ticket 31 without read_wet");
            assert!(unsafe { super::frontdoor::store_material(0, 31, 0, m0, Some(stream())) });
            let w31 = super::claim(t31).expect("claim 31");
            assert!(w31.wet.is_none());
            assert_eq!(super::frontdoor::pairing_counts().1, before_unreadable + 1);
        },
    );
}

#[test]
fn all_six_pt_mode_transitions_and_stale_epoch_fallback_rejection() {
    use super::config::profile_vars;
    use super::frontdoor;

    assert!(profile_vars(ProfileMode::Off).is_none());
    let lite_vars = profile_vars(ProfileMode::Lite).expect("lite vars");
    assert!(lite_vars.contains(&("LARP_PT_ENABLE_GI", "1")));
    assert!(lite_vars.contains(&("LARP_PT_ENABLE_GUIDE_FILL", "1")));
    assert!(lite_vars.contains(&("LARP_PT_ENABLE_SUN", "0")));
    assert!(lite_vars.contains(&("LARP_PT_GI_BOUNCE_STRENGTH", "0")));
    let full_vars = profile_vars(ProfileMode::Full).expect("full vars");
    assert!(full_vars.contains(&("LARP_PT_ENABLE_SUN", "1")));
    assert!(full_vars.contains(&("LARP_PT_GI_BOUNCE_STRENGTH", "0.75")));

    let off = Params::of_profile(ProfileMode::Off);
    assert!(!off.enable_gi && !off.enable_guide_fill && !off.enable_sun && off.gi_bounce_strength == 0.0);
    let lite = Params::of_profile(ProfileMode::Lite);
    assert_eq!(lite, Params::default());
    let full = Params::of_profile(ProfileMode::Full);
    assert!(full.enable_gi && full.enable_guide_fill && full.enable_sun && full.gi_bounce_strength == 0.75);

    fn dummy_view() -> Option<(u32, u64)> {
        Some((0, 77))
    }
    assert_eq!(frontdoor::ask_mode(2), Err("path tracing hooks are not installed for this build"));
    assert_eq!(frontdoor::last_error(), Some("path tracing hooks are not installed for this build"));
    assert_eq!(frontdoor::suspended(), None, "a refused request leaves nothing asked for");
    let _ = frontdoor::install(dummy_view);
    frontdoor::publish();
    assert!(frontdoor::is_installed());

    let pairs = [(0u8, 1u8), (1, 2), (2, 0), (0, 2), (2, 1), (1, 0)];
    for (from, to) in pairs {
        frontdoor::ask_mode(from).expect("ask from");
        frontdoor::on_frame_reset(true);
        assert_eq!(frontdoor::runtime_mode(), from);
        assert_eq!(frontdoor::is_active(), from != 0);

        let before_epoch = frontdoor::current_epoch();
        frontdoor::ask_mode(to).expect("ask to");
        assert_eq!(frontdoor::runtime_mode(), from, "the running mode waits for the frame reset");
        assert_eq!(frontdoor::suspended(), None, "a queued reset is not a suspension");
        frontdoor::on_frame_reset(true);
        assert!(frontdoor::current_epoch() > before_epoch);
        assert_eq!(frontdoor::runtime_mode(), to);
        assert_eq!(frontdoor::is_active(), to != 0);
    }

    frontdoor::ask_mode(2).expect("enable full");
    frontdoor::on_frame_reset(true);
    let stale_epoch = frontdoor::current_epoch();
    let frame = crate::upscaler::TitleFrame {
        camera: None,
        color: 1,
        depth: 42,
        vectors: 2,
        exposure: 3,
        scene_exposure: 0,
        output: 4,
        jitter: [0.25, -0.25],
        vectors_scale: [1.0, 1.0],
        render: [1280, 720],
        output_size: [1280, 720],
        frame_ms: 16.6,
        pre_exposure: 1.0,
        reset: false,
        near: 0.1,
        far: 1000.0,
        vfov_rad: 1.0,
        readable: [true; 4],
    };
    let stale_ticket = frontdoor::ticket(&frame, false).expect("ticket");
    assert_eq!(stale_ticket.epoch, stale_epoch);

    frontdoor::on_frame_reset(false);
    assert_eq!(frontdoor::runtime_mode(), 0, "RR suspension must suspend effective PT");
    let (asked, why) = frontdoor::suspended().expect("the suspension is reported");
    assert_eq!(asked, 2, "temporary RR suspension keeps saved preference");
    assert_eq!(why, "path tracing needs DLSS Ray Reconstruction running");
    assert_eq!(frontdoor::last_error(), Some(why));
    assert!(frontdoor::current_epoch() > stale_epoch);

    let (_, _, refused_before) = frontdoor::pairing_counts();
    assert!(frontdoor::claim(stale_ticket.clone()).is_none(), "stale-epoch ticket must be rejected");
    let (_, _, refused_after) = frontdoor::pairing_counts();
    assert!(refused_after > refused_before);

    assert_ne!(stale_ticket.epoch, frontdoor::current_epoch(), "stale ticket epoch must differ after reset");

    frontdoor::on_frame_reset(true);
    assert_eq!(frontdoor::runtime_mode(), 2, "healthy RR reset restores saved Full preference");
    frontdoor::ask_mode(0).expect("return off");
    frontdoor::on_frame_reset(true);
    assert_eq!(frontdoor::runtime_mode(), 0);
}

#[test]
fn settings_are_read_again_as_soon_as_another_owner_counts_the_frames() {
    let settings = Settings::new("clock");
    settings.write("gi_radius = 2.0", 1);
    let mut watched = Watched::boot(Some(settings.0.clone()), |_| None, 900_000);
    assert_eq!(watched.poll(900_001, ProfileMode::Lite).gi_radius, 2.0);
    settings.write("gi_radius = 3.0", 2);
    assert_eq!(watched.poll(900_002, ProfileMode::Lite).gi_radius, 2.0, "the same clock waits for its poll");
    assert_eq!(watched.poll(12, ProfileMode::Lite).gi_radius, 3.0, "a lower clock is another owner's");
    settings.write("gi_radius = 4.0", 3);
    assert_eq!(watched.poll(13, ProfileMode::Lite).gi_radius, 3.0);
    assert_eq!(watched.poll(12 + POLL_FRAMES, ProfileMode::Lite).gi_radius, 4.0);
}

const NO_PT_VARS: [(&str, Option<&str>); 8] = [
    ("LARP_PT_GI_ONLY", None),
    ("LARP_PT_LITE", None),
    ("LARP_PT_ENABLE_SUN", None),
    ("LARP_PT_GI_BOUNCE_STRENGTH", None),
    ("LARP_STANDALONE_RTAO", None),
    ("LARP_PT_REAL_BOUNCE", None),
    ("LARP_PT_UNCAPPED_LIGHTS", None),
    ("LARP_PT_HIT_PROBE", None),
];

fn answered_by(upscaler: u32) {
    use crate::upscaler::control;
    control::TAKEN.store(u64::from(upscaler) << control::UPSCALER_SHIFT, std::sync::atomic::Ordering::Release);
}

fn leave_producer_state() {
    super::publish_hit_scene(super::PinnedHitScene {
        generation: 7,
        reset_epoch: super::current_epoch(),
        ..Default::default()
    });
    assert!(super::lights::publish_pc_lights(vec![Default::default()], [0.0; 3], 7, 1));
}

fn producer_state_left() -> [bool; 2] {
    [super::pinned_hit_scene().is_some(), super::lights::staged_lights().is_some()]
}

#[test]
fn nothing_is_traced_or_collected_by_default() {
    use super::frontdoor;
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::nothing_is_traced_or_collected_by_default"),
        None,
        &NO_PT_VARS,
        || {
            assert!(frontdoor::install(|| Some((0, 500))));
            answered_by(crate::upscaler::control::DLSS_RR);
            frontdoor::publish();
            super::hit_scene_hooked();
            super::lights_hooked();
            leave_producer_state();
            for _ in 0..2 {
                assert_eq!(frontdoor::runtime_mode(), 0);
                assert!(!frontdoor::owns_indirect() && !frontdoor::switch_pending());
                assert!(!super::hit_scene_needed() && !super::uncapped_lights_enabled());
                assert_eq!([frontdoor::suspended().map(|(_, why)| why), frontdoor::rtao_held(), frontdoor::gi_only_held()], [None; 3]);
                frontdoor::on_frame_reset(true);
            }
            assert!(super::lights::staged_lights().is_some(), "a frame reset alone keeps the copied lights");
        },
    );
}

#[test]
fn standalone_pt_gi_switches_live_and_gives_rtao_back_but_ends_path_tracing() {
    use super::{config::Owner, frontdoor};
    use crate::upscaler::control;
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::standalone_pt_gi_switches_live_and_gives_rtao_back_but_ends_path_tracing"),
        None,
        &NO_PT_VARS,
        || {
            assert!(frontdoor::ask_gi_only(true).is_err(), "the hooks are not there yet");
            assert!(frontdoor::install(|| Some((0, 500))));
            answered_by(control::DLSS_RR);
            frontdoor::publish();
            assert!(frontdoor::ask_gi_only(true).is_err(), "the hit records are not hooked");
            assert!(!super::gi_only_asked() && !frontdoor::switch_pending());
            super::hit_scene_hooked();

            for before in [None, Some(Owner::Rtao), Some(Owner::PathTracing(1)), Some(Owner::PathTracing(2))] {
                frontdoor::ask_rtao(before == Some(Owner::Rtao)).unwrap();
                let mode = if let Some(Owner::PathTracing(mode)) = before { mode } else { 0 };
                frontdoor::ask_mode(mode).unwrap();
                frontdoor::on_frame_reset(true);
                assert_eq!(frontdoor::indirect_owner(), before);

                leave_producer_state();
                let epoch = frontdoor::current_epoch();
                frontdoor::ask_gi_only(true).unwrap();
                assert!(frontdoor::switch_pending());
                assert_eq!(frontdoor::indirect_owner(), before, "it starts at the frame reset");
                assert!(super::hit_scene_needed() && super::uncapped_lights_enabled(), "its producers start at once");
                assert_eq!(producer_state_left(), [false; 2]);
                assert_eq!(frontdoor::gi_only_held(), None);

                frontdoor::on_frame_reset(true);
                assert!(frontdoor::current_epoch() > epoch && !frontdoor::switch_pending());
                assert_eq!(frontdoor::indirect_owner(), Some(Owner::GiOnly));
                assert!(frontdoor::gi_only_running() && !frontdoor::rtao_running() && !frontdoor::is_active());
                assert_eq!(frontdoor::lighting_policy(500, None), [true, false]);
                assert_eq!(frontdoor::suspended(), None, "path tracing is off, not waiting");
                assert_eq!(frontdoor::rtao_held().is_some(), before == Some(Owner::Rtao));

                answered_by(control::OWN);
                assert!(!frontdoor::gi_only_running() && frontdoor::gi_only_held().is_some());
                answered_by(control::DLSS_RR);

                leave_producer_state();
                frontdoor::ask_gi_only(false).unwrap();
                assert!(frontdoor::switch_pending() && frontdoor::gi_only_running());
                assert!(super::hit_scene_needed(), "its producers run until it stops");
                assert_eq!(producer_state_left(), [true; 2]);
                frontdoor::on_frame_reset(true);
                assert_eq!(frontdoor::indirect_owner(), before.filter(|owner| *owner == Owner::Rtao));
                assert!(!frontdoor::switch_pending() && !super::uncapped_lights_enabled());
                assert!(!super::hit_scene_needed());
                assert_eq!(producer_state_left(), [false; 2]);
            }

            frontdoor::ask_gi_only(false).unwrap();
            assert!(!frontdoor::switch_pending(), "asking for what runs needs no reset");
        },
    );
}

#[test]
fn the_last_of_path_tracing_and_standalone_gi_asked_for_is_the_only_one_asked_for() {
    use super::{config::Owner, frontdoor};
    use crate::upscaler::control;
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::the_last_of_path_tracing_and_standalone_gi_asked_for_is_the_only_one_asked_for"),
        None,
        &NO_PT_VARS,
        || {
            assert!(frontdoor::install(|| Some((0, 500))));
            answered_by(control::DLSS_RR);
            super::hit_scene_hooked();
            frontdoor::publish();
            assert!(!frontdoor::light_tracing_asked());
            for (mode, reset_between) in [(1, true), (2, true), (1, false), (2, false)] {
                frontdoor::ask_gi_only(true).unwrap();
                if reset_between {
                    frontdoor::on_frame_reset(true);
                    assert_eq!(frontdoor::indirect_owner(), Some(Owner::GiOnly));
                }
                frontdoor::ask_mode(0).unwrap();
                assert!(super::gi_only_asked(), "path tracing off leaves it alone");
                frontdoor::ask_mode(mode).unwrap();
                assert!(!super::gi_only_asked() && frontdoor::light_tracing_asked() && frontdoor::switch_pending());
                frontdoor::on_frame_reset(true);
                assert_eq!(frontdoor::indirect_owner(), Some(Owner::PathTracing(mode)));
                assert_eq!(frontdoor::suspended(), None);

                frontdoor::ask_gi_only(true).unwrap();
                assert!(super::gi_only_asked() && frontdoor::switch_pending());
                frontdoor::on_frame_reset(true);
                assert_eq!((frontdoor::indirect_owner(), frontdoor::runtime_mode()), (Some(Owner::GiOnly), 0));
                assert_eq!(frontdoor::suspended(), None);
                frontdoor::ask_gi_only(false).unwrap();
                frontdoor::on_frame_reset(true);
                assert!(!frontdoor::owns_indirect() && !frontdoor::light_tracing_asked());
            }
        },
    );
}

#[test]
fn a_reset_drops_the_hit_scene_whose_ring_the_title_frees() {
    use super::frontdoor;
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::a_reset_drops_the_hit_scene_whose_ring_the_title_frees"),
        None,
        &NO_PT_VARS,
        || {
            super::hit_scene_hooked();
            super::set_real_bounce(true).unwrap();
            for reset in [frontdoor::reset, || frontdoor::on_frame_reset(true), || frontdoor::on_frame_reset(false)] {
                leave_producer_state();
                frontdoor::clear_work();
                assert!(super::pinned_hit_scene().is_some(), "only a reset frees the ring");
                reset();
                assert_eq!(super::pinned_hit_scene().map(|scene| scene.generation), None);
                assert!(super::hit_scene_needed(), "the next frame captures it again");
            }
        },
    );
}

#[test]
fn bounce_and_light_switches_are_live_and_leave_nothing_behind() {
    use super::frontdoor;
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::bounce_and_light_switches_are_live_and_leave_nothing_behind"),
        None,
        &NO_PT_VARS,
        || {
            assert!(super::set_real_bounce(true).is_err() && super::set_uncapped_lights(true).is_err());
            assert!(!super::real_bounce_asked() && !super::uncapped_lights_asked());
            super::set_real_bounce(false).unwrap();
            super::set_uncapped_lights(false).unwrap();
            super::hit_scene_hooked();
            super::lights_hooked();
            for on in [true, false, true, false] {
                leave_producer_state();
                super::set_real_bounce(on).unwrap();
                assert_eq!([super::real_bounce_asked(), super::hit_scene_needed()], [on; 2]);
                assert!(!super::uncapped_lights_enabled());
                assert_eq!(producer_state_left(), [false, true], "only the hit scene is dropped");
                leave_producer_state();
                super::set_real_bounce(on).unwrap();
                assert_eq!(producer_state_left(), [true; 2], "asking again drops nothing");
            }
            for on in [true, false, true, false] {
                leave_producer_state();
                super::set_uncapped_lights(on).unwrap();
                assert_eq!([super::uncapped_lights_asked(), super::uncapped_lights_enabled()], [on; 2]);
                assert!(!super::hit_scene_needed());
                assert_eq!(producer_state_left(), [true, false], "only the lights are dropped");
            }
            assert!(!frontdoor::switch_pending(), "neither waits for a frame reset");
        },
    );
}

#[test]
fn standalone_pt_gi_owns_only_diffuse_even_with_full_pt_and_rtao_configured() {
    use super::{config, frontdoor};
    use crate::upscaler::control;

    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::standalone_pt_gi_owns_only_diffuse_even_with_full_pt_and_rtao_configured"
        ),
        None,
        &[
            ("LARP_PT_GI_ONLY", Some("1")),
            ("LARP_PT_LITE", Some("1")),
            ("LARP_PT_ENABLE_SUN", Some("1")),
            ("LARP_PT_GI_BOUNCE_STRENGTH", Some("0")),
            ("LARP_STANDALONE_RTAO", Some("1")),
            ("LARP_PT_REAL_BOUNCE", None),
            ("LARP_PT_UNCAPPED_LIGHTS", None),
        ],
        || {
            assert!(frontdoor::install(|| Some((0, 500))));
            control::TAKEN.store(
                u64::from(control::OWN) << control::UPSCALER_SHIFT,
                std::sync::atomic::Ordering::Release,
            );
            frontdoor::publish();
            assert!(!frontdoor::owns_indirect());
            assert!(super::real_bounce_enabled());
            assert!(super::uncapped_lights_enabled());
            assert_eq!(frontdoor::suspended(), None);

            for (upscaler, rr_active) in [(control::DLSS, false), (control::DLSS_RR, true)] {
                control::TAKEN.store(
                    u64::from(upscaler) << control::UPSCALER_SHIFT,
                    std::sync::atomic::Ordering::Release,
                );
                frontdoor::on_frame_reset(rr_active);
                assert_eq!(frontdoor::indirect_owner(), Some(config::Owner::GiOnly));
                assert!(!frontdoor::is_active());
                assert_eq!(frontdoor::lighting_policy(500, None), [true, false]);
                let params = config::current(500, config::Owner::GiOnly);
                assert!(!params.enable_guide_fill && params.bounces());
            }
        },
    );
}

fn read_back_sized(
    bench: &mut Bench,
    picture: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Vec<u8> {
    let layout = footprint_of(size, format);
    let bytes = u64::from(layout.Footprint.RowPitch * size[1]);
    let (buffer, data) = bench
        .host
        .shared_buffer(crate::hostmem::Pool::ReadBack, bytes)
        .unwrap();
    let (list, source) = (bench.list.list(), D3D12_RESOURCE_STATE_COPY_SOURCE);
    unsafe { list.ResourceBarrier(&[crate::host::transition(picture, gpu::READ, source)]) };
    bench.copy(laid_out(&buffer, layout), whole(picture));
    unsafe { list.ResourceBarrier(&[crate::host::transition(picture, source, gpu::READ)]) };
    bench.alive.push(buffer);
    bench.list.close();
    bench.host.wait_for_t4_test(&[&bench.list]);
    let pitch = layout.Footprint.RowPitch as usize;
    let row = size[0] as usize * texel_bytes(format);
    (0..size[1] as usize)
        .flat_map(|y| unsafe { std::slice::from_raw_parts(data.add(y * pitch), row) }.to_vec())
        .collect()
}

fn make_uav_target(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            gpu::READ,
            None,
            &mut made,
        )
    }
    .unwrap();
    made.unwrap()
}

fn half_res_passes(device: &ID3D12Device) -> (gpu::Pass, gpu::Pass) {
    let trace = gpu::make_single_pass(device, gpu::AO_TRACE_SHADER).expect("ao trace pipeline");
    let apply = gpu::make_single_pass(device, gpu::AO_APPLY_SHADER).expect("ao apply pipeline");
    (trace, apply)
}

fn run_half_res_frame(
    bench: &mut Bench,
    trace_pass: &gpu::Pass,
    apply_pass: &gpu::Pass,
    ring: &mut gpu::HalfAoRing,
    history: &mut gpu::HalfAoHistory,
    reads: [Source<'_>; 3],
    out_target: &ID3D12Resource,
    scene: Scene,
    lens: Lens,
    size: [u32; 2],
    params: &Params,
    frame_index: u32,
    epoch: u64,
    half_epoch: u64,
    rr_denoising: bool,
    near_radius: f32,
) -> Arc<gpu::HalfAoSlot> {
    let trace_sz = trace_size(size);
    let step = history.advance(epoch, half_epoch, rr_denoising);
    let slot = ring.take(bench.host).expect("free half-res slot");
    let mut bound = 0u32;
    if step.use_history {
        bound |= AO_SR_HISTORY | ((step.prior_frames & 15) << AO_HISTORY_SHIFT);
    }
    let half_params = params.rtao_half_params();
    let f = Frame {
        lane: Lane::Indirect,
        lens,
        size,
        to_sun: [0.0; 3],
        sun_color: [0.0; 3],
        bound,
        index: frame_index,
        seconds: 0.0,
        params: &half_params,
        shifts: Shifts::default(),
        near_radius,
        eye: None,
        standalone: Some(NearSphere::of_live(Some(near_radius))),
    };
    let (trace_views, apply_views) = slot
        .bind_own_views(
            bench.list.list(),
            reads,
            &step.prev,
            &step.curr,
            out_target,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        )
        .expect("half-res private views");
    let dispatch = gpu::HalfAoDispatch {
        trace_pass,
        apply_pass,
        slot: &slot,
        trace_views,
        apply_views,
        scene,
        prev_half: &step.prev,
        curr_half: &step.curr,
        out_target,
        out_needs_barrier: true,
        size,
        trace_size: trace_sz,
        words: f.words(),
    };
    dispatch.keep(&bench.list);
    dispatch.encode(&bench.list);
    slot.lend(&bench.list);
    slot
}

fn corner_reference_occlusion(dist_x: f64, radius: f64) -> f64 {
    const N: usize = 64;
    let smooth = |a: f64, b: f64, x: f64| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut sum = 0.0;
    for iy in 0..N {
        let u1 = (iy as f64 + 0.5) / N as f64;
        let r = u1.sqrt();
        let cosine = (1.0 - u1).max(0.0).sqrt();
        let h_weight = smooth(0.0, 0.1, cosine);
        for ix in 0..N {
            let u2 = (ix as f64 + 0.5) / N as f64;
            let phi = std::f64::consts::TAU * u2;
            let dx = r * phi.cos();
            if dx < -1e-9 {
                let t = dist_x / (-dx);
                if t >= 0.02 && t < radius {
                    sum += (1.0 - smooth(0.05, radius, t)) * h_weight;
                }
            }
        }
    }
    sum / (N * N) as f64
}

#[test]
fn pt_halfres_rtao_four_offsets_cover_every_pixel() {
    let mut seen = [[false; 2]; 2];
    for frame_idx in 0..4u32 {
        let [ox, oy] = block_offset(frame_idx);
        assert!(ox < 2 && oy < 2);
        seen[ox as usize][oy as usize] = true;
    }
    assert_eq!(seen, [[true; 2]; 2]);

    let odd = [129u32, 73u32];
    let ts = trace_size(odd);
    assert_eq!(ts, [65, 37]);
    let mut covered = vec![false; (odd[0] * odd[1]) as usize];
    for frame_idx in 0..4u32 {
        let [ox, oy] = block_offset(frame_idx);
        for by in 0..ts[1] {
            for bx in 0..ts[0] {
                let px = (bx * 2 + ox).min(odd[0] - 1);
                let py = (by * 2 + oy).min(odd[1] - 1);
                covered[(py * odd[0] + px) as usize] = true;
            }
        }
    }
    assert!(covered.iter().all(|&c| c));

    let params = Params::default();
    let near = NearSphere::of_live(Some(250.0));
    let lens = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0).title_lens(odd);
    for frame_idx in 0..4u32 {
        let words = Frame {
            index: frame_idx,
            standalone: Some(near),
            ..frame(Lane::Indirect, lens, odd, &params)
        }
        .words();
        assert_eq!(&words[50..52], &ts);
        assert_eq!(&words[52..54], &BLOCK_OFFSETS[frame_idx as usize]);
        assert_eq!(&words[54..56], &[0, 0]);
    }
    let small_near = NearSphere::of_live(Some(64.0));
    let clamped = small_near.ao_receiver_fade(1.5, 60.0, 90.0);
    assert!(clamped[0] < clamped[1] && clamped[1] < 64.0);
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_halfres_rtao_flat_plane_gives_zero_occlusion() {
    let mut bench = bench();
    let host = bench.host;
    let (trace_pass, apply_pass) = half_res_passes(&host.device);
    let size = [SIDE; 2];
    let camera = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0);
    let lens = camera.title_lens(size);
    let [num, mul, add] = lens.depth;
    let wall_depth = (num / WALL - add) / mul;
    let depth = bench.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |_, _| {
        wall_depth.to_le_bytes().to_vec()
    });
    let normal = bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
        vec![0xAB, 0x00, 0x08, 0x00]
    });
    let stock_val = [0.6f32, 0.4, 0.25, 0.75];
    let stock = bench.sized_picture(size, DXGI_FORMAT_R16G16B16A16_FLOAT, |_, _| {
        halves(stock_val)
    });
    let behind = Sheet::new(half_plane(25.0, -50.0, 50.0), true, 0xDA);
    let near = bench.scene(&[behind]);
    let out_target = make_uav_target(&host.device, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let mut ring = gpu::HalfAoRing::new(size, 4);
    let mut history = gpu::HalfAoHistory::new(&host.device, trace_size(size)).unwrap();
    let reads = [
        Source::new(&depth, gpu::depth_view, size).unwrap(),
        Source {
            resource: &normal,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
        },
        Source {
            resource: &stock,
            format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        },
    ];
    let slot = run_half_res_frame(
        &mut bench,
        &trace_pass,
        &apply_pass,
        &mut ring,
        &mut history,
        reads,
        &out_target,
        Scene { near, far: None },
        lens,
        size,
        &Params::default(),
        0,
        1,
        1,
        true,
        250.0,
    );
    let raw = read_back_sized(&mut bench, &out_target, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let errors = debug_errors(&host.device);
    assert!(errors.is_empty(), "{errors:#?}");
    let pixels = unhalf_all(&raw);
    let expected = unhalf_all(&halves(stock_val));
    for i in 0..(size[0] * size[1]) as usize {
        let got = &pixels[i * 4..i * 4 + 4];
        assert_eq!(got, expected.as_slice(), "pixel {i}");
    }
    let counts = slot.counts();
    let total_blocks = (size[0].div_ceil(2) * size[1].div_ceil(2)) as u32;
    assert_eq!(counts[0], 0);
    assert_eq!(counts[1], total_blocks);
    assert_eq!(counts[2], total_blocks);
    assert_eq!(counts[3], 0);
    if let Some([t0, t1, t2, t3]) = slot.timestamp_ticks() {
        assert!(t0 <= t1 && t1 <= t2 && t2 <= t3, "{t0} {t1} {t2} {t3}");
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_halfres_rtao_wall_floor_corner_converges_to_reference() {
    let size = [SIDE; 2];
    let camera = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0);
    let lens = camera.title_lens(size);
    let [num, mul, add] = lens.depth;
    let wall_depth = (num / WALL - add) / mul;
    let x_wall = at_wall(32);
    let params = Params::default();
    let radius = f64::from(params.rtao_radius);
    let strength = f64::from(params.rtao_strength);
    let perp_wall = Sheet {
        geometries: vec![vec![
            [[x_wall, 0.0, -50.0], [x_wall, 10.5, -50.0], [x_wall, 0.0, 50.0]],
            [[x_wall, 10.5, -50.0], [x_wall, 10.5, 50.0], [x_wall, 0.0, 50.0]],
        ]],
        pose: UPRIGHT,
        opaque: true,
        mask: 0xDA,
        contribution: 0,
    };
    let probe_col = 35usize;
    let mut occ_accum = 0.0f64;
    let mut sample_count = 0usize;
    let frames = 16u32;
    for fidx in 0..frames {
        let mut bench = bench();
        let host = bench.host;
        let (trace_pass, apply_pass) = half_res_passes(&host.device);
        let depth = bench.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |_, _| {
            wall_depth.to_le_bytes().to_vec()
        });
        let normal = bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
            vec![0xAB, 0x00, 0x08, 0x00]
        });
        let stock = bench.sized_picture(size, DXGI_FORMAT_R16G16B16A16_FLOAT, |_, _| {
            halves([1.0, 1.0, 1.0, 1.0])
        });
        let near = bench.scene(&[perp_wall.clone()]);
        let out_target = make_uav_target(&host.device, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
        let mut ring = gpu::HalfAoRing::new(size, 4);
        let mut history = gpu::HalfAoHistory::new(&host.device, trace_size(size)).unwrap();
        let reads = [
            Source::new(&depth, gpu::depth_view, size).unwrap(),
            Source {
                resource: &normal,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
            },
            Source {
                resource: &stock,
                format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            },
        ];
        run_half_res_frame(
            &mut bench,
            &trace_pass,
            &apply_pass,
            &mut ring,
            &mut history,
            reads,
            &out_target,
            Scene { near, far: None },
            lens,
            size,
            &params,
            fidx,
            1,
            1,
            true,
            250.0,
        );
        let raw = read_back_sized(&mut bench, &out_target, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
        let pixels = unhalf_all(&raw);
        for y in 8..(SIDE as usize - 8) {
            let idx = (y * SIDE as usize + probe_col) * 4;
            let kept = f64::from(pixels[idx]);
            occ_accum += (1.0 - kept) / strength;
            sample_count += 1;
        }
    }
    let measured = occ_accum / sample_count as f64;
    let dist_x = f64::from(at_wall(probe_col) * 0.9995 - x_wall);
    let reference = corner_reference_occlusion(dist_x, radius);
    assert!(reference > 0.05 && reference < 0.5, "reference={reference}");
    assert!(
        (measured - reference).abs() < 0.02,
        "measured={measured} reference={reference} diff={}",
        (measured - reference).abs()
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_halfres_rtao_no_bleed_across_depth_edge() {
    let mut bench = bench();
    let host = bench.host;
    let (trace_pass, apply_pass) = half_res_passes(&host.device);
    let size = [SIDE; 2];
    let camera = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0);
    let lens = camera.title_lens(size);
    let [num, mul, add] = lens.depth;
    let near_z = 5.0f32;
    let far_z = 10.0f32;
    let near_d = (num / near_z - add) / mul;
    let far_d = (num / far_z - add) / mul;
    let depth = bench.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |x, y| {
        let d = if x < 32 || (x == 48 && y == 32) { near_d } else { far_d };
        d.to_le_bytes().to_vec()
    });
    let normal = bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
        vec![0xAB, 0x00, 0x08, 0x00]
    });
    let stock = bench.sized_picture(size, DXGI_FORMAT_R16G16B16A16_FLOAT, |_, _| {
        halves([1.0, 1.0, 1.0, 1.0])
    });
    let blocker = Sheet::new(half_plane(near_z - 0.12, 0.0, -400.0), true, 0xDA);
    let near = bench.scene(&[blocker]);
    let out_target = make_uav_target(&host.device, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let mut ring = gpu::HalfAoRing::new(size, 4);
    let mut history = gpu::HalfAoHistory::new(&host.device, trace_size(size)).unwrap();
    let reads = [
        Source::new(&depth, gpu::depth_view, size).unwrap(),
        Source {
            resource: &normal,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
        },
        Source {
            resource: &stock,
            format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        },
    ];
    run_half_res_frame(
        &mut bench,
        &trace_pass,
        &apply_pass,
        &mut ring,
        &mut history,
        reads,
        &out_target,
        Scene { near, far: None },
        lens,
        size,
        &Params::default(),
        1,
        1,
        1,
        true,
        250.0,
    );
    assert!(bench.list.waits_for_builds()[0], "half-res RTAO must mark rt_read before Pass 1");
    let raw = read_back_sized(&mut bench, &out_target, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let errors = debug_errors(&host.device);
    assert!(errors.is_empty(), "{errors:#?}");
    let pixels = unhalf_all(&raw);
    let mut fg_darkened = 0usize;
    for y in 8..(SIDE as usize - 8) {
        let fg = pixels[(y * SIDE as usize + 28) * 4];
        if fg < 0.7 {
            fg_darkened += 1;
        }
        let bg_edge = pixels[(y * SIDE as usize + 32) * 4];
        assert!(
            (bg_edge - 1.0).abs() < 1e-3,
            "depth-edge bleed at (32, {y}): got {bg_edge}"
        );
    }
    let isolated = pixels[(32 * SIDE as usize + 48) * 4];
    assert!(
        (isolated - 1.0).abs() < 1e-3,
        "zero passing taps must keep stock unchanged: got {isolated}"
    );
    assert!(fg_darkened > 32, "foreground must be occluded: {fg_darkened}");
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_halfres_rtao_odd_dimensions_and_ray_counter() {
    let size = [129u32, 73u32];
    let ts = trace_size(size);
    let total_blocks = ts[0] * ts[1];
    assert_eq!(total_blocks, 65 * 37);
    let camera = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 129.0 / 73.0);
    let lens = camera.title_lens(size);
    let [num, mul, add] = lens.depth;
    let near_d = (num / WALL - add) / mul;
    let beyond_ao_d = (num / 120.0 - add) / mul;
    for frame_idx in 0..4u32 {
        let mut bench = bench();
        let host = bench.host;
        let (trace_pass, apply_pass) = half_res_passes(&host.device);
        let depth = bench.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |_, y| {
            let d = if y < 10 {
                0.0f32
            } else if y >= 60 {
                beyond_ao_d
            } else {
                near_d
            };
            d.to_le_bytes().to_vec()
        });
        let normal = bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
            vec![0xAB, 0x00, 0x08, 0x00]
        });
        let stock = bench.sized_picture(size, DXGI_FORMAT_R16G16B16A16_FLOAT, |_, _| {
            halves([0.8, 0.6, 0.4, 1.0])
        });
        let blocker = Sheet::new(half_plane(WALL - 0.5, 0.0, -400.0), true, 0xDA);
        let near = bench.scene(&[blocker]);
        let out_target = make_uav_target(&host.device, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
        let mut ring = gpu::HalfAoRing::new(size, 4);
        let mut history = gpu::HalfAoHistory::new(&host.device, ts).unwrap();
        let reads = [
            Source::new(&depth, gpu::depth_view, size).unwrap(),
            Source {
                resource: &normal,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
            },
            Source {
                resource: &stock,
                format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            },
        ];
        let slot = run_half_res_frame(
            &mut bench,
            &trace_pass,
            &apply_pass,
            &mut ring,
            &mut history,
            reads,
            &out_target,
            Scene { near, far: None },
            lens,
            size,
            &Params::default(),
            frame_idx,
            1,
            1,
            true,
            250.0,
        );
        let raw = read_back_sized(&mut bench, &out_target, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
        let errors = debug_errors(&host.device);
        assert!(errors.is_empty(), "{errors:#?}");
        let pixels = unhalf_all(&raw);
        assert!(pixels.iter().all(|v| v.is_finite()));
        let [hits, misses, traced, skipped, ..] = slot.counts();
        assert_eq!(hits + misses, traced, "frame {frame_idx}");
        assert_eq!(traced, total_blocks - skipped, "frame {frame_idx}: {traced} + {skipped} != {total_blocks}");
        assert!(traced > 0 && skipped > 0, "frame {frame_idx}: traced={traced} skipped={skipped}");
        let expected_sky_blocks = 5 * ts[0];
        assert!(skipped >= expected_sky_blocks + 6 * ts[0], "receiver cutoff must skip far rows: skipped={skipped}");
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_halfres_rtao_no_alias_and_sr_rr_history_toggle() {
    let size = [SIDE; 2];
    let ts = trace_size(size);
    let host = crate::host::host().expect("D3D12 host");
    let tex_a = make_uav_target(&host.device, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let tex_d = make_uav_target(&host.device, size, DXGI_FORMAT_R32_FLOAT);
    let tex_n = make_uav_target(&host.device, size, DXGI_FORMAT_R8G8B8A8_UNORM);
    let mut ring = gpu::HalfAoRing::new(size, 4);
    let slot = ring.take(host).unwrap();
    let mut hist_probe = gpu::HalfAoHistory::new(&host.device, ts).unwrap();
    let step = hist_probe.advance(1, 1, false);
    let alias_list = host.new_list().unwrap();
    let reads = [
        Source {
            resource: &tex_d,
            format: DXGI_FORMAT_R32_FLOAT,
        },
        Source {
            resource: &tex_n,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
        },
        Source {
            resource: &tex_a,
            format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        },
    ];
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        slot.bind_views(
            host,
            &alias_list,
            step.curr_idx,
            reads,
            &step.prev,
            &step.curr,
            &tex_a,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        )
    }));
    assert!(panicked.is_err(), "stock input and output must never alias");

    let mut sr_first = gpu::HalfAoHistory::new(&host.device, ts).unwrap();
    for f in 0..10u32 {
        let st = sr_first.advance(1, 1, false);
        assert_eq!(st.use_history, f > 0);
        assert_eq!(st.prior_frames, f.min(7));
        assert_eq!(sr_first.valid_frames(), (f + 1).min(8));
    }
    let to_rr = sr_first.advance(1, 1, true);
    assert!(!to_rr.use_history && to_rr.prior_frames == 0 && sr_first.valid_frames() == 0);
    let back_sr = sr_first.advance(1, 1, false);
    assert!(!back_sr.use_history && back_sr.prior_frames == 0 && sr_first.valid_frames() == 1);
    let epoch_reset = sr_first.advance(2, 1, false);
    assert!(!epoch_reset.use_history && epoch_reset.prior_frames == 0);

    let mut rr_first = gpu::HalfAoHistory::new(&host.device, ts).unwrap();
    for _ in 0..3 {
        let st = rr_first.advance(1, 1, true);
        assert!(!st.use_history && st.prior_frames == 0 && rr_first.valid_frames() == 0);
    }
    let rr_to_sr0 = rr_first.advance(1, 1, false);
    assert!(!rr_to_sr0.use_history && rr_to_sr0.prior_frames == 0 && rr_first.valid_frames() == 1);
    let rr_to_sr1 = rr_first.advance(1, 1, false);
    assert!(rr_to_sr1.use_history && rr_to_sr1.prior_frames == 1 && rr_first.valid_frames() == 2);
    let rr_again = rr_first.advance(1, 1, true);
    assert!(!rr_again.use_history && rr_again.prior_frames == 0 && rr_first.valid_frames() == 0);

    let before_toggle = super::switches::rtao_half_epoch();
    super::set_rtao_half_res_enabled(true);
    assert!(super::rtao_half_res_enabled());
    let after_on = super::switches::rtao_half_epoch();
    super::set_rtao_half_res_enabled(false);
    assert!(!super::rtao_half_res_enabled());
    assert!(after_on != before_toggle || super::switches::rtao_half_epoch() != after_on);

    let camera = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0);
    let lens = camera.title_lens(size);
    let [num, mul, add] = lens.depth;
    let wall_depth = (num / WALL - add) / mul;
    let (trace_pass, apply_pass) = half_res_passes(&host.device);

    let run_pair = |rr_mode: bool| -> f32 {
        let mut hist = gpu::HalfAoHistory::new(&host.device, ts).unwrap();
        let mut r = gpu::HalfAoRing::new(size, 4);
        let out_target = make_uav_target(&host.device, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
        let mut last = 1.0f32;
        for f in 0..2u32 {
            let mut b = bench();
            let depth = b.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |_, _| {
                wall_depth.to_le_bytes().to_vec()
            });
            let normal = b.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
                vec![0xAB, 0x00, 0x08, 0x00]
            });
            let stock = b.sized_picture(size, DXGI_FORMAT_R16G16B16A16_FLOAT, |_, _| {
                halves([1.0, 1.0, 1.0, 1.0])
            });
            let geo = if f == 0 {
                Sheet::new(half_plane(WALL - 0.12, -200.0, 200.0), true, 0xDA)
            } else {
                Sheet::new(half_plane(25.0, -50.0, 50.0), true, 0xDA)
            };
            let near = b.scene(&[geo]);
            let reads = [
                Source::new(&depth, gpu::depth_view, size).unwrap(),
                Source {
                    resource: &normal,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                },
                Source {
                    resource: &stock,
                    format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                },
            ];
            run_half_res_frame(
                &mut b,
                &trace_pass,
                &apply_pass,
                &mut r,
                &mut hist,
                reads,
                &out_target,
                Scene { near, far: None },
                lens,
                size,
                &Params::default(),
                f,
                1,
                1,
                rr_mode,
                250.0,
            );
            let raw = read_back_sized(&mut b, &out_target, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
            let px = unhalf_all(&raw);
            last = px[(32 * SIDE as usize + 32) * 4];
        }
        last
    };
    let sr_frame1 = run_pair(false);
    let rr_frame1 = run_pair(true);
    assert!(sr_frame1 < 0.85, "SR temporal history should retain prior occlusion: {sr_frame1}");
    assert!((rr_frame1 - 1.0).abs() < 1e-3, "RR must not use temporal history: {rr_frame1}");
}

#[test]
#[ignore = "requires a D3D12 device"]
fn turning_ray_reconstruction_off_returns_every_sharpening_byte() {
    use super::{RINGS, WARM_SLOTS, frontdoor, ring_of_size};
    use crate::hostmem::Pool;
    use crate::upscaler::{control, mask_combine};
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::turning_ray_reconstruction_off_returns_every_sharpening_byte"),
        None,
        &[],
        || {
            let host = crate::host::host().expect("D3D12 host");
            let size = [256, 128];
            let sharpen = || crate::hostmem::now().pools[Pool::Sharpen as usize][0];
            assert_eq!(sharpen(), 0);
            for lane in [Lane::Sun, Lane::Indirect, Lane::Guide] {
                let before = sharpen();
                let mut ring = RINGS[lane as usize].lock().unwrap();
                ring_of_size(&mut ring, lane, size).warm(host, WARM_SLOTS).unwrap();
                assert!(sharpen() > before, "{lane:?}");
            }
            let traced = sharpen();
            crate::rrdecode::keep_outputs_for_test(&host.device, size);
            let decoded = sharpen();
            assert!(decoded > traced);
            mask_combine::keep_targets_for_test(&host.device, size);
            assert!(sharpen() > decoded);

            control::teardown_rr_globals();
            assert_eq!(sharpen(), traced);
            frontdoor::on_frame_reset(false);
            assert_eq!(sharpen(), 0);
        },
    );
}

#[test]
#[ignore = "requires a D3D12 device"]
fn a_new_owner_releases_only_the_outputs_it_does_not_trace() {
    use super::config::Owner;
    use super::{RINGS, WARM_SLOTS, release_inactive_outputs, ring_of_size};
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::a_new_owner_releases_only_the_outputs_it_does_not_trace"),
        None,
        &NO_PT_VARS,
        || {
            let host = crate::host::host().expect("D3D12 host");
            let kept = || RINGS.each_ref().map(|ring| ring.lock().unwrap().is_some());
            for lane in [Lane::Sun, Lane::Indirect, Lane::Guide] {
                let mut ring = RINGS[lane as usize].lock().unwrap();
                ring_of_size(&mut ring, lane, [64, 32]).warm(host, WARM_SLOTS).unwrap();
            }
            for (owner, half, left) in [
                (Some(Owner::PathTracing(ProfileMode::Full as u8)), false, [true, true, true]),
                (Some(Owner::PathTracing(ProfileMode::Lite as u8)), false, [false, true, true]),
                (Some(Owner::Rtao), false, [false, true, false]),
                (Some(Owner::Rtao), true, [false, false, false]),
            ] {
                release_inactive_outputs(owner, half);
                assert_eq!(kept(), left, "{owner:?} half={half}");
            }
        },
    );
}
