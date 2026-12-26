use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::camera::{self, CameraHistory, Motion, Shape};
use super::control;
use super::{Evaluated, Guided, PcUpscaler, UpscaleInputs};
use crate::dlssfg::single;
use crate::rrdecode::{self, SpecularMotion, SpecularMotionTarget};
use crate::slfg::{self, abi};

const READ: u32 = 0x40;
const WRITE: u32 = 0x8;
const DRAIN_LIMIT: Duration = Duration::from_millis(500);

struct Flight {
    open: AtomicU32,
    last: AtomicU64,
}

impl Flight {
    const fn new() -> Self {
        Flight { open: AtomicU32::new(0), last: AtomicU64::new(0) }
    }

    fn began(&self) {
        self.open.fetch_add(1, AcqRel);
    }

    fn submitted(&self, started: u64) {
        self.last.fetch_max(started, AcqRel);
        self.dropped();
    }

    fn dropped(&self) {
        self.open.fetch_sub(1, AcqRel);
    }

    fn landed(&self, finished: u64) -> bool {
        self.open.load(Acquire) == 0 && self.last.load(Acquire) <= finished
    }

    fn drain(&self, limit: Duration, finished: impl Fn() -> u64) -> bool {
        let began = Instant::now();
        while !self.landed(finished()) {
            if began.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        true
    }
}

const SR: usize = 0;
const RR: usize = 1;
static FLIGHTS: [Flight; 2] = [const { Flight::new() }; 2];

struct Landing<const FEATURE: usize>;

impl<const FEATURE: usize> Landing<FEATURE> {
    fn begin(list: &crate::host::HostList) {
        FLIGHTS[FEATURE].began();
        let landing = Landing::<FEATURE>;
        list.after_signal(move |_| landing.submitted());
    }

    fn submitted(self) {
        std::mem::forget(self);
        FLIGHTS[FEATURE].submitted(crate::host::submissions().0);
    }
}

impl<const FEATURE: usize> Drop for Landing<FEATURE> {
    fn drop(&mut self) {
        FLIGHTS[FEATURE].dropped();
    }
}

fn card_finished() -> u64 {
    crate::host::submissions().1
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    mode: u32,
    output: [u32; 2],
    preset: u32,
    hdr: bool,
    auto_exposure: bool,
}

struct Side {
    feature: u32,
    viewport: u32,
    made: Option<Setup>,
}

impl Side {
    fn new(feature: u32, viewport: u32) -> Self {
        Side { feature, viewport, made: None }
    }

    fn flight(&self) -> &'static Flight {
        &FLIGHTS[if self.feature == abi::FEATURE_DLSS_RR { RR } else { SR }]
    }

    fn release(&mut self) -> bool {
        if self.made.is_none() {
            return true;
        }
        if !self.flight().drain(DRAIN_LIMIT, card_finished) {
            tracing::warn!(feature = self.feature, "Streamline: the card still runs the upscaler; its memory is kept until it is done");
            return false;
        }
        let Some(api) = slfg::upscaling() else { return true };
        let code = api.free(self.feature, self.viewport);
        if code != abi::RESULT_OK {
            tracing::warn!(feature = self.feature, "Streamline: slFreeResources: {} ({code})", abi::result_name(code));
        }
        self.made = None;
        true
    }

    fn ready_for(&mut self, setup: Setup) -> Result<(), &'static str> {
        if self.made.is_some_and(|made| made != setup) && !self.release() {
            return Err("the card still runs the upscaler's last setup");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Masks {
    pub(crate) bias: Option<*mut c_void>,
    pub(crate) responsivity: Option<*mut c_void>,
}

pub(crate) struct Streamline {
    reconstruction: bool,
    super_resolution: Side,
    ray_reconstruction: Side,
    history: CameraHistory,
    motion_target: SpecularMotionTarget,
}

pub(crate) const fn mode_of(quality: i32) -> u32 {
    match quality {
        0 => abi::DLSS_MAX_PERFORMANCE,
        1 => abi::DLSS_BALANCED,
        3 => abi::DLSS_ULTRA_PERFORMANCE,
        4 => abi::DLSS_ULTRA_QUALITY,
        5 => abi::DLSS_DLAA,
        _ => abi::DLSS_MAX_QUALITY,
    }
}

const fn takes(render: [u32; 2], least: [u32; 2], most: [u32; 2]) -> bool {
    most[0] == 0 || (render[0] >= least[0] && render[1] >= least[1] && render[0] <= most[0] && render[1] <= most[1])
}

const MOST_TAGS: usize = 12;

struct Tags {
    count: usize,
    slots: [(u32, Option<abi::Resource>, abi::Extent); MOST_TAGS],
}

impl Tags {
    fn new() -> Self {
        Tags { count: 0, slots: std::array::from_fn(|_| (0, None, abi::Extent::default())) }
    }

    fn put(&mut self, kind: u32, resource: Option<abi::Resource>, extent: abi::Extent) {
        self.slots[self.count] = (kind, resource, extent);
        self.count += 1;
    }

    fn texture(&mut self, kind: u32, texture: &ID3D12Resource, state: u32, size: [u32; 2]) {
        self.put(kind, Some(abi::Resource::named(texture, state)), abi::Extent::sized(size));
    }

    fn raw(&mut self, kind: u32, raw: Option<*mut c_void>, state: u32, size: [u32; 2]) {
        match raw.as_ref().and_then(|raw| unsafe { ID3D12Resource::from_raw_borrowed(raw) }) {
            Some(texture) => self.texture(kind, texture, state, size),
            None => self.none(kind),
        }
    }

    fn optional(&mut self, kind: u32, texture: Option<&ID3D12Resource>, size: [u32; 2]) {
        match texture {
            Some(texture) => self.texture(kind, texture, READ, size),
            None => self.none(kind),
        }
    }

    fn none(&mut self, kind: u32) {
        self.put(kind, None, abi::Extent::default());
    }

    fn tags(&mut self) -> [abi::ResourceTag; MOST_TAGS] {
        self.slots.each_mut().map(|(kind, resource, extent)| {
            let at = resource.as_mut().map_or(std::ptr::null_mut(), std::ptr::from_mut);
            abi::ResourceTag::new(at, *kind, abi::VALID_UNTIL_EVALUATE, *extent)
        })
    }
}

fn common_tags(inputs: &UpscaleInputs<'_>, exposure: bool) -> Tags {
    let mut tags = Tags::new();
    tags.texture(abi::BUFFER_DEPTH, inputs.depth, READ, inputs.render);
    tags.texture(abi::BUFFER_MOTION_VECTORS, inputs.vectors, READ, inputs.render);
    tags.texture(abi::BUFFER_SCALING_INPUT_COLOR, inputs.color, READ, inputs.render);
    tags.texture(abi::BUFFER_SCALING_OUTPUT_COLOR, inputs.output, WRITE, inputs.display);
    tags.optional(abi::BUFFER_EXPOSURE, inputs.exposure.filter(|_| exposure), [0, 0]);
    tags
}

static RR_EXPOSURE_TAGGED: AtomicBool = AtomicBool::new(false);

pub(crate) fn rr_exposure_tagged() -> bool {
    RR_EXPOSURE_TAGGED.load(Relaxed)
}

pub(super) fn forget_rr_exposure() {
    RR_EXPOSURE_TAGGED.store(false, Relaxed);
}

fn note_rr_exposure(tagged: Option<&ID3D12Resource>, made: bool) {
    let exposure_tagged = tagged.is_some();
    if RR_EXPOSURE_TAGGED.swap(exposure_tagged, Relaxed) != exposure_tagged || made {
        let format = tagged.map(|texture| unsafe { texture.GetDesc() }.Format.0);
        tracing::info!(
            exposure_tagged,
            ?format,
            asked = control::rr_exposure(),
            "DLSS Ray Reconstruction: evaluated with this exposure input"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecularBinding {
    None,
    Motion,
    Distance,
}

static BOUND_MOTION: AtomicU64 = AtomicU64::new(0);
static BOUND_DISTANCE: AtomicU64 = AtomicU64::new(0);

impl SpecularBinding {
    fn evaluated(self) {
        match self {
            Self::Motion => {
                BOUND_MOTION.fetch_add(1, Relaxed);
            }
            Self::Distance => {
                BOUND_DISTANCE.fetch_add(1, Relaxed);
            }
            Self::None => {}
        }
        crate::flicker::specular_hit_guide(self != Self::None);
    }
}

pub(super) fn report_specular_bindings() {
    tracing::info!(
        bound_motion = BOUND_MOTION.load(Relaxed),
        bound_distance = BOUND_DISTANCE.load(Relaxed),
        "RR specular guide bindings"
    );
}

fn guide_tags(
    tags: &mut Tags,
    guided: &Guided,
    motion: Option<&ID3D12Resource>,
    masks: Masks,
    render: [u32; 2],
) -> SpecularBinding {
    let made = &guided.outputs;
    tags.texture(abi::BUFFER_ALBEDO, &made.albedo, READ, render);
    tags.texture(abi::BUFFER_SPECULAR_ALBEDO, &made.specular, READ, render);
    tags.texture(
        abi::BUFFER_NORMAL_ROUGHNESS,
        &made.normal_roughness,
        READ,
        render,
    );
    let distance = guided.specular_hit().filter(|_| motion.is_none());
    tags.optional(abi::BUFFER_SPECULAR_HIT_DISTANCE, distance, render);
    tags.optional(abi::BUFFER_SPECULAR_MOTION_VECTORS, motion, render);
    let bias = masks.bias.filter(|_| masks.responsivity.is_none());
    tags.raw(abi::BUFFER_BIAS_CURRENT_COLOR_HINT, bias, READ, render);
    tags.raw(
        abi::BUFFER_RESPONSIVITY_MASK,
        masks.responsivity,
        READ,
        render,
    );
    match (motion, distance) {
        (Some(_), _) => SpecularBinding::Motion,
        (_, Some(_)) => SpecularBinding::Distance,
        _ => SpecularBinding::None,
    }
}

fn refused(step: &'static str, code: i32) -> &'static str {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!("Streamline: {step}: {} ({code}) (said 16 times at most)", abi::result_name(code));
    }
    step
}

fn accepted(code: i32) -> bool {
    matches!(code, abi::RESULT_OK | abi::RESULT_WARN_OUT_OF_VRAM)
}

static STILL_RUNNING: Mutex<Vec<Side>> = Mutex::new(Vec::new());

fn side(feature: u32, viewport: u32) -> Side {
    let mut kept = STILL_RUNNING.lock().unwrap_or_else(|e| e.into_inner());
    match kept.iter().position(|side| side.feature == feature) {
        Some(at) => kept.swap_remove(at),
        None => Side::new(feature, viewport),
    }
}

impl Drop for Streamline {
    fn drop(&mut self) {
        for side in [&mut self.super_resolution, &mut self.ray_reconstruction] {
            if !side.release() {
                let kept = std::mem::replace(side, Side::new(side.feature, side.viewport));
                STILL_RUNNING.lock().unwrap_or_else(|e| e.into_inner()).push(kept);
            }
        }
    }
}

impl Streamline {
    pub(crate) fn new(reconstruction: bool) -> Self {
        Streamline {
            reconstruction,
            super_resolution: side(abi::FEATURE_DLSS, slfg::VIEWPORT_SUPER_RESOLUTION),
            ray_reconstruction: side(abi::FEATURE_DLSS_RR, slfg::VIEWPORT_RAY_RECONSTRUCTION),
            history: CameraHistory::default(),
            motion_target: SpecularMotionTarget::default(),
        }
    }

    fn shape(inputs: &UpscaleInputs<'_>, reconstruction: bool) -> Shape {
        Shape { render: inputs.render, output: inputs.display, depth_inverted: inputs.depth_inverted, reconstruction }
    }

    pub(crate) fn super_resolution(
        &mut self,
        list: &crate::host::HostList,
        inputs: &UpscaleInputs<'_>,
    ) -> Result<Evaluated, &'static str> {
        let quality = control::sr_quality(inputs.render, inputs.display);
        let preset = control::sr_preset_for(quality);
        let (auto_exposure, exposure) = control::resolve_exposure_contract(
            false,
            inputs.auto_exposure,
            inputs.exposure.is_some(),
            preset == abi::DLSS_PRESET_L,
        );
        let setup = Setup { mode: mode_of(quality), output: inputs.display, preset, hdr: inputs.hdr, auto_exposure };
        self.super_resolution.ready_for(setup)?;
        let (view, recorded) = camera::view_at([inputs.near, inputs.far], inputs.vfov_rad, inputs.render, inputs.depth_inverted)
            .ok_or("the title's camera has no usable projection")?;
        let shape = Self::shape(inputs, false);
        let camera = self.history.step(view, recorded, shape, inputs.reset);
        let mut options = abi::DlssOptions::new(setup.mode, setup.output, preset);
        options.pre_exposure = inputs.pre_exposure;
        options.color_buffers_hdr = abi::boolean(inputs.hdr);
        options.use_auto_exposure = abi::boolean(auto_exposure);
        let mut tags = common_tags(inputs, exposure);
        tags.none(abi::BUFFER_BIAS_CURRENT_COLOR_HINT);
        let api = slfg::upscaling().ok_or("Streamline is not loaded")?;
        if self.super_resolution.made.is_none() {
            let range = api.super_resolution_range(&options);
            say_made("DLSS Super Resolution", setup, inputs.render, range.map(|r| {
                ([r.render_width_min, r.render_height_min], [r.render_width_max, r.render_height_max])
            }));
        }
        let side = &mut self.super_resolution;
        let code = api.set_super_resolution(side.viewport, &options);
        if !accepted(code) {
            return Err(refused("slDLSSSetOptions", code));
        }
        side.made = Some(setup);
        let constants = camera::constants(&camera, motion_of(inputs), inputs.render, inputs.depth_inverted);
        run(&api, side, list, inputs, &constants, &mut tags, None)?;
        self.history.evaluated(view, recorded, shape);
        Ok(Evaluated { reconstructed: false, reset: camera.reset })
    }

    pub(crate) fn ray_reconstruction(
        &mut self,
        list: &crate::host::HostList,
        inputs: &UpscaleInputs<'_>,
        guided: &Guided,
        masks: Masks,
        preset: u32,
    ) -> Result<Evaluated, &'static str> {
        let mode = mode_of(control::sr_quality(inputs.render, inputs.display));
        let setup = Setup { mode, output: inputs.display, preset, hdr: inputs.hdr, auto_exposure: false };
        self.ray_reconstruction.ready_for(setup)?;
        let view = guided.view;
        let shape = Self::shape(inputs, true);
        let camera = self.history.step(view, true, shape, inputs.reset);
        let mut options =
            abi::DlssdOptions::new(mode, inputs.display, preset, single(&view.from_world), single(&view.to_world));
        options.pre_exposure = inputs.pre_exposure;
        options.color_buffers_hdr = abi::boolean(inputs.hdr);
        let api = slfg::upscaling().ok_or("Streamline is not loaded")?;
        let first = self.ray_reconstruction.made.is_none();
        if first {
            let range = api.ray_reconstruction_range(&options);
            say_made("DLSS Ray Reconstruction", setup, inputs.render, range.map(|r| {
                ([r.render_width_min, r.render_height_min], [r.render_width_max, r.render_height_max])
            }));
        }
        let side = &mut self.ray_reconstruction;
        let code = api.set_ray_reconstruction(side.viewport, &options);
        if !accepted(code) {
            return Err(refused("slDLSSDSetOptions", code));
        }
        side.made = Some(setup);
        let constants = camera::constants(&camera, motion_of(inputs), inputs.render, inputs.depth_inverted);
        let motion = if rrdecode::specular_motion_enabled() {
            rrdecode::specular_motion(
                list,
                &SpecularMotion {
                    target: &self.motion_target,
                    depth: inputs.depth,
                    vectors: inputs.vectors,
                    hit: guided.specular_hit(),
                    normal_roughness: &guided.outputs.normal_roughness,
                    size: inputs.render,
                    jitter: guided.title_jitter,
                    vectors_scale: constants.mvec_scale,
                    depth_inverted: inputs.depth_inverted,
                    camera_reset: camera.reset,
                    carried_pose: guided.carried_pose,
                    view: &camera.view,
                    clip_to_prev: camera.clip_to_prev,
                },
            )
            .inspect_err(|&reason| rrdecode::count_motion_refusal(reason))
            .ok()
        } else {
            self.motion_target.clear();
            None
        };
        let mut tags = common_tags(inputs, true);
        let specular = guide_tags(&mut tags, guided, motion.as_ref(), masks, inputs.render);
        run(
            &api,
            side,
            list,
            inputs,
            &constants,
            &mut tags,
            Some(specular),
        )?;
        note_rr_exposure(inputs.exposure, first);
        self.history.evaluated(view, true, shape);
        Ok(Evaluated { reconstructed: true, reset: camera.reset })
    }

    pub(crate) fn release_idle(&mut self, reconstructed: bool) {
        if !reconstructed {
            self.motion_target.clear();
        }
        let idle = if reconstructed { &mut self.super_resolution } else { &mut self.ray_reconstruction };
        if idle.made.is_some() && idle.flight().landed(card_finished()) {
            idle.release();
        }
    }
}

fn motion_of(inputs: &UpscaleInputs<'_>) -> Motion {
    Motion { jitter: inputs.jitter, vectors_scale: inputs.vectors_scale, vectors_jittered: inputs.vectors_jittered }
}

fn say_made(what: &str, setup: Setup, render: [u32; 2], range: Option<([u32; 2], [u32; 2])>) {
    let inside = range.is_none_or(|(least, most)| takes(render, least, most));
    tracing::info!(
        ?setup,
        ?render,
        render_range = ?range,
        inside,
        "Streamline: {what} set up"
    );
    static SAID: AtomicBool = AtomicBool::new(false);
    if !inside && !SAID.swap(true, Relaxed) {
        tracing::warn!(?render, render_range = ?range, "Streamline: {what} says this render size is outside its mode's range (said once)");
    }
}

fn run(
    api: &slfg::Upscaling,
    side: &Side,
    list: &crate::host::HostList,
    inputs: &UpscaleInputs<'_>,
    constants: &abi::Constants,
    tags: &mut Tags,
    specular: Option<SpecularBinding>,
) -> Result<(), &'static str> {
    let token = api.token(inputs.simulation).ok_or("Streamline gave no frame token")?;
    let code = api.set_constants(token, side.viewport, constants);
    if !accepted(code) {
        return Err(refused("slSetConstants", code));
    }
    let named = tags.tags();
    let code = api.tag(token, side.viewport, &named[..tags.count], list.list());
    if !accepted(code) {
        return Err(refused("slSetTagForFrame", code));
    }
    let name = if side.feature == abi::FEATURE_DLSS_RR {
        Landing::<RR>::begin(list);
        "dlssrr"
    } else {
        Landing::<SR>::begin(list);
        "dlss"
    };
    let code = crate::mini_pix::record_upscaler(list, name, inputs.render, inputs.display, || {
        if let Some(binding) = specular {
            binding.evaluated();
        }
        api.evaluate(side.feature, token, side.viewport, list.list())
    });
    if !accepted(code) {
        return Err(refused("slEvaluateFeature", code));
    }
    Ok(())
}

impl PcUpscaler for Streamline {
    fn phase_count(&self, render: u32, display: u32) -> i32 {
        control::jitter_phase_count_for(render, display, true, self.reconstruction)
    }

    fn record(&mut self, list: &crate::host::HostList, inputs: &UpscaleInputs<'_>) -> Result<Evaluated, &'static str> {
        self.super_resolution(list, inputs)
    }

    fn invalidate_history(&mut self) {
        self.history.discontinue();
    }

    fn vram_bytes(&self) -> u64 {
        let Some(api) = slfg::upscaling() else { return 0 };
        [&self.super_resolution, &self.ray_reconstruction]
            .into_iter()
            .filter(|side| side.made.is_some())
            .map(|side| api.vram_bytes(side.feature, side.viewport))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_quality_has_its_own_streamline_mode() {
        assert_eq!(
            [0, 1, 2, 3, 4, 5].map(mode_of),
            [
                abi::DLSS_MAX_PERFORMANCE,
                abi::DLSS_BALANCED,
                abi::DLSS_MAX_QUALITY,
                abi::DLSS_ULTRA_PERFORMANCE,
                abi::DLSS_ULTRA_QUALITY,
                abi::DLSS_DLAA
            ]
        );
        let mode = |render, output| mode_of(control::sr_quality(render, output));
        assert_eq!(mode([3840, 2160], [3840, 2160]), abi::DLSS_DLAA);
        assert_eq!(mode([2560, 1440], [3840, 2160]), abi::DLSS_MAX_QUALITY);
        assert_eq!(mode([1920, 1080], [3840, 2160]), abi::DLSS_MAX_PERFORMANCE);
        assert_eq!(mode([1280, 720], [3840, 2160]), abi::DLSS_ULTRA_PERFORMANCE);
    }

    #[test]
    fn rr_specular_motion_tags_are_exclusive_across_a_live_toggle() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_FLOAT;
        let size = [8, 8];
        let texture = || {
            crate::test_images::texture(
                DXGI_FORMAT_R16_FLOAT,
                size,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COMMON,
            )
        };
        let decoded = texture();
        let filled = texture();
        let motion = crate::test_images::texture(
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16_FLOAT,
            size,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let mut guided = Guided {
            outputs: std::sync::Arc::new(crate::rrdecode::Outputs {
                albedo: texture(),
                normal_roughness: texture(),
                specular: texture(),
                hit_distance: decoded.clone(),
            }),
            hit_distance: true,
            override_hit: Some(filled.clone()),
            view: crate::dlssfg::View::projection_only([0.1, 100.0], 1.0, size, true).unwrap(),
            carried_pose: false,
            title_jitter: [0.0; 2],
        };
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                rrdecode::set_specular_motion_enabled(self.0);
            }
        }
        let _restore = Restore(rrdecode::specular_motion_enabled());

        let tagged = |g: &Guided| {
            let mut tags = Tags::new();
            let motion = rrdecode::specular_motion_enabled().then_some(&motion);
            let binding = guide_tags(&mut tags, g, motion, Masks::default(), size);
            let resources = [
                abi::BUFFER_SPECULAR_MOTION_VECTORS,
                abi::BUFFER_SPECULAR_HIT_DISTANCE,
            ]
            .map(|kind| {
                let mut entries = tags.slots[..tags.count]
                    .iter()
                    .filter(|entry| entry.0 == kind);
                let native = entries
                    .next()
                    .unwrap()
                    .1
                    .as_ref()
                    .map(|resource| resource.native);
                assert!(entries.next().is_none());
                native
            });
            (binding, resources)
        };
        rrdecode::set_specular_motion_enabled(false);
        assert_eq!(
            tagged(&guided),
            (SpecularBinding::Distance, [None, Some(filled.as_raw())])
        );
        rrdecode::set_specular_motion_enabled(true);
        assert_eq!(
            tagged(&guided),
            (SpecularBinding::Motion, [Some(motion.as_raw()), None])
        );
        rrdecode::set_specular_motion_enabled(false);
        assert_eq!(
            tagged(&guided),
            (SpecularBinding::Distance, [None, Some(filled.as_raw())])
        );
        guided.hit_distance = false;
        assert_eq!(tagged(&guided), (SpecularBinding::None, [None, None]));
        guided.hit_distance = true;
        guided.override_hit = None;
        assert_eq!(
            tagged(&guided),
            (SpecularBinding::Distance, [None, Some(decoded.as_raw())])
        );
    }

    #[test]
    fn an_exposure_tagged_for_ray_reconstruction_is_not_reported_after_another_evaluation() {
        use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
        let name = concat!(
            module_path!(),
            "::an_exposure_tagged_for_ray_reconstruction_is_not_reported_after_another_evaluation"
        );
        crate::cardmem::isolated_gpu_test_env(name, None, &[], || {
            let exposure =
                crate::test_images::texture(DXGI_FORMAT_R32_FLOAT, [1, 1], D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
            note_rr_exposure(Some(&exposure), true);
            assert!(rr_exposure_tagged());
            forget_rr_exposure();
            assert!(!rr_exposure_tagged());
            note_rr_exposure(Some(&exposure), false);
            note_rr_exposure(None, false);
            assert!(!rr_exposure_tagged());
        });
    }

    #[test]
    fn a_setup_is_drained_only_once_every_list_that_ran_it_is_done() {
        let flight = Flight::new();
        flight.began();
        flight.began();
        assert!(!flight.drain(Duration::ZERO, || 100));
        flight.submitted(7);
        assert!(!flight.landed(100));
        flight.submitted(5);
        assert!(!flight.landed(6));
        assert!(flight.drain(Duration::ZERO, || 7));
    }

    #[test]
    fn a_list_dropped_without_running_does_not_hold_the_drain() {
        let flight = Flight::new();
        flight.began();
        flight.dropped();
        assert!(flight.drain(Duration::ZERO, || 0));
    }

    #[test]
    fn a_drain_waits_for_the_card_and_gives_up_at_its_limit() {
        let flight = Flight::new();
        flight.began();
        flight.submitted(3);
        let asked = std::cell::Cell::new(0);
        assert!(flight.drain(Duration::from_secs(5), || {
            asked.set(asked.get() + 1);
            asked.get()
        }));
        assert_eq!(asked.get(), 3);
        flight.began();
        assert!(!flight.drain(Duration::from_millis(1), || u64::MAX));
    }

    #[test]
    fn following_a_list_to_the_card_allocates_nothing() {
        assert_eq!((size_of::<Landing<SR>>(), size_of::<Landing<RR>>()), (0, 0));
    }

    #[test]
    fn unused_slots_are_tagged_null_with_an_empty_extent() {
        let mut tags = Tags::new();
        tags.optional(abi::BUFFER_EXPOSURE, None, [1, 1]);
        tags.none(abi::BUFFER_SPECULAR_MOTION_VECTORS);
        tags.raw(abi::BUFFER_RESPONSIVITY_MASK, None, READ, [1920, 1080]);
        assert_eq!(tags.count, 3);
        for tag in &tags.tags()[..tags.count] {
            assert!(tag.resource.is_null());
            assert_eq!(tag.extent, abi::Extent::default());
            assert_eq!(tag.lifecycle, abi::VALID_UNTIL_EVALUATE);
        }
    }

    #[test]
    fn a_render_size_is_checked_against_the_range_streamline_names() {
        assert!(takes([1920, 1080], [1920, 1080], [3840, 2160]));
        assert!(!takes([1280, 720], [1920, 1080], [3840, 2160]));
        assert!(!takes([3840, 2161], [1920, 1080], [3840, 2160]));
        assert!(takes([1920, 1080], [0, 0], [0, 0]));
    }
}
