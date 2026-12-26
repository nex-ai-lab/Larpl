use larp_gpu::dlssfg::Camera;
use larp_gpu::upscaler::{self, ObjectConfig, TitleFrame};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};

pub(super) const TABLE: u32 = 0x6300b50;
const SLOTS: usize = 17;
pub(super) const TABLE_BYTES: usize = SLOTS * size_of::<usize>();

const TITLE_SLOTS: [u32; SLOTS] = [
    0x28ef1a0, 0x5ebe2d0, 0x28ef1d0, 0x28ef470, 0x28ef530, 0x28ef550, 0x4380, 0x4380, 0x28ef560, 0x4380, 0x28ef680, 0x28ef6f0,
    0x28ef700, 0x28f0610, 0x28f0670, 0x28f0700, 0x4380,
];

const RECORDED_VIEWPORT: u32 = 0xa210d10;
const RENDERED_VIEWPORT: u32 = 0xa210d14;
const TRACKED_RESOURCES: u32 = 0xa943ab8;
const UPSCALER_MEMORY: u32 = 0x7bb4908;
const GUIDE_TARGETS: [u32; 3] = [0x9188b40, 0x9188b48, 0x9188b50];

const BLOCK_CONTEXT: usize = 0x12a8;
const BLOCK_FLAGS: usize = 0x12d8;
const RENDER_THREAD_FLAGS: u32 = 0x26;

const CONTEXT_CONSTANTS_BOUND: usize = 0x70c0;
const CONTEXT_WORK: usize = 0x121a4;
const CONTEXT_TRACKING: usize = 0x1220c;
const CONTEXT_RECORDER: usize = 0x12780;
const CONTEXT_LIST: usize = 0x127c8;

const READ: u16 = 0x103;
const READ_ANY_SHADER: u16 = 0x102;
const WRITE: u16 = 0x105;

const TITLE_PHASES: i32 = -1;

static TITLE: AtomicUsize = AtomicUsize::new(0);

fn address(rva: u32) -> usize {
    TITLE.load(Relaxed) + rva as usize
}

macro_rules! title {
    ($rva:literal, fn($($argument:ty),*) $(-> $result:ty)?) => {
        std::mem::transmute::<usize, unsafe extern "system" fn($($argument),*) $(-> $result)?>(address($rva))
    };
}

#[repr(C)]
struct View {
    _table: usize,
    resource: *mut Resource,
    _10: [u8; 2],
    mip_bits: u8,
    _13: [u8; 5],
    range: Range,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    first: u32,
    last: u16,
}

const WHOLE: Range = Range { first: u32::MAX, last: u16::MAX };

#[repr(C)]
struct Resource {
    _00: [u8; 0x12],
    tracked: u16,
    _14: [u8; 0xc],
    d3d12: usize,
    shader_view: usize,
    _30: [u8; 8],
    size: [u16; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Outputs {
    first: *mut View,
    first_target: usize,
    _10: usize,
    second: *mut View,
    second_target: usize,
    _28: usize,
    shown: *mut View,
}

#[repr(C)]
struct Constants {
    render: [f32; 4],
    _10: [u32; 4],
    output: [f32; 4],
    _30: [u32; 4],
    jitter: [f32; 2],
    translucent: u32,
    _4c: [u32; 5],
    separate: u32,
    _64: [u32; 27],
}

#[repr(C)]
struct Object {
    table: usize,
    mode: i32,
    clip_jitter: [[f32; 2]; 2],
    last_clip_jitter: [f32; 2],
    half_delta: [[f32; 2]; 2],
    debug: [f32; 4],
    _44: [u32; 5],
    outputs: Outputs,
    render_scale: u32,
    _94: u32,
    masks: u8,
    _99: [u8; 0x17],
    first_mask: usize,
    first_mask_view: usize,
    _c0: usize,
    second_mask: usize,
    second_mask_view: usize,
    _d8: [usize; 4],
    render: [u32; 2],
    output: [u32; 2],
    frame: u32,
    phases: i32,
    phase: [u32; 2],
    jitter_x: [f32; 2],
    jitter_y: [f32; 2],
    _128: usize,
    sharpness: f32,
    mip_bias: [u32; 4],
    dispatch_flags: u8,
    hdr: u8,
    auto_exposure: u8,
    depth_inverted: u8,
    depth_infinite: u8,
    endless_jitter: u8,
    _14a: u8,
    separate_translucency: u8,
    _14c: u32,
    result: *mut View,
    constants: Constants,
    constants_slot: u16,
    _22a: u16,
    asked_phases: i32,
}

#[repr(C)]
struct Parameters {
    color: *mut View,
    depth: *mut View,
    _10: [usize; 3],
    vectors: *mut View,
    exposure: *mut Resource,
    frame_ms: f32,
    _3c: u8,
    reset: u8,
    separate: u8,
    near: f32,
    far: f32,
    vfov_rad: f32,
    _4c: [u32; 5],
    translucent: u8,
    _64: [u32; 15],
    translucency_mask: u32,
}

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Object>() == 0x230);
    assert!(size_of::<Outputs>() == 0x38);
    assert!(size_of::<Constants>() == 0xd0);
    assert!(size_of::<Range>() == 8);
    assert!(offset_of!(Range, last) == 4);
    assert!(offset_of!(Object, mode) == 0x08);
    assert!(offset_of!(Object, clip_jitter) == 0x0c);
    assert!(offset_of!(Object, last_clip_jitter) == 0x1c);
    assert!(offset_of!(Object, half_delta) == 0x24);
    assert!(offset_of!(Object, debug) == 0x34);
    assert!(offset_of!(Object, outputs) == 0x58);
    assert!(offset_of!(Object, outputs) + offset_of!(Outputs, first_target) == 0x60);
    assert!(offset_of!(Object, outputs) + offset_of!(Outputs, second) == 0x70);
    assert!(offset_of!(Object, outputs) + offset_of!(Outputs, second_target) == 0x78);
    assert!(offset_of!(Object, outputs) + offset_of!(Outputs, shown) == 0x88);
    assert!(offset_of!(Object, render_scale) == 0x90);
    assert!(offset_of!(Object, masks) == 0x98);
    assert!(offset_of!(Object, first_mask) == 0xb0);
    assert!(offset_of!(Object, first_mask_view) == 0xb8);
    assert!(offset_of!(Object, second_mask) == 0xc8);
    assert!(offset_of!(Object, second_mask_view) == 0xd0);
    assert!(offset_of!(Object, render) == 0xf8);
    assert!(offset_of!(Object, output) == 0x100);
    assert!(offset_of!(Object, frame) == 0x108);
    assert!(offset_of!(Object, phases) == 0x10c);
    assert!(offset_of!(Object, phase) == 0x110);
    assert!(offset_of!(Object, jitter_x) == 0x118);
    assert!(offset_of!(Object, jitter_y) == 0x120);
    assert!(offset_of!(Object, sharpness) == 0x130);
    assert!(offset_of!(Object, mip_bias) == 0x134);
    assert!(offset_of!(Object, dispatch_flags) == 0x144);
    assert!(offset_of!(Object, hdr) == 0x145);
    assert!(offset_of!(Object, auto_exposure) == 0x146);
    assert!(offset_of!(Object, depth_inverted) == 0x147);
    assert!(offset_of!(Object, depth_infinite) == 0x148);
    assert!(offset_of!(Object, endless_jitter) == 0x149);
    assert!(offset_of!(Object, separate_translucency) == 0x14b);
    assert!(offset_of!(Object, result) == 0x150);
    assert!(offset_of!(Object, constants) == 0x158);
    assert!(offset_of!(Constants, output) == 0x178 - 0x158);
    assert!(offset_of!(Constants, jitter) == 0x198 - 0x158);
    assert!(offset_of!(Constants, translucent) == 0x1a0 - 0x158);
    assert!(offset_of!(Constants, separate) == 0x1b8 - 0x158);
    assert!(offset_of!(Object, constants_slot) == 0x228);
    assert!(offset_of!(Object, asked_phases) == 0x22c);
    assert!(offset_of!(View, resource) == 0x08);
    assert!(offset_of!(View, mip_bits) == 0x12);
    assert!(offset_of!(View, range) == 0x18);
    assert!(offset_of!(Resource, tracked) == 0x12);
    assert!(offset_of!(Resource, d3d12) == 0x20);
    assert!(offset_of!(Resource, shader_view) == 0x28);
    assert!(offset_of!(Resource, size) == 0x38);
    assert!(offset_of!(Parameters, vectors) == 0x28);
    assert!(offset_of!(Parameters, exposure) == 0x30);
    assert!(offset_of!(Parameters, frame_ms) == 0x38);
    assert!(offset_of!(Parameters, reset) == 0x3d);
    assert!(offset_of!(Parameters, separate) == 0x3e);
    assert!(offset_of!(Parameters, near) == 0x40);
    assert!(offset_of!(Parameters, far) == 0x44);
    assert!(offset_of!(Parameters, vfov_rad) == 0x48);
    assert!(offset_of!(Parameters, translucent) == 0x60);
    assert!(offset_of!(Parameters, translucency_mask) == 0xa0);
};

fn bytes(entries: [usize; SLOTS]) -> [u8; TABLE_BYTES] {
    let mut bytes = [0; TABLE_BYTES];
    for (into, entry) in bytes.chunks_exact_mut(size_of::<usize>()).zip(entries) {
        into.copy_from_slice(&entry.to_le_bytes());
    }
    bytes
}

fn native_slots() -> [usize; SLOTS] {
    [
        delete as *const () as usize,
        describe as *const () as usize,
        create as *const () as usize,
        destroy as *const () as usize,
        remake as *const () as usize,
        result_view as *const () as usize,
        nothing as *const () as usize,
        nothing as *const () as usize,
        jitter as *const () as usize,
        nothing as *const () as usize,
        render_size as *const () as usize,
        output_size as *const () as usize,
        evaluate as *const () as usize,
        make_targets as *const () as usize,
        read_debug as *const () as usize,
        skip as *const () as usize,
        nothing as *const () as usize,
    ]
}

pub(super) fn title_table(base: usize) -> [u8; TABLE_BYTES] {
    bytes(TITLE_SLOTS.map(|rva| base + rva as usize))
}

pub(super) fn native_table(base: usize) -> [u8; TABLE_BYTES] {
    TITLE.store(base, Release);
    bytes(native_slots())
}

unsafe extern "system" fn delete(this: *mut Object, free: i32) -> *mut Object {
    if free != 0 {
        unsafe { title!(0x4d9c130, fn(*mut Object, usize))(this, size_of::<Object>()) };
    }
    this
}

unsafe extern "system" fn describe(_this: *mut Object, needs: *mut u8) {
    unsafe { *needs |= 0x40 };
}

unsafe extern "system" fn nothing() {}

unsafe extern "system" fn create(this: *mut Object) {
    unsafe {
        (*this).frame = 0;
        title!(0x28f0710, fn(*mut Object))(this);
        let (render, output) = ((*this).render, (*this).output);
        title!(0x575a260, fn(u32, u32, u32, u32))(render[0], render[1], output[0], output[1]);
        (*this).constants_slot = title!(0x8e8930, fn(u32, u8) -> u16)(0xe4eb_dc92, 3);
        upscaler::create(
            this as usize,
            ObjectConfig {
                max_render: render,
                output,
                hdr: (*this).hdr != 0,
                depth_inverted: (*this).depth_inverted != 0,
                depth_infinite: (*this).depth_infinite != 0,
                auto_exposure: (*this).auto_exposure != 0,
                vectors_jittered: false,
                vectors_at_output: false,
            },
        );
        (*this).phases = match (*this).asked_phases {
            TITLE_PHASES => upscaler::phase_count(this as usize, render[0], output[0]),
            asked => asked,
        };
        bias_mips(this);
    }
}

static MANUAL_MIP_BIAS: AtomicBool = AtomicBool::new(false);

pub(super) fn use_manual_mip_bias() {
    MANUAL_MIP_BIAS.store(true, Relaxed);
}

fn set_manual_bias(words: &mut [u32; 4], render: u32, output: u32) {
    words[0] = 2;
    words[2] = larp_gpu::sampler::upscaler_mip_bias(render as i32, output as i32).to_bits();
}

unsafe fn bias_mips(this: *mut Object) {
    unsafe {
        let (render, output) = ((*this).render[0], (*this).output[0]);
        if MANUAL_MIP_BIAS.load(Relaxed) {
            set_manual_bias(&mut (*this).mip_bias, render, output);
        }
        title!(0x13f44a0, fn(*mut [u32; 4], u32, u32))(&raw mut (*this).mip_bias, render, output);
    }
}

unsafe fn release(held: *mut usize, view: bool) {
    unsafe {
        let object = held.read();
        if object != 0 {
            if view {
                title!(0x1b78860, fn(usize))(object);
            } else {
                title!(0x529c130, fn(usize))(object);
            }
            held.write(0);
        }
    }
}

unsafe extern "system" fn destroy(this: *mut Object) {
    unsafe {
        upscaler::destroy(this as usize);
        title!(0x28f1a00, fn(*mut Object))(this);
        release(&raw mut (*this).first_mask_view, true);
        release(&raw mut (*this).first_mask, false);
        release(&raw mut (*this).second_mask_view, true);
        release(&raw mut (*this).second_mask, false);
        release((&raw mut (*this).result).cast(), false);
        title!(0x28f1a70, fn())();
    }
}

unsafe extern "system" fn remake(this: *mut Object) {
    unsafe {
        destroy(this);
        create(this);
    }
}

unsafe extern "system" fn result_view(this: *mut Object) -> usize {
    unsafe {
        let view = (*this).result;
        if view.is_null() || (*view).resource.is_null() { 0 } else { (*(*view).resource).shader_view }
    }
}

fn viewport_index(rva: u32) -> i32 {
    unsafe { (address(rva) as *const i32).read_volatile() }
}

fn viewport(rva: u32) -> usize {
    jitter_slot(viewport_index(rva))
}

fn jitter_slot(viewport: i32) -> usize {
    (viewport & 1) as usize
}

unsafe extern "system" fn jitter(this: *mut Object) {
    unsafe {
        let viewport = viewport(RECORDED_VIEWPORT);
        refresh_phases(this);
        let phase = (*this).phase[viewport];
        let [x, y] = phase_jitter((*this).endless_jitter == 1, upscaler::trained_on_halton(), phase, (*this).phases);
        (*this).jitter_x[viewport] = x;
        (*this).jitter_y[viewport] = y;
        super::pt_frontdoor::note_jitter(viewport,[-x,-y],(*this).depth_inverted!=0);
        title!(0x6e3250, fn(*mut Object, *const [f32; 2]))(this, &clip_jitter([x, y]));
    }
}

fn phase_jitter(endless: bool, trained_on_halton: bool, phase: u32, phases: i32) -> [f32; 2] {
    if endless && !trained_on_halton {
        upscaler::endless_jitter(phase)
    } else {
        upscaler::jitter(phase, phases.max(1) as u32)
    }
}

unsafe fn refresh_phases(this: *mut Object) {
    unsafe {
        upscaler::follow_taken_choice(this as usize);
        if (*this).asked_phases == TITLE_PHASES
            && let Some(phases) = upscaler::changed_phase_count(this as usize, (*this).render[0], (*this).output[0])
        {
            (*this).phases = phases;
            (*this).phase = [0; 2];
            frames(this).store(0, Relaxed);
        }
    }
}

unsafe fn frames<'a>(this: *mut Object) -> &'a AtomicU32 {
    unsafe { AtomicU32::from_ptr(&raw mut (*this).frame) }
}

unsafe fn next_phase(this: *mut Object) -> u32 {
    unsafe { frames(this).fetch_add(1, Relaxed) % (*this).phases.max(1) as u32 }
}

fn clip_jitter([x, y]: [f32; 2]) -> [f32; 2] {
    [2.0 * x, -2.0 * y]
}

unsafe extern "system" fn render_size(this: *mut Object, width: *mut i32, height: *mut i32, out_width: i32, out_height: i32) -> i32 {
    let (w, h) = upscaler::control::render_size(out_width, out_height);
    unsafe {
        (*this).render_scale = u32::from(title!(0x75140, fn() -> u8)());
        width.write(w);
        height.write(h);
    }
    h
}

unsafe extern "system" fn output_size(_this: *mut Object, width: *mut i32, height: *mut i32, out_width: i32, out_height: i32) -> i32 {
    unsafe {
        width.write(out_width);
        height.write(out_height);
    }
    out_height
}

unsafe extern "system" fn make_targets(this: *mut Object) {
    unsafe {
        title!(0x28f0710, fn(*mut Object))(this);
        let memory = address(UPSCALER_MEMORY) as *mut u64;
        memory.write(memory.read().wrapping_add(upscaler::vram_bytes(this as usize)));
    }
}

unsafe extern "system" fn read_debug(this: *mut Object) {
    unsafe {
        let read = title!(0x501aca0, fn(u32, f32) -> f32);
        (*this).debug = [0x553f_984f, 0xd1ff_91c9, 0xdf76_acb7, 0xb068_cea0].map(|name| read(name, 0.0));
    }
}

unsafe extern "system" fn skip(this: *mut Object, _skip: u8) {
    unsafe { (*this).outputs.shown = (*this).result };
    upscaler::skipped(this as usize);
}

unsafe extern "system" fn evaluate(this: *mut Object, outputs: *mut Outputs, parameters: *const Parameters) -> *mut Outputs {
    unsafe {
        (*this).outputs.shown = (*this).result;
        if let Some(block) = crate::hooks::title_tls_block() {
            record(this, block, parameters);
        }
        outputs.write((*this).outputs);
    }
    outputs
}

fn is_tracked(index: u16, count: u16) -> bool {
    index.wrapping_sub(1) < count
}

unsafe fn transition(context: usize, resource: *mut Resource, range: Range, state: u16) -> bool {
    unsafe {
        let count = (address(TRACKED_RESOURCES) as *const u16).read_volatile();
        if resource.is_null() || !is_tracked((*resource).tracked, count) {
            return false;
        }
        let tracking = ((context + CONTEXT_TRACKING) as *const u8).read_volatile() == 1;
        ((context + CONTEXT_WORK) as *mut u8).write(1);
        title!(0x4dbce00, fn(usize, u8, *mut Resource, *const Range, u16))(context, 0, resource, &range, state);
        tracking
    }
}

unsafe fn transition_view(context: usize, view: *mut View, state: u16) -> bool {
    unsafe { !view.is_null() && transition(context, (*view).resource, (*view).range, state) }
}

unsafe fn read_guides(context: usize) -> [bool; 3] {
    if !upscaler::reads_guides() {
        return [false; 3];
    }
    unsafe { super::pt_frontdoor::read_wet(context); }
    GUIDE_TARGETS.map(|target| unsafe {
        let view = (address(target) as *const *mut View).read_volatile();
        transition_view(context, view, READ)
    })
}

unsafe fn texture(view: *mut View) -> Option<(usize, [u32; 2])> {
    unsafe {
        if view.is_null() || (*view).resource.is_null() {
            return None;
        }
        let resource = (*view).resource;
        let size = (*resource).size.map(|extent| mip_extent(extent, (*view).mip_bits));
        Some(((*resource).d3d12, size))
    }
}

fn mip_extent(extent: u16, mip_bits: u8) -> u32 {
    u32::from((extent >> (mip_bits >> 1 & 0xf)).max(1))
}

unsafe fn title_list(context: usize) -> usize {
    unsafe {
        let recorder = context + CONTEXT_RECORDER;
        ((context + CONTEXT_WORK) as *mut u8).write(1);
        title!(0x4e34020, fn(usize))(recorder);
        let list = (context + CONTEXT_LIST) as *const usize;
        if list.read_volatile() == 0 {
            title!(0x188430, fn(usize))(recorder);
        }
        list.read_volatile()
    }
}

unsafe fn frame_of(
    this: *mut Object,
    output: *mut View,
    parameters: &Parameters,
    jitter: [f32; 2],
    readable: [bool; 4],
    scene_exposure: usize,
    camera: Option<Camera>,
) -> Option<TitleFrame> {
    unsafe {
        let (color, render) = texture(parameters.color)?;
        let (depth, _) = texture(parameters.depth)?;
        let (vectors, _) = texture(parameters.vectors)?;
        let (output, output_size) = texture(output)?;
        Some(TitleFrame {
            color,
            depth,
            vectors,
            exposure: if has_exposure(this, parameters) { (*parameters.exposure).d3d12 } else { 0 },
            scene_exposure,
            output,
            jitter: jitter.map(|v| -v),
            vectors_scale: [1.0; 2],
            render,
            output_size,
            frame_ms: parameters.frame_ms,
            pre_exposure: 1.0,
            reset: parameters.reset != 0,
            near: parameters.near,
            far: parameters.far,
            vfov_rad: parameters.vfov_rad,
            readable,
            camera,
        })
    }
}

unsafe fn has_exposure(this: *mut Object, parameters: &Parameters) -> bool {
    unsafe { !parameters.exposure.is_null() && (*this).auto_exposure == 0 }
}

fn rr_exposure_resource(resource: Option<&Resource>) -> usize {
    resource.filter(|r| r.size == [1, 1]).map_or(0, |r| r.d3d12)
}

unsafe fn record(this: *mut Object, block: usize, parameters: *const Parameters) {
    unsafe {
        let context = ((block + BLOCK_CONTEXT) as *const usize).read_volatile();
        let flags = ((block + BLOCK_FLAGS) as *const u32).read_volatile();
        let parameters_at = parameters;
        let parameters = &*parameters;
        let output = if (*this).outputs.shown.is_null() { (*this).outputs.first } else { (*this).outputs.shown };
        let [_, depth, _] = [parameters.color, parameters.depth, parameters.vectors].map(|input| transition_view(context, input, READ));
        let [albedo, normal, specular] = read_guides(context);
        transition_view(context, output, WRITE);
        // Parameters +0x30 is the title resource, even when the SR object
        // measures exposure internally. Confirm its backing before transitioning.
        let scene_exposure = if upscaler::reads_scene_exposure() {
            rr_exposure_resource(parameters.exposure.as_ref())
        } else {
            0
        };
        if has_exposure(this, parameters) || scene_exposure != 0 {
            transition(context, parameters.exposure, WHOLE, READ_ANY_SHADER);
        }
        let drawn_viewport = viewport_index(if flags & RENDER_THREAD_FLAGS != 0 { RENDERED_VIEWPORT } else { RECORDED_VIEWPORT });
        let camera = crate::hooks::viewport_camera(drawn_viewport);
        let drawn = jitter_slot(drawn_viewport);
        let jitter = [(*this).jitter_x[drawn], (*this).jitter_y[drawn]];
        bias_mips(this);
        let list = title_list(context);
        refresh_phases(this);
        if let Some(frame) = frame_of(this, output, parameters, jitter, [albedo, normal, specular, depth], scene_exposure, camera) {
            upscaler::evaluate(this as usize, list, &frame);
        }
        (*this).phase[viewport(RENDERED_VIEWPORT)] = next_phase(this);
        title!(0x575f0, fn(usize))(context);
        transition_view(context, output, READ);
        if (*this).separate_translucency == 1 {
            compose_translucency(this, context, parameters_at, jitter);
        }
    }
}

fn extents([w, h]: [u32; 2]) -> [f32; 4] {
    let (w, h) = (w as f32, h as f32);
    [w, h, 1.0 / w, 1.0 / h]
}

unsafe fn compose_translucency(this: *mut Object, context: usize, parameters: *const Parameters, jitter: [f32; 2]) {
    unsafe {
        let constants = &raw mut (*this).constants;
        (*constants).translucent = u32::from((*parameters).translucent);
        (*constants).render = extents((*this).render);
        (*constants).output = extents((*this).output);
        (*constants).jitter = jitter;
        (*constants).separate = u32::from((*parameters).separate);
        title!(0x28f0c80, fn(*mut Constants, u32))(constants, (*parameters).translucency_mask);
        let slot = u32::from((*this).constants_slot);
        if slot != 0 {
            let placed =
                title!(0x4e3d460, fn(usize, u32, *const Constants, u32) -> usize)(context, slot, constants, size_of::<Constants>() as u32);
            title!(0x4da8e20, fn(usize, u32, usize))(context, slot, placed);
            ((context + CONTEXT_CONSTANTS_BOUND + (slot as usize >> 2) * 2) as *mut u16).write(0);
        }
        title!(0x28f0d50, fn(*const Parameters))(parameters);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_bias_updates_only_mode_and_value_on_each_evaluation() {
        let mut words = [0, 11, 22, 33];
        for render in [2560, 1280, 3840] {
            set_manual_bias(&mut words, render, 3840);
            let bias = larp_gpu::sampler::upscaler_mip_bias(render as i32, 3840);
            assert_eq!(words, [2, 11, bias.to_bits(), 33]);
        }
    }

    #[test]
    fn every_slot_of_the_table_is_ours_and_none_is_the_title_s() {
        let base = 0x1_4000_0000;
        let (title, native) = (title_table(base), native_table(base));
        let entry = |table: &[u8; TABLE_BYTES], slot: usize| {
            usize::from_le_bytes(table[slot * 8..slot * 8 + 8].try_into().unwrap())
        };
        for slot in 0..SLOTS {
            assert_eq!(entry(&title, slot), base + TITLE_SLOTS[slot] as usize);
            assert_eq!(entry(&native, slot), native_slots()[slot]);
            assert!(!TITLE_SLOTS.contains(&(entry(&native, slot).wrapping_sub(base) as u32)));
        }
    }

    #[test]
    fn the_table_lies_within_one_page() {
        assert!(TABLE as usize % 4096 + TABLE_BYTES <= 4096);
        assert_eq!(TABLE_BYTES, 0x88);
    }

    fn centered_discrepancy(points: &[[f64; 2]]) -> f64 {
        let n = points.len() as f64;
        let off = |v: f64| (v - 0.5).abs();
        let alone = |p: &[f64; 2]| p.iter().map(|&v| 1.0 + 0.5 * off(v) - 0.5 * off(v) * off(v)).product::<f64>();
        let paired = |p: &[f64; 2], q: &[f64; 2]| {
            (0..2).map(|i| 1.0 + 0.5 * off(p[i]) + 0.5 * off(q[i]) - 0.5 * (p[i] - q[i]).abs()).product::<f64>()
        };
        let singles: f64 = points.iter().map(alone).sum();
        let pairs: f64 = points.iter().flat_map(|p| points.iter().map(move |q| paired(p, q))).sum();
        ((13.0_f64 / 12.0).powi(2) - 2.0 / n * singles + pairs / (n * n)).sqrt()
    }

    fn dispersion(trained_on_halton: bool, phases: i32) -> f64 {
        let points: Vec<_> = (0..phases as u32)
            .map(|phase| phase_jitter(true, trained_on_halton, phase, phases).map(|v| f64::from(v) + 0.5))
            .collect();
        centered_discrepancy(&points)
    }

    #[test]
    fn dlss_gets_halton_even_when_the_title_asks_for_its_endless_sequence() {
        let [x, y] = phase_jitter(true, true, 0, 32);
        assert!(x == 0.0 && (y + 1.0 / 6.0).abs() < 1e-6, "{x} {y}");
        for phase in 0..96 {
            assert_eq!(phase_jitter(true, true, phase, 32), upscaler::jitter(phase, 32));
            assert_eq!(phase_jitter(false, false, phase, 32), upscaler::jitter(phase, 32));
        }
        assert!(dispersion(true, 32) <= 0.04, "{}", dispersion(true, 32));
        assert!(dispersion(false, 32) > 0.08, "{}", dispersion(false, 32));
    }

    #[test]
    fn other_upscalers_keep_the_title_s_endless_sequence() {
        assert_eq!(phase_jitter(true, false, 0, 32), [0.0, 0.0]);
        for phase in 0..96 {
            assert_eq!(phase_jitter(true, false, phase, 32), upscaler::endless_jitter(phase));
        }
        assert_ne!(phase_jitter(true, false, 33, 32), phase_jitter(true, false, 1, 32));
    }

    #[test]
    fn rr_exposure_requires_a_backed_one_texel_resource() {
        let mut resource = Resource {
            _00: [0; 0x12], tracked: 1, _14: [0; 0xc], d3d12: 0, shader_view: 0, _30: [0; 8], size: [1, 1],
        };
        assert_eq!(rr_exposure_resource(None), 0);
        assert_eq!(rr_exposure_resource(Some(&resource)), 0);
        resource.d3d12 = 42;
        assert_eq!(rr_exposure_resource(Some(&resource)), 42);
        resource.size = [1, 2];
        assert_eq!(rr_exposure_resource(Some(&resource)), 0);
    }

    #[test]
    fn clip_jitter_flips_only_y() {
        assert_eq!(clip_jitter([0.25, -0.5]), [0.5, 1.0]);
    }

    #[test]
    fn resources_out_of_the_tracked_range_are_left_alone() {
        assert!(!is_tracked(0, 100));
        assert!(is_tracked(1, 100));
        assert!(is_tracked(100, 100));
        assert!(!is_tracked(101, 100));
        assert!(!is_tracked(1, 0));
    }

    #[test]
    fn a_recorded_frame_keeps_its_pose_when_the_viewport_records_move_on() {
        const TABLE: usize = 0x40;
        const RECORD: usize = 0x730;
        let viewports = larp_game::hooks::Viewports {
            table: TABLE,
            record: RECORD,
            index: [0, 4],
            thread_flags: 0,
            thread_mask: RENDER_THREAD_FLAGS,
            camera: 0xc0,
            perspective: 0x6d0,
        };
        let mut image = vec![0u32; (TABLE + 16 * RECORD) / 4];
        let mut place = |viewport: usize, eye: f32| {
            let record = (TABLE + viewport * RECORD) / 4;
            let matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [eye, 2.0, 3.0, 1.0]];
            for (at, value) in matrix.iter().flatten().enumerate() {
                image[record + 0xc0 / 4 + at] = f32::to_bits(*value);
            }
            for (at, value) in [0.15_f32, 5000.0, 57.0, 16.0 / 9.0].into_iter().enumerate() {
                image[record + 0x6d0 / 4 + at] = value.to_bits();
            }
            image.as_ptr() as usize
        };
        place(2, 20.0);
        let base = place(3, 30.0);
        let read = |viewport: i32| unsafe { crate::hooks::read_viewport(&viewports, base, viewport) };
        assert!(read(-1).is_none() && read(16).is_none());

        let mut resource: Resource = unsafe { std::mem::zeroed() };
        resource.size = [2560, 1440];
        let mut view: View = unsafe { std::mem::zeroed() };
        view.resource = &raw mut resource;
        let mut parameters: Parameters = unsafe { std::mem::zeroed() };
        [parameters.color, parameters.depth, parameters.vectors] = [&raw mut view; 3];
        let mut object: Object = unsafe { std::mem::zeroed() };
        let mut record = |viewport: i32| unsafe {
            frame_of(&raw mut object, &raw mut view, &parameters, [0.0; 2], [false; 4], 0, read(viewport)).unwrap()
        };
        let (even, odd) = (record(2), record(3));
        place(2, 21.0);
        assert_eq!(place(3, 31.0), base);
        let eye = |frame: &TitleFrame| frame.camera.unwrap().matrix[3];
        assert_eq!((eye(&even), eye(&odd)), ([20.0, 2.0, 3.0, 1.0], [30.0, 2.0, 3.0, 1.0]));
        assert_eq!(eye(&record(3)), [31.0, 2.0, 3.0, 1.0]);
        let camera = odd.camera.unwrap();
        assert_eq!([camera.near, camera.far, camera.fov_degrees, camera.aspect], [0.15, 5000.0, 57.0, 16.0 / 9.0]);
        assert_eq!([2, 3].map(jitter_slot), [0, 1]);
    }

    #[test]
    fn a_changed_render_scale_restarts_the_jitter_sequence_once() {
        let mut object: Object = unsafe { std::mem::zeroed() };
        object.asked_phases = TITLE_PHASES;
        (object.render, object.output) = ([2560, 1440], [3840, 2160]);
        let this = &raw mut object;
        let id = this as usize;
        let config = ObjectConfig {
            max_render: [3840, 2160],
            output: [3840, 2160],
            hdr: true,
            depth_inverted: true,
            depth_infinite: false,
            auto_exposure: false,
            vectors_jittered: false,
            vectors_at_output: false,
        };
        upscaler::create(id, config);
        let state = move || unsafe { ((*this).phases, (*this).frame, (*this).phase) };
        let run = move |frames: u32| unsafe {
            for frame in 0..frames {
                refresh_phases(this);
                (*this).phase[frame as usize & 1] = next_phase(this);
            }
        };
        run(7);
        let quality = upscaler::phase_count(id, 2560, 3840);
        assert_eq!(state(), (quality, 7, [6, 5]));

        unsafe { (*this).render = [1280, 720] };
        unsafe { refresh_phases(this) };
        let ultra = upscaler::phase_count(id, 1280, 3840);
        assert_ne!(ultra, quality);
        assert_eq!(state(), (ultra, 0, [0; 2]));
        run(5);
        assert_eq!(state(), (ultra, 5, [4, 3]));
        upscaler::destroy(id);
    }

    #[test]
    fn a_view_s_mip_halves_its_size_down_to_one() {
        assert_eq!(mip_extent(3840, 0), 3840);
        assert_eq!(mip_extent(3840, 1), 3840);
        assert_eq!(mip_extent(3840, 1 << 1), 1920);
        assert_eq!(mip_extent(2, 5 << 1), 1);
    }

    #[test]
    fn sizes_go_with_their_reciprocals() {
        assert_eq!(extents([1920, 1080]), [1920.0, 1080.0, 1.0 / 1920.0, 1.0 / 1080.0]);
    }
}
