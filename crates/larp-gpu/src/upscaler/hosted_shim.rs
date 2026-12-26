use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use super::{ObjectConfig, TitleFrame, control};
use crate::ffx;

const UNKNOWN_DESCTYPE: u32 = 2;
const PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;

const HDR: u32 = 1 << 0;
const DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const MV_JITTERED: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;
const DEPTH_INFINITE: u32 = 1 << 4;
const AUTO_EXPOSURE: u32 = 1 << 5;

const COLOR: usize = 0x18;
const DEPTH: usize = 0x48;
const VECTORS: usize = 0x78;
const EXPOSURE: usize = 0xA8;
const OUTPUT: usize = 0x138;

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

fn config_of(desc: *const u8) -> ObjectConfig {
    let flags: u32 = read(desc, 0x10);
    ObjectConfig {
        max_render: read(desc, 0x14),
        output: read(desc, 0x1C),
        hdr: flags & HDR != 0,
        depth_inverted: flags & DEPTH_INVERTED != 0,
        depth_infinite: flags & DEPTH_INFINITE != 0,
        auto_exposure: flags & AUTO_EXPOSURE != 0,
        vectors_jittered: flags & MV_JITTERED != 0,
        vectors_at_output: flags & DISPLAY_RESOLUTION_MV != 0,
    }
}

fn frame_of(desc: *const u8) -> TitleFrame {
    let planes: [f32; 2] = read(desc, 0x19C);
    TitleFrame {
        color: read(desc, COLOR),
        depth: read(desc, DEPTH),
        vectors: read(desc, VECTORS),
        exposure: read(desc, EXPOSURE),
        scene_exposure: 0,
        output: read(desc, OUTPUT),
        jitter: read(desc, 0x168),
        vectors_scale: read(desc, 0x170),
        render: read(desc, 0x178),
        output_size: read(desc, 0x180),
        frame_ms: read(desc, 0x190),
        pre_exposure: read(desc, 0x194),
        reset: read::<u8>(desc, 0x198) != 0,
        near: planes[0].min(planes[1]),
        far: planes[0].max(planes[1]),
        vfov_rad: read(desc, 0x1A4),
        readable: [false; 4],
        camera: crate::dlssfg::title_camera(),
    }
}

fn unknown(call: &str, kind: u64) -> u32 {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 8 {
        tracing::warn!(kind = format_args!("{kind:#x}"), "upscaler: a FidelityFX {call} of a kind not answered (said 8 times at most)");
    }
    UNKNOWN_DESCTYPE
}

fn id_in(context: *mut *mut c_void) -> usize {
    if context.is_null() { 0 } else { (unsafe { context.read() }) as usize }
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

/// `ffxCreateContext` for a title that still calls its FidelityFX imports.
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    if context.is_null() || desc.is_null() {
        return PARAMETER;
    }
    let kind: u64 = read(desc, 0);
    if kind != CREATE_UPSCALE {
        return unknown("creation", kind);
    }
    let id = NEXT_ID.fetch_add(1, Relaxed) * 16;
    let made = super::create(id, config_of(desc));
    unsafe { context.write(id as *mut c_void) };
    if made { ffx::OK } else { ffx::ERROR }
}

/// `ffxDestroyContext`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    let id = id_in(context);
    if id == 0 {
        return PARAMETER;
    }
    super::destroy(id);
    unsafe { context.write(std::ptr::null_mut()) };
    ffx::OK
}

/// `ffxDispatch`.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let id = id_in(context);
    if id == 0 || desc.is_null() {
        return PARAMETER;
    }
    let kind: u64 = read(desc, 0);
    if kind != DISPATCH_UPSCALE {
        return unknown("dispatch", kind);
    }
    let title_list: usize = read(desc, 0x10);
    if super::evaluate(id, title_list, &frame_of(desc)) { ffx::OK } else { ffx::ERROR }
}

/// `ffxQuery`.
pub extern "system" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return PARAMETER;
    }
    let id = id_in(context);
    let desc = desc.cast_const();
    match read::<u64>(desc, 0) {
        QUERY_PHASE_COUNT => {
            let (render, display): (u32, u32) = (read(desc, 0x10), read(desc, 0x14));
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return PARAMETER;
            }
            unsafe { out.write(super::phase_count(id, render, display)) };
            ffx::OK
        }
        QUERY_JITTER_OFFSET => {
            let (index, count): (i32, i32) = (read(desc, 0x10), read(desc, 0x14));
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return PARAMETER;
            }
            let [jx, jy] = super::jitter(index.rem_euclid(count) as u32, count as u32);
            unsafe {
                x.write(jx);
                y.write(jy);
            }
            ffx::OK
        }
        QUERY_GPU_MEMORY => {
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return PARAMETER;
            }
            unsafe {
                out.write_unaligned(super::vram_bytes(id));
                out.add(1).write_unaligned(0);
            }
            ffx::OK
        }
        other => {
            control::QUERIES[3].fetch_add(1, Relaxed);
            unknown("query", other)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Description<const N: usize>([u64; N]);

    impl<const N: usize> Description<N> {
        fn new(kind: u64) -> Self {
            let mut made = Description([0; N]);
            made.put(0, kind);
            made
        }

        fn put<T: Copy>(&mut self, offset: usize, value: T) {
            assert!(offset + size_of::<T>() <= N * 8);
            unsafe { self.0.as_mut_ptr().cast::<u8>().add(offset).cast::<T>().write_unaligned(value) };
        }

        fn bytes(&self) -> *const u8 {
            self.0.as_ptr().cast()
        }
    }

    fn frame() -> TitleFrame {
        TitleFrame {
            color: 0x1000,
            depth: 0x2000,
            vectors: 0x3000,
            exposure: 0x4000,
            scene_exposure: 0,
            output: 0x5000,
            jitter: [0.25, -0.125],
            vectors_scale: [1.0, 2.0],
            render: [1920, 1080],
            output_size: [3840, 2160],
            frame_ms: 8.25,
            pre_exposure: 1.5,
            reset: true,
            near: 0.1,
            far: 5000.0,
            vfov_rad: 0.9,
            readable: [false; 4],
            camera: None,
        }
    }

    #[test]
    fn a_title_s_dispatch_is_read_field_by_field() {
        let expected = frame();
        for planes in [[0.1_f32, 5000.0], [5000.0, 0.1]] {
            let mut desc = Description::<54>::new(DISPATCH_UPSCALE);
            assert_eq!(size_of_val(&desc.0), 0x1B0);
            desc.put(0x18, expected.color);
            desc.put(0x48, expected.depth);
            desc.put(0x78, expected.vectors);
            desc.put(0xA8, expected.exposure);
            desc.put(0x138, expected.output);
            desc.put(0x168, expected.jitter);
            desc.put(0x170, expected.vectors_scale);
            desc.put(0x178, expected.render);
            desc.put(0x180, expected.output_size);
            desc.put(0x190, expected.frame_ms);
            desc.put(0x194, expected.pre_exposure);
            desc.put(0x198, 1_u8);
            desc.put(0x19C, planes);
            desc.put(0x1A4, expected.vfov_rad);
            assert_eq!(format!("{:?}", frame_of(desc.bytes())), format!("{expected:?}"));
        }
    }

    #[test]
    fn a_title_s_creation_is_read_bit_by_bit() {
        for bits in 0..64_u32 {
            let mut desc = Description::<6>::new(CREATE_UPSCALE);
            desc.put(0x10, bits);
            desc.put(0x14, [2560_u32, 1440]);
            desc.put(0x1C, [3840_u32, 2160]);
            let config = ObjectConfig {
                max_render: [2560, 1440],
                output: [3840, 2160],
                hdr: bits & 1 != 0,
                vectors_at_output: bits & 2 != 0,
                vectors_jittered: bits & 4 != 0,
                depth_inverted: bits & 8 != 0,
                depth_infinite: bits & 16 != 0,
                auto_exposure: bits & 32 != 0,
            };
            assert_eq!(config_of(desc.bytes()), config);
        }
    }

    #[test]
    fn calls_with_nothing_to_answer_are_refused() {
        let null = std::ptr::null_mut();
        assert_eq!(create_context(null, std::ptr::null(), std::ptr::null()), PARAMETER);
        assert_eq!(destroy_context(null, std::ptr::null()), PARAMETER);
        assert_eq!(dispatch(null, std::ptr::null()), PARAMETER);
        assert_eq!(query(null, std::ptr::null_mut()), PARAMETER);
        let mut slot = std::ptr::null_mut();
        let wrong = Description::<6>::new(0x77);
        assert_eq!(create_context(&mut slot, wrong.bytes(), std::ptr::null()), UNKNOWN_DESCTYPE);
        assert!(slot.is_null());
    }

    #[test]
    fn the_jitter_query_answers_the_same_phase_for_a_wrapped_index() {
        let ask = |index: i32| {
            let (mut x, mut y) = (0.0_f32, 0.0_f32);
            let mut desc = Description::<5>::new(QUERY_JITTER_OFFSET);
            desc.put(0x10, index);
            desc.put(0x14, 18_i32);
            desc.put(0x18, &raw mut x);
            desc.put(0x20, &raw mut y);
            assert_eq!(query(std::ptr::null_mut(), desc.0.as_mut_ptr().cast()), ffx::OK);
            [x, y]
        };
        assert_eq!(ask(3), ask(21));
        assert_eq!(ask(-1), ask(17));
        assert_eq!(ask(0), [0.0, 1.0 / 3.0 - 0.5]);
    }
}
