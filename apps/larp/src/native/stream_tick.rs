use std::sync::atomic::{AtomicUsize, Ordering::*};

use larp_game::hooks::Function;

const TICKING: u32 = 0x8_0000;
const RECORDED_VIEWPORT: u32 = 0xA21_0D10;
const VIEWPORTS: u32 = 0xA94_BBB0;
const VIEWPORT_BYTES: usize = 0x730;
const HALF_WIDTH: usize = 0x200;
const NEGATED_HALF_HEIGHT: usize = 0x214;
const FIELD_OF_VIEW: usize = 0x6D8;
const BIAS_BYPASSED: u32 = 0x712_87F0;
const GLOBAL_MIP_BIAS: u32 = 0x75B_3120;
const BAND_SCALE: u32 = 0x712_883C;
const PENDING: u32 = 0x712_90F0;
const PENDING_COUNT: u32 = 0x712_90F8;
const PENDING_BYTES: usize = 16;

static TITLE: AtomicUsize = AtomicUsize::new(0);

fn address(rva: u32) -> usize {
    TITLE.load(Relaxed) + rva as usize
}

macro_rules! title {
    ($rva:literal, fn($($argument:ty),*)) => {
        std::mem::transmute::<usize, unsafe extern "system" fn($($argument),*)>(address($rva))
    };
}

pub(super) unsafe fn place(base: usize, f: &Function) -> Result<(), larp_loader::DetourError> {
    TITLE.store(base, Release);
    unsafe { larp_loader::replace(base + f.rva, f.entry, stream_tick as *const () as usize) }
}

extern "system" fn stream_tick() {
    larp_hle::rtultra::sync_armed_frame(TITLE.load(Relaxed));
    unsafe {
        title!(0x4FA_B4B0, fn(u32))(TICKING);
        let recorded = (address(RECORDED_VIEWPORT) as *const i32).read();
        let viewport = address(VIEWPORTS).wrapping_add_signed(recorded as isize * VIEWPORT_BYTES as isize);
        let field = |at: usize| ((viewport + at) as *const f32).read();
        let width = (field(HALF_WIDTH) * 2.0 + 0.5) as i32;
        let height = (field(NEGATED_HALF_HEIGHT) * -2.0 + 0.5) as i32;
        title!(0x1B2_B380, fn(f32, i32, i32))(field(FIELD_OF_VIEW), width, height);
        let bypassed = (address(BIAS_BYPASSED) as *const u8).read() != 0;
        let scale = larp_gpu::sampler::stream_scale((address(GLOBAL_MIP_BIAS) as *const f32).read(), bypassed);
        (address(BAND_SCALE) as *mut [f32; 2]).write([scale, scale * scale]);
        let count = address(PENDING_COUNT) as *mut u16;
        let mut index = 0;
        while index < usize::from(count.read()) {
            let entry = (address(PENDING) as *const usize).read() + PENDING_BYTES * index;
            title!(0x220_09A0, fn(usize, usize))((entry as *const usize).read(), entry + 8);
            index += 1;
        }
        count.write(0);
        title!(0x3_A170, fn())();
        title!(0x4DA_28D0, fn(u32))(TICKING);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};

    #[derive(Debug, PartialEq)]
    enum Call {
        Began(u32),
        Viewport(f32, i32, i32),
        Pending(usize, usize),
        Streamed([f32; 2], u16),
        Ended(u32),
    }

    static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

    fn note(call: Call) {
        CALLS.lock().unwrap().push(call);
    }

    extern "system" fn began(flag: u32) {
        note(Call::Began(flag));
    }

    extern "system" fn viewport(fov: f32, width: i32, height: i32) {
        note(Call::Viewport(fov, width, height));
    }

    extern "system" fn pending(object: usize, argument: usize) {
        note(Call::Pending(object, argument));
    }

    extern "system" fn streamed() {
        let read = unsafe { ((address(BAND_SCALE) as *const [f32; 2]).read(), (address(PENDING_COUNT) as *const u16).read()) };
        note(Call::Streamed(read.0, read.1));
    }

    extern "system" fn ended(flag: u32) {
        note(Call::Ended(flag));
    }

    struct Image(usize);

    impl Image {
        fn new() -> Self {
            const BYTES: usize = 0xA95_0000;
            let base = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
            assert_ne!(base, 0);
            Image(base)
        }

        fn put(&self, rva: u32, bytes: &[u8]) {
            let at = self.0 + rva as usize;
            unsafe {
                assert!(!VirtualAlloc(at as *const _, bytes.len(), MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            }
        }

        fn stub(&self, rva: u32, stand_in: usize) {
            let mut jump = vec![0xFF, 0x25, 0, 0, 0, 0];
            jump.extend(stand_in.to_le_bytes());
            self.put(rva, &jump);
        }
    }

    #[test]
    fn the_replaced_tick_makes_the_title_s_calls_in_order_over_the_rendered_viewport() {
        let image = Image::new();
        image.stub(0x4FA_B4B0, began as *const () as usize);
        image.stub(0x1B2_B380, viewport as *const () as usize);
        image.stub(0x220_09A0, pending as *const () as usize);
        image.stub(0x3_A170, streamed as *const () as usize);
        image.stub(0x4DA_28D0, ended as *const () as usize);
        image.put(RECORDED_VIEWPORT, &1i32.to_le_bytes());
        let second = VIEWPORTS + VIEWPORT_BYTES as u32;
        image.put(second + HALF_WIDTH as u32, &1280.0f32.to_le_bytes());
        image.put(second + NEGATED_HALF_HEIGHT as u32, &(-720.0f32).to_le_bytes());
        image.put(second + FIELD_OF_VIEW as u32, &0.75f32.to_le_bytes());
        image.put(GLOBAL_MIP_BIAS, &(-1.0f32).to_le_bytes());
        image.put(BAND_SCALE, &[0; 8]);
        let entries: [[usize; 2]; 2] = [[0x1000, 7], [0x2000, 9]];
        image.put(PENDING, &(entries.as_ptr() as usize).to_le_bytes());
        let build = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
        let f = &larp_game::hooks::hooks(build).unwrap().upscaler_mode.as_ref().unwrap().stream_tick;
        image.put(f.rva as u32, f.entry);
        unsafe { place(image.0, f) }.unwrap();
        let tick = unsafe { std::mem::transmute::<usize, extern "system" fn()>(image.0 + f.rva) };
        for (bypassed, scale) in [(1u8, [1.0, 1.0]), (0, [2.0, 4.0])] {
            image.put(BIAS_BYPASSED, &[bypassed]);
            image.put(PENDING_COUNT, &2u16.to_le_bytes());
            tick();
            let argument = |index: usize| std::ptr::from_ref(&entries[index][1]) as usize;
            assert_eq!(
                std::mem::take(&mut *CALLS.lock().unwrap()),
                [
                    Call::Began(TICKING),
                    Call::Viewport(0.75, 2560, 1440),
                    Call::Pending(0x1000, argument(0)),
                    Call::Pending(0x2000, argument(1)),
                    Call::Streamed(scale, 0),
                    Call::Ended(TICKING),
                ]
            );
        }
    }
}
