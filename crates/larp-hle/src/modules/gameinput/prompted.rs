use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y,
};
use crate::vehicle::ptr_ok;

const SHOW_PROMPT: usize = 0x00b1_e6d0;
const SHOW_PROMPT_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
const SHOW_WORLD_PROMPT_CALL: usize = 0x006f_c1a1;
const SHOW_WORLD_PROMPT: usize = 0x00bb_6ed0;
const CONTEXT_PASS_LAST_CALL: usize = 0x006f_ae80;
const CONTEXT_PASS_TITLE: usize = 0x006f_be30;
const LIST_PASS_LAST_CALL: usize = 0x00ca_bde9;
const LIST_PASS_END: usize = 0x006f_aec0;

const CONTROL_COUNT: usize = 0x0ab7_7bd4;
const CONTROL_TABLE: usize = 0x0ab7_7bd8;
const CONTROL_GENERATION: usize = 0x0ab7_a315;
const CONTROL_STRIDE: u64 = 0x160;
const CONTROL_SOURCE_COUNT: u64 = 0x1c;
const CONTROL_SOURCES: u64 = 0x20;
const MAX_CONTROL_SOURCES: u32 = 64;

const PROMPT_FLAGS: u64 = 0x30;
const PROMPT_USABLE: u8 = 0x06;
const PROMPT_CONTROLS: u64 = 0x6c;
const PROMPT_CONTROL_COUNT: u64 = 0x84;
const MAX_PROMPT_CONTROLS: i32 = 6;

static BASE: AtomicUsize = AtomicUsize::new(0);
static GATHERED: AtomicU32 = AtomicU32::new(0);
static CONTEXT_PROMPTS: AtomicU32 = AtomicU32::new(0);
static LIST_PROMPTS: AtomicU32 = AtomicU32::new(0);

pub(super) fn prompted_buttons() -> u32 {
    CONTEXT_PROMPTS.load(Ordering::Relaxed) | LIST_PROMPTS.load(Ordering::Relaxed)
}

fn source_button(source: u32) -> u32 {
    match source {
        0x3000 => UP,
        0x3001 => RIGHT,
        0x3002 => DOWN,
        0x3003 => LEFT,
        0x3004 => Y,
        0x3005 => B,
        0x3006 => A,
        0x3007 => X,
        0x3008 => LEFT_SHOULDER,
        0x300a => LEFT_STICK,
        0x300b => RIGHT_SHOULDER,
        0x300d => RIGHT_STICK,
        0x300e => VIEW,
        0x300f => MENU,
        _ => 0,
    }
}

#[derive(Clone, Copy)]
struct Controls {
    table: u64,
    count: u32,
    generation: u8,
}

impl Controls {
    unsafe fn of_title(base: usize) -> Self {
        unsafe {
            Self {
                table: ((base + CONTROL_TABLE) as *const u64).read_unaligned(),
                count: ((base + CONTROL_COUNT) as *const u32).read_unaligned(),
                generation: ((base + CONTROL_GENERATION) as *const u8).read(),
            }
        }
    }

    unsafe fn buttons(&self, control: u16, generation: u8) -> u32 {
        if control == 0
            || generation == 0
            || generation != self.generation
            || u32::from(control) >= self.count
            || !ptr_ok(self.table)
        {
            return 0;
        }
        let entry = self.table + u64::from(control) * CONTROL_STRIDE;
        unsafe {
            let count = ((entry + CONTROL_SOURCE_COUNT) as *const u32).read_unaligned();
            let sources = ((entry + CONTROL_SOURCES) as *const u64).read_unaligned();
            if count > MAX_CONTROL_SOURCES || !ptr_ok(sources) {
                return 0;
            }
            (0..u64::from(count))
                .map(|i| source_button(((sources + i * 4) as *const u32).read_unaligned()))
                .fold(0, |all, button| all | button)
        }
    }

    unsafe fn prompt_buttons(&self, prompt: u64) -> u32 {
        if !ptr_ok(prompt) {
            return 0;
        }
        unsafe {
            if ((prompt + PROMPT_FLAGS) as *const u8).read() & PROMPT_USABLE == 0 {
                return 0;
            }
            let count = ((prompt + PROMPT_CONTROL_COUNT) as *const i32).read_unaligned();
            (0..count.clamp(0, MAX_PROMPT_CONTROLS) as u64)
                .map(|i| {
                    let control = prompt + PROMPT_CONTROLS + i * 4;
                    self.buttons((control as *const u16).read_unaligned(), ((control + 2) as *const u8).read())
                })
                .fold(0, |all, buttons| all | buttons)
        }
    }
}

fn gather(shown: u64, prompt: u64) {
    let base = BASE.load(Ordering::Acquire);
    if base != 0 && shown & 0xff != 0 {
        GATHERED.fetch_or(unsafe { Controls::of_title(base).prompt_buttons(prompt) }, Ordering::Relaxed);
    }
}

fn publish(pass: &AtomicU32) {
    pass.store(GATHERED.swap(0, Ordering::Relaxed), Ordering::Relaxed);
}

unsafe extern "C" fn prompt_shown(regs: *mut Regs) {
    let regs = unsafe { &*regs };
    gather(regs.rdx, regs.r8);
}

unsafe extern "C" fn world_prompt_shown(regs: *mut Regs) {
    let regs = unsafe { &*regs };
    gather(regs.r8, regs.rdx);
}

unsafe extern "C" fn context_pass_done(_: *mut Regs) {
    publish(&CONTEXT_PROMPTS);
}

unsafe extern "C" fn list_pass_done(_: *mut Regs) {
    publish(&LIST_PROMPTS);
}

/// Follows which pad buttons the title's on-screen prompts ask for.
///
/// # Safety
/// `base` is the mapped image of the known title build and no title thread runs yet.
pub unsafe fn install(base: usize) {
    let placed = unsafe {
        callhook::redirect_call(base + CONTEXT_PASS_LAST_CALL, base + CONTEXT_PASS_TITLE, context_pass_done)
            .and_then(|()| callhook::redirect_call(base + LIST_PASS_LAST_CALL, base + LIST_PASS_END, list_pass_done))
            .and_then(|()| {
                callhook::redirect_call(base + SHOW_WORLD_PROMPT_CALL, base + SHOW_WORLD_PROMPT, world_prompt_shown)
            })
            .and_then(|()| callhook::hook_entry(base + SHOW_PROMPT, &SHOW_PROMPT_PROLOGUE, prompt_shown))
    };
    match placed {
        Ok(()) => {
            BASE.store(base, Ordering::Release);
            tracing::info!("vehicle controls: the handbrake key answers on-screen prompts");
        }
        Err(e) => tracing::warn!(error = %e, "vehicle controls: prompts not followed, the handbrake key stays a handbrake"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GENERATION: u8 = 7;

    struct Title {
        table: Vec<u64>,
        _sources: Vec<Vec<u32>>,
    }

    impl Title {
        fn new(controls: &[&[u32]]) -> Self {
            let stride = CONTROL_STRIDE as usize / 8;
            let sources: Vec<Vec<u32>> = controls.iter().map(|sources| sources.to_vec()).collect();
            let mut table = vec![0u64; stride * (controls.len() + 1)];
            for (i, sources) in sources.iter().enumerate() {
                let entry = stride * (i + 1);
                table[entry + 3] = (sources.len() as u64) << 32;
                table[entry + 4] = sources.as_ptr() as u64;
            }
            Self { table, _sources: sources }
        }

        fn controls(&self) -> Controls {
            Controls {
                table: self.table.as_ptr() as u64,
                count: (self.table.len() as u64 * 8 / CONTROL_STRIDE) as u32,
                generation: GENERATION,
            }
        }
    }

    fn prompt(flags: u8, controls: &[(u16, u8)]) -> [u32; 0x98 / 4] {
        let mut prompt = [0u32; 0x98 / 4];
        prompt[PROMPT_FLAGS as usize / 4] = u32::from(flags);
        for (i, &(control, generation)) in controls.iter().enumerate() {
            prompt[PROMPT_CONTROLS as usize / 4 + i] = u32::from(control) | u32::from(generation) << 16;
        }
        prompt[PROMPT_CONTROL_COUNT as usize / 4] = controls.len() as u32;
        prompt
    }

    #[test]
    fn a_prompt_asks_for_the_pad_buttons_its_controls_are_mapped_to() {
        let title = Title::new(&[&[0x1020, 0x3007], &[0x3006], &[0x3009, 0x300b], &[0x1041]]);
        let asks = |flags, controls: &[(u16, u8)]| {
            let prompt = prompt(flags, controls);
            unsafe { title.controls().prompt_buttons(prompt.as_ptr() as u64) }
        };
        assert_eq!(asks(2, &[(1, GENERATION)]), X);
        assert_eq!(asks(4, &[(1, GENERATION)]), X);
        assert_eq!(asks(2, &[(1, GENERATION), (2, GENERATION)]), X | A);
        assert_eq!(asks(2, &[(3, GENERATION)]), RIGHT_SHOULDER);
        assert_eq!(asks(2, &[(4, GENERATION)]), 0);
        assert_eq!(asks(1, &[(1, GENERATION)]), 0);
        assert_eq!(asks(2, &[]), 0);
        assert_eq!(asks(2, &[(1, GENERATION - 1), (1, 0), (0, GENERATION), (5, GENERATION)]), 0);
        assert_eq!(unsafe { title.controls().prompt_buttons(0) }, 0);
    }

    #[test]
    fn every_pad_button_source_names_one_distinct_button() {
        let buttons: Vec<u32> = (0x3000..0x3014).map(source_button).filter(|&button| button != 0).collect();
        assert_eq!(buttons.len(), 14);
        assert_eq!(buttons.iter().fold(0, |all, button| all | button), 0x3fff);
        assert!(buttons.iter().all(|button| button.is_power_of_two()));
    }

    #[test]
    fn a_finished_pass_replaces_only_its_own_prompts() {
        let show = |buttons| GATHERED.fetch_or(buttons, Ordering::Relaxed);
        assert_eq!(prompted_buttons(), 0);
        show(X);
        assert_eq!(prompted_buttons(), 0);
        unsafe { context_pass_done(std::ptr::null_mut()) };
        assert_eq!(prompted_buttons(), X);
        show(B);
        unsafe { list_pass_done(std::ptr::null_mut()) };
        assert_eq!(prompted_buttons(), X | B);
        unsafe { context_pass_done(std::ptr::null_mut()) };
        assert_eq!(prompted_buttons(), B);
        unsafe { list_pass_done(std::ptr::null_mut()) };
        assert_eq!(prompted_buttons(), 0);
    }
}
