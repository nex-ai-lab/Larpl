use std::sync::{
    Once,
    atomic::{
        AtomicBool,
        Ordering::{Acquire, Release},
    },
};

static HOOKED: AtomicBool = AtomicBool::new(false);

fn init_full() {
    static FULL: Once = Once::new();
    FULL.call_once(|| {
        let full = std::env::var_os("LARP_RT_DISTANT_FULL").is_some_and(|value| value == "1");
        larp_gpu::pipeline::set_distant_full(full);
    });
}

/// Reports that the title asks [`is_full`] before each distant shadow trace.
pub fn hooked() {
    init_full();
    HOOKED.store(true, Release);
}

/// Whether the full-rate trace can be switched on in this run at all.
pub fn available() -> Result<(), &'static str> {
    if HOOKED.load(Acquire) { Ok(()) } else { Err("the distant shadow trace of this game build cannot be changed") }
}

pub fn is_full() -> bool {
    init_full();
    larp_gpu::pipeline::distant_full_enabled()
}

/// Traces the distant shadows at full rate, or as the title does, from the next frame on.
pub fn set_full(on: bool) -> Result<(), &'static str> {
    if on {
        available()?;
    }
    init_full();
    larp_gpu::pipeline::set_distant_full(on);
    Ok(())
}
