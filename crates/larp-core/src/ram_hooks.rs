//! One-shot post-warmup memory reclamation hooks.
//!
//! Allows the binary crate (`apps/larp`, which owns the `mimalloc` global
//! allocator) to register a cleanup callback (e.g., `mi_collect(true)`) that
//! `larp-gpu` triggers once off the render thread right after shader warmup
//! and menu-hold release complete.

use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

static HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());
static RAN: AtomicBool = AtomicBool::new(false);

/// Registers a callback to invoke once after warmup finishes.
pub fn register_post_warmup(hook: fn()) {
    let mut guard = HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    guard.push(hook);
}

/// Runs all registered post-warmup hooks at most once per process.
/// Returns `true` if this call actually fired the hooks.
pub fn run_post_warmup_once() -> bool {
    if RAN.swap(true, Ordering::AcqRel) {
        return false;
    }
    let hooks = {
        let mut guard = HOOKS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    for hook in hooks {
        hook();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    fn bump() {
        CALLS.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn post_warmup_runs_at_most_once() {
        register_post_warmup(bump);
        assert!(run_post_warmup_once());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        register_post_warmup(bump);
        assert!(!run_post_warmup_once());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    }
}
