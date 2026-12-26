//! Redirect only the culling view's corner calls, leaving other consumers on the title routine.

use std::sync::atomic::{AtomicUsize, Ordering};

use larp_game::{frustum as site, hooks::hooks};

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
type Corner = unsafe extern "system" fn(*const u8, f32, f32, *mut site::Point, *mut site::Point);

unsafe extern "system" fn corner(
    slot: *const u8,
    x: f32,
    y: f32,
    at_zero: *mut site::Point,
    at_one: *mut site::Point,
) {
    // SAFETY: the checked call sites pass the title's view slot and two writable
    // 16-byte output locations. The offsets are those used by the original callee.
    unsafe {
        let matrix = |offset| slot.add(offset).cast::<site::Matrix>().read_unaligned();
        if let Some((zero, one)) = site::corners(
            matrix(site::VIEW),
            matrix(site::PROJECTION),
            matrix(site::VIEWPORT),
            x,
            y,
        ) {
            at_zero.write(zero);
            at_one.write(one);
        } else {
            let original: Corner = std::mem::transmute(ORIGINAL.load(Ordering::Relaxed));
            original(slot, x, y, at_zero, at_one);
        }
    }
}

fn requested(value: Option<&str>) -> bool {
    crate::vehfree::on(value, false)
}

pub(crate) fn install(hash: &str, base: usize) {
    if !requested(std::env::var("LARP_F64_FRUSTUM").ok().as_deref()) || hooks(hash).is_none() {
        return;
    }
    // SAFETY: these addresses come from the known mapped image, before title threads start.
    if let Some(rva) = site::signature_mismatch(|rva, expected| unsafe {
        std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected
    }) {
        tracing::warn!(
            rva = format_args!("{rva:#x}"),
            "frustum corners: unexpected title code"
        );
        return;
    }
    ORIGINAL.store(base + site::CORNER, Ordering::Relaxed);
    for (i, &rva) in site::CALLERS.iter().enumerate() {
        let old = site::call_bytes(rva);
        // SAFETY: the call site and target were verified and the replacement ABI matches.
        if let Err(error) =
            unsafe { larp_loader::call_site(base + rva, &old, corner as *const () as usize) }
        {
            tracing::warn!(rva = format_args!("{rva:#x}"), %error, "frustum corners: call could not be replaced");
            for &installed in &site::CALLERS[..i] {
                let at = base + installed;
                // SAFETY: only the calls just installed above are restored.
                let rollback = unsafe {
                    let patched = (at as *const [u8; 5]).read();
                    larp_loader::patch(at, &patched, &site::call_bytes(installed))
                };
                if let Err(error) = rollback {
                    tracing::warn!(rva = format_args!("{installed:#x}"), %error, "frustum corners: call could not be restored");
                }
            }
            return;
        }
    }
    tracing::info!("frustum corners: installed");
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "system" fn fallback(
        _slot: *const u8,
        x: f32,
        y: f32,
        at_zero: *mut site::Point,
        at_one: *mut site::Point,
    ) {
        unsafe {
            at_zero.write([x, y, 0.0, 1.0]);
            at_one.write([x, y, 1.0, 1.0]);
        }
    }

    #[test]
    fn corner_calls_are_redirected_only_when_asked() {
        for value in [None, Some(""), Some("0"), Some("false"), Some("unknown")] {
            assert!(!requested(value), "{value:?}");
        }
        for value in [Some("1"), Some("true")] {
            assert!(requested(value), "{value:?}");
        }
    }

    #[test]
    fn singular_view_calls_the_original_with_both_output_slots() {
        let slot = [0u8; site::VIEWPORT + std::mem::size_of::<site::Matrix>()];
        let mut at_zero = [0.0; 4];
        let mut at_one = [0.0; 4];
        ORIGINAL.store(fallback as *const () as usize, Ordering::Relaxed);

        // All three matrices in this stand-in slot are singular.
        unsafe { corner(slot.as_ptr(), 123.0, 456.0, &mut at_zero, &mut at_one) };
        assert_eq!(at_zero, [123.0, 456.0, 0.0, 1.0]);
        assert_eq!(at_one, [123.0, 456.0, 1.0, 1.0]);
    }
}
