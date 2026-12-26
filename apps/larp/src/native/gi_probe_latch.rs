//! Refreshes the spacing latched by Screen Probes when GI quality is reset.
//! Adapted from the spacing latch in d8c94660 (GPL-3.0-or-later).

const RETAIL_RVA_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const RVA: u32 = 0x1EE_805E;
// cmp r15d, esi; cmovae r15d, esi
const STOCK: [u8; 7] = [0x41, 0x39, 0xf7, 0x44, 0x0f, 0x43, 0xfe];
// cmp r15d, esi; mov r15d, esi; nop
const PATCHED: [u8; 7] = [0x41, 0x39, 0xf7, 0x41, 0x89, 0xf7, 0x90];

fn enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

/// Takes the selected spacing on each reset, including Ultra (8 px) to High (32 px).
///
/// # Safety
/// Call during direct boot before any title thread could execute the reset.
pub(super) unsafe fn install(image: &larp_loader::LoadedImage, rva_hash: &str) {
    if !enabled(std::env::var("LARP_GI_PROBE_LATCH").ok().as_deref()) {
        return;
    }
    if rva_hash != RETAIL_RVA_HASH {
        tracing::warn!("GI probe spacing latch has no RVA for this build");
        return;
    }
    match super::read_baked_code::<{ STOCK.len() }>(image, ".text", RVA) {
        Some(STOCK) => {
            // SAFETY: read_baked_code validated mapped executable bytes and the
            // caller guarantees the title has not started. patch checks them again.
            if let Err(error) =
                unsafe { larp_loader::patch(image.base() + RVA as usize, &STOCK, &PATCHED) }
            {
                tracing::warn!("GI probe spacing latch at title+{RVA:#x}: {error}");
            } else {
                tracing::info!("GI probe spacing latch installed at title+{RVA:#x}");
            }
        }
        Some(PATCHED) => {
            tracing::info!("GI probe spacing latch already installed at title+{RVA:#x}")
        }
        found => tracing::warn!(
            "GI probe spacing latch at title+{RVA:#x} has unexpected bytes: {found:02x?}"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latch_defaults_on_and_accepts_explicit_off() {
        assert!(enabled(None));
        assert!(enabled(Some("on")));
        for value in ["0", " OFF ", "false"] {
            assert!(!enabled(Some(value)));
        }
    }

    #[test]
    fn latch_replaces_only_the_conditional_move() {
        assert_eq!(STOCK[..3], PATCHED[..3]);
        assert_eq!(STOCK[3..], [0x44, 0x0f, 0x43, 0xfe]);
        assert_eq!(PATCHED[3..], [0x41, 0x89, 0xf7, 0x90]);
    }
}
