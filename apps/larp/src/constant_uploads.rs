/// Patches the title's constant buffer uploads in the image at `base` to
/// allocate on 256 bytes of the transient pool, if it is a build we have
/// them for (`larp_game::hooks::Hooks::constant_alignments`): a table's
/// constant view in the fed graphics heap is then on 256 bytes of its card
/// buffer, and bound where it is with no copy where no heap view reads it
/// (`larp_gpu`'s `draw::table_constants`). Without them such a view is
/// copied into the list's scratch memory there, as any view off 256 bytes
/// is. Call before the title runs.
pub fn align(blake3_hex: &str, base: usize) {
    let Some(hooks) = larp_game::hooks::hooks(blake3_hex).filter(|h| !h.constant_alignments.is_empty()) else {
        tracing::warn!("hook: none for this build (constant buffer uploads): tables' constant views are copied");
        return;
    };
    let placed = hooks
        .constant_alignments
        .iter()
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet; `mov r8d, 10h` becomes
        // `mov r8d, 100h`.
        .filter(|&&rva| match unsafe { align_upload(base + rva) } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("hook: constant alignment at title+{rva:#x} not patched: {e}");
                false
            }
        })
        .count();
    tracing::debug!(
        "hook: {placed} of {} constant buffer uploads allocate on 256 bytes of the transient pool (bound in place)",
        hooks.constant_alignments.len()
    );
}

const RETAIL: [u8; 6] = [0x41, 0xB8, 0x10, 0, 0, 0];
const ALIGNED: [u8; 6] = [0x41, 0xB8, 0, 1, 0, 0];

unsafe fn align_upload(at: usize) -> Result<(), larp_loader::DetourError> {
    if unsafe { std::ptr::read_unaligned(at as *const [u8; 6]) } == ALIGNED {
        return Ok(());
    }
    unsafe { larp_loader::patch(at, &RETAIL, &ALIGNED) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_upload_is_aligned_once_and_other_code_is_left_alone() {
        let other = [0x41, 0xB8, 0x20, 0, 0, 0];
        for (code, left, aligned) in [(RETAIL, ALIGNED, true), (ALIGNED, ALIGNED, true), (other, other, false)] {
            let mut code = Box::new(code);
            assert_eq!(unsafe { align_upload(&raw mut *code as usize) }.is_ok(), aligned);
            assert_eq!(*code, left);
        }
    }
}
