//! Interim startup-race guard for the loading-screen call at `0x4FD1C39`.
//!
//! Prevents entering `0x122190` while frame heap 1 is uninitialized and the
//! thread context still carries pending dirty constant bit `0x0800`. Remove
//! once the underlying startup ordering race is fixed at its source.
//!
//! When frame heap 1 is ready (the steady-state gameplay path), this guard
//! performs two volatile loads and jumps straight to the original `0x122190`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const CALL_SITE_RVA: usize = 0x04FD_1C39;
const CALL_SITE_BYTES: [u8; 5] = [0xE8, 0x52, 0x05, 0x15, 0xFB];
const ORIGINAL_TARGET_RVA: usize = 0x0012_2190;
const APPLY_MARKED_RVA: usize = 0x04E3_0830;

const FRAME_HEAP1_BASE_RVA: usize = 0x077A_E318;
const FRAME_HEAP1_STATE_RVA: usize = 0x077A_E348;
/// `lea r8, [rip + disp32]` inside `0x4E30830` loading dirty-word table row 0.
const DIRTY_TABLE_LEA_RVA: usize = 0x04E3_0876;
const LEA_R8_RIP_OPCODE: [u8; 3] = [0x4C, 0x8D, 0x05];

const TLS_INIT_FLAG_OFF: usize = 0x08;
const TLS_SLOT_SUB_OFF: usize = 0x1110;
const TLS_SLOT_BASE_OFF: usize = 0x1294;
const TLS_GCTX_OFF: usize = 0x12A8;

const DIRTY_BIT_MASK: u32 = 0x0800;

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static DIRTY_TABLE_ROW0: AtomicUsize = AtomicUsize::new(0);
static LOGGED_ONCE: AtomicBool = AtomicBool::new(false);

/// Returns `true` when `flush` was called because frame heap 1 is empty,
/// `gctx` is non-null, and the thread dirty word has bit `0x0800` set.
#[inline]
fn maybe_flush_with(
    heap1_base: u64,
    heap1_state: u64,
    gctx: usize,
    dirty_word: u32,
    flush: impl FnOnce(usize),
) -> bool {
    if heap1_base != 0 && heap1_state != 0 {
        return false;
    }
    if gctx != 0 && (dirty_word & DIRTY_BIT_MASK) != 0 {
        flush(gctx);
        return true;
    }
    false
}

/// Decodes a 7-byte `lea r8, [rip + disp32]` (`4C 8D 05 <disp32>`) at `insn_addr`.
#[inline]
fn decode_lea_r8_rip(insn_addr: usize, bytes: [u8; 7]) -> Option<usize> {
    if bytes[..3] != LEA_R8_RIP_OPCODE {
        return None;
    }
    let disp = i32::from_le_bytes([bytes[3], bytes[4], bytes[5], bytes[6]]);
    insn_addr.checked_add(bytes.len())?.checked_add_signed(disp as isize)
}

#[inline]
fn dirty_table_row0() -> usize {
    DIRTY_TABLE_ROW0.load(Ordering::Relaxed)
}

extern "system" fn guarded_122190(rcx: usize, dl: u8) {
    let base = TITLE_BASE.load(Ordering::Relaxed);
    // SAFETY: `base` is the mapped title image installed before title code runs.
    unsafe {
        let heap1_base = ((base + FRAME_HEAP1_BASE_RVA) as *const u64).read_volatile();
        let heap1_state = ((base + FRAME_HEAP1_STATE_RVA) as *const u64).read_volatile();
        if heap1_base == 0 || heap1_state == 0 {
            let tls = crate::subrender::read_tls_base();
            if tls != 0 && ((tls + TLS_INIT_FLAG_OFF) as *const u8).read() != 0 {
                let gctx = ((tls + TLS_GCTX_OFF) as *const usize).read();
                if gctx != 0 {
                    let slot = usize::from(((tls + TLS_SLOT_BASE_OFF) as *const u8).read())
                        + usize::from(((tls + TLS_SLOT_SUB_OFF) as *const u8).read());
                    let row0 = dirty_table_row0();
                    if row0 != 0 {
                        let dirty_word = ((row0 + slot * 4) as *const u32).read_volatile();
                        maybe_flush_with(heap1_base, heap1_state, gctx, dirty_word, |ctx| {
                            if !LOGGED_ONCE.swap(true, Ordering::Relaxed) {
                                tracing::info!(
                                    gctx = format_args!("{ctx:#x}"),
                                    slot,
                                    dirty_word = format_args!("{dirty_word:#x}"),
                                    heap1_base = format_args!("{heap1_base:#x}"),
                                    heap1_state = format_args!("{heap1_state:#x}"),
                                    "loading guard: flushed marked constants before 0x122190 with empty frame heap 1"
                                );
                            }
                            let apply_marked: extern "system" fn(usize) =
                                std::mem::transmute(base + APPLY_MARKED_RVA);
                            apply_marked(ctx);
                        });
                    }
                }
            }
        }
        let original: extern "system" fn(usize, u8) =
            std::mem::transmute(base + ORIGINAL_TARGET_RVA);
        original(rcx, dl);
    }
}

/// Installs the call-site guard at `0x4FD1C39` if its exact expected bytes and
/// the dirty-word table `lea r8, [rip + disp32]` at `0x4E30876` are present.
pub(crate) fn install(base: usize) {
    let insn_addr = base + DIRTY_TABLE_LEA_RVA;
    // SAFETY: runs once after `v2.initialize` and before title code starts.
    let insn = unsafe { (insn_addr as *const [u8; 7]).read() };
    let Some(row0) = decode_lea_r8_rip(insn_addr, insn) else {
        DIRTY_TABLE_ROW0.store(0, Ordering::Release);
        tracing::warn!(
            "loading guard: unexpected instruction at {DIRTY_TABLE_LEA_RVA:#x} ({insn:02x?}), skipped"
        );
        return;
    };
    TITLE_BASE.store(base, Ordering::Release);
    DIRTY_TABLE_ROW0.store(row0, Ordering::Release);
    // SAFETY: runs once after `v2.initialize` and before title code starts.
    match unsafe {
        larp_loader::call_site(
            base + CALL_SITE_RVA,
            &CALL_SITE_BYTES,
            guarded_122190 as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!(
                dirty_table_row0 = format_args!("{row0:#x}"),
                "loading guard: installed at {CALL_SITE_RVA:#x} -> {ORIGINAL_TARGET_RVA:#x}"
            );
        }
        Err(err) => {
            tracing::warn!(
                "loading guard: call site {CALL_SITE_RVA:#x} skipped: {err}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marked_and_empty_heap_calls_flush() {
        let mut flushed = Vec::new();
        assert!(maybe_flush_with(0, 0, 0x1234, DIRTY_BIT_MASK, |c| flushed.push(c)));
        assert_eq!(flushed, vec![0x1234]);

        flushed.clear();
        assert!(maybe_flush_with(0x5000, 0, 0x1234, DIRTY_BIT_MASK | 0x0001, |c| flushed.push(c)));
        assert_eq!(flushed, vec![0x1234]);

        flushed.clear();
        assert!(maybe_flush_with(0, 0x100, 0x1234, DIRTY_BIT_MASK, |c| flushed.push(c)));
        assert_eq!(flushed, vec![0x1234]);
    }

    #[test]
    fn unmarked_skips_flush() {
        let mut called = false;
        assert!(!maybe_flush_with(0, 0, 0x1234, 0, |_| called = true));
        assert!(!called);
    }

    #[test]
    fn other_dirty_bits_only_skips_flush() {
        let mut called = false;
        assert!(!maybe_flush_with(0, 0, 0x1234, !DIRTY_BIT_MASK, |_| called = true));
        assert!(!called);
    }

    #[test]
    fn null_graphics_context_skips_flush() {
        let mut called = false;
        assert!(!maybe_flush_with(0, 0, 0, DIRTY_BIT_MASK, |_| called = true));
        assert!(!called);
    }

    #[test]
    fn ready_heap_skips_flush() {
        let mut called = false;
        assert!(!maybe_flush_with(0x1000, 0x2000, 0x1234, DIRTY_BIT_MASK, |_| called = true));
        assert!(!called);
    }

    #[test]
    fn decodes_lea_r8_rip_positive_negative_and_rejects_invalid() {
        let base: usize = 0x1_0000_0000;
        let insn_addr = base + DIRTY_TABLE_LEA_RVA;
        // Exact retail bytes at 0x4E30876 -> 0x8FCF880 (positive disp32).
        let pos = [0x4C, 0x8D, 0x05, 0x03, 0xF0, 0x19, 0x04];
        assert_eq!(decode_lea_r8_rip(insn_addr, pos), Some(base + 0x08FC_F880));

        // Negative disp32.
        let d = (-0x1234_i32).to_le_bytes();
        let neg = [0x4C, 0x8D, 0x05, d[0], d[1], d[2], d[3]];
        assert_eq!(decode_lea_r8_rip(insn_addr, neg), Some(insn_addr + 7 - 0x1234));

        // Invalid opcode prefix rejected.
        let bad_rex = [0x48, 0x8D, 0x05, 0x03, 0xF0, 0x19, 0x04];
        let bad_op = [0x4C, 0x8B, 0x05, 0x03, 0xF0, 0x19, 0x04];
        let bad_modrm = [0x4C, 0x8D, 0x0D, 0x03, 0xF0, 0x19, 0x04];
        assert_eq!(decode_lea_r8_rip(insn_addr, bad_rex), None);
        assert_eq!(decode_lea_r8_rip(insn_addr, bad_op), None);
        assert_eq!(decode_lea_r8_rip(insn_addr, bad_modrm), None);
    }
}
