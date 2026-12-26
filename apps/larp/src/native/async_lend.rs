//! Producer-only async compute context lending across the verified 7-kind
//! envelope (`0x5C47` = `0x5C43 | 0x4`), paired with the native 256-slot order ring.
//!
//! Architecture:
//! - Boot-only, supporting incremental masks
//!   (`0x40`, `0x44`, `0x1840`, `0x1842`, `0x1843`, `0x1C43`, `0x5C43`, `0x5C47`).
//! - Selective common predicate replacement at `0x522DDA0` returns `true` ONLY
//!   for armed bits in `ENABLED_MASK` (automatically preserving companion `0x800`
//!   with `0x1800`) and falls through to retail (`0x76B8FE4`/`0x76B8FE0`/`0xA943959`)
//!   for all other bits — keeping `0x200` strictly OFF and rejecting `0x4` without `0x40`.
//! - Span-scoped loans replace whole-task loans for `P0B`, `P24`, `P0E`, `P4E`, and `P25`
//!   at their verified inner `.text` call sites and end before graphics finalization.
//! - Kind `0x2` preserves `[0x77D8D10 + [0xA210D14]] == 1` and unmodified marker
//!   decisions (`0x47DFEF`, `0x47E05F`, `0x527C0F`, `0x25D852F`), while guarding
//!   all 14 local `TLS+0x1108` readers with call-site-local graphics fallback.
//! - Kind `0x400` admits `P0B` (`0x1258AD0`) alongside `P0E` (`0x1304DD0`) because
//!   `P0B` has transitive `TLS+0x1108` reads through `0x2622EB0` whenever `0x400` is ON.
//! - Kind `0x4000` refuses activation when `LARP_P11_SPLIT=1` so RR sky stays ordered.
//! - Keeps baked cell 19 disabled (`0xA943959 == 0`) so the stock 17-context
//!   constructor never runs. Allocates a fixed 3-context async pool once per
//!   renderer generation after the relocated 8 graphics contexts exist:
//!   - 2 interchangeable loans for eligible producers (`0x93CD10`, phases `0x4E`/`0x25`)
//!   - 1 loan strictly reserved for the oldest unlanded eligible producer in
//!     original `order_word` order, requiring `order.wrapping_sub(oldest_unretired) < 256`.
//! - Surgical `0x3375E31` consumer guard replaces `0x6B6D90` at that single call site
//!   only (NOT globally). Returns `true` ONLY when `KIND_40` is enabled AND `KIND_04`
//!   (async rays, `0x6B6DA0`) is enabled AND the current thread holds a live loan
//!   (`TLS+0x1108 != 0`). With `KIND_04` OFF, consumer phases `P01`, `P52`, `P1B`,
//!   and `P1C` remain on the graphics callback arm (`flag=0`, `D938` wait intact)
//!   with zero consumer loans.
//! - Inline `0x43C3F6E` inspects `phase+0x08` / `+0x1C`: consumers run directly on
//!   graphics; producers refuse unsafe `begin(actx, 0)` (which aliases `order_word 0`
//!   via `0x75A4828`) and fail closed if `TLS+0x1108` is null.
//! - All patches (including the 3 native order-ring entry points) install as ONE
//!   validated transaction with full byte-restore rollback on any mismatch or error.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};

use crate::async_order_ring::{self, SavedPatch};

const RETAIL_RVA_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

// Phase kind mask constants (7-kind envelope `0x5C47`; `KIND_04` requires `KIND_40`; `KIND_200` stays OFF).
pub(crate) const KIND_01: u32 = 0x0001; // P52
pub(crate) const KIND_02: u32 = 0x0002; // P53..P59
pub(crate) const KIND_04: u32 = 0x0004; // P52 chained AS consumer (requires KIND_40)
pub(crate) const KIND_40: u32 = 0x0040; // P4E / P25 RTAS async build
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const KIND_200: u32 = 0x0200; // P52 sub-path — strictly OFF
pub(crate) const KIND_400: u32 = 0x0400; // P0E (+ transitive P0B via 0x2622EB0)
pub(crate) const KIND_800: u32 = 0x0800; // companion to 0x1800 (never split)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const KIND_1000: u32 = 0x1000; // upper half of 0x1800 (never split)
pub(crate) const KIND_1800: u32 = 0x1800; // P3A only (requires both 0x800 and 0x1000; no-op P42 dropped)
pub(crate) const KIND_4000: u32 = 0x4000; // P0B / P24 wind (requires LARP_P11_SPLIT=0)
pub(crate) const ALLOWED_MASK: u32 =
    KIND_01 | KIND_02 | KIND_04 | KIND_40 | KIND_400 | KIND_1800 | KIND_4000; // 0x5C47
pub(crate) const DEFAULT_MASK: u32 = KIND_04 | KIND_40 | KIND_1800;

// Verified retail common predicate boundary (`0x522DDA0`) and retail mask globals.
const ASYNC_PRED_RVA: u32 = 0x522_DDA0;
const ASYNC_PRED_OLD: [u8; 5] = [0x56, 0x48, 0x83, 0xEC, 0x20]; // push rsi; sub rsp, 0x20
const TLS_RECORD_FLAGS_OFF: usize = 0x12D8;
const RETAIL_RAW_MASK_RVA: usize = 0x76B_8FE0;
const RETAIL_LATCHED_MASK_RVA: usize = 0x76B_8FE4;
const RETAIL_STOCK_ENABLE_RVA: usize = 0xA94_3959;

// Verified direct tail-jump xrefs into `0x522DDA0` across all 7 kinds + companion `0x800`.
const PRED_GETTER_XREFS: [(&str, u32, [u8; 5]); 8] = [
    ("k1_jmp", 0x007B_5745, [0xE9, 0x56, 0x86, 0xA7, 0x04]),
    ("k2_jmp", 0x0522_DD95, [0xE9, 0x06, 0x00, 0x00, 0x00]),
    ("k4_jmp", 0x006B_6DA5, [0xE9, 0xF6, 0x6F, 0xB7, 0x04]),
    ("k40_jmp", 0x01F9_1A05, [0xE9, 0x96, 0xC3, 0x29, 0x03]),
    ("k800_jmp", 0x01F9_1A35, [0xE9, 0x66, 0xC3, 0x29, 0x03]),
    ("k1800_jmp", 0x01F9_1A45, [0xE9, 0x56, 0xC3, 0x29, 0x03]),
    ("k400_jmp", 0x00E5_EBE5, [0xE9, 0xB6, 0xF1, 0x3C, 0x04]),
    ("k4000_jmp", 0x00B0_C085, [0xE9, 0x16, 0x1D, 0x72, 0x04]),
];

// Verified retail RVAs and exact instruction bytes for latches/capability bytes.
const KIND40_CALL_RVA: u32 = 0x325_EDD8;
const KIND40_CALL_OLD: [u8; 5] = [0xE8, 0x23, 0x2C, 0xD3, 0xFE]; // call 0x1F91A00
const KIND40_MODE_BYTE_RVA: usize = 0x840_D8B2;
const KIND01_CAP_BYTE_RVA: usize = 0x6B4_D750; // written by 0x56FEEEA -> 0x56FEEEF
const KIND04_MODE_BYTE_RVA: usize = 0x9DD_8F30; // written by 0x5779E44 -> 0x5779E49
const KIND04_LATCH_CALL_RVA: u32 = 0x577_9E44;
const KIND04_LATCH_CALL_OLD: [u8; 5] = [0xE8, 0x57, 0xCF, 0xF3, 0xFA]; // call 0x6B6DA0
const KIND04_LATCH_MOV_RVA: u32 = 0x577_9E49;
const KIND04_LATCH_MOV_OLD: [u8; 6] = [0x88, 0x05, 0xE1, 0xF0, 0x65, 0x04]; // mov [0x9DD8F30], al
const X_READY_FN_RVA: usize = 0x4FD_8550;
// 4 kind-4-only call sites to `0x4FD8550(0)` (the other 42 callers stay untouched).
const K4_X_READY_SITES: [(&str, u32, [u8; 5]); 4] = [
    ("k4_x_6b6cf8", 0x006B_6CF8, [0xE8, 0x53, 0x18, 0x92, 0x04]),
    ("k4_x_6b6d56", 0x006B_6D56, [0xE8, 0xF5, 0x17, 0x92, 0x04]),
    ("k4_x_c4cf8b", 0x00C4_CF8B, [0xE8, 0xC0, 0xB5, 0x38, 0x04]),
    ("k4_x_15b4e0f", 0x015B_4E0F, [0xE8, 0x3C, 0x37, 0xA2, 0x03]),
];
// Loan-aware backstop at `0x3375DB3 -> call 0x6B6DA0` inside producer `0x3375C50`.
const K4_LOCAL_FB_CALL_RVA: u32 = 0x337_5DB3;
const K4_LOCAL_FB_CALL_OLD: [u8; 5] = [0xE8, 0xE8, 0x0F, 0x34, 0xFD]; // call 0x6B6DA0
const K4_RAY_INPUTS_ALREADY_RELEASED_CALL_RVA: u32 = 0x00C4_CFBA;
const K4_RAY_INPUTS_ALREADY_RELEASED_CALL_OLD: [u8; 5] = [0xE8, 0xD1, 0x9D, 0xA6, 0xFF];
const K4_RAY_INPUTS_ALREADY_RELEASED_FALSE: [u8; 5] = [0x31, 0xC0, 0x0F, 0x1F, 0x00];
const K4_RAY_RETURN_WAIT_CALL_RVA: u32 = 0x0337_6049;
const K4_RAY_RETURN_WAIT_CALL_OLD: [u8; 5] = [0xE8, 0x12, 0x3D, 0xAC, 0x01];
const LIST_WAIT_FN_RVA: usize = 0x04E3_9D60;
const LIST_TRANSITION_FN_RVA: usize = 0x008C_F630;
const RAY_INPUT_LIST_FN_RVA: usize = 0x004E_69F0;

// Verified span-scoped seam call sites (`P0B`, `P24`, `P0E`, `P4E`/`P25`).
const P0B_BEGIN_CALL_RVA: u32 = 0x125_8B6C;
const P0B_BEGIN_CALL_OLD: [u8; 5] = [0xE8, 0xEF, 0x0B, 0x17, 0xFF]; // call 0x3C9760
const P0B_BEGIN_FN_RVA: usize = 0x03C_9760;

const P24_BEGIN_CALL_RVA: u32 = 0x0D3_ADA7;
const P24_BEGIN_CALL_OLD: [u8; 5] = [0xE8, 0xF4, 0x77, 0x3C, 0xFF]; // call 0x1025A0
const P24_BEGIN_FN_RVA: usize = 0x010_25A0;

const P0E_WRAP_CALL_RVA: u32 = 0x130_5214;
const P0E_WRAP_CALL_OLD: [u8; 5] = [0xE8, 0x27, 0xE3, 0x31, 0x01]; // call 0x2623540
const P0E_WRAP_FN_RVA: usize = 0x262_3540;

// Shared by both P4E (cl=1) and P25 (cl=0 -> 0x16F1BD4 -> 0x16F1D16 -> 0x16F1F86).
const P4E_CMP_RVA: u32 = 0x16F_1F86;
const P4E_CMP_OLD: [u8; 7] = [0x80, 0x3D, 0x25, 0xB9, 0xD1, 0x06, 0x01]; // cmp byte [0x840D8B2], 1

// The original graphics close follows phase return and precedes dependency release.
const GFX_END_CALL_RVA: u32 = 0x43C_4601;
const GFX_END_CALL_OLD: [u8; 5] = [0xE8, 0x6A, 0x58, 0x9E, 0x00]; // call 0x4DA9E70
const GFX_END_FN_RVA: usize = 0x4DA_9E70;
const SCOPED_KINDS: u32 = KIND_40 | KIND_400 | KIND_4000;

// Retail `0x43C4370` async-context begin/end helpers for span-scoped loans.
const RETAIL_SCOPED_ENTER_A_RVA: usize = 0x4FA_9340;
const RETAIL_SCOPED_ENTER_B_RVA: usize = 0x4FA_8650;
const RETAIL_SCOPED_HOOK_BEGIN_FLAG_RVA: usize = 0x9C3_B790;
const RETAIL_SCOPED_HOOK_BEGIN_FN_RVA: usize = 0x55C_11F0;
const RETAIL_SCOPED_BEGIN_RVA: usize = 0x4E8_9C50;
const RETAIL_SCOPED_END_RVA: usize = 0x4FB_3AB0;
const RETAIL_SCOPED_HOOK_END_FLAG_RVA: usize = 0x9C3_B7A0;
const RETAIL_SCOPED_HOOK_END_FN_RVA: usize = 0x4E3_7260;
const TASK_ORDER_DESC_OFF: usize = 0x28;
const KIND4000_MODE_BYTE_RVA: usize = 0x9FF_00EA; // init 3 @ 0x5C1749C; reset 0 @ 0xB0C053
const KIND1800_PREREQ_BYTE_RVA: usize = 0x856_4306; // 0xCD84C6: 0x8dfe90() & 0x8dfe60()
const KIND1800_MODE_BYTE_RVA: usize = 0x856_42F0; // 0xCD84DC: pred(0x800) & [0x8564306]
const KIND1800_COMPANION_BYTE_RVA: usize = 0x856_42F1; // 0xCD84F7: sil==1 && [0x85642F0]==1 ? pred(0x1800) : 0
const KIND1800_MIRROR_BYTE_RVA: usize = 0x855_F599; // 0xCD8508: mirrors 0x85642F0

// Kind `0x2` getter (`0x522DD70`) prerequisite check: `[0x77D8D10 + [0xA210D14]] == 1`.
const K2_GETTER_RVA: u32 = 0x0522_DD70;
const K2_PREREQ_OLD: [u8; 18] = [
    0x48, 0x63, 0x05, 0x9D, 0x2F, 0xFE, 0x04, // movsxd rax, [0xA210D14]
    0x48, 0x8D, 0x0D, 0x92, 0xAF, 0x5A, 0x02, // lea rcx, [0x77D8D10]
    0x80, 0x3C, 0x08, 0x01,                   // cmp byte [rax+rcx], 1
];
const K2_PREREQ_IDX_RVA: usize = 0xA21_0D14;
const K2_PREREQ_ARR_RVA: usize = 0x77D_8D10;

// 4 unmodified marker decision call sites to `0x522DD70` (verified read-only, never patched).
const K2_MARKER_SITES: [(&str, u32, [u8; 5]); 4] = [
    ("k2_mark_47dfef", 0x0047_DFEF, [0xE8, 0x7C, 0xFD, 0xDA, 0x04]),
    ("k2_mark_47e05f", 0x0047_E05F, [0xE8, 0x0C, 0xFD, 0xDA, 0x04]),
    ("k2_mark_527c0f", 0x0052_7C0F, [0xE8, 0x5C, 0x61, 0xD0, 0x04]),
    ("k2_mark_25d852f", 0x025D_852F, [0xE8, 0x3C, 0x58, 0xC5, 0x02]),
];

// 14 call-site-local graphics fallback guards for kind `0x2` `TLS+0x1108` readers.
const K2_LOCAL_FALLBACK_SITES: [(&str, u32, [u8; 5]); 14] = [
    ("k2_fb_38fcb8", 0x0038_FCB8, [0xE8, 0xB3, 0xE0, 0xE9, 0x04]),
    ("k2_fb_3de981", 0x003D_E981, [0xE8, 0xEA, 0xF3, 0xE4, 0x04]),
    ("k2_fb_47e0a4", 0x0047_E0A4, [0xE8, 0xC7, 0xFC, 0xDA, 0x04]),
    ("k2_fb_47e124", 0x0047_E124, [0xE8, 0x47, 0xFC, 0xDA, 0x04]),
    ("k2_fb_47e208", 0x0047_E208, [0xE8, 0x63, 0xFB, 0xDA, 0x04]),
    ("k2_fb_47e339", 0x0047_E339, [0xE8, 0x32, 0xFA, 0xDA, 0x04]),
    ("k2_fb_200f704", 0x0200_F704, [0xE8, 0x67, 0xE6, 0x21, 0x03]),
    ("k2_fb_25d85c9", 0x025D_85C9, [0xE8, 0xA2, 0x57, 0xC5, 0x02]),
    ("k2_fb_25d8632", 0x025D_8632, [0xE8, 0x39, 0x57, 0xC5, 0x02]),
    ("k2_fb_25d87c1", 0x025D_87C1, [0xE8, 0xAA, 0x55, 0xC5, 0x02]),
    ("k2_fb_3299e34", 0x0329_9E34, [0xE8, 0x37, 0x3F, 0xF9, 0x01]),
    ("k2_fb_3299eb4", 0x0329_9EB4, [0xE8, 0xB7, 0x3E, 0xF9, 0x01]),
    ("k2_fb_5d445c4", 0x05D4_45C4, [0xE8, 0xA7, 0x97, 0x4E, 0xFF]),
    ("k2_fb_5d44644", 0x05D4_4644, [0xE8, 0x27, 0x97, 0x4E, 0xFF]),
];

// Inline-only render-thread phase call site (`0x43C3F6E -> 0x43C3890`).
const INLINE_PHASE_CALL_RVA: u32 = 0x43C_3F6E;
const INLINE_PHASE_CALL_OLD: [u8; 5] = [0xE8, 0x1D, 0xF9, 0xFF, 0xFF]; // call 0x43C3890
const PHASE_INVOKE_RVA: usize = 0x43C_3890;

// Surgical consumer guard call site ONLY (`0x3375E31 -> 0x6B6D90`).
// Does NOT globally replace `0x6B6D90`.
const CONSUMER_D940_CALL_RVA: u32 = 0x337_5E31;
const CONSUMER_D940_CALL_OLD: [u8; 5] = [0xE8, 0x5A, 0x0F, 0x34, 0xFD]; // call 0x6B6D90
const KIND4_GETTER_RVA: usize = 0x06B_6DA0; // async rays predicate -> 0x522DDA0(4)

// Fence-poll (`0x4DAD000`) and fence-wait (`0x4FB0A50`) routers: narrow async range
// from tags 5..=10 (`0xF9`) to 8..=10 (`0xFC`) so graphics tags 5..=7 stay on graphics.
const ROUTER_POLL_CHECK_RVA: u32 = 0x4DA_D00A;
const ROUTER_POLL_OLD: [u8; 8] = [0x8D, 0x48, 0xF5, 0x83, 0xF9, 0xF9, 0x77, 0x15];
const ROUTER_POLL_NEW: [u8; 8] = [0x8D, 0x48, 0xF5, 0x83, 0xF9, 0xFC, 0x77, 0x15];

const ROUTER_WAIT_CHECK_RVA: u32 = 0x4FB_0A5D;
const ROUTER_WAIT_OLD: [u8; 8] = [0x8D, 0x48, 0xF5, 0x83, 0xF9, 0xF9, 0x77, 0x19];
const ROUTER_WAIT_NEW: [u8; 8] = [0x8D, 0x48, 0xF5, 0x83, 0xF9, 0xFC, 0x77, 0x19];

// Read-only verification: graphics D938 wait in Lighting Part A1 stays intact.
const LIGHT_P78_CONSUMER_RVA: u32 = 0x15B_4E46;
const LIGHT_P78_CONSUMER_OLD: [u8; 5] = [0xE8, 0xF5, 0x8C, 0xCB, 0x01]; // call 0x326DB40

// Renderer manager destruction hook (`0x248B602 -> call 0x248BE50`), before free at `0x248B60F`.
const MGR_DESTROY_CALL_RVA: u32 = 0x248_B602;
const MGR_DESTROY_CALL_OLD: [u8; 5] = [0xE8, 0x49, 0x08, 0x00, 0x00]; // call 0x248BE50
const MGR_DESTROY_FN_RVA: usize = 0x248_BE50;

// Scheduler worker table & masks.
const SCHED_INIT_DONE_RVA: usize = 0x9C3_D7D0;
const SCHED_WORKER_COUNT_RVA: usize = 0x9C3_D660;
const SCHED_WORKERS_RVA: usize = 0x9C3_D670;
const SCHED_WORKER_STRIDE: usize = 0x40;
const WORKER_GCTX_OFF: usize = 0x28;
const EXPECTED_WORKERS: u32 = 8;

const RESOURCE_SLOT_MASK_RVA: usize = 0x75E_7EB8;
const ASYNC_TAG_MASK_RVA: usize = 0x75E_7C15;
const ASYNC_TAGS_8_9_10_MASK: u8 = 0x38; // bits 3,4,5 -> 5+bit = 8,9,10

const ASYNC_CTX_CTOR_RVA: usize = 0x591_89E0; // tail-jumps to 0x1C2B790
const CTX_PARTNER_OFF: usize = 0x12188;
const CTX_SLOT_OFF: usize = 0x12190;
const CTX_QUEUE_KIND_OFF: usize = 0x12295;
const CTX_QUEUE_TAG_OFF: usize = 0x12300;
const MAX_RESOURCE_SLOTS: u32 = 12;

// Retail TLS offset for the active async context loan.
const TLS_ASYNC_LOAN_OFF: usize = 0x1108;

// Producer task identities: verified `(phase_id, callback)` pairs across all 6 kinds.
const PRODUCER_FN_RVA: usize = 0x0093_CD10; // P4E / P25 (`0x40`)
const PHASE_P4E: u32 = 0x4E;
const PHASE_P25: u32 = 0x25;

const P3A_FN_RVA: usize = 0x00C0_2530; // P3A (`0x1800`)
const PHASE_P3A: u32 = 0x3A;
#[cfg(test)]
const P42_FN_RVA: usize = 0x00CE_F7E0; // P42 excluded from `0x1800` (no-op tail calls)
#[cfg(test)]
const PHASE_P42: u32 = 0x42;

const P53_59_FN_RVA: usize = 0x0047_DF60; // P53..P59 (`0x2`)
const PHASE_P53: u32 = 0x53;
const PHASE_P59: u32 = 0x59;

const P52_FN_RVA: usize = 0x00C4_CE50; // P52 (`0x1` when enabled; consumer otherwise)
const PHASE_P52: u32 = 0x52;

const P0E_FN_RVA: usize = 0x0130_4DD0; // P0E (`0x400`)
const PHASE_P0E: u32 = 0x0E;
const P0B_FN_RVA: usize = 0x0125_8AD0; // P0B (`0x400 | 0x4000` — transitive `0x400` TLS+0x1108 reads!)
const PHASE_P0B: u32 = 0x0B;
const P24_FN_RVA: usize = 0x00D3_AC60; // P24 (`0x4000`)
const PHASE_P24: u32 = 0x24;

// Always-graphics consumer phase identities (NEVER loaned under any mask in `0x5C43`).
const LIGHT_A1_FN_RVA: usize = 0x015B_4AA0;
const PHASE_P01: u32 = 0x01;
const P1B_FN_RVA: usize = 0x006B_6700;
const PHASE_P1B: u32 = 0x1B;
const P1C_FN_RVA: usize = 0x00D2_99F0;
const PHASE_P1C: u32 = 0x1C;
const P0A_FN_RVA: usize = 0x032B_9E50;
const PHASE_P0A: u32 = 0x0A;
const P43_FN_RVA: usize = 0x007E_8BF0;
const PHASE_P43: u32 = 0x43;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProducerKind {
    K40,
    K1800,
    K2,
    K1,
    K4,
    K1AndK4,
    K400,
    K4000,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoanMode {
    /// Held from pop/exec until task return (`P52`, `P53..P59`, `P3A`).
    WholeTask,
    /// Acquired at the inner begin seam and held through phase return.
    Scoped,
}

#[inline]
pub(crate) fn loan_mode_for_phase(pid: u32) -> LoanMode {
    match pid {
        PHASE_P0B | PHASE_P24 | PHASE_P0E | PHASE_P4E | PHASE_P25 => LoanMode::Scoped,
        _ => LoanMode::WholeTask,
    }
}

// Task & scheduler ring offsets.
const TASK_ORDER_WORD_OFF: usize = 0x2C;
const RING_BASE_RVA: usize = 0x9C3_BA30;
const RING_READ_RVA: usize = 0x9C3_BE4C;
const RING_COUNT_RVA: usize = 0x9C3_BE50;
const QUEUE_LOCK_RVA: usize = 0x4E9_B640;
const QUEUE_UNLOCK_RVA: usize = 0x4E9_B630;

const POOL_SIZE: usize = 3;
const LOAN_WAIT_MS: u32 = 50;

#[repr(C)]
struct AsyncCtxDesc {
    flag: u8,
    _pad: [u8; 3],
    size: u32,
    gctx: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PoolState {
    Off = 0,
    WaitingForWorkers = 1,
    /// No contexts owned, admission closed (install/arm failure or post-teardown failure).
    FailedClosed = 2,
    /// Contexts owned, admission closed (mid-wave rejection or teardown drain).
    /// Empty completions keep pumping and teardown still destroys all 3 contexts.
    Draining = 3,
    /// Contexts owned, admission open.
    Armed = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingEntry {
    task: usize,
    order_word: u32,
}

/// Pure 3-context loan pool policy ordered by original `order_word`:
/// - 2 interchangeable slots for any eligible producer
/// - 1 slot strictly reserved for the oldest unlanded eligible producer in `order_word` order
/// - Enforces `order_word.wrapping_sub(oldest_unretired) < 256` against the native order ring
/// - Supports exact rollback on dependency requeue
#[derive(Clone, Debug)]
struct LoanPool {
    contexts: [usize; POOL_SIZE],
    holders: [Option<usize>; POOL_SIZE],
    pending: Vec<PendingEntry>,
    active_scoped_waiters: Vec<PendingEntry>,
    admission_open: bool,
    pool_owned: bool,
    pending_reservations: usize,
    peak_in_use: usize,
    loan_acquire: u64,
    loan_return: u64,
    loan_exhausted: u64,
    reserve_uses: u64,
    requeue_rollbacks: u64,
    window_deferrals: u64,
}

impl LoanPool {
    const fn new() -> Self {
        Self {
            contexts: [0; POOL_SIZE],
            holders: [None; POOL_SIZE],
            pending: Vec::new(),
            active_scoped_waiters: Vec::new(),
            admission_open: false,
            pool_owned: false,
            pending_reservations: 0,
            peak_in_use: 0,
            loan_acquire: 0,
            loan_return: 0,
            loan_exhausted: 0,
            reserve_uses: 0,
            requeue_rollbacks: 0,
            window_deferrals: 0,
        }
    }

    fn arm(&mut self, contexts: [usize; POOL_SIZE]) {
        self.contexts = contexts;
        self.holders = [None; POOL_SIZE];
        self.pending.clear();
        self.pending.reserve(128);
        self.active_scoped_waiters.clear();
        self.active_scoped_waiters.reserve(16);
        self.admission_open = true;
        self.pool_owned = true;
        self.pending_reservations = 0;
    }

    #[inline]
    fn close_and_detach_idle(&mut self, out: &mut [usize; POOL_SIZE]) {
        self.admission_open = false;
        for i in 0..POOL_SIZE {
            if self.holders[i].is_none() && self.contexts[i] != 0 {
                out[i] = self.contexts[i];
                self.contexts[i] = 0;
            }
        }
    }

    #[inline]
    fn take_all_and_clear(&mut self, out: &mut [usize; POOL_SIZE]) {
        for i in 0..POOL_SIZE {
            if self.contexts[i] != 0 {
                out[i] = self.contexts[i];
                self.contexts[i] = 0;
            }
        }
        self.holders = [None; POOL_SIZE];
        self.pending.clear();
        self.active_scoped_waiters.clear();
        self.admission_open = false;
        self.pool_owned = false;
        self.pending_reservations = 0;
    }

    #[inline]
    fn in_use_count(&self) -> usize {
        self.holders.iter().filter(|h| h.is_some()).count()
    }

    #[inline]
    fn free_count(&self) -> usize {
        POOL_SIZE - self.in_use_count()
    }

    /// Merges eligible producer entries from the current wave without dropping
    /// already-tracked unlanded entries from overlapping segments.
    fn merge_wave_order(&mut self, entries: &[PendingEntry], oldest_unretired: u32) {
        for &entry in entries {
            if self.pending.iter().any(|e| e.task == entry.task) {
                continue;
            }
            let key = entry.order_word.wrapping_sub(oldest_unretired);
            let pos = self
                .pending
                .iter()
                .position(|e| e.order_word.wrapping_sub(oldest_unretired) > key)
                .unwrap_or(self.pending.len());
            self.pending.insert(pos, entry);
        }
    }

    #[cfg(test)]
    fn set_wave_order(&mut self, entries: &[PendingEntry], oldest_unretired: u32) {
        self.pending.clear();
        self.merge_wave_order(entries, oldest_unretired);
    }

    fn oldest_unlanded(&self) -> Option<PendingEntry> {
        self.pending.first().copied()
    }

    fn is_oldest(&self, task: usize) -> bool {
        self.pending.first().is_some_and(|e| e.task == task)
    }

    fn mark_landed(&mut self, task: usize) {
        if let Some(pos) = self.pending.iter().position(|e| e.task == task) {
            self.pending.remove(pos);
        }
    }

    /// Re-inserts a requeued task back into `pending` in original `order_word` order
    /// so the reserve invariant remains intact across dependency requeues.
    fn rollback_requeued(&mut self, task: usize, order_word: u32, oldest_unretired: u32) {
        if self.pending.iter().any(|e| e.task == task) {
            return;
        }
        let key = order_word.wrapping_sub(oldest_unretired);
        let pos = self
            .pending
            .iter()
            .position(|e| e.order_word.wrapping_sub(oldest_unretired) > key)
            .unwrap_or(self.pending.len());
        self.pending.insert(pos, PendingEntry { task, order_word });
        self.requeue_rollbacks += 1;
    }

    fn register_scoped_waiter(&mut self, task: usize, order_word: u32) {
        if !self.active_scoped_waiters.iter().any(|e| e.task == task) {
            self.active_scoped_waiters.push(PendingEntry { task, order_word });
        }
    }

    fn remove_scoped_waiter(&mut self, task: usize) {
        if let Some(pos) = self.active_scoped_waiters.iter().position(|e| e.task == task) {
            self.active_scoped_waiters.swap_remove(pos);
        }
    }

    fn oldest_runnable_scoped_waiter(&self, oldest_unretired: u32) -> Option<PendingEntry> {
        self.active_scoped_waiters
            .iter()
            .copied()
            .filter(|e| e.order_word.wrapping_sub(oldest_unretired) < (async_order_ring::RING_SLOTS as u32))
            .min_by_key(|e| e.order_word.wrapping_sub(oldest_unretired))
    }

    /// Acquires a context for an already-running scoped task.
    /// Serves active scoped waiters by `order_word` WITHOUT applying the
    /// "reserve last slot for oldest pending pop" rule so an unstarted pending
    /// entry can never deadlock a running scoped task.
    fn try_acquire_scoped(
        &mut self,
        task: usize,
        order_word: u32,
        oldest_unretired: u32,
        record_denial: bool,
    ) -> Option<(usize, usize)> {
        if !self.admission_open || !self.pool_owned {
            self.remove_scoped_waiter(task);
            return None;
        }
        if order_word.wrapping_sub(oldest_unretired) >= (async_order_ring::RING_SLOTS as u32) {
            self.register_scoped_waiter(task, order_word);
            self.window_deferrals += 1;
            return None;
        }
        let free = self.free_count();
        if free == 0 {
            self.register_scoped_waiter(task, order_word);
            if record_denial {
                self.loan_exhausted += 1;
            }
            return None;
        }
        if free == 1
            && let Some(oldest_sw) = self.oldest_runnable_scoped_waiter(oldest_unretired)
            && oldest_sw.task != task
            && oldest_sw.order_word.wrapping_sub(oldest_unretired)
                < order_word.wrapping_sub(oldest_unretired)
        {
            self.register_scoped_waiter(task, order_word);
            if record_denial {
                self.loan_exhausted += 1;
            }
            return None;
        }
        let slot = self
            .holders
            .iter()
            .enumerate()
            .position(|(i, h)| h.is_none() && self.contexts[i] != 0)?;
        self.holders[slot] = Some(task);
        self.remove_scoped_waiter(task);
        self.mark_landed(task);
        self.loan_acquire += 1;
        let in_use = self.in_use_count();
        if in_use > self.peak_in_use {
            self.peak_in_use = in_use;
        }
        Some((slot, self.contexts[slot]))
    }

    /// Attempts to acquire a loan for `(task, order_word)` under the 256-slot order ring bound.
    #[cfg(test)]
    fn try_acquire(
        &mut self,
        task: usize,
        order_word: u32,
        oldest_unretired: u32,
    ) -> Option<(usize, usize)> {
        self.try_acquire_with_origin(task, order_word, oldest_unretired, false, true)
    }

    fn try_acquire_counted(
        &mut self,
        task: usize,
        order_word: u32,
        oldest_unretired: u32,
        record_denial: bool,
    ) -> Option<(usize, usize)> {
        self.try_acquire_with_origin(task, order_word, oldest_unretired, false, record_denial)
    }

    #[cfg(test)]
    fn try_acquire_for_pop(
        &mut self,
        task: usize,
        order_word: u32,
        oldest_unretired: u32,
    ) -> Option<(usize, usize)> {
        self.try_acquire_for_pop_counted(task, order_word, oldest_unretired, true)
    }

    /// Attempts to reserve a loan from the pop path (`pending_reservations` tracked until return).
    fn try_acquire_for_pop_counted(
        &mut self,
        task: usize,
        order_word: u32,
        oldest_unretired: u32,
        record_denial: bool,
    ) -> Option<(usize, usize)> {
        self.try_acquire_with_origin(task, order_word, oldest_unretired, true, record_denial)
    }

    fn try_acquire_with_origin(
        &mut self,
        task: usize,
        order_word: u32,
        oldest_unretired: u32,
        from_pop: bool,
        record_denial: bool,
    ) -> Option<(usize, usize)> {
        if !self.admission_open || !self.pool_owned {
            return None;
        }
        if order_word.wrapping_sub(oldest_unretired) >= (async_order_ring::RING_SLOTS as u32) {
            self.window_deferrals += 1;
            return None;
        }
        let free = self.free_count();
        if free == 0 {
            if record_denial {
                self.loan_exhausted += 1;
            }
            return None;
        }
        let is_oldest = self.is_oldest(task);
        if free == 1 {
            let scoped_waiting = self.oldest_runnable_scoped_waiter(oldest_unretired).is_some();
            if scoped_waiting || !is_oldest {
                if record_denial {
                    self.loan_exhausted += 1;
                }
                return None;
            }
        }
        let slot = self
            .holders
            .iter()
            .enumerate()
            .position(|(i, h)| h.is_none() && self.contexts[i] != 0)?;
        self.holders[slot] = Some(task);
        if from_pop {
            self.pending_reservations += 1;
        }
        self.loan_acquire += 1;
        let in_use = self.in_use_count();
        if in_use > self.peak_in_use {
            self.peak_in_use = in_use;
        }
        if free == 1 {
            self.reserve_uses += 1;
        }
        self.mark_landed(task);
        Some((slot, self.contexts[slot]))
    }

    #[cfg(test)]
    fn release(&mut self, slot: usize, async_ctx: usize) -> bool {
        self.release_with_origin(slot, async_ctx, false)
    }

    fn release_with_origin(&mut self, slot: usize, async_ctx: usize, from_pop: bool) -> bool {
        if slot >= POOL_SIZE || self.contexts[slot] != async_ctx || self.holders[slot].is_none() {
            return false;
        }
        self.holders[slot] = None;
        if from_pop {
            self.pending_reservations = self.pending_reservations.saturating_sub(1);
        }
        self.loan_return += 1;
        true
    }
}

/// Computes the per-frame `KIND_04` latch sampled once per frame at `0x325EDD8`.
#[inline]
pub(crate) fn k4_frame_latch_value(
    mask: u32,
    armed: bool,
    kind40_on: bool,
    x_ready: bool,
) -> bool {
    (mask & KIND_04) != 0 && armed && kind40_on && x_ready
}

/// Pure predicate for the `0x3375DB3` loan-aware kind-`0x4` context-pick backstop.
/// Returns `(allow_async_ctx, count_local_fallback)`.
#[inline]
pub(crate) fn k4_local_fallback_decision(
    mask: u32,
    armed: bool,
    k4_frame_active: bool,
    has_owned_ctx: bool,
) -> (bool, bool) {
    if (mask & KIND_04) == 0 || !armed || !k4_frame_active {
        return (false, false);
    }
    if has_owned_ctx {
        (true, false)
    } else {
        (false, true)
    }
}

#[inline]
fn k4_graphics_ray_input_release_patch(mask: u32) -> Option<(u32, [u8; 5], [u8; 5])> {
    ((mask & KIND_04) != 0).then_some((
        K4_RAY_INPUTS_ALREADY_RELEASED_CALL_RVA,
        K4_RAY_INPUTS_ALREADY_RELEASED_CALL_OLD,
        K4_RAY_INPUTS_ALREADY_RELEASED_FALSE,
    ))
}

type StateEntryFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u16, u8);
type StateListFn = unsafe extern "system" fn(*const *mut c_void, *mut StateSink);

#[repr(C)]
struct StateSink {
    target: *mut c_void,
    entry: StateEntryFn,
}

unsafe extern "system" fn forward_borrowed_input(
    sink: *mut c_void,
    resource: *mut c_void,
    range: *const c_void,
    state: u16,
    borrowed: u8,
) {
    if borrowed & 1 != 0 {
        let sink = unsafe { &*sink.cast::<StateSink>() };
        unsafe { (sink.entry)(sink.target, resource, range, state, borrowed) };
    }
}

unsafe extern "system" fn transition_borrowed_ray_inputs(rays: *const *mut c_void, sink: *mut StateSink) {
    let ray_inputs: unsafe extern "system" fn(*mut c_void, *mut StateSink) =
        unsafe { std::mem::transmute(BASE.load(Acquire) + RAY_INPUT_LIST_FN_RVA) };
    let mut borrowed_only = StateSink { target: sink.cast(), entry: forward_borrowed_input };
    unsafe { ray_inputs(*rays, &mut borrowed_only) };
}

unsafe extern "system" fn hook_kind_4_ray_return(
    fence: *mut c_void,
    graphics: *mut c_void,
    rays: *const *mut c_void,
    returned: StateListFn,
) {
    let base = BASE.load(Acquire);
    let transition: unsafe extern "system" fn(*mut c_void, *const *mut c_void, StateListFn) =
        unsafe { std::mem::transmute(base + LIST_TRANSITION_FN_RVA) };
    let wait: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, StateListFn) =
        unsafe { std::mem::transmute(base + LIST_WAIT_FN_RVA) };
    unsafe {
        transition(graphics, rays, transition_borrowed_ray_inputs);
        wait(fence, graphics, rays, returned);
    }
    K4_RAY_RETURNS.fetch_add(1, Relaxed);
}

/// Pure predicate for the surgical `0x3375E31` consumer guard.
/// Returns `true` ONLY when `0x40` is enabled AND kind `0x4` (async rays, `0x6B6DA0`)
/// is enabled AND the calling thread holds a live async loan (`TLS+0x1108 != 0`).
#[inline]
pub(crate) fn consumer_d940_predicate(kind40_on: bool, kind4_on: bool, tls_async_ctx: usize) -> bool {
    kind40_on && kind4_on && tls_async_ctx != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FallbackPick {
    None,
    PromoteOldestProducer(usize),
    Graphics(usize),
}

/// Production sentinel-safe fallback picker used on loan denial:
/// 1. Stops immediately at the first NULL wave sentinel (`0`).
/// 2. Checks the oldest unlanded ready producer (`oldest_task`) before graphics fallback
///    when `can_promote_oldest` is true.
/// 3. Otherwise returns the first ready graphics-only (non-producer) task after index 0.
fn pick_fallback_in_segment<FIsProd, FIsReady>(
    entries: &[usize],
    oldest_task: Option<usize>,
    can_promote_oldest: bool,
    mut is_producer: FIsProd,
    mut is_ready: FIsReady,
) -> FallbackPick
where
    FIsProd: FnMut(usize) -> bool,
    FIsReady: FnMut(usize) -> bool,
{
    let mut first_gfx = None;
    for (j, &ptr) in entries.iter().enumerate() {
        if ptr == 0 {
            break;
        }
        if j == 0 {
            continue;
        }
        if can_promote_oldest && oldest_task == Some(ptr) && is_ready(ptr) {
            return FallbackPick::PromoteOldestProducer(j);
        }
        if first_gfx.is_none() && !is_producer(ptr) && is_ready(ptr) {
            first_gfx = Some(j);
        }
    }
    first_gfx.map_or(FallbackPick::None, FallbackPick::Graphics)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PopOutcome {
    /// Did not drop `queue_mutex` and did not replace `slot0`.
    KeptHead,
    /// Replaced `slot0` (promoted oldest ready producer or graphics fallback) without dropping `queue_mutex`.
    ReplacedHead,
    /// Dropped `queue_mutex` to wait, then reacquired with a non-null head.
    WaitedThenPicked,
    /// Queue became empty or head became a NULL sentinel while waiting.
    EmptyOrNull,
}

/// Validates 3 async contexts against 8 graphics contexts:
/// non-null, unique resource slots in `0..12` disjoint from graphics, unique tags in `8..=10`.
fn validate_pool_ids(gfx_slots: &[u32; 8], async_info: &[(usize, u32, u8); POOL_SIZE]) -> bool {
    let mut used_slots = 0u32;
    for &s in gfx_slots {
        if s >= MAX_RESOURCE_SLOTS || (used_slots & (1 << s)) != 0 {
            return false;
        }
        used_slots |= 1 << s;
    }
    let mut used_tags = 0u8;
    for &(ctx, slot, tag) in async_info {
        if ctx == 0 || slot >= MAX_RESOURCE_SLOTS || !(8..=10).contains(&tag) {
            return false;
        }
        if (used_slots & (1 << slot)) != 0 {
            return false;
        }
        let tbit = 1u8 << (tag - 8);
        if (used_tags & tbit) != 0 {
            return false;
        }
        used_slots |= 1 << slot;
        used_tags |= tbit;
    }
    true
}

/// Pure hex-mask parser for `LARP_ASYNC_LEND` restricted to `ALLOWED_MASK` (`0x5C47`).
/// Returns `(effective_mask, optional_warning)`.
/// - Rejects unknown bits (including `0x200`, `0x8`, `0x100`, `0x8000`) and fails closed to `0`.
/// - Rejects `0x4` unless `0x40` is also set (zero-window round-trip guard).
/// - Rejects split halves of `0x1800` (`0x800` or `0x1000` alone) and fails closed to `0`.
/// - Refuses `0x4000` cleanly when `LARP_P11_SPLIT=1` so RR sky stays ordered.
fn parse_mask(value: &str, p11_split_on: bool) -> (u32, Option<&'static str>) {
    let s = value.trim();
    if matches!(s.to_ascii_lowercase().as_str(), "" | "0" | "off" | "false" | "no") {
        return (0, None);
    }
    let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) else {
        return (0, Some("LARP_ASYNC_LEND must be a 0x-prefixed hex mask; failing closed OFF"));
    };
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return (0, Some("LARP_ASYNC_LEND contains invalid hex digits; failing closed OFF"));
    }
    let Ok(mut parsed) = u32::from_str_radix(hex, 16) else {
        return (0, Some("LARP_ASYNC_LEND overflowed u32; failing closed OFF"));
    };
    if parsed == 0 {
        return (0, None);
    }
    if (parsed & !ALLOWED_MASK) != 0 {
        return (0, Some("LARP_ASYNC_LEND contains disallowed bits outside 0x5C47; failing closed OFF"));
    }
    if (parsed & KIND_04) != 0 && (parsed & KIND_40) == 0 {
        return (0, Some("LARP_ASYNC_LEND: kind 0x4 requires kind 0x40 (zero window alone); failing closed OFF"));
    }
    let half_1800 = parsed & KIND_1800;
    if half_1800 != 0 && half_1800 != KIND_1800 {
        return (0, Some("LARP_ASYNC_LEND cannot split 0x1800 into half-bit 0x800 or 0x1000; failing closed OFF"));
    }
    let mut warn = None;
    if (parsed & KIND_4000) != 0 && p11_split_on {
        parsed &= !KIND_4000;
        warn = Some("LARP_ASYNC_LEND: refusing 0x4000 because LARP_P11_SPLIT=1 (protects RR sky ordering)");
    }
    (parsed, warn)
}

fn resolve_mask(
    value: Option<&str>,
    p11_split_on: bool,
    real_compute_on: impl FnOnce() -> bool,
) -> (u32, Option<&'static str>) {
    match value {
        Some(value) => parse_mask(value, p11_split_on),
        None if real_compute_on() => (DEFAULT_MASK, None),
        None => (
            0,
            Some("LARP_ASYNC_LEND: default lending stays OFF because the real compute queue is off (LARP_REAL_COMPUTE_QUEUE=0, LARP_ONE_QUEUE=1 or LARP_GPU_TIMING=1)"),
        ),
    }
}

fn requested_mask() -> (u32, Option<&'static str>) {
    resolve_mask(
        std::env::var("LARP_ASYNC_LEND").ok().as_deref(),
        crate::subrender::p11_split_enabled(),
        larp_gpu::real_compute_queue,
    )
}

unsafe fn scheduler_ready_to_arm(base: usize) -> Result<bool, String> {
    let (init_done, worker_count, stock_switch) = unsafe {
        (
            ((base + SCHED_INIT_DONE_RVA) as *const u8).read_volatile(),
            ((base + SCHED_WORKER_COUNT_RVA) as *const u32).read_volatile(),
            ((base + RETAIL_STOCK_ENABLE_RVA) as *const u8).read_volatile(),
        )
    };
    if init_done != 1 {
        return Ok(false);
    }
    if worker_count != EXPECTED_WORKERS {
        return Err(format!("expected {EXPECTED_WORKERS} workers, found {worker_count}"));
    }
    if stock_switch != 0 {
        return Err(format!("stock async switch {RETAIL_STOCK_ENABLE_RVA:#x} is {stock_switch}, expected 0"));
    }
    Ok(true)
}

/// Pure selective predicate boundary replacing `0x522DDA0(req_mask)`.
#[inline]
pub(crate) fn async_kind_predicate(
    req_mask: u32,
    enabled_mask: u32,
    state: PoolState,
    in_record: bool,
    latched_retail: u32,
    raw_retail: u32,
    stock_enabled: bool,
) -> bool {
    if req_mask != 0 && (req_mask & !enabled_mask) == 0 {
        return state == PoolState::Armed;
    }
    if in_record {
        (!latched_retail & req_mask) == 0
    } else {
        (!raw_retail & req_mask) == 0 && stock_enabled
    }
}

/// Per-kind producer classifier for an explicit mask.
#[inline]
pub(crate) fn classify_producer_for_mask(
    mask: u32,
    base: usize,
    fn_ptr: usize,
    pid: u32,
) -> Option<(ProducerKind, u32)> {
    let fn_rva = fn_ptr.wrapping_sub(base);
    match (fn_rva, pid) {
        (PRODUCER_FN_RVA, PHASE_P4E | PHASE_P25) if (mask & KIND_40) != 0 => {
            Some((ProducerKind::K40, pid))
        }
        // No-op P42 dropped from K1800: its tail calls return immediately unless phase == 0x3A.
        (P3A_FN_RVA, PHASE_P3A) if (mask & KIND_1800) == KIND_1800 => {
            Some((ProducerKind::K1800, pid))
        }
        (P53_59_FN_RVA, PHASE_P53..=PHASE_P59) if (mask & KIND_02) != 0 => {
            Some((ProducerKind::K2, pid))
        }
        (P52_FN_RVA, PHASE_P52) => match mask & (KIND_01 | KIND_04) {
            KIND_01 => Some((ProducerKind::K1, pid)),
            KIND_04 => Some((ProducerKind::K4, pid)),
            0 => None,
            _ => Some((ProducerKind::K1AndK4, pid)),
        },
        (P0E_FN_RVA, PHASE_P0E) if (mask & KIND_400) != 0 => Some((ProducerKind::K400, pid)),
        // P0B has transitive `TLS+0x1108` reads via `0x2622EB0` whenever `0x400` is ON,
        // and directly participates in `0x4000` wind work.
        (P0B_FN_RVA, PHASE_P0B) if (mask & (KIND_400 | KIND_4000)) != 0 => {
            let kind = if (mask & KIND_4000) != 0 {
                ProducerKind::K4000
            } else {
                ProducerKind::K400
            };
            Some((kind, pid))
        }
        (P24_FN_RVA, PHASE_P24) if (mask & KIND_4000) != 0 => Some((ProducerKind::K4000, pid)),
        _ => None,
    }
}

/// Graphics-only consumer classifier for an explicit mask (telemetry only — NEVER loaned).
#[inline]
pub(crate) fn classify_consumer_for_mask(
    mask: u32,
    base: usize,
    fn_ptr: usize,
    pid: u32,
) -> Option<u32> {
    let fn_rva = fn_ptr.wrapping_sub(base);
    match (fn_rva, pid) {
        (LIGHT_A1_FN_RVA, PHASE_P01)
        | (P1B_FN_RVA, PHASE_P1B)
        | (P1C_FN_RVA, PHASE_P1C)
        | (P0A_FN_RVA, PHASE_P0A)
        | (P43_FN_RVA, PHASE_P43) => Some(pid),
        (P52_FN_RVA, PHASE_P52) if (mask & (KIND_01 | KIND_04)) == 0 => Some(pid),
        _ => None,
    }
}

#[inline]
fn classify_task_producer(base: usize, task: usize) -> Option<(ProducerKind, u32, u32)> {
    if task == 0 {
        return None;
    }
    let mask = ENABLED_MASK.load(Relaxed);
    // SAFETY: `task` is a live queue ring record; `+0x00` is phase ptr, `+0x2C` is `order_word`.
    unsafe {
        let phase = (task as *const usize).read();
        if phase == 0 {
            return None;
        }
        let fn_ptr = ((phase + 0x08) as *const usize).read();
        let pid = ((phase + 0x1C) as *const u32).read();
        let (kind, matched) = classify_producer_for_mask(mask, base, fn_ptr, pid)?;
        let order_word = ((task + TASK_ORDER_WORD_OFF) as *const u32).read();
        Some((kind, matched, order_word))
    }
}

#[inline]
pub(crate) fn read_task_order_word(task: usize) -> Option<u32> {
    if task == 0 {
        return None;
    }
    // SAFETY: `task` is a live worker record passed to `lpt_exec_task`.
    Some(unsafe { ((task + TASK_ORDER_WORD_OFF) as *const u32).read() })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveLoan {
    pub(crate) slot: usize,
    pub(crate) async_ctx: usize,
    pub(crate) gctx: usize,
    pub(crate) task: usize,
    pub(crate) order_word: u32,
    pub(crate) is_pop_reservation: bool,
}

struct WaitChannel {
    event: AtomicUsize,
    waiters: AtomicU32,
    seq: AtomicU64,
}

impl WaitChannel {
    const fn new() -> Self {
        Self {
            event: AtomicUsize::new(0),
            waiters: AtomicU32::new(0),
            seq: AtomicU64::new(0),
        }
    }

    #[inline]
    fn seq_load_seqcst(&self) -> u64 {
        self.seq.load(SeqCst)
    }

    #[inline]
    fn signal_if_waiters(&self) {
        self.seq.fetch_add(1, SeqCst);
        if self.waiters.load(SeqCst) != 0 {
            let ev = self.event.load(Acquire) as HANDLE;
            if !ev.is_null() {
                // SAFETY: valid process-lifetime auto-reset kernel event.
                unsafe { SetEvent(ev) };
            }
        }
    }

    #[inline]
    fn wait_since(&self, seen_seq: u64, stop_flag: Option<&AtomicBool>) {
        let ev = self.event.load(Acquire) as HANDLE;
        if ev.is_null() {
            std::thread::yield_now();
            return;
        }
        self.waiters.fetch_add(1, SeqCst);
        // Re-check sequence AFTER registering as waiter (store-load barrier with `signal_if_waiters`).
        let should_stop = stop_flag.is_some_and(|f| f.load(Acquire));
        let wait_res = if self.seq.load(SeqCst) == seen_seq && !should_stop {
            // SAFETY: valid process-lifetime auto-reset kernel event.
            unsafe { WaitForSingleObject(ev, LOAN_WAIT_MS) }
        } else {
            u32::MAX
        };
        let remaining = self.waiters.fetch_sub(1, SeqCst).saturating_sub(1);
        // Relay one wake if another waiter is still registered and we either consumed the
        // auto-reset kernel event (WAIT_OBJECT_0 == 0) or the sequence advanced while exiting.
        if remaining > 0 && (wait_res == 0 || self.seq.load(SeqCst) != seen_seq) {
            let ev = self.event.load(Acquire) as HANDLE;
            if !ev.is_null() {
                // SAFETY: valid process-lifetime auto-reset kernel event.
                unsafe { SetEvent(ev) };
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ScopedTaskCtx {
    task: usize,
    gctx: usize,
    order_word: u32,
    kind: ProducerKind,
    phase_id: u32,
    active_loan: Option<ActiveLoan>,
    scope_ran: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ScopedTaskToken {
    task: usize,
    phase_id: u32,
}

struct PhaseStats {
    loans: AtomicU64,
    denials: AtomicU64,
    parks: AtomicU64,
    park_us: AtomicU64,
    scope_waits: AtomicU64,
    scope_wait_us: AtomicU64,
    scope_skipped: AtomicU64,
}

impl PhaseStats {
    const fn new() -> Self {
        Self {
            loans: AtomicU64::new(0),
            denials: AtomicU64::new(0),
            parks: AtomicU64::new(0),
            park_us: AtomicU64::new(0),
            scope_waits: AtomicU64::new(0),
            scope_wait_us: AtomicU64::new(0),
            scope_skipped: AtomicU64::new(0),
        }
    }
}

const PHASE_STAT_NAMES: [&str; 9] = [
    "P0B", "P0E", "P24", "P25", "P3A", "P4E", "P52", "P53_59", "OTHER",
];

#[inline]
fn phase_stat_idx(pid: u32) -> usize {
    match pid {
        PHASE_P0B => 0,
        PHASE_P0E => 1,
        PHASE_P24 => 2,
        PHASE_P25 => 3,
        PHASE_P3A => 4,
        PHASE_P4E => 5,
        PHASE_P52 => 6,
        PHASE_P53..=PHASE_P59 => 7,
        _ => 8,
    }
}

static PHASE_STATS: [PhaseStats; 9] = [
    PhaseStats::new(),
    PhaseStats::new(),
    PhaseStats::new(),
    PhaseStats::new(),
    PhaseStats::new(),
    PhaseStats::new(),
    PhaseStats::new(),
    PhaseStats::new(),
    PhaseStats::new(),
];

thread_local! {
    static TLS_ACTIVE_LOAN: std::cell::Cell<Option<ActiveLoan>> = const { std::cell::Cell::new(None) };
    static TLS_SCOPED_TASK: std::cell::Cell<Option<ScopedTaskCtx>> = const { std::cell::Cell::new(None) };
}

static ENABLED_MASK: AtomicU32 = AtomicU32::new(0);
static STATE: AtomicU8 = AtomicU8::new(PoolState::Off as u8);
static BASE: AtomicUsize = AtomicUsize::new(0);
static ARMED_MGR: AtomicUsize = AtomicUsize::new(0);
static PREV_TAG_MASK: AtomicU8 = AtomicU8::new(0);
static PREV_KIND01_CAP_BYTE: AtomicU8 = AtomicU8::new(0);
static PREV_KIND04_MODE_BYTE: AtomicU8 = AtomicU8::new(0);
static POOL_CTX_FAST: [AtomicUsize; POOL_SIZE] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static WAIT_CH: WaitChannel = WaitChannel::new();
static MODE_LATCH_CALLED_EARLY: AtomicBool = AtomicBool::new(false);
static KIND04_LATCH_CALLED_EARLY: AtomicBool = AtomicBool::new(false);
static KIND04_LATCH_SEEDED: AtomicBool = AtomicBool::new(false);
static K4_FRAME_ACTIVE: AtomicBool = AtomicBool::new(false);
static KIND1800_LATCH_CALLED_EARLY: AtomicBool = AtomicBool::new(false);
static KIND4000_LATCH_CALLED_EARLY: AtomicBool = AtomicBool::new(false);
static MODE_DISABLE_PENDING: AtomicBool = AtomicBool::new(false);
static ARMING: AtomicBool = AtomicBool::new(false);
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
static ROUTERS_VERIFIED: AtomicBool = AtomicBool::new(false);
static P78_CONSUMER_VERIFIED: AtomicBool = AtomicBool::new(false);

static POOL: Mutex<LoanPool> = Mutex::new(LoanPool::new());

// Telemetry counters.
static INVALID_TAGS: AtomicU64 = AtomicU64::new(0);
static K40_LOANS: AtomicU64 = AtomicU64::new(0);
static K1800_LOANS: AtomicU64 = AtomicU64::new(0);
static K2_LOANS: AtomicU64 = AtomicU64::new(0);
static K1_LOANS: AtomicU64 = AtomicU64::new(0);
static K4_LOANS: AtomicU64 = AtomicU64::new(0);
static K400_LOANS: AtomicU64 = AtomicU64::new(0);
static K4000_LOANS: AtomicU64 = AtomicU64::new(0);
static K2_LOCAL_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static K4_LOCAL_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static K4_RAY_RETURNS: AtomicU64 = AtomicU64::new(0);
static P4E_COUNT: AtomicU64 = AtomicU64::new(0);
static P25_COUNT: AtomicU64 = AtomicU64::new(0);
static SCOPE_BEGINS: AtomicU64 = AtomicU64::new(0);
static SCOPE_ENDS: AtomicU64 = AtomicU64::new(0);
static SCOPE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static SCOPE_DOUBLE_BLOCKED: AtomicU64 = AtomicU64::new(0);
static CONSUMER_D940_GUARDED: AtomicU64 = AtomicU64::new(0);
static CONSUMER_D940_ALLOWED: AtomicU64 = AtomicU64::new(0);
static INLINE_PRODUCER_COUNT: AtomicU64 = AtomicU64::new(0);
static INLINE_PRODUCER_REJECTED: AtomicU64 = AtomicU64::new(0);
static INLINE_CONSUMER_COUNT: AtomicU64 = AtomicU64::new(0);
static PRODUCER_NULL_TLS_ABORT: AtomicU64 = AtomicU64::new(0);
static SEEN_LOANED_TASKS: AtomicU64 = AtomicU64::new(0);
static SEEN_UNLOANED_TASKS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record_kind_loan(kind: ProducerKind, pid: u32) {
    let counter = match kind {
        ProducerKind::K40 => Some(&K40_LOANS),
        ProducerKind::K1800 => Some(&K1800_LOANS),
        ProducerKind::K2 => Some(&K2_LOANS),
        ProducerKind::K1 => Some(&K1_LOANS),
        ProducerKind::K4 => K4_FRAME_ACTIVE.load(Acquire).then_some(&K4_LOANS),
        ProducerKind::K1AndK4 => {
            // One P52 loan can serve both kinds. Kind 4 contributes only on active frames.
            if K4_FRAME_ACTIVE.load(Acquire) {
                K4_LOANS.fetch_add(1, Relaxed);
            }
            Some(&K1_LOANS)
        }
        ProducerKind::K400 => Some(&K400_LOANS),
        ProducerKind::K4000 => Some(&K4000_LOANS),
    };
    if let Some(counter) = counter {
        counter.fetch_add(1, Relaxed);
    }
    PHASE_STATS[phase_stat_idx(pid)].loans.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn active() -> bool {
    ENABLED_MASK.load(Relaxed) != 0
}

#[inline]
pub(crate) fn is_armed() -> bool {
    STATE.load(Acquire) == PoolState::Armed as u8
}

/// Single relaxed atomic branch for OFF-path checks in hot subrender hooks.
#[inline]
pub(crate) fn is_armed_fast() -> bool {
    STATE.load(Relaxed) == PoolState::Armed as u8
}

/// Single relaxed atomic branch true when pool is owned (Armed or Draining).
/// Keeps loan return and empty completion pumping active after mid-wave rejection or during drain.
#[inline]
pub(crate) fn is_active_for_exec_fast() -> bool {
    STATE.load(Relaxed) >= PoolState::Draining as u8
}

/// Single relaxed atomic branch checking whether arming is still pending.
#[inline]
pub(crate) fn needs_arm_fast() -> bool {
    STATE.load(Relaxed) == PoolState::WaitingForWorkers as u8
}

#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn enabled_mask() -> u32 {
    ENABLED_MASK.load(Relaxed)
}

pub(crate) fn take_tls_loan() -> Option<ActiveLoan> {
    TLS_ACTIVE_LOAN.with(|c| c.take())
}

#[inline]
unsafe fn rebind_partners(async_ctx: usize, gctx: usize) {
    // SAFETY: caller exclusively owns both contexts for this loan.
    unsafe {
        ((async_ctx + CTX_PARTNER_OFF) as *mut usize).write(gctx);
        if gctx != 0 {
            ((gctx + CTX_PARTNER_OFF) as *mut usize).write(async_ctx);
        }
    }
}

/// Binds both partner directions right before calling retail `0x43C4370`,
/// using the actual `exec` `gctx` argument (never reading `TLS+0x12A8` at pop).
#[inline]
pub(crate) fn bind_loan_partners(loan: &mut ActiveLoan, gctx: usize) {
    loan.gctx = gctx;
    unsafe { rebind_partners(loan.async_ctx, gctx) };
}

#[inline]
unsafe fn clear_partners(async_ctx: usize, gctx: usize) {
    // SAFETY: called only after title async finalization completed or on requeue rollback.
    unsafe {
        ((async_ctx + CTX_PARTNER_OFF) as *mut usize).write(0);
        if gctx != 0 {
            ((gctx + CTX_PARTNER_OFF) as *mut usize).write(0);
        }
    }
}

/// Calls the verified scalar deleting destructor `vtable[0](actx, 1)` (`0x2475370`),
/// which releases the `0x75E7C15` bit, clears partner links, and frees the `0x47180` block.
#[inline]
unsafe fn destroy_async_ctx(actx: usize) {
    if actx == 0 {
        return;
    }
    unsafe {
        let vtable = (actx as *const *const usize).read();
        let dtor: extern "system" fn(usize, u32) -> usize = std::mem::transmute(*vtable);
        let _ = dtor(actx, 1);
    }
}

/// Destroys already-created async contexts in reverse order before restoring `0x75E7C15`.
#[inline]
unsafe fn cleanup_created_contexts(ctxs: &[usize], count: usize, base: usize, prev_tag_mask: u8) {
    for i in (0..count).rev() {
        unsafe { destroy_async_ctx(ctxs[i]) };
    }
    if base != 0 {
        unsafe { ((base + ASYNC_TAG_MASK_RVA) as *mut u8).write_volatile(prev_tag_mask) };
    }
}

/// Advances the wait sequence and signals `RETURN_EVENT` ONLY when active waiters exist.
/// Paired with `wait_for_return_event_since` using `SeqCst` ordering to prevent missed wakes.
#[inline]
fn signal_if_waiters() {
    WAIT_CH.signal_if_waiters();
}

/// Wakes any thread blocked on the 256-slot order ring admission window.
/// Zero syscall overhead on the common path when no waiter is parked.
#[inline]
pub(crate) fn notify_ring_retired() {
    signal_if_waiters();
}

#[inline]
unsafe fn current_tls_async_ctx() -> usize {
    // SAFETY: uses `larp_loader::title_tls_block()` so redirected builds never read slot 0.
    let Some(tls_addr) = larp_loader::title_tls_block() else {
        return 0;
    };
    unsafe { ((tls_addr + TLS_ASYNC_LOAN_OFF) as *const usize).read() }
}

#[inline]
unsafe fn clear_tls_async_ctx_if_eq(expected: usize) {
    if expected == 0 {
        return;
    }
    let Some(tls_addr) = larp_loader::title_tls_block() else {
        return;
    };
    let slot = (tls_addr + TLS_ASYNC_LOAN_OFF) as *mut usize;
    unsafe {
        if slot.read() == expected {
            slot.write(0);
        }
    }
}

/// Returns a loan after title finalization (`0x4FB3AB0`) completed.
/// Clears both partner pointers and `TLS+0x1108` before releasing the pool slot.
pub(crate) fn release_loan(loan: ActiveLoan) {
    unsafe {
        clear_partners(loan.async_ctx, loan.gctx);
        clear_tls_async_ctx_if_eq(loan.async_ctx);
    }
    let released = POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .release_with_origin(loan.slot, loan.async_ctx, loan.is_pop_reservation);
    if !released {
        tracing::warn!(
            "async_lend: failed to release slot={} ctx={:#x}",
            loan.slot,
            loan.async_ctx
        );
    }
    signal_if_waiters();
}

/// Releases a loan that was never executed (dependency requeue) and restores its
/// `(task, order_word)` entry to `pending` so the oldest-in-order reserve holds.
pub(crate) fn rollback_loan_for_requeue(loan: ActiveLoan) {
    unsafe {
        clear_partners(loan.async_ctx, loan.gctx);
        clear_tls_async_ctx_if_eq(loan.async_ctx);
    }
    let oldest = async_order_ring::stats().oldest_unretired;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let released = pool.release_with_origin(loan.slot, loan.async_ctx, loan.is_pop_reservation);
    if pool.admission_open {
        pool.rollback_requeued(loan.task, loan.order_word, oldest);
    }
    drop(pool);
    if !released {
        tracing::warn!(
            "async_lend: requeue rollback failed to release slot={} ctx={:#x}",
            loan.slot,
            loan.async_ctx
        );
    }
    signal_if_waiters();
}

#[inline]
fn is_owned_pool_context(ptr: usize) -> bool {
    if ptr == 0 {
        return false;
    }
    POOL_CTX_FAST[0].load(Acquire) == ptr
        || POOL_CTX_FAST[1].load(Acquire) == ptr
        || POOL_CTX_FAST[2].load(Acquire) == ptr
}

#[inline]
fn load_pool_state() -> PoolState {
    match STATE.load(Acquire) {
        1 => PoolState::WaitingForWorkers,
        2 => PoolState::FailedClosed,
        3 => PoolState::Draining,
        4 => PoolState::Armed,
        _ => PoolState::Off,
    }
}

#[inline]
unsafe fn read_kind2_prereq(base: usize) -> bool {
    // SAFETY: verified retail globals `[0xA210D14]` (index) and `[0x77D8D10]` (flag array).
    unsafe {
        let idx = ((base + K2_PREREQ_IDX_RVA) as *const i32).read_volatile() as isize;
        let arr = (base + K2_PREREQ_ARR_RVA) as *const u8;
        arr.offset(idx).read_volatile() == 1
    }
}

#[inline]
unsafe fn seed_kind1800_bytes(
    prereq: *const u8,
    mode: *mut u8,
    companion: *mut u8,
    mirror: *mut u8,
    mask: u32,
    called_early: bool,
) -> bool {
    if (mask & KIND_1800) != KIND_1800 || !called_early {
        return false;
    }
    unsafe {
        if prereq.read_volatile() == 1 {
            mode.write_volatile(1);
            mirror.write_volatile(1);
            // Retail 0xCD84B0 sets 0x85642F1 only when sil==1 (0xCD8520) and runs 0xCD8680 after.
            companion.write_volatile(0);
            true
        } else {
            mode.write_volatile(0);
            companion.write_volatile(0);
            mirror.write_volatile(0);
            false
        }
    }
}

#[inline]
unsafe fn seed_kind1800_latches(base: usize, mask: u32, called_early: bool) -> bool {
    if base == 0 {
        return false;
    }
    unsafe {
        seed_kind1800_bytes(
            (base + KIND1800_PREREQ_BYTE_RVA) as *const u8,
            (base + KIND1800_MODE_BYTE_RVA) as *mut u8,
            (base + KIND1800_COMPANION_BYTE_RVA) as *mut u8,
            (base + KIND1800_MIRROR_BYTE_RVA) as *mut u8,
            mask,
            called_early,
        )
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn clear_mode_latches_ptrs(
    k40: *mut u8,
    k01: *mut u8,
    k04: *mut u8,
    k1800_mode: *mut u8,
    k1800_companion: *mut u8,
    k1800_mirror: *mut u8,
    k4000: *mut u8,
    mask: u32,
    prev_k01: u8,
    prev_k04: u8,
) {
    if (mask & KIND_40) != 0 {
        unsafe { k40.write_volatile(0) };
    }
    if (mask & KIND_01) != 0 {
        unsafe { k01.write_volatile(prev_k01) };
    }
    if (mask & KIND_04) != 0 {
        unsafe { k04.write_volatile(prev_k04) };
    }
    if (mask & KIND_1800) == KIND_1800 {
        unsafe {
            k1800_mode.write_volatile(0);
            k1800_companion.write_volatile(0);
            k1800_mirror.write_volatile(0);
        }
    }
    if (mask & KIND_4000) != 0 {
        unsafe {
            let v = k4000.read_volatile();
            if v != 0 {
                k4000.write_volatile(v & !1);
            }
        }
    }
}

#[inline]
unsafe fn clear_mode_latches(base: usize) {
    K4_FRAME_ACTIVE.store(false, Release);
    if base == 0 {
        return;
    }
    let mask = ENABLED_MASK.load(Relaxed);
    let prev_k01 = PREV_KIND01_CAP_BYTE.load(Acquire);
    let prev_k04 = PREV_KIND04_MODE_BYTE.load(Acquire);
    unsafe {
        clear_mode_latches_ptrs(
            (base + KIND40_MODE_BYTE_RVA) as *mut u8,
            (base + KIND01_CAP_BYTE_RVA) as *mut u8,
            (base + KIND04_MODE_BYTE_RVA) as *mut u8,
            (base + KIND1800_MODE_BYTE_RVA) as *mut u8,
            (base + KIND1800_COMPANION_BYTE_RVA) as *mut u8,
            (base + KIND1800_MIRROR_BYTE_RVA) as *mut u8,
            (base + KIND4000_MODE_BYTE_RVA) as *mut u8,
            mask,
            prev_k01,
            prev_k04,
        );
    }
}

/// Selective common predicate replacement for `0x522DDA0(req_mask)`.
extern "system" fn hook_async_kind_enabled(req_mask: u32) -> u8 {
    let enabled = ENABLED_MASK.load(Relaxed);
    let base = BASE.load(Acquire);
    let state = load_pool_state();
    if req_mask != 0 && (req_mask & !enabled) == 0 && state == PoolState::WaitingForWorkers {
        if (req_mask & KIND_40) != 0 {
            MODE_LATCH_CALLED_EARLY.store(true, Release);
        }
        if (req_mask & KIND_04) != 0 {
            KIND04_LATCH_CALLED_EARLY.store(true, Release);
        }
        if (req_mask & (KIND_800 | KIND_1800)) != 0 {
            KIND1800_LATCH_CALLED_EARLY.store(true, Release);
        }
        if (req_mask & KIND_4000) != 0 {
            KIND4000_LATCH_CALLED_EARLY.store(true, Release);
        }
        static LOGGED_WAITING: AtomicBool = AtomicBool::new(false);
        if !LOGGED_WAITING.swap(true, Relaxed) {
            tracing::info!(
                "async_lend: predicate req={req_mask:#x} ran before wave-boundary arm; deferring to scheduler boundary"
            );
        }
        return 0;
    }
    // Frame-latched KIND_04: keeps pred(4) consistent with the 4 kind-4 0x4FD8550 call sites.
    if (req_mask & KIND_04) != 0
        && (req_mask & !enabled) == 0
        && (state != PoolState::Armed || !K4_FRAME_ACTIVE.load(Acquire))
    {
        return 0;
    }
    let (in_record, latched_retail, raw_retail, stock_enabled) = if base != 0 {
        let in_rec = larp_loader::title_tls_block().is_some_and(|tls| unsafe {
            (((tls + TLS_RECORD_FLAGS_OFF) as *const u8).read() & 0x06) != 0
        });
        let (latched, raw, stock) = unsafe {
            (
                ((base + RETAIL_LATCHED_MASK_RVA) as *const u32).read_volatile(),
                ((base + RETAIL_RAW_MASK_RVA) as *const u32).read_volatile(),
                ((base + RETAIL_STOCK_ENABLE_RVA) as *const u8).read_volatile() != 0,
            )
        };
        (in_rec, latched, raw, stock)
    } else {
        (false, 0, 0, false)
    };
    u8::from(async_kind_predicate(
        req_mask,
        enabled,
        state,
        in_record,
        latched_retail,
        raw_retail,
        stock_enabled,
    ))
}

/// Call-site-local graphics fallback replacement for the 14 kind `0x2` `TLS+0x1108` readers.
extern "system" fn hook_kind_2_local_fallback() -> u8 {
    let base = BASE.load(Acquire);
    let mask = ENABLED_MASK.load(Relaxed);
    if base == 0 || (mask & KIND_02) == 0 || STATE.load(Acquire) != PoolState::Armed as u8 {
        return 0;
    }
    if !unsafe { read_kind2_prereq(base) } {
        return 0;
    }
    let tls_async = unsafe { current_tls_async_ctx() };
    if is_owned_pool_context(tls_async) {
        1
    } else {
        K2_LOCAL_FALLBACKS.fetch_add(1, Relaxed);
        0
    }
}

/// Call-site replacement for the 4 kind-4-only `0x4FD8550(0)` sites.
/// When `KIND_04` is OFF, transparently forwards to retail `0x4FD8550(arg)`.
/// When `KIND_04` is ON, serves the frame-latched `K4_FRAME_ACTIVE` value.
extern "system" fn hook_kind_4_x_ready(arg: u32) -> u8 {
    let mask = ENABLED_MASK.load(Relaxed);
    if (mask & KIND_04) == 0 {
        let base = BASE.load(Acquire);
        if base == 0 {
            return 0;
        }
        // SAFETY: verified retail read-only readiness function `0x4FD8550`.
        let f: extern "system" fn(u32) -> u8 = unsafe { std::mem::transmute(base + X_READY_FN_RVA) };
        return f(arg);
    }
    if STATE.load(Acquire) != PoolState::Armed as u8 {
        return 0;
    }
    u8::from(K4_FRAME_ACTIVE.load(Acquire))
}

/// Loan-aware backstop replacement for `0x3375DB3 -> call 0x6B6DA0` inside producer `0x3375C50`.
/// Prevents any unloaned phase (or draining worker) from dereferencing null `TLS+0x1108` at `0x3375E26`.
extern "system" fn hook_kind_4_local_fallback() -> u8 {
    let mask = ENABLED_MASK.load(Relaxed);
    let armed = STATE.load(Acquire) == PoolState::Armed as u8;
    let k4_frame = K4_FRAME_ACTIVE.load(Acquire);
    let has_owned = if (mask & KIND_04) != 0 && armed && k4_frame {
        let tls_async = unsafe { current_tls_async_ctx() };
        is_owned_pool_context(tls_async)
    } else {
        false
    };
    let (allow, count_fb) = k4_local_fallback_decision(mask, armed, k4_frame, has_owned);
    if count_fb {
        K4_LOCAL_FALLBACKS.fetch_add(1, Relaxed);
    }
    u8::from(allow)
}

/// Sole direct caller replacement for `0x325EDD8 -> 0x1F91A00`.
extern "system" fn hook_kind_40_enabled() -> u8 {
    let mask = ENABLED_MASK.load(Relaxed);
    if (mask & KIND_40) == 0 {
        K4_FRAME_ACTIVE.store(false, Release);
        return 0;
    }
    let s = STATE.load(Acquire);
    if s == PoolState::Armed as u8 {
        if (mask & KIND_04) != 0 {
            let base = BASE.load(Acquire);
            let x_ready = if base != 0 {
                // SAFETY: verified retail read-only readiness function `0x4FD8550(0)`.
                let f: extern "system" fn(u32) -> u8 =
                    unsafe { std::mem::transmute(base + X_READY_FN_RVA) };
                f(0) != 0
            } else {
                false
            };
            let k4_frame = k4_frame_latch_value(mask, true, true, x_ready);
            K4_FRAME_ACTIVE.store(k4_frame, Release);
            if base != 0 {
                // Keep `[0x9DD8F30]` in lockstep with `K4_FRAME_ACTIVE` even if `0x5779E44` runs late.
                unsafe {
                    ((base + KIND04_MODE_BYTE_RVA) as *mut u8).write_volatile(u8::from(k4_frame));
                }
            }
        } else {
            K4_FRAME_ACTIVE.store(false, Release);
        }
        return 1;
    }
    K4_FRAME_ACTIVE.store(false, Release);
    if s == PoolState::WaitingForWorkers as u8 {
        MODE_LATCH_CALLED_EARLY.store(true, Release);
        if (mask & KIND_04) != 0 {
            KIND04_LATCH_CALLED_EARLY.store(true, Release);
        }
        static LOGGED_WAITING: AtomicBool = AtomicBool::new(false);
        if !LOGGED_WAITING.swap(true, Relaxed) {
            tracing::info!(
                "async_lend: kind 0x40 setup ran before wave-boundary arm; deferring to scheduler boundary"
            );
        }
    }
    0
}

/// Surgical call-site replacement for `0x3375E31 -> 0x6B6D90` ONLY.
/// Does NOT globally replace `0x6B6D90`.
extern "system" fn hook_consumer_d940_guard() -> u8 {
    let mask = ENABLED_MASK.load(Relaxed);
    let kind40_on = (mask & KIND_40) != 0 && STATE.load(Acquire) == PoolState::Armed as u8;
    let kind4_mask_on = (mask & KIND_04) != 0;
    if !kind40_on || !kind4_mask_on {
        CONSUMER_D940_GUARDED.fetch_add(1, Relaxed);
        return 0;
    }
    let base = BASE.load(Acquire);
    if base == 0 {
        CONSUMER_D940_GUARDED.fetch_add(1, Relaxed);
        return 0;
    }
    // Check retail `0x840D8B2`, kind-`0x4` getter `0x6B6DA0`, and live `TLS+0x1108`.
    // SAFETY: valid retail global byte and getter function.
    let mode_byte = unsafe { *((base + KIND40_MODE_BYTE_RVA) as *const u8) };
    let kind4_fn: extern "system" fn() -> u8 = unsafe { std::mem::transmute(base + KIND4_GETTER_RVA) };
    let kind4_on = mode_byte != 0 && kind4_fn() != 0;
    let tls_async = unsafe { current_tls_async_ctx() };
    let owned_tls = if kind4_on && is_owned_pool_context(tls_async) {
        tls_async
    } else {
        0
    };
    if consumer_d940_predicate(kind40_on, kind4_on, owned_tls) {
        CONSUMER_D940_ALLOWED.fetch_add(1, Relaxed);
        1
    } else {
        CONSUMER_D940_GUARDED.fetch_add(1, Relaxed);
        0
    }
}

/// Decision helper for inline `0x43C3F6E` so unit tests verify the ordering guard directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InlineDecision {
    RunDirectly,
    RejectInvalidTlsProducer(u32),
}

#[inline]
pub(crate) fn evaluate_inline_phase_for_mask(
    armed: bool,
    mask: u32,
    base: usize,
    fn_ptr: usize,
    pid: u32,
    tls_async_ctx: usize,
    owned_contexts: &[usize; POOL_SIZE],
) -> InlineDecision {
    if !armed {
        return InlineDecision::RunDirectly;
    }
    if classify_producer_for_mask(mask, base, fn_ptr, pid).is_some() {
        let is_owned = tls_async_ctx != 0 && owned_contexts.iter().any(|&c| c == tls_async_ctx);
        if !is_owned {
            return InlineDecision::RejectInvalidTlsProducer(pid);
        }
        return InlineDecision::RunDirectly;
    }
    InlineDecision::RunDirectly
}

#[cfg(test)]
#[inline]
pub(crate) fn evaluate_inline_phase(
    armed: bool,
    base: usize,
    fn_ptr: usize,
    pid: u32,
    tls_async_ctx: usize,
    owned_contexts: &[usize; POOL_SIZE],
) -> InlineDecision {
    evaluate_inline_phase_for_mask(armed, KIND_40, base, fn_ptr, pid, tls_async_ctx, owned_contexts)
}

/// Direct call-site replacement for inline-only `0x43C3F6E -> 0x43C3890`.
/// At `0x43C3F6E`, `0x55CC0C0` has already cleared `TLS+0x12B8` and there is NO worker
/// `task+0x2C`. Calling `begin(actx, 0)` would alias worker `order_word = 0`.
/// Never panics and never zeroes `0x840D8B2` mid-wave (which would drop downstream D938
/// waits for earlier async producers): closes new admissions while keeping pool ownership
/// and empty completions active until the quiescent manager teardown boundary.
extern "system" fn hook_inline_phase_call(phase: usize) -> u64 {
    let base = BASE.load(Acquire);
    if base == 0 {
        return 0;
    }
    // SAFETY: `base + PHASE_INVOKE_RVA` is `0x43C3890`.
    let invoke: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(base + PHASE_INVOKE_RVA) };
    if !is_armed() || phase == 0 {
        return invoke(phase);
    }
    // SAFETY: `phase` is a live phase record pointer from `0x43C3F6E`.
    let (fn_ptr, pid) = unsafe {
        (
            ((phase + 0x08) as *const usize).read_unaligned(),
            ((phase + 0x1C) as *const u32).read_unaligned(),
        )
    };
    let mask = ENABLED_MASK.load(Relaxed);
    if classify_consumer_for_mask(mask, base, fn_ptr, pid).is_some() {
        INLINE_CONSUMER_COUNT.fetch_add(1, Relaxed);
        return invoke(phase);
    }
    if classify_producer_for_mask(mask, base, fn_ptr, pid).is_some() {
        INLINE_PRODUCER_COUNT.fetch_add(1, Relaxed);
        let tls_async = unsafe { current_tls_async_ctx() };
        let owned = [
            POOL_CTX_FAST[0].load(Acquire),
            POOL_CTX_FAST[1].load(Acquire),
            POOL_CTX_FAST[2].load(Acquire),
        ];
        match evaluate_inline_phase_for_mask(true, mask, base, fn_ptr, pid, tls_async, &owned) {
            InlineDecision::RunDirectly => return invoke(phase),
            InlineDecision::RejectInvalidTlsProducer(id) => {
                INLINE_PRODUCER_REJECTED.fetch_add(1, Relaxed);
                PRODUCER_NULL_TLS_ABORT.fetch_add(1, Relaxed);
                tracing::warn!(
                    "async_lend: inline producer phase {id:#x} reached 0x43C3F6E with unowned/null TLS+0x1108={tls_async:#x}; closing admissions while preserving wave D938 mode byte"
                );
                close_admission_preserve_mode();
                return invoke(phase);
            }
        }
    }
    invoke(phase)
}

fn close_admission_preserve_mode_in(
    state: &AtomicU8,
    mode_disable_pending: &AtomicBool,
    pool_mutex: &Mutex<LoanPool>,
    wait_ch: &WaitChannel,
) {
    {
        let mut pool = pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
        pool.admission_open = false;
    }
    mode_disable_pending.store(true, Release);
    let _ = state.compare_exchange(
        PoolState::Armed as u8,
        PoolState::Draining as u8,
        AcqRel,
        Acquire,
    );
    wait_ch.signal_if_waiters();
}

/// Closes new async admissions while keeping `0x840D8B2` intact for the current wave
/// and retaining pool ownership for empty-completion pumping and manager teardown.
fn close_admission_preserve_mode() {
    K4_FRAME_ACTIVE.store(false, Release);
    INVALID_TAGS.fetch_add(1, Relaxed);
    close_admission_preserve_mode_in(&STATE, &MODE_DISABLE_PENDING, &POOL, &WAIT_CH);
}

#[allow(clippy::too_many_arguments)]
fn disarm_pool_and_drain<FDestroy, FPostCleanup>(
    state: &AtomicU8,
    arming: &AtomicBool,
    armed_mgr: &AtomicUsize,
    mode_disable_pending: &AtomicBool,
    prev_tag_mask: &AtomicU8,
    pool_mutex: &Mutex<LoanPool>,
    wait_ch: &WaitChannel,
    mgr: usize,
    mut destroy_fn: FDestroy,
    mut post_cleanup_fn: FPostCleanup,
) -> bool
where
    FDestroy: FnMut(&[usize; POOL_SIZE], u8),
    FPostCleanup: FnMut(),
{
    // Serialize against any in-progress arming/disarm; never skip drain.
    loop {
        let seq = wait_ch.seq_load_seqcst();
        if arming.compare_exchange(false, true, AcqRel, Acquire).is_ok() {
            break;
        }
        wait_ch.wait_since(seq, None);
    }
    struct ArmingGuard<'a> {
        arming: &'a AtomicBool,
        wait_ch: &'a WaitChannel,
    }
    impl Drop for ArmingGuard<'_> {
        fn drop(&mut self) {
            self.arming.store(false, Release);
            self.wait_ch.signal_if_waiters();
        }
    }
    let _guard = ArmingGuard { arming, wait_ch };

    // Close admission and detach idle contexts under the pool lock.
    let mut detached = [0usize; POOL_SIZE];
    {
        let mut pool = pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
        if !pool.pool_owned {
            return false;
        }
        let cur_mgr = armed_mgr.load(Acquire);
        if cur_mgr != 0 && mgr != 0 && cur_mgr != mgr {
            return false;
        }
        pool.close_and_detach_idle(&mut detached);
        state.store(PoolState::Draining as u8, Release);
    }
    // Wake waiting acquirers so they observe `admission_open == false` and exit without reserving.
    wait_ch.signal_if_waiters();

    // Wait cleanly until all active holders and pending pop reservations reach 0.
    // Sample sequence BEFORE checking holders/reservations under the pool lock.
    let mut waited = 0u32;
    loop {
        let seq = wait_ch.seq_load_seqcst();
        let (in_use, pending_res) = {
            let pool = pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
            (pool.in_use_count(), pool.pending_reservations)
        };
        if in_use == 0 && pending_res == 0 {
            break;
        }
        waited = waited.saturating_add(1);
        if waited % 20 == 0 {
            tracing::warn!(
                "async_lend: disarm mgr={mgr:#x} still draining after {waited} waits (in_use={in_use}, pending_reservations={pending_res})"
            );
        }
        wait_ch.wait_since(seq, None);
    }

    // Drain complete: collect remaining contexts that were in-use at detach and release ownership.
    {
        let mut pool = pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
        pool.take_all_and_clear(&mut detached);
    }

    let tag_mask = prev_tag_mask.load(Acquire);
    destroy_fn(&detached, tag_mask);
    post_cleanup_fn();
    armed_mgr.store(0, Release);
    let next_state = if mode_disable_pending.swap(false, AcqRel) {
        PoolState::FailedClosed
    } else {
        PoolState::WaitingForWorkers
    };
    state.store(next_state as u8, Release);
    true
}

/// Disarms and drains the owned pool before manager destruction (`0x248B602`) or replacement.
fn disarm_for_manager_destroy(base: usize, mgr: usize) {
    let s = STATE.load(Acquire);
    if s < PoolState::Draining as u8 && !ARMING.load(Acquire) {
        return;
    }
    let disarmed = disarm_pool_and_drain(
        &STATE,
        &ARMING,
        &ARMED_MGR,
        &MODE_DISABLE_PENDING,
        &PREV_TAG_MASK,
        &POOL,
        &WAIT_CH,
        mgr,
        |ctxs, tag_mask| {
            for slot in &POOL_CTX_FAST {
                slot.store(0, Release);
            }
            unsafe { cleanup_created_contexts(ctxs, POOL_SIZE, base, tag_mask) };
        },
        || {
            // Safe: quiescent manager teardown/replacement boundary after drain completed.
            unsafe { clear_mode_latches(base) };
        },
    );
    if disarmed {
        tracing::info!("async_lend: disarmed and released 3 async contexts before manager destroy mgr={mgr:#x}");
    }
}

/// Called if `async_order_ring` observes a manager pointer replacement in `0x55ACD00`
/// without having gone through `0x248B602`.
pub(crate) fn on_manager_replaced(prev_mgr: usize, _new_mgr: usize) {
    let base = BASE.load(Acquire);
    if base != 0 && active() {
        disarm_for_manager_destroy(base, prev_mgr);
    }
}

/// Call-site replacement for `0x248B602 -> call 0x248BE50` (manager teardown before free at `0x248B60F`).
extern "system" fn hook_mgr_destroy(mgr: usize) {
    let base = BASE.load(Acquire);
    if base != 0 {
        disarm_for_manager_destroy(base, mgr);
    }
    // SAFETY: `base + MGR_DESTROY_FN_RVA` is retail `0x248BE50(mgr)`.
    let destroy: extern "system" fn(usize) =
        unsafe { std::mem::transmute(base + MGR_DESTROY_FN_RVA) };
    destroy(mgr);
}


/// Runs the retail `0x43C4370` async-context begin calls on the acquired context (profiling marker-level stack intentionally omitted).
/// # Safety
/// Caller exclusively owns `actx` and `gctx` for this task and runs on the recording thread.
#[inline]
unsafe fn retail_scoped_begin(base: usize, actx: usize, gctx: usize, task: usize) {
    unsafe {
        rebind_partners(actx, gctx);
        if let Some(tls_addr) = larp_loader::title_tls_block() {
            ((tls_addr + TLS_ASYNC_LOAN_OFF) as *mut usize).write(actx);
        }
        let enter_a: extern "system" fn() =
            std::mem::transmute(base + RETAIL_SCOPED_ENTER_A_RVA);
        enter_a();
        let enter_b: extern "system" fn(i32) =
            std::mem::transmute(base + RETAIL_SCOPED_ENTER_B_RVA);
        enter_b(-1);
        if ((base + RETAIL_SCOPED_HOOK_BEGIN_FLAG_RVA) as *const u64).read_volatile() != 0 {
            let hook_fn: extern "system" fn(usize) =
                std::mem::transmute(base + RETAIL_SCOPED_HOOK_BEGIN_FN_RVA);
            hook_fn(actx);
        }
        let begin_fn: extern "system" fn(usize, usize) =
            std::mem::transmute(base + RETAIL_SCOPED_BEGIN_RVA);
        begin_fn(actx, task + TASK_ORDER_DESC_OFF);
    }
}

/// Runs the retail `0x43C4370` async-context end calls and clears TLS + partners (profiling marker-level stack intentionally omitted).
/// # Safety
/// Caller exclusively owns `actx` and `gctx` for this task and already ran `retail_scoped_begin`.
#[inline]
unsafe fn retail_scoped_end(base: usize, actx: usize, gctx: usize) {
    unsafe {
        let end_fn: extern "system" fn(usize) =
            std::mem::transmute(base + RETAIL_SCOPED_END_RVA);
        end_fn(actx);
        if ((base + RETAIL_SCOPED_HOOK_END_FLAG_RVA) as *const u64).read_volatile() != 0 {
            let hook_fn: extern "system" fn(usize) =
                std::mem::transmute(base + RETAIL_SCOPED_HOOK_END_FN_RVA);
            hook_fn(actx);
        }
        clear_tls_async_ctx_if_eq(actx);
        clear_partners(actx, gctx);
    }
}

/// Blocks until a context is acquired for a running scoped task (NO fallback while armed).
fn acquire_scoped_blocking(
    task: usize,
    order_word: u32,
    kind: ProducerKind,
    phase_id: u32,
) -> Option<ActiveLoan> {
    let pstats = &PHASE_STATS[phase_stat_idx(phase_id)];
    let mut denied_once = false;
    loop {
        let seen_seq = WAIT_CH.seq_load_seqcst();
        let oldest = async_order_ring::stats().oldest_unretired;
        let (acq, admission_open, in_use, has_any_ctx) = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let acq = pool.try_acquire_scoped(task, order_word, oldest, !denied_once);
            let has_any_ctx = pool.contexts.iter().any(|&c| c != 0);
            (acq, pool.admission_open, pool.in_use_count(), has_any_ctx)
        };
        if let Some((slot, async_ctx)) = acq {
            record_kind_loan(kind, phase_id);
            return Some(ActiveLoan {
                slot,
                async_ctx,
                gctx: 0,
                task,
                order_word,
                is_pop_reservation: false,
            });
        }
        if !admission_open || SHUTTING_DOWN.load(Acquire) || !has_any_ctx {
            POOL.lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove_scoped_waiter(task);
            return None;
        }
        let in_window =
            order_word.wrapping_sub(oldest) < (async_order_ring::RING_SLOTS as u32);
        if !denied_once && in_window {
            denied_once = true;
            pstats.denials.fetch_add(1, Relaxed);
        }
        if in_use == 0 && async_order_ring::can_admit(order_word) {
            // Ring window may have advanced between `oldest` and `can_admit`; retry while armed with contexts.
            continue;
        }
        pstats.scope_waits.fetch_add(1, Relaxed);
        let t0 = std::time::Instant::now();
        WAIT_CH.wait_since(seen_seq, Some(&SHUTTING_DOWN));
        pstats.scope_wait_us.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
    }
}

/// Pure single-begin/end state transition helper (unit-tested without title EXE bytes).
#[inline]
fn scoped_begin_with<F>(
    ctx: &mut ScopedTaskCtx,
    mut acquire_and_enter: F,
) -> bool
where
    F: FnMut(&ScopedTaskCtx) -> Option<ActiveLoan>,
{
    if ctx.scope_ran {
        SCOPE_DOUBLE_BLOCKED.fetch_add(1, Relaxed);
        return false;
    }
    let Some(loan) = acquire_and_enter(ctx) else {
        return false;
    };
    ctx.active_loan = Some(loan);
    ctx.scope_ran = true;
    SCOPE_BEGINS.fetch_add(1, Relaxed);
    true
}

#[inline]
pub(crate) fn is_scoped_task(base: usize, task: usize) -> bool {
    if !is_active_for_exec_fast() || base == 0 {
        return false;
    }
    classify_task_producer(base, task)
        .is_some_and(|(_kind, pid, _ow)| loan_mode_for_phase(pid) == LoanMode::Scoped)
}

#[inline]
pub(crate) fn begin_scoped_task(base: usize, task: usize, gctx: usize) -> Option<ScopedTaskToken> {
    let (kind, pid, ow) = classify_task_producer(base, task)?;
    if loan_mode_for_phase(pid) != LoanMode::Scoped {
        return None;
    }
    TLS_SCOPED_TASK.with(|c| {
        c.set(Some(ScopedTaskCtx {
            task,
            gctx,
            order_word: ow,
            kind,
            phase_id: pid,
            active_loan: None,
            scope_ran: false,
        }));
    });
    Some(ScopedTaskToken {
        task,
        phase_id: pid,
    })
}

/// Clears the task token after `exec` and reports whether its order was finalized by a loan.
pub(crate) fn finish_scoped_task(tok: ScopedTaskToken) -> bool {
    let Some(ctx) = TLS_SCOPED_TASK.with(|cell| {
        let ctx = cell.get()?;
        if ctx.task != tok.task || ctx.phase_id != tok.phase_id {
            return None;
        }
        cell.take()
    }) else {
        return false;
    };
    if let Some(loan) = ctx.active_loan {
        // Guard cleanup if dispatch exits without reaching the worker epilogue.
        end_scoped_loan(BASE.load(Acquire), loan);
    }
    if !ctx.scope_ran {
        SCOPE_SKIPPED.fetch_add(1, Relaxed);
        PHASE_STATS[phase_stat_idx(ctx.phase_id)]
            .scope_skipped
            .fetch_add(1, Relaxed);
    }
    ctx.scope_ran
}

fn end_scoped_loan(base: usize, loan: ActiveLoan) {
    if base != 0 {
        unsafe { retail_scoped_end(base, loan.async_ctx, loan.gctx) };
    }
    release_loan_slot_only(loan);
    SCOPE_ENDS.fetch_add(1, Relaxed);
}

// Detach the matching worker's loan before invoking EXE callbacks. Keep scope_ran
// set so the caller does not complete the same order again as an empty task.
fn take_scoped_loan_at_graphics_end(gctx: usize) -> Option<ActiveLoan> {
    TLS_SCOPED_TASK.with(|cell| {
        let mut ctx = cell.get()?;
        if ctx.gctx != gctx {
            return None;
        }
        let loan = ctx.active_loan.take()?;
        cell.set(Some(ctx));
        Some(loan)
    })
}

/// `0x43C4601` follows phase dispatch and precedes the graphics close and dependency release.
extern "system" fn hook_scoped_graphics_end(gctx: usize, flags: u32) -> usize {
    let base = BASE.load(Acquire);
    if let Some(loan) = take_scoped_loan_at_graphics_end(gctx) {
        end_scoped_loan(base, loan);
    }
    let graphics_end: extern "system" fn(usize, u32) -> usize =
        unsafe { std::mem::transmute(base + GFX_END_FN_RVA) };
    graphics_end(gctx, flags)
}

#[inline]
fn release_loan_slot_only(loan: ActiveLoan) {
    let released = POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .release_with_origin(loan.slot, loan.async_ctx, loan.is_pop_reservation);
    if !released {
        tracing::warn!(
            "async_lend: failed to release scoped slot={} ctx={:#x}",
            loan.slot,
            loan.async_ctx
        );
    }
    signal_if_waiters();
}

fn scoped_begin_if_matches(expected_phase_a: u32, expected_phase_b: u32) -> bool {
    let base = BASE.load(Acquire);
    if base == 0 || !is_armed() {
        return false;
    }
    let Some(mut ctx) = TLS_SCOPED_TASK.with(|c| c.get()) else {
        return false;
    };
    if ctx.phase_id != expected_phase_a && ctx.phase_id != expected_phase_b {
        return false;
    }
    let ok = scoped_begin_with(&mut ctx, |s| {
        let mut loan = acquire_scoped_blocking(s.task, s.order_word, s.kind, s.phase_id)?;
        loan.gctx = s.gctx;
        unsafe { retail_scoped_begin(base, loan.async_ctx, loan.gctx, loan.task) };
        Some(loan)
    });
    TLS_SCOPED_TASK.with(|c| c.set(Some(ctx)));
    ok
}

/// `P0B` begin call-site replacement: `0x1258B6C -> call 0x3C9760(arg)`.
extern "system" fn hook_p0b_scope_begin(arg: u32) {
    let _ = scoped_begin_if_matches(PHASE_P0B, PHASE_P0B);
    let base = BASE.load(Acquire);
    let orig: extern "system" fn(u32) = unsafe { std::mem::transmute(base + P0B_BEGIN_FN_RVA) };
    orig(arg);
}

/// `P24` begin call-site replacement: `0xD3ADA7 -> call 0x1025A0()`.
extern "system" fn hook_p24_scope_begin() {
    let _ = scoped_begin_if_matches(PHASE_P24, PHASE_P24);
    let base = BASE.load(Acquire);
    let orig: extern "system" fn() = unsafe { std::mem::transmute(base + P24_BEGIN_FN_RVA) };
    orig();
}

/// `P0E` wrapper call-site replacement: `0x1305214 -> call 0x2623540()`.
extern "system" fn hook_p0e_scope_wrap() {
    let _ = scoped_begin_if_matches(PHASE_P0E, PHASE_P0E);
    let base = BASE.load(Acquire);
    let orig: extern "system" fn() = unsafe { std::mem::transmute(base + P0E_WRAP_FN_RVA) };
    orig();
}

fn scoped_call_sites(mask: u32) -> impl Iterator<Item = (u32, [u8; 5], *const ())> {
    [
        (SCOPED_KINDS, GFX_END_CALL_RVA, GFX_END_CALL_OLD, hook_scoped_graphics_end as *const ()),
        (KIND_400 | KIND_4000, P0B_BEGIN_CALL_RVA, P0B_BEGIN_CALL_OLD, hook_p0b_scope_begin as *const ()),
        (KIND_4000, P24_BEGIN_CALL_RVA, P24_BEGIN_CALL_OLD, hook_p24_scope_begin as *const ()),
        (KIND_400, P0E_WRAP_CALL_RVA, P0E_WRAP_CALL_OLD, hook_p0e_scope_wrap as *const ()),
    ]
    .into_iter()
    .filter_map(move |(kinds, rva, old, hook)| ((mask & kinds) != 0).then_some((rva, old, hook)))
}

/// `P4E` / `P25` mode-check hook at `0x16F1F86` (replaces `cmp byte [0x840D8B2], 1`).
/// Returns the mode byte in `al`; the trampoline executes `cmp al, 1` before returning
/// to `jne 0x16F2156`. When `[0x840D8B2] == 1` and armed, blocks until a context is
/// acquired (zero fallback). The worker epilogue ends it before closing graphics.
extern "system" fn hook_p4e_scope_enter() -> u8 {
    let base = BASE.load(Acquire);
    if base == 0 {
        return 0;
    }
    let mode = unsafe { ((base + KIND40_MODE_BYTE_RVA) as *const u8).read_volatile() };
    if mode != 1 {
        return mode;
    }
    if !is_armed() {
        return 0;
    }
    if scoped_begin_if_matches(PHASE_P4E, PHASE_P25) {
        1
    } else {
        0
    }
}

/// Builds the 23-byte `call_stub` trampoline for `0x16F1F86`:
/// `sub rsp, 0x28; mov rax, hook; call rax; add rsp, 0x28; cmp al, 1; ret`.
/// All volatile GPRs/XMMs are dead at `0x16F1F86` on both `jne` and fallthrough arms.
#[inline]
fn build_p4e_cmp_stub(hook_addr: usize) -> [u8; 23] {
    let mut stub = [0u8; 23];
    stub[0..4].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    stub[4..6].copy_from_slice(&[0x48, 0xB8]);
    stub[6..14].copy_from_slice(&(hook_addr as u64).to_le_bytes());
    stub[14..16].copy_from_slice(&[0xFF, 0xD0]);
    stub[16..20].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
    stub[20..22].copy_from_slice(&[0x3C, 0x01]);
    stub[22] = 0xC3;
    stub
}

/// Validates and installs both the native 256-slot order ring and all Stage 1
/// `LARP_ASYNC_LEND=0x40` patches as one rollback-safe transaction.
/// Returns `Err` only if patch rollback verification fails
/// so startup aborts rather than continuing with corrupted code bytes.
///
/// # Safety
/// Must be called after `baked_v2::initialize` and before any title thread starts.
pub(crate) unsafe fn install(image: &larp_loader::LoadedImage, rva_hash: &str) -> anyhow::Result<()> {
    let (mask, warn) = requested_mask();
    if let Some(msg) = warn {
        tracing::warn!("{msg}");
    }
    if mask == 0 {
        return Ok(());
    }
    if rva_hash != RETAIL_RVA_HASH {
        tracing::warn!("async_lend: unsupported build hash; staying OFF");
        return Ok(());
    }

    // Gate BEFORE any patch or write: require 8 configured workers AND the relocated moved table.
    let configured_workers = crate::subrender::LPT_THREADS.load(Acquire);
    if configured_workers != EXPECTED_WORKERS {
        tracing::warn!(
            "async_lend: need {EXPECTED_WORKERS} configured workers, found {configured_workers}; staying OFF without patching"
        );
        return Ok(());
    }
    if crate::subrender::moved_table_addr(SCHED_WORKERS_RVA).is_none() {
        tracing::warn!(
            "async_lend: relocated worker table for {SCHED_WORKERS_RVA:#x} absent; staying OFF without patching"
        );
        return Ok(());
    }

    // 1. Validate every `async_lend` target byte sequence before patching anything.
    let checks: [(&str, u32, &[u8]); 8] = [
        ("async_pred_entry", ASYNC_PRED_RVA, &ASYNC_PRED_OLD),
        ("kind40_call", KIND40_CALL_RVA, &KIND40_CALL_OLD),
        ("inline_phase_call", INLINE_PHASE_CALL_RVA, &INLINE_PHASE_CALL_OLD),
        ("consumer_d940_call", CONSUMER_D940_CALL_RVA, &CONSUMER_D940_CALL_OLD),
        ("router_poll", ROUTER_POLL_CHECK_RVA, &ROUTER_POLL_OLD),
        ("router_wait", ROUTER_WAIT_CHECK_RVA, &ROUTER_WAIT_OLD),
        ("light_p78_consumer", LIGHT_P78_CONSUMER_RVA, &LIGHT_P78_CONSUMER_OLD),
        ("mgr_destroy_call", MGR_DESTROY_CALL_RVA, &MGR_DESTROY_CALL_OLD),
    ];
    for (name, rva, expected) in checks {
        let ok = match expected.len() {
            5 => crate::run::read_baked_code::<5>(image, ".text", rva)
                .is_some_and(|b| &b[..] == expected),
            8 => crate::run::read_baked_code::<8>(image, ".text", rva)
                .is_some_and(|b| &b[..] == expected),
            _ => false,
        };
        if !ok {
            tracing::warn!("async_lend: {name} at title+{rva:#x} bytes mismatch; failing closed OFF");
            INVALID_TAGS.fetch_add(1, Relaxed);
            STATE.store(PoolState::FailedClosed as u8, Release);
            return Ok(());
        }
    }
    for (name, rva, expected) in PRED_GETTER_XREFS {
        if !crate::run::read_baked_code::<5>(image, ".text", rva).is_some_and(|b| b == expected) {
            tracing::warn!("async_lend: {name} at title+{rva:#x} bytes mismatch; failing closed OFF");
            INVALID_TAGS.fetch_add(1, Relaxed);
            STATE.store(PoolState::FailedClosed as u8, Release);
            return Ok(());
        }
    }
    if (mask & KIND_02) != 0 {
        if !crate::run::read_baked_code::<18>(image, ".text", K2_GETTER_RVA)
            .is_some_and(|b| b == K2_PREREQ_OLD)
        {
            tracing::warn!("async_lend: k2 prereq at title+{K2_GETTER_RVA:#x} bytes mismatch; failing closed OFF");
            INVALID_TAGS.fetch_add(1, Relaxed);
            STATE.store(PoolState::FailedClosed as u8, Release);
            return Ok(());
        }
        for (name, rva, expected) in K2_MARKER_SITES.iter().chain(K2_LOCAL_FALLBACK_SITES.iter()) {
            if !crate::run::read_baked_code::<5>(image, ".text", *rva)
                .is_some_and(|b| b == *expected)
            {
                tracing::warn!("async_lend: {name} at title+{rva:#x} bytes mismatch; failing closed OFF");
                INVALID_TAGS.fetch_add(1, Relaxed);
                STATE.store(PoolState::FailedClosed as u8, Release);
                return Ok(());
            }
        }
    }
    // Validate scoped seam bytes and KIND_04 latch setter bytes before patching anything.
    for (rva, old, _) in scoped_call_sites(mask) {
        if !crate::run::read_baked_code::<5>(image, ".text", rva).is_some_and(|b| b == old) {
            tracing::warn!("async_lend: scoped seam at title+{rva:#x} bytes mismatch; failing closed OFF");
            INVALID_TAGS.fetch_add(1, Relaxed);
            STATE.store(PoolState::FailedClosed as u8, Release);
            return Ok(());
        }
    }
    if (mask & KIND_04) != 0 {
        if !crate::run::read_baked_code::<5>(image, ".text", KIND04_LATCH_CALL_RVA)
            .is_some_and(|b| b == KIND04_LATCH_CALL_OLD)
            || !crate::run::read_baked_code::<6>(image, ".text", KIND04_LATCH_MOV_RVA)
                .is_some_and(|b| b == KIND04_LATCH_MOV_OLD)
        {
            tracing::warn!("async_lend: k4 latch setter at title+{KIND04_LATCH_CALL_RVA:#x} bytes mismatch; failing closed OFF");
            INVALID_TAGS.fetch_add(1, Relaxed);
            STATE.store(PoolState::FailedClosed as u8, Release);
            return Ok(());
        }
        for (name, rva, expected) in &K4_X_READY_SITES {
            if !crate::run::read_baked_code::<5>(image, ".text", *rva)
                .is_some_and(|b| b == *expected)
            {
                tracing::warn!("async_lend: {name} at title+{rva:#x} bytes mismatch; failing closed OFF");
                INVALID_TAGS.fetch_add(1, Relaxed);
                STATE.store(PoolState::FailedClosed as u8, Release);
                return Ok(());
            }
        }
        if !crate::run::read_baked_code::<5>(image, ".text", K4_LOCAL_FB_CALL_RVA)
            .is_some_and(|b| b == K4_LOCAL_FB_CALL_OLD)
        {
            tracing::warn!("async_lend: k4 local fallback at title+{K4_LOCAL_FB_CALL_RVA:#x} bytes mismatch; failing closed OFF");
            INVALID_TAGS.fetch_add(1, Relaxed);
            STATE.store(PoolState::FailedClosed as u8, Release);
            return Ok(());
        }
        if !crate::run::read_baked_code::<5>(image, ".text", K4_RAY_RETURN_WAIT_CALL_RVA)
            .is_some_and(|b| b == K4_RAY_RETURN_WAIT_CALL_OLD)
        {
            tracing::warn!("async_lend: k4 ray return at title+{K4_RAY_RETURN_WAIT_CALL_RVA:#x} bytes mismatch; failing closed OFF");
            INVALID_TAGS.fetch_add(1, Relaxed);
            STATE.store(PoolState::FailedClosed as u8, Release);
            return Ok(());
        }
    }
    if let Some((rva, old, _)) = k4_graphics_ray_input_release_patch(mask)
        && !crate::run::read_baked_code::<5>(image, ".text", rva).is_some_and(|b| b == old)
    {
        tracing::warn!("async_lend: k4 ray input release at title+{rva:#x} bytes mismatch; failing closed OFF");
        INVALID_TAGS.fetch_add(1, Relaxed);
        STATE.store(PoolState::FailedClosed as u8, Release);
        return Ok(());
    }
    if (mask & KIND_40) != 0
        && !crate::run::read_baked_code::<7>(image, ".text", P4E_CMP_RVA)
            .is_some_and(|b| b == P4E_CMP_OLD)
    {
        tracing::warn!("async_lend: p4e cmp at title+{P4E_CMP_RVA:#x} bytes mismatch; failing closed OFF");
        INVALID_TAGS.fetch_add(1, Relaxed);
        STATE.store(PoolState::FailedClosed as u8, Release);
        return Ok(());
    }
    P78_CONSUMER_VERIFIED.store(true, Release);

    // 2. Install the native 256-slot order ring first inside the shared rollback list.
    let mut saved: Vec<SavedPatch> = Vec::with_capacity(44);
    if let Err(reason) = unsafe { async_order_ring::install(image, &mut saved) } {
        if reason.contains("ROLLBACK_VERIFY_FAILED") {
            anyhow::bail!("async_lend: order ring rollback verification failed: {reason}");
        }
        tracing::warn!("async_lend: order ring install failed ({reason}); failing closed OFF");
        INVALID_TAGS.fetch_add(1, Relaxed);
        STATE.store(PoolState::FailedClosed as u8, Release);
        return Ok(());
    }

    // 3. Create process-lifetime auto-reset return event.
    let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
    if ev.is_null() {
        tracing::warn!("async_lend: CreateEventW failed; rolling back and failing closed OFF");
        if let Err(rb_err) = unsafe { async_order_ring::rollback(&mut saved) } {
            anyhow::bail!("async_lend: rollback failed after CreateEventW error: {rb_err}");
        }
        STATE.store(PoolState::FailedClosed as u8, Release);
        return Ok(());
    }

    let base = image.base();
    BASE.store(base, Release);
    WAIT_CH.event.store(ev as usize, Release);

    // 4. Apply all `async_lend` patches atomically; roll back everything (incl. order ring) on error.
    let patched = unsafe {
        larp_loader::call_site(
            base + KIND40_CALL_RVA as usize,
            &KIND40_CALL_OLD,
            hook_kind_40_enabled as *const () as usize,
        )
        .inspect(|()| {
            saved.push(SavedPatch {
                addr: base + KIND40_CALL_RVA as usize,
                orig: KIND40_CALL_OLD.to_vec(),
            });
        })
        .and_then(|()| {
            larp_loader::patch(
                base + ROUTER_POLL_CHECK_RVA as usize,
                &ROUTER_POLL_OLD,
                &ROUTER_POLL_NEW,
            )
            .inspect(|()| {
                saved.push(SavedPatch {
                    addr: base + ROUTER_POLL_CHECK_RVA as usize,
                    orig: ROUTER_POLL_OLD.to_vec(),
                });
            })
        })
        .and_then(|()| {
            larp_loader::patch(
                base + ROUTER_WAIT_CHECK_RVA as usize,
                &ROUTER_WAIT_OLD,
                &ROUTER_WAIT_NEW,
            )
            .inspect(|()| {
                saved.push(SavedPatch {
                    addr: base + ROUTER_WAIT_CHECK_RVA as usize,
                    orig: ROUTER_WAIT_OLD.to_vec(),
                });
            })
        })
        .and_then(|()| {
            larp_loader::call_site(
                base + INLINE_PHASE_CALL_RVA as usize,
                &INLINE_PHASE_CALL_OLD,
                hook_inline_phase_call as *const () as usize,
            )
            .inspect(|()| {
                saved.push(SavedPatch {
                    addr: base + INLINE_PHASE_CALL_RVA as usize,
                    orig: INLINE_PHASE_CALL_OLD.to_vec(),
                });
            })
        })
        .and_then(|()| {
            larp_loader::call_site(
                base + CONSUMER_D940_CALL_RVA as usize,
                &CONSUMER_D940_CALL_OLD,
                hook_consumer_d940_guard as *const () as usize,
            )
            .inspect(|()| {
                saved.push(SavedPatch {
                    addr: base + CONSUMER_D940_CALL_RVA as usize,
                    orig: CONSUMER_D940_CALL_OLD.to_vec(),
                });
            })
        })
        .and_then(|()| {
            larp_loader::call_site(
                base + MGR_DESTROY_CALL_RVA as usize,
                &MGR_DESTROY_CALL_OLD,
                hook_mgr_destroy as *const () as usize,
            )
            .inspect(|()| {
                saved.push(SavedPatch {
                    addr: base + MGR_DESTROY_CALL_RVA as usize,
                    orig: MGR_DESTROY_CALL_OLD.to_vec(),
                });
            })
        })
        .and_then(|()| {
            larp_loader::replace(
                base + ASYNC_PRED_RVA as usize,
                &ASYNC_PRED_OLD,
                hook_async_kind_enabled as *const () as usize,
            )
            .inspect(|()| {
                saved.push(SavedPatch {
                    addr: base + ASYNC_PRED_RVA as usize,
                    orig: ASYNC_PRED_OLD.to_vec(),
                });
            })
        })
        .and_then(|()| {
            if (mask & KIND_02) != 0 {
                for &(_, rva, ref old) in &K2_LOCAL_FALLBACK_SITES {
                    larp_loader::call_site(
                        base + rva as usize,
                        old,
                        hook_kind_2_local_fallback as *const () as usize,
                    )?;
                    saved.push(SavedPatch {
                        addr: base + rva as usize,
                        orig: old.to_vec(),
                    });
                }
            }
            if (mask & KIND_04) != 0 {
                for &(_, rva, ref old) in &K4_X_READY_SITES {
                    larp_loader::call_site(
                        base + rva as usize,
                        old,
                        hook_kind_4_x_ready as *const () as usize,
                    )?;
                    saved.push(SavedPatch {
                        addr: base + rva as usize,
                        orig: old.to_vec(),
                    });
                }
                larp_loader::call_site(
                    base + K4_LOCAL_FB_CALL_RVA as usize,
                    &K4_LOCAL_FB_CALL_OLD,
                    hook_kind_4_local_fallback as *const () as usize,
                )?;
                saved.push(SavedPatch {
                    addr: base + K4_LOCAL_FB_CALL_RVA as usize,
                    orig: K4_LOCAL_FB_CALL_OLD.to_vec(),
                });
                larp_loader::call_site(
                    base + K4_RAY_RETURN_WAIT_CALL_RVA as usize,
                    &K4_RAY_RETURN_WAIT_CALL_OLD,
                    hook_kind_4_ray_return as *const () as usize,
                )?;
                saved.push(SavedPatch {
                    addr: base + K4_RAY_RETURN_WAIT_CALL_RVA as usize,
                    orig: K4_RAY_RETURN_WAIT_CALL_OLD.to_vec(),
                });
            }
            if let Some((rva, old, new)) = k4_graphics_ray_input_release_patch(mask) {
                let addr = base + rva as usize;
                larp_loader::patch(addr, &old, &new)?;
                saved.push(SavedPatch { addr, orig: old.to_vec() });
            }
            for (rva, old, hook) in scoped_call_sites(mask) {
                let addr = base + rva as usize;
                larp_loader::call_site(addr, &old, hook as usize)?;
                saved.push(SavedPatch { addr, orig: old.to_vec() });
            }
            if (mask & KIND_40) != 0 {
                let stub = build_p4e_cmp_stub(hook_p4e_scope_enter as *const () as usize);
                larp_loader::call_stub(base + P4E_CMP_RVA as usize, &P4E_CMP_OLD, &stub)?;
                saved.push(SavedPatch {
                    addr: base + P4E_CMP_RVA as usize,
                    orig: P4E_CMP_OLD.to_vec(),
                });
            }
            Ok(())
        })
    };

    if let Err(err) = patched {
        tracing::warn!("async_lend: patch failed ({err}); rolling back all patches and closing event");
        let rb_res = unsafe { async_order_ring::rollback(&mut saved) };
        WAIT_CH.event.store(0, Release);
        unsafe { CloseHandle(ev) };
        BASE.store(0, Release);
        ENABLED_MASK.store(0, Release);
        STATE.store(PoolState::FailedClosed as u8, Release);
        if let Err(rb_err) = rb_res {
            anyhow::bail!("async_lend: patch failed ({err}) and rollback verification failed: {rb_err}");
        }
        return Ok(());
    }

    ROUTERS_VERIFIED.store(true, Release);
    ENABLED_MASK.store(mask, Release);
    STATE.store(PoolState::WaitingForWorkers as u8, Release);
    tracing::info!(
        "async_lend: installed producer-only mask={mask:#x} + 256-slot order ring (0x522DDA0 pred, 0x325EDD8, 0x43C3F6E, 0x3375E31 guard, 0x248B602 mgr-destroy, 0x4DAD00A/0x4FB0A5D tags 8..=10, 0x15B4E46 D938 intact, k2_fb={}, k4_x={}, k4_fb={}, k4_gfx_release={}, k4_ray_return={})",
        if (mask & KIND_02) != 0 { K2_LOCAL_FALLBACK_SITES.len() } else { 0 },
        if (mask & KIND_04) != 0 { K4_X_READY_SITES.len() } else { 0 },
        if (mask & KIND_04) != 0 { 1 } else { 0 },
        u8::from(k4_graphics_ray_input_release_patch(mask).is_some()),
        u8::from((mask & KIND_04) != 0),
    );
    Ok(())
}

/// Arms the 3-context async pool once per renderer generation after the relocated
/// 8 graphics contexts exist.
pub(crate) fn ensure_armed_at_scheduler(base: usize) {
    if STATE.load(Acquire) != PoolState::WaitingForWorkers as u8 || base == 0 {
        return;
    }
    if ARMING.compare_exchange(false, true, AcqRel, Acquire).is_err() {
        return;
    }
    struct ArmingGuard;
    impl Drop for ArmingGuard {
        fn drop(&mut self) {
            ARMING.store(false, Release);
            signal_if_waiters();
        }
    }
    let _arming_guard = ArmingGuard;
    if STATE.load(Acquire) != PoolState::WaitingForWorkers as u8 {
        return;
    }
    match unsafe { scheduler_ready_to_arm(base) } {
        Ok(true) => {}
        Ok(false) => return,
        Err(reason) => {
            tracing::warn!("async_lend: {reason}; failing closed OFF");
            fail_closed(base);
            return;
        }
    }
    if !ROUTERS_VERIFIED.load(Acquire)
        || !P78_CONSUMER_VERIFIED.load(Acquire)
        || !async_order_ring::is_installed()
    {
        fail_closed(base);
        return;
    }

    let Some(workers_base) = crate::subrender::moved_table_addr(SCHED_WORKERS_RVA) else {
        tracing::warn!(
            "async_lend: relocated worker table for {SCHED_WORKERS_RVA:#x} absent; failing closed OFF"
        );
        fail_closed(base);
        return;
    };
    let mgr = unsafe { ((base + async_order_ring::ASYNC_MGR_RVA) as *const usize).read_volatile() };
    if mgr == 0 {
        return;
    }

    let mut gfx_ctxs = [0usize; 8];
    let mut gfx_slots = [0u32; 8];
    for i in 0..8 {
        let gctx = unsafe {
            ((workers_base + i * SCHED_WORKER_STRIDE + WORKER_GCTX_OFF) as *const usize)
                .read_volatile()
        };
        if gctx == 0 || gfx_ctxs[..i].contains(&gctx) {
            tracing::warn!(
                "async_lend: invalid/duplicate graphics context at worker {i} (workers_base={workers_base:#x}, gctx={gctx:#x}); failing closed OFF"
            );
            fail_closed(base);
            return;
        }
        gfx_ctxs[i] = gctx;
        gfx_slots[i] = unsafe { ((gctx + CTX_SLOT_OFF) as *const u32).read_volatile() };
    }

    let free_mask = unsafe { ((base + RESOURCE_SLOT_MASK_RVA) as *const u16).read_volatile() };
    if free_mask.count_ones() < POOL_SIZE as u32 {
        tracing::warn!(
            "async_lend: need {POOL_SIZE} free slots in 0x75E7EB8, mask={free_mask:#x}; failing closed OFF"
        );
        fail_closed(base);
        return;
    }

    let prev_tag_mask = unsafe { ((base + ASYNC_TAG_MASK_RVA) as *const u8).read_volatile() };
    unsafe { ((base + ASYNC_TAG_MASK_RVA) as *mut u8).write_volatile(ASYNC_TAGS_8_9_10_MASK) };

    let ctor: extern "system" fn(*const AsyncCtxDesc) -> usize =
        unsafe { std::mem::transmute(base + ASYNC_CTX_CTOR_RVA) };

    let mut async_ctxs = [0usize; POOL_SIZE];
    let mut async_info = [(0usize, 0u32, 0u8); POOL_SIZE];
    let mut created = 0usize;
    for i in 0..POOL_SIZE {
        let desc = AsyncCtxDesc {
            flag: 0,
            _pad: [0; 3],
            size: 0x10_0000,
            gctx: gfx_ctxs[i],
        };
        let actx = ctor(&desc);
        if actx == 0 {
            tracing::warn!(
                "async_lend: async ctor returned null for pool slot {i}; destroying {created} created contexts in reverse"
            );
            unsafe { cleanup_created_contexts(&async_ctxs, created, base, prev_tag_mask) };
            fail_closed(base);
            return;
        }
        async_ctxs[i] = actx;
        created += 1;
        let slot = unsafe { ((actx + CTX_SLOT_OFF) as *const u32).read_volatile() };
        let queue_kind = unsafe { ((actx + CTX_QUEUE_KIND_OFF) as *const u8).read_volatile() };
        let tag = unsafe { ((actx + CTX_QUEUE_TAG_OFF) as *const u8).read_volatile() };
        if queue_kind == 3 {
            tracing::warn!(
                "async_lend: pool slot {i} ctx={actx:#x} has unsupported queue_kind=3; destroying {created} created contexts in reverse"
            );
            unsafe { cleanup_created_contexts(&async_ctxs, created, base, prev_tag_mask) };
            fail_closed(base);
            return;
        }
        unsafe { clear_partners(actx, gfx_ctxs[i]) };
        async_info[i] = (actx, slot, tag);
    }

    if !validate_pool_ids(&gfx_slots, &async_info) {
        tracing::warn!(
            "async_lend: pool ID validation failed gfx_slots={gfx_slots:?} async={async_info:x?}; destroying {created} created contexts in reverse"
        );
        unsafe { cleanup_created_contexts(&async_ctxs, created, base, prev_tag_mask) };
        fail_closed(base);
        return;
    }

    PREV_TAG_MASK.store(prev_tag_mask, Release);
    ARMED_MGR.store(mgr, Release);
    for i in 0..POOL_SIZE {
        POOL_CTX_FAST[i].store(async_ctxs[i], Release);
    }
    POOL.lock().unwrap_or_else(|e| e.into_inner()).arm(async_ctxs);
    let mask = ENABLED_MASK.load(Relaxed);
    if (mask & KIND_40) != 0 {
        unsafe { ((base + KIND40_MODE_BYTE_RVA) as *mut u8).write_volatile(1) };
    }
    if (mask & KIND_01) != 0 {
        let prev_cap = unsafe { ((base + KIND01_CAP_BYTE_RVA) as *const u8).read_volatile() };
        PREV_KIND01_CAP_BYTE.store(prev_cap, Release);
        unsafe { ((base + KIND01_CAP_BYTE_RVA) as *mut u8).write_volatile(1) };
    }
    if (mask & KIND_04) != 0 {
        let prev_k04 = unsafe { ((base + KIND04_MODE_BYTE_RVA) as *const u8).read_volatile() };
        PREV_KIND04_MODE_BYTE.store(prev_k04, Release);
        unsafe { ((base + KIND04_MODE_BYTE_RVA) as *mut u8).write_volatile(1) };
        KIND04_LATCH_SEEDED.store(true, Release);
    }
    let k1800_seeded = unsafe {
        seed_kind1800_latches(base, mask, KIND1800_LATCH_CALLED_EARLY.load(Acquire))
    };
    if (mask & KIND_4000) != 0 && KIND4000_LATCH_CALLED_EARLY.load(Acquire) {
        unsafe {
            let p = (base + KIND4000_MODE_BYTE_RVA) as *mut u8;
            if p.read_volatile() == 2 {
                p.write_volatile(3);
            }
        }
    }
    STATE.store(PoolState::Armed as u8, Release);
    tracing::info!(
        "async_lend: ARMED producer-only 3-context pool (mgr={mgr:#x}, workers_base={workers_base:#x}, gfx_slots={gfx_slots:?}, actxs=[{:#x},{:#x},{:#x}], slots=[{},{},{}], tags=[{},{},{}], early_k4={}, k4_seeded={}, early_k40={}, early_k1800={}, k1800_seeded={}, early_k4000={}, prev_tag_mask={prev_tag_mask:#x})",
        async_info[0].0,
        async_info[1].0,
        async_info[2].0,
        async_info[0].1,
        async_info[1].1,
        async_info[2].1,
        async_info[0].2,
        async_info[1].2,
        async_info[2].2,
        KIND04_LATCH_CALLED_EARLY.load(Acquire),
        KIND04_LATCH_SEEDED.load(Acquire),
        MODE_LATCH_CALLED_EARLY.load(Acquire),
        KIND1800_LATCH_CALLED_EARLY.load(Acquire),
        k1800_seeded,
        KIND4000_LATCH_CALLED_EARLY.load(Acquire),
    );
}

fn fail_closed(base: usize) {
    K4_FRAME_ACTIVE.store(false, Release);
    INVALID_TAGS.fetch_add(1, Relaxed);
    let owned = POOL.lock().unwrap_or_else(|e| e.into_inner()).pool_owned;
    if owned {
        close_admission_preserve_mode_in(&STATE, &MODE_DISABLE_PENDING, &POOL, &WAIT_CH);
        return;
    }
    for slot in &POOL_CTX_FAST {
        slot.store(0, Release);
    }
    unsafe { clear_mode_latches(base) };
    STATE.store(PoolState::FailedClosed as u8, Release);
}

/// Captures original `order_word` submission order of eligible producer tasks in the
/// current non-null wave segment (stack buffer — zero heap allocations under `queue_mutex`).
pub(crate) fn record_wave_order(base: usize, read_idx: usize, bounded: usize) {
    if !is_armed() {
        return;
    }
    let ring = (base + RING_BASE_RVA) as *const usize;
    let mut buf = [PendingEntry { task: 0, order_word: 0 }; 128];
    let mut len = 0usize;
    for j in 0..bounded.min(128) {
        let ptr = unsafe { ring.add((read_idx + 1 + j) & 127).read() };
        if ptr == 0 {
            break;
        }
        if let Some((_kind, pid, order_word)) = classify_task_producer(base, ptr) {
            match pid {
                PHASE_P4E => {
                    P4E_COUNT.fetch_add(1, Relaxed);
                }
                PHASE_P25 => {
                    P25_COUNT.fetch_add(1, Relaxed);
                }
                _ => {}
            }
            if loan_mode_for_phase(pid) == LoanMode::WholeTask {
                buf[len] = PendingEntry {
                    task: ptr,
                    order_word,
                };
                len += 1;
            }
        }
    }
    if len > 0 {
        let oldest = async_order_ring::stats().oldest_unretired;
        POOL.lock()
            .unwrap_or_else(|e| e.into_inner())
            .merge_wave_order(&buf[..len], oldest);
    }
}

/// Called from `lpt_worker_lock_and_pick` (`0x43C42AC`) while holding `queue_mutex`.
/// Reserves a loan for an eligible producer (`P4E`/`P25`, `0x93CD10`) WITHOUT reading
/// `TLS+0x12A8` or binding partner pointers yet; partner binding uses the actual `exec`
/// `gctx` argument right before retail `0x43C4370`.
/// Returns `PopOutcome` so hoist credits are committed only after final task selection.
pub(crate) fn ensure_loan_for_head_pop(base: usize, mutex: usize) -> PopOutcome {
    // Roll back any stale loan left in TLS from a prior pop that hit dependency requeue.
    if let Some(stale) = take_tls_loan() {
        rollback_loan_for_requeue(stale);
    }
    if !is_armed() {
        return PopOutcome::KeptHead;
    }
    let lock_fn: extern "system" fn(usize) -> usize =
        unsafe { std::mem::transmute(base + QUEUE_LOCK_RVA) };
    let unlock_fn: extern "system" fn(usize) =
        unsafe { std::mem::transmute(base + QUEUE_UNLOCK_RVA) };

    let mut waited = false;
    let mut denied_this_pop = false;
    loop {
        let (count, read_idx) = unsafe {
            (
                ((base + RING_COUNT_RVA) as *const u32).read_volatile() as usize,
                ((base + RING_READ_RVA) as *const u32).read_volatile() as usize,
            )
        };
        if count == 0 {
            return if waited { PopOutcome::EmptyOrNull } else { PopOutcome::KeptHead };
        }
        let ring = (base + RING_BASE_RVA) as *mut usize;
        let slot0 = (read_idx + 1) & 127;
        let head_ptr = unsafe { ring.add(slot0).read() };
        if head_ptr == 0 {
            return if waited { PopOutcome::EmptyOrNull } else { PopOutcome::KeptHead };
        }

        // Snapshot non-null segment once so FIFO mode (where deferred wakes may be off)
        // still records eligible producers in original `order_word` order.
        let mut seg = [0usize; 128];
        let mut seg_len = 0usize;
        let mut prod_buf = [PendingEntry { task: 0, order_word: 0 }; 128];
        let mut prod_len = 0usize;
        let bounded = count.min(128);
        for j in 0..bounded {
            let ptr = unsafe { ring.add((read_idx + 1 + j) & 127).read() };
            if ptr == 0 {
                break;
            }
            seg[seg_len] = ptr;
            seg_len += 1;
            if let Some((_, pid, ow)) = classify_task_producer(base, ptr)
                && loan_mode_for_phase(pid) == LoanMode::WholeTask
            {
                prod_buf[prod_len] = PendingEntry { task: ptr, order_word: ow };
                prod_len += 1;
            }
        }
        if prod_len > 0 {
            let oldest_merge = async_order_ring::stats().oldest_unretired;
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if !pool.admission_open {
                return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
            }
            pool.merge_wave_order(&prod_buf[..prod_len], oldest_merge);
        }

        let Some((head_kind, head_pid, order_word)) = classify_task_producer(base, head_ptr) else {
            return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
        };
        // Scoped tasks never reserve, reorder, or park at pop.
        if loan_mode_for_phase(head_pid) == LoanMode::Scoped {
            return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
        }
        if !crate::subrender::is_task_ready_for_lend(head_ptr, base) {
            return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
        }

        // Capture wait sequence BEFORE checking the pool predicate to prevent missed wakes.
        let seen_seq = WAIT_CH.seq_load_seqcst();
        let oldest = async_order_ring::stats().oldest_unretired;
        let (acquired, admission_open, in_use, oldest_entry, free) = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let acq = pool.try_acquire_for_pop_counted(head_ptr, order_word, oldest, !denied_this_pop);
            (
                acq,
                pool.admission_open,
                pool.in_use_count(),
                pool.oldest_unlanded(),
                pool.free_count(),
            )
        };
        if let Some((slot, async_ctx)) = acquired {
            record_kind_loan(head_kind, head_pid);
            TLS_ACTIVE_LOAN.with(|c| {
                c.set(Some(ActiveLoan {
                    slot,
                    async_ctx,
                    gctx: 0,
                    task: head_ptr,
                    order_word,
                    is_pop_reservation: true,
                }))
            });
            return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
        }
        if !admission_open {
            return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
        }

        // Loan denied for head producer: consider the oldest ready producer (if within window
        // and a slot is free) before falling back to the first ready graphics-only task.
        let can_promote_oldest = free > 0
            && oldest_entry.is_some_and(|e| {
                e.task != head_ptr
                    && e.order_word.wrapping_sub(oldest) < (async_order_ring::RING_SLOTS as u32)
            });
        let is_blocking_producer = |ptr: usize| {
            classify_task_producer(base, ptr)
                .is_some_and(|(_, pid, _)| loan_mode_for_phase(pid) == LoanMode::WholeTask)
        };
        let pick = pick_fallback_in_segment(
            &seg[..seg_len],
            oldest_entry.map(|e| e.task),
            can_promote_oldest,
            is_blocking_producer,
            |ptr| crate::subrender::is_task_ready_for_lend(ptr, base),
        );
        match pick {
            FallbackPick::PromoteOldestProducer(best_j) => {
                let oldest_ptr = seg[best_j];
                let oldest_ow = oldest_entry.map(|e| e.order_word).unwrap_or(0);
                let (promoted, promo_open) = {
                    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
                    let acq = pool.try_acquire_for_pop_counted(oldest_ptr, oldest_ow, oldest, false);
                    (acq, pool.admission_open)
                };
                if let Some((slot, async_ctx)) = promoted {
                    if let Some((promo_kind, promo_pid, _)) = classify_task_producer(base, oldest_ptr) {
                        record_kind_loan(promo_kind, promo_pid);
                    }
                    unsafe {
                        for k in (1..=best_j).rev() {
                            let src = (read_idx + 1 + k - 1) & 127;
                            let dst = (read_idx + 1 + k) & 127;
                            ring.add(dst).write(ring.add(src).read());
                        }
                        ring.add(slot0).write(oldest_ptr);
                    }
                    TLS_ACTIVE_LOAN.with(|c| {
                        c.set(Some(ActiveLoan {
                            slot,
                            async_ctx,
                            gctx: 0,
                            task: oldest_ptr,
                            order_word: oldest_ow,
                            is_pop_reservation: true,
                        }))
                    });
                    return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::ReplacedHead };
                }
                if !promo_open {
                    return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
                }
                // Promotion raced or failed window check; try graphics-only fallback in same segment.
                if let FallbackPick::Graphics(gfx_j) = pick_fallback_in_segment(
                    &seg[..seg_len],
                    None,
                    false,
                    is_blocking_producer,
                    |ptr| crate::subrender::is_task_ready_for_lend(ptr, base),
                ) {
                    unsafe {
                        let best_ptr = seg[gfx_j];
                        for k in (1..=gfx_j).rev() {
                            let src = (read_idx + 1 + k - 1) & 127;
                            let dst = (read_idx + 1 + k) & 127;
                            ring.add(dst).write(ring.add(src).read());
                        }
                        ring.add(slot0).write(best_ptr);
                    }
                    return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::ReplacedHead };
                }
            }
            FallbackPick::Graphics(best_j) => {
                unsafe {
                    let best_ptr = seg[best_j];
                    for k in (1..=best_j).rev() {
                        let src = (read_idx + 1 + k - 1) & 127;
                        let dst = (read_idx + 1 + k) & 127;
                        ring.add(dst).write(ring.add(src).read());
                    }
                    ring.add(slot0).write(best_ptr);
                }
                return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::ReplacedHead };
            }
            FallbackPick::None => {}
        }

        if SHUTTING_DOWN.load(Acquire) {
            return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
        }
        if in_use == 0 && async_order_ring::can_admit(order_word) {
            tracing::warn!(
                "async_lend: unexpected exhausted state (in_use=0, ow={order_word}, oldest={oldest}); skipping wait"
            );
            return if waited { PopOutcome::WaitedThenPicked } else { PopOutcome::KeptHead };
        }

        // Count strictly one denial per pop (not per retry wake loop iteration).
        let pstats = &PHASE_STATS[phase_stat_idx(head_pid)];
        if !denied_this_pop && order_word.wrapping_sub(oldest) < (async_order_ring::RING_SLOTS as u32) {
            denied_this_pop = true;
            pstats.denials.fetch_add(1, Relaxed);
        }
        // Wait outside `queue_mutex` on the sequence-protected event (zero spinning, zero lost wakes).
        waited = true;
        pstats.parks.fetch_add(1, Relaxed);
        let park_t0 = std::time::Instant::now();
        unlock_fn(mutex);
        WAIT_CH.wait_since(seen_seq, Some(&SHUTTING_DOWN));
        pstats.park_us.fetch_add(park_t0.elapsed().as_micros() as u64, Relaxed);
        let _ = lock_fn(mutex);
    }
}

/// Fallback reservation outside `queue_mutex` right before `0x43C4370` if a producer's
/// `dep_sem` became ready between `0x43C42AC` and `0x43C42F1`.
/// Partner pointers are bound separately using the actual `exec` `gctx` argument.
pub(crate) fn reserve_loan_for_exec(base: usize, task: usize) -> Option<ActiveLoan> {
    if !is_armed() {
        return None;
    }
    let Some((kind, pid, order_word)) = classify_task_producer(base, task) else {
        return None;
    };
    if loan_mode_for_phase(pid) == LoanMode::Scoped {
        return None;
    }
    let pstats = &PHASE_STATS[phase_stat_idx(pid)];
    let mut denied_once = false;
    loop {
        let seen_seq = WAIT_CH.seq_load_seqcst();
        let oldest = async_order_ring::stats().oldest_unretired;
        let (acq, admission_open, in_use) = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let acq = pool.try_acquire_counted(task, order_word, oldest, !denied_once);
            (acq, pool.admission_open, pool.in_use_count())
        };
        if let Some((slot, async_ctx)) = acq {
            record_kind_loan(kind, pid);
            return Some(ActiveLoan {
                slot,
                async_ctx,
                gctx: 0,
                task,
                order_word,
                is_pop_reservation: false,
            });
        }
        if !admission_open
            || SHUTTING_DOWN.load(Acquire)
            || (in_use == 0 && async_order_ring::can_admit(order_word))
        {
            return None;
        }
        if !denied_once && order_word.wrapping_sub(oldest) < (async_order_ring::RING_SLOTS as u32) {
            denied_once = true;
            pstats.denials.fetch_add(1, Relaxed);
        }
        pstats.parks.fetch_add(1, Relaxed);
        let park_t0 = std::time::Instant::now();
        WAIT_CH.wait_since(seen_seq, Some(&SHUTTING_DOWN));
        pstats.park_us.fetch_add(park_t0.elapsed().as_micros() as u64, Relaxed);
    }
}

/// Called from `lpt_exec_task` when an admitted producer is about to execute its body.
/// Allows `Scoped` tasks to enter with null `TLS+0x1108` (they acquire inside their span).
/// Never panics inside an `extern "system"` hook: fails closed onto stock graphics if null.
pub(crate) fn guard_producer_has_loan(base: usize, task: usize, effective_async: usize) {
    if !is_armed() {
        return;
    }
    if let Some((_kind, pid, ow)) = classify_task_producer(base, task) {
        if loan_mode_for_phase(pid) == LoanMode::Scoped {
            return;
        }
        if !is_owned_pool_context(effective_async) {
            PRODUCER_NULL_TLS_ABORT.fetch_add(1, Relaxed);
            tracing::warn!(
                "async_lend: admitted producer phase={pid:#x} ow={ow} reached exec with unowned/null async_ctx={effective_async:#x}; closing admissions while preserving wave D938 mode byte"
            );
            close_admission_preserve_mode();
        }
    }
}

/// Records loaned vs unloaned task completion and routes unloaned worker tasks through
/// the native 256-slot order ring's stamped `complete_empty`.
#[inline]
pub(crate) fn on_task_done(base: usize, generation: u64, order_word: Option<u32>, was_loaned: bool) {
    if !is_active_for_exec_fast() || base == 0 {
        return;
    }
    if was_loaned {
        SEEN_LOANED_TASKS.fetch_add(1, Relaxed);
    } else {
        SEEN_UNLOANED_TASKS.fetch_add(1, Relaxed);
        async_order_ring::complete_empty_live(base, generation, order_word);
    }
}

pub(crate) fn log_exit_summary() {
    SHUTTING_DOWN.store(true, Release);
    signal_if_waiters();
    if !active() {
        return;
    }
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let leaked = pool.in_use_count();
    let pending_res = pool.pending_reservations;
    let owned = pool.pool_owned;
    let armed = STATE.load(Acquire) == PoolState::Armed as u8;
    let peak_in_use = pool.peak_in_use;
    let rs = async_order_ring::stats();
    tracing::info!(
        "async_lend summary: mask={:#x} armed={armed} owned={owned} pending_res={pending_res} peak_in_use={peak_in_use} loan_acquire={} loan_return={} loan_exhausted={} reserve_uses={} requeue_rollbacks={} window_deferrals={} invalid_tags={} leaked_leases={leaked} k40={} k1800={} k2={} k1={} k4={} k4_seeded={} k4_early={} k400={} k4000={} k2_local_fallbacks={} k4_local_fallbacks={} k4_ray_returns={} p4e={} p25={} scope_begins={} scope_ends={} scope_skipped={} scope_double_blocked={} consumer_d940_guarded={} consumer_d940_allowed={} inline_producer={} inline_producer_rejected={} inline_consumer={} null_tls_abort={} seen_loaned={} seen_unloaned={} ring_gen={} oldest_unretired={} max_window={} unpub_marks={} overflow_waits={} empty_marked={} empty_pumped={} empty_stale={} gen_mismatch={} reset_with_pending={}",
        ENABLED_MASK.load(Relaxed),
        pool.loan_acquire,
        pool.loan_return,
        pool.loan_exhausted,
        pool.reserve_uses,
        pool.requeue_rollbacks,
        pool.window_deferrals,
        INVALID_TAGS.load(Relaxed),
        K40_LOANS.load(Relaxed),
        K1800_LOANS.load(Relaxed),
        K2_LOANS.load(Relaxed),
        K1_LOANS.load(Relaxed),
        K4_LOANS.load(Relaxed),
        KIND04_LATCH_SEEDED.load(Relaxed),
        KIND04_LATCH_CALLED_EARLY.load(Relaxed),
        K400_LOANS.load(Relaxed),
        K4000_LOANS.load(Relaxed),
        K2_LOCAL_FALLBACKS.load(Relaxed),
        K4_LOCAL_FALLBACKS.load(Relaxed),
        K4_RAY_RETURNS.load(Relaxed),
        P4E_COUNT.load(Relaxed),
        P25_COUNT.load(Relaxed),
        SCOPE_BEGINS.load(Relaxed),
        SCOPE_ENDS.load(Relaxed),
        SCOPE_SKIPPED.load(Relaxed),
        SCOPE_DOUBLE_BLOCKED.load(Relaxed),
        CONSUMER_D940_GUARDED.load(Relaxed),
        CONSUMER_D940_ALLOWED.load(Relaxed),
        INLINE_PRODUCER_COUNT.load(Relaxed),
        INLINE_PRODUCER_REJECTED.load(Relaxed),
        INLINE_CONSUMER_COUNT.load(Relaxed),
        PRODUCER_NULL_TLS_ABORT.load(Relaxed),
        SEEN_LOANED_TASKS.load(Relaxed),
        SEEN_UNLOANED_TASKS.load(Relaxed),
        rs.generation,
        rs.oldest_unretired,
        rs.max_window,
        rs.unpublished_marks,
        rs.overflow_waits,
        rs.empty_marked,
        rs.empty_pumped,
        rs.empty_stale,
        rs.gen_mismatch,
        rs.reset_with_pending,
    );
    drop(pool);
    let mut parts: Vec<String> = Vec::new();
    for (idx, name) in PHASE_STAT_NAMES.iter().enumerate() {
        let s = &PHASE_STATS[idx];
        let l = s.loans.load(Relaxed);
        let d = s.denials.load(Relaxed);
        let p = s.parks.load(Relaxed);
        let pus = s.park_us.load(Relaxed);
        let sw = s.scope_waits.load(Relaxed);
        let swus = s.scope_wait_us.load(Relaxed);
        let sk = s.scope_skipped.load(Relaxed);
        if l != 0 || d != 0 || p != 0 || sw != 0 || sk != 0 {
            parts.push(format!("{name}(l={l},d={d},p={p},pus={pus},sw={sw},swus={swus},sk={sk})"));
        }
    }
    if !parts.is_empty() {
        tracing::info!("async_lend phases: {}", parts.join(" "));
    }
}

#[cfg(test)]
pub(crate) fn model_scoped_worker(
    mask: u32,
    phase_id: u32,
    order_word: u32,
    run_tail: impl FnOnce(),
    finalize_order: impl FnOnce(),
) {
    let phase_fn = match phase_id {
        PHASE_P0B => P0B_FN_RVA,
        PHASE_P24 => P24_FN_RVA,
        PHASE_P0E => P0E_FN_RVA,
        _ => panic!("unexpected phase under test"),
    };
    let (kind, _) = classify_producer_for_mask(mask, 0, phase_fn, phase_id).unwrap();
    assert_eq!(loan_mode_for_phase(phase_id), LoanMode::Scoped);
    let task = 0x5001;
    let gctx = 0x9001;
    let mut pool = LoanPool::new();
    pool.arm([0xA000, 0xB000, 0xC000]);
    let mut ctx = ScopedTaskCtx {
        task,
        gctx,
        order_word,
        kind,
        phase_id,
        active_loan: None,
        scope_ran: false,
    };
    // The worker enters with no loan and acquires it at the in-body begin.
    assert_eq!(pool.in_use_count(), 0);
    assert!(scoped_begin_with(&mut ctx, |ctx| {
        let (slot, async_ctx) =
            pool.try_acquire_scoped(ctx.task, ctx.order_word, 0, true)?;
        Some(ActiveLoan {
            slot,
            async_ctx,
            gctx: ctx.gctx,
            task: ctx.task,
            order_word: ctx.order_word,
            is_pop_reservation: false,
        })
    }));
    TLS_SCOPED_TASK.with(|cell| cell.set(Some(ctx)));

    run_tail();
    assert_eq!(pool.in_use_count(), 1);
    let loan = take_scoped_loan_at_graphics_end(gctx).expect("phase tail must retain its loan");
    assert_eq!(loan.order_word, order_word);
    finalize_order();
    assert!(pool.release(loan.slot, loan.async_ctx));
    assert!(take_scoped_loan_at_graphics_end(gctx).is_none());
    assert!(finish_scoped_task(ScopedTaskToken { task, phase_id }));
    assert_eq!(pool.in_use_count(), 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flag_child::assert_in_flag_child;

    static TEST_HOOK_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn unset_mask_defaults_to_0x1844_only_with_the_real_compute_queue() {
        const TEST: &str = concat!(module_path!(), "::unset_mask_defaults_to_0x1844_only_with_the_real_compute_queue");
        assert_eq!(DEFAULT_MASK, 0x1844);
        assert_in_flag_child(TEST, &[], || assert_eq!(requested_mask(), (0x1844, None)));
        for interlock in [
            ("LARP_REAL_COMPUTE_QUEUE", "0"),
            ("LARP_REAL_COMPUTE_QUEUE", "false"),
            ("LARP_REAL_COMPUTE_QUEUE", "off"),
            ("LARP_ONE_QUEUE", "1"),
            ("LARP_ONE_QUEUE", "true"),
            ("LARP_ONE_QUEUE", "on"),
            ("LARP_GPU_TIMING", "1"),
        ] {
            assert_in_flag_child(TEST, &[interlock], || {
                let (mask, reason) = requested_mask();
                assert_eq!(mask, 0);
                assert!(reason.is_some_and(|r| r.contains("real compute queue is off")));
            });
        }
    }

    #[test]
    fn explicit_mask_is_honored_whatever_the_compute_queue_is() {
        const TEST: &str = concat!(module_path!(), "::explicit_mask_is_honored_whatever_the_compute_queue_is");
        for off in ["0", "0x0", "off", "false"] {
            assert_in_flag_child(TEST, &[("LARP_ASYNC_LEND", off)], || assert_eq!(requested_mask(), (0, None)));
        }
        assert_in_flag_child(TEST, &[("LARP_ASYNC_LEND", "0x40"), ("LARP_REAL_COMPUTE_QUEUE", "0")], || {
            assert_eq!(requested_mask(), (0x40, None));
        });
        assert_in_flag_child(TEST, &[("LARP_ASYNC_LEND", "0x1840"), ("LARP_ONE_QUEUE", "1")], || {
            assert_eq!(requested_mask(), (0x1840, None));
        });
    }

    #[test]
    fn nonzero_stock_switch_refuses_arming() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let size = RETAIL_STOCK_ENABLE_RVA + 1;
        let base = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let put = |rva: usize, value: u8| unsafe { ((base + rva) as *mut u8).write_volatile(value) };
        let ready = || unsafe { scheduler_ready_to_arm(base) };

        put(SCHED_WORKER_COUNT_RVA, EXPECTED_WORKERS as u8);
        put(RETAIL_STOCK_ENABLE_RVA, 1);
        assert_eq!(ready(), Ok(false));
        put(SCHED_INIT_DONE_RVA, 1);
        assert!(ready().is_err_and(|reason| reason.contains("0xa943959")));
        put(RETAIL_STOCK_ENABLE_RVA, 0);
        assert_eq!(ready(), Ok(true));
        put(SCHED_WORKER_COUNT_RVA, 5);
        assert!(ready().is_err_and(|reason| reason.contains("found 5")));

        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn env_parsing_supports_all_six_kind_steps_and_rejects_disallowed_bits() {
        let parse_env = |value: Option<&str>| resolve_mask(value, false, || true).0;
        assert_eq!(parse_env(None), DEFAULT_MASK);
        assert_eq!(parse_env(Some("")), 0);
        assert_eq!(parse_env(Some("0")), 0);
        assert_eq!(parse_env(Some("off")), 0);
        assert_eq!(resolve_mask(Some("FALSE"), false, || true), (0, None));
        assert_eq!(parse_env(Some("0x1844")), DEFAULT_MASK);
        assert_eq!(parse_env(Some("0x1847")), 0x1847);
        assert_eq!(parse_env(Some("0x5847")), 0x5847);
        assert_eq!(parse_env(Some("0x40,0x2")), 0);
        assert_eq!(parse_env(Some("64")), 0);
        assert_eq!(parse_env(Some("0xZZ")), 0);
        // Incremental 6-kind activation ladder.
        assert_eq!(parse_env(Some("0x40")), KIND_40);
        assert_eq!(parse_env(Some(" 0X40 ")), KIND_40);
        assert_eq!(parse_env(Some("0x1840")), KIND_1800 | KIND_40);
        assert_eq!(parse_env(Some("0x1842")), KIND_1800 | KIND_40 | KIND_02);
        assert_eq!(parse_env(Some("0x1843")), KIND_1800 | KIND_40 | KIND_02 | KIND_01);
        assert_eq!(parse_env(Some("0x1C43")), KIND_1800 | KIND_40 | KIND_02 | KIND_01 | KIND_400);
        assert_eq!(parse_env(Some("0x5C43")), 0x5C43);
        assert_eq!(parse_env(Some("0x44")), KIND_40 | KIND_04);
        assert_eq!(parse_env(Some("0x5C47")), ALLOWED_MASK);
        // `0x4` without `0x40` has a zero window and MUST fail closed to 0.
        assert_eq!(parse_env(Some("0x4")), 0);
        assert_eq!(parse_env(Some("0x1805")), 0);
        // Strictly forbidden bits (`0x200`, `0x8`, `0x100`, `0x8000`, etc.) fail closed to 0.
        assert_eq!(parse_env(Some("0x200")), 0);
        assert_eq!(parse_env(Some("0x5E43")), 0);
        assert_eq!(parse_env(Some("0x8000")), 0);
        // Companion 0x800/0x1000 cannot be split.
        assert_eq!(KIND_800 | KIND_1000, KIND_1800);
        assert_eq!(parse_env(Some("0x800")), 0);
        assert_eq!(parse_env(Some("0x1000")), 0);
        assert_eq!(parse_env(Some("0x840")), 0);
        assert_eq!(parse_env(Some("0x1040")), 0);
        // LARP_P11_SPLIT=1 refuses 0x4000 cleanly to protect RR sky.
        let (m, w) = parse_mask("0x5C43", true);
        assert_eq!(m, 0x1C43);
        assert!(w.is_some());
        let (m2, w2) = parse_mask("0x4000", true);
        assert_eq!(m2, 0);
        assert!(w2.is_some());
        assert!(!is_armed());
        assert_eq!(enabled_mask(), 0);
    }

    #[test]
    fn selective_0x522dda0_predicate_preserves_companion_800_and_blocks_4_and_200() {
        let m = 0x1840;
        assert!(async_kind_predicate(KIND_40, m, PoolState::Armed, true, 0, 0, false));
        assert!(async_kind_predicate(KIND_800, m, PoolState::Armed, true, 0, 0, false));
        assert!(async_kind_predicate(KIND_1800, m, PoolState::Armed, true, 0, 0, false));
        assert!(!async_kind_predicate(KIND_40, m, PoolState::WaitingForWorkers, true, 0, 0, false));
        assert!(!async_kind_predicate(KIND_02, m, PoolState::Armed, true, 0, 0, false));
        assert!(!async_kind_predicate(KIND_01, ALLOWED_MASK, PoolState::Draining, true, 0, 0, false));
        // Under 0x5C43 (without 0x4), 0x4 and 0x200 stay strictly OFF when stock_enabled=false.
        assert!(!async_kind_predicate(KIND_04, 0x5C43, PoolState::Armed, true, 0, 0, false));
        assert!(!async_kind_predicate(KIND_04, 0x5C43, PoolState::Armed, false, 0, KIND_04, false));
        // Under 0x5C47 (with 0x4 + 0x40), 0x4 answers true when Armed while 0x200 stays OFF.
        assert!(async_kind_predicate(KIND_04, ALLOWED_MASK, PoolState::Armed, true, 0, 0, false));
        assert!(async_kind_predicate(KIND_40 | KIND_04, ALLOWED_MASK, PoolState::Armed, true, 0, 0, false));
        assert!(!async_kind_predicate(KIND_04, ALLOWED_MASK, PoolState::WaitingForWorkers, true, 0, 0, false));
        assert!(!async_kind_predicate(KIND_200, ALLOWED_MASK, PoolState::Armed, true, 0, 0, false));
        assert!(!async_kind_predicate(0x100, ALLOWED_MASK, PoolState::Armed, true, 0, 0, false));
        // Mixed request including an unarmed bit falls through to retail and returns false.
        assert!(!async_kind_predicate(KIND_40 | KIND_200, ALLOWED_MASK, PoolState::Armed, true, 0, 0, false));
    }

    #[test]
    fn per_kind_admission_table_enforces_exact_phase_and_callback_pairs() {
        let base = 0x1_4000_0000usize;
        // Pure 0x40: only P4E/P25 borrow; P01/P52/P1B/P1C/P0A/P43 never borrow.
        assert_eq!(classify_producer_for_mask(KIND_40, base, base + PRODUCER_FN_RVA, PHASE_P4E), Some((ProducerKind::K40, PHASE_P4E)));
        assert_eq!(classify_producer_for_mask(KIND_40, base, base + PRODUCER_FN_RVA, PHASE_P25), Some((ProducerKind::K40, PHASE_P25)));
        assert_eq!(classify_producer_for_mask(KIND_40, base, base + PRODUCER_FN_RVA, PHASE_P01), None);
        assert_eq!(classify_producer_for_mask(KIND_40, base, base + P52_FN_RVA, PHASE_P52), None);
        assert_eq!(classify_producer_for_mask(KIND_40, base, base + P3A_FN_RVA, PHASE_P3A), None);
        assert_eq!(classify_producer_for_mask(KIND_40, base, base + P0B_FN_RVA, PHASE_P0B), None);

        // 0x1800: P3A borrows only when BOTH 0x800 and 0x1000 are set; no-op P42 is dropped.
        assert_eq!(classify_producer_for_mask(KIND_800, base, base + P3A_FN_RVA, PHASE_P3A), None);
        assert_eq!(classify_producer_for_mask(KIND_1800, base, base + P3A_FN_RVA, PHASE_P3A), Some((ProducerKind::K1800, PHASE_P3A)));
        assert_eq!(classify_producer_for_mask(KIND_1800, base, base + P42_FN_RVA, PHASE_P42), None);
        assert_eq!(classify_producer_for_mask(ALLOWED_MASK, base, base + P42_FN_RVA, PHASE_P42), None);
        assert_eq!(classify_producer_for_mask(KIND_1800, base, base + P43_FN_RVA, PHASE_P43), None);

        // 0x2: P53..P59 only (not P52 or P5A).
        for pid in PHASE_P53..=PHASE_P59 {
            assert_eq!(classify_producer_for_mask(KIND_02, base, base + P53_59_FN_RVA, pid), Some((ProducerKind::K2, pid)));
        }
        assert_eq!(classify_producer_for_mask(KIND_02, base, base + P53_59_FN_RVA, 0x52), None);
        assert_eq!(classify_producer_for_mask(KIND_02, base, base + P53_59_FN_RVA, 0x5A), None);

        // 0x1: P52 borrows ONLY when KIND_01 is set; P1B/P1C remain graphics-only.
        assert_eq!(classify_consumer_for_mask(0x1842, base, base + P52_FN_RVA, PHASE_P52), Some(PHASE_P52));
        assert_eq!(classify_producer_for_mask(0x1842, base, base + P52_FN_RVA, PHASE_P52), None);
        assert_eq!(classify_producer_for_mask(0x1843, base, base + P52_FN_RVA, PHASE_P52), Some((ProducerKind::K1, PHASE_P52)));
        assert_eq!(classify_consumer_for_mask(0x1843, base, base + P52_FN_RVA, PHASE_P52), None);
        assert_eq!(classify_producer_for_mask(ALLOWED_MASK, base, base + LIGHT_A1_FN_RVA, PHASE_P01), None);
        assert_eq!(classify_producer_for_mask(ALLOWED_MASK, base, base + P1B_FN_RVA, PHASE_P1B), None);
        assert_eq!(classify_producer_for_mask(ALLOWED_MASK, base, base + P1C_FN_RVA, PHASE_P1C), None);
        assert_eq!(classify_producer_for_mask(ALLOWED_MASK, base, base + P0A_FN_RVA, PHASE_P0A), None);
        assert_eq!(classify_producer_for_mask(ALLOWED_MASK, base, base + P43_FN_RVA, PHASE_P43), None);

        // 0x400: P0E AND P0B (transitive TLS+0x1108 reads through 0x2622EB0!).
        assert_eq!(classify_producer_for_mask(KIND_400, base, base + P0E_FN_RVA, PHASE_P0E), Some((ProducerKind::K400, PHASE_P0E)));
        assert_eq!(classify_producer_for_mask(KIND_400, base, base + P0B_FN_RVA, PHASE_P0B), Some((ProducerKind::K400, PHASE_P0B)));
        assert_eq!(classify_producer_for_mask(KIND_400, base, base + P24_FN_RVA, PHASE_P24), None);

        // 0x4000: P0B and P24 (not P0E, not P0A).
        assert_eq!(classify_producer_for_mask(KIND_4000, base, base + P0B_FN_RVA, PHASE_P0B), Some((ProducerKind::K4000, PHASE_P0B)));
        assert_eq!(classify_producer_for_mask(KIND_4000, base, base + P24_FN_RVA, PHASE_P24), Some((ProducerKind::K4000, PHASE_P24)));
        assert_eq!(classify_producer_for_mask(KIND_4000, base, base + P0E_FN_RVA, PHASE_P0E), None);
        assert_eq!(classify_producer_for_mask(KIND_4000, base, base + P0A_FN_RVA, PHASE_P0A), None);

        // Combined 0x5C43 attributes P0B to K4000 (single count, no double-count).
        assert_eq!(classify_producer_for_mask(ALLOWED_MASK, base, base + P0B_FN_RVA, PHASE_P0B), Some((ProducerKind::K4000, PHASE_P0B)));
        // Consumer telemetry classifier always recognizes P01/P1B/P1C/P0A/P43.
        assert_eq!(classify_consumer_for_mask(ALLOWED_MASK, base, base + LIGHT_A1_FN_RVA, PHASE_P01), Some(PHASE_P01));
        assert_eq!(classify_consumer_for_mask(ALLOWED_MASK, base, base + P1B_FN_RVA, PHASE_P1B), Some(PHASE_P1B));
        assert_eq!(classify_consumer_for_mask(ALLOWED_MASK, base, base + P1C_FN_RVA, PHASE_P1C), Some(PHASE_P1C));
        assert_eq!(classify_consumer_for_mask(ALLOWED_MASK, base, base + P0A_FN_RVA, PHASE_P0A), Some(PHASE_P0A));
        assert_eq!(classify_consumer_for_mask(ALLOWED_MASK, base, base + P43_FN_RVA, PHASE_P43), Some(PHASE_P43));
    }

    #[test]
    fn surgical_3375e31_guard_requires_kind40_and_kind4_and_live_tls_loan() {
        // Under `0x5C43` (KIND_04 OFF), D940 stays guarded even with P52 loaned; under `0x5C47` it allows with live TLS.
        let k4_under_0x5c43 = (0x5C43 & KIND_04) != 0;
        assert!(!consumer_d940_predicate(true, k4_under_0x5c43, 0xA1));
        assert!(consumer_d940_predicate(true, (ALLOWED_MASK & KIND_04) != 0, 0xA1));
        assert!(!consumer_d940_predicate(true, false, 0xCAFE));
        assert!(!consumer_d940_predicate(true, false, 0));
        // Missing `0x40`: returns false.
        assert!(!consumer_d940_predicate(false, true, 0xCAFE));
        // Missing live loan (`TLS+0x1108 == 0`): returns false (prevents null deref at 0x3375EA9).
        assert!(!consumer_d940_predicate(true, true, 0));
        // Only when ALL three hold does D940 compute arm activate.
        assert!(consumer_d940_predicate(true, true, 0xCAFE));
    }

    #[test]
    fn multi_kind_concurrent_wave_3ctx_reserve_and_256_ring_stress() {
        let mut pool = LoanPool::new();
        pool.arm([0xA0, 0xA1, 0xA2]);
        let oldest_unretired = 100u32;
        // Mix of producers across all 6 kinds in one wave (out of order).
        let wave = [
            PendingEntry { task: 0x2001, order_word: 105 }, // P4E (0x40)
            PendingEntry { task: 0x2002, order_word: 102 }, // P3A (0x1800) - oldest!
            PendingEntry { task: 0x2003, order_word: 112 }, // P53 (0x2)
            PendingEntry { task: 0x2004, order_word: 108 }, // P52 (0x1)
            PendingEntry { task: 0x2005, order_word: 120 }, // P0E (0x400)
            PendingEntry { task: 0x2006, order_word: 115 }, // P0B (0x400|0x4000)
            PendingEntry { task: 0x2007, order_word: 130 }, // P24 (0x4000)
            PendingEntry { task: 0x2008, order_word: 356 }, // at distance 256 -> deferred!
        ];
        pool.merge_wave_order(&wave, oldest_unretired);
        assert_eq!(pool.oldest_unlanded().map(|e| e.task), Some(0x2002));

        // Two younger kinds take the 2 shared slots.
        let l1 = pool.try_acquire(0x2003, 112, oldest_unretired).expect("shared 0 for P53");
        let l2 = pool.try_acquire(0x2004, 108, oldest_unretired).expect("shared 1 for P52");
        assert_eq!(pool.free_count(), 1);
        // Younger P0E cannot steal the reserved slot.
        assert_eq!(pool.try_acquire(0x2005, 120, oldest_unretired), None);
        assert_eq!(pool.loan_exhausted, 1);
        // Oldest P3A claims the reserved slot.
        let l3 = pool.try_acquire(0x2002, 102, oldest_unretired).expect("reserve for P3A");
        assert_eq!(pool.reserve_uses, 1);
        assert_eq!(pool.in_use_count(), 3);

        // Release P53; P24 at distance 256 is deferred by 256-slot order ring bound.
        assert!(pool.release(l1.0, l1.1));
        assert_eq!(pool.try_acquire(0x2008, 356, oldest_unretired), None);
        assert_eq!(pool.window_deferrals, 1);
        // Drain remaining producers across the wave cleanly.
        assert!(pool.release(l2.0, l2.1));
        assert!(pool.release(l3.0, l3.1));
        for &(task, ow) in &[(0x2001, 105), (0x2006, 115), (0x2005, 120), (0x2007, 130)] {
            let l = pool.try_acquire(task, ow, oldest_unretired).expect("re-acquired");
            assert!(pool.release(l.0, l.1));
        }
        assert_eq!(pool.in_use_count(), 0);
        assert_eq!(pool.loan_acquire, pool.loan_return);
        assert_eq!(pool.loan_acquire, 7);
    }

    #[test]
    fn loan_pool_orders_by_order_word_reserves_oldest_and_respects_256_window() {
        let mut pool = LoanPool::new();
        pool.arm([0xA0, 0xA1, 0xA2]);
        // Pass tasks out of order; pool MUST sort by original `order_word`!
        pool.set_wave_order(
            &[
                PendingEntry { task: 0x400, order_word: 40 },
                PendingEntry { task: 0x100, order_word: 10 }, // oldest
                PendingEntry { task: 0x300, order_word: 30 },
                PendingEntry { task: 0x200, order_word: 20 },
            ],
            0,
        );
        assert_eq!(pool.oldest_unlanded().map(|e| e.task), Some(0x100));

        // Younger tasks take the 2 shared slots.
        let b = pool.try_acquire(0x200, 20, 0).expect("shared slot 0");
        let c = pool.try_acquire(0x300, 30, 0).expect("shared slot 1");
        assert_eq!(pool.free_count(), 1);
        assert_eq!(pool.reserve_uses, 0);

        // Younger task D must NOT steal the last reserved slot.
        assert_eq!(pool.try_acquire(0x400, 40, 0), None);
        assert_eq!(pool.loan_exhausted, 1);

        // Oldest task A claims the reserved slot.
        let a = pool.try_acquire(0x100, 10, 0).expect("reserved slot");
        assert_eq!(pool.free_count(), 0);
        assert_eq!(pool.reserve_uses, 1);
        assert_eq!(pool.oldest_unlanded().map(|e| e.task), Some(0x400));

        // Release B; task with order_word 256 (>= oldest 0 + 256) is deferred by window bound!
        assert!(pool.release(b.0, b.1));
        assert_eq!(pool.try_acquire(0x900, 256, 0), None);
        assert_eq!(pool.window_deferrals, 1);

        // Task D (order_word 40) succeeds as oldest inside window.
        let d = pool.try_acquire(0x400, 40, 0).expect("D acquires freed slot");
        assert!(pool.release(c.0, c.1));
        assert!(pool.release(a.0, a.1));
        assert!(pool.release(d.0, d.1));
        assert_eq!(pool.in_use_count(), 0);
        assert_eq!(pool.loan_acquire, 4);
        assert_eq!(pool.loan_return, 4);
    }

    #[test]
    fn dependency_requeue_rollback_restores_oldest_order_and_leaks_zero_leases() {
        let mut pool = LoanPool::new();
        pool.arm([0xA0, 0xA1, 0xA2]);
        pool.set_wave_order(
            &[
                PendingEntry { task: 0x100, order_word: 10 },
                PendingEntry { task: 0x200, order_word: 20 },
                PendingEntry { task: 0x300, order_word: 30 },
            ],
            0,
        );

        // Task 0x100 (oldest) acquires loan, then hits dep_sem requeue -> rolled back!
        let a = pool.try_acquire(0x100, 10, 0).expect("A acquires");
        assert_eq!(pool.oldest_unlanded().map(|e| e.task), Some(0x200));
        assert!(pool.release(a.0, a.1));
        pool.rollback_requeued(0x100, 10, 0);
        assert_eq!(pool.oldest_unlanded().map(|e| e.task), Some(0x100));
        assert_eq!(pool.requeue_rollbacks, 1);
        assert_eq!(pool.in_use_count(), 0);
        // Rolling back the same task twice is idempotent.
        pool.rollback_requeued(0x100, 10, 0);
        assert_eq!(pool.pending.len(), 3);
        assert_eq!(pool.loan_acquire, pool.loan_return);
    }

    #[test]
    fn inline_0x43c3f6e_rejects_null_and_unowned_tls_producer_and_allows_consumers() {
        let base = 0x1_4000_0000usize;
        let owned = [0xA0usize, 0xA1, 0xA2];
        assert_eq!(
            evaluate_inline_phase(true, base, base + PRODUCER_FN_RVA, PHASE_P4E, 0, &owned),
            InlineDecision::RejectInvalidTlsProducer(PHASE_P4E)
        );
        assert_eq!(
            evaluate_inline_phase(true, base, base + PRODUCER_FN_RVA, PHASE_P25, 0, &owned),
            InlineDecision::RejectInvalidTlsProducer(PHASE_P25)
        );
        // Nonzero pointer NOT belonging to our 3-context pool must be rejected!
        assert_eq!(
            evaluate_inline_phase(true, base, base + PRODUCER_FN_RVA, PHASE_P4E, 0xCAFE, &owned),
            InlineDecision::RejectInvalidTlsProducer(PHASE_P4E)
        );
        // Owned pool context is accepted.
        assert_eq!(
            evaluate_inline_phase(true, base, base + PRODUCER_FN_RVA, PHASE_P4E, 0xA1, &owned),
            InlineDecision::RunDirectly
        );
        // Consumers stay on graphics arm without needing TLS+0x1108.
        assert_eq!(
            evaluate_inline_phase(true, base, base + LIGHT_A1_FN_RVA, PHASE_P01, 0, &owned),
            InlineDecision::RunDirectly
        );
        assert_eq!(
            evaluate_inline_phase(true, base, base + P52_FN_RVA, PHASE_P52, 0, &owned),
            InlineDecision::RunDirectly
        );
    }

    #[test]
    fn inline_rejection_preserves_mode_byte_pumps_empty_and_cleans_up_pool() {
        let state = AtomicU8::new(PoolState::Armed as u8);
        let arming = AtomicBool::new(false);
        let armed_mgr = AtomicUsize::new(0x1000);
        let mode_disable_pending = AtomicBool::new(false);
        let prev_tag_mask = AtomicU8::new(0x07);
        let pool_mutex = Mutex::new(LoanPool::new());
        let wait_ch = WaitChannel::new();
        let mut mode_byte = 1u8; // prior async producer already submitted in this wave
        let mut tag_mask = 0x0Eu8;
        let mut destroyed = Vec::new();

        pool_mutex.lock().unwrap().arm([0xA0, 0xA1, 0xA2]);
        // Simulate inline rejection: must close admission WITHOUT clearing mode_byte mid-wave.
        close_admission_preserve_mode_in(&state, &mode_disable_pending, &pool_mutex, &wait_ch);

        assert_eq!(mode_byte, 1, "D938 mode byte must stay intact mid-wave");
        assert_eq!(state.load(Acquire), PoolState::Draining as u8);
        assert!(
            state.load(Relaxed) >= PoolState::Draining as u8,
            "empty completion pumping must remain active while pool is owned"
        );
        {
            let mut pool = pool_mutex.lock().unwrap();
            assert!(!pool.admission_open);
            assert!(pool.pool_owned);
            assert!(pool.try_acquire(0x10, 1, 0).is_none());
        }

        // Manager teardown must STILL drain, destroy all 3 contexts in reverse, restore tag mask,
        // and only zero mode_byte at the quiescent teardown boundary.
        let disarmed = disarm_pool_and_drain(
            &state,
            &arming,
            &armed_mgr,
            &mode_disable_pending,
            &prev_tag_mask,
            &pool_mutex,
            &wait_ch,
            0x1000,
            |ctxs, restored_mask| {
                for &c in ctxs.iter().rev() {
                    if c != 0 {
                        destroyed.push(c);
                    }
                }
                tag_mask = restored_mask;
            },
            || mode_byte = 0,
        );
        assert!(disarmed);
        assert_eq!(destroyed, vec![0xA2, 0xA1, 0xA0]);
        assert_eq!(tag_mask, 0x07);
        assert_eq!(mode_byte, 0);
        assert_eq!(state.load(Acquire), PoolState::FailedClosed as u8);
        assert!(!pool_mutex.lock().unwrap().pool_owned);
    }

    #[test]
    fn worker_paused_between_pop_and_exec_returns_reservation_before_teardown() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        let state = Arc::new(AtomicU8::new(PoolState::Armed as u8));
        let arming = Arc::new(AtomicBool::new(false));
        let armed_mgr = Arc::new(AtomicUsize::new(0x2000));
        let mode_disable_pending = Arc::new(AtomicBool::new(false));
        let prev_tag_mask = Arc::new(AtomicU8::new(0x05));
        let pool_mutex = Arc::new(Mutex::new(LoanPool::new()));
        let wait_ch = Arc::new(WaitChannel::new());
        #[cfg(windows)]
        let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        #[cfg(windows)]
        wait_ch.event.store(ev as usize, Release);

        pool_mutex.lock().unwrap().arm([0xB0, 0xB1, 0xB2]);
        // Worker reserves loan at pop and pauses before reaching exec.
        let (slot, actx) = pool_mutex
            .lock()
            .unwrap()
            .try_acquire_for_pop(0x500, 1, 0)
            .expect("pop reservation");
        assert_eq!(pool_mutex.lock().unwrap().pending_reservations, 1);

        let teardown_done = Arc::new(AtomicBool::new(false));
        let destroyed = Arc::new(Mutex::new(Vec::new()));
        let t = {
            let state = state.clone();
            let arming = arming.clone();
            let armed_mgr = armed_mgr.clone();
            let mode_disable_pending = mode_disable_pending.clone();
            let prev_tag_mask = prev_tag_mask.clone();
            let pool_mutex = pool_mutex.clone();
            let wait_ch = wait_ch.clone();
            let teardown_done = teardown_done.clone();
            let destroyed = destroyed.clone();
            std::thread::spawn(move || {
                let ok = disarm_pool_and_drain(
                    &state,
                    &arming,
                    &armed_mgr,
                    &mode_disable_pending,
                    &prev_tag_mask,
                    &pool_mutex,
                    &wait_ch,
                    0x2000,
                    |ctxs, _| {
                        let mut d = destroyed.lock().unwrap();
                        for &c in ctxs.iter().rev() {
                            if c != 0 {
                                d.push(c);
                            }
                        }
                    },
                    || teardown_done.store(true, Release),
                );
                assert!(ok);
            })
        };

        // Wait until disarm closes admission and detaches the 2 idle contexts.
        let start = std::time::Instant::now();
        while pool_mutex.lock().unwrap().admission_open {
            assert!(start.elapsed() < std::time::Duration::from_secs(2));
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !teardown_done.load(Acquire),
            "disarm must NOT finish while pop reservation is still unreturned"
        );
        // Idle contexts were detached while in-use slot stays valid for release.
        assert_eq!(pool_mutex.lock().unwrap().contexts[slot], actx);

        // Worker reaches exec and consumes/returns its pop reservation.
        assert!(
            pool_mutex
                .lock()
                .unwrap()
                .release_with_origin(slot, actx, true)
        );
        wait_ch.signal_if_waiters();

        t.join().expect("disarm thread panicked");
        assert!(teardown_done.load(Acquire));
        assert_eq!(*destroyed.lock().unwrap(), vec![0xB2, 0xB1, 0xB0]);
        assert_eq!(pool_mutex.lock().unwrap().pending_reservations, 0);
        assert_eq!(pool_mutex.lock().unwrap().in_use_count(), 0);

        #[cfg(windows)]
        {
            wait_ch.event.store(0, Release);
            unsafe { CloseHandle(ev) };
        }
    }

    #[test]
    fn waiting_acquirer_woken_during_disarm_exits_without_reserving() {
        use std::sync::Arc;
        let pool_mutex = Arc::new(Mutex::new(LoanPool::new()));
        let wait_ch = Arc::new(WaitChannel::new());
        #[cfg(windows)]
        let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        #[cfg(windows)]
        wait_ch.event.store(ev as usize, Release);

        let mut held = Vec::new();
        {
            let mut pool = pool_mutex.lock().unwrap();
            pool.arm([0xC0, 0xC1, 0xC2]);
            pool.set_wave_order(
                &[
                    PendingEntry { task: 0x100, order_word: 0 },
                    PendingEntry { task: 0x101, order_word: 1 },
                    PendingEntry { task: 0x102, order_word: 2 },
                ],
                0,
            );
            for i in 0..3 {
                held.push(pool.try_acquire(0x100 + i, i as u32, 0).expect("fill slot"));
            }
        }

        let waiter_entered = Arc::new(AtomicBool::new(false));
        let waiter_result = Arc::new(Mutex::new(Some((99usize, 99usize))));
        let t = {
            let pool_mutex = pool_mutex.clone();
            let wait_ch = wait_ch.clone();
            let waiter_entered = waiter_entered.clone();
            let waiter_result = waiter_result.clone();
            std::thread::spawn(move || {
                let mut res = None;
                loop {
                    let seq = wait_ch.seq_load_seqcst();
                    let (acq, open) = {
                        let mut pool = pool_mutex.lock().unwrap();
                        (pool.try_acquire(0x999, 10, 0), pool.admission_open)
                    };
                    if acq.is_some() {
                        res = acq;
                        break;
                    }
                    if !open {
                        break;
                    }
                    waiter_entered.store(true, Release);
                    wait_ch.wait_since(seq, None);
                }
                *waiter_result.lock().unwrap() = res;
            })
        };

        while !waiter_entered.load(Acquire) {
            std::thread::yield_now();
        }
        // Close admission under pool lock and release slots while waiter is waking.
        let mut detached = [0usize; POOL_SIZE];
        {
            let mut pool = pool_mutex.lock().unwrap();
            pool.close_and_detach_idle(&mut detached);
            for (slot, ctx) in held {
                assert!(pool.release(slot, ctx));
            }
        }
        wait_ch.signal_if_waiters();

        t.join().expect("waiter panicked");
        assert_eq!(*waiter_result.lock().unwrap(), None);
        assert_eq!(pool_mutex.lock().unwrap().in_use_count(), 0);

        #[cfg(windows)]
        {
            wait_ch.event.store(0, Release);
            unsafe { CloseHandle(ev) };
        }
    }

    #[test]
    fn delayed_holder_releases_before_teardown_completes() {
        use std::sync::Arc;
        let state = Arc::new(AtomicU8::new(PoolState::Armed as u8));
        let arming = Arc::new(AtomicBool::new(false));
        let armed_mgr = Arc::new(AtomicUsize::new(0x3000));
        let mode_disable_pending = Arc::new(AtomicBool::new(false));
        let prev_tag_mask = Arc::new(AtomicU8::new(0x03));
        let pool_mutex = Arc::new(Mutex::new(LoanPool::new()));
        let wait_ch = Arc::new(WaitChannel::new());
        #[cfg(windows)]
        let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        #[cfg(windows)]
        wait_ch.event.store(ev as usize, Release);

        pool_mutex.lock().unwrap().arm([0xD0, 0xD1, 0xD2]);
        let (slot, actx) = pool_mutex.lock().unwrap().try_acquire(0x700, 5, 0).unwrap();
        let destroyed = Arc::new(AtomicBool::new(false));

        let t = {
            let state = state.clone();
            let arming = arming.clone();
            let armed_mgr = armed_mgr.clone();
            let mode_disable_pending = mode_disable_pending.clone();
            let prev_tag_mask = prev_tag_mask.clone();
            let pool_mutex = pool_mutex.clone();
            let wait_ch = wait_ch.clone();
            let destroyed = destroyed.clone();
            std::thread::spawn(move || {
                disarm_pool_and_drain(
                    &state,
                    &arming,
                    &armed_mgr,
                    &mode_disable_pending,
                    &prev_tag_mask,
                    &pool_mutex,
                    &wait_ch,
                    0x3000,
                    |_, _| destroyed.store(true, Release),
                    || {},
                )
            })
        };

        std::thread::sleep(std::time::Duration::from_millis(25));
        assert!(
            !destroyed.load(Acquire),
            "teardown must wait for delayed holder before destroying contexts/manager"
        );
        assert!(pool_mutex.lock().unwrap().release(slot, actx));
        wait_ch.signal_if_waiters();
        assert!(t.join().expect("disarm panicked"));
        assert!(destroyed.load(Acquire));

        #[cfg(windows)]
        {
            wait_ch.event.store(0, Release);
            unsafe { CloseHandle(ev) };
        }
    }

    #[test]
    fn production_fallback_picker_promotes_oldest_producer_and_respects_null_sentinel() {
        // Producer tasks are 0x10 (head, younger), 0x30 (oldest unlanded, ready), 0x40 (younger).
        // Graphics tasks are 0x20 (unready), 0x50 (ready).
        let is_prod = |p: usize| matches!(p, 0x10 | 0x30 | 0x40);
        let is_ready = |p: usize| matches!(p, 0x10 | 0x30 | 0x50);

        // Oldest ready producer beyond NULL sentinel must NOT be crossed.
        let across_null = [0x10, 0x20, 0, 0x30, 0x50];
        assert_eq!(
            pick_fallback_in_segment(&across_null, Some(0x30), true, is_prod, is_ready),
            FallbackPick::None
        );

        // Oldest ready producer inside segment beats graphics-only fallback when promotable.
        let with_oldest = [0x10, 0x50, 0x30, 0];
        assert_eq!(
            pick_fallback_in_segment(&with_oldest, Some(0x30), true, is_prod, is_ready),
            FallbackPick::PromoteOldestProducer(2)
        );

        // When oldest producer cannot be promoted (e.g. window full), pick first ready graphics task.
        assert_eq!(
            pick_fallback_in_segment(&with_oldest, Some(0x30), false, is_prod, is_ready),
            FallbackPick::Graphics(1)
        );

        // Unready oldest producer is skipped in favor of ready graphics task.
        let unready_oldest = [0x10, 0x40, 0x50, 0];
        assert_eq!(
            pick_fallback_in_segment(&unready_oldest, Some(0x40), true, is_prod, is_ready),
            FallbackPick::Graphics(2)
        );
    }

    #[test]
    fn merge_wave_order_preserves_overlapping_unlanded_entries() {
        let mut pool = LoanPool::new();
        pool.arm([0xA0, 0xA1, 0xA2]);
        pool.merge_wave_order(
            &[PendingEntry { task: 0x100, order_word: 10 }],
            0,
        );
        // Overlapping wave arrives before 0x100 landed: must NOT discard 0x100!
        pool.merge_wave_order(
            &[
                PendingEntry { task: 0x200, order_word: 20 },
                PendingEntry { task: 0x100, order_word: 10 },
            ],
            0,
        );
        assert_eq!(pool.pending.len(), 2);
        assert_eq!(pool.oldest_unlanded().map(|e| e.task), Some(0x100));
    }

    #[test]
    fn sequence_waiter_prevents_lost_wake_and_relays_across_predicates() {
        let ch = WaitChannel::new();
        let before = ch.seq_load_seqcst();
        ch.signal_if_waiters();
        assert_eq!(ch.seq_load_seqcst(), before + 1);
        assert_eq!(ch.waiters.load(Acquire), 0);

        #[cfg(windows)]
        {
            let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
            assert!(!ev.is_null());
            ch.event.store(ev as usize, Release);

            // Pre-park wake: sequence already moved past `before`, must NOT sleep 50ms.
            let start = std::time::Instant::now();
            ch.wait_since(before, None);
            assert!(
                start.elapsed() < std::time::Duration::from_millis(25),
                "stale sequence must skip WaitForSingleObject and avoid 50ms stall"
            );

            // Reproduce the two-waiter, two-sequence auto-reset consumption race:
            // 1. Waiter A registers with seq_a and checks it matches, then pauses before kernel wait.
            let seq_a = ch.seq_load_seqcst();
            ch.waiters.fetch_add(1, SeqCst);
            assert_eq!(ch.seq.load(SeqCst), seq_a);
            // 2. Signal fires for Waiter A: seq advances to seq_b and auto-reset event is set.
            ch.signal_if_waiters();
            let seq_b = ch.seq_load_seqcst();
            assert_ne!(seq_a, seq_b);
            // 3. Waiter B enters wait_since(seq_b), consumes the auto-reset event (WAIT_OBJECT_0),
            //    sees seq == seq_b (unchanged!), and MUST relay SetEvent because waiters > 0.
            ch.wait_since(seq_b, None);
            // 4. Waiter A now enters kernel wait; it must wake immediately (<25ms), NOT stall 50ms.
            let a_start = std::time::Instant::now();
            let wait_res = unsafe { WaitForSingleObject(ev, LOAN_WAIT_MS) };
            let remaining = ch.waiters.fetch_sub(1, SeqCst).saturating_sub(1);
            assert_eq!(wait_res, 0, "Waiter A must receive relayed event");
            assert_eq!(remaining, 0);
            assert!(
                a_start.elapsed() < std::time::Duration::from_millis(25),
                "Waiter A must not stall 50ms after Waiter B consumed the auto-reset event"
            );

            ch.event.store(0, Release);
            unsafe { CloseHandle(ev) };
        }
        #[cfg(not(windows))]
        {
            ch.wait_since(before, None);
        }
    }

    #[test]
    fn validate_pool_ids_rejects_collisions_and_bad_tags() {
        let gfx = [0, 1, 2, 3, 4, 5, 6, 7];
        assert!(validate_pool_ids(&gfx, &[(1, 8, 8), (2, 9, 9), (3, 10, 10)]));
        assert!(!validate_pool_ids(&gfx, &[(1, 7, 8), (2, 9, 9), (3, 10, 10)]));
        assert!(!validate_pool_ids(&gfx, &[(1, 12, 8), (2, 9, 9), (3, 10, 10)]));
        assert!(!validate_pool_ids(&gfx, &[(1, 8, 7), (2, 9, 9), (3, 10, 10)]));
        assert!(!validate_pool_ids(&gfx, &[(1, 8, 8), (2, 9, 8), (3, 10, 10)]));
        assert!(!validate_pool_ids(&gfx, &[(0, 8, 8), (2, 9, 9), (3, 10, 10)]));
    }

    #[test]
    fn patch_bytes_and_rel32_targets_match_retail() {
        assert_eq!(ROUTER_POLL_OLD[5], 0xF9);
        assert_eq!(ROUTER_POLL_NEW[5], 0xFC);
        assert_eq!(ROUTER_WAIT_OLD[5], 0xF9);
        assert_eq!(ROUTER_WAIT_NEW[5], 0xFC);
        let call_target = |rva: u32, bytes: [u8; 5]| -> u32 {
            let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
            (rva as i64 + 5 + rel as i64) as u32
        };
        assert_eq!(call_target(KIND40_CALL_RVA, KIND40_CALL_OLD), 0x1F9_1A00);
        assert_eq!(call_target(INLINE_PHASE_CALL_RVA, INLINE_PHASE_CALL_OLD) as usize, PHASE_INVOKE_RVA);
        assert_eq!(call_target(CONSUMER_D940_CALL_RVA, CONSUMER_D940_CALL_OLD), 0x06B_6D90);
        assert_eq!(call_target(LIGHT_P78_CONSUMER_RVA, LIGHT_P78_CONSUMER_OLD), 0x326_DB40);
        assert_eq!(call_target(MGR_DESTROY_CALL_RVA, MGR_DESTROY_CALL_OLD) as usize, MGR_DESTROY_FN_RVA);
        // Common predicate entry + all 7 getter tail jumps to 0x522DDA0.
        assert_eq!(ASYNC_PRED_OLD, [0x56, 0x48, 0x83, 0xEC, 0x20]);
        for &(_, rva, bytes) in &PRED_GETTER_XREFS {
            assert_eq!(bytes[0], 0xE9);
            assert_eq!(call_target(rva, bytes), ASYNC_PRED_RVA);
        }
        // Kind 0x2: 4 unmodified marker sites + 14 local fallback call sites all target 0x522DD70.
        for &(_, rva, bytes) in K2_MARKER_SITES.iter().chain(K2_LOCAL_FALLBACK_SITES.iter()) {
            assert_eq!(bytes[0], 0xE8);
            assert_eq!(call_target(rva, bytes), K2_GETTER_RVA);
        }
    }

    #[test]
    fn byte_mismatch_rollback_restores_all_patch_sites_safely() {
        // Simulate partial patch across order ring + predicate + Stage 1 + 14 k2 local-fallback sites.
        let total_sites = 3 + 7 + 1 + K2_LOCAL_FALLBACK_SITES.len();
        let mut bufs: Vec<Vec<u8>> = (0..total_sites).map(|i| vec![(i as u8).wrapping_add(0x41); 16]).collect();
        let origs: Vec<Vec<u8>> = bufs.clone();
        let mut saved: Vec<SavedPatch> = bufs
            .iter_mut()
            .zip(origs.iter())
            .map(|(b, o)| {
                let addr = b.as_mut_ptr() as usize;
                b[0] = 0xE9;
                b[1..5].copy_from_slice(&0x1234_5678u32.to_le_bytes());
                b[5..].fill(0xCC);
                SavedPatch { addr, orig: o.clone() }
            })
            .collect();
        #[cfg(windows)]
        {
            unsafe { async_order_ring::rollback(&mut saved).expect("rollback verify must succeed") };
            for (b, o) in bufs.iter().zip(origs.iter()) {
                assert_eq!(b, o);
            }
            assert!(saved.is_empty());
            assert!(!async_order_ring::is_installed());
        }
        #[cfg(not(windows))]
        {
            assert_eq!(saved.len(), total_sites);
            saved.clear();
        }
    }

    #[test]
    fn hook_async_kind_enabled_defers_without_mid_wave_arming() {
        let _g = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_mask = ENABLED_MASK.swap(KIND_40 | KIND_1800 | KIND_400 | KIND_4000, AcqRel);
        let prev_state = STATE.swap(PoolState::WaitingForWorkers as u8, AcqRel);
        // Non-zero fake base proves neither hook calls ensure_armed_at_scheduler while waiting.
        let prev_base = BASE.swap(0x1000, AcqRel);
        let prev_early_40 = MODE_LATCH_CALLED_EARLY.swap(false, AcqRel);
        let prev_early_1800 = KIND1800_LATCH_CALLED_EARLY.swap(false, AcqRel);
        let prev_early_4000 = KIND4000_LATCH_CALLED_EARLY.swap(false, AcqRel);

        assert_eq!(hook_async_kind_enabled(KIND_400), 0);
        assert_eq!(hook_async_kind_enabled(KIND_800), 0);
        assert_eq!(hook_async_kind_enabled(KIND_1800), 0);
        assert_eq!(hook_async_kind_enabled(KIND_4000), 0);
        assert_eq!(hook_kind_40_enabled(), 0);
        assert_eq!(load_pool_state(), PoolState::WaitingForWorkers);
        assert!(MODE_LATCH_CALLED_EARLY.load(Acquire));
        assert!(KIND1800_LATCH_CALLED_EARLY.load(Acquire));
        assert!(KIND4000_LATCH_CALLED_EARLY.load(Acquire));

        ENABLED_MASK.store(prev_mask, Release);
        STATE.store(prev_state, Release);
        BASE.store(prev_base, Release);
        MODE_LATCH_CALLED_EARLY.store(prev_early_40, Release);
        KIND1800_LATCH_CALLED_EARLY.store(prev_early_1800, Release);
        KIND4000_LATCH_CALLED_EARLY.store(prev_early_4000, Release);
    }

    #[test]
    fn kind1800_latches_seed_respects_prereq_and_companion_rule() {
        let mut prereq = 0u8;
        let mut mode = 0u8;
        let mut companion = 1u8;
        let mut mirror = 0u8;

        // Not called early or mask missing 0x1800 -> no writes.
        unsafe {
            assert!(!seed_kind1800_bytes(&prereq, &mut mode, &mut companion, &mut mirror, KIND_1800, false));
            assert!(!seed_kind1800_bytes(&prereq, &mut mode, &mut companion, &mut mirror, KIND_40, true));
            assert_eq!((mode, companion, mirror), (0, 1, 0));

            // Called early with prereq == 0 -> all three stay/go 0.
            mode = 1;
            companion = 1;
            mirror = 1;
            assert!(!seed_kind1800_bytes(&prereq, &mut mode, &mut companion, &mut mirror, KIND_1800, true));
            assert_eq!((mode, companion, mirror), (0, 0, 0));

            // Called early with prereq == 1 -> mode & mirror seeded to 1; companion kept 0 until 0xCD84B0 runs.
            prereq = 1;
            companion = 1;
            assert!(seed_kind1800_bytes(&prereq, &mut mode, &mut companion, &mut mirror, ALLOWED_MASK, true));
            assert_eq!((mode, companion, mirror), (1, 0, 1));
        }
    }

    #[test]
    fn clear_mode_latches_clears_all_latched_kinds_including_1800() {
        let mut k40 = 1u8;
        let mut k01 = 1u8;
        let mut k04 = 1u8;
        let mut k1800_mode = 1u8;
        let mut k1800_companion = 1u8;
        let mut k1800_mirror = 1u8;
        let mut k4000 = 3u8;

        unsafe {
            // Unenabled kinds stay untouched.
            clear_mode_latches_ptrs(
                &mut k40,
                &mut k01,
                &mut k04,
                &mut k1800_mode,
                &mut k1800_companion,
                &mut k1800_mirror,
                &mut k4000,
                KIND_40,
                0,
                0,
            );
            assert_eq!(k40, 0);
            assert_eq!((k01, k04, k1800_mode, k1800_companion, k1800_mirror, k4000), (1, 1, 1, 1, 1, 3));

            // Full mask clears 0x40, restores 0x1 and 0x4, zeroes all three 0x1800 bytes, clears bit 0 of 0x4000.
            k40 = 1;
            clear_mode_latches_ptrs(
                &mut k40,
                &mut k01,
                &mut k04,
                &mut k1800_mode,
                &mut k1800_companion,
                &mut k1800_mirror,
                &mut k4000,
                ALLOWED_MASK,
                0,
                0,
            );
            assert_eq!((k40, k01, k04, k1800_mode, k1800_companion, k1800_mirror, k4000), (0, 0, 0, 0, 0, 0, 2));
        }
    }

    #[test]
    fn scoped_seam_bytes_and_rel32_targets_match_retail() {
        let sites = |mask| scoped_call_sites(mask).map(|(rva, _, _)| rva).collect::<Vec<_>>();
        assert_eq!(sites(0x5847), [0x43C4601, 0x1258B6C, 0xD3ADA7]);
        assert_eq!(sites(0x5C47), [0x43C4601, 0x1258B6C, 0xD3ADA7, 0x1305214]);
        let call_target = |rva: u32, bytes: [u8; 5]| -> u32 {
            let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
            rva.wrapping_add(5).wrapping_add(rel as u32)
        };
        assert_eq!(call_target(KIND04_LATCH_CALL_RVA, KIND04_LATCH_CALL_OLD) as usize, KIND4_GETTER_RVA);
        assert_eq!(KIND04_LATCH_MOV_OLD, [0x88, 0x05, 0xE1, 0xF0, 0x65, 0x04]);
        assert_eq!(call_target(P0B_BEGIN_CALL_RVA, P0B_BEGIN_CALL_OLD) as usize, P0B_BEGIN_FN_RVA);
        assert_eq!(call_target(P24_BEGIN_CALL_RVA, P24_BEGIN_CALL_OLD) as usize, P24_BEGIN_FN_RVA);
        assert_eq!(call_target(GFX_END_CALL_RVA, GFX_END_CALL_OLD) as usize, GFX_END_FN_RVA);
        assert_eq!(call_target(P0E_WRAP_CALL_RVA, P0E_WRAP_CALL_OLD) as usize, P0E_WRAP_FN_RVA);
        assert_eq!(P4E_CMP_OLD, [0x80, 0x3D, 0x25, 0xB9, 0xD1, 0x06, 0x01]);
        let stub = build_p4e_cmp_stub(0x1122_3344_5566_7788);
        assert_eq!(stub.len(), 23);
        assert_eq!(&stub[20..23], &[0x3C, 0x01, 0xC3]);
    }

    #[test]
    fn scoped_begin_end_pairing_blocks_double_begin_and_reports_skip() {
        let _guard = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut ctx = ScopedTaskCtx {
            task: 0x5001,
            gctx: 0x9001,
            order_word: 42,
            kind: ProducerKind::K4000,
            phase_id: PHASE_P0B,
            active_loan: None,
            scope_ran: false,
        };
        let mut acquires = 0u32;
        let first = scoped_begin_with(&mut ctx, |s| {
            acquires += 1;
            Some(ActiveLoan {
                slot: 0,
                async_ctx: 0xA000,
                gctx: s.gctx,
                task: s.task,
                order_word: s.order_word,
                is_pop_reservation: false,
            })
        });
        assert!(first);
        // Second begin in the same task MUST be blocked.
        let second = scoped_begin_with(&mut ctx, |_| {
            acquires += 1;
            None
        });
        assert!(!second);
        assert_eq!(acquires, 1);
        TLS_SCOPED_TASK.with(|cell| cell.set(Some(ctx)));
        assert!(take_scoped_loan_at_graphics_end(ctx.gctx.wrapping_add(1)).is_none());
        assert!(take_scoped_loan_at_graphics_end(ctx.gctx).is_some());
        assert!(take_scoped_loan_at_graphics_end(ctx.gctx).is_none());
        assert!(finish_scoped_task(ScopedTaskToken { task: ctx.task, phase_id: ctx.phase_id }));

        // If the inner scope never executed, finish_scoped_task returns false so caller calls complete_empty.
        let prev_state = STATE.swap(PoolState::Armed as u8, AcqRel);
        let prev_mask = ENABLED_MASK.swap(KIND_4000, AcqRel);
        let mut fake_phase = [0usize; 8];
        fake_phase[1] = 0x1000 + P0B_FN_RVA;
        fake_phase[3] = (PHASE_P0B as usize) << 32; // u32 at phase + 0x1C
        let mut fake_task = [0usize; 8];
        fake_task[0] = fake_phase.as_ptr() as usize;
        let tok = begin_scoped_task(0x1000, fake_task.as_ptr() as usize, 0x9001)
            .expect("P0B must produce scoped token");
        assert!(!finish_scoped_task(tok));
        STATE.store(prev_state, Release);
        ENABLED_MASK.store(prev_mask, Release);
    }

    #[test]
    fn scoped_waiters_bypass_pending_pop_reserve_and_order_by_order_word() {
        let mut pool = LoanPool::new();
        pool.arm([0xA1, 0xA2, 0xA3]);
        // Unstarted WholeTask entry at ow=10 sits in `pending` (would hold the reserve under old policy).
        pool.set_wave_order(&[PendingEntry { task: 0x100, order_word: 10 }], 0);
        // Occupy 2 of 3 slots (free == 1).
        let l1 = pool.try_acquire_counted(0x201, 20, 0, true).unwrap();
        let l2 = pool.try_acquire_counted(0x202, 21, 0, true).unwrap();
        assert_eq!(pool.free_count(), 1);
        // A running Scoped task (ow=50) MUST acquire the last slot despite unstarted pending task 0x100 (ow=10).
        let ls = pool.try_acquire_scoped(0x301, 50, 0, true).expect("scoped must not deadlock behind pending pop");
        assert_eq!(pool.in_use_count(), 3);
        assert_eq!(pool.peak_in_use, 3);
        // When full, register two scoped waiters: younger (ow=80) and older (ow=60).
        assert_eq!(pool.try_acquire_scoped(0x302, 80, 0, true), None);
        assert_eq!(pool.try_acquire_scoped(0x303, 60, 0, true), None);
        // Retry with record_denial=false does NOT inflate loan_exhausted.
        let before = pool.loan_exhausted;
        assert_eq!(pool.try_acquire_scoped(0x302, 80, 0, false), None);
        assert_eq!(pool.loan_exhausted, before);
        // Free 1 slot: younger scoped waiter (ow=80) MUST yield to older scoped waiter (ow=60).
        assert!(pool.release(ls.0, ls.1));
        assert_eq!(pool.try_acquire_scoped(0x302, 80, 0, false), None);
        let l_older = pool.try_acquire_scoped(0x303, 60, 0, false).expect("older scoped waiter goes first");
        // WholeTask (ow=10) yields when older scoped waiter still waits on last slot.
        assert!(pool.release(l_older.0, l_older.1));
        assert_eq!(pool.try_acquire_counted(0x100, 10, 0, false), None);
        let l_younger = pool.try_acquire_scoped(0x302, 80, 0, false).expect("remaining scoped waiter proceeds");
        assert!(pool.release(l_younger.0, l_younger.1));
        assert!(pool.release(l1.0, l1.1));
        assert!(pool.release(l2.0, l2.1));
        assert_eq!(pool.in_use_count(), 0);
        assert_eq!(pool.loan_acquire, pool.loan_return);
    }

    #[test]
    fn kind04_admits_p52_when_kind01_absent_and_uses_whole_task_mode() {
        let base = 0x1_4000_0000usize;
        let mask_44 = KIND_40 | KIND_04;
        assert_eq!(classify_producer_for_mask(mask_44, base, base + P52_FN_RVA, PHASE_P52), Some((ProducerKind::K4, PHASE_P52)));
        assert_eq!(classify_consumer_for_mask(mask_44, base, base + P52_FN_RVA, PHASE_P52), None);
        assert_eq!(loan_mode_for_phase(PHASE_P52), LoanMode::WholeTask);
        assert_eq!(loan_mode_for_phase(PHASE_P3A), LoanMode::WholeTask);
        assert_eq!(loan_mode_for_phase(PHASE_P0B), LoanMode::Scoped);
        assert_eq!(loan_mode_for_phase(PHASE_P24), LoanMode::Scoped);
        assert_eq!(loan_mode_for_phase(PHASE_P0E), LoanMode::Scoped);
        assert_eq!(loan_mode_for_phase(PHASE_P4E), LoanMode::Scoped);
        assert_eq!(loan_mode_for_phase(PHASE_P25), LoanMode::Scoped);
    }
    #[test]
    fn k4_x_ready_and_local_fb_bytes_match_retail() {
        let call_target = |rva: u32, bytes: [u8; 5]| -> u32 {
            let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
            rva.wrapping_add(5).wrapping_add(rel as u32)
        };
        for &(_, rva, bytes) in &K4_X_READY_SITES {
            assert_eq!(bytes[0], 0xE8);
            assert_eq!(call_target(rva, bytes) as usize, X_READY_FN_RVA);
        }
        assert_eq!(K4_LOCAL_FB_CALL_OLD[0], 0xE8);
        assert_eq!(
            call_target(K4_LOCAL_FB_CALL_RVA, K4_LOCAL_FB_CALL_OLD) as usize,
            KIND4_GETTER_RVA
        );
    }

    #[test]
    fn k4_ray_inputs_are_released_on_graphics_only_when_kind_4_is_lent() {
        let (rva, old, new) = k4_graphics_ray_input_release_patch(DEFAULT_MASK).unwrap();
        let rel = i32::from_le_bytes([old[1], old[2], old[3], old[4]]);
        assert_eq!(old[0], 0xE8);
        assert_eq!(rva.wrapping_add(5).wrapping_add(rel as u32), 0x006B_6D90);
        let xor_eax_eax = [0x31, 0xC0];
        let three_byte_nop = [0x0F, 0x1F, 0x00];
        assert_eq!(new[..2], xor_eax_eax);
        assert_eq!(new[2..], three_byte_nop);

        assert_eq!(k4_graphics_ray_input_release_patch(KIND_40 | KIND_04), Some((rva, old, new)));
        assert_eq!(k4_graphics_ray_input_release_patch(ALLOWED_MASK), Some((rva, old, new)));
        assert_eq!(k4_graphics_ray_input_release_patch(0), None);
        assert_eq!(k4_graphics_ray_input_release_patch(KIND_40 | KIND_1800), None);
        assert_eq!(k4_graphics_ray_input_release_patch(ALLOWED_MASK & !KIND_04), None);
    }

    mod lent_ray_return {
        use super::*;
        use std::cell::RefCell;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        const READ: u16 = 1;
        const WRITTEN: u16 = 5;
        const READ_WITH_DEPTH_TEST: u16 = 0x13;
        const BORROWED: u8 = 1;
        const HANDED_OVER: u8 = 0;
        const DEPTH: usize = 0;
        const RAY_OUTPUT: usize = 1;
        const IMAGE_BYTES: usize = 0x04E4_0000;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Event {
            Barrier { resource: usize, before: u16, after: u16 },
            Wait { fence: usize, graphics: usize },
        }

        #[derive(Default)]
        struct Title {
            tracked: [u16; 2],
            planes: [[u16; 2]; 2],
            wrong_before: [u32; 2],
            events: Vec<Event>,
        }

        thread_local! {
            static TITLE: RefCell<Title> = RefCell::default();
        }

        unsafe extern "system" fn barrier(
            _: *mut c_void,
            resource: *mut c_void,
            _: *const c_void,
            state: u16,
            _: u8,
        ) {
            let resource = resource as usize;
            TITLE.with_borrow_mut(|title| {
                let before = title.tracked[resource];
                if before == state {
                    return;
                }
                for plane in 0..2 {
                    title.wrong_before[plane] += u32::from(title.planes[resource][plane] != before);
                    title.planes[resource][plane] = state;
                }
                title.tracked[resource] = state;
                title.events.push(Event::Barrier { resource, before, after: state });
            });
        }

        unsafe extern "system" fn assume_state(
            _: *mut c_void,
            resource: *mut c_void,
            _: *const c_void,
            state: u16,
            _: u8,
        ) {
            TITLE.with_borrow_mut(|title| title.tracked[resource as usize] = state);
        }

        unsafe extern "system" fn ray_inputs(_: *mut c_void, sink: *mut StateSink) {
            let sink = unsafe { &*sink };
            for (resource, state, borrowed) in [(RAY_OUTPUT, WRITTEN, HANDED_OVER), (DEPTH, READ, BORROWED)] {
                unsafe { (sink.entry)(sink.target, resource as *mut c_void, std::ptr::null(), state, borrowed) };
            }
        }

        unsafe extern "system" fn returned(rays: *const *mut c_void, sink: *mut StateSink) {
            unsafe { ray_inputs(*rays, sink) };
            let sink = unsafe { &*sink };
            for resource in [RAY_OUTPUT, DEPTH] {
                unsafe {
                    (sink.entry)(sink.target, resource as *mut c_void, std::ptr::null(), READ, HANDED_OVER)
                };
            }
        }

        unsafe extern "system" fn transition(graphics: *mut c_void, rays: *const *mut c_void, list: StateListFn) {
            unsafe { list(rays, &mut StateSink { target: graphics, entry: barrier }) };
        }

        unsafe extern "system" fn wait(
            fence: *mut c_void,
            graphics: *mut c_void,
            rays: *const *mut c_void,
            list: StateListFn,
        ) {
            TITLE.with_borrow_mut(|title| {
                title.events.push(Event::Wait { fence: fence as usize, graphics: graphics as usize });
            });
            unsafe { list(rays, &mut StateSink { target: graphics, entry: assume_state }) };
        }

        fn title_image() -> usize {
            let base =
                unsafe { VirtualAlloc(std::ptr::null(), IMAGE_BYTES, MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
            assert_ne!(base, 0);
            for (rva, target) in [
                (RAY_INPUT_LIST_FN_RVA, ray_inputs as *const () as usize),
                (LIST_TRANSITION_FN_RVA, transition as *const () as usize),
                (LIST_WAIT_FN_RVA, wait as *const () as usize),
            ] {
                let mut jump = [0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xE0];
                jump[2..10].copy_from_slice(&target.to_le_bytes());
                let at = (base + rva) as *mut u8;
                unsafe {
                    assert!(!VirtualAlloc(at.cast(), jump.len(), MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
                    std::ptr::copy_nonoverlapping(jump.as_ptr(), at, jump.len());
                }
            }
            base
        }

        fn take_back_after_depth_moved(take_back: impl FnOnce(*const *mut c_void)) -> Title {
            TITLE.set(Title {
                tracked: [READ_WITH_DEPTH_TEST, WRITTEN],
                planes: [[READ_WITH_DEPTH_TEST; 2], [READ; 2]],
                ..Title::default()
            });
            let rays = std::ptr::null_mut();
            take_back(&rays);
            TITLE.take()
        }

        #[test]
        fn graphics_moves_borrowed_depth_itself_and_leaves_ray_outputs_to_compute() {
            let _guard = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let image = title_image();
            let previous_base = BASE.swap(image, AcqRel);
            let returns = K4_RAY_RETURNS.load(Relaxed);
            let (fence, graphics) = (0x40 as *mut c_void, 0x80 as *mut c_void);

            let title = take_back_after_depth_moved(|rays| unsafe {
                hook_kind_4_ray_return(fence, graphics, rays, returned);
            });
            let retail = take_back_after_depth_moved(|rays| unsafe { wait(fence, graphics, rays, returned) });

            BASE.store(previous_base, Release);
            assert_ne!(unsafe { VirtualFree(image as *mut _, 0, MEM_RELEASE) }, 0);

            let taken = Event::Wait { fence: 0x40, graphics: 0x80 };
            assert_eq!(
                title.events,
                [Event::Barrier { resource: DEPTH, before: READ_WITH_DEPTH_TEST, after: READ }, taken]
            );
            assert_eq!(title.wrong_before, [0; 2]);
            assert_eq!(title.tracked, [READ; 2]);
            assert_eq!(title.planes, [[READ; 2]; 2]);
            assert_eq!(K4_RAY_RETURNS.load(Relaxed) - returns, 1);

            assert_eq!(retail.events, [taken]);
            assert_eq!(retail.tracked[DEPTH], READ);
            assert_eq!(retail.planes[DEPTH], [READ_WITH_DEPTH_TEST; 2]);
        }

        #[test]
        fn return_call_site_targets_the_title_list_wait() {
            let old = K4_RAY_RETURN_WAIT_CALL_OLD;
            let rel = i32::from_le_bytes([old[1], old[2], old[3], old[4]]);
            assert_eq!(old[0], 0xE8);
            assert_eq!(
                K4_RAY_RETURN_WAIT_CALL_RVA.wrapping_add(5).wrapping_add(rel as u32) as usize,
                LIST_WAIT_FN_RVA
            );
        }
    }

    #[test]
    fn k4_frame_latch_false_when_x_false_keeps_lighting_on_graphics() {
        let _g = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(k4_frame_latch_value(ALLOWED_MASK, true, true, true));
        assert!(!k4_frame_latch_value(ALLOWED_MASK, true, true, false));
        assert!(!k4_frame_latch_value(ALLOWED_MASK, true, false, true));
        assert!(!k4_frame_latch_value(ALLOWED_MASK, false, true, true));
        assert!(!k4_frame_latch_value(0x5C43, true, true, true));

        let prev_mask = ENABLED_MASK.swap(ALLOWED_MASK, AcqRel);
        let prev_state = STATE.swap(PoolState::Armed as u8, AcqRel);
        let prev_base = BASE.swap(0, AcqRel);
        let prev_k4 = K4_FRAME_ACTIVE.swap(false, AcqRel);
        let prev_fb = K4_LOCAL_FALLBACKS.swap(0, AcqRel);

        // Under 0x5C47 with X == false (K4_FRAME_ACTIVE == false): pred(4), X sites, and backstop all return 0.
        assert_eq!(hook_async_kind_enabled(KIND_04), 0);
        assert_eq!(hook_async_kind_enabled(KIND_40 | KIND_04), 0);
        assert_eq!(hook_kind_4_x_ready(0), 0);
        assert_eq!(hook_kind_4_local_fallback(), 0);
        assert_eq!(K4_LOCAL_FALLBACKS.load(Acquire), 0);

        // When K4_FRAME_ACTIVE == true, pred(4) and X sites agree on 1.
        K4_FRAME_ACTIVE.store(true, Release);
        assert_eq!(hook_async_kind_enabled(KIND_04), 1);
        assert_eq!(hook_kind_4_x_ready(0), 1);
        // Without an owned pool context on this thread, 0x3375DB3 refuses and counts k4_local_fallbacks.
        assert_eq!(hook_kind_4_local_fallback(), 0);
        assert_eq!(K4_LOCAL_FALLBACKS.load(Acquire), 1);

        // Clearing latches (disarm) drops K4_FRAME_ACTIVE back to false immediately.
        K4_FRAME_ACTIVE.store(true, Release);
        unsafe { clear_mode_latches(0) };
        assert!(!K4_FRAME_ACTIVE.load(Acquire));

        ENABLED_MASK.store(prev_mask, Release);
        STATE.store(prev_state, Release);
        BASE.store(prev_base, Release);
        K4_FRAME_ACTIVE.store(prev_k4, Release);
        K4_LOCAL_FALLBACKS.store(prev_fb, Release);
    }

    #[test]
    fn k4_local_fallback_allows_owned_ctx_and_counts_unloaned() {
        assert_eq!(k4_local_fallback_decision(ALLOWED_MASK, true, true, true), (true, false));
        assert_eq!(k4_local_fallback_decision(ALLOWED_MASK, true, true, false), (false, true));
        assert_eq!(k4_local_fallback_decision(ALLOWED_MASK, true, false, false), (false, false));
        assert_eq!(k4_local_fallback_decision(ALLOWED_MASK, false, true, true), (false, false));
        assert_eq!(k4_local_fallback_decision(0x5C43, true, true, true), (false, false));
    }

    #[test]
    fn scoped_tasks_are_eligible_graphics_fallback() {
        // Head is a WholeTask producer (0x10), index 1 is a Scoped task (0x20) needing no pop-time loan.
        let entries = [0x10usize, 0x20, 0x30];
        let is_blocking_producer = |ptr: usize| ptr == 0x10;
        let pick = pick_fallback_in_segment(&entries, None, false, is_blocking_producer, |_| true);
        assert_eq!(pick, FallbackPick::Graphics(1));
    }

    #[test]
    fn p52_loan_counts_both_kinds_on_active_frames() {
        let _guard = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x1000;
        let previous_k4_active = K4_FRAME_ACTIVE.swap(false, AcqRel);
        let k1 = K1_LOANS.load(Relaxed);
        let k4 = K4_LOANS.load(Relaxed);
        let loans = PHASE_STATS[phase_stat_idx(PHASE_P52)].loans.load(Relaxed);

        for mask in [0x5847, 0x5C47] {
            let (kind, pid) =
                classify_producer_for_mask(mask, base, base + P52_FN_RVA, PHASE_P52).unwrap();
            assert_eq!(kind, ProducerKind::K1AndK4);
            K4_FRAME_ACTIVE.store(false, Release);
            record_kind_loan(kind, pid);
            K4_FRAME_ACTIVE.store(true, Release);
            record_kind_loan(kind, pid);
        }
        assert_eq!(K1_LOANS.load(Relaxed) - k1, 4);
        assert_eq!(K4_LOANS.load(Relaxed) - k4, 2);
        assert_eq!(PHASE_STATS[phase_stat_idx(PHASE_P52)].loans.load(Relaxed) - loans, 4);

        K4_FRAME_ACTIVE.store(previous_k4_active, Release);
    }

    #[test]
    fn k4_x_ready_hook_transparent_when_kind04_off_and_install_gated() {
        let _g = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_mask = ENABLED_MASK.swap(0x5C43, AcqRel);
        let prev_state = STATE.swap(PoolState::Armed as u8, AcqRel);
        let prev_base = BASE.swap(0, AcqRel);
        let prev_k4 = K4_FRAME_ACTIVE.swap(true, AcqRel);
        // With KIND_04 absent (0x5C43), hook_kind_4_x_ready never serves K4_FRAME_ACTIVE;
        // it forwards to retail 0x4FD8550 (base==0 returns 0 here without dereferencing).
        assert_eq!(hook_kind_4_x_ready(0), 0);
        assert_eq!(hook_async_kind_enabled(KIND_04), 0);
        // hook_kind_40_enabled also clears K4_FRAME_ACTIVE when KIND_04 is absent.
        assert_eq!(hook_kind_40_enabled(), 1);
        assert!(!K4_FRAME_ACTIVE.load(Acquire));
        ENABLED_MASK.store(prev_mask, Release);
        STATE.store(prev_state, Release);
        BASE.store(prev_base, Release);
        K4_FRAME_ACTIVE.store(prev_k4, Release);
    }
}

