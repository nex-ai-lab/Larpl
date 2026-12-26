//! Instructions of the console's processor that the host's may lack, done in
//! software.
//!
//! The title was compiled for the console's processor (Zen 2) and uses some
//! of its instructions that other processors do not have: `clzero`, `rdpru`,
//! `monitorx` and `mwaitx`, SSE4a's `extrq` and `insertq`, and `rdpid` and
//! `clwb`, which older processors lack. On a host without one, the
//! instruction raises an illegal-instruction exception; [`emulate`], called
//! by the crate's vectored handler on the faulting thread, does its work on
//! the thread's context and steps over it. Everything else is left to the
//! caller (`ud2`, the title's own trap, among it).
//!
//! The handler runs very often: the title zeroes memory with a `clzero` loop
//! all through a frame, one exception per 64-byte line. So that loop is
//! recognised and done whole in one exception, and Windows is asked as little
//! as possible. Whether memory may be written is asked once per region and
//! remembered per thread ([`Regions`]): a `VirtualQuery` walks the pages of
//! the region it answers for and takes milliseconds in the title's large
//! heaps. Whether the page after the faulting instruction's may be read, once
//! per instruction address ([`Answers`]). Nothing on the path of every
//! exception allocates or blocks.
//!
//! The decoding, the bit-field arithmetic and the loop's arithmetic touch no
//! Windows interface; the rest is compiled for Windows only.

mod insertq_thunk;

use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, OpKind, Register};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache, M128A};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOMBINE, PAGE_WRITECOPY, VirtualProtect, VirtualQuery,
};
#[cfg(windows)]
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessorNumber};

/// The host's page size: the faulting instruction's page is readable, the
/// next one need not be.
const PAGE: u64 = 0x1000;
/// The line `clzero` zeroes.
const LINE: u64 = 64;
/// The bytes decoded at `Rip`: the zeroing loop's four instructions at their
/// longest (15 bytes each).
const WINDOW: usize = 64;
/// The most bytes one exception zeroes in a loop; the loop resumes with the
/// next exception.
const ZERO_BUDGET: u64 = 1 << 30;
/// The answers a remembered region gives before it is forgotten, so that a
/// region freed or protected meanwhile does not stay writable for long.
const REGION_USES: u32 = 4096;
/// The answers a remembered next page gives before it is forgotten, so that
/// a page freed or protected meanwhile does not stay readable for long (#4362).
const ANSWER_USES: u32 = 4096;
/// The lengths a `clwb` with a memory operand can have.
const CLWB_LEN: std::ops::RangeInclusive<u64> = 4..=15;
/// The bytes left in the faulting instruction's page from which the caller
/// tells a `clwb` (it reads no further than the page).
const CALLER_READS: u64 = 15;
/// The emulated count from which every power of two is reported.
const REPORT_FROM: u64 = 1 << 16;

/// The arithmetic flags in RFLAGS.
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;
const ARITHMETIC: u32 = CF | PF | AF | ZF | SF | OF;

/// The instructions handled, by what they do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `clzero`; with an address-size prefix the address is EAX.
    Clzero {
        addr32: bool,
    },
    /// The title's zeroing loop at `Rip`: `clzero` (64-bit address), `add rax,
    /// 40h`, `cmp rax, limit`, `jb` back to the `clzero`. `limit` is a general
    /// register's number.
    ZeroLoop {
        limit: usize,
    },
    Rdpru,
    /// `rdpid`, into the general register of this number.
    Rdpid {
        reg: usize,
    },
    Monitorx,
    Mwaitx,
    /// `clwb`. `plain`: encoded as the caller's own handling knows it (`66`,
    /// a REX prefix or none, `0F AE`).
    Clwb {
        plain: bool,
    },
    /// SSE4a `extrq` on XMM register `dst`.
    Extrq {
        dst: usize,
        field: Field,
    },
    /// SSE4a `insertq` of XMM register `src`'s low bits into `dst`.
    Insertq {
        dst: usize,
        src: usize,
        field: Field,
    },
    /// A short jump where an instruction faulted: another thread put it over
    /// a `clwb` ([`jump_over`]) after this one faulted on it, so the thread
    /// resumes at the same address. Only the jump that function writes
    /// counts: two bytes, to the end of an instruction a `clwb` can be.
    Replaced,
}

/// Where an `extrq` or `insertq` takes its field's length and index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    /// The two immediates, length first.
    Immediate { len: u8, index: u8 },
    /// The source register: its low quadword for `extrq`, its high one for
    /// `insertq` (see [`field_of`]).
    Register(usize),
}

impl Op {
    /// The name in the log, and the bit that says it was logged once.
    fn kind(self) -> (&'static str, u32) {
        match self {
            Op::Clzero { .. } => ("clzero", 1 << 0),
            Op::ZeroLoop { .. } => ("clzero loop", 1 << 1),
            Op::Rdpru => ("rdpru", 1 << 2),
            Op::Rdpid { .. } => ("rdpid", 1 << 3),
            Op::Monitorx => ("monitorx", 1 << 4),
            Op::Mwaitx => ("mwaitx", 1 << 5),
            Op::Clwb { .. } => ("clwb", 1 << 6),
            Op::Extrq { .. } => ("extrq", 1 << 7),
            Op::Insertq { .. } => ("insertq", 1 << 8),
            Op::Replaced => ("replaced clwb", 1 << 9),
        }
    }
}

/// What the bytes at an address are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decoded {
    /// None: nothing of this module's.
    op: Option<Op>,
    /// The address after the instruction, or after the loop's `jb`.
    next: u64,
    /// The bytes ended before the answer was certain: the instruction at
    /// the address, or the loop that may follow a `clzero`, runs past them.
    short: bool,
}

/// What the bytes at `ip` are, decoded in 64-bit mode.
fn classify(bytes: &[u8], ip: u64) -> Decoded {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let ins = decoder.decode();
    let short = decoder.last_error() == DecoderError::NoMoreBytes;
    let next = ins.next_ip();
    let xmm = |i: u32| xmm_number(ins.op_register(i));
    let op = match ins.code() {
        Code::Clzeroq => match zero_loop(&mut decoder, ip) {
            Tail::Loop { limit, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoop { limit }),
                    next: end,
                    short: false,
                };
            }
            Tail::Not => Some(Op::Clzero { addr32: false }),
            Tail::Short => {
                return Decoded {
                    op: Some(Op::Clzero { addr32: false }),
                    next,
                    short: true,
                };
            }
        },
        Code::Clzerod => Some(Op::Clzero { addr32: true }),
        Code::Rdpru => Some(Op::Rdpru),
        Code::Rdpid_r64 => gpr_number(ins.op0_register()).map(|reg| Op::Rdpid { reg }),
        Code::Monitorxq | Code::Monitorxd => Some(Op::Monitorx),
        Code::Mwaitx => Some(Op::Mwaitx),
        Code::Clwb_m8 if ins.op0_kind() == OpKind::Memory => Some(Op::Clwb {
            plain: matches!(
                bytes,
                [0x66, 0x0f, 0xae, ..] | [0x66, 0x40..=0x4f, 0x0f, 0xae, ..]
            ),
        }),
        Code::Extrq_xmm_imm8_imm8 => xmm(0).map(|dst| Op::Extrq {
            dst,
            field: Field::Immediate {
                len: ins.immediate8(),
                index: ins.immediate8_2nd(),
            },
        }),
        Code::Extrq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Extrq {
                dst,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm_imm8_imm8 => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Immediate {
                    len: ins.immediate8(),
                    index: ins.immediate8_2nd(),
                },
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Jmp_rel8_64
            if ins.len() == 2 && CLWB_LEN.contains(&ins.near_branch_target().wrapping_sub(ip)) =>
        {
            Some(Op::Replaced)
        }
        // What replaces a wait or a zeroing loop (`LARP_PATCH_*=1|auto` on CPUs lacking
        // hardware clzero/mwaitx): another thread wrote it after this one faulted on the old bytes.
        Code::Jmp_rel32_64 | Code::Pause if patches_live() => Some(Op::Replaced),
        Code::Nop_rm32 if ins.len() == 3 && patches_live() => Some(Op::Replaced),
        _ => None,
    };
    Decoded { op, next, short }
}

/// What follows a `clzero`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// The zeroing loop, with its limit register's number and the address
    /// after its `jb`.
    Loop {
        limit: usize,
        end: u64,
    },
    Not,
    /// The bytes end before the loop could be told from other code.
    Short,
}

/// Whether the instructions after the `clzero` at `at` (the decoder is past
/// it) are the rest of the zeroing loop.
fn zero_loop(decoder: &mut Decoder<'_>, at: u64) -> Tail {
    // Each step decodes one instruction and checks it; the bytes running out
    // at any step leave the answer open.
    let mut next = || {
        let ins = decoder.decode();
        (decoder.last_error() != DecoderError::NoMoreBytes).then_some(ins)
    };
    let Some(add) = next() else {
        return Tail::Short;
    };
    let adds = matches!(
        add.code(),
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
    ) && add.op0_kind() == OpKind::Register
        && add.op0_register() == Register::RAX
        && add.try_immediate(1).is_ok_and(|v| v == LINE);
    if !adds {
        return Tail::Not;
    }
    let Some(cmp) = next() else {
        return Tail::Short;
    };
    let limit = match cmp.code() {
        Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
            if cmp.op0_kind() == OpKind::Register
                && cmp.op1_kind() == OpKind::Register
                && cmp.op0_register() == Register::RAX
                && cmp.op1_register() != Register::RAX =>
        {
            gpr_number(cmp.op1_register())
        }
        _ => None,
    };
    let Some(limit) = limit else { return Tail::Not };
    let Some(jb) = next() else { return Tail::Short };
    if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) && jb.near_branch_target() == at {
        Tail::Loop {
            limit,
            end: jb.next_ip(),
        }
    } else {
        Tail::Not
    }
}

/// A 64-bit general register's number in the encoding (RAX 0 to R15 15).
fn gpr_number(reg: Register) -> Option<usize> {
    reg.is_gpr64().then(|| reg.number())
}

/// An XMM register's number, for the 16 a context holds.
fn xmm_number(reg: Register) -> Option<usize> {
    (reg.is_xmm() && reg.number() < 16).then(|| reg.number())
}

/// The mask of a field of this length (six bits; 0 means 64).
fn field_mask(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// `extrq`: the field of `value` at `index`, moved down to bit 0 and
/// zero-extended. A field that runs past bit 63 gives the bits up to 63.
fn extrq(value: u64, len: u8, index: u8) -> u64 {
    (value >> (index & 63)) & field_mask(len)
}

/// `insertq`: `dst` with its field at `index` replaced by the low bits of
/// `src`. The bits of a field that would run past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u8, index: u8) -> u64 {
    let mask = field_mask(len);
    let at = index & 63;
    (dst & !(mask << at)) | ((src & mask) << at)
}

/// A field's length and index as a register holds them: bits 5:0 and 13:8
/// of the quadword (`extrq`'s source's low one, `insertq`'s source's high
/// one).
fn field_of(control: u64) -> (u8, u8) {
    ((control & 63) as u8, ((control >> 8) & 63) as u8)
}

/// The arithmetic flags of `cmp a, b` (of `a - b`).
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    let mut flags = 0;
    if a < b {
        flags |= CF;
    }
    if (r as u8).count_ones().is_multiple_of(2) {
        flags |= PF;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        flags |= AF;
    }
    if r == 0 {
        flags |= ZF;
    }
    if r >> 63 != 0 {
        flags |= SF;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        flags |= OF;
    }
    flags
}

/// A stretch of the zeroing loop's iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    /// Iterations run, 1 or more.
    iterations: u64,
    /// RAX after them.
    rax: u64,
    /// The arithmetic flags of the last one's `cmp`.
    flags: u32,
    /// That `cmp` found RAX below the limit: the loop goes on.
    more: bool,
}

/// The loop's next iterations from `rax`, `max` (1 or more) at most, as the
/// processor runs them: iteration k zeroes the line of `rax + 64k`, then
/// compares `rax + 64(k + 1)` with `limit`, going on while it is below. The
/// lines zeroed are the `iterations` lines from `rax`'s.
fn zero_loop_run(rax: u64, limit: u64, max: u64) -> Run {
    let start = u128::from(rax);
    let line = u128::from(LINE);
    // The iteration whose `cmp` first finds RAX not below, counted without
    // wrapping. RAX cannot wrap before it (a wrap passes every limit), only
    // at it: then the wrapped value is compared, as the processor does, and
    // the loop may go on from there.
    let until_end = (u128::from(limit).saturating_sub(start))
        .div_ceil(line)
        .max(1);
    let iterations = until_end.min(u128::from(max.max(1)));
    let after = (start + line * iterations) as u64;
    Run {
        iterations: iterations as u64,
        rax: after,
        flags: cmp_flags(after, limit),
        more: after < limit,
    }
}

/// Writable regions Windows named, remembered by a thread.
#[derive(Debug, Clone, Copy)]
struct Regions {
    /// Start, end, answers left (0: the slot is empty).
    slots: [(u64, u64, u32); 4],
    /// The slot the next region takes.
    next: usize,
}

impl Regions {
    const EMPTY: Regions = Regions {
        slots: [(0, 0, 0); 4],
        next: 0,
    };

    /// The end of a remembered region that holds `at`; each answer is one of
    /// the region's [`REGION_USES`].
    fn find(&mut self, at: u64) -> Option<u64> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(start, end, uses)| *uses > 0 && *start <= at && at < *end)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn remember(&mut self, start: u64, end: u64) {
        let i = self
            .slots
            .iter()
            .position(|s| s.2 == 0)
            .unwrap_or(self.next % self.slots.len());
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (start, end, REGION_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

/// Answers Windows gave a thread about the page after an instruction's: the
/// instruction's address, whether that page is readable, and the answers left
/// (0: the slot is empty).
#[derive(Debug, Clone, Copy)]
struct Answers {
    slots: [(u64, bool, u32); 4],
    next: usize,
}

impl Answers {
    const EMPTY: Answers = Answers {
        slots: [(0, false, 0); 4],
        next: 0,
    };

    /// A remembered answer for `at`; each answer is one of its
    /// [`ANSWER_USES`], after which the slot is forgotten and the caller
    /// asks Windows again rather than trusting an aged positive.
    fn get(&mut self, at: u64) -> Option<bool> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(a, _, uses)| *uses > 0 && *a == at)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn put(&mut self, at: u64, readable: bool) {
        let i = self.next % self.slots.len();
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (at, readable, ANSWER_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

#[cfg(windows)]
thread_local! {
    static REGIONS: std::cell::Cell<Regions> = const { std::cell::Cell::new(Regions::EMPTY) };
    static ANSWERS: std::cell::Cell<Answers> = const { std::cell::Cell::new(Answers::EMPTY) };
}

/// Exceptions handled (diagnostics).
#[cfg(windows)]
static EMULATED: AtomicU64 = AtomicU64::new(0);
/// Questions to Windows about memory (diagnostics).
#[cfg(windows)]
static QUERIES: AtomicU64 = AtomicU64::new(0);
/// Bytes the zeroing loops zeroed (diagnostics).
#[cfg(windows)]
static ZEROED: AtomicU64 = AtomicU64::new(0);
/// The kinds of [`Op`] logged once, by [`Op::kind`]'s bits.
#[cfg(windows)]
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// A thread is replacing a `clwb` (see [`jump_over`]).
#[cfg(windows)]
static REPLACING: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
pub(crate) fn configure() {
    insertq_thunk::configure();
}

/// Does the work of the instruction at `ctx.Rip` if it is one the console's
/// processor has and this one may lack. Returns -1
/// (`EXCEPTION_CONTINUE_EXECUTION`) when it did, `ctx` then holding the
/// state the instruction would have left; 0 when it did not, `ctx`
/// unchanged.
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
#[cfg(windows)]
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip;
    let mut bytes = [0u8; WINDOW];
    let room = (PAGE - (rip & (PAGE - 1))).min(WINDOW as u64) as usize;
    // SAFETY: `room` bytes from `Rip` stay inside its page, which the
    // processor fetched the instruction from.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), room) };
    let mut decoded = classify(bytes.get(..room).unwrap_or(&[]), rip);
    if decoded.short && room < WINDOW && next_page_readable(rip) {
        // SAFETY: the rest of the window lies in the page after `Rip`'s,
        // which Windows said is readable.
        unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), WINDOW) };
        decoded = classify(&bytes, rip);
    }
    let Some(op) = decoded.op else {
        return if insertq_thunk::resumes(rip) { -1 } else { 0 };
    };
    let timing = patches_timing();
    let began = if timing { now_ticks() } else { 0 };
    let len = (decoded.next.wrapping_sub(rip) as usize).min(WINDOW);
    // SAFETY: forwarded from the caller.
    if !unsafe { apply(ctx, op, decoded.next, bytes.get(..len).unwrap_or(&[])) } {
        return 0;
    }
    count_exception(op);
    if timing {
        time_exception(op, now_ticks().saturating_sub(began));
    }
    let (name, bit) = op.kind();
    if LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::info!(
            at = format_args!("{rip:#x}"),
            "console instruction: emulating {name}"
        );
    }
    let count = EMULATED.fetch_add(1, Relaxed) + 1;
    if count >= REPORT_FROM && count.is_power_of_two() {
        tracing::debug!(
            emulated = count,
            memory_queries = QUERIES.load(Relaxed),
            zeroed_mib = ZEROED.load(Relaxed) >> 20,
            "console instructions"
        );
    }
    -1
}

/// Does `op`'s work on `ctx`, `next` the address after it, `code` its bytes
/// (the whole loop for [`Op::ZeroLoop`]). False when it cannot be done
/// (memory that may not be written), `ctx` then unchanged.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn apply(ctx: &mut CONTEXT, op: Op, next: u64, code: &[u8]) -> bool {
    match op {
        Op::Clzero { addr32 } => {
            let address = if addr32 {
                ctx.Rax & 0xffff_ffff
            } else {
                ctx.Rax
            };
            let line = address & !(LINE - 1);
            if writable_end(line).is_none() {
                return false;
            }
            // SAFETY: the line lies in a region Windows said is writable
            // (lines are aligned, regions are whole pages).
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, LINE as usize) };
        }
        Op::ZeroLoop { limit } => {
            let Some(limit) = gpr(ctx, limit).map(|r| *r) else {
                return false;
            };
            // `LARP_PATCH_CLZERO`: replaced by plain stores (LIVE), the loop
            // does not fault again; this pass is still done here.
            match PATCH_CLZERO.load(Relaxed) {
                // SAFETY: the title's code, where the loop's `clzero` just faulted.
                LIVE => unsafe { patch_clzero(ctx.Rip, code) },
                REPORT => site_seen(SITES_ZERO, ctx.Rip, clzero_refusal(ctx.Rip, code).is_none()),
                _ => {}
            }
            // SAFETY: forwarded from the caller.
            return unsafe { zero(ctx, limit, next) };
        }
        Op::Rdpru => {
            // MPERF and APERF; any other register reads as zero.
            let value = if ctx.Rcx as u32 <= 1 {
                let mut count = 0i64;
                // SAFETY: writes the counter to a local.
                unsafe { QueryPerformanceCounter(&mut count) };
                count as u64
            } else {
                0
            };
            ctx.Rax = value & 0xffff_ffff;
            ctx.Rdx = value >> 32;
        }
        Op::Rdpid { reg } => {
            // SAFETY: no arguments; reads the thread's processor number.
            let processor = unsafe { GetCurrentProcessorNumber() };
            let Some(r) = gpr(ctx, reg) else { return false };
            *r = u64::from(processor);
        }
        Op::Monitorx | Op::Mwaitx => {
            // `LARP_PATCH_WAITS`: without a prefix (3 bytes) the instruction
            // is replaced by a wait for nothing, as the emulation is (LIVE).
            match PATCH_WAITS.load(Relaxed) {
                // SAFETY: the title's code, where the instruction just faulted.
                LIVE => unsafe { patch_wait(op, ctx.Rip, code) },
                REPORT => {
                    let fits = code.len() == 3 && !crosses_block(ctx.Rip, 3);
                    site_seen(SITES_WAIT, ctx.Rip, fits);
                }
                _ => {}
            }
            if op == Op::Mwaitx {
                std::hint::spin_loop();
            }
        }
        Op::Clwb { plain } => {
            let len = next.saturating_sub(ctx.Rip) as usize;
            // SAFETY: the instruction's bytes, which the processor fetched.
            let replaced = unsafe { jump_over(ctx.Rip, len) };
            // One that stays faults at every execution, and the title
            // writes whole buffers back with a loop of them: the caller
            // does such a loop in one exception, so it is left to the
            // caller wherever the caller knows it: in its plain encoding,
            // with enough of the page left for the caller to read.
            if !replaced && plain && PAGE - (ctx.Rip & (PAGE - 1)) >= CALLER_READS {
                return false;
            }
        }
        Op::Extrq { dst, field } => {
            // SAFETY: an exception's context carries the XMM registers.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(src) => match xmm.get(src) {
                    Some(s) => field_of(s.Low),
                    None => return false,
                },
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: extrq(d.Low, len, index),
                High: 0,
            };
        }
        Op::Insertq { dst, src, field } => {
            if let Field::Immediate { len, index } = field {
                unsafe { insertq_thunk::patch(ctx.Rip, next, dst, src, len, index) };
            }
            // SAFETY: as above.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let Some(&s) = xmm.get(src) else { return false };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(_) => field_of(s.High as u64),
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: insertq(d.Low, s.Low, len, index),
                High: 0,
            };
        }
        Op::Replaced => return true,
    }
    ctx.Rip = next;
    true
}

/// The zeroing loop at `ctx.Rip`, `end` the address after its `jb`: runs
/// it to its end, region by region, or until a line that may not be written
/// or [`ZERO_BUDGET`]; then `Rip` stays at the `clzero` and the loop goes on
/// from there (with a fault of the processor's own at a line it may not
/// write). False when not even the first line may be written.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn zero(ctx: &mut CONTEXT, limit: u64, end: u64) -> bool {
    let mut rax = ctx.Rax;
    let mut flags = None;
    let mut zeroed = 0u64;
    let mut done = false;
    while zeroed < ZERO_BUDGET {
        let line = rax & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            break;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(rax, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` lines from `line`'s, which fit in the
        // writable region that holds it.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax;
        flags = Some(run.flags);
        if !run.more {
            done = true;
            break;
        }
    }
    let Some(flags) = flags else { return false };
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | flags;
    if done {
        ctx.Rip = end;
    }
    true
}

/// The general register of this number in `ctx`.
#[cfg(windows)]
fn gpr(ctx: &mut CONTEXT, number: usize) -> Option<&mut u64> {
    Some(match number {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        15 => &mut ctx.R15,
        _ => return None,
    })
}

/// What Windows says of the region that holds `at`.
#[cfg(windows)]
fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    QUERIES.fetch_add(1, Relaxed);
    // SAFETY: the structure is plain data, which VirtualQuery fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: asks about an address, any address, into a local.
    (unsafe { VirtualQuery(at as *const _, &mut info, size) } != 0).then_some(info)
}

/// The end of the writable region that holds `at`, or None if `at` may not
/// be written. Writable: committed, read-write or execute-read-write (a
/// caching modifier aside; a guard page is not). Asks Windows only when the
/// thread remembers no such region.
#[cfg(windows)]
fn writable_end(at: u64) -> Option<u64> {
    let remembered = REGIONS.try_with(|r| {
        let mut regions = r.get();
        let end = regions.find(at);
        r.set(regions);
        end
    });
    if let Ok(Some(end)) = remembered {
        return Some(end);
    }
    let info = query(at)?;
    let protect = info.Protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if info.State != MEM_COMMIT || (protect != PAGE_READWRITE && protect != PAGE_EXECUTE_READWRITE)
    {
        return None;
    }
    let start = info.BaseAddress as u64;
    let end = start.saturating_add(info.RegionSize as u64);
    let _ = REGIONS.try_with(|r| {
        let mut regions = r.get();
        regions.remember(start, end);
        r.set(regions);
    });
    Some(end)
}

/// Whether the page after the one holding `rip` is readable, asked once per
/// address and thread.
#[cfg(windows)]
fn next_page_readable(rip: u64) -> bool {
    let remembered = ANSWERS.try_with(|a| {
        let mut answers = a.get();
        let readable = answers.get(rip);
        a.set(answers);
        readable
    });
    if let Ok(Some(readable)) = remembered {
        return readable;
    }
    let page = (rip & !(PAGE - 1)).wrapping_add(PAGE);
    let readable = query(page).is_some_and(|info| {
        let readable = [
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        info.State == MEM_COMMIT
            && info.Protect & PAGE_GUARD == 0
            && readable.contains(&(info.Protect & 0xff))
    });
    let _ = ANSWERS.try_with(|a| {
        let mut answers = a.get();
        answers.put(rip, readable);
        a.set(answers);
    });
    readable
}

/// Puts a short jump to the next instruction over the first two bytes of
/// the `len`-byte instruction at `at`, so that a `clwb` there does not fault
/// again. Another thread may be running the same code, so the two bytes
/// change in one atomic store, which it sees whole or not at all (one that
/// faulted before it finds the jump and resumes: [`Op::Replaced`]). One
/// thread replaces at a time, so that each gives the page back
/// the protection it found. False where any of this cannot be had: the
/// instruction is as it was.
///
/// # Safety
/// `len` bytes at `at` are code of the process.
#[cfg(windows)]
unsafe fn jump_over(at: u64, len: usize) -> bool {
    let Some(Ok(displacement)) = len.checked_sub(2).map(i8::try_from) else {
        return false;
    };
    let was = unsafe { (at as *const [u8; 2]).read_unaligned() };
    unsafe { rewrite(at, &was, &[0xeb, displacement as u8]) }.is_ok()
}

// ---------------------------------------------------------------------------
// CPUID-aware console instruction patching (CLZERO loops & MONITORX/MWAITX)
// Console instruction patching with hardware CPUID
// detection so AMD Zen CPUs (which execute CLZERO & MWAITX natively) skip
// patching with zero overhead, while Intel / non-Zen CPUs auto-patch on first
// fault instead of taking thousands of #UD exceptions per second.
// ---------------------------------------------------------------------------

const OFF: u8 = 0;
const REPORT: u8 = 1;
const LIVE: u8 = 2;

static PATCH_CLZERO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(OFF);
static PATCH_WAITS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(OFF);
static PATCH_MODES: [&std::sync::atomic::AtomicU8; 2] = [&PATCH_CLZERO, &PATCH_WAITS];

fn patches_live() -> bool {
    PATCH_MODES
        .iter()
        .any(|m| m.load(std::sync::atomic::Ordering::Relaxed) == LIVE)
}

#[cfg(windows)]
fn patches_timing() -> bool {
    PATCH_MODES.iter().any(|m| m.load(Relaxed) == REPORT)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Host {
    clzero: bool,
    mwaitx: bool,
    sse4a: bool,
    clwb: bool,
    rdpid: bool,
    rdpru: bool,
}

impl Host {
    const ALL: Host = Host {
        clzero: true,
        mwaitx: true,
        sse4a: true,
        clwb: true,
        rdpid: true,
        rdpru: true,
    };
}

#[cfg(target_arch = "x86_64")]
fn host_features() -> Host {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    let max = __cpuid(0).eax;
    let max_ext = __cpuid(0x8000_0000).eax;
    let ext1 = if max_ext >= 0x8000_0001 { __cpuid(0x8000_0001).ecx } else { 0 };
    let ext8 = if max_ext >= 0x8000_0008 { __cpuid(0x8000_0008).ebx } else { 0 };
    let (leaf7_ebx, leaf7_ecx) = if max >= 7 {
        let leaf = __cpuid_count(7, 0);
        (leaf.ebx, leaf.ecx)
    } else {
        (0, 0)
    };
    Host {
        clzero: ext8 & 1 != 0,
        mwaitx: ext1 & (1 << 29) != 0,
        sse4a: std::is_x86_feature_detected!("sse4a"),
        clwb: leaf7_ebx & (1 << 24) != 0,
        rdpid: leaf7_ecx & (1 << 22) != 0,
        rdpru: ext8 & (1 << 4) != 0,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn host_features() -> Host {
    Host {
        clzero: false,
        mwaitx: false,
        sse4a: false,
        clwb: false,
        rdpid: false,
        rdpru: false,
    }
}

/// Resolves `LARP_PATCH_CLZERO` / `LARP_PATCH_WAITS` with CPUID-aware `auto`
/// default: when unset or `auto`, enables `LIVE` only when the CPU lacks
/// hardware support for that instruction.
fn resolve_patch_mode(env_val: Option<&str>, has_hw_support: bool) -> u8 {
    match env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => OFF,
        Some("report") => REPORT,
        Some("1" | "on" | "true" | "live") => LIVE,
        _ => {
            if has_hw_support {
                OFF
            } else {
                LIVE
            }
        }
    }
}

fn console_handler_needed(host: Host, modes: [u8; 2]) -> bool {
    host != Host::ALL || modes.iter().any(|&m| m != OFF)
}

#[cfg(windows)]
static STARTED: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static SUMMARISED: AtomicBool = AtomicBool::new(false);
const PERIOD_LIVE: std::time::Duration = std::time::Duration::from_secs(60);
const PERIOD_REPORT: std::time::Duration = std::time::Duration::from_secs(5);
const LOUD_RATE: f64 = 100.0;

/// Initializes CPUID-aware console instruction patching before title code runs.
/// On AMD Zen CPUs (which support `clzero` and `monitorx`/`mwaitx` in hardware),
/// `auto` leaves both patches off with zero stub memory allocated and no timer
/// thread. On Intel or older CPUs lacking them, `auto` patches loops/waits on
/// first fault so they never fault again.
#[cfg(windows)]
pub fn patches_start(image: usize) -> fn() {
    let host = host_features();
    let mode = |name: &str, hw: bool| resolve_patch_mode(std::env::var(name).ok().as_deref(), hw);
    let zero = mode("LARP_PATCH_CLZERO", host.clzero);
    let waits = mode("LARP_PATCH_WAITS", host.mwaitx);
    let modes = [zero, waits];
    if !console_handler_needed(host, modes) {
        tracing::info!(
            ?host,
            "console instruction patches: skipped (hardware support present or disabled)"
        );
        return log_exit_summary;
    }
    if zero == LIVE {
        match near(image as u64) {
            Some(room) => ROOM_AT.store(room, Relaxed),
            None => tracing::warn!(
                "console instruction patches: no room for replacements near the title (refused, counted)"
            ),
        }
    }
    for (cell, m) in PATCH_MODES.iter().zip(modes) {
        cell.store(m, Relaxed);
    }
    let mut frequency = 0i64;
    // SAFETY: writes the frequency to a local.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency) };
    TICKS_PER_SECOND.store(frequency.max(1) as u64, Relaxed);
    let _ = START.set(now_ticks());
    STARTED.store(true, Relaxed);
    crate::crash::handle_console_insns_first();
    let report = modes.contains(&REPORT);
    let (period, loud, label) = if report {
        (PERIOD_REPORT, 0.0, "5 s")
    } else {
        (PERIOD_LIVE, LOUD_RATE, "60 s")
    };
    let _ = std::thread::Builder::new()
        .name("larp-console-patches".into())
        .spawn(move || {
            let mut since = Snap::now();
            loop {
                std::thread::sleep(period);
                let now = Snap::now();
                if exceptions_per_second(&since, &now) > loud {
                    tracing::info!("{}", patches_line(label, &since, &now));
                }
                since = now;
            }
        });
    unsafe extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn at_exit() {
        let _ = std::panic::catch_unwind(log_exit_summary);
    }
    // SAFETY: registers a function of ours with the C runtime.
    unsafe { atexit(at_exit) };
    let name = |m: u8| ["off", "report", "1"][usize::from(m).min(2)];
    tracing::info!(
        ?host,
        clzero = name(zero),
        waits = name(waits),
        room = format_args!("{:#x}", ROOM_AT.load(Relaxed)),
        "console instruction patches: on"
    );
    log_exit_summary
}

#[cfg(not(windows))]
pub fn patches_start(_image: usize) -> fn() {
    log_exit_summary
}

/// Logs the whole run's console instruction exceptions, patches and refusals once.
#[cfg(windows)]
pub fn log_exit_summary() {
    if !STARTED.load(Relaxed) || SUMMARISED.swap(true, Relaxed) {
        return;
    }
    tracing::info!(
        "{}",
        patches_line("at exit (whole run)", &Snap::zero(), &Snap::now())
    );
}

#[cfg(not(windows))]
pub fn log_exit_summary() {}

const KINDS: usize = 10;
const KIND_REPLACED: usize = KINDS - 1;
#[cfg(windows)]
const KIND_NAMES: [&str; KINDS] = [
    "clzero",
    "clzero loop",
    "rdpru",
    "rdpid",
    "monitorx",
    "mwaitx",
    "clwb",
    "extrq",
    "insertq",
    "replaced meanwhile",
];
#[cfg(windows)]
static BY_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
#[cfg(windows)]
static TICKS_BY_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
#[cfg(windows)]
static TICKS_MOST: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static TICKS_PER_SECOND: AtomicU64 = AtomicU64::new(1);

#[cfg(windows)]
fn now_ticks() -> u64 {
    let mut t = 0i64;
    // SAFETY: writes the counter to a local.
    unsafe { QueryPerformanceCounter(&mut t) };
    t as u64
}

fn kind_index(op: Op) -> usize {
    (op.kind().1.trailing_zeros() as usize).min(KINDS - 1)
}

#[cfg(windows)]
fn count_exception(op: Op) {
    BY_KIND[kind_index(op)].fetch_add(1, Relaxed);
}

#[cfg(windows)]
fn time_exception(op: Op, ticks: u64) {
    TICKS_BY_KIND[kind_index(op)].fetch_add(ticks, Relaxed);
    TICKS_MOST.fetch_max(ticks, Relaxed);
}

#[cfg(windows)]
const SITES_ZERO: usize = 0;
#[cfg(windows)]
const SITES_WAIT: usize = 1;
#[cfg(windows)]
const SITE_KINDS: usize = 2;
#[cfg(windows)]
const SITE_SLOTS: usize = 512;
#[cfg(windows)]
static SITES: [[AtomicU64; SITE_SLOTS]; SITE_KINDS] =
    [const { [const { AtomicU64::new(0) }; SITE_SLOTS] }; SITE_KINDS];
#[cfg(windows)]
static SITE_COUNTS: [[AtomicU64; 3]; SITE_KINDS] =
    [const { [const { AtomicU64::new(0) }; 3] }; SITE_KINDS];

#[cfg(windows)]
fn site_seen(kind: usize, at: u64, ok: bool) {
    let Some(table) = SITES.get(kind) else { return };
    let key = at | (u64::from(ok) << 63);
    let mut i = (at.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize % SITE_SLOTS;
    for _ in 0..SITE_SLOTS {
        let slot = &table[i];
        match slot.compare_exchange(0, key, Relaxed, Relaxed) {
            Ok(_) => {
                SITE_COUNTS[kind][0].fetch_add(1, Relaxed);
                if ok {
                    SITE_COUNTS[kind][1].fetch_add(1, Relaxed);
                }
                return;
            }
            Err(held) if held & !(1 << 63) == at => return,
            Err(_) => i = (i + 1) % SITE_SLOTS,
        }
    }
}

const REFUSALS: usize = 6;
const R_BYTES: usize = 0;
const R_CROSSES: usize = 1;
const R_REACH: usize = 2;
const R_FULL: usize = 3;
const R_BUSY: usize = 4;
const R_CHANGED: usize = 5;
#[cfg(windows)]
const REFUSAL_NAMES: [&str; REFUSALS] = [
    "bytes not as expected",
    "crosses 16 aligned bytes",
    "no room within reach",
    "room full",
    "another thread replacing",
    "bytes changed or page not writable",
];
#[cfg(windows)]
static REFUSED: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];
#[cfg(windows)]
static REFUSED_AT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
#[cfg(windows)]
static REFUSED_TAKEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static FIRST_PATCHED: [AtomicU64; SITE_KINDS] = [const { AtomicU64::new(0) }; SITE_KINDS];

#[cfg(windows)]
fn refuse(kind: usize, reason: usize, at: u64) {
    site_seen(kind, at, false);
    REFUSED[reason.min(REFUSALS - 1)].fetch_add(1, Relaxed);
    let i = REFUSED_TAKEN.fetch_add(1, Relaxed);
    if let Some(slot) = REFUSED_AT.get(i) {
        slot.store(at | ((reason as u64) << 56), Relaxed);
    }
}

#[cfg(windows)]
fn patched(kind: usize, at: u64) {
    site_seen(kind, at, true);
    SITE_COUNTS[kind][2].fetch_add(1, Relaxed);
    let _ = FIRST_PATCHED[kind].compare_exchange(0, at, Relaxed, Relaxed);
}

#[cfg(windows)]
static ROOM_AT: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static ROOM_USED: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
const ROOM_LEN: u64 = 1 << 20;
const STUB_SLOT: u64 = 96;
const JUMP_LEN: u64 = 5;
const FETCH_BLOCK: u64 = 16;
const CACHE_LINE: u64 = 64;

#[cfg(windows)]
fn near(at: u64) -> Option<u64> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000u64)
        .step_by(0x10_0000)
        .flat_map(|d| [at.checked_sub(d), at.checked_add(d)])
        .flatten()
        .find_map(|place| {
            // SAFETY: reserves free memory at that address or fails.
            let got = unsafe {
                VirtualAlloc(
                    place as *const _,
                    ROOM_LEN as usize,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            } as u64;
            (got != 0).then_some(got)
        })
}

#[cfg(windows)]
fn wait_patch(op: Op) -> Option<[u8; 3]> {
    match op {
        Op::Monitorx => Some([0x0f, 0x1f, 0x00]),
        Op::Mwaitx => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

fn jump(at: u64, to: u64) -> Option<[u8; 5]> {
    let rel = i32::try_from((to as i64).wrapping_sub((at as i64).wrapping_add(5))).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

fn crosses_block(at: u64, len: u64) -> bool {
    (at & (FETCH_BLOCK - 1)) + len > FETCH_BLOCK
}

fn word_for(at: u64) -> u64 {
    at.min((at & !(CACHE_LINE - 1)) + CACHE_LINE - 8)
}

fn with_bytes(word: u64, offset: usize, new: &[u8]) -> Option<u64> {
    let mut bytes = word.to_le_bytes();
    bytes.get_mut(offset..offset + new.len())?.copy_from_slice(new);
    Some(u64::from_le_bytes(bytes))
}

fn clzero_stub(at: u64, stub: u64, cmp: [u8; 3]) -> Option<([u8; STUB_SLOT as usize], usize)> {
    let against_rax = match cmp {
        [0x48 | 0x4c, 0x39, modrm] => modrm & 0xc7 == 0xc0 && (cmp[0] == 0x4c || modrm != 0xc0),
        [0x48 | 0x49, 0x3b, modrm] => modrm & 0xf8 == 0xc0 && (cmp[0] == 0x49 || modrm != 0xc0),
        _ => false,
    };
    if !against_rax {
        return None;
    }
    fn put(code: &mut [u8], n: &mut usize, bytes: &[u8]) {
        if let Some(to) = code.get_mut(*n..*n + bytes.len()) {
            to.copy_from_slice(bytes);
        }
        *n += bytes.len();
    }
    let mut code = [0u8; STUB_SLOT as usize];
    let mut n = 0;
    put(&mut code, &mut n, &[0x51]); // push rcx
    put(&mut code, &mut n, &[0x48, 0x89, 0xc1]); // mov rcx, rax
    put(&mut code, &mut n, &[0x48, 0x83, 0xe1, 0xc0]); // and rcx, -64
    for k in 0..8u8 {
        put(&mut code, &mut n, &[0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    put(&mut code, &mut n, &[0x59]); // pop rcx
    put(&mut code, &mut n, &[0x48, 0x83, 0xc0, 0x40]); // add rax, 40h
    put(&mut code, &mut n, &cmp);
    let back = i8::try_from(-(n as i64 + 2)).ok()?;
    put(&mut code, &mut n, &[0x72, back as u8]); // jb stub start
    let end = stub + n as u64;
    put(&mut code, &mut n, &jump(end, at + 12)?); // jmp after loop
    (n <= code.len()).then_some((code, n))
}

fn clzero_refusal(at: u64, code: &[u8]) -> Option<usize> {
    let &[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, x, y, z, 0x72, 0xf4] = code else {
        return Some(R_BYTES);
    };
    if clzero_stub(at, at, [x, y, z]).is_none() {
        return Some(R_BYTES);
    }
    crosses_block(at, JUMP_LEN).then_some(R_CROSSES)
}

#[cfg(windows)]
struct Replacing;

#[cfg(windows)]
impl Replacing {
    fn take() -> Option<Replacing> {
        (!REPLACING.swap(true, std::sync::atomic::Ordering::Acquire)).then_some(Replacing)
    }
}

#[cfg(windows)]
impl Drop for Replacing {
    fn drop(&mut self) {
        REPLACING.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(windows)]
unsafe fn patch_clzero(at: u64, code: &[u8]) {
    if let Some(reason) = clzero_refusal(at, code) {
        return refuse(SITES_ZERO, reason, at);
    }
    let (Some(was), [_, _, _, _, _, _, _, x, y, z, ..]) = (code.first_chunk::<5>(), code) else {
        return refuse(SITES_ZERO, R_BYTES, at);
    };
    let cmp = [*x, *y, *z];
    // SAFETY: forwarded from caller; the jump executes the equivalent zeroing loop.
    let placed = unsafe {
        place_stub(at, was, |slot| {
            clzero_stub(at, slot, cmp).map(|(body, n)| (body, n, 0))
        })
    };
    match placed {
        Ok(()) => patched(SITES_ZERO, at),
        Err(reason) => refuse(SITES_ZERO, reason, at),
    }
}

#[cfg(windows)]
unsafe fn place_stub<const S: usize>(
    at: u64,
    was: &[u8; 5],
    build: impl FnOnce(u64) -> Option<([u8; S], usize, usize)>,
) -> Result<(), usize> {
    if crosses_block(at, JUMP_LEN) {
        return Err(R_CROSSES);
    }
    let room = ROOM_AT.load(Relaxed);
    if room == 0 || jump(at, room).is_none() || jump(at, room + ROOM_LEN).is_none() {
        return Err(R_REACH);
    }
    let Some(_held) = Replacing::take() else {
        return Err(R_BUSY);
    };
    if unsafe { (at as *const [u8; 5]).read_unaligned() } != *was {
        return Err(R_CHANGED);
    }
    let offset = ROOM_USED.fetch_add(S as u64, Relaxed);
    if offset + S as u64 > ROOM_LEN {
        return Err(R_FULL);
    }
    let slot = room + offset;
    let (body, n, entry) = build(slot).ok_or(R_BYTES)?;
    let to_stub = jump(at, slot + entry as u64).ok_or(R_REACH)?;
    // SAFETY: our own stub room, written and flushed before the jump is patched in.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), slot as *mut u8, n.min(S));
        FlushInstructionCache(GetCurrentProcess(), slot as *const _, n);
    }
    unsafe { rewrite_held(at, was, &to_stub) }
}

#[cfg(windows)]
unsafe fn patch_wait(op: Op, at: u64, code: &[u8]) {
    let (&[a, b, c], Some(new)) = (code, wait_patch(op)) else {
        return refuse(SITES_WAIT, R_BYTES, at);
    };
    // SAFETY: forwarded from caller; replaces monitorx/mwaitx with nop/pause.
    match unsafe { rewrite(at, &[a, b, c], &new) } {
        Ok(()) => patched(SITES_WAIT, at),
        Err(reason) => refuse(SITES_WAIT, reason, at),
    }
}

#[cfg(windows)]
unsafe fn rewrite(at: u64, was: &[u8], new: &[u8]) -> Result<(), usize> {
    let Some(_held) = Replacing::take() else {
        return Err(R_BUSY);
    };
    unsafe { rewrite_held(at, was, new) }
}

#[cfg(windows)]
unsafe fn rewrite_held(at: u64, was: &[u8], new: &[u8]) -> Result<(), usize> {
    let len = new.len();
    if len == 0 || len > 8 || was.len() != len {
        return Err(R_BYTES);
    }
    if crosses_block(at, len as u64) {
        return Err(R_CROSSES);
    }
    let word = word_for(at);
    let here = (at - word) as usize..(at - word) as usize + len;
    let mut old = 0;
    let done = unsafe {
        if VirtualProtect(word as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            false
        } else {
            let mut now = compare_exchange_8(word, 0, 0);
            let done = loop {
                let bytes = now.to_le_bytes();
                let current = &bytes[here.clone()];
                if current == new {
                    break true;
                }
                let Some(next) = (current == was)
                    .then(|| with_bytes(now, here.start, new))
                    .flatten()
                else {
                    break false;
                };
                let seen = compare_exchange_8(word, now, next);
                if seen == now {
                    break true;
                }
                now = seen;
            };
            VirtualProtect(word as *const _, 8, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), word as *const _, 8);
            done
        }
    };
    if done { Ok(()) } else { Err(R_CHANGED) }
}

#[cfg(windows)]
unsafe fn compare_exchange_8(at: u64, current: u64, new: u64) -> u64 {
    let seen: u64;
    unsafe {
        std::arch::asm!(
            "lock cmpxchg qword ptr [{at}], {new}",
            at = in(reg) at,
            new = in(reg) new,
            inout("rax") current => seen,
            options(nostack),
        );
    }
    seen
}

#[cfg(windows)]
struct Snap {
    at: u64,
    kinds: [u64; KINDS],
    ticks: [u64; KINDS],
    queries: u64,
}

#[cfg(windows)]
impl Snap {
    fn now() -> Snap {
        Snap {
            at: now_ticks(),
            kinds: BY_KIND.each_ref().map(|c| c.load(Relaxed)),
            ticks: TICKS_BY_KIND.each_ref().map(|c| c.load(Relaxed)),
            queries: QUERIES.load(Relaxed),
        }
    }
    fn zero() -> Snap {
        Snap {
            at: START.get().copied().unwrap_or(0),
            kinds: [0; KINDS],
            ticks: [0; KINDS],
            queries: 0,
        }
    }
    fn seconds_to(&self, to: &Snap) -> f64 {
        let tps = TICKS_PER_SECOND.load(Relaxed).max(1) as f64;
        (to.at.saturating_sub(self.at) as f64 / tps).max(1e-3)
    }
}

#[cfg(windows)]
fn exceptions_per_second(from: &Snap, to: &Snap) -> f64 {
    let n: u64 = (0..KINDS)
        .filter(|&i| i != KIND_REPLACED)
        .map(|i| to.kinds[i].saturating_sub(from.kinds[i]))
        .sum();
    n as f64 / from.seconds_to(to)
}

#[cfg(windows)]
static START: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

#[cfg(windows)]
fn patches_line(label: &str, from: &Snap, to: &Snap) -> String {
    let _ = START.get_or_init(now_ticks);
    let tps = TICKS_PER_SECOND.load(Relaxed).max(1) as f64;
    let seconds = from.seconds_to(to);
    let mode = |m: &std::sync::atomic::AtomicU8| {
        ["off", "report", "1"][usize::from(m.load(Relaxed)).min(2)]
    };
    let kinds: Vec<String> = (0..KINDS)
        .filter(|&i| to.kinds[i] > from.kinds[i])
        .map(|i| {
            format!(
                "{} {:.0}",
                KIND_NAMES[i],
                (to.kinds[i] - from.kinds[i]) as f64 / seconds
            )
        })
        .collect();
    let ticks: u64 = (0..KINDS)
        .map(|i| to.ticks[i].saturating_sub(from.ticks[i]))
        .sum();
    let handler = if patches_timing() {
        format!(
            "handler {:.3} ms a second (longest one {:.1} us since the start)",
            ticks as f64 / tps * 1e3 / seconds,
            TICKS_MOST.load(Relaxed) as f64 / tps * 1e6,
        )
    } else {
        "handler time not measured".to_owned()
    };
    let sites = |k: usize, what: &str| {
        let [seen, able, done] = SITE_COUNTS[k].each_ref().map(|c| c.load(Relaxed));
        let first = FIRST_PATCHED[k].load(Relaxed);
        format!(
            "{what} seen {seen} (could be replaced {able}, replaced {done}{})",
            if first != 0 {
                format!(", first at {first:#x}")
            } else {
                String::new()
            }
        )
    };
    let refused: Vec<String> = (0..REFUSALS)
        .filter_map(|i| {
            let n = REFUSED[i].load(Relaxed);
            (n != 0).then(|| format!("{} {n}", REFUSAL_NAMES[i]))
        })
        .collect();
    let first_refused: Vec<String> = REFUSED_AT
        .iter()
        .map(|c| c.load(Relaxed))
        .filter(|&v| v != 0)
        .map(|v| {
            format!(
                "{:#x} ({})",
                v & ((1 << 56) - 1),
                REFUSAL_NAMES[((v >> 56) as usize).min(REFUSALS - 1)]
            )
        })
        .collect();
    format!(
        "console instruction patches (LARP_PATCH_CLZERO={}, LARP_PATCH_WAITS={}) {label}: \
         exceptions a second by kind: {}; {handler}; memory queries a second {:.1} (since the start {}); \
         places: {}; {}; refused: {}; first refused: {}; replacement room {:#x}, {} of {} bytes used",
        mode(&PATCH_CLZERO),
        mode(&PATCH_WAITS),
        if kinds.is_empty() {
            "none".to_owned()
        } else {
            kinds.join(", ")
        },
        to.queries.saturating_sub(from.queries) as f64 / seconds,
        to.queries,
        sites(SITES_ZERO, "zeroing loops"),
        sites(SITES_WAIT, "waits (monitorx/mwaitx)"),
        if refused.is_empty() {
            "none".to_owned()
        } else {
            refused.join(", ")
        },
        if first_refused.is_empty() {
            "none".to_owned()
        } else {
            first_refused.join(", ")
        },
        ROOM_AT.load(Relaxed),
        ROOM_USED.load(Relaxed).min(ROOM_LEN),
        ROOM_LEN,
    )
}

#[cfg(test)]
pub(crate) fn test_globals() -> std::sync::MutexGuard<'static, ()> {
    static GLOBALS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GLOBALS.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod patch_tests {
    use super::*;

    const LOOP_39: [u8; 12] = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4,
    ];
    const LOOP_3B: [u8; 12] = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x3b, 0xc2, 0x72, 0xf4,
    ];

    fn with_cmp(cmp: [u8; 3]) -> [u8; 12] {
        let mut code = LOOP_39;
        code[7..10].copy_from_slice(&cmp);
        code
    }

    #[test]
    fn cpuid_auto_skips_when_hardware_supports_insn_and_enables_otherwise() {
        assert_eq!(resolve_patch_mode(None, true), OFF);
        assert_eq!(resolve_patch_mode(Some("auto"), true), OFF);
        assert_eq!(resolve_patch_mode(Some("0"), true), OFF);
        assert_eq!(resolve_patch_mode(Some("1"), true), LIVE);
        assert_eq!(resolve_patch_mode(Some("live"), true), LIVE);
        assert_eq!(resolve_patch_mode(Some("report"), true), REPORT);
        assert_eq!(resolve_patch_mode(None, false), LIVE);
        assert_eq!(resolve_patch_mode(Some("auto"), false), LIVE);
        assert_eq!(resolve_patch_mode(Some("0"), false), OFF);
        assert_eq!(resolve_patch_mode(Some("off"), false), OFF);
        assert_eq!(resolve_patch_mode(Some("report"), false), REPORT);
    }

    #[test]
    fn zen_hosts_need_no_handler_and_every_missing_feature_does() {
        let auto = |hw: bool| resolve_patch_mode(None, hw);
        let zen = Host::ALL;
        assert!(!console_handler_needed(zen, [auto(zen.clzero), auto(zen.mwaitx)]));
        assert!(console_handler_needed(zen, [OFF, LIVE]));
        assert!(console_handler_needed(zen, [REPORT, OFF]));
        let missing: [fn(&mut Host); 6] = [
            |h| h.clzero = false,
            |h| h.mwaitx = false,
            |h| h.sse4a = false,
            |h| h.clwb = false,
            |h| h.rdpid = false,
            |h| h.rdpru = false,
        ];
        for lose in missing {
            let mut host = Host::ALL;
            lose(&mut host);
            assert!(console_handler_needed(host, [OFF, OFF]), "{host:?}");
        }
    }

    #[test]
    fn zeroing_loops_take_both_cmp_encodings_and_refuse_only_fetch_block_crossings() {
        for code in [LOOP_39, LOOP_3B, with_cmp([0x4c, 0x39, 0xc0]), with_cmp([0x49, 0x3b, 0xc0])] {
            for offset in 0..64u64 {
                let at = 0x1000 + offset;
                let expected = (offset % 16 + 5 > 16).then_some(R_CROSSES);
                assert_eq!(clzero_refusal(at, &code), expected, "{code:02x?} at {offset}");
            }
            let (stub, n) = clzero_stub(0x1000, 0x2000, [code[7], code[8], code[9]]).unwrap();
            assert_eq!(n, 87);
            assert_eq!(&stub[77..80], &code[7..10]);
        }
        assert_eq!(clzero_refusal(0x100b, &LOOP_3B), None);
        assert_eq!(clzero_refusal(0x100c, &LOOP_3B), Some(R_CROSSES));
        for against_itself in [[0x48, 0x39, 0xc0], [0x48, 0x3b, 0xc0]] {
            assert_eq!(clzero_refusal(0x1000, &with_cmp(against_itself)), Some(R_BYTES));
        }
        for other in [[0x48, 0x3b, 0xd0], [0x48, 0x39, 0xd1], [0x4c, 0x3b, 0xc0], [0x49, 0x39, 0xc0]] {
            assert_eq!(clzero_refusal(0x1000, &with_cmp(other)), Some(R_BYTES), "{other:02x?}");
        }
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
        assert_eq!(jump(0x1000, 0x1000), Some([0xe9, 0xfb, 0xff, 0xff, 0xff]));
    }

    #[test]
    fn rewritten_words_cover_the_bytes_inside_their_fetch_block() {
        for offset in 0..64u64 {
            for len in 1..=8u64 {
                let at = 0x7000 + offset;
                if crosses_block(at, len) {
                    assert!(offset % 16 + len > 16);
                    continue;
                }
                let word = word_for(at);
                assert!(word <= at && at + len <= word + 8, "{offset} {len}");
                assert_eq!(word & !(CACHE_LINE - 1), at & !(CACHE_LINE - 1));
                let new = [0xab; 8];
                let patched = with_bytes(0, (at - word) as usize, &new[..len as usize]).unwrap();
                for (i, b) in patched.to_le_bytes().iter().enumerate() {
                    let inside = (word + i as u64) >= at && (word + i as u64) < at + len;
                    assert_eq!(*b, if inside { 0xab } else { 0 });
                }
            }
        }
    }
}

#[cfg(all(test, windows))]
mod exec_tests {
    use super::*;
    use core::arch::x86_64::__m128i;
    use windows_sys::Win32::System::Memory::{MEM_RESERVE, VirtualAlloc};

    const ARENA_PAGES: u64 = 16;
    const PAGE_SIZE: u64 = 0x1_0000;
    pub(super) const RET: u8 = 0xc3;
    pub(super) const ARITHMETIC_SET: u64 = 0x202 | ARITHMETIC as u64;
    pub(super) const ARITHMETIC_CLEAR: u64 = 0x202;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct Machine {
        pub(super) xmm: [u128; 16],
        pub(super) gpr: [u64; 9],
        pub(super) flags: u64,
    }

    #[repr(align(16))]
    struct Context(CONTEXT);

    pub(super) struct Random(pub(super) u64);

    impl Random {
        pub(super) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn wide(&mut self) -> u128 {
            u128::from(self.next()) << 64 | u128::from(self.next())
        }
        pub(super) fn machine(&mut self, flags: u64) -> Machine {
            Machine {
                xmm: std::array::from_fn(|_| self.wide()),
                gpr: std::array::from_fn(|_| self.next()),
                flags,
            }
        }
    }

    fn arena() -> u64 {
        static ARENA: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *ARENA.get_or_init(|| {
            let base = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    (ARENA_PAGES * PAGE_SIZE) as usize,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            } as u64;
            assert_ne!(base, 0);
            let room = near(base).expect("room near the test arena");
            ROOM_AT.store(room, Relaxed);
            base
        })
    }

    pub(super) fn page(index: u64) -> u64 {
        assert!(index < ARENA_PAGES);
        arena() + index * PAGE_SIZE
    }

    pub(super) fn write(at: u64, bytes: &[u8]) {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
        }
    }

    fn read<const N: usize>(at: u64) -> [u8; N] {
        unsafe { (at as *const [u8; N]).read_unaligned() }
    }

    pub(super) fn run(site: u64, machine: &Machine) -> Machine {
        let mut m = *machine;
        let mut x: [__m128i; 16] = unsafe { std::mem::transmute(m.xmm) };
        unsafe {
            std::arch::asm!(
                "push {flags}",
                "popfq",
                "call {site}",
                "pushfq",
                "pop {flags}",
                site = in(reg) site,
                flags = inout(reg) m.flags,
                inout("xmm0") x[0],
                inout("xmm1") x[1],
                inout("xmm2") x[2],
                inout("xmm3") x[3],
                inout("xmm4") x[4],
                inout("xmm5") x[5],
                inout("xmm6") x[6],
                inout("xmm7") x[7],
                inout("xmm8") x[8],
                inout("xmm9") x[9],
                inout("xmm10") x[10],
                inout("xmm11") x[11],
                inout("xmm12") x[12],
                inout("xmm13") x[13],
                inout("xmm14") x[14],
                inout("xmm15") x[15],
                inout("rax") m.gpr[0],
                inout("rcx") m.gpr[1],
                inout("rdx") m.gpr[2],
                inout("rsi") m.gpr[3],
                inout("rdi") m.gpr[4],
                inout("r8") m.gpr[5],
                inout("r9") m.gpr[6],
                inout("r10") m.gpr[7],
                inout("r11") m.gpr[8],
            );
        }
        m.xmm = unsafe { std::mem::transmute::<[__m128i; 16], [u128; 16]>(x) };
        m
    }

    fn reference(op: Op, machine: &Machine) -> Machine {
        let mut m = *machine;
        match op {
            Op::Extrq { dst, field } => {
                let (len, index) = match field {
                    Field::Immediate { len, index } => (len, index),
                    Field::Register(src) => field_of(m.xmm[src] as u64),
                };
                m.xmm[dst] = u128::from(extrq(m.xmm[dst] as u64, len, index));
            }
            Op::Insertq { dst, src, field } => {
                let s = m.xmm[src];
                let (len, index) = match field {
                    Field::Immediate { len, index } => (len, index),
                    Field::Register(_) => field_of((s >> 64) as u64),
                };
                m.xmm[dst] = u128::from(insertq(m.xmm[dst] as u64, s as u64, len, index));
            }
            _ => unreachable!(),
        }
        m
    }

    fn decoded(code: &[u8], at: u64) -> Op {
        let mut window = [0x90u8; WINDOW];
        window[..code.len()].copy_from_slice(code);
        let d = classify(&window, at);
        assert_eq!(d.next, at + code.len() as u64);
        d.op.unwrap()
    }

    fn context(at: u64, machine: &Machine) -> Box<Context> {
        let mut ctx = Box::new(Context(unsafe { std::mem::zeroed() }));
        ctx.0.Rip = at;
        let regs = unsafe { &mut ctx.0.Anonymous.FltSave.XmmRegisters };
        for (r, &v) in regs.iter_mut().zip(&machine.xmm) {
            *r = M128A { Low: v as u64, High: (v >> 64) as i64 };
        }
        ctx
    }

    fn xmm_of(ctx: &Context) -> [u128; 16] {
        let regs = unsafe { &ctx.0.Anonymous.FltSave.XmmRegisters };
        std::array::from_fn(|i| u128::from(regs[i].Low) | u128::from(regs[i].High as u64) << 64)
    }

    #[test]
    fn the_harness_sees_a_clobbered_register_or_flag() {
        let _globals = test_globals();
        let site = page(1);
        let start = Random(7).machine(ARITHMETIC_SET);
        write(site, &[RET]);
        assert_eq!(run(site, &start), start, "a bare return changes nothing");
        let clobbers: [&[u8]; 4] = [
            &[0x66, 0x0f, 0xef, 0xff, RET],
            &[0x66, 0x45, 0x0f, 0xef, 0xff, RET],
            &[0x48, 0x83, 0xc0, 0x00, RET],
            &[0x48, 0xff, 0xc1, RET],
        ];
        for code in clobbers {
            write(site, code);
            assert_ne!(run(site, &start), start, "{code:02x?}");
        }
    }

    #[test]
    fn rewrites_land_whole_at_every_offset_and_never_across_a_fetch_block() {
        let _globals = test_globals();
        let line = page(1) + 0x400;
        let pattern: [u8; 192] = std::array::from_fn(|i| i as u8 ^ 0x5a);
        for len in [2usize, 3, 5] {
            for offset in 0..64u64 {
                write(line - 64, &pattern);
                let at = line + offset;
                let was: Vec<u8> = read::<8>(at)[..len].to_vec();
                let new: Vec<u8> = (0..len).map(|i| 0xe0 + i as u8).collect();
                let wrong: Vec<u8> = was.iter().map(|b| b ^ 1).collect();
                let refused = unsafe { rewrite(at, &wrong, &new) };
                let result = unsafe { rewrite(at, &was, &new) };
                let mut expected = pattern;
                if offset % 16 + len as u64 > 16 {
                    assert_eq!(refused, Err(R_CROSSES));
                    assert_eq!(result, Err(R_CROSSES), "{len} at {offset}");
                } else {
                    assert_eq!(refused, Err(R_CHANGED));
                    assert_eq!(result, Ok(()), "{len} at {offset}");
                    let start = 64 + offset as usize;
                    expected[start..start + len].copy_from_slice(&new);
                }
                assert_eq!(read::<192>(line - 64), expected, "{len} at {offset}");
            }
        }
    }

    std::arch::global_asm!(
        ".text",
        ".p2align 4",
        ".globl larp_test_insertq_site",
        "larp_test_insertq_site:",
        ".byte 0xf2, 0x41, 0x0f, 0x78, 0xc1, 0x08, 0x10",
        "ret",
        ".p2align 4",
        ".byte 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90",
        ".globl larp_test_insertq_crossing",
        "larp_test_insertq_crossing:",
        ".byte 0xf2, 0x0f, 0x78, 0xca, 0x08, 0x10",
        "ret",
    );

    unsafe extern "C" {
        fn larp_test_insertq_site();
        fn larp_test_insertq_crossing();
    }

    #[test]
    fn an_insertq_in_image_code_becomes_a_call_to_its_thunk_where_it_first_faults() {
        let _globals = test_globals();
        insertq_thunk::configure();
        let site = larp_test_insertq_site as *const () as u64;
        let insertq = [0xf2, 0x41, 0x0f, 0x78, 0xc1, 0x08, 0x10];
        assert_eq!(read::<7>(site), insertq);
        let op = decoded(&insertq, site);
        let start = Random(0x1234_5678).machine(ARITHMETIC_SET);
        let expected = reference(op, &start);
        let mut ctx = context(site, &start);
        assert_eq!(unsafe { emulate(&mut ctx.0) }, -1);
        assert_eq!(ctx.0.Rip, site + 7);
        assert_eq!(xmm_of(&ctx), expected.xmm);
        assert_eq!(read::<1>(site), [0xe8], "a call to the thunk");
        assert_eq!(read::<2>(site + 5), [0x66, 0x90], "a nop over the rest");
        assert_eq!(run(site, &start), expected);
        let other = Random(99).machine(ARITHMETIC_CLEAR);
        assert_eq!(run(site, &other), reference(op, &other));
        let mut again = context(site, &start);
        assert_eq!(unsafe { emulate(&mut again.0) }, -1, "a thread that faulted before the call");
        assert_eq!(again.0.Rip, site, "resumes at the call");
        assert_eq!(xmm_of(&again), start.xmm);

        let crossing = larp_test_insertq_crossing as *const () as u64;
        let bytes = [0xf2, 0x0f, 0x78, 0xca, 0x08, 0x10];
        assert_eq!(crossing % 16, 11);
        let mut ctx = context(crossing, &start);
        assert_eq!(unsafe { emulate(&mut ctx.0) }, -1);
        assert_eq!(ctx.0.Rip, crossing + 6);
        assert_eq!(xmm_of(&ctx), reference(decoded(&bytes, crossing), &start).xmm);
        assert_eq!(read::<6>(crossing), bytes, "across 16 bytes it stays emulated");
    }

    #[test]
    fn sse4a_outside_an_image_or_in_register_form_stays_emulated() {
        let _globals = test_globals();
        insertq_thunk::configure();
        let start = Random(3).machine(ARITHMETIC_SET);
        let base = page(2);
        let forms: [&[u8]; 4] = [
            &[0xf2, 0x41, 0x0f, 0x78, 0xc1, 0x08, 0x10],
            &[0x66, 0x41, 0x0f, 0x78, 0xc1, 0x08, 0x04],
            &[0xf2, 0x45, 0x0f, 0x79, 0xca],
            &[0x66, 0x0f, 0x79, 0xca],
        ];
        for (i, code) in forms.into_iter().enumerate() {
            let site = base + 0x100 * i as u64;
            write(site, code);
            let mut ctx = context(site, &start);
            assert_eq!(unsafe { emulate(&mut ctx.0) }, -1);
            assert_eq!(ctx.0.Rip, site + code.len() as u64);
            assert_eq!(xmm_of(&ctx), reference(decoded(code, site), &start).xmm, "{code:02x?}");
            assert_eq!(&read::<7>(site)[..code.len()], code, "{code:02x?} left in place");
        }
    }

    fn zeroing_loop() -> [u8; 12] {
        [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x3b, 0xc2, 0x72, 0xf4]
    }

    #[test]
    fn a_zeroing_loop_comparing_with_3b_is_replaced_and_its_stub_zeroes_the_same() {
        let _globals = test_globals();
        PATCH_CLZERO.store(LIVE, Relaxed);
        let base = page(3);
        let buffer = page(4);
        let filled = [0xaa_u8; 512];
        let looped: Vec<u8> = [&zeroing_loop()[..], &[RET]].concat();
        let site = base + 0x10b;
        let crossing = base + 0x20c;
        let native_site = base + 0x800;
        write(site, &looped);
        write(crossing, &looped);
        write(native_site, &looped);
        let mut start = Random(99).machine(ARITHMETIC_CLEAR);
        start.gpr[0] = buffer;
        start.gpr[2] = buffer + 256;
        for at in [site, crossing] {
            write(buffer, &filled);
            let mut ctx = context(at, &start);
            ctx.0.Rax = buffer;
            ctx.0.Rdx = buffer + 256;
            assert_eq!(unsafe { emulate(&mut ctx.0) }, -1);
            assert_eq!(ctx.0.Rip, at + 12);
            assert_eq!(ctx.0.Rax, buffer + 256);
            assert_eq!(read::<256>(buffer), [0; 256]);
        }
        assert_eq!(read::<1>(site), [0xe9], "patched inside its 16 bytes");
        assert_eq!(read::<12>(crossing), zeroing_loop(), "a jump across 16 bytes is refused");
        write(buffer, &filled);
        let patched = run(site, &start);
        assert_eq!(read::<256>(buffer), [0; 256]);
        assert_eq!(read::<256>(buffer + 256), [0xaa; 256]);
        assert_eq!(patched.gpr[0], buffer + 256);
        if host_features().clzero {
            write(buffer, &filled);
            let native = run(native_site, &start);
            assert_eq!(patched, native);
            assert_eq!(read::<256>(buffer), [0; 256]);
        }
        PATCH_CLZERO.store(OFF, Relaxed);
    }

    #[test]
    fn a_clwb_inside_its_fetch_block_is_jumped_over_and_one_across_is_left_to_the_caller() {
        let _globals = test_globals();
        let clwb = [0x66, 0x0f, 0xae, 0x30];
        let site = page(5) + 0x107;
        write(site, &[&clwb[..], &[RET]].concat());
        let mut start = Random(5).machine(ARITHMETIC_SET);
        start.gpr[0] = page(6);
        let mut ctx = context(site, &start);
        ctx.0.Rax = page(6);
        assert_eq!(unsafe { emulate(&mut ctx.0) }, -1);
        assert_eq!(ctx.0.Rip, site + 4);
        assert_eq!(read::<4>(site), [0xeb, 0x02, 0xae, 0x30]);
        assert_eq!(run(site, &start), start);

        let across = page(5) + 0x20f;
        write(across, &[&clwb[..], &[RET]].concat());
        let mut ctx = context(across, &start);
        assert_eq!(unsafe { emulate(&mut ctx.0) }, 0);
        assert_eq!(ctx.0.Rip, across);
        assert_eq!(read::<4>(across), clwb);
    }

    #[test]
    fn a_host_with_every_instruction_starts_nothing() {
        let _globals = test_globals();
        let host = host_features();
        println!("host {host:?}");
        let auto = [host.clzero, host.mwaitx].map(|hw| resolve_patch_mode(None, hw));
        assert_eq!(console_handler_needed(host, auto), host != Host::ALL);
        let unset = ["LARP_PATCH_CLZERO", "LARP_PATCH_WAITS"]
            .iter()
            .all(|name| std::env::var_os(name).is_none());
        if host != Host::ALL || !unset || STARTED.load(Relaxed) {
            println!("not a host with every instruction and no overrides; start not exercised");
            return;
        }
        let used = ROOM_USED.load(Relaxed);
        let modes = PATCH_MODES.map(|m| m.load(Relaxed));
        let summary = patches_start(0);
        assert!(!STARTED.load(Relaxed));
        assert_eq!(ROOM_USED.load(Relaxed), used);
        assert_eq!(PATCH_MODES.map(|m| m.load(Relaxed)), modes);
        summary();
        assert!(!SUMMARISED.load(Relaxed), "nothing to summarise when nothing started");
    }
}
