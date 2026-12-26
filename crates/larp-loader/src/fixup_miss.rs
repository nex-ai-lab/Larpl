use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::Foundation::EXCEPTION_BREAKPOINT;
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};

use crate::hooks::FixupSite;

const CHUNKS_AT: usize = 0x10;
const CHUNK_BYTES: usize = 0x18;
const CHUNKS_SAID: usize = 16;
const CALLER_RETURN_SLOT: usize = 0x40;

static TRAP: AtomicUsize = AtomicUsize::new(0);
static CALLER_RETURN: AtomicUsize = AtomicUsize::new(0);
static REPORTED: AtomicBool = AtomicBool::new(false);

/// Arms the report of a streamed resource whose pointer falls outside its
/// map, said before the title stops at its fixup trap (1.0.2.1 only);
/// `LARP_FIXUP_MISS_REPORT=0` leaves it off.
pub fn report_fixup_misses(base: usize, hash: &blake3::Hash) {
    if !crate::crash::default_on(std::env::var("LARP_FIXUP_MISS_REPORT").ok().as_deref()) {
        tracing::info!("resource fixup report: off (LARP_FIXUP_MISS_REPORT=0)");
        return;
    }
    match crate::hooks::fixup_miss_site(base, hash) {
        FixupSite::Found { trap, caller_return } => {
            CALLER_RETURN.store(caller_return, Relaxed);
            TRAP.store(trap, Relaxed);
        }
        FixupSite::OtherBuild => {}
        FixupSite::Moved => {
            tracing::warn!("resource fixup report: the code at the title's fixup trap is not the known build's; not armed")
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Registers {
    rcx: usize,
    r8: usize,
    r9: usize,
}

fn map_of(registers: Registers) -> usize {
    if registers.r9 == 0 { registers.rcx } else { registers.r8.wrapping_sub(CHUNKS_AT) }
}

fn at_trap(trap: usize, address: usize, rip: usize) -> bool {
    address == trap || rip == trap || rip == trap + 1
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Miss {
    pointer: u64,
    map: usize,
    header: Option<(u8, u8, u64)>,
    chunks: Vec<[u64; 3]>,
    slot: Option<usize>,
    callers: Vec<String>,
    thread: u32,
}

fn describe(miss: &Miss) -> String {
    let mut text = format!(
        "larp: streamed resource map {:#x} has a pointer {:#x} outside its map (title+0x4da6315); verify game files: \
         a damaged or partly copied archive gives this. If it repeats after that, delete the dstorage folder in the layer's cache.\n",
        miss.map, miss.pointer
    );
    let _ = match miss.header {
        Some((virtuals, physicals, base)) => {
            writeln!(text, "  map: {virtuals} virtual and {physicals} physical chunks, header word {base:#x}")
        }
        None => writeln!(text, "  map: not readable"),
    };
    for (i, [source, destination, size]) in miss.chunks.iter().take(CHUNKS_SAID).enumerate() {
        let _ = writeln!(
            text,
            "  chunk {i}: {source:#x}..{:#x} ({size:#x} bytes) placed at {destination:#x}",
            source.wrapping_add(*size)
        );
    }
    if miss.chunks.len() > CHUNKS_SAID {
        let _ = writeln!(text, "  {} more chunks", miss.chunks.len() - CHUNKS_SAID);
    }
    if let Some(slot) = miss.slot {
        let _ = writeln!(text, "  the pointer was read from {slot:#x}");
    }
    let callers = if miss.callers.is_empty() { "an unreadable stack".to_owned() } else { miss.callers.join(" <- ") };
    let _ = writeln!(text, "  thread {}, called from {callers}", miss.thread);
    text
}

fn word(at: usize) -> Option<u64> {
    crate::crash::readable(at, 8).then(|| unsafe { (at as *const u64).read_unaligned() })
}

fn byte(at: usize) -> Option<u8> {
    crate::crash::readable(at, 1).then(|| unsafe { (at as *const u8).read() })
}

fn gather(context: &CONTEXT, caller_return: usize) -> Miss {
    let map = map_of(Registers { rcx: context.Rcx as usize, r8: context.R8 as usize, r9: context.R9 as usize });
    let header = match (byte(map), byte(map.wrapping_add(1)), word(map.wrapping_add(8))) {
        (Some(virtuals), Some(physicals), Some(base)) => Some((virtuals, physicals, base)),
        _ => None,
    };
    let count = header.map_or(0, |(virtuals, physicals, _)| usize::from(virtuals) + usize::from(physicals));
    let chunks = (0..count)
        .map_while(|i| {
            let at = map.wrapping_add(CHUNKS_AT + i * CHUNK_BYTES);
            Some([word(at)?, word(at.wrapping_add(8))?, word(at.wrapping_add(16))?])
        })
        .collect();
    let rsp = context.Rsp as usize;
    let mut callers = Vec::new();
    let mut slot = None;
    if let Some(back) = word(rsp) {
        callers.push(crate::crash::locate(back as usize));
        if back as usize == caller_return {
            slot = Some(context.Rsi as usize);
            if let Some(next) = word(rsp.wrapping_add(CALLER_RETURN_SLOT)) {
                callers.push(crate::crash::locate(next as usize));
            }
        }
    }
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    Miss { pointer: context.Rdx, map, header, chunks, slot, callers, thread }
}

pub(crate) fn report(record: &EXCEPTION_RECORD, context: &CONTEXT) {
    let trap = TRAP.load(Relaxed);
    if trap == 0
        || record.ExceptionCode != EXCEPTION_BREAKPOINT
        || !at_trap(trap, record.ExceptionAddress as usize, context.Rip as usize)
        || REPORTED.swap(true, Relaxed)
    {
        return;
    }
    let text = describe(&gather(context, CALLER_RETURN.load(Relaxed)));
    tracing::error!("{}", text.trim_end());
    crate::crash::log_crash(&text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_comes_from_rcx_when_it_has_no_chunks_and_from_r8_after_the_loop() {
        assert_eq!(map_of(Registers { rcx: 0x1000, r8: 0, r9: 0 }), 0x1000);
        assert_eq!(map_of(Registers { rcx: 0x2068, r8: 0x2010, r9: 3 }), 0x2000);
    }

    #[test]
    fn only_the_trap_itself_is_reported() {
        assert!(at_trap(0x5000, 0x5000, 0x5000));
        assert!(at_trap(0x5000, 0, 0x5001));
        assert!(!at_trap(0x5000, 0x5002, 0x5002));
        assert!(!at_trap(0x5000, 0x4fff, 0x4fff));
    }

    #[test]
    fn the_report_names_the_map_the_pointer_every_chunk_and_the_callers() {
        let miss = Miss {
            pointer: 0xf9be_71ca_4525_0002,
            map: 0x2000,
            header: Some((1, 1, 0x7000_0000)),
            chunks: vec![[0x5000_0000, 0x7000_0000, 0x4f_0000], [0x6000_0000, 0x7100_0000, 0x1000]],
            slot: Some(0x3000),
            callers: vec!["title.exe+0x4da62b9".into(), "title.exe+0x1234".into()],
            thread: 42,
        };
        assert_eq!(
            describe(&miss),
            "larp: streamed resource map 0x2000 has a pointer 0xf9be71ca45250002 outside its map (title+0x4da6315); \
             verify game files: a damaged or partly copied archive gives this. If it repeats after that, delete the \
             dstorage folder in the layer's cache.\n  \
             map: 1 virtual and 1 physical chunks, header word 0x70000000\n  \
             chunk 0: 0x50000000..0x504f0000 (0x4f0000 bytes) placed at 0x70000000\n  \
             chunk 1: 0x60000000..0x60001000 (0x1000 bytes) placed at 0x71000000\n  \
             the pointer was read from 0x3000\n  \
             thread 42, called from title.exe+0x4da62b9 <- title.exe+0x1234\n"
        );
    }

    #[test]
    fn an_unreadable_map_and_stack_are_said_as_such_and_long_maps_are_cut() {
        let miss = Miss {
            pointer: 1,
            map: 0,
            header: None,
            chunks: vec![[0, 0, 0]; CHUNKS_SAID + 3],
            slot: None,
            callers: Vec::new(),
            thread: 7,
        };
        let text = describe(&miss);
        assert!(text.contains("\n  map: not readable\n"));
        assert_eq!(text.matches("  chunk ").count(), CHUNKS_SAID);
        assert!(text.contains("\n  3 more chunks\n"));
        assert!(!text.contains("read from"));
        assert!(text.ends_with("  thread 7, called from an unreadable stack\n"));
    }

    #[test]
    fn a_real_map_in_memory_is_read_back_from_the_trap_registers() {
        let mut map = [0u8; CHUNKS_AT + 2 * CHUNK_BYTES];
        map[0] = 1;
        map[1] = 1;
        map[8..16].copy_from_slice(&0x7000_0000u64.to_le_bytes());
        for (i, chunk) in [[0x5000_0000u64, 0x7000_0000, 0x4f_0000], [0x6000_0000, 0x7100_0000, 0x1000]].iter().enumerate() {
            for (j, value) in chunk.iter().enumerate() {
                let at = CHUNKS_AT + i * CHUNK_BYTES + j * 8;
                map[at..at + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        let base = map.as_ptr() as usize;
        let stack = [0x1111u64, 0, 0, 0, 0, 0, 0, 0, 0x2222];
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rcx = (base + CHUNKS_AT * 2 + 2 * CHUNK_BYTES) as u64;
        context.R8 = (base + CHUNKS_AT) as u64;
        context.R9 = 2;
        context.Rdx = 0xdead;
        context.Rsi = 0x3000;
        context.Rsp = stack.as_ptr() as u64;
        let miss = gather(&context, 0x1111);
        assert_eq!(miss.map, base);
        assert_eq!(miss.header, Some((1, 1, 0x7000_0000)));
        assert_eq!(miss.chunks, vec![[0x5000_0000, 0x7000_0000, 0x4f_0000], [0x6000_0000, 0x7100_0000, 0x1000]]);
        assert_eq!(miss.pointer, 0xdead);
        assert_eq!(miss.slot, Some(0x3000));
        assert_eq!(miss.callers, vec!["0x1111".to_owned(), "0x2222".to_owned()]);
        let other = gather(&context, 0x9999);
        assert_eq!(other.slot, None);
        assert_eq!(other.callers, vec!["0x1111".to_owned()]);
    }
}
