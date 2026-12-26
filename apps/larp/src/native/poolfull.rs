//! A take from one of the title's element pools that comes back empty
//! instead of trapping.
//!
//! The take (title+0xC32580) pops the pool's lock-free free list and makes
//! an element in the slot. When the list is empty (head 0x1FFFE) or the
//! pool's storage was never made (its allocation came back null at boot),
//! it runs `int3` at title+0xC32642 and the process dies with
//! `0x80000003`. Its other way out, taken when the key it is asked for is
//! not known, returns 0, and every caller already checks for that: the
//! four calls (title+0x665418, +0x6655F4, +0x1BD8CCD, +0x549D228) test the
//! result before they touch it, and the one that hands it on
//! (title+0x1BD8C90) has a caller (+0x1BD8C2A) that tests it too. So the
//! trap is made a jump to that return, and the take is detoured to count
//! the empty returns that met a full or unbacked pool, said at the 1st,
//! 2nd, 4th, 8th and so on, with the pool's count and elements in use.
//!
//! Always on for the build it knows; nothing is placed unless both sites
//! hold the bytes the table says.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use larp_game::hooks::PoolFull;

pub(crate) struct At {
    pub(crate) base: usize,
    pub(crate) p: PoolFull,
}

pub(crate) static AT: OnceLock<At> = OnceLock::new();
pub(crate) static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static EMPTY_TAKES: AtomicU64 = AtomicU64::new(0);

type Take = extern "system" fn(u32, usize, *const usize, usize, u32) -> usize;

/// The pool's header as the take reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Header {
    storage: usize,
    count: u32,
    in_use: u32,
    head: u32,
}

/// Why a take came back empty, when the pool is the reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Why {
    Full { count: u32, in_use: u32 },
    Unbacked { count: u32 },
}

impl Why {
    fn of(h: Header, empty: u32) -> Option<Self> {
        if h.storage == 0 {
            Some(Self::Unbacked { count: h.count })
        } else if h.head == empty {
            Some(Self::Full { count: h.count, in_use: h.in_use })
        } else {
            None
        }
    }

    fn text(self) -> String {
        match self {
            Self::Full { count, in_use } => format!("every element taken ({in_use} in use of {count})"),
            Self::Unbacked { count } => format!("the pool's storage for {count} elements was never made"),
        }
    }
}

/// Whether the `n`th empty take (from 1) is said: 1, 2, 4, 8 and so on.
fn said(n: u64) -> bool {
    n.is_power_of_two()
}

/// The header of the pool the title's global at `global` points at, or
/// `None` before the pool is made.
///
/// # Safety
/// `global` is a readable pointer-sized global, and a pool it points at has
/// the layout `p` gives.
unsafe fn header(global: usize, p: &PoolFull) -> Option<Header> {
    let pool = unsafe { (global as *const usize).read_volatile() };
    if pool == 0 {
        return None;
    }
    let u32_at = |offset: usize| unsafe { ((pool + offset) as *const u32).read_volatile() };
    Some(Header {
        storage: unsafe { ((pool + p.storage_at) as *const usize).read_volatile() },
        count: u32_at(p.count_at),
        in_use: u32_at(p.in_use_at),
        head: u32_at(p.head_at),
    })
}

fn note_empty() {
    let Some(at) = AT.get() else { return };
    let Some(h) = (unsafe { header(at.base + at.p.pool, &at.p) }) else { return };
    let Some(why) = Why::of(h, at.p.empty) else { return };
    let n = EMPTY_TAKES.fetch_add(1, Ordering::Relaxed) + 1;
    if said(n) {
        tracing::warn!(
            "pool full: a take from the title's pool (title+{:#x}) came back empty instead of trapping at title+{:#x}: {}; {n} so far (said at 1, 2, 4, 8, ...)",
            at.p.pool,
            at.p.trap.rva + 7,
            why.text(),
        );
    }
}

pub(crate) extern "system" fn take(kind: u32, source: usize, key: *const usize, flag: usize, extra: u32) -> usize {
    let original: Take = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    let got = original(kind, source, key, flag, extra);
    if got == 0 && !key.is_null() && unsafe { key.read() } != 0 {
        note_empty();
    }
    got
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST_TRAP_RVA: usize = 0xc3263b;
    const MANIFEST_TRAP_OLD: &[u8] = &[0x31, 0xff, 0xe9, 0xa6, 0x00, 0x00, 0x00, 0xcc, 0x31, 0xff];
    const MANIFEST_TRAP_NEW: &[u8] = &[0x31, 0xff, 0xe9, 0xa6, 0x00, 0x00, 0x00, 0xeb, 0xf7, 0xcc];

    const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

    fn table() -> PoolFull {
        larp_game::hooks::hooks(BUILD).and_then(|h| h.pool_full).expect("1.0.2.1 pool_full entry")
    }

    #[test]
    fn the_empty_takes_said_are_the_powers_of_two() {
        let said_at: Vec<u64> = (1..=100).filter(|&n| said(n)).collect();
        assert_eq!(said_at, [1, 2, 4, 8, 16, 32, 64]);
        assert!(!said(0));
    }

    #[test]
    fn why_tells_a_full_pool_from_an_unbacked_one() {
        let h = Header { storage: 0x1000, count: 8, in_use: 8, head: 0x1_FFFE };
        assert_eq!(Why::of(h, 0x1_FFFE), Some(Why::Full { count: 8, in_use: 8 }));
        assert_eq!(Why::of(Header { storage: 0, ..h }, 0x1_FFFE), Some(Why::Unbacked { count: 8 }));
        assert_eq!(Why::of(Header { head: 3, ..h }, 0x1_FFFE), None);
        assert!(Why::Full { count: 8, in_use: 8 }.text().contains("8 in use of 8"));
    }

    #[test]
    fn header_reads_the_pool_the_global_points_at() {
        let p = table();
        let mut pool = [0u64; 8];
        pool[0] = 0xABC0;
        pool[1] = 0x0000_0010_0000_0130;
        pool[2] = 7;
        pool[4] = 0x0004_0000_0001_FFFE;
        let global = pool.as_mut_ptr() as usize;
        let none = 0usize;
        let got = unsafe { header(&global as *const usize as usize, &p) };
        assert_eq!(got, Some(Header { storage: 0xABC0, count: 0x10, in_use: 7, head: 0x1_FFFE }));
        assert_eq!(unsafe { header(&none as *const usize as usize, &p) }, None);
    }

    #[test]
    fn the_trap_is_the_manifest_row() {
        let p = table();
        assert_eq!((p.trap.rva, p.trap.old, p.trap.new), (MANIFEST_TRAP_RVA, MANIFEST_TRAP_OLD, MANIFEST_TRAP_NEW));
    }

    #[cfg(windows)]
    mod run {
        use super::*;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        /// The pool header the take reads, as words: storage, stride and
        /// count, elements in use, a word the take does not read, the head,
        /// the links, the in-use mask, and `built`, which the fixture's
        /// element-making tail sets.
        #[repr(C)]
        struct Pool([u64; 8]);

        impl Pool {
            fn in_use(&self) -> u32 {
                self.0[2] as u32
            }
            fn head(&self) -> u64 {
                self.0[4]
            }
            fn built(&self) -> u64 {
                self.0[7]
            }
            fn unbuild(&mut self) {
                self.0[7] = 0;
            }
        }

        const WINDOW: usize = 0x5F;
        const BUILT: usize = 0x69;
        const DONE: usize = 0x10C;

        /// A take in the shape of the title's, `take(pool) -> element or 0`:
        /// the same free-list pop and the same two branches to the trap
        /// (empty list, no storage), the table's ten bytes at [`WINDOW`],
        /// an element-making tail just after them that marks `built`, and
        /// the epilogue where the window's `jmp rel32` lands.
        fn fixture(window: &[u8]) -> Vec<u8> {
            let mut code = vec![0xCCu8; DONE + 5];
            let head: &[u8] = &[
                0x57, 0x31, 0xFF, 0x48, 0x8B, 0x41, 0x20, 0x3D, 0xFE, 0xFF, 0x01, 0x00, 0x74, 0x58, 0x4C, 0x8B,
                0x59, 0x28, 0x41, 0x89, 0xC1, 0x49, 0x89, 0xC2, 0x89, 0xC2, 0x49, 0xB8, 0x00, 0x00, 0x00, 0x00,
                0xFF, 0xFF, 0xFF, 0xFF, 0x4D, 0x21, 0xC2, 0x47, 0x8B, 0x1C, 0x8B, 0x41, 0x81, 0xE3, 0xFF, 0xFF,
                0x01, 0x00, 0x4D, 0x09, 0xD3, 0xF0, 0x4C, 0x0F, 0xB1, 0x59, 0x20, 0x75, 0xCA, 0xF0, 0xFF, 0x41,
                0x10, 0x8B, 0x41, 0x30, 0x4C, 0x8B, 0x41, 0x28, 0x43, 0x09, 0x04, 0x88, 0x48, 0x8B, 0x39, 0x48,
                0x85, 0xFF, 0x74, 0x12, 0x8B, 0x41, 0x08, 0x0F, 0xAF, 0xC2, 0x48, 0x01, 0xC7, 0xEB, 0x0A,
            ];
            assert_eq!(head.len(), WINDOW);
            code[..WINDOW].copy_from_slice(head);
            code[WINDOW..WINDOW + window.len()].copy_from_slice(window);
            let tail: &[u8] = &[0x48, 0xC7, 0x41, 0x38, 0x01, 0x00, 0x00, 0x00, 0xE9, 0x96, 0x00, 0x00, 0x00];
            code[BUILT..BUILT + tail.len()].copy_from_slice(tail);
            code[DONE..].copy_from_slice(&[0x48, 0x89, 0xF8, 0x5F, 0xC3]);
            code
        }

        fn turn_window(window: usize, old: &[u8], new: &[u8]) {
            assert_eq!(old.len(), new.len());
            let at = unsafe { std::slice::from_raw_parts_mut(window as *mut u8, old.len()) };
            assert_eq!(at, old, "the window holds the table's old bytes");
            at.copy_from_slice(new);
        }

        fn take_turned(p: &PoolFull, pool: &mut Pool) -> usize {
            let code = fixture(p.trap.old);
            let page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as *mut u8;
            assert!(!page.is_null());
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
            let window = page as usize + WINDOW;
            turn_window(window, p.trap.old, p.trap.new);
            let run: extern "system" fn(*mut Pool) -> usize = unsafe { std::mem::transmute(page) };
            let got = run(pool);
            unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
            got
        }

        fn links(count: u32) -> Vec<u32> {
            (0..count).map(|i| if i + 1 == count { 0x3_FFFE } else { (i + 1) | 0x2_0000 }).collect()
        }

        fn pool(storage: &mut [u8], links: &mut [u32], head: u64) -> Pool {
            let storage = if storage.is_empty() { 0 } else { storage.as_mut_ptr() as u64 };
            Pool([storage, 0x130 | (links.len() as u64) << 32, 0, 0, head, links.as_mut_ptr() as u64, 0x1_FFFF, 0])
        }

        #[test]
        fn the_baked_window_is_the_window_the_patch_writes() {
            let p = table();
            let mut code = fixture(p.trap.old);
            let window = code.as_mut_ptr() as usize + WINDOW;
            turn_window(window, p.trap.old, p.trap.new);
            assert_eq!(code, fixture(MANIFEST_TRAP_NEW));
        }

        #[test]
        fn the_unturned_window_still_holds_the_trap() {
            let p = table();
            let code = fixture(p.trap.old);
            assert_eq!(code[WINDOW + 7], 0xCC);
            assert_eq!(code[0x0E + 0x58], 0xCC, "the empty-list branch lands on the trap");
            assert_eq!(code[0x54 + 0x12], 0xCC, "the no-storage branch lands on the trap");
            assert_eq!(WINDOW + 7 + 0xA6, DONE, "the empty return's jmp lands on the epilogue");
        }

        #[test]
        fn a_free_element_is_taken_and_made() {
            let p = table();
            let mut storage = vec![0u8; 0x130 * 4];
            let mut l = links(4);
            let mut pool = pool(&mut storage, &mut l, 0);
            let got = take_turned(&p, &mut pool);
            assert_eq!(got, storage.as_ptr() as usize);
            assert_eq!(pool.head() as u32, 1);
            assert_eq!(pool.in_use(), 1);
            assert_eq!(pool.built(), 1);
            assert_eq!(l[0] & 0x1_FFFF, 0x1_FFFF);

            let mut pool2 = self::pool(&mut storage, &mut l, 2);
            assert_eq!(take_turned(&p, &mut pool2), storage.as_ptr() as usize + 2 * 0x130);
            assert_eq!(pool2.head() as u32, 3);
        }

        #[test]
        fn an_empty_free_list_returns_zero_and_makes_nothing() {
            let p = table();
            let mut storage = vec![0u8; 0x130 * 2];
            let mut l = links(2);
            let mut pool = pool(&mut storage, &mut l, 0x1_FFFE);
            assert_eq!(take_turned(&p, &mut pool), 0);
            assert_eq!(pool.built(), 0);
            assert_eq!(pool.in_use(), 0);
            assert_eq!(pool.head(), 0x1_FFFE);
        }

        #[test]
        fn a_pool_without_storage_returns_zero_and_makes_nothing() {
            let p = table();
            let mut l = links(3);
            let mut pool = pool(&mut [], &mut l, 0);
            assert_eq!(take_turned(&p, &mut pool), 0);
            assert_eq!(pool.built(), 0);
            assert_eq!(pool.in_use(), 1, "the title had already popped the slot");
        }

        #[test]
        fn taking_every_element_then_one_more_returns_zero() {
            let p = table();
            let mut storage = vec![0u8; 0x130 * 3];
            let mut l = links(3);
            let mut pool = pool(&mut storage, &mut l, 0);
            let mut got = Vec::new();
            for _ in 0..4 {
                pool.unbuild();
                got.push(take_turned(&p, &mut pool));
            }
            let base = storage.as_ptr() as usize;
            assert_eq!(got, [base, base + 0x130, base + 0x260, 0]);
            assert_eq!(pool.in_use(), 3);
            assert_eq!(pool.built(), 0);
        }
    }
}
