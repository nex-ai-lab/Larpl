//! Production Xbox (`scarlett.exe`) rip-out Wave 3 (live `.lsnap2`-captured compute targets).

#[derive(Debug, Clone, Copy)]
pub struct W3Spec {
    pub rva: u32,
    pub func_key: &'static str,
    pub group: &'static str,
    pub name: &'static str,
    pub func_ptr: usize,
    pub needs_image_base: bool,
    /// One of: "void", "u8", "u16", "u32", "u64", "f32", "f64", "xmm128"
    pub return_abi: &'static str,
}

/// Wave 3 registry of bit-exact retail replacements; empty off x86_64.
pub fn raw_entries() -> &'static [W3Spec] {
    #[cfg(target_arch = "x86_64")]
    {
        imp::entries()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        &[]
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::W3Spec;
    use core::cell::Cell;
    use std::sync::LazyLock;

    const LIVE: &str = "wave3_live";

    const RVA_SORT_INDICES: u32 = 0x35d1000;

    const ISORT_MAX: isize = 32;
    const NINTHER_MIN: isize = 40;
    const RADIX_MIN: usize = 256;

    #[cfg(test)]
    pub(super) static FAST_COMMITS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

    #[inline(always)]
    fn note_fast_commit() {
        #[cfg(test)]
        FAST_COMMITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }

    #[inline(always)]
    unsafe fn rd<T: Copy>(base: usize, off: usize) -> T {
        unsafe { (base.wrapping_add(off) as *const T).read_unaligned() }
    }

    #[derive(Clone, Copy)]
    struct Seq<T>(*mut T);

    impl<T: Copy> Seq<T> {
        #[inline(always)]
        unsafe fn at(self, i: isize) -> T {
            unsafe { self.0.wrapping_offset(i).read_unaligned() }
        }

        #[inline(always)]
        unsafe fn put(self, i: isize, v: T) {
            unsafe { self.0.wrapping_offset(i).write_unaligned(v) }
        }

        #[inline(always)]
        unsafe fn swap(self, a: isize, b: isize) {
            unsafe {
                let x = self.at(a);
                let y = self.at(b);
                self.put(a, y);
                self.put(b, x);
            }
        }
    }

    #[inline(always)]
    unsafe fn med3<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, a: isize, m: isize, b: isize, lt: &L) {
        unsafe {
            if lt(s.at(m), s.at(a)) {
                s.swap(m, a);
            }
            if lt(s.at(b), s.at(m)) {
                s.swap(b, m);
                if lt(s.at(m), s.at(a)) {
                    s.swap(m, a);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn guess_median<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, first: isize, mid: isize, last: isize, lt: &L) {
        unsafe {
            let count = last - first;
            if count > NINTHER_MIN {
                let step = (count + 1) >> 3;
                let two = step << 1;
                med3(s, first, first + step, first + two, lt);
                med3(s, mid - step, mid, mid + step, lt);
                med3(s, last - two, last - step, last, lt);
                med3(s, first + step, mid, last - step, lt);
            } else {
                med3(s, first, mid, last, lt);
            }
        }
    }

    #[inline(always)]
    unsafe fn tied<T: Copy, L: Fn(T, T) -> bool>(a: T, b: T, lt: &L) -> bool {
        !lt(a, b) && !lt(b, a)
    }

    unsafe fn partition<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, first: isize, last: isize, lt: &L) -> (isize, isize) {
        unsafe {
            let mid = first + ((last - first) >> 1);
            guess_median(s, first, mid, last - 1, lt);
            let mut pf = mid;
            let mut pl = pf + 1;
            while first < pf && tied(s.at(pf - 1), s.at(pf), lt) {
                pf -= 1;
            }
            while pl < last && tied(s.at(pl), s.at(pf), lt) {
                pl += 1;
            }
            let mut gf = pl;
            let mut gl = pf;
            loop {
                while gf < last {
                    let pivot = s.at(pf);
                    let probe = s.at(gf);
                    if !lt(pivot, probe) {
                        if lt(probe, pivot) {
                            break;
                        }
                        if pl != gf {
                            s.swap(pl, gf);
                        }
                        pl += 1;
                    }
                    gf += 1;
                }
                while first < gl {
                    let pivot = s.at(pf);
                    let probe = s.at(gl - 1);
                    if !lt(probe, pivot) {
                        if lt(pivot, probe) {
                            break;
                        }
                        pf -= 1;
                        if pf != gl - 1 {
                            s.swap(pf, gl - 1);
                        }
                    }
                    gl -= 1;
                }
                if gl == first && gf == last {
                    return (pf, pl);
                }
                if gl == first {
                    if pl != gf {
                        s.swap(pf, pl);
                    }
                    pl += 1;
                    s.swap(pf, gf);
                    pf += 1;
                    gf += 1;
                } else if gf == last {
                    gl -= 1;
                    pf -= 1;
                    if gl != pf {
                        s.swap(gl, pf);
                    }
                    pl -= 1;
                    s.swap(pf, pl);
                } else {
                    gl -= 1;
                    s.swap(gf, gl);
                    gf += 1;
                }
            }
        }
    }

    unsafe fn insertion<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, first: isize, last: isize, lt: &L) {
        unsafe {
            if first == last {
                return;
            }
            let mut mid = first + 1;
            while mid != last {
                let val = s.at(mid);
                if lt(val, s.at(first)) {
                    let mut hole = mid;
                    while hole > first {
                        s.put(hole, s.at(hole - 1));
                        hole -= 1;
                    }
                    s.put(first, val);
                } else {
                    let mut hole = mid;
                    loop {
                        let prev = s.at(hole - 1);
                        if !lt(val, prev) {
                            break;
                        }
                        s.put(hole, prev);
                        hole -= 1;
                    }
                    s.put(hole, val);
                }
                mid += 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn push_by_index<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, first: isize, mut hole: isize, top: isize, val: T, lt: &L) {
        unsafe {
            while top < hole {
                let idx = (hole - 1) >> 1;
                let parent = s.at(first + idx);
                if !lt(parent, val) {
                    break;
                }
                s.put(first + hole, parent);
                hole = idx;
            }
            s.put(first + hole, val);
        }
    }

    #[inline(always)]
    unsafe fn pop_hole_by_index<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, first: isize, mut hole: isize, bottom: isize, val: T, lt: &L) {
        unsafe {
            let top = hole;
            let mut idx = hole;
            let max_non_leaf = (bottom - 1) >> 1;
            while idx < max_non_leaf {
                idx = 2 * idx + 2;
                if lt(s.at(first + idx), s.at(first + idx - 1)) {
                    idx -= 1;
                }
                s.put(first + hole, s.at(first + idx));
                hole = idx;
            }
            if idx == max_non_leaf && bottom % 2 == 0 {
                s.put(first + hole, s.at(first + bottom - 1));
                hole = bottom - 1;
            }
            push_by_index(s, first, hole, top, val, lt);
        }
    }

    unsafe fn heap_sort<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, first: isize, mut last: isize, lt: &L) {
        unsafe {
            let bottom = last - first;
            let mut hole = bottom >> 1;
            while hole > 0 {
                hole -= 1;
                let val = s.at(first + hole);
                pop_hole_by_index(s, first, hole, bottom, val, lt);
            }
            while last - first >= 2 {
                last -= 1;
                let val = s.at(last);
                s.put(last, s.at(first));
                pop_hole_by_index(s, first, 0, last - first, val, lt);
            }
        }
    }

    unsafe fn introsort<T: Copy, L: Fn(T, T) -> bool>(s: Seq<T>, mut first: isize, mut last: isize, mut ideal: isize, lt: &L) {
        unsafe {
            loop {
                if last - first <= ISORT_MAX {
                    insertion(s, first, last, lt);
                    return;
                }
                if ideal <= 0 {
                    heap_sort(s, first, last, lt);
                    return;
                }
                let (mid_first, mid_last) = partition(s, first, last, lt);
                ideal = (ideal >> 1) + (ideal >> 2);
                if mid_first - first < last - mid_last {
                    introsort(s, first, mid_first, ideal, lt);
                    first = mid_last;
                } else {
                    introsort(s, mid_last, last, ideal, lt);
                    last = mid_first;
                }
            }
        }
    }

    thread_local! {
        static SCRATCH: Cell<Vec<u64>> = const { Cell::new(Vec::new()) };
    }

    fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [u64]) -> R) -> R {
        SCRATCH.with(|cell| {
            let mut buf = cell.take();
            if buf.len() < len {
                buf.resize(len, 0);
            }
            let out = f(&mut buf[..len]);
            cell.set(buf);
            out
        })
    }

    fn order_composites(data: &mut [u64], tmp: &mut [u64], shift: u32, bits: u32) {
        if data.len() < RADIX_MIN {
            data.sort_unstable();
        } else if bits > 0 {
            radix_sort(data, tmp, shift, bits);
        }
    }

    fn radix_sort(data: &mut [u64], tmp: &mut [u64], shift: u32, bits: u32) {
        let n = data.len();
        let passes = bits.div_ceil(8) as usize;
        let mut hist = [[0u32; 256]; 8];
        for &v in data.iter() {
            for (p, h) in hist[..passes].iter_mut().enumerate() {
                h[((v >> (shift + 8 * p as u32)) & 0xff) as usize] += 1;
            }
        }
        let mut in_data = true;
        for (p, h) in hist[..passes].iter_mut().enumerate() {
            let s = shift + 8 * p as u32;
            let (src, dst): (&[u64], &mut [u64]) = if in_data { (&*data, &mut *tmp) } else { (&*tmp, &mut *data) };
            if h[((src[0] >> s) & 0xff) as usize] as usize == n {
                continue;
            }
            let mut sum = 0u32;
            for c in h.iter_mut() {
                let t = *c;
                *c = sum;
                sum += t;
            }
            for &v in src {
                let d = ((v >> s) & 0xff) as usize;
                let at = h[d] as usize;
                unsafe { *dst.get_unchecked_mut(at) = v };
                h[d] += 1;
            }
            in_data = !in_data;
        }
        if !in_data {
            data.copy_from_slice(tmp);
        }
    }

    const DAZ: u32 = 0x40;

    #[inline(always)]
    fn denormals_are_zero() -> bool {
        let mut csr = 0u32;
        unsafe {
            core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
        }
        csr & DAZ != 0
    }

    #[inline(always)]
    fn float_order(bits: u32, daz: bool) -> Option<u32> {
        let magnitude = bits & 0x7fff_ffff;
        if magnitude > 0x7f80_0000 {
            return None;
        }
        let bits = if magnitude == 0 || (daz && magnitude < 0x0080_0000) { 0 } else { bits };
        Some(if bits & 0x8000_0000 != 0 { !bits } else { bits | 0x8000_0000 })
    }

    const DUPLICATE_HASH: u64 = 0x9e37_79b9_7f4a_7c15;

    #[inline(always)]
    fn ties_differing(table: &mut [u64], hash_shift: u32, composite: u64) -> bool {
        let wrap = table.len() - 1;
        let ord = composite >> 16;
        let mut h = (ord.wrapping_mul(DUPLICATE_HASH) >> hash_shift) as usize;
        loop {
            let held = table[h];
            if held == 0 {
                table[h] = composite + 1;
                return false;
            }
            if (held - 1) >> 16 == ord {
                return held - 1 != composite;
            }
            h = (h + 1) & wrap;
        }
    }

    unsafe fn packed_index_sort(first: *mut u16, n: usize, ideal: isize, keys: usize) -> bool {
        let daz = denormals_are_zero();
        let slots = (2 * n).next_power_of_two();
        let hash_shift = 64 - slots.trailing_zeros();
        with_scratch(3 * n + slots, |scratch| unsafe {
            let (a, rest) = scratch.split_at_mut(n);
            let (b, rest) = rest.split_at_mut(n);
            let (tmp, table) = rest.split_at_mut(n);
            table.fill(0);
            let mut lead = 0u32;
            let mut spread = 0u32;
            let mut tied = false;
            for (i, slot) in a.iter_mut().enumerate() {
                let idx = first.add(i).read_unaligned();
                let Some(ord) = float_order(rd::<u32>(keys, idx as usize * 4), daz) else {
                    return false;
                };
                if i == 0 {
                    lead = ord;
                }
                spread |= ord ^ lead;
                *slot = (ord as u64) << 16 | idx as u64;
                tied = tied || ties_differing(table, hash_shift, *slot);
            }
            let mut sorted: &[u64] = a;
            if !tied {
                b.copy_from_slice(a);
                order_composites(b, tmp, 16, 32 - spread.leading_zeros());
                if !b.windows(2).any(|w| w[0] != w[1] && (w[0] ^ w[1]) >> 16 == 0) {
                    note_fast_commit();
                    sorted = b;
                }
            }
            if sorted.as_ptr() == a.as_ptr() {
                introsort(Seq(a.as_mut_ptr()), 0, n as isize, ideal, &|x: u64, y: u64| x >> 16 < y >> 16);
                sorted = a;
            }
            for (i, &c) in sorted.iter().enumerate() {
                first.add(i).write_unaligned(c as u16);
            }
            true
        })
    }

    const SMALL: usize = ISORT_MAX as usize;

    unsafe fn stable_small_index_sort(first: *mut u16, n: usize, keys: usize) -> bool {
        let daz = denormals_are_zero();
        let mut packed = [0u64; SMALL];
        let packed = &mut packed[..n];
        for (i, slot) in packed.iter_mut().enumerate() {
            let idx = unsafe { first.add(i).read_unaligned() };
            let Some(ord) = float_order(unsafe { rd::<u32>(keys, idx as usize * 4) }, daz) else {
                return false;
            };
            *slot = (ord as u64) << 21 | (i as u64) << 16 | idx as u64;
        }
        packed.sort_unstable();
        for (i, &c) in packed.iter().enumerate() {
            unsafe { first.add(i).write_unaligned(c as u16) };
        }
        true
    }

    unsafe extern "win64" fn sort_indices_by_key(first: *mut u16, last: *mut u16, ideal: isize, pred: usize) {
        unsafe {
            let keys: usize = rd(pred, 8);
            let n = (last as isize - first as isize) >> 1;
            let done = match n {
                ..=1 => true,
                2..=ISORT_MAX => stable_small_index_sort(first, n as usize, keys),
                _ => packed_index_sort(first, n as usize, ideal, keys),
            };
            if done {
                return;
            }
            let lt = |a: u16, b: u16| rd::<f32>(keys, a as usize * 4) < rd::<f32>(keys, b as usize * 4);
            introsort(Seq(first), 0, n, ideal, &lt);
        }
    }

    fn spec(rva: u32, func_key: &'static str, name: &'static str, func_ptr: usize, needs_image_base: bool, return_abi: &'static str) -> W3Spec {
        W3Spec {
            rva,
            func_key,
            group: LIVE,
            name,
            func_ptr,
            needs_image_base,
            return_abi,
        }
    }

    fn build() -> Vec<W3Spec> {
        vec![
            spec(RVA_SORT_INDICES, "GAME+0x35d1000", "sort_indices_by_float_key", sort_indices_by_key as *const () as usize, false, "void"),
        ]
    }

    static ENTRIES: LazyLock<Vec<W3Spec>> = LazyLock::new(build);

    pub(super) fn entries() -> &'static [W3Spec] {
        ENTRIES.as_slice()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::collections::HashSet;

        #[test]
        fn registry_is_unique_and_well_formed() {
            let list = build();
            let mut seen = HashSet::new();
            for e in &list {
                assert!(seen.insert(e.rva), "duplicate rva {:#x}", e.rva);
                assert_eq!(e.func_key, format!("GAME+{:#x}", e.rva));
                assert_eq!(e.group, LIVE);
                assert_ne!(e.func_ptr, 0);
                assert!(!e.name.is_empty());
                assert!(["void", "u8", "u16", "u32", "u64", "f32", "f64", "xmm128"].contains(&e.return_abi));
            }
            assert_eq!(list.len(), 1);
            assert_eq!(entries().len(), list.len());
        }

        #[cfg(target_os = "linux")]
        mod retail {
            use super::*;
            use core::sync::atomic::Ordering;
            use std::sync::{Mutex, MutexGuard, OnceLock};

            unsafe extern "C" {
                fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
            }

            const DEFAULT_PE: &str = "./fixtures/re-db/scarlett.exe";
            const IAT_MEMMOVE: usize = 0x6794360;
            const SORT_PROLOGUE: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53];

            struct Image {
                base: usize,
                len: usize,
            }

            static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
            static SERIAL: Mutex<()> = Mutex::new(());

            fn u16_at(data: &[u8], at: usize) -> usize {
                u16::from_le_bytes([data[at], data[at + 1]]) as usize
            }

            fn u32_at(data: &[u8], at: usize) -> usize {
                u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize
            }

            fn load() -> Option<Image> {
                let path = std::env::var_os("LARP_RETAIL_PE").unwrap_or_else(|| DEFAULT_PE.into());
                let data = std::fs::read(path).ok()?;
                let pe = u32_at(&data, 0x3c);
                assert_eq!(&data[pe..pe + 4], b"PE\0\0");
                assert_eq!(u16_at(&data, pe + 4), 0x8664);
                let sections = u16_at(&data, pe + 6);
                let optional = pe + 24;
                let optional_size = u16_at(&data, pe + 20);
                let len = u32_at(&data, optional + 56);
                let view = unsafe { mmap(0, len, 7, 0x22, -1, 0) };
                assert_ne!(view as isize, -1, "mmap failed");
                let image = unsafe { core::slice::from_raw_parts_mut(view as *mut u8, len) };
                let headers = u32_at(&data, optional + 60);
                image[..headers].copy_from_slice(&data[..headers]);
                for section in 0..sections {
                    let at = optional + optional_size + section * 40;
                    let rva = u32_at(&data, at + 12);
                    let size = u32_at(&data, at + 16);
                    let offset = u32_at(&data, at + 20);
                    image[rva..rva + size].copy_from_slice(&data[offset..offset + size]);
                }
                Some(Image { base: view, len })
            }

            pub(super) struct Session {
                pub(super) base: usize,
                _serial: MutexGuard<'static, ()>,
            }

            pub(super) fn session(prologues: &[(u32, &[u8])]) -> Option<Session> {
                let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
                let Some(image) = IMAGE.get_or_init(load).as_ref() else {
                    eprintln!("retail PE absent; skipping");
                    return None;
                };
                for (rva, bytes) in prologues {
                    let at = *rva as usize;
                    assert!(at + bytes.len() < image.len);
                    let live = unsafe { core::slice::from_raw_parts((image.base + at) as *const u8, bytes.len()) };
                    assert_eq!(live, *bytes, "retail bytes differ at {rva:#x}");
                }
                Some(Session {
                    base: image.base,
                    _serial: serial,
                })
            }

            pub(super) unsafe fn retail<T: Copy>(base: usize, rva: u32) -> T {
                assert_eq!(core::mem::size_of::<T>(), 8);
                unsafe { core::mem::transmute_copy(&(base + rva as usize)) }
            }

            pub(super) struct Global {
                at: usize,
                saved: usize,
            }

            impl Global {
                pub(super) fn set(base: usize, rva: usize, value: usize) -> Self {
                    let at = base + rva;
                    let saved = unsafe { rd::<usize>(at, 0) };
                    unsafe { (at as *mut usize).write_unaligned(value) };
                    Self { at, saved }
                }
            }

            impl Drop for Global {
                fn drop(&mut self) {
                    unsafe { (self.at as *mut usize).write_unaligned(self.saved) };
                }
            }

            struct Mxcsr(u32);

            impl Mxcsr {
                fn daz(on: bool) -> Self {
                    let mut saved = 0u32;
                    unsafe {
                        core::arch::asm!("stmxcsr [{}]", in(reg) &mut saved, options(nostack, preserves_flags));
                        let wanted = if on { saved | 0x40 } else { saved & !0x40 };
                        core::arch::asm!("ldmxcsr [{}]", in(reg) &wanted, options(nostack, preserves_flags));
                    }
                    Self(saved)
                }
            }

            impl Drop for Mxcsr {
                fn drop(&mut self) {
                    unsafe { core::arch::asm!("ldmxcsr [{}]", in(reg) &self.0, options(nostack, preserves_flags)) };
                }
            }

            unsafe extern "win64" fn win_memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
                unsafe { core::ptr::copy(src, dst, n) };
                dst
            }

            pub(super) struct Rng(pub(super) u64);

            impl Rng {
                pub(super) fn next(&mut self) -> u64 {
                    self.0 ^= self.0 << 13;
                    self.0 ^= self.0 >> 7;
                    self.0 ^= self.0 << 17;
                    self.0
                }

                pub(super) fn below(&mut self, n: u64) -> u64 {
                    self.next() % n
                }

                pub(super) fn f32(&mut self) -> f32 {
                    const SPECIAL: [u32; 16] = [
                        0x0000_0000,
                        0x8000_0000,
                        0x7fc0_0000,
                        0x7fa1_2345,
                        0xffc0_0001,
                        0xff81_0203,
                        0x7f80_0000,
                        0xff80_0000,
                        0x0000_1234,
                        0x8000_0042,
                        0x0080_0000,
                        0x7f7f_ffff,
                        0x3f80_0000,
                        0xbf80_0000,
                        0x0000_0001,
                        0x807f_ffff,
                    ];
                    match self.below(8) {
                        0 => f32::from_bits(SPECIAL[self.below(16) as usize]),
                        1 => f32::from_bits(self.next() as u32),
                        _ => (self.below(2_000_001) as f32 - 1_000_000.0) / 250_000.0,
                    }
                }

            }

            fn sizes(rng: &mut Rng) -> usize {
                match rng.below(10) {
                    0 => rng.below(33) as usize,
                    1 => 30 + rng.below(16) as usize,
                    2..=5 => 33 + rng.below(200) as usize,
                    6..=8 => 200 + rng.below(1800) as usize,
                    _ => 2000 + rng.below(4000) as usize,
                }
            }

            fn ideal_for(rng: &mut Rng, n: usize) -> isize {
                match rng.below(6) {
                    0 => rng.below(4) as isize,
                    1 => rng.below(n as u64 / 4 + 1) as isize,
                    _ => n as isize,
                }
            }

            fn shape<T: Copy>(rng: &mut Rng, items: &mut [T]) {
                match rng.below(8) {
                    0 => items.reverse(),
                    1 => {
                        let half = items.len() / 2;
                        items[half..].reverse();
                    }
                    _ => {}
                }
            }

            #[derive(Default, Debug)]
            struct Paths {
                fast: usize,
                fallback: usize,
                small: usize,
                heap: usize,
            }

            fn key_table(rng: &mut Rng, mode: u64) -> Vec<f32> {
                (0..65536)
                    .map(|_| match mode {
                        0 => f32::from_bits(rng.next() as u32 & 0x7f7f_ffff | (rng.next() as u32 & 0x8000_0000)),
                        1 => rng.below(24) as f32 - 6.0,
                        2 => rng.f32(),
                        3 => f32::from_bits(rng.below(0x0080_0000) as u32 | (rng.next() as u32 & 0x8000_0000)),
                        _ => (rng.below(1 << 30) as f32) * 0.001 - 4.0e5,
                    })
                    .collect()
            }

            #[test]
            fn sort_indices_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_SORT_INDICES, SORT_PROLOGUE)]) else {
                    return;
                };
                let _memmove = Global::set(s.base, IAT_MEMMOVE, win_memmove as *const () as usize);
                type F = unsafe extern "win64" fn(*mut u16, *mut u16, isize, usize);
                let stock: F = unsafe { retail(s.base, RVA_SORT_INDICES) };
                let mut rng = Rng(0x5eed_1234_abcd_0001);
                let mut paths = Paths::default();
                for round in 0..80u64 {
                    let keys = key_table(&mut rng, round % 5);
                    let pred = [0usize, keys.as_ptr() as usize];
                    for _ in 0..120 {
                        let n = sizes(&mut rng);
                        let span = match rng.below(4) {
                            0 => 1 + rng.below(8),
                            1 => n as u64 / 2 + 1,
                            _ => 65536,
                        };
                        let mut input: Vec<u16> = (0..n).map(|_| rng.below(span) as u16).collect();
                        if rng.below(3) == 0 {
                            input.sort_unstable_by(|a, b| keys[*a as usize].total_cmp(&keys[*b as usize]));
                        }
                        shape(&mut rng, &mut input);
                        let ideal = ideal_for(&mut rng, n);
                        let mut want = input.clone();
                        let mut got = input.clone();
                        let before = FAST_COMMITS.load(Ordering::Relaxed);
                        {
                            let _csr = Mxcsr::daz(round % 2 == 1);
                            unsafe {
                                stock(want.as_mut_ptr(), want.as_mut_ptr().add(n), ideal, pred.as_ptr() as usize);
                                sort_indices_by_key(got.as_mut_ptr(), got.as_mut_ptr().add(n), ideal, pred.as_ptr() as usize);
                            }
                        }
                        assert!(want == got, "round {round} n {n} ideal {ideal} first diff {:?}", want.iter().zip(&got).position(|(a, b)| a != b));
                        let fast = FAST_COMMITS.load(Ordering::Relaxed) != before;
                        match () {
                            _ if n <= 32 => paths.small += 1,
                            _ if fast => paths.fast += 1,
                            _ if ideal < 4 => paths.heap += 1,
                            _ => paths.fallback += 1,
                        }
                    }
                }
                eprintln!("sort_indices paths {paths:?}");
                assert!(paths.fast > 500 && paths.fallback > 500 && paths.small > 300 && paths.heap > 100, "{paths:?}");
            }

            fn time(mut f: impl FnMut()) -> f64 {
                let mut best = f64::MAX;
                for _ in 0..7 {
                    let t = std::time::Instant::now();
                    f();
                    best = best.min(t.elapsed().as_secs_f64());
                }
                best
            }

            #[test]
            #[ignore]
            fn bench_against_retail() {
                let Some(s) = session(&[(RVA_SORT_INDICES, SORT_PROLOGUE)]) else {
                    return;
                };
                let _memmove = Global::set(s.base, IAT_MEMMOVE, win_memmove as *const () as usize);
                type FI = unsafe extern "win64" fn(*mut u16, *mut u16, isize, usize);
                let stock_i: FI = unsafe { retail(s.base, RVA_SORT_INDICES) };
                let mut rng = Rng(0xbe9c_0000_0000_0001);
                for (label, mode, span) in [
                    ("distinct/L1", 4u64, 0usize),
                    ("distinct/64K", 4, 65536),
                    ("ties", 1, 0),
                    ("sparse1%", 5, 0),
                    ("sparse1%/64K", 5, 65536),
                ] {
                    let mut keys = key_table(&mut rng, mode.min(4));
                    if mode == 5 {
                        for pair in keys.chunks_exact_mut(2) {
                            pair[1] = pair[0];
                        }
                    }
                    let pred = [0usize, keys.as_ptr() as usize];
                    for n in [8usize, 16, 32, 48, 128, 512, 1024, 4096] {
                        let reps = 200_000 / n;
                        let range = if span == 0 { 2 * n as u64 } else { span as u64 };
                        let inputs: Vec<Vec<u16>> = (0..reps)
                            .map(|_| {
                                let mut v: Vec<u16> = (0..n).map(|_| rng.below(range) as u16).collect();
                                if mode == 5 {
                                    for i in 0..n {
                                        v[i] &= !1;
                                        if i > 0 && rng.below(100) == 0 {
                                            v[i] = v[i - 1] | 1;
                                        }
                                    }
                                }
                                v
                            })
                            .collect();
                        let mut work = inputs.clone();
                        let a = time(|| {
                            work.clone_from(&inputs);
                            for v in &mut work {
                                unsafe { stock_i(v.as_mut_ptr(), v.as_mut_ptr().add(n), n as isize, pred.as_ptr() as usize) };
                            }
                        });
                        let b = time(|| {
                            work.clone_from(&inputs);
                            for v in &mut work {
                                unsafe { sort_indices_by_key(v.as_mut_ptr(), v.as_mut_ptr().add(n), n as isize, pred.as_ptr() as usize) };
                            }
                        });
                        eprintln!("sort_indices {label} n={n}: retail {:.2} us ours {:.2} us x{:.2}", a * 1e6 / reps as f64, b * 1e6 / reps as f64, a / b);
                    }
                }
            }
        }
    }
}
