//! Wave 1 production Rust replacements for hot `scarlett.exe` compute/leaf functions.

use crate::xbox_rip::RipEntry;

/// Wave 1 registry; empty unless the host has the AVX2, FMA, BMI1 and BMI2 features the retail code already requires.
pub fn entries() -> &'static [RipEntry] {
    #[cfg(target_arch = "x86_64")]
    {
        imp::entries()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        &[]
    }
}

/// Calls to the skinning body so far, as `(cached, streamed)`.
pub fn skin_counters() -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        imp::skin_counters()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (0, 0)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod residency {
    use core::arch::x86_64::*;
    use core::borrow::Borrow;
    use core::cell::Cell;
    use std::thread::LocalKey;

    const RESIDENT_TICKS: u32 = 220;
    const CACHED_CALLS_PER_PROBE: u32 = 16;
    const MAX_STREAMED_CALLS_PER_TRIAL: u32 = 512;
    const STREAM_ALIGN: usize = 16;

    #[derive(Clone, Copy)]
    pub(crate) struct Residency {
        calls_until_review: u32,
        streamed_calls_per_trial: u32,
        resident: bool,
    }

    impl Residency {
        pub(crate) const UNKNOWN: Self = Self {
            calls_until_review: 0,
            streamed_calls_per_trial: CACHED_CALLS_PER_PROBE,
            resident: true,
        };

        #[cfg(test)]
        pub(crate) const STREAMING: Self = Self {
            calls_until_review: CACHED_CALLS_PER_PROBE,
            streamed_calls_per_trial: CACHED_CALLS_PER_PROBE,
            resident: false,
        };

        fn review(&mut self, probe: impl FnOnce() -> bool) {
            self.calls_until_review = if !self.resident {
                self.resident = true;
                1
            } else if probe() {
                self.streamed_calls_per_trial = CACHED_CALLS_PER_PROBE;
                CACHED_CALLS_PER_PROBE
            } else {
                self.resident = false;
                let streamed_calls = self.streamed_calls_per_trial;
                self.streamed_calls_per_trial = (streamed_calls * 2).min(MAX_STREAMED_CALLS_PER_TRIAL);
                streamed_calls
            };
        }
    }

    #[inline(always)]
    unsafe fn load_ticks(at: usize) -> u32 {
        let ticks: u32;
        unsafe {
            core::arch::asm!(
                "lfence",
                "rdtsc",
                "lfence",
                "mov {start:e}, eax",
                "mov {probe:e}, dword ptr [{at}]",
                "lfence",
                "rdtsc",
                "sub eax, {start:e}",
                at = in(reg) at,
                start = out(reg) _,
                probe = out(reg) _,
                out("eax") ticks,
                out("edx") _,
                options(nostack, readonly),
            );
        }
        ticks
    }

    #[cold]
    #[inline(never)]
    unsafe extern "win64" fn review_residency(history: &Cell<Residency>, at: usize) {
        let mut state = history.get();
        state.review(|| unsafe { load_ticks(at) } <= RESIDENT_TICKS);
        history.set(state);
    }

    #[inline(always)]
    pub(crate) unsafe fn choose_cached<T: Borrow<Cell<Residency>>>(history: &'static LocalKey<T>, dst: usize, probe_offset: usize) -> bool {
        dst % STREAM_ALIGN != 0
            || history
                .try_with(|history| {
                    let history: &Cell<Residency> = history.borrow();
                    if history.get().calls_until_review == 0 {
                        unsafe { review_residency(history, dst.wrapping_add(probe_offset)) };
                    }
                    let mut state = history.get();
                    state.calls_until_review -= 1;
                    history.set(state);
                    state.resident
                })
                .unwrap_or(false)
    }

    #[inline(always)]
    pub(crate) unsafe fn stream(at: usize, value: __m128) {
        unsafe {
            core::arch::asm!(
                "vmovntps xmmword ptr [{at}], {value}",
                at = in(reg) at,
                value = in(xmm_reg) value,
                options(nostack, preserves_flags),
            );
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn prefetch_line(at: usize) {
        unsafe { _mm_prefetch::<_MM_HINT_T0>(at as *const i8) };
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn residency_retries_cached_stores_and_backs_off_on_misses() {
            let mut state = Residency::UNKNOWN;
            let mut store_runs = |calls: usize, hit: bool| {
                let choices: Vec<bool> = (0..calls)
                    .map(|_| {
                        if state.calls_until_review == 0 {
                            state.review(|| hit);
                        }
                        state.calls_until_review -= 1;
                        state.resident
                    })
                    .collect();
                choices.chunk_by(|a, b| a == b).map(|run| (run[0], run.len())).collect::<Vec<_>>()
            };
            let backoff = [16, 32, 64, 128, 256, 512, 512].map(|streamed| [(false, streamed), (true, 1)]);
            assert_eq!(store_runs(1527, false), backoff.concat());
            assert_eq!(store_runs(160, true), [(true, 160)]);
            assert_eq!(store_runs(17, false), [(false, 16), (true, 1)]);
        }

        #[test]
        fn only_aligned_destinations_stream() {
            thread_local! {
                static HISTORY: Cell<Residency> = const { Cell::new(Residency::STREAMING) };
            }
            let block = [0u128; 4];
            let at = block.as_ptr() as usize;
            for skew in 0..32 {
                HISTORY.set(Residency::STREAMING);
                assert_eq!(unsafe { choose_cached(&HISTORY, at + skew, 0) }, skew % 16 != 0, "skew {skew}");
            }
        }

        #[test]
        fn recently_written_destinations_stay_cached() {
            thread_local! {
                static HISTORY: Cell<Residency> = const { Cell::new(Residency::UNKNOWN) };
            }
            let block = [0u128; 4];
            let at = block.as_ptr() as usize;
            let cached = (0..64)
                .filter(|_| {
                    HISTORY.set(Residency::UNKNOWN);
                    unsafe { choose_cached(&HISTORY, at, 32) }
                })
                .count();
            assert!(cached >= 48, "{cached}");
        }

        #[test]
        fn aligned_destinations_stream_once_the_thread_history_is_destroyed() {
            static CHOICES: std::sync::Mutex<Vec<[bool; 2]>> = std::sync::Mutex::new(Vec::new());
            static BLOCK: [u128; 4] = [0; 4];

            struct Teardown(Cell<Residency>);

            impl Borrow<Cell<Residency>> for Teardown {
                fn borrow(&self) -> &Cell<Residency> {
                    &self.0
                }
            }

            impl Drop for Teardown {
                fn drop(&mut self) {
                    record_choices();
                }
            }

            thread_local! {
                static HISTORY: Teardown = const {
                    Teardown(Cell::new(Residency {
                        calls_until_review: CACHED_CALLS_PER_PROBE,
                        ..Residency::UNKNOWN
                    }))
                };
            }

            fn record_choices() {
                let at = BLOCK.as_ptr() as usize;
                let choices = [at, at + 4].map(|dst| unsafe { choose_cached(&HISTORY, dst, 0) });
                CHOICES.lock().unwrap().push(choices);
            }

            std::thread::spawn(record_choices).join().unwrap();
            assert_eq!(*CHOICES.lock().unwrap(), [[true, true], [false, true]]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::residency::{Residency, choose_cached, prefetch_line, stream};
    use crate::xbox_rip::{ReturnAbi, RipEntry};
    use core::arch::x86_64::*;
    use core::cell::Cell;
    use core::mem::transmute;
    use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::{LazyLock, OnceLock};

    const LIVE: &str = "wave1_live";
    const LEAVES: &str = "wave1_leaves";

    const RVA_FIND_COMPONENT: u32 = 0x4e8f440;
    const RVA_SHAPE_ENTRY: u32 = 0x4e298a0;
    const RVA_TRANSFORM_PROGRAM: u32 = 0x5145290;
    const RVA_CIRCLE_CLAMP: u32 = 0x4e9a620;
    const RVA_CIRCLE_GRID_TEST: u32 = 0x4e9a6d0;
    const RVA_BIQUAD_256: u32 = 0x4dccdd0;
    const RVA_BIQUAD_BLOCK4: u32 = 0x4dcd7d0;
    const RVA_BOX_CLIP: u32 = 0x4e94350;
    const RVA_RECORD_PARTITION: u32 = 0xd31110;
    const RVA_ENVELOPE_256: u32 = 0x55d6820;
    const RVA_HANDLE_PROPERTIES: u32 = 0x4da33f0;
    const RVA_HANDLE_DEREF: u32 = 0x4da2450;
    const RVA_DISPATCH_ENABLED: u32 = 0x4e66e10;
    const RVA_QUEUE_DRAIN: u32 = 0x51e6970;
    const RVA_QUEUE_NOTIFY: usize = 0x156380;
    const RVA_SKIN_MATRICES: u32 = 0x534dba0;
    const RVA_SOLVE_POSE: usize = 0x4da5ae0;
    const SKIN_MATRIX_BYTES: usize = 48;
    const PREFETCHED_BONES: usize = 8;

    const PROPS_POOLS: usize = 0x75289a0;
    const PROPS_COUNT: usize = 0x75289ac;
    const PROPS_ENTRIES: usize = 0x75289b0;

    const QUEUE_DESC: usize = 0x99ab828;
    const QUEUE_CURSOR: usize = 0x99ab7c8;

    const RECORDS_END: usize = 0x957f170;
    const RECORDS_BASE: usize = 0x940bff0;
    const RECORDS_TABLE: usize = 0x76b8f40;
    const RECORD: usize = 0x20;

    const ONE_BITS: u32 = 0x3f80_0000;
    const SIGN_BIT: u32 = 0x8000_0000;
    const FLT_MAX_BITS: u32 = 0x7f7f_ffff;
    const VIEW_WIDTH_BITS: u32 = 0x4280_0000;
    const VIEW_HEIGHT_BITS: u32 = 0x4210_0000;

    const BOX_SILHOUETTES: usize = 0x6680960;
    const BOX_SILHOUETTE_STRIDE: usize = 17;
    const BOX_FACES: usize = 0x6680c40;
    const BOX_CORNERS: usize = 8;
    const CLIP_CAP: usize = 12;
    const CLIP_SLOTS: usize = 2 * CLIP_CAP;

    #[cfg(test)]
    pub(super) static TEST_IMAGE_BASE: core::sync::atomic::AtomicUsize =
        core::sync::atomic::AtomicUsize::new(0);

    #[inline(always)]
    fn image_base() -> usize {
        #[cfg(test)]
        {
            let base = TEST_IMAGE_BASE.load(Ordering::Acquire);
            if base != 0 {
                return base;
            }
        }
        crate::xbox_rip::image_base()
    }

    #[inline(always)]
    unsafe fn rd<T: Copy>(base: usize, off: usize) -> T {
        unsafe { (base.wrapping_add(off) as *const T).read_unaligned() }
    }

    #[inline(always)]
    unsafe fn wr<T>(base: usize, off: usize, value: T) {
        unsafe { (base.wrapping_add(off) as *mut T).write_unaligned(value) }
    }

    type IdentifyFn = unsafe extern "win64" fn(usize) -> u32;
    type VisitFn = unsafe extern "win64" fn(usize, usize);
    type NotifyFn = unsafe extern "win64" fn(u32);

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn find_component(list: usize, key: u32) -> usize {
        unsafe {
            if key > 0x3d || rd::<u32>(list, 8 + (key as usize >> 5) * 4) >> (key & 31) & 1 == 0 {
                return 0;
            }
            let mut node: usize = rd(list, 0);
            while node != 0 {
                let item: usize = rd(node, 0);
                let vtable: usize = rd(item, 0);
                let identify: IdentifyFn = transmute(rd::<usize>(vtable, 8));
                if identify(item) == key {
                    return item;
                }
                node = rd(node, 8);
            }
            0
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn handle_properties(
        id: u32,
        first: usize,
        second: usize,
        long_extra: usize,
        optional: usize,
        third: usize,
        fourth: usize,
    ) {
        unsafe {
            let image = image_base();
            if rd::<u32>(image, PROPS_COUNT) <= id {
                wr(first, 0, ONE_BITS);
                wr(second, 0, ONE_BITS);
                wr(long_extra, 0, 0u32);
                wr(optional, 0, 0u32);
                wr(third, 0, 0u32);
                return;
            }
            let entry = rd::<usize>(image, PROPS_ENTRIES).wrapping_add(id as usize * 0x18);
            let flags: u8 = rd(entry, 0x14);
            if flags & 1 == 0 {
                for out in [first, second, long_extra, optional, third, fourth] {
                    wr(out, 0, 0u32);
                }
                return;
            }
            let pool = rd::<u32>(entry, 0) as usize;
            let bank = (rd::<u32>(entry, 4) as usize) << 6;
            let bank = bank.wrapping_add(rd::<usize>(rd::<usize>(image, PROPS_POOLS), (pool << 5) + 8));
            let row = rd::<u32>(entry, 0xc) as usize;
            if flags & 6 == 2 {
                let short = rd::<usize>(bank, 8).wrapping_add(row << 4);
                let value: u32 = rd(short, 4);
                wr(first, 0, value);
                wr(second, 0, value);
                wr(long_extra, 0, 0u32);
                wr(optional, 0, 0u32);
                let value: u32 = rd(short, 8);
                wr(third, 0, value);
                wr(fourth, 0, value);
                return;
            }
            let long = rd::<usize>(bank, 0x18).wrapping_add(row << 5);
            let last;
            if flags & 2 != 0 || flags & 8 != 0 {
                if flags & 2 != 0 {
                    let value: u32 = rd(long, 4);
                    wr(first, 0, value);
                    wr(second, 0, value);
                } else {
                    wr(first, 0, ONE_BITS);
                    wr(second, 0, ONE_BITS);
                }
                let value: u32 = rd(long, 0xc);
                wr(third, 0, value);
                last = value;
            } else {
                wr(first, 0, rd::<u32>(long, 4));
                wr(second, 0, rd::<u32>(long, 8));
                wr(third, 0, rd::<u32>(long, 0xc));
                last = rd(long, 0x10);
            }
            wr(fourth, 0, last);
            wr(long_extra, 0, rd::<u32>(long, 0x14));
            let tail = if flags & 2 != 0 { 0 } else { rd::<u32>(long, 0x1c) };
            wr(optional, 0, tail);
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn read_u64_like_retail(address: usize) -> u64 {
        let value: u64;
        unsafe {
            core::arch::asm!(
                "mov {value}, qword ptr [{address}]",
                address = in(reg) address,
                value = lateout(reg) value,
                options(nostack, readonly, preserves_flags),
            );
        }
        value
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn handle_deref(pool: usize, handle: u32) -> u64 {
        unsafe {
            let mut index = handle & 0x3f_ffff;
            if index == 0x3f_ffff {
                index = u32::MAX;
            }
            let used: u8 = rd(rd::<usize>(pool, 0x60), (index >> 3) as usize);
            if used >> (index & 7) & 1 == 0 {
                return read_u64_like_retail(0);
            }
            let offset = index.wrapping_mul(rd::<u32>(pool, 0x40)) as usize;
            rd(rd::<usize>(pool, 0x38), offset)
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn dispatch_enabled(list: usize, context: usize) {
        unsafe {
            let mut index: u64 = 0;
            loop {
                let count = u64::from(rd::<u32>(list, 4));
                if index >= count {
                    return;
                }
                let mask = u64::from(rd::<u32>(list, 0x10) >> 22 & 0x1ff);
                if mask == 0 {
                    return;
                }
                let block = index & !63;
                let here = mask & (u64::MAX << (index & 63));
                let next = if here != 0 {
                    block + u64::from(here.trailing_zeros())
                } else {
                    block + 64 + u64::from(mask.trailing_zeros())
                };
                if next >= count {
                    return;
                }
                let item: usize = rd(rd::<usize>(list, 8), next as usize * 8);
                let visit: VisitFn = transmute(rd::<usize>(rd::<usize>(item, 0), 0x10));
                visit(item, context);
                index = next + 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn queue_drain() {
        unsafe {
            let image = image_base();
            let notify: NotifyFn = transmute(image + RVA_QUEUE_NOTIFY);
            let cursor = AtomicU32::from_ptr((image + QUEUE_CURSOR) as *mut u32);
            let desc: usize = rd(image, QUEUE_DESC);
            let count: u32 = rd(desc, 0xc);
            loop {
                let claimed = cursor.fetch_add(1, Ordering::SeqCst);
                if claimed >= count {
                    return;
                }
                let slot = claimed & 0x1ffff;
                let masks: usize = rd(desc, 0x28);
                let entries: usize = rd(desc, 0);
                let mask: u32 = rd(masks, slot as usize * 4);
                if !mask & rd::<u32>(desc, 0x30) != 0 || entries == 0 {
                    continue;
                }
                let record = entries.wrapping_add(slot.wrapping_mul(rd::<u32>(desc, 8)) as usize);
                let flags: u8 = rd(record, 0x10);
                wr(record, 0x10, flags & 0xfb);
                if flags & 4 != 0 || flags & 2 != 0 {
                    continue;
                }
                let target = rd::<u64>(record, 8) & !0xf;
                if target != 0 {
                    notify(rd(target as usize, 0x9c));
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn swap_records(a: usize, b: usize) {
        unsafe {
            let left: [u64; 4] = rd(a, 0);
            let right: [u64; 4] = rd(b, 0);
            wr(a, 0, right);
            wr(b, 0, left);
        }
    }

    #[inline(always)]
    unsafe fn partition_records(
        mut first: usize,
        mut last: usize,
        keep: impl Fn(usize) -> bool,
    ) -> usize {
        loop {
            while keep(first) {
                first += RECORD;
                if first == last {
                    return first;
                }
            }
            loop {
                last -= RECORD;
                if last == first {
                    return first;
                }
                if keep(last) {
                    break;
                }
            }
            unsafe { swap_records(first, last) };
            first += RECORD;
            if first == last {
                return first;
            }
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn record_partition() {
        unsafe {
            let image = image_base();
            let end_cell = AtomicU64::from_ptr((image + RECORDS_END) as *mut u64);
            let end = end_cell.load(Ordering::Relaxed) as usize;
            let base = image + RECORDS_BASE;
            let table = image + RECORDS_TABLE;
            wr(table, 0x70, [0u64; 2]);
            wr(table, 0x40, [0u64; 4]);
            wr(table, 0x00, [0u64; 4]);
            wr(table, 0x20, [0u64; 4]);
            wr(table, 0x50, [0u64; 4]);
            if end == base {
                wr(table, 0x70, base);
                wr(table, 0x78, base);
                return;
            }
            let alive = |r: usize| rd::<u8>(r, 0xc) & 1 != 0 && rd::<u64>(r, 0) != 0;
            let alive_end = partition_records(base, end, alive);
            let split = if alive_end == base {
                base
            } else {
                partition_records(base, alive_end, |r| rd::<u8>(r, 0x18) & 4 == 0)
            };
            wr(table, 0x70, split);
            wr(table, 0x78, alive_end);
            let mut cursor = base;
            for kind in 0..6u64 {
                wr(table, kind as usize * 16, cursor);
                if cursor != split {
                    cursor = partition_records(cursor, split, |r| rd::<u64>(r, 0x18) >> 30 & 7 == kind);
                }
                wr(table, kind as usize * 16 + 8, cursor);
            }
            wr(table, 0x60, cursor);
            wr(table, 0x68, split);
            end_cell.fetch_add((alive_end as u64).wrapping_sub(end as u64), Ordering::SeqCst);
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn biquad_256(
        samples: *mut f32,
        b0: f32,
        b1: f32,
        b2: f32,
        a1: f32,
        a2: f32,
        state: *mut [f32; 4],
    ) {
        unsafe {
            let [mut s0, mut s1, mut s2, mut s3] = state.read_unaligned();
            core::arch::asm!(
                "2:",
                "vmovss {x}, dword ptr [{p}]",
                "vmovaps {y}, {s0}",
                "vmovaps {z}, {s2}",
                "vfmadd231ss {y}, {x}, {b0}",
                "vfmadd231ss {s1}, {x}, {b1}",
                "vfmadd231ss {z}, {y}, {b0}",
                "vfmadd231ss {s3}, {y}, {b1}",
                "vmovaps {s0}, {s1}",
                "{{vex3}} vmulss {s1}, {y}, {a2}",
                "vfnmadd231ss {s0}, {y}, {a1}",
                "vfmsub231ss {s1}, {b2}, {x}",
                "vmovaps {s2}, {s3}",
                "{{vex3}} vmulss {s3}, {z}, {a2}",
                "vmovss dword ptr [{p}], {z}",
                "add {p}, 4",
                "vfnmadd231ss {s2}, {z}, {a1}",
                "vfmsub231ss {s3}, {b2}, {y}",
                "cmp {p}, {end}",
                "jne 2b",
                p = inout(reg) samples => _,
                end = in(reg) samples.wrapping_add(256),
                b0 = in(xmm_reg) b0,
                b1 = in(xmm_reg) b1,
                b2 = in(xmm_reg) b2,
                a1 = in(xmm_reg) a1,
                a2 = in(xmm_reg) a2,
                s0 = inout(xmm_reg) s0,
                s1 = inout(xmm_reg) s1,
                s2 = inout(xmm_reg) s2,
                s3 = inout(xmm_reg) s3,
                x = out(xmm_reg) _,
                y = out(xmm_reg) _,
                z = out(xmm_reg) _,
                options(nostack),
            );
            state.write_unaligned([s0, s1, s2, s3]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fmadd231_wide(mut dst: __m256, a: __m256, b: __m256) -> __m256 {
        unsafe {
            core::arch::asm!(
                "{{vex3}} vfmadd231ps {dst}, {a}, {b}",
                dst = inout(ymm_reg) dst,
                a = in(ymm_reg) a,
                b = in(ymm_reg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        dst
    }

    fn interleave_pair(rows: &[[u32; 8]; 4], k: usize) -> [u32; 8] {
        [rows[0][k], rows[1][k], rows[2][k], rows[3][k], rows[0][k + 1], rows[1][k + 1], rows[2][k + 1], rows[3][k + 1]]
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn biquad_block4_256(
        samples: *mut f32,
        b0: f32,
        b1: f32,
        b2: f32,
        a1: f32,
        a2: f32,
        state: *mut [f32; 4],
    ) {
        unsafe {
            let (p1, p2, p3) = (b0.to_bits(), b1.to_bits(), b2.to_bits());
            let (n4, n5) = (a1.to_bits() ^ SIGN_BIT, a2.to_bits() ^ SIGN_BIT);
            let neg_a1: __m256 = transmute([n4; 8]);
            let neg_a2: __m256 = transmute([n5; 8]);
            let row_a: __m256 = transmute([0, 0, 0, p1, p2, p3, n4, n5]);
            let row_b = fmadd231_wide(transmute([0, 0, p1, p2, p3, 0, n5, 0u32]), row_a, neg_a1);
            let row_c = fmadd231_wide(
                fmadd231_wide(transmute([0, p1, p2, p3, 0, 0, 0, 0u32]), row_b, neg_a1),
                row_a,
                neg_a2,
            );
            let row_d = fmadd231_wide(
                fmadd231_wide(transmute([p1, p2, p3, 0, 0, 0, 0, 0u32]), row_c, neg_a1),
                row_b,
                neg_a2,
            );
            let rows: [[u32; 8]; 4] = [transmute(row_a), transmute(row_b), transmute(row_c), transmute(row_d)];
            let m0: __m256 = transmute(interleave_pair(&rows, 0));
            let m2: __m256 = transmute(interleave_pair(&rows, 2));
            let m4: __m256 = transmute(interleave_pair(&rows, 4));
            let m6: __m256 = transmute(interleave_pair(&rows, 6));
            let [v0, v1, v2, v3] = state.cast::<[u32; 4]>().read_unaligned();
            let mut outputs: __m256 = transmute([v0, v0, v0, v0, v1, v1, v1, v1]);
            let mut inputs: __m256 = transmute([v2, v2, v2, v2, v3, v3, v3, v3]);
            core::arch::asm!(
                "2:",
                "{{vex3}} vmulps {acc}, {inputs}, {m4}",
                "{{vex3}} vfmadd231ps {acc}, {m6}, {outputs}",
                "vmovups {x:x}, xmmword ptr [{p}]",
                "vpermps {inputs}, {late_indices}, {x}",
                "vpermps {outputs}, {early_indices}, {x}",
                "{{vex3}} vfmadd231ps {acc}, {inputs}, {m0}",
                "{{vex3}} vfmadd231ps {acc}, {m2}, {outputs}",
                "vextractf128 {x:x}, {acc}, 1",
                "{{vex3}} vaddps {x:x}, {x:x}, {acc:x}",
                "vmovups xmmword ptr [{p}], {x:x}",
                "vpermps {outputs}, {late_indices}, {x}",
                "add {p}, 16",
                "cmp {p}, {end}",
                "jne 2b",
                p = inout(reg) samples => _,
                end = in(reg) samples.wrapping_add(256),
                late_indices = in(ymm_reg) _mm256_setr_epi32(3, 3, 3, 3, 2, 2, 2, 2),
                early_indices = in(ymm_reg) _mm256_setr_epi32(1, 1, 1, 1, 0, 0, 0, 0),
                m0 = in(ymm_reg) m0,
                m2 = in(ymm_reg) m2,
                m4 = in(ymm_reg) m4,
                m6 = in(ymm_reg) m6,
                outputs = inout(ymm_reg) outputs,
                inputs = inout(ymm_reg) inputs,
                acc = out(ymm_reg) _,
                x = out(ymm_reg) _,
                options(nostack),
            );
            let outputs: [u32; 8] = transmute(outputs);
            let inputs: [u32; 8] = transmute(inputs);
            state.cast::<[u32; 4]>().write_unaligned([outputs[0], outputs[5], inputs[0], inputs[5]]);
        }
    }

    macro_rules! pinned_binary {
        ($($name:ident => $insn:literal),* $(,)?) => {$(
            #[inline(always)]
            unsafe fn $name(a: __m128, b: __m128) -> __m128 {
                let out: __m128;
                unsafe {
                    core::arch::asm!(
                        concat!($insn, " {out}, {a}, {b}"),
                        out = lateout(xmm_reg) out,
                        a = in(xmm_reg) a,
                        b = in(xmm_reg) b,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                out
            }
        )*};
    }

    macro_rules! pinned_fused {
        ($($name:ident => $insn:literal),* $(,)?) => {$(
            #[inline(always)]
            unsafe fn $name(mut dst: __m128, a: __m128, b: __m128) -> __m128 {
                unsafe {
                    core::arch::asm!(
                        concat!($insn, " {dst}, {a}, {b}"),
                        dst = inout(xmm_reg) dst,
                        a = in(xmm_reg) a,
                        b = in(xmm_reg) b,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                dst
            }
        )*};
    }

    pinned_binary!(vadd => "{{vex3}} vaddps", vsub => "{{vex3}} vsubps", vmul => "{{vex3}} vmulps");
    pinned_fused!(
        vfmadd213 => "{{vex3}} vfmadd213ps",
        vfmadd231 => "{{vex3}} vfmadd231ps",
        vfmadd132 => "{{vex3}} vfmadd132ps",
        vfmsub213 => "{{vex3}} vfmsub213ps",
        vfmsub231 => "{{vex3}} vfmsub231ps",
        vfnmadd132 => "{{vex3}} vfnmadd132ps",
        vfnmadd231 => "{{vex3}} vfnmadd231ps",
        vfnmsub213 => "{{vex3}} vfnmsub213ps",
        vfnmsub231 => "{{vex3}} vfnmsub231ps",
        vfmadd213ss => "{{vex3}} vfmadd213ss",
    );

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn envelope_coefficient(time: f32) -> f32 {
        unsafe {
            let x = _mm_max_ps(_mm_set1_ps(f32::from_bits(0x3727_c5ac)), _mm_set1_ps(time));
            let r = _mm_rcp_ps(x);
            let e = vfmsub213(x, r, _mm_set1_ps(1.0));
            let x = vfnmadd132(e, r, r);
            let x = vmul(x, _mm_set1_ps(f32::from_bits(0xb911_2323)));
            let x = _mm_min_ps(x, _mm_set1_ps(129.0));
            let x = _mm_max_ps(x, _mm_set1_ps(f32::from_bits(0xc2fd_ffff)));
            let n = _mm_cvtps_epi32(vadd(x, _mm_set1_ps(-0.5)));
            let f = vsub(x, _mm_cvtepi32_ps(n));
            let mut p = _mm_set1_ps(f32::from_bits(0x3c5d_be69));
            for c in [0x3d55_09f9u32, 0x3e77_3cc5, 0x3f31_68b3, 0x3f80_0016] {
                p = vfmadd213(p, f, _mm_set1_ps(f32::from_bits(c)));
            }
            let scale = _mm_add_epi32(_mm_slli_epi32::<23>(n), _mm_set1_epi32(ONE_BITS as i32));
            _mm_cvtss_f32(vmul(p, _mm_castsi128_ps(scale)))
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn envelope_256(samples: *mut f32, attack: f32, release: f32, state: *mut [f32; 4]) {
        unsafe {
            let rising = envelope_coefficient(attack);
            let falling = envelope_coefficient(release);
            let floor = f32::from_bits(0x2338_77aa);
            let mut previous = state.cast::<f32>().read_unaligned();
            for block in 0..64 {
                let at = samples.add(block * 4);
                let mut out = [0f32; 4];
                for (k, slot) in out.iter_mut().enumerate() {
                    let x = at.add(k).read_unaligned();
                    let c = if x <= previous { falling } else { rising };
                    let x_lanes = _mm_set1_ps(x);
                    let gap = vsub(_mm_set1_ps(previous), x_lanes);
                    previous = _mm_cvtss_f32(vfmadd213(gap, _mm_set1_ps(c), x_lanes));
                    *slot = previous;
                }
                for (k, value) in out.into_iter().enumerate() {
                    at.add(k).write_unaligned(if floor <= value { value } else { 0.0 });
                }
            }
            state.write_unaligned([previous; 4]);
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn circle_clamp(object: usize, query: *const f32) -> u64 {
        unsafe { circle_grid_overlap(object, clamped_query(object, query)) as u64 }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe fn clamped_query(object: usize, query: *const f32) -> __m128 {
        unsafe {
            let v = _mm_loadu_ps(query);
            let z: f32 = rd(query as usize, 8);
            let high: f32 = rd(object, 0xa8);
            if z >= rd::<f32>(object, 0x88) && z < high {
                return v;
            }
            let low = _mm_loadu_ps((object + 0x80) as *const f32);
            let high = _mm_set1_ps(high);
            let z = _mm_set1_ps(z);
            let w = _mm_set1_ps(rd(query as usize, 0xc));
            let radius = {
                let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                let from_low = vsub(v, low);
                let from_high = vsub(z, high);
                let square = vmul(v, v);
                let from_low = _mm_and_ps(_mm_shuffle_ps::<0xaa>(from_low, from_low), abs);
                let square = _mm_shuffle_ps::<0xff>(square, square);
                let from_high = _mm_and_ps(from_high, abs);
                let d = _mm_min_ps(from_high, from_low);
                let left = vfnmadd231(square, d, d);
                let inside = _mm_cmple_ps(d, w);
                _mm_and_ps(inside, _mm_rcp_ps(_mm_rsqrt_ps(left)))
            };
            _mm_insert_ps::<0x30>(v, radius)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn lane_max(v: __m128) -> __m128 {
        let m = _mm_max_ps(_mm_broadcastss_ps(v), _mm_shuffle_ps::<0x55>(v, v));
        _mm_max_ps(m, _mm_shuffle_ps::<0xaa>(v, v))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn lane_min(v: __m128) -> __m128 {
        let m = _mm_min_ps(_mm_broadcastss_ps(v), _mm_shuffle_ps::<0x55>(v, v));
        _mm_min_ps(m, _mm_shuffle_ps::<0xaa>(v, v))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn slab_entry(lo: __m128, span: __m128, negated: __m128, ascending: __m128, near: __m128, far: __m128, limit: __m128) -> __m128 {
        unsafe {
            let zero = _mm_setzero_ps();
            let max = _mm_set1_ps(f32::MAX);
            let min = _mm_set1_ps(f32::MIN);
            let first = vsub(_mm_blendv_ps(near, far, ascending), lo);
            let second = vsub(_mm_blendv_ps(far, near, ascending), lo);
            let outside = _mm_blendv_ps(max, min, _mm_cmple_ps(zero, vmul(first, second)));
            let reciprocal = _mm_rcp_ps(span);
            let error = vfmsub231(_mm_set1_ps(1.0), span, reciprocal);
            let flat = _mm_cmpeq_ps(span, negated);
            let inverse = vfnmadd132(error, reciprocal, reciprocal);
            let enter = _mm_blendv_ps(vmul(inverse, first), min, flat);
            let exit = _mm_blendv_ps(vmul(inverse, second), outside, flat);
            let enter = lane_max(enter);
            let exit = lane_min(exit);
            let hit = _mm_and_ps(_mm_and_ps(_mm_cmple_ps(zero, exit), _mm_cmple_ps(enter, limit)), _mm_cmplt_ps(enter, exit));
            _mm_blendv_ps(min, _mm_max_ps(enter, zero), hit)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn flip_sign(v: __m128) -> __m128 {
        _mm_xor_ps(v, _mm_set1_ps(-0.0))
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn shape_entry_distance(
        shape: usize,
        out: *mut __m128,
        origin: *const __m128,
        extent: *const __m128,
        limit: *const __m128,
    ) {
        unsafe {
            let min = _mm_set1_ps(f32::MIN);
            let kind = rd::<u32>(shape, 0x80);
            let result = match kind {
                1 | 3 | 7 | 8 => {
                    let q = origin.read_unaligned();
                    let h = extent.read_unaligned();
                    let m = limit.read_unaligned();
                    let lo: __m128 = rd(shape, 0);
                    match kind {
                        1 => {
                            let span = vsub(rd(shape, 0x10), lo);
                            let negated = flip_sign(span);
                            let ascending = _mm_cmplt_ps(negated, span);
                            slab_entry(lo, span, negated, ascending, vadd(q, h), vsub(q, h), m)
                        }
                        3 => {
                            let grown = vadd(h, rd(shape, 0x30));
                            let axis: __m128 = rd(shape, 0x10);
                            let scale: __m128 = rd(shape, 0x20);
                            let span = vmul(axis, scale);
                            let negated = vfnmsub213(scale, axis, _mm_setzero_ps());
                            let ascending = _mm_cmplt_ps(_mm_setzero_ps(), span);
                            slab_entry(lo, span, negated, ascending, vadd(grown, q), vsub(q, grown), m)
                        }
                        7 => {
                            let grown = vadd(h, rd(shape, 0x20));
                            let span = vsub(rd(shape, 0x10), lo);
                            let negated = flip_sign(span);
                            let ascending = _mm_cmplt_ps(negated, span);
                            slab_entry(lo, span, negated, ascending, vadd(grown, q), vsub(q, grown), m)
                        }
                        _ => oriented_entry(shape, q, h, m),
                    }
                }
                _ => min,
            };
            out.write_unaligned(result);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn oriented_entry(shape: usize, q: __m128, h: __m128, m: __m128) -> __m128 {
        unsafe {
            let min = _mm_set1_ps(f32::MIN);
            let abs = _mm_set1_ps(f32::from_bits(0x7fff_ffff));
            let reach = vadd(_mm_and_ps(abs, rd(shape, 0x10)), _mm_and_ps(abs, rd(shape, 0x20)));
            let reach = vadd(vadd(_mm_and_ps(abs, rd(shape, 0)), h), reach);
            let gap = _mm_and_ps(vsub(rd(shape, 0x30), q), abs);
            if !_mm_movemask_ps(_mm_cmple_ps(gap, reach)) & 7 != 0 {
                return min;
            }
            let row0: __m128 = rd(shape, 0x40);
            let row1: __m128 = rd(shape, 0x50);
            let row2: __m128 = rd(shape, 0x60);
            let radius = vmul(_mm_and_ps(row0, abs), _mm_broadcastss_ps(h));
            let radius = vfmadd213(_mm_shuffle_ps::<0x55>(h, h), _mm_and_ps(row1, abs), radius);
            let radius = vfmadd213(_mm_shuffle_ps::<0xaa>(h, h), _mm_and_ps(row2, abs), radius);
            let local = vfmadd213(_mm_broadcastss_ps(q), row0, rd(shape, 0x70));
            let local = vfmadd231(local, row1, _mm_shuffle_ps::<0x55>(q, q));
            let local = vfmadd231(local, row2, _mm_shuffle_ps::<0xaa>(q, q));
            let inside = _mm_cmple_ps(_mm_and_ps(local, abs), vadd(radius, _mm_set1_ps(1.0)));
            if !_mm_movemask_ps(inside) & 7 != 0 {
                return min;
            }
            let t = vsub(_mm_set_ss(1.0), radius);
            let t = vmul(vadd(t, local), _mm_set_ss(0.5));
            let t = _mm_broadcastss_ps(t);
            _mm_blendv_ps(min, _mm_max_ps(t, _mm_setzero_ps()), _mm_cmplt_ps(t, m))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn load_vec3(at: usize) -> __m128 {
        unsafe {
            let v: __m128;
            core::arch::asm!(
                "vmovq {v}, qword ptr [{at}]",
                "vinsertps {v}, {v}, dword ptr [{at} + 8], 0x20",
                v = out(xmm_reg) v,
                at = in(reg) at,
                options(pure, readonly, nostack, preserves_flags),
            );
            _mm_shuffle_ps::<0x24>(v, v)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn store_vec3(at: usize, value: __m128) {
        let [x, y, z, _]: [u32; 4] = unsafe { transmute(value) };
        unsafe {
            wr(at, 0, [x, y]);
            wr(at, 8, z);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn splat_register(registers: usize, index: u16, lane: usize) -> __m128 {
        _mm_set1_ps(unsafe { rd(registers, index as usize * 4 + lane * 4) })
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn transform_program(program: usize, registers: *const usize) {
        unsafe {
            let header: [u16; 4] = rd(program, 0);
            let [adds, scales, rotations, scalars] = header.map(usize::from);
            let mut op = program + 8;
            let mut constants = op + 6 * (adds + scales + rotations + scalars);
            if adds != 0 {
                let regs = registers.read_unaligned();
                for _ in 0..adds {
                    let (a, b, d) = (rd::<u16>(op, 0), rd::<u16>(op, 2), rd::<u16>(op, 4));
                    let base = load_vec3(regs + a as usize * 4);
                    let offset = load_vec3(constants);
                    let weight = splat_register(regs, b, 0);
                    store_vec3(regs + d as usize * 4, vfmadd213(weight, offset, base));
                    constants += 12;
                    op += 6;
                }
            }
            if scales != 0 {
                let regs = registers.read_unaligned();
                for _ in 0..scales {
                    let (a, b, d) = (rd::<u16>(op, 0), rd::<u16>(op, 2), rd::<u16>(op, 4));
                    let base = load_vec3(regs + a as usize * 4);
                    let factor = load_vec3(constants);
                    let weight = splat_register(regs, b, 0);
                    store_vec3(regs + d as usize * 4, vfmadd213(weight, vmul(factor, base), base));
                    constants += 12;
                    op += 6;
                }
            }
            let mut scalar_count = scalars;
            if rotations != 0 {
                rotate_registers(program, registers, &mut op, constants);
                scalar_count = rd::<u16>(program, 6) as usize;
            }
            if scalar_count != 0 {
                let regs = registers.read_unaligned();
                let weights = program + 8 + 18 * (adds + scales) + 22 * rotations + 6 * scalars;
                for k in 0..scalar_count {
                    let (a, b, d) = (rd::<u16>(op, 0), rd::<u16>(op, 2), rd::<u16>(op, 4));
                    let c = _mm_set_ss(rd(weights, k * 4));
                    let r = vfmadd213ss(_mm_set_ss(rd(regs, b as usize * 4)), c, _mm_set_ss(rd(regs, a as usize * 4)));
                    wr(regs, d as usize * 4, _mm_cvtss_f32(r));
                    op += 6;
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rotate_registers(program: usize, registers: *const usize, op: &mut usize, mut constants: usize) {
        unsafe {
            let sign_bit = _mm_set1_ps(-0.0);
            let bias = _mm_setr_ps(-0.0, -0.0, -0.0, -1.0);
            let half = _mm_set1_ps(-0.5);
            let zero = _mm_setzero_ps();
            let mut done = 0u16;
            loop {
                let regs = registers.read_unaligned();
                let q: __m128 = rd(constants, 0);
                constants += 16;
                let (a, b, d) = (rd::<u16>(*op, 0), rd::<u16>(*op, 2), rd::<u16>(*op, 4));
                let weight = splat_register(regs, b, 0);
                let input: __m128 = rd(regs, a as usize * 4);
                let p1 = _mm_shuffle_ps::<0x55>(input, input);
                let sign = _mm_and_ps(_mm_shuffle_ps::<0xff>(q, q), sign_bit);
                let t = vadd(_mm_xor_ps(sign, q), bias);
                let v = vfmsub213(t, weight, bias);
                let sq = vmul(v, v);
                let pair = vadd(sq, _mm_shuffle_ps::<0xb1>(sq, sq));
                let sum = vadd(pair, _mm_shuffle_ps::<0x4e>(pair, pair));
                let sum = _mm_shuffle_ps::<0>(sum, sum);
                let r = _mm_rsqrt_ps(sum);
                let e = vfmsub213(vmul(vmul(r, r), sum), half, half);
                let inv = vfmadd132(e, r, r);
                let u = vmul(inv, v);
                let nu = vfnmsub213(inv, v, zero);
                let p0 = _mm_shuffle_ps::<0>(input, input);
                let p3 = _mm_shuffle_ps::<0xff>(input, input);
                let w = _mm_blend_ps::<0xa>(nu, u);
                let acc = vfmadd213(_mm_shuffle_ps::<0x1b>(w, w), p0, vmul(u, p3));
                let p2 = _mm_shuffle_ps::<0xaa>(input, input);
                let x = _mm_castpd_ps(_mm_shuffle_pd::<1>(_mm_castps_pd(u), _mm_castps_pd(nu)));
                let y = _mm_blend_ps::<9>(nu, u);
                let y = _mm_shuffle_ps::<0xb1>(y, y);
                let acc = vfmadd213(x, p1, acc);
                wr(regs, d as usize * 4, vfmadd213(y, p2, acc));
                *op += 6;
                done = done.wrapping_add(1);
                if done >= rd::<u16>(program, 4) {
                    return;
                }
            }
        }
    }

    #[inline]
    fn low_mask_vector(count: u32) -> u64 {
        if count >= 64 { u64::MAX } else { !(u64::MAX << count) }
    }

    #[inline]
    fn shift_vector(mask: u64, count: u32) -> u64 {
        if count >= 64 { 0 } else { mask << count }
    }

    #[inline]
    fn low_mask_wrapping(count: u32) -> u64 {
        !(u64::MAX << (count & 63))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn edge_carry(x: f32, y: f32, square: f32, width: i32, saturate: bool) -> u64 {
        let rest = square - y * y;
        let reach = rest.sqrt();
        let start = _mm_cvttss_si32(_mm_set_ss(x - reach)).max(0);
        let end = _mm_cvttss_si32(_mm_set_ss((x + 1.0) + reach));
        let end = if end >= width { width } else { end };
        let end = if start > end { start } else { end };
        let count = end.wrapping_sub(start) as u32;
        if saturate && count == 64 {
            u64::MAX
        } else {
            low_mask_wrapping(count) << (start as u32 & 63)
        }
    }

    struct RowSpans {
        start: __m128i,
        count: __m128i,
    }

    impl RowSpans {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn masks(self) -> __m256i {
            let zero = _mm_setzero_si128();
            let count = _mm256_cvtepu32_epi64(_mm_max_epi32(self.count, zero));
            let start = _mm256_cvtepu32_epi64(self.start);
            let ones = _mm256_set1_epi64x(-1);
            let low = _mm256_xor_si256(ones, _mm256_sllv_epi64(ones, count));
            _mm256_sllv_epi64(low, start)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn row_spans(dy: __m128, square: __m128, x: __m128, x_next: __m128, width: __m128) -> RowSpans {
        let reach = _mm_rcp_ps(_mm_rsqrt_ps(_mm_fnmadd_ps(dy, dy, square)));
        let low = _mm_max_ps(_mm_setzero_ps(), _mm_sub_ps(x, reach));
        let high = _mm_min_ps(width, _mm_add_ps(reach, x_next));
        let start = _mm_cvttps_epi32(low);
        let count = _mm_sub_epi32(_mm_cvttps_epi32(high), start);
        RowSpans { start, count }
    }

    #[inline]
    fn grid_bit(grid: usize, index: i32) -> bool {
        let index = index as u32;
        let word: u64 = unsafe { rd(grid, (index >> 6) as usize * 8) };
        (word >> (index & 63)) & 1 != 0
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn circle_grid_test(grid: usize, query: *const __m128) -> bool {
        unsafe { circle_grid_overlap(grid, query.read_unaligned()) }
    }

    #[inline(always)]
    unsafe fn circle_grid_overlap(grid: usize, query: __m128) -> bool {
        unsafe {
            let radius = _mm_shuffle_ps::<0xff>(query, query);
            if _mm_movemask_ps(_mm_cmple_ss(radius, _mm_setzero_ps())) & 1 != 0 {
                return false;
            }
            let origin: __m128 = rd(grid, 0x80);
            let scale = _mm_set1_ps(rd(grid, 0xa4));
            let v: [f32; 4] = transmute(_mm_mul_ps(scale, _mm_sub_ps(query, origin)));
            let [x, y, _, radius] = v;
            let width = rd::<i8>(grid, 0xa0) as i32;
            let rows = rd::<i8>(grid, 0xa1) as i32;
            let stride: u8 = rd(grid, 0xa2);
            // With this margin the circle spans every column of the first
            // four rows even after the retail reciprocal-square-root estimate.
            // Test just the first packed word, which can prove an early hit.
            if radius > 2.0 * (x.abs() + y.abs() + 64.0)
                && radius < 1.0e9 && rows > 0 && width > 0 && width <= i32::from(stride)
            {
                let mask = low_mask_vector(width as u32);
                let mask = match stride {
                    0x10 => mask * 0x0001_0001_0001_0001,
                    0x20 => mask | (mask << 32),
                    0x40 => mask,
                    _ => 0,
                };
                if mask & rd::<u64>(grid, 0) != 0 {
                    return true;
                }
            }
            circle_grid_rows(grid, x, y, radius, width, rows, stride)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn circle_grid_rows(
        grid: usize, x: f32, y: f32, radius: f32, width: i32, rows: i32, stride: u8,
    ) -> bool {
        unsafe {
            let square = radius * radius;
            let width_f = width as f32;
            let reach = if 0.0 > x || width_f <= x || x.is_nan() {
                let rest = if 0.0 > x {
                    _mm_cvtss_f32(_mm_fnmadd_ss(_mm_set_ss(x), _mm_set_ss(x), _mm_set_ss(square)))
                } else {
                    let gap = x - width_f;
                    _mm_cvtss_f32(_mm_fnmadd_ss(_mm_set_ss(gap), _mm_set_ss(gap), _mm_set_ss(square)))
                };
                if 0.0 <= rest { rest.sqrt() } else { 0.0 }
            } else {
                radius
            };
            let first = _mm_cvttss_si32(_mm_floor_ss(_mm_setzero_ps(), _mm_set_ss(y - reach))).max(0);
            let last = _mm_cvttss_si32(_mm_ceil_ss(_mm_setzero_ps(), _mm_set_ss(reach + y)));
            let last = if rows < last { rows } else { last };
            if first >= last {
                return false;
            }
            let aligned = first & !3;
            let end = (last & !3).wrapping_add(if last & !3 == last { 0 } else { 4 });
            let carry_ready = aligned == 0 && !(square < y * y || square.is_nan() || y.is_nan());
            let start_dy = _mm_add_ps(
                _mm_set1_ps((y + -1.0) - aligned as f32),
                _mm_setr_ps(0.0, -1.0, -2.0, -3.0),
            );
            let lanes_square = _mm_set1_ps(square);
            let lanes_x = _mm_set1_ps(x);
            let lanes_next = _mm_add_ps(lanes_x, _mm_set1_ps(1.0));
            let lanes_width = _mm_set1_ps(width_f);
            let step = _mm_set1_ps(-4.0);
            match stride {
                0x20 => {
                    let mut carry = if carry_ready { edge_carry(x, y, square, width, false) } else { 0 };
                    let mut word = (aligned as u32 >> 1) as u64;
                    let stop = end >> 1;
                    if (word as i32) < stop {
                        let stop = stop as u32 as u64;
                        let mut dy = start_dy;
                        loop {
                            let spans = row_spans(dy, lanes_square, lanes_x, lanes_next, lanes_width);
                            let m: [u64; 4] = transmute(spans.masks());
                            let low = carry | m[0] | ((m[0] | m[1]) << 32);
                            let high = m[1] | ((m[2] | m[3]) << 32) | m[2];
                            let grid_low: u64 = rd(grid, word as usize * 8);
                            let grid_high: u64 = rd(grid, word as usize * 8 + 8);
                            if (low & grid_low) | (high & grid_high) != 0 {
                                return true;
                            }
                            dy = _mm_add_ps(step, dy);
                            carry = m[3];
                            word += 2;
                            if word >= stop {
                                break;
                            }
                        }
                    }
                }
                0x10 => {
                    let mut carry = if carry_ready { edge_carry(x, y, square, width, false) } else { 0 };
                    let mut word = (aligned as u32 >> 2) as u64;
                    let stop = end >> 2;
                    if (word as i32) < stop {
                        let stop = stop as u32 as u64;
                        let mut dy = start_dy;
                        loop {
                            let spans = row_spans(dy, lanes_square, lanes_x, lanes_next, lanes_width);
                            let count = transmute::<__m128i, [i32; 4]>(spans.count).map(|c| c.max(0) as u32);
                            let start: [u32; 4] = transmute(spans.start);
                            let m0 = shift_vector(low_mask_vector(count[0]), start[0]);
                            let m1 = shift_vector(low_mask_vector(count[1]), start[1]);
                            let m2 = ((low_mask_wrapping(count[2] & 0xff) as u32) as u64) << ((start[2] & 0xff) & 63);
                            let m3 = low_mask_wrapping(count[3] & 0xff) << ((start[3] & 0xff) & 63);
                            let packed = ((((m2 | m3) as u32) as u64) << 48)
                                | ((((m1 | m2) as u32) as u64) << 32)
                                | ((m0 | m1) << 16)
                                | carry
                                | m0;
                            if packed & rd::<u64>(grid, word as usize * 8) != 0 {
                                return true;
                            }
                            dy = _mm_add_ps(step, dy);
                            carry = m3;
                            word += 1;
                            if word == stop {
                                break;
                            }
                        }
                    }
                }
                0x40 => {
                    let mut carry = if carry_ready { edge_carry(x, y, square, width, true) } else { 0 };
                    if aligned < end {
                        let mut row = aligned as u32 as u64;
                        let mut dy = start_dy;
                        loop {
                            let spans = row_spans(dy, lanes_square, lanes_x, lanes_next, lanes_width);
                            let full = _mm_cmpeq_epi32(spans.count, _mm_set1_epi32(64));
                            let m = _mm256_or_si256(spans.masks(), _mm256_cvtepi32_epi64(full));
                            let previous = _mm256_permute4x64_epi64::<0x90>(m);
                            let masks = _mm256_or_si256(m, _mm256_blend_epi32::<3>(previous, _mm256_set1_epi64x(carry as i64)));
                            let bits: __m256i = rd(grid, row as usize * 8);
                            if _mm256_testz_si256(bits, masks) == 0 {
                                return true;
                            }
                            dy = _mm_add_ps(step, dy);
                            carry = _mm256_extract_epi64::<3>(m) as u64;
                            row += 4;
                            if (row as i64) >= end as i64 {
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
            if !(y >= 0.0) || !((rows as i8 as i32 as f32) > y) {
                return false;
            }
            let pitch = stride as i8 as i32;
            let row = _mm_cvttss_si32(_mm_set_ss(y));
            let left = _mm_cvttss_si32(_mm_floor_ss(_mm_setzero_ps(), _mm_set_ss(x - radius)));
            let left_hit = left >= 0 && left < width && grid_bit(grid, pitch.wrapping_mul(row).wrapping_add(left));
            let right = _mm_cvttss_si32(_mm_floor_ss(_mm_setzero_ps(), _mm_set_ss(x + radius)));
            if right < 0 || right >= width {
                return left_hit;
            }
            left_hit || grid_bit(grid, pitch.wrapping_mul(row).wrapping_add(right))
        }
    }

    #[repr(C, align(16))]
    struct Pose([__m128; 3]);

    type SolvePoseFn = unsafe extern "win64" fn(usize, *mut Pose, u32);

    #[inline]
    unsafe fn bone_flagged(flags: usize, bone: u32) -> bool {
        let word: u32 = unsafe { rd(flags, (bone >> 5) as usize * 4) };
        word >> (bone & 31) & 1 != 0
    }

    #[inline]
    unsafe fn bone_parent(skeleton: usize, bone: i32) -> i32 {
        unsafe {
            let split: i32 = rd(skeleton, 0x1d0);
            let (table, base) = if split <= bone {
                (skeleton + 0x198, split)
            } else {
                (rd::<usize>(skeleton, 0x18).wrapping_add(0x40), 0)
            };
            let parents: usize = rd(table, 0);
            i32::from(rd::<i16>(parents, (bone.wrapping_sub(base) as isize as usize).wrapping_mul(2)))
        }
    }

    #[inline]
    unsafe fn read_pose(entry: usize) -> (__m128, __m128) {
        unsafe { (rd(entry, 0), rd(entry, 0x10)) }
    }

    unsafe fn solved_pose(skeleton: usize, bone: u32) -> (__m128, __m128) {
        unsafe {
            let solve: SolvePoseFn = transmute(image_base() + RVA_SOLVE_POSE);
            let mut pose = Pose([_mm_setzero_ps(); 3]);
            solve(skeleton, &mut pose, bone);
            (pose.0[0], pose.0[1])
        }
    }

    unsafe fn flagged_pose(skeleton: usize, flags: usize, bone: u32) -> (__m128, __m128) {
        unsafe {
            let poses: usize = rd(skeleton, 0);
            let index: u32 = rd(skeleton, 0x1d8);
            let layout = poses.wrapping_add((index as i32 as isize as usize).wrapping_mul(96)).wrapping_add(0x30);
            let entries = poses.wrapping_add(index as usize * 48).wrapping_add(0x30);
            let mut node = bone as i32;
            let child = loop {
                if node == 0 {
                    let slot: i16 = rd(layout, 0);
                    if slot == -1 {
                        return solved_pose(skeleton, 0);
                    }
                    return read_pose(entries.wrapping_add((slot as isize as usize).wrapping_mul(48)));
                }
                let child = node;
                node = bone_parent(skeleton, child);
                if !bone_flagged(flags, node as u32) {
                    break child;
                }
            };
            if child == -1 {
                return read_pose(poses.wrapping_add(index as usize * 48));
            }
            let slot: i16 = rd(layout, (child as isize as usize).wrapping_mul(2));
            if slot == -1 {
                return solved_pose(skeleton, child as u32);
            }
            read_pose(entries.wrapping_add((slot as isize as usize).wrapping_mul(48)))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn splat_at(base: usize, at: usize) -> __m128 {
        _mm_set1_ps(unsafe { rd(base, at) })
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn parent_column(parent: usize, at: usize, [row0, row1, row2]: [__m128; 3]) -> __m128 {
        unsafe {
            let c = vmul(splat_at(parent, at), row0);
            let c = vfmadd231(c, row1, splat_at(parent, at + 4));
            vfmadd231(c, row2, splat_at(parent, at + 8))
        }
    }

    #[inline]
    unsafe fn parent_matrix(skeleton: usize, bone: u32) -> usize {
        unsafe {
            let split: i32 = rd(skeleton, 0x1d0);
            let (table, base) = if split > bone as i32 {
                (rd::<usize>(skeleton, 0x18).wrapping_add(0x30), 0)
            } else {
                (skeleton + 0x1a0, split)
            };
            rd::<usize>(table, 0).wrapping_add(((bone as i32).wrapping_sub(base) as isize as usize).wrapping_mul(64))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bone_matrix(skeleton: usize, bone: u32, q: __m128, t: __m128, s: __m128) -> [__m128; 3] {
        unsafe {
            let doubled = vadd(q, q);
            let w = _mm_shuffle_ps::<0xff>(q, q);
            let yzx = _mm_shuffle_ps::<0xc9>(q, q);
            let zxy = _mm_shuffle_ps::<0xd2>(q, q);
            let doubled_yzx = _mm_shuffle_ps::<0xc9>(doubled, doubled);
            let doubled_zxy = _mm_shuffle_ps::<0xd2>(doubled, doubled);
            let cross = vmul(doubled_yzx, w);
            let diagonal = vfmsub213(doubled_yzx, yzx, _mm_set1_ps(1.0));
            let product = vmul(yzx, doubled);
            let parent = parent_matrix(skeleton, bone);
            let cross = vfmadd231(cross, zxy, doubled);
            let product = vfnmadd231(product, w, doubled_zxy);
            let diagonal = vfnmsub231(diagonal, doubled_zxy, zxy);
            let lo = _mm_blend_ps::<3>(diagonal, _mm_blend_ps::<2>(cross, product));
            let x_row = _mm_blend_ps::<3>(product, _mm_blend_ps::<2>(diagonal, cross));
            let y_row = _mm_blend_ps::<3>(cross, _mm_blend_ps::<2>(product, diagonal));
            let row0 = vmul(x_row, _mm_shuffle_ps::<0x00>(s, s));
            let row1 = vmul(y_row, _mm_shuffle_ps::<0x55>(s, s));
            let row2 = vmul(lo, _mm_shuffle_ps::<0xaa>(s, s));
            let rows = [row0, row1, row2];
            let c0 = parent_column(parent, 0, rows);
            let c1 = parent_column(parent, 0x10, rows);
            let c2 = parent_column(parent, 0x20, rows);
            let c3 = vfmadd213(splat_at(parent, 0x30), row0, t);
            let c3 = vfmadd231(c3, row1, splat_at(parent, 0x34));
            let c3 = vfmadd231(c3, row2, splat_at(parent, 0x38));
            let lo02 = _mm_unpacklo_ps(c0, c2);
            let hi02 = _mm_unpackhi_ps(c0, c2);
            let lo13 = _mm_unpacklo_ps(c1, c3);
            let hi13 = _mm_unpackhi_ps(c1, c3);
            [_mm_unpacklo_ps(lo02, lo13), _mm_unpackhi_ps(lo02, lo13), _mm_unpacklo_ps(hi02, hi13)]
        }
    }

    thread_local! {
        static SKIN_RESIDENCY: Cell<Residency> = const { Cell::new(Residency::UNKNOWN) };
    }

    #[inline(always)]
    unsafe fn mapped_skin_bone(layout: usize, remap: usize, bones: usize, i: usize) -> (u32, u16) {
        unsafe {
            let bone = usize::from(rd::<u16>(bones, i * 2));
            let slot: u16 = rd(layout, bone * 2);
            if slot != u16::MAX {
                return (bone as u32, slot);
            }
            let bone = rd::<i16>(remap, bone * 2) as isize as usize;
            (bone as u32, rd(layout, bone.wrapping_mul(2)))
        }
    }

    #[inline(always)]
    unsafe fn prefetch_skin_bone(skeleton: usize, layout: usize, remap: usize, entries: usize, bones: usize, i: usize) {
        unsafe {
            let (bone, slot) = mapped_skin_bone(layout, remap, bones, i);
            let entry = entries.wrapping_add((slot as i16 as isize as usize).wrapping_mul(48));
            prefetch_line(entry);
            prefetch_line(entry.wrapping_add(47));
            prefetch_line(parent_matrix(skeleton, bone));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn store_row<const STREAM: bool>(at: usize, value: __m128) {
        unsafe {
            if STREAM {
                stream(at, value);
            } else {
                _mm_storeu_ps(at as *mut f32, value);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn write_skin_matrices<const STREAM: bool>(skeleton: usize, out: usize, count: u32, bones: usize) {
        unsafe {
            let poses: usize = rd(skeleton, 0);
            let index: u32 = rd(skeleton, 0x1d8);
            let bone_count: u32 = rd(skeleton, 0x1d4);
            let layout = poses.wrapping_add((index as i32 as isize as usize).wrapping_mul(96)).wrapping_add(0x30);
            let entries = poses.wrapping_add(index as usize * 48).wrapping_add(0x30);
            let remap = layout.wrapping_add(bone_count as usize * 2);
            let flags = layout.wrapping_add((bone_count as i32 as isize as usize).wrapping_mul(4));
            let count = count as usize;
            for i in 0..count.min(PREFETCHED_BONES) {
                prefetch_skin_bone(skeleton, layout, remap, entries, bones, i);
            }
            for i in 0..count {
                let (bone, slot) = mapped_skin_bone(layout, remap, bones, i);
                let (q, t, s) = if bone_flagged(flags, bone) {
                    let (q, t) = flagged_pose(skeleton, flags, bone);
                    (q, t, _mm_setzero_ps())
                } else {
                    let entry = entries.wrapping_add((slot as i16 as isize as usize).wrapping_mul(48));
                    (rd(entry, 0), rd(entry, 0x10), rd(entry, 0x20))
                };
                let rows = bone_matrix(skeleton, bone, q, t, s);
                let at = out.wrapping_add(i * 48);
                for (row, value) in rows.into_iter().enumerate() {
                    store_row::<STREAM>(at.wrapping_add(row * 16), value);
                }
                if i + PREFETCHED_BONES < count {
                    prefetch_skin_bone(skeleton, layout, remap, entries, bones, i + PREFETCHED_BONES);
                }
            }
        }
    }

    #[repr(align(64))]
    struct CallCounter(AtomicU64);

    impl CallCounter {
        fn record(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }

        fn total(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }

    static SKIN_CACHED_CALLS: CallCounter = CallCounter(AtomicU64::new(0));
    static SKIN_STREAM_CALLS: CallCounter = CallCounter(AtomicU64::new(0));

    pub(super) fn skin_counters() -> (u64, u64) {
        (SKIN_CACHED_CALLS.total(), SKIN_STREAM_CALLS.total())
    }

    fn switched_on(value: &str) -> bool {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("on")
    }

    fn skin_streaming_allowed() -> bool {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        *ALLOWED.get_or_init(|| {
            let allowed = std::env::var("LARP_SKIN_STREAM").is_ok_and(|value| switched_on(&value));
            tracing::info!(stores = if allowed { "adaptive-stream" } else { "cached" }, "skin matrices: store mode");
            allowed
        })
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe fn store_skin_matrices(streaming_allowed: bool, skeleton: usize, out: usize, count: u32, bones: usize) {
        unsafe {
            if count == 0 {
                return;
            }
            if streaming_allowed && !choose_cached(&SKIN_RESIDENCY, out, count as usize / 2 * SKIN_MATRIX_BYTES) {
                write_skin_matrices::<true>(skeleton, out, count, bones);
                _mm_sfence();
                SKIN_STREAM_CALLS.record();
            } else {
                write_skin_matrices::<false>(skeleton, out, count, bones);
                SKIN_CACHED_CALLS.record();
            }
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn skin_matrices(skeleton: usize, out: usize, count: u32, bones: usize) {
        unsafe { store_skin_matrices(skin_streaming_allowed(), skeleton, out, count, bones) }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn copy_corners(corners: usize, copy: usize) {
        for at in (0..BOX_CORNERS * 16).step_by(16) {
            unsafe { wr(copy, at, load_vec3(corners.wrapping_add(at))) };
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn broadcast_xmm(at: usize) -> __m256 {
        unsafe {
            let half = rd(at, 0);
            _mm256_set_m128(half, half)
        }
    }

    #[repr(C, align(16))]
    struct ClipPlane {
        axis: [u32; 4],
        limit: [u32; 4],
        mirrored: [u32; 4],
        near: [u32; 4],
    }

    impl ClipPlane {
        const LEFT: Self = Self::on_axis(0, 0);
        const RIGHT: Self = Self::on_axis(0, VIEW_WIDTH_BITS);
        const BOTTOM: Self = Self::on_axis(1, 0);
        const TOP: Self = Self::on_axis(1, VIEW_HEIGHT_BITS);
        const NEAR: Self = Self { near: [u32::MAX; 4], ..Self::on_axis(2, 0) };

        const fn on_axis(axis: u32, limit: u32) -> Self {
            Self {
                axis: [axis; 4],
                limit: [limit; 4],
                mirrored: [if limit == 0 { 0 } else { u32::MAX }; 4],
                near: [0; 4],
            }
        }
    }

    static SILHOUETTE_PLANES: [ClipPlane; 5] =
        [ClipPlane::NEAR, ClipPlane::LEFT, ClipPlane::RIGHT, ClipPlane::BOTTOM, ClipPlane::TOP];
    static FACE_PLANES: [ClipPlane; 5] =
        [ClipPlane::NEAR, ClipPlane::LEFT, ClipPlane::RIGHT, ClipPlane::TOP, ClipPlane::BOTTOM];

    fn silhouette_plane_set(codes: u32) -> u32 {
        codes << 1 & 0x1e | codes >> 4 & 1
    }

    fn face_plane_set(codes: u32) -> u32 {
        let set = silhouette_plane_set(codes);
        set & 0x07 | set >> 1 & 0x08 | set << 1 & 0x10
    }

    type Vertices<const SLOTS: usize> = core::mem::MaybeUninit<[__m128; SLOTS]>;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn splat_bits(bits: u32) -> __m128 {
        _mm_castsi128_ps(_mm_set1_epi32(bits as i32))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn lane_bits(v: __m128, lane: usize) -> u32 {
        unsafe { transmute::<__m128, [u32; 4]>(v)[lane] }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn splat_lane(v: __m128, lane: usize) -> __m128 {
        unsafe { splat_bits(lane_bits(v, lane)) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn plane_distance(plane: &ClipPlane, near: __m128, v: __m128) -> __m128 {
        unsafe {
            let along = _mm_permutevar_ps(v, transmute(plane.axis));
            let above = vsub(along, _mm_and_ps(near, transmute(plane.near)));
            let below = vfmsub231(along, splat_lane(v, 3), transmute(plane.limit));
            _mm_blendv_ps(above, below, transmute(plane.mirrored))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn clip_polygon(plane: &ClipPlane, near: __m128, src: usize, n: usize, dst: usize) -> usize {
        unsafe {
            if n == 0 {
                return 0;
            }
            let one = splat_bits(ONE_BITS);
            let mut prev: __m128 = rd(src, (n - 1) * 16);
            let mut prev_distance = plane_distance(plane, near, prev);
            let mut prev_inside = _mm_movemask_ps(prev_distance) == 0;
            let mut out = 0;
            for k in 0..n {
                let cur: __m128 = rd(src, k * 16);
                let distance = plane_distance(plane, near, cur);
                let inside = _mm_movemask_ps(distance) == 0;
                if prev_inside != inside {
                    let numerator = vfnmadd231(vmul(distance, prev), cur, prev_distance);
                    let span = vsub(distance, prev_distance);
                    let estimate = _mm_rcp_ps(span);
                    let reciprocal = vfnmadd132(vfmsub213(span, estimate, one), estimate, estimate);
                    wr(dst, out * 16, vmul(reciprocal, numerator));
                    out += 1;
                }
                if inside {
                    wr(dst, out * 16, cur);
                    out += 1;
                }
                prev = cur;
                prev_distance = distance;
                prev_inside = inside;
            }
            out.min(CLIP_CAP)
        }
    }

    struct ClipSpace {
        columns: [__m256; 4],
        corners: usize,
        near: __m256,
    }

    #[derive(Clone, Copy, Default)]
    struct PairCodes(u32);

    impl PairCodes {
        #[inline]
        fn of(self, lane: usize) -> u32 {
            (self.0 >> (lane * 4) & 0xf) | (self.0 >> (lane * 4 + 10) & 1) << 4
        }
    }

    impl ClipSpace {
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn vertex_pair(&self, first: usize, second: usize) -> (__m256, PairCodes) {
            unsafe {
                let [c0, c1, c2, c3] = self.columns;
                let corners = _mm256_set_m128(rd(self.corners, second * 16), rd(self.corners, first * 16));
                let mut points = _mm256_permute_ps::<0x00>(corners);
                core::arch::asm!(
                    "{{vex3}} vfmadd213ps {points}, {c0}, {c3}",
                    "{{vex3}} vfmadd231ps {points}, {c1}, {y}",
                    "{{vex3}} vfmadd231ps {points}, {c2}, {z}",
                    points = inout(ymm_reg) points,
                    c0 = in(ymm_reg) c0,
                    c1 = in(ymm_reg) c1,
                    c2 = in(ymm_reg) c2,
                    c3 = in(ymm_reg) c3,
                    y = in(ymm_reg) _mm256_permute_ps::<0x55>(corners),
                    z = in(ymm_reg) _mm256_permute_ps::<0xaa>(corners),
                    options(pure, nomem, nostack, preserves_flags),
                );
                let limits = transmute::<[u32; 8], __m256>([0, VIEW_WIDTH_BITS, 0, VIEW_HEIGHT_BITS, 0, VIEW_WIDTH_BITS, 0, VIEW_HEIGHT_BITS]);
                let bounds = _mm256_mul_ps(_mm256_permute_ps::<0xff>(points), limits);
                let mirrored = _mm256_unpacklo_ps(_mm256_xor_ps(points, _mm256_set1_ps(-0.0)), points);
                let sides = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OS>(bounds, mirrored)) as u32;
                let behind = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OS>(points, self.near)) as u32 & 0x44;
                (points, PairCodes(behind << 8 | sides))
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn clip_sequence(
        mut polygon: usize,
        buffers: &mut [Vertices<CLIP_SLOTS>; 2],
        mut n: usize,
        planes: &[ClipPlane; 5],
        mut plane_set: u32,
        near: __m128,
    ) -> Option<(usize, usize)> {
        unsafe {
            let [target, spare] = buffers;
            let (mut target, mut spare) = (target.as_mut_ptr() as usize, spare.as_mut_ptr() as usize);
            while plane_set != 0 {
                let plane = planes.get_unchecked(plane_set.trailing_zeros() as usize);
                n = clip_polygon(plane, near, polygon, n, target);
                if n < 3 {
                    return None;
                }
                polygon = target;
                core::mem::swap(&mut target, &mut spare);
                plane_set &= plane_set - 1;
            }
            Some((polygon, n))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn perspective_point(p: __m128, scale: usize) -> __m128 {
        unsafe {
            let one = splat_bits(ONE_BITS);
            let w = splat_lane(p, 3);
            let estimate = _mm_rcp_ps(w);
            let refined = vfnmadd132(vfmsub213(estimate, w, one), estimate, estimate);
            let reciprocal = vfnmadd132(vfmsub213(w, refined, one), refined, refined);
            _mm_blend_ps::<4>(vmul(reciprocal, p), vmul(p, rd(scale, 0)))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn project_pair(points: __m256, scale: __m256) -> __m256 {
        let w = _mm256_shuffle_ps::<0xff>(points, points);
        let one = _mm256_set1_ps(1.0);
        let projected: __m256;
        unsafe {
            // Each 128-bit half follows the same two Newton refinements as
            // perspective_point, with the original FMA and NaN operand order.
            core::arch::asm!(
                "vrcpps {estimate}, {w}",
                "vmovaps {refined}, {estimate}",
                "vfmsub213ps {refined}, {w}, {one}",
                "vfnmadd132ps {refined}, {estimate}, {estimate}",
                "vmovaps {projected}, {w}",
                "vfmsub213ps {projected}, {refined}, {one}",
                "vfnmadd132ps {projected}, {refined}, {refined}",
                "{{vex3}} vmulps {projected}, {projected}, {points}",
                "{{vex3}} vmulps {estimate}, {points}, {scale}",
                "vblendps {projected}, {projected}, {estimate}, 0x44",
                w = in(ymm_reg) w,
                one = in(ymm_reg) one,
                scale = in(ymm_reg) scale,
                points = in(ymm_reg) points,
                estimate = out(ymm_reg) _,
                refined = out(ymm_reg) _,
                projected = out(ymm_reg) projected,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        projected
    }

    #[inline(always)]
    fn output_vectors_disjoint(
        n: usize, scale: usize, min_out: usize, max_out: usize, points_out: usize, count_out: usize,
    ) -> bool {
        let count_vec = count_out & !15;
        let in_points = |addr: usize| addr.wrapping_sub(points_out) < n * 16;
        (scale | min_out | max_out | points_out) & 15 == 0 && count_out & 3 == 0
            && min_out != max_out && min_out != count_vec && max_out != count_vec
            && scale != min_out && scale != max_out && scale != count_vec
            && !in_points(scale) && !in_points(min_out) && !in_points(max_out) && !in_points(count_vec)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn project_disjoint_polygon<const FIXED: usize>(
        polygon: usize, n: usize, scale: usize, min_out: usize, max_out: usize,
        points_out: usize, mut nearest: __m128,
    ) -> __m128 {
        unsafe {
            let n = if FIXED == 0 { n } else { FIXED };
            let scale_wide = _mm256_broadcast_ps(&*(scale as *const __m128));
            let first = project_pair(rd(polygon, 0), scale_wide);
            wr(points_out, 0, first);
            let lo = _mm256_castps256_ps128(first);
            let hi = _mm256_extractf128_ps::<1>(first);
            let mut min = _mm_min_ps(lo, hi);
            let mut max = _mm_max_ps(lo, hi);
            nearest = _mm_min_ps(hi, _mm_min_ps(lo, nearest));
            let mut k = 2;
            while k + 1 < n {
                let points: __m256 = rd(polygon, k * 16);
                let result = project_pair(points, scale_wide);
                wr(points_out, k * 16, result);
                let lo = _mm256_castps256_ps128(result);
                let hi = _mm256_extractf128_ps::<1>(result);
                min = _mm_min_ps(_mm_min_ps(min, lo), hi);
                max = _mm_max_ps(_mm_max_ps(max, lo), hi);
                nearest = _mm_min_ps(hi, _mm_min_ps(lo, nearest));
                k += 2;
            }
            if k < n {
                let point = perspective_point(rd(polygon, k * 16), scale);
                wr(points_out, k * 16, point);
                min = _mm_min_ps(min, point);
                max = _mm_max_ps(max, point);
                nearest = _mm_min_ps(point, nearest);
            }
            wr(min_out, 0, min);
            wr(max_out, 0, max);
            nearest
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn project_any_disjoint_polygon(
        polygon: usize, n: usize, scale: usize, min_out: usize, max_out: usize,
        points_out: usize, nearest: *mut __m128,
    ) {
        unsafe {
            *nearest = project_disjoint_polygon::<0>(polygon, n, scale, min_out, max_out, points_out, *nearest);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn project_polygon(
        polygon: usize, n: usize, scale: usize, min_out: usize, max_out: usize,
        points_out: usize, count_out: usize,
    ) {
        unsafe {
            wr(count_out, 0, n as u32);
            let point = perspective_point(rd(polygon, 0), scale);
            wr(points_out, 0, point);
            wr(min_out, 0, rd::<__m128>(points_out, 0));
            wr(max_out, 0, rd::<__m128>(points_out, 0));
            let mut k = 1;
            while (k as i64) < rd::<i32>(count_out, 0) as i64 && k < CLIP_CAP {
                let v = if k < n { rd(polygon, k * 16) } else { _mm_setzero_ps() };
                let point = perspective_point(v, scale);
                wr(points_out, k * 16, point);
                wr(min_out, 0, _mm_min_ps(rd(min_out, 0), point));
                wr(max_out, 0, _mm_max_ps(rd(max_out, 0), rd(points_out, k * 16)));
                k += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn box_clip(
        matrix: *const [__m128; 4],
        corners: usize,
        shape: u64,
        scale: usize,
        near: f32,
        min_out: usize,
        max_out: usize,
        depth_out: usize,
        points_out: usize,
        count_out: usize,
    ) -> bool {
        unsafe {
            let image = image_base();
            let entry = image + BOX_SILHOUETTES + (shape & 0xff) as usize * BOX_SILHOUETTE_STRIDE;
            let n = ((shape >> 8 & 0xff) as usize).min(CLIP_CAP);
            let mut aligned = Vertices::<BOX_CORNERS>::uninit();
            let corners = if corners % 16 == 0 {
                corners
            } else {
                copy_corners(corners, aligned.as_mut_ptr() as usize);
                aligned.as_ptr() as usize
            };
            let columns = matrix as usize;
            let space = ClipSpace {
                columns: [
                    broadcast_xmm(columns),
                    broadcast_xmm(columns + 0x10),
                    broadcast_xmm(columns + 0x20),
                    broadcast_xmm(columns + 0x30),
                ],
                corners,
                near: _mm256_set1_ps(near),
            };
            let lead = rd::<u8>(entry, 0xb) as usize & 7;
            let faces = rd::<u8>(entry, 7) as usize;
            let listed = |slot: usize| rd::<u8>(entry, 1 + slot) as usize & 7;
            let mut vertices = Vertices::<CLIP_CAP>::uninit();
            let polygon = vertices.as_mut_ptr() as usize;
            let mut pair_codes = [PairCodes::default(); CLIP_CAP / 2];
            let transformed = if faces == 3 { n } else { n.max(1) };
            let (mut any, mut common) = (0, u32::MAX);
            let mut slot = 0;
            while slot < transformed {
                let first = if slot == 0 && faces != 3 { lead } else { listed(slot) };
                let second = if slot + 1 < transformed { listed(slot + 1) } else { first };
                let (points, codes) = space.vertex_pair(first, second);
                wr(polygon, slot * 16, points);
                *pair_codes.get_unchecked_mut(slot / 2) = codes;
                any |= codes.0;
                common &= codes.0;
                slot += 2;
            }
            if any != 0 || transformed == 0 {
                let common = PairCodes(common).of(0) & PairCodes(common).of(1);
                if common != 0 {
                    wr(count_out, 0, 0u32);
                    wr(depth_out, 0, _mm_setzero_ps());
                    return common & 0xf == 0;
                }
            }
            let (p, lead_code) = if faces == 3 {
                let (points, codes) = space.vertex_pair(lead, lead);
                (_mm256_castps256_ps128(points), codes.of(0))
            } else {
                (rd(polygon, 0), pair_codes[0].of(0))
            };
            let nearest = vmul(rd(scale, 0), splat_lane(p, 2));
            if any | lead_code == 0 && n >= 2
                && output_vectors_disjoint(n, scale, min_out, max_out, points_out, count_out)
            {
                wr(count_out, 0, n as u32);
                let mut nearest = nearest;
                if n == 6 {
                    nearest = project_disjoint_polygon::<6>(polygon, n, scale, min_out, max_out, points_out, nearest);
                } else {
                    project_any_disjoint_polygon(polygon, n, scale, min_out, max_out, points_out, &mut nearest);
                }
                wr(depth_out, 0, splat_lane(nearest, 2));
                return true;
            }
            let any = PairCodes(any).of(0) | PairCodes(any).of(1);
            box_clip_slow(
                image, entry, faces, lead, &p, lead_code, any, near, scale, &nearest,
                polygon, &pair_codes, n, min_out, max_out, depth_out, points_out, count_out,
            );
            true
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn box_clip_slow(
        image: usize, entry: usize, faces: usize, lead: usize, lead_point: *const __m128,
        lead_code: u32, any: u32, near: f32, scale: usize, nearest: *const __m128,
        polygon: usize, pair_codes: &[PairCodes; CLIP_CAP / 2], n: usize,
        min_out: usize, max_out: usize, depth_out: usize, points_out: usize, count_out: usize,
    ) {
        unsafe {
            let scale_now: __m128 = rd(scale, 0);
            let mut positions = [_mm_setzero_ps(); 8];
            let mut codes = [0u32; 8];
            positions[lead] = lead_point.read();
            codes[lead] = lead_code;
            let mut nearest: [u32; 4] = transmute(nearest.read());
            nearest[3] = lead_code;
            for slot in usize::from(faces != 3)..n {
                let index = rd::<u8>(entry, 1 + slot) as usize & 7;
                let point: __m128 = rd(polygon, slot * 16);
                let code = pair_codes.get_unchecked(slot / 2).of(slot % 2);
                positions[index] = point;
                codes[index] = code;
                let depth = vmul(splat_lane(point, 2), scale_now);
                if f32::from_bits(lane_bits(depth, 2)) < f32::from_bits(nearest[2]) {
                    nearest = transmute(depth);
                    nearest[3] = code;
                }
            }
            let near = _mm_set1_ps(near);
            let mut buffers = [const { Vertices::uninit() }; 2];
            let Some((polygon, n)) =
                clip_sequence(polygon, &mut buffers, n, &SILHOUETTE_PLANES, silhouette_plane_set(any), near)
            else {
                wr(count_out, 0, 0u32);
                wr(depth_out, 0, _mm_setzero_ps());
                return;
            };
            if n >= 2 && output_vectors_disjoint(n, scale, min_out, max_out, points_out, count_out) {
                wr(count_out, 0, n as u32);
                project_any_disjoint_polygon(polygon, n, scale, min_out, max_out, points_out, &mut _mm_setzero_ps());
            } else {
                project_polygon(polygon, n, scale, min_out, max_out, points_out, count_out);
            }
            if nearest[3] == 0 {
                wr(depth_out, 0, splat_bits(nearest[2]));
                return;
            }
            if faces == 1 {
                wr(depth_out, 0, splat_bits(rd(min_out, 8)));
                return;
            }
            box_face_depth(image, entry, faces, &positions, &codes, near, scale, depth_out);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn box_face_depth(
        image: usize,
        entry: usize,
        faces: usize,
        positions: &[__m128; 8],
        codes: &[u32; 8],
        near: __m128,
        scale: usize,
        depth_out: usize,
    ) {
        unsafe {
            wr(depth_out, 0, splat_bits(FLT_MAX_BITS));
            let mut culled = true;
            for f in 0..faces {
                let face = rd::<u8>(entry, 8 + f) as usize;
                let [a, b, c, d] = rd::<[u8; 4]>(image + BOX_FACES, face * 4);
                let [a, b, c, d] = [a as usize & 7, b as usize & 7, c as usize & 7, d as usize & 7];
                let quad_codes = [codes[a], codes[b], codes[c], codes[d]];
                if quad_codes.iter().fold(u32::MAX, |acc, c| acc & c) != 0 {
                    continue;
                }
                let corners = [positions[a], positions[b], positions[c], positions[d]];
                let flags = quad_codes.iter().fold(0, |acc, c| acc | c);
                let mut buffers = [const { Vertices::uninit() }; 2];
                let Some((polygon, n)) =
                    clip_sequence(corners.as_ptr() as usize, &mut buffers, 4, &FACE_PLANES, face_plane_set(flags), near)
                else {
                    continue;
                };
                let mut depth: __m128 = rd(depth_out, 0);
                for k in 0..n {
                    depth = _mm_min_ps(depth, vmul(splat_lane(rd(polygon, k * 16), 2), rd(scale, 0)));
                    wr(depth_out, 0, depth);
                }
                culled = false;
            }
            if culled {
                wr(depth_out, 0, _mm_setzero_ps());
            }
        }
    }

    fn entry(
        rva: u32,
        func_key: &'static str,
        group: &'static str,
        name: &'static str,
        func_ptr: usize,
        return_abi: ReturnAbi,
        needs_image_base: bool,
    ) -> RipEntry {
        RipEntry {
            rva,
            func_key,
            group,
            name,
            func_ptr,
            return_abi,
            needs_image_base,
            live_verified_winner: false,
        }
    }

    pub(super) fn host_supported() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
    }

    fn build() -> Vec<RipEntry> {
        if !host_supported() {
            return Vec::new();
        }
        skin_streaming_allowed();
        [skin_entry(), box_clip_entry()].into_iter().chain(experimental_entries()).collect()
    }

    fn box_clip_entry() -> RipEntry {
        entry(
            RVA_BOX_CLIP,
            "GAME+0x4e94350",
            LIVE,
            "box_silhouette_clip",
            box_clip as *const () as usize,
            ReturnAbi::U8,
            true,
        )
    }

    fn skin_entry() -> RipEntry {
        entry(
            RVA_SKIN_MATRICES,
            "GAME+0x534dba0",
            LEAVES,
            "skin_matrices",
            skin_matrices as *const () as usize,
            ReturnAbi::Void,
            true,
        )
    }

    #[cfg(feature = "experimental-xbox-rip")]
    fn experimental_entries() -> Vec<RipEntry> {
        vec![
            entry(
                RVA_FIND_COMPONENT,
                "GAME+0x4e8f440",
                LIVE,
                "find_component_by_id",
                find_component as *const () as usize,
                ReturnAbi::U64,
                false,
            ),
            entry(
                RVA_SHAPE_ENTRY,
                "GAME+0x4e298a0",
                LIVE,
                "shape_entry_distance",
                shape_entry_distance as *const () as usize,
                ReturnAbi::Void,
                false,
            ),
            entry(
                RVA_TRANSFORM_PROGRAM,
                "GAME+0x5145290",
                LIVE,
                "transform_program",
                transform_program as *const () as usize,
                ReturnAbi::Void,
                false,
            ),
            entry(
                RVA_CIRCLE_GRID_TEST,
                "GAME+0x4e9a6d0",
                LIVE,
                "circle_grid_overlap",
                circle_grid_test as *const () as usize,
                ReturnAbi::U8,
                false,
            ),
            entry(
                RVA_CIRCLE_CLAMP,
                "GAME+0x4e9a620",
                LIVE,
                "circle_clamp_then_grid_test",
                circle_clamp as *const () as usize,
                ReturnAbi::U8,
                false,
            ),
            entry(
                RVA_BIQUAD_256,
                "GAME+0x4dccdd0",
                LIVE,
                "biquad_cascade_256",
                biquad_256 as *const () as usize,
                ReturnAbi::Void,
                false,
            ),
            entry(
                RVA_BIQUAD_BLOCK4,
                "GAME+0x4dcd7d0",
                LIVE,
                "biquad_block4_256",
                biquad_block4_256 as *const () as usize,
                ReturnAbi::Void,
                false,
            ),
            entry(
                RVA_RECORD_PARTITION,
                "GAME+0xd31110",
                LIVE,
                "partition_global_records",
                record_partition as *const () as usize,
                ReturnAbi::Void,
                true,
            ),
            entry(
                RVA_ENVELOPE_256,
                "GAME+0x55d6820",
                LIVE,
                "envelope_follower_256",
                envelope_256 as *const () as usize,
                ReturnAbi::Void,
                false,
            ),
            entry(
                RVA_HANDLE_PROPERTIES,
                "GAME+0x4da33f0",
                LEAVES,
                "handle_properties",
                handle_properties as *const () as usize,
                ReturnAbi::Void,
                true,
            ),
            entry(
                RVA_HANDLE_DEREF,
                "GAME+0x4da2450",
                LEAVES,
                "handle_slot_deref",
                handle_deref as *const () as usize,
                ReturnAbi::U64,
                false,
            ),
            entry(
                RVA_DISPATCH_ENABLED,
                "GAME+0x4e66e10",
                LEAVES,
                "dispatch_enabled_visitors",
                dispatch_enabled as *const () as usize,
                ReturnAbi::Void,
                false,
            ),
            entry(
                RVA_QUEUE_DRAIN,
                "GAME+0x51e6970",
                LEAVES,
                "atomic_queue_drain",
                queue_drain as *const () as usize,
                ReturnAbi::Void,
                true,
            ),
        ]
    }

    #[cfg(not(feature = "experimental-xbox-rip"))]
    fn experimental_entries() -> [RipEntry; 0] {
        []
    }

    static ENTRIES: LazyLock<Vec<RipEntry>> = LazyLock::new(build);

    pub(super) fn entries() -> &'static [RipEntry] {
        ENTRIES.as_slice()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::collections::HashSet;

        #[cfg(target_os = "linux")]
        struct Rng(u64);

        #[cfg(target_os = "linux")]
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }

            fn below(&mut self, n: u64) -> u64 {
                self.next() % n
            }

            fn f32(&mut self) -> f32 {
                const SPECIAL: [u32; 12] = [
                    0x0000_0000,
                    0x8000_0000,
                    0x7fc0_0000,
                    0x7fa1_2345,
                    0xffc0_0001,
                    0x7f80_0000,
                    0xff80_0000,
                    0x0000_1234,
                    0x8000_0042,
                    0x0080_0000,
                    0x7f7f_ffff,
                    0x3f80_0000,
                ];
                match self.below(8) {
                    0 => f32::from_bits(SPECIAL[self.below(12) as usize]),
                    1 => f32::from_bits(self.next() as u32),
                    _ => (self.below(2_000_001) as f32 - 1_000_000.0) / 250_000.0,
                }
            }
        }

        struct Buf {
            at: usize,
            layout: std::alloc::Layout,
        }

        impl Buf {
            fn new(bytes: usize) -> Self {
                let layout = std::alloc::Layout::from_size_align(bytes.max(16).next_multiple_of(16), 16).unwrap();
                let at = unsafe { std::alloc::alloc_zeroed(layout) } as usize;
                assert_ne!(at, 0);
                Self { at, layout }
            }

            fn at(&self) -> usize {
                self.at
            }

            fn bytes(&self) -> Vec<u8> {
                snapshot(self.at, self.layout.size())
            }
        }

        impl Drop for Buf {
            fn drop(&mut self) {
                unsafe { std::alloc::dealloc(self.at as *mut u8, self.layout) };
            }
        }

        fn snapshot(at: usize, len: usize) -> Vec<u8> {
            unsafe { core::slice::from_raw_parts(at as *const u8, len) }.to_vec()
        }

        fn ready() -> bool {
            if !host_supported() {
                eprintln!("host lacks AVX2/FMA/BMI; skipping");
                return false;
            }
            true
        }

        #[test]
        fn registry_is_unique_unverified_and_well_formed() {
            let list = build();
            if !host_supported() {
                assert!(list.is_empty());
                return;
            }
            let mut seen = HashSet::new();
            for e in &list {
                assert!(seen.insert(e.rva), "duplicate rva {:#x}", e.rva);
                assert_eq!(e.func_key, format!("GAME+{:#x}", e.rva));
                assert!(e.group == LIVE || e.group == LEAVES);
                assert!(!e.live_verified_winner);
                assert_ne!(e.func_ptr, 0);
                assert!(!e.name.is_empty());
            }
            for forbidden in [0x47dc0u32, 0x1d7580, 0x54c03e0, 0x4d9dab0] {
                assert!(!seen.contains(&forbidden));
            }
            assert_eq!(entries().len(), list.len());
        }

        #[test]
        fn find_component_rejects_without_touching_the_list() {
            if !ready() {
                return;
            }
            let list = Buf::new(0x10);
            unsafe {
                wr(list.at(), 8, [u32::MAX; 2]);
                assert_eq!(find_component(list.at(), 0x3e), 0);
                assert_eq!(find_component(0, 0x3e), 0);
                assert_eq!(find_component(0, u32::MAX), 0);
                assert_eq!(find_component(list.at(), u32::MAX), 0);
                assert_eq!(find_component(list.at(), 5), 0);
                wr(list.at(), 8, [0u32; 2]);
                wr(list.at(), 0, 0x10usize);
                assert_eq!(find_component(list.at(), 5), 0);
            }
        }

        #[test]
        fn dispatch_enabled_with_no_items_or_no_bits_never_calls() {
            if !ready() {
                return;
            }
            let list = Buf::new(0x18);
            unsafe {
                wr(list.at(), 4, 0u32);
                wr(list.at(), 0x10, u32::MAX);
                dispatch_enabled(list.at(), 0);
                wr(list.at(), 4, 500u32);
                wr(list.at(), 0x10, 0x003f_ffffu32);
                dispatch_enabled(list.at(), 0);
            }
        }

        #[test]
        fn biquad_and_envelope_hold_silence() {
            if !ready() {
                return;
            }
            let samples = Buf::new(1024);
            let state = Buf::new(16);
            unsafe {
                biquad_256(samples.at() as *mut f32, 0.5, -0.25, 0.125, 0.75, -0.5, state.at() as *mut [f32; 4]);
                assert!(samples.bytes().iter().all(|&b| b == 0));
                assert!(state.bytes().iter().all(|&b| b == 0));
                biquad_block4_256(samples.at() as *mut f32, 0.5, -0.25, 0.125, 0.75, -0.5, state.at() as *mut [f32; 4]);
                assert!(samples.bytes().iter().all(|&b| b == 0));
                assert!(state.bytes().iter().all(|&b| b == 0));
                envelope_256(samples.at() as *mut f32, 0.01, 0.2, state.at() as *mut [f32; 4]);
                assert!(samples.bytes().iter().all(|&b| b == 0));
            }
        }

        #[test]
        fn skin_matrices_ignore_every_pointer_for_zero_bones() {
            if !ready() {
                return;
            }
            for streaming_allowed in [false, true] {
                unsafe { store_skin_matrices(streaming_allowed, 0, 0, 0, 0) };
            }
            unsafe { skin_matrices(0, 0, 0, 0) };
        }

        #[test]
        fn skin_stream_switch_accepts_only_enabling_values() {
            for value in ["1", "true", "TRUE", "on", "On", " 1 "] {
                assert!(switched_on(value), "{value:?}");
            }
            for value in ["", "0", "false", "off", "2", "yes"] {
                assert!(!switched_on(value), "{value:?}");
            }
        }

        #[test]
        fn envelope_coefficient_is_finite_for_unit_times() {
            if !ready() {
                return;
            }
            for t in [1.0e-6f32, 0.001, 0.05, 1.0, 1.0e9] {
                let c = unsafe { envelope_coefficient(t) };
                assert!(c.is_finite() && c > 0.0 && c <= 1.001, "{t} -> {c}");
            }
        }

        #[cfg(target_os = "linux")]
        mod retail {
            use super::*;
            use std::sync::{Mutex, MutexGuard, OnceLock};

            unsafe extern "C" {
                fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
            }

            const DEFAULT_PE: &str = "./fixtures/re-db/scarlett.exe";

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

            struct Session {
                base: usize,
                _serial: MutexGuard<'static, ()>,
            }

            impl Drop for Session {
                fn drop(&mut self) {
                    TEST_IMAGE_BASE.store(0, Ordering::Release);
                }
            }

            fn session(prologues: &[(u32, &[u8])]) -> Option<Session> {
                if !ready() {
                    return None;
                }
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
                TEST_IMAGE_BASE.store(image.base, Ordering::Release);
                Some(Session {
                    base: image.base,
                    _serial: serial,
                })
            }

            struct Patch {
                at: usize,
                original: [u8; 12],
            }

            impl Patch {
                fn jump(base: usize, rva: usize, target: usize) -> Self {
                    let at = base + rva;
                    let mut code = [0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0];
                    code[2..10].copy_from_slice(&(target as u64).to_le_bytes());
                    let original = unsafe { rd::<[u8; 12]>(at, 0) };
                    unsafe { wr(at, 0, code) };
                    Self { at, original }
                }
            }

            impl Drop for Patch {
                fn drop(&mut self) {
                    unsafe { wr(self.at, 0, self.original) };
                }
            }

            unsafe fn retail<T: Copy>(base: usize, rva: u32) -> T {
                assert_eq!(core::mem::size_of::<T>(), 8);
                unsafe { core::mem::transmute_copy(&(base + rva as usize)) }
            }

            fn restore(at: usize, bytes: &[u8]) {
                unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
            }

            unsafe extern "win64" fn identify_by_field(item: usize) -> u32 {
                unsafe { rd(item, 8) }
            }

            #[test]
            fn find_component_matches_retail() {
                let Some(s) = session(&[
                    (RVA_FIND_COMPONENT, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x89, 0xd6]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, u32) -> usize;
                let stock: F = unsafe { retail(s.base, RVA_FIND_COMPONENT) };
                let vtable = [0usize, identify_by_field as *const () as usize];
                let mut rng = Rng(0x1234_5678_9abc_def1);
                for trial in 0..20_000 {
                    let skew = [0usize, 1, 3, 4][trial % 4];
                    let n = rng.below(7) as usize;
                    let item_buf = Buf::new(16 * n.max(1) + 8);
                    let node_buf = Buf::new(16 * n.max(1) + 8);
                    let list_buf = Buf::new(24);
                    let (items, nodes, list) = (item_buf.at() + skew, node_buf.at() + skew, list_buf.at() + skew);
                    for i in 0..n {
                        unsafe {
                            wr(items, i * 16, vtable.as_ptr() as usize);
                            wr(items, i * 16 + 8, rng.below(70) as u32);
                            wr(nodes, i * 16, items + i * 16);
                            let next = if i + 1 < n { nodes + (i + 1) * 16 } else { 0 };
                            wr(nodes, i * 16 + 8, next);
                        }
                    }
                    unsafe {
                        wr(list, 0, if n == 0 { 0 } else { nodes });
                        wr(list, 8, [rng.next() as u32, rng.next() as u32]);
                    }
                    let key = match rng.below(10) {
                        0 => u32::MAX,
                        1 => 0x3e + rng.below(40) as u32,
                        _ => rng.below(64) as u32,
                    };
                    let (a, b) = unsafe { (stock(list, key), find_component(list, key)) };
                    assert_eq!(a, b, "key {key}");
                }
            }

            #[test]
            fn handle_properties_matches_retail() {
                let Some(s) = session(&[(
                    RVA_HANDLE_PROPERTIES,
                    &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x4c, 0x8b, 0x5c, 0x24, 0x58],
                )]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(u32, usize, usize, usize, usize, usize, usize);
                let stock: F = unsafe { retail(s.base, RVA_HANDLE_PROPERTIES) };
                let saved = snapshot(s.base + PROPS_POOLS, 0x18);
                let mut rng = Rng(0x0bad_cafe_f00d_1234);
                let rows = 64usize;
                let long = Buf::new(rows * 32 * 4);
                let short = Buf::new(rows * 16 * 4);
                for w in 0..rows * 8 * 4 {
                    unsafe { wr(long.at(), w * 4, rng.next() as u32) };
                }
                for w in 0..rows * 4 * 4 {
                    unsafe { wr(short.at(), w * 4, rng.next() as u32) };
                }
                let banks = Buf::new(4 * 64);
                for b in 0..4 {
                    unsafe {
                        wr(banks.at(), b * 64 + 8, short.at() + b * rows * 16);
                        wr(banks.at(), b * 64 + 0x18, long.at() + b * rows * 32);
                    }
                }
                let pools = Buf::new(2 * 32);
                unsafe {
                    wr(pools.at(), 8, banks.at());
                    wr(pools.at(), 32 + 8, banks.at() + 2 * 64);
                }
                let count = 512usize;
                let table = Buf::new(count * 24);
                for i in 0..count {
                    unsafe {
                        wr(table.at(), i * 24, rng.below(2) as u32);
                        wr(table.at(), i * 24 + 4, rng.below(2) as u32);
                        wr(table.at(), i * 24 + 0xc, rng.below(rows as u64) as u32);
                        wr(table.at(), i * 24 + 0x14, rng.next() as u8);
                    }
                }
                unsafe {
                    wr(s.base, PROPS_POOLS, pools.at());
                    wr(s.base, PROPS_COUNT, count as u32);
                    wr(s.base, PROPS_ENTRIES, table.at());
                }
                for trial in 0..50_000 {
                    let id = if trial % 13 == 0 { count as u32 + rng.below(9) as u32 } else { rng.below(count as u64) as u32 };
                    let slots: [usize; 6] = if trial % 5 == 0 {
                        core::array::from_fn(|_| rng.below(3) as usize)
                    } else {
                        [0, 1, 2, 3, 4, 5]
                    };
                    let skew = [0usize, 1, 2, 3][trial % 4];
                    let run = |f: &dyn Fn([usize; 6])| {
                        let mut out = [0xa5u8; 28];
                        let at = out.as_mut_ptr() as usize + skew;
                        f(slots.map(|k| at + k * 4));
                        out
                    };
                    let a = run(&|p| unsafe { stock(id, p[0], p[1], p[2], p[3], p[4], p[5]) });
                    let b = run(&|p| unsafe { handle_properties(id, p[0], p[1], p[2], p[3], p[4], p[5]) });
                    assert_eq!(a, b, "id {id} slots {slots:?}");
                }
                restore(s.base + PROPS_POOLS, &saved);
            }

            #[test]
            fn handle_deref_matches_retail_on_occupied_slots() {
                let Some(s) = session(&[
                    (RVA_HANDLE_DEREF, &[0x48, 0x83, 0xec, 0x28, 0xe8, 0x47, 0, 0, 0, 0x48, 0x8b, 0]),
                    (0x4da24a0, &[0x89, 0xd0, 0x25, 0xff, 0xff, 0x3f, 0, 0x3d, 0xff, 0xff, 0x3f, 0]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, u32) -> u64;
                let stock: F = unsafe { retail(s.base, RVA_HANDLE_DEREF) };
                let mut rng = Rng(0x5eed_5eed_5eed_5eed);
                for stride in [8u32, 24, 128] {
                    let slots = 4096usize;
                    let data = Buf::new(slots * stride as usize);
                    for i in 0..slots {
                        unsafe { wr(data.at(), i * stride as usize, rng.next()) };
                    }
                    let bitmap = Buf::new(slots / 8);
                    let pool = Buf::new(0x68);
                    unsafe {
                        core::ptr::write_bytes(bitmap.at() as *mut u8, 0xff, slots / 8);
                        wr(pool.at(), 0x38, data.at());
                        wr(pool.at(), 0x40, stride);
                        wr(pool.at(), 0x60, bitmap.at());
                    }
                    for _ in 0..20_000 {
                        let handle = rng.below(slots as u64) as u32 | (rng.next() as u32) << 22;
                        let (a, b) = unsafe { (stock(pool.at(), handle), handle_deref(pool.at(), handle)) };
                        assert_eq!(a, b, "handle {handle:#x}");
                    }
                }
            }

            #[repr(C)]
            struct VisitTrace {
                log: [u32; 1024],
                len: usize,
            }

            unsafe extern "win64" fn record_visit(item: usize, context: usize) {
                unsafe {
                    let trace = &mut *(context as *mut VisitTrace);
                    trace.log[trace.len] = rd(item, 8);
                    trace.len += 1;
                    if rd::<u32>(item, 0xc) != 0 {
                        let list: usize = rd(item, 0x10);
                        wr(list, 4, rd::<u32>(item, 0x18));
                        wr(list, 0x10, rd::<u32>(item, 0x1c));
                    }
                }
            }

            #[test]
            fn dispatch_enabled_matches_retail_including_mutating_visitors() {
                let Some(s) = session(&[(
                    RVA_DISPATCH_ENABLED,
                    &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
                )]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize);
                let stock: F = unsafe { retail(s.base, RVA_DISPATCH_ENABLED) };
                let vtable = [0usize, 0, record_visit as *const () as usize];
                let mut rng = Rng(0x0123_4567_89ab_cdef);
                let slots = 200usize;
                for _ in 0..4_000 {
                    let list = Buf::new(0x18);
                    let items = Buf::new(slots * 0x20);
                    let pointers = Buf::new(slots * 8);
                    let count = match rng.below(4) {
                        0 => rng.below(10) as u32,
                        1 => 60 + rng.below(20) as u32,
                        _ => rng.below(slots as u64) as u32,
                    };
                    let flags = rng.next() as u32;
                    for i in 0..slots {
                        let item = items.at() + i * 0x20;
                        unsafe {
                            wr(item, 0, vtable.as_ptr() as usize);
                            wr(item, 8, i as u32);
                            wr(item, 0xc, u32::from(rng.below(6) == 0));
                            wr(item, 0x10, list.at());
                            wr(item, 0x18, rng.below(slots as u64) as u32);
                            wr(item, 0x1c, rng.next() as u32);
                            wr(pointers.at(), i * 8, item);
                        }
                    }
                    let reset = || unsafe {
                        wr(list.at(), 4, count);
                        wr(list.at(), 8, pointers.at());
                        wr(list.at(), 0x10, flags);
                    };
                    let run = |f: &dyn Fn(usize)| {
                        reset();
                        let mut trace = VisitTrace { log: [0; 1024], len: 0 };
                        f(&mut trace as *mut VisitTrace as usize);
                        let tail: [u32; 2] = unsafe { [rd(list.at(), 4), rd(list.at(), 0x10)] };
                        (trace.log[..trace.len].to_vec(), tail)
                    };
                    let a = run(&|t| unsafe { stock(list.at(), t) });
                    let b = run(&|t| unsafe { dispatch_enabled(list.at(), t) });
                    assert_eq!(a, b, "count {count} flags {flags:#x}");
                }
            }

            static NOTIFIED: Mutex<Vec<u32>> = Mutex::new(Vec::new());

            unsafe extern "win64" fn record_notify(value: u32) {
                NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()).push(value);
            }

            #[test]
            fn queue_drain_matches_retail_including_notifications() {
                let Some(s) = session(&[
                    (RVA_QUEUE_DRAIN, &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28]),
                    (0x327df0, &[0xf6, 0xc1, 0x02, 0x0f, 0x94, 0xc0, 0xc3]),
                    (RVA_QUEUE_NOTIFY as u32, &[0xb8, 0x11, 0x05, 0, 0]),
                ]) else {
                    return;
                };
                let _patch = Patch::jump(s.base, RVA_QUEUE_NOTIFY, record_notify as *const () as usize);
                type F = unsafe extern "win64" fn();
                let stock: F = unsafe { retail(s.base, RVA_QUEUE_DRAIN) };
                let saved_desc = snapshot(s.base + QUEUE_DESC, 8);
                let saved_cursor = snapshot(s.base + QUEUE_CURSOR, 4);
                let mut rng = Rng(0xfeed_beef_1357_9bdf);
                let targets = Buf::new(16 * 0xa0);
                for k in 0..16 {
                    unsafe { wr(targets.at(), k * 0xa0 + 0x9c, rng.next() as u32) };
                }
                for trial in 0..3_000 {
                    let count = rng.below(300) as u32;
                    let stride = [0x18u32, 0x20, 0x40][rng.below(3) as usize];
                    let entries = Buf::new(count as usize * stride as usize + 16);
                    for i in 0..count as usize {
                        let record = entries.at() + i * stride as usize;
                        let link = match rng.below(4) {
                            0 => rng.below(16),
                            _ => (targets.at() + rng.below(16) as usize * 0xa0) as u64 | rng.below(16),
                        };
                        unsafe {
                            wr(record, 0, rng.next());
                            wr(record, 8, link);
                            wr(record, 0x10, rng.next() as u8);
                        }
                    }
                    let masks = Buf::new(count as usize * 4 + 4);
                    for i in 0..count as usize {
                        unsafe { wr(masks.at(), i * 4, rng.next() as u32 | rng.next() as u32) };
                    }
                    let desc = Buf::new(0x40);
                    unsafe {
                        wr(desc.at(), 0, if trial % 17 == 0 { 0 } else { entries.at() });
                        wr(desc.at(), 8, stride);
                        wr(desc.at(), 0xc, count);
                        wr(desc.at(), 0x28, masks.at());
                        wr(desc.at(), 0x30, (rng.next() as u32) & (rng.next() as u32) & 0x0f0f_0f0f);
                    }
                    let start = rng.below(u64::from(count) + 3) as u32;
                    let original = snapshot(entries.at(), count as usize * stride as usize);
                    let run = |f: &dyn Fn()| {
                        restore(entries.at(), &original);
                        NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        unsafe {
                            wr(s.base, QUEUE_DESC, desc.at());
                            wr(s.base, QUEUE_CURSOR, start);
                        }
                        f();
                        let notified = core::mem::take(&mut *NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()));
                        (
                            snapshot(entries.at(), count as usize * stride as usize),
                            unsafe { rd::<u32>(s.base, QUEUE_CURSOR) },
                            notified,
                        )
                    };
                    let a = run(&|| unsafe { stock() });
                    let b = run(&|| unsafe { queue_drain() });
                    assert_eq!(a, b, "trial {trial} count {count} start {start}");
                }
                restore(s.base + QUEUE_DESC, &saved_desc);
                restore(s.base + QUEUE_CURSOR, &saved_cursor);
            }

            static SOLVED: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());

            unsafe extern "win64" fn record_solve(skeleton: usize, out: *mut [u32; 12], bone: u32) {
                SOLVED.lock().unwrap_or_else(|e| e.into_inner()).push((skeleton, bone));
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ u64::from(bone));
                let pose: [u32; 12] = core::array::from_fn(|_| rng.f32().to_bits());
                unsafe { out.write_unaligned(pose) };
            }

            #[test]
            fn skin_matrices_match_retail_bitwise() {
                let Some(s) = session(&[
                    (RVA_SKIN_MATRICES, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xd8]),
                    (RVA_SOLVE_POSE as u32, &[0x56, 0x57, 0x48, 0x81, 0xec, 0xa8, 0, 0, 0]),
                    (0x4da5a50, &[0x4c, 0x8b, 0x41, 0x18, 0x8b, 0x81, 0xd0, 0x01, 0, 0]),
                ]) else {
                    return;
                };
                let _patch = Patch::jump(s.base, RVA_SOLVE_POSE, record_solve as *const () as usize);
                type F = unsafe extern "win64" fn(usize, usize, u32, usize);
                let stock: F = unsafe { retail(s.base, RVA_SKIN_MATRICES) };
                let mut rng = Rng(0x5151_7a7a_0303_c3c3);
                let mut paths = [0u32; 5];
                for trial in 0..20_000 {
                    let n = 1 + rng.below(40) as usize;
                    let split = rng.below(n as u64 + 1) as i32;
                    let first_slot = 2 + (4 * n + 8).div_ceil(48);
                    let poses = Buf::new(0x30 + (first_slot + 24) * 48);
                    let layout = poses.at() + 0x30;
                    let special = trial % 5 == 0;
                    let float = |rng: &mut Rng| if special && rng.below(3) == 0 { rng.f32() } else { (rng.below(4001) as f32 - 2000.0) / 1000.0 };
                    for k in 0..(poses.bytes().len() - 0x30 - 4 * n - 8) / 4 {
                        let v = float(&mut rng);
                        unsafe { wr(layout + 4 * n + 8, k * 4, v) };
                    }
                    for k in 0..12 {
                        let v = float(&mut rng);
                        unsafe { wr(poses.at(), k * 4, v) };
                    }
                    let mut slots = vec![0u16; n];
                    for b in 0..n {
                        slots[b] = match rng.below(10) {
                            0 => u16::MAX,
                            _ => (first_slot - 1 + rng.below(24) as usize) as u16,
                        };
                        let remap = rng.below(n as u64) as i16;
                        unsafe {
                            wr(layout, b * 2, slots[b]);
                            wr(layout, 2 * n + b * 2, remap);
                        }
                    }
                    let density = rng.below(4);
                    for w in 0..n.div_ceil(32) {
                        let bits = match density {
                            0 => 0,
                            1 => rng.next() & rng.next(),
                            2 => rng.next(),
                            _ => rng.next() | rng.next(),
                        } as u32;
                        unsafe { wr(layout, 4 * n + w * 4, bits) };
                    }
                    let parents = Buf::new(2 * n);
                    for b in 0..n {
                        let parent = if b == 0 { 0 } else { rng.below(b as u64) as i16 };
                        unsafe { wr(parents.at(), b * 2, parent) };
                    }
                    let matrices = Buf::new(64 * n);
                    for k in 0..16 * n {
                        let v = float(&mut rng);
                        unsafe { wr(matrices.at(), k * 4, v) };
                    }
                    let aux = Buf::new(0x50);
                    let skeleton = Buf::new(0x200);
                    unsafe {
                        wr(aux.at(), 0x30, matrices.at());
                        wr(aux.at(), 0x40, parents.at());
                        wr(skeleton.at(), 0, poses.at());
                        wr(skeleton.at(), 0x18, aux.at());
                        wr(skeleton.at(), 0x198, parents.at() + 2 * split as usize);
                        wr(skeleton.at(), 0x1a0, matrices.at() + 64 * split as usize);
                        wr(skeleton.at(), 0x1d0, split);
                        wr(skeleton.at(), 0x1d4, n as u32);
                        wr(skeleton.at(), 0x1d8, 0u32);
                    }
                    let count = rng.below(24) as usize;
                    let bones = Buf::new(2 * count + 2);
                    for i in 0..count {
                        let bone = rng.below(n as u64) as u16;
                        unsafe { wr(bones.at(), i * 2, bone) };
                        let resolved = if slots[bone as usize] == u16::MAX { (unsafe { rd::<i16>(layout, 2 * n + 2 * bone as usize) }) as usize } else { bone as usize };
                        let flagged = unsafe { rd::<u32>(layout, 4 * n + (resolved >> 5) * 4) } >> (resolved & 31) & 1 != 0;
                        paths[usize::from(flagged) + usize::from(slots[bone as usize] == u16::MAX) * 2] += 1;
                    }
                    let run = |f: &dyn Fn(usize)| {
                        SOLVED.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        let out = Buf::new(48 * count + 16);
                        unsafe { wr(out.at(), 0, [0xa5u8; 16]) };
                        f(out.at());
                        (out.bytes(), core::mem::take(&mut *SOLVED.lock().unwrap_or_else(|e| e.into_inner())))
                    };
                    let a = run(&|out| unsafe { stock(skeleton.at(), out, count as u32, bones.at()) });
                    let b = run(&|out| unsafe { skin_matrices(skeleton.at(), out, count as u32, bones.at()) });
                    let adaptive = run(&|out| unsafe { store_skin_matrices(true, skeleton.at(), out, count as u32, bones.at()) });
                    assert!(adaptive == a, "adaptive trial {trial} n {n} split {split} count {count}");
                    let streamed = run(&|out| unsafe {
                        write_skin_matrices::<true>(skeleton.at(), out, count as u32, bones.at());
                        _mm_sfence();
                    });
                    let cached = run(&|out| unsafe { write_skin_matrices::<false>(skeleton.at(), out, count as u32, bones.at()) });
                    assert!(streamed == a, "streamed trial {trial} n {n} split {split} count {count}");
                    assert!(cached == a, "cached trial {trial} n {n} split {split} count {count}");
                    if !a.1.is_empty() {
                        paths[4] += 1;
                    }
                    let row = a.0.chunks(16).zip(b.0.chunks(16)).position(|(x, y)| x != y);
                    assert!(a == b, "trial {trial} n {n} split {split} count {count} row {row:?} {:x?} {:x?} calls {:?} {:?}", row.map(|r| &a.0[r * 16..r * 16 + 16]), row.map(|r| &b.0[r * 16..r * 16 + 16]), a.1, b.1);
                    let skew = [4usize, 1, 8][trial % 3];
                    for streaming_allowed in [false, true] {
                        let out = Buf::new(48 * count + 16);
                        SOLVED.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        SKIN_RESIDENCY.set(Residency::STREAMING);
                        unsafe { store_skin_matrices(streaming_allowed, skeleton.at(), out.at() + skew, count as u32, bones.at()) };
                        assert!(snapshot(out.at() + skew, 48 * count) == a.0[..48 * count], "skew {skew} trial {trial}");
                    }
                }
                assert!(paths.iter().all(|&p| p > 500), "{paths:?}");
            }

            unsafe extern "win64" fn adaptive_skin_matrices(skeleton: usize, out: usize, count: u32, bones: usize) {
                unsafe { store_skin_matrices(true, skeleton, out, count, bones) }
            }

            #[test]
            fn skin_bones_remapped_above_the_split_never_read_the_auxiliary_table() {
                let Some(s) = session(&[(RVA_SKIN_MATRICES, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize, u32, usize);
                let stock: F = unsafe { retail(s.base, RVA_SKIN_MATRICES) };
                const BONES: usize = 8;
                const SPLIT: usize = 4;
                const COUNT: usize = 3 * PREFETCHED_BONES;
                let mut rng = Rng(0x1bad_b002_dead_beef);
                let poses = Buf::new(0x30 + (BONES + 1) * 48);
                let layout = poses.at() + 0x30;
                let matrices = Buf::new(64 * (BONES - SPLIT));
                let skeleton = Buf::new(0x200);
                let bones = Buf::new(2 * COUNT);
                for k in 0..12 * BONES {
                    unsafe { wr(layout + 48, k * 4, rng.f32()) };
                }
                for k in 0..16 * (BONES - SPLIT) {
                    unsafe { wr(matrices.at(), k * 4, rng.f32()) };
                }
                for bone in 0..SPLIT {
                    unsafe {
                        wr(layout, bone * 2, u16::MAX);
                        wr(layout, 2 * (BONES + bone), (BONES - 1 - bone) as i16);
                        wr(layout, 2 * (SPLIT + bone), (SPLIT + bone + 1) as u16);
                    }
                }
                for i in 0..COUNT {
                    unsafe { wr(bones.at(), i * 2, (i % SPLIT) as u16) };
                }
                unsafe {
                    wr(skeleton.at(), 0, poses.at());
                    wr(skeleton.at(), 0x18, 0usize);
                    wr(skeleton.at(), 0x1a0, matrices.at());
                    wr(skeleton.at(), 0x1d0, SPLIT as i32);
                    wr(skeleton.at(), 0x1d4, BONES as u32);
                }
                for count in 1..=COUNT {
                    let run = |f: F| {
                        let out = Buf::new(48 * COUNT);
                        unsafe {
                            f(skeleton.at(), out.at(), count as u32, bones.at());
                            _mm_sfence();
                        }
                        out.bytes()
                    };
                    let want = run(stock);
                    assert!(want[..48 * count].iter().any(|&byte| byte != 0), "count {count}");
                    let (cached_calls, stream_calls) = skin_counters();
                    SKIN_RESIDENCY.set(Residency::STREAMING);
                    assert!(run(skin_matrices) == want, "entry count {count}");
                    assert_eq!(skin_counters(), (cached_calls + 1, stream_calls), "default count {count}");
                    SKIN_RESIDENCY.set(Residency::STREAMING);
                    assert!(run(adaptive_skin_matrices) == want, "adaptive count {count}");
                    assert_eq!(skin_counters(), (cached_calls + 1, stream_calls + 1), "opt-in count {count}");
                    assert!(run(write_skin_matrices::<true>) == want, "streamed count {count}");
                    assert!(run(write_skin_matrices::<false>) == want, "cached count {count}");
                }
            }

            #[test]
            fn lookup_shader_param_matches_retail() {
                use crate::lookup::shader_param_fixture::{ParamTables, random_case};

                let rva = crate::lookup::LOOKUP_SHADER_PARAM_RVA as u32;
                let Some(s) = session(&[
                    (rva, crate::lookup::LOOKUP_SHADER_PARAM_PROLOGUE),
                    (0x4f42210, &[0x56, 0x48, 0x83, 0xec, 0x20, 0x44, 0x89, 0xc6]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(*const *const *const u8, u16, u32) -> u8;
                let stock: F = unsafe { retail(s.base, rva) };
                let selected: F = unsafe { transmute(crate::lookup::lookup_shader_param_entry()) };
                let mut random = 0x1d75_8000_4f42_2400;
                let mut outcomes = [0usize; 2];
                for trial in 0..200_000 {
                    let (contents, skew, key) = random_case(&mut random);
                    let tables = ParamTables::new(&contents, skew);
                    let run = |f: F| unsafe { f(tables.array(), tables.count(), key) };
                    let want = run(stock);
                    assert_eq!(run(selected), want, "trial {trial} key {key:#x} {contents:x?}");
                    outcomes[usize::from(want)] += 1;
                }
                assert!(outcomes.iter().all(|&n| n > 10_000), "{outcomes:?}");
            }

            #[test]
            fn record_partition_matches_retail() {
                let Some(s) = session(&[(RVA_RECORD_PARTITION, &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28])])
                else {
                    return;
                };
                type F = unsafe extern "win64" fn();
                let stock: F = unsafe { retail(s.base, RVA_RECORD_PARTITION) };
                let base = s.base + RECORDS_BASE;
                let table = s.base + RECORDS_TABLE;
                let max = 1600usize;
                let saved_records = snapshot(base, max * RECORD);
                let saved_table = snapshot(table, 0x80);
                let saved_end = snapshot(s.base + RECORDS_END, 8);
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
                for trial in 0..1_500 {
                    let n = match trial % 5 {
                        0 => trial % 4,
                        1 => rng.below(40) as usize,
                        _ => rng.below(max as u64) as usize,
                    };
                    let mut records = vec![0u8; n * RECORD];
                    for r in records.chunks_exact_mut(RECORD) {
                        let words: [u64; 4] = [
                            if rng.below(5) == 0 { 0 } else { rng.next() | 1 },
                            rng.next(),
                            rng.next(),
                            rng.next(),
                        ];
                        for (k, w) in words.iter().enumerate() {
                            r[k * 8..k * 8 + 8].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    let garbage: Vec<u8> = (0..0x80).map(|_| rng.next() as u8).collect();
                    let run = |f: &dyn Fn()| {
                        restore(base, &records);
                        restore(table, &garbage);
                        unsafe { wr(s.base, RECORDS_END, (base + n * RECORD) as u64) };
                        f();
                        (snapshot(base, n * RECORD), snapshot(table, 0x80), unsafe { rd::<u64>(s.base, RECORDS_END) })
                    };
                    let a = run(&|| unsafe { stock() });
                    let b = run(&|| unsafe { record_partition() });
                    assert!(a == b, "trial {trial} n {n}");
                }
                restore(base, &saved_records);
                restore(table, &saved_table);
                restore(s.base + RECORDS_END, &saved_end);
            }

            #[test]
            fn biquad_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_BIQUAD_256, &[0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50])])
                else {
                    return;
                };
                type F = unsafe extern "win64" fn(*mut f32, f32, f32, f32, f32, f32, *mut [f32; 4]);
                let stock: F = unsafe { retail(s.base, RVA_BIQUAD_256) };
                let mut rng = Rng(0x0dd5_eed5_0dd5_eed5);
                for trial in 0..3_000 {
                    let input: Vec<f32> = (0..256)
                        .map(|_| if trial % 3 == 0 { rng.f32() } else { (rng.below(2001) as f32 - 1000.0) / 997.0 })
                        .collect();
                    let params: [f32; 5] = core::array::from_fn(|_| {
                        if trial % 4 == 0 { rng.f32() } else { (rng.below(4001) as f32 - 2000.0) / 1999.0 }
                    });
                    let state: [f32; 4] = core::array::from_fn(|_| rng.f32());
                    let run = |f: &dyn Fn(*mut f32, *mut [f32; 4])| {
                        let samples = Buf::new(1024 + 8);
                        let at = samples.at() + [0usize, 4, 1, 2][trial % 4];
                        let st = Buf::new(16);
                        unsafe {
                            wr(at, 0, <[f32; 256]>::try_from(input.as_slice()).unwrap());
                            wr(st.at(), 0, state);
                        }
                        f(at as *mut f32, st.at() as *mut [f32; 4]);
                        (samples.bytes(), st.bytes())
                    };
                    let [b0, b1, b2, a1, a2] = params;
                    let a = run(&|p, st| unsafe { stock(p, b0, b1, b2, a1, a2, st) });
                    let b = run(&|p, st| unsafe { biquad_256(p, b0, b1, b2, a1, a2, st) });
                    assert!(a == b, "trial {trial} params {params:?}");
                }
            }

            #[test]
            fn biquad_block4_matches_retail_bitwise() {
                let Some(s) = session(&[(
                    RVA_BIQUAD_BLOCK4,
                    &[0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xb8, 0x05, 0x00, 0x00],
                )]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(*mut f32, f32, f32, f32, f32, f32, *mut [f32; 4]);
                let stock: F = unsafe { retail(s.base, RVA_BIQUAD_BLOCK4) };
                let mut rng = Rng(0xb10c_4b10_c4b1_0c4b);
                let mut nan_outputs = 0usize;
                for trial in 0..6_000 {
                    let input: Vec<f32> = (0..256)
                        .map(|_| if trial % 3 == 0 { rng.f32() } else { (rng.below(2001) as f32 - 1000.0) / 997.0 })
                        .collect();
                    let params: [f32; 5] = core::array::from_fn(|_| {
                        if trial % 8 == 1 && rng.below(2) == 0 {
                            f32::from_bits(0x7fc0_0000 | rng.next() as u32 & 0x803f_ffff)
                        } else if trial % 4 == 0 {
                            rng.f32()
                        } else {
                            (rng.below(4001) as f32 - 2000.0) / 1999.0
                        }
                    });
                    let state: [f32; 4] = core::array::from_fn(|_| rng.f32());
                    let run = |f: &dyn Fn(*mut f32, *mut [f32; 4]), skew: usize| {
                        let samples = Buf::new(1024 + 16);
                        let at = samples.at() + skew;
                        let st = Buf::new(32);
                        let st_at = st.at() + skew;
                        unsafe {
                            wr(at, 0, <[f32; 256]>::try_from(input.as_slice()).unwrap());
                            wr(st_at, 0, state);
                            f(at as *mut f32, st_at as *mut [f32; 4]);
                            (rd::<[u32; 256]>(at, 0), rd::<[u32; 4]>(st_at, 0))
                        }
                    };
                    let [b0, b1, b2, a1, a2] = params;
                    let a = run(&|p, st| unsafe { stock(p, b0, b1, b2, a1, a2, st) }, 0);
                    let b = run(&|p, st| unsafe { biquad_block4_256(p, b0, b1, b2, a1, a2, st) }, 0);
                    assert!(a == b, "trial {trial} params {params:?}");
                    let skew = [4usize, 1, 8, 13][trial % 4];
                    let c = run(&|p, st| unsafe { biquad_block4_256(p, b0, b1, b2, a1, a2, st) }, skew);
                    assert!(a == c, "trial {trial} skew {skew}");
                    nan_outputs += a.0.iter().filter(|&&w| f32::from_bits(w).is_nan()).count();
                }
                assert!(nan_outputs > 10_000, "{nan_outputs}");
            }

            #[test]
            fn envelope_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_ENVELOPE_256, &[0x48, 0x81, 0xec, 0x88, 0, 0, 0])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(*mut f32, f32, f32, *mut [f32; 4]);
                let stock: F = unsafe { retail(s.base, RVA_ENVELOPE_256) };
                let mut rng = Rng(0xabcd_ef01_2345_6789);
                for trial in 0..3_000 {
                    let input: Vec<f32> = (0..256)
                        .map(|_| if trial % 3 == 0 { rng.f32() } else { rng.below(10_000) as f32 / 9_999.0 })
                        .collect();
                    let times = if trial % 4 == 0 {
                        [rng.f32(), rng.f32()]
                    } else {
                        [rng.below(100_000) as f32 / 50_000.0, rng.below(100_000) as f32 / 10_000.0]
                    };
                    let state: [f32; 4] = core::array::from_fn(|_| rng.f32());
                    let run = |f: &dyn Fn(*mut f32, *mut [f32; 4])| {
                        let samples = Buf::new(1024);
                        let st = Buf::new(16);
                        unsafe {
                            wr(samples.at(), 0, <[f32; 256]>::try_from(input.as_slice()).unwrap());
                            wr(st.at(), 0, state);
                        }
                        f(samples.at() as *mut f32, st.at() as *mut [f32; 4]);
                        (samples.bytes(), st.bytes())
                    };
                    let a = run(&|p, st| unsafe { stock(p, times[0], times[1], st) });
                    let b = run(&|p, st| unsafe { envelope_256(p, times[0], times[1], st) });
                    assert!(a == b, "trial {trial} times {times:?}");
                    let skew = [1usize, 4, 6][trial % 3];
                    let samples = Buf::new(1024 + 8);
                    let st = Buf::new(32);
                    let (at, st_at) = (samples.at() + skew, st.at() + skew);
                    unsafe {
                        wr(at, 0, <[f32; 256]>::try_from(input.as_slice()).unwrap());
                        wr(st_at, 0, state);
                        envelope_256(at as *mut f32, times[0], times[1], st_at as *mut [f32; 4]);
                    }
                    assert!((snapshot(at, 1024), snapshot(st_at, 16)) == b, "skew {skew} trial {trial}");
                }
            }

            #[test]
            fn shape_entry_distance_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_SHAPE_ENTRY, &[0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50])])
                else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, *mut __m128, *const __m128, *const __m128, *const __m128);
                let stock: F = unsafe { retail(s.base, RVA_SHAPE_ENTRY) };
                let mut rng = Rng(0x2468_ace0_1357_9bdf);
                let shape = Buf::new(0x90);
                let inputs = Buf::new(0x30);
                let skewed = Buf::new(0xa0);
                let skewed_inputs = Buf::new(0x40);
                let skewed_out = Buf::new(0x20);
                let mut seen = [[0u32; 3]; 4];
                let mut flat = [0u32; 2];
                for trial in 0..200_000 {
                    let special = trial % 7 == 0;
                    let mut pick = |spread: u64| {
                        if special && rng.below(4) == 0 { rng.f32() } else { (rng.below(2 * spread + 1) as f32 - spread as f32) / 64.0 }
                    };
                    for k in 0..0x20 {
                        let v = if k >= 0x10 && k < 0x1c { pick(80) } else { pick(800) };
                        unsafe { wr(shape.at(), k * 4, v) };
                    }
                    for k in 0..12 {
                        let v = if k >= 4 && k < 8 { pick(400).abs() } else { pick(1200) };
                        unsafe { wr(inputs.at(), k * 4, v) };
                    }
                    let kind = match rng.below(16) {
                        0 => rng.next() as u32,
                        n @ 1..=11 => n as u32 - 1,
                        _ => [1, 3, 7, 8][rng.below(4) as usize],
                    };
                    unsafe { wr(shape.at(), 0x80, kind) };
                    let mut has_flat = false;
                    if matches!(kind, 1 | 3 | 7) && rng.below(4) == 0 {
                        let lane = rng.below(3) as usize * 4;
                        unsafe {
                            match kind {
                                3 => wr(shape.at(), 0x10 + lane, if rng.below(2) == 0 { 0.0f32 } else { -0.0 }),
                                _ => wr(shape.at(), 0x10 + lane, rd::<f32>(shape.at(), lane)),
                            }
                        }
                        has_flat = true;
                    }
                    let run = |f: &dyn Fn(*mut __m128)| {
                        let out = Buf::new(16);
                        unsafe { wr(out.at(), 0, [0x5a5a_5a5au32; 4]) };
                        f(out.at() as *mut __m128);
                        unsafe { rd::<[u32; 4]>(out.at(), 0) }
                    };
                    let (q, h, m) = (inputs.at() as *const __m128, (inputs.at() + 16) as *const __m128, (inputs.at() + 32) as *const __m128);
                    let a = run(&|o| unsafe { stock(shape.at(), o, q, h, m) });
                    let b = run(&|o| unsafe { shape_entry_distance(shape.at(), o, q, h, m) });
                    if let Some(slot) = [1, 3, 7, 8].iter().position(|&k| k == kind) {
                        let hit = a[0] != f32::MIN.to_bits();
                        seen[slot][usize::from(hit) + usize::from(a[0] == 0)] += 1;
                        if has_flat {
                            flat[usize::from(hit)] += 1;
                        }
                    }
                    assert_eq!(a, b, "trial {trial} kind {kind}");
                    let skew = [1usize, 4, 7][trial % 3];
                    unsafe {
                        wr(skewed.at() + skew, 0, rd::<[u8; 0x90]>(shape.at(), 0));
                        wr(skewed_inputs.at() + skew, 0, rd::<[u8; 0x30]>(inputs.at(), 0));
                        let base = skewed_inputs.at() + skew;
                        let out = skewed_out.at() + skew;
                        shape_entry_distance(skewed.at() + skew, out as *mut __m128, base as *const __m128, (base + 16) as *const __m128, (base + 32) as *const __m128);
                        assert_eq!(rd::<[u32; 4]>(out, 0), b, "skew {skew} trial {trial}");
                    }
                }
                assert!(seen.iter().all(|row| row[0] > 100 && row[1] + row[2] > 100), "{seen:?}");
                assert!(seen.iter().take(3).all(|row| row[2] > 20), "{seen:?}");
                assert!(flat.iter().all(|&n| n > 100), "{flat:?}");
            }

            #[test]
            fn transform_program_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_TRANSFORM_PROGRAM, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57])])
                else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, *const usize);
                let stock: F = unsafe { retail(s.base, RVA_TRANSFORM_PROGRAM) };
                let mut rng = Rng(0x7777_1111_3333_5555);
                let slots = 96usize;
                for trial in 0..60_000 {
                    let special = trial % 5 == 0;
                    let counts: [u16; 4] = core::array::from_fn(|_| if rng.below(4) == 0 { 0 } else { rng.below(14) as u16 });
                    let ops = counts.iter().map(|&c| c as usize).sum::<usize>();
                    let bytes = 8 + 6 * ops + 12 * (counts[0] + counts[1]) as usize + 16 * counts[2] as usize + 4 * counts[3] as usize;
                    let skew = [0usize, 1, 2, 4][trial % 4];
                    let program_buf = Buf::new(bytes + 8);
                    let program = program_buf.at() + skew;
                    unsafe { wr(program, 0, counts) };
                    for k in 0..ops {
                        let regs: [u16; 3] = core::array::from_fn(|_| rng.below(slots as u64 - 4) as u16);
                        unsafe { wr(program, 8 + 6 * k, regs) };
                    }
                    let value = |rng: &mut Rng| {
                        if special && rng.below(3) == 0 { rng.f32() } else { (rng.below(4001) as f32 - 2000.0) / 1000.0 }
                    };
                    for at in (8 + 6 * ops..bytes).step_by(4) {
                        let v = value(&mut rng);
                        unsafe { wr(program, at, v) };
                    }
                    let initial: Vec<f32> = (0..slots).map(|_| value(&mut rng)).collect();
                    let run = |f: &dyn Fn(*const usize)| {
                        let regs = Buf::new(slots * 4 + 8);
                        let base = regs.at() + skew;
                        for (k, v) in initial.iter().enumerate() {
                            unsafe { wr(base, k * 4, *v) };
                        }
                        f(&base);
                        (regs.bytes(), snapshot(program, bytes))
                    };
                    let a = run(&|r| unsafe { stock(program, r) });
                    let b = run(&|r| unsafe { transform_program(program, r) });
                    assert!(a == b, "trial {trial} counts {counts:?} skew {skew}");
                }
            }

            #[test]
            fn circle_grid_test_matches_retail() {
                let Some(s) = session(&[(RVA_CIRCLE_GRID_TEST, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x90])])
                else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, *const __m128) -> u8;
                let stock: F = unsafe { retail(s.base, RVA_CIRCLE_GRID_TEST) };
                let mut rng = Rng(0x0f1e_2d3c_4b5a_6978);
                let object = Buf::new(0x1000);
                let query = Buf::new(16);
                let skewed = Buf::new(0x1010);
                let skewed_query = Buf::new(0x20);
                let mut seen = std::collections::HashMap::<(u8, bool), u32>::new();
                for trial in 0..300_000 {
                    let special = trial % 9 == 0;
                    let density = rng.below(4);
                    for w in 0..0x200 {
                        let bits = match density {
                            0 => 0,
                            1 => rng.next() & rng.next() & rng.next() & rng.next() & rng.next(),
                            2 => rng.next() & rng.next() & rng.next(),
                            _ => rng.next(),
                        };
                        unsafe { wr(object.at(), w * 8, bits) };
                    }
                    let pick = |rng: &mut Rng, lo: f32, hi: f32| {
                        if special && rng.below(5) == 0 {
                            rng.f32()
                        } else {
                            lo + (hi - lo) * (rng.below(1 << 20) as f32 / (1 << 20) as f32)
                        }
                    };
                    let width: u8 = if rng.below(10) == 0 { rng.next() as u8 } else { 1 + rng.below(64) as u8 };
                    let rows: u8 = if rng.below(10) == 0 { rng.next() as u8 } else { 1 + rng.below(70) as u8 };
                    let stride: u8 = match rng.below(10) {
                        0 => rng.below(0x80) as u8,
                        1..=3 => 0x10,
                        4..=6 => 0x20,
                        _ => 0x40,
                    };
                    let scale = match rng.below(4) {
                        0 => 1.0,
                        1 => 0.5,
                        2 => 2.0,
                        _ => pick(&mut rng, 0.1, 4.0),
                    };
                    let origin = [pick(&mut rng, -4.0, 4.0), pick(&mut rng, -4.0, 4.0), pick(&mut rng, -4.0, 4.0), pick(&mut rng, -1.0, 1.0)];
                    let wf = width as i8 as f32;
                    let rf = rows as i8 as f32;
                    let q = [
                        pick(&mut rng, -20.0, wf + 20.0),
                        pick(&mut rng, -20.0, rf + 20.0),
                        pick(&mut rng, -5.0, 5.0),
                        if trial % 17 == 0 { 2048.0 } else { pick(&mut rng, -1.0, 25.0) },
                    ];
                    unsafe {
                        wr(object.at(), 0x80, origin);
                        wr(object.at(), 0xa0, [width, rows, stride, rng.next() as u8]);
                        wr(object.at(), 0xa4, scale);
                        wr(query.at(), 0, q);
                    }
                    let a = unsafe { stock(object.at(), query.at() as *const __m128) } & 1;
                    let b = unsafe { circle_grid_test(object.at(), query.at() as *const __m128) };
                    let skew = [1usize, 4, 9][trial % 3];
                    unsafe {
                        wr(skewed.at() + skew, 0, rd::<[u8; 0x1000]>(object.at(), 0));
                        wr(skewed_query.at() + skew, 0, q);
                        assert_eq!(circle_grid_test(skewed.at() + skew, (skewed_query.at() + skew) as *const __m128), b, "skew {skew} trial {trial}");
                    }
                    *seen.entry((stride, a != 0)).or_default() += 1;
                    assert_eq!(a != 0, b, "trial {trial} q {q:?} origin {origin:?} scale {scale} w {width} rows {rows} stride {stride:#x}");
                }
                for stride in [0x10u8, 0x20, 0x40] {
                    for hit in [false, true] {
                        assert!(seen.get(&(stride, hit)).copied().unwrap_or(0) > 1000, "{seen:?}");
                    }
                }
            }

            static GRID_QUERIES: Mutex<Vec<(usize, [u32; 4])>> = Mutex::new(Vec::new());

            unsafe extern "win64" fn record_grid_test(object: usize, query: *const __m128) -> u64 {
                let bits: [u32; 4] = unsafe { rd(query as usize, 0) };
                assert_eq!(query as usize % 16, 0);
                GRID_QUERIES.lock().unwrap_or_else(|e| e.into_inner()).push((object, bits));
                0xa5a5_0000_0000_0000 | u64::from(bits[3])
            }

            type BoxClip = unsafe extern "win64" fn(
                *const [__m128; 4],
                usize,
                u64,
                usize,
                f32,
                usize,
                usize,
                usize,
                usize,
                usize,
            ) -> bool;

            const BOX_CLIP_PROLOGUE: (u32, &[u8]) = (
                RVA_BOX_CLIP,
                &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xf8, 0x02],
            );

            #[derive(Debug)]
            struct BoxCase {
                matrix: [f32; 16],
                corners: [f32; 32],
                scale: [f32; 4],
                shape: u64,
                near: f32,
                fill: [u8; 16],
            }

            impl BoxCase {
                fn run(&self, f: BoxClip, skew: usize) -> (bool, Vec<Vec<u8>>) {
                    let bufs: Vec<Buf> = (0..8).map(|k| Buf::new(if k == 6 { 12 * 16 + 32 } else { 160 })).collect();
                    let at: Vec<usize> = bufs.iter().map(|b| b.at() + skew).collect();
                    let ret = unsafe {
                        for (b, &a) in bufs.iter().zip(&at) {
                            for off in (0..b.layout.size() - 16).step_by(16) {
                                wr(a, off, self.fill);
                            }
                        }
                        wr(at[0], 0, self.matrix);
                        wr(at[1], 0, self.corners);
                        wr(at[2], 0, self.scale);
                        f(at[0] as *const [__m128; 4], at[1], self.shape, at[2], self.near, at[3], at[4], at[5], at[6], at[7])
                    };
                    let outputs = at[3..].iter().map(|&a| snapshot(a, if a == at[6] { 12 * 16 } else { 16 })).collect();
                    (ret, outputs)
                }
            }

            #[test]
            fn box_clip_matches_retail_on_degenerate_boxes() {
                let Some(s) = session(&[BOX_CLIP_PROLOGUE]) else {
                    return;
                };
                let stock: BoxClip = unsafe { retail(s.base, RVA_BOX_CLIP) };
                let mut rng = Rng(0xdead_b0c5_0bad_c0de);
                let mut returned = [0usize; 2];
                for trial in 0..60_000 {
                    let shape_index = rng.below(43);
                    let listed = unsafe { rd::<u8>(s.base + BOX_SILHOUETTES, shape_index as usize * BOX_SILHOUETTE_STRIDE) } as u64;
                    let mut unit = || (rng.below(4001) as f32 - 2000.0) / 1000.0;
                    let mut matrix: [f32; 16] = core::array::from_fn(|k| unit() * if k % 4 < 2 { 12.0 } else { 1.0 });
                    let mut corners: [f32; 32] = core::array::from_fn(|_| unit());
                    let scale = core::array::from_fn(|_| unit());
                    let mut near = unit();
                    match trial % 6 {
                        0 => (4..32).for_each(|k| corners[k] = corners[k % 4]),
                        1 => (0..8).for_each(|k| corners[k * 4 + trial / 6 % 3] = 0.5),
                        2 => (0..4).for_each(|k| matrix[k * 4 + 3] = 0.0),
                        3 => matrix = [0.0; 16],
                        4 => (0..4).for_each(|k| matrix[k * 4 + 3] = if k == 3 { -1.0 } else { 0.0 }),
                        _ => near = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0][trial / 6 % 5],
                    }
                    let case = BoxCase { matrix, corners, scale, shape: shape_index | listed << 8, near, fill: [0x5a; 16] };
                    let want = case.run(stock, 0);
                    for skew in [0, 4] {
                        assert!(case.run(box_clip, skew) == want, "trial {trial} skew {skew} {case:?}");
                    }
                    returned[usize::from(want.0)] += 1;
                }
                assert!(returned.iter().all(|&n| n > 500), "{returned:?}");
            }

            #[test]
            fn box_clip_matches_retail_bitwise() {
                let Some(s) = session(&[BOX_CLIP_PROLOGUE]) else {
                    return;
                };
                let stock: BoxClip = unsafe { retail(s.base, RVA_BOX_CLIP) };
                let mut rng = Rng(0xc1_1b0c_5c1b_0c5c);
                let mut paths = [0usize; 6];
                for trial in 0..120_000 {
                    let shape_index = rng.below(43);
                    let listed = unsafe { rd::<u8>(s.base + BOX_SILHOUETTES, shape_index as usize * BOX_SILHOUETTE_STRIDE) } as u64;
                    let count = if trial % 6 == 0 { listed + rng.below(13 - listed) } else { listed };
                    let shape = shape_index | count << 8 | (rng.next() & !0xffff);
                    let spread = [1.0f32, 12.0, 40.0][trial % 3];
                    let special = trial % 5 == 0;
                    let nan_density = [0u64, 0, 0, 4, 0, 10, 0][trial % 7];
                    let mut value = |stretch: f32, dense: bool| {
                        if dense && rng.below(nan_density) == 0 {
                            f32::from_bits(0x7fc0_0000 | rng.next() as u32 & 0x803f_ffff)
                        } else if special && rng.below(6) == 0 {
                            rng.f32()
                        } else {
                            (rng.below(4001) as f32 - 2000.0) / 1000.0 * stretch
                        }
                    };
                    let matrix: [f32; 16] = core::array::from_fn(|k| {
                        value(if k % 4 < 2 { spread } else { 1.0 }, trial % 7 == 5)
                            + if k % 4 == 3 && k >= 12 { 2.0 } else { 0.0 }
                    });
                    let corners: [f32; 32] = core::array::from_fn(|_| value(1.0, trial % 7 == 3));
                    let scale: [f32; 4] = core::array::from_fn(|_| value(1.0, false));
                    let near = value(0.5, false);
                    let fill: [u8; 16] = core::array::from_fn(|_| rng.next() as u8);
                    let case = BoxCase { matrix, corners, scale, shape, near, fill };
                    let a = case.run(stock, 0);
                    assert!(a == case.run(box_clip, 0), "trial {trial} {case:?}");
                    let skew = [4usize, 8, 3, 12][trial % 4];
                    assert!(a == case.run(box_clip, skew), "trial {trial} skew {skew} {case:?}");
                    let n = u32::from_le_bytes(a.1[4][..4].try_into().unwrap()) as u64;
                    let depth_zero = a.1[2].iter().all(|&x| x == 0);
                    let path = if !a.0 {
                        0
                    } else if n == 0 {
                        1
                    } else if depth_zero {
                        2
                    } else if n != count {
                        3
                    } else if a.1[3].chunks(4).take(n as usize * 4).any(|w| f32::from_le_bytes(w.try_into().unwrap()).is_nan()) {
                        4
                    } else {
                        5
                    };
                    paths[path] += 1;
                }
                assert!(paths.iter().all(|&p| p > 200), "{paths:?}");
            }

            #[test]
            fn circle_clamp_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_CIRCLE_CLAMP, &[0x48, 0x83, 0xec, 0x48, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x30])])
                else {
                    return;
                };
                let _patch = Patch::jump(s.base, RVA_CIRCLE_GRID_TEST as usize, record_grid_test as *const () as usize);
                type F = unsafe extern "win64" fn(usize, *const f32) -> u64;
                let stock: F = unsafe { retail(s.base, RVA_CIRCLE_CLAMP) };
                let mut rng = Rng(0x1357_2468_1357_2468);
                let object = Buf::new(0xb0);
                let query = Buf::new(16);
                for trial in 0..50_000 {
                    let mut pick = || if trial % 3 == 0 { rng.f32() } else { (rng.below(4001) as f32 - 2000.0) / 100.0 };
                    let low: [f32; 4] = [pick(), pick(), pick(), pick()];
                    let high = pick();
                    let v: [f32; 4] = [pick(), pick(), pick(), pick()];
                    unsafe {
                        wr(object.at(), 0x80, low);
                        wr(object.at(), 0xa8, high);
                        wr(query.at(), 0, v);
                    }
                    let run = |f: &dyn Fn() -> u64| {
                        GRID_QUERIES.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        let r = f();
                        (r, core::mem::take(&mut *GRID_QUERIES.lock().unwrap_or_else(|e| e.into_inner())))
                    };
                    let a = run(&|| unsafe { stock(object.at(), query.at() as *const f32) });
                    let b = run(&|| unsafe {
                        let clamped = clamped_query(object.at(), query.at() as *const f32);
                        record_grid_test(object.at(), &clamped)
                    });
                    assert_eq!(a, b, "trial {trial} low {low:?} high {high} v {v:?}");
                }
            }
        }
    }
}
