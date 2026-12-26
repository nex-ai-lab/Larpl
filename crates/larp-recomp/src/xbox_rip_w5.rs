//! Production Xbox (`scarlett.exe`) rip-out Wave 5 (live `.lsnap2`-captured zero-call SIMD kernels).

#[derive(Debug, Clone, Copy)]
pub struct W5Spec {
    pub rva: u32,
    pub func_key: &'static str,
    pub group: &'static str,
    pub name: &'static str,
    pub func_ptr: usize,
    pub needs_image_base: bool,
    /// One of: "void", "u8", "u16", "u32", "u64", "f32", "f64", "xmm128"
    pub return_abi: &'static str,
}

/// Wave 5 registry of bit-exact retail replacements; empty off x86_64.
pub fn raw_entries() -> &'static [W5Spec] {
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
    use super::W5Spec;
    use core::arch::x86_64::*;
    use std::cell::Cell;
    use std::sync::LazyLock;
    use std::thread::LocalKey;

    const LIVE: &str = "wave5_live";

    const RVA_POW_BLOCK: u32 = 0x55d6280;
    const RVA_SVF_2X: u32 = 0x5337000;
    const RVA_FRAC_DELAY: u32 = 0x55d7930;
    const RVA_ZERO_SLOT: u32 = 0x4d9f670;

    const SLOT_LIMIT: u32 = 0xfffe;
    const SLOT_BYTES: usize = 1024;
    const LINE_BYTES: usize = 64;
    const SLOT_LINES: usize = SLOT_BYTES / LINE_BYTES;

    const RESIDENT_TICKS: u32 = 220;
    const CACHED_CALLS_PER_PROBE: u32 = 16;
    const MAX_STREAMED_CALLS_PER_TRIAL: u32 = 512;

    #[derive(Clone, Copy)]
    struct Residency {
        calls_until_review: u32,
        streamed_calls_per_trial: u32,
        resident: bool,
    }

    impl Residency {
        const UNKNOWN: Self = Self {
            calls_until_review: 0,
            streamed_calls_per_trial: CACHED_CALLS_PER_PROBE,
            resident: true,
        };

        #[inline(always)]
        fn next_call_is_resident(&mut self, probe: impl FnOnce() -> bool) -> bool {
            if self.calls_until_review == 0 {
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
            self.calls_until_review -= 1;
            self.resident
        }
    }

    thread_local! {
        static SLOT_RESIDENCY: Cell<Residency> = const { Cell::new(Residency::UNKNOWN) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn ps(bits: u32) -> __m256 {
        _mm256_castsi256_ps(_mm256_set1_epi32(bits as i32))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn pow_block_256(buf: *mut f32, exps: *const f32) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let e4 = _mm_max_ps(_mm_setzero_ps(), _mm_loadu_ps(exps));
            let e = _mm256_set_m128(e4, e4);
            let bias = _mm256_set1_epi32(-127);
            let mant = ps(0x007f_ffff);
            let one = ps(0x3f80_0000);
            let half = ps(0xbf00_0000);
            let byte = _mm256_set1_epi32(0xff);
            let (l0, l1, l2, l3, l4) = (ps(0x3d74_552f), ps(0xbeee_7397), ps(0x3fbd_96dd), ps(0xc021_53f6), ps(0x4038_d96c));
            let minus_one = ps(0xbf80_0000);
            let neg_inf = ps(0xff80_0000);
            let hi = ps(0x4301_0000);
            let lo = ps(0xc2fd_ffff);
            let (x0, x1, x2, x3, x4) = (ps(0x3c5d_be69), ps(0x3d55_09f9), ps(0x3e77_3cc5), ps(0x3f31_68b3), ps(0x3f80_0016));
            let mut p = buf;
            for _ in 0..32 {
                let x = _mm256_max_ps(zero, _mm256_loadu_ps(p));
                let m = _mm256_or_ps(_mm256_and_ps(x, mant), one);
                let ex = _mm256_cvtepi32_ps(_mm256_add_epi32(
                    _mm256_and_si256(_mm256_srli_epi32::<23>(_mm256_castps_si256(x)), byte),
                    bias,
                ));
                let is_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(x, zero);
                let mut poly = _mm256_fmadd_ps(m, l0, l1);
                poly = _mm256_fmadd_ps(m, poly, l2);
                poly = _mm256_fmadd_ps(m, poly, l3);
                poly = _mm256_fmadd_ps(m, poly, l4);
                let log2 = _mm256_fmadd_ps(poly, _mm256_add_ps(m, minus_one), ex);
                let scaled = _mm256_mul_ps(_mm256_blendv_ps(log2, neg_inf, is_zero), e);
                let y = _mm256_max_ps(_mm256_min_ps(scaled, hi), lo);
                let k = _mm256_cvtps_epi32(_mm256_add_ps(y, half));
                let f = _mm256_sub_ps(y, _mm256_cvtepi32_ps(k));
                let mut q = _mm256_fmadd_ps(f, x0, x1);
                q = _mm256_fmadd_ps(f, q, x2);
                q = _mm256_fmadd_ps(f, q, x3);
                q = _mm256_fmadd_ps(f, q, x4);
                let s = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32::<23>(k), _mm256_castps_si256(one)));
                _mm256_storeu_ps(p, _mm256_mul_ps(q, s));
                p = p.add(8);
            }
        }
    }

    fn span(base: usize, len: usize) -> Option<(usize, usize)> {
        Some((base, base.checked_add(len)?))
    }

    fn disjoint(a: (usize, usize), b: (usize, usize)) -> bool {
        a.1 <= b.0 || b.1 <= a.0
    }

    fn svf_state_is_private(state: usize, input: usize, output: usize) -> bool {
        let (Some(s), Some(i), Some(o)) = (span(state.wrapping_add(0x700), 0x90), span(input, 0x200), span(output, 0x400)) else {
            return false;
        };
        state.checked_add(0x790).is_some() && disjoint(s, i) && disjoint(s, o)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn svf_registers(state: *mut u8, input: *const f32, output: *mut f32) {
        unsafe {
            core::arch::asm!(
                "vxorps xmm0, xmm0, xmm0",
                "vmovups xmm8, xmmword ptr [rcx + 0x700]",
                "vmovups xmm9, xmmword ptr [rcx + 0x710]",
                "vmovups xmm10, xmmword ptr [rcx + 0x720]",
                "vmovups xmm11, xmmword ptr [rcx + 0x730]",
                "vmovups xmm12, xmmword ptr [rcx + 0x740]",
                "vmovups xmm13, xmmword ptr [rcx + 0x750]",
                "vmovups xmm14, xmmword ptr [rcx + 0x760]",
                "vmovups xmm15, xmmword ptr [rcx + 0x770]",
                "vmovups xmm7, xmmword ptr [rcx + 0x780]",
                "xor eax, eax",
                "2:",
                "vmovups xmm1, xmmword ptr [rdx + rax]",
                "vaddps xmm1, xmm1, xmm1",
                "vmovaps xmm6, xmm13",
                "vfmadd231ps xmm6, xmm8, xmm1",
                "vmovaps xmm2, xmm8",
                "vfmadd213ps xmm2, xmm6, xmm15",
                "vmovaps xmm3, xmm14",
                "vfmsub231ps xmm3, xmm6, xmm11",
                "vfmsub231ps xmm3, xmm9, xmm1",
                "{{vex3}} vmulps xmm5, xmm2, xmm11",
                "vmovaps xmm13, xmm3",
                "vfmsub231ps xmm5, xmm6, xmm9",
                "vaddps xmm4, xmm5, xmm7",
                "vmovaps xmm15, xmm4",
                "vmulps xmm5, xmm12, xmm6",
                "vfmsub231ps xmm5, xmm10, xmm1",
                "vmulps xmm1, xmm12, xmm2",
                "vfmsub231ps xmm1, xmm10, xmm6",
                "vmovaps xmm14, xmm5",
                "vmovaps xmm7, xmm1",
                "vmovups xmmword ptr [r8 + rax*2], xmm2",
                "vmovaps xmm5, xmm13",
                "vfmadd231ps xmm5, xmm8, xmm0",
                "vmovaps xmm2, xmm8",
                "vfmadd213ps xmm2, xmm5, xmm15",
                "vmovaps xmm6, xmm14",
                "vfmsub231ps xmm6, xmm5, xmm11",
                "vfmsub231ps xmm6, xmm9, xmm0",
                "{{vex3}} vmulps xmm4, xmm2, xmm11",
                "vmovaps xmm13, xmm6",
                "vfmsub231ps xmm4, xmm5, xmm9",
                "vaddps xmm3, xmm4, xmm7",
                "vmovaps xmm15, xmm3",
                "vmulps xmm4, xmm12, xmm5",
                "vmulps xmm3, xmm12, xmm2",
                "vfmsub231ps xmm4, xmm10, xmm0",
                "vfmsub231ps xmm3, xmm10, xmm5",
                "vmovaps xmm14, xmm4",
                "vmovaps xmm7, xmm3",
                "vmovups xmmword ptr [r8 + rax*2 + 0x10], xmm2",
                "add rax, 0x10",
                "cmp eax, 0x200",
                "jne 2b",
                "vmovups xmmword ptr [rcx + 0x750], xmm13",
                "vmovups xmmword ptr [rcx + 0x760], xmm14",
                "vmovups xmmword ptr [rcx + 0x770], xmm15",
                "vmovups xmmword ptr [rcx + 0x780], xmm7",
                in("rcx") state,
                in("rdx") input,
                in("r8") output,
                out("rax") _,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
                out("xmm4") _, out("xmm5") _, out("xmm6") _, out("xmm7") _,
                out("xmm8") _, out("xmm9") _, out("xmm10") _, out("xmm11") _,
                out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _,
                options(nostack),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn svf_in_memory(state: *mut u8, input: *const f32, output: *mut f32) {
        unsafe {
            core::arch::asm!(
                "xor eax, eax",
                "vxorps xmm0, xmm0, xmm0",
                "2:",
                "vmovups xmm1, xmmword ptr [rdx + rax]",
                "vmovups xmm2, xmmword ptr [rcx + 0x700]",
                "vmovups xmm6, xmmword ptr [rcx + 0x750]",
                "vmovups xmm5, xmmword ptr [rcx + 0x730]",
                "vmovups xmm7, xmmword ptr [rcx + 0x760]",
                "vmovups xmm3, xmmword ptr [rcx + 0x710]",
                "vmovups xmm4, xmmword ptr [rcx + 0x720]",
                "vaddps xmm1, xmm1, xmm1",
                "vfmadd231ps xmm6, xmm2, xmm1",
                "vfmadd213ps xmm2, xmm6, xmmword ptr [rcx + 0x770]",
                "vfmsub231ps xmm7, xmm6, xmm5",
                "vfmsub231ps xmm7, xmm3, xmm1",
                "vmulps xmm5, xmm2, xmm5",
                "vmovups xmmword ptr [rcx + 0x750], xmm7",
                "vfmsub231ps xmm5, xmm6, xmm3",
                "vaddps xmm3, xmm5, xmmword ptr [rcx + 0x780]",
                "vmovups xmmword ptr [rcx + 0x770], xmm3",
                "vmovups xmm3, xmmword ptr [rcx + 0x740]",
                "vmulps xmm5, xmm3, xmm6",
                "vfmsub231ps xmm5, xmm4, xmm1",
                "vmulps xmm1, xmm3, xmm2",
                "vfmsub231ps xmm1, xmm4, xmm6",
                "vmovups xmmword ptr [rcx + 0x760], xmm5",
                "vmovups xmmword ptr [rcx + 0x780], xmm1",
                "vmovups xmmword ptr [r8 + rax*2], xmm2",
                "vmovups xmm1, xmmword ptr [rcx + 0x700]",
                "vmovups xmm5, xmmword ptr [rcx + 0x750]",
                "vmovups xmm4, xmmword ptr [rcx + 0x730]",
                "vmovups xmm6, xmmword ptr [rcx + 0x760]",
                "vmovups xmm2, xmmword ptr [rcx + 0x710]",
                "vmovups xmm3, xmmword ptr [rcx + 0x720]",
                "vfmadd231ps xmm5, xmm1, xmm0",
                "vfmadd213ps xmm1, xmm5, xmmword ptr [rcx + 0x770]",
                "vfmsub231ps xmm6, xmm5, xmm4",
                "vfmsub231ps xmm6, xmm2, xmm0",
                "vmulps xmm4, xmm1, xmm4",
                "vmovups xmmword ptr [rcx + 0x750], xmm6",
                "vfmsub231ps xmm4, xmm5, xmm2",
                "vaddps xmm2, xmm4, xmmword ptr [rcx + 0x780]",
                "vmovups xmmword ptr [rcx + 0x770], xmm2",
                "vmovups xmm2, xmmword ptr [rcx + 0x740]",
                "vmulps xmm4, xmm2, xmm5",
                "vmulps xmm2, xmm2, xmm1",
                "vfmsub231ps xmm4, xmm3, xmm0",
                "vfmsub231ps xmm2, xmm3, xmm5",
                "vmovups xmmword ptr [rcx + 0x760], xmm4",
                "vmovups xmmword ptr [rcx + 0x780], xmm2",
                "vmovups xmmword ptr [r8 + rax*2 + 0x10], xmm1",
                "add rax, 0x10",
                "cmp eax, 0x200",
                "jne 2b",
                in("rcx") state,
                in("rdx") input,
                in("r8") output,
                out("rax") _,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
                out("xmm4") _, out("xmm5") _, out("xmm6") _, out("xmm7") _,
                options(nostack),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn svf_oversample_128(state: *mut u8, input: *const f32, output: *mut f32) {
        unsafe {
            if svf_state_is_private(state as usize, input as usize, output as usize) {
                svf_registers(state, input, output);
            } else {
                svf_in_memory(state, input, output);
            }
        }
    }

    #[inline(always)]
    unsafe fn tap(a: __m128, b: __m128, x: __m128, frac: __m128, gain: __m128) -> (__m128, __m128) {
        let mut t = b;
        let mut y = x;
        unsafe {
            core::arch::asm!(
                "vsubss {t}, {t}, {a}",
                "vfmadd213ss {t}, {f}, {a}",
                "vfmadd231ss {y}, {t}, {g}",
                t = inout(xmm_reg) t,
                y = inout(xmm_reg) y,
                a = in(xmm_reg) a,
                f = in(xmm_reg) frac,
                g = in(xmm_reg) gain,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        (t, y)
    }

    #[inline(always)]
    unsafe fn delay_loop<const N: usize>(buf: *mut f32, ring: &mut [__m128; 8], frac: __m128, gain: __m128) {
        unsafe {
            let mut r = *ring;
            let mut p = buf;
            macro_rules! step {
                ($k:literal) => {{
                    let (t, y) = tap(r[(N + $k) & 7], r[(N + 1 + $k) & 7], _mm_load_ss(p.add($k)), frac, gain);
                    _mm_store_ss(p.add($k), t);
                    r[$k] = y;
                }};
            }
            for _ in 0..32 {
                step!(0);
                step!(1);
                step!(2);
                step!(3);
                step!(4);
                step!(5);
                step!(6);
                step!(7);
                p = p.add(8);
            }
            *ring = r;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe extern "win64" fn frac_delay_256(buf: *mut f32, delay: f32, gain: f32, ring: *mut u16) {
        unsafe {
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_cvtph_ps(_mm_loadu_si128(ring as *const __m128i)));
            let mut r = [_mm_setzero_ps(); 8];
            for (slot, &v) in r.iter_mut().zip(&lanes) {
                *slot = _mm_set_ss(v);
            }
            let d = if 0.0f32 > delay { f32::from_bits(delay.to_bits() ^ 0x8000_0000) } else { delay };
            let dv = _mm_set_ss(d);
            let frac = _mm_sub_ss(dv, _mm_round_ss::<9>(dv, dv));
            let g = _mm_set_ss(gain);
            match _mm_cvttss_si32(dv) & 7 {
                0 => delay_loop::<0>(buf, &mut r, frac, g),
                1 => delay_loop::<1>(buf, &mut r, frac, g),
                2 => delay_loop::<2>(buf, &mut r, frac, g),
                3 => delay_loop::<3>(buf, &mut r, frac, g),
                4 => delay_loop::<4>(buf, &mut r, frac, g),
                5 => delay_loop::<5>(buf, &mut r, frac, g),
                6 => delay_loop::<6>(buf, &mut r, frac, g),
                _ => delay_loop::<7>(buf, &mut r, frac, g),
            }
            for (v, slot) in lanes.iter_mut().zip(&r) {
                *v = _mm_cvtss_f32(*slot);
            }
            _mm_storeu_si128(ring as *mut __m128i, _mm256_cvtps_ph::<3>(_mm256_loadu_ps(lanes.as_ptr())));
        }
    }

    #[inline(always)]
    unsafe fn zero_lines(dst: usize, lines: usize) {
        unsafe {
            core::arch::asm!(
                "vxorps xmm0, xmm0, xmm0",
                "2:",
                "vmovups ymmword ptr [{p}], ymm0",
                "vmovups ymmword ptr [{p} + 0x20], ymm0",
                "add {p}, 0x40",
                "dec {n}",
                "jnz 2b",
                p = inout(reg) dst => _,
                n = inout(reg) lines => _,
                out("xmm0") _,
                options(nostack),
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn stream_lines<const LINES: usize>(dst: usize) {
        const { assert!(LINES > 0 && LINES % 4 == 0) };
        unsafe {
            core::arch::asm!(
                "vxorps xmm0, xmm0, xmm0",
                "2:",
                "vmovntps ymmword ptr [{p}], ymm0",
                "vmovntps ymmword ptr [{p} + 0x20], ymm0",
                "vmovntps ymmword ptr [{p} + 0x40], ymm0",
                "vmovntps ymmword ptr [{p} + 0x60], ymm0",
                "vmovntps ymmword ptr [{p} + 0x80], ymm0",
                "vmovntps ymmword ptr [{p} + 0xa0], ymm0",
                "vmovntps ymmword ptr [{p} + 0xc0], ymm0",
                "vmovntps ymmword ptr [{p} + 0xe0], ymm0",
                "add {p}, 0x100",
                "dec {n:e}",
                "jnz 2b",
                p = inout(reg) dst => _,
                n = inout(reg) LINES / 4 => _,
                out("xmm0") _,
                options(nostack),
            );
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

    #[inline(always)]
    unsafe fn is_resident(history: &'static LocalKey<Cell<Residency>>, at: usize) -> bool {
        history
            .try_with(|cell| {
                let mut state = cell.get();
                let resident = state.next_call_is_resident(|| unsafe { load_ticks(at) } <= RESIDENT_TICKS);
                cell.set(state);
                resident
            })
            .unwrap_or(false)
    }

    #[inline(always)]
    fn slot_address(pool: usize, slot: u32) -> Option<usize> {
        (slot <= SLOT_LIMIT).then(|| pool.wrapping_add(slot as usize * SLOT_BYTES))
    }

    #[inline(always)]
    unsafe fn slot_is_resident(slot: usize) -> bool {
        unsafe { is_resident(&SLOT_RESIDENCY, slot.wrapping_add(SLOT_BYTES / 2)) }
    }

    #[target_feature(enable = "avx2")]
    unsafe extern "win64" fn zero_pool_slot(pool: usize, slot: u32) {
        let Some(dst) = slot_address(pool, slot) else {
            return;
        };
        unsafe {
            if slot_is_resident(dst) {
                zero_lines(dst, SLOT_LINES);
            } else {
                stream_lines::<SLOT_LINES>(dst);
                _mm_sfence();
            }
        }
    }

    fn host_supported() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
    }

    fn spec(rva: u32, func_key: &'static str, name: &'static str, func_ptr: usize) -> W5Spec {
        W5Spec {
            rva,
            func_key,
            group: LIVE,
            name,
            func_ptr,
            needs_image_base: false,
            return_abi: "void",
        }
    }

    fn build() -> Vec<W5Spec> {
        if !host_supported() {
            return Vec::new();
        }
        vec![
            spec(RVA_POW_BLOCK, "GAME+0x55d6280", "pow_block_256", pow_block_256 as *const () as usize),
            spec(RVA_SVF_2X, "GAME+0x5337000", "svf_oversample_128", svf_oversample_128 as *const () as usize),
            spec(RVA_FRAC_DELAY, "GAME+0x55d7930", "frac_delay_256", frac_delay_256 as *const () as usize),
            spec(RVA_ZERO_SLOT, "GAME+0x4d9f670", "zero_pool_slot", zero_pool_slot as *const () as usize),
        ]
    }

    static ENTRIES: LazyLock<Vec<W5Spec>> = LazyLock::new(build);

    pub(super) fn entries() -> &'static [W5Spec] {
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
                assert_eq!(e.return_abi, "void");
                assert!(!e.needs_image_base);
            }
            assert_eq!(list.len(), if host_supported() { 4 } else { 0 });
            assert_eq!(entries().len(), list.len());
        }

        #[test]
        fn residency_retries_cached_stores_and_backs_off_on_misses() {
            let mut state = Residency::UNKNOWN;
            let mut store_runs = |calls: usize, hit: bool| {
                let choices: Vec<bool> = (0..calls).map(|_| state.next_call_is_resident(|| hit)).collect();
                choices.chunk_by(|a, b| a == b).map(|run| (run[0], run.len())).collect::<Vec<_>>()
            };
            let backoff = [16, 32, 64, 128, 256, 512, 512].map(|streamed| [(false, streamed), (true, 1)]);
            assert_eq!(store_runs(1527, false), backoff.concat());
            assert_eq!(store_runs(160, true), [(true, 160)]);
            assert_eq!(store_runs(17, false), [(false, 16), (true, 1)]);
        }

        #[test]
        fn svf_privacy_guard_rejects_every_overlap() {
            let state = 0x10_0000usize;
            assert!(svf_state_is_private(state, 0x20_0000, 0x30_0000));
            assert!(svf_state_is_private(state, state + 0x790, state + 0x700 - 0x400));
            assert!(!svf_state_is_private(state, state + 0x700 - 0x1ff, 0x30_0000));
            assert!(!svf_state_is_private(state, 0x20_0000, state + 0x78f));
            assert!(!svf_state_is_private(usize::MAX - 0x100, 0x20_0000, 0x30_0000));
            assert!(!svf_state_is_private(state, usize::MAX - 0x10, 0x30_0000));
        }

        #[cfg(target_os = "linux")]
        mod retail {
            use super::*;
            use std::sync::{Mutex, MutexGuard, OnceLock};

            unsafe extern "C" {
                fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
                fn mprotect(addr: usize, len: usize, prot: i32) -> i32;
                fn munmap(addr: usize, len: usize) -> i32;
            }

            const DEFAULT_PE: &str = "./fixtures/re-db/scarlett.exe";
            const POW_PROLOGUE: &[u8] = &[0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00, 0xc5];
            const SVF_PROLOGUE: &[u8] = &[0x48, 0x83, 0xec, 0x28, 0xc5, 0xf8, 0x29, 0x7c];
            const DELAY_PROLOGUE: &[u8] = &[0x48, 0x83, 0xec, 0x28, 0xc4, 0xc2, 0x7d, 0x13];
            const SLOT_PROLOGUE: &[u8] = &[0x48, 0x83, 0xec, 0x28, 0x81, 0xfa, 0xfe, 0xff];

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

            fn session(rva: u32, prologue: &[u8]) -> Option<Session> {
                let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
                let Some(image) = IMAGE.get_or_init(load).as_ref() else {
                    eprintln!("retail PE absent; skipping");
                    return None;
                };
                if !host_supported() {
                    eprintln!("host lacks avx2/fma/f16c; skipping");
                    return None;
                }
                let at = rva as usize;
                assert!(at + prologue.len() < image.len);
                let live = unsafe { core::slice::from_raw_parts((image.base + at) as *const u8, prologue.len()) };
                assert_eq!(live, prologue, "retail bytes differ at {rva:#x}");
                Some(Session {
                    base: image.base,
                    _serial: serial,
                })
            }

            unsafe fn retail<T: Copy>(base: usize, rva: u32) -> T {
                assert_eq!(core::mem::size_of::<T>(), 8);
                unsafe { core::mem::transmute_copy(&(base + rva as usize)) }
            }

            struct Mxcsr(u32);

            impl Mxcsr {
                fn daz(on: bool) -> Self {
                    let mut saved = 0u32;
                    unsafe {
                        core::arch::asm!("stmxcsr [{}]", in(reg) &mut saved, options(nostack, preserves_flags));
                        let wanted = if on { saved | 0x8040 } else { saved & !0x8040 };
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

            struct Rng(u64);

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

                fn bits(&mut self) -> u32 {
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
                        0 => SPECIAL[self.below(16) as usize],
                        1 => self.next() as u32,
                        2 => (self.below(16) as f32 * 0.25).to_bits(),
                        _ => ((self.below(2_000_001) as f32 - 1_000_000.0) / 250_000.0).to_bits(),
                    }
                }

                fn audio(&mut self) -> u32 {
                    match self.below(4) {
                        0 => self.bits(),
                        _ => ((self.below(2_000_001) as f32 - 1_000_000.0) / 1_000_000.0).to_bits(),
                    }
                }
            }

            #[repr(C, align(64))]
            struct Arena<const N: usize>([u32; N]);

            fn arena<const N: usize>(rng: &mut Rng, fill: impl Fn(&mut Rng) -> u32) -> Box<Arena<N>> {
                let mut a = Box::new(Arena([0u32; N]));
                for v in a.0.iter_mut() {
                    *v = fill(rng);
                }
                a
            }

            type PowFn = unsafe extern "win64" fn(*mut f32, *const f32);

            #[test]
            fn pow_block_matches_retail_bitwise() {
                let Some(s) = session(RVA_POW_BLOCK, POW_PROLOGUE) else {
                    return;
                };
                let stock: PowFn = unsafe { retail(s.base, RVA_POW_BLOCK) };
                let mut rng = Rng(0x9e37_0000_55d6_2801);
                for round in 0..3000u64 {
                    let mode = round % 4;
                    let input: Box<Arena<272>> = arena(&mut rng, |r| match mode {
                        0 => r.bits(),
                        1 => r.audio(),
                        2 => ((r.below(4001) as f32) / 1000.0).to_bits(),
                        _ => (r.next() as u32) & 0x00ff_ffff | ((r.below(4) as u32) << 30),
                    });
                    let shift = 4 * rng.below(2) as usize;
                    let mut exps = [0u32; 8];
                    for v in exps.iter_mut() {
                        *v = match rng.below(5) {
                            0 => rng.bits(),
                            1 => ((rng.below(801) as f32 - 400.0) / 100.0).to_bits(),
                            _ => ((rng.below(1001) as f32) / 250.0).to_bits(),
                        };
                    }
                    let exp_at = rng.below(5) as usize;
                    let mut want = Arena(input.0);
                    let mut got = Arena(input.0);
                    {
                        let _csr = Mxcsr::daz(round % 2 == 1);
                        unsafe {
                            stock(want.0.as_mut_ptr().add(shift) as *mut f32, exps.as_ptr().add(exp_at.min(4)) as *const f32);
                            pow_block_256(got.0.as_mut_ptr().add(shift) as *mut f32, exps.as_ptr().add(exp_at.min(4)) as *const f32);
                        }
                    }
                    assert!(
                        want.0 == got.0,
                        "round {round}: first diff {:?}",
                        want.0.iter().zip(&got.0).position(|(a, b)| a != b)
                    );
                }
            }

            #[test]
            fn pow_block_reads_exponents_before_overwriting_an_aliased_block() {
                let Some(s) = session(RVA_POW_BLOCK, POW_PROLOGUE) else {
                    return;
                };
                let stock: PowFn = unsafe { retail(s.base, RVA_POW_BLOCK) };
                let mut rng = Rng(0x9e37_0000_55d6_2802);
                for round in 0..400u64 {
                    let input: Box<Arena<264>> = arena(&mut rng, |r| r.audio());
                    let at = 4 * rng.below(64) as usize;
                    let mut want = Arena(input.0);
                    let mut got = Arena(input.0);
                    unsafe {
                        stock(want.0.as_mut_ptr() as *mut f32, want.0.as_ptr().add(at) as *const f32);
                        pow_block_256(got.0.as_mut_ptr() as *mut f32, got.0.as_ptr().add(at) as *const f32);
                    }
                    assert!(want.0 == got.0, "round {round} alias {at}");
                }
            }

            type SvfFn = unsafe extern "win64" fn(*mut u8, *const f32, *mut f32);

            const SVF_WORDS: usize = 0x790 / 4 + 0x200 / 4 + 0x400 / 4 + 64;

            fn svf_layout(rng: &mut Rng, round: u64) -> (usize, usize, usize) {
                let state_bytes = 0x790;
                let input = state_bytes + 16 * rng.below(4) as usize;
                let output = input + 0x200 + 16 * rng.below(4) as usize;
                match round % 8 {
                    5 => (0, 0x700 - 0x100, output),
                    6 => (0, input, 0x700 + 16 * rng.below(8) as usize),
                    7 => (0, input, input + 16 * rng.below(16) as usize),
                    _ => (0, input, output),
                }
            }

            #[test]
            fn svf_oversample_matches_retail_bitwise() {
                let Some(s) = session(RVA_SVF_2X, SVF_PROLOGUE) else {
                    return;
                };
                let stock: SvfFn = unsafe { retail(s.base, RVA_SVF_2X) };
                let mut rng = Rng(0x5f00_0000_5337_0001);
                let (mut private, mut shared) = (0, 0);
                for round in 0..4000u64 {
                    let mode = round % 3;
                    let mut mem: Box<Arena<SVF_WORDS>> = arena(&mut rng, |r| match mode {
                        0 => r.bits(),
                        _ => r.audio(),
                    });
                    if mode == 2 {
                        for w in 0x700 / 4..0x750 / 4 {
                            mem.0[w] = ((rng.below(2001) as f32 - 1000.0) / 1100.0).to_bits();
                        }
                    }
                    let (state, input, output) = svf_layout(&mut rng, round);
                    let mut want = Arena(mem.0);
                    let mut got = Arena(mem.0);
                    let at = |a: &mut Arena<SVF_WORDS>, off: usize| unsafe { (a.0.as_mut_ptr() as *mut u8).add(off) };
                    if svf_state_is_private(at(&mut got, state) as usize, at(&mut got, input) as usize, at(&mut got, output) as usize) {
                        private += 1;
                    } else {
                        shared += 1;
                    }
                    {
                        let _csr = Mxcsr::daz(round % 2 == 1);
                        unsafe {
                            stock(at(&mut want, state), at(&mut want, input) as *const f32, at(&mut want, output) as *mut f32);
                            svf_oversample_128(at(&mut got, state), at(&mut got, input) as *const f32, at(&mut got, output) as *mut f32);
                        }
                    }
                    assert!(
                        want.0 == got.0,
                        "round {round} layout {:?}: first diff {:?}",
                        (state, input, output),
                        want.0.iter().zip(&got.0).position(|(a, b)| a != b)
                    );
                }
                assert!(private > 2500 && shared > 800, "private {private} shared {shared}");
            }

            type DelayFn = unsafe extern "win64" fn(*mut f32, f32, f32, *mut u16);

            #[test]
            fn frac_delay_matches_retail_bitwise() {
                let Some(s) = session(RVA_FRAC_DELAY, DELAY_PROLOGUE) else {
                    return;
                };
                let stock: DelayFn = unsafe { retail(s.base, RVA_FRAC_DELAY) };
                let mut rng = Rng(0xde1a_0000_55d7_9301);
                let mut taps = [0u32; 8];
                for round in 0..6000u64 {
                    let mode = round % 3;
                    let mem: Box<Arena<264>> = arena(&mut rng, |r| match mode {
                        0 => r.bits(),
                        _ => r.audio(),
                    });
                    let delay = match rng.below(6) {
                        0 => f32::from_bits(rng.bits()),
                        1 => (rng.below(64) as f32) - 32.0,
                        2 => -((rng.below(80_000) as f32) / 1000.0),
                        3 => (rng.below(4_000_000_000) as f32) * 4.0,
                        _ => (rng.below(80_000) as f32) / 1000.0,
                    };
                    let gain = match rng.below(4) {
                        0 => f32::from_bits(rng.bits()),
                        _ => (rng.below(2001) as f32 - 1000.0) / 1000.0,
                    };
                    let mut ring = [0u16; 8];
                    for h in ring.iter_mut() {
                        *h = match rng.below(4) {
                            0 => rng.next() as u16,
                            _ => [0x3c00u16, 0xbc00, 0x3800, 0x0000, 0x8000, 0x0001, 0x7c00, 0x7e01][rng.below(8) as usize] ^ (rng.below(64) as u16),
                        };
                    }
                    let shift = rng.below(4) as usize;
                    let mut want = Arena(mem.0);
                    let mut got = Arena(mem.0);
                    let mut want_ring = ring;
                    let mut got_ring = ring;
                    {
                        let _csr = Mxcsr::daz(round % 2 == 1);
                        unsafe {
                            stock(want.0.as_mut_ptr().add(shift) as *mut f32, delay, gain, want_ring.as_mut_ptr());
                            frac_delay_256(got.0.as_mut_ptr().add(shift) as *mut f32, delay, gain, got_ring.as_mut_ptr());
                        }
                    }
                    let d = if 0.0f32 > delay { -delay } else { delay };
                    let whole = if d.is_nan() || d.abs() >= 2_147_483_648.0 { i32::MIN } else { d as i32 };
                    taps[(whole & 7) as usize] += 1;
                    assert!(
                        want.0 == got.0 && want_ring == got_ring,
                        "round {round} delay {:#x} gain {:#x}: first diff {:?} ring {:?} vs {:?}",
                        delay.to_bits(),
                        gain.to_bits(),
                        want.0.iter().zip(&got.0).position(|(a, b)| a != b),
                        want_ring,
                        got_ring
                    );
                }
                assert!(taps.iter().all(|&n| n > 300), "tap coverage {taps:?}");
            }

            type SlotFn = unsafe extern "win64" fn(usize, u32);

            const POOL_SLOTS: usize = 24;

            fn choose_stores(round: u64) {
                let state = match round % 3 {
                    0 => Residency::UNKNOWN,
                    pick => Residency {
                        calls_until_review: 1,
                        resident: pick == 1,
                        ..Residency::UNKNOWN
                    },
                };
                SLOT_RESIDENCY.set(state);
            }

            #[test]
            fn zero_pool_slot_matches_retail() {
                let Some(s) = session(RVA_ZERO_SLOT, SLOT_PROLOGUE) else {
                    return;
                };
                let stock: SlotFn = unsafe { retail(s.base, RVA_ZERO_SLOT) };
                let mut rng = Rng(0x2e40_0000_4d9f_6701);
                for round in 0..2000u64 {
                    let pool: Box<Arena<{ POOL_SLOTS * 256 }>> = arena(&mut rng, |r| r.next() as u32);
                    let slot = match rng.below(6) {
                        0 => [0xffffu32, 0x1_0000, 0xffff_ffff, 0x8000_0000][rng.below(4) as usize],
                        _ => rng.below(POOL_SLOTS as u64) as u32,
                    };
                    let mut want = Arena(pool.0);
                    let mut got = Arena(pool.0);
                    choose_stores(round);
                    unsafe {
                        stock(want.0.as_mut_ptr() as usize, slot);
                        zero_pool_slot(got.0.as_mut_ptr() as usize, slot);
                    }
                    assert!(want.0 == got.0, "round {round} slot {slot:#x}");
                }
            }

            const PAGE: usize = 4096;

            struct Guarded {
                map: usize,
                len: usize,
            }

            impl Guarded {
                fn new(len: usize) -> Self {
                    assert_eq!(len % PAGE, 0);
                    let map = unsafe { mmap(0, len + 2 * PAGE, 3, 0x22, -1, 0) };
                    assert_ne!(map as isize, -1, "mmap failed");
                    for guard in [map, map + PAGE + len] {
                        assert_eq!(unsafe { mprotect(guard, PAGE, 0) }, 0);
                    }
                    Self { map, len }
                }

                fn base(&self) -> usize {
                    self.map + PAGE
                }

                #[allow(clippy::mut_from_ref)]
                fn bytes(&self) -> &mut [u8] {
                    unsafe { core::slice::from_raw_parts_mut(self.base() as *mut u8, self.len) }
                }
            }

            impl Drop for Guarded {
                fn drop(&mut self) {
                    unsafe { munmap(self.map, self.len + 2 * PAGE) };
                }
            }

            #[test]
            fn slot_zeroing_stays_inside_guard_pages() {
                let Some(s) = session(RVA_ZERO_SLOT, SLOT_PROLOGUE) else {
                    return;
                };
                let stock_slot: SlotFn = unsafe { retail(s.base, RVA_ZERO_SLOT) };
                let (want, got) = (Guarded::new(2 * PAGE), Guarded::new(2 * PAGE));
                let last = (2 * PAGE / SLOT_BYTES - 1) as u16;
                for (round, slot) in (0..6).map(|round| (round, [0, last][round as usize % 2])) {
                    choose_stores(round);
                    want.bytes().fill(0xa5);
                    got.bytes().fill(0xa5);
                    unsafe {
                        stock_slot(want.base(), slot as u32);
                        zero_pool_slot(got.base(), slot as u32);
                    }
                    assert!(want.bytes() == got.bytes(), "slot {slot}");
                }
            }

            const BENCH_BYTES: usize = 256 << 20;
            const POOL_BYTES: usize = 64 << 20;

            #[derive(Clone, Copy, PartialEq)]
            enum Placement {
                Cold,
                L1Dirty,
                L3Dirty,
                Streaming,
                Untouched,
            }

            struct Bench {
                memory: Guarded,
                pool: usize,
                slot: u32,
                rng: Rng,
                arm: String,
                base: usize,
                residency: Residency,
            }

            impl Bench {
                fn new(base: usize, arm: &str) -> Self {
                    let memory = Guarded::new(BENCH_BYTES);
                    memory.bytes().fill(1);
                    Self {
                        pool: memory.base(),
                        memory,
                        slot: 0,
                        rng: Rng(0x2e40_0000_4d9f_7001),
                        arm: arm.to_owned(),
                        base,
                        residency: match arm {
                            "cached" => Residency {
                                calls_until_review: u32::MAX,
                                resident: true,
                                ..Residency::UNKNOWN
                            },
                            _ => Residency::UNKNOWN,
                        },
                    }
                }

                fn aim(&mut self) {
                    self.pool = self.memory.base() + self.rng.below((BENCH_BYTES / POOL_BYTES) as u64) as usize * POOL_BYTES;
                    self.slot = self.rng.below(SLOT_LIMIT as u64) as u32;
                }

                fn settle(&mut self, placement: Placement) {
                    let slot = self.pool + self.slot as usize * SLOT_BYTES;
                    let lines = (slot..slot + SLOT_BYTES).step_by(LINE_BYTES);
                    unsafe {
                        match placement {
                            Placement::Cold => {
                                lines.for_each(|at| core::arch::asm!("clflushopt [{}]", in(reg) at, options(nostack, preserves_flags)));
                            }
                            Placement::L1Dirty | Placement::L3Dirty => lines.for_each(|at| (at as *mut u8).write_volatile(1)),
                            Placement::Streaming | Placement::Untouched => {}
                        }
                        if placement == Placement::L3Dirty {
                            let sweep = self.memory.base() + self.rng.below(200) as usize * (1 << 20);
                            for at in (sweep..sweep + (1 << 20)).step_by(LINE_BYTES) {
                                (at as *const u8).read_volatile();
                            }
                        }
                        _mm_mfence();
                    }
                }

                #[inline(always)]
                unsafe fn call(&self) {
                    unsafe {
                        match self.arm.as_str() {
                            "none" => {}
                            "stock" => retail::<SlotFn>(self.base, RVA_ZERO_SLOT)(self.pool, self.slot),
                            "rust" | "cached" => zero_pool_slot(self.pool, self.slot),
                            other => panic!("unknown bench arm {other}"),
                        }
                    }
                }

                fn measure(&mut self, placement: Placement) -> f64 {
                    SLOT_RESIDENCY.set(self.residency);
                    let ns = match placement {
                        Placement::Streaming => self.streaming_frame(),
                        _ => self.sample(placement),
                    };
                    self.residency = SLOT_RESIDENCY.get();
                    ns
                }

                fn sample(&mut self, placement: Placement) -> f64 {
                    if placement != Placement::Untouched {
                        self.aim();
                    }
                    self.settle(placement);
                    let start = std::time::Instant::now();
                    unsafe {
                        self.call();
                        _mm_mfence();
                    }
                    start.elapsed().as_secs_f64() * 1e9
                }

                fn streaming_frame(&mut self) -> f64 {
                    const CALLS: usize = 1950;
                    let sweep = self.memory.base() + self.rng.below(2) as usize * (96 << 20);
                    for at in (sweep..sweep + (96 << 20)).step_by(LINE_BYTES) {
                        unsafe { (at as *mut u8).write_volatile(1) };
                    }
                    unsafe { _mm_mfence() };
                    let start = std::time::Instant::now();
                    for _ in 0..CALLS {
                        self.aim();
                        unsafe { self.call() };
                    }
                    unsafe { _mm_mfence() };
                    start.elapsed().as_secs_f64() * 1e9 / CALLS as f64
                }
            }

            struct PerfControl {
                command: std::fs::File,
                ack: std::fs::File,
            }

            impl PerfControl {
                fn open() -> Self {
                    let fifo = |name: &str| std::env::var(name).unwrap();
                    Self {
                        command: std::fs::OpenOptions::new().write(true).open(fifo("LARP_W5_PERF_CTL")).unwrap(),
                        ack: std::fs::File::open(fifo("LARP_W5_PERF_ACK")).unwrap(),
                    }
                }

                fn command(&mut self, name: &str) {
                    use std::io::{Read, Write};
                    writeln!(self.command, "{name}").unwrap();
                    let mut reply = [0u8; 5];
                    self.ack.read_exact(&mut reply).unwrap();
                    assert!(reply.starts_with(b"ack"), "perf refused {name}");
                }
            }

            fn interquartile_mean(samples: &mut [f64]) -> f64 {
                samples.sort_unstable_by(f64::total_cmp);
                let middle = &samples[samples.len() / 4..samples.len() * 3 / 4];
                middle.iter().sum::<f64>() / middle.len() as f64
            }

            #[test]
            #[ignore = "timing and PMU bench; run alone on a pinned core"]
            fn zeroing_residency_bench() {
                let Some(s) = session(RVA_ZERO_SLOT, SLOT_PROLOGUE) else {
                    return;
                };
                if let Ok(spec) = std::env::var("LARP_W5_PMU") {
                    let mut fields = spec.split(':');
                    let arm = fields.next().unwrap();
                    let placement = match fields.next().unwrap() {
                        "cold" => Placement::Cold,
                        "l1" => Placement::L1Dirty,
                        "stream" => Placement::Streaming,
                        other => panic!("unknown placement {other}"),
                    };
                    let calls: usize = fields.next().unwrap().parse().unwrap();
                    let mut bench = Bench::new(s.base, arm);
                    SLOT_RESIDENCY.set(bench.residency);
                    let mut counters = PerfControl::open();
                    counters.command("enable");
                    for _ in 0..calls {
                        bench.aim();
                        bench.settle(placement);
                        unsafe {
                            bench.call();
                            _mm_mfence();
                        }
                    }
                    counters.command("disable");
                    return;
                }
                println!("placement,noop_ns,stock_ns,cached_ns,rust_ns,cached_x,rust_x");
                let mut arms = ["none", "stock", "cached", "rust"].map(|arm| Bench::new(s.base, arm));
                for (name, placement, rounds) in [
                    ("cold", Placement::Cold, 2000),
                    ("l1_dirty", Placement::L1Dirty, 2000),
                    ("l3_dirty", Placement::L3Dirty, 600),
                    ("streaming", Placement::Streaming, 60),
                    ("untouched", Placement::Untouched, 4000),
                ] {
                    let mut samples = [const { Vec::new() }; 4];
                    for round in 0..rounds {
                        for step in 0..4 {
                            let arm = if round % 2 == 0 { step } else { 3 - step };
                            samples[arm].push(arms[arm].measure(placement));
                        }
                    }
                    let [noop, stock, cached, rust] = samples.each_mut().map(|v| interquartile_mean(v));
                    println!(
                        "{name},{noop:.1},{stock:.1},{cached:.1},{rust:.1},{:.3},{:.3}",
                        (stock - noop) / (cached - noop),
                        (stock - noop) / (rust - noop)
                    );
                }
            }
        }
    }
}
