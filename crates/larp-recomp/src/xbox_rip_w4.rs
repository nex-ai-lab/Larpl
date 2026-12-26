//! Production Xbox (`scarlett.exe`) rip-out Wave 4 (live `.lsnap2`-captured compute targets).

#[derive(Debug, Clone, Copy)]
pub struct W4Spec {
    pub rva: u32,
    pub func_key: &'static str,
    pub group: &'static str,
    pub name: &'static str,
    pub func_ptr: usize,
    pub needs_image_base: bool,
    /// One of: "void", "u8", "u16", "u32", "u64", "f32", "f64", "xmm128"
    pub return_abi: &'static str,
}

/// Wave 4 registry of bit-exact retail replacements; empty off x86_64.
pub fn raw_entries() -> &'static [W4Spec] {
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
    use super::W4Spec;
    use core::arch::x86_64::*;
    use std::sync::LazyLock;

    const LIVE: &str = "wave4_live";

    const RVA_HIZ_MIN: u32 = 0x55baf60;
    const RVA_IIR_BLOCK4: u32 = 0x4dcd580;
    const RVA_BUCKET_FIND: u32 = 0x4e4f4f0;

    const KEY_MASK: u32 = 0x0fff_ffff;
    const BUCKETS: u32 = 503;
    const SENTINEL_BUCKET: u32 = 0xbd;
    const BUCKET_STRIDE: usize = 160;
    const ITEM_STRIDE: usize = 28;

    #[inline(always)]
    unsafe fn rd<T: Copy>(base: usize, off: usize) -> T {
        unsafe { (base.wrapping_add(off) as *const T).read_unaligned() }
    }

    unsafe extern "win64" fn find_bucket_item(table: usize, key: u32) -> usize {
        unsafe {
            let key = key & KEY_MASK;
            let bucket = if key == KEY_MASK { SENTINEL_BUCKET } else { key % BUCKETS };
            let slot = table
                .wrapping_add(bucket as usize * BUCKET_STRIDE)
                .wrapping_add((rd::<u32>(table, 0x14) as usize) << 4);
            let count = rd::<u32>(slot, 0x24) as usize;
            if count == 0 {
                return 0;
            }
            let mut item: usize = rd(slot, 0x28);
            for _ in 0..count {
                if rd::<u32>(item, 0) & KEY_MASK == key {
                    return item;
                }
                item = item.wrapping_add(ITEM_STRIDE);
            }
            0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn iir_block4_256(samples: *mut f32, gain: f32, pole: f32, state: *mut [f32; 4]) {
        unsafe {
            let mut spill = [_mm_setzero_ps(); 2];
            core::arch::asm!(
                "mov eax, 0x80000000",
                "vmovd xmm8, eax",
                "vbroadcastss xmm8, xmm8",
                "vxorps xmm3, xmm3, xmm3",
                "vxorps xmm5, xmm5, xmm5",
                "vmovaps xmm4, xmm2",
                "vmovaps xmm13, xmm2",
                "vmovaps xmm15, xmm2",
                "vmovaps xmm12, xmm2",
                "vmovaps xmm14, xmm2",
                "xor eax, eax",
                "vfnmsub213ss xmm3, xmm2, xmm3",
                "{{vex3}} vmulss xmm7, xmm2, xmm5",
                "vfmsub213ss xmm13, xmm1, xmm5",
                "vfnmsub213ss xmm15, xmm2, xmm5",
                "vfmsub213ss xmm4, xmm7, xmm5",
                "vsubss xmm7, xmm1, xmm7",
                "{{vex3}} vmulss xmm9, xmm3, xmm2",
                "{{vex3}} vmulss xmm13, xmm13, xmm2",
                "{{vex3}} vmulss xmm15, xmm15, xmm2",
                "vfmsub213ss xmm12, xmm7, xmm5",
                "vxorps xmm0, xmm8, xmm2",
                "vxorps xmm11, xmm8, xmm7",
                "vsubss xmm6, xmm1, xmm9",
                "vmovaps xmmword ptr [rdx + 0x10], xmm0",
                "{{vex3}} vmulss xmm11, xmm11, xmm2",
                "vxorps xmm10, xmm8, xmm6",
                "vxorps xmm8, xmm8, xmm1",
                "{{vex3}} vmulss xmm12, xmm12, xmm2",
                "{{vex3}} vmulss xmm0, xmm10, xmm2",
                "{{vex3}} vmulss xmm8, xmm8, xmm2",
                "vmovaps xmmword ptr [rdx], xmm0",
                "{{vex3}} vmulss xmm0, xmm2, xmm2",
                "vfmsub213ss xmm14, xmm8, xmm5",
                "vfmsub231ss xmm5, xmm0, xmm2",
                "{{vex3}} vmulss xmm14, xmm14, xmm2",
                "{{vex3}} vmulss xmm10, xmm5, xmm2",
                "vmovaps xmm5, xmm2",
                "vbroadcastss xmm2, dword ptr [r9]",
                "vfmadd213ss xmm5, xmm9, xmm1",
                "vinsertps xmm9, xmm11, xmm12, 0x1c",
                "vinsertps xmm12, xmm0, xmm3, 0x1d",
                "vinsertps xmm1, xmm1, xmm8, 0x10",
                "vinsertps xmm3, xmm12, xmm4, 0x20",
                "vinsertps xmm4, xmm12, xmm6, 0x20",
                "vinsertps xmm4, xmm4, dword ptr [rdx], 0x30",
                "vinsertps xmm1, xmm1, xmm13, 0x20",
                "vinsertps xmm1, xmm1, xmm14, 0x30",
                "vinsertps xmm3, xmm3, xmm5, 0x30",
                "vxorps xmm5, xmm5, xmm5",
                "vblendps xmm5, xmm5, xmm7, 0x1",
                "vmovaps xmm7, xmmword ptr [rdx + 0x10]",
                "vshufps xmm5, xmm5, xmm9, 0x41",
                "vinsertps xmm0, xmm7, xmm0, 0x1c",
                "vinsertps xmm0, xmm0, xmm15, 0x20",
                "vinsertps xmm0, xmm0, xmm10, 0x30",
                "vshufps xmm10, xmm0, xmm0, 0xff",
                "2:",
                "vbroadcastss xmm9, dword ptr [rcx + rax + 0xc]",
                "vbroadcastss xmm8, dword ptr [rcx + rax + 0x8]",
                "vbroadcastss xmm7, dword ptr [rcx + rax + 0x4]",
                "vbroadcastss xmm6, dword ptr [rcx + rax]",
                "{{vex3}} vmulps xmm9, xmm9, xmm3",
                "vfmadd231ps xmm9, xmm4, xmm8",
                "vfmadd231ps xmm9, xmm5, xmm7",
                "vfmadd231ps xmm9, xmm1, xmm6",
                "vshufps xmm11, xmm9, xmm9, 0xff",
                "vfmadd231ps xmm9, xmm0, xmm2",
                "vfmadd231ps xmm11, xmm10, xmm2",
                "vmovaps xmmword ptr [rcx + rax], xmm9",
                "vmovaps xmm2, xmm11",
                "add rax, 0x10",
                "cmp eax, 0x400",
                "jne 2b",
                "vmovaps xmmword ptr [r9], xmm2",
                in("rcx") samples,
                in("rdx") spill.as_mut_ptr(),
                in("r9") state,
                inout("xmm1") gain => _,
                inout("xmm2") pole => _,
                out("rax") _,
                out("xmm0") _,
                out("xmm3") _,
                out("xmm4") _,
                out("xmm5") _,
                out("xmm6") _,
                out("xmm7") _,
                out("xmm8") _,
                out("xmm9") _,
                out("xmm10") _,
                out("xmm11") _,
                out("xmm12") _,
                out("xmm13") _,
                out("xmm14") _,
                out("xmm15") _,
                options(nostack),
            );
        }
    }

    #[derive(Clone, Copy)]
    struct Grid {
        src: *const f32,
        dst: *mut f32,
        aux: *mut f32,
        w: i32,
        h: i32,
        hw: i32,
        hh: i32,
        aux_stride: u32,
    }

    #[inline(always)]
    unsafe fn texel(src: *const f32, idx: i32) -> __m128 {
        unsafe { _mm_load_ss(src.wrapping_offset(idx as isize)) }
    }

    #[inline(always)]
    unsafe fn min2(a: __m128, b: __m128) -> __m128 {
        unsafe { _mm_min_ss(a, b) }
    }

    #[inline(always)]
    fn clamp_to(v: i32, limit: i32) -> i32 {
        if v < limit { v } else { limit }
    }

    #[inline(always)]
    unsafe fn put(base: *mut f32, idx: u32, v: __m128) {
        unsafe { _mm_store_ss(base.wrapping_add(idx as usize), v) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hiz_min_exact(g: Grid) {
        unsafe {
            let Grid { src, dst, aux, w, h, hw, hh, aux_stride } = g;
            let two_hw = hw.wrapping_mul(2);
            let two_hh = (hh as u32).wrapping_mul(2);
            let two_w = (w as u32).wrapping_mul(2);
            let odd_w = two_hw < w;
            let odd_h = (two_hh as i32) < h;
            let mut y: u32 = 0;
            let mut row0: u32 = 0;
            let mut dst_row: u32 = 0;
            let mut row2: u32 = two_w;
            loop {
                let r0p = src.wrapping_offset(row0 as i32 as isize);
                let r1p = src.wrapping_offset(clamp_to(y.wrapping_add(1) as i32, h).wrapping_mul(w) as isize);
                let r0off = (y as i32).wrapping_mul(w);
                let r1off = clamp_to((y | 1) as i32, h).wrapping_mul(w);
                let aux_row = clamp_to((y >> 1) as i32, hh).wrapping_mul(aux_stride as i32);
                let y2 = y.wrapping_add(2);
                let r2off = (y2 as i32).wrapping_mul(w);
                let mut x: isize = 0;
                let mut i: i32 = 0;
                loop {
                    let x1 = clamp_to((x as i32).wrapping_add(1), w);
                    let next = x.wrapping_add(2);
                    let a1 = texel(src, x1.wrapping_add(r0off));
                    let a2 = _mm_load_ss(r1p.wrapping_offset(x));
                    let a3 = texel(src, x1.wrapping_add(r1off));
                    let a0 = _mm_load_ss(r0p.wrapping_offset(x));
                    let m = min2(min2(a0, a1), min2(a2, a3));
                    let v = if odd_w {
                        let x2 = clamp_to(next as i32, w);
                        if !odd_h {
                            min2(min2(m, texel(src, x2.wrapping_add(r0off))), min2(a2, texel(src, x2.wrapping_add(r1off))))
                        } else {
                            let r2x = (x as i32).wrapping_add(row2 as i32);
                            let t = min2(
                                min2(texel(src, x2.wrapping_add(r0off)), texel(src, x2.wrapping_add(r1off))),
                                min2(texel(src, r2x), texel(src, x1.wrapping_add(r2off))),
                            );
                            min2(min2(texel(src, r2off.wrapping_add(x2)), t), m)
                        }
                    } else if odd_h {
                        let r2x = (x as i32).wrapping_add(row2 as i32);
                        min2(min2(m, a1), min2(texel(src, r2x), texel(src, x1.wrapping_add(r2off))))
                    } else {
                        m
                    };
                    put(dst, dst_row.wrapping_add(i as u32), v);
                    if !aux.is_null() {
                        put(aux, clamp_to(i, hw).wrapping_add(aux_row) as u32, v);
                    }
                    i = i.wrapping_add(1);
                    x = next;
                    if (next as i32) >= two_hw {
                        break;
                    }
                }
                dst_row = dst_row.wrapping_add(hw as u32);
                row0 = row0.wrapping_add(two_w);
                row2 = row2.wrapping_add(two_w);
                y = y2;
                if y2 >= two_hh {
                    return;
                }
            }
        }
    }

    fn byte_span(base: usize, floats: u64) -> Option<(usize, usize)> {
        let end = (base as u64).checked_add(floats.checked_mul(4)?)?;
        Some((base, usize::try_from(end).ok()?))
    }

    fn disjoint(a: (usize, usize), b: (usize, usize)) -> bool {
        a.1 <= b.0 || b.1 <= a.0
    }

    fn even_grid_is_vectorizable(g: &Grid) -> bool {
        let Grid { src, dst, aux, w, h, hw, hh, aux_stride } = *g;
        if w < 2 || h < 2 || w & 1 != 0 || h & 1 != 0 || (w as i64) * (h as i64) > i32::MAX as i64 {
            return false;
        }
        let Some(src_span) = byte_span(src as usize, w as u64 * h as u64) else {
            return false;
        };
        let Some(dst_span) = byte_span(dst as usize, hw as u64 * hh as u64) else {
            return false;
        };
        if !disjoint(src_span, dst_span) {
            return false;
        }
        if aux.is_null() {
            return true;
        }
        let aux_floats = (hh as u64 - 1) * aux_stride as u64 + hw as u64;
        if aux_floats > u32::MAX as u64 {
            return false;
        }
        byte_span(aux as usize, aux_floats).is_some_and(|aux_span| disjoint(aux_span, src_span) && disjoint(aux_span, dst_span))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn min_quad_8(r0: *const f32, r1: *const f32) -> __m256 {
        unsafe {
            let lo0 = _mm256_loadu_ps(r0);
            let hi0 = _mm256_loadu_ps(r0.add(8));
            let lo1 = _mm256_loadu_ps(r1);
            let hi1 = _mm256_loadu_ps(r1.add(8));
            let top = _mm256_min_ps(_mm256_shuffle_ps::<0x88>(lo0, hi0), _mm256_shuffle_ps::<0xdd>(lo0, hi0));
            let bottom = _mm256_min_ps(_mm256_shuffle_ps::<0x88>(lo1, hi1), _mm256_shuffle_ps::<0xdd>(lo1, hi1));
            let scrambled = _mm256_min_ps(top, bottom);
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(scrambled)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hiz_min_even(g: Grid) {
        unsafe {
            let Grid { src, dst, aux, w, hw, hh, aux_stride, .. } = g;
            let (w, hw, hh) = (w as usize, hw as usize, hh as usize);
            let blocks = hw / 8;
            for k in 0..hh {
                let r0 = src.add(2 * k * w);
                let r1 = r0.add(w);
                let out = dst.add(k * hw);
                let side = if aux.is_null() { aux } else { aux.add((k as u32).wrapping_mul(aux_stride) as usize) };
                for b in 0..blocks {
                    let m = min_quad_8(r0.add(16 * b), r1.add(16 * b));
                    _mm256_storeu_ps(out.add(8 * b), m);
                    if !side.is_null() {
                        _mm256_storeu_ps(side.add(8 * b), m);
                    }
                }
                for i in blocks * 8..hw {
                    let x = 2 * i;
                    let m = min2(
                        min2(_mm_load_ss(r0.add(x)), _mm_load_ss(r0.add(x + 1))),
                        min2(_mm_load_ss(r1.add(x)), _mm_load_ss(r1.add(x + 1))),
                    );
                    _mm_store_ss(out.add(i), m);
                    if !side.is_null() {
                        _mm_store_ss(side.add(i), m);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn half_extent(v: i32) -> i32 {
        let half = v >> 1;
        if half < 2 { 1 } else { half }
    }

    #[inline(always)]
    unsafe fn retail_udiv(num: u32, den: u32) -> u32 {
        let quotient: u32;
        unsafe {
            core::arch::asm!(
                "div {den:e}",
                den = in(reg) den,
                inout("eax") num => quotient,
                inout("edx") 0u32 => _,
                options(pure, nomem, nostack),
            );
        }
        quotient
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn hiz_min_downsample(
        src: *const f32,
        dst: *mut f32,
        w: i32,
        h: i32,
        aux: *mut f32,
        aux_num: u32,
        aux_den: u32,
    ) {
        unsafe {
            let grid = Grid {
                src,
                dst,
                aux,
                w,
                h,
                hw: half_extent(w),
                hh: half_extent(h),
                aux_stride: retail_udiv(aux_num, aux_den),
            };
            if even_grid_is_vectorizable(&grid) {
                hiz_min_even(grid);
            } else {
                hiz_min_exact(grid);
            }
        }
    }

    fn host_supported() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    fn spec(rva: u32, func_key: &'static str, name: &'static str, func_ptr: usize, return_abi: &'static str) -> W4Spec {
        W4Spec {
            rva,
            func_key,
            group: LIVE,
            name,
            func_ptr,
            needs_image_base: false,
            return_abi,
        }
    }

    fn build() -> Vec<W4Spec> {
        let mut out = vec![
            spec(RVA_BUCKET_FIND, "GAME+0x4e4f4f0", "find_bucket_item_mod503", find_bucket_item as *const () as usize, "u64"),
        ];
        if host_supported() {
            out.push(spec(RVA_HIZ_MIN, "GAME+0x55baf60", "hiz_min_downsample_2x2", hiz_min_downsample as *const () as usize, "void"));
            out.push(spec(RVA_IIR_BLOCK4, "GAME+0x4dcd580", "iir_block4_256", iir_block4_256 as *const () as usize, "void"));
        }
        out
    }

    static ENTRIES: LazyLock<Vec<W4Spec>> = LazyLock::new(build);

    pub(super) fn entries() -> &'static [W4Spec] {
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
            assert_eq!(list.len(), if host_supported() { 3 } else { 1 });
            assert_eq!(entries().len(), list.len());
        }

        #[cfg(target_os = "linux")]
        mod retail {
            use super::*;
            use std::sync::{Mutex, MutexGuard, OnceLock};

            unsafe extern "C" {
                fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
            }

            const DEFAULT_PE: &str = "./fixtures/re-db/scarlett.exe";
            const HIZ_PROLOGUE: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53];
            const IIR_PROLOGUE: &[u8] = &[0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00];
            const BUCKET_PROLOGUE: &[u8] = &[0x56, 0x81, 0xe2, 0xff, 0xff, 0xff, 0x0f];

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
            }

            type HizFn = unsafe extern "win64" fn(*const f32, *mut f32, i32, i32, *mut f32, u32, u32);

            struct HizCase {
                w: i32,
                h: i32,
                num: u32,
                den: u32,
                with_aux: bool,
                alias: u8,
                daz: bool,
            }

            fn run_hiz(f: HizFn, c: &HizCase, arena: &[u32]) -> Vec<u32> {
                let mut mem = arena.to_vec();
                let pad = 64usize;
                let src_len = (c.w.max(0) as usize + 4) * (c.h.max(0) as usize + 4) + pad;
                let hw = half_extent(c.w) as usize;
                let hh = half_extent(c.h) as usize;
                let dst_len = hw * hh + pad;
                let base = mem.as_mut_ptr();
                let src = unsafe { base.add(pad) };
                let (dst, aux) = match c.alias {
                    1 => (src, unsafe { base.add(pad + src_len + dst_len) }),
                    2 => (unsafe { base.add(pad + src_len) }, unsafe { base.add(pad + src_len + 1) }),
                    3 => (unsafe { base.add(pad + src_len) }, unsafe { src.add(3) }),
                    _ => (unsafe { base.add(pad + src_len) }, unsafe { base.add(pad + src_len + dst_len) }),
                };
                let aux = if c.with_aux { aux } else { core::ptr::null_mut() };
                let _csr = Mxcsr::daz(c.daz);
                unsafe { f(src as *const f32, dst as *mut f32, c.w, c.h, aux as *mut f32, c.num, c.den) };
                mem
            }

            fn hiz_arena(rng: &mut Rng, w: i32, h: i32, num: u32, den: u32) -> Vec<u32> {
                let pad = 64usize;
                let src_len = (w.max(0) as usize + 4) * (h.max(0) as usize + 4) + pad;
                let hw = half_extent(w) as usize;
                let hh = half_extent(h) as usize;
                let stride = (num / den) as usize;
                let aux_len = hh * (stride + hw) + hw + pad;
                (0..pad + src_len + hw * hh + pad + aux_len).map(|_| rng.bits()).collect()
            }

            fn extent(rng: &mut Rng) -> i32 {
                match rng.below(6) {
                    0 => rng.below(6) as i32,
                    1 => 2 + 2 * rng.below(12) as i32,
                    2 => 3 + 2 * rng.below(12) as i32,
                    _ => 2 * (8 + rng.below(80) as i32),
                }
            }

            #[test]
            fn hiz_min_downsample_matches_retail_bitwise() {
                let Some(s) = session(RVA_HIZ_MIN, HIZ_PROLOGUE) else {
                    return;
                };
                if !host_supported() {
                    return;
                }
                let stock: HizFn = unsafe { retail(s.base, RVA_HIZ_MIN) };
                let mut rng = Rng(0x41a5_0000_5baf_6001);
                let mut fast = 0;
                let mut exact = 0;
                for round in 0..3000u64 {
                    let w = extent(&mut rng);
                    let h = extent(&mut rng);
                    let den = 1 + rng.below(4) as u32;
                    let num = rng.below(4 * (half_extent(w) as u64 + 3)) as u32;
                    let case = HizCase {
                        w,
                        h,
                        num,
                        den,
                        with_aux: rng.below(3) != 0,
                        alias: if rng.below(6) == 0 { 1 + rng.below(3) as u8 } else { 0 },
                        daz: round % 2 == 1,
                    };
                    let arena = hiz_arena(&mut rng, w, h, num, den);
                    let want = run_hiz(stock, &case, &arena);
                    let got = run_hiz(hiz_min_downsample, &case, &arena);
                    assert!(
                        want == got,
                        "round {round} w {w} h {h} num {num} den {den} aux {} alias {} daz {} first diff {:?}",
                        case.with_aux,
                        case.alias,
                        case.daz,
                        want.iter().zip(&got).position(|(a, b)| a != b)
                    );
                    let pad = 64usize;
                    let src_len = (w.max(0) as usize + 4) * (h.max(0) as usize + 4) + pad;
                    let probe = Grid {
                        src: (pad * 4) as *const f32,
                        dst: if case.alias == 1 { (pad * 4) as *mut f32 } else { ((pad + src_len) * 4) as *mut f32 },
                        aux: core::ptr::null_mut(),
                        w,
                        h,
                        hw: half_extent(w),
                        hh: half_extent(h),
                        aux_stride: num / den,
                    };
                    if case.alias == 0 && even_grid_is_vectorizable(&probe) {
                        fast += 1;
                    } else {
                        exact += 1;
                    }
                }
                eprintln!("hiz paths fast {fast} exact {exact}");
                assert!(fast > 800 && exact > 800, "fast {fast} exact {exact}");
            }

            #[repr(C, align(32))]
            struct Block([u32; 260]);

            #[repr(C, align(16))]
            struct State([u32; 4]);

            type IirFn = unsafe extern "win64" fn(*mut f32, f32, f32, *mut [f32; 4]);

            #[test]
            fn iir_block4_matches_retail_bitwise() {
                let Some(s) = session(RVA_IIR_BLOCK4, IIR_PROLOGUE) else {
                    return;
                };
                if !host_supported() {
                    return;
                }
                let stock: IirFn = unsafe { retail(s.base, RVA_IIR_BLOCK4) };
                let mut rng = Rng(0x11b4_0000_4dcd_5801);
                for round in 0..4000u64 {
                    let mut input = Block([0; 260]);
                    for v in input.0.iter_mut() {
                        *v = match round % 3 {
                            0 => ((rng.below(2001) as f32 - 1000.0) / 1000.0).to_bits(),
                            1 if round % 4 == 2 => (rng.below(2) as u32) << 31,
                            _ => rng.bits(),
                        };
                    }
                    let (gain, pole) = match round % 4 {
                        0 => (rng.below(1000) as f32 / 1000.0, -(rng.below(1000) as f32) / 1000.0),
                        1 => (f32::from_bits(rng.bits()), f32::from_bits(rng.bits())),
                        2 => (f32::from_bits((rng.below(2) as u32) << 31), f32::from_bits((rng.below(2) as u32) << 31 | rng.below(3) as u32)),
                        _ => ((rng.below(2001) as f32 - 1000.0) / 700.0, (rng.below(2001) as f32 - 1000.0) / 1100.0),
                    };
                    let seed = rng.bits();
                    let mut want = Block(input.0);
                    let mut got = Block(input.0);
                    let mut want_state = State([seed, rng.bits(), rng.bits(), rng.bits()]);
                    let mut got_state = State(want_state.0);
                    {
                        let _csr = Mxcsr::daz(round % 2 == 1);
                        unsafe {
                            stock(want.0.as_mut_ptr() as *mut f32, gain, pole, want_state.0.as_mut_ptr() as *mut [f32; 4]);
                            iir_block4_256(got.0.as_mut_ptr() as *mut f32, gain, pole, got_state.0.as_mut_ptr() as *mut [f32; 4]);
                        }
                    }
                    assert!(
                        want.0 == got.0 && want_state.0 == got_state.0,
                        "round {round} gain {:#x} pole {:#x} first diff {:?} state {:x?} vs {:x?}",
                        gain.to_bits(),
                        pole.to_bits(),
                        want.0.iter().zip(&got.0).position(|(a, b)| a != b),
                        want_state.0,
                        got_state.0
                    );
                }
            }

            type ScanFn = unsafe extern "win64" fn(usize, u32) -> usize;

            #[test]
            fn bucket_find_matches_retail() {
                let Some(s) = session(RVA_BUCKET_FIND, BUCKET_PROLOGUE) else {
                    return;
                };
                let stock: ScanFn = unsafe { retail(s.base, RVA_BUCKET_FIND) };
                let mut rng = Rng(0xb0c4_0000_4e4f_4f01);
                let mut hits = 0;
                let mut misses = 0;
                for round in 0..300u64 {
                    let shift = rng.below(4) as usize;
                    let mut table = vec![0u8; BUCKETS as usize * BUCKET_STRIDE + shift * 16 + 0x40];
                    table[0x14..0x18].copy_from_slice(&(shift as u32).to_le_bytes());
                    let pool_keys: Vec<u32> = (0..64)
                        .map(|_| match rng.below(5) {
                            0 => KEY_MASK | (rng.next() as u32 & 0xf000_0000),
                            1 => SENTINEL_BUCKET + BUCKETS * rng.below(8) as u32,
                            _ => rng.next() as u32,
                        })
                        .collect();
                    let mut items: Vec<Vec<u8>> = Vec::new();
                    let buckets: Vec<u32> = (0..6)
                        .map(|_| if rng.below(3) == 0 { SENTINEL_BUCKET } else { rng.below(BUCKETS as u64) as u32 })
                        .collect();
                    for &bucket in &buckets {
                        let count = match rng.below(4) {
                            0 => 0,
                            1 => 1 + rng.below(4) as usize,
                            _ => 1 + rng.below(300) as usize,
                        };
                        let mut list = vec![0u8; count * ITEM_STRIDE + 8];
                        for k in 0..count {
                            let key = if rng.below(3) == 0 {
                                pool_keys[rng.below(64) as usize]
                            } else {
                                (bucket + BUCKETS * rng.below(500_000) as u32) | (rng.next() as u32 & 0xf000_0000)
                            };
                            list[k * ITEM_STRIDE..k * ITEM_STRIDE + 4].copy_from_slice(&key.to_le_bytes());
                        }
                        let at = bucket as usize * BUCKET_STRIDE + shift * 16;
                        table[at + 0x24..at + 0x28].copy_from_slice(&(count as u32).to_le_bytes());
                        table[at + 0x28..at + 0x30].copy_from_slice(&(list.as_ptr() as u64).to_le_bytes());
                        items.push(list);
                    }
                    for _ in 0..200 {
                        let key = match rng.below(4) {
                            0 => pool_keys[rng.below(64) as usize] ^ (rng.next() as u32 & 0xf000_0000),
                            1 => {
                                let list = &items[rng.below(items.len() as u64) as usize];
                                if list.len() > 8 {
                                    let k = rng.below(((list.len() - 8) / ITEM_STRIDE) as u64) as usize;
                                    u32::from_le_bytes(list[k * ITEM_STRIDE..k * ITEM_STRIDE + 4].try_into().unwrap())
                                } else {
                                    rng.next() as u32
                                }
                            }
                            2 => buckets[rng.below(6) as usize] + BUCKETS * rng.below(500_000) as u32,
                            _ => rng.next() as u32,
                        };
                        let want = unsafe { stock(table.as_ptr() as usize, key) };
                        let got = unsafe { find_bucket_item(table.as_ptr() as usize, key) };
                        assert_eq!(want, got, "round {round} key {key:#x}");
                        if want == 0 {
                            misses += 1;
                        } else {
                            hits += 1;
                        }
                    }
                }
                assert!(hits > 5000 && misses > 5000, "hits {hits} misses {misses}");
            }
        }
    }
}
