use crate::xbox_rip::{ReturnAbi, RipEntry};

pub(crate) fn entries() -> Vec<RipEntry> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return vec![
            RipEntry {
                rva: 0x4e53470,
                func_key: "GAME+0x4e53470",
                group: "wave8a_live",
                name: "submit_ready_jobs",
                func_ptr: imp::submit_ready_jobs as *const () as usize,
                return_abi: ReturnAbi::U64,
                needs_image_base: true,
                live_verified_winner: false,
            },
            RipEntry {
                rva: 0x12a6ab0,
                func_key: "GAME+0x12a6ab0",
                group: "wave8a_live",
                name: "project_visible_boxes",
                func_ptr: imp::project_visible_boxes as *const () as usize,
                return_abi: ReturnAbi::U32,
                needs_image_base: false,
                live_verified_winner: false,
            },
        ];
    }
    Vec::new()
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn rd<T: Copy>(p: usize, offset: usize) -> T {
        unsafe { (p.wrapping_add(offset) as *const T).read_unaligned() }
    }

    #[inline(always)]
    unsafe fn wr<T>(p: usize, offset: usize, v: T) {
        unsafe { (p.wrapping_add(offset) as *mut T).write_unaligned(v) }
    }

    #[derive(Clone, Copy)]
    struct View {
        rows: [[f32; 4]; 4],
        eye: __m128,
        limit: __m128,
        near: __m128,
        area: __m128,
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn transform<const I: usize>(v: &View, [x, y, z]: [__m256; 3]) -> __m256 {
        let a = _mm256_fmadd_ps(
            z,
            _mm256_set1_ps(v.rows[2][I]),
            _mm256_set1_ps(v.rows[3][I]),
        );
        let b = _mm256_fmadd_ps(_mm256_set1_ps(v.rows[1][I]), y, a);
        _mm256_fmadd_ps(_mm256_set1_ps(v.rows[0][I]), x, b)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn visible_group(v: &View, bounds: __m256) -> bool {
        let corners = [
            _mm256_permutevar8x32_ps(bounds, _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4)),
            _mm256_permutevar8x32_ps(bounds, _mm256_setr_epi32(1, 1, 5, 5, 1, 1, 5, 5)),
            _mm256_permutevar8x32_ps(bounds, _mm256_setr_epi32(2, 2, 2, 2, 6, 6, 6, 6)),
        ];
        let x = transform::<0>(v, corners);
        let y = transform::<1>(v, corners);
        let z = transform::<2>(v, corners);
        let zero = _mm256_setzero_ps();
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OS>(x, zero)) == 255
            || _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OS>(y, zero)) == 255
            || _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OS>(z, zero)) == 255
        {
            return false;
        }
        let w = transform::<3>(v, corners);
        let width = _mm256_broadcastss_ps(v.limit);
        let height = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(v.limit, v.limit));
        _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OS>(_mm256_mul_ps(w, height), y)) != 255
            && _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OS>(_mm256_mul_ps(w, width), x)) != 255
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn corners(bounds: __m256, axes: [[f32; 4]; 3]) -> [__m256; 3] {
        let x = _mm256_permutevar8x32_ps(bounds, _mm256_setr_epi32(4, 0, 4, 0, 4, 0, 4, 0));
        let y = _mm256_permutevar8x32_ps(bounds, _mm256_setr_epi32(1, 1, 5, 5, 5, 5, 1, 1));
        let z = _mm256_permutevar8x32_ps(bounds, _mm256_setr_epi32(6, 6, 6, 6, 2, 2, 2, 2));
        [0, 1, 2].map(|i| {
            let a = _mm256_mul_ps(x, _mm256_set1_ps(axes[0][i]));
            let b = _mm256_fmadd_ps(y, _mm256_set1_ps(axes[1][i]), a);
            _mm256_fmadd_ps(z, _mm256_set1_ps(axes[2][i]), b)
        })
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn transpose(x: __m128, y: __m128, z: __m128) -> [__m128; 4] {
        let a = _mm_unpacklo_ps(x, y);
        let b = _mm_unpackhi_ps(x, y);
        let c = _mm_unpacklo_ps(z, z);
        let d = _mm_unpackhi_ps(z, z);
        [
            _mm_movelh_ps(a, c),
            _mm_movehl_ps(c, a),
            _mm_movelh_ps(b, d),
            _mm_movehl_ps(d, b),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn extrema([a, b, c, d]: [__m128; 4]) -> (__m128, __m128) {
        (
            _mm_min_ps(_mm_min_ps(a, b), _mm_min_ps(c, d)),
            _mm_max_ps(_mm_max_ps(a, b), _mm_max_ps(c, d)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn contains(eye: __m128, [x, y, z]: [__m256; 3]) -> bool {
        let e = _mm256_broadcastss_ps(eye);
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OS>(x, e)) == 0
            || _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OS>(e, x)) == 0
        {
            return false;
        }
        let (a, b) = extrema(transpose(
            _mm256_castps256_ps128(x),
            _mm256_castps256_ps128(y),
            _mm256_castps256_ps128(z),
        ));
        let (c, d) = extrema(transpose(
            _mm256_extractf128_ps::<1>(x),
            _mm256_extractf128_ps::<1>(y),
            _mm256_extractf128_ps::<1>(z),
        ));
        _mm_movemask_ps(_mm_and_ps(
            _mm_cmplt_ps(_mm_min_ps(a, c), eye),
            _mm_cmplt_ps(eye, _mm_max_ps(b, d)),
        )) & 7
            == 7
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn projected_area(v: &View, world: [__m256; 3]) -> Option<(__m128, bool)> {
        let w = transform::<3>(v, world);
        let r = _mm256_rcp_ps(w);
        let inv = _mm256_fnmadd_ps(_mm256_fmsub_ps(w, r, _mm256_set1_ps(1.0)), r, r);
        let x = _mm256_mul_ps(inv, transform::<0>(v, world));
        let y = _mm256_mul_ps(inv, transform::<1>(v, world));
        let z = _mm256_mul_ps(
            transform::<2>(v, world),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0xff>(v.limit, v.limit)),
        );
        let [a, b, c] = [x, y, z].map(|p| _mm256_castps256_ps128(p));
        let [d, e, f] = [x, y, z].map(|p| _mm256_extractf128_ps::<1>(p));
        let (lo, _) = extrema(transpose(
            _mm_min_ps(a, d),
            _mm_min_ps(b, e),
            _mm_min_ps(c, f),
        ));
        let (_, hi) = extrema(transpose(
            _mm_max_ps(a, d),
            _mm_max_ps(b, e),
            _mm_max_ps(c, f),
        ));
        let floor = _mm_setr_ps(0.0, 0.0, -100.0, 0.0);
        let hi = _mm_min_ps(_mm_max_ps(hi, floor), v.limit);
        if _mm_movemask_ps(_mm_cmplt_ps(_mm_setzero_ps(), hi)) & 4 == 0 {
            return None;
        }
        let lo = _mm_min_ps(_mm_max_ps(lo, floor), v.limit);
        let near = _mm_movemask_ps(_mm_cmplt_ps(lo, v.near)) & 4 != 0;
        let area = if near || contains(v.eye, world) {
            v.area
        } else {
            let size = _mm_sub_ps(hi, lo);
            _mm_mul_ps(_mm_broadcastss_ps(size), _mm_shuffle_ps::<0x55>(size, size))
        };
        Some((area, near))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe extern "win64" fn project_visible_boxes(
        view: usize,
        groups: usize,
        out: usize,
        flags: usize,
        n: usize,
        cutoff: usize,
        keys: usize,
    ) -> u32 {
        unsafe {
            if n == 0 {
                return 0;
            }
            let [width, height, _, scale] = rd::<[f32; 4]>(view, 0x60);
            let depth = rd::<f32>(view, 0x74) - rd::<f32>(view, 0x70);
            let v = View {
                rows: rd(view, 0),
                eye: rd(view, 0x40),
                limit: rd(view, 0x60),
                near: _mm_set1_ps((5.0 / depth) * scale),
                area: _mm_set1_ps(width * height),
            };
            let mut count = 0;
            for i in 0..n {
                let group = groups.wrapping_add(i.wrapping_mul(64));
                if !visible_group(&v, rd(group, 16)) {
                    continue;
                }
                let len = rd::<i32>(group, 48);
                if len <= 0 {
                    continue;
                }
                let first = rd::<usize>(group, 0);
                for j in 0..len as usize {
                    let p = first.wrapping_add(j * 80);
                    let world = corners(rd(p, 0), rd(p, 32));
                    let Some((area, near)) = projected_area(&v, world) else {
                        continue;
                    };
                    if _mm_movemask_ps(_mm_cmplt_ps(rd(cutoff, 0), area)) == 0 {
                        continue;
                    }
                    wr(flags, count, near as u8);
                    let key = (_mm_cvttss_si32(area) as u32) << 16 | count as u32;
                    let dst = out.wrapping_add(count * 80);
                    wr(dst, 0, rd::<__m128>(p, 0));
                    wr(dst, 16, rd::<__m128>(p, 16));
                    let a = rd::<__m256>(p, 32);
                    let b = rd::<__m256>(p, 48);
                    wr(dst, 32, a);
                    wr(dst, 48, b);
                    wr(keys, count * 4, key);
                    count += 1;
                    if count == 512 {
                        return 512;
                    }
                }
            }
            count as u32
        }
    }

    const ROW: usize = 0x220;
    const PLANES: usize = 0x310;
    const PENDING: usize = 0x11f0;
    const ACTIVE: usize = 0x1870;
    const MIN_SLOT: usize = 0x1a90;
    const MAX_SLOT: usize = 0x1a92;
    const COUNT: usize = 0x1a94;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn accumulate(graph: usize, row: usize, exact: bool) {
        unsafe {
            for off in (0..ROW).step_by(32) {
                let mut carry = rd::<__m256i>(row, off);
                if exact && _mm256_testz_si256(carry, carry) != 0 {
                    continue;
                }
                let mut any = _mm256_setzero_si256();
                for plane in 0..7 {
                    let at = PLANES + plane * ROW + off;
                    let old = rd::<__m256i>(graph, at);
                    let bits = _mm256_xor_si256(old, carry);
                    carry = _mm256_and_si256(old, carry);
                    any = _mm256_or_si256(any, bits);
                    wr(graph, at, bits);
                }
                wr(graph, PENDING + off, any);
            }
        }
    }

    type Drain = unsafe extern "win64" fn(usize, usize, usize, i32, u32) -> u64;

    #[inline(always)]
    unsafe fn next_ready_slot(graph: usize) -> Result<usize, u64> {
        unsafe {
            let count = rd::<u16>(graph, COUNT);
            let min = rd::<u16>(graph, MIN_SLOT) as usize;
            let max = rd::<u16>(graph, MAX_SLOT) as usize;
            if count == 1 && min == max {
                let pending = rd::<u64>(graph, PENDING + (min >> 6) * 8);
                return if pending >> (!min & 63) & 1 == 0 {
                    Ok(min)
                } else {
                    Err(pending)
                };
            }
            if count != 0 {
                for word in min >> 6..=max >> 6 {
                    let ready =
                        rd::<u64>(graph, ACTIVE + word * 8) & !rd::<u64>(graph, PENDING + word * 8);
                    if ready != 0 {
                        return Ok(word * 64 + ready.leading_zeros() as usize);
                    }
                }
            }
            Err((graph + PENDING) as u64)
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn drain(
        graph: usize,
        out: usize,
        stolen: usize,
        floor: i32,
        lane: u32,
        retail: Drain,
    ) -> u64 {
        unsafe {
            if stolen != 0 {
                wr(stolen, 0, 0usize);
            }
            let mut exact = false;
            while rd::<u8>(graph, 0x1851) != 1 {
                let index = match next_ready_slot(graph) {
                    Ok(index) => index,
                    Err(result) => return result,
                };
                let job = rd::<usize>(rd(graph, 0x1ab0), index * 8);
                let row = rd::<usize>(graph, 0x1aa0).wrapping_add(index * ROW);
                if rd::<u8>(job, 0xf8) == 1
                    || rd::<u32>(job, 0xd8) & 6 == 2
                    || row.wrapping_sub(graph).wrapping_add(ROW) < 0x1b40 + ROW
                {
                    break;
                }
                let mut priority = rd::<u8>(graph, 0x1b38);
                if priority & 128 != 0 {
                    priority = rd(job, 0xc8);
                }
                wr(job, 0x74, priority);
                if stolen != 0
                    && rd::<usize>(stolen, 0) == 0
                    && priority as i32 >= floor
                    && rd::<u8>(job, 0x73) as u32 == lane
                {
                    wr(stolen, 0, job);
                } else {
                    let n = rd::<u32>(out, 4);
                    wr(out, 4, n.wrapping_add(1));
                    wr(out, 8 + n as usize * 8, job.wrapping_add(0x68));
                }
                accumulate(graph, row, exact);
                exact = true;
                wr(graph, 0x1850, 1u8);
                let at = ACTIVE + (index >> 6) * 8;
                let active = rd::<u64>(graph, at);
                let bit = 1u64 << (!index & 63);
                if active & bit != 0 {
                    wr(graph, at, active & !bit);
                    wr(graph, COUNT, rd::<u16>(graph, COUNT).wrapping_sub(1));
                }
            }
            let unfilled = if stolen != 0 && rd::<usize>(stolen, 0) == 0 {
                stolen
            } else {
                0
            };
            retail(graph, out, unfilled, floor, lane)
        }
    }

    #[inline(always)]
    unsafe fn release_leaves_dependencies(job: usize) -> bool {
        unsafe {
            let remaining = rd::<u8>(job, 0xcb);
            if remaining == 1 {
                return false;
            }
            wr(job, 0xcb, remaining.wrapping_sub(1));
            wr(job, 0xcc, rd::<u8>(job, 0xcc).wrapping_sub(1));
            true
        }
    }

    #[inline(always)]
    unsafe fn successors_already_released(job: usize) -> bool {
        unsafe {
            if rd::<u8>(job, 0xf4) == 0 {
                return false;
            }
            match rd::<u16>(job, 0x98) as u32 {
                0 => true,
                count @ 1..=64 => !rd::<u64>(job, 0xa0) << (64 - count) == 0,
                _ => false,
            }
        }
    }

    #[inline(always)]
    unsafe fn activate(graph: usize, job: usize) {
        unsafe {
            let slot = rd::<u16>(job, 0xce);
            let at = ACTIVE + ((slot as i16 as u32 >> 6) as usize) * 8;
            let bit = 1u64 << (!slot & 63);
            let active = rd::<u64>(graph, at);
            if active & bit != 0 {
                return;
            }
            wr(graph, at, active | bit);
            let count = rd::<u16>(graph, COUNT);
            wr(graph, COUNT, count.wrapping_add(1));
            if count == 0 {
                wr(graph, MIN_SLOT, slot);
                wr(graph, MAX_SLOT, slot);
            } else if (slot as i16 as i32) < rd::<u16>(graph, MIN_SLOT) as i32 {
                wr(graph, MIN_SLOT, slot);
            } else if slot > rd::<u16>(graph, MAX_SLOT) {
                wr(graph, MAX_SLOT, slot);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe extern "win64" fn submit_ready_jobs(
        batch: usize,
        out: usize,
        stolen: usize,
        floor: i32,
        lane: u32,
    ) -> u64 {
        unsafe {
            submit(
                crate::xbox_rip::image_base(),
                batch,
                out,
                stolen,
                floor,
                lane,
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn submit(
        base: usize,
        batch: usize,
        out: usize,
        stolen: usize,
        floor: i32,
        lane: u32,
    ) -> u64 {
        type One = unsafe extern "win64" fn(usize);
        type Two = unsafe extern "win64" fn(usize, usize);
        type Fill = unsafe extern "win64" fn(usize, usize, u32) -> u8;
        use core::mem::transmute;
        unsafe {
            let finished = rd::<usize>(batch, 0xa88);
            let graph = rd::<usize>(batch, 0xa90);
            let mut changed = (finished != 0) as u8;
            if finished != 0 {
                transmute::<usize, unsafe extern "win64" fn(usize, u16)>(base + 0x4e53ad0)(
                    graph,
                    rd(finished, 0xce),
                );
                wr(batch, 0xa88, 0usize);
            }
            let mut i = 0usize;
            while (i as i64) < rd::<i32>(batch, 4) as i64 {
                let job = rd::<usize>(rd(batch, 8), i * 8);
                let mode = rd::<u8>(rd(batch, 0x3d8), i);
                if mode == 2 {
                    if !release_leaves_dependencies(job) {
                        changed |= transmute::<usize, Fill>(base + 0x4e53880)(batch, job, 0);
                    }
                } else {
                    if mode != 0 && rd::<u8>(job, 0xe0) == 3 {
                        transmute::<usize, One>(base + 0x3f3f0)(job);
                        transmute::<usize, One>(base + 0x4e53a50)(rd(job, 0x80));
                    }
                    if !successors_already_released(job) {
                        changed |=
                            transmute::<usize, Fill>(base + 0x4e53760)(batch, job, mode as u32);
                    }
                }
                i += 1;
            }
            wr(batch, 4, 0u32);
            wr(batch, 0x3d4, 0u32);
            let mut result = rd::<u32>(batch, 0x87c);
            if result != 0 {
                i = 0;
                while i < result as usize {
                    let job = rd::<usize>(rd(batch, 0x880), i * 8);
                    activate(graph, job);
                    if rd::<u8>(job, 0xf4) == 0 && rd::<u8>(job, 0xf8) == 0 {
                        transmute::<usize, Two>(base + 0x3f470)(graph, job);
                        transmute::<usize, Two>(base + 0x4e546d0)(graph, job);
                        result = rd(batch, 0x87c);
                    }
                    i += 1;
                }
                wr(batch, 0x87c, 0u32);
                changed |= rd::<u8>(batch, 0xa98);
                wr(batch, 0xa98, 0u8);
            }
            for at in [0x45c, 0x66c] {
                let len = rd::<u32>(batch, at);
                if len == 0 {
                    continue;
                }
                result = rd(out, 4);
                let src = rd::<usize>(batch, at + 4);
                let dst = out.wrapping_add(8 + result as usize * 8);
                if len == 1 {
                    wr(dst, 0, rd::<usize>(src, 0));
                } else {
                    core::ptr::copy_nonoverlapping(
                        src as *const u8,
                        dst as *mut u8,
                        len as usize * 8,
                    );
                    result = rd(out, 4);
                }
                wr(out, 4, result.wrapping_add(len));
                wr(batch, at, 0u32);
            }
            let result = if changed & 1 != 0 {
                drain(
                    graph,
                    out,
                    stolen,
                    floor,
                    lane,
                    transmute::<usize, Drain>(base + 0x4e53ef0),
                )
            } else {
                result as u64
            };
            wr(batch, 0xa90, 0usize);
            result
        }
    }

    #[cfg(all(test, target_os = "linux"))]
    mod tests {
        use super::*;
        use std::cell::Cell;
        use std::os::unix::fs::FileExt;
        use std::sync::OnceLock;

        type Project =
            unsafe extern "win64" fn(usize, usize, usize, usize, usize, usize, usize) -> u32;
        unsafe extern "win64" fn copy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
            unsafe {
                core::ptr::copy_nonoverlapping(src, dst, n);
            }
            dst
        }

        unsafe extern "win64" fn finish_job(_graph: usize, job: usize) {
            unsafe { wr(job, 0xf0, rd::<u32>(job, 0xf0).wrapping_add(0x101)) }
        }

        unsafe extern "win64" fn nested_batch(_batch: usize) -> u64 {
            0
        }

        unsafe fn redirect(at: usize, target: usize) {
            unsafe {
                wr(at, 0, [0x48u8, 0xb8]);
                wr(at, 2, target);
                wr(at, 10, [0xffu8, 0xe0]);
            }
        }

        thread_local! {
            static DIRECT_CALLS: Cell<[u32; 3]> = const { Cell::new([0; 3]) };
        }

        fn record_direct_call(which: usize) -> usize {
            let mut calls = DIRECT_CALLS.get();
            calls[which] += 1;
            DIRECT_CALLS.set(calls);
            image().unwrap() + [0x4e53ef0, 0x4e53880, 0x4e53760][which]
        }

        unsafe extern "win64" fn counted_drain(
            graph: usize,
            out: usize,
            stolen: usize,
            floor: i32,
            lane: u32,
        ) -> u64 {
            let retail = record_direct_call(0);
            unsafe { core::mem::transmute::<usize, Drain>(retail)(graph, out, stolen, floor, lane) }
        }

        type Release = unsafe extern "win64" fn(usize, usize, u32) -> u8;

        unsafe extern "win64" fn counted_release(batch: usize, job: usize, flag: u32) -> u8 {
            let retail = record_direct_call(1);
            unsafe { core::mem::transmute::<usize, Release>(retail)(batch, job, flag) }
        }

        unsafe extern "win64" fn counted_successors(batch: usize, job: usize, mode: u32) -> u8 {
            let retail = record_direct_call(2);
            unsafe { core::mem::transmute::<usize, Release>(retail)(batch, job, mode) }
        }

        fn counted_image() -> Option<usize> {
            image()?;
            static BASE: OnceLock<Option<usize>> = OnceLock::new();
            *BASE.get_or_init(|| {
                map_image(&[
                    (0x4e53ef0, counted_drain as *const () as usize),
                    (0x4e53880, counted_release as *const () as usize),
                    (0x4e53760, counted_successors as *const () as usize),
                ])
            })
        }

        fn image() -> Option<usize> {
            if super::super::entries().is_empty() {
                return None;
            }
            static BASE: OnceLock<Option<usize>> = OnceLock::new();
            *BASE.get_or_init(|| map_image(&[]))
        }

        fn map_image(redirects: &[(usize, usize)]) -> Option<usize> {
            unsafe extern "C" {
                fn mmap(
                    addr: usize,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    off: isize,
                ) -> usize;
                fn mprotect(addr: usize, len: usize, prot: i32) -> i32;
            }
            let path = std::env::var_os("LARP_RETAIL_PE")
                .unwrap_or_else(|| "./fixtures/re-db/scarlett.exe".into());
            let file = std::fs::File::open(path).ok()?;
            unsafe {
                let len = 0x6180000;
                let base = mmap(0, len, 3, 0x22, -1, 0);
                assert_ne!(base, usize::MAX);
                for (at, size) in [
                    (0x12a6ab0, 0x794),
                    (0x55d32e0, 0xf1),
                    (0x4e53470, 0x135e),
                    (0x3f3f0, 0x29),
                    (0x5fc6ed8, 4),
                    (0x615a2c4, 4),
                    (0x617cef0, 16),
                ] {
                    let buf = core::slice::from_raw_parts_mut((base + at) as *mut u8, size);
                    file.read_exact_at(
                        buf,
                        (at - if at < 0x5f41000 { 0xc00 } else { 0x1200 }) as u64,
                    )
                    .unwrap();
                }
                assert_eq!(
                    rd::<[u8; 5]>(base, 0x12a6ab0),
                    [0x55, 0x41, 0x57, 0x41, 0x56]
                );
                assert_eq!(
                    rd::<[u8; 6]>(base, 0x4e53470),
                    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55]
                );
                for (at, target) in [
                    (0x5f40560, copy as *const () as usize),
                    (0x3f890, finish_job as *const () as usize),
                    (0x560b0, nested_batch as *const () as usize),
                    (0x4e547d0, nested_batch as *const () as usize),
                ]
                .iter()
                .chain(redirects)
                {
                    redirect(base + at, *target);
                }
                assert_eq!(mprotect(base, len, 5), 0);
                Some(base)
            }
        }

        #[repr(C, align(16))]
        #[derive(Clone, Copy)]
        struct Aligned<T>(T);

        #[test]
        fn projection_matches_retail() {
            let Some(base) = image() else { return };
            let stock = unsafe { core::mem::transmute::<usize, Project>(base + 0x12a6ab0) };
            let mut seed = 0x98a1b9u32;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as i32 as f32) / 536870912.0
            };
            let special = [
                0.0,
                -0.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(1),
                f32::from_bits(0x7fc05678),
                f32::from_bits(0xff801123),
                f32::MAX,
            ];
            assert_eq!(unsafe { project_visible_boxes(0, 0, 0, 0, 0, 0, 0) }, 0);
            let mut accepted = 0;
            for t in 0..320 {
                let mut view = Aligned([0f32; 32]);
                for i in [0, 5, 10, 15] {
                    view.0[i] = 1.0;
                }
                view.0[24..30].copy_from_slice(&[128., 72., 1., 1., 0., 100.]);
                let mut records = vec![Aligned([0f32; 20]); if t == 0 { 514 } else { 31 }];
                for rec in &mut records {
                    rec.0[..8].copy_from_slice(&[1., 2., 0.01, 0., 5., 6., 0.3, 0.]);
                    for i in [8, 13, 18] {
                        rec.0[i] = 1.0;
                    }
                    if t > 0 {
                        for value in &mut rec.0 {
                            *value = next();
                        }
                        if t % 3 == 1 {
                            rec.0[t % 20] = special[t / 3 % 8];
                        }
                    }
                }
                if t % 4 == 2 {
                    for x in &mut view.0[..20] {
                        *x = next();
                    }
                    view.0[12] += 2.;
                    view.0[13] += 2.;
                    view.0[14] += 2.;
                }
                if t % 4 == 3 {
                    view.0[t % 30] = special[(t / 4) % 8];
                }
                let mut group = Aligned([0u8; 64]);
                let gp = group.0.as_mut_ptr() as usize;
                let limit = Aligned(if t % 2 == 0 {
                    [0f32; 4]
                } else {
                    [f32::NAN, 50., -1., 0.]
                });
                unsafe {
                    wr(gp, 0, records.as_ptr() as usize);
                    wr(gp, 16, [-4f32, -4., -4., 0., 6., 6., 6., 0.]);
                    wr(gp, 48, if t == 1 { -1i32 } else { records.len() as i32 });
                }
                let run = |f: Project| {
                    let mut out = vec![0xababababababababababababababababu128; 513 * 5];
                    let mut flags = [0xcdu8; 513];
                    let mut keys = [0xfeedfaceu32; 513];
                    let n = unsafe {
                        f(
                            view.0.as_ptr() as usize,
                            gp,
                            out.as_mut_ptr() as usize,
                            flags.as_mut_ptr() as usize,
                            1,
                            limit.0.as_ptr() as usize,
                            keys.as_mut_ptr() as usize,
                        )
                    };
                    (n, out, flags, keys)
                };
                let want = run(stock);
                if t == 0 {
                    assert_eq!(want.0, 512);
                }
                accepted += want.0;
                let got = run(project_visible_boxes);
                assert!(
                    want == got,
                    "projection case {t}, stock {} rust {}",
                    want.0,
                    got.0
                );
            }
            assert!(accepted > 1000);
        }

        #[test]
        fn submit_matches_retail() {
            let Some(base) = image() else { return };
            let stock = unsafe { core::mem::transmute::<usize, Drain>(base + 0x4e53470) };
            for case in 0..64 {
                let mut bytes = vec![0u128; 0x21000 / 16];
                let batch = bytes.as_mut_ptr() as usize;
                let graph = batch + 0x1000;
                let out = batch + 0x3000;
                let list = batch + 0x4000;
                let jobs = batch + 0x5000;
                let rows = batch + 0x10000;
                let stolen = if case % 9 == 1 { out + 0x900 } else { 0 };
                unsafe {
                    wr(batch, 0xa90, graph);
                    wr(batch, 0x880, list);
                    wr(batch, 0x87c, 8u32);
                    wr(batch, 0xa98, if case % 11 == 3 { 0u8 } else { 1 });
                    wr(graph, 0x1aa0, rows);
                    wr(graph, 0x1ab0, list + 0x100);
                    wr(graph, 0x1b38, if case % 2 == 0 { 0x80u8 } else { 7 });
                    wr(graph, 0x1851, (case % 13 == 4) as u8);
                    wr(graph, 0x1850, 1u8);
                    wr(graph, 0x1630, 1u64 << 63);
                    wr(graph, PENDING + 160, u64::MAX);
                    for (i, slot) in [63usize, 0, 4, 4, 65, 64, 100, 126].into_iter().enumerate() {
                        let job = jobs + slot * 0x100;
                        wr(list, i * 8, job);
                        wr(list + 0x100, slot * 8, job);
                        wr(job, 0xce, slot as u16);
                        wr(job, 0xf4, 3u8);
                        wr(job, 0xc8, 9u8);
                        wr(job, 0x73, 4u8);
                        if case % 3 != 0 {
                            wr(rows + slot * ROW, 8 * (case % 68), u64::MAX >> i);
                            wr(rows + slot * ROW, ROW - 8, (case as u64 + 1) << i);
                        }
                    }
                    if case % 5 == 0 {
                        for k in 0..7 {
                            wr(graph, PLANES + k * ROW + ROW - 8, u64::MAX);
                        }
                    }
                    if case % 7 == 0 {
                        wr(batch, 0xa88, jobs);
                    }
                    if case % 4 == 1 {
                        wr(batch, 4, 3u32);
                        wr(batch, 8, list);
                        wr(batch, 0x3d4, 3u32);
                        wr(batch, 0x3d8, list + 0x80);
                        wr(list, 0x80, [0u8, 1, 2]);
                        wr(jobs + 4 * 0x100, 0xcb, 3u8);
                    }
                    if case % 4 == 2 {
                        wr(batch, 0x45c, 1u32);
                        wr(batch, 0x460, list);
                        wr(batch, 0x66c, 3u32);
                        wr(batch, 0x670, list + 8);
                        wr(out, 4, 1u32);
                    }
                    let initial = bytes.clone();
                    let want = stock(batch, out, stolen, 7, 4);
                    let expected = bytes.clone();
                    bytes.copy_from_slice(&initial);
                    let got = submit(base, batch, out, stolen, 7, 4);
                    assert_eq!(want, got, "case {case}");
                    if let Some(index) = expected.iter().zip(&bytes).position(|(a, b)| a != b) {
                        panic!(
                            "case {case} differs at {:#x}: {:032x} vs {:032x}",
                            index * 16,
                            expected[index],
                            bytes[index]
                        );
                    }
                }
            }
        }

        const GRAPH: usize = 0x1000;
        const OUT: usize = 0x3000;
        const STOLEN: usize = 0x3f00;
        const TABLE: usize = 0x4000;
        const JOBS: usize = 0x5000;
        const ROWS: usize = 0x20000;
        const SLOTS: usize = 256;

        struct Scene {
            arena: Vec<u128>,
        }

        impl Scene {
            fn new(ready: &[usize]) -> Self {
                let mut scene = Self {
                    arena: vec![0; (ROWS + SLOTS * ROW) / 16],
                };
                let (graph, table) = (scene.at(GRAPH), scene.at(TABLE));
                unsafe {
                    wr(graph, 0x1aa0, scene.at(ROWS));
                    wr(graph, 0x1ab0, table);
                    wr(graph, 0x1b38, 0x80u8);
                    wr(graph, COUNT, ready.len() as u16);
                    wr(graph, MIN_SLOT, ready.iter().min().map_or(0, |s| *s as u16));
                    wr(graph, MAX_SLOT, ready.iter().max().map_or(0, |s| *s as u16));
                    for slot in 0..SLOTS {
                        let job = scene.job(slot);
                        wr(table, slot * 8, job);
                        wr(job, 0xce, slot as u16);
                        wr(job, 0xf4, 3u8);
                        wr(job, 0xc8, 9u8);
                        wr(job, 0x73, 4u8);
                        wr(job, 0x80, job);
                    }
                    for &slot in ready {
                        let at = ACTIVE + (slot >> 6) * 8;
                        wr(graph, at, rd::<u64>(graph, at) | 1 << (!slot & 63));
                    }
                }
                scene
            }

            fn at(&mut self, offset: usize) -> usize {
                self.arena.as_mut_ptr() as usize + offset
            }

            fn job(&mut self, slot: usize) -> usize {
                self.at(JOBS + slot * 0x100)
            }

            fn set<T>(&mut self, offset: usize, value: T) {
                unsafe { wr(self.at(offset), 0, value) }
            }

            fn set_job<T>(&mut self, slot: usize, offset: usize, value: T) {
                unsafe { wr(self.job(slot), offset, value) }
            }

            fn set_pending(&mut self, slot: usize) {
                let word = GRAPH + PENDING + (slot >> 6) * 8;
                let bit = 1u64 << (!slot & 63);
                self.set(word, bit);
                self.set(GRAPH + PLANES + (slot >> 6) * 8, bit);
            }

            fn output(&mut self) -> Vec<usize> {
                let out = self.at(OUT);
                unsafe {
                    (0..rd::<u32>(out, 4) as usize)
                        .map(|n| rd(out, 8 + n * 8))
                        .collect()
                }
            }

            fn queued(&mut self, slots: &[usize]) -> Vec<usize> {
                slots.iter().map(|s| self.job(*s) + 0x68).collect()
            }

            fn stolen(&mut self) -> usize {
                unsafe { rd(self.at(STOLEN), 0) }
            }

            fn compare(
                &mut self,
                label: &str,
                want: impl Fn(usize) -> u64,
                got: impl Fn(usize) -> u64,
            ) -> [u32; 3] {
                let base = self.at(0);
                let initial = self.arena.clone();
                let expected_result = want(base);
                let expected = self.arena.clone();
                self.arena.copy_from_slice(&initial);
                DIRECT_CALLS.set([0; 3]);
                let result = got(base);
                assert_eq!(result, expected_result, "{label}: result");
                if let Some(i) = expected.iter().zip(&self.arena).position(|(a, b)| a != b) {
                    panic!(
                        "{label}: arena differs at {:#x}: {:032x} vs {:032x}",
                        i * 16,
                        expected[i],
                        self.arena[i]
                    );
                }
                DIRECT_CALLS.get()
            }

            fn drain_like_retail(
                &mut self,
                label: &str,
                steal: bool,
                floor: i32,
                lane: u32,
            ) -> u32 {
                let retail =
                    unsafe { core::mem::transmute::<usize, Drain>(image().unwrap() + 0x4e53ef0) };
                let run = |arena: usize, body: &dyn Fn(usize, usize, usize) -> u64| {
                    let slot = if steal { arena + STOLEN } else { 0 };
                    body(arena + GRAPH, arena + OUT, slot)
                };
                self.compare(
                    label,
                    |arena| run(arena, &|g, o, s| unsafe { retail(g, o, s, floor, lane) }),
                    |arena| {
                        run(arena, &|g, o, s| unsafe {
                            drain(g, o, s, floor, lane, counted_drain)
                        })
                    },
                )[0]
            }

            fn submit_like_retail(&mut self, label: &str) -> [u32; 3] {
                let retail =
                    unsafe { core::mem::transmute::<usize, Drain>(image().unwrap() + 0x4e53470) };
                let counted = counted_image().unwrap();
                self.compare(
                    label,
                    |arena| unsafe { retail(arena, arena + OUT, 0, 7, 4) },
                    |arena| unsafe { submit(counted, arena, arena + OUT, 0, 7, 4) },
                )
            }
        }

        #[test]
        fn eligible_job_is_stolen_and_the_next_is_queued() {
            if image().is_none() {
                return;
            }
            let mut scene = Scene::new(&[3, 70, 71]);
            scene.set(STOLEN, usize::MAX);
            assert_eq!(scene.drain_like_retail("steal", true, 9, 4), 0);
            assert_eq!(scene.stolen(), scene.job(3));
            let queued = scene.queued(&[70, 71]);
            assert_eq!(scene.output(), queued);
        }

        #[test]
        fn floor_and_lane_rejects_are_queued() {
            if image().is_none() {
                return;
            }
            for (label, floor, lane) in [("floor", 10, 4), ("lane", 9, 5)] {
                let mut scene = Scene::new(&[3, 70]);
                scene.set(STOLEN, usize::MAX);
                assert_eq!(scene.drain_like_retail(label, true, floor, lane), 0);
                assert_eq!(scene.stolen(), 0, "{label}");
                let queued = scene.queued(&[3, 70]);
                assert_eq!(scene.output(), queued, "{label}");
            }
        }

        #[test]
        fn later_eligible_job_is_stolen_after_a_reject() {
            if image().is_none() {
                return;
            }
            let mut scene = Scene::new(&[3, 70, 71]);
            scene.set_job(3, 0xc8, 8u8);
            assert_eq!(scene.drain_like_retail("late steal", true, 9, 4), 0);
            assert_eq!(scene.stolen(), scene.job(70));
            let queued = scene.queued(&[3, 71]);
            assert_eq!(scene.output(), queued);
        }

        #[test]
        fn retail_fallback_after_a_steal_keeps_the_stolen_job() {
            if image().is_none() {
                return;
            }
            for label in ["finish", "nested", "aliased row"] {
                let mut scene = Scene::new(&[66, 70, 90]);
                match label {
                    "finish" => scene.set_job(70, 0xf8, 1u8),
                    "nested" => scene.set_job(70, 0xd8, 2u32),
                    _ => {
                        let rows = scene.at(GRAPH) + PLANES - 70 * ROW;
                        scene.set(GRAPH + 0x1aa0, rows);
                        scene.set(GRAPH + PLANES, 1u64 << 63);
                    }
                }
                assert_eq!(scene.drain_like_retail(label, true, 9, 4), 1, "{label}");
                assert_eq!(scene.stolen(), scene.job(66), "{label}");
                let first = scene.job(70) + 0x68;
                assert_eq!(scene.output().first(), Some(&first), "{label}");
            }
        }

        #[test]
        fn retail_fallback_before_a_steal_can_still_steal() {
            if image().is_none() {
                return;
            }
            let mut scene = Scene::new(&[66, 70]);
            scene.set_job(66, 0xf8, 1u8);
            assert_eq!(scene.drain_like_retail("first falls back", true, 9, 4), 1);
            assert_eq!(scene.stolen(), scene.job(66));
        }

        #[test]
        fn locked_graph_is_left_to_retail() {
            if image().is_none() {
                return;
            }
            let mut scene = Scene::new(&[3, 70]);
            scene.set(GRAPH + 0x1851, 1u8);
            scene.set(STOLEN, usize::MAX);
            assert_eq!(scene.drain_like_retail("locked", true, 9, 4), 1);
        }

        #[test]
        fn drain_to_empty_never_calls_retail() {
            if image().is_none() {
                return;
            }
            for (label, slots) in [
                ("empty", &[][..]),
                ("single", &[77]),
                ("chain", &[0, 1, 63, 64, 100, 128, 200, 255]),
            ] {
                for steal in [false, true] {
                    let mut scene = Scene::new(slots);
                    assert_eq!(scene.drain_like_retail(label, steal, 9, 4), 0, "{label}");
                    assert_eq!(
                        scene.output().len() + (scene.stolen() != 0) as usize,
                        slots.len(),
                        "{label}"
                    );
                    let graph = scene.at(GRAPH);
                    assert_eq!(unsafe { rd::<u16>(graph, COUNT) }, 0, "{label}");
                }
            }
        }

        #[test]
        fn single_ready_slot_tests_only_its_pending_bit() {
            if image().is_none() {
                return;
            }
            let mut hit = Scene::new(&[77]);
            hit.set_pending(76);
            assert_eq!(hit.drain_like_retail("hit", false, 9, 4), 0);
            let queued = hit.queued(&[77]);
            assert_eq!(hit.output(), queued);

            let mut miss = Scene::new(&[77]);
            miss.set_pending(77);
            assert_eq!(miss.drain_like_retail("miss", false, 9, 4), 0);
            assert!(miss.output().is_empty());

            let mut inactive = Scene::new(&[77]);
            inactive.set(GRAPH + ACTIVE + 8, 0u64);
            inactive.set(ROWS + 77 * ROW + 8, 1u64 << (!77 & 63));
            assert_eq!(inactive.drain_like_retail("inactive", false, 9, 4), 0);
            let queued = inactive.queued(&[77]);
            assert_eq!(inactive.output(), queued);

            for (label, blocked) in [("wide hit", 200), ("wide miss", 77)] {
                let mut wide = Scene::new(&[77]);
                wide.set(GRAPH + MIN_SLOT, 5u16);
                wide.set(GRAPH + MAX_SLOT, 201u16);
                wide.set_pending(blocked);
                assert_eq!(wide.drain_like_retail(label, false, 9, 4), 0, "{label}");
                assert_eq!(wide.output().len(), (blocked != 77) as usize, "{label}");
            }
        }

        #[test]
        fn randomized_drains_match_retail_without_fallback() {
            if image().is_none() {
                return;
            }
            let mut seed = 0x9e3779b97f4a7c15u64;
            let mut next = |n: u64| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) % n
            };
            let (mut stolen, mut queued, mut drained) = (0, 0, 0);
            for case in 0..4000 {
                let mut ready: Vec<usize> =
                    (0..next(9)).map(|_| next(SLOTS as u64) as usize).collect();
                ready.sort_unstable();
                ready.dedup();
                let mut scene = Scene::new(&ready);
                if next(3) == 0 {
                    scene.set(GRAPH + 0x1b38, next(256) as u8);
                }
                for _ in 0..next(3) {
                    scene.set_pending(next(SLOTS as u64) as usize);
                }
                for &slot in &ready {
                    scene.set_job(slot, 0xc8, next(256) as u8);
                    scene.set_job(slot, 0x73, next(3) as u8);
                    for _ in 0..next(4) {
                        let bits = 1u64 << next(64);
                        scene.set(ROWS + slot * ROW + next(68) as usize * 8, bits);
                    }
                }
                if next(4) == 0 {
                    for plane in 0..7 {
                        let word = next(68) as usize * 8;
                        let bits = next(u64::MAX);
                        scene.set(GRAPH + PLANES + plane * ROW + word, bits);
                    }
                }
                scene.set(STOLEN, next(u64::MAX));
                let floor = next(300) as i32 - 20;
                let steal = next(3) != 0;
                let calls =
                    scene.drain_like_retail(&format!("case {case}"), steal, floor, next(3) as u32);
                assert_eq!(calls, 0, "case {case}");
                stolen += (steal && scene.stolen() != 0) as usize;
                queued += scene.output().len();
                let graph = scene.at(GRAPH);
                drained += (unsafe { rd::<u16>(graph, COUNT) } == 0) as usize;
            }
            assert!(stolen > 500 && queued > 4000 && drained > 500);
        }

        fn completion_scene(mode: u8) -> Scene {
            let mut scene = Scene::new(&[]);
            let (graph, list, modes) = (scene.at(GRAPH), scene.at(0xb00), scene.at(0xb80));
            let job = scene.job(5);
            scene.set(0xa90, graph);
            scene.set(4, 1u32);
            scene.set(8, list);
            scene.set(0x3d8, modes);
            scene.set(0xb00, job);
            scene.set(0xb80, mode);
            scene
        }

        #[test]
        fn dependency_release_calls_retail_only_for_the_last_one() {
            if counted_image().is_none() {
                return;
            }
            for (remaining, calls) in [(3u8, 0), (2, 0), (0, 0), (255, 0), (1, 1)] {
                for weak in [0u8, 1, 7] {
                    let mut scene = completion_scene(2);
                    scene.set_job(5, 0xcb, remaining);
                    scene.set_job(5, 0xcc, weak);
                    let label = format!("remaining {remaining} weak {weak}");
                    assert_eq!(scene.submit_like_retail(&label), [0, calls, 0], "{label}");
                    let queued = scene.queued(&[5][..calls as usize]);
                    assert_eq!(scene.output(), queued, "{label}");
                }
            }
        }

        #[test]
        fn successor_release_calls_retail_only_with_unreleased_successors() {
            if counted_image().is_none() {
                return;
            }
            for (count, released, slow) in [
                (0u16, 0u64, false),
                (1, 1, false),
                (2, 0b11, false),
                (2, 0b01, true),
                (2, 0b10, true),
                (2, !0b11, true),
                (63, u64::MAX >> 1, false),
                (64, u64::MAX, false),
                (64, u64::MAX >> 1, true),
                (65, u64::MAX, true),
            ] {
                for mode in [0u8, 1] {
                    let mut scene = completion_scene(mode);
                    let successors = scene.at(0xc00);
                    let gates = scene.at(0xf00);
                    scene.set_job(5, 0x98, count);
                    scene.set_job(5, 0xa0, released);
                    scene.set_job(5, 0x90, successors);
                    scene.set_job(5, 0xc0, gates);
                    for n in 0..count as usize {
                        let successor = scene.job(100 + n);
                        scene.set(0xc00 + n * 8, successor);
                        scene.set_job(100 + n, 0xcb, 1 + (n & 1) as u8);
                    }
                    let label = format!("count {count} released {released:#x} mode {mode}");
                    assert_eq!(
                        scene.submit_like_retail(&label),
                        [0, 0, slow as u32],
                        "{label}"
                    );
                }
            }
            let mut unstarted = completion_scene(0);
            unstarted.set_job(5, 0xf4, 0u8);
            unstarted.set_job(5, 0xf5, 1u8);
            assert_eq!(unstarted.submit_like_retail("unstarted")[2], 1);
        }
    }
}
