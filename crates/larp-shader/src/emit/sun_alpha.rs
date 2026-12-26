use super::super::sites::{self, sun_shadows};
use sun_shadows::{KIND_BITS, LEAF_KIND, NO_TEST_KINDS, SEE_THROUGH_NEVER, THRESHOLD_AT, TWO_SIDED};
use super::{Attr, Bin, Cast, Fields, Inst, Lower, Operand, Reg, Site, Source, V, Value, Why, pred};

const ZERO: u8 = 128;
const SEVEN: u8 = 135;
const THREE: u8 = 131;
const SLOT_BITS: u32 = 0x07ff_ffff;
const BYTE_CAP: u32 = 2_147_483_584;

pub(super) struct Anchor {
    pub(super) query: u32,
    sampler: (Site, [u32; 4]),
}

#[cfg(test)]
thread_local! {
    static ANCHORED: std::cell::RefCell<std::collections::BTreeSet<u32>> = const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

impl<'a> Lower<'a> {
    pub(super) fn sun_leaf_anchor(&self, inst: &Inst) -> Option<Anchor> {
        if !sun_shadows::leaf_alpha(super::super::by_hash::current_hash()) || inst.name() != "buffer_load_dword" {
            return None;
        }
        // (Where every ray misses no body is entered, and there is no query to ask.)
        if sites::rays_miss() {
            return None;
        }
        let &Fields::Buffer {
            data: Some(Operand::Vector { reg, .. }),
            soffset: Operand::Const(ZERO),
            idxen: true,
            offen: false,
            offset: 0,
            ..
        } = &inst.fields
        else {
            return None;
        };
        let at = inst.machine.offset;
        let first = sites::first_synthetic(self.x.p)?;
        let (base, list) = sites::program_of(first)?;
        let (k, body) = list.iter().enumerate().find_map(|(k, s)| s.body.as_ref().filter(|b| (b.c..b.j).contains(&at)).map(|b| (k, b)))?;
        let loaded = inst.write(Reg::V(reg))?;
        let and = self.only_reader(loaded)?;
        let Fields::Valu(v) = &and.fields else { return None };
        if and.name() != "v_and_b32" || !v.src.contains(&Operand::Const(SEVEN)) {
            return None;
        }
        let Some(Operand::Vector { reg: kind, .. }) = v.dst else { return None };
        let kind = and.write(Reg::V(kind))?;
        let tested = self.readers(kind).any(|i| {
            i.name() == "v_cmp_eq_u32" && matches!(&i.fields, Fields::Valu(c) if c.src.contains(&Operand::Const(THREE)))
        });
        let sampler = self.body_sampler(body.c, body.j)?;
        tested.then_some(Anchor { query: base + k as u32, sampler })
    }

    pub(super) fn readers(&self, v: Value) -> impl Iterator<Item = &'a Inst> + '_ {
        let p: &'a crate::ir::Program = self.x.p;
        p.blocks.iter().flat_map(|b| &b.insts).filter(move |i| i.reads.iter().any(|r| r.1 == v))
    }

    fn only_reader(&self, v: Value) -> Option<&'a Inst> {
        let p: &'a crate::ir::Program = self.x.p;
        if p.blocks.iter().flat_map(|b| &b.phis).any(|phi| phi.args.contains(&v)) {
            return None;
        }
        let mut readers = self.readers(v);
        let one = readers.next()?;
        readers.next().is_none().then_some(one)
    }

    fn body_sampler(&self, c: usize, j: usize) -> Option<(Site, [u32; 4])> {
        let mut found = None;
        for (b, block) in self.x.p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if !(c..j).contains(&inst.machine.offset) || !inst.name().starts_with("image_sample") {
                    continue;
                }
                let Some(Source::Constant(words)) = self.descriptors.get(&((b, i), true)) else { return None };
                let words: [u32; 4] = words.get(..4)?.try_into().ok()?;
                if found.is_some_and(|(_, w)| w != words) {
                    return None;
                }
                found = Some(found.map_or(((b, i), words), |(at, _)| (at, words)));
            }
        }
        found
    }

    pub(super) fn sun_leaf_kinds(&mut self, a: &Anchor, h: V, record: V, kinds: V, guard: Option<V>) -> Result<V, Why> {
        #[cfg(test)]
        ANCHORED.with(|n| n.borrow_mut().insert(a.query));
        let rq = self.ray_queries.get(&a.query).ok_or("a sun body before its trace")?.rq;
        let i1 = self.s.t.i1;
        let c = self.cur;
        let seven = self.s.m.i32(KIND_BITS);
        let kind = self.s.m.bin(c, Bin::And, kinds, seven);
        let three = self.s.m.i32(LEAF_KIND);
        let whole = self.s.m.cmp(c, pred::EQ, kind, three);
        let threshold_at = self.sun_add(record, THRESHOLD_AT);
        let threshold = self.sun_raw(h, threshold_at, 1)[0];
        let threshold = self.as_float(threshold);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let fzero = self.s.m.f32(0);
        let untested = self.bits_set(kinds, NO_TEST_KINDS);
        let above = self.s.m.cmp(c, pred::OGT, threshold, fzero);
        let no_mask = self.s.m.cmp(c, pred::EQ, untested, zero);
        let tested = self.s.m.bin(c, Bin::And, no_mask, above);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::NoUnwind, i1, 191, &[rq]);
        let never = self.bits_set(kinds, SEE_THROUGH_NEVER);
        let never = self.s.m.cmp(c, pred::NE, never, zero);
        let two_sided = self.bits_set(kinds, TWO_SIDED);
        let one_sided = self.s.m.cmp(c, pred::EQ, two_sided, zero);
        let yes = self.s.m.bool(true);
        let back = self.s.m.bin(c, Bin::Xor, front, yes);
        let hidden = self.s.m.bin(c, Bin::And, back, one_sided);
        let unseen = self.s.m.bin(c, Bin::Or, never, hidden);
        let other = self.s.m.bin(c, Bin::Xor, whole, yes);
        let rejected = self.s.m.bin(c, Bin::And, other, unseen);
        let kept = self.s.m.bin(c, Bin::Xor, rejected, yes);
        let mut alpha = self.s.m.bin(c, Bin::And, tested, kept);
        if let Some(g) = guard {
            alpha = self.s.m.bin(c, Bin::And, alpha, g);
        }
        let no = self.s.m.bool(false);
        let gate = self.begin_guarded(Some(alpha));
        let passes = self.sun_leaf_alpha(a, rq, h, record, threshold)?;
        let passes = self.end_guarded(gate, &[(passes, no)])[0];
        let c = self.cur;
        let commit = self.s.m.select(c, tested, passes, whole);
        let keep = self.s.m.select(c, whole, zero, kind);
        let decided = self.s.m.select(c, commit, three, keep);
        let rest = self.s.m.i32(!KIND_BITS);
        let rest = self.s.m.bin(c, Bin::And, kinds, rest);
        Ok(self.s.m.bin(c, Bin::Or, rest, decided))
    }

    fn bits_set(&mut self, x: V, bits: u32) -> V {
        let m = self.s.m.i32(bits);
        self.s.m.bin(self.cur, Bin::And, x, m)
    }

    fn sun_raw(&mut self, h: V, at: V, n: u8) -> Vec<V> {
        let c = self.cur;
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mask = self.s.m.i8((1u8 << n) - 1);
        let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[h, at, u, mask, align]);
        (0..u32::from(n))
            .map(|k| {
                let x = self.s.m.extract(c, r, k);
                self.as_int(x)
            })
            .collect()
    }

    fn sun_slot(&mut self, word: V) -> (V, bool) {
        let c = self.cur;
        let bits = self.s.m.i32(SLOT_BITS);
        let slot = self.s.m.bin(c, Bin::And, word, bits);
        let limit = if let Some(pc) = self.pc.as_mut() {
            pc.note_access(
                larp_shader_abi::pc::PcAccessFlags::USES_LEGACY_MIRROR
                    .union(larp_shader_abi::pc::PcAccessFlags::USES_SIDE_SHIFT),
            );
            larp_shader_abi::pc::PC_SLOT_LEGACY_TITLE_CLAMP_NULL
        } else {
            super::super::shader::view_title_limit()
        };
        match limit {
            0 => (slot, false),
            limit => {
                let end = self.s.m.i32(limit);
                (self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[slot, end]), true)
            }
        }
    }

    fn sun_view(&mut self, word: V) -> (V, V) {
        let (slot, bounded) = self.sun_slot(word);
        let h = self.heap_handle(self.cur, slot, false, true, (11, 0), bounded);
        (h, self.shift_at(slot))
    }

    fn sun_add(&mut self, a: V, k: u32) -> V {
        let k = self.s.m.i32(k);
        self.s.m.bin(self.cur, Bin::Add, a, k)
    }

    fn sun_capped(&mut self, shift: V, at: V) -> V {
        let c = self.cur;
        let cap = self.s.m.i32(BYTE_CAP);
        let at = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[at, cap]);
        self.s.m.bin(c, Bin::Add, shift, at)
    }

    fn sun_and(&mut self, a: V, k: u32) -> V {
        let k = self.s.m.i32(k);
        self.s.m.bin(self.cur, Bin::And, a, k)
    }

    fn sun_shift(&mut self, a: V, right: bool, k: u32) -> V {
        let k = self.s.m.i32(k);
        self.s.m.bin(self.cur, if right { Bin::LShr } else { Bin::Shl }, a, k)
    }

    fn sun_vertex(&mut self, geometry: V, shift: V, at: V) -> V {
        let aligned = self.sun_and(at, 0x7fff_fffc);
        let byte = self.sun_capped(shift, aligned);
        let w = self.sun_raw(geometry, byte, 1)[0];
        let half = self.sun_shift(at, true, 1);
        let half = self.sun_and(half, 1);
        let c = self.cur;
        let one = self.s.m.i32(1);
        let high = self.s.m.cmp(c, pred::EQ, half, one);
        let hi = self.sun_shift(w, true, 16);
        let lo = self.sun_and(w, 0xffff);
        self.s.m.select(self.cur, high, hi, lo)
    }

    fn sun_uv(&mut self, uvs: V, at: V, floats: V, scale: V) -> [V; 2] {
        let pair = self.sun_raw(uvs, at, 2);
        let packed = pair[0];
        let c = self.cur;
        let mut out = [pair[0], pair[1]];
        for (k, o) in out.iter_mut().enumerate() {
            let w = if k == 0 { self.sun_shift(packed, false, 16) } else { self.sun_and(packed, 0xffff_0000) };
            let k16 = self.s.m.i32(16);
            let s = self.s.m.bin(c, Bin::AShr, w, k16);
            let f = self.s.m.cast(c, Cast::SiToFp, s, self.s.t.f32);
            let d = self.s.m.f32(32767.0f32.to_bits());
            let n = self.s.m.bin(c, Bin::SDiv, f, d);
            let lowest = self.s.m.f32((-1.0f32).to_bits());
            let n = self.binary(35, n, lowest);
            let n = self.s.m.bin(c, Bin::Mul, scale, n);
            let as_float = self.as_float(*o);
            *o = self.s.m.select(c, floats, as_float, n);
        }
        out
    }

    fn sun_leaf_alpha(&mut self, a: &Anchor, rq: V, material: V, record: V, threshold: V) -> Result<V, Why> {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let c = self.cur;
        let primitive = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 204, &[rq]);
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::NoUnwind, f32t, 199, &[rq]);
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, 193, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, 193, &[rq, j]);
        let at4 = self.sun_add(record, 4);
        let flags = self.sun_raw(material, at4, 1)[0];
        let at12 = self.sun_add(record, 12);
        let streams = self.sun_raw(material, at12, 2);
        let (geometry, gshift) = self.sun_view(streams[0]);
        let head = self.sun_raw(geometry, gshift, 2);
        let words = self.sun_shift(head[0], false, 4);
        let words = self.sun_and(words, 2_097_136);
        let twelve = self.s.m.i32(12);
        let words = self.s.m.bin(self.cur, Bin::Or, words, twelve);
        let prim4 = self.sun_shift(primitive, false, 2);
        let pat = self.s.m.bin(self.cur, Bin::Add, prim4, words);
        let pat = self.sun_capped(gshift, pat);
        let p = self.sun_raw(geometry, pat, 1)[0];
        let cluster = self.sun_shift(p, true, 17);
        let cluster = self.sun_and(cluster, 32752);
        let cluster = self.sun_add(cluster, 12);
        let cat = self.s.m.bin(self.cur, Bin::Add, gshift, cluster);
        let pair = self.sun_raw(geometry, cat, 2);
        let h4 = self.sun_shift(head[1], false, 2);
        let list = self.s.m.bin(self.cur, Bin::Add, words, h4);
        let x4 = self.sun_shift(pair[0], false, 2);
        let x4 = self.sun_and(x4, 65536);
        let y = self.sun_and(pair[1], 65535);
        let xy = self.s.m.bin(self.cur, Bin::Or, x4, y);
        let xy = self.sun_shift(xy, false, 1);
        let list = self.s.m.bin(self.cur, Bin::Add, list, xy);
        let mut corners = Vec::with_capacity(3);
        for (right, k) in [(false, 1), (true, 6), (true, 13)] {
            let o = self.sun_shift(p, right, k);
            let o = self.sun_and(o, 254);
            let at = self.s.m.bin(self.cur, Bin::Add, list, o);
            corners.push(self.sun_vertex(geometry, gshift, at));
        }
        let swapped = self.sun_shift(flags, true, 6);
        let swapped = self.sun_and(swapped, 1);
        let one = self.s.m.i32(1);
        let swapped = self.s.m.cmp(self.cur, pred::EQ, swapped, one);
        let (uvs, ushift) = self.sun_view(streams[1]);
        let sat = self.sun_add(ushift, 12);
        let stream = self.sun_raw(uvs, sat, 1)[0];
        let kind = self.sun_and(stream, 15);
        let two = self.s.m.i32(2);
        let floats = self.s.m.cmp(self.cur, pred::EQ, kind, two);
        let stride = self.sun_shift(stream, true, 3);
        let stride = self.sun_and(stride, 60);
        let first = self.sun_shift(stream, true, 7);
        let first = self.sun_and(first, 33_554_428);
        let first = self.s.m.bin(self.cur, Bin::Add, ushift, first);
        let scale_at = self.sun_add(ushift, 124);
        let scale = self.sun_raw(uvs, scale_at, 1)[0];
        let scale = self.as_float(scale);
        let fzero = self.s.m.f32(0);
        let scale = self.s.m.select(self.cur, floats, fzero, scale);
        let c0 = self.s.m.select(self.cur, swapped, corners[2], corners[0]);
        let c2 = self.s.m.select(self.cur, swapped, corners[0], corners[2]);
        let mut uv = Vec::with_capacity(3);
        for corner in [c0, corners[1], c2] {
            let at = self.s.m.bin(self.cur, Bin::Mul, corner, stride);
            let at = self.s.m.bin(self.cur, Bin::Add, at, first);
            uv.push(self.sun_uv(uvs, at, floats, scale));
        }
        let c = self.cur;
        let fone = self.s.m.f32(1.0f32.to_bits());
        let w1 = self.s.m.bin(c, Bin::Sub, fone, bi);
        let w0 = self.s.m.bin(c, Bin::Sub, w1, bj);
        let fit_at = self.sun_add(record, 68);
        let fit = self.sun_raw(material, fit_at, 4);
        let fit: Vec<V> = fit.into_iter().map(|x| self.as_float(x)).collect();
        let c = self.cur;
        let mut texel = [fzero; 2];
        for (k, out) in texel.iter_mut().enumerate() {
            let a0 = self.s.m.bin(c, Bin::Mul, w0, uv[0][k]);
            let a1 = self.s.m.bin(c, Bin::Mul, bi, uv[1][k]);
            let s01 = self.s.m.bin(c, Bin::Add, a0, a1);
            let a2 = self.s.m.bin(c, Bin::Mul, bj, uv[2][k]);
            let s = self.s.m.bin(c, Bin::Add, a2, s01);
            let s = self.s.m.bin(c, Bin::Mul, fit[k], s);
            let s = self.s.m.bin(c, Bin::Add, s, fit[k + 2]);
            let floor = self.unary(27, s);
            *out = self.s.m.bin(self.cur, Bin::Sub, s, floor);
        }
        let image_at = self.sun_add(record, 52);
        let image = self.sun_raw(material, image_at, 1)[0];
        let (slot, bounded) = self.sun_slot(image);
        let texture = self.heap_handle(self.cur, slot, false, true, (2, 0x409), bounded);
        let level = if sun_shadows::settings().leaf_mip0 { fzero } else { self.sun_leaf_level(texture, t) };
        let sampler = self.handle(a.sampler.0, &Source::Constant(a.sampler.1.to_vec()), true, (14, 0))?;
        let c = self.cur;
        let (fu, iu, izero) = (self.s.m.undef(f32t), self.s.m.undef(i32t), self.s.m.i32(0));
        let args = [texture, sampler, texel[0], texel[1], fu, fu, izero, izero, iu, level];
        let r = self.s.op(c, "sampleLevel.f32", Attr::ReadOnly, self.s.t.res_ret, 62, &args);
        let alpha = self.s.m.extract(c, r, 3);
        Ok(self.s.m.cmp(c, pred::OGE, alpha, threshold))
    }

    fn sun_leaf_level(&mut self, texture: V, t: V) -> V {
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let zero = self.s.m.i32(0);
        let d = self.s.op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[texture, zero]);
        let (w, h) = (self.s.m.extract(c, d, 0), self.s.m.extract(c, d, 1));
        let side = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[w, h]);
        let side = self.s.m.cast(c, Cast::UiToFp, side, f32t);
        let fzero = self.s.m.f32(0);
        let six = self.s.m.f32(6.0f32.to_bits());
        let coarsest = self.unary(23, side);
        let coarsest = self.s.m.bin(self.cur, Bin::Sub, coarsest, six);
        let coarsest = self.binary(35, coarsest, fzero);
        let twice = self.s.m.f32((2.0 * sun_shadows::settings().leaf_lod_scale).to_bits());
        let footprint = self.s.m.bin(self.cur, Bin::Mul, twice, t);
        let far = self.unary(23, footprint);
        let seven = self.s.m.f32(7.0f32.to_bits());
        let far = self.s.m.bin(self.cur, Bin::Add, far, seven);
        let far = self.binary(35, far, fzero);
        self.binary(36, far, coarsest)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::sites::sun_shadows::{self, Settings};
    use super::ANCHORED;

    #[test]
    fn every_sun_body_anchors_its_leaf_kinds_load() {
        let Some(dir) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(std::path::PathBuf::from) else {
            eprintln!("NOTICE: skipping every_sun_body_anchors_its_leaf_kinds_load (no corpus; set LARP_CORPUS_DXBC_DIR to enforce)");
            return;
        };
        let mut total = 0;
        for h in sun_shadows::PROGRAMS {
            let bytes = std::fs::read(dir.join(format!("{h:016x}.dxbc"))).unwrap();
            ANCHORED.with(|n| n.borrow_mut().clear());
            let on = Settings { leaf_alpha: true, ..Settings::DEFAULT };
            sun_shadows::with_settings(on, || crate::emit::translate(&bytes).unwrap());
            let anchored = ANCHORED.with(|n| n.take());
            let bodies = sun_shadows::body_ordinals(h);
            assert_eq!(anchored, bodies, "{h:016x}");
            total += bodies.len();
            let off = Settings { leaf_alpha: false, ..Settings::DEFAULT };
            sun_shadows::with_settings(off, || crate::emit::translate(&bytes).unwrap());
            assert!(ANCHORED.with(|n| n.borrow().is_empty()), "{h:016x}");
        }
        assert_eq!(total, 256);
    }
}
