//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
//! of the sites with a candidate body (diagnostics builds).
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; max(t min, 0) <= t max):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags | lane flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//!     (extended fields: the committed front face, barycentrics, field registers, object-to-
//!     world matrix, and the triangle's corners from the host's copy of its bottom level,
//!     `Lower::committed_corners`, or three square to the ray where there is none)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//!                     (extended fields as above)
//! ```

use super::super::sites::{self, Kind, Meaning, RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES, Synthetic, Tmin, USER_RTAS};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Term, V, Why, pred};
use crate::native::RootType;

const RAY_QUERY_PROCEED_CAP: u32 = 4095;
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

fn ray_flags(flags: u32, skip_procedural: bool) -> u32 {
    if skip_procedural { flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES } else { flags & !RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES }
}

/// The triangle's corner (in the order of its indices) that each of the corner loads' elements
/// 0, 3 and 6 ([`sites::Field::TriangleVertex`]) reads: the title's corner order 0x09 puts its
/// first corner at the second load (element 3), its second at the first, its third at the third,
/// and the code after X makes the geometric normal (element 0 - element 3) x (element 6 -
/// element 3) from them, the triangle's (v1 - v0) x (v2 - v0).
const CORNERS: [usize; 3] = [1, 0, 2];

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
    /// Where the site gives extended fields ([`sites::Site::extended_fields`]): the committed
    /// front face and barycentrics, and the committed field registers' values in
    /// [`sites::Field::slot`] order (false or 0 where it did not run).
    front: Option<V>,
    bary: Option<[V; 2]>,
    committed: Vec<V>,
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    target: RayTarget,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    clamp_tmin: bool,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
    /// For a structure from the view heap ([`sites::Site::heap_view`]): whether its slot is one
    /// of the title's (the lanes whose index lies past them trace nothing, a miss).
    in_heap: Option<V>,
}

enum RayTarget {
    Root(V),
    Heap(V),
}

impl RayTarget {
    fn handle(self, shader: &mut crate::emit::shader::Shader, block: usize) -> V {
        match self {
            Self::Root(handle) => handle,
            Self::Heap(index) => shader.rtas_heap_handle(block, index),
        }
    }
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    pub(super) rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        if s.kind != Kind::Init && sites::rays_miss() {
            return self.synthetic_miss(inst, b, i, s, site);
        }
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for r in s.spares() {
                    self.write_placed(inst, r, zero, None);
                }
                Ok(())
            }
            Kind::Query => {
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, s, site, guard)?;
                for &(reg, meaning) in site.outputs {
                    let v = self.output(inst, reg, meaning, &q)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                // (as at X' of a site with a body: 0 where it missed)
                let zero = self.s.m.i32(0);
                for (reg, &v) in s.committed_fields().into_iter().zip(&q.committed) {
                    let v = self.s.m.select(self.cur, q.hit, v, zero);
                    self.write_placed(inst, reg, v, guard);
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    /// A synthetic instruction other than [`Kind::Init`] where every ray misses
    /// ([`sites::rays_miss`]): what it writes is what the query's writes on a miss, and nothing
    /// of DXR is emitted (no query, no structure's handle, so no ray-tracing feature bit and no
    /// structure slot in the root signature).
    ///
    /// ```text
    /// Query:      outputs (and extended fields) as on a miss, or as on a hit in a program of
    ///             `sites::OCCLUDED`
    /// Trace:      the candidate count 0; the query is recorded as not traced
    /// Proceed:    flag and count 0 in every lane: the body is never entered
    /// Candidate:  0 in what it writes (never reached)
    /// Commit:     nothing (never reached)
    /// Committed:  outputs as on a miss (t, hit kind, barycentrics: their values at E), fields 0
    /// ```
    fn synthetic_miss(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let zero = self.s.m.i32(0);
        match s.kind {
            Kind::Init => Ok(()),
            Kind::Query => {
                let guard = self.guard(b, i)?;
                let hit = self.s.m.bool(sites::occluded_site(s.site));
                let (fls, no_t) = (self.s.m.bool(false), self.s.m.f32(0));
                let extended = site.extended_fields();
                let q = Traced {
                    hit,
                    t: site.needs_t().then_some(no_t),
                    front: extended.then_some(fls),
                    bary: extended.then_some([no_t; 2]),
                    committed: Vec::new(),
                };
                for &(reg, meaning) in site.outputs {
                    let v = self.output(inst, reg, meaning, &q)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                if extended {
                    for reg in s.committed_fields() {
                        self.write_placed(inst, reg, zero, guard);
                    }
                }
                Ok(())
            }
            Kind::Trace => {
                let i32t = self.s.t.i32;
                let rq = self.s.m.undef(i32t);
                let traced = self.s.m.bool(false);
                self.write_placed(inst, s.proceed_count(), zero, None);
                self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray: [zero; 8] });
                Ok(())
            }
            Kind::Proceed => {
                self.open_query(s)?;
                self.write_placed(inst, s.proceed_count(), zero, None);
                self.write_placed(inst, s.proceed(), zero, None);
                Ok(())
            }
            Kind::Candidate => {
                let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
                self.open_query(s)?;
                let guard = self.guard(b, i)?;
                for &(reg, _) in body.candidates {
                    self.write_placed(inst, Reg::V(reg), zero, guard);
                }
                for reg in s.candidate_fields() {
                    self.write_placed(inst, reg, zero, guard);
                }
                for &(reg, _) in body.scalars {
                    self.write_placed(inst, Reg::S(reg), zero, None);
                }
                Ok(())
            }
            Kind::Commit => {
                site.body.as_ref().ok_or("a commit at a site without a body")?;
                self.open_query(s)?;
                Ok(())
            }
            Kind::Committed => {
                self.open_query(s)?;
                let guard = self.guard(b, i)?;
                for &(reg, meaning) in site.outputs {
                    let v = match meaning {
                        Meaning::Hit | Meaning::Instance | Meaning::Zero => zero,
                        Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ => {
                            let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                            self.i32_of(v)?
                        }
                        Meaning::T | Meaning::Offset | Meaning::Stack | Meaning::Facing => {
                            return Err("an output the committed hit cannot give");
                        }
                    };
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                for reg in s.committed_fields() {
                    self.write_placed(inst, reg, zero, guard);
                }
                Ok(())
            }
        }
    }

    /// The value of output `reg` with this meaning after the query `q`, the register's value
    /// at E read from `inst`.
    fn output(&mut self, inst: &Inst, reg: u8, meaning: Meaning, q: &Traced) -> Result<V, Why> {
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let hit = q.hit;
        let at_e = |l: &mut Self| -> Result<V, Why> {
            let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
            l.i32_of(v)
        };
        Ok(match meaning {
            Meaning::Hit => self.s.m.select(self.cur, hit, one, zero),
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let entry = at_e(self)?;
                let t = q.t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, hit, t, entry)
            }
            // (the rest only where the site gives extended fields)
            Meaning::Instance if q.front.is_some() => self.s.m.select(self.cur, hit, one, zero),
            Meaning::HitKind if q.front.is_some() => {
                let entry = at_e(self)?;
                let kind = self.hit_kind(self.cur, q.front.expect("checked"));
                self.s.m.select(self.cur, hit, kind, entry)
            }
            Meaning::BaryI | Meaning::BaryJ if q.bary.is_some() => {
                let entry = at_e(self)?;
                let bary = q.bary.expect("checked")[usize::from(meaning == Meaning::BaryJ)];
                let v = self.as_int(bary);
                self.s.m.select(self.cur, hit, v, entry)
            }
            Meaning::Stack => at_e(self)?,
            _ => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// The query of site `s` in the lanes `guard` lets through ([`Traced`]). Ends in a block
    /// of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { target, tmax, origin, direction, tmin, clamp_tmin, ray: _, in_heap } = self.site_ray(inst, s, site)?;
        let mask_reg = self.mask_register(inst, site)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let fls = self.s.m.bool(false);
        let no_t = self.s.m.f32(0);
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let (valid, tmin) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction, in_heap);
        let constant = self.s.m.i32(ray_flags(site.flags, sites::skip_procedural()));
        let lane_flags = self.trace_flags(c, inst, site, constant)?;
        let (trace, walk, done, join) =
            (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(valid, trace, join));
        let rq = self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[constant]);
        let mask = mask_reg.unwrap_or_else(|| self.s.m.i32(site.mask));
        let handle = target.handle(&mut self.s, trace);
        emit_trace_ray_inline(&mut self.s, trace, rq, handle, lane_flags, mask, origin, tmin, direction, tmax);
        self.s.m.terminate(trace, Term::Br(walk));
        let (step, next, abort) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        let count = self.s.m.phi(walk, i32t);
        let at_cap = proceed_at_cap(&mut self.s, walk, count);
        self.s.m.terminate(walk, Term::CondBr(at_cap, abort, step));
        abort_query(&mut self.s, abort, rq);
        self.s.m.terminate(abort, Term::Br(done));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        self.s.m.terminate(step, Term::CondBr(more, next, done));
        let one = self.s.m.i32(1);
        let incremented = self.s.m.bin(next, Bin::Add, count, one);
        self.s.m.terminate(next, Term::Br(walk));
        let zero = self.s.m.i32(0);
        self.s.m.set_phi(count, vec![(zero, trace), (incremented, next)]);
        let status = self.s.op(done, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(done, pred::EQ, status, one);
        // The committed hit's getters. With [`sites::committed_guard`] (an Intel card under
        // Windows) they are read in a block of its own that only a committed triangle hit
        // enters, so a lane that missed never calls a `Committed*` getter.
        let extended = site.extended_fields();
        let guarded = sites::committed_guard() && (site.needs_t() || extended);
        let at = if guarded {
            let on_hit = self.s.m.new_block();
            self.s.m.terminate(done, Term::CondBr(hit, on_hit, join));
            on_hit
        } else {
            done
        };
        // (CommittedRayT)
        let t = site.needs_t().then(|| self.s.op(at, "rayQuery_StateScalar.f32", Attr::NoUnwind, f32t, 200, &[rq]));
        // Extended fields: the committed front face, barycentrics, field registers, matrix
        // (CommittedObjectToWorld3x4, row by row) and stand-in corners, as dwords.
        let front = extended.then(|| self.s.op(at, "rayQuery_StateScalar.i1", Attr::NoUnwind, i1, 192, &[rq]));
        let bary = extended.then(|| self.query_barycentrics(at, rq, true));
        let mut committed = Vec::new();
        self.cur = at;
        if extended {
            let geometry;
            (committed, geometry) = self.query_fields(at, rq, true);
            let view = self.view_index(s, site)?;
            let triangle = [committed[2], geometry, committed[4]];
            committed.extend(self.matrix_and_corners(site, rq, hit, view, triangle)?);
        }
        // (the corners' reads end in a block of their own)
        let end = self.cur;
        self.s.m.terminate(end, Term::Br(join));
        self.cur = join;
        // Each value joined with its own where the ray was not traced (and, guarded, where it missed).
        let mut values = Vec::new();
        let mut join_value = |l: &mut Self, v: V, none: V| {
            let ty = l.s.m.type_of(v);
            let phi = l.s.m.phi(join, ty);
            let mut incoming = vec![(v, end)];
            if guarded {
                incoming.push((none, done));
            }
            incoming.push((none, c));
            l.s.m.set_phi(phi, incoming);
            values.push((phi, none));
        };
        // (guarded: the hit block is entered only on a hit)
        let hit_there = if guarded { self.s.m.bool(true) } else { hit };
        join_value(self, hit_there, fls);
        if let Some(t) = t {
            join_value(self, t, no_t);
        }
        if let Some(front) = front {
            join_value(self, front, fls);
        }
        for &v in bary.iter().flatten() {
            join_value(self, v, no_t);
        }
        for &v in &committed {
            let zero = self.s.m.i32(0);
            join_value(self, v, zero);
        }
        let mut out = self.end_guarded(gate, &values).into_iter();
        let mut next = || out.next().expect("one value each");
        let hit = next();
        let t = t.map(|_| next());
        let front = front.map(|_| next());
        let bary = bary.map(|_| [next(), next()]);
        let committed = committed.iter().map(|_| next()).collect();
        Ok(Traced { hit, t, front, bary, committed })
    }

    /// The instance mask of the site's query where an SGPR holds it ([`sites::MASK_SGPR`]):
    /// its value as `inst` (at E) reads it, in `self.cur`; `None`: the table's constant.
    fn mask_register(&mut self, inst: &Inst, site: &sites::Site) -> Result<Option<V>, Why> {
        if site.mask & sites::MASK_SGPR == 0 {
            return Ok(None);
        }
        let v = inst.read(Reg::S(site.mask as u8)).ok_or("an unread instance-mask register")?;
        self.i32_of(v).map(Some)
    }

    /// The extended committed fields after the five ([`sites::Site::extended_fields`]), as
    /// dwords from block `self.cur`: the object-to-world matrix (`CommittedObjectToWorld3x4`,
    /// row by row) and the triangle's corners ([`Self::committed_corners`]). Ends in a block
    /// of its own.
    fn matrix_and_corners(
        &mut self,
        site: &sites::Site,
        rq: V,
        hit: V,
        view: (u32, u8, u32),
        triangle: [V; 3],
    ) -> Result<Vec<V>, Why> {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let c = self.cur;
        let mut floats = Vec::with_capacity(21);
        for row in 0..3 {
            for column in 0..4 {
                let (r, k) = (self.s.m.i32(row), self.s.m.i8(column));
                floats.push(self.s.op(c, "rayQuery_StateMatrix.f32", Attr::NoUnwind, f32t, 188, &[rq, r, k]));
            }
        }
        let corners = if site.needs_triangle_vertices() {
            self.committed_corners(rq, hit, view, triangle)?
        } else {
            [self.s.m.f32(0); 9]
        };
        floats.extend(corners);
        let j = self.cur;
        Ok(floats.into_iter().map(|v| self.s.m.cast(j, Cast::Bitcast, v, i32t)).collect())
    }

    /// The committed triangle's corners in the bottom level's space, as nine floats in the
    /// order of the loads' elements ([`sites::Field::TriangleVertex`] 0, 3, 6: the triangle's
    /// second, first and third corner, where the title's corner order 0x09 puts them), from
    /// block `self.cur`, where the query `rq` hit (`hit`): the host's copy of the bottom
    /// level's positions (`larp-gpu` `rt`'s pool, [`sites::SLOT_POOL`]: dword 0 the geometries
    /// G, dwords 1 to G each geometry's first triangle, dword G + 1 the triangles, then 36
    /// bytes a triangle, its corners in the order of its indices), found through the instance
    /// array of the top level bound to structure view `view` ([`sites::SLOT_INSTANCES`]: the
    /// copy's byte offset in the pool for each instance index, or all ones for none). Where
    /// there is none (no hit, an instance whose bottom level has no copy, a geometry or
    /// triangle past the copy's counts), the stand-in corners ([`PoolQuery::synthetic_triangle`]).
    /// Nothing is read unless the counts before it say it is in the copy. Ends in a block of
    /// its own (`self.cur`).
    fn committed_corners(
        &mut self,
        rq: V,
        hit: V,
        view: (u32, u8, u32),
        triangle: [V; 3],
    ) -> Result<[V; 9], Why> {
        let (k, table_slot, table_dword) = view;
        if sites::triangle_positions_6_10() || sites::nvapi_op98() {
            let c = self.cur;
            let (fetch, join) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(hit, fetch, join));
            let corners = if sites::nvapi_op98() {
                if let Some(pc) = self.pc.as_mut() {
                    pc.note_access(larp_shader_abi::pc::PcAccessFlags::USES_NVAPI_OP98);
                }
                nvapi_op98_triangle_positions(&mut self.s, fetch, rq)
            } else {
                native_triangle_positions(&mut self.s, fetch, rq)
            };
            self.s.m.terminate(fetch, Term::Br(join));
            self.cur = join;
            let zero = self.s.m.f32(0);
            return Ok(corners.map(|v| {
                let phi = self.s.m.phi(join, self.s.t.f32);
                self.s.m.set_phi(phi, vec![(v, fetch), (zero, c)]);
                phi
            }));
        }
        let (array, pool) = if self.pc.is_some() {
            let array = self.pc_raw_heap_handle_for_source(
                super::super::pc_layout::PcSourceKey::RtasInstances {
                    table_slot,
                    table_dword,
                },
                false,
            )?;
            let pool = self.pc_raw_heap_handle_for_source(
                super::super::pc_layout::PcSourceKey::RtasPositionPool,
                false,
            )?;
            (array, pool)
        } else {
            (
                self.s.root_uav_handle(sites::SLOT_INSTANCES + k as u8),
                self.s.root_uav_handle(sites::SLOT_POOL),
            )
        };
        let mut query = PoolQuery { s: &mut self.s, cur: self.cur };
        let corners = query.pool_triangle_positions(rq, hit, array, pool, triangle);
        self.cur = query.cur;
        Ok(corners)
    }
}

struct PoolQuery<'a> {
    s: &'a mut crate::emit::shader::Shader,
    cur: usize,
}

impl PoolQuery<'_> {

    fn pool_triangle_positions(&mut self, rq: V, hit: V, array: V, pool: V, [index, geometry, primitive]: [V; 3]) -> [V; 9] {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let c = self.cur;
        let (undef, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let mut load = |l: &mut Self, block: usize, handle: V, byte: V, n: u8| -> Vec<V> {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(block, "rawBufferLoad.f32", Attr::ReadOnly, l.s.t.res_ret, 139, &[handle, byte, undef, mask, align]);
            (0..u32::from(n)).map(|k| l.s.m.extract(block, r, k)).collect()
        };
        let dword = |l: &mut Self, block: usize, handle: V, byte: V, load: &mut dyn FnMut(&mut Self, usize, V, V, u8) -> Vec<V>| {
            let f = load(l, block, handle, byte, 1)[0];
            l.s.m.cast(block, Cast::Bitcast, f, i32t)
        };
        let (instance, header, extent, read, none, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(c, Term::CondBr(hit, instance, none));
        let four = self.s.m.i32(4);
        // The copy's offset: the instance array's dword of the committed instance index.
        let byte = self.s.m.bin(instance, Bin::Mul, index, four);
        let at = dword(self, instance, array, byte, &mut load);
        // (all ones is no copy; its counts lie below the 2 GiB of the corners' reads too)
        let early = self.s.m.i32(0x7fff_0000);
        let has = self.s.m.cmp(instance, pred::IULT, at, early);
        self.s.m.terminate(instance, Term::CondBr(has, header, none));
        // Its geometries, the committed geometry among them.
        let geometries = dword(self, header, pool, at, &mut load);
        let in_copy = self.s.m.cmp(header, pred::IULT, geometry, geometries);
        self.s.m.terminate(header, Term::CondBr(in_copy, extent, none));
        // The geometry's first triangle and the copy's triangles, the committed one among them.
        let one = self.s.m.i32(1);
        let g = self.s.m.bin(extent, Bin::Add, geometry, one);
        let g = self.s.m.bin(extent, Bin::Mul, g, four);
        let g = self.s.m.bin(extent, Bin::Add, at, g);
        let first = dword(self, extent, pool, g, &mut load);
        let t = self.s.m.bin(extent, Bin::Add, geometries, one);
        let t = self.s.m.bin(extent, Bin::Mul, t, four);
        let t = self.s.m.bin(extent, Bin::Add, at, t);
        let triangles = dword(self, extent, pool, t, &mut load);
        let triangle = self.s.m.bin(extent, Bin::Add, first, primitive);
        let in_copy = self.s.m.cmp(extent, pred::IULT, triangle, triangles);
        // Its corners: 36 bytes a triangle after the 4 (G + 2) of the counts; below the 2 GiB
        // every buffer offset is held under (`Shader::op`), as a pool past 2 GiB
        // may put them.
        let two = self.s.m.i32(2);
        let area = self.s.m.bin(extent, Bin::Add, geometries, two);
        let area = self.s.m.bin(extent, Bin::Mul, area, four);
        let area = self.s.m.bin(extent, Bin::Add, at, area);
        let stride = self.s.m.i32(36);
        let tri = self.s.m.bin(extent, Bin::Mul, triangle, stride);
        let tri = self.s.m.bin(extent, Bin::Add, area, tri);
        let most = self.s.m.i32(0x7fff_ffc0 - 36);
        let below = self.s.m.cmp(extent, pred::IULE, tri, most);
        let in_copy = self.s.m.bin(extent, Bin::And, in_copy, below);
        self.s.m.terminate(extent, Term::CondBr(in_copy, read, none));
        let mut corners = Vec::with_capacity(3);
        for k in 0..3u32 {
            let off = self.s.m.i32(12 * k);
            let byte = self.s.m.bin(read, Bin::Add, tri, off);
            corners.push(load(self, read, pool, byte, 3));
        }
        self.s.m.terminate(read, Term::Br(join));
        let real: Vec<V> = CORNERS.iter().flat_map(|&k| corners[k].clone()).collect();
        let stand_in = self.synthetic_triangle(none, rq);
        self.s.m.terminate(none, Term::Br(join));
        self.cur = join;
        std::array::from_fn(|k| {
            let phi = self.s.m.phi(join, f32t);
            self.s.m.set_phi(phi, vec![(real[k], read), (stand_in[k], none)]);
            phi
        })
    }

    /// Three object-space corners, as nine floats in the order of the loads' elements
    /// ([`sites::Field::TriangleVertex`] 0, 3, 6), that stand in for the committed triangle's
    /// where the host has no copy of them (`Lower::committed_corners`),
    /// in block `c`: 0, A and B, where A and B complete the committed object-space ray
    /// direction's unit vector n to an orthonormal basis with A x B = n (Duff et al.,
    /// "Building an Orthonormal Basis, Revisited", 2017; branchless). The title's normal from
    /// the corners p, q, r its three loads give is (p - q) x (r - q) (q its triangle's first
    /// corner, p the second, r the third): here -A x (B - A) = -n, facing the ray's origin as
    /// a front face's does, which the title then turns by the hit kind. A direction of no
    /// length (or not finite) gives three zero corners.
    fn synthetic_triangle(&mut self, c: usize, rq: V) -> [V; 9] {
        let f32t = self.s.t.f32;
        let zero = self.s.m.f32(0);
        let one = self.s.m.f32(1.0f32.to_bits());
        let minus_one = self.s.m.f32((-1.0f32).to_bits());
        let infinity = self.s.m.f32(f32::INFINITY.to_bits());
        let least = self.s.m.f32(1.0e-30f32.to_bits());
        // (CommittedObjectRayDirection)
        let d: [V; 3] = std::array::from_fn(|k| {
            let k = self.s.m.i8(k as u8);
            self.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, 212, &[rq, k])
        });
        let mut len2 = zero;
        for v in d {
            let square = self.s.m.bin(c, Bin::Mul, v, v);
            len2 = self.s.m.bin(c, Bin::Add, len2, square);
        }
        let positive = self.s.m.cmp(c, pred::OGT, len2, zero);
        let finite = self.s.m.cmp(c, pred::OLT, len2, infinity);
        let valid = self.s.m.bin(c, Bin::And, positive, finite);
        let small = self.s.m.cmp(c, pred::OLT, len2, least);
        let safe = self.s.m.select(c, small, least, len2);
        // (Rsqrt)
        let rsqrt = self.s.op(c, "unary.f32", Attr::ReadNone, f32t, 25, &[safe]);
        let scale = self.s.m.select(c, valid, rsqrt, zero);
        let n = d.map(|v| {
            let v = self.s.m.select(c, valid, v, zero);
            self.s.m.bin(c, Bin::Mul, v, scale)
        });
        // sign = n.z >= 0 ? 1 : -1; a = -1 / (sign + n.z); b = n.x n.y a;
        // A = (1 + sign n.x^2 a, sign b, -sign n.x); B = (b, sign + n.y^2 a, -n.y)
        let nonnegative = self.s.m.cmp(c, pred::OGE, n[2], zero);
        let sign = self.s.m.select(c, nonnegative, one, minus_one);
        let denominator = self.s.m.bin(c, Bin::Add, sign, n[2]);
        // (SDiv of floats: fdiv)
        let a = self.s.m.bin(c, Bin::SDiv, minus_one, denominator);
        let xy = self.s.m.bin(c, Bin::Mul, n[0], n[1]);
        let b = self.s.m.bin(c, Bin::Mul, xy, a);
        let xx = self.s.m.bin(c, Bin::Mul, n[0], n[0]);
        let xxa = self.s.m.bin(c, Bin::Mul, xx, a);
        let yy = self.s.m.bin(c, Bin::Mul, n[1], n[1]);
        let yya = self.s.m.bin(c, Bin::Mul, yy, a);
        let sign_xxa = self.s.m.bin(c, Bin::Mul, sign, xxa);
        let a_x = self.s.m.bin(c, Bin::Add, one, sign_xxa);
        let a_y = self.s.m.bin(c, Bin::Mul, sign, b);
        let sign_x = self.s.m.bin(c, Bin::Mul, sign, n[0]);
        let a_z = self.s.m.bin(c, Bin::Sub, zero, sign_x);
        let b_y = self.s.m.bin(c, Bin::Add, sign, yya);
        let b_z = self.s.m.bin(c, Bin::Sub, zero, n[1]);
        [zero, zero, zero, a_x, a_y, a_z, b, b_y, b_z]
    }

}

impl<'a> Lower<'a> {
    /// The structure view `k` of site `s` ([`SLOT_RTAS`]): the place of its descriptor (root
    /// slot and dword) among the descriptors of the program's sites' views from tables, in
    /// table order (a descriptor loaded again before another walk is the same view; a view from
    /// the view heap, [`sites::Site::heap_view`], takes no slot); with the descriptor.
    fn view_index(&mut self, s: Synthetic, site: &sites::Site) -> Result<(u32, u8, u32), Why> {
        let (slot, dword) = self.rtas_view(site.view)?;
        let (_, all) = sites::program_of(s.site).ok_or("a ray-query site not in the table")?;
        let mut views: Vec<(u8, u32)> = Vec::new();
        for other in all.iter().filter(|o| !o.heap_view()) {
            let v = self.rtas_view(other.view)?;
            if !views.contains(&v) {
                views.push(v);
            }
        }
        let k = views.iter().position(|&v| v == (slot, dword)).ok_or("a structure view not among the program's")? as u32;
        if k >= u32::from(RTAS_VIEWS) {
            return Err("more structure views in a program than structure slots");
        }
        Ok((k, slot, dword))
    }

    /// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site) -> Result<Ray, Why> {
        let (target, in_heap) = if site.heap_view() {
            self.rtas_heap(site)?
        } else if self.pc.is_some() {
            self.pc_rtas_slot(s, site)?
        } else {
            (RayTarget::Root(self.rtas_slot(s, site)?), None)
        };
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(sites::ray_reg(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        let clamp_tmin = !matches!(site.tmin, Tmin::Const(f) if !f.is_nan() && f >= 0.0 && !f.is_sign_negative());
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            target,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
            clamp_tmin,
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
            in_heap,
        })
    }

    /// The structure the view of site `s` names: the host's, bound at `t<SLOT_RTAS + k>`
    /// ([`Self::view_index`]); the user-data dword tells the host which view that is.
    fn rtas_slot(&mut self, s: Synthetic, site: &sites::Site) -> Result<V, Why> {
        let (k, slot, dword) = self.view_index(s, site)?;
        self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
        Ok(self.s.rtas_handle(SLOT_RTAS + k as u8))
    }

    /// Phase 2 Native PC SM 6.6 typed RTAS view lookup (`b4`/`b5` direct ID +
    /// no-trace validity guard, zero `t248..251 space1`).
    fn pc_rtas_slot(&mut self, s: Synthetic, site: &sites::Site) -> Result<(RayTarget, Option<V>), Why> {
        use larp_shader_abi::pc::{
            PcAccessFlags, PcResourceShape, PcTypedDefaultRole, PcTypedView, PcViewKind,
            typed_default_slot,
        };
        let (_k, table_slot, table_dword) = self.view_index(s, site)?;
        let (loc, meta) = {
            let pc = self.pc.as_mut().ok_or("PC lowering inactive")?;
            pc.note_access(PcAccessFlags::USES_RTAS.union(PcAccessFlags::READS_RAYQUERY));
            pc.resolve_static(super::super::pc_layout::PcSourceKey::RtasView {
                table_slot,
                table_dword,
            })?
        };
        let id = self.pc_load_location(loc);
        let c = self.cur;
        let null_rtas = typed_default_slot(
            PcTypedView::new(PcViewKind::Rtas, PcResourceShape::AccelerationStructure),
            PcTypedDefaultRole::Null,
        )
        .unwrap_or(999_762);
        let null_v = self.s.m.i32(null_rtas);
        let mut valid = self.s.m.cmp(c, pred::NE, id, null_v);
        if let Some(val_addr) = meta.validity_word {
            let vword = self.pc_load_b5_addr(val_addr);
            let zero = self.s.m.i32(0);
            let flag_ok = self.s.m.cmp(self.cur, pred::NE, vword, zero);
            valid = self.s.m.bin(self.cur, Bin::And, valid, flag_ok);
        }
        Ok((RayTarget::Heap(id), Some(valid)))
    }

    /// The structure of a site whose view comes from the view heap ([`sites::Site::heap_view`]),
    /// in `self.cur`: the one the heap shows at the slot the view load reads (its descriptor's
    /// index, as a descriptor the program picks there is indexed: clamped to the end of the
    /// title's slots, a null slot), and whether that slot is one of the title's (below the
    /// null slot). The index is the wave's (a scalar load's).
    fn rtas_heap(&mut self, site: &sites::Site) -> Result<(RayTarget, Option<V>), Why> {
        let at = self.inst_site(site.view_load()).ok_or("a ray-query site's structure view load is gone")?;
        let index = self.heap_index(at, 0, false)?;
        let c = self.cur;
        let limit = if let Some(pc) = self.pc.as_mut() {
            pc.note_access(
                larp_shader_abi::pc::PcAccessFlags::USES_RTAS
                    .union(larp_shader_abi::pc::PcAccessFlags::READS_RAYQUERY)
                    .union(larp_shader_abi::pc::PcAccessFlags::USES_LEGACY_MIRROR)
                    .union(larp_shader_abi::pc::PcAccessFlags::USES_SIDE_SHIFT),
            );
            larp_shader_abi::pc::PC_SLOT_LEGACY_TITLE_CLAMP_NULL
        } else {
            crate::emit::view_title_limit()
        };
        let marker = self.shift_at(index);
        // The offline translator has no configured null slot. Keep its metadata read bounded.
        let limit = if limit == 0 { crate::emit::SLOT_STRIDES_COUNT } else { limit };
        let in_heap = heap_rtas_valid(&mut self.s, c, index, marker, limit);
        Ok((RayTarget::Heap(index), Some(in_heap)))
    }

    /// The place (block, index) of the instruction at console offset `offset`.
    fn inst_site(&self, offset: usize) -> Option<(usize, usize)> {
        self.x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
    }

    /// `TraceRayInline`'s flags, in block `c`: the constant flags `flags`, OR the lane-flags
    /// register's value as `inst` (at E) reads it where the site has one.
    fn trace_flags(&mut self, c: usize, inst: &Inst, site: &sites::Site, flags: V) -> Result<V, Why> {
        let Some(reg) = site.lane_flags else { return Ok(flags) };
        let v = inst.read(Reg::V(reg)).ok_or("an unread lane-flags register")?;
        let v = self.i32_of(v)?;
        let v = if sites::skip_procedural() {
            v
        } else {
            let mask = self.s.m.i32(!RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
            self.s.m.bin(c, Bin::And, v, mask)
        };
        Ok(self.s.m.bin(c, Bin::Or, flags, v))
    }

    /// Whether the ray is valid (every input ordered, `max(tmin, 0.0) <= tmax`, and a structure
    /// from the view heap at one of the title's slots: `in_heap`, [`Ray::in_heap`]), along with
    /// the non-negative `tmin` so `0.0 <= TMin <= TMax` holds unconditionally (in `self.cur`).
    fn ray_valid(&mut self, tmin: V, clamp_tmin: bool, tmax: V, origin: [V; 3], direction: [V; 3], in_heap: Option<V>) -> (V, V) {
        let (mut valid, tmin) = emit_ray_valid(&mut self.s, self.cur, tmin, clamp_tmin, tmax, origin, direction);
        if let Some(in_heap) = in_heap {
            let c = self.cur;
            valid = self.s.m.bin(c, Bin::And, valid, in_heap);
        }
        (valid, tmin)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self.inst_site(offset).ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid; diagnostics builds count them.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { target, tmax, origin, direction, tmin, clamp_tmin, mut ray, in_heap } = self.site_ray(inst, s, site)?;
        let mask_reg = self.mask_register(inst, site)?;
        let i32t = self.s.t.i32;
        let c = self.cur;
        let flags = self.s.m.i32(ray_flags(site.flags, sites::skip_procedural()));
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        let lane_flags = self.trace_flags(c, inst, site, flags)?;
        let (valid, tmin) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction, in_heap);
        ray[6] = self.as_int(tmin);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let mask = mask_reg.unwrap_or_else(|| self.s.m.i32(site.mask));
        let handle = target.handle(&mut self.s, trace);
        emit_trace_ray_inline(&mut self.s, trace, rq, handle, lane_flags, mask, origin, tmin, direction, tmax);
        if sites::counted() {
            self.body_count(trace, s, 0);
        }
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        let zero = self.s.m.i32(0);
        self.write_placed(inst, s.proceed_count(), zero, None);
        self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray });
        Ok(())
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8]), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray))
    }

    /// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
    /// that traced), else 0, in every lane; diagnostics builds count the candidates.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, traced, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let count = inst.read(s.proceed_count()).ok_or("an unread ray-query candidate count")?;
        let count = self.i32_of(count)?;
        let (check, abort, step, candidate, join) = (
            self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(),
            self.s.m.new_block(), self.s.m.new_block(),
        );
        self.s.m.terminate(c, Term::CondBr(traced, check, join));
        let at_cap = proceed_at_cap(&mut self.s, check, count);
        self.s.m.terminate(check, Term::CondBr(at_cap, abort, step));
        abort_query(&mut self.s, abort, rq);
        self.s.m.terminate(abort, Term::Br(join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        self.s.m.terminate(step, Term::CondBr(more, candidate, join));
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(candidate, Bin::Add, count, one);
        if sites::counted() {
            self.body_count(candidate, s, 1);
        }
        self.s.m.terminate(candidate, Term::Br(join));
        self.cur = join;
        let count_phi = self.s.m.phi(join, i32t);
        self.s.m.set_phi(count_phi, vec![(count, c), (count, abort), (count, step), (next, candidate)]);
        let flag = self.s.m.phi(join, i32t);
        let zero = self.s.m.i32(0);
        self.s.m.set_phi(flag, vec![(zero, c), (zero, abort), (zero, step), (one, candidate)]);
        self.write_placed(inst, s.proceed_count(), count_phi, None);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The field registers' values from the query's getters (`committed`: the committed
    /// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`.
    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> (Vec<V>, V) {
        let i32t = self.s.t.i32;
        // (Candidate / Committed InstanceID, InstanceContributionToHitGroupIndex,
        // InstanceIndex, GeometryIndex, PrimitiveIndex)
        let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
        let mut out = Vec::with_capacity(ops.len());
        let mut geometry = None;
        for (slot, &(candidate, commit)) in ops.iter().enumerate() {
            let op = if committed { commit } else { candidate };
            let mut v = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, op, &[rq]);
            if slot == 3 {
                geometry = Some(v);
                // (the geometry's word holds its index from bit 8)
                let eight = self.s.m.i32(8);
                v = self.s.m.bin(c, Bin::Shl, v, eight);
            }
            out.push(v);
        }
        (out, geometry.expect("the geometry among the five"))
    }

    /// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, op, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, op, &[rq, j]);
        [bi, bj]
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::NoUnwind, f32t, 199, &[rq]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::NoUnwind, i1, 191, &[rq]);
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t),
                Meaning::HitKind => self.hit_kind(c, front),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::Facing => {
                    let (plus, minus) = (self.s.m.f32(1.0f32.to_bits()), self.s.m.f32((-1.0f32).to_bits()));
                    let facing = self.s.m.select(c, front, plus, minus);
                    self.as_int(facing)
                }
                Meaning::CommittedTOrEntry | Meaning::Offset | Meaning::Stack => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg));
            values.push((v, zero));
        }
        for (reg, v) in s.candidate_fields().into_iter().zip(self.query_fields(c, rq, false).0) {
            regs.push(reg);
            values.push((v, zero));
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write_placed(inst, reg, v, guard);
        }
        // The scalar candidates: the instance's pointer 1 (not 0), its node offset 0 (only
        // listed loads' addresses, which the field registers replace, are made of it).
        for &(reg, meaning) in body.scalars {
            let v = self.s.m.i32(u32::from(meaning == Meaning::Instance));
            self.write_placed(inst, Reg::S(reg), v, None);
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard; diagnostics builds count the commits.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let c = self.cur;
        let (p, value) = match body.commit {
            sites::Commit::Eq(k) => (pred::EQ, k),
            sites::Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        if sites::counted() {
            self.body_count(commit, s, 2);
        }
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        Ok(())
    }

    /// At X', under the guard: the outputs and the committed field registers from the
    /// committed hit, in lanes that traced; a miss elsewhere. Diagnostics builds count the
    /// hits and keep samples of them.
    fn ray_committed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let (rq, traced, ray) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        // With [`sites::committed_guard`] (an Intel card under Windows) the committed
        // hit's getters are in a block of their own that only a committed triangle hit
        // enters, and a miss takes its values at the join; elsewhere they are read in `d`
        // whatever the status, and the fields are selected after.
        let guarded = sites::committed_guard();
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let hit_blocks = guarded.then(|| {
            let (on_hit, after_hit) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(d, Term::CondBr(hit, on_hit, after_hit));
            (on_hit, after_hit)
        });
        let at = hit_blocks.map_or(d, |(on_hit, _)| on_hit);
        let t = self.s.op(at, "rayQuery_StateScalar.f32", Attr::NoUnwind, f32t, 200, &[rq]);
        let front = self.s.op(at, "rayQuery_StateScalar.i1", Attr::NoUnwind, i1, 192, &[rq]);
        let bary = needs_bary.then(|| self.query_barycentrics(at, rq, true));
        let (mut fields, geometry) = self.query_fields(at, rq, true);
        // (a site that gives extended fields: the matrix and the corners after the five)
        let at = if site.extended_fields() {
            let view = self.view_index(s, site)?;
            self.cur = at;
            let triangle = [fields[2], geometry, fields[4]];
            fields.extend(self.matrix_and_corners(site, rq, hit, view, triangle)?);
            self.cur
        } else {
            at
        };
        let (fls, zero, no_t) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.f32(0));
        let (t, front, geometry, bary, fields) = if let Some((_, after_hit)) = hit_blocks {
            self.s.m.terminate(at, Term::Br(after_hit));
            self.cur = after_hit;
            let m = &mut self.s.m;
            let mut join_phi = |ty, hv, mv| {
                let p = m.phi(after_hit, ty);
                m.set_phi(p, vec![(hv, at), (mv, d)]);
                p
            };
            let t = join_phi(f32t, t, no_t);
            let front = join_phi(i1, front, fls);
            let geometry = join_phi(i32t, geometry, zero);
            let bary = bary.map(|[bi, bj]| [join_phi(f32t, bi, no_t), join_phi(f32t, bj, no_t)]);
            let fields: Vec<V> = fields.into_iter().map(|v| join_phi(i32t, v, zero)).collect();
            (t, front, geometry, bary, fields)
        } else {
            (t, front, geometry, bary, fields)
        };
        let mut values = vec![(hit, fls), (t, no_t), (front, fls), (geometry, zero)];
        values.extend(bary.iter().flatten().map(|&v| (v, no_t)));
        values.extend(fields.iter().map(|&v| (v, zero)));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let (hit, t, front, geometry) = (out[0], self.as_int(out[1]), out[2], out[3]);
        let bary: Vec<V> = out[4..4 + 2 * usize::from(needs_bary)].iter().map(|&v| self.as_int(v)).collect();
        let fields: Vec<V> = if guarded {
            out[4 + 2 * usize::from(needs_bary)..].to_vec()
        } else {
            out[4 + 2 * usize::from(needs_bary)..].iter().map(|&v| self.s.m.select(j, hit, v, zero)).collect()
        };
        let kind = self.hit_kind(j, front);
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T | Meaning::Offset | Meaning::Stack | Meaning::Facing => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        regs.extend(s.committed_fields());
        vals.extend(fields.iter().copied());
        if sites::counted() {
            let (count, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(j, Term::CondBr(hit, count, after));
            self.body_count(count, s, 3);
            self.s.m.terminate(count, Term::Br(after));
            self.cur = after;
            if s.site < SAMPLE_SITES {
                let front = self.s.m.cast(after, Cast::ZExt, front, i32t);
                let [index, id, primitive] = [fields[2], fields[0], fields[4]];
                let geometry = self.s.m.select(after, hit, geometry, zero);
                let none = self.s.m.i32(0);
                let record: Vec<V> =
                    ray.iter().copied().chain([t, index, id, geometry, primitive, front, none, none]).collect();
                self.body_sample(s, hit, &record);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Adds 1 to cell `cell` of site `s`'s counts, in block `block`.
    fn body_count(&mut self, block: usize, s: Synthetic, cell: u32) {
        let i32t = self.s.t.i32;
        let h = if self.pc.is_some() {
            let prev = std::mem::replace(&mut self.cur, block);
            let h = self
                .pc_raw_heap_handle_for_source(
                    super::super::pc_layout::PcSourceKey::RtasDiagCounts,
                    true,
                )
                .unwrap_or_else(|_| self.s.pc_global_raw_handle(block, larp_shader_abi::pc::PC_SLOT_INVALID_NULL_SRV, true));
            self.cur = prev;
            h
        } else {
            self.s.root_uav_handle(SLOT_RT_COUNTS)
        };
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let byte = self.s.m.i32((s.site * 4 + cell) * 4);
        let iu = self.s.m.undef(i32t);
        self.s.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, byte, iu, iu, one]);
    }

    /// A site with a candidate body, at X': where it hit, the lane's sample ([`SAMPLES_AT`])
    /// if it is among the first: `record` (the ray, the committed hit's t, instance index,
    /// instance ID, geometry, primitive and front face, two dwords 0).
    fn body_sample(&mut self, s: Synthetic, hit: V, record: &[V]) {
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let area = SAMPLES_AT + s.site * SITE_SAMPLES;
        let (take, store, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(hit, take, join));
        let h = if self.pc.is_some() {
            let prev = std::mem::replace(&mut self.cur, take);
            let h = self
                .pc_raw_heap_handle_for_source(
                    super::super::pc_layout::PcSourceKey::RtasDiagCounts,
                    true,
                )
                .unwrap_or_else(|_| self.s.pc_global_raw_handle(take, larp_shader_abi::pc::PC_SLOT_INVALID_NULL_SRV, true));
            self.cur = prev;
            h
        } else {
            self.s.root_uav_handle(SLOT_RT_COUNTS)
        };
        let (iu, zero, one, four) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(4));
        let counter = self.s.m.i32(area * 4);
        let n = self.s.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, counter, iu, iu, one]);
        let limit = self.s.m.i32(SAMPLES_KEPT);
        let room = self.s.m.cmp(take, pred::IULT, n, limit);
        self.s.m.terminate(take, Term::CondBr(room, store, join));
        let stride = self.s.m.i32(SAMPLE_DWORDS);
        let first = self.s.m.i32(area + 1);
        let at = self.s.m.bin(store, Bin::Mul, n, stride);
        let at = self.s.m.bin(store, Bin::Add, first, at);
        let at = self.s.m.bin(store, Bin::Mul, at, four);
        let (mask, align) = (self.s.m.i8(0xF), self.s.m.i32(4));
        for (q, quad) in record.chunks(4).enumerate() {
            let off = self.s.m.i32(16 * q as u32);
            let byte = self.s.m.bin(store, Bin::Add, at, off);
            let mut args = vec![h, byte, iu];
            args.extend(quad);
            args.extend([mask, align]);
            self.s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.s.m.terminate(store, Term::Br(join));
        self.cur = join;
    }
}

/// NvGetRayQueryCommittedTriangleObjectPosition: the counter result is the message
/// index, then nine successive counter results carry the float bits in vertex order.
fn nvapi_op98_triangle_positions(s: &mut crate::emit::shader::Shader, block: usize, rq: V) -> [V; 9] {
    let (counter, stores) = s.nvapi_handles();
    let inc = s.m.i8(1);
    let flags = s.op(block, "rayQuery_StateScalar.i32", Attr::NoUnwind, s.t.i32, 195, &[rq]);
    let index = s.op(block, "bufferUpdateCounter", Attr::NoUnwind, s.t.i32, 70, &[counter, inc]);
    let undef = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let opcode = s.m.i32(98);
    for (offset, value) in [(0, opcode), (76, flags)] {
        let offset = s.m.i32(offset);
        // The extension protocol requires the unmodified counter token as the index.
        s.dx_op(block, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
            &[stores, index, offset, value, undef, undef, undef, mask, align]);
    }
    let positions: [V; 9] = std::array::from_fn(|_| {
        let bits = s.op(block, "bufferUpdateCounter", Attr::NoUnwind, s.t.i32, 70, &[counter, inc]);
        s.m.cast(block, Cast::Bitcast, bits, s.t.f32)
    });
    std::array::from_fn(|i| positions[CORNERS[i / 3] * 3 + i % 3])
}

fn native_triangle_positions(s: &mut crate::emit::shader::Shader, block: usize, rq: V) -> [V; 9] {
    s.triangle_positions_6_10 = true;
    let ty = s.m.vector(9, s.t.f32);
    let positions = s.op(block, "rayQuery_CommittedTriangleObjectPosition.f32", Attr::NoUnwind, ty, 320, &[rq]);
    std::array::from_fn(|i| s.m.extract(block, positions, (CORNERS[i / 3] * 3 + i % 3) as u32))
}

fn heap_rtas_valid(s: &mut crate::emit::shader::Shader, block: usize, index: V, marker: V, limit: u32) -> V {
    let structure = s.m.i32(crate::emit::SHIFT_STRUCTURE);
    let set = s.m.bin(block, Bin::And, marker, structure);
    let marked = s.m.cmp(block, pred::EQ, set, structure);
    let end = s.m.i32(limit);
    let bounded = s.m.cmp(block, pred::IULT, index, end);
    s.m.bin(block, Bin::And, marked, bounded)
}

fn proceed_at_cap(s: &mut crate::emit::shader::Shader, block: usize, count: V) -> V {
    let cap = s.m.i32(RAY_QUERY_PROCEED_CAP);
    s.m.cmp(block, pred::IUGE, count, cap)
}

fn abort_query(s: &mut crate::emit::shader::Shader, block: usize, rq: V) {
    s.op(block, "rayQuery_Abort", Attr::NoUnwind, s.t.void, 181, &[rq]);
}

/// Emits `dx.op.rayQuery_TraceRayInline` (op 179) in `block` with `(rq, handle, flags, mask,
/// origin, clamped_tmin, direction, tmax)`.
#[allow(clippy::too_many_arguments)]
fn emit_trace_ray_inline(
    s: &mut crate::emit::shader::Shader,
    block: usize,
    rq: V,
    handle: V,
    flags: V,
    mask: V,
    origin: [V; 3],
    clamped_tmin: V,
    direction: [V; 3],
    tmax: V,
) {
    let mut args = vec![rq, handle, flags, mask];
    args.extend(origin);
    args.push(clamped_tmin);
    args.extend(direction);
    args.push(tmax);
    s.op(block, "rayQuery_TraceRayInline", Attr::NoUnwind, s.t.void, 179, &args);
}

/// `v`'s bits as an i32 that orders as the float does (in block `c`): -0 becomes +0, a
/// negative value's magnitude bits are flipped so it sorts below every positive one.
fn order_key(s: &mut crate::emit::shader::Shader, c: usize, v: V) -> V {
    let i32t = s.t.i32;
    let bits = s.m.cast(c, Cast::Bitcast, v, i32t);
    let neg_zero = s.m.i32((-0.0_f32).to_bits());
    let zero = s.m.i32(0);
    let is_neg_zero = s.m.cmp(c, pred::EQ, bits, neg_zero);
    let bits = s.m.select(c, is_neg_zero, zero, bits);
    let k31 = s.m.i32(31);
    let sign = s.m.bin(c, Bin::AShr, bits, k31);
    let low = s.m.i32(0x7fff_ffff);
    let flip = s.m.bin(c, Bin::And, sign, low);
    s.m.bin(c, Bin::Xor, bits, flip)
}

/// Emits DXIL ray-validity checks (`origin`, `direction` ordered, `tmin` and `tmax`
/// ordered, and `clamped_tmin <= tmax` compared on bit order via [`order_key`] so
/// the guard agrees with the range the host traces even where GPU float compares
/// flush subnormals to zero, #4550) in block `c`, returning `(valid, non_negative_tmin)`.
fn emit_ray_valid(
    s: &mut crate::emit::shader::Shader,
    c: usize,
    tmin: V,
    clamp_tmin: bool,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
) -> (V, V) {
    let clamped_tmin = if clamp_tmin {
        let zero_f = s.m.f32(0);
        // `fcmp ogt(tmin, +0.0)` with `select` guarantees `-0.0`, negative subnormals,
        // and NaN produce canonical `+0.0` (`0x0000_0000`) across all drivers.
        let tmin_pos = s.m.cmp(c, pred::OGT, tmin, zero_f);
        s.m.select(c, tmin_pos, tmin, zero_f)
    } else {
        tmin
    };
    let lo = order_key(s, c, clamped_tmin);
    let hi = order_key(s, c, tmax);
    let in_order = s.m.cmp(c, pred::SLE, lo, hi);
    let ordered = s.m.cmp(c, pred::ORD, tmin, tmax);
    let mut valid = s.m.bin(c, Bin::And, ordered, in_order);
    for &v in origin.iter().chain(&direction) {
        let ordered = s.m.cmp(c, pred::ORD, v, v);
        valid = s.m.bin(c, Bin::And, valid, ordered);
    }
    (valid, clamped_tmin)
}

#[cfg(test)]
mod ray_valid_tests {
    use super::*;
    use super::super::cube_least_level_tests::dxil_records;
    use crate::emit::shader::Shader;

    fn ftz(x: f32) -> f32 {
        if x.is_subnormal() {
            if x.is_sign_negative() { -0.0 } else { 0.0 }
        } else {
            x
        }
    }

    fn eval(flush_subnormals: bool, build: impl FnOnce(&mut Shader, usize) -> (V, V)) -> (u32, u32) {
        let mut shader = Shader::new(false);
        let c = shader.entry;
        let (a, b) = build(&mut shader, c);
        shader.m.terminate(c, Term::Ret);
        let mut values = Vec::<u32>::new();
        let mut constants = 0;
        dxil_records(&shader.m.write(), |blk, code, ops| {
            let Some(block) = blk else { return };
            let read = |i: usize| values[values.len() - ops[i] as usize];
            let f = |i: usize| {
                let x = f32::from_bits(read(i));
                if flush_subnormals { ftz(x) } else { x }
            };
            let bits = match (block, code) {
                (11, 4) => {
                    let n = (ops[0] >> 1) as u32;
                    if ops[0] & 1 == 0 { n } else { n.wrapping_neg() }
                }
                (11, 6) => ops[0] as u32,
                (12, 1) => {
                    constants = values.len();
                    return;
                }
                (12, 2) if ops[2] == Bin::And as u64 => read(0) & read(1),
                (12, 2) if ops[2] == Bin::Xor as u64 => read(0) ^ read(1),
                (12, 2) if ops[2] == Bin::AShr as u64 => ((read(0) as i32) >> (read(1) & 31)) as u32,
                (12, 3) if ops[2] == Cast::Bitcast as u64 => read(0),
                (12, 28) if ops[2] == u64::from(pred::EQ) => u32::from(read(0) == read(1)),
                (12, 28) if ops[2] == u64::from(pred::IULT) => u32::from(read(0) < read(1)),
                (12, 28) if ops[2] == u64::from(pred::IUGE) => u32::from(read(0) >= read(1)),
                (12, 28) if ops[2] == u64::from(pred::SLE) => u32::from((read(0) as i32) <= (read(1) as i32)),
                (12, 28) if ops[2] == u64::from(pred::OGT) => u32::from(f(0) > f(1)),
                (12, 28) if ops[2] == u64::from(pred::ORD) => u32::from(!f(0).is_nan() && !f(1).is_nan()),
                (12, 29) => read(usize::from(read(2) == 0)),
                (12, 10) => return,
                (12, _) => panic!("unexpected scalar instruction {code}: {ops:?}"),
                _ => return,
            };
            values.push(bits);
        });
        let resolve = |v: V| match v {
            V::Inst(i) => values[constants + i as usize],
            V::Const(i) => values[i as usize],
            _ => unreachable!(),
        };
        (resolve(a), resolve(b))
    }

    #[test]
    fn the_candidate_cap_is_4095() {
        for (count, expected) in [(0, 0), (4094, 0), (4095, 1), (4096, 1)] {
            assert_eq!(eval(false, |s, block| {
                let count = s.m.i32(count);
                let at_cap = proceed_at_cap(s, block, count);
                (at_cap, at_cap)
            }).0, expected);
        }
    }

    #[test]
    fn heap_rtas_requires_a_live_index_and_the_structure_marker() {
        for (index, marker, expected) in [(63, 0x80, 1), (63, 0x81, 1), (63, 0, 0), (63, 0x7f, 0), (64, 0x80, 0)] {
            assert_eq!(eval(false, |s, block| {
                let index = s.m.i32(index);
                let marker = s.m.i32(marker);
                let valid = heap_rtas_valid(s, block, index, marker, 64);
                (valid, valid)
            }).0, expected);
        }
    }

    #[test]
    fn traversal_skips_procedural_geometry_unless_explicitly_disabled() {
        for n in 0..sites::sites_listed() {
            let flags = sites::site(n as u32).unwrap().flags;
            assert_eq!(ray_flags(flags, true), flags | 0x200);
            assert_eq!(ray_flags(flags, false), flags & !0x200);
        }
    }

    #[test]
    fn nvapi_positions_declare_a_counter_uav_and_keep_all_nine_results() {
        let mut shader = Shader::new(false);
        shader.threads = Some([1, 1, 1]);
        let b = shader.entry;
        let rq = shader.m.i32(0);
        let positions = nvapi_op98_triangle_positions(&mut shader, b, rq);
        let output = shader.root_uav_handle(0);
        let undef = shader.m.undef(shader.t.i32);
        let mask = shader.m.i8(1);
        let align = shader.m.i32(4);
        for (i, v) in positions.into_iter().enumerate() {
            let offset = shader.m.i32(4 * i as u32);
            let word = shader.m.cast(b, Cast::Bitcast, v, shader.t.i32);
            shader.op(b, "rawBufferStore.i32", Attr::NoUnwind, shader.t.void, 140,
                &[output, offset, undef, word, undef, undef, undef, mask, align]);
        }
        shader.m.terminate(b, Term::Ret);
        let blob = shader.finish();
        assert!(crate::emit::uses_nvapi_op98(&blob));
        let container = crate::Container::parse(&blob).unwrap();
        let psv = container.part(crate::FourCC::PSV0).unwrap().data;
        let table = &psv[4 + u32::from_le_bytes(psv[..4].try_into().unwrap()) as usize..];
        assert_eq!(u32::from_le_bytes(table[..4].try_into().unwrap()), 2);
        let types: Vec<_> = table[8..].chunks_exact(24).take(2)
            .map(|r| u32::from_le_bytes(r[..4].try_into().unwrap())).collect();
        assert_eq!(types, [7, 9], "raw output followed by counter UAV, in dx.resources order");
        assert!(!crate::emit::uses_nvapi_op98(&[]));
    }

    /// Used by the native D3D12 readback test. One ray through (0.25, 0.25)
    /// compares the production op98 emitter with the SM 6.6 position copy.
    #[test]
    #[ignore = "writes the GPU parity fixture to LARP_RT_TEST_OUT"]
    fn emit_committed_position_readback_fixture() {
        for native in [false, true] {
            let (name, dxil) = if native { ("committed-readback.dxil", position_fixture(true)) }
                else { ("pool-readback.dxil", position_fixture(false)) };
            assert_eq!(crate::emit::uses_nvapi_op98(&dxil), native);
            std::fs::write(std::path::PathBuf::from(std::env::var_os("LARP_RT_TEST_OUT").unwrap()).join(name), dxil).unwrap();
        }
    }

    fn position_fixture(native: bool) -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        let b = s.entry;
        let handle = s.rtas_handle(sites::SLOT_RTAS);
        let output = s.root_uav_handle(0);
        let flags = s.m.i32(1); // FORCE_OPAQUE
        let rq = s.op(b, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[flags]);
        let z = s.m.f32(0);
        let one = s.m.f32(1.0_f32.to_bits());
        let xy = s.m.f32(0.25_f32.to_bits());
        let end = s.m.f32(32.0_f32.to_bits());
        let mask = s.m.i32(255);
        emit_trace_ray_inline(&mut s, b, rq, handle, flags, mask, [xy, xy, z], z, [z, z, one], end);
        let walk = s.m.new_block();
        let check = s.m.new_block();
        let hit = s.m.new_block();
        let exit = s.m.new_block();
        s.m.terminate(b, Term::Br(walk));
        let more = s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, s.t.i1, 180, &[rq]);
        s.m.terminate(walk, Term::CondBr(more, walk, check));
        let status = s.op(check, "rayQuery_StateScalar.i32", Attr::NoUnwind, s.t.i32, 184, &[rq]);
        let triangle = s.m.i32(1);
        let committed = s.m.cmp(check, pred::EQ, status, triangle);
        s.m.terminate(check, Term::CondBr(committed, hit, exit));
        let (positions, write) = if native {
            (nvapi_op98_triangle_positions(&mut s, hit, rq), hit)
        } else {
            let indices = [207, 209, 210].map(|op| s.op(hit, "rayQuery_StateScalar.i32", Attr::NoUnwind, s.t.i32, op, &[rq]));
            let array = s.root_uav_handle(sites::SLOT_INSTANCES);
            let pool = s.root_uav_handle(sites::SLOT_POOL);
            let mut q = PoolQuery { s: &mut s, cur: hit };
            (q.pool_triangle_positions(rq, committed, array, pool, indices), q.cur)
        };
        let yes = s.m.i32(0x8000_0000);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let bits = positions.map(|p| s.m.cast(write, Cast::Bitcast, p, s.t.i32));
        for (i, word) in std::iter::once(yes).chain(bits).enumerate() {
            let at = s.m.i32(i as u32 * 4);
            s.op(write, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
                &[output, at, undef, word, undef, undef, undef, mask, align]);
        }
        s.m.terminate(write, Term::Br(exit));
        s.m.terminate(exit, Term::Ret);
        s.finish()
    }

    #[test]
    fn native_positions_survive_the_opt_pipeline_as_a_single_vector_query() {
        let mut shader = Shader::new(false);
        shader.threads = Some([32, 1, 1]);
        shader.wave_size = Some(32);
        let b = shader.entry;
        let zero = shader.m.i32(0);
        let corners = native_triangle_positions(&mut shader, b, zero);
        let handle = shader.root_uav_handle(0);
        let undef = shader.m.undef(shader.t.i32);
        let mask = shader.m.i8(1);
        let align = shader.m.i32(4);
        for (index, position) in corners.into_iter().enumerate() {
            let at = shader.m.i32(4 * index as u32);
            let value = shader.m.cast(b, Cast::Bitcast, position, shader.t.i32);
            shader.op(b, "rawBufferStore.i32", Attr::NoUnwind, shader.t.void, 140,
                &[handle, at, undef, value, undef, undef, undef, mask, align]);
        }
        shader.m.terminate(b, Term::Ret);
        let blob = shader.finish();
        let container = crate::Container::parse(&blob).unwrap();
        let dxil = container.part(crate::FourCC::DXIL).unwrap().data;
        assert_eq!(u32::from_le_bytes(dxil[0..4].try_into().unwrap()), 0x5006a);
        assert_eq!(u32::from_le_bytes(dxil[12..16].try_into().unwrap()), 0x10a);
        let psv = container.part(crate::FourCC::PSV0).unwrap().data;
        assert_eq!(u32::from_le_bytes(psv[0..4].try_into().unwrap()), 60);
        let (mut calls, mut extracts) = (0, 0);
        dxil_records(&dxil[24..], |block, code, _| match (block, code) {
            (Some(12), 34) => calls += 1,
            (Some(12), 6) => extracts += 1,
            _ => {}
        });
        assert_eq!(calls, 12, "one query, nine stores, and two handle operations");
        assert_eq!(extracts, 9);
    }

    #[test]
    fn order_key_orders_subnormals_and_unifies_zeros() {
        let ordered = [
            f32::NEG_INFINITY.to_bits(),
            (-2.0f32).to_bits(),
            (-1.0f32).to_bits(),
            0x8000_0002, // -2 * min_subnormal
            0x8000_0001, // -min_subnormal
            0x0000_0000, // +0.0
            0x0000_0001, // +min_subnormal
            0x0000_0002, // +2 * min_subnormal
            1.0f32.to_bits(),
            f32::INFINITY.to_bits(),
        ];
        let key = |bits: u32| -> i32 {
            eval(false, |s, c| {
                let v = s.m.f32(bits);
                let k = order_key(s, c, v);
                (k, k)
            })
            .0 as i32
        };
        assert_eq!(key((-0.0f32).to_bits()), key(0.0f32.to_bits()));
        let keys: Vec<i32> = ordered.iter().copied().map(key).collect();
        for w in keys.windows(2) {
            assert!(w[0] < w[1], "not strictly ordered: {keys:?}");
        }
    }

    #[test]
    fn emit_ray_valid_rejects_inverted_subnormals_even_under_ftz() {
        const POS_SUB1: u32 = 0x0000_0001;
        const POS_SUB2: u32 = 0x0000_0002;
        const NEG_SUB1: u32 = 0x8000_0001;
        const POS_ZERO: u32 = 0x0000_0000;
        const NEG_ZERO: u32 = 0x8000_0000;
        const ONE: u32 = 0x3f80_0000;
        const QNAN: u32 = 0x7fc0_0000;

        let run = |ftz_mode: bool, tmin: u32, clamp: bool, tmax: u32, o0: u32, d0: u32| {
            eval(ftz_mode, |s, c| {
                let z = s.m.f32(POS_ZERO);
                let origin = [s.m.f32(o0), z, z];
                let dir = [s.m.f32(d0), z, z];
                let (tmin_v, tmax_v) = (s.m.f32(tmin), s.m.f32(tmax));
                emit_ray_valid(s, c, tmin_v, clamp, tmax_v, origin, dir)
            })
        };

        for ftz_mode in [false, true] {
            // +0.0 <= -subnormal is FALSE even when GPU float compare flushes subnormals.
            assert_eq!(run(ftz_mode, POS_ZERO, false, NEG_SUB1, POS_ZERO, ONE).0, 0);
            assert_eq!(run(ftz_mode, POS_ZERO, true, NEG_SUB1, POS_ZERO, ONE), (0, POS_ZERO));
            // Inverted positive subnormals rejected even under FTZ.
            assert_eq!(run(ftz_mode, POS_SUB2, false, POS_SUB1, POS_ZERO, ONE).0, 0);
            assert_eq!(run(ftz_mode, POS_SUB1, false, POS_ZERO, POS_ZERO, ONE).0, 0);
            // Ordered subnormals accepted.
            assert_eq!(run(ftz_mode, POS_SUB1, false, POS_SUB1, POS_ZERO, ONE).0, 1);
            assert_eq!(run(ftz_mode, POS_ZERO, false, POS_SUB1, POS_ZERO, ONE).0, 1);
            // clamp_tmin canonicalizes -0.0, negative subnormal, and NaN to +0.0.
            assert_eq!(run(ftz_mode, NEG_ZERO, true, POS_ZERO, POS_ZERO, ONE), (1, POS_ZERO));
            assert_eq!(run(ftz_mode, NEG_SUB1, true, ONE, POS_ZERO, ONE), (1, POS_ZERO));
            assert_eq!(run(ftz_mode, QNAN, true, ONE, POS_ZERO, ONE), (0, POS_ZERO));
            // NaN in tmax, origin, or direction rejects the ray.
            assert_eq!(run(ftz_mode, POS_ZERO, false, QNAN, POS_ZERO, ONE).0, 0);
            assert_eq!(run(ftz_mode, POS_ZERO, false, ONE, QNAN, ONE).0, 0);
            assert_eq!(run(ftz_mode, POS_ZERO, false, ONE, POS_ZERO, QNAN).0, 0);
        }
    }
}
#[cfg(test)]
mod tests {
    /// [`super::PoolQuery::synthetic_triangle`]'s corners, as floats.
    fn corners(direction: [f32; 3]) -> [[f32; 3]; 3] {
        let len2: f32 = direction.iter().map(|v| v * v).sum();
        if !(len2 > 0.0 && len2 < f32::INFINITY) {
            return [[0.0; 3]; 3];
        }
        let n = direction.map(|v| v * len2.max(1.0e-30).sqrt().recip());
        let sign = if n[2] >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + n[2]);
        let b = n[0] * n[1] * a;
        [[0.0; 3], [1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]], [b, sign + n[1] * n[1] * a, -n[1]]]
    }

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[test]
    fn grouped_corner_loads_require_vertices_from_both_producers() {
        use super::sites;
        let site = |hash, member| {
            let index = (0..sites::sites_listed())
                .find(|&i| sites::counter_site(i).is_some_and(|(h, m, _, _)| (h, m) == (hash, member)))
                .unwrap();
            sites::site(index as u32).unwrap()
        };
        let dead = site(0x0273_7aba_304c_298a, 0);
        assert!(dead.extended_fields() && !dead.needs_triangle_vertices());
        for member in [0, 1] {
            let producer = site(0x41d9_4341_5588_0e8a, member);
            assert!(producer.extended_fields() && producer.needs_triangle_vertices());
        }
    }

    #[test]
    #[ignore = "requires LARP_RT_TEST_CORPUS with native captures"]
    fn pool_bindings_follow_committed_vertex_consumption() {
        let dir = std::path::PathBuf::from(std::env::var_os("LARP_RT_TEST_CORPUS").unwrap());
        for (hash, uses_pool) in [("02737aba304c298a", false), ("41d9434155880e8a", true)] {
            let raw = std::fs::read(dir.join(format!("{hash}.dxbc"))).unwrap();
            let shader = crate::emit::translate(&raw).unwrap();
            assert!(shader.root_srvs.iter().copied().any(super::sites::is_rtas_slot));
            assert_eq!(shader.root_uavs.contains(&super::sites::SLOT_POOL), uses_pool);
            assert_eq!(shader.root_uavs.iter().any(|u| (248..252).contains(u)), uses_pool);
        }
    }

    /// The real corners as the loads' elements give them: the title's normal from them,
    /// (e0 - e3) x (e6 - e3), is the triangle's (v1 - v0) x (v2 - v0), which for a front face
    /// (clockwise seen from the ray's origin, D3D's default) faces the origin, as the stand-in
    /// corners' does.
    #[test]
    fn the_real_corners_keep_the_triangles_winding() {
        // (seen from the origin down +z, with y up: top, bottom right, bottom left, clockwise)
        let v = [[0.0, 1.0, 5.0], [1.0, -1.0, 5.0], [-1.0, -1.0, 5.0]];
        let e = super::CORNERS.map(|k| v[k]);
        let normal = cross(sub(e[0], e[1]), sub(e[2], e[1]));
        assert_eq!(normal, cross(sub(v[1], v[0]), sub(v[2], v[0])));
        assert!(dot(normal, [0.0, 0.0, 1.0]) < 0.0);
    }

    /// The stand-in corners are finite, their edges from the first an orthonormal pair, and
    /// the title's normal from them, (p - q) x (r - q), faces the ray's origin.
    #[test]
    fn the_stand_in_triangle_faces_the_ray_origin() {
        let directions = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.3, -0.4, 0.5], [-0.7, 0.2, -0.1]];
        for d in directions {
            let [p, q, r] = corners(d);
            assert!([p, q, r].into_iter().flatten().all(f32::is_finite));
            let (a, b) = (sub(q, p), sub(r, p));
            assert!(dot(a, b).abs() < 1.0e-5, "not orthogonal for {d:?}");
            assert!((dot(a, a) - 1.0).abs() < 1.0e-4 && (dot(b, b) - 1.0).abs() < 1.0e-4, "not unit for {d:?}");
            let normal = cross(sub(p, q), sub(r, q));
            let n = d.map(|v| v / dot(d, d).sqrt());
            assert!((0..3).all(|k| (normal[k] + n[k]).abs() < 1.0e-4), "{normal:?} does not face the origin for {d:?}");
        }
        assert!(corners([0.0; 3]).into_iter().flatten().all(|v| v == 0.0));
        assert!(corners([f32::INFINITY, 0.0, 0.0]).into_iter().flatten().all(|v| v == 0.0));
    }
}
