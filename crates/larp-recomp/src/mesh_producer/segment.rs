use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use std::arch::x86_64::{
    _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_ps, _mm_set1_epi32,
};

use super::contract::{
    DrawRow, MeshBindlessBatch, MeshBindlessItem, MeshSharedRoots, NO_ROOT, NO_ROWS,
};
use super::resolve::StaticDraw;
use super::verify::{Observer, take_outside_scope};
use super::*;

pub(super) const MAX_STATIC_DRAWS: usize = 64;
const _: () = assert!(MAX_SEGMENT_PIPELINES.is_multiple_of(4));
const NO_BATCH: u16 = u16::MAX;
const ROW_CAPACITY: usize = 0x8000;
const UNKNOWN_ROWS: [(u32, u16); ROOT_TABLES] = [(NO_ROWS, 0); ROOT_TABLES];
const _: () = assert!(ROW_CAPACITY >= 2 * ROOT_TABLES * MAX_TABLE_ROWS);
const _: () = assert!(NO_ROOT == ROOT_INDEX_UNUSED);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PipelineInputs {
    pub program: usize,
    pub stencil_ref: u32,
    pub blend: u16,
    pub depth_stencil: u16,
    pub raster: u8,
    pub sample: u8,
    pub topology: u8,
}

impl PipelineInputs {
    pub(super) unsafe fn read(ctx: usize) -> Self {
        unsafe {
            Self {
                program: read(ctx + ctx_field::GFX_PIPELINE_LAYOUT),
                stencil_ref: read(ctx + ctx_field::STENCIL_REF),
                blend: read(ctx + ctx_state::BLEND),
                depth_stencil: read(ctx + ctx_state::DEPTH_STENCIL),
                raster: read(ctx + ctx_state::RASTER),
                sample: read(ctx + ctx_state::SAMPLE),
                topology: read(ctx + ctx_field::TOPOLOGY),
            }
        }
    }

    unsafe fn write(&self, ctx: usize) {
        unsafe {
            write(ctx + ctx_field::GFX_PIPELINE_LAYOUT, self.program);
            write(ctx + ctx_field::STENCIL_REF, self.stencil_ref);
            write(ctx + ctx_state::BLEND, self.blend);
            write(ctx + ctx_state::DEPTH_STENCIL, self.depth_stencil);
            write(ctx + ctx_state::RASTER, self.raster);
            write(ctx + ctx_state::SAMPLE, self.sample);
            write(ctx + ctx_field::TOPOLOGY, self.topology);
        }
    }

    unsafe fn unapplied(&self, ctx: usize) -> u64 {
        unsafe {
            let differs = |differs: bool, bit: u64| if differs { bit } else { 0 };
            differs(
                read::<u8>(ctx + ctx_state::RASTER_APPLIED) != self.raster,
                RASTER_BIT,
            ) | differs(
                read::<u16>(ctx + ctx_state::DEPTH_STENCIL_APPLIED) != self.depth_stencil,
                DEPTH_STENCIL_BIT,
            ) | differs(
                read::<u32>(ctx + ctx_field::STENCIL_REF_APPLIED) != self.stencil_ref,
                DIRTY_STENCIL_REF,
            ) | differs(
                read::<u8>(ctx + ctx_field::TOPOLOGY_APPLIED) != self.topology,
                TOPOLOGY_BIT,
            )
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Draw {
    pub inputs: PipelineInputs,
    pub leaf: LeafCall,
    pub view: u64,
    pub word: u32,
    pub word_index: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RootShape {
    tables: [u8; ROOT_TABLES],
    reserved: [u8; 2],
    constants: u8,
    constant_count: u8,
    srvs: u8,
    srv_count: u8,
    uavs: u8,
    uav_count: u8,
}

const _: () = {
    assert!(layout_field::GFX_TABLE_INDICES == layout_field::GFX_ROOT_BYTES);
    assert!(layout_field::GFX_CONSTANTS_INDEX == layout_field::GFX_ROOT_BYTES + 6);
    assert!(layout_field::GFX_UAV_COUNT == layout_field::GFX_ROOT_BYTES + 11);
    assert!(size_of::<RootShape>() == 12);
};

impl RootShape {
    unsafe fn read(program: usize) -> Self {
        unsafe { read(program + layout_field::GFX_ROOT_BYTES) }
    }

    fn fits(&self, word_index: u8) -> bool {
        usize::from(self.srv_count) <= MAX_ROOT_VIEWS
            && usize::from(self.constant_count) <= MAX_ROOT_CONSTANTS
            && self.uav_count == 0
            && usize::from(word_index) < ITEM_CONSTANTS
    }
}

const fn program_tag(program: usize) -> u32 {
    (program >> 4) as u32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Pipeline {
    inputs: PipelineInputs,
    shape: RootShape,
    head: u16,
    tail: u16,
    tail_roots: LiveRoots,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LiveRoots {
    persistent: [u64; ROOT_TABLES],
    srvs: [u64; MAX_ROOT_VIEWS],
    constants: [u32; MAX_ROOT_CONSTANTS],
}

impl LiveRoots {
    #[inline(always)]
    unsafe fn read(ctx: usize, persistent: [u64; ROOT_TABLES]) -> Self {
        unsafe {
            let mut roots = Self {
                persistent,
                srvs: read(ctx + ctx_field::GFX_ROOT_SRVS),
                constants: read(ctx + ctx_field::GFX_ROOT_CONSTANTS),
            };
            roots.srvs[0] = 0;
            roots.constants[..ITEM_CONSTANTS].fill(0);
            roots
        }
    }

    #[inline(always)]
    unsafe fn moved(&self, ctx: usize, persistent: &[u64; ROOT_TABLES], shape: &RootShape) -> bool {
        if shape.srv_count <= 1 && usize::from(shape.constant_count) <= ITEM_CONSTANTS {
            return self.persistent != *persistent;
        }
        unsafe {
            let views = ctx + ctx_field::GFX_ROOT_SRVS;
            let words = ctx + ctx_field::GFX_ROOT_CONSTANTS;
            let view = |i| read::<u64>(views + 8 * i) ^ self.srvs[i];
            let word = |i| read::<u32>(words + 4 * i) ^ self.constants[i];
            let tables =
                (0..ROOT_TABLES).fold(0, |all, t| all | persistent[t] ^ self.persistent[t]);
            let views = (1..MAX_ROOT_VIEWS).fold(0, |all, i| all | view(i));
            let words = (ITEM_CONSTANTS..MAX_ROOT_CONSTANTS).fold(0, |all, i| all | word(i));
            tables | views | u64::from(words) != 0
        }
    }

    fn declared(&self, shape: &RootShape) -> MeshSharedRoots {
        let root = |root: u8, count: u8| if count != 0 { root } else { NO_ROOT };
        let mut roots = MeshSharedRoots {
            persistent: self.persistent,
            srvs: self.srvs,
            constants: self.constants,
            table_roots: shape.tables,
            srv_root: root(shape.srvs, shape.srv_count),
            srv_count: shape.srv_count,
            constant_root: root(shape.constants, shape.constant_count),
            constant_count: shape.constant_count,
        };
        roots.srvs[shape.srv_count.into()..].fill(0);
        roots.constants[shape.constant_count.into()..].fill(0);
        roots
    }
}

const DIFFERENCES: [Stat; 11] = [
    Stat::table_0_diff,
    Stat::table_1_diff,
    Stat::table_2_diff,
    Stat::table_3_diff,
    Stat::draw_view_diff,
    Stat::item_const_diff,
    Stat::persistent_table_diff,
    Stat::root_srv_diff,
    Stat::shared_const_diff,
    Stat::arg_buf_diff,
    Stat::quad_mask_diff,
];
const SPLITTING: u32 = 0b111_1100_0000;

const fn bit(differs: bool, at: usize) -> u32 {
    (differs as u32) << at
}

#[derive(Clone, Copy)]
struct Joined<'a> {
    roots: &'a MeshSharedRoots,
    item: &'a MeshBindlessItem,
    rows: &'a [DrawRow],
    arguments: ArgumentShape,
    quad_mask: u64,
}

impl Joined<'_> {
    fn table(&self, t: usize) -> &[DrawRow] {
        match self.item.tables[t] {
            NO_ROWS => &[],
            first => &self.rows[first as usize..][..usize::from(self.item.table_rows[t])],
        }
    }

    #[inline(always)]
    fn diagnostics(&self, other: &Self) -> u32 {
        let item = self.item;
        let tables = (0..ROOT_TABLES)
            .map(|t| {
                let same = item.tables[t] == other.item.tables[t]
                    && item.table_rows[t] == other.item.table_rows[t];
                bit(!same && self.table(t) != other.table(t), t)
            })
            .fold(0, |all, one| all | one);
        tables
            | bit(item.draw_view_va != other.item.draw_view_va, 4)
            | bit(item.constants != other.item.constants, 5)
    }

    #[inline(always)]
    fn differences(&self, other: &Self, diagnostics: bool) -> u32 {
        let detail = if diagnostics { self.diagnostics(other) } else { 0 };
        let roots = self.roots;
        let roots = if std::ptr::eq(roots, other.roots) {
            0
        } else {
            bit(roots.persistent != other.roots.persistent, 6)
                | bit(roots.srvs != other.roots.srvs, 7)
                | bit(roots.constants != other.roots.constants, 8)
        };
        detail
            | roots
            | bit(self.arguments != other.arguments, 9)
            | bit(self.quad_mask != other.quad_mask, 10)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ArgumentShape {
    resource: u64,
    stride: u16,
    kind: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Batch {
    shape: ArgumentShape,
    first: u16,
    last: u16,
    len: u16,
    pipeline: u16,
    next: u16,
    quad_mask: u64,
}

impl Batch {
    const fn is_contiguous(&self) -> bool {
        self.last - self.first + 1 == self.len
    }
}

#[derive(Clone, Copy, Default)]
struct Arguments {
    offset: u32,
    ring: u16,
    address: u64,
    shape: ArgumentShape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fence {
    Transition,
    Predicate,
    Handler,
    State,
    Draws,
    Pipelines,
    Order,
    Rows,
    ContextView,
    Submit,
    End,
}

impl Fence {
    const fn hands_over(self) -> bool {
        !matches!(
            self,
            Self::State
                | Self::Draws
                | Self::Pipelines
                | Self::Order
                | Self::Rows
                | Self::ContextView
        )
    }

    const fn stat(self) -> Stat {
        match self {
            Self::Transition => Stat::fence_transition,
            Self::Predicate => Stat::fence_predicate,
            Self::Handler => Stat::fence_handler,
            Self::State => Stat::fence_state,
            Self::Draws => Stat::fence_draws,
            Self::Pipelines => Stat::fence_pipelines,
            Self::Order => Stat::fence_order,
            Self::Rows => Stat::fence_rows,
            Self::ContextView => Stat::fence_ctx_view,
            Self::Submit => Stat::fence_submit,
            Self::End => Stat::fence_end,
        }
    }
}

#[repr(C)]
pub(super) struct Arena {
    items: [MeshBindlessItem; MAX_SEGMENT_DRAWS],
    gathered: [MeshBindlessItem; MAX_SEGMENT_DRAWS],
    follows: [u16; MAX_SEGMENT_DRAWS],
    leaves: [LeafCall; MAX_SEGMENT_DRAWS],
    batches: [Batch; MAX_SEGMENT_DRAWS],
    roots: [MeshSharedRoots; MAX_SEGMENT_DRAWS],
    pipelines: [Pipeline; MAX_SEGMENT_PIPELINES],
    program_tags: [u32; MAX_SEGMENT_PIPELINES],
    pub(super) statics: [StaticDraw; MAX_STATIC_DRAWS],
    pub(super) static_base: usize,
    pub(super) static_len: usize,
    len: usize,
    batch_len: usize,
    pipeline_len: usize,
    current: usize,
    pipeline_runs: u64,
    open: bool,
    color: bool,
    depth_direction: u8,
    ordered_by: u32,
    quad_mask: u64,
    shading_rate: u32,
    leftover: u64,
    forced: u64,
    plans: CapturePlans,
    rows: [DrawRow; ROW_CAPACITY],
    row_len: usize,
    known_rows: [(u32, u16); ROOT_TABLES],
    consumed_tables: u64,
    pub(super) bound_material: (usize, usize),
    pub(super) observer: Observer,
    pub(super) title_method_hits: [u64; TITLE_DRAW_METHODS.len()],
    stats: [u64; STATS],
}

impl Arena {
    pub(super) fn allocate() -> *mut Self {
        let layout = Layout::new::<Self>();
        let memory = unsafe { alloc_zeroed(layout) }.cast::<Self>();
        if memory.is_null() {
            handle_alloc_error(layout);
        }
        memory
    }

    fn find_pipeline(&self, inputs: &PipelineInputs) -> Option<usize> {
        let wanted = unsafe { _mm_set1_epi32(program_tag(inputs.program) as i32) };
        for (block, tags) in self.program_tags.as_chunks::<4>().0.iter().enumerate() {
            let first = 4 * block;
            if first >= self.pipeline_len {
                break;
            }
            let mut same = unsafe {
                let tags = _mm_loadu_si128(tags.as_ptr().cast());
                _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(tags, wanted)))
            };
            while same != 0 {
                let at = first + same.trailing_zeros() as usize;
                if at < self.pipeline_len && self.pipelines[at].inputs == *inputs {
                    return Some(at);
                }
                same &= same - 1;
            }
        }
        None
    }

    fn gather(&mut self, first: usize, len: usize) {
        let mut at = first;
        for slot in &mut self.gathered[..len] {
            *slot = self.items[at];
            at = usize::from(self.follows[at]);
        }
    }

    pub(super) fn forget_rows(&mut self) {
        self.known_rows = UNKNOWN_ROWS;
    }

    pub(super) fn counted(&self, stat: Stat) -> u64 {
        self.stats[stat as usize]
    }
}

pub(super) struct Worker<'a, H> {
    pub h: H,
    pub a: &'a mut Arena,
    pub tls: usize,
    pub ctx: usize,
    pub heap: (u64, u32),
    pub dry: bool,
}

const fn table_bit(t: usize) -> u64 {
    crate::sga_record::DIRTY_TABLE_0 << t
}

const fn table_bits(differs: [bool; ROOT_TABLES]) -> u64 {
    let mut bits = PIPELINE_BIT;
    let mut t = 0;
    while t < ROOT_TABLES {
        if differs[t] {
            bits |= table_bit(t);
        }
        t += 1;
    }
    bits
}

unsafe fn program_change_bits(from: usize, to: usize) -> u64 {
    unsafe {
        if from == 0 {
            return DIRTY_TABLE_BITS | PIPELINE_BIT;
        }
        table_bits(std::array::from_fn(|t| {
            let layout = |program: usize| -> usize {
                read(program + layout_field::GFX_TABLE_LAYOUTS + 8 * t)
            };
            let index =
                |program: usize| -> u8 { read(program + layout_field::GFX_TABLE_INDICES + t) };
            let (old, new) = (layout(from), layout(to));
            old == 0
                || new == 0
                || old != new && read::<u64>(old) != read::<u64>(new)
                || index(from) != index(to)
        }))
    }
}

struct Live {
    inputs: PipelineInputs,
    quad_mask: u64,
    shading_rate: u32,
    pending: u64,
    lo: u64,
    hi: u64,
    barriers: u32,
}

impl Live {
    unsafe fn take(ctx: usize) -> Self {
        unsafe {
            let live = Self {
                inputs: PipelineInputs::read(ctx),
                quad_mask: read(ctx + ctx_state::QUAD_MASK),
                shading_rate: read(ctx + ctx_state::SHADING_RATE),
                pending: read(ctx + ctx_field::PENDING_DIRTY),
                lo: read(ctx + ctx_field::DIRTY_LO),
                hi: read(ctx + ctx_field::DIRTY_HI),
                barriers: read(ctx + ctx_state::PENDING_BARRIERS),
            };
            write(ctx + ctx_field::PENDING_DIRTY, 0u64);
            write(ctx + ctx_field::DIRTY_LO, 0u64);
            write(ctx + ctx_state::PENDING_BARRIERS, 0u32);
            live
        }
    }

    unsafe fn restore(self, ctx: usize) {
        unsafe {
            self.inputs.write(ctx);
            write(ctx + ctx_state::QUAD_MASK, self.quad_mask);
            write(ctx + ctx_state::SHADING_RATE, self.shading_rate);
            write(ctx + ctx_field::PENDING_DIRTY, self.pending);
            write(ctx + ctx_field::DIRTY_LO, self.lo);
            write(ctx + ctx_field::DIRTY_HI, self.hi);
            write(ctx + ctx_state::PENDING_BARRIERS, self.barriers);
        }
    }
}

fn record_flags(draw: &Draw, arguments: &Arguments, shape: &RootShape, color: bool) -> u32 {
    let mut flags = draw.leaf.kind as u32;
    if shape.srv_count != 0 {
        flags |= record_flag::HAS_VARYING_VIEW | record_flag::VIEW_IS_SRV;
    }
    if !color {
        flags |= record_flag::DEPTH_ONLY;
    }
    if draw.leaf.kind != MeshEmitKind::DirectGroups && arguments.address == 0 {
        flags |= record_flag::ARGS_BY_RESOURCE;
    }
    flags
}

unsafe fn item_constants(ctx: usize, draw: &Draw, shape: &RootShape) -> [u32; ITEM_CONSTANTS] {
    unsafe {
        let mut constants: [u32; ITEM_CONSTANTS] = read(ctx + ctx_field::GFX_ROOT_CONSTANTS);
        constants[usize::from(draw.word_index)] = draw.word;
        std::array::from_fn(|at| {
            if at < usize::from(shape.constant_count) {
                constants[at]
            } else {
                0
            }
        })
    }
}

fn drain(counted: &mut [u64], totals: &[AtomicU64]) {
    for (total, count) in totals.iter().zip(counted) {
        if *count != 0 {
            total.fetch_add(std::mem::take(count), Relaxed);
        }
    }
}

struct BatchOrder {
    regroup: bool,
    batch: usize,
    pipeline: usize,
}

impl BatchOrder {
    fn next(&mut self, a: &Arena) -> Option<usize> {
        if !self.regroup {
            let batch = self.batch;
            self.batch += 1;
            return (batch < a.batch_len).then_some(batch);
        }
        if self.batch == usize::from(NO_BATCH) {
            if self.pipeline == a.pipeline_len {
                return None;
            }
            self.batch = usize::from(a.pipelines[self.pipeline].head);
            self.pipeline += 1;
        }
        let batch = self.batch;
        self.batch = usize::from(a.batches[batch].next);
        Some(batch)
    }
}

impl<H: Host> Worker<'_, H> {
    pub(super) fn add(&mut self, stat: Stat, amount: u64) {
        self.a.stats[stat as usize] += amount;
    }

    pub(super) fn forget(&mut self) {
        self.a.forget_rows();
        self.a.bound_material = (0, 0);
    }

    pub(super) fn publish_stats(&mut self) {
        self.add(Stat::verify_outside_scope, take_outside_scope());
        let recompiles = self.a.plans.take_recompiles();
        self.add(Stat::capture_plan_recompiles, recompiles);
        drain(&mut self.a.stats, self.h.totals());
        drain(&mut self.a.title_method_hits, self.h.title_method_hits());
    }

    pub(super) unsafe fn holds_submission(&self, held: bool) {
        unsafe {
            let guard: usize = read(self.ctx + ctx_field::CALLBACK_GUARD_PTR);
            let guard = AtomicU32::from_ptr(guard as *mut u32);
            if held {
                guard.fetch_add(GUARD_HOLD, std::sync::atomic::Ordering::AcqRel);
            } else {
                guard.fetch_sub(GUARD_HOLD, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }

    pub(super) unsafe fn submit_if_due(&mut self) {
        unsafe {
            let ctx = self.ctx;
            let guard: usize = read(ctx + ctx_field::CALLBACK_GUARD_PTR);
            if shared(guard) & 0x0c00_0000 != 0 || !self.h.submit_due(ctx) {
                return;
            }
            self.fence(Fence::Submit);
            let guard: usize = read(ctx + ctx_field::CALLBACK_GUARD_PTR);
            while shared(guard) & 0x0e00_0000 != 0x0200_0000 {
                self.h.guard_wait(guard);
            }
            self.h.submit_now(ctx);
            self.forget();
        }
    }

    unsafe fn arguments(&self, leaf: LeafCall) -> Option<Arguments> {
        unsafe {
            let shape = |resource, stride| ArgumentShape {
                resource,
                stride,
                kind: leaf.kind as u8,
            };
            Some(match leaf.kind {
                MeshEmitKind::DirectGroups => Arguments {
                    shape: shape(0, 0),
                    ..Default::default()
                },
                MeshEmitKind::Indirect32BSlot => {
                    let item = leaf.target as usize;
                    let flags = read::<u16>(item + indirect_item::FLAGS);
                    let start = if flags & indirect_item::OFFSET_FLAGS != 0 {
                        read(item + indirect_item::OFFSET)
                    } else {
                        0
                    };
                    let rings = self.h.image(rva::ARGUMENT_RINGS);
                    let ring = (0..3).find(|i| read::<u64>(rings + 8 * i) == leaf.target)?;
                    Arguments {
                        offset: leaf.amount.wrapping_add(start),
                        ring: ring as u16,
                        address: 0,
                        shape: shape(read(item + indirect_item::ARGUMENTS), 32),
                    }
                }
                MeshEmitKind::Indirect16BSlot => {
                    let base: u64 = read(self.h.image(title_rva::INDIRECT_HEAP_BASE));
                    let heap: u64 = read(self.h.image(title_rva::INDIRECT_HEAP_BUFFER));
                    Arguments {
                        offset: u32::try_from(leaf.target.checked_sub(base)?).ok()?,
                        ring: 0,
                        address: base,
                        shape: shape(heap, 16),
                    }
                }
            })
        }
    }

    unsafe fn admits_roots(&mut self, shape: &RootShape, word_index: u8) -> bool {
        if usize::from(word_index) >= ITEM_CONSTANTS {
            self.add(Stat::decline_word_index, 1);
            return false;
        }
        shape.fits(word_index)
    }

    pub(super) unsafe fn can_hold(
        &mut self,
        inputs: &PipelineInputs,
        leaf: LeafCall,
        word_index: u8,
    ) -> bool {
        unsafe {
            self.admits_roots(&RootShape::read(inputs.program), word_index)
                && self.arguments(leaf).is_some()
        }
    }

    unsafe fn take_dirty(&mut self, program: usize) -> u64 {
        unsafe {
            let ctx = self.ctx;
            let from: usize = read(ctx + ctx_field::GFX_PIPELINE_LAYOUT);
            let mut lo: u64 = read(ctx + ctx_field::DIRTY_LO);
            if from != program {
                lo |= program_change_bits(from, program);
                write(ctx + ctx_field::GFX_PIPELINE_LAYOUT, program);
            }
            if read::<u64>(ctx + ctx_state::VERTEX_DECLARATION) != 0 {
                write(ctx + ctx_state::VERTEX_DECLARATION, 0u64);
                lo |= DECLARATION_BIT;
            }
            if read::<u32>(ctx + ctx_field::VERTEX_SLOT_COUNT) != 0 {
                for at in [ctx_field::VERTEX_BUFFERS, ctx_field::VERTEX_PACKED] {
                    std::ptr::write_bytes((ctx + at) as *mut u8, 0, 0x100);
                }
                write(ctx + ctx_field::VERTEX_SLOT_COUNT, 0u32);
                lo |= VERTEX_SLOT_BIT;
            }
            let pending: u64 = read(ctx + ctx_field::PENDING_DIRTY);
            if pending | lo == 0 {
                return 0;
            }
            let mut merged = merge_dirty(pending, lo, read(ctx + ctx_field::DIRTY_HI));
            write(ctx + ctx_field::PENDING_DIRTY, 0u64);
            write(ctx + ctx_field::DIRTY_LO, merged.lo);
            write(ctx + ctx_field::DIRTY_HI, merged.hi);
            if merged.lo & DIRTY_CALLBACK_BITS != 0 {
                let callback: usize = read(ctx + ctx_field::DIRTY_CALLBACK);
                if callback != 0 {
                    let user = read(ctx + ctx_field::DIRTY_CALLBACK_USER);
                    self.h.publish_constants(callback, ctx, merged.lo, user);
                    let late: u64 = read(ctx + ctx_field::PENDING_DIRTY);
                    merged.lo = read::<u64>(ctx + ctx_field::DIRTY_LO) | late;
                    merged.hi = read::<u64>(ctx + ctx_field::DIRTY_HI) | late;
                    write(ctx + ctx_field::PENDING_DIRTY, 0u64);
                }
            }
            if merged.lo & DIRTY_TABLE_BITS != 0 {
                merged.hi |= DIRTY_TABLE_BITS;
                self.a.consumed_tables |= merged.lo & DIRTY_TABLE_BITS;
            }
            write(ctx + ctx_field::DIRTY_LO, 0u64);
            write(ctx + ctx_field::DIRTY_HI, merged.hi);
            let consumed = DIRTY_TABLE_BITS | DIRTY_CALLBACK_BITS | STATE_BITS | HARD_BITS;
            self.a.leftover |= merged.lo & !consumed;
            self.a.forced |= merged.lo & STATE_BITS;
            merged.lo
        }
    }

    unsafe fn captures(&self, shape: &RootShape, bits: u64) -> bool {
        unsafe {
            let persistent: [u64; ROOT_TABLES] = read(self.ctx + ctx_field::PERSISTENT_TABLES);
            (0..ROOT_TABLES).any(|t| {
                shape.tables[t] != ROOT_INDEX_UNUSED
                    && persistent[t] == 0
                    && (bits & table_bit(t) != 0 || self.a.known_rows[t].0 == NO_ROWS)
            })
        }
    }

    unsafe fn capture_tables(
        &mut self,
        program: usize,
        shape: &RootShape,
        bits: u64,
    ) -> ([u64; ROOT_TABLES], bool) {
        unsafe {
            let mut persistent = [0; ROOT_TABLES];
            let mut names_context_view = false;
            for t in 0..ROOT_TABLES {
                let stale = bits & table_bit(t) != 0;
                if stale {
                    self.a.known_rows[t] = (NO_ROWS, 0);
                }
                let at = self.a.len;
                self.a.items[at].tables[t] = NO_ROWS;
                self.a.items[at].table_rows[t] = 0;
                if shape.tables[t] == ROOT_INDEX_UNUSED {
                    self.a.stats[Stat::table_dirty_unused as usize] += u64::from(stale);
                    continue;
                }
                persistent[t] = read(self.ctx + ctx_field::PERSISTENT_TABLES + 8 * t);
                if persistent[t] != 0 {
                    continue;
                }
                if self.a.known_rows[t].0 == NO_ROWS {
                    names_context_view |= self.capture_table(program, t);
                } else {
                    let reused = u64::from(self.a.known_rows[t].1);
                    self.add(Stat::rows_reused, reused);
                }
                let (first, rows) = self.a.known_rows[t];
                self.a.items[at].tables[t] = first;
                self.a.items[at].table_rows[t] = rows;
            }
            (persistent, names_context_view)
        }
    }

    unsafe fn capture_table(&mut self, program: usize, t: usize) -> bool {
        unsafe {
            let a = &mut *self.a;
            a.consumed_tables |= table_bit(t);
            let layout: usize = read(program + layout_field::GFX_TABLE_LAYOUTS + 8 * t);
            if read::<u16>(layout + layout_field::TABLE_DESCRIPTORS) == 0 {
                return false;
            }
            let first = a.row_len;
            let out = &mut a.rows[first..];
            let table = self.h.capture_table(self.ctx, &mut a.plans, layout, out, self.heap);
            if table.rows != 0 {
                a.row_len = first + usize::from(table.rows);
                a.known_rows[t] = (first as u32, table.rows);
                a.stats[Stat::rows_captured as usize] += u64::from(table.rows);
            }
            table.names_context_view
        }
    }

    unsafe fn flush_state(&mut self, bits: u64) {
        unsafe {
            let tables = || read::<[u64; ROOT_TABLES]>(self.ctx + ctx_field::GFX_CACHED_TABLES);
            let before = cfg!(debug_assertions).then(tables);
            self.h.flush_state(self.ctx, bits);
            debug_assert!(before.is_none_or(|before| before == tables()));
        }
    }

    #[cold]
    pub(super) fn refuse(&mut self, reason: Stat, draws: u64) {
        static REPORTED: std::sync::Once = std::sync::Once::new();
        self.add(reason, draws);
        REPORTED.call_once(|| {
            tracing::error!("mesh_producer draws refused, {draws} are lost: {reason:?}")
        });
    }

    unsafe fn open(&mut self, draw: &Draw, hard: u64) {
        unsafe {
            let ctx = self.ctx;
            if read::<u32>(ctx + ctx_state::PENDING_BARRIERS) != 0 {
                self.h.pre_bind(ctx);
            }
            if hard != 0 {
                let live = PipelineInputs::read(ctx);
                draw.inputs.write(ctx);
                self.flush_state(hard | PIPELINE_BIT | draw.inputs.unapplied(ctx));
                live.write(ctx);
            }
            let a = &mut *self.a;
            a.open = true;
            a.color = read::<u32>(ctx + ctx_state::TARGET_COUNT) != 0;
            a.ordered_by = if a.color {
                Stat::ordered_color as u32
            } else {
                0
            };
            a.depth_direction = 0;
            a.quad_mask = read(ctx + ctx_state::QUAD_MASK);
            a.shading_rate = read(ctx + ctx_state::SHADING_RATE);
        }
    }

    unsafe fn pipeline(&mut self, draw: &Draw) -> usize {
        unsafe {
            let inputs = &draw.inputs;
            let a = &mut *self.a;
            if a.pipeline_len != 0 && a.pipelines[a.current].inputs == *inputs {
                return a.current;
            }
            if let Some(found) = a.find_pipeline(inputs) {
                a.current = found;
                a.pipeline_runs += 1;
                return found;
            }
            if a.pipeline_len == MAX_SEGMENT_PIPELINES {
                self.fence(Fence::Pipelines);
                self.open(draw, 0);
            }
            if !self.a.color {
                let mut reason = self.order_matters(inputs);
                if self.a.pipeline_len != 0 && reason.is_some() != (self.a.ordered_by != 0) {
                    self.fence(Fence::Order);
                    self.open(draw, 0);
                    reason = self.order_matters(inputs);
                }
                self.a.ordered_by = reason.map_or(self.a.ordered_by, |stat| stat as u32);
            }
            let a = &mut *self.a;
            let len = a.pipeline_len;
            a.pipelines[len] = Pipeline {
                inputs: *inputs,
                shape: RootShape::read(inputs.program),
                head: NO_BATCH,
                tail: NO_BATCH,
                tail_roots: LiveRoots::default(),
            };
            a.program_tags[len] = program_tag(inputs.program);
            a.pipeline_len = len + 1;
            a.current = len;
            a.pipeline_runs += 1;
            len
        }
    }

    unsafe fn order_matters(&mut self, inputs: &PipelineInputs) -> Option<Stat> {
        unsafe {
            let slot = usize::from(inputs.depth_stencil);
            if slot >= DEPTH_STATE_CAPACITY {
                return Some(Stat::ordered_depth_state);
            }
            let state: usize = read(self.h.image(rva::DEPTH_STATES) + 8 * slot);
            if state == 0 {
                return Some(Stat::ordered_depth_state);
            }
            if read::<u8>(state + 0x48) != 0 {
                return Some(Stat::ordered_stencil_write);
            }
            let writes = read::<u32>(state + 0x10) != 0
                && read::<u32>(state + 0x14) != 0
                && read::<u8>(self.ctx + ctx_state::DEPTH_READ_ONLY) == 0;
            if writes {
                let direction = match read::<u32>(state + 0x18) {
                    2 | 4 => 1,
                    5 | 7 => 2,
                    _ => return Some(Stat::ordered_depth_state),
                };
                if self.a.depth_direction | direction == 3 {
                    return Some(Stat::ordered_depth_state);
                }
                self.a.depth_direction = direction;
            }
            let other = program_field::OTHER_STAGES
                .iter()
                .any(|&at| read::<usize>(inputs.program + at) != 0);
            if other {
                return Some(Stat::ordered_program);
            }
            let pixel: usize = read(inputs.program + program_field::PIXEL);
            if pixel == 0 {
                return None;
            }
            let traits = self.h.classify(PixelProgram {
                object: pixel,
                container: read(pixel + shader_field::CONTAINER),
                container_len: read(pixel + shader_field::CONTAINER_LEN),
                hash: read(pixel + shader_field::HASH),
            });
            match traits {
                None => Some(Stat::ordered_pixel_unclassified),
                Some(traits) if traits.writes_uav => Some(Stat::ordered_pixel_uav),
                Some(_) => None,
            }
        }
    }

    pub(super) unsafe fn hold(&mut self, draw: &Draw) -> bool {
        unsafe {
            let ctx = self.ctx;
            let Some(arguments) = self.arguments(draw.leaf) else {
                self.refuse(Stat::unemitted_arguments, 1);
                return false;
            };
            let shape = RootShape::read(draw.inputs.program);
            if !self.admits_roots(&shape, draw.word_index) {
                self.refuse(Stat::unemitted_roots, 1);
                return false;
            }
            if self.a.len == MAX_SEGMENT_DRAWS {
                self.fence(Fence::Draws);
            }
            if read::<usize>(ctx + ContextClass::Gfx.command_list()) == 0 {
                self.h.ensure_list(ctx);
            }
            let bits = self.take_dirty(draw.inputs.program);
            let mut first_split = Stat::diff_pso_or_first;
            if self.a.open {
                let mask_changed = read::<u64>(ctx + ctx_state::QUAD_MASK) != self.a.quad_mask;
                if mask_changed
                    || bits & HARD_BITS != 0
                    || read::<u32>(ctx + ctx_state::SHADING_RATE) != self.a.shading_rate
                {
                    if mask_changed && self.a.pipelines[self.a.current].inputs == draw.inputs {
                        first_split = Stat::quad_mask_diff;
                    }
                    self.fence(Fence::State);
                }
            }
            if self.a.row_len + ROOT_TABLES * MAX_TABLE_ROWS > ROW_CAPACITY
                && self.captures(&shape, bits)
            {
                self.fence(Fence::Rows);
            }
            if !self.a.open {
                self.open(draw, bits & HARD_BITS);
            }
            let pipeline = self.pipeline(draw);
            let (persistent, names_context_view) =
                self.capture_tables(draw.inputs.program, &shape, bits);
            self.push(draw, &arguments, pipeline, &persistent, first_split);
            write(ctx + ctx_field::RECORDED_FLAG, 1u8);
            if names_context_view {
                self.fence(Fence::ContextView);
            }
            true
        }
    }

    #[inline(always)]
    unsafe fn push(
        &mut self,
        draw: &Draw,
        arguments: &Arguments,
        pipeline: usize,
        persistent: &[u64; ROOT_TABLES],
        first_split: Stat,
    ) {
        unsafe {
            let ctx = self.ctx;
            let a = &mut *self.a;
            let shape = a.pipelines[pipeline].shape;
            let at = a.len;
            let tail = if a.ordered_by == 0 {
                usize::from(a.pipelines[pipeline].tail)
            } else {
                a.batch_len.wrapping_sub(1)
            };
            let same_pipeline =
                tail < a.batch_len && usize::from(a.batches[tail].pipeline) == pipeline;
            let direct = draw.leaf.kind == MeshEmitKind::DirectGroups;
            let item = &mut a.items[at];
            item.flags = record_flags(draw, arguments, &shape, a.color);
            item.sequence = at as u32;
            item.arg_offset_or_groups_x = if direct {
                draw.leaf.amount
            } else {
                arguments.offset
            };
            item.groups_y_or_stride = if direct { 1 } else { arguments.shape.stride };
            item.groups_z_or_ring = if direct { 1 } else { arguments.ring };
            item.draw_view_va = if shape.srv_count != 0 { draw.view } else { 0 };
            item.constants = item_constants(ctx, draw, &shape);
            let known = same_pipeline && !a.pipelines[pipeline].tail_roots.moved(ctx, persistent, &shape);
            let roots = if known { tail } else { a.batch_len };
            if !known {
                let live = LiveRoots::read(ctx, *persistent);
                a.roots[roots] = live.declared(&shape);
                a.pipelines[pipeline].tail_roots = live;
            }
            let joins = if same_pipeline {
                let joined = |batch: usize, item: usize, arguments, quad_mask| Joined {
                    roots: &a.roots[batch],
                    item: &a.items[item],
                    rows: &a.rows,
                    arguments,
                    quad_mask,
                };
                let held = &a.batches[tail];
                let old = joined(tail, held.last.into(), held.shape, held.quad_mask);
                let new = joined(roots, at, arguments.shape, a.quad_mask);
                let differs = new.differences(&old, self.h.diff_diag());
                let mut left = differs;
                while left != 0 {
                    a.stats[DIFFERENCES[left.trailing_zeros() as usize] as usize] += 1;
                    left &= left - 1;
                }
                differs & SPLITTING == 0
            } else {
                let reason = if a.ordered_by != 0 && a.pipelines[pipeline].tail != NO_BATCH {
                    Stat::ordered_not_adjacent
                } else {
                    first_split
                };
                a.stats[reason as usize] += 1;
                false
            };
            if !joins {
                let batch = a.batch_len;
                if roots != batch {
                    a.roots[batch] = a.roots[roots];
                }
                a.batches[batch] = Batch {
                    shape: arguments.shape,
                    first: at as u16,
                    last: at as u16,
                    len: 1,
                    pipeline: pipeline as u16,
                    next: NO_BATCH,
                    quad_mask: a.quad_mask,
                };
                let run = &mut a.pipelines[pipeline];
                if run.tail == NO_BATCH {
                    run.head = batch as u16;
                } else {
                    a.batches[usize::from(run.tail)].next = batch as u16;
                }
                run.tail = batch as u16;
                a.batch_len = batch + 1;
            }
            if joins {
                let joined = &mut a.batches[tail];
                let last = usize::from(joined.last);
                a.follows[last] = at as u16;
                joined.last = at as u16;
                joined.len += 1;
                a.stats[Stat::draws_coalesced as usize] += 1;
                a.stats[Stat::draws_coalesced_far as usize] += u64::from(last + 1 != at);
            }
            a.leaves[at] = draw.leaf;
            a.len = at + 1;
            a.stats[Stat::draws_held as usize] += 1;
            a.stats[Stat::draws_direct as usize] += u64::from(direct);
        }
    }

    fn order(&self) -> BatchOrder {
        let regroup = self.a.pipeline_len > 1 && self.a.ordered_by == 0;
        BatchOrder {
            regroup,
            batch: if regroup { usize::from(NO_BATCH) } else { 0 },
            pipeline: 0,
        }
    }

    pub(super) unsafe fn fence(&mut self, reason: Fence) {
        unsafe {
            if self.a.open {
                self.a.open = false;
                if self.a.len != 0 {
                    self.add(Stat::fences_hit, 1);
                    self.add(reason.stat(), 1);
                    self.flush();
                }
            }
            let leftover = std::mem::take(&mut self.a.leftover);
            if leftover != 0 {
                or_u64(self.ctx + ctx_field::DIRTY_LO, leftover);
            }
            if !reason.hands_over() {
                return;
            }
            let consumed = std::mem::take(&mut self.a.consumed_tables);
            if consumed != 0 {
                self.a.forget_rows();
                for t in (0..ROOT_TABLES).filter(|&t| consumed & table_bit(t) != 0) {
                    write(self.ctx + ctx_field::GFX_CACHED_TABLES + 8 * t, 0u64);
                }
                or_u64(self.ctx + ctx_field::DIRTY_LO, DIRTY_TABLE_BITS);
            }
        }
    }

    unsafe fn flush(&mut self) {
        unsafe {
            let ctx = self.ctx;
            self.note_segment();
            if self.a.static_len != 0 {
                self.assign_cull_slots();
            }
            let live = Live::take(ctx);
            let inputs = live.inputs;
            write(ctx + ctx_state::QUAD_MASK, self.a.quad_mask);
            write(ctx + ctx_state::SHADING_RATE, self.a.shading_rate);
            let mut bound = usize::MAX;
            let mut order = self.order();
            while let Some(batch) = order.next(self.a) {
                self.emit(batch, &mut bound);
            }
            live.restore(ctx);
            or_u64(
                ctx + ctx_field::DIRTY_LO,
                PIPELINE_BIT | BLEND_BIT | DIRTY_ROOT_ARGS | inputs.unapplied(ctx),
            );
            let a = &mut *self.a;
            a.static_base += a.len;
            a.len = 0;
            a.batch_len = 0;
            a.pipeline_len = 0;
            a.current = 0;
            a.pipeline_runs = 0;
            a.row_len = 0;
            a.forget_rows();
        }
    }

    fn note_segment(&mut self) {
        let a = &mut *self.a;
        let before = a.pipeline_runs;
        let pipelines = a.pipeline_len as u64;
        if a.ordered_by != 0 {
            a.stats[a.ordered_by as usize] += 1;
        }
        let (outcome, after) = match (a.pipeline_len, a.ordered_by) {
            (1, _) => (Stat::segments_one_pipeline, 1),
            (_, 0) => (Stat::segments_regrouped, pipelines),
            _ => (Stat::segments_ordered, before),
        };
        a.stats[outcome as usize] += 1;
        a.stats[Stat::pso_runs_before as usize] += before;
        a.stats[Stat::pso_runs_after as usize] += after;
        a.stats[Stat::batches_emitted as usize] += a.batch_len as u64;
    }

    unsafe fn assign_cull_slots(&mut self) {
        unsafe {
            let mut order = self.order();
            while let Some(batch) = order.next(self.a) {
                let Batch { first, len, .. } = self.a.batches[batch];
                let mut next = usize::from(first);
                for _ in 0..len {
                    let at = next;
                    next = usize::from(self.a.follows[at]);
                    let index = self.a.static_base + at;
                    let Some((leaf, word)) = self.place_static(index) else {
                        continue;
                    };
                    let step = leaf.amount.wrapping_sub(self.a.leaves[at].amount);
                    let word_index = usize::from(self.a.statics[index].draw.word_index);
                    let item = &mut self.a.items[at];
                    item.arg_offset_or_groups_x = item.arg_offset_or_groups_x.wrapping_add(step);
                    item.constants[word_index] = word;
                    self.a.leaves[at] = leaf;
                }
            }
        }
    }

    unsafe fn emit(&mut self, batch: usize, bound: &mut usize) {
        unsafe {
            let ctx = self.ctx;
            let held = self.a.batches[batch];
            let (first, len) = (usize::from(held.first), usize::from(held.len));
            let pipeline = usize::from(held.pipeline);
            if *bound != pipeline {
                *bound = pipeline;
                let inputs = self.a.pipelines[pipeline].inputs;
                inputs.write(ctx);
                let forced = std::mem::take(&mut self.a.forced);
                self.flush_state(PIPELINE_BIT | BLEND_BIT | forced | inputs.unapplied(ctx));
            }
            if read::<u64>(ctx + ctx_field::PIPELINE) == 0 {
                self.add(Stat::null_pipeline_draws, len as u64);
                return;
            }
            let contiguous = held.is_contiguous();
            if !contiguous {
                self.a.gather(first, len);
            }
            let a = &*self.a;
            let taken = self.h.sink().is_some_and(|sink| {
                sink.emit(&MeshBindlessBatch {
                    command_list: read(ctx + ContextClass::Gfx.command_list()),
                    arg_resource: held.shape.resource,
                    roots: &a.roots[batch],
                    items: if contiguous {
                        &a.items[first..first + len]
                    } else {
                        &a.gathered[..len]
                    },
                    rows: &a.rows[..a.row_len],
                })
            });
            if taken {
                self.add(Stat::sink_batches, 1);
            } else {
                self.add(Stat::unemitted_batches, 1);
                self.refuse(Stat::unemitted_batch_draws, len as u64);
            }
        }
    }

    pub(super) unsafe fn set_topology(&mut self, topology: u8) {
        unsafe {
            let ctx = self.ctx;
            if read::<u8>(ctx + ctx_field::TOPOLOGY) == topology {
                return;
            }
            write(ctx + ctx_field::TOPOLOGY, topology);
            let differs = read::<u8>(ctx + ctx_field::TOPOLOGY_APPLIED) != topology;
            let lo = read::<u64>(ctx + ctx_field::DIRTY_LO) & !TOPOLOGY_BIT;
            let bit = if differs { TOPOLOGY_BIT } else { 0 };
            write(ctx + ctx_field::DIRTY_LO, lo | bit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_item_roots_leave_persistent_tables_as_the_only_shared_input() {
        let mut ctx = vec![0u64; (ctx_field::GFX_ROOT_SRVS.max(ctx_field::GFX_ROOT_CONSTANTS) + 128) / 8];
        let base = ctx.as_mut_ptr() as usize;
        let live = LiveRoots::default();
        let mut shape = RootShape { srv_count: 1, constant_count: 4, ..Default::default() };
        unsafe {
            write(base + ctx_field::GFX_ROOT_SRVS + 8, 7u64);
            write(base + ctx_field::GFX_ROOT_CONSTANTS + 16, 3u32);
            assert!(!live.moved(base, &[0; 4], &shape));
            assert!(live.moved(base, &[0, 1, 0, 0], &shape));
            shape.srv_count = 2;
            assert!(live.moved(base, &[0; 4], &shape));
            shape.srv_count = 1;
            shape.constant_count = 5;
            assert!(live.moved(base, &[0; 4], &shape));
        }
    }

    #[test]
    fn every_difference_sets_its_own_bit_and_hides_no_other() {
        #[derive(Clone)]
        struct Side {
            roots: MeshSharedRoots,
            item: MeshBindlessItem,
            rows: [DrawRow; 8],
            arguments: ArgumentShape,
            quad_mask: u64,
        }
        impl Side {
            fn joined(&self) -> Joined<'_> {
                Joined {
                    roots: &self.roots,
                    item: &self.item,
                    rows: &self.rows,
                    arguments: self.arguments,
                    quad_mask: self.quad_mask,
                }
            }
        }
        let same = Side {
            roots: MeshSharedRoots {
                persistent: [0; 4],
                srvs: [0; 8],
                constants: [0; 16],
                table_roots: [0; 4],
                srv_root: 0,
                srv_count: 8,
                constant_root: 0,
                constant_count: 16,
            },
            item: MeshBindlessItem {
                flags: 0,
                sequence: 0,
                arg_offset_or_groups_x: 0,
                groups_y_or_stride: 0,
                groups_z_or_ring: 0,
                draw_view_va: 0,
                constants: [0; 4],
                tables: [0, 2, 4, 6],
                table_rows: [2; 4],
            },
            rows: [[0; 8]; 8],
            arguments: ArgumentShape::default(),
            quad_mask: 0,
        };
        let changes: [fn(&mut Side); DIFFERENCES.len()] = [
            |side| side.rows[1][7] = 1,
            |side| side.rows[3][0] = 1,
            |side| side.item.table_rows[2] = 1,
            |side| side.item.tables[3] = NO_ROWS,
            |side| side.item.draw_view_va = 1,
            |side| side.item.constants[3] = 1,
            |side| side.roots.persistent[2] = 1,
            |side| side.roots.srvs[7] = 1,
            |side| side.roots.constants[4] = 1,
            |side| side.arguments.stride = 1,
            |side| side.quad_mask = 1,
        ];
        let moved = |side: &Side| {
            let mut side = side.clone();
            let mut rows = [[0; 8]; 16];
            rows[8..].copy_from_slice(&side.rows);
            for first in side
                .item
                .tables
                .iter_mut()
                .filter(|first| **first != NO_ROWS)
            {
                *first += 8;
            }
            (side, rows)
        };
        for made in 0..1u32 << changes.len() {
            let mut next = same.clone();
            for (at, change) in changes.iter().enumerate() {
                if made >> at & 1 != 0 {
                    change(&mut next);
                }
            }
            let (next, mut rows) = moved(&next);
            rows[..8].copy_from_slice(&same.rows);
            let next = Joined {
                rows: &rows,
                ..next.joined()
            };
            assert_eq!(next.differences(&same.joined(), true), made, "{made:#b}");
            assert_eq!(next.differences(&same.joined(), false), made & SPLITTING, "{made:#b}");
        }
    }
}
