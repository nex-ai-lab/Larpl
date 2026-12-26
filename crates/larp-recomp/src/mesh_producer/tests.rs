use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;

use super::contract::{MeshBindlessBatch, MeshBindlessItem, MeshSharedRoots, NO_ROWS, UNNAMED_ROW};
use super::segment::{Draw, Fence, PipelineInputs};
use super::verify::{REPORTED_EXTRA_PER_SOURCE, REPORTED_MISMATCHES, takes_report};
use super::segment::Worker;
use super::walk::{self, static_run, walk_list};
use super::*;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

pub(crate) fn allocations(run: impl FnOnce()) -> u64 {
    let before = ALLOCATIONS.get();
    run();
    ALLOCATIONS.get() - before
}

const LIST: usize = 0x11_0000;
const STATE_OBJECT: u64 = 0x22_0000;
const HEAP: u64 = 0x7000_0000;
const HEAP_BUFFER: u64 = 0x33_0000;
const RING_BUFFER: u64 = 0x44_0000;
const DESCRIPTORS: u64 = 0x9000_0000;
const VIEW_HEAP: (u64, u32) = (DESCRIPTORS, 0x10_0000);
const TABLE_SPACE: u64 = 0x8000_0000;
const TABLE_ROWS: usize = 11;
const PIXEL_FREE: u64 = 1;
const PIXEL_WRITES_UAV: u64 = 2;
const PIXEL_UNKNOWN: u64 = 3;
const TEXTURE_CODE: u16 = 1 << 2;
const CONSTANT_CODE: u16 = 2 << 2 | 1;
const PUBLISHED_CODE: u16 = 3 << 2 | 1;
const GEOMETRY_SLOT_CODE: u16 = 4 << 2;
const INSTANCE_SLOT_CODES: [u16; 4] = [5 << 2, 6 << 2, 7 << 2, 8 << 2];
const HANDLER_VIEW_SLOT_CODES: [u16; 2] = [9 << 2, 10 << 2];
const OVERRIDDEN_RASTER: u8 = 0x5e;
const DEPTH_LESS: u16 = 1;
const DEPTH_GREATER: u16 = 2;
const DEPTH_STENCIL_WRITE: u16 = 3;
const DEPTH_EQUAL_WRITE: u16 = 4;

const ABANDONED_LAYERS: usize = 0x9c3_b750;
const ABANDONED_VISIBILITY_MODES: usize = 0x75e_ace0;
const LAST_ADDED_SLOT: u8 = 25;
const TABLE_SLOTS: usize = LAST_ADDED_SLOT as usize + 1;

const REGIONS: [usize; 22] = [
    rva::RASTER_CULL_MODES,
    rva::DEPTH_STATES,
    ABANDONED_VISIBILITY_MODES,
    rva::VISIBILITY_TABLE_LOAD,
    rva::GEOMETRY_CODE,
    rva::CULL_BANKS,
    rva::ARGUMENT_RINGS,
    rva::NO_INSTANCE_VIEW,
    rva::INSTANCE_CODES,
    rva::NO_MASK_VIEW,
    ABANDONED_LAYERS,
    rva::LAYER_TABLE_LOAD,
    rva::TEXTURE_SLOTS,
    rva::SPLIT_GEOMETRY,
    rva::SPLIT_ALLOWED,
    rva::HANDLER_VIEW_CODES,
    rva::FRAME_COUNTER,
    rva::DESCRIPTOR_BASE,
    rva::TEXTURE_INDICES_CODE,
    rva::TEXTURE_INDEX_BASE,
    title_rva::INDIRECT_HEAP_BASE,
    title_rva::INDIRECT_HEAP_BUFFER,
];
const REGION_BYTES: usize = 0x1000;
const CODE: usize = 0x1_4000_0000;
const TITLE_DATA: std::ops::Range<usize> = 0x75d_f000..0xa94_4000;
const CONSTANT_HEAP_BASE: usize = 0x75d_f140;
const DEVICE: usize = 0x875_9d00;
const CONSTANT_BLOCKS: usize = 0x7440;
const CONSTANT_OBJECTS: usize = 0x5540;
const PLACED_VIEWS: usize = 0x3_21a0;

#[derive(Clone, Debug, PartialEq)]
struct Drawn {
    program: usize,
    blend: u16,
    depth_stencil: u16,
    raster: u8,
    topology: u8,
    stencil_ref: u32,
    quad_mask: u64,
    texture: u64,
    material_constants: u64,
    published: u64,
    geometry: u64,
    visibility: u64,
    mask: u64,
    instances: [u64; 2],
    handler_views: [u64; 2],
    view: u64,
    word: u32,
    leaf: LeafCall,
}

#[derive(Clone, Debug, PartialEq)]
enum Event {
    Draw(Drawn),
    TitleWalk,
    TitleStatic,
    TitleHandler(usize),
    Transition(u16, u16),
    Predicate(usize),
    Submit,
    Set(TitleSetting),
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Contents([u64; 11]);

impl Contents {
    fn rows(&self) -> [DrawRow; 11] {
        std::array::from_fn(|slot| {
            let value = self.0[slot];
            [
                slot as u32,
                value as u32,
                (value >> 32) as u32,
                0,
                0,
                0,
                0,
                0,
            ]
        })
    }

    fn of(rows: &[DrawRow]) -> Self {
        let mut contents = Self::default();
        for (slot, row) in rows.iter().enumerate() {
            if row[0] == UNNAMED_ROW {
                continue;
            }
            assert_eq!(row[0], slot as u32, "a row out of its place");
            contents.0[slot] = u64::from(row[1]) | u64::from(row[2]) << 32;
        }
        contents
    }
}

#[derive(Default)]
struct Device {
    pipeline: PipelineInputs,
    quad_mask: u64,
    table: u64,
    view: u64,
    constants: [u32; MAX_ROOT_CONSTANTS],
}

#[derive(Default)]
struct Log {
    events: Vec<Event>,
    tables: HashMap<u64, Contents>,
    device: Device,
    state_flushes: usize,
    flushed: u64,
    handle_binds: usize,
    material_settles: Vec<(usize, u32)>,
    uploads: Vec<(u16, Vec<u8>)>,
    owners: Vec<u64>,
    placed: usize,
    views: Vec<(u16, PlacedView)>,
    title_leaves: Vec<Drawn>,
    released: Vec<u64>,
    title_draws: usize,
    title_fills: usize,
}

struct World {
    memory: Vec<u64>,
    used: Cell<usize>,
    regions: usize,
    tls: usize,
    ctx: usize,
    filter: usize,
    tables: Cell<WorkerTables>,
    totals: Totals,
    flag_declines: FlagDeclines,
    title_method_hits: TitleMethodHits,
    object: Cell<usize>,
    log: RefCell<Log>,
    sink: Cell<Option<&'static dyn MeshSink>>,
    submits_after: Cell<u32>,
    coverage_moves_mask: Cell<bool>,
    publishes: Cell<bool>,
    static_single: Cell<bool>,
    quiet: Cell<bool>,
    frame_moves: Cell<bool>,
    title_binds_roots: Cell<bool>,
    view_heap: Cell<Option<(u64, u32)>>,
    real_slots: Cell<bool>,
    table_rows: Cell<usize>,
    title_data: OnceCell<Vec<u64>>,
}

#[derive(Clone, Copy)]
struct Mock(&'static World);

impl World {
    fn new(bytes: usize) -> &'static Self {
        let memory = vec![0u64; bytes / 8];
        let mut world = Self {
            memory,
            used: Cell::new(16),
            regions: 0,
            tls: 0,
            ctx: 0,
            filter: 0,
            tables: Cell::default(),
            totals: [const { AtomicU64::new(0) }; STATS],
            flag_declines: [const { AtomicU64::new(0) }; 64],
            title_method_hits: [const { AtomicU64::new(0) }; TITLE_DRAW_METHODS.len()],
            object: Cell::new(0),
            log: RefCell::default(),
            sink: Cell::new(None),
            submits_after: Cell::new(u32::MAX),
            coverage_moves_mask: Cell::new(false),
            publishes: Cell::new(false),
            static_single: Cell::new(false),
            quiet: Cell::new(false),
            frame_moves: Cell::new(false),
            title_binds_roots: Cell::new(false),
            view_heap: Cell::new(Some(VIEW_HEAP)),
            real_slots: Cell::new(false),
            table_rows: Cell::new(TABLE_ROWS),
            title_data: OnceCell::new(),
        };
        world.regions = world.alloc(REGIONS.len() * REGION_BYTES);
        world.tls = world.alloc(0x1400);
        world.ctx = world.alloc(0x4_8000);
        world.filter = world.alloc(0x100);
        let world: &'static Self = Box::leak(Box::new(world));
        world.init();
        world
    }

    fn alloc(&self, bytes: usize) -> usize {
        let at = self.used.get();
        self.used.set((at + bytes + 15) & !15);
        assert!(self.used.get() <= self.memory.len() * 8, "world is full");
        self.memory.as_ptr() as usize + at
    }

    fn put<T>(&self, address: usize, value: T) {
        unsafe { write(address, value) }
    }

    fn get<T: Copy>(&self, address: usize) -> T {
        unsafe { read(address) }
    }

    fn object<const N: usize>(&self, bytes: usize, fields: [(usize, u64); N]) -> usize {
        let at = self.alloc(bytes);
        for (offset, value) in fields {
            self.put(at + offset, value);
        }
        at
    }

    fn init(&'static self) {
        let h = Mock(self);
        self.sink.set(Some(Box::leak(Box::new(Replayer(self)))));
        let (tls, ctx) = (self.tls, self.ctx);
        for (abandoned, load) in [
            (ABANDONED_LAYERS, rva::LAYER_TABLE_LOAD),
            (ABANDONED_VISIBILITY_MODES, rva::VISIBILITY_TABLE_LOAD),
        ] {
            self.put(h.image(abandoned), [u32::MAX; TABLE_SLOTS]);
            self.load_table(h.image(load), self.alloc(4 * TABLE_SLOTS));
        }
        let tables = unsafe { WorkerTables::named_by_title(|rva| h.image(rva)) };
        self.tables.set(tables.expect("both loads are title code"));
        self.put(tls + tls_field::INITIALIZED, 1u8);
        self.put(tls + tls_field::CONTEXT, ctx);
        self.put(tls + tls_field::ONLY_GEOMETRY, -1i32);
        self.put(
            tls + tls_field::PHASE,
            self.object(0x20, [(0x18, 0x10 << 32)]),
        );
        self.put(ctx + ctx_field::CALLBACK_GUARD_PTR, self.alloc(16));
        self.put(ctx + ContextClass::Gfx.command_list(), LIST);
        self.put(ctx + ctx_state::DEPTH_TARGET, 1usize);
        self.put(ctx + ctx_state::DEPTH_STENCIL, DEPTH_LESS);
        self.put(ctx + ctx_state::QUAD_MASK, 1u64);
        for (slot, compare, stencil) in [
            (DEPTH_LESS, 2, 0),
            (DEPTH_GREATER, 7, 0),
            (DEPTH_STENCIL_WRITE, 2, 1),
            (DEPTH_EQUAL_WRITE, 3, 0),
        ] {
            let state = self.object(
                0x50,
                [(0x10, 1 | 1 << 32), (0x18, compare), (0x48, stencil)],
            );
            self.put(h.image(rva::DEPTH_STATES) + 8 * usize::from(slot), state);
        }
        self.put(h.image(rva::GEOMETRY_CODE), GEOMETRY_SLOT_CODE);
        self.put(h.image(rva::INSTANCE_CODES), INSTANCE_SLOT_CODES);
        self.put(h.image(rva::HANDLER_VIEW_CODES), HANDLER_VIEW_SLOT_CODES);
        self.put(h.image(title_rva::INDIRECT_HEAP_BASE), HEAP);
        self.put(h.image(title_rva::INDIRECT_HEAP_BUFFER), HEAP_BUFFER);
        self.put(h.image(rva::DESCRIPTOR_BASE), DESCRIPTORS);
        for i in 0..3 {
            let item = self.object(0x30, [(indirect_item::ARGUMENTS, RING_BUFFER + i)]);
            self.put(h.image(rva::ARGUMENT_RINGS) + 8 * i as usize, item);
        }
        for i in 0..2u64 {
            self.put(
                h.image(rva::CULL_BANKS) + 8 * i as usize,
                self.view(0x100 + i),
            );
        }
        self.put(tls + tls_field::HOLD_FLAGS, 0xbu8);
        self.put(tls + tls_field::CULL_LIMIT, 0x1000u32);
        self.put(
            tls + tls_field::CULL_ENTRIES,
            self.alloc(0x1000 * CULL_ENTRY_SIZE),
        );
        self.put(tls + tls_field::CULL_INDICES, 1usize);
        self.put(
            tls + tls_field::TRANSFORM_ROWS,
            self.alloc(0x400 * TRANSFORM_ROW_SIZE),
        );
        let transform = self.alloc(0x720);
        for i in 0..12 {
            self.put(transform + 4 * i, i as f32);
        }
        self.put(tls + tls_field::TRANSFORM, transform);
    }

    fn load_table(&self, load: usize, table: usize) {
        let distance = table.wrapping_sub(load + TABLE_LOAD_LEN) as isize;
        self.put(load, LOAD_TABLE_IN_RCX);
        self.put(load + 3, i32::try_from(distance).expect("a near table"));
    }

    fn work_on(&self, slot: u8, layer: u32, visibility_mode: u32) {
        let WorkerTables {
            layers,
            visibility_modes,
        } = self.tables.get();
        self.put(self.tls + tls_field::WORKER_SLOT, slot);
        self.put(layers + 4 * usize::from(slot), layer);
        self.put(visibility_modes + 4 * usize::from(slot), visibility_mode);
    }

    fn view(&self, descriptor: u64) -> usize {
        let view = self.object(0x20, [(0x18, DESCRIPTORS + 32 * descriptor)]);
        self.object(0x30, [(0x28, view as u64)])
    }

    fn program(&self, pixel: u64) -> usize {
        let stage = self.object(0x60, [(shader_field::FLAGS, MESH_STAGE_FLAGS)]);
        let table = self.object(0x10, [(0, 0x77), (8, 9)]);
        let program = self.object(
            0x130,
            [
                (program_field::GEOMETRY_STAGE, stage as u64),
                (layout_field::GFX_TABLE_LAYOUTS, table as u64),
            ],
        );
        if pixel != 0 {
            let pixel = self.object(0x30, [(shader_field::HASH, pixel)]);
            self.put(program + program_field::PIXEL, pixel);
        }
        self.put(
            program + layout_field::GFX_ROOT_BYTES,
            [0u8, 0xff, 0xff, 0xff, 0, 0, 1, 4, 2, 1, 3, 0],
        );
        self.put(program + program_field::TOPOLOGY, 4u8);
        program
    }

    fn effect(&self, programs: &[(usize, PassState)]) -> usize {
        let effect = self.alloc(0xd00);
        let count = programs.len();
        for index in [8, 12] {
            self.put(effect + 8 + index, 0u8);
        }
        let packed = self.object(16, [(0, (count as u64) << 24)]);
        let passes = self.alloc(pass_field::SIZE * count);
        let table = self.alloc(8 * count);
        for (i, &(program, state)) in programs.iter().enumerate() {
            let pass = passes + pass_field::SIZE * i;
            self.put(pass + pass_field::RASTER, state.raster);
            self.put(pass + pass_field::DEPTH_STENCIL, state.depth_stencil);
            self.put(pass + pass_field::BLEND, state.blend);
            self.put(pass + pass_field::STENCIL_REF, state.stencil_ref);
            self.put(pass + pass_field::FLAGS, state.flags | 0x10);
            self.put(pass + pass_field::WORD, 1u8);
            self.put(table + 8 * i, program);
        }
        let layout = self.alloc(0x70);
        let bindings = self.object(16, [(0, u64::from_le_bytes([0, 0, 1, 0, 1, 0, 0, 0]))]);
        self.put(layout + 0x18, self.object(16, [(0, 16)]));
        self.put(layout + 0x28, self.object(16, [(0, CONSTANT_CODE.into())]));
        self.put(layout + 0x30, self.object(16, [(0, TEXTURE_CODE.into())]));
        self.put(layout + 0x58, self.alloc(2 * count.max(8)));
        self.put(layout + 0x60, bindings);
        self.put(effect, layout);
        self.put(effect + 0xc68, packed);
        self.put(effect + 0xc70, passes);
        self.put(effect + 0xc78, table);
        effect
    }

    fn material(&self, effect: usize, texture: u64) -> usize {
        let textures = self.object(16, [(0, texture)]);
        let constants = self.object(16, [(0, self.object(16, [(0, texture * 10)]) as u64)]);
        self.object(
            0x40,
            [
                (0, effect as u64),
                (8, constants as u64),
                (0x10, textures as u64),
                (0x38, 0xffff_ffff_0000_0000),
            ],
        )
    }

    fn simple(&self, texture: u64) -> usize {
        self.material(
            self.effect(&[(self.program(0), PassState::default())]),
            texture,
        )
    }

    fn geometry(&self, id: u64, meshlets: u32) -> usize {
        let buffer = self.object(
            0x40,
            [
                (8, 0x10 << 32 | 4),
                (0x18, 0xdead_0000 + id * 0x1000),
                (0x38, 0x5000_0000 + id * 0x1000),
            ],
        );
        let descriptor = self.object(0x20, [(0x18, DESCRIPTORS + 32 * id)]);
        let view = self.object(0x30, [(0x28, descriptor as u64)]);
        let packed = u64::from(meshlets) | 0x10 << 16;
        let item = self.object(0x10, [(0, view as u64), (8, packed)]);
        self.object(0x48, [(8, buffer as u64), (0x40, item as u64)])
    }

    fn set(&self, draws: &[(usize, usize)]) -> (usize, usize) {
        let geometries = self.alloc(8 * draws.len());
        let indices = self.alloc(2 * draws.len());
        let materials = self.alloc(8 * draws.len());
        for (i, &(material, geometry)) in draws.iter().enumerate() {
            self.put(geometries + 8 * i, geometry);
            self.put(indices + 2 * i, i as u16);
            self.put(materials + 8 * i, material);
        }
        let set = self.object(0x40, [(8, geometries as u64), (0x20, indices as u64)]);
        self.put(set + 0x34, 0xffu8);
        self.put(set + 0x36, draws.len() as u16);
        let group = self.object(0x18, [(0x10, materials as u64)]);
        (set, group)
    }

    fn handler(&self, draws: &[(usize, usize)]) -> usize {
        let (set, group) = self.set(draws);
        let sets = self.object(8, [(0, set as u64)]);
        let model = self.object(0x10, [(0, sets as u64), (8, 1)]);
        let models = self.object(0xa0, [(0x10, group as u64), (0x50, model as u64)]);
        self.put(models + 0x80, u32::MAX);
        let arguments = self.used.get() as u64 * 16;
        let culler = self.object(0x80, [(0x38, HEAP + arguments), (0x50, HEAP + 0x100)]);
        let shared_batch = self.object(0x90, [(8, 32), (0x78, 0x6000_0000 + arguments), (0x88, 2)]);
        let batch = self.object(
            0xb0,
            [
                (0, shared_batch as u64),
                (0x28, 0x6100_0000 + arguments),
                (0x80, culler as u64),
                (0xa0, 0x40_8000),
            ],
        );
        let vtable = self.object(
            0x60,
            [
                (HANDLER_DRAW_SLOT, (CODE + rva::INSTANCED_HANDLER) as u64),
                (HANDLER_KIND_SLOT, (CODE + rva::HANDLER_KIND_BYTE) as u64),
            ],
        );
        let handler = self.object(
            0x340,
            [
                (0, vtable as u64),
                (8, models as u64),
                (0x160, batch as u64),
                (0x228, 32),
                (0x2b0, 1),
            ],
        );
        self.put(handler + HANDLER_KIND, 0xffu8);
        handler
    }

    fn foreign(&self, method: usize) -> usize {
        let vtable = self.object(0x60, [(HANDLER_DRAW_SLOT, (CODE + method) as u64)]);
        self.object(0x130, [(0, vtable as u64)])
    }

    fn list(&self, handlers: &[usize]) -> WalkCall {
        let entries = self.alloc(ENTRY_SIZE * handlers.len());
        for (i, &handler) in handlers.iter().enumerate() {
            let entry = entries + ENTRY_SIZE * i;
            self.put(entry + 8, handler);
            self.put(entry + 0x14, u32::MAX);
        }
        let list = self.object(0x30, [(0x28, entries as u64)]);
        self.put(list + 0x24, handlers.len() as i32);
        let view = self.filter + filter_field::VIEW;
        self.put(view + 0x18, u32::MAX);
        self.put(view + 0x29, 1u8);
        WalkCall {
            list,
            mode: 0,
            phase_mask: 0xff,
            a4: 0,
            a5: 0,
            a6: 0,
            filter: self.filter,
            a8: 0,
        }
    }

    fn walk(&'static self, mode: ProducerMode, handlers: &[usize]) -> Vec<Event> {
        let call = self.list(handlers);
        self.log.borrow_mut().events.clear();
        unsafe { walk_list(Mock(self), mode, &call) };
        self.log.borrow().events.clone()
    }

    fn count(&self, stat: Stat) -> u64 {
        self.totals[stat as usize].load(Relaxed)
    }

    fn run_static(&'static self, mode: ProducerMode, draws: &[(usize, usize)]) -> Vec<Event> {
        let call = self.static_call(draws);
        self.run_static_call(mode, call)
    }

    fn static_call(&self, draws: &[(usize, usize)]) -> StaticCall {
        let (set, group) = self.set(draws);
        StaticCall {
            set,
            technique: 0,
            first: 0,
            last: draws.len() as i32,
            group,
            mask: u32::MAX,
        }
    }

    fn run_static_call(&'static self, mode: ProducerMode, call: StaticCall) -> Vec<Event> {
        self.log.borrow_mut().events.clear();
        unsafe { static_run(Mock(self), mode, &call) };
        let events = self.log.borrow().events.clone();
        let empty = self.list(&[]);
        unsafe { walk_list(Mock(self), mode, &empty) };
        events
    }

    fn replay_title_leaves(&self) {
        let leaves = self.log.borrow().title_leaves.clone();
        let ctx = self.ctx;
        for drawn in leaves {
            self.put(ctx + ctx_field::GFX_PIPELINE_LAYOUT, drawn.program);
            self.put(ctx + ctx_state::BLEND, drawn.blend);
            self.put(ctx + ctx_state::DEPTH_STENCIL, drawn.depth_stencil);
            self.put(ctx + ctx_state::RASTER, drawn.raster);
            self.put(ctx + ctx_field::TOPOLOGY, drawn.topology);
            self.put(ctx + ctx_field::STENCIL_REF, drawn.stencil_ref);
            self.put(ctx + ctx_field::GFX_ROOT_SRVS, drawn.view);
            self.put(ctx + ctx_field::GFX_ROOT_CONSTANTS + 4, drawn.word);
            unsafe { observe_leaf(ctx as *const u8, drawn.leaf) };
        }
    }

    fn live_slots(&self) -> Contents {
        let ctx = self.ctx;
        let mut contents: [u64; 11] = self.get(ctx + ctx_state::SLOTS);
        for (i, slot) in contents.iter_mut().enumerate() {
            let home = (ctx + PLACED_VIEWS + 32 * i) as u64;
            if *slot == home {
                *slot = self.get(home as usize);
            }
        }
        Contents(contents)
    }

    fn persistent(&self) -> u64 {
        self.get(self.ctx + ctx_field::PERSISTENT_TABLES)
    }

    fn table_layout(&self, program: usize) -> usize {
        self.get(program + layout_field::GFX_TABLE_LAYOUTS)
    }

    fn bind_table(&self, table: u64, layout: Option<u64>) {
        let device = &mut self.log.borrow_mut().device;
        let expected =
            (table != self.persistent()).then(|| self.table_layout(device.pipeline.program) as u64);
        assert_eq!(layout, expected, "table {table:#x} is described wrong");
        device.table = table;
    }

    fn place(&self, contents: Contents) -> u64 {
        let mut log = self.log.borrow_mut();
        let table = TABLE_SPACE + log.tables.len() as u64 * 0x100;
        log.tables.insert(table, contents);
        table
    }

    fn lose_roots(&self) {
        let device = &mut self.log.borrow_mut().device;
        device.table = 0;
        device.view = u64::MAX;
        device.constants = [u32::MAX; MAX_ROOT_CONSTANTS];
    }

    fn flush_title_roots(&self, bits: u64) {
        let ctx = self.ctx;
        let program: usize = self.get(ctx + ctx_field::GFX_PIPELINE_LAYOUT);
        let layout = self.table_layout(program);
        let descriptors: u16 = self.get(layout + layout_field::TABLE_DESCRIPTORS);
        let cached_at = ctx + ctx_field::GFX_CACHED_TABLES;
        let mut table: u64 = self.get(cached_at);
        if bits & 0x1011 != 0 || table == 0 {
            table = match self.persistent() {
                0 if descriptors == 0 => 0,
                0 => {
                    self.log.borrow_mut().title_fills += 1;
                    self.place(self.live_slots())
                }
                persistent => persistent,
            };
            self.put(cached_at, table);
        }
        if table != 0 {
            self.bind_table(table, (table != self.persistent()).then_some(layout as u64));
        }
        let device = &mut self.log.borrow_mut().device;
        device.view = self.get(ctx + ctx_field::GFX_ROOT_SRVS);
        device.constants = self.get(ctx + ctx_field::GFX_ROOT_CONSTANTS);
    }

    fn assert_tabled(&self, by: &str) {
        let device = &self.log.borrow().device;
        let layout = self.table_layout(device.pipeline.program);
        if self.get::<u16>(layout + layout_field::TABLE_DESCRIPTORS) != 0 {
            assert_ne!(device.table, 0, "{by} draws without a table");
        }
    }

    fn assert_no_title_tables(&self) {
        assert_eq!(self.log.borrow().title_fills, 0, "tables the title filled");
        assert_eq!(self.count(Stat::unemitted_batches), 0, "batches the sink refused");
    }

    fn title_draw(&'static self) {
        let ctx = self.ctx;
        let program: usize = self.get(ctx + ctx_field::GFX_PIPELINE_LAYOUT);
        if self.quiet.get() || program == 0 {
            return;
        }
        let merged = merge_dirty(
            self.get(ctx + ctx_field::PENDING_DIRTY),
            self.get(ctx + ctx_field::DIRTY_LO),
            self.get(ctx + ctx_field::DIRTY_HI),
        );
        self.put(ctx + ctx_field::PENDING_DIRTY, 0u64);
        self.put(ctx + ctx_field::DIRTY_LO, 0u64);
        self.put(ctx + ctx_field::DIRTY_HI, merged.hi);
        if merged.lo & PIPELINE_BIT != 0 {
            self.lose_roots();
        }
        self.log.borrow_mut().device.pipeline = unsafe { PipelineInputs::read(ctx) };
        self.flush_title_roots(merged.lo);
        self.assert_tabled("the title");
        let live = self.live_slots().0;
        let mut log = self.log.borrow_mut();
        log.title_draws += 1;
        if log.device.table != self.persistent() {
            let bound = &log.tables[&log.device.table].0;
            assert_eq!(*bound, live, "the title draws with old slots");
            for view in &log.released {
                assert!(!bound.contains(view), "view {view:#x} was released");
            }
        }
    }

    fn title_data(&self) -> usize {
        let data = self
            .title_data
            .get_or_init(|| vec![0; TITLE_DATA.len() / 8]);
        let base = (data.as_ptr() as usize).wrapping_sub(TITLE_DATA.start);
        let h = Mock(unsafe { &*std::ptr::from_ref(self) });
        let at = |rva| base.wrapping_add(rva);
        self.put(at(CONSTANT_HEAP_BASE), HEAP);
        self.put(at(DEVICE), self.tls);
        self.put(
            at(rva::FRAME_COUNTER),
            self.get::<u32>(h.image(rva::FRAME_COUNTER)),
        );
        self.put(
            at(rva::TEXTURE_SLOTS),
            self.get::<u64>(h.image(rva::TEXTURE_SLOTS)),
        );
        self.put(
            at(rva::TEXTURE_INDICES_CODE),
            self.get::<u16>(h.image(rva::TEXTURE_INDICES_CODE)),
        );
        base
    }

    fn hold_a_view_in_every_slot(&self) {
        for slot in 1..11 {
            let view = 0xbad_0000 + slot as u64;
            self.put(self.ctx + ctx_state::SLOTS + 8 * slot, view);
            self.put(self.ctx + ctx_state::HELD_VIEWS + 8 * slot, view);
        }
    }

    fn seen(&self, leaf: LeafCall) -> Drawn {
        let log = self.log.borrow();
        let device = &log.device;
        let contents = log.tables.get(&device.table).cloned().unwrap_or_default();
        let (view, word) = (device.view, device.constants[1]);
        drop(log);
        self.drawn_with(contents, view, word, leaf)
    }

    fn drawn_with(&self, Contents(contents): Contents, view: u64, word: u32, leaf: LeafCall) -> Drawn {
        let device = &self.log.borrow().device;
        Drawn {
            program: device.pipeline.program,
            blend: device.pipeline.blend,
            depth_stencil: device.pipeline.depth_stencil,
            raster: device.pipeline.raster,
            topology: device.pipeline.topology,
            stencil_ref: device.pipeline.stencil_ref,
            quad_mask: device.quad_mask,
            texture: contents[1],
            material_constants: contents[2],
            published: contents[3],
            geometry: contents[4],
            visibility: contents[5],
            mask: contents[8],
            instances: [contents[6], contents[7]],
            handler_views: [contents[9], contents[10]],
            view,
            word,
            leaf,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PassState {
    raster: u8,
    depth_stencil: u8,
    blend: u8,
    stencil_ref: u8,
    flags: u8,
}

fn region(rva: usize) -> Option<usize> {
    REGIONS.iter().position(|&known| known == rva)
}

impl Host for Mock {
    fn static_single(self) -> bool {
        self.0.static_single.get()
    }

    fn diff_diag(self) -> bool {
        !self.0.quiet.get()
    }

    fn image(self, rva: usize) -> usize {
        match region(rva) {
            Some(index) => self.0.regions + index * REGION_BYTES,
            None => CODE + rva,
        }
    }

    fn worker_tables(self) -> WorkerTables {
        self.0.tables.get()
    }

    fn tls(self) -> usize {
        self.0.tls
    }

    fn totals(self) -> &'static Totals {
        &self.0.totals
    }

    fn flag_declines(self) -> &'static FlagDeclines {
        &self.0.flag_declines
    }

    fn title_method_hits(self) -> &'static TitleMethodHits {
        &self.0.title_method_hits
    }

    fn sink(self) -> Option<&'static dyn MeshSink> {
        self.0.sink.get()
    }

    fn classify(self, program: PixelProgram) -> Option<PixelTraits> {
        let traits = |writes_uav| PixelTraits { writes_uav };
        match program.hash {
            PIXEL_FREE => Some(traits(false)),
            PIXEL_WRITES_UAV => Some(traits(true)),
            _ => None,
        }
    }

    unsafe fn walk_original(self, _: &WalkCall) {
        self.0.log.borrow_mut().events.push(Event::TitleWalk);
    }

    unsafe fn static_original(self, _: &StaticCall) {
        self.0.log.borrow_mut().events.push(Event::TitleStatic);
        self.0.title_draw();
        self.0.replay_title_leaves();
    }

    unsafe fn enter_list(self) -> u32 {
        1
    }

    unsafe fn leave_list(self, _: u32) {}

    unsafe fn predicate(self, _: usize, _: &WalkCall, entry: PredicateEntry) -> bool {
        let mut log = self.0.log.borrow_mut();
        log.events.push(Event::Predicate(entry.handler));
        true
    }

    unsafe fn transition(self, _: usize, _: &WalkCall, from: u16, to: u16) {
        let mut log = self.0.log.borrow_mut();
        log.events.push(Event::Transition(from, to));
    }

    unsafe fn handler_kind(self, _: usize, _: usize) -> u8 {
        0xff
    }

    unsafe fn draw_entry(self, _: usize, handler: usize, _: usize) {
        self.0
            .log
            .borrow_mut()
            .events
            .push(Event::TitleHandler(handler));
        self.0.title_draw();
        self.0.replay_title_leaves();
    }

    unsafe fn set(self, setting: TitleSetting) {
        if self.0.quiet.get() {
            return;
        }
        if let TitleSetting::Coverage(kind) = setting
            && self.0.coverage_moves_mask.get()
        {
            self.0
                .put(self.0.ctx + ctx_state::QUAD_MASK, u64::from(kind) + 1);
        }
        if let TitleSetting::Fade(_) = setting
            && self.0.publishes.get()
        {
            unsafe { or_u64(self.0.ctx + ctx_field::PENDING_DIRTY, 1 << 40) };
        }
        let raster = self.0.ctx + ctx_state::RASTER;
        match setting {
            TitleSetting::OverrideRaster { .. } => self.0.put(raster, OVERRIDDEN_RASTER),
            TitleSetting::RestoreRaster => self.0.put(raster, 0u8),
            TitleSetting::GeometryIndex(_) => unsafe {
                or_u64(self.0.ctx + ctx_field::PENDING_DIRTY, 1 << 40);
            },
            TitleSetting::ObjectMaps { .. } | TitleSetting::KindMaps { .. } => {}
            TitleSetting::ObjectTag(tag) if tag != 0 => {}
            _ => return,
        }
        self.0.log.borrow_mut().events.push(Event::Set(setting));
    }

    unsafe fn cull(self, culler: usize, bounds: usize) -> u32 {
        assert!(rva::GEOMETRY_CULLERS
            .map(|rva| self.image(rva))
            .contains(&culler));
        self.0.get(bounds)
    }

    unsafe fn find_object(self, id: u32) -> usize {
        assert_eq!(id, 0x1234);
        self.0.object.get()
    }

    unsafe fn submit_due(self, _: usize) -> bool {
        let left = self.0.submits_after.get();
        if left == u32::MAX {
            return false;
        }
        self.0.submits_after.set(left.wrapping_sub(1));
        left == 0
    }

    unsafe fn guard_wait(self, guard: usize) {
        self.0.put(guard, 0x0200_0000u32);
    }

    unsafe fn submit_now(self, ctx: usize) {
        let guard: usize = self.0.get(ctx + ctx_field::CALLBACK_GUARD_PTR);
        assert_eq!(self.0.get::<u32>(guard), 0x0200_0000);
        self.0.log.borrow_mut().events.push(Event::Submit);
    }

    unsafe fn ensure_list(self, ctx: usize) {
        self.0.put(ctx + ContextClass::Gfx.command_list(), LIST);
    }

    unsafe fn pre_bind(self, ctx: usize) {
        self.0.put(ctx + ctx_state::PENDING_BARRIERS, 0u32);
    }

    unsafe fn publish_constants(self, _: usize, ctx: usize, _: u64, _: u64) {
        let slot = ctx + ctx_state::SLOTS + 8 * usize::from(PUBLISHED_CODE >> 2);
        self.0.put(slot, self.0.get::<u64>(slot) + 1);
        unsafe { or_u64(ctx + ctx_field::PENDING_DIRTY, 0x1000) };
    }

    unsafe fn flush_state(self, ctx: usize, bits: u64) {
        self.0.put(ctx + ctx_field::PIPELINE, STATE_OBJECT);
        self.0.lose_roots();
        self.0.log.borrow_mut().device.pipeline = unsafe { PipelineInputs::read(ctx) };
        if self.0.title_binds_roots.get() {
            self.0.flush_title_roots(bits);
        }
        let mut log = self.0.log.borrow_mut();
        log.state_flushes += 1;
        log.flushed = bits;
        log.device.quad_mask = self.0.get(ctx + ctx_state::QUAD_MASK);
        self.0
            .put(ctx + ctx_state::RASTER_APPLIED, log.device.pipeline.raster);
        self.0.put(
            ctx + ctx_state::DEPTH_STENCIL_APPLIED,
            log.device.pipeline.depth_stencil,
        );
        self.0.put(
            ctx + ctx_field::STENCIL_REF_APPLIED,
            log.device.pipeline.stencil_ref,
        );
        self.0.put(
            ctx + ctx_field::TOPOLOGY_APPLIED,
            log.device.pipeline.topology,
        );
    }

    unsafe fn capture_table(
        self,
        ctx: usize,
        plans: &mut CapturePlans,
        layout: usize,
        out: &mut [DrawRow],
        heap: (u64, u32),
    ) -> CapturedTable {
        assert_eq!(ctx, self.0.ctx);
        assert_eq!(Some(heap), self.0.view_heap.get());
        if self.0.real_slots.get() {
            let buffer = (ctx + ContextClass::Gfx.command_buffer()) as *mut u8;
            let image = self.0.title_data();
            return unsafe {
                crate::tables::capture_table(plans, buffer, layout as *const u8, out, heap, image)
            };
        }
        if self.0.quiet.get() {
            let slot: u64 = self.0.get(ctx + ctx_state::SLOTS + 8);
            out[1] = [1, slot as u32, (slot >> 32) as u32, 0, 0, 0, 0, 0];
            return CapturedTable {
                rows: TABLE_ROWS as u16,
                names_context_view: false,
            };
        }
        let rows = self.0.table_rows.get();
        out[TABLE_ROWS..rows].fill([UNNAMED_ROW, 0, 0, 0, 0, 0, 0, 0]);
        out[..TABLE_ROWS].copy_from_slice(&self.0.live_slots().rows());
        CapturedTable {
            rows: rows as u16,
            names_context_view: false,
        }
    }

    unsafe fn release_view(self, ctx: usize, slot: usize) {
        let held = ctx + ctx_state::HELD_VIEWS + 8 * slot;
        self.0.log.borrow_mut().released.push(self.0.get(held));
        self.0.put(held, 0u64);
    }

    unsafe fn hold_constants(self, _: usize, _: usize, _: usize) {}

    unsafe fn upload_constants(self, ctx: usize, code: u16, source: usize, size: u16) -> usize {
        let words = unsafe { std::slice::from_raw_parts(source as *const u8, size.into()) };
        let mut log = self.0.log.borrow_mut();
        if !self.0.quiet.get() {
            log.uploads.push((code, words.to_vec()));
        }
        drop(log);
        let slot = ctx + ctx_state::SLOTS + 8 * usize::from(code >> 2);
        self.0.put(slot, self.0.get::<u64>(source));
        unsafe { or_u64(ctx + ctx_field::PENDING_DIRTY, 0x1000 << (code & 3)) };
        source
    }

    unsafe fn place_view(self, ctx: usize, code: u16, view: PlacedView) {
        self.0.log.borrow_mut().placed += 1;
        if !self.0.quiet.get() {
            self.0.log.borrow_mut().views.push((code, view));
        }
        let slot = usize::from(code >> 2);
        let home = ctx + PLACED_VIEWS + 32 * slot;
        self.0.put(home, view.address);
        self.0.put(ctx + ctx_state::SLOTS + 8 * slot, home);
        unsafe { or_u64(ctx + ctx_field::PENDING_DIRTY, 1 << (code & 3)) };
    }

    unsafe fn bind_material_params(self, material: usize, ctx: usize, bindings: usize) {
        let world = self.0;
        world.log.borrow_mut().handle_binds += 1;
        let base = world.title_data();
        unsafe { crate::render::bind_material_params(material, ctx, bindings, base) };
        let frame_at = self.image(rva::FRAME_COUNTER);
        let frame: u32 = world.get(frame_at);
        world.put(frame_at, frame + u32::from(world.frame_moves.get()));
    }
}

fn drawn(events: &[Event]) -> Vec<Drawn> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Draw(drawn) => Some(drawn.clone()),
            _ => None,
        })
        .collect()
}

fn textures(events: &[Event]) -> Vec<u64> {
    drawn(events).iter().map(|drawn| drawn.texture).collect()
}

fn single(world: &World, material: usize, id: u64) -> usize {
    world.handler(&[(material, world.geometry(id, 1))])
}

#[derive(Clone, Debug)]
struct Taken {
    items: Vec<MeshBindlessItem>,
    rows: Vec<Vec<DrawRow>>,
    roots: MeshSharedRoots,
    arg_resource: u64,
    tables: Vec<Contents>,
    pipeline: PipelineInputs,
}

impl Taken {
    fn of(&self, field: impl Fn(&MeshBindlessItem) -> u32) -> Vec<u32> {
        self.items.iter().map(field).collect()
    }

    fn sequence(&self) -> Vec<u32> {
        self.of(|item| item.sequence)
    }

    fn textures(&self) -> Vec<u64> {
        self.tables.iter().map(|table| table.0[1]).collect()
    }
}

struct Replayer(&'static World);

unsafe impl Sync for Replayer {}

impl Replayer {
    fn leaf(&self, item: &MeshBindlessItem) -> LeafCall {
        let kinds = [
            MeshEmitKind::DirectGroups,
            MeshEmitKind::Indirect32BSlot,
            MeshEmitKind::Indirect16BSlot,
        ];
        let kind = kinds[(item.flags & record_flag::KIND_MASK) as usize];
        let offset = item.arg_offset_or_groups_x;
        let (amount, target) = match kind {
            MeshEmitKind::DirectGroups => (offset, 0),
            MeshEmitKind::Indirect32BSlot => {
                let rings = Mock(self.0).image(rva::ARGUMENT_RINGS);
                (offset, self.0.get(rings + 8 * usize::from(item.groups_z_or_ring)))
            }
            MeshEmitKind::Indirect16BSlot => (0, HEAP + u64::from(offset)),
        };
        LeafCall {
            kind,
            amount,
            target,
        }
    }
}

impl MeshSink for Replayer {
    fn view_heap(&self) -> Option<(u64, u32)> {
        self.0.view_heap.get()
    }

    fn material_bound(&self, _: u64) {}

    fn material_settled(&self, _: usize) {}

    unsafe fn emit(&self, batch: &MeshBindlessBatch<'_>) -> bool {
        let world = self.0;
        let program = world.log.borrow().device.pipeline.program;
        let descriptors: u16 = world.get(world.table_layout(program) + layout_field::TABLE_DESCRIPTORS);
        for item in batch.items {
            let contents = match item.tables[0] {
                NO_ROWS => {
                    assert!(
                        descriptors == 0 || batch.roots.persistent[0] != 0,
                        "a draw without a table"
                    );
                    Contents::default()
                }
                first => Contents::of(&batch.rows[first as usize..][..item.table_rows[0].into()]),
            };
            let word = item.constants[1];
            let drawn = world.drawn_with(contents, item.draw_view_va, word, self.leaf(item));
            world.log.borrow_mut().events.push(Event::Draw(drawn));
        }
        true
    }
}

unsafe fn with_worker(
    h: Mock,
    mode: ProducerMode,
    run: impl FnOnce(&mut Worker<'_, Mock>),
) -> bool {
    unsafe { walk::with_worker(h, mode, run) }.is_ok()
}

struct Recorder(std::sync::Mutex<Vec<Taken>>, &'static World);

unsafe impl Sync for Recorder {}

impl MeshSink for Recorder {
    fn view_heap(&self) -> Option<(u64, u32)> {
        self.1.view_heap.get()
    }

    fn material_bound(&self, owner: u64) {
        self.1.log.borrow_mut().owners.push(owner);
    }

    fn material_settled(&self, material: usize) {
        let frame = self.1.get(Mock(self.1).image(rva::FRAME_COUNTER));
        self.1.log.borrow_mut().material_settles.push((material, frame));
    }

    unsafe fn emit(&self, batch: &MeshBindlessBatch<'_>) -> bool {
        assert_eq!(batch.command_list, LIST);
        let rows = batch.items.iter().map(|item| match item.tables[0] {
            NO_ROWS => Vec::new(),
            first => batch.rows[first as usize..][..item.table_rows[0].into()].to_vec(),
        });
        let rows: Vec<Vec<DrawRow>> = rows.collect();
        let made = if self.1.real_slots.get() {
            0
        } else {
            rows.len()
        };
        let tables = rows[..made].iter().map(|rows| Contents::of(rows));
        let taken = Taken {
            items: batch.items.to_vec(),
            rows: rows.clone(),
            roots: *batch.roots,
            arg_resource: batch.arg_resource,
            tables: tables.collect(),
            pipeline: self.1.log.borrow().device.pipeline,
        };
        self.0.lock().unwrap().push(taken);
        true
    }
}

fn recorder(world: &'static World) -> &'static Recorder {
    let sink: &'static Recorder = Box::leak(Box::new(Recorder(Default::default(), world)));
    world.sink.set(Some(sink));
    sink
}

#[test]
fn the_mode_is_off_unless_the_environment_names_one() {
    for (text, mode) in [
        (None, ProducerMode::On),
        (Some("1"), ProducerMode::Off),
        (Some("off"), ProducerMode::Off),
        (Some(" depth "), ProducerMode::Depth),
        (Some("ON"), ProducerMode::On),
        (Some("verify"), ProducerMode::Verify),
    ] {
        assert_eq!(ProducerMode::parse(text), mode, "{text:?}");
    }
}

#[test]
fn a_depth_list_draws_every_pipeline_once_and_keeps_the_order_inside_each() {
    let world = World::new(4 << 20);
    let effects = [(); 2].map(|()| world.effect(&[(world.program(0), PassState::default())]));
    let handlers: Vec<_> = (0..6)
        .map(|i| {
            single(
                world,
                world.material(effects[i % 2], 100 + i as u64),
                i as u64,
            )
        })
        .collect();
    let events = world.walk(ProducerMode::Depth, &handlers);
    assert_eq!(textures(&events), [100, 102, 104, 101, 103, 105]);
    assert_eq!(world.log.borrow().state_flushes, 2);
    assert_eq!(world.count(Stat::pso_runs_before), 6);
    assert_eq!(world.count(Stat::pso_runs_after), 2);
    assert_eq!(world.count(Stat::segments_regrouped), 1);
    assert_eq!(world.count(Stat::draws_held), 6);
    assert_eq!(world.count(Stat::title_methods), 0);
    assert_eq!(world.count(Stat::instanced_handlers_declined), 0);
}

#[test]
fn every_deferred_draw_is_recorded_with_the_state_the_title_would_have_drawn_it_with() {
    let world = World::new(4 << 20);
    let state = PassState {
        raster: 3,
        depth_stencil: DEPTH_LESS as u8,
        blend: 9,
        stencil_ref: 7,
        flags: 0xf,
    };
    let program = world.program(0);
    let material = world.material(world.effect(&[(program, state)]), 55);
    let geometry = world.geometry(4, 1);
    let handler = world.handler(&[(material, geometry)]);
    let batch: usize = world.get(handler + 0x160);
    let culler: usize = world.get(batch + 0x80);
    let shared_batch: usize = world.get(batch);
    world.put(shared_batch + 0x80, 0x6200_0000u64);
    let events = world.walk(ProducerMode::Depth, &[handler]);
    let expected = Drawn {
        program,
        blend: 9,
        depth_stencil: DEPTH_LESS,
        raster: 3,
        topology: 4,
        stencil_ref: 7,
        quad_mask: 1,
        texture: 55,
        material_constants: 550,
        published: 0,
        geometry: DESCRIPTORS + 32 * 4,
        visibility: world.get(batch + 0x28),
        mask: 0,
        instances: [world.get(shared_batch + 0x78), 0x6200_0000],
        handler_views: [0; 2],
        view: 0x5000_4000,
        word: 0,
        leaf: LeafCall {
            kind: MeshEmitKind::Indirect16BSlot,
            amount: 0,
            target: world.get(culler + 0x38),
        },
    };
    let mut seen = drawn(&events);
    seen[0].geometry = world.get(seen[0].geometry as usize + 0x18);
    seen[0].word = 0;
    assert_eq!(seen, [expected]);
}

#[test]
fn the_title_state_is_whole_again_after_a_list() {
    let world = World::new(4 << 20);
    let ctx = world.ctx;
    world.put(ctx + ctx_state::BLEND, 5u16);
    world.put(ctx + ctx_state::RASTER, 6u8);
    world.put(ctx + ctx_field::STENCIL_REF, 8u32);
    let state = PassState {
        raster: 1,
        depth_stencil: DEPTH_LESS as u8,
        blend: 2,
        stencil_ref: 3,
        flags: 0xf,
    };
    let material = world.material(world.effect(&[(world.program(0), state)]), 1);
    world.walk(ProducerMode::Depth, &[single(world, material, 0)]);
    assert_eq!(world.get::<u16>(ctx + ctx_state::BLEND), 5);
    assert_eq!(world.get::<u8>(ctx + ctx_state::RASTER), 6);
    assert_eq!(world.get::<u16>(ctx + ctx_state::DEPTH_STENCIL), DEPTH_LESS);
    assert_eq!(world.get::<u32>(ctx + ctx_field::STENCIL_REF), 8);
    assert_eq!(world.get::<usize>(ctx + ctx_state::PASS), 0);
    assert_eq!(world.get::<u8>(ctx + ctx_state::TECHNIQUE), 0);
    assert_eq!(world.get::<usize>(world.tls + tls_field::MATERIAL), 0);
    let guard: usize = world.get(ctx + ctx_field::CALLBACK_GUARD_PTR);
    assert_eq!(world.get::<u32>(guard), 0);
    let rebind = PIPELINE_BIT | BLEND_BIT | RASTER_BIT | DIRTY_STENCIL_REF | DIRTY_ROOT_ARGS;
    assert_eq!(world.get::<u64>(ctx + ctx_field::DIRTY_LO) & rebind, rebind);
}

#[test]
fn a_color_list_keeps_the_order_of_every_draw() {
    let world = World::new(4 << 20);
    world.put(world.ctx + ctx_state::TARGET_COUNT, 2u32);
    let effects = [(); 2].map(|()| world.effect(&[(world.program(0), PassState::default())]));
    let handlers: Vec<_> = (0..5)
        .map(|i| {
            single(
                world,
                world.material(effects[i % 2], i as u64 + 1),
                i as u64,
            )
        })
        .collect();
    let events = world.walk(ProducerMode::On, &handlers);
    assert_eq!(textures(&events), [1, 2, 3, 4, 5]);
    assert_eq!(world.count(Stat::ordered_color), 1);
    assert_eq!(
        world.walk(ProducerMode::Depth, &handlers),
        [Event::TitleWalk]
    );
}

#[test]
fn a_depth_list_is_regrouped_only_when_no_order_can_show() {
    let check = |depth: [u16; 2], pixels: [u64; 2], reason: Option<Stat>| {
        let world = World::new(4 << 20);
        let effects = [0, 1].map(|i| {
            let state = PassState {
                depth_stencil: depth[i] as u8,
                flags: 2,
                ..Default::default()
            };
            world.effect(&[(world.program(pixels[i]), state)])
        });
        let handlers: Vec<_> = (0..4)
            .map(|i| {
                single(
                    world,
                    world.material(effects[i % 2], i as u64 + 1),
                    i as u64,
                )
            })
            .collect();
        let events = world.walk(ProducerMode::Depth, &handlers);
        match reason {
            None => assert_eq!(textures(&events), [1, 3, 2, 4]),
            Some(stat) => {
                assert_eq!(textures(&events), [1, 2, 3, 4], "{stat:?}");
                let turns = if stat == Stat::fence_order { 3 } else { 2 };
                assert_eq!(world.count(stat), turns, "{stat:?}");
                assert_eq!(world.count(Stat::fence_order), 3, "{stat:?}");
            }
        }
    };
    let less = [DEPTH_LESS; 2];
    check(less, [0, 0], None);
    check(less, [0, PIXEL_FREE], None);
    check(less, [0, PIXEL_WRITES_UAV], Some(Stat::ordered_pixel_uav));
    check(
        less,
        [PIXEL_UNKNOWN, 0],
        Some(Stat::ordered_pixel_unclassified),
    );
    check([DEPTH_LESS, DEPTH_GREATER], [0, 0], Some(Stat::fence_order));
    check(
        [DEPTH_LESS, DEPTH_EQUAL_WRITE],
        [0, 0],
        Some(Stat::ordered_depth_state),
    );
    check(
        [DEPTH_LESS, DEPTH_STENCIL_WRITE],
        [0, 0],
        Some(Stat::ordered_stencil_write),
    );
}

#[test]
fn a_pixel_shader_is_classified_once_until_another_takes_its_place() {
    let memory: Box<PixelMemory> = Box::new([const { AtomicU64::new(0) }; REMEMBERED_PIXELS]);
    let asked = Cell::new(0);
    let ask = |hash, traits| {
        let program = PixelProgram {
            object: 0,
            container: 0,
            container_len: 0,
            hash,
        };
        remembered(&memory, program, |_| {
            asked.set(asked.get() + 1);
            traits
        })
    };
    let traits = |writes_uav| Some(PixelTraits { writes_uav });
    let far = 8 + ((REMEMBERED_PIXELS as u64) << 2);
    for (hash, answer, calls) in [
        (0, None, 1),
        (0, None, 1),
        (8, traits(true), 2),
        (8, traits(true), 2),
        (far, traits(false), 3),
        (far, traits(false), 3),
        (8, traits(true), 4),
    ] {
        assert_eq!(ask(hash, answer), answer, "{hash:#x}");
        assert_eq!(asked.get(), calls, "{hash:#x}");
    }
}

#[test]
fn draws_with_the_same_bindings_reach_the_sink_as_one_batch() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let (a, b) = (world.simple(1), world.simple(2));
    let geometry = world.geometry(0, 1);
    let handler = world.handler(&[(a, geometry), (a, geometry), (a, geometry), (b, geometry)]);
    world.walk(ProducerMode::Depth, &[handler]);
    let batches = sink.0.lock().unwrap();
    let sizes: Vec<_> = batches.iter().map(|batch| batch.items.len()).collect();
    assert_eq!(sizes, [3, 1]);
    let batch = &batches[0];
    assert_eq!(batch.arg_resource, HEAP_BUFFER);
    let offsets = batch.of(|item| item.arg_offset_or_groups_x);
    assert_eq!(offsets, [offsets[0], offsets[0] + 16, offsets[0] + 32]);
    for item in &batch.items {
        let flags = record_flag::HAS_VARYING_VIEW
            | record_flag::VIEW_IS_SRV
            | record_flag::DEPTH_ONLY
            | MeshEmitKind::Indirect16BSlot as u32;
        assert_eq!(item.flags, flags);
        assert_eq!((item.groups_y_or_stride, item.groups_z_or_ring), (16, 0));
        assert_eq!(item.draw_view_va, 0x5000_0000);
        assert_eq!(item.tables[1..], [NO_ROWS; 3]);
        assert_eq!(item.table_rows, [11, 0, 0, 0]);
    }
    assert_eq!(batch.textures(), [1; 3]);
    let roots = MeshSharedRoots {
        persistent: [0; 4],
        srvs: [0; 8],
        constants: [0; 16],
        table_roots: [0, 0xff, 0xff, 0xff],
        srv_root: 2,
        srv_count: 1,
        constant_root: 1,
        constant_count: 4,
    };
    assert_eq!(batch.roots, roots);
    assert_eq!(world.log.borrow().uploads.len(), 2);
    assert_eq!(world.count(Stat::sink_batches), 2);
    assert_eq!(world.count(Stat::draws_coalesced), 2);
    assert_eq!(world.count(Stat::draws_coalesced_far), 0);
}

#[test]
fn a_word_past_the_constants_of_an_item_is_refused_and_counted() {
    let world = World::new(4 << 20);
    let mut draw = planned(world, &[single(world, world.simple(1), 1)]).remove(0);
    let admitted = unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |worker| {
            for word_index in 0..MAX_ROOT_CONSTANTS as u8 {
                draw.word_index = word_index;
                assert_eq!(worker.hold(&draw), word_index < 4, "{word_index}");
            }
            assert_eq!(worker.a.counted(Stat::decline_word_index), 12);
            assert_eq!(worker.a.counted(Stat::draws_held), 4);
        })
    };
    assert!(admitted);
}

#[test]
fn draws_around_a_stencil_run_are_still_grouped() {
    let world = World::new(4 << 20);
    let effect = |depth| {
        let state = PassState {
            depth_stencil: depth as u8,
            flags: 2,
            ..Default::default()
        };
        world.effect(&[(world.program(0), state)])
    };
    let (a, b) = (effect(DEPTH_LESS), effect(DEPTH_LESS));
    let (s, t) = (effect(DEPTH_STENCIL_WRITE), effect(DEPTH_STENCIL_WRITE));
    let handlers: Vec<_> = [a, b, a, b, s, t, s, a, b, a]
        .iter()
        .zip(1..)
        .map(|(&effect, i)| single(world, world.material(effect, i), i))
        .collect();
    let events = world.walk(ProducerMode::Depth, &handlers);
    assert_eq!(textures(&events), [1, 3, 2, 4, 5, 6, 7, 8, 10, 9]);
    assert_eq!(world.count(Stat::fence_order), 2);
    assert_eq!(world.count(Stat::segments_regrouped), 2);
    assert_eq!(world.count(Stat::segments_ordered), 1);
}

#[test]
fn neighbours_merge_even_where_nothing_may_be_reordered() {
    let check = |targets: u32, depth: u16, reason: Stat| {
        let world = World::new(4 << 20);
        let sink = recorder(world);
        world.put(world.ctx + ctx_state::TARGET_COUNT, targets);
        let material = |texture, stencil_ref| {
            let state = PassState {
                depth_stencil: depth as u8,
                stencil_ref,
                flags: 0xa,
                ..Default::default()
            };
            world.material(world.effect(&[(world.program(0), state)]), texture)
        };
        let (a, b) = (material(1, 7), material(2, 9));
        let geometry = world.geometry(0, 1);
        let draws = [a, a, a, b, b, a, a].map(|material| (material, geometry));
        world.walk(ProducerMode::On, &[world.handler(&draws)]);
        let batches = sink.0.lock().unwrap();
        let runs: Vec<_> = batches
            .iter()
            .map(|batch| (batch.pipeline.stencil_ref, batch.items.len()))
            .collect();
        assert_eq!(runs, [(7, 3), (9, 2), (7, 2)], "{reason:?}");
        let order: Vec<_> = batches.iter().flat_map(Taken::sequence).collect();
        assert_eq!(order, [0, 1, 2, 3, 4, 5, 6], "{reason:?}");
        assert_eq!(world.count(reason), 1);
    };
    check(6, DEPTH_STENCIL_WRITE, Stat::ordered_color);
    check(0, DEPTH_STENCIL_WRITE, Stat::ordered_stencil_write);
}

#[test]
fn draws_that_differ_in_tables_views_and_words_reach_the_sink_as_one_batch() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let effect = world.effect(&[(world.program(0), PassState::default())]);
    let draws: Vec<_> = (0..5)
        .map(|i| (world.material(effect, i + 1), world.geometry(i, 1)))
        .collect();
    world.walk(ProducerMode::Depth, &[world.handler(&draws)]);
    let batches = sink.0.lock().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].sequence(), [0, 1, 2, 3, 4]);
    assert_eq!(batches[0].textures(), [1, 2, 3, 4, 5]);
    let views: Vec<_> = batches[0]
        .items
        .iter()
        .map(|item| item.draw_view_va)
        .collect();
    assert_eq!(views, [0, 1, 2, 3, 4].map(|i| 0x5000_0000 + i * 0x1000));
    world.assert_no_title_tables();
    let log = world.log.borrow();
    assert_eq!((log.state_flushes, log.title_fills), (1, 0));
    assert_eq!(world.count(Stat::draws_coalesced), 4);
    for stat in [Stat::table_0_diff, Stat::draw_view_diff] {
        assert_eq!(world.count(stat), 4, "{stat:?}");
    }
    assert_eq!(world.count(Stat::rows_captured), 5 * 11);
}

#[test]
fn title_code_only_runs_after_the_draws_before_it() {
    let world = World::new(4 << 20);
    let handler = |texture| single(world, world.simple(texture), texture);
    let flagged = handler(9);
    world.put(flagged + 0x124, 0x20u8);
    let foreign = world.foreign(0x35b_7040);
    let handlers = [handler(1), flagged, handler(2), foreign, handler(3)];
    let events = world.walk(ProducerMode::Depth, &handlers);
    assert_eq!(textures(&events), [1, 2, 3]);
    assert_eq!(events[1], Event::TitleHandler(flagged));
    assert_eq!(events[3], Event::TitleHandler(foreign));
    assert_eq!(world.count(Stat::decline_handler_barrier), 1);
    assert_eq!(world.count(Stat::instanced_handlers_declined), 1);
    assert_eq!(world.count(Stat::title_methods), 1);
    assert_eq!(world.count(Stat::unknown_handlers), 0);
    assert_eq!(world.count(Stat::fence_handler), 2);
}

#[test]
fn transitions_and_predicates_fence() {
    let world = World::new(4 << 20);
    let handlers: Vec<_> = (0..3)
        .map(|i| single(world, world.simple(i + 1), i))
        .collect();
    let call = world.list(&handlers);
    let entries: usize = world.get(call.list + 0x28);
    world.put(entries + ENTRY_SIZE * 2 + 0x1c, 4u16);
    world.put(world.filter + filter_field::TRANSITION, 1usize);
    unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
    let events = std::mem::take(&mut world.log.borrow_mut().events);
    assert_eq!(textures(&events), [1, 2, 3]);
    assert_eq!(events[2], Event::Transition(0, 4));
    assert_eq!(events[4], Event::Transition(4, 0));

    world.put(world.filter + filter_field::TRANSITION, 0usize);
    world.put(world.filter + filter_field::PREDICATE, 1usize);
    unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
    let events = world.log.borrow().events.clone();
    let kinds: Vec<_> = events
        .iter()
        .map(|event| matches!(event, Event::Predicate(_)))
        .collect();
    assert_eq!(kinds, [true, false, true, false, true, false]);
}

#[test]
fn the_constant_publisher_runs_for_each_draw_that_asks_and_others_keep_the_title() {
    let world = World::new(4 << 20);
    let publisher = Mock(world).image(rva::PUBLISH_CONSTANTS);
    world.put(world.ctx + ctx_field::DIRTY_CALLBACK, publisher);
    world.publishes.set(true);
    let handlers: Vec<_> = (0..3)
        .map(|i| single(world, world.simple(i + 1), i))
        .collect();
    let events = world.walk(ProducerMode::Depth, &handlers);
    let published: Vec<_> = drawn(&events).iter().map(|drawn| drawn.published).collect();
    assert_eq!(published, [1, 2, 3]);
    world.put(world.ctx + ctx_field::DIRTY_CALLBACK, publisher + 1);
    assert_eq!(
        world.walk(ProducerMode::Depth, &handlers),
        [Event::TitleWalk]
    );
}

#[test]
fn a_moved_quad_mask_never_reaches_the_draws_before_it() {
    let world = World::new(4 << 20);
    world.coverage_moves_mask.set(true);
    let handlers: Vec<_> = (0..4)
        .map(|i| {
            let handler = single(world, world.simple(i + 1), i);
            world.put(handler + 0x123, if i < 2 { 0u8 } else { 4 });
            handler
        })
        .collect();
    let events = world.walk(ProducerMode::Depth, &handlers);
    let masks: Vec<_> = drawn(&events)
        .iter()
        .map(|drawn| (drawn.texture, drawn.quad_mask))
        .collect();
    assert_eq!(masks, [(1, 1), (2, 1), (3, 2), (4, 2)]);
    assert_eq!(world.count(Stat::fence_state), 1);
}

#[test]
fn hard_state_is_applied_before_the_first_draw_of_its_segment() {
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 0);
    unsafe { or_u64(world.ctx + ctx_field::PENDING_DIRTY, 1 << 27) };
    world.put(world.ctx + ctx_state::PENDING_BARRIERS, 3u32);
    let events = world.walk(ProducerMode::Depth, &[handler]);
    assert_eq!(textures(&events), [1]);
    assert_eq!(world.log.borrow().state_flushes, 2);
    assert_eq!(world.get::<u32>(world.ctx + ctx_state::PENDING_BARRIERS), 0);
    let bits: u64 = world.get(world.ctx + ctx_field::DIRTY_LO);
    assert_eq!(bits & HARD_BITS, 0);
}

#[test]
fn state_a_new_command_list_lost_is_sent_again() {
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 0);
    world.walk(ProducerMode::Depth, &[handler]);
    let lost = TOPOLOGY_BIT | DIRTY_STENCIL_REF;
    unsafe { or_u64(world.ctx + ctx_field::DIRTY_LO, lost) };
    world.walk(ProducerMode::Depth, &[handler]);
    assert_eq!(world.log.borrow().flushed & lost, lost);
    world.put(world.ctx + ctx_field::DIRTY_LO, 0u64);
    world.walk(ProducerMode::Depth, &[handler]);
    assert_eq!(world.log.borrow().flushed & lost, 0);
}

#[test]
fn a_full_segment_and_a_65th_pipeline_start_a_new_one() {
    let world = World::new(32 << 20);
    let material = world.simple(1);
    let geometry = world.geometry(0, 1);
    let handlers: Vec<_> = (0..11)
        .map(|_| world.handler(&vec![(material, geometry); 100]))
        .collect();
    let sink = recorder(world);
    world.walk(ProducerMode::Depth, &handlers);
    let batches = sink.0.lock().unwrap();
    let total: usize = batches.iter().map(|batch| batch.items.len()).sum();
    assert_eq!(total, 1100);
    assert_eq!(world.count(Stat::fence_draws), 1);

    let world = World::new(32 << 20);
    let handlers: Vec<_> = (0..130)
        .map(|i| single(world, world.simple(i + 1), i))
        .collect();
    let events = world.walk(ProducerMode::Depth, &handlers);
    assert_eq!(textures(&events), (1..=130).collect::<Vec<_>>());
    assert_eq!(world.count(Stat::fence_pipelines), 2);
}

const REFUSED_DRAWS: [Stat; 5] = [
    Stat::unemitted_batch_draws,
    Stat::unemitted_no_meshlets,
    Stat::unemitted_no_mesh_stage,
    Stat::unemitted_arguments,
    Stat::unemitted_roots,
];

fn assert_refused(world: &World, reason: Stat, draws: u64) {
    for stat in REFUSED_DRAWS {
        let expected = if stat == reason { draws } else { 0 };
        assert_eq!(world.count(stat), expected, "{stat:?}");
    }
    assert_eq!(world.log.borrow().title_draws, 0);
}

fn unmeshed_program(world: &World) -> usize {
    let program = world.program(0);
    let stage: usize = world.get(program + program_field::GEOMETRY_STAGE);
    world.put(stage + shader_field::FLAGS, 0u64);
    program
}

#[test]
fn the_exit_summary_never_reads_as_a_refusal() {
    let summary = format!("{:?}", counters());
    assert!(summary.starts_with("ProducerCounters {") && summary.contains(" unemitted_batches: "));
    assert!(!summary.contains("refus"), "{summary}");
}

#[test]
fn a_program_without_a_mesh_stage_is_refused_and_leaves_its_neighbours_alone() {
    let world = World::new(4 << 20);
    let state = PassState {
        blend: 6,
        flags: 4,
        ..Default::default()
    };
    let plain = world.material(world.effect(&[(unmeshed_program(world), state)]), 8);
    let handlers = [
        single(world, world.simple(1), 0),
        single(world, plain, 1),
        single(world, world.simple(2), 2),
    ];
    let events = world.walk(ProducerMode::Depth, &handlers);
    assert_eq!(textures(&events), [1, 2]);
    assert_eq!(events.len(), 2);
    assert_eq!(world.get::<u16>(world.ctx + ctx_state::BLEND), 0);
    assert_refused(world, Stat::unemitted_no_mesh_stage, 1);
}

#[test]
fn a_geometry_without_meshlets_is_refused_and_leaves_its_neighbours_alone() {
    let world = World::new(4 << 20);
    let empty = world.geometry(5, 1);
    world.put(empty + 0x40, 0usize);
    let draws = [
        (world.simple(1), world.geometry(1, 1)),
        (world.simple(2), empty),
        (world.simple(3), world.geometry(3, 1)),
    ];
    let events = world.walk(ProducerMode::Depth, &[world.handler(&draws)]);
    assert_eq!(textures(&events), [1, 3]);
    assert_refused(world, Stat::unemitted_no_meshlets, 1);
}

#[test]
fn a_draw_a_segment_cannot_hold_is_refused_by_its_reason() {
    type Change = fn(&World, &mut Draw);
    let cases: [(Stat, Change); 3] = [
        (Stat::unemitted_arguments, |_, draw| draw.leaf.target = HEAP - 16),
        (Stat::unemitted_roots, |world, draw| {
            let count = layout_field::GFX_UAV_COUNT;
            world.put(draw.inputs.program + count, 1u8);
        }),
        (Stat::unemitted_roots, |_, draw| draw.word_index = 4),
    ];
    for (reason, change) in cases {
        let world = World::new(4 << 20);
        let mut draw = planned(world, &[single(world, world.simple(1), 1)]).remove(0);
        change(world, &mut draw);
        assert!(unsafe {
            with_worker(Mock(world), ProducerMode::Depth, |worker| {
                assert!(!worker.hold(&draw));
                worker.publish_stats();
            })
        });
        assert_refused(world, reason, 1);
        assert_eq!(world.count(Stat::draws_held), 0);
    }
}

#[test]
fn a_refused_batch_is_counted_and_the_title_draws_nothing() {
    let world = World::new(4 << 20);
    refuser(world);
    let handlers: Vec<_> = alternating(world, 5, 2)
        .iter()
        .map(|draws| world.handler(draws))
        .collect();
    assert_eq!(world.walk(ProducerMode::Depth, &handlers), []);
    assert_eq!(world.count(Stat::unemitted_batches), 2);
    assert_refused(world, Stat::unemitted_batch_draws, 10);
    assert_eq!(world.count(Stat::sink_batches), 0);
    assert_eq!(world.count(Stat::draws_held), 10);
}

#[test]
fn a_verified_draw_without_a_mesh_stage_is_skipped_and_not_refused() {
    super::verify::start_verifying();
    let world = World::new(4 << 20);
    let effect = world.effect(&[(unmeshed_program(world), PassState::default())]);
    let handler = single(world, world.material(effect, 1), 0);
    world.walk(ProducerMode::Verify, &[handler]);
    assert_eq!(world.count(Stat::verify_skipped), 1);
    assert_eq!(world.count(Stat::unemitted_no_mesh_stage), 0);
}

#[test]
fn every_pass_of_a_material_is_drawn() {
    let world = World::new(4 << 20);
    let states = [2, 3].map(|raster| PassState {
        raster,
        flags: 1,
        ..Default::default()
    });
    let programs = states.map(|state| (world.program(0), state));
    let material = world.material(world.effect(&programs), 1);
    let events = world.walk(ProducerMode::Depth, &[single(world, material, 0)]);
    let rasters: Vec<_> = drawn(&events).iter().map(|drawn| drawn.raster).collect();
    assert_eq!(rasters, [2, 3]);
}

#[test]
fn a_due_submission_follows_the_draws_of_the_handler_that_made_it_due() {
    let world = World::new(4 << 20);
    world.submits_after.set(1);
    let handlers: Vec<_> = (0..3)
        .map(|i| single(world, world.simple(i + 1), i))
        .collect();
    let events = world.walk(ProducerMode::Depth, &handlers);
    assert_eq!(textures(&events), [1, 2, 3]);
    assert_eq!(events[2], Event::Submit);
    assert_eq!(world.count(Stat::fence_submit), 1);
}

#[allow(clippy::nonminimal_bool, clippy::too_many_arguments)]
fn title_route(
    phase: u32,
    mode: u32,
    lods: u8,
    layout: u8,
    whole: bool,
    time: bool,
) -> Option<(bool, bool)> {
    let near_phase = !((1 < phase.wrapping_sub(0x12)) && phase != 0x56);
    let near = !whole && near_phase;
    let near_whole = whole && near_phase;
    let after = |extra: bool, skip: bool| Some((extra, skip));
    let only_extra = || if mode != 3 { None } else { after(true, true) };
    let normal = || {
        if (phase == 0x15 || phase == 0x54) || (lods & 4 == 0 || mode != 3) || near {
            after(false, false)
        } else {
            after(!time && phase != 0x29 && phase != 0x59, false)
        }
    };
    let shared = || {
        if phase != 0x29 {
            only_extra()
        } else {
            normal()
        }
    };
    let (extra, skip) = if lods & 8 == 0 {
        if (near_whole && layout & 0x40 != 0) && (phase != 0x15 && phase != 0x54) && phase != 0x59 {
            shared()
        } else {
            normal()
        }
    } else if !near {
        if phase < 0x54 {
            if phase == 0x15 {
                after(false, false)
            } else {
                shared()
            }
        } else if phase == 0x54 {
            after(false, false)
        } else if phase == 0x59 {
            normal()
        } else {
            only_extra()
        }
    } else {
        after(false, false)
    }?;
    if near_whole && layout & 0x40 == 0 || near && mode == 0 && (layout as i8) >= 0 {
        return None;
    }
    Some((extra, skip))
}

#[test]
fn the_instanced_route_matches_the_title_branches_everywhere() {
    use super::walk::{InstancedRoute, InstancedTraits, InstancedView};
    let mut checked = 0;
    for phase in 0..0x60 {
        for mode in 0..8 {
            for bits in 0..32u32 {
                let flag = |bit: u32, value: u8| if bits >> bit & 1 != 0 { value } else { 0 };
                let (lods, layout) = (flag(0, 8) | flag(1, 4), flag(2, 0x40) | flag(3, 0x80));
                let whole = bits & 16 != 0;
                let traits = InstancedTraits {
                    lods,
                    layout,
                    lod_bits: if whole { 7 } else { 3 },
                    instances: 1,
                    shade: 0x10,
                    ..Default::default()
                };
                let view = InstancedView {
                    phase,
                    mode,
                    draws_main: true,
                    draws_extra: true,
                    ..Default::default()
                };
                let title = title_route(phase, mode, lods, layout, whole, false);
                let want = match title {
                    None => InstancedRoute::Skip,
                    Some((true, _)) => InstancedRoute::Title(Stat::decline_handler_flags),
                    Some(_) if phase == 0x3c => InstancedRoute::Title(Stat::decline_handler_phase),
                    Some((false, skip)) => InstancedRoute::Draw {
                        main: !skip,
                        near: matches!(phase, 0x12 | 0x13 | 0x56),
                    },
                };
                assert_eq!(
                    traits.route(&view, || true),
                    want,
                    "phase {phase:#x} mode {mode} lods {lods} layout {layout:#x} whole {whole}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 0x60 * 8 * 32);
}

fn static_draws(world: &World, meshlets: &[u32]) -> Vec<(usize, usize)> {
    let effects = [(); 2].map(|()| world.effect(&[(world.program(0), PassState::default())]));
    meshlets
        .iter()
        .enumerate()
        .map(|(i, &count)| {
            let material = world.material(effects[i % 2], i as u64 + 1);
            (material, world.geometry(i as u64, count))
        })
        .collect()
}

#[test]
fn static_cull_slots_are_handed_out_in_the_order_the_draws_are_issued() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let meshlets = [100, 20, 64, 65, 7, 1];
    let bank = world.tls + tls_field::BANKS + 32;
    world.put(bank + 0x10, 3u32);
    world.put(bank + 0x14, 32u32);
    world.put(world.tls + tls_field::CULL_NEXT, 5u32);
    let events = world.run_static(ProducerMode::Depth, &static_draws(world, &meshlets));
    assert_eq!(events, []);
    let batches = sink.0.lock().unwrap();
    let sizes: Vec<_> = batches.iter().map(|batch| batch.items.len()).collect();
    assert_eq!(sizes, [3, 3]);
    let items: Vec<_> = batches
        .iter()
        .flat_map(|batch| batch.items.clone())
        .collect();
    let issued: Vec<_> = items.iter().map(|item| item.sequence).collect();
    assert_eq!(issued, [0, 2, 4, 1, 3, 5]);
    let slots: Vec<_> = items
        .iter()
        .map(|item| item.arg_offset_or_groups_x / 32)
        .collect();
    assert_eq!(slots, [3, 4, 5, 6, 7, 8]);

    let entries: usize = world.get(world.tls + tls_field::CULL_ENTRIES);
    let (mut entry, mut total) = (5, 32);
    for (slot, item) in items.iter().enumerate() {
        let count = meshlets[item.sequence as usize];
        let kind = item.flags & record_flag::KIND_MASK;
        assert_eq!(kind, MeshEmitKind::Indirect32BSlot as u32);
        assert_eq!(item.constants[1], DIRECT_WORD | 0x101 | total << 6);
        for group in 0..count.div_ceil(64) {
            let words: [u32; 6] = world.get(entries + CULL_ENTRY_SIZE * entry);
            let expected = [
                10 << 24 | item.sequence,
                slot as u32,
                0,
                group * 64,
                (slot as u32 + 3) << 20 | total,
                0,
            ];
            assert_eq!(words, expected, "slot {slot} group {group}");
            entry += 1;
        }
        total = (total + count).next_multiple_of(16);
    }
    let after = [
        world.get(world.tls + tls_field::CULL_NEXT),
        world.get(world.tls + tls_field::TRANSFORM_NEXT),
        world.get(bank + 0x10),
        world.get::<u32>(bank + 0x14),
    ];
    assert_eq!(after, [entry as u32, 6, 9, total]);
    assert_eq!(world.count(Stat::static_runs_native), 1);
}

#[test]
fn a_static_run_the_producer_cannot_replace_runs_once_in_the_title() {
    let check = |stat: Stat, prepare: &dyn Fn(&World)| {
        let world = World::new(4 << 20);
        prepare(world);
        let before: Vec<u32> = (0..4)
            .map(|i| world.get(world.tls + tls_field::CULL_NEXT + 4 * i))
            .collect();
        let events = world.run_static(ProducerMode::Depth, &static_draws(world, &[1, 2, 3]));
        assert_eq!(events, [Event::TitleStatic], "{stat:?}");
        assert_eq!(world.count(stat), 1, "{stat:?}");
        assert_eq!(world.count(Stat::draws_held), 0);
        let after: Vec<u32> = (0..4)
            .map(|i| world.get(world.tls + tls_field::CULL_NEXT + 4 * i))
            .collect();
        assert_eq!(before, after);
    };
    for at in [
        tls_field::MATERIAL_FILTER,
        tls_field::GEOMETRY_FILTER,
        tls_field::DRAW_NOTIFIER,
        tls_field::SPLIT_DRAWS,
    ] {
        check(Stat::decline_static_callback, &|world| {
            world.put(world.tls + at, 1usize);
        });
    }
    check(Stat::decline_static_ring, &|world| {
        world.put(world.tls + tls_field::CULL_LIMIT, 2u32);
    });
    check(Stat::decline_static_ring, &|world| {
        world.put(world.tls + tls_field::HOLD_FLAGS, 3u8);
    });
    check(Stat::decline_static_ring, &|world| {
        world.submits_after.set(0)
    });

    for reason in [
        Stat::decline_static_callback,
        Stat::decline_static_ring,
        Stat::decline_static_technique,
        Stat::decline_static_program,
    ] {
        let world = World::new(4 << 20);
        world.static_single.set(true);
        let draws = static_draws(world, &[1]);
        let mut call = world.static_call(&draws);
        match reason {
            Stat::decline_static_callback => world.put(world.tls + tls_field::DRAW_NOTIFIER, 1usize),
            Stat::decline_static_ring => world.put(world.tls + tls_field::CULL_LIMIT, 0u32),
            Stat::decline_static_technique => call.technique = 1,
            Stat::decline_static_program => world.put(draws[0].1 + 0x40, 0usize),
            _ => unreachable!(),
        }
        let events = world.run_static_call(ProducerMode::Depth, call);
        assert_eq!(events, [Event::TitleStatic], "{reason:?}");
        assert_eq!(world.count(reason), 1);
        assert_eq!(world.count(Stat::static_runs_single_raw), 1);
        assert_eq!(world.count(Stat::static_runs_single_native), 0);
        assert_eq!(world.get::<u32>(world.tls + tls_field::CULL_NEXT), 0);
        assert_eq!(world.count(Stat::draws_held), 0);
    }
}

#[test]
fn static_draws_that_skip_culling_dispatch_directly_with_a_cleared_word() {
    let world = World::new(4 << 20);
    world.put(world.tls + tls_field::HOLD_FLAGS, 0u8);
    let events = world.run_static(ProducerMode::Depth, &static_draws(world, &[5, 6]));
    let leaves: Vec<_> = drawn(&events)
        .iter()
        .map(|drawn| (drawn.leaf.kind, drawn.leaf.amount, drawn.word))
        .collect();
    let direct = MeshEmitKind::DirectGroups;
    assert_eq!(leaves, [(direct, 5, 0), (direct, 6, 0)]);
}

fn verified(corrupt: impl Fn(&mut Vec<Drawn>), is_static: bool) -> &'static World {
    verified_after(|_| {}, corrupt, is_static)
}

fn verified_after(
    prepare: impl Fn(&World),
    corrupt: impl Fn(&mut Vec<Drawn>),
    is_static: bool,
) -> &'static World {
    super::verify::start_verifying();
    let build = |world: &'static World, mode| {
        if is_static {
            world.run_static(mode, &static_draws(world, &[100, 20, 64]))
        } else {
            let materials = [1, 2].map(|texture| world.simple(texture));
            let geometry = world.geometry(0, 1);
            let draws = [0, 1, 0].map(|i| (materials[i], geometry));
            world.walk(mode, &[world.handler(&draws)])
        }
    };
    let native = World::new(4 << 20);
    native.put(native.ctx + ctx_state::TARGET_COUNT, 1u32);
    prepare(native);
    let mut leaves = drawn(&build(native, ProducerMode::On));
    let world = World::new(4 << 20);
    world.put(world.ctx + ctx_state::TARGET_COUNT, 1u32);
    prepare(world);
    let shift = world.tls.wrapping_sub(native.tls);
    for leaf in &mut leaves {
        leaf.program = leaf.program.wrapping_add(shift);
        if leaf.leaf.kind == MeshEmitKind::Indirect32BSlot {
            leaf.leaf.target = leaf.leaf.target.wrapping_add(shift as u64);
        }
    }
    corrupt(&mut leaves);
    world.log.borrow_mut().title_leaves = leaves;
    build(world, ProducerMode::Verify);
    world
}

#[test]
fn verify_matches_every_leaf_of_a_title_that_draws_the_same() {
    for is_static in [false, true] {
        let world = verified(|_| {}, is_static);
        assert_eq!(world.count(Stat::verify_leaves), 3);
        assert_eq!(world.count(Stat::verify_matched), 3, "static {is_static}");
        assert_eq!(world.count(Stat::verify_missing), 0);
        assert_eq!(world.count(Stat::verify_extra), 0);
        assert_eq!(world.count(Stat::draws_held), 0);
        assert_eq!(world.log.borrow().state_flushes, 0);
    }
}

#[test]
fn verify_names_what_differs() {
    type Corrupt = fn(&mut Vec<Drawn>);
    let cases: [(Stat, Corrupt); 7] = [
        (Stat::verify_args_mismatches, |leaves| {
            leaves[1].leaf.target += 16;
        }),
        (Stat::verify_program_mismatches, |leaves| {
            leaves[1].program = leaves[0].program;
        }),
        (Stat::verify_state_mismatches, |leaves| {
            leaves[2].raster ^= 1
        }),
        (Stat::verify_view_mismatches, |leaves| leaves[0].view += 1),
        (Stat::verify_word_mismatches, |leaves| {
            leaves[0].word ^= DIRECT_WORD;
        }),
        (Stat::verify_missing, |leaves| {
            leaves.pop();
        }),
        (Stat::verify_extra, |leaves| leaves.push(leaves[0].clone())),
    ];
    for (stat, corrupt) in cases {
        let world = verified(corrupt, false);
        assert_eq!(world.count(stat), 1, "{stat:?}");
        let seen = world.count(Stat::verify_leaves);
        let bad = if stat == Stat::verify_missing { 0 } else { 1 };
        assert_eq!(world.count(Stat::verify_matched), seen - bad, "{stat:?}");
    }
}

#[test]
fn an_ineligible_context_keeps_the_title_walker() {
    let handlers = |world: &World| [single(world, world.simple(1), 0)];
    let cases: [fn(&'static World); 5] = [
        |world| world.put(world.tls + tls_field::SETUP_PASS, 1u8),
        |world| world.put(world.ctx + ctx_state::FORCED_PIPELINE, 1usize),
        |world| world.put(world.ctx + ctx_state::DEPTH_TARGET, 0usize),
        |world| world.put(world.ctx + ctx_state::TARGET_COUNT, 1u32),
        |world| world.work_on(0, 0, 1),
    ];
    for prepare in cases {
        let world = World::new(4 << 20);
        prepare(world);
        let events = world.walk(ProducerMode::Depth, &handlers(world));
        assert_eq!(events, [Event::TitleWalk]);
    }
}

fn handle_material(world: &World, descriptor: [u8; 8]) -> (usize, usize) {
    let effect = world.effect(&[(world.program(0), PassState::default())]);
    let layout: usize = world.get(effect);
    world.put(layout, 3u8);
    world.put(world.get::<usize>(layout + 0x60), descriptor);
    let material = world.material(effect, 7);
    let handles = world.alloc(16 * 8);
    world.put(material + 0x30, handles);
    (material, handles)
}

#[test]
fn mesh_producer_settles_material_after_the_bind_body_returns() {
    let world = World::new(4 << 20);
    recorder(world);
    world.frame_moves.set(true);
    let frame = 0x55u32;
    world.put(Mock(world).image(rva::FRAME_COUNTER), frame);
    let (material, _) = handle_material(world, [0xff, 0, 1, 0, 1, 4, 0, 0]);
    let pass = super::resolve::MaterialPass { material, index: 0, pass: 0 };
    let admitted = unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |worker| worker.bind_material(&pass))
    };
    assert!(admitted);
    assert_eq!(world.log.borrow().material_settles, [(material, frame + 1)]);
}

#[test]
fn a_material_handle_is_stamped_for_every_draw_of_the_frame() {
    const FRAME: u32 = 0x55;
    let cases = [
        ([0x05, 0, 1, 0, 2, 4, 6, 0], [3, 4, 6].as_slice()),
        ([0xff, 0, 1, 0, 1, 4, 0, 0], &[4]),
        ([0xff, 1, 0, 1, 5, 0, 0, 0], &[3, 5]),
    ];
    for (descriptor, named) in cases {
        for frame_moves in [false, true] {
            let world = World::new(4 << 20);
            world.frame_moves.set(frame_moves);
            world.put(Mock(world).image(rva::FRAME_COUNTER), FRAME);
            let (material, handles) = handle_material(world, descriptor);
            let handlers = [0, 1, 2].map(|i| single(world, material, i));
            world.walk(ProducerMode::Depth, &handlers);
            let binds = world.log.borrow().handle_binds;
            assert_eq!(binds, if frame_moves { 3 } else { 1 });
            let last = FRAME + if frame_moves { 2 } else { 0 };
            for index in 0..8 {
                let stamp: u64 = world.get(handles + 16 * index + 8);
                let expected = if named.contains(&index) { last } else { 0 };
                assert_eq!(stamp, u64::from(expected), "handle {index}");
            }
        }
    }
}

struct TitleBinder(&'static World);

impl TitleBinder {
    fn resource(&self, textures: usize, index: usize) -> u64 {
        let world = self.0;
        let value: u64 = world.get(textures + 8 * index);
        if value >> 63 == 0 || value << 1 == 0 {
            return value;
        }
        let slots: usize = world.get(Mock(world).image(rva::TEXTURE_SLOTS));
        let slot: u16 = world.get((value << 1 >> 1) as usize + 6);
        let entry = slots + 16 * usize::from(slot);
        if world.get::<u8>(entry + 0xc) == 0 || world.get::<u8>(entry + 0xe) == 0 {
            return 0;
        }
        world.get(world.get::<usize>(entry) + 0x28)
    }

    fn mark(&self, bits: u64) {
        unsafe { or_u64(self.0.ctx + ctx_field::PENDING_DIRTY, bits) };
    }

    fn place_block(&self, code: u16, buffer: u64, bytes: u32) {
        let (world, slot) = (self.0, usize::from(code >> 2));
        let block = world.ctx + CONSTANT_BLOCKS + 64 * slot;
        let offset = buffer.wrapping_sub(HEAP) as u32;
        world.put(block + 0x8, bytes >> 4);
        let flags: u16 = world.get(block + 0xc);
        world.put(block + 0xc, flags & 0xf000 | 0x10);
        world.put(block + 0x14, offset);
        world.put(block + 0x20, 0u64);
        let record: usize = world.get(block + 0x38);
        let address = HEAP + u64::from(offset);
        world.put(record, address | 0x0010_0000_0000_0000);
        let shape = 0x0002_403c_0000_0000 | u64::from(bytes.div_ceil(16));
        world.put(record + 8, shape);
        world.put(world.ctx + CONSTANT_OBJECTS + 8 * slot, block);
        self.mark(0x1000 << (code & 3));
        world.put(world.ctx + ctx_state::CONSTANT_SIZES + 2 * slot, 0u16);
    }

    fn upload(&self, code: u16, source: usize, bytes: u16) {
        let (world, slot) = (self.0, usize::from(code >> 2));
        unsafe { Mock(world).upload_constants(world.ctx, code, source, bytes) };
        world.put(world.ctx + ctx_state::CONSTANT_SIZES + 2 * slot, 0u16);
    }

    fn bind(&self, material: usize, bindings: usize) {
        let world = self.0;
        let h = Mock(world);
        let effect: usize = world.get(material);
        let layout: usize = world.get(effect);
        let textures: usize = world.get(material + 0x10);
        let handles: usize = world.get(material + 0x30);
        let default_code: u16 = world.get(h.image(rva::TEXTURE_INDICES_CODE));
        let words = u32::from(world.get::<u8>(effect + 0xcfd));
        let frame: u32 = world.get(h.image(rva::FRAME_COUNTER));
        let stamp = |index: usize| world.put(handles + 16 * index + 8, u64::from(frame));
        let [slot, indexed]: [u8; 2] = world.get(bindings);
        let primary = usize::from(world.get::<u8>(layout));
        let owner = if handles == 0 { 0 } else { material as u64 };
        world.log.borrow_mut().owners.push(owner);
        if handles != 0 {
            let buffer = || world.get::<u64>(handles + 16 * primary);
            if slot != 0xff {
                let array = if slot < 0x80 { 0x4_7a48 } else { 0x4_75a0 };
                let at = world.ctx + array + 4 * usize::from(slot & 0x7f);
                let offset = (buffer() - HEAP) as u32;
                if world.get::<u32>(at) != offset {
                    world.put(at, offset);
                    self.mark(1 << 38);
                }
                stamp(primary);
            } else if indexed != 0 {
                if words != 0 && default_code != 0 {
                    self.place_block(default_code, buffer(), 4 * words);
                }
                stamp(primary);
            }
        } else if indexed != 0 && words != 0 && default_code != 0 {
            let places: usize = world.get(layout + 8);
            let base: u64 = world.get(h.image(rva::TEXTURE_INDEX_BASE));
            let mut indices = vec![0u32; words as usize];
            for i in 0..usize::from(world.get::<u8>(layout + 1)) {
                let view = self.resource(textures, i) as usize;
                let place = usize::from(world.get::<u8>(places + i));
                if view != 0 && place != 0xff {
                    indices[place] = ((world.get::<u64>(view + 0x18) - base) / 32) as u32;
                }
            }
            self.upload(default_code, indices.as_ptr() as usize, 4 * words as u16);
        }
        let mut at = bindings + 3;
        for i in 0..usize::from(world.get::<u8>(at - 1)) {
            let index = usize::from(world.get::<u8>(at + i));
            let codes: usize = world.get(layout + 0x30);
            let code: u16 = world.get(codes + 2 * index);
            let place = world.ctx + ctx_state::SLOTS + 8 * usize::from(code >> 2);
            let view = self.resource(textures, index);
            if code != 0 && world.get::<u64>(place) != view {
                world.put(place, view);
                self.mark(1 << (code & 3));
                let slot = usize::from(code >> 2);
                world.put(world.ctx + ctx_state::SLOT_SIZES + 2 * slot, 0u16);
            }
        }
        at += usize::from(world.get::<u8>(at - 1)) + 1;
        for i in 0..usize::from(world.get::<u8>(at - 1)) {
            let index = usize::from(world.get::<u8>(at + i));
            let bytes: u16 = world.get(world.get::<usize>(layout + 0x18) + 2 * index);
            let code: u16 = world.get(world.get::<usize>(layout + 0x28) + 2 * index);
            let binds = bytes != 0 && code != 0;
            if handles != 0 {
                if binds {
                    let buffer = world.get(handles + 16 * index);
                    self.place_block(code, buffer, bytes.into());
                }
                stamp(index);
            } else if binds {
                let blocks: usize = world.get(material + 8);
                self.upload(code, world.get(blocks + 8 * index), bytes);
            }
        }
    }
}

fn rich_material(world: &World, descriptor: [u8; 11], instanced: bool) -> usize {
    let h = Mock(unsafe { &*std::ptr::from_ref(world) });
    let effect = world.effect(&[(world.program(0), PassState::default())]);
    let layout: usize = world.get(effect);
    let bindings: usize = world.get(layout + 0x60);
    world.put(bindings, descriptor);
    world.put(layout, [2u8, 5]);
    world.put(layout + 8, world.object(8, [(0, 0xff_0304_0001)]));
    world.put(effect + 0xcfd, 5u8);
    world.put(
        layout + 0x18,
        world.object(16, [(0, 0x0040_0000_0020_0010)]),
    );
    let codes = [CONSTANT_CODE, 0, 5 << 2 | 1, 6 << 2 | 2];
    let codes_at = world.alloc(16);
    world.put(codes_at, codes);
    world.put(layout + 0x28, codes_at);
    let views_at = world.alloc(16);
    world.put(views_at, [TEXTURE_CODE, 7 << 2 | 2, 0, 9 << 2 | 1, 10 << 2]);
    world.put(layout + 0x30, views_at);
    world.put(h.image(rva::TEXTURE_INDICES_CODE), 3u16 << 2 | 1);
    world.put(h.image(rva::TEXTURE_INDEX_BASE), DESCRIPTORS);

    let view = |id: u64| world.object(0x20, [(0x18, DESCRIPTORS + 32 * id)]) as u64;
    let entries = world.alloc(16 * 4);
    world.put(h.image(rva::TEXTURE_SLOTS), entries);
    let named = |slot: u16, live: [u8; 2]| {
        let entry = entries + 16 * usize::from(slot);
        world.put(
            entry,
            world.object(0x30, [(0x28, view(0x70 + u64::from(slot)))]),
        );
        world.put(entry + 0xc, live[0]);
        world.put(entry + 0xe, live[1]);
        world.object(8, [(0, u64::from(slot) << 48)]) as u64 | 1 << 63
    };
    let textures = world.alloc(8 * 5);
    let resources = [
        view(0x21),
        named(1, [1, 1]),
        0,
        named(3, [1, 0]),
        view(0x25),
    ];
    world.put(textures, resources);
    let blocks = world.alloc(8 * 4);
    let handles = world.alloc(16 * 4);
    for i in 0..4u64 {
        let block = world.object(0x40, [(0, 0x100 + i), (8, 0x200 + i)]);
        world.put(blocks + 8 * i as usize, block);
        world.put(handles + 16 * i as usize, HEAP + 0x1000 * (i + 1));
    }
    for slot in 0..16 {
        let block = world.ctx + CONSTANT_BLOCKS + 64 * slot;
        world.put(block + 0xc, 0xffff_ffffu32);
        world.put(block + 0x38, world.alloc(32));
        world.put(world.ctx + ctx_state::CONSTANT_SIZES + 2 * slot, 0x33u16);
        world.put(world.ctx + ctx_state::SLOT_SIZES + 2 * slot, 0x44u16);
    }
    world.object(
        0x40,
        [
            (0, effect as u64),
            (8, blocks as u64),
            (0x10, textures as u64),
            (0x30, if instanced { handles as u64 } else { 0 }),
            (0x38, 0xffff_ffff_0000_0000),
        ],
    )
}

#[test]
fn every_kind_of_material_leaves_what_the_title_binder_leaves() {
    const FRAME: u32 = 0x55;
    let tail = [4u8, 0, 1, 3, 4, 3, 0, 2, 3];
    let descriptor = |slot, indexed| {
        let mut descriptor = [slot, indexed, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        descriptor[2..].copy_from_slice(&tail);
        descriptor
    };
    let mut differing = 0;
    for (instanced, slot, indexed, stamps) in [
        (true, 0x05, 0, 4),
        (true, 0x85, 1, 4),
        (true, 0xff, 1, 4),
        (true, 0xff, 0, 3),
        (false, 0xff, 0, 0),
        (false, 0xff, 1, 0),
        (false, 0x05, 1, 0),
    ] {
        let world = World::new(4 << 20);
        recorder(world);
        let material = rich_material(world, descriptor(slot, indexed), instanced);
        world.put(Mock(world).image(rva::FRAME_COUNTER), FRAME);
        let bindings: usize = {
            let layout: usize = world.get(world.get::<usize>(material));
            world.get(layout + 0x60)
        };
        let pass = super::resolve::MaterialPass {
            material,
            index: 0,
            pass: 0,
        };
        let before = world.memory.clone();
        let taken = |world: &World| {
            let mut log = world.log.borrow_mut();
            let seen = (
                std::mem::take(&mut log.uploads),
                std::mem::take(&mut log.owners),
            );
            (world.memory.clone(), seen)
        };
        let admitted = unsafe {
            with_worker(Mock(world), ProducerMode::Depth, |worker| {
                worker.bind_material(&pass);
                worker.bind_material(&pass);
                worker.publish_stats();
            })
        };
        assert!(admitted);
        assert_eq!(world.count(Stat::material_stamps), stamps);
        let native = taken(world);
        for (at, word) in before.iter().enumerate() {
            world.put(world.memory.as_ptr() as usize + 8 * at, *word);
        }
        TitleBinder(world).bind(material, bindings);
        let title = taken(world);
        let name = format!("instanced {instanced} slot {slot:#x} indexed {indexed}");
        assert_eq!(native.1, title.1, "{name}");
        let moved = native.0.iter().zip(&title.0).position(|(a, b)| a != b);
        assert_eq!(moved.map(|at| 8 * at), None, "{name}");
        differing += usize::from(before != title.0);
    }
    assert_eq!(differing, 7);
}

#[test]
fn a_masked_item_still_takes_its_argument_slot() {
    let world = World::new(4 << 20);
    let materials = [1, 2, 3].map(|texture| world.simple(texture));
    world.put(materials[1] + 0x3c, 0u32);
    let draws = materials.map(|material| (material, world.geometry(1, 4)));
    let targets: Vec<_> = world
        .walk(ProducerMode::Depth, &[world.handler(&draws)])
        .iter()
        .filter_map(|event| match event {
            Event::Draw(drawn) => Some(drawn.leaf.target),
            _ => None,
        })
        .collect();
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[1] - targets[0], 2 * 16);
}

#[test]
fn a_persistent_table_wins_and_an_empty_layout_names_no_rows() {
    const PERSISTENT: u64 = 0x9000_0100;
    const TITLE_TABLE: u64 = 0xdead_0000;
    for (persistent, descriptors, rows) in [(PERSISTENT, 9u16, 0), (0, 0, 0), (0, 9, 11)] {
        let world = World::new(4 << 20);
        let sink = recorder(world);
        let draw = planned(world, &[single(world, world.simple(1), 1)]).remove(0);
        let layout = world.table_layout(draw.inputs.program);
        let cached = world.ctx + ctx_field::GFX_CACHED_TABLES;
        world.put(layout + layout_field::TABLE_DESCRIPTORS, descriptors);
        world.put(world.ctx + ctx_field::PERSISTENT_TABLES, persistent);
        world.put(cached, TITLE_TABLE);
        let admitted = unsafe {
            with_worker(Mock(world), ProducerMode::Depth, |worker| {
                assert!(worker.hold(&draw));
                assert_eq!(world.get::<u64>(cached), TITLE_TABLE);
                worker.fence(Fence::End);
                worker.publish_stats();
            })
        };
        assert!(admitted);
        let batch = sink.0.lock().unwrap().remove(0);
        assert_eq!(batch.roots.persistent, [persistent, 0, 0, 0]);
        assert_eq!(batch.items[0].table_rows, [rows, 0, 0, 0]);
        assert_eq!(batch.items[0].tables[0] == NO_ROWS, rows == 0);
        world.assert_no_title_tables();
        assert_eq!(world.get::<u64>(cached), 0);
        let dirty: u64 = world.get(world.ctx + ctx_field::DIRTY_LO);
        assert_eq!(dirty & DIRTY_TABLE_BITS, DIRTY_TABLE_BITS);
    }
}

fn quiet_world(draws: usize, pipelines: usize, run: usize) -> (&'static World, Vec<usize>) {
    let world = World::new(64 << 20);
    world.quiet.set(true);
    recorder_that_drops(world);
    let effects: Vec<_> = (0..pipelines)
        .map(|_| world.effect(&[(world.program(0), PassState::default())]))
        .collect();
    let handlers = (0..draws)
        .map(|i| {
            let material = world.material(effects[i / run * 7 % pipelines], i as u64 + 1);
            single(world, material, i as u64)
        })
        .collect();
    (world, handlers)
}

struct Dropper(AtomicU64);

impl MeshSink for Dropper {
    fn view_heap(&self) -> Option<(u64, u32)> {
        Some(VIEW_HEAP)
    }

    fn material_bound(&self, _: u64) {}

    fn material_settled(&self, _: usize) {}

    unsafe fn emit(&self, batch: &MeshBindlessBatch<'_>) -> bool {
        self.0.fetch_add(batch.items.len() as u64, Relaxed);
        true
    }
}

fn recorder_that_drops(world: &World) {
    world
        .sink
        .set(Some(Box::leak(Box::new(Dropper(AtomicU64::new(0))))));
}

#[test]
fn a_walk_allocates_nothing() {
    let (world, handlers) = quiet_world(300, 24, 1);
    let call = world.list(&handlers);
    let walk = || unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
    walk();
    let before = ALLOCATIONS.get();
    walk();
    assert_eq!(ALLOCATIONS.get(), before);
    assert_eq!(world.count(Stat::draws_held), 600);
}

fn planned(world: &World, handlers: &[usize]) -> Vec<Draw> {
    handlers
        .iter()
        .enumerate()
        .map(|(i, &handler)| {
            let path = [8, 0x10, 0x10, 0, 0, 0xc78, 0];
            let program = path
                .iter()
                .fold(handler, |at, &offset| world.get::<usize>(at + offset));
            Draw {
                inputs: PipelineInputs {
                    program,
                    depth_stencil: DEPTH_LESS,
                    topology: 4,
                    ..Default::default()
                },
                leaf: LeafCall {
                    kind: MeshEmitKind::Indirect16BSlot,
                    amount: 0,
                    target: HEAP + 16 * i as u64,
                },
                view: 0x5000_0000 + i as u64 * 0x1000,
                word: i as u32,
                word_index: 1,
            }
        })
        .collect()
}

fn fastest(draws: usize, run: &dyn Fn()) -> f64 {
    (0..200)
        .map(|_| {
            let start = std::time::Instant::now();
            run();
            start.elapsed().as_nanos() as f64 / draws as f64
        })
        .fold(f64::MAX, f64::min)
}

fn producer_cost(run: usize) -> f64 {
    const DRAWS: usize = 2500;
    let (world, handlers) = quiet_world(DRAWS, 24, run);
    let call = world.list(&handlers);
    let h = Mock(world);
    let walk = fastest(DRAWS, &|| unsafe {
        walk_list(h, ProducerMode::Depth, &call);
    });
    let draws = planned(world, &handlers);
    let hold = fastest(DRAWS, &|| unsafe {
        with_worker(h, ProducerMode::Depth, |worker| {
            for draw in &draws {
                or_u64(worker.ctx + ctx_field::PENDING_DIRTY, 1);
                assert!(worker.hold(draw));
            }
        });
    });
    println!(
        "{DRAWS} draws, 24 pipelines in runs of {run}: \
         hold+bucket+flush {hold:.1} ns/draw, with the native resolve {walk:.1} ns/draw"
    );
    hold
}

#[test]
fn holding_bucketing_and_flushing_a_draw_costs_less_than_forty_nanoseconds() {
    let [_, realistic, _] = [1, 4, 32].map(producer_cost);
    if !cfg!(debug_assertions) {
        assert!(realistic < 40.0, "{realistic:.1} ns/draw");
    }
}

fn native_draws(world: &'static World, handler: usize) -> Vec<Drawn> {
    let events = world.walk(ProducerMode::Depth, &[handler]);
    assert_eq!(world.count(Stat::title_methods), 0, "{events:?}");
    assert_eq!(world.count(Stat::instanced_handlers_declined), 0, "{events:?}");
    drawn(&events)
}

fn sets(events: &[Event]) -> Vec<TitleSetting> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Set(setting) => Some(*setting),
            _ => None,
        })
        .collect()
}

#[test]
fn both_families_bind_the_address_the_title_binds() {
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 4);
    assert_eq!(native_draws(world, handler)[0].view, 0x5000_4000);

    let world = World::new(4 << 20);
    let views: Vec<_> =
        drawn(&world.run_static(ProducerMode::Depth, &static_draws(world, &[1, 2])))
            .iter()
            .map(|drawn| drawn.view)
            .collect();
    assert_eq!(views, [0x5000_0000, 0x5000_1000]);
}

#[test]
fn the_main_pass_is_gated_by_the_byte_the_title_tests() {
    for (at, draws) in [(0x29, 1), (0xa4, 0)] {
        let world = World::new(4 << 20);
        let handler = single(world, world.simple(1), 0);
        let call = world.list(&[handler]);
        let view = world.filter + filter_field::VIEW;
        world.put(view + 0x29, 0u8);
        world.put(view + at, 1u8);
        unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
        assert_eq!(drawn(&world.log.borrow().events).len(), draws, "{at:#x}");
    }
}

fn hit_methods(world: &World) -> Vec<(usize, u64)> {
    TITLE_DRAW_METHODS
        .into_iter()
        .zip(world.title_method_hits.each_ref().map(|hits| hits.load(Relaxed)))
        .filter(|&(_, hits)| hits != 0)
        .collect()
}

#[test]
fn open_world_handlers_fence_their_callbacks_between_native_draws() {
    for method in [
        0x35a_6cd0, 0x35a_c2e0, 0x35b_06f0, 0x35a_85f0, 0xd8_a130, 0x203_25f0, 0x35b_2a00,
        0x12b_b560, 0x182_3ef0, 0x35a_3630, 0x35a_7020, 0x35a_9a50, 0x35b_0da0, 0x35b_3840,
        0x35b_3a10,
    ] {
        let world = World::new(4 << 20);
        let before = single(world, world.simple(1), 1);
        let foreign = world.foreign(method);
        let after = single(world, world.simple(2), 2);
        let events = world.walk(ProducerMode::Depth, &[before, foreign, after]);
        assert_eq!(textures(&events), [1, 2]);
        assert_eq!(events[1], Event::TitleHandler(foreign));
        assert_eq!(world.count(Stat::fence_handler), 1);
        assert_eq!(world.count(Stat::title_methods), 1);
        assert_eq!(world.count(Stat::unknown_handlers), 0);
        assert_eq!(hit_methods(world), [(method, 1)]);
    }
}

#[test]
fn an_unlisted_handler_is_fenced_and_counted_as_unknown() {
    let world = World::new(4 << 20);
    let before = single(world, world.simple(1), 1);
    let foreign = world.foreign(0xa5_dde0);
    let after = single(world, world.simple(2), 2);
    let events = world.walk(ProducerMode::Depth, &[before, foreign, after]);
    assert_eq!(textures(&events), [1, 2]);
    assert_eq!(events[1], Event::TitleHandler(foreign));
    assert_eq!(world.count(Stat::fence_handler), 1);
    assert_eq!(world.count(Stat::title_methods), 0);
    assert_eq!(hit_methods(world), []);
    assert_eq!(world.count(Stat::unknown_handlers), 1);
}

#[test]
fn raster_and_extra_pass_require_a_live_batch_in_the_selected_layer_and_pass() {
    for (phase, first_flags, shared, second, titled, draws) in [
        (0, 0x40_8000, 2, false, 1, 0),
        (0, 0x8000, 2, false, 0, 1),
        (0, 0x40_8000, 0, false, 0, 0),
        (0, 0x240_8000, 2, false, 0, 0),
        (0, 0x8000, 2, true, 0, 1),
        (0xa, 0x8000, 2, true, 1, 0),
        (0xf, 0x8000, 2, true, 1, 0),
        (0x10, 0x8000, 2, true, 0, 1),
        (0x23, 0x8000, 2, true, 1, 0),
    ] {
        let world = World::new(4 << 20);
        let handler = single(world, world.simple(1), 0);
        world.put(handler + 0x125, 0x80u8);
        world.put(handler + 0x100, 0x1234u32);
        world.put(handler + 0x2d0, 4u8);
        world.put(handler + 0x123, 0x10u8);
        let batch: usize = world.get(handler + 0x160);
        let backing: usize = world.get(batch);
        world.put(backing + 0x88, shared as u8);
        world.put(batch + 0xa0, first_flags as u32);
        if second {
            let other = world.object(0xb0, [(0, backing as u64), (0xa0, 0xc0_8000)]);
            world.put(handler + 0x168, other);
            world.put(handler + 0x2b0, 2u32);
            world.put(handler + 0x300, world.object(0x38, [(8, 1), (0x2a, 1)]));
        }
        let block: usize = world.get(world.tls + tls_field::PHASE);
        world.put(block + 0x1c, phase as u32);
        let call = WalkCall {
            mode: 3,
            ..world.list(&[handler])
        };
        world.put(world.filter + filter_field::VIEW + 0x2a, 1u8);
        unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
        let events = &world.log.borrow().events;
        assert_eq!(world.count(Stat::decline_handler_flags), titled, "{phase:#x}");
        assert_eq!(world.count(Stat::native_flag_raster), 1 - titled);
        assert_eq!(drawn(events).len(), draws);
        if titled == 1 {
            assert_eq!(flag_breakdown(&world.flag_declines), " raster+extra_pass=1");
            assert_eq!(events, &[Event::TitleHandler(handler)]);
        } else {
            assert_eq!(sets(events).last(), Some(&TitleSetting::RestoreRaster));
            assert!(drawn(events).iter().all(|d| d.raster == OVERRIDDEN_RASTER));
        }
    }
}

#[test]
fn the_extra_pass_is_gated_by_the_byte_the_title_tests() {
    for (at, titled) in [(0x2a, 1), (0xa8, 0)] {
        let world = World::new(4 << 20);
        let handler = single(world, world.simple(1), 0);
        world.put(handler + 0x2d0, 4u8);
        world.put(handler + 0x123, 0x10u8);
        let call = WalkCall {
            mode: 3,
            ..world.list(&[handler])
        };
        world.put(world.filter + filter_field::VIEW + at, 1u8);
        unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
        assert_eq!(world.count(Stat::decline_handler_flags), titled, "{at:#x}");
        assert_eq!(
            world.flag_declines[usize::from(handler_flag::EXTRA_PASS)].load(Relaxed),
            titled
        );
    }
}

#[test]
fn every_view_phase_asks_for_view_entries() {
    let view_phases = (0..0x60)
        .filter(|&phase| {
            let world = World::new(4 << 20);
            let call = WalkCall {
                mode: 1,
                ..world.list(&[single(world, world.simple(1), 0)])
            };
            let entries: usize = world.get(call.list + 0x28);
            world.put(entries + 0x14, 0x8000_0000u32);
            let block: usize = world.get(world.tls + tls_field::PHASE);
            world.put(block + 0x1c, phase);
            unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
            let counts = [Stat::instanced_handlers_native, Stat::instanced_handlers_declined];
            counts.iter().any(|&stat| world.count(stat) != 0)
        })
        .collect::<Vec<u32>>();
    let title = [
        0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x30, 0x54, 0x55,
    ];
    assert_eq!(view_phases, title);
}

fn visible_list(instances: u32, record_pitch: Option<u32>, phase: u32, slice: u32) -> Vec<PlacedView> {
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 0);
    let batch: usize = world.get(handler + 0x160);
    let shared_batch: usize = world.get(batch);
    world.put(shared_batch + 8, instances);
    world.put(batch + 0x28, VISIBLE_LIST);
    if let Some(pitch) = record_pitch {
        world.put(batch + 0x60, world.object(0x40, [(0x20, pitch.into())]));
    }
    let block: usize = world.get(world.tls + tls_field::PHASE);
    world.put(block + 0x1c, phase);
    let call = WalkCall {
        a6: slice,
        ..world.list(&[handler])
    };
    unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
    assert_eq!(world.count(Stat::instanced_handlers_native), 1);
    let log = world.log.borrow();
    let listed = log.views.iter().filter(|(code, _)| *code == INSTANCE_SLOT_CODES[0]);
    listed.map(|&(_, view)| view).collect()
}

const VISIBLE_LIST: u64 = 0x6200_0000;

fn visible_slice(instances: u32, pitch: u64, slice: u32) -> Vec<PlacedView> {
    vec![PlacedView {
        address: VISIBLE_LIST + u64::from(slice) * pitch,
        bytes: u64::from(instances) * 4,
        stride: 4,
    }]
}

#[test]
fn a_spaced_cascade_list_is_bound_where_its_record_says_each_slice_starts() {
    for instances in [1, 2, 4, 8, 16, 33, 64, 1024] {
        let pitch = (instances + 4) * 4;
        for slice in 0..4 {
            let bound = visible_list(instances, Some(pitch), 0x16, slice);
            assert_eq!(bound, visible_slice(instances, pitch.into(), slice), "{instances} {slice}");
        }
    }
}

#[test]
fn a_packed_cascade_list_is_bound_slice_after_slice() {
    for instances in [1, 2, 4, 8, 16, 33, 64, 1024] {
        let pitch = instances * 4;
        for slice in 0..4 {
            let bound = visible_list(instances, Some(pitch), 0x16, slice);
            assert_eq!(bound, visible_slice(instances, pitch.into(), slice), "{instances} {slice}");
        }
    }
}

#[test]
fn a_list_without_a_record_is_packed() {
    for instances in [1, 2, 4, 8, 16, 33, 64, 1024] {
        for slice in 0..4 {
            let bound = visible_list(instances, None, 0x16, slice);
            assert_eq!(bound, visible_slice(instances, u64::from(instances) * 4, slice), "{instances} {slice}");
        }
    }
}

#[test]
fn a_pass_without_cascades_binds_the_first_slice() {
    let bound = visible_list(16, Some(80), 0x10, 3);
    assert_eq!(bound, visible_slice(16, 80, 0));
}

fn culled_world(results: &[u32]) -> (&'static World, StaticCall) {
    let world = World::new(4 << 20);
    let culler = Mock(world).image(rva::GEOMETRY_CULLERS[0]);
    world.put(world.tls + tls_field::GEOMETRY_CULLER, culler);
    let call = world.static_call(&static_draws(world, &vec![1; results.len() - 1]));
    let bounds = world.alloc(0x20 * results.len());
    for (i, &result) in results.iter().enumerate() {
        world.put(bounds + 0x20 * i, result);
    }
    world.put(call.set + 0x18, bounds);
    (world, call)
}

#[test]
fn the_frustum_and_plane_cullers_obey_the_title_return_codes() {
    let cases: [(&[u32], &[u64], Stat); 4] = [
        (&[1, 1, 0, 2, 1], &[1, 3, 4], Stat::static_runs_native),
        (&[2, 0, 0, 0, 0], &[1, 2, 3, 4], Stat::static_runs_native),
        (&[0, 1, 1, 1, 1], &[], Stat::static_runs_empty),
        (&[1, 0, 0, 0, 0], &[], Stat::static_runs_empty),
    ];
    for culler in rva::GEOMETRY_CULLERS {
        for (results, expected, stat) in cases {
            let (world, call) = culled_world(results);
            world.put(world.tls + tls_field::GEOMETRY_CULLER, Mock(world).image(culler));
            let mut events = world.run_static_call(ProducerMode::Depth, call);
            let mut seen = textures(&events);
            seen.sort_unstable();
            assert_eq!(seen, expected, "{results:?}");
            events.retain(|event| !matches!(event, Event::Draw(_)));
            assert_eq!(events, [], "{results:?}");
            assert_eq!(world.count(stat), 1, "{results:?}");
        }
    }
}

#[test]
fn static_singletons_stay_in_the_title_by_default() {
    for results in [&[1, 0][..], &[1, 0, 1, 0]] {
        let (world, call) = culled_world(results);
        assert_eq!(world.run_static_call(ProducerMode::Depth, call), [Event::TitleStatic]);
        assert_eq!(world.count(Stat::static_runs_single_raw), u64::from(results.len() == 2));
        assert_eq!(world.count(Stat::static_runs_single_planned), u64::from(results.len() != 2));
        assert_eq!(world.count(Stat::static_runs_single_native), 0);
        assert_eq!(world.count(Stat::static_runs_native), 0);
        assert_eq!(world.get::<u32>(world.tls + tls_field::CULL_NEXT), 0);
        assert_eq!(world.count(Stat::draws_held), 0);
    }
}

#[test]
fn a_culled_set_of_one_ignores_the_bounds_of_its_geometry() {
    let (world, call) = culled_world(&[1, 0]);
    world.static_single.set(true);
    let events = world.run_static_call(ProducerMode::Depth, call);
    assert_eq!(textures(&events), [1]);
    assert_eq!(world.count(Stat::static_runs_single_raw), 1);
    assert_eq!(world.count(Stat::static_runs_single_native), 1);
    assert_eq!(world.get::<u32>(world.tls + tls_field::CULL_NEXT), 1);
}

#[test]
fn the_planned_singleton_count_excludes_empty_and_multi_pass_ranges() {
    let (world, call) = culled_world(&[1, 0, 1, 0]);
    world.static_single.set(true);
    let sink = recorder(world);
    assert!(world.run_static_call(ProducerMode::Depth, call).is_empty());
    assert_eq!(world.count(Stat::static_runs_single_raw), 0);
    assert_eq!(world.count(Stat::static_runs_single_native), 1);
    assert_eq!(world.get::<u32>(world.tls + tls_field::GEOMETRY_INDEX), 1);
    assert_eq!(sink.0.lock().unwrap()[0].textures(), [2]);

    let (world, call) = culled_world(&[0, 1]);
    world.static_single.set(true);
    assert!(world.run_static_call(ProducerMode::Depth, call).is_empty());
    assert_eq!(world.count(Stat::static_runs_single_raw), 1);
    assert_eq!(world.count(Stat::static_runs_single_native), 0);
    assert_eq!(world.count(Stat::static_runs_empty), 1);

    let world = World::new(4 << 20);
    let sink = recorder(world);
    let program = world.program(0);
    let material = world.material(world.effect(&[(program, PassState::default()); 2]), 5);
    world.static_single.set(true);
    world.run_static(ProducerMode::Depth, &[(material, world.geometry(0, 2))]);
    assert_eq!(world.count(Stat::static_runs_single_raw), 1);
    assert_eq!(world.count(Stat::static_runs_single_native), 0);
    assert_eq!(world.count(Stat::draws_coalesced), 1);
    let batches = sink.0.lock().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].sequence(), [0, 1]);
    assert_eq!(batches[0].of(|item| item.arg_offset_or_groups_x), [0, 32]);
}

#[test]
fn an_uninitialized_thread_leaves_the_plane_culler_to_the_title() {
    let (world, call) = culled_world(&[0, 1, 1]);
    world.put(world.tls + tls_field::GEOMETRY_CULLER, Mock(world).image(rva::PLANE_CULLER));
    world.put(world.tls + tls_field::INITIALIZED, 0u8);
    assert_eq!(world.run_static_call(ProducerMode::Depth, call), [Event::TitleStatic]);
    assert_eq!(world.count(Stat::static_runs_seen), 0);
}

#[test]
fn an_unknown_culler_keeps_the_title_loop() {
    let (world, call) = culled_world(&[1, 1, 1]);
    world.put(world.tls + tls_field::GEOMETRY_CULLER, 0x77usize);
    let events = world.run_static_call(ProducerMode::Depth, call);
    assert_eq!(events, [Event::TitleStatic]);
    assert_eq!(world.count(Stat::decline_static_culler), 1);
}

fn lone_geometry(only: i32, draws: usize, mode: ProducerMode) -> (&'static World, Vec<Event>) {
    super::verify::start_verifying();
    let world = World::new(4 << 20);
    world.put(world.tls + tls_field::HOLD_FLAGS, 0u8);
    world.static_single.set(mode == ProducerMode::Depth);
    world.put(world.tls + tls_field::ONLY_GEOMETRY, only);
    let meshlets: Vec<_> = (5..).take(draws).collect();
    let call = StaticCall {
        first: 0,
        last: 1,
        ..world.static_call(&static_draws(world, &meshlets))
    };
    let lone = if draws == 1 { 0 } else { only as usize };
    let geometry: usize = world.get(world.get::<usize>(call.set + 8) + 8 * lone);
    let material: usize = world.get(world.get::<usize>(call.group + 0x10) + 8 * lone);
    let programs: usize = world.get(world.get::<usize>(material) + 0xc78);
    let buffer: usize = world.get(geometry + 8);
    let state = PipelineInputs {
        program: world.get(programs),
        ..unsafe { PipelineInputs::read(world.ctx) }
    };
    world.log.borrow_mut().title_leaves = vec![Drawn {
        program: state.program,
        blend: state.blend,
        depth_stencil: state.depth_stencil,
        raster: state.raster,
        topology: 4,
        stencil_ref: state.stencil_ref,
        view: world.get(buffer + 0x38),
        leaf: LeafCall {
            amount: meshlets[lone],
            ..Default::default()
        },
        ..world.seen(LeafCall::default())
    }];
    let events = world.run_static_call(mode, call);
    (world, events)
}

#[test]
fn verify_predicts_the_lone_geometry_whatever_the_range() {
    for (only, draws) in [(2, 3), (1, 3), (2, 1)] {
        let (world, _) = lone_geometry(only, draws, ProducerMode::Verify);
        assert_eq!(world.count(Stat::verify_skipped), 0, "{only} of {draws}");
        assert_eq!(world.count(Stat::static_runs_single_native), 0);
        assert_eq!(world.count(Stat::verify_expected_static), 1);
        assert_eq!(world.count(Stat::verify_matched), 1, "{only} of {draws}");
        assert_eq!(world.count(Stat::verify_extra), 0);
    }
}

#[test]
fn a_lone_geometry_uses_the_same_validated_index_as_verify() {
    for (only, count, index) in [(2, 3, 2), (1, 3, 1), (2, 1, 0)] {
        let (world, events) = lone_geometry(only, count, ProducerMode::Depth);
        let leaves = drawn(&events);
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].leaf.kind, MeshEmitKind::DirectGroups);
        assert_eq!(leaves[0].leaf.amount, 5 + index);
        assert_eq!(leaves[0].texture, u64::from(index) + 1);
        assert_eq!(leaves[0].topology, 4);
        assert_eq!(world.get::<u32>(world.tls + tls_field::GEOMETRY_INDEX), index);
        assert_eq!(world.count(Stat::static_runs_single_raw), 1);
        assert_eq!(world.count(Stat::static_runs_single_native), 1);
        assert_eq!(world.count(Stat::draws_held), 1);
        assert_eq!(world.log.borrow().title_draws, 0);
    }
}

#[test]
fn a_static_run_publishes_the_index_of_each_geometry_before_its_draw() {
    let world = World::new(4 << 20);
    let publisher = Mock(world).image(rva::PUBLISH_CONSTANTS);
    world.put(world.ctx + ctx_field::DIRTY_CALLBACK, publisher);
    world.put(Mock(world).image(rva::SPLIT_GEOMETRY), 1usize);
    let draws = static_draws(world, &[1, 2, 3, 4]);
    world.put(draws[1].1 + 0x30, 0x80u32);
    world.put(draws[2].1 + 0x30, 0x40u32);
    let call = world.static_call(&draws);
    world.put(call.set + 0x31, 0x80u8);
    let events = world.run_static_call(ProducerMode::Depth, call);
    let named = [0, 2, 3].map(TitleSetting::GeometryIndex);
    assert_eq!(sets(&events), named);
    let mut published: Vec<_> = drawn(&events).iter().map(|drawn| drawn.published).collect();
    published.sort_unstable();
    assert_eq!(published, [1, 2, 3]);
    assert_eq!(world.count(Stat::static_runs_native), 1);
    world.assert_no_title_tables();
}

#[test]
fn an_unknown_dirty_callback_is_counted_and_named_once() {
    let world = World::new(4 << 20);
    world.put(world.ctx + ctx_field::DIRTY_CALLBACK, CODE + 0x4fb_9b00);
    let handler = single(world, world.simple(1), 0);
    for _ in 0..2 {
        let events = world.walk(ProducerMode::Depth, &[handler]);
        assert_eq!(events, [Event::TitleWalk]);
    }
    assert_eq!(world.count(Stat::decline_list_callback), 2);

    let table: Unknown = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; UNKNOWN_CAPACITY];
    let first: Vec<_> = [5, 5, 9, 5, 9].map(|rva| note_unknown(&table, rva)).to_vec();
    assert_eq!(first, [true, false, true, false, false]);
    assert_eq!(
        (table[0].0.load(Relaxed), table[0].1.load(Relaxed)),
        (5, 3)
    );
    assert_eq!(
        (table[1].0.load(Relaxed), table[1].1.load(Relaxed)),
        (9, 2)
    );
    let full = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 2];
    assert_eq!(
        [11, 13, 13, 17, 11].map(|rva| note_unknown(&full, rva)),
        [true, true, false, false, false]
    );
    assert_eq!(
        [(full[0].0.load(Relaxed), full[0].1.load(Relaxed)), (full[1].0.load(Relaxed), full[1].1.load(Relaxed))],
        [(11, 2), (13, 2)]
    );
}

#[test]
fn a_raster_override_reaches_the_draws_and_is_undone_after_them() {
    for mode in [ProducerMode::Depth, ProducerMode::Verify] {
        let world = World::new(4 << 20);
        let handler = single(world, world.simple(1), 0);
        world.put(handler + 0x125, 0x80u8);
        world.put(handler + 0x100, 0x1234u32);
        world.object.set(world.object(0x68, [(0x60, 0x99)]));
        let after = single(world, world.simple(2), 1);
        let events = world.walk(mode, &[handler, after]);
        let view = world.filter + filter_field::VIEW;
        let apply = TitleSetting::OverrideRaster {
            view_phase: false,
            view,
        };
        let maps = TitleSetting::ObjectMaps {
            ctx: world.ctx,
            maps: 0x99,
        };
        if mode == ProducerMode::Depth {
            assert_eq!(sets(&events), [apply, maps, TitleSetting::RestoreRaster]);
            let rasters: Vec<_> = drawn(&events)
                .iter()
                .map(|drawn| (drawn.texture, drawn.raster))
                .collect();
            assert_eq!(rasters, [(1, OVERRIDDEN_RASTER), (2, 0)]);
        } else {
            assert_eq!(sets(&events), [apply, TitleSetting::RestoreRaster]);
        }
        assert_eq!(world.count(Stat::native_flag_raster), 1);
        assert_eq!(world.count(Stat::decline_handler_flags), 0);
    }
}

#[test]
fn a_handler_of_kind_eight_binds_its_maps_and_draws_natively() {
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 0);
    world.put(handler + 0x138, 8u8);
    world.put(handler + 0x100, 0x1234u32);
    let events = world.walk(ProducerMode::Depth, &[handler]);
    let maps = TitleSetting::KindMaps {
        ctx: world.ctx,
        maps: 0,
    };
    assert_eq!(sets(&events), [maps]);
    assert_eq!(textures(&events), [1]);
    assert_eq!(world.count(Stat::native_flag_kind), 1);
}

#[test]
fn handler_views_are_placed_and_pick_the_plain_technique() {
    let world = World::new(4 << 20);
    let effect = world.effect(&[
        (world.program(0), PassState::default()),
        (world.program(0), PassState::default()),
    ]);
    let passes: usize = world.get(effect + 0xc68);
    world.put(passes, [1u32 << 24, 1 << 24 | 1 << 15]);
    world.put(effect + 8 + 9, 1u8);
    let material = world.material(effect, 1);
    let draw = |presence: u8| {
        let handler = single(world, material, 0);
        let models: usize = world.get(handler + 8);
        let model: usize = world.get(models + 0x50);
        let set: usize = world.get(world.get::<usize>(model));
        world.put(set + 0x35, 1u8);
        world.put(handler + 0x33d, presence);
        world.put(handler + 0x310, 0x7100_0000u64);
        world.put(handler + 0x318, 0x7200_0000u64);
        native_draws(world, handler).remove(0)
    };
    let programs: usize = world.get(effect + 0xc78);
    let (without, with) = (draw(0), draw(4));
    assert_eq!(without.program, world.get::<usize>(programs));
    assert_eq!(without.handler_views, [0, 0]);
    assert_eq!(with.program, world.get::<usize>(programs + 8));
    assert_eq!(with.handler_views, [0x7100_0000, 0x7200_0000]);
}

#[test]
fn a_split_handler_draws_twice_only_where_the_title_does() {
    for (bits, phase, allowed, mode, draws) in [
        (0x440u16, 0x10u32, 1u8, 0u32, 2),
        (0x440, 0x10, 0, 0, 1),
        (0x440, 0x2b, 1, 0, 1),
        (0x440, 0x10, 1, 1, 1),
        (0x440, 0x10, 1, 2, 2),
        (0x400, 0x10, 1, 0, 1),
    ] {
        let world = World::new(4 << 20);
        world.put(Mock(world).image(rva::SPLIT_ALLOWED), allowed);
        world.put(world.tls + tls_field::TECHNIQUE_RULE, 4u32);
        let handler = single(world, world.simple(1), 0);
        world.put(handler + 0x124, bits);
        let block: usize = world.get(world.tls + tls_field::PHASE);
        world.put(block + 0x1c, phase);
        let call = WalkCall {
            mode,
            ..world.list(&[handler])
        };
        unsafe { walk_list(Mock(world), ProducerMode::Depth, &call) };
        let topologies: Vec<_> = drawn(&world.log.borrow().events)
            .iter()
            .map(|drawn| drawn.topology)
            .collect();
        let expected: &[u8] = if draws == 2 { &[0x23, 4] } else { &[4] };
        assert_eq!(
            topologies, expected,
            "{bits:#x} {phase:#x} {allowed} {mode}"
        );
        let rule: u32 = world.get(world.tls + tls_field::TECHNIQUE_RULE);
        assert_eq!(rule, 4);
    }
}

#[test]
fn a_declined_handler_is_filed_under_every_flag_it_carries() {
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 0);
    world.put(handler + 0x124, 0x8020u16);
    let events = world.walk(ProducerMode::Depth, &[handler, handler]);
    assert_eq!(events, [(); 2].map(|()| Event::TitleHandler(handler)));
    assert_eq!(flag_breakdown(&world.flag_declines), " transition+raster=2");
}

#[test]
fn the_handler_drawn_by_35a3710_is_a_known_title_method() {
    let world = World::new(4 << 20);
    let foreign = world.foreign(0x35a_3710);
    world.walk(ProducerMode::Depth, &[foreign, foreign]);
    assert_eq!(world.count(Stat::title_methods), 2);
    assert_eq!(hit_methods(world), [(0x35a_3710, 2)]);
    assert!(title_method_breakdown(&world.title_method_hits).contains(" 0x35a3710=2 "));
    assert_eq!(world.count(Stat::unknown_handlers), 0);
}

#[test]
fn verify_follows_a_handler_of_more_than_256_draws() {
    super::verify::start_verifying();
    let build = |world: &World, count: usize| {
        let material = world.simple(1);
        world.handler(&vec![(material, world.geometry(0, 1)); count])
    };
    for (count, matched) in [(300, 300), (super::verify::MAX_EXPECTED + 1, 0)] {
        let native = World::new(16 << 20);
        let handler = build(native, count);
        let mut leaves = drawn(&native.walk(ProducerMode::Depth, &[handler]));
        let world = World::new(16 << 20);
        let shift = world.tls.wrapping_sub(native.tls);
        for leaf in &mut leaves {
            leaf.program = leaf.program.wrapping_add(shift);
        }
        world.log.borrow_mut().title_leaves = leaves;
        let handler = build(world, count);
        world.walk(ProducerMode::Verify, &[handler]);
        assert_eq!(world.count(Stat::verify_matched), matched);
        assert_eq!(world.count(Stat::verify_leaves), matched);
        assert_eq!(world.count(Stat::verify_expected), matched);
        assert_eq!(world.count(Stat::verify_extra), 0);
        assert_eq!(world.count(Stat::verify_missing), 0);
        assert_eq!(world.count(Stat::verify_skipped), u64::from(matched == 0));
    }
}

#[test]
fn verify_counts_title_leaves_no_run_predicted_apart_from_extra_ones() {
    let world = verified(|leaves| leaves.push(leaves[0].clone()), false);
    assert_eq!(world.count(Stat::verify_outside_scope), 0);
    assert_eq!(world.count(Stat::verify_extra), 1);

    let world = verified(|_| {}, false);
    let foreign = world.foreign(0x35b_7040);
    world.walk(ProducerMode::Verify, &[foreign]);
    assert_eq!(world.count(Stat::verify_outside_scope), 3);
    assert_eq!(world.count(Stat::verify_extra), 0);
    assert_eq!(world.count(Stat::verify_leaves), 3);
}

#[test]
fn extra_leaves_and_predictions_are_split_by_where_they_come_from() {
    for is_static in [false, true] {
        let world = verified(
            |leaves| leaves.extend([leaves[0].clone(), leaves[1].clone()]),
            is_static,
        );
        let split = |instanced, fixed| [instanced, fixed].map(|stat| world.count(stat));
        let expected = split(
            Stat::verify_expected_instanced,
            Stat::verify_expected_static,
        );
        let extra = split(Stat::verify_extra_instanced, Stat::verify_extra_static);
        let on_its_side = |amount| if is_static { [0, amount] } else { [amount, 0] };
        assert_eq!(expected, on_its_side(3));
        assert_eq!(extra, on_its_side(2));
        assert_eq!(world.count(Stat::verify_expected), 3);
        assert_eq!(world.count(Stat::verify_extra), 2);
        assert_eq!(world.count(Stat::verify_matched), 3);
    }
}

#[test]
fn reports_stop_at_eight_lines_for_mismatches_and_for_extra_leaves() {
    for limit in [REPORTED_MISMATCHES, REPORTED_EXTRA_PER_SOURCE] {
        let reported = AtomicU32::new(0);
        let taken = (0..100).filter(|_| takes_report(&reported, limit)).count();
        assert_eq!((taken as u32, reported.load(Relaxed)), (limit, limit));
    }
    assert_eq!((REPORTED_MISMATCHES, 2 * REPORTED_EXTRA_PER_SOURCE), (8, 8));
}

#[test]
fn a_table_is_found_where_the_title_code_points() {
    const BASE: usize = 0x1_4000_0000;
    for (load, code, table) in [
        (
            rva::LAYER_TABLE_LOAD,
            [0x48, 0x8d, 0x0d, 0x40, 0x64, 0xde, 0x04],
            ABANDONED_LAYERS,
        ),
        (
            rva::LAYER_TABLE_LOAD,
            [0x48, 0x8d, 0x0d, 0xc0, 0xef, 0x6e, 0x06],
            0xb54_42d0,
        ),
        (
            rva::VISIBILITY_TABLE_LOAD,
            [0x48, 0x8d, 0x0d, 0xa0, 0xdb, 0x03, 0x02],
            ABANDONED_VISIBILITY_MODES,
        ),
        (
            rva::VISIBILITY_TABLE_LOAD,
            [0x48, 0x8d, 0x0d, 0xa0, 0xa4, 0xf5, 0x05],
            0xb50_75e0,
        ),
    ] {
        assert_eq!(loaded_table(BASE + load, code), Some(BASE + table));
    }
    let below = [0x48, 0x8d, 0x0d, 0xf9, 0xff, 0xff, 0xff];
    assert_eq!(loaded_table(BASE, below), Some(BASE));
}

#[test]
fn other_code_at_a_table_load_is_refused_by_address() {
    for load in [rva::LAYER_TABLE_LOAD, rva::VISIBILITY_TABLE_LOAD] {
        for byte in 0..LOAD_TABLE_IN_RCX.len() {
            let world = World::new(4 << 20);
            let at = Mock(world).image(load);
            world.put(at + byte, world.get::<u8>(at + byte) ^ 1);
            let found = unsafe { WorkerTables::named_by_title(|rva| Mock(world).image(rva)) };
            assert_eq!(found, Err(at));
        }
    }
}

#[test]
fn every_worker_finds_its_batch_through_the_layer_table_the_title_uses() {
    for slot in 0..=LAST_ADDED_SLOT {
        let world = World::new(4 << 20);
        world.work_on(slot, 5, 0);
        let handler = single(world, world.simple(1), 0);
        let batch: usize = world.get(handler + 0x160);
        assert_eq!(world.walk(ProducerMode::Depth, &[handler]), []);
        world.put(batch + 0xa0, 5u32 << 25 | 0x40_8000);
        let events = world.walk(ProducerMode::Depth, &[handler]);
        assert_eq!(drawn(&events).len(), 1, "slot {slot}");
    }
}

#[test]
fn verify_predicts_the_instanced_draws_of_an_added_recording_thread() {
    let world = verified_after(|world| world.work_on(LAST_ADDED_SLOT, 0, 0), |_| {}, false);
    assert_eq!(world.count(Stat::verify_expected_instanced), 3);
    assert_eq!(world.count(Stat::verify_matched), 3);
    assert_eq!(world.count(Stat::verify_extra), 0);
}

#[test]
fn a_worker_keeps_the_title_only_while_its_own_visibility_mode_is_set() {
    for (mode, native) in [(0, true), (1, false), (2, false)] {
        let world = World::new(4 << 20);
        world.work_on(LAST_ADDED_SLOT, 0, mode);
        let handler = single(world, world.simple(1), 0);
        let events = world.walk(ProducerMode::Depth, &[handler]);
        assert_eq!(drawn(&events).len(), usize::from(native), "mode {mode}");
        assert_eq!(events.contains(&Event::TitleWalk), !native, "mode {mode}");
    }
}

struct Refuser(&'static World, AtomicU64);

unsafe impl Sync for Refuser {}

impl MeshSink for Refuser {
    fn view_heap(&self) -> Option<(u64, u32)> {
        self.0.view_heap.get()
    }

    fn material_bound(&self, _: u64) {}

    fn material_settled(&self, _: usize) {}

    unsafe fn emit(&self, _: &MeshBindlessBatch<'_>) -> bool {
        self.1.fetch_add(1, Relaxed);
        false
    }
}

fn refuser(world: &'static World) -> &'static Refuser {
    let sink: &'static Refuser = Box::leak(Box::new(Refuser(world, AtomicU64::new(0))));
    world.sink.set(Some(sink));
    sink
}

fn with_held_views(check: impl Fn(&'static World)) {
    let world = World::new(4 << 20);
    world.hold_a_view_in_every_slot();
    check(world);
    assert_eq!(world.count(Stat::unemitted_batches), 0);
}

fn alternating(world: &World, turns: usize, items: usize) -> Vec<Vec<(usize, usize)>> {
    let effects = [(); 2].map(|()| world.effect(&[(world.program(0), PassState::default())]));
    (0..turns)
        .map(|i| {
            let material = world.material(effects[i % 2], i as u64 + 1);
            vec![(material, world.geometry(i as u64, 1)); items]
        })
        .collect()
}

fn repeated(order: &[u64], times: usize) -> Vec<u64> {
    order
        .iter()
        .flat_map(|&texture| std::iter::repeat_n(texture, times))
        .collect()
}

#[test]
fn regrouped_indirect_draws_and_the_title_after_them_have_live_tables() {
    for items in [1, 3] {
        with_held_views(|world| {
            let handlers: Vec<_> = alternating(world, 3, items)
                .iter()
                .map(|draws| world.handler(draws))
                .collect();
            let events = world.walk(ProducerMode::Depth, &handlers);
            world.title_draw();
            assert_eq!(textures(&events), repeated(&[1, 3, 2], items));
            assert_eq!(world.count(Stat::segments_regrouped), 1);
            assert_eq!(world.count(Stat::draws_held), 3 * items as u64);
            assert_eq!(world.log.borrow().title_draws, 1);
        });
    }
}

#[test]
fn regrouped_direct_draws_and_the_title_after_them_have_live_tables() {
    for items in [1, 3] {
        with_held_views(|world| {
            world.put(world.tls + tls_field::HOLD_FLAGS, 0u8);
            let draws = alternating(world, 3, items).concat();
            let events = world.run_static(ProducerMode::Depth, &draws);
            world.title_draw();
            assert_eq!(textures(&events), repeated(&[1, 3, 2], items));
            assert_eq!(world.count(Stat::draws_direct), 3 * items as u64);
            assert_eq!(world.count(Stat::segments_regrouped), 1);
            assert_eq!(world.log.borrow().title_draws, 1);
        });
    }
}

#[test]
fn ordered_color_draws_and_the_title_after_them_have_live_tables() {
    for items in [1, 2] {
        with_held_views(|world| {
            world.put(world.ctx + ctx_state::TARGET_COUNT, 2u32);
            let handlers: Vec<_> = alternating(world, 4, items)
                .iter()
                .map(|draws| world.handler(draws))
                .collect();
            let events = world.walk(ProducerMode::On, &handlers);
            world.title_draw();
            assert_eq!(textures(&events), repeated(&[1, 2, 3, 4], items));
            assert_eq!(world.count(Stat::segments_ordered), 1);
        });
    }
}

#[test]
fn every_hand_over_makes_the_title_fill_its_own_tables() {
    with_held_views(|world| {
        let segment = || -> Vec<_> {
            alternating(world, 3, 1)
                .iter()
                .map(|draws| world.handler(draws))
                .collect()
        };
        let foreign = world.foreign(0x35b_7040);
        let mut handlers = segment();
        handlers.push(foreign);
        handlers.extend(segment());
        handlers.extend(segment());
        handlers.extend([foreign, foreign]);
        world.walk(ProducerMode::Depth, &handlers);
        assert_eq!(world.log.borrow().title_draws, 3);
        assert_eq!(world.count(Stat::draws_held), 9);
    });
}

#[test]
fn a_title_callback_after_a_segment_fills_its_own_tables() {
    with_held_views(|world| {
        let handlers: Vec<_> = alternating(world, 3, 1)
            .iter()
            .map(|draws| world.handler(draws))
            .collect();
        for reason in [
            Fence::Transition,
            Fence::Predicate,
            Fence::Submit,
            Fence::End,
        ] {
            let admitted = unsafe {
                with_worker(Mock(world), ProducerMode::Depth, |worker| {
                    for draw in planned(world, &handlers) {
                        or_u64(worker.ctx + ctx_field::PENDING_DIRTY, 1);
                        assert!(worker.hold(&draw));
                    }
                    worker.fence(reason);
                    world.title_draw();
                })
            };
            assert!(admitted);
        }
        assert_eq!(world.log.borrow().title_draws, 4);
    });
}

#[test]
fn a_table_captured_without_a_dirty_bit_is_handed_over_dirty() {
    with_held_views(|world| {
        let handlers = [single(world, world.simple(1), 1)];
        let draw = planned(world, &handlers).remove(0);
        let ctx = world.ctx;
        world.put(ctx + ctx_field::GFX_PIPELINE_LAYOUT, draw.inputs.program);
        world.put(ctx + ctx_field::GFX_CACHED_TABLES, 0xdead_0000u64);
        world.put(ctx + ctx_field::PENDING_DIRTY, 0u64);
        world.put(ctx + ctx_field::DIRTY_LO, 0u64);
        let admitted = unsafe {
            with_worker(Mock(world), ProducerMode::Depth, |worker| {
                assert!(worker.hold(&draw));
            })
        };
        assert!(admitted);
        world.title_draw();
        assert_eq!(world.log.borrow().title_draws, 1);
    });
}

#[test]
fn an_empty_layout_clears_an_old_handle_at_the_handover() {
    with_held_views(|world| {
        let handler = single(world, world.simple(1), 1);
        let draw = planned(world, &[handler]).remove(0);
        let ctx = world.ctx;
        let layout: usize = world.get(draw.inputs.program + layout_field::GFX_TABLE_LAYOUTS);
        let descriptors: u16 = world.get(layout + layout_field::TABLE_DESCRIPTORS);
        let cached = ctx + ctx_field::GFX_CACHED_TABLES;
        world.put(ctx + ctx_field::GFX_PIPELINE_LAYOUT, draw.inputs.program);
        world.put(ctx + ctx_field::PENDING_DIRTY, 0u64);
        world.put(ctx + ctx_field::DIRTY_LO, 0u64);
        world.put(cached, 0xdead_0000u64);
        world.put(layout + layout_field::TABLE_DESCRIPTORS, 0u16);
        assert!(unsafe {
            with_worker(Mock(world), ProducerMode::Depth, |worker| {
                assert!(worker.hold(&draw));
                worker.fence(Fence::End);
                let dirty: u64 = world.get(ctx + ctx_field::DIRTY_LO);
                assert_eq!(dirty & DIRTY_TABLE_BITS, DIRTY_TABLE_BITS);
                assert_eq!(world.get::<u64>(cached), 0);
                assert_eq!(world.log.borrow().title_fills, 0);
                world.put(layout + layout_field::TABLE_DESCRIPTORS, descriptors);
                world.title_draw();
                let rebuilt: u64 = world.get(cached);
                assert_ne!(rebuilt, 0);
                assert_ne!(rebuilt, 0xdead_0000);
                let log = world.log.borrow();
                assert_eq!(log.device.table, rebuilt);
            })
        });
    });
}

#[test]
fn same_pipeline_quad_mask_transitions_split_and_restore_the_wanted_state() {
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 1);
    let draw = planned(world, &[handler]).remove(0);
    let applied = |world: &World| world.log.borrow().device.quad_mask;
    let wanted = world.ctx + ctx_state::QUAD_MASK;
    assert!(unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |worker| {
            for mask in [0x0001_0000_0001_0000u64, u64::MAX] {
                world.put(wanted, mask);
                assert!(worker.hold(&draw));
                assert!(worker.hold(&draw));
            }
            assert_eq!(applied(world), 0x0001_0000_0001_0000);
            assert_eq!(world.get::<u64>(wanted), u64::MAX);
            assert_eq!(worker.a.counted(Stat::quad_mask_diff), 1);
            assert_eq!(worker.a.counted(Stat::diff_pso_or_first), 1);
            worker.fence(Fence::End);
            assert_eq!(applied(world), u64::MAX);
            assert_eq!(world.get::<u64>(wanted), u64::MAX);
            assert_eq!(worker.a.counted(Stat::batches_emitted), 2);
        })
    });
}

#[test]
fn hard_state_ahead_of_a_regrouped_segment_keeps_its_tables() {
    with_held_views(|world| {
        let handlers: Vec<_> = alternating(world, 3, 1)
            .iter()
            .map(|draws| world.handler(draws))
            .collect();
        unsafe { or_u64(world.ctx + ctx_field::PENDING_DIRTY, 1 << 27) };
        world.walk(ProducerMode::Depth, &handlers);
        world.title_draw();
        assert_eq!(world.log.borrow().state_flushes, 3);
    });
}

fn instanced_handlers(world: &World, count: u64) -> Vec<usize> {
    let effects = [(); 2].map(|()| {
        let effect = world.effect(&[(world.program(0), PassState::default())]);
        let layout: usize = world.get(effect);
        world.put(layout, 3u8);
        world.put(
            world.get::<usize>(layout + 0x60),
            [0xffu8, 0, 1, 0, 1, 4, 0, 0],
        );
        effect
    });
    (0..count)
        .map(|i| {
            let material = world.material(effects[i as usize % 2], i + 1);
            world.put(material + 0x30, world.alloc(16 * 8));
            single(world, material, i)
        })
        .collect()
}

#[test]
fn a_taken_segment_asks_the_title_for_nothing_and_hands_its_tables_back_dirty() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let handlers = instanced_handlers(world, 6);
    let cached = world.ctx + ctx_field::GFX_CACHED_TABLES;
    world.put(cached, 0xdead_0000u64);
    world.walk(ProducerMode::Depth, &handlers);
    world.assert_no_title_tables();
    let batches = sink.0.lock().unwrap();
    let sequences: Vec<_> = batches.iter().map(Taken::sequence).collect();
    assert_eq!(sequences, [[0, 2, 4], [1, 3, 5]]);
    let textures: Vec<_> = batches.iter().map(Taken::textures).collect();
    assert_eq!(textures, [[1, 3, 5], [2, 4, 6]]);
    assert_eq!(world.count(Stat::material_stamps), 6);
    assert_eq!(world.count(Stat::draws_coalesced), 4);
    assert_eq!(world.count(Stat::draws_coalesced_far), 4);
    let owners: Vec<u64> = handlers
        .iter()
        .map(|&handler| {
            let path = [8, 0x10, 0x10, 0];
            path.iter()
                .fold(handler, |at, &offset| world.get(at + offset)) as u64
        })
        .collect();
    assert_eq!(world.log.borrow().owners, owners);
    assert_eq!(world.get::<u64>(cached), 0);
    let dirty: u64 = world.get(world.ctx + ctx_field::DIRTY_LO);
    assert_eq!(dirty & DIRTY_TABLE_BITS, DIRTY_TABLE_BITS);
    drop(batches);
    world.title_draw();
    assert_eq!(world.log.borrow().title_fills, 1);
}

#[test]
fn a_title_fill_inside_the_producer_trips_the_gate() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    for injected in [false, true] {
        let walk = std::thread::spawn(move || {
            let world = World::new(4 << 20);
            recorder(world);
            world.title_binds_roots.set(injected);
            let handlers = instanced_handlers(world, 4);
            let walk = AssertUnwindSafe(|| world.walk(ProducerMode::Depth, &handlers));
            let walked = catch_unwind(walk).is_ok();
            let filled = world.log.borrow().title_fills > 0;
            let gate = AssertUnwindSafe(|| world.assert_no_title_tables());
            (walked, filled, catch_unwind(gate).is_err())
        });
        let stopped = injected && cfg!(debug_assertions);
        assert_eq!(walk.join().unwrap(), (!stopped, injected, injected));
    }
}

#[test]
fn a_list_that_stays_with_the_title_is_filed_under_its_one_cause() {
    type Change = fn(&World);
    let causes: [(Stat, Change); 6] = [
        (Stat::lists_without_context, |world| {
            world.put(world.tls + tls_field::CONTEXT, 0usize);
        }),
        (Stat::lists_without_context, |world| {
            world.put(world.tls + tls_field::INITIALIZED, 0u8);
        }),
        (Stat::lists_setup, |world| {
            world.put(world.tls + tls_field::SETUP_PASS, 1u8);
        }),
        (Stat::lists_forced_pipeline, |world| {
            world.put(world.ctx + ctx_state::FORCED_PIPELINE, 1usize);
        }),
        (Stat::lists_without_depth, |world| {
            world.put(world.ctx + ctx_state::DEPTH_TARGET, 0usize);
        }),
        (Stat::lists_visibility, |world| world.work_on(0, 0, 1)),
    ];
    let filed = |world: &World| {
        [
            Stat::lists_nested,
            Stat::lists_without_context,
            Stat::lists_setup,
            Stat::lists_forced_pipeline,
            Stat::lists_without_depth,
            Stat::lists_visibility,
        ]
        .into_iter()
        .filter(|&stat| world.count(stat) != 0)
        .map(|stat| (stat, world.count(stat)))
        .collect::<Vec<_>>()
    };
    for (cause, change) in causes {
        let world = World::new(4 << 20);
        let handler = single(world, world.simple(1), 0);
        let run = world.static_call(&static_draws(world, &[1, 2]));
        change(world);
        unsafe { static_run(Mock(world), ProducerMode::Depth, &run) };
        assert_eq!(world.log.borrow().events, [Event::TitleStatic]);
        assert_eq!(filed(world), [], "a static run is no list");
        let events = world.walk(ProducerMode::Depth, &[handler]);
        assert_eq!(events, [Event::TitleWalk], "{cause:?}");
        assert_eq!(filed(world), [(cause, 1)]);
        assert_eq!(world.count(Stat::lists_seen), 1);
        assert_eq!(world.count(Stat::lists_native), 0);
    }
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 0);
    assert!(unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |_| {
            let events = world.walk(ProducerMode::Depth, &[handler]);
            assert_eq!(events, [Event::TitleWalk]);
        })
    });
    assert_eq!(filed(world), [(Stat::lists_nested, 1)]);
}

#[test]
fn a_list_without_a_view_heap_stays_with_the_title() {
    let world = World::new(4 << 20);
    world.view_heap.set(None);
    let handler = single(world, world.simple(1), 0);
    let events = world.walk(ProducerMode::Depth, &[handler]);
    assert_eq!(events, [Event::TitleWalk]);
    let events = world.run_static(ProducerMode::Depth, &static_draws(world, &[1, 2]));
    assert_eq!(events, [Event::TitleStatic]);
    assert_eq!(world.count(Stat::draws_held), 0);
    assert_eq!(world.count(Stat::decline_view_heap), 3);
    world.view_heap.set(Some(VIEW_HEAP));
    let events = world.walk(ProducerMode::Depth, &[handler]);
    assert_eq!(textures(&events), [1]);
}

#[test]
fn a_clean_table_keeps_its_rows_and_a_dirty_one_is_captured_again() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let draw = planned(world, &[single(world, world.simple(1), 1)]).remove(0);
    let slot = world.ctx + ctx_state::SLOTS + 8;
    let admitted = unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |worker| {
            for texture in [1u64, 1, 2, 2] {
                if world.get::<u64>(slot) != texture {
                    world.put(slot, texture);
                    or_u64(world.ctx + ctx_field::PENDING_DIRTY, 1);
                }
                assert!(worker.hold(&draw));
            }
            worker.fence(Fence::Draws);
            assert!(worker.hold(&draw));
            worker.fence(Fence::End);
            worker.publish_stats();
        })
    };
    assert!(admitted);
    let batches = sink.0.lock().unwrap();
    let tables: Vec<_> = batches
        .iter()
        .map(|batch| batch.of(|item| item.tables[0]))
        .collect();
    assert_eq!(tables, [vec![0, 0, 11, 11], vec![0]]);
    let textures: Vec<_> = batches.iter().map(Taken::textures).collect();
    assert_eq!(textures, [vec![1, 1, 2, 2], vec![2]]);
    assert_eq!(world.count(Stat::rows_captured), 33);
    assert_eq!(world.count(Stat::rows_reused), 22);
    assert_eq!(world.count(Stat::table_0_diff), 1);
}

#[test]
fn a_table_that_does_not_fit_starts_a_new_segment_without_a_handover() {
    let world = World::new(8 << 20);
    let sink = recorder(world);
    world.table_rows.set(MAX_TABLE_ROWS);
    let effect = world.effect(&[(world.program(0), PassState::default())]);
    let handlers: Vec<_> = (0..90)
        .map(|i| single(world, world.material(effect, i + 1), i))
        .collect();
    world.walk(ProducerMode::Depth, &handlers);
    let batches = sink.0.lock().unwrap();
    let sizes: Vec<_> = batches.iter().map(|batch| batch.items.len()).collect();
    assert_eq!(sizes, [29, 29, 29, 3]);
    let textures: Vec<_> = batches.iter().flat_map(Taken::textures).collect();
    assert_eq!(textures, (1..=90).collect::<Vec<_>>());
    assert_eq!(world.count(Stat::fence_rows), 3);
    assert_eq!(world.count(Stat::fence_end), 1);
    world.assert_no_title_tables();
}

fn context_view_draw(world: &World, record: usize) -> (Draw, usize) {
    const SLOT: usize = 3;
    world.real_slots.set(true);
    let draw = planned(world, &[single(world, world.simple(1), 1)]).remove(0);
    let layout = world.object(0x20, [(0, 0x99), (8, 1 | 1 << 24), (0x18, SLOT as u64)]);
    world.put(
        draw.inputs.program + layout_field::GFX_TABLE_LAYOUTS,
        layout,
    );
    let home = world.ctx + PLACED_VIEWS + 32 * SLOT;
    world.put(world.ctx + ctx_state::SLOTS + 8 * SLOT, home);
    world.put(home + 0x18, record);
    (draw, home)
}

#[test]
fn moving_a_context_view_after_a_draw_is_held_leaves_that_draw_its_own_rows() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let record = world.object(32, [(0, 0x11), (24, 0x12)]);
    let (draw, _) = context_view_draw(world, record);
    let admitted = unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |worker| {
            assert!(worker.hold(&draw));
            world.put(record, [0x21u64, 0, 0, 0x22]);
            or_u64(world.ctx + ctx_field::PENDING_DIRTY, 1);
            assert!(worker.hold(&draw));
            world.put(record, [u64::MAX; 4]);
            worker.fence(Fence::End);
            worker.publish_stats();
        })
    };
    assert!(admitted);
    let batches = sink.0.lock().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(
        batches[0].rows,
        [
            [[0x11, 0, 0, 0, 0, 0, 0x12, 0]],
            [[0x21, 0, 0, 0, 0, 0, 0x22, 0]]
        ]
    );
    assert_eq!(world.count(Stat::fence_ctx_view), 0);
}

#[test]
fn a_context_view_named_by_index_is_drawn_before_anything_can_move_it() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let heap = world.alloc(32 * 8);
    world.view_heap.set(Some((heap as u64, 8)));
    let (draw, home) = context_view_draw(world, heap + 32 * 2);
    let admitted = unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |worker| {
            for index in [2, 5] {
                world.put(home + 0x18, heap + 32 * index);
                or_u64(world.ctx + ctx_field::PENDING_DIRTY, 1);
                assert!(worker.hold(&draw));
                assert_eq!(sink.0.lock().unwrap().len(), index / 2);
            }
            worker.publish_stats();
        })
    };
    assert!(admitted);
    let batches = sink.0.lock().unwrap();
    let named = |index| [[crate::tables::REFERENCE_TAG, index, 0, 0, 0, 0, 0, 0]];
    let rows: Vec<_> = batches
        .iter()
        .flat_map(|batch| batch.rows.clone())
        .collect();
    assert_eq!(rows, [named(2), named(5)]);
    assert_eq!(world.count(Stat::fence_ctx_view), 2);
}

fn two_pass_draws(world: &World, items: usize) -> Vec<(usize, usize)> {
    let passes = [2, 3].map(|raster| {
        let state = PassState {
            raster,
            flags: 1,
            ..Default::default()
        };
        (world.program(0), state)
    });
    let material = world.material(world.effect(&passes), 1);
    vec![(material, world.geometry(0, 1)); items]
}

#[test]
fn passes_over_the_same_slots_become_one_batch_each() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    let handler = world.handler(&two_pass_draws(world, 4));
    world.walk(ProducerMode::Depth, &[handler]);
    let batches = sink.0.lock().unwrap();
    let of = |field: fn(&MeshBindlessItem) -> u32| -> Vec<Vec<u32>> {
        batches.iter().map(|batch| batch.of(field)).collect()
    };
    assert_eq!(
        of(|item| item.sequence),
        [[0, 2, 4, 6], [1, 3, 5, 7]].map(Vec::from)
    );
    let offsets = of(|item| item.arg_offset_or_groups_x);
    let first = offsets[0][0];
    let slots = Vec::from([0, 16, 32, 48].map(|at| first + at));
    assert_eq!(offsets, [slots.clone(), slots]);
    assert_eq!(world.count(Stat::draws_coalesced), 6);
    assert_eq!(world.count(Stat::draws_coalesced_far), 6);
    assert_eq!(world.count(Stat::pso_runs_before), 8);
    assert_eq!(world.count(Stat::pso_runs_after), 2);
    assert_eq!(world.count(Stat::batches_emitted), 2);
    world.assert_no_title_tables();
}

#[test]
fn a_coalesced_batch_names_the_slot_of_each_of_its_draws() {
    let world = World::new(4 << 20);
    let handler = world.handler(&two_pass_draws(world, 3));
    let events = world.walk(ProducerMode::Depth, &[handler]);
    let leaves: Vec<_> = drawn(&events)
        .iter()
        .map(|drawn| (drawn.raster, drawn.leaf.target))
        .collect();
    let first = leaves[0].1;
    let expected = [2, 3].map(|raster| [0, 16, 32].map(|at| (raster, first + at)));
    assert_eq!(leaves, expected.concat());
}

#[test]
fn passes_whose_order_can_show_are_never_coalesced() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    world.put(world.ctx + ctx_state::TARGET_COUNT, 1u32);
    let handler = world.handler(&two_pass_draws(world, 3));
    world.walk(ProducerMode::On, &[handler]);
    let order: Vec<_> = sink
        .0
        .lock()
        .unwrap()
        .iter()
        .flat_map(Taken::sequence)
        .collect();
    assert_eq!(order, [0, 1, 2, 3, 4, 5]);
    assert_eq!(world.count(Stat::draws_coalesced), 0);
}

#[test]
fn slots_that_moved_under_another_pipeline_keep_a_draw_out_of_an_older_batch() {
    let world = World::new(4 << 20);
    let handlers: Vec<_> = alternating(world, 3, 1)
        .iter()
        .map(|draws| world.handler(draws))
        .collect();
    let draws = planned(world, &handlers);
    let slot = world.ctx + ctx_state::SLOTS + 8;
    let admitted = unsafe {
        with_worker(Mock(world), ProducerMode::Depth, |worker| {
            for (draw, texture) in [(0, 1u64), (1, 1), (0, 2), (1, 2), (0, 2)] {
                if world.get::<u64>(slot) != texture {
                    world.put(slot, texture);
                    or_u64(worker.ctx + ctx_field::PENDING_DIRTY, 1);
                }
                assert!(worker.hold(&draws[draw]));
            }
        })
    };
    assert!(admitted);
    let events = world.log.borrow().events.clone();
    assert_eq!(textures(&events), [1, 2, 2, 1, 2]);
}

#[test]
fn culled_passes_that_coalesce_take_their_slots_in_the_order_they_are_issued() {
    let world = World::new(4 << 20);
    let sink = recorder(world);
    world.run_static(ProducerMode::Depth, &two_pass_draws(world, 3));
    let batches = sink.0.lock().unwrap();
    let items = batches.iter().flat_map(|batch| batch.items.clone());
    let issued: Vec<_> = items
        .map(|item| (item.sequence, item.arg_offset_or_groups_x / 32))
        .collect();
    assert_eq!(issued, [(0, 0), (2, 1), (4, 2), (1, 3), (3, 4), (5, 5)]);
    let entries: usize = world.get(world.tls + tls_field::CULL_ENTRIES);
    for slot in 0..6 {
        let words: [u32; 6] = world.get(entries + CULL_ENTRY_SIZE * slot);
        assert_eq!(words[1], slot as u32);
    }
}

#[test]
fn a_masked_handler_binds_the_mask_the_title_binds() {
    const MASK: u64 = 0x7300_0000;
    let world = World::new(4 << 20);
    let handler = single(world, world.simple(1), 0);
    let bits = world.object(16, [(0, 0xff25_5136_0000_0000)]);
    world.put(handler + 0x33c, 1u8);
    world.put(handler + 0x2e0, bits);
    world.put(handler + 0x2ec, 40i32);
    assert_eq!(native_draws(world, handler)[0].mask, bits as u64);
    world.put(handler + 0x2e0, MASK);
    assert_eq!(native_draws(world, handler)[0].mask, MASK);
    world.put(handler + 0x2e0, 0u64);
    assert_eq!(native_draws(world, handler)[0].mask, 0);
}
