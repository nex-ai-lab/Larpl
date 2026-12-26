use super::segment::{Draw, PipelineInputs, Worker};
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InstancedPlan {
    Refused(Stat),
    Direct { groups: u32 },
    Nothing,
    Indirect { word: u32, arguments: u64 },
}

const BATCH_DRAW_RECORD_OFF: usize = 0x60;
const RECORD_SLICE_PITCH_OFF: usize = 0x20;

const fn lane_shift(packed: u64) -> u32 {
    if packed & 0x7fff != 1 {
        return 0;
    }
    let high = packed >> 40 & 0x7f_ffff;
    let low = packed >> 16 & 0x7f_ffff;
    let size = if low > high { low } else { high };
    size.wrapping_sub(1).leading_zeros().wrapping_sub(0x39)
}

pub(super) const fn root_word(word: u32, shift: u32) -> u32 {
    shift << 29 | word | DIRECT_WORD
}

pub(super) const fn direct_leaf(groups: u32) -> LeafCall {
    LeafCall {
        kind: MeshEmitKind::DirectGroups,
        amount: groups,
        target: 0,
    }
}

pub(super) const fn heap_leaf(arguments: u64) -> LeafCall {
    LeafCall {
        kind: MeshEmitKind::Indirect16BSlot,
        amount: 0,
        target: arguments,
    }
}

pub(super) unsafe fn is_mesh_program(program: usize) -> bool {
    unsafe {
        if program == 0 {
            return false;
        }
        let stage: usize = read(program + program_field::GEOMETRY_STAGE);
        stage != 0
            && read::<u64>(stage + shader_field::FLAGS) & MESH_STAGE_FLAGS == MESH_STAGE_FLAGS
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct InstancedParams {
    pub batch: usize,
    pub lod: u32,
    pub phase: u32,
    pub view_slot: u32,
    pub accumulated: u32,
    pub counter: u32,
}

const _: () = assert!(std::mem::offset_of!(InstancedParams, counter) == 0x18);

unsafe fn plan_instanced<H: Host>(
    h: H,
    program: usize,
    geometry: usize,
    params: &InstancedParams,
    plain: u8,
) -> InstancedPlan {
    unsafe {
        let meshlets: usize = read(geometry + 0x40);
        if meshlets == 0 {
            return InstancedPlan::Refused(Stat::unemitted_no_meshlets);
        }
        if !is_mesh_program(program) {
            return InstancedPlan::Refused(Stat::unemitted_no_mesh_stage);
        }
        let batch = params.batch;
        let shared_batch: usize = read(batch);
        let packed: u64 = read(meshlets + 8);
        if read::<u8>(shared_batch + 0x88) & 2 == 0 || read::<u32>(batch + 0xa0) & 0x40_0000 == 0 {
            let instances = read::<u32>(shared_batch + 8);
            return InstancedPlan::Direct {
                groups: ((packed & 0x7fff) as u32).wrapping_mul(instances),
            };
        }

        let slot = params
            .view_slot
            .wrapping_mul(read(shared_batch + 0x40))
            .wrapping_add(read(shared_batch + 0x50 + 4 * params.lod as usize))
            .wrapping_add(params.accumulated)
            .wrapping_add(params.counter);
        let culler: usize = read(batch + 0x80);
        let shift = lane_shift(packed);
        let external = read::<u8>(batch + 0xa4) & 4 != 0;
        let first_slot = read::<u32>(batch + 0x74);
        let visible = if external {
            (shift != 0).then_some(0x78)
        } else {
            let compacted =
                read::<u32>(batch + 0x94) != 0 && read::<u8>(culler) & 1 != 0 && plain == 0;
            (shift != 0 || compacted).then_some(0x50)
        };
        let base = if external {
            read::<u64>(batch + 0x88)
        } else {
            read::<u64>(culler + 0x38).wrapping_add(u64::from(first_slot) << 4)
        };
        if base == 0 {
            return InstancedPlan::Nothing;
        }
        let word = visible.map_or(0, |at| {
            let heap: u64 = read(h.image(title_rva::INDIRECT_HEAP_BASE));
            let offset = read::<u64>(culler + at).wrapping_sub(heap) as u32;
            let index = (offset >> 2).wrapping_add(slot).wrapping_add(first_slot);
            root_word(index | HEAP_WORD, shift)
        });
        InstancedPlan::Indirect {
            word,
            arguments: base.wrapping_add(u64::from(slot) << 4),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Passes {
    pub slot: u8,
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MaterialPass {
    pub material: usize,
    pub index: u32,
    pub pass: usize,
}

impl MaterialPass {
    unsafe fn effect(&self) -> usize {
        unsafe { read(self.material) }
    }

    unsafe fn program(&self) -> usize {
        unsafe { read(read::<usize>(self.effect() + 0xc78) + 8 * self.index as usize) }
    }

    unsafe fn bindings(&self) -> usize {
        unsafe {
            let layout: usize = read(self.effect());
            let at = read::<u16>(read::<usize>(layout + 0x58) + 2 * self.index as usize);
            read::<usize>(layout + 0x60) + usize::from(at)
        }
    }

    pub(super) unsafe fn inputs(&self, ctx: usize, topology: Option<u8>) -> PipelineInputs {
        unsafe {
            let byte = |at| read::<u8>(self.pass + at);
            let flags = byte(pass_field::FLAGS);
            let program = self.program();
            let mut inputs = PipelineInputs::read(ctx);
            inputs.program = program;
            inputs.topology = topology.unwrap_or_else(|| read(program + program_field::TOPOLOGY));
            if flags & 1 != 0 {
                inputs.raster = byte(pass_field::RASTER);
            }
            if flags & 2 != 0 {
                inputs.depth_stencil =
                    u16::from(byte(pass_field::DEPTH_STENCIL)) + u16::from(flags & 0x40) * 4;
            }
            if flags & 4 != 0 {
                inputs.blend = u16::from(byte(pass_field::BLEND)) + u16::from(flags & 0x80) * 2;
            }
            if flags & 8 != 0 {
                inputs.stencil_ref = byte(pass_field::STENCIL_REF).into();
            }
            inputs
        }
    }

    pub(super) unsafe fn word_index(&self) -> u8 {
        unsafe { read(self.pass + pass_field::WORD) }
    }
}

pub(super) const fn mask_admits(have: u32, want: u32) -> bool {
    let both = have & want;
    both > 0xff && both & 0xff != 0
}

pub(super) unsafe fn split_tail(set: usize) -> u32 {
    unsafe {
        let own = read::<u16>(set + 0x16);
        if own != 0 {
            return own.into();
        }
        let packed = read::<u8>(set + 0x35);
        let plain = read::<u16>(set + 0x14) != 0 || packed & 1 != 0;
        let high = if plain {
            0
        } else {
            u32::from(read::<u8>(set + 0x30)) << 7
        };
        high | u32::from(packed >> 1)
    }
}

unsafe fn table_material(group: usize, set: usize, index: usize) -> usize {
    unsafe {
        let at = read::<u16>(read::<usize>(set + 0x20) + 2 * index);
        read(read::<usize>(group + 0x10) + 8 * usize::from(at))
    }
}

pub(super) struct Materials {
    forced: usize,
    mask: u32,
    group: usize,
    set: usize,
}

impl Materials {
    pub(super) unsafe fn new(tls: usize, group: usize, set: usize) -> Self {
        unsafe {
            let forced: usize = read(tls + tls_field::FORCED_MATERIAL);
            let mask = if forced != 0 && read::<u8>(forced + 0x38) & 1 == 0 {
                read(forced + 0x3c)
            } else {
                u32::MAX
            };
            Self {
                forced,
                mask,
                group,
                set,
            }
        }
    }

    pub(super) unsafe fn admitted(&self, index: usize, want: u32) -> Option<usize> {
        unsafe {
            let own = || table_material(self.group, self.set, index);
            let mask = if self.mask == u32::MAX {
                read(own() + 0x3c)
            } else {
                self.mask
            };
            if !mask_admits(mask, want) {
                return None;
            }
            Some(if self.forced == 0 { own() } else { self.forced })
        }
    }
}

unsafe fn handles_are_stamped<H: Host>(h: H, material: usize, bindings: usize) -> bool {
    unsafe {
        let handles: usize = read(material + 0x30);
        if handles == 0 {
            return true;
        }
        let frame = u64::from(read::<u32>(h.image(rva::FRAME_COUNTER)));
        let stamped = |index: u8| read::<u64>(handles + 16 * usize::from(index) + 8) == frame;
        let primary = read(read::<usize>(read::<usize>(material)));
        let blocks = bindings + 3 + usize::from(read::<u8>(bindings + 2));
        (read::<[u8; 2]>(bindings) == [0xff, 0] || stamped(primary))
            && (0..usize::from(read::<u8>(blocks))).all(|i| stamped(read(blocks + 1 + i)))
    }
}

unsafe fn stamps(bindings: usize) -> u64 {
    unsafe {
        let primary = read::<[u8; 2]>(bindings) != [0xff, 0];
        let blocks = bindings + 3 + usize::from(read::<u8>(bindings + 2));
        u64::from(primary) + u64::from(read::<u8>(blocks))
    }
}

unsafe fn texture(textures: usize, index: u8, slots: usize) -> u64 {
    unsafe {
        const HANDLE: u64 = 1 << 63;
        let value: u64 = read(textures + 8 * usize::from(index));
        if value & HANDLE == 0 || value & !HANDLE == 0 {
            return value;
        }
        let slot = read::<u16>((value & !HANDLE) as usize + 6);
        let entry = slots + 16 * usize::from(slot);
        if read::<u8>(entry + 0xc).min(read(entry + 0xe)) == 0 {
            return 0;
        }
        read(read::<usize>(entry) + 0x28)
    }
}

const BUFFER_VIEW: usize = 0x38;

impl<H: Host> Worker<'_, H> {
    pub(super) unsafe fn passes(&self, material: usize, slot: u8) -> Passes {
        unsafe {
            let effect: usize = read(material);
            let sets = self.ctx + ctx_state::TECHNIQUE_SETS;
            let pick =
                |set: u8| -> u8 { read(effect + usize::from(slot) + 8 + 0x14 * usize::from(set)) };
            let mut index = pick(read(sets + 2));
            if index == 0xff && read::<u8>(sets + 1) == 1 {
                index = pick(read(sets));
            }
            write(self.tls + tls_field::PASS_INDEX, index);
            write(self.tls + tls_field::PASS_KNOWN, 1u8);
            let packed = if index == 0xff {
                0
            } else {
                read::<u32>(read::<usize>(effect + 0xc68) + 4 * usize::from(index))
            };
            Passes {
                slot,
                first: packed >> 15 & 0x1ff,
                count: packed >> 24,
            }
        }
    }

    pub(super) unsafe fn enter_pass(
        &self,
        material: usize,
        passes: &Passes,
        ordinal: u32,
    ) -> MaterialPass {
        unsafe {
            let index = passes.first + ordinal;
            let effect: usize = read(material);
            let pass = read::<usize>(effect + 0xc70) + pass_field::SIZE * index as usize;
            write(self.tls + tls_field::MATERIAL, material);
            write(self.ctx + ctx_state::TECHNIQUE, passes.slot);
            write(self.ctx + ctx_state::PASS, pass);
            MaterialPass {
                material,
                index,
                pass,
            }
        }
    }

    pub(super) unsafe fn leave_pass(&self) {
        unsafe {
            write(self.ctx + ctx_state::PASS, 0usize);
            write(self.ctx + ctx_state::TECHNIQUE, 0u8);
            write(self.tls + tls_field::MATERIAL, 0usize);
        }
    }

    pub(super) unsafe fn bind_slot(&self, code: u16, value: u64) {
        unsafe {
            if code == 0 {
                return;
            }
            let slot = usize::from(code >> 2);
            let at = self.ctx + ctx_state::SLOTS + 8 * slot;
            if read::<u64>(at) == value {
                return;
            }
            write(at, value);
            or_u64(self.ctx + ctx_field::PENDING_DIRTY, 1 << (code & 3));
            self.release_slot(slot);
        }
    }

    unsafe fn release_slot(&self, slot: usize) {
        unsafe {
            if read::<usize>(self.ctx + ctx_state::HELD_VIEWS + 8 * slot) != 0 {
                self.h.release_view(self.ctx, slot);
            }
            write(self.ctx + ctx_state::SLOT_SIZES + 2 * slot, 0u16);
        }
    }

    unsafe fn place_view(&self, which: usize, view: PlacedView) {
        unsafe {
            let code: u16 = read(self.h.image(rva::INSTANCE_CODES) + 2 * which);
            if code == 0 {
                return;
            }
            let slot = usize::from(code >> 2);
            self.h.place_view(self.ctx, code, view);
            self.release_slot(slot);
        }
    }

    pub(super) unsafe fn place_handler_views(&mut self, handler: usize, instances: u32) {
        unsafe {
            let codes = self.h.image(rva::HANDLER_VIEW_CODES);
            for which in 0..2 {
                let code: u16 = read(codes + 2 * which);
                if code == 0 {
                    continue;
                }
                let view = PlacedView {
                    address: read(handler + 0x310 + 8 * which),
                    bytes: u64::from(instances) * 4,
                    stride: 4,
                };
                self.h.place_view(self.ctx, code, view);
                self.release_slot(usize::from(code >> 2));
            }
            self.a.bound_material = (0, 0);
        }
    }

    unsafe fn bind_code(&self, which: usize, value: u64) {
        unsafe {
            self.bind_slot(read(self.h.image(rva::INSTANCE_CODES) + 2 * which), value);
        }
    }

    pub(super) unsafe fn bind_instances(&mut self, shared_batch: usize) {
        unsafe {
            let descriptor: usize = read(shared_batch + 0x68);
            if descriptor != 0 {
                let view = read(descriptor + 0x28);
                self.bind_code(1, view);
                self.bind_code(2, view);
                return;
            }
            let first: u64 = read(shared_batch + 0x78);
            let second: u64 = read(shared_batch + 0x80);
            let view = |address| PlacedView {
                address,
                bytes: u64::from(read::<u32>(shared_batch + 8) << 6),
                stride: 0x40,
            };
            self.place_view(1, view(first));
            self.place_view(2, view(if second == 0 { first } else { second }));
        }
    }

    pub(super) unsafe fn bind_visibility(&mut self, params: &InstancedParams, lods: u64) {
        unsafe {
            let batch = params.batch;
            let shared_batch: usize = read(batch);
            let culled = read::<u8>(shared_batch + 0x88) & 2 != 0
                && read::<u32>(batch + 0xa0) & 0x40_0000 != 0;
            let none: u64 = read(self.h.image(rva::NO_MASK_VIEW));
            if !culled {
                self.bind_code(0, read(self.h.image(rva::NO_INSTANCE_VIEW)));
                self.bind_code(3, none);
                return;
            }
            let bytes = u64::from(read::<u32>(shared_batch + 8)) * 4;
            let record: usize = read(batch + BATCH_DRAW_RECORD_OFF);
            let pitch = if record == 0 {
                bytes
            } else {
                u64::from(read::<u32>(record + RECORD_SLICE_PITCH_OFF))
            };
            self.place_view(
                0,
                PlacedView {
                    address: lods.wrapping_add(u64::from(params.view_slot) * pitch),
                    bytes,
                    stride: 4,
                },
            );
            let mask: usize = read(self.tls + tls_field::MASK_VIEW);
            if mask == 0 {
                self.bind_code(3, none);
                return;
            }
            let bits: i32 = read(mask + 0xc);
            let words = (bits >> 5) + i32::from(bits & 0x1f != 0);
            self.place_view(
                3,
                PlacedView {
                    address: read(mask),
                    bytes: i64::from(words.wrapping_mul(4)) as u64,
                    stride: 4,
                },
            );
        }
    }

    pub(super) unsafe fn bind_material(&mut self, pass: &MaterialPass) {
        unsafe {
            let material = pass.material;
            let bindings = pass.bindings();
            if self.a.bound_material == (material, bindings)
                && handles_are_stamped(self.h, material, bindings)
            {
                return;
            }
            let instanced = read::<usize>(material + 0x30) != 0;
            let sink = self.h.sink();
            if let Some(sink) = sink {
                sink.material_bound(if instanced { material as u64 } else { 0 });
            }
            if instanced {
                self.h.bind_material_params(material, self.ctx, bindings);
                if let Some(sink) = sink {
                    sink.material_settled(material);
                }
                self.add(Stat::material_stamps, stamps(bindings));
            } else {
                if read::<u8>(bindings + 1) != 0 {
                    self.bind_texture_indices(pass);
                }
                self.bind_parameters(pass, bindings + 2);
            }
            self.a.bound_material = (material, bindings);
        }
    }

    unsafe fn bind_texture_indices(&self, pass: &MaterialPass) {
        unsafe {
            let effect = pass.effect();
            let words = usize::from(read::<u8>(effect + 0xcfd));
            let code: u16 = read(self.h.image(rva::TEXTURE_INDICES_CODE));
            if words == 0 || code == 0 {
                return;
            }
            let layout: usize = read(effect);
            let places: usize = read(layout + 8);
            let textures: usize = read(pass.material + 0x10);
            let slots: usize = read(self.h.image(rva::TEXTURE_SLOTS));
            let base: u64 = read(self.h.image(rva::TEXTURE_INDEX_BASE));
            let mut indices = [0u32; u8::MAX as usize];
            let used = &mut indices[..words];
            for i in 0..read::<u8>(layout + 1) {
                let view = texture(textures, i, slots) as usize;
                let place = usize::from(read::<u8>(places + usize::from(i)));
                if view != 0 && place < words {
                    used[place] = (read::<u64>(view + 0x18).wrapping_sub(base) >> 5) as u32;
                }
            }
            self.bind_constants(code, used.as_ptr() as usize, size_of_val(used) as u16);
        }
    }

    unsafe fn bind_parameters(&self, pass: &MaterialPass, mut at: usize) {
        unsafe {
            let material = pass.material;
            let layout: usize = read(pass.effect());
            let textures: usize = read(material + 0x10);
            let codes: usize = read(layout + 0x30);
            let slots: usize = read(self.h.image(rva::TEXTURE_SLOTS));
            for i in 0..usize::from(read::<u8>(at)) {
                let index: u8 = read(at + 1 + i);
                let value = texture(textures, index, slots);
                self.bind_slot(read(codes + 2 * usize::from(index)), value);
            }
            at += 1 + usize::from(read::<u8>(at));
            let sizes: usize = read(layout + 0x18);
            let codes: usize = read(layout + 0x28);
            for i in 0..usize::from(read::<u8>(at)) {
                let index = usize::from(read::<u8>(at + 1 + i));
                let size: u16 = read(sizes + 2 * index);
                let code: u16 = read(codes + 2 * index);
                if size != 0 && code != 0 {
                    let source = read(read::<usize>(material + 8) + 8 * index);
                    self.bind_constants(code, source, size);
                }
            }
        }
    }

    unsafe fn bind_constants(&self, code: u16, source: usize, size: u16) {
        unsafe {
            let memory = self.h.upload_constants(self.ctx, code, source, size);
            let slot = usize::from(code >> 2);
            self.h.hold_constants(self.ctx, slot, memory);
            write(self.ctx + ctx_state::CONSTANT_SIZES + 2 * slot, 0u16);
        }
    }

    pub(super) unsafe fn root_view(&self, geometry: usize) -> u64 {
        unsafe {
            let buffer: usize = read(geometry + 8);
            read(buffer + BUFFER_VIEW)
        }
    }

    pub(super) unsafe fn bind_geometry(&self, geometry: usize) {
        unsafe {
            let meshlets: usize = read(read::<usize>(geometry + 0x40));
            let code: u16 = read(self.h.image(rva::GEOMETRY_CODE));
            self.bind_slot(code, read(meshlets + 0x28));
        }
    }

    pub(super) unsafe fn instanced_draw(
        &mut self,
        pass: &MaterialPass,
        geometry: usize,
        params: &InstancedParams,
        (adjacent, plain): (bool, u8),
        lods: u64,
    ) {
        unsafe {
            if read::<usize>(geometry + 8) == 0 {
                return;
            }
            let topology = if adjacent { 0x23 } else { 4 };
            let inputs = pass.inputs(self.ctx, Some(topology));
            let plan = plan_instanced(self.h, inputs.program, geometry, params, plain);
            let (leaf, word) = match plan {
                InstancedPlan::Nothing => {
                    self.add(Stat::draws_nothing, 1);
                    return;
                }
                InstancedPlan::Refused(reason) => {
                    if self.dry {
                        self.a.observer.lose_track();
                    } else {
                        self.refuse(reason, 1);
                    }
                    return;
                }
                InstancedPlan::Direct { groups } => (direct_leaf(groups), 0),
                InstancedPlan::Indirect { word, arguments } => (heap_leaf(arguments), word),
            };
            let draw = Draw {
                inputs,
                leaf,
                view: self.root_view(geometry),
                word,
                word_index: pass.word_index(),
            };
            if self.dry {
                self.a.observer.expect(&draw);
                return;
            }
            self.bind_material(pass);
            self.bind_visibility(params, lods);
            self.bind_geometry(geometry);
            self.hold(&draw);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CullShape {
    pub mode: u32,
    pub descriptor: u32,
    pub extended: u32,
    pub meshlets: u32,
    pub row: [[u32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct StaticDraw {
    pub draw: Draw,
    pub pass: MaterialPass,
    pub geometry: usize,
    pub index: u32,
    pub passes: Passes,
    pub culled: bool,
    pub cull: CullShape,
}

impl CullShape {
    pub(super) const fn groups(&self) -> u32 {
        self.meshlets.div_ceil(MESHLETS_PER_ENTRY)
    }

    pub(super) const fn entry(&self, group: u32, at: &CullCursor) -> [u32; 6] {
        [
            self.mode << 24 | self.descriptor,
            at.row & 0xff_ffff,
            self.extended,
            group * MESHLETS_PER_ENTRY,
            (at.count << 20) & 0x3ff0_0000 | at.total & 0xf_ffff,
            0,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CullCursor {
    pub bank: usize,
    pub bank_index: u32,
    pub ring: u64,
    pub first: u32,
    pub row: u32,
    pub count: u32,
    pub total: u32,
}

impl CullCursor {
    pub(super) unsafe fn read<H: Host>(h: H, tls: usize) -> Self {
        unsafe {
            let ring = read::<u32>(tls + tls_field::RING);
            let parity = (!ring & 1) as usize;
            let bank = tls + tls_field::BANKS + 32 * parity;
            let bank_view: usize = read(h.image(rva::CULL_BANKS) + 8 * parity);
            let current = ring.wrapping_add(2) % 3;
            Self {
                bank,
                bank_index: descriptor_index(h, bank_view),
                ring: read(h.image(rva::ARGUMENT_RINGS) + 8 * current as usize),
                first: read(tls + tls_field::CULL_NEXT),
                row: read(tls + tls_field::TRANSFORM_NEXT),
                count: read(bank + 0x10),
                total: read(bank + 0x14),
            }
        }
    }

    pub(super) const fn draw(&self) -> (LeafCall, u32) {
        let leaf = LeafCall {
            kind: MeshEmitKind::Indirect32BSlot,
            amount: self.count << 5,
            target: self.ring,
        };
        (
            leaf,
            root_word(self.bank_index | (self.total & !15) << 6, 0),
        )
    }

    pub(super) const fn step(&mut self, cull: &CullShape) {
        self.first += cull.groups();
        self.row += 1;
        self.count += 1;
        self.total = (self.total + cull.meshlets + 15) & !15;
    }

    unsafe fn store(&self, tls: usize) {
        unsafe {
            write(tls + tls_field::CULL_NEXT, self.first);
            write(tls + tls_field::TRANSFORM_NEXT, self.row);
            write(self.bank + 0x10, self.count);
            write(self.bank + 0x14, self.total);
        }
    }
}

pub(super) unsafe fn view_address(object: usize) -> u64 {
    unsafe { read(read::<usize>(object + 0x28) + 0x18) }
}

pub(super) unsafe fn descriptor_index<H: Host>(h: H, object: usize) -> u32 {
    unsafe {
        let base: u64 = read(h.image(rva::DESCRIPTOR_BASE));
        (view_address(object).wrapping_sub(base) >> 5) as u32
    }
}

pub(super) unsafe fn transform_row(tls: usize, material: usize) -> [[u32; 4]; 3] {
    unsafe {
        let source: usize = read(tls + tls_field::TRANSFORM);
        let origin: [f32; 4] = read(source + 0xf0);
        let other: usize = read(tls + tls_field::OTHER_TRANSFORM);
        let owned = other != 0 && read::<i8>(material + 0x39) < 0;
        let mut rows: [[u32; 4]; 3] = read(if owned { other } else { source });
        let position: [f32; 4] = read(source + 0x30);
        for (axis, row) in rows.iter_mut().enumerate() {
            let translation = if owned {
                f32::from_bits(row[3])
            } else {
                position[axis]
            };
            row[3] = (translation - origin[axis]).to_bits();
        }
        rows
    }
}

impl<H: Host> Worker<'_, H> {
    pub(super) unsafe fn place_static(&mut self, index: usize) -> Option<(LeafCall, u32)> {
        unsafe {
            let tls = self.tls;
            let found = &self.a.statics[index];
            if !found.culled {
                return None;
            }
            let cull = found.cull;
            let mut cursor = CullCursor::read(self.h, tls);
            let rows: usize = read(tls + tls_field::TRANSFORM_ROWS);
            write(rows + TRANSFORM_ROW_SIZE * cursor.row as usize, cull.row);
            let entries: usize = read(tls + tls_field::CULL_ENTRIES);
            for group in 0..cull.groups() {
                let at = entries + CULL_ENTRY_SIZE * (cursor.first + group) as usize;
                write(at, cull.entry(group, &cursor));
            }
            let drawn = cursor.draw();
            cursor.step(&cull);
            cursor.store(tls);
            Some(drawn)
        }
    }
}
