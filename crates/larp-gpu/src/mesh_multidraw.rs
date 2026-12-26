//! D3D12 mesh dispatch batches for an order-safe producer fence.

use std::mem::size_of;

use anyhow::{Result, ensure};
use windows::Win32::Graphics::Direct3D12::*;

const DISPATCH_BYTES: u32 = 12;
const SLOT16: u32 = 16;
const SLOT32: u32 = 32;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshBatchItem {
    pub pipeline_key: u64,
    pub sequence: u32,
    /// Bits 0..1 select direct groups, 32-byte indirect slots, or 16-byte indirect slots.
    pub flags: u32,
    pub arg_offset_or_groups_x: u32,
    pub groups_y_or_stride: u16,
    pub groups_z_or_ring: u16,
    pub arg_buffer_gpu_va: u64,
    pub draw_view_gpu_va: u64,
    pub table_compat_key: u64,
}

const _: () = assert!(size_of::<MeshBatchItem>() == 64);

impl MeshBatchItem {
    fn kind(&self) -> u32 {
        self.flags & 3
    }

    fn offset(&self) -> u64 {
        self.arg_offset_or_groups_x.into()
    }

    fn ring(&self) -> usize {
        self.groups_z_or_ring.into()
    }

    fn indirect_stride(&self) -> Option<u32> {
        match self.kind() {
            1 => Some(SLOT32),
            2 => Some(SLOT16),
            _ => None,
        }
    }

    fn groups(&self) -> [u32; 3] {
        [
            self.arg_offset_or_groups_x,
            self.groups_y_or_stride.into(),
            self.groups_z_or_ring.into(),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootParameter {
    Constants(u32),
    Cbv,
    Srv,
    Uav,
    DescriptorTable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootArgument {
    Constants {
        index: u32,
        offset: u32,
        count: u32,
    },
    Cbv(u32),
    Srv(u32),
    Uav(u32),
    DescriptorTable(u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct DirtyRootMask(u64);

impl DirtyRootMask {
    pub fn slots(self) -> impl Iterator<Item = u32> {
        let mut bits = self.0;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let index = bits.trailing_zeros();
            bits &= bits - 1;
            Some(index)
        })
    }

    fn contains(self, index: u32) -> bool {
        self.0 & (1 << index) != 0
    }
}

pub struct SignaturePlan {
    stride: u32,
    dirty: DirtyRootMask,
    arguments: Vec<D3D12_INDIRECT_ARGUMENT_DESC>,
}

impl SignaturePlan {
    pub fn byte_stride(&self) -> u32 {
        self.stride
    }

    pub fn dirty_roots(&self) -> DirtyRootMask {
        self.dirty
    }

    /// Validates the packed root prefix and appends DispatchMesh.
    /// Adjacent writes to one constant parameter share one native descriptor.
    pub fn dispatch_mesh(
        parameters: &[RootParameter],
        roots: &[RootArgument],
        stride: u32,
    ) -> Result<Self> {
        let mut arguments: Vec<D3D12_INDIRECT_ARGUMENT_DESC> = Vec::with_capacity(roots.len() + 1);
        let mut previous: Option<(u32, Option<u32>)> = None;
        let mut dirty = DirtyRootMask::default();
        let mut at = 0;
        let mut alignment = 4;
        for &root in roots {
            let (index, constants) = match root {
                RootArgument::Constants {
                    index,
                    offset,
                    count,
                } => (index, Some((offset, count))),
                RootArgument::Cbv(index) | RootArgument::Srv(index) | RootArgument::Uav(index) => {
                    (index, None)
                }
                RootArgument::DescriptorTable(_) => {
                    anyhow::bail!("descriptor tables cannot be indirect arguments")
                }
            };
            ensure!(index < 64, "invalid root parameter index {index}");
            let parameter = parameters.get(index as usize);
            if let Some((offset, count)) = constants {
                let end = offset.checked_add(count).filter(|_| count > 0);
                ensure!(
                    matches!((end, parameter), (Some(end), Some(RootParameter::Constants(limit))) if end <= *limit && *limit <= 64),
                    "invalid root constant range for parameter {index}"
                );
            }
            let packed = match root {
                RootArgument::Constants { offset, count, .. } => Some((offset, count)),
                _ => None,
            };
            let mut merge = false;
            if let Some((last, last_end)) = previous {
                let after = last_end
                    .zip(packed)
                    .is_some_and(|(end, (offset, _))| end <= offset);
                ensure!(
                    last < index || (last == index && after),
                    "indirect root arguments must ascend without overlap"
                );
                merge = last == index && last_end == packed.map(|(offset, _)| offset);
            }
            previous = Some((index, packed.map(|(offset, count)| offset + count)));
            dirty.0 |= 1 << index;
            let (ty, anonymous) = match root {
                RootArgument::Constants { offset, count, .. } => {
                    at += count * 4;
                    if merge {
                        unsafe {
                            arguments
                                .last_mut()
                                .unwrap()
                                .Anonymous
                                .Constant
                                .Num32BitValuesToSet += count
                        };
                        continue;
                    }
                    (
                        D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                        D3D12_INDIRECT_ARGUMENT_DESC_0 {
                            Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                                RootParameterIndex: index,
                                DestOffsetIn32BitValues: offset,
                                Num32BitValuesToSet: count,
                            },
                        },
                    )
                }
                RootArgument::Cbv(_) | RootArgument::Srv(_) | RootArgument::Uav(_) => {
                    ensure!(
                        at % 8 == 0,
                        "root view for parameter {index} is not 8-byte aligned in the record"
                    );
                    at += 8;
                    alignment = 8;
                    let (kind, ty, anonymous) = match root {
                        RootArgument::Cbv(_) => (
                            RootParameter::Cbv,
                            D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
                            D3D12_INDIRECT_ARGUMENT_DESC_0 {
                                ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 {
                                    RootParameterIndex: index,
                                },
                            },
                        ),
                        RootArgument::Srv(_) => (
                            RootParameter::Srv,
                            D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
                            D3D12_INDIRECT_ARGUMENT_DESC_0 {
                                ShaderResourceView: D3D12_INDIRECT_ARGUMENT_DESC_0_3 {
                                    RootParameterIndex: index,
                                },
                            },
                        ),
                        _ => (
                            RootParameter::Uav,
                            D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
                            D3D12_INDIRECT_ARGUMENT_DESC_0 {
                                UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 {
                                    RootParameterIndex: index,
                                },
                            },
                        ),
                    };
                    ensure!(
                        parameter == Some(&kind),
                        "wrong root parameter type for index {index}"
                    );
                    (ty, anonymous)
                }
                RootArgument::DescriptorTable(_) => unreachable!(),
            };
            ensure!(
                at <= 64 * 4,
                "indirect root arguments exceed the D3D12 root budget"
            );
            arguments.push(D3D12_INDIRECT_ARGUMENT_DESC {
                Type: ty,
                Anonymous: anonymous,
            });
        }
        let size = at + DISPATCH_BYTES;
        ensure!(
            stride >= size && stride % alignment == 0,
            "invalid indirect byte stride {stride} for {size} bytes and {alignment}-byte alignment"
        );
        arguments.push(D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            ..Default::default()
        });
        Ok(Self {
            stride,
            dirty,
            arguments,
        })
    }

    pub fn create(
        &self,
        device: &ID3D12Device,
        root: Option<&ID3D12RootSignature>,
    ) -> Result<ID3D12CommandSignature> {
        ensure!(
            root.is_some() == (self.dirty.0 != 0),
            "indirect root signature presence does not match the plan"
        );
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: self.stride,
            NumArgumentDescs: self.arguments.len() as u32,
            pArgumentDescs: self.arguments.as_ptr(),
            NodeMask: 0,
        };
        let mut signature = None;
        // The validated descriptor slice lives through the synchronous call.
        unsafe { device.CreateCommandSignature(&desc, root, &mut signature)? };
        signature.ok_or_else(|| anyhow::anyhow!("no mesh command signature returned"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootViewKind {
    Cbv,
    Srv,
}

impl RootViewKind {
    fn alignment(self) -> u64 {
        match self {
            Self::Cbv => D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT.into(),
            Self::Srv => 4,
        }
    }
}

/// The root view that MeshBatchItem::draw_view_gpu_va supplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshRootView {
    pub index: u32,
    pub kind: RootViewKind,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshRootLayout {
    pub draw_view: Option<MeshRootView>,
}

impl MeshRootLayout {
    fn views_match(&self, a: &MeshBatchItem, b: &MeshBatchItem) -> bool {
        self.draw_view.is_none() || a.draw_view_gpu_va == b.draw_view_gpu_va
    }
}

#[derive(Clone, Copy)]
struct PackedLayout {
    stride: u32,
    has_view: bool,
}

impl PackedLayout {
    fn new(view: Option<MeshRootView>) -> (Self, Option<RootArgument>) {
        let root = view.map(|MeshRootView { index, kind }| match kind {
            RootViewKind::Cbv => RootArgument::Cbv(index),
            RootViewKind::Srv => RootArgument::Srv(index),
        });
        let stride = if root.is_some() { (8 + DISPATCH_BYTES).next_multiple_of(8) } else { DISPATCH_BYTES };
        (Self { stride, has_view: root.is_some() }, root)
    }

    fn pack(self, items: &[MeshBatchItem], bytes: &mut [u8]) {
        let stride = self.stride as usize;
        debug_assert_eq!(bytes.len(), items.len() * stride);
        for (item, record) in items.iter().zip(bytes.chunks_exact_mut(stride)) {
            let dispatch_at = if self.has_view {
                record[..8].copy_from_slice(&item.draw_view_gpu_va.to_le_bytes());
                8
            } else {
                0
            };
            let end = dispatch_at + DISPATCH_BYTES as usize;
            write_dwords(&mut record[dispatch_at..end], &item.groups());
            record[end..].fill(0);
        }
    }
}

fn write_dwords(bytes: &mut [u8], dwords: &[u32]) {
    for (out, value) in bytes.chunks_exact_mut(4).zip(dwords) {
        out.copy_from_slice(&value.to_le_bytes());
    }
}

struct PackedSignature {
    layout: PackedLayout,
    signature: ID3D12CommandSignature,
    dirty: DirtyRootMask,
}

/// The signatures for one graphics root signature and record layout.
pub struct MeshRootSignatures {
    layout: MeshRootLayout,
    packed: PackedSignature,
    packed_views: Option<PackedSignature>,
}

impl MeshRootSignatures {
    pub fn layout(&self) -> MeshRootLayout {
        self.layout
    }
}

/// Build on the device initialization path, then share by immutable reference.
pub struct MeshSignatureCache {
    single: ID3D12CommandSignature,
    stride16: ID3D12CommandSignature,
    stride32: ID3D12CommandSignature,
}

impl MeshSignatureCache {
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let dispatch =
            |stride| SignaturePlan::dispatch_mesh(&[], &[], stride)?.create(device, None);
        Ok(Self {
            single: dispatch(DISPATCH_BYTES)?,
            stride16: dispatch(SLOT16)?,
            stride32: dispatch(SLOT32)?,
        })
    }

    /// Creates every signature the layout can use. Resolve once per pipeline, not per draw.
    pub fn register_root(
        &self,
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        parameters: &[RootParameter],
        layout: MeshRootLayout,
    ) -> Result<MeshRootSignatures> {
        let (packed, _) = PackedLayout::new(None);
        let packed = PackedSignature {
            layout: packed,
            signature: self.single.clone(),
            dirty: DirtyRootMask::default(),
        };
        let packed_views = match PackedLayout::new(layout.draw_view) {
            (packed, Some(argument)) => {
                let plan = SignaturePlan::dispatch_mesh(parameters, &[argument], packed.stride)?;
                Some(PackedSignature {
                    layout: packed,
                    signature: plan.create(device, Some(root))?,
                    dirty: plan.dirty,
                })
            }
            _ => None,
        };
        Ok(MeshRootSignatures {
            layout,
            packed,
            packed_views,
        })
    }

    pub(crate) fn takes(item: &MeshBatchItem, rings: MeshArgumentRings<'_>) -> bool {
        item.kind() == 0 || rings.hold(item)
    }

    pub unsafe fn dispatch_one(
        &self,
        list: &ID3D12GraphicsCommandList7,
        item: &MeshBatchItem,
        rings: MeshArgumentRings<'_>,
    ) -> Result<()> {
        ensure!(Self::takes(item, rings), "invalid mesh indirect ring, offset or stride");
        #[cfg(test)]
        crate::draw::note_root_event(|| crate::draw::RootEvent::Mesh);
        match item.indirect_stride().zip(rings.get(item)) {
            Some((stride, ring)) => unsafe {
                list.ExecuteIndirect(self.slots(stride), 1, ring.resource, ring.offset + item.offset(), None, 0);
            },
            None => {
                let [x, y, z] = item.groups();
                unsafe { list.DispatchMesh(x, y, z) };
            }
        }
        Ok(())
    }

    fn slots(&self, stride: u32) -> &ID3D12CommandSignature {
        if stride == SLOT32 { &self.stride32 } else { &self.stride16 }
    }
}

/// Adjacent producer buckets in one fence, preserving their supplied order.
pub fn pipeline_buckets(items: &[MeshBatchItem]) -> impl Iterator<Item = &[MeshBatchItem]> {
    items.chunk_by(|a, b| a.pipeline_key == b.pipeline_key)
}

fn table_runs(items: &[MeshBatchItem]) -> impl Iterator<Item = &[MeshBatchItem]> {
    items.chunk_by(|a, b| a.table_compat_key == b.table_compat_key)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Run {
    Indirect(u32),
    Packed { views: bool },
    Direct,
}

pub(crate) const MIN_PACKED: usize = 3;
pub(crate) const ARGUMENT_ALIGNMENT: u32 = 4;

fn next_run(items: &[MeshBatchItem], layout: MeshRootLayout) -> (usize, Run) {
    let first = &items[0];
    let Some(stride) = first.indirect_stride() else {
        let direct = items.iter().take_while(|item| item.kind() == 0);
        let count = direct.clone().count();
        if count < MIN_PACKED {
            return (1, Run::Direct);
        }
        let views = direct.clone().any(|item| !layout.views_match(item, first));
        return (count, Run::Packed { views });
    };
    let count = items
        .iter()
        .zip(0u32..)
        .take_while(|&(item, i)| {
            item.kind() == first.kind()
                && item.arg_buffer_gpu_va == first.arg_buffer_gpu_va
                && item.ring() == first.ring()
                && item.offset() == first.offset() + u64::from(stride) * u64::from(i)
                && layout.views_match(item, first)
        })
        .count();
    (count, Run::Indirect(stride))
}

fn argument_fits(len: u64, offset: u64, count: usize, stride: u32) -> bool {
    count != 0 && (count as u64 - 1).checked_mul(u64::from(stride))
        .and_then(|last| offset.checked_add(last))
        .and_then(|last| last.checked_add(u64::from(DISPATCH_BYTES)))
        .is_some_and(|end| end <= len)
}

/// A ring region indexed directly by the record's ring field.
pub struct MeshArgumentBuffer<'a> {
    resource: &'a ID3D12Resource,
    gpu_va: u64,
    offset: u64,
    len: u64,
}

impl<'a> MeshArgumentBuffer<'a> {
    pub fn new(resource: &'a ID3D12Resource, offset: u64, len: u64) -> Result<Self> {
        let desc = unsafe { resource.GetDesc() };
        ensure!(
            desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                && offset % u64::from(ARGUMENT_ALIGNMENT) == 0
                && offset <= desc.Width
                && len <= desc.Width - offset,
            "invalid mesh argument buffer range"
        );
        let base = unsafe { resource.GetGPUVirtualAddress() };
        ensure!(
            base != 0 && base.checked_add(desc.Width).is_some(),
            "invalid mesh argument buffer address"
        );
        Ok(Self {
            resource,
            gpu_va: base + offset,
            offset,
            len,
        })
    }

    pub fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    fn fits(&self, offset: u64, count: usize, stride: u32) -> bool {
        argument_fits(self.len, offset, count, stride)
    }
}

/// The two culling families can reuse ring indices within the same bucket.
#[derive(Clone, Copy, Default)]
pub struct MeshArgumentRings<'a> {
    pub slots32: &'a [Option<MeshArgumentBuffer<'a>>],
    pub slots16: &'a [Option<MeshArgumentBuffer<'a>>],
}

impl<'a> MeshArgumentRings<'a> {
    fn get(self, item: &MeshBatchItem) -> Option<&'a MeshArgumentBuffer<'a>> {
        let family = match item.kind() {
            1 => self.slots32,
            2 => self.slots16,
            _ => return None,
        };
        family.get(item.ring())?.as_ref()
    }

    pub(crate) fn hold(self, item: &MeshBatchItem) -> bool {
        item.indirect_stride() == Some(item.groups_y_or_stride.into())
            && item.arg_offset_or_groups_x.is_multiple_of(ARGUMENT_ALIGNMENT)
            && self.get(item).is_some_and(|ring| {
                ring.gpu_va == item.arg_buffer_gpu_va && ring.fits(item.offset(), 1, DISPATCH_BYTES)
            })
    }
}

/// A write-only window in the caller's persistently mapped ReBAR upload ring.
/// It advances monotonically across buckets recorded against this page.
pub struct MeshUploadPage<'a> {
    resource: &'a ID3D12Resource,
    offset: u64,
    bytes: &'a mut [u8],
    used: usize,
}

impl<'a> MeshUploadPage<'a> {
    /// # Safety
    /// The slice is the exclusive, mapped CPU view of this exact buffer
    /// range. The caller owns fence retirement and keeps the range and
    /// resource live until all recorded commands complete.
    pub unsafe fn from_mapped(
        resource: &'a ID3D12Resource,
        offset: u64,
        bytes: &'a mut [u8],
    ) -> Result<Self> {
        let desc = unsafe { resource.GetDesc() };
        ensure!(
            desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                && offset % 64 == 0
                && (bytes.as_ptr() as usize) % 64 == 0
                && offset <= desc.Width
                && bytes.len() as u64 <= desc.Width - offset,
            "invalid mesh upload page range"
        );
        Ok(Self {
            resource,
            offset,
            bytes,
            used: 0,
        })
    }

    fn pack(&mut self, layout: PackedLayout, items: &[MeshBatchItem]) -> Option<u64> {
        let start = self.used.checked_next_multiple_of(64)?;
        let end = start.checked_add(items.len().checked_mul(layout.stride as usize)?)?;
        layout.pack(items, self.bytes.get_mut(start..end)?);
        self.used = end;
        // Publish write-combined data before the recording thread can submit it.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_sfence()
        };
        Some(self.offset + start as u64)
    }
}

pub trait MeshBatchBindings {
    /// Bind the compatible graphics descriptor tables for a sub-run.
    fn bind_tables(&mut self, list: &ID3D12GraphicsCommandList7, key: u64);
    /// Invalidate the named graphics root parameters in the command-list tracker.
    fn dirty_roots(&mut self, mask: DirtyRootMask);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshEmission {
    pub dispatch_only: u32,
    pub layout_a: u32,
    pub sequential: u32,
}

#[derive(Default)]
struct InheritedRoots {
    view: Option<u64>,
    explicitly_written: DirtyRootMask,
}

impl MeshRootView {
    unsafe fn record(self, list: &ID3D12GraphicsCommandList7, address: u64) {
        unsafe {
            match self.kind {
                RootViewKind::Cbv => list.SetGraphicsRootConstantBufferView(self.index, address),
                RootViewKind::Srv => list.SetGraphicsRootShaderResourceView(self.index, address),
            }
        }
    }
}

impl InheritedRoots {
    fn bind(
        &mut self,
        layout: MeshRootLayout,
        address: u64,
        omit: DirtyRootMask,
        set: impl FnOnce(MeshRootView, u64),
    ) {
        if let Some(view) = layout.draw_view
            && !omit.contains(view.index)
            && self.view != Some(address)
        {
            set(view, address);
            self.view = Some(address);
            self.explicitly_written.0 |= 1 << view.index;
        }
    }

    fn execute_indirect(
        &mut self,
        layout: MeshRootLayout,
        mask: DirtyRootMask,
        execute: impl FnOnce(),
        dirty: impl FnOnce(DirtyRootMask),
    ) {
        execute();
        if mask.0 == 0 {
            return;
        }
        dirty(mask);
        if layout
            .draw_view
            .is_some_and(|view| mask.contains(view.index))
        {
            self.view = None;
        }
        self.explicitly_written.0 &= !mask.0;
    }
}

struct IndirectRun<'a> {
    signature: &'a ID3D12CommandSignature,
    buffer: &'a ID3D12Resource,
    offset: u64,
    dirty: DirtyRootMask,
}

impl MeshSignatureCache {
    /// Emit a single pipeline bucket. Runs that no signature or upload space
    /// can carry are dispatched one at a time.
    ///
    /// # Safety
    /// The open direct list must have the bucket's pipeline, the graphics root
    /// signature the roots were registered with, heaps and fixed graphics roots
    /// bound, and every pending barrier recorded. Resources must remain alive
    /// through execution. The table callback may only set tables. Indirect
    /// rings must have completed culling, be ready for indirect reads and
    /// retain their contents until execution. Draw view addresses must be valid
    /// for their shaders. The caller must invalidate its graphics-root tracker
    /// whenever dirty_roots is called, and count the list as holding work.
    pub unsafe fn emit_bucket(
        &self,
        list: &ID3D12GraphicsCommandList7,
        roots: &MeshRootSignatures,
        items: &[MeshBatchItem],
        rings: MeshArgumentRings<'_>,
        mut upload: Option<&mut MeshUploadPage<'_>>,
        bindings: &mut impl MeshBatchBindings,
    ) -> Result<MeshEmission> {
        let mut stats = MeshEmission::default();
        let Some(first) = items.first() else {
            return Ok(stats);
        };
        let layout = roots.layout;
        ensure!(
            u32::try_from(items.len()).is_ok(),
            "mesh bucket is too large"
        );
        for item in items {
            ensure!(
                item.pipeline_key == first.pipeline_key,
                "mixed pipeline keys in a mesh bucket"
            );
            ensure!(
                layout
                    .draw_view
                    .is_none_or(|view| item.draw_view_gpu_va % view.kind.alignment() == 0),
                "unaligned mesh root view"
            );
            ensure!(Self::takes(item, rings), "invalid mesh indirect ring, offset or stride");
        }
        let mut inherited = InheritedRoots::default();
        let none = DirtyRootMask::default();
        for table in table_runs(items) {
            bindings.bind_tables(list, table[0].table_compat_key);
            let mut pending = table;
            while let Some(first) = pending.first() {
                let ring = rings.get(first);
                let (count, kind) = next_run(pending, layout);
                let (run, rest) = pending.split_at(count);
                pending = rest;
                let indirect = match kind {
                    Run::Indirect(stride) => {
                        ring.filter(|ring| ring.fits(first.offset(), count, stride)).map(|ring| {
                            stats.dispatch_only += 1;
                            IndirectRun {
                                signature: self.slots(stride),
                                buffer: ring.resource,
                                offset: ring.offset + first.offset(),
                                dirty: none,
                            }
                        })
                    }
                    Run::Packed { views } => {
                        let packed = roots.packed_views.as_ref().filter(|_| views).unwrap_or(&roots.packed);
                        upload.as_deref_mut().and_then(|page| {
                            let offset = page.pack(packed.layout, run)?;
                            stats.layout_a += 1;
                            Some(IndirectRun {
                                signature: &packed.signature,
                                buffer: page.resource,
                                offset,
                                dirty: packed.dirty,
                            })
                        })
                    }
                    Run::Direct => None,
                };
                if let Some(call) = indirect {
                    inherited.bind(layout, first.draw_view_gpu_va, call.dirty, |view, address| unsafe {
                        view.record(list, address);
                    });
                    inherited.execute_indirect(
                        layout,
                        call.dirty,
                        || unsafe {
                            list.ExecuteIndirect(
                                call.signature,
                                count as u32,
                                call.buffer,
                                call.offset,
                                None,
                                0,
                            )
                        },
                        |mask| bindings.dirty_roots(mask),
                    );
                    continue;
                }
                ensure!(ring.is_none(), "missing validated mesh argument span");
                for item in run {
                    inherited.bind(layout, item.draw_view_gpu_va, none, |view, address| unsafe {
                        view.record(list, address);
                    });
                    unsafe { self.dispatch_one(list, item, rings)? };
                    stats.sequential += 1;
                }
            }
        }
        if inherited.explicitly_written.0 != 0 {
            bindings.dirty_roots(inherited.explicitly_written);
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMETERS: &[RootParameter] = &[
        RootParameter::Cbv,
        RootParameter::Cbv,
        RootParameter::DescriptorTable,
        RootParameter::Cbv,
        RootParameter::Constants(12),
        RootParameter::Srv,
        RootParameter::Uav,
    ];

    const LAYOUT: MeshRootLayout = MeshRootLayout {
        draw_view: Some(MeshRootView {
            index: 3,
            kind: RootViewKind::Cbv,
        }),
    };

    const CBV: RootArgument = RootArgument::Cbv(3);
    const CONSTANTS: RootArgument = RootArgument::Constants {
        index: 4,
        offset: 7,
        count: 4,
    };

    fn direct() -> MeshBatchItem {
        MeshBatchItem {
            pipeline_key: 10,
            sequence: 0,
            flags: 0,
            arg_offset_or_groups_x: 2,
            groups_y_or_stride: 3,
            groups_z_or_ring: 5,
            arg_buffer_gpu_va: 0,
            draw_view_gpu_va: 0x12_3456_789a_bc00,
            table_compat_key: 20,
        }
    }

    fn indirect(stride: u32, slot: u32) -> MeshBatchItem {
        MeshBatchItem {
            flags: if stride == SLOT32 { 1 } else { 2 },
            arg_offset_or_groups_x: stride * slot,
            groups_y_or_stride: stride as u16,
            groups_z_or_ring: 1,
            arg_buffer_gpu_va: 0x10_0000,
            ..direct()
        }
    }

    #[test]
    fn mesh_multidraw_exact_argument_span_includes_the_last_dispatch() {
        for stride in [16, 32] {
            for count in [1, 2, 9] {
                let end = 32 + (count as u64 - 1) * u64::from(stride) + 12;
                assert!(argument_fits(end, 32, count, stride));
                assert!(!argument_fits(end - 1, 32, count, stride));
            }
        }
        assert!(!argument_fits(32, 0, 0, 16));
        assert!(!argument_fits(u64::MAX, u64::MAX - 8, 1, 16));
        assert!(!argument_fits(u64::MAX, 0, usize::MAX, 32));
    }

    #[test]
    fn mesh_multidraw_record_matches_producer_abi() {
        assert_eq!(size_of::<MeshBatchItem>(), 64);
        assert_eq!(std::mem::align_of::<MeshBatchItem>(), 64);
        assert_eq!(std::mem::offset_of!(MeshBatchItem, pipeline_key), 0);
        assert_eq!(std::mem::offset_of!(MeshBatchItem, sequence), 8);
        assert_eq!(std::mem::offset_of!(MeshBatchItem, flags), 12);
        assert_eq!(
            std::mem::offset_of!(MeshBatchItem, arg_offset_or_groups_x),
            16
        );
        assert_eq!(std::mem::offset_of!(MeshBatchItem, groups_y_or_stride), 20);
        assert_eq!(std::mem::offset_of!(MeshBatchItem, groups_z_or_ring), 22);
        assert_eq!(std::mem::offset_of!(MeshBatchItem, arg_buffer_gpu_va), 24);
        assert_eq!(std::mem::offset_of!(MeshBatchItem, draw_view_gpu_va), 32);
        assert_eq!(std::mem::offset_of!(MeshBatchItem, table_compat_key), 40);
    }

    #[test]
    fn mesh_multidraw_planner_accepts_ascending_roots_and_dispatch_last() {
        let plan = SignaturePlan::dispatch_mesh(
            PARAMETERS,
            &[CBV, CONSTANTS, RootArgument::Srv(5), RootArgument::Uav(6)],
            56,
        )
        .unwrap();
        assert_eq!(plan.byte_stride(), 56);
        assert_eq!(plan.dirty_roots().slots().collect::<Vec<_>>(), [3, 4, 5, 6]);
        assert_eq!(
            plan.arguments
                .iter()
                .map(|arg| arg.Type)
                .collect::<Vec<_>>(),
            [
                D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            ],
        );
        let constant = unsafe { plan.arguments[1].Anonymous.Constant };
        assert_eq!(
            (
                constant.RootParameterIndex,
                constant.DestOffsetIn32BitValues,
                constant.Num32BitValuesToSet
            ),
            (4, 7, 4)
        );
    }

    #[test]
    fn mesh_multidraw_planner_rejects_invalid_root_orders_and_types() {
        let const_at = |offset| RootArgument::Constants {
            index: 4,
            offset,
            count: 2,
        };
        for roots in [
            &[CONSTANTS, CBV][..],
            &[CBV, CBV],
            &[const_at(7), const_at(6)],
            &[const_at(7), const_at(8)],
            &[RootArgument::Cbv(2)],
            &[RootArgument::DescriptorTable(2)],
            &[const_at(11)],
            &[const_at(u32::MAX)],
        ] {
            assert!(
                SignaturePlan::dispatch_mesh(PARAMETERS, roots, 64).is_err(),
                "{roots:?}"
            );
        }
        let plan =
            SignaturePlan::dispatch_mesh(PARAMETERS, &[const_at(7), const_at(9)], 28).unwrap();
        assert_eq!(plan.arguments.len(), 2);
        assert_eq!(
            unsafe { plan.arguments[0].Anonymous.Constant.Num32BitValuesToSet },
            4
        );
    }

    #[test]
    fn mesh_multidraw_planner_validates_stride_and_root_presence() {
        assert!(SignaturePlan::dispatch_mesh(PARAMETERS, &[CBV, CONSTANTS], 36).is_err());
        assert!(SignaturePlan::dispatch_mesh(PARAMETERS, &[CBV, CONSTANTS], 32).is_err());
        assert!(SignaturePlan::dispatch_mesh(PARAMETERS, &[RootArgument::Srv(5)], 20).is_err());
        assert!(SignaturePlan::dispatch_mesh(PARAMETERS, &[CBV, CONSTANTS], 40).is_ok());
        assert!(SignaturePlan::dispatch_mesh(PARAMETERS, &[CONSTANTS], 28).is_ok());
        assert!(SignaturePlan::dispatch_mesh(PARAMETERS, &[CONSTANTS], 30).is_err());
        for stride in [12, 16, 32] {
            let plan = SignaturePlan::dispatch_mesh(&[], &[], stride).unwrap();
            assert_eq!(plan.arguments.len(), 1);
            assert!(plan.dirty_roots().slots().next().is_none());
        }
    }

    #[test]
    fn mesh_multidraw_splits_pipeline_then_table_then_argument_runs() {
        let mut items = [
            indirect(SLOT32, 0),
            indirect(SLOT32, 1),
            indirect(SLOT32, 2),
            indirect(SLOT16, 8),
            indirect(SLOT16, 9),
            direct(),
            direct(),
            direct(),
        ];
        items[2..7]
            .iter_mut()
            .for_each(|item| item.table_compat_key = 21);
        items[7].pipeline_key = 11;
        items[7].table_compat_key = 21;
        let buckets = pipeline_buckets(&items).collect::<Vec<_>>();
        assert_eq!(
            buckets
                .iter()
                .map(|bucket| bucket.len())
                .collect::<Vec<_>>(),
            [7, 1]
        );
        let tables = table_runs(buckets[0]).collect::<Vec<_>>();
        assert_eq!(
            tables.iter().map(|table| table.len()).collect::<Vec<_>>(),
            [2, 5]
        );
        assert_eq!(
            next_run(tables[0], LAYOUT),
            (2, Run::Indirect(SLOT32))
        );
        assert_eq!(next_run(tables[1], LAYOUT), (1, Run::Indirect(SLOT32)));
        assert_eq!(
            next_run(&tables[1][1..], LAYOUT),
            (2, Run::Indirect(SLOT16))
        );
        assert_eq!(
            next_run(&tables[1][3..], LAYOUT),
            (1, Run::Direct)
        );
        assert_eq!(next_run(buckets[1], LAYOUT), (1, Run::Direct));
        assert_eq!(pipeline_buckets(&[]).count(), 0);
    }

    #[test]
    fn mesh_multidraw_breaks_on_ring_buffer_slot_and_root_changes() {
        let a = indirect(SLOT32, 2);
        let mut b = indirect(SLOT32, 3);
        b.draw_view_gpu_va += 256;
        let c = indirect(SLOT32, 4);
        assert_eq!(next_run(&[a, b, c], LAYOUT), (1, Run::Indirect(SLOT32)));
        for b in [
            MeshBatchItem {
                groups_z_or_ring: 2,
                ..b
            },
            MeshBatchItem {
                arg_buffer_gpu_va: 0x20_0000,
                ..b
            },
            indirect(SLOT32, 5),
        ] {
            let b = MeshBatchItem {
                draw_view_gpu_va: a.draw_view_gpu_va,
                ..b
            };
            assert_eq!(next_run(&[a, b], LAYOUT), (1, Run::Indirect(SLOT32)));
        }
    }

    #[test]
    fn mesh_multidraw_packs_the_view_before_its_dispatch() {
        let a = direct();
        let b = MeshBatchItem {
            arg_offset_or_groups_x: 0,
            groups_y_or_stride: 1,
            groups_z_or_ring: 1,
            draw_view_gpu_va: 0x100,
            ..a
        };
        assert_eq!(next_run(&[a, b], LAYOUT), (1, Run::Direct));
        assert_eq!(next_run(&[a, b, a], LAYOUT), (3, Run::Packed { views: true }));
        assert_eq!(next_run(&[a, a, a], LAYOUT), (3, Run::Packed { views: false }));
        let (packed, root) = PackedLayout::new(LAYOUT.draw_view);
        assert_eq!((packed.stride, root), (24, Some(CBV)));
        assert!(SignaturePlan::dispatch_mesh(PARAMETERS, &[CBV], packed.stride).is_ok());
        let mut bytes = [0xff; 48];
        packed.pack(&[a, b], &mut bytes);
        assert_eq!(
            bytes,
            [
                0, 188, 154, 120, 86, 52, 18, 0, 2, 0, 0, 0, 3, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0,
                0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
            ]
        );
        let (packed, root) = PackedLayout::new(None);
        assert_eq!((packed.stride, root), (12, None));
        let mut bytes = [0xff; 24];
        packed.pack(&[a, b], &mut bytes);
        assert_eq!(bytes, [2, 0, 0, 0, 3, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    }

    #[test]
    fn mesh_multidraw_joins_consecutive_slots_at_both_strides() {
        for stride in [SLOT32, SLOT16] {
            let slots = [3, 4, 5, 6].map(|slot| indirect(stride, slot));
            assert_eq!(next_run(&slots, LAYOUT), (4, Run::Indirect(stride)));
            let mut gap = slots;
            gap[3].arg_offset_or_groups_x += stride;
            assert_eq!(next_run(&gap, LAYOUT), (3, Run::Indirect(stride)));
            let mut view = slots;
            view[1].draw_view_gpu_va += 256;
            assert_eq!(next_run(&view, LAYOUT), (1, Run::Indirect(stride)));
            assert_eq!(next_run(&view, MeshRootLayout::default()), (4, Run::Indirect(stride)));
        }
        assert_eq!(RootViewKind::Cbv.alignment(), 256);
        assert_eq!(RootViewKind::Srv.alignment(), 4);
    }

    #[test]
    fn mesh_multidraw_rebinds_dirty_roots_for_the_next_draw() {
        use std::cell::Cell;
        let dirty = SignaturePlan::dispatch_mesh(PARAMETERS, &[CBV], 24).unwrap().dirty_roots();
        let address = direct().draw_view_gpu_va;
        let mut roots = InheritedRoots::default();
        let clean = DirtyRootMask::default();
        let bind = |roots: &mut InheritedRoots, omit| {
            let mut set = None;
            roots.bind(LAYOUT, address, omit, |view, address| set = Some((view.index, address)));
            set
        };
        assert_eq!(bind(&mut roots, clean), Some((3, address)));
        assert_eq!(bind(&mut roots, clean), None);

        let executed = Cell::new(false);
        let mut tracker = [true; 7];
        assert_eq!(bind(&mut roots, dirty), None);
        roots.execute_indirect(
            LAYOUT,
            dirty,
            || executed.set(true),
            |mask| {
                assert!(executed.get());
                for index in mask.slots() {
                    tracker[index as usize] = false;
                }
            },
        );
        assert_eq!(tracker, [true, true, true, false, true, true, true]);
        assert_eq!(roots.explicitly_written, clean);
        assert_eq!(bind(&mut roots, clean), Some((3, address)));
        roots.execute_indirect(LAYOUT, clean, || {}, |_| panic!("dispatch-only dirtied roots"));
        assert_eq!(bind(&mut roots, clean), None);
    }

}
