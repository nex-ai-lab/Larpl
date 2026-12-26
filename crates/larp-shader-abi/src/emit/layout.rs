/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;
/// The layer's constants (larp-gpu `tonemap`): `b13 space50`, 32 dwords.
pub const LAYER_CONSTANTS_REGISTER: u32 = 13;
pub const LAYER_CONSTANTS_SPACE: u32 = 50;
pub const LAYER_CONSTANTS_BYTES: u32 = 128;
/// Draw arguments for pure-native `rect_list_ms` (`b0, space 51`):
/// `[total_rects, start_vertex, start_instance]`.
pub const RECT_DRAW_REGISTER: u32 = 0;
pub const RECT_DRAW_SPACE: u32 = 51;
pub const RECT_DRAW_DWORDS: u32 = 4;
pub const RECT_DRAW_BYTES: u32 = 16;
/// Where `W11-PROMO-CBV-ULDC` promoted constant-buffer Root CBVs are bound:
/// `b<reg>, space 2` (`reg in 0..stage_max_promo(stage)`).
pub const PROMO_CBV_SPACE: u32 = 2;
/// Maximum byte end reachable inside a promoted `space2` Root CBV (`65536 - 256 = 65280`),
/// guaranteeing `delta * 16 + max_bytes <= 65536` (4096 rows) even at max 4-bit row delta `15`.
pub const PROMO_CBV_MAX_BYTES: u32 = 65_280;
/// Where `W11-FLAT-TABLE-ULDC` flat descriptor-table Root CBVs are bound:
/// `b<table_root_slot>, space 3` (disjoint from space 0 user data, space 1
/// title root descriptors, and space 2 promoted CBVs).
pub const FLAT_TABLE_SPACE: u32 = 3;
/// Maximum descriptor-table entries addressable inside a 64 KiB D3D12 CBV
/// (`16384 * 4 = 65536` bytes).
pub const FLAT_TABLE_MAX_ENTRIES: u32 = 1 << 14;
/// Maximum promoted `space3` flat-table Root CBVs per graphics stage (`<= 6` DW/stage).
pub const MAX_FLAT_TABLES_GRAPHICS: usize = 3;
/// Maximum promoted `space3` flat-table Root CBVs per compute stage (`<= 8` DW).
pub const MAX_FLAT_TABLES_COMPUTE: usize = 4;
/// Register space of promoted static SRV/UAV descriptor table (`space4`:
/// compute uses `t0..t31` SRVs at offset `0..32` and `u0..u15` UAVs at offset `32..48`;
/// pixel uses `t0..t63` SRVs at offset `0..64` and `u0..u15` UAVs at offset `64..80`).
pub const STATIC_VIEW_SPACE: u32 = 4;
/// Maximum promoted `space4` static SRVs per compute shader (`t0..t31`).
pub const MAX_STATIC_SRVS_CS: usize = 32;
/// Maximum promoted `space4` static SRVs per pixel shader (`t0..t63`).
pub const MAX_STATIC_SRVS_PS: usize = 64;
/// Compute `space4` static SRV cap (`t0..t31`; kept for CS ABI compatibility).
pub const MAX_STATIC_SRVS: usize = MAX_STATIC_SRVS_CS;
/// Maximum promoted `space4` static SRVs across all stages (`t0..t63`).
pub const MAX_STATIC_SRVS_MAX: usize = MAX_STATIC_SRVS_PS;
/// Maximum promoted `space4` static UAVs per shader (`u0..u15`).
pub const MAX_STATIC_UAVS: usize = 16;

/// Stage-specific `space4` static SRV cap (`32` for CS, `64` for PS).
pub const fn stage_max_static_srvs(stage: crate::HwStage) -> usize {
    match stage {
        crate::HwStage::Cs => MAX_STATIC_SRVS_CS,
        crate::HwStage::Ps => MAX_STATIC_SRVS_PS,
        _ => 0,
    }
}

/// One guest table SRV/UAV descriptor promoted out of bindless `ResourceDescriptorHeap`
/// into the 1-DW contiguous `space4` descriptor table (`t<reg>` for SRV, `u<reg>` for UAV).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StaticView {
    /// Assigned `space4` register (`t<reg>` in `0..MAX_STATIC_SRVS` or `u<reg>` in `0..MAX_STATIC_UAVS`).
    pub reg: u8,
    /// Guest descriptor-table root parameter slot (`RootParam::slot`).
    pub table_slot: u8,
    /// Descriptor entry index in that table (`byte_offset / 32`, `< FLAT_TABLE_MAX_ENTRIES`).
    pub entry_idx: u16,
    /// `false` for SRV (`t<reg> space4`), `true` for UAV (`u<reg> space4`).
    pub uav: bool,
    /// DXIL resource shape (`1` Tex1D, `2` Tex2D, `4` Tex2DArray, `5` Tex3D,
    /// `6` TexCube, `7` TexCubeArray, `9` Tex1DArray, `10` TypedBuffer, `11` RawBuffer).
    pub shape: u8,
    /// DXIL component type (`props.1 & 0xFF`) for typed views (`0` for raw `shape == 11`).
    pub comp_ty: u8,
    /// DXIL component count (`(props.1 >> 8) & 0xF`, `1..=4` for typed views, `0` for raw).
    pub comp_count: u8,
}

/// Shared stage cap for `W11-PROMO-CBV-ULDC` (`space2` promoted Root CBVs).
pub const fn stage_max_promo(stage: crate::HwStage) -> usize {
    match stage {
        crate::HwStage::Cs => 8,
        crate::HwStage::Ps => 4,
        crate::HwStage::Vs | crate::HwStage::Ms => 2,
        _ => 0,
    }
}

/// One guest table constant buffer promoted to a `space2` Root CBV (`W11-PROMO-CBV-ULDC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromoCbv {
    /// Guest descriptor-table root parameter slot (`RootParam::slot`).
    pub table_slot: u8,
    /// Descriptor entry index in that table (`byte_offset / 32`, `< FLAT_TABLE_MAX_ENTRIES`).
    pub entry_idx: u16,
    /// Assigned `space2` CBV register (`b<reg>, space2`, `0..stage_max_promo(stage)`).
    pub reg: u8,
    /// Maximum byte offset + access width read via `space2` (`1..=PROMO_CBV_MAX_BYTES`).
    pub max_bytes: u32,
}

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name. The dword's
/// top bits say more of a typed buffer view ([`VIEW_INTEGER`],
/// [`VIEW_SIGNED`]): a reader of the stride takes [`VIEW_STRIDE_BITS`].
pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) move the
/// channels' low 16 bits, not halves converted to and from floats (the
/// face network keeps its tensors in `R16G16B16A16_UINT` and `R16_UINT`
/// views).
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
/// In a [`SLOT_STRIDES`] dword: a constant buffer view (`CBV`), distinct from
/// `0` (which marks a live texture `T#`, ray-tracing structure, or null slot).
/// Programs that pick buffers from the view heap by computed index only run
/// `cbufferLoad` when this bit is set, so a raced or reused texture slot can
/// never be read as a `V#` buffer descriptor on AMD RDNA (where `T#.WORD0`
/// holds `va >> 8` and triggers an immediate GPU page fault).
pub const VIEW_CONSTANT: u32 = 0;

/// The root SRV `t<SLOT_SHIFTS>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads a buffer through a descriptor from a table or the view heap: a raw
/// buffer of [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the
/// bytes (0, 4, 8 or 12) by which the raw view at host view heap slot `i`
/// begins before the console's view it was made from (0 for any other
/// kind of view). D3D12 requires a raw view to begin on 16 bytes; the
/// console's untyped views (structured and raw) begin on any dword (the
/// instance culling's index lists), so the host makes each from
/// the 16 bytes at or below its start. The shader adds the dword to every
/// byte offset through such a view, except where the sum passes 2^32 (an
/// offset the console finds outside the view stays outside it), and takes
/// it from the bytes a size query reports. Root views have their own
/// dword for it ([`USER_VIEW_BIAS`]).
///
/// A slot that shows a host ray-tracing structure has [`SHIFT_STRUCTURE`]
/// there instead.
pub const SLOT_SHIFTS: u8 = 253;

/// The [`SLOT_SHIFTS`] dword of a host view heap slot that shows a host
/// ray-tracing structure (`larp_gpu::rt::show`), and of no other slot. A
/// replacement that picks a structure from the view heap by a slot it reads
/// from memory (a light record's) traces only a slot with it
/// (`emit::rayquery` `heap_rtas_valid`): any other
/// descriptor read as a structure is undefined, and on AMD RDNA 2 the walk
/// took its bytes as a node address, page-faulted in the descriptor range
/// and removed the device, or never ended and hung the GPU, at the world's
/// first frames. No raw read goes through such a slot, so no offset takes it.
pub const SHIFT_STRUCTURE: u32 = 0x80;

/// `t<SLOT_TABLES>` in [`ROOT_CBV_SPACE`] is a raw buffer of host view
/// slots the host binds for the stage: a view table's user-data dword is
/// the byte offset of the table's list there times 8, and the descriptor at
/// byte `b` of the table (its address as the console code computes it) is
/// the view at the heap slot in dword `b / 32` of the list. A stage that
/// reads a view table's descriptor lists the slot in
/// [`super::HostShader::root_srvs`]. Sampler tables are not read through
/// lists.
///
/// The dword of a constant view says where its constants lie, and the
/// shader reads them as raw bytes: with [`CONSTANTS_IN_HEAP`] set, at the
/// offset in its low 28 bits, in units of 16 bytes, of the raw view at
/// heap slot [`heap_view_slot`]; otherwise at byte 0 of the raw view at the
/// heap slot the dword names.
///
/// The dword of a buffer view may say the same of the view's bytes
/// ([`BYTES_IN_HEAP`]), except where the shader takes the dword as a slot
/// alone ([`super::HostShader::slot_views`]): the host then makes no view
/// of them.
pub const SLOT_TABLES: u8 = 252;

/// Mask for the host view-heap slot in a [`SLOT_TABLES`] word (bits 0..=28;
/// bits 29..=30 carry the raw-view alignment shift and bit 31 is [`BYTES_IN_HEAP`]).
pub const TABLE_SLOT_MASK: u32 = 0x1fff_ffff;

/// The bit of a constant view's dword in a table's list ([`SLOT_TABLES`])
/// that says its constants lie in title memory the card reads in place.
pub const CONSTANTS_IN_HEAP: u32 = 1 << 31;

/// The bit of a buffer view's dword in a table's list ([`SLOT_TABLES`])
/// that says its bytes lie in title memory the card reads in place, in the
/// form of [`CONSTANTS_IN_HEAP`]: the view's first byte is at the offset in
/// the dword's low 28 bits, in units of 16 bytes, of the raw view at heap
/// slot [`heap_view_slot`]. The view has no end there: a read past its
/// bytes reads what lies after them in the title's memory. At no entry of
/// [`super::HostShader::slot_views`].
pub const BYTES_IN_HEAP: u32 = CONSTANTS_IN_HEAP;

/// The most bytes the view at [`heap_view_slot`] may show: a list's dword
/// names an offset in 28 bits of 16 bytes ([`CONSTANTS_IN_HEAP`]), and the
/// translation keeps the byte offset of every raw load below 2^31 - 64.
pub const CONSTANTS_REACH: u64 = 0x7fff_0000;

/// The view-heap slot of the raw view of the title memory the card reads
/// in place (the title's graphics heap), which a table's constants are
/// read through by offset ([`CONSTANTS_IN_HEAP`]): the first slot past the
/// null slot that ends the title's slots ([`view_title_limit`]), the same
/// in every shader translated under one limit. The host makes the view
/// there once and never again.
pub fn heap_view_slot() -> u32 {
    view_title_limit() + 1
}

/// Entries of the loop report's buffer ([`loop_report_slot`]), a power of
/// two; an entry is four dwords.
pub const LOOP_REPORT_ENTRIES: u32 = 1 << 16;

/// The view-heap slot of the loop report's buffer ([`super::loop_report`]):
/// the slot after [`heap_view_slot`], the same in every shader translated
/// under one limit. The host shows the buffer there, writable; where it
/// does not, the slot is null and the stores do nothing.
pub fn loop_report_slot() -> u32 {
    heap_view_slot() + 1
}

/// What the loop at console offset `offset` of program `hash` stores when a
/// lane of it is stopped by the iteration limit: the entry it stores to,
/// and the entry's dwords (the hash's halves, the offset, and the three
/// exclusive-ored with a mark, by which [`loop_report_read`] tells an entry
/// two programs wrote at once from a whole one).
pub fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let entry = (lo ^ offset.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, offset, hi ^ lo ^ offset ^ LOOP_REPORT_MARK])
}

const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;

/// The program and loop offset of a loop report entry, if it is whole
/// ([`loop_report_entry`]).
pub fn loop_report_read(d: [u32; 4]) -> Option<(u64, u32)> {
    (d[3] == d[0] ^ d[1] ^ d[2] ^ LOOP_REPORT_MARK).then(|| (u64::from(d[0]) << 32 | u64::from(d[1]), d[2]))
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets: the pixels of
/// a 2 x 2 quad the draw enables (the title's quad sample mask), bit
/// `(x & 1) | (y & 1) << 1` for the pixel at window position (x, y). Asked
/// for by the quad mask variant of a pixel program
/// (`super::translate_quad_masked`) and by the pixel stage a pipeline
/// without one gets in its variant (`super::quad_mask_ps`).
/// (`sites::USER_RTAS` takes 0x105 to 0x108.)
pub const USER_QUAD_MASK: u32 = 0x109;
/// `RootType::Other` code of a user-data dword the host sets to 0. On NVIDIA,
/// every other user-data read of a graphics stage adds it to its row
/// (`lower.rs` `user_at`, `user_zero_wanted`), avoiding stale root-constant
/// reads in mesh-shader pixel programs (#2811).
pub const USER_ZERO: u32 = 0x10a;
/// `RootType::Other` code of a user-data dword carrying packed 4-bit row deltas
/// (`delta_k = (word >> (4 * k)) & 0xF` for `k in 0..8`) for `W11-PROMO-CBV-ULDC`
/// `space2` promoted Root CBVs.
pub const USER_PROMO_DELTAS: u32 = 0x10b;
/// `RootType::Other` code of the user-data words carrying packed 12-bit `space2` row deltas, two per word.
pub const USER_PROMO_DELTAS_WIDE: u32 = 0x10c;

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The end of the title's slots in the host's view heap, itself a null
/// slot (0: none). The host's own regions lie past it,
/// so an index a program computes into the heap (root type `ResourceHeap`)
/// is clamped to it; indices read from a table's list are not.
static TITLE_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`TITLE_LIMIT`].
pub fn set_view_title_limit(null_slot: u32) {
    TITLE_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`TITLE_LIMIT`].
pub fn view_title_limit() -> u32 {
    TITLE_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}
