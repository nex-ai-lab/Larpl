use larp_shader_abi::pc;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::ops::Range;

pub use pc::{PcCutMode, PcSamplerSlotRole, PcSlotRole};

/// The most views a Tier-3 shader-visible view heap holds on every host.
pub const PORTABLE_VIEWS: u32 = pc::PC_VIEW_HEAP_CAPACITY;

/// The highest legal view heap index (`0xF423F`).
pub const MAX_VIEW_ID: u32 = pc::PC_MAX_VIEW_ID;

/// The permanent top block of defaults and markers `[999_743, 999_999)`; no handle names a slot in it except a
/// retail fallback class.
pub const DEFAULT_BLOCK: Range<u32> = pc::PC_DEFAULT_BLOCK_START..pc::PC_DEFAULT_BLOCK_END;

/// Slot 999_743: the invalid token, backed by a real null SRV.
pub const INVALID_NULL_SRV: u32 = pc::PC_SLOT_INVALID_NULL_SRV;

/// Slots 999_744..=999_747: the four retail fallback classes, selectors 0..=3.
pub const FALLBACK_SLOTS: Range<u32> = pc::PC_SLOT_FALLBACK_CLASS_0..pc::PC_SLOT_FALLBACK_CLASS_3 + 1;

/// The first slot of the typed per-kind nulls and writable UAV sinks, base catalog then extended.
pub const TYPED_DEFAULTS_START: u32 = pc::PC_TYPED_DEFAULT_START;

/// Slot 999_996: the loop report diagnostic UAV.
pub const LOOP_REPORT_UAV: u32 = pc::PC_SLOT_LOOP_REPORT_UAV;

/// Slot 999_997: the mesh report diagnostic UAV.
pub const MESH_REPORT_UAV: u32 = pc::PC_SLOT_MESH_REPORT_UAV;

/// Slot 999_998: the fixed NVAPI op98 extension marker UAV.
pub const NVAPI_OP98_MARKER_UAV: u32 = pc::PC_SLOT_NVAPI_OP98_MARKER_UAV;

/// Slot 999_999: the physical end-of-heap clamp null every clamped view index reads.
pub const PHYSICAL_END_CLAMP_NULL: u32 = pc::PC_SLOT_PHYSICAL_END_CLAMP_NULL;

/// The slots a shader-visible sampler heap holds.
pub const SAMPLER_SLOTS: u32 = pc::PC_SAMPLER_HEAP_CAPACITY;

/// The first deduplicated dynamic sampler slot in Cuts 1-2; Cut 3 starts at slot 1.
pub const SAMPLER_POOL_START: u32 = pc::PC_SAMPLER_POOL_START;

/// One past the last dynamic sampler slot in every cut mode; the fixed samplers follow.
pub const SAMPLER_POOL_END: u32 = pc::PC_SAMPLER_POOL_END;

/// The largest constant slice a CBV can address, in bytes.
pub const CB_SLICE_MAX_BYTES: u32 = pc::PC_CBV_MAX_BYTES;

/// The alignment of a constant slice offset, in bytes.
pub const CB_SLICE_ALIGNMENT: u32 = pc::PC_CBV_ALIGNMENT_BYTES;

/// The dynamic sampler slots of `mode`.
pub const fn sampler_pool(mode: PcCutMode) -> Range<u32> {
    match mode {
        PcCutMode::Cuts1To2 | PcCutMode::Identity { .. } => pc::PC_SAMPLER_POOL_START..pc::PC_SAMPLER_POOL_END,
        PcCutMode::Cut3Final => pc::PC_CUT3_SAMPLER_POOL_START..pc::PC_SAMPLER_POOL_END,
    }
}

/// The persistent view pool of `mode`.
pub const fn persistent_pool(mode: PcCutMode) -> Range<u32> {
    mode.persistent_pool_start()..pc::PC_PERSISTENT_POOL_END
}

const ID_BITS: u32 = pc::PC_VIEW_ID_BITS;
const ID_MASK: u64 = (1 << ID_BITS) - 1;
const PREFIX_SHIFT: u32 = ID_BITS;
const PREFIX_MASK: u64 = 0b11;
const CLASS_SHIFT: u32 = PREFIX_SHIFT + 2;
const CLASS_MASK: u64 = 0xf;
const RESERVED_SHIFT: u32 = CLASS_SHIFT + 4;
const RESERVED_MASK: u64 = 0x3f;
const GENERATION_SHIFT: u32 = 32;

const _: () = assert!(MAX_VIEW_ID == 0xF_423F);
const _: () = assert!((MAX_VIEW_ID as u64) <= ID_MASK);
const _: () = assert!(pc::PC_SAMPLER_SLOT_DEFAULT == SAMPLER_POOL_END);
const _: () = assert!(RESERVED_SHIFT + 6 == GENERATION_SHIFT);

/// Why a handle, slice, sampler or fallback could not be built or decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleError {
    Absent,
    IdOutOfRange(u32),
    ReservedSlot(u32),
    ReservedBits(u32),
    ZeroGeneration,
    InvalidClass(u8),
    CpuSliceNotHeapView,
    PrefixOutOfRange(u8),
    PrefixOnNonRaw { prefix: u8, class: PcViewClass },
    CbSliceUnaligned(u32),
    CbSliceOutOfBounds { byte_offset: u32, byte_len: u32 },
    SamplerOutOfRange(u32),
    ReservedSampler(u32),
    InvalidFallbackSelector(u8),
}

impl fmt::Display for HandleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Absent => f.write_str("handle is absent"),
            Self::IdOutOfRange(id) => write!(f, "view id {id} is past {MAX_VIEW_ID}"),
            Self::ReservedSlot(id) => write!(f, "view id {id} is a reserved slot no handle may name"),
            Self::ReservedBits(bits) => write!(f, "handle reserved bits {bits:#x} are not zero"),
            Self::ZeroGeneration => f.write_str("handle generation is zero"),
            Self::InvalidClass(code) => write!(f, "view class code {code} is not 1..=10"),
            Self::CpuSliceNotHeapView => f.write_str("a CPU constant slice is not a heap view"),
            Self::PrefixOutOfRange(prefix) => write!(f, "raw prefix {prefix} is not 0..=3 DWORDs"),
            Self::PrefixOnNonRaw { prefix, class } => {
                write!(f, "raw prefix {prefix} is only valid on raw views, not {class:?}")
            }
            Self::CbSliceUnaligned(offset) => write!(f, "constant slice offset {offset} is not {CB_SLICE_ALIGNMENT}-aligned"),
            Self::CbSliceOutOfBounds { byte_offset, byte_len } => {
                write!(f, "constant slice {byte_offset}+{byte_len} is empty or past {CB_SLICE_MAX_BYTES} bytes")
            }
            Self::SamplerOutOfRange(id) => write!(f, "sampler id {id} is not below {SAMPLER_SLOTS}"),
            Self::ReservedSampler(id) => write!(f, "sampler id {id} is not in the dynamic sampler pool"),
            Self::InvalidFallbackSelector(selector) => write!(f, "fallback selector {selector} is not 0..=3"),
        }
    }
}

impl std::error::Error for HandleError {}

/// The 4-bit view class a [`PcViewHandle`] carries in bits 22..=25.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum PcViewClass {
    TextureSrv = 1,
    TextureUav = 2,
    RawSrv = 3,
    RawUav = 4,
    StructuredSrv = 5,
    StructuredUav = 6,
    TypedSrv = 7,
    TypedUav = 8,
    Rtas = 9,
    CpuCbSlice = 10,
}

impl PcViewClass {
    /// Every class, in code order.
    pub const ALL: [Self; 10] = [
        Self::TextureSrv,
        Self::TextureUav,
        Self::RawSrv,
        Self::RawUav,
        Self::StructuredSrv,
        Self::StructuredUav,
        Self::TypedSrv,
        Self::TypedUav,
        Self::Rtas,
        Self::CpuCbSlice,
    ];

    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The class with `code`; 0 and 11..=15 are refused.
    pub const fn from_code(code: u8) -> Result<Self, HandleError> {
        if code == 0 || code as usize > Self::ALL.len() {
            return Err(HandleError::InvalidClass(code));
        }
        Ok(Self::ALL[code as usize - 1])
    }

    pub const fn is_raw(self) -> bool {
        matches!(self, Self::RawSrv | Self::RawUav)
    }

    /// Whether handles of the class name a slot in the view heap.
    pub const fn is_heap_view(self) -> bool {
        !matches!(self, Self::CpuCbSlice)
    }

    pub const fn is_uav(self) -> bool {
        matches!(self, Self::TextureUav | Self::RawUav | Self::StructuredUav | Self::TypedUav)
    }

    /// The shared shader ABI kind with the same 4-bit code.
    pub const fn abi(self) -> pc::PcViewKind {
        match self {
            Self::TextureSrv => pc::PcViewKind::TextureSrv,
            Self::TextureUav => pc::PcViewKind::TextureUav,
            Self::RawSrv => pc::PcViewKind::RawSrv,
            Self::RawUav => pc::PcViewKind::RawUav,
            Self::StructuredSrv => pc::PcViewKind::StructuredSrv,
            Self::StructuredUav => pc::PcViewKind::StructuredUav,
            Self::TypedSrv => pc::PcViewKind::TypedSrv,
            Self::TypedUav => pc::PcViewKind::TypedUav,
            Self::Rtas => pc::PcViewKind::Rtas,
            Self::CpuCbSlice => pc::PcViewKind::CpuCbSlice,
        }
    }
}

const fn classes_match_the_abi() -> bool {
    let mut at = 0;
    while at < PcViewClass::ALL.len() {
        let class = PcViewClass::ALL[at];
        if class.abi() as u8 != class.code() {
            return false;
        }
        at += 1;
    }
    true
}

const _: () = assert!(classes_match_the_abi());

/// The dimension a view reads; CPU metadata only, never packed into a handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ViewShape {
    Tex1D,
    Tex1DArray,
    Tex2D,
    Tex2DArray,
    Tex2DMS,
    Tex2DMSArray,
    Tex3D,
    TexCube,
    TexCubeArray,
    Buffer,
    AccelerationStructure,
}

/// A view's full CPU-side type: its [`PcViewClass`], [`ViewShape`] and typed-default component class, which together
/// fix its typed null and, for a UAV, its writable sink. There is one kind per typed null of the shared catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ViewKind {
    Tex1D,
    Tex2D,
    Tex2DArray,
    Tex3D,
    TexCube,
    TexCubeArray,
    RawBuffer,
    StructuredBuffer,
    TypedBuffer,
    UavTex2D,
    UavTex3D,
    UavRawBuffer,
    UavStructuredBuffer,
    UavTypedBuffer,
    Rtas,
    Tex1DArray,
    Tex2DMS,
    Tex2DMSArray,
    TypedBufferUint,
    TypedBufferSint,
    Tex2DUint,
    Tex2DSint,
    Tex2DArrayUint,
    Tex2DArraySint,
    Tex3DUint,
    Tex3DSint,
    Tex2DMSUint,
    Tex2DMSSint,
    UavTex1D,
    UavTex1DArray,
    UavTex2DArray,
    UavTypedBufferUint,
    UavTypedBufferSint,
    UavTex2DUint,
    UavTex2DSint,
    UavTex2DArrayUint,
    UavTex2DArraySint,
    UavTex3DUint,
    UavTex3DSint,
}

impl ViewKind {
    /// Every kind, in discriminant order: the base catalog's, then the extended catalog's in slot order.
    pub const ALL: [ViewKind; 39] = [
        Self::Tex1D,
        Self::Tex2D,
        Self::Tex2DArray,
        Self::Tex3D,
        Self::TexCube,
        Self::TexCubeArray,
        Self::RawBuffer,
        Self::StructuredBuffer,
        Self::TypedBuffer,
        Self::UavTex2D,
        Self::UavTex3D,
        Self::UavRawBuffer,
        Self::UavStructuredBuffer,
        Self::UavTypedBuffer,
        Self::Rtas,
        Self::Tex1DArray,
        Self::Tex2DMS,
        Self::Tex2DMSArray,
        Self::TypedBufferUint,
        Self::TypedBufferSint,
        Self::Tex2DUint,
        Self::Tex2DSint,
        Self::Tex2DArrayUint,
        Self::Tex2DArraySint,
        Self::Tex3DUint,
        Self::Tex3DSint,
        Self::Tex2DMSUint,
        Self::Tex2DMSSint,
        Self::UavTex1D,
        Self::UavTex1DArray,
        Self::UavTex2DArray,
        Self::UavTypedBufferUint,
        Self::UavTypedBufferSint,
        Self::UavTex2DUint,
        Self::UavTex2DSint,
        Self::UavTex2DArrayUint,
        Self::UavTex2DArraySint,
        Self::UavTex3DUint,
        Self::UavTex3DSint,
    ];

    /// The UAV kinds, each of which has a writable sink.
    pub const UAVS: [ViewKind; 16] = [
        Self::UavTex2D,
        Self::UavTex3D,
        Self::UavRawBuffer,
        Self::UavStructuredBuffer,
        Self::UavTypedBuffer,
        Self::UavTex1D,
        Self::UavTex1DArray,
        Self::UavTex2DArray,
        Self::UavTypedBufferUint,
        Self::UavTypedBufferSint,
        Self::UavTex2DUint,
        Self::UavTex2DSint,
        Self::UavTex2DArrayUint,
        Self::UavTex2DArraySint,
        Self::UavTex3DUint,
        Self::UavTex3DSint,
    ];

    pub const fn class(self) -> PcViewClass {
        match self {
            Self::Tex1D
            | Self::Tex2D
            | Self::Tex2DArray
            | Self::Tex3D
            | Self::TexCube
            | Self::TexCubeArray
            | Self::Tex1DArray
            | Self::Tex2DMS
            | Self::Tex2DMSArray
            | Self::Tex2DUint
            | Self::Tex2DSint
            | Self::Tex2DArrayUint
            | Self::Tex2DArraySint
            | Self::Tex3DUint
            | Self::Tex3DSint
            | Self::Tex2DMSUint
            | Self::Tex2DMSSint => PcViewClass::TextureSrv,
            Self::RawBuffer => PcViewClass::RawSrv,
            Self::StructuredBuffer => PcViewClass::StructuredSrv,
            Self::TypedBuffer | Self::TypedBufferUint | Self::TypedBufferSint => PcViewClass::TypedSrv,
            Self::UavTex2D
            | Self::UavTex3D
            | Self::UavTex1D
            | Self::UavTex1DArray
            | Self::UavTex2DArray
            | Self::UavTex2DUint
            | Self::UavTex2DSint
            | Self::UavTex2DArrayUint
            | Self::UavTex2DArraySint
            | Self::UavTex3DUint
            | Self::UavTex3DSint => PcViewClass::TextureUav,
            Self::UavRawBuffer => PcViewClass::RawUav,
            Self::UavStructuredBuffer => PcViewClass::StructuredUav,
            Self::UavTypedBuffer | Self::UavTypedBufferUint | Self::UavTypedBufferSint => PcViewClass::TypedUav,
            Self::Rtas => PcViewClass::Rtas,
        }
    }

    pub const fn shape(self) -> ViewShape {
        match self {
            Self::Tex1D | Self::UavTex1D => ViewShape::Tex1D,
            Self::Tex2D
            | Self::UavTex2D
            | Self::Tex2DUint
            | Self::Tex2DSint
            | Self::UavTex2DUint
            | Self::UavTex2DSint => ViewShape::Tex2D,
            Self::Tex2DArray
            | Self::Tex2DArrayUint
            | Self::Tex2DArraySint
            | Self::UavTex2DArray
            | Self::UavTex2DArrayUint
            | Self::UavTex2DArraySint => ViewShape::Tex2DArray,
            Self::Tex3D
            | Self::UavTex3D
            | Self::Tex3DUint
            | Self::Tex3DSint
            | Self::UavTex3DUint
            | Self::UavTex3DSint => ViewShape::Tex3D,
            Self::TexCube => ViewShape::TexCube,
            Self::TexCubeArray => ViewShape::TexCubeArray,
            Self::RawBuffer
            | Self::StructuredBuffer
            | Self::TypedBuffer
            | Self::UavRawBuffer
            | Self::UavStructuredBuffer
            | Self::UavTypedBuffer
            | Self::TypedBufferUint
            | Self::TypedBufferSint
            | Self::UavTypedBufferUint
            | Self::UavTypedBufferSint => ViewShape::Buffer,
            Self::Rtas => ViewShape::AccelerationStructure,
            Self::Tex1DArray | Self::UavTex1DArray => ViewShape::Tex1DArray,
            Self::Tex2DMS | Self::Tex2DMSUint | Self::Tex2DMSSint => ViewShape::Tex2DMS,
            Self::Tex2DMSArray => ViewShape::Tex2DMSArray,
        }
    }

    /// The typed-default component class: `None` for float, unorm and snorm formats, `U32` or `I32` for integers.
    pub const fn component(self) -> pc::PcComponentType {
        use pc::PcComponentType as C;
        match self {
            Self::TypedBufferUint
            | Self::Tex2DUint
            | Self::Tex2DArrayUint
            | Self::Tex3DUint
            | Self::Tex2DMSUint
            | Self::UavTypedBufferUint
            | Self::UavTex2DUint
            | Self::UavTex2DArrayUint
            | Self::UavTex3DUint => C::U32,
            Self::TypedBufferSint
            | Self::Tex2DSint
            | Self::Tex2DArraySint
            | Self::Tex3DSint
            | Self::Tex2DMSSint
            | Self::UavTypedBufferSint
            | Self::UavTex2DSint
            | Self::UavTex2DArraySint
            | Self::UavTex3DSint => C::I32,
            _ => C::None,
        }
    }

    pub const fn is_uav(self) -> bool {
        self.class().is_uav()
    }

    /// The shared shader ABI class and resource shape; with [`Self::component`] they select the kind's typed defaults.
    pub const fn abi(self) -> pc::PcTypedView {
        use pc::PcResourceShape as S;
        let shape = match self {
            Self::Tex1D | Self::UavTex1D => S::Texture1D,
            Self::Tex2D
            | Self::UavTex2D
            | Self::Tex2DUint
            | Self::Tex2DSint
            | Self::UavTex2DUint
            | Self::UavTex2DSint => S::Texture2D,
            Self::Tex2DArray
            | Self::Tex2DArrayUint
            | Self::Tex2DArraySint
            | Self::UavTex2DArray
            | Self::UavTex2DArrayUint
            | Self::UavTex2DArraySint => S::Texture2DArray,
            Self::Tex3D
            | Self::UavTex3D
            | Self::Tex3DUint
            | Self::Tex3DSint
            | Self::UavTex3DUint
            | Self::UavTex3DSint => S::Texture3D,
            Self::TexCube => S::TextureCube,
            Self::TexCubeArray => S::TextureCubeArray,
            Self::RawBuffer | Self::UavRawBuffer => S::BufferRaw,
            Self::StructuredBuffer | Self::UavStructuredBuffer => S::BufferStructured,
            Self::TypedBuffer
            | Self::UavTypedBuffer
            | Self::TypedBufferUint
            | Self::TypedBufferSint
            | Self::UavTypedBufferUint
            | Self::UavTypedBufferSint => S::BufferTyped,
            Self::Rtas => S::AccelerationStructure,
            Self::Tex1DArray | Self::UavTex1DArray => S::Texture1DArray,
            Self::Tex2DMS | Self::Tex2DMSUint | Self::Tex2DMSSint => S::Texture2DMS,
            Self::Tex2DMSArray => S::Texture2DMSArray,
        };
        pc::PcTypedView::new(self.class().abi(), shape)
    }

    /// The kind whose ABI view is exactly `view` with the typed-default class of `component`.
    pub const fn from_abi(view: pc::PcTypedView, component: pc::PcComponentType) -> Option<Self> {
        let class = component.default_class();
        let mut at = 0;
        while at < Self::ALL.len() {
            let kind = Self::ALL[at];
            if kind.abi().same(view) && kind.component() as u8 == class as u8 {
                return Some(kind);
            }
            at += 1;
        }
        None
    }

    /// The reserved slot holding the kind's typed default of `role`, from the base or extended catalog.
    pub const fn default_slot(self, role: pc::PcTypedDefaultRole) -> Option<u32> {
        pc::extended_typed_default_slot(self.abi(), self.component(), role)
    }
}

/// One of the four retail fallback classes, read through selector bytes 0..=3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum PcFallbackClass {
    Class0 = 0,
    Class1 = 1,
    Class2 = 2,
    Class3 = 3,
}

impl PcFallbackClass {
    pub const fn from_selector(selector: u8) -> Result<Self, HandleError> {
        match selector {
            0 => Ok(Self::Class0),
            1 => Ok(Self::Class1),
            2 => Ok(Self::Class2),
            3 => Ok(Self::Class3),
            _ => Err(HandleError::InvalidFallbackSelector(selector)),
        }
    }

    /// The reserved view slot (999_744..=999_747) the class reads.
    pub const fn slot(self) -> u32 {
        FALLBACK_SLOTS.start + self as u32
    }
}

const fn validate_view_id(id: u32, mode: PcCutMode) -> Result<u32, HandleError> {
    match pc::validate_view_id_in_mode(id, pc::PcSlotPolicy::PoolOrFallback, mode) {
        Ok(id) => Ok(id),
        Err(pc::PcAbiError::ViewIdOutOfRange { .. }) => Err(HandleError::IdOutOfRange(id)),
        Err(_) => Err(HandleError::ReservedSlot(id)),
    }
}

/// The native CPU view handle; the all-zero word is absent and is never a `PcViewHandle`.
///
/// Bits 0..=19 hold the absolute view index (or a CPU slice token), 20..=21 the raw prefix in DWORDs,
/// 22..=25 the [`PcViewClass`], 26..=31 are zero and 32..=63 hold a nonzero generation.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PcViewHandle(NonZeroU64);

impl PcViewHandle {
    /// A heap view handle in [`PcCutMode::Cuts1To2`]; see [`Self::new_in_mode`].
    pub const fn new(id: u32, raw_prefix_dwords: u8, class: PcViewClass, generation: u32) -> Result<Self, HandleError> {
        Self::new_in_mode(id, raw_prefix_dwords, class, generation, PcCutMode::Cuts1To2)
    }

    /// A heap view handle; `id` must be a pool slot, a declared fixed global or a retail fallback slot of `mode`, and
    /// only raw classes carry a prefix.
    pub const fn new_in_mode(
        id: u32,
        raw_prefix_dwords: u8,
        class: PcViewClass,
        generation: u32,
        mode: PcCutMode,
    ) -> Result<Self, HandleError> {
        if generation == 0 {
            return Err(HandleError::ZeroGeneration);
        }
        if !class.is_heap_view() {
            return Err(HandleError::CpuSliceNotHeapView);
        }
        if raw_prefix_dwords > 3 {
            return Err(HandleError::PrefixOutOfRange(raw_prefix_dwords));
        }
        if raw_prefix_dwords != 0 && !class.is_raw() {
            return Err(HandleError::PrefixOnNonRaw { prefix: raw_prefix_dwords, class });
        }
        let id = match validate_view_id(id, mode) {
            Ok(id) => id,
            Err(error) => return Err(error),
        };
        Ok(Self::pack(id, raw_prefix_dwords, class, generation))
    }

    pub(super) const fn title(index: u32, class: PcViewClass) -> Self {
        Self::pack(index, 0, class, 1)
    }

    const fn pack(low: u32, raw_prefix_dwords: u8, class: PcViewClass, generation: u32) -> Self {
        let bits = low as u64
            | (raw_prefix_dwords as u64) << PREFIX_SHIFT
            | (class as u64) << CLASS_SHIFT
            | (generation as u64) << GENERATION_SHIFT;
        match NonZeroU64::new(bits) {
            Some(bits) => Self(bits),
            None => panic!("a nonzero generation keeps the word nonzero"),
        }
    }

    /// [`Self::decode_in_mode`] in [`PcCutMode::Cuts1To2`].
    pub const fn decode(bits: u64) -> Result<Option<Self>, HandleError> {
        Self::decode_in_mode(bits, PcCutMode::Cuts1To2)
    }

    /// Decodes a stored word: zero is absent, anything [`Self::new_in_mode`] or [`PcCbSlice`] would not build is
    /// refused.
    pub const fn decode_in_mode(bits: u64, mode: PcCutMode) -> Result<Option<Self>, HandleError> {
        let Some(nonzero) = NonZeroU64::new(bits) else {
            return Ok(None);
        };
        let reserved = ((bits >> RESERVED_SHIFT) & RESERVED_MASK) as u32;
        if reserved != 0 {
            return Err(HandleError::ReservedBits(reserved));
        }
        if (bits >> GENERATION_SHIFT) == 0 {
            return Err(HandleError::ZeroGeneration);
        }
        let class = match PcViewClass::from_code(((bits >> CLASS_SHIFT) & CLASS_MASK) as u8) {
            Ok(class) => class,
            Err(error) => return Err(error),
        };
        let prefix = ((bits >> PREFIX_SHIFT) & PREFIX_MASK) as u8;
        if prefix != 0 && !class.is_raw() {
            return Err(HandleError::PrefixOnNonRaw { prefix, class });
        }
        if class.is_heap_view()
            && let Err(error) = validate_view_id((bits & ID_MASK) as u32, mode)
        {
            return Err(error);
        }
        Ok(Some(Self(nonzero)))
    }

    /// The stored word for an optional handle; `None` is zero.
    pub const fn encode(handle: Option<Self>) -> u64 {
        match handle {
            Some(handle) => handle.bits(),
            None => 0,
        }
    }

    pub const fn bits(self) -> u64 {
        self.0.get()
    }

    /// The low 20-bit field: a view index, or a slice token for [`PcViewClass::CpuCbSlice`].
    pub const fn index(self) -> u32 {
        (self.bits() & ID_MASK) as u32
    }

    pub const fn raw_prefix_dwords(self) -> u8 {
        ((self.bits() >> PREFIX_SHIFT) & PREFIX_MASK) as u8
    }

    pub const fn class(self) -> PcViewClass {
        match PcViewClass::from_code(((self.bits() >> CLASS_SHIFT) & CLASS_MASK) as u8) {
            Ok(class) => class,
            Err(_) => panic!("every PcViewHandle carries a valid class"),
        }
    }

    pub const fn generation(self) -> u32 {
        (self.bits() >> GENERATION_SHIFT) as u32
    }

    /// The only GPU DWORD a handle yields: its view index, or `None` for a CPU constant slice.
    pub const fn checked_id(self) -> Option<u32> {
        if self.class().is_heap_view() { Some(self.index()) } else { None }
    }

    /// The same prefix and class at another index and generation, validated in `mode`.
    pub const fn moved_to(self, id: u32, generation: u32, mode: PcCutMode) -> Result<Self, HandleError> {
        Self::new_in_mode(id, self.raw_prefix_dwords(), self.class(), generation, mode)
    }
}

impl fmt::Debug for PcViewHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PcViewHandle")
            .field("index", &self.index())
            .field("raw_prefix_dwords", &self.raw_prefix_dwords())
            .field("class", &self.class())
            .field("generation", &self.generation())
            .finish()
    }
}

/// A CPU constant slice: a token in its own arena, never a heap index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PcCbSlice {
    token: u32,
    generation: NonZeroU32,
    byte_offset: u32,
    byte_len: u32,
}

impl PcCbSlice {
    /// A slice of `byte_len` bytes at a 256-aligned `byte_offset`, at most 64 KiB, under a 20-bit token.
    pub const fn new(token: u32, generation: u32, byte_offset: u32, byte_len: u32) -> Result<Self, HandleError> {
        let Some(generation) = NonZeroU32::new(generation) else {
            return Err(HandleError::ZeroGeneration);
        };
        if token as u64 > ID_MASK {
            return Err(HandleError::IdOutOfRange(token));
        }
        if !byte_offset.is_multiple_of(CB_SLICE_ALIGNMENT) {
            return Err(HandleError::CbSliceUnaligned(byte_offset));
        }
        if byte_len == 0 || byte_len > CB_SLICE_MAX_BYTES {
            return Err(HandleError::CbSliceOutOfBounds { byte_offset, byte_len });
        }
        Ok(Self { token, generation, byte_offset, byte_len })
    }

    pub const fn token(self) -> u32 {
        self.token
    }

    pub const fn generation(self) -> u32 {
        self.generation.get()
    }

    pub const fn byte_offset(self) -> u32 {
        self.byte_offset
    }

    pub const fn byte_len(self) -> u32 {
        self.byte_len
    }

    /// The class-10 handle word for uniform CPU tables; its [`PcViewHandle::checked_id`] is always `None`.
    pub const fn to_handle(self) -> PcViewHandle {
        PcViewHandle::pack(self.token, 0, PcViewClass::CpuCbSlice, self.generation.get())
    }
}

/// An index into the 2,048-entry sampler heap: the fixed default 2045, comparison 2046 and end clamp 2047, the dynamic
/// pool `[256, 2045)` (`[1, 2045)` in Cut 3), and below it the Cuts 1-2 legacy title mirror, pad and clamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PcSamplerId(u32);

impl PcSamplerId {
    pub const DEFAULT: Self = Self(pc::PC_SAMPLER_SLOT_DEFAULT);
    pub const COMPARISON: Self = Self(pc::PC_SAMPLER_SLOT_COMPARISON);
    pub const END_CLAMP: Self = Self(pc::PC_SAMPLER_SLOT_END_CLAMP);

    /// The fixed samplers every heap writes once, in slot order.
    pub const FIXED: [Self; 3] = [Self::DEFAULT, Self::COMPARISON, Self::END_CLAMP];

    /// A dynamic sampler slot of [`PcCutMode::Cuts1To2`], `256..2045`.
    pub const fn new_dynamic(id: u32) -> Result<Self, HandleError> {
        Self::new_dynamic_in_mode(id, PcCutMode::Cuts1To2)
    }

    /// A dynamic sampler slot of `mode`.
    pub const fn new_dynamic_in_mode(id: u32, mode: PcCutMode) -> Result<Self, HandleError> {
        match pc::classify_sampler_slot(id, mode) {
            None => Err(HandleError::SamplerOutOfRange(id)),
            Some(PcSamplerSlotRole::DynamicPool) => Ok(Self(id)),
            Some(_) => Err(HandleError::ReservedSampler(id)),
        }
    }

    /// Any sampler slot in `0..=2047`.
    pub const fn from_slot(id: u32) -> Result<Self, HandleError> {
        if id >= SAMPLER_SLOTS { Err(HandleError::SamplerOutOfRange(id)) } else { Ok(Self(id)) }
    }

    pub const fn get(self) -> u32 {
        self.0
    }

    /// Whether the slot is in the dynamic pool of [`PcCutMode::Cuts1To2`].
    pub const fn is_dynamic(self) -> bool {
        self.is_dynamic_in(PcCutMode::Cuts1To2)
    }

    /// Whether the slot is in the dynamic pool of `mode`.
    pub const fn is_dynamic_in(self, mode: PcCutMode) -> bool {
        matches!(pc::classify_sampler_slot(self.0, mode), Some(PcSamplerSlotRole::DynamicPool))
    }

    /// The slot's role in `mode`.
    pub const fn role(self, mode: PcCutMode) -> PcSamplerSlotRole {
        match pc::classify_sampler_slot(self.0, mode) {
            Some(role) => role,
            None => panic!("a PcSamplerId is always below the sampler heap capacity"),
        }
    }
}

/// A resource identity whose generation is never zero and never wraps back onto a live value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId {
    index: u32,
    generation: NonZeroU32,
}

impl ResourceId {
    /// The identity of what a view without its own resource entry shows; it names nothing in any [`ResourceIds`].
    pub const fn of_view(handle: PcViewHandle) -> Self {
        match NonZeroU32::new(handle.generation()) {
            Some(generation) => Self { index: handle.index(), generation },
            None => panic!("a view handle's generation is never zero"),
        }
    }

    pub const fn index(self) -> u32 {
        self.index
    }

    pub const fn generation(self) -> u32 {
        self.generation.get()
    }
}

/// Hands out [`ResourceId`]s and burns an index once its generations run out.
#[derive(Debug)]
pub struct ResourceIds {
    generations: Vec<u32>,
    live: Vec<bool>,
    free: Vec<u32>,
    generation_limit: u32,
    burned: u32,
}

impl Default for ResourceIds {
    fn default() -> Self {
        Self::with_generation_limit(u32::MAX)
    }
}

impl ResourceIds {
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry whose indices retire for good after `limit` generations.
    pub fn with_generation_limit(limit: u32) -> Self {
        Self { generations: Vec::new(), live: Vec::new(), free: Vec::new(), generation_limit: limit.max(1), burned: 0 }
    }

    /// A fresh identity, or `None` once every `u32` index has been used.
    pub fn create(&mut self) -> Option<ResourceId> {
        let index = match self.free.pop() {
            Some(index) => index,
            None => {
                let index = u32::try_from(self.generations.len()).ok()?;
                self.generations.push(1);
                self.live.push(false);
                index
            }
        };
        let at = index as usize;
        self.live[at] = true;
        Some(ResourceId { index, generation: NonZeroU32::new(self.generations[at])? })
    }

    /// Ends `id`; returns false if it was not live. An index at its last generation is burned.
    pub fn release(&mut self, id: ResourceId) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let at = id.index as usize;
        self.live[at] = false;
        if id.generation.get() >= self.generation_limit {
            self.burned += 1;
        } else {
            self.generations[at] = id.generation.get() + 1;
            self.free.push(id.index);
        }
        true
    }

    pub fn is_live(&self, id: ResourceId) -> bool {
        let at = id.index as usize;
        self.live.get(at).copied().unwrap_or(false) && self.generations[at] == id.generation.get()
    }

    /// How many indices have been retired for good.
    pub fn burned(&self) -> u32 {
        self.burned
    }
}

/// What a reserved typed-default slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NullRole {
    Null,
    WritableSink,
}

/// One reserved descriptor the device must write before shaders run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypedNullEntry {
    pub kind: ViewKind,
    pub role: NullRole,
    pub slot: u32,
}

impl NullRole {
    /// The shared shader ABI role.
    pub const fn abi(self) -> pc::PcTypedDefaultRole {
        match self {
            Self::Null => pc::PcTypedDefaultRole::Null,
            Self::WritableSink => pc::PcTypedDefaultRole::WritableSink,
        }
    }

    const fn from_abi(role: pc::PcTypedDefaultRole) -> Self {
        match role {
            pc::PcTypedDefaultRole::Null => Self::Null,
            pc::PcTypedDefaultRole::WritableSink => Self::WritableSink,
        }
    }
}

const fn catalog_matches_view_kinds() -> bool {
    let mut slot = pc::PC_TYPED_DEFAULT_START;
    let mut entries = 0;
    while slot < pc::PC_TYPED_DEFAULT_EXT_END {
        if let Some(entry) = pc::extended_typed_default_at(slot) {
            let Some(kind) = ViewKind::from_abi(entry.view, entry.component_class) else {
                return false;
            };
            let role = entry.role;
            if matches!(role, pc::PcTypedDefaultRole::WritableSink) && !kind.is_uav() {
                return false;
            }
            match kind.default_slot(role) {
                Some(found) if found == slot => {}
                _ => return false,
            }
            entries += 1;
        }
        slot += 1;
    }
    let mut at = 0;
    while at < ViewKind::ALL.len() {
        let kind = ViewKind::ALL[at];
        if kind as usize != at || kind.default_slot(pc::PcTypedDefaultRole::Null).is_none() {
            return false;
        }
        if kind.default_slot(pc::PcTypedDefaultRole::WritableSink).is_some() != kind.is_uav() {
            return false;
        }
        at += 1;
    }
    let mut at = 0;
    let mut uavs = 0;
    while at < ViewKind::ALL.len() {
        if ViewKind::ALL[at].is_uav() {
            uavs += 1;
        }
        at += 1;
    }
    let mut at = 0;
    while at < ViewKind::UAVS.len() {
        if !ViewKind::UAVS[at].is_uav() {
            return false;
        }
        at += 1;
    }
    let count = pc::PC_TYPED_DEFAULTS.len() + pc::PC_TYPED_DEFAULTS_EXTENDED.len();
    entries == count && uavs == ViewKind::UAVS.len() && count == ViewKind::ALL.len() + ViewKind::UAVS.len()
}

const _: () = assert!(catalog_matches_view_kinds());

/// The fixed reserved view slots of the shared base and extended typed default catalogs: one typed null per
/// [`ViewKind`] and one writable sink per UAV kind, from [`TYPED_DEFAULTS_START`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypedNullTable;

impl TypedNullTable {
    /// View heap slots the typed defaults occupy.
    pub const VIEW_SLOTS: u32 = pc::PC_TYPED_DEFAULT_COUNT + pc::PC_TYPED_DEFAULT_EXT_COUNT;

    pub const fn new() -> Self {
        Self
    }

    /// The reserved null slot of exactly `kind`, for words whose view is not resident.
    pub const fn null(&self, kind: ViewKind) -> u32 {
        match kind.default_slot(pc::PcTypedDefaultRole::Null) {
            Some(slot) => slot,
            None => panic!("every view kind has a typed null in the shared catalog"),
        }
    }

    /// A writable sink of `kind` that absorbs stores and counter updates, for UAV kinds only.
    pub const fn uav_sink(&self, kind: ViewKind) -> Option<u32> {
        kind.default_slot(pc::PcTypedDefaultRole::WritableSink)
    }

    /// The reserved slot of a retail fallback selector.
    pub const fn fallback(&self, selector: u8) -> Result<u32, HandleError> {
        match PcFallbackClass::from_selector(selector) {
            Ok(class) => Ok(class.slot()),
            Err(error) => Err(error),
        }
    }

    /// Every typed default in catalog slot order, for the device to write once.
    pub fn entries(&self) -> impl Iterator<Item = TypedNullEntry> + '_ {
        self.view_range().filter_map(|slot| {
            let entry = pc::extended_typed_default_at(slot)?;
            let kind = ViewKind::from_abi(entry.view, entry.component_class)?;
            Some(TypedNullEntry { kind, role: NullRole::from_abi(entry.role), slot })
        })
    }

    /// The reserved range the base and extended typed defaults own.
    pub const fn view_range(&self) -> Range<u32> {
        pc::PC_TYPED_DEFAULT_START..pc::PC_TYPED_DEFAULT_EXT_END
    }
}
