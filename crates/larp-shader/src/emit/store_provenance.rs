/// Domain of a fixed descriptor-table UAV write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum StoreKind {
    Buffer,
    Image,
}

/// An upper bound on the stores and atomics a shader can execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreProvenance {
    pub store_flags: u16,
    /// External GPU resources may be accessed even by a shader with no stores.
    pub accesses_resources: bool,
    /// Sorted, unique (root parameter, table dword offset, domain).
    pub written_table_uavs: Vec<(u8, u32, StoreKind)>,
}

impl Default for StoreProvenance {
    fn default() -> Self {
        Self::unknown()
    }
}

impl StoreProvenance {
    pub const STORES_ROOT_UAV: u16 = 1 << 0;
    pub const STORES_FIXED_TABLE_BUF: u16 = 1 << 1;
    pub const STORES_FIXED_TABLE_IMG: u16 = 1 << 2;
    pub const STORES_ROOT_INDEXED_BUF: u16 = 1 << 3;
    pub const STORES_ROOT_INDEXED_IMG: u16 = 1 << 4;
    pub const STORES_DYNAMIC_HEAP_BUF: u16 = 1 << 5;
    pub const STORES_DYNAMIC_HEAP_IMG: u16 = 1 << 6;
    pub const STORES_RAW_MEMORY_ADDR: u16 = 1 << 7;
    pub const HAS_ATOMICS: u16 = 1 << 8;
    /// The host fault ring is a UAV, with no title range to copy back.
    pub const STORES_FAULT_RING: u16 = 1 << 9;
    pub const ALL_FLAGS: u16 = (1 << 10) - 1;

    /// For code whose lack of UAV writes and external resource accesses is known.
    pub fn no_stores() -> Self {
        Self {
            store_flags: 0,
            accesses_resources: false,
            written_table_uavs: Vec::new(),
        }
    }

    pub fn unknown() -> Self {
        Self {
            store_flags: Self::STORES_DYNAMIC_HEAP_BUF
                | Self::STORES_DYNAMIC_HEAP_IMG
                | Self::STORES_RAW_MEMORY_ADDR
                | Self::STORES_ROOT_UAV
                | Self::HAS_ATOMICS,
            accesses_resources: true,
            written_table_uavs: Vec::new(),
        }
    }

    pub fn is_read_only(&self) -> bool {
        self.store_flags == 0
    }

    pub fn writes_any_unknown_buffer(&self) -> bool {
        self.store_flags
            & (Self::STORES_ROOT_INDEXED_BUF
                | Self::STORES_DYNAMIC_HEAP_BUF
                | Self::STORES_RAW_MEMORY_ADDR)
            != 0
    }

    pub fn writes_table_buffer(&self, slot: u8, dword: u32) -> bool {
        self.writes_any_unknown_buffer()
            || self
                .written_table_uavs
                .binary_search(&(slot, dword, StoreKind::Buffer))
                .is_ok()
    }

    pub fn writes_root_uav(&self) -> bool {
        self.store_flags & Self::STORES_ROOT_UAV != 0
    }

    pub fn stores_raw_memory(&self) -> bool {
        self.store_flags & Self::STORES_RAW_MEMORY_ADDR != 0
    }

    pub(super) fn note_table(&mut self, slot: u8, dword: u32, kind: StoreKind) {
        self.store_flags |= match kind {
            StoreKind::Buffer => Self::STORES_FIXED_TABLE_BUF,
            StoreKind::Image => Self::STORES_FIXED_TABLE_IMG,
        };
        self.written_table_uavs.push((slot, dword, kind));
    }

    pub(super) fn note_dynamic(&mut self, kind: StoreKind) {
        self.store_flags |= match kind {
            StoreKind::Buffer => Self::STORES_DYNAMIC_HEAP_BUF,
            StoreKind::Image => Self::STORES_DYNAMIC_HEAP_IMG,
        };
    }

    pub(super) fn merge(&mut self, other: &Self) {
        self.store_flags |= other.store_flags;
        self.accesses_resources |= other.accesses_resources;
        self.written_table_uavs
            .extend_from_slice(&other.written_table_uavs);
    }
}

impl StoreProvenance {
    /// Scan a validated replacement container. LLVM 3.7 names all its
    /// declarations in the module value symbol table. A write declaration
    /// counts even when no reachable call uses it. Heap handles and ambiguous
    /// atomics retain conservative coverage.
    pub fn scan_dxil(bytes: &[u8]) -> Self {
        scan_dxil(bytes).unwrap_or_else(Self::unknown)
    }
}

fn scan_dxil(bytes: &[u8]) -> Option<StoreProvenance> {
    use crate::{Container, DxilProgram, FourCC, ShaderKind};
    use StoreProvenance as Stores;
    let container = Container::parse(bytes).ok()?;
    let program = DxilProgram::parse(container.part(FourCC::DXIL)?.data).ok()?;
    if !program.is_standard_layout()
        || !matches!(
            program.kind,
            ShaderKind::Vertex | ShaderKind::Pixel | ShaderKind::Mesh | ShaderKind::Compute
        )
    {
        return None;
    }
    let psv = container.part(FourCC::PSV0)?.data;
    let word = |at| crate::dxbc::u32_at(psv, at).ok();
    let info_end = usize::try_from(word(0)?).ok()?.checked_add(4)?;
    let count = word(info_end)? as usize;
    let mut root_buffer = false;
    let mut root_image = false;
    let mut raw_memory = false;
    if count != 0 {
        let stride = word(info_end + 4)? as usize;
        let records = psv.get(info_end + 8..)?;
        if stride < 16 || count > records.len() / stride {
            return None;
        }
        for record in records.chunks_exact(stride).take(count) {
            let w = |at| crate::dxbc::u32_at(record, at).ok();
            let (ty, space, first, last) = (w(0)?, w(4)?, w(8)?, w(12)?);
            if !(1..=9).contains(&ty) || first > last {
                return None;
            }
            if ty == 6 {
                let kind = w(16);
                root_image |= kind != Some(10);
                root_buffer |= kind.is_none() || kind == Some(10);
            }
            root_buffer |= (7..=9).contains(&ty);
            raw_memory |= space == super::ROOT_CBV_SPACE
                && ((3..=5).contains(&ty)
                    && (first..=last).contains(&u32::from(super::SLOT_MEMORY))
                    || (6..=9).contains(&ty)
                        && (first..=last).contains(&u32::from(super::SLOT_FAULTS)));
        }
    }

    let names = Bitstream::declarations(program.bitcode)?;
    let mut out = Stores::no_stores();
    let (mut buffer, mut image, mut atomic, mut heap) = (false, false, false, false);
    let mut handles = count != 0;
    for name in &names {
        let op = name.strip_prefix("dx.op.")?.split('.').next()?;
        match op {
            "bufferStore" | "rawBufferStore" | "rawBufferVectorStore" => buffer = true,
            "bufferUpdateCounter" => {
                buffer = true;
                out.store_flags |= Stores::HAS_ATOMICS;
            }
            "textureStore" | "textureStoreSample" => image = true,
            "atomicBinOp" | "atomicCompareExchange" => atomic = true,
            "createHandleFromHeap" => heap = true,
            "annotateHandle" | "createHandle" | "createHandleFromBinding" => handles = true,
            op if known_no_store(op) => {}
            _ => return None,
        }
    }
    out.accesses_resources = heap || handles || atomic || buffer || image;
    if atomic {
        out.store_flags |= Stores::HAS_ATOMICS;
        buffer |= heap || root_buffer || !root_image;
        image |= heap || root_image || !root_buffer;
    }
    if buffer {
        if root_buffer {
            out.store_flags |= Stores::STORES_ROOT_UAV;
        }
        // PSV0 cannot distinguish a root descriptor from a descriptor table.
        out.note_dynamic(StoreKind::Buffer);
        if raw_memory {
            out.store_flags |= Stores::STORES_RAW_MEMORY_ADDR;
        }
    }
    if image {
        out.note_dynamic(StoreKind::Image);
    }
    Some(out)
}

/// DXIL operations whose effects cannot store to a UAV.
pub(super) fn known_no_store(class: &str) -> bool {
    matches!(
        class,
        "abs"
            | "unary"
            | "unaryBits"
            | "binary"
            | "binaryWithCarryOrBorrow"
            | "binaryWithTwoOuts"
            | "tertiary"
            | "quaternary"
            | "dot2"
            | "dot3"
            | "dot4"
            | "dot2AddHalf"
            | "dot4AddPacked"
            | "isSpecialFloat"
            | "bitcastI32toF32"
            | "bitcastF32toI32"
            | "bitcastI16toF16"
            | "bitcastF16toI16"
            | "bitcastI64toF64"
            | "bitcastF64toI64"
            | "makeDouble"
            | "splitDouble"
            | "legacyF32ToF16"
            | "legacyF16ToF32"
            | "legacyDoubleToFloat"
            | "legacyDoubleToSInt32"
            | "legacyDoubleToUInt32"
            | "loadInput"
            | "storeOutput"
            | "storeVertexOutput"
            | "storePrimitiveOutput"
            | "rawBufferLoad"
            | "rawBufferVectorLoad"
            | "vectorReduce"
            | "waveAllOp"
            // Inline traversal changes the local RayQuery and reads the
            // acceleration structure. It invokes no separate shaders.
            | "allocateRayQuery"
            | "rayQuery_Abort"
            | "rayQuery_TraceRayInline"
            | "rayQuery_Proceed"
            | "rayQuery_StateScalar"
            | "rayQuery_StateVector"
            | "rayQuery_StateMatrix"
            | "rayQuery_CommitNonOpaqueTriangleHit"
            | "rayQuery_CommittedTriangleObjectPosition"
            | "bufferLoad"
            | "textureLoad"
            | "getDimensions"
            | "sample"
            | "sampleBias"
            | "sampleLevel"
            | "sampleGrad"
            | "sampleCmp"
            | "sampleCmpLevelZero"
            | "sampleCmpLevel"
            | "textureGather"
            | "textureGatherCmp"
            | "textureGatherRaw"
            | "sampleIndex"
            | "calculateLOD"
            | "checkAccessFullyMapped"
            | "renderTargetGetSampleCount"
            | "renderTargetGetSamplePosition"
            | "texture2DMSGetSamplePosition"
            | "cbufferLoad"
            | "cbufferLoadLegacy"
            | "barrier"
            | "discard"
            | "threadId"
            | "groupId"
            | "threadIdInGroup"
            | "flattenedThreadIdInGroup"
            | "viewID"
            | "coverage"
            | "innerCoverage"
            | "primitiveID"
            | "evalSnapped"
            | "evalSampleIndex"
            | "evalCentroid"
            | "attributeAtVertex"
            | "derivCoarseX"
            | "derivCoarseY"
            | "derivFineX"
            | "derivFineY"
            | "quadOp"
            | "quadReadLaneAt"
            | "waveGetLaneIndex"
            | "waveGetLaneCount"
            | "waveIsFirstLane"
            | "waveActiveOp"
            | "waveActiveBit"
            | "waveAllBitCount"
            | "waveAnyTrue"
            | "waveAllTrue"
            | "waveActiveAllEqual"
            | "waveActiveBallot"
            | "waveReadLaneAt"
            | "waveReadLaneFirst"
            | "wavePrefixOp"
            | "wavePrefixBitCount"
            | "waveMatch"
            | "waveMultiPrefixOp"
            | "waveMultiPrefixBitCount"
            | "setMeshOutputCounts"
            | "emitIndices"
            | "getMeshPayload"
            | "pack4x8"
            | "unpack4x8"
            | "helperLane"
            | "isHelperLane"
    )
}

/// The subset of the LLVM bitstream needed for declarations and their
/// symbols. Blocks unrelated to those records are skipped by their encoded
/// lengths. Malformed or newer layouts produce no proof.
struct Bitstream<'a> {
    bytes: &'a [u8],
    bit: usize,
    end: usize,
}

#[derive(Clone, Copy)]
enum Field {
    Literal(u64),
    Fixed(u8),
    Vbr(u8),
    Array,
    Char6,
    Blob,
}

impl<'a> Bitstream<'a> {
    fn declarations(bytes: &'a [u8]) -> Option<Vec<String>> {
        let mut top = Self {
            bytes,
            bit: 32,
            end: bytes.len().checked_mul(8)?,
        };
        let mut scan = Symbols::default();
        while top.bit < top.end {
            if top.read(2)? != 1 {
                return None;
            }
            let (id, width, mut block) = top.subblock()?;
            match id {
                0 => scan.records(&mut block, width, id)?,
                8 if !scan.module => {
                    scan.module = true;
                    scan.records(&mut block, width, id)?;
                }
                _ => return None,
            }
        }
        if !scan.module || !scan.vst || scan.version != Some(1) {
            return None;
        }
        scan.declarations
            .into_iter()
            .map(|i| scan.names.remove(&i))
            .collect()
    }

    fn read(&mut self, width: u8) -> Option<u64> {
        let end = self.bit.checked_add(usize::from(width))?;
        if end > self.end || width > 32 {
            return None;
        }
        let mut value = 0u64;
        let mut out = 0u32;
        while self.bit < end {
            let at = self.bit % 8;
            let n = (8 - at).min(end - self.bit);
            let bits = u64::from(*self.bytes.get(self.bit / 8)?) >> at;
            value |= (bits & ((1 << n) - 1)) << out;
            self.bit += n;
            out += n as u32;
        }
        Some(value)
    }

    fn vbr(&mut self, width: u8) -> Option<u64> {
        let more = 1u64 << (width - 1);
        let mut value = 0u64;
        for shift in (0..64).step_by(usize::from(width - 1)) {
            let chunk = self.read(width)?;
            let low = chunk & (more - 1);
            if low > u64::MAX >> shift {
                return None;
            }
            value |= low << shift;
            if chunk & more == 0 {
                return Some(value);
            }
        }
        None
    }

    fn align(&mut self) -> Option<()> {
        self.bit = self.bit.checked_add(31)? & !31;
        (self.bit <= self.end).then_some(())
    }

    fn subblock(&mut self) -> Option<(u64, u8, Self)> {
        let id = self.vbr(8)?;
        let width = u8::try_from(self.vbr(4)?)
            .ok()
            .filter(|w| (2..=32).contains(w))?;
        self.align()?;
        let words = usize::try_from(self.read(32)?).ok()?;
        let end = self.bit.checked_add(words.checked_mul(32)?)?;
        if end > self.end {
            return None;
        }
        let block = Self {
            bytes: self.bytes,
            bit: self.bit,
            end,
        };
        self.bit = end;
        Some((id, width, block))
    }

    fn abbrev(&mut self) -> Option<Vec<Field>> {
        let count = usize::try_from(self.vbr(5)?).ok()?;
        if count == 0 || count > 64 {
            return None;
        }
        (0..count)
            .map(|_| {
                if self.read(1)? != 0 {
                    return Some(Field::Literal(self.vbr(8)?));
                }
                Some(match self.read(3)? {
                    tag @ (1 | 2) => {
                        let w = u8::try_from(self.vbr(5)?)
                            .ok()
                            .filter(|w| (tag as u8..=32).contains(w))?;
                        if tag == 1 {
                            Field::Fixed(w)
                        } else {
                            Field::Vbr(w)
                        }
                    }
                    3 => Field::Array,
                    4 => Field::Char6,
                    5 => Field::Blob,
                    _ => return None,
                })
            })
            .collect()
    }

    fn scalar(&mut self, field: Field) -> Option<u64> {
        Some(match field {
            Field::Literal(value) => value,
            Field::Fixed(width) => self.read(width)?,
            Field::Vbr(width) => self.vbr(width)?,
            Field::Char6 => u64::from(
                b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._"
                    [self.read(6)? as usize],
            ),
            Field::Array | Field::Blob => return None,
        })
    }

    fn record(&mut self, fields: Option<&[Field]>, out: &mut Vec<u64>) -> Option<()> {
        out.clear();
        if let Some(mut fields) = fields {
            while let Some((&field, rest)) = fields.split_first() {
                fields = rest;
                match field {
                    Field::Array => {
                        let &[element] = fields else { return None };
                        if matches!(element, Field::Literal(_)) {
                            return None;
                        }
                        let count = self.vbr(6)?;
                        for _ in 0..count {
                            out.push(self.scalar(element)?);
                        }
                        break;
                    }
                    Field::Blob => {
                        if !fields.is_empty() {
                            return None;
                        }
                        let count = usize::try_from(self.vbr(6)?).ok()?;
                        self.align()?;
                        let start = self.bit / 8;
                        let end = start.checked_add(count)?;
                        if end > self.end / 8 {
                            return None;
                        }
                        out.extend(self.bytes.get(start..end)?.iter().map(|&b| u64::from(b)));
                        self.bit = end.checked_mul(8)?;
                        self.align()?;
                    }
                    field => out.push(self.scalar(field)?),
                }
            }
        } else {
            out.push(self.vbr(6)?);
            let count = self.vbr(6)?;
            for _ in 0..count {
                out.push(self.vbr(6)?);
            }
        }
        Some(())
    }
}

#[derive(Default)]
struct Symbols {
    module: bool,
    vst: bool,
    version: Option<u64>,
    value: u64,
    declarations: Vec<u64>,
    names: crate::det::HashMap<u64, String>,
    blockinfo: crate::det::HashMap<u64, Vec<Vec<Field>>>,
}

impl Symbols {
    fn records(&mut self, b: &mut Bitstream<'_>, width: u8, id: u64) -> Option<()> {
        let mut abbrevs = self.blockinfo.get(&id).cloned().unwrap_or_default();
        let mut info_target = None;
        let mut record = Vec::new();
        loop {
            match b.read(width)? {
                0 => {
                    b.align()?;
                    return (b.bit == b.end).then_some(());
                }
                1 => {
                    let (child, width, mut block) = b.subblock()?;
                    match (id, child) {
                        (8, 0) => self.records(&mut block, width, child)?,
                        (8, 14) if !self.vst => {
                            self.vst = true;
                            self.records(&mut block, width, child)?;
                        }
                        (8, 8 | 14) | (0 | 14, _) => return None,
                        _ => {}
                    }
                }
                2 => {
                    let abbrev = b.abbrev()?;
                    if id == 0 {
                        self.blockinfo.entry(info_target?).or_default().push(abbrev);
                    } else {
                        abbrevs.push(abbrev);
                    }
                }
                code => {
                    let fields = if code == 3 {
                        None
                    } else {
                        Some(abbrevs.get((code - 4) as usize)?.as_slice())
                    };
                    b.record(fields, &mut record)?;
                    let (&code, values) = record.split_first()?;
                    match (id, code) {
                        (0, 1) => info_target = values.first().copied(),
                        (0, 2 | 3) => {}
                        (8, 1) => self.version = values.first().copied(),
                        (8, 7) => self.value += 1, // GLOBALVAR
                        (8, 8) => {
                            // FUNCTION
                            if *values.get(2)? != 0 {
                                self.declarations.push(self.value);
                            }
                            self.value += 1;
                        }
                        // Legacy LLVM module metadata records do not add values.
                        (8, 2..=6 | 11 | 12 | 13 | 16 | 17) => {}
                        (14, 1) => {
                            // VST_CODE_ENTRY
                            let (&value, name) = values.split_first()?;
                            let bytes: Vec<u8> = name
                                .iter()
                                .map(|&c| u8::try_from(c).ok())
                                .collect::<Option<_>>()?;
                            if self
                                .names
                                .insert(value, String::from_utf8(bytes).ok()?)
                                .is_some()
                            {
                                return None;
                            }
                        }
                        // Function entries can name a definition, never a declaration.
                        (14, 3) => {}
                        _ => return None,
                    }
                }
            }
        }
    }
}
