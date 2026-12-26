use std::collections::HashMap;

use larp_shader_abi::emit::store_provenance::known_no_store;
use larp_shader::{Container, DxilProgram, FourCC};

pub(super) fn may_access_textures(container: &[u8]) -> bool {
    may_reach_textures(inspected_functions(container))
}

fn may_reach_textures(functions: Option<Vec<String>>) -> bool {
    functions.is_none_or(|names| !names.iter().all(|name| operation(name).is_some_and(leaves_textures_alone)))
}

fn operation(name: &str) -> Option<&str> {
    name.strip_prefix(OPERATION)?.split('.').next()
}

fn leaves_textures_alone(op: &str) -> bool {
    if matches!(
        op,
        "bufferStore"
            | "rawBufferStore"
            | "rawBufferVectorStore"
            | "bufferUpdateCounter"
            | "annotateHandle"
            | "createHandle"
            | "createHandleFromBinding"
            | "createHandleFromHeap"
            | "sampleIndex"
    ) {
        return true;
    }
    let reads_texels = op.starts_with("texture") || op.starts_with("sample") || op == "calculateLOD";
    !reads_texels && known_no_store(op)
}

fn inspected_functions(container: &[u8]) -> Option<Vec<String>> {
    let container = Container::parse(container).ok()?;
    let program = DxilProgram::parse(container.part(FourCC::DXIL)?.data).ok()?;
    if !program.is_standard_layout() {
        return None;
    }
    functions_of(program.bitcode)
}

fn functions_of(bitcode: &[u8]) -> Option<Vec<String>> {
    let mut top = Bits { bytes: bitcode, at: 32, end: bitcode.len().checked_mul(8)? };
    let mut module = Module::default();
    while top.at < top.end {
        if top.read(2)? != ENTER_BLOCK {
            return None;
        }
        let mut block = top.block()?;
        match block.id {
            BLOCKINFO => module.walk(&mut block)?,
            MODULE if !module.walked => {
                module.walked = true;
                module.walk(&mut block)?;
            }
            _ => return None,
        }
    }
    module.inspected()
}

const OPERATION: &str = "dx.op.";

const END_BLOCK: u64 = 0;
const ENTER_BLOCK: u64 = 1;
const DEFINE_ABBREV: u64 = 2;
const UNABBREVIATED: u64 = 3;

const BLOCKINFO: u64 = 0;
const MODULE: u64 = 8;
const BODY: u64 = 12;
const SYMBOLS: u64 = 14;

const SET_TARGET: u64 = 1;
const VERSION: u64 = 1;
const GLOBAL: u64 = 7;
const FUNCTION: u64 = 8;
const ENTRY: u64 = 1;

#[derive(Clone, Copy)]
enum Field {
    Literal(u64),
    Fixed(u8),
    Vbr(u8),
    Array,
    Char6,
    Blob,
}

struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
    end: usize,
}

struct Block<'a> {
    id: u64,
    width: u8,
    bits: Bits<'a>,
}

impl<'a> Bits<'a> {
    fn read(&mut self, width: u8) -> Option<u64> {
        let end = self.at.checked_add(usize::from(width))?;
        if width > 32 || end > self.end {
            return None;
        }
        let first = self.at / 8;
        let window = self.bytes.get(first..end.div_ceil(8))?;
        let word = window.iter().rev().fold(0u64, |word, &byte| word << 8 | u64::from(byte));
        let value = word >> (self.at % 8) & ((1u64 << width) - 1);
        self.at = end;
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
        self.at = self.at.checked_add(31)? & !31;
        (self.at <= self.end).then_some(())
    }

    fn block(&mut self) -> Option<Block<'a>> {
        let id = self.vbr(8)?;
        let width = u8::try_from(self.vbr(4)?).ok().filter(|width| (2..=32).contains(width))?;
        self.align()?;
        let words = usize::try_from(self.read(32)?).ok()?;
        let start = self.at;
        let end = start.checked_add(words.checked_mul(32)?)?;
        if end > self.end {
            return None;
        }
        self.at = end;
        Some(Block { id, width, bits: Bits { bytes: self.bytes, at: start, end } })
    }

    fn abbreviation(&mut self) -> Option<Vec<Field>> {
        let count = self.vbr(5)?;
        if !(1..=64).contains(&count) {
            return None;
        }
        (0..count).map(|_| self.field()).collect()
    }

    fn field(&mut self) -> Option<Field> {
        if self.read(1)? != 0 {
            return self.vbr(8).map(Field::Literal);
        }
        match self.read(3)? {
            1 => self.field_width(1).map(Field::Fixed),
            2 => self.field_width(2).map(Field::Vbr),
            3 => Some(Field::Array),
            4 => Some(Field::Char6),
            5 => Some(Field::Blob),
            _ => None,
        }
    }

    fn field_width(&mut self, least: u8) -> Option<u8> {
        u8::try_from(self.vbr(5)?).ok().filter(|width| (least..=32).contains(width))
    }

    fn scalar(&mut self, field: Field) -> Option<u64> {
        const CHAR6: &[u8; 64] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
        match field {
            Field::Literal(value) => Some(value),
            Field::Fixed(width) => self.read(width),
            Field::Vbr(width) => self.vbr(width),
            Field::Char6 => self.read(6).map(|at| u64::from(CHAR6[at as usize])),
            Field::Array | Field::Blob => None,
        }
    }

    fn unabbreviated(&mut self) -> Option<Vec<u64>> {
        let mut record = vec![self.vbr(6)?];
        for _ in 0..self.vbr(6)? {
            record.push(self.vbr(6)?);
        }
        Some(record)
    }

    fn abbreviated(&mut self, fields: &[Field]) -> Option<Vec<u64>> {
        let mut record = Vec::new();
        let mut fields = fields.iter().copied();
        while let Some(field) = fields.next() {
            match field {
                Field::Array => {
                    let element = fields.next().filter(|field| !matches!(field, Field::Literal(_)))?;
                    for _ in 0..self.vbr(6)? {
                        record.push(self.scalar(element)?);
                    }
                }
                Field::Blob => {
                    let count = self.vbr(6)?;
                    self.align()?;
                    for _ in 0..count {
                        record.push(self.read(8)?);
                    }
                    self.align()?;
                }
                scalar => record.push(self.scalar(scalar)?),
            }
        }
        Some(record)
    }
}

struct Function {
    value: u64,
    defined: bool,
}

#[derive(Default)]
struct Module {
    walked: bool,
    named: bool,
    version: Option<u64>,
    values: u64,
    functions: Vec<Function>,
    bodies: usize,
    names: HashMap<u64, String>,
    abbreviations: HashMap<u64, Vec<Vec<Field>>>,
}

impl Module {
    fn inspected(self) -> Option<Vec<String>> {
        let Self { walked, named, version, functions, bodies, mut names, .. } = self;
        let definitions = functions.iter().filter(|function| function.defined).count();
        if !walked || !named || version != Some(1) || definitions == 0 || definitions != bodies {
            return None;
        }
        let mut inspected = Vec::with_capacity(functions.len());
        for Function { value, defined } in functions {
            let name = names.remove(&value)?;
            if !defined || name.starts_with(OPERATION) {
                inspected.push(name);
            }
        }
        names.values().all(|name| !name.starts_with(OPERATION)).then_some(inspected)
    }

    fn walk(&mut self, block: &mut Block<'_>) -> Option<()> {
        let mut abbreviations = self.abbreviations.get(&block.id).cloned().unwrap_or_default();
        let mut target = None;
        loop {
            match block.bits.read(block.width)? {
                END_BLOCK => {
                    block.bits.align()?;
                    return (block.bits.at == block.bits.end).then_some(());
                }
                ENTER_BLOCK => self.enter(block.id, block.bits.block()?)?,
                DEFINE_ABBREV => {
                    let fields = block.bits.abbreviation()?;
                    if block.id == BLOCKINFO {
                        self.abbreviations.entry(target?).or_default().push(fields);
                    } else {
                        abbreviations.push(fields);
                    }
                }
                UNABBREVIATED => {
                    let record = block.bits.unabbreviated()?;
                    self.record(block.id, &record, &mut target)?;
                }
                abbreviated => {
                    let fields = abbreviations.get(usize::try_from(abbreviated - 4).ok()?)?;
                    let record = block.bits.abbreviated(fields)?;
                    self.record(block.id, &record, &mut target)?;
                }
            }
        }
    }

    fn enter(&mut self, parent: u64, mut child: Block<'_>) -> Option<()> {
        match (parent, child.id) {
            (MODULE, BLOCKINFO) => self.walk(&mut child),
            (MODULE, SYMBOLS) if !self.named => {
                self.named = true;
                self.walk(&mut child)
            }
            (MODULE, SYMBOLS | MODULE) => None,
            (MODULE, BODY) => {
                self.bodies += 1;
                Some(())
            }
            (MODULE, _) => Some(()),
            _ => None,
        }
    }

    fn record(&mut self, block: u64, record: &[u64], target: &mut Option<u64>) -> Option<()> {
        const NAMES: std::ops::RangeInclusive<u64> = 2..=3;
        let (&code, values) = record.split_first()?;
        match (block, code) {
            (BLOCKINFO, SET_TARGET) => *target = values.first().copied(),
            (BLOCKINFO, code) if NAMES.contains(&code) => {}
            (MODULE, VERSION) if self.version.is_none() => self.version = Some(*values.first()?),
            (MODULE, GLOBAL) => self.values += 1,
            (MODULE, FUNCTION) => {
                let defined = match *values.get(2)? {
                    0 => true,
                    1 => false,
                    _ => return None,
                };
                self.functions.push(Function { value: self.values, defined });
                self.values += 1;
            }
            (MODULE, 2..=6 | 11..=13 | 16 | 17) => {}
            (SYMBOLS, ENTRY) => {
                let (&value, name) = values.split_first()?;
                let name = name.iter().map(|&unit| u8::try_from(unit).ok()).collect::<Option<_>>()?;
                if self.names.insert(value, String::from_utf8(name).ok()?).is_some() {
                    return None;
                }
            }
            (SYMBOLS, 3) => {}
            _ => return None,
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLASS_DOWN: &[u8] = include_bytes!("../../../larp-ui-d3d12/dxil/glass_down.dxil");
    const RESOLVE: &[u8] = include_bytes!("../../../larp-ui-d3d12/dxil/resolve.dxil");
    const BUFFER_READS: &[u8] = include_bytes!("../../tests/fixtures/mesh_multidraw/mesh_multidraw_ms.dxil");
    const NO_RESOURCES: &[u8] = include_bytes!("../../tests/fixtures/mesh_multidraw/mesh_multidraw_ps.dxil");

    fn classes(container: &[u8]) -> Vec<String> {
        let names = inspected_functions(container).expect("a readable module");
        let mut classes: Vec<_> = names.iter().map(|name| operation(name).expect(name).to_owned()).collect();
        classes.sort();
        classes.dedup();
        classes
    }

    #[test]
    fn dxil_ops_open_textures_lists_every_declared_operation() {
        assert_eq!(classes(NO_RESOURCES), ["loadInput", "storeOutput"]);
        assert_eq!(
            classes(GLASS_DOWN),
            ["cbufferLoadLegacy", "createHandle", "groupId", "sampleLevel", "textureStore", "threadIdInGroup"]
        );
        assert_eq!(
            classes(RESOLVE),
            ["binary", "cbufferLoadLegacy", "createHandle", "dot3", "textureLoad", "textureStore", "threadId", "unary"]
        );
    }

    #[test]
    fn dxil_ops_open_textures_stay_for_texture_and_atomic_shaders() {
        assert!(!may_access_textures(NO_RESOURCES));
        assert!(may_access_textures(GLASS_DOWN));
        assert!(may_access_textures(RESOLVE));
        assert!(classes(BUFFER_READS).iter().any(|op| op == "atomicBinOp"));
        assert!(may_access_textures(BUFFER_READS));
    }

    #[test]
    fn dxil_ops_open_textures_stay_when_the_module_cannot_be_read() {
        assert!(may_access_textures(&[]));
        for cut in [4, 64, NO_RESOURCES.len() / 2, NO_RESOURCES.len() - 4] {
            assert!(may_access_textures(&NO_RESOURCES[..cut]), "cut at {cut}");
        }
    }

    #[test]
    fn dxil_ops_open_textures_know_buffer_operations_by_name() {
        let buffers = ["bufferLoad", "bufferStore", "rawBufferLoad", "rawBufferStore", "bufferUpdateCounter"];
        assert!(buffers.into_iter().all(leaves_textures_alone));
        let textures = [
            "textureLoad", "textureStore", "textureStoreSample", "textureGather", "textureGatherRaw", "sample", "sampleBias",
            "sampleLevel", "sampleGrad", "sampleCmp", "sampleCmpLevelZero", "calculateLOD", "atomicBinOp",
            "atomicCompareExchange", "writeSamplerFeedback", "traceRay", "aNameAddedLater",
        ];
        assert!(!textures.into_iter().any(leaves_textures_alone));
    }

    #[test]
    fn dxil_ops_open_textures_allow_get_dimensions_of_any_resource_as_it_reads_only_the_descriptor() {
        assert!(leaves_textures_alone("getDimensions"));
    }

    #[derive(Default)]
    struct Writer(Vec<bool>);

    impl Writer {
        fn fixed(&mut self, value: u64, width: u32) {
            self.0.extend((0..width).map(|bit| value >> bit & 1 != 0));
        }

        fn vbr(&mut self, mut value: u64, width: u32) {
            let more = 1 << (width - 1);
            while value >= more {
                self.fixed(value & (more - 1) | more, width);
                value >>= width - 1;
            }
            self.fixed(value, width);
        }

        fn align(&mut self) {
            self.0.resize(self.0.len().next_multiple_of(32), false);
        }

        fn record(&mut self, code: u64, values: &[u64]) {
            self.fixed(UNABBREVIATED, 2);
            for value in [code, values.len() as u64].iter().chain(values) {
                self.vbr(*value, 6);
            }
        }

        fn block(&mut self, id: u64, write: impl FnOnce(&mut Self)) {
            self.fixed(ENTER_BLOCK, 2);
            self.vbr(id, 8);
            self.vbr(2, 4);
            self.align();
            let mut inner = Self::default();
            write(&mut inner);
            inner.fixed(END_BLOCK, 2);
            inner.align();
            self.fixed(inner.0.len() as u64 / 32, 32);
            self.0.append(&mut inner.0);
        }

        fn bytes(&self) -> Vec<u8> {
            self.0.chunks(8).map(|bits| bits.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit))).collect()
        }
    }

    const DEFINED: u64 = 0;
    const DECLARED: u64 = 1;
    const MAIN: (u64, &str) = (0, "main");
    const STORE_OUTPUT: (u64, &str) = (1, "dx.op.storeOutput.f32");
    const TEXTURE_LOAD: (u64, &str) = (1, "dx.op.textureLoad.f32");

    fn module(versions: &[u64], functions: &[u64], bodies: usize, names: &[(u64, &str)]) -> Vec<u8> {
        let mut top = Writer::default();
        top.fixed(0xDEC0_4342, 32);
        top.block(MODULE, |module| {
            for &version in versions {
                module.record(VERSION, &[version]);
            }
            for &kind in functions {
                module.record(FUNCTION, &[0, 0, kind, 0]);
            }
            for _ in 0..bodies {
                module.block(BODY, |_| {});
            }
            module.block(SYMBOLS, |symbols| {
                for &(value, name) in names {
                    let entry: Vec<_> = std::iter::once(value).chain(name.bytes().map(u64::from)).collect();
                    symbols.record(ENTRY, &entry);
                }
            });
        });
        top.bytes()
    }

    #[test]
    fn dxil_ops_open_textures_read_whole_modules_with_and_without_operations() {
        assert_eq!(functions_of(&module(&[1], &[DEFINED], 1, &[MAIN])), Some(vec![]));
        let stores = functions_of(&module(&[1], &[DEFINED, DECLARED], 1, &[MAIN, STORE_OUTPUT]));
        assert_eq!(stores, Some(vec![STORE_OUTPUT.1.to_owned()]));
        assert!(!may_reach_textures(Some(vec![])) && !may_reach_textures(stores));
        assert!(may_reach_textures(functions_of(&module(&[1], &[DEFINED, DECLARED], 1, &[MAIN, TEXTURE_LOAD]))));
    }

    #[test]
    fn dxil_ops_open_textures_inspect_an_operation_marked_as_a_definition() {
        let marked = functions_of(&module(&[1], &[DEFINED, DEFINED], 2, &[MAIN, TEXTURE_LOAD]));
        assert_eq!(marked, Some(vec![TEXTURE_LOAD.1.to_owned()]));
        assert!(may_reach_textures(marked));
    }

    #[test]
    fn dxil_ops_open_textures_stay_for_modules_whose_records_disagree() {
        let both = [MAIN, STORE_OUTPUT];
        let malformed = [
            ("no functions or symbols", module(&[1], &[], 0, &[])),
            ("no definition", module(&[1], &[DECLARED], 0, &[(0, STORE_OUTPUT.1)])),
            ("a definition with no body", module(&[1], &[DEFINED, DECLARED], 0, &both)),
            ("a body with no definition", module(&[1], &[DEFINED, DECLARED], 2, &both)),
            ("a declaration marked as a definition", module(&[1], &[DEFINED, DEFINED], 1, &both)),
            ("neither a definition nor a declaration", module(&[1], &[DEFINED, 2], 1, &both)),
            ("no version", module(&[], &[DEFINED, DECLARED], 1, &both)),
            ("two versions", module(&[1, 1], &[DEFINED, DECLARED], 1, &both)),
            ("a definition with no name", module(&[1], &[DEFINED, DECLARED], 1, &[STORE_OUTPUT])),
            ("a declaration with no name", module(&[1], &[DEFINED, DECLARED], 1, &[MAIN])),
            ("an operation that is no function", module(&[1], &[DEFINED], 1, &[MAIN, TEXTURE_LOAD])),
        ];
        for (name, bitcode) in malformed {
            assert_eq!(functions_of(&bitcode), None, "{name}");
        }
        assert!(may_reach_textures(None));
    }
}
