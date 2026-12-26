use std::collections::BTreeMap;

use larp_shader_abi::native::{NativeProgram, ResourceType, RootParam, RootType};

use crate::det::{HashMap, HashSet};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value, operand_reads};
use crate::resource::{Address, Site, Source};

use super::lower::{Readers, is_int_only_consumer, is_type_neutral_passthrough, operand_has_reg};
use super::pc_layout::{PcTableProducer, pc_table_producer};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum BufferClass {
    Float,
    Uint { channels: u8 },
    ViewDefined,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Evidence {
    Neutral,
    Uint,
    Unknown,
    Float,
}

#[derive(Debug, Clone, Copy)]
struct TypedUse {
    evidence: Evidence,
    channels: u8,
}

enum Definition<'a> {
    Phi(&'a [Value]),
    Inst(&'a Inst),
}

pub(super) struct BufferSource<'a> {
    pub(super) site: Site,
    pub(super) source: &'a Source,
}

pub(super) fn is_full_width_typed_buffer(name: &str) -> bool {
    (name.starts_with("buffer_load_format_") || name.starts_with("buffer_store_format_"))
        && !name.contains("_d16")
}

fn channel_count(name: &str) -> u8 {
    match name.rsplit('_').next() {
        Some("x") => 1,
        Some("xy") => 2,
        Some("xyz") => 3,
        _ => 4,
    }
}

fn definitions(p: &Program) -> HashMap<Value, Definition<'_>> {
    let mut defs = HashMap::default();
    for block in &p.blocks {
        for phi in &block.phis {
            defs.insert(phi.value, Definition::Phi(&phi.args));
        }
        for inst in &block.insts {
            for &(_, value) in &inst.writes {
                defs.insert(value, Definition::Inst(inst));
            }
        }
    }
    defs
}

fn operand_values(p: &Program, inst: &Inst) -> Vec<(Reg, Value)> {
    let operands = operand_reads(p, inst);
    inst.reads
        .iter()
        .filter(|(reg, _)| holds_data(*reg) && operands.contains(reg))
        .copied()
        .collect()
}

fn holds_data(reg: Reg) -> bool {
    match reg {
        Reg::V(_) => true,
        Reg::S(code) => !(EXEC..=EXEC + 1).contains(&code),
        Reg::Scc => false,
    }
}

fn converted_result(name: &str) -> Option<Evidence> {
    let target = name.strip_prefix("v_cvt_").or(name.strip_prefix("v_frexp_exp_"))?;
    Some(if target.starts_with('f') && !target.starts_with("flr_") {
        Evidence::Float
    } else if target.starts_with("pk") || target.starts_with("norm") {
        Evidence::Unknown
    } else {
        Evidence::Uint
    })
}

fn written_evidence(inst: &Inst, regs: &[Reg]) -> Evidence {
    let name = inst.name();
    if let Some(evidence) = converted_result(name) {
        return evidence;
    }
    match &inst.fields {
        Fields::Valu(_) | Fields::Sop { .. } => {
            if name.contains("_cmp") || name.ends_with("_b64") {
                Evidence::Neutral
            } else if is_int_only_consumer(inst, regs) {
                Evidence::Uint
            } else if ["_f16", "_f32", "_f64"].iter().any(|s| name.ends_with(s)) {
                Evidence::Float
            } else {
                Evidence::Unknown
            }
        }
        _ if name.starts_with("image_sample") || name.starts_with("image_gather4") => {
            Evidence::Float
        }
        _ if name.starts_with("buffer_atomic_") || name.starts_with("image_atomic_") => {
            Evidence::Uint
        }
        _ => Evidence::Unknown,
    }
}

fn stored_evidence(p: &Program, defs: &HashMap<Value, Definition<'_>>, value: Value) -> Evidence {
    let mut seen = HashSet::default();
    let mut work = vec![value];
    let mut evidence = Evidence::Neutral;
    while let Some(value) = work.pop() {
        if !seen.insert(value) {
            continue;
        }
        let found = match defs.get(&value) {
            None => Evidence::Unknown,
            Some(Definition::Phi(args)) => {
                work.extend(args.iter().copied());
                Evidence::Neutral
            }
            Some(Definition::Inst(inst)) => {
                let operands = operand_values(p, inst);
                let regs: Vec<Reg> = operands.iter().map(|o| o.0).collect();
                if is_type_neutral_passthrough(inst, &regs) {
                    work.extend(operands.iter().map(|o| o.1));
                    Evidence::Neutral
                } else {
                    written_evidence(inst, &regs)
                }
            }
        };
        evidence = evidence.max(found);
        if evidence == Evidence::Float {
            break;
        }
    }
    evidence
}

fn stores_bits_unchanged(inst: &Inst, regs: &[Reg]) -> bool {
    let name = inst.name();
    let raw = ["buffer_store_dword", "flat_store_dword", "global_store_dword", "ds_write_b32"]
        .iter()
        .any(|prefix| name.starts_with(prefix));
    raw && match &inst.fields {
        Fields::Buffer { data: Some(data), .. } | Fields::Flat { data: Some(data), .. } => {
            regs.iter().all(|&r| operand_has_reg(*data, r))
        }
        Fields::Ds { data, .. } => {
            regs.iter().all(|&r| data.iter().any(|&d| operand_has_reg(d, r)))
        }
        _ => false,
    }
}

fn loaded_evidence(p: &Program, readers: &Readers, loaded: &[Value]) -> Evidence {
    let mut seen: HashSet<Value> = loaded.iter().copied().collect();
    let mut work = loaded.to_vec();
    let mut evidence = Evidence::Unknown;
    while let Some(value) = work.pop() {
        for &phi in readers.phis.get(&value).into_iter().flatten() {
            if seen.insert(phi) {
                work.push(phi);
            }
        }
        for &(b, i) in readers.insts.get(&value).into_iter().flatten() {
            let user = &p.blocks[b].insts[i];
            let regs: Vec<Reg> = operand_values(p, user)
                .into_iter()
                .filter_map(|(reg, v)| (v == value).then_some(reg))
                .collect();
            if regs.is_empty() || stores_bits_unchanged(user, &regs) {
                continue;
            }
            if is_type_neutral_passthrough(user, &regs) {
                for &(reg, written) in &user.writes {
                    if matches!(reg, Reg::V(_) | Reg::S(_)) && seen.insert(written) {
                        work.push(written);
                    }
                }
            } else if is_int_only_consumer(user, &regs) {
                evidence = Evidence::Uint;
            } else {
                return Evidence::Float;
            }
        }
    }
    evidence
}

fn typed_use(
    p: &Program,
    readers: &Readers,
    defs: &HashMap<Value, Definition<'_>>,
    inst: &Inst,
) -> Option<TypedUse> {
    let name = inst.name();
    let Fields::Buffer {
        data: Some(Operand::Vector { reg, .. }),
        ..
    } = inst.fields
    else {
        return None;
    };
    if !is_full_width_typed_buffer(name) {
        return None;
    }
    let count = channel_count(name);
    if name.starts_with("buffer_load") {
        let loaded: Vec<Value> = (0..count).filter_map(|k| inst.write(Reg::V(reg + k))).collect();
        return Some(TypedUse {
            evidence: loaded_evidence(p, readers, &loaded),
            channels: if count == 1 { 1 } else { 4 },
        });
    }
    let stored: Vec<Value> = (0..count).filter_map(|k| inst.read(Reg::V(reg + k))).collect();
    let each: Vec<Evidence> = stored.iter().map(|&v| stored_evidence(p, defs, v)).collect();
    let evidence = each.iter().copied().max().unwrap_or(Evidence::Unknown);
    let scalar = stored
        .iter()
        .zip(&each)
        .skip(1)
        .all(|(&v, &e)| v == stored[0] || e == Evidence::Neutral);
    Some(TypedUse {
        evidence: if evidence == Evidence::Neutral { Evidence::Unknown } else { evidence },
        channels: if scalar { 1 } else { 4 },
    })
}

fn picks_from_view_heap(
    layout: &[RootParam],
    scalar: &HashMap<Site, Address>,
    source: &Source,
) -> bool {
    let Source::Loaded { load, .. } = source else {
        return false;
    };
    scalar
        .get(load)
        .and_then(|a| layout.get(a.param))
        .is_some_and(|rp| rp.root == RootType::ResourceHeap)
}

fn is_listed_uint_view(
    native: &NativeProgram,
    producer: PcTableProducer,
    (user_data, dword): (u8, u32),
) -> bool {
    !producer.dynamic
        && u32::from(producer.entry_idx) == dword / 8
        && native.used.iter().any(|u| {
            u.kind == ResourceType::Uav
                && u.root == RootType::Table
                && u.slot == producer.table_slot
                && (u.user_data, u.table_offset_dwords) == (user_data, dword)
        })
}

fn table_use_class(uses: &[TypedUse]) -> BufferClass {
    let floats = uses.iter().any(|u| u.evidence == Evidence::Float);
    let integers = uses.iter().any(|u| u.evidence == Evidence::Uint);
    if floats || !integers {
        return BufferClass::Float;
    }
    BufferClass::Uint {
        channels: uses.iter().map(|u| u.channels).max().unwrap_or(1),
    }
}

pub(super) fn classify_typed_buffers<'a>(
    p: &Program,
    native: &NativeProgram,
    scalar: &HashMap<Site, Address>,
    waterfall_loads: &[Site],
    readers: &Readers,
    sources: impl Iterator<Item = BufferSource<'a>>,
    uint_table_view: Option<(u8, u32)>,
) -> HashMap<Site, BufferClass> {
    let typed: Vec<BufferSource<'a>> = sources
        .filter(|s| is_full_width_typed_buffer(p.blocks[s.site.0].insts[s.site.1].name()))
        .collect();
    let mut classes = HashMap::default();
    if typed.is_empty() {
        return classes;
    }
    let defs = definitions(p);
    let mut tables: BTreeMap<PcTableProducer, (Vec<Site>, Vec<TypedUse>)> = BTreeMap::new();
    for BufferSource { site, source } in typed {
        let Some(found) = typed_use(p, readers, &defs, &p.blocks[site.0].insts[site.1]) else {
            continue;
        };
        if picks_from_view_heap(&native.layout, scalar, source) {
            classes.insert(
                site,
                match found.evidence {
                    Evidence::Float => BufferClass::Float,
                    Evidence::Uint => BufferClass::Uint { channels: found.channels },
                    Evidence::Neutral | Evidence::Unknown => BufferClass::ViewDefined,
                },
            );
            continue;
        }
        let producers: Vec<PcTableProducer> = source
            .leaves()
            .into_iter()
            .filter_map(|leaf| pc_table_producer(&native.layout, scalar, waterfall_loads, leaf, false))
            .collect();
        let direct = matches!(source, Source::Loaded { .. } | Source::Fetched { .. });
        for producer in producers {
            let entry = tables.entry(producer).or_default();
            if direct {
                entry.0.push(site);
            }
            let listed = uint_table_view
                .is_some_and(|view| is_listed_uint_view(native, producer, view));
            entry.1.push(match (listed, direct) {
                (true, _) => TypedUse { evidence: Evidence::Uint, channels: 1 },
                (false, true) => found,
                (false, false) => TypedUse { evidence: Evidence::Float, ..found },
            });
        }
    }
    for (sites, uses) in tables.into_values() {
        let class = table_use_class(&uses);
        classes.extend(sites.into_iter().map(|site| (site, class)));
    }
    classes
}
