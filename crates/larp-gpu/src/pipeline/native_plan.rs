use std::collections::BTreeMap;
use std::ops::Range;

use larp_shader_abi::pc::{PcBindingLocation, PcBindingSourceDesc, PcCbvBank};

use super::pc_root::{PcPackPlan, PcPassPipelineMeta};

pub(crate) const TABLES: usize = 4;
pub(crate) const OTHER: usize = TABLES;
pub(crate) const LOOSE: usize = TABLES + 1;

pub(crate) fn table_group(slot: u8) -> usize {
    usize::from(slot).min(OTHER)
}

fn table_bit(slot: u8) -> u8 {
    1 << table_group(slot)
}

#[derive(Default)]
pub(crate) struct NativeTablePlan {
    pub(crate) reads: Range<usize>,
    pub(crate) bindings: Vec<(usize, usize, bool)>,
    pub(crate) banks: Vec<(usize, usize, bool)>,
}

#[derive(Default)]
pub(crate) struct NativePlan {
    pub(crate) reads_tables_mask: u8,
    pub(crate) loose_tables_mask: u8,
    pub(crate) tables: [NativeTablePlan; TABLES],
    pub(crate) binding_captures: Box<[bool]>,
    pub(crate) bank_captures: [bool; PcCbvBank::COUNT],
    pub(crate) partial: bool,
}

impl NativePlan {
    pub(crate) fn new(meta: &PcPassPipelineMeta) -> Self {
        let plan = &meta.plan;
        let mut native = Self { partial: plan.static_table.is_none(), ..Self::default() };
        for (at, read) in plan.reads.iter().enumerate() {
            native.reads_tables_mask |= table_bit(read.table_slot);
            if let Some(table) = native.tables.get_mut(usize::from(read.table_slot)) {
                if table.reads.is_empty() {
                    table.reads.start = at;
                }
                table.reads.end = at + 1;
            }
        }
        for (source, _) in &meta.routes {
            if let PcBindingSourceDesc::RtasView { table_slot, .. } | PcBindingSourceDesc::RtasInstances { table_slot, .. } =
                *source
            {
                native.loose_tables_mask |= table_bit(table_slot);
            }
        }
        native.reads_tables_mask |= native.loose_tables_mask;
        let mut owned = vec![false; plan.reads.len()];
        let mut binding_captures = vec![false; meta.bindings.len()];
        let mut bank_captures = [false; PcCbvBank::COUNT];
        let mut writers = BTreeMap::new();
        for (at, (&read, binding)) in plan.binding_reads.iter().zip(&meta.bindings).enumerate() {
            let group = if read == PcPackPlan::NO_READ {
                LOOSE
            } else {
                let read = read as usize;
                let captures = if let Some(slot) = owned.get_mut(read) && !*slot {
                    *slot = true;
                    true
                } else {
                    false
                };
                binding_captures[at] = captures;
                let group = table_group(plan.reads[read].table_slot);
                if let Some(table) = native.tables.get_mut(group) {
                    table.bindings.push((at, read, captures));
                }
                group
            };
            for location in [
                Some(binding.location),
                binding.metadata.raw_bias,
                binding.metadata.byte_length,
                binding.metadata.stride.map(PcBindingLocation::PassIdBlock),
                binding.metadata.validity_word.map(PcBindingLocation::PassIdBlock),
            ].into_iter().flatten() {
                let word = match location {
                    PcBindingLocation::InlineRoot { dword } => (0, u32::from(dword)),
                    PcBindingLocation::PassIdBlock(at) => (1, at.index),
                    PcBindingLocation::MaterialRow { dword } => (2, dword as u32),
                };
                if writers.insert(word, group).is_some_and(|old| old != group) {
                    native.partial = false;
                }
            }
        }
        for &(bank, read) in &plan.table_banks {
            let captures = if let Some(slot) = owned.get_mut(read) && !*slot {
                *slot = true;
                true
            } else {
                false
            };
            bank_captures[bank] = captures;
            let group = table_group(plan.reads[read].table_slot);
            if let Some(table) = native.tables.get_mut(group) {
                table.banks.push((bank, read, captures));
            }
        }
        native.binding_captures = binding_captures.into();
        native.bank_captures = bank_captures;
        native
    }
}
