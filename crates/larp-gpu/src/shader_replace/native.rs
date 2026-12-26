use std::collections::BTreeMap;
use std::sync::Mutex;

use larp_shader_abi::pc::{
    PC_STATIC_VIEW_SRVS, PcBindingLocation, PcBindingSourceDesc, PcCbvBank, PcCbvBankSource, PcPassBlockAddr,
};

use super::gi_steady;
use crate::shader_cache::pc::PcCachedShader;

pub(crate) type TableEntry = (u8, u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum View {
    Image(TableEntry),
    Raw(TableEntry, PcBindingLocation),
}

pub(crate) struct NativeReplacement {
    pub(crate) file: &'static str,
    pub(crate) dxil: &'static [u8],
    pub(crate) root_blob_sha256: [u8; 32],
    pub(crate) banks: &'static [(PcCbvBank, TableEntry)],
    pub(crate) srvs: &'static [View],
    pub(crate) uavs: &'static [View],
}

const fn pass_word(row: u32, component: u8) -> PcBindingLocation {
    PcBindingLocation::PassIdBlock(PcPassBlockAddr { index: row * 4 + component as u32, row, component })
}

pub(crate) const STEADY: NativeReplacement = NativeReplacement {
    file: "34fb51b8a0312e82.compute.steady.pc.dxil",
    dxil: include_bytes!("../shaders/steady.pc.dxil"),
    root_blob_sha256: [
        0x2e, 0x9d, 0x81, 0x96, 0x05, 0x1d, 0x37, 0xce, 0xfa, 0xaa, 0x9d, 0xe4, 0x76, 0xa9, 0xf7, 0x40, 0x0a, 0x05,
        0x84, 0x44, 0x15, 0x52, 0xe7, 0xa1, 0xc4, 0x21, 0x58, 0xb6, 0x19, 0x90, 0x48, 0xf5,
    ],
    banks: &[
        (PcCbvBank::FrameB0, (0, 120)),
        (PcCbvBank::ViewB1, (0, 123)),
        (PcCbvBank::DrawMaterialB3, (1, 28)),
        (PcCbvBank::PromoB9, (1, 27)),
    ],
    srvs: &[
        View::Image((0, 86)),
        View::Raw((1, 0), pass_word(1, 2)),
        View::Image((0, 56)),
        View::Image((1, 2)),
        View::Image((1, 6)),
        View::Raw((0, 23), PcBindingLocation::InlineRoot { dword: 1 }),
        View::Image((0, 58)),
        View::Image((1, 15)),
        View::Image((0, 65)),
        View::Image((1, 1)),
        View::Image((1, 14)),
        View::Image((1, 4)),
        View::Raw((0, 38), PcBindingLocation::InlineRoot { dword: 4 }),
        View::Image((1, 9)),
        View::Image((1, 7)),
        View::Image((1, 8)),
        View::Image((1, 11)),
        View::Image((0, 80)),
        View::Image((1, 5)),
        View::Image((1, 3)),
        View::Image((1, 13)),
        View::Image((1, 12)),
        View::Image((1, 10)),
    ],
    uavs: &[
        View::Image((1, 23)),
        View::Image((1, 20)),
        View::Image((1, 22)),
        View::Image((1, 21)),
        View::Image((1, 16)),
        View::Image((1, 18)),
        View::Image((1, 17)),
        View::Image((1, 19)),
        View::Image((1, 25)),
        View::Image((1, 24)),
        View::Image((1, 26)),
    ],
};

impl NativeReplacement {
    pub(crate) fn expected_banks(&self) -> [PcCbvBankSource; PcCbvBank::COUNT] {
        let mut sources = [PcCbvBankSource::Unused; PcCbvBank::COUNT];
        for &(bank, (table_slot, entry_idx)) in self.banks {
            sources[bank.as_usize()] = PcCbvBankSource::TableCbv { table_slot, entry_idx };
        }
        sources
    }

    pub(crate) fn expected_views(&self) -> impl Iterator<Item = (u8, View)> {
        let srvs = self.srvs.iter().zip(0u8..);
        let uavs = self.uavs.iter().zip(PC_STATIC_VIEW_SRVS as u8..);
        srvs.chain(uavs).map(|(&view, slot)| (slot, view))
    }

    pub(crate) fn check_interface(&self, shader: &PcCachedShader) -> Result<(), String> {
        if shader.cbv_bank_sources != self.expected_banks() {
            return Err("its constant banks come from other table entries".to_owned());
        }
        let linked = shader.static_views.iter().map(|view| Some((view.slot, linked_view(shader, view)?)));
        if linked.eq(self.expected_views().map(Some)) {
            Ok(())
        } else {
            Err("its static views come from other table entries".to_owned())
        }
    }
}

fn linked_view(shader: &PcCachedShader, view: &larp_shader_abi::pc::PcStaticView) -> Option<View> {
    let source = shader.binding_sources.iter().find(|(id, _)| *id == view.semantic_id)?.1;
    let PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler: false } = source else {
        return None;
    };
    if !view.raw {
        return Some(View::Image((table_slot, entry_idx)));
    }
    let bias = shader.pass_layout.metadata_for(shader.pc_stage, view.semantic_id, 0)?.raw_bias?;
    Some(View::Raw((table_slot, entry_idx), bias))
}

pub(crate) fn candidate(hash: &str, stage: &str) -> Option<&'static NativeReplacement> {
    let embedded = super::entry(hash, stage)?.path == std::path::Path::new(gi_steady::EMBEDDED_1M);
    (embedded && !super::skipped_by_env(hash)).then_some(&STEADY)
}

static BINDS: Mutex<BTreeMap<String, bool>> = Mutex::new(BTreeMap::new());

fn name(hash: &str, stage: &str) -> String {
    format!("{hash}.{stage}")
}

pub(crate) fn record(hash: &str, stage: &str, bound: bool) {
    *BINDS.lock().unwrap_or_else(|e| e.into_inner()).entry(name(hash, stage)).or_default() |= bound;
}

pub(crate) fn is_bound(hash: &str, stage: &str) -> bool {
    BINDS.lock().unwrap_or_else(|e| e.into_inner()).get(&name(hash, stage)).is_some_and(|&bound| bound)
}

pub(crate) fn names(bound: bool) -> Vec<String> {
    let binds = BINDS.lock().unwrap_or_else(|e| e.into_inner());
    binds.iter().filter(|(_, was)| **was == bound).map(|(name, _)| name.clone()).collect()
}
