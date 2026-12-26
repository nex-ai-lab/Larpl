pub mod container;
pub mod hdr_join;
pub mod layout;
pub mod no_live_quads;
pub mod roots;
pub mod rr;
pub mod sampler;
pub mod settings;
pub mod sites;
pub mod store_provenance;

use crate::native::{HwStage, RootType};

pub use layout::*;
pub use no_live_quads::{learned_no_live_quads_takes, no_live_quads_key, set_learned_no_live_quads};
pub use roots::*;
pub use rr::{
    RR_RAW, RT_OPAQUE_SPATIAL_FILTER, RT_OPAQUE_SPATIAL_FILTER_STD, RT_OPAQUE_TEMPORAL_RESOLVE, RrRaw,
    RrRtBlend, RrStrip, parse_rr_rt_blend, rr_raw, rr_raw as rr_raw_for, rr_rt_blend, rr_strip,
};
pub const RECT_MS_GROUP_RECTS: u32 = 10;
pub const RECT_MS_MAX_GROUPS_X: u32 = 65_535;
pub use sampler::{SamplerWords, StaticSampler, TITLE_SAMPLERS};
pub use settings::{
    CsBank0, cs_bank0, host_is_amd, host_native_16bit, host_nvidia, host_uses_wave32, set_cs_bank0, set_host_amd,
    host_blackwell, native_blackwell_wave32, set_host_blackwell, set_host_max_wave, set_host_native_16bit,
    set_host_nvidia, set_host_nvidia_windows, with_cs_bank0,
};
pub use store_provenance::{StoreKind, StoreProvenance};

/// Automated zero-GS strategy selected for a `TOPO(19)` vertex shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RectVsPlan {
    /// Native `vertsPerTile` `3 -> 6` + `local 3 <-> 4` winding parity rewrite.
    TiledVertsPerTile3To6,
    /// General 3-corner SSA expansion (`vid6 -> rect * 3 + {0,1,2}` + `rect.rs` math).
    ExpandVertexIdGeneral,
    /// Separable-affine IA vertex-buffer VS: zero shader rewrite, host expands VB.
    AffineVertexBuffer,
    /// Ineligible: keep `rect_list_gs`.
    FallbackGs,
}

impl RectVsPlan {
    /// True when the VS itself produces 6 vertices per rectangle (`RectMode::ExpandTriangles`).
    pub const fn expands_in_vs(self) -> bool {
        matches!(self, Self::TiledVertsPerTile3To6 | Self::ExpandVertexIdGeneral)
    }

    pub const fn to_u8(self) -> u8 {
        match self {
            Self::FallbackGs => 0,
            Self::TiledVertsPerTile3To6 => 1,
            Self::ExpandVertexIdGeneral => 2,
            Self::AffineVertexBuffer => 3,
        }
    }

    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::FallbackGs),
            1 => Some(Self::TiledVertsPerTile3To6),
            2 => Some(Self::ExpandVertexIdGeneral),
            3 => Some(Self::AffineVertexBuffer),
            _ => None,
        }
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    /// Possible GPU memory writes in the assembled shader.
    pub store_provenance: StoreProvenance,
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// When true, `static_samplers[n]` binds at its [`TITLE_SAMPLERS`] index instead of `n`.
    pub global_sampler_regs: bool,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword in the table), in order,
    /// whose buffer the shader moves sixteen bits a channel through as
    /// unsigned integers, through an unsigned handle: every access through
    /// the place is a d16
    /// typed access (`buffer_load_format_d16_*`, `buffer_store_format_d16_*`)
    /// or a format load whose result the code reads only as halves, and the
    /// program picks nothing from that table at run time. On the console
    /// those 16 bits move as they are through a 16-bit integer view (the
    /// title's `R16G16B16A16_UINT` and `R16_UINT` buffers) and a 16-bit
    /// float one alike; an unsigned view carries them unchanged, and the
    /// host shows a 16-bit float or signed buffer view at these places as
    /// the unsigned format of the same layout.
    pub half_views: Vec<(u8, u32)>,
    /// The accesses lowered so, for the log.
    pub half_accesses: u32,
    /// A console wave64 compute program run as two host waves of 32 that meet at a group
    /// barrier around its LDS accesses (`lower::Lower::split_lds`): the meetings made, and
    /// those left out where no LDS write can lie since the halves last met
    /// (`lower::lds_left_out`). Zero for every other program.
    pub lds_meetings: [u32; 2],
    /// The tables' constant views the program reads, each one it loads from
    /// a fixed place in a table ([`SLOT_TABLES`]): root parameter, dword of
    /// the view in its table, the end of the bytes it reads there at
    /// offsets fixed in its code, and the number of its reads at offsets
    /// the code computes. For the host's diagnostics: the reads past a
    /// view's size.
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// The table entries (root parameter, entry) whose dword the program
    /// takes as a view's heap slot alone: it reads the view's descriptor as
    /// numbers (its size), or reads or writes the view through a handle that
    /// is no raw shader view's. With
    /// [`EVERY_ENTRY`] for the entry: any entry of the table (it reaches
    /// the table for such a use at a place its code does not fix). At
    /// every other entry the host may name a buffer view's bytes where they
    /// lie in place of a view ([`BYTES_IN_HEAP`]): the program makes only
    /// raw handles of it, which take the dword either way, or none.
    pub slot_views: Vec<(u8, u32)>,
    /// Promoted flat descriptor-table Root CBVs (`W11-FLAT-TABLE-ULDC`):
    /// `(table_root_slot, max_entries_needed)` bound at `b<slot>, space3`.
    pub flat_tables: Vec<(u8, u32)>,
    /// Promoted constant-buffer Root CBVs (`W11-PROMO-CBV-ULDC`):
    /// bound at `b<reg>, space2`.
    pub promo_cbvs: Vec<PromoCbv>,
    /// Static SRV/UAV views promoted to the 1-DW contiguous `space4` table, sorted by `(uav, reg)`.
    pub static_views: Vec<StaticView>,
}

/// The extension marker travels with the selected DXIL (including cache hits
/// and replacements): PSV UAVStructuredWithCounter, u127 space99, StructuredBuffer.
pub fn uses_nvapi_op98(dxil: &[u8]) -> bool {
    fn marker(dxil: &[u8]) -> Option<bool> {
        let container = crate::Container::parse(dxil).ok()?;
        let psv = container.part(crate::FourCC::PSV0)?.data;
        let word = |s: &[u8]| Some(u32::from_le_bytes(s.get(..4)?.try_into().ok()?));
        let table = psv.get(4usize.checked_add(word(psv)? as usize)?..)?;
        let count = word(table)? as usize;
        if count == 0 { return Some(false) }
        let stride = word(table.get(4..)?)? as usize;
        if stride < 24 { return None }
        let records = table.get(8..)?.get(..count.checked_mul(stride)?)?;
        Some(records.chunks_exact(stride).any(|r| {
            [9, sites::NVAPI_SPACE, sites::NVAPI_REGISTER, sites::NVAPI_REGISTER, 12]
                .into_iter().zip(r.chunks_exact(4)).all(|(n, bytes)| word(bytes) == Some(n))
        }))
    }
    marker(dxil).unwrap_or(false)
}

impl HostShader {
    pub fn sampler_register(&self, n: usize) -> u32 {
        if self.global_sampler_regs {
            self.static_samplers[n]
                .title_index()
                .expect("global_sampler_regs only set when every static sampler is in TITLE_SAMPLERS")
        } else {
            n as u32
        }
    }

    pub fn declared_samplers(&self) -> Vec<(u32, StaticSampler)> {
        if self.global_sampler_regs && !self.static_samplers.is_empty() {
            (0..).zip(StaticSampler::title()).collect()
        } else {
            self.static_samplers
                .iter()
                .enumerate()
                .map(|(n, &s)| (self.sampler_register(n), s))
                .collect()
        }
    }
}

/// The entry of [`HostShader::slot_views`] that stands for every entry of
/// its table.
pub const EVERY_ENTRY: u32 = u32::MAX;

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }

    /// Moves every user-data dword back to its [`UserData::sparse`] place, the
    /// layout a program compiled against the uncompacted buffer reads.
    pub fn sparse_user_data(&mut self) {
        for u in &mut self.user_data {
            u.index = u.sparse;
        }
        self.user_data.sort_by_key(|u| u.index);
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer.
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
    /// The dword's place in the user-data buffer before [`dense_user_data`]
    /// packing (`index` when unpacked): the place a replacement compiled
    /// against the unpacked layout reads it from.
    pub sparse: u32,
}

/// The digest D3D12 checks in a DXBC container's header (bytes 4..20): the
/// hash of the container's bytes from 20 on, as translations carry it
/// (`container::hash`). For containers made elsewhere (shader replacement).
pub fn container_digest(container: &[u8]) -> [u8; 16] {
    container::hash(container.get(20..).unwrap_or_default())
}
