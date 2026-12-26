use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use larp_gpu::shader_cache::{self, pc};
use larp_shader::emit::{self, CsBank0, sites};
use larp_shader_abi::emit::{layout, settings};
use larp_shader_abi::pc::{PcPipelineFamily, pc_exact_raw_dword_bounds, pc_raw_check, pc_static_views_enabled};
use serde::{Deserialize, Serialize};

use crate::agility;

const PORTABLE_VIEWS: u32 = 1_000_000;
const UNCAPPED_VIEWS: u32 = 1 << 21;
const RESERVED_VIEWS: u32 = 2 + (1 << 17) + (1 << 18);
const HOST_STATE_DOMAIN: &str = "native-vi-shader-baker host state v1";
const TUNE_TABLE: &str = "LARP_SHADER_TUNE_JSON";
const HDR: &str = "LARP_HDR";
const ANISO_16: &str = "LARP_ANISO_16";
const SINGLE_BANK: &str = "LARP_CS_S23_SINGLE_BANK";
const SINGLE_ROOT: &str = "LARP_CS_SINGLE_ROOT";

#[derive(Debug, Clone, Default)]
pub struct HostOptions<'a> {
    pub profile: &'a str,
    pub tune_table: Option<&'a Path>,
    pub hdr: bool,
    pub no_aniso16: bool,
    pub switches: &'a [String],
    pub inherit_env: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrianglePositionsMode {
    #[serde(alias = "none")]
    Pool,
    Sm610,
    NvapiOp98,
}

impl TrianglePositionsMode {
    fn shader_mode(self) -> sites::TrianglePositions {
        match self {
            Self::Pool => sites::TrianglePositions::Pool,
            Self::Sm610 => sites::TrianglePositions::Sm610,
            Self::NvapiOp98 => sites::TrianglePositions::NvapiOp98,
        }
    }
}

fn on_by_default(switch: &str) -> bool {
    let value = std::env::var(switch).unwrap_or_default();
    !matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
}

fn mesh_shaders_by_default() -> bool {
    true
}

fn portable_views() -> u32 {
    PORTABLE_VIEWS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuProfile {
    pub name: String,
    pub max_wave: u32,
    pub host_nvidia: bool,
    pub host_blackwell: bool,
    pub host_nvidia_windows: bool,
    pub host_amd: bool,
    pub host_native_16bit: bool,
    pub ray_queries: bool,
    pub triangle_positions: TrianglePositionsMode,
    #[serde(default)]
    pub rt_committed_guard: bool,
    #[serde(default = "mesh_shaders_by_default")]
    pub mesh_shaders: bool,
    #[serde(default = "portable_views")]
    pub view_heap_size: u32,
    #[serde(default)]
    pub switches: BTreeMap<String, String>,
}

impl GpuProfile {
    pub fn rtx5090() -> Self {
        Self {
            name: "rtx5090".to_owned(),
            max_wave: 32,
            host_nvidia: true,
            host_blackwell: true,
            host_nvidia_windows: true,
            host_amd: false,
            host_native_16bit: true,
            ray_queries: true,
            triangle_positions: TrianglePositionsMode::NvapiOp98,
            rt_committed_guard: false,
            mesh_shaders: true,
            view_heap_size: PORTABLE_VIEWS,
            switches: BTreeMap::new(),
        }
    }

    pub fn amd_rdna3() -> Self {
        Self {
            name: "amd-rdna3".to_owned(),
            max_wave: 64,
            host_nvidia: false,
            host_blackwell: false,
            host_nvidia_windows: false,
            host_amd: true,
            triangle_positions: TrianglePositionsMode::Pool,
            view_heap_size: UNCAPPED_VIEWS,
            switches: BTreeMap::from([("LARP_OPT_ACTIVE".to_owned(), "W6-MESH-F16-INTRINSIC-SRAM=0".to_owned())]),
            ..Self::rtx5090()
        }
    }

    fn describe_host(&self) {
        emit::set_host_max_wave(self.max_wave);
        emit::set_host_native_16bit(self.host_native_16bit);
        sites::set_host_rt_mode(self.ray_queries, self.triangle_positions.shader_mode(), self.rt_committed_guard);
        emit::set_host_nvidia(self.host_nvidia);
        emit::set_host_blackwell(self.host_blackwell);
        emit::set_host_nvidia_windows(self.host_nvidia_windows);
        emit::set_host_amd(self.host_amd);
        emit::set_cs_bank0(CsBank0::resolve(on_by_default(SINGLE_BANK), on_by_default(SINGLE_ROOT)));
        emit::set_view_heap_limit(self.view_heap_size.saturating_sub(1));
        emit::set_view_title_limit(self.view_heap_size.saturating_sub(RESERVED_VIEWS));
    }
}

#[derive(Debug, Clone)]
pub enum Target {
    ThisPc,
    Offline(GpuProfile),
}

impl Target {
    pub fn parse(profile: &str) -> Result<Self> {
        Ok(match profile {
            "auto" | "default" => Self::ThisPc,
            "rtx5090" | "rtx5090-w2" => Self::Offline(GpuProfile { name: profile.to_owned(), ..GpuProfile::rtx5090() }),
            "amd-rdna3" | "rdna3" => Self::Offline(GpuProfile { name: profile.to_owned(), ..GpuProfile::amd_rdna3() }),
            path => {
                let text = std::fs::read_to_string(path).with_context(|| format!("reading the profile {path}"))?;
                Self::Offline(serde_json::from_str(&text).with_context(|| format!("understanding the profile {path}"))?)
            }
        })
    }

    fn switches(&self) -> BTreeMap<String, String> {
        match self {
            Self::ThisPc => BTreeMap::new(),
            Self::Offline(profile) => profile.switches.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HostKeys {
    pub profile_name: String,
    pub adapter: Option<String>,
    pub record_format: &'static str,
    pub build_digest: String,
    pub host_profile_digest: String,
    pub alias_build: String,
    pub translator_digest: String,
    pub feature_policy: String,
    pub raw_check: String,
    pub exact_raw_dword_bounds: bool,
    pub static_views: bool,
    pub hdr: bool,
    pub aniso16: bool,
    pub switches: BTreeMap<String, String>,
    #[serde(skip)]
    pub sampler: [u8; 32],
    #[serde(skip)]
    pub feature: u64,
}

fn shader_switches(given: &[String]) -> Result<BTreeMap<String, String>> {
    let mut switches = BTreeMap::new();
    for text in given {
        let (name, value) = text.split_once('=').with_context(|| format!("the switch {text} is not NAME=VALUE"))?;
        if larp_shader_abi::SWITCHES.contains(&name) {
            switches.insert(name.to_owned(), value.to_owned());
        }
    }
    Ok(switches)
}

fn prepare_environment(options: &HostOptions<'_>, switches: BTreeMap<String, String>) {
    let inherited: Vec<_> = std::env::vars_os()
        .map(|(name, _)| name)
        .filter(|name| !options.inherit_env && name.to_string_lossy().to_ascii_uppercase().starts_with("LARP_"))
        .collect();
    unsafe {
        for name in inherited {
            std::env::remove_var(name);
        }
        for (name, value) in switches {
            std::env::set_var(name, value);
        }
        if let Some(path) = options.tune_table {
            std::env::set_var(TUNE_TABLE, path);
        }
        if options.hdr {
            std::env::set_var(HDR, "1");
        }
        if options.no_aniso16 {
            std::env::set_var(ANISO_16, "0");
        }
    }
}

fn settle_this_pc() -> Result<agility::GameAdapter> {
    let program = std::env::current_exe().context("finding this program")?;
    agility::select_game_runtime(program.parent().context("this program has no directory")?)?;
    shader_cache::build();
    shader_cache::host_profile();
    let adapter = agility::game_adapter()?;
    ensure!(settings::host_max_wave() > 0, "Direct3D 12 did not start on {}", adapter.name);
    Ok(adapter)
}

fn host_state_digest() -> String {
    let join = larp_shader_abi::emit::hdr_join::settings();
    let state = [
        settings::host_max_wave().to_string(),
        format!("{:?}", settings::cs_bank0()),
        layout::view_heap_limit().to_string(),
        layout::view_title_limit().to_string(),
        emit::shader_opt().to_string(),
        emit::host_float_bits().to_string(),
        format!("{:?}", emit::no_live_quads_key()),
    ];
    let flags = [
        settings::host_nvidia(),
        settings::host_blackwell(),
        settings::host_nvidia_windows(),
        settings::host_is_amd(),
        settings::host_native_16bit(),
        sites::host_ray_queries(),
        sites::nvapi_op98(),
        sites::triangle_positions_6_10(),
        larp_shader_abi::emit::sites::committed_guard(),
        join.join,
        join.vignette_off,
    ];
    let mut hash = blake3::Hasher::new_derive_key(HOST_STATE_DOMAIN);
    for word in state {
        hash.update(&(word.len() as u64).to_le_bytes());
        hash.update(word.as_bytes());
    }
    hash.update(&flags.map(u8::from));
    hash.finalize().to_hex().to_string()
}

fn key_digests(sampler: [u8; 32], feature: u64) -> (String, String) {
    let identity = pc::PcCacheIdentity::current([0; 32], sampler, feature);
    let probe = pc::PcPassKey::new(PcPipelineFamily::Compute, vec![[0; 32]], pc::PcVariant::Stock);
    (pc::pc_link_key(&probe, &identity).to_hex(), pc::pc_alias_key(&[0; 32], 0, &identity).to_hex())
}

pub fn settle(options: &HostOptions<'_>) -> Result<HostKeys> {
    let target = Target::parse(options.profile)?;
    let mut switches = target.switches();
    switches.extend(shader_switches(options.switches)?);
    prepare_environment(options, switches.clone());
    let hdr = larp_gpu::hdr::hdr_enabled();
    let (profile_name, adapter, mesh_shaders) = match target {
        Target::ThisPc => {
            let adapter = settle_this_pc()?;
            ("auto".to_owned(), Some(adapter.name), adapter.mesh_shaders)
        }
        Target::Offline(profile) => {
            if !pc_exact_raw_dword_bounds() {
                bail!("the {} profile describes a Windows PC, and Wine keys its shaders differently; use --profile auto here", profile.name);
            }
            profile.describe_host();
            (profile.name, None, profile.mesh_shaders)
        }
    };
    let sampler = pc::pack_sampler_policy();
    let feature = pc::feature_policy(if mesh_shaders { pc::PC_PACK_MESH_TIER } else { 0 });
    let (build_digest, alias_build) = key_digests(sampler, feature);
    Ok(HostKeys {
        profile_name,
        adapter,
        record_format: crate::records::FORMAT,
        build_digest,
        host_profile_digest: host_state_digest(),
        alias_build,
        translator_digest: blake3::Hash::from_bytes(larp_shader::TRANSLATOR_DIGEST).to_hex().to_string(),
        feature_policy: format!("{feature:#x}"),
        raw_check: format!("{:?}", pc_raw_check()),
        exact_raw_dword_bounds: pc_exact_raw_dword_bounds(),
        static_views: pc_static_views_enabled(),
        hdr,
        aniso16: !options.no_aniso16,
        switches,
        sampler,
        feature,
    })
}
