use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex};

use larp_shader_abi::pc::{PcCbvBank, PcCbvBankSource, PcPipelineFamily};

use super::host::{Plan, RectMode, Stage, ZeroGsRectPolicy};
use super::pc_root::{PcPassPipelineMeta, verify_pc_dxil_bindings_abi};
use super::{Shader, Translated};
use crate::shader_cache::pc::{self as cache, PcCacheError, PcCachedShader, PcPassKey, PcVariant};
use crate::shader_replace::native::{self, NativeReplacement};
use crate::shader_replace::pc_abi::{PcReplacementManifest, validate_pc_replacement_dxil};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PcBuildError {
    Unsupported(&'static str),
    PackOnlyMiss,
    Translate(String),
    Abi(String),
}

impl fmt::Display for PcBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(why) => write!(f, "no PC pipeline for {why}"),
            Self::PackOnlyMiss => write!(f, "PC pass missing from the shader pack"),
            Self::Translate(why) => write!(f, "PC translation failed: {why}"),
            Self::Abi(why) => write!(f, "PC pass refused by the universal root ABI: {why}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PcPolicies {
    pub(crate) sampler: [u8; 32],
    pub(crate) feature: u64,
}

impl PcPolicies {
    pub(crate) fn current(mesh_shaders: bool) -> Self {
        let (sampler, feature) = cache::live_policies(mesh_shaders, crate::nvapi::qualify_rt_positions);
        Self { sampler, feature }
    }
}

pub(crate) struct PcPass {
    pub(crate) key: PcPassKey,
    pub(crate) shaders: Vec<PcCachedShader>,
    pub(crate) meta: Arc<PcPassPipelineMeta>,
    pub(crate) uses_nvapi_op98: bool,
    pub(crate) policies: PcPolicies,
}

impl PcPass {
    pub(crate) fn native(&self) -> bool {
        larp_shader::emit::sites::nvapi_op98() && self.uses_nvapi_op98
    }

    pub(crate) fn dxil(&self, index: usize) -> &[u8] {
        self.shaders.get(index).map_or(&[][..], |shader| &shader.dxil)
    }

    pub(crate) fn blob_name(&self, kind: &str, state: &str) -> String {
        let code: Vec<&[u8]> = self.shaders.iter().map(|shader| &shader.dxil[..]).collect();
        super::blobs::name_pc(kind, &self.meta, &code, state, self.policies.feature, Some(u64::from(self.key.variant.tag())))
    }
}

pub(crate) fn pass_family(stages: &[&str]) -> Result<PcPipelineFamily, PcBuildError> {
    cache::pass_family_of(stages)
        .ok_or(PcBuildError::Unsupported("stages other than compute, vertex(+pixel) or mesh(+pixel)"))
}

pub(crate) fn ordered(shaders: &[Arc<Shader>]) -> Result<(PcPipelineFamily, Vec<Arc<Shader>>), PcBuildError> {
    let ordered: Vec<Arc<Shader>> = cache::PC_PASS_STAGE_ORDER
        .iter()
        .flat_map(|stage| shaders.iter().filter(move |shader| shader.stage == *stage))
        .cloned()
        .collect();
    if ordered.len() != shaders.len() {
        return Err(PcBuildError::Unsupported("stages other than compute, vertex(+pixel) or mesh(+pixel)"));
    }
    let names: Vec<&str> = ordered.iter().map(|shader| shader.stage).collect();
    Ok((pass_family(&names)?, ordered))
}

pub(crate) fn pass_key(family: PcPipelineFamily, shaders: &[Arc<Shader>], variant: PcVariant) -> PcPassKey {
    let containers: Vec<&[u8]> = shaders.iter().map(|shader| &*shader.container).collect();
    PcPassKey::for_pass(family, &containers, variant)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PcRectRequest {
    pub(crate) policy: ZeroGsRectPolicy,
    pub(crate) auto_zero_gs: bool,
    pub(crate) rect_list: bool,
    pub(crate) mesh_rects: bool,
}

pub(crate) fn rect_candidates(family: PcPipelineFamily, request: Option<PcRectRequest>) -> Vec<(PcVariant, RectMode)> {
    let Some(request) = request.filter(|r| family == PcPipelineFamily::Graphics && r.policy != ZeroGsRectPolicy::Off)
    else {
        return Vec::new();
    };
    let mut made = Vec::new();
    if request.auto_zero_gs {
        made.push((PcVariant::RectExpand, RectMode::ExpandTriangles));
        made.push((PcVariant::RectExpandVertexBuffer, RectMode::ExpandVertexBuffer));
    }
    if request.rect_list {
        if request.policy == ZeroGsRectPolicy::MeshShader && request.mesh_rects {
            made.push((PcVariant::RectMesh, RectMode::MeshShader));
        }
        made.push((PcVariant::RectListExpand, RectMode::ExpandTriangles));
    }
    made
}

pub(crate) fn pass_meta(shaders: &[PcCachedShader]) -> Result<PcPassPipelineMeta, PcBuildError> {
    let first = shaders.first().ok_or(PcBuildError::Abi("a pass with no stages".to_owned()))?;
    let mut banks = [PcCbvBankSource::Unused; PcCbvBank::COUNT];
    for shader in shaders {
        for (bank, (merged, &source)) in PcCbvBank::ALL.into_iter().zip(banks.iter_mut().zip(&shader.cbv_bank_sources)) {
            if source == PcCbvBankSource::Unused {
                continue;
            }
            if *merged != PcCbvBankSource::Unused && *merged != source {
                return Err(PcBuildError::Abi(format!("stages source {bank:?} from {merged:?} and {source:?}")));
            }
            *merged = source;
        }
    }
    let words = shaders.iter().flat_map(|shader| shader.pass_cbv_words.iter().copied()).collect();
    let sources = shaders.iter().flat_map(|shader| shader.binding_sources.iter().copied()).collect();
    PcPassPipelineMeta::from_pass_layout(
        &first.pass_layout,
        shaders.iter().any(|shader| shader.uses_hdr_layer_cbv),
        shaders.iter().any(|shader| shader.uses_rect_draw_cbv),
        first.identity.sampler_policy_hash,
    )
    .and_then(|meta| meta.with_compiler_metadata(banks, words, sources))
    .and_then(|meta| meta.with_constant_reads(shaders))
    .map_err(|e| PcBuildError::Abi(format!("{e:?}")))
}

fn finish(key: &PcPassKey, shaders: Vec<PcCachedShader>, policies: &PcPolicies) -> Result<PcPass, PcBuildError> {
    if shaders.len() != key.stage_hashes.len() {
        return Err(PcBuildError::Abi(format!("{} stages for a pass of {}", shaders.len(), key.stage_hashes.len())));
    }
    let mut uses_nvapi_op98 = false;
    for shader in &shaders {
        shader.identity.validate_against_runtime().map_err(|e| PcBuildError::Abi(e.to_string()))?;
        if shader.identity.sampler_policy_hash != policies.sampler {
            return Err(PcBuildError::Abi(PcCacheError::SamplerPolicyMismatch.to_string()));
        }
        if shader.identity.device_feature_policy != policies.feature {
            return Err(PcBuildError::Abi(PcCacheError::DeviceFeaturePolicyMismatch.to_string()));
        }
        if shader.pass_layout != shaders[0].pass_layout || shader.identity.link_hash != shader.pass_layout.link_hash {
            return Err(PcBuildError::Abi(PcCacheError::LinkHashMismatch.to_string()));
        }
        if !cache::stage_fits(key.family, shader.stage) {
            return Err(PcBuildError::Abi(format!("a {:?} stage in a {:?} pass", shader.stage, key.family)));
        }
        let audit = verify_pc_dxil_bindings_abi(&shader.dxil).map_err(PcBuildError::Abi)?;
        audit.check_promotions(&shader.pass_layout, shader.pc_stage, &shader.cbv_bank_sources)
            .map_err(PcBuildError::Abi)?;
        audit.check_static_views(shader.shader_hash, &shader.static_views).map_err(PcBuildError::Abi)?;
        uses_nvapi_op98 |= audit.uses_nvapi_op98;
    }
    let meta = Arc::new(pass_meta(&shaders)?);
    crate::draw::pc_pass::record_pc_pass_placement(&meta);
    Ok(PcPass { key: key.clone(), shaders, meta, uses_nvapi_op98, policies: *policies })
}

pub(crate) fn quad_masked(pass: &PcPass, quad: &PcPass) -> Option<PcPass> {
    let [first, _] = &pass.shaders[..] else { return None };
    let [_, masked] = &quad.shaders[..] else { return None };
    let links = pass.key.family == quad.key.family
        && pass.meta.link_hash == quad.meta.link_hash
        && pass.meta.routing_digest == quad.meta.routing_digest
        && pass.meta.cbv_bank_sources == quad.meta.cbv_bank_sources
        && pass.meta.uses_hdr_layer_cbv == quad.meta.uses_hdr_layer_cbv
        && pass.policies == quad.policies;
    links.then(|| PcPass {
        key: quad.key.clone(),
        shaders: vec![first.clone(), masked.clone()],
        meta: pass.meta.clone(),
        uses_nvapi_op98: pass.uses_nvapi_op98 || quad.uses_nvapi_op98,
        policies: pass.policies,
    })
}

fn generated_quad_ps(pass: &PcPass, quad: &PcPass) -> Option<Vec<u8>> {
    let ([_], [ps]) = (&pass.shaders[..], &quad.shaders[..]) else { return None };
    let links = ps.stage == larp_shader::HwStage::Ps
        && pass.key.family == quad.key.family
        && pass.meta.link_hash == quad.meta.link_hash
        && pass.meta.routing_digest == quad.meta.routing_digest
        && pass.policies == quad.policies;
    links.then(|| ps.dxil.clone())
}

pub(crate) enum PcQuadPass {
    Title(PcPass),
    Generated(Vec<u8>),
}

pub(crate) fn resolve_quad(
    ordered: &[Arc<Shader>],
    family: PcPipelineFamily,
    pass: &PcPass,
    resolve: impl FnOnce(PcPassKey) -> Option<Arc<PcPass>>,
) -> Option<PcQuadPass> {
    let variant = pass.key.variant.quad_masked()?;
    let quad = resolve(pass_key(family, ordered, variant))?;
    let made = match ordered {
        [_] => generated_quad_ps(pass, &quad).map(PcQuadPass::Generated),
        _ => quad_masked(pass, &quad).map(PcQuadPass::Title),
    };
    if made.is_none() {
        let hash = ordered.iter().map(|shader| shader.hash.as_str()).collect::<Vec<_>>().join("+");
        tracing::warn!(
            hash,
            variant = pass.key.variant.name(),
            quad = variant.name(),
            "pc quad mask variant: links differently from its pipeline"
        );
    }
    made
}

pub(crate) fn resolve_with<T>(
    key: &PcPassKey,
    hash: &str,
    policies: &PcPolicies,
    lookup: impl FnOnce() -> Result<Vec<PcCachedShader>, PcCacheError>,
    translate: Option<T>,
    store: impl FnOnce(&[PcCachedShader]) -> Result<(), PcCacheError>,
) -> Result<PcPass, PcBuildError>
where
    T: FnOnce() -> Result<Vec<PcCachedShader>, String>,
{
    match lookup().map_err(PcBuildError::from).and_then(|shaders| finish(key, shaders, policies)) {
        Ok(pass) => {
            if super::shader_pack_only_enabled() {
                super::PACK_ONLY_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(pass);
        }
        Err(PcBuildError::Translate(_) | PcBuildError::PackOnlyMiss) => {}
        Err(error) => tracing::warn!(hash, variant = key.variant.name(), %error, "pc pass: cached entry refused"),
    }
    let Some(translate) = translate else {
        return Err(PcBuildError::PackOnlyMiss);
    };
    let pass = finish(key, translate().map_err(PcBuildError::Translate)?, policies)?;
    if let Err(error) = store(&pass.shaders) {
        tracing::warn!(hash, variant = key.variant.name(), %error, "pc pass: not stored in the shader cache");
    }
    Ok(pass)
}

impl From<PcCacheError> for PcBuildError {
    fn from(error: PcCacheError) -> Self {
        match error {
            PcCacheError::AliasMissing | PcCacheError::CacheUnavailable => Self::PackOnlyMiss,
            other => Self::Abi(other.to_string()),
        }
    }
}

pub(crate) fn admit_replacement(
    hash: &str,
    stage: &str,
    shader: &mut PcCachedShader,
    candidate: Option<&NativeReplacement>,
) -> bool {
    let Some(candidate) = candidate else {
        if crate::shader_replace::has_active_replacement(hash, stage) {
            tracing::info!(hash, stage, "pc pass: the replacement has no universal-root build, the translation binds");
            native::record(hash, stage, false);
        }
        return false;
    };
    let admitted = check_replacement(hash, stage, shader, candidate);
    native::record(hash, stage, admitted.is_ok());
    match admitted {
        Ok(()) => {
            shader.dxil = candidate.dxil.to_vec();
            tracing::info!(hash, stage, file = candidate.file, "pc pass: replacement active, its universal-root build binds");
            true
        }
        Err(why) => {
            tracing::warn!(hash, stage, file = candidate.file, why, "pc pass: replacement refused, the translation binds");
            false
        }
    }
}

fn check_replacement(
    hash: &str,
    stage: &str,
    shader: &PcCachedShader,
    candidate: &NativeReplacement,
) -> Result<(), String> {
    let link_hash = Some(shader.identity.link_hash);
    let manifest = PcReplacementManifest {
        root_blob_sha256: candidate.root_blob_sha256,
        ..PcReplacementManifest::current(link_hash, false)
    };
    let audit = validate_pc_replacement_dxil(hash, stage, candidate.dxil, &manifest, link_hash)
        .map_err(|error| error.to_string())?;
    if audit.uses_hdr_layer_cbv != shader.uses_hdr_layer_cbv || audit.uses_rect_draw_cbv != shader.uses_rect_draw_cbv {
        return Err("it binds other root constants than the translation".to_owned());
    }
    candidate.check_interface(shader)?;
    audit.dxil_audit.check_promotions(&shader.pass_layout, shader.pc_stage, &shader.cbv_bank_sources)?;
    audit.dxil_audit.check_static_views(shader.shader_hash, &shader.static_views)
}

type PassMemo = HashMap<(PcPassKey, PcPolicies), Option<Arc<PcPass>>>;

static PASSES: LazyLock<Mutex<PassMemo>> = LazyLock::new(Default::default);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PcMiss {
    Record,
    Quiet,
}

fn records_miss(miss: PcMiss, made: &Result<PcPass, PcBuildError>) -> bool {
    miss == PcMiss::Record && matches!(made, Err(PcBuildError::PackOnlyMiss))
}

pub(crate) fn resolve(shaders: &[Arc<Shader>], key: PcPassKey, policies: &PcPolicies) -> Option<Arc<PcPass>> {
    resolve_as(shaders, key, policies, PcMiss::Record)
}

pub(crate) fn probe(shaders: &[Arc<Shader>], key: PcPassKey, policies: &PcPolicies) -> Option<Arc<PcPass>> {
    resolve_as(shaders, key, policies, PcMiss::Quiet)
}

fn resolve_as(shaders: &[Arc<Shader>], key: PcPassKey, policies: &PcPolicies, miss: PcMiss) -> Option<Arc<PcPass>> {
    let memo_key = (key, *policies);
    if let Some(made) = PASSES.lock().unwrap_or_else(|e| e.into_inner()).get(&memo_key) {
        return made.clone();
    }
    let key = &memo_key.0;
    let hash = shaders.iter().map(|shader| shader.hash.as_str()).collect::<Vec<_>>().join("+");
    let made = resolve_with(
        key,
        &hash,
        policies,
        || cache::lookup_pc_pass_counted(key, policies.sampler, policies.feature, miss == PcMiss::Record),
        translator(shaders, key, policies),
        |made| cache::store_pc_pass(key, made),
    );
    if records_miss(miss, &made) {
        super::record_pack_only_miss(&hash, key.variant.name(), "pc_pass_missing");
    }
    let made = match made {
        Ok(mut pass) => {
            for (shader, pc) in shaders.iter().zip(&mut pass.shaders) {
                let candidate = (key.variant == PcVariant::Stock)
                    .then(|| native::candidate(&shader.hash, shader.stage))
                    .flatten();
                admit_replacement(&shader.hash, shader.stage, pc, candidate);
            }
            Some(Arc::new(pass))
        }
        Err(error) => {
            if miss == PcMiss::Quiet {
                tracing::debug!(hash, variant = key.variant.name(), %error, "pc pass: variant unavailable");
            } else {
                tracing::warn!(hash, variant = key.variant.name(), %error, "pc pass: no pipeline");
            }
            None
        }
    };
    PASSES.lock().unwrap_or_else(|e| e.into_inner()).entry(memo_key).or_insert(made).clone()
}

#[cfg(feature = "runtime-shader-compiler")]
fn translator<'a>(
    shaders: &'a [Arc<Shader>],
    key: &'a PcPassKey,
    policies: &'a PcPolicies,
) -> Option<impl FnOnce() -> Result<Vec<PcCachedShader>, String> + 'a> {
    if super::shader_pack_only_enabled() {
        return None;
    }
    Some(move || translate_pass(shaders, key, policies))
}

#[cfg(not(feature = "runtime-shader-compiler"))]
fn translator(
    _shaders: &[Arc<Shader>],
    _key: &PcPassKey,
    _policies: &PcPolicies,
) -> Option<fn() -> Result<Vec<PcCachedShader>, String>> {
    None
}

#[cfg(feature = "runtime-shader-compiler")]
fn translate_pass(shaders: &[Arc<Shader>], key: &PcPassKey, policies: &PcPolicies) -> Result<Vec<PcCachedShader>, String> {
    let containers: Vec<&[u8]> = shaders.iter().map(|shader| &*shader.container).collect();
    cache::translate_pc_pass(key, &containers, policies.sampler, policies.feature)
}

pub(crate) fn translated(shader: &Shader, pc: &PcCachedShader) -> Translated {
    use larp_shader::{Container, FourCC};
    let programs = Container::parse(&shader.container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
        .unwrap_or_default();
    let host = crate::shader_cache::pc_host_shader(pc.stage, pc.dxil.clone(), pc.store_provenance.clone());
    let mut made = super::native_half(host, programs, None);
    made.packed_shifts = false;
    made.seal_dxil(true);
    made
}

pub(crate) fn stage(shader: &Arc<Shader>, pc: &PcCachedShader, meta: &PcPassPipelineMeta) -> Stage {
    let made = translated(shader, pc);
    let picks_textures = meta.access_summary.uses_legacy_mirror && super::dxil_ops::may_access_textures(&pc.dxil);
    let plan = Plan::from_pc_meta(meta, made.stores, made.stores_by_address, pc.store_provenance.clone(), picks_textures);
    Stage {
        shader: shader.clone(),
        user_data: None,
        const_user_data: Vec::new(),
        root_cbvs: Vec::new(),
        flat_tables: Vec::new(),
        promo_cbvs: Vec::new(),
        static_views: Vec::new(),
        static_views_param: None,
        promo_window: false,
        canon_unused_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        walks_listed: false,
        heap_structures: false,
        quad: false,
        layer_constants: None,
        nvapi_extn_param: None,
        fallback: false,
        specialized: Some(Arc::new(made)),
        plan,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use larp_shader::HwStage;
    use larp_shader_abi::emit::store_provenance::StoreProvenance;
    use larp_shader_abi::pc::{
        PcAccessFlags, PcBindingMetadataNeeds, PcBindingSourceDesc, PcCbvBankSpan, PcComponentType,
        PcPassCbvWordDesc, PcPassCbvWordKind, PcPassLayout, PcProgramLayout, PcResourceAccess, PcResourceShape,
        PcStage, empty_cbv_banks,
    };

    use super::*;
    use crate::pipeline::catalog::ContainerBytes;
    use crate::pipeline::pc_root::synthetic_pc_dxil_for_test;

    fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
        Arc::new(Shader {
            lighting: Default::default(),
            stage,
            hash: blake3::hash(bytes).to_hex()[..16].to_owned(),
            cull: false,
            shadow: false,
            flicker_foliage: false,
            flicker_transform: false,
            container: ContainerBytes::Owned(Arc::from(bytes)),
            translated: OnceLock::new(),
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
        })
    }

    fn layout(family: PcPipelineFamily, stage: PcStage, writes: bool) -> PcPassLayout {
        let spec = larp_shader_abi::pc::PcBindingSpec {
            semantic_id: 0x0200_0001,
            array_element: 0,
            producer_id: 1,
            access: if writes { PcResourceAccess::ReadWrite } else { PcResourceAccess::ReadOnly },
            shape: PcResourceShape::BufferRaw,
            comp_type: PcComponentType::U32,
            comp_count: 1,
            stride: 0,
            comparison: false,
            statically_addressed: false,
            metadata: PcBindingMetadataNeeds { byte_length: true, ..PcBindingMetadataNeeds::NONE },
        };
        let mut banks = empty_cbv_banks();
        banks[PcCbvBank::PassB2 as usize] = PcCbvBankSpan::new(PcCbvBank::PassB2, 0, 256).unwrap();
        let flags = if writes { PcAccessFlags::WRITES_UAV } else { PcAccessFlags::NONE };
        let prog = PcProgramLayout::build_with_manifest(family, stage, 0, vec![spec], banks, flags).expect("program layout");
        PcPassLayout::link(family, 0, &[prog]).expect("pass layout")
    }

    fn cached(family: PcPipelineFamily, stage: PcStage, hw: HwStage, policies: &PcPolicies) -> PcCachedShader {
        let pass_layout = layout(family, stage, family == PcPipelineFamily::Compute);
        PcCachedShader {
            identity: cache::PcCacheIdentity::current(pass_layout.link_hash, policies.sampler, policies.feature),
            stage: hw,
            pc_stage: stage,
            family,
            variant: 0,
            shader_hash: 0x1234,
            dxil: synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 4, 4)]),
            pass_layout,
            uses_hdr_layer_cbv: false,
            uses_rect_draw_cbv: false,
            rect_mesh: false,
            wave_size: None,
            store_provenance: StoreProvenance::default(),
            cbv_bank_sources: PcCbvBank::ALL.map(|bank| match bank {
                    PcCbvBank::PassB2 => PcCbvBankSource::PassUserData,
                    _ => PcCbvBankSource::Unused,
                }),
            pass_cbv_words: Vec::new(),
            static_views: Vec::new(),
            bank_reads: Default::default(),
            constant_reads: Vec::new(),
            keyed_constant_reads: Vec::new(),
            raw_srv_min: Vec::new(),
            raw_srv_zero_tail: Vec::new(),
            binding_sources: vec![(0x0200_0001, PcBindingSourceDesc::TableEntryRawAlias { table_slot: 0, entry_idx: 1 })],
        }
    }

    fn policies() -> PcPolicies {
        PcPolicies { sampler: cache::sampler_policy(false), feature: cache::pack_feature_policy() }
    }

    fn no_translate() -> Option<fn() -> Result<Vec<PcCachedShader>, String>> {
        None
    }

    #[test]
    fn pass_family_covers_compute_graphics_and_mesh_and_refuses_the_rest() {
        assert_eq!(pass_family(&["compute"]), Ok(PcPipelineFamily::Compute));
        assert_eq!(pass_family(&["vertex"]), Ok(PcPipelineFamily::Graphics));
        assert_eq!(pass_family(&["vertex", "pixel"]), Ok(PcPipelineFamily::Graphics));
        assert_eq!(pass_family(&["mesh"]), Ok(PcPipelineFamily::Mesh));
        assert_eq!(pass_family(&["mesh", "pixel"]), Ok(PcPipelineFamily::Mesh));
        for refused in [&["pixel"][..], &["compute", "pixel"], &["mesh", "vertex"], &["vertex", "pixel", "pixel"], &[]] {
            assert!(matches!(pass_family(refused), Err(PcBuildError::Unsupported(_))), "{refused:?}");
        }
    }

    #[test]
    fn ordered_puts_the_first_stage_before_pixel_and_keys_by_container() {
        let ps = shader("pixel", b"pixel-container");
        let vs = shader("vertex", b"vertex-container");
        let (family, stages) = ordered(&[ps.clone(), vs.clone()]).expect("graphics pass");
        assert_eq!(family, PcPipelineFamily::Graphics);
        assert_eq!(stages.iter().map(|s| s.stage).collect::<Vec<_>>(), ["vertex", "pixel"]);
        let key = pass_key(family, &stages, PcVariant::Stock);
        assert_eq!(
            key.stage_hashes,
            vec![*blake3::hash(b"vertex-container").as_bytes(), *blake3::hash(b"pixel-container").as_bytes()]
        );
        assert_eq!(key, pass_key(family, &ordered(&[vs, ps]).unwrap().1, PcVariant::Stock));
        assert!(ordered(&[shader("geometry", b"gs")]).is_err());
    }

    #[test]
    fn pack_only_miss_fails_closed_without_translating_or_storing() {
        let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[b"cs"], PcVariant::Stock);
        let stored = std::cell::Cell::new(false);
        let made = resolve_with(
            &key,
            "00000000000000cs",
            &policies(),
            || Err(PcCacheError::AliasMissing),
            no_translate(),
            |_| {
                stored.set(true);
                Ok(())
            },
        );
        assert!(matches!(made, Err(PcBuildError::PackOnlyMiss)));
        assert!(!stored.get());
    }

    #[test]
    fn pack_hit_loads_without_translating() {
        let p = policies();
        let shader = cached(PcPipelineFamily::Compute, PcStage::Cs, HwStage::Cs, &p);
        let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[b"cs"], PcVariant::Stock);
        let made = resolve_with(
            &key,
            "cs",
            &p,
            || Ok(vec![shader.clone()]),
            Some(|| -> Result<Vec<PcCachedShader>, String> { panic!("a pack hit translates nothing") }),
            |_| panic!("a pack hit stores nothing"),
        )
        .expect("pack hit");
        assert_eq!(made.shaders, vec![shader.clone()]);
        assert_eq!(made.meta.to_pass_layout(), shader.pass_layout);
        assert_eq!(*made.meta, shader.pipeline_meta().unwrap());

        let before = super::super::pack_only_counts().0;
        let prev = super::super::TEST_PACK_ONLY_OVERRIDE.replace(Some(true));
        let hit = resolve_with(&key, "cs", &p, || Ok(vec![shader]), no_translate(), |_| unreachable!());
        super::super::TEST_PACK_ONLY_OVERRIDE.set(prev);
        hit.expect("cache hit in pack-only mode");
        assert!(super::super::pack_only_counts().0 > before);
    }

    #[test]
    fn legacy_or_mismatched_pack_entries_are_retranslated_or_refused() {
        let p = policies();
        let good = cached(PcPipelineFamily::Compute, PcStage::Cs, HwStage::Cs, &p);
        let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[b"cs"], PcVariant::Stock);
        let refused = resolve_with(&key, "cs", &p, || Err(PcCacheError::LegacyFormatRejected), no_translate(), |_| Ok(()));
        assert!(matches!(refused, Err(PcBuildError::PackOnlyMiss)));
        let mut legacy_dxil = good.clone();
        legacy_dxil.dxil = synthetic_pc_dxil_for_test(6, 6, &[(4, 1, 252, 252)]);
        let stored = std::cell::Cell::new(0);
        let made = resolve_with(
            &key,
            "cs",
            &p,
            || Ok(vec![legacy_dxil.clone()]),
            Some(|| Ok(vec![good.clone()])),
            |made| {
                assert_eq!(made, std::slice::from_ref(&good));
                stored.set(stored.get() + 1);
                Ok(())
            },
        )
        .expect("retranslated");
        assert_eq!(made.shaders, vec![good.clone()]);
        assert_eq!(stored.get(), 1);
        let translated_legacy = resolve_with(&key, "cs", &p, || Err(PcCacheError::AliasMissing), Some(|| Ok(vec![legacy_dxil.clone()])), |_| panic!("refused translations are not stored"));
        assert!(matches!(translated_legacy, Err(PcBuildError::Abi(_))));
    }

    #[test]
    fn finish_refuses_policy_link_and_stage_mismatches() {
        let p = policies();
        let good = cached(PcPipelineFamily::Compute, PcStage::Cs, HwStage::Cs, &p);
        let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[b"cs"], PcVariant::Stock);
        assert!(finish(&key, vec![good.clone()], &p).is_ok());
        let aniso = PcPolicies { sampler: cache::sampler_policy(true), ..p };
        assert!(matches!(finish(&key, vec![good.clone()], &aniso), Err(PcBuildError::Abi(_))));
        let other_device = PcPolicies { feature: cache::feature_policy(0), ..p };
        assert!(matches!(finish(&key, vec![good.clone()], &other_device), Err(PcBuildError::Abi(_))));
        let mut mislinked = good.clone();
        mislinked.identity.link_hash = [7; 32];
        assert!(matches!(finish(&key, vec![mislinked], &p), Err(PcBuildError::Abi(_))));
        let graphics = PcPassKey::of_containers(PcPipelineFamily::Graphics, &[b"cs"], PcVariant::Stock);
        assert!(matches!(finish(&graphics, vec![good.clone()], &p), Err(PcBuildError::Abi(_))));
        assert!(matches!(finish(&key, vec![good.clone(), good], &p), Err(PcBuildError::Abi(_))));
    }

    #[test]
    fn graphics_and_mesh_single_stage_passes_finish() {
        let p = policies();
        for (family, stage, hw) in [
            (PcPipelineFamily::Graphics, PcStage::Vs, HwStage::Vs),
            (PcPipelineFamily::Mesh, PcStage::Ms, HwStage::Ms),
        ] {
            let key = PcPassKey::of_containers(family, &[b"first"], PcVariant::Stock);
            let pass = finish(&key, vec![cached(family, stage, hw, &p)], &p).expect("single stage pass");
            assert_eq!(pass.meta.family, family);
            assert_eq!(pass.dxil(1), &[] as &[u8]);
        }
    }

    #[test]
    fn pso_blob_names_split_on_abi_link_policy_and_variant() {
        let p = policies();
        let shader = cached(PcPipelineFamily::Compute, PcStage::Cs, HwStage::Cs, &p);
        let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[b"cs"], PcVariant::Stock);
        let pass = finish(&key, vec![shader.clone()], &p).unwrap();
        let base = pass.blob_name("compute", "");
        assert_eq!(base, finish(&key, vec![shader.clone()], &p).unwrap().blob_name("compute", ""));
        let raw = finish(&key.with_variant(PcVariant::RrRaw { keep: 0x444 }), vec![shader.clone()], &p).unwrap();
        assert_ne!(raw.blob_name("compute", ""), base);
        let other_device = PcPolicies { feature: cache::feature_policy(0), ..p };
        let mut moved = shader.clone();
        moved.identity.device_feature_policy = other_device.feature;
        assert_ne!(finish(&key, vec![moved], &other_device).unwrap().blob_name("compute", ""), base);
        let mut relinked = pass.meta.as_ref().clone();
        relinked.link_hash = [9; 32];
        assert_ne!(super::super::blobs::name_pc("compute", &relinked, &[&shader.dxil], "", p.feature, Some(0)), base);
        assert_ne!(pass.blob_name("graphics", ""), base);
        assert_ne!(pass.blob_name("compute", "cull 2"), base);
        let legacy = super::super::blobs::name_with_hdr_mode(
            "compute",
            super::super::pc_root::universal_pc_root_blob(),
            &[&shader.dxil],
            "",
            false,
            None,
        );
        assert_ne!(legacy, base);
    }

    fn steady_translation(policies: &PcPolicies) -> PcCachedShader {
        use larp_shader_abi::pc::{PcBindingSpec, PcStaticView};

        let mut sources = Vec::new();
        let mut views = Vec::new();
        let mut specs = Vec::new();
        for (slot, view) in native::STEADY.expected_views() {
            let ((table_slot, entry_idx), raw) = match view {
                native::View::Image(entry) => (entry, false),
                native::View::Raw(entry, _) => (entry, true),
            };
            let semantic_id = (1 << 24) | (u32::from(table_slot) << 15) | u32::from(entry_idx);
            let writes = u32::from(slot) >= larp_shader_abi::pc::PC_STATIC_VIEW_SRVS;
            sources.push((semantic_id, PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler: false }));
            views.push(PcStaticView { slot, raw, semantic_id });
            specs.push(PcBindingSpec {
                semantic_id,
                array_element: 0,
                producer_id: semantic_id,
                access: if writes { PcResourceAccess::ReadWrite } else { PcResourceAccess::ReadOnly },
                shape: if raw { PcResourceShape::BufferRaw } else { PcResourceShape::Texture2D },
                comp_type: if raw { PcComponentType::None } else { PcComponentType::F32 },
                comp_count: if raw { 0 } else { 4 },
                stride: 0,
                comparison: false,
                statically_addressed: true,
                metadata: PcBindingMetadataNeeds { byte_length: raw, raw_bias: raw, ..PcBindingMetadataNeeds::NONE },
            });
        }
        let promotion = larp_shader_abi::pc::PcPromotion {
            table_slot: 1,
            entry_idx: 27,
            reach: 480,
            stages: 1 << PcStage::Cs as u8,
        };
        let mut banks = empty_cbv_banks();
        for (bank, bytes) in [(PcCbvBank::FrameB0, 768), (PcCbvBank::ViewB1, 2560), (PcCbvBank::DrawMaterialB3, 768)] {
            banks[bank as usize] = PcCbvBankSpan::new(bank, 0, bytes).unwrap();
        }
        banks[PcCbvBank::PromoB9 as usize] =
            PcCbvBankSpan { promotion: Some(promotion), bank: PcCbvBank::PromoB9, byte_offset: 0, byte_len: 512 };
        let family = PcPipelineFamily::Compute;
        let program =
            PcProgramLayout::build_with_manifest(family, PcStage::Cs, 0, specs, banks, PcAccessFlags::WRITES_UAV).unwrap();
        let pass_layout = PcPassLayout::link(family, 0, &[program]).unwrap();
        PcCachedShader {
            identity: cache::PcCacheIdentity::current(pass_layout.link_hash, policies.sampler, policies.feature),
            shader_hash: 0x34fb_51b8_a031_2e82,
            pass_layout,
            cbv_bank_sources: native::STEADY.expected_banks(),
            static_views: views,
            binding_sources: sources,
            ..cached(family, PcStage::Cs, HwStage::Cs, policies)
        }
    }

    #[test]
    fn replacements_without_a_universal_root_build_keep_the_translation() {
        crate::shader_replace::open().unwrap();
        let mut shader = cached(PcPipelineFamily::Compute, PcStage::Cs, HwStage::Cs, &policies());
        let stock = shader.dxil.clone();
        assert!(!admit_replacement("00000000000000aa", "compute", &mut shader, None));
        assert_eq!(shader.dxil, stock);
        assert!(!native::is_bound("00000000000000aa", "compute"));
    }

    #[test]
    fn the_steady_resolve_binds_natively_and_is_reported_bound() {
        crate::shader_replace::open().unwrap();
        let (hash, stage) = ("34fb51b8a0312e82", "compute");
        let mut shader = steady_translation(&policies());
        let candidate = native::candidate(hash, stage).expect("the embedded steady resolve is on by default");
        assert!(admit_replacement(hash, stage, &mut shader, Some(candidate)));
        assert_eq!(shader.dxil, native::STEADY.dxil);
        assert!(native::is_bound(hash, stage));
        assert_eq!(
            crate::shader_replace::lookup_replace_file(hash, stage, true).as_deref(),
            Some(native::STEADY.file)
        );
        assert!(crate::shader_replace::snapshot().native_bound.contains(&"34fb51b8a0312e82.compute".to_owned()));
    }

    #[test]
    fn a_replacement_that_does_not_fit_the_linked_pass_is_refused_and_reported_as_a_fallback() {
        let stage = "compute";
        let refuses = |hash: &str, shader: &mut PcCachedShader, candidate: &NativeReplacement| {
            let stock = shader.dxil.clone();
            assert!(!admit_replacement(hash, stage, shader, Some(candidate)), "{hash}");
            assert_eq!(shader.dxil, stock, "{hash}");
            assert_eq!(crate::shader_replace::lookup_replace_file(hash, stage, true), None, "{hash}");
            assert!(crate::shader_replace::snapshot().native_fallback.contains(&format!("{hash}.{stage}")));
        };
        let p = policies();

        let mut swapped_views = steady_translation(&p);
        let first = swapped_views.static_views[2].semantic_id;
        swapped_views.static_views[2].semantic_id = swapped_views.static_views[3].semantic_id;
        swapped_views.static_views[3].semantic_id = first;
        refuses("00000000000000b1", &mut swapped_views, &native::STEADY);

        let mut without_static_views = steady_translation(&p);
        without_static_views.static_views.clear();
        refuses("00000000000000b2", &mut without_static_views, &native::STEADY);

        let mut other_bank = steady_translation(&p);
        other_bank.cbv_bank_sources[PcCbvBank::FrameB0.as_usize()] =
            PcCbvBankSource::TableCbv { table_slot: 0, entry_idx: 121 };
        refuses("00000000000000b3", &mut other_bank, &native::STEADY);

        let mut other_bias = steady_translation(&p);
        let camera = other_bias.static_views[1].semantic_id;
        let binding = other_bias.pass_layout.bindings.iter_mut().find(|b| b.key.semantic_id == camera).unwrap();
        binding.metadata.raw_bias = binding.metadata.byte_length;
        refuses("00000000000000b4", &mut other_bias, &native::STEADY);

        let legacy = synthetic_pc_dxil_for_test(6, 6, &[(4, 1, 252, 252)]);
        let legacy = NativeReplacement { dxil: legacy.leak(), ..native::STEADY };
        refuses("00000000000000b5", &mut steady_translation(&p), &legacy);

        let other_root = NativeReplacement { root_blob_sha256: [0; 32], ..native::STEADY };
        refuses("00000000000000b6", &mut steady_translation(&p), &other_root);
    }

    #[test]
    fn the_steady_resolve_makes_a_pipeline_on_the_universal_root() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12PipelineState, ID3D12RootSignature,
        };
        let Some(host) = crate::host::host() else { return };
        let make = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
            let root: ID3D12RootSignature =
                unsafe { host.device.CreateRootSignature(0, super::super::pc_root::universal_pc_root_blob()) }?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root)),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let made = unsafe { host.device.CreateComputePipelineState(&desc) };
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            made
        };
        make(native::STEADY.dxil).expect("the steady resolve on the universal root");
        assert!(make(include_bytes!("../shaders/steady.1m.dxil")).is_err(), "the heap build needs another root");
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn the_steady_resolve_fits_the_translated_title_program() {
        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR") else { return };
        let bytes = std::fs::read(std::path::PathBuf::from(corpus).join("34fb51b8a0312e82.dxbc")).unwrap();
        let p = policies();
        let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[&bytes], PcVariant::Stock);
        let title_banks = larp_shader::emit::CsBank0::resolve(true, true);
        let made = larp_shader::emit::with_cs_bank0(title_banks, || {
            cache::translate_pc_pass(&key, &[&bytes], p.sampler, p.feature)
        })
        .unwrap();
        let mut pass = finish(&key, made, &p).unwrap();
        assert_eq!(check_replacement("34fb51b8a0312e82", "compute", &pass.shaders[0], &native::STEADY), Ok(()));
        assert!(admit_replacement("34fb51b8a0312e82", "compute", &mut pass.shaders[0], Some(&native::STEADY)));
        assert_eq!(pass.dxil(0), native::STEADY.dxil);
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn the_current_frame_distant_shadow_programs_are_admitted_by_the_universal_root() {
        use larp_shader::emit;
        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(std::path::PathBuf::from) else { return };
        let p = policies();
        for program in crate::pipeline::DISTANT_CURRENT_PROGRAMS {
            let bytes = std::fs::read(corpus.join(format!("{program:016x}.dxbc"))).unwrap();
            let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[&bytes], PcVariant::RrDistantCurrent);
            let made = cache::translate_pc_pass(&key, &[&bytes], p.sampler, p.feature).unwrap();
            assert!(made[0].pipeline_meta().is_ok(), "{program:016x}");
            let pass = finish(&key, made, &p).unwrap_or_else(|why| panic!("{program:016x}: {why}"));
            assert!(pass.meta.bindings.iter().all(|b| pass.meta.binding_source(b.key.semantic_id).is_some()));

            let tag = PcVariant::RrDistantCurrent.layout_tag();
            let extracted = emit::extract_pc_program(&bytes, tag).unwrap();
            let unpatched = emit::link_pc_pass(extracted.family, tag, &[&extracted]).unwrap();
            let plan = emit::distant_shadow::translate(&bytes, &unpatched).unwrap();
            let mismatched = PcCachedShader::from_translate_plan(&plan, p.sampler, p.feature).unwrap();
            let refused = format!("{:?}", mismatched.pipeline_meta().err());
            assert!(refused.contains("binding 0x1008000 has no source"), "{program:016x}: {refused}");
        }
    }

    #[test]
    fn pc_stages_carry_their_dxil_and_explicit_plan() {
        let p = policies();
        let cs = shader("compute", b"not-a-console-container");
        let pc = cached(PcPipelineFamily::Compute, PcStage::Cs, HwStage::Cs, &p);
        let meta = pc.pipeline_meta().unwrap();
        let made = stage(&cs, &pc, &meta);
        assert_eq!(made.translated().dxil_bytes(&cs).as_deref(), Some(&pc.dxil[..]));
        assert!(made.translated().host.static_samplers.is_empty());
        assert!(!made.plan.needs_t252 && made.plan.flat_tables.is_empty() && made.plan.promo_cbvs.is_empty());
        assert!(made.plan.stores);
        assert!(made.user_data.is_none() && made.root_cbvs.is_empty() && made.nvapi_extn_param.is_none());
    }

    #[test]
    fn rect_candidates_follow_the_zero_gs_order_and_need_a_graphics_pass() {
        use PcVariant::{RectExpand, RectExpandVertexBuffer, RectListExpand, RectMesh};
        let request = |policy, auto_zero_gs, rect_list, mesh_rects| {
            Some(PcRectRequest { policy, auto_zero_gs, rect_list, mesh_rects })
        };
        let graphics = PcPipelineFamily::Graphics;
        assert_eq!(
            rect_candidates(graphics, request(ZeroGsRectPolicy::MeshShader, true, true, true)),
            vec![
                (RectExpand, RectMode::ExpandTriangles),
                (RectExpandVertexBuffer, RectMode::ExpandVertexBuffer),
                (RectMesh, RectMode::MeshShader),
                (RectListExpand, RectMode::ExpandTriangles),
            ]
        );
        assert_eq!(
            rect_candidates(graphics, request(ZeroGsRectPolicy::MeshShader, false, true, false)),
            vec![(RectListExpand, RectMode::ExpandTriangles)]
        );
        assert_eq!(
            rect_candidates(graphics, request(ZeroGsRectPolicy::ExpandTriangles, false, true, true)),
            vec![(RectListExpand, RectMode::ExpandTriangles)]
        );
        assert_eq!(
            rect_candidates(graphics, request(ZeroGsRectPolicy::ExpandTriangles, true, false, true)),
            vec![(RectExpand, RectMode::ExpandTriangles), (RectExpandVertexBuffer, RectMode::ExpandVertexBuffer)]
        );
        assert!(rect_candidates(graphics, request(ZeroGsRectPolicy::ExpandTriangles, false, false, true)).is_empty());
        assert!(rect_candidates(graphics, request(ZeroGsRectPolicy::Off, true, true, true)).is_empty());
        assert!(rect_candidates(graphics, None).is_empty());
        for family in [PcPipelineFamily::Compute, PcPipelineFamily::Mesh] {
            assert!(rect_candidates(family, request(ZeroGsRectPolicy::MeshShader, true, true, true)).is_empty());
        }
    }

    #[test]
    fn rect_mesh_passes_key_and_finish_as_mesh_passes_and_probes_record_no_miss() {
        let (family, stages) =
            ordered(&[shader("pixel", b"pixel-container"), shader("vertex", b"vertex-container")]).unwrap();
        let stock = pass_key(family, &stages, PcVariant::Stock);
        let mesh = pass_key(family, &stages, PcVariant::RectMesh);
        assert_eq!(mesh.family, PcPipelineFamily::Mesh);
        assert_eq!(mesh.stage_hashes, stock.stage_hashes);
        for variant in [PcVariant::RectExpand, PcVariant::RectListExpand, PcVariant::RectExpandVertexBuffer] {
            assert_eq!(pass_key(family, &stages, variant), stock.with_variant(variant));
        }
        let p = policies();
        let mut ms = cached(PcPipelineFamily::Mesh, PcStage::Ms, HwStage::Ms, &p);
        ms.uses_rect_draw_cbv = true;
        ms.rect_mesh = true;
        let mut ps = ms.clone();
        ps.stage = HwStage::Ps;
        ps.pc_stage = PcStage::Ps;
        ps.uses_rect_draw_cbv = false;
        ps.rect_mesh = false;
        let pass = finish(&mesh, vec![ms.clone(), ps.clone()], &p).expect("rect mesh pass");
        assert!(pass.meta.uses_rect_draw_cbv);
        let unkeyed = stock.with_variant(PcVariant::RectMesh);
        assert!(matches!(finish(&unkeyed, vec![ms, ps], &p), Err(PcBuildError::Abi(_))));

        let miss: Result<PcPass, PcBuildError> = Err(PcBuildError::PackOnlyMiss);
        assert!(records_miss(PcMiss::Record, &miss));
        assert!(!records_miss(PcMiss::Quiet, &miss));
        assert!(!records_miss(PcMiss::Record, &Err(PcBuildError::Translate("refused".to_owned()))));
        assert!(!records_miss(PcMiss::Record, &Ok(pass)));
    }

    fn word(index: u32, stage: PcStage) -> PcPassCbvWordDesc {
        PcPassCbvWordDesc { index, stage, slot: 2, root_kind: PcPassCbvWordKind::Constants, dword: index }
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn program(container: &[u8]) -> u64 {
        u64::from_be_bytes(blake3::hash(container).as_bytes()[..8].try_into().expect("8 bytes"))
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn warm_pack_quad_misses_respect_pack_only_and_survive_reopen() {
        const VS: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/rect-vs.dxbc");
        const PS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ps-flat-mixed16.bin");
        const CHILD: &str = "LARP_TEST_PC_QUAD_PACK";
        const FAMILY: PcPipelineFamily = PcPipelineFamily::Graphics;
        const BASE: [PcVariant; 2] = [PcVariant::Stock, PcVariant::RectMesh];
        if let Some(dir) = std::env::var_os(CHILD) {
            crate::shader_replace::open().unwrap();
            crate::shader_cache::use_shader_cache(dir.into());
            crate::shader_cache::require_writable_packfile().unwrap();
            let policies = PcPolicies { sampler: cache::pack_sampler_policy(), feature: cache::pack_feature_policy() };
            let stages = [shader("vertex", VS), shader("pixel", PS)];
            let mode = std::env::var("LARP_TEST_PC_QUAD_MODE").unwrap();
            let passes = BASE.map(|v| resolve(&stages, pass_key(FAMILY, &stages, v), &policies).unwrap());
            assert_eq!(crate::shader_cache::counts(), (2, 0));
            for pass in passes {
                let masked = resolve_quad(&stages, FAMILY, &pass, |key| {
                    assert_eq!(translator(&stages, &key, &policies).is_some(), mode == "fill");
                    resolve(&stages, key, &policies)
                });
                if mode == "refuse" {
                    assert!(masked.is_none());
                } else {
                    let Some(PcQuadPass::Title(masked)) = masked else { panic!("masked pass missing") };
                    assert_eq!(masked.dxil(0), pass.dxil(0));
                    assert_ne!(masked.dxil(1), pass.dxil(1));
                }
            }
            assert_eq!(crate::shader_cache::counts(), if mode == "reopen" { (4, 0) } else { (2, 2) });
            crate::shader_cache::flush();
            return;
        }
        let dir = std::env::temp_dir().join(format!("larp-pc-quad-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut writer = cache::PcPackWriter::open(&dir).unwrap();
        for variant in BASE {
            cache::pack_pc_pass_tuple(&mut writer, FAMILY, variant, &[VS, PS]).unwrap();
        }
        writer.flush().unwrap();
        drop(writer);
        for mode in ["refuse", "fill", "reopen"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env(CHILD, &dir)
                .env("LARP_TEST_PC_QUAD_MODE", mode)
                .env("LARP_SHADER_REPLACE", "0")
                .env("LARP_PACKFILE_CACHE", "1");
            if mode == "fill" {
                child.env_remove("LARP_SHADER_PACK_ONLY");
            } else {
                child.env("LARP_SHADER_PACK_ONLY", "1");
            }
            let out = child.output().unwrap();
            let log = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && log.contains("1 passed;"), "{mode}: {log}{}", String::from_utf8_lossy(&out.stderr));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn packed_pass_tuples_resolve_pack_only_with_zero_misses() {
        use larp_shader_abi::emit::RrRtBlend;
        const VS: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/rect-vs.dxbc");
        const PS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ps-flat-mixed16.bin");
        const CULL: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/rr-raw-cull-cs.dxbc");
        const STRIP: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/rt-opaque-strip-cs.dxbc");
        const MS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ms-flat-mixed16.bin");
        assert_eq!(program(CULL), larp_shader_abi::emit::rr::RR_RAW_CULL);
        assert!(larp_shader_abi::emit::rr_strip(program(STRIP), RrRtBlend::Raw).is_some());
        let dir = std::env::temp_dir().join(format!("larp-pc-pack-tuples-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut writer = cache::PcPackWriter::open(&dir).expect("pack writer");
        let (sampler, feature) = writer.policies();
        let p = PcPolicies { sampler, feature };
        let containers: HashMap<u64, &[u8]> = [VS, PS, CULL, STRIP, MS].into_iter().map(|c| (program(c), c)).collect();
        let line = format!("pixel:{:016x} vertex:{:016x} rectangles", program(PS), program(VS));
        let tuples = [
            cache::PcPassTuple::parse(&line).expect("manifest line").expect("a pass"),
            cache::PcPassTuple::of_stages(&[("vertex", program(VS))], false).expect("vertex pass"),
            cache::PcPassTuple::of_stages(&[("compute", program(CULL))], false).expect("cull pass"),
            cache::PcPassTuple::of_stages(&[("compute", program(STRIP))], false).expect("strip pass"),
            cache::PcPassTuple::of_stages(&[("pixel", program(PS)), ("mesh", program(MS))], false).expect("mesh pass"),
        ];
        let (keeps, blend) = ([0x444, 0x123], RrRtBlend::Strip(0.5));
        let mut refused = Vec::new();
        for tuple in &tuples {
            let stages: Vec<&[u8]> = tuple.programs.iter().map(|program| containers[program]).collect();
            for variant in tuple.variants(&keeps, blend) {
                if let Err(why) = cache::pack_pc_pass_tuple(&mut writer, tuple.family, variant, &stages) {
                    refused.push((variant, why));
                }
            }
        }
        writer.flush().expect("flush pack");
        assert_eq!(refused.iter().map(|(v, _)| *v).collect::<Vec<_>>(), [PcVariant::RectExpandVertexBuffer], "{refused:?}");
        for (stages, variant) in [
            (&[shader("vertex", VS), shader("pixel", PS)][..], PcVariant::Quad),
            (&[shader("vertex", VS), shader("pixel", PS)][..], PcVariant::RectMeshQuad),
            (&[shader("vertex", VS)][..], PcVariant::Quad),
        ] {
            let key = pass_key(PcPipelineFamily::Graphics, stages, variant);
            let made = resolve_with(&key, "pack", &p, || writer.lookup(&key, sampler, feature), no_translate(), |_| {
                panic!("a pack-only build stores nothing")
            });
            let made = made.unwrap_or_else(|e| panic!("{} missed the pack: {e}", variant.name()));
            assert_eq!(made.shaders.last().map(|shader| shader.stage), Some(HwStage::Ps));
        }
        let (vs, ps) = (shader("vertex", VS), shader("pixel", PS));
        let (cull, strip) = (shader("compute", CULL), shader("compute", STRIP));
        let graphics = [vs.clone(), ps];
        let rect_variants = [PcVariant::Stock, PcVariant::RectExpand, PcVariant::RectMesh, PcVariant::RectListExpand];
        let mut wanted: Vec<(PcPassKey, usize)> = rect_variants
            .into_iter()
            .map(|variant| (pass_key(PcPipelineFamily::Graphics, &graphics, variant), 2))
            .collect();
        wanted.push((pass_key(PcPipelineFamily::Graphics, &[vs], PcVariant::Stock), 1));
        let raw = |keep| PcVariant::rr_raw(program(CULL), keep);
        for variant in [PcVariant::Stock, raw(0x444), raw(0x123)] {
            wanted.push((pass_key(PcPipelineFamily::Compute, std::slice::from_ref(&cull), variant), 1));
        }
        for blend in [RrRtBlend::Raw, RrRtBlend::Strip(0.0), blend] {
            let variant = PcVariant::rr_strip(blend).expect("strip variant");
            wanted.push((pass_key(PcPipelineFamily::Compute, std::slice::from_ref(&strip), variant), 1));
        }
        wanted.push((pass_key(PcPipelineFamily::Compute, std::slice::from_ref(&strip), PcVariant::Stock), 1));
        let mesh = [shader("mesh", MS), shader("pixel", PS)];
        wanted.push((pass_key(PcPipelineFamily::Mesh, &mesh, PcVariant::Stock), 2));
        let pack_only = |key: &PcPassKey| {
            resolve_with(key, "pack", &p, || writer.lookup(key, sampler, feature), no_translate(), |_| {
                panic!("a pack-only build stores nothing")
            })
        };
        for (key, stages) in &wanted {
            let made = pack_only(key).unwrap_or_else(|e| panic!("{} missed the pack: {e}", key.variant.name()));
            assert_eq!(made.shaders.len(), *stages);
        }
        for (key, rect) in [(&wanted[2].0, true), (&wanted.last().expect("mesh pass").0, false)] {
            let pass = pack_only(key).expect("mesh pass");
            assert_eq!(pass.key.family, PcPipelineFamily::Mesh);
            assert_eq!(pass.meta.family, PcPipelineFamily::Mesh);
            assert_eq!(pass.meta.uses_rect_draw_cbv, rect);
            assert_eq!(pass.shaders.iter().map(|s| s.stage).collect::<Vec<_>>(), [HwStage::Ms, HwStage::Ps]);
            assert!(pass.shaders.iter().all(|s| s.family == PcPipelineFamily::Mesh));
            assert_eq!(pass.shaders[0].rect_mesh, rect);
        }
        let unpacked = pass_key(PcPipelineFamily::Compute, &[cull], PcVariant::rr_raw(program(CULL), 0x0ff));
        assert!(matches!(pack_only(&unpacked), Err(PcBuildError::PackOnlyMiss)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn quad_variants_pack_link_like_stock_and_read_the_mask_from_inline_constants() {
        const VS: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/rect-vs.dxbc");
        const PS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ps-flat-mixed16.bin");
        const MS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ms-flat-mixed16.bin");
        let dir = std::env::temp_dir().join(format!("larp-pc-pack-quad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut writer = cache::PcPackWriter::open(&dir).expect("pack writer");
        let (sampler, feature) = writer.policies();
        let p = PcPolicies { sampler, feature };
        let inline = |dxil: &[u8]| {
            let audit = verify_pc_dxil_bindings_abi(dxil).expect("a binding audit");
            audit.bindings.iter().any(|b| (b.kind, b.space, b.lower_bound) == (2, 0, 4))
        };
        for (family, first, first_bytes, variants) in [
            (PcPipelineFamily::Graphics, "vertex", VS, &[PcVariant::Stock, PcVariant::RectExpand, PcVariant::RectListExpand][..]),
            (PcPipelineFamily::Mesh, "mesh", MS, &[PcVariant::Stock][..]),
        ] {
            let stages = [shader(first, first_bytes), shader("pixel", PS)];
            let quad_key = pass_key(family, &stages, PcVariant::Quad);
            for &variant in variants.iter().chain(&[PcVariant::Quad]) {
                cache::pack_pc_pass_tuple(&mut writer, family, variant, &[first_bytes, PS])
                    .unwrap_or_else(|why| panic!("{first} {}: {why}", variant.name()));
            }
            writer.flush().expect("flush pack");
            let load = |key: &PcPassKey| {
                resolve_with(key, "pack", &p, || writer.lookup(key, sampler, feature), no_translate(), |_| {
                    panic!("a pack-only build stores nothing")
                })
                .unwrap_or_else(|why| panic!("{first} {} missed the pack: {why}", key.variant.name()))
            };
            let quad = load(&quad_key);
            assert_eq!(quad.key.variant.tag(), PcVariant::Quad.tag());
            assert!(inline(quad.dxil(1)), "{first}: the masked pixel stage reads b4");
            for &variant in variants {
                let pass = load(&pass_key(family, &stages, variant));
                assert_ne!(pass.key, quad.key);
                let masked = quad_masked(&pass, &quad).unwrap_or_else(|| panic!("{first} {} links", variant.name()));
                assert_eq!(masked.key, quad.key);
                assert_eq!(masked.dxil(0), pass.dxil(0), "{first}: the first stage is untouched");
                assert_eq!(masked.dxil(1), quad.dxil(1));
                assert_ne!(masked.dxil(1), pass.dxil(1));
                assert_eq!(masked.meta, pass.meta);
                assert_ne!(masked.blob_name("graphics", ""), pass.blob_name("graphics", ""));
            }
            let stock = load(&pass_key(family, &stages, PcVariant::Stock));
            let mut moved = load(&quad_key);
            let mut meta = (*moved.meta).clone();
            meta.link_hash[0] ^= 1;
            moved.meta = Arc::new(meta);
            assert!(quad_masked(&stock, &moved).is_none(), "{first}: another link is refused");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn quad_masks_resolve_from_the_pack_against_the_family_each_rectangle_mode_links_with() {
        const VS: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/rect-vs.dxbc");
        const PS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ps-flat-mixed16.bin");
        let dir = std::env::temp_dir().join(format!("larp-pc-pack-rect-quad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut writer = cache::PcPackWriter::open(&dir).expect("pack writer");
        let (sampler, feature) = writer.policies();
        let p = PcPolicies { sampler, feature };
        let graphics = PcPipelineFamily::Graphics;
        let reads_mask = |dxil: &[u8]| {
            let audit = verify_pc_dxil_bindings_abi(dxil).expect("a binding audit");
            audit.bindings.iter().any(|b| (b.kind, b.space, b.lower_bound) == (2, 0, 4))
        };
        let modes = [
            (PcVariant::Stock, PcVariant::Quad, PcPipelineFamily::Graphics),
            (PcVariant::RectExpand, PcVariant::Quad, PcPipelineFamily::Graphics),
            (PcVariant::RectListExpand, PcVariant::Quad, PcPipelineFamily::Graphics),
            (PcVariant::RectMesh, PcVariant::RectMeshQuad, PcPipelineFamily::Mesh),
        ];
        for stages in [vec![shader("vertex", VS), shader("pixel", PS)], vec![shader("vertex", VS)]] {
            let containers: Vec<&[u8]> = stages.iter().map(|stage| &*stage.container).collect();
            for (variant, _, _) in modes {
                cache::pack_pc_pass_tuple(&mut writer, graphics, variant, &containers)
                    .unwrap_or_else(|why| panic!("{} of {}: {why}", variant.name(), stages.len()));
            }
            for missing in [true, false] {
                if !missing {
                    for variant in [PcVariant::Quad, PcVariant::RectMeshQuad] {
                        cache::pack_pc_pass_tuple(&mut writer, graphics, variant, &containers)
                            .unwrap_or_else(|why| panic!("{} of {}: {why}", variant.name(), stages.len()));
                    }
                }
                let look_up = |key: &PcPassKey| {
                    resolve_with(key, "pack", &p, || writer.lookup(key, sampler, feature), no_translate(), |_| {
                        panic!("a pack-only build stores nothing")
                    })
                };
                for (variant, masked, family) in modes {
                    let pass = look_up(&pass_key(graphics, &stages, variant)).expect("the unmasked pass");
                    let mut asked = None;
                    let made = resolve_quad(&stages, graphics, &pass, |key| {
                        let quad = look_up(&key);
                        if missing {
                            assert!(records_miss(PcMiss::Record, &quad), "{}: a missing mask is recorded", key.variant.name());
                        }
                        asked = Some(key);
                        quad.ok().map(Arc::new)
                    });
                    let asked = asked.expect("a quad mask lookup");
                    assert_eq!((asked.variant, asked.family), (masked, family), "{}", variant.name());
                    assert_eq!(made.is_none(), missing, "{} of {} stages", variant.name(), stages.len());
                    match made {
                        Some(PcQuadPass::Title(made)) => {
                            assert_eq!(stages.len(), 2);
                            assert_eq!(made.key, asked);
                            assert_eq!(made.meta, pass.meta);
                            assert_eq!(made.dxil(0), pass.dxil(0));
                            assert!(reads_mask(made.dxil(1)));
                            assert_eq!(made.shaders[1].family, family);
                        }
                        Some(PcQuadPass::Generated(ps)) => {
                            assert_eq!(stages.len(), 1);
                            assert!(reads_mask(&ps));
                            assert_eq!(Ok(ps), larp_shader::emit::quad_mask_ps_pc(pass.dxil(0)).map_err(|e| e.to_string()));
                        }
                        None => {}
                    }
                }
            }
            let mesh = look_up_pass(&writer, &p, &pass_key(graphics, &stages, PcVariant::RectMesh));
            let other_family = look_up_pass(&writer, &p, &pass_key(graphics, &stages, PcVariant::Quad));
            assert!(resolve_quad(&stages, graphics, &mesh, |_| Some(Arc::new(other_family))).is_none());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn look_up_pass(writer: &cache::PcPackWriter, policies: &PcPolicies, key: &PcPassKey) -> PcPass {
        let shaders = writer.lookup(key, policies.sampler, policies.feature).expect("a packed pass");
        finish(key, shaders, policies).expect("a finished pass")
    }

    #[test]
    fn pass_meta_merges_stage_sources_and_fails_closed_on_disagreement_overlap_and_gaps() {
        let policies = policies();
        let mut vs = cached(PcPipelineFamily::Graphics, PcStage::Vs, HwStage::Vs, &policies);
        let mut ps = vs.clone();
        ps.pc_stage = PcStage::Ps;
        ps.stage = HwStage::Ps;
        vs.pass_cbv_words = vec![word(0, PcStage::Vs), word(1, PcStage::Vs)];
        ps.pass_cbv_words = vec![word(2, PcStage::Ps)];
        ps.cbv_bank_sources[PcCbvBank::PassB2.as_usize()] = PcCbvBankSource::Unused;
        let meta = pass_meta(&[vs.clone(), ps.clone()]).expect("disjoint words and agreeing sources");
        assert_eq!(meta.cbv_bank_sources[PcCbvBank::PassB2.as_usize()], PcCbvBankSource::PassUserData);
        assert_eq!(meta.pass_cbv_words, vec![word(0, PcStage::Vs), word(1, PcStage::Vs), word(2, PcStage::Ps)]);
        assert_eq!(
            meta.binding_source(0x0200_0001),
            Some(PcBindingSourceDesc::TableEntryRawAlias { table_slot: 0, entry_idx: 1 })
        );

        let mut moved = ps.clone();
        moved.pass_cbv_words = vec![word(3, PcStage::Ps)];
        let moved = pass_meta(&[vs.clone(), moved]).unwrap();
        assert_ne!(moved.routing_digest, meta.routing_digest);
        assert_ne!(meta.routing_digest, [0; 32]);
        assert_eq!(pass_meta(&[vs.clone(), ps.clone()]).unwrap().routing_digest, meta.routing_digest);

        let mut clash = ps.clone();
        clash.pass_cbv_words = vec![word(1, PcStage::Ps)];
        assert!(matches!(pass_meta(&[vs.clone(), clash]), Err(PcBuildError::Abi(why)) if why.contains("placed twice")));

        let mut disagree = ps.clone();
        disagree.binding_sources = vec![(0x0200_0001, PcBindingSourceDesc::TableEntryRawAlias { table_slot: 0, entry_idx: 2 })];
        assert!(matches!(pass_meta(&[vs.clone(), disagree]), Err(PcBuildError::Abi(why)) if why.contains("two sources")));

        let mut uncovered = vs.clone();
        uncovered.binding_sources.clear();
        let mut uncovered_ps = ps.clone();
        uncovered_ps.binding_sources.clear();
        assert!(matches!(pass_meta(&[uncovered, uncovered_ps]), Err(PcBuildError::Abi(why)) if why.contains("no source")));

        let mut b0 = vs.clone();
        b0.cbv_bank_sources[PcCbvBank::FrameB0.as_usize()] = PcCbvBankSource::TableCbv { table_slot: 0, entry_idx: 3 };
        let mut b0_other = ps.clone();
        b0_other.cbv_bank_sources[PcCbvBank::FrameB0.as_usize()] = PcCbvBankSource::RootCbv { slot: 1 };
        assert!(matches!(pass_meta(&[b0, b0_other]), Err(PcBuildError::Abi(why)) if why.contains("FrameB0")));

        let mut unsized_bank = vs.clone();
        unsized_bank.cbv_bank_sources[PcCbvBank::ViewB1.as_usize()] = PcCbvBankSource::RootCbv { slot: 1 };
        assert!(matches!(pass_meta(&[unsized_bank, ps.clone()]), Err(PcBuildError::Abi(why)) if why.contains("ViewB1")));

        let mut outside = ps;
        outside.pass_cbv_words = vec![word(64, PcStage::Ps)];
        assert!(matches!(pass_meta(&[vs, outside]), Err(PcBuildError::Abi(why)) if why.contains("outside")));
    }

    fn mesh_reads(
        raw_end: u32, computed_count: u32,
        mesh_bank: Option<larp_shader_abi::pc::PcBankRead>, bank_end: u32,
    ) -> Result<PcPassPipelineMeta, PcBuildError> {
        const RAW: u32 = 0x0200_0001;
        const BANK: usize = PcCbvBank::DrawMaterialB3 as usize;
        let spec = larp_shader_abi::pc::PcBindingSpec {
            semantic_id: RAW,
            array_element: 0,
            producer_id: 1,
            access: PcResourceAccess::ReadOnly,
            shape: PcResourceShape::BufferRaw,
            comp_type: PcComponentType::U32,
            comp_count: 1,
            stride: 0,
            comparison: false,
            statically_addressed: false,
            metadata: PcBindingMetadataNeeds { byte_length: true, ..PcBindingMetadataNeeds::NONE },
        };
        let mut banks = empty_cbv_banks();
        banks[BANK] = PcCbvBankSpan::new(PcCbvBank::DrawMaterialB3, 0, 256).unwrap();
        let family = PcPipelineFamily::Mesh;
        let program = |stage, specs, banks| {
            PcProgramLayout::build_with_manifest(family, stage, 0, specs, banks, PcAccessFlags::NONE).unwrap()
        };
        let mesh_banks = if mesh_bank.is_some() { banks } else { empty_cbv_banks() };
        let programs = [program(PcStage::Ms, vec![spec], mesh_banks), program(PcStage::Ps, Vec::new(), banks)];
        let link = PcPassLayout::link(family, 0, &programs).unwrap();
        let shader = |stage, hw, read| PcCachedShader {
            pass_layout: link.clone(),
            cbv_bank_sources: [PcCbvBankSource::Unused; PcCbvBank::COUNT],
            binding_sources: Vec::new(),
            constant_reads: vec![read],
            ..cached(family, stage, hw, &policies())
        };
        let source = PcCbvBankSource::TableCbv { table_slot: 2, entry_idx: 0 };
        let mut mesh = shader(PcStage::Ms, HwStage::Ms, (2, 0, raw_end, computed_count));
        if let Some(read) = mesh_bank {
            mesh.cbv_bank_sources[BANK] = source;
            mesh.bank_reads[BANK] = read;
        }
        mesh.binding_sources = vec![(RAW, PcBindingSourceDesc::TableEntryRawAlias { table_slot: 2, entry_idx: 0 })];
        let mut pixel = shader(PcStage::Ps, HwStage::Ps, (2, 0, bank_end, 0));
        pixel.constant_reads.clear();
        pixel.bank_reads[BANK].fixed_bank_end = bank_end;
        pixel.cbv_bank_sources[BANK] = source;
        pass_meta(&[mesh, pixel])
    }

    #[test]
    fn pc_root_constant_reads_of_a_raw_mesh_view_stay_out_of_the_pixel_bank_over_the_same_entry() {
        let bounds = |raw_end, bank_end| {
            mesh_reads(raw_end, 0, None, bank_end).map(|meta| (meta.plan.raw_cbv_min[0], meta.plan.bank_min[PcCbvBank::DrawMaterialB3 as usize]))
        };
        assert_eq!(bounds(324, 240).unwrap(), (336, 240), "each stage's own reads");
        assert_eq!(bounds(100, 256).unwrap(), (112, 256), "a bank read does not lengthen the raw view");
        assert!(matches!(bounds(324, 272), Err(PcBuildError::Abi(why)) if why.contains("reads past its span")));
        let meta = mesh_reads(324, 0, None, 240).unwrap();
        assert_eq!(*meta.plan.constant_reads, [(PcStage::Ms, (2, 0, 324, 0))]);
    }

    #[test]
    fn pc_root_bank_unions_fixed_rows_across_stages_without_using_the_raw_footprint() {
        use larp_shader_abi::pc::PcBankRead;
        const BANK: usize = PcCbvBank::DrawMaterialB3 as usize;
        let fixed = PcBankRead { fixed_bank_end: 196, has_dynamic_bank_load: false };
        let meta = mesh_reads(324, 1, Some(fixed), 128).unwrap();
        assert_eq!(meta.plan.bank_min[BANK], 208);
        assert!(meta.plan.bank_exact[BANK]);
        assert_eq!(meta.plan.raw_cbv_min[0], 336);
        assert!(!meta.plan.raw_cbv_fixed[0]);
        for mesh in [PcBankRead { has_dynamic_bank_load: true, ..fixed }, PcBankRead::default()] {
            let conservative = mesh_reads(324, 1, Some(mesh), 128).unwrap();
            assert_eq!(conservative.plan.bank_min[BANK], 256);
            assert!(!conservative.plan.bank_exact[BANK]);
            assert_ne!(conservative.routing_digest, meta.routing_digest);
        }
    }

}
