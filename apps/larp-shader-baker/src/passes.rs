use std::collections::{BTreeSet, HashSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use larp_gpu::shader_cache::pc::{PcPassKey, PcPassTuple, PcVariant};
use larp_shader::emit::{RrRtBlend, rr_rt_blend};

use crate::containers::Containers;

const SHIPPED_PASSES: &str = include_str!("passes.txt");
const LISTED_MISSING: usize = 8;

#[derive(Debug, Clone, Default)]
pub struct PassSources<'a> {
    pub manifest: Option<&'a Path>,
    pub catalog: Option<&'a Path>,
    pub catalog_only: bool,
}

pub struct PassPlan {
    pub listed: usize,
    pub tuples: Vec<PcPassTuple>,
    pub programs: HashSet<u64>,
}

pub struct VariantRules {
    rr_keeps: Vec<u16>,
    rr_blend: RrRtBlend,
}

pub fn parse_manifest(text: &str) -> Result<Vec<PcPassTuple>> {
    text.lines()
        .enumerate()
        .filter_map(|(at, line)| {
            PcPassTuple::parse(line).map_err(|why| anyhow::anyhow!("pass manifest line {}: {why}", at + 1)).transpose()
        })
        .collect()
}

fn read_catalog(path: &Path) -> Result<Vec<PcPassTuple>> {
    PcPassTuple::read_catalog(path)
        .map_err(anyhow::Error::msg)?
        .with_context(|| format!("{} is not a pipeline catalog", path.display()))
}

fn first_stage_alone(tuple: &PcPassTuple) -> PcPassTuple {
    PcPassTuple { family: tuple.family, programs: tuple.programs[..1].to_vec(), rectangles: false }
}

impl PassPlan {
    pub fn load(sources: &PassSources<'_>) -> Result<Self> {
        let mut listed = match sources.manifest {
            Some(path) => parse_manifest(
                &std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?,
            )?,
            None if sources.catalog_only => Vec::new(),
            None => parse_manifest(SHIPPED_PASSES)?,
        };
        if let Some(path) = sources.catalog {
            listed.extend(read_catalog(path)?);
        }
        Self::of(listed)
    }

    pub fn of(listed: Vec<PcPassTuple>) -> Result<Self> {
        ensure!(!listed.is_empty(), "no shader pass is listed");
        let count = listed.len();
        let mut seen = HashSet::new();
        let tuples: Vec<PcPassTuple> = listed
            .iter()
            .map(first_stage_alone)
            .chain(listed.iter().cloned())
            .filter(|tuple| seen.insert(tuple.clone()))
            .collect();
        let programs = tuples.iter().flat_map(|tuple| tuple.programs.iter().copied()).collect();
        Ok(Self { listed: count, tuples, programs })
    }

    pub fn require(&self, containers: &Containers) -> Result<()> {
        let missing: BTreeSet<u64> = self.programs.iter().copied().filter(|hash| !containers.contains_key(hash)).collect();
        ensure!(
            missing.is_empty(),
            "{} of {} shader programs are not in the game files (first: {})",
            missing.len(),
            self.programs.len(),
            missing.iter().take(LISTED_MISSING).map(|hash| format!("{hash:016x}")).collect::<Vec<_>>().join(", ")
        );
        Ok(())
    }
}

impl VariantRules {
    pub fn current() -> Result<Self> {
        Ok(Self {
            rr_keeps: larp_gpu::shader_cache::pc::pack_rr_keeps().map_err(anyhow::Error::msg)?,
            rr_blend: rr_rt_blend(),
        })
    }

    pub fn of(&self, tuple: &PcPassTuple) -> Vec<PcVariant> {
        tuple.variants(&self.rr_keeps, self.rr_blend)
    }
}

pub fn required(variant: PcVariant, rasterized: &HashSet<PcVariant>) -> bool {
    match variant.quad_source() {
        Some(source) => rasterized.contains(&source),
        None => matches!(variant, PcVariant::Stock | PcVariant::RrRaw { .. } | PcVariant::RrStrip { .. }),
    }
}

pub fn stages<'a>(tuple: &PcPassTuple, containers: &'a Containers) -> Option<Vec<&'a [u8]>> {
    tuple.programs.iter().map(|program| containers.get(program).map(Vec::as_slice)).collect()
}

pub fn key(tuple: &PcPassTuple, stages: &[&[u8]], variant: PcVariant) -> PcPassKey {
    PcPassKey::for_pass(tuple.family, stages, variant)
}

pub fn name(tuple: &PcPassTuple) -> String {
    let programs: Vec<String> = tuple.programs.iter().map(|program| format!("{program:016x}")).collect();
    programs.join("+")
}

#[cfg(test)]
mod tests {
    use larp_shader_abi::pc::PcPipelineFamily;

    use super::*;

    #[test]
    fn the_shipped_manifest_names_every_active_pass_and_nothing_but_hashes() {
        let listed = parse_manifest(SHIPPED_PASSES).unwrap();
        assert_eq!(listed.len(), 1543);
        assert_eq!(listed.iter().collect::<HashSet<_>>().len(), 1409);
        let plan = PassPlan::load(&PassSources::default()).unwrap();
        assert_eq!((plan.listed, plan.programs.len()), (1543, 1735));
        for line in SHIPPED_PASSES.lines() {
            for word in line.split_whitespace().filter(|&word| word != "rectangles") {
                let (stage, hash) = word.split_once(':').unwrap();
                assert!(["compute", "vertex", "mesh", "pixel"].contains(&stage), "{word}");
                assert!(hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()), "{word}");
            }
        }
    }

    #[test]
    fn a_multi_stage_pass_also_plans_its_first_stage_alone() {
        let listed = parse_manifest("mesh:00000000000000aa pixel:00000000000000bb\n\nmesh:00000000000000aa\n").unwrap();
        let plan = PassPlan::of(listed).unwrap();
        let alone = PcPassTuple { family: PcPipelineFamily::Mesh, programs: vec![0xaa], rectangles: false };
        let pair = PcPassTuple { family: PcPipelineFamily::Mesh, programs: vec![0xaa, 0xbb], rectangles: false };
        assert_eq!(plan.tuples, [alone, pair]);
        assert_eq!(plan.programs, HashSet::from([0xaa, 0xbb]));
    }

    #[test]
    fn a_bad_line_an_empty_list_and_a_missing_program_are_refused() {
        assert!(parse_manifest("compute:zz").unwrap_err().to_string().contains("line 1"));
        assert!(PassPlan::of(Vec::new()).is_err());
        let plan = PassPlan::of(parse_manifest("compute:00000000000000aa").unwrap()).unwrap();
        assert!(plan.require(&Containers::new()).unwrap_err().to_string().contains("00000000000000aa"));
        plan.require(&Containers::from([(0xaa, Vec::new())])).unwrap();
    }

    #[test]
    fn a_quad_mask_is_required_only_after_its_source_rasterizes() {
        let none = HashSet::new();
        assert!(required(PcVariant::Stock, &none) && required(PcVariant::RrRaw { keep: 1 }, &none));
        assert!(!required(PcVariant::Quad, &none) && !required(PcVariant::RectMesh, &none));
        assert!(required(PcVariant::Quad, &HashSet::from([PcVariant::Stock])));
        assert!(!required(PcVariant::RectMeshQuad, &HashSet::from([PcVariant::Stock])));
    }
}
