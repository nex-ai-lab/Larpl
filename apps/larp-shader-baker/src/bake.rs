use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use larp_gpu::shader_cache::pc::{self, PcCachedShader, PcPackWriter, PcPassKey, PcPassTuple};
use larp_shader::emit;
use larp_shader_abi::pc::{PC_STATIC_VIEW_SPACE, pc_static_view_slot};
use serde::Serialize;

use crate::containers::{Containers, collect};
use crate::passes::{self, PassPlan, PassSources, VariantRules};
use crate::profile::HostKeys;
use crate::records::{self, PACK_FILES, RecordCounts};
use crate::workers::in_order;

const LISTED_FAILURES: usize = 32;
const PROGRESS_STEP: usize = 50;

pub struct GameFiles<'a> {
    pub rpf: &'a Path,
    pub exe: Option<&'a Path>,
    pub shaders_bin: Option<&'a Path>,
}

pub struct BakeOptions<'a> {
    pub files: GameFiles<'a>,
    pub passes: PassSources<'a>,
    pub out: &'a Path,
    pub threads: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PassFailure {
    pub pass: String,
    pub variant: String,
    pub panicked: bool,
    pub error: String,
}

#[derive(Debug, Serialize)]
pub struct BakeSummary {
    #[serde(flatten)]
    pub keys: HostKeys,
    pub out_dir: PathBuf,
    pub threads: usize,
    pub passes_listed: usize,
    pub passes_planned: usize,
    pub containers: usize,
    pub variants_attempted: usize,
    pub variants_baked: usize,
    pub variants_inapplicable: usize,
    pub variants_failed: usize,
    pub variants_panicked: usize,
    pub stages_baked: usize,
    pub dropped_puts: usize,
    pub pack_entries: usize,
    pub records: RecordCounts,
    pub data_bytes: u64,
    pub index_bytes: u64,
    pub read_wall_s: f64,
    pub total_wall_s: f64,
    pub sample_failures: Vec<PassFailure>,
}

#[derive(Default)]
struct BakedPass {
    made: Vec<(PcPassKey, Vec<PcCachedShader>)>,
    inapplicable: usize,
    failed: Vec<PassFailure>,
}

impl GameFiles<'_> {
    pub fn containers(&self, plan: &PassPlan, threads: usize) -> Result<Containers> {
        let files: Vec<&Path> = [Some(self.rpf), self.exe, self.shaders_bin].into_iter().flatten().collect();
        let held = collect(&files, &plan.programs, threads)?;
        plan.require(&held)?;
        Ok(held)
    }
}

fn check_bindings(shader: &PcCachedShader) -> Result<(), String> {
    let audit = emit::verify_pc_dxil_bindings(&shader.dxil)?;
    let linked = audit.bindings.iter().filter(|binding| binding.space == PC_STATIC_VIEW_SPACE).all(|binding| {
        pc_static_view_slot(binding.kind, binding.lower_bound, binding.upper_bound)
            .is_some_and(|slot| shader.static_views.iter().any(|view| view.slot == slot))
    });
    linked.then_some(()).ok_or_else(|| "static descriptor without a linked source".to_owned())
}

pub enum Translated {
    Made(Vec<PcCachedShader>),
    Refused(String),
    Panicked(String),
}

pub fn translate(key: &PcPassKey, stages: &[&[u8]], keys: &HostKeys) -> Translated {
    let work = || {
        let shaders = pc::translate_pc_pass(key, stages, keys.sampler, keys.feature)?;
        shaders.iter().try_for_each(check_bindings).map(|()| shaders)
    };
    match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(shaders)) => Translated::Made(shaders),
        Ok(Err(why)) => Translated::Refused(why),
        Err(payload) => {
            let text = payload.downcast_ref::<String>().cloned();
            Translated::Panicked(text.or_else(|| payload.downcast_ref::<&str>().map(|&text| text.to_owned())).unwrap_or_default())
        }
    }
}

fn bake_pass(tuple: &PcPassTuple, containers: &Containers, rules: &VariantRules, keys: &HostKeys) -> BakedPass {
    let mut baked = BakedPass::default();
    let Some(stages) = passes::stages(tuple, containers) else {
        baked.failed.push(failure(tuple, "", false, "a shader program is missing".to_owned()));
        return baked;
    };
    let mut rasterized = HashSet::new();
    for variant in rules.of(tuple) {
        let key = passes::key(tuple, &stages, variant);
        match translate(&key, &stages, keys) {
            Translated::Made(shaders) => {
                if pc::rasterizes(&shaders) {
                    rasterized.insert(variant);
                }
                baked.made.push((key, shaders));
            }
            Translated::Refused(_) if !passes::required(variant, &rasterized) => baked.inapplicable += 1,
            Translated::Refused(why) => baked.failed.push(failure(tuple, variant.name(), false, why)),
            Translated::Panicked(why) => baked.failed.push(failure(tuple, variant.name(), true, why)),
        }
    }
    baked
}

fn failure(tuple: &PcPassTuple, variant: &str, panicked: bool, error: String) -> PassFailure {
    PassFailure { pass: passes::name(tuple), variant: variant.to_owned(), panicked, error }
}

fn empty_output(out: &Path) -> Result<()> {
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    for name in PACK_FILES {
        ensure!(!out.join(name).exists(), "{} already holds a shader pack", out.display());
    }
    Ok(())
}

pub fn bake(options: &BakeOptions<'_>, keys: HostKeys) -> Result<BakeSummary> {
    let started = Instant::now();
    empty_output(options.out)?;
    let plan = PassPlan::load(&options.passes)?;
    let rules = VariantRules::current()?;
    let containers = options.files.containers(&plan, options.threads)?;
    let read_wall_s = started.elapsed().as_secs_f64();

    let mut writer = PcPackWriter::open(options.out).map_err(anyhow::Error::msg)?;
    let (mut inapplicable, mut failures) = (0, Vec::new());
    let total = plan.tuples.len();
    in_order(
        &plan.tuples,
        options.threads,
        |tuple| bake_pass(tuple, &containers, &rules, &keys),
        |index, baked| {
            for (key, shaders) in &baked.made {
                writer.store(key, shaders).with_context(|| format!("writing pass {}", passes::name(&plan.tuples[index])))?;
            }
            inapplicable += baked.inapplicable;
            failures.extend(baked.failed);
            let done = index + 1;
            if done.is_multiple_of(PROGRESS_STEP) || done == total {
                eprintln!("[{done}/{total}] shader passes");
            }
            Ok(())
        },
    )?;
    writer.flush().map_err(anyhow::Error::msg)?;
    let (variants_baked, stages_baked) = writer.counts();
    drop(writer);

    let records = records::count(options.out, keys.feature)?;
    let [data_bytes, index_bytes] = PACK_FILES.map(|name| std::fs::metadata(options.out.join(name)).map(|file| file.len()));
    let written = 2 * stages_baked + variants_baked;
    let pack_entries = records.total();
    Ok(BakeSummary {
        out_dir: options.out.to_path_buf(),
        threads: options.threads,
        passes_listed: plan.listed,
        passes_planned: total,
        containers: containers.len(),
        variants_attempted: variants_baked + failures.len(),
        variants_baked,
        variants_inapplicable: inapplicable,
        variants_failed: failures.len(),
        variants_panicked: failures.iter().filter(|failure| failure.panicked).count(),
        stages_baked,
        dropped_puts: written.abs_diff(pack_entries),
        pack_entries,
        records,
        data_bytes: data_bytes?,
        index_bytes: index_bytes?,
        read_wall_s,
        total_wall_s: started.elapsed().as_secs_f64(),
        sample_failures: failures.into_iter().take(LISTED_FAILURES).collect(),
        keys,
    })
}
