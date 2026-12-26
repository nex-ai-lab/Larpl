use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, ensure};
use larp_gpu::shader_cache::{self, pc};
use serde::Serialize;

use crate::bake::{GameFiles, PassFailure, Translated, translate};
use crate::containers::Containers;
use crate::passes::{self, PassPlan, PassSources, VariantRules};
use crate::profile::HostKeys;
use crate::records::{self, PACK_FILES, RecordCounts};
use crate::workers::in_order;

const LISTED_FAILURES: usize = 32;

pub struct VerifyOptions<'a> {
    pub files: GameFiles<'a>,
    pub passes: PassSources<'a>,
    pub pack: &'a Path,
    pub threads: usize,
    pub compiler_free: bool,
    pub retranslate: bool,
}

#[derive(Debug, Serialize)]
pub struct VerifySummary {
    #[serde(flatten)]
    pub keys: HostKeys,
    pub pack_dir: PathBuf,
    pub pack_entries: usize,
    pub records: RecordCounts,
    pub checked_variants: usize,
    pub hits: usize,
    pub misses: usize,
    pub stages_read: usize,
    pub variants_inapplicable: usize,
    pub retranslated: usize,
    pub different: usize,
    pub compiler_free: bool,
    pub passed: bool,
    pub verify_wall_s: f64,
    pub sample_failures: Vec<PassFailure>,
}

#[derive(Default)]
struct CheckedPass {
    hits: usize,
    misses: usize,
    stages: usize,
    inapplicable: usize,
    retranslated: usize,
    different: usize,
    failed: Vec<PassFailure>,
}

struct Reader<'a> {
    containers: &'a Containers,
    rules: &'a VariantRules,
    keys: &'a HostKeys,
    retranslate: bool,
}

impl Reader<'_> {
    fn check(&self, tuple: &pc::PcPassTuple) -> CheckedPass {
        let mut checked = CheckedPass::default();
        let Some(stages) = passes::stages(tuple, self.containers) else {
            checked.misses += 1;
            return checked;
        };
        let mut rasterized = HashSet::new();
        for variant in self.rules.of(tuple) {
            let key = passes::key(tuple, &stages, variant);
            let mut fail = |error| {
                checked.failed.push(PassFailure {
                    pass: passes::name(tuple),
                    variant: variant.name().to_owned(),
                    panicked: false,
                    error,
                });
            };
            match pc::lookup_pc_pass(&key, self.keys.sampler, self.keys.feature) {
                Ok(shaders) => {
                    checked.hits += 1;
                    checked.stages += shaders.len();
                    if pc::rasterizes(&shaders) {
                        rasterized.insert(variant);
                    }
                    if self.retranslate {
                        checked.retranslated += 1;
                        if !matches!(translate(&key, &stages, self.keys), Translated::Made(fresh) if fresh == shaders) {
                            checked.different += 1;
                            fail("the pack holds another translation".to_owned());
                        }
                    }
                }
                Err(_) if self.is_inapplicable(&key, &stages, passes::required(variant, &rasterized)) => {
                    checked.inapplicable += 1;
                }
                Err(why) => {
                    checked.misses += 1;
                    fail(why.to_string());
                }
            }
        }
        checked
    }

    fn is_inapplicable(&self, key: &pc::PcPassKey, stages: &[&[u8]], required: bool) -> bool {
        !required && matches!(translate(key, stages, self.keys), Translated::Refused(_))
    }
}

pub fn verify(options: &VerifyOptions<'_>, keys: HostKeys) -> Result<VerifySummary> {
    let started = Instant::now();
    let pack_dir = records::pack_dir(options.pack);
    for name in PACK_FILES {
        ensure!(pack_dir.join(name).is_file(), "{} has no {name}", pack_dir.display());
    }
    let records = records::count(&pack_dir, keys.feature)?;
    let plan = PassPlan::load(&options.passes)?;
    let rules = VariantRules::current()?;
    let containers = options.files.containers(&plan, options.threads)?;
    shader_cache::use_shader_cache(pack_dir.clone());

    let reader = Reader { containers: &containers, rules: &rules, keys: &keys, retranslate: options.retranslate };
    let mut total = CheckedPass::default();
    in_order(&plan.tuples, options.threads, |tuple| reader.check(tuple), |_, checked| {
        total.hits += checked.hits;
        total.misses += checked.misses;
        total.stages += checked.stages;
        total.inapplicable += checked.inapplicable;
        total.retranslated += checked.retranslated;
        total.different += checked.different;
        total.failed.extend(checked.failed);
        Ok(())
    })?;
    let every_record_was_read = records.links == total.hits && records.shaders == total.stages;
    let passed = total.hits > 0 && total.misses == 0 && total.different == 0 && records.clean() && every_record_was_read;
    Ok(VerifySummary {
        pack_dir,
        pack_entries: records.total(),
        records,
        checked_variants: total.hits + total.misses,
        hits: total.hits,
        misses: total.misses,
        stages_read: total.stages,
        variants_inapplicable: total.inapplicable,
        retranslated: total.retranslated,
        different: total.different,
        compiler_free: options.compiler_free,
        passed,
        verify_wall_s: started.elapsed().as_secs_f64(),
        sample_failures: total.failed.into_iter().take(LISTED_FAILURES).collect(),
        keys,
    })
}
