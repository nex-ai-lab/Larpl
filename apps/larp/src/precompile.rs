use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use larp_gpu::pipeline::precompile;

const WATCHDOG: Duration = Duration::from_secs(120);
const PROGRESS_EVERY: Duration = Duration::from_secs(2);
const STARTUP_FAILURES: u32 = 3;
const MANIFEST_MAGIC: &[u8; 8] = b"LARPPCM1";
const MANIFEST_FILE: &str = "manifest.bin";
const LINE_PREFIX: &str = "@pc ";
const PRIVATE_PREFIX: &str = ".precompile-";
const LOCK_FILE: &str = "precompile.lock";
const CATALOG_FILE: &str = "created-pipelines.bin";
const ROOTS_FILE: &str = "root-signatures.bin";
const WORKER_FILES: [&str; 4] = [
    CATALOG_FILE,
    "created-shaders.bin",
    "drawn-pipelines.txt",
    "quad-pipelines.txt",
];
const SHADERS_DIR: &str = "shaders";
const LEARNED_FILE: &str = "no-live-quads-learned.txt";
const REAP_LIMIT: Duration = Duration::from_secs(15);
const KILL_LIMIT: Duration = Duration::from_secs(5);
const REAP_POLL: Duration = Duration::from_millis(50);
const WORKER_SENTINEL: &str = ".larp-precompile-worker";
const WORKER_LOCK: &str = ".worker.lock";

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum Tier {
    Full,
    Essential,
}

#[derive(clap::Args)]
pub(crate) struct Args {
    #[arg(
        long,
        help = "Cache folder holding pipelines/ (the recipe catalog) and shaders/"
    )]
    cache_dir: PathBuf,
    #[arg(
        long,
        help = "Title settings.ini path (to honour pipeline_cache_dir matching larp run)"
    )]
    settings: Option<PathBuf>,
    #[arg(
        long,
        value_name = "DIR",
        help = "Title folder holding MicrosoftGame.config (resolves <LARP_DATA_DIR>/<TitleId>/settings.ini when --settings is omitted)"
    )]
    title_dir: Option<PathBuf>,
    #[arg(
        long,
        help = "Exit cleanly without error when no created-pipelines.bin exists yet (first-boot skip)"
    )]
    skip_missing_catalog: bool,
    #[arg(long, help = "Worker processes (default from RAM and cores)", value_parser = clap::value_parser!(u32).range(1..=64))]
    procs: Option<u32>,
    #[arg(long, help = "Compile threads per worker (default from RAM and cores)", value_parser = clap::value_parser!(u32).range(1..=64))]
    threads: Option<u32>,
    #[arg(long, value_enum, default_value_t = Tier::Full, help = "Every recipe, or only compute, culling, shadow and drawn ones")]
    tier: Tier,
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=1), help = "1 turns off the NVIDIA driver's own disk cache in each worker (0 warms DXCache)")]
    disable_dxcache: u8,
    #[arg(long, help = "Consider only the first N recipes of the chosen tier")]
    limit: Option<usize>,
    #[arg(
        long,
        value_name = "GAME_DIR",
        help = "Report how many catalog shaders the game files hold, then stop"
    )]
    check_sources: Option<PathBuf>,
    #[arg(long, hide = true, requires = "shard_tag")]
    worker_manifest: Option<PathBuf>,
    #[arg(long, hide = true)]
    shard_tag: Option<String>,
}

pub(crate) fn resolve_pipelines_dir_from(
    cache_dir: &Path,
    env: Option<&std::ffi::OsStr>,
    settings: Option<&Path>,
) -> PathBuf {
    use larp_core::config::{PipelinesFrom, cache_dir_at, pipelines_override};
    let setting = settings.and_then(|p| larp_hle::settings::layer_value(p, "pipeline_cache_dir"));
    if let Some((dir, from)) = pipelines_override(env, setting.as_deref()) {
        let by = match from {
            PipelinesFrom::Env => "LARP_PIPELINE_CACHE_DIR".to_owned(),
            PipelinesFrom::Settings => format!(
                "pipeline_cache_dir in {}",
                settings.map_or_else(|| "settings.ini".to_owned(), |p| p.display().to_string())
            ),
        };
        match cache_dir_at(&dir) {
            Ok(valid) => return valid,
            Err(e) => eprintln!(
                "precompile: ignoring {by} ({e}); using {}",
                cache_dir.join("pipelines").display()
            ),
        }
    }
    cache_dir.join("pipelines")
}

/// Resolves the title's `settings.ini` matching `apps/larp/src/run.rs:213-216`:
/// explicit `--settings` wins; otherwise `--title-dir` derives `<data_dir>/<TitleId>/settings.ini`
/// from `MicrosoftGame.config` and `LARP_DATA_DIR` (or `larp_core::Config::load().data_dir`).
pub(crate) fn resolve_settings_path(
    settings: Option<&Path>,
    title_dir: Option<&Path>,
    data_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(path) = settings {
        return Some(path.to_path_buf());
    }
    let title_dir = title_dir?;
    let base_data_dir = match data_dir {
        Some(dir) => dir.to_path_buf(),
        None => larp_core::Config::load().ok()?.data_dir,
    };
    let manifest = std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    Some(base_data_dir.join(format!("{:08X}", title.id)).join("settings.ini"))
}

pub(crate) fn resolve_pipelines_dir(cache_dir: &Path, settings: Option<&Path>) -> PathBuf {
    let env = std::env::var_os("LARP_PIPELINE_CACHE_DIR");
    resolve_pipelines_dir_from(cache_dir, env.as_deref(), settings)
}

pub(crate) fn run(args: &Args) -> Result<()> {
    let effective_settings = resolve_settings_path(args.settings.as_deref(), args.title_dir.as_deref(), None);
    let pipelines = resolve_pipelines_dir(&args.cache_dir, effective_settings.as_deref());
    let shaders = args.cache_dir.join(SHADERS_DIR);
    if let Some(manifest) = &args.worker_manifest {
        return worker(args, manifest, &pipelines);
    }
    if !pipelines.join(CATALOG_FILE).is_file() {
        if args.skip_missing_catalog {
            println!(
                "precompile: skipped (no {CATALOG_FILE} in {} yet; first boot builds on demand)",
                pipelines.display()
            );
            return Ok(());
        }
        bail!("no {CATALOG_FILE} in {}", pipelines.display());
    }
    larp_gpu::pipeline::use_pipeline_cache(pipelines.clone());
    if let Some(game) = &args.check_sources {
        return check_sources(game);
    }
    parent(args, effective_settings.as_deref(), &pipelines, &shaders)
}

pub(crate) fn default_split(logical: usize, ram_gib: Option<u64>) -> (usize, usize) {
    let logical = logical.max(1);
    let (max_procs, max_total) = match ram_gib {
        Some(ram) if ram <= 8 => (1, 6),
        Some(ram) if ram <= 16 => (2, 12),
        Some(ram) if ram <= 24 => (3, 18),
        _ => (8, 32),
    };
    let total = logical.min(max_total);
    let min_procs = if total >= 4 && max_procs >= 2 { 2 } else { 1 };
    let procs = total.div_ceil(4).clamp(min_procs, max_procs).min(total);
    let threads = (total / procs).max(1);
    (procs, threads)
}

pub(crate) fn translate_threads(logical: usize, ram_gib: Option<u64>) -> usize {
    let logical = logical.max(1);
    match ram_gib {
        Some(ram) if ram <= 8 => logical.min(6),
        Some(ram) if ram <= 16 => logical.min(12),
        Some(ram) if ram <= 24 => logical.min(18),
        _ => logical,
    }
}

fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0)
        .then_some(mem.ullTotalPhys >> 30)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub(crate) ordinals: Vec<u32>,
    pub(crate) weight: u64,
}

pub(crate) fn group_by_primary<'a>(
    records: impl IntoIterator<Item = (u32, &'a str, u64)>,
) -> Vec<Group> {
    let mut at: HashMap<&str, usize> = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    for (ordinal, primary, weight) in records {
        let index = *at.entry(primary).or_insert_with(|| {
            groups.push(Group {
                ordinals: Vec::new(),
                weight: 0,
            });
            groups.len() - 1
        });
        groups[index].ordinals.push(ordinal);
        groups[index].weight += weight.max(1);
    }
    groups
}

pub(crate) fn lpt_pack(mut groups: Vec<Group>, bins: usize) -> Vec<(u64, Vec<u32>)> {
    groups.sort_by(|a, b| {
        b.weight
            .cmp(&a.weight)
            .then_with(|| a.ordinals.cmp(&b.ordinals))
    });
    let mut packed: Vec<(u64, Vec<u32>)> =
        vec![(0, Vec::new()); bins.clamp(1, groups.len().max(1))];
    for group in groups {
        if let Some((load, ordinals)) = packed.iter_mut().min_by_key(|(load, _)| *load) {
            *load += group.weight;
            ordinals.extend(group.ordinals);
        }
    }
    packed
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Next {
    Normal(Vec<u32>),
    Isolated(u32),
    Finished,
    GaveUp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    Clean,
    Crashed,
    Hung,
    Failed,
}

pub(crate) fn exit_of(success: bool, ended: bool, hung: bool, in_flight: bool) -> Exit {
    if hung {
        Exit::Hung
    } else if success && ended {
        Exit::Clean
    } else if in_flight {
        Exit::Crashed
    } else {
        Exit::Failed
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Exited {
    pub(crate) faulty: Vec<u32>,
    pub(crate) abandoned: Vec<u32>,
    pub(crate) requeued: Vec<(u32, bool)>,
}

pub(crate) struct ShardRun {
    order: Vec<u32>,
    left: HashSet<u32>,
    suspects: VecDeque<u32>,
    in_flight: BTreeSet<u32>,
    done_now: Vec<(u32, bool)>,
    faulty: Vec<u32>,
    abandoned: Vec<u32>,
    failures_in_row: u32,
    progressed: bool,
}

impl ShardRun {
    pub(crate) fn new(order: Vec<u32>) -> Self {
        let left = order.iter().copied().collect();
        Self {
            order,
            left,
            suspects: VecDeque::new(),
            in_flight: BTreeSet::new(),
            done_now: Vec::new(),
            faulty: Vec::new(),
            abandoned: Vec::new(),
            failures_in_row: 0,
            progressed: false,
        }
    }

    pub(crate) fn next(&self) -> Next {
        if self.failures_in_row >= STARTUP_FAILURES {
            return Next::GaveUp;
        }
        if let Some(&suspect) = self.suspects.front() {
            return Next::Isolated(suspect);
        }
        let normal: Vec<u32> = self
            .order
            .iter()
            .copied()
            .filter(|o| self.left.contains(o))
            .collect();
        if normal.is_empty() {
            Next::Finished
        } else {
            Next::Normal(normal)
        }
    }

    pub(crate) fn started(&mut self, ordinal: u32) {
        self.in_flight.insert(ordinal);
        self.progressed = true;
    }

    pub(crate) fn finished(&mut self, ordinal: u32, made: bool) {
        self.in_flight.remove(&ordinal);
        self.left.remove(&ordinal);
        self.suspects.retain(|&s| s != ordinal);
        self.done_now.push((ordinal, made));
        self.progressed = true;
    }

    pub(crate) fn in_flight(&self) -> bool {
        !self.in_flight.is_empty()
    }

    pub(crate) fn exited(&mut self, exit: Exit) -> Exited {
        let progressed = std::mem::take(&mut self.progressed);
        let done = std::mem::take(&mut self.done_now);
        let in_flight: Vec<u32> = std::mem::take(&mut self.in_flight).into_iter().collect();
        if exit == Exit::Failed || (exit == Exit::Hung && in_flight.is_empty()) {
            self.failures_in_row += 1;
            self.left.extend(done.iter().map(|&(ordinal, _)| ordinal));
            return Exited {
                requeued: done,
                ..Exited::default()
            };
        }
        let requeued = if exit == Exit::Hung {
            self.left.extend(done.iter().map(|&(ordinal, _)| ordinal));
            done
        } else {
            Vec::new()
        };
        if progressed {
            self.failures_in_row = 0;
        } else {
            self.failures_in_row += 1;
        }
        for ordinal in &in_flight {
            self.left.remove(ordinal);
        }
        if let [only] = in_flight[..] {
            let isolated = self.suspects.front() == Some(&only);
            if exit == Exit::Hung {
                self.suspects.retain(|&s| s != only);
                self.abandoned.push(only);
                return Exited {
                    abandoned: vec![only],
                    requeued,
                    ..Exited::default()
                };
            }
            if isolated {
                self.suspects.pop_front();
                self.faulty.push(only);
                return Exited {
                    faulty: vec![only],
                    requeued,
                    ..Exited::default()
                };
            }
        }
        for ordinal in in_flight {
            if !self.suspects.contains(&ordinal) {
                self.suspects.push_back(ordinal);
            }
        }
        Exited {
            requeued,
            ..Exited::default()
        }
    }

    pub(crate) fn faulty(&self) -> &[u32] {
        &self.faulty
    }

    pub(crate) fn abandoned(&self) -> &[u32] {
        &self.abandoned
    }
}

pub(crate) fn verdict(failures: &[String], abandoned: &[u32], unmerged_shards: usize) -> Result<()> {
    let mut problems = failures.to_vec();
    if !abandoned.is_empty() {
        problems.push(format!(
            "{} recipes hung their worker and were left for the next run: {abandoned:?}",
            abandoned.len()
        ));
    }
    if unmerged_shards > 0 {
        problems.push(format!(
            "{unmerged_shards} worker shards were left beside the pack unmerged; run precompile again"
        ));
    }
    if !problems.is_empty() {
        bail!("precompile: {}", problems.join("; "));
    }
    Ok(())
}

pub(crate) fn encode_manifest(ordinals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + ordinals.len() * 4);
    out.extend_from_slice(MANIFEST_MAGIC);
    out.extend_from_slice(&(ordinals.len() as u32).to_le_bytes());
    for ordinal in ordinals {
        out.extend_from_slice(&ordinal.to_le_bytes());
    }
    out
}

pub(crate) fn decode_manifest(bytes: &[u8]) -> Option<Vec<u32>> {
    let rest = bytes.strip_prefix(MANIFEST_MAGIC)?;
    let (count, rest) = rest.split_first_chunk::<4>()?;
    let count = u32::from_le_bytes(*count) as usize;
    if rest.len() != count.checked_mul(4)? {
        return None;
    }
    Some(
        rest.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Line {
    Scope(PathBuf),
    DiskCache(String),
    Start(u32),
    Done(u32, bool),
    Shaders(u64, u64),
    End,
}

pub(crate) fn parse_line(line: &str) -> Option<Line> {
    let rest = line.trim_end().strip_prefix(LINE_PREFIX)?;
    let (word, value) = rest.split_once(' ')?;
    match word {
        "scope" => Some(Line::Scope(PathBuf::from(value))),
        "dxcache" => Some(Line::DiskCache(value.to_owned())),
        "start" => value.parse().ok().map(Line::Start),
        "done" => {
            let (ordinal, made) = value.split_once(' ')?;
            Some(Line::Done(ordinal.parse().ok()?, made == "1"))
        }
        "shaders" => {
            let (found, translated) = value.split_once(' ')?;
            Some(Line::Shaders(found.parse().ok()?, translated.parse().ok()?))
        }
        "end" => (value == "ok").then_some(Line::End),
        _ => None,
    }
}

fn worker(args: &Args, manifest: &Path, pipelines: &Path) -> Result<()> {
    let private = manifest.parent().context("the manifest has no folder")?;
    let (_alive, ordinals) = claim_worker_dir(private, manifest)?;
    larp_hle::modules::d3d12x::use_shader_cache(private.join(SHADERS_DIR), private.to_path_buf());
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    let setup = precompile::Worker {
        pipelines,
        shard: args.shard_tag.as_deref().context("--shard-tag is required")?,
        threads: args.threads.unwrap_or(1) as usize,
        disable_disk_cache: args.disable_dxcache == 1,
    };
    let report = |event: precompile::Event<'_>| match event {
        precompile::Event::Scope { scope, .. } => {
            println!("{LINE_PREFIX}scope {}", scope.display())
        }
        precompile::Event::DiskCache(Ok(status)) => {
            println!("{LINE_PREFIX}dxcache status {status}")
        }
        precompile::Event::DiskCache(Err(e)) => println!("{LINE_PREFIX}dxcache unavailable: {e}"),
        precompile::Event::Start(ordinal) => println!("{LINE_PREFIX}start {ordinal}"),
        precompile::Event::Done(ordinal, made) => {
            println!("{LINE_PREFIX}done {ordinal} {}", u8::from(made))
        }
        precompile::Event::Shaders { found, translated } => {
            println!("{LINE_PREFIX}shaders {found} {translated}")
        }
    };
    let summary = precompile::work(&setup, &ordinals, &report).map_err(anyhow::Error::msg)?;
    eprintln!("precompile worker: {summary:?}");
    println!("{LINE_PREFIX}end ok");
    Ok(())
}

#[derive(Default)]
struct Counters {
    done: AtomicUsize,
    made: AtomicUsize,
    faulty: AtomicUsize,
    restarts: AtomicUsize,
    shaders_found: AtomicU64,
    shaders_translated: AtomicU64,
}

struct Supervisor<'a> {
    exe: PathBuf,
    run_id: &'a str,
    cache_dir: &'a Path,
    settings: Option<&'a Path>,
    pipelines: &'a Path,
    shaders: &'a Path,
    threads: usize,
    disable_dxcache: u8,
    spawns: AtomicU32,
    counters: Counters,
    scopes: Mutex<BTreeSet<PathBuf>>,
    disk_cache: Mutex<Option<String>>,
}

struct ShardOutcome {
    faulty: Vec<u32>,
    abandoned: Vec<u32>,
    gave_up: Option<String>,
}

fn parent(args: &Args, effective_settings: Option<&Path>, pipelines: &Path, shaders: &Path) -> Result<()> {
    let began = Instant::now();
    let _lock = lock_pipelines(pipelines)?;
    let scope = precompile::probe_scope(pipelines).context("no hardware adapter to compile for")?;
    let held = precompile::hold_scope(&scope).map_err(anyhow::Error::msg)?;
    let recovered = recover_stale_runs(pipelines)?;
    if recovered > 0 {
        println!("precompile: {recovered} root signatures recovered from an earlier run's workers");
    }
    larp_hle::modules::d3d12x::use_shader_cache(shaders.to_path_buf(), pipelines.to_path_buf());
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    let plan = precompile::plan(args.tier == Tier::Essential, args.limit).map_err(anyhow::Error::msg)?;
    let warm = held.compiled(&plan).map_err(anyhow::Error::msg)?;
    let pending: Vec<usize> = (0..plan.records.len()).filter(|&at| !warm[at]).collect();
    let skipped_warm = plan.records.len() - pending.len();
    println!(
        "precompile: {} recipes listed, {} chosen, {} already compiled, {} to compile, {} without shaders",
        plan.listed,
        plan.records.len(),
        skipped_warm,
        pending.len(),
        plan.unresolved
    );
    if pending.is_empty() {
        print_summary(0, 0, skipped_warm, 0, began);
        return Ok(());
    }
    if !larp_pipeline::packfile_cache_enabled() {
        bail!("precompile hands workers the shader packfile, so LARP_PACKFILE_CACHE must stay on");
    }
    larp_gpu::shader_cache::require_writable_packfile().map_err(anyhow::Error::msg)?;

    let logical = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let ram = total_ram_gib();
    let (default_procs, default_threads) = default_split(logical, ram);
    let procs = args.procs.map_or(default_procs, |p| p as usize);
    let threads = args.threads.map_or(default_threads, |t| t as usize);

    let translating = Instant::now();
    let translation = plan
        .translate(&pending, translate_threads(logical, ram))
        .map_err(anyhow::Error::msg)?;
    larp_gpu::shader_cache::flush();
    println!(
        "precompile: translated {} of {} shaders ({} failed) and {} quad mask variants in {:.1} s",
        translation.translated,
        translation.shaders,
        translation.failed,
        translation.quad_variants,
        translating.elapsed().as_secs_f64()
    );

    let groups = group_by_primary(pending.iter().map(|&at| {
        let record = &plan.records[at];
        (record.ordinal, record.primary.as_str(), record.weight)
    }));
    let group_count = groups.len();
    let bins = lpt_pack(groups, procs);
    let bin_count = bins.len();
    let run_id = run_id();
    println!(
        "precompile: {} records in {} shader groups across {} workers x {} threads",
        pending.len(),
        group_count,
        bins.len(),
        threads
    );

    let context = Supervisor {
        exe: std::env::current_exe().context("finding larp.exe")?,
        run_id: &run_id,
        cache_dir: &args.cache_dir,
        settings: effective_settings,
        pipelines,
        shaders,
        threads,
        disable_dxcache: args.disable_dxcache,
        spawns: AtomicU32::new(1),
        counters: Counters::default(),
        scopes: Mutex::new(BTreeSet::new()),
        disk_cache: Mutex::new(None),
    };
    let compiling = Instant::now();
    let finished = AtomicBool::new(false);
    let outcomes: Vec<Result<ShardOutcome>> = std::thread::scope(|scope| {
        let printer =
            scope.spawn(|| print_progress(&context.counters, pending.len(), &finished, compiling));
        let handles: Vec<_> = bins
            .into_iter()
            .enumerate()
            .map(|(index, (_, ordinals))| {
                let context = &context;
                scope.spawn(move || supervise(context, index, ordinals))
            })
            .collect();
        let outcomes = handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a worker supervisor panicked")))
            })
            .collect();
        finished.store(true, Ordering::Relaxed);
        let _ = printer.join();
        outcomes
    });
    println!(
        "precompile: workers finished {} records in {:.2} s",
        context.counters.done.load(Ordering::Relaxed),
        compiling.elapsed().as_secs_f64()
    );
    println!(
        "precompile: workers found {} shader translations in their copies and translated {} themselves",
        context.counters.shaders_found.load(Ordering::Relaxed),
        context.counters.shaders_translated.load(Ordering::Relaxed)
    );

    let by_ordinal: HashMap<u32, &precompile::Planned> =
        plan.records.iter().map(|r| (r.ordinal, r)).collect();
    let mut faulty_keys = Vec::new();
    let mut abandoned = Vec::new();
    let mut failures = Vec::new();
    for outcome in outcomes {
        match outcome {
            Ok(outcome) => {
                faulty_keys.extend(
                    outcome
                        .faulty
                        .iter()
                        .filter_map(|o| by_ordinal.get(o).copied()),
                );
                abandoned.extend(outcome.abandoned);
                failures.extend(outcome.gave_up);
            }
            Err(e) => failures.push(format!("{e:#}")),
        }
    }

    let mut roots_added = 0;
    for index in 0..bin_count {
        let private = private_dir(pipelines, &run_id, index);
        if !private.is_dir() {
            continue;
        }
        match collect_worker_dir(&private, pipelines)? {
            Some(added) => roots_added += added,
            None => failures.push(format!(
                "worker {index} still holds {}, so it is left for the next run",
                private.display()
            )),
        }
    }

    let mut scopes = std::mem::take(&mut *context.scopes.lock().unwrap_or_else(|e| e.into_inner()));
    if !scopes.contains(&scope) && !scopes.is_empty() {
        println!(
            "precompile: warning: the workers compiled for {scopes:?}, the probe chose {}",
            scope.display()
        );
    }
    scopes.insert(scope.clone());
    if !faulty_keys.is_empty() {
        precompile::mark_faulty(&scope, &format!("{run_id}-0"), &faulty_keys)
            .map_err(anyhow::Error::msg)?;
    }
    let mut held = Some(held);
    let mut unmerged_shards = 0;
    for scope in &scopes {
        let merged = match held.take_if(|held| held.scope() == scope) {
            Some(held) => held.merge(),
            None => precompile::merge(scope),
        }
        .map_err(anyhow::Error::msg)?;
        unmerged_shards += merged.unmerged_shards;
        println!(
            "precompile: {} holds {} entries ({:.1} MiB); merged {} worker shards with {} records; files {:?}",
            scope.display(),
            merged.entries,
            merged.data_bytes as f64 / f64::from(1 << 20),
            merged.merged_shards,
            merged.merged_records,
            scope_files(scope)
        );
    }

    let counters = &context.counters;
    if let Some(disk_cache) = context
        .disk_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_deref()
    {
        println!("precompile: NVIDIA disk cache switch: {disk_cache}");
    }
    println!(
        "precompile: {} root signatures added, {} worker restarts",
        roots_added,
        counters.restarts.load(Ordering::Relaxed)
    );
    if failures.is_empty() && abandoned.is_empty() && counters.restarts.load(Ordering::Relaxed) == 0 {
        for index in 0..bin_count {
            let _ = std::fs::remove_dir_all(private_dir(pipelines, &run_id, index));
        }
    } else {
        println!(
            "precompile: worker logs kept in {}{PRIVATE_PREFIX}{run_id}-w*",
            pipelines.display()
        );
    }
    print_summary(
        counters.done.load(Ordering::Relaxed),
        counters.made.load(Ordering::Relaxed),
        skipped_warm,
        faulty_keys.len(),
        began,
    );
    verdict(&failures, &abandoned, unmerged_shards)
}

fn print_summary(compiled: usize, made: usize, skipped_warm: usize, faulty: usize, began: Instant) {
    let wall = began.elapsed().as_secs_f64();
    println!(
        "precompile: compiled={compiled} made={made} skipped_warm={skipped_warm} faulty_skipped={faulty} wall_s={wall:.2} rate_per_s={:.1}",
        compiled as f64 / wall.max(1e-3)
    );
}

fn print_progress(counters: &Counters, total: usize, finished: &AtomicBool, began: Instant) {
    let mut last = Instant::now();
    while !finished.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(100));
        if last.elapsed() < PROGRESS_EVERY {
            continue;
        }
        last = Instant::now();
        let done = counters.done.load(Ordering::Relaxed);
        println!(
            "precompile: {done}/{total} compiled, {} made, {} faulty, {:.1}/s",
            counters.made.load(Ordering::Relaxed),
            counters.faulty.load(Ordering::Relaxed),
            done as f64 / began.elapsed().as_secs_f64().max(1e-3)
        );
    }
}

fn run_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("{}-{nanos}", std::process::id())
}

fn private_dir(pipelines: &Path, run_id: &str, index: usize) -> PathBuf {
    pipelines.join(format!("{PRIVATE_PREFIX}{run_id}-w{index}"))
}

fn lock_pipelines(pipelines: &Path) -> Result<std::fs::File> {
    let path = pipelines.join(LOCK_FILE);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => {
            bail!("another precompile is running on {}", pipelines.display())
        }
        Err(std::fs::TryLockError::Error(e)) => {
            Err(e).with_context(|| format!("locking {}", path.display()))
        }
    }
}

fn hold_worker_dir(private: &Path) -> Result<std::fs::File> {
    let path = private.join(WORKER_LOCK);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => {
            bail!("another worker is running in {}", private.display())
        }
        Err(std::fs::TryLockError::Error(e)) => {
            Err(e).with_context(|| format!("locking {}", path.display()))
        }
    }
}

fn claim_worker_dir(private: &Path, manifest: &Path) -> Result<(std::fs::File, Vec<u32>)> {
    let alive = hold_worker_dir(private)?;
    let bytes =
        std::fs::read(manifest).with_context(|| format!("reading {}", manifest.display()))?;
    let ordinals = decode_manifest(&bytes).context("damaged precompile manifest")?;
    Ok((alive, ordinals))
}

fn collect_worker_dir(private: &Path, pipelines: &Path) -> Result<Option<usize>> {
    let Ok(held) = hold_worker_dir(private) else {
        return Ok(None);
    };
    let added = precompile::merge_roots(private, pipelines)
        .with_context(|| format!("merging root signatures of {}", private.display()))?;
    let manifest = private.join(MANIFEST_FILE);
    if let Err(e) = std::fs::remove_file(&manifest)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(e).with_context(|| format!("removing {}", manifest.display()));
    }
    let _ = std::fs::remove_dir_all(private.join(SHADERS_DIR));
    drop(held);
    Ok(Some(added))
}

fn worker_dir(entry: &std::fs::DirEntry) -> bool {
    entry.file_name().to_string_lossy().starts_with(PRIVATE_PREFIX)
        && entry.file_type().is_ok_and(|t| t.is_dir())
        && entry.path().join(WORKER_SENTINEL).is_file()
}

fn recover_stale_runs(pipelines: &Path) -> Result<usize> {
    let mut recovered = 0;
    let entries =
        std::fs::read_dir(pipelines).with_context(|| format!("listing {}", pipelines.display()))?;
    for entry in entries.flatten() {
        if !worker_dir(&entry) {
            continue;
        }
        let private = entry.path();
        let Some(added) = collect_worker_dir(&private, pipelines)? else {
            continue;
        };
        recovered += added;
        if let Err(e) = std::fs::remove_dir_all(&private) {
            println!(
                "precompile: warning: {} could not be removed: {e}",
                private.display()
            );
        }
    }
    Ok(recovered)
}

fn scope_files(scope: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(scope)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

fn copy_shader_cache(shaders: &Path, private: &Path) -> Result<u64> {
    let to = private.join(SHADERS_DIR);
    larp_gpu::shader_cache::export_packfile_snapshot(&to)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("exporting the shader translations into {}", to.display()))?;
    let learned = shaders.join(LEARNED_FILE);
    if learned.is_file() {
        std::fs::copy(&learned, to.join(LEARNED_FILE))
            .with_context(|| format!("copying {}", learned.display()))?;
    }
    let entries = std::fs::read_dir(&to).with_context(|| format!("listing {}", to.display()))?;
    Ok(entries
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum())
}

fn prepare_private(pipelines: &Path, private: &Path) -> Result<()> {
    std::fs::create_dir(private).with_context(|| format!("creating {}", private.display()))?;
    let sentinel = private.join(WORKER_SENTINEL);
    std::fs::File::create_new(&sentinel)
        .with_context(|| format!("creating {}", sentinel.display()))?;
    for name in WORKER_FILES {
        let from = pipelines.join(name);
        if from.is_file() {
            std::fs::copy(&from, private.join(name))
                .with_context(|| format!("copying {}", from.display()))?;
        }
    }
    let roots = pipelines.join(ROOTS_FILE);
    if roots.is_file() {
        std::fs::copy(&roots, private.join(ROOTS_FILE))
            .with_context(|| format!("copying {}", roots.display()))?;
    }
    Ok(())
}

fn supervise(context: &Supervisor<'_>, index: usize, ordinals: Vec<u32>) -> Result<ShardOutcome> {
    let private = private_dir(context.pipelines, context.run_id, index);
    prepare_private(context.pipelines, &private)?;
    let copying = Instant::now();
    let copied = copy_shader_cache(context.shaders, &private)?;
    println!(
        "precompile: worker {index} took a {:.1} MiB copy of the shader translations in {:.2} s",
        copied as f64 / f64::from(1 << 20),
        copying.elapsed().as_secs_f64()
    );
    let mut run = ShardRun::new(ordinals);
    let mut spawned = 0;
    loop {
        let (list, threads) = match run.next() {
            Next::Normal(list) => (list, context.threads),
            Next::Isolated(ordinal) => (vec![ordinal], 1),
            Next::Finished => {
                return Ok(ShardOutcome {
                    faulty: run.faulty().to_vec(),
                    abandoned: run.abandoned().to_vec(),
                    gave_up: None,
                });
            }
            Next::GaveUp => {
                return Ok(ShardOutcome {
                    faulty: run.faulty().to_vec(),
                    abandoned: run.abandoned().to_vec(),
                    gave_up: Some(format!(
                        "worker {index} stopped {STARTUP_FAILURES} times in a row without finishing its records; see {}",
                        private.display()
                    )),
                });
            }
        };
        if spawned > 0 {
            context.counters.restarts.fetch_add(1, Ordering::Relaxed);
        }
        spawned += 1;
        let manifest = private.join(MANIFEST_FILE);
        std::fs::write(&manifest, encode_manifest(&list))
            .with_context(|| format!("writing {}", manifest.display()))?;
        let shard = format!(
            "{}-{}",
            context.run_id,
            context.spawns.fetch_add(1, Ordering::Relaxed)
        );
        let ran = spawn_worker(context, &private, &manifest, &shard, threads, &mut run)?;
        let exit = exit_of(ran.status.success(), ran.ended, ran.hung, run.in_flight());
        let exited = run.exited(exit);
        let counters = &context.counters;
        counters
            .faulty
            .fetch_add(exited.faulty.len(), Ordering::Relaxed);
        counters
            .done
            .fetch_sub(exited.requeued.len(), Ordering::Relaxed);
        counters.made.fetch_sub(
            exited.requeued.iter().filter(|(_, made)| *made).count(),
            Ordering::Relaxed,
        );
        if exit != Exit::Clean {
            println!(
                "precompile: worker {index} (shard {shard}) {exit:?} with {}; faulty {:?}, left for the next run {:?}, compiled again {}",
                ran.status,
                exited.faulty,
                exited.abandoned,
                exited.requeued.len()
            );
        }
    }
}

struct Ran {
    status: std::process::ExitStatus,
    hung: bool,
    ended: bool,
}

pub(crate) fn reap<C, S>(
    child: &mut C,
    limit: Duration,
    kill_limit: Duration,
    poll: impl Fn(&mut C) -> std::io::Result<Option<S>>,
    kill: impl FnOnce(&mut C) -> std::io::Result<()>,
) -> std::io::Result<(S, bool)> {
    if let Some(status) = poll_until(child, limit, &poll)? {
        return Ok((status, false));
    }
    let killed = kill(child);
    match (poll_until(child, kill_limit, &poll)?, killed) {
        (Some(status), _) => Ok((status, true)),
        (None, Err(e)) => Err(std::io::Error::new(
            e.kind(),
            format!("the worker could not be killed: {e}"),
        )),
        (None, Ok(())) => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!("the worker was killed but had not exited after {kill_limit:?}"),
        )),
    }
}

fn poll_until<C, S>(
    child: &mut C,
    limit: Duration,
    poll: &impl Fn(&mut C) -> std::io::Result<Option<S>>,
) -> std::io::Result<Option<S>> {
    let deadline = Instant::now() + limit;
    loop {
        if let Some(status) = poll(child)? {
            return Ok(Some(status));
        }
        if Instant::now() >= deadline {
            return Ok(None);
        }
        std::thread::sleep(REAP_POLL);
    }
}

fn worker_args(
    cache_dir: &Path,
    settings: Option<&Path>,
    manifest: &Path,
    shard: &str,
    threads: usize,
    disable_dxcache: u8,
) -> Vec<std::ffi::OsString> {
    let mut out = vec![
        std::ffi::OsString::from("precompile"),
        std::ffi::OsString::from("--cache-dir"),
        cache_dir.as_os_str().to_owned(),
    ];
    if let Some(settings) = settings {
        out.push(std::ffi::OsString::from("--settings"));
        out.push(settings.as_os_str().to_owned());
    }
    out.extend([
        std::ffi::OsString::from("--worker-manifest"),
        manifest.as_os_str().to_owned(),
        std::ffi::OsString::from("--shard-tag"),
        std::ffi::OsString::from(shard),
        std::ffi::OsString::from("--threads"),
        std::ffi::OsString::from(threads.to_string()),
        std::ffi::OsString::from("--disable-dxcache"),
        std::ffi::OsString::from(disable_dxcache.to_string()),
    ]);
    out
}

fn spawn_worker(
    context: &Supervisor<'_>,
    private: &Path,
    manifest: &Path,
    shard: &str,
    threads: usize,
    run: &mut ShardRun,
) -> Result<Ran> {
    let log_path = private.join(format!("worker-{shard}.log"));
    let log = std::fs::File::create(&log_path)
        .with_context(|| format!("creating {}", log_path.display()))?;
    let mut cmd = Command::new(&context.exe);
    for arg in worker_args(
        context.cache_dir,
        context.settings,
        manifest,
        shard,
        threads,
        context.disable_dxcache,
    ) {
        cmd.arg(arg);
    }
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log))
        .spawn()
        .with_context(|| format!("starting {}", context.exe.display()))?;
    let stdout = child.stdout.take().context("no worker stdout")?;
    let (send, receive) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout)
            .lines()
            .map_while(std::io::Result::ok)
        {
            if let Some(line) = parse_line(&line)
                && send.send(line).is_err()
            {
                break;
            }
        }
    });
    let mut last = Instant::now();
    let mut hung = false;
    let mut ended = false;
    loop {
        match receive.recv_timeout(Duration::from_secs(1)) {
            Ok(line) => {
                last = Instant::now();
                match line {
                    Line::Start(ordinal) => run.started(ordinal),
                    Line::Done(ordinal, made) => {
                        run.finished(ordinal, made);
                        context.counters.done.fetch_add(1, Ordering::Relaxed);
                        context
                            .counters
                            .made
                            .fetch_add(usize::from(made), Ordering::Relaxed);
                    }
                    Line::Scope(scope) => {
                        context
                            .scopes
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(scope);
                    }
                    Line::Shaders(found, translated) => {
                        let counters = &context.counters;
                        counters.shaders_found.fetch_add(found, Ordering::Relaxed);
                        counters
                            .shaders_translated
                            .fetch_add(translated, Ordering::Relaxed);
                    }
                    Line::DiskCache(text) => {
                        context
                            .disk_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get_or_insert(text);
                    }
                    Line::End => ended = true,
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if last.elapsed() > WATCHDOG {
                    hung = true;
                    break;
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    let (status, killed) = reap(
        &mut child,
        if hung { Duration::ZERO } else { REAP_LIMIT },
        KILL_LIMIT,
        std::process::Child::try_wait,
        std::process::Child::kill,
    )
    .context("waiting for a worker")?;
    let _ = reader.join();
    Ok(Ran {
        status,
        hung: hung || killed,
        ended,
    })
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Coverage {
    pub(crate) named: usize,
    pub(crate) found: usize,
    pub(crate) missing: Vec<String>,
}

pub(crate) fn coverage(named: &HashSet<String>, in_game: &HashSet<String>) -> Coverage {
    let mut missing: Vec<String> = named.difference(in_game).cloned().collect();
    missing.sort();
    Coverage {
        named: named.len(),
        found: named.len() - missing.len(),
        missing,
    }
}

pub(crate) fn short_hash(container: &[u8]) -> String {
    blake3::hash(container).to_hex()[..16].to_owned()
}

fn check_sources(game: &Path) -> Result<()> {
    let named = precompile::named_shaders();
    let mut in_game = HashSet::new();
    let mut files = 0usize;
    for entry in walkdir::WalkDir::new(game)
        .into_iter()
        .filter_map(std::result::Result::ok)
    {
        if !entry.file_type().is_file()
            || entry.metadata().map_or(0, |m| m.len()) > crate::shader::MAX_FILE
        {
            continue;
        }
        let Ok(data) = std::fs::read(entry.path()) else {
            continue;
        };
        files += 1;
        for source in crate::shader::sources(&data) {
            if let Some(bytes) = source.bytes() {
                in_game.insert(short_hash(&bytes));
            }
        }
    }
    let report = coverage(&named, &in_game);
    println!(
        "precompile: {} files, {} shader containers in {}; the catalog names {} shaders, {} found ({:.1}%), {} missing",
        files,
        in_game.len(),
        game.display(),
        report.named,
        report.found,
        100.0 * report.found as f64 / report.named.max(1) as f64,
        report.missing.len()
    );
    for hash in report.missing.iter().take(20) {
        println!("precompile: missing {hash}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_split_follows_ram_then_cores() {
        assert_eq!(default_split(4, Some(8)), (1, 4));
        assert_eq!(default_split(4, Some(16)), (2, 2));
        assert_eq!(default_split(6, Some(16)), (2, 3));
        assert_eq!(default_split(8, Some(16)), (2, 4));
        assert_eq!(default_split(12, Some(16)), (2, 6));
        assert_eq!(default_split(16, Some(16)), (2, 6));
        assert_eq!(default_split(24, Some(24)), (3, 6));
        assert_eq!(default_split(32, Some(24)), (3, 6));
        assert_eq!(default_split(32, Some(64)), (8, 4));
        assert_eq!(default_split(16, Some(32)), (4, 4));
        assert_eq!(default_split(4, None), (2, 2));
        assert_eq!(default_split(64, Some(128)), (8, 4));
        assert_eq!(default_split(12, Some(32)), (3, 4));
        for logical in [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 64] {
            for ram in [Some(8), Some(16), Some(24), Some(32), Some(64), None] {
                let (procs, threads) = default_split(logical, ram);
                assert!(procs >= 1 && threads >= 1);
                assert!(
                    procs * threads <= logical,
                    "oversubscribed {logical}T / {ram:?}GB with ({procs}, {threads})"
                );
            }
        }
    }

    #[test]
    fn groups_keep_first_seen_order_and_sum_weights() {
        let groups = group_by_primary([
            (0, "a", 5),
            (1, "b", 3),
            (2, "a", 0),
            (3, "c", 9),
            (4, "b", 1),
        ]);
        assert_eq!(
            groups,
            [
                Group {
                    ordinals: vec![0, 2],
                    weight: 6
                },
                Group {
                    ordinals: vec![1, 4],
                    weight: 4
                },
                Group {
                    ordinals: vec![3],
                    weight: 9
                },
            ]
        );
    }

    #[test]
    fn lpt_balances_bins_without_splitting_a_group() {
        let records: Vec<(u32, String, u64)> = (0..200u32)
            .map(|o| (o, format!("s{}", o % 37), u64::from(1 + (o * 7919) % 101)))
            .collect();
        let groups = group_by_primary(records.iter().map(|(o, p, w)| (*o, p.as_str(), *w)));
        let group_of: HashMap<u32, usize> = groups
            .iter()
            .enumerate()
            .flat_map(|(g, group)| group.ordinals.iter().map(move |&o| (o, g)))
            .collect();
        let total: u64 = groups.iter().map(|g| g.weight).sum();
        let heaviest = groups.iter().map(|g| g.weight).max().unwrap();
        let packed = lpt_pack(groups, 4);
        assert_eq!(packed.len(), 4);
        let mut seen: Vec<u32> = packed.iter().flat_map(|(_, o)| o.iter().copied()).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..200).collect::<Vec<_>>());
        let mut bin_of_group: HashMap<usize, usize> = HashMap::new();
        for (bin, (_, ordinals)) in packed.iter().enumerate() {
            for o in ordinals {
                assert_eq!(
                    *bin_of_group.entry(group_of[o]).or_insert(bin),
                    bin,
                    "group of {o} split"
                );
            }
        }
        let loads: Vec<u64> = packed.iter().map(|(load, _)| *load).collect();
        assert_eq!(loads.iter().sum::<u64>(), total);
        assert!(
            loads.iter().max().unwrap() - loads.iter().min().unwrap() <= heaviest,
            "{loads:?}"
        );
    }

    #[test]
    fn lpt_places_heaviest_groups_first_on_the_lightest_bin() {
        let groups = vec![
            Group {
                ordinals: vec![0],
                weight: 4,
            },
            Group {
                ordinals: vec![1],
                weight: 8,
            },
            Group {
                ordinals: vec![2],
                weight: 5,
            },
            Group {
                ordinals: vec![3],
                weight: 7,
            },
            Group {
                ordinals: vec![4],
                weight: 6,
            },
        ];
        assert_eq!(lpt_pack(groups, 2), [(17, vec![1, 2, 0]), (13, vec![3, 4])]);
        assert_eq!(
            lpt_pack(
                vec![Group {
                    ordinals: vec![9],
                    weight: 1
                }],
                4
            ),
            [(1, vec![9])]
        );
    }

    #[test]
    fn a_single_in_flight_crash_is_confirmed_alone_before_its_record_is_marked_faulty() {
        let mut run = ShardRun::new(vec![10, 11, 12, 13]);
        assert_eq!(run.next(), Next::Normal(vec![10, 11, 12, 13]));
        run.started(10);
        run.finished(10, true);
        run.started(11);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert!(run.faulty().is_empty());
        assert_eq!(run.next(), Next::Isolated(11));
        run.started(11);
        assert_eq!(run.exited(Exit::Crashed).faulty, [11]);
        assert_eq!(run.next(), Next::Normal(vec![12, 13]));
        run.started(12);
        run.finished(12, true);
        run.started(13);
        run.finished(13, true);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Finished);
        assert_eq!(run.faulty(), [11]);
    }

    #[test]
    fn a_crash_that_its_isolated_retry_survives_or_hangs_marks_nothing_faulty() {
        let mut run = ShardRun::new(vec![1, 2, 3]);
        run.started(1);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Isolated(1));
        run.started(1);
        run.finished(1, true);
        assert_eq!(run.exited(Exit::Clean), Exited::default());
        assert_eq!(run.next(), Next::Normal(vec![2, 3]));
        run.started(2);
        run.exited(Exit::Crashed);
        assert_eq!(run.next(), Next::Isolated(2));
        run.started(2);
        let exited = run.exited(Exit::Hung);
        assert_eq!(exited.abandoned, [2]);
        assert!(exited.faulty.is_empty());
        assert_eq!(run.next(), Next::Normal(vec![3]));
        assert!(run.faulty().is_empty());
    }

    #[test]
    fn shard_run_isolates_several_in_flight_records_one_thread_at_a_time() {
        let mut run = ShardRun::new(vec![1, 2, 3, 4]);
        run.started(1);
        run.started(2);
        run.started(3);
        run.finished(1, true);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Isolated(2));
        run.started(2);
        run.finished(2, true);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Isolated(3));
        run.started(3);
        assert_eq!(run.exited(Exit::Crashed).faulty, [3]);
        assert_eq!(run.next(), Next::Normal(vec![4]));
        run.started(4);
        run.finished(4, true);
        run.exited(Exit::Crashed);
        assert_eq!(run.next(), Next::Finished);
        assert_eq!(run.faulty(), [3]);
    }

    #[test]
    fn shard_run_gives_up_after_repeated_exits_without_progress() {
        let mut run = ShardRun::new(vec![5, 6]);
        for _ in 0..STARTUP_FAILURES - 1 {
            assert_eq!(run.exited(Exit::Crashed), Exited::default());
            assert_eq!(run.next(), Next::Normal(vec![5, 6]));
        }
        run.started(5);
        run.finished(5, true);
        run.exited(Exit::Crashed);
        assert_eq!(run.next(), Next::Normal(vec![6]));
        for _ in 0..STARTUP_FAILURES {
            run.exited(Exit::Crashed);
        }
        assert_eq!(run.next(), Next::GaveUp);
        assert!(run.faulty().is_empty());
    }

    #[test]
    fn a_hung_single_record_is_left_for_the_next_run_instead_of_marked_faulty() {
        let mut run = ShardRun::new(vec![1, 2, 3]);
        run.started(1);
        run.finished(1, true);
        run.started(2);
        let exited = run.exited(Exit::Hung);
        assert_eq!(exited.abandoned, [2]);
        assert_eq!(exited.requeued, [(1, true)]);
        assert!(exited.faulty.is_empty());
        assert_eq!(run.next(), Next::Normal(vec![1, 3]));
        run.started(3);
        run.started(1);
        assert_eq!(run.exited(Exit::Hung), Exited::default());
        assert_eq!(run.next(), Next::Isolated(1));
        assert!(run.faulty().is_empty());
    }

    #[test]
    fn a_worker_failing_after_its_records_compiles_them_again_and_gives_up_if_it_keeps_failing() {
        let mut run = ShardRun::new(vec![1, 2, 3]);
        run.started(1);
        run.finished(1, true);
        run.started(2);
        run.finished(2, false);
        let exited = run.exited(Exit::Failed);
        assert_eq!(exited.requeued, [(1, true), (2, false)]);
        assert!(exited.faulty.is_empty());
        assert_eq!(run.next(), Next::Normal(vec![1, 2, 3]));
        for _ in 1..STARTUP_FAILURES {
            run.started(1);
            run.finished(1, true);
            run.exited(Exit::Failed);
        }
        assert_eq!(run.next(), Next::GaveUp);
        assert!(run.faulty().is_empty());
    }

    #[test]
    fn a_worker_hung_after_its_last_record_compiles_them_again_instead_of_finishing() {
        let mut run = ShardRun::new(vec![1, 2]);
        run.started(1);
        run.finished(1, true);
        run.started(2);
        run.finished(2, false);
        let exit = exit_of(false, false, true, run.in_flight());
        assert_eq!(exit, Exit::Hung);
        let exited = run.exited(exit);
        assert_eq!(exited.requeued, [(1, true), (2, false)]);
        assert!(exited.faulty.is_empty() && exited.abandoned.is_empty());
        assert_eq!(run.next(), Next::Normal(vec![1, 2]));
        for _ in 1..STARTUP_FAILURES {
            run.started(1);
            run.finished(1, true);
            run.started(2);
            run.finished(2, true);
            run.exited(Exit::Hung);
        }
        assert_eq!(run.next(), Next::GaveUp);
        assert!(run.faulty().is_empty());
    }

    #[test]
    fn a_worker_exit_counts_as_clean_only_with_success_and_its_end_line() {
        assert_eq!(exit_of(true, true, false, false), Exit::Clean);
        assert_eq!(exit_of(true, false, false, false), Exit::Failed);
        assert_eq!(exit_of(false, true, false, false), Exit::Failed);
        assert_eq!(exit_of(false, false, false, true), Exit::Crashed);
        assert_eq!(exit_of(false, false, true, true), Exit::Hung);
        assert_eq!(exit_of(true, true, true, false), Exit::Hung);
    }

    #[test]
    fn reaping_a_worker_kills_it_after_the_limit_and_waits_for_it_only_so_long() {
        struct Fake {
            polls: u32,
            exits_after: Option<u32>,
            dies_when_killed: bool,
            killed: bool,
        }
        let poll = |fake: &mut Fake| {
            fake.polls += 1;
            let exited = fake.exits_after.is_some_and(|n| fake.polls >= n);
            Ok(if fake.killed && fake.dies_when_killed {
                Some(9)
            } else {
                exited.then_some(0)
            })
        };
        let kill_ok = |f: &mut Fake| {
            f.killed = true;
            Ok(())
        };
        let fake = |exits_after, dies_when_killed| Fake {
            polls: 0,
            exits_after,
            dies_when_killed,
            killed: false,
        };
        let short = Duration::from_millis(120);

        let mut stuck = fake(None, true);
        assert_eq!(reap(&mut stuck, short, short, poll, kill_ok).unwrap(), (9, true));
        assert!(stuck.killed && stuck.polls >= 2);

        let mut exiting = fake(Some(2), true);
        assert_eq!(reap(&mut exiting, Duration::from_secs(5), short, poll, kill_ok).unwrap(), (0, false));
        assert!(!exiting.killed);

        let mut unkillable = fake(None, false);
        let began = Instant::now();
        let error = reap(&mut unkillable, Duration::ZERO, short, poll, |_| {
            Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "access denied"))
        })
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(error.to_string().contains("access denied"), "{error}");
        assert!(began.elapsed() < Duration::from_secs(5));

        let mut ignores_kill = fake(None, false);
        let error = reap(&mut ignores_kill, Duration::ZERO, short, poll, kill_ok).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        assert!(ignores_kill.killed);

        let mut gone_before_kill = fake(Some(3), false);
        let reaped = reap(&mut gone_before_kill, Duration::ZERO, short, poll, |_| {
            Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "already exited"))
        });
        assert_eq!(reaped.unwrap(), (0, true));
    }

    #[test]
    fn parent_translation_threads_follow_ram() {
        assert_eq!(translate_threads(32, Some(8)), 6);
        assert_eq!(translate_threads(32, Some(16)), 12);
        assert_eq!(translate_threads(4, Some(16)), 4);
        assert_eq!(translate_threads(32, Some(24)), 18);
        assert_eq!(translate_threads(32, Some(64)), 32);
        assert_eq!(translate_threads(6, None), 6);
    }

    fn pipelines_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-precompile-app-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_worker_folder_is_fresh_and_its_catalog_a_copy() {
        let pipelines = pipelines_dir("private");
        std::fs::write(pipelines.join(CATALOG_FILE), b"catalog").unwrap();
        let private = private_dir(&pipelines, "1-2", 0);
        prepare_private(&pipelines, &private).unwrap();
        assert!(private.join(WORKER_SENTINEL).is_file());
        std::fs::write(private.join(CATALOG_FILE), b"worker-appended").unwrap();
        assert_eq!(std::fs::read(pipelines.join(CATALOG_FILE)).unwrap(), b"catalog");
        assert!(prepare_private(&pipelines, &private).is_err());
        assert_eq!(std::fs::read(pipelines.join(CATALOG_FILE)).unwrap(), b"catalog");
        let _ = std::fs::remove_dir_all(&pipelines);
    }

    #[test]
    fn a_second_parent_on_the_same_pipelines_is_refused() {
        let pipelines = pipelines_dir("lock");
        let held = lock_pipelines(&pipelines).unwrap();
        assert!(lock_pipelines(&pipelines).is_err());
        drop(held);
        assert!(lock_pipelines(&pipelines).is_ok());
        let _ = std::fs::remove_dir_all(&pipelines);
    }

    #[test]
    fn an_earlier_run_s_worker_roots_are_merged_before_its_folder_goes() {
        let pipelines = pipelines_dir("stale");
        let mut roots = b"VICROOT1".to_vec();
        roots.extend_from_slice(&3u32.to_le_bytes());
        roots.extend_from_slice(b"abc");
        let stale = pipelines.join(format!("{PRIVATE_PREFIX}77-1-w0"));
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::write(stale.join(WORKER_SENTINEL), b"").unwrap();
        std::fs::write(stale.join(ROOTS_FILE), &roots).unwrap();
        let unrelated = pipelines.join("blobs-keep");
        std::fs::create_dir_all(&unrelated).unwrap();
        assert_eq!(recover_stale_runs(&pipelines).unwrap(), 1);
        assert_eq!(std::fs::read(pipelines.join(ROOTS_FILE)).unwrap(), roots);
        assert!(!stale.exists());
        assert!(unrelated.is_dir());

        let broken = pipelines.join(format!("{PRIVATE_PREFIX}78-1-w0"));
        std::fs::create_dir_all(broken.join(ROOTS_FILE)).unwrap();
        std::fs::write(broken.join(WORKER_SENTINEL), b"").unwrap();
        assert!(recover_stale_runs(&pipelines).is_err());
        assert!(broken.exists());
        let _ = std::fs::remove_dir_all(&pipelines);
    }

    #[test]
    fn recovery_leaves_a_live_worker_s_folder_and_one_that_is_not_a_worker_s() {
        let pipelines = pipelines_dir("live");
        let mut roots = b"VICROOT1".to_vec();
        roots.extend_from_slice(&2u32.to_le_bytes());
        roots.extend_from_slice(b"xy");
        let with_roots = |name: &str| {
            let dir = pipelines.join(format!("{PRIVATE_PREFIX}{name}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(ROOTS_FILE), &roots).unwrap();
            dir
        };
        let foreign = with_roots("not-ours");
        let live = with_roots("90-1-w0");
        std::fs::write(live.join(WORKER_SENTINEL), b"").unwrap();
        let held = hold_worker_dir(&live).unwrap();
        assert!(hold_worker_dir(&live).is_err());

        assert_eq!(recover_stale_runs(&pipelines).unwrap(), 0);
        assert!(!pipelines.join(ROOTS_FILE).exists());
        assert!(foreign.join(ROOTS_FILE).is_file());
        assert!(live.join(ROOTS_FILE).is_file());

        drop(held);
        assert_eq!(recover_stale_runs(&pipelines).unwrap(), 1);
        assert!(!live.exists());
        assert!(foreign.join(ROOTS_FILE).is_file());
        assert_eq!(std::fs::read(pipelines.join(ROOTS_FILE)).unwrap(), roots);
        let _ = std::fs::remove_dir_all(&pipelines);
    }

    #[test]
    fn a_worker_takes_its_folder_s_lock_before_it_reads_the_manifest() {
        let pipelines = pipelines_dir("claim");
        let private = private_dir(&pipelines, "5-1", 0);
        prepare_private(&pipelines, &private).unwrap();
        let manifest = private.join(MANIFEST_FILE);
        let held = hold_worker_dir(&private).unwrap();
        let refused = claim_worker_dir(&private, &manifest).unwrap_err();
        assert!(format!("{refused:#}").contains("another worker"), "{refused:#}");
        drop(held);
        assert!(claim_worker_dir(&private, &manifest).is_err());

        std::fs::write(&manifest, encode_manifest(&[4, 9])).unwrap();
        let (alive, ordinals) = claim_worker_dir(&private, &manifest).unwrap();
        assert_eq!(ordinals, [4, 9]);
        assert_eq!(recover_stale_runs(&pipelines).unwrap(), 0);
        assert!(manifest.is_file());
        drop(alive);
        assert_eq!(collect_worker_dir(&private, &pipelines).unwrap(), Some(0));
        assert!(!manifest.exists());
        assert!(claim_worker_dir(&private, &manifest).is_err());
        let _ = std::fs::remove_dir_all(&pipelines);
    }

    #[test]
    fn a_worker_folder_still_held_after_a_failed_reap_is_neither_merged_nor_cleaned() {
        let pipelines = pipelines_dir("held");
        let mut roots = b"VICROOT1".to_vec();
        roots.extend_from_slice(&2u32.to_le_bytes());
        roots.extend_from_slice(b"pq");
        let private = private_dir(&pipelines, "6-1", 0);
        prepare_private(&pipelines, &private).unwrap();
        std::fs::write(private.join(ROOTS_FILE), &roots).unwrap();
        std::fs::create_dir_all(private.join(SHADERS_DIR)).unwrap();
        std::fs::write(private.join(MANIFEST_FILE), encode_manifest(&[1])).unwrap();
        let alive = hold_worker_dir(&private).unwrap();

        assert_eq!(collect_worker_dir(&private, &pipelines).unwrap(), None);
        assert!(!pipelines.join(ROOTS_FILE).exists());
        assert!(private.join(SHADERS_DIR).is_dir());
        assert!(private.join(MANIFEST_FILE).is_file());

        drop(alive);
        assert_eq!(collect_worker_dir(&private, &pipelines).unwrap(), Some(1));
        assert_eq!(std::fs::read(pipelines.join(ROOTS_FILE)).unwrap(), roots);
        assert!(!private.join(SHADERS_DIR).exists());
        assert!(claim_worker_dir(&private, &private.join(MANIFEST_FILE)).is_err());
        let _ = std::fs::remove_dir_all(&pipelines);
    }

    #[test]
    fn a_run_whose_only_record_hung_its_worker_fails() {
        let mut run = ShardRun::new(vec![5]);
        run.started(5);
        assert_eq!(run.exited(Exit::Hung).abandoned, [5]);
        assert_eq!(run.next(), Next::Finished);
        assert_eq!(run.abandoned(), [5]);
        let failed = verdict(&[], run.abandoned(), 0).unwrap_err();
        assert!(format!("{failed:#}").contains("[5]"), "{failed:#}");

        let mut clean = ShardRun::new(vec![5]);
        clean.started(5);
        clean.finished(5, true);
        assert_eq!(clean.exited(Exit::Clean), Exited::default());
        assert!(clean.abandoned().is_empty());
        assert!(verdict(&[], clean.abandoned(), 0).is_ok());
    }

    #[test]
    fn a_run_that_left_a_worker_shard_unmerged_fails() {
        assert!(verdict(&[], &[], 0).is_ok());
        let failed = verdict(&[], &[], 2).unwrap_err();
        assert!(format!("{failed:#}").contains("2 worker shards"), "{failed:#}");
        assert!(verdict(&["worker 1 stopped".to_owned()], &[], 0).is_err());
    }

    #[test]
    fn manifest_round_trips_and_rejects_damage() {
        let ordinals = vec![0, 7, u32::MAX, 3];
        let bytes = encode_manifest(&ordinals);
        assert_eq!(decode_manifest(&bytes), Some(ordinals));
        assert_eq!(decode_manifest(&encode_manifest(&[])), Some(Vec::new()));
        assert_eq!(decode_manifest(&bytes[..bytes.len() - 1]), None);
        let mut wrong = bytes.clone();
        wrong[0] ^= 1;
        assert_eq!(decode_manifest(&wrong), None);
    }

    #[test]
    fn worker_lines_parse_and_other_output_is_ignored() {
        assert_eq!(parse_line("@pc start 42\r\n"), Some(Line::Start(42)));
        assert_eq!(parse_line("@pc done 42 1"), Some(Line::Done(42, true)));
        assert_eq!(parse_line("@pc done 43 0"), Some(Line::Done(43, false)));
        assert_eq!(
            parse_line("@pc scope C:\\c\\p d\\blobs-x"),
            Some(Line::Scope(PathBuf::from("C:\\c\\p d\\blobs-x")))
        );
        assert_eq!(
            parse_line("@pc dxcache status 0"),
            Some(Line::DiskCache("status 0".to_owned()))
        );
        assert_eq!(parse_line("@pc shaders 120 3"), Some(Line::Shaders(120, 3)));
        assert_eq!(parse_line("@pc end ok"), Some(Line::End));
        assert_eq!(parse_line("@pc end ok\r\n"), Some(Line::End));
        assert_eq!(parse_line("@pc end failed"), None);
        assert_eq!(parse_line("@pc end okay"), None);
        assert_eq!(parse_line("@pc end "), None);
        assert_eq!(parse_line("@pc shaders 120"), None);
        assert_eq!(parse_line("@pc start x"), None);
        assert_eq!(parse_line("INFO larp: start 1"), None);
    }

    #[test]
    fn coverage_counts_catalog_shaders_found_in_game_files() {
        let container = b"DXBC container bytes".as_slice();
        let hash = short_hash(container);
        assert_eq!(hash, blake3::hash(container).to_hex()[..16]);
        let named: HashSet<String> = [
            hash.clone(),
            "00000000000000aa".to_owned(),
            "00000000000000bb".to_owned(),
        ]
        .into();
        let in_game: HashSet<String> = [hash, "ffffffffffffffff".to_owned()].into();
        assert_eq!(
            coverage(&named, &in_game),
            Coverage {
                named: 3,
                found: 1,
                missing: vec!["00000000000000aa".to_owned(), "00000000000000bb".to_owned()]
            }
        );
    }

    #[test]
    fn disable_dxcache_defaults_to_zero_and_accepts_one() {
        use clap::Parser;
        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            args: Args,
        }
        let default_args = Wrapper::try_parse_from(["precompile", "--cache-dir", "c"]).unwrap().args;
        assert_eq!(default_args.disable_dxcache, 0, "DXCache warming must be enabled by default");
        let disabled = Wrapper::try_parse_from(["precompile", "--cache-dir", "c", "--disable-dxcache", "1"])
            .unwrap()
            .args;
        assert_eq!(disabled.disable_dxcache, 1);
    }

    #[test]
    fn resolve_pipelines_dir_honours_shell_env_and_settings_parity() {
        use clap::Parser;
        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            args: Args,
        }

        let root = std::env::temp_dir().join(format!("larp-pc-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let base = root.join("cache");
        let env_dir = root.join("env-pipelines");
        let settings_dir = root.join("settings-pipelines");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::create_dir_all(&env_dir).unwrap();
        std::fs::create_dir_all(&settings_dir).unwrap();

        let ini = root.join("settings.ini");
        std::fs::write(
            &ini,
            format!("[caches]\npipeline_cache_dir = {}\n", settings_dir.display()),
        )
        .unwrap();
        let ini_default = root.join("settings-default.ini");
        std::fs::write(&ini_default, "[caches]\npipeline_cache_dir = default\n").unwrap();

        // 1. Bare default falls back to <cache_dir>/pipelines.
        assert_eq!(resolve_pipelines_dir_from(&base, None, None), base.join("pipelines"));
        assert_eq!(
            resolve_pipelines_dir_from(&base, Some(std::ffi::OsStr::new("  ")), Some(&ini_default)),
            base.join("pipelines")
        );

        // 2. Settings-only `pipeline_cache_dir` finds catalog present ONLY there.
        std::fs::write(settings_dir.join(CATALOG_FILE), b"VICPSOS2").unwrap();
        let resolved_settings = resolve_pipelines_dir_from(&base, None, Some(&ini));
        assert_eq!(resolved_settings, settings_dir);
        assert!(resolved_settings.join(CATALOG_FILE).is_file());
        assert!(!base.join("pipelines").join(CATALOG_FILE).is_file());

        // 3. Shell-only `LARP_PIPELINE_CACHE_DIR` overrides settings and finds catalog ONLY there.
        std::fs::write(env_dir.join(CATALOG_FILE), b"VICPSOS2").unwrap();
        let resolved_env = resolve_pipelines_dir_from(&base, Some(env_dir.as_os_str()), Some(&ini));
        assert_eq!(resolved_env, env_dir);
        assert!(resolved_env.join(CATALOG_FILE).is_file());

        // 4. Worker argv forwards `--settings` and round-trips through clap Args.
        let argv = worker_args(&base, Some(&ini), Path::new("m.bin"), "1-0", 4, 0);
        let parsed = Wrapper::try_parse_from(&argv).unwrap().args;
        assert_eq!(parsed.settings.as_deref(), Some(ini.as_path()));
        assert_eq!(parsed.disable_dxcache, 0);
        assert_eq!(
            resolve_pipelines_dir_from(&parsed.cache_dir, None, parsed.settings.as_deref()),
            settings_dir
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn absent_drive_override_falls_back_to_cache_pipelines_and_skip_missing_catalog() {
        use clap::Parser;
        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            args: Args,
        }

        let root = std::env::temp_dir().join(format!("larp-pc-absent-drive-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let base = root.join("cache");
        let fallback_pipes = base.join("pipelines");
        std::fs::create_dir_all(&fallback_pipes).unwrap();

        // Pick a guaranteed-absent Windows drive letter (fallback to a file-blocked parent).
        let absent_dir = ('Q'..='Y')
            .map(|d| PathBuf::from(format!("{d}:\\")))
            .find(|p| !p.exists())
            .map(|drive| drive.join("larp-absent-drive-pipelines"))
            .unwrap_or_else(|| {
                let blocker = root.join("blocker-file");
                std::fs::write(&blocker, b"not-a-dir").unwrap();
                blocker.join("child-pipelines")
            });

        let ini = root.join("settings.ini");
        std::fs::write(
            &ini,
            format!("[caches]\npipeline_cache_dir = {}\n", absent_dir.display()),
        )
        .unwrap();

        // Catalog exists ONLY in the fallback `<cache>/pipelines` folder.
        std::fs::write(fallback_pipes.join(CATALOG_FILE), b"VICPSOS2").unwrap();

        // 1. Absent drive in LARP_PIPELINE_CACHE_DIR falls back to `<cache>/pipelines` and finds catalog.
        let resolved_env = resolve_pipelines_dir_from(&base, Some(absent_dir.as_os_str()), None);
        assert_eq!(resolved_env, fallback_pipes);
        assert!(resolved_env.join(CATALOG_FILE).is_file());

        // 2. Absent drive in settings.ini `pipeline_cache_dir` also falls back to `<cache>/pipelines`.
        let resolved_ini = resolve_pipelines_dir_from(&base, None, Some(&ini));
        assert_eq!(resolved_ini, fallback_pipes);
        assert!(resolved_ini.join(CATALOG_FILE).is_file());

        // 3. With no catalog anywhere, `--skip-missing-catalog` exits Ok(()) cleanly (first-boot skip),
        //    whereas omitting the flag still returns an error.
        let empty_cache = root.join("empty-cache");
        std::fs::create_dir_all(&empty_cache).unwrap();
        let skip_args = Wrapper::try_parse_from([
            "precompile",
            "--cache-dir",
            empty_cache.to_str().unwrap(),
            "--settings",
            ini.to_str().unwrap(),
            "--skip-missing-catalog",
        ])
        .unwrap()
        .args;
        assert!(skip_args.skip_missing_catalog);
        run(&skip_args).expect("first-boot skip must succeed cleanly when catalog is absent");

        let strict_args = Wrapper::try_parse_from([
            "precompile",
            "--cache-dir",
            empty_cache.to_str().unwrap(),
            "--settings",
            ini.to_str().unwrap(),
        ])
        .unwrap()
        .args;
        assert!(!strict_args.skip_missing_catalog);
        assert!(run(&strict_args).is_err(), "strict CLI mode must fail when catalog is absent");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn title_dir_and_redirected_data_dir_resolve_settings_matching_run_rs() {
        let root = std::env::temp_dir().join(format!("larp-pc-datadir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = root.join("cache");
        let title_dir = root.join("game");
        let orig_data = root.join("orig-data");
        let redirected_data = root.join("redirected-data");
        let orig_pipes = root.join("orig-pipes");
        let redirected_pipes = root.join("redirected-pipes");
        let explicit_pipes = root.join("explicit-pipes");
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::create_dir_all(&title_dir).unwrap();
        std::fs::create_dir_all(orig_data.join("1234ABCD")).unwrap();
        std::fs::create_dir_all(redirected_data.join("1234ABCD")).unwrap();
        std::fs::create_dir_all(redirected_data.join("00000000")).unwrap();
        std::fs::create_dir_all(&orig_pipes).unwrap();
        std::fs::create_dir_all(&redirected_pipes).unwrap();
        std::fs::create_dir_all(&explicit_pipes).unwrap();

        std::fs::write(
            orig_data.join("1234ABCD").join("settings.ini"),
            format!("[caches]\npipeline_cache_dir = {}\n", orig_pipes.display()),
        )
        .unwrap();
        std::fs::write(
            redirected_data.join("00000000").join("settings.ini"),
            "[caches]\npipeline_cache_dir = default\n",
        )
        .unwrap();
        std::fs::write(
            redirected_data.join("1234ABCD").join("settings.ini"),
            format!("[caches]\npipeline_cache_dir = {}\n", redirected_pipes.display()),
        )
        .unwrap();
        // Catalog exists ONLY under the redirected data dir's configured pipeline cache.
        std::fs::write(redirected_pipes.join(CATALOG_FILE), b"VICPSOS2").unwrap();

        let manifests = [
            (
                "unnamespaced",
                "<Game><TitleId>1234abcd</TitleId></Game>",
            ),
            (
                "default-namespaced",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?><Game xmlns=\"http://schemas.microsoft.com/gaming/2018/gameconfig\" configVersion=\"1\"><TitleId>1234abcd</TitleId></Game>",
            ),
        ];

        for (label, xml) in manifests {
            std::fs::write(title_dir.join("MicrosoftGame.config"), xml).unwrap();
            let settings = resolve_settings_path(None, Some(&title_dir), Some(&redirected_data))
                .expect("must resolve redirected settings.ini");
            assert_eq!(
                settings,
                redirected_data.join("1234ABCD").join("settings.ini"),
                "{label} manifest must resolve 1234ABCD (not 00000000)"
            );
            let resolved = resolve_pipelines_dir_from(&cache, None, Some(&settings));
            assert_eq!(resolved, redirected_pipes, "{label} manifest must find redirected catalog");
            assert!(resolved.join(CATALOG_FILE).is_file());
            assert!(!orig_pipes.join(CATALOG_FILE).is_file());
        }

        // Deliberate CLI `--settings` override still takes precedence over `--title-dir`.
        let explicit_ini = root.join("explicit.ini");
        std::fs::write(
            &explicit_ini,
            format!("[caches]\npipeline_cache_dir = {}\n", explicit_pipes.display()),
        )
        .unwrap();
        let explicit = resolve_settings_path(
            Some(&explicit_ini),
            Some(&title_dir),
            Some(&redirected_data),
        )
        .expect("explicit --settings must win");
        assert_eq!(explicit, explicit_ini);
        assert_eq!(
            resolve_pipelines_dir_from(&cache, None, Some(&explicit)),
            explicit_pipes
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
