//! The offline batch: every shader found goes through the translator, and
//! what it cannot handle yet is tallied (decision 0003).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use larp_shader::emit::host::{self, Host};
use larp_shader::emit::{self, validator::Validator};
use larp_shader::structure::{self, Atom, LaneExit};
use larp_shader::{
    Container, FourCC, HwStage, NativeProgram, RootType, ShaderError, ir, native_programs,
};
use larp_shader::{io, resource};

use crate::shader::{MAX_FILE, Source, sources};
use larp_gpu::shader_cache::pc::PcPassTuple;
use larp_hle::modules::d3d12x::shader_replace;

#[derive(Default)]
struct Tally {
    containers: usize,
    duplicates: usize,
    programs: usize,
    translated: usize,
    instructions: usize,
    structured: usize,
    vector: usize,
    guarded: usize,
    /// Guards that read a mask the pass cannot see into.
    opaque: usize,
    lane_branches: usize,
    uniform_branches: usize,
    tracked: usize,
    loaded: usize,
    built: usize,
    constant: usize,
    /// Descriptors and scalar accesses with a computed address term.
    dynamic: usize,
    scalar: usize,
    used: usize,
    /// Used-resource entries whose root parameter no descriptor traces
    /// to, by resource and root type.
    untraced_used: BTreeMap<String, usize>,
    /// Root parameters descriptors trace to that no used entry names.
    unlisted: usize,
    /// Vertex and pixel programs, and those whose I/O was raised.
    io_programs: usize,
    io_raised: usize,
    interpolated: usize,
    vertex_values: usize,
    /// Exports by target kind.
    exports: BTreeMap<&'static str, usize>,
    /// Exports still packed as f16 pairs after the export patch.
    compressed: usize,
    /// Vertex and pixel programs every earlier stage handled, and how far
    /// emission got with them.
    emit_programs: usize,
    emitted: usize,
    validated: usize,
    pipelines: usize,
    /// The same for compute programs.
    cs_programs: usize,
    cs_emitted: usize,
    cs_validated: usize,
    cs_pipelines: usize,
    /// The same for mesh programs.
    ms_programs: usize,
    ms_emitted: usize,
    ms_validated: usize,
    ms_pipelines: usize,
    /// Programs whose code was replaced by our own (`shader_replace`).
    replaced: usize,
    /// Pixel programs emitted whose killed lanes go on with their quad, their kills (a quad
    /// without a live lane leaves there; every lane goes on), and those translated with
    /// killed lanes leaving at the kill, as before (`structure::without_live_quads`).
    live_quads: usize,
    live_quad_kills: [usize; 2],
    live_quads_before: usize,
    /// Compute programs emitted as console waves in two host waves that meet around their LDS
    /// accesses (`emit::HostShader::lds_meetings`), and their meetings made and left out.
    lds_split: usize,
    lds_meetings: [usize; 2],
    /// Reason → programs stopped by it, and the first one.
    failed: BTreeMap<String, (usize, String)>,
    /// With `--list`: one line per program and outcome.
    list: bool,
    lines: Vec<String>,
}

impl Tally {
    fn fail(&mut self, reason: String, example: impl FnOnce() -> String) {
        if self.list {
            let e = example();
            self.lines.push(format!("{e}  {reason}"));
            self.failed.entry(reason).or_insert((0, e)).0 += 1;
            return;
        }
        self.failed
            .entry(reason)
            .or_insert_with(|| (0, example()))
            .0 += 1;
    }

    fn merge(&mut self, other: Tally) {
        self.containers += other.containers;
        self.duplicates += other.duplicates;
        self.programs += other.programs;
        self.translated += other.translated;
        self.instructions += other.instructions;
        self.structured += other.structured;
        self.vector += other.vector;
        self.guarded += other.guarded;
        self.opaque += other.opaque;
        self.lane_branches += other.lane_branches;
        self.uniform_branches += other.uniform_branches;
        self.tracked += other.tracked;
        self.loaded += other.loaded;
        self.built += other.built;
        self.constant += other.constant;
        self.dynamic += other.dynamic;
        self.scalar += other.scalar;
        self.used += other.used;
        for (k, n) in other.untraced_used {
            *self.untraced_used.entry(k).or_default() += n;
        }
        self.unlisted += other.unlisted;
        self.io_programs += other.io_programs;
        self.io_raised += other.io_raised;
        self.interpolated += other.interpolated;
        self.vertex_values += other.vertex_values;
        self.compressed += other.compressed;
        self.emit_programs += other.emit_programs;
        self.emitted += other.emitted;
        self.validated += other.validated;
        self.pipelines += other.pipelines;
        self.cs_programs += other.cs_programs;
        self.cs_emitted += other.cs_emitted;
        self.cs_validated += other.cs_validated;
        self.cs_pipelines += other.cs_pipelines;
        self.ms_programs += other.ms_programs;
        self.ms_emitted += other.ms_emitted;
        self.ms_validated += other.ms_validated;
        self.ms_pipelines += other.ms_pipelines;
        self.replaced += other.replaced;
        self.live_quads += other.live_quads;
        self.live_quad_kills[0] += other.live_quad_kills[0];
        self.live_quad_kills[1] += other.live_quad_kills[1];
        self.live_quads_before += other.live_quads_before;
        self.lds_split += other.lds_split;
        self.lds_meetings[0] += other.lds_meetings[0];
        self.lds_meetings[1] += other.lds_meetings[1];
        for (k, n) in other.exports {
            *self.exports.entry(k).or_default() += n;
        }
        self.lines.extend(other.lines);
        for (reason, (n, example)) in other.failed {
            self.failed.entry(reason).or_insert((0, example)).0 += n;
        }
    }
}

/// The optional checks after emission, one set per thread.
struct Checks {
    validator: Option<Validator>,
    host: Option<(Host, emit::HostShader)>,
}

fn pc_bindless_env_enabled() -> bool {
    std::env::var("LARP_PC_BINDLESS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

pub fn run(
    paths: Vec<PathBuf>,
    validate: bool,
    pipelines: bool,
    list: bool,
    jobs: Option<usize>,
) -> Result<()> {
    if pc_bindless_env_enabled() {
        return run_pc_bindless(paths, validate, list, jobs);
    }
    let paths = crate::default_paths(paths)?;
    // As the layer does, with our replacements (`shader_replace`).
    shader_replace::open().map_err(anyhow::Error::msg)?;
    // `LARP_HOST_MAX_WAVE=32`: translate as for a host whose waves have
    // at most 32 lanes (as the runtime does on such a card).
    if let Some(n) = std::env::var("LARP_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()) {
        larp_shader::emit::set_host_max_wave(n);
    }
    let dll = validate.then(Validator::default_path).flatten();
    if validate {
        Validator::load(dll.as_deref()).map_err(anyhow::Error::msg)?;
        println!(
            "validator    {}",
            dll.as_ref()
                .map_or("dxil.dll".into(), |p| p.display().to_string())
        );
    }
    if pipelines {
        Host::new().map_err(anyhow::Error::msg)?;
    }
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let seen = Mutex::new(HashSet::new());
    let total = Mutex::new(Tally::default());
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            let named = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        if larp_tracy::ON {
                            let n = named.fetch_add(1, Ordering::Relaxed);
                            larp_tracy::thread_name(&format!("larp-translate-{n}"));
                        }
                        let mut t = Tally {
                            list,
                            ..Tally::default()
                        };
                        let mut checks = Checks {
                            validator: validate
                                .then(|| Validator::load(dll.as_deref()).ok())
                                .flatten(),
                            host: pipelines
                                .then(|| Host::new().ok().map(|h| (h, host::stub_ps())))
                                .flatten(),
                        };
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            translate(job, entry.path(), &seen, &mut t, &mut checks);
                        }
                        lock(&total).merge(t);
                    });
                }
            });
        }
    }
    let t = total.into_inner().unwrap_or_else(|e| e.into_inner());
    println!(
        "containers   {} ({} duplicates skipped)",
        t.containers, t.duplicates
    );
    println!(
        "programs     {} translated of {} ({} IR instructions)",
        t.translated, t.programs, t.instructions
    );
    println!(
        "structured   {} of {} ({} vector instructions, {} guarded, {} on opaque masks; \
         branches {} per lane, {} uniform)",
        t.structured,
        t.translated,
        t.vector,
        t.guarded,
        t.opaque,
        t.lane_branches,
        t.uniform_branches
    );
    println!(
        "resources    {} of {} tracked (descriptors {} loaded, {} built, {} constant; \
         {} scalar accesses; {} with a computed term)",
        t.tracked, t.translated, t.loaded, t.built, t.constant, t.scalar, t.dynamic
    );
    println!(
        "  used-resource entries {}: {} not traced {:?}; {} traced parameters not listed",
        t.used,
        t.untraced_used.values().sum::<usize>(),
        t.untraced_used,
        t.unlisted
    );
    println!(
        "I/O          {} of {} vertex and pixel programs raised ({} interpolations, \
         {} vertex values; exports {:?}, {} still f16 pairs)",
        t.io_raised, t.io_programs, t.interpolated, t.vertex_values, t.exports, t.compressed
    );
    println!(
        "DXIL         {} emitted of {} vertex and pixel programs; {} validated, {} pipelines",
        t.emitted, t.emit_programs, t.validated, t.pipelines
    );
    println!(
        "             {} emitted of {} compute programs; {} validated, {} pipelines",
        t.cs_emitted, t.cs_programs, t.cs_validated, t.cs_pipelines
    );
    println!(
        "             {} emitted of {} mesh programs; {} validated, {} pipelines",
        t.ms_emitted, t.ms_programs, t.ms_validated, t.ms_pipelines
    );
    println!(
        "live quads   {} pixel programs whose killed lanes go on with their quad ({} kills a quad \
         without a live lane leaves at, {} every lane goes on past; listed with --list); {} \
         translated with them leaving at the kill, as before",
        t.live_quads, t.live_quad_kills[0], t.live_quad_kills[1], t.live_quads_before
    );
    println!(
        "LDS meetings {} compute programs whose console waves are two host waves meeting around their \
         LDS accesses: {} meetings made, {} left out where no LDS write lies since they met (listed with --list)",
        t.lds_split, t.lds_meetings[0], t.lds_meetings[1]
    );
    let [_, refused, untranslated] = shader_replace::counts();
    println!(
        "replaced     {} programs by our own code; {refused} replacements refused, {untranslated} for programs that do not translate",
        t.replaced
    );
    let mut lines = t.lines;
    lines.sort();
    for l in lines {
        println!("{l}");
    }
    let mut failed: Vec<_> = t.failed.into_iter().collect();
    failed.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (reason, (n, example)) in failed {
        println!("  {n:>7}  {reason}  (e.g. {example})");
    }
    Ok(())
}

fn translate(
    source: &Source,
    path: &Path,
    seen: &Mutex<HashSet<blake3::Hash>>,
    t: &mut Tally,
    checks: &mut Checks,
) {
    let example = || format!("{}{}", path.display(), source.label());
    let Some(bytes) = source.bytes() else {
        return t.fail("corrupt record".into(), example);
    };
    // The hash a run's log names the shader by (`hash=` in "first bind",
    // "shader does not translate", "host pipeline refused").
    let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
    // `LARP_TRANSLATE_ONLY=<hash,hash...>` (each the start of a program's hash): only those
    // programs, for reading one program's translation or its ray-query sites without the
    // minutes the whole set takes.
    static ONLY: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let only = ONLY.get_or_init(|| {
        std::env::var("LARP_TRANSLATE_ONLY")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect()
    });
    if !only.is_empty() && !only.iter().any(|h| hash.starts_with(h.as_str())) {
        return;
    }
    let _zone = larp_tracy::zone!("translate (offline)", "{hash}");
    let example = || format!("{}{} #{hash}", path.display(), source.label());
    t.containers += 1;
    let Ok(container) = Container::parse(&bytes) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    let Some(dxil) = container.part(FourCC::DXIL).map(|p| p.data) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    // `~`: the hash of the code alone; containers that differ only around
    // it are translated once, the others listed as duplicates of it.
    let code = blake3::hash(dxil);
    let code8 = code.to_hex()[..8].to_owned();
    let example = || format!("{} ~{code8}", example());
    if !lock(seen).insert(code) {
        t.duplicates += 1;
        if t.list {
            t.lines.push(format!("{}  duplicate", example()));
        }
        return;
    }
    let programs = match native_programs(dxil) {
        Ok(p) => p,
        Err(e) => return t.fail(e.to_string(), example),
    };
    translate_programs(&container, &hash, programs, &example, t, checks);
}

fn translate_programs(
    container: &Container,
    hash: &str,
    programs: Vec<NativeProgram>,
    example: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &mut Checks,
) {
    for p in programs {
        // A pixel program whose killed lanes go on with their quad and does not translate so:
        // once more with them leaving at the kill, as `emit::translate` does
        // (`structure::without_live_quads`).
        let mut first = Tally { list: t.list, ..Tally::default() };
        let emitted = translate_program(container, hash, &p, example, &mut first, checks);
        let quads = || {
            larp_shader::spill::build(&p).is_ok_and(|q| !structure::live_quad_sources(&q).is_empty())
        };
        if emitted || !quads() {
            t.merge(first);
            continue;
        }
        let mut again = Tally { list: t.list, ..Tally::default() };
        if structure::without_live_quads(|| translate_program(container, hash, &p, example, &mut again, checks)) {
            again.live_quads_before += 1;
            if again.list {
                // (the reason, and where: the example's offset)
                let why = first.failed.iter().next().map_or(String::new(), |(why, (_, e))| {
                    format!("{why}{}", e.rfind(" at 0x").map_or("", |at| &e[at..]))
                });
                again.lines.push(format!(
                    "{} {:?}  killed lanes leave at the kill, as before (going on with their quad: {why})",
                    example(),
                    p.stage
                ));
            }
        }
        t.merge(again);
    }
}

/// [`translate_programs`] of one program: whether it was emitted.
fn translate_program(
    container: &Container,
    hash: &str,
    p: &NativeProgram,
    example: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &mut Checks,
) -> bool {
    let _zone = larp_tracy::zone!("translate program", "{:?}", p.stage);
    t.programs += 1;
    let mut emitted = false;
    match larp_shader::spill::build(p) {
        Ok(program) => {
            emit::sites::report_offline(container, p, &program);
            // Listed structure walks as host ray queries, as the layer translates them.
            let program = emit::sites::substituted(container, p, &program).unwrap_or(program);
            t.translated += 1;
            t.instructions += program.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
            // Per-lane descriptors are traced on the per-lane form; its
            // failure is listed after the resources' and I/O's.
            let structured = structure::structure(&program);
            let lanes = structured.as_ref().ok();
            let res = match resource::track(&program, &p.layout, p.stage, lanes) {
                Ok(r) => {
                    tally_resources(p, &r, t);
                    Some(r)
                }
                Err(ShaderError::Unsupported { offset, what }) => {
                    t.fail(format!("resources: {what}"), || {
                        format!("{} {:?} at {offset:#x}", example(), p.stage)
                    });
                    None
                }
                Err(e) => {
                    t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage));
                    None
                }
            };
            let graphics = matches!(p.stage, HwStage::Vs | HwStage::Ps);
            let compute = p.stage == HwStage::Cs;
            let mut raised = None;
            if graphics || compute || p.stage == HwStage::Ms {
                t.io_programs += usize::from(graphics);
                match io::raise(&program, p) {
                    Ok(r) => {
                        if graphics {
                            tally_io(&r, t);
                        }
                        raised = Some(r);
                    }
                    Err(ShaderError::Unsupported { offset, what }) => t
                        .fail(format!("I/O: {what}"), || {
                            format!("{} {:?} at {offset:#x}", example(), p.stage)
                        }),
                    Err(e) => t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage)),
                }
            }
            let structured = match structured {
                Ok(s) => {
                    tally_structured(&program, &s, t);
                    Some(s)
                }
                Err(e) => {
                    let reason = match e {
                        ShaderError::Unsupported { what, .. } => format!("structure: {what}"),
                        ShaderError::Isa { reason, .. } => format!("structure: {reason}"),
                        e => e.to_string(),
                    };
                    t.fail(reason, || format!("{} {:?}", example(), p.stage));
                    None
                }
            };
            if let (Some(r), Some(i), Some(s)) = (res, raised, structured) {
                let label = || format!("{} {:?}", example(), p.stage);
                *counter(t, p.stage, 0) += 1;
                match emit::emit(container, p, &program, &s, &i, &r) {
                    Ok(mut shader) => {
                        *counter(t, p.stage, 1) += 1;
                        emitted = true;
                        // Kills whose killed lanes go on with their quad.
                        let [by_quad, on] = emit::live_quads_lowered();
                        if by_quad + on > 0 {
                            t.live_quads += 1;
                            t.live_quad_kills[0] += by_quad as usize;
                            t.live_quad_kills[1] += on as usize;
                            if t.list {
                                t.lines.push(format!(
                                    "{}  killed lanes go on with their quad: {by_quad} kills a quad without a live lane leaves at, {on} every lane goes on past",
                                    label()
                                ));
                            }
                        }
                        let [made, left] = shader.lds_meetings;
                        if made + left > 0 {
                            t.lds_split += 1;
                            t.lds_meetings[0] += made as usize;
                            t.lds_meetings[1] += left as usize;
                            if t.list {
                                t.lines.push(format!("{}  LDS meetings: {made} made, {left} left out", label()));
                            }
                        }
                        // As the layer does, our own code in place of
                        // the translation's; the checks below are then of it.
                        let replaced = shader_replace::stage_name(shader.stage)
                            .and_then(|stage| shader_replace::apply(hash, stage, &mut shader));
                        if let Some(file) = replaced {
                            t.replaced += 1;
                            if t.list {
                                t.lines.push(format!("{}  replaced by {}", label(), file.display()));
                            }
                        }
                        check(shader, t, checks, label);
                    }
                    Err(ShaderError::Unsupported { offset, what }) => t
                        .fail(format!("emit: {what}"), || {
                            format!("{} at {offset:#x}", label())
                        }),
                    Err(e) => t.fail(format!("emit: {e}"), label),
                }
            }
        }
        Err(e) => {
            let reason = match e {
                ShaderError::Unsupported { what, .. } => format!("unsupported: {what}"),
                e => e.to_string(),
            };
            t.fail(reason, || format!("{} {:?}", example(), p.stage));
        }
    }
    if !emitted && let Some(stage) = shader_replace::stage_name(p.stage) {
        // As the layer does: a replacement with an interface of its own made from the layout.
        let replaced = shader_replace::without_translation(hash, stage, p).and_then(|mut shader| {
            shader_replace::apply(hash, stage, &mut shader).map(|file| (shader, file))
        });
        match replaced {
            Some((shader, file)) => {
                t.replaced += 1;
                let label = || format!("{} {:?}", example(), p.stage);
                if t.list {
                    t.lines.push(format!("{}  replaced without a translation by {}", label(), file.display()));
                }
                check(shader, t, checks, label);
            }
            None => shader_replace::untranslated(hash, stage),
        }
    }
    emitted
}

/// Validates an emitted shader if asked to.
fn check(
    mut shader: emit::HostShader,
    t: &mut Tally,
    checks: &mut Checks,
    label: impl Fn() -> String,
) {
    if t.list && !shader.half_views.is_empty() {
        t.lines.push(format!(
            "{}  moves halves as unsigned integers through table places {:?} ({} accesses)",
            label(),
            shader.half_views,
            shader.half_accesses
        ));
    }
    if t.list && !shader.slot_views.is_empty() {
        t.lines.push(format!(
            "{}  takes as a view's slot alone the table entries (table, entry) {:?}",
            label(),
            shader.slot_views
        ));
    }
    if t.list && shader.root_srvs.contains(&emit::SLOT_SHIFTS) {
        t.lines.push(format!("{}  adds raw view shifts (t253)", label()));
    }
    // `LARP_EMIT_DUMP` with `--list`: every emitted shader as a file.
    if t.list
        && let Ok(dir) = std::env::var("LARP_EMIT_DUMP")
    {
        let name: String = label()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let _ = std::fs::write(
            format!("{dir}/{}.dxil", &name[name.len().saturating_sub(100)..]),
            &shader.dxil,
        );
    }
    if let Some((h, stub_ps)) = &checks.host {
        let made = match shader.stage {
            HwStage::Vs => h.pipeline(&shader, stub_ps).map(drop),
            HwStage::Cs => h.compute_pipeline(&shader).map(drop),
            HwStage::Ms => h.mesh_pipeline(&shader, stub_ps).map(drop),
            _ => host::stub_vs(&shader).and_then(|vs| h.pipeline(&vs, &shader).map(drop)),
        };
        match made {
            Ok(()) => {
                *counter(t, shader.stage, 3) += 1;
                if t.list {
                    t.lines.push(format!("{}  pipeline created", label()));
                }
            }
            Err(e) => t.fail(format!("pipeline: {e}"), &label),
        }
    }
    let Some(v) = checks.validator.as_mut() else {
        return;
    };
    match v.validate(&mut shader.dxil) {
        Ok(()) => {
            *counter(t, shader.stage, 2) += 1;
            if t.list {
                t.lines.push(format!("{}  validated", label()));
            }
        }
        Err(text) => {
            let first = text
                .lines()
                .find(|l| l.contains("error"))
                .unwrap_or(text.lines().next().unwrap_or(""))
                .to_owned();
            if let Ok(dir) = std::env::var("LARP_EMIT_DUMP") {
                let n = t
                    .failed
                    .get(&format!("validator: {first}"))
                    .map_or(0, |f| f.0);
                if n < 3 {
                    let name = format!(
                        "{dir}/{}_{n}",
                        first
                            .chars()
                            .filter(char::is_ascii_alphanumeric)
                            .take(40)
                            .collect::<String>()
                    );
                    let _ = std::fs::write(format!("{name}.dxil"), &shader.dxil);
                    let _ = std::fs::write(format!("{name}.txt"), format!("{}\n{text}", label()));
                }
            }
            t.fail(format!("validator: {first}"), label);
        }
    }
}

/// Emission counts of `stage`'s kind: 0 programs, 1 emitted, 2 validated,
/// 3 pipelines.
fn counter(t: &mut Tally, stage: HwStage, k: usize) -> &mut usize {
    let [a, b, c, d] = match stage {
        HwStage::Cs => [
            &mut t.cs_programs,
            &mut t.cs_emitted,
            &mut t.cs_validated,
            &mut t.cs_pipelines,
        ],
        HwStage::Ms => [
            &mut t.ms_programs,
            &mut t.ms_emitted,
            &mut t.ms_validated,
            &mut t.ms_pipelines,
        ],
        _ => [
            &mut t.emit_programs,
            &mut t.emitted,
            &mut t.validated,
            &mut t.pipelines,
        ],
    };
    [a, b, c, d].into_iter().nth(k).expect("0 to 3")
}

fn tally_io(r: &io::Io, t: &mut Tally) {
    t.io_raised += 1;
    for (_, i) in &r.interps {
        match i {
            io::Interp::Interpolated { .. } => t.interpolated += 1,
            io::Interp::Vertex { .. } => t.vertex_values += 1,
            io::Interp::Weighted { .. } => t.interpolated += 1,
        }
    }
    for e in &r.exports {
        let kind = match e.target {
            io::Target::Color(_) => "color",
            io::Target::Depth => "depth",
            io::Target::Null => "null",
            io::Target::Position(_) => "position",
            io::Target::Param { .. } => "param",
            io::Target::Unread => "unread param",
            io::Target::Primitive => "primitive",
            io::Target::PrimitiveParam { .. } => "primitive param",
        };
        *t.exports.entry(kind).or_default() += 1;
        t.compressed += usize::from(e.compressed);
    }
}

fn tally_resources(p: &NativeProgram, r: &resource::Resources, t: &mut Tally) {
    t.tracked += 1;
    t.scalar += r.scalar.len();
    t.dynamic += r.scalar.iter().filter(|s| s.1.dynamic.is_some()).count();
    let address = |load| r.scalar.iter().find(|s| s.0 == load).map(|s| s.1);
    let mut traced = HashSet::new();
    for leaf in r.descriptors.iter().flat_map(|d| d.source.leaves()) {
        let a = match *leaf {
            resource::Source::Loaded { load, .. } | resource::Source::Fetched { load, .. } => {
                t.loaded += 1;
                address(load)
            }
            resource::Source::Built { address, .. } => {
                t.built += 1;
                t.dynamic += usize::from(address.dynamic.is_some());
                Some(address)
            }
            resource::Source::Constant(_) => {
                t.constant += 1;
                None
            }
            resource::Source::Phi { .. }
            | resource::Source::Select { .. }
            | resource::Source::Lanes { .. }
            | resource::Source::LanePhi { .. } => {
                unreachable!("leaves are no phis, selects or per-lane choices")
            }
        };
        // Heaps hold dynamic resources, which no used entry lists; code
        // tables are no root parameter.
        if let Some(a) = a
            && a.param != resource::CODE
            && !matches!(
                p.layout[a.param].root,
                RootType::ResourceHeap | RootType::SamplerHeap
            )
        {
            traced.insert(p.layout[a.param].user_data);
        }
    }
    // Root constants are listed as a CBV, read straight from the SGPRs.
    traced.extend(
        r.params
            .iter()
            .map(|&(_, param, _)| &p.layout[param])
            .filter(|l| l.root == RootType::Constants)
            .map(|l| l.user_data),
    );
    let listed: HashSet<u8> = p.used.iter().map(|u| u.user_data).collect();
    t.used += p.used.len();
    // Immediate samplers are literals in the code: the distinct sampler
    // values (decoded) are matched against the listed entries, which do not
    // say which value is whose.
    let mut values: Vec<emit::StaticSampler> = Vec::new();
    for d in r
        .descriptors
        .iter()
        .filter(|d| d.role == resource::Role::Sampler)
    {
        for leaf in d.source.leaves() {
            if let resource::Source::Constant(words) = leaf
                && let Ok(w) = <[u32; 4]>::try_from(&words[..words.len().min(4)])
            {
                let s = emit::StaticSampler::from_words(w);
                if !values.contains(&s) {
                    values.push(s);
                }
            }
        }
    }
    // Engines often declare equal samplers at several registers, so equal
    // values may stand for several entries, but never more values than
    // entries.
    let immediate = p
        .used
        .iter()
        .filter(|u| u.root == RootType::ImmediateSampler)
        .count();
    let samplers_match = !values.is_empty() && values.len() <= immediate;
    let matched = |u: &&larp_shader::UsedResource| {
        if u.root == RootType::ImmediateSampler {
            samplers_match
        } else {
            traced.contains(&u.user_data)
        }
    };
    for u in p.used.iter().filter(|u| !matched(u)) {
        *t.untraced_used
            .entry(format!("{:?} via {:?}", u.kind, u.root))
            .or_default() += 1;
    }
    t.unlisted += traced.difference(&listed).count();
}

fn tally_structured(program: &ir::Program, s: &structure::Structured, t: &mut Tally) {
    t.structured += 1;
    for (block, guards) in program.blocks.iter().zip(&s.guards) {
        t.vector += block
            .insts
            .iter()
            .filter(|i| i.read(ir::Reg::S(ir::EXEC)).is_some())
            .count();
        for &g in guards.iter().flatten() {
            t.guarded += 1;
            let support = s.bools.support(g);
            t.opaque += usize::from(support.iter().any(|a| matches!(a, Atom::Opaque(..))));
        }
    }
    for exit in &s.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            if s.bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
            {
                t.uniform_branches += 1;
            } else {
                t.lane_branches += 1;
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}


/// Verified PC-mode translation result for one console shader container.
pub struct PcVerifiedContainer {
    pub plan: emit::PcTranslatePlan,
    pub audit: emit::PcDxilAudit,
    /// Present for the 5 Beer RR `rr_raw` sibling hashes when union-schema parity succeeded.
    pub rr_raw_sibling: Option<(emit::PcTranslatePlan, emit::PcDxilAudit)>,
}

fn verify_pc_plan_fail_closed(
    plan: &emit::PcTranslatePlan,
    validator: Option<&mut Validator>,
) -> Result<emit::PcDxilAudit, String> {
    let expected_root_sha = emit::universal_pc_root_blob_sha256();
    if plan.root_blob_sha256 != expected_root_sha {
        return Err("universal PC root blob SHA-256 mismatch".to_owned());
    }
    verify_pc_dxil_fail_closed(&plan.dxil, &plan.static_views, validator)
}

fn verify_pc_dxil_fail_closed(
    dxil: &[u8], views: &[larp_shader_abi::pc::PcStaticView], validator: Option<&mut Validator>,
) -> Result<emit::PcDxilAudit, String> {
    use larp_shader_abi::pc::{PC_STATIC_VIEW_SPACE, pc_static_view_slot};
    let audit = emit::verify_pc_dxil_bindings(dxil)?;
    for binding in audit.bindings.iter().filter(|b| b.space == PC_STATIC_VIEW_SPACE) {
        if !pc_static_view_slot(binding.kind, binding.lower_bound, binding.upper_bound)
            .is_some_and(|slot| views.iter().any(|view| view.slot == slot))
        {
            return Err("static DXIL descriptor lacks a linked source".to_owned());
        }
    }
    if let Some(v) = validator {
        let mut copy = dxil.to_vec();
        v.validate(&mut copy)
            .map_err(|e| format!("dxil.dll validation failed: {e}"))?;
    }
    Ok(audit)
}

fn program_hash(container: &[u8]) -> u64 {
    u64::from_be_bytes(blake3::hash(container).as_bytes()[..8].try_into().expect("8 bytes"))
}

pub fn translate_and_verify_pc_container(
    container_bytes: &[u8],
    mut validator: Option<&mut Validator>,
) -> Result<PcVerifiedContainer, String> {
    let extracted = emit::extract_pc_program(container_bytes, 0)
        .map_err(|e| format!("pc extract failed: {e:?}"))?;
    let shader_hash = program_hash(container_bytes);
    let is_rr_raw = emit::RR_RAW_SIBLING_HASHES.contains(&shader_hash);

    if is_rr_raw {
        let union_layout = emit::link_rr_raw_union_schema(&[&extracted], 0)
            .map_err(|e| format!("rr_raw union link failed: {e:?}"))?;
        let stock_plan = emit::translate_pc_with_layout(container_bytes, &union_layout)
            .map_err(|e| format!("pc stock translate failed: {e:?}"))?;
        let stock_audit = verify_pc_plan_fail_closed(&stock_plan, validator.as_deref_mut())?;

        let rr_raw_sibling = if emit::rr_raw_for(shader_hash) {
            let raw_plan = emit::translate_pc_rr_raw(
                container_bytes,
                emit::RrRaw::default(),
                Some(&union_layout),
            )
            .map_err(|e| format!("pc rr_raw translate failed: {e:?}"))?;
            let raw_audit = verify_pc_plan_fail_closed(&raw_plan, validator.as_deref_mut())?;
            if raw_plan.pass_layout.link_hash != stock_plan.pass_layout.link_hash {
                return Err("pc rr_raw sibling link_hash diverged from stock union schema".to_owned());
            }
            if raw_audit.uses_nvapi_op98 != stock_audit.uses_nvapi_op98 {
                return Err("pc rr_raw sibling NVAPI op98 usage diverged from stock".to_owned());
            }
            Some((raw_plan, raw_audit))
        } else {
            None
        };

        Ok(PcVerifiedContainer {
            plan: stock_plan,
            audit: stock_audit,
            rr_raw_sibling,
        })
    } else {
        let pass_layout = emit::link_pc_pass(extracted.family, 0, &[&extracted])
            .map_err(|e| format!("pc link_pc_pass failed: {e:?}"))?;
        let plan = emit::translate_pc_with_layout(container_bytes, &pass_layout)
            .map_err(|e| format!("pc translate failed: {e:?}"))?;
        let audit = verify_pc_plan_fail_closed(&plan, validator)?;
        Ok(PcVerifiedContainer {
            plan,
            audit,
            rr_raw_sibling: None,
        })
    }
}

/// Links and translates a multi-stage PC pipeline (`VS`/`MS` + `PS`, or `CS`) through
/// Lane 5's `translate_pc_linked` and verifies every stage fail-closed.
#[allow(dead_code)]
pub fn translate_and_verify_pc_linked(
    family: larp_shader_abi::pc::PcPipelineFamily,
    variant: u32,
    stage_containers: &[&[u8]],
    mut validator: Option<&mut Validator>,
) -> Result<(larp_shader_abi::pc::PcPassLayout, Vec<emit::PcTranslatePlan>), String> {
    let (layout, plans) = emit::translate_pc_linked(family, variant, stage_containers)
        .map_err(|e| format!("translate_pc_linked failed: {e:?}"))?;
    for plan in &plans {
        let _ = verify_pc_plan_fail_closed(plan, validator.as_deref_mut())?;
        if plan.pass_layout.link_hash != layout.link_hash {
            return Err("linked stage pass_layout link_hash mismatch".to_owned());
        }
    }
    Ok((layout, plans))
}

const COMPOSITE_VS: u64 = 0x7aff_bd5b_baa8_30f3;
const PQ_OUTPUT: [u64; 2] = [0x8652_ce39_74dd_e3c4, 0x76cf_2130_6691_cd0c];

// Count distinct verified graphics pairs, independent of stock/quad and startup variants.
fn hdr_output_metadata(pairs: &HashSet<[u64; 2]>) -> serde_json::Value {
    use larp_shader_abi::emit::hdr_join::{BLITS, PROGRAMS};
    let composites = pairs.iter().filter(|[vs, ps]| *vs == COMPOSITE_VS && PROGRAMS.contains(ps)).count();
    let blits = pairs.iter().filter(|[_, ps]| BLITS.contains(ps)).count();
    let pq = pairs.contains(&PQ_OUTPUT);
    let complete = pq && composites == PROGRAMS.len();
    serde_json::json!({
        "hdr_composites_baked": composites,
        "hdr_blits_baked": blits,
        "pq_blit_baked": usize::from(pq),
        "hdr_output_complete": complete,
        "composite_starts": if complete { vec!["sdr", "hdr"] } else if composites > 0 { vec!["sdr"] } else { vec![] },
    })
}

struct PcPackOut {
    dir: PathBuf,
    writer: Mutex<larp_gpu::shader_cache::pc::PcPackWriter>,
    sampler: [u8; 32],
    feature: u64,
    rr_keeps: Vec<u16>,
    rr_blend: emit::RrRtBlend,
    tuples: Vec<PcPassTuple>,
    needed: HashSet<u64>,
    containers: Mutex<HashMap<u64, (HwStage, Vec<u8>)>>,
}

impl PcPackOut {
    fn from_env(paths: &[PathBuf]) -> Result<Option<Self>> {
        let Some(dir) = std::env::var_os("LARP_PC_PACK_OUT").filter(|dir| !dir.is_empty()) else {
            return Ok(None);
        };
        let mut tuples = catalog_tuples(paths)?;
        if let Some(manifest) = std::env::var_os("LARP_PC_PASS_MANIFEST").filter(|path| !path.is_empty()) {
            tuples.extend(PcPassTuple::read_manifest(Path::new(&manifest)).map_err(anyhow::Error::msg)?);
        }
        Self::open(PathBuf::from(dir), tuples).map(Some)
    }

    fn open(dir: PathBuf, tuples: Vec<PcPassTuple>) -> Result<Self> {
        use larp_gpu::shader_cache::pc;
        std::fs::create_dir_all(&dir)?;
        let writer = pc::PcPackWriter::open(&dir).map_err(anyhow::Error::msg)?;
        let (sampler, feature) = writer.policies();
        let tuples: Vec<PcPassTuple> = tuples.into_iter().collect::<HashSet<_>>().into_iter().collect();
        let needed = tuples.iter().flat_map(|tuple| tuple.programs.iter().copied()).collect();
        Ok(Self {
            dir,
            writer: Mutex::new(writer),
            sampler,
            feature,
            rr_keeps: pc::pack_rr_keeps().map_err(anyhow::Error::msg)?,
            rr_blend: emit::rr_rt_blend(),
            tuples,
            needed,
            containers: Mutex::new(HashMap::new()),
        })
    }

    fn store(
        &self,
        container: &[u8],
        stage: HwStage,
        validator: Option<&mut Validator>,
        t: &mut PcTally,
        name: &dyn Fn() -> String,
    ) {
        let program = program_hash(container);
        if self.needed.contains(&program) {
            lock(&self.containers).insert(program, (stage, container.to_vec()));
        }
        if let Some(family) = larp_gpu::shader_cache::pc::key_family(stage) {
            let tuple = PcPassTuple { family, programs: vec![program], rectangles: false };
            self.pack(&tuple, &[container], validator, t, name);
        }
    }

    fn pack(
        &self,
        tuple: &PcPassTuple,
        containers: &[&[u8]],
        mut validator: Option<&mut Validator>,
        t: &mut PcTally,
        name: &dyn Fn() -> String,
    ) {
        for_each_hook_setting(tuple, || self.pack_variants(tuple, containers, validator.as_deref_mut(), t, name));
    }

    fn pack_variants(
        &self,
        tuple: &PcPassTuple,
        containers: &[&[u8]],
        mut validator: Option<&mut Validator>,
        t: &mut PcTally,
        name: &dyn Fn() -> String,
    ) {
        use larp_gpu::shader_cache::pc::{self, PcPassKey};
        let mut rasterized = HashSet::new();
        for variant in tuple.variants(&self.rr_keeps, self.rr_blend) {
            let key = PcPassKey::for_pass(tuple.family, containers, variant);
            let required = variant_required(variant, &rasterized);
            let stored = pc::translate_pc_pass(&key, containers, self.sampler, self.feature)
                .map_err(|why| (required, format!("{} pass: {why}", variant.name())))
                .and_then(|shaders| {
                    self.verify_and_store(&key, &shaders, validator.as_deref_mut()).map_err(|why| (true, why))?;
                    Ok(pc::rasterizes(&shaders))
                });
            match stored {
                Ok(rasterizes) => {
                    t.pc_packed += 1;
                    if rasterizes {
                        rasterized.insert(variant);
                    }
                }
                Err((false, _)) => t.pc_passed_over += 1,
                Err((true, why)) => t.fail_pack(why, name),
            }
        }
    }

    fn verify_and_store(
        &self,
        key: &larp_gpu::shader_cache::pc::PcPassKey,
        shaders: &[larp_gpu::shader_cache::pc::PcCachedShader],
        mut validator: Option<&mut Validator>,
    ) -> Result<(), String> {
        for shader in shaders {
            verify_pc_dxil_fail_closed(&shader.dxil, &shader.static_views, validator.as_deref_mut())?;
        }
        lock(&self.writer).store(key, shaders).map_err(|e| format!("pc pack store: {e}"))
    }

    fn verify_tuple_packed(&self, tuple: &PcPassTuple, stages: &[&[u8]], t: &mut PcTally, name: &dyn Fn() -> String) {
        for_each_hook_setting(tuple, || self.verify_variants_packed(tuple, stages, t, name));
    }

    fn verify_variants_packed(&self, tuple: &PcPassTuple, stages: &[&[u8]], t: &mut PcTally, name: &dyn Fn() -> String) {
        use larp_gpu::shader_cache::pc::{self, PcPassKey};
        let mut rasterized = HashSet::new();
        for variant in tuple.variants(&self.rr_keeps, self.rr_blend) {
            if !variant_required(variant, &rasterized) {
                continue;
            }
            let key = PcPassKey::for_pass(tuple.family, stages, variant);
            let packed = lock(&self.writer).lookup(&key, self.sampler, self.feature);
            match packed {
                Ok(shaders) if pc::rasterizes(&shaders) => {
                    rasterized.insert(variant);
                }
                Ok(_) => {}
                Err(err) => {
                    t.fail_pack(format!("{} pass: required entry missing from pack ({err})", variant.name()), name);
                }
            }
        }
    }

    fn pack_tuples(&self, threads: usize, validate: bool, dll: Option<&Path>) -> PcTally {
        let threads = threads.max(1);
        let containers = lock(&self.containers);
        let next = AtomicUsize::new(0);
        let total = Mutex::new(PcTally::default());
        std::thread::scope(|s| {
            for _ in 0..threads.min(self.tuples.len()) {
                s.spawn(|| {
                    let mut t = PcTally::default();
                    let mut validator = validate.then(|| Validator::load(dll).ok()).flatten();
                    while let Some(tuple) = self.tuples.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let name = || tuple_name(tuple);
                        let Some(stages) = tuple_stages(tuple, &containers) else {
                            t.fail_pack("pc pass tuple: a stage container was not found or did not translate".to_owned(), name);
                            continue;
                        };
                        if let Some(why) = singleton_outside_family(tuple, &containers) {
                            t.fail_pack(why, name);
                            continue;
                        }
                        if stages.len() > 1 || tuple.rectangles {
                            t.pc_tuples += 1;
                            self.pack(tuple, &stages, validator.as_mut(), &mut t, &name);
                        } else {
                            self.verify_tuple_packed(tuple, &stages, &mut t, &name);
                        }
                    }
                    lock(&total).merge(t);
                });
            }
        });
        total.into_inner().unwrap_or_else(|e| e.into_inner())
    }

    fn finish(self, packed: bool) -> Result<()> {
        use larp_shader_abi::emit::hdr_join::{BLITS, PROGRAMS};
        lock(&self.writer).flush().map_err(anyhow::Error::msg)?;
        let (passes, stages) = lock(&self.writer).counts();
        let mut pairs = HashSet::new();
        if packed {
            let containers = lock(&self.containers);
            let mut checked = PcTally::default();
            for tuple in &self.tuples {
                let [vs, ps] = tuple.programs.as_slice() else { continue };
                if tuple.family != larp_shader_abi::pc::PcPipelineFamily::Graphics
                    || !(PROGRAMS.contains(ps) || BLITS.contains(ps))
                {
                    continue;
                }
                let stages = tuple_stages(tuple, &containers).ok_or_else(|| anyhow::anyhow!("missing {}", tuple_name(tuple)))?;
                self.verify_tuple_packed(tuple, &stages, &mut checked, &|| tuple_name(tuple));
                checked.require_packed()?;
                pairs.insert([*vs, *ps]);
            }
        }
        let mut meta = hdr_output_metadata(&pairs);
        let target = larp_shader_abi::pc::pc_target_policy();
        meta["feature_policy"] = format!("{:#x}", self.feature).into();
        meta["raw_check"] = format!("{:?}", target.raw_check).into();
        meta["exact_raw_bounds"] = target.exact_raw_bounds.into();
        meta["passes"] = passes.into();
        meta["stages"] = stages.into();
        std::fs::write(self.dir.join("pc-pack.json"), serde_json::to_vec_pretty(&meta)?)?;
        println!(
            "pc-pack      {passes} passes, {stages} stages -> {}  feature-policy={:#x}  {:?}",
            self.dir.display(),
            self.feature,
            larp_shader_abi::pc::pc_target_policy()
        );
        Ok(())
    }
}

fn for_each_hook_setting(tuple: &PcPassTuple, mut run: impl FnMut()) {
    use larp_shader_abi::emit::hdr_join;
    for settings in hdr_join::pack_settings(&tuple.programs, hdr_join::settings()) {
        hdr_join::with_settings(settings, &mut run);
    }
}

fn variant_required(
    variant: larp_gpu::shader_cache::pc::PcVariant,
    rasterized: &HashSet<larp_gpu::shader_cache::pc::PcVariant>,
) -> bool {
    use larp_gpu::shader_cache::pc::PcVariant;
    match variant.quad_source() {
        Some(source) => rasterized.contains(&source),
        None => matches!(variant, PcVariant::Stock | PcVariant::RrRaw { .. } | PcVariant::RrStrip { .. }),
    }
}

fn tuple_name(tuple: &PcPassTuple) -> String {
    tuple.programs.iter().map(|program| format!("{program:016x}")).collect::<Vec<_>>().join("+")
}

fn tuple_stages<'a>(tuple: &PcPassTuple, containers: &'a HashMap<u64, (HwStage, Vec<u8>)>) -> Option<Vec<&'a [u8]>> {
    tuple.programs.iter().map(|program| containers.get(program).map(|(_, bytes)| bytes.as_slice())).collect()
}

fn singleton_outside_family(tuple: &PcPassTuple, containers: &HashMap<u64, (HwStage, Vec<u8>)>) -> Option<String> {
    let [program] = tuple.programs.as_slice() else { return None };
    let &(stage, _) = containers.get(program)?;
    (larp_gpu::shader_cache::pc::key_family(stage) != Some(tuple.family))
        .then(|| format!("pc pass tuple: a {stage:?} stage is not admitted into a {:?} pass", tuple.family))
}

fn catalog_tuples(paths: &[PathBuf]) -> Result<Vec<PcPassTuple>> {
    let mut tuples = Vec::new();
    for root in paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            tuples.extend(PcPassTuple::read_catalog(entry.path()).map_err(anyhow::Error::msg)?.into_iter().flatten());
        }
    }
    Ok(tuples)
}

#[derive(Default)]
struct PcTally {
    containers: usize,
    duplicates: usize,
    pc_translated: usize,
    pc_verified: usize,
    pc_rr_unions: usize,
    pc_packed: usize,
    pc_tuples: usize,
    pc_passed_over: usize,
    pc_pack_failed: usize,
    failed: BTreeMap<String, (usize, String)>,
    list: bool,
    lines: Vec<String>,
}

impl PcTally {
    fn fail_pack(&mut self, reason: String, example: impl FnOnce() -> String) {
        self.pc_pack_failed += 1;
        self.fail(reason, example);
    }

    fn require_packed(&self) -> Result<()> {
        if self.pc_pack_failed > 0 {
            anyhow::bail!(
                "pc pack incomplete: {} required pass entries were missing or failed to translate, verify or store",
                self.pc_pack_failed
            );
        }
        Ok(())
    }

    fn fail(&mut self, reason: String, example: impl FnOnce() -> String) {
        if self.list {
            let e = example();
            self.lines.push(format!("{e}  {reason}"));
            self.failed.entry(reason).or_insert((0, e)).0 += 1;
            return;
        }
        self.failed
            .entry(reason)
            .or_insert_with(|| (0, example()))
            .0 += 1;
    }

    fn merge(&mut self, other: PcTally) {
        self.containers += other.containers;
        self.duplicates += other.duplicates;
        self.pc_translated += other.pc_translated;
        self.pc_verified += other.pc_verified;
        self.pc_rr_unions += other.pc_rr_unions;
        self.pc_packed += other.pc_packed;
        self.pc_tuples += other.pc_tuples;
        self.pc_passed_over += other.pc_passed_over;
        self.pc_pack_failed += other.pc_pack_failed;
        self.lines.extend(other.lines);
        for (reason, (n, example)) in other.failed {
            self.failed.entry(reason).or_insert((0, example)).0 += n;
        }
    }
}

fn describe_rtx5090() {
    emit::set_host_max_wave(32);
    emit::set_host_native_16bit(true);
    emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::NvapiOp98, false);
    emit::set_host_nvidia(true);
    emit::set_host_blackwell(true);
    emit::set_host_nvidia_windows(true);
}

fn settle_rtx5090_profile() -> Result<()> {
    use larp_shader_abi::emit::hdr_join;
    use larp_shader_abi::pc::{PcTargetPolicy, set_pc_target_policy};
    set_pc_target_policy(PcTargetPolicy::NATIVE)
        .map_err(|_| anyhow::anyhow!("rtx5090 target policy already initialized"))?;
    describe_rtx5090();
    let bank0 = emit::CsBank0::resolve(true, true);
    let settled = emit::set_cs_bank0(bank0);
    anyhow::ensure!(settled == bank0, "rtx5090 compute bank 0 already settled as {settled:?}");
    let hooks = hdr_join::Settings { join: false, vignette_off: true };
    let settled = hdr_join::set(hooks.join, hooks.vignette_off);
    anyhow::ensure!(settled == hooks, "rtx5090 composite hooks already settled as {settled:?}");
    Ok(())
}

/// Offline Phase 2 Native PC SM 6.6 Bindless shader-pack translator and verifier.
pub fn run_pc_bindless(
    paths: Vec<PathBuf>,
    validate: bool,
    list: bool,
    jobs: Option<usize>,
) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    if std::env::var("LARP_PC_PACK_PROFILE").as_deref() == Ok("rtx5090") {
        anyhow::ensure!(std::env::var("LARP_HOST_MAX_WAVE").is_ok_and(|wave| wave == "32"), "rtx5090 needs LARP_HOST_MAX_WAVE=32");
        settle_rtx5090_profile()?;
    }
    let pack = PcPackOut::from_env(&paths)?;
    run_pc_bindless_into(&paths, validate, list, jobs, pack)
}

fn run_pc_bindless_into(
    paths: &[PathBuf],
    validate: bool,
    list: bool,
    jobs: Option<usize>,
    pack: Option<PcPackOut>,
) -> Result<()> {
    if let Some(n) = std::env::var("LARP_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()) {
        larp_shader::emit::set_host_max_wave(n);
    }
    let root_sha = emit::universal_pc_root_blob_sha256();
    let root_hex: String = root_sha.iter().map(|b| format!("{b:02x}")).collect();
    println!("pc-abi       v{}  universal-root-sha256={root_hex}", larp_shader_abi::pc::PC_ABI_VERSION);

    let dll = validate.then(Validator::default_path).flatten();
    if validate {
        Validator::load(dll.as_deref()).map_err(anyhow::Error::msg)?;
        println!(
            "validator    {}",
            dll.as_ref()
                .map_or("dxil.dll".into(), |p| p.display().to_string())
        );
    }

    let threads = jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
        .max(1);
    let seen = Mutex::new(HashSet::new());
    let total = Mutex::new(PcTally::default());

    for root in paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        let mut t = PcTally {
                            list,
                            ..PcTally::default()
                        };
                        let mut validator = validate
                            .then(|| Validator::load(dll.as_deref()).ok())
                            .flatten();
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let Some(bytes) = job.bytes() else {
                                continue;
                            };
                            if Container::parse(&bytes).is_err() {
                                continue;
                            }
                            let key = *blake3::hash(&bytes).as_bytes();
                            if !lock(&seen).insert(key) {
                                t.duplicates += 1;
                                continue;
                            }
                            t.containers += 1;
                            let hash_hex = blake3::Hash::from(key).to_hex();
                            let short = &hash_hex[..16];
                            match translate_and_verify_pc_container(&bytes, validator.as_mut()) {
                                Ok(verified) => {
                                    t.pc_translated += 1;
                                    t.pc_verified += 1;
                                    if verified.rr_raw_sibling.is_some() {
                                        t.pc_rr_unions += 1;
                                    }
                                    if let Some(pack) = &pack {
                                        let name = || format!("{} ({short})", entry.path().display());
                                        pack.store(&bytes, verified.plan.stage, validator.as_mut(), &mut t, &name);
                                    }
                                    if t.list {
                                        t.lines.push(format!(
                                            "{short}  {:?}  ok  sm={}.{}  inline={}  b5_dw={}",
                                            verified.plan.pc_stage,
                                            verified.audit.shader_model_major,
                                            verified.audit.shader_model_minor,
                                            verified.plan.pass_layout.inline_count,
                                            verified.plan.pass_layout.pass_id_block_dwords,
                                        ));
                                    }
                                }
                                Err(why) => {
                                    t.fail(why, || format!("{} ({short})", entry.path().display()));
                                }
                            }
                        }
                        lock(&total).merge(t);
                    });
                }
            });
        }
    }

    if let Some(pack) = &pack {
        let packed = pack.pack_tuples(threads, validate, dll.as_deref());
        lock(&total).merge(packed);
    }
    let t = total.into_inner().unwrap_or_else(|e| e.into_inner());
    let packed = t.require_packed();
    if let Some(pack) = pack {
        println!(
            "pc-packed    {} pass entries stored, {} multi-stage tuples, {} inapplicable variants passed over",
            t.pc_packed, t.pc_tuples, t.pc_passed_over
        );
        pack.finish(packed.is_ok())?;
    }
    println!(
        "containers   {} ({} duplicates skipped)",
        t.containers, t.duplicates
    );
    println!(
        "pc-bindless  {} translated, {} verified fail-closed, {} rr_raw union schemas",
        t.pc_translated, t.pc_verified, t.pc_rr_unions
    );
    let mut lines = t.lines;
    lines.sort();
    for l in lines {
        println!("{l}");
    }
    let mut failed: Vec<_> = t.failed.into_iter().collect();
    failed.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (reason, (n, example)) in failed {
        println!("  {n:5}  {reason}  (e.g. {example})");
    }
    packed
}

#[cfg(test)]
mod pc_pack_tests {
    use super::*;
    use larp_shader_abi::pc::PcPipelineFamily;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-pc-pack-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("scan")).expect("scan dir");
        dir
    }

    fn run_with_tuples(name: &str, tuples: Vec<PcPassTuple>) -> Result<()> {
        let dir = scratch(name);
        let pack = PcPackOut::open(dir.join("pack"), tuples).expect("open pc pack");
        let ran = run_pc_bindless_into(&[dir.join("scan")], false, false, Some(1), Some(pack));
        let _ = std::fs::remove_dir_all(&dir);
        ran
    }

    const START_SETTINGS: &[&str] = &[
        "LARP_HDR", "LARP_HDR_TONEMAP", "LARP_HDR_JOIN", "LARP_VIGNETTE", "LARP_NO_VIGNETTE", "LARP_HDR_VIGNETTE",
        "LARP_VIGNETTE_RUNTIME", "LARP_PC_RAW_CHECK", "LARP_CS_S23_SINGLE_BANK", "LARP_CS_SINGLE_ROOT",
    ];

    fn rerun_alone(env: &[(&str, &str)]) -> String {
        let mut child = std::process::Command::new(std::env::current_exe().expect("test executable"));
        child.args(["--exact", std::thread::current().name().expect("test name"), "--include-ignored", "--nocapture"]);
        START_SETTINGS.iter().for_each(|name| {
            child.env_remove(name);
        });
        let ran = child.envs(env.iter().copied()).output().expect("run the test alone");
        let log = String::from_utf8_lossy(&ran.stdout).into_owned();
        assert!(ran.status.success(), "{env:?}: {log}{}", String::from_utf8_lossy(&ran.stderr));
        log
    }

    fn start_live_rtx5090(qualifies_op98: bool) -> ([u8; 32], u64) {
        use larp_shader_abi::pc::{PcTargetPolicy, set_pc_target_policy};
        let raw_check = std::env::var("LARP_PC_RAW_CHECK").ok();
        set_pc_target_policy(PcTargetPolicy::at_start(raw_check.as_deref(), false)).expect("a fresh process");
        emit::set_host_max_wave(32);
        emit::set_host_native_16bit(true);
        emit::sites::set_host_rt(true, false, false);
        emit::set_host_nvidia(true);
        emit::set_host_blackwell(true);
        emit::set_host_nvidia_windows(true);
        larp_gpu::shader_cache::pc::live_policies(true, || {
            if qualifies_op98 {
                emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::NvapiOp98, false);
            }
        })
    }

    #[test]
    fn hdr_output_requires_the_recorded_pq_pair_and_all_composites() {
        use larp_shader_abi::emit::hdr_join::PROGRAMS;
        let mut pairs: HashSet<_> = PROGRAMS.iter().map(|&ps| [COMPOSITE_VS, ps]).collect();
        pairs.insert([COMPOSITE_VS, PQ_OUTPUT[1]]);
        let missing = hdr_output_metadata(&pairs);
        assert_eq!(missing["hdr_output_complete"], false);
        assert_eq!(missing["pq_blit_baked"], 0);
        assert_eq!(missing["composite_starts"], serde_json::json!(["sdr"]));
        pairs.insert(PQ_OUTPUT);
        let ready = hdr_output_metadata(&pairs);
        assert_eq!(ready["hdr_output_complete"], true);
        assert_eq!(ready["hdr_composites_baked"], PROGRAMS.len());
        assert_eq!(ready["hdr_blits_baked"], 2);
        assert_eq!(ready["composite_starts"], serde_json::json!(["sdr", "hdr"]));
        pairs.remove(&[COMPOSITE_VS, PROGRAMS[0]]);
        assert_eq!(hdr_output_metadata(&pairs)["hdr_output_complete"], false);
    }

    #[test]
    fn the_rtx5090_pack_is_keyed_as_the_live_sdr_and_hdr_starts_read_it() {
        use larp_gpu::shader_cache::pc::{self, PcCacheIdentity, PcPassKey, PcVariant};
        use larp_shader_abi::emit::hdr_join::{BLITS, PROGRAMS};
        use std::collections::BTreeSet;
        const START: &str = "LARP_TEST_RTX5090_START";
        const UNQUALIFIED: &str = "LARP_TEST_RTX5090_UNQUALIFIED";
        const PLAIN: u64 = 0x1234_5678_9abc_def0;
        let programs = || PROGRAMS.iter().chain(BLITS).copied().chain([PLAIN]);
        let print_key = |program: u64, (sampler, feature)| {
            let mut stage = [0; 32];
            stage[..8].copy_from_slice(&program.to_be_bytes());
            let pass = PcPassKey::new(PcPipelineFamily::Graphics, vec![stage], PcVariant::Stock);
            let key = pc::pc_link_key(&pass, &PcCacheIdentity::current([0; 32], sampler, feature));
            println!("KEY {program:016x} {}", key.to_hex());
        };
        match std::env::var(START).as_deref() {
            Ok("pack") => {
                settle_rtx5090_profile().expect("rtx5090 profile");
                let policies = (pc::pack_sampler_policy(), pc::pack_feature_policy());
                for program in programs() {
                    let tuple = PcPassTuple { family: PcPipelineFamily::Graphics, programs: vec![program], rectangles: false };
                    for_each_hook_setting(&tuple, || print_key(program, policies));
                }
                return;
            }
            Ok(_) => {
                let policies = start_live_rtx5090(std::env::var_os(UNQUALIFIED).is_none());
                programs().for_each(|program| print_key(program, policies));
                return;
            }
            Err(_) => {}
        }
        let keys = |env: &[(&str, &str)]| {
            let log = rerun_alone(env);
            let mut keys = BTreeMap::<u64, BTreeSet<String>>::new();
            for (program, key) in log.lines().filter_map(|line| line.split_once("KEY ")?.1.split_once(' ')) {
                let program = u64::from_str_radix(program, 16).expect("program");
                keys.entry(program).or_default().insert(key.trim().to_owned());
            }
            assert!(keys.keys().copied().eq(programs().collect::<BTreeSet<_>>()), "{log}");
            keys
        };
        let pack = keys(&[(START, "pack")]);
        let sdr = keys(&[(START, "live"), ("LARP_HDR", "0")]);
        let hdr = keys(&[(START, "live"), ("LARP_HDR", "1")]);
        let opt_out = keys(&[(START, "live"), ("LARP_HDR", "0"), ("LARP_VIGNETTE_RUNTIME", "0")]);
        for program in programs() {
            let live: BTreeSet<_> = sdr[&program].union(&hdr[&program]).chain(&opt_out[&program]).cloned().collect();
            let expected = if PROGRAMS.contains(&program) { 3 } else if BLITS.contains(&program) { 2 } else { 1 };
            assert_eq!(live.len(), expected, "{program:016x}");
            assert_eq!(pack[&program], live, "{program:016x}");
        }
        for other in [
            ("LARP_PC_RAW_CHECK", "loopg1g2"), ("LARP_CS_S23_SINGLE_BANK", "0"), ("LARP_CS_SINGLE_ROOT", "0"), (UNQUALIFIED, "1"),
        ] {
            let live = keys(&[(START, "live"), other]);
            assert!(programs().all(|program| pack[&program].is_disjoint(&live[&program])), "{other:?} reads the pack");
        }
    }

    #[test]
    fn the_rtx5090_profile_refuses_settings_another_start_already_settled() {
        const SETTLED: &str = "LARP_TEST_RTX5090_SETTLED";
        let others = ["target policy", "compute bank 0", "composite hooks"];
        if let Ok(other) = std::env::var(SETTLED) {
            match other.as_str() {
                "target policy" => drop(larp_shader_abi::pc::pc_target_policy()),
                "compute bank 0" => drop(emit::set_cs_bank0(emit::CsBank0::resolve(true, false))),
                "composite hooks" => drop(larp_shader_abi::emit::hdr_join::set(true, true)),
                _ => return settle_rtx5090_profile().expect("a fresh process settles"),
            }
            let refused = settle_rtx5090_profile().expect_err("settled before").to_string();
            assert!(refused.contains(&other) && refused.contains("already"), "{refused}");
            return;
        }
        for other in others.into_iter().chain(["nothing"]) {
            rerun_alone(&[(SETTLED, other)]);
        }
    }

    #[test]
    #[ignore = "requires LARP_PC_PACK_DIR, LARP_PC_PACK_CORPUS and LARP_PC_PASS_MANIFEST of an rtx5090 bake"]
    fn a_baked_rtx5090_pack_serves_live_sdr_and_hdr_starts() {
        use larp_gpu::shader_cache::pc::{self, PcPassKey};
        use larp_shader_abi::emit::hdr_join::{BLITS, PROGRAMS};
        const START: &str = "LARP_TEST_RTX5090_PACK_START";
        let input = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
        if std::env::var_os(START).is_none() {
            for (hdr, opt_out) in [("0", false), ("1", false), ("0", true)] {
                let mut env = vec![(START, "live"), ("LARP_HDR", hdr)];
                if opt_out {
                    env.push(("LARP_VIGNETTE_RUNTIME", "0"));
                }
                let log = rerun_alone(&env);
                log.lines().filter(|line| line.starts_with("READBACK")).for_each(|line| println!("{line}"));
            }
            return;
        }
        let dir = scratch("readback");
        for file in ["shaders.data", "shaders.index"] {
            std::fs::copy(input("LARP_PC_PACK_DIR").join(file), dir.join(file)).expect("copy the pack");
        }
        let (sampler, feature) = start_live_rtx5090(true);
        let pack = pc::PcPackWriter::open(&dir).expect("open the pack");
        let corpus = std::fs::read(input("LARP_PC_PACK_CORPUS")).expect("read the corpus");
        let containers: HashMap<u64, Vec<u8>> = sources(&corpus)
            .iter()
            .filter_map(|job| job.bytes())
            .map(|bytes| (program_hash(&bytes), bytes.to_vec()))
            .collect();
        let tuples = PcPassTuple::read_manifest(&input("LARP_PC_PASS_MANIFEST")).expect("read the manifest");
        let tuples: HashSet<_> = tuples.into_iter().collect();
        let keeps = pc::pack_rr_keeps().expect("keep masks");
        let [mut hits, mut composites, mut blits] = [0; 3];
        let mut served = HashSet::new();
        let mut missed = Vec::new();
        for tuple in &tuples {
            let stages: Vec<&[u8]> = tuple.programs.iter().map(|program| &containers[program][..]).collect();
            let named = |list: &[u64]| tuple.programs.iter().copied().find(|program| list.contains(program));
            let hooked = named(PROGRAMS).or(named(BLITS));
            for variant in tuple.variants(&keeps, emit::rr_rt_blend()) {
                let key = PcPassKey::for_pass(tuple.family, &stages, variant);
                let packed = pack.lookup(&key, sampler, feature);
                if hooked.is_some() {
                    let made = pc::translate_pc_pass(&key, &stages, sampler, feature);
                    assert!(packed.is_ok(), "missing {} {}", tuple_name(tuple), variant.name());
                    assert_eq!(packed.as_ref().ok(), made.as_ref().ok(), "{} {}", tuple_name(tuple), variant.name());
                }
                if packed.is_ok() {
                    hits += 1;
                    composites += usize::from(named(PROGRAMS).is_some());
                    blits += usize::from(named(BLITS).is_some());
                    served.extend(hooked);
                } else if variant == pc::PcVariant::Stock {
                    missed.push(tuple_name(tuple));
                }
            }
        }
        drop(pack);
        let _ = std::fs::remove_dir_all(&dir);
        let present = |list: &[u64]| list.iter().filter(|program| containers.contains_key(program)).count();
        println!(
            "READBACK LARP_HDR={} LARP_VIGNETTE_RUNTIME={} feature-policy={feature:#x} tuples={} hits={hits} stock-misses={} composite-hits={composites} blit-hits={blits} programs-served={}/{}",
            std::env::var("LARP_HDR").unwrap_or_default(),
            std::env::var("LARP_VIGNETTE_RUNTIME").unwrap_or_else(|_| "unset".into()), tuples.len(), missed.len(), served.len(), present(PROGRAMS) + present(BLITS),
        );
        assert!(missed.is_empty(), "{missed:?}");
        assert!(PROGRAMS.iter().all(|program| served.contains(program)));
        assert!(tuples.iter().any(|tuple| tuple.programs == PQ_OUTPUT));
        assert_eq!(served.len(), present(PROGRAMS) + present(BLITS));
    }

    #[test]
    fn pc_pack_runner_fails_closed_on_unresolved_required_tuples() {
        let tuples = vec![
            PcPassTuple { family: PcPipelineFamily::Mesh, programs: vec![0x1111, 0x2222], rectangles: false },
            PcPassTuple { family: PcPipelineFamily::Compute, programs: vec![0x3333], rectangles: false },
        ];
        let err = run_with_tuples("unresolved", tuples).expect_err("unresolved required tuples must fail the pack");
        assert!(err.to_string().contains("2 required pass entries"), "{err}");
    }

    fn open_resolved(dir: &Path, tuples: Vec<PcPassTuple>, resolved: &[(u64, HwStage)]) -> PcPackOut {
        let pack = PcPackOut::open(dir.join("pack"), tuples).expect("open pc pack");
        lock(&pack.containers).extend(resolved.iter().map(|&(program, stage)| (program, (stage, Vec::new()))));
        pack
    }

    #[test]
    fn pc_pack_runner_fails_closed_on_singletons_requested_under_another_family() {
        let tuples = vec![
            PcPassTuple { family: PcPipelineFamily::Mesh, programs: vec![0x4444], rectangles: false },
            PcPassTuple { family: PcPipelineFamily::Mesh, programs: vec![0x5555], rectangles: false },
        ];
        let resolved = [(0x4444, HwStage::Cs), (0x5555, HwStage::Vs)];
        let dir = scratch("wrong-family");
        let tally = open_resolved(&dir, tuples.clone(), &resolved).pack_tuples(1, false, None);
        assert_eq!(tally.pc_pack_failed, 2);
        assert!(tally.failed.contains_key("pc pass tuple: a Cs stage is not admitted into a Mesh pass"), "{:?}", tally.failed);
        assert!(tally.failed.contains_key("pc pass tuple: a Vs stage is not admitted into a Mesh pass"), "{:?}", tally.failed);
        let pack = open_resolved(&dir, tuples, &resolved);
        let ran = run_pc_bindless_into(&[dir.join("scan")], false, false, Some(1), Some(pack));
        let _ = std::fs::remove_dir_all(&dir);
        let err = ran.expect_err("a singleton requested under another family must fail the pack");
        assert!(err.to_string().contains("2 required pass entries"), "{err}");
    }

    #[test]
    fn pc_pack_runner_fails_closed_when_matching_singleton_entry_is_missing_from_pack() {
        let tuples = vec![
            PcPassTuple { family: PcPipelineFamily::Compute, programs: vec![0x4444], rectangles: false },
            PcPassTuple { family: PcPipelineFamily::Graphics, programs: vec![0x5555], rectangles: false },
        ];
        let dir = scratch("missing-singleton-entry");
        let pack = open_resolved(&dir, tuples, &[(0x4444, HwStage::Cs), (0x5555, HwStage::Vs)]);
        let ran = run_pc_bindless_into(&[dir.join("scan")], false, false, Some(1), Some(pack));
        let _ = std::fs::remove_dir_all(&dir);
        let err = ran.expect_err("a matching-family singleton with no packed entry must fail closed");
        assert!(err.to_string().contains("2 required pass entries"), "{err}");
    }

    #[test]
    fn pc_pack_runner_normalizes_zero_jobs_and_accepts_packed_own_family_singletons() {
        let cs = include_bytes!("../../../crates/larp-shader/tests/pc-fixtures/root-cbv-overflow-cs.dxbc");
        let vs = include_bytes!("../../../crates/larp-shader/tests/pc-fixtures/rect-vs.dxbc");
        let tuples = vec![
            PcPassTuple { family: PcPipelineFamily::Compute, programs: vec![program_hash(cs)], rectangles: false },
            PcPassTuple { family: PcPipelineFamily::Graphics, programs: vec![program_hash(vs)], rectangles: false },
        ];

        // Zero jobs must still run tuple verification and fail when entries are missing.
        let dir_zero = scratch("zero-jobs-missing");
        let missing_pack = PcPackOut::open(dir_zero.join("pack"), tuples.clone()).expect("open pc pack");
        let err = run_pc_bindless_into(&[dir_zero.join("scan")], false, false, Some(0), Some(missing_pack))
            .expect_err("jobs=Some(0) must never skip required tuple checks");
        let _ = std::fs::remove_dir_all(&dir_zero);
        assert!(err.to_string().contains("2 required pass entries"), "{err}");

        // Scanning real fixture containers with jobs=Some(0) packs and verifies both own-family singletons.
        let dir = scratch("own-family-packed");
        std::fs::write(dir.join("scan/cs.dxbc"), cs).expect("write cs fixture");
        std::fs::write(dir.join("scan/vs.dxbc"), vs).expect("write vs fixture");
        let pack = PcPackOut::open(dir.join("pack"), tuples).expect("open pc pack");
        let ran = run_pc_bindless_into(&[dir.join("scan")], false, false, Some(0), Some(pack));
        ran.expect("real packed singletons under their own family must pass verification even with jobs=Some(0)");
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("pack/pc-pack.json")).unwrap()).unwrap();
        assert_eq!(meta["hdr_output_complete"], false);
        assert_eq!(meta["composite_starts"], serde_json::json!([]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pc_pack_runner_packs_quad_masks_for_title_and_generated_pixel_stages_and_reports_a_missing_one() {
        use larp_gpu::shader_cache::pc::{self, PcPassKey, PcVariant};
        let vs = &include_bytes!("../../../crates/larp-shader/tests/pc-fixtures/rect-vs.dxbc")[..];
        let ps = &include_bytes!("../../../crates/larp-shader/tests/mesh-fp16-io/ps-flat-mixed16.bin")[..];
        let graphics = PcPipelineFamily::Graphics;
        let drawn = PcPassTuple { family: graphics, programs: vec![program_hash(vs), program_hash(ps)], rectangles: true };
        let depth_only = PcPassTuple { family: graphics, programs: vec![program_hash(vs)], rectangles: false };

        let dir = scratch("quad-masks");
        std::fs::write(dir.join("scan/vs.dxbc"), vs).expect("write vs fixture");
        std::fs::write(dir.join("scan/ps.dxbc"), ps).expect("write ps fixture");
        let pack = PcPackOut::open(dir.join("pack"), vec![drawn, depth_only.clone()]).expect("open pc pack");
        run_pc_bindless_into(&[dir.join("scan")], false, false, Some(1), Some(pack)).expect("every quad mask packs");
        let packed = pc::PcPackWriter::open(&dir.join("pack")).expect("reopen the pack");
        let (sampler, feature) = packed.policies();
        for (containers, variant) in [
            (&[vs, ps][..], PcVariant::Quad),
            (&[vs, ps][..], PcVariant::RectMeshQuad),
            (&[vs][..], PcVariant::Quad),
        ] {
            let key = PcPassKey::for_pass(graphics, containers, variant);
            let shaders = packed.lookup(&key, sampler, feature).unwrap_or_else(|why| panic!("{}: {why}", variant.name()));
            assert_eq!(shaders.len(), containers.len());
            assert_eq!(shaders.last().map(|shader| shader.stage), Some(HwStage::Ps));
        }
        drop(packed);
        let _ = std::fs::remove_dir_all(&dir);

        let dir = scratch("quad-mask-missing");
        let pack = open_resolved(&dir, vec![depth_only], &[]);
        lock(&pack.containers).insert(program_hash(vs), (HwStage::Vs, vs.to_vec()));
        pc::pack_pc_pass_tuple(&mut lock(&pack.writer), graphics, PcVariant::Stock, &[vs]).expect("stock pass");
        let tally = pack.pack_tuples(1, false, None);
        assert_eq!(tally.pc_pack_failed, 1, "{:?}", tally.failed);
        assert!(tally.failed.keys().any(|why| why.starts_with("pc_quad pass: required entry missing")), "{:?}", tally.failed);
        assert!(tally.require_packed().is_err());
        pc::pack_pc_pass_tuple(&mut lock(&pack.writer), graphics, PcVariant::Quad, &[vs]).expect("quad pass");
        pack.pack_tuples(1, false, None).require_packed().expect("the quad mask entry completes the pack");
        drop(pack);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pc_pack_runner_with_nothing_required_succeeds() {
        run_with_tuples("empty", Vec::new()).expect("a pack with nothing required has nothing missing");
    }

    #[test]
    fn pc_pack_failures_survive_tally_merges_and_survey_failures_do_not_count() {
        let mut total = PcTally::default();
        let mut lane = PcTally::default();
        lane.fail("pc extract failed".to_owned(), String::new);
        total.merge(lane);
        total.require_packed().expect("a survey failure is not a pack failure");
        let mut lane = PcTally::default();
        lane.fail_pack("Stock pass: refused".to_owned(), String::new);
        total.merge(lane);
        assert!(total.require_packed().is_err());
    }
}
