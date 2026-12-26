use std::fmt::Write as _;
use std::hash::Hasher as _;
use std::io::Write as _;

use super::Module;
use crate::emit::by_hash::tune_table::{DemandSinkMode, current_tune};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Instrument {
    pub verify: bool,
    pub print_after: Vec<String>,
    pub bisect: Option<usize>,
    pub stats: Option<std::path::PathBuf>,
}

fn switch_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

pub(super) fn verifying() -> bool {
    Instrument::from_env().verify
}

impl Instrument {
    pub(crate) fn parse(
        verify: Option<&str>,
        print_after: Option<&str>,
        bisect: Option<&str>,
        stats: Option<&str>,
    ) -> Self {
        Self {
            verify: cfg!(test) || switch_on(verify),
            print_after: print_after
                .into_iter()
                .flat_map(|v| v.split(','))
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .collect(),
            bisect: bisect.and_then(|v| v.trim().parse().ok()),
            stats: stats.map(str::trim).filter(|v| !v.is_empty()).map(Into::into),
        }
    }

    fn from_env() -> &'static Self {
        static ENV: std::sync::OnceLock<Instrument> = std::sync::OnceLock::new();
        ENV.get_or_init(|| {
            let var = |name| std::env::var(name).ok();
            Self::parse(
                var("LARP_VERIFY").as_deref(),
                var("LARP_PRINT_AFTER").as_deref(),
                var("LARP_OPT_BISECT").as_deref(),
                var("LARP_PASS_STATS").as_deref(),
            )
        })
    }

    fn prints_after(&self, name: &str) -> bool {
        self.print_after.iter().any(|p| p == "*" || p == name)
    }

    fn counts(&self) -> bool {
        self.stats.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PassConfig {
    pub passes: u32,
    pub finite_legacy_mul: bool,
    pub fmad_contract: bool,
    pub flm3: bool,
    pub bounded_loops: bool,
    pub wavec_barriers: bool,
    pub half_joins: bool,
    pub uniform_viewid: bool,
    pub load_vectorize: bool,
    pub demand_sink: bool,
    pub demand_sink_off: bool,
    pub certain_sink: bool,
    pub sink_lca: bool,
    pub cbv_remat: bool,
    pub blackwell_reg: super::opt::BlackwellRegConfig,
    pub recompute: Option<super::opt::RecomputeConfig>,
    pub byte_loop: bool,
    pub early_counts: bool,
    pub cliff: bool,
    pub pressure_v2: bool,
    pub f16_ssa: bool,
    pub flm_fmad: bool,
    pub zero_sign: bool,
    pub latency_gprs: Option<u8>,
    pub instrument: Instrument,
}

impl PassConfig {
    pub(crate) fn resolve(passes: u32) -> Self {
        let tune = current_tune();
        let w4 = crate::emit::host_nvidia() && crate::emit::host_uses_wave32();
        Self {
            passes,
            finite_legacy_mul: crate::emit::w14_finite_legacy_mul_enabled(),
            fmad_contract: crate::emit::e3_fmad_contract_enabled(),
            flm3: crate::emit::flm3_enabled(),
            bounded_loops: crate::emit::bounded_loops_enabled(),
            wavec_barriers: crate::emit::wavec_barriers_enabled(),
            half_joins: crate::emit::native_f16_ext_on(),
            uniform_viewid: crate::emit::e3_uniform_viewid_enabled(),
            load_vectorize: crate::emit::load_vectorize_align_enabled(),
            demand_sink: crate::emit::demand_sink_exit_loads_on(),
            demand_sink_off: matches!(tune.and_then(|t| t.demand_sink), Some(DemandSinkMode::Off)),
            certain_sink: match tune.and_then(|t| t.demand_sink) {
                Some(DemandSinkMode::CertainLoads) => true,
                Some(DemandSinkMode::Off | DemandSinkMode::ExitLoadsOnly) => false,
                None => crate::emit::sink_certain_loads_enabled(),
            },
            sink_lca: super::opt::sm120_picks::Pick::of(crate::emit::by_hash::current_hash())
                .sinks_to_lca(tune.and_then(|t| t.sink_lca), crate::emit::sink_lca()),
            cbv_remat: crate::emit::w32_cbv_remat_enabled(),
            blackwell_reg: crate::emit::blackwell_reg_config().resolve_for_hash(crate::emit::by_hash::current_hash()),
            recompute: super::opt::recompute_config(crate::emit::by_hash::current_hash()),
            byte_loop: w4 && tune.and_then(|t| t.byte_loop).unwrap_or_else(crate::emit::w4_byte_loop),
            early_counts: w4 && tune.and_then(|t| t.early_counts).unwrap_or_else(crate::emit::w4_early_counts),
            cliff: crate::emit::w4_cliff(),
            pressure_v2: crate::emit::w32_pressure_v2_enabled(),
            f16_ssa: crate::emit::f16_ssa_enabled(),
            flm_fmad: crate::emit::flm_fmad_enabled(),
            zero_sign: crate::emit::legacy_mul_zero_sign_enabled(),
            latency_gprs: tune.and_then(|t| t.sm120_latency_gprs),
            instrument: Instrument::from_env().clone(),
        }
    }
}

pub(crate) trait Outcome: Default {
    fn reported(&self) -> Option<bool>;
}

impl Outcome for bool {
    fn reported(&self) -> Option<bool> {
        Some(*self)
    }
}

impl Outcome for () {
    fn reported(&self) -> Option<bool> {
        None
    }
}

impl Outcome for usize {
    fn reported(&self) -> Option<bool> {
        Some(*self != 0)
    }
}

impl<T: Default> Outcome for (bool, T) {
    fn reported(&self) -> Option<bool> {
        Some(self.0)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Counter {
    pub name: &'static str,
    pub runs: u32,
    pub skipped: u32,
    pub reported: u32,
    pub changed: u32,
}

pub(crate) struct Pipeline<'a> {
    instrument: &'a Instrument,
    shader: u64,
    index: usize,
    counters: Vec<Counter>,
}

impl<'a> Pipeline<'a> {
    pub(crate) fn start(instrument: &'a Instrument, m: &Module) -> Self {
        let pipeline = Self { instrument, shader: crate::emit::by_hash::current_hash(), index: 0, counters: Vec::new() };
        pipeline.check(m, "input");
        pipeline
    }

    pub(crate) fn run<R: Outcome>(&mut self, m: &mut Module, name: &'static str, pass: impl FnOnce(&mut Module) -> R) -> R {
        self.index += 1;
        let at = match self.counters.iter().position(|c| c.name == name) {
            Some(at) => at,
            None => {
                self.counters.push(Counter { name, ..Counter::default() });
                self.counters.len() - 1
            }
        };
        if self.instrument.bisect.is_some_and(|limit| self.index > limit) {
            eprintln!("BISECT: NOT running pass ({}) {name} on {:016x}", self.index, self.shader);
            self.counters[at].skipped += 1;
            return R::default();
        }
        if self.instrument.bisect.is_some() {
            eprintln!("BISECT: running pass ({}) {name} on {:016x}", self.index, self.shader);
        }
        let before = self.instrument.counts().then(|| m.fingerprint());
        let outcome = pass(m);
        let counter = &mut self.counters[at];
        counter.runs += 1;
        counter.reported += u32::from(outcome.reported() == Some(true));
        if let Some(before) = before {
            counter.changed += u32::from(m.fingerprint() != before);
        }
        self.check(m, name);
        if self.instrument.prints_after(name) {
            eprintln!("*** IR for {:016x} after pass ({}) {name} ***\n{}", self.shader, self.index, m.print_ir());
        }
        outcome
    }

    fn check(&self, m: &Module, name: &str) {
        if self.instrument.verify {
            if let Err(fault) = m.verify() {
                panic!("{:016x}: module fails verification after {name} (pass {}): {fault}", self.shader, self.index);
            }
        }
    }

    pub(crate) fn finish(self) {
        let Some(path) = &self.instrument.stats else { return };
        let line = stats_line(self.shader, &self.counters);
        static FILE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _held = FILE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(line.as_bytes()));
        if let Err(e) = written {
            eprintln!("LARP_PASS_STATS {}: {e}", path.display());
        }
    }
}

pub(crate) fn stats_line(shader: u64, counters: &[Counter]) -> String {
    let mut line = format!("{{\"shader\":\"{shader:016x}\",\"passes\":[");
    for (i, c) in counters.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        let _ = write!(
            line,
            "{sep}{{\"name\":\"{}\",\"runs\":{},\"skipped\":{},\"reported\":{},\"changed\":{}}}",
            c.name, c.runs, c.skipped, c.reported, c.changed
        );
    }
    line.push_str("]}\n");
    line
}

struct Feed(std::hash::DefaultHasher);

impl std::fmt::Write for Feed {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.write(s.as_bytes());
        Ok(())
    }
}

impl Module {
    pub(crate) fn fingerprint(&self) -> u64 {
        let mut feed = Feed(std::hash::DefaultHasher::new());
        for b in &self.blocks {
            let _ = write!(feed, "{:?}{:?}{:?}", b.phis, b.body, b.term);
            for &i in b.phis.iter().chain(&b.body) {
                let inst = &self.insts[i as usize];
                let _ = write!(feed, "{}{:?}", inst.ty.0, inst.op);
            }
        }
        feed.0.finish()
    }

    pub(crate) fn verify_after(&self, name: &str) {
        if Instrument::from_env().verify
            && let Err(fault) = self.verify()
        {
            panic!("{:016x}: module fails verification after {name}: {fault}", crate::emit::by_hash::current_hash());
        }
    }

    pub(crate) fn print_ir(&self) -> String {
        let mut out = String::new();
        for (i, t) in self.types.iter().enumerate() {
            let _ = writeln!(out, "t{i} = {t:?}");
        }
        for (i, (ty, c)) in self.consts.iter().enumerate() {
            let _ = writeln!(out, "c{i} = t{} {c:?}", ty.0);
        }
        for (b, block) in self.blocks.iter().enumerate() {
            let _ = writeln!(out, "b{b}:");
            for &i in block.phis.iter().chain(&block.body) {
                let inst = &self.insts[i as usize];
                let _ = writeln!(out, "  %{i} = t{} {:?}", inst.ty.0, inst.op);
            }
            let _ = writeln!(out, "  {:?}", block.term);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bin, Term, V};
    use super::*;

    fn counted() -> Instrument {
        Instrument { stats: Some("unused".into()), ..Instrument::default() }
    }

    fn adder() -> (Module, V) {
        let mut m = Module::default();
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        let b = m.new_block();
        let one = m.i32(1);
        let sum = m.bin(b, Bin::Add, one, one);
        m.terminate(b, Term::Ret);
        (m, sum)
    }

    #[test]
    fn parses_every_switch() {
        let parsed = Instrument::parse(Some("1"), Some("licm, merge"), Some("12"), Some("/x/stats.jsonl"));
        assert!(parsed.verify);
        assert_eq!(parsed.print_after, ["licm", "merge"]);
        assert_eq!(parsed.bisect, Some(12));
        assert_eq!(parsed.stats, Some("/x/stats.jsonl".into()));
        let unset = Instrument::parse(None, None, Some("x"), Some(" "));
        assert_eq!((unset.print_after.len(), unset.bisect, unset.stats), (0, None, None));
    }

    #[test]
    fn verifies_in_unit_tests_without_the_switch() {
        assert!(Instrument::parse(Some("0"), None, None, None).verify);
    }

    #[test]
    fn counts_reported_against_actual_changes() {
        let instrument = counted();
        let (mut m, sum) = adder();
        let mut p = Pipeline::start(&instrument, &m);
        assert!(p.run(&mut m, "claims", |_| true));
        p.run(&mut m, "edits", |m| {
            let V::Inst(i) = sum else { unreachable!() };
            m.blocks[0].body.retain(|&x| x != i);
            false
        });
        p.run(&mut m, "claims", |_| false);
        p.run(&mut m, "silent", |_| ());
        assert_eq!(
            p.counters,
            [
                Counter { name: "claims", runs: 2, skipped: 0, reported: 1, changed: 0 },
                Counter { name: "edits", runs: 1, skipped: 0, reported: 0, changed: 1 },
                Counter { name: "silent", runs: 1, skipped: 0, reported: 0, changed: 0 },
            ]
        );
    }

    #[test]
    fn bisect_runs_only_the_first_passes() {
        let instrument = Instrument { bisect: Some(2), ..counted() };
        let (mut m, _) = adder();
        let mut p = Pipeline::start(&instrument, &m);
        let mut ran = Vec::new();
        for name in ["a", "b", "c", "d"] {
            let reported = p.run(&mut m, name, |_| {
                ran.push(name);
                true
            });
            assert_eq!(reported, ran.last() == Some(&name));
        }
        assert_eq!(ran, ["a", "b"]);
        assert_eq!(p.counters.iter().map(|c| (c.runs, c.skipped)).collect::<Vec<_>>(), [(1, 0), (1, 0), (0, 1), (0, 1)]);
    }

    #[test]
    #[should_panic(expected = "after breaks (pass 1)")]
    fn verification_names_the_pass_that_broke_the_module() {
        let instrument = Instrument { verify: true, ..Instrument::default() };
        let (mut m, _) = adder();
        let mut p = Pipeline::start(&instrument, &m);
        p.run(&mut m, "breaks", |m| m.blocks[0].term = None);
    }

    #[test]
    fn stats_are_one_json_line() {
        let line = stats_line(0xab, &[Counter { name: "licm", runs: 3, skipped: 1, reported: 2, changed: 1 }]);
        assert_eq!(
            line,
            "{\"shader\":\"00000000000000ab\",\"passes\":[{\"name\":\"licm\",\"runs\":3,\"skipped\":1,\"reported\":2,\"changed\":1}]}\n"
        );
    }

    #[test]
    fn prints_every_placed_instruction() {
        let (m, sum) = adder();
        let V::Inst(i) = sum else { unreachable!() };
        let text = m.print_ir();
        assert!(text.contains(&format!("  %{i} = t")), "{text}");
        assert!(text.contains("b0:\n"), "{text}");
        assert!(text.contains("Some(Ret)"), "{text}");
    }
}
