//! Group-wise submission pipelining (`sendprep`): splits a large title
//! submission's command lists at safe closed prefix boundaries so each group
//! goes to the host GPU queue as soon as it is prepared while the CPU prepares
//! the next group in parallel.
//!
//! Planning and all groups execute under a single `host.submitted` lock hold
//! so `LINE` snapshots stay consistent across groups (`host.rs:execute_late_locked`).
//!
//! Default is OFF (`LARP_SENDPREP=0`). Conservative admissibility gate:
//! refuses any split if the submission contains:
//! - `Step::Run` or `Step::CopyMem` (arbitrary title memory write);
//! - `Step::Host` (opaque host callback that may read/mutate unmodeled state);
//! - Open buffer-object uses (`d.open_uses` non-empty);
//! - Setup waits (`h.repeat().syncs`);
//! - Any GPU write, bottom-of-pipe write, or readback (`Step::GpuWrite`,
//!   `d.writes`, `d.backs`, `d.readbacks`, `d.texture_backs`,
//!   `d.readback_backs`, `d.wrote`);
//! - Any shadow (carded or non-carded) refreshed in both prefix and suffix;
//! - Any suffix `Step::Copy` title write overlapping a prefix read page.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::object::This;

/// Number of target groups for a large submission (2 groups -> single cut at 50%
/// weight, balancing CPU/GPU overlap against per-group pre-submission overhead).
const PARTS: usize = 2;
/// Minimum total submission weight before splitting is worthwhile.
const MIN_WEIGHT: u64 = 96;
/// Maximum failed cut checks before sending the remainder as one group.
const MAX_TRIES: usize = 4;

const K_REFRESH: u8 = 0;
const K_COPY: u8 = 1;
const K_FILL: u8 = 2;
const K_HOST: u8 = 3;

const S_CALLS: usize = 0;
const S_SKIP_SMALL_OR_DUP: usize = 1;
const S_SKIP_WEIGHT: usize = 2;
const S_SPLIT_SUBMISSIONS: usize = 3;
const S_CUTS_TAKEN: usize = 4;
const S_REFUSED_RUN: usize = 5;
const S_REFUSED_HOST: usize = 6;
const S_REFUSED_OPEN_USES: usize = 7;
const S_REFUSED_SETUP_WAIT: usize = 8;
const S_REFUSED_WRITE_OR_READBACK: usize = 9;
const S_REFUSED_SHARED_SHADOW: usize = 10;
const S_REFUSED_TITLE_WRITE: usize = 11;
const S_COUNT: usize = 12;

static STATS: [AtomicU64; S_COUNT] = [const { AtomicU64::new(0) }; S_COUNT];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RefuseReason {
    Run,
    Host,
    OpenUses,
    SetupWait,
    WriteOrReadback,
    SharedShadow,
    TitleWrite,
}

impl RefuseReason {
    const fn stat_index(self) -> usize {
        match self {
            Self::Run => S_REFUSED_RUN,
            Self::Host => S_REFUSED_HOST,
            Self::OpenUses => S_REFUSED_OPEN_USES,
            Self::SetupWait => S_REFUSED_SETUP_WAIT,
            Self::WriteOrReadback => S_REFUSED_WRITE_OR_READBACK,
            Self::SharedShadow => S_REFUSED_SHARED_SHADOW,
            Self::TitleWrite => S_REFUSED_TITLE_WRITE,
        }
    }
}

pub(crate) fn report(frames: f64) {
    if !crate::perf_flags::sendprep() {
        return;
    }
    let v: [u64; S_COUNT] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    if v[S_CALLS] == 0 {
        return;
    }
    let per = |idx: usize| v[idx] as f64 / frames.max(1.0);
    tracing::info!(
        "sendprep per frame: calls {:.1}, split {:.1} (cuts {:.1}), skip(small/dup {:.1}, weight {:.1}), \
         refused(run {:.1}, host {:.1}, open_uses {:.1}, setup_wait {:.1}, write_readback {:.1}, shared_shadow {:.1}, title_write {:.1})",
        per(S_CALLS),
        per(S_SPLIT_SUBMISSIONS),
        per(S_CUTS_TAKEN),
        per(S_SKIP_SMALL_OR_DUP),
        per(S_SKIP_WEIGHT),
        per(S_REFUSED_RUN),
        per(S_REFUSED_HOST),
        per(S_REFUSED_OPEN_USES),
        per(S_REFUSED_SETUP_WAIT),
        per(S_REFUSED_WRITE_OR_READBACK),
        per(S_REFUSED_SHARED_SHADOW),
        per(S_REFUSED_TITLE_WRITE),
    );
}

/// Aligns `[from, to)` outward to `crate::watch::PAGE` (64 KiB) boundaries so
/// overlap checks match the page granularity of `watch` / `Shadow::copy_stale`.
#[inline]
fn page_align(from: usize, to: usize) -> (usize, usize) {
    let page = crate::watch::PAGE;
    let mask = page - 1;
    let a = from & !mask;
    let b = to.saturating_add(mask) & !mask;
    (a, b.max(a))
}

#[derive(Default)]
struct Summary {
    weight: u64,
    /// Arbitrary title-memory write (`Step::Run` / `Step::CopyMem`).
    run: bool,
    /// Opaque host callback (`Step::Host`).
    host: bool,
    /// List references a buffer object under an open write lock (`d.open_uses`).
    open_uses: bool,
    /// Setup command list requiring cross-queue synchronization (`h.repeat().syncs`).
    setup_wait: bool,
    /// Any GPU write, bottom-of-pipe write, or readback (`Step::GpuWrite`,
    /// `d.writes`, `d.backs`, `d.readbacks`, `d.texture_backs`,
    /// `d.readback_backs`, `d.wrote`, or in-flight card copy dependency).
    write_or_readback: bool,
    /// What its steps read: `(copy_ptr for Refresh/Exact else 0, from, to, kind)` (page-aligned).
    reads: Vec<(usize, usize, usize, u8)>,
    /// Title memory ranges its buffer copies write: `(from, to)` (page-aligned).
    title_writes: Vec<(usize, usize)>,
    /// Every `Shadow` pointer (carded or non-carded) refreshed in this list.
    refreshed_shadows: Vec<usize>,
}

fn summary(
    hosts: &[&super::HostList],
    line: Option<(&[(usize, usize)], &[(usize, usize, usize)])>,
) -> Summary {
    use super::Step;
    let mut s = Summary::default();
    for h in hosts {
        if h.repeat().syncs {
            s.setup_wait = true;
        }
        let d = h.deferred();
        if !d.open_uses.is_empty() {
            s.open_uses = true;
        }
        if !d.writes.is_empty()
            || !d.backs.is_empty()
            || !d.readbacks.is_empty()
            || !d.texture_backs.is_empty()
            || !d.readback_backs.is_empty()
            || !d.wrote.is_empty()
        {
            s.write_or_readback = true;
        }
        s.weight += 1;
        for step in &d.copies {
            s.weight += 1;
            match step {
                &Step::Copy(dst, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let src_end = src.saturating_add(len);
                    let dst_end = dst.saturating_add(len);
                    let (sa, sb) = page_align(src, src_end);
                    let (da, db) = page_align(dst, dst_end);
                    s.reads.push((0, sa, sb, K_COPY));
                    s.reads.push((0, da, db, K_COPY));
                    s.title_writes.push((da, db));
                    if let Some((w, _)) = line
                        && (super::touches(w, src, src_end) || super::touches(w, dst, dst_end))
                    {
                        s.write_or_readback = true;
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_FILL));
                }
                &Step::HostRead(src, len, _) => {
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_HOST));
                }
                Step::Refresh(copy, address, len, _) | Step::Exact(copy, address, len, _) => {
                    let (from, to) = (*address, address.saturating_add(*len));
                    let (pa, pb) = page_align(from, to);
                    let mine = std::sync::Arc::as_ptr(copy) as usize;
                    s.reads.push((mine, pa, pb, K_REFRESH));
                    if !s.refreshed_shadows.contains(&mine) {
                        s.refreshed_shadows.push(mine);
                    }
                    if matches!(step, Step::Refresh(..))
                        && let Some((w, by)) = line
                        && super::touches_other(w, by, mine, from, to)
                    {
                        s.write_or_readback = true;
                    }
                }
                Step::GpuWrite(..) => {
                    s.write_or_readback = true;
                }
                Step::Run(_) | Step::CopyMem(..) => s.run = true,
                Step::Host(_) => s.host = true,
            }
        }
    }
    s
}

#[derive(Default)]
struct Prefix {
    has_run: bool,
    has_host: bool,
    has_open_uses: bool,
    has_setup_wait: bool,
    has_write_or_readback: bool,
    read: Vec<(usize, usize)>,
    refreshed_shadows: Vec<usize>,
}

impl Prefix {
    fn take(&mut self, s: &Summary) {
        self.has_run |= s.run;
        self.has_host |= s.host;
        self.has_open_uses |= s.open_uses;
        self.has_setup_wait |= s.setup_wait;
        self.has_write_or_readback |= s.write_or_readback;
        super::join_ranges(&mut self.read, s.reads.iter().map(|&(_, a, b, _)| (a, b)));
        for &copy in &s.refreshed_shadows {
            if !self.refreshed_shadows.contains(&copy) {
                self.refreshed_shadows.push(copy);
            }
        }
    }
}

/// Conservatively checks whether `rest` is closed against `p` (safe to cut before `rest`),
/// returning the exact blocking `RefuseReason` if unsafe.
fn check_cut_safe(p: &Prefix, rest: &[Summary]) -> Result<(), RefuseReason> {
    if p.has_run || rest.iter().any(|s| s.run) {
        return Err(RefuseReason::Run);
    }
    if p.has_host || rest.iter().any(|s| s.host) {
        return Err(RefuseReason::Host);
    }
    if p.has_open_uses || rest.iter().any(|s| s.open_uses) {
        return Err(RefuseReason::OpenUses);
    }
    if p.has_setup_wait || rest.iter().any(|s| s.setup_wait) {
        return Err(RefuseReason::SetupWait);
    }
    if p.has_write_or_readback || rest.iter().any(|s| s.write_or_readback) {
        return Err(RefuseReason::WriteOrReadback);
    }
    if !p.refreshed_shadows.is_empty()
        && rest
            .iter()
            .flat_map(|s| s.refreshed_shadows.iter())
            .any(|copy| p.refreshed_shadows.contains(copy))
    {
        return Err(RefuseReason::SharedShadow);
    }
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        return Err(RefuseReason::TitleWrite);
    }
    Ok(())
}

/// Computes group boundaries `[0, ..., sums.len()]` for `sums`, optionally
/// updating global telemetry counters for cuts taken and refused by reason.
fn plan_bounds_counted(sums: &[Summary], record_stats: bool) -> Vec<usize> {
    let n = sums.len();
    if n < 2 {
        return vec![0, n];
    }
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < MIN_WEIGHT {
        return vec![0, n];
    }
    let targets: [u64; PARTS - 1] = [total >> 1];
    let mut bounds = vec![0];
    let mut t = 0;
    let mut weight = 0u64;
    let mut prefix = Prefix::default();
    let mut tries = 0;
    for j in 1..n {
        if t >= targets.len() {
            break;
        }
        weight += sums[j - 1].weight;
        prefix.take(&sums[j - 1]);
        if weight < targets[t] {
            continue;
        }
        match check_cut_safe(&prefix, &sums[j..]) {
            Ok(()) => {
                bounds.push(j);
                if record_stats {
                    STATS[S_CUTS_TAKEN].fetch_add(1, Relaxed);
                }
                while t < targets.len() && weight >= targets[t] {
                    t += 1;
                }
            }
            Err(reason) => {
                if record_stats {
                    STATS[reason.stat_index()].fetch_add(1, Relaxed);
                }
                tries += 1;
                if tries >= MAX_TRIES {
                    break;
                }
            }
        }
    }
    bounds.push(n);
    if record_stats && bounds.len() > 2 {
        STATS[S_SPLIT_SUBMISSIONS].fetch_add(1, Relaxed);
    }
    bounds
}

/// Computes group boundaries `[0, ..., sums.len()]` for `sums`.
#[cfg(test)]
fn plan_bounds(sums: &[Summary]) -> Vec<usize> {
    plan_bounds_counted(sums, false)
}

/// Cheap zero-allocation weight pre-check: returns `true` only if `hosts`
/// reaches `MIN_WEIGHT`, stopping as soon as the threshold is crossed so small
/// submissions skip cloning `line` and allocating per-list `Summary` vectors.
fn reaches_min_weight(hosts: &[Vec<&super::HostList>]) -> bool {
    let mut weight = 0u64;
    for group in hosts {
        for h in group {
            let d = h.deferred();
            weight += 1 + d.copies.len() as u64;
            if weight >= MIN_WEIGHT {
                return true;
            }
            for step in &d.copies {
                match step {
                    &super::Step::Copy(_, _, len, _) | &super::Step::Fill(_, _, len, _) => {
                        weight += (len >> 16) as u64;
                        if weight >= MIN_WEIGHT {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Splits `lists` into safe closed groups when worthwhile and sends each group
/// atomically under a single `host.submitted` lock hold via `execute_late_locked`.
pub(super) fn execute_timed(
    host: &super::Host,
    lists: &[This],
    queue: usize,
    stages: &mut super::slow_submit::Stages,
) {
    host.send_late(stages, |submitted, stages| {
        execute_locked(host, submitted, stages, lists, queue)
    });
}

fn execute_locked(
    host: &super::Host,
    submitted: &mut [u64; 2],
    stages: &mut super::slow_submit::Stages,
    lists: &[This],
    queue: usize,
) {
    STATS[S_CALLS].fetch_add(1, Relaxed);
    let n = lists.len();
    if n < 2 || (1..n).any(|i| !lists[i].is_null() && lists[..i].contains(&lists[i])) {
        STATS[S_SKIP_SMALL_OR_DUP].fetch_add(1, Relaxed);
        let (taken, order) = crate::list::detach(lists);
        return host.execute_late_locked(submitted, stages, taken, order, queue, [0; 2]);
    }
    let hosts: Vec<Vec<&super::HostList>> = lists.iter().map(|&l| crate::list::host_lists_of(l)).collect();
    if !reaches_min_weight(&hosts) {
        STATS[S_SKIP_WEIGHT].fetch_add(1, Relaxed);
        drop(hosts);
        let (taken, order) = crate::list::detach(lists);
        return host.execute_late_locked(submitted, stages, taken, order, queue, [0; 2]);
    }
    let (written, by_copy) = {
        let line = super::line();
        (line.written.clone(), line.by_copy.clone())
    };
    let sums: Vec<Summary> = hosts.iter().map(|h| summary(h, Some((&written, &by_copy)))).collect();
    let bounds = plan_bounds_counted(&sums, true);
    drop(hosts);
    for pair in bounds.windows(2) {
        crate::submitzones::to(crate::submitzones::Place::Plan);
        stages.to(crate::submitzones::Place::Plan);
        let (taken, order) = crate::list::detach(&lists[pair[0]..pair[1]]);
        host.execute_late_locked(submitted, stages, taken, order, queue, [0; 2]);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        K_COPY, K_FILL, K_HOST, K_REFRESH, Prefix, RefuseReason, S_CUTS_TAKEN, S_REFUSED_HOST,
        S_REFUSED_OPEN_USES, S_REFUSED_RUN, S_REFUSED_SETUP_WAIT, S_REFUSED_SHARED_SHADOW,
        S_REFUSED_TITLE_WRITE, S_REFUSED_WRITE_OR_READBACK, S_SPLIT_SUBMISSIONS, STATS, Summary,
        check_cut_safe, page_align, plan_bounds, plan_bounds_counted,
    };
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn splits_independent_heavy_lists_into_groups() {
        let sums: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        let bounds = plan_bounds(&sums);
        assert_eq!(bounds, vec![0, 4, 8]);
    }

    #[test]
    fn refuses_cut_for_every_conservative_hazard() {
        let mk = |n| (0..n).map(|_| Summary { weight: 32, ..Default::default() }).collect::<Vec<_>>();

        // Step::Run in suffix or prefix blocks split.
        let mut s = mk(4);
        s[3].run = true;
        assert_eq!(plan_bounds(&s), vec![0, 4]);
        let mut s = mk(4);
        s[0].run = true;
        assert_eq!(plan_bounds(&s), vec![0, 4]);

        // Step::Host in suffix or prefix blocks split.
        let mut s = mk(4);
        s[3].host = true;
        let mut p = Prefix::default();
        p.take(&s[0]);
        assert_eq!(check_cut_safe(&p, &s[1..]), Err(RefuseReason::Host));
        assert_eq!(plan_bounds(&s), vec![0, 4]);
        let mut s = mk(4);
        s[0].host = true;
        assert_eq!(plan_bounds(&s), vec![0, 4]);

        // Open buffer uses block split.
        let mut s = mk(4);
        s[2].open_uses = true;
        assert_eq!(plan_bounds(&s), vec![0, 4]);

        // Setup wait blocks split.
        let mut s = mk(4);
        s[1].setup_wait = true;
        assert_eq!(plan_bounds(&s), vec![0, 4]);

        // GPU writes / bottom-of-pipe writes / readbacks block split.
        let mut s = mk(4);
        s[0].write_or_readback = true;
        assert_eq!(plan_bounds(&s), vec![0, 4]);

        // Repeated shadow (carded or non-carded) across groups blocks split.
        let mut s = mk(4);
        s[0].refreshed_shadows.push(0xAAA);
        s[3].refreshed_shadows.push(0xAAA);
        assert_eq!(plan_bounds(&s), vec![0, 4]);

        // Disjoint shadows allow split.
        let mut s = mk(4);
        s[0].refreshed_shadows.push(0xAAA);
        s[3].refreshed_shadows.push(0xBBB);
        assert_eq!(plan_bounds(&s), vec![0, 2, 4]);

        // Suffix title write overlapping prefix read page blocks split.
        let mut s = mk(4);
        let (ra, rb) = page_align(0x10_0000, 0x10_0100);
        let (wa, wb) = page_align(0x10_8000, 0x10_8100);
        s[0].reads.push((0, ra, rb, K_COPY));
        s[3].title_writes.push((wa, wb));
        assert_eq!(plan_bounds(&s), vec![0, 4]);
    }

    #[test]
    fn telemetry_counters_track_cuts_taken_and_every_refusal_reason() {
        let snap = |idx: usize| STATS[idx].load(Relaxed);

        let before_cuts = snap(S_CUTS_TAKEN);
        let before_splits = snap(S_SPLIT_SUBMISSIONS);
        let ok: Vec<Summary> = (0..4).map(|_| Summary { weight: 32, ..Default::default() }).collect();
        assert_eq!(plan_bounds_counted(&ok, true), vec![0, 2, 4]);
        assert!(snap(S_CUTS_TAKEN) >= before_cuts + 1);
        assert!(snap(S_SPLIT_SUBMISSIONS) >= before_splits + 1);

        let cases: &[(usize, fn(&mut [Summary]))] = &[
            (S_REFUSED_RUN, |s| s[1].run = true),
            (S_REFUSED_HOST, |s| s[1].host = true),
            (S_REFUSED_OPEN_USES, |s| s[1].open_uses = true),
            (S_REFUSED_SETUP_WAIT, |s| s[0].setup_wait = true),
            (S_REFUSED_WRITE_OR_READBACK, |s| s[0].write_or_readback = true),
            (S_REFUSED_SHARED_SHADOW, |s| {
                s[0].refreshed_shadows.push(0x111);
                s[1].refreshed_shadows.push(0x111);
            }),
            (S_REFUSED_TITLE_WRITE, |s| {
                s[0].reads.push((0, 0x10000, 0x20000, K_FILL));
                s[1].title_writes.push((0x10000, 0x20000));
            }),
        ];
        for &(stat_idx, mutate) in cases {
            let before = snap(stat_idx);
            let mut s: Vec<Summary> = (0..2).map(|_| Summary { weight: 64, ..Default::default() }).collect();
            mutate(&mut s);
            assert_eq!(plan_bounds_counted(&s, true), vec![0, 2]);
            assert!(snap(stat_idx) >= before + 1, "stat index {stat_idx} did not increment");
        }
    }

    #[test]
    fn randomized_split_vs_unsplit_execution_order_and_visibility_equivalence() {
        const PAGES: usize = 6;
        const SHADOWS: usize = 4;
        const PAGE_BYTES: usize = crate::watch::PAGE;
        const BASE_ADDR: usize = 0x1000_0000;
        const SHADOW_PTRS: [usize; SHADOWS] = [0xA000, 0xB000, 0xC000, 0xD000];

        #[derive(Clone, Copy)]
        enum SimStep {
            Copy { dst: usize, src: usize },
            Fill { src: usize },
            HostRead { src: usize },
            Refresh { shadow: usize, page: usize },
            GpuWrite { shadow: usize, page: usize, val: u64 },
            Back { page: usize, val: u64 },
            Run { page: usize, val: u64 },
            Host { page: usize },
        }

        fn summarize_list(steps: &[SimStep]) -> Summary {
            let mut s = Summary { weight: 28, ..Default::default() };
            for &step in steps {
                match step {
                    SimStep::Copy { dst, src } => {
                        let (sa, sb) = (BASE_ADDR + src * PAGE_BYTES, BASE_ADDR + (src + 1) * PAGE_BYTES);
                        let (da, db) = (BASE_ADDR + dst * PAGE_BYTES, BASE_ADDR + (dst + 1) * PAGE_BYTES);
                        s.reads.push((0, sa, sb, K_COPY));
                        s.reads.push((0, da, db, K_COPY));
                        s.title_writes.push((da, db));
                    }
                    SimStep::Fill { src } => {
                        let (sa, sb) = (BASE_ADDR + src * PAGE_BYTES, BASE_ADDR + (src + 1) * PAGE_BYTES);
                        s.reads.push((0, sa, sb, K_FILL));
                    }
                    SimStep::HostRead { src } => {
                        let (sa, sb) = (BASE_ADDR + src * PAGE_BYTES, BASE_ADDR + (src + 1) * PAGE_BYTES);
                        s.reads.push((0, sa, sb, K_HOST));
                    }
                    SimStep::Refresh { shadow, page } => {
                        let (pa, pb) = (BASE_ADDR + page * PAGE_BYTES, BASE_ADDR + (page + 1) * PAGE_BYTES);
                        s.reads.push((SHADOW_PTRS[shadow], pa, pb, K_REFRESH));
                        if !s.refreshed_shadows.contains(&SHADOW_PTRS[shadow]) {
                            s.refreshed_shadows.push(SHADOW_PTRS[shadow]);
                        }
                    }
                    SimStep::GpuWrite { .. } | SimStep::Back { .. } => s.write_or_readback = true,
                    SimStep::Run { .. } => s.run = true,
                    SimStep::Host { .. } => s.host = true,
                }
            }
            s
        }

        #[derive(Debug, PartialEq, Eq)]
        struct ExecResult {
            title: [u64; PAGES],
            shadows: [[u64; PAGES]; SHADOWS],
            cpu_observations: Vec<(u8, usize, u64)>,
            gpu_observations: Vec<(usize, usize, u64)>,
        }

        fn execute_groups(lists: &[Vec<SimStep>], bounds: &[usize]) -> ExecResult {
            let mut title = [10, 20, 30, 40, 50, 60];
            let mut shadows = [title; SHADOWS];
            let mut watch_dirty = [[false; PAGES]; SHADOWS];
            let mut cpu_observations = Vec::new();
            let mut gpu_observations = Vec::new();
            let mut seen_shadow_in_prior_group = [false; SHADOWS];

            for pair in bounds.windows(2) {
                enum GpuOp { Read(usize, usize), Write(usize, usize, u64), Back(usize, u64) }
                let mut pending_refresh: [Option<(usize, usize)>; SHADOWS] = [None; SHADOWS];
                let mut gpu_ops: Vec<GpuOp> = Vec::new();

                let flush_shadow = |sh: usize,
                                    pending: &mut [Option<(usize, usize)>; SHADOWS],
                                    title: &[u64; PAGES],
                                    shadows: &mut [[u64; PAGES]; SHADOWS],
                                    dirty: &mut [[bool; PAGES]; SHADOWS],
                                    prior: &[bool; SHADOWS]| {
                    if let Some((lo, hi)) = pending[sh].take() {
                        assert!(
                            !prior[sh],
                            "hazard: shadow {sh} refreshed across multiple split groups"
                        );
                        for p in lo..=hi {
                            if dirty[sh][p] {
                                shadows[sh][p] = title[p];
                                dirty[sh][p] = false;
                            }
                        }
                    }
                };
                let flush_all = |pending: &mut [Option<(usize, usize)>; SHADOWS],
                                 title: &[u64; PAGES],
                                 shadows: &mut [[u64; PAGES]; SHADOWS],
                                 dirty: &mut [[bool; PAGES]; SHADOWS],
                                 prior: &[bool; SHADOWS]| {
                    for sh in 0..SHADOWS {
                        flush_shadow(sh, pending, title, shadows, dirty, prior);
                    }
                };

                for list in &lists[pair[0]..pair[1]] {
                    for &step in list {
                        match step {
                            SimStep::Copy { dst, src } => {
                                flush_all(&mut pending_refresh, &title, &mut shadows, &mut watch_dirty, &seen_shadow_in_prior_group);
                                title[dst] = title[src];
                                for sh in 0..SHADOWS {
                                    watch_dirty[sh][dst] = true;
                                }
                                cpu_observations.push((1, dst, title[dst]));
                            }
                            SimStep::Fill { src } => cpu_observations.push((2, src, title[src])),
                            SimStep::HostRead { src } => cpu_observations.push((3, src, title[src])),
                            SimStep::Host { page } => cpu_observations.push((4, page, title[page])),
                            SimStep::Run { page, val } => {
                                flush_all(&mut pending_refresh, &title, &mut shadows, &mut watch_dirty, &seen_shadow_in_prior_group);
                                title[page] = val;
                                for sh in 0..SHADOWS {
                                    watch_dirty[sh][page] = true;
                                }
                                cpu_observations.push((5, page, val));
                            }
                            SimStep::Refresh { shadow, page } => {
                                pending_refresh[shadow] = Some(match pending_refresh[shadow] {
                                    Some((lo, hi)) => (lo.min(page), hi.max(page)),
                                    None => (page, page),
                                });
                                gpu_ops.push(GpuOp::Read(shadow, page));
                            }
                            SimStep::GpuWrite { shadow, page, val } => {
                                flush_shadow(shadow, &mut pending_refresh, &title, &mut shadows, &mut watch_dirty, &seen_shadow_in_prior_group);
                                gpu_ops.push(GpuOp::Write(shadow, page, val));
                            }
                            SimStep::Back { page, val } => gpu_ops.push(GpuOp::Back(page, val)),
                        }
                    }
                }
                let group_refreshed: [bool; SHADOWS] = std::array::from_fn(|sh| pending_refresh[sh].is_some());
                flush_all(&mut pending_refresh, &title, &mut shadows, &mut watch_dirty, &seen_shadow_in_prior_group);
                for op in gpu_ops {
                    match op {
                        GpuOp::Read(sh, page) => gpu_observations.push((sh, page, shadows[sh][page])),
                        GpuOp::Write(sh, page, val) => {
                            gpu_observations.push((sh + 16, page, shadows[sh][page]));
                            shadows[sh][page] = val;
                            title[page] = val;
                            for other in 0..SHADOWS {
                                watch_dirty[other][page] = other != sh;
                            }
                        }
                        GpuOp::Back(page, val) => {
                            title[page] = val;
                            for sh in 0..SHADOWS {
                                watch_dirty[sh][page] = true;
                            }
                        }
                    }
                }
                for sh in 0..SHADOWS {
                    seen_shadow_in_prior_group[sh] |= group_refreshed[sh];
                }
            }
            for sh in 0..SHADOWS {
                for p in 0..PAGES {
                    if watch_dirty[sh][p] {
                        shadows[sh][p] = title[p];
                    }
                }
            }
            ExecResult { title, shadows, cpu_observations, gpu_observations }
        }

        // Verify C-5 counterexample: Back + suffix Step::Host diverges if split; planner refuses.
        let c5_lists = vec![
            vec![SimStep::Back { page: 2, val: 999 }],
            vec![SimStep::Fill { src: 0 }],
            vec![SimStep::Fill { src: 1 }],
            vec![SimStep::Host { page: 2 }],
        ];
        let c5_sums: Vec<Summary> = c5_lists.iter().map(|l| summarize_list(l)).collect();
        assert_eq!(plan_bounds(&c5_sums), vec![0, 4]);
        assert_ne!(
            execute_groups(&c5_lists, &[0, 2, 4]).cpu_observations,
            execute_groups(&c5_lists, &[0, 4]).cpu_observations,
        );

        let mut seed: u64 = 0x5EED_C510_4509_0002;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut splits_tested = 0usize;
        for case in 0..500u64 {
            let n_lists = 4 + (next() as usize % 5);
            // Half the cases omit stateful GPU writes/runs/hosts so real splits are heavily exercised.
            let stateful = (case % 2) == 0;
            let mut lists: Vec<Vec<SimStep>> = Vec::with_capacity(n_lists);
            for li in 0..n_lists {
                let n_steps = 1 + (next() as usize % 2);
                let mut steps = Vec::with_capacity(n_steps);
                for si in 0..n_steps {
                    let r = next() % 100;
                    let p0 = (next() as usize) % PAGES;
                    let p1 = (next() as usize) % PAGES;
                    // Partition shadows across first/second halves on clean cases to exercise real cuts.
                    let sh = if stateful {
                        (next() as usize) % SHADOWS
                    } else if li < n_lists / 2 {
                        (next() as usize) % 2
                    } else {
                        2 + ((next() as usize) % 2)
                    };
                    let val = 1000 + case * 100 + (li as u64) * 10 + si as u64;
                    let step = if stateful {
                        match r {
                            0..=29 => SimStep::Fill { src: p0 },
                            30..=49 => SimStep::HostRead { src: p0 },
                            50..=69 => SimStep::Refresh { shadow: sh, page: p0 },
                            70..=79 => SimStep::Copy { dst: p0, src: p1 },
                            80..=85 => SimStep::GpuWrite { shadow: sh, page: p0, val },
                            86..=90 => SimStep::Back { page: p0, val },
                            91..=95 => SimStep::Run { page: p0, val },
                            _ => SimStep::Host { page: p0 },
                        }
                    } else {
                        match r {
                            0..=39 => SimStep::Fill { src: p0 },
                            40..=64 => SimStep::HostRead { src: p0 },
                            65..=89 => SimStep::Refresh { shadow: sh, page: p0 },
                            _ => SimStep::Copy { dst: p0, src: p1 },
                        }
                    };
                    steps.push(step);
                }
                lists.push(steps);
            }
            let sums: Vec<Summary> = lists.iter().map(|l| summarize_list(l)).collect();
            let bounds = plan_bounds(&sums);
            if bounds.len() > 2 {
                splits_tested += 1;
            }
            let unsplit = execute_groups(&lists, &[0, n_lists]);
            let split = execute_groups(&lists, &bounds);
            assert_eq!(split, unsplit, "case {case} diverged under bounds {bounds:?}");
        }
        assert!(
            splits_tested >= 100,
            "randomized equivalence test must exercise real splits (got {splits_tested})"
        );
    }
}
