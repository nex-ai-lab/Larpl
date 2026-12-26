use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::pc_bindless::emit::Fallback;
use crate::shadow::Shadow;

macro_rules! sites {
    ($($site:ident => $family:ident, $name:literal;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub(super) enum Site { $($site,)* }

        impl Site {
            pub(super) const ALL: &[Self] = &[$(Self::$site,)*];

            pub(super) const fn family(self) -> Fallback {
                match self { $(Self::$site => Fallback::$family,)* }
            }

            pub(super) const fn name(self) -> &'static str {
                match self { $(Self::$site => $name,)* }
            }
        }
    };
}

sites! {
    ZeroCbv => Nonfed, "nonfed_zero_cbv";
    BankUnfed => Nonfed, "nonfed_bank_unfed";
    BankUnreadable => Nonfed, "nonfed_bank_unreadable";
    NoTitleIndex => Nonfed, "nonfed_no_title_index";
    NoFedSpan => Nonfed, "nonfed_no_fed_span";
    CopiedSrv => Nonfed, "nonfed_copied_srv";
    PrivateSlot => Nonfed, "nonfed_private_slot";
    RootOrConst => Nonfed, "nonfed_root_or_const";
    CountedBuf => Copyback, "copyback_counted_buf";
    NonfedUav => Copyback, "copyback_nonfed_uav";
    MissingRoute => Shape, "shape_missing_route";
    RootShape => Shape, "shape_root";
    PoolPartition => Shape, "shape_pool_partition";
    DirectionOrBuffer => Shape, "shape_dir_or_buf_mismatch";
    PrivateWindow => Shape, "shape_private_window";
    OtherShape => Shape, "shape_other";
    HalfTwin => Alias, "alias_half_twin";
    NonfedRaw => Alias, "alias_nonfed_raw";
    Nonplain => Alias, "alias_nonplain";
    ZeroOrUnaligned => Alias, "alias_zero_or_unaligned";
    NoFact => Pending, "pending_no_fact";
    StalePlaced => Pending, "pending_stale_placed";
    LegacyResolve => Pending, "pending_legacy_resolve";
    Recheck => Pending, "pending_recheck";
    ProducerShort => Nonfed, "no_title_index_short";
    ProducerTail => Nonfed, "no_title_index_zero_tail";
    ProducerShortTail => Nonfed, "no_title_index_short_zero_tail";
    ProducerAlias => Nonfed, "copied_srv_raw_alias";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Failure {
    pub(super) reason: Fallback,
    pub(super) site: Option<Site>,
}

impl From<Fallback> for Failure {
    #[inline]
    fn from(reason: Fallback) -> Self {
        Self { reason, site: None }
    }
}

impl From<Site> for Failure {
    #[inline]
    fn from(site: Site) -> Self {
        Self {
            reason: site.family(),
            site: Some(site),
        }
    }
}

pub(super) const REASONS: [&str; Fallback::COUNT] = [
    "unlinked",
    "unsupported_route",
    "pending",
    "nonfed",
    "owner_changed",
    "bounds",
    "no_bias",
    "shape",
    "copyback",
    "alias",
    "rtas",
    "sampler",
    "global_uncertified",
    "external_root",
    "cap_spans",
    "cap_uses",
    "cap_globals",
    "cap_page",
    "cap_other",
    "p3_store",
];

/// Two independent masks keep the original reason numbering, including each capacity limit.
/// `unverified` lists additional reason families whose slow state could not be read in the probe.
#[derive(Clone, Copy, Default)]
pub(super) struct Refusals {
    pub(super) reasons: u32,
    sites: u32,
    pub(super) unverified: u32,
}

impl Refusals {
    pub(super) fn add(&mut self, why: impl Into<Failure>) {
        let why = why.into();
        self.reasons |= 1 << why.reason as u8;
        if let Some(site) = why.site {
            self.sites |= 1 << site as u8;
        }
    }

    pub(super) fn unverified(&mut self, why: Fallback) {
        self.unverified |= 1 << why as u8;
    }

    pub(super) fn unverified_binding(&mut self) {
        for reason in [
            Fallback::Pending,
            Fallback::Nonfed,
            Fallback::OwnerChanged,
            Fallback::Bounds,
            Fallback::NoBias,
            Fallback::Shape,
            Fallback::Copyback,
            Fallback::Alias,
            Fallback::CapSpans,
            Fallback::CapUses,
            Fallback::CapOther,
        ] {
            self.unverified(reason);
        }
    }

    pub(super) fn scan() {
        SCANS.fetch_add(1, Relaxed);
    }

    #[inline]
    pub(super) fn record(&self, first: Failure) {
        let mask = self.reasons as usize;
        if MASKS[mask].fetch_add(1, Relaxed) == 0 {
            SEEN[mask / 64].fetch_or(1 << (mask % 64), Relaxed);
        }
        if let Some(site) = first.site {
            FIRST[site as usize].fetch_add(1, Relaxed);
        }
        for at in BitIndices(self.sites.into()) {
            ANY_SITE[at].fetch_add(1, Relaxed);
        }
        for at in BitIndices(self.unverified.into()) {
            UNVERIFIED[at].fetch_add(1, Relaxed);
        }
        if self.reasons & !NONFED_COPYBACK == 0 && self.unverified & !NONFED_COPYBACK != 0 {
            INCONCLUSIVE_CANDIDATES.fetch_add(1, Relaxed);
        }
    }
}

const MASK_COUNT: usize = 1 << Fallback::COUNT;
const NONFED_COPYBACK: u32 = (1 << Fallback::Nonfed as u8) | (1 << Fallback::Copyback as u8);
static SCANS: AtomicU64 = AtomicU64::new(0);
static INCONCLUSIVE_CANDIDATES: AtomicU64 = AtomicU64::new(0);
#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(super) fn draws_for(mask: u32) -> u64 {
    MASKS[mask as usize].load(Relaxed)
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(super) fn scans_for_test() -> u64 {
    SCANS.load(Relaxed)
}

static MASKS: [AtomicU64; MASK_COUNT] = [const { AtomicU64::new(0) }; MASK_COUNT];
static SEEN: [AtomicU64; MASK_COUNT / 64] = [const { AtomicU64::new(0) }; MASK_COUNT / 64];
static FIRST: [AtomicU64; Site::ALL.len()] = [const { AtomicU64::new(0) }; Site::ALL.len()];
static ANY_SITE: [AtomicU64; Site::ALL.len()] = [const { AtomicU64::new(0) }; Site::ALL.len()];
static UNVERIFIED: [AtomicU64; Fallback::COUNT] = [const { AtomicU64::new(0) }; Fallback::COUNT];

struct BitIndices(u64);

impl Iterator for BitIndices {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let at = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(at)
    }
}

fn log_refusals() {
    let mut masks = Vec::new();
    let mut any_reason = [0; Fallback::COUNT];
    for (word, seen) in SEEN.iter().enumerate() {
        for bit in BitIndices(seen.load(Relaxed)) {
            let mask = word * 64 + bit;
            let count = MASKS[mask].load(Relaxed);
            for reason in BitIndices(mask as u64) {
                any_reason[reason] += count;
            }
            masks.push((mask, count));
        }
    }
    let observed_refusals: u64 = masks.iter().map(|&(_, count)| count).sum();
    let combinations = masks.len();
    let only_nonfed_or_copyback: u64 = masks
        .iter()
        .filter(|&&(mask, _)| (mask as u32) & !NONFED_COPYBACK == 0)
        .map(|&(_, count)| count)
        .sum();
    let inconclusive_candidates = INCONCLUSIVE_CANDIDATES.load(Relaxed);
    let conclusive_candidates = only_nonfed_or_copyback.saturating_sub(inconclusive_candidates);
    let scans = SCANS.load(Relaxed);
    tracing::info!(
        scans,
        observed_refusals,
        combinations,
        only_nonfed_or_copyback,
        conclusive_candidates,
        inconclusive_candidates,
        "pc bindless: native refusal probe"
    );
    for (at, reason) in REASONS.iter().enumerate() {
        tracing::info!(
            reason,
            any_reason = any_reason[at],
            unverified = UNVERIFIED[at].load(Relaxed),
            "pc bindless: native refusal reason"
        );
    }
    masks.sort_unstable_by_key(|&(mask, count)| (std::cmp::Reverse(count), mask));
    for (mask, draws) in masks.into_iter().take(16) {
        let mut reasons = BitIndices(mask as u64)
            .map(|at| REASONS[at])
            .collect::<Vec<_>>()
            .join("+");
        if mask.is_power_of_two() {
            reasons.push_str("_only");
        }
        tracing::info!(mask = format_args!("{mask:#07x}"), %reasons, draws, "pc bindless: native refusal combination");
    }
    for &site in Site::ALL {
        tracing::info!(
            site = site.name(),
            first = FIRST[site as usize].load(Relaxed),
            any = ANY_SITE[site as usize].load(Relaxed),
            "pc bindless: native refusal site"
        );
    }
}

#[derive(Clone, Copy)]
pub(in crate::draw) enum CbvSource {
    Fed,
    Owned,
    Mirrored,
    Other,
}

impl CbvSource {
    const ALIGN_NAMES: [&str; 4] = ["fed", "owned", "mirrored", "other"];
    const COPY_NAMES: [&str; 4] = ["fed_p3", "owned_written", "mirrored_flight", "other"];

    pub(in crate::draw) fn of(copy: Option<&Shadow>) -> Self {
        match copy {
            Some(copy) if copy.fed() => Self::Fed,
            Some(copy) if copy.owned() => Self::Owned,
            Some(copy) if !copy.only_held() => Self::Mirrored,
            _ => Self::Other,
        }
    }

    pub(in crate::draw) fn for_copy(copy: &Shadow) -> Self {
        match Self::of(Some(copy)) {
            Self::Other => Self::Mirrored,
            source => source,
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::draw) enum CopySite {
    RawCbv,
    RootBank,
    TableBank,
    TableConstantsAt,
    TableConstantsPieceRetry,
}

impl CopySite {
    const NAMES: [&str; 5] = [
        "padded_raw_cbv",
        "padded_root_bank",
        "padded_table_bank",
        "table_constants_at",
        "table_constants_piece_retry",
    ];
}

const BANKS: [&str; 13] = ["b0", "b1", "b2", "b3", "b7", "b8", "b9", "b10", "b11", "b12", "b13", "b14", "raw_cbv"];
const MODULI: [&str; 5] = ["sub16", "mod16", "mod32", "mod64", "mod128"];
const SIZES: [&str; 4] = ["<=64B", "<=256B", "<=1KB", ">1KB"];
type AlignCounts =
    [[[[AtomicU64; SIZES.len()]; MODULI.len()]; BANKS.len()]; CbvSource::ALIGN_NAMES.len()];
static ALIGN: AlignCounts = [const {
    [const { [const { [const { AtomicU64::new(0) }; SIZES.len()] }; MODULI.len()] }; BANKS.len()]
}; CbvSource::ALIGN_NAMES.len()];
type CopyCounts = [[AtomicU64; CbvSource::COPY_NAMES.len()]; CopySite::NAMES.len()];
static COPIES: CopyCounts =
    [const { [const { AtomicU64::new(0) }; CbvSource::COPY_NAMES.len()] }; CopySite::NAMES.len()];
static COPY_COMMANDS: CopyCounts =
    [const { [const { AtomicU64::new(0) }; CbvSource::COPY_NAMES.len()] }; CopySite::NAMES.len()];

#[inline]
pub(super) fn align(source: CbvSource, bank: usize, gpu: u64, bytes: u64) {
    debug_assert!(!gpu.is_multiple_of(256));
    let modulus = gpu.trailing_zeros().saturating_sub(3) as usize;
    let size = match bytes {
        ..=64 => 0,
        ..=256 => 1,
        ..=1024 => 2,
        _ => 3,
    };
    ALIGN[source as usize][bank][modulus][size].fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::draw) fn gpu_copy(site: CopySite, source: CbvSource, commands: u64) {
    COPIES[site as usize][source as usize].fetch_add(1, Relaxed);
    COPY_COMMANDS[site as usize][source as usize].fetch_add(commands, Relaxed);
}

pub(super) fn log() {
    if !crate::perf_flags::pc_native_telemetry() {
        return;
    }
    if crate::pc_bindless::native_emit() {
        log_refusals();
    }
    for (source, banks) in CbvSource::ALIGN_NAMES.into_iter().zip(&ALIGN) {
        for (bank, moduli) in BANKS.into_iter().zip(banks) {
            for (modulo, sizes) in MODULI.into_iter().zip(moduli) {
                for (size, count) in SIZES.into_iter().zip(sizes) {
                    let copies = count.load(Relaxed);
                    if copies != 0 {
                        tracing::info!(
                            source,
                            bank,
                            modulo,
                            size,
                            copies,
                            "pc bindless: padded constant alignment site"
                        );
                    }
                }
            }
        }
    }
    for (at, site) in CopySite::NAMES.into_iter().enumerate() {
        for (kind, source) in CbvSource::COPY_NAMES.into_iter().enumerate() {
            let copies = COPIES[at][kind].load(Relaxed);
            if copies != 0 {
                let commands = COPY_COMMANDS[at][kind].load(Relaxed);
                tracing::info!(
                    site,
                    source,
                    copies,
                    commands,
                    "pc bindless: constant GPU copy site"
                );
            }
        }
    }
}
