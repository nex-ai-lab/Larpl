use std::fmt;
use std::sync::OnceLock;

use larp_shader_abi::pc::{PC_LEGACY_MIRROR_END, PcCutMode};

/// Bytes of one title view record.
pub const TITLE_RECORD_BYTES: u64 = 32;

/// The title's view heap as its graphics start-up left it: `record_bytes` of view records at `heap_base`, then
/// `ring_bytes` of per-frame memory the title's heap object also covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleViewCensus {
    pub heap_base: u64,
    pub record_bytes: u64,
    pub ring_bytes: u64,
    /// The address the title subtracts from a view handle to get the index its shaders read.
    pub index_base: u64,
    /// The handle of the null constant view the title writes straight into its heap memory; `0` if it has none.
    pub null_constant: u64,
}

/// Why the title's view heap cannot be mirrored slot for slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CensusError {
    NoHeap,
    Unaligned,
    IndexBaseMoved,
}

impl fmt::Display for CensusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoHeap => "the title made no view heap",
            Self::Unaligned => "the title's view records are not on 32 bytes",
            Self::IndexBaseMoved => "the title counts its view indices from another address than its heap's start",
        })
    }
}

impl std::error::Error for CensusError {}

impl TitleViewCensus {
    /// The view records an identity heap mirrors, or why it cannot.
    pub fn title_records(&self) -> Result<u32, CensusError> {
        if self.heap_base == 0 || self.record_bytes == 0 {
            return Err(CensusError::NoHeap);
        }
        if !self.heap_base.is_multiple_of(TITLE_RECORD_BYTES) || !self.record_bytes.is_multiple_of(TITLE_RECORD_BYTES) {
            return Err(CensusError::Unaligned);
        }
        if self.index_base != self.heap_base {
            return Err(CensusError::IndexBaseMoved);
        }
        Ok((self.record_bytes / TITLE_RECORD_BYTES).min(u64::from(PC_LEGACY_MIRROR_END)) as u32)
    }

    /// The records of the title's whole heap object, its per-frame memory included.
    pub fn heap_records(&self) -> u64 {
        self.record_bytes.saturating_add(self.ring_bytes) / TITLE_RECORD_BYTES
    }

    /// The index the title's shaders read the record at `handle` by, if it is one of the view records.
    pub fn index_of(&self, handle: u64) -> Option<u32> {
        let at = handle.checked_sub(self.heap_base).filter(|&at| at < self.record_bytes)?;
        u32::try_from(at / TITLE_RECORD_BYTES).ok()
    }

    /// Whether the title's own arithmetic gives `handle` the mirror's `index`.
    #[inline]
    pub const fn agrees(&self, handle: u64, index: u32) -> bool {
        handle.wrapping_sub(self.index_base) >> 5 == index as u64
    }
}

impl fmt::Display for TitleViewCensus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PC_IDENTITY_CENSUS: heap_base={:#x} byte_size={:#x} record_count_N={} view_heap_cpu={:#x} ring_bytes={:#x} \
             heap_records={} null_constant={:#x}",
            self.heap_base,
            self.record_bytes,
            self.record_bytes / TITLE_RECORD_BYTES,
            self.index_base,
            self.ring_bytes,
            self.heap_records(),
            self.null_constant,
        )
    }
}

static TITLE: OnceLock<(TitleViewCensus, Result<u32, CensusError>)> = OnceLock::new();

/// Logs `census` and sizes the identity heap from it; only the process's first census counts.
pub fn publish_title_census(census: TitleViewCensus) {
    let mut first = false;
    let (_, records) = TITLE.get_or_init(|| {
        first = true;
        (census, census.title_records())
    });
    if !first {
        return;
    }
    match records {
        Ok(mirrored) if u64::from(*mirrored) < census.record_bytes / TITLE_RECORD_BYTES => {
            tracing::warn!(mirrored, "{census}: view records past the mirrored ones read null slots")
        }
        Ok(_) => tracing::info!("{census}"),
        Err(why) => tracing::warn!("{census}: no identity heap, {why}"),
    }
}

/// The published census and its mirrored record count, if the title's view heap can be mirrored.
pub fn title_census() -> Option<(TitleViewCensus, u32)> {
    TITLE.get().and_then(|(census, records)| Some((*census, records.ok()?)))
}

pub(super) fn sized(mode: PcCutMode, census: Option<Result<u32, CensusError>>) -> Option<PcCutMode> {
    match (mode, census) {
        (PcCutMode::Identity { title_records: 0 }, Some(Ok(title_records))) => {
            Some(PcCutMode::Identity { title_records })
        }
        (PcCutMode::Identity { .. }, Some(Err(_))) => None,
        (mode, _) => Some(mode),
    }
}

pub(super) fn published() -> Option<Result<u32, CensusError>> {
    TITLE.get().map(|(_, records)| *records)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIVE: TitleViewCensus = TitleViewCensus {
        heap_base: 0x10_0000_0000,
        record_bytes: 360_448 * 32,
        ring_bytes: 884_736 * 32,
        index_base: 0x10_0000_0000,
        null_constant: 0x10_0000_0000 + 7 * 32,
    };

    #[test]
    fn pc_census_counts_view_records_and_not_the_frame_ring() {
        assert_eq!((LIVE.title_records(), LIVE.heap_records()), (Ok(360_448), 1_245_184));
        assert_eq!(LIVE.index_of(LIVE.null_constant), Some(7));
        assert_eq!(LIVE.index_of(LIVE.heap_base), Some(0));
        assert_eq!(LIVE.index_of(LIVE.heap_base + 360_447 * 32), Some(360_447));
        assert_eq!(LIVE.index_of(LIVE.heap_base + 360_448 * 32), None, "a per-frame record");
        assert_eq!(LIVE.index_of(LIVE.heap_base - 32), None);
        assert!(LIVE.agrees(LIVE.heap_base + 7 * 32, 7));
        assert!(!LIVE.agrees(LIVE.heap_base + 7 * 32, 8));
        assert!(!LIVE.agrees(LIVE.heap_base - 32, 0));
        assert_eq!(
            LIVE.to_string(),
            "PC_IDENTITY_CENSUS: heap_base=0x1000000000 byte_size=0xb00000 record_count_N=360448 \
             view_heap_cpu=0x1000000000 ring_bytes=0x1b00000 heap_records=1245184 null_constant=0x10000000e0"
        );
    }

    #[test]
    fn pc_census_refuses_heaps_it_cannot_mirror() {
        for (census, why) in [
            (TitleViewCensus { heap_base: 0, ..LIVE }, CensusError::NoHeap),
            (TitleViewCensus { record_bytes: 0, ..LIVE }, CensusError::NoHeap),
            (TitleViewCensus { heap_base: LIVE.heap_base + 8, ..LIVE }, CensusError::Unaligned),
            (TitleViewCensus { record_bytes: LIVE.record_bytes + 8, ..LIVE }, CensusError::Unaligned),
            (TitleViewCensus { index_base: LIVE.heap_base + 32, ..LIVE }, CensusError::IndexBaseMoved),
        ] {
            assert_eq!(census.title_records(), Err(why), "{census}");
        }
    }

    #[test]
    fn pc_census_mirrors_no_more_records_than_the_legacy_heap_keeps() {
        for (records, mirrored) in
            [(606_781, 606_781), (606_782, 606_782), (606_783, 606_782), (1_245_184, 606_782), (1 << 35, 606_782)]
        {
            assert_eq!(TitleViewCensus { record_bytes: records * 32, ..LIVE }.title_records(), Ok(mirrored), "{records}");
        }
    }

    #[test]
    fn pc_census_sizes_only_an_unsized_identity_mode() {
        let unsized_mode = PcCutMode::Identity { title_records: 0 };
        assert_eq!(sized(unsized_mode, None), Some(unsized_mode));
        assert_eq!(sized(unsized_mode, Some(Ok(360_448))), Some(PcCutMode::Identity { title_records: 360_448 }));
        assert_eq!(sized(unsized_mode, Some(Err(CensusError::NoHeap))), None, "a refused heap runs no PC pipeline");
        for mode in [PcCutMode::Cuts1To2, PcCutMode::Cut3Final] {
            for census in [None, Some(Ok(360_448)), Some(Err(CensusError::NoHeap))] {
                assert_eq!(sized(mode, census), Some(mode));
            }
        }
    }
}
