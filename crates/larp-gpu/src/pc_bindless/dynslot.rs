use std::sync::OnceLock;

use crate::descriptor::View;

/// The first DWORD of a slot record that names bytes: a buffer slot the title rewrites for its draws, as native code
/// leaves it. The seven after it are the kind, the window of the fed graphics heap or [`SLOT_NO_WINDOW`], the byte
/// offset in that window, the bytes described, the structure stride and the title address in two.
pub const SLOT_TAG: u32 = u32::from_le_bytes(*b"vDYN");
pub const SLOT_NO_WINDOW: u32 = u32::MAX;
/// Bytes between the starts of two windows, and the bytes one shows.
pub const SLOT_WINDOWS: [u64; 2] = [64 << 20, 128 << 20];
pub const SLOT_CONSTANT: u32 = 1 << 30;
pub const SLOT_RAW: u32 = 1 << 29;
const SLOT_ZERO_TAIL: u32 = 1 << 28;
/// Where the kind holds the bytes of one element of its format, over the format itself.
pub const SLOT_TEXEL_SHIFT: u32 = 16;

const BUFFER_RESOURCE: [u32; 14] = [1, 0, 0, 0, 0, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
const DEFAULT_MAPPING: u32 = 0x1688;

static WRITES: OnceLock<fn() -> u64> = OnceLock::new();
static TAIL_WINDOWS: OnceLock<fn() -> [u64; 3]> = OnceLock::new();
type TailLive = fn(u64, u32, bool, u64) -> bool;
static TAIL_LIVE: OnceLock<TailLive> = OnceLock::new();

static TAIL_PROVEN: OnceLock<TailLive> = OnceLock::new();

pub fn use_tail_validation(validate: TailLive) {
    let _ = TAIL_LIVE.set(validate);
}

/// `prove` looks a tail up in the allocator's own records, for the checks of what [`use_tail_validation`] let through.
pub fn use_tail_proof(prove: TailLive) {
    let _ = TAIL_PROVEN.set(prove);
}

/// `writes` counts the slot records written so far, for the exit log.
pub fn count_slot_writes(writes: fn() -> u64) {
    let _ = WRITES.set(writes);
}

pub(crate) fn slot_writes() -> u64 {
    WRITES.get().map_or(0, |writes| writes())
}

pub fn count_tail_windows(count: fn() -> [u64; 3]) {
    let _ = TAIL_WINDOWS.set(count);
}

pub(crate) fn tail_window_writes() -> [u64; 3] {
    TAIL_WINDOWS.get().map_or([0; 3], |count| count())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) kind: u32,
    pub(crate) window: u32,
    pub(crate) offset: u32,
    pub(crate) bytes: u32,
    pub(crate) stride: u32,
    pub(crate) address: u64,
    generation: u64,
}

impl Slot {
    #[inline]
    pub(crate) fn of([tag, kind, window, offset, bytes, stride, low, high]: [u32; 8]) -> Option<Self> {
        if tag != SLOT_TAG {
            return None;
        }
        let address = u64::from(low) | u64::from(high) << 32;
        let generation = if kind & SLOT_ZERO_TAIL != 0 { u64::from(window) | u64::from(offset) << 32 } else { 0 };
        Some(Self { kind, window, offset, bytes, stride, address, generation })
    }

    pub(crate) fn is_constant(self) -> bool {
        self.kind & SLOT_CONSTANT != 0
    }

    pub(crate) fn is_raw(self) -> bool {
        self.kind & SLOT_RAW != 0
    }

    pub(crate) fn owns_zero_tail(self) -> bool {
        self.kind & SLOT_ZERO_TAIL != 0
    }

    pub(crate) fn live(self, bytes: u32) -> bool {
        !self.owns_zero_tail() || self.generation != 0 && bytes == self.length() && TAIL_LIVE.get()
            .is_some_and(|validate| validate(self.address, bytes, self.is_constant(), self.generation))
    }

    pub(crate) fn proven(self, bytes: u32) -> bool {
        self.live(bytes) && (!self.owns_zero_tail() || TAIL_PROVEN.get()
            .is_none_or(|prove| prove(self.address, bytes, self.is_constant(), self.generation)))
    }

    pub(crate) fn format(self) -> u32 {
        self.kind & 0xff
    }

    fn texel(self) -> u32 {
        self.kind >> SLOT_TEXEL_SHIFT & 0xff
    }

    pub(crate) fn element(self) -> u32 {
        if self.stride != 0 { self.stride } else { self.texel().max(1) }
    }

    pub(crate) fn length(self) -> u32 {
        self.bytes / self.element() * self.element()
    }

    pub(crate) fn placed(self) -> ([u32; 14], [u32; 16]) {
        let mut resource = BUFFER_RESOURCE;
        resource[4] = self.bytes;
        let mut desc = [0; 16];
        (desc[0], desc[1], desc[2]) = (self.format(), 1, DEFAULT_MAPPING);
        (desc[6], desc[7], desc[8]) = (self.bytes / self.element(), self.stride, u32::from(self.is_raw()));
        (desc[10], desc[11]) = (self.address as u32, (self.address >> 32) as u32);
        (resource, desc)
    }

    pub(crate) fn view(self) -> View {
        if self.is_constant() {
            return View::Constant(self.address, self.bytes);
        }
        let (resource, desc) = self.placed();
        View::placed(false, resource, desc)
    }
}
