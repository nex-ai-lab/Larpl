use super::book::{MaterialKey, scattered};
use super::handle::{PcViewHandle, ViewKind};
use super::material::MaterialVersion;
use super::watch::{self, Watched};
use crate::descriptor::View;
use crate::descriptor::host::TitleCbv;
use crate::host::FastMap;
use std::collections::VecDeque;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

const SHARDS: usize = 64;
const VARIANTS: usize = 8;
const LONGEST_WAIT: u32 = 8;
const SHARD_DWORDS: usize = (4 << 20) / SHARDS;

static INVALIDATIONS: AtomicU64 = AtomicU64::new(0);
static KEYS_DIFFER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn key_diff_counts() -> [u64; 4] {
    KEYS_DIFFER.each_ref().map(|count| count.load(Ordering::Relaxed))
}

fn signs_differ(first: &[TableSign], now: &[TableSign]) -> Option<usize> {
    let differs = |word: usize| first.len() != now.len() || first.iter().zip(now).any(|(first, now)| first[word] != now[word]);
    match [differs(1), differs(0)] {
        [true, false] => Some(0),
        [false, true] => Some(1),
        [true, true] => Some(2),
        [false, false] => None,
    }
}

/// Bindings dropped so far because their material ended or something they were made from changed.
pub(crate) fn invalidations() -> u64 {
    INVALIDATIONS.load(Ordering::Relaxed)
}

/// What a fill signed one of a material's tables with: which records its entries name, in order.
pub(crate) type TableSign = [u32; 3];
/// Header words for a non-block table entry when the material's tables have no signature.
pub(crate) type BlockWords = [u32; 3];

pub(crate) fn layout_key(link_hash: &[u8; 32], routes: &[u8; 32]) -> u64 {
    crate::host::FastHash::default().hash_one((link_hash, routes))
}

/// The tables of one material draw, as they pick a binding.
#[derive(Clone, Copy)]
pub(crate) struct Reading<'a> {
    pub(crate) key: MaterialKey,
    pub(crate) layout_key: u64,
    pub(crate) link_hash: &'a [u8; 32],
    pub(crate) routes: &'a [u8; 32],
    pub(crate) signs: &'a [TableSign],
    pub(crate) blocks: &'a [BlockWords],
}

fn folded(hash: u64, word: u64) -> u64 {
    (hash.rotate_left(26) ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn folded_words(hash: u64, words: &[[u32; 3]]) -> u64 {
    words.iter().fold(hash, |hash, &[a, b, c]| folded(folded(hash, u64::from(a) | u64::from(b) << 32), u64::from(c)))
}

#[inline]
pub(crate) fn reading_hash(reading: &Reading<'_>) -> u64 {
    let layout = folded(folded(reading.layout_key, u64::from(reading.key.generation)), reading.key.allocation);
    folded_words(folded_words(layout, reading.signs), reading.blocks)
}

/// One view of a material's record, and everything a draw needs to declare its use without its title record.
pub(crate) struct DirectView {
    pub(crate) read: u32,
    pub(crate) rank: u32,
    pub(crate) kind: ViewKind,
    pub(crate) index: u32,
    pub(crate) record: u64,
    pub(crate) view: Option<View>,
    pub(crate) lives_by_reads: bool,
    pub(crate) byte_bias: Option<u32>,
    pub(crate) side_words: [u32; 2],
}

/// One constant block of a material's record.
pub(crate) struct DirectBlock {
    pub(crate) read: u32,
    pub(crate) index: Option<u32>,
    pub(crate) record: u64,
    pub(crate) rank: u32,
    pub(crate) window: Option<(TitleCbv, PcViewHandle, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectLiveBlock {
    pub(crate) binding: u32,
    pub(crate) read: u32,
    pub(crate) rank: u32,
}

pub(crate) struct DirectRebind {
    pub(crate) binding: u32,
    pub(crate) read: u32,
    pub(crate) rank: u32,
    pub(crate) index: Option<u32>,
    pub(crate) record: u64,
    pub(crate) view: Option<View>,
    pub(crate) lives_by_reads: bool,
}

pub(crate) enum DirectRecord {
    Shared(Arc<MaterialVersion>),
    Listed { words: Box<[u32]>, rebind: Box<[DirectRebind]> },
}

impl DirectRecord {
    pub(crate) fn shared(&self) -> Option<&Arc<MaterialVersion>> {
        match self {
            Self::Shared(version) => Some(version),
            Self::Listed { .. } => None,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Shared(version) => version.record.as_ref().map_or(0, |record| record.words().len()),
            Self::Listed { words, .. } => words.len(),
        }
    }
}

/// A material's published version as one pass layout reads it, with what it was resolved from. It stands until any of
/// that changes.
pub(crate) struct DirectBinding {
    pub(crate) key: MaterialKey,
    pub(crate) layout_key: u64,
    pub(crate) link_hash: [u8; 32],
    pub(crate) routes: [u8; 32],
    pub(crate) signs: Box<[TableSign]>,
    pub(crate) blocks: Box<[BlockWords]>,
    pub(crate) record: DirectRecord,
    pub(crate) views: Box<[DirectView]>,
    pub(crate) constants: Box<[DirectBlock]>,
    pub(crate) live_blocks: Box<[DirectLiveBlock]>,
    pub(crate) watched: Box<[Watched]>,
    pub(crate) stood: AtomicU64,
    pub(crate) used: AtomicU32,
    pub(crate) verified_once: AtomicBool,
}

impl DirectBinding {
    fn reading(&self) -> Reading<'_> {
        Reading {
            key: self.key,
            layout_key: self.layout_key,
            link_hash: &self.link_hash,
            routes: &self.routes,
            signs: &self.signs,
            blocks: &self.blocks,
        }
    }

    pub(crate) fn reads(&self, reading: &Reading<'_>) -> bool {
        self.key == reading.key
            && self.layout_key == reading.layout_key
            && self.link_hash == *reading.link_hash
            && self.routes == *reading.routes
            && *self.signs == *reading.signs
            && *self.blocks == *reading.blocks
    }

    /// Whether every title record, host slot and view it was resolved from is still the one it was.
    #[inline]
    pub(crate) fn stands(&self) -> bool {
        let now = watch::changes();
        if self.stood.load(Ordering::Acquire) == now {
            return true;
        }
        let stands = watch::all_stand(&self.watched);
        if stands {
            self.stood.store(now, Ordering::Release);
        }
        stands
    }

    pub(crate) fn check_due(&self, draws: u64, stride: u64) -> bool {
        stride == 1 || (stride > 1 && (draws.is_multiple_of(stride)
            || (!self.verified_once.load(Ordering::Relaxed) && !self.verified_once.swap(true, Ordering::Relaxed))))
    }

    fn dwords(&self) -> usize {
        self.record.len().next_multiple_of(8)
    }
}

/// Why no binding answers a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unbound {
    /// The material has none for this pass layout.
    First,
    /// Its bindings are of an earlier material at that address.
    Ended,
    /// Its bindings are for other tables.
    OtherTables,
    /// Its last tables could not be bound directly.
    Refused,
    /// A remembered table variant was displaced by the per-layout limit.
    Evicted,
}

struct Evicted {
    signs: Box<[TableSign]>,
    blocks: Box<[BlockWords]>,
}

#[derive(Default)]
struct Layout {
    key: u64,
    exact_headers: bool,
    link_hash: [u8; 32],
    routes: [u8; 32],
    bindings: Vec<(u64, Arc<DirectBinding>)>,
    next: usize,
    evicted: VecDeque<(u64, Evicted)>,
    refusals: u32,
    wait: AtomicU32,
}

impl Layout {
    fn is(&self, reading: &Reading<'_>) -> bool {
        self.key == reading.layout_key && self.exact_headers == reading.signs.is_empty()
            && self.link_hash == *reading.link_hash && self.routes == *reading.routes
    }

    fn evict(&mut self, hash: u64, binding: &DirectBinding) {
        if self.evicted.len() == VARIANTS {
            self.evicted.pop_front();
        }
        self.evicted.push_back((hash, Evicted { signs: binding.signs.clone(), blocks: binding.blocks.clone() }));
    }

    fn refuse(&mut self) {
        self.refusals = (self.refusals + 1).min(LONGEST_WAIT);
        *self.wait.get_mut() = 1 << self.refusals;
    }

    fn due(&self) -> bool {
        self.wait.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(1)).is_err()
    }
}

struct Material {
    generation: u32,
    layouts: Vec<Layout>,
}

#[derive(Default)]
struct Bindings {
    materials: FastMap<u64, Material>,
    dwords: usize,
}

impl Bindings {
    fn layout(&mut self, reading: &Reading<'_>, gone: &mut Vec<Arc<DirectBinding>>) -> &mut Layout {
        if self.materials.get(&reading.key.allocation).is_some_and(|held| held.generation != reading.key.generation) {
            self.remove(reading.key.allocation, gone);
        }
        let layouts = &mut self
            .materials
            .entry(reading.key.allocation)
            .or_insert_with(|| Material { generation: reading.key.generation, layouts: Vec::new() })
            .layouts;
        let at = layouts.iter().position(|layout| layout.is(reading)).unwrap_or_else(|| {
            layouts.push(Layout {
                key: reading.layout_key, exact_headers: reading.signs.is_empty(),
                link_hash: *reading.link_hash, routes: *reading.routes, ..Layout::default()
            });
            layouts.len() - 1
        });
        &mut layouts[at]
    }

    fn remove(&mut self, allocation: u64, gone: &mut Vec<Arc<DirectBinding>>) {
        let Some(material) = self.materials.remove(&allocation) else { return };
        let start = gone.len();
        gone.extend(material.layouts.into_iter().flat_map(|layout| layout.bindings).map(|(_, binding)| binding));
        self.dwords -= gone[start..].iter().map(|binding| binding.dwords()).sum::<usize>();
    }

    fn remove_all(&mut self, gone: &mut Vec<Arc<DirectBinding>>) {
        for (_, material) in self.materials.drain() {
            gone.extend(material.layouts.into_iter().flat_map(|layout| layout.bindings).map(|(_, binding)| binding));
        }
        self.dwords = 0;
    }
}

#[derive(Default)]
#[repr(align(64))]
struct Shard(RwLock<Bindings>);

/// The direct bindings of every live material. A draw reads its material's shard once a list; only a publication or
/// the end of a material writes one.
pub(crate) struct DirectBook {
    shards: [Shard; SHARDS],
}

impl DirectBook {
    pub(super) fn new() -> Self {
        Self { shards: std::array::from_fn(|_| Shard::default()) }
    }

    fn shard(&self, allocation: u64) -> &RwLock<Bindings> {
        &self.shards[scattered(allocation) as usize >> 32 & (SHARDS - 1)].0
    }

    /// The binding for `reading`; else why there is none, and whether to publish one now.
    pub(crate) fn find(&self, reading: &Reading<'_>, hash: u64) -> Result<Arc<DirectBinding>, (Unbound, bool)> {
        let bindings = self.shard(reading.key.allocation).read().unwrap_or_else(PoisonError::into_inner);
        let Some(material) = bindings.materials.get(&reading.key.allocation) else { return Err((Unbound::First, true)) };
        if material.generation != reading.key.generation {
            return Err((Unbound::Ended, true));
        }
        let Some(layout) = material.layouts.iter().find(|layout| layout.is(reading)) else {
            return Err((Unbound::First, true));
        };
        if let Some((_, binding)) = layout.bindings.iter().find(|(stored, binding)| *stored == hash && binding.reads(reading)) {
            return Ok(Arc::clone(binding));
        }
        if let Some((_, first)) = layout.bindings.first() {
            if let Some(how) = signs_differ(&first.signs, reading.signs) {
                KEYS_DIFFER[how].fetch_add(1, Ordering::Relaxed);
            }
            if *first.blocks != *reading.blocks {
                KEYS_DIFFER[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        let evicted = layout.evicted.iter().any(|(stored, old)| {
            *stored == hash && *old.signs == *reading.signs && *old.blocks == *reading.blocks
        });
        let why = if evicted {
            Unbound::Evicted
        } else if layout.refusals == 0 {
            Unbound::OtherTables
        } else {
            Unbound::Refused
        };
        Err((why, layout.due()))
    }

    /// Adds `binding`, in place of the one that read the same tables or, past [`VARIANTS`], of the oldest. Refused once
    /// its material has ended.
    pub(crate) fn publish(&self, binding: &Arc<DirectBinding>, hash: u64) -> bool {
        let reading = binding.reading();
        let mut gone = Vec::new();
        let mut bindings = self.shard(binding.key.allocation).write().unwrap_or_else(PoisonError::into_inner);
        if !binding.key.is_current() || !watch::all_stand(&binding.watched) {
            return false;
        }
        if bindings.dwords + binding.dwords() > SHARD_DWORDS {
            bindings.remove_all(&mut gone);
        }
        let mut dwords = binding.dwords();
        let layout = bindings.layout(&reading, &mut gone);
        let ended = gone.len();
        let same = layout.bindings.iter().position(|(stored, held)| *stored == hash && held.reads(&reading));
        match same.or_else(|| (layout.bindings.len() == VARIANTS).then_some(layout.next)) {
            None => layout.bindings.push((hash, Arc::clone(binding))),
            Some(at) => {
                let (old_hash, old) = std::mem::replace(&mut layout.bindings[at], (hash, Arc::clone(binding)));
                if same.is_none() {
                    layout.evict(old_hash, &old);
                    layout.next = (at + 1) % VARIANTS;
                    if old.used.load(Ordering::Relaxed) == 0 {
                        layout.refuse();
                    } else {
                        layout.refusals = 0;
                    }
                }
                dwords = dwords.wrapping_sub(old.dwords());
                gone.push(old);
            }
        }
        bindings.dwords = bindings.dwords.wrapping_add(dwords);
        drop(bindings);
        INVALIDATIONS.fetch_add(ended as u64, Ordering::Relaxed);
        true
    }

    /// The draw of `reading` cannot be bound directly: the next ones wait longer each time before they ask again.
    pub(crate) fn refuse(&self, reading: &Reading<'_>) {
        let mut gone = Vec::new();
        let mut bindings = self.shard(reading.key.allocation).write().unwrap_or_else(PoisonError::into_inner);
        if reading.key.is_current() {
            bindings.layout(reading, &mut gone).refuse();
        }
        drop(bindings);
        INVALIDATIONS.fetch_add(gone.len() as u64, Ordering::Relaxed);
    }

    /// Something `stale` was made from changed: no later draw finds it.
    pub(crate) fn invalidate(&self, stale: &Arc<DirectBinding>) {
        let mut bindings = self.shard(stale.key.allocation).write().unwrap_or_else(PoisonError::into_inner);
        let layouts = bindings.materials.get_mut(&stale.key.allocation).map(|material| &mut material.layouts);
        let gone = layouts.into_iter().flatten().find_map(|layout| {
            let at = layout.bindings.iter().position(|(_, held)| Arc::ptr_eq(held, stale))?;
            layout.next = 0;
            Some(layout.bindings.swap_remove(at).1)
        });
        if let Some(gone) = &gone {
            bindings.dwords -= gone.dwords();
        }
        drop(bindings);
        INVALIDATIONS.fetch_add(u64::from(gone.is_some()), Ordering::Relaxed);
    }

    /// The material at `allocation` ended.
    pub(super) fn forget(&self, allocation: u64) {
        let mut gone = Vec::new();
        self.shard(allocation).write().unwrap_or_else(PoisonError::into_inner).remove(allocation, &mut gone);
        INVALIDATIONS.fetch_add(gone.len() as u64, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        let held = |shard: &Shard| -> usize {
            let bindings = shard.0.read().unwrap_or_else(PoisonError::into_inner);
            let layouts = bindings.materials.values().flat_map(|material| &material.layouts);
            layouts.map(|layout| layout.bindings.len()).sum()
        };
        self.shards.iter().map(held).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pc_bindless::watch::Change;
    use crate::pc_bindless::{HeapConfig, MaterialBook, PcDescriptorHeap, PcMaterialRecords, RecordRow, material_destroyed};

    const LINK: [u8; 32] = [7; 32];
    const ROUTES: [u8; 32] = [8; 32];
    const DWORDS: u32 = 1 << 16;

    fn book() -> Arc<MaterialBook> {
        let mut memory = vec![0u32; DWORDS as usize].into_boxed_slice();
        let records = unsafe { PcMaterialRecords::over(memory.as_mut_ptr(), DWORDS, Box::new(memory)) };
        MaterialBook::over(Arc::new(PcDescriptorHeap::new(HeapConfig::identity(1_000).unwrap()).unwrap()), records)
    }

    fn binding(book: &MaterialBook, key: MaterialKey, sign: u32) -> Arc<DirectBinding> {
        static CELL: AtomicU64 = AtomicU64::new(0);
        let rows = [RecordRow { kind: ViewKind::RawBuffer, handle: None, byte_bias: None, byte_length: None }];
        let version = book.publish(key, LINK, &rows).unwrap();
        Arc::new(DirectBinding {
            key,
            layout_key: layout_key(&LINK, &ROUTES),
            link_hash: LINK,
            routes: ROUTES,
            signs: [[sign, 0, 1]].into(),
            blocks: [].into(),
            record: DirectRecord::Shared(version),
            views: [].into(),
            constants: [].into(),
            live_blocks: [].into(),
            watched: [Watched::over(&CELL).unwrap()].into(),
            stood: AtomicU64::new(0),
            used: AtomicU32::new(0),
            verified_once: AtomicBool::new(false),
        })
    }

    fn find(book: &MaterialBook, key: MaterialKey, sign: u32) -> Result<Arc<DirectBinding>, (Unbound, bool)> {
        let reading = Reading { key, layout_key: layout_key(&LINK, &ROUTES), link_hash: &LINK, routes: &ROUTES, signs: &[[sign, 0, 1]], blocks: &[] };
        book.direct().find(&reading, reading_hash(&reading))
    }

    fn publish(direct: &DirectBook, binding: &Arc<DirectBinding>) -> bool {
        direct.publish(binding, reading_hash(&binding.reading()))
    }

    #[test]
    fn differing_signs_say_whether_named_or_held_records_changed() {
        let first = [[1, 2, 3], [4, 5, 7]];
        assert_eq!(signs_differ(&first, &first), None);
        assert_eq!(signs_differ(&first, &[[1, 2, 3], [4, 6, 9]]), Some(0));
        assert_eq!(signs_differ(&first, &[[8, 2, 5], [4, 5, 7]]), Some(1));
        assert_eq!(signs_differ(&first, &[[8, 2, 5], [4, 6, 9]]), Some(2));
    }

    #[test]
    fn pc_direct_bindings_end_with_their_material_and_never_come_back() {
        const AT: u64 = 0x4d4d_0010;
        let book = book();
        let key = MaterialKey::of(AT).unwrap();
        assert_eq!(find(&book, key, 1).err(), Some((Unbound::First, true)));
        let first = binding(&book, key, 1);
        let words = first.record.shared().unwrap().record.as_ref().unwrap().words().to_vec();
        assert!(publish(book.direct(), &first));
        assert!(Arc::ptr_eq(&find(&book, key, 1).unwrap(), &first));
        assert_eq!(find(&book, key, 2).err(), Some((Unbound::OtherTables, true)));
        let other = Reading { key, layout_key: layout_key(&LINK, &ROUTES), link_hash: &[9; 32], routes: &ROUTES, signs: &first.signs, blocks: &[] };
        assert_eq!(book.direct().find(&other, reading_hash(&other)).err(), Some((Unbound::First, true)), "another pass layout");
        material_destroyed(AT);
        assert_eq!(book.direct().len(), 0);
        assert!(!publish(book.direct(), &first), "a binding made before the end is not added after it");
        let now = MaterialKey::of(AT).unwrap();
        assert!(publish(book.direct(), &binding(&book, now, 1)));
        assert_eq!(find(&book, key, 1).err(), Some((Unbound::Ended, true)));
        assert_eq!(first.record.shared().unwrap().record.as_ref().unwrap().words(), words, "whoever still holds the ended one can read it");
    }

    #[test]
    fn pc_direct_bindings_nothing_uses_are_made_less_and_less_often() {
        let book = book();
        let key = MaterialKey::of(0x4e4e_0010).unwrap();
        for sign in 0..VARIANTS as u32 {
            assert!(publish(book.direct(), &binding(&book, key, sign)));
        }
        find(&book, key, 1).unwrap().used.store(1, Ordering::Relaxed);
        let due = |sign: u32| (1..).take_while(|_| !find(&book, key, sign).err().unwrap().1).count();
        assert_eq!(due(90), 0);
        assert!(publish(book.direct(), &binding(&book, key, 90)));
        assert_eq!(book.direct().len(), VARIANTS);
        assert_eq!(find(&book, key, 0).err(), Some((Unbound::Evicted, false)), "the oldest went, used by nothing");
        assert_eq!(due(91), 1);
        assert!(publish(book.direct(), &binding(&book, key, 91)));
        assert_eq!(due(92), 0, "one that was used clears the wait");
        let reading = Reading { key, layout_key: layout_key(&LINK, &ROUTES), link_hash: &LINK, routes: &ROUTES, signs: &[[92, 0, 1]], blocks: &[] };
        let waits: Vec<_> = (0..10)
            .map(|_| {
                book.direct().refuse(&reading);
                due(92)
            })
            .collect();
        assert_eq!(waits, [2, 4, 8, 16, 32, 64, 128, 256, 256, 256]);
    }

    #[test]
    fn pc_direct_bindings_check_headers_after_a_hash_match() {
        let book = book();
        let direct = book.direct();
        let key = MaterialKey::of(0x5252_0010).unwrap();
        let first = binding(&book, key, 0);
        let second = binding(&book, key, 1);
        assert!(direct.publish(&first, 7));
        assert_eq!(direct.find(&second.reading(), 7).err(), Some((Unbound::OtherTables, true)));
        assert!(direct.publish(&second, 7));
        assert!(Arc::ptr_eq(&direct.find(&first.reading(), 7).unwrap(), &first));
        assert!(Arc::ptr_eq(&direct.find(&second.reading(), 7).unwrap(), &second));
        for sign in 2..=VARIANTS as u32 {
            assert!(direct.publish(&binding(&book, key, sign), 7));
        }
        assert_eq!(direct.find(&first.reading(), 7).err(), Some((Unbound::Evicted, false)));
        assert!(Arc::ptr_eq(&direct.find(&second.reading(), 7).unwrap(), &second));
    }

    #[test]
    fn pc_direct_bindings_stand_until_something_they_watch_changes() {
        static CELL: AtomicU64 = AtomicU64::new(0);
        static OTHER: AtomicU64 = AtomicU64::new(0);
        let book = book();
        let key = MaterialKey::of(0x4f4f_0010).unwrap();
        let mut watching = binding(&book, key, 1);
        Arc::get_mut(&mut watching).unwrap().watched = [Watched::over(&CELL).unwrap()].into();
        assert!(publish(book.direct(), &watching));
        assert!(watching.stands());
        drop(Change::begin(&OTHER));
        assert!(watching.stands(), "something else changed");
        let change = Change::begin(&CELL);
        assert!(!watching.stands(), "from the start of a change on, before anything is written");
        drop(change);
        assert!(!watching.stands());
        book.direct().invalidate(&watching);
        assert_eq!(book.direct().len(), 0);
        book.direct().invalidate(&watching);
        assert_eq!(find(&book, key, 1).err(), Some((Unbound::OtherTables, true)), "due again at once");
    }

    #[test]
    fn pc_direct_bindings_whose_watch_moves_before_the_shard_is_free_are_not_added() {
        static CELL: AtomicU64 = AtomicU64::new(0);
        let book = book();
        let key = MaterialKey::of(0x5151_0010).unwrap();
        let watching = |sign| {
            let mut made = binding(&book, key, sign);
            Arc::get_mut(&mut made).unwrap().watched = [Watched::over(&CELL).unwrap()].into();
            made
        };
        let held = watching(1);
        assert!(publish(book.direct(), &held));
        let candidate = watching(2);
        std::thread::scope(|scope| {
            let shard = book.direct().shard(key.allocation).write().unwrap();
            let publishing = scope.spawn(|| publish(book.direct(), &candidate));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!publishing.is_finished(), "it waits for the shard");
            let change = Change::begin(&CELL);
            drop(shard);
            assert!(!publishing.join().unwrap(), "a change runs");
            drop(change);
        });
        assert!(!publish(book.direct(), &candidate), "a change ran since");
        assert_eq!(book.direct().len(), 1);
        assert!(Arc::ptr_eq(&find(&book, key, 1).unwrap(), &held), "a refused one displaces nothing");
        assert!(publish(book.direct(), &watching(2)));
        assert_eq!(book.direct().len(), 2);
    }

    #[test]
    fn pc_direct_bindings_keep_a_bounded_share_of_the_record_buffer() {
        let direct = DirectBook::new();
        let book = book();
        let key = MaterialKey::of(0x5050_0010).unwrap();
        let held = binding(&book, key, 1);
        assert!(publish(&direct, &held));
        let shard = direct.shard(key.allocation);
        assert_eq!(shard.read().unwrap().dwords, held.dwords());
        shard.write().unwrap().dwords = SHARD_DWORDS;
        assert!(publish(&direct, &binding(&book, key, 2)));
        assert_eq!((direct.len(), shard.read().unwrap().dwords), (1, held.dwords()), "a full shard starts over");
        assert!(publish(&direct, &binding(&book, key, 2)));
        assert_eq!((direct.len(), shard.read().unwrap().dwords), (1, held.dwords()), "the same tables take its place");
    }
}
