use super::direct::DirectBook;
use super::handle::{PcViewHandle, ViewKind};
use super::heap::{PcDescriptorHeap, QueueFences};
use super::material::{MaterialError, MaterialId, MaterialSlotBinding, MaterialVersion, PcMaterialTable, ViewId};
use super::records::PcMaterialRecords;
use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, Weak};

const GENERATIONS: usize = 4096;
const SHARDS: usize = 64;
static GENERATION: [AtomicU32; GENERATIONS] = [const { AtomicU32::new(1) }; GENERATIONS];
static BOOKS: Mutex<Vec<Weak<MaterialBook>>> = Mutex::new(Vec::new());

thread_local! {
    static BOUND: Cell<Option<MaterialKey>> = const { Cell::new(None) };
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(super) fn scattered(allocation: u64) -> u64 {
    (allocation >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn generation(allocation: u64) -> &'static AtomicU32 {
    &GENERATION[(scattered(allocation) >> 52) as usize]
}

/// A title material: where it is allocated and which allocation there it is, so a freed address used again names
/// another material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MaterialKey {
    pub allocation: u64,
    pub generation: u32,
}

impl MaterialKey {
    pub(crate) fn is_current(self) -> bool {
        Self::of(self.allocation) == Some(self)
    }

    /// The material allocated at `allocation` now; `None` for a null address.
    pub fn of(allocation: u64) -> Option<Self> {
        (allocation != 0).then(|| Self { allocation, generation: generation(allocation).load(Ordering::Acquire) })
    }
}

/// The title binds the material at `allocation` on this thread: the tables it fills next are that material's.
pub fn material_bound(allocation: u64) {
    BOUND.set(MaterialKey::of(allocation));
}

/// The material this thread bound last, while it is still the one allocated there.
pub fn bound_material() -> Option<MaterialKey> {
    BOUND.get().filter(|key| MaterialKey::of(key.allocation) == Some(*key))
}

/// The title destroys the material at `allocation`: its records go once the lists that read them have run.
pub fn material_destroyed(allocation: u64) {
    if allocation == 0 {
        return;
    }
    generation(allocation).fetch_add(1, Ordering::AcqRel);
    let books: Vec<Arc<MaterialBook>> = locked(&BOOKS).iter().filter_map(Weak::upgrade).collect();
    for book in books {
        book.forget(allocation);
    }
}

/// One slot of a material's record as a draw resolved it: the view, `None` for the typed null of `kind`, and for a raw
/// constant view the bytes it begins early by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordRow {
    pub kind: ViewKind,
    pub handle: Option<PcViewHandle>,
    pub byte_bias: Option<u32>,
    pub byte_length: Option<u32>,
}

type Reading = (MaterialKey, [u8; 32]);

struct Entry {
    id: MaterialId,
    views: Box<[(ViewId, ViewKind)]>,
    fields: Box<[(Option<u32>, Option<u32>)]>,
}

struct Pages {
    table: PcMaterialTable,
    entries: HashMap<Reading, Entry>,
    readings: HashMap<u64, Vec<Reading>>,
    next_view: u64,
}

struct Shown {
    rows: Box<[RecordRow]>,
    version: Arc<MaterialVersion>,
}

#[derive(Default)]
#[repr(align(64))]
struct Shard(RwLock<HashMap<Reading, Shown>>);

impl Shard {
    fn shows(&self, reading: &Reading, rows: &[RecordRow]) -> Option<Arc<MaterialVersion>> {
        let shown = self.0.read().unwrap_or_else(PoisonError::into_inner);
        shown.get(reading).filter(|shown| *shown.rows == *rows).map(|shown| Arc::clone(&shown.version))
    }

    fn show(&self, reading: Reading, made: Shown) {
        let mut shown = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let _replaced = shown.insert(reading, made);
        drop(shown);
    }

    fn hide(&self, gone: &[Reading]) {
        let mut shown = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let _gone: Vec<Shown> = gone.iter().filter_map(|reading| shown.remove(reading)).collect();
        drop(shown);
    }
}

/// The records of every live title material, one per pass layout that reads it, each published again only when a view
/// it names moves. A draw whose rows did not move reads its material's shard and never waits for another material's
/// publication.
pub struct MaterialBook {
    pages: Mutex<Pages>,
    shards: [Shard; SHARDS],
    direct: DirectBook,
}

impl fmt::Debug for MaterialBook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaterialBook").field("readings", &self.len()).finish()
    }
}

impl Pages {
    fn superseded(&mut self, key: MaterialKey) -> Vec<Reading> {
        let Some(readings) = self.readings.get_mut(&key.allocation) else { return Vec::new() };
        readings.extract_if(.., |(read, _)| read.generation != key.generation).collect()
    }

    fn remove(&mut self, reading: &Reading) -> Result<(), MaterialError> {
        let Some(entry) = self.entries.remove(reading) else { return Ok(()) };
        self.table.destroy_material(entry.id, QueueFences::NONE)?;
        entry.views.iter().try_for_each(|(view, _)| self.table.unregister_view(*view))
    }

    fn insert(&mut self, reading: Reading, rows: &[RecordRow], fields: Box<[(Option<u32>, Option<u32>)]>) -> Result<MaterialId, MaterialError> {
        let mut views = Vec::with_capacity(rows.len());
        let made = self.create(rows, &fields, &mut views);
        if made.is_err() {
            for (view, _) in &views {
                let _ = self.table.unregister_view(*view);
            }
        }
        let id = made?;
        self.entries.insert(reading, Entry { id, views: views.into(), fields });
        let readings = self.readings.entry(reading.0.allocation).or_default();
        if !readings.contains(&reading) {
            readings.push(reading);
        }
        Ok(id)
    }

    fn create(
        &mut self,
        rows: &[RecordRow],
        fields: &[(Option<u32>, Option<u32>)],
        views: &mut Vec<(ViewId, ViewKind)>,
    ) -> Result<MaterialId, MaterialError> {
        let mut bindings = Vec::with_capacity(rows.len());
        for (slot, row) in rows.iter().enumerate() {
            let view_id = ViewId(self.next_view);
            self.next_view += 1;
            self.table.register_view(view_id, row.kind, row.handle)?;
            views.push((view_id, row.kind));
            bindings.push(MaterialSlotBinding { slot: slot as u16, view_id, kind: row.kind });
        }
        self.table.create_linked_record(&bindings, fields.into())
    }

    fn moved(&mut self, reading: &Reading, rows: &[RecordRow], fields: &[(Option<u32>, Option<u32>)]) -> Result<Option<MaterialId>, MaterialError> {
        let Some(entry) = self.entries.get(reading) else { return Ok(None) };
        let kinds = entry.views.iter().map(|(_, kind)| *kind);
        if *entry.fields != *fields || !kinds.eq(rows.iter().map(|row| row.kind)) {
            return Ok(None);
        }
        let id = entry.id;
        let changes: Vec<_> = entry
            .views
            .iter()
            .zip(rows)
            .filter_map(|((view, _), row)| {
                let now = self.table.view(*view)?;
                (now != row.handle).then_some((*view, now, row.handle))
            })
            .collect();
        if !changes.is_empty() {
            self.table.update_views(&changes, QueueFences::NONE)?;
        }
        Ok(Some(id))
    }
}

impl MaterialBook {
    pub fn over(heap: Arc<PcDescriptorHeap>, records: Arc<PcMaterialRecords>) -> Arc<Self> {
        let table = PcMaterialTable::with_records(heap, records);
        let pages = Pages { table, entries: HashMap::new(), readings: HashMap::new(), next_view: 0 };
        let shards = std::array::from_fn(|_| Shard::default());
        let book = Arc::new(Self { pages: Mutex::new(pages), shards, direct: DirectBook::new() });
        let mut books = locked(&BOOKS);
        books.retain(|book| book.strong_count() > 0);
        books.push(Arc::downgrade(&book));
        book
    }

    /// The current record of the material `key` as the pass layout `link_hash` reads it, holding exactly `rows` (its
    /// textures, then its constant views): the one published before while no row moved, else a new version of it. The
    /// first version of a later generation retires what earlier ones published there, and a key that is no longer
    /// current publishes nothing.
    pub fn publish(&self, key: MaterialKey, link_hash: [u8; 32], rows: &[RecordRow]) -> Result<Arc<MaterialVersion>, MaterialError> {
        let reading = (key, link_hash);
        let shard = self.shard(key.allocation);
        if let Some(version) = shard.shows(&reading, rows) {
            return Ok(version);
        }
        if !key.is_current() {
            return Err(MaterialError::Superseded);
        }
        let fields: Box<[_]> = rows.iter().map(|row| (row.byte_bias, row.byte_length)).collect();
        let mut pages = locked(&self.pages);
        if !key.is_current() {
            return Err(MaterialError::Superseded);
        }
        let superseded = pages.superseded(key);
        self.evict(&mut pages, key.allocation, &superseded);
        let id = match pages.moved(&reading, rows, &fields)? {
            Some(id) => id,
            None => {
                self.evict(&mut pages, key.allocation, &[reading]);
                pages.insert(reading, rows, fields)?
            }
        };
        pages.table.reclaim(&QueueFences::NONE);
        let version = pages.table.current(id).ok_or(MaterialError::UnknownMaterial(id))?;
        shard.show(reading, Shown { rows: rows.into(), version: Arc::clone(&version) });
        Ok(version)
    }

    fn evict(&self, pages: &mut Pages, allocation: u64, gone: &[Reading]) {
        if gone.is_empty() {
            return;
        }
        self.shard(allocation).hide(gone);
        for reading in gone {
            if let Err(error) = pages.remove(reading) {
                tracing::warn!(%error, "pc material: its record outlives it");
            }
        }
        pages.table.reclaim(&QueueFences::NONE);
    }

    fn shard(&self, allocation: u64) -> &Shard {
        &self.shards[scattered(allocation) as usize >> 32 & (SHARDS - 1)]
    }

    #[cfg(test)]
    pub(crate) fn hold_pages(&self) -> impl Sized + '_ {
        locked(&self.pages)
    }

    pub(crate) fn direct(&self) -> &DirectBook {
        &self.direct
    }

    fn forget(&self, allocation: u64) {
        self.direct.forget(allocation);
        let mut pages = locked(&self.pages);
        let readings = pages.readings.remove(&allocation).unwrap_or_default();
        self.evict(&mut pages, allocation, &readings);
    }

    /// How many records are current.
    pub fn len(&self) -> usize {
        locked(&self.pages).entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Record versions published so far.
    pub fn published(&self) -> u64 {
        locked(&self.pages).table.stats().published_versions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::host::rig::unblocked_by;
    use crate::pc_bindless::HeapConfig;

    const LAYOUT: [u8; 32] = [7; 32];

    fn book() -> (Arc<MaterialBook>, Arc<PcMaterialRecords>) {
        book_of(4096)
    }

    fn book_of(dwords: u32) -> (Arc<MaterialBook>, Arc<PcMaterialRecords>) {
        let mut memory = vec![0u32; dwords as usize].into_boxed_slice();
        let records = unsafe { PcMaterialRecords::over(memory.as_mut_ptr(), dwords, Box::new(memory)) };
        let heap = Arc::new(PcDescriptorHeap::new(HeapConfig::identity(1_000).unwrap()).unwrap());
        (MaterialBook::over(heap, Arc::clone(&records)), records)
    }

    fn rows(book: &MaterialBook, textures: [u32; 2], byte_bias: u32) -> Vec<RecordRow> {
        let title = |index, kind| locked(&book.pages).table.heap().title_view(index, kind).unwrap();
        let texture = |index| RecordRow { kind: ViewKind::Tex2D, handle: Some(title(index, ViewKind::Tex2D)), byte_bias: None, byte_length: None };
        let block = RecordRow { kind: ViewKind::RawBuffer, handle: Some(title(9, ViewKind::RawBuffer)), byte_bias: Some(byte_bias), byte_length: None };
        vec![texture(textures[0]), texture(textures[1]), block]
    }

    #[test]
    fn pc_material_rows_that_did_not_move_are_read_without_waiting_for_a_publication() {
        let (book, _) = book();
        let key = MaterialKey::of(0x6b6b_0010).unwrap();
        let shown = rows(&book, [40, 41], 4);
        let first = book.publish(key, LAYOUT, &shown).unwrap();
        unblocked_by(
            || book.hold_pages(),
            || {
                for _ in 0..64 {
                    assert!(Arc::ptr_eq(&book.publish(key, LAYOUT, &shown).unwrap(), &first));
                }
            },
        );
        let moved = book.publish(key, LAYOUT, &rows(&book, [40, 42], 4)).unwrap();
        assert_eq!((moved.version, first.version), (2, 1));
        assert!(Arc::ptr_eq(&book.publish(key, LAYOUT, &rows(&book, [40, 42], 4)).unwrap(), &moved));
        let shifted = book.publish(key, LAYOUT, &rows(&book, [40, 42], 8)).unwrap();
        assert_ne!(shifted.record, moved.record);
        assert_eq!((book.len(), book.published()), (1, 3));
        material_destroyed(key.allocation);
        assert!(book.is_empty());
        assert_eq!(book.publish(key, LAYOUT, &shown), Err(MaterialError::Superseded), "a destroyed material stays out");
        assert!(book.is_empty());
    }

    fn collider(neighbour: u64) -> u64 {
        let bucket = |allocation| scattered(allocation) >> 52;
        (1..).map(|n| neighbour + (n << 4)).find(|&at| bucket(at) == bucket(neighbour)).unwrap()
    }

    const ONE_RECORD: u32 = 64;
    const ROOM_FOR_ONE_RECORD: u32 = 64 + ONE_RECORD;

    fn views(book: &MaterialBook) -> usize {
        locked(&book.pages).table.registered_views()
    }

    #[test]
    fn pc_material_refused_a_full_buffer_leaves_nothing_of_its_earlier_generation() {
        const NEIGHBOUR: u64 = 0x7d7d_0010;
        let (book, records) = book_of(ROOM_FOR_ONE_RECORD);
        let shown = rows(&book, [40, 41], 4);
        let in_flight = book.publish(MaterialKey::of(NEIGHBOUR).unwrap(), LAYOUT, &shown).unwrap();
        assert_eq!((records.live_dwords(), views(&book)), (ONE_RECORD, shown.len()));
        material_destroyed(collider(NEIGHBOUR));
        let now = MaterialKey::of(NEIGHBOUR).unwrap();
        assert_eq!(book.publish(now, LAYOUT, &shown), Err(MaterialError::RecordsFull));
        assert_eq!((book.len(), views(&book), records.live_dwords()), (0, 0, ONE_RECORD), "only the list's own hold is left");
        drop(in_flight);
        assert_eq!(records.live_dwords(), 0, "nothing else keeps the earlier generation's record");
        let fallback = records.publish(vec![0; ONE_RECORD as usize].into()).expect("room for a list's own record");
        drop(fallback);
        drop(book.publish(now, LAYOUT, &shown).unwrap());
        assert_eq!((book.len(), views(&book), records.live_dwords()), (1, shown.len(), ONE_RECORD));
        material_destroyed(NEIGHBOUR);
        assert_eq!((book.len(), views(&book), records.live_dwords()), (0, 0, 0));
    }

    #[test]
    fn pc_material_republished_in_a_full_buffer_takes_the_room_its_earlier_record_leaves() {
        const NEIGHBOUR: u64 = 0x7e7e_0010;
        let (book, records) = book_of(ROOM_FOR_ONE_RECORD);
        drop(book.publish(MaterialKey::of(NEIGHBOUR).unwrap(), LAYOUT, &rows(&book, [40, 41], 4)).unwrap());
        material_destroyed(collider(NEIGHBOUR));
        let now = MaterialKey::of(NEIGHBOUR).unwrap();
        drop(book.publish(now, LAYOUT, &rows(&book, [40, 41], 4)).unwrap());
        let shifted = book.publish(now, LAYOUT, &rows(&book, [40, 41], 8)).unwrap();
        assert_eq!(shifted.record.as_ref().unwrap().words().last(), Some(&8));
        assert_eq!((book.len(), records.live_dwords()), (1, ONE_RECORD));
        drop(shifted);
        material_destroyed(NEIGHBOUR);
        assert_eq!((book.len(), records.live_dwords()), (0, 0));
    }

    #[test]
    fn pc_material_republished_after_a_neighbour_in_its_bucket_went_keeps_one_generation() {
        const NEIGHBOUR: u64 = 0x7c7c_0010;
        let (book, records) = book();
        let shown = rows(&book, [40, 41], 4);
        let before = MaterialKey::of(NEIGHBOUR).unwrap();
        for layout in [LAYOUT, [8; 32]] {
            book.publish(before, layout, &shown).unwrap();
        }
        let two = records.live_dwords();
        material_destroyed(collider(NEIGHBOUR));
        let now = MaterialKey::of(NEIGHBOUR).unwrap();
        assert_ne!(now, before);
        assert_eq!(book.len(), 2, "the neighbour is still alive");
        book.publish(now, LAYOUT, &shown).unwrap();
        assert_eq!((book.len(), records.live_dwords()), (1, two / 2), "only the later generation stays");
        assert_eq!(book.publish(before, LAYOUT, &shown), Err(MaterialError::Superseded));
        material_destroyed(NEIGHBOUR);
        assert_eq!((book.len(), records.live_dwords()), (0, 0));
    }

    #[test]
    fn pc_material_allocated_again_at_a_freed_address_is_another_material() {
        const AT: u64 = 0x5a5a_0010;
        material_bound(AT);
        let first = bound_material().unwrap();
        assert_eq!(first.allocation, AT);
        material_destroyed(AT);
        assert_eq!(bound_material(), None);
        material_bound(AT);
        assert_ne!(bound_material().unwrap(), first);
        material_bound(0);
        assert_eq!(bound_material(), None);
    }
}
