use super::handle::{PcViewHandle, ResourceId, ViewKind};
use super::heap::{
    HeapError, LiveList, PcDescriptorHeap, QueueFences, ResourceDeps, RetireTicket, ViewAdmission, ViewUse,
};
use super::records::{PcMaterialRecord, PcMaterialRecords};
use larp_shader_abi::pc;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// A view's identity across rotations, streaming settles and evictions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ViewId(pub u64);

/// A material's identity across versions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialId(pub u32);

/// One descriptor word of a material: the view at `slot`, of `kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MaterialSlotBinding {
    pub slot: u16,
    pub view_id: ViewId,
    pub kind: ViewKind,
}

/// What a material's record holds beside its views: the title's material words, header flags, and the bytes each of
/// its last `cbv_biases.len()` slots' raw constant views begins early by. The slots before those are its textures.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaterialBlock {
    pub words: Box<[u32]>,
    pub cbv_biases: Box<[u32]>,
    pub flags: u16,
}

impl MaterialBlock {
    /// The record of these words over the views `ids` names, slot by slot.
    pub fn record_words(&self, ids: &[u32], version: u64) -> Box<[u32]> {
        let (textures, cbvs) = ids.split_at(ids.len() - self.cbv_biases.len());
        let header = [
            version as u32,
            self.words.len() as u32 | (textures.len() as u32) << 16,
            cbvs.len() as u32 | u32::from(self.flags) << 16,
        ];
        let cbvs = cbvs.iter().zip(&self.cbv_biases).flat_map(|(&id, &bias)| [id, bias]);
        let words = header.into_iter().chain(self.words.iter().copied()).chain(textures.iter().copied());
        words.chain(cbvs).collect()
    }
}

#[derive(Debug)]
enum RecordLayout {
    Title(MaterialBlock),
    Linked(Box<[(Option<u32>, Option<u32>)]>),
}

impl RecordLayout {
    fn record_words(&self, ids: &[u32], version: u64) -> Box<[u32]> {
        match self {
            Self::Title(block) => block.record_words(ids, version),
            Self::Linked(fields) => {
                let payload = ids.len() + fields.iter().map(|(bias, length)|
                    usize::from(bias.is_some()) + usize::from(length.is_some())
                ).sum::<usize>();
                let mut words = Vec::with_capacity(3 + payload);
                words.extend([version as u32, payload as u32, 0]);
                for (&id, &(bias, length)) in ids.iter().zip(fields.iter()) {
                    words.push(id);
                    words.extend(bias);
                    words.extend(length);
                }
                words.into_boxed_slice()
            }
        }
    }
}

/// An immutable published material: native heap words, the exact handles they were read from (`None` for a typed
/// null) and the resources its passes must declare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialVersion {
    pub version: u64,
    pub words: Box<[u32]>,
    pub handles: Box<[Option<PcViewHandle>]>,
    pub usage_set: Box<[ResourceId]>,
    /// Its record in the table's [`PcMaterialRecords`], for a material made with a [`MaterialBlock`].
    pub record: Option<Arc<PcMaterialRecord>>,
}

/// Why a material or view change was refused; a refusal leaves the table unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialError {
    UnknownView(ViewId),
    UnknownMaterial(MaterialId),
    KindMismatch { view_id: ViewId, view: ViewKind, binding: ViewKind },
    StaleHandle { view_id: ViewId, handle: PcViewHandle },
    StaleUpdate { view_id: ViewId, expected: Option<PcViewHandle>, current: Option<PcViewHandle> },
    SparseSlots,
    DuplicateView(ViewId),
    ResourceNotLive { view_id: ViewId, resource: ResourceId },
    InvalidWord { view_id: ViewId, word: u32 },
    WrongTracker,
    ViewInUse(ViewId),
    BadBlock,
    RecordsFull,
    Superseded,
}

impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownView(view_id) => write!(f, "view {} is not registered", view_id.0),
            Self::UnknownMaterial(id) => write!(f, "material {} does not exist", id.0),
            Self::KindMismatch { view_id, view, binding } => {
                write!(f, "view {} is {view:?} but is bound as {binding:?}", view_id.0)
            }
            Self::StaleHandle { view_id, handle } => {
                write!(f, "view {} names {handle:?}, which is not a live view of the heap", view_id.0)
            }
            Self::StaleUpdate { view_id, expected, current } => {
                write!(f, "view {} was expected at {expected:?} but is at {current:?}", view_id.0)
            }
            Self::SparseSlots => f.write_str("material slots must run 0..n without gaps or repeats"),
            Self::DuplicateView(view_id) => write!(f, "view {} is already registered", view_id.0),
            Self::ResourceNotLive { view_id, resource } => {
                write!(f, "view {} reads {resource:?}, which is being released", view_id.0)
            }
            Self::InvalidWord { view_id, word } => {
                write!(f, "view {} would publish word {word}, which the shader ABI refuses for its kind", view_id.0)
            }
            Self::WrongTracker => f.write_str("the command list was begun on another heap's tracker"),
            Self::ViewInUse(view_id) => write!(f, "a material still reads view {}", view_id.0),
            Self::BadBlock => f.write_str("a material's block does not fit its slots or a record header"),
            Self::RecordsFull => f.write_str("the table has no room for another material record"),
            Self::Superseded => f.write_str("another material was allocated or destroyed there since"),
        }
    }
}

impl std::error::Error for MaterialError {}

/// Counters over the table's lifetime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaterialStats {
    pub published_versions: u64,
    pub unchanged_lookups: u64,
    pub fan_out_updates: u64,
    pub reclaimed_versions: u64,
    pub retired_pending: u64,
}

/// What a view update changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ViewUpdate {
    pub bumped: Vec<MaterialId>,
}

impl ViewUpdate {
    pub fn unchanged(&self) -> bool {
        self.bumped.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MaterialView {
    kind: ViewKind,
    handle: Option<PcViewHandle>,
}

#[derive(Clone, Copy, Debug)]
struct ViewRead {
    view_id: ViewId,
    kind: ViewKind,
    handle: Option<PcViewHandle>,
    kept: bool,
}

#[derive(Debug)]
struct MaterialEntry {
    bindings: Box<[MaterialSlotBinding]>,
    block: Option<RecordLayout>,
    current: Arc<MaterialVersion>,
}

#[derive(Debug)]
struct RetiredVersion {
    material: MaterialId,
    version: Arc<MaterialVersion>,
    ticket: RetireTicket,
}

/// Immutable versioned materials over one heap, with a reverse view-to-material index so a view change rewrites
/// only its dependents. Every handle is checked live against the heap, which supplies its kind and resources.
#[derive(Debug)]
pub struct PcMaterialTable {
    heap: Arc<PcDescriptorHeap>,
    views: HashMap<ViewId, MaterialView>,
    materials: Vec<Option<MaterialEntry>>,
    free: Vec<MaterialId>,
    records: Option<Arc<PcMaterialRecords>>,
    dependents: HashMap<ViewId, Vec<MaterialId>>,
    retired: Vec<RetiredVersion>,
    snapshot: Option<Arc<[Option<Arc<MaterialVersion>>]>>,
    stats: MaterialStats,
    #[cfg(test)]
    pub(super) commit_gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
}

impl Drop for PcMaterialTable {
    fn drop(&mut self) {
        let current = self.materials.iter().flatten().flat_map(|entry| entry.current.handles.iter().flatten().copied());
        self.heap.drop_readers(current);
    }
}

impl PcMaterialTable {
    pub fn new(heap: Arc<PcDescriptorHeap>) -> Self {
        Self {
            heap,
            views: HashMap::new(),
            materials: Vec::new(),
            free: Vec::new(),
            records: None,
            dependents: HashMap::new(),
            retired: Vec::new(),
            snapshot: None,
            stats: MaterialStats::default(),
            #[cfg(test)]
            commit_gate: None,
        }
    }

    /// A table that also writes each material made with a [`MaterialBlock`] into `records`, one record a version.
    pub fn with_records(heap: Arc<PcDescriptorHeap>, records: Arc<PcMaterialRecords>) -> Self {
        let mut table = Self::new(heap);
        table.records = Some(records);
        table
    }

    fn entry(&self, id: MaterialId) -> Option<&MaterialEntry> {
        self.materials.get(id.0 as usize)?.as_ref()
    }

    #[cfg(test)]
    fn pause_after_admit(&self) {
        if let Some((admitted, go)) = &self.commit_gate {
            let _ = admitted.send(());
            let _ = go.recv();
        }
    }

    #[cfg(not(test))]
    fn pause_after_admit(&self) {}

    pub fn heap(&self) -> &Arc<PcDescriptorHeap> {
        &self.heap
    }

    /// Admits every present handle against the heap in one step and resolves each read to its GPU word and
    /// resources; the admission keeps those resources from closing until it drops. A title view's slot always shows
    /// what the title recorded there, so it is live as the kind it is read by and has no resources of its own.
    fn admit<'h>(
        heap: &'h PcDescriptorHeap,
        reads: &[ViewRead],
    ) -> Result<(Vec<(u32, ResourceDeps)>, ViewAdmission<'h>), MaterialError> {
        let titles = heap.layout().title.clone();
        let uses: Vec<ViewUse> =
            reads.iter().filter_map(|read| read.handle.map(|handle| ViewUse { handle, kept: read.kept })).filter(|read| !titles.contains(&read.handle.index())).collect();
        let (metas, admission) = heap.admit_views(&uses).map_err(|(handle, error)| {
            let view_id = reads.iter().find(|read| read.handle == Some(handle)).map_or(ViewId(u64::MAX), |read| read.view_id);
            match error {
                HeapError::ResourceClosing(resource) | HeapError::ResourceReleased(resource) | HeapError::UnknownResource(resource) => {
                    MaterialError::ResourceNotLive { view_id, resource }
                }
                _ => MaterialError::StaleHandle { view_id, handle },
            }
        })?;
        let mut metas = metas.into_iter();
        let mut resolved = Vec::with_capacity(reads.len());
        for read in reads {
            let (word, deps) = match read.handle {
                None => (heap.nulls().null(read.kind), ResourceDeps::default()),
                Some(handle) if titles.contains(&handle.index()) => (handle.index(), ResourceDeps::default()),
                Some(handle) => {
                    let stale = MaterialError::StaleHandle { view_id: read.view_id, handle };
                    let meta = metas.next().ok_or(stale)?;
                    if meta.kind != read.kind {
                        return Err(MaterialError::KindMismatch { view_id: read.view_id, view: read.kind, binding: meta.kind });
                    }
                    (handle.checked_id().ok_or(stale)?, meta.deps)
                }
            };
            pc::validate_typed_gpu_view_word_in_mode(word, read.kind.abi(), read.kind.component(), heap.cut_mode())
                .map_err(|_| MaterialError::InvalidWord { view_id: read.view_id, word })?;
            resolved.push((word, deps));
        }
        Ok((resolved, admission))
    }

    /// Registers a view of `kind`; an absent handle reads the kind's typed null, a present one must be live in the heap
    /// over live resources.
    pub fn register_view(&mut self, view_id: ViewId, kind: ViewKind, handle: Option<PcViewHandle>) -> Result<(), MaterialError> {
        if self.views.contains_key(&view_id) {
            return Err(MaterialError::DuplicateView(view_id));
        }
        let heap = Arc::clone(&self.heap);
        let (_, admission) = Self::admit(&heap, &[ViewRead { view_id, kind, handle, kept: false }])?;
        self.views.insert(view_id, MaterialView { kind, handle });
        drop(admission);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn registered_views(&self) -> usize {
        self.views.len()
    }

    /// Forgets a view no material reads.
    pub fn unregister_view(&mut self, view_id: ViewId) -> Result<(), MaterialError> {
        if !self.dependents(view_id).is_empty() {
            return Err(MaterialError::ViewInUse(view_id));
        }
        self.dependents.remove(&view_id);
        self.views.remove(&view_id).map(drop).ok_or(MaterialError::UnknownView(view_id))
    }

    fn reads(
        &self,
        bindings: &[MaterialSlotBinding],
        replacing: &HashMap<ViewId, Option<PcViewHandle>>,
        current: Option<&MaterialVersion>,
        leaving: &[PcViewHandle],
    ) -> Result<Vec<ViewRead>, MaterialError> {
        bindings
            .iter()
            .map(|binding| {
                let view = self.views.get(&binding.view_id).ok_or(MaterialError::UnknownView(binding.view_id))?;
                let handle = replacing.get(&binding.view_id).copied().unwrap_or(view.handle);
                let published = current.and_then(|version| version.handles.get(usize::from(binding.slot)));
                let kept = published == Some(&handle) && !handle.is_some_and(|handle| leaving.contains(&handle));
                Ok(ViewRead { view_id: binding.view_id, kind: view.kind, handle, kept })
            })
            .collect()
    }

    fn version(
        &self,
        bindings: &[MaterialSlotBinding],
        block: Option<&RecordLayout>,
        reads: &[ViewRead],
        resolved: &[(u32, ResourceDeps)],
        version: u64,
    ) -> Result<MaterialVersion, MaterialError> {
        let mut words = vec![0; bindings.len()];
        let mut handles = vec![None; bindings.len()];
        let mut usage: Vec<ResourceId> = Vec::new();
        for ((binding, read), (word, deps)) in bindings.iter().zip(reads).zip(resolved) {
            words[usize::from(binding.slot)] = *word;
            handles[usize::from(binding.slot)] = read.handle;
            usage.extend(deps.iter());
        }
        usage.sort_unstable();
        usage.dedup();
        let record = match (&self.records, block) {
            (Some(records), Some(block)) => {
                Some(records.publish(block.record_words(&words, version)).ok_or(MaterialError::RecordsFull)?)
            }
            _ => None,
        };
        Ok(MaterialVersion { version, words: words.into(), handles: handles.into(), usage_set: usage.into(), record })
    }

    /// Publishes version 1 of a material whose slots run `0..bindings.len()`.
    pub fn create_material(&mut self, bindings: &[MaterialSlotBinding]) -> Result<MaterialId, MaterialError> {
        self.create(bindings, None)
    }

    /// [`Self::create_material`] for a material shaders read through its record: every version holds `block` and the
    /// slots' view IDs in one immutable record.
    pub fn create_material_record(
        &mut self,
        bindings: &[MaterialSlotBinding],
        block: MaterialBlock,
    ) -> Result<MaterialId, MaterialError> {
        let limit = usize::from(u16::MAX);
        if block.cbv_biases.len() > bindings.len() || bindings.len() > limit || block.words.len() > limit {
            return Err(MaterialError::BadBlock);
        }
        self.create(bindings, Some(RecordLayout::Title(block)))
    }

    pub(super) fn create_linked_record(
        &mut self,
        bindings: &[MaterialSlotBinding],
        fields: Box<[(Option<u32>, Option<u32>)]>,
    ) -> Result<MaterialId, MaterialError> {
        let payload = bindings.len() + fields.iter().map(|(bias, length)|
            usize::from(bias.is_some()) + usize::from(length.is_some())
        ).sum::<usize>();
        if fields.len() != bindings.len() || payload > pc::PC_CBV_MAX_BYTES as usize / 4 - 3 {
            return Err(MaterialError::BadBlock);
        }
        self.create(bindings, Some(RecordLayout::Linked(fields)))
    }

    fn create(&mut self, bindings: &[MaterialSlotBinding], block: Option<RecordLayout>) -> Result<MaterialId, MaterialError> {
        let mut seen = vec![false; bindings.len()];
        for binding in bindings {
            let at = usize::from(binding.slot);
            if at >= seen.len() || seen[at] {
                return Err(MaterialError::SparseSlots);
            }
            seen[at] = true;
            let view = self.views.get(&binding.view_id).ok_or(MaterialError::UnknownView(binding.view_id))?;
            if view.kind != binding.kind {
                return Err(MaterialError::KindMismatch { view_id: binding.view_id, view: view.kind, binding: binding.kind });
            }
        }
        let reads = self.reads(bindings, &HashMap::new(), None, &[])?;
        let heap = Arc::clone(&self.heap);
        let (resolved, admission) = Self::admit(&heap, &reads)?;
        self.pause_after_admit();
        let current = Arc::new(self.version(bindings, block.as_ref(), &reads, &resolved, 1)?);
        admission.commit(current.handles.iter().flatten().copied());
        let id = self.free.pop().unwrap_or(MaterialId(self.materials.len() as u32));
        if self.materials.len() <= id.0 as usize {
            self.materials.push(None);
        }
        self.materials[id.0 as usize] = Some(MaterialEntry { bindings: bindings.into(), block, current });
        self.snapshot = None;
        let mut indexed: Vec<ViewId> = bindings.iter().map(|binding| binding.view_id).collect();
        indexed.sort_unstable();
        indexed.dedup();
        for view_id in indexed {
            self.dependents.entry(view_id).or_default().push(id);
        }
        self.stats.published_versions += 1;
        drop(admission);
        Ok(id)
    }

    /// Ends a material; its last version retires behind `fences` and its ID may name another material afterwards.
    pub fn destroy_material(&mut self, id: MaterialId, fences: QueueFences) -> Result<(), MaterialError> {
        let entry = self.materials.get_mut(id.0 as usize).and_then(Option::take).ok_or(MaterialError::UnknownMaterial(id))?;
        for binding in &entry.bindings {
            if let Some(readers) = self.dependents.get_mut(&binding.view_id) {
                readers.retain(|reader| *reader != id);
            }
        }
        let ticket = self.heap.tracker().ticket(fences);
        let old = entry.current;
        self.heap.replace_readers(old.handles.iter().flatten().copied(), ticket);
        self.heap.hold_backing(old.usage_set.iter().copied(), fences);
        self.retired.push(RetiredVersion { material: id, version: old, ticket });
        self.free.push(id);
        self.snapshot = None;
        self.stats.retired_pending = self.retired.len() as u64;
        Ok(())
    }

    /// The version a draw recorded now must read.
    pub fn current(&self, id: MaterialId) -> Option<Arc<MaterialVersion>> {
        self.entry(id).map(|entry| entry.current.clone())
    }

    /// Every current version, pinned for the command list `list` until the snapshot drops; per-draw reads take no
    /// lock and clone nothing. Versions superseded after this call retire behind a serial `list` holds, so their
    /// words stay valid for it even if the table is dropped. Refuses a list begun on another tracker.
    pub fn pin_for_list<'l>(&mut self, list: &'l LiveList) -> Result<PcMaterialListSnapshot<'l>, MaterialError> {
        if !list.tracker().same_as(self.heap.tracker()) {
            return Err(MaterialError::WrongTracker);
        }
        let versions = match &self.snapshot {
            Some(versions) => Arc::clone(versions),
            None => {
                let versions: Arc<[Option<Arc<MaterialVersion>>]> =
                    self.materials.iter().map(|entry| entry.as_ref().map(|entry| Arc::clone(&entry.current))).collect();
                self.snapshot = Some(Arc::clone(&versions));
                versions
            }
        };
        let snapshot = PcMaterialSnapshot { versions, heap: Arc::clone(&self.heap) };
        Ok(PcMaterialListSnapshot { snapshot, list })
    }

    /// The materials that read `view_id`.
    pub fn dependents(&self, view_id: ViewId) -> &[MaterialId] {
        self.dependents.get(&view_id).map_or(&[], Vec::as_slice)
    }

    /// The handle `view_id` currently publishes, `Some(None)` while it reads its typed null.
    pub fn view(&self, view_id: ViewId) -> Option<Option<PcViewHandle>> {
        self.views.get(&view_id).map(|view| view.handle)
    }

    /// Moves `view_id` from `expected` to `next`, publishing new versions of only its dependents; superseded versions
    /// retire behind `fences`. Refused without changes when the view is no longer at `expected`, `next` is not live,
    /// or any view a rebuilt version reads is over a resource that is not live.
    pub fn update_view(
        &mut self,
        view_id: ViewId,
        expected: Option<PcViewHandle>,
        next: Option<PcViewHandle>,
        fences: QueueFences,
    ) -> Result<ViewUpdate, MaterialError> {
        self.update_views(&[(view_id, expected, next)], fences)
    }

    /// Moves several views at once, each from its expected handle to its next one, rebuilding every dependent once.
    /// Use it to evict every view over a resource from inside its release, since a rebuilt version may read no view
    /// over a resource that is being released. A [`MaterialError::ResourceNotLive`] refusal names another view a
    /// dependent still reads over a closing resource; add that view to the same batch, evicted too. All or nothing:
    /// any refusal leaves the table unchanged.
    pub fn update_views(
        &mut self,
        changes: &[(ViewId, Option<PcViewHandle>, Option<PcViewHandle>)],
        fences: QueueFences,
    ) -> Result<ViewUpdate, MaterialError> {
        let mut replacing = HashMap::with_capacity(changes.len());
        let mut nexts = Vec::with_capacity(changes.len());
        let mut moved = Vec::new();
        let mut leaving = Vec::new();
        for &(view_id, expected, next) in changes {
            let view = *self.views.get(&view_id).ok_or(MaterialError::UnknownView(view_id))?;
            if view.handle != expected {
                return Err(MaterialError::StaleUpdate { view_id, expected, current: view.handle });
            }
            if replacing.insert(view_id, next).is_some() {
                return Err(MaterialError::DuplicateView(view_id));
            }
            nexts.push(ViewRead { view_id, kind: view.kind, handle: next, kept: next == view.handle });
            if next != view.handle {
                moved.push(view_id);
                leaving.extend(view.handle);
            }
        }
        let mut dependents: Vec<MaterialId> =
            moved.iter().flat_map(|view_id| self.dependents(*view_id).iter().copied()).collect();
        dependents.sort_unstable();
        dependents.dedup();
        let mut reads = nexts;
        let mut spans = Vec::with_capacity(dependents.len());
        for &id in &dependents {
            let start = reads.len();
            let material = self.entry(id).ok_or(MaterialError::UnknownMaterial(id))?;
            reads.extend(self.reads(&material.bindings, &replacing, Some(&material.current), &leaving)?);
            spans.push((id, start..reads.len()));
        }
        let heap = Arc::clone(&self.heap);
        let (resolved, admission) = Self::admit(&heap, &reads)?;
        if moved.is_empty() {
            self.stats.unchanged_lookups += 1;
            return Ok(ViewUpdate::default());
        }
        let mut staged = Vec::with_capacity(spans.len());
        for (id, span) in spans {
            let material = self.entry(id).ok_or(MaterialError::UnknownMaterial(id))?;
            let next = material.current.version + 1;
            let built = self.version(&material.bindings, material.block.as_ref(), &reads[span.clone()], &resolved[span], next)?;
            let current = &material.current;
            if built.words != current.words || built.handles != current.handles || built.usage_set != current.usage_set {
                staged.push((id, Arc::new(built)));
            }
        }
        let ticket = self.heap.tracker().ticket(fences);
        let added = staged.iter().flat_map(|(_, built)| built.handles.iter().flatten().copied());
        let current = staged.iter().filter_map(|(id, _)| self.entry(*id));
        let removed = current.flat_map(|entry| entry.current.handles.iter().flatten());
        admission.commit_replacing(added, removed.copied(), Some(ticket));
        for read in &reads[..changes.len()] {
            if let Some(view) = self.views.get_mut(&read.view_id) {
                view.handle = read.handle;
            }
        }
        let mut superseded = Vec::with_capacity(staged.len());
        let mut bumped = Vec::with_capacity(staged.len());
        for (id, built) in staged {
            let Some(entry) = self.materials[id.0 as usize].as_mut() else { continue };
            let old = std::mem::replace(&mut entry.current, built);
            superseded.push((id, old));
            bumped.push(id);
            self.snapshot = None;
        }
        let held: Vec<ResourceId> = superseded.iter().flat_map(|(_, old)| old.usage_set.iter().copied()).collect();
        self.heap.hold_backing(held, fences);
        drop(admission);
        self.retired.extend(superseded.into_iter().map(|(material, version)| RetiredVersion { material, version, ticket }));
        if bumped.is_empty() {
            self.stats.unchanged_lookups += 1;
        }
        self.stats.published_versions += bumped.len() as u64;
        self.stats.fan_out_updates += bumped.len() as u64;
        self.stats.retired_pending = self.retired.len() as u64;
        Ok(ViewUpdate { bumped })
    }

    /// A view rotated from `old` to `new` (e.g. `set_min_mip` or a streaming settle); call it from the rotate's
    /// `publish` closure.
    pub fn on_view_rotated(
        &mut self,
        view_id: ViewId,
        old: PcViewHandle,
        new: PcViewHandle,
        fences: QueueFences,
    ) -> Result<ViewUpdate, MaterialError> {
        self.update_view(view_id, Some(old), Some(new), fences)
    }

    /// Versions of `id` still waiting on their tickets, oldest first.
    pub fn retired_versions(&self, id: MaterialId) -> Vec<Arc<MaterialVersion>> {
        self.retired.iter().filter(|r| r.material == id).map(|r| r.version.clone()).collect()
    }

    /// Drops every retired version whose ticket has cleared against `completed` and the heap tracker's horizon.
    pub fn reclaim(&mut self, completed: &QueueFences) -> usize {
        let horizon = self.heap.tracker().horizon(completed);
        let before = self.retired.len();
        self.retired.retain(|r| !r.ticket.reclaimable(completed, horizon));
        let reclaimed = before - self.retired.len();
        self.stats.reclaimed_versions += reclaimed as u64;
        self.stats.retired_pending = self.retired.len() as u64;
        reclaimed
    }

    pub fn stats(&self) -> MaterialStats {
        self.stats
    }
}

/// The current versions of a material table at one instant, owned independently of the table.
#[derive(Clone, Debug)]
pub struct PcMaterialSnapshot {
    versions: Arc<[Option<Arc<MaterialVersion>>]>,
    heap: Arc<PcDescriptorHeap>,
}

impl PcMaterialSnapshot {
    pub fn version(&self, id: MaterialId) -> Option<&MaterialVersion> {
        self.versions.get(id.0 as usize)?.as_deref()
    }

    /// The native heap words of material `id`, as a draw binds them.
    pub fn words(&self, id: MaterialId) -> Option<&[u32]> {
        self.version(id).map(|version| &*version.words)
    }

    pub fn len(&self) -> usize {
        self.versions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.versions.is_empty()
    }

    pub fn heap(&self) -> &Arc<PcDescriptorHeap> {
        &self.heap
    }
}

/// A [`PcMaterialSnapshot`] bound to the recording list whose serial keeps its words from being reclaimed.
#[derive(Debug)]
pub struct PcMaterialListSnapshot<'l> {
    snapshot: PcMaterialSnapshot,
    list: &'l LiveList,
}

impl PcMaterialListSnapshot<'_> {
    pub fn words(&self, id: MaterialId) -> Option<&[u32]> {
        self.snapshot.words(id)
    }

    pub fn version(&self, id: MaterialId) -> Option<&MaterialVersion> {
        self.snapshot.version(id)
    }

    pub fn serial(&self) -> u64 {
        self.list.serial()
    }

    pub fn snapshot(&self) -> &PcMaterialSnapshot {
        &self.snapshot
    }
}
