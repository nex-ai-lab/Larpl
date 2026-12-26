use std::sync::atomic::{AtomicBool, AtomicU32};

use super::verify::Verdict;
use super::*;
use crate::descriptor::Lifetime;
use crate::pc_bindless::direct::{
    DirectBinding, DirectBlock, DirectLiveBlock, DirectRebind, DirectRecord, DirectView, Reading, Unbound,
    key_diff_counts, reading_hash,
};
use crate::pc_bindless::watch::{self, Watched};

static MAT: [AtomicU64; MAT_COUNTS] = [const { AtomicU64::new(0) }; MAT_COUNTS];
pub(super) const HITS: usize = 0;
pub(super) const HEADERS_SKIPPED: usize = 1;
pub(super) const PUBLISHES: usize = 2;
pub(super) const CHECKED: usize = 3;
pub(super) const MISMATCHES: usize = 4;
pub(super) const RACED: usize = 5;
pub(super) const FALLBACKS: usize = 6;
pub(super) const MAT_COUNTS: usize = FALLBACKS + 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fallback {
    NoMaterial,
    Compute,
    FirstPublish,
    Invalidated,
    DirtyOrDynamic,
    BookRefused,
    Off,
    QuietSkip,
    VariantEvicted,
}

#[derive(Clone, Copy)]
enum Refusal {
    NoRow,
    Listed(Listed),
    NoVersion,
    SameRows,
    DirectBlock,
    BadTagOrIndex,
    WatchRecord,
    NamedMismatch,
    ViewResolve,
    ViewWatch,
    ViewShows,
    HandleOrBias,
    WatchChanged,
    PublishRejected,
}

const REFUSE_COUNTS: usize = 20;
static REFUSED: [AtomicU64; REFUSE_COUNTS] = [const { AtomicU64::new(0) }; REFUSE_COUNTS];

impl Refusal {
    fn count(self) {
        let at = match self {
            Self::NoRow => 0,
            Self::Listed(reason) => 2 + reason as usize,
            Self::NoVersion => 8,
            Self::SameRows => 9,
            Self::DirectBlock => 10,
            Self::BadTagOrIndex => 11,
            Self::WatchRecord => 12,
            Self::NamedMismatch => 13,
            Self::ViewResolve => 14,
            Self::ViewWatch => 15,
            Self::ViewShows => 16,
            Self::HandleOrBias => 17,
            Self::WatchChanged => 18,
            Self::PublishRejected => 19,
        };
        if matches!(self, Self::Listed(_)) {
            REFUSED[1].fetch_add(1, Ordering::Relaxed);
        }
        REFUSED[at].fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn flush_counts(counts: &mut [u64; MAT_COUNTS]) {
    for (total, count) in MAT.iter().zip(counts) {
        if *count != 0 {
            total.fetch_add(std::mem::take(count), Ordering::Relaxed);
        }
    }
}

pub(super) fn counts() -> [u64; MAT_COUNTS] {
    MAT.each_ref().map(|count| count.load(Ordering::Relaxed))
}

pub(super) fn log_counts() {
    let [mat_direct_hits, mat_headers_skipped, mat_publishes, mat_verify_checked, mat_verify_mismatches, mat_verify_raced,
        no_material, compute, first_publish, invalidated, dirty_or_dynamic, book_refused,
        verify_disabled_or_off, quiet_skips, variant_evicted] = MAT.each_ref().map(|count| count.load(Ordering::Relaxed));
    let unsupported_slot = book_refused + quiet_skips + variant_evicted;
    let mat_fallbacks = no_material + compute + first_publish + invalidated + dirty_or_dynamic + unsupported_slot
        + verify_disabled_or_off;
    let mat_invalidations = crate::pc_bindless::direct::invalidations();
    tracing::info!(mat_direct_hits, mat_fallbacks, mat_publishes, mat_invalidations, mat_headers_skipped,
        mat_verify_checked, mat_verify_mismatches, mat_verify_raced, "pc bindless: direct materials");
    tracing::info!(no_material, compute, first_publish, invalidated, dirty_or_dynamic, unsupported_slot,
        verify_disabled_or_off, "pc bindless: mat_fallbacks");
    let [no_row, record_listed, listed_raw_alias, listed_transient, listed_cbv_raw, listed_cbv_upload, listed_rtas, listed_half_twin,
        no_version, same_rows, direct_block, bad_tag_or_index, watch_record, named_mismatch, direct_view_resolve,
        direct_view_watch, direct_view_shows, handle_or_bias, watch_changed, publish_rejected] =
        REFUSED.each_ref().map(|count| count.load(Ordering::Relaxed));
    let [key_signs_differ_nonref, key_signs_differ_ref_idx, key_signs_differ_both, key_blocks_differ] = key_diff_counts();
    tracing::info!(no_row, record_listed, listed_raw_alias, listed_transient, listed_cbv_raw, listed_cbv_upload, listed_rtas, listed_half_twin,
        no_version, same_rows, direct_block, bad_tag_or_index, watch_record, named_mismatch, direct_view_resolve,
        direct_view_watch, direct_view_shows, handle_or_bias, watch_changed, publish_rejected, book_refused, quiet_skips, variant_evicted,
        typed_alias = listed_raw_alias, unfed_cbv = listed_cbv_upload, half_twin = listed_half_twin,
        transient_other = listed_transient, key_signs_differ_nonref, key_signs_differ_ref_idx, key_signs_differ_both, key_blocks_differ,
        "pc bindless: direct refuses");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ListRecordSpan {
    pub(super) dword: u32,
    pub(super) start: u32,
    pub(super) len: u32,
}

impl PcRecorder {
    pub(super) fn list_words(&self, span: ListRecordSpan) -> Option<&[u32]> {
        self.list_record_words.get(span.start as usize..)?.get(..span.len as usize)
    }

    pub(super) fn list_record(&mut self, pass: &Pass<'_>, words: &[u32]) -> Option<ListRecordSpan> {
        let hash = crate::host::FastHash::default().hash_one(words);
        if let Some(span) = self.listed_as(hash, words) {
            self.work[LIST_RECORD_HIT] += 1;
            return Some(span);
        }
        let span = self.live_list_record(pass, words)?;
        self.list_record_index.entry(hash).or_insert(span);
        Some(span)
    }

    fn listed_as(&self, hash: u64, words: &[u32]) -> Option<ListRecordSpan> {
        self.list_record_index.get(&hash).copied().filter(|&span| self.list_words(span) == Some(words))
    }

    pub(super) fn lists_record(&self, words: &[u32]) -> bool {
        self.listed_as(crate::host::FastHash::default().hash_one(words), words).is_some()
    }

    pub(super) fn live_list_record(&mut self, pass: &Pass<'_>, words: &[u32]) -> Option<ListRecordSpan> {
        let own = |room| pass.list.hold(Box::new(room));
        let dword = self.list_records.publish_slice(pass.pc.records(), words, own)?;
        let start = u32::try_from(self.list_record_words.len()).ok()?;
        let span = ListRecordSpan { dword, start, len: words.len() as u32 };
        self.list_record_words.extend_from_slice(words);
        self.work[LIST_RECORD_NEW] += 1;
        Some(span)
    }

    fn hold_version(&mut self, list: &HostList, version: &Arc<MaterialVersion>) {
        let versions = self.list_versions.get_or_insert_with(|| {
            let versions = Arc::default();
            list.hold(Box::new(Arc::clone(&versions)));
            versions
        });
        versions.lock().unwrap_or_else(PoisonError::into_inner).push(Arc::clone(version));
    }
}

#[derive(Default)]
pub(super) struct UsedRoom {
    extras: Vec<(u32, Bound)>,
    base_listed_words: Vec<u32>,
    last_block_heads: Vec<Head>,
    block_extras: Vec<(u32, Bound)>,
    scratch_words: Vec<u32>,
    block_heads: Vec<Head>,
    block_slots: Vec<Head>,
}

pub(super) struct Used {
    pub(super) binding: Arc<DirectBinding>,
    pub(super) stamps: Option<Stamps>,
    pub(super) needs: u8,
    pub(super) listed: Option<ListRecordSpan>,
    pub(super) extras: Vec<(u32, Bound)>,
    pub(super) live_record: Option<ListRecordSpan>,
    pub(crate) active_live: bool,
    pub(crate) base_listed_words: Vec<u32>,
    pub(crate) last_block_heads: Vec<Head>,
    pub(crate) last_block_stamps: Option<Stamps>,
    pub(crate) shared_block_stamps: Option<Stamps>,
    pub(crate) block_needs: u8,
    pub(crate) block_extras: Vec<(u32, Bound)>,
    pub(crate) scratch_words: Vec<u32>,
    block_heads: Vec<Head>,
    block_slots: Vec<Head>,
}

impl Used {
    fn over(binding: Arc<DirectBinding>, room: UsedRoom) -> Self {
        let UsedRoom {
            extras, base_listed_words, last_block_heads, block_extras, scratch_words, block_heads, block_slots,
        } = room;
        Self {
            binding, stamps: None, needs: 0, listed: None, extras, live_record: None, active_live: false,
            base_listed_words, last_block_heads, last_block_stamps: None,
            shared_block_stamps: None, block_needs: 0, block_extras, scratch_words, block_heads, block_slots,
        }
    }

    pub(super) fn into_room(self) -> UsedRoom {
        fn emptied<T>(mut held: Vec<T>) -> Vec<T> {
            held.clear();
            held
        }
        UsedRoom {
            extras: emptied(self.extras),
            base_listed_words: emptied(self.base_listed_words),
            last_block_heads: emptied(self.last_block_heads),
            block_extras: emptied(self.block_extras),
            scratch_words: emptied(self.scratch_words),
            block_heads: emptied(self.block_heads),
            block_slots: emptied(self.block_slots),
        }
    }

    pub(super) fn list_span(&self) -> Option<ListRecordSpan> {
        if self.active_live { self.live_record } else { self.listed }
    }

    fn shared_record(&self) -> Option<&Arc<PcMaterialRecord>> {
        self.binding.record.shared().filter(|_| !self.active_live)?.record.as_ref()
    }

    pub(super) fn material_id(&self) -> Option<u32> {
        self.shared_record().map(|record| record.material_id()).or_else(|| self.list_span().map(|span| span.dword))
    }

    fn shown_views<'a>(&'a self, pass: &'a Pass<'_>) -> impl Iterator<Item = (u32, u64, View)> + 'a {
        let repacked = |read: &u32| self.active_live && pass.meta.plan.material_blocks.contains(read);
        let bound = self.binding.views.iter()
            .filter(move |shown| !repacked(&shown.read))
            .filter_map(|shown| Some((shown.index, shown.record, shown.view.clone()?)));
        let live = self.last_block_heads.iter()
            .filter(|_| self.active_live)
            .filter_map(|head| Some((head.index()?, head.record, head.peek()?)))
            .filter(|(.., view)| verify::names_its_texture(view));
        bound.chain(live)
    }

    pub(super) fn record_words<'a>(&'a self, rec: &'a PcRecorder) -> Option<&'a [u32]> {
        match self.shared_record() {
            Some(record) => Some(record.words()),
            None => rec.list_words(self.list_span()?),
        }
    }
}

pub(super) struct SlotUse {
    pub(super) record: u64,
    pub(super) stamps: Stamps,
    pub(super) needs: u8,
    pub(super) copy: Option<Copy>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Copy {
    pub(super) buffer: usize,
    pub(super) id: u64,
    pub(super) address: u64,
    pub(super) bytes: u64,
}

impl Copy {
    pub(super) fn of(copy: &Shadow, address: u64, bytes: u64) -> Self {
        Self { buffer: copy.buffer.as_raw() as usize, id: copy.id(), address, bytes }
    }
}

const QUIET_LAYOUTS: usize = 64;
const QUIET_DRAWS: u8 = 16;

#[derive(Default)]
struct QuietReading {
    hash: u64,
    left: u8,
    key: Option<MaterialKey>,
    link_hash: [u8; 32],
    routes: [u8; 32],
    signs: Vec<TableSign>,
    blocks: Vec<BlockWords>,
}

pub(super) struct Quiet([QuietReading; QUIET_LAYOUTS]);

impl Default for Quiet {
    fn default() -> Self {
        Self(std::array::from_fn(|_| QuietReading::default()))
    }
}

impl Quiet {
    fn at(hash: u64) -> usize {
        (hash >> 58) as usize
    }

    fn skips(&mut self, hash: u64, reading: &Reading<'_>) -> bool {
        let quiet = &mut self.0[Self::at(hash)];
        let skips = quiet.left != 0 && quiet.hash == hash && quiet.key == Some(reading.key)
            && quiet.link_hash == *reading.link_hash && quiet.routes == *reading.routes
            && quiet.signs == reading.signs && quiet.blocks == reading.blocks;
        quiet.left -= u8::from(skips);
        skips
    }

    fn start(&mut self, hash: u64, reading: &Reading<'_>) {
        let quiet = &mut self.0[Self::at(hash)];
        (quiet.hash, quiet.left, quiet.key) = (hash, QUIET_DRAWS, Some(reading.key));
        (quiet.link_hash, quiet.routes) = (*reading.link_hash, *reading.routes);
        quiet.signs.clear();
        quiet.signs.extend_from_slice(reading.signs);
        quiet.blocks.clear();
        quiet.blocks.extend_from_slice(reading.blocks);
    }
}

fn touch(record: u64) -> bool {
    let (entry, generation) = (Head { record, ..Head::default() }).words();
    crate::descriptor::touch_ring_view(entry, generation)
}

#[derive(Clone, Copy)]
pub(super) struct Wanted {
    key: MaterialKey,
    hash: u64,
}

impl State {
    fn filled_entry(&self, pass: &Pass<'_>, read: u32) -> Option<u64> {
        let read = pass.meta.plan.reads[read as usize];
        let slot = self.table_slots[usize::from(pass.compute)].get(usize::from(read.table_slot))?;
        let table = self.pc_table(pass.compute, read.table_slot)?;
        matches!(slot.described, Described::Transient(_)).then(|| table + u64::from(read.entry) * TITLE_RECORD_BYTES)
    }

    fn owner_of([tag, low, high, generation]: [u32; 4]) -> Option<MaterialKey> {
        let allocation = u64::from(low) | u64::from(high) << 32;
        (tag == REFERENCE_TAG && allocation != 0).then_some(MaterialKey { allocation, generation })
    }

    fn material_tables(&self, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<MaterialKey, Fallback> {
        let plan = &pass.meta.plan;
        rec.signs.clear();
        rec.block_words.clear();
        let entry = |read: u32| self.filled_entry(pass, read).map_or([0; 8], crate::descriptor::read_filled_record::<8>);
        let [tag, _, low, high, generation, ..] = entry(plan.material_reads[0]);
        let mut owner = Self::owner_of([tag, low, high, generation]);
        let mut signed = !plan.material_tables.is_empty();
        for &read in &plan.material_tables {
            let [tag, _, low, high, generation, sign @ ..] = entry(read);
            owner = owner.or_else(|| Self::owner_of([tag, low, high, generation]));
            signed &= tag == REFERENCE_TAG && sign != [0; 3];
            rec.signs.push(sign);
        }
        if signed {
            if owner.is_none() {
                owner = plan.material_blocks.iter().find_map(|&read| {
                    let [tag, _, low, high, generation, ..] = entry(read);
                    Self::owner_of([tag, low, high, generation])
                });
            }
        } else {
            rec.signs.clear();
            for &read in &plan.material_reads {
                let at = self.filled_entry(pass, read).ok_or(Fallback::DirtyOrDynamic)?;
                let [tag, word, low, high, generation] = crate::descriptor::read_filled_record::<5>(at);
                owner = owner.or_else(|| Self::owner_of([tag, low, high, generation]));
                if !plan.material_blocks.contains(&read) {
                    rec.block_words.push([tag, word, if tag == REFERENCE_TAG { 0 } else { low }]);
                }
            }
        }
        let key = owner.ok_or(Fallback::NoMaterial)?;
        if key.is_current() { Ok(key) } else { Err(Fallback::Invalidated) }
    }

    #[inline]
    pub(super) fn pc_direct(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>) -> Option<usize> {
        rec.wanted = None;
        match self.find_direct(rec, pass) {
            Ok(at) => {
                rec.mat[HITS] += 1;
                Some(at)
            }
            Err(why) => {
                rec.mat[FALLBACKS + why as usize] += 1;
                None
            }
        }
    }

    fn find_direct(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<usize, Fallback> {
        if !crate::perf_flags::pc_material_cut3() {
            return Err(Fallback::Off);
        }
        if pass.compute {
            return Err(Fallback::Compute);
        }
        if pass.meta.plan.material_rows == 0 || pass.meta.plan.material_reads.is_empty() {
            return Err(Fallback::NoMaterial);
        }
        let key = self.material_tables(rec, pass)?;
        let (signs, blocks) = (std::mem::take(&mut rec.signs), std::mem::take(&mut rec.block_words));
        let reading = Reading {
            key, layout_key: pass.meta.direct_layout_key, link_hash: &pass.meta.link_hash, routes: &pass.meta.routing_digest, signs: &signs, blocks: &blocks,
        };
        let found = self.direct_for(rec, pass, &reading);
        (rec.signs, rec.block_words) = (signs, blocks);
        found
    }

    fn direct_for(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, reading: &Reading<'_>) -> Result<usize, Fallback> {
        let hash = reading_hash(reading);
        let listed = rec.directs_at.get(&hash).copied();
        let listed = listed.filter(|&at| rec.directs[at].as_ref().is_some_and(|used| used.binding.reads(reading)));
        let at = match listed {
            Some(at) => at,
            None => {
                let binding = Self::binding_for(rec, pass, reading, hash)?;
                let room = rec.used_pool.pop().unwrap_or_default();
                rec.directs.push(Some(Used::over(binding, room)));
                rec.directs_at.insert(hash, rec.directs.len() - 1);
                rec.directs.len() - 1
            }
        };
        let mut used = rec.directs[at].take().ok_or(Fallback::Invalidated)?;
        let non_blocks = used.binding.stands()
            && (used.stamps.is_some_and(|stamps| stamps.stand(used.needs, rec.stamps))
                || self.declare_non_blocks(rec, pass, &mut used) && used.binding.stands());
        let blocks = non_blocks && self.sync_live_blocks(rec, pass, &mut used);
        if !non_blocks || !used.binding.stands() {
            pass.pc.book().direct().invalidate(&used.binding);
            rec.directs_at.remove(&hash);
            rec.known_directs.remove(&hash);
            rec.wanted = Some(Wanted { key: reading.key, hash });
            return Err(Fallback::Invalidated);
        }
        rec.directs[at] = Some(used);
        if blocks { Ok(at) } else { Err(Fallback::DirtyOrDynamic) }
    }

    fn binding_for(
        rec: &mut PcRecorder, pass: &Pass<'_>, reading: &Reading<'_>, hash: u64,
    ) -> Result<Arc<DirectBinding>, Fallback> {
        let book = pass.pc.book().direct();
        let known = rec.known_directs.get(&hash).and_then(Weak::upgrade).filter(|binding| binding.reads(reading));
        let mut stale = false;
        if let Some(binding) = known {
            if binding.stands() {
                rec.work[KNOWN_DIRECT_HIT] += 1;
                return Ok(binding);
            }
            rec.work[KNOWN_DIRECT_STALE] += 1;
            rec.known_directs.remove(&hash);
            book.invalidate(&binding);
            stale = true;
        } else {
            rec.work[KNOWN_DIRECT_MISS] += 1;
        }
        if !stale && rec.quiet.skips(hash, reading) {
            return Err(Fallback::QuietSkip);
        }
        let binding = book.find(reading, hash).map_err(|(why, due)| {
            rec.wanted = (due || stale).then_some(Wanted { key: reading.key, hash });
            if stale {
                return Fallback::Invalidated;
            }
            if matches!(why, Unbound::Refused | Unbound::Evicted) && !due {
                rec.quiet.start(hash, reading);
            }
            match why {
                Unbound::First => Fallback::FirstPublish,
                Unbound::Ended => Fallback::Invalidated,
                Unbound::OtherTables => Fallback::DirtyOrDynamic,
                Unbound::Refused => Fallback::BookRefused,
                Unbound::Evicted => Fallback::VariantEvicted,
            }
        })?;
        binding.used.store(1, Ordering::Relaxed);
        if rec.known_directs.len() >= KNOWN_DIRECTS {
            rec.known_directs.clear();
        }
        rec.known_directs.insert(hash, Arc::downgrade(&binding));
        Ok(binding)
    }

    fn declare_non_blocks(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, used: &mut Used) -> bool {
        let mut needs = 0;
        for shown in &used.binding.views {
            let Some(view) = &shown.view else { continue };
            let held = rec.uses.get(&shown.index);
            if let Some(held) = held.filter(|held| held.record == shown.record && held.stamps.stand(held.needs, rec.stamps)) {
                needs |= held.needs;
                continue;
            }
            if shown.lives_by_reads && !touch(shown.record) {
                return false;
            }
            let backing = PcRecorder::backing(&mut rec.backings, rec.stamps.views, shown.record, view, false);
            let steady = match &backing {
                Some((copy, address, bytes)) => {
                    if !copy.has_grids() && pass.host.shows(shown.index, &copy.buffer) == Some(false) {
                        return false;
                    }
                    readable_buffer(pass.list, ResourceType::Srv, copy, *address, *bytes, None, None).1
                }
                None => pass.readable_or_open(ResourceType::Srv, view, None, None),
            };
            let copy = backing.as_ref().map(|(copy, address, bytes)| Copy::of(copy, *address, *bytes));
            let use_needs = needs_of(steady);
            needs |= use_needs;
            rec.uses.insert(shown.index, SlotUse { record: shown.record, stamps: rec.stamps, needs: use_needs, copy });
        }
        for constant in &used.binding.constants {
            if pass.meta.plan.material_blocks.contains(&constant.read) || constant.window.is_none() {
                continue;
            }
            if !self.declare_block(rec, pass, constant) {
                return false;
            }
            needs |= NEEDS_REFRESHES;
        }
        match &used.binding.record {
            DirectRecord::Shared(version) => {
                if used.stamps.is_none() {
                    rec.hold_version(pass.list, version);
                }
            }
            DirectRecord::Listed { words, rebind } => {
                used.scratch_words.clear();
                used.scratch_words.extend_from_slice(words);
                used.extras.clear();
                for shown in rebind.iter() {
                    if shown.lives_by_reads && !touch(shown.record) {
                        return false;
                    }
                    let at = shown.binding as usize;
                    let (binding, (source, kind)) = (&pass.meta.bindings[at], pass.meta.routes[at]);
                    let Some(kind) = kind else { return false };
                    let head = Head {
                        record: shown.record, past_index: shown.index.map_or(0, |index| index + 1), ..Head::default()
                    };
                    let (entry, generation) = head.words();
                    let live;
                    let decoded = if shown.view.is_some()
                        && matches!(crate::descriptor::lifetime(entry, generation), Lifetime::Entry(_))
                    {
                        live = head.resolve();
                        if live != shown.view {
                            return false;
                        }
                        live.as_ref()
                    } else {
                        shown.view.as_ref()
                    };
                    rec.needs = 0;
                    let Ok(bound) = self.pc_entry_from(rec, pass, head, kind, binding, source, decoded, pass.meta.raw_read_policy(at)) else {
                        return false;
                    };
                    if bound.id > larp_shader_abi::pc::PC_MAX_VIEW_ID {
                        return false;
                    }
                    needs |= rec.needs | NEEDS_COUNTS;
                    let PcBindingLocation::MaterialRow { dword } = binding.location else { return false };
                    used.scratch_words[dword as usize] = bound.id;
                    if let Some(PcBindingLocation::MaterialRow { dword }) = binding.metadata.byte_length {
                        used.scratch_words[dword as usize] = bound.byte_length;
                    }
                    if Self::material_pass_words(binding) {
                        used.extras.push((shown.binding, bound));
                    }
                    if let Some(PcBindingLocation::MaterialRow { dword }) = binding.metadata.raw_bias {
                        used.scratch_words[dword as usize] = bound.raw_bias;
                    }
                }
                let words = &mut used.scratch_words;
                if !used.binding.live_blocks.is_empty() {
                    if used.base_listed_words != *words {
                        std::mem::swap(&mut used.base_listed_words, words);
                        used.last_block_stamps = None;
                    }
                } else {
                    let Some(span) = rec.list_record(pass, words) else { return false };
                    used.listed = Some(span);
                }
            }
        }
        (used.stamps, used.needs) = (Some(rec.stamps), needs);
        true
    }

    fn declare_block(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, block: &DirectBlock) -> bool {
        let Some((block, handle, raw_bias)) = block.window else { return true };
        let Some((_, offset, _)) = self.pc_fed_block(rec, pass, block) else { return false };
        Self::pc_window(&mut rec.slots, pass, offset, block.bytes()) == Some((handle, raw_bias))
    }

    fn live_block_head(&self, pass: &Pass<'_>, read: u32) -> Option<Head> {
        let read = pass.meta.plan.reads[read as usize];
        let Some(table) = self.pc_table(pass.compute, read.table_slot) else { return Some(Head::default()) };
        let at = table + u64::from(read.entry) * TITLE_RECORD_BYTES;
        let filled = self.table_slots[usize::from(pass.compute)].get(usize::from(read.table_slot))
            .is_some_and(|slot| matches!(slot.described, Described::Transient(_)));
        let record = if filled {
            crate::descriptor::read_filled_record::<8>(at)
        } else {
            crate::descriptor::read_record::<8>(at)
        };
        let [tag, word, low, high, generation, ..] = record;
        match tag {
            REFERENCE_TAG if pass.pc.holds(word) => Some(Head {
                record: Head::view(crate::descriptor::read_record(pass.pc.title_handle(word))),
                allocation: u64::from(low) | u64::from(high) << 32,
                generation,
                past_index: word + 1,
                slot: None,
            }),
            SLOT_TAG => Slot::of(record).map(Head::of_slot),
            0 | VIEW_TAG => {
                let past_index = at.checked_sub(pass.pc.title_handle(0))
                    .and_then(|past| u32::try_from(past / TITLE_RECORD_BYTES).ok())
                    .filter(|&index| pass.pc.holds(index))
                    .map_or(0, |index| index + 1);
                Some(Head { record: Head::view([tag, word, low, high, generation]), past_index, ..Head::default() })
            }
            _ => None,
        }
    }

    fn fed_block_bound(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, head: Head, binding: &PcPassBinding, policy: RawReadPolicy,
    ) -> Option<Bound> {
        if head.record == 0 || head.past_index != 0 || binding.metadata.raw_bias.is_none() || !head.holds_constant() || policy.zero_tail {
            return None;
        }
        let block = head.constant()?;
        if block.bytes() < policy.min() {
            return None;
        }
        let (_, offset, _) = self.pc_fed_block(rec, pass, block)?;
        let (handle, raw_bias) = Self::pc_window(&mut rec.slots, pass, offset, block.bytes())?;
        Some(Bound::pooled(handle, raw_bias, block.bytes(), 1))
    }

    fn sync_live_blocks(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, used: &mut Used) -> bool {
        let live_blocks = &used.binding.live_blocks;
        if live_blocks.is_empty() {
            return true;
        }
        used.block_heads.clear();
        for block in live_blocks {
            let Some(head) = self.live_block_head(pass, block.read) else { return false };
            if head.slot.is_some_and(|slot| slot.owns_zero_tail() && !slot.live(slot.length())) { return false; }
            used.block_heads.push(head);
        }

        if let DirectRecord::Shared(_) = &used.binding.record {
            let constants = || used.binding.constants.iter()
                .filter(|constant| pass.meta.plan.material_blocks.contains(&constant.read));
            let mut constant_at = constants().peekable();
            let mut view_at = used.binding.views.iter()
                .filter(|view| pass.meta.plan.material_blocks.contains(&view.read)).peekable();
            let matches = live_blocks.iter().zip(&used.block_heads).all(|(block, head)| {
                if head.slot.is_some() {
                    return false;
                }
                if let Some(constant) = constant_at.next_if(|constant| constant.rank == block.rank) {
                    (constant.record, constant.index) == (head.record, head.index())
                } else {
                    view_at.next_if(|view| view.rank == block.rank)
                        .is_some_and(|view| (view.record, Some(view.index)) == (head.record, head.index()))
                }
            });
            if matches {
                if used.shared_block_stamps.is_none_or(|stamps| !stamps.stand(NEEDS_REFRESHES, rec.stamps)) {
                    if !constants().all(|block| self.declare_block(rec, pass, block)) {
                        return false;
                    }
                    used.shared_block_stamps = Some(rec.stamps);
                }
                used.active_live = false;
                used.block_extras.clear();
                return true;
            }
        }
        if used.active_live && used.last_block_heads == used.block_heads && used.live_record.is_some()
            && used.last_block_stamps.is_some_and(|stamps| stamps.stand(used.block_needs, rec.stamps))
            && used.block_slots.iter().all(|&head| pass.shows(head, NEEDS_SLOT))
        {
            return true;
        }

        let words = match &used.binding.record {
            DirectRecord::Shared(version) => {
                let Some(record) = &version.record else { return false };
                record.words()
            }
            DirectRecord::Listed { .. } => used.base_listed_words.as_slice(),
        };
        used.scratch_words.clear();
        used.scratch_words.extend_from_slice(words);
        used.last_block_stamps = None;
        used.block_extras.clear();
        used.block_slots.clear();
        let mut needs = 0;
        for (block, &head) in live_blocks.iter().zip(&used.block_heads) {
            let at = block.binding as usize;
            let (binding, (source, kind)) = (&pass.meta.bindings[at], pass.meta.routes[at]);
            let Some(kind) = kind else { return false };
            rec.needs = NEEDS_REFRESHES;
            let min = pass.meta.raw_read_policy(at);
            let slot = head.slot.and_then(|slot| Self::pc_slot(rec, pass, slot, kind, binding, min));
            let head = if slot.is_some() { head } else { head.viewed() };
            let fed = slot.or_else(|| self.fed_block_bound(rec, pass, head, binding, min));
            rec.work[if fed.is_some() { FED_REBIND_HIT } else { FED_REBIND_MISS }] += 1;
            let bound = match fed {
                Some(bound) => bound,
                None => {
                    let (entry, generation) = head.words();
                    let live = if head.record == 0 {
                        None
                    } else {
                        match crate::descriptor::lifetime(entry, generation) {
                            Lifetime::Entry(_) => head.resolve(),
                            Lifetime::Reads if !touch(head.record) => return false,
                            _ => None,
                        }
                    };
                    let resolved = self.pc_entry_from(rec, pass, head, kind, binding, source, live.as_ref(), min);
                    let Ok(bound) = resolved else { return false };
                    bound
                }
            };
            if bound.id > larp_shader_abi::pc::PC_MAX_VIEW_ID {
                return false;
            }
            needs |= rec.needs;
            if rec.needs & NEEDS_SLOT != 0 {
                used.block_slots.push(head);
            }
            let PcBindingLocation::MaterialRow { dword } = binding.location else { return false };
            used.scratch_words[dword as usize] = bound.id;
            if let Some(PcBindingLocation::MaterialRow { dword }) = binding.metadata.raw_bias {
                used.scratch_words[dword as usize] = bound.raw_bias;
            }
            if let Some(PcBindingLocation::MaterialRow { dword }) = binding.metadata.byte_length {
                used.scratch_words[dword as usize] = bound.byte_length;
            }
            if Self::material_pass_words(binding) {
                used.block_extras.push((block.binding, bound));
            }
        }

        let Some(span) = rec.live_list_record(pass, &used.scratch_words) else { return false };
        used.live_record = Some(span);
        used.active_live = true;
        std::mem::swap(&mut used.last_block_heads, &mut used.block_heads);
        used.last_block_stamps = Some(rec.stamps);
        used.block_needs = needs;
        true
    }

    pub(super) fn pack_direct(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, at: usize) -> Result<Packet, PackError> {
        rec.mat[HEADERS_SKIPPED] += pass.meta.plan.material_only_nonblock_count as u64;
        self.read_heads(&mut rec.heads, pass, true);
        let stride = crate::perf_flags::pc_material_verify_stride();
        if stride != 0 && let Some(used) = &rec.directs[at] {
            rec.admission.note_views(pass, used.shown_views(pass));
        }
        let packet = self.pack_from(rec, pass, MaterialFrom::Direct(at))?;
        #[cfg(test)]
        if let Some(used) = &rec.directs[at] {
            native::change_after_admission(pass, used.binding.views.iter().map(|shown| shown.index));
        }
        let draws = rec.mat[HITS];
        if rec.directs[at].as_ref().is_some_and(|used| used.binding.check_due(draws, stride)) {
            rec.mat[CHECKED] += 1;
            let verdict = self.verify_direct(rec, pass, at, &packet);
            rec.mat[MISMATCHES] += u64::from(verdict == Verdict::Mismatched);
            rec.mat[RACED] += u64::from(verdict == Verdict::Raced);
        }
        Ok(packet)
    }

    pub(super) fn pc_publish(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, wanted: Wanted) {
        let made = self.direct_binding(rec, pass, wanted.key);
        let book = pass.pc.book().direct();
        match made {
            Ok(binding) => {
                if book.publish(&Arc::new(binding), wanted.hash) {
                    rec.mat[PUBLISHES] += 1;
                } else {
                    Refusal::PublishRejected.count();
                }
            }
            Err(why) => {
                why.count();
                book.refuse(&Reading {
                    key: wanted.key,
                    layout_key: pass.meta.direct_layout_key,
                    link_hash: &pass.meta.link_hash,
                    routes: &pass.meta.routing_digest,
                    signs: &rec.signs,
                    blocks: &rec.block_words,
                });
            }
        }
    }

    fn material_pass_words(binding: &PcPassBinding) -> bool {
        let words = &binding.metadata;
        words.byte_length.is_some_and(|at| !matches!(at, PcBindingLocation::MaterialRow { .. })) || words.stride.is_some() || words.validity_word.is_some()
            || words.raw_bias.is_some_and(|at| !matches!(at, PcBindingLocation::MaterialRow { .. }))
    }

    fn direct_binding(&self, rec: &mut PcRecorder, pass: &Pass<'_>, key: MaterialKey) -> Result<DirectBinding, Refusal> {
        let stood = watch::changes();
        let (meta, plan) = (pass.meta, &pass.meta.plan);
        let row = rec.rows[rec.last_row].as_deref().filter(|row| row.key.material == Some(key)).ok_or(Refusal::NoRow)?;
        let (mut views, mut constants, mut watched, mut rebind) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut live_blocks = Vec::new();
        let mut shared_blocks = 0;
        for (at, &rank) in plan.material_ranks.iter().enumerate().filter(|(_, rank)| **rank != PcPackPlan::NO_READ) {
            let read = plan.binding_reads[at];
            let shown = row.record_rows[rank as usize];
            let listed = row.record_listed[rank as usize];
            let unsupported = || listed.map_or(Refusal::BadTagOrIndex, Refusal::Listed);
            let head = *rec.heads.get(read as usize).ok_or_else(unsupported)?;
            let binding = &meta.bindings[at];
            if shown.kind.is_uav() {
                return Err(unsupported());
            }
            let live = head.slot.is_some() || plan.material_blocks.contains(&read);
            if live {
                live_blocks.push(DirectLiveBlock { binding: at as u32, read, rank });
                if head.slot.is_some() || listed.is_some() || Self::material_pass_words(binding) {
                    continue;
                }
            }
            let entry = self.filled_entry(pass, read).ok_or_else(unsupported)?;
            let [tag, word, high] = crate::descriptor::read_filled_record::<3>(entry);
            let index = if tag == REFERENCE_TAG {
                if head.index() != Some(word) {
                    return Err(Refusal::BadTagOrIndex);
                }
                watched.push(Watched::record(word).ok_or(Refusal::WatchRecord)?);
                let named = Head::view(crate::descriptor::read_record(pass.pc.title_handle(word)));
                if named != head.record {
                    return Err(Refusal::NamedMismatch);
                }
                Some(word)
            } else {
                if !matches!(tag, 0 | VIEW_TAG) || head.index().is_some() {
                    return Err(Refusal::BadTagOrIndex);
                }
                if Head::view([tag, word, high, 0, 0]) != head.record {
                    return Err(Refusal::NamedMismatch);
                }
                None
            };
            let view = if head.record == 0 {
                None
            } else {
                Some(Self::direct_view(head, &mut watched)?)
            };
            if live && view.is_none() {
                constants.push(DirectBlock { read, rank, index, record: head.record, window: None });
                shared_blocks += 1;
                continue;
            }
            if let Some(View::Constant(va, bytes)) = &view
                && listed.is_none() && !Self::material_pass_words(binding)
            {
                let window = match (TitleCbv::new(*va, *bytes), shown.handle) {
                    (Some(block), Some(handle)) => {
                        let fed = crate::heapfeed::copy_holding(block.va(), u64::from(block.bytes())).ok_or(Refusal::DirectBlock)?;
                        let (at, bias) = IdentityHeap::window_at(fed.buffer_offset(block.va()));
                        if pass.pc.fed_window(at).map(|window| window.handle) != Some(handle)
                            || shown.byte_bias.is_some_and(|packed| packed != bias)
                        {
                            return Err(Refusal::HandleOrBias);
                        }
                        Some((block, handle, bias))
                    }
                    (None, None) => None,
                    _ => return Err(Refusal::DirectBlock),
                };
                constants.push(DirectBlock { read, rank, index, record: head.record, window });
                shared_blocks += usize::from(live);
                continue;
            }
            let (entry, generation) = head.words();
            let lives_by_reads = view.is_some() && crate::descriptor::lifetime(entry, generation) == Lifetime::Reads;
            if listed.is_some() || Self::material_pass_words(binding)
                || (view.is_some() && shown.handle.is_none())
            {
                if !live {
                    rebind.push(DirectRebind { binding: at as u32, read, rank, index, record: head.record, view, lives_by_reads });
                }
                continue;
            }
            let Some(index) = index else {
                if view.is_none() && shown.handle.is_none() && shown.byte_bias.unwrap_or(0) == 0 {
                    continue;
                }
                return Err(Refusal::HandleOrBias);
            };
            if let Some(view) = &view
                && !pass.host.shows_view(index, head.record, view)
            {
                return Err(Refusal::ViewShows);
            }
            let handle = view.as_ref().and_then(|_| pass.pc.pool().title_view(index, shown.kind).ok());
            let side_words = [pass.pc.shift(index), pass.pc.stride_word(index)];
            let bias = if view.is_some() { side_words[0] } else { 0 };
            if shown.handle != handle || shown.byte_bias.is_some_and(|shown| shown != bias) {
                return Err(Refusal::HandleOrBias);
            }
            let RecordRow { kind, byte_bias, .. } = shown;
            views.push(DirectView { read, rank, kind, index, record: head.record, view, lives_by_reads, byte_bias, side_words });
            shared_blocks += usize::from(live);
        }
        let record = if rebind.is_empty() && shared_blocks == live_blocks.len() {
            let at = (key, meta.link_hash);
            let matches = rec.versions.get(&at).and_then(|published| published.version.record.as_ref())
                .is_some_and(|record| same_rows(record, &row.record));
            if !matches {
                // Wave 2 can reuse a byte-identical list record without making this layout's current version.
                let why = if rec.versions.contains_key(&at) { Refusal::SameRows } else { Refusal::NoVersion };
                Self::pc_material(&mut rec.versions, pass, key, row).ok_or(why)?;
            }
            DirectRecord::Shared(Arc::clone(&rec.versions[&at].version))
        } else {
            let mut words = row.record.clone();
            for shown in &rebind {
                let binding = &meta.bindings[shown.binding as usize];
                if let PcBindingLocation::MaterialRow { dword } = binding.location {
                    words[dword as usize] = 0;
                }
                if let Some(PcBindingLocation::MaterialRow { dword }) = binding.metadata.raw_bias {
                    words[dword as usize] = 0;
                }
            }
            DirectRecord::Listed { words: words.into_boxed_slice(), rebind: rebind.into() }
        };
        if !watch::all_stand(&watched) {
            return Err(Refusal::WatchChanged);
        }
        Ok(DirectBinding {
            key,
            layout_key: meta.direct_layout_key,
            link_hash: meta.link_hash,
            routes: meta.routing_digest,
            signs: rec.signs.as_slice().into(),
            blocks: rec.block_words.as_slice().into(),
            record,
            views: views.into(),
            constants: constants.into(),
            live_blocks: live_blocks.into(),
            watched: watched.into(),
            stood: AtomicU64::new(stood),
            used: AtomicU32::new(0),
            verified_once: AtomicBool::new(false),
        })
    }

    fn direct_view(head: Head, watched: &mut Vec<Watched>) -> Result<View, Refusal> {
        let (entry, generation) = head.words();
        if let Lifetime::Entry(entry) = crate::descriptor::lifetime(entry, generation) {
            // Capture this before resolving. Once the entry ends, the second check cannot accept its former view.
            watched.push(Watched::view(entry).ok_or(Refusal::ViewWatch)?);
        }
        let view = head.resolve().ok_or(Refusal::ViewResolve)?;
        for resource in view.resources().into_iter().filter(|resource| *resource != 0) {
            watched.push(Watched::resource(resource).ok_or(Refusal::ViewWatch)?);
        }
        if let Some(address) = crate::descriptor::placed_texture_of(&view) {
            watched.push(Watched::placed(address).ok_or(Refusal::ViewWatch)?);
        }
        // Resolve resource/placed lifetimes against the watches taken after decoding the descriptor.
        if head.peek().as_ref() != Some(&view) {
            return Err(Refusal::WatchChanged);
        }
        Ok(view)
    }
}

#[test]
fn pc_direct_quiet_distinguishes_variants_even_if_their_hashes_match() {
    let mut quiet = Quiet::default();
    let key = MaterialKey::of(0x8490_0010).unwrap();
    let refused = Reading { key, layout_key: 7, link_hash: &[0; 32], routes: &[0; 32], signs: &[[1; 3]], blocks: &[] };
    let good = Reading { signs: &[[2; 3]], ..refused };
    quiet.start(7, &refused);
    for _ in 0..QUIET_DRAWS {
        assert!(!quiet.skips(7, &good));
        assert!(quiet.skips(7, &refused));
    }
    assert!(!quiet.skips(7, &refused));
}
