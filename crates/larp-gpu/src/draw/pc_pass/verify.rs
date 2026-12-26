use std::collections::BTreeMap;

use super::direct::{Copy, Used};
use super::*;
use crate::descriptor::host::{buffer_copy_made, buffer_range, is_texture_view, view_extent};
use crate::inlinecheck::RecordCopy;
use crate::pc_bindless::direct::{DirectBlock, DirectRecord, DirectView};
use crate::pc_bindless::placed::{AdmittedView, ViewChange};
use larp_shader_abi::emit::roots::USER_WINDOW_NIGHT;
use larp_shader_abi::emit::rr::{RR_GLASS_GATE_SLOT, RR_REFLECTION_GATE_SLOT, RR_WATER_GATE_SLOT};
use larp_shader_abi::emit::sites::sun_shadows_abi::{USER_SUN_RR, USER_SUN_SEED};

const LOGGED_MISMATCHES: u64 = 32;
const VIEW_MISSING: &str = "view_missing";
const EPOCH_STALE: &str = "view_epoch_stale";
const EPOCH_MOVED: &str = "view_epoch_moved";
const EPOCH_REPLACED: &str = "view_epoch_replaced";
const EPOCHS_RACED: [&str; 3] = [EPOCH_STALE, EPOCH_MOVED, EPOCH_REPLACED];
const VIEW_WITHDRAWN: &str = "view_withdrawn";
const WORDS_RACED: &str = "pass_words_raced";

static FIELDS: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

pub(super) fn fields() -> BTreeMap<&'static str, u64> {
    FIELDS.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    Clean,
    Raced,
    Mismatched,
}

pub(super) fn judged(found: Vec<Difference>, admission: &Admission, list: &HostList) -> (Verdict, Vec<Difference>) {
    if found.is_empty() {
        return (Verdict::Clean, found);
    }
    let mut fields = FIELDS.lock().unwrap_or_else(PoisonError::into_inner);
    for difference in &found {
        *fields.entry(difference.field).or_default() += 1;
    }
    drop(fields);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let moved: Vec<_> = found.iter().filter(|difference| difference.raced() || difference.field == VIEW_MISSING).collect();
    if !moved.is_empty() && LOGGED.fetch_add(1, Ordering::Relaxed) < LOGGED_MISMATCHES {
        tracing::info!(list = list.id(), admitted_after_submits = ?admission.submitted, checked_after_submits = ?crate::host::submit_point(),
            ?moved, "pc material verify: state moved between a draw's admission and its check");
    }
    let mismatched: Vec<_> = found.into_iter().filter(|difference| !difference.raced()).collect();
    (if mismatched.is_empty() { Verdict::Raced } else { Verdict::Mismatched }, mismatched)
}

pub(super) fn log_counts() {
    use crate::pc_bindless::emit::{Count, total};
    let stride = crate::perf_flags::pc_material_verify_stride();
    if stride == 0 {
        return;
    }
    let native_admitted: u64 = [Count::MeshAdmitted, Count::RasterAdmitted, Count::ComputeAdmitted].map(total).iter().sum();
    let (verify_checked, verify_mismatches) = (total(Count::VerifyChecked), total(Count::VerifyMismatches));
    let direct = super::direct::counts();
    let [direct_hits, direct_checked, direct_mismatches, direct_raced] =
        [super::direct::HITS, super::direct::CHECKED, super::direct::MISMATCHES, super::direct::RACED].map(|at| direct[at]);
    let verify_raced = total(Count::VerifyRaced);
    let mut fields = fields();
    let [epoch_stale, epoch_moved, epoch_replaced] = EPOCHS_RACED.map(|field| fields.remove(field).unwrap_or(0));
    let verify_epoch_raced = epoch_stale + epoch_moved + epoch_replaced;
    let verify_words_raced = fields.remove(WORDS_RACED).unwrap_or(0);
    let view_withdrawn = fields.remove(VIEW_WITHDRAWN).unwrap_or(0);
    tracing::info!(stride, native_admitted, verify_checked, verify_mismatches, verify_raced, direct_hits, direct_checked,
        direct_mismatches, direct_raced, verify_epoch_raced, epoch_stale, epoch_moved, epoch_replaced, view_withdrawn, verify_words_raced,
        mismatch_fields = ?fields, "pc bindless: material verify");
}

struct Noted {
    view: AdmittedView,
    published: bool,
}

#[derive(Default)]
pub(super) struct Admission {
    views: Vec<Noted>,
    submitted: [u64; 2],
    live: Option<LiveWords>,
}

impl Admission {
    #[cold]
    #[inline(never)]
    pub(super) fn note_views(&mut self, pass: &Pass<'_>, shown: impl Iterator<Item = (u32, u64, View)>) {
        self.views.clear();
        self.submitted = crate::host::submit_point();
        for (index, record, view) in shown {
            if self.noted(index, record).is_none() {
                let published = pass.pc.published().get(index, record).is_some();
                self.views.extend(pass.host.admitted_view(index, record, &view).map(|view| Noted { view, published }));
            }
        }
    }

    fn noted(&self, index: u32, record: u64) -> Option<&Noted> {
        self.views.iter().find(|noted| (noted.view.index, noted.view.record) == (index, record))
    }

    fn changes(&self, host: &HostHeap) -> impl Iterator<Item = Difference> {
        self.views.iter().filter_map(|noted| Self::change(host, &noted.view))
    }

    fn change(host: &HostHeap, view: &AdmittedView) -> Option<Difference> {
        let admitted = view.placed.map_or(0, |(_, stamp)| stamp.bits());
        let (field, direct, resolved) = match host.changed_since(view)? {
            ViewChange::Missing { shows } => (VIEW_MISSING, view.record, shows),
            ViewChange::StaleAtAdmission { now } => (EPOCH_STALE, admitted, now.bits()),
            ViewChange::Moved { now } => (EPOCH_MOVED, admitted, now.bits()),
            ViewChange::Replaced { now } => (EPOCH_REPLACED, admitted, now.bits()),
        };
        Some(Difference { field, at: view.index, direct, resolved })
    }

    fn moved(&self, host: &HostHeap, index: u32, record: u64) -> Option<Difference> {
        Self::change(host, &self.noted(index, record)?.view).filter(|change| change.field == EPOCH_MOVED)
    }

    fn withdrawn(&self, host: &HostHeap, index: u32, record: u64) -> Option<Difference> {
        let noted = self.noted(index, record).filter(|noted| noted.published)?;
        let withdrawn = Difference { field: VIEW_WITHDRAWN, at: index, direct: record, resolved: 0 };
        Some(Self::change(host, &noted.view).unwrap_or(withdrawn))
    }
}

#[derive(Clone, Copy)]
pub(super) struct LiveWords {
    sun_seed: u32,
    sun_rr: u32,
    reflection_rr: u32,
    window_night: u32,
}

impl LiveWords {
    pub(super) fn now(sun_seed: u32) -> Self {
        let gate = |slot| crate::rr_sun::word(USER_SUN_RR, slot, None, 0).unwrap_or(0);
        Self {
            sun_seed,
            sun_rr: gate(0),
            reflection_rr: gate(RR_REFLECTION_GATE_SLOT),
            window_night: crate::WINDOW_NIGHT.load(Ordering::Relaxed),
        }
    }

    pub(super) fn word(self, kind: u32, slot: u8) -> Option<u32> {
        match (kind, slot) {
            (USER_SUN_RR, RR_GLASS_GATE_SLOT | RR_WATER_GATE_SLOT) => None,
            (USER_SUN_RR, RR_REFLECTION_GATE_SLOT) => Some(self.reflection_rr),
            (USER_SUN_RR, _) => Some(self.sun_rr),
            (USER_SUN_SEED, _) => Some(self.sun_seed),
            (USER_WINDOW_NIGHT, _) => Some(self.window_night),
            _ => None,
        }
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct Difference {
    pub(super) field: &'static str,
    at: u32,
    direct: u64,
    resolved: u64,
}

impl Difference {
    fn raced(&self) -> bool {
        matches!(self.field, WORDS_RACED | VIEW_WITHDRAWN) || self.of_epochs()
    }

    fn of_epochs(&self) -> bool {
        EPOCHS_RACED.contains(&self.field)
    }

    pub(super) fn undeclared(index: u32) -> Self {
        Self { field: "use_declared", at: index, direct: 0, resolved: 1 }
    }
}

impl std::fmt::Debug for Difference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { field, at, direct, resolved } = self;
        if self.of_epochs() {
            let [admitted, now] = [direct, resolved].map(|stamp| (stamp >> 32, *stamp as u32));
            return write!(f, "{field} {{ descriptor: {at}, admitted (epoch, cell): {admitted:?}, now: {now:?} }}");
        }
        if matches!(*field, VIEW_MISSING | VIEW_WITHDRAWN) {
            return write!(f, "{field} {{ descriptor: {at}, admitted record: {direct:#x}, now: {resolved:#x} }}");
        }
        f.debug_struct("Difference").field("field", field).field("at", at).field("direct", direct).field("resolved", resolved).finish()
    }
}

#[derive(Default)]
struct Differences(Vec<Difference>);

impl Differences {
    fn check(&mut self, field: &'static str, at: u32, direct: impl Into<u64>, resolved: impl Into<u64>) {
        let (direct, resolved) = (direct.into(), resolved.into());
        if direct != resolved {
            self.0.push(Difference { field, at, direct, resolved });
        }
    }

    fn note_move(&mut self, moved: Difference) {
        let admitted = |change: &Difference| (change.field, change.at, change.direct);
        if !self.0.iter().any(|noted| admitted(noted) == admitted(&moved)) {
            self.0.push(moved);
        }
    }

    fn holds(&mut self, field: &'static str, at: u32, held: bool) {
        self.check(field, at, held, true);
    }

    fn words(&mut self, field: &'static str, direct: &[u32], resolved: &[u32]) {
        self.check(field, u32::MAX, direct.len() as u64, resolved.len() as u64);
        for (at, (&direct, &resolved)) in direct.iter().zip(resolved).enumerate() {
            self.check(field, at as u32, direct, resolved);
        }
    }
}

pub(super) fn names_its_texture(view: &View) -> bool {
    is_texture_view(view)
        && !crate::descriptor::stage::of_nothing(view)
        && !crate::texevents::takes(view)
        && crate::bvh::structure_view(view).is_none()
}

fn handle_bits(handle: Option<PcViewHandle>) -> u64 {
    handle.map_or(0, |handle| crate::host::FastHash::default().hash_one(handle) | 1)
}

fn as_emitted<T: std::marker::Copy>(found: impl IntoIterator<Item = T>, is_emitted: impl Fn(T) -> bool) -> Option<T> {
    let mut first = None;
    for one in found {
        if is_emitted(one) {
            return Some(one);
        }
        first = first.or(Some(one));
    }
    first
}

fn built_block(list: &HostList, gpu: u64) -> Option<Vec<u32>> {
    list.with_inline_check(|check| check.records.iter().rev().find(|built| built.gpu == gpu).map(|built| built.block.clone()))
}

struct Check<'a> {
    state: &'a State,
    rec: &'a PcRecorder,
    pass: &'a Pass<'a>,
    packet: &'a Packet,
    native: bool,
    retained: Option<&'a dyn Fn(u64, u64, u64, u32) -> bool>,
    block: Vec<u32>,
    heads: Vec<Head>,
    shown: std::cell::Cell<Shown>,
}

#[derive(Clone, Copy, Default)]
struct Shown {
    raw_bias: u32,
    fixed: bool,
}

impl State {
    #[cold]
    #[inline(never)]
    pub(super) fn pc_noted_pass_words(&self, rec: &mut PcRecorder, pass: &Pass<'_>) {
        rec.admission.live = Some(LiveWords::now(self.sun_seed));
        self.pc_admitted_pass_words(&mut rec.words, pass, &rec.admission);
    }

    fn pc_admitted_pass_words(&self, words: &mut Vec<u32>, pass: &Pass<'_>, admission: &Admission) {
        self.pc_pass_words(words, pass);
        let Some(live) = admission.live else { return };
        for &PcPassCbvWordDesc { index, slot, root_kind, .. } in &pass.meta.pass_cbv_words {
            if let PcPassCbvWordKind::Other(kind) = root_kind && let Some(word) = live.word(kind, slot) {
                words[index as usize] = word;
            }
        }
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn resolved_again(
        &self, rec: &PcRecorder, pass: &Pass<'_>, packet: &Packet, (source, kind): (PcBindingSourceDesc, ViewKind),
        binding: &PcPassBinding, emitted: u32,
    ) -> Option<Bound> {
        let check = Check { state: self, rec, pass, packet, native: false, retained: None, block: Vec::new(), heads: Vec::new(), shown: Default::default() };
        check.loose(source, kind, binding, emitted, 0)
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn slot_again(
        &self, rec: &PcRecorder, pass: &Pass<'_>, packet: &Packet, (slot, kind): (Slot, ViewKind), binding: &PcPassBinding, emitted: u32,
    ) -> Option<Bound> {
        Check { state: self, rec, pass, packet, native: false, retained: None, block: Vec::new(), heads: Vec::new(), shown: Default::default() }.slot(slot, kind, binding, emitted, RawReadPolicy::default())
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn packed_entry_again(&self, rec: &PcRecorder, pass: &Pass<'_>, at: usize) -> (u32, Option<Bound>) {
        let row = rec.rows[rec.last_row].as_ref().unwrap();
        let packet = Packet { inline: row.inline, banks: row.banks, pass_block: row.pass_block, material_va: 0, layer: 0, static_slice: 0 };
        let check = Check { state: self, rec, pass, packet: &packet, native: false, retained: None, block: row.block.clone(), heads: Vec::new(), shown: Default::default() };
        let binding = &pass.meta.bindings[at];
        let kind = pass.meta.routes[at].1.unwrap();
        let head = rec.heads[pass.meta.plan.binding_reads[at] as usize];
        let emitted = check.emitted(binding.location);
        (emitted, check.entry(head, kind, binding, emitted, pass.meta.raw_read_policy(at)))
    }

    pub(super) fn direct_differences(
        &self, rec: &PcRecorder, pass: &Pass<'_>, used: &Used, packet: &Packet,
    ) -> Vec<Difference> {
        let mut heads = Vec::new();
        self.read_heads(&mut heads, pass, false);
        let block = rec.pass_rows.sent_at(packet.pass_block).or_else(|| built_block(pass.list, packet.pass_block)).unwrap_or_default();
        Check { state: self, rec, pass, packet, native: false, retained: None, block, heads, shown: Default::default() }.differences(used).0
    }

    pub(super) fn static_differences(
        &self, pass: &Pass<'_>, plan: &crate::pipeline::pc_root::PcStaticTablePlan,
        captured: Option<&[super::native::StaticSource; larp_shader_abi::pc::PC_STATIC_VIEW_COUNT]>,
        raw: impl Fn(usize) -> [u32; 3],
    ) -> Vec<Difference> {
        use crate::pc_bindless::emit::Fact;
        let mut differences = Differences::default();
        let Some(captured) = captured else {
            differences.holds("static_table_held", 0, false);
            return differences.0;
        };
        let mut heads = Vec::new();
        self.read_heads(&mut heads, pass, false);
        for (nth, source) in plan.slots.iter().enumerate() {
            let mut resolved = super::native::StaticSource::default();
            if let Some((at, kind)) = *source {
                let head = heads[pass.meta.plan.binding_reads[at] as usize];
                if kind == ViewKind::RawBuffer {
                    let raw = super::native::StaticTable::raw_source(pass, head, raw(at));
                    differences.holds("static_raw_source", nth as u32, raw.is_some());
                    resolved = raw.unwrap_or_default();
                } else if let Some(index) = head.index()
                    && let Some((fact, generation)) = pass.pc.published().versioned(index, head.record)
                    && !fact.has(Fact::NULL | Fact::ENDED)
                {
                    resolved = super::native::StaticSource { index, record: head.record, generation };
                }
            }
            let emitted = captured[nth];
            differences.check("static_table_index", nth as u32, emitted.index, resolved.index);
            differences.check("static_table_record", nth as u32, emitted.record, resolved.record);
            differences.check("static_table_generation", nth as u32, emitted.generation, resolved.generation);
        }
        differences.0
    }

    pub(super) fn producer_differences(
        &self, rec: &PcRecorder, pass: &Pass<'_>, packet: &Packet, heads: &[Head], block: &[u32],
    ) -> Vec<Difference> {
        Check { state: self, rec, pass, packet, native: true, retained: None, heads: heads.to_vec(), block: block.to_vec(),
            shown: Default::default() }.native().0
    }

    pub(super) fn native_differences(
        &self, rec: &PcRecorder, pass: &Pass<'_>, packet: &Packet, retained: &dyn Fn(u64, u64, u64, u32) -> bool,
    ) -> Vec<Difference> {
        let mut heads = Vec::new();
        self.read_heads(&mut heads, pass, false);
        let mut check = Check { state: self, rec, pass, packet, native: true, retained: Some(retained), block: Vec::new(), heads, shown: Default::default() };
        check.block = check.emitted_words(packet.pass_block, pass.meta.pass_block_rows as usize * 4)
            .or_else(|| built_block(pass.list, packet.pass_block)).unwrap_or_default();
        check.native().0
    }

    pub(super) fn verify_direct(&self, rec: &PcRecorder, pass: &Pass<'_>, at: usize, packet: &Packet) -> Verdict {
        let Some(used) = rec.directs[at].as_ref() else { return Verdict::Mismatched };
        let (verdict, differences) = judged(self.direct_differences(rec, pass, used, packet), &rec.admission, pass.list);
        if verdict != Verdict::Mismatched {
            return verdict;
        }
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < LOGGED_MISMATCHES {
            let (key, link) = (used.binding.key, used.binding.link_hash);
            let link = u32::from_le_bytes([link[0], link[1], link[2], link[3]]);
            tracing::warn!(?key, link = format_args!("{link:#x}"), material_va = packet.material_va,
                ?differences, "pc material verify: a direct draw differs from its resolved one");
        }
        verdict
    }
}

impl Check<'_> {
    fn since_admission(&self) -> Differences {
        let differences = Differences(self.rec.admission.changes(self.pass.host).collect());
        #[cfg(test)]
        super::native::change_during_check(self.pass);
        differences
    }

    fn differences(&self, used: &Used) -> Differences {
        let mut differences = self.since_admission();
        let row = self.resolved_row(used, &mut differences);
        self.packet(used, &row, &mut differences);
        self.record(used, &row, &mut differences);
        for shown in &used.binding.views {
            let head = self.heads[shown.read as usize];
            if !used.active_live || !self.pass.meta.plan.material_blocks.contains(&shown.read)
                || (head.record, head.index()) == (shown.record, Some(shown.index))
            {
                self.view(shown, &row, &mut differences);
            }
        }
        for shown in &used.binding.constants {
            if !used.active_live || !self.pass.meta.plan.material_blocks.contains(&shown.read) {
                self.constant_block(shown, &row, &mut differences);
            }
        }
        if used.active_live {
            for block in &used.binding.live_blocks {
                let head = self.heads[block.read as usize];
                if let Some(View::Constant(va, bytes)) = head.peek() {
                    if let Some(block_at) = TitleCbv::new(va, bytes)
                        && let Some(fed) = self.fed(block_at)
                    {
                        differences.holds("constant_held", block.rank, self.fed_held(fed, va, u64::from(block_at.bytes())));
                    }
                } else if let Some(slot) = head.slot
                    && let bytes = u64::from(slot.length().max(slot.bytes))
                    && let Some(fed) = Self::fed_at(slot.address, bytes)
                {
                    differences.holds("slot_held", block.rank, self.fed_held(fed, slot.address, bytes));
                }
            }
        }
        if let DirectRecord::Listed { rebind, .. } = &used.binding.record {
            for shown in rebind.iter() {
                if used.active_live && self.pass.meta.plan.material_blocks.contains(&shown.read) {
                    continue;
                }
                let head = self.heads[shown.read as usize];
                differences.check("rebound_index", shown.rank, shown.index.unwrap_or(u32::MAX), head.index().unwrap_or(u32::MAX));
                differences.check("rebound_record", shown.rank, shown.record, head.record);
                let decoded = (head.record != 0).then(|| head.peek()).flatten();
                differences.holds("rebound_view", shown.rank, shown.view == decoded);
            }
        }
        differences
    }

    fn emitted_words(&self, gpu: u64, len: usize) -> Option<Vec<u32>> {
        let records = self.pass.pc.records();
        let dword = records.dword_of(gpu)?;
        let held = self.pass.list.holds(|room: &Arc<RecordRoom>| room.contains(dword, len as u32));
        held.then(|| records.live_words_at(dword, len).into_vec())
    }

    fn native_window(
        &self, (address, bytes, stride): (u64, u64, u32), is_uav: bool, binding: &PcPassBinding, alias_policy: Option<RawReadPolicy>,
    ) -> Option<Bound> {
        let fed = Self::fed_at(address, 1)?;
        let offset = fed.buffer_offset(address);
        let (at, raw_bias) = IdentityHeap::window_at(offset);
        let window = if is_uav { self.pass.pc.store_window(at) } else { self.pass.pc.fed_window(at) }?;
        let left = window.bytes - u64::from(raw_bias);
        let bytes = raw_bytes(bytes, offset, fed.resource_width());
        let placed = raw_bias.is_multiple_of(4) && (raw_bias == 0 || binding.metadata.raw_bias.is_some());
        let bytes = if let Some(policy) = alias_policy {
            let checked = !is_uav && binding.metadata.byte_length.is_some();
            if binding.metadata.raw_bias.is_none() || bytes == 0 || policy.zero_tail || bytes < policy.min()
                || u64::from(bytes) > left || !checked && u64::from(bytes) != left
                || is_uav && raw_bias > STORE_BIAS_MAX
            {
                return None;
            }
            bytes
        } else {
            bytes.min(left as u32)
        };
        placed.then(|| Bound::pooled(window.handle, raw_bias, bytes, stride))
    }

    fn native_page(&self, (address, bytes): (u64, u32), room: u32, emitted: u64) -> bool {
        let Some(words) = self.emitted_words(emitted, room.div_ceil(4) as usize) else { return false };
        let copied = bytes.min(room) as usize;
        let from = crate::pieces::readable(address, copied as u64, crate::pieces::Reader::Constants);
        let title = unsafe { std::slice::from_raw_parts(from as *const u8, copied) };
        let sent = words.iter().flat_map(|word| word.to_le_bytes());
        let wanted = title.iter().copied().chain(std::iter::repeat(0));
        emitted.is_multiple_of(256) && sent.zip(wanted).all(|(sent, wanted)| sent == wanted)
    }

    fn native_place(
        &self, copy: &Shadow, (address, bytes, stride): (u64, u64, u32), stores: bool, binding: &PcPassBinding,
    ) -> Option<Bound> {
        let place = self.pass.pc.raw_place(copy, address, stores)?;
        let bytes = raw_bytes(bytes, copy.buffer_offset(address), copy.resource_width());
        let placed = place.raw_bias == 0 || binding.metadata.raw_bias.is_some();
        (placed && u64::from(bytes) <= place.left).then(|| Bound::pooled(place.handle, place.raw_bias, bytes, stride))
    }

    fn native_copied(&self, address: u64, bytes: u32, room: u32, emitted: u32) -> Option<Bound> {
        let Shown { raw_bias, .. } = self.shown.get();
        let gpu = self.pass.pc.material_va(0) + u64::from(raw_bias);
        let (window, _) = self.pass.pc.records_place(gpu).filter(|(window, _)| window.handle.index() == emitted)?;
        self.native_page((address, bytes), room, gpu).then(|| Bound::pooled(window.handle, raw_bias, bytes, 1))
    }

    fn native_constants(&self, block: TitleCbv, binding: &PcPassBinding, emitted: u32, policy: RawReadPolicy) -> Option<Bound> {
        let min = policy.min();
        let room = if self.shown.get().fixed { min } else { block.view_bytes().max(min) };
        let room = if policy.zero_tail { room.max(block.bytes() + 16) } else { room };
        self.native_copied(block.va(), block.bytes(), room, emitted).or_else(|| {
            let (va, bytes) = (block.va(), u64::from(block.for_bank(policy.zero_tail).bytes()));
            let copy = crate::shadow::peek_existing(va, bytes)?;
            if policy.zero_tail {
                if bytes < u64::from(min) || binding.metadata.raw_bias.is_none() {
                    return None;
                }
                return self.exact_raw(&copy, (va, bytes, 1), emitted);
            }
            let bound = self.native_place(&copy, (va, bytes, 1), false, binding)?;
            Some(Bound { byte_length: block.bytes(), ..bound })
        })
    }

    fn native(&self) -> Differences {
        let (pass, packet) = (self.pass, self.packet);
        let len = material_dwords(pass.meta);
        let zero = pass.pc.material_va(0);
        let alignment = crate::pc_bindless::emit::CBV_DWORDS as usize;
        let live = (len != 0 && packet.material_va != zero && packet.material_va.is_multiple_of((4 * alignment) as u64))
            .then(|| self.emitted_words(packet.material_va, len.next_multiple_of(alignment)))
            .flatten();
        let mut differences = self.since_admission();
        let row = self.resolved_row_from(live.as_deref(), &mut differences);
        let mut inline = row.inline;
        inline[PC_INLINE_QUAD_MASK_DWORD as usize] = self.state.quad_bits;
        differences.words("inline", &packet.inline, &inline);
        differences.words("pass_block", &self.block, &row.block);
        if !self.state.scratch.mesh_deferred {
            differences.holds("pass_block_address", 0, row.block.is_empty() == (packet.pass_block == 0));
        }
        self.banks(&mut differences);
        if pass.meta.uses_hdr_layer_cbv {
            let words = crate::tonemap::constants();
            differences.words("hdr_layer", &self.emitted_words(packet.layer, words.len()).unwrap_or_default(), &words);
        } else {
            differences.check("hdr_layer", 0, packet.layer, 0u64);
        }
        differences.holds("material_address", 0, live.is_some() || len == 0 && packet.material_va == zero);
        if let Some(live) = &live {
            differences.words("record", &live[..len], &row.record);
            differences.holds("record_padding", 0, live[len..].iter().all(|&word| word == 0));
        }
        for (at, head) in self.heads.iter().enumerate() {
            let Some(index) = head.index() else { continue };
            let Some(view) = head.peek().filter(names_its_texture) else { continue };
            let settled = pass.pc.published().get(index, head.record).is_some();
            if !settled && let Some(withdrawn) = self.rec.admission.withdrawn(pass.host, index, head.record) {
                differences.note_move(withdrawn);
            }
            let mirrored = !settled || self.mirrored(index, head.record, &view, &mut differences);
            differences.holds("view_mirrored", at as u32, mirrored);
            let texture = pass.host.kept_by(index);
            differences.holds("texture_held", at as u32, texture.is_none_or(|texture| pass.list.names(&texture)));
        }
        differences
    }

    fn resolved_row(&self, used: &Used, differences: &mut Differences) -> Row {
        self.resolved_row_from(used.record_words(self.rec), differences)
    }

    fn resolved_row_from(&self, record: Option<&[u32]>, differences: &mut Differences) -> Row {
        let meta = self.pass.meta;
        let mut row = Row::default();
        row.renew(RowKey::default(), meta);
        self.state.pc_title_row(meta, &mut row.block);
        self.inline_cbvs(&mut row.block, differences);
        for (at, (binding, &(source, kind))) in meta.bindings.iter().zip(&meta.routes).enumerate() {
            let word = |location| match location {
                PcBindingLocation::MaterialRow { dword } => {
                    record.and_then(|words| words.get(dword as usize)).copied().unwrap_or(0)
                }
                location => self.emitted(location),
            };
            let emitted = word(binding.location);
            self.shown.set(Shown { raw_bias: binding.metadata.raw_bias.map_or(0, word), fixed: meta.plan.raw_cbv_fixed[at] });
            let head = self.heads.get(meta.plan.binding_reads[at] as usize);
            let policy = meta.raw_read_policy(at);
            let found = kind.and_then(|kind| {
                let bound = match head {
                    Some(&head) => self.entry(head, kind, binding, emitted, policy),
                    None => self.loose(source, kind, binding, emitted, policy.min()),
                };
                bound.map(|bound| (kind, bound))
            });
            differences.holds("resolved", at as u32, found.is_some());
            let Some((kind, bound)) = found else { continue };
            row.put(binding, &bound, true);
            let rank = meta.plan.material_ranks[at];
            if rank != PcPackPlan::NO_READ {
                row.put_material(rank, kind, binding, &bound);
            }
        }
        row
    }

    fn inline_cbvs(&self, block: &mut [u32], differences: &mut Differences) {
        let (meta, list) = (self.pass.meta, self.pass.list);
        let mut wanted = Vec::new();
        for span in &meta.inline_cbvs {
            let named = |read: &crate::pipeline::pc_root::PcTableRead| {
                (read.table_slot, read.entry) == (span.table_slot, u32::from(span.entry_idx))
            };
            let head = meta.plan.reads.iter().position(named).and_then(|at| self.heads.get(at));
            differences.holds("inline_read", u32::from(span.dst_row), head.is_some());
            let Some(View::Constant(va, bytes)) = head.and_then(|head| head.peek()) else { continue };
            if TitleCbv::new(va, bytes).is_none() {
                continue;
            }
            let (from, to) = (u64::from(span.src_row) * 16, usize::from(span.dst_row) * 4);
            let len = u64::from(bytes).saturating_sub(from).min(u64::from(span.rows) * 16);
            if crate::heapfeed::cpu_constants(va, u64::from(bytes)) {
                for byte in 0..len {
                    let value = unsafe { ((va + from + byte) as *const u8).read_volatile() };
                    block[to + byte as usize / 4] |= u32::from(value) << (8 * (byte % 4));
                }
            } else if len != 0 {
                let copy = Self::fed_at(va, u64::from(bytes)).cloned()
                    .or_else(|| crate::shadow::peek_existing(va, u64::from(bytes)));
                wanted.push((copy, RecordCopy { source: None, address: va + from, at: 4 * to as u32, len: len as u32 }));
            }
        }
        let built = list.with_inline_check(|check| {
            check.records.iter().rev().find(|built| built.gpu == self.packet.pass_block).map(|built| built.copies.clone())
        }).unwrap_or_default();
        differences.check("inline_copies", 0, built.len() as u64, wanted.len() as u64);
        for (nth, (built, (copy, wanted))) in built.iter().zip(&wanted).enumerate() {
            let place = copy.as_ref().map(|copy| (copy.buffer.as_raw() as usize, copy.buffer_offset(wanted.address)));
            let late = built.source.is_none() && copy.as_ref().is_none_or(|copy| !copy.fed());
            differences.holds("inline_source", nth as u32, built.source == place || late);
            differences.holds("inline_span", nth as u32, RecordCopy { source: None, ..*built } == *wanted);
        }
    }

    fn emitted(&self, at: PcBindingLocation) -> u32 {
        match at {
            PcBindingLocation::InlineRoot { dword } => self.packet.inline[usize::from(dword)],
            PcBindingLocation::PassIdBlock(at) => self.block.get(at.index as usize).copied().unwrap_or(0),
            PcBindingLocation::MaterialRow { .. } => 0,
        }
    }

    fn entry(&self, head: Head, kind: ViewKind, binding: &PcPassBinding, emitted: u32, policy: RawReadPolicy) -> Option<Bound> {
        let (rec, pass) = (self.rec, self.pass);
        if let Some(slot) = head.slot {
            if State::pc_slot_size(slot).is_some_and(|(bytes, _)| !slot.proven(bytes)) {
                return Some(pass.null(kind));
            }
            return self.slot(slot, kind, binding, emitted, policy).or_else(|| {
                if self.native && kind == ViewKind::RawBuffer
                    && let Some((bytes, stride)) = State::pc_slot_size(slot)
                {
                    if slot.is_constant() {
                        return self.constants(TitleCbv::new(slot.address, slot.bytes)?, binding, emitted, policy);
                    }
                    if policy.zero_tail || bytes < policy.srv_min {
                        let bytes = u64::from(bytes);
                        let copy = Self::fed_at(slot.address, bytes)?;
                        return self.exact_raw(copy, (slot.address, bytes, stride), emitted);
                    }
                }
                self.entry(self.viewed(slot, kind, emitted), kind, binding, emitted, policy)
            });
        }
        let Some(view) = Some(head).filter(|head| head.record != 0).and_then(Head::peek) else {
            return Some(pass.null(kind));
        };
        if self.native && kind == ViewKind::RawBuffer && policy.zero_tail
            && let Some(bound) = self.published_exact_raw(head, &view, binding, emitted)
        {
            return Some(bound);
        }
        if let View::Constant(va, bytes) = view {
            return match TitleCbv::new(va, bytes) {
                Some(block) => self.constants(block, binding, emitted, policy),
                None => Some(pass.null(kind)),
            };
        }
        let copy = buffer_copy_made(&view);
        let halves = binding.key.shape == PcResourceShape::BufferTyped && binding.key.comp_type == PcComponentType::U32;
        let twin = if halves { crate::halves::twin(&view) } else { None };
        let shown = twin.as_ref().unwrap_or(&view);
        if kind == ViewKind::RawBuffer
            && !policy.zero_tail
            && binding.key.shape != PcResourceShape::BufferTyped
            && binding.metadata.raw_bias.is_some() && binding.metadata.byte_length.is_some()
            && let Some((address, size)) = buffer_range(shown)
            && let Ok(bytes) = u32::try_from(size)
            && bytes >= policy.min()
            && let Some(fed) = Self::fed_at(address, size)
        {
            let (slot, bias) = IdentityHeap::window_at(fed.buffer_offset(address));
            if let Some(window) = pass.pc.fed_window(slot)
                && bytes != 0 && bias.is_multiple_of(4)
                && u64::from(bias) + size <= window.bytes
            {
                let stride = view_extent(shown)[1];
                return (window.handle.index() == emitted).then(|| Bound::pooled(window.handle, bias, bytes, stride));
            }
        }
        if self.native && head.index().is_none() {
            let (copy, address, bytes) = copy.as_ref()?;
            let stride = typed_buffer_stride(shown).unwrap_or(view_extent(shown)[1]);
            if policy.zero_tail || *bytes < u64::from(policy.srv_min) {
                return self.exact_raw(copy, (*address, *bytes, stride), emitted);
            }
            return self.native_place(copy, (*address, *bytes, stride), kind.is_uav(), binding);
        }
        if matches!(kind, ViewKind::RawBuffer | ViewKind::UavRawBuffer)
            && let Some(stride) = typed_buffer_stride(shown)
        {
            return self.raw_alias(copy.as_ref(), stride, kind, binding, emitted, policy);
        }
        let mirrored = |index: u32| {
            let elsewhere = copy.as_ref().filter(|(copy, ..)| !copy.has_grids());
            twin.is_none()
                && (!view.is_buffer() || pass.host.shows_record(index, head.record))
                && elsewhere.is_none_or(|(copy, ..)| pass.host.shows(index, &copy.buffer) != Some(false))
        };
        if let Some(index) = head.index().filter(|&index| mirrored(index)) {
            let handle = pass.pc.pool().title_view(index, kind).ok()?;
            let [raw_bias, byte_length, stride] = if view.is_buffer() {
                let [bytes, stride] = view_extent(&view);
                [pass.pc.shift(index), bytes, stride]
            } else {
                [0; 3]
            };
            return Some(Bound::pooled(handle, raw_bias, byte_length, stride));
        }
        let seen = rec.seen.get(&(head.index().map_or(head.record, u64::from), kind as u8))?;
        let buffer = copy.as_ref().map_or(0, |(copy, ..)| copy.buffer.as_raw() as usize);
        let [byte_length, stride] = view_extent(shown);
        let stands = (seen.record, seen.stamps.views, seen.buffer) == (head.record, rec.stamps.views, buffer);
        (stands && seen.matches_footprint(policy)).then_some(Bound { byte_length, stride, ..seen.bound })
    }

    fn viewed(&self, slot: Slot, kind: ViewKind, emitted: u32) -> Head {
        let view = slot.view();
        self.rec.seen.iter()
            .filter(|((_, by), seen)| *by == kind as u8 && seen.bound.id == emitted)
            .map(|(_, seen)| Head { record: seen.record, ..Head::default() })
            .find(|head| head.peek().as_ref() == Some(&view))
            .unwrap_or_else(|| Head::of_slot(slot).viewed())
    }

    fn slot(&self, slot: Slot, kind: ViewKind, binding: &PcPassBinding, emitted: u32, policy: RawReadPolicy) -> Option<Bound> {
        let view = slot.view();
        let (address, bytes, stride) = match view {
            View::Constant(va, bytes) => match TitleCbv::new(va, bytes) {
                Some(block) => (va, block.bytes(), 1),
                None => return Some(self.pass.null(kind)),
            },
            _ => {
                let [bytes, stride] = view_extent(&view);
                (buffer_range(&view)?.0, bytes, stride)
            }
        };
        if bytes < policy.min() {
            return None;
        }
        let tail = if policy.zero_tail {
            if !slot.owns_zero_tail() { return None; }
            16
        } else { 0 };
        let fed = Self::fed_at(address, u64::from(bytes.max(slot.bytes)) + tail)?;
        let (at, raw_bias) = IdentityHeap::window_at(fed.buffer_offset(address));
        let [step, most] = SLOT_WINDOWS;
        let shown = most.min(fed.resource_width() - at as u64 * step) & !3;
        let end = u64::from(raw_bias) + u64::from(bytes);
        let windowed = binding.metadata.raw_bias.is_some()
            && kind == ViewKind::RawBuffer
            && binding.key.shape != PcResourceShape::BufferTyped
            && binding.metadata.byte_length.is_some()
            && end + tail <= shown
            && raw_bias.is_multiple_of(4)
            && bytes != 0;
        if !windowed {
            return None;
        }
        let handle = self.pass.pc.fed_window(at).map(|window| window.handle).filter(|handle| handle.index() == emitted)?;
        Some(Bound::pooled(handle, raw_bias, bytes, stride))
    }

    fn raw_alias(
        &self, copy: Option<&(Arc<Shadow>, u64, u64)>, stride: u32, kind: ViewKind, binding: &PcPassBinding, emitted: u32, policy: RawReadPolicy,
    ) -> Option<Bound> {
        let null = Some(self.pass.null(kind));
        let Some(&(ref copy, address, bytes)) = copy else { return null };
        if self.native {
            if copy.fed() && let Some(window) = self.native_window((address, bytes, stride), kind.is_uav(), binding, Some(policy)) {
                return Some(window);
            }
            if policy.zero_tail && kind == ViewKind::RawBuffer {
                return self.exact_raw(copy, (address, bytes, stride), emitted);
            }
            let siblings = self.pass.pc.raw_siblings(copy, address, bytes);
            if !siblings.known() {
                if kind == ViewKind::RawBuffer {
                    return self.exact_raw(copy, (address, bytes, stride), emitted);
                }
                let place = (&copy.buffer, copy.buffer_offset(address), copy.resource_width());
                let raw = self.raw((address, bytes | TYPED_VIEW, kind.is_uav()), place, bytes, emitted)?;
                return Some(Bound { stride, ..raw });
            }
            let Some((id, raw_bias)) = siblings.at(kind.is_uav()) else { return Some(self.pass.null(kind)) };
            let byte_length = bytes as u32 & !3;
            return Some(Bound { id, raw_bias, byte_length, stride, valid: true, ..self.pass.null(kind) });
        }
        let (width, flags) = copy.host_shape();
        let offset = copy.buffer_offset(address);
        let unwritable = kind.is_uav() && !flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if !offset.is_multiple_of(4) || offset + 4 > width || bytes < 4 || unwritable {
            return null;
        }
        let raw = self.raw((address, bytes | TYPED_VIEW, kind.is_uav()), (&copy.buffer, offset, width), bytes, emitted)?;
        Some(Bound { stride, ..raw })
    }

    fn published_exact_raw(&self, head: Head, view: &View, binding: &PcPassBinding, emitted: u32) -> Option<Bound> {
        let (address, bytes) = crate::descriptor::host::readable_view_range(view, 0)?;
        let len = u64::from(bytes);
        let exact = head.exact_raw(self.pass.pc).or_else(|| {
            if let Some(raw) = head.carried_raw() {
                return self.retained.is_some_and(|held| held(raw.owner, address, len, raw.id)).then_some(raw);
            }
            let fact = self.pass.pc.published().get(head.index()?, head.record)?;
            if fact.address != address || fact.byte_length != bytes {
                return None;
            }
            let (id, bias) = fact.raw.at(false)?;
            Some(ExactRaw { id, bias, owner: fact.owner })
        })?;
        if emitted != exact.id {
            return None;
        }
        let copy = Self::fed_at(address, len).cloned().or_else(|| crate::shadow::peek_existing(address, len))?;
        let offset = copy.offset_in(address)?;
        if !exact.matches_owner(copy.id()) || !offset.is_multiple_of(4) || u64::from(exact.bias) != offset % 16
            || exact.bias != 0 && binding.metadata.raw_bias.is_none()
            || offset.checked_add(len & !3)? > copy.resource_width() || len > copy.left(address)
        {
            return None;
        }
        let stride = if matches!(view, View::Constant(..)) { 1 } else {
            typed_buffer_stride(view).unwrap_or(view_extent(view)[1])
        };
        Some(Bound { id: exact.id, raw_bias: exact.bias, byte_length: bytes & !3, stride,
            valid: true, ..self.pass.null(ViewKind::RawBuffer) })
    }

    fn exact_raw(&self, copy: &Shadow, (address, bytes, stride): (u64, u64, u32), emitted: u32) -> Option<Bound> {
        let offset = copy.buffer_offset(address);
        let width = copy.resource_width();
        if !offset.is_multiple_of(4) || raw_bytes(bytes, offset, width) == 0 {
            return Some(self.pass.null(ViewKind::RawBuffer));
        }
        self.raw((address, bytes | TYPED_VIEW, false), (&copy.buffer, offset, width), bytes, emitted)
            .map(|bound| Bound { stride, ..bound })
    }

    fn raw(
        &self, key: (u64, u64, bool), (buffer, offset, width): (&ID3D12Resource, u64, u64), bytes: u64, emitted: u32,
    ) -> Option<Bound> {
        let byte_length = raw_bytes(bytes, offset, width);
        let place = (buffer.as_raw() as usize, offset, byte_length);
        let made = self.rec.raws.all(key).filter(|raw| (raw.buffer, raw.offset, raw.bound.byte_length) == place);
        let bound = as_emitted(made.map(|raw| raw.bound), |bound| bound.id == emitted)?;
        Some(Bound { raw_bias: (offset % 16) as u32, stride: 1, ..bound })
    }

    fn fed(&self, block: TitleCbv) -> Option<&'static Arc<Shadow>> {
        Self::fed_at(block.va(), u64::from(block.bytes()))
    }

    fn fed_at(va: u64, size: u64) -> Option<&'static Arc<Shadow>> {
        let fed = crate::heapfeed::copy_holding(va, size)?;
        crate::shadow::peek_existing(va, size).is_some_and(|copy| Arc::ptr_eq(&copy, fed)).then_some(fed)
    }

    fn constants(&self, block: TitleCbv, binding: &PcPassBinding, emitted: u32, policy: RawReadPolicy) -> Option<Bound> {
        let min = policy.min();
        let key = (block.va(), u64::from(block.bytes()), false);
        let bytes = u64::from(if policy.zero_tail { block.bytes() } else { block.view_bytes() });
        if block.bytes() >= min {
            if let Some(fed) = self.fed(block) {
                let offset = fed.buffer_offset(block.va());
                let (at, raw_bias) = IdentityHeap::window_at(offset);
                if !policy.zero_tail && binding.metadata.raw_bias.is_some()
                    && let Some(window) = self.pass.pc.fed_window(at)
                    && raw_bias.is_multiple_of(4)
                    && u64::from(raw_bias) + u64::from(block.bytes()) <= window.bytes
                {
                    return Some(Bound::pooled(window.handle, raw_bias, block.bytes(), 1));
                }
                let width = fed.resource_width();
                if !self.native && raw_bytes(bytes, offset, width) >= min {
                    return self.raw(key, (&fed.buffer, offset, width), bytes, emitted)
                        .map(|bound| Bound { byte_length: block.bytes().min(bound.byte_length), ..bound });
                }
            } else if !self.native {
                let made = self.blocks(block)
                    .filter(|made| raw_bytes(bytes, made.offset, made.width) >= min)
                    .filter_map(|made| self.raw(key, (made.buffer.resource(), made.offset, made.width), bytes, emitted));
                if let Some(bound) = as_emitted(made, |bound| bound.id == emitted) {
                    return Some(Bound { byte_length: block.bytes().min(bound.byte_length), ..bound });
                }
            }
        }
        if self.native {
            return self.native_constants(block, binding, emitted, policy);
        }
        let made = self.blocks(block).filter(|made| made.padded >= min)
            .filter_map(|made| self.raw(key, (made.buffer.resource(), made.offset, made.width), bytes.max(u64::from(min)), emitted));
        let bound = as_emitted(made, |bound| bound.id == emitted)?;
        Some(Bound { byte_length: block.bytes(), ..bound })
    }

    fn blocks(&self, block: TitleCbv) -> impl Iterator<Item = &Block> {
        self.rec.blocks.all((block.va(), block.bytes())).filter(|made| made.stamps == self.rec.stamps)
    }

    fn root(&self, slot: u8) -> Option<&Root> {
        self.state.roots_ref(self.pass.compute).get(usize::from(slot))
    }

    fn root_block(&self, slot: u8) -> Option<TitleCbv> {
        let (state, compute) = (self.state, self.pass.compute);
        let left = state.unsized_root(compute, slot).and_then(|at| {
            state.upload_left(at).or_else(|| Some(crate::shadow::peek_existing(at, 1)?.left(at)))
        });
        state.pc_root_block_sized(compute, slot, left)
    }

    fn upload(&self, address: u64) -> Option<(&ID3D12Resource, u64, u64, u64)> {
        let blocks = &self.state.upload_blocks;
        let block = blocks.iter().find(|block| block.start <= address && address - block.start < block.len)?;
        let (buffer, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        Some((buffer, offset + into, offset + block.len, gpu + into))
    }

    fn loose(&self, source: PcBindingSourceDesc, kind: ViewKind, binding: &PcPassBinding, emitted: u32, min: u32) -> Option<Bound> {
        let null = self.pass.null(kind);
        match source {
            PcBindingSourceDesc::RootDescriptor { slot, is_uav } => {
                let Some(&Root::View(address, size)) = self.root(slot) else { return Some(null) };
                if crate::shadow::in_null_page(address) {
                    return Some(null);
                }
                self.root_view(address, size, is_uav, binding, emitted).map(|bound| bound.unwrap_or(null))
            }
            PcBindingSourceDesc::DemotedRootCbv { slot } => match self.root_block(slot) {
                Some(block) => self.constants(block, binding, emitted, RawReadPolicy { cbv_min: min, ..RawReadPolicy::default() }),
                None => Some(null),
            },
            PcBindingSourceDesc::RtasView { table_slot, table_dword } => {
                let (structure, _) = self.structure(table_slot, table_dword)?;
                let id = *self.rec.structures.get(&structure)?;
                Some(Bound { id, valid: true, lasting: Lasting::List(Listed::Rtas), ..null })
            }
            PcBindingSourceDesc::RtasInstances { table_slot, table_dword } => {
                let (_, instances) = self.structure(table_slot, table_dword)?;
                self.positions(Some(instances), kind, emitted)
            }
            PcBindingSourceDesc::RtasPositionPool => self.positions(None, kind, emitted),
            PcBindingSourceDesc::RtasDiagCounts => Some(null),
            _ => None,
        }
    }

    fn structure(&self, table_slot: u8, dword: u32) -> Option<(u64, u64)> {
        crate::rt::structure_now(self.state.structure_view_address(self.pass.compute, table_slot, dword))
    }

    fn positions(&self, at: Option<u64>, kind: ViewKind, emitted: u32) -> Option<Bound> {
        let (buffer, start) = crate::rt::pool_buffer()?;
        let offset = at.unwrap_or(start).checked_sub(start)?;
        let place = (&buffer, offset, buffer_width(&buffer));
        self.raw((start + offset, u64::MAX, kind.is_uav()), place, u64::MAX, emitted)
    }

    fn root_view(
        &self, address: u64, size: u64, is_uav: bool, binding: &PcPassBinding, emitted: u32,
    ) -> Option<Option<Bound>> {
        if self.native {
            if let Some(fed) = Self::fed_at(address, 1) {
                return self.native_window((address, fed.left(address), 1), is_uav, binding, None).map(Some);
            }
            if !is_uav && let Some(left) = self.state.upload_left(address) {
                let bytes = u32::try_from(left).ok()?;
                return self.native_copied(address, bytes, bytes, emitted).map(Some);
            }
            let Some(copy) = crate::shadow::peek_existing(address, 1) else { return Some(None) };
            if is_uav && !copy.host_shape().1.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
                return Some(None);
            }
            return self.native_place(&copy, (address, copy.left(address), 1), is_uav, binding).map(Some);
        }
        if !is_uav && let Some((buffer, offset, end, _)) = self.upload(address) {
            let bound = self.raw((address, size | ROOT_VIEW, false), (buffer, offset, end), end - offset, emitted)?;
            return Some(Some(bound).filter(|bound| binding.metadata.raw_bias.is_some() || bound.raw_bias == 0));
        }
        let writable = |copy: &Arc<Shadow>| copy.host_shape().1.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let Some(copy) = crate::shadow::peek_existing(address, 1).filter(|copy| !is_uav || writable(copy)) else {
            return Some(None);
        };
        let key = (address, if is_uav { ROOT_VIEW } else { size | ROOT_VIEW }, is_uav);
        let place = (&copy.buffer, copy.buffer_offset(address), copy.resource_width());
        let bound = self.raw(key, place, copy.left(address), emitted)?;
        Some(Some(bound).filter(|bound| is_uav || binding.metadata.raw_bias.is_some() || bound.raw_bias == 0))
    }

    fn bank(&self, block: TitleCbv, reach: u64, needed: u64, is_root: bool, emitted: u64) -> Option<u64> {
        let va = block.va();
        let enough = u64::from(block.bytes()) >= needed;
        if enough && is_root && !self.native && let Some((.., gpu)) = self.upload(va).filter(|(.., gpu)| gpu.is_multiple_of(256)) {
            return Some(gpu);
        }
        let fits = |gpu: u64, room: u64| (gpu != 0 && gpu.is_multiple_of(256) && room >= reach
            && gpu.checked_add(reach).is_some()).then_some(gpu);
        let fed = self.fed(block);
        if enough && let Some(gpu) = fed.and_then(|fed| fits(fed.gpu(va), fed.resource_width() - fed.buffer_offset(va))) {
            return Some(gpu);
        }
        if self.native {
            let copy = crate::shadow::peek_existing(va, u64::from(block.bytes())).filter(|copy| enough && copy.gpu(va) == emitted);
            let placed = copy.and_then(|copy| fits(emitted, copy.resource_width() - copy.buffer_offset(va)));
            return placed
                .or_else(|| self.native_page((va, block.bytes()), reach as u32, emitted).then_some(emitted))
                .or_else(|| self.carded(block, reach).find(|&gpu| gpu == emitted));
        }
        let copied = self.blocks(block).filter(|_| enough && fed.is_none()).filter_map(|made| fits(made.gpu, made.width - made.offset));
        as_emitted(copied.chain(self.carded(block, reach)), |gpu| gpu == emitted)
    }

    fn carded(&self, block: TitleCbv, reach: u64) -> impl Iterator<Item = u64> {
        self.rec.filled.all((block.va(), block.bytes())).filter_map(move |&(gpu, room, stamps)| {
            (stamps == self.rec.stamps && room >= reach).then_some(gpu)
        })
    }

    fn banks(&self, differences: &mut Differences) {
        let (rec, meta) = (self.rec, self.pass.meta);
        let mut sources = meta.cbv_bank_sources.iter().zip(&meta.plan.bank_reads).zip(&meta.cbv_banks);
        for (bank, &direct) in self.packet.banks.iter().enumerate() {
            let Some(((source, &read), span)) = sources.next() else {
                differences.check("cbv_bank", bank as u32, direct, 0u64);
                continue;
            };
            let block = match *source {
                PcCbvBankSource::Unused => {
                    differences.check("cbv_bank", bank as u32, direct, 0u64);
                    continue;
                }
                PcCbvBankSource::PassUserData if meta.draw_record.is_some() && meta.pass_cbv_words.is_empty() => {
                    differences.holds("zero_pass_cbv", bank as u32, zero_cb().is_some_and(|(_, gpu)| *gpu == direct));
                    continue;
                }
                PcCbvBankSource::PassUserData => {
                    let mut words = Vec::new();
                    self.state.pc_admitted_pass_words(&mut words, self.pass, &rec.admission);
                    let mut live = Vec::new();
                    self.state.pc_pass_words(&mut live, self.pass);
                    differences.words(WORDS_RACED, &words, &live);
                    let sent = if self.native {
                        let dwords = words.len().max(span.byte_len.div_ceil(4) as usize);
                        words.resize(dwords, 0);
                        self.emitted_words(direct, dwords)
                    } else {
                        rec.pass_words.sent_at(direct)
                    };
                    differences.holds("pass_words_address", bank as u32, sent.is_some());
                    differences.words("pass_words", &sent.unwrap_or_default(), &words);
                    continue;
                }
                PcCbvBankSource::RootCbv { slot } => self.root_block(slot),
                PcCbvBankSource::TableCbv { .. } => match self.heads[read as usize].peek() {
                    Some(View::Constant(va, bytes)) => TitleCbv::new(va, bytes),
                    _ => None,
                },
            };
            let is_root = matches!(source, PcCbvBankSource::RootCbv { .. });
            let resolved = match block {
                Some(block) => {
                    // Independently derive the shader's last row, including partial reads.
                    let reach = span.promotion.map_or(span.byte_len, |p| p.reach.next_multiple_of(16));
                    let min = if span.promotion.is_some() { reach } else { meta.plan.bank_min[bank] };
                    self.bank(block.for_bank(meta.plan.bank_exact[bank]), u64::from(reach), u64::from(min), is_root, direct)
                }
                None => ZERO_CB.get().map(|(_, gpu)| *gpu),
            };
            differences.holds("cbv_bank_made", bank as u32, resolved.is_some());
            differences.check("cbv_bank", bank as u32, direct, resolved.unwrap_or(0));
        }
    }

    fn packet(&self, used: &Used, row: &Row, differences: &mut Differences) {
        let (rec, packet) = (self.rec, self.packet);
        let mut inline = row.inline;
        inline[PC_INLINE_QUAD_MASK_DWORD as usize] = self.state.quad_bits;
        differences.holds("material_address", 0, packet.material_va == self.pass.pc.material_va(used.material_id().unwrap_or(0)));
        differences.words("inline", &packet.inline, &inline);
        differences.words("pass_block", &self.block, &row.block);
        differences.holds("pass_block_address", 0, row.block.is_empty() == (packet.pass_block == 0));
        self.banks(differences);
        let layer = rec.layer_words.sent_at(packet.layer).unwrap_or_default();
        let resolved = if self.pass.meta.uses_hdr_layer_cbv { rec.layer_words.words.as_slice() } else { &[] };
        differences.words("hdr_layer", &layer, resolved);
        differences.holds("hdr_layer_address", 0, resolved.is_empty() == (packet.layer == 0));
    }

    fn record(&self, used: &Used, row: &Row, differences: &mut Differences) {
        let id = used.material_id();
        let owned = id.filter(|&dword| self.pass.pc.material_va(dword) == self.packet.material_va)
            .zip(used.record_words(self.rec));
        differences.holds("record_owned", 0, owned.is_some());
        let Some((id, words)) = owned else { return };
        let len = words.len() as u32;
        let version = match used.binding.record.shared().filter(|_| !used.active_live) {
            Some(version) => {
                differences.holds("version_held", 0, self.version_held(version));
                version.version as u32
            }
            None => {
                let held = self.pass.list.holds(|room: &Arc<RecordRoom>| room.contains(id, len));
                differences.holds("list_record_held", 0, held);
                if !held {
                    return;
                }
                if used.active_live { words[0] } else { row.record[0] }
            }
        };
        let live = self.pass.pc.records().live_words_at(id, words.len());
        differences.check("record_version", 0, live.first().copied().unwrap_or(0), version);
        differences.words("record", live.get(1..).unwrap_or_default(), row.record.get(1..).unwrap_or_default());
    }

    fn version_held(&self, version: &Arc<MaterialVersion>) -> bool {
        let list = self.pass.list;
        list.holds(|held: &Arc<MaterialVersion>| Arc::ptr_eq(held, version))
            || list.holds(|held: &Arc<Mutex<Vec<Arc<MaterialVersion>>>>| {
                held.lock().unwrap_or_else(PoisonError::into_inner).iter().any(|held| Arc::ptr_eq(held, version))
            })
    }

    fn view(&self, shown: &DirectView, row: &Row, differences: &mut Differences) {
        let (rec, pass) = (self.rec, self.pass);
        let (rank, index) = (shown.rank, shown.index);
        let (head, resolved) = (self.heads[shown.read as usize], row.record_rows[rank as usize]);
        differences.check("title_index", rank, index, head.index().unwrap_or(u32::MAX));
        differences.check("title_record", rank, shown.record, head.record);
        differences.check("view_kind", rank, shown.kind as u32, resolved.kind as u32);
        let handle = shown.view.as_ref().and_then(|_| pass.pc.pool().title_view(index, shown.kind).ok());
        differences.check("view_handle", rank, handle_bits(handle), handle_bits(resolved.handle));
        let bias = |bias: Option<u32>| bias.map_or(0, |bias| u64::from(bias) + 1);
        differences.check("byte_bias", rank, bias(shown.byte_bias), bias(resolved.byte_bias));
        let mapped = pass.pc.mapped_side_words(index);
        differences.holds("side_words_mapped", rank, mapped.is_some());
        let [shift, stride] = mapped.unwrap_or_default();
        differences.check("side_shift", rank, shown.side_words[0], shift);
        differences.check("side_stride", rank, shown.side_words[1], stride);
        let view = head.peek();
        differences.holds("view", rank, shown.view == view);
        let Some(view) = view else { return };
        let mirrored = self.mirrored(index, head.record, &view, differences);
        differences.holds("view_mirrored", rank, mirrored);
        let declared = rec.uses.get(&index).filter(|declared| {
            declared.record == head.record && declared.stamps.stand(declared.needs & !NEEDS_USE, rec.stamps)
        });
        differences.holds("use_declared", rank, declared.is_some());
        let copy = buffer_copy_made(&view);
        let fields = |copy: Option<Copy>| copy.map_or([0; 4], |copy| [copy.buffer as u64, copy.id, copy.address, copy.bytes]);
        let made = copy.as_ref().map(|(copy, address, bytes)| Copy::of(copy, *address, *bytes));
        let names = ["buffer", "buffer_generation", "buffer_address", "buffer_bytes"];
        let declared = fields(declared.and_then(|declared| declared.copy));
        for (field, (direct, resolved)) in names.into_iter().zip(declared.into_iter().zip(fields(made))) {
            differences.check(field, rank, direct, resolved);
        }
        match copy {
            Some((copy, address, bytes)) => {
                let mirrored = copy.has_grids() || pass.host.shows(index, &copy.buffer) != Some(false);
                differences.holds("buffer_mirrored", rank, mirrored);
                differences.holds("buffer_held", rank, copy.refresh_asked(pass.list, address, bytes));
            }
            None if names_its_texture(&view) => {
                let texture = pass.host.kept_by(index);
                differences.holds("texture_held", rank, texture.is_none_or(|texture| pass.list.names(&texture)));
            }
            None => {}
        }
    }

    fn mirrored(&self, index: u32, record: u64, view: &View, differences: &mut Differences) -> bool {
        let host = self.pass.host;
        if host.shows_view(index, record, view) {
            return true;
        }
        let Some(moved) = self.rec.admission.moved(host, index, record) else { return false };
        differences.note_move(moved);
        true
    }

    fn constant_block(&self, shown: &DirectBlock, row: &Row, differences: &mut Differences) {
        let (rank, resolved) = (shown.rank, row.record_rows[shown.rank as usize]);
        let head = self.heads[shown.read as usize];
        differences.check("constant_index", rank, shown.index.unwrap_or(u32::MAX), head.index().unwrap_or(u32::MAX));
        differences.check("constant_record", rank, shown.record, head.record);
        let handle = shown.window.map(|(_, handle, _)| handle);
        differences.check("constant_handle", rank, handle_bits(handle), handle_bits(resolved.handle));
        differences.check("constant_bias", rank, shown.window.map_or(0, |(.., bias)| if resolved.byte_bias.is_some() { bias } else { 0 }), resolved.byte_bias.unwrap_or(0));
        let block = match self.heads[shown.read as usize].peek() {
            Some(View::Constant(va, bytes)) => TitleCbv::new(va, bytes),
            _ => None,
        };
        let place = |block: Option<TitleCbv>| block.map_or([0; 2], |block| [block.va(), u64::from(block.bytes())]);
        let [direct, resolved] = [shown.window.map(|(block, ..)| block), block].map(place);
        differences.check("constant_address", rank, direct[0], resolved[0]);
        differences.check("constant_bytes", rank, direct[1], resolved[1]);
        let Some(block) = block else { return };
        let held = self.fed(block).is_some_and(|fed| self.fed_held(fed, block.va(), u64::from(block.bytes())));
        differences.holds("constant_held", rank, held);
    }

    fn fed_held(&self, fed: &Arc<Shadow>, address: u64, bytes: u64) -> bool {
        self.pass.list.keeps(&fed.buffer) && fed.refresh_asked(self.pass.list, address, bytes)
    }
}
