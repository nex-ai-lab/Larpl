use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    key: Key,
    list: u64,
    revision: u64,
    arrivals: u64,
    views: u32,
    table_epochs: [u64; TABLES],
    other_epoch: u64,
    viewed: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Early {
    stamp: Stamp,
    first: Failure,
    observation: Observation,
}

#[derive(Clone, Copy)]
pub(super) struct Observation {
    refused: Refusals,
    globals: [(u32, u64); GLOBALS],
    global_len: usize,
    cacheable: bool,
}

impl Observation {
    fn stands(&self) -> bool {
        self.cacheable
            && self.globals[..self.global_len]
                .iter()
                .all(|&(slot, published)| {
                    crate::tablefill::snapshot(slot).is_some_and(|now| now.published == published)
                })
    }

    pub(super) fn replay(&self, first: Failure) {
        if self.stands() {
            self.refused.record(first);
        } else {
            let mut one = Refusals::default();
            one.add(first);
            one.unverified_binding();
            one.unverified(Fallback::GlobalUncertified);
            one.unverified(Fallback::CapGlobals);
            one.record(first);
        }
    }
}

struct Scan {
    refused: Refusals,
    globals: [(u32, u64); GLOBALS],
    global_len: usize,
    cacheable: bool,
}

impl Scan {
    fn new(first: Failure) -> Self {
        Refusals::scan();
        let mut refused = Refusals::default();
        refused.add(first);
        Self {
            refused,
            globals: [(0, 0); GLOBALS],
            global_len: 0,
            cacheable: true,
        }
    }

    fn observation(&self) -> Observation {
        Observation {
            refused: self.refused,
            globals: self.globals,
            global_len: self.global_len,
            cacheable: self.cacheable,
        }
    }

    fn global(&mut self, table: u32, snapshot: u64) {
        let pair = (table, snapshot);
        if !self.globals[..self.global_len].contains(&pair) {
            if let Some(at) = self.globals.get_mut(self.global_len) {
                *at = pair;
                self.global_len += 1;
            } else {
                self.refused.add(Fallback::CapGlobals);
                self.cacheable = false;
            }
        }
    }

    fn note<T>(&mut self, planned: Result<T, Failure>) {
        if let Err(why) = planned {
            self.refused.add(why);
        }
    }

    fn head(&mut self, state: &State, pass: &Pass<'_>, read: u32) -> Option<Head> {
        let Some(read) = pass.meta.plan.reads.get(read as usize) else {
            self.refused.add(Fallback::ExternalRoot);
            return None;
        };
        let rows = match state.native_rows(pass.compute, read.table_slot) {
            Ok(rows) => rows,
            Err(why) => {
                self.cacheable = false;
                self.refused.add(why);
                return None;
            }
        };
        let (table, words) = match rows {
            Rows::Unset => return Some(Head::default()),
            Rows::Producer(_) => unreachable!(),
            Rows::Frozen(frozen) => (frozen.handle, frozen.row(read.entry)),
            Rows::Global(now, table) => {
                let words = now.row(read.entry);
                if let Some(Described::Persistent(at)) = state.table_slots
                    [usize::from(pass.compute)]
                .get(usize::from(read.table_slot))
                .map(|slot| slot.described)
                {
                    self.global(at, now.published);
                }
                if !now.stands() {
                    self.cacheable = false;
                    self.refused.add(Fallback::GlobalUncertified);
                    return None;
                }
                (table, words)
            }
            Rows::Title(table) => (
                table,
                Some(crate::descriptor::read_filled_record(
                    table + u64::from(read.entry) * TITLE_RECORD_BYTES,
                )),
            ),
        };
        let Some(words) = words else {
            self.refused.add(Fallback::Unlinked);
            return None;
        };
        if words[0] != REFERENCE_TAG {
            return Some(Head::of_row(
                pass.pc,
                table + u64::from(read.entry) * TITLE_RECORD_BYTES,
                words,
            ));
        }
        let [_, index, low, high, generation, ..] = words;
        if !pass.pc.holds(index) {
            return Some(Head::default());
        }
        let Some(record) = crate::descriptor::try_read_record::<5>(pass.pc.title_handle(index))
        else {
            self.refused.unverified_binding();
            return None;
        };
        Some(Head {
            record: Head::view(record),
            allocation: u64::from(low) | u64::from(high) << 32,
            generation,
            past_index: index + 1,
            slot: None,
        })
    }
}

impl State {
    pub(super) fn note_refusal(
        &mut self,
        native: &mut NativeState,
        point: &mut Point,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        first: Failure,
    ) {
        point.outcome = Outcome::Fell(first);
        point.declares.clear();
        point.spans.clear();
        point.wants.clear();
        point.release_held();
        point.cards.clear();
        point.refusals = if crate::perf_flags::pc_native_telemetry() {
            let scan = self.scan_refusals(native, rec, pass, first);
            scan.refused.record(first);
            Some(scan.observation())
        } else {
            None
        };
    }

    pub(super) fn probe_early(
        &mut self,
        native: &mut NativeState,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        first: Failure,
    ) {
        let ci = usize::from(pass.compute);
        let (table_epochs, other_epoch, viewed) = self.frozen.as_deref().map_or(([0; TABLES], 0, 0), |frozen| {
            (frozen.table_epochs[ci], frozen.other_epoch[ci], frozen.viewed[ci])
        });
        let pc = pass.pc.published();
        let stamp = Stamp {
            key: Key {
                pipeline: std::ptr::from_ref(pass.pipeline) as usize,
                link: pass.meta.link_hash,
                routing: pass.meta.routing_digest,
            },
            list: pass.list.id(),
            revision: pc.revision(),
            arrivals: pc.arrivals(),
            views: rec.stamps.views,
            table_epochs,
            other_epoch,
            viewed,
        };
        if let Some(early) = native.early_probes[ci]
            .as_ref()
            .filter(|early| early.stamp == stamp && early.first == first)
        {
            early.observation.replay(first);
            return;
        }
        let scan = self.scan_refusals(native, rec, pass, first);
        scan.refused.record(first);
        native.early_probes[ci] = Some(Early {
            stamp,
            first,
            observation: scan.observation(),
        });
    }

    #[cold]
    fn scan_refusals(
        &mut self,
        native: &mut NativeState,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        first: Failure,
    ) -> Scan {
        let mut scan = Scan::new(first);
        let meta = pass.meta;
        if meta.routes.len() != meta.bindings.len() {
            scan.refused.add(Fallback::Unlinked);
            return scan;
        }
        let mut point = native.scratch.take().unwrap_or_default();
        point.renew(pass);
        for (at, (source, kind)) in meta.routes.iter().enumerate() {
            match source {
                PcBindingSourceDesc::TableEntry {
                    is_sampler: true, ..
                }
                | PcBindingSourceDesc::TableDynamicArray {
                    is_sampler: true, ..
                }
                | PcBindingSourceDesc::UnlistedImmediateSampler { .. } => {
                    scan.refused.add(Fallback::Sampler);
                    continue;
                }
                PcBindingSourceDesc::RtasView { .. }
                | PcBindingSourceDesc::RtasInstances { .. }
                | PcBindingSourceDesc::RtasPositionPool
                | PcBindingSourceDesc::RtasDiagCounts => continue,
                _ => {}
            }
            if kind.is_none() {
                scan.refused.add(Site::MissingRoute);
                continue;
            }
            let read = meta.plan.binding_reads[at];
            if read == PcPackPlan::NO_READ {
                scan.note(self.native_root(&mut point, rec, pass, at));
            } else if let Some(head) = scan.head(self, pass, read) {
                scan.note(self.native_bound(&mut point, rec, pass, head, at, Capture::None, None));
            }
        }
        for (bank, source) in meta.cbv_bank_sources.iter().enumerate() {
            let block = match *source {
                PcCbvBankSource::TableCbv { .. } => {
                    let Some(head) = scan.head(self, pass, meta.plan.bank_reads[bank]) else {
                        continue;
                    };
                    head.constant()
                }
                PcCbvBankSource::RootCbv { slot } => self.pc_root_block(pass.compute, slot),
                _ => continue,
            };
            scan.note(self.native_bank(&mut point, rec, pass, block, bank));
        }
        point.renew(pass);
        native.scratch = Some(point);
        scan
    }
}
