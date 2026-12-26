use super::*;

struct Shown {
    fact: Fact,
    generation: u64,
    settled: bool,
}

enum ConstantsAt {
    Copy(Arc<Shadow>),
    Title { now: Option<u64> },
}

impl State {
    pub(super) fn native_root_view(&self, compute: bool, slot: u8) -> Option<(u64, u64)> {
        match self.roots_raw(compute).get(usize::from(slot)) {
            Some(&Root::View(address, size)) if !crate::shadow::in_null_page(address) => Some((address, size)),
            _ => None,
        }
    }

    pub(super) fn native_root(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, at: usize,
    ) -> Result<Bound, Failure> {
        let (source, kind) = pass.meta.routes[at];
        let kind = kind.ok_or(Site::MissingRoute)?;
        match source {
            PcBindingSourceDesc::DemotedRootCbv { slot } => match self.pc_root_block(pass.compute, slot) {
                Some(block) => self.native_constants(point, rec, pass, block, at, None),
                None => Ok(pass.null(kind)),
            },
            PcBindingSourceDesc::RootDescriptor { slot, is_uav } => {
                let Some((address, size)) = self.native_root_view(pass.compute, slot) else { return Ok(pass.null(kind)) };
                if !matches!(kind, ViewKind::RawBuffer | ViewKind::UavRawBuffer) || kind.is_uav() != is_uav {
                    return Err(Site::RootShape.into());
                }
                if is_uav {
                    self.native_root_store(point, rec, pass, at, (slot, address, size))
                } else {
                    self.native_root_read(point, rec, pass, at, (address, size))
                }
            }
            PcBindingSourceDesc::RtasView { .. }
            | PcBindingSourceDesc::RtasInstances { .. }
            | PcBindingSourceDesc::RtasPositionPool
            | PcBindingSourceDesc::RtasDiagCounts => {
                point.rtas_epoch.get_or_insert_with(|| (pass.list.rt_write_epoch(), crate::rt::structure_epoch()));
                self.pc_loose_view(rec, pass, source, &pass.meta.bindings[at], kind, 0)
                    .map_err(|_| Fallback::Rtas.into())
            }
            _ => Err(Fallback::ExternalRoot.into()),
        }
    }

    fn native_root_read(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, at: usize, (address, size): (u64, u64),
    ) -> Result<Bound, Failure> {
        let binding = &pass.meta.bindings[at];
        if let Some(left) = self.upload_left(address) {
            let bytes = u32::try_from(left).ok().filter(|bytes| *bytes <= ROOT_BLOCK_BYTES).ok_or(Site::RootOrConst)?;
            return Self::native_copied(point, pass, at, (address, bytes, bytes), Some(address));
        }
        if let Ok(fed) = Self::native_fed(rec, pass, address, 1, Who::RootSrv, Site::RootOrConst) {
            let bound = Self::native_root_window(pass, binding, address, false, fed)?;
            point.note_span(address, 1);
            return Ok(bound);
        }
        let Some(copy) = self.memo.find(address, 1, Asker::RootSrv) else { return Ok(pass.null(ViewKind::RawBuffer)) };
        let left = copy.left(address);
        let bound = Self::native_raw(pass, binding, copy, (address, left, 1), false, Site::RootOrConst)?;
        point.hold(HeldCopy::new(copy, address, left, HeldUse::RootRead { size }));
        Ok(bound)
    }

    fn native_root_store(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, at: usize,
        (slot, address, size): (u8, u64, u64),
    ) -> Result<Bound, Failure> {
        let binding = &pass.meta.bindings[at];
        let writes = !crate::perf_flags::store_provenance()
            || pass.pipeline.stages.iter().any(|stage| stage.plan.store_provenance.writes_root_uav());
        if let Ok(fed) = Self::native_fed(rec, pass, address, 1, Who::RootUav, Site::RootOrConst) {
            let bound = Self::native_root_window(pass, binding, address, true, fed)?;
            if writes {
                let track = crate::heapfeed::p3::records_gpu_writes();
                if track && size == 0 {
                    return Err(Fallback::P3Store.into());
                }
                let len = size.min(fed.left(address));
                let touches_pool = if len == 0 {
                    heapfeed::root_uav_may_touch_cpu_constants(address)
                } else {
                    heapfeed::overlaps_cpu_constants(address, len)
                };
                if track || touches_pool {
                    point.declares.push(PendingStore { address, len, binding: StoreBinding::Root(slot) });
                }
            }
            point.note_span(address, 1);
            return Ok(bound);
        }
        let writable = |copy: &&Arc<Shadow>| copy.host_shape().1.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let Some(copy) = self.memo.find(address, 1, Asker::RootSrv).filter(writable) else {
            return Ok(pass.null(ViewKind::UavRawBuffer));
        };
        let left = copy.left(address);
        let bound = Self::native_raw(pass, binding, copy, (address, left, 1), true, Site::RootOrConst)?;
        point.hold(HeldCopy::new(copy, address, left, HeldUse::RootStore { writes }));
        Ok(bound)
    }

    fn native_root_window(
        pass: &Pass<'_>, binding: &PcPassBinding, address: u64, is_uav: bool, fed: &Shadow,
    ) -> Result<Bound, Failure> {
        let offset = fed.buffer_offset(address);
        let (at, raw_bias) = IdentityHeap::window_at(offset);
        let window = if is_uav { pass.pc.store_window(at) } else { pass.pc.fed_window(at) };
        let window = window.ok_or(Fallback::Bounds)?;
        if !raw_bias.is_multiple_of(4) {
            return Err(Fallback::Bounds.into());
        }
        if raw_bias != 0 && binding.metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        Ok(Bound::pooled(window.handle, raw_bias, root_bytes(fed, address, window.bytes), 1))
    }

    fn native_raw(
        pass: &Pass<'_>, binding: &PcPassBinding, copy: &Shadow, (address, bytes, stride): (u64, u64, u32), stores: bool, none: Site,
    ) -> Result<Bound, Failure> {
        let place = pass.pc.raw_place(copy, address, stores).ok_or(none)?;
        if !place.raw_bias.is_multiple_of(4) {
            return Err(Fallback::Bounds.into());
        }
        if place.raw_bias != 0 && binding.metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        let bytes = raw_bytes(bytes, copy.buffer_offset(address), copy.resource_width());
        if u64::from(bytes) > place.left {
            return Err(Fallback::Bounds.into());
        }
        Ok(Bound::pooled(place.handle, place.raw_bias, bytes, stride))
    }

    fn native_copied(
        point: &mut Point, pass: &Pass<'_>, at: usize, (address, bytes, room): (u64, u32, u32), now: Option<u64>,
    ) -> Result<Bound, Failure> {
        if pass.meta.bindings[at].metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        let (window, _) = pass.pc.records_place(pass.pc.material_va(0)).ok_or(Site::RootOrConst)?;
        let by = WantedBy::Binding { at, byte_length: bytes };
        point.wants.push(WantedCopy { by, address, bytes: bytes.min(room), dwords: room.div_ceil(4), now });
        Ok(Bound::pooled(window.handle, 0, bytes, 1))
    }

    fn native_constants(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, block: TitleCbv, at: usize, exact: Option<ExactRaw>,
    ) -> Result<Bound, Failure> {
        let binding = &pass.meta.bindings[at];
        if binding.metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        let policy = pass.meta.raw_read_policy(at);
        let min = policy.min();
        let (va, len) = (block.va(), u64::from(block.bytes()));
        let fed = Self::native_fed(rec, pass, va, len, Who::TableCbv, Site::RootOrConst).ok();
        if !policy.zero_tail && block.bytes() >= min
            && let Some(fed) = fed
            && let Some((handle, raw_bias)) = Self::pc_window(&mut rec.slots, pass, fed.buffer_offset(va), block.bytes())
        {
            point.note_span(va, len);
            return Ok(Bound::pooled(handle, raw_bias, block.bytes(), 1));
        }
        let logical = u64::from(block.for_bank(true).bytes());
        if policy.zero_tail && logical >= u64::from(min) && let Some(exact) = exact {
            let copy = crate::heapfeed::copy_holding(va, logical).cloned().or_else(|| crate::shadow::peek_existing(va, logical));
            if let Some(copy) = copy
                && let Some(bound) = Self::native_certified_srv(pass, binding, &copy, exact, (va, logical, 1))
            {
                point.hold(HeldCopy::new(&copy, va, logical, HeldUse::Constants).exact(exact.id));
                rec.work[Z1_PUBLISHED_EXACT] += 1;
                return Ok(bound);
            }
        }
        let now = match self.native_constants_at(fed, va, len)? {
            ConstantsAt::Copy(copy) if !policy.zero_tail && block.bytes() >= min => {
                let bound = Self::native_raw(pass, binding, &copy, (va, len, 1), false, Site::RootOrConst)?;
                point.hold(HeldCopy::new(&copy, va, len, HeldUse::Constants));
                return Ok(Bound { byte_length: block.bytes(), ..bound });
            }
            ConstantsAt::Copy(copy) => {
                if let Some(now) = Self::native_unwritten(va, len) {
                    now
                } else {
                    let offset = copy.offset_in(va).ok_or(Site::BankUnreadable)?;
                    let shown = raw_bytes(logical, offset, copy.resource_width());
                    if shown < min || shown == 0 || logical > copy.left(va) || u64::from(shown) != logical & !3
                        || !offset.is_multiple_of(4)
                    {
                        return Err(Site::BankUnreadable.into());
                    }
                    let bound = Self::native_exact_srv(rec, pass, &copy, (va, logical, 1), policy)?;
                    point.hold(HeldCopy::new(&copy, va, logical, HeldUse::Constants));
                    return Ok(bound);
                }
            }
            ConstantsAt::Title { now } => now,
        };
        let room = if pass.meta.plan.raw_cbv_fixed[at] { min } else { block.view_bytes().max(min) };
        let room = if policy.zero_tail { room.max(block.bytes() + 16) } else { room };
        rec.work[Z1_OWNED_TAIL] += u64::from(policy.zero_tail);
        Self::native_copied(point, pass, at, (va, block.bytes(), room), now)
    }

    fn native_unwritten(va: u64, len: u64) -> Option<Option<u64>> {
        let unwritten = crate::pieces::holds(va, len)
            && crate::pieces::readable_unwritten(va, len, crate::pieces::Reader::Constants).is_some();
        unwritten.then_some(None)
    }

    fn native_constants_at(&mut self, fed: Option<&'static Arc<Shadow>>, va: u64, len: u64) -> Result<ConstantsAt, Failure> {
        if self.upload_left(va).is_some_and(|left| left >= len) {
            return Ok(ConstantsAt::Title { now: Some(va) });
        }
        let (from, to) = (va as usize, (va + len) as usize);
        if fed.is_some() {
            heapfeed::note_fed_snapshot(va, len);
            if heapfeed::may_hold_gpu_write(va, len) {
                return Err(Site::BankUnreadable.into());
            }
            return Ok(ConstantsAt::Title { now: Some(va) });
        }
        let flown = crate::host::late() && crate::host::flights_write(from, to);
        if (flown || crate::regions::owned(from, len as usize) || crate::pieces::holds(va, len))
            && let Some(copy) = self.memo.find(va, len, Asker::Constants)
            && (copy.owned() || flown && !copy.writes_stay() && crate::host::flights_write_only(copy, from, to))
        {
            return Ok(ConstantsAt::Copy(Arc::clone(copy)));
        }
        Ok(ConstantsAt::Title { now: None })
    }

    pub(in crate::draw::pc_pass) fn inline_copy(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, va: u64, len: u64,
    ) -> Result<Option<Arc<Shadow>>, Failure> {
        if let Ok(fed) = Self::native_fed(rec, pass, va, len, Who::TableCbv, Site::BankUnfed) {
            return Ok(Some(Arc::clone(fed)));
        }
        Ok(match self.native_constants_at(None, va, len)? {
            ConstantsAt::Copy(copy) if Self::native_unwritten(va, len).is_none() => Some(copy),
            _ => None,
        })
    }

    pub(super) fn native_bank(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, block: Option<TitleCbv>, bank: usize,
    ) -> Result<u64, Failure> {
        let Some(block) = block else { return zero_cb().map(|(_, gpu)| *gpu).ok_or_else(|| Site::ZeroCbv.into()) };
        let span = pass.meta.cbv_banks[bank];
        let block = block.for_bank(pass.meta.plan.bank_exact[bank]);
        let (reach, min) = (pass.meta.plan.bank_reach(span), pass.meta.plan.bank_min[bank]);
        let (va, len) = (block.va(), u64::from(block.bytes()));
        let fed = Self::native_fed(rec, pass, va, len, Who::TableCbv, Site::BankUnfed).ok();
        if let Some(fed) = fed
            && native_bank_in_place(fed, block, reach, min)
        {
            point.note_span(va, len);
            return Ok(fed.gpu(va));
        }
        if span.promotion.is_some() && let Some(copy) = fed
            && heapfeed::may_hold_gpu_write(va, len)
        {
            heapfeed::note_fed_snapshot(va, len);
            point.carded |= 1 << point.group;
            point.cards.push(CardCopy { bank, copy: Arc::clone(copy), block, reach, min });
            return Ok(0);
        }
        let (now, card) = match self.native_constants_at(fed, va, len)? {
            ConstantsAt::Copy(copy) if native_bank_in_place(&copy, block, reach, min) => {
                let gpu = copy.gpu(va);
                point.hold(HeldCopy::new(&copy, va, len, HeldUse::Constants));
                return Ok(gpu);
            }
            ConstantsAt::Copy(copy) => match Self::native_unwritten(va, len) {
                Some(now) => (now, None),
                None => (None, Some(copy)),
            },
            ConstantsAt::Title { now } => (now, None),
        };
        if let Some(copy) = card {
            point.carded |= 1 << point.group;
            point.cards.push(CardCopy { bank, copy, block, reach, min });
            return Ok(0);
        }
        let (bytes, dwords) = (block.bytes().min(reach), reach.div_ceil(4));
        point.wants.push(WantedCopy { by: WantedBy::Bank(bank), address: va, bytes, dwords, now });
        Ok(0)
    }

    pub(super) fn native_bound(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, head: Head, at: usize,
        capture: Capture, confirmed: Option<&mut ConfirmedCopies>,
    ) -> Result<Bound, Failure> {
        let (binding, (source, kind)) = (&pass.meta.bindings[at], pass.meta.routes[at]);
        let kind = kind.ok_or(Site::MissingRoute)?;
        if let Some(slot) = head.slot {
            let Some((bytes, stride)) = Self::pc_slot_size(slot) else { return Ok(pass.null(kind)) };
            if slot.owns_zero_tail() && !slot.live(bytes) {
                return Err(Fallback::OwnerChanged.into());
            }
            let policy = pass.meta.raw_read_policy(at);
            match Self::pc_slot_why(rec, pass, slot, kind, binding, policy, (bytes, stride)) {
                Ok(bound) => {
                    if bound.valid {
                        let tail = if policy.zero_tail { 16 } else { 0 };
                        point.note_span(slot.address, u64::from(bound.byte_length.max(slot.bytes)) + tail);
                    }
                    return Ok(bound);
                }
                Err(why) => {
                    if slot.is_constant() && (why.reason == Fallback::Bounds || kind == ViewKind::RawBuffer && policy.zero_tail) {
                        let Some(block) = TitleCbv::new(slot.address, slot.bytes) else { return Ok(pass.null(kind)) };
                        return self.native_constants(point, rec, pass, block, at, None);
                    }
                    if kind != ViewKind::RawBuffer || slot.is_constant()
                        || (!policy.zero_tail && bytes >= policy.srv_min)
                    {
                        return Err(why);
                    }
                    let len = u64::from(bytes);
                    let fed = Self::native_fed(rec, pass, slot.address, len, Who::TableSrv, Site::NoFedSpan)?;
                    point.note_span(slot.address, len);
                    let bound = Self::native_exact_srv(rec, pass, fed, (slot.address, len, stride), policy)?;
                    note_exact_srv(&mut rec.work, policy, len);
                    return Ok(bound);
                }
            }
        }
        if head.record == 0 {
            if let Some(index) = head.index() && let Capture::Own(read) = capture {
                let generation = pass.pc.published().checked_generation(index).ok_or(Site::Recheck)?;
                point.note_generation(read as usize, generation);
            }
            rec.work[NULL_NO_RECORD] += 1;
            return Ok(pass.null(kind));
        }
        if head.ring_exact() && head.exact_raw(pass.pc).is_none() {
            return Err(Fallback::OwnerChanged.into());
        }
        if head.holds_constant() {
            let exact = if let Some(index) = head.index() {
                point.capture_snapshot(pass.pc.published(), index, head.record, capture)?
                    .filter(|fact| fact.has(Fact::CONSTANT))
                    .and_then(|fact| fact.raw.at(false).map(|(id, bias)| ExactRaw { id, bias, owner: fact.owner }))
            } else {
                head.exact_raw(pass.pc)
            };
            return match head.constant() {
                Some(block) => self.native_constants(point, rec, pass, block, at, exact),
                None => Ok(pass.null(kind)),
            };
        }
        let Some(index) = head.index() else { return self.native_placed(point, rec, pass, head, at) };
        let Shown { fact, generation, settled } = Self::native_shown(point, pass, index, head.record, rec.producer)?;
        match capture {
            Capture::None => {}
            Capture::Own(read) => {
                if settled {
                    point.note_generation(read as usize, generation);
                }
            }
            Capture::Alias(read) => {
                if settled && !point.generation_matches(read as usize, generation) {
                    return Err(Site::Recheck.into());
                }
            }
        }
        if fact.has(Fact::ENDED) {
            return Ok(pass.null(kind));
        }
        if settled && !pass.host.shows_record(index, head.record) {
            return Err(Site::Recheck.into());
        }
        if fact.has(Fact::CONSTANT) {
            let exact = fact.raw.at(false).map(|(id, bias)| ExactRaw { id, bias, owner: fact.owner });
            return match TitleCbv::new(fact.address, fact.byte_length) {
                Some(block) => self.native_constants(point, rec, pass, block, at, exact),
                None => Ok(pass.null(kind)),
            };
        }
        let handle = pass.pc.pool().title_view(index, kind).map_err(|_| Site::PoolPartition)?;
        let unordered = kind.is_uav();
        let buffer = fact.has(Fact::BUFFER);
        if fact.has(Fact::COUNTED) {
            return Err(if buffer { Site::CountedBuf } else { Site::OtherShape }.into());
        }
        let stores = if unordered { pass.stores_to(source, binding.key.array_element) } else { None };
        let mut used = ViewUse {
            index, record: head.record, generation, shows: Shows::Itself, texture: !buffer, stores, unordered, settled,
        };
        if !buffer {
            if fact.has(Fact::PLACED) {
                if !placed_admissible(pass.host, index, fact.address) {
                    return Err(Site::StalePlaced.into());
                }
                used.shows = Shows::Placed(fact.address);
            }
            point.note_use(at, used);
            return Ok(Bound::pooled(handle, 0, 0, 0));
        }
        if native_wants_halves(binding) && fact.has(Fact::HALVED) {
            return Err(Site::HalfTwin.into());
        }
        let aliased = native_aliased(&fact, kind);
        let shown = Bound::pooled(handle, pass.pc.shift(index), fact.byte_length, fact.stride);
        if fact.has(Fact::NULL) || fact.has(Fact::UNSIZED) {
            used.texture = fact.has(Fact::UNSIZED);
            if used.texture && declares_stores(&used) && crate::heapfeed::p3::records_gpu_writes() {
                return Err(Fallback::P3Store.into());
            }
            point.note_use(at, used);
            return Ok(if aliased { pass.null(kind) } else { shown });
        }
        let len = u64::from(fact.byte_length);
        let policy = pass.meta.raw_read_policy(at);
        let held;
        let copy = if fact.has(Fact::FED) {
            let who = if unordered { Who::TableUav } else { Who::TableSrv };
            let fed = Self::native_fed(rec, pass, fact.address, len, who, Site::NoFedSpan)?;
            if declares_stores(&used) && Self::native_declares()
                && (heapfeed::p3::records_gpu_writes() || heapfeed::overlaps_cpu_constants(fact.address, len))
            {
                let slot = match source {
                    PcBindingSourceDesc::TableEntry { table_slot, .. }
                    | PcBindingSourceDesc::TableEntryRawAlias { table_slot, .. }
                    | PcBindingSourceDesc::TableDynamicArray { table_slot, .. } => table_slot,
                    _ => return Err(Fallback::ExternalRoot.into()),
                };
                let can_store = pass.can_store(source, binding.key.array_element);
                point.declares.push(PendingStore { address: fact.address, len, binding: StoreBinding::Table { slot, can_store } });
            }
            point.note_span(fact.address, len);
            if kind == ViewKind::RawBuffer && policy.zero_tail && aliased {
                if let Some((id, bias)) = fact.raw.at(false)
                    && let Some(bound) = Self::native_certified_srv(pass, binding, fed, ExactRaw { id, bias, owner: fact.owner },
                        (fact.address, len, fact.stride))
                {
                    point.hold(HeldCopy::new(fed, fact.address, len, HeldUse::TableRead));
                    rec.work[Z1_PUBLISHED_EXACT] += 1;
                    return Ok(bound);
                }
                return Self::native_exact_srv(rec, pass, fed, (fact.address, len, fact.stride), policy);
            }
            let view = (fed.as_ref(), fact.address, len, fact.stride);
            if !unordered && let Some(window) = Self::pc_fed_srv(&mut rec.slots, pass, binding, kind, view, policy) {
                rec.work[SLOT_WINDOW_SRV] += 1;
                return Ok(window);
            }
            Some(fed)
        } else {
            used.shows = Shows::Copied(UsedCopy { owner: fact.owner, address: fact.address, len });
            let stored = declares_stores(&used);
            let seen = Confirmed { record: head.record, owner: fact.owner, list: pass.list.id(), views: rec.stamps.views };
            if !stored && (!aliased || fact.raw.known()) && match confirmed.as_ref() {
                Some(copies) => copies.holds(seen),
                None => false,
            } {
                rec.work[COPY_CONFIRMED] += 1;
                None
            } else {
                held = self.native_copy(&used)?;
                if stored && held.uploaded() {
                    return Err(Site::NonfedUav.into());
                }
                if let Some(copies) = confirmed {
                    copies.note(seen);
                }
                Some(&held)
            }
        };
        point.note_use(at, used);
        let bound = if aliased && policy.zero_tail && kind == ViewKind::RawBuffer {
            if let Some((id, raw_bias)) = fact.raw.at(false) {
                if raw_bias != 0 && binding.metadata.raw_bias.is_none() {
                    return Err(Fallback::NoBias.into());
                }
                rec.work[Z1_PUBLISHED_EXACT] += 1;
                Bound { id, raw_bias, byte_length: fact.byte_length & !3, stride: fact.stride,
                    valid: true, lasting: Lasting::List(Listed::RawAlias), ..pass.null(kind) }
            } else {
                let copy = copy.ok_or(Site::CopiedSrv)?;
                Self::native_exact_srv(rec, pass, copy, (fact.address, len, fact.stride), policy)?
            }
        } else if aliased {
            Self::native_alias(rec, pass, (index, head.record, generation, &fact), copy, kind, binding, policy)?
        } else {
            rec.work[Z1_PUBLISHED_EXACT] += u64::from(kind == ViewKind::RawBuffer && policy.zero_tail);
            shown
        };
        rec.work[SHORT_SRV_KEPT] += u64::from(kind == ViewKind::RawBuffer && len < u64::from(policy.srv_min));
        Ok(bound)
    }

    fn native_shown(point: &mut Point, pass: &Pass<'_>, index: u32, record: u64, producer: bool) -> Result<Shown, Failure> {
        let published = pass.pc.published();
        match published.snapshot(index, record) {
            PublishedSnapshot::Ready(fact, generation) => {
                #[cfg(test)]
                if broken(Break::UnsettledOnce) {
                    BREAK.set(Break::None);
                    point.unsettled |= 1 << point.group;
                    return Ok(Shown { fact, generation: 0, settled: false });
                }
                return Ok(Shown { fact, generation, settled: true });
            }
            PublishedSnapshot::Raced => return Err(Site::Recheck.into()),
            PublishedSnapshot::Missing(_) => {}
        }
        if producer { return Err(Site::NoFact.into()); }
        let (fact, settled) = pass.host.settle_for_draw(index, record).ok_or(Site::NoFact)?;
        if settled {
            let (fact, generation) = published.versioned(index, record).ok_or(Site::Recheck)?;
            return Ok(Shown { fact, generation, settled });
        }
        point.unsettled |= 1 << point.group;
        Ok(Shown { fact, generation: 0, settled })
    }

    fn native_placed(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, head: Head, at: usize,
    ) -> Result<Bound, Failure> {
        let (binding, (_, kind)) = (&pass.meta.bindings[at], pass.meta.routes[at]);
        if let Some((va, bytes)) = head.listed_constant() {
            return match TitleCbv::new(va, bytes) {
                Some(block) => self.native_constants(point, rec, pass, block, at, head.exact_raw(pass.pc)),
                None => Ok(pass.null(kind.ok_or(Site::MissingRoute)?)),
            };
        }
        let policy = pass.meta.raw_read_policy(at);
        if kind != Some(ViewKind::RawBuffer) || native_wants_halves(binding) || binding.metadata.byte_length.is_none() {
            return Err(Site::NoTitleIndex.into());
        }
        let (entry, generation) = head.words();
        let (copy, address, len, stride) = if let Some(view) = PlacedSrv::at_record(entry, generation) {
            let (copy, address, len) = view.copy().ok_or(Site::NoTitleIndex)?;
            (copy, address, len, view.typed_stride().unwrap_or_else(|| view.stride()))
        } else if head.past_index >= HEAD_EXACT && policy.zero_tail {
            let view = head.resolve().ok_or(Site::NoTitleIndex)?;
            if !matches!(view, View::Placed(false, ..)) || !view.is_buffer() {
                return Err(Site::NoTitleIndex.into());
            }
            let (copy, address, len) = buffer_copy(&view).ok_or(Site::NoTitleIndex)?;
            let stride = typed_buffer_stride(&view).unwrap_or_else(|| crate::descriptor::host::view_extent(&view)[1]);
            (copy, address, len, stride)
        } else {
            return Err(Site::NoTitleIndex.into());
        };
        if policy.zero_tail && let Some(exact) = head.exact_raw(pass.pc)
            && let Some(bound) = Self::native_certified_srv(pass, binding, &copy, exact, (address, len, stride))
        {
            point.hold(HeldCopy::new(&copy, address, len, HeldUse::TableRead).exact(exact.id));
            rec.work[Z1_PUBLISHED_EXACT] += 1;
            return Ok(bound);
        }
        if copy.fed() {
            let fed = Self::native_fed(rec, pass, address, len, Who::TableSrv, Site::NoTitleIndex)?;
            let window = Self::pc_fed_srv(&mut rec.slots, pass, binding, ViewKind::RawBuffer, (fed, address, len, stride), policy);
            point.note_span(address, len);
            if let Some(window) = window { return Ok(window); }
            if policy.zero_tail || len < u64::from(policy.srv_min) {
                let bound = Self::native_exact_srv(rec, pass, fed, (address, len, stride), policy)?;
                note_exact_srv(&mut rec.work, policy, len);
                return Ok(bound);
            }
            return Err(Site::NoTitleIndex.into());
        }
        let bound = if policy.zero_tail || len < u64::from(policy.srv_min) {
            let bound = Self::native_exact_srv(rec, pass, &copy, (address, len, stride), policy)?;
            note_exact_srv(&mut rec.work, policy, len);
            bound
        } else {
            Self::native_raw(pass, binding, &copy, (address, len, stride), false, Site::NoTitleIndex)?
        };
        point.hold(HeldCopy::new(&copy, address, len, HeldUse::TableRead));
        Ok(bound)
    }

    fn native_certified_srv(
        pass: &Pass<'_>, binding: &PcPassBinding, copy: &Shadow, exact: ExactRaw,
        (address, len, stride): (u64, u64, u32),
    ) -> Option<Bound> {
        if !exact.matches_owner(copy.id()) || exact.bias != 0 && binding.metadata.raw_bias.is_none() {
            return None;
        }
        let offset = copy.offset_in(address)?;
        let bytes = raw_bytes(len, offset, copy.resource_width());
        if len > copy.left(address) || u64::from(bytes) != len & !3 || bytes == 0 || !offset.is_multiple_of(4) || u64::from(exact.bias) != offset % 16 {
            return None;
        }
        Some(Bound {
            id: exact.id, raw_bias: exact.bias, byte_length: bytes, stride,
            valid: true, lasting: Lasting::List(Listed::RawAlias), ..pass.null(ViewKind::RawBuffer)
        })
    }

    fn native_exact_srv(
        rec: &mut PcRecorder, pass: &Pass<'_>, copy: &Shadow, (address, len, stride): (u64, u64, u32), policy: RawReadPolicy,
    ) -> Result<Bound, Failure> {
        let offset = copy.buffer_offset(address);
        let width = copy.resource_width();
        if !offset.is_multiple_of(4) || raw_bytes(len, offset, width) == 0 {
            rec.work[RAW_NULL] += 1;
            return Ok(pass.null(ViewKind::RawBuffer));
        }
        let place = (&copy.buffer, offset, width, Some(copy.id()));
        let creates = rec.slots.raw_creates;
        let bound = Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, (address, len | TYPED_VIEW), place, len, false)
            .map_err(|_| Site::NoTitleIndex)?;
        rec.work[Z1_TRANSIENT_CREATES] += u64::from(policy.zero_tail) * (rec.slots.raw_creates - creates);
        Ok(Bound { stride, ..bound })
    }

    fn native_alias(
        rec: &mut PcRecorder, pass: &Pass<'_>, (index, record, generation, fact): (u32, u64, u64, &Fact), copy: Option<&Arc<Shadow>>, kind: ViewKind,
        binding: &PcPassBinding, policy: RawReadPolicy,
    ) -> Result<Bound, Failure> {
        if fact.has(Fact::FED) && let Ok(window) = Self::native_alias_window(pass, fact, kind, binding, policy) {
            return Ok(window);
        }
        let place = (fact.address, u64::from(fact.byte_length));
        let raw = if fact.raw.known() {
            fact.raw
        } else {
            let copy = copy.ok_or(Site::CopiedSrv)?;
            if rec.producer { return Err(Site::ProducerAlias.into()); }
            let raw = pass.host.raw_beside(index, record, generation, copy, place);
            if !raw.known() {
                return Self::native_alias_listed(rec, pass, copy, place, fact.stride, kind, binding);
            }
            raw
        };
        let Some((id, raw_bias)) = raw.at(kind.is_uav()) else { return Ok(pass.null(kind)) };
        if raw_bias != 0 && binding.metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        let exact = Bound { id, raw_bias, byte_length: fact.byte_length & !3, stride: fact.stride, ..pass.null(kind) };
        Ok(Bound { valid: true, lasting: Lasting::List(Listed::RawAlias), ..exact })
    }

    fn native_alias_listed(
        rec: &mut PcRecorder, pass: &Pass<'_>, copy: &Arc<Shadow>, (address, len): (u64, u64), stride: u32, kind: ViewKind,
        binding: &PcPassBinding,
    ) -> Result<Bound, Failure> {
        let backing = (Copied::Held(copy), address, len);
        let bound = Self::pc_raw_alias(&mut rec.raws, &mut rec.slots, rec.stamps, pass, Some(&backing), stride, kind)
            .map_err(|_| Site::NonfedRaw)?;
        if bound.raw_bias != 0 && binding.metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        crate::pc_bindless::emit::note_settled(crate::pc_bindless::emit::Settled::AliasListed);
        Ok(bound)
    }

    fn native_alias_window(
        pass: &Pass<'_>, fact: &Fact, kind: ViewKind, binding: &PcPassBinding, policy: RawReadPolicy,
    ) -> Result<Bound, Failure> {
        let fed = crate::heapfeed::copy_holding(fact.address, 1).ok_or(Site::NoFedSpan)?;
        let offset = fed.buffer_offset(fact.address);
        let (at, raw_bias) = IdentityHeap::window_at(offset);
        let window = if kind.is_uav() { pass.pc.store_window(at) } else { pass.pc.fed_window(at) };
        let bytes = raw_bytes(u64::from(fact.byte_length), offset, fed.resource_width());
        let end = u64::from(raw_bias) + u64::from(bytes);
        if bytes == 0 || !raw_bias.is_multiple_of(4) {
            return Err(Site::ZeroOrUnaligned.into());
        }
        if binding.metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        let window = window.ok_or(Fallback::Bounds)?;
        let checked = kind == ViewKind::RawBuffer && binding.metadata.byte_length.is_some();
        if !policy.window_fits(u64::from(bytes), raw_bias, window.bytes, false) || !checked && end != window.bytes {
            return Err(Fallback::Bounds.into());
        }
        if kind.is_uav() && raw_bias > STORE_BIAS_MAX {
            return Err(Fallback::NoBias.into());
        }
        Ok(Bound::pooled(window.handle, raw_bias, bytes, fact.stride))
    }

    pub(super) fn native_copy(&mut self, used: &ViewUse) -> Result<Arc<Shadow>, Failure> {
        let Shows::Copied(place) = used.shows else { return Err(Site::CopiedSrv.into()) };
        if let Some(copy) = self.memo.find(place.address, place.len, Asker::TableView).filter(|copy| copy.id() == place.owner) {
            return Ok(Arc::clone(copy));
        }
        let view = Head { record: used.record, ..Head::default() }.resolve().ok_or(Site::LegacyResolve)?;
        let (copy, ..) = buffer_copy(&view).filter(|(copy, ..)| copy.id() == place.owner).ok_or(Site::CopiedSrv)?;
        Ok(copy.shared())
    }
}

fn native_bank_in_place(copy: &Shadow, block: TitleCbv, reach: u32, min: u32) -> bool {
    bank_fits(copy.gpu(block.va()), block.bytes(), copy.resource_width().saturating_sub(copy.buffer_offset(block.va())), reach, min)
}

fn bank_fits(gpu: u64, logical: u32, readable: u64, reach: u32, min: u32) -> bool {
    gpu != 0 && gpu.is_multiple_of(256) && logical >= min && readable >= u64::from(reach)
        && gpu.checked_add(u64::from(reach)).is_some()
}

fn native_wants_halves(binding: &PcPassBinding) -> bool {
    binding.key.shape == PcResourceShape::BufferTyped && binding.key.comp_type == PcComponentType::U32
}

fn native_aliased(fact: &Fact, kind: ViewKind) -> bool {
    fact.has(Fact::TYPED) && matches!(kind, ViewKind::RawBuffer | ViewKind::UavRawBuffer)
}

#[cfg(test)]
#[test]
fn pc_promoted_bank_requires_a_whole_last_row_and_an_aligned_live_address() {
    let block = TitleCbv::new(0x1000, 20).unwrap().for_bank(true);
    assert_eq!(block.bytes(), 20);
    assert!(!bank_fits(0x1000, block.bytes(), 256, 32, 32));
    assert!(bank_fits(0x1000, 32, 32, 32, 32));
    assert!(!bank_fits(0x1010, 32, 32, 32, 32));
    assert!(!bank_fits(0x1000, 32, 31, 32, 32));
    assert!(!bank_fits(0, 32, 32, 32, 32));
    assert!(!bank_fits(u64::MAX - 255, 256, 256, 256, 256));
}
