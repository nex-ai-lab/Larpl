use super::resolve::{
    CullCursor, CullShape, InstancedParams, Materials, Passes, StaticDraw, descriptor_index,
    direct_leaf, is_mesh_program, mask_admits, split_tail, transform_row,
};
use super::segment::{Arena, Draw, Fence, MAX_STATIC_DRAWS, Worker};
use super::verify::{Source, observing};
use super::*;

const RUNS_PER_PUBLISH: u64 = 256;
const SPLIT_EVERYTHING: u32 = 6;
const WHOLE_SLOT: u8 = 8;
const SPLIT_SLOT: u8 = 12;
const SET_BOUNDS_SIZE: usize = 0x20;

#[derive(Clone, Copy)]
struct SetShape {
    single: bool,
    plain_techniques: bool,
}

thread_local! {
    static WORKER_ARENA: Cell<*mut Arena> = const { Cell::new(std::ptr::null_mut()) };
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

fn worker_arena() -> *mut Arena {
    let held = WORKER_ARENA.get();
    if !held.is_null() {
        return held;
    }
    let made = Arena::allocate();
    WORKER_ARENA.set(made);
    made
}

pub(super) unsafe fn with_worker<H: Host>(
    h: H,
    mode: ProducerMode,
    run: impl FnOnce(&mut Worker<'_, H>),
) -> Result<(), Declined> {
    unsafe {
        let tls = h.tls();
        if BUSY.get() {
            return Err(Declined::List(Stat::lists_nested));
        }
        admits_context(h, tls, mode)?;
        let dry = mode == ProducerMode::Verify;
        let heap = h.sink().and_then(|sink| sink.view_heap());
        if heap.is_none() && !dry {
            h.totals()[Stat::decline_view_heap as usize].fetch_add(1, Relaxed);
            return Err(Declined::Counted);
        }
        BUSY.set(true);
        let mut worker = Worker {
            h,
            a: &mut *worker_arena(),
            tls,
            ctx: read(tls + tls_field::CONTEXT),
            heap: heap.unwrap_or_default(),
            dry,
        };
        worker.a.static_len = 0;
        worker.forget();
        run(&mut worker);
        worker.fence(Fence::End);
        BUSY.set(false);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Declined {
    List(Stat),
    Counted,
    Color,
}

unsafe fn admits_context<H: Host>(
    h: H,
    tls: usize,
    mode: ProducerMode,
) -> Result<(), Declined> {
    unsafe {
        let ctx: usize = read(tls + tls_field::CONTEXT);
        if mode == ProducerMode::Off || ctx == 0 || read::<u8>(tls + tls_field::INITIALIZED) == 0 {
            return Err(Declined::List(Stat::lists_without_context));
        }
        let callback: usize = read(ctx + ctx_field::DIRTY_CALLBACK);
        if callback != 0 && callback != h.image(rva::PUBLISH_CONSTANTS) {
            h.totals()[Stat::decline_list_callback as usize].fetch_add(1, Relaxed);
            let rva = callback.wrapping_sub(h.image(0)) as u64;
            if note_unknown(&UNKNOWN_CALLBACKS, rva) {
                tracing::warn!(
                    "mesh_producer: unknown dirty callback rva={rva:#x} keeps the title"
                );
            }
            return Err(Declined::Counted);
        }
        if read::<u8>(tls + tls_field::SETUP_PASS) != 0 {
            return Err(Declined::List(Stat::lists_setup));
        }
        if read::<usize>(ctx + ctx_state::FORCED_PIPELINE) != 0 {
            return Err(Declined::List(Stat::lists_forced_pipeline));
        }
        if read::<usize>(ctx + ctx_state::DEPTH_TARGET) == 0 {
            return Err(Declined::List(Stat::lists_without_depth));
        }
        if read::<u32>(ctx + ctx_state::TARGET_COUNT) != 0 && !mode.takes_color() {
            return Err(Declined::Color);
        }
        if h.worker_tables().visibility_mode(tls) != 0 {
            return Err(Declined::List(Stat::lists_visibility));
        }
        Ok(())
    }
}

pub(super) unsafe fn walk_list<H: Host>(h: H, mode: ProducerMode, call: &WalkCall) {
    unsafe {
        h.totals()[Stat::lists_seen as usize].fetch_add(1, Relaxed);
        if call.list == 0 || call.filter == 0 {
            h.walk_original(call);
            return;
        }
        let walked = with_worker(h, mode, |worker| {
            worker.add(Stat::lists_native, 1);
            worker.walk(call);
            worker.fence(Fence::End);
            worker.publish_stats();
        });
        if let Err(declined) = walked {
            if let Declined::List(reason) = declined {
                h.totals()[reason as usize].fetch_add(1, Relaxed);
            }
            h.walk_original(call);
        }
    }
}

pub(super) unsafe fn static_run<H: Host>(h: H, mode: ProducerMode, call: &StaticCall) {
    unsafe {
        let ran = with_worker(h, mode, |worker| {
            worker.add(Stat::static_runs_seen, 1);
            worker.run_static(call);
            if worker.a.counted(Stat::static_runs_seen) >= RUNS_PER_PUBLISH {
                worker.publish_stats();
            }
        });
        if ran.is_err() {
            h.static_original(call);
        }
    }
}

const fn mode_mask(mode: u32, phase: u32) -> u32 {
    match mode {
        0 => 0x4,
        1 if is_view_phase(phase) => 0x8000_0000,
        1 => 0x8,
        2 => 0x10,
        3 => 0x20,
        6 => 0x40,
        7 => 0x80,
        _ => 0,
    }
}

const fn is_view_phase(phase: u32) -> bool {
    matches!(phase, 0x15..=0x1c | 0x30 | 0x54 | 0x55)
}

const fn is_shadow_phase(phase: u32) -> bool {
    matches!(phase, 0x23 | 0x53 | 0x41..=0x52)
}

const fn uses_view_slot(phase: u32) -> bool {
    matches!(phase, 0x16..=0x1c | 0x30 | 0x55)
}

unsafe fn store_entry_view(filter: usize, entry: usize) {
    unsafe {
        let lod = read::<u16>(entry + 0x1e);
        let state = read::<u16>(entry + 0x1c);
        let packed = u32::from(read::<u16>(entry + 0x10));
        let kept = read::<u8>(filter + 0x19) & 0xc0;
        write(
            filter + 0x19,
            kept | lod as u8 & 0x1f | (lod >> 9) as u8 & 0x20,
        );
        let part = if lod >> 13 & 1 != 0 {
            lod >> 5 & 0xff
        } else {
            0xffff
        };
        write(filter + 0x1a, part);
        write(filter + 0x3c, (state >> 10) as u8 & 1);
        write(filter + 0x3d, (state >> 11) as u8 & 1);
        write(filter + 0x3e, u8::from(state & 0xc != 0));
        let low = packed & 0x1f;
        let high = packed >> 5;
        write(filter + 0x30, if low == 0x1f { u32::MAX } else { low });
        write(filter + 0x34, if high == 0x7ff { u32::MAX } else { high });
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct InstancedView {
    pub at: usize,
    pub phase: u32,
    pub view_slot: u32,
    pub mode: u32,
    pub mask: u32,
    pub lod_kind: u8,
    pub draws_main: bool,
    pub draws_extra: bool,
}

impl InstancedView {
    unsafe fn read(view: usize) -> Self {
        unsafe {
            Self {
                at: view,
                phase: read(view),
                view_slot: read(view + 0x4),
                mode: read(view + 0x10),
                mask: read(view + 0x18),
                lod_kind: read(view + 0x1c),
                draws_main: read::<u8>(view + 0x29) == 1,
                draws_extra: read::<u8>(view + 0x2a) == 1,
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InstancedRoute {
    Skip,
    Title(Stat),
    Draw { main: bool, near: bool },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct InstancedTraits {
    pub bits: u16,
    pub shade: u8,
    pub presence: u8,
    pub layout: u8,
    pub lods: u8,
    pub clip: u8,
    pub kind: u8,
    pub lod_bits: u16,
    pub instances: u32,
    pub second_pass: bool,
}

impl InstancedTraits {
    unsafe fn read(handler: usize) -> Self {
        unsafe {
            let second: usize = read(handler + 0x300);
            Self {
                bits: read(handler + 0x124),
                shade: read(handler + 0x123),
                presence: read(handler + 0x33d),
                layout: read(handler + 0x33c),
                lods: read(handler + 0x2d0),
                clip: read(handler + 0x2b8),
                kind: read(handler + 0x138),
                lod_bits: read(handler + 0x14),
                instances: read(handler + 0x228),
                second_pass: second != 0
                    && read::<usize>(second + 8) != 0
                    && read::<u16>(second + 0x2a) != 0,
            }
        }
    }

    const fn overrides_raster(&self) -> bool {
        self.bits & 0x8000 != 0
    }

    const fn binds_kind(&self) -> bool {
        self.kind == 8
    }

    const fn places_views(&self) -> bool {
        self.presence & 4 != 0
    }

    const fn may_split_all(&self) -> bool {
        self.bits & 0x440 == 0x440
    }

    pub(super) const fn splits_all(&self, view: &InstancedView) -> bool {
        self.may_split_all()
            && !matches!(view.phase, 0x12 | 0x2b | 0x56)
            && matches!(view.mode, 0 | 2)
    }

    pub(super) fn flags(&self) -> u8 {
        [
            (self.bits & 0x20 != 0, handler_flag::TRANSITION),
            (self.overrides_raster(), handler_flag::RASTER),
            (self.binds_kind(), handler_flag::KIND),
            (self.places_views(), handler_flag::VIEWS),
            (self.may_split_all(), handler_flag::SPLIT),
        ]
        .into_iter()
        .fold(0, |mask, (set, bit)| if set { mask | bit } else { mask })
    }

    pub(super) fn route(
        &self,
        view: &InstancedView,
        extra_active: impl FnOnce() -> bool,
    ) -> InstancedRoute {
        if self.presence & 2 != 0 || self.instances == 0 {
            return InstancedRoute::Skip;
        }
        let near_phase = matches!(view.phase, 0x12 | 0x13 | 0x56);
        let whole = (self.lod_bits & 0x7fff) as u32 >> (view.lod_kind & 0x1f) & 7 == 7;
        let near = near_phase && !whole;
        let near_whole = near_phase && whole;
        let layers = matches!(view.phase, 0x15 | 0x54);
        let replaced = if self.lods & 8 == 0 {
            near_whole && self.layout & 0x40 != 0 && !layers && view.phase != 0x59
        } else {
            !near && !layers && view.phase != 0x59
        };
        let only_extra = replaced && view.phase != 0x29;
        let extra = only_extra
            || self.lods & 4 != 0
                && view.mode == 3
                && !near
                && !layers
                && !matches!(view.phase, 0x29 | 0x59);
        if only_extra && view.mode != 3
            || near_whole && self.layout & 0x40 == 0
            || near && view.mode == 0 && self.layout & 0x80 == 0
        {
            return InstancedRoute::Skip;
        }
        if self.bits & 0x20 != 0 {
            return InstancedRoute::Title(Stat::decline_handler_barrier);
        }
        if extra && self.shade & 0x10 != 0 && view.draws_extra && extra_active() {
            return InstancedRoute::Title(Stat::decline_handler_flags);
        }
        if view.phase == 0x3c {
            return InstancedRoute::Title(Stat::decline_handler_phase);
        }
        let main = !only_extra && view.draws_main;
        if main && self.second_pass && is_shadow_phase(view.phase) {
            return InstancedRoute::Title(Stat::decline_handler_second_pass);
        }
        InstancedRoute::Draw {
            main,
            near: near_phase,
        }
    }
}

impl<H: Host> Worker<'_, H> {
    unsafe fn walk(&mut self, call: &WalkCall) {
        unsafe {
            let saved = self.h.enter_list();
            let filter = call.filter;
            let view = filter + filter_field::VIEW;
            let phase: u32 = read(read::<usize>(self.tls + tls_field::PHASE) + 0x1c);
            write(filter + 0x20, call.mode);
            write(filter + 0x1c, call.a5);
            write(filter + 0x24, call.phase_mask);
            write(filter + 0x10, phase);
            write(filter + 0x14, call.a6);
            write(filter + 0x18, 0xffu8);
            write(filter + 0x2c, call.a4);

            let required =
                read::<u32>(filter + filter_field::REQUIRED_MASK) | mode_mask(call.mode, phase);
            let excluded = read::<u32>(filter + filter_field::EXCLUDED_MASK);
            let required_flags = read::<u16>(filter + filter_field::REQUIRED_FLAGS);
            let excluded_flags = read::<u16>(filter + filter_field::EXCLUDED_FLAGS);
            let asks_kind = read::<u8>(filter + filter_field::ASKS_KIND) != 0;
            let predicate = read::<usize>(filter + filter_field::PREDICATE);
            let count = read::<i32>(call.list + 0x24).max(0) as usize;
            let mut previous = 0u16;
            let mut matched = false;

            for i in 0..count {
                let entry = || read::<usize>(call.list + 0x28) + ENTRY_SIZE * i;
                let mask = read::<u32>(entry() + 0x14);
                let flags = read::<u16>(entry() + 0x12);
                let handler = read::<usize>(entry() + 0x8);
                if mask & excluded != 0
                    || !mask & required != 0
                    || flags & excluded_flags != 0
                    || !flags & required_flags != 0
                    || handler == 0
                {
                    continue;
                }
                if !matched {
                    matched = true;
                    let mode_bit = 1u32.wrapping_shl(u32::from(read::<u8>(filter + 0x20))) & 0xff;
                    let phase_bits = (read::<u32>(filter + 0x24) & 0xff) << 8;
                    write(filter + 0x28, mode_bit | phase_bits);
                }
                if asks_kind {
                    let kind = self.kind_of(handler);
                    write(filter + 0x18, kind);
                    if kind < 4 {
                        continue;
                    }
                }
                if predicate != 0 {
                    let lod = u32::from(read::<u16>(entry() + 0x1e) & 0x1f).trailing_zeros();
                    let asked = PredicateEntry {
                        lod,
                        distance: read(entry() + 0x18),
                        handler,
                        flags: u32::from(flags),
                    };
                    self.leave_native(Fence::Predicate);
                    if !self.h.predicate(predicate, call, asked) {
                        continue;
                    }
                }
                let state = read::<u16>(entry() + 0x1c) & !1;
                let transition = read::<usize>(filter + filter_field::TRANSITION);
                if transition != 0 && previous != state {
                    self.leave_native(Fence::Transition);
                    self.h.transition(transition, call, previous, state);
                }
                store_entry_view(filter, entry());
                self.draw_handler(handler, view);
                previous = state;
            }
            let transition = read::<usize>(filter + filter_field::TRANSITION);
            if count != 0 && transition != 0 && previous != 0 {
                self.leave_native(Fence::Transition);
                self.h.transition(transition, call, previous, 0);
            }
            if saved != 1 {
                self.leave_native(Fence::End);
                self.h.leave_list(saved);
            }
        }
    }

    unsafe fn leave_native(&mut self, reason: Fence) {
        unsafe {
            self.fence(reason);
            self.forget();
        }
    }

    unsafe fn kind_of(&mut self, handler: usize) -> u8 {
        unsafe {
            let method: usize = read(read::<usize>(handler) + HANDLER_KIND_SLOT);
            if method == self.h.image(rva::HANDLER_KIND_BYTE) {
                return read(handler + HANDLER_KIND);
            }
            self.leave_native(Fence::Handler);
            self.h.handler_kind(method, handler)
        }
    }

    unsafe fn draw_handler(&mut self, handler: usize, view: usize) {
        unsafe {
            let vtable: usize = read(handler);
            let method: usize = read(vtable + HANDLER_DRAW_SLOT);
            let image = self.h.image(0);
            if method.wrapping_sub(image) != rva::INSTANCED_HANDLER {
                let rva = method.wrapping_sub(image);
                if let Some(known) = TITLE_DRAW_METHODS.iter().position(|&at| at == rva) {
                    self.add(Stat::title_methods, 1);
                    self.a.title_method_hits[known] += 1;
                } else {
                    self.add(Stat::unknown_handlers, 1);
                    note_unknown(&UNKNOWN_VTABLES, vtable.wrapping_sub(image) as u64);
                }
                self.in_title(|h| h.draw_entry(method, handler, view));
                return;
            }
            let traits = InstancedTraits::read(handler);
            let seen = InstancedView::read(view);
            let route = match traits.route(&seen, || {
                self.extra_batch_active(handler, 0)
                    || traits.second_pass
                        && (is_shadow_phase(seen.phase) || matches!(seen.phase, 0xa..=0xf))
                        && self.extra_batch_active(handler, 1)
            }) {
                InstancedRoute::Draw { .. }
                    if read::<u8>(self.tls + tls_field::TIME_SHIFTED) != 0
                        || read::<u8>(self.tls + tls_field::LOD_SUPPRESSION) != 0 =>
                {
                    InstancedRoute::Title(Stat::decline_handler_time)
                }
                InstancedRoute::Draw { .. }
                    if read::<u32>(self.tls + tls_field::REPLAY_KIND) == 5 =>
                {
                    InstancedRoute::Title(Stat::decline_handler_replay)
                }
                route => route,
            };
            match route {
                InstancedRoute::Skip => {}
                InstancedRoute::Title(reason) => {
                    self.add(reason, 1);
                    self.add(Stat::instanced_handlers_declined, 1);
                    self.note_flag_decline(&traits, reason);
                    self.in_title(|h| h.draw_entry(method, handler, view));
                }
                InstancedRoute::Draw { main, near } => {
                    self.add(Stat::instanced_handlers_native, 1);
                    self.a.observer.begin(Source::Instanced);
                    self.holds_submission(true);
                    self.draw_instanced(handler, &traits, &seen, main, near);
                    self.holds_submission(false);
                    if self.dry {
                        self.add(Stat::verify_handlers, 1);
                        self.compare(|h| h.draw_entry(method, handler, view));
                    } else {
                        self.submit_if_due();
                    }
                }
            }
        }
    }

    fn note_flag_decline(&self, traits: &InstancedTraits, reason: Stat) {
        let mask = match reason {
            Stat::decline_handler_barrier => traits.flags(),
            Stat::decline_handler_flags => traits.flags() | handler_flag::EXTRA_PASS,
            _ => return,
        };
        self.h.flag_declines()[usize::from(mask)].fetch_add(1, Relaxed);
    }

    unsafe fn bind_object(
        &mut self,
        handler: usize,
        traits: &InstancedTraits,
        view: &InstancedView,
    ) {
        unsafe {
            let (h, ctx) = (self.h, self.ctx);
            if traits.overrides_raster() {
                self.add(Stat::native_flag_raster, 1);
                h.set(TitleSetting::OverrideRaster {
                    view_phase: is_view_phase(view.phase),
                    view: view.at,
                });
            }
            if traits.binds_kind() {
                self.add(Stat::native_flag_kind, 1);
            }
            if self.dry || !(traits.overrides_raster() || traits.binds_kind()) {
                return;
            }
            let object = h.find_object(read(handler + 0x100));
            let maps = if object == 0 { 0 } else { read(object + 0x60) };
            if traits.overrides_raster() {
                h.set(TitleSetting::ObjectMaps { ctx, maps });
            }
            if traits.binds_kind() {
                h.set(TitleSetting::KindMaps { ctx, maps });
            }
            self.forget();
        }
    }

    unsafe fn walk_split(
        &mut self,
        handler: usize,
        traits: &InstancedTraits,
        view: &InstancedView,
    ) {
        unsafe {
            let at = self.tls + tls_field::TECHNIQUE_RULE;
            let rule: u32 = read(at);
            let allowed = || read::<u8>(self.h.image(rva::SPLIT_ALLOWED)) == 1;
            if traits.splits_all(view) && allowed() {
                self.add(Stat::native_flag_split, 1);
                write(at, SPLIT_EVERYTHING);
            }
            self.walk_lods(handler, traits, view);
            write(at, rule);
        }
    }

    unsafe fn in_title(&mut self, run: impl FnOnce(H)) {
        unsafe {
            self.fence(Fence::Handler);
            BUSY.set(false);
            run(self.h);
            BUSY.set(true);
            self.a = &mut *worker_arena();
            self.forget();
        }
    }

    unsafe fn compare(&mut self, run: impl FnOnce(H)) {
        unsafe {
            let h = self.h;
            observing(&raw mut self.a.observer, || run(h));
            self.add(Stat::verify_skipped, u64::from(self.a.observer.is_lost()));
            for (stat, amount) in self.a.observer.settle() {
                self.add(stat, amount);
            }
        }
    }

    unsafe fn draw_instanced(
        &mut self,
        handler: usize,
        traits: &InstancedTraits,
        view: &InstancedView,
        main: bool,
        near: bool,
    ) {
        unsafe {
            let h = self.h;
            h.set(TitleSetting::NoTransform);
            self.bind_object(handler, traits, view);
            h.set(TitleSetting::LayerBits(u32::from(traits.bits as u8 >> 3)));
            h.set(TitleSetting::ObjectWord(read(handler + 0xc0)));
            let mirrored = traits.lod_bits & 0x8000 != 0;
            if mirrored {
                h.set(TitleSetting::Mirrored(1));
            }
            let masked = !near && read::<usize>(handler + 0x2e0) != 0;
            if traits.layout & 3 != 0 {
                let mask = if masked { handler + 0x2e0 } else { 0 };
                write(self.tls + tls_field::MASK_VIEW, mask);
            }
            if traits.layout & 6 != 0 {
                write(self.tls + tls_field::FADE_VIEW, handler + 0x2f0);
            }
            if traits.places_views() {
                self.add(Stat::native_flag_views, 1);
                if !self.dry {
                    self.place_handler_views(handler, traits.instances);
                }
            }
            if main {
                self.walk_split(handler, traits, view);
            }
            if traits.layout & 3 != 0 && masked {
                write(self.tls + tls_field::MASK_VIEW, 0usize);
            }
            if traits.layout & 6 != 0 {
                write(self.tls + tls_field::FADE_VIEW, 0usize);
            }
            if traits.overrides_raster() {
                h.set(TitleSetting::RestoreRaster);
            }
            if mirrored {
                h.set(TitleSetting::Mirrored(0));
            }
            h.set(TitleSetting::ObjectTag(read::<u16>(handler + 0x118).into()));
            if main && !self.dry {
                self.set_topology(4);
            }
        }
    }

    unsafe fn extra_batch_active(&self, handler: usize, pass: u32) -> bool {
        unsafe {
            let batch = self.layer_batch(handler, pass);
            batch != 0
                && read::<u8>(read::<usize>(batch) + 0x88) & 2 != 0
                && read::<u32>(batch + 0xa0) & 0x40_0000 != 0
        }
    }

    unsafe fn layer_batch(&self, handler: usize, pass: u32) -> usize {
        unsafe {
            let layer = self.h.worker_tables().layer(self.tls);
            for i in 0..read::<u32>(handler + 0x2b0) as usize {
                let batch: usize = read(handler + 0x160 + 8 * i);
                if batch != 0 {
                    let flags: u32 = read(batch + 0xa0);
                    if flags >> 25 == layer && flags >> 23 & 3 == pass {
                        return batch;
                    }
                }
            }
            0
        }
    }

    unsafe fn walk_lods(&mut self, handler: usize, traits: &InstancedTraits, view: &InstancedView) {
        unsafe {
            let batch = self.layer_batch(handler, 0);
            let models: usize = read(handler + 8);
            if batch == 0 || models == 0 {
                return;
            }
            let shared_batch: usize = read(batch);
            if read::<u8>(shared_batch + 0x88) & 2 == 0 {
                return;
            }
            let h = self.h;
            h.set(TitleSetting::Fade(read::<u8>(handler + 0x121).into()));
            h.set(TitleSetting::FadeKind(read::<u8>(handler + 0x120).into()));
            h.set(TitleSetting::Coverage(u32::from(traits.shade >> 2 & 1)));
            h.set(TitleSetting::Shade(
                f32::from(read::<u8>(handler + 0xc4)) * 0.003_921_569,
            ));
            let shape = SetShape {
                single: traits.clip & 0x40 != 0,
                plain_techniques: traits.places_views(),
            };
            let flags: u32 = read(batch + 0xa0);
            let first = (flags >> 15 & 0xf | 0x10).trailing_zeros();
            for lod in 0..4u32 {
                if flags >> (15 + lod) & 1 == 0 {
                    continue;
                }
                let lods: u64 = read(batch + 8 * (5 + lod as usize - first as usize));
                if flags & 0x40_0000 != 0 && lods == 0 {
                    continue;
                }
                let params = InstancedParams {
                    batch,
                    lod,
                    phase: view.phase,
                    view_slot: if uses_view_slot(view.phase) {
                        view.view_slot
                    } else {
                        0
                    },
                    ..Default::default()
                };
                self.draw_lod(models, params, lods, view.mask, shape);
            }
            h.set(TitleSetting::Opacity(1.0));
        }
    }

    unsafe fn draw_lod(
        &mut self,
        models: usize,
        mut params: InstancedParams,
        lods: u64,
        mask: u32,
        shape: SetShape,
    ) {
        unsafe {
            if !self.dry {
                self.bind_instances(read(params.batch));
            }
            let model: usize = read(models + 0x50 + 8 * params.lod as usize);
            if model == 0 {
                return;
            }
            let have = (params.lod as usize..4)
                .map(|lod| read::<u32>(models + 0x80 + 4 * lod))
                .find(|&bits| bits != 0)
                .unwrap_or(0);
            if !mask_admits(have & 0xfffe_ffff, mask) {
                return;
            }
            let group: usize = read(models + 0x10);
            let sets: usize = read(model);
            for i in 0..usize::from(read::<u16>(model + 8)) {
                let set: usize = read(sets + 8 * i);
                if set == 0 {
                    continue;
                }
                params.counter = 0;
                self.draw_set(set, group, &mut params, lods, mask, shape);
                params.accumulated += u32::from(read::<u16>(set + 0x36));
            }
        }
    }

    unsafe fn draw_set(
        &mut self,
        set: usize,
        group: usize,
        params: &mut InstancedParams,
        lods: u64,
        mask: u32,
        shape: SetShape,
    ) {
        unsafe {
            if mask >> 8 & u32::from(read::<u8>(set + 0x34)) == 0 {
                return;
            }
            let materials = Materials::new(self.tls, group, set);
            let geometries: usize = read(set + 8);
            let plain = (u8::from(read::<u16>(set + 0x14) != 0) | read::<u8>(set + 0x35)) & 1;
            let technique = if shape.plain_techniques { plain } else { 0 };
            let count = u32::from(read::<u16>(set + 0x36));
            let split_from = count.wrapping_sub(split_tail(set));
            let splits_all = read::<u32>(self.tls + tls_field::TECHNIQUE_RULE) == SPLIT_EVERYTHING;
            for i in 0..count {
                if let Some(material) = materials.admitted(i as usize, mask) {
                    let geometry: usize = read(geometries + 8 * i as usize);
                    let split = splits_all || !shape.single && split_from <= i;
                    if split {
                        let slot = SPLIT_SLOT + technique;
                        self.draw_material(material, geometry, params, lods, (slot, plain));
                    }
                    let slot = WHOLE_SLOT + technique;
                    self.draw_material(material, geometry, params, lods, (slot, plain));
                }
                params.counter += 1;
            }
        }
    }

    unsafe fn draw_material(
        &mut self,
        material: usize,
        geometry: usize,
        params: &InstancedParams,
        lods: u64,
        (slot, plain): (u8, u8),
    ) {
        unsafe {
            let shape = (slot >= SPLIT_SLOT, plain);
            let passes = self.passes(material, slot);
            for ordinal in 0..passes.count {
                let pass = self.enter_pass(material, &passes, ordinal);
                self.instanced_draw(&pass, geometry, params, shape, lods);
            }
            self.leave_pass();
        }
    }

    unsafe fn run_static(&mut self, call: &StaticCall) {
        unsafe {
            let planned = self.plan_static(call);
            match planned {
                Err(reason) => self.add(reason, 1),
                Ok(0) => self.add(Stat::static_runs_empty, 1),
                Ok(_) => {}
            }
            if self.dry {
                self.add(Stat::verify_static_runs, 1);
                self.a.observer.begin(Source::Static);
                match planned {
                    Ok(len) => self.expect_static(len),
                    Err(_) => self.a.observer.lose_track(),
                }
                self.compare(|h| h.static_original(call));
                return;
            }
            match planned {
                Ok(0) => {}
                Ok(1) if !self.h.static_single() => {
                    let planned = !self.names_one_geometry(call);
                    self.add(Stat::static_runs_single_planned, u64::from(planned));
                    self.in_title(|h| h.static_original(call));
                }
                Ok(len) => {
                    self.add(Stat::static_runs_single_native, u64::from(len == 1));
                    self.add(Stat::static_runs_native, 1);
                    self.holds_submission(true);
                    self.draw_static(len, self.names_geometry(call.set));
                    self.fence(Fence::End);
                    self.holds_submission(false);
                    self.submit_if_due();
                }
                Err(_) => self.in_title(|h| h.static_original(call)),
            }
        }
    }

    unsafe fn names_one_geometry(&self, call: &StaticCall) -> bool {
        unsafe {
            read::<u16>(call.set + 0x36) == 1
                || read::<i32>(self.tls + tls_field::ONLY_GEOMETRY) != -1
                || call.last.wrapping_sub(call.first) == 1
        }
    }

    unsafe fn names_geometry(&self, set: usize) -> bool {
        unsafe {
            read::<i8>(set + 0x31) < 0 && read::<usize>(self.h.image(rva::SPLIT_GEOMETRY)) != 0
        }
    }

    unsafe fn plan_static(&mut self, call: &StaticCall) -> Result<usize, Stat> {
        unsafe {
            let tls = self.tls;
            let set = call.set;
            if call.mask >> 8 & u32::from(read::<u8>(set + 0x34)) == 0 {
                return Ok(0);
            }
            let single = read::<u16>(set + 0x36) == 1;
            let range = match read::<i32>(tls + tls_field::ONLY_GEOMETRY) {
                _ if single => 0..1,
                -1 => call.first..call.last,
                only => only..only.saturating_add(1),
            };
            if range.is_empty() && !self.dry {
                return Ok(0);
            }
            if range.len() == 1 {
                self.add(Stat::static_runs_single_raw, 1);
                if !self.dry && !self.h.static_single() {
                    return Ok(1);
                }
            }
            let hooked = [
                tls_field::MATERIAL_FILTER,
                tls_field::GEOMETRY_FILTER,
                tls_field::DRAW_NOTIFIER,
                tls_field::DRAW_NOTIFIER + 8,
                tls_field::DRAW_NOTIFIER_ARGS,
                tls_field::SPLIT_DRAWS,
            ]
            .iter()
            .any(|&at| read::<usize>(tls + at) != 0);
            if hooked || read::<u32>(tls + tls_field::DRAW_NOTIFIER_ARGS + 8) != 0 {
                return Err(Stat::decline_static_callback);
            }
            if call.technique != 0 {
                return Err(Stat::decline_static_technique);
            }
            let bounds: usize = read(set + 0x18);
            let mut culler: usize = if bounds == 0 {
                0
            } else {
                read(tls + tls_field::GEOMETRY_CULLER)
            };
            if culler != 0 {
                if !rva::GEOMETRY_CULLERS
                    .map(|at| self.h.image(at))
                    .contains(&culler)
                {
                    note_unknown(&UNKNOWN_CULLERS, culler.wrapping_sub(self.h.image(0)) as u64);
                    return Err(Stat::decline_static_culler);
                }
                match self.h.cull(culler, bounds) {
                    0 => return Ok(0),
                    2 => culler = 0,
                    _ if single => culler = 0,
                    _ => {}
                }
            }
            let hold = read::<u8>(tls + tls_field::HOLD_FLAGS);
            let flushes = read::<u8>(tls + tls_field::FLUSH_FLAGS) & 0x30 != 0;
            let materials = Materials::new(tls, call.group, set);
            let geometries: usize = read(set + 8);
            let mut cursor = CullCursor::read(self.h, tls);
            let mut len = 0;
            for i in range {
                let index = i as usize;
                let geometry: usize = read(geometries + 8 * index);
                let split = if single {
                    0
                } else {
                    read::<u32>(geometry + 0x30) & 0xc0
                };
                if split == 0x40
                    || culler != 0
                        && self.h.cull(culler, bounds + SET_BOUNDS_SIZE * (index + 1)) == 0
                {
                    continue;
                }
                let Some(material) = materials.admitted(index, call.mask) else {
                    continue;
                };
                let drawn = index + usize::from(split == 0x80);
                let geometry: usize = read(geometries + 8 * drawn);
                let passes = self.passes(material, 8);
                for ordinal in 0..passes.count {
                    if len == MAX_STATIC_DRAWS {
                        return Err(Stat::decline_static_state);
                    }
                    let found = self.resolve_static(material, &passes, ordinal, geometry, hold)?;
                    if found.culled {
                        if hold & 0xb8 != 8 || flushes {
                            return Err(Stat::decline_static_ring);
                        }
                        cursor.step(&found.cull);
                    } else if hold & 0x19 == 9 && self.h.submit_due(self.ctx) {
                        return Err(Stat::decline_static_ring);
                    }
                    self.a.statics[len] = StaticDraw {
                        index: drawn as u32,
                        ..found
                    };
                    len += 1;
                }
            }
            let fits = cursor.first <= read(tls + tls_field::CULL_LIMIT)
                && cursor.row <= 0x400
                && cursor.total <= MAX_RING_MESHLETS
                && cursor.count as usize <= MAX_SEGMENT_DRAWS;
            let culls = self.a.statics[..len].iter().any(|found| found.culled);
            let ring = CullCursor::read(self.h, tls).draw().0;
            let holds = (0..len).all(|at| {
                let StaticDraw { draw, culled, .. } = self.a.statics[at];
                let leaf = if culled { ring } else { draw.leaf };
                self.can_hold(&draw.inputs, leaf, draw.word_index)
            });
            if !holds {
                return Err(Stat::decline_static_state);
            }
            if culls
                && (!fits
                    || read::<usize>(tls + tls_field::CULL_INDICES) == 0
                    || self.h.submit_due(self.ctx))
            {
                return Err(Stat::decline_static_ring);
            }
            Ok(len)
        }
    }

    unsafe fn resolve_static(
        &mut self,
        material: usize,
        passes: &Passes,
        ordinal: u32,
        geometry: usize,
        hold: u8,
    ) -> Result<StaticDraw, Stat> {
        unsafe {
            let pass = self.enter_pass(material, passes, ordinal);
            let inputs = pass.inputs(self.ctx, None);
            self.leave_pass();
            let program = inputs.program;
            let meshlets: usize = read(geometry + 0x40);
            let routed = program_field::OTHER_STAGES[1..]
                .iter()
                .any(|&at| read::<usize>(program + at) != 0);
            if !is_mesh_program(program) || routed || meshlets == 0 {
                return Err(Stat::decline_static_program);
            }
            let count = read::<u32>(meshlets + 8) & 0x7fff;
            let culled = hold & 3 == 3 && read::<u8>(pass.pass + pass_field::FLAGS) & 0x10 != 0;
            let cull = if culled {
                let source: usize = read(self.tls + tls_field::TRANSFORM);
                let modes = self.h.image(rva::RASTER_CULL_MODES);
                let mode = read::<u8>(modes + 16 * usize::from(inputs.raster));
                let mode = 2
                    + u32::from(mode == 3)
                    + u32::from(hold >> 4 & 4)
                    + u32::from(read::<u8>(source + 0x714) ^ 1) * 8;
                CullShape {
                    mode: mode & 0xff,
                    descriptor: descriptor_index(self.h, read(meshlets)) & 0xff_ffff,
                    extended: read(self.tls + tls_field::EXTENDED_WORD),
                    meshlets: count,
                    row: transform_row(self.tls, material),
                }
            } else {
                CullShape::default()
            };
            let draw = Draw {
                inputs,
                leaf: direct_leaf(count),
                view: self.root_view(geometry),
                word: 0,
                word_index: pass.word_index(),
            };
            Ok(StaticDraw {
                draw,
                pass,
                geometry,
                index: 0,
                passes: *passes,
                culled,
                cull,
            })
        }
    }

    unsafe fn expect_static(&mut self, len: usize) {
        unsafe {
            let mut cursor = CullCursor::read(self.h, self.tls);
            for i in 0..len {
                let found = &self.a.statics[i];
                let mut draw = found.draw;
                if found.culled {
                    (draw.leaf, draw.word) = cursor.draw();
                    cursor.step(&found.cull);
                }
                self.a.observer.expect(&draw);
            }
        }
    }

    unsafe fn draw_static(&mut self, len: usize, names_geometry: bool) {
        unsafe {
            self.a.static_base = 0;
            self.a.static_len = len;
            let ring = CullCursor::read(self.h, self.tls).draw().0;
            for i in 0..len {
                let StaticDraw {
                    mut draw,
                    pass,
                    geometry,
                    index,
                    passes,
                    culled,
                    ..
                } = self.a.statics[i];
                write(self.tls + tls_field::GEOMETRY_INDEX, index);
                self.enter_pass(pass.material, &passes, pass.index - passes.first);
                self.bind_material(&pass);
                if names_geometry {
                    self.h.set(TitleSetting::GeometryIndex(index));
                }
                self.bind_geometry(geometry);
                if culled {
                    draw.leaf = ring;
                }
                let held = self.hold(&draw);
                debug_assert!(held, "the plan admits only draws a segment can hold");
                self.leave_pass();
            }
            self.fence(Fence::End);
            self.a.static_len = 0;
            self.set_topology(4);
        }
    }
}
