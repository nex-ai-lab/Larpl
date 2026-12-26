#[cfg(windows)]
pub use windows::install;

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::mem::transmute;
    use std::sync::atomic::{AtomicUsize, Ordering::Acquire};

    use larp_loader::{DetourError, MAX_DISPLACED, detour};

    use super::super::walk::{static_run, walk_list};
    use super::super::*;
    use crate::sga_record;
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };

    #[derive(Clone, Copy)]
    struct Native {
        base: usize,
        mode: ProducerMode,
        static_single: bool,
        diff_diag: bool,
        tables: WorkerTables,
    }

    static NATIVE: OnceLock<Native> = OnceLock::new();
    static PIXELS: PixelMemory = [const { AtomicU64::new(0) }; REMEMBERED_PIXELS];
    static DRAW_LIST: AtomicUsize = AtomicUsize::new(0);
    static STATIC_RUN: AtomicUsize = AtomicUsize::new(0);

    const DRAW_LIST_START: [u8; 19] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec,
        0x88, 0x00, 0x00, 0x00,
    ];
    const STATIC_RUN_START: [u8; 12] = [
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x78,
    ];
    const _: () = {
        assert!(DRAW_LIST_START.len() >= 5 && DRAW_LIST_START.len() <= MAX_DISPLACED);
        assert!(STATIC_RUN_START.len() >= 5 && STATIC_RUN_START.len() <= MAX_DISPLACED);
    };

    type DrawListFn = unsafe extern "win64" fn(usize, u32, u32, u32, u32, u32, usize, u32);
    type StaticRunFn = unsafe extern "win64" fn(usize, u32, i32, i32, usize, u32);

    macro_rules! title {
        ($host:expr, $rva:expr, fn($($ty:ty),*) $(-> $ret:ty)?, ($($arg:expr),*)) => {{
            let entry: unsafe extern "win64" fn($($ty),*) $(-> $ret)? =
                unsafe { transmute($host.base + $rva) };
            unsafe { entry($($arg),*) }
        }};
    }

    impl Host for Native {
        fn static_single(self) -> bool {
            self.static_single
        }

        fn diff_diag(self) -> bool {
            self.diff_diag
        }

        fn image(self, rva: usize) -> usize {
            self.base + rva
        }

        fn worker_tables(self) -> WorkerTables {
            self.tables
        }

        fn tls(self) -> usize {
            unsafe { crate::sync::current_title_tls_block() as usize }
        }

        fn totals(self) -> &'static Totals {
            &TOTALS
        }

        fn flag_declines(self) -> &'static FlagDeclines {
            &FLAG_DECLINES
        }

        fn title_method_hits(self) -> &'static TitleMethodHits {
            &TITLE_METHOD_HITS
        }

        fn sink(self) -> Option<&'static dyn MeshSink> {
            SINK.get().copied()
        }

        fn classify(self, program: PixelProgram) -> Option<PixelTraits> {
            let classify = CLASSIFIER.get()?;
            remembered(&PIXELS, program, classify)
        }

        unsafe fn walk_original(self, call: &WalkCall) {
            unsafe {
                let entry: DrawListFn = transmute(DRAW_LIST.load(Acquire));
                entry(
                    call.list,
                    call.mode,
                    call.phase_mask,
                    call.a4,
                    call.a5,
                    call.a6,
                    call.filter,
                    call.a8,
                )
            }
        }

        unsafe fn static_original(self, call: &StaticCall) {
            unsafe {
                let entry: StaticRunFn = transmute(STATIC_RUN.load(Acquire));
                entry(
                    call.set,
                    call.technique,
                    call.first,
                    call.last,
                    call.group,
                    call.mask,
                )
            }
        }

        unsafe fn enter_list(self) -> u32 {
            title!(self, rva::ENTER_LIST, fn(u32) -> u32, (0))
        }

        unsafe fn leave_list(self, saved: u32) {
            title!(self, rva::LEAVE_LIST, fn(u32), (saved))
        }

        unsafe fn predicate(self, function: usize, call: &WalkCall, entry: PredicateEntry) -> bool {
            unsafe {
                type Predicate =
                    unsafe extern "win64" fn(u32, u32, u32, u32, u32, f32, usize, u32) -> u8;
                let accepts: Predicate = transmute(function);
                accepts(
                    call.mode,
                    call.a5,
                    call.a6,
                    call.a8,
                    entry.lod,
                    entry.distance,
                    entry.handler,
                    entry.flags,
                ) != 0
            }
        }

        unsafe fn transition(self, function: usize, call: &WalkCall, from: u16, to: u16) {
            unsafe {
                type Transition = unsafe extern "win64" fn(u32, u32, u32, u32, u16, u16);
                let change: Transition = transmute(function);
                change(call.mode, call.a5, call.a6, call.a8, from, to)
            }
        }

        unsafe fn handler_kind(self, method: usize, handler: usize) -> u8 {
            unsafe {
                let kind: unsafe extern "win64" fn(usize) -> u8 = transmute(method);
                kind(handler)
            }
        }

        unsafe fn draw_entry(self, method: usize, handler: usize, view: usize) {
            unsafe {
                let draw: unsafe extern "win64" fn(usize, usize) = transmute(method);
                draw(handler, view)
            }
        }

        unsafe fn set(self, setting: TitleSetting) {
            match setting {
                TitleSetting::NoTransform => title!(self, rva::SET_NO_TRANSFORM, fn(), ()),
                TitleSetting::LayerBits(bits) => {
                    title!(self, rva::SET_LAYER_BITS, fn(u32), (bits))
                }
                TitleSetting::ObjectWord(word) => {
                    title!(self, rva::SET_OBJECT_WORD, fn(u32), (word))
                }
                TitleSetting::Mirrored(on) => title!(self, rva::SET_MIRRORED, fn(u32), (on)),
                TitleSetting::ObjectTag(tag) => title!(self, rva::SET_OBJECT_TAG, fn(u32), (tag)),
                TitleSetting::Fade(fade) => title!(
                    self,
                    rva::SET_FADE,
                    fn(u32, u32, u32, u32, u32, u32, u32, u32),
                    (1, fade, 0, 0, fade, 0, 0, 0)
                ),
                TitleSetting::FadeKind(kind) => {
                    title!(self, rva::SET_FADE_KIND, fn(u32, u32), (kind, 0))
                }
                TitleSetting::Coverage(kind) => {
                    title!(self, rva::SET_COVERAGE, fn(u32, u32), (kind, 0x1fff))
                }
                TitleSetting::Shade(shade) => title!(self, rva::SET_SHADE, fn(f32), (shade)),
                TitleSetting::Opacity(opacity) => {
                    title!(self, rva::SET_OPACITY, fn(f32), (opacity))
                }
                TitleSetting::GeometryIndex(index) => {
                    title!(self, rva::SET_GEOMETRY_INDEX, fn(u32), (index))
                }
                TitleSetting::OverrideRaster { view_phase, view } => title!(
                    self,
                    rva::OVERRIDE_RASTER,
                    fn(u32, u32, usize),
                    (view_phase.into(), 1, view)
                ),
                TitleSetting::RestoreRaster => title!(self, rva::RESTORE_RASTER, fn(), ()),
                TitleSetting::ObjectMaps { ctx, maps } => {
                    title!(self, rva::BIND_OBJECT_TEXTURE, fn(usize), (maps));
                    title!(self, rva::BIND_OBJECT_BUFFER, fn(usize, usize), (ctx, maps))
                }
                TitleSetting::KindMaps { ctx, maps } => {
                    title!(self, rva::BIND_KIND_BUFFER, fn(usize, usize), (ctx, maps))
                }
            }
        }

        unsafe fn cull(self, culler: usize, bounds: usize) -> u32 {
            unsafe {
                let test: unsafe extern "win64" fn(usize) -> u32 = transmute(culler);
                test(bounds)
            }
        }

        unsafe fn find_object(self, id: u32) -> usize {
            title!(self, rva::FIND_OBJECT, fn(u32) -> usize, (id))
        }

        unsafe fn submit_due(self, ctx: usize) -> bool {
            title!(self, rva::SUBMIT_DUE, fn(usize) -> u8, (ctx)) != 0
        }

        unsafe fn guard_wait(self, guard: usize) {
            title!(self, rva::GUARD_WAIT, fn(usize, u32, u8), (guard, 0, 1))
        }

        unsafe fn submit_now(self, ctx: usize) {
            title!(self, rva::SUBMIT_NOW, fn(usize), (ctx))
        }

        unsafe fn ensure_list(self, ctx: usize) {
            let buffer = ctx + ContextClass::Gfx.command_buffer();
            title!(self, title_rva::ENSURE_GFX_LIST, fn(usize) -> u64, (buffer));
        }

        unsafe fn pre_bind(self, ctx: usize) {
            let buffer = ctx + ContextClass::Gfx.command_buffer();
            title!(self, title_rva::GFX_PRE_BIND, fn(usize), (buffer))
        }

        unsafe fn flush_state(self, ctx: usize, dirty: u64) {
            crate::sga_record::hold_root_args(|| {
                title!(
                    self,
                    title_rva::FLUSH_GFX_STATE,
                    fn(usize, u64),
                    (ctx, dirty)
                )
            })
        }

        unsafe fn capture_table(
            self,
            ctx: usize,
            plans: &mut CapturePlans,
            layout: usize,
            out: &mut [DrawRow],
            heap: (u64, u32),
        ) -> CapturedTable {
            let buffer = (ctx + ContextClass::Gfx.command_buffer()) as *mut u8;
            unsafe {
                crate::tables::capture_table(plans, buffer, layout as *const u8, out, heap, self.base)
            }
        }

        unsafe fn publish_constants(self, callback: usize, ctx: usize, dirty: u64, user: u64) {
            unsafe {
                let publish: unsafe extern "win64" fn(usize, u64, u64) = transmute(callback);
                publish(ctx, dirty, user)
            }
        }

        unsafe fn release_view(self, ctx: usize, slot: usize) {
            title!(
                self,
                rva::RELEASE_VIEW,
                fn(usize, usize, usize, u8),
                (ctx, slot, 0, 1)
            )
        }

        unsafe fn hold_constants(self, ctx: usize, slot: usize, memory: usize) {
            title!(
                self,
                rva::HOLD_CONSTANTS,
                fn(usize, usize, usize, u8),
                (ctx, slot, memory, 1)
            )
        }

        unsafe fn upload_constants(self, ctx: usize, code: u16, source: usize, size: u16) -> usize {
            title!(
                self,
                rva::UPLOAD_CONSTANTS,
                fn(usize, u32, usize, u64) -> usize,
                (ctx, code.into(), source, size.into())
            )
        }

        unsafe fn place_view(self, ctx: usize, code: u16, view: PlacedView) {
            title!(
                self,
                rva::PLACE_VIEW,
                fn(usize, u32, u64, u64, u64, u8),
                (ctx, code.into(), view.address, view.bytes, view.stride, 0)
            )
        }

        unsafe fn bind_material_params(self, material: usize, ctx: usize, bindings: usize) {
            unsafe { crate::render::bind_material_params(material, ctx, bindings, self.base) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "win64" fn draw_list(
        list: usize,
        mode: u32,
        phase_mask: u32,
        a4: u32,
        a5: u32,
        a6: u32,
        filter: usize,
        a8: u32,
    ) {
        unsafe {
            let call = WalkCall {
                list,
                mode,
                phase_mask,
                a4,
                a5,
                a6,
                filter,
                a8,
            };
            match NATIVE.get() {
                Some(&h) => walk_list(h, h.mode, &call),
                None => {
                    let entry: DrawListFn = transmute(DRAW_LIST.load(Acquire));
                    entry(list, mode, phase_mask, a4, a5, a6, filter, a8)
                }
            }
        }
    }

    unsafe extern "win64" fn static_draws(
        set: usize,
        technique: u32,
        first: i32,
        last: i32,
        group: usize,
        mask: u32,
    ) {
        unsafe {
            let call = StaticCall {
                set,
                technique,
                first,
                last,
                group,
                mask,
            };
            match NATIVE.get() {
                Some(&h) => static_run(h, h.mode, &call),
                None => {
                    let entry: StaticRunFn = transmute(STATIC_RUN.load(Acquire));
                    entry(set, technique, first, last, group, mask)
                }
            }
        }
    }

    fn readable_region(address: usize, len: usize) -> Option<MEMORY_BASIC_INFORMATION> {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let size = size_of::<MEMORY_BASIC_INFORMATION>();
        let found = unsafe { VirtualQuery(address as *const c_void, &mut info, size) };
        if found != size
            || info.State != MEM_COMMIT
            || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0
        {
            return None;
        }
        let start = info.BaseAddress as usize;
        let end = address.checked_add(len)?;
        (address >= start && end <= start.checked_add(info.RegionSize)?).then_some(info)
    }

    fn require_root_flush(base: usize, registered: bool) -> Result<(), DetourError> {
        let rva = title_rva::FLUSH_GFX_ROOT_ARGS;
        let at = base + rva;
        let refuse = DetourError::OtherCode(at);
        if !registered || !sga_record::is_native_rva(rva) {
            return Err(refuse);
        }
        let Some(expected) = sga_record::native_entry(rva) else {
            return Err(refuse);
        };
        if readable_region(at, 5).is_none() {
            return Err(refuse);
        }
        let jump = unsafe { (at as *const [u8; 5]).read() };
        let [0xe9, a, b, c, d] = jump else {
            return Err(refuse);
        };
        let relay = (at + 5).wrapping_add_signed(i32::from_le_bytes([a, b, c, d]) as isize);
        if relay == expected
            || readable_region(relay, 14).is_some()
                && unsafe { (relay as *const [u8; 14]).read() } == crate::tail_jump_stub(expected)
        {
            return Ok(());
        }

        let Some(iat) = crate::baked_sga::detour_iat(rva as u32, jump, |stub| {
            let addr = base + stub as usize;
            let region = readable_region(addr, 6)?;
            (region.AllocationBase as usize == base)
                .then(|| unsafe { (addr as *const [u8; 6]).read() })
        }) else {
            return Err(refuse);
        };
        let iat = base + iat as usize;
        if !readable_region(iat, size_of::<usize>())
            .is_some_and(|region| region.AllocationBase as usize == base)
        {
            return Err(refuse);
        }
        let bound = unsafe { (iat as *const usize).read_unaligned() };
        let Some(module) = readable_region(bound, 1)
            .filter(|info| info.Type == windows_sys::Win32::System::Memory::MEM_IMAGE)
        else {
            return Err(refuse);
        };
        let Some(target) = sga_record::step2_target(rva) else {
            return Err(refuse);
        };
        let export = std::ffi::CString::new(target.baked.export).expect("SGA export name");
        let entry = unsafe { GetProcAddress(module.AllocationBase.cast(), export.as_ptr().cast()) };
        if entry.is_some_and(|entry| entry as usize == bound) {
            Ok(())
        } else {
            Err(refuse)
        }
    }

    const PLANE_CULLER_TEXT: [(usize, usize, &str); 3] = [
        (rva::PLANE_CULLER, 647, "209e876cc10832ff2b7a76b0374e1d3abf67d3b588e2e463fb4123720837b8ca"),
        (rva::FRUSTUM_CULLER, 340, "d32d2a896f96eb8b868de56d8322d0af145f34e4d0d0d68921894d33b212006c"),
        (0x50b_4150, 27, "8e227bdd33431ee2101d65be8d46222709ddd469408d36c3011c7431eac89fe8"),
    ];

    fn require_plane_culler(base: usize) -> Result<(), DetourError> {
        for (rva, len, expected) in PLANE_CULLER_TEXT {
            let at = base + rva;
            if !readable_region(at, len).is_some_and(|region| region.AllocationBase as usize == base)
            {
                return Err(DetourError::OtherCode(at));
            }
            let code = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
            if blake3::hash(code).to_hex().as_str() != expected {
                return Err(DetourError::OtherCode(at));
            }
        }
        Ok(())
    }

    unsafe fn place_hooks(base: usize) -> Result<(), DetourError> {
        let hooks: [(usize, &[u8], usize, &AtomicUsize); 2] = [
            (
                rva::DRAW_LIST,
                &DRAW_LIST_START,
                draw_list as *const () as usize,
                &DRAW_LIST,
            ),
            (
                rva::STATIC_RUN,
                &STATIC_RUN_START,
                static_draws as *const () as usize,
                &STATIC_RUN,
            ),
        ];
        for (rva, displaced, ..) in hooks {
            let entry = base + rva;
            if unsafe { std::slice::from_raw_parts(entry as *const u8, displaced.len()) }
                != displaced
            {
                return Err(DetourError::OtherCode(entry));
            }
        }
        for (rva, displaced, hook, original) in hooks {
            unsafe { detour(base + rva, displaced, &[], hook, original)? };
        }
        Ok(())
    }

    /// Replaces the list walker and the static sub-mesh loop for the mode in the environment;
    /// `Ok(false)` leaves the image untouched because the producer is off or the title's thread
    /// block is unknown.
    pub unsafe fn install(base: usize) -> Result<bool, DetourError> {
        let mode = ProducerMode::from_env();
        if mode == ProducerMode::Off || NATIVE.get().is_some() {
            return Ok(false);
        }
        if larp_loader::title_tls_index().is_none() {
            tracing::warn!("mesh_producer: the title thread block is not published, staying off");
            return Ok(false);
        }
        require_root_flush(
            base,
            crate::bridge::recomp_owns(title_rva::FLUSH_GFX_ROOT_ARGS),
        )?;
        let tables = unsafe { WorkerTables::named_by_title(|rva| base + rva) }
            .map_err(DetourError::OtherCode)?;
        require_plane_culler(base)?;
        unsafe { place_hooks(base)? };
        tracing::info!(
            "mesh_producer worker tables layers_rva={:#x} visibility_modes_rva={:#x}",
            tables.layers.wrapping_sub(base),
            tables.visibility_modes.wrapping_sub(base),
        );
        if mode == ProducerMode::Verify {
            verify::start_verifying();
        }
        static STATIC_SINGLE: OnceLock<bool> = OnceLock::new();
        let _ = NATIVE.set(Native {
            static_single: *STATIC_SINGLE.get_or_init(|| {
                std::env::var("LARP_NATIVE_MESH_STATIC_SINGLE").as_deref() == Ok("1")
            }),
            diff_diag: std::env::var("LARP_MESH_DIFF_DIAG").as_deref() == Ok("1"),
            base,
            mode,
            tables,
        });
        let _ = INSTALLED.set(mode);
        Ok(true)
    }

    #[cfg(test)]
    mod tests {
        use std::ptr::null;

        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_NOACCESS, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualProtect,
        };

        use super::*;

        const PAGE: usize = 0x1000;
        const DRAW_LIST_ENTRY: [u8; 26] = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
            0xec, 0x88, 0x00, 0x00, 0x00, 0x8b, 0x84, 0x24, 0x08, 0x01, 0x00, 0x00,
        ];
        const STORE_MODE_AND_LAST_ARGUMENT: [u8; 25] = [
            0x89, 0x11, 0x89, 0x41, 0x04, 0x48, 0x81, 0xc4, 0x88, 0x00, 0x00, 0x00, 0x5b, 0x5d,
            0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc3,
        ];
        const STATIC_RUN_ENTRY: [u8; 20] = [
            0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x78, 0x44, 0x8b,
            0xbc, 0x24, 0xd8, 0x00, 0x00, 0x00,
        ];
        const STORE_TECHNIQUE_AND_LAST_ARGUMENT: [u8; 19] = [
            0x89, 0x11, 0x44, 0x89, 0x79, 0x04, 0x48, 0x83, 0xc4, 0x78, 0x5b, 0x5d, 0x5f, 0x5e,
            0x41, 0x5e, 0x41, 0x5f, 0xc3,
        ];

        unsafe fn write_code(at: usize, code: &[u8]) {
            unsafe {
                let page = (at & !(PAGE - 1)) as *const c_void;
                assert!(!VirtualAlloc(page, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
                std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
                let mut before = 0;
                assert_ne!(
                    VirtualProtect(page, PAGE, PAGE_EXECUTE_READ, &mut before),
                    0
                );
            }
        }

        unsafe fn title_image(list_code: &[u8], run_code: &[u8]) -> usize {
            unsafe {
                let size = rva::STATIC_RUN + PAGE;
                let image = VirtualAlloc(null(), size, MEM_RESERVE, PAGE_NOACCESS);
                assert!(!image.is_null());
                let base = image as usize;
                write_code(base + rva::DRAW_LIST, list_code);
                write_code(base + rva::STATIC_RUN, run_code);
                base
            }
        }

        #[test]
        fn mesh_producer_requires_the_registered_rust_root_flush() {
            unsafe {
                let base = title_image(&DRAW_LIST_ENTRY, &STATIC_RUN_ENTRY);
                let rva = title_rva::FLUSH_GFX_ROOT_ARGS;
                let at = base + rva;
                let expected = sga_record::native_entry(rva).unwrap();
                let relay = at + PAGE;
                let jump = crate::encode_jmp_rel32(at, relay).unwrap();
                write_code(at, &jump);
                assert!(
                    matches!(require_root_flush(base, true), Err(DetourError::OtherCode(site)) if site == at)
                );
                write_code(relay, &crate::tail_jump_stub(expected));
                assert!(require_root_flush(base, false).is_err());
                assert!(require_root_flush(base, true).is_ok());
                assert_eq!(
                    *(base.wrapping_add(rva::DRAW_LIST) as *const u8),
                    DRAW_LIST_ENTRY[0]
                );
                assert_eq!(
                    *(base.wrapping_add(rva::STATIC_RUN) as *const u8),
                    STATIC_RUN_ENTRY[0]
                );
                assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
            }
        }

        #[test]
        fn no_hook_is_placed_unless_both_entries_hold_the_title_code() {
            unsafe {
                let mut other = STATIC_RUN_ENTRY;
                other[11] ^= 1;
                let base = title_image(&DRAW_LIST_ENTRY, &other);
                let refused = place_hooks(base).expect_err("other code");
                assert!(
                    matches!(refused, DetourError::OtherCode(at) if at == base + rva::STATIC_RUN)
                );
                let list = (base + rva::DRAW_LIST) as *const [u8; 26];
                assert_eq!(*list, DRAW_LIST_ENTRY);
                assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
            }
        }

        #[test]
        fn both_hooks_go_over_the_title_entries_and_reach_the_originals() {
            unsafe {
                let list_code = [&DRAW_LIST_ENTRY[..], &STORE_MODE_AND_LAST_ARGUMENT].concat();
                let run_code = [&STATIC_RUN_ENTRY[..], &STORE_TECHNIQUE_AND_LAST_ARGUMENT].concat();
                let base = title_image(&list_code, &run_code);

                place_hooks(base).expect("both title entries take a detour");
                for entry in [rva::DRAW_LIST, rva::STATIC_RUN] {
                    assert_eq!(*((base + entry) as *const u8), 0xe9);
                }

                let mut seen = [0u32; 2];
                let walk: DrawListFn = transmute(base + rva::DRAW_LIST);
                walk(seen.as_mut_ptr() as usize, 11, 2, 3, 4, 5, 6, 17);
                assert_eq!(seen, [11, 17]);
                let run: StaticRunFn = transmute(base + rva::STATIC_RUN);
                run(seen.as_mut_ptr() as usize, 21, 2, 3, 4, 26);
                assert_eq!(seen, [21, 26]);
                assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
            }
        }
    }
}
