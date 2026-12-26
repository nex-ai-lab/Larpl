use std::sync::atomic::{AtomicUsize, Ordering};

use super::{MaterialUse, Step5B2Runtime, rd, rt, wr};

pub mod title_rva {
    pub const MATERIAL_POOL_READY: usize = 0x760_e1e0;
    pub const STREAMED_TEXTURES: usize = 0x9c3_e108;
    pub const VIEW_HEAP_BASE: usize = 0xa94_3aa8;
    pub const FALLBACK_VIEWS: usize = 0x75d_e4a0;
}

const SHADER_BLOCKS: usize = 0x00;
const SHADER_TEXTURES: usize = 0x01;
const SHADER_TEXTURE_SLOTS: usize = 0x08;
const SHADER_FALLBACK_KINDS: usize = 0x10;
const SHADER_BLOCK_SIZES: usize = 0x18;
const PROGRAM_VIEW_SLOTS: usize = 0xcfd;
const MATERIAL_BLOCKS: usize = 0x08;
const MATERIAL_TEXTURES: usize = 0x10;
const MATERIAL_HANDLES: usize = 0x30;

const HANDLE_BYTES: usize = 0x10;
const HANDLE_ALIGNMENT: u32 = 0x10;
const VIEW_SLOTS_MOST: usize = 0x100;
const NO_VIEW_SLOT: u8 = 0xff;
const STREAMED: u64 = 1 << 63;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialCreateFailure {
    Handles { bytes: usize },
    Block { index: usize, bytes: usize },
    ViewTable { bytes: usize },
}

#[derive(Debug, Clone, Copy)]
struct MaterialGlobals {
    pool_ready: usize,
    streamed_textures: usize,
    view_heap_base: usize,
    fallback_views: usize,
}

impl MaterialGlobals {
    const fn from_image(base: usize) -> Self {
        Self {
            pool_ready: base + title_rva::MATERIAL_POOL_READY,
            streamed_textures: base + title_rva::STREAMED_TEXTURES,
            view_heap_base: base + title_rva::VIEW_HEAP_BASE,
            fallback_views: base + title_rva::FALLBACK_VIEWS,
        }
    }

    unsafe fn texture(&self, reference: u64) -> usize {
        if reference & STREAMED == 0 {
            return reference as usize;
        }
        let entry = (reference & !STREAMED) as usize;
        if entry == 0 {
            return 0;
        }
        unsafe {
            let index = usize::from(rd::<u16>(entry + 0x06));
            let streamed = rd::<usize>(rd::<usize>(self.streamed_textures) + index * 0x10);
            if streamed == 0 { 0 } else { rd::<usize>(streamed + 0x28) }
        }
    }

    unsafe fn view_table(&self, material: usize, shader: usize) -> [u32; VIEW_SLOTS_MOST] {
        let mut views = [0; VIEW_SLOTS_MOST];
        unsafe {
            for index in 0..usize::from(rd::<u8>(shader + SHADER_TEXTURES)) {
                let slot = rd::<u8>(rd::<usize>(shader + SHADER_TEXTURE_SLOTS) + index);
                if slot == NO_VIEW_SLOT {
                    continue;
                }
                let references = rd::<usize>(material + MATERIAL_TEXTURES);
                let texture = self.texture(rd::<u64>(references + index * 8));
                views[usize::from(slot)] = if texture == 0 {
                    let kind = rd::<u8>(rd::<usize>(shader + SHADER_FALLBACK_KINDS) + index);
                    rd::<u32>(self.fallback_views + usize::from(kind) * 4)
                } else {
                    (rd::<u64>(texture + 0x18).wrapping_sub(rd::<u64>(self.view_heap_base)) >> 5) as u32
                };
            }
        }
        views
    }
}

impl Step5B2Runtime {
    unsafe fn material_block(&self, handle: usize, source: usize, bytes: usize, wanted: MaterialUse) -> bool {
        unsafe {
            let Some(block) = self.material_alloc(bytes as u64, wanted).filter(|&block| block != 0) else {
                return false;
            };
            std::ptr::copy_nonoverlapping(source as *const u8, block as *mut u8, bytes);
            wr::<[u64; 2]>(handle, [block, 0]);
            true
        }
    }

    unsafe fn discard_unpublished(&self, handles: usize, sizes: usize, made: usize) {
        unsafe {
            for index in 0..made {
                let bytes = rd::<u16>(sizes + index * 2);
                self.material_release_unpublished(rd::<u64>(handles + index * HANDLE_BYTES), u64::from(bytes));
            }
            (self.title.free_obj)(handles as u64);
        }
    }

    unsafe fn run_material_create(
        &self,
        globals: &MaterialGlobals,
        material: usize,
    ) -> Result<(), MaterialCreateFailure> {
        unsafe {
            if rd::<u8>(globals.pool_ready) != 1 {
                return Ok(());
            }
            let program = rd::<usize>(material);
            let shader = rd::<usize>(program);
            let blocks = usize::from(rd::<u8>(shader + SHADER_BLOCKS));
            let slots = usize::from(rd::<u8>(program + PROGRAM_VIEW_SLOTS));
            if blocks == 0 && slots == 0 {
                return Ok(());
            }
            let bytes = (blocks + usize::from(slots != 0)) * HANDLE_BYTES;
            let handles = (self.title.alloc_aligned)(HANDLE_ALIGNMENT, bytes as u64) as usize;
            if handles == 0 {
                return Err(MaterialCreateFailure::Handles { bytes });
            }
            let sizes = rd::<usize>(shader + SHADER_BLOCK_SIZES);
            for index in 0..blocks {
                let bytes = usize::from(rd::<u16>(sizes + index * 2));
                let source = rd::<usize>(rd::<usize>(material + MATERIAL_BLOCKS) + index * 8);
                if !self.material_block(handles + index * HANDLE_BYTES, source, bytes, MaterialUse::Constants) {
                    self.discard_unpublished(handles, sizes, index);
                    return Err(MaterialCreateFailure::Block { index, bytes });
                }
            }
            if slots != 0 {
                let views = globals.view_table(material, shader);
                let bytes = slots * size_of::<u32>();
                let handle = handles + blocks * HANDLE_BYTES;
                if !self.material_block(handle, views.as_ptr() as usize, bytes, MaterialUse::ViewTable) {
                    self.discard_unpublished(handles, sizes, blocks);
                    return Err(MaterialCreateFailure::ViewTable { bytes });
                }
            }
            (*((material + MATERIAL_HANDLES) as *const AtomicUsize)).store(handles, Ordering::Release);
            Ok(())
        }
    }
}

/// Makes the constant blocks and the view table of `material` and publishes their handles once all of them are filled.
/// On failure nothing made here stays allocated and the handles the material had are untouched.
///
/// # Safety
/// The Batch 5.2 runtime was initialized for the image at `image`, and `material` is a live material of that image.
pub unsafe fn create_material_instances(image: usize, material: usize) -> Result<(), MaterialCreateFailure> {
    unsafe { rt().run_material_create(&MaterialGlobals::from_image(image), material) }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::super::tests::{FALLBACK_TEST, leak_zeroed, make_runtime, take_log};
    use super::*;

    const POOL_UNITS: usize = 256;
    const VIEW_HEAP: u64 = 0x7000_0000;
    const OLD_HANDLES: usize = 0xdead_0000;

    thread_local! {
        static HANDLE_ALLOCATIONS_FAIL: Cell<bool> = const { Cell::new(false) };
        static FREED: Cell<u64> = const { Cell::new(0) };
    }

    unsafe extern "win64" fn alloc_handles(alignment: u32, bytes: u64) -> u64 {
        assert_eq!(alignment, 16);
        if HANDLE_ALLOCATIONS_FAIL.get() { 0 } else { leak_zeroed(bytes as usize) as u64 }
    }

    unsafe extern "win64" fn free_handles(handles: u64) {
        FREED.set(handles);
    }

    struct Scene {
        runtime: Step5B2Runtime,
        globals: MaterialGlobals,
        material: usize,
        program: usize,
        shader: usize,
        pool: usize,
        bitmap: usize,
        sources: Vec<Vec<u8>>,
    }

    impl Scene {
        fn new(sizes: &[u16], slots: u8, free: &[(usize, usize)]) -> Self {
            let (mut runtime, _) = make_runtime();
            runtime.title.alloc_aligned = alloc_handles;
            runtime.title.free_obj = free_handles;
            HANDLE_ALLOCATIONS_FAIL.set(false);
            FREED.set(0);
            take_log();
            let pool = leak_zeroed(POOL_UNITS * 16 + 256).next_multiple_of(256);
            let bitmap = leak_zeroed(POOL_UNITS / 8);
            let globals = MaterialGlobals {
                pool_ready: leak_zeroed(8),
                streamed_textures: leak_zeroed(8),
                view_heap_base: leak_zeroed(8),
                fallback_views: leak_zeroed(64),
            };
            let (material, program, shader) = (leak_zeroed(0x40), leak_zeroed(0xd00), leak_zeroed(0x20));
            let sources: Vec<Vec<u8>> = sizes
                .iter()
                .enumerate()
                .map(|(block, &bytes)| (0..bytes).map(|at| (at as u8).wrapping_mul(7).wrapping_add(block as u8 + 1)).collect())
                .collect();
            let (size_table, blocks) = (leak_zeroed(sizes.len() * 2 + 8), leak_zeroed(sizes.len() * 8 + 8));
            unsafe {
                wr::<u64>(runtime.at.slab_base, pool as u64);
                wr::<u64>(runtime.at.slab_bitmap_ptr, bitmap as u64);
                wr::<u32>(runtime.at.slab_bitmap_words, (POOL_UNITS / 32) as u32);
                wr::<u32>(runtime.at.slab_total_bits, POOL_UNITS as u32);
                for unit in free.iter().flat_map(|&(start, units)| start..start + units) {
                    let word = bitmap + unit / 32 * 4;
                    wr::<u32>(word, rd::<u32>(word) | 1 << (unit % 32));
                }
                wr::<u8>(globals.pool_ready, 1);
                wr::<u64>(globals.view_heap_base, VIEW_HEAP);
                wr::<usize>(material, program);
                wr::<usize>(material + MATERIAL_BLOCKS, blocks);
                wr::<usize>(material + MATERIAL_HANDLES, OLD_HANDLES);
                wr::<usize>(program, shader);
                wr::<u8>(program + PROGRAM_VIEW_SLOTS, slots);
                wr::<u8>(shader + SHADER_BLOCKS, sizes.len() as u8);
                wr::<usize>(shader + SHADER_BLOCK_SIZES, size_table);
                for (block, source) in sources.iter().enumerate() {
                    wr::<u16>(size_table + block * 2, sizes[block]);
                    wr::<usize>(blocks + block * 8, source.as_ptr() as usize);
                }
            }
            Self { runtime, globals, material, program, shader, pool, bitmap, sources }
        }

        fn create(&self) -> Result<(), MaterialCreateFailure> {
            unsafe { self.runtime.run_material_create(&self.globals, self.material) }
        }

        fn handles(&self) -> usize {
            unsafe { rd(self.material + MATERIAL_HANDLES) }
        }

        fn handle(&self, index: usize) -> [u64; 2] {
            unsafe { rd(self.handles() + index * HANDLE_BYTES) }
        }

        fn bytes(&self, index: usize, len: usize) -> Vec<u8> {
            unsafe { std::slice::from_raw_parts(self.handle(index)[0] as *const u8, len).to_vec() }
        }

        fn free_map(&self) -> Vec<u32> {
            (0..POOL_UNITS / 32).map(|word| unsafe { rd(self.bitmap + word * 4) }).collect()
        }

        fn free_units(&self) -> u32 {
            self.free_map().iter().map(|word| word.count_ones()).sum()
        }
    }

    #[test]
    fn a_material_gets_every_block_and_its_resolved_view_table() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let scene = Scene::new(&[512, 0, 40], 5, &[(0, POOL_UNITS)]);
        let (slot_map, kinds, references) = (leak_zeroed(8), leak_zeroed(8), leak_zeroed(48));
        let (bound, streamed_view) = (leak_zeroed(0x20), leak_zeroed(0x20));
        let (entry, streamed, table) = (leak_zeroed(8), leak_zeroed(0x30), leak_zeroed(0x80));
        unsafe {
            wr::<u64>(bound + 0x18, VIEW_HEAP + 77 * 32);
            wr::<u64>(streamed_view + 0x18, VIEW_HEAP + 0x1_0000 * 32);
            wr::<u16>(entry + 6, 7);
            wr::<usize>(table + 7 * 0x10, streamed);
            wr::<usize>(streamed + 0x28, streamed_view);
            wr::<usize>(scene.globals.streamed_textures, table);
            wr::<[u32; 4]>(scene.globals.fallback_views, [900, 901, 902, 903]);
            wr::<[u8; 6]>(slot_map, [3, NO_VIEW_SLOT, 0, 1, 4, 200]);
            wr::<[u8; 6]>(kinds, [0, 0, 0, 2, 3, 1]);
            wr::<[u64; 6]>(references, [bound as u64, 1, entry as u64 | STREAMED, 0, STREAMED, 0]);
            wr::<u8>(scene.shader + SHADER_TEXTURES, 6);
            wr::<usize>(scene.shader + SHADER_TEXTURE_SLOTS, slot_map);
            wr::<usize>(scene.shader + SHADER_FALLBACK_KINDS, kinds);
            wr::<usize>(scene.material + MATERIAL_TEXTURES, references);
        }
        assert_eq!(scene.create(), Ok(()));
        assert_ne!(scene.handles(), OLD_HANDLES);
        for (index, source) in scene.sources.iter().enumerate() {
            assert_eq!(&scene.bytes(index, source.len()), source);
        }
        let views: Vec<u32> = scene.bytes(3, 20).chunks(4).map(|view| u32::from_le_bytes(view.try_into().unwrap())).collect();
        assert_eq!(views, [0x1_0000, 902, 0, 77, 903]);
        for index in 0..4 {
            let [block, stamp] = scene.handle(index);
            assert!((scene.pool as u64..(scene.pool + POOL_UNITS * 16) as u64).contains(&block));
            assert_eq!(stamp, 0);
        }
        assert!([0, 2].iter().all(|&constants| scene.handle(constants)[0].is_multiple_of(256)));
        assert_eq!(scene.handle(3)[0], (scene.pool + (POOL_UNITS - 2) * 16) as u64);
        assert_eq!(scene.free_units() as usize, POOL_UNITS - 32 - 3 - 2);
        assert_eq!(FREED.get(), 0);
    }

    #[test]
    fn a_failed_block_returns_the_earlier_ones_and_leaves_the_material_as_it_was() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let scene = Scene::new(&[256, 32, 512], 4, &[(0, 16), (20, 20), (64, 31)]);
        let before = scene.free_map();
        assert_eq!(scene.create(), Err(MaterialCreateFailure::Block { index: 2, bytes: 512 }));
        assert_eq!(scene.handles(), OLD_HANDLES);
        assert_eq!(scene.free_map(), before);
        assert_ne!(FREED.get(), 0);
    }

    #[test]
    fn a_failed_view_table_returns_every_block() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let scene = Scene::new(&[256, 0, 64], 8, &[(32, 20)]);
        let before = scene.free_map();
        assert_eq!(scene.create(), Err(MaterialCreateFailure::ViewTable { bytes: 32 }));
        assert_eq!(scene.handles(), OLD_HANDLES);
        assert_eq!(scene.free_map(), before);
        assert_ne!(FREED.get(), 0);
    }

    #[test]
    fn a_failed_handle_array_takes_nothing_from_the_pool() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let scene = Scene::new(&[256], 1, &[(0, POOL_UNITS)]);
        HANDLE_ALLOCATIONS_FAIL.set(true);
        assert_eq!(scene.create(), Err(MaterialCreateFailure::Handles { bytes: 32 }));
        assert_eq!(scene.handles(), OLD_HANDLES);
        assert_eq!(scene.free_units() as usize, POOL_UNITS);
        assert_eq!(FREED.get(), 0);
    }

    #[test]
    fn a_material_without_instances_or_a_pool_is_left_alone() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let scene = Scene::new(&[], 0, &[]);
        HANDLE_ALLOCATIONS_FAIL.set(true);
        assert_eq!(scene.create(), Ok(()));
        assert_eq!(scene.handles(), OLD_HANDLES);
        unsafe {
            wr::<u8>(scene.program + PROGRAM_VIEW_SLOTS, 3);
            wr::<u8>(scene.globals.pool_ready, 0);
        }
        assert_eq!(scene.create(), Ok(()));
        assert_eq!(scene.handles(), OLD_HANDLES);
    }
}
