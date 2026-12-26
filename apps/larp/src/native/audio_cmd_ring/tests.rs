use super::*;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicI64};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    UnmapViewOfFile, VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::Threading::{
    CreateSemaphoreExW, ReleaseSemaphore, WaitForSingleObject,
};

const FRAME_NAME: u32 = 0x1234_5678;
const GAME_NAME: u32 = 0xF0A2_44EF;
const GAME_SLOT_BYTES: u32 = 0x1_8000;
const FAKE_IMAGE_BYTES: usize = 0xA92_5000;
const CONTEXT_BYTES: usize = 0x2000;
const CANARY: u8 = 0xA5;
const CANARY_BYTES: usize = 64;
const MIXES_PER_CYCLE: u64 = 15;
const MIX_TURNS_PER_CYCLE: u64 = 16;
const MIX_TURN_NS: u64 = 5_000_000;
const FIRST_COMPLETED: u32 = 100;
const MAKE_HEADER_PAIR: u32 = 0x5A5_8550;
const MAKE_DESCRIPTOR: u32 = 0x5E1_3840;
const SEMAPHORE_FAILED: u32 = 0x166_2465;
const SEMAPHORE_RETURN: u32 = 0x166_245F;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
static RAN: Mutex<Vec<Ran>> = Mutex::new(Vec::new());
static LIVE_BLOCKS: AtomicI64 = AtomicI64::new(0);
static LIVE_SEMAPHORES: AtomicI64 = AtomicI64::new(0);
static SEMAPHORES_LEFT: AtomicI64 = AtomicI64::new(i64::MAX);
static BLOCKS_LEFT: AtomicI64 = AtomicI64::new(i64::MAX);
static TITLE_TRAPS: AtomicU32 = AtomicU32::new(0);
static SEMAPHORE_ARGUMENTS_SEEN: Mutex<Vec<SemaphoreArguments>> = Mutex::new(Vec::new());
static BLOCKED_WAITS: AtomicU64 = AtomicU64::new(0);
static CLOCK: Clock = Clock::new();
static MIXER_BLOCK: AtomicUsize = AtomicUsize::new(0);

type WhileRunning = Box<dyn FnMut(u32)>;

thread_local! {
    static WHILE_RUNNING: Cell<Option<WhileRunning>> = const { Cell::new(None) };
}

type SemaphoreArguments = (usize, i32, i32, usize, u32, u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ran {
    serial: u32,
    kind: u32,
    completed: u32,
}

struct Clock {
    is_simulated: AtomicBool,
    now_ns: AtomicU64,
    mixes: AtomicU64,
    consume: AtomicUsize,
}

impl Clock {
    const fn new() -> Self {
        Self {
            is_simulated: AtomicBool::new(false),
            now_ns: AtomicU64::new(0),
            mixes: AtomicU64::new(0),
            consume: AtomicUsize::new(0),
        }
    }

    fn next_mix_ns(&self) -> u64 {
        let mix = self.mixes.load(Relaxed);
        (mix / MIXES_PER_CYCLE * MIX_TURNS_PER_CYCLE + mix % MIXES_PER_CYCLE) * MIX_TURN_NS
    }

    fn run_next_mix(&self) {
        self.now_ns.fetch_max(self.next_mix_ns(), Relaxed);
        self.mixes.fetch_add(1, Relaxed);
        let mixer = MIXER_BLOCK.load(Relaxed);
        let consume: extern "system" fn(usize) =
            unsafe { std::mem::transmute(self.consume.load(Relaxed)) };
        consume(mixer);
        completed_mixes().fetch_add(1, Relaxed);
    }

    fn advance(&self, ns: u64) {
        let until = self.now_ns.load(Relaxed) + ns;
        while self.next_mix_ns() <= until {
            self.run_next_mix();
        }
        self.now_ns.store(until, Relaxed);
    }
}

fn completed_mixes() -> &'static AtomicU32 {
    unsafe { &*((MIXER_BLOCK.load(Relaxed) + MIXER_COMPLETED) as *const AtomicU32) }
}

extern "system" fn os_create_semaphore(
    security: *const c_void,
    first: i32,
    most: i32,
    name: *const u16,
    flags: u32,
    access: u32,
) -> *mut c_void {
    if SEMAPHORES_LEFT.fetch_sub(1, Relaxed) <= 0 {
        return null_mut();
    }
    let seen = (security as usize, first, most, name as usize, flags, access);
    SEMAPHORE_ARGUMENTS_SEEN.lock().unwrap().push(seen);
    LIVE_SEMAPHORES.fetch_add(1, Relaxed);
    unsafe { CreateSemaphoreExW(security.cast(), first, most, name, flags, access) }
}

extern "system" fn os_close(handle: *mut c_void) -> i32 {
    if !handle.is_null() {
        LIVE_SEMAPHORES.fetch_sub(1, Relaxed);
    }
    let closed = unsafe { CloseHandle(handle) };
    assert_ne!(closed, 0);
    closed
}

extern "system" fn os_wait(handle: *mut c_void, ms: u32) -> u32 {
    let is_free = || unsafe { WaitForSingleObject(handle, 0) } == 0;
    if is_free() {
        return 0;
    }
    BLOCKED_WAITS.fetch_add(1, Relaxed);
    if CLOCK.is_simulated.load(Relaxed) {
        while !is_free() {
            CLOCK.run_next_mix();
        }
        return 0;
    }
    unsafe { WaitForSingleObject(handle, ms) }
}

extern "system" fn os_release(handle: *mut c_void, count: i32, before: *mut i32) -> i32 {
    unsafe { ReleaseSemaphore(handle, count, before) }
}

extern "C" fn os_copy(to: *mut u8, from: *const u8, bytes: usize) -> *mut u8 {
    if bytes != 0 {
        unsafe { std::ptr::copy(from, to, bytes) };
    }
    to
}

const BLOCK_PREFIX: usize = 16;

extern "system" fn allocate(_align: usize, bytes: usize) -> *mut u8 {
    let memory = allocate_or_refuse(bytes);
    if memory.is_null() {
        TITLE_TRAPS.fetch_add(1, Relaxed);
    }
    memory
}

pub(super) unsafe fn alloc(layout: Layout) -> *mut u8 {
    assert!(layout.align() <= BLOCK_PREFIX);
    allocate_or_refuse(layout.size())
}

pub(super) unsafe fn dealloc(memory: *mut u8, layout: Layout) {
    let bytes = unsafe { memory.sub(BLOCK_PREFIX).cast::<usize>().read() };
    assert_eq!(bytes, layout.size());
    free(memory);
}

fn allocate_or_refuse(bytes: usize) -> *mut u8 {
    if BLOCKS_LEFT.fetch_sub(1, Relaxed) <= 0 {
        return null_mut();
    }
    let whole = BLOCK_PREFIX + bytes + CANARY_BYTES;
    let block =
        unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(whole, 16).unwrap()) };
    unsafe {
        std::ptr::write_bytes(block, CANARY, whole);
        block.cast::<usize>().write(bytes);
        LIVE_BLOCKS.fetch_add(1, Relaxed);
        block.add(BLOCK_PREFIX)
    }
}

extern "system" fn allocate_client(bytes: usize) -> *mut u8 {
    allocate(16, bytes)
}

extern "system" fn free(memory: *mut u8) {
    unsafe {
        let block = memory.sub(BLOCK_PREFIX);
        let bytes = block.cast::<usize>().read();
        assert!(
            canary_is_intact(memory, bytes),
            "wrote past a {bytes:#x}-byte block"
        );
        LIVE_BLOCKS.fetch_sub(1, Relaxed);
        std::alloc::dealloc(
            block,
            std::alloc::Layout::from_size_align(BLOCK_PREFIX + bytes + CANARY_BYTES, 16).unwrap(),
        );
    }
}

unsafe fn canary_is_intact(memory: *const u8, bytes: usize) -> bool {
    unsafe { std::slice::from_raw_parts(memory.add(bytes), CANARY_BYTES) }
        .iter()
        .all(|&b| b == CANARY)
}

extern "system" fn run_command(_mixer: usize, command: *const u32) {
    let (header, serial) = unsafe { (command.read(), command.add(1).read()) };
    let ran = Ran {
        serial,
        kind: header & COMMAND_KIND,
        completed: completed_mixes().load(Relaxed),
    };
    RAN.lock().unwrap().push(ran);
    if let Some(mut act) = WHILE_RUNNING.take() {
        act(serial);
        WHILE_RUNNING.set(Some(act));
    }
}

extern "system" fn nothing() {}

extern "system" fn fake_find(name: u32) -> u32 {
    let is_named = |&index: &usize| unsafe { (*client_at(index)).name.load(Relaxed) == name };
    (0..unsafe { client_count() })
        .find(is_named)
        .map_or(NO_CLIENT, |index| index as u32)
}

extern "system" fn fake_make_header_pair(headers: *mut Header) -> *mut Header {
    for at in 0..2 {
        let header = Header::new();
        let semaphore = os_create_semaphore(null(), 1, 0x7FFF, null(), 0, 0x10_0002);
        if semaphore.is_null() {
            TITLE_TRAPS.fetch_add(1, Relaxed);
        }
        header.semaphore.store(semaphore, Relaxed);
        unsafe { headers.add(at).write(header) };
    }
    headers
}

extern "system" fn fake_make_descriptor(
    slot: *mut Descriptor,
    bytes: u32,
    header: *mut Header,
    name: u32,
) {
    let made = Descriptor::new();
    made.header.store(header, Relaxed);
    made.data.store(allocate(16, bytes as usize), Relaxed);
    made.capacity.store(bytes, Relaxed);
    made.owns_data.store(1, Relaxed);
    made.name.store(name, Relaxed);
    unsafe { slot.write(made) };
}

extern "system" fn fake_free_descriptor(slot: *const Descriptor) {
    let data = unsafe { (*slot).data.swap(null_mut(), Relaxed) };
    if !data.is_null() {
        free(data);
    }
}

extern "system" fn fake_create(name: u32, bytes: u32) -> u32 {
    unsafe {
        let client = allocate_client(size_of::<Client>()).cast::<Client>();
        client.cast::<u8>().write_bytes(0, size_of::<Client>());
        fake_make_header_pair((&raw mut (*client).headers).cast());
        for at in 0..TITLE_SLOTS {
            fake_make_descriptor(
                &raw mut (*client).slots[at],
                bytes,
                &raw mut (*client).headers[at],
                name,
            );
        }
        (*client).name.store(name, Relaxed);
        (*client).active.store(FIRST_ACTIVE, Relaxed);
        let index = client_count();
        (*clients_cell())
            .load(Relaxed)
            .add(index)
            .write(AtomicPtr::new(client));
        (*client_count_cell()).store(index as u16 + 1, Relaxed);
        index as u32
    }
}

extern "system" fn fake_teardown(mixer: usize) {
    unsafe {
        if ((mixer + MIXER_STARTED) as *const u8).read() != 1 {
            return;
        }
        for index in 0..client_count() {
            let client = client_at(index);
            for (slot, header) in (*client).slots.iter().zip(&(*client).headers) {
                os_close(header.semaphore.load(Relaxed));
                fake_free_descriptor(slot);
            }
            free(client.cast());
        }
        (*client_count_cell()).store(0, Relaxed);
    }
}

extern "system" fn fake_wait(handle: *mut c_void, ms: u32) -> u8 {
    (os_wait(handle, ms) == 0).into()
}

extern "system" fn fake_release(handle: *mut c_void, count: i32) {
    os_release(handle, count, null_mut());
}

fn clients_cell() -> *const AtomicPtr<AtomicPtr<Client>> {
    address(CLIENTS) as _
}

fn client_count_cell() -> *const AtomicU16 {
    address(CLIENT_COUNT) as _
}

#[derive(Clone, Copy, PartialEq)]
enum Title {
    Fake,
    Shipped,
}

#[derive(Clone, Copy, PartialEq)]
enum Slots {
    Two,
    Eight,
}

struct Rig {
    title: Title,
    slots: Slots,
    base: usize,
    frame: Vec<usize>,
    context: Vec<usize>,
    mixer: Vec<usize>,
    thread: Vec<usize>,
    clock_vtable: Vec<usize>,
    blocks_before: i64,
    semaphores_before: i64,
    _alone: MutexGuard<'static, ()>,
}

fn reserve(bytes: usize) -> usize {
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            bytes,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    } as usize;
    assert_ne!(base, 0);
    base
}

unsafe fn jump(at: usize, target: usize) {
    unsafe {
        (at as *mut [u8; 6]).write([0xFF, 0x25, 0, 0, 0, 0]);
        ((at + 6) as *mut usize).write_unaligned(target);
    }
}

fn shipped_image() -> usize {
    let path = std::env::var("LARP_TEST_TITLE_EXE")
        .expect("LARP_TEST_TITLE_EXE names the shipped executable");
    let bytes = std::fs::read(path).unwrap();
    let info = larp_pe::ImageInfo::parse(&bytes).unwrap();
    let base = reserve(info.size_of_image as usize);
    for section in &info.sections {
        let from = section.file_offset as usize;
        let data = &bytes[from..from + section.file_size as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                (base + section.rva as usize) as *mut u8,
                data.len(),
            )
        };
    }
    base
}

unsafe fn use_plain_thread_block(base: usize, thread: usize) {
    const LOAD_THREAD_BLOCK: [u8; 12] = [
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0, 0x48, 0x8B, 0x00,
    ];
    const CURRENT_CLIENT_SLOT: u32 = 0x4DC_BBE0;
    let mut load_plain = [0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0x66, 0x90];
    load_plain[2..10].copy_from_slice(&thread.to_le_bytes());
    for load in [
        SET_CURRENT_CLIENT,
        CURRENT_CLIENT_SLOT,
        CURRENT_CLIENT_SLOT + 0x18,
    ] {
        let code = unsafe { code_at(base, load, 12) };
        assert_eq!(code, LOAD_THREAD_BLOCK);
        code.copy_from_slice(&load_plain);
    }
}

unsafe fn connect_shipped(base: usize) {
    let imports: [(usize, usize); 5] = [
        (0x679_3AC8, os_create_semaphore as *const () as usize),
        (0x679_3B20, os_wait as *const () as usize),
        (0x679_3B08, os_release as *const () as usize),
        (0x679_39E0, os_close as *const () as usize),
        (0x679_4358, os_copy as *const () as usize),
    ];
    let quiet = nothing as *const () as usize;
    let replaced: [(usize, usize); 11] = [
        (0x4D9_C130, free as *const () as usize),
        (0x4D9_C140, allocate as *const () as usize),
        (0x4F9_7130, allocate_client as *const () as usize),
        (0x4B40, quiet),
        (0x4D9_DAB0, quiet),
        (RUN_COMMAND as usize, run_command as *const () as usize),
        (0x25A_F600, quiet),
        (0x43A_FE30, quiet),
        (0x43A_FE90, quiet),
        (0x43B_0030, quiet),
        (0x43B_00E0, quiet),
    ];
    unsafe {
        for (slot, function) in imports {
            ((base + slot) as *mut usize).write(function);
        }
        for (rva, function) in replaced {
            jump(base + rva, function);
        }
        count_semaphore_traps(base);
    }
}

unsafe fn count_semaphore_traps(base: usize) {
    const LEAVE: usize = 14;
    let mut count_and_return_null = [
        0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0x00, 0x31, 0xC0, 0xEB, 0,
    ];
    let counter = std::ptr::from_ref(&TITLE_TRAPS) as usize;
    count_and_return_null[2..10].copy_from_slice(&counter.to_le_bytes());
    let after = SEMAPHORE_FAILED as i32 + LEAVE as i32 + 2;
    count_and_return_null[LEAVE + 1] = (SEMAPHORE_RETURN as i32 - after) as i8 as u8;
    unsafe { code_at(base, SEMAPHORE_FAILED, 16) }.copy_from_slice(&count_and_return_null);
}

unsafe fn connect_fake(base: usize) {
    let functions: [(u32, usize); 8] = [
        (FIND_CLIENT, fake_find as *const () as usize),
        (CREATE_CLIENT, fake_create as *const () as usize),
        (CLOSE_HANDLE, os_close as *const () as usize),
        (WAIT_HANDLE, fake_wait as *const () as usize),
        (RELEASE_SEMAPHORE, fake_release as *const () as usize),
        (RUN_COMMAND, run_command as *const () as usize),
        (SET_CURRENT_CLIENT, nothing as *const () as usize),
        (TEARDOWN, fake_teardown as *const () as usize),
    ];
    for (rva, function) in functions {
        unsafe { jump(base + rva as usize, function) };
    }
    let import = (base + CREATE_SEMAPHORE_IMPORT as usize) as *mut usize;
    unsafe { import.write(os_create_semaphore as *const () as usize) };
}

impl Rig {
    fn new(title: Title, slots: Slots) -> Self {
        let alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let base = if title == Title::Fake {
            reserve(FAKE_IMAGE_BYTES)
        } else {
            shipped_image()
        };
        TITLE.store(base, Relaxed);
        if title == Title::Shipped {
            if slots == Slots::Eight {
                unsafe { install(base, really_restore) }.unwrap();
            }
            unsafe { connect_shipped(base) };
        } else {
            unsafe { connect_fake(base) };
        }
        let mut rig = Self {
            title,
            slots,
            base,
            frame: vec![0; CONTEXT_BYTES / 8],
            context: vec![0; CONTEXT_BYTES / 8],
            mixer: vec![0; CONTEXT_BYTES / 8],
            thread: vec![0; CONTEXT_BYTES / 8],
            clock_vtable: vec![nothing as *const () as usize; 64],
            blocks_before: LIVE_BLOCKS.load(Relaxed),
            semaphores_before: LIVE_SEMAPHORES.load(Relaxed),
            _alone: alone,
        };
        if title == Title::Shipped {
            unsafe { use_plain_thread_block(base, rig.thread.as_mut_ptr() as usize) };
        }
        forget_everything();
        rig.start_mixer();
        rig
    }

    fn start_mixer(&mut self) {
        let mixer = self.mixer.as_mut_ptr() as usize;
        let context = self.context.as_mut_ptr() as usize;
        MIXER_BLOCK.store(mixer, Relaxed);
        CLOCK.consume.store(
            self.function(CONSUME, consume as *const () as usize),
            Relaxed,
        );
        self.mixer[0] = self.clock_vtable.as_ptr() as usize;
        unsafe {
            ((mixer + MIXER_STARTED) as *mut u8).write(1);
            ((context + FRAME_CLIENT_NAME) as *mut u32).write(FRAME_NAME);
            (self.at(MIXER) as *mut usize).write(mixer);
            (self.at(FRAME_CONTEXT) as *mut usize).write(context);
            (self.at(0x9AE_9948) as *mut usize).write(self.shared_object());
        }
        completed_mixes().store(FIRST_COMPLETED, Relaxed);
        if self.title == Title::Fake {
            let table = Box::leak(Box::new(
                [const { AtomicPtr::new(null_mut::<Client>()) }; 16],
            ));
            unsafe { (*clients_cell()).store(table.as_mut_ptr(), Relaxed) };
        }
    }

    fn shared_object(&mut self) -> usize {
        const REFERENCES: usize = 0x58;
        let object = self.frame.as_mut_ptr() as usize + 0x1800;
        unsafe { ((object + REFERENCES) as *mut u32).write(2) };
        object
    }

    fn at(&self, rva: u32) -> usize {
        self.base + rva as usize
    }

    fn function(&self, rva: u32, ours: usize) -> usize {
        if self.title == Title::Fake {
            ours
        } else {
            self.at(rva)
        }
    }

    fn create_frame_client(&self) -> u32 {
        let frame = self.frame.as_ptr() as usize;
        let index = (frame + FRAME_CLIENT_INDEX) as *mut u32;
        unsafe {
            if self.title == Title::Fake && self.slots == Slots::Two {
                index.write(fake_create(FRAME_NAME, FRAME_SLOT_BYTES));
            } else {
                let create = self.function(
                    CREATE_FRAME_CLIENT,
                    create_frame_client as *const () as usize,
                );
                std::mem::transmute::<usize, extern "system" fn(usize)>(create)(frame);
            }
            index.read()
        }
    }

    fn create_game_client(&self) -> u32 {
        unsafe { title!(CREATE_CLIENT, fn(u32, u32) -> u32)(GAME_NAME, GAME_SLOT_BYTES) }
    }

    fn wait(&self, index: u32) {
        let wait = self.function(WAIT_FOR_SLOT, wait_for_slot as *const () as usize);
        unsafe { std::mem::transmute::<usize, extern "system" fn(u32)>(wait)(index) };
    }

    fn submit(&self, index: u32, stamp: u32) {
        let submit = self.function(SUBMIT, submit as *const () as usize);
        unsafe { std::mem::transmute::<usize, extern "system" fn(u32, u32)>(submit)(index, stamp) };
        self.check_client(index);
    }

    fn check_client(&self, index: u32) {
        let client = unsafe { &*client_at(index as usize) };
        assert!((0..TITLE_SLOTS as i32).contains(&client.active.load(Relaxed)));
        assert!(unsafe {
            canary_is_intact(std::ptr::from_ref(client).cast(), size_of::<Client>())
        });
    }

    fn write(&self, index: u32, serial: u32, kind: u32) {
        const BYTES: u32 = 8;
        let active = self.function(ACTIVE_SLOT, active_slot as *const () as usize);
        unsafe {
            let slot = &*std::mem::transmute::<usize, extern "system" fn(u32) -> *const Descriptor>(
                active,
            )(index);
            let at = slot.written.load(Relaxed);
            assert!(at + BYTES <= slot.capacity.load(Relaxed));
            assert!(
                !slot.header().unwrap().is_ready(),
                "wrote into a slot the mixer still owns"
            );
            let command = slot.data.load(Relaxed).add(at as usize).cast::<u32>();
            command.write(BYTES << COMMAND_BYTES_SHIFT | kind);
            command.add(1).write(serial);
            slot.written.store(at + BYTES, Relaxed);
        }
    }

    fn send(&self, index: u32, serial: u32, stamp: u32) {
        self.wait(index);
        self.write(index, serial, 0);
        self.submit(index, stamp);
    }

    fn mix(&self) {
        let consume: extern "system" fn(usize) =
            unsafe { std::mem::transmute(CLOCK.consume.load(Relaxed)) };
        consume(self.mixer.as_ptr() as usize);
        completed_mixes().fetch_add(1, Relaxed);
    }

    fn end(&self) {
        unsafe {
            if self.title == Title::Fake {
                teardown(self.mixer.as_ptr() as usize);
            } else {
                std::mem::transmute::<usize, extern "system" fn()>(self.at(0x43A_F570))();
                (self.at(MIXER) as *mut usize).write(self.mixer.as_ptr() as usize);
            }
            assert_eq!(client_count(), 0);
        }
        assert_eq!(
            LIVE_BLOCKS.load(Relaxed),
            self.blocks_before,
            "buffers leaked"
        );
        assert_eq!(
            LIVE_SEMAPHORES.load(Relaxed),
            self.semaphores_before,
            "semaphores leaked"
        );
        assert!(RING.client.load(Relaxed).is_null());
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        CLOCK.is_simulated.store(false, Relaxed);
        SEMAPHORES_LEFT.store(i64::MAX, Relaxed);
        BLOCKS_LEFT.store(i64::MAX, Relaxed);
        unsafe {
            if RING.detach() {
                RING.free_added();
            }
            VirtualFree(self.base as _, 0, MEM_RELEASE);
        }
    }
}

fn forget_everything() {
    let produced = [
        &PRODUCED.submits,
        &PRODUCED.immediate,
        &PRODUCED.other_submits,
        &PRODUCED.frame_waits.count,
        &PRODUCED.frame_waits.long,
        &PRODUCED.frame_waits.total_us,
        &PRODUCED.frame_waits.longest_us,
        &PRODUCED.other_waits.count,
        &PRODUCED.other_waits.long,
        &PRODUCED.other_waits.total_us,
        &PRODUCED.other_waits.longest_us,
        &PRODUCED.two_slot_would_wait,
        &PRODUCED.peak_in_flight,
        &MIXED.consumed,
        &MIXED.other_consumed,
        &MIXED.commands,
        &ATTACH_REFUSALS,
        &ENTRY_MISMATCH_FALLBACKS,
        &BLOCKED_WAITS,
        &CLOCK.now_ns,
        &CLOCK.mixes,
    ];
    for counter in produced {
        counter.store(0, Relaxed);
    }
    TITLE_TRAPS.store(0, Relaxed);
    SEMAPHORE_ARGUMENTS_SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    RAN.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn ran() -> Vec<Ran> {
    std::mem::take(&mut *RAN.lock().unwrap())
}

fn serials() -> Vec<u32> {
    ran().iter().map(|r| r.serial).collect()
}

struct Played {
    ran: Vec<Ran>,
    stamps: Vec<u32>,
    blocked: u64,
}

fn play(rig: &Rig, index: u32, frame_ns: u64, frames: u32) -> Played {
    const COMMANDS: u32 = 3;
    CLOCK.is_simulated.store(true, Relaxed);
    let mut stamps = Vec::new();
    let blocked_before = BLOCKED_WAITS.load(Relaxed);
    for frame in 0..frames {
        rig.wait(index);
        for command in 0..COMMANDS {
            rig.write(index, frame * COMMANDS + command, command);
        }
        rig.write(index, u32::MAX, COMMAND_KIND);
        CLOCK.advance(frame_ns * 6 / 10);
        let stamp = completed_mixes().load(Relaxed);
        stamps.extend([stamp; COMMANDS as usize]);
        rig.submit(index, stamp);
        CLOCK.advance(frame_ns - frame_ns * 6 / 10);
    }
    CLOCK.advance(MIX_TURN_NS * 6);
    CLOCK.is_simulated.store(false, Relaxed);
    Played {
        ran: ran(),
        stamps,
        blocked: BLOCKED_WAITS.load(Relaxed) - blocked_before,
    }
}

fn assert_all_ran_on_time(played: &Played) {
    let serials: Vec<u32> = played.ran.iter().map(|r| r.serial).collect();
    let expected: Vec<u32> = (0..played.stamps.len() as u32).collect();
    assert_eq!(serials, expected);
    for (ran, stamp) in played.ran.iter().zip(&played.stamps) {
        assert_eq!(
            ran.completed,
            stamp + MIN_AGE_MIXES,
            "command {} left at the wrong mix",
            ran.serial
        );
        assert_eq!(ran.kind, ran.serial % 3);
    }
}

fn frame_ns(fps: u64) -> u64 {
    1_000_000_000 / fps
}

fn eight_slots_never_stall(title: Title) {
    let rig = Rig::new(title, Slots::Eight);
    let index = rig.create_frame_client();
    for fps in [90, 120, 240] {
        let played = play(&rig, index, frame_ns(fps), 2_000);
        assert_eq!(played.blocked, 0, "{fps} FPS stalled");
        assert_all_ran_on_time(&played);
    }
    assert_eq!(PRODUCED.submits.load(Relaxed), 6_000);
    assert_eq!(MIXED.consumed.load(Relaxed), 6_000);
    assert_eq!(MIXED.commands.load(Relaxed), 18_000);
    assert_eq!(PRODUCED.frame_waits.count.load(Relaxed), 6_000);
    assert_eq!(PRODUCED.other_waits.count.load(Relaxed), 0);
    assert!(PRODUCED.two_slot_would_wait.load(Relaxed) > 0);
    assert!((3..SLOTS as u64).contains(&PRODUCED.peak_in_flight.load(Relaxed)));
    rig.end();
}

fn two_slots_do_stall(title: Title) {
    let rig = Rig::new(title, Slots::Two);
    let index = rig.create_frame_client();
    for fps in [90, 120, 240] {
        let played = play(&rig, index, frame_ns(fps), 2_000);
        assert!(played.blocked > 0, "{fps} FPS never stalled on two slots");
        assert_all_ran_on_time(&played);
    }
    rig.end();
}

#[test]
fn eight_slots_never_stall_on_the_skipped_mix_cadence() {
    eight_slots_never_stall(Title::Fake);
}

#[test]
fn two_slots_stall_on_the_same_cadence() {
    two_slots_do_stall(Title::Fake);
}

fn immediate_passes_an_unready_slot(title: Title) {
    let rig = Rig::new(title, Slots::Eight);
    let index = rig.create_frame_client();
    let now = completed_mixes().load(Relaxed);
    rig.send(index, 1, now);
    rig.send(index, 2, 0);
    rig.mix();
    assert_eq!(serials(), [2]);
    rig.mix();
    rig.mix();
    assert!(serials().is_empty());
    rig.mix();
    assert_eq!(serials(), [1]);
    assert_eq!(PRODUCED.immediate.load(Relaxed), 1);
    rig.end();
}

#[test]
fn a_zero_stamp_passes_an_older_slot_that_is_not_due() {
    immediate_passes_an_unready_slot(Title::Fake);
}

fn due_slots_run_in_submit_order(title: Title) {
    let rig = Rig::new(title, Slots::Eight);
    let index = rig.create_frame_client();
    for start in (0..40).step_by(SLOTS) {
        let expected: Vec<u32> = (start..start + SLOTS as u32).collect();
        for &serial in &expected {
            rig.send(index, serial, if serial % 3 == 0 { 0 } else { serial % 5 });
        }
        rig.mix();
        assert_eq!(serials(), expected);
        rig.send(index, 1_000, 0);
        rig.mix();
        assert_eq!(serials(), [1_000]);
    }
    assert_eq!(PRODUCED.peak_in_flight.load(Relaxed), SLOTS as u64);
    rig.end();
}

#[test]
fn slots_due_together_run_in_submit_order_from_every_offset() {
    due_slots_run_in_submit_order(Title::Fake);
}

fn full_ring_waits(title: Title) {
    const HELD: Duration = Duration::from_millis(60);
    let rig = Rig::new(title, Slots::Eight);
    let index = rig.create_frame_client();
    for serial in 0..SLOTS as u32 {
        rig.send(index, serial, FIRST_COMPLETED + serial);
    }
    assert_eq!(BLOCKED_WAITS.load(Relaxed), 0);
    std::thread::scope(|scope| {
        let wait = rig.function(WAIT_FOR_SLOT, wait_for_slot as *const () as usize);
        let waiter = scope.spawn(move || unsafe {
            std::mem::transmute::<usize, extern "system" fn(u32)>(wait)(index)
        });
        while BLOCKED_WAITS.load(Relaxed) == 0 {
            std::thread::yield_now();
        }
        for _ in 0..MIN_AGE_MIXES {
            rig.mix();
        }
        std::thread::sleep(HELD);
        assert!(
            !waiter.is_finished(),
            "a full ring let the producer through"
        );
        assert!(serials().is_empty());
        rig.mix();
        waiter.join().unwrap();
    });
    assert_eq!(serials(), [0]);
    rig.write(index, 8, 0);
    rig.submit(index, 0);
    rig.mix();
    assert_eq!(serials(), [1, 8]);
    let held_us = HELD.as_micros() as u64 * 9 / 10;
    assert!(PRODUCED.frame_waits.long.load(Relaxed) >= 1);
    assert!(PRODUCED.frame_waits.longest_us.load(Relaxed) >= held_us);
    assert_eq!(PRODUCED.other_waits.count.load(Relaxed), 0);
    rig.end();
}

#[test]
fn a_full_ring_blocks_until_the_mixer_takes_the_oldest_slot() {
    full_ring_waits(Title::Fake);
}

#[test]
fn waits_are_counted_apart_for_the_frame_client_and_every_other_client() {
    let rig = Rig::new(Title::Fake, Slots::Eight);
    let frame = rig.create_frame_client();
    let game = rig.create_game_client();
    rig.send(frame, 0, 0);
    for serial in 1..3 {
        rig.send(game, serial, 0);
    }
    let counts = || {
        [&PRODUCED.frame_waits, &PRODUCED.other_waits].map(|waits| waits.count.load(Relaxed))
    };
    assert_eq!(counts(), [1, 2]);
    PRODUCED.frame_waits.note(LONG_WAIT_US);
    PRODUCED.other_waits.note(LONG_WAIT_US * 10_000_000);
    assert_eq!(counts(), [2, 3]);
    assert!(PRODUCED.frame_waits.longest_us.load(Relaxed) < LONG_WAIT_US * 10_000_000);
    assert_eq!(
        PRODUCED.other_waits.longest_us.load(Relaxed),
        LONG_WAIT_US * 10_000_000
    );
    assert!(PRODUCED.other_waits.long.load(Relaxed) >= 1);
    let line = summary("exit");
    assert!(line.contains(" other_max_wait_us=1000000000 "), "{line}");
    rig.mix();
    rig.end();
}

fn title_says_due(stamp: u32, completed: u32) -> bool {
    const DUE_CHECK: u32 = 0x43A_6BE6;
    const NOT_DUE: usize = 0x75;
    let check = RELIED_ON.iter().find(|(rva, _)| *rva == DUE_CHECK).unwrap().1;
    let mut code = vec![0x89, 0xD0];
    code.extend(check);
    let not_due_at = code.len() + NOT_DUE;
    code.extend([0xB8, 1, 0, 0, 0, 0xC3]);
    code.resize(not_due_at, 0xCC);
    code.extend([0x31, 0xC0, 0xC3]);
    unsafe {
        let page = VirtualAlloc(null(), code.len(), MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        assert!(!page.is_null());
        std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
        let check: extern "system" fn(u32, u32) -> u32 = std::mem::transmute(page);
        let is_due = check(stamp, completed) == 1;
        VirtualFree(page, 0, MEM_RELEASE);
        is_due
    }
}

#[test]
fn the_age_check_answers_like_the_title_code_from_the_first_mix_to_the_wrap() {
    let near_both_ends = || (0..=6).chain(u32::MAX - 6..=u32::MAX);
    for stamp in near_both_ends() {
        let header = Header::new();
        header.stamp.store(stamp, Relaxed);
        for completed in near_both_ends() {
            assert_eq!(
                header.is_due(completed),
                title_says_due(stamp, completed),
                "stamp {stamp:#x} completed {completed:#x}"
            );
        }
    }
    let due_at = [0, 1, 2, 3].map(|completed| title_says_due(0, completed));
    assert_eq!(due_at, [false, false, false, true]);
}

fn a_zero_stamp_waits_for_the_third_mix(title: Title, slots: Slots) {
    let rig = Rig::new(title, slots);
    let frame = rig.create_frame_client();
    let game = rig.create_game_client();
    completed_mixes().store(0, Relaxed);
    rig.send(frame, 1, 0);
    rig.send(game, 2, 0);
    for completed in 0..=3 {
        assert_eq!(completed_mixes().load(Relaxed), completed);
        rig.mix();
        let expected: &[u32] = if completed < 3 { &[] } else { &[1, 2] };
        assert_eq!(serials(), expected, "after {completed} completed mixes");
    }
    rig.end();
}

#[test]
fn a_zero_stamp_runs_once_three_mixes_have_completed() {
    a_zero_stamp_waits_for_the_third_mix(Title::Fake, Slots::Eight);
    a_zero_stamp_waits_for_the_third_mix(Title::Fake, Slots::Two);
}

fn sequence_wraps(title: Title) {
    let rig = Rig::new(title, Slots::Eight);
    let index = rig.create_frame_client();
    unsafe {
        (*client_at(index as usize))
            .next_sequence
            .store(0u32.wrapping_sub(4_000), Relaxed)
    };
    let played = play(&rig, index, frame_ns(240), 20_000);
    assert_eq!(played.blocked, 0);
    assert_all_ran_on_time(&played);
    let client = unsafe { &*client_at(index as usize) };
    assert_eq!(client.next_sequence.load(Relaxed), 16_000);
    assert_eq!(client.last_consumed.load(Relaxed), 15_999);
    rig.end();
}

#[test]
fn twenty_thousand_frames_cross_the_sequence_wrap() {
    sequence_wraps(Title::Fake);
}

fn teardown_and_restart(title: Title) {
    let mut rig = Rig::new(title, Slots::Eight);
    for round in 0..3 {
        let index = rig.create_frame_client();
        let game = rig.create_game_client();
        assert_eq!((index, game), (0, 1));
        assert_eq!(
            LIVE_SEMAPHORES.load(Relaxed) - rig.semaphores_before,
            (SLOTS + TITLE_SLOTS) as i64
        );
        for serial in 0..5 + round {
            rig.send(index, serial, FIRST_COMPLETED);
        }
        rig.end();
        rig.mix();
        assert!(serials().is_empty());
        rig.start_mixer();
    }
    let index = rig.create_frame_client();
    rig.create_frame_client();
    assert_eq!(unsafe { client_count() }, 1);
    let played = play(&rig, index, frame_ns(120), 100);
    assert_eq!(played.blocked, 0);
    assert_all_ran_on_time(&played);
    assert_eq!(ATTACH_REFUSALS.load(Relaxed), 0);
    rig.end();
}

#[test]
fn teardown_frees_every_slot_and_the_ring_can_start_again() {
    teardown_and_restart(Title::Fake);
}

fn blocks_for_client(title: Title) -> i64 {
    let client_table = i64::from(title == Title::Shipped);
    1 + TITLE_SLOTS as i64 + client_table
}

fn refused_growth_keeps_two_slots(title: Title, left: &AtomicI64, granted: i64) {
    let rig = Rig::new(title, Slots::Eight);
    left.store(granted, Relaxed);
    let index = rig.create_frame_client();
    left.store(i64::MAX, Relaxed);
    assert_eq!(ATTACH_REFUSALS.load(Relaxed), 1);
    assert_eq!(TITLE_TRAPS.load(Relaxed), 0, "the title would have stopped");
    assert!(RING.client.load(Relaxed).is_null());
    assert_eq!(
        LIVE_BLOCKS.load(Relaxed) - rig.blocks_before,
        blocks_for_client(title)
    );
    assert_eq!(
        LIVE_SEMAPHORES.load(Relaxed) - rig.semaphores_before,
        TITLE_SLOTS as i64
    );
    let played = play(&rig, index, frame_ns(120), 500);
    assert!(played.blocked > 0);
    assert_all_ran_on_time(&played);
    assert_eq!(PRODUCED.submits.load(Relaxed), 0);
    assert_eq!(PRODUCED.other_submits.load(Relaxed), 500);
    rig.end();
}

fn any_refused_slot_keeps_two_slots(title: Title) {
    for granted in 0..ADDED_SLOTS as i64 {
        refused_growth_keeps_two_slots(title, &SEMAPHORES_LEFT, TITLE_SLOTS as i64 + granted);
        refused_growth_keeps_two_slots(title, &BLOCKS_LEFT, blocks_for_client(title) + granted);
    }
}

#[test]
fn a_ring_that_cannot_grow_leaves_a_working_two_slot_client() {
    any_refused_slot_keeps_two_slots(Title::Fake);
}

fn a_refused_ring_grows_next_time(title: Title) {
    let mut rig = Rig::new(title, Slots::Eight);
    SEMAPHORES_LEFT.store(TITLE_SLOTS as i64 + 4, Relaxed);
    rig.create_frame_client();
    SEMAPHORES_LEFT.store(i64::MAX, Relaxed);
    assert_eq!(ATTACH_REFUSALS.load(Relaxed), 1);
    rig.end();
    rig.start_mixer();
    let index = rig.create_frame_client();
    assert_eq!(ATTACH_REFUSALS.load(Relaxed), 1);
    let played = play(&rig, index, frame_ns(240), 500);
    assert_eq!(played.blocked, 0);
    assert_all_ran_on_time(&played);
    rig.end();
}

#[test]
fn a_ring_refused_once_can_grow_for_the_next_client() {
    a_refused_ring_grows_next_time(Title::Fake);
}

unsafe fn begin_submit(index: u32, stamp: u32) -> Numbered<'static> {
    unsafe {
        let client = client_at(index as usize);
        let header = (*slot_being_written(client)).header().unwrap();
        Numbered::new(&*client, header, stamp)
    }
}

fn run_at(serial: u32, completed: u32) -> Ran {
    Ran {
        serial,
        kind: 0,
        completed,
    }
}

#[test]
fn a_submit_paused_before_ready_still_runs_on_the_mix_it_is_due() {
    let rig = Rig::new(Title::Fake, Slots::Eight);
    let index = rig.create_frame_client();
    let client = unsafe { &*client_at(index as usize) };
    client.next_sequence.store(0u32.wrapping_sub(16), Relaxed);
    let mut serial = 0;
    for _ in 0..4 * SLOTS {
        for paused_mixes in 0..=MIN_AGE_MIXES + 2 {
            let stamp = completed_mixes().load(Relaxed);
            rig.send(index, serial, stamp);
            rig.wait(index);
            rig.write(index, serial + 1, 0);
            let sequence = client.next_sequence.load(Relaxed);
            let paused = unsafe { begin_submit(index, stamp) };
            assert_eq!(
                client.next_sequence.load(Relaxed),
                sequence.wrapping_add(1),
                "the sequence must move before the slot is ready"
            );
            for _ in 0..paused_mixes {
                rig.mix();
            }
            let published_at = completed_mixes().load(Relaxed);
            paused.publish();
            for _ in 0..=MIN_AGE_MIXES {
                rig.mix();
            }
            let due = stamp + MIN_AGE_MIXES;
            assert_eq!(
                ran(),
                [
                    run_at(serial, due),
                    run_at(serial + 1, due.max(published_at))
                ],
                "paused for {paused_mixes} mixes"
            );
            serial += 2;
        }
    }
    rig.end();
}

fn slot_published_while_an_older_one_runs(title: Title, slots: Slots) {
    let rig = Rig::new(title, slots);
    let index = rig.create_frame_client();
    let client = unsafe { &*client_at(index as usize) };
    for serial in (0..8 * SLOTS as u32).step_by(2) {
        let stamp = completed_mixes().load(Relaxed);
        rig.send(index, serial, stamp);
        rig.wait(index);
        rig.write(index, serial + 1, 0);
        let mut paused = Some(unsafe { begin_submit(index, stamp) });
        WHILE_RUNNING.set(Some(Box::new(move |running| {
            if running == serial
                && let Some(paused) = paused.take()
            {
                paused.publish();
            }
        })));
        for _ in 0..=MIN_AGE_MIXES + 1 {
            rig.mix();
        }
        WHILE_RUNNING.set(None);
        if slots == Slots::Two {
            client.active.store(
                (client.active.load(Relaxed) + 1) % TITLE_SLOTS as i32,
                Relaxed,
            );
        }
        let due = stamp + MIN_AGE_MIXES;
        assert_eq!(ran(), [run_at(serial, due), run_at(serial + 1, due)]);
    }
    rig.end();
}

#[test]
fn a_slot_published_while_an_older_one_runs_is_taken_on_the_same_mix() {
    slot_published_while_an_older_one_runs(Title::Fake, Slots::Eight);
}

#[test]
fn a_producer_that_refills_during_the_mix_gets_at_most_eight_slots_taken() {
    const LAST: u32 = 5 * SLOTS as u32;
    let rig = Rc::new(Rig::new(Title::Fake, Slots::Eight));
    let index = rig.create_frame_client();
    rig.send(index, 0, 0);
    let producer = Rc::clone(&rig);
    WHILE_RUNNING.set(Some(Box::new(move |running| {
        if running < LAST {
            producer.send(index, running + 1, 0);
        }
    })));
    let first = completed_mixes().load(Relaxed);
    for _ in 0..6 {
        rig.mix();
    }
    WHILE_RUNNING.set(None);
    let expected: Vec<_> = (0..=LAST)
        .map(|serial| run_at(serial, first + serial / SLOTS as u32))
        .collect();
    assert_eq!(ran(), expected);
    rig.end();
}

fn ready_slot_runs_with_a_lagging_counter(title: Title) {
    let rig = Rig::new(title, Slots::Eight);
    let index = rig.create_frame_client();
    let client = unsafe { &*client_at(index as usize) };
    client.next_sequence.store(0u32.wrapping_sub(16), Relaxed);
    for serial in 0..4 * SLOTS as u32 {
        let stamp = completed_mixes().load(Relaxed);
        rig.wait(index);
        rig.write(index, serial, 0);
        let sequence = client.next_sequence.load(Relaxed);
        rig.submit(index, stamp);
        client.next_sequence.store(sequence, Release);
        for _ in 0..=MIN_AGE_MIXES {
            rig.mix();
        }
        assert_eq!(ran(), [run_at(serial, stamp + MIN_AGE_MIXES)]);
        client
            .next_sequence
            .store(sequence.wrapping_add(1), Release);
    }
    rig.end();
}

#[test]
fn a_ready_due_slot_runs_even_when_the_sequence_counter_lags() {
    ready_slot_runs_with_a_lagging_counter(Title::Fake);
}

#[test]
fn slots_published_during_the_scan_are_taken_with_everything_before_them() {
    const OLDER: u32 = 0b0100_0000;
    const NEWER: u32 = 0b1000_0000;
    let scans = |script: &'static [u32]| {
        let at = Cell::new(0);
        settled(|| {
            let ready = script[at.get().min(script.len() - 1)];
            at.set(at.get() + 1);
            ready
        })
    };
    assert_eq!(scans(&[0]), 0);
    assert_eq!(scans(&[NEWER, OLDER | NEWER]), OLDER | NEWER);
    assert_eq!(
        scans(&[0, NEWER, OLDER | NEWER, OLDER | NEWER | 1]),
        OLDER | NEWER | 1
    );
}

#[test]
fn nothing_happens_without_a_mixer_or_a_client() {
    let rig = Rig::new(Title::Fake, Slots::Eight);
    let index = rig.create_frame_client();
    assert!(active_slot(-1).is_null());
    submit(NO_CLIENT, 5);
    assert_eq!(
        unsafe { (*client_at(index as usize)).next_sequence.load(Relaxed) },
        0
    );
    unsafe { (rig.at(MIXER) as *mut usize).write(0) };
    wait_for_slot(index as i32);
    create_frame_client(rig.frame.as_ptr() as usize);
    assert_eq!(PRODUCED.frame_waits.count.load(Relaxed), 0);
    assert_eq!(unsafe { client_count() }, 1);
    unsafe { (rig.at(MIXER) as *mut usize).write(rig.mixer.as_ptr() as usize) };
    rig.end();
}

fn producer_and_mixer_race(title: Title) {
    const FRAMES: u32 = 30_000;
    let rig = Rig::new(title, Slots::Eight);
    let index = rig.create_frame_client();
    let is_done = AtomicBool::new(false);
    let mut stamps = Vec::new();
    let mut latest = Vec::new();
    std::thread::scope(|scope| {
        let mixing = scope.spawn(|| {
            while !is_done.load(Acquire) {
                rig.mix();
                std::hint::spin_loop();
            }
            for _ in 0..=MIN_AGE_MIXES {
                rig.mix();
            }
        });
        for serial in 0..FRAMES {
            let stamp = completed_mixes().load(Relaxed);
            stamps.push(stamp);
            rig.send(index, serial, stamp);
            let first_whole_mix = completed_mixes().load(Relaxed) + 1;
            latest.push(first_whole_mix.max(stamp + MIN_AGE_MIXES));
        }
        is_done.store(true, Release);
        mixing.join().unwrap();
    });
    let ran = ran();
    assert_eq!(
        ran.iter().map(|r| r.serial).collect::<Vec<_>>(),
        (0..FRAMES).collect::<Vec<_>>()
    );
    for (ran, stamp) in ran.iter().zip(&stamps) {
        assert!(
            ran.completed >= stamp + MIN_AGE_MIXES,
            "command {} left early",
            ran.serial
        );
    }
    for (ran, latest) in ran.iter().zip(&latest) {
        assert!(
            ran.completed <= *latest,
            "command {} missed a mix it was ready and due for",
            ran.serial
        );
    }
    rig.end();
}

#[test]
fn a_racing_producer_and_mixer_run_every_command_once_in_order() {
    producer_and_mixer_race(Title::Fake);
}

fn sites() -> Vec<(u32, Vec<u8>)> {
    let replaced = entries().map(|e| (e.rva, e.code.to_vec()));
    let relied_on = RELIED_ON.map(|(rva, code)| (rva, code.to_vec()));
    let call = (TEARDOWN_CALL, TEARDOWN_CALL_CODE.to_vec());
    replaced
        .into_iter()
        .chain(relied_on)
        .chain([call])
        .collect()
}

unsafe fn code_at(base: usize, rva: u32, bytes: usize) -> &'static mut [u8] {
    unsafe { std::slice::from_raw_parts_mut((base + rva as usize) as *mut u8, bytes) }
}

#[test]
fn one_wrong_byte_anywhere_leaves_the_whole_title_untouched() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let base = reserve(FAKE_IMAGE_BYTES);
    let sites = sites();
    for (rva, code) in &sites {
        unsafe { code_at(base, *rva, code.len()) }.copy_from_slice(code);
    }
    for (wrong, code) in &sites {
        let flip = |at: usize| unsafe { code_at(base, *wrong, code.len())[at] ^= 0x10 };
        for at in 0..code.len() {
            flip(at);
            let refused = unsafe { install(base, really_restore) }.unwrap_err();
            let Refusal::Unchanged(why) = refused else {
                panic!("{refused:?}");
            };
            assert!(why.contains(&format!("{wrong:#x}")), "{why}");
            flip(at);
            for (rva, code) in &sites {
                assert_eq!(unsafe { code_at(base, *rva, code.len()) }, code.as_slice());
            }
        }
    }
    unsafe { install(base, really_restore) }.unwrap();
    for entry in entries() {
        assert_eq!(unsafe { code_at(base, entry.rva, 1) }, [0xE9]);
    }
    assert_ne!(
        unsafe { code_at(base, TEARDOWN_CALL, 5) },
        TEARDOWN_CALL_CODE
    );
    unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
}

fn really_restore(site: &SavedPatch) -> Result<(), String> {
    unsafe { site.restore() }
}

fn write_sites(base: usize) {
    for (rva, code) in sites() {
        unsafe { code_at(base, rva, code.len()) }.copy_from_slice(&code);
    }
}

fn replaced_sites(base: usize) -> Vec<SavedPatch> {
    let entries = entries().map(|e| (e.rva, e.code.to_vec()));
    let call = (TEARDOWN_CALL, TEARDOWN_CALL_CODE.to_vec());
    let saved = |(rva, orig)| SavedPatch {
        addr: base + rva as usize,
        orig,
    };
    entries.into_iter().chain([call]).map(saved).collect()
}

fn altered_sites(base: usize) -> Vec<usize> {
    let is_altered =
        |site: &SavedPatch| unsafe { title_code(site.addr, site.orig.len()) } != site.orig;
    let mut altered = replaced_sites(base);
    altered.retain(is_altered);
    altered.iter().map(|site| site.addr).collect()
}

#[test]
fn rollback_restores_every_other_site_when_one_refuses() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let base = reserve(FAKE_IMAGE_BYTES);
    let originals = replaced_sites(base);
    assert_eq!(originals.len(), 6);
    let replace_all = || {
        write_sites(base);
        unsafe { install(base, really_restore) }.unwrap();
        assert_eq!(altered_sites(base).len(), originals.len());
    };
    for stuck in originals.iter().map(|site| site.addr) {
        let refuse = |site: &SavedPatch| match site.addr == stuck {
            true => Err(format!("protection refused at {stuck:#x}")),
            false => really_restore(site),
        };
        replace_all();
        let left = unsafe { put_back(&originals, refuse) }.unwrap_err();
        assert_eq!(altered_sites(base), [stuck]);
        assert!(left.contains(&format!("protection refused at {stuck:#x}")));
        assert!(left.contains(&format!("{stuck:#x} is still altered")));

        let restore_then_complain = |site: &SavedPatch| {
            really_restore(site)?;
            refuse(site)
        };
        replace_all();
        assert!(unsafe { put_back(&originals, restore_then_complain) }.is_err());
        assert!(altered_sites(base).is_empty());

        let claim_success = |site: &SavedPatch| match site.addr == stuck {
            true => Ok(()),
            false => really_restore(site),
        };
        replace_all();
        let left = unsafe { put_back(&originals, claim_success) }.unwrap_err();
        assert_eq!(left, format!("{stuck:#x} is still altered"));
        assert_eq!(altered_sites(base), [stuck]);
    }
    replace_all();
    unsafe { put_back(&originals, really_restore) }.unwrap();
    assert!(altered_sites(base).is_empty());
    unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
}

struct PartlyLocked {
    base: usize,
}

impl PartlyLocked {
    const LOCKED: usize = 0x43A_0000;
    const LOCKED_BYTES: usize = 0x1_0000;
    const AFTER: usize = Self::LOCKED + Self::LOCKED_BYTES;

    fn new() -> Self {
        let base = (0..100).find_map(|_| Self::reserve_around_the_hole());
        let base = base.expect("room for an image around a mapped view");
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null(),
                PAGE_READWRITE,
                0,
                Self::LOCKED_BYTES as u32,
                null(),
            )
        };
        assert!(!section.is_null());
        let map = |access| {
            let at = (base + Self::LOCKED) as *const c_void;
            let view = unsafe { MapViewOfFileEx(section, access, 0, 0, 0, at) };
            assert_eq!(view.Value as usize, base + Self::LOCKED);
            view
        };
        let writable = map(FILE_MAP_READ | FILE_MAP_WRITE);
        write_sites(base);
        assert_ne!(unsafe { UnmapViewOfFile(writable) }, 0);
        map(FILE_MAP_READ);
        assert_ne!(unsafe { CloseHandle(section) }, 0);
        Self { base }
    }

    fn reserve_around_the_hole() -> Option<usize> {
        let base = reserve(FAKE_IMAGE_BYTES);
        let commit = |at: usize, bytes| unsafe {
            VirtualAlloc(
                at as _,
                bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        let before = commit(base, Self::LOCKED);
        let after = commit(base + Self::AFTER, FAKE_IMAGE_BYTES - Self::AFTER);
        if !before.is_null() && !after.is_null() {
            return Some(base);
        }
        for part in [before, after] {
            if !part.is_null() {
                unsafe { VirtualFree(part, 0, MEM_RELEASE) };
            }
        }
        None
    }
}

impl Drop for PartlyLocked {
    fn drop(&mut self) {
        let locked = MEMORY_MAPPED_VIEW_ADDRESS {
            Value: (self.base + Self::LOCKED) as _,
        };
        unsafe {
            UnmapViewOfFile(locked);
            VirtualFree(self.base as _, 0, MEM_RELEASE);
            VirtualFree((self.base + Self::AFTER) as _, 0, MEM_RELEASE);
        }
    }
}

#[test]
fn an_install_the_system_refuses_halfway_is_undone_or_reported_as_mixed() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let image = PartlyLocked::new();
    let placed = [CREATE_FRAME_CLIENT, WAIT_FOR_SLOT, SUBMIT, ACTIVE_SLOT]
        .map(|rva| image.base + rva as usize);
    let tried = Mutex::new(Vec::new());
    let refused = unsafe {
        install(image.base, |site| {
            tried.lock().unwrap().push(site.addr);
            really_restore(site)
        })
    };
    let Err(Refusal::Unchanged(why)) = refused else {
        panic!("{refused:?}");
    };
    assert!(why.contains(&format!("{CONSUME:#x}")), "{why}");
    assert!(altered_sites(image.base).is_empty());
    let mut tried = tried.into_inner().unwrap();
    tried.reverse();
    assert_eq!(tried, placed);

    let refused = unsafe { install(image.base, all_but_the_getter) };
    let Err(Refusal::Mixed(why)) = refused else {
        panic!("{refused:?}");
    };
    assert!(why.contains("the getter stays"), "{why}");
    assert_eq!(altered_sites(image.base), [placed[3]]);
}

fn all_but_the_getter(site: &SavedPatch) -> Result<(), String> {
    if site.orig == entries()[3].code {
        return Err("the getter stays".into());
    }
    really_restore(site)
}

#[test]
fn a_rollback_that_fails_stops_the_process_before_the_title_runs() {
    const CHILD: &str = "LARP_TEST_AUDIO_RING_ROLLBACK";
    const BOOTED: &str = "the title would run now";
    const NAME: &str =
        "audio_cmd_ring::tests::a_rollback_that_fails_stops_the_process_before_the_title_runs";
    if let Ok(case) = std::env::var(CHILD) {
        larp_core::logging::init();
        let image = PartlyLocked::new();
        let is_on = is_installed(if case == "stuck" {
            unsafe { install(image.base, all_but_the_getter) }
        } else {
            unsafe { install(image.base, really_restore) }
        });
        println!("{BOOTED}, ring {is_on}");
        return;
    }
    let run = |case: &str| {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env(CHILD, case)
            .env("LARP_LOG", "error")
            .env("LARP_LOG_SYNC", "1")
            .env_remove("LARP_LOG_FILE")
            .output()
            .unwrap();
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        (output.status.success(), said)
    };
    let (is_success, said) = run("undone");
    assert!(is_success, "{said}");
    assert!(said.contains(&format!("{BOOTED}, ring false")), "{said}");
    let (is_success, said) = run("stuck");
    assert!(!is_success, "{said}");
    assert!(!said.contains(BOOTED), "{said}");
    assert!(said.contains("the getter stays"), "{said}");
    assert!(said.contains("part replaced"), "{said}");
}

#[test]
fn the_ring_is_on_unless_it_is_turned_off() {
    for value in ["0", " off ", "FALSE", "no"] {
        assert!(!is_requested(Some(value)), "{value}");
    }
    for value in [
        None,
        Some(""),
        Some("2"),
        Some("1"),
        Some(" on "),
        Some("TRUE"),
        Some("yes"),
    ] {
        assert!(is_requested(value), "{value:?}");
    }
}

#[test]
fn the_banner_and_counters_name_every_field_the_bench_reads() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        banner(true, true).starts_with("LARP_AUDIO_RING_8=1 audio_cmd_ring: enabled=true slots=8 ")
    );
    assert!(
        banner(false, false)
            .starts_with("LARP_AUDIO_RING_8=0 audio_cmd_ring: enabled=false slots=2 ")
    );
    let line = summary("exit");
    for field in [
        "submits",
        "consumed",
        "immediate_stamp0",
        "frame_waits_over_100us",
        "frame_max_wait_us",
        "other_waits_over_100us",
        "other_max_wait_us",
        "peak_inflight",
        "entry_mismatch_fallbacks",
    ] {
        assert!(
            line.contains(&format!(" {field}=")),
            "{field} is missing from {line}"
        );
    }
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_code_matches_every_site() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let base = shipped_image();
    for (rva, code) in sites() {
        assert_eq!(
            unsafe { code_at(base, rva, code.len()) },
            code.as_slice(),
            "{rva:#x}"
        );
    }
    unsafe { install(base, really_restore) }.unwrap();
    unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_never_stalls() {
    eight_slots_never_stall(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_lets_a_zero_stamp_pass() {
    immediate_passes_an_unready_slot(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_runs_a_zero_stamp_once_three_mixes_have_completed() {
    a_zero_stamp_waits_for_the_third_mix(Title::Shipped, Slots::Two);
    a_zero_stamp_waits_for_the_third_mix(Title::Shipped, Slots::Eight);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_runs_due_slots_in_order() {
    due_slots_run_in_submit_order(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_waits_on_a_full_ring() {
    full_ring_waits(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_crosses_the_sequence_wrap() {
    sequence_wraps(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_frees_every_slot_and_restarts() {
    teardown_and_restart(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_keeps_two_slots_when_it_cannot_grow() {
    any_refused_slot_keeps_two_slots(Title::Shipped);
    a_refused_ring_grows_next_time(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_constructors_would_trap_on_a_refused_slot() {
    let _rig = Rig::new(Title::Shipped, Slots::Eight);
    let headers = [const { Header::new() }; 2];
    let slot = Descriptor::new();
    SEMAPHORES_LEFT.store(0, Relaxed);
    BLOCKS_LEFT.store(0, Relaxed);
    unsafe { title!(MAKE_HEADER_PAIR, fn(*const Header) -> usize)(headers.as_ptr()) };
    assert_eq!(TITLE_TRAPS.load(Relaxed), 2);
    unsafe {
        title!(
            MAKE_DESCRIPTOR,
            fn(*const Descriptor, u32, *const Header, u32)
        )(&slot, FRAME_SLOT_BYTES, &headers[0], FRAME_NAME)
    };
    assert_eq!(TITLE_TRAPS.load(Relaxed), 3);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_runs_a_ready_slot_when_the_counter_lags() {
    ready_slot_runs_with_a_lagging_counter(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_its_own_two_slots_takes_a_slot_published_while_an_older_one_runs() {
    slot_published_while_an_older_one_runs(Title::Shipped, Slots::Two);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_takes_a_slot_published_while_an_older_one_runs() {
    slot_published_while_an_older_one_runs(Title::Shipped, Slots::Eight);
}

const HEADER_BYTES: usize = size_of::<Header>();
const DESCRIPTOR_BYTES: usize = size_of::<Descriptor>();

#[repr(C, align(16))]
struct Raw<const BYTES: usize>([u8; BYTES]);

unsafe fn bytes_of<const BYTES: usize, T>(of: &T) -> [u8; BYTES] {
    assert_eq!(size_of::<T>(), BYTES);
    unsafe { std::ptr::from_ref(of).cast::<[u8; BYTES]>().read() }
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_constructors_and_ours_lay_out_the_same_bytes() {
    const SEMAPHORE: std::ops::Range<usize> = 0..8;
    const DATA: std::ops::Range<usize> = 8..16;
    const OWNS_DATA: usize = 0x14;
    let rig = Rig::new(Title::Shipped, Slots::Eight);
    let title_made = |fill: u8| {
        let mut pair = Raw([fill; 2 * HEADER_BYTES]);
        let made =
            unsafe { title!(MAKE_HEADER_PAIR, fn(*mut u8) -> *mut c_void)(pair.0.as_mut_ptr()) };
        assert_eq!(made as usize, pair.0.as_ptr() as usize);
        let (headers, rest) = pair.0.as_chunks::<HEADER_BYTES>();
        assert!(rest.is_empty());
        let headers = [headers[0], headers[1]];
        for header in headers {
            let semaphore = usize::from_le_bytes(header[SEMAPHORE].try_into().unwrap());
            assert_ne!(semaphore, 0);
            os_close(semaphore as _);
        }
        assert_eq!(headers[0][8..], headers[1][8..]);
        headers[0]
    };
    let on_zeros = title_made(0);
    let on_noise = title_made(CANARY);
    SEMAPHORE_ARGUMENTS_SEEN.lock().unwrap().clear();

    let index = rig.create_frame_client();
    for header in &RING.added_headers {
        let ours: [u8; HEADER_BYTES] = unsafe { bytes_of(header) };
        assert_ne!(ours[SEMAPHORE], [0; 8]);
        assert_eq!(ours[8..], on_zeros[8..]);
    }
    let seen = SEMAPHORE_ARGUMENTS_SEEN.lock().unwrap().clone();
    assert_eq!(seen, [(0, 1, 0x7FFF, 0, 0, 0x10_0002); SLOTS]);

    let noisy = Raw([CANARY; HEADER_BYTES]);
    let reused = unsafe { &*noisy.0.as_ptr().cast::<Header>() };
    assert!(unsafe { reused.open() });
    let ours: [u8; HEADER_BYTES] = unsafe { bytes_of(reused) };
    unsafe { reused.close() };
    let mut title_writes = 0;
    for at in (SEMAPHORE.end..HEADER_BYTES).filter(|&at| on_zeros[at] == on_noise[at]) {
        assert_eq!(ours[at], on_zeros[at], "header byte {at:#x}");
        title_writes += 1;
    }
    assert_eq!(title_writes, 0x14 + 4 + 1 + 4 + 4);

    let title_slot = Raw([0; DESCRIPTOR_BYTES]);
    let title_slot = unsafe { &*title_slot.0.as_ptr().cast::<Descriptor>() };
    unsafe {
        title!(
            MAKE_DESCRIPTOR,
            fn(*const Descriptor, u32, *const Header, u32)
        )(
            title_slot,
            FRAME_SLOT_BYTES,
            &RING.added_headers[0],
            FRAME_NAME,
        )
    };
    let mut expected: [u8; DESCRIPTOR_BYTES] = unsafe { bytes_of(title_slot) };
    let mut ours: [u8; DESCRIPTOR_BYTES] = unsafe { bytes_of(&RING.added_slots[0]) };
    assert_eq!((expected[OWNS_DATA], ours[OWNS_DATA]), (1, 0));
    assert_ne!(ours[DATA], [0; 8]);
    for slot in [&mut expected, &mut ours] {
        slot[DATA].fill(0);
        slot[OWNS_DATA] = 0;
    }
    assert_eq!(ours, expected);
    free(title_slot.data.load(Relaxed));

    rig.send(index, 1, 0);
    rig.mix();
    assert_eq!(serials(), [1]);
    rig.end();
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_on_eight_slots_survives_a_racing_mixer() {
    producer_and_mixer_race(Title::Shipped);
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_stalls_on_its_own_two_slots() {
    two_slots_do_stall(Title::Shipped);
}

fn scripted_run(title: Title, slots: Slots) -> (Vec<Ran>, Vec<[u32; 4]>) {
    let rig = Rig::new(title, slots);
    let game = rig.create_game_client();
    let frame = rig.create_frame_client();
    let mut random = 0x2545_F491u32;
    let mut roll = |sides: u32| {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random % sides
    };
    let mut held = Vec::new();
    for step in 0..20_000u32 {
        let index = if roll(2) == 0 { game } else { frame };
        let client = unsafe { &*client_at(index as usize) };
        if !unsafe { has_room_on_two_slots(client) } {
            rig.mix();
        } else {
            for command in 0..roll(4) {
                rig.write(index, step * 4 + command, roll(8));
            }
            let stamp = if roll(3) == 0 {
                0
            } else {
                completed_mixes().load(Relaxed) - roll(3)
            };
            rig.wait(index);
            rig.submit(index, stamp);
        }
        let other = unsafe { &*client_at(game as usize) };
        held.push([
            client.next_sequence.load(Relaxed),
            client.last_consumed.load(Relaxed),
            other.active.load(Relaxed) as u32,
            completed_mixes().load(Relaxed),
        ]);
    }
    for _ in 0..8 {
        rig.mix();
    }
    let ran = ran();
    rig.end();
    (ran, held)
}

unsafe fn has_room_on_two_slots(client: &Client) -> bool {
    if RING.holds(std::ptr::from_ref(client).cast_mut()) {
        return !unsafe { RING.two_slots_would_wait(client.next_sequence.load(Relaxed)) };
    }
    !client.headers[client.active.load(Relaxed) as usize].is_ready()
}

#[test]
#[ignore = "requires LARP_TEST_TITLE_EXE, the shipped title executable"]
fn shipped_title_and_ring_run_the_same_commands_at_the_same_mix() {
    let (title_ran, title_state) = scripted_run(Title::Shipped, Slots::Two);
    let (ring_ran, ring_state) = scripted_run(Title::Shipped, Slots::Eight);
    assert!(title_ran.len() > 10_000);
    assert_eq!(title_ran, ring_ran);
    assert_eq!(title_state, ring_state);
}
