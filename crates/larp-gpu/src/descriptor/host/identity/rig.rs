use crate::descriptor::{FUNCTIONS, Heap, HeapDesc, Memory, Registered, create_cbv, create_placed_srv, create_placed_uav};
use crate::pc_bindless::{TITLE_RECORD_BYTES, TitleViewCensus, publish_title_census};

pub(crate) const NULL_CONSTANT_WORDS: [u64; 2] = [0x0010_0000_0000_0000, 0x0002_403C_0000_0000];
const RAW: u32 = 39;

#[derive(Clone, Copy)]
pub(crate) enum Elements {
    Typed { format: u32, bytes: u32 },
    Structured { stride: u32 },
    Raw,
}

pub(crate) struct TitleWorld {
    pub(crate) heap: Registered,
    pub(crate) memory: u64,
}

impl TitleWorld {
    pub(crate) fn new(records: u32, ring: u32, null_constant: u32) -> Self {
        larp_core::logging::init();
        crate::host::host().expect("a D3D12 device");
        let count = records + ring;
        let storage = Memory::zeroed(TITLE_RECORD_BYTES * u64::from(count), 64).unwrap();
        let start = storage.address();
        let null_at = start + u64::from(null_constant) * TITLE_RECORD_BYTES;
        unsafe { (null_at as *mut [u64; 2]).write(NULL_CONSTANT_WORDS) };
        publish_title_census(TitleViewCensus {
            heap_base: start,
            record_bytes: u64::from(records) * TITLE_RECORD_BYTES,
            ring_bytes: u64::from(ring) * TITLE_RECORD_BYTES,
            index_base: start,
            null_constant: null_at,
        });
        let heap = Registered::new(Heap {
            object: crate::object::Object::new(&FUNCTIONS),
            desc: HeapDesc::views(count),
            start,
            memory: Some(storage),
            host: Default::default(),
            pending: Default::default(),
        });
        Self { heap, memory: title_buffer(1) }
    }

    pub(crate) fn handle(&self, index: u32) -> u64 {
        self.heap.handle(index).expect("a record of the title heap")
    }

    pub(crate) fn buffer(&self, handle: u64, writes: bool, at: u64, count: u32, elements: Elements) {
        let (format, stride, raw, bytes) = match elements {
            Elements::Typed { format, bytes } => (format, 0, 0, bytes),
            Elements::Structured { stride } => (0, stride, 0, stride),
            Elements::Raw => (RAW, 0, 1, 4),
        };
        let width = u64::from(count) * u64::from(bytes);
        let resource = [1, 0, 0, 0, width as u32, (width >> 32) as u32, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let (lo, hi) = (at as u32, (at >> 32) as u32);
        if writes {
            let desc = [format, 1, 0, 0, count, stride, 0, 0, raw, 0, lo, hi, 0, 0, 0, 0];
            create_placed_uav(std::ptr::null_mut(), &resource, &desc, handle);
        } else {
            let desc = [format, 1, 0x1688, 0, 0, 0, count, stride, raw, 0, lo, hi, 0, 0, 0, 0];
            create_placed_srv(std::ptr::null_mut(), &resource, &desc, handle);
        }
    }

    pub(crate) fn constants(&self, handle: u64, at: u64, bytes: u32) {
        create_cbv(std::ptr::null_mut(), &[at as u32, (at >> 32) as u32, bytes, 0], handle);
    }
}

pub(crate) const TITLE_BUFFER_BYTES: u64 = 0x1_0000;

pub(crate) fn title_buffer(resource: usize) -> u64 {
    title_buffer_sized(resource, TITLE_BUFFER_BYTES)
}

pub(crate) fn title_buffer_sized(resource: usize, bytes: u64) -> u64 {
    let start = title_memory(bytes);
    crate::shadow::register(resource, start, bytes);
    start
}

pub(crate) fn title_memory(bytes: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let len = bytes as usize;
    let start = (0x20..0x40usize)
        .map(|n| n << 32)
        .find(|&at| !unsafe { VirtualAlloc(at as *const _, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null())
        .expect("memory below a record's 40 address bits");
    crate::regions::reserved(start, len, 0, 0x27, 4, true);
    start as u64
}

pub(crate) fn write_title(at: u64, words: &[u32]) {
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), at as *mut u32, words.len()) };
}

pub(crate) fn in_child(test: &str) -> Option<String> {
    in_child_with(test, &[])
}

pub(crate) fn in_child_with(test: &str, flags: &[(&str, &str)]) -> Option<String> {
    const CHILD: &str = "LARP_TEST_PC_IDENTITY_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return None;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .env("LARP_PC_BINDLESS", "identity")
        .env("LARP_PC_DYNSLOTS", "0")
        .env("LARP_PC_NATIVE_EMIT", "0")
        .env("LARP_DEFER_LISTS", "0")
        .env("LARP_PIPELINE_DEMAND_ONLY", "1")
        .env("LARP_SHADER_REPLACE", "0")
        .env("LARP_ASYNC_RESIDENT", "0")
        .env("LARP_D3D12_DRED", "1")
        .env("VKD3D_SHADER_MODEL", "6_6")
        .envs(flags.iter().copied())
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success() && text.contains("1 passed;"), "{text}");
    Some(text)
}

pub(crate) fn unblocked_by<G, R>(hold: impl FnOnce() -> G + Send, run: impl FnOnce() -> R) -> R {
    const PATIENCE: std::time::Duration = std::time::Duration::from_secs(10);
    let (held, ready) = std::sync::mpsc::channel();
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let holder = scope.spawn(move || {
            let _held = hold();
            held.send(()).unwrap();
            finished.recv_timeout(PATIENCE).is_ok()
        });
        ready.recv().unwrap();
        let result = run();
        let _ = done.send(());
        assert!(holder.join().unwrap(), "it waited for a lock another thread held");
        result
    })
}
