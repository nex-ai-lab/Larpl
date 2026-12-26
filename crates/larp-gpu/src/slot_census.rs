//! Which title call sites reach which method slot of the device, command
//! lists, queues and heaps (`LARP_SLOT_CENSUS=1`, off by default).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed}};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use crate::object::{DESCRIPTOR_HEAP, DEVICE, HEAP, KINDS, LIST, QUEUE, This};

const OCCUPIED: u64 = 1 << 63;
const RVA_BITS: u64 = (1 << 40) - 1;
/// Set in a caller offset that lies outside the title image (its low 39
/// address bits follow).
pub const NOT_TITLE: u64 = 1 << 39;
const PROBES: usize = 32;
const KEYS: usize = 1 << 14;
const PERIOD: Duration = Duration::from_secs(15);
const THUNK: usize = 128;

pub(crate) struct Census<const N: usize> {
    keys: [AtomicU64; N],
    calls: [AtomicU64; N],
    saturated: AtomicU64,
}

impl<const N: usize> Census<N> {
    pub(crate) const fn new() -> Self {
        Self {
            keys: [const { AtomicU64::new(0) }; N],
            calls: [const { AtomicU64::new(0) }; N],
            saturated: AtomicU64::new(0),
        }
    }

    pub(crate) fn note(&self, key: u64) {
        let stored = key | OCCUPIED;
        let mut i = (mix(key) as usize) & (N - 1);
        for _ in 0..PROBES.min(N) {
            let now = self.keys[i].load(Acquire);
            let mine = now == stored
                || (now == 0
                    && match self.keys[i].compare_exchange(0, stored, AcqRel, Acquire) {
                        Ok(_) => true,
                        Err(other) => other == stored,
                    });
            if mine {
                self.calls[i].fetch_add(1, Relaxed);
                return;
            }
            i = (i + 1) & (N - 1);
        }
        self.saturated.fetch_add(1, Relaxed);
    }

    pub(crate) fn entries(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = self
            .keys
            .iter()
            .zip(&self.calls)
            .filter_map(|(k, c)| {
                let k = k.load(Acquire);
                (k != 0).then(|| (k & !OCCUPIED, c.load(Relaxed)))
            })
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    pub(crate) fn saturated(&self) -> u64 {
        self.saturated.load(Relaxed)
    }

    pub(crate) fn json(&self) -> String {
        let entries = self.entries();
        let rows: Vec<String> = entries
            .iter()
            .map(|&(key, calls)| {
                let (iface, slot, rva) = parts(key);
                let name = KINDS.get(iface).copied().unwrap_or("unknown");
                let in_title = rva & NOT_TITLE == 0;
                format!(
                    "{{\"iface\":\"{name}\",\"slot\":{slot},\"slot_offset\":\"{:#x}\",\"caller_rva\":\"{:#x}\",\"in_title\":{in_title},\"calls\":{calls}}}",
                    slot * 8,
                    rva & !NOT_TITLE,
                )
            })
            .collect();
        format!(
            "{{\"saturated\":{},\"distinct\":{},\"entries\":[\n{}\n]}}\n",
            self.saturated(),
            entries.len(),
            rows.join(",\n")
        )
    }
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x
}

/// The census key of a call of `slot` of an `iface` object from `caller`.
pub fn key(iface: usize, slot: usize, caller: usize) -> u64 {
    ((iface as u64 & 0x7f) << 56) | ((slot as u64 & 0xffff) << 40) | title_offset(caller)
}

/// `addr` as an offset in the title image, or [`NOT_TITLE`] with its low
/// address bits when it lies outside.
pub fn title_offset(addr: usize) -> u64 {
    let base = TITLE_BASE.load(Relaxed);
    let size = TITLE_SIZE.load(Relaxed);
    match addr.checked_sub(base) {
        Some(off) if base != 0 && off < size => off as u64 & RVA_BITS & !NOT_TITLE,
        _ => NOT_TITLE | (addr as u64 & (NOT_TITLE - 1)),
    }
}

/// `(iface, slot, caller offset)` of a census key.
pub fn parts(key: u64) -> (usize, usize, u64) {
    (((key >> 56) & 0x7f) as usize, ((key >> 40) & 0xffff) as usize, key & RVA_BITS)
}

static CENSUS: Census<KEYS> = Census::new();
static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static TITLE_SIZE: AtomicUsize = AtomicUsize::new(0);
static ON: OnceLock<bool> = OnceLock::new();
static DUMPER: OnceLock<()> = OnceLock::new();
static TABLES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Whether `LARP_SLOT_CENSUS` asked for the census (read once).
pub fn enabled() -> bool {
    *ON.get_or_init(|| {
        std::env::var("LARP_SLOT_CENSUS").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true" | "yes"))
    })
}

/// Where the title image lies, so callers are told as offsets in it.
pub fn set_title(base: usize, size: usize) {
    TITLE_BASE.store(base, Relaxed);
    TITLE_SIZE.store(size, Relaxed);
}

extern "system" fn noted(slot_key: u64, caller: usize) {
    let (iface, slot, _) = parts(slot_key);
    CENSUS.note(key(iface, slot, caller));
}

fn table_len(kind: usize) -> Option<usize> {
    match kind {
        DEVICE | LIST => Some(160),
        QUEUE => Some(38),
        DESCRIPTOR_HEAP | HEAP => Some(24),
        _ => None,
    }
}

pub(crate) fn thunk_code(slot_key: u64, note: usize, target: usize) -> [u8; THUNK] {
    let mut code = Vec::with_capacity(THUNK);
    code.extend_from_slice(&[0x51, 0x52, 0x41, 0x50, 0x41, 0x51]);
    code.extend_from_slice(&[0x48, 0x83, 0xec, 0x68]);
    for (reg, at) in [(0x44u8, 0x20u8), (0x4c, 0x30), (0x54, 0x40), (0x5c, 0x50)] {
        code.extend_from_slice(&[0xf3, 0x0f, 0x7f, reg, 0x24, at]);
    }
    code.extend_from_slice(&[0x48, 0x8b, 0x94, 0x24, 0x88, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0xb9]);
    code.extend_from_slice(&slot_key.to_le_bytes());
    code.extend_from_slice(&[0x48, 0xb8]);
    code.extend_from_slice(&(note as u64).to_le_bytes());
    code.extend_from_slice(&[0xff, 0xd0]);
    for (reg, at) in [(0x44u8, 0x20u8), (0x4c, 0x30), (0x54, 0x40), (0x5c, 0x50)] {
        code.extend_from_slice(&[0xf3, 0x0f, 0x6f, reg, 0x24, at]);
    }
    code.extend_from_slice(&[0x48, 0x83, 0xc4, 0x68]);
    code.extend_from_slice(&[0x41, 0x59, 0x41, 0x58, 0x5a, 0x59]);
    code.extend_from_slice(&[0x48, 0xb8]);
    code.extend_from_slice(&(target as u64).to_le_bytes());
    code.extend_from_slice(&[0xff, 0xe0]);
    let mut out = [0xccu8; THUNK];
    out[..code.len()].copy_from_slice(&code);
    out
}

pub(crate) fn thunk_table(iface: usize, original: *const *const (), len: usize) -> Option<*const *const ()> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let bytes = len * THUNK;
    let code = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as *mut u8;
    if code.is_null() {
        return None;
    }
    let mut table: Vec<*const ()> = Vec::with_capacity(len);
    for slot in 0..len {
        let target = unsafe { *original.add(slot) };
        if target.is_null() {
            table.push(target);
            continue;
        }
        let at = unsafe { code.add(slot * THUNK) };
        let thunk = thunk_code(key(iface, slot, 0) & !RVA_BITS, noted as *const () as usize, target as usize);
        unsafe { std::ptr::copy_nonoverlapping(thunk.as_ptr(), at, THUNK) };
        table.push(at as *const ());
    }
    unsafe {
        let mut old = 0u32;
        VirtualProtect(code as *const _, bytes, PAGE_EXECUTE_READ, &mut old);
        FlushInstructionCache(GetCurrentProcess(), code as *const _, bytes);
    }
    Some(Box::leak(table.into_boxed_slice()).as_ptr())
}

pub(crate) fn adopt(kind: usize, object: This) {
    let Some(len) = table_len(kind) else { return };
    DUMPER.get_or_init(|| {
        let _ = std::thread::Builder::new().name("slot census".into()).spawn(|| loop {
            std::thread::sleep(PERIOD);
            dump();
        });
    });
    let object = unsafe { &*object };
    let original = object.table() as usize;
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    if tables.iter().any(|&(_, census)| census == original) {
        return;
    }
    let census = match tables.iter().find(|&&(orig, _)| orig == original) {
        Some(&(_, census)) => census,
        None => {
            let Some(census) = thunk_table(kind, original as *const *const (), len) else { return };
            tables.push((original, census as usize));
            tracing::info!(object = KINDS[kind], slots = len, "slot census: method calls counted");
            census as usize
        }
    };
    object.swap_table(census as *const *const ());
}

fn out_path() -> PathBuf {
    if let Some(p) = std::env::var_os("LARP_SLOT_CENSUS_OUT").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    std::env::var_os("LARP_DATA_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("slot_census.json")
}

fn dump() {
    let path = out_path();
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, CENSUS.json()).and_then(|()| std::fs::rename(&tmp, &path)).is_err() {
        tracing::warn!(path = %path.display(), "slot census: could not write");
    }
}

/// Writes `slot_census.json` now, when the census ran.
pub fn finish() {
    if enabled() && DUMPER.get().is_some() {
        dump();
        tracing::info!(distinct = CENSUS.entries().len(), saturated = CENSUS.saturated(), "slot census: written");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_call_site_is_counted_once_with_its_calls() {
        let census = Census::<64>::new();
        let a = (5u64 << 56) | (12 << 40) | 0x248_21dd;
        let b = (5u64 << 56) | (13 << 40) | 0x248_21dd;
        census.note(a);
        census.note(a);
        census.note(b);
        census.note(a);
        assert_eq!(census.entries(), vec![(a, 3), (b, 1)]);
        assert_eq!(census.saturated(), 0);
    }

    #[test]
    fn a_full_table_counts_what_it_cannot_hold() {
        let census = Census::<8>::new();
        for slot in 0..8u64 {
            census.note(slot << 40);
        }
        census.note(3 << 40);
        census.note(99 << 40);
        census.note(100 << 40);
        assert_eq!(census.entries().len(), 8);
        assert_eq!(census.entries()[0], (3 << 40, 2));
        assert_eq!(census.saturated(), 2);
    }

    #[test]
    fn the_json_names_interface_slot_caller_and_calls() {
        let census = Census::<16>::new();
        let title = ((LIST as u64) << 56) | (12 << 40) | 0x248_21dd;
        let host = ((QUEUE as u64) << 56) | (14 << 40) | NOT_TITLE | 0x1234;
        census.note(title);
        census.note(title);
        census.note(host);
        let json = census.json();
        assert!(json.starts_with("{\"saturated\":0,\"distinct\":2,\"entries\":[\n"), "{json}");
        assert!(json.contains(
            "{\"iface\":\"command list\",\"slot\":12,\"slot_offset\":\"0x60\",\"caller_rva\":\"0x24821dd\",\"in_title\":true,\"calls\":2}"
        ));
        assert!(json.contains(
            "{\"iface\":\"command queue\",\"slot\":14,\"slot_offset\":\"0x70\",\"caller_rva\":\"0x1234\",\"in_title\":false,\"calls\":1}"
        ));
        assert!(json.find("command list").unwrap() < json.find("command queue").unwrap());
    }

    #[test]
    fn keys_split_back_into_interface_slot_and_title_offset() {
        set_title(0x1_4000_0000, 0x1000_0000);
        let k = key(LIST, 159, 0x1_4248_21dd);
        assert_eq!(parts(k), (LIST, 159, 0x248_21dd));
        let outside = key(DEVICE, 0, 0x7ff6_0000_1000);
        assert_eq!(parts(outside).2 & NOT_TITLE, NOT_TITLE);
        assert_ne!(parts(outside).2 & !NOT_TITLE, 0);
    }

    extern "system" fn many(a: u64, b: f64, c: u64, d: f32, e: u64, f: u64) -> u64 {
        a + (b as u64) * 10 + c * 100 + (d as u64) * 1000 + e * 10_000 + f * 100_000
    }

    #[test]
    fn a_counted_method_gets_every_argument_and_its_caller_is_noted() {
        let original = [many as *const (), std::ptr::null()];
        let table = thunk_table(crate::object::PIPELINE, original.as_ptr(), 2).expect("thunk page");
        assert!(unsafe { *table.add(1) }.is_null());
        let thunk: extern "system" fn(u64, f64, u64, f32, u64, u64) -> u64 = unsafe { std::mem::transmute(*table) };
        assert_eq!(thunk(1, 2.0, 3, 4.0, 5, 6), 654_321);
        assert_eq!(thunk(1, 2.0, 3, 4.0, 5, 6), 654_321);
        let noted: Vec<_> = CENSUS
            .entries()
            .into_iter()
            .filter(|&(k, _)| parts(k).0 == crate::object::PIPELINE && parts(k).1 == 0)
            .collect();
        assert_eq!(noted.iter().map(|&(_, c)| c).sum::<u64>(), 2);
    }
}
