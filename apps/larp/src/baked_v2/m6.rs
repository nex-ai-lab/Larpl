//! Process-lifetime M6 host for the pinned, statically baked title only.
//! The callbacks run after Boot has set IMAGE and the loader TLS index.
use super::{Acquire, IMAGE};
use anyhow::{Context, Result, ensure};
use larp_gpu::m6_host::{Pin, SeedId, retail as gpu};
use larp_recomp::{
    m6_bridge as bridge,
    m6_escaped_rmw::{self as escaped, Span},
    m6_readbacks as rb,
    m6_ring_rmw::{NativeRingHost, ReadbackSite},
};
use std::{
    collections::HashMap,
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

static PERIODIC: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

fn shutdown() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            "m6_timing {} {}",
            larp_gpu::m6_host::timing::summary(),
            bridge::timing_summary()
        );
    });
}

fn periodic() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    if let Some(start) = PERIODIC.get() {
        let interval = start.elapsed().as_secs() / 10;
        if interval > LAST.load(Ordering::Relaxed)
            && interval > LAST.fetch_max(interval, Ordering::Relaxed)
        {
            tracing::info!(
                "m6_sample {} {}",
                larp_gpu::m6_host::timing::summary(),
                bridge::timing_summary().replace('\n', " | ")
            );
        }
    }
}

pub(super) fn hosts(base: usize) -> bridge::Hosts {
    larp_hle::modules::lifecycle::log_at_exit(shutdown);
    if std::env::var_os("LARP_M6_TIMING").as_deref() == Some(std::ffi::OsStr::new("1")) {
        PERIODIC.get_or_init(std::time::Instant::now);
    }
    bridge::Hosts {
        ring: NativeRingHost {
            title_base: base,
            direct_tls,
            open_write,
            seed_write,
            close_write,
            open_dispatch,
            copy_completed,
            close_readback,
        },
        escaped: escaped::Host {
            title_base: base,
            prepare: Some(prepare),
            published: Some(published),
            seed,
            view_workers_joined,
            capture_view: Some(capture_view),
        },
        readbacks: &Reader,
    }
}

unsafe extern "win64" fn direct_tls() -> usize {
    let table: *const usize;
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) table, options(nostack, readonly, preserves_flags));
        *table.add(larp_loader::title_tls_index().expect("missing title TLS") as usize)
    }
}

unsafe extern "win64" fn view_workers_joined() -> u8 {
    // Only the pinned graph close thunk 445770 calls this entry. The parent
    // retires after all 13 children and precedes close via three dependencies.
    std::sync::atomic::fence(Ordering::Acquire);
    1
}

unsafe fn get<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}

unsafe fn extent(ring: usize) -> Option<usize> {
    unsafe {
        let desc = get::<usize>(ring);
        if desc == 0 {
            return None;
        }
        Some((u32::from(get::<u16>(desc + 12) & 4095)).checked_mul(get::<u32>(desc + 8))? as usize)
    }
}

// Map selects the member. Keep each pre-Map result until we know which one.
struct Prepared {
    ring: usize,
    rva: usize,
    members: [Option<(usize, Result<SeedId>)>; 3],
}

impl Prepared {
    unsafe fn capture(ring: usize, rva: usize, size: usize) -> Self {
        let count = if unsafe { get::<u32>(ring + 0x18) } & 2 == 0 {
            2
        } else {
            3
        };
        let members = std::array::from_fn(|i| {
            if i >= count {
                return None;
            }
            let wrapper = unsafe { get(ring + i * 8) };
            Some((wrapper, gpu::prepare_ring_seed(ring, rva, wrapper, size)))
        });
        Self { ring, rva, members }
    }

    fn open(self, wrapper: usize, sub: u32, len: usize) -> Result<gpu::AllocationSeed> {
        let Self { ring, rva, members } = self;
        let selected = || {
            let (_, prepared) = members
                .into_iter()
                .flatten()
                .find(|(w, _)| *w == wrapper)
                .context("member_changed")?;
            let expected = prepared?;
            let (actual, lease) = gpu::ring_mirror(wrapper, sub, len)?;
            ensure!(actual == expected, "incarnation_changed");
            Ok(lease)
        };
        selected().with_context(|| {
            format!(
                "ring_rva={rva:#x} ring_addr={ring:#x} wrapper={wrapper:#x} sub={sub} size={len}"
            )
        })
    }
}

thread_local! {
    static PACKED: std::cell::Cell<Option<Prepared>> = const { std::cell::Cell::new(None) };
}

unsafe extern "win64" fn prepare(ring: usize) {
    PACKED.set(unsafe { extent(ring).map(|size| Prepared::capture(ring, 0, size)) });
}

fn mirror(wrapper: usize, sub: u32, size: usize) -> Result<gpu::AllocationSeed> {
    Ok(gpu::ring_mirror(wrapper, sub, size)?.1)
}

struct View(Pin);
impl escaped::ViewSeed for View {
    fn completed(&self) -> Option<&[u8]> {
        self.0.wait().ok()?;
        gpu::valid(self.0.ticket()).then(|| self.0.bytes())?
    }
}

struct DirtyView(gpu::ViewTarget);
impl escaped::ViewWriter for DirtyView {
    fn valid(&self) -> bool {
        self.0.valid()
    }

    unsafe fn unlock(&self, record: usize, bytes: &[u8], spans: &[(usize, usize)]) -> bool {
        // The 4e8abd0 thunk jumps straight to the baked 4e8abe0 hook.
        // Replace only its WC upload and run the same retail continuation.
        let ptr = record as *mut u8;
        let lock = unsafe { crate::hooks::lock_at(ptr) };
        let ok = self.0.unlock(lock, bytes, spans);
        unsafe { crate::hooks::finish_tex_unlock(ptr, lock.mode) };
        ok
    }
}

unsafe fn capture_view(
    wrapper: usize,
    sub: u32,
    record: usize,
    len: usize,
) -> Option<escaped::ViewPlan> {
    periodic();
    let result = gpu::wrapper_allocation(wrapper)
        .context("no_gpu_backing")
        .and_then(|a| {
            ensure!(sub == 0, "unsupported_subresource");
            let lock = unsafe { crate::hooks::lock_at(record as *const u8) };
            if let Some(target) = gpu::ViewTarget::open(a, lock, len) {
                return Ok(escaped::ViewPlan::Partial(Box::new(DirtyView(target))));
            }
            gpu::capture_view(a, len).map(|pin| escaped::ViewPlan::Full(Box::new(View(pin))))
        });
    match result {
        Ok(plan) => Some(plan),
        Err(e) => {
            bridge::seed_failure(format!(
                "ViewRecords wrapper={wrapper:#x} sub={sub} size={len} {e:#}"
            ));
            None
        }
    }
}

unsafe extern "win64" fn seed(
    span: Span,
    wrapper: usize,
    sub: u32,
    dst: *mut u8,
    len: usize,
) -> u8 {
    if len == 0 {
        return 1;
    }
    let lease = match span {
        Span::PackedRecords => PACKED
            .take()
            .context("no_preparation")
            .and_then(|p| p.open(wrapper, sub, len)),
        _ => Err(anyhow::anyhow!("unsupported_subresource")),
    };
    match lease.and_then(|s| s.read(unsafe { std::slice::from_raw_parts_mut(dst, len) })) {
        Ok(()) => 1,
        Err(e) => bridge::seed_failure(format!(
            "{span:?} wrapper={wrapper:#x} sub={sub} size={len} {e:#}"
        )),
    }
}

unsafe extern "win64" fn published(wrapper: usize, sub: u32, src: *const u8, len: usize) {
    if len != 0 {
        mirror(wrapper, sub, len)
            .expect("retired packed allocation")
            .published(unsafe { std::slice::from_raw_parts(src, len) })
            .expect("packed publish");
    }
}

#[repr(align(16))]
struct Lock {
    record: [u8; 64],
    seed: Option<gpu::AllocationSeed>,
    prepared: Option<Prepared>,
}

impl Lock {
    unsafe fn open(ring: usize) -> Option<Box<Self>> {
        if ring == 0 {
            return None;
        }
        unsafe {
            let size = extent(ring)?;
            let mut lock = Box::new(Self {
                record: [0; 64],
                seed: None,
                prepared: None,
            });
            lock.record[0x3c] = 1;
            let open: unsafe extern "win64" fn(usize, *mut u8) -> u8 =
                std::mem::transmute(IMAGE.load(Acquire) + 0x4db7900);
            if open(ring, lock.record.as_mut_ptr()) == 0 {
                return None;
            }
            lock.record[8..12].copy_from_slice(&(size as u32).to_le_bytes());
            lock.record[12..16].copy_from_slice(&(size as u32).to_le_bytes());
            Some(lock)
        }
    }
    fn wrapper(&self) -> usize {
        usize::from_le_bytes(self.record[48..56].try_into().unwrap())
    }
    fn capacity(&self) -> usize {
        u32::from_le_bytes(self.record[8..12].try_into().unwrap()) as usize
    }
}
impl Drop for Lock {
    fn drop(&mut self) {
        if self.record[..8] != [0; 8] {
            unsafe {
                let unlock: unsafe extern "win64" fn(*mut u8) =
                    std::mem::transmute(IMAGE.load(Acquire) + 0x4e8abd0);
                unlock(self.record.as_mut_ptr());
            }
        }
    }
}

unsafe extern "win64" fn open_write(
    ring: usize,
    token: *mut usize,
    cap: *mut usize,
    dst: *mut *mut u8,
) -> u8 {
    unsafe {
        if ring == 0 {
            return 0;
        }
        // Only 1f50b0 consumes previous CPU bytes. Header and volume
        // uploads overwrite their active spans and need no seed or read.
        let base = IMAGE.load(Acquire);
        let prepared = [0xa01ad60, 0xa01ad68]
            .into_iter()
            .find(|&rva| ring == get::<usize>(base + rva))
            .and_then(|rva| extent(ring).map(|size| Prepared::capture(ring, rva, size)));
        let Some(mut lock) = Lock::open(ring) else {
            return 0;
        };
        lock.prepared = prepared;
        let destination = get::<*mut u8>(lock.record.as_ptr() as usize);
        if destination.is_null() {
            return 0;
        }
        *cap = lock.capacity();
        *dst = destination;
        *token = Box::into_raw(lock) as usize;
        1
    }
}

unsafe extern "win64" fn seed_write(token: usize, dst: *mut u8, len: usize) -> u8 {
    let lock = unsafe { &mut *(token as *mut Lock) };
    let sub = u32::from_le_bytes(lock.record[56..60].try_into().unwrap());
    let wrapper = lock.wrapper();
    let result = lock
        .prepared
        .take()
        .context("no_preparation")
        .and_then(|p| p.open(wrapper, sub, len))
        .and_then(|s| {
            s.read(unsafe { std::slice::from_raw_parts_mut(dst, len) })?;
            lock.seed = Some(s);
            Ok(())
        });
    match result {
        Ok(()) => 1,
        Err(error) => bridge::seed_failure(format!("wrapper={wrapper:#x} size={len} {error:#}")),
    }
}

unsafe extern "win64" fn close_write(token: usize, src: *const u8, len: usize) {
    let mut lock = unsafe { Box::from_raw(token as *mut Lock) };
    if !src.is_null()
        && let Some(seed) = lock.seed.take()
    {
        seed.published(unsafe { std::slice::from_raw_parts(src, len) })
            .expect("write seed retired");
    }
}

struct Dispatch {
    _lock: Box<Lock>,
    pin: Pin,
}
unsafe extern "win64" fn open_dispatch(owner: usize, ring: usize, token: *mut usize) -> u8 {
    let Some(lock) = (unsafe { Lock::open(ring) }) else {
        return 0;
    };
    let Some(pin) =
        gpu::wrapper_allocation(lock.wrapper()).and_then(|a| gpu::selected_ring(owner, a, None))
    else {
        return 0;
    };
    if pin.wait().is_err() || !gpu::valid(pin.ticket()) {
        return 0;
    }
    unsafe {
        *token = Box::into_raw(Box::new(Dispatch { _lock: lock, pin })) as usize;
    }
    1
}
unsafe extern "win64" fn copy_completed(
    _: ReadbackSite,
    token: usize,
    dst: *mut u8,
    len: usize,
) -> u8 {
    let pin = unsafe { &(*(token as *const Dispatch)).pin };
    let Some(bytes) = pin.bytes().and_then(|s| s.get(..len)) else {
        return 0;
    };
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, len);
    }
    1
}
unsafe extern "win64" fn close_readback(_: ReadbackSite, token: usize) {
    drop(unsafe { Box::from_raw(token as *mut Dispatch) });
}

// A timeline token names one retained submission, including its optional
// producer fence. Never compare numeric values from different queues.
struct Reader;
struct Live {
    ticket: rb::Ticket,
    pin: Pin,
    format: Option<gpu::FormatLease>,
}
static LIVE: LazyLock<Mutex<HashMap<u64, Live>>> = LazyLock::new(Mutex::default);
static NEXT: AtomicU64 = AtomicU64::new(1);
struct Mapping(rb::Ticket, Pin);
impl Drop for Mapping {
    fn drop(&mut self) {
        LIVE.lock().unwrap().remove(&self.0.timeline);
    }
}
impl rb::Mapping for Mapping {
    fn ticket(&self) -> rb::Ticket {
        self.0
    }
    fn pitch(&self) -> u32 {
        self.1.layout().pitch
    }
    fn bytes(&self) -> &[u8] {
        self.1.bytes().expect("readback unavailable")
    }
}
fn lookup(id: u64) -> Option<(rb::Ticket, Pin)> {
    LIVE.lock()
        .ok()?
        .get(&id)
        .map(|l| (l.ticket, l.pin.clone()))
}
// A closing mapping remains live after its lease has been taken. Search
// past it if the same source was reopened before the old mapping dropped.
fn take_format<'a, T: 'a>(
    mut entries: impl Iterator<Item = (rb::Source, &'a mut Option<T>)>,
    source: rb::Source,
) -> Option<T> {
    entries.find_map(|(s, lease)| (s == source).then(|| lease.take()).flatten())
}

// A completed pin can be older than the latest submission. Leave the
// GPU generation checks intact and never unwind through the Win64 caller.
fn try_upload<T>(kind: &str, lease: Option<T>, send: impl FnOnce(T) -> anyhow::Result<()>) {
    let Some(lease) = lease else {
        tracing::warn!(kind, "M6 upload skipped, missing lease or ticket");
        return;
    };
    if let Err(error) = send(lease) {
        tracing::warn!(kind, %error, "M6 upload skipped");
    }
}

impl rb::ReadbackHost for Reader {
    fn pin(&self, source: rb::Source, candidate: rb::Candidate) -> Option<Box<dyn rb::Mapping>> {
        use rb::Site::*;
        let a = gpu::wrapper_allocation(source.resource)?;
        let mut format = None;
        let pin = match source.site {
            Volume | Vfx => gpu::selected_ring(
                source.owner,
                a,
                match candidate {
                    rb::Candidate::Latest => None,
                    rb::Candidate::LastReadyBefore(n) => Some(n),
                },
            )?,
            Qword => gpu::texture_pin(a)?,
            Format => {
                let lease = gpu::capture_texture(a, source.owner, 0).ok()?;
                let p = lease.pin().clone();
                format = Some(lease);
                p
            }
            _ => gpu::texture_pin(a)
                .or_else(|| Some(gpu::capture_texture(a, source.owner, 0).ok()?.pin().clone()))?,
        };
        let t = pin.ticket();
        let timeline = NEXT.fetch_add(1, Ordering::Relaxed);
        let ticket = rb::Ticket {
            source,
            instance: t.incarnation.id(),
            generation: t.generation,
            timeline,
            fence: t.fence,
        };
        LIVE.lock().unwrap().insert(
            timeline,
            Live {
                ticket,
                pin: pin.clone(),
                format,
            },
        );
        Some(Box::new(Mapping(ticket, pin)))
    }
    fn completed(&self, id: u64) -> Option<u64> {
        let (t, p) = lookup(id)?;
        p.bytes().map(|_| t.fence)
    }
    fn wait(&self, id: u64, fence: u64) -> bool {
        lookup(id).is_some_and(|(t, p)| t.fence == fence && p.wait().is_ok())
    }
    fn valid(&self, t: rb::Ticket) -> bool {
        lookup(t.timeline).is_some_and(|(ticket, p)| t == ticket && gpu::valid(p.ticket()))
    }
    fn clock(&self) -> (u32, bool) {
        let base = IMAGE.load(Acquire);
        unsafe {
            let worker = get::<u8>(direct_tls() + 0x12d8) & 6 != 0;
            if worker {
                let frame = get::<usize>(base + 0xabce2a8);
                if frame != 0 {
                    return (get(frame), true);
                }
            }
            // Use the primary clock and its longer readiness threshold together.
            (get(base + 0xabce29c), false)
        }
    }
    fn layout(&self, s: rb::Source) -> Option<rb::Layout> {
        let l = gpu::texture_layout(gpu::wrapper_allocation(s.resource)?).ok()?;
        Some(rb::Layout {
            size: l.size.try_into().ok()?,
            pitch: l.pitch,
            depth_pitch: l.depth_pitch,
        })
    }
    fn upload_format(&self, s: rb::Source, _: u8, bytes: &[u8]) {
        let lease = LIVE.lock().ok().and_then(|mut live| {
            take_format(
                live.values_mut().map(|l| (l.ticket.source, &mut l.format)),
                s,
            )
        });
        try_upload("format", lease, |lease| gpu::upload_format(lease, bytes));
    }
    fn upload_seed_next_gen(&self, t: rb::Ticket, bytes: &[u8]) {
        let pin = lookup(t.timeline).filter(|(ticket, _)| *ticket == t);
        try_upload("VFX", pin, |(_, p)| gpu::upload_seed_next_gen(&p, bytes));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rb::{ReadbackHost, Site, Source, Ticket};

    #[test]
    fn upload_seed_next_gen_skips_missing_and_superseded_tickets() {
        let ticket = Ticket {
            source: Source {
                site: Site::Vfx,
                owner: 1,
                resource: 2,
            },
            instance: 3,
            generation: 4,
            timeline: u64::MAX,
            fence: 5,
        };
        Reader.upload_seed_next_gen(ticket, &[1]);
        let mut attempted = false;
        try_upload("VFX", Some(ticket), |previous| {
            attempted = true;
            assert!(previous.generation < 5);
            anyhow::bail!("M6 ring seed superseded")
        });
        assert!(attempted);
    }

    #[test]
    fn upload_format_skips_taken_lease_and_handles_retirement() {
        let s = Source {
            site: Site::Format,
            owner: 1,
            resource: 2,
        };
        Reader.upload_format(s, 2, &[1]);
        let other = Source { owner: 3, ..s };
        let mut entries = [(s, None), (other, Some(7)), (s, Some(8))];
        let lease = take_format(entries.iter_mut().map(|(s, l)| (*s, l)), s);
        assert_eq!(lease, Some(8));
        assert_eq!(entries, [(s, None), (other, Some(7)), (s, None)]);
        let mut attempted = false;
        try_upload("format", lease, |_| {
            attempted = true;
            anyhow::bail!("M6 texture is retired")
        });
        assert!(attempted);
        try_upload("format", None::<u8>, |_| {
            panic!("must not submit a missing lease")
        });
    }
}

#[cfg(test)]
pub(super) fn check_cpu_rings() {
    use larp_gpu::wcheap;
    assert!(larp_gpu::heapfeed::on());
    for (rva, stride, count) in [(0xa01ad68, 0x90, 6), (0xa01ad60, 0x2a8, 2), (0, 0x54, 4)] {
        let size = stride * count;
        let mut ram = vec![0xabu8; size];
        let memory = ram.as_mut_ptr() as usize;
        let mut member = [0usize; 8];
        member[1] = count | (stride << 32) | (8 << 48);
        member[2] = 0x168d;
        member[3] = memory;
        member[7] = usize::MAX;
        let wrapper = member.as_ptr() as usize;
        let ring = [wrapper, wrapper, wrapper, 2];
        wcheap::ring_filling(true);
        wcheap::creating(8, 0x1689, true, false);
        wcheap::created(
            wcheap::Resource {
                mem_flags: 0x168d,
                bind: 8,
                memory,
                len: size,
            },
            false,
        );
        wcheap::create_ended(true);
        wcheap::ring_filling(false);
        // Model the returned lock metadata. No readable destination.
        let addr = ring.as_ptr() as usize;
        let mut out = vec![0u8; size];
        if rva == 0 {
            unsafe { prepare(addr) };
            ram.fill(0xee);
            assert_eq!(
                unsafe { seed(Span::PackedRecords, wrapper, 0, out.as_mut_ptr(), size) },
                1
            );
            assert_eq!(out, vec![0xab; size]);
            out[0] = 0x31;
            unsafe { published(wrapper, 0, out.as_ptr(), 1) };
        } else {
            let prepared = Some(unsafe { Prepared::capture(addr, rva, extent(addr).unwrap()) });
            ram.fill(0xee);
            let mut lock = Box::new(Lock {
                record: [0; 64],
                prepared,
                seed: None,
            });
            lock.record[48..56].copy_from_slice(&wrapper.to_le_bytes());
            let token = Box::into_raw(lock) as usize;
            assert_eq!(
                unsafe { seed_write(token, out.as_mut_ptr(), size) },
                1,
                "MissingCpuSeed stride={stride:#x}"
            );
            assert_eq!(out, vec![0xab; size]);
            out[0] = 0x31;
            unsafe { close_write(token, out.as_ptr(), 1) };
        }
        let mut after = vec![0; size];
        mirror(wrapper, 0, size).unwrap().read(&mut after).unwrap();
        assert_eq!(after, out);
        wcheap::released(memory, 1);
        let refusal = unsafe { Prepared::capture(addr, rva, size) }
            .open(wrapper, 0, size)
            .err()
            .unwrap();
        let detail = format!("{refusal:#}");
        assert!(
            detail.contains("no_backing")
                && detail.contains("ring_addr=")
                && detail.contains("buf_addr=")
        );
        println!("{detail}");
        println!("M6 CPU ring stride={stride:#x} preserved nonzero holes, prefix and retirement");
    }
}
