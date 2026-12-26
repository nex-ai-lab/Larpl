//! Publication from host lists that already own the resource states and queue
//! ordering. The HAL adapter resolves retail wrappers to tracked resources.
use super::*;
use std::sync::atomic::Ordering::Relaxed;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Allocation {
    resource: usize,
    id: u64,
}

#[derive(Clone, Copy)]
struct Backing {
    allocation: Allocation,
    address: usize,
    size: usize,
    zeroed: bool,
    cpu_only: bool,
    allocation_base: usize,
}

#[derive(Default)]
struct Retail {
    state: State,
    allocations: HashMap<usize, Backing>,
    // Both the placed address and its allocation base can be released.
    by_address: std::collections::BTreeSet<(usize, usize)>,
    members: HashMap<Member, Published>,
    logged_rings: HashMap<usize, usize>,
}

struct Published {
    incarnation: Incarnation,
    next: u64,
    copies: Copies,
}

type Copies = VecDeque<Arc<Readback>>;

fn reap_together(retired: Copies) {
    if !retired.is_empty() {
        crate::host::reap_now(0, retired);
    }
}

static RETAIL: OnceLock<Mutex<Retail>> = OnceLock::new();
static LAST_COPY: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn last_copy(queue: usize) -> u64 {
    LAST_COPY[queue].load(std::sync::atomic::Ordering::Acquire)
}

fn state() -> std::sync::MutexGuard<'static, Retail> {
    RETAIL.get_or_init(Mutex::default).lock().unwrap()
}

#[cfg(test)]
pub(crate) fn created(resource: usize, address: usize, size: usize, zeroed: bool) {
    created_at(resource, address, size, address, zeroed);
}

pub(crate) fn created_at(
    resource: usize,
    address: usize,
    size: usize,
    allocation_base: usize,
    zeroed: bool,
) {
    register_backing(resource, address, size, allocation_base, zeroed, false);
}

pub(crate) fn created_cpu_ring(address: usize, size: usize) {
    register_backing(address, address, size, address, false, true);
}

fn register_backing(
    resource: usize,
    address: usize,
    size: usize,
    allocation_base: usize,
    zeroed: bool,
    cpu_only: bool,
) {
    let mut retired = Copies::new();
    let mut retail = state();
    retail.remove(resource, &mut retired);
    let id = retail
        .state
        .next_id
        .checked_add(1)
        .expect("M6 allocation overflow");
    retail.state.next_id = id;
    retail.by_address.insert((address, resource));
    if allocation_base != address {
        retail.by_address.insert((allocation_base, resource));
    }
    retail.allocations.insert(
        resource,
        Backing {
            allocation: Allocation { resource, id },
            address,
            size,
            allocation_base,
            zeroed,
            cpu_only,
        },
    );
    drop(retail);
    reap_together(retired);
}

impl Retail {
    fn remove(&mut self, resource: usize, retired: &mut Copies) {
        let Some(old) = self.allocations.remove(&resource) else {
            return;
        };
        self.by_address.remove(&(old.address, resource));
        if old.allocation_base != old.address {
            self.by_address.remove(&(old.allocation_base, resource));
        }
        self.logged_rings.retain(|_, key| *key != resource);
        self.members.retain(|member, published| {
            let kept = member.resource != resource;
            if !kept {
                retired.append(&mut published.copies);
            }
            kept
        });
        // Allocation IDs protect live CPU leases from a later incarnation.
        self.state.seeds.retain(|&(key, _), _| key != resource);
    }

    fn live(&self, allocation: Allocation) -> bool {
        self.allocations
            .get(&allocation.resource)
            .is_some_and(|backing| backing.allocation == allocation)
    }
}

pub(crate) fn destroyed(resource: usize) {
    if let Some(retail) = RETAIL.get() {
        let began = larp_core::flight::qpc_now();
        let mut retired = Copies::new();
        retail.lock().unwrap().remove(resource, &mut retired);
        reap_together(retired);
        larp_core::flight::add_m6_drop_since(began);
    }
}

pub(crate) fn backing_released(address: usize) {
    if let Some(retail) = RETAIL.get() {
        let began = larp_core::flight::qpc_now();
        let mut retired = Copies::new();
        let mut retail = retail.lock().unwrap();
        while let Some(&(_, resource)) = retail
            .by_address
            .range((address, 0)..=(address, usize::MAX))
            .next()
        {
            retail.remove(resource, &mut retired);
        }
        drop(retail);
        reap_together(retired);
        larp_core::flight::add_m6_drop_since(began);
    }
}

pub(crate) fn mapped(resource: usize) {
    if let Some(retail) = RETAIL.get()
        && let Some(backing) = retail.lock().unwrap().allocations.get_mut(&resource)
    {
        backing.zeroed = false;
    }
}

/// Pin the current resource incarnation before retaining it as a producer
/// member. The numeric resource is the layer's resource object, not its VA.
pub fn allocation(resource: usize) -> Option<Allocation> {
    Some(
        RETAIL
            .get()?
            .lock()
            .unwrap()
            .allocations
            .get(&resource)
            .filter(|b| !b.cpu_only)?
            .allocation,
    )
}

/// Resolve the layer resource in the validated retail wrapper (+0x20).
/// The caller retains the title wrapper throughout the lookup.
pub fn wrapper_allocation(wrapper: usize) -> Option<Allocation> {
    if !crate::perf_flags::m6_de_uma() || wrapper == 0 {
        return None;
    }
    let field = wrapper.checked_add(0x20)?;
    let mut pointer = [0; size_of::<usize>()];
    if !crate::host::read_title(field as *const u8, &mut pointer) {
        return None;
    }
    allocation(usize::from_le_bytes(pointer))
}

/// Bind a selected retail readback ring member to its live backing.
pub fn bind_ring(owner: usize, allocation: Allocation) -> bool {
    if !crate::perf_flags::m6_de_uma() || owner == 0 {
        return false;
    }
    let Some(backing) = state()
        .allocations
        .get(&allocation.resource)
        .copied()
        .filter(|backing| backing.allocation == allocation)
    else {
        return false;
    };
    crate::copyback::readbacks::convert(backing.address, backing.size, owner, allocation)
}

pub(crate) fn ring_member(owner: usize, allocation: Allocation) -> Option<Incarnation> {
    member(allocation, owner, 0)
}

pub(crate) fn texture_member(allocation: Allocation, subresource: u32) -> Option<Incarnation> {
    member(allocation, allocation.resource, subresource)
}

pub(crate) fn current_member(resource: usize, subresource: u32) -> Option<Incarnation> {
    texture_member(allocation(resource)?, subresource)
}

fn member(allocation: Allocation, owner: usize, subresource: u32) -> Option<Incarnation> {
    let mut retail = state();
    if !retail.live(allocation) {
        return None;
    }
    let member = Member {
        owner,
        resource: allocation.resource,
        subresource,
    };
    if let Some(entry) = retail.members.get(&member) {
        return Some(entry.incarnation);
    }
    let id = retail.state.next_id.checked_add(1)?;
    retail.state.next_id = id;
    let incarnation = Incarnation { member, id };
    retail.members.insert(
        member,
        Published {
            incarnation,
            next: 0,
            copies: VecDeque::new(),
        },
    );
    Some(incarnation)
}

pub(crate) fn retire_member(incarnation: Incarnation) {
    let mut retail = state();
    if retail
        .members
        .get(&incarnation.member)
        .is_some_and(|m| m.incarnation == incarnation)
    {
        retail.members.remove(&incarnation.member);
    }
}

pub(crate) struct Recorded {
    pub(crate) buffer: ID3D12Resource,
    incarnation: Incarnation,
    layout: Layout,
    offset: usize,
}

impl Recorded {
    pub(crate) fn allocate(incarnation: Incarnation, layout: Layout) -> Option<Self> {
        let _timer = timing::Timer::start(&timing::READ_NS);
        Self::private(incarnation, layout)
    }

    // Standalone captures time the whole transfer, including allocation.
    fn private(incarnation: Incarnation, layout: Layout) -> Option<Self> {
        let device = &crate::host::host()?.device;
        let buffer = pool::readback(device, layout.size).ok()?;
        timing::READ_COPIES.fetch_add(1, Relaxed);
        timing::READ_COPY_BYTES.fetch_add(layout.size as u64, Relaxed);
        Some(Self::new(incarnation, layout, buffer, 0))
    }

    pub(crate) fn new(
        incarnation: Incarnation,
        layout: Layout,
        buffer: ID3D12Resource,
        offset: usize,
    ) -> Self {
        Self {
            incarnation,
            layout,
            buffer,
            offset,
        }
    }

    pub(crate) fn submitted(self, fence: crate::host::QueueFence) {
        let _timer = timing::Timer::start(&timing::READ_NS);
        if let Some(point) = fence.m6_point() {
            LAST_COPY[fence.queue].store(fence.value, std::sync::atomic::Ordering::Release);
            let _ = self.publish(point, None);
        }
    }

    pub(crate) fn submitted_after(self, fence: crate::host::QueueFence, producer: QueuePoint) {
        let _timer = timing::Timer::start(&timing::READ_NS);
        LAST_COPY[fence.queue].store(fence.value, std::sync::atomic::Ordering::Release);
        if let Some(point) = fence.m6_point() {
            let _ = self.publish(point, Some(producer));
        }
    }

    pub(crate) fn discard_after(self, fence: crate::host::QueueFence) {
        LAST_COPY[fence.queue].store(fence.value, std::sync::atomic::Ordering::Release);
        crate::host::retire_release(self.layout.size, self.buffer);
    }

    fn publish(self, point: QueuePoint, dependency: Option<QueuePoint>) -> Option<Pin> {
        timing::READS.fetch_add(1, Relaxed);
        timing::READ_BYTES.fetch_add(self.layout.size as u64, Relaxed);
        crate::host::retire_release(self.layout.size, self.buffer.clone());
        let mut retail = state();
        let entry = retail
            .members
            .get_mut(&self.incarnation.member)
            .filter(|entry| entry.incarnation == self.incarnation)?;
        trim_generations(&mut entry.copies);
        entry.next = entry
            .next
            .checked_add(1)
            .expect("M6 retail generation overflow");
        let ticket = Ticket {
            incarnation: self.incarnation,
            generation: entry.next,
            fence: point.value,
        };
        let pin = Arc::new(Readback {
            ticket,
            point,
            dependency,
            resource: self.buffer,
            layout: self.layout,
            offset: self.offset,
            mapped: OnceLock::new(),
            pooled: self.offset == 0,
        });
        entry.copies.push_back(pin.clone());
        Some(Pin(pin))
    }
}

/// Latest submission for a mandatory consumer or newest ready generation for
/// a ring try. A pin retains its immutable buffer independently of destruction.
pub fn pin(member: Member, ready_only: bool) -> Option<Pin> {
    find_pin(member, |copy| !ready_only || copy.complete())
}

pub fn pin_before(member: Member, generation: u64) -> Option<Pin> {
    find_pin(member, |copy| {
        copy.ticket.generation < generation && copy.complete()
    })
}

fn find_pin(member: Member, matches: impl Fn(&Readback) -> bool) -> Option<Pin> {
    let mut retail = RETAIL.get()?.lock().unwrap();
    let entry = retail.members.get_mut(&member)?;
    trim_generations(&mut entry.copies);
    entry
        .copies
        .iter()
        .rev()
        .find(|copy| matches(copy))
        .cloned()
        .map(Pin)
}

pub fn valid(ticket: Ticket) -> bool {
    RETAIL.get().is_some_and(|retail| {
        retail
            .lock()
            .unwrap()
            .members
            .get(&ticket.incarnation.member)
            .is_some_and(|entry| {
                entry.incarnation == ticket.incarnation
                    && ticket.generation != 0
                    && ticket.generation <= entry.next
            })
    })
}

// Only the CPU upload path may resolve a non-D3D wrapper. A failed D3D
// lookup must never fall through to the system address.
fn cpu_backing(wrapper: usize) -> Result<Backing> {
    ensure!(crate::perf_flags::m6_de_uma(), "disabled");
    ensure!(
        wrapper != 0 && wrapper.checked_add(0x28).is_some(),
        "no_wrapper"
    );
    let mut fields = [0u8; 24];
    ensure!(
        crate::host::read_title((wrapper + 0x10) as *const u8, &mut fields),
        "unreadable_wrapper"
    );
    let flags = u16::from_le_bytes(fields[..2].try_into().unwrap());
    let offset = u32::from_le_bytes(fields[4..8].try_into().unwrap());
    let memory = usize::from_le_bytes(fields[8..16].try_into().unwrap());
    let resource = usize::from_le_bytes(fields[16..].try_into().unwrap());
    ensure!(
        flags & 0x2040 == 0 || offset == 0,
        "unsupported_offset={offset:#x} buf_addr={memory:#x}"
    );
    let cpu_only = resource == 0;
    ensure!(
        !cpu_only || flags & 4 != 0,
        "no_backing unowned buf_addr={memory:#x}"
    );
    let key = if cpu_only { memory } else { resource };
    state()
        .allocations
        .get(&key)
        .copied()
        .filter(|b| b.cpu_only == cpu_only && b.address != 0)
        .with_context(|| format!("no_backing buf_addr={memory:#x} resource={resource:#x}"))
}

pub fn prepare_ring_seed(ring: usize, rva: usize, wrapper: usize, size: usize) -> Result<SeedId> {
    let b = cpu_backing(wrapper)?;
    let address = b.address;
    ensure!(
        size != 0 && size <= b.size,
        "size_mismatch buf_addr={address:#x} available={}",
        b.size
    );
    let (id, source) =
        prepare_seed(b.allocation, size).with_context(|| format!("buf_addr={address:#x}"))?;
    let mut retail = state();
    ensure!(retail.live(b.allocation), "retired buf_addr={address:#x}");
    if let std::collections::hash_map::Entry::Vacant(slot) = retail.logged_rings.entry(ring) {
        slot.insert(b.allocation.resource);
        drop(retail);
        tracing::info!(
            ring_rva = format_args!("{rva:#x}"),
            ring_addr = format_args!("{ring:#x}"),
            wrapper = format_args!("{wrapper:#x}"),
            buf_addr = format_args!("{address:#x}"),
            size,
            source,
            "M6 CPU ring seed"
        );
    }
    Ok(id)
}

pub fn ring_mirror(wrapper: usize, sub: u32, size: usize) -> Result<(SeedId, AllocationSeed)> {
    let b = cpu_backing(wrapper)?;
    let id = existing_seed(b.allocation, sub, size).with_context(|| {
        format!(
            "missing_mirror buf_addr={:#x} available={} sub={sub}",
            b.address, b.size
        )
    })?;
    Ok((
        id,
        open_seed(id, &[]).with_context(|| format!("buf_addr={:#x}", b.address))?,
    ))
}

/// Provision the first seed from a committed, still untouched allocation.
pub fn zero_seed(allocation: Allocation, subresource: u32, size: usize) -> Result<SeedId> {
    known_seed(allocation, subresource, size)?
        .map(|(id, _)| id)
        .context("M6 backing is not known zero")
}

fn known_seed(
    allocation: Allocation,
    subresource: u32,
    size: usize,
) -> Result<Option<(SeedId, &'static str)>> {
    ensure!(crate::perf_flags::m6_de_uma(), "M6 is disabled");
    let mut retail = state();
    let backing = retail
        .allocations
        .get(&allocation.resource)
        .filter(|b| b.allocation == allocation)
        .context("no_backing")?;
    ensure!(
        size > 0 && size <= backing.size,
        "size_mismatch available={}",
        backing.size
    );
    let key = (allocation.resource, subresource);
    if let Some(seed) = retail.state.seeds.get(&key) {
        ensure!(
            !seed.retired && seed.extent == size,
            "size_mismatch mirror={}",
            seed.extent
        );
        return Ok(Some((SeedId { key, id: seed.id }, "mirror")));
    }
    if !backing.zeroed {
        return Ok(None);
    }
    let id = register_seed(
        &mut retail.state,
        allocation.resource,
        subresource,
        vec![0; size].into_boxed_slice(),
    )?;
    Ok(Some((id, "committed_zero")))
}

/// Provision CPU-authored rings before Map. Placed heaps can contain
/// nonzero bytes even on first use. Never infer provenance from the lock
/// pointer or read a GPU upload mapping. UAV views use a fenced capture.
pub fn prepare_cpu_seed(allocation: Allocation, size: usize) -> Result<SeedId> {
    Ok(prepare_seed(allocation, size)?.0)
}

fn prepare_seed(allocation: Allocation, size: usize) -> Result<(SeedId, &'static str)> {
    if let Some(known) = known_seed(allocation, 0, size)? {
        return Ok(known);
    }
    let backing = *state()
        .allocations
        .get(&allocation.resource)
        .filter(|b| b.allocation == allocation && size > 0 && size <= b.size)
        .context("invalid M6 CPU seed allocation")?;
    ensure!(
        !crate::pieces::holds(backing.address as u64, size as u64),
        "piece_excluded"
    );
    let _reading = crate::watch::title_memory_reading_now(backing.address, size)
        .context("M6 seed backing is being remapped")?;
    // Allow ordinary private RAM and runtime-owned, file-mapped title
    // views. A randomly mapped PAGE_READWRITE region is insufficient.
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_READONLY,
        PAGE_READWRITE, VirtualQuery,
    };
    let title_view = crate::titleviews::shown(backing.address, size);
    let mut at = backing.address;
    let end = at.checked_add(size).context("M6 seed address overflow")?;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: asks Windows for metadata only, without accessing the page.
        let n = unsafe {
            VirtualQuery(
                at as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        ensure!(
            n != 0 && info.State == MEM_COMMIT,
            "unmapped_va={at:#x} state={:#x}",
            info.State
        );
        ensure!(
            info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD == 0,
            "guard_page={at:#x}"
        );
        ensure!(
            info.Type == MEM_PRIVATE || (info.Type == MEM_MAPPED && title_view),
            "untrusted_type={:#x} va={at:#x}",
            info.Type
        );
        ensure!(
            matches!(info.Protect, PAGE_READWRITE | PAGE_READONLY)
                && info.AllocationProtect == PAGE_READWRITE,
            "bad_protect={:#x} alloc_protect={:#x} va={at:#x}",
            info.Protect,
            info.AllocationProtect
        );
        at = (info.BaseAddress as usize)
            .checked_add(info.RegionSize)
            .filter(|&next| next > at)
            .context("invalid M6 CPU region")?;
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .context("M6 CPU seed allocation failed")?;
    bytes.resize(size, 0);
    ensure!(
        crate::host::read_title(backing.address as *const u8, &mut bytes),
        "M6 CPU seed read failed"
    );
    let mut retail = state();
    ensure!(retail.live(allocation), "M6 allocation retired");
    // A concurrent prepare may have won. Never replace its publication.
    if let Some(seed) = retail.state.seeds.get(&(allocation.resource, 0)) {
        ensure!(
            !seed.retired && seed.extent == size,
            "M6 seed extent changed"
        );
        return Ok((
            SeedId {
                key: (allocation.resource, 0),
                id: seed.id,
            },
            "mirror",
        ));
    }
    let id = register_seed(
        &mut retail.state,
        allocation.resource,
        0,
        bytes.into_boxed_slice(),
    )?;
    let source = if title_view && crate::heapfeed::holds(backing.address as u64, size as u64) {
        "fed_heap"
    } else if backing.cpu_only {
        "wcheap"
    } else {
        "pre_map_cpu"
    };
    Ok((id, source))
}

/// A partial update may cover only a prefix of the original allocation.
pub fn existing_seed(allocation: Allocation, subresource: u32, size: usize) -> Option<SeedId> {
    let retail = state();
    let key = (allocation.resource, subresource);
    let seed = retail.state.seeds.get(&key)?;
    (retail.live(allocation) && !seed.retired && size <= seed.extent)
        .then_some(SeedId { key, id: seed.id })
}

/// Provision a seed from a completed GPU generation or authoritative CPU bytes
/// belonging to this allocation. A mapped write-only destination is unsuitable.
pub fn seed(allocation: Allocation, subresource: u32, bytes: &[u8]) -> Result<SeedId> {
    ensure!(crate::perf_flags::m6_de_uma(), "M6 is disabled");
    let mut retail = state();
    ensure!(retail.live(allocation), "M6 allocation retired");
    register_seed(
        &mut retail.state,
        allocation.resource,
        subresource,
        bytes.into(),
    )
}

pub struct AllocationSeed(SeedId, Box<[u8]>);

pub fn open_seed(id: SeedId, users: &[QueuePoint]) -> Result<AllocationSeed> {
    for point in users {
        point.wait()?;
    }
    let mut retail = state();
    let seed = selected_seed(&mut retail.state, id)?;
    ensure!(!seed.busy, "M6 staging seed is already leased");
    seed.busy = true;
    Ok(AllocationSeed(id, std::mem::take(&mut seed.bytes)))
}

impl AllocationSeed {
    pub fn read(&self, bytes: &mut [u8]) -> Result<()> {
        selected_seed(&mut state().state, self.0)?;
        bytes.copy_from_slice(self.1.get(..bytes.len()).context("invalid M6 seed span")?);
        Ok(())
    }

    pub fn published(mut self, bytes: &[u8]) -> Result<()> {
        self.1
            .get_mut(..bytes.len())
            .context("invalid M6 published span")?
            .copy_from_slice(bytes);
        selected_seed(&mut state().state, self.0)?;
        Ok(())
    }
}

impl Drop for AllocationSeed {
    fn drop(&mut self) {
        // Retirement may have replaced this key while we owned its bytes.
        if let Ok(seed) = selected_seed(&mut state().state, self.0) {
            seed.bytes = std::mem::take(&mut self.1);
            seed.busy = false;
        }
    }
}

fn host() -> Result<&'static crate::host::Host> {
    ensure!(crate::perf_flags::m6_de_uma(), "M6 is disabled");
    crate::host::host().context("no GPU host")
}

fn footprint(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    subresource: u32,
) -> Result<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, Layout)> {
    // SAFETY: a live texture. D3D12 returns an invalid size for invalid layouts.
    let desc = unsafe { resource.GetDesc() };
    ensure!(
        desc.SampleDesc.Count == 1,
        "M6 capture requires a single-sample texture"
    );
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0;
    let mut total = 0;
    unsafe {
        device.GetCopyableFootprints(
            &desc,
            subresource,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            None,
            Some(&mut total),
        );
    }
    let pitch = footprint.Footprint.RowPitch;
    let depth_pitch = pitch
        .checked_mul(rows)
        .filter(|&n| n != 0)
        .context("invalid M6 texture pitch")?;
    let size = (depth_pitch as usize)
        .checked_mul(footprint.Footprint.Depth as usize)
        .filter(|&size| size > 0 && size <= u32::MAX as usize)
        .context("invalid M6 texture span")?;
    ensure!(total <= size as u64, "invalid M6 texture footprint");
    Ok((
        footprint,
        Layout {
            size,
            pitch,
            depth_pitch,
        },
    ))
}

fn live_texture(allocation: Allocation) -> Result<Arc<crate::resource::HostTexture>> {
    let _live =
        crate::resource::lock_live_texture(allocation.resource).context("M6 texture is retired")?;
    ensure!(state().live(allocation), "M6 texture allocation changed");
    crate::resource::host_copy_made(allocation.resource as crate::object::This)
        .context("M6 texture has no host copy")
}

/// A completed texture capture and its exact physical backing. Holding a
/// lease does not prevent the title from retiring its resource.
pub struct FormatLease {
    allocation: Allocation,
    texture: Arc<crate::resource::HostTexture>,
    pin: Pin,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

impl FormatLease {
    pub fn pin(&self) -> &Pin {
        &self.pin
    }
}

/// Resolve a title resource before header decoding. This is also the first
/// use path for dirty-copy textures that had no earlier CPU read Map.
pub fn capture_texture(
    allocation: Allocation,
    owner: usize,
    subresource: u32,
) -> Result<FormatLease> {
    let host = host()?;
    let incarnation =
        member(allocation, owner, subresource).context("M6 texture allocation changed")?;
    let _timer = timing::Timer::start(&timing::READ_NS);
    let lease = host.m6_transfer(
        |list| {
            let texture = live_texture(allocation)?;
            let (footprint, layout) = footprint(&host.device, &texture.texture, subresource)?;
            let capture = Recorded::private(incarnation, layout)
                .context("cannot allocate M6 texture readback")?;
            texture_copy(
                list,
                &texture,
                subresource,
                &capture.buffer,
                footprint,
                false,
            );
            let keep = (texture.clone(), capture.buffer.clone());
            Ok(((texture, capture, footprint), keep))
        },
        |(texture, capture, footprint), point| {
            let pin = capture
                .publish(point, None)
                .context("M6 texture retired during capture")?;
            Ok(FormatLease {
                allocation,
                texture,
                pin,
                footprint,
            })
        },
    )?;
    drop(_timer);
    // Public contract promises readable bytes on return.
    lease.pin.wait()?;
    Ok(lease)
}

/// Upload the entire writable format staging view before another title
/// submission may use the resource. Used by close and destructor teardown.
pub fn upload_format(lease: FormatLease, bytes: &[u8]) -> Result<()> {
    let host = host()?;
    ensure!(
        bytes.len() == lease.pin.layout().size,
        "invalid M6 format upload span"
    );
    let _timer = timing::upload(bytes.len());
    let upload = upload_buffer(&host.device, bytes)?;
    host.m6_transfer(
        |list| {
            let ticket = lease.pin.ticket();
            ensure!(latest(ticket), "M6 format seed superseded");
            let texture = live_texture(lease.allocation)?;
            ensure!(
                Arc::ptr_eq(&texture, &lease.texture),
                "M6 texture backing changed"
            );
            texture_copy(
                list,
                &texture,
                ticket.incarnation.member.subresource,
                &upload.0,
                lease.footprint,
                true,
            );
            Ok(((), (texture, upload)))
        },
        |(), _| Ok(()),
    )?;
    Ok(())
}

fn latest(ticket: Ticket) -> bool {
    let retail = state();
    retail
        .members
        .get(&ticket.incarnation.member)
        .is_some_and(|entry| {
            entry
                .copies
                .back()
                .is_some_and(|copy| copy.ticket == ticket)
        })
}

fn upload_buffer(device: &ID3D12Device, bytes: &[u8]) -> Result<pool::Upload> {
    let upload = pool::Upload::new(device, bytes.len())?;
    // SAFETY: exclusive ownership until the exact submission fence retires.
    unsafe {
        let mut data = std::ptr::null_mut();
        upload
            .0
            .Map(0, Some(&D3D12_RANGE::default()), Some(&mut data))?;
        ensure!(!data.is_null(), "M6 upload mapping returned null");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast(), bytes.len());
        std::arch::x86_64::_mm_sfence();
        upload.0.Unmap(
            0,
            Some(&D3D12_RANGE {
                Begin: 0,
                End: bytes.len(),
            }),
        );
    }
    Ok(upload)
}

fn texture_copy(
    list: &ID3D12GraphicsCommandList,
    texture: &crate::resource::HostTexture,
    subresource: u32,
    buffer: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    upload: bool,
) {
    let access = if upload {
        crate::barriers::ACCESS_COPY_DEST
    } else {
        crate::barriers::ACCESS_COPY_SOURCE
    };
    let barriers = texture
        .layout_of(subresource)
        .filter(|&layout| !crate::barriers::holds(layout, access))
        .map(|layout| {
            crate::barriers::around(
                &texture.texture,
                [subresource, 0, 0, 0, 0, 0],
                layout,
                access,
            )
        });
    if let Some([before, _]) = &barriers {
        crate::barriers::record_textures_q(list, std::slice::from_ref(before), false);
    }
    let image = crate::texture::part(&texture.texture, subresource);
    let linear = crate::texture::rows(buffer, footprint);
    let (dst, src) = if upload {
        (&image, &linear)
    } else {
        (&linear, &image)
    };
    // SAFETY: the exact live subresource is bracketed for this access and the
    // buffer footprint was computed for it on this device.
    unsafe { list.CopyTextureRegion(dst, 0, 0, 0, src, None) };
    if let Some([_, after]) = &barriers {
        crate::barriers::record_textures_q(list, std::slice::from_ref(after), false);
    }
}

/// Retain the exact GPU-owned buffer across the worker join. Its
/// untouched ranges need neither a readback nor a CPU mirror.
pub struct ViewTarget {
    allocation: Allocation,
    address: usize,
    size: usize,
    shadow: Arc<crate::shadow::Shadow>,
}

impl ViewTarget {
    pub fn open(allocation: Allocation, lock: crate::wcheap::Lock, size: usize) -> Option<Self> {
        let backing = *state().allocations.get(&allocation.resource)?;
        if backing.allocation != allocation
            || backing.address != lock.ptr
            || size == 0
            || size > backing.size
            || !crate::wcheap::view_lock(lock, size)
        {
            return None;
        }
        let address = lock.ptr;
        // Materialize the shadow before close. A deferred whole first
        // upload would otherwise destroy the bytes we intend to keep.
        let shadow = crate::shadow::find(address as u64, size as u64)?;
        let target = Self {
            allocation,
            address,
            size,
            shadow,
        };
        target.valid().then_some(target)
    }

    pub fn valid(&self) -> bool {
        let live = state().live(self.allocation);
        live && crate::shadow::view_shadow(
            self.allocation.resource,
            self.address as u64,
            self.size as u64,
        )
        .is_some_and(|s| Arc::ptr_eq(&s, &self.shadow))
    }

    pub fn unlock(
        &self,
        lock: crate::wcheap::Lock,
        bytes: &[u8],
        spans: &[(usize, usize)],
    ) -> bool {
        let sent = self.valid()
            && self.address == lock.ptr
            && self.size == bytes.len()
            && crate::wcheap::unlock_view(lock, &self.shadow, bytes, spans);
        if sent {
            timing::VIEW_PARTIAL.fetch_add(1, Relaxed);
            timing::VIEW_REGIONS.fetch_add(spans.len() as u64, Relaxed);
        }
        sent
    }
}

/// Non-taken views still use a whole upload. Only a fenced snapshot
/// of this exact member can seed its untouched bytes.
pub fn capture_view(allocation: Allocation, size: usize) -> Result<Pin> {
    timing::VIEW_READS.fetch_add(1, Relaxed);
    let member = texture_member(allocation, 0).context("M6 buffer allocation changed")?;
    capture_buffer(allocation, member, size)
}

/// Acquire the selected member without exposing its backing address.
/// On the first selection the producer may have already submitted. Join
/// both queues and snapshot the same shadow before using later publications.
pub fn selected_ring(owner: usize, allocation: Allocation, before: Option<u64>) -> Option<Pin> {
    if !bind_ring(owner, allocation) {
        return None;
    }
    let incarnation = ring_member(owner, allocation)?;
    if let Some(generation) = before {
        return pin_before(incarnation.member, generation);
    }
    if let Some(latest) = pin(incarnation.member, false) {
        return Some(latest);
    }
    let size = state().allocations.get(&allocation.resource)?.size;
    capture_buffer(allocation, incarnation, size).ok()
}

pub fn texture_pin(allocation: Allocation) -> Option<Pin> {
    let incarnation = texture_member(allocation, 0)?;
    pin(incarnation.member, false).filter(|p| p.ticket().incarnation == incarnation)
}

pub fn texture_layout(allocation: Allocation) -> Result<Layout> {
    let texture = live_texture(allocation)?;
    Ok(footprint(&host()?.device, &texture.texture, 0)?.1)
}

fn capture_buffer(allocation: Allocation, member: Incarnation, size: usize) -> Result<Pin> {
    let host = host()?;
    let _timer = timing::Timer::start(&timing::READ_NS);
    host.m6_transfer(
        |list| {
            let backing = *state()
                .allocations
                .get(&allocation.resource)
                .context("M6 backing retired")?;
            let len = u32::try_from(size).context("M6 buffer seed span overflow")?;
            ensure!(
                backing.allocation == allocation && size > 0 && size <= backing.size,
                "invalid M6 buffer seed span"
            );
            let shadow = crate::shadow::find(backing.address as u64, size as u64)
                .context("M6 buffer has no GPU backing")?;
            ensure!(
                shadow.left(backing.address as u64) >= size as u64,
                "M6 buffer seed crosses a shadow"
            );
            let capture = Recorded::private(
                member,
                Layout {
                    size,
                    pitch: len,
                    depth_pitch: len,
                },
            )
            .context("cannot allocate M6 buffer readback")?;
            // SAFETY: the exact buffer range is retained and prior GPU users are
            // joined by the serialized transfer.
            unsafe {
                list.CopyBufferRegion(
                    &capture.buffer,
                    0,
                    &shadow.buffer,
                    shadow.offset(backing.address as u64),
                    size as u64,
                );
            }
            let keep = (shadow, capture.buffer.clone());
            Ok((capture, keep))
        },
        |capture, point| {
            capture
                .publish(point, None)
                .context("M6 buffer retired during capture")
        },
    )
}

/// Submit the CPU seed for the same physical member and generation that the
/// VFX reader pinned. The next title submission observes this update.
pub fn upload_seed_next_gen(previous: &Pin, bytes: &[u8]) -> Result<()> {
    let host = host()?;
    let ticket = previous.ticket();
    let member = ticket.incarnation.member;
    ensure!(
        previous.0.complete() && !bytes.is_empty() && bytes.len() <= previous.layout().size,
        "invalid M6 ring upload span"
    );
    let _timer = timing::upload(bytes.len());
    host.m6_staged(|| {
        ensure!(latest(ticket), "M6 ring seed superseded");
        let backing = *state()
            .allocations
            .get(&member.resource)
            .context("M6 ring allocation retired")?;
        let shadow = crate::shadow::find(backing.address as u64, backing.size as u64)
            .context("M6 ring has no GPU backing")?;
        ensure!(
            shadow
                .readback()
                .is_some_and(|rb| rb.m6_conversion() == Some(ticket.incarnation)),
            "M6 ring backing changed"
        );
        ensure!(
            crate::shadow::stage_readback(&shadow, backing.address as u64, bytes),
            "M6 ring seed could not be staged"
        );
        timing::STAGED.fetch_add(1, Relaxed);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf_flags::{M6_DE_UMA, with_forced};

    // Uses the process-wide upload queue and timing totals, so run alone.
    #[test]
    #[ignore = "requires isolated D3D12 host and empty submission queue"]
    fn m6_host_slot7_taken_view_keeps_gpu_prefix_without_a_drain() -> Result<()> {
        use crate::{shadow, wcheap};
        with_forced(M6_DE_UMA, true, || {
            const ROW: usize = 0x5c0;
            const N: usize = ROW * 128;
            let host = host()?;
            let key = 0x274_0001;
            // Deliberately invalid as a CPU source. All published bytes
            // must come from staging, even for a physical suballocation.
            let addr = 0x274_0000_0000usize;
            crate::regions::reserved(addr, N, 0x2000_3000, 0x283, 0x2404, false);
            wcheap::taken_rings_making(true);
            wcheap::ring_filling(true);
            wcheap::creating(0x88, 4, true, false);
            created(key, addr, N, false);
            shadow::register(key, addr as u64, N as u64);
            wcheap::create_ended(true);
            wcheap::ring_filling(false);
            wcheap::taken_rings_making(false);
            let lock = wcheap::Lock {
                ptr: addr,
                size: N,
                mode: 2,
                resource: Some(wcheap::Resource {
                    mem_flags: 4,
                    bind: 0x88,
                    memory: addr,
                    len: N,
                }),
            };
            let alloc = allocation(key).unwrap();
            let copy = shadow::find(addr as u64, N as u64).unwrap();
            let offset = copy.offset(addr as u64);
            let mut expected: Vec<u8> = (0..N).map(|i| (i ^ (i >> 7)) as u8).collect();
            let prior = upload_buffer(&host.device, &expected)?;
            let list = host.new_list().unwrap();
            list.mark_work();
            unsafe {
                list.list()
                    .CopyBufferRegion(&copy.buffer, offset, &prior.0, 0, N as u64)
            };
            list.close();
            host.execute(&[&list]);

            let staged = vec![0x6b; N];
            let mut spans = Vec::new();
            for i in 0..128 {
                let a = ROW * i + if i % 3 == 0 { 0 } else { 0xa0 };
                let b = ROW * (i + 1);
                spans.push((a, b));
                expected[a..b].copy_from_slice(&staged[a..b]);
            }
            let counters = || {
                [
                    timing::READS.load(Relaxed),
                    timing::WAIT_NS.load(Relaxed),
                    timing::SUBMITS.load(Relaxed),
                    timing::VIEW_READS.load(Relaxed),
                ]
            };
            let before = counters();
            wcheap::locked(lock);
            assert!(ViewTarget::open(alloc, wcheap::Lock { mode: 1, ..lock }, N).is_none());
            let target = ViewTarget::open(alloc, lock, N).context("no taken view")?;
            assert!(!shadow::stage_view(&copy, &staged, &[(1, N + 1)]));
            assert!(!shadow::stage_view(&copy, &staged, &[(0, 10), (9, 20)]));
            assert!(target.unlock(lock, &staged, &spans));
            assert!(!target.unlock(lock, &staged, &spans));
            assert_eq!(counters(), before);
            assert!(shadow::owned_sends_waiting());
            eprintln!("slot7 delta reads=0 wait_ns=0 direct_submits=0 view_captures=0");

            // Only the oracle drains the real submission after the measured path.
            let out = host
                .read_back_buffer(crate::hostmem::Pool::ReadBack, N as u64)
                .unwrap();
            let list = host.new_list().unwrap();
            list.mark_work();
            unsafe {
                list.list()
                    .CopyBufferRegion(&out, 0, &copy.buffer, offset, N as u64)
            };
            list.close();
            host.execute(&[&list]);
            let mut mapped = std::ptr::null_mut();
            unsafe {
                out.Map(0, None, Some(&mut mapped))?;
                let got = std::slice::from_raw_parts(mapped.cast::<u8>(), N);
                assert_eq!(got.iter().zip(&expected).position(|(a, b)| a != b), None);
                out.Unmap(0, None);
            }
            created(key, addr, N, false);
            assert!(!target.valid());
            destroyed(key);
            shadow::unregister(key, addr as u64);
            crate::regions::untake(addr);
            Ok(())
        })
    }

    #[test]
    fn m6_host_pooled_upload_and_readback_respect_fences_and_last_pin() -> Result<()> {
        with_forced(M6_DE_UMA, true, || {
            let host = host()?;
            let key = 0x264_0001;
            const N: usize = 1031;
            created(key, 0x264_1000, N, false);
            let member = current_member(key, 0).unwrap();
            let layout = Layout {
                size: N,
                pitch: N as u32,
                depth_pitch: N as u32,
            };
            let upload = upload_buffer(&host.device, &[0x43; N])?;
            let first = upload.0.clone();
            let other = upload_buffer(&host.device, &[0x12; N])?;
            assert_ne!(first, other.0);
            drop(upload);
            let upload = upload_buffer(&host.device, &[0x64; N])?;
            assert_eq!(first, upload.0);
            let pin = host.m6_transfer(
                |list| {
                    let capture = Recorded::allocate(member, layout).unwrap();
                    let held = (capture.buffer.clone(), upload);
                    // SAFETY: private, equal-sized buffers retained through this signal.
                    unsafe { list.CopyBufferRegion(&held.0, 0, &held.1.0, 0, N as u64) };
                    Ok((capture, held))
                },
                |capture, point| capture.publish(point, None).context("publish"),
            )?;
            pin.wait()?;
            let resource = pin.0.resource.clone();
            assert_eq!(pin.bytes().unwrap(), &[0x64; N]);
            destroyed(key);
            crate::host::drain_completed_retired();
            let fresh = pool::readback(&host.device, N)?;
            assert_ne!(fresh, resource);
            assert_eq!(pin.bytes().unwrap(), &[0x64; N]);
            drop(pin);
            assert_eq!(pool::readback(&host.device, N)?, resource);

            // Destroy before the producer fence. No CPU pin remains, but
            // the pool must still refuse reuse of this resource.
            created(key, 0x264_1000, N, false);
            let member = current_member(key, 0).unwrap();
            let fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            let point = QueuePoint { fence, value: 1 };
            let pending = Recorded::new(member, layout, fresh.clone(), 0)
                .publish(point.clone(), None)
                .unwrap();
            destroyed(key);
            drop(pending);
            crate::host::drain_completed_retired();
            assert_ne!(pool::readback(&host.device, N)?, fresh);
            unsafe { point.fence.Signal(1)? };
            Ok(())
        })
    }

    #[test]
    fn m6_host_released_backing_hands_its_readbacks_over_whole_and_undropped() -> Result<()> {
        with_forced(M6_DE_UMA, true, || {
            let host = host()?;
            let (key, neighbor, address) = (0x264_3001, 0x264_3002, 0x264_4000);
            const N: usize = 256;
            let layout = Layout { size: N, pitch: N as u32, depth_pitch: N as u32 };
            let fence: ID3D12Fence = unsafe { host.device.CreateFence(1, D3D12_FENCE_FLAG_NONE)? };
            let publish = |key| {
                let point = QueuePoint { fence: fence.clone(), value: 1 };
                let pin = Recorded::allocate(current_member(key, 0).unwrap(), layout).unwrap().publish(point, None).unwrap();
                Arc::downgrade(&pin.0)
            };
            created(key, address, N, false);
            created(neighbor, address + N, N, false);
            let (copy, kept) = (publish(key), publish(neighbor));

            let mut retired = Copies::new();
            state().remove(key, &mut retired);
            assert_eq!(retired.iter().map(Arc::as_ptr).collect::<Vec<_>>(), [copy.as_ptr()]);
            assert_eq!(copy.strong_count(), 1);
            reap_together(retired);

            created(key, address, N, false);
            let again = publish(key);
            backing_released(address);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while copy.strong_count() + again.strong_count() != 0 {
                assert!(std::time::Instant::now() < deadline, "released readbacks were never dropped");
                crate::host::drain_completed_retired();
            }
            assert_eq!(kept.strong_count(), 1);
            destroyed(neighbor);
            Ok(())
        })
    }

    #[test]
    fn m6_host_release_index_tracks_shared_base_and_address_reuse() {
        let (a, b, base) = (0x264_1001, 0x264_1002, 0x264_2000);
        created_at(a, base + 8, 8, base, false);
        created_at(b, base + 16, 8, base, false);
        created_at(a, base + 40, 8, base + 32, false);
        backing_released(base + 8);
        backing_released(base);
        assert!(allocation(a).is_some());
        assert!(allocation(b).is_none());
        backing_released(base + 40);
        assert!(allocation(a).is_none());
    }

    #[test]
    fn m6_host_fed_heap_requires_registered_system_view() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::*;
        with_forced(M6_DE_UMA, true, || unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                65536,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, 65536);
            let base = view.Value as usize;
            assert_ne!(base, 0);
            view.Value.cast::<u8>().write_bytes(0x71, 65536);
            let key = 0x250_0002;
            created_at(key, base + 128, 32, base, false);
            let a = allocation(key).unwrap();
            assert!(
                prepare_cpu_seed(a, 32)
                    .unwrap_err()
                    .to_string()
                    .contains("untrusted_type")
            );
            crate::titleviews::title_memory_view(base, 65536, section as usize, 0);
            let id = prepare_cpu_seed(a, 32).unwrap();
            let mut bytes = [0; 32];
            open_seed(id, &[]).unwrap().read(&mut bytes).unwrap();
            assert_eq!(bytes, [0x71; 32]);
            backing_released(base);
            crate::titleviews::views_gone(base, 65536);
            UnmapViewOfFile(view);
            CloseHandle(section);
        });
    }

    #[test]
    fn m6_host_placed_ring_pre_map_seed_preserves_holes_and_rejects_stale_backing() {
        with_forced(M6_DE_UMA, true, || {
            let resource = 0x235_0001;
            let mut ram = vec![0xabu8; 128];
            let base = ram.as_mut_ptr() as usize;
            created_at(resource, base + 16, 32, base, false);
            let a = allocation(resource).unwrap();
            assert!(zero_seed(a, 0, 32).is_err());
            assert!(existing_seed(a, 0, 32).is_none());
            let id = prepare_cpu_seed(a, 32).unwrap();
            mapped(resource);
            ram.fill(0);
            let mut out = [0; 32];
            let lease = open_seed(id, &[]).unwrap();
            assert_eq!(prepare_cpu_seed(a, 32).unwrap(), id);
            assert!(open_seed(id, &[]).is_err());
            lease.read(&mut out).unwrap();
            assert_eq!(out, [0xab; 32]);
            lease.published(&[0xcd; 4]).unwrap();
            let again = prepare_cpu_seed(a, 32).unwrap();
            open_seed(again, &[]).unwrap().read(&mut out).unwrap();
            assert_eq!(&out[..4], &[0xcd; 4]);
            assert_eq!(&out[4..], &[0xab; 28]);
            backing_released(base);
            assert!(prepare_cpu_seed(a, 32).is_err());
            assert!(open_seed(id, &[]).is_err());
            created(resource, 1, 32, false);
            assert!(prepare_cpu_seed(allocation(resource).unwrap(), 32).is_err());
            destroyed(resource);
        });
    }

    #[test]
    fn m6_host_disabled_has_no_allocation_seed_or_readback() {
        with_forced(M6_DE_UMA, false, || {
            let resource = 0x209_010;
            let fake = Allocation { resource, id: 0 };
            assert!(host().is_err());
            assert!(!bind_ring(1, fake));
            assert!(zero_seed(fake, 0, 8).is_err());
            assert!(seed(fake, 0, &[0; 8]).is_err());
            assert!(allocation(resource).is_none());
            assert!(
                pin(
                    Member {
                        owner: 1,
                        resource,
                        subresource: 0
                    },
                    false
                )
                .is_none()
            );
        });
    }

    #[test]
    fn m6_host_format_seeds_and_writes_exact_texture() -> Result<()> {
        with_forced(M6_DE_UMA, true, || {
            let resource = crate::resource::committed_for_paging_test();
            struct Release(crate::object::This);
            impl Drop for Release {
                fn drop(&mut self) {
                    crate::resource::release_paging_test_texture(self.0);
                }
            }
            let _release = Release(resource);
            let _texture = crate::resource::host_copy(resource).context("create format texture")?;
            let allocation = allocation(resource as usize).unwrap();
            let owner = 0x43a4ba0;
            let lock = capture_texture(allocation, owner, 0)?;
            let original = lock.pin().clone();
            let layout = original.layout();
            let mut bytes = original.bytes().unwrap().to_vec();
            let row = [0xef; 16 * 4];
            for line in bytes.chunks_exact_mut(layout.pitch as usize) {
                line[..row.len()].copy_from_slice(&row);
            }
            upload_format(lock, &bytes)?;
            let second = capture_texture(allocation, owner, 0)?;
            for line in second
                .pin()
                .bytes()
                .unwrap()
                .chunks_exact(layout.pitch as usize)
            {
                assert_eq!(&line[..row.len()], &row);
            }
            assert_ne!(&original.bytes().unwrap()[..row.len()], &row);
            drop(_release);
            assert!(!valid(second.pin().ticket()));
            assert_eq!(&second.pin().bytes().unwrap()[..row.len()], &row);
            Ok(())
        })
    }

    #[test]
    fn m6_host_rt_size_joins_the_producer_and_transfer_fences() -> Result<()> {
        with_forced(M6_DE_UMA, true, || {
            let host = host()?;
            let resource = 0x209_030;
            created(resource, 0x12_2000, 8, true);
            let member = current_member(resource, 0).unwrap();
            let readback = buffer(
                &host.device,
                16,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )?;
            let packed = upload_buffer(
                &host.device,
                &[0, 0, 0, 0, 0, 0, 0, 0, 9, 8, 7, 6, 5, 4, 3, 2],
            )?;
            let point = host.m6_transfer(
                |list| {
                    // SAFETY: two live buffers with a range of 16 bytes.
                    unsafe { list.CopyBufferRegion(&readback, 0, &packed.0, 0, 16) };
                    Ok(((), (readback.clone(), packed)))
                },
                |(), point| Ok(point),
            )?;
            point.wait()?;
            // Independent signals model the post-build and title transfer
            // submissions. Both must become visible before taking the qword.
            let producer: ID3D12Fence =
                unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            let transfer: ID3D12Fence =
                unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            let capture = Recorded::new(
                member,
                Layout {
                    size: 8,
                    pitch: 8,
                    depth_pitch: 8,
                },
                readback,
                8,
            );
            let pin = capture
                .publish(
                    QueuePoint {
                        fence: transfer.clone(),
                        value: 3,
                    },
                    Some(QueuePoint {
                        fence: producer.clone(),
                        value: 7,
                    }),
                )
                .unwrap();
            let name = member.member;
            assert!(self::pin(name, true).is_none());
            unsafe { transfer.Signal(3)? };
            assert!(pin.bytes().is_none());
            unsafe { producer.Signal(7)? };
            pin.wait()?;
            assert_eq!(
                self::pin(name, true).unwrap().bytes(),
                Some(&[9, 8, 7, 6, 5, 4, 3, 2][..])
            );
            destroyed(resource);
            assert!(!valid(pin.ticket()));
            Ok(())
        })
    }

    #[test]
    fn m6_host_backing_release_invalidates_only_the_owning_allocation() {
        let base = 0x509_000;
        let resource = 0x209_040;
        let neighbor = 0x209_050;
        created_at(resource, base + 0x100, 64, base, false);
        created(neighbor, base + 0x200, 64, false);
        backing_released(base);
        assert!(allocation(resource).is_none());
        assert!(allocation(neighbor).is_some());
        destroyed(neighbor);
    }

    #[test]
    fn m6_host_resource_retire_reallocate_rejects_stale_seed() -> Result<()> {
        with_forced(M6_DE_UMA, true, || {
            let resource = 0x209_020;
            let address = 0x12_0000;
            created(resource, address, 8, true);
            let first = allocation(resource).unwrap();
            let id = zero_seed(first, 0, 8)?;
            let lease = open_seed(id, &[])?;
            let mut bytes = [0xff; 8];
            lease.read(&mut bytes)?;
            assert_eq!(bytes, [0; 8]);
            lease.published(&[3; 4])?;
            let stale = open_seed(id, &[])?;
            stale.read(&mut bytes)?;
            assert_eq!(bytes, [3, 3, 3, 3, 0, 0, 0, 0]);

            destroyed(resource);
            created(resource, address, 8, false);
            let replacement = allocation(resource).unwrap();
            assert_ne!(first, replacement);
            assert!(stale.read(&mut bytes).is_err());
            assert!(zero_seed(first, 0, 8).is_err());
            assert!(zero_seed(replacement, 0, 8).is_err());
            let fresh = seed(replacement, 0, &[9; 8])?;
            let lease = open_seed(fresh, &[])?;
            drop(stale);
            assert!(open_seed(fresh, &[]).is_err());
            lease.read(&mut bytes)?;
            assert_eq!(bytes, [9; 8]);
            destroyed(resource);
            Ok(())
        })
    }
}
