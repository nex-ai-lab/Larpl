//! Fenced copies for the Native VI M6 host. Callers identify the exact owner
//! and member at the producer boundary. The GPU storage and CPU pins outlive
//! their queue work independently of the title objects.
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, ensure};
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

pub mod timing;
pub(crate) mod pool;
pub mod retail;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Member {
    pub owner: usize,
    pub resource: usize,
    pub subresource: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Incarnation {
    member: Member,
    id: u64,
}

impl Incarnation {
    pub fn id(self) -> u64 {
        self.id
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Ticket {
    pub incarnation: Incarnation,
    pub generation: u64,
    pub fence: u64,
}

#[derive(Clone)]
pub struct QueuePoint {
    pub fence: ID3D12Fence,
    pub value: u64,
}

impl QueuePoint {
    pub fn complete(&self) -> bool {
        let done = unsafe { self.fence.GetCompletedValue() };
        done != u64::MAX && done >= self.value
    }

    pub fn wait(&self) -> Result<()> {
        if !self.complete() {
            ensure!(
                unsafe { self.fence.GetCompletedValue() } != u64::MAX,
                "device removed"
            );
            let event = unsafe { CreateEventW(None, false, false, None)? };
            let result = unsafe {
                let armed = self.fence.SetEventOnCompletion(self.value, event);
                let result = armed.map(|()| WaitForSingleObject(event, 5_000));
                let _ = CloseHandle(event);
                result
            }?;
            ensure!(
                result == WAIT_OBJECT_0 && self.complete(),
                "M6 transfer did not complete"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Layout {
    pub size: usize,
    pub pitch: u32,
    pub depth_pitch: u32,
}

#[derive(Clone)]
struct Target {
    resource: ID3D12Resource,
    offset: u64,
    layout: Layout,
}

struct MemberState {
    incarnation: Incarnation,
    target: Target,
    next_generation: u64,
    generations: VecDeque<Arc<Readback>>,
}

impl MemberState {
    fn trim(&mut self) {
        // Behind every in-flight generation, retain the two most recent
        // completed generations for fallback. Existing pins retain their
        // resources even when their generation leaves this deque.
        trim_generations(&mut self.generations);
    }
}

fn trim_generations(generations: &mut VecDeque<Arc<Readback>>) {
        let discard = generations
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, generation)| generation.complete())
            .nth(1)
            .map_or(0, |(index, _)| index);
        generations.drain(..discard);
}

struct Flight {
    point: QueuePoint,
    _allocator: ID3D12CommandAllocator,
    _list: ID3D12CommandList,
    _source: ID3D12Resource,
    _destination: ID3D12Resource,
    _producers: Vec<QueuePoint>,
}

struct Readback {
    ticket: Ticket,
    point: QueuePoint,
    dependency: Option<QueuePoint>,
    resource: ID3D12Resource,
    layout: Layout,
    offset: usize,
    mapped: OnceLock<usize>,
    pooled: bool,
}

impl Readback {
    fn complete(&self) -> bool {
        self.point.complete() && self.dependency.as_ref().is_none_or(QueuePoint::complete)
    }
}

impl Drop for Readback {
    fn drop(&mut self) {
        if self.mapped.get().is_some_and(|&addr| addr != 0) {
            unsafe { self.resource.Unmap(0, Some(&D3D12_RANGE::default())) };
        }
        // Last CPU pin AND deque reference gone. An early retirement
        // retains its GPU lifetime separately but cannot recycle storage.
        if self.pooled && self.complete() {
            pool::recycle(false, self.layout.size, &self.resource);
        }
    }
}

#[derive(Clone)]
pub struct Pin(Arc<Readback>);

impl Pin {
    pub fn ticket(&self) -> Ticket {
        self.0.ticket
    }

    pub fn layout(&self) -> Layout {
        self.0.layout
    }

    pub fn point(&self) -> &QueuePoint {
        &self.0.point
    }

    pub fn wait(&self) -> Result<()> {
        let _wait = (self.0.pooled && !self.0.complete())
            .then(|| timing::Timer::start(&timing::WAIT_NS));
        if let Some(producer) = &self.0.dependency {
            producer.wait()?;
        }
        self.0.point.wait()
    }

    pub fn bytes(&self) -> Option<&[u8]> {
        let readback = &self.0;
        if !readback.complete() {
            return None;
        }
        let addr = *readback.mapped.get_or_init(|| {
            let range = D3D12_RANGE {
                Begin: readback.offset,
                End: readback.offset + readback.layout.size,
            };
            let mut ptr = std::ptr::null_mut();
            if unsafe { readback.resource.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() {
                ptr as usize
            } else {
                0
            }
        });
        // A completed immutable resource remains mapped until the final pin drops.
        (addr != 0)
            .then(|| unsafe { std::slice::from_raw_parts((addr as *const u8).add(readback.offset), readback.layout.size) })
    }
}

#[derive(Default)]
struct State {
    next_id: u64,
    fence_value: u64,
    members: HashMap<Member, MemberState>,
    seeds: HashMap<(usize, u32), Seed>,
    pending: Vec<Flight>,
    failed: bool,
}

pub struct Transfers {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    state: Mutex<State>,
}

impl Transfers {
    #[cfg(test)]
    fn new(device: ID3D12Device) -> Result<Self> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        };
        let queue = unsafe { device.CreateCommandQueue(&desc)? };
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Self {
            device,
            queue,
            fence,
            state: Mutex::default(),
        })
    }

    /// Register the physical storage before any generation is published.
    /// Re-registering the same numeric addresses invalidates the old tickets.
    pub fn register_buffer(
        &self,
        member: Member,
        resource: ID3D12Resource,
        offset: u64,
        size: u32,
    ) -> Result<Incarnation> {
        let desc = unsafe { resource.GetDesc() };
        ensure!(
            member.subresource == 0 && desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER,
            "expected a buffer"
        );
        ensure!(
            size != 0
                && offset
                    .checked_add(u64::from(size))
                    .is_some_and(|end| end <= desc.Width),
            "invalid buffer span"
        );
        self.register(
            member,
            Target {
                resource,
                offset,
                layout: Layout {
                    size: size as usize,
                    pitch: size,
                    depth_pitch: size,
                },
            },
        )
    }

    fn register(&self, member: Member, target: Target) -> Result<Incarnation> {
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        unsafe { target.resource.GetHeapProperties(Some(&mut heap), None)? };
        ensure!(
            heap.Type == D3D12_HEAP_TYPE_DEFAULT,
            "M6 requires DEFAULT storage"
        );
        let mut state = self.state.lock().unwrap();
        let id = state
            .next_id
            .checked_add(1)
            .context("M6 incarnation overflow")?;
        state.next_id = id;
        let incarnation = Incarnation { member, id };
        state.members.insert(
            member,
            MemberState {
                incarnation,
                target,
                next_generation: 0,
                generations: VecDeque::new(),
            },
        );
        Ok(incarnation)
    }

    pub fn retire(&self, incarnation: Incarnation) {
        let mut state = self.state.lock().unwrap();
        if state
            .members
            .get(&incarnation.member)
            .is_some_and(|m| m.incarnation == incarnation)
        {
            state.members.remove(&incarnation.member);
        }
    }

    /// Capture after all listed producer queues. The point returned for this
    /// copy must also precede any subsequent write to the captured storage.
    ///
    /// # Safety
    /// The selected subresource must allow COPY_SOURCE after the listed queue
    /// points (including implicit buffer promotion from COMMON). The points
    /// must refer to already submitted work on this
    /// device. All later users must order their accesses after the result.
    pub unsafe fn capture(
        &self,
        incarnation: Incarnation,
        producers: &[QueuePoint],
    ) -> Result<QueuePoint> {
        let mut state = self.state.lock().unwrap();
        let entry = exact(&state, incarnation)?;
        let generation = entry
            .next_generation
            .checked_add(1)
            .context("M6 generation overflow")?;
        let target = entry.target.clone();
        let readback = buffer(
            &self.device,
            target.layout.size,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let point = self.submit(&mut state, &target, &readback, producers, None)?;
        let ticket = Ticket {
            incarnation,
            generation,
            fence: point.value,
        };
        let entry = state.members.get_mut(&incarnation.member).unwrap();
        entry.trim();
        entry.generations.push_back(Arc::new(Readback {
            ticket,
            point: point.clone(),
            dependency: None,
            resource: readback,
            layout: target.layout,
            offset: 0,
            mapped: OnceLock::new(),
            pooled: false,
        }));
        entry.next_generation = generation;
        Ok(point)
    }

    pub fn pin(&self, member: Member, before: Option<u64>) -> Option<Pin> {
        let mut state = self.state.lock().unwrap();
        let found = state.members.get_mut(&member).and_then(|entry| {
            entry.trim();
            match before {
                None => entry.generations.back().cloned(),
                Some(generation) => entry
                    .generations
                    .iter()
                    .rev()
                    .find(|p| p.ticket.generation < generation && p.point.complete())
                    .cloned(),
            }
        });
        found.map(Pin)
    }

    pub fn valid(&self, ticket: Ticket) -> bool {
        exact(&self.state.lock().unwrap(), ticket.incarnation)
            .is_ok_and(|m| ticket.generation > 0 && ticket.generation <= m.next_generation)
    }

    /// Upload a triangle prefix to the same member while its exact readback
    /// generation remains current. Returns the queue point for the next user.
    ///
    /// # Safety
    /// Same resource-state and queue ordering requirements as capture.
    pub unsafe fn upload_seed_next_gen(
        &self,
        previous: &Pin,
        bytes: &[u8],
        producers: &[QueuePoint],
    ) -> Result<QueuePoint> {
        ensure!(previous.0.point.complete(), "M6 seed pin is not ready");
        self.upload(previous.ticket(), bytes, producers)
    }

    /// Upload a writable format lock to its registered physical storage.
    ///
    /// # Safety
    /// Same resource-state and queue ordering requirements as capture.
    pub unsafe fn upload_format(
        &self,
        previous: &Pin,
        bytes: &[u8],
        producers: &[QueuePoint],
    ) -> Result<QueuePoint> {
        ensure!(
            previous.0.point.complete() && bytes.len() == previous.layout().size,
            "invalid format seed"
        );
        self.upload(previous.ticket(), bytes, producers)
    }

    fn upload(
        &self,
        previous: Ticket,
        bytes: &[u8],
        producers: &[QueuePoint],
    ) -> Result<QueuePoint> {
        let mut state = self.state.lock().unwrap();
        let entry = exact(&state, previous.incarnation)?;
        ensure!(
            entry
                .generations
                .back()
                .is_some_and(|p| p.ticket == previous),
            "M6 seed superseded"
        );
        let target = entry.target.clone();
        ensure!(
            !bytes.is_empty()
                && bytes.len() <= target.layout.size,
            "invalid upload span"
        );
        let upload = buffer(
            &self.device,
            bytes.len(),
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        unsafe {
            let mut dest = std::ptr::null_mut();
            upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut dest))?;
            ensure!(!dest.is_null(), "upload mapping returned null");
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dest.cast(), bytes.len());
            std::arch::x86_64::_mm_sfence();
            upload.Unmap(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: bytes.len(),
                }),
            );
        }
        let point = self.submit(&mut state, &target, &upload, producers, Some(bytes.len()))?;
        Ok(point)
    }

    fn submit(
        &self,
        state: &mut State,
        target: &Target,
        staging: &ID3D12Resource,
        producers: &[QueuePoint],
        upload: Option<usize>,
    ) -> Result<QueuePoint> {
        ensure!(!state.failed, "M6 timeline failed");
        state.pending.retain(|f| !f.point.complete());
        let value = state
            .fence_value
            .checked_add(1)
            .filter(|&n| n != u64::MAX)
            .context("M6 fence overflow")?;
        let kind = D3D12_COMMAND_LIST_TYPE_COPY;
        let allocator: ID3D12CommandAllocator =
            unsafe { self.device.CreateCommandAllocator(kind)? };
        let list: ID3D12GraphicsCommandList =
            unsafe { self.device.CreateCommandList(0, kind, &allocator, None)? };
        unsafe {
            if let Some(size) = upload {
                list.CopyBufferRegion(&target.resource, target.offset, staging, 0, size as u64);
            } else {
                list.CopyBufferRegion(
                    staging,
                    0,
                    &target.resource,
                    target.offset,
                    target.layout.size as u64,
                );
            }
            list.Close()?;
        }
        let list: ID3D12CommandList = list.cast()?;
        for producer in producers {
            ensure!(
                producer.value != u64::MAX
                    && unsafe { producer.fence.GetCompletedValue() } != u64::MAX,
                "invalid or removed M6 producer timeline"
            );
        }
        for producer in producers {
            if !producer.complete() {
                unsafe { self.queue.Wait(&producer.fence, producer.value)? };
            }
        }
        let point = QueuePoint {
            fence: self.fence.clone(),
            value,
        };
        state.pending.push(Flight {
            point: point.clone(),
            _allocator: allocator,
            _list: list.clone(),
            _source: target.resource.clone(),
            _destination: staging.clone(),
            _producers: producers.to_vec(),
        });
        state.fence_value = value;
        let signal = unsafe {
            self.queue.ExecuteCommandLists(&[Some(list)]);
            self.queue.Signal(&self.fence, value)
        };
        if let Err(error) = signal {
            // Execution may have started even if the signal failed. Keep
            // referenced resources alive and reject further submissions.
            state.failed = true;
            return Err(error.into());
        }
        Ok(point)
    }

    /// Allocation supplies the bytes it initialized in normal CPU memory.
    /// A GPU-authored member must use a completed pin for its seed.
    pub fn register_cpu_seed(
        &self,
        resource: usize,
        subresource: u32,
        bytes: &[u8],
    ) -> Result<SeedId> {
        register_seed(
            &mut self.state.lock().unwrap(),
            resource,
            subresource,
            bytes.into(),
        )
    }

    pub fn register_readback_seed(&self, pin: &Pin) -> Result<SeedId> {
        let member = pin.ticket().incarnation.member;
        let bytes = pin.bytes().context("M6 seed readback has not completed")?;
        let mut state = self.state.lock().unwrap();
        let entry = exact(&state, pin.ticket().incarnation)?;
        ensure!(
            entry
                .generations
                .back()
                .is_some_and(|p| p.ticket == pin.ticket()),
            "M6 seed readback is stale"
        );
        register_seed(&mut state, member.resource, member.subresource, bytes.into())
    }

    pub fn retire_seed(&self, id: SeedId) {
        let mut state = self.state.lock().unwrap();
        if let Some(seed) = state.seeds.get_mut(&id.key).filter(|seed| seed.id == id.id) {
            if seed.busy {
                seed.retired = true;
            } else {
                state.seeds.remove(&id.key);
            }
        }
    }

    /// Wait for previous GPU users of the selected member. The title must
    /// keep that member leased until the returned seed lease closes.
    pub fn open_seed(&self, id: SeedId, retired: &[QueuePoint]) -> Result<SeedLease<'_>> {
        for point in retired {
            point.wait()?;
        }
        let mut state = self.state.lock().unwrap();
        let seed = selected_seed(&mut state, id)?;
        ensure!(!seed.busy, "M6 staging seed is already leased");
        seed.busy = true;
        Ok(SeedLease { host: self, id })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeedId {
    key: (usize, u32),
    id: u64,
}

struct Seed {
    id: u64,
    // The retail lease takes the bytes while busy, preserving the extent
    // for concurrent pre-Map validation.
    extent: usize,
    bytes: Box<[u8]>,
    busy: bool,
    retired: bool,
}

pub struct SeedLease<'a> {
    host: &'a Transfers,
    id: SeedId,
}

impl SeedLease<'_> {
    pub fn seed(&self, destination: &mut [u8]) -> Result<()> {
        let mut state = self.host.state.lock().unwrap();
        let seed = selected_seed(&mut state, self.id)?;
        destination.copy_from_slice(
            seed.bytes
                .get(..destination.len())
                .context("invalid M6 seed span")?,
        );
        Ok(())
    }

    /// Refresh the seed after an entry has copied the staging bytes into
    /// the write-only destination and issued SFENCE. Call before unlock.
    pub fn published(self, bytes: &[u8]) -> Result<()> {
        let mut state = self.host.state.lock().unwrap();
        let seed = selected_seed(&mut state, self.id)?;
        seed.bytes
            .get_mut(..bytes.len())
            .context("invalid M6 published span")?
            .copy_from_slice(bytes);
        Ok(())
    }
}

impl Drop for SeedLease<'_> {
    fn drop(&mut self) {
        let mut state = self.host.state.lock().unwrap();
        if let Some(seed) = state
            .seeds
            .get_mut(&self.id.key)
            .filter(|seed| seed.id == self.id.id)
        {
            if seed.retired {
                state.seeds.remove(&self.id.key);
            } else {
                seed.busy = false;
            }
        }
    }
}

fn register_seed(
    state: &mut State,
    resource: usize,
    subresource: u32,
    bytes: Box<[u8]>,
) -> Result<SeedId> {
    let key = (resource, subresource);
    ensure!(
        state.seeds.get(&key).is_none_or(|seed| !seed.busy),
        "M6 seed still has a CPU lease"
    );
    let id = state
        .next_id
        .checked_add(1)
        .context("M6 seed incarnation overflow")?;
    let seed = Seed {
        id,
        extent: bytes.len(),
        bytes,
        busy: false,
        retired: false,
    };
    state.next_id = id;
    state.seeds.insert(key, seed);
    Ok(SeedId { key, id })
}

fn selected_seed(state: &mut State, id: SeedId) -> Result<&mut Seed> {
    state
        .seeds
        .get_mut(&id.key)
        .filter(|seed| seed.id == id.id && !seed.retired)
        .context("retired M6 seed")
}

impl Drop for Transfers {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap();
        if let Some(last) = state.pending.last() {
            if !state.failed && last.point.wait().is_ok() {
                return;
            }
            // A timed-out or failed signal cannot prove safe destruction.
            // Retain COM objects until process teardown.
            std::mem::forget(std::mem::take(&mut state.pending));
        }
    }
}

fn exact(state: &State, incarnation: Incarnation) -> Result<&MemberState> {
    state
        .members
        .get(&incarnation.member)
        .filter(|m| m.incarnation == incarnation)
        .ok_or_else(|| anyhow!("retired M6 incarnation"))
}

fn buffer(
    device: &ID3D12Device,
    size: usize,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut resource = None;
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut resource,
        )?
    };
    resource.context("D3D12 returned no committed buffer")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m6_host_fenced_readback_and_one_way_upload() -> Result<()> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device)? };
        let device = device.context("no D3D12 device")?;
        let host = Transfers::new(device.clone())?;
        let a = Member {
            owner: 1,
            resource: 2,
            subresource: 0,
        };
        let card = buffer(
            &device,
            8,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        let incarnation = host.register_buffer(a, card.clone(), 0, 8)?;

        // Keep a real producer queue blocked on a test fence so its signal
        // cannot complete until after the consumer attempts to read.
        let producer_queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?
        };
        let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let producer: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        unsafe {
            producer_queue.Wait(&gate, 1)?;
            producer_queue.Signal(&producer, 1)?;
        }
        let first = unsafe {
            host.capture(
                incarnation,
                &[QueuePoint {
                    fence: producer.clone(),
                    value: 1,
                }],
            )?
        };
        let first_pin = host.pin(a, None).unwrap();
        assert!(first_pin.bytes().is_none());
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        unsafe {
            first_pin
                .0
                .resource
                .GetHeapProperties(Some(&mut heap), None)?;
            gate.Signal(1)?;
        }
        assert_eq!(heap.Type, D3D12_HEAP_TYPE_READBACK);
        first.wait()?;
        let before = first_pin.bytes().unwrap().to_vec();

        let next = unsafe { host.upload_seed_next_gen(&first_pin, &[7; 8], &[])? };
        unsafe {
            producer_queue.Wait(&gate, 2)?;
            producer_queue.Signal(&producer, 2)?;
        }
        let second = unsafe {
            host.capture(
                incarnation,
                &[
                    next,
                    QueuePoint {
                        fence: producer.clone(),
                        value: 2,
                    },
                ],
            )?
        };
        let second_pin = host.pin(a, None).unwrap();
        assert!(second_pin.bytes().is_none());
        let fallback = host.pin(a, Some(second_pin.ticket().generation)).unwrap();
        assert_eq!(fallback.ticket(), first_pin.ticket());
        unsafe { gate.Signal(2)? };
        second.wait()?;
        assert_eq!(second_pin.bytes(), Some(&[7; 8][..]));
        assert_eq!(first_pin.bytes(), Some(before.as_slice()));
        let format = unsafe { host.upload_format(&second_pin, &[13; 8], &[])? };
        let third = unsafe { host.capture(incarnation, &[format])? };
        third.wait()?;
        assert_eq!(host.pin(a, None).unwrap().bytes(), Some(&[13; 8][..]));
        assert_eq!(second_pin.bytes(), Some(&[7; 8][..]));

        let seed = host.register_readback_seed(&host.pin(a, None).unwrap())?;
        let lease = host.open_seed(seed, &[])?;
        let mut stage = [0; 8];
        lease.seed(&mut stage)?;
        assert_eq!(stage, [13; 8]);
        assert!(host.open_seed(seed, &[]).is_err());
        lease.published(&[3; 4])?;
        let lease = host.open_seed(seed, &[])?;
        lease.seed(&mut stage)?;
        assert_eq!(stage, [3, 3, 3, 3, 13, 13, 13, 13]);
        host.retire_seed(seed);
        assert!(lease.seed(&mut stage).is_err());
        assert!(
            host.register_cpu_seed(a.resource, a.subresource, &stage)
                .is_err()
        );
        drop(lease);
        assert!(host.open_seed(seed, &[]).is_err());
        assert!(
            host.register_cpu_seed(a.resource, a.subresource, &stage)
                .is_ok()
        );

        host.retire(incarnation);
        let replacement = host.register_buffer(a, card, 0, 8)?;
        assert_ne!(replacement, incarnation);
        assert!(!host.valid(first_pin.ticket()));
        assert!(host.pin(a, None).is_none());
        assert_eq!(second_pin.bytes(), Some(&[7; 8][..]));
        Ok(())
    }
}
