//! Process-lifetime retail device. A submitted list owns its resources
//! through the actual graphics fence, independent of title frame retirement.
use super::*;
use std::sync::atomic::Ordering::Relaxed;

pub(crate) struct Direct {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
}
struct Pending {
    point: QueuePoint,
    direct: Direct,
    held: Box<dyn Send>,
}
static PENDING: Mutex<VecDeque<Pending>> = Mutex::new(VecDeque::new());

impl Direct {
    pub(crate) fn open(device: &ID3D12Device, fence: &ID3D12Fence) -> Result<Self> {
        let pending = {
            let mut pool = PENDING.lock().unwrap();
            // Outstanding lists stay in graphics signal order. Bound the
            // backlog even on a stalled device. Never wait under either lock.
            if pool
                .front()
                .is_some_and(|f| f.point.fence == *fence && (pool.len() >= 8 || f.point.complete()))
            {
                pool.pop_front()
            } else {
                None
            }
        };
        if let Some(flight) = pending {
            if let Err(e) = flight.point.wait() {
                std::mem::forget(flight);
                return Err(e);
            }
            drop(flight.held);
            let direct = flight.direct;
            // SAFETY: exact completion and exclusive ownership of the pair.
            unsafe {
                direct.allocator.Reset()?;
                direct.list.Reset(&direct.allocator, None)?;
            }
            return Ok(direct);
        }
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let allocator = unsafe { device.CreateCommandAllocator(kind)? };
        let list = unsafe { device.CreateCommandList(0, kind, &allocator, None)? };
        timing::LISTS.fetch_add(1, Relaxed);
        Ok(Self { allocator, list })
    }

    pub(crate) fn retain(self, point: QueuePoint, held: impl Send + 'static) {
        timing::SUBMITS.fetch_add(1, Relaxed);
        PENDING.lock().unwrap().push_back(Pending {
            point,
            direct: self,
            held: Box::new(held),
        });
    }
}

// Only the singleton retail host uses this cache. Dedicated resources only,
// never a slice of a shared allocation. Exact sizes keep bounds unchanged.
static FREE: Mutex<Vec<(bool, usize, ID3D12Resource)>> = Mutex::new(Vec::new());
const MAX_BYTES: usize = 32 << 20;

pub(super) fn recycle(upload: bool, size: usize, buffer: &ID3D12Resource) {
    let mut free = FREE.lock().unwrap();
    let charge = |n: usize| n.next_multiple_of(65536);
    if size <= MAX_BYTES
        && free.len() < 128
        && free.iter().map(|(_, n, _)| charge(*n)).sum::<usize>() + charge(size) <= MAX_BYTES
    {
        free.push((upload, size, buffer.clone()));
    }
}

fn take(device: &ID3D12Device, upload: bool, size: usize) -> Result<ID3D12Resource> {
    let mut free = FREE.lock().unwrap();
    if let Some(i) = free
        .iter()
        .rposition(|(kind, n, _)| (*kind, *n) == (upload, size))
    {
        return Ok(free.swap_remove(i).2);
    }
    drop(free);
    let (heap, state) = if upload {
        (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)
    } else {
        (D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)
    };
    let resource = buffer(device, size, heap, state)?;
    timing::ALLOCS.fetch_add(1, Relaxed);
    Ok(resource)
}

pub(crate) fn readback(device: &ID3D12Device, size: usize) -> Result<ID3D12Resource> {
    take(device, false, size)
}

pub(super) struct Upload(pub ID3D12Resource, usize);
impl Upload {
    pub(super) fn new(device: &ID3D12Device, size: usize) -> Result<Self> {
        Ok(Self(take(device, true, size)?, size))
    }
}
impl Drop for Upload {
    fn drop(&mut self) {
        recycle(true, self.1, &self.0);
    }
}
