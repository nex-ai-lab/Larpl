use crate::descriptor::{self, View, host::{IdentityHeap, TitleCbv}};
use crate::host::HostList;
use crate::resource::HostTexture;
use crate::shadow::Shadow;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

pub(crate) fn needed() -> bool {
    super::switches::pt_sun_enabled()
}

pub(crate) const MAIN_DEPTH_ENTRY: u32 = 37;

const TRACES: [&str; 28] = [
    "1250dc0656b3c091",
    "17829ac71aab4e8d",
    "221925bf9ed4e06e",
    "22f3f0f74693bff9",
    "43ce3255529b200a",
    "534b3645dd344ab2",
    "693d1d787d4a22eb",
    "7ec122fc9eedf367",
    "813783478ebb80e6",
    "881646f629ed5b13",
    "9701445db7a7e2f9",
    "9ad3577822ed8af2",
    "a0544eac81df1fc8",
    "a1b20bc47e3c9597",
    "a41f0b553a07e79d",
    "a96bb7e19625fc8d",
    "afeea48bbb9913ad",
    "b1e1f8b58b12a8bb",
    "ba263b6ab4b6d619",
    "c2d3fdeffa839418",
    "d4c32d1ea3b676be",
    "d50c03da6d935d87",
    "e8c962358d862e3f",
    "e9c39e7efe3c508d",
    "f656e96a62bb116b",
    "fb515ca95d694c18",
    "ff6a098566877642",
    "ffd9788ba9fec033",
];

pub(crate) fn trace(hash: &str) -> Option<&'static str> {
    TRACES.binary_search(&hash).ok().map(|at| TRACES[at])
}

#[cfg(test)]
pub(crate) fn published_count() -> u64 {
    PUBLISHED.load(Relaxed)
}

#[cfg(test)]
pub(crate) fn other_depth_count() -> u64 {
    MISSED[Miss::Depth as usize].load(Relaxed)
}

#[cfg(test)]
pub(crate) fn first_other_depth() -> Option<&'static str> {
    FIRST_OTHER_DEPTH.get().map(String::as_str)
}

const CONSTANT_BYTES: u64 = 212;
const RAW_BYTES: [u64; 3] = [312, 68, 32];
const INPUTS: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    Absent,
    Slot,
    Changed,
    Retired,
    Extent,
    Short,
    Upload,
}

impl Refusal {
    const COUNT: usize = 7;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Miss {
    Unpublished,
    Epoch,
    Frame,
    Heap,
    Depth,
}

static NO_DEPTH: AtomicU64 = AtomicU64::new(0);
static PUBLISHED: AtomicU64 = AtomicU64::new(0);
static MATCHED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MISSED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static BOUND: [AtomicU64; INPUTS] = [const { AtomicU64::new(0) }; INPUTS];
static REFUSED: [[AtomicU64; INPUTS]; Refusal::COUNT] = [const { [const { AtomicU64::new(0) }; INPUTS] }; Refusal::COUNT];

static FIRST_OTHER_DEPTH: OnceLock<String> = OnceLock::new();

pub(crate) fn no_depth() {
    NO_DEPTH.fetch_add(1, Relaxed);
}

fn counted<T: Default>(input: usize, bound: Result<T, Refusal>) -> T {
    match bound {
        Ok(bound) => {
            BOUND[input].fetch_add(1, Relaxed);
            bound
        }
        Err(why) => {
            REFUSED[why as usize][input].fetch_add(1, Relaxed);
            T::default()
        }
    }
}

pub(super) fn report() {
    let load = |counts: &[AtomicU64; INPUTS]| counts.each_ref().map(|count| count.load(Relaxed));
    let published = PUBLISHED.load(Relaxed);
    let [same_frame, frame_before] = MATCHED.each_ref().map(|count| count.load(Relaxed));
    let [unpublished, other_epoch, stale_frame, other_heap, other_depth] = MISSED.each_ref().map(|count| count.load(Relaxed));
    let no_depth = NO_DEPTH.load(Relaxed);
    if published + no_depth + unpublished == 0 {
        return;
    }
    let [absent, slot, changed, retired, extent, short, upload] = REFUSED.each_ref().map(load);
    tracing::info!(
        inputs = "constants material instances projections original_depth relief flags",
        published, no_depth, same_frame, frame_before,
        unpublished, other_epoch, stale_frame, other_heap, other_depth,
        bound = ?load(&BOUND),
        ?absent, ?slot, ?changed, ?retired, ?extent, ?short, ?upload,
        first_other_depth = FIRST_OTHER_DEPTH.get().map_or("none", String::as_str),
        "PT sun live inputs summary"
    );
}

pub(crate) struct Texture {
    index: u32,
    record: [u32; 8],
    view: View,
    resource: Weak<HostTexture>,
}

impl Texture {
    pub(crate) fn capture(pc: &IdentityHeap, index: u32, view: View) -> Result<Self, Refusal> {
        if !pc.holds(index) || index == 0 {
            return Err(Refusal::Slot);
        }
        let record = descriptor::read_record(pc.title_handle(index));
        let resource = texture_of(&view).ok_or(Refusal::Retired)?;
        Ok(Self {
            index,
            record,
            view,
            resource: Arc::downgrade(&resource),
        })
    }

    fn bind(&self, pc: &IdentityHeap, list: &HostList, size: [u32; 2]) -> Result<u32, Refusal> {
        if descriptor::read_record::<8>(pc.title_handle(self.index)) != self.record {
            return Err(Refusal::Changed);
        }
        let shown = pc.read_pt_slot_meta(self.index)
            .is_some_and(|meta| meta.is_resident() && meta.kind() == super::scene::PT_SLOT_KIND_TEX2D);
        if !shown {
            return Err(Refusal::Slot);
        }
        let resource = self.resource.upgrade().ok_or(Refusal::Retired)?;
        let current = texture_of(&self.view).ok_or(Refusal::Retired)?;
        if !Arc::ptr_eq(&current, &resource) {
            return Err(Refusal::Changed);
        }
        if super::gpu::resource_extent(&resource.texture) != size {
            return Err(Refusal::Extent);
        }
        crate::draw::read_sun_texture(list, &self.view);
        list.keep(&resource.texture);
        Ok(self.index)
    }
}

fn texture_of(view: &View) -> Option<Arc<HostTexture>> {
    descriptor::host::texture_use(view)?.side.copy
}

pub(crate) struct Raw {
    view: View,
    shadow: Weak<Shadow>,
    start: u64,
    bytes: u64,
}

impl Raw {
    pub(crate) fn capture(view: View) -> Result<Self, Refusal> {
        let (shadow, start, bytes) = descriptor::host::buffer_copy_made(&view).ok_or(Refusal::Retired)?;
        if bytes == 0 || start % 4 != 0 {
            return Err(Refusal::Short);
        }
        Ok(Self {
            view,
            shadow: Arc::downgrade(&shadow),
            start,
            bytes: bytes.min(shadow.left(start)),
        })
    }

    fn bind(&self, list: &HostList, min: u64) -> Result<(u64, u32), Refusal> {
        if self.bytes < min {
            return Err(Refusal::Short);
        }
        let shadow = self.shadow.upgrade().ok_or(Refusal::Retired)?;
        let (current, start, bytes) = descriptor::host::buffer_copy_made(&self.view).ok_or(Refusal::Retired)?;
        if !Arc::ptr_eq(&current, &shadow) || start != self.start || bytes < self.bytes {
            return Err(Refusal::Changed);
        }
        list.hold_copy(&shadow);
        list.keep(&shadow.buffer);
        if let Some(lease) = shadow.direct() {
            list.hold(Box::new(Arc::clone(lease)));
        }
        if shadow.host_shape().1.contains(
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            use crate::barriers::{
                ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Buffer, SYNC_COMPUTE_SHADING,
                record_buffers,
            };
            let barrier = Buffer::whole(
                [SYNC_COMPUTE_SHADING; 2],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                &shadow.buffer,
            );
            record_buffers(list, &[barrier], "PT sun inputs");
        }
        Ok((
            shadow.gpu(start),
            self.bytes.min(u64::from(u32::MAX)) as u32,
        ))
    }
}

fn bind_constants(list: &HostList, block: TitleCbv) -> Result<u64, Refusal> {
    if u64::from(block.bytes()) < CONSTANT_BYTES {
        return Err(Refusal::Short);
    }
    crate::draw::pc_pass::constants_in_reach(list, block, CONSTANT_BYTES).ok_or(Refusal::Upload)
}

fn described(texture: &ID3D12Resource) -> String {
    let desc = unsafe { texture.GetDesc() };
    let va = crate::resource::written_address(texture).map_or_else(|| "unknown".into(), |va| format!("{va:#x}"));
    format!(
        "{}x{} format {} flags {:#x} va {va} resource {:p}",
        desc.Width, desc.Height, desc.Format.0, desc.Flags.0, texture.as_raw()
    )
}

struct Inputs {
    trace: &'static str,
    epoch: u64,
    frame: u64,
    depth: Weak<HostTexture>,
    heap: u32,
    constants: Result<TitleCbv, Refusal>,
    buffers: [Result<Raw, Refusal>; 3],
    textures: [Result<Texture, Refusal>; 3],
}

impl Inputs {
    fn recent(&self, frame: u64) -> bool {
        frame.saturating_sub(self.frame) <= 1
    }

    fn miss(&self, epoch: u64, frame: u64, heap: u32, depth: &ID3D12Resource) -> Option<Miss> {
        if self.epoch != epoch {
            Some(Miss::Epoch)
        } else if !self.recent(frame) {
            Some(Miss::Frame)
        } else if self.heap != heap {
            Some(Miss::Heap)
        } else if self.depth.upgrade().is_none_or(|source| source.texture.as_raw() != depth.as_raw()) {
            Some(Miss::Depth)
        } else {
            None
        }
    }

    fn describe_depth(&self) -> String {
        let depth = self.depth.upgrade().map_or_else(
            || "released".into(),
            |depth| format!("{} id {}", described(&depth.texture), depth.id),
        );
        format!("{} frame {} T0[{MAIN_DEPTH_ENTRY}] {depth}", self.trace, self.frame)
    }
}

type Latest = [Option<Arc<Inputs>>; 2];

static LATEST: Mutex<Latest> = Mutex::new([const { None }; 2]);

pub(crate) fn publish(
    trace: &'static str,
    heap: u32,
    depth: &Arc<HostTexture>,
    constants: Result<TitleCbv, Refusal>,
    buffers: [Result<Raw, Refusal>; 3],
    textures: [Result<Texture, Refusal>; 3],
) {
    let frame = crate::frame::current();
    let epoch = super::current_epoch();
    let depth = Arc::downgrade(depth);
    PUBLISHED.fetch_add(1, Relaxed);
    let mut slots = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    let same = slots.iter().position(|slot| slot.as_ref().is_some_and(|slot| slot.depth.ptr_eq(&depth)));
    let index = same.unwrap_or_else(|| {
        let age = |slot: &Option<Arc<Inputs>>| slot.as_ref().map(|slot| (slot.epoch, slot.frame));
        usize::from(age(&slots[1]) < age(&slots[0]))
    });
    slots[index] = Some(Arc::new(Inputs { trace, epoch, frame, depth, heap, constants, buffers, textures }));
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Bound {
    pub(crate) textures: [u32; 3],
    pub(crate) buffers: [u64; 4],
    pub(crate) planar_bytes: [u32; 2],
}

fn latest_for(slots: &Latest, epoch: u64, frame: u64, heap: u32, depth: &ID3D12Resource) -> Result<Arc<Inputs>, Miss> {
    let mut nearest = Miss::Unpublished;
    for inputs in slots.iter().flatten() {
        match inputs.miss(epoch, frame, heap, depth) {
            None => return Ok(Arc::clone(inputs)),
            Some(miss) => nearest = nearest.max(miss),
        }
    }
    Err(nearest)
}

fn note_other_depth(slots: &Latest, frame: u64, depth: &ID3D12Resource) {
    FIRST_OTHER_DEPTH.get_or_init(|| {
        let published: Vec<_> = slots.iter().flatten().map(|inputs| inputs.describe_depth()).collect();
        let note = format!("trace frame {frame} depth {}; published {}", described(depth), published.join(" | "));
        tracing::warn!(note, "PT sun live inputs belong to another depth");
        note
    });
}

pub(crate) fn bind(pc: &IdentityHeap, list: &HostList, depth: &ID3D12Resource) -> Bound {
    let frame = crate::frame::current();
    let slots = LATEST.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let inputs = match latest_for(&slots, super::current_epoch(), frame, pc.raw_identity(), depth) {
        Ok(inputs) => inputs,
        Err(miss) => {
            MISSED[miss as usize].fetch_add(1, Relaxed);
            if miss == Miss::Depth {
                note_other_depth(&slots, frame, depth);
            }
            return Bound::default();
        }
    };
    MATCHED[usize::from(inputs.frame != frame)].fetch_add(1, Relaxed);
    let size = super::gpu::resource_extent(depth);
    let constants = counted(0, inputs.constants.and_then(|block| bind_constants(list, block)));
    let raw: [(u64, u32); 3] = std::array::from_fn(|i| {
        let raw = inputs.buffers[i].as_ref().map_err(|why| *why);
        counted(1 + i, raw.and_then(|raw| raw.bind(list, RAW_BYTES[i])))
    });
    let textures = std::array::from_fn(|i| {
        let texture = inputs.textures[i].as_ref().map_err(|why| *why);
        counted(4 + i, texture.and_then(|texture| texture.bind(pc, list, size)))
    });
    crate::barriers::flush(list);
    Bound {
        textures,
        buffers: [constants, raw[0].0, raw[1].0, raw[2].0],
        planar_bytes: [raw[1].1, raw[2].1],
    }
}
