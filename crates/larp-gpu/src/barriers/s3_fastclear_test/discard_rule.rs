use super::super::{
    ACCESS_DEPTH_STENCIL_WRITE, BatchScratch, DISCARDS, LAYOUT_DEPTH_STENCIL_WRITE, Read, SYNC_DEPTH_STENCIL,
    record, zero_on_compute, zero_texels,
};
use super::*;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

const SIDE: u32 = 256;
const HALF: usize = 32 << 20;
const STRIDE: usize = 2 << 20;
const COPY_INTO: (u32, u32, u32) = (SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_COPY_DEST);
const DEPTH_INTO: (u32, u32, u32) = (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE);
const UAV_ONLY: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const TARGET: D3D12_RESOURCE_FLAGS =
    D3D12_RESOURCE_FLAGS(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0);

const ENV: [(&str, Option<&str>); 3] =
    [("LARP_ALIAS_SHARE", Some("1")), ("LARP_DISCARD_ZERO", None), ("LARP_DEEP_BARRIERS", None)];

fn sentinel(seed: u32) -> Vec<u8> {
    let texel = |i: u32| ((i % SIDE).wrapping_mul(73_856_093) ^ (i / SIDE).wrapping_mul(19_349_663) ^ seed) | 0x0101_0101;
    (0..SIDE * SIDE).flat_map(|i| texel(i).to_le_bytes()).collect()
}

static POOL_AT: AtomicUsize = AtomicUsize::new(0);

fn halves_share(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
    let base = POOL_AT.load(Relaxed);
    out.extend((from..to).step_by(64 << 10).map(|at| (at, [1, (at - base) % HALF])));
    true
}

fn shared_pool() -> usize {
    let room = std::alloc::Layout::from_size_align(2 * HALF, 64 << 10).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
    assert_ne!(base, 0);
    POOL_AT.store(base, Relaxed);
    crate::regions::mapped_pages_from(halves_share);
    let (kind, flags, protect) = crate::regions::POOL;
    crate::regions::reserved(base, 2 * HALF, kind, flags, protect, false);
    base
}

fn title_object(address: usize, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> IUnknown {
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIDE),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let mut raw = null();
    let made = resource::create_at_address(
        std::ptr::without_provenance::<u8>(8).cast(),
        address as u64,
        from_ref(&desc).cast(),
        LAYOUT_UNDEFINED,
        null(),
        &resource::PAGEABLE_IIDS[0],
        &mut raw,
    );
    assert_eq!(made, S_OK);
    unsafe { IUnknown::from_raw(raw.cast_mut().cast()) }
}

fn hosted(object: IUnknown) -> AliasTex {
    let copy = resource::host_copy(object.as_raw().cast()).expect("host copy");
    AliasTex(object, copy)
}

fn copy_in(host: &Host, list: &ID3D12GraphicsCommandList7, tex: &AliasTex, bytes: &[u8]) -> ID3D12Resource {
    let upload = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_UPLOAD,
        bytes.len() as u64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let mut at = null_mut();
    unsafe {
        upload.Map(0, None, Some(&mut at)).expect("map");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast(), bytes.len());
        upload.Unmap(0, None);
    }
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&tex.1.texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&upload) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: SIDE,
                    Height: SIDE,
                    Depth: 1,
                    RowPitch: SIDE * 4,
                },
            },
        },
    };
    unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    upload
}

fn on_host(host: &Host, what: impl FnOnce(&HostList)) {
    let list = host.new_list().unwrap();
    list.mark_work();
    what(&list);
    super::super::flush(&list);
    list.close();
    host.execute(&[&list]);
}

fn write(host: &Host, tex: &AliasTex, bytes: &[u8]) {
    let mut upload = None;
    on_host(host, |list| {
        title_barrier(list, tex.entry(NOTHING, COPY_INTO, DISCARD));
        super::super::flush(list);
        upload = Some(copy_in(host, list.list7(), tex, bytes));
        title_barrier(list, tex.entry(COPY_INTO, UAV_STATE, 0));
    });
}

struct Raw {
    queue: ID3D12CommandQueue,
    list: ID3D12GraphicsCommandList7,
    _allocator: ID3D12CommandAllocator,
}

impl Raw {
    fn new(host: &Host, kind: D3D12_COMMAND_LIST_TYPE) -> Self {
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() };
        unsafe {
            let queue = host.device.CreateCommandQueue(&desc).expect("queue");
            let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(kind).expect("allocator");
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, kind, &allocator, None).expect("list");
            assert_eq!(list.GetType(), kind);
            Self { queue, list: list.cast().unwrap(), _allocator: allocator }
        }
    }

    fn run(&self) {
        unsafe {
            self.list.Close().expect("close");
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
        }
    }

    fn barrier(&self, tex: &AliasTex, from: (u32, u32, u32), to: (u32, u32, u32), flags: u32) {
        let entry = tex.entry(from, to, flags);
        let group = Group { kind: GROUP_TEXTURE, count: 1, records: from_ref(&entry).cast() };
        static LISTS: AtomicU64 = AtomicU64::new(1 << 62);
        let mut read = Read::default();
        read.begin(LISTS.fetch_add(1, Relaxed), false);
        super::super::read(1, from_ref(&group).cast(), &mut read);
        if read.zeroed.is_empty() && read.copied.is_empty() {
            record(&self.list, &read.kept, &read.textures, true);
        } else {
            zero_on_compute(&self.list, &mut read, zero_texels(), &mut BatchScratch::new());
        }
        tex.1.stated(WHOLE, to.2, to.0);
    }
}

fn finish(host: &Host, queue: &ID3D12CommandQueue) {
    unsafe {
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        let event = CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("completion");
        let waited = WaitForSingleObject(event, 30_000);
        let _ = CloseHandle(event);
        assert_eq!(waited, WAIT_OBJECT_0);
        host.device.GetDeviceRemovedReason().expect("device removed");
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Queue {
    Direct,
    Compute,
}

fn take_into_use(host: &Host, queue: Queue, tex: &AliasTex, to: (u32, u32, u32), flags: u32) {
    match queue {
        Queue::Direct => on_host(host, |list| title_barrier(list, tex.entry(NOTHING, to, flags))),
        Queue::Compute => {
            let raw = Raw::new(host, D3D12_COMMAND_LIST_TYPE_COMPUTE);
            raw.barrier(tex, NOTHING, to, flags);
            raw.run();
            finish(host, &raw.queue);
        }
    }
}

fn counts() -> [u64; 6] {
    let d = &DISCARDS;
    [&d.zeroed_direct, &d.zeroed_compute, &d.preserved_own_pages, &d.owner_unknown, &d.depth_left, &d.format_refused]
        .map(|count| count.load(Relaxed))
}

#[derive(Clone, Copy, PartialEq)]
enum LastWriter {
    Itself,
    Sibling,
}

struct Row {
    name: &'static str,
    title: D3D12_RESOURCE_FLAGS,
    last: LastWriter,
    flags: u32,
    zero: bool,
    counted: [Option<usize>; 2],
}

const ROWS: [Row; 6] = [
    Row { name: "A sibling", title: TARGET, last: LastWriter::Sibling, flags: DISCARD, zero: true, counted: [Some(0), Some(1)] },
    Row { name: "A itself", title: TARGET, last: LastWriter::Itself, flags: DISCARD, zero: true, counted: [Some(0), Some(1)] },
    Row { name: "B", title: UAV_ONLY, last: LastWriter::Sibling, flags: DISCARD, zero: true, counted: [Some(0), Some(1)] },
    Row { name: "C", title: UAV_ONLY, last: LastWriter::Itself, flags: DISCARD, zero: false, counted: [Some(2), Some(2)] },
    Row { name: "F target", title: TARGET, last: LastWriter::Sibling, flags: 0, zero: false, counted: [None, None] },
    Row { name: "F storage", title: UAV_ONLY, last: LastWriter::Sibling, flags: 0, zero: false, counted: [None, None] },
];

#[test]
#[ignore = "requires D3D12 enhanced barriers and a compute queue"]
fn every_discard_class_leaves_the_texels_it_should_on_both_queues() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::every_discard_class_leaves_the_texels_it_should_on_both_queues"),
        None,
        &ENV,
        || {
            let host = host().expect("D3D12 host with enhanced barriers");
            static ERROR: AtomicI32 = AtomicI32::new(-1);
            let callback = Callback::listen(host, &ERROR);
            let base = shared_pool();
            let queues = [Queue::Direct, Queue::Compute];
            let cases: Vec<(usize, Queue, &Row)> =
                queues.iter().flat_map(|&q| ROWS.iter().map(move |row| (q, row))).enumerate().map(|(i, (q, row))| (i, q, row)).collect();
            let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
            let objects: Vec<[IUnknown; 2]> = cases
                .iter()
                .map(|&(i, _, row)| {
                    let at = base + i * STRIDE;
                    [title_object(at, rgba, row.title), title_object(at + HALF, rgba, UAV_ONLY)]
                })
                .collect();
            let depths = queues.map(|q| {
                let at = base + (cases.len() + q as usize) * STRIDE;
                title_object(at, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
            });
            let (mut texels, mut counted) = (Vec::new(), Vec::new());
            let mut check = |name: String, got: Vec<u8>, want: Vec<u8>, before: [u64; 6], class: Option<usize>| {
                if got != want {
                    let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    texels.push(format!("{name} ({wrong} of {} bytes)", want.len()));
                }
                let mut expected = before;
                class.into_iter().for_each(|class| expected[class] += 1);
                if counts() != expected {
                    counted.push(format!("{name}: {:?} not {expected:?}", counts()));
                }
            };
            for (&(i, queue, row), [subject, sibling]) in cases.iter().zip(objects) {
                let (subject, sibling) = (hosted(subject), hosted(sibling));
                assert!(subject.1.pooled() && sibling.1.pooled());
                let (own, other) = (sentinel(i as u32 + 1), sentinel(0x5500_0000 + i as u32));
                write(host, &subject, &own);
                let held = if row.last == LastWriter::Sibling {
                    write(host, &sibling, &other);
                    other
                } else {
                    own
                };
                let before = counts();
                take_into_use(host, queue, &subject, UAV_STATE, row.flags);
                let want = if row.zero { vec![0; held.len()] } else { held };
                let after = counts();
                let got = readback_bytes(host, &subject, UAV_STATE);
                assert_eq!(counts(), after, "the readback takes nothing into use");
                check(format!("{} {queue:?}", row.name), got, want, before, row.counted[queue as usize]);
            }
            for (queue, depth) in queues.into_iter().zip(depths) {
                let depth = hosted(depth);
                assert!(depth.1.pooled());
                clear_depth(host, &depth, 0.625);
                let before = counts();
                take_into_use(host, queue, &depth, SRV_STATE, DISCARD);
                let got = readback_bytes(host, &depth, SRV_STATE);
                let want = 0.625f32.to_le_bytes().repeat((SIDE * SIDE) as usize);
                check(format!("E {queue:?}"), got, want, before, Some(4));
            }
            for queue in queues {
                let alone = Box::leak(vec![0u8; 4 << 20].into_boxed_slice()).as_ptr() as usize;
                let own = hosted(title_object(alone.next_multiple_of(64 << 10), rgba, UAV_ONLY));
                assert!(!own.1.pooled());
                let bytes = sentinel(0x00aa_0000 + queue as u32);
                write(host, &own, &bytes);
                let before = counts();
                take_into_use(host, queue, &own, UAV_STATE, DISCARD);
                let got = readback_bytes(host, &own, UAV_STATE);
                check(format!("D {queue:?}"), got, bytes, before, None);
            }
            assert_eq!((texels, counted), (vec![], vec![]));
            callback.iter().for_each(Callback::assert_clean);
        },
    );
}

fn clear_depth(host: &Host, depth: &AliasTex, value: f32) {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() };
    let views: ID3D12DescriptorHeap = unsafe { host.device.CreateDescriptorHeap(&desc) }.expect("DSV heap");
    let view = unsafe { views.GetCPUDescriptorHandleForHeapStart() };
    unsafe { host.device.CreateDepthStencilView(&depth.1.texture, None, view) };
    on_host(host, |list| {
        title_barrier(list, depth.entry(NOTHING, DEPTH_INTO, DISCARD));
        super::super::flush(list);
        unsafe { list.list().ClearDepthStencilView(view, D3D12_CLEAR_FLAG_DEPTH, value, 0, None) };
    });
}

#[test]
#[ignore = "requires D3D12 enhanced barriers and a compute queue"]
fn a_member_first_used_on_compute_after_a_direct_write_of_its_sibling_reads_zero() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::a_member_first_used_on_compute_after_a_direct_write_of_its_sibling_reads_zero"),
        None,
        &ENV,
        || {
            let host = host().expect("D3D12 host with enhanced barriers");
            let base = shared_pool();
            let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
            let [first, second] = [base, base + HALF].map(|at| title_object(at, rgba, UAV_ONLY)).map(hosted);
            write(host, &second, &sentinel(7));
            let direct = Raw::new(host, D3D12_COMMAND_LIST_TYPE_DIRECT);
            let compute = Raw::new(host, D3D12_COMMAND_LIST_TYPE_COMPUTE);
            let written: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("fence");
            unsafe { compute.queue.Wait(&written, 1) }.expect("wait");
            direct.barrier(&first, NOTHING, COPY_INTO, DISCARD);
            let _upload = copy_in(host, &direct.list, &first, &sentinel(9));
            direct.barrier(&first, COPY_INTO, UAV_STATE, 0);
            direct.run();
            let before = counts();
            compute.barrier(&second, NOTHING, UAV_STATE, DISCARD);
            compute.run();
            unsafe { direct.queue.Signal(&written, 1) }.expect("signal");
            finish(host, &compute.queue);
            let mut expected = before;
            expected[1] += 1;
            assert_eq!(counts(), expected);
            let got = readback_bytes(host, &second, UAV_STATE);
            assert!(got.iter().all(|&byte| byte == 0));
        },
    );
}
