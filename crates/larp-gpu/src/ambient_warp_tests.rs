//! The passes of the light estimate run on Windows' software device (WARP), so on any Windows
//! machine, over a made-up room: what they leave in the title's image, read back.
//!
//! This shows the passes do what they say with the root constants, tables and order the title's
//! frames get. It says nothing of the title's own programs, whose files are not here.

use super::*;
use std::mem::ManuallyDrop;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

const W: u32 = 160;
const H: u32 = 88;

/// A light of [`SOURCE`]'s `pack` (R9G9B9E5) as numbers.
fn unpack(v: u32) -> [f32; 3] {
    let scale = ((v >> 27) as f32 - 24.0).exp2();
    [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|m| m as f32 * scale)
}

fn pack(c: f32) -> u32 {
    if c <= 0.0 {
        return 0;
    }
    let e = (c.log2().floor() as i32 + 16).clamp(0, 31);
    let m = ((c * ((24 - e) as f32).exp2() + 0.5) as u32).min(511);
    m | (m << 9) | (m << 18) | ((e as u32) << 27)
}

/// `c` of 0 or a power of two as R11G11B10_FLOAT, in all channels.
fn small_float(c: f32) -> u32 {
    if c <= 0.0 {
        return 0;
    }
    let e = (c.log2() as i32 + 15) as u32;
    (e << 6) | (e << 17) | (e << 27)
}

/// A texel of R11G11B10_FLOAT as numbers.
fn unpack_small(v: u32) -> [f32; 3] {
    let float = |v: u32, mantissa: u32| {
        let (e, m) = ((v >> mantissa) & 31, (v & ((1 << mantissa) - 1)) as f32 / (1 << mantissa) as f32);
        if e == 0 { m * (-14f32).exp2() } else { (1.0 + m) * (e as f32 - 15.0).exp2() }
    };
    [float(v & 2047, 6), float((v >> 11) & 2047, 6), float(v >> 22, 5)]
}

/// What follows the title's reflections' miss program.
#[derive(Clone, Copy, PartialEq)]
enum Reflections {
    /// What glass gets without a setting ([`GLASS`], the image alone).
    Glass,
    /// `LARP_AMBIENT_SPECULAR` where the picture's depth is there.
    Directional(Specular),
}

struct Bench {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, bytes: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if kind == D3D12_HEAP_TYPE_DEFAULT { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain creation, an out pointer of ours.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.expect("a buffer");
    out.expect("a buffer")
}

fn texture(device: &ID3D12Device, format: DXGI_FORMAT, written: bool) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(W),
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: if written { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: as above.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut out) }
        .expect("a texture");
    out.expect("a texture")
}

fn move_to(l: &ID3D12GraphicsCommandList, r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(r.clone())),
                Subresource: 0,
                StateBefore: from,
                StateAfter: to,
            }),
        },
        ..Default::default()
    };
    // SAFETY: an open list; the union holds the transition just put there, dropped once.
    unsafe {
        l.ResourceBarrier(std::slice::from_ref(&barrier));
        let transition: &mut D3D12_RESOURCE_TRANSITION_BARRIER = &mut barrier.Anonymous.Transition;
        ManuallyDrop::drop(&mut transition.pResource);
    }
}

fn all_written(l: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }),
        },
        ..Default::default()
    };
    // SAFETY: an open list; the barrier holds no resource.
    unsafe { l.ResourceBarrier(&[barrier]) };
}

const ROW: u32 = W * 4; // 640, copies want 256: see `PITCH`
const PITCH: u32 = ROW.next_multiple_of(256);

fn copy(l: &ID3D12GraphicsCommandList, t: &ID3D12Resource, b: &ID3D12Resource, format: DXGI_FORMAT, up: bool) {
    let mut image = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(t.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let mut bytes = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(b.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: W, Height: H, Depth: 1, RowPitch: PITCH },
            },
        },
    };
    // SAFETY: an open list, resources of these sizes; each location's reference dropped once.
    unsafe {
        if up {
            l.CopyTextureRegion(&image, 0, 0, 0, &bytes, None);
        } else {
            l.CopyTextureRegion(&bytes, 0, 0, 0, &image, None);
        }
        ManuallyDrop::drop(&mut image.pResource);
        ManuallyDrop::drop(&mut bytes.pResource);
    }
}

impl Bench {
    fn new() -> Self {
        // SAFETY: plain creations, out pointers of ours.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("DXGI");
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("Windows' software device");
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut device).expect("a software D3D12 device");
            let device = device.expect("a software D3D12 device");
            let queue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("a queue");
            Self { device, queue }
        }
    }

    /// The title's light after the stand-in, `[x + y * W]`: the light its surfaces send out is
    /// `radiance` (0 or powers of two), what its own program left is `light`, and every point is
    /// `far(x, y)` metres away.
    fn room(&self, radiance: impl Fn(u32, u32) -> f32, light: f32, far: impl Fn(u32, u32) -> f32) -> Vec<[f32; 3]> {
        self.frame(radiance, light, far, |_, _| 0.0, None).0
    }

    /// The reflections' image after the stand-in in a room whose surfaces, 4 m away, all send out
    /// `radiance`, where the title's program left `mirrored` (0 or powers of two).
    fn mirrored(&self, radiance: f32, mirrored: impl Fn(u32, u32) -> f32, by: Reflections) -> Vec<[f32; 3]> {
        self.frame(|_, _| radiance, 0.0, |_, _| 4.0, mirrored, Some(by)).1
    }

    /// The two images of [`Self::room`] and [`Self::mirrored`].
    fn frame(
        &self,
        radiance: impl Fn(u32, u32) -> f32,
        light: f32,
        far: impl Fn(u32, u32) -> f32,
        mirrored: impl Fn(u32, u32) -> f32,
        by: Option<Reflections>,
    ) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let device = &self.device;
        // As on the title's device: committed buffers, which start at zero.
        let pass = make(device, |bytes| {
            Some(buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON))
        })
        .expect("the passes");
        let size = u64::from(PITCH) * u64::from(H);
        let upload = |texel: &dyn Fn(u32, u32) -> u32| {
            let b = buffer(device, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut at = std::ptr::null_mut();
            // SAFETY: a mapped upload buffer of `size` bytes, written inside it.
            unsafe {
                b.Map(0, None, Some(&mut at)).expect("map");
                for y in 0..H {
                    for x in 0..W {
                        at.cast::<u8>().add((y * PITCH + x * 4) as usize).cast::<u32>().write(texel(x, y));
                    }
                }
                b.Unmap(0, None);
            }
            b
        };
        let sent = texture(device, DXGI_FORMAT_R11G11B10_FLOAT, true);
        let sent_from = upload(&|x, y| small_float(radiance(x, y)));
        let image = texture(device, DXGI_FORMAT_R32_UINT, true);
        let image_from = upload(&|_, _| pack(light));
        let depth = texture(device, DXGI_FORMAT_R32_FLOAT, false);
        // (The title's depth: the near plane's 0.1 m over the distance.)
        let depth_from = upload(&|x, y| (0.1 / far(x, y)).to_bits());
        let glass = texture(device, DXGI_FORMAT_R11G11B10_FLOAT, true);
        let glass_from = upload(&|x, y| small_float(mirrored(x, y)));
        let back = buffer(device, D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST);
        let glass_back = buffer(device, D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST);

        // SAFETY: descriptors of live textures in a heap of four; one list, run and waited for
        // before anything it uses is dropped.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("a view heap");
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + (i * step) as usize };
            let gpu = |i: u32| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(i * step) };
            device.CreateShaderResourceView(&depth, None, cpu(0));
            device.CreateUnorderedAccessView(&sent, None, None, cpu(1));
            device.CreateUnorderedAccessView(&image, None, None, cpu(2));
            device.CreateUnorderedAccessView(&glass, None, None, cpu(3));

            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let l: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
            copy(&l, &sent, &sent_from, DXGI_FORMAT_R11G11B10_FLOAT, true);
            copy(&l, &image, &image_from, DXGI_FORMAT_R32_UINT, true);
            copy(&l, &depth, &depth_from, DXGI_FORMAT_R32_FLOAT, true);
            copy(&l, &glass, &glass_from, DXGI_FORMAT_R11G11B10_FLOAT, true);
            move_to(&l, &glass, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            move_to(&l, &sent, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            move_to(&l, &image, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            move_to(&l, &depth, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            l.SetDescriptorHeaps(&[Some(heap.clone())]);
            let level = match set() {
                Set::Estimate(level) => level,
                _ => panic!("the estimate is on by default"),
            };
            // As in a frame: the light surfaces send out is kept, then the resolve is followed.
            // (The depth of a role that reads none is the image's view: `draw/lighting.rs`; a
            // software device is given a real one, which is never read.)
            for (role, image) in [(Role::Radiance, gpu(1)), (Role::Resolve, gpu(2))] {
                let views = Views { image, depth: gpu(0), size: [W, H], slices: 1, depth_size: [W, H] };
                record(&l, &pass, role, &views, &words(role, &views, level, 0.0), 0.0, || all_written(&l));
            }
            let views = Views { image: gpu(3), depth: gpu(0), size: [W, H], slices: 1, depth_size: [W, H] };
            match by {
                Some(Reflections::Glass) => {
                    record_bound(&l, &pass, pass.bound.as_ref().expect("the pass"), &views, GLASS, || all_written(&l));
                }
                Some(Reflections::Directional(Specular { share, sky })) => {
                    record(&l, &pass, Role::Miss, &views, &words(Role::Miss, &views, share, sky), sky, || all_written(&l));
                }
                None => {}
            }
            move_to(&l, &image, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            copy(&l, &image, &back, DXGI_FORMAT_R32_UINT, false);
            move_to(&l, &glass, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            copy(&l, &glass, &glass_back, DXGI_FORMAT_R11G11B10_FLOAT, false);
            l.Close().expect("the list closes");
            self.queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast::<ID3D12CommandList>(&l).expect("a list"))]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            self.queue.Signal(&fence, 1).expect("signal");
            let event: HANDLE = CreateEventW(None, false, false, None).expect("an event");
            fence.SetEventOnCompletion(1, event).expect("wait");
            WaitForSingleObject(event, INFINITE);
            let _ = CloseHandle(event);
            device.GetDeviceRemovedReason().expect("the device is still there");

            let read = |back: &ID3D12Resource, unpack: fn(u32) -> [f32; 3]| {
                let mut at = std::ptr::null_mut();
                back.Map(0, None, Some(&mut at)).expect("map");
                let out = (0..H * W)
                    .map(|i| unpack(at.cast::<u8>().add((i / W * PITCH + i % W * 4) as usize).cast::<u32>().read()))
                    .collect();
                back.Unmap(0, None);
                out
            };
            (read(&back, unpack), read(&glass_back, unpack_small))
        }
    }
}

fn mean(light: &[[f32; 3]], keep: impl Fn(u32) -> bool) -> f32 {
    let kept: Vec<f32> = light.iter().enumerate().filter(|(i, _)| keep(*i as u32 % W)).map(|(_, c)| c[1]).collect();
    kept.iter().sum::<f32>() / kept.len() as f32
}

fn darkest(light: &[[f32; 3]]) -> f32 {
    light.iter().flatten().copied().fold(f32::MAX, f32::min)
}

fn brightest(light: &[[f32; 3]]) -> f32 {
    light.iter().flatten().copied().fold(0.0, f32::max)
}

#[test]
fn packed_light_comes_back() {
    for c in [0.0, 0.03, 0.5, 1.0, 100.0] {
        let back = unpack(pack(c))[1];
        assert!((back - c).abs() <= c * 0.01, "{c} came back as {back}");
    }
}

/// The user's fault: a room whose own indirect light is black, because no ray finds anything.
#[test]
fn a_black_room_with_a_lamp_in_it_is_lit() {
    let bench = Bench::new();
    // A flat wall 4 m away, its left quarter lit.
    let light = bench.room(|x, _| if x < W / 4 { 1.0 } else { 0.0 }, 0.0, |_, _| 4.0);
    let (near, away) = (mean(&light, |x| x < W / 4), mean(&light, |x| x > W * 3 / 4));
    eprintln!("a lamp's room: darkest {}, by the lamp {near}, across the room {away}", darkest(&light));
    assert!(darkest(&light) >= 0.029, "no point is left black: {}", darkest(&light));
    assert!(near > away * 1.5, "it is brighter by the lamp: {near}, {away}");
    assert!(brightest(&light) <= 2.5, "and no brighter than a lamp makes it: {}", brightest(&light));
}

/// With nothing to light it, a room gets the floor and no more.
#[test]
fn a_room_with_no_light_at_all_gets_the_floor() {
    let light = Bench::new().room(|_, _| 0.0, 0.0, |_, _| 4.0);
    eprintln!("no light at all: {} to {}", darkest(&light), brightest(&light));
    assert!((0.029..=0.031).contains(&darkest(&light)), "{}", darkest(&light));
    assert!((0.029..=0.031).contains(&brightest(&light)), "{}", brightest(&light));
}

/// The sky's light the title leaves indoors when its rays miss is held to a multiple of what the
/// room's surfaces send out.
#[test]
fn the_skys_light_does_not_flood_a_dim_room() {
    let light = Bench::new().room(|_, _| 0.125, 64.0, |_, _| 4.0);
    let most = 4.0 * 0.125 * 0.8;
    eprintln!("a dim room with the sky's light in it: {} to {}", darkest(&light), brightest(&light));
    assert!(brightest(&light) <= most * 1.35, "{} of {most}", brightest(&light));
    assert!(darkest(&light) >= 0.029);
}

#[test]
fn a_reflection_comes_back() {
    for c in [0.0, 0.03125, 0.125, 1.0, 64.0] {
        assert_eq!(unpack_small(small_float(c)), [c; 3], "{c}");
    }
}

/// The user's fault: spectacles and other glass were white. Without rays the title mirrors the open
/// sky in them, in a dim room too: it is held to the light around, and nothing else is made brighter.
#[test]
fn glass_in_a_dim_room_does_not_mirror_the_sky() {
    let bench = Bench::new();
    let (room, sky, faint) = (0.125, 64.0, 0.03125);
    // The sky on the left, a faint reflection in the middle, none on the right.
    let mirrored = |x: u32, _| if x < 56 { sky } else if x < 112 { faint } else { 0.0 };
    let asked = Reflections::Directional(Specular { share: 1.0, sky: 1.0 });
    for (name, by, most) in [("by default", Reflections::Glass, room), ("LARP_AMBIENT_SPECULAR=1,1", asked, 3.0 * room)] {
        let left = bench.mirrored(room, mirrored, by);
        let part = |from: u32, to: u32| -> Vec<[f32; 3]> {
            left.iter().enumerate().filter(|(i, _)| (from..to).contains(&(*i as u32 % W))).map(|(_, c)| *c).collect()
        };
        let (sky_left, faint_left, none) = (part(0, 56), part(56, 112), part(112, W));
        eprintln!(
            "glass, {name}: the sky's {sky} is {} to {}, {faint} is {} to {}",
            darkest(&sky_left), brightest(&sky_left), darkest(&faint_left), brightest(&faint_left)
        );
        assert!(brightest(&sky_left) <= most * 1.05, "{name}: {} in a room of {room}", brightest(&sky_left));
        assert!(darkest(&sky_left) > 0.0, "{name}: it still reflects something");
        assert!(brightest(&faint_left) <= faint && darkest(&faint_left) >= faint * 0.95, "{name}: a reflection dimmer than the room stays");
        assert_eq!(brightest(&none), 0.0, "{name}: and none is made up");
    }
}

/// By day the light around is as bright as the reflection: it stays what it was.
#[test]
fn glass_in_daylight_keeps_its_reflection() {
    let left = Bench::new().mirrored(4.0, |_, _| 2.0, Reflections::Glass);
    assert!(darkest(&left) >= 1.95 && brightest(&left) <= 2.0, "{} to {}", darkest(&left), brightest(&left));
}
