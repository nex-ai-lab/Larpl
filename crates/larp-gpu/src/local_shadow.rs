//! Isolates sporadic auxiliary full-clears and draws that reuse a live
//! 1024x1024 D16 local shadow map after the scene's depth pass, giving the
//! auxiliary list a private write-only scratch depth texture so the main
//! shadow map stays intact for lighting SRV reads.
//!
//! Ported from skuza-oss/vodka #3392 / vodka-legacy `aaa04468` (GPL-3.0-or-later).
mod history {
    //! Track a recurring main-view local-shadow depth target without retaining game resources.
    #[derive(Default)]
    pub(super) struct History {
        key: (usize, usize),
        last: u64,
        streak: u32,
    }

    impl History {
        pub(super) fn observe(&mut self, key: (usize, usize), frame: u64) {
            if self.key == key && self.last == frame {
                return;
            }
            let consecutive = self.key == key && self.last.checked_add(1) == Some(frame);
            self.streak = if consecutive {
                self.streak.saturating_add(1)
            } else {
                1
            };
            self.key = key;
            self.last = frame;
        }

        pub(super) fn matches(&self, key: (usize, usize), frame: u64) -> bool {
            self.streak >= 2
                && key == self.key
                && frame.checked_sub(self.last).is_some_and(|age| age <= 3)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::History;
        const MAP: (usize, usize) = (1, 2);

        #[test]
        fn requires_two_distinct_consecutive_frames() {
            let mut h = History::default();
            h.observe(MAP, 20);
            h.observe(MAP, 20);
            assert!(!h.matches(MAP, 21));
            h.observe(MAP, 22);
            assert!(!h.matches(MAP, 22));
            h.observe(MAP, 23);
            assert!(h.matches(MAP, 23));
            assert!(h.matches(MAP, 26));
            assert!(!h.matches(MAP, 27));
            assert!(!h.matches(MAP, 22));
        }

        #[test]
        fn a_recycled_address_must_requalify() {
            let mut h = History::default();
            h.observe(MAP, 1);
            h.observe(MAP, 2);
            assert!(!h.matches((1, 3), 2));
            assert!(!h.matches((3, 2), 2));
            h.observe((1, 3), 3);
            assert!(!h.matches((1, 3), 4));
            assert!(!h.matches(MAP, 4));
        }
    }
}

use crate::host::HostList;
use history::History;

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

fn parse_enabled(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no" | "none"
        )
    })
}

const EMPTY: u8 = 0;
const SKIN: u8 = 1;
const PAIR: u8 = 2;
const OTHER: u8 = 3;
const PRIVATE: u8 = 4;

/// Frames in a row that asked for a diversion. The extra clear comes for a frame or two;
/// one that comes every frame is the map's own and is left alone.
#[derive(Default)]
struct Run {
    last: u64,
    frames: u32,
}

impl Run {
    const LIMIT: u32 = 4;

    /// Whether `frame` may still be diverted. Frame numbers may skip by up to 3.
    fn allows(&mut self, frame: u64) -> bool {
        if frame > self.last {
            self.frames = if frame - self.last <= 3 {
                self.frames.saturating_add(1)
            } else {
                1
            };
            self.last = frame;
        }
        self.frames <= Self::LIMIT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_on_and_honors_disable_values() {
        assert!(parse_enabled(None));
        for on in ["1", "on", "true", "yes", ""] {
            assert!(parse_enabled(Some(on)), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "OFF", "false", "no", "none"] {
            assert!(!parse_enabled(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn a_clear_in_every_frame_is_left_alone_and_a_rare_one_is_not() {
        let mut r = Run::default();
        let asked: Vec<bool> = [100, 101, 101, 103, 104, 105, 108, 109]
            .map(|f| r.allows(f))
            .into();
        assert_eq!(asked, [true, true, true, true, true, false, false, false]);
        assert!(r.allows(113) && r.allows(114));
    }
}

/// A private CPU descriptor survives subsequent writes to Host::dsv's transient
/// thread slot. Both the heap and the depth texture are leased until list reset.
struct Scratch {
    _texture: ID3D12Resource,
    _heap: ID3D12DescriptorHeap,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
}

impl Scratch {
    fn make(device: &ID3D12Device) -> windows::core::Result<Self> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: a single-slice private depth texture and matching typed view.
        // It stays in DEPTH_WRITE and is never exposed to a title descriptor.
        unsafe {
            device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                None,
                &mut texture,
            )?;
            let texture = texture.ok_or_else(windows::core::Error::empty)?;
            let heap: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    NumDescriptors: 1,
                    ..Default::default()
                })?;
            let handle = heap.GetCPUDescriptorHandleForHeapStart();
            let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D16_UNORM,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            device.CreateDepthStencilView(&texture, Some(&view), handle);
            Ok(Self {
                _texture: texture,
                _heap: heap,
                handle,
            })
        }
    }
}

#[derive(Default)]
struct PoolState {
    history: History,
    run: Run,
    idle: Vec<Scratch>,
}

pub(crate) struct Pool {
    enabled: bool,
    state: Mutex<PoolState>,
}

impl Pool {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            enabled: parse_enabled(std::env::var("LARP_LOCAL_SHADOW_ISOLATION").ok().as_deref()),
            state: Mutex::default(),
        })
    }
}

fn eligible(desc: &D3D12_RESOURCE_DESC, view: &D3D12_DEPTH_STENCIL_VIEW_DESC) -> bool {
    matches!(
        view.ViewDimension,
        D3D12_DSV_DIMENSION_TEXTURE2D | D3D12_DSV_DIMENSION_TEXTURE2DARRAY
    ) && view.Flags.0 == 0
        && view.Format == DXGI_FORMAT_D16_UNORM
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Width == 1024
        && desc.Height == 1024
        && desc.Format == DXGI_FORMAT_R16_TYPELESS
        && desc.MipLevels == 1
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
}

// Each list has one recorder. Submission and reset are externally synchronized.
// Draws read only inline state. Only clear setup and retirement touch the lease.
pub(crate) struct OnList {
    pool: Arc<Pool>,
    phase: AtomicU8,
    resource: AtomicUsize,
    native: AtomicUsize,
    handle: AtomicUsize,
    lease: Mutex<Option<Scratch>>,
}

impl OnList {
    pub(crate) fn new(pool: &Arc<Pool>) -> Self {
        Self {
            pool: Arc::clone(pool),
            phase: AtomicU8::new(if pool.enabled { EMPTY } else { OTHER }),
            resource: AtomicUsize::default(),
            native: AtomicUsize::default(),
            handle: AtomicUsize::default(),
            lease: Mutex::default(),
        }
    }

    pub(crate) fn reset(&self) {
        if self
            .phase
            .swap(if self.pool.enabled { EMPTY } else { OTHER }, Relaxed)
            == PRIVATE
        {
            let scratch = self.lease.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(scratch) = scratch {
                let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
                // Retain at most four idle maps (8 MiB) for overlapping recordings.
                if state.idle.len() < 4 {
                    state.idle.push(scratch);
                }
            }
        }
    }

    fn key(&self) -> (usize, usize) {
        (self.resource.load(Relaxed), self.native.load(Relaxed))
    }

    fn private(&self, key: (usize, usize)) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (self.key() == key).then(|| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.handle.load(Relaxed),
        })
    }

    #[inline]
    pub(crate) fn drawn<'a>(
        &self,
        key: (usize, usize),
        stages: impl FnOnce() -> Option<(&'a str, &'a str)>,
    ) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let phase = self.phase.load(Relaxed);
        match phase {
            OTHER => return None,
            PRIVATE => return self.private(key),
            EMPTY => {
                if stages() == Some(("f0c7efd2aceb2aaa", "7d85c9cab3c80721")) {
                    self.resource.store(key.0, Relaxed);
                    self.native.store(key.1, Relaxed);
                    self.phase.store(SKIN, Relaxed);
                } else {
                    self.phase.store(OTHER, Relaxed);
                }
            }
            _ if self.key() != key => self.phase.store(OTHER, Relaxed),
            SKIN if stages() == Some(("75dd8eca48991f6f", "66a58953109df25c")) => {
                self.phase.store(PAIR, Relaxed)
            }
            _ => {}
        }
        None
    }

    // Publish only completed pairs, in queue submission order.
    pub(crate) fn submitted(&self) {
        if self.phase.load(Relaxed) == PAIR {
            self.pool
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .history
                .observe(self.key(), crate::queue::presented() + 1);
        }
    }

    pub(crate) fn clear(
        &self,
        list: &HostList,
        device: &ID3D12Device,
        resource: usize,
        texture: &ID3D12Resource,
        view: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
        full: bool,
    ) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let key = (resource, texture.as_raw() as usize);
        match self.phase.load(Relaxed) {
            OTHER => return None,
            PRIVATE => return self.private(key),
            EMPTY => self.phase.store(OTHER, Relaxed),
            _ => {
                self.phase.store(OTHER, Relaxed);
                return None;
            }
        }
        let view = view?;
        // SAFETY: the open list and clear target are live throughout recording.
        if !full
            || view.Format != DXGI_FORMAT_D16_UNORM
            || unsafe { list.raw_list().GetType() } != D3D12_COMMAND_LIST_TYPE_DIRECT
            || !eligible(&unsafe { texture.GetDesc() }, view)
        {
            return None;
        }
        let frame = crate::queue::presented() + 1;
        let idle = {
            let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.history.matches(key, frame) || !state.run.allows(frame) {
                return None;
            }
            state.idle.pop()
        };
        let scratch = match idle {
            Some(s) => s,
            None => Scratch::make(device).map_err(|error| {
                tracing::warn!(%error, "local shadow scratch unavailable, keeping original target");
            }).ok()?,
        };
        let handle = scratch.handle;
        *self.lease.lock().unwrap_or_else(|e| e.into_inner()) = Some(scratch);
        self.resource.store(resource, Relaxed);
        self.native.store(key.1, Relaxed);
        self.handle.store(handle.ptr, Relaxed);
        self.phase.store(PRIVATE, Relaxed);
        Some(handle)
    }
}

#[cfg(test)]
mod recording_tests {
    use super::*;

    fn pool() -> Arc<Pool> {
        Arc::new(Pool {
            enabled: true,
            state: Mutex::default(),
        })
    }

    #[test]
    fn only_ordered_stages_on_the_same_native_depth_qualify() {
        let pool = pool();
        let list = OnList::new(&pool);
        let skin = Some(("f0c7efd2aceb2aaa", "7d85c9cab3c80721"));
        let linear = Some(("75dd8eca48991f6f", "66a58953109df25c"));
        let key = (1, 2);
        list.drawn(key, || linear);
        list.drawn(key, || skin);
        assert_eq!(list.phase.load(Relaxed), OTHER);
        list.reset();
        list.drawn(key, || skin);
        list.drawn((1, 3), || linear);
        assert_eq!(list.phase.load(Relaxed), OTHER);
        list.reset();
        list.drawn(key, || skin);
        list.drawn(key, || linear);
        assert_eq!(list.phase.load(Relaxed), PAIR);
        list.drawn((3, 2), || linear);
        assert_eq!(list.phase.load(Relaxed), OTHER);
    }

    #[test]
    fn scratch_is_private_until_retirement_then_reusable() {
        let host = crate::host::host().expect("a host D3D12 device");
        let list = host.new_list().unwrap();
        let pool = pool();
        let state = OnList::new(&pool);
        let other = OnList::new(&pool);
        let main = Scratch::make(&host.device).unwrap();
        let key = (1, main._texture.as_raw() as usize);
        let frame = crate::queue::presented() + 1;
        {
            let mut p = pool.state.lock().unwrap();
            p.history.observe(key, frame - 1);
            p.history.observe(key, frame);
        }
        let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D16_UNORM,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let divert = |s: &OnList, full| {
            s.clear(
                &list,
                &host.device,
                key.0,
                &main._texture,
                Some(&view),
                full,
            )
        };
        assert!(divert(&state, false).is_none());
        assert!(divert(&state, true).is_none());
        state.reset();
        let a = divert(&state, true).unwrap();
        assert_ne!(a.ptr, main.handle.ptr);
        assert_eq!(divert(&state, false).unwrap().ptr, a.ptr);
        assert_ne!(divert(&other, true).unwrap().ptr, a.ptr);
        // Overwrite the thread's transient slot. A draw still gets the list-owned DSV.
        let transient = host.dsv(&main._texture, Some(&view)).unwrap();
        assert_ne!(transient.ptr, a.ptr);
        assert_eq!(state.drawn(key, || None).unwrap().ptr, a.ptr);
        assert!(state.drawn((1, 3), || None).is_none());
        state.reset();
        assert_eq!(divert(&state, true).unwrap().ptr, a.ptr);
        list.close();
    }
}
