use windows::Win32::Foundation::{CloseHandle, E_FAIL, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, Result, s};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterKind {
    Hardware,
    Warp,
}

pub struct Gpu {
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    pub fence: ID3D12Fence,
    next_fence: u64,
    pub adapter: String,
    pub info: Option<ID3D12InfoQueue>,
    pub debug_route: Option<&'static str>,
    event: HANDLE,
}

pub const AGILITY_SDK_VERSION: u32 = 620;

enum DebugRoute {
    AgilityFactory(ID3D12DeviceFactory),
    System,
}

impl DebugRoute {
    fn name(&self) -> &'static str {
        match self {
            DebugRoute::AgilityFactory(_) => "agility-device-factory",
            DebugRoute::System => "system",
        }
    }
}

unsafe fn agility_debug_factory() -> Result<ID3D12DeviceFactory> {
    unsafe {
        let mut config: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config)?;
        let config = config.ok_or_else(windows::core::Error::empty)?;
        let factory: ID3D12DeviceFactory =
            config.CreateDeviceFactory(AGILITY_SDK_VERSION, s!(".\\D3D12\\"))?;
        let debug: ID3D12Debug = factory.GetConfigurationInterface(&CLSID_D3D12Debug)?;
        debug.EnableDebugLayer();
        Ok(factory)
    }
}

unsafe fn enable_debug_layer() -> Result<DebugRoute> {
    unsafe {
        match agility_debug_factory() {
            Ok(f) => Ok(DebugRoute::AgilityFactory(f)),
            Err(agility) => {
                let mut dbg: Option<ID3D12Debug> = None;
                D3D12GetDebugInterface(&mut dbg).map_err(|system| {
                    windows::core::Error::new(
                        system.code(),
                        format!(
                            "debug layer unavailable: agility factory {agility}; system {system}"
                        ),
                    )
                })?;
                dbg.ok_or_else(windows::core::Error::empty)?
                    .EnableDebugLayer();
                Ok(DebugRoute::System)
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DebugReport {
    pub errors: u32,
    pub warnings: u32,
    pub messages: Vec<String>,
}

impl Gpu {
    pub fn new(kind: AdapterKind, debug_layer: bool) -> Result<Self> {
        unsafe {
            let debug = if debug_layer {
                Some(enable_debug_layer()?)
            } else {
                None
            };
            let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let adapter: IDXGIAdapter1 = match kind {
                AdapterKind::Hardware => {
                    factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)?
                }
                AdapterKind::Warp => factory.EnumWarpAdapter()?,
            };
            let desc = adapter.GetDesc1()?;
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len]);
            let mut device: Option<ID3D12Device> = None;
            match &debug {
                Some(DebugRoute::AgilityFactory(f)) => {
                    f.CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?
                }
                _ => D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?,
            }
            let device = device.ok_or_else(windows::core::Error::empty)?;
            let info = if debug_layer {
                Some(device.cast::<ID3D12InfoQueue>()?)
            } else {
                None
            };
            if let Some(q) = &info {
                q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, false)?;
                q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, false)?;
                q.SetMessageCountLimit(4096)?;
            }
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            let debug_route = debug.map(|d| d.name());
            Ok(Self {
                device,
                queue,
                fence,
                next_fence: 1,
                adapter: name,
                info,
                debug_route,
                event,
            })
        }
    }

    /// Borrow the host direct queue with a dedicated monotonic fence.
    pub fn from_queue(queue: ID3D12CommandQueue) -> Result<Self> {
        unsafe {
            if queue.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
                return Err(E_FAIL.into());
            }
            let mut device: Option<ID3D12Device> = None;
            queue.GetDevice(&mut device)?;
            let device = device.ok_or_else(windows::core::Error::empty)?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Self {
                device,
                queue,
                fence,
                next_fence: 1,
                adapter: "Host".into(),
                info: None,
                debug_route: None,
                event: CreateEventW(None, false, false, None)?,
            })
        }
    }
    pub fn execute(&mut self, list: &ID3D12GraphicsCommandList) -> Result<u64> {
        let value = self.next_fence;
        unsafe {
            self.queue
                .ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
            // Execution is irrevocable. Keep the caller's staging and slots alive
            // until we can return a real fence or the device has been removed.
            crate::ring::signal_after_execute(
                || self.queue.Signal(&self.fence, value).is_ok(),
                || self.device.GetDeviceRemovedReason(),
                || {
                    // Retire any queued work before staging resources unwind.
                    if let Ok(device) = self.device.cast::<ID3D12Device5>() {
                        device.RemoveDevice();
                    }
                    DXGI_ERROR_DEVICE_REMOVED.into()
                },
            )?;
        }
        self.next_fence += 1;
        Ok(value)
    }

    fn removed(&self) -> windows::core::Error {
        match unsafe { self.device.GetDeviceRemovedReason() } {
            Err(e) => e,
            Ok(()) => windows::core::Error::new(E_FAIL, "fence reported device removal"),
        }
    }

    pub fn completed(&self) -> Result<u64> {
        let v = unsafe { self.fence.GetCompletedValue() };
        if v == u64::MAX {
            return Err(self.removed());
        }
        Ok(v)
    }

    pub fn wait(&self, value: u64) -> Result<()> {
        if self.completed()? < value {
            unsafe {
                if self.fence.SetEventOnCompletion(value, self.event).is_err() {
                    while self.completed()? < value {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    return self.device.GetDeviceRemovedReason();
                }
                let w = WaitForSingleObject(self.event, INFINITE);
                if w != WAIT_OBJECT_0 {
                    while self.completed()? < value {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
            }
            if self.completed()? < value {
                return Err(windows::core::Error::new(
                    E_FAIL,
                    "fence event fired before the fence reached its value",
                ));
            }
        }
        unsafe { self.device.GetDeviceRemovedReason() }
    }

    pub fn idle(&mut self) -> Result<()> {
        let value = self.next_fence;
        unsafe { self.queue.Signal(&self.fence, value)? };
        self.next_fence += 1;
        self.wait(value)
    }

    pub fn timestamp_frequency(&self) -> Result<u64> {
        unsafe { self.queue.GetTimestampFrequency() }
    }

    pub fn debug_report(&self) -> DebugReport {
        let mut r = DebugReport::default();
        let Some(q) = &self.info else { return r };
        unsafe {
            for i in 0..q.GetNumStoredMessages() {
                let mut len = 0usize;
                if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if q.GetMessage(i, Some(msg), &mut len).is_err() {
                    continue;
                }
                let m = &*msg;
                let text = if m.pDescription.is_null() {
                    String::new()
                } else {
                    std::ffi::CStr::from_ptr(m.pDescription.cast())
                        .to_string_lossy()
                        .into_owned()
                };
                let sev = m.Severity;
                if sev == D3D12_MESSAGE_SEVERITY_ERROR || sev == D3D12_MESSAGE_SEVERITY_CORRUPTION {
                    r.errors += 1;
                } else if sev == D3D12_MESSAGE_SEVERITY_WARNING {
                    r.warnings += 1;
                } else {
                    continue;
                }
                r.messages.push(format!("{:?} {}: {}", sev, m.ID.0, text));
            }
        }
        r
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.idle();
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}
