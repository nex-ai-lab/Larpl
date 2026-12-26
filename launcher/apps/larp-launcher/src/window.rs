//! HWND and swap chain ownership ends before crossing the Play boundary.
use crate::gui::{Action, AppState, CloseGate, Cursor, Input};
use anyhow::{Context, Result, ensure};
use larp_launcher::{self as core, discover, updater::relaunch_launcher};
use larp_ui::{
    primitives::{OutputSpec, SLOT_MIDDLE},
    raster::Image,
    resolve::OutputMode,
};
use larp_ui_d3d12::{
    device::{AdapterKind, Gpu},
    renderer::{Background, ExternalTarget, OneShot, UiRenderer},
};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::*,
        Graphics::{
            Direct3D12::*,
            Dwm::*,
            Dxgi::{Common::*, *},
            Gdi::*,
        },
        System::{
            Com::*, DataExchange::*, LibraryLoader::GetModuleHandleW, Memory::*,
            Ole::CF_UNICODETEXT, Threading::WaitForSingleObject,
        },
        UI::{
            HiDpi::*,
            Input::KeyboardAndMouse::*,
            Shell::{Common::COMDLG_FILTERSPEC, *},
            WindowsAndMessaging::*,
        },
    },
    core::{HSTRING, Interface, PCWSTR, w},
};
use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
const WM_MOUSELEAVE: u32 = 0x02a3;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
const RTV: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
const FLAGS: DXGI_SWAP_CHAIN_FLAG = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;

use larp_ui_d3d12::probe::{Offscreen, OffscreenFormat};
enum Destination {
    Window(IDXGISwapChain3),
    Headless(Offscreen, String),
}
struct Chain {
    gpu: Gpu,
    ui: UiRenderer,
    swap: Destination,
    latency: HANDLE,
    heap: ID3D12DescriptorHeap,
    cmd: OneShot,
    background: [Option<Background>; 2],
    bg_rev: u64,
    atlas: u64,
    occluded: bool,
    kind: AdapterKind,
}
impl Drop for Chain {
    fn drop(&mut self) {
        let _ = self.gpu.idle();
        if !self.latency.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.latency);
            }
        }
    }
}
impl Chain {
    fn new(hwnd: HWND, spec: OutputSpec, kind: AdapterKind, smoke: bool) -> Result<Self> {
        unsafe {
            let mut gpu = Gpu::new(kind, false)?;
            let initial = if smoke {
                OutputSpec::new(640, 400, spec.epoch.wrapping_sub(1))
            } else {
                spec
            };
            let mut ui =
                UiRenderer::new(&mut gpu, initial, Default::default(), OutputMode::SdrUnorm)?;
            if smoke {
                ensure!(ui.resize(&mut gpu, 0, 1).is_err() && ui.spec() == initial);
                ensure!(ui.resize(&mut gpu, spec.width, spec.height)? == spec);
            }
            ui.gate().publish(SLOT_MIDDLE);
            let heap = gpu.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                },
            )?;
            let cmd = OneShot::new(&gpu.device)?;
            cmd.list.Close()?;
            let factory: IDXGIFactory5 = CreateDXGIFactory1()?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: spec.width,
                Height: spec.height,
                Format: FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: FLAGS.0 as u32,
                ..Default::default()
            };
            let (swap, latency) =
                match factory.CreateSwapChainForHwnd(&gpu.queue, hwnd, &desc, None, None) {
                    Ok(obj) => {
                        let swap: IDXGISwapChain3 = obj.cast()?;
                        factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER)?;
                        swap.SetMaximumFrameLatency(1)?;
                        let latency = swap.GetFrameLatencyWaitableObject();
                        ensure!(!latency.is_invalid());
                        (Destination::Window(swap), latency)
                    }
                    Err(err) if smoke => (
                        Destination::Headless(
                            Offscreen::new(&gpu, spec.width, spec.height, OffscreenFormat::Srgb8)?,
                            format!("{:?}", err.code()),
                        ),
                        HANDLE::default(),
                    ),
                    Err(err) => return Err(err.into()),
                };
            Ok(Self {
                gpu,
                ui,
                swap,
                latency,
                heap,
                cmd,
                background: [None, None],
                bg_rev: 0,
                atlas: 0,
                occluded: false,
                kind,
            })
        }
    }
    fn draw(&mut self, a: &mut AppState, capture: bool) -> Result<Option<Image>> {
        let spec = a.packet.spec();
        unsafe {
            if spec != self.ui.spec() {
                self.gpu.idle()?;
                match &mut self.swap {
                    Destination::Window(swap) => {
                        swap.ResizeBuffers(2, spec.width, spec.height, FORMAT, FLAGS)?
                    }
                    Destination::Headless(t, _) => {
                        *t = Offscreen::new(
                            &self.gpu,
                            spec.width,
                            spec.height,
                            OffscreenFormat::Srgb8,
                        )?
                    }
                }
                ensure!(self.ui.resize(&mut self.gpu, spec.width, spec.height)? == spec);
                self.atlas = 0;
            }
            if self.bg_rev != a.bg_revision {
                self.background = [None, None];
                self.bg_rev = a.bg_revision;
            }
            let background = &mut self.background[a.home_bg as usize];
            if background.is_none() {
                *background = Some(Background::upload(&mut self.gpu, &a.backdrop)?);
            }
            let atlas = a.text.as_ref().unwrap().atlas();
            if self.atlas != atlas.revision() {
                self.ui.upload_atlas(&mut self.gpu, atlas)?;
                self.atlas = atlas.revision();
            }
            let buffer: ID3D12Resource = match &self.swap {
                Destination::Window(swap) => swap.GetBuffer(swap.GetCurrentBackBufferIndex())?,
                Destination::Headless(t, _) => t
                    .target(D3D12_RESOURCE_STATE_PRESENT, false)
                    .resource
                    .clone(),
            };
            let rtv = self.heap.GetCPUDescriptorHandleForHeapStart();
            self.gpu.device.CreateRenderTargetView(
                &buffer,
                Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: RTV,
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                rtv,
            );
            let target = ExternalTarget {
                resource: &buffer,
                rtv,
                rtv_format: RTV,
                width: spec.width,
                height: spec.height,
                initial_state: D3D12_RESOURCE_STATE_PRESENT,
                final_state: D3D12_RESOURCE_STATE_PRESENT,
                supports_srv: false,
            };
            self.cmd.reset()?;
            let list = &self.cmd.list;
            if capture {
                self.ui.gate().publish(0);
                let invalid = ExternalTarget {
                    width: 1,
                    final_state: D3D12_RESOURCE_STATE_COPY_DEST,
                    ..target
                };
                ensure!(
                    self.ui
                        .record_into_target(&self.gpu, list, &a.packet, &invalid, u64::MAX)?
                        .commands
                        == 0
                );
                self.ui.gate().publish(SLOT_MIDDLE);
                ensure!(
                    self.ui
                        .record_into_target(&self.gpu, list, &a.packet, &invalid, 0)
                        .is_err()
                );
            }
            background.as_ref().unwrap().restore(list, &target)?;
            let rec = self.ui.record_into_target(
                &self.gpu,
                list,
                &a.packet,
                &target,
                self.gpu.completed()?,
            )?;
            if rec.stamp != Some(a.packet.stamp()) || rec.draws == 0 {
                if self.ui.frame().has_pending() {
                    self.ui.abandon()?;
                }
                anyhow::bail!("Rejected UI packet")
            }
            if let Err(e) = list.Close() {
                self.ui.abandon()?;
                return Err(e.into());
            }
            // From this point the allocator and upload ring belong to the queue.
            let fence = self.gpu.execute(list)?;
            self.ui.submitted(fence)?;
            self.gpu.wait(fence)?;
            let img = if capture {
                Some(target.capture_sdr(&mut self.gpu)?)
            } else {
                None
            };
            if let Destination::Window(swap) = &self.swap {
                let hr = swap.Present(1, DXGI_PRESENT(0));
                hr.ok()?;
                self.occluded = hr == DXGI_STATUS_OCCLUDED;
            }
            let (hits, mask) = self
                .ui
                .frame()
                .displayed_hits()
                .context("No displayed packet")?;
            if !self.occluded {
                a.publish(hits, mask);
            }
            Ok(img)
        }
    }
}
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    rc::{Rc, Weak},
};
enum Event {
    Input(Input),
    Clear(bool),
    Activated,
    Settings,
    Dirty,
    Close,
}
thread_local! {
    static VIEW:RefCell<Weak<RefCell<View>>>=const { RefCell::new(Weak::new()) };
    static QUEUE:RefCell<VecDeque<Event>>=const{RefCell::new(VecDeque::new())};
    static HIGH:Cell<Option<u16>>=const{Cell::new(None)};
    static CURSOR:Cell<Cursor>=const{Cell::new(Cursor::Arrow)};
}
fn send(event: Event) {
    QUEUE.with_borrow_mut(|q| q.push_back(event));
}
fn character(unit: u16) {
    HIGH.with(|pending| {
        if (0xd800..=0xdbff).contains(&unit) {
            pending.set(Some(unit));
            return;
        }
        let lead = pending.take().filter(|_| (0xdc00..=0xdfff).contains(&unit));
        for ch in char::decode_utf16(lead.into_iter().chain([unit])).flatten() {
            if !ch.is_control() {
                send(Event::Input(Input::Char(ch)))
            }
        }
    })
}
fn show_cursor(cursor: Cursor) {
    let shape = match cursor {
        Cursor::Arrow => IDC_ARROW,
        Cursor::Hand => IDC_HAND,
        Cursor::Text => IDC_IBEAM,
    };
    unsafe {
        if let Ok(handle) = LoadCursorW(None, shape) {
            SetCursor(Some(handle));
        }
    }
}
fn window_icon(instance: HINSTANCE) -> HICON {
    unsafe {
        LoadIconW(Some(instance), PCWSTR(1 as _))
            .or_else(|_| LoadIconW(None, IDI_APPLICATION))
            .unwrap_or_default()
    }
}
unsafe extern "system" fn proc(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    unsafe {
        match msg {
            WM_QUERYENDSESSION | WM_ENDSESSION => {
                if let Some(v) = VIEW.with_borrow(Weak::upgrade)
                    && let Ok(mut v) = v.try_borrow_mut()
                    && v.surface.hwnd == hwnd
                    && let Err(e) = v.app.flush()
                {
                    v.app.log(&format!("Session shutdown: {e:#}"));
                }
                LRESULT(1)
            }
            WM_ENTERSIZEMOVE | WM_EXITSIZEMOVE => {
                let live = msg == WM_ENTERSIZEMOVE;
                if let Some(v) = VIEW.with_borrow(Weak::upgrade)
                    && let Ok(mut v) = v.try_borrow_mut()
                    && v.surface.hwnd == hwnd
                {
                    v.app.live_resize = live;
                    if !live {
                        v.render(true);
                    }
                }
                send(Event::Dirty);
                LRESULT(0)
            }
            WM_SIZE => {
                send(Event::Dirty);
                let current = VIEW.with_borrow(Weak::upgrade);
                if let Some(v) = current
                    && let Ok(mut v) = v.try_borrow_mut()
                    && v.surface.hwnd == hwnd
                {
                    v.render(true);
                }
                LRESULT(0)
            }
            WM_SETFOCUS => {
                send(Event::Activated);
                DefWindowProcW(hwnd, msg, w, l)
            }
            WM_SETTINGCHANGE | WM_DISPLAYCHANGE => {
                send(Event::Settings);
                LRESULT(0)
            }
            WM_MOUSEWHEEL => {
                let delta = (w.0 >> 16) as i16;
                if delta != 0 {
                    send(Event::Input(Input::Wheel(delta as f32 / 120.)))
                }
                LRESULT(0)
            }
            WM_MOUSELEAVE => {
                send(Event::Clear(true));
                LRESULT(0)
            }
            WM_CAPTURECHANGED | WM_KILLFOCUS => {
                HIGH.with(|p| p.set(None));
                send(Event::Clear(false));
                DefWindowProcW(hwnd, msg, w, l)
            }
            WM_CHAR => {
                character(w.0 as u16);
                LRESULT(0)
            }
            WM_KEYDOWN if w.0 == 70 && GetKeyState(VK_CONTROL.0 as i32) < 0 => {
                send(Event::Input(Input::Search));
                LRESULT(0)
            }
            WM_DROPFILES => {
                let hdrop = HDROP(w.0 as *mut _);
                let count = DragQueryFileW(hdrop, u32::MAX, None);
                let mut paths = Vec::new();
                for i in 0..count.min(64) {
                    let len = DragQueryFileW(hdrop, i, None);
                    if len > 0 && len < 4096 {
                        let mut buf = vec![0u16; len as usize + 1];
                        let got = DragQueryFileW(hdrop, i, Some(&mut buf));
                        if got > 0 {
                            paths.push(PathBuf::from(String::from_utf16_lossy(
                                &buf[..got as usize],
                            )));
                        }
                    }
                }
                DragFinish(hdrop);
                if !paths.is_empty() {
                    send(Event::Input(Input::DropFiles(paths)));
                }
                LRESULT(0)
            }
            WM_SETCURSOR if l.0 as u32 & 0xffff == HTCLIENT => {
                show_cursor(CURSOR.get());
                LRESULT(1)
            }
            WM_KEYDOWN if w.0 == 9 && GetKeyState(VK_SHIFT.0 as i32) < 0 => {
                send(Event::Input(Input::BackTab));
                LRESULT(0)
            }
            WM_KEYDOWN if matches!(w.0, 8 | 9 | 13 | 27 | 32..=40) => {
                if !matches!(w.0, 13 | 32) || l.0 & (1 << 30) == 0 {
                    send(Event::Input(Input::Key(w.0 as u32)));
                }
                LRESULT(0)
            }
            WM_MOUSEMOVE | WM_LBUTTONDOWN | WM_LBUTTONUP => {
                let x = l.0 as i16 as f32;
                let y = (l.0 >> 16) as i16 as f32;
                match msg {
                    WM_MOUSEMOVE => {
                        let _ = TrackMouseEvent(&mut TRACKMOUSEEVENT {
                            cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                            dwFlags: TME_LEAVE,
                            hwndTrack: hwnd,
                            ..Default::default()
                        });
                        send(Event::Input(Input::Move(x, y)));
                    }
                    WM_LBUTTONDOWN => {
                        SetCapture(hwnd);
                        send(Event::Input(Input::Down(x, y)));
                    }
                    _ => {
                        send(Event::Input(Input::Up(x, y)));
                        let _ = ReleaseCapture();
                    }
                }
                LRESULT(0)
            }
            WM_PAINT if VIEW.with_borrow(Weak::upgrade).is_none() => {
                let mut paint = PAINTSTRUCT::default();
                let dc = BeginPaint(hwnd, &mut paint);
                let mut area = RECT::default();
                let _ = GetClientRect(hwnd, &mut area);
                let brush = CreateSolidBrush(COLORREF(0x201010));
                FillRect(dc, &area, brush);
                let _ = DeleteObject(brush.into());
                SetBkMode(dc, TRANSPARENT);
                SetTextColor(dc, COLORREF(0xf8f8f8));
                let mut text: Vec<_> = "Checking…".encode_utf16().collect();
                DrawTextW(
                    dc,
                    &mut text,
                    &mut area,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                );
                let _ = EndPaint(hwnd, &paint);
                LRESULT(0)
            }
            WM_PAINT => {
                send(Event::Dirty);
                DefWindowProcW(hwnd, msg, w, l)
            }
            WM_GETMINMAXINFO => {
                let info = &mut *(l.0 as *mut MINMAXINFO);
                let scale = GetDpiForWindow(hwnd).max(96) as i32;
                let area = work_area(Some(hwnd));
                info.ptMaxTrackSize.x = info.ptMaxTrackSize.x.max(1400 * scale / 96);
                info.ptMaxTrackSize.y = info.ptMaxTrackSize.y.max(920 * scale / 96);
                info.ptMinTrackSize = POINT {
                    x: (1024 * scale / 96).min(area.right - area.left),
                    y: (680 * scale / 96).min(area.bottom - area.top),
                };
                LRESULT(0)
            }
            WM_DPICHANGED => {
                let r = *(l.0 as *const RECT);
                let _ = SetWindowPos(
                    hwnd,
                    None,
                    r.left,
                    r.top,
                    r.right - r.left,
                    r.bottom - r.top,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
                LRESULT(0)
            }
            WM_ERASEBKGND => LRESULT(1),
            WM_CLOSE => {
                send(Event::Close);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, w, l),
        }
    }
}
pub struct Surface {
    hwnd: HWND,
    chain: Option<Chain>,
    tier: u8,
    smoke: bool,
    errors: String,
    rebuilt: bool,
    logged: bool,
}
impl Drop for Surface {
    fn drop(&mut self) {
        self.chain.take();
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}
impl Surface {
    pub fn new(smoke: bool) -> Result<Self> {
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            let class = w!("LarpLauncherWindow");
            let instance: HINSTANCE = GetModuleHandleW(None)?.into();
            let wc = WNDCLASSW {
                hInstance: instance,
                lpszClassName: class,
                lpfnWndProc: Some(proc),
                hCursor: LoadCursorW(None, IDC_ARROW)?,
                hIcon: window_icon(instance),
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);
            let dpi = GetDpiForSystem() as i32;
            let mut r = RECT {
                right: 1280 * dpi / 96,
                bottom: 800 * dpi / 96,
                ..Default::default()
            };
            AdjustWindowRectExForDpi(
                &mut r,
                WS_OVERLAPPEDWINDOW,
                false,
                WINDOW_EX_STYLE(0),
                dpi as u32,
            )?;
            let area = work_area(None);
            let (width, height) = (
                (r.right - r.left).min(area.right - area.left),
                (r.bottom - r.top).min(area.bottom - area.top),
            );
            let hwnd = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                class,
                w!("LMB Launcher"),
                WS_OVERLAPPEDWINDOW,
                area.left + (area.right - area.left - width) / 2,
                area.top + (area.bottom - area.top - height) / 2,
                width,
                height,
                None,
                None,
                Some(instance),
                None,
            )?;
            let dark = 1i32;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&dark as *const i32).cast(),
                4,
            );
            DragAcceptFiles(hwnd, true);
            let _ = ShowWindow(hwnd, if smoke { SW_SHOWNOACTIVATE } else { SW_SHOW });
            let tier = match std::env::var("LARP_GUI_RENDERER").as_deref() {
                Ok("warp") => 1,
                Ok("soft") => 2,
                _ => 0,
            };
            Ok(Self {
                hwnd,
                chain: None,
                tier,
                smoke,
                errors: String::new(),
                rebuilt: false,
                logged: false,
            })
        }
    }
    pub fn name(&self) -> String {
        self.chain
            .as_ref()
            .map(|c| {
                format!(
                    "{:?} D3D12 / {} / {} {}",
                    c.kind,
                    c.gpu.adapter,
                    match &c.swap {
                        Destination::Window(_) => "flip-discard".into(),
                        Destination::Headless(_, e) => format!("offscreen (HWND swap {e})"),
                    },
                    self.errors
                )
            })
            .unwrap_or_else(|| format!("soft DIB {}", self.errors))
    }
    fn transient(e: &anyhow::Error) -> bool {
        e.downcast_ref::<windows::core::Error>()
            .is_some_and(|err| err.code() == DXGI_ERROR_WAIT_TIMEOUT)
            || format!("{e:#}").contains("DXGI wait timeout")
    }
    fn gpu_failure(e: &anyhow::Error) -> bool {
        e.downcast_ref::<windows::core::Error>().is_some_and(|err| {
            (err.code().0 as u32 >> 16) == 0x887a && err.code() != DXGI_ERROR_WAIT_TIMEOUT
        })
    }
    fn recover(&mut self, a: &mut AppState, e: &anyhow::Error) {
        let lost = e.downcast_ref::<windows::core::Error>().is_some_and(|err| {
            matches!(
                err.code(),
                DXGI_ERROR_DEVICE_REMOVED | DXGI_ERROR_DEVICE_RESET
            )
        });
        let rebuild = lost && !self.rebuilt && self.tier < 2;
        let action = if rebuild {
            "rebuilding"
        } else if self.tier < 2 {
            "demoting"
        } else {
            "retrying DIB"
        };
        let msg = format!("tier {} {action}: {e:#}", self.tier);
        a.log(&msg);
        self.chain.take();
        self.logged = false;
        if self.tier < 2 {
            self.errors.push_str(&format!("{msg} "));
            self.rebuilt = rebuild;
            if !rebuild {
                self.tier += 1;
            }
        }
        a.toast(
            if rebuild {
                "Graphics device reset · Reconnecting"
            } else {
                "Display problem · Retrying with a fallback"
            }
            .into(),
            None,
        );
    }
    pub fn draw(&mut self, a: &mut AppState, capture: bool) -> Result<Option<Image>> {
        if self.smoke {
            unsafe {
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    DispatchMessageW(&msg);
                }
            }
        }
        while self.tier < 2 {
            let result = (|| -> Result<_> {
                if self.chain.is_none() {
                    self.chain = Some(Chain::new(
                        self.hwnd,
                        a.packet.spec(),
                        if self.tier == 0 {
                            AdapterKind::Hardware
                        } else {
                            AdapterKind::Warp
                        },
                        self.smoke,
                    )?);
                }
                let c = self.chain.as_mut().unwrap();
                if !c.latency.is_invalid() && !c.occluded {
                    ensure!(
                        unsafe { WaitForSingleObject(c.latency, 1000) } == WAIT_OBJECT_0,
                        "DXGI wait timeout"
                    )
                }
                c.draw(a, capture)
            })();
            match result {
                Ok(img) => {
                    if !self.logged {
                        a.log(&self.name());
                        self.logged = true;
                    }
                    return Ok(img);
                }
                Err(e) if Self::transient(&e) => return Err(e),
                Err(e) => {
                    self.recover(a, &e);
                }
            }
        }
        if !self.logged {
            a.log(&self.name());
            self.logged = true;
        }
        let mut img = a.software();
        for pixel in img.rgba.as_chunks_mut::<4>().0 {
            pixel.swap(0, 2)
        }
        unsafe {
            let dc = GetDC(Some(self.hwnd));
            let (w, h) = (img.width as i32, img.height as i32);
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w,
                    biHeight: -h,
                    biPlanes: 1,
                    biBitCount: 32,
                    ..Default::default()
                },
                ..Default::default()
            };
            let copied = StretchDIBits(
                dc,
                0,
                0,
                w,
                h,
                0,
                0,
                w,
                h,
                Some(img.rgba.as_ptr().cast()),
                &bmi,
                DIB_RGB_COLORS,
                SRCCOPY,
            );
            ReleaseDC(Some(self.hwnd), dc);
            ensure!(copied > 0, "DIB copy failed");
        }
        a.soft_publish();
        Ok(if capture {
            for pixel in img.rgba.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2)
            }
            Some(img)
        } else {
            None
        })
    }
}

fn folder(hwnd: HWND, title: windows::core::PCWSTR) -> Result<Option<PathBuf>> {
    unsafe {
        let dialog: IFileOpenDialog =
            CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
        dialog.SetOptions(FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)?;
        dialog.SetTitle(title)?;
        if let Err(e) = dialog.Show(Some(hwnd)) {
            if e.code() == ERROR_CANCELLED.to_hresult() {
                return Ok(None);
            }
            return Err(e.into());
        }
        let name = dialog.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
        let path = name.to_string();
        CoTaskMemFree(Some(name.0.cast()));
        Ok(Some(PathBuf::from(path?)))
    }
}
fn pick_files(
    hwnd: HWND,
    title: windows::core::PCWSTR,
    multi: bool,
    filters: &[COMDLG_FILTERSPEC],
) -> Result<Vec<PathBuf>> {
    unsafe {
        let dialog: IFileOpenDialog =
            CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
        let mut opts = FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST;
        if multi {
            opts |= FOS_ALLOWMULTISELECT;
        }
        dialog.SetOptions(opts)?;
        dialog.SetTitle(title)?;
        if !filters.is_empty() {
            dialog.SetFileTypes(filters)?;
        }
        if let Err(e) = dialog.Show(Some(hwnd)) {
            if e.code() == ERROR_CANCELLED.to_hresult() {
                return Ok(Vec::new());
            }
            return Err(e.into());
        }
        let results = dialog.GetResults()?;
        let count = results.GetCount()?;
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let item = results.GetItemAt(i)?;
            let name = item.GetDisplayName(SIGDN_FILESYSPATH)?;
            let path = name.to_string();
            CoTaskMemFree(Some(name.0.cast()));
            out.push(PathBuf::from(path?));
        }
        Ok(out)
    }
}
fn work_area(hwnd: Option<HWND>) -> RECT {
    unsafe {
        if let Some(hwnd) = hwnd {
            let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            let mut info = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if GetMonitorInfoW(monitor, &mut info).as_bool() {
                return info.rcWork;
            }
        }
        let mut area = RECT::default();
        if SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            Some((&mut area as *mut RECT).cast()),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
        .is_err()
            || area.right <= area.left
            || area.bottom <= area.top
        {
            area = RECT {
                left: 0,
                top: 0,
                right: GetSystemMetrics(SM_CXSCREEN),
                bottom: GetSystemMetrics(SM_CYSCREEN),
            };
        }
        area
    }
}
fn shell_open(hwnd: HWND, target: &HSTRING, failure: &'static str) -> Result<()> {
    unsafe {
        ensure!(
            ShellExecuteW(Some(hwnd), w!("open"), target, None, None, SW_SHOW).0 as usize > 32,
            failure
        );
    }
    Ok(())
}
fn copy_text(hwnd: HWND, text: &str) -> Result<()> {
    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        OpenClipboard(Some(hwnd))?;
        let copied = (|| -> Result<()> {
            EmptyClipboard()?;
            let memory = GlobalAlloc(GMEM_MOVEABLE, size_of_val(wide.as_slice()))?;
            let filled = (|| -> Result<()> {
                let target = GlobalLock(memory).cast::<u16>();
                ensure!(!target.is_null(), "Clipboard memory is unavailable");
                target.copy_from_nonoverlapping(wide.as_ptr(), wide.len());
                let _ = GlobalUnlock(memory);
                SetClipboardData(CF_UNICODETEXT.0.into(), Some(HANDLE(memory.0)))?;
                Ok(())
            })();
            if filled.is_err() {
                let _ = GlobalFree(Some(memory));
            }
            filled
        })();
        let _ = CloseClipboard();
        copied
    }
}
fn motion() -> bool {
    let mut enabled = 1i32;
    unsafe {
        let _ = SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            Some((&mut enabled as *mut i32).cast()),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        );
    }
    enabled == 0
}
fn handle(a: &mut AppState, hwnd: HWND, effect: Result<Action>) -> Option<Action> {
    let result = (|| -> Result<Option<Action>> {
        match effect? {
            Action::None => {}
            Action::Pick => {
                if let Some(dir) = folder(hwnd, w!("Select game folder"))
                    .context("Could not open folder picker")?
                {
                    a.choose(dir)?;
                }
            }
            Action::PickNativeSource => {
                if let Some(dir) = folder(hwnd, w!("Select source game folder"))
                    .context("Could not open folder picker")?
                {
                    a.choose_native_source(dir)?;
                }
            }
            Action::PickNativeInstall => {
                if let Some(dir) = folder(hwnd, w!("Select extracted Native installation"))
                    .context("Could not open folder picker")?
                {
                    return Ok(match a.choose_native_install(&dir)? {
                        Action::None => None,
                        action => Some(action),
                    });
                }
            }
            Action::PickCache => {
                if let Some(dir) = folder(hwnd, w!("Select shader cache folder"))
                    .context("Could not open folder picker")?
                {
                    a.choose_cache_dir(dir)?;
                }
            }
            Action::PickSave => {
                if let Some(dir) = folder(hwnd, w!("Select a folder with saves"))
                    .context("Could not open folder picker")?
                {
                    a.import_saves_from(dir)?;
                }
            }
            Action::PickModFiles => {
                let filters = [
                    COMDLG_FILTERSPEC {
                        pszName: w!("Supported Mods"),
                        pszSpec: w!(
                            "*.zip;*.luau;*.lua;*.asi;*.dll;*.addon64;*.addon;*.ini;*.zdr;*.ztd;*.zft;*.zcd;*.zdd;*.zbn;*.zmap;*.ztyp;*.zmt;*.mrf;*.meta;*.ymt;*.pso"
                        ),
                    },
                    COMDLG_FILTERSPEC {
                        pszName: w!("All Files"),
                        pszSpec: w!("*.*"),
                    },
                ];
                let files = pick_files(
                    hwnd,
                    w!("Select mod files or .zip archives"),
                    true,
                    &filters,
                )
                .context("Could not open mod file picker")?;
                if !files.is_empty() {
                    a.import_mods(files)?;
                }
            }
            Action::PickViseZip => {
                let filters = [COMDLG_FILTERSPEC {
                    pszName: w!("VISE Runner Bundle (.zip)"),
                    pszSpec: w!("*.zip"),
                }];
                let files = pick_files(hwnd, w!("Select VISE Runner Bundle .zip"), false, &filters)
                    .context("Could not open VISE archive picker")?;
                if let Some(zip_path) = files.into_iter().next() {
                    a.install_vise_zip(zip_path)?;
                }
            }
            Action::PickMfgUnlocker => {
                let filters = [
                    COMDLG_FILTERSPEC {
                        pszName: w!("MFG Unlocker (*.dll;*.zip)"),
                        pszSpec: w!("*.dll;*.zip"),
                    },
                    COMDLG_FILTERSPEC {
                        pszName: w!("DLL files (*.dll)"),
                        pszSpec: w!("*.dll"),
                    },
                    COMDLG_FILTERSPEC {
                        pszName: w!("ZIP archives (*.zip)"),
                        pszSpec: w!("*.zip"),
                    },
                ];
                let files = pick_files(hwnd, w!("Select MFG Unlocker DLL or ZIP"), false, &filters)
                    .context("Could not open the MFG Unlocker file picker")?;
                if let Some(path) = files.into_iter().next() {
                    a.install_mfg_unlocker_file(path)?;
                }
            }
            Action::PickSm86Fg => {
                let filters = [COMDLG_FILTERSPEC {
                    pszName: w!("SM86 frame generation release (*.zip)"),
                    pszSpec: w!("*.zip"),
                }];
                let files = pick_files(
                    hwnd,
                    w!("Select the SM86 frame generation ZIP"),
                    false,
                    &filters,
                )
                .context("Could not open the SM86 file picker")?;
                if let Some(path) = files.into_iter().next() {
                    a.install_sm86_file(path)?;
                }
            }
            Action::PickPresetImport => {
                let filters = [
                    COMDLG_FILTERSPEC {
                        pszName: w!("LMB Presets (.toml)"),
                        pszSpec: w!("*.toml"),
                    },
                    COMDLG_FILTERSPEC {
                        pszName: w!("All Files"),
                        pszSpec: w!("*.*"),
                    },
                ];
                let files = pick_files(hwnd, w!("Import preset (.toml)"), false, &filters)
                    .context("Could not open preset picker")?;
                if let Some(preset_path) = files.into_iter().next() {
                    a.import_preset_file(preset_path)?;
                }
            }
            Action::Reveal(path) => {
                std::process::Command::new("explorer.exe")
                    .arg("/select,")
                    .arg(path)
                    .spawn()
                    .context("Could not open the report folder")?;
            }
            Action::Open(path) => shell_open(
                hwnd,
                &HSTRING::from(path.as_path()),
                "Could not open the file or folder",
            )?,
            Action::DeveloperMode => shell_open(
                hwnd,
                &HSTRING::from("ms-settings:developers"),
                "Could not open Windows Developer Mode settings",
            )?,
            Action::PagefileSettings => shell_open(
                hwnd,
                &HSTRING::from("SystemPropertiesPerformance.exe"),
                "Could not open the Windows performance options",
            )?,
            Action::PowerSettings => shell_open(
                hwnd,
                &HSTRING::from("ms-settings:powersleep"),
                "Could not open Windows Power settings",
            )?,
            Action::Draft(url) => {
                shell_open(hwnd, &HSTRING::from(url), "Could not open your browser")?
            }
            Action::Copy(text) => {
                copy_text(hwnd, &text).context("Could not copy to the clipboard")?;
                a.toast("Copied to the clipboard".into(), None);
            }
            Action::Hide => unsafe {
                let _ = ShowWindow(hwnd, SW_MINIMIZE);
            },
            Action::Restore => unsafe {
                let _ = ShowWindow(hwnd, SW_RESTORE);
                let _ = SetForegroundWindow(hwnd);
            },
            Action::Play => {
                ensure!(!a.busy(), "Wait for the current operation");
                a.preflight()?;
                let child = handoff(a.root(), &a.hw).context(crate::GameStart)?;
                a.begin_launch(Box::new(child));
            }
            Action::Restart(exe) => return Ok(Some(Action::Restart(exe))),
            Action::Quit => return Ok(Some(Action::Quit)),
        }
        Ok(None)
    })();
    match result {
        Ok(action) => action,
        Err(e) => {
            a.log(&format!("Action failed: {e:#}"));
            a.toast(format!("{e:#}"), None);
            None
        }
    }
}
struct View {
    app: AppState,
    surface: Surface,
    spec: OutputSpec,
    last_error: Option<String>,
    exit: CloseGate,
}
impl View {
    fn dispatch(&mut self, event: Event) -> Option<Action> {
        if self.exit.closing() {
            return None;
        }
        let a = &mut self.app;
        let effect = match event {
            Event::Input(i) => a.input(i),
            Event::Activated => {
                a.activated();
                return None;
            }
            Event::Settings => {
                a.refresh_developer_mode();
                a.os_reduce = motion();
                a.refresh_display(discover::hardware())
                    .map(|_| Action::None)
            }
            Event::Clear(leave) => {
                a.clear_pointer(leave);
                return None;
            }
            Event::Dirty => return None,
            Event::Close => Ok(Action::Quit),
        };
        self.finish(effect)
    }
    fn finish(&mut self, effect: Result<Action>) -> Option<Action> {
        let act = handle(&mut self.app, self.surface.hwnd, effect)?;
        self.exit
            .request(&mut self.app, act, relaunch_launcher)
            .then_some(Action::Quit)
    }
    fn update_cursor(&self) {
        let cursor = self.app.cursor();
        if CURSOR.replace(cursor) != cursor && self.app.pointer_inside() {
            show_cursor(cursor);
        }
    }
    fn render(&mut self, dirty: bool) -> bool {
        let hwnd = self.surface.hwnd;
        let frame = (|| -> Result<bool> {
            let mut r = RECT::default();
            unsafe {
                GetClientRect(hwnd, &mut r).context("Cannot read window size")?;
                if IsIconic(hwnd).as_bool() || r.right <= 0 || r.bottom <= 0 {
                    return Ok(false);
                }
                if let Some(c) = &mut self.surface.chain
                    && c.occluded
                    && let Destination::Window(swap) = &c.swap
                {
                    let test = swap.Present(0, DXGI_PRESENT_TEST);
                    test.ok()?;
                    c.occluded = test == DXGI_STATUS_OCCLUDED;
                    if c.occluded {
                        return Ok(false);
                    }
                }
            }
            let size = (r.right as u32, r.bottom as u32);
            if size != (self.spec.width, self.spec.height) {
                self.spec = self.spec.resized(size.0, size.1);
            }
            if dirty || self.app.tick() {
                self.app.paint(self.spec)?;
                self.surface.draw(&mut self.app, false)?;
            }
            Ok(true)
        })();
        match frame {
            Ok(visible) => {
                self.last_error = None;
                visible
            }
            Err(e) => {
                self.paint_error(e);
                false
            }
        }
    }
    fn paint_error(&mut self, e: anyhow::Error) {
        if Surface::gpu_failure(&e) {
            self.surface.recover(&mut self.app, &e);
            return;
        }
        let reason = format!("{e:#}");
        if self.last_error.as_deref() == Some(reason.as_str()) {
            return;
        }
        self.app.log(&format!("Paint failed: {reason}"));
        self.app
            .toast(format!("Could not draw window · {reason}"), None);
        self.last_error = Some(reason);
    }
}
fn buttons(state: &XINPUT_STATE) -> u16 {
    let pad = &state.Gamepad;
    let (x, y) = (pad.sThumbLX as i32, pad.sThumbLY as i32);
    pad.wButtons
        | if x.abs().max(y.abs()) < 12000 {
            0
        } else if x.abs() > y.abs() {
            if x < 0 { 4 } else { 8 }
        } else if y < 0 {
            2
        } else {
            1
        }
}
fn interact(root: &Path) -> Result<()> {
    QUEUE.with_borrow_mut(VecDeque::clear);
    let surface = Surface::new(false)?;
    let hwnd = surface.hwnd;
    let root = root.to_owned();
    let startup = AppState::start_gui(root, || Ok(core::state_dir()?.join("art")))?;
    // Ignore clicks made on the loading screen. Close still works and
    // resize, move and paint messages continue to reach the window.
    unsafe {
        let _ = UpdateWindow(hwnd);
        while !startup.is_finished() {
            let mut msg = MSG::default();
            for _ in 0..64 {
                if !PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    break;
                }
                if msg.message == WM_QUIT {
                    return Ok(());
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if QUEUE.with_borrow_mut(|q| q.drain(..).any(|e| matches!(e, Event::Close))) {
                return Ok(());
            }
            MsgWaitForMultipleObjectsEx(None, 30, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
        }
    }
    let mut app = startup
        .join()
        .map_err(|_| anyhow::anyhow!("Startup check stopped"))??;
    app.os_reduce = motion();
    let state = Rc::new(RefCell::new(View {
        app,
        surface,
        spec: OutputSpec::new(0, 0, 0),
        last_error: None,
        exit: CloseGate::default(),
    }));
    VIEW.with_borrow_mut(|v| *v = Rc::downgrade(&state));
    let mut pad = 0u16;
    let mut next_pad = Instant::now();
    let mut repeat = next_pad;
    let mut dirty = true;
    unsafe {
        'events: loop {
            let mut msg = MSG::default();
            for _ in 0..64 {
                if !PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    break;
                }
                if msg.message == WM_QUIT {
                    send(Event::Close)
                } else {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            let mut v = state.borrow_mut();
            while let Some(event) = QUEUE.with_borrow_mut(VecDeque::pop_front) {
                dirty = true;
                if v.dispatch(event).is_some() {
                    break 'events;
                }
            }
            let now = Instant::now();
            let active = GetForegroundWindow() == hwnd;
            if active && now >= next_pad && !v.exit.closing() {
                let mut input = XINPUT_STATE::default();
                let connected = (0..4).any(|i| XInputGetState(i, &mut input) == 0);
                let b = if connected { buttons(&input) } else { 0 };
                let mut pressed = b & !pad;
                if b & 15 != pad & 15 {
                    repeat = now + Duration::from_millis(380)
                } else if now >= repeat {
                    pressed |= b & 15;
                    repeat = now + Duration::from_millis(105)
                }
                pad = b;
                for bit in [1, 2, 4, 8, 256, 512, 4096, 8192, 16384, 32768] {
                    if pressed & bit != 0 {
                        if v.dispatch(Event::Input(Input::Pad(bit))).is_some() {
                            break 'events;
                        }
                        dirty = true;
                    }
                }
                next_pad = now + Duration::from_millis(if connected { 24 } else { 900 });
            }
            dirty |= v.app.check_game_owner();
            if v.app.polling() {
                let effect = v.app.poll();
                if !v.exit.closing() && v.finish(effect).is_some() {
                    break 'events;
                }
                dirty = true;
            }
            let view = &mut *v;
            if view.exit.settle(&mut view.app, relaunch_launcher) {
                break 'events;
            }
            let visible = v.render(dirty);
            dirty = false;
            v.update_cursor();
            let mut wait = if !visible || v.surface.chain.as_ref().is_some_and(|c| c.occluded) {
                dirty = true;
                250
            } else if v.app.animate {
                if v.surface.tier == 0
                    && v.surface
                        .chain
                        .as_ref()
                        .is_some_and(|c| !c.latency.is_invalid())
                {
                    0
                } else {
                    16
                }
            } else if v.app.polling() {
                60
            } else if v.app.tick() {
                150
            } else {
                u32::MAX
            };
            wait = wait.min(750);
            if active {
                wait = wait.min(
                    next_pad
                        .saturating_duration_since(Instant::now())
                        .as_millis() as u32
                        + 1,
                )
            }
            drop(v);
            if QUEUE.with_borrow(VecDeque::is_empty) {
                MsgWaitForMultipleObjectsEx(None, wait, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            }
        }
    }
    VIEW.with_borrow_mut(|v| *v = Weak::new());
    drop(state);
    Ok(())
}
fn handoff(root: &Path, hw: &discover::Hardware) -> Result<std::process::Child> {
    let exe = std::env::current_exe()?;
    Ok(std::process::Command::new(exe)
        .args(["--play", "--hardware"])
        .arg(serde_json::to_string(hw)?)
        .env("LMB_LAUNCHER_PARENT", "1")
        .env_remove("LMB_GUI_RESTART_PID")
        .current_dir(root)
        .spawn()?)
}
fn open_window_slot() -> Result<(std::os::windows::io::OwnedHandle, bool)> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows::Win32::System::Threading::CreateMutexW;
    unsafe {
        let handle = CreateMutexW(None, false, w!("Local\\LarpMoreBetterLauncherGuiV1"))?;
        let exists = GetLastError() == ERROR_ALREADY_EXISTS;
        Ok((OwnedHandle::from_raw_handle(handle.0), exists))
    }
}
fn claim_window() -> Result<Option<std::os::windows::io::OwnedHandle>> {
    let (guard, exists) = open_window_slot()?;
    unsafe {
        Ok(crate::claim_gui(guard, exists, || {
            // The first process may still be registering the window class.
            for _ in 0..40 {
                if let Ok(hwnd) = FindWindowW(w!("LarpLauncherWindow"), w!("LMB Launcher")) {
                    if IsIconic(hwnd).as_bool() {
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                    }
                    let _ = SetForegroundWindow(hwnd);
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }))
    }
}

fn free_window_slot() -> Result<Option<std::os::windows::io::OwnedHandle>> {
    let (guard, exists) = open_window_slot()?;
    Ok((!exists).then_some(guard))
}

fn process_exits(pid: u32, limit: Duration) -> Result<bool> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE};
    unsafe {
        let process = match OpenProcess(PROCESS_SYNCHRONIZE, false, pid) {
            Ok(process) => OwnedHandle::from_raw_handle(process.0),
            Err(error) if error.code() == ERROR_INVALID_PARAMETER.to_hresult() => return Ok(true),
            Err(error) => {
                return Err(error).context("Cannot check whether the previous launcher closed");
            }
        };
        match WaitForSingleObject(HANDLE(process.as_raw_handle()), limit.as_millis() as u32) {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            _ => Err(windows::core::Error::from_thread())
                .context("Cannot wait for the previous launcher"),
        }
    }
}

const RESTART_EXIT_LIMIT: Duration = Duration::from_secs(60);
const RESTART_CLAIM_LIMIT: Duration = Duration::from_secs(10);

pub fn run(root: &Path) -> Result<()> {
    // An intentional restart can outrun the old window's teardown.
    let previous = std::env::var("LMB_GUI_RESTART_PID")
        .ok()
        .and_then(|pid| pid.parse::<u32>().ok())
        .filter(|pid| *pid != std::process::id());
    let _instance = match previous {
        Some(pid) => crate::take_over_window(
            RESTART_EXIT_LIMIT,
            RESTART_CLAIM_LIMIT,
            |limit| process_exits(pid, limit),
            free_window_slot,
        )?,
        None => {
            let Some(instance) = claim_window()? else {
                return Ok(());
            };
            instance
        }
    };
    unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
    }
    let result = interact(root);
    unsafe { CoUninitialize() }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, thread::sleep};
    use windows::Win32::System::{ProcessStatus::*, Threading::*};
    #[test]
    fn stick_deadzone() {
        let mut s = XINPUT_STATE::default();
        s.Gamepad.sThumbLX = 8000;
        assert_eq!(buttons(&s), 0);
        s.Gamepad.sThumbLY = i16::MIN;
        assert_eq!(buttons(&s), 2);
        s.Gamepad.sThumbLX = 20000;
        s.Gamepad.sThumbLY = 3000;
        assert_eq!(buttons(&s), 8);
    }
    #[test]
    fn copied_text_round_trips() -> Result<()> {
        let surface = Surface::new(true)?;
        let text = "Setup failed · line one\r\nline two";
        copy_text(surface.hwnd, text)?;
        unsafe {
            OpenClipboard(Some(surface.hwnd))?;
            let data = GetClipboardData(CF_UNICODETEXT.0.into())?;
            let copied = windows::core::PCWSTR(GlobalLock(HGLOBAL(data.0)).cast()).to_string()?;
            let _ = GlobalUnlock(HGLOBAL(data.0));
            CloseClipboard()?;
            assert_eq!(copied, text);
        }
        Ok(())
    }
    #[test]
    fn wndproc_and_recovery() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let app = AppState::open(tmp.path(), tmp.path().join("art"), false)?;
        let surface = Surface::new(true)?;
        let hwnd = surface.hwnd;
        let mut v = View {
            app,
            surface,
            spec: OutputSpec::new(0, 0, 0),
            last_error: None,
            exit: CloseGate::default(),
        };
        QUEUE.with_borrow_mut(VecDeque::clear);
        unsafe {
            for (msg, w) in [
                (WM_SIZE, 0),
                (WM_SETTINGCHANGE, 0),
                (WM_DISPLAYCHANGE, 0),
                (WM_MOUSEWHEEL, 120 << 16),
                (WM_MOUSELEAVE, 0),
                (WM_CAPTURECHANGED, 0),
                (WM_KILLFOCUS, 0),
                (WM_SETFOCUS, 0),
                (WM_CHAR, 0xd83d),
                (WM_CHAR, 0xde80),
            ] {
                SendMessageW(hwnd, msg, Some(WPARAM(w)), None);
            }
        }
        let events = QUEUE.with_borrow_mut(std::mem::take);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Input(Input::Char('🚀'))))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Input(Input::Wheel(1.))))
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::Settings))
                .count(),
            2
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::Clear(_)))
                .count(),
            3
        );
        assert!(events.iter().any(|e| matches!(e, Event::Activated)));
        for e in events {
            assert!(v.dispatch(e).is_none())
        }
        assert!(
            v.finish(Err(anyhow::anyhow!("Browser unavailable")))
                .is_none()
        );
        assert!(v.app.tick());
        v.surface.tier = 0;
        for expected in [0, 1] {
            v.paint_error(windows::core::Error::from(DXGI_ERROR_DEVICE_RESET).into());
            assert_eq!(v.surface.tier, expected);
        }
        v.paint_error(anyhow::anyhow!("Rejected UI packet"));
        v.paint_error(anyhow::anyhow!("Rejected UI packet"));
        v.paint_error(anyhow::anyhow!("DXGI wait timeout"));
        assert!(v.app.tick() && v.surface.tier == 1);
        let log = fs::read_to_string(tmp.path().join("logs/launcher.log"))?;
        assert_eq!(log.matches("Paint failed: Rejected UI packet").count(), 1);
        let shared = Rc::new(RefCell::new(v));
        VIEW.with_borrow_mut(|w| *w = Rc::downgrade(&shared));
        unsafe { SendMessageW(hwnd, WM_ENTERSIZEMOVE, None, None) };
        assert!(shared.borrow().app.live_resize);
        unsafe { SendMessageW(hwnd, WM_EXITSIZEMOVE, None, None) };
        assert!(!shared.borrow().app.live_resize);
        VIEW.with_borrow_mut(|w| *w = Weak::new());
        let mut v = Rc::into_inner(shared).unwrap().into_inner();
        let area = work_area(Some(hwnd));
        assert!(area.right > area.left && area.bottom > area.top);
        assert_eq!(v.dispatch(Event::Close), Some(Action::Quit));
        Ok(())
    }
    #[test]
    fn paint_errors_keep_tier() {
        assert!(!Surface::gpu_failure(&anyhow::anyhow!(
            "Rejected UI packet"
        )));
        assert!(Surface::transient(&anyhow::anyhow!("DXGI wait timeout")));
        assert!(!Surface::transient(&anyhow::anyhow!(
            "CreateSwapChainForHwnd failed"
        )));
        assert!(!Surface::transient(
            &windows::core::Error::from(E_NOINTERFACE).into()
        ));
        assert!(!Surface::gpu_failure(
            &windows::core::Error::from(DXGI_ERROR_WAIT_TIMEOUT).into()
        ));
        assert!(Surface::gpu_failure(
            &windows::core::Error::from(DXGI_ERROR_DEVICE_REMOVED).into()
        ));
    }
    #[test]
    #[ignore = "requires isolated output of tools/play-fixture.sh in LARP_SIGNED_ROOT"]
    fn signed_play_handoff() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("LARP_SIGNED_ROOT").context("signed fixture")?);
        ensure!(
            root.join("launcher-manifest.json.sig").is_file()
                && root.join("title.exe").metadata()?.len() == 0
        );
        fs::write(root.join("game-dir.txt"), root.to_str().unwrap())?;
        let marker = root.join("logs/child-started");
        if marker.exists() {
            fs::remove_file(&marker)?;
        }
        struct KillOnDrop(std::process::Child);
        impl Drop for KillOnDrop {
            fn drop(&mut self) {
                let _ = self.0.kill();
            }
        }
        let mut gui = KillOnDrop(
            std::process::Command::new(root.join("larp-launcher.exe"))
                .current_dir(&root)
                .env("LARP_TEST_REMOVE", "old")
                .env("LARP_TEXTURE_BIAS", "0.75")
                .env("LARP_CORES", "title")
                .env("LARP_UNKNOWN_PARENT", "old")
                .spawn()?,
        );
        let start = Instant::now();
        let window = loop {
            ensure!(start.elapsed().as_secs() < 15, "No launcher window");
            if let Ok(hwnd) = unsafe { FindWindowW(w!("LarpLauncherWindow"), None) } {
                let mut pid = 0;
                unsafe {
                    GetWindowThreadProcessId(hwnd, Some(&mut pid));
                }
                if pid == gui.0.id() {
                    break hwnd;
                }
            }
            sleep(Duration::from_millis(50));
        };
        sleep(Duration::from_millis(1100));
        unsafe {
            for (w, h) in [(1280, 800), (1024, 680)] {
                let mut r = RECT {
                    right: w,
                    bottom: h,
                    ..Default::default()
                };
                AdjustWindowRectExForDpi(
                    &mut r,
                    WS_OVERLAPPEDWINDOW,
                    false,
                    WINDOW_EX_STYLE(0),
                    GetDpiForWindow(window),
                )?;
                SetWindowPos(
                    window,
                    None,
                    0,
                    0,
                    r.right - r.left,
                    r.bottom - r.top,
                    SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
                )?;
                sleep(Duration::from_millis(500));
                GetClientRect(window, &mut r)?;
                println!("client {}x{}", r.right, r.bottom);
                ensure!(
                    (r.right, r.bottom) == (w, h),
                    "client {}x{}",
                    r.right,
                    r.bottom
                );
            }
            for (msg, w) in [
                (WM_MOUSEWHEEL, 120 << 16),
                (WM_MOUSELEAVE, 0),
                (WM_CHAR, 0xd83d),
                (WM_CHAR, 0xde80),
                (WM_MOUSEWHEEL, 0xff88 << 16),
            ] {
                PostMessageW(Some(window), msg, WPARAM(w), LPARAM(0))?;
            }
            sleep(Duration::from_millis(300));
            for msg in [WM_LBUTTONDOWN, WM_LBUTTONUP] {
                PostMessageW(Some(window), msg, WPARAM(0), LPARAM((354 << 16) | 158))?;
            }
        }
        let mut sys = sysinfo::System::new();
        let supervisor = loop {
            ensure!(
                gui.0.try_wait()?.is_none(),
                "GUI exited instead of supervising the launch"
            );
            ensure!(start.elapsed().as_secs() < 24, "GUI failed to hand off");
            sys.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
            let child = sys.processes().values().find(|p| {
                p.parent().is_some_and(|id| id.as_u32() == gui.0.id())
                    && p.name().eq_ignore_ascii_case("larp-launcher.exe")
            });
            if let Some(child) = child {
                break child.pid().as_u32();
            }
            sleep(Duration::from_millis(25));
        };
        while !marker.is_file() {
            ensure!(start.elapsed().as_secs() < 30, "mock game never started");
            ensure!(
                gui.0.try_wait()?.is_none(),
                "GUI exited before the game started"
            );
            sleep(Duration::from_millis(25));
        }
        sleep(Duration::from_millis(350));
        let child_env = fs::read_to_string(&marker)?;
        ensure!(child_env.lines().any(|s| s == "bias=0.75"));
        ensure!(child_env.lines().any(|s| s == "cores=title"));
        unsafe {
            let p = OpenProcess(
                PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | PROCESS_SYNCHRONIZE,
                false,
                supervisor,
            )?;
            let mut modules = [HMODULE::default(); 1024];
            let mut bytes = 0;
            EnumProcessModules(
                p,
                modules.as_mut_ptr(),
                size_of_val(&modules) as u32,
                &mut bytes,
            )?;
            ensure!(bytes > 0 && bytes as usize <= size_of_val(&modules));
            let mut forbidden = vec![];
            for &m in modules.iter().take(bytes as usize / size_of::<HMODULE>()) {
                let mut name = [0u16; 512];
                let n = GetModuleBaseNameW(p, Some(m), &mut name);
                ensure!(n > 0);
                let name = String::from_utf16_lossy(&name[..n as usize]).to_ascii_lowercase();
                if [
                    "d3d12",
                    "dxgi",
                    "nvwgf2umx",
                    "nvldumdx",
                    "xinput",
                    "amdxx",
                    "atidxx",
                    "igd12",
                ]
                .iter()
                .any(|prefix| name.starts_with(prefix))
                {
                    forbidden.push(name)
                }
            }
            let cpu = || -> Result<u64> {
                let mut times = [FILETIME::default(); 4];
                GetProcessTimes(
                    p,
                    &mut times[0],
                    &mut times[1],
                    &mut times[2],
                    &mut times[3],
                )?;
                Ok(times[2..]
                    .iter()
                    .map(|f| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64)
                    .sum())
            };
            let mut info = PROCESS_MEMORY_COUNTERS::default();
            GetProcessMemoryInfo(p, &mut info, size_of::<PROCESS_MEMORY_COUNTERS>() as u32)?;
            let rss = info.WorkingSetSize;
            let t = cpu()?;
            sleep(Duration::from_millis(1500));
            let delta = cpu()? - t;
            ensure!(WaitForSingleObject(p, 0) == WAIT_TIMEOUT);
            ensure!(WaitForSingleObject(p, 12000) == WAIT_OBJECT_0);
            let mut code = 0;
            GetExitCodeProcess(p, &mut code)?;
            CloseHandle(p)?;
            println!(
                "GUI {} supervising, --play {supervisor} modules={} forbidden={forbidden:?} working_set={rss} CPU_100ns={delta} elapsed=1500ms exit={code}",
                gui.0.id(),
                bytes as usize / size_of::<HMODULE>()
            );
            ensure!(forbidden.is_empty() && rss <= 3 * 1024 * 1024 && delta == 0 && code == 37);
        }
        sleep(Duration::from_millis(500));
        ensure!(
            gui.0.try_wait()?.is_none() && unsafe { IsWindow(Some(window)) }.as_bool(),
            "GUI did not outlive the game"
        );
        let closing = Instant::now();
        while gui.0.try_wait()?.is_none() {
            ensure!(
                closing.elapsed().as_secs() < 10,
                "GUI ignored Close after the game exited"
            );
            unsafe {
                let _ = PostMessageW(Some(window), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
            sleep(Duration::from_millis(250));
        }
        ensure!(gui.0.wait()?.success());
        Ok(())
    }
}
