use crate::pacing::Refresh;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

static WINDOW: AtomicUsize = AtomicUsize::new(0);

#[inline(never)]
pub(crate) fn note_window(hwnd: usize) {
    if crate::pacing::active() {
        WINDOW.store(hwnd, Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reading {
    Exact(Refresh),
    Estimated(Refresh),
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Keep,
    Publish(Refresh, bool),
    Clear,
}

const FIRST_RETRY_TICKS: u64 = 30;
const MOST_RETRY_TICKS: u64 = 1800;

#[derive(Debug, Default)]
struct Tracker {
    output: Option<(usize, u64)>,
    settled: bool,
    tick: u64,
    retry_at: u64,
    backoff: u64,
    stale: bool,
}

impl Tracker {
    const fn new() -> Self {
        Self { output: None, settled: false, tick: 0, retry_at: 0, backoff: 0, stale: false }
    }

    fn on_tick(&mut self, output: (usize, u64), resolve: &mut dyn FnMut(usize) -> Reading) -> Step {
        self.tick += 1;
        if output.0 == 0 {
            return Step::Keep;
        }
        if self.output != Some(output) {
            self.output = Some(output);
            self.settled = false;
            self.backoff = 0;
            self.retry_at = 0;
            self.stale = true;
        }
        if self.settled || self.tick < self.retry_at {
            return Step::Keep;
        }
        let reading = resolve(output.0);
        self.settled = matches!(reading, Reading::Exact(_));
        if !self.settled {
            self.backoff = (self.backoff * 2).clamp(FIRST_RETRY_TICKS, MOST_RETRY_TICKS);
            self.retry_at = self.tick + self.backoff;
        }
        let stale = std::mem::replace(&mut self.stale, false);
        match reading {
            Reading::Exact(r) => Step::Publish(r, true),
            Reading::Estimated(r) => Step::Publish(r, false),
            Reading::Failed if stale => Step::Clear,
            Reading::Failed => Step::Keep,
        }
    }
}

static TRACKER: Mutex<Tracker> = Mutex::new(Tracker::new());

pub(crate) fn on_tick() {
    let output = (WINDOW.load(Relaxed), crate::dlssfg::display_revision());
    let mut tracker = TRACKER.lock().unwrap_or_else(PoisonError::into_inner);
    step(&mut tracker, output, &mut resolve);
}

fn step(tracker: &mut Tracker, output: (usize, u64), resolve: &mut dyn FnMut(usize) -> Reading) {
    let before = crate::pacing::refresh().zip(Some(crate::pacing::refresh_exact()));
    match tracker.on_tick(output, resolve) {
        Step::Publish(refresh, exact) if before != Some((refresh, exact)) => {
            crate::pacing::observe_refresh(Some(refresh), exact);
            tracing::info!(
                num = refresh.num,
                den = refresh.den,
                source = if exact { "display_config" } else { "display_settings_estimate" },
                "fg_cap: output refresh"
            );
        }
        Step::Clear if before.is_some() => {
            crate::pacing::observe_refresh(None, true);
            tracing::warn!("fg_cap: the output changed and its refresh could not be read; the cap waits for a reading");
        }
        _ => {}
    }
}

pub(crate) fn exact_refresh(hwnd: usize) -> Option<Refresh> {
    static READ: Mutex<Option<((usize, u64), Option<Refresh>)>> = Mutex::new(None);
    let output = (hwnd, crate::dlssfg::display_revision());
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    match *read {
        Some((seen, refresh)) if seen == output => refresh,
        _ => {
            let refresh = monitor_device(hwnd).and_then(|device| display_config_refresh(&device));
            *read = Some((output, refresh));
            refresh
        }
    }
}

fn resolve(hwnd: usize) -> Reading {
    let Some(device) = monitor_device(hwnd) else { return Reading::Failed };
    if let Some(r) = display_config_refresh(&device) {
        return Reading::Exact(r);
    }
    display_settings_refresh(&device).map_or(Reading::Failed, Reading::Estimated)
}

fn monitor_device(hwnd: usize) -> Option<[u16; 32]> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromWindow};
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    let known = unsafe {
        GetMonitorInfoW(MonitorFromWindow(HWND(hwnd as *mut _), MONITOR_DEFAULTTONEAREST), std::ptr::from_mut(&mut info).cast::<MONITORINFO>())
    };
    known.as_bool().then_some(info.szDevice)
}

fn same_device(a: &[u16; 32], b: &[u16; 32]) -> bool {
    let end = |n: &[u16; 32]| n.iter().position(|&c| c == 0).unwrap_or(n.len());
    let (a, b) = (&a[..end(a)], &b[..end(b)]);
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| char::from_u32(u32::from(*x)).map(|c| c.to_ascii_lowercase()) == char::from_u32(u32::from(*y)).map(|c| c.to_ascii_lowercase()))
}

fn display_config_refresh(device: &[u16; 32]) -> Option<Refresh> {
    use windows::Win32::Devices::Display::{
        DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
        DISPLAYCONFIG_SOURCE_DEVICE_NAME, DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS, QueryDisplayConfig,
    };
    let (mut paths_len, mut modes_len) = (0u32, 0u32);
    unsafe {
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut paths_len, &mut modes_len).is_err() {
            return None;
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); paths_len as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); modes_len as usize];
        if QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut paths_len, paths.as_mut_ptr(), &mut modes_len, modes.as_mut_ptr(), None).is_err() {
            return None;
        }
        paths.truncate(paths_len as usize);
        paths.iter().find_map(|path| {
            let mut name = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
                header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                    r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                    size: size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
                    adapterId: path.sourceInfo.adapterId,
                    id: path.sourceInfo.id,
                },
                ..Default::default()
            };
            if DisplayConfigGetDeviceInfo((&raw mut name).cast()) != 0 || !same_device(&name.viewGdiDeviceName, device) {
                return None;
            }
            let rate = path.targetInfo.refreshRate;
            rational(rate.Numerator, rate.Denominator)
        })
    }
}

fn display_settings_refresh(device: &[u16; 32]) -> Option<Refresh> {
    use windows_sys::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    let mut mode = DEVMODEW { dmSize: size_of::<DEVMODEW>() as u16, ..Default::default() };
    let read = unsafe { EnumDisplaySettingsW(device.as_ptr(), ENUM_CURRENT_SETTINGS, &mut mode) };
    (read != 0 && mode.dmDisplayFrequency > 1).then(|| Refresh::hz(mode.dmDisplayFrequency))
}

fn rational(num: u32, den: u32) -> Option<Refresh> {
    (num != 0 && den != 0 && num / den > 1).then_some(Refresh { num, den })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script(readings: Vec<Reading>) -> (impl FnMut(usize) -> Reading, std::rc::Rc<std::cell::Cell<usize>>) {
        let calls = std::rc::Rc::new(std::cell::Cell::new(0));
        let seen = calls.clone();
        (
            move |_| {
                let i = seen.get();
                seen.set(i + 1);
                readings.get(i).copied().unwrap_or(Reading::Failed)
            },
            calls,
        )
    }

    const NTSC: Refresh = Refresh { num: 144_000, den: 1001 };

    #[test]
    fn an_exact_rate_is_read_once_per_window_and_display_change() {
        let (mut resolve, calls) = script(vec![Reading::Exact(NTSC), Reading::Exact(Refresh::hz(120))]);
        let mut t = Tracker::new();
        assert_eq!(t.on_tick((0, 0), &mut resolve), Step::Keep);
        assert_eq!(t.on_tick((7, 0), &mut resolve), Step::Publish(NTSC, true));
        for _ in 0..500 {
            assert_eq!(t.on_tick((7, 0), &mut resolve), Step::Keep);
        }
        assert_eq!(calls.get(), 1);
        assert_eq!(t.on_tick((7, 1), &mut resolve), Step::Publish(Refresh::hz(120), true));
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn a_transient_failure_is_retried_and_an_estimate_is_labeled_until_the_exact_rate_arrives() {
        let (mut resolve, calls) = script(vec![Reading::Failed, Reading::Estimated(Refresh::hz(144)), Reading::Exact(NTSC)]);
        let mut t = Tracker::new();
        assert_eq!(t.on_tick((7, 0), &mut resolve), Step::Clear);
        let mut got = Vec::new();
        for _ in 0..(FIRST_RETRY_TICKS * 4) {
            match t.on_tick((7, 0), &mut resolve) {
                Step::Keep => {}
                step => got.push(step),
            }
        }
        assert_eq!(got, [Step::Publish(Refresh::hz(144), false), Step::Publish(NTSC, true)]);
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn a_changed_output_that_cannot_be_read_clears_the_published_rate_until_a_reading_returns() {
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        crate::pacing::testing::reset();
        let (mut resolve, calls) = script(vec![Reading::Exact(Refresh::hz(240)), Reading::Failed, Reading::Failed, Reading::Exact(Refresh::hz(60))]);
        let mut t = Tracker::new();
        step(&mut t, (7, 0), &mut resolve);
        assert_eq!((crate::pacing::refresh(), crate::pacing::refresh_exact()), (Some(Refresh::hz(240)), true));
        step(&mut t, (7, 1), &mut resolve);
        assert_eq!(crate::pacing::refresh(), None);
        let mut seen = Vec::new();
        for _ in 0..(FIRST_RETRY_TICKS * 3) {
            step(&mut t, (7, 1), &mut resolve);
            seen.push(crate::pacing::refresh());
        }
        assert_eq!(calls.get(), 4);
        assert!(seen.iter().take_while(|r| r.is_none()).count() >= usize::try_from(FIRST_RETRY_TICKS).unwrap());
        assert_eq!(seen.last().copied().flatten(), Some(Refresh::hz(60)));
        assert!(crate::pacing::refresh_exact());
        crate::pacing::testing::reset();
    }

    #[test]
    fn retries_back_off_but_never_stop() {
        let (mut resolve, calls) = script(Vec::new());
        let mut t = Tracker::new();
        for _ in 0..(MOST_RETRY_TICKS * 4) {
            t.on_tick((7, 0), &mut resolve);
        }
        let early = calls.get();
        assert!(early > 3 && early < 16, "{early} reads");
        for _ in 0..(MOST_RETRY_TICKS * 4) {
            t.on_tick((7, 0), &mut resolve);
        }
        assert_eq!(calls.get(), early + 4);
    }

    #[test]
    fn device_names_match_without_case_and_rates_need_a_real_ratio() {
        let mut a = [0u16; 32];
        let mut b = [0u16; 32];
        for (i, c) in r"\\.\DISPLAY1".encode_utf16().enumerate() {
            a[i] = c;
        }
        for (i, c) in r"\\.\display1".encode_utf16().enumerate() {
            b[i] = c;
        }
        assert!(same_device(&a, &b));
        b[11] = u16::from(b'2');
        assert!(!same_device(&a, &b));
        assert_eq!(rational(144_000, 1001), Some(NTSC));
        assert_eq!(rational(0, 1), None);
        assert_eq!(rational(60, 0), None);
        assert_eq!(rational(1, 1), None);
    }
}
