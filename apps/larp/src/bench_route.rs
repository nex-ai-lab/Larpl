//! Deterministic scripted camera flight (`LARP_BENCH_ROUTE=<path>`).
//!
//! Clean-room port of Frontier's `bench.rs` wired into our built-in `PLAYER_PED_ID` detour
//! (`crate::spawn_spot`). Zero overhead when `LARP_BENCH_ROUTE` is unset (`OnceLock` + `AtomicBool`
//! fast path), and explicitly excluded from `larp_gpu::overlay::ingame::bench_mode()` so live F10,
//! `pipeline_env`, and QA tooling remain active.
//!
//! Supported route file directives (`#` starts a comment):
//! - `route <name>`                             optional route label
//! - `start <sec>`                              optional post-fade delay before zone 0 (default 0)
//! - `settle <sec>`                             default settle time at top level, or per-zone override
//! - `hold <sec>`                               alias for per-zone `settle`
//! - `fov <deg>`                                camera vertical FOV in degrees (default 50)
//! - `fixed_dt <sec>`                           optional deterministic step: frame n -> t = n * fixed_dt
//! - `zone <name> [<duration_sec>]`             starts a zone (duration defaults to last point's t_sec)
//! - `clock <h>`                                sets zone clock at t=0 (m=0, s=0; integral floats like `12.0` accepted)
//! - `clock <at_sec> <h>`                       scheduled zone clock change (m=0, s=0)
//! - `clock <h> <m> <s>`                        sets zone clock at t=0
//! - `clock <at_sec> <h> <m> <s>`               scheduled zone clock change
//! - `weather <name_or_hash>`                   sets zone weather at t=0 (JOAAT name or u32/0x hash)
//! - `weather <at_sec> <name_or_hash>`          scheduled zone weather change
//! - `point <t_sec> <x> <y> <z> <pitch> <yaw>`  camera keyframe (`p` shorthand alias also accepted)

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_gpu::qa_remote;

use crate::spawn_spot::{Native, PLAYER_PED_ID, call_native, float_bits, from_vector, vector_cells};

// Verified title Series X 1.0.2.1 script native handlers (cross-checked against
// `natives-1794606036.json` and `larp-frontier/docs/title-interfaces.md`).
pub(crate) const IS_SCREEN_FADED_IN: Native = Native { rva: 0x3CD48C0, cells: 0 };
pub(crate) const CREATE_CAMERA_WITH_PARAMS: Native = Native { rva: 0x3CCFEE0, cells: 8 };
pub(crate) const SET_CAM_ACTIVE: Native = Native { rva: 0x3CD64A0, cells: 2 };
const SET_CAM_COORD: Native = Native { rva: 0x3CD6540, cells: 4 };
const SET_CAM_ROT: Native = Native { rva: 0x3CD67E0, cells: 5 };
pub(crate) const RENDER_SCRIPT_CAMS: Native = Native { rva: 0x3CD5EE0, cells: 6 };
pub(crate) const DESTROY_CAM: Native = Native { rva: 0x3CD00E0, cells: 2 };
pub(crate) const SET_FOCUS_POS_AND_VEL: Native = Native { rva: 0x446A220, cells: 4 };
pub(crate) const CLEAR_FOCUS: Native = Native { rva: 0x445C750, cells: 0 };
pub(crate) const FREEZE_ENTITY_POSITION: Native = Native { rva: 0x3C08A00, cells: 3 };
pub(crate) const SET_CLOCK_TIME: Native = Native { rva: 0x3CD69A0, cells: 4 };
pub(crate) const SET_WEATHER_TYPE: Native = Native { rva: 0x3E920D0, cells: 7 };
const GET_FINAL_RENDERED_CAM_COORD: Native = Native { rva: 0x3CD2F10, cells: 0 };
pub(crate) const GET_FRAME_COUNT: Native = Native { rva: 0x3E85700, cells: 0 };
const GET_ID_OF_THIS_THREAD: Native = Native { rva: 0x4468FF0, cells: 0 };
const DOES_CAM_EXIST: Native = Native { rva: 0x3CD0250, cells: 1 };
const IS_CAM_ACTIVE: Native = Native { rva: 0x3CD3AE0, cells: 1 };
pub(crate) const IS_CAM_RENDERING: Native = Native { rva: 0x3CD3BA0, cells: 1 };
pub(crate) const GET_CAM_ROT: Native = Native { rva: 0x3CD0CA0, cells: 2 };
pub(crate) const ROT_ORDER_YAW_PITCH_ROLL: u64 = 2;

pub(crate) const MAX_ABS_PITCH_DEG: f32 = 80.0;
const MAX_ABS_ROLL_DEG: f32 = 45.0;
const MAX_VIEW_ERR_DEG: f32 = 20.0;
const ROT_FAIL_TICKS: u32 = 3;
const ROT_FAIL_SEC: f32 = 0.25;
const ROT_LOG_EVERY_SEC: f32 = 1.0;
const CADENCE_PERIOD_EMA: f32 = 0.05;
const CADENCE_WALL_PULL: f32 = 0.1;
const MAX_FRAME_GAP: u32 = 1000;

const ELECTION_WINDOW_FRAMES: u32 = 60;
const ELECTION_SILENCE_FRAMES: u32 = 90;
const ELECTION_TIMEOUT: Duration = Duration::from_secs(30);
const TAKEOVER_OK_M: f32 = 25.0;
const TAKEOVER_FAIL_M: f32 = 50.0;
const TAKEOVER_FAIL_SEC: f32 = 2.0;
const TAKEOVER_SETTLE_GRACE_SEC: f32 = 5.0;
const REASSERT_EVERY_SEC: f32 = 0.25;
const MAX_CAM_RECREATES: u32 = 3;
const MAX_SETTLE_TICK_SEC: f32 = 0.1;
const STREAM_QUIET_SEC: f32 = 0.5;
const STREAM_QUIET_MAX_WAIT: Duration = Duration::from_secs(10);

/// JOAAT hash for `"DEFAULT_SCRIPTED_CAMERA"`.
pub(crate) const SCRIPTED_CAMERA: u64 = 0x0192_86A9;

/// Adherence distance thresholds (meters): <= `PERFECT_ERR_M` scores 1000/1000,
/// linearly decaying to 0/1000 at `PERFECT_ERR_M + ZERO_SPAN_M`.
const ADHERENCE_PERFECT_ERR_M: f32 = 0.25;
const ADHERENCE_ZERO_SPAN_M: f32 = 5.0;

#[derive(Clone, Debug, PartialEq)]
pub struct ClockEvent {
    pub at_sec: f32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WeatherEvent {
    pub at_sec: f32,
    pub hash: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Zone {
    pub name: String,
    pub seconds: f32,
    pub settle: Option<f32>,
    pub clock: Vec<ClockEvent>,
    pub weather: Vec<WeatherEvent>,
    /// `[t_sec, x, y, z, pitch_deg, yaw_deg]`
    pub points: Vec<[f32; 6]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub name: String,
    pub start: f32,
    pub settle: f32,
    pub fov: f32,
    pub fixed_dt: Option<f32>,
    pub zones: Vec<Zone>,
}

/// Jenkins one-at-a-time (JOAAT) case-insensitive ASCII hash used by RAGE weather names.
pub fn joaat_lower(name: &str) -> u32 {
    let mut h = 0u32;
    for b in name.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

/// Parses a weather token as decimal `u32`, `0x` hex `u32`, or JOAAT weather name.
pub fn parse_weather_hash(token: &str) -> Result<u32, String> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(String::from("empty weather token"));
    }
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        return u32::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid hex weather hash: {trimmed}"));
    }
    if let Ok(num) = trimmed.parse::<u32>() {
        return Ok(num);
    }
    Ok(joaat_lower(trimmed))
}

/// Parses a route text file into a validated [`Route`].
pub fn parse_route(text: &str) -> Result<Route, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut route = Route {
        name: String::from("route"),
        start: 0.0,
        settle: 3.0,
        fov: 50.0,
        fixed_dt: None,
        zones: Vec::new(),
    };
    let mut explicit_durations: Vec<Option<f32>> = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut words = line.split_whitespace();
        let Some(key) = words.next() else { continue };
        let rest: Vec<&str> = words.collect();
        let bad = || format!("line {}: {line}", line_idx + 1);
        let parse_f32 = |i: usize| -> Result<f32, String> {
            rest.get(i)
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(bad)
        };
        let parse_u32 = |i: usize| -> Result<u32, String> {
            let tok = rest.get(i).ok_or_else(bad)?;
            if let Ok(n) = tok.parse::<u32>() {
                return Ok(n);
            }
            let f = tok
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= f64::from(u32::MAX) && v.fract() == 0.0)
                .ok_or_else(bad)?;
            Ok(f as u32)
        };

        match key {
            "route" => {
                if rest.is_empty() {
                    return Err(bad());
                }
                route.name = rest.join(" ");
            }
            "start" => route.start = parse_f32(0)?.clamp(0.0, 600.0),
            "fov" => route.fov = parse_f32(0)?.clamp(10.0, 120.0),
            "fixed_dt" => {
                let dt = parse_f32(0)?;
                if !(dt > 0.0 && dt <= 1.0) {
                    return Err(bad());
                }
                route.fixed_dt = Some(dt);
            }
            "settle" => {
                let sec = parse_f32(0)?.clamp(0.0, 600.0);
                if let Some(zone) = route.zones.last_mut() {
                    zone.settle = Some(sec);
                } else {
                    route.settle = sec;
                }
            }
            "hold" => {
                let zone = route.zones.last_mut().ok_or_else(bad)?;
                zone.settle = Some(parse_f32(0)?.clamp(0.0, 600.0));
            }
            "zone" => {
                let name = rest.first().ok_or_else(bad)?.to_string();
                let explicit = if rest.len() >= 2 {
                    let s = parse_f32(1)?;
                    if !(s > 0.0 && s <= 3600.0) {
                        return Err(bad());
                    }
                    Some(s)
                } else {
                    None
                };
                route.zones.push(Zone {
                    name,
                    seconds: explicit.unwrap_or(0.0),
                    settle: None,
                    clock: Vec::new(),
                    weather: Vec::new(),
                    points: Vec::new(),
                });
                explicit_durations.push(explicit);
            }
            "clock" => {
                let zone = route.zones.last_mut().ok_or_else(bad)?;
                let ev = match rest.len() {
                    // `clock <h>`
                    1 => ClockEvent {
                        at_sec: 0.0,
                        hour: parse_u32(0)?.min(23),
                        minute: 0,
                        second: 0,
                    },
                    // `clock <at_sec> <h>` (Frontier format)
                    2 => ClockEvent {
                        at_sec: parse_f32(0)?.max(0.0),
                        hour: parse_u32(1)?.min(23),
                        minute: 0,
                        second: 0,
                    },
                    // `clock <h> <m> <s>` (clean format)
                    3 => ClockEvent {
                        at_sec: 0.0,
                        hour: parse_u32(0)?.min(23),
                        minute: parse_u32(1)?.min(59),
                        second: parse_u32(2)?.min(59),
                    },
                    // `clock <at_sec> <h> <m> <s>`
                    4 => ClockEvent {
                        at_sec: parse_f32(0)?.max(0.0),
                        hour: parse_u32(1)?.min(23),
                        minute: parse_u32(2)?.min(59),
                        second: parse_u32(3)?.min(59),
                    },
                    _ => return Err(bad()),
                };
                zone.clock.push(ev);
            }
            "weather" => {
                let zone = route.zones.last_mut().ok_or_else(bad)?;
                let ev = match rest.len() {
                    // `weather <name_or_hash>`
                    1 => WeatherEvent {
                        at_sec: 0.0,
                        hash: parse_weather_hash(rest[0]).map_err(|_| bad())?,
                    },
                    // `weather <at_sec> <name_or_hash>`
                    2 => WeatherEvent {
                        at_sec: parse_f32(0)?.max(0.0),
                        hash: parse_weather_hash(rest[1]).map_err(|_| bad())?,
                    },
                    _ => return Err(bad()),
                };
                zone.weather.push(ev);
            }
            "point" | "p" => {
                let zone = route.zones.last_mut().ok_or_else(bad)?;
                if rest.len() != 6 {
                    return Err(bad());
                }
                zone.points.push([
                    parse_f32(0)?,
                    parse_f32(1)?,
                    parse_f32(2)?,
                    parse_f32(3)?,
                    parse_f32(4)?,
                    parse_f32(5)?,
                ]);
            }
            _ => return Err(bad()),
        }
    }

    if route.zones.is_empty() {
        return Err(String::from("route has no zones"));
    }
    for (z, explicit) in route.zones.iter_mut().zip(explicit_durations) {
        if z.points.len() < 2 || z.points.windows(2).any(|w| w[1][0] < w[0][0]) {
            return Err(format!(
                "zone {}: needs at least 2 points in non-decreasing t_sec order",
                z.name
            ));
        }
        if explicit.is_none() {
            let last_t = z.points.last().map_or(0.0, |p| p[0]);
            if !(last_t > 0.0 && last_t <= 3600.0) {
                return Err(format!(
                    "zone {}: last point t_sec ({last_t}) must be in (0, 3600]",
                    z.name
                ));
            }
            z.seconds = last_t;
        }
        z.clock.sort_by(|a, b| a.at_sec.total_cmp(&b.at_sec));
        z.weather.sort_by(|a, b| a.at_sec.total_cmp(&b.at_sec));
    }
    Ok(route)
}

/// Shortest-arc signed angular delta in `[-180, 180]` degrees from `from_deg` to `to_deg`.
pub fn shortest_arc_deg(from_deg: f32, to_deg: f32) -> f32 {
    (to_deg - from_deg + 540.0).rem_euclid(360.0) - 180.0
}

pub fn wrap_deg(deg: f32) -> f32 {
    (deg + 180.0).rem_euclid(360.0) - 180.0
}

pub fn rot_cells(pitch_deg: f32, yaw_deg: f32) -> [u64; 2] {
    vector_cells([pitch_deg.to_radians(), 0.0, yaw_deg.to_radians()])
}

pub fn rot_deg_from_cells(cells: [u64; 4]) -> [f32; 3] {
    from_vector(cells).map(f32::to_degrees)
}

const PITCH: usize = 4;
const YAW: usize = 5;

fn unwrapped_angle(points: &[[f32; 6]], col: usize, idx: usize) -> f32 {
    if col != YAW {
        return points[idx][col];
    }
    points[1..=idx]
        .iter()
        .zip(points)
        .fold(points[0][YAW], |acc, (b, a)| {
            acc + shortest_arc_deg(a[YAW], b[YAW])
        })
}

fn monotone_slope(points: &[[f32; 6]], col: usize, k: usize) -> f32 {
    if k == 0 || k + 1 >= points.len() {
        return 0.0;
    }
    let (h0, h1) = (
        points[k][0] - points[k - 1][0],
        points[k + 1][0] - points[k][0],
    );
    if h0 <= 0.0 || h1 <= 0.0 {
        return 0.0;
    }
    let y = |i| unwrapped_angle(points, col, i);
    let (d0, d1) = ((y(k) - y(k - 1)) / h0, (y(k + 1) - y(k)) / h1);
    if d0 * d1 <= 0.0 {
        return 0.0;
    }
    let (w0, w1) = (2.0 * h1 + h0, h1 + 2.0 * h0);
    (w0 + w1) / (w0 / d0 + w1 / d1)
}

fn eased_angle(points: &[[f32; 6]], col: usize, i: usize, k: f32) -> f32 {
    let (a, b) = (
        unwrapped_angle(points, col, i - 1),
        unwrapped_angle(points, col, i),
    );
    let h = points[i][0] - points[i - 1][0];
    let (m0, m1) = (
        monotone_slope(points, col, i - 1) * h,
        monotone_slope(points, col, i) * h,
    );
    let (k2, k3) = (k * k, k * k * k);
    (2.0 * k3 - 3.0 * k2 + 1.0) * a
        + (k3 - 2.0 * k2 + k) * m0
        + (3.0 * k2 - 2.0 * k3) * b
        + (k3 - k2) * m1
}

pub fn sample_path(points: &[[f32; 6]], t: f32) -> ([f32; 3], f32, f32) {
    let i = points
        .partition_point(|p| p[0] <= t)
        .clamp(1, points.len() - 1);
    let (a, b) = (&points[i - 1], &points[i]);
    let span = b[0] - a[0];
    let k = if span > 0.0 {
        ((t - a[0]) / span).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let lerp = |idx: usize| a[idx] + (b[idx] - a[idx]) * k;
    let pitch = eased_angle(points, PITCH, i, k);
    let yaw = wrap_deg(eased_angle(points, YAW, i, k));
    ([lerp(1), lerp(2), lerp(3)], pitch, yaw)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CadenceClock {
    t: f32,
    period: Option<f32>,
}

impl CadenceClock {
    pub fn advance(&mut self, frames: u32, wall_dt: f32, wall_t: f32) -> f32 {
        let frames = frames.max(1) as f32;
        let sample = wall_dt / frames;
        let sample = (sample.is_finite() && sample > 0.0).then_some(sample);
        let period = match (self.period, sample) {
            (Some(p), Some(x)) => p + (x.min(p * 4.0) - p) * CADENCE_PERIOD_EMA,
            (Some(p), None) => p,
            (None, x) => x.unwrap_or(1.0 / 60.0),
        };
        self.period = Some(period);
        let predicted = self.t + frames * period;
        let pulled = if wall_t.is_finite() {
            predicted + (wall_t - predicted) * CADENCE_WALL_PULL
        } else {
            predicted
        };
        self.t = pulled.max(self.t);
        self.t
    }
}

pub(crate) fn forward(pitch_deg: f32, yaw_deg: f32) -> [f32; 3] {
    let (p, y) = (pitch_deg.to_radians(), yaw_deg.to_radians());
    [-y.sin() * p.cos(), y.cos() * p.cos(), p.sin()]
}

pub fn view_error_deg([tp, ty]: [f32; 2], [ap, ay]: [f32; 2]) -> f32 {
    let (a, b) = (forward(tp, ty), forward(ap, ay));
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

pub fn orientation_fault(
    target: [f32; 2],
    prev_target: Option<[f32; 2]>,
    actual: [f32; 3],
) -> Option<String> {
    let [pitch, roll, yaw] = actual;
    if !actual.iter().all(|v| v.is_finite()) {
        return Some(String::from("GET_CAM_ROT unreadable"));
    }
    if pitch.abs() > MAX_ABS_PITCH_DEG {
        return Some(format!(
            "|pitch| {:.1} > {MAX_ABS_PITCH_DEG:.0} deg",
            pitch.abs()
        ));
    }
    if roll.abs() > MAX_ABS_ROLL_DEG {
        return Some(format!(
            "|roll| {:.1} > {MAX_ABS_ROLL_DEG:.0} deg",
            roll.abs()
        ));
    }
    let err = view_error_deg(target, [pitch, yaw]);
    let err = prev_target.map_or(err, |prev| err.min(view_error_deg(prev, [pitch, yaw])));
    (err > MAX_VIEW_ERR_DEG).then(|| format!("view error {err:.1} > {MAX_VIEW_ERR_DEG:.0} deg"))
}

fn rot_line(target: [f32; 2], actual: [f32; 3]) -> String {
    let [tp, ty] = target;
    let [ap, ar, ay] = actual;
    let err = view_error_deg(target, [ap, ay]);
    format!(
        "rot_target_deg=({tp:.1},0.0,{ty:.1}) rot_actual_deg=({ap:.1},{ar:.1},{ay:.1}) err_deg={err:.1}"
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct OrientationWatch {
    bad_since: Option<f32>,
    bad_ticks: u32,
}

impl OrientationWatch {
    fn observe(&mut self, now_sec: f32, faulty: bool) -> bool {
        if !faulty {
            *self = Self::default();
            return false;
        }
        let since = *self.bad_since.get_or_insert(now_sec);
        self.bad_ticks = self.bad_ticks.saturating_add(1);
        self.bad_ticks >= ROT_FAIL_TICKS && now_sec - since >= ROT_FAIL_SEC
    }
}

pub fn frame_gap(prev: Option<u32>, frame: u32) -> u32 {
    prev.map_or(1, |prev| frame.wrapping_sub(prev).clamp(1, MAX_FRAME_GAP))
}

pub fn missed_frames_line(missed: u32, ticks: usize) -> String {
    let rendered = u64::from(missed) + ticks as u64;
    let pct = if rendered == 0 {
        0.0
    } else {
        u64::from(missed) as f64 * 100.0 / rendered as f64
    };
    format!("missed_frames {missed}/{rendered} ({pct:.1}%)")
}

/// Deterministic elapsed time for `frame_idx` when `fixed_dt` is enabled, or wall-clock `elapsed`.
pub fn sample_time(frame_idx: u32, fixed_dt: Option<f32>, wall_elapsed_sec: f32) -> f32 {
    match fixed_dt {
        Some(dt) => (frame_idx as f32) * dt,
        None => wall_elapsed_sec.max(0.0),
    }
}

fn unpaused(settled_sec: f32, tick_sec: f32) -> f32 {
    settled_sec + tick_sec.clamp(0.0, MAX_SETTLE_TICK_SEC)
}

fn still_untaken(since: Option<Instant>, taken: bool, now: Instant) -> Option<Instant> {
    (!taken).then(|| since.unwrap_or(now))
}

/// Euclidean distance in meters between two 3D points.
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Computes single-frame camera adherence in permille (`0..=1000`).
/// Compares `actual` against the closer of `target` or `prev_target` to tolerate 1-frame
/// render-pipeline lag while catching real camera drift or hijack.
pub fn frame_adherence_permille(
    target: [f32; 3],
    prev_target: Option<[f32; 3]>,
    actual: [f32; 3],
) -> u32 {
    if !actual.into_iter().all(f32::is_finite) {
        return 0;
    }
    let d_now = dist3(target, actual);
    let err_m = match prev_target {
        Some(prev) => d_now.min(dist3(prev, actual)),
        None => d_now,
    };
    if !err_m.is_finite() {
        return 0;
    }
    if err_m <= ADHERENCE_PERFECT_ERR_M {
        return 1000;
    }
    let frac = (1.0 - (err_m - ADHERENCE_PERFECT_ERR_M) / ADHERENCE_ZERO_SPAN_M).clamp(0.0, 1.0);
    (frac * 1000.0).round() as u32
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ZoneAdherence {
    sum_permille: u64,
    samples: u32,
}

impl ZoneAdherence {
    pub fn record(
        &mut self,
        target: [f32; 3],
        prev_target: Option<[f32; 3]>,
        actual: [f32; 3],
    ) -> u32 {
        let p = frame_adherence_permille(target, prev_target, actual);
        self.sum_permille = self.sum_permille.saturating_add(u64::from(p));
        self.samples = self.samples.saturating_add(1);
        self.mean_permille()
    }

    pub fn mean_permille(&self) -> u32 {
        if self.samples == 0 {
            return 1000;
        }
        ((self.sum_permille + u64::from(self.samples) / 2) / u64::from(self.samples)).min(1000)
            as u32
    }
}

/// Returns `(avg_fps, low_1pct_fps, worst_ms, median_ms, p99_ms)` from a slice of frame times (ms).
pub fn frame_numbers(frames: &[f32]) -> (f32, f32, f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let total: f32 = frames.iter().sum();
    let mut sorted = frames.to_vec();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    let slow_count = (n / 100).max(1);
    let slow_sum: f32 = sorted[n - slow_count..].iter().sum();
    let avg_fps = if total > 0.0 { (n as f32) * 1000.0 / total } else { 0.0 };
    let low_1pct = if slow_sum > 0.0 {
        (slow_count as f32) * 1000.0 / slow_sum
    } else {
        0.0
    };
    let worst = sorted[n - 1];
    let median = sorted[n / 2];
    let p99 = sorted[(n - 1).saturating_sub(n / 100)];
    (avg_fps, low_1pct, worst, median, p99)
}

// ---------------------------------------------------------------------------
// Live runtime state machine
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Election {
    started: Option<u32>,
    owner: Option<(u32, u32)>,
    seen: BTreeMap<u32, (u32, u32)>,
}

impl Election {
    fn accepts(&mut self, frame: u32, script: u32) -> bool {
        if let Some((id, last_seen)) = self.owner {
            if id == script {
                self.owner = Some((id, frame));
                return true;
            }
            if frame.wrapping_sub(last_seen) < ELECTION_SILENCE_FRAMES {
                return false;
            }
            self.owner = None;
        }
        let start = *self.started.get_or_insert(frame);
        let seen = self.seen.entry(script).or_default();
        if seen.0 == 0 || seen.1 != frame {
            seen.0 += 1;
            seen.1 = frame;
        }
        if frame.wrapping_sub(start) < ELECTION_WINDOW_FRAMES {
            return false;
        }
        let Some((&best, _)) = self
            .seen
            .iter()
            .max_by_key(|(id, (count, _))| (*count, Reverse(**id)))
        else {
            return false;
        };
        self.owner = Some((best, frame));
        self.seen.clear();
        self.started = None;
        script == best
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OwnerChange {
    Keep,
    RecreateCamera,
    FailRoute,
}

fn owner_change_action(phase: &Phase) -> OwnerChange {
    match phase {
        Phase::WaitWorld { .. } | Phase::Done => OwnerChange::Keep,
        Phase::Settle { .. } => OwnerChange::RecreateCamera,
        Phase::Fly { .. } => OwnerChange::FailRoute,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Takeover {
    Taken,
    Waiting,
    Reassert,
    Failed,
}

#[derive(Clone, Copy, Debug, Default)]
struct TakeoverWatch {
    far_since: Option<f32>,
    last_reassert: Option<f32>,
}

impl TakeoverWatch {
    fn observe(&mut self, err_m: Option<f32>, rendering: Option<bool>, now_sec: f32) -> Takeover {
        let err = err_m.filter(|e| rendering != Some(false) && e.is_finite());
        if err.is_some_and(|e| e <= TAKEOVER_OK_M) {
            *self = Self::default();
            return Takeover::Taken;
        }
        if err.is_none_or(|e| e > TAKEOVER_FAIL_M) {
            let since = *self.far_since.get_or_insert(now_sec);
            if now_sec - since >= TAKEOVER_FAIL_SEC {
                return Takeover::Failed;
            }
        } else {
            self.far_since = None;
        }
        if self.last_reassert.is_none_or(|t| now_sec - t >= REASSERT_EVERY_SEC) {
            self.last_reassert = Some(now_sec);
            Takeover::Reassert
        } else {
            Takeover::Waiting
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CamDiag {
    thread_id: u32,
    cam_handle: u64,
    exists: Option<bool>,
    active: Option<bool>,
    rendering: Option<bool>,
    rendered: Option<[f32; 3]>,
    target: [f32; 3],
}

impl CamDiag {
    fn err_m(&self) -> Option<f32> {
        self.rendered.map(|r| dist3(self.target, r)).filter(|e| e.is_finite())
    }

    fn line(&self) -> String {
        let flag = |v: Option<bool>| v.map_or("?", |b| if b { "1" } else { "0" });
        let rendered = self.rendered.map_or_else(
            || String::from("unreadable"),
            |[x, y, z]| format!("({x:.1},{y:.1},{z:.1})"),
        );
        let err = self.err_m().map_or_else(|| String::from("?"), |e| format!("{e:.1}"));
        let [tx, ty, tz] = self.target;
        format!(
            "thread_id={} cam_handle={:#x} exists={} active={} rendering={} rendered={rendered} target=({tx:.1},{ty:.1},{tz:.1}) err_m={err}",
            self.thread_id,
            self.cam_handle,
            flag(self.exists),
            flag(self.active),
            flag(self.rendering),
        )
    }
}

fn takeover_failure_reason(diag: &CamDiag) -> String {
    format!("camera failed to take over: {}", diag.line())
}

fn rendered_camera_telemetry(rendered: Option<[f32; 3]>, vel_mps: f32, fov: f32) {
    if let Some([x, y, z]) = rendered.filter(|p| p.iter().all(|v| v.is_finite())) {
        qa_remote::set_camera_state(x, y, z, vel_mps, fov);
    }
}

#[derive(Clone, Copy, Default)]
struct StreamSettle {
    quiet_sec: f32,
    last_textures_made: Option<u64>,
    deadline: Option<Instant>,
}

impl StreamSettle {
    fn ready(&mut self, real_dt: f32, now: Instant, settled: bool, textures_made: u64) -> bool {
        if self.last_textures_made.replace(textures_made) == Some(textures_made)
            && (0.0..=MAX_SETTLE_TICK_SEC).contains(&real_dt)
        {
            self.quiet_sec += real_dt;
        } else {
            self.quiet_sec = 0.0;
        }
        settled && (self.quiet_sec >= STREAM_QUIET_SEC
            || now >= *self.deadline.get_or_insert(now + STREAM_QUIET_MAX_WAIT))
    }
}

enum Phase {
    WaitWorld {
        shown_since: Option<Instant>,
        shown_frames: u32,
    },
    Settle {
        zone: usize,
        started: Instant,
        settle_frames: u32,
        settled_sec: f32,
        untaken_since: Option<Instant>,
        settle_sec: f32,
        stream: StreamSettle,
    },
    Fly {
        zone: usize,
        started: Instant,
        frame_idx: u32,
    },
    Done,
}

struct State {
    route: Route,
    phase: Phase,
    cam: u64,
    ped: [u64; 2],
    last_tick: Instant,
    at: [f32; 3],
    prev_target: Option<[f32; 3]>,
    adherence: ZoneAdherence,
    frames: Vec<f32>,
    all_frames: Vec<f32>,
    clock_done: usize,
    weather_done: usize,
    election: Election,
    election_started: Option<Instant>,
    owner: Option<u32>,
    last_frame: Option<u32>,
    epoch: Instant,
    takeover: TakeoverWatch,
    taken: bool,
    reasserts: u32,
    recreates: u32,
    frame_gap: u32,
    cadence: CadenceClock,
    fly_t: f32,
    zone_missed: u32,
    all_missed: u32,
    rot_watch: OrientationWatch,
    rot_logged_at: Option<f32>,
    prev_rot_target: Option<[f32; 2]>,
}

impl State {
    fn new(route: Route) -> Self {
        let now = Instant::now();
        Self {
            route,
            phase: Phase::WaitWorld {
                shown_since: None,
                shown_frames: 0,
            },
            cam: 0,
            ped: [0, 0],
            last_tick: now,
            at: [0.0; 3],
            prev_target: None,
            adherence: ZoneAdherence::default(),
            frames: Vec::new(),
            all_frames: Vec::new(),
            clock_done: 0,
            weather_done: 0,
            election: Election::default(),
            election_started: None,
            owner: None,
            last_frame: None,
            epoch: now,
            takeover: TakeoverWatch::default(),
            taken: false,
            reasserts: 0,
            recreates: 0,
            frame_gap: 1,
            cadence: CadenceClock::default(),
            fly_t: 0.0,
            zone_missed: 0,
            all_missed: 0,
            rot_watch: OrientationWatch::default(),
            rot_logged_at: None,
            prev_rot_target: None,
        }
    }

    fn now_sec(&self, now: Instant) -> f32 {
        now.duration_since(self.epoch).as_secs_f32()
    }

    fn settled(&self, frames: u32, settled_sec: f32, settle_sec: f32) -> bool {
        self.taken && sample_time(frames, self.route.fixed_dt, settled_sec) >= settle_sec
    }

    fn settle_takeover_expired(&self, untaken_sec: f32, settle_sec: f32) -> bool {
        !self.taken && untaken_sec >= settle_sec + TAKEOVER_SETTLE_GRACE_SEC
    }

    fn update_focus(
        &mut self,
        taken: bool,
        pos: [f32; 3],
        vel: [f32; 3],
        mut call: impl FnMut(Native, &[u64]),
    ) {
        let was_taken = std::mem::replace(&mut self.taken, taken);
        if taken {
            let p = vector_cells(pos);
            let v = vector_cells(vel);
            call(SET_FOCUS_POS_AND_VEL, &[p[0], p[1], v[0], v[1]]);
        } else if was_taken {
            call(CLEAR_FOCUS, &[]);
        }
    }
}

static CONFIGURED_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static IN_TICK: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn env_route_path() -> Option<&'static Path> {
    CONFIGURED_PATH
        .get_or_init(|| {
            std::env::var_os("LARP_BENCH_ROUTE")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()
}

/// Fast-path guard checked inside `PLAYER_PED_ID` detour (~1 ns when inactive).
#[inline]
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Loads `LARP_BENCH_ROUTE` once at startup (no-op when unset).
pub fn init() {
    let Some(path) = env_route_path() else {
        return;
    };
    match std::fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|text| parse_route(&text))
    {
        Ok(route) => {
            let total_sec: f32 = route
                .zones
                .iter()
                .map(|z| z.seconds + z.settle.unwrap_or(route.settle))
                .sum();
            let fixed_note = route
                .fixed_dt
                .map_or_else(|| String::from("wall"), |dt| format!("fixed_dt={dt:.6}s"));
            eprintln!(
                "bench_route: loaded '{}' ({} zones, ~{:.1}s, mode={fixed_note})",
                route.name,
                route.zones.len(),
                total_sec + route.start,
            );
            tracing::info!(
                route = %route.name,
                zones = route.zones.len(),
                fixed_dt = ?route.fixed_dt,
                "bench_route: loaded"
            );
            *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(State::new(route));
            qa_remote::set_route_state(qa_remote::ROUTE_WAIT_WORLD, 0, 1000, 0);
            ACTIVE.store(true, Ordering::Release);
        }
        Err(err) => {
            mark_error(&format!("failed to load {}: {err}", path.display()));
        }
    }
}

#[inline]
fn cam_handle(raw: u64) -> u64 {
    raw & 0xFFFF_FFFF
}

#[inline]
fn is_valid_cam_handle(cam: u64) -> bool {
    cam != 0 && cam <= 0xFFFF_FFFF && (cam as u32 as i32) > 0
}

pub(crate) fn validate_created_cam(raw: Option<u64>) -> Result<u64, &'static str> {
    match raw.map(cam_handle) {
        Some(cam) if is_valid_cam_handle(cam) => Ok(cam),
        _ => Err("CREATE_CAMERA_WITH_PARAMS failed"),
    }
}

unsafe fn release_camera(base: usize, s: &mut State) {
    if base != 0 && is_valid_cam_handle(s.cam) {
        let _ = unsafe { call_native(base, SET_CAM_ACTIVE, &[s.cam, 0]) };
        let _ = unsafe { call_native(base, DESTROY_CAM, &[s.cam, 0]) };
    }
    s.cam = 0;
}

unsafe fn cleanup_camera_and_ped(base: usize, s: &mut State) {
    if base != 0 {
        let _ = unsafe { call_native(base, RENDER_SCRIPT_CAMS, &[0, 0, 0, 1, 0, 0]) };
        unsafe { release_camera(base, s) };
        let _ = unsafe { call_native(base, CLEAR_FOCUS, &[]) };
        if s.ped != [0, 0] {
            let _ = unsafe { call_native(base, FREEZE_ENTITY_POSITION, &[s.ped[0], s.ped[1], 0]) };
        }
    }
    s.cam = 0;
    s.taken = false;
}

unsafe fn mark_error_with_cleanup(base: usize, s: &mut State, reason: &str) {
    unsafe { cleanup_camera_and_ped(base, s) };
    s.phase = Phase::Done;
    mark_error(reason);
}

/// Records a fatal route setup/runtime error and disables further ticks.
pub fn mark_error(reason: &str) {
    eprintln!("bench_route: ERROR: {reason}");
    tracing::error!(reason, "bench_route: error");
    qa_remote::set_route_state(qa_remote::ROUTE_ERROR, 0, 0, 0);
    ACTIVE.store(false, Ordering::Release);
}

/// Invoked from `spawn_spot::player_ped_id_detour` on the live script thread.
pub fn on_script_tick(base: usize) {
    if !active() || base == 0 {
        return;
    }
    if IN_TICK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: executing on the live 1.0.2.1 script thread inside `PLAYER_PED_ID` detour.
        unsafe { step_locked(base) };
    }));
    IN_TICK.store(false, Ordering::Release);
    if res.is_err() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = guard.as_mut() {
                // SAFETY: restoring script camera/focus/ped state on the live script thread.
                unsafe { cleanup_camera_and_ped(base, s) };
                s.phase = Phase::Done;
            }
        }));
        mark_error("panic during bench_route tick");
    }
}

unsafe fn apply_conditions(base: usize, s: &mut State, zone: usize, t: f32) {
    let z = &s.route.zones[zone];
    while let Some(ev) = z.clock.get(s.clock_done) {
        if ev.at_sec > t {
            break;
        }
        let _ = unsafe {
            call_native(
                base,
                SET_CLOCK_TIME,
                &[u64::from(ev.hour), u64::from(ev.minute), u64::from(ev.second), 0],
            )
        };
        qa_remote::set_clock(ev.hour, ev.minute, ev.second);
        s.clock_done += 1;
    }
    while let Some(ev) = z.weather.get(s.weather_done) {
        if ev.at_sec > t {
            break;
        }
        if ev.hash != 0 {
            let _ = unsafe {
                call_native(
                    base,
                    SET_WEATHER_TYPE,
                    &[u64::from(ev.hash), 1, 0, 1, float_bits(0.0), 0, 0],
                )
            };
        }
        s.weather_done += 1;
    }
}

unsafe fn place_camera(
    base: usize,
    s: &mut State,
    pos: [f32; 3],
    pitch: f32,
    yaw: f32,
    dt: f32,
) -> [f32; 3] {
    let p = vector_cells(pos);
    let r = rot_cells(pitch, yaw);
    let _ = unsafe { call_native(base, SET_CAM_COORD, &[s.cam, p[0], p[1], 0]) };
    let _ = unsafe {
        call_native(
            base,
            SET_CAM_ROT,
            &[s.cam, r[0], r[1], ROT_ORDER_YAW_PITCH_ROLL, 0],
        )
    };
    let raw_vel = if dt > 0.0 && dt < 1.0 {
        [
            (pos[0] - s.at[0]) / dt,
            (pos[1] - s.at[1]) / dt,
            (pos[2] - s.at[2]) / dt,
        ]
    } else {
        [0.0; 3]
    };
    let vel = if raw_vel.iter().any(|v| !v.is_finite() || v.abs() > 150.0) {
        [0.0; 3]
    } else {
        raw_vel
    };
    s.at = pos;
    vel
}

pub(crate) unsafe fn query_rendered_cam_coord(base: usize) -> Option<[f32; 3]> {
    if let Some(cells) = unsafe { call_native(base, GET_FINAL_RENDERED_CAM_COORD, &[]) } {
        let pos = from_vector(cells);
        if pos.into_iter().all(f32::is_finite) {
            return Some(pos);
        }
    }
    crate::hooks::latest_camera().map(|c| [c.matrix[3][0], c.matrix[3][1], c.matrix[3][2]])
}

unsafe fn cam_flag(base: usize, native: Native, cam: u64) -> Option<bool> {
    if !is_valid_cam_handle(cam) {
        return Some(false);
    }
    unsafe { call_native(base, native, &[cam]) }.map(|r| r[0] & 0xFF != 0)
}

unsafe fn probe_camera(base: usize, s: &State, target: [f32; 3], rendered: Option<[f32; 3]>) -> CamDiag {
    CamDiag {
        thread_id: s.owner.unwrap_or(0),
        cam_handle: s.cam,
        exists: unsafe { cam_flag(base, DOES_CAM_EXIST, s.cam) },
        active: unsafe { cam_flag(base, IS_CAM_ACTIVE, s.cam) },
        rendering: unsafe { cam_flag(base, IS_CAM_RENDERING, s.cam) },
        rendered,
        target,
    }
}

unsafe fn create_camera(
    base: usize,
    s: &mut State,
    pos: [f32; 3],
    pitch: f32,
    yaw: f32,
) -> Result<(), &'static str> {
    let p = vector_cells(pos);
    let r = rot_cells(pitch, yaw);
    let raw_cam = unsafe {
        call_native(
            base,
            CREATE_CAMERA_WITH_PARAMS,
            &[
                SCRIPTED_CAMERA,
                p[0],
                p[1],
                r[0],
                r[1],
                float_bits(s.route.fov),
                1,
                ROT_ORDER_YAW_PITCH_ROLL,
            ],
        )
    }
    .map(|out| out[0]);
    s.cam = validate_created_cam(raw_cam)?;
    let _ = unsafe { call_native(base, SET_CAM_ACTIVE, &[s.cam, 1]) };
    let _ = unsafe { call_native(base, RENDER_SCRIPT_CAMS, &[1, 0, 0, 1, 0, 0]) };
    if s.ped != [0, 0] {
        let _ = unsafe { call_native(base, FREEZE_ENTITY_POSITION, &[s.ped[0], s.ped[1], 1]) };
    }
    Ok(())
}

unsafe fn reassert_camera(base: usize, s: &mut State, diag: &CamDiag, pitch: f32, yaw: f32) -> Result<(), &'static str> {
    s.reasserts = s.reasserts.saturating_add(1);
    let lost = !is_valid_cam_handle(s.cam) || diag.exists == Some(false);
    if lost && s.recreates < MAX_CAM_RECREATES {
        s.recreates += 1;
        eprintln!(
            "bench_route: script camera lost; recreating ({}/{MAX_CAM_RECREATES}): {}",
            s.recreates,
            diag.line()
        );
        unsafe { release_camera(base, s) };
        return unsafe { create_camera(base, s, diag.target, pitch, yaw) };
    }
    if s.reasserts < 4 || s.reasserts.is_power_of_two() {
        eprintln!("bench_route: re-asserting script camera #{}: {}", s.reasserts, diag.line());
    }
    let _ = unsafe { call_native(base, SET_CAM_ACTIVE, &[s.cam, 1]) };
    let _ = unsafe { call_native(base, RENDER_SCRIPT_CAMS, &[1, 0, 0, 1, 0, 0]) };
    Ok(())
}

unsafe fn watch_takeover(
    base: usize,
    s: &mut State,
    now: Instant,
    target: [f32; 3],
    [pitch, yaw]: [f32; 2],
    velocity: [f32; 3],
    rendered: Option<[f32; 3]>,
) -> bool {
    let err = rendered.map(|r| dist3(target, r));
    let rendering = unsafe { cam_flag(base, IS_CAM_RENDERING, s.cam) };
    let takeover = s.takeover.observe(err, rendering, s.now_sec(now));
    let was_taken = s.taken;
    s.update_focus(takeover == Takeover::Taken, target, velocity, |native, args| {
        let _ = unsafe { call_native(base, native, args) };
    });
    match takeover {
        Takeover::Taken => {
            if !was_taken {
                let diag = unsafe { probe_camera(base, s, target, rendered) };
                eprintln!("bench_route: script camera took over: {}", diag.line());
            }
            true
        }
        Takeover::Waiting => false,
        Takeover::Reassert => {
            let diag = unsafe { probe_camera(base, s, target, rendered) };
            if let Err(reason) = unsafe { reassert_camera(base, s, &diag, pitch, yaw) } {
                unsafe { mark_error_with_cleanup(base, s, reason) };
            }
            false
        }
        Takeover::Failed => {
            let diag = unsafe { probe_camera(base, s, target, rendered) };
            unsafe { mark_error_with_cleanup(base, s, &takeover_failure_reason(&diag)) };
            false
        }
    }
}

unsafe fn verify_orientation(
    base: usize,
    s: &mut State,
    zone: usize,
    t: f32,
    now: Instant,
    target: [f32; 2],
) {
    let prev = s.prev_rot_target.replace(target);
    if !s.taken {
        s.rot_watch = OrientationWatch::default();
        return;
    }
    let actual = unsafe { call_native(base, GET_CAM_ROT, &[s.cam, ROT_ORDER_YAW_PITCH_ROLL]) }
        .map_or([f32::NAN; 3], rot_deg_from_cells);
    let fault = orientation_fault(target, prev, actual);
    let now_sec = s.now_sec(now);
    let first_fault = fault.is_some() && s.rot_watch.bad_ticks == 0;
    if first_fault
        || s.rot_logged_at
            .is_none_or(|at| now_sec - at >= ROT_LOG_EVERY_SEC)
    {
        s.rot_logged_at = Some(now_sec);
        eprintln!(
            "bench_route: cam_rot zone {} '{}' t={t:.2}s {}",
            zone + 1,
            s.route.zones[zone].name,
            rot_line(target, actual),
        );
    }
    if s.rot_watch.observe(now_sec, fault.is_some()) {
        let reason = format!(
            "camera orientation invalid: {} in zone {} '{}': {}",
            fault.unwrap_or_default(),
            zone + 1,
            s.route.zones[zone].name,
            rot_line(target, actual),
        );
        unsafe { mark_error_with_cleanup(base, s, &reason) };
    }
}

unsafe fn enter_zone(base: usize, s: &mut State, zone: usize, now: Instant) {
    let first = s.route.zones[zone].points[0];
    let p0 = [first[1], first[2], first[3]];
    let pitch0 = first[4];
    let yaw0 = first[5];

    if !is_valid_cam_handle(s.cam)
        && let Err(reason) = unsafe { create_camera(base, s, p0, pitch0, yaw0) }
    {
        unsafe { mark_error_with_cleanup(base, s, reason) };
        return;
    }

    s.clock_done = 0;
    s.weather_done = 0;
    s.prev_target = None;
    s.adherence = ZoneAdherence::default();
    s.takeover = TakeoverWatch::default();
    s.rot_watch = OrientationWatch::default();
    s.rot_logged_at = None;
    s.prev_rot_target = None;
    s.update_focus(false, p0, [0.0; 3], |native, args| {
        let _ = unsafe { call_native(base, native, args) };
    });
    s.at = p0;

    unsafe {
        apply_conditions(base, s, zone, 0.0);
        let _ = place_camera(base, s, p0, pitch0, yaw0, 0.0);
    }

    let settle_sec = s.route.zones[zone].settle.unwrap_or(s.route.settle);
    qa_remote::set_route_state(qa_remote::ROUTE_SETTLE, zone as u32, 1000, 0);
    let diag = unsafe { probe_camera(base, s, p0, query_rendered_cam_coord(base)) };
    eprintln!(
        "bench_route: zone {} '{}' settle ({settle_sec:.1}s): {}",
        zone + 1,
        s.route.zones[zone].name,
        diag.line(),
    );
    s.phase = Phase::Settle {
        zone,
        started: now,
        settle_frames: 0,
        settled_sec: 0.0,
        untaken_since: Some(now),
        settle_sec,
        stream: StreamSettle::default(),
    };
}

unsafe fn finish_route(base: usize, s: &mut State, last_zone: u32, adherence: u32, frames: u32) {
    unsafe { cleanup_camera_and_ped(base, s) };
    qa_remote::set_route_state(qa_remote::ROUTE_DONE, last_zone, adherence, frames);
    s.phase = Phase::Done;
    ACTIVE.store(false, Ordering::Release);
}

unsafe fn elect_owner(base: usize, s: &mut State, now: Instant) -> bool {
    if s.owner.is_none() {
        let started = *s.election_started.get_or_insert(now);
        if now.duration_since(started) >= ELECTION_TIMEOUT {
            s.phase = Phase::Done;
            mark_error("script owner election timed out");
            return false;
        }
    }
    let Some(frame) = (unsafe { call_native(base, GET_FRAME_COUNT, &[]) }).map(|r| r[0] as u32) else {
        return false;
    };
    if s.last_frame == Some(frame) {
        return false;
    }
    let Some(thread) = (unsafe { call_native(base, GET_ID_OF_THIS_THREAD, &[]) })
        .map(|r| r[0] as u32)
        .filter(|t| (1..=0x7fff_ffff).contains(t))
    else {
        return false;
    };
    if !s.election.accepts(frame, thread) {
        return false;
    }
    s.frame_gap = frame_gap(s.last_frame, frame);
    s.last_frame = Some(frame);
    match s.owner {
        None => eprintln!("bench_route: script thread {thread} elected at frame {frame}"),
        Some(prev) if prev != thread => {
            eprintln!("bench_route: script thread {prev} went silent; thread {thread} elected at frame {frame}");
            s.owner = Some(thread);
            match owner_change_action(&s.phase) {
                OwnerChange::Keep => {}
                OwnerChange::RecreateCamera => {
                    let Phase::Settle { zone, .. } = s.phase else { return false };
                    unsafe {
                        cleanup_camera_and_ped(base, s);
                        enter_zone(base, s, zone, now);
                    }
                    return false;
                }
                OwnerChange::FailRoute => {
                    let reason = format!("script owner thread changed mid-zone ({prev} -> {thread})");
                    unsafe { mark_error_with_cleanup(base, s, &reason) };
                    return false;
                }
            }
        }
        Some(_) => {}
    }
    s.owner = Some(thread);
    s.election_started = None;
    true
}

unsafe fn step_locked(base: usize) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.as_mut() else {
        ACTIVE.store(false, Ordering::Release);
        return;
    };
    let now = Instant::now();
    if !unsafe { elect_owner(base, s, now) } {
        return;
    }
    let real_dt = now.duration_since(s.last_tick).as_secs_f32();
    s.last_tick = now;

    match s.phase {
        Phase::WaitWorld {
            shown_since,
            shown_frames,
        } => {
            let ped = unsafe { call_native(base, PLAYER_PED_ID, &[]) }
                .map_or([0, 0], |r| [r[0], r[1]]);
            let faded_in = unsafe { call_native(base, IS_SCREEN_FADED_IN, &[]) }
                .is_some_and(|r| r[0] & 0xFF != 0);
            if ped == [0, 0] || !faded_in {
                s.phase = Phase::WaitWorld {
                    shown_since: None,
                    shown_frames: 0,
                };
                qa_remote::set_route_state(qa_remote::ROUTE_WAIT_WORLD, 0, 1000, 0);
                return;
            }
            s.ped = ped;
            let since = match shown_since {
                Some(t0) => t0,
                None => {
                    eprintln!(
                        "bench_route: world shown; entering zone 1 in {:.1}s",
                        s.route.start
                    );
                    now
                }
            };
            let elapsed = sample_time(
                shown_frames,
                s.route.fixed_dt,
                now.duration_since(since).as_secs_f32(),
            );
            if elapsed >= s.route.start {
                unsafe { enter_zone(base, s, 0, now) };
            } else {
                s.phase = Phase::WaitWorld {
                    shown_since: Some(since),
                    shown_frames: shown_frames.saturating_add(1),
                };
                qa_remote::set_route_state(qa_remote::ROUTE_WAIT_WORLD, 0, 1000, shown_frames);
            }
        }
        Phase::Settle {
            zone,
            started,
            settle_frames,
            settled_sec,
            untaken_since,
            settle_sec,
            mut stream,
        } => {
            let first = s.route.zones[zone].points[0];
            let p0 = [first[1], first[2], first[3]];
            let velocity = unsafe { place_camera(base, s, p0, first[4], first[5], 0.0) };
            let rendered = unsafe { query_rendered_cam_coord(base) };
            rendered_camera_telemetry(rendered, 0.0, s.route.fov);
            qa_remote::set_route_state(qa_remote::ROUTE_SETTLE, zone as u32, 1000, settle_frames);
            let taken = unsafe { watch_takeover(base, s, now, p0, [first[4], first[5]], velocity, rendered) };
            if matches!(s.phase, Phase::Done) {
                return;
            }
            let wall = now.duration_since(started).as_secs_f32();
            unsafe { verify_orientation(base, s, zone, 0.0, now, [first[4], first[5]]) };
            if matches!(s.phase, Phase::Done) {
                return;
            }

            let settled_sec = unpaused(settled_sec, real_dt);
            let untaken_since = still_untaken(untaken_since, taken, now);
            let untaken_sec = untaken_since.map_or(0.0, |since| now.duration_since(since).as_secs_f32());
            let settled = s.settled(settle_frames, settled_sec, settle_sec);
            let ready = if s.route.fixed_dt.is_some() {
                settled
            } else {
                stream.ready(real_dt, now, settled, larp_gpu::texevents::made_count())
            };
            if ready {
                s.frames.clear();
                s.prev_target = Some(p0);
                s.adherence = ZoneAdherence::default();
                s.cadence = CadenceClock::default();
                s.fly_t = 0.0;
                s.zone_missed = 0;
                eprintln!(
                    "bench_route: zone {} '{}' start: settled {settled_sec:.1}s unpaused in {wall:.1}s",
                    zone + 1,
                    s.route.zones[zone].name,
                );
                tracing::info!(
                    zone = zone + 1,
                    name = %s.route.zones[zone].name,
                    stream_quiet_sec = stream.quiet_sec,
                    "bench_route: zone start"
                );
                s.phase = Phase::Fly {
                    zone,
                    started: now,
                    frame_idx: 0,
                };
            } else if s.settle_takeover_expired(untaken_sec, settle_sec) {
                let diag = unsafe { probe_camera(base, s, p0, rendered) };
                unsafe { mark_error_with_cleanup(base, s, &takeover_failure_reason(&diag)) };
            } else {
                s.phase = Phase::Settle {
                    zone,
                    started,
                    settle_frames: settle_frames.saturating_add(1),
                    settled_sec,
                    untaken_since,
                    settle_sec,
                    stream,
                };
            }
        }
        Phase::Fly {
            zone,
            started,
            frame_idx,
        } => {
            let wall_t = now.duration_since(started).as_secs_f32();
            let t = match s.route.fixed_dt {
                Some(_) => sample_time(frame_idx, s.route.fixed_dt, wall_t),
                None => s.cadence.advance(s.frame_gap, real_dt, wall_t),
            };
            let step_dt = t - std::mem::replace(&mut s.fly_t, t);
            s.zone_missed = s.zone_missed.saturating_add(s.frame_gap.saturating_sub(1));
            s.frames.push(real_dt * 1000.0);

            unsafe { apply_conditions(base, s, zone, t) };
            let (pos, pitch, yaw) = sample_path(&s.route.zones[zone].points, t);
            let velocity = unsafe { place_camera(base, s, pos, pitch, yaw, step_dt) };
            let rendered = unsafe { query_rendered_cam_coord(base) };
            let adherence = s
                .adherence
                .record(pos, s.prev_target, rendered.unwrap_or([f32::NAN; 3]));
            s.prev_target = Some(pos);

            rendered_camera_telemetry(rendered, dist3(velocity, [0.0; 3]), s.route.fov);
            qa_remote::set_route_state(qa_remote::ROUTE_FLY, zone as u32, adherence, frame_idx);
            let _ = unsafe { watch_takeover(base, s, now, pos, [pitch, yaw], velocity, rendered) };
            if matches!(s.phase, Phase::Done) {
                return;
            }
            unsafe { verify_orientation(base, s, zone, t, now, [pitch, yaw]) };
            if matches!(s.phase, Phase::Done) {
                return;
            }

            let next_frame = frame_idx.saturating_add(1);
            if t >= s.route.zones[zone].seconds {
                let (avg, low, worst, median, p99) = frame_numbers(&s.frames);
                eprintln!(
                    "bench_route: zone {} '{}' end: {} frames in {t:.2}s, {avg:.1} fps avg, 1% low {low:.1} fps, worst {worst:.1} ms, median {median:.1} ms, p99 {p99:.1} ms, adherence {adherence}/1000, {}",
                    zone + 1,
                    s.route.zones[zone].name,
                    s.frames.len(),
                    missed_frames_line(s.zone_missed, s.frames.len()),
                );
                s.all_missed = s.all_missed.saturating_add(s.zone_missed);
                tracing::info!(
                    zone = zone + 1,
                    name = %s.route.zones[zone].name,
                    frames = s.frames.len(),
                    adherence_permille = adherence,
                    avg_fps = avg,
                    low_1pct_fps = low,
                    "bench_route: zone end"
                );
                let done = std::mem::take(&mut s.frames);
                s.all_frames.extend(done);
                if zone + 1 < s.route.zones.len() {
                    unsafe { enter_zone(base, s, zone + 1, now) };
                } else {
                    let (avg, low, worst, median, p99) = frame_numbers(&s.all_frames);
                    let total_s: f32 = s.all_frames.iter().sum::<f32>() / 1000.0;
                    eprintln!(
                        "bench_route: finished: {} zones, {} frames in {total_s:.2}s, {avg:.1} fps avg, 1% low {low:.1} fps, worst {worst:.1} ms, median {median:.1} ms, p99 {p99:.1} ms, {}",
                        s.route.zones.len(),
                        s.all_frames.len(),
                        missed_frames_line(s.all_missed, s.all_frames.len()),
                    );
                    unsafe { finish_route(base, s, zone as u32, adherence, next_frame) };
                }
            } else {
                s.phase = Phase::Fly {
                    zone,
                    started,
                    frame_idx: next_frame,
                };
            }
        }
        Phase::Done => {}
    }
}

#[cfg(test)]
pub(crate) static ROUTE_GLOBALS: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_clean_route_with_fixed_dt_clock_weather_and_points() {
        let src = r#"
            # QA camera rail
            route downtown_rail
            fov 55
            fixed_dt 0.016666668
            settle 2.5

            zone vice_beach
            settle 1.5
            clock 12 30 45
            weather SUNNY
            point 0.0 100.0 200.0 15.0 -5.0 170.0
            point 10.0 150.0 200.0 25.0 5.0 -170.0

            zone night_rain 20.0
            clock 22 15 0
            weather RAIN
            p 0.0 -10.0 20.0 30.0 0.0 350.0
            p 20.0 10.0 40.0 30.0 0.0 10.0
        "#;
        let r = parse_route(src).expect("valid route");
        assert_eq!(r.name, "downtown_rail");
        assert_eq!(r.fov, 55.0);
        assert_eq!(r.settle, 2.5);
        assert!((r.fixed_dt.unwrap() - (1.0 / 60.0)).abs() < 1e-6);
        assert_eq!(r.zones.len(), 2);

        let z0 = &r.zones[0];
        assert_eq!(z0.name, "vice_beach");
        assert_eq!(z0.seconds, 10.0);
        assert_eq!(z0.settle, Some(1.5));
        assert_eq!(
            z0.clock,
            vec![ClockEvent { at_sec: 0.0, hour: 12, minute: 30, second: 45 }]
        );
        assert_eq!(
            z0.weather,
            vec![WeatherEvent { at_sec: 0.0, hash: larp_weather::brain::hash::SUNNY }]
        );

        let z1 = &r.zones[1];
        assert_eq!(z1.name, "night_rain");
        assert_eq!(z1.seconds, 20.0);
        assert_eq!(z1.settle, None);
        assert_eq!(
            z1.weather,
            vec![WeatherEvent { at_sec: 0.0, hash: larp_weather::brain::hash::RAIN }]
        );
    }

    #[test]
    fn weather_night_route_parses_with_every_condition_in_order() {
        use larp_weather::brain::hash::{CLEAR, RAIN, THUNDERSTORM};

        let r = parse_route(include_str!("bench_route/stability_weather_night_v1.route")).expect("valid route");
        assert_eq!((r.name.as_str(), r.start, r.settle, r.fov), ("stability_weather_night_v1", 10.0, 4.0, 55.0));
        let names: Vec<_> = r.zones.iter().map(|z| z.name.as_str()).collect();
        assert_eq!(names, [
            "highway_cars_noon",
            "downtown_day_to_night",
            "coast_beach_water_sand",
            "port_harbor_boats",
            "urban_night_flicker",
            "balcony_ferns_foliage",
            "downtown_rt_mirrors",
            "overlook_sun_shadow",
            "nightclub_nine1nine_vault",
        ]);
        let conditions: Vec<_> = r
            .zones
            .iter()
            .map(|z| {
                let clock: Vec<_> = z.clock.iter().map(|c| (c.at_sec, c.hour, c.minute, c.second)).collect();
                let weather: Vec<_> = z.weather.iter().map(|w| (w.at_sec, w.hash)).collect();
                (z.seconds, clock, weather)
            })
            .collect();
        let at = |seconds, hour, minute, weather| (seconds, vec![(0.0, hour, minute, 0)], vec![(0.0, weather)]);
        assert_eq!(conditions, [
            at(16.0, 12, 0, RAIN),
            (16.0, vec![(0.0, 12, 0, 0), (8.0, 21, 30, 0)], vec![(0.0, RAIN), (8.0, THUNDERSTORM)]),
            at(18.0, 12, 0, RAIN),
            at(14.0, 5, 0, CLEAR),
            at(12.0, 21, 30, THUNDERSTORM),
            at(10.0, 12, 0, RAIN),
            at(10.0, 21, 30, THUNDERSTORM),
            at(10.0, 5, 0, CLEAR),
            at(14.0, 22, 30, RAIN),
        ]);
        assert!(r.zones.iter().flat_map(|z| &z.points).all(|p| (-15.0..=-5.0).contains(&p[4])));
    }

    #[test]
    fn parse_frontier_alias_format_and_reject_invalid_routes() {
        let frontier = "\
            route test\n\
            start 5\n\
            zone a 60 # one\n\
            hold 30\n\
            clock 30 22\n\
            clock 0 12\n\
            weather 0 1632247697\n\
            p 0 1 2 3 0 170\n\
            p 60 11 2 3 0 -170\n";
        let r = parse_route(frontier).expect("frontier format parses");
        assert_eq!((r.name.as_str(), r.start, r.zones.len()), ("test", 5.0, 1));
        assert_eq!(r.zones[0].settle, Some(30.0));
        assert_eq!(r.zones[0].clock.len(), 2);
        assert_eq!(r.zones[0].clock[0].hour, 12);
        assert_eq!(r.zones[0].clock[1].hour, 22);
        assert_eq!(r.zones[0].weather[0].hash, larp_weather::brain::hash::SUNNY);

        assert!(parse_route("").is_err());
        assert!(parse_route("zone a 60\npoint 0 1 2 3 0 0\n").is_err());
        assert!(parse_route("point 0 1 2 3 0 0\n").is_err());
        assert!(parse_route("zone a\npoint 5 0 0 0 0 0\npoint 2 1 1 1 0 0\n").is_err());
        assert!(parse_route("fixed_dt 0\nzone a\npoint 0 0 0 0 0 0\npoint 1 1 0 0 0 0\n").is_err());
    }

    #[test]
    fn weather_joaat_matches_known_1021_hashes() {
        assert_eq!(parse_weather_hash("SUNNY").unwrap(), larp_weather::brain::hash::SUNNY);
        assert_eq!(parse_weather_hash("clear").unwrap(), larp_weather::brain::hash::CLEAR);
        assert_eq!(parse_weather_hash("Clouds").unwrap(), larp_weather::brain::hash::CLOUDS);
        assert_eq!(parse_weather_hash("OVERCAST").unwrap(), larp_weather::brain::hash::OVERCAST);
        assert_eq!(parse_weather_hash("rain").unwrap(), larp_weather::brain::hash::RAIN);
        assert_eq!(parse_weather_hash("thunder").unwrap(), larp_weather::brain::hash::THUNDER);
        assert_eq!(
            parse_weather_hash("thunderstorm").unwrap(),
            larp_weather::brain::hash::THUNDERSTORM
        );
        assert_eq!(parse_weather_hash("0x614A1F91").unwrap(), larp_weather::brain::hash::SUNNY);
        assert_eq!(parse_weather_hash("1632247697").unwrap(), larp_weather::brain::hash::SUNNY);
    }

    fn smoothstep(k: f32) -> f32 {
        k * k * (3.0 - 2.0 * k)
    }

    fn yaw_pts(keys: &[(f32, f32, f32)]) -> Vec<[f32; 6]> {
        keys.iter()
            .map(|&(t, pitch, yaw)| [t, 0.0, 0.0, 0.0, pitch, yaw])
            .collect()
    }

    fn unwrap_series(yaws: &[f32]) -> Vec<f32> {
        let mut out = vec![yaws[0]];
        for w in yaws.windows(2) {
            out.push(out.last().unwrap() + shortest_arc_deg(w[0], w[1]));
        }
        out
    }

    #[test]
    fn shortest_arc_yaw_interpolation_wraps_cleanly() {
        let pts = [
            [0.0, 0.0, 0.0, 10.0, -10.0, 170.0],
            [10.0, 100.0, 0.0, 20.0, 10.0, -170.0],
        ];
        let (pos, pitch, yaw) = sample_path(&pts, 5.0);
        assert!((pos[0] - 50.0).abs() < 1e-4);
        assert!((pos[2] - 15.0).abs() < 1e-4);
        assert!(pitch.abs() < 1e-4);
        assert!(shortest_arc_deg(yaw, 180.0).abs() < 1e-3, "got yaw={yaw}");
        for i in 0..=100 {
            let (_, _, y) = sample_path(&pts, i as f32 * 0.1);
            assert!(
                y >= 170.0 - 1e-3 || y <= -170.0 + 1e-3,
                "yaw {y} left the 20 deg arc through 180"
            );
        }

        let pts2 = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 350.0],
            [2.0, 0.0, 0.0, 0.0, 0.0, 10.0],
        ];
        let (_, _, yaw2) = sample_path(&pts2, 1.0);
        assert!(yaw2.abs() < 1e-3, "got yaw2={yaw2}");
        let (_, _, yaw2q) = sample_path(&pts2, 0.5);
        assert!(
            (yaw2q - (-10.0 + 20.0 * smoothstep(0.25))).abs() < 1e-3,
            "got yaw2q={yaw2q}"
        );

        let pts3 = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
            [2.0, 0.0, 0.0, 0.0, 0.0, 350.0],
        ];
        let (_, _, yaw3) = sample_path(&pts3, 1.0);
        assert!(yaw3.abs() < 1e-3, "got yaw3={yaw3}");
    }

    #[test]
    fn sampled_yaw_always_lands_in_half_open_degree_range() {
        let pts = yaw_pts(&[(0.0, -8.0, 170.0), (4.0, -8.0, -175.0), (8.0, -8.0, -160.0)]);
        let mut prev = None;
        for i in 0..=800 {
            let (_, _, y) = sample_path(&pts, i as f32 * 0.01);
            assert!((-180.0..180.0).contains(&y), "yaw {y} out of range");
            if let Some(p) = prev {
                let step = shortest_arc_deg(p, y);
                assert!((0.0..0.2).contains(&step), "step {step} at sample {i}");
            }
            prev = Some(y);
        }
        assert!(shortest_arc_deg(sample_path(&pts, 8.0).2, -160.0).abs() < 1e-3);
    }

    #[test]
    fn two_key_pan_eases_with_peak_rate_one_and_a_half_times_average() {
        let pts = yaw_pts(&[(0.0, -6.0, 0.0), (10.0, -12.0, 30.0)]);
        let dt = 0.01;
        let mut peak: f32 = 0.0;
        for i in 0..1_000 {
            let t = i as f32 * dt;
            let (_, p0, y0) = sample_path(&pts, t);
            let (_, p1, y1) = sample_path(&pts, t + dt);
            peak = peak.max(shortest_arc_deg(y0, y1) / dt);
            assert!(p1 <= p0 + 1e-5, "pitch reversed at t={t}");
            assert!((-12.0 - 1e-4..=-6.0 + 1e-4).contains(&p0));
        }
        assert!((peak - 4.5).abs() < 0.02, "peak {peak} deg/s");
        assert!(sample_path(&pts, 0.0).2.abs() < 1e-5);
        assert!((sample_path(&pts, 10.0).2 - 30.0).abs() < 1e-4);
    }

    #[test]
    fn monotone_keys_never_overshoot_and_holds_stay_flat() {
        let pts = yaw_pts(&[
            (0.0, -6.0, 0.0),
            (2.0, -6.0, 2.0),
            (4.0, -6.0, 20.0),
            (6.0, -6.0, 20.0),
            (8.0, -6.0, 21.0),
        ]);
        let mut prev = f32::MIN;
        for i in 0..=800 {
            let t = i as f32 * 0.01;
            let (_, pitch, y) = sample_path(&pts, t);
            assert!((pitch + 6.0).abs() < 1e-5);
            assert!(y >= prev - 1e-4, "yaw reversed at t={t}: {prev} -> {y}");
            assert!((-1e-4..=21.0 + 1e-4).contains(&y), "overshoot {y} at t={t}");
            if (4.0..=6.0).contains(&t) {
                assert!((y - 20.0).abs() < 1e-4, "hold drifted to {y} at t={t}");
            }
            prev = y;
        }
    }

    #[test]
    fn evenly_spaced_keys_pan_at_constant_rate_between_interior_keys() {
        let pts = yaw_pts(&[
            (0.0, -5.0, 0.0),
            (2.0, -5.0, 6.0),
            (4.0, -5.0, 12.0),
            (6.0, -5.0, 18.0),
        ]);
        for i in 0..=200 {
            let t = 2.0 + i as f32 * 0.01;
            let (_, _, y) = sample_path(&pts, t);
            assert!((y - 3.0 * t).abs() < 1e-3, "yaw {y} at t={t}");
        }
    }

    #[test]
    fn interpolation_follows_unwrapped_path_across_many_wraps() {
        let yaws = [-150.0, 150.0, 90.0, 30.0, -30.0, -90.0];
        let keys: Vec<_> = yaws
            .iter()
            .enumerate()
            .map(|(i, &y)| (i as f32, 0.0, y))
            .collect();
        let pts = yaw_pts(&keys);
        let unwrapped = unwrap_series(&yaws);
        for (i, &u) in unwrapped.iter().enumerate() {
            let (_, _, y) = sample_path(&pts, i as f32);
            assert!(shortest_arc_deg(u, y).abs() < 1e-3);
        }
        let mut prev = sample_path(&pts, 0.0).2;
        for i in 1..=500 {
            let (_, _, y) = sample_path(&pts, i as f32 * 0.01);
            assert!(
                shortest_arc_deg(prev, y) <= 1e-4,
                "turned the long way at sample {i}"
            );
            prev = y;
        }
    }

    #[test]
    fn fixed_dt_advances_deterministically_by_n_times_dt() {
        let dt = 1.0 / 60.0;
        let pts = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 60.0, 0.0, 0.0, 0.0, 90.0],
        ];
        for n in 0u32..=60 {
            let t = sample_time(n, Some(dt), 999.0);
            assert!((t - (n as f32) * dt).abs() < 1e-6);
            let (pos, _, yaw) = sample_path(&pts, t);
            assert!((pos[0] - (n as f32)).abs() < 1e-3);
            assert!((yaw - 90.0 * smoothstep(t)).abs() < 1e-2, "n={n} yaw={yaw}");
        }
        assert!((sample_time(500, None, 2.75) - 2.75).abs() < 1e-6);
    }

    #[test]
    fn rotation_cells_carry_radians_in_engine_axis_order() {
        let cells = rot_cells(-10.0, 165.5);
        let [x, y, z] = from_vector([cells[0], cells[1], 0, 0]);
        assert!((x - (-0.174_532_9)).abs() < 1e-6, "pitch cell {x}");
        assert_eq!(y, 0.0);
        assert!((z - 2.888_520_5).abs() < 1e-5, "yaw cell {z}");
        assert_eq!(
            cells,
            vector_cells([(-10.0f32).to_radians(), 0.0, 165.5f32.to_radians()])
        );
        let back = rot_deg_from_cells([cells[0], cells[1], 0, 0]);
        assert!((back[0] + 10.0).abs() < 1e-4 && back[1] == 0.0 && (back[2] - 165.5).abs() < 1e-4);
        for deg in [-24.7f32, -15.0, -5.0, 0.0] {
            let c = rot_cells(deg, 0.0);
            let [px, _, _] = from_vector([c[0], c[1], 0, 0]);
            assert_eq!(px, deg.to_radians(), "pitch {deg} deg packed as {px}");
        }
    }

    fn readback_deg(rad: [f32; 3]) -> [f32; 3] {
        let c = vector_cells(rad);
        rot_deg_from_cells([c[0], c[1], 0, 0])
    }

    #[test]
    fn degree_values_fed_as_radians_are_caught_by_readback() {
        let upside_down = readback_deg([0.5752, std::f32::consts::PI, std::f32::consts::PI]);
        let fault = orientation_fault([-10.0, -4.195], None, upside_down)
            .expect("upside-down camera passed");
        assert!(fault.contains("roll"), "{fault}");

        let sky = readback_deg([0.4327, 0.0, 0.0]);
        let fault =
            orientation_fault([-24.7, 70.0], Some([-24.7, 69.9]), sky).expect("sky camera passed");
        assert!(fault.contains("view error"), "{fault}");

        let good = readback_deg([(-10.0f32).to_radians(), 0.0, 2.888_520_5]);
        assert_eq!(orientation_fault([-10.0, 165.5], None, good), None);
    }

    #[test]
    fn orientation_fault_checks_pitch_roll_error_and_finite() {
        assert_eq!(
            orientation_fault([-6.0, 179.5], None, [-6.0, 0.0, -179.8]),
            None
        );
        assert_eq!(
            orientation_fault([-6.0, 10.0], None, [-6.5, 2.0, 25.0]),
            None
        );
        let f = orientation_fault([85.0, 0.0], None, [85.0, 0.0, 0.0]).unwrap();
        assert!(f.contains("pitch"), "{f}");
        let f = orientation_fault([-80.0, 0.0], None, [-80.5, 0.0, 0.0]).unwrap();
        assert!(f.contains("pitch"), "{f}");
        let f = orientation_fault([0.0, 0.0], None, [0.0, 46.0, 0.0]).unwrap();
        assert!(f.contains("roll"), "{f}");
        let f = orientation_fault([0.0, 0.0], None, [0.0, f32::NAN, 0.0]).unwrap();
        assert!(f.contains("unreadable"), "{f}");
        let f = orientation_fault([-10.0, 0.0], None, [-10.0, 0.0, 25.0]).unwrap();
        assert!(f.contains("view error"), "{f}");
        let f = orientation_fault([-10.0, 0.0], None, [-35.0, 0.0, 0.0]).unwrap();
        assert!(f.contains("view error"), "{f}");
    }

    #[test]
    fn orientation_fault_tolerates_one_tick_readback_lag() {
        let actual = [-10.0, 0.0, 15.0];
        assert!(orientation_fault([-10.0, 40.0], None, actual).is_some());
        assert_eq!(
            orientation_fault([-10.0, 40.0], Some([-10.0, 15.0]), actual),
            None
        );
        assert!(orientation_fault([-10.0, 40.0], Some([-10.0, 70.0]), actual).is_some());
    }

    #[test]
    fn view_error_is_great_circle_angle_between_forward_vectors() {
        assert!((view_error_deg([0.0, 0.0], [0.0, 90.0]) - 90.0).abs() < 1e-3);
        assert!((view_error_deg([0.0, 0.0], [0.0, 180.0]) - 180.0).abs() < 1e-3);
        assert!((view_error_deg([-10.0, 0.0], [10.0, 0.0]) - 20.0).abs() < 1e-3);
        assert!((view_error_deg([0.0, 179.0], [0.0, -179.0]) - 2.0).abs() < 1e-3);
        assert!(view_error_deg([89.0, 0.0], [89.0, 90.0]) < 2.0);
    }

    #[test]
    fn orientation_watch_needs_three_ticks_over_a_quarter_second() {
        let mut w = OrientationWatch::default();
        assert!(!w.observe(0.0, true));
        assert!(!w.observe(0.1, true));
        assert!(!w.observe(0.2, true));
        assert!(w.observe(0.3, true));

        let mut w = OrientationWatch::default();
        assert!(!w.observe(0.0, true));
        assert!(!w.observe(0.5, true));
        assert!(w.observe(0.6, true));

        let mut w = OrientationWatch::default();
        assert!(!w.observe(0.0, true));
        assert!(!w.observe(0.1, true));
        assert!(!w.observe(0.2, false));
        assert!(!w.observe(0.3, true));
        assert!(!w.observe(0.4, true));
        assert!(!w.observe(0.5, true));
        assert!(w.observe(0.6, true));
    }

    #[test]
    fn rot_line_reports_target_and_actual_in_degrees() {
        let line = rot_line([-10.0, 165.5], [-10.04, 0.0, 165.46]);
        assert!(
            line.starts_with(
                "rot_target_deg=(-10.0,0.0,165.5) rot_actual_deg=(-10.0,0.0,165.5) err_deg="
            ),
            "{line}"
        );
    }

    #[test]
    fn cadence_clock_smooths_jittered_ticks() {
        let mut c = CadenceClock::default();
        let mut wall = 0.0;
        let mut ts = Vec::new();
        for i in 0..600 {
            let dt = if i % 2 == 0 { 0.010 } else { 0.0233 };
            wall += dt;
            ts.push(c.advance(1, dt, wall));
        }
        let steps: Vec<f32> = ts.windows(2).map(|w| w[1] - w[0]).collect();
        let tail = &steps[300..];
        let lo = tail.iter().cloned().fold(f32::MAX, f32::min);
        let hi = tail.iter().cloned().fold(f32::MIN, f32::max);
        assert!(
            hi - lo < 0.0045,
            "step spread {lo}..{hi} vs raw 0.010..0.0233"
        );
        assert!(
            (ts.last().unwrap() - wall).abs() < 0.02,
            "drifted {} vs {wall}",
            ts.last().unwrap()
        );
    }

    #[test]
    fn cadence_clock_counts_missed_frames_and_stays_monotone() {
        let mut c = CadenceClock::default();
        let mut wall = 0.0;
        let mut prev = 0.0;
        for _ in 0..240 {
            wall += 1.0 / 60.0;
            prev = c.advance(1, 1.0 / 60.0, wall);
        }
        wall += 2.0 / 60.0;
        let t = c.advance(2, 2.0 / 60.0, wall);
        assert!(
            ((t - prev) - 2.0 / 60.0).abs() < 0.002,
            "double step {}",
            t - prev
        );

        wall += 0.25;
        let hitch = c.advance(1, 0.25, wall);
        assert!(hitch > t && hitch - t < 0.1, "hitch step {}", hitch - t);
        let mut last = hitch;
        for _ in 0..120 {
            wall += 1.0 / 60.0;
            let next = c.advance(1, 1.0 / 60.0, wall);
            assert!(next >= last);
            last = next;
        }
        assert!(
            (last - wall).abs() < 0.01,
            "did not reconverge: {last} vs {wall}"
        );

        let back = c.advance(1, 1.0 / 60.0, last - 5.0);
        assert!(back >= last);
        let first = CadenceClock::default().advance(1, f32::NAN, f32::NAN);
        assert!((first - 1.0 / 60.0).abs() < 1e-6);
    }

    #[test]
    fn frame_gap_counts_skipped_engine_frames() {
        assert_eq!(frame_gap(None, 500), 1);
        assert_eq!(frame_gap(Some(499), 500), 1);
        assert_eq!(frame_gap(Some(497), 500), 3);
        assert_eq!(frame_gap(Some(500), 500), 1);
        assert_eq!(frame_gap(Some(u32::MAX), 1), 2);
        assert_eq!(frame_gap(Some(10), 1_000_000), MAX_FRAME_GAP);
        assert_eq!(missed_frames_line(5, 95), "missed_frames 5/100 (5.0%)");
        assert_eq!(missed_frames_line(0, 0), "missed_frames 0/0 (0.0%)");
    }

    #[test]
    fn adherence_permille_math_tolerates_pipeline_lag_and_penalizes_drift() {
        let target = [100.0, 200.0, 30.0];
        let prev = [98.0, 200.0, 30.0];

        // Exact match -> 1000.
        assert_eq!(frame_adherence_permille(target, Some(prev), target), 1000);
        // Within 0.25m tolerance -> 1000.
        assert_eq!(frame_adherence_permille(target, None, [100.2, 200.0, 30.0]), 1000);
        // 1-frame render lag matching previous target -> 1000.
        assert_eq!(frame_adherence_permille(target, Some(prev), prev), 1000);
        // Halfway drift (0.25 + 2.5 = 2.75m) -> 500.
        assert_eq!(frame_adherence_permille(target, None, [102.75, 200.0, 30.0]), 500);
        // Hijacked far away (>= 5.25m) -> 0.
        assert_eq!(frame_adherence_permille(target, Some(prev), [120.0, 200.0, 30.0]), 0);
        // Non-finite -> 0.
        assert_eq!(frame_adherence_permille(target, None, [f32::NAN, 0.0, 0.0]), 0);

        // Running average across 10 frames: 9 perfect + 1 hijacked = 900.
        let mut tracker = ZoneAdherence::default();
        for _ in 0..9 {
            tracker.record(target, None, target);
        }
        assert_eq!(tracker.record(target, None, [500.0, 0.0, 0.0]), 900);
    }

    #[test]
    fn frame_numbers_computes_avg_low_median_p99_and_worst() {
        let mut frames = vec![10.0_f32; 198];
        frames.extend([50.0, 50.0]);
        let (avg, low, worst, median, p99) = frame_numbers(&frames);
        assert!((avg - 200.0 * 1000.0 / 2080.0).abs() < 0.01);
        assert!((low - 20.0).abs() < 0.01);
        assert!((worst - 50.0).abs() < 0.01);
        assert!((median - 10.0).abs() < 0.01);
        assert!((p99 - 10.0).abs() < 0.01);
    }

    #[test]
    fn parse_route_strips_utf8_bom() {
        let src = "\u{feff}route bom_route\nzone z0\npoint 0 1 2 3 0 0\npoint 5 4 5 6 0 90\n";
        let r = parse_route(src).expect("BOM-prefixed route must parse");
        assert_eq!(r.name, "bom_route");
        assert_eq!(r.zones.len(), 1);
        assert_eq!(r.zones[0].name, "z0");
        assert!((r.zones[0].seconds - 5.0).abs() < 1e-4);
    }

    #[test]
    fn parse_route_accepts_float_clock_values() {
        let src = r#"
            route float_clock_route
            zone z0
            clock 12.0
            clock 2.5 18.0
            clock 20.0 30.0 45.0
            clock 4.0 23.0 59.0 15.0
            point 0 0 0 0 0 0
            point 6 10 0 0 0 0
        "#;
        let r = parse_route(src).expect("float clock values must parse");
        let clocks = &r.zones[0].clock;
        assert_eq!(clocks.len(), 4);
        assert_eq!((clocks[0].hour, clocks[0].minute, clocks[0].second), (12, 0, 0));
        assert_eq!((clocks[1].hour, clocks[1].minute, clocks[1].second), (20, 30, 45));
        assert!((clocks[2].at_sec - 2.5).abs() < 1e-4);
        assert_eq!((clocks[2].hour, clocks[2].minute, clocks[2].second), (18, 0, 0));
        assert!((clocks[3].at_sec - 4.0).abs() < 1e-4);
        assert_eq!((clocks[3].hour, clocks[3].minute, clocks[3].second), (23, 59, 15));
        // Non-integral fractional clock hour must still be rejected.
        let bad_src = "zone z0\nclock 12.5\npoint 0 0 0 0 0 0\npoint 1 1 0 0 0 0\n";
        assert!(parse_route(bad_src).is_err());
    }

    fn one_zone_state() -> State {
        let route = parse_route("zone z0\npoint 0 1 2 3 0 0\npoint 2 4 5 6 0 0\n").unwrap();
        let mut s = State::new(route);
        s.ped = [1, 2];
        s
    }

    #[test]
    fn cam_create_failure_sets_route_error_and_cleans_state() {
        let _globals = ROUTE_GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        assert!(validate_created_cam(None).is_err());
        assert!(validate_created_cam(Some(0)).is_err());
        assert!(validate_created_cam(Some(u64::from(u32::MAX))).is_err());
        assert!(validate_created_cam(Some(u64::MAX)).is_err());
        assert!(validate_created_cam(Some((-7i32) as u32 as u64)).is_err());
        assert_eq!(validate_created_cam(Some(42)), Ok(42));

        let mut s = one_zone_state();
        ACTIVE.store(true, Ordering::Release);
        qa_remote::set_route_state(qa_remote::ROUTE_WAIT_WORLD, 0, 1000, 0);
        unsafe { enter_zone(0, &mut s, 0, Instant::now()) };
        assert!(!active(), "cam-create failure must disable bench_route");
        assert_eq!(qa_remote::route_phase(), qa_remote::ROUTE_ERROR);
        assert!(matches!(s.phase, Phase::Done));
        assert_eq!(s.cam, 0);
    }

    #[test]
    fn cam_handle_masks_upper_32_bits_like_frontier() {
        assert_eq!(cam_handle(0xDEAD_BEEF_0000_002A), 0x2A);
        assert_eq!(validate_created_cam(Some(0xDEAD_BEEF_0000_002A)), Ok(0x2A));
        assert_eq!(validate_created_cam(Some(0x0000_0001_7FFF_FFFF)), Ok(0x7FFF_FFFF));
        assert!(validate_created_cam(Some(0xFFFF_FFFF_0000_0000)).is_err());
        assert!(validate_created_cam(Some(0x1234_5678_FFFF_FFFF)).is_err());
        assert!(!is_valid_cam_handle(0x1_0000_002A));
        assert!(is_valid_cam_handle(0x2A));
    }

    #[test]
    fn election_ignores_transient_scripts_and_follows_the_persistent_owner() {
        let mut election = Election::default();
        for f in 0..60 {
            assert!(!election.accepts(f, 10));
            if f % 2 == 0 {
                assert!(!election.accepts(f, 11));
            }
            if f == 7 {
                assert!(!election.accepts(f, 99));
            }
        }
        assert!(!election.accepts(60, 11));
        assert!(election.accepts(60, 10));
        for f in 61..150 {
            assert!(!election.accepts(f, 11), "frame {f}");
            assert!(!election.accepts(f, 99), "frame {f}");
            assert!(election.accepts(f, 10), "frame {f}");
        }
    }

    #[test]
    fn election_replaces_an_owner_silent_for_ninety_frames() {
        let mut election = Election::default();
        for f in 0..=60 {
            let _ = election.accepts(f, 10);
        }
        assert!(election.accepts(60, 10));
        for f in 61..150 {
            assert!(!election.accepts(f, 11), "frame {f}");
        }
        for f in 150..210 {
            assert!(!election.accepts(f, 11), "frame {f}");
        }
        assert!(election.accepts(210, 11));
        assert!(election.accepts(211, 11));
        assert!(!election.accepts(211, 10));
    }

    #[test]
    fn election_times_out_thirty_seconds_after_the_first_tick_without_an_owner() {
        let _globals = ROUTE_GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = one_zone_state();
        // Route loading can precede the first script tick by more than the timeout.
        let start = s.epoch + Duration::from_secs(60);
        ACTIVE.store(true, Ordering::Release);
        qa_remote::set_route_state(qa_remote::ROUTE_WAIT_WORLD, 0, 1000, 0);

        // A zero base makes the native frame counter unavailable.
        assert!(!unsafe { elect_owner(0, &mut s, start) });
        assert_eq!(s.election_started, Some(start));
        let before_deadline = start + Duration::from_millis(29_999);
        assert!(!unsafe { elect_owner(0, &mut s, before_deadline) });
        assert!(active());
        assert_eq!(qa_remote::route_phase(), qa_remote::ROUTE_WAIT_WORLD);

        let deadline = start + Duration::from_secs(30);
        assert!(!unsafe { elect_owner(0, &mut s, deadline) });
        assert!(!active());
        assert_eq!(qa_remote::route_phase(), qa_remote::ROUTE_ERROR);
        assert!(matches!(s.phase, Phase::Done));
    }

    #[test]
    fn owner_change_recreates_in_settle_and_fails_mid_flight() {
        let now = Instant::now();
        assert_eq!(
            owner_change_action(&Phase::WaitWorld { shown_since: None, shown_frames: 0 }),
            OwnerChange::Keep
        );
        assert_eq!(owner_change_action(&Phase::Done), OwnerChange::Keep);
        assert_eq!(
            owner_change_action(&Phase::Settle { zone: 0, started: now, settle_frames: 0, settled_sec: 0.0, untaken_since: Some(now), settle_sec: 3.0, stream: StreamSettle::default() }),
            OwnerChange::RecreateCamera
        );
        assert_eq!(
            owner_change_action(&Phase::Fly { zone: 0, started: now, frame_idx: 5 }),
            OwnerChange::FailRoute
        );
    }

    #[test]
    fn takeover_watch_reasserts_then_fails_when_stuck_far_for_two_seconds() {
        let mut w = TakeoverWatch::default();
        assert_eq!(w.observe(Some(9_000.0), None, 0.0), Takeover::Reassert);
        assert_eq!(w.observe(Some(9_000.0), None, 0.1), Takeover::Waiting);
        assert_eq!(w.observe(Some(9_000.0), None, 0.3), Takeover::Reassert);
        assert_eq!(w.observe(Some(9_000.0), None, 1.99), Takeover::Reassert);
        assert_eq!(w.observe(Some(9_000.0), None, 2.0), Takeover::Failed);

        let mut unreadable = TakeoverWatch::default();
        assert_eq!(unreadable.observe(None, None, 0.0), Takeover::Reassert);
        assert_eq!(unreadable.observe(Some(f32::NAN), None, 1.0), Takeover::Reassert);
        assert_eq!(unreadable.observe(None, None, 2.5), Takeover::Failed);
    }

    #[test]
    fn takeover_watch_accepts_a_late_takeover_and_never_fails_inside_fifty_metres() {
        let mut w = TakeoverWatch::default();
        assert_eq!(w.observe(Some(9_000.0), None, 0.0), Takeover::Reassert);
        assert_eq!(w.observe(Some(24.9), None, 1.5), Takeover::Taken);
        assert_eq!(w.observe(Some(9_000.0), None, 1.6), Takeover::Reassert);
        assert_eq!(w.observe(Some(9_000.0), None, 3.5), Takeover::Reassert);
        assert_eq!(w.observe(Some(9_000.0), None, 3.7), Takeover::Failed);

        let mut near = TakeoverWatch::default();
        for i in 0..100 {
            assert_ne!(near.observe(Some(40.0), None, i as f32 * 0.1), Takeover::Failed);
        }
        assert_eq!(near.observe(Some(0.5), None, 10.0), Takeover::Taken);
    }

    #[test]
    fn focus_waits_for_takeover_and_clears_when_the_script_camera_stops_rendering() {
        let mut s = one_zone_state();
        let mut calls = Vec::new();
        let mut record = |native: Native, args: &[u64]| calls.push((native.rva, args.to_vec()));
        let pos = [1.0, 2.0, 3.0];
        let vel = [4.0, 5.0, 6.0];

        // The gameplay camera is nearby throughout, even when the script camera is off.
        for (now, rendering, expected) in [
            (0.0, false, Takeover::Reassert),
            (0.1, true, Takeover::Taken),
            (0.2, false, Takeover::Reassert),
            (0.3, false, Takeover::Waiting),
        ] {
            let takeover = s.takeover.observe(Some(5.0), Some(rendering), now);
            assert_eq!(takeover, expected);
            s.update_focus(takeover == Takeover::Taken, pos, vel, &mut record);
            assert_eq!(s.taken, rendering);
        }
        let p = vector_cells(pos);
        let v = vector_cells(vel);
        assert_eq!(
            calls,
            vec![
                (SET_FOCUS_POS_AND_VEL.rva, vec![p[0], p[1], v[0], v[1]]),
                (CLEAR_FOCUS.rva, vec![]),
            ],
        );
    }

    #[test]
    fn fixed_dt_settle_can_keep_counting_frames_past_the_takeover_deadline() {
        let mut s = one_zone_state();
        s.route.fixed_dt = Some(1.0 / 60.0);
        let settle_sec = 3.0;
        let wall = 20.0;
        assert!(sample_time(60, s.route.fixed_dt, wall) < settle_sec);
        assert!(s.settle_takeover_expired(wall, settle_sec));
        s.taken = true;
        assert!(!s.settle_takeover_expired(wall, settle_sec));
        assert!(sample_time(181, s.route.fixed_dt, wall) >= settle_sec);
        for settled_sec in [0.0, 20.0] {
            assert!(!s.settled(179, settled_sec, settle_sec), "{settled_sec}");
            assert!(s.settled(181, settled_sec, settle_sec), "{settled_sec}");
        }
    }

    fn settle(ticks: impl IntoIterator<Item = f32>, settle_sec: f32) -> Option<(u32, f32)> {
        let mut s = one_zone_state();
        s.taken = true;
        let (mut settled_sec, mut wall) = (0.0, 0.0);
        for (frame, tick) in (0..).zip(ticks) {
            wall += tick;
            settled_sec = unpaused(settled_sec, tick);
            if s.settled(frame, settled_sec, settle_sec) {
                return Some((frame, wall));
            }
        }
        None
    }

    #[test]
    fn stream_settle_counts_running_ticks_without_new_textures() {
        let now = Instant::now();
        let mut stream = StreamSettle::default();
        assert!(!stream.ready(0.1, now, true, 100));
        for _ in 0..4 {
            assert!(!stream.ready(0.1, now, true, 100));
        }
        assert!(!stream.ready(1.0, now, true, 100));
        assert!(!stream.ready(0.1, now, true, 101));
        for _ in 0..4 {
            assert!(!stream.ready(0.1, now, true, 101));
        }
        assert!(stream.ready(0.1, now, true, 101));
    }

    #[test]
    fn stream_settle_bounds_the_extra_wait_after_camera_takeover() {
        let now = Instant::now();
        let mut stream = StreamSettle::default();
        assert!(!stream.ready(0.1, now, false, 100));
        assert!(stream.deadline.is_none());
        assert!(!stream.ready(0.1, now, true, 101));
        let deadline = now + STREAM_QUIET_MAX_WAIT;
        assert!(!stream.ready(0.1, deadline - Duration::from_millis(100), true, 102));
        assert!(!stream.ready(0.1, deadline, false, 103));
        assert!(stream.ready(0.1, deadline, true, 104));
    }

    #[test]
    fn a_loading_pause_leaves_the_whole_settle_to_run_after_it() {
        let tick = 1.0 / 60.0;
        let steady = || std::iter::repeat_n(tick, 600);
        let (_, wall) = settle(steady(), 4.0).unwrap();
        assert!((wall - 4.0).abs() < 0.05, "{wall}");

        for pause in [9.0, 15.0, 22.0] {
            assert_eq!(settle([tick, pause], 4.0), None, "{pause}");
            let (_, wall) = settle([tick, pause].into_iter().chain(steady()), 4.0).unwrap();
            let after = wall - tick - pause;
            assert!((3.8..=4.05).contains(&after), "{pause}: {after}");
        }
    }

    #[test]
    fn a_pause_in_the_middle_of_a_settle_keeps_the_time_already_settled() {
        let tick = 1.0 / 60.0;
        let ticks = std::iter::repeat_n(tick, 120).chain([15.0]).chain(std::iter::repeat_n(tick, 600));
        let (_, wall) = settle(ticks, 4.0).unwrap();
        assert!((wall - 15.0 - 4.0).abs() < 0.15, "{wall}");
    }

    #[test]
    fn a_clock_that_stands_still_or_runs_back_settles_nothing() {
        assert_eq!(unpaused(1.5, 0.0), 1.5);
        assert_eq!(unpaused(1.5, -3.0), 1.5);
        assert_eq!(unpaused(1.5, 0.05), 1.55);
        assert_eq!(unpaused(1.5, 15.0), 1.5 + MAX_SETTLE_TICK_SEC);
    }

    #[test]
    fn a_camera_that_never_takes_over_still_expires_on_the_wall_clock() {
        let mut s = one_zone_state();
        let wall = 4.0 + TAKEOVER_SETTLE_GRACE_SEC;
        assert!(!s.settled(u32::MAX, 60.0, 4.0));
        assert!(!s.settle_takeover_expired(wall - 0.1, 4.0));
        assert!(s.settle_takeover_expired(wall, 4.0));
        s.taken = true;
        assert!(!s.settle_takeover_expired(wall + 60.0, 4.0));
    }

    #[test]
    fn a_camera_lost_after_a_loading_pause_gets_the_whole_takeover_wait() {
        let entered = Instant::now();
        let at = |sec: u64| entered + Duration::from_secs(sec);
        assert_eq!(still_untaken(Some(entered), false, at(22)), Some(entered));
        assert_eq!(still_untaken(Some(entered), true, at(22)), None);
        assert_eq!(still_untaken(None, false, at(23)), Some(at(23)));
        assert_eq!(still_untaken(Some(at(23)), false, at(24)), Some(at(23)));
    }

    #[test]
    fn takeover_failure_cleans_up_and_reports_rendered_and_target() {
        let _globals = ROUTE_GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = one_zone_state();
        s.cam = 42;
        s.owner = Some(7);
        let t0 = Instant::now();
        s.epoch = t0;
        s.phase = Phase::Settle { zone: 0, started: t0, settle_frames: 0, settled_sec: 0.0, untaken_since: Some(t0), settle_sec: 3.0, stream: StreamSettle::default() };
        ACTIVE.store(true, Ordering::Release);
        qa_remote::set_route_state(qa_remote::ROUTE_SETTLE, 0, 1000, 0);
        let player_position = Some([1628.7, 126.9, 3.1]);
        let target = [-2054.0, -5476.0, 40.0];

        let taken = unsafe { watch_takeover(0, &mut s, t0, target, [0.0; 2], [0.0; 3], player_position) };
        assert!(!taken);
        assert!(active(), "one far frame only re-asserts");
        assert_eq!(s.cam, 42);

        let later = t0 + std::time::Duration::from_millis(2_100);
        let taken = unsafe { watch_takeover(0, &mut s, later, target, [0.0; 2], [0.0; 3], player_position) };
        assert!(!taken);
        assert!(!active(), "a camera stuck far away must stop the route");
        assert_eq!(qa_remote::route_phase(), qa_remote::ROUTE_ERROR);
        assert!(matches!(s.phase, Phase::Done));
        assert_eq!(s.cam, 0);

        let diag = CamDiag {
            thread_id: 7,
            cam_handle: 42,
            exists: Some(true),
            active: Some(true),
            rendering: Some(false),
            rendered: player_position,
            target,
        };
        let reason = takeover_failure_reason(&diag);
        assert!(reason.starts_with("camera failed to take over: "), "{reason}");
        for part in [
            "thread_id=7",
            "cam_handle=0x2a",
            "rendering=0",
            "rendered=(1628.7,126.9,3.1)",
            "target=(-2054.0,-5476.0,40.0)",
            "err_m=6",
        ] {
            assert!(reason.contains(part), "{part} missing from {reason}");
        }
        let unknown = CamDiag { rendered: None, exists: None, ..diag };
        let reason = takeover_failure_reason(&unknown);
        assert!(reason.contains("rendered=unreadable") && reason.contains("err_m=?") && reason.contains("exists=?"), "{reason}");
    }

    #[test]
    fn camera_telemetry_publishes_the_rendered_position_not_the_target() {
        let _globals = ROUTE_GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        let rendered = [1628.7, 126.9, 3.1];
        rendered_camera_telemetry(Some(rendered), 12.0, 50.0);
        assert_eq!(qa_remote::camera_pos(), rendered);
        rendered_camera_telemetry(None, 12.0, 50.0);
        assert_eq!(qa_remote::camera_pos(), rendered, "an unreadable camera must not publish a made-up position");
        rendered_camera_telemetry(Some([f32::NAN, 0.0, 0.0]), 12.0, 50.0);
        assert_eq!(qa_remote::camera_pos(), rendered);
    }
}
