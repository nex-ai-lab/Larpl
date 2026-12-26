use super::{
    DOES_ENTITY_EXIST, GET_ENTITY_COORDS, GET_ENTITY_HEADING, GET_GAMEPLAY_CAM_ROT, GET_INTERIOR_AT_COORDS, IS_VALID_INTERIOR, Native,
    PLAYER_PED_ID, call_native, capture_on_script_thread, float_bits, from_vector,
    read_weather_globals, vector_cells,
};
use crate::bench_route::{
    self, CLEAR_FOCUS, CREATE_CAMERA_WITH_PARAMS, DESTROY_CAM, FREEZE_ENTITY_POSITION, GET_CAM_ROT,
    GET_FRAME_COUNT, IS_CAM_RENDERING, IS_SCREEN_FADED_IN, MAX_ABS_PITCH_DEG, RENDER_SCRIPT_CAMS, ROT_ORDER_YAW_PITCH_ROLL,
    SCRIPTED_CAMERA, SET_CAM_ACTIVE, SET_CLOCK_TIME, SET_FOCUS_POS_AND_VEL, SET_WEATHER_TYPE,
};
use larp_game::hooks::Weather;
use larp_hle::settings::inbox::{self, WarpReadback, WarpTicket};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const LOADING_SCREEN_ACTIVE: Native = Native { rva: 0x3CCE040, cells: 0 };
const GAMEPLAY_CAM_RENDERING: Native = Native { rva: 0x3CD4260, cells: 0 };
const SET_ENTITY_COORDS: Native = Native { rva: 0x3C136D0, cells: 8 };
const SET_ENTITY_HEADING: Native = Native { rva: 0x3C13B80, cells: 3 };
const IS_ENTITY_FROZEN: Native = Native { rva: 0x3C0DE10, cells: 2 };
const REQUEST_COLLISION: Native = Native { rva: 0x4469E80, cells: 2 };
const COLLISION_READY: Native = Native { rva: 0x3C0CEC0, cells: 2 };
const PIN_INTERIOR: Native = Native { rva: 0x3E8E980, cells: 1 };
const UNPIN_INTERIOR: Native = Native { rva: 0x3E92FC0, cells: 1 };
const INTERIOR_READY: Native = Native { rva: 0x3E8BDF0, cells: 1 };
const FORCE_ROOM: Native = Native { rva: 0x3E84810, cells: 3 };
const CUT_GAMEPLAY_CAMERA: Native = Native { rva: 0x3CD0020, cells: 2 };

#[derive(Deserialize)]
struct Ped {
    x: f32,
    y: f32,
    z: f32,
    heading: f32,
    cam_pitch: Option<f32>,
    cam_yaw: Option<f32>,
    #[serde(default)]
    room_key: u32,
    #[serde(default)]
    in_interior: bool,
}

impl Ped {
    fn pos(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

#[derive(Deserialize)]
struct Clock {
    hour: u8,
    minute: u8,
    second: u8,
}

impl Clock {
    fn valid(&self) -> bool {
        self.hour < 24 && self.minute < 60 && self.second < 60
    }
}

#[derive(Deserialize)]
struct Camera {
    matrix: [[f32; 4]; 4],
    #[serde(default = "default_fov")]
    fov_degrees: f32,
}

fn default_fov() -> f32 {
    50.0
}

impl Camera {
    fn pose_deg(&self) -> ([f32; 3], [f32; 3]) {
        let [right, up, back, position] = self.matrix;
        let pitch = (-back[2]).clamp(-1.0, 1.0).asin().to_degrees();
        let yaw = back[0].atan2(-back[1]).to_degrees();
        let roll = (-right[2]).atan2(up[2]).to_degrees();
        ([position[0], position[1], position[2]], [pitch, roll, yaw])
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WeatherRequest {
    Index(u32),
    Name(String),
    Captured(WeatherCapture),
}

#[derive(Deserialize)]
pub(crate) struct WeatherCapture {
    pub(crate) active_cycle_idx: usize,
    pub(crate) active_season_idx: usize,
    pub(crate) force_type_idx: Option<i32>,
    pub(crate) override_type_idx: Option<i32>,
    pub(crate) script_trans_prev: Option<i32>,
    pub(crate) script_trans_next: Option<i32>,
    pub(crate) transition_frac: Option<f32>,
    pub(crate) freeze_weather: Option<bool>,
}

#[derive(Deserialize)]
struct Spot {
    ped: Ped,
    clock: Option<Clock>,
    weather: Option<WeatherRequest>,
    camera: Option<Camera>,
    lock_cam: Option<bool>,
}

impl Spot {
    fn parse_json(text: &str) -> Result<Self, String> {
        serde_json::from_str::<Self>(text).map_err(|error| error.to_string())?.validate()
    }

    fn parse_inline(text: &str) -> Result<Self, String> {
        let fields = text.split(',').map(str::trim).collect::<Vec<_>>();
        let [x, y, z, heading, pitch, yaw, clock, weather, room, tail @ ..] = fields.as_slice() else {
            return Err("expected x,y,z,heading,cam_pitch,cam_yaw,HH:MM:SS,weather,room_key[,lock_cam=0|1]".into());
        };
        let number = |value: &str| value.parse::<f32>().map_err(|_| format!("invalid coordinate or angle: {value}"));
        let clock = match clock.split(':').map(str::parse::<u8>).collect::<Result<Vec<_>, _>>() {
            Ok(times) => match times.as_slice() {
                &[hour, minute, second] => Clock { hour, minute, second },
                _ => return Err("expected clock as HH:MM:SS".into()),
            },
            Err(_) => return Err("expected clock as HH:MM:SS".into()),
        };
        let room_key = room.strip_prefix("0x").or_else(|| room.strip_prefix("0X"))
            .map_or_else(|| room.parse(), |hex| u32::from_str_radix(hex, 16))
            .map_err(|_| "invalid room key".to_string())?;
        let lock_cam = match tail {
            [] | ["lock_cam=0"] => false,
            ["lock_cam=1"] => true,
            _ => return Err("expected lock_cam=0 or lock_cam=1".into()),
        };
        Self {
            ped: Ped {
                x: number(x)?, y: number(y)?, z: number(z)?, heading: number(heading)?,
                cam_pitch: Some(number(pitch)?), cam_yaw: Some(number(yaw)?), room_key,
                in_interior: room_key != 0,
            },
            clock: Some(clock),
            weather: Some(weather.parse().map_or_else(
                |_| WeatherRequest::Name((*weather).into()), WeatherRequest::Index,
            )),
            camera: None,
            lock_cam: Some(lock_cam),
        }.validate()
    }

    fn validate(self) -> Result<Self, String> {
        if ![self.ped.x, self.ped.y, self.ped.z, self.ped.heading]
            .into_iter().chain(self.ped.cam_pitch).chain(self.ped.cam_yaw).all(f32::is_finite)
            || self.clock.as_ref().is_some_and(|clock| !clock.valid())
        {
            return Err("invalid position, angles, or clock".into());
        }
        if let Some(camera) = self.camera.as_ref() {
            let (_, [pitch, roll, _]) = camera.pose_deg();
            let basis = camera.matrix[..3].iter().all(|row| {
                (row[..3].iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 0.02
            });
            if !camera.matrix.iter().flatten().all(|v| v.is_finite()) || !basis
                || !(1.0..179.0).contains(&camera.fov_degrees)
                || (self.lock_cam != Some(false) && (pitch.abs() > MAX_ABS_PITCH_DEG || roll.abs() > 45.0))
            {
                return Err("invalid camera matrix, orientation, or field of view".into());
            }
        }
        if self.lock_cam == Some(true) && self.camera.is_none()
            && self.ped.cam_pitch.is_some_and(|pitch| pitch.abs() > MAX_ABS_PITCH_DEG.to_radians())
        {
            return Err("camera pitch exceeds 80 degrees".into());
        }
        Ok(self)
    }
}

struct Request {
    spot: Option<Spot>,
    ticket: WarpTicket,
    readback: WarpReadback,
}

#[derive(Default)]
struct State {
    request: Option<Request>,
    ped: [u64; 2],
    origin: Option<([f32; 3], f32)>,
    restore_movement: bool,
    interior: u64,
    camera: u64,
    focused: bool,
    last_frame: Option<u32>,
    ready_frame: Option<u32>,
}

static PENDING: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<State> = Mutex::new(State {
    request: None,
    ped: [0, 0],
    origin: None,
    restore_movement: false,
    interior: 0,
    camera: 0,
    focused: false,
    last_frame: None,
    ready_frame: None,
});
static TITLE: OnceLock<(usize, Weather)> = OnceLock::new();

pub(crate) fn install(base: usize, weather: Weather) {
    let _ = TITLE.set((base, weather));
    inbox::install_warp(begin);
}

#[inline]
pub(super) fn pending() -> bool {
    PENDING.load(Ordering::Acquire)
}

fn begin(raw: &str, is_json: bool, timeout: Duration) -> Result<WarpTicket, String> {
    if bench_route::active() {
        return Err("a scripted route owns the camera".into());
    }
    let spot = if !is_json && raw.eq_ignore_ascii_case("clear") {
        None
    } else if is_json {
        const MAX_BYTES: u64 = 64 * 1024;
        let file = std::fs::File::open(raw).map_err(|error| error.to_string())?;
        let mut text = String::new();
        file.take(MAX_BYTES + 1).read_to_string(&mut text).map_err(|error| error.to_string())?;
        if text.len() as u64 > MAX_BYTES {
            return Err("spawn spot JSON exceeds 64 KiB".into());
        }
        Some(Spot::parse_json(&text)?)
    } else {
        Some(Spot::parse_inline(raw)?)
    };
    let deadline = Instant::now().checked_add(timeout).ok_or("warp deadline overflow")?;
    let mut state = STATE.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(request) = state.request.as_ref()
        && (state.ped != [0, 0] || !request.ticket.expired(Instant::now()))
    {
        return Err("a native warp is already in progress".into());
    }
    let ticket = WarpTicket::new(deadline);
    state.last_frame = None;
    state.request = Some(Request { spot, ticket: ticket.clone(), readback: WarpReadback::default() });
    PENDING.store(true, Ordering::Release);
    Ok(ticket)
}

struct Script(usize);

impl Script {
    fn call(&self, native: Native, args: &[u64]) -> Result<[u64; 4], String> {
        unsafe { call_native(self.0, native, args) }.ok_or_else(|| format!("native {:#x} failed", native.rva))
    }

    fn flag(&self, native: Native, args: &[u64]) -> Result<bool, String> {
        Ok(self.call(native, args)?[0] & 0xff != 0)
    }

    fn place(&self, pos: [f32; 3], heading: f32, [a, b]: [u64; 2]) -> Result<(), String> {
        let [xy, z] = vector_cells(pos);
        self.call(REQUEST_COLLISION, &[xy, z])?;
        self.call(SET_ENTITY_COORDS, &[a, b, xy, z, 0, 0, 0, 0])?;
        self.call(SET_ENTITY_HEADING, &[a, b, float_bits(heading)])?;
        Ok(())
    }

    fn create_camera(&self, spot: &Spot) -> Result<(u64, [f32; 3]), String> {
        let (pos, rotation_rad, fov) = if let Some(camera) = spot.camera.as_ref() {
            let (pos, rotation_deg) = camera.pose_deg();
            (pos, rotation_deg.map(f32::to_radians), camera.fov_degrees)
        } else {
            let pos = unsafe { bench_route::query_rendered_cam_coord(self.0) }.ok_or("no live camera position")?;
            let yaw = spot.ped.heading + spot.ped.cam_yaw.unwrap_or(0.0);
            (pos, [spot.ped.cam_pitch.unwrap_or(0.0), 0.0, yaw], default_fov())
        };
        let [xy, z] = vector_cells(pos);
        let [pr, yaw] = vector_cells(rotation_rad);
        let raw = self.call(CREATE_CAMERA_WITH_PARAMS, &[SCRIPTED_CAMERA, xy, z, pr, yaw, float_bits(fov), 1, ROT_ORDER_YAW_PITCH_ROLL])?[0];
        let cam = bench_route::validate_created_cam(Some(raw))?;
        Ok((cam, pos))
    }

    fn weather(&self, config: Weather, requested: &WeatherRequest) -> Result<(), String> {
        let image = larp_weather::game::Image::at(self.0).ok_or("weather image unavailable")?;
        let types = larp_weather::game::Engine::find(&image).weather_types();
        let hash = match requested {
            WeatherRequest::Index(index) => *types.get(*index as usize).ok_or("weather index unavailable")?,
            WeatherRequest::Name(name) => bench_route::parse_weather_hash(name)?,
            WeatherRequest::Captured(weather) => {
                return unsafe { crate::weather::apply_warp_weather(self.0, config, weather, types.len()) };
            }
        };
        if hash == 0 || !types.contains(&hash) {
            return Err("weather type is unavailable".into());
        }
        self.call(SET_WEATHER_TYPE, &[u64::from(hash), 1, 0, 1, 0, 0, 0])?;
        Ok(())
    }
}

impl State {
    fn release_ped(&mut self, script: &Script) {
        if self.restore_movement && script.flag(DOES_ENTITY_EXIST, &self.ped).unwrap_or(false) {
            let [a, b] = self.ped;
            let _ = script.call(FREEZE_ENTITY_POSITION, &[a, b, 0]);
        }
        self.ped = [0, 0];
        self.restore_movement = false;
        if self.interior != 0 {
            let _ = script.call(UNPIN_INTERIOR, &[std::mem::take(&mut self.interior)]);
        }
        self.ready_frame = None;
    }

    fn release_camera(&mut self, script: &Script) {
        if self.camera != 0 {
            let _ = script.call(RENDER_SCRIPT_CAMS, &[0, 0, 0, 1, 0, 0]);
            let _ = script.call(DESTROY_CAM, &[std::mem::take(&mut self.camera), 0]);
        }
        if std::mem::take(&mut self.focused) {
            let _ = script.call(CLEAR_FOCUS, &[]);
        }
    }

    fn tick(
        &mut self, script: &Script, config: Weather, spot: &Spot, readback: &mut WarpReadback,
    ) -> Result<Option<Value>, String> {
        let frame = script.call(GET_FRAME_COUNT, &[])?[0] as u32;
        if self.last_frame.replace(frame) == Some(frame) {
            return Ok(None);
        }
        readback.ticks_run += 1;
        readback.cam_rendering = None;
        readback.cam_pos = None;
        readback.cam_rot = None;
        readback.target_rot = None;
        readback.view_err = None;
        readback.room_key = None;
        self.advance(script, config, spot, frame, readback)
    }

    fn advance(
        &mut self, script: &Script, config: Weather, spot: &Spot, frame: u32,
        readback: &mut WarpReadback,
    ) -> Result<Option<Value>, String> {
        if self.ped == [0, 0] {
            readback.stage = "loading_screen";
            if script.flag(LOADING_SCREEN_ACTIVE, &[])? {
                return Ok(None);
            }
            readback.stage = "screen_faded_out";
            if !script.flag(IS_SCREEN_FADED_IN, &[])? {
                return Ok(None);
            }
            readback.stage = "player_ped_missing";
            let [a, b, ..] = script.call(PLAYER_PED_ID, &[])?;
            readback.ped = Some([a, b]);
            if [a, b] == [0, 0] {
                readback.ped_exists = Some(false);
                return Ok(None);
            }
            readback.stage = "player_entity_missing";
            let exists = script.flag(DOES_ENTITY_EXIST, &[a, b])?;
            readback.ped_exists = Some(exists);
            if !exists {
                return Ok(None);
            }
            readback.stage = "preparing_player";
            self.release_camera(script);
            self.ped = [a, b];
            if !script.flag(IS_ENTITY_FROZEN, &self.ped)? {
                script.call(FREEZE_ENTITY_POSITION, &[a, b, 1])?;
                self.restore_movement = true;
            }
            if let Some(weather) = spot.weather.as_ref() {
                readback.stage = "applying_weather";
                script.weather(config, weather)?;
            }
            readback.stage = "reading_origin";
            let origin = from_vector(script.call(GET_ENTITY_COORDS, &[a, b, 0])?);
            let heading = f32::from_bits(script.call(GET_ENTITY_HEADING, &[a, b])?[0] as u32);
            if !origin.into_iter().chain([heading]).all(f32::is_finite) {
                return Err("player origin readback is invalid".into());
            }
            self.origin = Some((origin, heading));
            readback.stage = "placing_player";
            script.place(spot.ped.pos(), spot.ped.heading, self.ped)?;
            readback.script_placed = true;
        }
        readback.stage = "player_entity_missing";
        let exists = script.flag(DOES_ENTITY_EXIST, &self.ped)?;
        readback.ped_exists = Some(exists);
        if !exists {
            return Err("player entity disappeared during warp".into());
        }
        if let Some(clock) = spot.clock.as_ref() {
            readback.stage = "applying_clock";
            script.call(SET_CLOCK_TIME, &[u64::from(clock.hour), u64::from(clock.minute), u64::from(clock.second), 0])?;
        }

        let position = vector_cells(spot.ped.pos());
        readback.stage = "requesting_collision";
        script.call(REQUEST_COLLISION, &position)?;
        if self.interior == 0 {
            readback.stage = "probing_interior";
            let id = script.call(GET_INTERIOR_AT_COORDS, &position)?[0] & 0xffff_ffff;
            readback.interior_id = Some(id);
            if id != 0 && script.flag(IS_VALID_INTERIOR, &[id])? {
                readback.stage = "pinning_interior";
                script.call(PIN_INTERIOR, &[id])?;
                self.interior = id;
            }
        }
        readback.stage = "checking_interior";
        let interior_ready = if self.interior != 0 {
            script.flag(INTERIOR_READY, &[self.interior])?
        } else {
            !spot.ped.in_interior && spot.ped.room_key == 0
        };
        readback.interior_ready = Some(interior_ready);
        readback.stage = "checking_collision";
        let collision_ready = script.flag(COLLISION_READY, &position)?;
        readback.collision_ready = Some(collision_ready);
        readback.stage = "reading_player_position";
        let [a, b] = self.ped;
        let ped_pos = from_vector(script.call(GET_ENTITY_COORDS, &[a, b, 0])?);
        readback.pos_err = Some(distance(ped_pos, spot.ped.pos()));
        if !interior_ready || !collision_ready {
            readback.stage = match (interior_ready, self.interior) {
                (false, 0) => "interior_unavailable",
                (false, _) => "interior_streaming",
                (true, _) => "collision_streaming",
            };
            self.ready_frame = None;
            return Ok(None);
        }

        if self.ready_frame.is_none() {
            readback.stage = "placing_settled_player";
            script.place(spot.ped.pos(), spot.ped.heading, self.ped)?;
            if spot.ped.room_key != 0 {
                readback.stage = "setting_room";
                script.call(FORCE_ROOM, &[a, b, self.interior])?;
            }
            if spot.ped.cam_yaw.is_some() || spot.ped.cam_pitch.is_some() {
                readback.stage = "aiming_gameplay_camera";
                script.call(CUT_GAMEPLAY_CAMERA, &[
                    float_bits(spot.ped.cam_yaw.unwrap_or(0.0)), float_bits(spot.ped.cam_pitch.unwrap_or(0.0))
                ])?;
            }
            if self.camera == 0 && spot.lock_cam.unwrap_or(spot.camera.is_some()) {
                readback.stage = "activating_script_camera";
                let (camera, pos) = script.create_camera(spot)?;
                self.camera = camera;
                script.call(SET_CAM_ACTIVE, &[camera, 1])?;
                script.call(RENDER_SCRIPT_CAMS, &[1, 0, 0, 1, 0, 0])?;
                let [xy, z] = vector_cells(pos);
                script.call(SET_FOCUS_POS_AND_VEL, &[xy, z, 0, 0])?;
                self.focused = true;
            }
            self.ready_frame = Some(frame);
        }

        readback.stage = "reading_camera_rendering";
        let cam_rendering = if self.camera == 0 {
            script.flag(GAMEPLAY_CAM_RENDERING, &[])?
        } else {
            script.flag(IS_CAM_RENDERING, &[self.camera])?
        };
        readback.cam_rendering = Some(cam_rendering);
        let cam_pos = unsafe { bench_route::query_rendered_cam_coord(script.0) };
        readback.cam_pos = cam_pos;
        let target_view = spot.camera.as_ref().filter(|_| self.camera != 0).map(Camera::pose_deg);
        readback.target_rot = target_view.map(|(_, rot_deg)| rot_deg);
        readback.stage = "reading_camera_rotation";
        let rotation_cells = if self.camera == 0 {
            script.call(GET_GAMEPLAY_CAM_ROT, &[ROT_ORDER_YAW_PITCH_ROLL])?
        } else {
            script.call(GET_CAM_ROT, &[self.camera, ROT_ORDER_YAW_PITCH_ROLL])?
        };
        let rot_deg = bench_route::rot_deg_from_cells(rotation_cells);
        readback.cam_rot = Some(rot_deg);
        readback.view_err = readback.target_rot.map(|[pitch, _, yaw]| {
            bench_route::view_error_deg([pitch, yaw], [rot_deg[0], rot_deg[2]])
        });
        readback.stage = "frame_settle";
        if frame.wrapping_sub(self.ready_frame.unwrap()) < 3 {
            return Ok(None);
        }
        readback.stage = "camera_not_rendering";
        if self.camera != 0 && !cam_rendering {
            return Ok(None);
        }
        let pos_err = readback.pos_err.unwrap();
        if !pos_err.is_finite() || pos_err > 0.5 {
            readback.stage = if pos_err.is_finite() { "player_position_mismatch" } else { "player_position_invalid" };
            return Ok(None);
        }
        readback.stage = "reading_player";
        let ped = unsafe { capture_on_script_thread(script.0) }.ok_or("player readback unavailable")?;
        readback.room_key = Some(ped.room_key);
        readback.stage = "room_key_mismatch";
        if spot.ped.room_key != 0 && ped.room_key != spot.ped.room_key {
            return Ok(None);
        }
        readback.stage = "camera_position_unavailable";
        let Some(cam_pos) = cam_pos else { return Ok(None); };
        readback.stage = "camera_rotation_invalid";
        if !rot_deg.into_iter().all(f32::is_finite) {
            return Ok(None);
        }
        if let Some((target, _)) = target_view {
            readback.stage = "camera_position_mismatch";
            if distance(cam_pos, target) > 0.5 {
                return Ok(None);
            }
            readback.stage = "camera_view_mismatch";
            if !readback.view_err.is_some_and(|err| err <= 1.0) {
                return Ok(None);
            }
        }
        readback.stage = "finalizing_readback";
        let clock = match (ped.hour, ped.minute, ped.second) {
            (Some(h), Some(m), Some(s)) => Some(format!("{h:02}:{m:02}:{s:02}")),
            _ => None,
        };
        let weather = read_weather_globals().map(|weather| json!({
            "active_cycle_idx": weather.active_cycle_idx, "active_season_idx": weather.active_season_idx,
            "force_type_idx": weather.force_type_idx, "override_type_idx": weather.override_type_idx,
            "script_trans_prev": weather.script_trans_prev, "script_trans_next": weather.script_trans_next,
            "transition_frac": weather.transition_frac, "freeze_weather": weather.freeze_weather
        }));
        Ok(Some(json!({
            "pos": [ped.x, ped.y, ped.z], "heading": ped.heading, "cam_pos": cam_pos,
            "cam_fwd": bench_route::forward(rot_deg[0], rot_deg[2]), "cam_rotation": rot_deg,
            "clock": clock, "weather": weather, "interior_id": ped.interior_id, "room_key": ped.room_key,
            "camera_locked": self.camera != 0, "settled": true
        })))
    }
}

fn distance(actual: [f32; 3], target: [f32; 3]) -> f32 {
    actual.into_iter().zip(target).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt()
}

pub(super) unsafe fn step() {
    let Some(&(base, config)) = TITLE.get() else { return; };
    let Ok(mut state) = STATE.try_lock() else { return; };
    let Some(mut request) = state.request.take() else { return; };
    let script = Script(base);
    let result = if request.ticket.expired(Instant::now()) {
        Ok(None)
    } else if let Some(spot) = request.spot.as_ref() {
        state.tick(&script, config, spot, &mut request.readback)
    } else {
        request.readback.stage = "releasing_camera";
        state.release_camera(&script);
        Ok(Some(json!({"settled": true, "camera_locked": false})))
    };
    match request.ticket.publish(Instant::now(), &request.readback, result) {
        None => state.request = Some(request),
        Some(success) => {
            if !success && state.ped != [0, 0] {
                state.release_camera(&script);
                if let Some((pos, heading)) = state.origin
                    && request.readback.script_placed
                    && script.flag(DOES_ENTITY_EXIST, &state.ped).unwrap_or(false)
                {
                    let _ = script.place(pos, heading, state.ped);
                }
            }
            state.origin = None;
            state.release_ped(&script);
            PENDING.store(false, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::tests::{FakeWarp, fake_warp_frame, with_fake_warp};

    #[test]
    fn warp_reaches_placement_and_queries_collision_at_the_destination() {
        with_fake_warp(|base| {
            let script = Script(base);
            let config = larp_game::hooks::hooks(larp_game::KNOWN_BUILDS[0].canonical_blake3)
                .unwrap().weather.unwrap();
            let spot = Spot::parse_json(r#"{
                "ped":{"x":12.0,"y":34.0,"z":56.0,"heading":90.0,"room_key":7,"in_interior":true},
                "camera":{"matrix":[[1,0,0,0],[0,0,1,0],[0,-1,0,0],[12,34,60,1]]}
            }"#).unwrap();
            let mut state = State::default();
            let mut readback = WarpReadback::default();
            let mut tick = |update: fn(&mut FakeWarp), expected| {
                fake_warp_frame(update);
                let result = state.tick(&script, config, &spot, &mut readback).unwrap();
                if let Some(stage) = expected {
                    assert!(result.is_none(), "settled while blocked at {stage}");
                    assert_eq!(readback.stage, stage);
                }
                (readback.clone(), result)
            };

            tick(|warp| warp.loading = true, Some("loading_screen"));
            tick(|warp| warp.loading = false, Some("screen_faded_out"));
            let (progress, _) = tick(|warp| warp.faded_in = true, Some("player_ped_missing"));
            assert_eq!(progress.ped, Some([0, 0]));
            assert_eq!(progress.ped_exists, Some(false));
            tick(|warp| warp.ped = [101, 207], Some("player_entity_missing"));
            let (progress, _) = tick(|warp| {
                warp.ped_exists = true;
                warp.destination = [12.0, 34.0, 56.0];
                assert_eq!(warp.placements, 0);
            }, Some("interior_unavailable"));
            assert_eq!(progress.ticks_run, 5);
            assert_eq!(progress.ped, Some([101, 207]));
            assert_eq!(progress.pos_err, Some(0.0));
            assert!(progress.script_placed);
            let (progress, _) = tick(|warp| {
                assert_eq!(warp.placements, 1);
                warp.interior = 504577;
            }, Some("interior_streaming"));
            assert_eq!(progress.interior_id, Some(504577));
            assert_eq!(progress.interior_ready, Some(false));
            let (progress, _) = tick(|warp| warp.interior_ready = true, Some("collision_streaming"));
            assert_eq!(progress.collision_ready, Some(false));
            let (progress, _) = tick(|warp| warp.collision_ready = true, Some("frame_settle"));
            assert_eq!(progress.collision_ready, Some(true));
            tick(|_| {}, Some("frame_settle"));
            tick(|_| {}, Some("frame_settle"));
            let (progress, _) = tick(|_| {}, Some("camera_not_rendering"));
            assert_eq!(progress.cam_rendering, Some(false));
            let (progress, _) = tick(|warp| {
                warp.cam_rendering = true;
                warp.ped_pos[0] += 2.0;
            }, Some("player_position_mismatch"));
            assert_eq!(progress.pos_err, Some(2.0));
            let (progress, _) = tick(|warp| warp.ped_pos = warp.destination, Some("room_key_mismatch"));
            assert_eq!(progress.room_key, Some(0));
            tick(|warp| {
                warp.room = 7;
                warp.cam_pos = Some([12.0, 34.0, 62.0]);
            }, Some("camera_position_mismatch"));
            let (progress, _) = tick(|warp| {
                warp.cam_pos = Some([12.0, 34.0, 60.0]);
                warp.cam_rot = Some([0.0, 0.0, 5.0_f32.to_radians()]);
            }, Some("camera_view_mismatch"));
            assert_eq!(progress.cam_rendering, Some(true));
            assert_eq!(progress.cam_pos, Some([12.0, 34.0, 60.0]));
            assert!((progress.view_err.unwrap() - 5.0).abs() < 0.01);
            assert_angle_triplet(progress.cam_rot.unwrap(), [0.0, 0.0, 5.0]);
            assert_eq!(progress.target_rot, Some([0.0; 3]));
            let (_, result) = tick(|warp| warp.cam_rot = Some([0.0; 3]), None);
            assert_eq!(result.unwrap()["settled"], true);
        });
    }

    fn assert_angle_triplet(actual: [f32; 3], expected: [f32; 3]) {
        assert!(
            actual.into_iter().zip(expected).all(|(a, b)| (a - b).abs() < 0.001),
            "angles {actual:?}, expected {expected:?}"
        );
    }

    #[test]
    fn warp_round_trips_captured_camera_angles() {
        with_fake_warp(|base| {
            let spot = Spot::parse_json(r#"{
                "ped":{"x":-2026.9661,"y":-5297.2666,"z":6.0483,"heading":0.36656},
                "camera":{"matrix":[[0.658094,0.752932,-0.002274,0],
                    [-0.413438,0.363883,0.83466,0],[0.62927,-0.548345,0.55076,0],
                    [-2024.856079,-5298.604004,8.125346,1]]}
            }"#).unwrap();
            let script = Script(base);
            let config = larp_game::hooks::hooks(larp_game::KNOWN_BUILDS[0].canonical_blake3)
                .unwrap().weather.unwrap();
            fake_warp_frame(|warp| {
                warp.faded_in = true;
                warp.ped = [101, 207];
                warp.ped_exists = true;
                warp.destination = spot.ped.pos();
                warp.collision_ready = true;
                warp.cam_rendering = true;
            });
            let mut state = State::default();
            let mut readback = WarpReadback::default();
            for _ in 0..3 {
                assert!(state.tick(&script, config, &spot, &mut readback).unwrap().is_none());
                fake_warp_frame(|_| {});
            }
            let ack = state.tick(&script, config, &spot, &mut readback).unwrap();
            let err = readback.view_err.unwrap();
            assert!(err < 0.01, "{}: view error {err:.6} degrees", readback.stage);
            let expected = [-33.419167, 0.156100, 48.931152];
            assert_angle_triplet(readback.target_rot.unwrap(), expected);
            assert_angle_triplet(readback.cam_rot.unwrap(), expected);
            let ack = ack.expect("camera should settle");
            assert_eq!(ack["camera_locked"], true);
            assert_angle_triplet(serde_json::from_value(ack["cam_rotation"].clone()).unwrap(), expected);
            let forward: [f32; 3] = serde_json::from_value(ack["cam_fwd"].clone()).unwrap();
            let back = spot.camera.unwrap().matrix[2];
            let dot: f32 = forward.into_iter().zip(back).map(|(f, b)| -f * b).sum();
            assert!(dot > 0.9999, "camera forward dot {dot}");
            fake_warp_frame(|warp| assert_eq!(warp.create_cam_order, Some(2)));
            eprintln!("camera view error {err:.6} degrees, forward dot {dot:.9}");
        });
    }

    #[test]
    fn warp_uses_radian_capture_for_gameplay_cut_and_fallback_camera() {
        with_fake_warp(|base| {
            let script = Script(base);
            let config = larp_game::hooks::hooks(larp_game::KNOWN_BUILDS[0].canonical_blake3)
                .unwrap().weather.unwrap();
            let mut spot = Spot::parse_json(r#"{
                "ped":{"x":12,"y":34,"z":56,"heading":0.36656,"cam_pitch":-0.58327,"cam_yaw":0.48745}
            }"#).unwrap();
            let expected_rad = [-0.58327, 0.0, 0.85401];
            fake_warp_frame(|warp| {
                warp.faded_in = true;
                warp.ped = [101, 207];
                warp.ped_exists = true;
                warp.destination = spot.ped.pos();
                warp.collision_ready = true;
                warp.cam_pos = Some([12.0, 34.0, 60.0]);
                warp.cam_rot = Some(expected_rad);
            });
            let mut state = State::default();
            let mut readback = WarpReadback::default();
            for _ in 0..3 {
                assert!(state.tick(&script, config, &spot, &mut readback).unwrap().is_none());
                fake_warp_frame(|_| {});
            }
            let ack = state.tick(&script, config, &spot, &mut readback).unwrap().unwrap();
            assert_eq!(ack["camera_locked"], false);
            assert_eq!(readback.target_rot, None);
            assert_angle_triplet(readback.cam_rot.unwrap(), expected_rad.map(f32::to_degrees));
            fake_warp_frame(|warp| {
                assert_eq!(warp.gameplay_cut, Some([float_bits(0.48745), float_bits(-0.58327)]));
                warp.cam_rot = None;
            });
            let (cam, _) = script.create_camera(&spot).unwrap();
            let rot = script.call(GET_CAM_ROT, &[cam, ROT_ORDER_YAW_PITCH_ROLL]).unwrap();
            assert_angle_triplet(bench_route::rot_deg_from_cells(rot), expected_rad.map(f32::to_degrees));

            spot.lock_cam = Some(true);
            spot.ped.cam_pitch = Some(80.0_f32.to_radians());
            let mut spot = spot.validate().unwrap();
            spot.ped.cam_pitch = Some(81.0_f32.to_radians());
            assert!(spot.validate().is_err());
        });
    }

    #[test]
    fn spawn_spot_json_preserves_real_capture_fields_and_camera_basis() {
        let text = r#"{
            "source":"native",
            "ped":{"x":1523.8884,"y":1312.2958,"z":3.5965,"heading":4.87334,
                   "cam_pitch":-0.08724,"cam_yaw":1.40984,"interior_id":0,"room_key":0,
                   "room_key_hex":"0x00000000","in_interior":false,"in_vehicle":false},
            "camera":{"matrix":[[-0.911446,-0.411419,-0.0,0.0],[0.051778,-0.114707,0.992049,0.0],
                         [-0.408148,0.904199,0.125852,0.0],[1345.465210,1418.433350,54.898460,1.0]],
                      "near":0.15,"far":9843.540039,"fov_degrees":37.8376,"aspect":1.777778},
            "clock":{"hour":8,"minute":56,"second":46,"formatted":"08:56:46"},
            "weather":{"active_cycle_idx":1,"active_season_idx":1,"force_type_idx":-1,"override_type_idx":-1,
                       "script_trans_prev":-1,"script_trans_next":-1,"transition_frac":0.5,"freeze_weather":false}
        }"#;
        let spot = Spot::parse_json(text).unwrap();
        assert_eq!(spot.ped.cam_yaw, Some(1.40984));
        assert_eq!(spot.ped.room_key, 0);
        let clock = spot.clock.unwrap();
        assert_eq!([clock.hour, clock.minute, clock.second], [8, 56, 46]);
        let Some(WeatherRequest::Captured(weather)) = spot.weather else { panic!("missing weather capture"); };
        assert_eq!([weather.active_cycle_idx, weather.active_season_idx], [1, 1]);
        assert_eq!(weather.transition_frac, Some(0.5));
        let (pos, [pitch, roll, yaw]) = spot.camera.unwrap().pose_deg();
        assert!((pos[2] - 54.89846).abs() < 0.001);
        assert!((pitch + 7.23).abs() < 0.02 && roll.abs() < 0.001);
        let forward = bench_route::forward(pitch, yaw);
        assert!((forward[0] - 0.408148).abs() < 0.001);
        assert!((forward[1] + 0.904199).abs() < 0.001);
    }
}
