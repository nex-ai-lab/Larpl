use crate::line::Line;

pub const SPARK_FRAMES: usize = 60;
pub const LOW_WINDOW: usize = 600;
const WORST_MAX: usize = LOW_WINDOW / 100;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameSample {
    pub frame_ms: f32,
    pub gpu_ms: Option<f32>,
    pub cpu_ms: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FgHealth {
    Off,
    Active,
    Paused,
    Fallback,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HudCorner {
    TopLeft,
    #[default]
    TopRight,
    TopCenter,
    BottomLeft,
    BottomRight,
}

impl HudCorner {
    pub fn from_sides(right: bool, bottom: bool) -> Self {
        match (right, bottom) {
            (false, false) => Self::TopLeft,
            (true, false) => Self::TopRight,
            (false, true) => Self::BottomLeft,
            (true, true) => Self::BottomRight,
        }
    }

    pub fn is_right(self) -> bool {
        matches!(self, Self::TopRight | Self::BottomRight)
    }

    pub fn is_center(self) -> bool {
        matches!(self, Self::TopCenter)
    }

    pub fn is_bottom(self) -> bool {
        matches!(self, Self::BottomLeft | Self::BottomRight)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerfStatus {
    pub fg: FgHealth,
    pub fg_factor: u8,
    pub fg_name: &'static str,
    pub upscaler: &'static str,
    pub rt: bool,
    pub hdr: bool,
    pub reflex_cap_fps: u16,
    pub vram_used_gb: f32,
    pub vram_total_gb: f32,
    pub ram_used_gb: f32,
    pub commit_gb: f32,
    pub specs: Line<128>,
    pub hud_corner: HudCorner,
}

impl Default for PerfStatus {
    fn default() -> Self {
        Self {
            fg: FgHealth::Off,
            fg_factor: 1,
            fg_name: "",
            upscaler: "",
            rt: false,
            hdr: false,
            reflex_cap_fps: 0,
            vram_used_gb: 0.0,
            vram_total_gb: 0.0,
            ram_used_gb: 0.0,
            commit_gb: 0.0,
            specs: Line::new(),
            hud_corner: HudCorner::TopRight,
        }
    }
}

/// Returns `Some((base_fps, output_fps))` when frame generation is actively multiplying frames.
pub fn base_and_output_fps(stats: &PerfStats, status: &PerfStatus) -> Option<(f32, f32)> {
    if stats.samples > 0 && status.fg == FgHealth::Active && status.fg_factor > 1 && stats.fps.is_finite() && stats.fps > 0.0 {
        let out = stats.fps;
        let base = out / f32::from(status.fg_factor);
        Some((base, out))
    } else {
        None
    }
}

/// Returns `Some((base_low1_fps, output_low1_fps))` when frame generation is actively multiplying frames.
pub fn base_and_output_low1_fps(stats: &PerfStats, status: &PerfStatus) -> Option<(f32, f32)> {
    if status.fg == FgHealth::Active
        && status.fg_factor > 1
        && stats.low1_fps.is_finite()
        && stats.low1_fps > 0.0
    {
        let out = stats.low1_fps;
        let base = out / f32::from(status.fg_factor);
        Some((base, out))
    } else {
        None
    }
}

impl PerfStatus {
    pub fn vram_fraction(&self) -> f32 {
        if self.vram_total_gb > 0.0 {
            (self.vram_used_gb / self.vram_total_gb).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PerfStats {
    pub samples: usize,
    pub fps: f32,
    pub frame_ms: f32,
    pub gpu_ms: Option<f32>,
    pub cpu_ms: f32,
    pub low1_fps: f32,
    pub jitter_ms: f32,
}

#[derive(Clone, Debug)]
pub struct Telemetry {
    ring: [FrameSample; LOW_WINDOW],
    head: usize,
    len: usize,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl Telemetry {
    pub fn new() -> Self {
        Self {
            ring: [FrameSample::default(); LOW_WINDOW],
            head: 0,
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    pub fn push_frame_sample(&mut self, s: FrameSample) {
        let ok = |v: f32| v.is_finite() && v >= 0.0;
        if !(ok(s.frame_ms) && s.frame_ms > 0.0 && s.gpu_ms.is_none_or(ok) && ok(s.cpu_ms)) {
            return;
        }
        self.ring[self.head] = s;
        self.head = (self.head + 1) % LOW_WINDOW;
        self.len = (self.len + 1).min(LOW_WINDOW);
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn recent(&self, age: usize) -> Option<FrameSample> {
        (age < self.len).then(|| self.ring[(self.head + LOW_WINDOW - 1 - age) % LOW_WINDOW])
    }

    pub fn spark(&self, out: &mut [f32; SPARK_FRAMES]) -> usize {
        let n = self.len.min(SPARK_FRAMES);
        for (i, slot) in out.iter_mut().take(n).enumerate() {
            *slot = self.recent(n - 1 - i).map_or(0.0, |s| s.frame_ms);
        }
        n
    }

    pub fn stats(&self) -> PerfStats {
        let n = self.len.min(SPARK_FRAMES);
        if n == 0 {
            return PerfStats::default();
        }
        let (mut frame, mut gpu, mut cpu, mut jitter) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut gpu_samples = 0;
        let mut cpu_samples = 0;
        let mut prev: Option<f32> = None;
        for age in (0..n).rev() {
            let s = self.ring[(self.head + LOW_WINDOW - 1 - age) % LOW_WINDOW];
            frame += s.frame_ms as f64;
            if let Some(ms) = s.gpu_ms {
                gpu += f64::from(ms);
                gpu_samples += 1;
            }
            if s.cpu_ms > 0.0 {
                cpu += f64::from(s.cpu_ms);
                cpu_samples += 1;
            }
            if let Some(p) = prev {
                jitter += (s.frame_ms - p).abs() as f64;
            }
            prev = Some(s.frame_ms);
        }
        let k = self.len.div_ceil(100).clamp(1, WORST_MAX);
        let mut worst = [0.0f32; WORST_MAX];
        for age in 0..self.len {
            let ms = self.ring[(self.head + LOW_WINDOW - 1 - age) % LOW_WINDOW].frame_ms;
            if ms > worst[k - 1] {
                let mut i = k - 1;
                while i > 0 && worst[i - 1] < ms {
                    worst[i] = worst[i - 1];
                    i -= 1;
                }
                worst[i] = ms;
            }
        }
        let worst_mean = worst[..k].iter().map(|&v| v as f64).sum::<f64>() / k as f64;
        let mean = frame / n as f64;
        PerfStats {
            samples: self.len,
            fps: (1000.0 / mean) as f32,
            frame_ms: mean as f32,
            gpu_ms: (gpu_samples > 0).then(|| (gpu / f64::from(gpu_samples)) as f32),
            cpu_ms: (cpu / f64::from(cpu_samples.max(1))) as f32,
            low1_fps: (1000.0 / worst_mean) as f32,
            jitter_ms: if n > 1 {
                (jitter / (n - 1) as f64) as f32
            } else {
                0.0
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(ms: f32) -> FrameSample {
        FrameSample {
            frame_ms: ms,
            gpu_ms: Some(ms * 0.8),
            cpu_ms: ms * 0.6,
        }
    }

    #[test]
    fn fps_is_the_mean_of_the_last_sixty_frames() {
        let mut t = Telemetry::new();
        for _ in 0..100 {
            t.push_frame_sample(sample(40.0));
        }
        for _ in 0..60 {
            t.push_frame_sample(sample(10.0));
        }
        let s = t.stats();
        assert!((s.fps - 100.0).abs() < 1e-3);
        assert_eq!(s.gpu_ms, Some(8.0));
        assert!((s.cpu_ms - 6.0).abs() < 1e-3);
        assert_eq!(s.jitter_ms, 0.0);
    }

    #[test]
    fn unknown_gpu_time_keeps_the_frame_and_is_excluded_from_the_gpu_mean() {
        let mut t = Telemetry::new();
        t.push_frame_sample(FrameSample {
            gpu_ms: None,
            ..sample(10.0)
        });
        let mut spark = [0.0; SPARK_FRAMES];
        assert_eq!(t.spark(&mut spark), 1);
        assert_eq!(spark[0], 10.0);
        assert_eq!(t.stats().gpu_ms, None);

        t.push_frame_sample(sample(20.0));
        assert_eq!(t.stats().frame_ms, 15.0);
        assert_eq!(t.stats().gpu_ms, Some(16.0));
    }

    #[test]
    fn one_percent_low_uses_the_worst_frames_of_the_window() {
        let mut t = Telemetry::new();
        for i in 0..LOW_WINDOW {
            t.push_frame_sample(sample(if i % 100 == 7 { 50.0 } else { 10.0 }));
        }
        let s = t.stats();
        assert!((s.low1_fps - 20.0).abs() < 1e-3, "{}", s.low1_fps);
        t.push_frame_sample(sample(100.0));
        let s = t.stats();
        let expected = 1000.0 / ((100.0 + 5.0 * 50.0) / 6.0);
        assert!((s.low1_fps - expected).abs() < 1e-3, "{}", s.low1_fps);
    }

    #[test]
    fn the_ring_wraps_and_the_spark_is_oldest_first() {
        let mut t = Telemetry::new();
        for i in 0..(LOW_WINDOW + 10) {
            t.push_frame_sample(sample(i as f32 + 1.0));
        }
        assert_eq!(t.len(), LOW_WINDOW);
        let mut out = [0.0; SPARK_FRAMES];
        assert_eq!(t.spark(&mut out), SPARK_FRAMES);
        let newest = (LOW_WINDOW + 10) as f32;
        assert_eq!(out[SPARK_FRAMES - 1], newest);
        assert_eq!(out[0], newest - (SPARK_FRAMES as f32 - 1.0));
        assert_eq!(t.recent(0).unwrap().frame_ms, newest);
    }

    #[test]
    fn garbage_samples_are_ignored() {
        let mut t = Telemetry::new();
        for ms in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
            t.push_frame_sample(sample(ms));
        }
        t.push_frame_sample(FrameSample {
            frame_ms: 10.0,
            gpu_ms: Some(f32::NAN),
            cpu_ms: 1.0,
        });
        assert!(t.is_empty());
        assert_eq!(t.stats(), PerfStats::default());
    }

    #[test]
    fn clearing_drops_stalls_and_unknown_cpu_samples_do_not_reduce_the_mean() {
        let mut t = Telemetry::new();
        t.push_frame_sample(sample(330.0));
        t.clear();
        assert!(t.is_empty());
        t.push_frame_sample(FrameSample { frame_ms: 10.0, ..Default::default() });
        t.push_frame_sample(sample(10.0));
        assert_eq!(t.stats().cpu_ms, 6.0);
        assert_eq!(t.stats().low1_fps, 100.0);
    }

    #[test]
    fn a_short_history_still_reports() {
        let mut t = Telemetry::new();
        t.push_frame_sample(sample(20.0));
        let s = t.stats();
        assert_eq!(s.samples, 1);
        assert!((s.fps - 50.0).abs() < 1e-3);
        assert!((s.low1_fps - 50.0).abs() < 1e-3);
    }
}
