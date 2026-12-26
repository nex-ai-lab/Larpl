use crate::theme::SpringToken;

pub const SETTLE_DISTANCE_PX: f64 = 0.5;
pub const SETTLE_SPEED_PX_S: f64 = 5.0;
pub const SNAP_GAP_S: f64 = 0.100;
const CRITICAL_EPSILON: f64 = 1e-9;
const HYPERBOLIC_LIMIT: f64 = 40.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spring {
    pub x0: f64,
    pub v0: f64,
    pub target: f64,
    pub k: f64,
    pub zeta: f64,
    pub t0: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringState {
    pub x: f64,
    pub v: f64,
}

impl Spring {
    pub fn at_rest(x: f64, token: SpringToken, t: f64) -> Self {
        Self {
            x0: x,
            v0: 0.0,
            target: x,
            k: token.k,
            zeta: token.zeta,
            t0: t,
        }
    }

    pub fn eval(&self, now: f64) -> SpringState {
        let t = (now - self.t0).max(0.0);
        let w = self.k.sqrt();
        let a = self.zeta * w;
        let d = self.x0 - self.target;
        let (c, s, decay) = self.basis(a, t);
        SpringState {
            x: self.target + decay * (d * c + (self.v0 + a * d) * s),
            v: decay * (self.v0 * c - (a * self.v0 + self.k * d) * s),
        }
    }

    fn basis(&self, a: f64, t: f64) -> (f64, f64, f64) {
        let disc = self.k - a * a;
        if self.zeta == 1.0 || disc.abs() < CRITICAL_EPSILON {
            return (1.0, t, (-a * t).exp());
        }
        if self.zeta < 1.0 {
            let b = disc.sqrt();
            let bt = b * t;
            let s = if bt.abs() < 1e-6 {
                t * (1.0 - bt * bt / 6.0)
            } else {
                bt.sin() / b
            };
            return (bt.cos(), s, (-a * t).exp());
        }
        let b = (-disc).sqrt();
        let bt = b * t;
        if bt > HYPERBOLIC_LIMIT {
            let grow = ((b - a) * t).exp() * 0.5;
            return (grow, grow / b, 1.0);
        }
        let s = if bt < 1e-6 {
            t * (1.0 + bt * bt / 6.0)
        } else {
            bt.sinh() / b
        };
        (bt.cosh(), s, (-a * t).exp())
    }

    pub fn retarget(&mut self, target: f64, t_event: f64) {
        let state = self.eval(t_event);
        self.x0 = state.x;
        self.v0 = state.v;
        self.t0 = t_event;
        self.target = target;
    }

    pub fn is_settled(&self, now: f64) -> bool {
        let s = self.eval(now);
        (s.x - self.target).abs() < SETTLE_DISTANCE_PX && s.v.abs() < SETTLE_SPEED_PX_S
    }

    pub fn sample(&mut self, now: f64, previous_display: Option<f64>) -> f64 {
        let gap = previous_display.map(|p| now - p).unwrap_or(0.0);
        if gap > SNAP_GAP_S || self.is_settled(now) {
            *self = Spring::at_rest(
                self.target,
                SpringToken {
                    name: "",
                    k: self.k,
                    zeta: self.zeta,
                },
                now,
            );
            return self.target;
        }
        self.eval(now).x
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetargetEvent {
    pub t: f64,
    pub target: f64,
}

pub fn reference_trace(
    token: SpringToken,
    start: f64,
    events: &[RetargetEvent],
    hz: f64,
    duration: f64,
) -> Vec<f64> {
    let mut spring = Spring::at_rest(start, token, 0.0);
    let mut pending = events.iter().peekable();
    let steps = (duration * hz).round() as usize;
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f64 / hz;
        while let Some(e) = pending.next_if(|e| e.t <= t) {
            spring.retarget(e.target, e.t);
        }
        out.push(spring.eval(t).x);
    }
    out
}

pub fn interpolate_trace(trace: &[f64], hz: f64, t: f64) -> f64 {
    let f = t * hz;
    let i = (f.floor() as usize).min(trace.len() - 2);
    let frac = f - i as f64;
    trace[i] + (trace[i + 1] - trace[i]) * frac
}

#[derive(Clone, Copy, Debug)]
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub fn jittered_frame_times(hz: f64, jitter: f64, duration: f64, seed: u64) -> Vec<f64> {
    let mut rng = Lcg(seed);
    let mut t = 0.0;
    let mut out = Vec::new();
    while t <= duration {
        out.push(t);
        t += (1.0 / hz) * (1.0 + jitter * (2.0 * rng.next_f64() - 1.0));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetargetClock {
    EventTimestamp,
    FrameTime,
}

pub fn frame_trace(
    token: SpringToken,
    start: f64,
    events: &[RetargetEvent],
    frames: &[f64],
    clock: RetargetClock,
) -> Vec<f64> {
    let mut spring = Spring::at_rest(start, token, 0.0);
    let mut pending = events.iter().peekable();
    frames
        .iter()
        .map(|&t| {
            while let Some(e) = pending.next_if(|e| e.t <= t) {
                let when = match clock {
                    RetargetClock::EventTimestamp => e.t,
                    RetargetClock::FrameTime => t,
                };
                spring.retarget(e.target, when);
            }
            spring.eval(t).x
        })
        .collect()
}

pub fn max_error_vs_reference(token: SpringToken, hz: f64, seed: u64, clock: RetargetClock) -> f64 {
    let events = standard_events();
    let duration = 1.2;
    let reference = reference_trace(token, 0.0, &events, 1000.0, duration + 0.01);
    let frames = jittered_frame_times(hz, 0.20, duration, seed);
    let sampled = frame_trace(token, 0.0, &events, &frames, clock);
    frames
        .iter()
        .zip(&sampled)
        .map(|(&t, &x)| (x - interpolate_trace(&reference, 1000.0, t)).abs())
        .fold(0.0, f64::max)
}

pub fn standard_events() -> [RetargetEvent; 3] {
    [
        RetargetEvent {
            t: 0.0,
            target: 400.0,
        },
        RetargetEvent {
            t: 0.080,
            target: 600.0,
        },
        RetargetEvent {
            t: 0.150,
            target: 250.0,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{
        SPRING_FOCUS, SPRING_PAGE, SPRING_SNAP, SPRING_TOGGLE, SPRINGS, SpringToken,
    };

    const RATES: [f64; 6] = [30.0, 60.0, 120.0, 144.0, 240.0, 360.0];

    #[test]
    fn every_token_stays_under_half_a_pixel_at_every_rate_with_jitter() {
        let mut worst: f64 = 0.0;
        for token in SPRINGS {
            for hz in RATES {
                for seed in 1..=8u64 {
                    let e = max_error_vs_reference(
                        token,
                        hz,
                        seed * 7919 + hz as u64,
                        RetargetClock::EventTimestamp,
                    );
                    assert!(e < 0.5, "{} at {hz} Hz seed {seed}: {e} px", token.name);
                    worst = worst.max(e);
                }
            }
        }
        eprintln!("spring harness worst error {worst:.6} px");
    }

    #[test]
    fn frame_time_retargeting_is_caught_by_the_harness() {
        let e = max_error_vs_reference(SPRING_FOCUS, 30.0, 3, RetargetClock::FrameTime);
        assert!(
            e > 0.5,
            "frame-time retarget should fail the harness, got {e}"
        );
    }

    #[test]
    fn semi_implicit_euler_is_caught_by_the_harness() {
        let events = standard_events();
        let reference = reference_trace(SPRING_TOGGLE, 0.0, &events, 1000.0, 1.21);
        let frames = jittered_frame_times(30.0, 0.2, 1.2, 11);
        let (mut x, mut v, mut target) = (0.0f64, 0.0f64, 0.0f64);
        let mut pending = events.iter().peekable();
        let mut prev = 0.0;
        let mut worst: f64 = 0.0;
        let c = 2.0 * SPRING_TOGGLE.zeta * SPRING_TOGGLE.k.sqrt();
        for &t in &frames {
            while let Some(e) = pending.next_if(|e| e.t <= t) {
                target = e.target;
            }
            let dt = t - prev;
            prev = t;
            v += (-SPRING_TOGGLE.k * (x - target) - c * v) * dt;
            x += v * dt;
            worst = worst.max((x - interpolate_trace(&reference, 1000.0, t)).abs());
        }
        assert!(worst > 0.5, "euler should fail the harness, got {worst}");
    }

    fn numeric_velocity(s: &Spring, t: f64) -> f64 {
        let h = 1e-6;
        (s.eval(t + h).x - s.eval(t - h).x) / (2.0 * h)
    }

    #[test]
    fn velocity_is_the_exact_derivative_in_all_three_regimes() {
        let regimes = [
            SpringToken {
                name: "under",
                k: 900.0,
                zeta: 0.5,
            },
            SpringToken {
                name: "critical",
                k: 900.0,
                zeta: 1.0,
            },
            SpringToken {
                name: "over",
                k: 900.0,
                zeta: 1.7,
            },
        ];
        for token in regimes {
            let mut s = Spring::at_rest(0.0, token, 0.0);
            s.v0 = 350.0;
            s.target = 400.0;
            for t in [0.01, 0.05, 0.13, 0.31, 0.7] {
                let analytic = s.eval(t).v;
                let numeric = numeric_velocity(&s, t);
                assert!(
                    (analytic - numeric).abs() < 1e-3 * analytic.abs().max(1.0),
                    "{}: t={t} {analytic} vs {numeric}",
                    token.name
                );
            }
        }
    }

    #[test]
    fn regimes_agree_continuously_near_critical_damping() {
        let base = |zeta| {
            let mut s = Spring::at_rest(
                0.0,
                SpringToken {
                    name: "",
                    k: 1400.0,
                    zeta,
                },
                0.0,
            );
            s.target = 400.0;
            s.v0 = -120.0;
            s.eval(0.07)
        };
        let (lo, mid, hi) = (base(1.0 - 1e-7), base(1.0), base(1.0 + 1e-7));
        assert!((lo.x - mid.x).abs() < 1e-3 && (hi.x - mid.x).abs() < 1e-3);
        assert!((lo.v - mid.v).abs() < 1e-2 && (hi.v - mid.v).abs() < 1e-2);
    }

    #[test]
    fn overdamped_long_gaps_stay_finite() {
        let mut s = Spring::at_rest(
            0.0,
            SpringToken {
                name: "",
                k: 10.0,
                zeta: 40.0,
            },
            0.0,
        );
        s.target = 400.0;
        let state = s.eval(1.0e6);
        assert!(state.x.is_finite() && state.v.is_finite());
        assert!((state.x - 400.0).abs() < 1.0);
    }

    #[test]
    fn retarget_preserves_position_and_velocity_at_the_event_timestamp() {
        let mut s = Spring::at_rest(0.0, SPRING_SNAP, 0.0);
        s.retarget(400.0, 0.0);
        let before = s.eval(0.08);
        s.retarget(600.0, 0.08);
        let after = s.eval(0.08);
        assert!((before.x - after.x).abs() < 1e-9);
        assert!((before.v - after.v).abs() < 1e-9);
    }

    #[test]
    fn focus_and_page_never_overshoot() {
        for token in [SPRING_FOCUS, SPRING_PAGE] {
            let mut s = Spring::at_rest(0.0, token, 0.0);
            s.retarget(400.0, 0.0);
            for i in 0..2000 {
                assert!(s.eval(i as f64 * 0.001).x <= 400.0 + 1e-9);
            }
        }
    }

    #[test]
    fn toggle_overshoots_about_four_point_six_percent() {
        let mut s = Spring::at_rest(0.0, SPRING_TOGGLE, 0.0);
        s.retarget(400.0, 0.0);
        let peak = (0..1000)
            .map(|i| s.eval(i as f64 * 0.0005).x)
            .fold(f64::MIN, f64::max);
        let overshoot = (peak - 400.0) / 400.0 * 100.0;
        assert!((overshoot - 4.6).abs() < 0.2, "{overshoot}");
    }

    #[test]
    fn settle_and_snap_rules() {
        let mut s = Spring::at_rest(0.0, SPRING_FOCUS, 0.0);
        s.retarget(400.0, 0.0);
        assert!(!s.is_settled(0.05));
        assert!(s.is_settled(0.40));
        let mut gap = s;
        assert_eq!(gap.sample(0.05, Some(0.05 - 0.2)), 400.0);
        assert_eq!(gap.v0, 0.0);
    }
}
