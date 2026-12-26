//! What the actuators get: the DualSense runs them from 3 kHz samples and
//! takes every 16th sample of a 48 kHz USB stream without filtering it
//! first, so tones above 1.5 kHz fold back into a buzz. The PS5 sends 3 kHz
//! samples, which hold nothing above that: each channel is clamped and
//! low-passed below 1.5 kHz, over USB and before the Bluetooth stream is
//! thinned to 3 kHz.

use std::sync::LazyLock;

const TAPS: usize = 385;
const CUTOFF_HZ: f64 = 1300.0;
const BETA: f64 = 5.0;
const RATE: f64 = 48_000.0;

static FILTER: LazyLock<[f32; TAPS]> = LazyLock::new(|| {
    let bessel_i0 = |x: f64| {
        let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
        while term > 1e-12 * sum {
            term *= (x / (2.0 * k)).powi(2);
            sum += term;
            k += 1.0;
        }
        sum
    };
    let middle = (TAPS - 1) as f64 / 2.0;
    let cut = 2.0 * CUTOFF_HZ / RATE;
    let taps: Vec<f64> = (0..TAPS)
        .map(|n| {
            let m = n as f64 - middle;
            let sinc = if m == 0.0 {
                1.0
            } else {
                (std::f64::consts::PI * cut * m).sin() / (std::f64::consts::PI * cut * m)
            };
            let r = m / middle;
            sinc * bessel_i0(BETA * (1.0 - r * r).sqrt()) / bessel_i0(BETA)
        })
        .collect();
    let sum: f64 = taps.iter().sum();
    std::array::from_fn(|n| (taps[n] / sum) as f32)
});

/// One stream's low-pass on the way to the pad, per channel.
pub(super) struct Band {
    history: Box<[[f32; 2 * TAPS]; 2]>,
    at: usize,
}

impl Band {
    pub(super) fn new() -> Band {
        Band {
            history: Box::new([[0.0; 2 * TAPS]; 2]),
            at: 0,
        }
    }

    /// The filtered frame for the next input frame, each channel in -1..=1.
    pub(super) fn push(&mut self, frame: [f32; 2]) -> [f32; 2] {
        for (history, x) in self.history.iter_mut().zip(frame) {
            let x = if x.is_finite() { x.clamp(-1.0, 1.0) } else { 0.0 };
            history[self.at] = x;
            history[self.at + TAPS] = x;
        }
        self.at = (self.at + 1) % TAPS;
        let at = self.at;
        self.history
            .each_ref()
            .map(|history| dot(&history[at..at + TAPS], &FILTER[..]).clamp(-1.0, 1.0))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = a8.remainder().iter().zip(b8.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in a8.zip(b8) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak_seen_by_pad(hz: f32) -> f32 {
        let mut band = Band::new();
        (0..8 * TAPS)
            .map(|n| (n, band.push([(std::f32::consts::TAU * hz * n as f32 / 48_000.0).sin(); 2])))
            .filter(|&(n, _)| n > 2 * TAPS && n % 16 == 0)
            .fold(0.0, |m, (_, f)| m.max(f[0].abs()))
    }

    #[test]
    fn lows_pass_and_tones_that_would_fold_back_do_not() {
        assert!(peak_seen_by_pad(150.0) > 0.9);
        assert!(peak_seen_by_pad(2900.0) < 0.01);
    }

    #[test]
    fn out_of_range_and_non_finite_input_is_clamped() {
        let mut band = Band::new();
        for _ in 0..2 * TAPS {
            let out = band.push([f32::NAN, 40.0]);
            assert_eq!(out[0], 0.0);
            assert!((-1.0..=1.0).contains(&out[1]));
        }
    }
}
