use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

pub const TITLE: u32 = 0x3c0e_fa35;
const MOST: f64 = 20.0;

static SUN: Reach = Reach::new();

struct Reach {
    asked: AtomicU32,
    cell: OnceLock<&'static AtomicU32>,
}

impl Reach {
    const fn new() -> Self {
        Self { asked: AtomicU32::new(TITLE), cell: OnceLock::new() }
    }

    fn ask(&self, sharpness: Option<f64>) {
        self.asked.store(factor(sharpness), Ordering::SeqCst);
        self.sync();
    }

    fn placed(&self, cell: &'static AtomicU32) {
        let _ = self.cell.set(cell);
        self.sync();
    }

    fn sync(&self) {
        if let Some(cell) = self.cell.get() {
            cell.store(self.asked.load(Ordering::SeqCst), Ordering::SeqCst);
        }
    }

    fn bits(&self) -> u32 {
        self.cell.get().map_or(TITLE, |cell| cell.load(Ordering::Relaxed))
    }
}

fn factor(sharpness: Option<f64>) -> u32 {
    match sharpness {
        Some(s) if s.is_finite() && s > 1.0 => {
            let s = s.clamp(1.0, MOST);
            ((f64::from(f32::from_bits(TITLE)) / s) as f32).to_bits()
        }
        _ => TITLE,
    }
}

pub fn parse_sharpness(text: &str) -> Option<f64> {
    let percent: f64 = text.trim().trim_end_matches('%').trim_end().parse().ok()?;
    (percent.is_finite() && percent >= 100.0).then(|| (percent / 100.0).min(MOST))
}

pub fn ask(sharpness: Option<f64>) {
    SUN.ask(sharpness);
}

pub fn placed(cell: &'static AtomicU32) {
    SUN.placed(cell);
}

pub fn current_bits() -> u32 {
    SUN.bits()
}

pub fn is_hooked() -> bool {
    SUN.cell.get().is_some()
}

pub fn status() -> String {
    if is_hooked() {
        String::new()
    } else {
        "Not hooked for this build: the game's own shadows.".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn degrees(bits: u32) -> f32 {
        f32::from_bits(bits).to_degrees()
    }

    #[test]
    fn the_title_constant_is_half_a_degree() {
        assert_eq!(f32::from_bits(TITLE), 0.5f32.to_radians());
    }

    #[test]
    fn percent_text_becomes_a_multiplier() {
        for (text, want) in [
            ("100", Some(1.0)),
            ("150", Some(1.5)),
            ("1000", Some(10.0)),
            ("2000", Some(20.0)),
            (" 200% ", Some(2.0)),
            ("5000", Some(20.0)),
            ("50", None),
            ("0", None),
            ("-200", None),
            ("NaN", None),
            ("inf", None),
            ("sharp", None),
            ("", None),
        ] {
            assert_eq!(parse_sharpness(text), want, "{text:?}");
        }
    }

    #[test]
    fn the_factor_divides_the_title_constant() {
        assert_eq!(factor(parse_sharpness("100")), TITLE);
        assert_eq!(factor(parse_sharpness("1000")), ((f64::from(f32::from_bits(TITLE)) / 10.0) as f32).to_bits());
        assert!((degrees(factor(Some(2.0))) - 0.25).abs() < 1e-6);
        assert!((degrees(factor(Some(10.0))) - 0.05).abs() < 1e-6);
    }

    #[test]
    fn past_the_most_is_held_at_the_most() {
        let most = ((f64::from(f32::from_bits(TITLE)) / 20.0) as f32).to_bits();
        for s in [20.0, 20.5, 500.0, f64::MAX] {
            assert_eq!(factor(Some(s)), most, "{s}");
        }
    }

    #[test]
    fn nothing_usable_leaves_the_title_constant() {
        for s in [None, Some(f64::NAN), Some(f64::INFINITY), Some(f64::NEG_INFINITY), Some(0.0), Some(-3.0), Some(0.5), Some(1.0)] {
            assert_eq!(factor(s), TITLE, "{s:?}");
        }
    }

    #[test]
    fn asks_before_and_after_the_cell_is_placed_reach_it() {
        static FLOAT: AtomicU32 = AtomicU32::new(TITLE);
        let reach = Reach::new();
        reach.ask(Some(10.0));
        assert_eq!(reach.bits(), TITLE);
        assert_eq!(FLOAT.load(Ordering::SeqCst), TITLE);
        reach.placed(&FLOAT);
        assert_eq!(FLOAT.load(Ordering::SeqCst), factor(Some(10.0)));
        assert_eq!(reach.bits(), factor(Some(10.0)));
        reach.ask(Some(3.0));
        assert_eq!(FLOAT.load(Ordering::SeqCst), factor(Some(3.0)));
        reach.ask(None);
        assert_eq!(FLOAT.load(Ordering::SeqCst), TITLE);
    }
}
