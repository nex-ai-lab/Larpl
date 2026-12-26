//! Turns capacitive DualSense contacts into deltas for the existing map camera.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use super::{PADS, PadConnection};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Finger {
    pub(super) id: u8,
    pub(super) at: [f32; 2],
}

pub(super) type Fingers = [Option<Finger>; 2];

#[derive(Debug, PartialEq)]
enum Motion {
    Pan { from: [f32; 2], to: [f32; 2] },
    Pinch(f32),
}

fn motion(old: Fingers, new: Fingers) -> Option<Motion> {
    // Contact IDs prevent a jump when a fresh finger replaces one in the same slot.
    let mut old = old.into_iter().flatten();
    let mut new = new.into_iter().flatten();
    let (o, n) = (old.next()?, new.next()?);
    match (old.next(), new.next()) {
        (None, None) if o.id == n.id && o.at != n.at => Some(Motion::Pan {
            from: o.at,
            to: n.at,
        }),
        (Some(o2), Some(n2))
            if (o.id == n.id && o2.id == n2.id) || (o.id == n2.id && o2.id == n.id) =>
        {
            let distance = |p: Finger, q: Finger| {
                (p.at[0] - q.at[0]).hypot((p.at[1] - q.at[1]) * (1080.0 / 1920.0))
            };
            let before = distance(o, o2);
            let after = distance(n, n2);
            if before > 0.015 && after > 0.015 && before != after {
                Some(Motion::Pinch((after / before).ln().clamp(-0.35, 0.35)))
            } else {
                None
            }
        }
        _ => None,
    }
}

// 0: resolve the startup flag, 1: disabled, 2: enabled.
static ENABLED: AtomicU8 = AtomicU8::new(0);

pub(super) fn enabled() -> bool {
    let cached = ENABLED.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let enabled = std::env::var("LARP_DS_TOUCHPAD_MAP")
        .ok()
        .as_deref()
        .and_then(crate::settings::lmb_config::parse_tolerant_bool)
        .unwrap_or(true);
    let initial = if enabled { 2 } else { 1 };
    ENABLED
        .compare_exchange(0, initial, Ordering::Relaxed, Ordering::Relaxed)
        .map_or_else(|new| new == 2, |_| initial == 2)
}

pub(super) fn set_enabled(on: bool) {
    ENABLED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    if !on {
        reset();
    }
}

type Contact = (PadConnection, Fingers);
static PREVIOUS: Mutex<Option<Contact>> = Mutex::new(None);

pub(super) fn reset() {
    super::lock(&PREVIOUS).take();
    crate::mapmouse::clear_touchpad();
}

pub(super) fn poll(contact: Option<Contact>) {
    let old = std::mem::replace(&mut *super::lock(&PREVIOUS), contact);
    let (Some((before, previous)), Some((now, fingers))) = (old, contact) else {
        return;
    };
    if before != now {
        crate::mapmouse::clear_touchpad();
        return;
    }
    match motion(previous, fingers) {
        Some(Motion::Pan { from, to }) => crate::mapmouse::touchpad_pan(from, to),
        Some(Motion::Pinch(log_ratio)) => crate::mapmouse::touchpad_pinch(log_ratio),
        None => {}
    }
}

/// Choose one device for a gesture. A different connection always starts afresh.
pub(super) fn contact(
    connections: [Option<PadConnection>; PADS],
    hands: [Fingers; PADS],
) -> Option<Contact> {
    connections
        .into_iter()
        .zip(hands)
        .find_map(|(connection, fingers)| {
            fingers
                .iter()
                .any(Option::is_some)
                .then_some((connection?, fingers))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(id: u8, x: f32, y: f32) -> Option<Finger> {
        Some(Finger { id, at: [x, y] })
    }

    #[test]
    fn swipe_uses_only_a_continuing_single_contact() {
        assert_eq!(
            motion([f(1, 0.2, 0.3), None], [None, f(1, 0.4, 0.35)]),
            Some(Motion::Pan {
                from: [0.2, 0.3],
                to: [0.4, 0.35]
            })
        );
        assert_eq!(
            motion([f(1, 0.2, 0.3), None], [f(2, 0.4, 0.35), None]),
            None
        );
        assert_eq!(
            motion([f(1, 0.2, 0.3), None], [f(1, 0.4, 0.35), f(2, 0.6, 0.3)]),
            None
        );
        assert_eq!(
            motion([f(1, 0.2, 0.3), f(2, 0.5, 0.3)], [f(1, 0.4, 0.35), None]),
            None
        );
    }

    #[test]
    fn pinch_uses_distance_regardless_of_slot_order_and_direction() {
        let close = [f(1, 0.35, 0.5), f(2, 0.65, 0.5)];
        let wide = [f(2, 0.7, 0.5), f(1, 0.3, 0.5)];
        let Some(Motion::Pinch(out)) = motion(close, wide) else {
            panic!("missing pinch")
        };
        let Some(Motion::Pinch(back)) = motion(wide, close) else {
            panic!("missing reverse pinch")
        };
        assert!((out - (4.0_f32 / 3.0).ln()).abs() < 0.0001);
        assert!((out + back).abs() < 0.0001);
    }
}
