use larp_ui::motion::Spring;
use larp_ui::theme::SpringToken;

const UNIT_SCALE: f64 = 1000.0;
const PX_SCALE: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anim {
    spring: Spring,
    token: SpringToken,
    scale: f64,
}

impl Anim {
    pub fn unit(value: f32, token: SpringToken, t: f64) -> Self {
        Self::with_scale(value, token, t, UNIT_SCALE)
    }

    pub fn px(value: f32, token: SpringToken, t: f64) -> Self {
        Self::with_scale(value, token, t, PX_SCALE)
    }

    fn with_scale(value: f32, token: SpringToken, t: f64, scale: f64) -> Self {
        Self {
            spring: Spring::at_rest(value as f64 * scale, token, t),
            token,
            scale,
        }
    }

    pub fn set(&mut self, target: f32, t: f64, instant: bool) {
        let goal = target as f64 * self.scale;
        if instant {
            self.spring = Spring::at_rest(goal, self.token, t);
        } else if self.spring.target != goal {
            self.spring.retarget(goal, t);
        }
    }

    pub fn target(&self) -> f32 {
        (self.spring.target / self.scale) as f32
    }

    pub fn settled(&self, t: f64) -> bool {
        self.spring.is_settled(t)
    }

    pub fn value(&self, t: f64) -> f32 {
        if self.settled(t) {
            return self.target();
        }
        (self.spring.eval(t).x / self.scale) as f32
    }

    pub fn resting_at(&self, value: f32, t: f64) -> bool {
        self.target() == value && self.settled(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_ui::theme::{SPRING_SHEET, SPRING_TOAST};

    #[test]
    fn a_unit_anim_settles_exactly_on_its_target() {
        let mut a = Anim::unit(0.0, SPRING_SHEET, 0.0);
        a.set(1.0, 0.0, false);
        assert!(a.value(0.05) > 0.0 && a.value(0.05) < 1.0);
        assert!(!a.settled(0.05));
        assert_eq!(a.value(3.0), 1.0);
        assert!(a.resting_at(1.0, 3.0));
    }

    #[test]
    fn sampling_rate_never_changes_the_curve() {
        let mut a = Anim::unit(0.0, SPRING_TOAST, 0.0);
        a.set(1.0, 0.0, false);
        for hz in [30.0, 60.0, 120.0, 240.0, 360.0] {
            let mut b = Anim::unit(0.0, SPRING_TOAST, 0.0);
            b.set(1.0, 0.0, false);
            let frames = (0.6 * hz) as usize;
            for i in 0..=frames {
                let t = i as f64 / hz;
                assert_eq!(a.value(t), b.value(t), "{hz} Hz frame {i}");
            }
        }
    }

    #[test]
    fn retargeting_to_the_same_goal_keeps_the_motion() {
        let mut a = Anim::unit(0.0, SPRING_SHEET, 0.0);
        a.set(1.0, 0.0, false);
        let before = a.value(0.1);
        a.set(1.0, 0.08, false);
        assert_eq!(a.value(0.1), before);
    }

    #[test]
    fn instant_set_jumps_and_rests() {
        let mut a = Anim::px(0.0, SPRING_SHEET, 0.0);
        a.set(300.0, 1.0, true);
        assert_eq!(a.value(1.0), 300.0);
        assert!(a.settled(1.0));
    }
}
