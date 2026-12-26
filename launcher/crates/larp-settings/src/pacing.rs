use crate::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CapRequest {
    Off,
    Auto,
    ShownMilliHz(u32),
}
impl std::str::FromStr for CapRequest {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let s = s.trim();
        match s {
            "" | "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            _ => {
                let (int, frac) = s.split_once('.').unwrap_or((s, ""));
                ensure!(
                    !int.is_empty()
                        && !s.ends_with('.')
                        && frac.len() <= 3
                        && int.bytes().chain(frac.bytes()).all(|x| x.is_ascii_digit()),
                    "invalid shown FPS"
                );
                let n = format!("{int}{frac:0<3}").parse::<u32>()?;
                ensure!((10000..=1000000).contains(&n));
                Ok(Self::ShownMilliHz(n))
            }
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Display {
    pub num: u64,
    pub den: u64,
    pub vrr_confirmed_or_assumed: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub requested: u8,
    pub supported: u8,
    pub memory_limit: u8,
    pub handheld: bool,
    pub hard_floor: Option<u32>,
    pub accept_58: bool,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            requested: 1,
            supported: 1,
            memory_limit: 1,
            handheld: false,
            hard_floor: None,
            accept_58: false,
        }
    }
}
#[derive(Debug, PartialEq)]
pub struct CapPlan {
    pub effective_m: u8,
    pub base_millihz: u32,
    pub interval_us: u32,
    pub fallback_ns: u64,
    pub exceeds_ceiling: bool,
    pub low_base: bool,
}
fn ceiling(d: Display) -> Option<(u128, u128)> {
    let n = u128::from(d.num);
    let den = u128::from(d.den);
    if den == 0 || n < 10 * den || n > 1000 * den || !d.vrr_confirmed_or_assumed {
        return None;
    }
    Some((
        n.checked_mul(3600 * den - n)?,
        den.checked_mul(den)?.checked_mul(3600)?,
    ))
}
/// None for effective_fg selects the highest allowed multiplier for a preview.
/// Some(m) uses the runtime-confirmed count, even when the request differs.
pub fn resolve_cap(
    request: CapRequest,
    display: Option<Display>,
    effective_fg: Option<u8>,
    policy: Policy,
) -> Option<CapPlan> {
    let cap = display.and_then(ceiling);
    let max = policy
        .requested
        .min(policy.supported)
        .min(policy.memory_limit)
        .clamp(1, 6);
    let floor = policy
        .hard_floor
        .unwrap_or(if policy.handheld { 45 } else { 60 });
    let (m, base, den, over) = match request {
        CapRequest::Off => return None,
        CapRequest::Auto => {
            let (n, d) = cap?;
            let r = display?;
            let mhz = n.checked_mul(1000)? / d;
            let m = effective_fg.unwrap_or_else(|| {
                (2..=max)
                    .rev()
                    .find(|&i| {
                        let b = mhz / u128::from(i);
                        b >= 1000 * u128::from(floor)
                            || (i == 2
                                && policy.accept_58
                                && policy.hard_floor.is_none()
                                && (1195 * u128::from(r.den)..=1205 * u128::from(r.den))
                                    .contains(&(10 * u128::from(r.num))))
                    })
                    .unwrap_or(1)
            });
            (m, mhz / u128::from(m.max(1)), 1000, false)
        }
        CapRequest::ShownMilliHz(n) if (10000..=1000000).contains(&n) => {
            let m = effective_fg.unwrap_or(max);
            let over = if let Some((a, b)) = cap {
                u128::from(n).checked_mul(b)? > a.checked_mul(1000)?
            } else {
                false
            };
            (m, u128::from(n), 1000 * u128::from(m), over)
        }
        _ => return None,
    };
    if !(1..=6).contains(&m) || base < den || base > 1000 * den {
        return None;
    }
    Some(CapPlan {
        effective_m: m,
        base_millihz: (base * 1000 / den).try_into().ok()?,
        interval_us: (1_000_000 * den).div_ceil(base).try_into().ok()?,
        fallback_ns: (1_000_000_000 * den).div_ceil(base).try_into().ok()?,
        exceeds_ceiling: over,
        low_base: base < u128::from(floor) * den,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn preview(n: u64, d: u64, accept_58: bool, hard_floor: Option<u32>) -> Option<CapPlan> {
        resolve_cap(
            CapRequest::Auto,
            Some(Display {
                num: n,
                den: d,
                vrr_confirmed_or_assumed: true,
            }),
            None,
            Policy {
                requested: 6,
                supported: 6,
                memory_limit: 6,
                accept_58,
                hard_floor,
                ..Default::default()
            },
        )
    }
    #[test]
    fn refresh_table() {
        for (r, m, b, us) in [
            (60, 1, 59000, 16950),
            (120, 2, 58000, 17242),
            (144, 2, 69120, 14468),
            (165, 2, 78718, 12704),
            (240, 3, 74666, 13393),
            (360, 5, 64800, 15433),
        ] {
            let p = preview(r, 1, true, None).unwrap();
            assert_eq!((p.effective_m, p.base_millihz, p.interval_us), (m, b, us))
        }
    }
    #[test]
    fn fractions_and_floor() {
        for (n, d, b) in [
            (60000, 1001, 58942),
            (120000, 1001, 115888),
            (120, 1, 116000),
        ] {
            assert_eq!(preview(n, d, true, Some(60)).unwrap().base_millihz, b)
        }
        for n in [119500, 119880, 120500] {
            assert_eq!(preview(n, 1000, true, None).unwrap().effective_m, 2)
        }
        assert_eq!(preview(120, 1, false, None).unwrap().effective_m, 1)
    }
    #[test]
    fn manual_confirmed() {
        let p = resolve_cap(
            "137.5".parse().unwrap(),
            Some(Display {
                num: 120,
                den: 1,
                vrr_confirmed_or_assumed: true,
            }),
            Some(2),
            Policy {
                requested: 3,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(p.exceeds_ceiling);
        assert_eq!(
            (p.base_millihz, p.interval_us, p.fallback_ns),
            (68750, 14546, 14545455)
        )
    }
    #[test]
    fn invalid() {
        for s in ["-1", "inf", "1000.001", "10.0000", "1e3", "10.", "9"] {
            assert!(s.parse::<CapRequest>().is_err())
        }
        for (n, d) in [(0, 1), (120, 0), (u64::MAX, u64::MAX / 120)] {
            assert!(preview(n, d, false, None).is_none())
        }
    }
}
