//! `LARP_INTERP_HIGH_HALF`: 16-bit pixel interpolation (`v_interp_p2_f16`)
//! into the HIGH half of its destination register.
//!
//! The VOP3 form carries op_sel in bits 11 to 14 of its first dword; bit 14
//! (op_sel[3]) is the destination half of a 16-bit result, as for every
//! other 16-bit VOP3 operation (`write_half`). Distinct from the attribute
//! half the instruction reads (`high`, bit 8 of its first source field,
//! `Operand::Attr::high`), which the lowering already honours. Without this
//! fix, the lowering wrote the low half regardless of op_sel[3] and ignored
//! clamp and output modifier.
//!
//! Default: `1` (live). Set `LARP_INTERP_HIGH_HALF=0` (or `off`) to revert to
//! legacy low-half lowering, or `report` to count without changing output.

use std::collections::BTreeMap;
use crate::det::HashSet;
use std::sync::Mutex;

use crate::gfx10::Fields;
use crate::ir::Program;
use crate::native::HwStage;

/// The mode of [`interp_high_half`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpHigh {
    Off,
    Report,
    Live,
}

impl InterpHigh {
    pub fn name(self) -> &'static str {
        match self {
            InterpHigh::Off => "0",
            InterpHigh::Report => "report",
            InterpHigh::Live => "1",
        }
    }
}

/// Parses `LARP_INTERP_HIGH_HALF` (default `Live` when unset; `0`/`off` disables).
fn parse(v: Option<&str>) -> (InterpHigh, Option<String>) {
    let Some(v) = v else {
        return (InterpHigh::Live, None);
    };
    let v = v.trim().to_ascii_lowercase();
    match v.as_str() {
        "" | "1" | "on" => (InterpHigh::Live, None),
        "0" | "off" => (InterpHigh::Off, None),
        "report" => (InterpHigh::Report, None),
        _ => (InterpHigh::Live, Some(v)),
    }
}

pub fn interp_high_half_setting() -> (InterpHigh, Option<&'static str>) {
    static SET: std::sync::OnceLock<(InterpHigh, Option<&'static str>)> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var_os("LARP_INTERP_HIGH_HALF");
        let (mode, unknown) = parse(v.as_ref().map(|v| v.to_string_lossy()).as_deref());
        (mode, unknown.map(|u| &*Box::leak(u.into_boxed_str())))
    })
}

/// The mode translations run in (`LARP_INTERP_HIGH_HALF`, part of the
/// shader cache's key, `crate::SWITCHES`).
pub fn interp_high_half() -> InterpHigh {
    interp_high_half_setting().0
}

#[derive(Default, Clone, Copy)]
struct Counts {
    p2_f16: u64,
    dst_high: u64,
    clamp: u64,
    omod: u64,
    attr_high: u64,
    programs: u64,
    programs_high: u64,
}

struct Tally {
    by_stage: BTreeMap<HwStage, Counts>,
    seen: HashSet<u64>,
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);

/// Scans program `p` (hash `hash`, of `stage`) once when `report` mode is active.
pub(super) fn scan(hash: u64, stage: HwStage, p: &Program) {
    if interp_high_half() != InterpHigh::Report {
        return;
    }
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_with(|| Tally {
        by_stage: BTreeMap::new(),
        seen: HashSet::default(),
    });
    if !t.seen.insert(hash) {
        return;
    }
    let mut c = Counts {
        programs: 1,
        ..Counts::default()
    };
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        if inst.name() != "v_interp_p2_f16" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        c.p2_f16 += 1;
        c.dst_high += u64::from(v.opsel >> 3 & 1 != 0);
        c.clamp += u64::from(v.clamp);
        c.omod += u64::from(v.omod != 0);
        c.attr_high += u64::from(matches!(
            v.src.first(),
            Some(crate::gfx10::Operand::Attr { high: true, .. })
        ));
    }
    c.programs_high = u64::from(c.dst_high > 0);
    let s = t.by_stage.entry(stage).or_default();
    s.p2_f16 += c.p2_f16;
    s.dst_high += c.dst_high;
    s.clamp += c.clamp;
    s.omod += c.omod;
    s.attr_high += c.attr_high;
    s.programs += c.programs;
    s.programs_high += c.programs_high;
}

pub fn summary() -> Option<String> {
    let mode = interp_high_half();
    if mode != InterpHigh::Report {
        return None;
    }
    let t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let stages: Vec<String> = t
        .as_ref()
        .map(|t| {
            t.by_stage
                .iter()
                .map(|(stage, c)| {
                    format!(
                        "{stage:?}: programs {} (with a high-half write {}), v_interp_p2_f16 {}: op_sel[3] high half {}, \
                         clamp {}, omod {}, attribute high half read {}",
                        c.programs, c.programs_high, c.p2_f16, c.dst_high, c.clamp, c.omod, c.attr_high
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    Some(format!(
        "interp high half (LARP_INTERP_HIGH_HALF={}): {}",
        mode.name(),
        if stages.is_empty() {
            "none yet".to_owned()
        } else {
            stages.join("; ")
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::{InterpHigh, parse};

    #[test]
    fn the_switch_defaults_live_and_parses_overrides() {
        assert_eq!(parse(None).0, InterpHigh::Live);
        assert_eq!(parse(Some("0")).0, InterpHigh::Off);
        assert_eq!(parse(Some("off")).0, InterpHigh::Off);
        assert_eq!(parse(Some(" Report ")).0, InterpHigh::Report);
        assert_eq!(parse(Some("1")).0, InterpHigh::Live);
        let (mode, unknown) = parse(Some("yes"));
        assert_eq!(mode, InterpHigh::Live);
        assert_eq!(unknown.as_deref(), Some("yes"));
    }
}
