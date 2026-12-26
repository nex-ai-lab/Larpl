use larp_ui::theme::{Rgba, vd};

pub(super) const WHITE: Rgba = Rgba::hex(0xfffaff);
pub(super) const SUB: Rgba = Rgba::hex(0xc9c6dc);
pub(super) const MUTED: Rgba = Rgba::hex(0x9892b2);
pub(super) const SLIDER_TRACK: Rgba = Rgba::hex(0x574e70);
pub(super) const MOD_ON: Rgba = Rgba::hex(0x2eb8b3);
pub(super) const MOD_TAG: Rgba = Rgba::hex(0x9ccacc);
pub(super) const CYAN: Rgba = Rgba::hex(0x67f4ed);
pub(super) const GREEN: Rgba = Rgba::hex(0x6ee7b7);
pub(super) const PINK: Rgba = Rgba::hex(0xff94b8);
pub(super) const AMBER: Rgba = Rgba::hex(0xffc573);
pub(super) const DARK: Rgba = Rgba::hex(0x14090c);

pub(super) const BASE: Rgba = Rgba::hex(0x100e20);
pub(super) const PANEL: Rgba = Rgba::hex(0x201c33);
pub(super) const RAISED: Rgba = Rgba::hex(0x2a2542);
pub(super) const HOVER: Rgba = Rgba::hex(0x36314c);
pub(super) const LINE: Rgba = Rgba::hex(0x4a415f);
pub(super) const SELECTED: Rgba = Rgba::hex(0x14353e);
pub(super) const INFO: Rgba = Rgba::hex(0x173040);
pub(super) const CAUTION: Rgba = Rgba::hex(0x362238);
pub(super) const ALERT: Rgba = Rgba::hex(0x482239);

pub(super) const DISABLED_FILL: Rgba = Rgba::hex(0x17142a);
pub(super) const DISABLED_LINE: Rgba = Rgba::hex(0x2b263d);
pub(super) const DISABLED_TEXT: Rgba = Rgba::hex(0x837c96);

pub(super) const BRONZE: Rgba = Rgba::hex(0xd99b66);
pub(super) const SILVER: Rgba = Rgba::hex(0xd4dce8);
pub(super) const GOLD: Rgba = Rgba::hex(0xffcf5c);

pub(super) const GRAD: [Rgba; 3] = [AMBER, Rgba::hex(0xff9184), Rgba::hex(0xff75b6)];

pub(super) const RADIUS_SM: f32 = 8.;
pub(super) const RADIUS_MD: f32 = 12.;
pub(super) const RADIUS_LG: f32 = 16.;
pub(super) const ROUND: f32 = vd::RADIUS_PILL;

pub(super) const BTN_SM: f32 = 30.;
pub(super) const BTN_MD: f32 = 40.;
pub(super) const BTN_LG: f32 = 56.;

pub(super) const MODS_ROW_H: f32 = 60.;
pub(super) const MODS_ROW_STRIDE: f32 = MODS_ROW_H + 5.;
pub(super) const TOOL_TILE_H: f32 = 68.;
pub(super) const TOOL_ROW_H: f32 = 44.;
pub(super) const SETUP_DETAIL_H: f32 = 104.;
pub(super) const SETUP_CHECK_H: f32 = 70.;
pub(super) const SCROLL_FADE_H: f32 = 20.;
pub(super) const SCROLL_THUMB_MIN: f32 = 24.;
pub(super) const SLIDER_RING: f32 = 26.;
pub(super) const SCROLL_WIDTH: f32 = 5.;
pub(super) const TOAST_GAP: f32 = 20.;
pub(super) const HEADER_H: f32 = 80.;

pub(super) fn button_radius(height: f32) -> f32 {
    if height <= 34. { RADIUS_SM } else { RADIUS_MD }
}

pub(super) mod font {
    use larp_ui::theme::TypeToken;

    const fn token(size: f32, line: f32) -> TypeToken {
        TypeToken {
            size,
            line,
            semibold: true,
        }
    }

    pub(crate) const DISPLAY: TypeToken = token(44., 56.);
    pub(crate) const TITLE: TypeToken = token(28., 36.);
    pub(crate) const HEADING: TypeToken = token(20., 28.);
    pub(crate) const BODY: TypeToken = token(17.5, 24.);
    pub(crate) const LABEL: TypeToken = token(16., 22.);
    pub(crate) const CAPTION: TypeToken = token(14.5, 20.);

    pub(crate) const BODY_REG: TypeToken = TypeToken {
        size: 16.5,
        semibold: false,
        ..BODY
    };
    pub(crate) const LABEL_REG: TypeToken = TypeToken {
        size: 15.,
        semibold: false,
        ..LABEL
    };
    pub(crate) const CAPTION_REG: TypeToken = TypeToken {
        semibold: false,
        ..CAPTION
    };
}
