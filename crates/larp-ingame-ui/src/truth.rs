use larp_settings_core::pipeline::{
    DlssNrBuild, EffectivePipeline, FeatureStatus, FeatureTruth, FgBackend, FgMultiplier, FixPatch, LatencyMode,
    MfgUnlocker, PipelineIntent, SystemCaps, Upscaler, resolve_pipeline,
};

use crate::line::Line;
use crate::settings::{IdSet, SettingId, Settings, value};

/// The startup pipeline the host resolved at boot and the machine it resolved it for.
#[derive(Clone, Debug)]
pub struct PipelineBase {
    pub intent: PipelineIntent,
    pub caps: SystemCaps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Feature {
    Upscaler,
    RayReconstruction,
    FrameGen,
    MfgUnlocker,
    Dlss5Nr,
    Latency,
    FrameWarp,
    Hdr,
}

impl Feature {
    pub const ALL: [Feature; 8] = [
        Feature::Upscaler,
        Feature::RayReconstruction,
        Feature::FrameGen,
        Feature::MfgUnlocker,
        Feature::Dlss5Nr,
        Feature::Latency,
        Feature::FrameWarp,
        Feature::Hdr,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Feature::Upscaler => "Upscaler",
            Feature::RayReconstruction => "Ray Reconstruction",
            Feature::FrameGen => "Frame Generation",
            Feature::MfgUnlocker => "Multi Frame Gen Unlocker",
            Feature::Dlss5Nr => "DLSS Neural Rendering",
            Feature::Latency => "Latency",
            Feature::FrameWarp => "Frame Warp",
            Feature::Hdr => "HDR",
        }
    }

    pub fn involves(self) -> &'static [SettingId] {
        match self {
            Feature::Upscaler => &[SettingId::Upscaler],
            Feature::RayReconstruction => &[SettingId::RayReconstruction, SettingId::Upscaler],
            Feature::FrameGen => &[SettingId::FrameGen, SettingId::StreamlineFg],
            Feature::MfgUnlocker => &[SettingId::MfgUnlocker],
            Feature::Dlss5Nr => &[SettingId::DlssNr, SettingId::DlssNrBuild],
            Feature::Latency => &[SettingId::Reflex],
            Feature::FrameWarp => &[SettingId::FrameWarpWithFg, SettingId::FrameWarp, SettingId::Reflex],
            Feature::Hdr => &[SettingId::Hdr],
        }
    }

    fn of(self, p: &EffectivePipeline) -> &FeatureTruth {
        match self {
            Feature::Upscaler => &p.upscaler,
            Feature::RayReconstruction => &p.ray_reconstruction,
            Feature::FrameGen => &p.frame_gen,
            Feature::MfgUnlocker => &p.mfg_unlocker,
            Feature::Dlss5Nr => &p.dlss5_nr,
            Feature::Latency => &p.latency,
            Feature::FrameWarp => &p.frame_warp,
            Feature::Hdr => &p.hdr,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Status {
    #[default]
    Active,
    Off,
    Adjusted(Line<160>),
    Blocked {
        reason: Line<160>,
        fix: Option<(SettingId, u16)>,
    },
    Overridden(Line<64>),
}

impl Status {
    pub fn is_warning(&self) -> bool {
        matches!(self, Status::Adjusted(_) | Status::Blocked { .. })
    }

    pub fn fix(&self) -> Option<(SettingId, u16)> {
        match self {
            Status::Blocked { fix, .. } => *fix,
            _ => None,
        }
    }

    pub fn reason(&self) -> &str {
        match self {
            Status::Adjusted(reason) | Status::Blocked { reason, .. } => reason.as_str(),
            Status::Overridden(var) => var.as_str(),
            Status::Active | Status::Off => "",
        }
    }
}

/// What the startup pipeline makes of the sheet's values on this machine, one status per feature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Truth([Status; Feature::ALL.len()]);

impl Truth {
    /// Resolves `s` over the host's boot pipeline; `locked` rows keep the value the host pinned.
    pub fn resolve(s: &Settings, base: &PipelineBase, locked: &IdSet) -> Self {
        let intent = intent(s, base, locked);
        let effective = resolve_pipeline(&intent, &base.caps);
        Self(Feature::ALL.map(|f| status(f.of(&effective), s, locked)))
    }

    pub fn status(&self, f: Feature) -> &Status {
        &self.0[f as usize]
    }

    pub fn warnings(&self) -> impl Iterator<Item = (Feature, &Status)> {
        Feature::ALL
            .into_iter()
            .map(|f| (f, self.status(f)))
            .filter(|(_, s)| s.is_warning())
    }

    pub fn is_empty(&self) -> bool {
        self.warnings().next().is_none()
    }

    pub fn count(&self) -> u32 {
        self.warnings().count() as u32
    }

    pub fn first(&self) -> Option<(Feature, &Status)> {
        self.warnings().next()
    }

    pub fn first_fix(&self) -> Option<(SettingId, u16)> {
        self.warnings().find_map(|(_, s)| s.fix())
    }

    pub fn involves(&self, id: SettingId) -> bool {
        self.warnings().any(|(f, _)| f.involves().contains(&id))
    }
}

/// The startup intent with every known, unlocked sheet value laid over the host's boot intent.
pub fn intent(s: &Settings, base: &PipelineBase, locked: &IdSet) -> PipelineIntent {
    let mut intent = base.intent.clone();
    let token = |id: SettingId| {
        let v = s.known(id).filter(|_| !locked.contains(id))?;
        id.canon()?.tokens.get(usize::from(v)).copied()
    };
    let flag = |id: SettingId| token(id).map(|t| t == "on");
    if let Some(on) = flag(SettingId::RayReconstruction) {
        intent.ray_reconstruction = on;
    }
    if let Some(u) = token(SettingId::Upscaler).and_then(Upscaler::from_token) {
        intent.upscaler = u;
        if s.known(SettingId::Upscaler) == Some(value::UPSCALER_DLSS_RR) {
            intent.ray_reconstruction = true;
        }
    }
    if let Some(b) = token(SettingId::StreamlineFg).and_then(FgBackend::from_token) {
        intent.fg_backend = b;
    }
    if let Some(m) = token(SettingId::FrameGen).and_then(FgMultiplier::from_token) {
        intent.fg_multiplier = m;
    }
    if let Some(m) = token(SettingId::MfgUnlocker).and_then(MfgUnlocker::from_token) {
        intent.mfg_unlocker = m;
    }
    if let Some(l) = token(SettingId::Reflex).and_then(LatencyMode::from_token) {
        intent.latency_mode = l;
    }
    if let Some(on) = flag(SettingId::FrameWarpWithFg) {
        intent.frame_warp_with_fg = on;
    }
    if let Some(on) = flag(SettingId::DlssNr) {
        intent.dlss_nr = on;
    }
    if let Some(b) = token(SettingId::DlssNrBuild).and_then(DlssNrBuild::from_token) {
        intent.dlss_nr_build = b;
    }
    if let Some(on) = flag(SettingId::Hdr) {
        intent.hdr = on;
    }
    if let Some(on) = flag(SettingId::Vsync) {
        intent.vsync = on;
    }
    if let Some(fps) = token(SettingId::Refresh).and_then(|t| t.parse().ok()) {
        intent.frame_rate = fps;
    }
    intent
}

fn status(truth: &FeatureTruth, s: &Settings, locked: &IdSet) -> Status {
    match &truth.status {
        FeatureStatus::Active => Status::Active,
        FeatureStatus::Off => Status::Off,
        FeatureStatus::Adjusted { reason } => Status::Adjusted(Line::format(format_args!("{reason}"))),
        FeatureStatus::Blocked { reason, fix } => Status::Blocked {
            reason: Line::format(format_args!("{reason}")),
            fix: fix.and_then(|patch| row_fix(patch, s)).filter(|(id, _)| !locked.contains(*id)),
        },
        FeatureStatus::OverriddenByEnv { env_var } => Status::Overridden(Line::format(format_args!("{env_var}"))),
    }
}

/// The sheet edit that carries `patch`, or `None` when no row can express it.
pub fn row_fix(patch: FixPatch, s: &Settings) -> Option<(SettingId, u16)> {
    let flag = |on: bool| if on { "on" } else { "off" };
    let (id, token) = match patch {
        FixPatch::SetUpscaler(u) => (SettingId::Upscaler, u.as_str()),
        FixPatch::SetRayReconstruction(false) if s.known(SettingId::Upscaler) == Some(value::UPSCALER_DLSS_RR) => {
            return Some((SettingId::Upscaler, value::UPSCALER_DLSS));
        }
        FixPatch::SetRayReconstruction(on) => (SettingId::RayReconstruction, flag(on)),
        FixPatch::SetFgBackend(b) => (SettingId::StreamlineFg, b.as_str()),
        FixPatch::SetFgMultiplier(m) => (SettingId::FrameGen, m.as_str()),
        FixPatch::SetMfgUnlocker(m) => (SettingId::MfgUnlocker, m.as_str()),
        FixPatch::SetSm86Fg(_) => return None,
        FixPatch::SetLatencyMode(l) => (SettingId::Reflex, l.as_str()),
        FixPatch::SetDlssNr(on) => (SettingId::DlssNr, flag(on)),
        FixPatch::SetHdr(on) => (SettingId::Hdr, flag(on)),
    };
    let v = id.canon()?.tokens.iter().position(|t| *t == token)?;
    Some((id, u16::try_from(v).ok()?))
}

#[cfg(test)]
mod tests {
    use larp_settings_core::pipeline::{GpuVendor, NvidiaArch, apply_fix};

    use super::*;
    use crate::showcase::rtx_50_caps;

    fn base(caps: SystemCaps) -> PipelineBase {
        PipelineBase { intent: PipelineIntent::default(), caps }
    }

    fn machines() -> [SystemCaps; 5] {
        let rtx = rtx_50_caps();
        [
            rtx,
            SystemCaps { gpu_vendor: GpuVendor::Amd, nvidia_arch: NvidiaArch::None, ..rtx },
            SystemCaps { nvidia_arch: NvidiaArch::Ampere30, has_mfg_unlocker_dll: false, ..rtx },
            SystemCaps { hdr_capable: false, has_streamline_dll: false, has_dlss5_fp8: false, has_dlss5_fp16: false, ..rtx },
            SystemCaps { refresh_hz: Some(60), hags_enabled: false, ..rtx },
        ]
    }

    fn sweep() -> impl Iterator<Item = Settings> {
        let axes: [(SettingId, u16); 8] = [
            (SettingId::Upscaler, 6),
            (SettingId::RayReconstruction, 2),
            (SettingId::FrameGen, 4),
            (
                SettingId::StreamlineFg,
                SettingId::StreamlineFg.spec().options.len() as u16,
            ),
            (SettingId::Reflex, 4),
            (SettingId::DlssNr, 2),
            (SettingId::Hdr, 2),
            (SettingId::MfgUnlocker, 2),
        ];
        let total: usize = axes.iter().map(|(_, n)| usize::from(*n)).product();
        (0..total).map(move |mut i| {
            let mut s = Settings::defaults();
            for (id, n) in axes {
                s = s.with(id, (i % usize::from(n)) as u16);
                i /= usize::from(n);
            }
            s
        })
    }

    fn intent_text(i: &PipelineIntent) -> String {
        format!("{i:?}")
    }

    #[test]
    fn defaults_resolve_clean_on_a_capable_machine() {
        let truth = Truth::resolve(&Settings::defaults(), &base(rtx_50_caps()), &IdSet::default());
        assert!(truth.is_empty(), "{truth:?}");
    }

    #[test]
    fn the_dlss_rr_choice_asks_for_dlss_with_ray_reconstruction() {
        let s = Settings::defaults().with(SettingId::Upscaler, value::UPSCALER_DLSS_RR);
        let i = intent(&s, &base(rtx_50_caps()), &IdSet::default());
        assert_eq!(i.upscaler, Upscaler::Dlss);
        assert!(i.ray_reconstruction);
    }

    #[test]
    fn locked_and_unknown_rows_keep_the_boot_intent() {
        let mut boot = base(rtx_50_caps());
        boot.intent.fg_multiplier = FgMultiplier::X4;
        boot.intent.frame_rate = 40;
        let s = Settings::defaults().with(SettingId::FrameGen, value::FG_2X).with_unknown(SettingId::Refresh);
        let locked: IdSet = [SettingId::FrameGen].into_iter().collect();
        let i = intent(&s, &boot, &locked);
        assert_eq!(i.fg_multiplier, FgMultiplier::X4);
        assert_eq!(i.frame_rate, 40);
    }

    #[test]
    fn every_row_fix_lands_the_same_intent_as_the_core_patch() {
        let mut checked = 0usize;
        for caps in machines() {
            let boot = base(caps);
            for s in sweep() {
                let before = intent(&s, &boot, &IdSet::default());
                let effective = resolve_pipeline(&before, &caps);
                for f in Feature::ALL {
                    let FeatureStatus::Blocked { fix: Some(patch), .. } = &f.of(&effective).status else {
                        continue;
                    };
                    let mut want = before.clone();
                    apply_fix(&mut want, patch);
                    if matches!(patch, FixPatch::SetUpscaler(_)) && s.known(SettingId::Upscaler) == Some(value::UPSCALER_DLSS_RR) {
                        want.ray_reconstruction = s.known(SettingId::RayReconstruction) == Some(value::ON);
                    }
                    let mut after = s;
                    for _ in 0..2 {
                        if intent_text(&intent(&after, &boot, &IdSet::default())) == intent_text(&want) {
                            break;
                        }
                        let (id, v) = row_fix(*patch, &after).unwrap_or_else(|| panic!("{patch:?} has no row on {after:?}"));
                        after = after.with(id, v);
                    }
                    assert_eq!(
                        intent_text(&intent(&after, &boot, &IdSet::default())),
                        intent_text(&want),
                        "{f:?} {patch:?} {caps:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000, "{checked}");
    }

    #[test]
    fn the_card_fix_is_the_core_fix_mapped_onto_a_row() {
        let s = Settings::defaults().with(SettingId::RayReconstruction, value::ON).with(SettingId::Upscaler, 1);
        let truth = Truth::resolve(&s, &base(rtx_50_caps()), &IdSet::default());
        assert_eq!(truth.first().map(|(f, _)| f), Some(Feature::RayReconstruction));
        assert_eq!(truth.first_fix(), Some((SettingId::Upscaler, value::UPSCALER_DLSS)));
        let amd = machines()[1];
        let truth = Truth::resolve(&s, &base(amd), &IdSet::default());
        assert_eq!(truth.first_fix(), Some((SettingId::RayReconstruction, value::OFF)));
    }
}
