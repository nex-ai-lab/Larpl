use std::path::{Path, PathBuf};

use larp_game::settings::SETTINGS;
use larp_ingame_ui::settings::value;
use larp_ingame_ui::{HostError, SettingId, When as Takes};

use super::super::{Opt, State, file, store};
use super::{Link, apply, boot_from, bvh_tier_label, fixed, kept_text, link, persist, upscaler_index};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("larp-overlay-host-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn fresh(path: PathBuf) -> State {
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let file = file::File::parse(&text);
    let opts = SETTINGS
        .iter()
        .map(|def| {
            let wanted = file
                .entries()
                .find(|e| e.key == def.key)
                .and_then(|e| def.choices.iter().position(|c| c.text == e.value));
            Opt { def, wanted, running: wanted, launch_value: None, queued: None, title: None, env: None }
        })
        .collect();
    State { path, file, opts, store: store::Store::default(), manager: None, live: true, applied: false }
}

fn change(s: &mut State, id: SettingId, v: u16) -> Result<Takes, HostError> {
    let takes = apply(s, id, v)?;
    persist(s, id, v)?;
    Ok(takes)
}

fn kept(path: &Path, name: &str) -> String {
    std::fs::read_to_string(path.with_file_name(name)).unwrap_or_default()
}

fn wanted(s: &State, key: &str) -> Option<&'static str> {
    let o = s.opts.iter().find(|o| o.def.key == key).expect("option");
    o.wanted.map(|i| o.def.choices[i].text)
}

#[test]
fn restored_advanced_rows_use_the_engine_options_and_full_ranges() {
    use larp_ingame_ui::settings::Rows;

    let mut count = 0;
    for id in SettingId::ALL
        .into_iter()
        .filter(|id| id.game_key().is_some())
    {
        let Link::Opt { key, picks } = link(id) else {
            panic!("{id:?} must use the existing game option");
        };
        let def = SETTINGS.iter().find(|def| def.key == key).unwrap();
        let spec = id.spec();
        assert!(spec.advanced, "{key}");
        assert_eq!(spec.when, super::takes(def.when), "{key}");
        assert_eq!(picks[0], "", "{key}");
        assert_eq!(spec.default, 0, "{key}");
        assert!(
            picks[1..]
                .iter()
                .copied()
                .eq(def.choices.iter().map(|c| c.text)),
            "{key}"
        );
        assert!(
            Rows::for_tab(spec.home, true).as_slice().contains(&id),
            "{key}"
        );
        assert!(
            !Rows::for_tab(spec.home, false).as_slice().contains(&id),
            "{key}"
        );
        for query in ["hdr", "renodx", "lut", "grade"]
            .into_iter()
            .filter(|_| key.starts_with("hdr_"))
        {
            assert!(
                Rows::search(query, false).as_slice().contains(&id),
                "{key}: {query}"
            );
        }
        count += 1;
    }
    assert_eq!(count, 27);

    let path = scratch("full-hdr-range").join("settings.ini");
    let mut state = fresh(path.clone());
    let id = SettingId::HdrExposure;
    let highest = (id.spec().options.len() - 1) as u16;
    assert!(highest > u16::from(u8::MAX));
    assert_eq!(change(&mut state, id, highest), Ok(Takes::Now));
    assert_eq!(boot_from(&fresh(path)).known(id), Some(highest));
}

#[test]
fn a_change_is_applied_kept_in_the_files_and_read_back_at_the_next_start() {
    let path = scratch("round-trip").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(change(&mut s, SettingId::Refresh, value::FPS_60), Ok(Takes::Now));
    assert_eq!(wanted(&s, "frame_rate"), Some("60"));
    let frame_rate = s.opts.iter().find(|o| o.def.key == "frame_rate").expect("frame_rate");
    assert!(frame_rate.queued.is_some(), "a live block option waits for the manager's update");
    assert_eq!(change(&mut s, SettingId::Hdr, value::ON), Ok(Takes::Start));
    assert_eq!(change(&mut s, SettingId::RtQuality, 1), Ok(Takes::Reset));
    assert_eq!(change(&mut s, SettingId::BootHint, value::OFF), Ok(Takes::Now));
    assert_eq!(change(&mut s, SettingId::PerfHud, value::HUD_EXPANDED), Ok(Takes::Now));
    assert_eq!(larp_gpu::overlay::perf::size(), larp_gpu::overlay::perf::Size::Medium);

    let ini = kept(&path, "settings.ini");
    assert!(ini.lines().any(|l| l.trim() == "frame_rate = 60"), "{ini}");
    let menu_file = kept(&path, "menu_style.ini");
    for line in ["hdr = 1", "rt_ultra = crisp", "overlay_hint = 0", "overlay_hud = expanded"] {
        assert!(menu_file.lines().any(|l| l.trim() == line), "{line} missing from {menu_file}");
    }

    let next = boot_from(&fresh(path));
    assert_eq!(next.get(SettingId::Refresh), value::FPS_60);
    assert_eq!(next.get(SettingId::Hdr), value::ON);
    assert_eq!(next.get(SettingId::RtQuality), 1);
    assert_eq!(next.get(SettingId::BootHint), value::OFF);
    assert_eq!(next.get(SettingId::PerfHud), value::HUD_EXPANDED);
    change(&mut s, SettingId::PerfHud, value::HUD_COMPACT).unwrap();
    assert_eq!(larp_gpu::overlay::perf::size(), larp_gpu::overlay::perf::Size::Small);
    change(&mut s, SettingId::PerfHud, value::HUD_OFF).unwrap();
    assert_eq!(larp_gpu::overlay::perf::size(), larp_gpu::overlay::perf::Size::Off);
    assert!(kept(&s.path, "menu_style.ini").contains("overlay_hud = off"));
    assert_eq!(boot_from(&fresh(s.path.clone())).known(SettingId::PerfHud), Some(value::HUD_OFF));
}

#[test]
fn picking_the_classic_f10_menu_saves_it_asks_for_the_classic_menu_and_reads_back() {
    let path = scratch("overlay-style").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(change(&mut s, SettingId::OverlayStyle, value::OVERLAY_STYLE_CLASSIC), Ok(Takes::Now));
    assert!(larp_gpu::overlay::ingame::classic());
    assert!(super::super::full_asked(), "the classic menu is asked for without taking the settings lock again");
    assert!(kept(&path, "menu_style.ini").lines().any(|l| l.trim() == "overlay_style = classic"));
    assert_eq!(boot_from(&fresh(path.clone())).get(SettingId::OverlayStyle), value::OVERLAY_STYLE_CLASSIC);
    let _ = super::super::open_asked_full();
    assert_eq!(change(&mut s, SettingId::OverlayStyle, value::OVERLAY_STYLE_MODERN), Ok(Takes::Now));
    assert!(!larp_gpu::overlay::ingame::classic());
    assert!(!super::super::full_asked(), "going back to the modern menu asks for no hand-off");
    assert_eq!(boot_from(&fresh(path)).get(SettingId::OverlayStyle), value::OVERLAY_STYLE_MODERN);
}

#[test]
fn ds_ps5_feel_round_trips_registry_f10_and_startup_environment() {
    use super::super::lmb_config::{LmbDocument, StartupEnv, build_startup_plan, read_menu_values};
    use larp_settings_core::registry::{Backend, PresetScope, SettingId as CoreId, When, setting};

    let def = setting(CoreId::DsPs5Feel);
    let id = SettingId::DsPs5Feel;
    let canon = id.canon().unwrap();
    assert_eq!((def.section, def.key, def.default), (canon.section, canon.key, "auto"));
    assert_eq!(def.when, When::Restart);
    assert_eq!(def.preset_scope, PresetScope::UserPersonal);
    assert_eq!(def.backend, Backend::Engine("LARP_DS_PS5_FEEL"));
    let path = scratch("ds-ps5-feel").join("settings.ini");
    for (index, (token, env)) in canon.tokens.iter().zip([None, Some("1"), Some("0")]).enumerate() {
        let index = u16::try_from(index).unwrap();
        assert!(def.accepts(token));
        let mut state = fresh(path.clone());
        let mut doc = LmbDocument::from_file_text("");
        assert_eq!(apply(&mut state, id, index), Ok(Takes::Start));
        let edit = super::stage_lmb_persist(&mut state, id, index).unwrap();
        super::apply_pending_lmb_edit(&mut doc, edit, false, false);

        let reloaded = LmbDocument::from_file_text(&doc.to_file_text());
        assert_eq!(reloaded.get_str(canon.section, canon.key).as_deref(), Some(*token));
        let mut reboot = fresh(path.clone());
        for (key, value) in read_menu_values(&reloaded) {
            store::set_cached_value(&mut reboot, &key, Some(&value));
        }
        assert_eq!(boot_from(&reboot).known(id), Some(index), "{token}");

        let plan = build_startup_plan(&reloaded, false);
        let vars = plan.resolve(|_| false);
        let exported = vars.iter().find_map(|v| match v {
            StartupEnv::Menu("LARP_DS_PS5_FEEL", value) => Some(value.as_str()),
            _ => None,
        });
        assert_eq!(exported, env);
        if let Some(value) = env {
            assert_eq!(kept_text(canon.key, Some(Some(value.to_owned())), None).as_deref(), Some(*token));
        }
    }
}

#[test]
fn going_back_to_a_default_takes_the_key_out_of_the_menu_file() {
    let path = scratch("default").join("settings.ini");
    let mut s = fresh(path.clone());
    change(&mut s, SettingId::Hdr, value::ON).expect("hdr on");
    change(&mut s, SettingId::Hdr, value::OFF).expect("hdr off");
    assert!(!kept(&path, "menu_style.ini").contains("hdr"), "{}", kept(&path, "menu_style.ini"));
    assert_eq!(boot_from(&fresh(path)).get(SettingId::Hdr), value::OFF);
}

#[test]
fn ray_reconstruction_rides_on_dlss_and_is_refused_without_it() {
    let path = scratch("rr").join("settings.ini");
    let mut s = fresh(path.clone());
    change(&mut s, SettingId::Upscaler, 0).expect("dlss");
    change(&mut s, SettingId::RayReconstruction, value::ON).expect("rr on");
    assert_eq!(wanted(&s, "upscaler"), Some("dlss-rr"));
    change(&mut s, SettingId::Upscaler, value::UPSCALER_DLSS_RR).expect("dlss-rr directly");
    assert_eq!(wanted(&s, "upscaler"), Some("dlss-rr"));
    let shown = boot_from(&fresh(path.clone()));
    assert_eq!(shown.get(SettingId::RayReconstruction), value::ON);

    change(&mut s, SettingId::Upscaler, 1).expect("fsr");
    assert_eq!(wanted(&s, "upscaler"), Some("fsr"));
    assert_eq!(apply(&mut s, SettingId::RayReconstruction, value::ON), Err(HostError::Rejected));
    assert_eq!(wanted(&s, "upscaler"), Some("fsr"), "a refused change leaves the option as it was");
    let shown = boot_from(&fresh(path));
    assert_eq!(shown.get(SettingId::RayReconstruction), value::OFF);
}

#[test]
fn an_option_the_environment_fixes_is_refused_and_left_alone() {
    let path = scratch("env").join("settings.ini");
    let mut s = fresh(path.clone());
    s.store.lock_policy.benchmark = true;
    let o = s.opts.iter().position(|o| o.def.key == "frame_rate").expect("frame_rate");
    s.opts[o].env = Some(("120".to_owned(), 120.0));
    assert_eq!(apply(&mut s, SettingId::Refresh, 1), Err(HostError::Rejected));
    assert_eq!(s.opts[o].wanted, None);
    assert!(!path.exists(), "nothing is written for a refused change");
    assert_eq!(boot_from(&s).get(SettingId::Refresh), value::FPS_120, "the overlay shows what the environment set");
}

#[test]
fn an_out_of_range_value_is_refused_and_a_failed_write_is_reported() {
    let path = scratch("errors").join("settings.ini");
    let mut s = fresh(path);
    assert_eq!(apply(&mut s, SettingId::DlssPreset, 5), Err(HostError::Rejected));
    assert_eq!(apply(&mut s, SettingId::FrameGen, 9), Err(HostError::Rejected));
    assert_eq!(apply(&mut s, SettingId::Hdr, 7), Err(HostError::Rejected));

    let mut lost = fresh(scratch("errors-lost").join("gone").join("settings.ini"));
    assert_eq!(apply(&mut lost, SettingId::Refresh, 1), Ok(Takes::Now));
    assert_eq!(persist(&mut lost, SettingId::Refresh, 1), Err(HostError::Io));
    assert_eq!(persist(&mut lost, SettingId::Hdr, value::ON), Err(HostError::Io));
}


#[test]
fn the_streamline_row_keeps_fg_backend_and_leaves_the_frame_generator_alone() {
    const AUTO: u16 = 0;
    const STREAMLINE: u16 = 2;
    const NGX: u16 = 3;
    let path = scratch("streamline").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(change(&mut s, SettingId::StreamlineFg, STREAMLINE), Ok(Takes::Start));
    assert!(kept(&path, "menu_style.ini").lines().any(|l| l.trim() == "fg_backend = streamline"));
    assert_eq!(wanted(&s, "frame_generator"), None, "the frame generator is never written");
    assert_eq!(boot_from(&fresh(path.clone())).known(SettingId::StreamlineFg), Some(STREAMLINE));

    assert_eq!(change(&mut s, SettingId::StreamlineFg, AUTO), Ok(Takes::Start));
    assert!(!kept(&path, "menu_style.ini").contains("fg_backend"));
    assert_eq!(wanted(&s, "frame_generator"), None);
    assert_eq!(boot_from(&fresh(path.clone())).known(SettingId::StreamlineFg), Some(AUTO));

    store::write_value(&mut s, "fg_backend", Some("ngx")).expect("ngx");
    assert_eq!(
        boot_from(&fresh(path)).known(SettingId::StreamlineFg),
        Some(NGX),
        "explicit NGX maps to NVIDIA NGX"
    );
}

#[test]
fn values_the_sheet_cannot_show_stay_custom_and_layer_defaults_show_at_boot() {
    let path = scratch("boot").join("settings.ini");
    std::fs::write(&path, "frame_rate = 90\nupscaler_mode = ultra performance\n").expect("settings.ini");
    let boot = boot_from(&fresh(path));
    assert_eq!(boot.known(SettingId::Refresh), None, "90 FPS has no row and is kept as is");
    assert_eq!(boot.known(SettingId::UpscaleQuality), Some(5), "ultra performance has its own row choice");
    let uq_path = scratch("boot-uq").join("settings.ini");
    std::fs::write(&uq_path, "upscaler_mode = ultra quality\n").expect("settings.ini");
    let uq_boot = boot_from(&fresh(uq_path));
    assert_eq!(uq_boot.known(SettingId::UpscaleQuality), Some(3), "ultra quality maps to F10 Ultra Quality instead of downgrading");
    assert_eq!(boot.label(SettingId::Refresh), larp_ingame_ui::settings::CUSTOM);

    let empty = boot_from(&fresh(scratch("boot-empty").join("settings.ini")));
    assert_eq!(empty.known(SettingId::FrameGen), Some(0), "frame generation starts off");
    assert_eq!(empty.known(SettingId::UpscaleQuality), Some(0), "the upscaler starts at performance");
    assert_eq!(empty.known(SettingId::RayReconstruction), Some(value::OFF));
}

#[test]
fn unset_hud_starts_compact_unless_a_counter_size_was_selected() {
    use super::inherited_hud;
    assert_eq!(inherited_hud(None), value::HUD_COMPACT);
    for (s, mode) in [
        ("0", value::HUD_OFF),
        ("off", value::HUD_OFF),
        ("mini", value::HUD_COMPACT),
        ("small", value::HUD_COMPACT),
        ("compact", value::HUD_COMPACT),
        ("1", value::HUD_EXPANDED),
        ("medium", value::HUD_EXPANDED),
        ("expanded", value::HUD_EXPANDED),
        ("detail", value::HUD_EXPANDED),
        ("detailed", value::HUD_EXPANDED),
        ("full", value::HUD_EXPANDED),
    ] {
        assert_eq!(inherited_hud(Some(s)), mode, "{s:?}");
    }
}

#[test]
fn every_frame_generation_multiplier_has_a_quick_row_and_is_kept() {
    for (row, text) in ["off", "2x", "3x", "4x", "5x", "6x"].into_iter().enumerate() {
        let shown = u16::try_from(row).expect("row");
        let path = scratch(&format!("fg-boot-{text}")).join("settings.ini");
        std::fs::write(&path, format!("frame_generation = {text}\n")).expect("settings.ini");
        assert_eq!(boot_from(&fresh(path)).known(SettingId::FrameGen), Some(shown), "{text}");

        let path = scratch(&format!("fg-pick-{text}")).join("settings.ini");
        let mut s = fresh(path.clone());
        change(&mut s, SettingId::FrameGen, shown).expect("frame generation row");
        assert_eq!(wanted(&s, "frame_generation"), Some(text), "{text}");
        assert_eq!(boot_from(&fresh(path)).known(SettingId::FrameGen), Some(shown), "{text}");
    }
}

#[test]
fn thirty_and_240_fps_have_rows_and_unlisted_caps_stay_custom() {
    for (text, shown) in [("frame_rate = 30", Some(value::FPS_30)), ("frame_rate = 40", Some(value::FPS_40)), ("frame_rate = 90", None), ("frame_rate = 240", Some(value::FPS_240))] {
        let path = scratch("caps").join("settings.ini");
        std::fs::write(&path, text).expect("settings.ini");
        assert_eq!(boot_from(&fresh(path)).known(SettingId::Refresh), shown, "{text}");
    }
    let path = scratch("caps-30").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(change(&mut s, SettingId::Refresh, value::FPS_30), Ok(Takes::Now));
    assert!(kept(&path, "settings.ini").lines().any(|l| l.trim() == "frame_rate = 30"));
}

#[test]
fn sl_in_the_environment_reads_as_streamline_and_a_saved_sl_stays_custom() {
    for env in [" sl ", "SL", "streamline"] {
        let kept = kept_text("fg_backend", Some(Some(env.to_owned())), Some("ngx".to_owned()));
        assert_eq!(kept.as_deref(), Some("streamline"), "LARP_FG_BACKEND={env:?} starts Streamline");
    }
    assert_eq!(kept_text("fg_backend", None, Some("sl".to_owned())).as_deref(), Some("sl"));
    assert_eq!(kept_text("controls", Some(Some("sl".to_owned())), None).as_deref(), Some("sl"));

    let path = scratch("sl").join("settings.ini");
    let mut s = fresh(path.clone());
    for (saved, shown) in [("sl", None), ("SL", None), ("streamline", Some(2)), ("ngx", Some(3))] {
        store::write_value(&mut s, "fg_backend", Some(saved)).expect("fg_backend");
        let boot = boot_from(&fresh(path.clone()));
        assert_eq!(boot.known(SettingId::StreamlineFg), shown, "a saved {saved:?} shows what the launcher starts");
    }
}

fn pad_chord_with_env(value: &str) -> (larp_ingame_ui::Settings, bool, Result<Takes, HostError>) {
    const VAR: &str = "LARP_OVERLAY_PAD_CHORD";
    let mut s = fresh(scratch("pad-chord-env").join("settings.ini"));
    unsafe { std::env::set_var(VAR, value) };
    s.store.lock_policy.launch = true;
    let seen = (boot_from(&s), fixed(&s, SettingId::PadChord), apply(&mut s, SettingId::PadChord, value::ON));
    unsafe { std::env::remove_var(VAR) };
    seen
}

#[test]
fn the_pad_chord_starts_on_round_trips_live_and_the_environment_overrides_it() {
    let path = scratch("pad-chord").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(boot_from(&s).known(SettingId::PadChord), Some(value::ON), "Start and Select open the quick panel by default");
    assert!(!fixed(&s, SettingId::PadChord));

    assert_eq!(change(&mut s, SettingId::PadChord, value::ON), Ok(Takes::Now), "the chord turns on without a restart");
    let menu_file = kept(&path, "menu_style.ini");
    assert!(menu_file.lines().any(|l| l.trim() == "overlay_pad_chord = 1"), "{menu_file}");
    assert_eq!(boot_from(&fresh(path.clone())).known(SettingId::PadChord), Some(value::ON));

    assert_eq!(change(&mut s, SettingId::PadChord, value::OFF), Ok(Takes::Now));
    assert!(kept(&path, "menu_style.ini").contains("overlay_pad_chord = 0"));
    assert_eq!(boot_from(&fresh(path)).known(SettingId::PadChord), Some(value::OFF));

    for (env, shown) in [("1", Some(value::ON)), (" 1 ", Some(value::ON)), ("0", Some(value::OFF)), (" 0 ", Some(value::OFF))] {
        let (boot, fixed, applied) = pad_chord_with_env(env);
        assert_eq!(boot.known(SettingId::PadChord), shown, "LARP_OVERLAY_PAD_CHORD={env:?}");
        assert!(fixed, "LARP_OVERLAY_PAD_CHORD={env:?} fixes the row");
        assert_eq!(applied, Err(HostError::Rejected), "the sheet cannot override LARP_OVERLAY_PAD_CHORD={env:?}");
    }
    let (boot, _, _) = pad_chord_with_env("yes");
    assert_eq!(boot.known(SettingId::PadChord), None, "an unknown value reads Custom");
    assert!(!boot.is_on(SettingId::PadChord), "and leaves the chord off");
}

#[test]
fn rows_the_environment_fixes_are_reported_fixed() {
    let mut s = fresh(scratch("fixed").join("settings.ini"));
    s.store.lock_policy.benchmark = true;
    for id in [SettingId::Refresh, SettingId::Upscaler, SettingId::RayReconstruction] {
        assert!(!fixed(&s, id), "{id:?}");
    }
    for key in ["frame_rate", "upscaler"] {
        let o = s.opts.iter().position(|o| o.def.key == key).expect("option");
        s.opts[o].env = Some(("1".to_owned(), 1.0));
    }
    for id in [SettingId::Refresh, SettingId::Upscaler, SettingId::RayReconstruction] {
        assert!(fixed(&s, id), "{id:?}");
    }
}

#[test]
fn dlss_auto_and_all_four_presets_round_trip_through_menu_style() {
    let path = scratch("dlss-preset").join("settings.ini");
    let mut s = fresh(path.clone());
    let id = SettingId::DlssPreset;
    assert_eq!(boot_from(&s).label(id), "Auto");

    for (i, preset) in ["j", "k", "l", "m"].into_iter().enumerate() {
        let v = i as u16 + 1;
        assert_eq!(change(&mut s, id, v), Ok(Takes::Reset));
        let menu_file = kept(&path, "menu_style.ini");
        assert!(menu_file.lines().any(|l| l.trim() == format!("dlss_preset = {preset}")), "{menu_file}");
        assert_eq!(boot_from(&fresh(path.clone())).known(id), Some(v));
    }

    assert_eq!(change(&mut s, id, 0), Ok(Takes::Reset));
    assert!(!kept(&path, "menu_style.ini").contains("dlss_preset"));
    assert_eq!(boot_from(&fresh(path.clone())).label(id), "Auto");

    for (raw, shown) in [
        ("default", "Auto"), ("", "Auto"), (" K ", "Preset K"), ("11", "Preset K"),
        ("12", "Preset L"), ("10", "Preset J"), ("M", "Preset M"), ("13", "Preset M"),
    ] {
        std::fs::write(path.with_file_name("menu_style.ini"), format!("dlss_preset = {raw}\n")).unwrap();
        assert_eq!(boot_from(&fresh(path.clone())).label(id), shown, "{raw:?}");
    }
}

#[test]
fn an_unset_upscaler_shows_the_effective_backend_and_a_configured_choice_stays_editable() {
    use larp_gpu::dlss;
    assert_eq!(upscaler_index(dlss::DLSS), Some(value::UPSCALER_DLSS));
    assert_eq!(upscaler_index(dlss::DLSS_RR), Some(value::UPSCALER_DLSS_RR));
    assert_eq!(upscaler_index(dlss::FSR), Some(1));
    assert_eq!(upscaler_index(dlss::XESS), Some(2));
    assert_eq!(upscaler_index(dlss::OWN), Some(3));
    assert_eq!(upscaler_index(dlss::DITTO), Some(5), "DittoSR has its own row");

    let s = fresh(scratch("fallback").join("settings.ini"));
    let effective = upscaler_index(dlss::effective_upscaler());
    assert_eq!(boot_from(&s).known(SettingId::Upscaler), effective);
    assert_ne!(effective, Some(value::UPSCALER_DLSS), "with no DLSS runtime an unset upscaler is not shown as DLSS");
    let path = scratch("fallback-dlss").join("settings.ini");
    std::fs::write(&path, "upscaler = dlss\n").expect("settings.ini");
    assert_eq!(boot_from(&fresh(path)).known(SettingId::Upscaler), Some(value::UPSCALER_DLSS), "the editable row retains the requested value");
}

#[test]
fn a_pending_upscaler_choice_survives_reopening_until_it_is_taken_back() {
    assert!(!larp_gpu::dlss::live(), "with no frame reset hook the upscaler waits for the next start");
    let mut s = fresh(scratch("pending-upscaler").join("settings.ini"));
    let running = boot_from(&s).known(SettingId::Upscaler);
    assert_eq!(running, upscaler_index(larp_gpu::dlss::effective_upscaler()));
    let fsr = upscaler_index(larp_gpu::dlss::FSR).expect("fsr row");
    assert_ne!(running, Some(fsr));
    assert_eq!(change(&mut s, SettingId::Upscaler, fsr), Ok(Takes::Start));
    assert_eq!(boot_from(&s).known(SettingId::Upscaler), Some(fsr), "reopening shows the choice waiting for the restart");
    assert_eq!(boot_from(&s).known(SettingId::Upscaler), Some(fsr), "and again on the next reopen");
    change(&mut s, SettingId::Upscaler, running.expect("the running upscaler has a row")).expect("revert");
    assert_eq!(boot_from(&s).known(SettingId::Upscaler), running, "taking it back shows what runs");
}

#[test]
fn texture_detail_motion_blur_and_the_rr_mode_round_trip_through_settings_ini() {
    let path = scratch("quick-new").join("settings.ini");
    let mut s = fresh(path.clone());
    let fresh_boot = boot_from(&s);
    assert_eq!(fresh_boot.get(SettingId::RrMode), 0, "an unset rr_mode reads as Auto");
    assert_eq!(fresh_boot.known(SettingId::RrMode), Some(0), "an unset rr_mode is a known Auto");
    assert_eq!(fresh_boot.label(SettingId::RrMode), "Auto");
    assert_eq!(change(&mut s, SettingId::TextureDetail, 2), Ok(Takes::Now));
    assert_eq!(change(&mut s, SettingId::MotionBlur, 6), Ok(Takes::Reset));
    let rr_takes = if larp_gpu::dlss::live() { Takes::Reset } else { Takes::Start };
    assert_eq!(change(&mut s, SettingId::RrMode, 3), Ok(rr_takes), "a frame reset where DLSS is live, else the next start");
    assert_eq!(wanted(&s, "texture_detail"), Some("2 levels down"));
    assert_eq!(wanted(&s, "motion_blur"), Some("on"));
    assert_eq!(wanted(&s, "rr_mode"), Some("balanced"));

    let ini = kept(&path, "settings.ini");
    for line in ["texture_detail = 2 levels down", "motion_blur = on", "motion_blur_scale = 2", "rr_mode = balanced"] {
        assert!(ini.lines().any(|l| l.trim() == line), "{line} missing from {ini}");
    }
    let next = boot_from(&fresh(path.clone()));
    assert_eq!(next.get(SettingId::TextureDetail), 2);
    assert_eq!(next.label(SettingId::MotionBlur), "200%");
    assert_eq!(next.get(SettingId::RrMode), 3);

    let mut s = fresh(path.clone());
    assert_eq!(change(&mut s, SettingId::RrMode, 0), Ok(rr_takes));
    assert_eq!(wanted(&s, "rr_mode"), None, "Auto leaves rr_mode to follow the upscaler");
    let ini = kept(&path, "settings.ini");
    assert!(ini.lines().any(|l| l.trim() == "rr_mode = default"), "{ini}");
    let reloaded = boot_from(&fresh(path));
    assert_eq!(reloaded.known(SettingId::RrMode), Some(0), "Auto stays known after a reload");
    assert_eq!(reloaded.label(SettingId::RrMode), "Auto");
    assert_eq!(apply(&mut s, SettingId::TextureDetail, 3), Err(HostError::Rejected));
    assert_eq!(apply(&mut s, SettingId::RrMode, 6), Err(HostError::Rejected));
}

#[test]
fn texture_detail_and_the_rr_mode_fixed_by_the_environment_are_refused() {
    let path = scratch("quick-env").join("settings.ini");
    let mut s = fresh(path.clone());
    s.store.lock_policy.benchmark = true;
    for (key, id, env, v) in [
        ("texture_detail", SettingId::TextureDetail, ("1", 1.0), 2),
        ("rr_mode", SettingId::RrMode, ("0.5", 0.5), 1),
    ] {
        let o = s.opts.iter().position(|o| o.def.key == key).expect("option");
        assert_eq!(s.opts[o].def.env, Some(if key == "rr_mode" { "LARP_DLSS_RR_SCALE" } else { "LARP_TEXTURE_DETAIL" }));
        s.opts[o].env = Some((env.0.to_owned(), env.1));
        assert!(fixed(&s, id), "{id:?} shows locked");
        assert_eq!(apply(&mut s, id, v), Err(HostError::Rejected), "{id:?}");
        assert_eq!(s.opts[o].wanted, None, "{id:?} left alone");
    }
    assert!(!path.exists(), "nothing is written for a refused change");
    let shown = boot_from(&s);
    assert_eq!(shown.get(SettingId::TextureDetail), 1, "the overlay shows what LARP_TEXTURE_DETAIL set");
    assert_eq!(shown.get(SettingId::RrMode), 4, "the overlay shows what LARP_DLSS_RR_SCALE set");
}

#[test]
fn motion_blur_preserves_strength_when_off_and_replaces_a_seeded_scale() {
    let path = scratch("motion-blur-strength").join("settings.ini");
    std::fs::write(&path, "motion_blur = on\n").unwrap();
    let mut s = fresh(path.clone());
    let id = SettingId::MotionBlur;
    assert_eq!(boot_from(&s).label(id), "100%", "legacy On has the standard strength");

    assert_eq!(change(&mut s, id, 5), Ok(Takes::Reset));
    assert_eq!(change(&mut s, id, value::OFF), Ok(Takes::Reset));
    let mut s = fresh(path.clone());
    assert_eq!(boot_from(&s).label(id), "Off");
    assert_eq!(wanted(&s, "motion_blur_scale"), Some("1.5"));

    let scale = s.opts.iter_mut().find(|o| o.def.key == "motion_blur_scale").unwrap();
    scale.env = Some(("0.50".to_owned(), 0.5));
    assert!(!fixed(&s, id));
    assert_eq!(apply(&mut s, id, 1), Ok(Takes::Reset));
    assert_eq!(wanted(&s, "motion_blur"), Some("on"));
    assert_eq!(wanted(&s, "motion_blur_scale"), Some("0.25"));
}

#[test]
fn hdr_peak_offers_100_nit_steps_and_keeps_a_custom_peak_until_the_row_is_moved() {
    let Link::Opt { key, picks } = link(SettingId::HdrPeak) else { panic!("the HDR peak row is a settings option") };
    let stops: Vec<String> = (4..=100).map(|hundreds| (hundreds * 100).to_string()).chain(["display".to_owned()]).collect();
    assert_eq!(picks.to_vec(), stops);
    let def = SETTINGS.iter().find(|d| d.key == key).expect("hdr_peak_nits");
    let labels = SettingId::HdrPeak.spec().options;
    assert_eq!(labels.len(), picks.len());
    for (pick, label) in picks.iter().zip(labels) {
        assert!(def.choices.iter().any(|c| c.text == *pick), "{pick} is a settings choice");
        let expected = if *pick == "display" { "Display".to_owned() } else { format!("{pick} nits") };
        assert_eq!(*label, expected);
    }
    assert_eq!(labels[usize::from(SettingId::HdrPeak.spec().default)], "Display");

    let path = scratch("hdr-peak-1300").join("settings.ini");
    std::fs::write(&path, "hdr_peak_nits = 1300\n").expect("settings.ini");
    assert_eq!(boot_from(&fresh(path)).known(SettingId::HdrPeak), Some(9));

    let path = scratch("hdr-peak-custom").join("settings.ini");
    std::fs::write(&path, "hdr_peak_nits = 1350\n").expect("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(boot_from(&s).known(SettingId::HdrPeak), None, "1350 stays custom instead of snapping");
    assert_eq!(super::custom_label(&s, SettingId::HdrPeak).map(|l| l.as_str().to_owned()).as_deref(), Some("1350 nits"));
    assert_eq!(change(&mut s, SettingId::Refresh, value::FPS_60), Ok(Takes::Now));
    assert!(kept(&path, "settings.ini").lines().any(|l| l.trim() == "hdr_peak_nits = 1350"));
    assert_eq!(change(&mut s, SettingId::HdrPeak, 8), Ok(Takes::Now));
    let text = kept(&path, "settings.ini");
    assert!(text.lines().any(|l| l.trim() == "hdr_peak_nits = 1200"), "{text}");
    assert!(!text.contains("1350"));
}

#[test]
fn launcher_values_outside_the_old_lists_still_seed_their_rows() {
    use super::super::lmb_config::{LmbDocument, set_game_setting, set_menu_value};
    use super::shown;
    let mut doc = LmbDocument::new();
    set_menu_value(&mut doc, "preset", Some("classic"));
    set_menu_value(&mut doc, "dlss_preset", Some("j"));
    set_game_setting(&mut doc, "hdr_peak_nits", "1500");
    let path = scratch("launcher-only-values").join("settings.ini");
    let state = reloaded(&path, &doc.serialize());
    for (id, expected) in [(SettingId::ControlPreset, 2), (SettingId::DlssPreset, 1), (SettingId::HdrPeak, 11)] {
        assert_eq!(shown(&state, id), Some(expected), "{id:?}");
    }
    assert_eq!(boot_from(&state).known(SettingId::HdrPeak), Some(11));
    for (peak, stop) in [("1525", None), ("4100", Some(37)), ("10000", Some(96)), ("150", None)] {
        let path = scratch("hdr-peak-off-grid").join("settings.ini");
        std::fs::write(&path, format!("hdr_peak_nits = {peak}\n")).expect("settings.ini");
        let s = fresh(path);
        assert_eq!(shown(&s, SettingId::HdrPeak), stop, "{peak}");
        if stop.is_none() {
            assert_eq!(
                super::custom_label(&s, SettingId::HdrPeak).map(|l| l.as_str().to_owned()),
                Some(format!("{peak} nits")),
                "{peak}"
            );
        }
    }
}

#[test]
fn experimental_frame_warp_and_dlss5_persist_in_menu_style_and_normalize_env_aliases() {
    let path = scratch("exp-warp-nr").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(boot_from(&s).get(SettingId::FrameWarp), value::OFF);
    assert_eq!(boot_from(&s).get(SettingId::DlssNr), value::OFF);

    assert_eq!(change(&mut s, SettingId::FrameWarp, value::ON), Ok(Takes::Start));
    assert_eq!(change(&mut s, SettingId::DlssNr, value::ON), Ok(Takes::Start));
    let menu_file = kept(&path, "menu_style.ini");
    assert!(menu_file.lines().any(|l| l.trim() == "frame_warp = on"), "{menu_file}");
    assert!(menu_file.lines().any(|l| l.trim() == "dlss_nr = 1"), "{menu_file}");
    let reloaded = boot_from(&fresh(path.clone()));
    assert_eq!(reloaded.get(SettingId::FrameWarp), value::ON);
    assert_eq!(reloaded.get(SettingId::DlssNr), value::ON);

    assert_eq!(change(&mut s, SettingId::FrameWarp, value::OFF), Ok(Takes::Start));
    assert_eq!(change(&mut s, SettingId::DlssNr, value::OFF), Ok(Takes::Start));
    let cleared = kept(&path, "menu_style.ini");
    assert!(!cleared.contains("frame_warp"), "{cleared}");
    assert!(!cleared.contains("dlss_nr"), "{cleared}");

    for alias in ["1", "on", "true", "native", "ngx"] {
        assert_eq!(kept_text("frame_warp", Some(Some(alias.to_owned())), None).as_deref(), Some("on"), "{alias}");
    }
    for alias in ["0", "off", "false"] {
        assert_eq!(kept_text("frame_warp", Some(Some(alias.to_owned())), None).as_deref(), Some(""), "{alias}");
    }
    for alias in ["1", "on", "true"] {
        assert_eq!(kept_text("dlss_nr", Some(Some(alias.to_owned())), None).as_deref(), Some("1"), "{alias}");
    }
    for alias in ["0", "off", "false"] {
        assert_eq!(kept_text("dlss_nr", Some(Some(alias.to_owned())), None).as_deref(), Some(""), "{alias}");
    }
}

#[test]
fn dlss5_stays_off_the_quick_panel_while_its_kept_setting_still_round_trips() {
    use larp_ingame_ui::settings::{Rows, Tab};
    for tab in Tab::ALL {
        for advanced in [false, true] {
            assert!(!Rows::for_tab(tab, advanced).as_slice().contains(&SettingId::DlssNr), "{tab:?} {advanced}");
        }
    }
    let path = scratch("dlss5-unlisted").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(change(&mut s, SettingId::DlssNr, value::ON), Ok(Takes::Start));
    assert!(kept(&path, "menu_style.ini").lines().any(|l| l.trim() == "dlss_nr = 1"));
    assert_eq!(boot_from(&fresh(path)).get(SettingId::DlssNr), value::ON);
}

#[test]
fn v070_2560x1080_preset_m_dlss_rr_paper_white_and_lmb_unlock_semantics() {
    // 1. 2560x1080 is in the supported resolution whitelist.
    let res = SETTINGS.iter().find(|s| s.key == "resolution").expect("resolution setting");
    assert!(res.choices.iter().any(|c| c.text == "2560x1080"), "2560x1080 missing from SETTINGS");

    // 2. frame_generator = skodar requires a restart via when_for_choice.
    let fg = SETTINGS.iter().find(|s| s.key == "frame_generator").expect("frame_generator");
    assert!(matches!(fg.when_for_choice("skodar"), larp_game::settings::When::Start(_)));

    // 3. DLSS Preset M stays explicit in both saved and override values.
    let path = scratch("v070-preset-m").join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(change(&mut s, SettingId::DlssPreset, 4), Ok(Takes::Reset));
    assert_eq!(kept_text("dlss_preset", Some(Some("m".to_owned())), None).as_deref(), Some("m"));
    assert_eq!(kept_text("dlss_preset", None, Some("m".to_owned())).as_deref(), Some("m"));
    assert_eq!(boot_from(&s).label(SettingId::DlssPreset), "Preset M");

    // 4. DLSS RR is selectable via Upscaler and reads back as UPSCALER_DLSS_RR.
    assert_eq!(change(&mut s, SettingId::Upscaler, value::UPSCALER_DLSS_RR), Ok(Takes::Start));
    assert_eq!(wanted(&s, "upscaler"), Some("dlss-rr"));
    assert_eq!(boot_from(&s).get(SettingId::Upscaler), value::UPSCALER_DLSS_RR);

    // 5. HDR Paper White (`hdr_game_nits`) persists and reads back cleanly.
    assert_eq!(change(&mut s, SettingId::HdrPaperWhite, 3), Ok(Takes::Now));
    assert_eq!(wanted(&s, "hdr_game_nits"), Some("150"));
    assert_eq!(boot_from(&s).get(SettingId::HdrPaperWhite), 3);
    assert!(
        std::fs::read_to_string(&path).unwrap_or_default().contains("hdr_game_nits = 150"),
        "hdr_game_nits persisted to settings file"
    );

    // 6. Normal lmb.toml startup env marked via set_by_menu leaves F10 UNLOCKED;
    //    only un-marked shell / [overrides] env locks F10.
    let var_name = "LARP_DLSS_PRESET";
    unsafe { std::env::set_var(var_name, "m") };
    crate::settings::set_by_menu(var_name);
    assert!(!fixed(&s, SettingId::DlssPreset), "set_by_menu var must remain unlocked in F10");
    unsafe { std::env::remove_var(var_name) };
}

fn reloaded(path: &Path, text: &str) -> State {
    use super::super::lmb_config::{LmbDocument, read_game_settings, read_menu_values};
    use super::pick_of;
    let reloaded = LmbDocument::parse(text);
    let values = read_menu_values(&reloaded);
    let ini: String = values.iter().filter(|(_, value)| !value.is_empty()).map(|(key, value)| format!("{key} = {value}\n")).collect();
    std::fs::write(path.with_file_name("menu_style.ini"), ini).unwrap();
    let mut state = fresh(path.to_path_buf());
    for (key, text) in read_game_settings(&reloaded) {
        let index = state.opts.iter().position(|opt| opt.def.key == key).unwrap();
        state.opts[index].wanted = pick_of(&state, index, Some(&text)).unwrap_or_else(|_| {
            panic!("{key} holds an invalid choice: {text}");
        });
    }
    state
}

#[test]
fn a_sparse_unified_file_shows_quality_and_saved_modes_show_their_rows() {
    for (lmb, row) in [
        ("", 2),
        ("[graphics]\nupscaler = \"dlss\"\n", 2),
        ("[graphics]\nupscaler_mode = \"perf\"\n", 0),
        ("[graphics]\nupscaler_mode = \"ultra-quality\"\n", 3),
    ] {
        let state = reloaded(&scratch("sparse-upscale-quality").join("settings.ini"), lmb);
        assert_eq!(boot_from(&state).known(SettingId::UpscaleQuality), Some(row), "{lmb:?}");
    }
}

#[test]
fn an_unlisted_launcher_fps_cap_shows_custom_and_survives_an_unrelated_f10_edit() {
    use super::super::lmb_config::{LmbDocument, read_game_settings};
    use super::{apply_pending_lmb_edit, shown, stage_lmb_persist};
    const LMB: &str = "[display]\nframe_rate = 90\n\n[graphics]\nupscaler = \"dlss\"\nupscaler_mode = \"quality\"\n";
    let mut state = fresh(scratch("fps-cap-90").join("settings.ini"));
    for (key, text) in read_game_settings(&LmbDocument::parse(LMB)) {
        let o = state.opts.iter_mut().find(|o| o.def.key == key).expect("option");
        assert!(super::super::take_saved(o, &text), "{key} = {text}");
    }
    for opt in &mut state.opts {
        opt.running = opt.wanted;
    }
    let frame_rate = state.opts.iter().position(|o| o.def.key == "frame_rate").expect("frame_rate");
    state.opts[frame_rate].title = Some(60.0);
    assert_eq!(shown(&state, SettingId::Refresh), None, "90 FPS has no row and shows as custom, not the title's cap");
    assert_eq!(super::super::startup_frame_rate(&state.opts), Some(90));

    assert!(apply(&mut state, SettingId::UpscaleQuality, 0).is_ok());
    let edit = stage_lmb_persist(&mut state, SettingId::UpscaleQuality, 0).expect("staged");
    let mut doc = LmbDocument::parse(LMB);
    apply_pending_lmb_edit(&mut doc, edit, false, false);
    let saved = LmbDocument::parse(&doc.serialize());
    assert_eq!(saved.get_i64("display", "frame_rate"), Some(90));
    assert_eq!(saved.get_str("graphics", "upscaler_mode").as_deref(), Some("perf"));
    assert_eq!(state.opts[frame_rate].written(), Some(90.0), "the cap still applies after the edit");

    assert!(apply(&mut state, SettingId::Refresh, value::FPS_60).is_ok());
    assert_eq!(shown(&state, SettingId::Refresh), Some(value::FPS_60));
    let sixty = state.opts[frame_rate].def.choices.iter().position(|c| c.value == 60.0);
    assert_eq!(state.opts[frame_rate].queued, Some(sixty), "the 60 FPS pick waits for the live apply");
}

#[test]
fn steam_prompt_aliases_save_the_same_launcher_value_and_startup_flag() {
    use super::super::lmb_config::{LmbDocument, read_menu_values, set_menu_value, build_startup_plan};
    for text in ["steam", "steamdeck", "sc"] {
        let mut doc = LmbDocument::new();
        set_menu_value(&mut doc, "prompts", Some(text));
        let loaded = LmbDocument::parse(&doc.serialize());
        assert_eq!(loaded.get_str("controls", "prompts").as_deref(), Some("steam"));
        assert_eq!(read_menu_values(&loaded)["prompts"], "steam");
        assert!(build_startup_plan(&loaded, false).menu_vars.contains(&("LARP_PROMPTS", "steam".to_owned())));
    }
}

#[test]
fn launch_seeds_allow_live_edits_and_only_configured_locks_refuse_them() {
    const CHILD: &str = "LARP_TEST_R4_LOCKS";
    let vars = [
        ("LARP_RESOLUTION", "3840x2160", SettingId::Resolution, 6),
        ("LARP_DISPLAY_MODE", "borderless", SettingId::WindowMode, 2),
        ("LARP_UPSCALER", "dlss", SettingId::Upscaler, 1),
        ("LARP_FRAME_GENERATION", "2x", SettingId::FrameGen, 0),
        ("LARP_REFLEX", "on", SettingId::Reflex, 0),
        ("LARP_FRAME_RATE", "240", SettingId::Refresh, value::FPS_60),
    ];
    let Ok(mode) = std::env::var(CHILD) else {
        for mode in ["seeds", "benchmark", "launch", "overrides"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.arg("--exact").arg("settings::overlay::tests::launch_seeds_allow_live_edits_and_only_configured_locks_refuse_them")
                .env(CHILD, mode).env_remove("LARP_BENCH_PROFILE").env_remove("LARP_LOCK_ENV");
            if mode == "benchmark" { cmd.env("LARP_BENCH_PROFILE", "og_4k_pin"); }
            if mode == "launch" { cmd.env("LARP_LOCK_ENV", "1"); }
            for (var, val, _, _) in vars { cmd.env(var, val); }
            assert!(cmd.status().unwrap().success(), "{mode}");
        }
        return;
    };
    let mut state = fresh(scratch("launch-seeds").join("settings.ini"));
    state.store.lock_policy = super::extra::LockPolicy::startup();
    for opt in &mut state.opts { opt.env = super::super::env(opt.def); }
    for (var, _, id, value) in vars {
        if mode == "overrides" { super::extra::record_override(var); }
        let expected = match mode.as_str() {
            "seeds" => None,
            "benchmark" => Some("Locked by benchmark"),
            "launch" => Some("Locked by launch flag"),
            _ => Some("Overridden by [overrides]"),
        };
        assert_eq!(super::lock_reason(&state, id).map(|reason| reason.label()), expected, "{id:?}");
        if mode == "seeds" {
            if id == SettingId::Refresh { assert_eq!(super::shown(&state, id), Some(value::FPS_240)); }
            let before = super::opt(&state, "resolution").unwrap();
            let running = state.opts[before].written();
            change(&mut state, id, value).unwrap();
            assert_eq!(super::shown(&state, id), Some(value), "{id:?}");
            if id == SettingId::Resolution {
                assert_eq!(state.opts[before].written(), running);
                let mut reboot = fresh(state.path.clone());
                let output = &mut reboot.opts[before];
                output.env = super::super::env(output.def);
                super::super::use_saved_output(output, false);
                assert!(output.env.is_none());
                assert_eq!(super::shown(&reboot, id), Some(value));
            }
        } else {
            assert_eq!(apply(&mut state, id, value), Err(HostError::Rejected));
        }
    }
}

#[test]
fn clean_boot_has_no_pending_restarts_or_experimental_features() {
    use larp_ingame_ui::OverlayHost;

    const CHILD: &str = "LARP_TEST_R4_CLEAN_BOOT";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.arg("--exact").arg("settings::overlay::tests::clean_boot_has_no_pending_restarts_or_experimental_features")
            .env(CHILD, "1");
        for var in ["LARP_CONFIG", "LARP_HDR", "LARP_FRAME_WARP", "LARP_DLSS_NR", "LARP_RT_GI_ULTRA"] { cmd.env_remove(var); }
        assert!(cmd.status().unwrap().success());
        return;
    }
    let path = scratch("clean-start").join("settings.ini");
    super::super::load(path);
    let boot = super::overlay_boot();
    for id in [SettingId::Hdr, SettingId::FrameWarp, SettingId::DlssNr, SettingId::RtGiUltra] {
        assert_eq!(boot.known(id), Some(value::OFF), "{id:?}");
    }
    for text in ["off", "0", "false"] {
        let mut state = fresh(scratch("explicit-off").join("settings.ini"));
        for (id, key) in [(SettingId::Hdr, "hdr"), (SettingId::FrameWarp, "frame_warp"), (SettingId::DlssNr, "dlss_nr"), (SettingId::RtGiUltra, "rt_gi_ultra")] {
            store::write_value(&mut state, key, Some(text)).unwrap();
            assert_eq!(super::shown(&state, id), Some(value::OFF));
        }
    }
    let restart = larp_ingame_ui::restart::RestartTracker::new(boot);
    assert!(restart.pending(&super::overlay_boot()).is_empty());
    {
        let mut guard = super::state();
        let state = guard.as_mut().unwrap();
        // A stale next-launch menu entry cannot turn an inactive renderer feature on.
        for key in ["hdr", "frame_warp", "dlss_nr", "rt_gi_ultra"] {
            store::write_value(state, key, Some("1")).unwrap();
        }
    }
    assert!(restart.pending(&super::overlay_boot()).is_empty());
    let mut host = super::OverlaySettings;
    host.apply_live_setting(SettingId::Hdr, value::ON, Takes::Now).unwrap();
    host.persist_setting(SettingId::Hdr, value::ON).unwrap();
    assert_eq!(restart.pending(&super::overlay_boot()).count(), 1);
}

#[test]
fn f10_edits_of_preset_settings_make_a_named_preset_custom_and_other_edits_keep_it() {
    use larp_settings_core::presets::{BUILTIN_PRESETS, apply_preset, detect_active_preset};
    use larp_settings_core::toml::LmbDoc;
    use super::super::lmb_config::LmbDocument;
    use super::{PRESET_SETTINGS, Preset, apply_pending_lmb_edit, shown, should_leave_preset, stage_lmb_persist};

    const CUSTOM_LMB: &str = "[meta]\nprofile = \"custom\"\nconsole = \"series-x\"\n\n[display]\nresolution = \"2560x1440\"\nframe_rate = 60\nhdr_peak_nits = 1500\n\n[graphics]\nupscaler = \"dlss\"\nupscaler_mode = \"quality\"\nfg_backend = \"auto\"\nfg_multiplier = \"off\"\nlatency_mode = \"reflex\"\nrt_ultra = \"max\"\nrt_gi_ultra = true\ndlss_preset = \"k\"\nvignette = false\n\n[controls]\npreset = \"vodka\"\n";
    const SERIES_X: u16 = 2;

    fn launched(name: &str, lmb: &str) -> State {
        let dir = scratch(name);
        let cfg = dir.join("lmb.toml");
        std::fs::write(&cfg, lmb).expect("lmb.toml");
        let doc = LmbDocument::from_file_text(lmb);
        let mut state = fresh(dir.join("settings.ini"));
        for (k, v) in super::super::lmb_config::read_game_settings(&doc) {
            if let Some(o) = state.opts.iter_mut().find(|o| o.def.key == k)
                && super::super::take_saved(o, &v)
            {
                o.running = o.wanted;
            }
        }
        for (k, v) in super::super::lmb_config::read_menu_values(&doc) {
            store::set_cached_value(&mut state, &k, Some(&v));
        }
        let _ = state.store.canon_doc.set(doc.canonical_doc());
        state.store.preset = Some(Preset::read(&doc));
        state
    }

    fn f10_edit(state: &mut State, lmb: &str, id: SettingId, choice: u16) -> String {
        assert!(apply(state, id, choice).is_ok(), "{id:?}");
        let edit = stage_lmb_persist(state, id, choice).expect("staged");
        let leave = should_leave_preset(state, id);
        if leave {
            state.store.preset.iter_mut().for_each(|preset| preset.choice = 0);
        }
        let mut doc = LmbDocument::from_file_text(lmb);
        apply_pending_lmb_edit(&mut doc, edit, leave, false);
        doc.to_file_text()
    }

    let mut canon = LmbDoc::parse(CUSTOM_LMB);
    let series_x_preset = BUILTIN_PRESETS.iter().find(|p| p.name == "series_x").expect("series_x");
    apply_preset(&mut canon, series_x_preset);
    canon.set("meta", "profile", "series_x");
    let series_x = canon.to_toml();
    assert_eq!(detect_active_preset(&LmbDoc::parse(&series_x), &*BUILTIN_PRESETS), "series_x");

    let edits = [
        (SettingId::Upscaler, 1),
        (SettingId::UpscaleQuality, 0),
        (SettingId::FrameGen, value::FG_OFF),
        (SettingId::Reflex, 0),
        (SettingId::RayReconstruction, value::ON),
        (SettingId::DlssPreset, 1),
        (SettingId::RtQuality, value::RT_MAX),
        (SettingId::RtGiUltra, value::ON),
    ];
    assert_eq!(edits.map(|(id, _)| id), PRESET_SETTINGS);
    for (id, choice) in edits.into_iter().chain([(SettingId::RrMode, 2)]) {
        let mut state = launched("f10-preset-owned", &series_x);
        assert_ne!(shown(&state, id), Some(choice), "{id:?}");
        let saved = f10_edit(&mut state, &series_x, id, choice);
        assert_eq!(state.store.preset.as_ref().map(|preset| preset.choice), Some(0), "{id:?}");
        assert_eq!(detect_active_preset(&LmbDoc::parse(&saved), &*BUILTIN_PRESETS), "Custom", "{id:?}");
    }
    let mut state = launched("f10-preset-kept", &series_x);
    for id in SettingId::ALL.into_iter().filter(|id| !PRESET_SETTINGS.contains(id) && *id != SettingId::RrMode) {
        assert!(!should_leave_preset(&state, id), "{id:?}");
    }
    for (id, choice) in [(SettingId::Refresh, value::FPS_120), (SettingId::Gamma, 20), (SettingId::ReduceMotion, value::ON), (SettingId::Prompts, value::PROMPTS_XBOX)] {
        assert_ne!(shown(&state, id), Some(choice), "{id:?}");
        let saved = f10_edit(&mut state, &series_x, id, choice);
        assert_eq!(state.store.preset.as_ref().map(|preset| preset.choice), Some(SERIES_X), "{id:?}");
        assert_eq!(detect_active_preset(&LmbDoc::parse(&saved), &*BUILTIN_PRESETS), "series_x", "{id:?}");
    }
    let mut custom = launched("f10-preset-already-custom", CUSTOM_LMB);
    let saved = f10_edit(&mut custom, CUSTOM_LMB, SettingId::Reflex, 0);
    assert_eq!(custom.store.preset.as_ref().map(|preset| preset.choice), Some(0));
    assert_eq!(detect_active_preset(&LmbDoc::parse(&saved), &*BUILTIN_PRESETS), "Custom");
}

#[test]
fn a_generator_edit_across_the_streamline_proxy_waits_for_the_restart_with_its_multiplier() {
    use super::super::lmb_config::{self, LmbDocument, StartupEnv};
    use larp_ingame_ui::OverlayHost;

    const CHILD: &str = "LARP_TEST_PROXIED_GENERATOR";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "settings::overlay::tests::a_generator_edit_across_the_streamline_proxy_waits_for_the_restart_with_its_multiplier"])
            .env(CHILD, "1").env_remove("LARP_LOCK_ENV").env_remove("LARP_BENCH_PROFILE").env_remove("LARP_FG_BACKEND")
            .status().unwrap();
        assert!(status.success());
        return;
    }
    let dir = scratch("proxied-generator");
    let cfg = dir.join("lmb.toml");
    let doc = LmbDocument::parse("[graphics]\nframe_generation = \"2x\"\nframe_generator = \"dlss\"\nupscaler = \"dlss\"\nstreamline = \"on\"\n");
    std::fs::write(&cfg, doc.serialize()).unwrap();
    lmb_config::set_active_path(Some(cfg.clone()));
    for change in lmb_config::build_startup_plan(&doc, false).resolve(|_| false) {
        if let StartupEnv::Menu(key, value) = change {
            unsafe { std::env::set_var(key, value) };
            super::extra::set_by_menu(key);
        }
    }
    assert_eq!(std::env::var("LARP_FRAME_GENERATOR").as_deref(), Ok("dlss"));
    assert_eq!(std::env::var("LARP_FG_BACKEND").as_deref(), Ok("streamline"));
    super::super::prime_frame_generation();
    super::super::load(dir.join("settings.ini"));
    super::super::STREAMLINE_ARMED.set(Some(true));
    let mut host = super::OverlaySettings;

    let select_generator = |text: &str| {
        let mut guard = super::super::state();
        let s = guard.as_mut().unwrap();
        let o = super::opt(s, "frame_generator").unwrap();
        let pick = s.opts[o].def.choices.iter().position(|c| c.text == text);
        assert!(pick.is_some(), "{text}");
        let takes = super::takes(store::apply_pick(s, o, pick));
        store::persist_pick(s, o).unwrap();
        let opt = &s.opts[o];
        assert_eq!(opt.wanted, pick, "{text}");
        (takes, opt.running.map(|i| opt.def.choices[i].text))
    };
    let multiplier_running = || {
        let guard = super::super::state();
        let s = guard.as_ref().unwrap();
        let opt = &s.opts[super::opt(s, "frame_generation").unwrap()];
        opt.running.map(|i| opt.def.choices[i].text)
    };
    let saved = |key: &str| LmbDocument::load_file(&cfg).unwrap().get_str("graphics", key);

    assert_eq!(host.timing(SettingId::FrameGen), Takes::Now);
    assert_eq!(larp_gpu::dlssfg::asked_count(), 1);
    assert_eq!(host.apply_live_setting(SettingId::FrameGen, 0, Takes::Now), Ok(Takes::Now));
    assert_eq!(multiplier_running(), Some("off"));
    assert_eq!(larp_gpu::dlssfg::asked_count(), 0);

    assert_eq!(select_generator("fsr"), (Takes::Start, Some("dlss")));
    assert!(larp_gpu::dlssfg::dlss_generator_selected(), "the running generator is kept until the restart");
    assert_eq!(saved("frame_generator").as_deref(), Some("fsr"));

    assert_eq!(host.timing(SettingId::FrameGen), Takes::Start);
    assert_eq!(host.apply_live_setting(SettingId::FrameGen, value::FG_2X, Takes::Now), Ok(Takes::Start));
    host.persist_setting(SettingId::FrameGen, value::FG_2X).unwrap();
    assert_eq!(saved("frame_generation").as_deref(), Some("2x"));
    assert_eq!(multiplier_running(), Some("off"));
    assert_eq!(larp_gpu::dlssfg::asked_count(), 0, "DLSS-G is not started for the FSR selection");
    assert!(larp_gpu::dlssfg::dlss_generator_selected());

    assert_eq!(host.apply_live_setting(SettingId::FrameGen, 0, Takes::Now), Ok(Takes::Now));
    assert_eq!(select_generator("mvfg"), (Takes::Start, Some("dlss")));
    assert_eq!(host.timing(SettingId::FrameGen), Takes::Start);

    assert_eq!(select_generator("dlss"), (Takes::Now, Some("dlss")));
    assert_eq!(host.timing(SettingId::FrameGen), Takes::Now);
    assert_eq!(host.apply_live_setting(SettingId::FrameGen, value::FG_2X, Takes::Now), Ok(Takes::Now));
    assert_eq!(multiplier_running(), Some("2x"));
    assert_eq!(larp_gpu::dlssfg::asked_count(), 1);

}

#[test]
fn unified_boot_and_sheet_use_the_same_choices_despite_legacy_files() {
    use super::super::lmb_config::{self, LmbDocument, StartupEnv};
    use larp_ingame_ui::OverlayHost;
    use larp_gpu::overlay::perf::{self, Size};

    const CHILD: &str = "LARP_TEST_UNIFIED_BOOT";
    if std::env::var_os(CHILD).is_none() {
        for backend in ["auto", "cold", "cold-streamline-on", "armed", "ngx"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "settings::overlay::tests::unified_boot_and_sheet_use_the_same_choices_despite_legacy_files"])
                .env(CHILD, backend).env_remove("LARP_LOCK_ENV").env_remove("LARP_BENCH_PROFILE")
                .status().unwrap();
            assert!(status.success(), "{backend}");
        }
        return;
    }
    let dir = scratch("unified-boot");
    let cfg = dir.join("lmb.toml");
    let ini = dir.join("settings.ini");
    std::fs::write(&ini, "frame_generation = off\nupscaler = fsr\nreflex = off\n").unwrap();
    std::fs::write(dir.join("menu_style.ini"), "perf_overlay = 0\noverlay_hud = off\n").unwrap();
    let scenario = std::env::var(CHILD).unwrap();
    let ngx = scenario == "ngx";
    let armed = scenario == "armed";
    let forced = scenario == "cold-streamline-on";
    let cold = scenario == "cold" || forced;
    let explicit_sl = armed || forced;
    let live = ngx || armed;
    let mut doc = LmbDocument::parse(r#"[graphics]
frame_generation = "2x"
frame_generator = "dlss"
upscaler = "dlss"
reflex = "boost"
streamline = "auto"
[ui]
perf_overlay = "mini"
pad_chord = false
"#);
    if cold { doc.set("graphics", "frame_generation", lmb_config::LmbValue::Str("off".into())); }
    if explicit_sl { doc.set("graphics", "streamline", lmb_config::LmbValue::Str("on".into())); }
    if ngx { doc.set("graphics", "streamline", lmb_config::LmbValue::Str("off".into())); }
    std::fs::write(&cfg, doc.serialize()).unwrap();
    lmb_config::set_active_path(Some(cfg.clone()));
    let plan = lmb_config::build_startup_plan(&doc, false);
    for change in plan.resolve(|_| false) {
        if let StartupEnv::Menu(key, value) = change {
            unsafe { std::env::set_var(key, value) };
            super::extra::set_by_menu(key);
        }
    }
    for (key, expected) in [("LARP_FRAME_GENERATION", if cold { "off" } else { "2x" }), ("LARP_FRAME_GENERATOR", "dlss"),
        ("LARP_UPSCALER", "dlss"), ("LARP_REFLEX", "boost"), ("LARP_PERF_OVERLAY", "mini")] {
        assert_eq!(std::env::var(key).as_deref(), Ok(expected));
    }
    if ngx {
        assert_eq!(std::env::var("LARP_FG_BACKEND").as_deref(), Ok("ngx"));
    } else if explicit_sl {
        assert_eq!(std::env::var("LARP_FG_BACKEND").as_deref(), Ok("streamline"));
    } else {
        assert!(std::env::var("LARP_FG_BACKEND").is_err(), "streamline=auto leaves LARP_FG_BACKEND unset ({scenario})");
    }
    super::super::prime_frame_generation();
    assert_eq!(larp_gpu::dlssfg::asked_count(), u32::from(!cold));
    assert_eq!(larp_gpu::slfg::backend_streamline(), armed, "{scenario}");
    super::super::load(ini.clone());
    assert_eq!(perf::size(), Size::Small);
    let mut host = super::OverlaySettings;
    let snapshot = host.snapshot().unwrap();
    for (id, v) in [(SettingId::FrameGen, if cold { 0 } else { value::FG_2X }), (SettingId::PerfHud, value::HUD_COMPACT),
        (SettingId::Upscaler, value::UPSCALER_DLSS), (SettingId::Reflex, 2), (SettingId::PadChord, value::OFF)] {
        assert_eq!(snapshot.known(id), Some(v), "{id:?}");
        assert!(!host.fixed(id), "{id:?}");
    }
    if armed {
        super::super::STREAMLINE_ARMED.set(Some(true));
        assert_eq!(host.timing(SettingId::FrameGen), Takes::Now);
    } else if cold {
        assert_eq!(host.timing(SettingId::FrameGen), Takes::Start);
    }
    for (v, expected) in [(0, Takes::Now), (1, if live { Takes::Now } else { Takes::Start })] {
        assert_eq!(host.apply_live_setting(SettingId::FrameGen, v, Takes::Now), Ok(expected));
        host.persist_setting(SettingId::FrameGen, v).unwrap();
        let saved = LmbDocument::load_file(&cfg).unwrap();
        assert_eq!(saved.get_str("graphics", "frame_generation").as_deref(), Some(if v == 0 { "off" } else { "2x" }));
        let guard = super::super::state();
        let s = guard.as_ref().unwrap();
        let o = &s.opts[super::opt(s, "frame_generation").unwrap()];
        assert_eq!(o.running.unwrap(), if live { v as usize } else { 0 });
        assert_eq!(larp_gpu::dlssfg::asked_count(), if live { u32::from(v) } else { 0 });
    }
    if armed {
        for (v, generated) in [(value::FG_3X, 2), (value::FG_4X, 3), (value::FG_2X, 1)] {
            assert_eq!(host.apply_live_setting(SettingId::FrameGen, v, Takes::Now), Ok(Takes::Now));
            assert_eq!(larp_gpu::dlssfg::asked_count(), generated);
        }
    }
    assert!(std::fs::read_to_string(ini).unwrap().contains("frame_generation = off"));
}

#[test]
fn aim_vignette_waits_for_restart_in_overlay() {
    let dir = scratch("aim-vignette");
    let mut s = fresh(dir.join("settings.ini"));
    assert_eq!(super::shown(&s, SettingId::AimVignette), Some(value::ON));
    assert_eq!(super::timing(&s, SettingId::AimVignette), Takes::Start);
    assert_eq!(change(&mut s, SettingId::AimVignette, value::OFF), Ok(Takes::Start));
    assert_eq!(super::shown(&s, SettingId::AimVignette), Some(value::OFF));
    assert_eq!(super::shown(&s, SettingId::Vignette), Some(value::ON));
    assert_eq!(change(&mut s, SettingId::AimVignette, value::ON), Ok(Takes::Start));
    assert_eq!(super::shown(&s, SettingId::AimVignette), Some(value::ON));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rain_fix_applies_live_and_weather_fix_waits_for_restart_in_overlay() {
    use super::{shown, timing};
    let prev_rain = super::super::rain_fix_enabled();
    let dir = scratch("weather-rain-overlay");
    let mut s = fresh(dir.join("settings.ini"));

    // Both default to ON when unset.
    assert_eq!(shown(&s, SettingId::WeatherFix), Some(value::ON));
    assert_eq!(shown(&s, SettingId::RainFix), Some(value::ON));
    assert_eq!(timing(&s, SettingId::WeatherFix), Takes::Start);
    assert_eq!(timing(&s, SettingId::RainFix), Takes::Now);

    // RainFix toggles live and publishes atomically for apps/larp/src/rain.rs.
    assert_eq!(change(&mut s, SettingId::RainFix, value::OFF), Ok(Takes::Now));
    assert!(!super::super::rain_fix_enabled());
    assert_eq!(super::super::rain_fix(), Some(false));
    assert_eq!(shown(&s, SettingId::RainFix), Some(value::OFF));
    assert_eq!(change(&mut s, SettingId::RainFix, value::ON), Ok(Takes::Now));
    assert!(super::super::rain_fix_enabled());
    assert_eq!(super::super::rain_fix(), Some(true));
    assert_eq!(shown(&s, SettingId::RainFix), Some(value::ON));

    // WeatherFix persists cleanly and reports restart timing.
    assert_eq!(change(&mut s, SettingId::WeatherFix, value::OFF), Ok(Takes::Start));
    assert_eq!(shown(&s, SettingId::WeatherFix), Some(value::OFF));
    assert_eq!(change(&mut s, SettingId::WeatherFix, value::ON), Ok(Takes::Start));
    assert_eq!(shown(&s, SettingId::WeatherFix), Some(value::ON));

    super::super::set_rain_fix_enabled(prev_rain);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn first_person_fov_applies_live_persists_and_is_never_locked_by_the_launcher() {
    let dir = scratch("first-person-fov");
    let path = dir.join("settings.ini");
    let mut s = fresh(path.clone());
    assert_eq!(boot_from(&s).get(SettingId::FirstPersonFov), 0);
    assert!(!fixed(&s, SettingId::FirstPersonFov));

    assert_eq!(change(&mut s, SettingId::FirstPersonFov, 31), Ok(Takes::Now));
    assert_eq!(wanted(&s, "first_person_fov"), Some("90"));
    assert_eq!(super::super::first_person_fov(), Some(90.0));
    assert_eq!(boot_from(&s).get(SettingId::FirstPersonFov), 31);
    assert_eq!(boot_from(&fresh(path.clone())).get(SettingId::FirstPersonFov), 31);
    assert!(!fixed(&s, SettingId::FirstPersonFov));
    assert!(!super::should_leave_preset(&s, SettingId::FirstPersonFov));
    let lmb = |s: &mut State, v: u16| {
        let mut doc = super::super::lmb_config::LmbDocument::parse("[controls]\nfirst_person = true\n");
        let edit = super::stage_lmb_persist(s, SettingId::FirstPersonFov, v).expect("staged");
        super::apply_pending_lmb_edit(&mut doc, edit, false, false);
        super::super::lmb_config::LmbDocument::parse(&doc.serialize())
    };
    let doc = lmb(&mut s, 31);
    assert_eq!(doc.get("controls", "first_person_fov"), Some(&super::super::lmb_config::LmbValue::Int(90)));
    assert_eq!(doc.get_bool("controls", "first_person"), Some(true));
    assert_eq!(doc.get("graphics.game", "first_person_fov"), None);

    assert_eq!(change(&mut s, SettingId::FirstPersonFov, 0), Ok(Takes::Now));
    assert_eq!(wanted(&s, "first_person_fov"), None);
    assert_eq!(super::super::first_person_fov(), None);
    assert_eq!(boot_from(&s).get(SettingId::FirstPersonFov), 0);
    assert_eq!(lmb(&mut s, 0).get("controls", "first_person_fov"), Some(&super::super::lmb_config::LmbValue::Int(0)));
    assert_eq!(change(&mut s, SettingId::FirstPersonFov, 62), Err(HostError::Rejected));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn controls_rows_map_every_choice_onto_a_kept_start_value_and_refuse_the_rest() {
    let rows = [
        SettingId::LookSensitivity,
        SettingId::InvertY,
        SettingId::WheelInvert,
        SettingId::VehicleAutoCenter,
        SettingId::MixedInput,
    ];
    for id in rows {
        let Link::Start { key, picks } = link(id) else {
            panic!("{id:?} is not a start row");
        };
        let row = &super::super::extra::STARTS[super::super::extra::start(key).expect(key)];
        assert_eq!(picks.len(), id.spec().options.len(), "{id:?}");
        for pick in picks {
            assert!(row.values.iter().any(|(value, _)| value == pick), "{id:?} {pick}");
        }
        let mut s = fresh(scratch(key).join("settings.ini"));
        let past = u16::try_from(picks.len()).unwrap();
        assert_eq!(apply(&mut s, id, past), Err(HostError::Rejected), "{id:?}");
    }
    let Link::Kept { values, .. } = link(SettingId::ControlPreset) else {
        panic!("ControlPreset is not a kept row");
    };
    assert_eq!(values, &["default", "vodka", "classic", "custom"]);
    assert_eq!(values.len(), SettingId::ControlPreset.spec().options.len());
}

#[test]
fn raw_rows_templates_and_exports_round_trip_through_lmb_toml() {
    use super::super::lmb_config;
    use larp_ingame_ui::OverlayHost;
    use larp_settings_core::presets::{BUILTIN_PRESETS, Preset, apply_preset, detect_active_preset, export_preset, import_preset};
    use larp_settings_core::toml::LmbDoc;

    const CHILD: &str = "LARP_TEST_RAW_TEMPLATES";
    const NAME: &str = "settings::overlay::tests::raw_rows_templates_and_exports_round_trip_through_lmb_toml";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME])
            .env(CHILD, "1").env_remove("LARP_LOCK_ENV").env_remove("LARP_BENCH_PROFILE")
            .status().unwrap();
        assert!(status.success());
        return;
    }
    const SERIES_X: u16 = 2;
    const FIRST_SAVED: u16 = 6;
    let dir = scratch("raw-templates");
    let cfg = dir.join("lmb.toml");
    let original = "[meta]\nprofile = \"custom\"\n\n[graphics]\nupscaler = \"dlss\"\n";
    std::fs::write(&cfg, original).unwrap();
    let mut mine = LmbDoc::default();
    apply_preset(&mut mine, &BUILTIN_PRESETS[2]);
    mine.set("graphics", "lod_scale", "1.5");
    std::fs::create_dir_all(dir.join("presets")).unwrap();
    std::fs::write(dir.join("presets").join("mine.toml"), export_preset(&mine, "Mine")).unwrap();
    lmb_config::set_active_path(Some(cfg.clone()));
    super::super::load(dir.join("settings.ini"));
    let mut host = super::OverlaySettings;
    let saved = || lmb_config::canonical_snapshot(&cfg).unwrap();
    let text = |doc: &LmbDoc, section: &str, key: &str| doc.get(section, key).and_then(|value| value.scalar_text());
    let all: Vec<Preset> = BUILTIN_PRESETS.iter().cloned().chain([import_preset(&std::fs::read_to_string(dir.join("presets/mine.toml")).unwrap()).unwrap().preset]).collect();

    let names = host.saved_preset_names();
    assert_eq!(names[0].map(|name| name.as_str().to_owned()).as_deref(), Some("Mine"));
    assert!(names[1..].iter().all(Option::is_none));
    assert_eq!(host.current(SettingId::GraphicsPreset), Some(0));

    assert_eq!(host.timing(SettingId::RawTweaks), Takes::Now);
    assert_eq!(host.apply_live_setting(SettingId::RawTweaks, value::ON, Takes::Now), Ok(Takes::Now));
    host.persist_setting(SettingId::RawTweaks, value::ON).unwrap();
    assert_eq!(host.current(SettingId::RawTweaks), Some(value::ON));
    assert_eq!(std::fs::read_to_string(&cfg).unwrap(), original, "Raw Engine Tweaks is never saved");

    assert_eq!(host.timing(SettingId::GraphicsPreset), Takes::Reset);
    assert_eq!(host.apply_live_setting(SettingId::GraphicsPreset, SERIES_X, Takes::Now), Ok(Takes::Reset));
    host.persist_setting(SettingId::GraphicsPreset, SERIES_X).unwrap();
    let doc = saved();
    assert_eq!(text(&doc, "meta", "profile").as_deref(), Some("series_x"));
    assert_eq!(detect_active_preset(&doc, &all), "series_x");
    assert_eq!(host.current(SettingId::GraphicsPreset), Some(SERIES_X));

    let (raw, v) = SettingId::ALL
        .into_iter()
        .filter(|id| id.is_raw() && id.canon().unwrap().tokens.len() > 3)
        .find_map(|id| {
            let canon = id.canon().unwrap();
            let v = (1..canon.tokens.len()).find(|&v| {
                let mut edited = doc.clone();
                edited.set("raw_block", canon.key, larp_settings_core::toml::LmbValue::from(canon.tokens[v]));
                detect_active_preset(&edited, &all) == "Custom"
            })?;
            Some((id, u16::try_from(v).unwrap()))
        })
        .expect("a raw field series_x owns");
    let canon = raw.canon().unwrap();
    let want_raw = raw.spec().when;
    assert_eq!(host.timing(raw), want_raw);
    assert_eq!(host.apply_live_setting(raw, v, Takes::Now), Ok(want_raw));
    host.persist_setting(raw, v).unwrap();
    let doc = saved();
    assert_eq!(text(&doc, "raw_block", canon.key).as_deref(), Some(canon.tokens[usize::from(v)]), "{raw:?}");
    assert_eq!(text(&doc, "meta", "profile").as_deref(), Some("custom"));
    assert_eq!(host.current(SettingId::GraphicsPreset), Some(0));
    assert_eq!(host.current(raw), Some(v));
    assert_eq!(host.apply_live_setting(raw, 0, Takes::Now), Ok(want_raw));
    host.persist_setting(raw, 0).unwrap();
    assert_eq!(saved().get("raw_block", canon.key), None, "Game default takes {} out", canon.key);
    assert_eq!(host.current(raw), Some(0));

    assert_eq!(host.apply_live_setting(SettingId::GraphicsPreset, FIRST_SAVED, Takes::Now), Ok(Takes::Reset));
    host.persist_setting(SettingId::GraphicsPreset, FIRST_SAVED).unwrap();
    let doc = saved();
    assert_eq!(detect_active_preset(&doc, &all), "Mine");
    assert_eq!(text(&doc, "meta", "profile").as_deref(), Some("custom"));
    assert_eq!(host.current(SettingId::GraphicsPreset), Some(FIRST_SAVED));
    assert_eq!(host.apply_live_setting(SettingId::GraphicsPreset, FIRST_SAVED + 1, Takes::Now), Err(HostError::Rejected));

    let exported = host.export_preset().unwrap();
    let stem = exported.as_str().strip_suffix(".toml").expect("toml name");
    assert!(stem.starts_with("exported-"), "{stem}");
    let file = std::fs::read_to_string(dir.join("presets").join(exported.as_str())).unwrap();
    let imported = import_preset(&file).unwrap().preset;
    assert_eq!(imported.name, stem);
    assert_eq!(detect_active_preset(&doc, std::slice::from_ref(&imported)), stem);

    lmb_config::flush_lmb_writes_sync().unwrap();
    let before = host.current(raw).expect("raw row shown");
    let other = (1..canon.tokens.len())
        .map(|i| u16::try_from(i).unwrap())
        .find(|&i| i != before && !canon.tokens[usize::from(i)].is_empty())
        .expect("another raw value");
    let mut outside = saved();
    outside.set("raw_block", canon.key, larp_settings_core::toml::LmbValue::from(canon.tokens[usize::from(other)]));
    std::fs::write(&cfg, outside.to_toml()).unwrap();
    assert!(host.snapshot().is_some());
    assert_eq!(host.current(raw), Some(other), "reopening F10 reads what another writer saved");
}

#[test]
fn f10_sync_interval_reaches_the_live_present_interval() {
    let _gpu = store::GPU_SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = larp_gpu::explicit_sync_interval();
    let dir = scratch("sync-interval-live");
    let mut s = fresh(dir.join("settings.ini"));

    assert_eq!(change(&mut s, SettingId::SyncInterval, 2), Ok(Takes::Reset));
    assert_eq!(wanted(&s, "sync_interval"), Some("2"));
    assert_eq!(larp_gpu::explicit_sync_interval(), Some(2));

    assert_eq!(change(&mut s, SettingId::SyncInterval, 4), Ok(Takes::Reset));
    assert_eq!(larp_gpu::explicit_sync_interval(), Some(4));

    assert_eq!(change(&mut s, SettingId::SyncInterval, 0), Ok(Takes::Reset));
    assert_eq!(wanted(&s, "sync_interval"), None);
    assert_eq!(larp_gpu::explicit_sync_interval(), None);

    larp_gpu::set_sync_interval(before);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn path_tracing_enables_prerequisites_without_clobbering_other_settings() {
    use super::super::lmb_config::{self, LmbDocument};
    use larp_ingame_ui::OverlayHost;

    const CHILD: &str = "LARP_TEST_PT_PREREQS";
    if std::env::var_os(CHILD).is_none() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "settings::overlay::tests::path_tracing_enables_prerequisites_without_clobbering_other_settings",
                "--nocapture",
            ])
            .env(CHILD, "1");
        for (var, _) in std::env::vars_os() {
            if var.to_string_lossy().starts_with("LARP_") && var != CHILD {
                child.env_remove(var);
            }
        }
        assert!(child.status().unwrap().success());
        return;
    }

    let dir = std::env::temp_dir().join(format!("larp-pt-prereqs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("lmb.toml");
    std::fs::write(
        &path,
        "[display]\nframe_rate = 90\n[graphics]\nupscaler = 'fsr'\nfg_camera = 'projection'\nrt_ultra = 'off'\nrt_gi_ultra = false\n         motion_blur = false\n[overrides]\nLARP_CUSTOM_KEEP = 'yes'\n",
    )
    .unwrap();
    fn dummy_pt_view() -> Option<(u32, u64)> { Some((0, 1)) }
    let _ = larp_gpu::pt::install(dummy_pt_view);
    larp_gpu::pt::publish();
    lmb_config::set_active_path(Some(path.clone()));
    super::super::load(dir.join("settings.ini"));
    let mut host = super::OverlaySettings;

    assert_eq!(host.current(SettingId::PathTracing), Some(value::PT_OFF));
    assert_eq!(host.current(SettingId::RayReconstruction), Some(value::OFF));
    assert_eq!(host.current(SettingId::RtQuality), Some(value::RT_STOCK));
    assert_eq!(host.current(SettingId::RtGiUltra), Some(value::OFF));

    for (v, expected_mode) in [(value::PT_LITE, "lite"), (value::PT_FULL, "full")] {
        assert_eq!(host.apply_live_setting(SettingId::PathTracing, v, Takes::Reset), Ok(Takes::Reset));
        assert_eq!(host.current(SettingId::PathTracing), Some(v));
        assert_eq!(host.current(SettingId::Upscaler), Some(value::UPSCALER_DLSS_RR));
        assert_eq!(host.current(SettingId::RayReconstruction), Some(value::ON));
        assert_eq!(host.current(SettingId::RtQuality), Some(value::RT_CRISP));
        assert_eq!(host.current(SettingId::RtGiUltra), Some(value::ON));

        host.persist_setting(SettingId::PathTracing, v).unwrap();
        lmb_config::flush_lmb_writes_sync().unwrap();
        let saved = LmbDocument::load_file(&path).unwrap();
        let canon = saved.canonical_doc();
        assert_eq!(canon.get("graphics", "path_tracing").and_then(|x| x.as_str()), Some(expected_mode));
        assert_eq!(canon.get("graphics", "upscaler").and_then(|x| x.as_str()), Some("dlss"));
        assert_eq!(canon.get("graphics", "ray_reconstruction"), Some(&larp_settings_core::toml::LmbValue::Bool(true)));
        assert_eq!(canon.get("graphics", "rt_ultra").and_then(|x| x.as_str()), Some("crisp"));
        assert_eq!(canon.get("graphics", "rt_gi_ultra"), Some(&larp_settings_core::toml::LmbValue::Bool(true)));
        assert_eq!(canon.get("display", "frame_rate"), Some(&larp_settings_core::toml::LmbValue::Int(90)));
        assert_eq!(canon.get("graphics", "fg_camera").and_then(|x| x.as_str()), Some("projection"));
        assert_eq!(canon.get("graphics", "motion_blur"), Some(&larp_settings_core::toml::LmbValue::Bool(false)));
        assert_eq!(saved.get_str("overrides", "LARP_CUSTOM_KEEP").as_deref(), Some("yes"));
    }

    assert_eq!(host.apply_live_setting(SettingId::RtQuality, value::RT_MAX, Takes::Reset), Ok(Takes::Reset));
    host.persist_setting(SettingId::RtQuality, value::RT_MAX).unwrap();
    lmb_config::flush_lmb_writes_sync().unwrap();
    assert_eq!(host.apply_live_setting(SettingId::PathTracing, value::PT_FULL, Takes::Reset), Ok(Takes::Reset));
    assert_eq!(host.current(SettingId::RtQuality), Some(value::RT_MAX));
    host.persist_setting(SettingId::PathTracing, value::PT_FULL).unwrap();
    lmb_config::flush_lmb_writes_sync().unwrap();
    assert_eq!(
        LmbDocument::load_file(&path).unwrap().canonical_doc().get("graphics", "rt_ultra").and_then(|x| x.as_str()),
        Some("max")
    );

    assert_eq!(host.apply_live_setting(SettingId::PathTracing, value::PT_OFF, Takes::Reset), Ok(Takes::Reset));
    host.persist_setting(SettingId::PathTracing, value::PT_OFF).unwrap();
    lmb_config::flush_lmb_writes_sync().unwrap();
    let after_off = LmbDocument::load_file(&path).unwrap();
    let canon_off = after_off.canonical_doc();
    assert_eq!(canon_off.get("graphics", "path_tracing").and_then(|x| x.as_str()), Some("off"));
    assert_eq!(canon_off.get("graphics", "rt_gi_ultra"), Some(&larp_settings_core::toml::LmbValue::Bool(true)));
    assert_eq!(canon_off.get("graphics", "rt_ultra").and_then(|x| x.as_str()), Some("max"));
    assert_eq!(canon_off.get("display", "frame_rate"), Some(&larp_settings_core::toml::LmbValue::Int(90)));
    assert_eq!(canon_off.get("graphics", "fg_camera").and_then(|x| x.as_str()), Some("projection"));

    let ps5_idx = larp_settings_core::presets::BUILTIN_PRESETS
        .iter()
        .position(|preset| preset.name == "ps5_pro")
        .map(|i| u16::try_from(i + 1).unwrap())
        .expect("ps5_pro preset");
    assert_eq!(host.apply_live_setting(SettingId::GraphicsPreset, ps5_idx, Takes::Reset), Ok(Takes::Reset));
    host.persist_setting(SettingId::GraphicsPreset, ps5_idx).unwrap();
    lmb_config::flush_lmb_writes_sync().unwrap();
    assert_eq!(host.current(SettingId::GraphicsPreset), Some(ps5_idx));
    assert_eq!(host.current(SettingId::PathTracing), Some(value::PT_OFF));

    assert_eq!(host.apply_live_setting(SettingId::PathTracing, value::PT_FULL, Takes::Reset), Ok(Takes::Reset));
    host.persist_setting(SettingId::PathTracing, value::PT_FULL).unwrap();
    lmb_config::flush_lmb_writes_sync().unwrap();
    let after_pt = LmbDocument::load_file(&path).unwrap().canonical_doc();
    assert_eq!(after_pt.get("meta", "profile").and_then(|x| x.as_str()), Some("custom"));
    assert_eq!(host.current(SettingId::GraphicsPreset), Some(0));

    assert_eq!(host.apply_live_setting(SettingId::GraphicsPreset, ps5_idx, Takes::Reset), Ok(Takes::Reset));
    host.persist_setting(SettingId::GraphicsPreset, ps5_idx).unwrap();
    lmb_config::flush_lmb_writes_sync().unwrap();
    let after_preset = LmbDocument::load_file(&path).unwrap().canonical_doc();
    assert_eq!(after_preset.get("graphics", "path_tracing"), None);
    assert_eq!(host.current(SettingId::PathTracing), Some(value::PT_OFF));

    assert_eq!(host.apply_live_setting(SettingId::RtGiUltra, value::OFF, Takes::Reset), Ok(Takes::Reset));
    host.persist_setting(SettingId::RtGiUltra, value::OFF).unwrap();
    lmb_config::flush_lmb_writes_sync().unwrap();
    super::super::record_override("LARP_RT_GI_ULTRA");
    assert_eq!(
        host.apply_live_setting(SettingId::PathTracing, value::PT_FULL, Takes::Start),
        Err(HostError::Rejected)
    );
    assert_eq!(host.current(SettingId::PathTracing), Some(value::PT_OFF));

    let _ = std::fs::remove_dir_all(&dir);
}

fn alone(name: &str, child: &str, vars: &[(&str, &str)]) -> bool {
    if std::env::var_os(child).is_some() {
        return false;
    }
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", &format!("settings::overlay::tests::{name}"), "--nocapture"]);
    for (var, _) in std::env::vars_os() {
        if var.to_string_lossy().starts_with("LARP_") {
            cmd.env_remove(var);
        }
    }
    assert!(cmd.env(child, "1").envs(vars.iter().copied()).status().unwrap().success());
    true
}

#[test]
fn heat_haze_respects_the_launch_pipeline_skip() {
    const NAME: &str = "heat_haze_respects_the_launch_pipeline_skip";
    const CHILD: &str = "LARP_TEST_HEATWAVE_PIN";
    if alone(NAME, CHILD, &[(CHILD, "pinned"), ("LARP_SKIP_PIPELINES", "deadbeef00000001, 0AE87DF57872CDDB ")]) {
        alone(NAME, CHILD, &[(CHILD, "unrelated"), ("LARP_SKIP_PIPELINES", "deadbeef00000001")]);
        alone(NAME, CHILD, &[]);
        return;
    }

    let dir = scratch("heatwave-pin");
    let mut s = fresh(dir.join("settings.ini"));
    let id = SettingId::HeatHaze;
    if std::env::var(CHILD).as_deref() == Ok("pinned") {
        assert_eq!(super::lock_reason(&s, id), Some(super::LockReason::Launch));
        assert_eq!(boot_from(&s).label(id), "Off");
        assert_eq!(change(&mut s, id, value::ON), Err(HostError::Rejected));
        assert_eq!(boot_from(&s).label(id), "Off");
    } else {
        assert_eq!(super::lock_reason(&s, id), None);
        assert_eq!(boot_from(&s).label(id), "On");
        assert_eq!(change(&mut s, id, value::OFF), Ok(Takes::Now));
        assert_eq!(boot_from(&s).label(id), "Off");
        assert_eq!(change(&mut s, id, value::ON), Ok(Takes::Now));
        assert_eq!(boot_from(&s).label(id), "On");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn path_tracing_built_in() {
    fn view() -> Option<(u32, u64)> {
        Some((0, 1))
    }
    let _ = larp_gpu::pt::install(view);
    larp_gpu::pt::publish();
}

#[test]
fn a_locked_prerequisite_refuses_path_tracing_before_it_is_asked() {
    const NAME: &str = "a_locked_prerequisite_refuses_path_tracing_before_it_is_asked";
    const CHILD: &str = "LARP_TEST_PT_LOCKED";
    let locks = [("LARP_UPSCALER", "Upscal"), ("LARP_RT_GI_ULTRA", "Ray-Traced GI")];
    let Ok(var) = std::env::var(CHILD) else {
        for (var, _) in locks {
            alone(NAME, CHILD, &[(CHILD, var)]);
        }
        return;
    };
    let locked = locks.into_iter().find(|(name, _)| *name == var).expect("a known lock").1;
    let mut s = fresh(scratch("pt-locked").join("settings.ini"));
    apply(&mut s, SettingId::Upscaler, upscaler_index(larp_gpu::dlss::FSR).unwrap()).unwrap();
    s.store.lock_policy = super::extra::LockPolicy::startup();
    super::extra::record_override(&var);
    let before = SettingId::ALL.map(|id| super::shown(&s, id));
    let why = super::pick_path_tracing(&mut s, value::PT_FULL).unwrap_err();
    assert!(why.contains(locked) && why.contains("locked"), "{var}: {why}");
    assert_eq!(larp_gpu::pt::last_error(), None, "{var}: path tracing was asked before its prerequisites held");
    assert_eq!(wanted(&s, "upscaler"), Some("fsr"));
    assert_eq!(SettingId::ALL.map(|id| super::shown(&s, id)), before);
    assert!(larp_gpu::pt::ask_mode(2).is_err());
    assert!(larp_gpu::pt::last_error().is_some(), "asking while path tracing is missing must leave a trace");
}

#[test]
fn path_tracing_is_shown_unavailable_until_its_hooks_are_in() {
    if alone("path_tracing_is_shown_unavailable_until_its_hooks_are_in", "LARP_TEST_PT_UNAVAILABLE", &[]) {
        return;
    }
    let mut s = fresh(scratch("pt-unavailable").join("settings.ini"));
    assert_eq!(super::lock_reason(&s, SettingId::PathTracing), Some(super::LockReason::Unavailable));
    assert_eq!(apply(&mut s, SettingId::PathTracing, value::PT_LITE), Err(HostError::Rejected));
    path_tracing_built_in();
    assert_eq!(super::lock_reason(&s, SettingId::PathTracing), None);
}

struct KeptSwitch {
    name: &'static str,
    id: SettingId,
    key: &'static str,
    var: &'static str,
    takes: Takes,
    hook: fn(),
    asked: fn() -> bool,
}

#[test]
fn standalone_rtao_is_kept_across_restarts_and_yields_to_its_variable() {
    kept_across_restarts(KeptSwitch {
        name: "standalone_rtao_is_kept_across_restarts_and_yields_to_its_variable",
        id: SettingId::StandaloneRtao,
        key: "standalone_rtao",
        var: "LARP_STANDALONE_RTAO",
        takes: Takes::Reset,
        hook: path_tracing_built_in,
        asked: larp_gpu::pt::rtao_asked,
    });
}

#[test]
fn a_saved_standalone_gi_never_suspends_full_path_tracing_and_only_its_variable_turns_it_on() {
    use super::super::{boot, lmb_config};
    use larp_gpu::pt;
    use larp_ingame_ui::OverlayHost;
    use larp_settings_core::pipeline::{NvidiaArch, PipelineIntent, resolve_pipeline};
    const NAME: &str = "a_saved_standalone_gi_never_suspends_full_path_tracing_and_only_its_variable_turns_it_on";
    const CHILD: &str = "LARP_TEST_STALE_GI";
    const SAVED: &str = "[graphics]\nupscaler = 'dlss'\nray_reconstruction = true\nrt_gi_ultra = true\npath_tracing = 'full'\npt_gi_only = true\n";
    if alone(NAME, CHILD, &[(CHILD, "upgraded")]) {
        alone(NAME, CHILD, &[(CHILD, "read_only")]);
        alone(NAME, CHILD, &[(CHILD, "asked"), ("LARP_PT_GI_ONLY", "1")]);
        return;
    }
    let case = std::env::var(CHILD).unwrap();
    let dir = scratch(&format!("stale-gi-{case}"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("lmb.toml");
    std::fs::write(&path, SAVED).unwrap();
    if case != "read_only" {
        let report = boot::migrate_file(&path).unwrap().expect("the retired key is removed");
        assert_eq!(report.removed_retired, ["graphics.pt_gi_only"]);
        assert!(!std::fs::read_to_string(&path).unwrap().contains("pt_gi_only"));
    }
    let doc = lmb_config::LmbDocument::load_file(&path).unwrap();
    for change in lmb_config::build_startup_plan(&doc, false).resolve(|var| std::env::var_os(var).is_some()) {
        if let lmb_config::StartupEnv::Menu(var, _) = change {
            assert_ne!(var, "LARP_PT_GI_ONLY");
        }
    }
    let canonical = doc.canonical_doc();
    let caps = boot::SystemCaps { nvidia_arch: NvidiaArch::Ada40, ..boot::fail_open_caps() };
    let effective = resolve_pipeline(&PipelineIntent::from_lmb(&canonical), &caps);
    let vars: Vec<_> = boot::path_tracing_env(&canonical, &effective).collect();
    assert!(!vars.is_empty());
    for (var, text) in vars {
        unsafe { std::env::set_var(var, text) };
    }
    pt::hit_scene_hooked();
    path_tracing_built_in();
    lmb_config::set_active_path(Some(path));
    super::super::load(dir.join("settings.ini"));
    let mut host = super::OverlaySettings;
    let asked = case == "asked";
    assert_eq!(pt::gi_only_asked(), asked);
    assert_eq!((pt::runtime_mode(), pt::suspended()), (if asked { 0 } else { 2 }, None));
    assert_eq!(host.current(SettingId::PathTracing), Some(if asked { value::PT_OFF } else { value::PT_FULL }));
    if asked {
        assert_eq!(host.apply_live_setting(SettingId::PathTracing, value::PT_FULL, Takes::Reset), Ok(Takes::Reset));
        assert!(!pt::gi_only_asked());
        assert_eq!(host.current(SettingId::PathTracing), Some(value::PT_FULL));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn full_rate_distant_shadows_are_kept_across_restarts_and_yield_to_their_variable() {
    kept_across_restarts(KeptSwitch {
        name: "full_rate_distant_shadows_are_kept_across_restarts_and_yield_to_their_variable",
        id: SettingId::RtDistantFull,
        key: "rt_distant_full",
        var: "LARP_RT_DISTANT_FULL",
        takes: Takes::Now,
        hook: crate::rt_distant::hooked,
        asked: crate::rt_distant::is_full,
    });
}

fn kept_across_restarts(switch: KeptSwitch) {
    use super::super::lmb_config::{self, LmbDocument};
    use larp_ingame_ui::OverlayHost;
    const CHILD: &str = "LARP_TEST_KEPT_SWITCH";
    let KeptSwitch { name, id, key, var, takes, hook, asked } = switch;
    if alone(name, CHILD, &[(CHILD, "saved")]) {
        for forced in ["1", "0"] {
            alone(name, CHILD, &[(CHILD, "forced"), (var, forced)]);
        }
        return;
    }
    let dir = scratch(&format!("{key}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("lmb.toml");
    let forced = std::env::var(var).ok();
    if let Some(forced) = &forced {
        std::fs::write(&path, format!("[graphics]\n{key} = {}\n", forced == "0")).unwrap();
        super::super::record_override(var);
    } else {
        std::fs::write(&path, "[graphics]\nupscaler = 'fsr'\n").unwrap();
    }
    lmb_config::set_active_path(Some(path.clone()));
    super::super::load(dir.join("settings.ini"));
    let mut host = super::OverlaySettings;
    let locked = |id| super::state().as_ref().and_then(|s| super::lock_reason(s, id));
    let startup = |inherited: bool| {
        lmb_config::build_startup_plan(&LmbDocument::load_file(&path).unwrap(), false)
            .resolve(|name| inherited && name == var)
            .into_iter()
            .filter(|change| matches!(change, lmb_config::StartupEnv::Menu(name, value) if *name == var && value == "1"))
            .count()
    };

    if let Some(forced) = forced {
        hook();
        assert_eq!(startup(true), 0, "the variable wins over the saved choice");
        assert_eq!(startup(false), usize::from(forced == "0"));
        let shown = if forced == "1" { value::ON } else { value::OFF };
        assert_eq!(host.current(id), Some(shown), "the row shows what runs, not what is saved");
        assert!(locked(id).is_some());
        assert_eq!(host.apply_live_setting(id, value::ON - shown, takes), Err(HostError::Rejected));
        assert_eq!(asked(), forced == "1");
        return;
    }

    assert_eq!(locked(id), Some(super::LockReason::Unavailable), "no hooks, no choice");
    assert_eq!(host.apply_live_setting(id, value::ON, takes), Err(HostError::Rejected));
    hook();
    assert_eq!((locked(id), host.current(id), startup(false)), (None, Some(value::OFF), 0));

    let others = |host: &super::OverlaySettings| {
        SettingId::ALL.into_iter().filter(|other| *other != id).map(|other| host.current(other)).collect::<Vec<_>>()
    };
    let before = others(&host);
    for (v, saved, vars) in [(value::ON, true, 1), (value::OFF, false, 0), (value::ON, true, 1)] {
        assert_eq!(host.apply_live_setting(id, v, takes), Ok(takes));
        host.persist_setting(id, v).unwrap();
        lmb_config::flush_lmb_writes_sync().unwrap();
        assert_eq!(host.current(id), Some(v));
        assert_eq!(asked(), saved);
        assert_eq!(host.held_reason(id), None, "the frame reset is still to come");
        let doc = LmbDocument::load_file(&path).unwrap().canonical_doc();
        assert_eq!(doc.get("graphics", key), Some(&larp_settings_core::toml::LmbValue::Bool(saved)));
        assert_eq!(startup(false), vars, "the next start asks for it again");
    }
    assert_eq!(others(&host), before, "path tracing and its prerequisites are left alone");
    let _ = std::fs::remove_dir_all(&dir);
}

fn rows(s: &State) -> Vec<(SettingId, Option<u16>)> {
    SettingId::ALL
        .into_iter()
        .filter(|&id| id != SettingId::GraphicsPreset && !matches!(link(id), Link::Start { .. }))
        .map(|id| (id, super::shown(s, id)))
        .collect()
}

fn raw_holds() -> std::collections::BTreeMap<usize, f64> {
    use larp_settings_core::registry::{RAW_BLOCK_REGISTRY, When};
    RAW_BLOCK_REGISTRY
        .iter()
        .filter(|raw| raw.when != When::Restart && raw.key != "manual_mip_bias")
        .filter_map(|raw| super::super::raw_overrides(|held| held.stamp(raw.offset)).map(|v| (raw.offset, v)))
        .collect()
}

#[test]
fn a_graphics_preset_moves_every_row_it_decides_live_from_f10_and_from_the_inbox() {
    use super::super::{inbox, lmb_config};
    use larp_ingame_ui::OverlayHost;
    use larp_settings_core::presets::BUILTIN_PRESETS;
    use larp_settings_core::registry::{BlockKind, RAW_BLOCK_REGISTRY, When};

    if alone(
        "a_graphics_preset_moves_every_row_it_decides_live_from_f10_and_from_the_inbox",
        "LARP_TEST_PRESET_LIVE",
        &[],
    ) {
        return;
    }
    const OMITTED: [Option<u16>; 5] = [Some(value::PT_OFF), Some(0), Some(0), Some(0), Some(3)];
    path_tracing_built_in();
    let mut boots = [None, None];
    for (route, seen) in ["f10", "inbox"].into_iter().zip(&mut boots) {
        let dir = scratch(&format!("preset-{route}"));
        let path = dir.join("lmb.toml");
        std::fs::write(&path, "[display]\nframe_rate = 90\n[graphics]\nupscaler = 'fsr'\nupscaler_mode = 'perf'\ndlss_preset = 'k'\n").unwrap();
        lmb_config::set_active_path(Some(path.clone()));
        super::super::restamp(&[]);
        super::super::load(dir.join("settings.ini"));
        let mut host = super::OverlaySettings;
        let mut trail = Vec::new();
        for (i, preset) in BUILTIN_PRESETS.iter().enumerate() {
            let own = [
                (SettingId::PathTracing, value::PT_LITE),
                (SettingId::RawImposterQuality, 1),
                (SettingId::RawGrassLod, 2),
                (SettingId::LodScale, 1),
                (SettingId::MotionBlurLimit, 0),
            ];
            for (id, v) in own {
                host.apply_live_setting(id, v, Takes::Reset).unwrap_or_else(|e| panic!("{id:?}: {e:?}"));
                host.persist_setting(id, v).unwrap();
            }
            assert_eq!(own.map(|(id, _)| (id, host.current(id))), own.map(|(id, v)| (id, Some(v))));
            lmb_config::flush_lmb_writes_sync().unwrap();
            let choice = u16::try_from(i + 1).unwrap();
            if route == "f10" {
                host.apply_live_setting(SettingId::GraphicsPreset, choice, Takes::Reset).unwrap();
            } else {
                let batch = inbox::parse_batch(&format!("@persist = true\npreset = {}\n", preset.name));
                let (results, expect) = inbox::apply_batch(&batch, super::super::state().as_mut());
                assert_eq!(results[0].error, None, "{}", preset.name);
                assert!(expect.any_reset, "{}", preset.name);
            }
            let live = rows(super::super::state().as_ref().unwrap());
            assert_eq!(host.current(SettingId::PathTracing), Some(value::PT_OFF), "{}", preset.name);
            let held = raw_holds();
            let wants: std::collections::BTreeMap<usize, f64> = RAW_BLOCK_REGISTRY
                .iter()
                .filter(|raw| raw.when != When::Restart && raw.key != "manual_mip_bias")
                .filter_map(|raw| {
                    let text = preset.settings.get("raw_block", raw.key)?.scalar_text()?;
                    if raw.kind == BlockKind::Bool {
                        let on = lmb_config::parse_tolerant_bool(&text)?;
                        return Some((raw.offset, f64::from(u8::from(on))));
                    }
                    raw.choices.iter().find(|c| c.text.eq_ignore_ascii_case(&text)).map(|c| (raw.offset, c.value))
                })
                .collect();
            assert_eq!(held, wants, "{}: raw rows held after {route}", preset.name);
            if route == "f10" {
                host.persist_setting(SettingId::GraphicsPreset, choice).unwrap();
            }
            lmb_config::flush_lmb_writes_sync().unwrap();
            super::super::load(dir.join("settings.ini"));
            let booted = rows(super::super::state().as_ref().unwrap());
            assert_eq!(own.map(|(id, _)| super::shown(super::super::state().as_ref().unwrap(), id)), OMITTED, "{}", preset.name);
            let has_a_choice = |id: SettingId| {
                id.canon().is_none_or(|canon| {
                    preset.settings.get(canon.section, canon.key).is_none_or(|value| super::token_index(canon, value).is_some())
                })
            };
            let moved: Vec<_> =
                live.iter().zip(&booted).filter(|(live, booted)| live != booted && has_a_choice(live.0)).collect();
            assert!(moved.is_empty(), "{}: {route} does not run what the next start would: {moved:?}", preset.name);
            trail.push(booted);
        }
        *seen = Some(trail);
    }
    assert_eq!(boots[0], boots[1]);
    lmb_config::set_active_path(None);
}

#[test]
fn a_preset_that_cannot_be_applied_leaves_every_row_as_it_was() {
    use super::super::lmb_config;
    use larp_settings_core::presets::Preset;
    use larp_settings_core::toml::LmbDoc;

    if alone("a_preset_that_cannot_be_applied_leaves_every_row_as_it_was", "LARP_TEST_PRESET_REFUSED", &[]) {
        return;
    }
    let dir = scratch("preset-refused");
    let path = dir.join("lmb.toml");
    std::fs::write(&path, "[graphics]\nupscaler = 'fsr'\n").unwrap();
    lmb_config::set_active_path(Some(path));
    let mut s = fresh(dir.join("settings.ini"));
    let before = rows(&s);
    let preset = Preset::new(
        "traced",
        LmbDoc::parse("[graphics]\nupscaler = 'xess'\nupscaler_mode = 'balanced'\npath_tracing = 'full'\n"),
    );
    let why = super::apply_preset_live(&mut s, &preset, true).unwrap_err();
    assert!(why.contains("path tracing"), "{why}");
    assert_eq!(rows(&s), before);

    let half = Preset::new(
        "half",
        LmbDoc::parse("[graphics]\nupscaler_mode = 'balanced'\nupscaler = 'xess'\nmotion_blur_limit = 5\n"),
    );
    super::apply_preset_live(&mut s, &half, true).unwrap_err();
    assert_eq!(rows(&s), before);
    lmb_config::set_active_path(None);
}

#[test]
fn every_running_bvh_tier_is_named_like_its_setting() {
    let options = SettingId::RawBvhQuality.spec().options;
    let named: Vec<_> = (0..5).map(|tier| bvh_tier_label(tier).unwrap()).collect();
    for (tier, (name, option)) in named.iter().zip(&options[1..]).enumerate() {
        let option = option.split(" (").next().unwrap();
        assert_eq!(*name, format!("Running: {option} (Tier {tier})"));
    }
    assert_eq!((options.len(), bvh_tier_label(5)), (6, None));
}
