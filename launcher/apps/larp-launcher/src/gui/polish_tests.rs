use super::*;
use larp_ui::primitives::{Kind as QuadKind, QuadInstance};

const SIZES: [(u32, u32); 2] = [(1280, 800), (1024, 680)];
const PAGE_SOURCES: [(&str, &str); 5] = [
    ("paint.rs", include_str!("paint.rs")),
    ("feedback.rs", include_str!("feedback.rs")),
    ("mods_view.rs", include_str!("mods_view.rs")),
    ("achievements_view.rs", include_str!("achievements_view.rs")),
    ("native_setup_view.rs", include_str!("native_setup_view.rs")),
];

fn paint(a: &mut AppState, (w, h): (u32, u32)) -> Result<()> {
    a.paint(OutputSpec::new(w, h, 1))?;
    a.soft_publish();
    Ok(())
}

fn hit_center(a: &AppState, id: u32) -> Result<(f32, f32)> {
    let hit = a
        .hits
        .iter()
        .find(|hit| hit.node == id)
        .with_context(|| format!("Missing hit {id} on {:?}", a.page))?;
    Ok((
        hit.rect.x + hit.rect.w * 0.5,
        hit.rect.y + hit.rect.h * 0.5,
    ))
}

fn hover(a: &mut AppState, id: u32) -> Result<()> {
    let (x, y) = hit_center(a, id)?;
    a.input(Input::Move(x + 1., y))?;
    a.input(Input::Move(x, y))?;
    frame(a)
}

fn quads_over(a: &AppState, area: Rect) -> Vec<QuadInstance> {
    a.packet
        .quads()
        .iter()
        .filter(|quad| {
            let [x0, y0, x1, y1] = quad.rect;
            x0 < area.right() && x1 > area.x && y0 < area.bottom() && y1 > area.y
        })
        .copied()
        .collect()
}

fn full_rect(a: &AppState, id: u32) -> Rect {
    a.hits
        .iter()
        .filter(|hit| hit.node == id)
        .map(|hit| hit.rect)
        .max_by(|a, b| (a.w * a.h).total_cmp(&(b.w * b.h)))
        .unwrap()
}

fn read_only(a: &mut AppState) {
    a.release = None;
}

#[test]
fn pages_take_colours_and_type_from_the_design_tokens() {
    for (file, source) in PAGE_SOURCES {
        let code = source.split("#[cfg(test)]\nmod tests").next().unwrap();
        for raw in ["Rgba::hex(", "Rgba::rgb", "TypeToken {"] {
            assert!(!code.contains(raw), "{file} uses {raw} instead of a token");
        }
    }
}

#[test]
fn type_scale_is_distinct_and_readable_at_the_smallest_window() {
    use design::font::*;
    let scale = [CAPTION, LABEL, BODY, HEADING, TITLE, DISPLAY];
    assert!(scale.windows(2).all(|pair| pair[1].size - pair[0].size >= 1.5));
    assert!(scale.iter().all(|token| token.line >= token.size * 1.2));
    assert!(CAPTION.size >= 14.5);
    for token in [CAPTION_REG, LABEL_REG, BODY_REG] {
        assert!(!token.semibold && token.size >= CAPTION.size);
    }
}

#[test]
fn unavailable_controls_ignore_hover_and_available_ones_react() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let cases = [
        (Page::Graphics, row_id("upscaler")),
        (Page::Shader, CACHE_PICK),
        (Page::Display, row_id("frame_rate")),
        (Page::Tools, DESKTOP),
        (Page::Tools, HEAP),
        (Page::Saves, SAVE_BACKUP),
        (Page::Mods, MOD_CLEAN_LAUNCH),
        (Page::Achievements, ACH_SET_SOUND),
        (Page::Achievements, ACH_SET_TOASTS),
    ];
    for locked in [false, true] {
        if locked {
            read_only(&mut a);
        }
        for (page, id) in cases {
            a.goto(page);
            a.input(Input::Move(3., 3.))?;
            frame(&mut a)?;
            assert_eq!(a.available(id), !locked, "{id} on {page:?}");
            let area = full_rect(&a, id);
            let idle = quads_over(&a, area);
            hover(&mut a, id)?;
            let hovered = quads_over(&a, area);
            let same = format!("{idle:?}") == format!("{hovered:?}");
            assert_eq!(same, locked, "{id} on {page:?} with locked {locked}");
        }
    }
    Ok(())
}

#[test]
fn locked_controls_never_use_the_active_colours() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.save_now("Sound on", |c| {
        c.achievements.sound = true;
        c.achievements.enabled = true;
        Ok(())
    })?;
    let cyan = |a: &AppState, id| {
        let r = full_rect(a, id);
        let image = a.software();
        (r.y as u32..r.bottom() as u32)
            .flat_map(|y| (r.x as u32..r.right() as u32).map(move |x| (x, y)))
            .filter(|(x, y)| {
                let i = ((y * image.width + x) * 4) as usize;
                let [red, green, blue] = [0, 1, 2].map(|c| image.rgba[i + c]);
                red < 150 && green > 200 && blue > 200
            })
            .count()
    };
    let toggle = ACH_SET_SOUND;
    for (locked, lit) in [(false, true), (true, false)] {
        if locked {
            read_only(&mut a);
        }
        a.goto(Page::Achievements);
        frame(&mut a)?;
        assert_eq!(cyan(&a, toggle) > 50, lit, "toggle with locked {locked}");
        a.goto(Page::Display);
        show(&mut a, "frame_rate")?;
        a.focus = 0;
        frame(&mut a)?;
        let slider = row_id("frame_rate");
        assert_eq!(parts(&a, slider).contains(&Part::SliderTrack), lit);
    }
    Ok(())
}

#[test]
fn quality_card_summaries_are_never_shortened() {
    let mut packet = FramePacket::with_capacity();
    packet.reset(OutputSpec::new(1280, 800, 1), 1);
    let mut text = TextSystem::new();
    let mut p = Painter::new(&mut packet, &mut text);
    let count = BUILTIN_PRESETS.len() as f32;
    let width = ((1186. - 10. * (count - 1.)) / count).floor() - 26.;
    for preset in BUILTIN_PRESETS.iter() {
        let summary = paint::preset_summary(preset);
        assert_eq!(
            paint::fit(&mut p, &summary, width, design::font::CAPTION),
            summary
        );
    }
}

#[test]
fn shift_tab_walks_back_through_what_tab_visited() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Tools);
    frame(&mut a)?;
    let mut visited = vec![a.focus];
    for _ in 0..6 {
        a.input(Input::Key(KEY_TAB))?;
        frame(&mut a)?;
        visited.push(a.focus);
    }
    let mut unique = visited.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), visited.len());
    for expected in visited.iter().rev().skip(1) {
        a.input(Input::BackTab)?;
        frame(&mut a)?;
        assert_eq!(a.focus, *expected);
    }
    Ok(())
}

#[test]
fn tab_leaves_the_search_box_and_keeps_a_typed_value() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Graphics);
    a.input(Input::Search)?;
    frame(&mut a)?;
    assert!(a.search_focused);
    a.input(Input::Key(KEY_TAB))?;
    assert!(!a.search_focused && a.focus != SETTINGS_SEARCH);

    let row = ROWS
        .iter()
        .position(|row| matches!(row.kind, Kind::Text))
        .context("No text setting")?;
    a.typing = Some((row, "0".into()));
    a.input(Input::Key(KEY_TAB))?;
    assert!(a.typing.is_none() || !ROWS[row].accepts("0"));
    Ok(())
}

#[test]
fn page_keys_move_through_settings_and_snapshots() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    a.goto(Page::Graphics);
    frame(&mut a)?;
    let ids = a.list_ids();
    assert!(ids.len() > LIST_PAGE * 2);
    let press = |a: &mut AppState, key, expected: u32| -> Result<()> {
        a.input(Input::Key(key))?;
        frame(a)?;
        assert_eq!(a.focus, expected);
        let (_, y) = hit_center(a, expected)?;
        assert!((paint::LIST_TOP..paint::LIST_BOTTOM).contains(&y), "{expected} hidden");
        Ok(())
    };
    press(&mut a, KEY_END, ids[ids.len() - 1])?;
    press(&mut a, KEY_HOME, ids[0])?;
    press(&mut a, KEY_PAGE_DOWN, ids[LIST_PAGE])?;
    press(&mut a, KEY_PAGE_UP, ids[0])?;

    a.goto(Page::Snapshots);
    a.snapshots = (0..PAGE_SIZE * 2 + 1)
        .map(|n| store::SnapshotInfo {
            id: n.to_string(),
            timestamp_utc: None,
            display_time: "Today".into(),
            summary: "Changed".into(),
            pinned: false,
        })
        .collect();
    frame(&mut a)?;
    for (key, offset) in [
        (KEY_PAGE_DOWN, PAGE_SIZE),
        (KEY_END, PAGE_SIZE * 2),
        (KEY_PAGE_DOWN, PAGE_SIZE * 2),
        (KEY_PAGE_UP, PAGE_SIZE),
        (KEY_HOME, 0),
    ] {
        a.input(Input::Key(key))?;
        assert_eq!(a.offset, offset);
    }
    Ok(())
}

#[test]
fn the_pointer_shape_follows_what_is_under_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Graphics);
    frame(&mut a)?;
    let over = |a: &mut AppState, id| -> Result<Cursor> {
        hover(a, id)?;
        Ok(a.cursor())
    };
    assert_eq!(over(&mut a, SETTINGS_SEARCH)?, Cursor::Text);
    assert_eq!(over(&mut a, PRESET_EXPORT)?, Cursor::Hand);
    assert_eq!(over(&mut a, PRESET_IMPORT)?, Cursor::Hand);
    a.input(Input::Move(3., 400.))?;
    assert_eq!(a.cursor(), Cursor::Arrow);
    read_only(&mut a);
    frame(&mut a)?;
    assert_eq!(over(&mut a, PRESET_IMPORT)?, Cursor::Arrow);
    assert_eq!(over(&mut a, row_id("upscaler"))?, Cursor::Arrow);
    a.clear_pointer(true);
    assert_eq!(a.cursor(), Cursor::Arrow);
    Ok(())
}

#[test]
fn every_one_of_250_mods_can_be_reached_toggled_and_deleted() -> Result<()> {
    const COUNT: usize = 250;
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let scripts = d.path().join("bin/scripts");
    fs::create_dir_all(&scripts)?;
    for n in 0..COUNT {
        fs::write(scripts.join(format!("mod{n:03}.luau")), b"return 1\n")?;
    }
    for size in SIZES {
        a.goto(Page::Mods);
        assert_eq!(a.mod_inv.mods.len(), COUNT);
        paint(&mut a, size)?;
        a.input(Input::Key(KEY_HOME))?;
        let mut reached = std::collections::BTreeSet::new();
        for step in 0..COUNT {
            paint(&mut a, size)?;
            assert_eq!((a.mod_index(a.focus), a.mod_selected), (Some(step), step));
            for slot in 0..4 {
                let id = a.focus + slot;
                let (x, y) = hit_center(&a, id)?;
                let under = a.hits.test(x, y, a.displayed, a.mask).context("covered")?;
                assert_eq!(under.node, id);
                assert!(reached.insert(id));
            }
            a.input(Input::Key(40))?;
        }
        assert_eq!(reached.len(), COUNT * 4);
        let fixed: Vec<u32> = a
            .hits
            .iter()
            .map(|hit| hit.node)
            .filter(|id| !reached.contains(id))
            .collect();
        assert!(fixed.iter().all(|id| *id < MOD_ITEM_BASE));
    }

    a.goto(Page::Mods);
    frame(&mut a)?;
    a.input(Input::Key(KEY_END))?;
    frame(&mut a)?;
    let last = a.focus;
    assert_eq!(a.mod_index(last), Some(COUNT - 1));
    let entry = a.mod_inv.mods[COUNT - 1].clone();
    assert!(entry.enabled);
    click(&mut a, last + 1)?;
    let toggled = a.mod_inv.mods.iter().find(|m| m.name == entry.name);
    assert!(toggled.is_some_and(|m| !m.enabled));
    assert_eq!(a.mod_inv.mods.iter().filter(|m| !m.enabled).count(), 1);

    let target = a.mod_inv.mods[COUNT - 1].clone();
    a.input(Input::Key(KEY_END))?;
    frame(&mut a)?;
    let last = a.mod_hit(&target.id).context("Missing mod")?;
    confirm_click(&mut a, last + 3)?;
    assert_eq!(a.mod_inv.mods.len(), COUNT - 1);
    assert!(!target.path.exists());
    Ok(())
}

#[test]
fn locked_settings_say_why_and_open_native_setup() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut a = fixture.open()?;
    assert!(!a.live());
    for page in [Page::Graphics, Page::PreLaunch, Page::Tools, Page::Saves] {
        for size in SIZES {
            a.goto(page);
            paint(&mut a, size)?;
            let locked: Vec<_> = a
                .notices()
                .into_iter()
                .filter(|notice| notice.text.contains("locked"))
                .collect();
            assert_eq!(locked.len(), 1, "{page:?}");
            hit_center(&a, OPEN_NATIVE_SETUP)?;
        }
    }
    a.goto(Page::NativeSetup);
    assert!(a.notices().is_empty());
    a.goto(Page::Graphics);
    frame(&mut a)?;
    click(&mut a, OPEN_NATIVE_SETUP)?;
    assert_eq!(a.page, Page::NativeSetup);

    let ready = fixture.set_up()?;
    assert!(ready.live());
    assert!(ready.notices().is_empty());
    Ok(())
}

#[test]
fn required_texture_setup_always_draws_a_progress_bar() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let mut ready = native_setup_ready_state(d.path());
    ready.core_ready = true;
    let bar = Rect::new(60., 570., 636., 20.);
    let has_bar = |a: &AppState| {
        a.packet.quads().iter().any(|quad| {
            let [x0, y0, x1, _] = quad.rect;
            quad.kind() != QuadKind::Glyph && x0 >= bar.x && x1 - x0 > 500. && y0 >= bar.y && y0 <= bar.bottom()
        })
    };
    let baking = SetupStageStatus::Running {
        done: 4,
        total: 57,
        detail: String::new(),
    };
    let mut paused = ready.clone();
    paused.texture_packs_done = 9;
    let mut running = ready.clone();
    running.running = true;
    running.set_stage_status(SetupStageKind::BakeTexturePacks, baking);
    let mut finished = ready.clone();
    finished.textures_finished = true;
    finished.ready_to_play = true;
    for (name, state) in [
        ("not started", ready),
        ("paused", paused),
        ("running", running),
        ("finished", finished),
    ] {
        a.open_native_setup(state);
        frame(&mut a)?;
        assert!(has_bar(&a), "{name}");
    }
    Ok(())
}

#[test]
fn stopping_a_bake_uses_stage_specific_copy() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    for (ready, textures, toast, elapsed) in [
        (false, true, "Pausing texture bake…", "Pausing…"),
        (true, false, "Stopping shader pre-bake…", "Stopping…"),
        (false, false, "Canceling setup…", "Canceling…"),
    ] {
        let mut state = native_setup_ready_state(d.path());
        state.ready_to_play = ready;
        state.running = true;
        state.baking_textures = textures;
        a.open_native_setup(state);
        frame(&mut a)?;
        click(&mut a, native_setup_view::NATIVE_SETUP_CANCEL)?;
        assert_eq!(a.message, toast);
        assert_eq!(a.native_setup().elapsed_text(), elapsed);
    }
    Ok(())
}

#[test]
fn launch_errors_open_the_page_that_fixes_them() -> Result<()> {
    use launch::LaunchBlocked::*;
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    for (error, page) in [
        (anyhow::Error::new(Conflicts(vec!["fg".into()])), Page::Graphics),
        (anyhow::Error::new(RefreshUnknown), Page::Display),
        (anyhow::Error::new(DisplayRate).context("Cannot start"), Page::Display),
        (anyhow::anyhow!("a mod conflict in display rate"), Page::Home),
    ] {
        a.goto(Page::Home);
        a.show_page_to_fix(&error);
        assert_eq!(a.page, page, "{error:#}");
    }
    Ok(())
}

fn luminance(color: Rgba) -> f64 {
    color.with_alpha(255).relative_luminance()
}

fn contrast(ink: f64, ground: f64) -> f64 {
    (ink.max(ground) + 0.05) / (ink.min(ground) + 0.05)
}

#[test]
fn text_stays_readable_on_every_surface_and_tag() {
    use design::*;
    let surfaces = [
        BASE, PANEL, RAISED, HOVER, SELECTED, INFO, CAUTION, ALERT,
    ];
    for ground in [BASE, PANEL] {
        assert!(contrast(luminance(MUTED), luminance(ground)) >= 5.4);
    }
    for ink in [WHITE, SUB, CYAN, GREEN, PINK, AMBER] {
        for ground in surfaces {
            let ratio = contrast(luminance(ink), luminance(ground));
            assert!(ratio >= 4.5, "{ink:?} on {ground:?} is {ratio:.2}");
        }
    }
    for ground in [CYAN, GRAD[0], GRAD[1], GRAD[2]] {
        assert!(contrast(luminance(DARK), luminance(ground)) >= 4.5);
    }
    for ink in [SUB, CYAN, PINK, AMBER, BRONZE, SILVER, GOLD] {
        let fill = f64::from(paint::TAG_FILL);
        let ground = luminance(ink) * fill + luminance(PANEL) * (1. - fill);
        let ratio = contrast(luminance(ink), ground);
        assert!(ratio >= 4.5, "{ink:?} tag is {ratio:.2}");
    }
}

#[test]
fn every_control_keeps_to_the_page_margins_and_a_usable_size() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    a.update = Some(updater::ReleaseInfo {
        tag: "v0.9.0".into(),
        version: "0.9.0".into(),
        notes: String::new(),
        prerelease: false,
        html_url: None,
        asset_name: Some("r.zip".into()),
        asset_url: Some("https://example.test/r.zip".into()),
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: Some("x".into()),
        total_bytes: None,
        source: None,
    });
    a.open_native_setup(native_setup_ready_state(d.path()));
    let mut pages = PAGES.to_vec();
    pages.extend([
        Page::NativeSetup,
        Page::Shader,
        Page::Saves,
        Page::Snapshots,
        Page::Achievements,
        Page::Setup(1),
        Page::Setup(2),
        Page::Setup(3),
    ]);
    for page in pages {
        a.goto(page);
        a.until = 0.;
        frame(&mut a)?;
        let (left, right) = if matches!(page, Page::Setup(_)) {
            (96., 1184.)
        } else {
            (48., 1232.)
        };
        for hit in a.hits.iter() {
            let r = hit.rect;
            assert!(
                r.x >= left - 0.5 && r.right() <= right + 0.5,
                "{page:?} control {} spans {}..{}",
                hit.node,
                r.x,
                r.right()
            );
            if hit.part == Part::Button {
                assert!(r.w >= 24. && r.h >= 24., "{page:?} control {}", hit.node);
            }
        }
    }
    Ok(())
}

#[test]
fn one_notice_shortens_settings_lists_without_shrinking_them() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    for page in [Page::Graphics, Page::Display, Page::Experimental, Page::PreLaunch] {
        a.save_error = None;
        a.goto(page);
        a.until = 0.;
        frame(&mut a)?;
        let before = full_rect(&a, SETTINGS_SEARCH);
        a.save_error = Some("Could not save".into());
        frame(&mut a)?;
        let after = full_rect(&a, SETTINGS_SEARCH);
        assert_eq!((after.x, after.w, after.h), (before.x, before.w, before.h));
        assert!(after.y > before.y);

        a.input(Input::Key(KEY_END))?;
        frame(&mut a)?;
        let last = full_rect(&a, a.focus);
        assert!(last.bottom() <= paint::LIST_BOTTOM + 0.5, "{page:?}");
    }
    Ok(())
}

#[test]
fn setup_offers_the_source_picker_as_its_main_action() -> Result<()> {
    use native_setup_view::*;
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let mut state = native_setup_ready_state(d.path());
    state.source_status = SourceFolderStatus::Unselected;
    a.open_native_setup(state);
    frame(&mut a)?;
    assert_eq!(click(&mut a, NATIVE_SETUP_CHOOSE_SOURCE)?, Action::Pick);

    a.open_native_setup(native_setup_ready_state(d.path()));
    frame(&mut a)?;
    assert!(parts(&a, NATIVE_SETUP_CHOOSE_SOURCE).is_empty());
    assert!(!parts(&a, NATIVE_SETUP_START).is_empty());
    Ok(())
}

#[test]
fn stacked_notices_and_toasts_leave_the_list_on_its_grid() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let scripts = d.path().join("bin/scripts");
    fs::create_dir_all(&scripts)?;
    for n in 0..10 {
        fs::write(scripts.join(format!("example{n}.luau")), b"return 1")?;
    }
    a.show_advanced = true;
    for size in SIZES {
        for page in PAGES
            .into_iter()
            .filter(|page| page.list() || *page == Page::Mods)
        {
            a.goto(page);
            a.save_error = None;
            a.external = false;
            a.until = 0.;
            paint(&mut a, size)?;
            let control = if page == Page::Mods {
                MOD_ADD
            } else {
                SETTINGS_SEARCH
            };
            let before = full_rect(&a, control);
            a.save_error = Some("Could not save".into());
            a.external = true;
            a.toast("Settings changed".into(), None);
            a.until = f64::MAX;
            paint(&mut a, size)?;
            let after = full_rect(&a, control);
            assert_eq!((before.x, before.w, before.h), (after.x, after.w, after.h));
            assert!(after.y > before.y);
            let toast = full_rect(&a, TOAST);
            let rows: Vec<_> = a
                .hits
                .iter()
                .filter(|hit| {
                    (ROW..TITLE).contains(&hit.node)
                        || (MOD_ITEM_BASE..MOD_ITEM_END).contains(&hit.node)
                })
                .collect();
            assert!(!rows.is_empty(), "{page:?}");
            for hit in rows {
                assert!(hit.clip.bottom() + 15. <= toast.y, "{page:?} at {size:?}");
            }
            if page == Page::Mods {
                assert!(full_rect(&a, MOD_DIR_ROOT).bottom() + 15. <= toast.y);
            }
        }
    }
    Ok(())
}

#[test]
fn setup_utilities_and_bake_controls_keep_their_positions() -> Result<()> {
    use native_setup_view::*;
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let mut pending = native_setup_ready_state(d.path());
    pending.core_ready = true;
    let mut ready = pending.clone();
    ready.ready_to_play = true;
    ready.textures_finished = true;
    for size in SIZES {
        a.open_native_setup(ready.clone());
        paint(&mut a, size)?;
        let utilities = |a: &AppState| [LOGS, REPORT, UPDATE_CHECK].map(|id| full_rect(a, id));
        let original = utilities(&a);
        assert!(parts(&a, NATIVE_SETUP_BAKE).is_empty());
        let play = full_rect(&a, NATIVE_SETUP_PLAY);
        assert!(play.w > full_rect(&a, NATIVE_SETUP_SETTINGS).w);

        a.open_native_setup(pending.clone());
        paint(&mut a, size)?;
        assert_eq!(utilities(&a), original);
        assert!(parts(&a, NATIVE_SETUP_PLAY).is_empty());
        let bake = full_rect(&a, NATIVE_SETUP_BAKE);
        assert_eq!(bake.right(), play.right());

        let mut baking = pending.clone();
        baking.running = true;
        baking.baking_textures = true;
        a.open_native_setup(baking);
        paint(&mut a, size)?;
        assert_eq!(utilities(&a), original);
        assert_eq!(full_rect(&a, NATIVE_SETUP_CANCEL).right(), bake.right());
        assert!(parts(&a, NATIVE_SETUP_PLAY).is_empty());
        let mut error = native_setup_ready_state(d.path());
        error.last_error = Some("Could not read the source".into());
        a.open_native_setup(error);
        paint(&mut a, size)?;
        assert_eq!(utilities(&a), original);
        hit_center(&a, NATIVE_SETUP_COPY_ERROR)?;
    }
    Ok(())
}

#[test]
fn releasing_outside_a_button_clears_press_without_activation() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let id = NAV + 1;
    let (x, y) = hit_center(&a, id)?;
    let hit = full_rect(&a, id);
    a.input(Input::Down(x, y))?;
    frame(&mut a)?;
    assert_eq!(full_rect(&a, id), hit);
    assert_eq!(a.down, Some((id, Part::Button)));
    a.input(Input::Up(2., 2.))?;
    assert_eq!(a.down, None);
    assert_eq!(a.page, Page::Home);
    Ok(())
}
