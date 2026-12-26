use super::*;
use larp_ui::primitives::{Kind as QuadKind, QuadInstance};
use paint::tab_rects;

const SIZES: [(u32, u32); 2] = [(1280, 800), (1024, 680)];
const BROKEN: &[u8] = b"[graphics\nvignette = = nope\n";
const HEADER_PAGES: [Page; 14] = [
    Page::Home,
    Page::Graphics,
    Page::Display,
    Page::Controls,
    Page::Overlay,
    Page::Experimental,
    Page::PreLaunch,
    Page::Mods,
    Page::Tools,
    Page::Achievements,
    Page::Shader,
    Page::Saves,
    Page::Snapshots,
    Page::Crash,
];

struct Layout {
    scale: f32,
    top: f32,
}

impl Layout {
    fn paint(a: &mut AppState, (w, h): (u32, u32)) -> Result<Self> {
        a.paint(OutputSpec::new(w, h, 1))?;
        a.soft_publish();
        let scale = (w as f32 / 1280.).min(h as f32 / 800.);
        Ok(Self {
            scale,
            top: (h as f32 / scale - 800.) / 2.,
        })
    }

    fn y(&self, y: f32) -> f32 {
        (self.top + y) * self.scale
    }
}

pub(super) fn all_pages() -> impl Iterator<Item = Page> {
    HEADER_PAGES
        .into_iter()
        .chain([1, 2, 3].map(Page::Setup))
        .chain([Page::NativeSetup])
}

fn overlap(a: Rect, b: Rect) -> bool {
    let w = a.right().min(b.right()) - a.x.max(b.x);
    let h = a.bottom().min(b.bottom()) - a.y.max(b.y);
    w > 0.5 && h > 0.5
}

fn visible(a: &AppState, quad: &QuadInstance) -> Rect {
    let [x0, y0, x1, y1] = quad.rect;
    let [left, top, right, bottom] = a.packet.clips()[quad.clip as usize];
    let (x, y) = (x0.max(left), y0.max(top));
    Rect::new(x, y, x1.min(right) - x, y1.min(bottom) - y)
}

fn glyphs(a: &AppState, area: Rect) -> Vec<Rect> {
    a.packet
        .quads()
        .iter()
        .filter(|quad| quad.kind() == QuadKind::Glyph)
        .map(|quad| visible(a, quad))
        .filter(|rect| overlap(*rect, area))
        .collect()
}

fn letters(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace()).count()
}

fn hit_rect(a: &AppState, id: u32) -> Result<Rect> {
    a.hits
        .iter()
        .find(|hit| hit.node == id)
        .map(|hit| hit.rect)
        .with_context(|| format!("Missing hit {id} on {:?}", a.page))
}

fn release(tag: &str) -> updater::ReleaseInfo {
    updater::ReleaseInfo {
        tag: tag.into(),
        version: tag.trim_start_matches('v').into(),
        notes: "- Faster startup".into(),
        prerelease: false,
        html_url: None,
        asset_name: Some("release.zip".into()),
        asset_url: Some("https://example.test/release.zip".into()),
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: Some("https://example.test/SHA256SUMS.txt".into()),
        total_bytes: None,
        source: None,
    }
}

fn crowded(dir: &Path) -> Result<AppState> {
    let mut a = app(dir)?;
    a.refresh_display(discover::Hardware {
        gpu: Some("NVIDIA GeForce RTX 3080".into()),
        vendor: Some(0x10de),
        gpu_arch: Some("ampere".into()),
        ..Default::default()
    })?;
    a.steam.push((dir.join("second-steam"), 7));
    a.large_pages = large_pages::LargePageStatus::FilteredAdminToken;
    a.large_pages_note = Some(LargePageNotice::Canceled);
    a.last_report = Some(dir.join("logs/report.zip"));
    a.update = Some(release("v0.9.0"));
    a.rollback = Some(updater::RollbackInfo {
        from_version: "v0.7.0".into(),
        to_version: "v0.8.0".into(),
        created_at: 0,
        paths: vec![],
        has_lmb_backup: true,
    });
    a.crash = Some(preflight::decode_crash(
        0x887A0005_u32 as i32,
        dir,
        "nvidia",
    ));
    fs::create_dir_all(dir.join("bin/scripts"))?;
    for n in 0..12 {
        fs::write(dir.join(format!("bin/scripts/mod{n}.luau")), b"return 1\n")?;
    }
    a.refresh_mods();
    Ok(a)
}

fn open_page(a: &mut AppState, page: Page) {
    a.goto(page);
    a.save_sources = (0..4)
        .map(|n| saves::SaveSource {
            path: a.root.join(format!("source{n}")),
            label: format!("Folder {n}"),
            slot_count: 1,
            total_bytes: 1,
            modified_unix: 0,
            is_zip: false,
        })
        .collect();
    a.backups = (0..4).map(|n| a.root.join(format!("backup{n}"))).collect();
    a.snapshots = (0..20)
        .map(|n| store::SnapshotInfo {
            id: n.to_string(),
            timestamp_utc: None,
            display_time: "Today".into(),
            summary: "Changed".into(),
            pinned: false,
        })
        .collect();
    a.offset = if page == Page::Snapshots {
        PAGE_SIZE
    } else {
        0
    };
}

fn show_toast(a: &mut AppState, text: &str, undo: bool) {
    a.toast(text.into(), undo.then(|| "snapshot".into()));
    a.until = f64::MAX;
}

#[test]
fn every_tab_label_is_drawn_in_full_at_both_window_sizes() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Graphics);
    for size in SIZES {
        let layout = Layout::paint(&mut a, size)?;
        let mut previous = 0.;
        for (i, title) in TABS.iter().enumerate() {
            let tab = hit_rect(&a, NAV + i as u32)?;
            let drawn = glyphs(&a, tab);
            assert_eq!(
                drawn.len(),
                letters(title),
                "{title} is clipped at {size:?}"
            );
            let inner = tab.inset(6. * layout.scale, 0.);
            assert!(
                drawn
                    .iter()
                    .all(|g| g.x >= inner.x && g.right() <= inner.right()),
                "{title} has no padding at {size:?}"
            );
            assert!(tab.x > previous && tab.right() <= size.0 as f32);
            previous = tab.right();
        }
        let brand = Rect::new(0., layout.y(18.), hit_rect(&a, NAV)?.x, 44. * layout.scale);
        assert_eq!(glyphs(&a, brand).len(), letters("LMBLAUNCHER"));
    }
    Ok(())
}

#[test]
fn tab_widths_follow_the_measured_labels() {
    let mut packet = FramePacket::with_capacity();
    packet.reset(OutputSpec::new(1280, 800, 1), 1);
    let mut text = TextSystem::new();
    let mut p = Painter::new(&mut packet, &mut text);
    let rects = tab_rects(&mut p, 0., 0.);
    let padding: Vec<f32> = TABS
        .iter()
        .zip(rects)
        .map(|(title, r)| r.w - p.measure(title, design::font::LABEL, false).ceil())
        .collect();
    assert!(padding[0] >= 18.);
    assert!(padding.iter().all(|gap| (gap - padding[0]).abs() < 0.01));
}

#[test]
fn toast_lane_never_covers_page_content() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = crowded(d.path())?;
    let long = "Settings restored from a much earlier snapshot ".repeat(6);
    for page in all_pages() {
        for size in SIZES {
            for (noticed, undo) in [(false, true), (true, false)] {
                open_page(&mut a, page);
                a.save_error = noticed.then(|| "Could not save".into());
                show_toast(&mut a, &long, undo);
                let rows: Vec<u32> = a
                    .items()
                    .iter()
                    .filter_map(|item| match item {
                        Item::Row(i) if page.list() && undo => Some(ROW + *i as u32),
                        _ => None,
                    })
                    .collect();
                a.mode = InputMode::Keyboard;
                for focus in rows.into_iter().chain([BACK]) {
                    a.focus = focus;
                    a.reveal = true;
                    let layout = Layout::paint(&mut a, size)?;
                    let toast = hit_rect(&a, TOAST)?;
                    assert!(toast.y >= layout.y(feedback::CONTENT_BOTTOM));
                    assert!(toast.bottom() <= size.1 as f32);
                    for hit in a.hits.iter().filter(|h| !matches!(h.node, TOAST | UNDO)) {
                        assert!(
                            !overlap(hit.rect, toast) || !overlap(hit.clip, toast),
                            "{} under the toast on {page:?} at {size:?}",
                            hit.node
                        );
                    }
                }
                let lane_top = Layout::paint(&mut a, size)?.y(feedback::TOAST_TOP);
                let lane = Rect::new(0., lane_top, size.0 as f32, size.1 as f32);
                show_toast(&mut a, "Saved", false);
                Layout::paint(&mut a, size)?;
                assert_eq!(glyphs(&a, lane).len(), 5, "{page:?} text in the toast lane");
            }
        }
    }
    Ok(())
}

#[test]
fn native_setup_footer_stays_clickable_under_a_toast() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut a = fixture.set_up()?;
    a.goto(Page::NativeSetup);
    for size in SIZES {
        show_toast(&mut a, "Could not finish the last step · try again", false);
        Layout::paint(&mut a, size)?;
        let toast = hit_rect(&a, TOAST)?;
        let footer: Vec<Rect> = a
            .hits
            .iter()
            .filter(|hit| hit.node != TOAST && hit.rect.bottom() > toast.y - 60.)
            .map(|hit| hit.rect)
            .collect();
        assert!(footer.len() >= 2, "footer buttons missing at {size:?}");
        assert!(footer.iter().all(|button| !overlap(*button, toast)));
    }
    Ok(())
}

#[test]
fn clicking_a_toast_only_dismisses_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    for page in all_pages() {
        a.goto(page);
        show_toast(&mut a, "Settings restored", false);
        frame(&mut a)?;
        let toast = hit_rect(&a, TOAST)?;
        let before = (a.cfg.clone(), a.page, a.focus);
        let (x, y) = (toast.x + 4., toast.y + 4.);
        a.input(Input::Move(x, y))?;
        a.input(Input::Down(x, y))?;
        assert_eq!(a.input(Input::Up(x, y))?, Action::None);
        assert!(!a.toast_visible(), "toast still open on {page:?}");
        assert!((a.cfg.clone(), a.page, a.focus) == before && !a.busy());
        frame(&mut a)?;
        assert!(parts(&a, TOAST).is_empty());
    }
    Ok(())
}

#[test]
fn a_toast_drawn_over_a_button_takes_the_click() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    show_toast(&mut a, "Settings restored", false);
    frame(&mut a)?;
    let toast = hit_rect(&a, TOAST)?;
    let mut hits = HitMap::default();
    hits.reset(a.displayed);
    hits.set_slot(SLOT_MIDDLE);
    let full = Rect::new(0., 0., 1280., 800.);
    let _ = hits.push(NAV + 8, Part::Button, toast, full);
    let beneath = hits.iter().copied().collect::<Vec<_>>();
    for hit in a.hits.iter() {
        let _ = hits.push(hit.node, hit.part, hit.rect, hit.clip);
    }
    assert_eq!(beneath.len(), 1);
    a.hits.copy_display(&hits);
    let (x, y) = (toast.x + toast.w * 0.5, toast.y + toast.h * 0.5);
    a.input(Input::Down(x, y))?;
    a.input(Input::Up(x, y))?;
    assert!(a.page == Page::Home && !a.toast_visible());
    a.input(Input::Down(x, y))?;
    a.input(Input::Up(x, y))?;
    assert_eq!(a.page, Page::Home);
    Ok(())
}

type Setter = fn(&mut AppState);

#[test]
fn notification_bar_pushes_every_page_down_without_overlap() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = crowded(d.path())?;
    let states: [(usize, Setter); 4] = [
        (1, |a| a.save_error = Some("Could not save".into())),
        (1, |a| {
            a.config_error = Some(ConfigError {
                reason: "bad value".into(),
                can_restore: true,
            })
        }),
        (2, |a| {
            a.save_error = Some("Could not save".into());
            a.external = true;
        }),
        (3, |a| {
            a.save_error = Some("Could not save".into());
            a.external = true;
            a.game_running = true;
        }),
    ];
    for page in all_pages() {
        for size in SIZES {
            open_page(&mut a, page);
            a.until = 0.;
            let layout = Layout::paint(&mut a, size)?;
            let header = if matches!(page, Page::Setup(_) | Page::NativeSetup) {
                0.
            } else {
                layout.y(feedback::HEADER_BOTTOM)
            };
            let landmarks: Vec<(u32, f32)> = [BACK, SETTINGS_SEARCH, PLAY, UPDATE_CHECK]
                .into_iter()
                .filter_map(|id| hit_rect(&a, id).ok().map(|r| (id, r.y)))
                .collect();
            for (count, set) in states {
                (a.save_error, a.config_error, a.external, a.game_running) =
                    (None, None, false, false);
                set(&mut a);
                let notices = a.notices();
                assert_eq!(notices.len(), count);
                Layout::paint(&mut a, size)?;
                let buttons: Vec<(u32, &str)> =
                    notices.iter().flat_map(|n| n.buttons.clone()).collect();
                let bar: Vec<Rect> = a
                    .packet
                    .quads()
                    .iter()
                    .filter(|quad| {
                        quad.kind() == QuadKind::Solid
                            && quad.rect[2] - quad.rect[0] > 1180. * layout.scale
                    })
                    .map(|quad| visible(&a, quad))
                    .filter(|r| r.y > header - 0.5 && (r.h - 38. * layout.scale).abs() < 2.)
                    .collect();
                assert_eq!(bar.len(), count, "{page:?} at {size:?}");
                let top = bar[0].y;
                let bottom = bar.iter().map(Rect::bottom).fold(0., f32::max);
                for hit in a.hits.iter() {
                    let clear = hit.rect.bottom() <= header + 0.5 || hit.rect.y >= bottom;
                    let own = bar.iter().any(|strip| overlap(*strip, hit.rect))
                        && buttons.iter().any(|(id, _)| *id == hit.node);
                    assert!(clear || own, "{} on {page:?} at {size:?}", hit.node);
                }
                let area = Rect::new(0., top, size.0 as f32, bottom - top);
                let expected: usize = notices.iter().map(|n| letters(&n.text)).sum::<usize>()
                    + buttons.iter().map(|(_, text)| letters(text)).sum::<usize>();
                assert_eq!(
                    glyphs(&a, area).len(),
                    expected,
                    "page text behind the notification bar on {page:?} at {size:?}"
                );
                if !a.game_running {
                    for (id, y) in &landmarks {
                        if *y >= header && *y < layout.y(400.) {
                            assert!(hit_rect(&a, *id)?.y > *y, "{id} did not move on {page:?}");
                        }
                    }
                }
            }
            (a.save_error, a.external, a.game_running) = (None, false, false);
        }
    }
    Ok(())
}

#[test]
fn a_save_error_stays_visible_beside_an_external_change() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Display);
    a.edit("Frame rate", |c| c.display.frame_rate = 120)?;
    let mut disk = store::load_lmb(d.path())?;
    disk.display.frame_rate = 90;
    store::save_lmb(d.path(), &disk, "outside")?;
    assert!(a.flush().is_err());
    assert!(a.external && a.save_error.is_some());
    a.goto(Page::Tools);
    let texts: Vec<String> = a.notices().into_iter().map(|n| n.text).collect();
    assert!(texts[0].contains("Could not save") && texts[1].contains("changed outside"));
    frame(&mut a)?;
    click(&mut a, EXT_KEEP)?;
    assert!(a.notices().is_empty());
    assert_eq!(saved(&a)?.display.frame_rate, 120);
    Ok(())
}

fn migrated(a: &mut AppState) {
    a.migration = Some(migrate::MigrationReport {
        migrated: true,
        ignored_env_ini: true,
        shader_replace_normalized: true,
        ..Default::default()
    });
}

#[test]
fn update_banner_outranks_tips_and_errors_outrank_both() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    migrated(&mut a);
    a.update_notice = Some("New shader cache".into());
    a.cfg.launcher.allow_custom_binary = true;
    a.update = Some(release("v0.9.0"));
    frame(&mut a)?;
    assert!(!parts(&a, UPDATE_APPLY).is_empty());
    assert!(a.banners()[0].is_release_update());

    a.launch_error = Some("missing file".into());
    a.health = Some(preflight::HealthReport {
        checks: vec![preflight::HealthCheck {
            id: "game.files".into(),
            title: "Game files".into(),
            severity: preflight::HealthSeverity::Critical,
            detail: "Not found".into(),
            action: None,
        }],
        ..Default::default()
    });
    let ranks: Vec<BannerRank> = a.banners().iter().map(|b| b.rank).collect();
    assert!(ranks.is_sorted());
    use BannerRank::*;
    assert_eq!(ranks[..4], [Blocker, Blocker, Update, Warning]);
    frame(&mut a)?;
    assert!(!parts(&a, LAUNCH_DISMISS).is_empty());
    Ok(())
}

#[test]
fn overflowing_banners_show_a_count_and_can_all_be_reached() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.migration = None;
    a.launch_error = Some("missing file".into());
    frame(&mut a)?;
    assert!(parts(&a, BANNER_MORE).is_empty());

    migrated(&mut a);
    a.update = Some(release("v0.9.0"));
    let total = a.banners().len();
    assert!(total > 3);
    let pages = a.banner_pages();
    assert_eq!(pages.iter().map(Vec::len).sum::<usize>(), total);
    let mut seen = std::collections::BTreeSet::new();
    for (shown, page) in pages.iter().enumerate() {
        for size in SIZES {
            Layout::paint(&mut a, size)?;
            let more = hit_rect(&a, BANNER_MORE)?;
            let label = format!("+{} more", total - page.len());
            assert_eq!(glyphs(&a, more).len(), letters(&label));
            for hit in a.hits.iter().filter(|hit| hit.node != BANNER_MORE) {
                assert!(!overlap(hit.rect, more), "{} covers the count", hit.node);
            }
        }
        frame(&mut a)?;
        assert_eq!(a.banner_page, shown);
        for (id, _) in page.iter().flat_map(|banner| &banner.buttons) {
            assert!(!parts(&a, *id).is_empty());
            seen.insert(*id);
        }
        click(&mut a, BANNER_MORE)?;
    }
    assert_eq!(a.banner_page, 0);
    for id in [
        LAUNCH_DISMISS,
        UPDATE_APPLY,
        MIG_DISMISS,
        MIG_ENV_DISMISS,
        MIG_SHADER_DISMISS,
    ] {
        assert!(seen.contains(&id), "{id} never shown");
    }
    Ok(())
}

#[test]
fn dismissing_one_migration_notice_keeps_the_others() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let ids = [MIG_SHADER_DISMISS, MIG_ENV_DISMISS, MIG_DISMISS];
    for dismissed in ids {
        migrated(&mut a);
        a.banner_page = 0;
        frame(&mut a)?;
        click(&mut a, dismissed)?;
        let left: Vec<u32> = a
            .banners()
            .iter()
            .flat_map(|b| b.buttons.iter().map(|(id, _)| *id))
            .collect();
        let expected: Vec<u32> = ids.into_iter().filter(|id| *id != dismissed).collect();
        assert_eq!(left, expected);
    }
    Ok(())
}

fn lmb(a: &AppState) -> Result<Vec<u8>> {
    Ok(fs::read(a.root.join("lmb.toml"))?)
}

fn break_lmb(a: &mut AppState) -> Result<()> {
    fs::write(a.root.join("lmb.toml"), BROKEN)?;
    ensure!(store::load_lmb(&a.root).is_err(), "The broken file parsed");
    a.check_external();
    Ok(())
}

#[test]
fn malformed_lmb_toml_is_reported_kept_and_restorable() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.save_now("Vignette", |c| {
        c.graphics.vignette = !c.graphics.vignette;
        Ok(())
    })?;
    let good = a.cfg.clone();
    let good_bytes = lmb(&a)?;
    a.until = 0.;
    a.message.clear();
    break_lmb(&mut a)?;
    assert!(!a.toast_visible() && a.message.is_empty(), "{}", a.message);
    let notice = a.notices().remove(0);
    assert!(notice.text.contains("Could not read lmb.toml"));
    assert_eq!(
        notice.buttons,
        [
            (LMB_FILE, "Open File"),
            (CONFIG_RESTORE, "Restore Last Good")
        ]
    );

    assert!(a.edit("Vignette", |c| c.graphics.vignette = true).is_err());
    assert!(a.save_now("Setup", |_| Ok(())).is_err());
    assert!(a.toggle_allow_custom_binary().is_err());
    assert!(a.request_play().is_err());
    assert!(a.preflight().is_err());
    for page in all_pages() {
        a.goto(page);
        a.check_external();
        a.poll()?;
    }
    a.prepare_close();
    assert_eq!(lmb(&a)?, BROKEN);
    assert!(a.cfg == good);

    a.goto(Page::Home);
    frame(&mut a)?;
    assert_eq!(
        click(&mut a, LMB_FILE)?,
        Action::Open(a.root.join("lmb.toml"))
    );
    assert_eq!(lmb(&a)?, BROKEN);
    click(&mut a, CONFIG_RESTORE)?;
    assert_eq!(lmb(&a)?, good_bytes);
    let left: Vec<String> = a.notices().into_iter().map(|n| n.text).collect();
    assert!(left.is_empty() && a.writable(), "{left:?}");
    assert_eq!(a.cfg.document().to_toml(), good.document().to_toml());
    assert!(a.message.contains("Restored the last good lmb.toml"));
    let backups = files_under(&a.root.join("settings-backup"))?;
    assert!(backups.iter().any(|(_, bytes)| bytes == BROKEN));
    a.edit("Vignette", |c| c.graphics.vignette = !c.graphics.vignette)?;
    a.flush()
}

#[test]
fn a_repaired_lmb_toml_reloads_and_reports_success() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let mut fixed = a.cfg.clone();
    fixed.display.frame_rate = 75;
    break_lmb(&mut a)?;
    fs::write(a.root.join("lmb.toml"), fixed.document().to_toml())?;
    a.check_external();
    assert_eq!(a.message, "Reloaded lmb.toml changes");
    assert!(a.toast_visible() && a.writable());
    assert_eq!(a.cfg.display.frame_rate, 75);

    a.edit("Frame rate", |c| c.display.frame_rate = 120)?;
    break_lmb(&mut a)?;
    assert!(a.config_error.is_some() && a.pending.is_some());
    fixed.graphics.vignette = !fixed.graphics.vignette;
    fs::write(a.root.join("lmb.toml"), fixed.document().to_toml())?;
    a.check_external();
    a.flush()?;
    let saved = saved(&a)?;
    assert_eq!(saved.display.frame_rate, 120);
    assert_eq!(saved.graphics.vignette, fixed.graphics.vignette);
    Ok(())
}

#[test]
fn starting_with_a_broken_file_offers_restore_only_when_a_copy_exists() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let good = lmb(&a)?;
    fs::write(d.path().join("lmb.toml"), BROKEN)?;
    a.load_config();
    assert!(a.page == Page::Home && !a.writable() && a.banner.is_none());
    frame(&mut a)?;
    click(&mut a, CONFIG_RESTORE)?;
    assert_eq!(lmb(&a)?, good);
    assert!(a.writable() && a.cfg.meta.setup_done);

    fs::remove_dir_all(d.path().join("settings-backup"))?;
    fs::write(d.path().join("lmb.toml"), BROKEN)?;
    a.load_config();
    assert_eq!(a.notices()[0].buttons, [(LMB_FILE, "Open File")]);
    assert!(a.restore_last_good().is_err());
    assert_eq!(lmb(&a)?, BROKEN);
    Ok(())
}

struct Destruction {
    page: Page,
    id: u32,
    target: PathBuf,
}

fn destruction(a: &mut AppState, action: &str) -> Result<Destruction> {
    let root = a.root.clone();
    let place = |rel: &str| -> Result<PathBuf> {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(&path, b"keep")?;
        Ok(path)
    };
    Ok(match action {
        "clear cache" => {
            let target = a.cache_dir().join("pipelines/pack.data");
            fs::create_dir_all(target.parent().unwrap())?;
            fs::write(&target, b"keep")?;
            Destruction {
                page: Page::Shader,
                id: CACHE_CLEAR,
                target,
            }
        }
        "crash clear cache" => {
            let mut target = destruction(a, "clear cache")?;
            a.crash = Some(preflight::decode_crash(0x887A0005_u32 as i32, &root, "amd"));
            let fix = a.crash_fixes().iter().position(|f| *f == Fix::ClearCache);
            target.id = CRASH + fix.context("No clear cache fix")? as u32;
            target.page = Page::Crash;
            target
        }
        "old cache" => {
            let target = place("cache-v070-a/pack.data")?;
            let old = root.join("cache-v070-a").to_str().unwrap().to_owned();
            a.save_now("Old cache", |c| {
                c.meta.old_cache_dir = old;
                Ok(())
            })?;
            Destruction {
                page: Page::Shader,
                id: OLD_CACHE,
                target,
            }
        }
        "delete mod" => {
            let target = place("bin/scripts/sprint.luau")?;
            a.refresh_mods();
            let entry = a.mod_inv.mods.iter().find(|entry| entry.path == target);
            let hit = a.mod_hit(&entry.context("Mod not found")?.id);
            Destruction {
                page: Page::Mods,
                id: hit.context("Mod has no hit")? + 3,
                target,
            }
        }
        _ => bail!("Unknown action {action}"),
    })
}

fn cancels(a: &mut AppState, id: u32, untouched: &dyn Fn(&AppState) -> bool) -> Result<()> {
    let page = a.page;
    let action = a.destructive_action(id).context("No confirmation")?;
    for cancel in [Input::Key(27), Input::Pad(8192)] {
        frame(a)?;
        click(a, id)?;
        assert!(a.armed(&action) && !a.busy() && untouched(a));
        assert!(a.message.contains(&action_text(&action)) && a.toast_visible());
        frame(a)?;
        click(a, id)?;
        assert!(
            a.armed(&action) && !a.busy() && untouched(a),
            "double click ran it"
        );
        assert_eq!(a.input(cancel)?, Action::None);
        assert!(a.confirm.is_none() && a.page == page && !a.busy() && untouched(a));
        assert!(a.message.starts_with("Canceled"));
    }
    Ok(())
}

fn action_text(action: &Destructive) -> String {
    let verb = match action {
        Destructive::ClearCache => "clear the shader cache",
        Destructive::DeleteOldCache | Destructive::DeleteLegacyCache => "delete the old",
        Destructive::RestoreSaves(_) => "replace your saves",
        Destructive::DeleteMod { name, .. } => return format!("delete {name}"),
        Destructive::DeleteDuplicateMod(_) => "delete the duplicate",
        Destructive::ResetAchievements => "reset achievements",
        Destructive::RemoveMfgUnlocker => "remove the MFG Unlocker",
        Destructive::RemoveSm86Fg => "remove SM86 frame generation",
        Destructive::RollBackUpdate => "roll back",
    };
    verb.into()
}

#[test]
fn deletions_arm_on_the_first_click_cancel_on_esc_and_run_on_the_second() -> Result<()> {
    for name in [
        "clear cache",
        "crash clear cache",
        "old cache",
        "delete mod",
    ] {
        let d = tempfile::tempdir()?;
        let mut a = app(d.path())?;
        let Destruction { page, id, target } = destruction(&mut a, name)?;
        a.goto(page);
        let kept = target.clone();
        cancels(&mut a, id, &move |_| kept.is_file())?;
        frame(&mut a)?;
        confirm_click(&mut a, id)?;
        finish_task(&mut a)?;
        assert!(!target.exists(), "{name} did not run");
        assert!(a.confirm.is_none());
    }
    Ok(())
}

#[test]
fn restoring_a_save_backup_needs_a_second_click() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let tid = a.title_id();
    let slot = d.path().join(format!("data/{tid}/saves/slot1/save.dat"));
    fs::create_dir_all(slot.parent().unwrap())?;
    fs::write(&slot, b"earlier")?;
    saves::backup_saves(&a.root, &tid)?.context("No backup")?;
    fs::write(&slot, b"latest")?;
    a.refresh_saves();
    a.goto(Page::Saves);
    let current = slot.clone();
    cancels(&mut a, BACKUP, &move |_| {
        fs::read(&current).is_ok_and(|bytes| bytes == b"latest")
    })?;
    frame(&mut a)?;
    confirm_click(&mut a, BACKUP)?;
    finish_task(&mut a)?;
    assert_eq!(fs::read(&slot)?, b"earlier");
    Ok(())
}

#[test]
fn resetting_achievements_needs_a_second_click() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let tid = a.title_id();
    let mut store = achievements::AchievementStore::for_title(&tid);
    store.merge_entry(1, 100, Some(1_797_494_400), false);
    achievements::save_store(&a.root, &tid, &mut store)?;
    a.goto(Page::Achievements);
    let unlocked = |a: &AppState| {
        let on_disk = achievements::load_snapshot(&a.root, &a.title_id());
        on_disk.summary.base_unlocked == 1
    };
    cancels(&mut a, ACH_RESET, &unlocked)?;
    frame(&mut a)?;
    confirm_click(&mut a, ACH_RESET)?;
    assert!(!unlocked(&a));
    Ok(())
}

#[test]
fn another_action_or_the_timeout_disarms_a_confirmation() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let Destruction { page, id, target } = destruction(&mut a, "clear cache")?;
    a.goto(page);
    frame(&mut a)?;
    click(&mut a, id)?;
    frame(&mut a)?;
    click(&mut a, CACHE_OPEN)?;
    assert!(a.confirm.is_none() && !a.toast_visible());

    click(&mut a, id)?;
    a.confirm.as_mut().unwrap().armed = Instant::now() - Duration::from_secs(9);
    a.poll()?;
    assert!(a.confirm.is_none());
    frame(&mut a)?;
    click(&mut a, id)?;
    assert!(a.confirm.is_some() && !a.busy() && target.is_file());
    a.goto(Page::Home);
    assert!(a.confirm.is_none());
    Ok(())
}

struct EndlessDownload {
    bytes: Arc<AtomicUsize>,
    stopped: Arc<AtomicBool>,
}

fn send_sums(sink: &mut dyn updater::ResponseSink) -> Result<()> {
    sink.head(&updater::ResponseHead {
        status: 200,
        ..Default::default()
    })?;
    sink.chunk(format!("{}  release.zip\n", "ab".repeat(32)).as_bytes())
}

impl updater::HttpClient for EndlessDownload {
    fn get_bytes(&self, url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
        bail!("Unexpected request for {url}")
    }

    fn stream(
        &self,
        url: &str,
        _max_bytes: usize,
        _headers: &[(&str, &str)],
        sink: &mut dyn updater::ResponseSink,
        _cancel: &updater::CancelToken,
    ) -> Result<()> {
        if url.ends_with(".txt") {
            return send_sums(sink);
        }
        let result = (|| {
            sink.head(&updater::ResponseHead {
                status: 200,
                content_length: Some(1 << 30),
                content_range: None,
            })?;
            loop {
                sink.chunk(&[7; 1024])?;
                self.bytes.fetch_add(1024, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
            }
        })();
        self.stopped.store(true, Ordering::SeqCst);
        result
    }
}

fn wait_until(what: &str, done: impl Fn() -> bool) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        ensure!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(2));
    }
    Ok(())
}

fn downloading(a: &mut AppState) -> Result<(Arc<AtomicUsize>, Arc<AtomicBool>)> {
    let bytes = Arc::new(AtomicUsize::new(0));
    let stopped = Arc::new(AtomicBool::new(false));
    a.http = Arc::new(EndlessDownload {
        bytes: bytes.clone(),
        stopped: stopped.clone(),
    });
    a.update = Some(release("v0.9.0"));
    a.goto(Page::Home);
    frame(a)?;
    click(a, UPDATE_APPLY)?;
    wait_until("No data arrived", || bytes.load(Ordering::SeqCst) > 0)?;
    a.poll()?;
    frame(a)?;
    Ok((bytes, stopped))
}

#[test]
fn update_download_can_be_canceled_from_the_toast() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, stopped) = downloading(&mut a)?;
    let toast = hit_rect(&a, TOAST)?;
    a.input(Input::Down(toast.x + 4., toast.y + 4.))?;
    a.input(Input::Up(toast.x + 4., toast.y + 4.))?;
    assert!(a.busy() && a.toast_visible());

    click(&mut a, UPDATE_CANCEL)?;
    finish_task(&mut a)?;
    assert!(stopped.load(Ordering::SeqCst));
    assert!(!a.busy() && a.message.starts_with("Update canceled"));
    assert!(a.update.is_some());
    frame(&mut a)?;
    assert!(parts(&a, UPDATE_CANCEL).is_empty() && !parts(&a, UPDATE_APPLY).is_empty());
    Ok(())
}

struct StalledDownload {
    calls: Arc<AtomicUsize>,
    release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl updater::HttpClient for StalledDownload {
    fn get_bytes(&self, url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
        bail!("Unexpected request for {url}")
    }

    fn stream(
        &self,
        url: &str,
        _max_bytes: usize,
        _headers: &[(&str, &str)],
        sink: &mut dyn updater::ResponseSink,
        cancel: &updater::CancelToken,
    ) -> Result<()> {
        if url.ends_with(".txt") {
            return send_sums(sink);
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        while !cancel.is_canceled() {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.release.lock().unwrap().recv()?;
        bail!("Update canceled")
    }
}

#[test]
fn a_canceled_update_blocks_a_retry_until_its_worker_settles() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let calls = Arc::new(AtomicUsize::new(0));
    let (release_worker, release_rx) = std::sync::mpsc::channel();
    a.http = Arc::new(StalledDownload {
        calls: calls.clone(),
        release: std::sync::Mutex::new(release_rx),
    });
    a.update = Some(release("v0.9.0"));
    a.goto(Page::Home);
    frame(&mut a)?;
    click(&mut a, UPDATE_APPLY)?;
    wait_until("The download never started", || {
        calls.load(Ordering::SeqCst) == 1
    })?;
    a.poll()?;
    frame(&mut a)?;
    let part = fs::read_dir(d.path())?
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|ext| ext == "part"))
        .context("No partial download")?;
    let held = || part.exists() && fs::File::open(&part).is_ok_and(|file| file.try_lock().is_err());

    click(&mut a, UPDATE_CANCEL)?;
    for _ in 0..3 {
        a.poll()?;
        frame(&mut a)?;
        assert!(a.busy() && a.canceling_update() && a.toast_visible());
        assert!(parts(&a, UPDATE_CANCEL).is_empty());
        assert!(held());
        let refused = click(&mut a, UPDATE_APPLY).unwrap_err();
        assert!(format!("{refused:#}").contains("still canceling"));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    release_worker.send(())?;
    finish_task(&mut a)?;
    assert!(!a.busy() && a.message.starts_with("Update canceled"));
    assert!(!held());
    frame(&mut a)?;
    click(&mut a, UPDATE_APPLY)?;
    wait_until("The retry never started", || {
        calls.load(Ordering::SeqCst) == 2
    })?;
    assert!(a.busy() && !a.canceling_update());
    a.cancel_update();
    release_worker.send(())?;
    finish_task(&mut a)
}

#[test]
fn closing_waits_for_an_update_that_already_replaces_files() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    for committed in [false, true] {
        let token = updater::CancelToken::default();
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        a.start_update("Updating launcher", Some(token.clone()), move |_| {
            finished.recv()?;
            Ok(Job::Backup(None))
        })?;
        if committed {
            token.commit()?;
        }
        let mut gate = CloseGate::default();
        let closed = gate.request(&mut a, Action::Quit, |_| Ok(()));
        assert_eq!(closed, !committed);
        assert_eq!(a.canceling_update(), !committed);
        assert_eq!(a.finishing(), committed);
        finish.send(())?;
        finish_task(&mut a)?;
        assert!(gate.settle(&mut a, |_| Ok(())));
    }
    Ok(())
}

#[test]
fn closing_during_an_update_download_exits_at_once() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, stopped) = downloading(&mut a)?;
    let mut gate = CloseGate::default();
    assert!(gate.request(&mut a, Action::Quit, |_| Ok(())));
    wait_until("The download kept running", || {
        stopped.load(Ordering::SeqCst)
    })
}

#[test]
fn advanced_toolbar_and_native_preset_undo_have_clear_hit_areas() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut a = fixture.set_up()?;
    assert_eq!(a.selected(), Some(a.recommended()));
    assert!(
        a.banners()
            .iter()
            .any(|b| b.text.starts_with("Applied recommended preset: "))
    );
    for size in SIZES {
        a.save_error = Some("Test notice".into());
        for page in PAGES.into_iter().filter(|page| page.list()) {
            a.goto(page);
            a.settings_search = "quality".into();
            Layout::paint(&mut a, size)?;
            for id in [ADVANCED_TOGGLE, SETTINGS_SEARCH, SETTINGS_SEARCH_CLEAR] {
                let rect = hit_rect(&a, id)?;
                for other in a.hits.iter().filter(|h| h.node != id) {
                    assert!(
                        !overlap(rect, other.rect) || !overlap(rect, other.clip),
                        "{id} overlaps {} on {page:?} at {size:?}",
                        other.node
                    );
                }
            }
        }
        a.save_error = None;
        a.goto(Page::Home);
        Layout::paint(&mut a, size)?;
        for id in [PRESET_UNDO, PRESET_KEEP] {
            let rect = hit_rect(&a, id)?;
            for other in a.hits.iter().filter(|h| h.node != id) {
                assert!(
                    !overlap(rect, other.rect),
                    "{id} overlaps {} at {size:?}",
                    other.node
                );
            }
        }
    }
    click(&mut a, PRESET_UNDO)?;
    assert!(a.recommendation.is_none());
    let restored = saved(&a)?;
    assert!(restored.meta.setup_done);
    assert_eq!(restored.graphics, LmbConfig::default().graphics);
    assert!(restored.document().get("meta", "launcher_preset").is_none());
    fixture.rescan(&mut a, &fixture.source)?;
    assert!(a.recommendation.is_none());
    assert_eq!(saved(&a)?.graphics, restored.graphics);
    Ok(())
}
