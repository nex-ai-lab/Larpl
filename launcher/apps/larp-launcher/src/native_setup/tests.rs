use super::{testing::*, *};
use std::sync::atomic::Ordering;

#[test]
fn runtime_selection_stages_and_records_the_supported_packaged_variant() -> Result<()> {
    use ready::check_ready_with_runtime_variant;

    for (supported, both, expected, source) in [
        (
            RuntimeVariant::Znver5,
            true,
            RuntimeVariant::Znver5,
            ZNVER5_RUNTIME_DLL,
        ),
        (
            RuntimeVariant::Generic,
            true,
            RuntimeVariant::Generic,
            RUNTIME_DLL,
        ),
        (
            RuntimeVariant::Znver5,
            false,
            RuntimeVariant::Generic,
            RUNTIME_DLL,
        ),
    ] {
        let install = Install::new();
        let tools = install.root.join(TOOLS_DIR);
        if both {
            put(&tools.join(ZNVER5_RUNTIME_DLL), "optimized runtime");
        }
        let run = |supported| {
            run_with_runtime_variant(
                &install.request(),
                &install.tools,
                &install.tools.cancel,
                &mut |_| {},
                SetupWork::Core,
                supported,
            )
        };
        assert!(run(supported)?.converted);
        let args = install.tools.last(Tool::Converter, "convert");
        let at = args.iter().position(|arg| arg == "--runtime-dll").unwrap();
        assert_eq!(Path::new(&args[at + 1]), tools.join(source));
        assert_eq!(
            fs::read(install.root.join(RUNTIME_DLL))?,
            fs::read(tools.join(source))?
        );
        let journal = SetupJournal::load(&install.root)?.unwrap();
        let recorded = journal.conversion.unwrap();
        assert_eq!(recorded.runtime_variant, expected);
        assert_eq!(recorded.runtime_sha256, sha256_file(&tools.join(source))?);
        let text = fs::read_to_string(install.root.join(JOURNAL_FILE))?;
        assert!(text.contains(&format!(r#""runtime_variant": "{}""#, expected.name())));
        assert_eq!(
            check_ready_with_runtime_variant(&install.root, supported)?.runtime_variant,
            expected
        );
        assert!(!run(supported)?.converted);

        if expected == RuntimeVariant::Znver5 {
            let update = tempfile::tempdir()?;
            let generic = Path::new(TOOLS_DIR).join(RUNTIME_DLL);
            let optimized = Path::new(TOOLS_DIR).join(ZNVER5_RUNTIME_DLL);
            put(&update.path().join(&generic), "new generic runtime");
            put(&update.path().join(&optimized), "new optimized runtime");
            assert!(
                updater::plan_native_update(&install.root, update.path(), &[generic])?
                    .post_update_actions
                    .is_empty()
            );
            assert_eq!(
                updater::plan_native_update(&install.root, update.path(), &[optimized])?
                    .post_update_actions,
                [updater::PostUpdateAction::ReconvertPePreservingPacks]
            );
            assert!(
                check_ready_with_runtime_variant(&install.root, RuntimeVariant::Generic).is_err()
            );
            fs::remove_file(tools.join(RUNTIME_DLL))?;
            let error = run(RuntimeVariant::Generic).unwrap_err();
            assert!(error.to_string().contains(RUNTIME_DLL));
            put(&tools.join(RUNTIME_DLL), "runtime 1");
            assert!(run(RuntimeVariant::Generic)?.converted);
            assert_eq!(fs::read(install.root.join(RUNTIME_DLL))?, b"runtime 1");
        }
    }
    Ok(())
}

fn release_archive(files: &[(&str, &str)], listed: Option<&[&str]>) -> Result<Vec<u8>> {
    use std::io::Write;

    let manifest = listed.map(|listed| {
        let files: serde_json::Map<_, _> = listed
            .iter()
            .map(|name| ((*name).to_owned(), serde_json::json!({})))
            .collect();
        serde_json::json!({ "version": "0.8.4", "files": files }).to_string()
    });
    let mut archive = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let manifest = manifest.as_deref().map(|text| (RELEASE_MANIFEST, text));
    for (name, bytes) in files.iter().copied().chain(manifest) {
        archive.start_file(
            format!("release/{name}"),
            zip::write::SimpleFileOptions::default(),
        )?;
        archive.write_all(bytes.as_bytes())?;
    }
    Ok(archive.finish()?.into_inner())
}

const GENERIC: &str = "tools/larp_runtime.dll";
const OPTIMIZED: &str = "tools/larp_runtime_znver5.dll";

fn converted(install: &Install, optimized: bool, host: RuntimeVariant) -> Result<()> {
    put(
        &install.root.join(RELEASE_MANIFEST),
        r#"{"version":"0.8.3"}"#,
    );
    if optimized {
        put(&install.root.join(OPTIMIZED), "optimized 1");
    }
    reconvert(install, host)
}

fn reconvert(install: &Install, host: RuntimeVariant) -> Result<()> {
    let result = run_with_runtime_variant(
        &install.request(),
        &install.tools,
        &install.tools.cancel,
        &mut |_| {},
        SetupWork::Core,
        host,
    )?;
    assert!(result.converted);
    ready::check_ready_with_runtime_variant(&install.root, host)?;
    Ok(())
}

#[test]
fn a_generic_only_update_retires_the_optimized_runtime_and_rollback_brings_it_back() -> Result<()> {
    use runtime_variant::on_host;
    use updater::PostUpdateAction::ReconvertPePreservingPacks;

    for listed in [Some([GENERIC].as_slice()), None] {
        for reconverted in [false, true] {
            let install = Install::new();
            let root = &install.root;
            converted(&install, true, RuntimeVariant::Znver5)?;
            let journal = fs::read(root.join(JOURNAL_FILE))?;
            assert_eq!(fs::read(root.join(RUNTIME_DLL))?, b"optimized 1");

            let package = release_archive(&[(GENERIC, "generic 2")], listed)?;
            let update = settled(|| {
                on_host(RuntimeVariant::Znver5, || {
                    updater::apply_staged_update(root, &package, None)
                })
            })?;
            assert_eq!(
                update.plan.post_update_actions,
                [ReconvertPePreservingPacks]
            );
            assert!(!root.join(OPTIMIZED).exists());
            assert_eq!(fs::read(root.join(GENERIC))?, b"generic 2");
            let stale = ready::check_ready_with_runtime_variant(root, RuntimeVariant::Znver5);
            assert!(stale.is_err());
            if reconverted {
                reconvert(&install, RuntimeVariant::Znver5)?;
                assert_eq!(fs::read(root.join(RUNTIME_DLL))?, b"generic 2");
            } else {
                assert_eq!(fs::read(root.join(JOURNAL_FILE))?, journal);
            }

            let rollback = settled(|| {
                on_host(RuntimeVariant::Znver5, || {
                    updater::rollback_previous_update(root, false)
                })
            })?;
            assert_eq!(fs::read(root.join(OPTIMIZED))?, b"optimized 1");
            assert_eq!(fs::read(root.join(GENERIC))?, b"runtime 1");
            if reconverted {
                assert_eq!(
                    rollback.plan.post_update_actions,
                    [ReconvertPePreservingPacks]
                );
                reconvert(&install, RuntimeVariant::Znver5)?;
            } else {
                assert!(rollback.plan.post_update_actions.is_empty());
                assert_eq!(fs::read(root.join(JOURNAL_FILE))?, journal);
            }
            let ready = ready::check_ready_with_runtime_variant(root, RuntimeVariant::Znver5)?;
            assert_eq!(ready.runtime_variant, RuntimeVariant::Znver5);
            assert_eq!(fs::read(root.join(RUNTIME_DLL))?, b"optimized 1");
        }
    }
    Ok(())
}

fn names_in(install: &Install) -> Vec<&'static str> {
    GENERATIONS
        .into_iter()
        .flat_map(NativeNames::install_files)
        .filter(|name| install.root.join(name).exists())
        .collect()
}

fn tools_in(install: &Install) -> Vec<&'static str> {
    GENERATIONS
        .into_iter()
        .flat_map(NativeNames::package_tools)
        .filter(|name| install.root.join(TOOLS_DIR).join(name).exists())
        .collect()
}

fn renaming_package(runtime: &str) -> Result<Vec<u8>> {
    let files = [
        (CURRENT.converter, "converter 2"),
        (CURRENT.texture_baker, "texture baker 2"),
        (CURRENT.shader_baker, "shader baker 2"),
        (CURRENT.hal, "hal"),
        (CURRENT.runtime, runtime),
    ]
    .map(|(name, bytes)| (format!("{TOOLS_DIR}/{name}"), bytes));
    let files = files
        .each_ref()
        .map(|(name, bytes)| (name.as_str(), *bytes));
    release_archive(&files, Some(&files.map(|(name, _)| name)))
}

#[test]
fn an_update_from_the_old_names_renames_the_game_and_keeps_its_packs() -> Result<()> {
    use updater::PostUpdateAction::ReconvertPePreservingPacks;

    for runtime in ["runtime 1", "runtime 2"] {
        let install = Install::named(&LEGACY);
        let root = &install.root;
        put(&root.join(RELEASE_MANIFEST), r#"{"version":"0.8.3"}"#);
        install.set_up();
        assert_eq!(names_in(&install), LEGACY.install_files());
        ready::check_ready(root)?;
        let old_exe = fs::read(root.join(LEGACY.exe))?;
        let old_tools = tools_in(&install);
        let extras = [LEGACY.startup_log].into_iter().chain(LEGACY.launch_scripts);
        for name in extras.clone() {
            put(&root.join(name), "old");
        }
        let packs = PACKS.map(|name| (install.pack(name), modified(&install.pack(name))));

        let package = renaming_package(runtime)?;
        let update = settled(|| updater::apply_staged_update(root, &package, None))?;
        assert_eq!(
            update.plan.post_update_actions,
            [ReconvertPePreservingPacks]
        );
        assert_eq!(tools_in(&install), CURRENT.package_tools()[..5]);
        assert_eq!(names_in(&install), LEGACY.install_files());
        assert_eq!(recorded_source(root), Some(install.source.clone()));

        install.tools.forget_calls();
        let report = install.set_up();
        assert!(report.converted);
        assert_eq!(
            (report.textures_baked, report.textures_kept),
            (0, PACKS.len())
        );
        assert_eq!(names_in(&install), CURRENT.install_files());
        for name in extras {
            assert!(!root.join(name).exists(), "{name}");
        }
        assert_eq!(fs::read(root.join(NATIVE_EXE))?, old_exe);
        assert_eq!(setup_status(root), SetupStatus::Ready);
        assert!(!install.set_up().converted);

        let rollback = settled(|| updater::rollback_previous_update(root, false))?;
        assert_eq!(
            rollback.plan.post_update_actions,
            [ReconvertPePreservingPacks]
        );
        assert_eq!(tools_in(&install), old_tools);
        assert!(install.set_up().converted);
        assert_eq!(names_in(&install), LEGACY.install_files());
        assert_eq!(setup_status(root), SetupStatus::Ready);
        for (pack, stamp) in packs {
            assert_eq!(modified(&pack), stamp, "{}", pack.display());
        }
    }
    Ok(())
}

#[test]
fn an_older_launcher_leaves_both_tool_sets_and_setup_uses_the_new_one() -> Result<()> {
    let install = Install::named(&LEGACY);
    let root = &install.root;
    install.set_up();
    install.put_tools(&CURRENT, 2);
    assert!(ready::check_ready(root).is_err());
    let report = install.set_up();
    assert!(report.converted);
    assert_eq!(report.textures_kept, PACKS.len());
    assert_eq!(names_in(&install), CURRENT.install_files());
    assert_eq!(setup_status(root), SetupStatus::Ready);

    put(&root.join(LEGACY.manifest), "{}");
    put(&root.join(LEGACY.exe), "left behind");
    assert!(!install.set_up().converted);
    assert_eq!(names_in(&install), CURRENT.install_files());
    Ok(())
}

#[test]
fn a_stopped_rename_keeps_the_old_game_playable() -> Result<()> {
    let install = Install::named(&LEGACY);
    let root = &install.root;
    install.set_up();
    let contents = || {
        names_in(&install)
            .into_iter()
            .map(|name| (name, fs::read(root.join(name)).unwrap()))
            .collect::<Vec<_>>()
    };
    let before = contents();
    install.put_tools(&CURRENT, 2);
    install.tools.fail_verify.set(true);
    assert!(install.set_up_with(&install.request()).0.is_err());
    assert_eq!(contents(), before);
    assert_eq!(NativeNames::of_install(root), &LEGACY);
    install.tools.fail_verify.set(false);
    assert!(install.set_up().converted);
    assert_eq!(names_in(&install), CURRENT.install_files());
    Ok(())
}

#[test]
fn a_hosted_engine_at_the_new_game_path_is_never_removed_as_a_converted_game() {
    let install = Install::named(&LEGACY);
    let hosted = install.root.join("larp.exe");
    put(&hosted, "hosted engine");
    install.set_up();
    assert_eq!(fs::read(&hosted).unwrap(), b"hosted engine");
    assert_eq!(NativeNames::of_install(&install.root), &LEGACY);
}

#[test]
fn an_update_that_adds_the_optimized_runtime_reconverts_only_on_a_supported_cpu() -> Result<()> {
    use runtime_variant::on_host;
    use updater::PostUpdateAction::ReconvertPePreservingPacks;

    for host in [RuntimeVariant::Znver5, RuntimeVariant::Generic] {
        let install = Install::new();
        let root = &install.root;
        converted(&install, false, host)?;
        let package = release_archive(
            &[(GENERIC, "runtime 1"), (OPTIMIZED, "optimized 2")],
            Some(&[GENERIC, OPTIMIZED]),
        )?;
        let update =
            settled(|| on_host(host, || updater::apply_staged_update(root, &package, None)))?;
        assert_eq!(fs::read(root.join(OPTIMIZED))?, b"optimized 2");
        if host == RuntimeVariant::Generic {
            assert!(update.plan.post_update_actions.is_empty());
            ready::check_ready_with_runtime_variant(root, host)?;
        } else {
            assert_eq!(
                update.plan.post_update_actions,
                [ReconvertPePreservingPacks]
            );
            assert!(ready::check_ready_with_runtime_variant(root, host).is_err());
            reconvert(&install, host)?;
            assert_eq!(fs::read(root.join(RUNTIME_DLL))?, b"optimized 2");
        }

        let rollback =
            settled(|| on_host(host, || updater::rollback_previous_update(root, false)))?;
        assert!(!root.join(OPTIMIZED).exists());
        if host == RuntimeVariant::Generic {
            assert!(rollback.plan.post_update_actions.is_empty());
        } else {
            assert_eq!(
                rollback.plan.post_update_actions,
                [ReconvertPePreservingPacks]
            );
            reconvert(&install, host)?;
        }
        assert_eq!(fs::read(root.join(RUNTIME_DLL))?, b"runtime 1");
    }
    Ok(())
}

#[test]
fn an_update_without_a_runtime_keeps_both_and_a_mismatched_inventory_is_refused() -> Result<()> {
    let install = Install::new();
    let root = &install.root;
    converted(&install, true, RuntimeVariant::Znver5)?;
    let apply = |files: &[(&str, &str)], listed: &[&str]| -> Result<updater::UpdateApplyReport> {
        let package = release_archive(files, Some(listed))?;
        settled(|| updater::apply_staged_update(root, &package, None))
    };
    for (files, listed) in [
        (vec![(GENERIC, "generic 2")], vec![GENERIC, OPTIMIZED]),
        (
            vec![(GENERIC, "generic 2"), (OPTIMIZED, "optimized 2")],
            vec![GENERIC],
        ),
    ] {
        let refused = apply(&files, &listed).unwrap_err();
        assert!(
            format!("{refused:#}").contains(ZNVER5_RUNTIME_DLL),
            "{refused:#}"
        );
        assert_eq!(fs::read(root.join(GENERIC))?, b"runtime 1");
        assert_eq!(fs::read(root.join(OPTIMIZED))?, b"optimized 1");
    }
    let update = apply(
        &[("bin/launcher-data.json", "{}")],
        &["bin/launcher-data.json"],
    )?;
    assert!(update.plan.post_update_actions.is_empty());
    assert_eq!(fs::read(root.join(OPTIMIZED))?, b"optimized 1");
    ready::check_ready_with_runtime_variant(root, RuntimeVariant::Znver5)?;
    Ok(())
}

#[test]
fn installed_update_reconverts_with_the_new_runtime_and_keeps_texture_packs() -> Result<()> {
    use std::io::Write;
    use updater::PostUpdateAction::*;

    let install = Install::new();
    let root = &install.root;
    let first_archive = install.source.join(ARCHIVES[0]);
    put(
        &install.source.join("sub/a.ttpf"),
        fs::read(&first_archive)?,
    );
    fs::remove_file(&first_archive)?;
    let version = |version, epoch| {
        serde_json::to_vec(&serde_json::json!({
            "version": version, "shader_cache_epoch": epoch
        }))
    };
    let old_release = version("0.8.3-moonshot", "one")?;
    let new_release = version("0.8.3-moonshot.2", "two")?;
    put(&root.join(RELEASE_MANIFEST), &old_release);
    let request = install.local_baker();
    assert!(install.set_up_with(&request).0?.shaders_baked);
    let settings = b"[ui]\nreduce_motion = true\n";
    put(&root.join("lmb.toml"), settings);
    let pack = install.pack("sub/a.txp");
    let original_pack = fs::read(&pack)?;
    let original_stamp = modified(&pack);
    let original_exe = fs::read(root.join(NATIVE_EXE))?;
    let original_manifest = fs::read(root.join(MANIFEST_FILE))?;
    let original_sidecar = fs::read(root.join(MANIFEST_SHA_FILE))?;

    let mut archive = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, bytes) in [
        ("release/tools/larp_runtime.dll", b"runtime 2".as_slice()),
        ("release/release-manifest.json", &new_release),
        ("release/packs/sub/a.txp", b"bad pack"),
        ("release/lmb.toml", b"bad settings"),
        ("release/larp.exe", b"bad executable"),
        ("release/larp-manifest.json", b"bad manifest"),
        ("release/larp-manifest.sha256", b"bad manifest digest"),
        ("release/larp-manifest.json.sha256", b"bad alternate digest"),
    ] {
        archive.start_file(name, zip::write::SimpleFileOptions::default())?;
        archive.write_all(bytes)?;
    }
    let archive = archive.finish()?.into_inner();
    let update = settled(|| updater::apply_staged_update(root, &archive, None))?;
    assert_eq!(
        update.plan.post_update_actions,
        [ReconvertPePreservingPacks, InvalidateShaders]
    );
    assert_eq!(update.files_updated, 2);
    assert_eq!(update.preserved_paths.len(), 6);
    assert_eq!(fs::read(root.join(NATIVE_EXE))?, original_exe);
    assert_eq!(fs::read(root.join(MANIFEST_FILE))?, original_manifest);
    assert_eq!(fs::read(root.join(MANIFEST_SHA_FILE))?, original_sidecar);
    assert_eq!(fs::read(root.join(RUNTIME_DLL))?, b"runtime 1");
    assert!(matches!(
        setup_status(root),
        SetupStatus::NeedsRepair { .. }
    ));

    install.tools.forget_calls();
    let updated = install.set_up_with(&request).0?;
    assert!(updated.converted && updated.shaders_baked);
    assert_eq!(updated.textures_baked, 0);
    assert_eq!(updated.textures_kept, PACKS.len());
    assert_eq!(install.tools.started("ttpf-bake"), 0);
    assert_eq!(fs::read(root.join(RUNTIME_DLL))?, b"runtime 2");
    assert_eq!(fs::read(root.join("lmb.toml"))?, settings);
    assert_eq!(fs::read(&pack)?, original_pack);
    assert_eq!(modified(&pack), original_stamp);
    assert_eq!(setup_status(root), SetupStatus::Ready);
    Ok(())
}

#[test]
fn active_setup_blocks_update_until_the_worker_releases_the_lock() -> Result<()> {
    let install = Install::new();
    let request = install.request();
    let mut checked = false;
    let result = run_setup(
        &request,
        &install.tools,
        &AtomicBool::new(false),
        &mut |event| {
            if !checked && event.stage == SetupStage::Converting {
                checked = true;
                let error = updater::ensure_idle_for_update(&install.root).unwrap_err();
                assert!(format!("{error:#}").contains("Wait for game setup"));
            }
        },
    )?;
    assert!(checked && result.converted);
    assert!(install.root.join(updater::NATIVE_SETUP_LOCK).is_file());
    updater::ensure_idle_for_update(&install.root)?;
    Ok(())
}

fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn modified(path: &Path) -> std::time::SystemTime {
    path.metadata().unwrap().modified().unwrap()
}

fn assert_no_leftovers(install: &Install) {
    let leftovers: Vec<_> = files_under(&install.root)
        .unwrap()
        .into_iter()
        .filter(|path| {
            let path = path.to_string_lossy();
            path.contains(".moonshot-staging") || path.ends_with(".part")
        })
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn full_setup_converts_bakes_and_verifies_with_the_documented_commands() {
    let install = Install::new();
    let (report, events) = install.set_up_with(&install.request());
    assert_eq!(
        report.unwrap(),
        SetupReport {
            converted: true,
            textures_baked: 5,
            textures_kept: 0,
            texture_packs: 5,
            shaders_baked: false,
        }
    );
    let (root, source) = (text(&install.root), text(&install.source));
    let tools = install.root.join(TOOLS_DIR);
    let convert = install.tools.last(Tool::Converter, "convert");
    let staged = install.root.join(".moonshot-staging").join("new");
    assert_eq!(
        convert,
        [
            "convert",
            "--direct-boot",
            "--readonly-text",
            "--rehost-http",
            "--rehost-bink",
            "--tls-mode",
            "keep-index0",
            "--skip-shaders",
            "--skip-textures",
            "--game-dir",
            source,
            "--title-exe",
            text(&install.source.join(SOURCE_EXE)),
            "--tools-dir",
            text(&tools),
            "--out-dir",
            text(&staged),
            "--runtime-dll",
            text(&tools.join(RUNTIME_DLL)),
        ]
    );
    assert_eq!(
        install.tools.last(Tool::Converter, "verify"),
        [
            "verify",
            "--out-dir",
            root,
            "--rehost-http",
            "--rehost-bink"
        ]
    );
    assert_eq!(
        install.tools.last(Tool::TextureBaker, "ttpf-bake"),
        [
            "ttpf-bake",
            "--game-dir",
            source,
            "--out-dir",
            text(&install.root.join(PACKS_DIR)),
            "--level",
            &DEFAULT_TEXTURE_LEVEL.to_string()
        ]
    );
    let verified: Vec<_> = install
        .tools
        .calls
        .borrow()
        .iter()
        .filter(|(_, args)| args[0] == "verify-pack")
        .map(|(_, args)| PathBuf::from(&args[2]))
        .collect();
    assert_eq!(verified, PACKS.map(|name| install.pack(name)));
    assert_eq!(
        install.tools.started("bake"),
        0,
        "runtime compilation needs no shader step"
    );

    assert!(events.iter().all(|event| event.step_total == 5
        && (1..=5).contains(&event.step_index)
        && event.item_current <= event.item_total
        && event.bytes_done <= event.bytes_total));
    assert!(
        events
            .windows(2)
            .all(|pair| pair[0].step_index <= pair[1].step_index)
    );
    let bake: Vec<_> = events
        .iter()
        .filter(|event| event.stage == SetupStage::BakingTextures)
        .collect();
    assert_eq!(
        bake.iter()
            .map(|event| (event.item_current, event.item_total))
            .collect::<Vec<_>>(),
        [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]
    );
    assert_eq!(bake[5].bytes_done, bake[5].bytes_total);
    assert_eq!(events.last().unwrap().stage, SetupStage::Complete);

    let journal = install.journal();
    assert_eq!(journal.source.as_ref().unwrap().dir, install.source);
    assert_eq!(journal.shaders, Some(ShaderRecord::RuntimeCompiler));
    assert_eq!(journal.textures.verified.len(), 5);
    assert!(journal.pending.is_none() && journal.completed_unix.is_some());
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
    assert_no_leftovers(&install);
}

#[test]
fn a_finished_setup_does_no_work_again_unless_forced() {
    let install = Install::new();
    install.set_up();
    let before = install.published();
    let journal = install.journal();
    install.tools.forget_calls();
    let report = install.set_up();
    assert!(!report.converted && report.textures_baked == 0 && report.textures_kept == 5);
    assert!(
        install
            .tools
            .calls
            .borrow()
            .iter()
            .all(|(_, args)| args[0] == "--version")
    );
    assert_eq!(install.published(), before);
    assert_eq!(install.journal(), journal);

    let forced = SetupRequest {
        force: true,
        texture_batch_mib: Some(512),
        ..install.request()
    };
    let report = install.set_up_with(&forced).0.unwrap();
    assert!(report.converted);
    assert_eq!((report.textures_baked, report.textures_kept), (5, 0));
    assert_eq!(install.tools.started("verify-pack"), 5);
    let bake = install.tools.last(Tool::TextureBaker, "ttpf-bake");
    assert!(bake.iter().any(|arg| arg == "--force"));
    assert_eq!(bake[bake.len() - 2..], ["--batch-mib", "512"]);
}

#[test]
fn core_setup_needs_no_texture_baker_and_keeps_its_readiness_when_baking_fails() {
    let install = Install::new();
    fs::remove_file(install.root.join(TOOLS_DIR).join(TEXTURE_BAKER)).unwrap();
    let request = install.request();
    let report =
        prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    assert!(report.converted);
    assert_eq!(report.texture_packs, 0);
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
    assert!(
        bake_texture_packs(&request, &install.tools, &install.tools.cancel, &mut |_| {}).is_err()
    );
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn local_shaders_can_be_prepared_before_texture_packs() {
    let install = Install::new();
    let request = install.local_baker();
    let report =
        prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    assert!(report.converted && report.shaders_baked);
    assert_eq!(report.texture_packs, 0);
    assert!(matches!(
        check_ready(&install.root).unwrap().shaders,
        ReadyShaders::LocalPack { .. }
    ));
    assert_eq!(install.tools.started("ttpf-bake"), 0);
}

#[test]
fn texture_bake_preserves_readiness_of_a_standalone_conversion() {
    let install = Install::new();
    let request = install.request();
    prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    fs::remove_file(install.root.join(JOURNAL_FILE)).unwrap();
    check_ready(&install.root).unwrap();
    let report =
        bake_texture_packs(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    assert!(!report.converted);
    assert_eq!(report.textures_baked, 5);
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[cfg(unix)]
#[test]
fn texture_lock_handoff_does_not_wait_for_inherited_descriptors() -> Result<()> {
    let install = Install::new();
    let guard = texture_bake_lock(&install.root)?;
    let inherited = guard.0.try_clone()?;
    assert!(texture_bake_lock(&install.root).is_err());
    drop(guard);
    let _next = texture_bake_lock(&install.root)?;
    drop(inherited);
    Ok(())
}

#[test]
fn texture_worker_and_direct_play_share_the_execution_lock() {
    let install = Install::new();
    let request = install.request();
    prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    let lock = texture_bake_lock(&install.root).unwrap();
    let error = bake_texture_packs(&request, &install.tools, &install.tools.cancel, &mut |_| {})
        .unwrap_err();
    assert!(error.to_string().contains("already baking"));
    let error = launch::play(&install.root, None).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Wait for texture baking to finish")
    );
    assert_eq!(install.tools.started("ttpf-bake"), 0);
    drop(lock);
    assert_eq!(
        bake_texture_packs(&request, &install.tools, &install.tools.cancel, &mut |_| {})
            .unwrap()
            .textures_baked,
        5
    );
}

#[test]
fn an_interrupted_texture_bake_resumes_and_keeps_finished_packs() {
    let install = Install::new();
    install.tools.fail_after_archives.set(Some(2));
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("disk error") && message.contains("exit code 1"),
        "{message}"
    );
    assert_no_leftovers(&install);
    assert!(install.pack(PACKS[1]).is_file() && !install.pack(PACKS[2]).exists());
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
    check_ready(&install.root).unwrap();
    let kept = [PACKS[0], PACKS[1]].map(|name| modified(&install.pack(name)));

    install.tools.fail_after_archives.set(None);
    install.tools.forget_calls();
    let (report, events) = install.set_up_with(&install.request());
    let report = report.unwrap();
    assert!(!report.converted);
    assert_eq!((report.textures_baked, report.textures_kept), (3, 2));
    assert_eq!(install.tools.started("convert"), 0);
    assert_eq!(
        [PACKS[0], PACKS[1]].map(|name| modified(&install.pack(name))),
        kept
    );
    assert!(
        events
            .iter()
            .any(|event| event.stage == SetupStage::BakingTextures
                && (event.item_current, event.item_total) == (2, 5))
    );
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn cancelling_at_every_step_leaves_a_resumable_install() {
    for action in ["--version", "convert", "verify", "ttpf-bake", "verify-pack"] {
        let install = Install::new();
        install.tools.cancel_when_starting.set(Some(action));
        let error = install.set_up_with(&install.request()).0.unwrap_err();
        assert!(error.is::<SetupCancelled>(), "{action}: {error:#}");
        assert_no_leftovers(&install);
        let converted = matches!(action, "ttpf-bake" | "verify-pack");
        assert_eq!(check_ready(&install.root).is_ok(), converted, "{action}");
        assert_eq!(
            install.root.join(NATIVE_EXE).exists(),
            converted,
            "{action}"
        );

        install.tools.cancel_when_starting.set(None);
        install.tools.cancel.store(false, Ordering::Relaxed);
        assert_eq!(install.set_up().converted, !converted, "{action}");
        assert_eq!(setup_status(&install.root), SetupStatus::Ready, "{action}");
    }
}

#[test]
fn cancelling_during_a_texture_bake_keeps_whole_packs_only() {
    let install = Install::new();
    install.tools.cancel_after_archives.set(Some(3));
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    assert!(error.is::<SetupCancelled>(), "{error:#}");
    assert_no_leftovers(&install);
    assert_eq!(texture_packs(&install.root).unwrap().packs.len(), 3);
    install.tools.cancel_after_archives.set(None);
    install.tools.cancel.store(false, Ordering::Relaxed);
    let report = install.set_up();
    assert_eq!((report.textures_baked, report.textures_kept), (2, 3));
}

#[test]
fn a_cancelled_token_stops_before_any_tool_starts() {
    let install = Install::new();
    install.tools.cancel.store(true, Ordering::Relaxed);
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    assert!(error.is::<SetupCancelled>());
    assert!(install.tools.calls.borrow().is_empty());
}

#[test]
fn a_failed_first_verification_publishes_nothing() {
    let install = Install::new();
    let before = install.published();
    install.tools.fail_verify.set(true);
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    assert!(format!("{error:#}").contains("PE import audit"));
    assert_eq!(install.published(), before);
    let journal = install.journal();
    assert!(journal.pending.is_none() && journal.conversion.is_none());
    assert_eq!(install.tools.started("ttpf-bake"), 0);
}

#[test]
fn runtime_drift_reconverts_and_rolls_back_a_bad_result_without_touching_packs() {
    let install = Install::new();
    install.set_up();
    let packs = PACKS.map(|name| modified(&install.pack(name)));
    put(&install.root.join(TOOLS_DIR).join(RUNTIME_DLL), "runtime 2");
    let before = install.published();
    let old_conversion = install.journal().conversion;

    install.tools.fail_verify.set(true);
    install.set_up_with(&install.request()).0.unwrap_err();
    assert_eq!(install.published(), before);
    assert_eq!(install.journal().conversion, old_conversion);
    assert!(matches!(
        setup_status(&install.root),
        SetupStatus::NeedsRepair { reason } if reason.contains(RUNTIME_DLL)
    ));

    install.tools.fail_verify.set(false);
    install.tools.forget_calls();
    let report = install.set_up();
    assert!(report.converted);
    assert_eq!((report.textures_baked, report.textures_kept), (0, 5));
    assert_eq!(install.tools.started("ttpf-bake"), 0);
    assert_eq!(install.tools.started("verify-pack"), 0);
    assert_eq!(PACKS.map(|name| modified(&install.pack(name))), packs);
    assert_eq!(
        fs::read(install.root.join(RUNTIME_DLL)).unwrap(),
        b"runtime 2"
    );
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn a_replaced_or_edited_installed_file_needs_repair_and_is_reconverted() {
    for name in [NATIVE_EXE, HAL_DLL, RUNTIME_DLL, MANIFEST_FILE] {
        let install = Install::new();
        install.set_up();
        let good = fs::read(install.root.join(name)).unwrap();
        put(&install.root.join(name), "replaced");
        let SetupStatus::NeedsRepair { reason } = setup_status(&install.root) else {
            panic!("{name}")
        };
        assert!(
            reason.contains(name) && reason.contains("run setup again"),
            "{reason}"
        );
        assert!(install.set_up().converted, "{name}");
        assert_eq!(fs::read(install.root.join(name)).unwrap(), good, "{name}");
    }
}

#[test]
fn a_crash_while_publishing_is_undone_on_the_next_run() {
    let install = Install::new();
    install.set_up();
    let before = install.published();
    for published in 0..=2 {
        let staging = install.root.join(".moonshot-staging");
        let mut journal = install.journal();
        journal.pending = Some(PendingPublish {
            staging: ".moonshot-staging".into(),
            target: String::new(),
            files: [(NATIVE_EXE, true), ("added.bin", false)]
                .map(|(name, replaces)| PendingFile {
                    name: name.into(),
                    replaces,
                })
                .into(),
        });
        journal.save(&install.root).unwrap();
        if published > 0 {
            put(&staging.join("old").join(NATIVE_EXE), &before[NATIVE_EXE]);
            put(&install.root.join(NATIVE_EXE), "half published");
        }
        if published > 1 {
            put(&install.root.join("added.bin"), "new");
        }
        assert!(check_ready(&install.root).is_err());
        assert!(matches!(
            setup_status(&install.root),
            SetupStatus::Incomplete { .. }
        ));
        assert!(!install.set_up().converted, "{published}");
        assert_eq!(install.published(), before, "{published}");
        assert_no_leftovers(&install);
    }
}

#[test]
fn a_damaged_texture_pack_is_rejected_and_baked_again() {
    let install = Install::new();
    install.tools.write_damaged_pack.set(Some("c.txp"));
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("data/c.txp") && message.contains("BLAKE3 mismatch"),
        "{message}"
    );
    assert!(!install.pack("data/c.txp").exists());
    assert_eq!(install.journal().textures.verified.len(), 2);
    install.tools.write_damaged_pack.set(None);
    install.tools.forget_calls();
    let report = install.set_up();
    assert_eq!((report.textures_baked, report.textures_kept), (1, 4));
    assert_eq!(install.tools.started("verify-pack"), 3);
}

#[test]
fn a_pack_survives_verifier_start_failure_and_abnormal_exit() {
    struct FailedVerifier<'a> {
        tools: &'a FakeTools,
        exit: Option<ToolExit>,
    }

    impl ToolRunner for FailedVerifier<'_> {
        fn run(
            &self,
            command: &ToolCommand,
            cancel: &std::sync::atomic::AtomicBool,
            on_line: &mut dyn FnMut(ToolStream, &str),
        ) -> Result<ToolExit> {
            if command.args.first().is_some_and(|arg| arg == "verify-pack") {
                return self.exit.ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::NotFound, "cannot start verifier")
                        .into()
                });
            }
            self.tools.run(command, cancel, on_line)
        }
    }

    for exit in [
        None,
        Some(ToolExit { code: None }),
        Some(ToolExit { code: Some(101) }),
        Some(ToolExit {
            code: Some(0xc0000017_u32 as i32),
        }),
    ] {
        let install = Install::new();
        let runner = FailedVerifier {
            tools: &install.tools,
            exit,
        };
        let error = run_setup(
            &install.request(),
            &runner,
            &install.tools.cancel,
            &mut |_| {},
        )
        .unwrap_err();
        if exit.is_none() {
            assert_eq!(
                error.downcast_ref::<std::io::Error>().unwrap().kind(),
                std::io::ErrorKind::NotFound
            );
        } else {
            assert!(error.to_string().contains("stopped with"));
        }
        assert!(install.pack(PACKS[0]).is_file());
        let report = install.set_up();
        assert_eq!((report.textures_baked, report.textures_kept), (0, 5));
    }
}

#[test]
fn a_deleted_or_changed_pack_and_a_changed_archive_are_noticed() {
    let install = Install::new();
    install.set_up();
    fs::remove_file(install.pack(PACKS[4])).unwrap();
    assert_eq!(install.set_up().textures_baked, 1);
    put(&install.pack(PACKS[0]), "txp stale content");
    assert_eq!(install.set_up().textures_baked, 1);
    put(&install.source.join(ARCHIVES[3]), "updated archive bytes");
    install.tools.forget_calls();
    let report = install.set_up();
    assert!(!report.converted);
    assert_eq!((report.textures_baked, report.textures_kept), (1, 4));
    assert_eq!(install.tools.started("verify-pack"), 1);
}

#[test]
fn local_shader_mode_bakes_verifies_and_records_the_pack() {
    let install = Install::new();
    let request = install.local_baker();
    let ShaderMode::LocalBaker {
        profile,
        tune_table: Some(tune_table),
        catalog: Some(catalog),
    } = &request.shader_mode
    else {
        panic!()
    };
    let (report, events) = install.set_up_with(&request);
    assert!(report.unwrap().shaders_baked);
    assert!(events.iter().all(|event| event.step_total == 7));
    let staging = install.root.join(CACHE_DIR).join(".moonshot-staging");
    let (rpf, exe) = (
        install.source.join(SOURCE_SHADERS),
        install.source.join(SOURCE_EXE),
    );
    assert_eq!(
        install.tools.last(Tool::ShaderBaker, "bake"),
        [
            "bake",
            "--rpf",
            text(&rpf),
            "--out",
            text(&staging.join("new").join("shaders")),
            "--summary-out",
            text(&staging.join("shader-bake.json")),
            "--exe",
            text(&exe),
            "--profile",
            profile,
            "--tune-table",
            text(tune_table),
            "--catalog",
            text(catalog),
        ]
    );
    assert_eq!(
        install.tools.last(Tool::ShaderBaker, "verify"),
        [
            "verify",
            "--pack",
            text(&install.root.join("cache/baked").join("shaders")),
            "--sample-rpf",
            text(&rpf),
            "--exe",
            text(&exe),
            "--profile",
            profile,
            "--tune-table",
            text(tune_table),
            "--catalog",
            text(catalog),
            "--compiler-free",
        ]
    );
    let Some(ShaderRecord::LocalPack { pack, .. }) = install.journal().shaders else {
        panic!()
    };
    let data = shader_pack_dir(&install.root).join(SHADER_PACK_FILES[0]);
    assert_eq!(pack.data_sha256, sha256_file(&data).unwrap());
    assert_eq!((pack.pack_entries, pack.build_digest.as_str()), (6, "b1"));
    let ready = check_ready(&install.root).unwrap();
    let ReadyShaders::LocalPack(ready) = ready.shaders else {
        panic!()
    };
    assert_eq!(ready.cache_dir, install.root.join("cache/baked"));
    assert_eq!(ready.switches["LARP_TEST_SWITCH"], "7");
    assert_eq!(ready.tune_table.as_ref(), Some(tune_table));
    let progress: Vec<_> = events
        .iter()
        .filter(|event| event.stage == SetupStage::BakingShaders)
        .map(|event| (event.item_current, event.item_total))
        .collect();
    assert_eq!(progress, [(0, 1), (1, 3), (3, 3)]);
    assert_no_leftovers(&install);

    install.tools.forget_calls();
    assert!(!install.set_up_with(&request).0.unwrap().shaders_baked);
    assert_eq!(install.tools.started("bake"), 0);

    put(tune_table, r#"{"changed":true}"#);
    assert!(check_ready(&install.root).is_err());
    assert!(install.set_up_with(&request).0.unwrap().shaders_baked);
}

#[test]
fn a_bad_shader_pack_never_replaces_the_working_one() {
    let install = Install::new();
    let request = install.local_baker();
    install.set_up_with(&request).0.unwrap();
    let before = install.published();
    let forced = SetupRequest {
        force: true,
        ..request
    };
    let faults: [&dyn Fn(bool); 2] = [&|on| install.tools.fail_shader_verify.set(on), &|on| {
        install.tools.incomplete_shader_bake.set(on)
    }];
    for fault in faults {
        fault(true);
        install.set_up_with(&forced).0.unwrap_err();
        assert_eq!(install.published(), before);
        assert_eq!(setup_status(&install.root), SetupStatus::Ready);
        assert_no_leftovers(&install);
        fault(false);
    }
}

#[test]
fn a_new_runtime_invalidates_the_local_shader_pack_until_it_is_baked_again() {
    let install = Install::new();
    let request = install.local_baker();
    install.set_up_with(&request).0.unwrap();
    put(&install.root.join(TOOLS_DIR).join(RUNTIME_DLL), "runtime 2");
    install.tools.cancel_when_starting.set(Some("bake"));
    install.set_up_with(&request).0.unwrap_err();
    assert_eq!(
        check_ready(&install.root).unwrap().shaders,
        ReadyShaders::RuntimeCompiler
    );
    install.tools.cancel_when_starting.set(None);
    install.tools.cancel.store(false, Ordering::Relaxed);
    let report = install.set_up_with(&request).0.unwrap();
    assert!(report.shaders_baked && !report.converted && report.textures_baked == 0);
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn incomplete_sources_are_named_before_any_tool_starts() {
    for name in [SOURCE_EXE, SOURCE_CONFIG, SOURCE_SHADERS, "common.rpf"] {
        let install = Install::new();
        fs::remove_file(install.source.join(name)).unwrap();
        let error = install.set_up_with(&install.request()).0.unwrap_err();
        let incomplete = error.downcast_ref::<SourceIncomplete>().unwrap();
        assert_eq!(incomplete.missing.len(), 1, "{name}");
        assert!(install.tools.calls.borrow().is_empty());
    }
    let install = Install::new();
    for name in ARCHIVES {
        fs::remove_file(install.source.join(name)).unwrap();
    }
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    assert!(format!("{error}").contains(".ttpf"), "{error}");
    let gone = SetupRequest::new(&install.root, &install.source.join("moved"));
    let error = install.set_up_with(&gone).0.unwrap_err();
    assert!(
        format!("{error}").contains("choose the folder again"),
        "{error}"
    );
}

#[test]
fn source_inventory_counts_nested_archives() {
    let install = Install::new();
    put(&install.source.join("more/deep/x.RPF"), "content");
    put(&install.source.join("more/deep/y.TTPF"), "12345");
    fs::rename(
        install.source.join(SOURCE_CONFIG),
        install.source.join("MICROSOFTGAME.Config"),
    )
    .unwrap();
    let source = inspect_source(&install.source).unwrap();
    assert_eq!(source.content_archives, 2);
    assert_eq!(source.texture_archives.len(), 6);
    let expected: usize = ARCHIVES
        .iter()
        .map(|name| "tiled ".len() + name.len())
        .sum();
    assert_eq!(source.texture_bytes, expected as u64 + 5);
}

#[test]
fn missing_tools_and_unsafe_locations_are_refused() {
    for name in [
        CONVERTER,
        PE_TOOL,
        TEXTURE_BAKER,
        SHADER_BAKER,
        HAL_DLL,
        RUNTIME_DLL,
    ] {
        let install = Install::new();
        let request = install.local_baker();
        fs::remove_file(install.root.join(TOOLS_DIR).join(name)).unwrap();
        let error = install.set_up_with(&request).0.unwrap_err();
        assert!(format!("{error}").contains(name), "{error}");
        assert!(install.tools.calls.borrow().is_empty());
    }
    let install = Install::new();
    let inside = install.source.join("install");
    fs::create_dir(&inside).unwrap();
    let request = SetupRequest {
        install_dir: inside,
        ..install.request()
    };
    let error = install.set_up_with(&request).0.unwrap_err();
    assert!(
        format!("{error}").contains("inside the source game folder"),
        "{error}"
    );
}

#[test]
fn shipped_libraries_beside_the_launcher_are_used_when_tools_has_none() {
    let install = Install::new();
    for name in [HAL_DLL, RUNTIME_DLL] {
        fs::rename(
            install.root.join(TOOLS_DIR).join(name),
            install.root.join(name),
        )
        .unwrap();
    }
    fs::copy(
        install.root.join(HAL_DLL),
        install.root.join(TOOLS_DIR).join("copy.json"),
    )
    .unwrap();
    let request = install.request();
    assert_eq!(request.runtime_dll, install.root.join(RUNTIME_DLL));
    install.tools.cancel_when_starting.set(Some("convert"));
    install.set_up_with(&request).0.unwrap_err();
    let convert = install.tools.last(Tool::Converter, "convert");
    assert_eq!(
        convert[convert.len() - 2..],
        ["--hal-dll", text(&install.root.join(HAL_DLL))]
    );
}

#[test]
fn setup_does_not_run_twice_or_publish_over_a_running_launch() {
    let install = Install::new();
    let held = lock(&install.root, SETUP_LOCK).unwrap();
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    assert!(format!("{error}").contains("already running"));
    drop(held);
    let held = lock(&install.root, START_LOCK).unwrap();
    let error = install.set_up_with(&install.request()).0.unwrap_err();
    assert!(format!("{error}").contains("Close it"), "{error}");
    assert!(!install.root.join(NATIVE_EXE).exists());
    assert_no_leftovers(&install);
    drop(held);
    install.set_up();
}

#[test]
fn an_unreadable_journal_is_rebuilt_from_a_fresh_verified_setup() {
    let install = Install::new();
    install.set_up();
    put(&install.root.join(JOURNAL_FILE), "{ torn");
    let SetupStatus::NeedsRepair { reason } = setup_status(&install.root) else {
        panic!()
    };
    assert!(reason.contains(JOURNAL_FILE), "{reason}");
    let report = install.set_up();
    assert!(report.converted);
    assert_eq!(report.textures_kept, 5);
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn manifests_cannot_publish_outside_the_installation() {
    let install = Install::new();
    install.set_up();
    let raw = fs::read_to_string(install.root.join(MANIFEST_FILE)).unwrap();
    for name in [
        "../escape.dll",
        "/escape.dll",
        "C:/escape.dll",
        "a\\\\b.dll",
    ] {
        let raw = raw.replace("static_byte_patches.json", name);
        put(&install.root.join(MANIFEST_FILE), &raw);
        put(
            &install.root.join(MANIFEST_SHA_FILE),
            sha256_file(&install.root.join(MANIFEST_FILE)).unwrap(),
        );
        let error = NativeManifest::load(&install.root).unwrap_err();
        assert!(format!("{error}").contains("file list"), "{name}: {error}");
    }
}

#[test]
fn an_install_converted_without_the_launcher_is_still_recognised() {
    let install = Install::new();
    install.set_up();
    fs::remove_file(install.root.join(JOURNAL_FILE)).unwrap();
    let ready = check_ready(&install.root).unwrap();
    assert_eq!(ready.shaders, ReadyShaders::RuntimeCompiler);
    assert_eq!(
        launch_source(&install.root, &ready).unwrap().dir,
        install.source
    );
    let layout = inspect_layout(&install.root);
    assert!(layout.is_converted() && layout.can_convert() && layout.shader_baker);
    assert_eq!(layout.textures.packs.len(), 5);
}

#[test]
fn shipped_text_uses_neutral_names() {
    let banned = [
        ["g", "ta"].concat(),
        ["rock", "star"].concat(),
        ["take", "-two"].concat(),
        ["grand ", "theft"].concat(),
        ["LARP_", "OWNED"].concat().to_ascii_lowercase(),
    ];
    for source in [
        include_str!("../native_setup.rs"),
        include_str!("journal.rs"),
        include_str!("layout.rs"),
        include_str!("publish.rs"),
        include_str!("ready.rs"),
        include_str!("runner.rs"),
        include_str!("steps.rs"),
    ] {
        let source = source.to_ascii_lowercase();
        for word in &banned {
            assert!(!source.contains(word.as_str()), "{word}");
        }
    }
}

#[test]
fn source_files_accepts_retail_game_scarlett_master_exe() {
    let install = Install::new();
    let retail_exe = install.source.join(RETAIL_SOURCE_EXE);
    fs::rename(install.source.join(SOURCE_EXE), &retail_exe).unwrap();
    let found = source_files(&install.source).unwrap();
    assert_eq!(found.dir, install.source);
    assert_eq!(found.exe, retail_exe);

    let report = install.set_up();
    assert!(report.converted);
    let convert = install.tools.last(Tool::Converter, "convert");
    let flag_pos = convert.iter().position(|arg| arg == "--title-exe").unwrap();
    assert_eq!(convert[flag_pos + 1], text(&retail_exe));
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn source_files_accepts_scarlett_exe() {
    let install = Install::new();
    let found = source_files(&install.source).unwrap();
    assert_eq!(found.dir, install.source);
    assert_eq!(found.exe, install.source.join(SOURCE_EXE));
}

#[test]
fn source_files_uses_microsoft_game_config_executable_name() {
    let install = Install::new();
    fs::remove_file(install.source.join(SOURCE_EXE)).unwrap();
    let custom_exe = install.source.join("custom_title_master.exe");
    put(&custom_exe, "custom title code");
    put(
        &install.source.join(SOURCE_CONFIG),
        r#"<Game><!-- <Executable Name="ignored.exe" /> --><ExecutableList><Executable Name="CUSTOM_TITLE_MASTER.EXE" Id="Game" /></ExecutableList></Game>"#,
    );
    let found = source_files(&install.source).unwrap();
    assert_eq!(found.dir, install.source);
    assert_eq!(found.exe, custom_exe);

    let report = install.set_up();
    assert!(report.converted);
    let convert = install.tools.last(Tool::Converter, "convert");
    let flag_pos = convert.iter().position(|arg| arg == "--title-exe").unwrap();
    assert_eq!(convert[flag_pos + 1], text(&custom_exe));
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn source_files_resolves_single_outer_wrapper_folder() {
    let install = Install::new();
    let outer = install.source.parent().unwrap().join("OuterReleaseWrapper");
    let inner = outer.join("Content");
    fs::create_dir_all(&outer).unwrap();
    fs::rename(&install.source, &inner).unwrap();
    fs::rename(inner.join(SOURCE_EXE), inner.join(RETAIL_SOURCE_EXE)).unwrap();
    put(&outer.join("Docs/readme.txt"), "notes");

    let found = source_files(&outer).unwrap();
    assert_eq!(found.dir, inner);
    assert_eq!(found.exe, inner.join(RETAIL_SOURCE_EXE));
    assert_eq!(found.shaders, inner.join(SOURCE_SHADERS));

    let title = inspect_source(&outer).unwrap();
    assert_eq!(title.dir, inner);
    assert_eq!(title.exe, inner.join(RETAIL_SOURCE_EXE));

    let request = SetupRequest::new(&install.root, &outer);
    let report = install.set_up_with(&request).0.unwrap();
    assert!(report.converted);
    let convert = install.tools.last(Tool::Converter, "convert");
    let dir_pos = convert.iter().position(|arg| arg == "--game-dir").unwrap();
    assert_eq!(convert[dir_pos + 1], text(&inner));
    let exe_pos = convert.iter().position(|arg| arg == "--title-exe").unwrap();
    assert_eq!(convert[exe_pos + 1], text(&inner.join(RETAIL_SOURCE_EXE)));
    assert_eq!(install.journal().source.as_ref().unwrap().dir, inner);
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

fn text_files_and_packs(install: &Install) -> Vec<(String, Vec<u8>)> {
    install
        .published()
        .into_iter()
        .filter(|(name, _)| !name.starts_with("cache/"))
        .collect()
}

fn bakes(install: &Install) -> [usize; 3] {
    ["convert", "ttpf-bake", "bake"].map(|action| install.tools.started(action))
}

#[test]
fn an_unconfigured_setup_plays_with_the_runtime_compiler() {
    let install = Install::new();
    let request = install.request();
    assert_eq!(ShaderMode::default(), ShaderMode::RuntimeCompiler);
    assert_eq!(request.shader_mode, ShaderMode::RuntimeCompiler);
    fs::remove_file(install.root.join(TOOLS_DIR).join(SHADER_BAKER)).unwrap();
    let report =
        prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    assert!(report.converted && !report.shaders_baked);
    assert_eq!(bakes(&install), [1, 0, 0]);
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
    assert_eq!(
        check_ready(&install.root).unwrap().shaders,
        ReadyShaders::RuntimeCompiler
    );
}

#[test]
fn an_older_shader_pack_is_dropped_without_converting_or_baking_again() {
    let install = Install::new();
    install.leave_an_older_shader_pack();
    let root = &install.root;
    let kept = text_files_and_packs(&install);
    assert_eq!(setup_status(root), SetupStatus::Ready);
    assert_eq!(
        check_ready(root).unwrap().shaders,
        ReadyShaders::RuntimeCompiler
    );
    assert!(settled(|| retire_legacy_shaders(root)).unwrap());
    let old = converter_pack_dir(root);
    assert!(
        SHADER_PACK_FILES
            .iter()
            .all(|name| !old.join(name).exists())
    );
    let journal = install.journal();
    assert_eq!(journal.shaders, Some(ShaderRecord::RuntimeCompiler));
    assert_eq!(journal.requested_shader_mode, ShaderMode::RuntimeCompiler);
    assert_eq!(setup_status(root), SetupStatus::Ready);
    assert_eq!(text_files_and_packs(&install), kept);
    assert_eq!(bakes(&install), [0, 0, 0]);
    assert!(!settled(|| retire_legacy_shaders(root)).unwrap());

    let report = install.set_up_with(&install.local_baker()).0.unwrap();
    assert!(report.shaders_baked && !report.converted);
    assert_eq!((report.textures_baked, report.textures_kept), (0, 5));
    assert_eq!(bakes(&install), [0, 0, 1]);
    assert_eq!(
        pack_format(&shader_pack_dir(root)).unwrap(),
        PackFormat::Bindless
    );
    assert!(!settled(|| retire_legacy_shaders(root)).unwrap());
    assert!(matches!(
        check_ready(root).unwrap().shaders,
        ReadyShaders::LocalPack(_)
    ));
}

#[test]
fn choosing_the_runtime_compiler_over_an_older_pack_repeats_no_work() {
    let install = Install::new();
    install.leave_an_older_shader_pack();
    let kept = text_files_and_packs(&install);
    let report = install.set_up();
    assert!(!report.converted && !report.shaders_baked);
    assert_eq!((report.textures_baked, report.textures_kept), (0, 5));
    assert_eq!(bakes(&install), [0, 0, 0]);
    assert_eq!(text_files_and_packs(&install), kept);
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
}

#[test]
fn a_bake_the_earlier_launcher_never_finished_leaves_a_playable_install() {
    let install = Install::new();
    let request = install.request();
    prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    let mut journal = install.journal();
    journal.shaders = None;
    journal.completed_unix = None;
    journal.requested_shader_mode = install.local_baker().shader_mode;
    journal.save(&install.root).unwrap();
    install.tools.forget_calls();
    assert_eq!(setup_status(&install.root), SetupStatus::Ready);
    assert_eq!(
        check_ready(&install.root).unwrap().shaders,
        ReadyShaders::RuntimeCompiler
    );
    prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {}).unwrap();
    assert_eq!(bakes(&install), [0, 0, 0]);
}

#[test]
fn a_first_bake_that_fails_still_leaves_a_playable_install() {
    let faults: [fn(&FakeTools); 4] = [
        |tools| tools.fail_shader_verify.set(true),
        |tools| tools.incomplete_shader_bake.set(true),
        |tools| tools.older_shader_tool.set(true),
        |tools| tools.cancel_when_starting.set(Some("bake")),
    ];
    for fault in faults {
        let install = Install::new();
        fault(&install.tools);
        install.set_up_with(&install.local_baker()).0.unwrap_err();
        assert_eq!(setup_status(&install.root), SetupStatus::Ready);
        assert_eq!(
            check_ready(&install.root).unwrap().shaders,
            ReadyShaders::RuntimeCompiler
        );
        let published = shader_pack_dir(&install.root);
        assert!(
            SHADER_PACK_FILES
                .iter()
                .all(|name| !published.join(name).exists())
        );
        assert_no_leftovers(&install);
    }
}

#[test]
fn pack_formats_are_read_from_the_records() {
    let dir = tempfile::tempdir().unwrap();
    let format = |tags: &[&[u8; 4]]| {
        put_pack(dir.path(), tags, "record");
        pack_format(dir.path()).unwrap()
    };
    for (tags, expected) in [
        (&[b"VPC9"][..], PackFormat::Bindless),
        (&[b"PCL9"], PackFormat::Bindless),
        (&[b"VPC6"], PackFormat::Legacy),
        (&[b"PCA6"], PackFormat::Legacy),
        (&[b"PCL6"], PackFormat::Legacy),
        (&[b"VPC6", b"VPC9"], PackFormat::Bindless),
        (
            &[b"VSH4", b"\x01\x02\x03\x04", b"PCA9"],
            PackFormat::Bindless,
        ),
        (&[b"\x01\x02\x03\x04", b"VSH4"], PackFormat::Legacy),
        (&[b"VSH3"], PackFormat::Legacy),
        (&[b"\x01\x02\x03\x04"], PackFormat::Unknown),
        (&[], PackFormat::Unknown),
    ] {
        assert_eq!(format(tags), expected, "{tags:?}");
    }
    format(&[b"VSH4"]);
    let [data, index] = SHADER_PACK_FILES.map(|name| dir.path().join(name));
    fs::write(&data, b"cut").unwrap();
    assert_eq!(pack_format(dir.path()).unwrap(), PackFormat::Unknown);
    fs::write(&index, b"something else").unwrap();
    assert_eq!(pack_format(dir.path()).unwrap(), PackFormat::Unknown);
    fs::remove_file(&index).unwrap();
    assert!(pack_format(dir.path()).is_err());
}

#[test]
fn only_older_records_are_removed_from_an_install() {
    let install = Install::new();
    install.set_up();
    let dir = converter_pack_dir(&install.root);
    for tags in [&[b"VPC9"][..], &[b"VSH4", b"VPC9"], &[b"ZZZZ"]] {
        put_pack(&dir, tags, "kept");
        let before = install.published();
        assert!(!settled(|| retire_legacy_shaders(&install.root)).unwrap());
        assert_eq!(install.published(), before);
    }
    for tag in [b"VSH4", b"VPC6"] {
        put_pack(&dir, &[tag], "dropped");
        assert!(settled(|| retire_legacy_shaders(&install.root)).unwrap());
        assert!(!dir.join(SHADER_PACK_FILES[0]).exists());
    }
}

#[test]
fn an_unjournaled_conversion_uses_only_a_pack_the_game_can_read() {
    let install = Install::new();
    install.set_up();
    let root = &install.root;
    fs::remove_file(root.join(JOURNAL_FILE)).unwrap();
    let path = root.join(MANIFEST_FILE);
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["flags"]["skip_shaders"] = false.into();
    let manifest = manifest.to_string();
    put(&path, &manifest);
    put(
        &root.join(MANIFEST_SHA_FILE),
        format!("{}\n", sha256_file(&path).unwrap()),
    );
    let shaders = || recorded_state(root).unwrap().shaders;
    assert_eq!(shaders(), ReadyShaders::RuntimeCompiler);
    put_pack(&converter_pack_dir(root), &[b"VSH4"], "older");
    assert_eq!(shaders(), ReadyShaders::RuntimeCompiler);
    put_pack(&converter_pack_dir(root), &[b"VPC9"], "current");
    let ReadyShaders::LocalPack(pack) = shaders() else {
        panic!()
    };
    assert_eq!(pack.cache_dir, root.join("cache"));
}

#[test]
fn the_shader_tool_gets_the_settings_the_game_starts_with() {
    use larp_settings::lmb_config::LmbConfig;

    let install = Install::new();
    let root = &install.root;
    let request = install.local_baker();
    let settings = |change: &dyn Fn(&mut LmbConfig)| {
        let mut cfg = LmbConfig::default();
        change(&mut cfg);
        settled(|| store::save_lmb(root, &cfg, "test")).unwrap();
        let baked = install.set_up_with(&request).0.unwrap().shaders_baked;
        let flags = ["bake", "verify"].map(|action| {
            let args = install.tools.last(Tool::ShaderBaker, action);
            args.into_iter()
                .filter(|arg| {
                    ["--hdr", "--no-aniso16", "--switch"].contains(&arg.as_str())
                        || arg.starts_with("LARP_")
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(flags[0], flags[1]);
        (baked, flags[0].join(" "))
    };
    assert_eq!(settings(&|_| {}), (true, String::new()));
    assert_eq!(
        settings(&|cfg| cfg.ui.reduce_motion = true),
        (false, String::new())
    );
    assert_eq!(
        settings(&|cfg| {
            cfg.display.hdr = true;
            cfg.graphics.aniso_16 = false;
        }),
        (true, "--hdr --no-aniso16".into())
    );
    assert_eq!(
        settings(&|cfg| {
            cfg.display.hdr = true;
            cfg.display.hdr_tonemap = "off".into();
        }),
        (true, String::new())
    );
    assert_eq!(
        settings(&|cfg| {
            for (key, value) in [("LARP_HDR", "1"), ("larp_shader_d2", "0"), ("OTHER", "1")] {
                cfg.overrides.insert(key.into(), value.into());
            }
        }),
        (true, "--hdr --switch LARP_SHADER_D2=0".into())
    );
}

#[test]
fn the_tune_table_beside_the_game_is_baked_in() {
    let install = Install::new();
    let table = install.root.join("shader_tune_table.json");
    put(&table, "{}");
    let request = SetupRequest {
        shader_mode: ShaderMode::LocalBaker {
            profile: "auto".into(),
            tune_table: None,
            catalog: None,
        },
        ..install.request()
    };
    install.set_up_with(&request).0.unwrap();
    for action in ["bake", "verify"] {
        let args = install.tools.last(Tool::ShaderBaker, action);
        let at = args.iter().position(|arg| arg == "--tune-table").unwrap();
        assert_eq!(args[at + 1], text(&table));
    }
    put(&table, r#"{"changed":true}"#);
    assert!(install.set_up_with(&request).0.unwrap().shaders_baked);
}

fn install_with_unrecorded_packs(count: usize) -> Install {
    let install = Install::new();
    for name in ARCHIVES {
        fs::remove_file(install.source.join(name)).unwrap();
    }
    for index in 0..count {
        put(
            &install.source.join(format!("sub/{index:02}.ttpf")),
            format!("tiled {index}"),
        );
    }
    install.set_up();
    let mut journal = install.journal();
    journal.textures = Default::default();
    journal.save(&install.root).unwrap();
    install.tools.forget_calls();
    install
}

fn bake_with(install: &Install, on_progress: &mut dyn FnMut(SetupProgress)) -> Result<SetupReport> {
    bake_texture_packs(
        &install.request(),
        &install.tools,
        &install.tools.cancel,
        on_progress,
    )
}

#[test]
fn verifying_existing_packs_reports_each_finished_pack_and_resumes_from_there() {
    let install = install_with_unrecorded_packs(57);
    let mut events = Vec::new();
    let error = bake_with(&install, &mut |event| {
        if event.item_current == 22 {
            install
                .tools
                .cancel
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        events.push(event);
    })
    .unwrap_err();
    assert!(error.is::<SetupCancelled>());
    assert_eq!(
        events
            .iter()
            .map(|event| (event.stage, event.item_current, event.item_total))
            .collect::<Vec<_>>(),
        (0..=22)
            .map(|done| (SetupStage::VerifyingExistingTextures, done, 57))
            .collect::<Vec<_>>()
    );
    assert_eq!(install.journal().textures.verified.len(), 22);

    install
        .tools
        .cancel
        .store(false, std::sync::atomic::Ordering::Relaxed);
    install.tools.forget_calls();
    let mut resumed = Vec::new();
    let report = bake_with(&install, &mut |event| resumed.push(event)).unwrap();
    assert_eq!((report.textures_baked, report.textures_kept), (0, 57));
    assert_eq!(install.tools.started("verify-pack"), 35);
    assert_eq!(
        resumed
            .iter()
            .filter(|event| event.stage == SetupStage::VerifyingExistingTextures)
            .map(|event| event.item_current)
            .collect::<Vec<_>>(),
        (22..=57).collect::<Vec<_>>()
    );
    assert!(
        resumed
            .iter()
            .filter(|event| event.stage == SetupStage::BakingTextures)
            .all(|event| (event.item_current, event.item_total) == (57, 57)
                && event.bytes_done == event.bytes_total)
    );
}

#[test]
fn baking_continues_the_count_left_by_verified_packs() {
    let install = install_with_unrecorded_packs(9);
    for index in [1, 4, 8] {
        fs::remove_file(install.pack(&format!("sub/{index:02}.txp"))).unwrap();
    }
    put(&install.pack("sub/06.txp"), "damaged");
    let mut events = Vec::new();
    let report = bake_with(&install, &mut |event| events.push(event)).unwrap();
    assert_eq!((report.textures_baked, report.textures_kept), (4, 5));
    let counts = |stage| {
        let mut counts: Vec<_> = events
            .iter()
            .filter(|event| event.stage == stage)
            .map(|event| event.item_current)
            .collect();
        counts.dedup();
        counts
    };
    assert_eq!(
        counts(SetupStage::VerifyingExistingTextures),
        [0, 1, 2, 3, 4, 5]
    );
    assert_eq!(counts(SetupStage::BakingTextures), [5, 6, 7, 8, 9]);
}

fn add_package(install: &Install) -> Vec<String> {
    put(&install.root.join(LAUNCHER_EXE), "launcher");
    put(&install.root.join("bin/upscaler/library.dll"), "library");
    let names: Vec<_> = files_under(&install.root)
        .unwrap()
        .iter()
        .map(|path| relative_name(&install.root, path))
        .collect();
    let files: serde_json::Map<_, _> = names
        .iter()
        .map(|name| (name.clone(), serde_json::json!({})))
        .collect();
    put(
        &install.root.join(RELEASE_MANIFEST),
        serde_json::json!({"version": "0.8.3", "files": files}).to_string(),
    );
    names
}

#[test]
fn an_install_equal_to_or_inside_the_source_is_recognised() {
    let install = Install::new();
    let inside = install.source.join("nested/launcher");
    fs::create_dir_all(&inside).unwrap();
    let similar = install.source.with_file_name("Target Title Files 2");
    for (path, expected) in [
        (install.source.clone(), true),
        (install.source.join("nested/.."), true),
        (inside, true),
        (install.source.join("not created yet"), true),
        (install.root.clone(), false),
        (similar, false),
        (install.source.parent().unwrap().to_owned(), false),
    ] {
        assert_eq!(
            install_is_inside_source(&path, &install.source),
            expected,
            "{}",
            path.display()
        );
    }
}

#[test]
fn the_suggested_install_is_a_free_sibling_and_receives_only_the_package() {
    let install = Install::new();
    assert_eq!(suggested_install(&install.root, &install.source), None);
    let names = add_package(&install);
    put(&install.root.join("personal.txt"), "not packaged");
    let drive = install.source.parent().unwrap();
    let first = drive.join(SUGGESTED_INSTALL);
    let suggest = || suggested_install(&install.root, &install.source);
    assert_eq!(suggest(), Some(first.clone()));
    fs::create_dir(&first).unwrap();
    assert_eq!(suggest(), Some(first.clone()));
    put(&first.join("other.txt"), "someone else's");
    let second = drive.join(format!("{SUGGESTED_INSTALL}-2"));
    assert_eq!(suggest(), Some(second.clone()));

    let copy = |target: &Path| copy_install(&install.root, &install.source, target, &mut |_| {});
    assert!(
        copy(&first)
            .unwrap_err()
            .to_string()
            .contains("empty folder")
    );
    assert_eq!(
        fs::read(first.join("other.txt")).unwrap(),
        b"someone else's"
    );
    assert!(
        copy(&install.source.join("inner"))
            .unwrap_err()
            .to_string()
            .contains("outside the source game folder")
    );
    assert!(!install.source.join("inner").exists());

    assert_eq!(copy(&second).unwrap(), second.join(LAUNCHER_EXE));
    for name in names.iter().map(String::as_str).chain([RELEASE_MANIFEST]) {
        assert_eq!(
            fs::read(second.join(name)).unwrap(),
            fs::read(install.root.join(name)).unwrap(),
            "{name}"
        );
    }
    assert!(!second.join("personal.txt").exists());
    assert_eq!(
        store::load_lmb(&second).unwrap().meta.game_dir,
        text(&install.source)
    );
    assert_eq!(fs::read_dir(drive).unwrap().count(), 3);
    assert_eq!(
        suggest(),
        Some(drive.join(format!("{SUGGESTED_INSTALL}-3")))
    );
    assert!(
        copy(&second)
            .unwrap_err()
            .to_string()
            .contains("empty folder")
    );

    fs::remove_file(install.root.join("bin/upscaler/library.dll")).unwrap();
    assert_eq!(suggest(), None);
    let third = drive.join("third");
    let error = copy(&third).unwrap_err().to_string();
    assert!(error.contains("bin/upscaler/library.dll"), "{error}");
    assert_eq!(fs::read_dir(drive).unwrap().count(), 3);
}

fn contents(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<_> = files_under(dir)
        .unwrap()
        .iter()
        .map(|path| (relative_name(dir, path), fs::read(path).unwrap()))
        .collect();
    files.sort();
    files
}

#[test]
fn relocation_never_touches_a_folder_it_did_not_create() {
    let install = Install::new();
    add_package(&install);
    let drive = install.source.parent().unwrap().to_owned();
    let target = drive.join("Moved");
    let source = drive.join("Moved.moonshot-staging");
    fs::rename(&install.source, &source).unwrap();
    let bystander = drive.join(format!("{SUGGESTED_INSTALL}.moonshot-staging"));
    put(&bystander.join("nested/keep.txt"), "someone else's");
    let before = [contents(&source), contents(&bystander)];
    assert!(before.iter().all(|files| !files.is_empty()));
    let entries = || fs::read_dir(&drive).unwrap().count();
    let copy = |target: &Path| copy_install(&install.root, &source, target, &mut |_| {});
    let start = entries();

    assert_eq!(copy(&target).unwrap(), target.join(LAUNCHER_EXE));
    assert_eq!(
        store::load_lmb(&target).unwrap().meta.game_dir,
        text(&source)
    );
    let suggested = suggested_install(&install.root, &source).unwrap();
    assert_eq!(suggested, drive.join(SUGGESTED_INSTALL));
    assert_eq!(copy(&suggested).unwrap(), suggested.join(LAUNCHER_EXE));
    assert_eq!([contents(&source), contents(&bystander)], before);
    assert_eq!(entries(), start + 2);

    fs::remove_dir_all(&target).unwrap();
    fs::remove_file(install.root.join("bin/upscaler/library.dll")).unwrap();
    assert!(copy(&target).is_err());
    assert_eq!([contents(&source), contents(&bystander)], before);
    assert_eq!(entries(), start + 1);
}

#[test]
fn relocation_keeps_the_settings_and_source_and_leaves_an_earlier_copy_alone() {
    let install = Install::new();
    add_package(&install);
    let drive = install.source.parent().unwrap();
    let copy = |target: &Path| copy_install(&install.root, &install.source, target, &mut |_| {});
    let saved = |tier: &str, game_dir: &str| {
        let mut cfg = store::load_lmb(&install.root).unwrap();
        cfg.graphics.prewarm_tier = tier.into();
        cfg.meta.game_dir = game_dir.into();
        store::save_lmb(&install.root, &cfg, "test").unwrap();
        cfg
    };
    saved("smart", "");
    let earlier = suggested_install(&install.root, &install.source).unwrap();
    copy(&earlier).unwrap();
    let before = contents(&earlier);

    let mut expected = saved("full", "an older source");
    expected.meta.game_dir = text(&install.source).into();
    let fresh = suggested_install(&install.root, &install.source).unwrap();
    assert_eq!(fresh, drive.join(format!("{SUGGESTED_INSTALL}-2")));
    copy(&fresh).unwrap();
    assert_eq!(
        store::load_lmb(&fresh).unwrap().document(),
        expected.document()
    );
    assert_eq!(contents(&earlier), before);
}
