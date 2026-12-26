#![cfg_attr(windows, windows_subsystem = "windows")]
mod gui;
#[cfg(windows)]
mod window;
use anyhow::{Context, Result, bail, ensure};
use larp_launcher::{
    atomic, clean, discover, large_pages, launch, nv_heap, pagefile, report, steam_shortcut, store,
};
use larp_settings::{Map, conflicts::*, legacy, pacing::*, store::Ini};
use std::{env, fs, path::Path, process::ExitCode};
#[derive(Debug)]
struct GameStart;
impl std::fmt::Display for GameStart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Failed to launch the game process")
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Gui,
    HardwareJson,
    NativePreflightJson,
    Play {
        hardware: Option<String>,
        profile: Option<String>,
        force_v3: bool,
    },
    SelfTest,
    SteamTest(String),
    ReportTest(String),
    Report,
    AddSteam {
        steam: String,
        account: String,
    },
    GuiSmoke(String),
    Inventory,
    CheckUpdate {
        json: bool,
        channel: Option<String>,
    },
    GrantLargePages {
        sid: String,
    },
    FixPagefile,
}

fn parse_cli_args(args: &[&str]) -> Result<CliAction> {
    if args.is_empty() {
        return Ok(CliAction::Gui);
    }
    match args {
        ["--hardware-json"] => return Ok(CliAction::HardwareJson),
        ["--native-preflight-json"] => return Ok(CliAction::NativePreflightJson),
        ["--self-test", "--fixture", "v0.6.0", "--no-spawn"] | ["--self-test"] => {
            return Ok(CliAction::SelfTest);
        }
        ["--steam-test", dir] => return Ok(CliAction::SteamTest((*dir).into())),
        ["--report-test", dir] => return Ok(CliAction::ReportTest((*dir).into())),
        ["--report"] => return Ok(CliAction::Report),
        ["--add-steam", steam, account] => {
            return Ok(CliAction::AddSteam {
                steam: (*steam).into(),
                account: (*account).into(),
            });
        }
        ["--gui-smoke", dir] => return Ok(CliAction::GuiSmoke((*dir).into())),
        ["--inventory"] => return Ok(CliAction::Inventory),
        ["--grant-large-pages", sid] => {
            ensure!(
                large_pages::is_valid_sid(sid),
                "invalid Windows SID for --grant-large-pages"
            );
            return Ok(CliAction::GrantLargePages { sid: (*sid).into() });
        }
        [pagefile::CLI_FLAG] => return Ok(CliAction::FixPagefile),
        _ => {}
    }

    if args.first() == Some(&"--check-update") {
        let mut json = false;
        let mut channel = None;
        let mut idx = 1;
        while idx < args.len() {
            match args[idx] {
                "--json" => {
                    json = true;
                    idx += 1;
                }
                "--channel" => {
                    let val = args
                        .get(idx + 1)
                        .context("expected channel (auto|stable|experimental) after --channel")?;
                    channel = Some((*val).to_string());
                    idx += 2;
                }
                other => {
                    bail!(
                        "unexpected argument '{other}' after --check-update; expected [--json] [--channel auto|stable|experimental]"
                    );
                }
            }
        }
        return Ok(CliAction::CheckUpdate { json, channel });
    }

    // Flexible --play parser supporting:
    //   --play
    //   --play --profile "PS5 Pro"
    //   --profile "Series S" --play --force-v3
    //   --play --hardware <json> [--force-v3]
    let mut play = false;
    let mut hardware = None;
    let mut profile = None;
    let mut force_v3 = false;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--play" => {
                play = true;
                i += 1;
            }
            "--force-v3" => {
                force_v3 = true;
                i += 1;
            }
            "--hardware" => {
                let val = args
                    .get(i + 1)
                    .context("expected JSON value after --hardware")?;
                hardware = Some((*val).to_string());
                i += 2;
            }
            "--profile" => {
                let val = args
                    .get(i + 1)
                    .context("expected profile name after --profile")?;
                profile = Some((*val).to_string());
                i += 2;
            }
            other => {
                bail!(
                    "unexpected argument '{other}'; expected --play [--profile NAME] [--force-v3], --inventory, --report, --add-steam ROOT ACCOUNT, --self-test, --steam-test DIR, or --report-test DIR"
                );
            }
        }
    }
    if play || force_v3 || profile.is_some() {
        ensure!(play, "--profile / --force-v3 requires --play");
        return Ok(CliAction::Play {
            hardware,
            profile,
            force_v3,
        });
    }
    bail!(
        "expected --play [--profile NAME] [--force-v3], --inventory, --report, --add-steam ROOT ACCOUNT, --self-test, --steam-test DIR, or --report-test DIR"
    )
}

fn self_test() -> Result<()> {
    larp_launcher::frontier::matrix()?;
    let l = legacy::load()?;
    ensure!(
        l.index.files["bin/larp.exe"] == legacy::V06_V3
            && l.index.files["bin/larp-znver5.exe"] == legacy::V06_ZEN
    );
    ensure!(legacy::identify(legacy::V06, "larp.exe", "fork").is_none());
    ensure!(
        legacy::check_engine_version("v0.9.0").native_series() == Some((0, 9))
            && legacy::load_for("v0.9.0").is_ok()
            && legacy::load_for("v0.8.0").is_ok()
            && legacy::load_for("v0.7.0").is_ok()
            && legacy::load_for("v0.10.0").is_err()
    );
    let mut v = Values::from([
        ("frame_generator".into(), "skodar".into()),
        ("streamline".into(), "on".into()),
    ]);
    let orig = v.clone();
    let p = solve(&l.catalog, &l.rules, &v, &Map::new(), &Default::default())?;
    p.apply(&mut v, false)?;
    ensure!(v["streamline"] == "off");
    p.apply(&mut v, true)?;
    ensure!(v == orig);
    let cap = resolve_cap(
        CapRequest::Auto,
        Some(Display {
            num: 144,
            den: 1,
            vrr_confirmed_or_assumed: true,
        }),
        Some(2),
        Policy::default(),
    )
    .context("cap")?;
    ensure!(cap.interval_us == 14468);
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let path = dir.join("options.ini");
    let raw = b"\xef\xbb\xbf; note\r\nframe_cap=auto\r\nvsync=off\r\n";
    atomic(&path, raw)?;
    let edits = store::archive_legacy(dir)?;
    store::apply(dir, &edits)?;
    ensure!(
        store::archive_legacy(dir)?.is_empty()
            && Ini::decode(&fs::read(&path)?)?.values("").len() == 1
    );
    let open = || nv_heap::Record::observe(dir, "fixture", "0", "larp.exe", Some(1024), Some(512));
    open()?.decline(dir)?;
    for _ in 0..20 {
        ensure!(open()?.state == nv_heap::State::Declined)
    }
    let args = launch::args(&dir.join(&l.plan.title), "series-x", &Map::new())?;
    ensure!(args[0] == "run" && args[2] == "--execute");
    println!(
        "PASS v0.9.0 runtimes=0.9,0.8,0.7,0.6 semver=unlocked rules={} undo=ok cap144=14468us migration=ok decline=20 matrix=24 spawn=0",
        l.rules.rules.len()
    );
    Ok(())
}
fn report_test(root: &Path) -> Result<()> {
    ensure!(root.file_name().is_some_and(|s| s == "fake-root"));
    let logs = root.join("logs");
    clean(&logs)?;
    fs::create_dir_all(&logs)?;
    let p = logs.join("play.log");
    if !p.try_exists()? {
        atomic(
            &p,
            b"fg_boot base=69 path=R:\\Fixture\\PRIVACY_CANARY\\Game\nexit 0x887A0006\n",
        )?
    }
    let hw = discover::hardware();
    let path = report::build(report::ReportPlan {
        include_save: false,
        version: "",
        root,
        canaries: &["PRIVACY_CANARY"],
        hardware: Some(&hw),
    })?;
    let url = report::issue_url("v0.7.0", 0x887a0006)?;
    ensure!(url.len() <= 1800);
    println!(
        "PASS report file={} bytes={} privacy=ok url_bytes={}",
        path.file_name().unwrap().to_string_lossy(),
        path.metadata()?.len(),
        url.len()
    );
    Ok(())
}
fn native_preflight_json(
    report: larp_launcher::native_preflight::NativePreflightReport,
) -> serde_json::Value {
    use larp_launcher::native_preflight::D3d12Runtime;

    let caps = report.capabilities;
    let gpu = caps.gpu.as_ref();
    let agility_version = match caps.d3d12 {
        D3d12Runtime::Agility { sdk_version } => Some(sdk_version),
        _ => None,
    };
    serde_json::json!({
        "shader_model": gpu.map(|gpu| gpu.shader_model),
        "resource_binding_tier": gpu.map(|gpu| gpu.resource_binding_tier),
        "direct_heap_indexing": gpu.map(|gpu| gpu.direct_heap_indexing),
        "cbv_srv_uav_heap_cap": gpu.map(|gpu| gpu.shader_visible_views),
        "sampler_heap_cap": gpu.map(|gpu| gpu.shader_visible_samplers),
        "gpu_upload_heap_supported": gpu.map(|gpu| gpu.gpu_upload_heap),
        "agility_loaded": agility_version.is_some(),
        "agility_version": agility_version,
        "avx2_v3": caps.cpu.avx2 && caps.cpu.fma && caps.cpu.bmi2
            && caps.cpu.other_missing_v3_features.is_empty(),
        "windows_build": caps.windows,
        "filesystem": caps.install.file_system,
        "free_bytes": caps.install.free_bytes,
        "checks": report.checks,
    })
}

#[cfg(any(windows, test))]
fn claim_gui<T>(guard: T, already_open: bool, focus_existing: impl FnOnce()) -> Option<T> {
    if already_open {
        focus_existing();
        None
    } else {
        Some(guard)
    }
}

#[cfg(any(windows, test))]
fn take_over_window<T>(
    exit_limit: std::time::Duration,
    claim_limit: std::time::Duration,
    previous_exits: impl FnOnce(std::time::Duration) -> Result<bool>,
    mut claim: impl FnMut() -> Result<Option<T>>,
) -> Result<T> {
    ensure!(
        previous_exits(exit_limit)?,
        "The previous launcher window is still finishing its work. Wait for it to close, then open the launcher again"
    );
    let deadline = std::time::Instant::now() + claim_limit;
    loop {
        if let Some(claimed) = claim()? {
            return Ok(claimed);
        }
        ensure!(
            std::time::Instant::now() < deadline,
            "Another launcher window is still open. Close it, then open the launcher again"
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[test]
fn a_restarted_launcher_takes_over_only_after_the_old_one_let_go() -> Result<()> {
    use std::{
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        time::Duration,
    };

    let second = Duration::from_secs(1);
    let window = Arc::new(Mutex::new(()));
    let (held, locked) = mpsc::channel();
    let (exit, exited) = mpsc::channel();
    let parent_gone = Arc::new(AtomicBool::new(false));
    let (slot, gone) = (window.clone(), parent_gone.clone());
    let parent = std::thread::spawn(move || {
        let guard = slot.lock().unwrap();
        held.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        gone.store(true, Ordering::SeqCst);
        exit.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        drop(guard);
    });
    locked.recv()?;
    let mut refused = 0;
    let guard = take_over_window(
        30 * second,
        30 * second,
        |limit| Ok(exited.recv_timeout(limit).is_ok()),
        || {
            assert!(parent_gone.load(Ordering::SeqCst));
            let claimed = window.try_lock().ok();
            refused += usize::from(claimed.is_none());
            Ok(claimed)
        },
    )?;
    assert!(refused > 0);
    drop(guard);
    parent.join().unwrap();

    let busy = take_over_window(second, second, |_| Ok(false), || Ok(Some(())));
    assert!(busy.unwrap_err().to_string().contains("still finishing"));
    let short = Duration::from_millis(120);
    let taken = take_over_window(short, short, |_| Ok(true), || Ok(None::<()>));
    assert!(taken.unwrap_err().to_string().contains("still open"));
    Ok(())
}

#[test]
fn second_gui_focuses_the_first_without_retaining_another_guard() {
    let mut focused = 0;
    assert_eq!(claim_gui(1, false, || focused += 1), Some(1));
    assert_eq!(focused, 0);
    assert_eq!(claim_gui(2, true, || focused += 1), None);
    assert_eq!(focused, 1);
}

fn run() -> Result<()> {
    let exe = env::current_exe()?;
    let root = exe.parent().context("launcher path")?;
    let owned: Vec<_> = env::args().skip(1).collect();
    let refs: Vec<_> = owned.iter().map(String::as_str).collect();
    #[cfg(windows)]
    if let ["--finish-update", pid] = refs.as_slice() {
        let result = larp_launcher::updater::finish_after_exit(root, pid.parse()?);
        if let Err(err) = &result {
            launch::log_failure(root, &format!("Update failed: {err:#}"))?;
        }
        return result;
    }
    let action = parse_cli_args(&refs)?;
    if !matches!(
        action,
        CliAction::GrantLargePages { .. } | CliAction::FixPagefile | CliAction::NativePreflightJson
    ) && larp_launcher::updater::resume_update(root)?
    {
        return Ok(());
    }
    match action {
        CliAction::NativePreflightJson => {
            use larp_launcher::native_preflight::{
                NativePreflightPolicy, NativeProbeRequest, SystemCapabilityProbe,
                run_native_preflight,
            };
            let request = NativeProbeRequest {
                source_dir: root,
                install_dir: root,
                adapter_luid: None,
            };
            let report = run_native_preflight(
                &SystemCapabilityProbe,
                &request,
                &NativePreflightPolicy::default(),
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&native_preflight_json(report))?
            );
            Ok(())
        }
        CliAction::HardwareJson => {
            println!("{}", serde_json::to_string(&discover::hardware())?);
            Ok(())
        }
        CliAction::Play {
            hardware,
            profile,
            force_v3,
        } => {
            match launch::play_with_options(root, hardware.as_deref(), profile.as_deref(), force_v3)
            {
                Ok(code) => std::process::exit(code),
                #[cfg(windows)]
                Err(e)
                    if launch::asks_for_game_folder(
                        &e,
                        env::var_os("LMB_LAUNCHER_PARENT").is_some(),
                    ) =>
                {
                    launch::log_failure(root, &format!("{e:#}"))?;
                    window::run(root)
                }
                Err(e) => Err(e),
            }
        }
        CliAction::SelfTest => self_test(),
        CliAction::SteamTest(dir) => {
            let id = steam_shortcut::fixture(&std::path::absolute(dir)?)?;
            println!("PASS steam appid={id} options=--play entries=1 slots=5 idempotent=ok");
            Ok(())
        }
        CliAction::ReportTest(dir) => report_test(&std::path::absolute(dir)?),
        CliAction::Report => {
            let runtime = report::runtime_canaries(root, &discover::steam_roots());
            let hw = discover::hardware();
            let p = report::build(report::ReportPlan {
                include_save: false,
                version: "",
                root,
                canaries: &runtime.iter().map(String::as_str).collect::<Vec<_>>(),
                hardware: Some(&hw),
            })?;
            println!("{}", p.display());
            Ok(())
        }
        CliAction::AddSteam { steam, account } => {
            let launcher = larp_launcher::current_launcher_exe(root);
            ensure!(
                launcher.is_file(),
                "place the Windows launcher beside this tool"
            );
            let game_dir = discover::game(root, &discover::steam_roots(), &discover::xbox_roots())
                .and_then(|g| g.parent().map(Path::to_path_buf));
            let state_art = larp_launcher::state_dir().ok().map(|b| b.join("art"));
            let art =
                larp_launcher::art::search_dirs(root, game_dir.as_deref(), state_art.as_deref());
            let steam = std::path::absolute(steam)?;
            let id = steam_shortcut::apply(steam_shortcut::Install {
                steam: &steam,
                account: account.parse()?,
                exe: &launcher,
                art: &art,
                proton: cfg!(target_os = "linux"),
            })?;
            println!("Added {id}");
            Ok(())
        }
        CliAction::GuiSmoke(dir) => gui::smoke::run(root, &std::path::absolute(dir)?),
        CliAction::Gui => {
            #[cfg(windows)]
            {
                window::run(root)
            }
            #[cfg(not(windows))]
            {
                self_test()
            }
        }
        CliAction::Inventory => {
            match discover::discover(root) {
                discover::Inventory::Verified(r) => {
                    println!("Verified {} ({})", r.version, r.cpu_variant)
                }
                discover::Inventory::ReadOnly(reason) => println!("Read only: {reason}"),
            };
            println!("{}", serde_json::to_string(&discover::hardware())?);
            Ok(())
        }
        CliAction::CheckUpdate { json, channel } => {
            let out = larp_launcher::updater::run_cli_check(
                root,
                channel.as_deref(),
                &larp_launcher::updater::WinHttpClient,
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                match out.status.as_str() {
                    "update_available" => {
                        println!(
                            "Update available: {} -> {} (channel={}, source={}, url={})",
                            out.installed_version,
                            out.latest_tag.as_deref().unwrap_or("unknown"),
                            out.channel,
                            out.source.as_deref().unwrap_or("unknown"),
                            out.release_url.as_deref().unwrap_or(""),
                        );
                    }
                    "up_to_date" => {
                        println!(
                            "Up to date ({}) [channel={}]",
                            out.installed_version, out.channel
                        );
                    }
                    _ => {
                        println!(
                            "Update check skipped ({}) [channel={}]: {}",
                            out.installed_version,
                            out.channel,
                            out.detail.as_deref().unwrap_or(""),
                        );
                    }
                }
            }
            Ok(())
        }
        CliAction::GrantLargePages { sid } => {
            match large_pages::apply_elevated_grant_exit_code(&sid) {
                0 => Ok(()),
                code => std::process::exit(code as i32),
            }
        }
        CliAction::FixPagefile => match pagefile::apply_elevated_exit_code() {
            0 => Ok(()),
            code => std::process::exit(code as i32),
        },
    }
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e:#}");
            if env::args_os().nth(1).is_none_or(|s| s == "--play") {
                let message = if env::args_os().nth(1).is_some() || e.is::<GameStart>() {
                    format!(
                        "Could not start the game.\n\n{e:#}\n\nSee logs/play.log.err for details."
                    )
                } else {
                    format!("Could not open LMB Launcher.\n\n{e:#}")
                };
                if let Ok(path) = env::current_exe()
                    && let Some(root) = path.parent()
                {
                    let _ = launch::log_failure(root, &message);
                }
                #[cfg(windows)]
                if env::var_os("LMB_LAUNCHER_PARENT").is_none() {
                    use windows::{
                        Win32::UI::WindowsAndMessaging::*,
                        core::{HSTRING, w},
                    };
                    unsafe {
                        let _ = MessageBoxW(
                            None,
                            &HSTRING::from(message),
                            w!("LMB Launcher"),
                            MB_OK | MB_ICONERROR,
                        );
                    }
                }
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn parses_play_profile_and_force_v3() -> Result<()> {
        assert_eq!(
            parse_cli_args(&["--play", "--profile", "PS5 Pro"])?,
            CliAction::Play {
                hardware: None,
                profile: Some("PS5 Pro".into()),
                force_v3: false,
            }
        );
        assert_eq!(
            parse_cli_args(&["--profile", "Series S", "--play", "--force-v3"])?,
            CliAction::Play {
                hardware: None,
                profile: Some("Series S".into()),
                force_v3: true,
            }
        );
        assert_eq!(
            parse_cli_args(&["--play", "--hardware", "{}", "--force-v3"])?,
            CliAction::Play {
                hardware: Some("{}".into()),
                profile: None,
                force_v3: true,
            }
        );
        assert!(parse_cli_args(&["--profile", "PS5 Pro"]).is_err());
        Ok(())
    }

    #[test]
    fn parses_check_update_cli_flags() -> Result<()> {
        assert_eq!(
            parse_cli_args(&["--check-update"])?,
            CliAction::CheckUpdate {
                json: false,
                channel: None,
            }
        );
        assert_eq!(
            parse_cli_args(&["--check-update", "--json"])?,
            CliAction::CheckUpdate {
                json: true,
                channel: None,
            }
        );
        assert_eq!(
            parse_cli_args(&["--check-update", "--channel", "experimental", "--json"])?,
            CliAction::CheckUpdate {
                json: true,
                channel: Some("experimental".into()),
            }
        );
        assert!(parse_cli_args(&["--check-update", "--channel"]).is_err());
        assert!(parse_cli_args(&["--check-update", "--bogus"]).is_err());
        Ok(())
    }

    #[test]
    fn native_preflight_cli_serializes_the_capability_checks() -> Result<()> {
        use larp_launcher::native_preflight::{
            CpuCapabilities, D3d12Runtime, FileSystem, GpuCapabilities, NativeCapabilities,
            NativePreflightPolicy, PackGpuMatch, VolumeCapabilities, WindowsBuild,
        };

        assert_eq!(
            parse_cli_args(&["--native-preflight-json"])?,
            CliAction::NativePreflightJson
        );
        assert!(parse_cli_args(&["--native-preflight-json", "--play"]).is_err());
        let volume = VolumeCapabilities {
            free_bytes: Some(100 << 30),
            file_system: FileSystem::Ntfs,
            nvme: Some(true),
        };
        let json = native_preflight_json(NativePreflightPolicy::default().evaluate(
            NativeCapabilities {
                windows: Some(WindowsBuild {
                    build: 26100,
                    revision: 1234,
                }),
                gpu: Some(GpuCapabilities {
                    shader_model: 0x66,
                    resource_binding_tier: 3,
                    direct_heap_indexing: true,
                    enhanced_barriers: true,
                    gpu_upload_heap: true,
                    shader_visible_views: 1_000_000,
                    shader_visible_samplers: 2048,
                    ..Default::default()
                }),
                d3d12: D3d12Runtime::Agility { sdk_version: 621 },
                cpu: CpuCapabilities {
                    avx2: true,
                    fma: true,
                    bmi2: true,
                    ..Default::default()
                },
                source: volume.clone(),
                install: volume,
                dstorage: None,
                dstoragecore: None,
                d3d12core: None,
                pack_gpu_match: PackGpuMatch::Absent,
            },
        ));
        assert_eq!(json["shader_model"], 0x66);
        assert_eq!(json["resource_binding_tier"], 3);
        assert_eq!(json["direct_heap_indexing"], true);
        assert_eq!(json["cbv_srv_uav_heap_cap"], 1_000_000);
        assert_eq!(json["sampler_heap_cap"], 2048);
        assert_eq!(json["gpu_upload_heap_supported"], true);
        assert_eq!(json["agility_loaded"], true);
        assert_eq!(json["agility_version"], 621);
        assert_eq!(json["avx2_v3"], true);
        assert_eq!(json["windows_build"]["build"], 26100);
        assert_eq!(json["filesystem"], "Ntfs");
        assert_eq!(json["free_bytes"], 100_u64 << 30);
        assert!(
            json["checks"]
                .as_array()
                .unwrap()
                .iter()
                .any(|check| { check["id"] == "native.bindless" && check["severity"] == "Pass" })
        );
        Ok(())
    }

    #[test]
    fn parses_the_fix_pagefile_worker_flag_only_without_arguments() -> Result<()> {
        assert_eq!(pagefile::CLI_FLAG, "--fix-pagefile");
        assert_eq!(parse_cli_args(&["--fix-pagefile"])?, CliAction::FixPagefile);
        assert!(parse_cli_args(&["--fix-pagefile", "D:"]).is_err());
        assert!(parse_cli_args(&["--fix-pagefile", "16384", "32768"]).is_err());
        Ok(())
    }

    #[test]
    fn parses_and_validates_grant_large_pages_cli_flags() -> Result<()> {
        let sid = "S-1-5-21-3623811015-3361044348-30300820-1001";
        assert_eq!(
            parse_cli_args(&["--grant-large-pages", sid])?,
            CliAction::GrantLargePages { sid: sid.into() }
        );
        assert!(parse_cli_args(&["--grant-large-pages", "S-1-5-21;evil"]).is_err());
        assert!(
            parse_cli_args(&["--grant-large-pages", sid, "--backup-dir", r"C:\tmp\lp"]).is_err()
        );
        Ok(())
    }
}
