//! Shell-only adapter. No setup or elevation is reachable from play().
use super::*;
use serde::{Deserialize, Serialize};

use crate::discover::LaunchTarget;

const LEGACY_NATIVE_LEAF: &str = crate::native_setup::LEGACY.exe;
pub const HOSTED_LEAVES: [&str; 3] = ["larp.exe", "larp-znver5.exe", "larp-alderlake.exe"];
pub const VALID_LEAVES: [&str; 4] = [
    "larp.exe",
    "larp-znver5.exe",
    "larp-alderlake.exe",
    LEGACY_NATIVE_LEAF,
];

pub fn is_valid_leaf(leaf: &str) -> bool {
    VALID_LEAVES.contains(&leaf)
}

pub fn is_native_leaf(leaf: &str) -> bool {
    leaf == crate::native_setup::NATIVE_EXE || leaf == LEGACY_NATIVE_LEAF
}
pub const WINE_SKIP_STATUS: &str = "Windows driver profile check skipped under Wine/Proton";

#[cfg(any(test, debug_assertions))]
thread_local! {
    static WINE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, debug_assertions))]
pub struct WineTestGuard(Option<bool>);

#[cfg(any(test, debug_assertions))]
impl Drop for WineTestGuard {
    fn drop(&mut self) {
        WINE_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(any(test, debug_assertions))]
pub fn override_wine_for_test(val: bool) -> WineTestGuard {
    let prev = WINE_OVERRIDE.with(|c| c.replace(Some(val)));
    WineTestGuard(prev)
}

/// Detect Wine/Proton via `ntdll!wine_get_version` (matches engine `host.rs::on_wine`).
pub fn is_running_under_wine() -> bool {
    #[cfg(any(test, debug_assertions))]
    if let Some(val) = WINE_OVERRIDE.with(|c| c.get()) {
        return val;
    }
    #[cfg(windows)]
    {
        static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *WINE.get_or_init(|| {
            use windows::{
                Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress},
                core::s,
            };
            unsafe {
                match GetModuleHandleA(s!("ntdll.dll")) {
                    Ok(ntdll) if !ntdll.is_invalid() => {
                        GetProcAddress(ntdll, s!("wine_get_version")).is_some()
                    }
                    _ => false,
                }
            }
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub fn should_probe_drs(
    vendor: Option<u32>,
    dedicated_mib: Option<usize>,
    under_wine: bool,
) -> bool {
    !under_wine && target(vendor, dedicated_mib).is_some()
}

pub fn effective_health_heap_mib(record: Option<&Record>, under_wine: bool) -> Option<u32> {
    if under_wine {
        return None;
    }
    record.and_then(|r| {
        r.last_read.or_else(|| {
            matches!(
                r.state,
                State::Offer | State::Failed | State::Declined | State::Unknown
            )
            .then_some(512)
        })
    })
}

#[derive(PartialEq, Eq, Copy, Clone, Debug, Serialize, Deserialize)]
pub enum State {
    Unknown,
    Adequate,
    Offer,
    Requested,
    Verified,
    Declined,
    Failed,
}
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub adapter_id: String,
    pub driver: String,
    pub leaf: String,
    pub target: u32,
    pub last_read: Option<u32>,
    pub state: State,
    pub attempted_at: Option<i64>,
}
const HEAP_TARGETS: std::ops::RangeInclusive<u32> = 1024..=3072;
fn is_heap_target(mib: u32) -> bool {
    HEAP_TARGETS.contains(&mib) && mib.is_multiple_of(1024)
}
pub fn target(vendor: Option<u32>, mib: Option<usize>) -> Option<u32> {
    match (vendor, mib) {
        (Some(0x10de), Some(n)) if n > 0 => Some(2048),
        _ => None,
    }
}
/// Return every installed engine binary leaf in `root/bin` that should receive
/// the NVIDIA DRS `0x001ABC0F` shader heap profile (always including `active_leaf`
/// and both `larp.exe` and `larp-znver5.exe` whenever both are installed).
pub fn installed_engine_leaves(
    root: &Path,
    active_leaf: &str,
    launch: LaunchTarget,
) -> Vec<String> {
    if !is_valid_leaf(active_leaf) {
        return Vec::new();
    }
    if launch == LaunchTarget::NativeDirect {
        return Vec::from_iter(is_native_leaf(active_leaf).then(|| active_leaf.to_owned()));
    }
    let mut leaves = Vec::new();
    for candidate in HOSTED_LEAVES {
        if candidate.eq_ignore_ascii_case(active_leaf) || root.join("bin").join(candidate).is_file()
        {
            leaves.push(candidate.to_owned());
        }
    }
    if leaves.is_empty() && HOSTED_LEAVES.contains(&active_leaf) {
        leaves.push(active_leaf.to_owned());
    }
    leaves
}
pub fn nv_profile_query_args(leaves: &[String], launch: LaunchTarget) -> Vec<String> {
    if launch == LaunchTarget::NativeDirect {
        return vec!["nv-profile".to_owned(), "--status".to_owned()];
    }
    let mut args = vec!["nv-profile".to_owned()];
    for leaf in leaves {
        args.push("--exe".to_owned());
        args.push(leaf.clone());
    }
    args
}
pub const NV_PROFILE_HELP_ARGS: [&str; 2] = ["nv-profile", "--help"];
pub const HEAP_PROBE_FAILED: &str = "Could not confirm which NVIDIA profile options this engine build supports, so the driver profile was left unchanged. Try again; if it keeps failing, verify or reinstall the engine files.";
const LEGACY_OPTIONS: [&str; 4] = ["--mb <MB>", "--remove", "--exe <EXE>", "-h, --help"];
const DIRECT_OPTIONS: [&str; 4] = ["--set <MB>", "--remove", "--status", "-h, --help"];
fn nv_profile_usage_leaf(line: &str) -> Option<&str> {
    match line.split_whitespace().collect::<Vec<_>>()[..] {
        ["Usage:", leaf, "nv-profile", "[OPTIONS]"]
            if VALID_LEAVES
                .iter()
                .any(|valid| valid.eq_ignore_ascii_case(leaf)) =>
        {
            Some(leaf)
        }
        _ => None,
    }
}
fn declared_options(help: &str) -> Option<(&str, Vec<&str>)> {
    let mut lines = help.lines().map(str::trim);
    let usage_leaf = lines.by_ref().find_map(nv_profile_usage_leaf)?;
    lines.by_ref().find(|line| *line == "Options:")?;
    let options: Vec<&str> = lines
        .filter(|line| line.starts_with('-'))
        .map(|line| line.split("  ").next().unwrap_or(line))
        .collect();
    (options.last() == Some(&"-h, --help")).then_some((usage_leaf, options))
}
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub enum HeapOnlySupport {
    Supported,
    Legacy,
    Direct,
    ProbeFailed,
}
pub fn heap_only_support(help: Option<(bool, &str)>) -> HeapOnlySupport {
    let Some((usage_leaf, options)) = help
        .filter(|(succeeded, _)| *succeeded)
        .and_then(|(_, text)| declared_options(text))
    else {
        return HeapOnlySupport::ProbeFailed;
    };
    let declares = |option: &str| options.contains(&option);
    if DIRECT_OPTIONS.into_iter().all(declares) {
        return HeapOnlySupport::Direct;
    }
    if usage_leaf.eq_ignore_ascii_case(LEGACY_NATIVE_LEAF) {
        return HeapOnlySupport::ProbeFailed;
    }
    match (
        LEGACY_OPTIONS.into_iter().all(declares),
        declares("--heap-only"),
    ) {
        (true, true) => HeapOnlySupport::Supported,
        (true, false) => HeapOnlySupport::Legacy,
        (false, _) => HeapOnlySupport::ProbeFailed,
    }
}
pub fn nv_profile_install_args(
    target_mb: u32,
    leaves: &[String],
    support: HeapOnlySupport,
    launch: LaunchTarget,
) -> Result<Vec<String>> {
    ensure!(support != HeapOnlySupport::ProbeFailed, HEAP_PROBE_FAILED);
    if launch == LaunchTarget::NativeDirect {
        ensure!(support == HeapOnlySupport::Direct, HEAP_PROBE_FAILED);
        return Ok(vec![
            "nv-profile".to_owned(),
            "--set".to_owned(),
            target_mb.to_string(),
        ]);
    }
    ensure!(support != HeapOnlySupport::Direct, HEAP_PROBE_FAILED);
    let mut args = vec![
        "nv-profile".to_owned(),
        "--mb".to_owned(),
        target_mb.to_string(),
    ];
    if support == HeapOnlySupport::Supported {
        args.push("--heap-only".to_owned());
    }
    for leaf in leaves {
        args.push("--exe".to_owned());
        args.push(leaf.clone());
    }
    Ok(args)
}
pub fn parse_heap(output: &str, leaf: &str) -> Option<u32> {
    let mut hits = output.lines().filter_map(|line| {
        let (name, info) = line.split_once(':')?;
        if !name.trim().eq_ignore_ascii_case(leaf) {
            return None;
        }
        let mut tokens = info.split_once("shader heap ")?.1.split_whitespace();
        let n = tokens.next()?.parse().ok()?;
        (tokens.next()? == "MiB").then_some(n)
    });
    let n = hits.next()?;
    hits.next().is_none().then_some(n)
}
/// Parse shader heap readings for every installed engine leaf and return the
/// minimum configured MiB across all of them (`None` if any installed binary is
/// still at the unset 512 MiB driver default).
pub fn parse_all_heaps(output: &str, leaves: &[String]) -> Option<u32> {
    if leaves.is_empty() {
        return None;
    }
    let mut min_mb: Option<u32> = None;
    for leaf in leaves {
        let mb = parse_heap(output, leaf)?;
        min_mb = Some(min_mb.map_or(mb, |cur| cur.min(mb)));
    }
    min_mb
}
const PREVIOUS_INSTALL: &str = "previous install";
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConfiguredHeap {
    pub configured: Option<u32>,
    pub previous_install: Option<u32>,
}
impl ConfiguredHeap {
    pub fn parse(output: &str, leaves: &[String]) -> Self {
        Self {
            configured: parse_all_heaps(output, leaves),
            previous_install: parse_heap(output, PREVIOUS_INSTALL),
        }
    }
    pub fn wanted(&self, target: u32) -> u32 {
        self.previous_install
            .filter(|&mib| is_heap_target(mib))
            .map_or(target, |mib| mib.max(target))
    }
}
pub fn profile_dir() -> Result<PathBuf> {
    let root = std::env::var_os(if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "HOME"
    })
    .context("missing user profile")?;
    Ok(PathBuf::from(root).join("LarpLauncher/nv-profile"))
}
impl Record {
    fn path(&self, dir: &Path) -> PathBuf {
        dir.join(format!(
            "{}.json",
            digest(format!("{}:{}", self.adapter_id, self.leaf).as_bytes())
        ))
    }
    pub fn observe(
        dir: &Path,
        adapter: &str,
        driver: &str,
        leaf: &str,
        target: Option<u32>,
        value: Option<u32>,
    ) -> Result<Self> {
        ensure!(
            VALID_LEAVES.contains(&leaf),
            "Unsupported engine binary for NVIDIA shader heap: {leaf}"
        );
        ensure!(!adapter.is_empty(), "Missing NVIDIA adapter identifier");
        ensure!(
            target.is_none_or(is_heap_target),
            "Unsupported NVIDIA shader heap target: {target:?} (expected 1024, 2048 or 3072 MiB)"
        );
        let mut r = Record {
            adapter_id: adapter.into(),
            driver: driver.into(),
            leaf: leaf.into(),
            target: target.unwrap_or(0),
            last_read: value,
            state: State::Unknown,
            attempted_at: None,
        };
        let p = r.path(dir);
        clean(&p)?;
        let prev = if p.try_exists()? {
            Some(parse::<Record>(&read(&p, 8192)?)?)
        } else {
            None
        };
        if let Some(old) = &prev {
            r.attempted_at = old.attempted_at
        }
        let raised = prev
            .as_ref()
            .zip(target)
            .is_some_and(|(old, t)| old.target < t);
        r.state = match (target, value, prev.map(|old| old.state)) {
            (None, _, _) => State::Unknown,
            (Some(t), Some(n), old) if n >= t => {
                if matches!(old, Some(State::Verified | State::Requested)) {
                    State::Verified
                } else {
                    State::Adequate
                }
            }
            (_, _, Some(State::Declined)) => State::Declined,
            (_, _, Some(_)) if raised => State::Offer,
            (_, None, Some(State::Requested)) => State::Requested,
            (_, _, Some(State::Requested | State::Failed | State::Verified | State::Adequate)) => {
                State::Failed
            }
            // When `nv-profile` reports "not set (the driver's 512 MiB)" (value == None)
            // and a valid target (1024 | 2048) is known, offer the fix instead of sticking
            // in `State::Unknown`.
            (Some(_), None, _) => State::Offer,
            _ => State::Offer,
        };
        r.save(dir)?;
        Ok(r)
    }
    fn save(&self, dir: &Path) -> Result<()> {
        clean(dir)?;
        fs::create_dir_all(dir)?;
        atomic(&self.path(dir), &canonical(self)?)
    }
    /// Reload the persisted record from `dir` when it matches this hardware/leaf identity,
    /// ensuring retries never collide with an updated on-disk state (`Failed`/`Requested`).
    pub fn reload_from_disk(&mut self, dir: &Path) -> Result<()> {
        let p = self.path(dir);
        if p.try_exists()? {
            let current: Self = parse(&read(&p, 8192)?)?;
            if current.adapter_id == self.adapter_id
                && current.driver == self.driver
                && current.leaf == self.leaf
            {
                let fallback_target = self.target;
                *self = current;
                if !is_heap_target(self.target) && is_heap_target(fallback_target) {
                    self.target = fallback_target;
                }
            }
        }
        Ok(())
    }
    /// Repair a legacy/stale record whose `target` was persisted as `0` or whose
    /// `state` was stuck at `Unknown`, synchronizing it with the on-disk record.
    pub fn repair_target(&mut self, dir: &Path, target_mb: u32) -> Result<()> {
        ensure!(
            is_heap_target(target_mb),
            "Unsupported NVIDIA shader heap target: {target_mb} MiB (expected 1024, 2048 or 3072)"
        );
        let mut changed = false;
        if !is_heap_target(self.target) {
            self.target = target_mb;
            changed = true;
        }
        if self.state == State::Unknown {
            self.state = State::Offer;
            changed = true;
        }
        if changed || !self.path(dir).try_exists()? {
            self.save(dir)?;
        }
        Ok(())
    }
    pub fn decline(&mut self, dir: &Path) -> Result<()> {
        ensure!(
            self.state == State::Offer,
            "Cannot decline NVIDIA shader heap offer in state {:?}",
            self.state
        );
        self.state = State::Declined;
        self.save(dir)
    }
    #[cfg(any(windows, test))]
    fn request(
        &mut self,
        dir: &Path,
        retry: bool,
        action: impl FnOnce() -> Result<Option<u32>>,
    ) -> Result<()> {
        ensure!(
            self.state == State::Offer
                || (retry
                    && matches!(
                        self.state,
                        State::Offer
                            | State::Unknown
                            | State::Declined
                            | State::Failed
                            | State::Requested
                            | State::Adequate
                            | State::Verified
                    )),
            "NVIDIA shader heap update is not currently available (state: {:?})",
            self.state
        );
        ensure!(
            is_heap_target(self.target),
            "Unsupported NVIDIA shader heap target: {} MiB (expected 1024, 2048 or 3072)",
            self.target
        );
        ensure!(
            self.last_read.is_none_or(|n| n <= self.target),
            "NVIDIA shader heap is already {} MiB (above {} MiB target); refusing to downgrade",
            self.last_read.unwrap_or_default(),
            self.target
        );
        ensure!(
            retry || self.last_read.is_none_or(|n| n < self.target),
            "NVIDIA shader heap is already at least {} MiB",
            self.target
        );
        let guard = lock(dir, ".heap.lock")?;
        let result = self.request_locked(dir, retry, action);
        // A concurrently forked child can retain the file description until exec.
        // Release the lock before the next request even in that case.
        let _ = guard.unlock();
        result
    }

    #[cfg(any(windows, test))]
    fn request_locked(
        &mut self,
        dir: &Path,
        retry: bool,
        action: impl FnOnce() -> Result<Option<u32>>,
    ) -> Result<()> {
        let p = self.path(dir);
        if p.try_exists()? {
            let current: Self = parse(&read(&p, 8192)?)?;
            if canonical(&current)? != canonical(self)? {
                if retry
                    && current.adapter_id == self.adapter_id
                    && current.driver == self.driver
                    && current.leaf == self.leaf
                {
                    let want_target = self.target;
                    *self = current;
                    if !is_heap_target(self.target) {
                        self.target = want_target;
                    }
                } else {
                    bail!("NVIDIA shader heap state changed on disk; please retry");
                }
            }
        }
        self.state = State::Requested;
        self.attempted_at = Some(time::OffsetDateTime::now_utc().unix_timestamp());
        self.save(dir)?;
        let result = action();
        if result.as_ref().is_err_and(|e| {
            e.downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::TimedOut)
        }) {
            return result.map(|_| ());
        }
        self.last_read = result.as_ref().ok().copied().flatten();
        self.state = if self.last_read.is_some_and(|n| n >= self.target) {
            State::Verified
        } else {
            State::Failed
        };
        self.save(dir)?;
        result.map(|_| ())
    }
    #[cfg(windows)]
    pub fn fix_once(&mut self, root: &Path, dir: &Path, retry: bool) -> Result<()> {
        if is_running_under_wine() {
            return Ok(());
        }
        use windows::{
            Win32::{
                Foundation::*,
                System::Threading::*,
                UI::{Shell::*, WindowsAndMessaging::SW_SHOWNORMAL},
            },
            core::{HSTRING, PCWSTR, w},
        };
        let leaf = self.leaf.clone();
        let wanted = query(root, &leaf)?.wanted(self.target);
        if wanted != self.target {
            self.target = wanted;
            self.save(dir)?;
        }
        let (tool, leaves, launch, _guard) = verified_tool(root, &leaf)?;
        let support = probe_heap_only(root, &tool);
        let install = nv_profile_install_args(self.target, &leaves, support, launch)?;
        let file = HSTRING::from(tool.as_path());
        let args = HSTRING::from(install.join(" "));
        let cwd = HSTRING::from(root);
        self.request(dir, retry, || {
            let mut op = SHELLEXECUTEINFOW {
                cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
                fMask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC,
                lpVerb: w!("runas"),
                lpFile: PCWSTR(file.as_ptr()),
                lpParameters: PCWSTR(args.as_ptr()),
                lpDirectory: PCWSTR(cwd.as_ptr()),
                // Use SW_SHOWNORMAL (never SW_HIDE) on elevated runas to avoid AV/EDR heuristics.
                nShow: SW_SHOWNORMAL.0,
                ..Default::default()
            };
            unsafe {
                ShellExecuteExW(&mut op)?;
                let wait = WaitForSingleObject(op.hProcess, 30000);
                let _ = CloseHandle(op.hProcess);
                if wait == WAIT_TIMEOUT {
                    return Err(std::io::Error::from(std::io::ErrorKind::TimedOut).into());
                }
                ensure!(wait == WAIT_OBJECT_0, "heap wait failed")
            }
            Ok(query(root, &leaf)?.configured)
        })
    }
}
#[cfg(windows)]
type VerifiedTool = (PathBuf, Vec<String>, LaunchTarget, fs::File);
#[cfg(windows)]
fn verified_tool(root: &Path, leaf: &str) -> Result<VerifiedTool> {
    ensure!(root.is_absolute());
    let mut r = discover::verify_for_launch(root)?;
    take_tool(root, leaf, &mut r)
}
#[cfg(windows)]
fn take_tool(root: &Path, leaf: &str, r: &mut discover::Release) -> Result<VerifiedTool> {
    let launch = r.launch_target();
    if launch == LaunchTarget::NativeDirect {
        ensure!(
            is_native_leaf(leaf) && r.exe.file_name().and_then(|n| n.to_str()) == Some(leaf),
            "NVIDIA profile unavailable for this build"
        );
        let guard = r.image.take().context("Missing NVIDIA tool")?;
        return Ok((r.exe.clone(), vec![leaf.to_owned()], launch, guard));
    }
    ensure!(
        (r.legacy || r.is_v07) && HOSTED_LEAVES.contains(&leaf),
        "NVIDIA profile unavailable for this build"
    );
    // Invoke the running/selected engine binary (with its open read guard), falling
    // back to bin/larp.exe only if `r.image` was already taken.
    let (tool, guard) = if let Some(guard) = r.image.take() {
        (r.exe.clone(), guard)
    } else if let Some(guard) = r.profile_image.take() {
        (root.join("bin/larp.exe"), guard)
    } else {
        bail!("Missing NVIDIA tool");
    };
    let active_leaf = r
        .exe
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| HOSTED_LEAVES.contains(n))
        .unwrap_or(leaf);
    let leaves = installed_engine_leaves(root, active_leaf, launch);
    ensure!(!leaves.is_empty(), "unknown profile");
    Ok((tool, leaves, launch, guard))
}
#[cfg(windows)]
pub fn query(root: &Path, leaf: &str) -> Result<ConfiguredHeap> {
    if is_running_under_wine() {
        return Ok(ConfiguredHeap::default());
    }
    run_query(root, verified_tool(root, leaf)?)
}
#[cfg(windows)]
pub fn open(root: &Path) -> Result<(discover::Release, Option<Probe>)> {
    let mut r = discover::verify_for_launch(root)?;
    if is_running_under_wine() {
        r.image.take();
        return Ok((r, None));
    }
    let probe = if r.launch_target() == discover::LaunchTarget::NativeDirect || r.legacy || r.is_v07
    {
        let leaf = r
            .exe
            .file_name()
            .and_then(|s| s.to_str())
            .context("Missing executable")?
            .to_owned();
        Some(Probe {
            args: take_tool(root, &leaf, &mut r)?,
            root: root.to_owned(),
        })
    } else {
        None
    };
    r.image.take();
    Ok((r, probe))
}
#[cfg(windows)]
pub struct Probe {
    args: VerifiedTool,
    root: PathBuf,
}

#[cfg(all(test, windows))]
#[test]
fn native_install_opens_with_verified_native_nvidia_profile_tool() -> Result<()> {
    let install = crate::native_setup::testing::Install::new();
    install.set_up();
    let (release, probe) = open(&install.root)?;
    assert_eq!(
        release.launch_target(),
        discover::LaunchTarget::NativeDirect
    );
    assert_eq!(
        release.exe,
        install.root.join(crate::native_setup::NATIVE_EXE)
    );
    let probe = probe.expect("a converted install opens its own verified profile tool");
    assert_eq!(probe.args.0, release.exe);
    assert_eq!(probe.args.1, [crate::native_setup::NATIVE_EXE]);
    assert_eq!(probe.args.2, LaunchTarget::NativeDirect);
    Ok(())
}
#[cfg(windows)]
impl Probe {
    pub fn query(self) -> Result<ConfiguredHeap> {
        run_query(&self.root, self.args)
    }
}
#[cfg(windows)]
fn run_query(root: &Path, (tool, leaves, launch, _guard): VerifiedTool) -> Result<ConfiguredHeap> {
    let (status, text) = captured_stdout(root, &tool, &nv_profile_query_args(&leaves, launch))?;
    ensure!(status.success(), "NVIDIA profile check failed ({status})");
    Ok(ConfiguredHeap::parse(&text, &leaves))
}
#[cfg(windows)]
fn captured_stdout<S: AsRef<std::ffi::OsStr>>(
    root: &Path,
    tool: &Path,
    cli: &[S],
) -> Result<(std::process::ExitStatus, String)> {
    use std::io::Seek;
    use std::os::windows::process::CommandExt;
    let mut capture = tempfile::tempfile()?;
    let mut child = std::process::Command::new(tool)
        .current_dir(root)
        .args(cli)
        .creation_flags(0x08000000)
        .stdout(capture.try_clone()?)
        .stderr(std::process::Stdio::null())
        .spawn()?;
    let status = bounded(&mut child, std::time::Duration::from_secs(10))?;
    capture.rewind()?;
    let mut text = String::new();
    capture.take(1 << 20).read_to_string(&mut text)?;
    Ok((status, text))
}
#[cfg(windows)]
fn probe_heap_only(root: &Path, tool: &Path) -> HeapOnlySupport {
    let probe = captured_stdout(root, tool, &NV_PROFILE_HELP_ARGS).ok();
    heap_only_support(
        probe
            .as_ref()
            .map(|(status, help)| (status.success(), help.as_str())),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn hosted_args(
        target_mb: u32,
        leaves: &[String],
        support: HeapOnlySupport,
    ) -> Result<Vec<String>> {
        nv_profile_install_args(target_mb, leaves, support, LaunchTarget::Hosted)
    }
    #[test]
    fn exact_leaf() {
        let s = "larp.exe: profile, shader heap 1024 MiB\nlarp-znver5.exe: shader heap 2048 MiB";
        assert_eq!(parse_heap(s, "larp.exe"), Some(1024));
        assert_eq!(
            parse_heap(
                "larp.exe: shader heap not set (the driver's 512 MiB)",
                "larp.exe"
            ),
            None
        );
        for mib in [2048, 4096, 6144, 8192, 8704, 8705, 12288, 32768] {
            assert_eq!(target(Some(0x10de), Some(mib)), Some(2048), "{mib}");
        }
        assert_eq!(target(Some(0x10de), Some(0)), None);
        assert_eq!(target(Some(0x10de), None), None);
        assert_eq!(target(Some(0x1002), Some(8192)), None);
        assert_eq!(target(None, None), None)
    }
    #[test]
    fn twenty_restarts() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();
        let open =
            || Record::observe(dir, "gpu", "driver", "larp.exe", Some(2048), Some(512)).unwrap();
        let mut r = open();
        r.decline(dir).unwrap();
        for _ in 0..20 {
            assert_eq!(open().state, State::Declined)
        }
        let mut r = open();
        assert!(r.request(dir, false, || panic!()).is_err());
        assert!(r.request(dir, true, || bail!("cancel")).is_err());
        for _ in 0..20 {
            assert_eq!(open().state, State::Failed)
        }
        r = open();
        r.request(dir, true, || Ok(Some(2048))).unwrap();
        assert_eq!(r.state, State::Verified)
    }
    #[test]
    fn raised_target_reoffers_upgraded_1024_records_unless_declined() {
        for old in [
            State::Verified,
            State::Adequate,
            State::Failed,
            State::Requested,
            State::Offer,
        ] {
            let d = tempfile::tempdir().unwrap();
            let dir = d.path();
            let mut r =
                Record::observe(dir, "rtx4060", "621.47", "larp.exe", Some(1024), Some(1024))
                    .unwrap();
            r.state = old;
            r.save(dir).unwrap();
            let up = Record::observe(dir, "rtx4060", "621.47", "larp.exe", Some(2048), Some(1024))
                .unwrap();
            assert_eq!((up.state, up.target), (State::Offer, 2048), "{old:?}");
            let mut up = up;
            up.state = State::Failed;
            up.save(dir).unwrap();
            let again =
                Record::observe(dir, "rtx4060", "621.47", "larp.exe", Some(2048), Some(1024))
                    .unwrap();
            assert_eq!(again.state, State::Failed, "{old:?}");
        }
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();
        let mut r =
            Record::observe(dir, "rtx4060", "621.47", "larp.exe", Some(1024), Some(512)).unwrap();
        r.decline(dir).unwrap();
        let up =
            Record::observe(dir, "rtx4060", "621.47", "larp.exe", Some(2048), Some(512)).unwrap();
        assert_eq!(up.state, State::Declined);
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();
        Record::observe(dir, "rtx4060", "621.47", "larp.exe", Some(1024), Some(1024)).unwrap();
        let ok =
            Record::observe(dir, "rtx4060", "621.47", "larp.exe", Some(2048), Some(2048)).unwrap();
        assert_eq!(ok.state, State::Adequate);
    }
    #[test]
    fn unset_driver_default_offers_and_retries_without_condition_failure() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();
        // Fresh NVIDIA install: `nv-profile` reports "not set (the driver's 512 MiB)" -> value = None.
        let mut r = Record::observe(
            dir,
            "rtx5090",
            "621.47",
            "larp-znver5.exe",
            Some(2048),
            None,
        )
        .unwrap();
        assert_eq!(r.state, State::Offer);
        assert_eq!(r.last_read, None);

        // First attempt fails (e.g., UAC canceled): transitions to Failed with last_read = None.
        assert!(r.request(dir, false, || bail!("UAC canceled")).is_err());
        assert_eq!(r.state, State::Failed);
        assert_eq!(r.last_read, None);

        // Retrying from Failed with last_read = None must succeed (regression for Sytek/6oii).
        r.request(dir, true, || Ok(Some(2048))).unwrap();
        assert_eq!(r.state, State::Verified);
        assert_eq!(r.last_read, Some(2048));

        // Explicit retry from Verified (e.g., applying DRS to a newly added binary) also works.
        r.request(dir, true, || Ok(Some(2048))).unwrap();
        assert_eq!(r.state, State::Verified);
    }
    #[test]
    fn stale_unknown_and_zero_target_records_recover_cleanly() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();
        // Simulate a stale v0.7.0-hf2 record stuck in State::Unknown with target = 0.
        let mut stale = Record::observe(dir, "rtx3080", "590.00", "larp.exe", None, None).unwrap();
        assert_eq!(stale.state, State::Unknown);
        assert_eq!(stale.target, 0);
        // Without repair, target 0 fails with a clear message (not raw Condition failed).
        let err = stale.request(dir, true, || Ok(Some(2048))).unwrap_err();
        assert!(format!("{err:#}").contains("Unsupported NVIDIA shader heap target"));

        // Re-observing with a valid target immediately promotes Unknown -> Offer.
        let observed =
            Record::observe(dir, "rtx3080", "590.00", "larp.exe", Some(2048), None).unwrap();
        assert_eq!(observed.state, State::Offer);
        assert_eq!(observed.target, 2048);

        // Repairing an in-memory stale record also recovers cleanly for immediate retry.
        let mut stale2 = Record::observe(dir, "rtx3070", "590.00", "larp.exe", None, None).unwrap();
        stale2.repair_target(dir, 1024).unwrap();
        assert_eq!(stale2.target, 1024);
        assert_eq!(stale2.state, State::Offer);
        stale2.request(dir, true, || Ok(Some(1024))).unwrap();
        assert_eq!(stale2.state, State::Verified);
    }
    const HOTFIX_HELP: &str = "Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes\n\nUsage: larp.exe nv-profile [OPTIONS]\n\nOptions:\n      --mb <MB>         Set the shader heap to 1024 or 2048 MiB (requires Administrator)\n      --heap-only       Set only the shader heap, leaving the driver's disk cache unchanged\n      --remove          Remove the \"Larp (shader heap)\" profile (requires Administrator)\n      --force           Remove the profile even while `LARP_CACHE_DIR` names a preset cache\n      --exe <EXE>       Extra executable names to include alongside `larp.exe`\n      --set <ID=VALUE>  Additional driver profile settings offered by the launcher (ID=VALUE)\n  -h, --help            Print help\n";
    const V080_HELP: &str = "Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes\n\nUsage: larp.exe nv-profile [OPTIONS]\n\nOptions:\n      --mb <MB>    Set the shader heap to 1024 or 2048 MiB (requires Administrator)\n      --remove     Remove the \"Larp (shader heap)\" profile (requires Administrator)\n      --exe <EXE>  Extra executable names to include alongside `larp.exe`\n  -h, --help       Print help\n";
    const ENGINE_HELP: &str = "Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes\n\nUsage: larp-znver5.exe nv-profile [OPTIONS]\n\nOptions:\n      --mb <MB>\n          Set the shader heap to 1024 or 2048 MiB (requires Administrator)\n\n      --heap-only\n          Set only the shader heap, leaving what --mb used to write alone\n\n      --remove\n          Remove the \"Larp (shader heap)\" profile (requires Administrator)\n\n      --exe <EXE>\n          Extra executable names to include alongside `larp.exe`\n\n  -h, --help\n          Print help\n";
    const CAPTURED_LEGACY_HELP: &str = "Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes\n\nUsage: larp.exe nv-profile [OPTIONS]\n\nOptions:\n      --lang <TAG>      Display language (e.g. en, de, fr, es, pl, pt-BR, ru, tr, zh-CN, zh-TW, auto)\n      --mb <MB>         Set the shader heap to 1024 or 2048 MiB (requires Administrator)\n      --remove          Remove the \"Larp (shader heap)\" profile (requires Administrator)\n      --force           Remove the profile even while `LARP_CACHE_DIR` names a preset cache\n      --exe <EXE>       Extra executable names to include alongside `larp.exe`\n      --set <ID=VALUE>  Additional driver profile settings offered by the launcher (ID=VALUE)\n  -h, --help            Print help\n";
    const TRUNCATED_HELP: &str = "Usage: larp.exe nv-profile --mb <MB>\nOptions:\n--mb\n--help";
    #[test]
    fn help_probe_distinguishes_supported_legacy_and_failed() {
        for supported in [HOTFIX_HELP, ENGINE_HELP] {
            assert_eq!(
                heap_only_support(Some((true, supported))),
                HeapOnlySupport::Supported,
                "{supported}"
            );
        }
        for legacy in [
            V080_HELP.to_owned(),
            ENGINE_HELP.replace("      --heap-only\n", ""),
            V080_HELP.replace(
                "Remove the \"Larp (shader heap)\" profile",
                "Remove what --heap-only wrote",
            ),
        ] {
            assert_eq!(
                heap_only_support(Some((true, &legacy))),
                HeapOnlySupport::Legacy,
                "{legacy}"
            );
        }
        let cut_after = |help: &str, line: &str| {
            let end = help.find(line).expect("fixture line") + line.len();
            help[..end].to_owned()
        };
        for failed in [
            (false, HOTFIX_HELP.to_owned()),
            (false, V080_HELP.to_owned()),
            (false, String::new()),
            (true, String::new()),
            (true, "error: unexpected argument '--help'".to_owned()),
            (true, "larp.exe: profile, shader heap 1024 MiB".to_owned()),
            (true, "--heap-only-ish --mbx".to_owned()),
            (true, "  --mb <MB>, --heap-only, --remove".to_owned()),
            (
                true,
                "nv-profile: pass --mb 1024 or --mb 2048 to change the shader heap".to_owned(),
            ),
            (
                true,
                "Usage: larp.exe nv-profile --mb <MB>\n\nFor more information, try '--help'."
                    .to_owned(),
            ),
            (
                true,
                "Options:\n      --mb <MB>      Set the shader heap\n  -h, --help         Print help\n"
                    .to_owned(),
            ),
            (true, V080_HELP.replace("nv-profile", "precompile")),
            (true, V080_HELP.replace("Options:", "Notes:")),
            (
                true,
                V080_HELP.replace("      --mb <MB>    Set", "      --megabytes <MB>    --mb sets"),
            ),
            (true, cut_after(HOTFIX_HELP, "(requires Administrator)\n")),
            (true, cut_after(V080_HELP, "(requires Administrator)\n")),
            (true, cut_after(HOTFIX_HELP, "disk cache unchanged\n")),
            (true, cut_after(V080_HELP, "alongside `larp.exe`\n")),
            (true, TRUNCATED_HELP.to_owned()),
            (true, V080_HELP.replace("--exe <EXE>  Extra", "--exe  Extra")),
            (true, V080_HELP.replace("--mb <MB>    Set", "--mb    Set")),
            (true, V080_HELP.replace("larp.exe nv-profile", "nv-profile")),
            (true, V080_HELP.replace("larp.exe nv-profile", "other.exe nv-profile")),
            (true, V080_HELP.replace("  -h, --help       Print help\n", "")),
        ] {
            assert_eq!(
                heap_only_support(Some((failed.0, &failed.1))),
                HeapOnlySupport::ProbeFailed,
                "{failed:?}"
            );
        }
        assert_eq!(heap_only_support(None), HeapOnlySupport::ProbeFailed);
    }
    #[test]
    fn a_four_line_help_never_authorizes_bare_mb() {
        assert_eq!(TRUNCATED_HELP.lines().count(), 4);
        assert_eq!(
            heap_only_support(Some((true, TRUNCATED_HELP))),
            HeapOnlySupport::ProbeFailed
        );
        assert_eq!(
            hosted_args(
                2048,
                &["larp.exe".to_owned()],
                heap_only_support(Some((true, TRUNCATED_HELP)))
            )
            .unwrap_err()
            .to_string(),
            HEAP_PROBE_FAILED
        );
        for legacy in [V080_HELP, CAPTURED_LEGACY_HELP] {
            assert_eq!(
                heap_only_support(Some((true, legacy))),
                HeapOnlySupport::Legacy
            );
        }
        for supported in [HOTFIX_HELP, ENGINE_HELP] {
            assert_eq!(
                heap_only_support(Some((true, supported))),
                HeapOnlySupport::Supported
            );
        }
    }
    #[test]
    fn failed_help_probe_refuses_the_install_instead_of_sending_bare_mb() {
        let leaves = vec!["larp.exe".to_owned(), "larp-znver5.exe".to_owned()];
        for target_mb in [1024, 2048] {
            let refused =
                hosted_args(target_mb, &leaves, HeapOnlySupport::ProbeFailed).unwrap_err();
            assert_eq!(refused.to_string(), HEAP_PROBE_FAILED);
        }
        assert_eq!(
            hosted_args(2048, &leaves, heap_only_support(Some((true, V080_HELP)))).unwrap(),
            [
                "nv-profile",
                "--mb",
                "2048",
                "--exe",
                "larp.exe",
                "--exe",
                "larp-znver5.exe"
            ]
        );
        assert_eq!(
            hosted_args(2048, &leaves, heap_only_support(Some((true, HOTFIX_HELP)))).unwrap()[..4],
            ["nv-profile", "--mb", "2048", "--heap-only"]
        );
        assert!(hosted_args(2048, &leaves, heap_only_support(Some((false, V080_HELP)))).is_err());
    }
    #[test]
    fn install_asks_for_heap_only_exactly_when_the_engine_offers_it() {
        let single = vec!["larp.exe".to_owned()];
        let dual = vec!["larp.exe".to_owned(), "larp-znver5.exe".to_owned()];
        for (target_mb, leaves) in [(1024, &single), (2048, &single), (2048, &dual)] {
            let install = hosted_args(target_mb, leaves, HeapOnlySupport::Supported).unwrap();
            assert_eq!(
                install[..4],
                ["nv-profile", "--mb", &target_mb.to_string(), "--heap-only"],
                "{install:?}"
            );
            assert_eq!(
                install.iter().filter(|arg| *arg == "--heap-only").count(),
                1,
                "{install:?}"
            );
            assert!(!install.iter().any(|arg| arg == "--set"), "{install:?}");

            let older_engine = hosted_args(target_mb, leaves, HeapOnlySupport::Legacy).unwrap();
            assert_eq!(
                older_engine[..3],
                ["nv-profile", "--mb", &target_mb.to_string()]
            );
            assert!(
                !older_engine.iter().any(|arg| arg == "--heap-only"),
                "{older_engine:?}"
            );
            assert_eq!(older_engine.len() + 1, install.len());

            let query = nv_profile_query_args(leaves, LaunchTarget::Hosted);
            assert!(!query.iter().any(|arg| arg == "--heap-only"), "{query:?}");
        }
    }
    #[test]
    fn an_unconfirmed_probe_never_authorizes_a_profile_write() {
        let leaves = vec!["larp.exe".to_owned()];
        for inconclusive in [
            "nv-profile: pass --mb 1024 or --mb 2048 to change the shader heap",
            "Usage: larp.exe nv-profile [OPTIONS]\n\nOptions:\n      --mb <MB>      Set the shader heap\n",
        ] {
            let refused = hosted_args(2048, &leaves, heap_only_support(Some((true, inconclusive))))
                .unwrap_err();
            assert_eq!(refused.to_string(), HEAP_PROBE_FAILED, "{inconclusive}");
        }
        assert_eq!(NV_PROFILE_HELP_ARGS, ["nv-profile", "--help"]);
    }
    #[test]
    fn dual_binary_install_applies_and_verifies_both_larp_and_znver5() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        fs::create_dir_all(root.join("bin")).unwrap();
        fs::write(root.join("bin/larp.exe"), b"v3").unwrap();
        fs::write(root.join("bin/larp-znver5.exe"), b"zen5").unwrap();

        let leaves = installed_engine_leaves(root, "larp-znver5.exe", LaunchTarget::Hosted);
        assert_eq!(leaves, vec!["larp.exe", "larp-znver5.exe"]);
        assert_eq!(
            hosted_args(2048, &leaves, HeapOnlySupport::Supported).unwrap(),
            vec![
                "nv-profile",
                "--mb",
                "2048",
                "--heap-only",
                "--exe",
                "larp.exe",
                "--exe",
                "larp-znver5.exe"
            ]
        );
        assert_eq!(
            nv_profile_query_args(&leaves, LaunchTarget::Hosted),
            vec![
                "nv-profile",
                "--exe",
                "larp.exe",
                "--exe",
                "larp-znver5.exe"
            ]
        );

        // If larp.exe is 2048 MiB but larp-znver5.exe is unset, parse_all_heaps returns None
        // so the launcher offers the fix for Zen 5 users upgrading from v0.6.3.
        let partial = "larp.exe: profile \"Larp (shader heap)\", shader heap 2048 MiB (0x80000000)\n\
                       larp-znver5.exe: shader heap not set (the driver's 512 MiB)\n";
        assert_eq!(parse_all_heaps(partial, &leaves), None);

        // If larp.exe is 2048 MiB and larp-znver5.exe is 1024 MiB, returns minimum (1024).
        let mixed = "larp.exe: profile \"Larp (shader heap)\", shader heap 2048 MiB (0x80000000)\n\
                     larp-znver5.exe: profile \"Larp (shader heap)\", shader heap 1024 MiB (0x40000000)\n";
        assert_eq!(parse_all_heaps(mixed, &leaves), Some(1024));

        // Once both are 2048 MiB, returns Some(2048).
        let both = "larp.exe: profile \"Larp (shader heap)\", shader heap 2048 MiB (0x80000000)\n\
                    larp-znver5.exe: profile \"Larp (shader heap)\", shader heap 2048 MiB (0x80000000)\n";
        assert_eq!(parse_all_heaps(both, &leaves), Some(2048));
    }
    const NATIVE_DIRECT_HELP: &str = "Configure the NVIDIA shader heap for this executable\n\nUsage: Native-VI.exe nv-profile [OPTIONS]\n\nOptions:\n      --set <MB>  Set the shader heap in MiB (1024, 2048, or 3072). Defaults to 3072.\n      --remove    Remove the shader heap profile created for this executable.\n      --force     Remove the profile while LARP_CACHE_DIR names a preset cache.\n      --status    Show the effective shader heap for this executable.\n  -h, --help      Print help\n";

    #[test]
    fn a_converted_game_and_a_hosted_engine_named_larp_exe_never_swap_commands() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        let native = LaunchTarget::NativeDirect;
        fs::create_dir_all(root.join("bin")).unwrap();
        for hosted in ["larp.exe", "larp-znver5.exe"] {
            fs::write(root.join("bin").join(hosted), b"hosted").unwrap();
        }
        for leaf in ["larp.exe", "Native-VI.exe"] {
            fs::write(root.join(leaf), b"native").unwrap();
            let rec = Record::observe(
                &root.join("nv-profile"),
                "rtx5090",
                "621.47",
                leaf,
                Some(3072),
                None,
            )
            .unwrap();
            assert_eq!(
                (rec.leaf.as_str(), rec.state, rec.target),
                (leaf, State::Offer, 3072)
            );
            let leaves = installed_engine_leaves(root, leaf, native);
            assert_eq!(leaves, [leaf]);
            assert_eq!(
                nv_profile_query_args(&leaves, native),
                ["nv-profile", "--status"]
            );
            let help =
                NATIVE_DIRECT_HELP.replace("Usage: Native-VI.exe", &format!("Usage: {leaf}"));
            let support = heap_only_support(Some((true, &help)));
            assert_eq!(support, HeapOnlySupport::Direct, "{leaf}");
            assert_eq!(
                nv_profile_install_args(3072, &leaves, support, native).unwrap(),
                ["nv-profile", "--set", "3072"]
            );
            for wrong in [
                HeapOnlySupport::Supported,
                HeapOnlySupport::Legacy,
                HeapOnlySupport::ProbeFailed,
            ] {
                assert!(nv_profile_install_args(2048, &leaves, wrong, native).is_err());
            }
            assert!(hosted_args(2048, &leaves, HeapOnlySupport::Direct).is_err());
            let unset = format!("{leaf}: shader heap not set (the driver's 512 MiB)\n");
            assert_eq!(parse_all_heaps(&unset, &leaves), None);
            let set = format!(
                "{leaf}: profile \"Larp (shader heap)\", shader heap 2048 MiB (0x80000000)\n"
            );
            assert_eq!(parse_all_heaps(&set, &leaves), Some(2048));
        }
        assert_eq!(
            installed_engine_leaves(root, "larp.exe", LaunchTarget::Hosted),
            ["larp.exe", "larp-znver5.exe"]
        );
        let hosted = ["larp.exe".to_owned()];
        assert_eq!(
            nv_profile_query_args(&hosted, LaunchTarget::Hosted),
            ["nv-profile", "--exe", "larp.exe"]
        );
        assert_eq!(
            hosted_args(2048, &hosted, HeapOnlySupport::Supported).unwrap(),
            [
                "nv-profile",
                "--mb",
                "2048",
                "--heap-only",
                "--exe",
                "larp.exe"
            ]
        );
        assert!(installed_engine_leaves(root, "larp-znver5.exe", native).is_empty());
        for hosted_help in [HOTFIX_HELP, V080_HELP, ENGINE_HELP, CAPTURED_LEGACY_HELP] {
            assert_ne!(
                heap_only_support(Some((true, hosted_help))),
                HeapOnlySupport::Direct
            );
        }
    }

    #[test]
    fn an_upgrade_keeps_the_heap_size_of_the_previous_install() {
        let d = tempfile::tempdir().unwrap();
        let leaves = ["larp.exe".to_owned()];
        let status = |own: &str, previous: Option<u32>| {
            let previous = previous.map_or(String::new(), |mib| {
                format!(
                    "previous install: shader heap {mib} MiB (0x{:08X})\n",
                    mib << 20
                )
            });
            ConfiguredHeap::parse(&format!("larp.exe: {own}\n{previous}"), &leaves)
        };
        let unset = "shader heap not set (the driver's 512 MiB)";
        let shared = "profile \"Larp (shader heap)\", shader heap 2048 MiB (0x80000000)";
        for (previous, wanted) in [
            (Some(3072), 3072),
            (Some(2048), 2048),
            (Some(1024), 2048),
            (Some(4096), 2048),
            (Some(2500), 2048),
            (None, 2048),
        ] {
            assert_eq!(status(unset, previous).wanted(2048), wanted, "{previous:?}");
        }
        let upgraded = status(shared, Some(3072));
        assert_eq!(
            (upgraded.configured, upgraded.wanted(2048)),
            (Some(2048), 3072)
        );

        let observe = |heap: ConfiguredHeap| {
            Record::observe(
                d.path(),
                "rtx4080",
                "621.47",
                "larp.exe",
                Some(heap.wanted(2048)),
                heap.configured,
            )
            .unwrap()
        };
        assert_eq!(observe(status(shared, None)).state, State::Adequate);
        let mut offer = observe(upgraded);
        assert_eq!((offer.state, offer.target), (State::Offer, 3072));
        offer.request(d.path(), false, || Ok(Some(3072))).unwrap();
        assert_eq!(offer.state, State::Verified);
        let raised = shared.replace("2048 MiB (0x80000000)", "3072 MiB (0xC0000000)");
        assert_eq!(observe(status(&raised, Some(3072))).state, State::Verified);
    }

    #[test]
    fn nv_heap_rejects_arbitrary_names_and_paths() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("nv-profile");
        for bad in [
            "",
            "evil.exe",
            "cmd.exe",
            "native-vi.exe",
            r"C:\Games\Native-VI.exe",
            r"..\Native-VI.exe",
            "bin/larp.exe",
            "bin/Native-VI.exe",
            "Native-VI.exe --set 1024",
        ] {
            assert!(
                Record::observe(&dir, "rtx5090", "621.47", bad, Some(2048), None).is_err(),
                "expected rejection for {bad:?}"
            );
            assert!(
                [LaunchTarget::Hosted, LaunchTarget::NativeDirect]
                    .into_iter()
                    .all(|launch| installed_engine_leaves(d.path(), bad, launch).is_empty()),
                "expected empty leaves for {bad:?}"
            );
        }
    }
    #[test]
    fn retry_from_stale_ui_copy_recovers_after_failure_and_timeout() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();

        // 1. UI starts with State::Offer. First attempt fails (e.g. UAC cancelled), persisting Failed.
        let mut worker_copy =
            Record::observe(dir, "rtx5090", "590.00", "larp.exe", Some(2048), None).unwrap();
        let mut stale_ui_copy = worker_copy.clone();
        assert_eq!(stale_ui_copy.state, State::Offer);
        assert!(
            worker_copy
                .request(dir, true, || Err(anyhow::anyhow!("UAC dialog cancelled")))
                .is_err()
        );
        assert_eq!(worker_copy.state, State::Failed);

        // 2. Retrying with the stale Offer copy (without restart) must NOT wedge on disk mismatch.
        stale_ui_copy
            .request(dir, true, || Ok(Some(2048)))
            .expect("retry from stale UI copy after failure must succeed");
        assert_eq!(stale_ui_copy.state, State::Verified);
        assert_eq!(stale_ui_copy.last_read, Some(2048));

        // 3. Timeout path leaves State::Requested on disk; retry from stale Offer copy must also recover.
        let mut t_worker =
            Record::observe(dir, "rtx4090", "590.00", "larp.exe", Some(2048), None).unwrap();
        let mut t_stale = t_worker.clone();
        assert!(
            t_worker
                .request(dir, true, || {
                    Err(std::io::Error::from(std::io::ErrorKind::TimedOut).into())
                })
                .is_err()
        );
        assert_eq!(t_worker.state, State::Requested);
        t_stale
            .request(dir, true, || Ok(Some(2048)))
            .expect("retry from stale UI copy after timeout must succeed");
        assert_eq!(t_stale.state, State::Verified);
    }
    #[test]
    fn user_configured_4096_mib_is_adequate_and_never_downgraded() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();

        assert_eq!(
            parse_heap(
                "larp.exe: profile \"Larp (shader heap)\", shader heap 4096 MiB (0x10000000)\n",
                "larp.exe"
            ),
            Some(4096)
        );

        let mut rec =
            Record::observe(dir, "rtx5090", "621.47", "larp.exe", Some(2048), Some(4096)).unwrap();
        assert_eq!(rec.state, State::Adequate);
        assert_eq!(rec.target, 2048);
        assert_eq!(rec.last_read, Some(4096));

        // Neither normal request nor manual retry may downgrade 4096 MiB to 2048 MiB.
        assert!(rec.request(dir, false, || Ok(Some(2048))).is_err());
        assert!(rec.request(dir, true, || Ok(Some(2048))).is_err());
        assert_eq!(rec.last_read, Some(4096));

        // Install target validation remains honest to NVIDIA DRS 0x001ABC0F supported targets (1024 | 2048).
        assert!(
            Record::observe(dir, "rtx5090", "621.47", "larp.exe", Some(4096), Some(4096)).is_err()
        );
    }
}

#[cfg(any(windows, test))]
pub(crate) fn bounded(
    child: &mut std::process::Child,
    limit: std::time::Duration,
) -> Result<std::process::ExitStatus> {
    use wait_timeout::ChildExt;
    if let Some(status) = child.wait_timeout(limit)? {
        return Ok(status);
    }
    let _ = child.kill();
    let _ = child.wait();
    Err(std::io::Error::from(std::io::ErrorKind::TimedOut).into())
}
#[test]
fn timeout_pending() {
    if std::env::var_os("LARP_SLEEP").is_some() {
        std::thread::sleep(std::time::Duration::from_secs(20));
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    let mut r = Record::observe(dir, "gpu", "driver", "larp.exe", Some(2048), Some(512)).unwrap();
    assert!(
        r.request(dir, false, || {
            let mut child = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "nv_heap::timeout_pending"])
                .env("LARP_SLEEP", "1")
                .spawn()?;
            bounded(&mut child, std::time::Duration::from_millis(50))?;
            Ok(None)
        })
        .is_err()
    );
    assert_eq!(r.state, State::Requested);
    assert_eq!(
        Record::observe(dir, "gpu", "driver", "larp.exe", Some(2048), Some(2048))
            .unwrap()
            .state,
        State::Verified
    )
}

#[test]
fn wine_skips_drs_probes_and_health_warnings() {
    let d = tempfile::tempdir().unwrap();
    let offer = Record::observe(
        d.path(),
        "RTX 4090",
        "621.47",
        "larp.exe",
        Some(2048),
        Some(512),
    )
    .unwrap();
    let unset =
        Record::observe(d.path(), "RTX 4090", "621.47", "larp.exe", Some(2048), None).unwrap();
    // Wine = true: skip DRS probes and return None for health heap reading even for unset / 512 MiB.
    assert!(!should_probe_drs(Some(0x10de), Some(24 * 1024), true));
    assert_eq!(effective_health_heap_mib(None, true), None);
    assert_eq!(effective_health_heap_mib(Some(&unset), true), None);
    assert_eq!(effective_health_heap_mib(Some(&offer), true), None);
    // Native Windows = false: keep existing behavior unchanged.
    assert!(should_probe_drs(Some(0x10de), Some(24 * 1024), false));
    assert_eq!(effective_health_heap_mib(Some(&offer), false), Some(512));
    assert_eq!(effective_health_heap_mib(Some(&unset), false), Some(512));
    {
        let _guard = override_wine_for_test(true);
        assert!(is_running_under_wine());
    }
    {
        let _guard = override_wine_for_test(false);
        assert!(!is_running_under_wine());
    }
}
