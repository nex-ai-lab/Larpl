use super::*;
use std::{ffi::OsStr, sync::atomic::AtomicBool, thread::JoinHandle, time::Duration};

const OLD: &str = "cache-w5-experimental";
const CURRENT: &str = "cache-v06";
const KEY: &str = "LARP_CACHE_DIR";

pub(super) fn real_directory(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    meta.is_dir() && !meta.is_symlink()
}

fn eligible(release: &discover::Release) -> bool {
    release.legacy
        && legacy::canonical(&release.version) == legacy::V06
        && release.paths.get(KEY).is_some_and(|v| v == CURRENT)
}

fn check(root: &Path) -> Result<()> {
    ensure!(real_directory(root), "Unsafe install directory");
    ensure!(
        !frontier::env_file(root)?.contains_key(KEY) && std::env::var_os(KEY).is_none(),
        "Cache override in use"
    );
    core::inside(root, Path::new(CURRENT))?;
    Ok(())
}

fn allowed(name: &OsStr, depth: usize, cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Scan cancelled");
    ensure!(
        depth < 64 && !name.eq_ignore_ascii_case("cache") && !name.eq_ignore_ascii_case(CURRENT),
        "Unexpected cache entry"
    );
    Ok(())
}

#[cfg(unix)]
fn walk(root: &Path, delete: bool, cancel: &AtomicBool) -> Result<u64> {
    use rustix::fs::{self as at, AtFlags, Dir, Mode, OFlags};
    use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
    const FLAGS: OFlags = OFlags::RDONLY
        .union(OFlags::CLOEXEC)
        .union(OFlags::NOFOLLOW)
        .union(OFlags::NONBLOCK);
    fn visit(
        parent: &fs::File,
        name: &OsStr,
        depth: usize,
        delete: bool,
        cancel: &AtomicBool,
    ) -> Result<u64> {
        allowed(name, depth, cancel)?;
        #[cfg(target_os = "linux")]
        let child: fs::File = at::openat2(
            parent,
            name,
            FLAGS,
            Mode::empty(),
            at::ResolveFlags::NO_XDEV | at::ResolveFlags::BENEATH | at::ResolveFlags::NO_SYMLINKS,
        )?
        .into();
        #[cfg(not(target_os = "linux"))]
        let child: fs::File = at::openat(parent, name, FLAGS, Mode::empty())?.into();
        let info = child.metadata()?;
        ensure!(
            info.dev() == parent.metadata()?.dev(),
            "Mounted cache entry"
        );
        let mut bytes = 0u64;
        if info.is_dir() {
            for entry in Dir::read_from(&child)? {
                let entry = entry?;
                let raw = entry.file_name().to_bytes();
                if matches!(raw, b"." | b"..") {
                    continue;
                }
                bytes = bytes
                    .checked_add(visit(
                        &child,
                        OsStr::from_bytes(raw),
                        depth + 1,
                        delete,
                        cancel,
                    )?)
                    .context("Cache size overflow")?;
            }
        } else {
            ensure!(
                depth > 0 && info.is_file() && info.nlink() == 1,
                "Unexpected cache entry"
            );
            bytes = info.len();
        }
        if delete {
            let now = at::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW)?;
            ensure!(
                now.st_ino == info.ino() && now.st_dev == info.dev(),
                "Cache changed"
            );
            at::unlinkat(
                parent,
                name,
                if info.is_dir() {
                    AtFlags::REMOVEDIR
                } else {
                    AtFlags::empty()
                },
            )?;
        }
        Ok(bytes)
    }
    let base: fs::File = at::open(root, FLAGS | OFlags::DIRECTORY, Mode::empty())?.into();
    visit(&base, OsStr::new(OLD), 0, delete, cancel)
}

#[cfg(windows)]
fn walk(root: &Path, delete: bool, cancel: &AtomicBool) -> Result<u64> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows::Win32::{Foundation::HANDLE, Storage::FileSystem::*};
    fn pin(path: &Path, delete: bool) -> Result<(fs::File, BY_HANDLE_FILE_INFORMATION)> {
        let file = fs::OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES.0 | if delete { DELETE.0 } else { 0 })
            .share_mode(FILE_SHARE_READ.0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT.0 | FILE_FLAG_BACKUP_SEMANTICS.0)
            .open(path)?;
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        unsafe { GetFileInformationByHandle(HANDLE(file.as_raw_handle()), &mut info)? };
        ensure!(
            info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0 == 0,
            "Cache reparse point"
        );
        Ok((file, info))
    }
    fn visit(path: &Path, depth: usize, delete: bool, cancel: &AtomicBool) -> Result<u64> {
        allowed(path.file_name().context("Missing name")?, depth, cancel)?;
        let (file, info) = pin(path, delete)?;
        let mut bytes = 0u64;
        if info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY.0 != 0 {
            for entry in fs::read_dir(path)? {
                bytes = bytes
                    .checked_add(visit(&entry?.path(), depth + 1, delete, cancel)?)
                    .context("Cache size overflow")?;
            }
        } else {
            ensure!(
                depth > 0 && info.nNumberOfLinks == 1,
                "Unexpected cache entry"
            );
            bytes = (u64::from(info.nFileSizeHigh) << 32) | u64::from(info.nFileSizeLow);
        }
        if delete {
            let flag = FILE_DISPOSITION_INFO { DeleteFile: true };
            unsafe {
                SetFileInformationByHandle(
                    HANDLE(file.as_raw_handle()),
                    FileDispositionInfo,
                    (&raw const flag).cast(),
                    size_of_val(&flag) as u32,
                )?
            };
        }
        Ok(bytes)
    }
    let (_base, _) = pin(root, false)?;
    visit(&root.canonicalize()?.join(OLD), 0, delete, cancel)
}

fn size(root: &Path, cancel: &AtomicBool) -> Result<u64> {
    check(root)?;
    walk(root, false, cancel)
}

fn remove(
    root: &Path,
    expected: u64,
    verify: impl FnOnce() -> Result<discover::Release>,
) -> Result<u64> {
    ensure!(real_directory(root), "Unsafe install directory");
    let _lock = core::lock(root, ".launcher-start.lock")?;
    let release = verify()?;
    ensure!(eligible(&release), "Old cache may be active");
    let cancel = AtomicBool::new(false);
    ensure!(
        size(root, &cancel)? == expected,
        "Cache changed. Reopen the launcher."
    );
    launch::ensure_idle(root)?;
    check(root)?;
    walk(root, true, &cancel)
}

pub(super) fn readable(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.0} MB", bytes as f64 / 1e6)
    } else if bytes >= 1000 {
        format!("{:.0} KB", bytes as f64 / 1e3)
    } else {
        format!("{bytes} B")
    }
}

#[derive(Default)]
pub(super) struct Cleanup {
    worker: Option<JoinHandle<Result<u64>>>,
    cancel: Arc<AtomicBool>,
    bytes: Option<u64>,
    armed: Option<Instant>,
}
impl Drop for Cleanup {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl Cleanup {
    pub(super) fn scan(&mut self, root: PathBuf, release: &discover::Release) {
        if eligible(release) {
            let cancel = self.cancel.clone();
            self.worker = std::thread::Builder::new()
                .spawn(move || size(&root, &cancel))
                .ok();
        }
    }
    pub(super) fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub(super) fn pending(&self) -> bool {
        self.worker.is_some()
    }
    pub(super) fn poll(&mut self) {
        if self.worker.as_ref().is_some_and(|w| w.is_finished()) {
            self.bytes = self
                .worker
                .take()
                .unwrap()
                .join()
                .ok()
                .and_then(Result::ok)
                .filter(|v| *v > 0);
        }
        if self
            .armed
            .is_some_and(|t| t.elapsed() > Duration::from_secs(8))
        {
            self.disarm();
        }
    }
    pub(super) fn disarm(&mut self) {
        self.armed = None
    }
    pub(super) fn armed(&self) -> bool {
        self.armed.is_some()
    }
    pub(super) fn label(&self, home: bool) -> Option<String> {
        let amount = readable(self.bytes?);
        Some(if self.armed() {
            format!("Click again to delete {amount} old v0.5 cache")
        } else if home {
            format!("Old v0.5 cache · {amount}")
        } else {
            format!("Clean up old v0.5 shader cache · {amount}")
        })
    }
}
fn confirm_dwell() -> Duration {
    #[cfg(windows)]
    let millis =
        unsafe { windows::Win32::UI::Input::KeyboardAndMouse::GetDoubleClickTime() }.max(600);
    #[cfg(not(windows))]
    let millis = 600u32;
    Duration::from_millis(millis.into())
}

impl AppState {
    pub(super) fn clean_old(&mut self, confirmed: bool) -> Result<()> {
        ensure!(
            self.writable() && !self.busy() && self.release.as_ref().is_some_and(eligible),
            "Cleanup unavailable"
        );
        let bytes = self.cleanup.bytes.context("No old cache found")?;
        if !confirmed {
            self.cleanup.armed = Some(Instant::now());
            self.focus = CONFIRM_CLEAN;
            return Ok(());
        }
        let elapsed = self
            .cleanup
            .armed
            .context("Confirmation expired")?
            .elapsed();
        if elapsed < confirm_dwell() {
            self.toast("Wait a moment, then click again to confirm".into(), None);
            return Ok(());
        }
        self.cleanup.disarm();
        ensure!(elapsed <= Duration::from_secs(8), "Confirmation expired");
        let root = self.root.clone();
        self.start("Cleaning old v0.5 shader cache", move |_| {
            remove(&root, bytes, || discover::verify(&root)).map(Job::Cleaned)
        })?;
        self.cleanup.bytes = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn install(root: &Path) -> Result<AppState> {
        let mut a = smoke::fixture(root, None, root.join("art"))?;
        let r = a.release.as_mut().unwrap();
        r.version = "v0.6.0".into();
        r.paths.insert(KEY.into(), CURRENT.into());
        fs::create_dir(root.join(CURRENT))?;
        fs::write(root.join(CURRENT).join("keep"), b"untouched")?;
        fs::create_dir_all(root.join(OLD).join("pipelines"))?;
        fs::write(root.join(OLD).join("a"), [0; 37])?;
        fs::write(root.join(OLD).join("pipelines/b"), [1; 73])?;
        Ok(a)
    }
    #[test]
    fn rejects_old_versions_active_legacy_and_changed_overrides() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let mut a = install(root)?;
        let mut r = a.release.take().unwrap();
        for v in [
            "v0.5.1",
            "v0.5.2",
            "v0.5.2-hotfix-experimental",
            "v0.5.3",
            "v0.5.3-experimental",
            "v0.5.3-hotfix-experimental",
        ] {
            r.version = v.into();
            assert!(!eligible(&r));
            a.cleanup.scan(root.into(), &r);
            assert!(!a.cleanup.pending());
        }
        r.version = legacy::V06.into();
        r.paths.insert(KEY.into(), OLD.into());
        assert!(!eligible(&r));
        assert!(remove(root, 110, || Ok(r)).is_err());
        assert_eq!(size(root, &AtomicBool::new(false))?, 110);
        fs::write(root.join("env.ini"), format!("larp_cache_dir = {OLD}"))?;
        let mut b = smoke::fixture(root, None, root.join("art"))?;
        let mut r = b.release.take().unwrap();
        r.version = legacy::V06.into();
        r.paths.insert(KEY.into(), CURRENT.into());
        assert!(remove(root, 110, || Ok(r)).is_err());
        assert!(root.join(OLD).join("a").is_file());
        Ok(())
    }
    #[test]
    fn only_old_tree_removed_with_exact_total() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let mut a = install(root)?;
        assert!(size(root, &AtomicBool::new(true)).is_err());
        let total = size(root, &AtomicBool::new(false))?;
        assert_eq!(total, 110);
        assert_eq!(readable(15_400_000_000), "15.4 GB");
        assert_eq!(readable(820_000_000), "820 MB");
        assert_eq!(
            remove(root, total, || Ok(a.release.take().unwrap()))?,
            total
        );
        assert!(!root.join(OLD).exists());
        assert_eq!(fs::read(root.join(CURRENT).join("keep"))?, b"untouched");
        assert!(root.join("options.ini").is_file());
        assert!(root.join("data/1234ABCD/settings.ini").is_file());
        assert!(!root.join("lmb.toml").exists());
        Ok(())
    }
    #[test]
    fn stale_size_and_launch_lock_refuse_cleanup() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let mut a = install(root)?;
        let lock = core::lock(root, ".launcher-start.lock")?;
        assert!(remove(root, 110, || panic!()).is_err());
        drop(lock);
        assert!(remove(root, 109, || Ok(a.release.take().unwrap())).is_err());
        assert!(root.join(OLD).is_dir());
        Ok(())
    }
    #[test]
    fn top_level_nested_and_active_links_are_refused() -> Result<()> {
        #[cfg(unix)]
        use std::os::unix::fs::symlink as link;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_dir as link;
        for location in [OLD, "cache-w5-experimental/nested", CURRENT] {
            let d = tempfile::tempdir()?;
            let root = d.path();
            let mut a = install(root)?;
            let path = root.join(location);
            if path.exists() {
                fs::rename(&path, root.join("original"))?;
            }
            let target = root.join("sibling");
            fs::create_dir(&target)?;
            fs::write(target.join("keep"), "safe")?;
            link(&target, &path)?;
            assert!(size(root, &AtomicBool::new(false)).is_err());
            assert!(remove(root, 110, || Ok(a.release.take().unwrap())).is_err());
            assert_eq!(fs::read(target.join("keep"))?, b"safe");
        }
        Ok(())
    }
    #[test]
    fn root_link_and_non_directory_refused() -> Result<()> {
        #[cfg(unix)]
        use std::os::unix::fs::symlink as link;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_dir as link;
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        fs::create_dir(&root)?;
        let mut app = install(&root)?;
        let alias = d.path().join("alias");
        link(&root, &alias)?;
        assert!(size(&alias, &AtomicBool::new(false)).is_err());
        fs::rename(root.join(OLD), root.join("original"))?;
        fs::write(root.join(OLD), b"unexpected")?;
        assert!(remove(&root, 10, || Ok(app.release.take().unwrap())).is_err());
        assert_eq!(fs::read(root.join(OLD))?, b"unexpected");
        Ok(())
    }
    #[test]
    fn running_game_refuses_removal() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let mut a = install(root)?;
        let exe = root.join("larp.exe");
        fs::copy(std::env::current_exe()?, &exe)?;
        let mut child = std::process::Command::new(exe)
            .args(["--exact", "gui::smoke::idle_title_fixture"])
            .env("LARP_IDLE_FIXTURE", "1")
            .stdin(std::process::Stdio::piped())
            .spawn()?;
        std::thread::sleep(Duration::from_millis(150));
        let result = remove(root, 110, || Ok(a.release.take().unwrap()));
        assert!(child.wait()?.success());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("game already running")
        );
        assert!(root.join(OLD).join("a").is_file());
        Ok(())
    }
    #[cfg(windows)]
    #[test]
    fn ntfs_junction_refused_and_external_sentinel_intact() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        let mut a = install(&root)?;
        let sentinel = d.path().join("external-sentinel");
        fs::create_dir(&sentinel)?;
        let file = sentinel.join("keep");
        fs::write(&file, b"unchanged")?;
        let junction = root.join(OLD).join("nested");
        println!(
            "cmd /c mklink /J {} {}",
            junction.display(),
            sentinel.display()
        );
        let output = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(&junction)
            .arg(&sentinel)
            .output()?;
        ensure!(output.status.success(), "{output:?}");
        println!("{}", String::from_utf8_lossy(&output.stdout).trim());
        let scan = size(&root, &AtomicBool::new(false)).unwrap_err();
        let deletion = remove(&root, 110, || Ok(a.release.take().unwrap())).unwrap_err();
        assert_eq!(scan.to_string(), "Cache reparse point");
        assert_eq!(deletion.to_string(), "Cache reparse point");
        assert!(sentinel.is_dir());
        assert_eq!(fs::read_dir(&sentinel)?.count(), 1);
        assert_eq!(fs::read(&file)?, b"unchanged");
        assert_eq!(fs::read(root.join(OLD).join("a"))?, [0; 37]);
        println!(
            "scan refused ({scan}), remove refused ({deletion}), external-sentinel/keep intact (9 bytes), old tree intact"
        );
        fs::remove_dir(junction)?;
        Ok(())
    }

    #[test]
    fn double_click_after_repaint_cannot_confirm() -> Result<()> {
        let d = tempfile::tempdir()?;
        let mut a = install(d.path())?;
        a.cleanup.bytes = Some(110);
        assert!(confirm_dwell() >= Duration::from_millis(600));
        for page in [Page::Home, Page::Shader] {
            a.goto(page);
            a.paint(OutputSpec::new(1280, 800, 1))?;
            a.soft_publish();
            smoke::click(&mut a, CLEAN)?;
            a.paint(OutputSpec::new(1280, 800, 1))?;
            a.soft_publish();
            smoke::click(&mut a, CONFIRM_CLEAN)?;
            assert!(a.cleanup.armed() && !a.busy());
            assert!(a.message.contains("click again"));
            a.cleanup.armed = Some(Instant::now() - Duration::from_secs(9));
            assert!(smoke::click(&mut a, CONFIRM_CLEAN).is_err());
            assert!(!a.cleanup.armed() && !a.busy());
        }
        Ok(())
    }

    #[test]
    fn both_buttons_arm_disarm_and_reverify_on_worker_after_dwell() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let mut a = install(root)?;
        a.cleanup.scan(root.into(), a.release.as_ref().unwrap());
        let start = Instant::now();
        while a.cleanup.pending() {
            assert!(start.elapsed() < Duration::from_secs(10));
            a.poll()?;
            std::thread::yield_now();
        }
        for page in [Page::Home, Page::Shader] {
            a.goto(page);
            assert!(!a.cleanup.armed());
            a.paint(OutputSpec::new(1280, 800, 1))?;
            a.soft_publish();
            smoke::click(&mut a, CLEAN)?;
            smoke::click(&mut a, CLEAN)?;
            assert!(a.cleanup.armed() && !a.busy());
            assert!(
                a.cleanup
                    .label(true)
                    .unwrap()
                    .contains("Click again to delete 110 B")
            );
        }
        a.paint(OutputSpec::new(1280, 800, 1))?;
        a.soft_publish();
        a.cleanup.armed = Some(Instant::now() - confirm_dwell());
        smoke::click(&mut a, CONFIRM_CLEAN)?;
        assert!(a.busy());
        while !a.task.as_ref().unwrap().worker.is_finished() {
            std::thread::yield_now();
        }
        assert!(a.poll().is_err());
        assert!(root.join(OLD).is_dir());
        Ok(())
    }
}
