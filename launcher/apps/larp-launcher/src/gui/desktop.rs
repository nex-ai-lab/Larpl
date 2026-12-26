use super::*;
use std::os::windows::ffi::OsStringExt;
use windows::{
    Win32::{
        System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, CoTaskMemFree, IPersistFile},
        UI::Shell::{
            FOLDERID_Desktop, IShellLinkW, KF_FLAG_DEFAULT, SHGetKnownFolderPath, ShellLink,
        },
    },
    core::{HSTRING, Interface},
};

const NAME: &str = "LMB Launcher.lnk";

pub(super) fn folder() -> Result<PathBuf> {
    unsafe {
        let path = SHGetKnownFolderPath(&FOLDERID_Desktop, KF_FLAG_DEFAULT, None)?;
        let dir = std::ffi::OsString::from_wide(path.as_wide());
        CoTaskMemFree(Some(path.0.cast()));
        Ok(dir.into())
    }
}

fn link() -> Result<IShellLinkW> {
    Ok(unsafe { CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)? })
}

pub(super) fn create(root: &Path, desktop: &Path) -> Result<()> {
    let root = core::resolved_root(root)?;
    let candidate = core::current_launcher_exe(&root);
    let leaf = candidate
        .file_name()
        .context("Missing launcher executable name")?;
    let target = core::inside(&root, Path::new(leaf))?;
    ensure!(target.is_file(), "Cannot find launcher executable");
    let path = core::inside(desktop, Path::new(NAME))?;
    ensure!(!path.try_exists()?, "Desktop shortcut already exists");
    let tmp = tempfile::Builder::new()
        .suffix(".lnk")
        .tempfile_in(desktop)?
        .into_temp_path();
    unsafe {
        let shortcut = link()?;
        shortcut.SetPath(&HSTRING::from(target.as_os_str()))?;
        shortcut.SetWorkingDirectory(&HSTRING::from(root.as_os_str()))?;
        shortcut
            .cast::<IPersistFile>()?
            .Save(&HSTRING::from(tmp.as_os_str()), true)?;
    }
    tmp.persist_noclobber(path)?;
    Ok(())
}

#[test]
fn desktop_shortcut_in_temp_folder() -> Result<()> {
    use windows::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize, STGM_READ,
    };
    let d = tempfile::tempdir()?;
    let root = core::resolved_root(d.path())?.join("Sample Title");
    let desktop = d.path().join("Desktop");
    fs::create_dir(&desktop)?;
    fs::create_dir(&root)?;
    let target = root.join("larp-launcher.exe");
    fs::write(&target, b"fixture")?;
    unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
    }
    let result = (|| -> Result<()> {
        create(&root, &desktop)?;
        assert!(create(&root, &desktop).is_err());
        let shortcut = link()?;
        let mut exe = [0; 1024];
        let mut dir = [0; 1024];
        unsafe {
            shortcut.cast::<IPersistFile>()?.Load(
                &HSTRING::from(desktop.join("LMB Launcher.lnk").as_os_str()),
                STGM_READ,
            )?;
            shortcut.GetPath(&mut exe, std::ptr::null_mut(), 0)?;
            shortcut.GetWorkingDirectory(&mut dir)?;
        }
        let decode = |b: &[u16]| {
            PathBuf::from(std::ffi::OsString::from_wide(
                b.split(|v| *v == 0).next().unwrap(),
            ))
        };
        assert_eq!(decode(&exe), target);
        assert_eq!(decode(&dir), root);
        Ok(())
    })();
    unsafe {
        CoUninitialize();
    }
    result
}
