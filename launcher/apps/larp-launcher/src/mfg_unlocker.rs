use crate::updater::HttpClient;
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const DIR: &str = "bin/mfg";
const NAMES: [&str; 2] = ["MFGUnlocker.dll", "winmm.dll"];
const MAX_DLL: u64 = 64 << 20;
const PICK_DLL: &str = "Choose a 64-bit winmm.dll or MFGUnlocker.dll, or a ZIP containing one";

pub const RELEASE: MfgRelease<'static> = MfgRelease {
    url: "https://github.com/dashdogy/MFG-Unlocker/releases/download/v1.7.3/MFGUnlocker-v1.7.3.zip",
    archive_sha256: "004a22747fd00aa0ea906b5d9a6f2f7ef35578631b7f3849da73cba811cd1222",
    dll_sha256: "ae31d1d40ad47c017e7a61c94b40ee828475ebc544bf4a84711c70b7fa46db7c",
};
pub const DOWNLOAD_LABEL: &str = "Download MFG-Unlocker 1.7.3";

#[derive(Clone, Copy)]
pub struct MfgRelease<'a> {
    pub url: &'a str,
    pub archive_sha256: &'a str,
    pub dll_sha256: &'a str,
}

#[derive(Debug)]
pub struct DownloadedUnlocker(Vec<u8>);

impl MfgRelease<'_> {
    pub fn download(self, http: &impl HttpClient) -> Result<DownloadedUnlocker> {
        let zip = http
            .get_bytes(self.url, MAX_DLL as usize)
            .context("Could not download the MFG Unlocker. You can also locate a DLL or ZIP")?;
        ensure!(
            zip.len() as u64 <= MAX_DLL,
            "Download exceeds the 64 MiB limit"
        );
        verify_sha256(&zip, self.archive_sha256, "MFG Unlocker ZIP")?;
        let (index, data) = zip_dll(Cursor::new(zip))?;
        ensure!(index == 0, "The MFG Unlocker ZIP must contain {}", NAMES[0]);
        verify_sha256(&data, self.dll_sha256, NAMES[0])?;
        validate_dll(&data)?;
        Ok(DownloadedUnlocker(data))
    }
}

impl DownloadedUnlocker {
    pub fn install(self, root: &Path) -> Result<&'static str> {
        install_dll(root, 0, &self.0, None)
    }
}

fn verify_sha256(bytes: &[u8], expected: &str, label: &str) -> Result<()> {
    ensure!(
        format!("{:x}", Sha256::digest(bytes)) == expected,
        "{label} failed SHA-256 verification"
    );
    Ok(())
}

fn proxy_index(name: &str) -> Option<usize> {
    NAMES.iter().position(|dll| dll.eq_ignore_ascii_case(name))
}

fn open_picked(picked: &Path) -> Result<File> {
    let file = File::open(picked).context("Could not open the selected file")?;
    ensure!(
        file.metadata()?.is_file(),
        "Choose a regular DLL or ZIP file"
    );
    Ok(file)
}

fn read_dll(reader: impl Read, size: u64) -> Result<Vec<u8>> {
    ensure!(
        (1..=MAX_DLL).contains(&size),
        "The unlocker DLL must be between 1 byte and 64 MiB"
    );
    let mut data = Vec::new();
    reader.take(size + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 == size,
        "The unlocker DLL size differs from its declared size"
    );
    Ok(data)
}

fn validate_dll(data: &[u8]) -> Result<()> {
    crate::mods::pe::validate_x64_dll_bytes(data).context(PICK_DLL)?;
    Ok(())
}

// ZipArchive indexes entries by filename and can hide repeated identical paths.
// Count the central headers without opening their compressed data.
pub(crate) fn check_zip_entry_count(
    mut file: impl Read + Seek,
    mut offset: u64,
    count: usize,
) -> Result<()> {
    const CENTRAL_HEADER: &[u8; 4] = b"PK\x01\x02";
    for _ in 0..count {
        file.seek(SeekFrom::Start(offset))?;
        let mut header = [0; 46];
        file.read_exact(&mut header)?;
        ensure!(&header[..4] == CENTRAL_HEADER, "Invalid ZIP directory");
        let field_len = |at| u64::from(u16::from_le_bytes([header[at], header[at + 1]]));
        offset += 46 + field_len(28) + field_len(30) + field_len(32);
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut signature = [0; 4];
    file.read_exact(&mut signature)?;
    ensure!(
        &signature != CENTRAL_HEADER,
        "Ambiguous ZIP archive: it contains duplicate entry paths"
    );
    Ok(())
}

pub(crate) fn check_zip_entry_path<R: Read>(entry: &zip::read::ZipFile<'_, R>) -> Result<()> {
    let name = entry.name();
    ensure!(
        entry.enclosed_name().is_some()
            && !name.starts_with(['/', '\\'])
            && !name.contains(':')
            && !name.split(['/', '\\']).any(|part| part == ".."),
        "Unsafe ZIP entry path {name:?}"
    );
    Ok(())
}

fn zip_dll(reader: impl Read + Seek) -> Result<(usize, Vec<u8>)> {
    let mut archive = zip::ZipArchive::new(reader).context("Could not open the ZIP archive")?;
    let mut candidates = [Vec::new(), Vec::new()];
    for i in 0..archive.len() {
        let entry = archive.by_index_raw(i)?;
        let name = entry.name();
        let leaf = name.rsplit(['/', '\\']).next().unwrap_or_default();
        check_zip_entry_path(&entry)?;
        ensure!(
            entry.size() <= MAX_DLL,
            "ZIP entry {name:?} exceeds the 64 MiB uncompressed limit"
        );
        if !entry.is_dir()
            && let Some(index) = proxy_index(leaf)
        {
            ensure!(!entry.is_symlink(), "ZIP entry {name:?} is a symbolic link");
            candidates[index].push(i);
        }
    }

    // Prefer the dedicated unlocker when both supported names are present.
    let Some((index, entries)) = candidates.iter().enumerate().find(|(_, v)| !v.is_empty()) else {
        bail!("{PICK_DLL}");
    };
    ensure!(
        entries.len() == 1,
        "Ambiguous ZIP archive: it contains more than one {}",
        NAMES[index]
    );
    let entry = archive.by_index(entries[0])?;
    let size = entry.size();
    let data = read_dll(entry, size)?;
    let (offset, count) = (archive.central_directory_start(), archive.len());
    check_zip_entry_count(archive.into_inner(), offset, count)?;
    Ok((index, data))
}

fn local_paths(root: &Path) -> Result<[PathBuf; 2]> {
    let dir = crate::inside(root, Path::new(DIR)).context("Could not access bin\\mfg")?;
    let paths = NAMES.map(|name| dir.join(name));
    for path in &paths {
        crate::no_link(path).with_context(|| format!("Could not access {}", path.display()))?;
        ensure!(
            !path.try_exists()? || path.is_file(),
            "{} must be a regular DLL file",
            path.display()
        );
    }
    Ok(paths)
}

pub fn installed_mfg_unlockers(root: &Path) -> impl Iterator<Item = &'static str> {
    NAMES.into_iter().filter(|name| {
        crate::inside(root, &Path::new(DIR).join(name)).is_ok_and(|path| path.is_file())
    })
}

pub(crate) fn installed_proxy(root: &Path) -> Option<PathBuf> {
    installed_mfg_unlockers(root)
        .last()
        .map(|name| root.join("bin").join("mfg").join(name))
}

/// Install a user-supplied DLL and return its canonical filename.
pub fn install_mfg_unlocker(root: &Path, picked: &Path) -> Result<&'static str> {
    let is_zip = picked
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));
    let (index, data) = if is_zip {
        zip_dll(open_picked(picked)?)?
    } else {
        let index = picked
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(proxy_index)
            .context(PICK_DLL)?;
        let file = open_picked(picked)?;
        let size = file.metadata()?.len();
        (index, read_dll(file, size)?)
    };

    validate_dll(&data)?;
    install_dll(root, index, &data, (!is_zip).then_some(picked))
}

fn install_dll(
    root: &Path,
    index: usize,
    data: &[u8],
    source: Option<&Path>,
) -> Result<&'static str> {
    let paths = local_paths(root)?;
    let dest = &paths[index];
    let alternate = &paths[1 - index];
    let dir = dest.parent().unwrap();
    fs::create_dir_all(dir).context("Could not create bin\\mfg")?;
    let same_path = match source {
        Some(path) if dest.is_file() => path.canonicalize()? == dest.canonicalize()?,
        _ => false,
    };
    let replacement = if same_path {
        None
    } else {
        let mut temp = tempfile::NamedTempFile::new_in(dir)?;
        temp.write_all(data)?;
        temp.as_file().sync_all()?;
        Some(temp)
    };

    mark_menu_seen(root).context("Could not update RTX40MFG-UI.ini")?;

    // Set the alternate aside before publishing so there is only one active proxy.
    let previous = if alternate.is_file() && replacement.is_some() {
        let backup = tempfile::tempdir_in(dir)?;
        fs::rename(
            alternate,
            backup.path().join(alternate.file_name().unwrap()),
        )
        .with_context(|| format!("Could not remove the previous {}", NAMES[1 - index]))?;
        Some(backup)
    } else {
        None
    };

    if let Some(temp) = replacement {
        // persist overwrites atomically, including on Windows.
        if let Err(error) = temp.persist(dest) {
            if let Some(backup) = previous {
                let saved = backup.path().join(alternate.file_name().unwrap());
                if let Err(restore) = fs::rename(saved, alternate) {
                    let path = backup.keep();
                    bail!(
                        "Could not install {} ({error}); restore the previous DLL from {} ({restore})",
                        NAMES[index],
                        path.display()
                    );
                }
            }
            return Err(error).with_context(|| format!("Could not install {}", NAMES[index]));
        }
    } else {
        delete_if_present(alternate)?;
    }
    Ok(NAMES[index])
}

fn mark_menu_seen(root: &Path) -> Result<()> {
    use larp_settings::store::Ini;
    const SECTION: &str = "Overlay";
    const KEY: &str = "FirstLaunchMenuShown";
    let path = crate::inside(root, Path::new("RTX40MFG-UI.ini"))?;
    if !path.try_exists()? {
        return crate::atomic(&path, b"[Overlay]\r\nFirstLaunchMenuShown=1\r\n");
    }

    let original = crate::read(&path, 4 << 20)?;
    if original.is_empty() {
        return crate::atomic(&path, b"[Overlay]\r\nFirstLaunchMenuShown=1\r\n");
    }
    let (mut ini, single_byte) = match Ini::decode(&original) {
        Ok(ini) => (ini, false),
        Err(e) => {
            // Round-trip legacy single-byte Windows INIs without changing non-ASCII bytes.
            // Leave malformed Unicode files and binary data intact.
            if original.contains(&0)
                || [&b"\xff\xfe"[..], b"\xfe\xff", b"\xef\xbb\xbf"]
                    .iter()
                    .any(|bom| original.starts_with(bom))
            {
                return Err(e.context("Unsupported INI encoding"));
            }
            let text: String = original.iter().copied().map(char::from).collect();
            (Ini::decode(text.as_bytes())?, true)
        }
    };
    ini.set(SECTION, KEY, "1")?;
    let updated = if single_byte {
        ini.text().chars().map(|c| c as u8).collect()
    } else {
        ini.encode()
    };
    if updated != original {
        crate::atomic(&path, &updated)?;
    }
    Ok(())
}

fn delete_if_present(path: &Path) -> Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("Could not remove {}", path.display())),
    }
}

/// Remove the managed DLL filenames and return the names that were present.
pub fn remove_mfg_unlocker(root: &Path) -> Result<Vec<&'static str>> {
    let mut removed = Vec::new();
    for (name, path) in NAMES.into_iter().zip(local_paths(root)?) {
        if delete_if_present(&path)? {
            removed.push(name);
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mods::pe::synthetic_pe;

    fn archive(entries: &[(&str, &[u8])]) -> Result<Vec<u8>> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, bytes) in entries {
            zip.start_file(*name, zip::write::SimpleFileOptions::default())?;
            zip.write_all(bytes)?;
        }
        Ok(zip.finish()?.into_inner())
    }

    #[test]
    fn direct_install_replaces_and_removes_only_managed_dlls() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let src = root.join("WiNmM.DlL");
        let dst = root.join(DIR).join("winmm.dll");
        let dedicated = root.join("mfgUNLOCKER.DLL");
        let other = root.join(DIR).join("MFGUnlocker.dll");
        let first = synthetic_pe(0x8664, true, b"first");
        let second = synthetic_pe(0x8664, true, b"second");
        assert!(remove_mfg_unlocker(root)?.is_empty());
        fs::write(&src, &first)?;
        assert_eq!(install_mfg_unlocker(root, &src)?, "winmm.dll");
        assert_eq!(fs::read(&dst)?, first);
        let alias = root.join(DIR).join("same-file");
        fs::hard_link(&dst, &alias)?;
        assert_eq!(install_mfg_unlocker(root, &dst)?, "winmm.dll");
        assert_eq!(fs::read(&dst)?, first);
        fs::write(&alias, &second)?;
        assert_eq!(
            fs::read(&dst)?,
            second,
            "same path must preserve file identity"
        );
        fs::remove_file(alias)?;

        fs::write(&src, &first)?;
        install_mfg_unlocker(root, &src)?;
        assert_eq!(fs::read(&dst)?, first);
        fs::write(&dedicated, &second)?;
        assert_eq!(install_mfg_unlocker(root, &dedicated)?, "MFGUnlocker.dll");
        assert!(!dst.exists());
        assert_eq!(fs::read(&other)?, second);
        install_mfg_unlocker(root, &src)?;
        assert!(!other.exists());
        fs::write(&other, &second)?;
        fs::write(root.join("bin/winmm.dll"), b"unmanaged")?;
        fs::write(root.join(DIR).join("notes.txt"), b"unmanaged")?;
        assert_eq!(remove_mfg_unlocker(root)?, ["MFGUnlocker.dll", "winmm.dll"]);
        assert!(remove_mfg_unlocker(root)?.is_empty());
        assert!(!dst.exists() && !other.exists());
        assert_eq!(fs::read(root.join("bin/winmm.dll"))?, b"unmanaged");
        assert_eq!(fs::read(root.join(DIR).join("notes.txt"))?, b"unmanaged");
        assert_eq!(fs::read(src)?, first);
        assert_eq!(fs::read(dedicated)?, second);
        Ok(())
    }

    #[test]
    fn zip_supports_nested_names_and_prefers_the_dedicated_dll() -> Result<()> {
        let d = tempfile::tempdir()?;
        let path = d.path().join("release.ZIP");
        let winmm = synthetic_pe(0x8664, true, b"winmm");
        let unlocker = synthetic_pe(0x8664, true, b"unlocker");
        fs::write(&path, archive(&[("package/bin/WINMM.DLL", &winmm)])?)?;
        assert_eq!(install_mfg_unlocker(d.path(), &path)?, "winmm.dll");
        fs::write(
            &path,
            archive(&[
                ("package/bin/WINMM.DLL", &winmm),
                (r"amd64\mfgunlocker.dll", &unlocker),
            ])?,
        )?;
        assert_eq!(install_mfg_unlocker(d.path(), &path)?, "MFGUnlocker.dll");
        assert_eq!(
            fs::read(d.path().join(DIR).join("MFGUnlocker.dll"))?,
            unlocker
        );
        assert!(!d.path().join(DIR).join("winmm.dll").exists());
        Ok(())
    }

    #[test]
    fn zip_rejects_ambiguous_names_unsafe_paths_and_oversized_entries() -> Result<()> {
        let dll = synthetic_pe(0x8664, true, b"");
        let ambiguous = archive(&[
            ("a/MFGUnlocker.dll", &dll),
            ("b/mfgunlocker.DLL", &dll),
            ("winmm.dll", &dll),
        ])?;
        assert!(
            zip_dll(Cursor::new(ambiguous))
                .unwrap_err()
                .to_string()
                .contains("more than one MFGUnlocker.dll")
        );

        let mut duplicate = archive(&[("winmm.dll", &dll), ("zinmm.dll", &dll)])?;
        while let Some(at) = duplicate.windows(9).position(|chunk| chunk == b"zinmm.dll") {
            duplicate[at] = b'w';
        }
        assert!(
            zip_dll(Cursor::new(duplicate))
                .unwrap_err()
                .to_string()
                .contains("duplicate entry paths")
        );

        for path in [
            "../README",
            r"dir\..\README",
            r"\README",
            "C:/README",
            "/README",
        ] {
            let bytes = archive(&[("winmm.dll", &dll), (path, b"")])?;
            assert!(
                zip_dll(Cursor::new(bytes))
                    .unwrap_err()
                    .to_string()
                    .contains("Unsafe ZIP entry"),
                "{path}"
            );
        }

        let mut oversized = archive(&[("winmm.dll", &dll)])?;
        let central = oversized
            .windows(4)
            .position(|b| b == b"PK\x01\x02")
            .unwrap();
        oversized[central + 24..central + 28]
            .copy_from_slice(&((MAX_DLL + 1) as u32).to_le_bytes());
        assert!(
            zip_dll(Cursor::new(oversized))
                .unwrap_err()
                .to_string()
                .contains("64 MiB uncompressed")
        );
        Ok(())
    }

    #[test]
    fn direct_rejects_bad_pe_and_file_sizes_without_touching_existing_proxy() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let path = root.join("winmm.dll");
        let good = synthetic_pe(0x8664, true, b"old");
        fs::write(&path, &good)?;
        install_mfg_unlocker(root, &path)?;
        let mut bad_offset = good.clone();
        bad_offset[0x3c..0x40].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        for (bytes, reason) in [
            (vec![], "between 1 byte and 64 MiB"),
            (bad_magic, "Missing DOS MZ"),
            (bad_offset, "header offset"),
            (synthetic_pe(0x014c, true, b""), "32-bit x86"),
            (synthetic_pe(0x8664, false, b""), "not a DLL"),
        ] {
            fs::write(&path, bytes)?;
            let err = install_mfg_unlocker(root, &path).unwrap_err();
            assert!(format!("{err:#}").contains(reason), "{err:#}");
        }
        let wrong = install_mfg_unlocker(root, &root.join("dxgi.dll")).unwrap_err();
        assert!(wrong.to_string().contains("winmm.dll or MFGUnlocker.dll"));
        File::create(&path)?.set_len(MAX_DLL + 1)?;
        let err = install_mfg_unlocker(root, &path).unwrap_err();
        assert!(err.to_string().contains("64 MiB"));
        assert_eq!(fs::read(root.join(DIR).join("winmm.dll"))?, good);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn linked_proxy_directory_cannot_redirect_removal_or_install() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("release");
        let outside = d.path().join("outside");
        fs::create_dir_all(root.join("bin"))?;
        fs::create_dir(&outside)?;
        fs::write(outside.join("winmm.dll"), b"outside")?;
        std::os::unix::fs::symlink(&outside, root.join(DIR))?;
        let picked = d.path().join("MFGUnlocker.dll");
        fs::write(&picked, synthetic_pe(0x8664, true, b""))?;
        assert!(install_mfg_unlocker(&root, &picked).is_err());
        assert!(remove_mfg_unlocker(&root).is_err());
        assert_eq!(fs::read(outside.join("winmm.dll"))?, b"outside");
        assert!(!outside.join("MFGUnlocker.dll").exists());
        Ok(())
    }

    #[test]
    fn marker_preserves_ansi_and_utf16_settings_at_the_game_working_directory() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let ini = root.join("RTX40MFG-UI.ini");
        let ansi = b"; caf\xe9\r\n[Overlay]\r\nFirstLaunchMenuShown=0\r\nOpacity=0.75\r\n[Other]\r\nKeep=1\r\n";
        let mut expected = ansi.to_vec();
        expected[ansi.windows(4).position(|b| b == b"=0\r\n").unwrap() + 1] = b'1';
        fs::write(&ini, ansi)?;
        mark_menu_seen(root)?;
        assert_eq!(fs::read(&ini)?, expected);
        let utf16 = |enabled: u8| {
            std::iter::once(0xfeff)
                .chain(
                    format!("; 日本語\r\n[Overlay]\r\nFirstLaunchMenuShown={enabled}\r\n")
                        .encode_utf16(),
                )
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        };
        fs::write(&ini, utf16(0))?;
        mark_menu_seen(root)?;
        assert_eq!(fs::read(&ini)?, utf16(1));
        Ok(())
    }

    #[test]
    fn download_rejects_either_bad_pin_or_an_invalid_dll() -> Result<()> {
        struct Mock(Vec<u8>);
        impl HttpClient for Mock {
            fn get_bytes(&self, url: &str, cap: usize) -> Result<Vec<u8>> {
                assert_eq!(url, RELEASE.url);
                assert_eq!(cap as u64, MAX_DLL);
                Ok(self.0.clone())
            }
        }
        let dll = synthetic_pe(0x8664, false, b"wrong format");
        let mock = Mock(archive(&[(NAMES[0], &dll)])?);
        let archive_sha256 = format!("{:x}", Sha256::digest(&mock.0));
        let dll_sha256 = format!("{:x}", Sha256::digest(&dll));
        let sample = MfgRelease {
            url: RELEASE.url,
            archive_sha256: &archive_sha256,
            dll_sha256: &dll_sha256,
        };
        for (release, reason) in [
            (
                MfgRelease {
                    archive_sha256: "bad",
                    ..sample
                },
                "MFG Unlocker ZIP failed SHA-256",
            ),
            (
                MfgRelease {
                    dll_sha256: "bad",
                    ..sample
                },
                "MFGUnlocker.dll failed SHA-256",
            ),
            (sample, "not a DLL"),
        ] {
            let err = release.download(&mock).unwrap_err();
            assert!(format!("{err:#}").contains(reason), "{err:#}");
        }
        Ok(())
    }
}
