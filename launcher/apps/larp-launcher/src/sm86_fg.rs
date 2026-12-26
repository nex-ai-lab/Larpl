use crate::updater::{
    CancelToken, HttpClient, ResponseHead, ResponseSink, UpdateProgress, UpdateStage,
};
use anyhow::{Context, Result, bail, ensure};
use larp_settings_core::pipeline::{FgMultiplier, Sm86FgEngine, sm86_fg_complete};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};
use tempfile::{Builder, TempDir};

const DIR: &str = "bin/sm86";
const PROXY_DLL: &str = "version.dll";
const INI_FILE: &str = "dlssg_sm86.ini";
const WORK_PREFIX: &str = ".sm86-";
const MAX_ARCHIVE_BYTES: u64 = 200 << 20;
const MAX_EXTRACTED_BYTES: u64 = 320 << 20;
const PICK_ZIP: &str = "Choose dlssg-release-0.4.3-bugfix2-x64.zip";

pub const DOWNLOAD_LABEL: &str = "Download v0.4.3-bugfix2";
pub const RELEASE: Sm86Release<'static> = Sm86Release {
    url: "https://github.com/sdli1995/dlssg_for_sm86/releases/download/0.4.3-bugfix2/dlssg-release-0.4.3-bugfix2-x64.zip",
    archive_sha256: "032735c063d372d52961ca4583d449fa2f800be74d5d6373da3ee9b574bc0860",
    files: &[
        (
            PROXY_DLL,
            "898190fe1521027cd6b3a2a881a2558a993be7dbf9c94ec90c6128e36f634a56",
        ),
        (
            INI_FILE,
            "db5b195d65e3ebd76401ee17789729b6e038818e68d198e32e083aca1d112830",
        ),
        (
            "dlssg_sm86/backend/sm86_backend.dll",
            "2e73ff16db16cf75bd9aecfdbe918520c112db4595572602bab0be311e472fdb",
        ),
        (
            "dlssg_sm86/kernels/fg_kernels.dll",
            "1b98a185873edefbfac0fbc2874b1da85289b84c963d340f87c7cc5e7eaff7b3",
        ),
        (
            "dlssg_sm86/runtime/nvngx_dlssg.dll",
            "cadee1aa6db3907babdc3285da2aebc4553d92b89c38ba3eae8abd8bba1bea72",
        ),
        (
            "dlssg_sm86/xefg/xefg_kernels.dll",
            "00bf4d9a07ba9e855c9af2cdf76037c55ed14ab42a19e7f78917413ca846e73f",
        ),
        (
            "dlssg_sm86/sr/nvngx_dlss.dll",
            "858ccff96360c3098db9264cd6f13d04a027e09b6ce7ad5bbc297570e824b4f2",
        ),
        (
            "dlssg_sm86/sr/sr_kernels.dll",
            "da77fb2ee39137145545511b68a179c85942b32615ddc615dcc4807a9c48801c",
        ),
        (
            "dlssg_sm86/rr/nvngx_dlssd.dll",
            "8be37e0da7a04852a84e45315f7d231ca59a3c3c71f6b4ea9680e883966b3cbf",
        ),
        (
            "dlssg_sm86/rr/rr_kernels.dll",
            "66450c1e516c8341323adb95eb4b872b8165ee6bec0edc0c7919368c94d4cc7a",
        ),
    ],
};

#[derive(Clone, Copy)]
pub struct Sm86Release<'a> {
    pub url: &'a str,
    pub archive_sha256: &'a str,
    pub files: &'a [(&'a str, &'a str)],
}

#[derive(Debug)]
pub struct StagedSm86(TempDir);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Sm86Config {
    pub engine: Sm86FgEngine,
    pub multiplier: FgMultiplier,
    pub debug_hud: bool,
}

type Progress<'a> = &'a mut dyn FnMut(UpdateProgress);

fn report(progress: Progress, stage: UpdateStage, done: u64, total: Option<u64>, detail: &str) {
    progress(UpdateProgress {
        stage,
        bytes_done: done,
        bytes_total: total,
        detail: detail.into(),
    });
}

fn keep_going(cancel: &CancelToken) -> Result<()> {
    ensure!(
        !cancel.is_canceled(),
        "SM86 frame generation install canceled"
    );
    Ok(())
}

struct PartSink<'a> {
    file: &'a mut File,
    hash: Sha256,
    written: u64,
    total: Option<u64>,
    cancel: &'a CancelToken,
    progress: Progress<'a>,
}

impl ResponseSink for PartSink<'_> {
    fn head(&mut self, head: &ResponseHead) -> Result<()> {
        ensure!(head.status == 200, "HTTP {}", head.status);
        ensure!(
            head.content_length
                .is_none_or(|length| length <= MAX_ARCHIVE_BYTES),
            "Download exceeds the 200 MiB limit"
        );
        self.file.set_len(0)?;
        self.file.seek(SeekFrom::Start(0))?;
        self.hash = Sha256::new();
        self.written = 0;
        self.total = head.content_length;
        Ok(())
    }

    fn chunk(&mut self, bytes: &[u8]) -> Result<()> {
        keep_going(self.cancel)?;
        self.written += bytes.len() as u64;
        ensure!(
            self.written <= MAX_ARCHIVE_BYTES,
            "Download exceeds the 200 MiB limit"
        );
        self.file.write_all(bytes)?;
        self.hash.update(bytes);
        report(
            self.progress,
            UpdateStage::Downloading,
            self.written,
            self.total,
            "Downloading SM86 frame generation…",
        );
        Ok(())
    }
}

impl Sm86Release<'_> {
    pub fn download_and_stage(
        self,
        http: &dyn HttpClient,
        cancel: &CancelToken,
        root: &Path,
        progress: Progress,
    ) -> Result<StagedSm86> {
        let bin = work_dir(root)?;
        report(
            progress,
            UpdateStage::Downloading,
            0,
            None,
            "Downloading SM86 frame generation…",
        );
        let mut part = Builder::new()
            .prefix(WORK_PREFIX)
            .suffix(".part")
            .tempfile_in(&bin)?;
        let mut sink = PartSink {
            file: part.as_file_mut(),
            hash: Sha256::new(),
            written: 0,
            total: None,
            cancel,
            progress: &mut *progress,
        };
        http.stream(self.url, MAX_ARCHIVE_BYTES as usize, &[], &mut sink, cancel)
            .context("Could not download SM86 frame generation. You can also install a ZIP")?;
        let digest = format!("{:x}", sink.hash.finalize());
        ensure!(
            digest == self.archive_sha256,
            "SM86 ZIP failed SHA-256 verification"
        );
        self.extract(part.as_file_mut(), &bin, cancel, progress)
    }

    pub fn stage_zip(
        self,
        root: &Path,
        picked: &Path,
        cancel: &CancelToken,
        progress: Progress,
    ) -> Result<StagedSm86> {
        let mut file = File::open(picked).context("Could not open the selected file")?;
        let metadata = file.metadata()?;
        ensure!(metadata.is_file(), PICK_ZIP);
        ensure!(
            metadata.len() <= MAX_ARCHIVE_BYTES,
            "The SM86 ZIP exceeds the 200 MiB limit"
        );
        report(
            progress,
            UpdateStage::Verifying,
            0,
            None,
            "Verifying the SM86 ZIP…",
        );
        let digest = copy_hashed(&mut file, &mut std::io::sink(), metadata.len(), cancel)?;
        ensure!(
            digest == self.archive_sha256,
            "SM86 ZIP failed SHA-256 verification. {PICK_ZIP}"
        );
        self.extract(&mut file, &work_dir(root)?, cancel, progress)
    }

    fn extract(
        self,
        file: &mut File,
        bin: &Path,
        cancel: &CancelToken,
        progress: Progress,
    ) -> Result<StagedSm86> {
        let mut archive = zip::ZipArchive::new(file).context("Could not open the SM86 ZIP")?;
        let total = check_entries(&mut archive)?;
        let (offset, count) = (archive.central_directory_start(), archive.len());
        let file = archive.into_inner();
        crate::mfg_unlocker::check_zip_entry_count(&mut *file, offset, count)?;
        let mut archive = zip::ZipArchive::new(file)?;

        let stage = Builder::new().prefix(".sm86-stage-").tempdir_in(bin)?;
        let mut done = 0;
        for (name, expected) in self.files {
            report(
                progress,
                UpdateStage::Extracting,
                done,
                Some(total),
                &format!("Extracting {name}"),
            );
            let mut entry = archive
                .by_name(name)
                .with_context(|| format!("The SM86 ZIP does not contain {name}"))?;
            let path = stage.path().join(name);
            fs::create_dir_all(path.parent().context("SM86 file has no folder")?)?;
            let mut output = File::create_new(&path)?;
            let size = entry.size();
            let digest = copy_hashed(&mut entry, &mut output, size, cancel)?;
            output.sync_all()?;
            drop(output);
            ensure!(digest == *expected, "{name} failed SHA-256 verification");
            if name.ends_with(".dll") {
                crate::mods::pe::validate_x64_dll(&path).with_context(|| name.to_string())?;
            }
            done += size;
        }
        Ok(StagedSm86(stage))
    }
}

fn work_dir(root: &Path) -> Result<PathBuf> {
    let bin = crate::inside(root, Path::new("bin"))?;
    installed_dir(root)?;
    fs::create_dir_all(&bin).context("Could not create bin")?;
    Ok(bin)
}

fn installed_dir(root: &Path) -> Result<PathBuf> {
    let dir = crate::inside(root, Path::new(DIR)).context("Could not access bin\\sm86")?;
    crate::no_link(&dir).context("Could not access bin\\sm86")?;
    ensure!(
        !dir.try_exists()? || dir.is_dir(),
        "bin\\sm86 must be a regular folder"
    );
    Ok(dir)
}

fn copy_hashed(
    reader: &mut dyn Read,
    writer: &mut dyn Write,
    size: u64,
    cancel: &CancelToken,
) -> Result<String> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    let mut copied = 0;
    loop {
        keep_going(cancel)?;
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        copied += read as u64;
        ensure!(copied <= size, "SM86 file is larger than its declared size");
        writer.write_all(&buffer[..read])?;
        hash.update(&buffer[..read]);
    }
    ensure!(
        copied == size,
        "SM86 file is smaller than its declared size"
    );
    Ok(format!("{:x}", hash.finalize()))
}

fn check_entries(archive: &mut zip::ZipArchive<impl Read + Seek>) -> Result<u64> {
    let mut total = 0_u64;
    for i in 0..archive.len() {
        let entry = archive.by_index_raw(i)?;
        crate::mfg_unlocker::check_zip_entry_path(&entry)?;
        ensure!(
            !entry.is_symlink(),
            "ZIP entry {:?} is a symbolic link",
            entry.name()
        );
        total = total.saturating_add(entry.size());
        ensure!(
            total <= MAX_EXTRACTED_BYTES,
            "The SM86 ZIP exceeds the 320 MiB extracted limit"
        );
    }
    Ok(total)
}

impl StagedSm86 {
    pub fn install(self, root: &Path) -> Result<()> {
        let dest = installed_dir(root)?;
        let previous = set_aside(&dest)?;
        if let Err(error) = fs::rename(self.0.path(), &dest) {
            if let Some(backup) = previous
                && let Err(restore) = fs::rename(backup.path().join("sm86"), &dest)
            {
                let path = backup.keep();
                bail!(
                    "Could not install bin\\sm86 ({error}); restore the previous copy from {} ({restore})",
                    path.display()
                );
            }
            return Err(error).context("Could not install bin\\sm86");
        }
        Ok(())
    }
}

fn set_aside(dir: &Path) -> Result<Option<TempDir>> {
    if !dir.try_exists()? {
        return Ok(None);
    }
    let parent = dir.parent().context("bin\\sm86 has no parent folder")?;
    let backup = Builder::new().prefix(".sm86-old-").tempdir_in(parent)?;
    fs::rename(dir, backup.path().join("sm86"))
        .context("Could not replace bin\\sm86. Close the game and try again")?;
    Ok(Some(backup))
}

pub fn install_from_zip(root: &Path, picked: &Path) -> Result<()> {
    RELEASE
        .stage_zip(root, picked, &CancelToken::default(), &mut |_| {})?
        .install(root)
}

pub fn is_installed(root: &Path) -> bool {
    installed_dir(root).is_ok_and(|dir| sm86_fg_complete(&dir))
}

pub fn proxy_path(root: &Path) -> PathBuf {
    root.join("bin").join("sm86").join(PROXY_DLL)
}

pub fn remove(root: &Path) -> Result<bool> {
    let Some(removed) = set_aside(&installed_dir(root)?)? else {
        return Ok(false);
    };
    removed
        .close()
        .context("Could not delete every SM86 file")?;
    Ok(true)
}

pub fn config_text(cfg: &Sm86Config) -> String {
    let (engine, most) = match cfg.engine {
        Sm86FgEngine::Xess => ("XeSS", 3),
        Sm86FgEngine::Dlss => ("DLSS", 5),
    };
    let generated = cfg.multiplier.factor().saturating_sub(1).clamp(1, most);
    [
        "[General]",
        "Enabled=1",
        "",
        "[FrameGeneration]",
        &format!("Engine={engine}"),
        &format!("MaxGeneratedFrames={generated}"),
        "",
        "[DLSSG]",
        "Optimized=1",
        "Mode=Quality",
        "Preset=A",
        "",
        "[XeSSFG]",
        "Mode=Quality",
        "FlowResolution=Middle",
        "UseHudless=0",
        "",
        "[SuperResolution]",
        "Mode=Off",
        "",
        "[RayReconstruction]",
        "Mode=Off",
        "",
        "[Runtime]",
        "Mode=Bundled",
        "",
        "[Logging]",
        "Level=1",
        "Directory=dlssg_sm86\\logs",
        "",
        "[Debug]",
        &format!("DebugHud={}", u8::from(cfg.debug_hud)),
        "",
    ]
    .join("\r\n")
}

pub fn write_config(root: &Path, cfg: &Sm86Config) -> Result<()> {
    let path = crate::inside(root, &Path::new(DIR).join(INI_FILE))?;
    let text = config_text(cfg);
    if fs::read(&path).is_ok_and(|current| current == text.as_bytes()) {
        return Ok(());
    }
    crate::atomic(&path, text.as_bytes()).context("Could not update dlssg_sm86.ini")
}

#[cfg(test)]
pub(crate) fn fake_install(root: &Path) {
    for dll in larp_settings_core::pipeline::SM86_FG_DLLS {
        let path = root.join(DIR).join(dll);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            path,
            crate::mods::pe::synthetic_pe(0x8664, true, dll.as_bytes()),
        )
        .unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mods::pe::synthetic_pe;
    use std::io::Cursor;

    fn sha(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn payload() -> Vec<(String, Vec<u8>)> {
        RELEASE
            .files
            .iter()
            .map(|(name, _)| {
                let bytes = if name.ends_with(".dll") {
                    synthetic_pe(0x8664, true, name.as_bytes())
                } else {
                    b"[General]\r\nEnabled=1\r\n".to_vec()
                };
                (name.to_string(), bytes)
            })
            .collect()
    }

    fn archive(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, bytes) in entries {
            zip.start_file(name.as_str(), zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    struct Fixture {
        dir: TempDir,
        zip: Vec<u8>,
        archive_sha256: String,
        hashes: Vec<(String, String)>,
    }

    impl Fixture {
        fn new(entries: &[(String, Vec<u8>)]) -> Self {
            let zip = archive(entries);
            Self::from_zip(zip, entries)
        }

        fn from_zip(zip: Vec<u8>, entries: &[(String, Vec<u8>)]) -> Self {
            let hashes = payload()
                .into_iter()
                .map(|(name, bytes)| {
                    let bytes = entries
                        .iter()
                        .find(|(n, _)| *n == name)
                        .map_or(bytes, |(_, b)| b.clone());
                    (name, sha(&bytes))
                })
                .collect();
            let dir = tempfile::tempdir().unwrap();
            fs::create_dir_all(dir.path().join("root/bin")).unwrap();
            Self {
                dir,
                archive_sha256: sha(&zip),
                zip,
                hashes,
            }
        }

        fn root(&self) -> PathBuf {
            self.dir.path().join("root")
        }

        fn with_release<T>(&self, run: impl FnOnce(Sm86Release) -> T) -> T {
            let files: Vec<_> = self
                .hashes
                .iter()
                .map(|(n, h)| (n.as_str(), h.as_str()))
                .collect();
            run(Sm86Release {
                url: RELEASE.url,
                archive_sha256: &self.archive_sha256,
                files: &files,
            })
        }

        fn install_zip(&self) -> Result<()> {
            let picked = self.dir.path().join("picked.zip");
            fs::write(&picked, &self.zip)?;
            self.with_release(|release| {
                release.stage_zip(&self.root(), &picked, &CancelToken::default(), &mut |_| {})
            })?
            .install(&self.root())
        }

        fn leftovers(&self) -> Vec<String> {
            fs::read_dir(self.root().join("bin"))
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .filter(|name| name != "sm86")
                .collect()
        }

        fn rejects(&self, reason: &str) {
            let error = format!("{:#}", self.install_zip().unwrap_err());
            assert!(error.contains(reason), "{error}");
            assert!(!is_installed(&self.root()));
            assert!(!self.root().join(DIR).exists());
            assert!(self.leftovers().is_empty(), "{:?}", self.leftovers());
        }
    }

    struct Mock(Vec<u8>);

    impl HttpClient for Mock {
        fn get_bytes(&self, url: &str, cap: usize) -> Result<Vec<u8>> {
            assert_eq!(url, RELEASE.url);
            assert_eq!(cap as u64, MAX_ARCHIVE_BYTES);
            Ok(self.0.clone())
        }
    }

    #[test]
    fn download_streams_verifies_and_swaps_in_every_pinned_file() {
        let entries = payload();
        let fixture = Fixture::new(&entries);
        let root = fixture.root();
        fs::create_dir_all(root.join(DIR)).unwrap();
        fs::write(root.join(DIR).join("stale.dll"), b"old").unwrap();
        let mut stages = Vec::new();
        fixture
            .with_release(|release| {
                release.download_and_stage(
                    &Mock(fixture.zip.clone()),
                    &CancelToken::default(),
                    &root,
                    &mut |progress| stages.push((progress.stage, progress.bytes_done)),
                )
            })
            .unwrap()
            .install(&root)
            .unwrap();
        for (name, bytes) in &entries {
            assert_eq!(
                &fs::read(root.join(DIR).join(name)).unwrap(),
                bytes,
                "{name}"
            );
        }
        assert!(is_installed(&root));
        assert!(!root.join(DIR).join("stale.dll").exists());
        assert!(fixture.leftovers().is_empty(), "{:?}", fixture.leftovers());
        assert!(stages.contains(&(UpdateStage::Downloading, fixture.zip.len() as u64)));
        assert!(
            stages
                .iter()
                .any(|(stage, _)| *stage == UpdateStage::Extracting)
        );
        assert!(remove(&root).unwrap());
        assert!(!root.join(DIR).exists() && fixture.leftovers().is_empty());
        assert!(!remove(&root).unwrap());
    }

    #[test]
    fn a_bad_archive_hash_is_rejected_on_both_routes() {
        let mut fixture = Fixture::new(&payload());
        fixture.archive_sha256 = "0".repeat(64);
        fixture.rejects("SM86 ZIP failed SHA-256");
        let error = fixture
            .with_release(|release| {
                release.download_and_stage(
                    &Mock(fixture.zip.clone()),
                    &CancelToken::default(),
                    &fixture.root(),
                    &mut |_| {},
                )
            })
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("SM86 ZIP failed SHA-256"),
            "{error:#}"
        );
        assert!(fixture.leftovers().is_empty());
    }

    #[test]
    fn a_bad_hash_on_any_single_file_is_rejected() {
        for index in 0..RELEASE.files.len() {
            let mut fixture = Fixture::new(&payload());
            fixture.hashes[index].1 = "0".repeat(64);
            fixture.rejects(&format!("{} failed SHA-256", RELEASE.files[index].0));
        }
    }

    #[test]
    fn a_failed_reinstall_keeps_the_working_copy() {
        let mut fixture = Fixture::new(&payload());
        fixture.install_zip().unwrap();
        let before = fs::read(fixture.root().join(DIR).join(PROXY_DLL)).unwrap();
        fixture.hashes[0].1 = "0".repeat(64);
        assert!(fixture.install_zip().is_err());
        assert!(is_installed(&fixture.root()));
        assert_eq!(
            fs::read(fixture.root().join(DIR).join(PROXY_DLL)).unwrap(),
            before
        );
    }

    #[test]
    fn missing_files_and_wrong_architectures_are_rejected() {
        let mut missing = payload();
        missing.remove(2);
        Fixture::new(&missing).rejects("does not contain dlssg_sm86/backend/sm86_backend.dll");
        let mut nested = payload();
        for (name, _) in &mut nested {
            name.insert_str(0, "alternatives/");
        }
        Fixture::new(&nested).rejects("does not contain version.dll");
        for (bytes, reason) in [
            (synthetic_pe(0x014c, true, b""), "32-bit x86"),
            (synthetic_pe(0x8664, false, b""), "not a DLL"),
        ] {
            let mut entries = payload();
            entries[0].1 = bytes;
            Fixture::new(&entries).rejects(reason);
        }
    }

    #[test]
    fn duplicate_headers_unsafe_paths_links_and_oversized_entries_are_rejected() {
        let mut entries = payload();
        entries.push(("versiom.dll".into(), b"shadow".to_vec()));
        let mut zip = archive(&entries);
        while let Some(at) = zip.windows(11).position(|chunk| chunk == b"versiom.dll") {
            zip[at + 6] = b'n';
        }
        Fixture::from_zip(zip, &payload()).rejects("duplicate entry paths");

        for path in [
            "../evil.dll",
            r"dir\..\evil.dll",
            r"\evil.dll",
            "C:/evil.dll",
            "/evil.dll",
        ] {
            let mut entries = payload();
            entries.push((path.into(), b"evil".to_vec()));
            Fixture::new(&entries).rejects("Unsafe ZIP entry");
        }

        let mut linked = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        for (name, bytes) in payload() {
            linked.start_file(name, options).unwrap();
            linked.write_all(&bytes).unwrap();
        }
        linked
            .add_symlink("dlssg_sm86/logs", "../../..", options)
            .unwrap();
        Fixture::from_zip(linked.finish().unwrap().into_inner(), &payload())
            .rejects("symbolic link");

        let mut oversized = archive(&payload());
        let central = oversized
            .windows(4)
            .position(|b| b == b"PK\x01\x02")
            .unwrap();
        oversized[central + 24..central + 28]
            .copy_from_slice(&((MAX_EXTRACTED_BYTES + 1) as u32).to_le_bytes());
        Fixture::from_zip(oversized, &payload()).rejects("320 MiB extracted limit");
    }

    #[test]
    fn an_oversized_or_failed_response_stops_before_writing() {
        let mut file = tempfile::tempfile().unwrap();
        let cancel = CancelToken::default();
        let mut progress = |_: UpdateProgress| {};
        let mut sink = PartSink {
            file: &mut file,
            hash: Sha256::new(),
            written: 0,
            total: None,
            cancel: &cancel,
            progress: &mut progress,
        };
        let head = |status, content_length| ResponseHead {
            status,
            content_length,
            content_range: None,
        };
        assert!(
            sink.head(&head(404, None))
                .unwrap_err()
                .to_string()
                .contains("HTTP 404")
        );
        assert!(
            sink.head(&head(200, Some(MAX_ARCHIVE_BYTES + 1)))
                .unwrap_err()
                .to_string()
                .contains("200 MiB")
        );
        sink.head(&head(200, None)).unwrap();
        sink.written = MAX_ARCHIVE_BYTES;
        assert!(
            sink.chunk(b"x")
                .unwrap_err()
                .to_string()
                .contains("200 MiB")
        );
        assert_eq!(file.metadata().unwrap().len(), 0);
    }

    #[test]
    fn canceling_leaves_nothing_behind() {
        let fixture = Fixture::new(&payload());
        let cancel = CancelToken::default();
        let result = fixture.with_release(|release| {
            release.download_and_stage(
                &Mock(fixture.zip.clone()),
                &cancel,
                &fixture.root(),
                &mut |_| {
                    cancel.cancel();
                },
            )
        });
        assert!(format!("{:#}", result.unwrap_err()).contains("canceled"));
        assert!(!fixture.root().join(DIR).exists() && fixture.leftovers().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_folder_cannot_redirect_install_remove_or_config() {
        let fixture = Fixture::new(&payload());
        let root = fixture.root();
        let outside = fixture.dir.path().join("outside");
        fake_install(&outside);
        let target = outside.join(DIR);
        let before = fs::read(target.join(PROXY_DLL)).unwrap();
        std::os::unix::fs::symlink(&target, root.join(DIR)).unwrap();
        assert!(fixture.install_zip().is_err());
        assert!(remove(&root).is_err());
        assert!(write_config(&root, &Sm86Config::default()).is_err());
        assert!(!is_installed(&root));
        assert_eq!(fs::read(target.join(PROXY_DLL)).unwrap(), before);
        assert!(!target.join(INI_FILE).exists());
        assert!(fixture.leftovers().is_empty(), "{:?}", fixture.leftovers());

        fs::remove_file(root.join(DIR)).unwrap();
        fake_install(&root);
        std::os::unix::fs::symlink(&target, root.join(DIR).join("link")).unwrap();
        assert!(remove(&root).unwrap());
        assert_eq!(fs::read(target.join(PROXY_DLL)).unwrap(), before);
    }

    #[test]
    fn config_maps_each_multiplier_and_clamps_the_xess_engine() {
        use FgMultiplier::*;
        let expected = |engine: &str, generated: u8, hud: u8| {
            format!(
                "[General]\r\nEnabled=1\r\n\r\n[FrameGeneration]\r\nEngine={engine}\r\nMaxGeneratedFrames={generated}\r\n\r\n\
                 [DLSSG]\r\nOptimized=1\r\nMode=Quality\r\nPreset=A\r\n\r\n\
                 [XeSSFG]\r\nMode=Quality\r\nFlowResolution=Middle\r\nUseHudless=0\r\n\r\n\
                 [SuperResolution]\r\nMode=Off\r\n\r\n[RayReconstruction]\r\nMode=Off\r\n\r\n\
                 [Runtime]\r\nMode=Bundled\r\n\r\n[Logging]\r\nLevel=1\r\nDirectory=dlssg_sm86\\logs\r\n\r\n\
                 [Debug]\r\nDebugHud={hud}\r\n"
            )
        };
        let d = tempfile::tempdir().unwrap();
        fake_install(d.path());
        for (engine, name, frames) in [
            (Sm86FgEngine::Xess, "XeSS", [1, 1, 2, 3, 3, 3]),
            (Sm86FgEngine::Dlss, "DLSS", [1, 1, 2, 3, 4, 5]),
        ] {
            for (multiplier, generated) in [Off, X2, X3, X4, X5, X6].into_iter().zip(frames) {
                for debug_hud in [false, true] {
                    write_config(
                        d.path(),
                        &Sm86Config {
                            engine,
                            multiplier,
                            debug_hud,
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        fs::read_to_string(d.path().join(DIR).join(INI_FILE)).unwrap(),
                        expected(name, generated, debug_hud.into())
                    );
                }
            }
        }
    }

    #[test]
    fn the_release_pins_the_proxy_the_config_and_every_probed_dll() {
        assert!(RELEASE.url.contains("/0.4.3-bugfix2/"));
        assert_eq!(RELEASE.files.len(), 10);
        for dll in larp_settings_core::pipeline::SM86_FG_DLLS {
            assert!(RELEASE.files.iter().any(|(name, _)| *name == dll), "{dll}");
        }
        for hash in RELEASE
            .files
            .iter()
            .map(|(_, hash)| *hash)
            .chain([RELEASE.archive_sha256])
        {
            assert!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }
}
