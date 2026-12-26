use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const TUNE_JSON_NEXT_TO_EXE: &str = "shader_tune_table.json";
pub const OVERRIDES_NEXT_TO_EXE: &str = "shader_overrides";

#[derive(Debug, PartialEq, Eq)]
pub struct TuneJson {
    pub path: PathBuf,
    pub next_to_exe: bool,
}

pub fn tune_json_disabled(raw: Option<&OsStr>) -> bool {
    turned_off(raw.and_then(OsStr::to_str))
}

pub fn tune_json(raw: Option<&OsStr>, exe: Option<&Path>) -> Option<TuneJson> {
    if tune_json_disabled(raw) {
        return None;
    }
    let named = |path: PathBuf| Some(TuneJson { path, next_to_exe: false });
    match raw.map(|v| v.to_str().map(str::trim).ok_or(v)) {
        Some(Err(not_unicode)) => named(PathBuf::from(not_unicode)),
        Some(Ok(v)) if !v.is_empty() => named(PathBuf::from(v)),
        _ => exe
            .and_then(Path::parent)
            .map(|dir| dir.join(TUNE_JSON_NEXT_TO_EXE))
            .filter(|p| p.is_file())
            .map(|path| TuneJson { path, next_to_exe: true }),
    }
}

pub fn turned_off(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[derive(Debug)]
pub struct FileRead {
    pub path: PathBuf,
    pub text: Result<String, String>,
}

impl FileRead {
    fn of(path: PathBuf) -> Self {
        let text = std::fs::read_to_string(&path).map_err(|e| e.to_string());
        Self { path, text }
    }

    fn feed(&self, hash: &mut blake3::Hasher) {
        let name = self.path.file_name().unwrap_or_default().as_encoded_bytes();
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name);
        match &self.text {
            Ok(text) => {
                hash.update(&[1]);
                hash.update(&(text.len() as u64).to_le_bytes());
                hash.update(text.as_bytes());
            }
            Err(_) => {
                hash.update(&[0]);
            }
        }
    }
}

#[derive(Debug)]
pub struct Tune {
    pub json: TuneJson,
    pub read: FileRead,
}

pub fn tune(raw: Option<&OsStr>, exe: Option<&Path>) -> Option<Tune> {
    tune_json(raw, exe).map(|json| Tune { read: FileRead::of(json.path.clone()), json })
}

pub fn json_files(dir: &Path) -> Vec<FileRead> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
        .collect();
    files.sort();
    files.into_iter().map(FileRead::of).collect()
}

pub fn site_hash(path: &Path) -> Option<u64> {
    let stem = path.file_stem()?.to_str()?;
    (stem.len() == 16).then(|| u64::from_str_radix(stem, 16).ok()).flatten()
}

pub fn site_files(dir: &Path) -> Option<Vec<FileRead>> {
    let mut files: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "sites"))
        .filter_map(|p| site_hash(&p).map(|h| (h, p)))
        .collect();
    files.sort();
    Some(files.into_iter().map(|(_, path)| FileRead::of(path)).collect())
}

#[derive(Debug, Default)]
pub struct FileRules {
    pub tune: Option<Tune>,
    pub overrides: Vec<FileRead>,
    pub sites: Option<Vec<FileRead>>,
    pub blackwell_reg: Option<FileRead>,
}

impl FileRules {
    pub fn read(var: impl Fn(&str) -> Option<OsString>, exe: Option<&Path>) -> Self {
        Self {
            tune: tune(var("LARP_SHADER_TUNE_JSON").as_deref(), exe),
            overrides: exe
                .and_then(Path::parent)
                .map(|dir| json_files(&dir.join(OVERRIDES_NEXT_TO_EXE)))
                .unwrap_or_default(),
            sites: var("LARP_SITES_LOCAL").filter(|d| !d.is_empty()).and_then(|dir| site_files(Path::new(&dir))),
            blackwell_reg: var("LARP_BLACKWELL_REG_TABLE")
                .filter(|path| !path.is_empty())
                .map(|path| FileRead::of(PathBuf::from(path))),
        }
    }

    pub fn feed(&self, hash: &mut blake3::Hasher) {
        match &self.tune {
            Some(tune) => {
                hash.update(&[1 + u8::from(tune.json.next_to_exe)]);
                tune.read.feed(hash);
            }
            None => {
                hash.update(&[0]);
            }
        }
        for files in [Some(&self.overrides), self.sites.as_ref()] {
            let Some(files) = files else {
                hash.update(&[0]);
                continue;
            };
            hash.update(&[1]);
            hash.update(&(files.len() as u64).to_le_bytes());
            for file in files {
                file.feed(hash);
            }
        }
        match &self.blackwell_reg {
            Some(read) => {
                hash.update(&[1]);
                read.feed(hash);
            }
            None => {
                hash.update(&[0]);
            }
        }
    }
}

pub fn file_rules() -> &'static FileRules {
    static READ: OnceLock<FileRules> = OnceLock::new();
    READ.get_or_init(|| FileRules::read(|name| std::env::var_os(name), std::env::current_exe().ok().as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("larp-file-rules-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn bin(&self, name: &str) -> PathBuf {
            let dir = self.0.join(name);
            std::fs::create_dir_all(dir.join(OVERRIDES_NEXT_TO_EXE)).unwrap();
            dir.join("larp.exe")
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn profile(exe: &Path, set: &[(&str, &Path)]) -> [u8; 32] {
        let var = |name: &str| set.iter().find(|(key, _)| *key == name).map(|(_, value)| value.as_os_str().to_os_string());
        crate::pack_alias::profile(var, &FileRules::read(var, Some(exe)))
    }

    #[test]
    fn files_beside_the_program_are_profiled_by_name_and_content_with_no_switch_set() {
        let scratch = Scratch::new("adjacent");
        let (first, second) = (scratch.bin("first"), scratch.bin("second"));
        let beside = |exe: &Path, name: &str| exe.with_file_name(name);
        let bare = profile(&first, &[]);
        assert_eq!(bare, profile(&second, &[]));

        std::fs::write(beside(&first, TUNE_JSON_NEXT_TO_EXE), r#"{"1111111122222222":{"wave_mode":"LanePairs"}}"#).unwrap();
        let tabled = profile(&first, &[]);
        assert_ne!(tabled, bare);
        std::fs::copy(beside(&first, TUNE_JSON_NEXT_TO_EXE), beside(&second, TUNE_JSON_NEXT_TO_EXE)).unwrap();
        assert_eq!(tabled, profile(&second, &[]));
        std::fs::write(beside(&first, TUNE_JSON_NEXT_TO_EXE), r#"{"1111111122222222":{"wave_mode":"WaveWide"}}"#).unwrap();
        assert_ne!(profile(&first, &[]), tabled);

        let pack = |exe: &Path, name: &str| exe.with_file_name(OVERRIDES_NEXT_TO_EXE).join(name);
        let before = profile(&second, &[]);
        std::fs::write(pack(&second, "a.json"), r#"{"3333333344444444":{"licm_mode":"PureOnly"}}"#).unwrap();
        let overridden = profile(&second, &[]);
        assert_ne!(overridden, before);
        std::fs::write(pack(&second, "notes.txt"), "not a pack").unwrap();
        assert_eq!(profile(&second, &[]), overridden);
        std::fs::write(pack(&second, "a.json"), r#"{"3333333344444444":{"licm_mode":"GuaranteedReads"}}"#).unwrap();
        let edited = profile(&second, &[]);
        assert_ne!(edited, overridden);
        std::fs::rename(pack(&second, "a.json"), pack(&second, "b.json")).unwrap();
        assert_ne!(profile(&second, &[]), edited);
    }

    #[test]
    fn a_named_table_and_local_sites_are_profiled_by_content_at_the_same_paths() {
        let scratch = Scratch::new("named");
        let exe = scratch.bin("bin");
        let named = scratch.0.join("named.json");
        let sites = scratch.0.join("sites");
        let set = [("LARP_SHADER_TUNE_JSON", named.as_path()), ("LARP_SITES_LOCAL", sites.as_path())];
        let mut seen = std::collections::BTreeSet::new();

        assert!(seen.insert(profile(&exe, &set)));
        std::fs::write(&named, "").unwrap();
        assert!(seen.insert(profile(&exe, &set)));
        std::fs::write(&named, r#"{"1111111122222222":{"wave_mode":"LanePairs"}}"#).unwrap();
        assert!(seen.insert(profile(&exe, &set)));
        std::fs::write(&named, r#"{"1111111122222222":{"wave_mode":"WaveWide"}}"#).unwrap();
        assert!(seen.insert(profile(&exe, &set)));

        std::fs::create_dir_all(&sites).unwrap();
        assert!(seen.insert(profile(&exe, &set)));
        std::fs::write(sites.join("0123456789abcdef.sites"), "hash: 0x0123456789abcdef,").unwrap();
        let listed = profile(&exe, &set);
        assert!(seen.insert(listed));
        std::fs::write(sites.join("notes.txt"), "not an entry").unwrap();
        std::fs::write(sites.join("short.sites"), "not an entry").unwrap();
        assert_eq!(profile(&exe, &set), listed);
        std::fs::write(sites.join("0123456789abcdef.sites"), "hash: 0x0123456789abcdef, unread: [1],").unwrap();
        assert!(seen.insert(profile(&exe, &set)));
        std::fs::write(sites.join("fedcba9876543210.sites"), "hash: 0xfedcba9876543210,").unwrap();
        assert!(seen.insert(profile(&exe, &set)));
    }
}
