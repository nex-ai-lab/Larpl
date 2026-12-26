use super::*;

pub const NATIVE_EXE: &str = "larp.exe";
pub const HAL_DLL: &str = "larp_hal.dll";
pub const RUNTIME_DLL: &str = "larp_runtime.dll";
pub const ZNVER5_RUNTIME_DLL: &str = "larp_runtime_znver5.dll";
pub const GAME_DIR_FILE: &str = "larp-game-dir.txt";
pub const MANIFEST_FILE: &str = "larp-manifest.json";
pub const MANIFEST_SHA_FILE: &str = "larp-manifest.sha256";
pub const CONVERTER: &str = "larp-convert.exe";
pub const TEXTURE_BAKER: &str = "larp-baker.exe";
pub const SHADER_BAKER: &str = "larp-shader-baker.exe";
pub const STARTUP_LOG: &str = "larp-startup.log";

#[derive(Debug, PartialEq, Eq)]
pub struct NativeNames {
    pub exe: &'static str,
    pub hal: &'static str,
    pub runtime: &'static str,
    pub znver5_runtime: &'static str,
    pub game_dir: &'static str,
    pub manifest: &'static str,
    pub manifest_sha: &'static str,
    pub converter: &'static str,
    pub texture_baker: &'static str,
    pub shader_baker: &'static str,
    pub startup_log: &'static str,
    pub launch_scripts: [&'static str; 2],
}

pub static CURRENT: NativeNames = NativeNames {
    exe: NATIVE_EXE,
    hal: HAL_DLL,
    runtime: RUNTIME_DLL,
    znver5_runtime: ZNVER5_RUNTIME_DLL,
    game_dir: GAME_DIR_FILE,
    manifest: MANIFEST_FILE,
    manifest_sha: MANIFEST_SHA_FILE,
    converter: CONVERTER,
    texture_baker: TEXTURE_BAKER,
    shader_baker: SHADER_BAKER,
    startup_log: STARTUP_LOG,
    launch_scripts: ["Launch-Larp.cmd", "launch-larp.ps1"],
};

pub static LEGACY: NativeNames = NativeNames {
    exe: "Native-VI.exe",
    hal: "native_vi_hal.dll",
    runtime: "native_vi_runtime.dll",
    znver5_runtime: "native_vi_runtime_znver5.dll",
    game_dir: "native-vi-game-dir.txt",
    manifest: "native-vi-manifest.json",
    manifest_sha: "native-vi-manifest.sha256",
    converter: "native-vi-convert.exe",
    texture_baker: "native-vi-baker.exe",
    shader_baker: "native-vi-shader-baker.exe",
    startup_log: "native-vi-startup.log",
    launch_scripts: ["Launch-Native-VI.cmd", "launch-native-vi.ps1"],
};

pub static GENERATIONS: [&NativeNames; 2] = [&CURRENT, &LEGACY];

impl Default for &NativeNames {
    fn default() -> Self {
        &CURRENT
    }
}

impl NativeNames {
    pub fn of_install(root: &Path) -> &'static Self {
        let installed = |names: &&'static Self| {
            root.join(names.manifest).is_file() || is_native_exe(&root.join(names.exe))
        };
        GENERATIONS.into_iter().find(installed).unwrap_or(&CURRENT)
    }

    pub fn of_tools(tools: &Path) -> &'static Self {
        Self::shipped(|name| tools.join(name).is_file())
    }

    pub fn shipped(has_tool: impl Fn(&str) -> bool) -> &'static Self {
        let converter = GENERATIONS
            .into_iter()
            .find(|names| has_tool(names.converter));
        let library = || {
            GENERATIONS
                .into_iter()
                .find(|names| has_tool(names.runtime) || has_tool(names.hal))
        };
        converter.or_else(library).unwrap_or(&CURRENT)
    }

    pub fn install_files(&self) -> [&'static str; 6] {
        [
            self.hal,
            self.runtime,
            self.game_dir,
            self.manifest_sha,
            self.exe,
            self.manifest,
        ]
    }

    pub fn package_tools(&self) -> [&'static str; 6] {
        [
            self.converter,
            self.texture_baker,
            self.shader_baker,
            self.hal,
            self.runtime,
            self.znver5_runtime,
        ]
    }

    pub fn retired_by(&self) -> &'static Self {
        if *self == CURRENT { &LEGACY } else { &CURRENT }
    }
}

pub fn has_native_exe(root: &Path) -> bool {
    GENERATIONS
        .into_iter()
        .any(|names| is_native_exe(&root.join(names.exe)))
}

pub fn has_converted_install(root: &Path) -> bool {
    GENERATIONS
        .into_iter()
        .any(|names| root.join(names.manifest).is_file() && root.join(names.exe).is_file())
}

pub fn is_native_exe(exe: &Path) -> bool {
    let Some(leaf) = exe.file_name().filter(|_| exe.is_file()) else {
        return false;
    };
    leaf.eq_ignore_ascii_case(LEGACY.exe)
        || (leaf.eq_ignore_ascii_case(CURRENT.exe)
            && (exe.with_file_name(CURRENT.manifest).is_file() || has_native_section(exe)))
}

pub(crate) fn has_native_section(exe: &Path) -> bool {
    const HEADERS: u64 = 64 << 10;
    let mut headers = Vec::new();
    fs::File::open(exe)
        .and_then(|file| {
            std::io::Read::read_to_end(&mut std::io::Read::take(file, HEADERS), &mut headers)
        })
        .is_ok()
        && section_names(&headers)
            .is_some_and(|mut names| names.any(|name| name.starts_with(b".nvi")))
}

fn section_names(headers: &[u8]) -> Option<impl Iterator<Item = &[u8]>> {
    let word = |at: usize| Some(u16::from_le_bytes(*headers.get(at..)?.first_chunk()?));
    let pe = u32::from_le_bytes(*headers.get(0x3c..)?.first_chunk()?) as usize;
    (headers.get(pe..pe.checked_add(4)?)? == b"PE\0\0").then_some(())?;
    let count = usize::from(word(pe + 6)?);
    let table = pe + 24 + usize::from(word(pe + 20)?);
    Some(
        headers
            .get(table..)?
            .chunks_exact(40)
            .take(count)
            .map(|section| &section[..8]),
    )
}

pub fn has_shader_baker(root: &Path) -> bool {
    let tools = root.join(TOOLS_DIR);
    tools
        .join(NativeNames::of_tools(&tools).shader_baker)
        .is_file()
}

pub fn is_package_tool(name: &std::ffi::OsStr) -> bool {
    GENERATIONS.into_iter().any(|names| {
        [names.converter, names.texture_baker, names.shader_baker]
            .into_iter()
            .any(|tool| name.eq_ignore_ascii_case(tool))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_setup::testing::put;

    pub(crate) fn pe_with_section(name: &[u8; 8]) -> Vec<u8> {
        let mut image = vec![0; 0x200];
        image[0x3c] = 0x40;
        image[0x40..0x44].copy_from_slice(b"PE\0\0");
        image[0x46] = 1;
        image[0x54] = 0xf0;
        image[0x40 + 24 + 0xf0..][..8].copy_from_slice(name);
        image
    }

    #[test]
    fn a_hosted_larp_exe_is_never_taken_for_the_converted_game() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let hosted = pe_with_section(b".text\0\0\0");
        for path in ["bin/larp.exe", "larp.exe"] {
            put(&root.join(path), &hosted);
            assert!(!is_native_exe(&root.join(path)), "{path}");
        }
        assert!(!has_native_exe(root) && !has_converted_install(root));

        put(&root.join("larp.exe"), pe_with_section(b".nvid\0\0\0"));
        assert!(is_native_exe(&root.join("larp.exe")));
        assert!(!is_native_exe(&root.join("bin/larp.exe")));

        put(&root.join("larp.exe"), "a converted game");
        assert!(!is_native_exe(&root.join("larp.exe")));
        put(&root.join(MANIFEST_FILE), "{}");
        assert!(is_native_exe(&root.join("larp.exe")));
        assert!(has_converted_install(root));
        assert!(!is_native_exe(&root.join("bin/larp.exe")));
    }

    #[test]
    fn an_install_and_its_tools_each_use_one_set_of_names() {
        let dir = tempfile::tempdir().unwrap();
        let (root, tools) = (dir.path(), dir.path().join("tools"));
        assert_eq!(NativeNames::of_install(root), &CURRENT);
        assert_eq!(NativeNames::of_tools(&tools), &CURRENT);
        put(&root.join(LEGACY.exe), "old game");
        put(&tools.join(LEGACY.converter), "old tool");
        assert_eq!(NativeNames::of_install(root), &LEGACY);
        assert_eq!(NativeNames::of_tools(&tools), &LEGACY);
        put(&tools.join(CURRENT.converter), "new tool");
        assert_eq!(NativeNames::of_tools(&tools), &CURRENT);
        assert_eq!(NativeNames::of_install(root), &LEGACY);
        put(&root.join(CURRENT.manifest), "{}");
        assert_eq!(NativeNames::of_install(root), &CURRENT);
    }

    #[test]
    fn a_truncated_or_foreign_image_has_no_native_section() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("larp.exe");
        let image = pe_with_section(b".nvid\0\0\0");
        for bytes in [&b""[..], b"MZ", &[0xff; 0x80], &image[..0x140]] {
            put(&path, bytes);
            assert!(!has_native_section(&path));
        }
        put(&path, &image);
        assert!(has_native_section(&path));
    }

    #[test]
    fn package_tools_are_not_games() {
        for names in GENERATIONS {
            for tool in [names.converter, names.texture_baker, names.shader_baker] {
                assert!(is_package_tool(tool.to_uppercase().as_ref()), "{tool}");
            }
            assert!(!is_package_tool(names.exe.as_ref()));
        }
    }
}
