use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, BufReader},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{pack, pe};

#[derive(Debug, PartialEq, Eq)]
pub struct Names {
    pub title: &'static str,
    pub hal: &'static str,
    pub hosted_runtime: &'static str,
    pub direct_runtime: &'static str,
    pub game_dir: &'static str,
    pub ps: &'static str,
    pub cmd: &'static str,
    pub manifest: &'static str,
    pub checksum: &'static str,
}

pub static CURRENT: Names = Names {
    title: "larp.exe",
    hal: "larp_hal.dll",
    hosted_runtime: "bin/larp.exe",
    direct_runtime: "larp_runtime.dll",
    game_dir: "larp-game-dir.txt",
    ps: "launch-larp.ps1",
    cmd: "Launch-Larp.cmd",
    manifest: "larp-manifest.json",
    checksum: "larp-manifest.sha256",
};

pub static LEGACY: Names = Names {
    title: "Native-VI.exe",
    hal: "native_vi_hal.dll",
    hosted_runtime: "larp.exe",
    direct_runtime: "native_vi_runtime.dll",
    game_dir: "native-vi-game-dir.txt",
    ps: "launch-native-vi.ps1",
    cmd: "Launch-Native-VI.cmd",
    manifest: "native-vi-manifest.json",
    checksum: "native-vi-manifest.sha256",
};

impl Names {
    pub fn installed(root: &Path) -> &'static Self {
        let has = |names: &Self| root.join(names.manifest).is_file();
        if !has(&CURRENT) && has(&LEGACY) { &LEGACY } else { &CURRENT }
    }
}

pub const BYTE_PATCHES: &str = "static_byte_patches.json";
pub const HOSTED_RUNTIME_TOOL: &str = "larp.exe";
pub const BINK: &str = "Bink2Scarlett.dll";
pub const HTTP: &str = "libHttpClient.GDK.dll";

pub fn title_dlls(rehost_http: bool, rehost_bink: bool) -> &'static [&'static str] {
    if rehost_bink { &[] } else if rehost_http { &[BINK] } else { &[BINK, HTTP] }
}

pub const TUNE: &str = "shader_tune_table.json";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema_version: u32,
    pub tool_versions: BTreeMap<String, String>,
    pub input_sha256: BTreeMap<String, String>,
    pub output_sha256: BTreeMap<String, String>,
    pub pe_import_audit: pe::Audit,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sga_detours_baked: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_patches_baked: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrender_arrays_baked: Option<usize>,
    pub shaders: Option<ShaderStats>,
    pub flags: Flags,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flags {
    pub tls_mode: String,
    pub skip_shaders: bool,
    pub skip_textures: bool,
    pub textures_baked: bool,
    pub runtime_staged: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub direct_boot: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub readonly_text: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rehost_http: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rehost_bink: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub direct_shader_switches: BTreeMap<String, String>,
    pub gpu_profile: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderStats {
    pub profile_name: String,
    pub build_digest: String,
    pub host_profile_digest: String,
    pub alias_build: String,
    pub alias_records_written: usize,
    pub skipped_learned: usize,
    pub quad_mask_helpers_written: usize,
    pub rect_list_helpers_written: usize,
    pub pack_entries: usize,
    pub variants_baked: usize,
    pub checked_variants: usize,
    pub hits: usize,
    pub misses: usize,
    pub refused_conversions: usize,
}

impl ShaderStats {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.checked_variants > 0
                && self.pack_entries > 0
                && self.variants_baked == self.checked_variants
                && self.hits == self.checked_variants
                && self.misses == 0
                && self.refused_conversions == 0,
            "shader stats do not prove positive, complete zero-miss coverage"
        );
        ensure!(
            !self.alias_build.trim().is_empty(),
            "shader alias_build is empty"
        );
        ensure!(
            self.alias_records_written.checked_add(self.skipped_learned)
                == Some(self.checked_variants),
            "shader alias count and learned skips do not cover the verified variants"
        );
        ensure!(
            is_sha(&self.build_digest) && is_sha(&self.host_profile_digest),
            "invalid shader build or host-profile digest"
        );
        Ok(())
    }
}

pub fn sha_file(path: &Path) -> Result<String> {
    let result = (|| -> Result<String> {
        let mut input = BufReader::with_capacity(128 * 1024, File::open(path)?);
        let mut digest = Sha256::new();
        io::copy(&mut input, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    })();
    result.with_context(|| format!("hashing {}", path.display()))
}

pub fn is_sha(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub fn is_plain(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    !meta.file_type().is_symlink()
}

pub fn output_file(root: &Path, rel: &str) -> Result<std::path::PathBuf> {
    let mut path = root.to_path_buf();
    let mut names = rel.split('/').peekable();
    while let Some(name) = names.next() {
        path.push(name);
        let meta = fs::symlink_metadata(&path)
            .with_context(|| format!("checking {rel} ({})", path.display()))?;
        ensure!(
            is_plain(&meta)
                && if names.peek().is_some() {
                    meta.is_dir()
                } else {
                    meta.is_file()
                },
            "invalid file or link in output path {}",
            path.display()
        );
    }
    Ok(path)
}

impl Manifest {
    fn expected_files(&self, installed: &Names) -> Vec<&'static str> {
        let mut names = vec![installed.title, installed.hal, installed.ps, installed.cmd];
        if self.byte_patches_baked.is_some() {
            names.push(BYTE_PATCHES);
        }
        if self.flags.direct_boot {
            names.extend([installed.direct_runtime, installed.game_dir]);
            names.extend_from_slice(title_dlls(self.flags.rehost_http, self.flags.rehost_bink));
        } else if self.flags.runtime_staged {
            names.push(installed.hosted_runtime);
        }
        if !self.flags.skip_shaders {
            names.extend([pack::SHADER_DATA, pack::SHADER_INDEX]);
            if self.input_sha256.contains_key("tune_table") {
                names.push(TUNE);
            }
        }
        if self.flags.textures_baked {
            names.push(pack::TEXTURE_PACK);
        }
        if self.input_sha256.contains_key("nvds_request") {
            names.extend([pack::MEMORY_PACK, pack::MEMORY_INDEX]);
        }
        names
    }

    pub fn seal(mut self, root: &Path) -> Result<()> {
        for name in self.expected_files(&CURRENT) {
            self.output_sha256
                .insert(name.to_owned(), sha_file(&output_file(root, name)?)?);
        }
        let bytes = serde_json::to_vec_pretty(&self)?;
        fs::write(root.join(CURRENT.manifest), &bytes).context("writing installation manifest")?;
        fs::write(
            root.join(CURRENT.checksum),
            format!("{:x}\n", Sha256::digest(&bytes)),
        )
        .context("writing installation manifest checksum")?;
        Ok(())
    }
}

pub fn verify(root: &Path, rehost_http: bool, rehost_bink: bool) -> Result<Manifest> {
    let meta = fs::symlink_metadata(root)
        .with_context(|| format!("checking output directory {}", root.display()))?;
    ensure!(
        meta.is_dir() && is_plain(&meta),
        "output directory is not a plain directory"
    );
    let names = Names::installed(root);
    let bytes = fs::read(output_file(root, names.manifest)?)?;
    let checksum = fs::read_to_string(output_file(root, names.checksum)?)?;
    let expected = checksum.trim_end_matches('\n');
    let actual = format!("{:x}", Sha256::digest(&bytes));
    ensure!(
        is_sha(expected) && actual == expected,
        "{} SHA-256 mismatch (expected {expected:?}, got {actual})",
        names.manifest
    );
    let manifest: Manifest =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", names.manifest))?;
    ensure!(
        manifest.schema_version == 1,
        "unsupported manifest schema {}",
        manifest.schema_version
    );
    ensure!(
        manifest.flags.tls_mode == "bake-thunks"
            || (manifest.flags.direct_boot && manifest.flags.tls_mode == "keep-index0"),
        "manifest TLS mode {:?} is invalid for direct_boot={}",
        manifest.flags.tls_mode,
        manifest.flags.direct_boot
    );
    ensure!(
        manifest.flags.skip_shaders == manifest.shaders.is_none()
            && manifest.flags.skip_shaders != manifest.flags.gpu_profile.is_some()
            && manifest.flags.skip_shaders != manifest.input_sha256.contains_key("shaders.rpf"),
        "manifest shader flags, input and statistics disagree"
    );
    ensure!(
        manifest.flags.textures_baked == manifest.input_sha256.contains_key("nvtex_request")
            && !(manifest.flags.skip_textures && manifest.flags.textures_baked),
        "manifest texture flags and input disagree"
    );
    ensure!(
        manifest.input_sha256.contains_key("title_exe")
            && manifest.input_sha256.values().all(|hash| is_sha(hash)),
        "invalid manifest input hashes"
    );

    ensure!(manifest.flags.rehost_bink == rehost_bink, "--rehost-bink disagrees with installation");
    ensure!(!rehost_bink || (rehost_http
        && !manifest.input_sha256.keys().any(|name| name.eq_ignore_ascii_case(BINK))),
        "invalid Bink HAL installation");
    ensure!(manifest.flags.rehost_http == rehost_http, "--rehost-http disagrees with installation");
    ensure!(!rehost_http || (manifest.flags.readonly_text
        && !manifest.input_sha256.keys().any(|name| name.eq_ignore_ascii_case(HTTP))),
        "invalid offline HTTP installation");
    let expected_files = manifest.expected_files(names);
    ensure!(
        expected_files.len() == manifest.output_sha256.len()
            && expected_files
                .iter()
                .all(|name| manifest.output_sha256.contains_key(*name)),
        "manifest output inventory does not match the conversion flags"
    );
    for name in expected_files {
        let actual = sha_file(&output_file(root, name)?)?;
        let expected = &manifest.output_sha256[name];
        ensure!(
            &actual == expected,
            "{name} SHA-256 mismatch (expected {expected}, got {actual})"
        );
    }
    let title = root.join(names.title);
    let hal = root.join(names.hal);
    ensure!(manifest.byte_patches_baked.is_some() == manifest.input_sha256.contains_key("byte_patches"),
        "manifest byte patch count and input hash disagree");
    if let Some(count) = manifest.byte_patches_baked {
        ensure!(manifest.output_sha256[BYTE_PATCHES] == manifest.input_sha256["byte_patches"],
            "staged byte patch manifest differs from input");
        let patches = pe::BytePatches::read(&output_file(root, BYTE_PATCHES)?)?;
        ensure!(patches.count() == count, "incorrect byte patch count");
        patches.verify(&title, manifest.flags.direct_boot)?;
    }
    ensure!(pe::baked_subrender_arrays(&title)?.map(|(_, count)| count) == manifest.subrender_arrays_baked,
        "{} .nvsr section differs from the manifest", names.title);
    let actual_audit = pe::audit_exe(&title, names.hal)?;
    ensure!(
        actual_audit == manifest.pe_import_audit,
        "{} PE import audit differs from manifest",
        names.title
    );
    pe::check_header(&hal, true)?;
    ensure!(
        manifest.sga_detours_baked.is_some() == manifest.input_sha256.contains_key("sga_detours"),
        "manifest SGA detour count and input hash disagree"
    );
    if let Some(expected) = manifest.sga_detours_baked {
        let found = pe::audit_hal_bindings(&title, &hal, names.hal)?.len();
        ensure!(
            expected > 0 && found == expected,
            "PE has {found} SGA detour imports, manifest requires {expected}"
        );
    }
    if manifest.flags.readonly_text {
        let (image_sha, hal_sha) =
            crate::readonly_hashes(names, rehost_http, rehost_bink, manifest.flags.tls_mode == "keep-index0");
        ensure!(manifest.flags.direct_boot && manifest.byte_patches_baked == Some(23)
            && manifest.subrender_arrays_baked == Some(52)
            && manifest.output_sha256[names.title] == image_sha
            && manifest.output_sha256[names.hal] == hal_sha
            && manifest.output_sha256[BYTE_PATCHES] == crate::FIXED_SHA
            && crate::EXTRAS.iter().all(|(_, name)| manifest.input_sha256.contains_key(*name)),
            "incomplete or mismatched Cut 10c installation");
    }
    if manifest.flags.direct_boot {
        ensure!(manifest.flags.runtime_staged && manifest.sga_detours_baked == Some(157),
            "a direct installation requires the runtime and 157 SGA detours");
        pe::check_direct_title(
            &title,
            names.hal,
            manifest.flags.readonly_text,
            rehost_http,
            rehost_bink,
            manifest.flags.tls_mode == "keep-index0",
            false, // Cut 1 produces an offline PE only.
        )?;
        pe::check_sga_registrar(&hal)?;
        pe::check_direct_runtime(&root.join(names.direct_runtime))?;
        for &name in title_dlls(rehost_http, rehost_bink) {
            pe::check_header(&root.join(name), true)?;
            let input = manifest.input_sha256.get(name)
                .with_context(|| format!("missing game input hash for {name}"))?;
            if name == BINK {
                ensure!(manifest.output_sha256.get(name) != Some(input),
                    "{name} was staged without rehosting its imports");
                pe::check_bink_rehost(&root.join(BINK), &hal, names.hal)?;
            } else {
                ensure!(manifest.output_sha256.get(name) == Some(input),
                    "app-local {name} differs from its game input");
            }
        }
    } else if manifest.flags.runtime_staged {
        pe::check_header(&root.join(names.hosted_runtime), false)?;
    }
    pe::audit_app_local(root, names.title, manifest.flags.direct_boot.then_some(names.direct_runtime), rehost_http, rehost_bink)?;
    if let Some(stats) = &manifest.shaders {
        stats.validate()?;
        let entries = pack::shaders(root)?;
        ensure!(
            entries == stats.pack_entries,
            "shader index has {entries} entries, expected {}",
            stats.pack_entries
        );
    }
    if manifest.flags.textures_baked {
        pack::textures(root)?;
    }
    if manifest.input_sha256.contains_key("nvds_request") {
        pack::memory(root)?;
    }
    Ok(manifest)
}
