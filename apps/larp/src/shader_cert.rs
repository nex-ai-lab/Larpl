//! Deterministic `VICCERT2` translation certificate producer and inspector (`larp shader-cert`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use larp_pipeline::cert::{Cert, CertManifest, decode_hex_32, encode_hex};

#[derive(clap::Subcommand)]
pub(crate) enum Action {
    /// Emit a deterministic `VICCERT2` (`translations.viccert`) certificate from two
    /// build-generated `VICMAN1` manifests or two provenance-verified payload directories
    /// (each containing its build-generated `manifest.vicman`).
    Emit {
        /// Output certificate path (typically `translations.viccert`).
        #[arg(long)]
        out: PathBuf,
        /// Older build's `VICMAN1` manifest (pair with `--new-manifest`).
        #[arg(
            long,
            requires = "new_manifest",
            conflicts_with_all = ["old_dir", "new_dir"]
        )]
        old_manifest: Option<PathBuf>,
        /// Newer build's `VICMAN1` manifest (pair with `--old-manifest`).
        #[arg(long, requires = "old_manifest")]
        new_manifest: Option<PathBuf>,
        /// Directory of older build's serialized translation payloads (must contain `manifest.vicman`).
        #[arg(long, requires = "new_dir")]
        old_dir: Option<PathBuf>,
        /// Directory of newer build's serialized translation payloads (must contain `manifest.vicman`).
        #[arg(long, requires = "old_dir")]
        new_dir: Option<PathBuf>,
        /// Optional expected 64-hex older build digest; fails closed if provenance disagrees.
        #[arg(long)]
        old_digest: Option<String>,
        /// Optional expected 64-hex newer build digest; fails closed if provenance disagrees.
        #[arg(long)]
        new_digest: Option<String>,
        /// Optional expected 64-hex host profile digest; fails closed if provenance disagrees.
        #[arg(long)]
        host_profile: Option<String>,
    },
    /// Inspect an existing `VICCERT2` certificate file.
    Inspect {
        path: PathBuf,
    },
    /// Record this build's `VICMAN1` shader translation manifest on the local D3D12 host.
    #[cfg(windows)]
    Manifest {
        /// Cache folder holding `shaders/` (and `pipelines/` unless overridden).
        #[arg(long)]
        cache_dir: PathBuf,
        /// Optional title `settings.ini` path (to honour `pipeline_cache_dir` matching `larp run`).
        #[arg(long)]
        settings: Option<PathBuf>,
        /// Output `VICMAN1` manifest path.
        #[arg(long)]
        out: PathBuf,
        /// Explicit `created-shaders.bin` path (defaults to `<pipelines>/created-shaders.bin`).
        #[arg(long)]
        shaders_bin: Option<PathBuf>,
        /// Folder of standalone `.dxbc`/`.bin` console shader containers instead of `created-shaders.bin`.
        #[arg(long, conflicts_with = "shaders_bin")]
        containers_dir: Option<PathBuf>,
        /// Also record quad-mask variants for pixel shaders.
        #[arg(long)]
        include_quads: bool,
        /// Allow writing the manifest even if one or more containers failed translation.
        #[arg(long)]
        allow_partial: bool,
        /// Worker threads (defaults to available logical CPUs).
        #[arg(long)]
        threads: Option<usize>,
    },
}

pub(crate) fn run(action: Action) -> Result<()> {
    match action {
        Action::Emit {
            out,
            old_manifest,
            new_manifest,
            old_dir,
            new_dir,
            old_digest,
            new_digest,
            host_profile,
        } => emit(
            &out,
            old_manifest.as_deref(),
            new_manifest.as_deref(),
            old_dir.as_deref(),
            new_dir.as_deref(),
            old_digest.as_deref(),
            new_digest.as_deref(),
            host_profile.as_deref(),
        ),
        Action::Inspect { path } => inspect(&path),
        #[cfg(windows)]
        Action::Manifest {
            cache_dir,
            settings,
            out,
            shaders_bin,
            containers_dir,
            include_quads,
            allow_partial,
            threads,
        } => manifest(
            &cache_dir,
            settings.as_deref(),
            &out,
            shaders_bin.as_deref(),
            containers_dir.as_deref(),
            include_quads,
            allow_partial,
            threads,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit(
    out: &Path,
    old_manifest: Option<&Path>,
    new_manifest: Option<&Path>,
    old_dir: Option<&Path>,
    new_dir: Option<&Path>,
    old_digest: Option<&str>,
    new_digest: Option<&str>,
    host_profile: Option<&str>,
) -> Result<()> {
    let expected_old = old_digest
        .map(|s| decode_hex_32(s).context("decoding --old-digest"))
        .transpose()?;
    let expected_new = new_digest
        .map(|s| decode_hex_32(s).context("decoding --new-digest"))
        .transpose()?;
    let expected_hp = host_profile
        .map(|s| decode_hex_32(s).context("decoding --host-profile"))
        .transpose()?;

    let (cert, stats) = match (old_manifest, new_manifest, old_dir, new_dir) {
        (Some(old_path), Some(new_path), None, None) => {
            let old = CertManifest::read(old_path)
                .with_context(|| format!("reading old manifest {}", old_path.display()))?;
            let new = CertManifest::read(new_path)
                .with_context(|| format!("reading new manifest {}", new_path.display()))?;
            Cert::from_verified_manifests(&old, &new, expected_old, expected_new, expected_hp)
                .context("building VICCERT2 from verified manifests")?
        }
        (None, None, Some(od), Some(nd)) => {
            Cert::from_verified_payload_dirs(od, nd, expected_old, expected_new, expected_hp)
                .context("building VICCERT2 from provenance-verified payload directories")?
        }
        _ => bail!(
            "pass either (--old-manifest and --new-manifest) or \
             (--old-dir and --new-dir with build-generated manifest.vicman provenance)"
        ),
    };
    cert.write_atomic(out)
        .with_context(|| format!("writing {}", out.display()))?;
    println!(
        "shader-cert emit: old={} new={} host_profile={} certified={} changed={} only_old={} only_new={} out={}",
        &encode_hex(&cert.old_build)[..16],
        &encode_hex(&cert.new_build)[..16],
        &encode_hex(&cert.host_profile_digest)[..16],
        stats.certified,
        stats.changed,
        stats.only_old,
        stats.only_new,
        out.display()
    );
    Ok(())
}

fn inspect(path: &Path) -> Result<()> {
    let cert = Cert::read(path).with_context(|| format!("reading {}", path.display()))?;
    println!(
        "shader-cert inspect: path={} old_build={} new_build={} host_profile={} entries={}",
        path.display(),
        encode_hex(&cert.old_build),
        encode_hex(&cert.new_build),
        encode_hex(&cert.host_profile_digest),
        cert.entries.len()
    );
    Ok(())
}

#[cfg(windows)]
fn collect_container_dir(dir: &Path) -> Result<Vec<Vec<u8>>> {
    let mut paths = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        for entry in std::fs::read_dir(&cur).with_context(|| format!("reading {}", cur.display()))? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "dxbc" | "bin"))
            {
                paths.push(path);
            }
        }
    }
    paths.sort();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(paths.len());
    for path in paths {
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let hash = *blake3::hash(&bytes).as_bytes();
        if seen.insert(hash) {
            out.push(bytes);
        }
    }
    Ok(out)
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn manifest(
    cache_dir: &Path,
    settings: Option<&Path>,
    out: &Path,
    shaders_bin: Option<&Path>,
    containers_dir: Option<&Path>,
    include_quads: bool,
    allow_partial: bool,
    threads: Option<usize>,
) -> Result<()> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pipelines = crate::precompile::resolve_pipelines_dir(cache_dir, settings);
    let shaders = cache_dir.join("shaders");
    // Manifest generation must record the current binary's genuine translations and never
    // arm or migrate through a pre-existing certificate in the cache directory.
    larp_gpu::shader_cache::suppress_cert_arming();
    larp_hle::modules::d3d12x::use_shader_cache(shaders, pipelines.clone());
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;

    let containers = if let Some(dir) = containers_dir {
        collect_container_dir(dir)?
    } else {
        let bin = shaders_bin
            .map(Path::to_path_buf)
            .unwrap_or_else(|| pipelines.join("created-shaders.bin"));
        if !bin.is_file() {
            bail!("no shader container catalog at {}", bin.display());
        }
        larp_gpu::pipeline::read_shader_containers(&bin)
            .with_context(|| format!("reading {}", bin.display()))?
    };

    // Initialize D3D12 host and capture exact build/host_profile digests.
    let build = *larp_gpu::shader_cache::build();
    let host_profile_digest = *larp_gpu::shader_cache::host_profile();

    let jobs: Vec<(usize, bool)> = containers
        .iter()
        .enumerate()
        .flat_map(|(idx, c)| {
            let mut list = vec![(idx, false)];
            if include_quads && is_pixel_container(c) {
                list.push((idx, true));
            }
            list
        })
        .collect();

    let workers = threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get))
        .clamp(1, jobs.len().max(1));
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let entries = Mutex::new(Vec::with_capacity(jobs.len()));

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(idx, quad)) = jobs.get(at) else {
                    break;
                };
                #[cfg(not(feature = "runtime-shader-compiler"))]
                let entry_res: Result<larp_pipeline::cert::CertManifestEntry, String> = {
                    let _ = (&containers[idx], quad);
                    Err("this build has no shader translator (built without `runtime-shader-compiler`)".to_owned())
                };
                #[cfg(feature = "runtime-shader-compiler")]
                let entry_res = larp_gpu::shader_cache::manifest_entry(&containers[idx], quad);
                match entry_res {
                    Ok(entry) => entries.lock().unwrap_or_else(|e| e.into_inner()).push(entry),
                    Err(_) => {
                        failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });

    larp_gpu::shader_cache::flush();
    let failed_count = failed.load(Ordering::Relaxed);
    let entries = entries.into_inner().unwrap_or_else(|e| e.into_inner());
    if failed_count > 0 && !allow_partial {
        bail!(
            "shader-cert manifest: {failed_count} of {} shader jobs failed translation \
             (pass --allow-partial to emit an incomplete manifest)",
            jobs.len()
        );
    }
    let manifest = CertManifest {
        build,
        host_profile_digest,
        entries,
    };
    manifest
        .write_atomic(out)
        .with_context(|| format!("writing {}", out.display()))?;
    println!(
        "shader-cert manifest: build={} host_profile={} containers={} entries={} failed={} out={}",
        encode_hex(&build),
        encode_hex(&host_profile_digest),
        containers.len(),
        manifest.entries.len(),
        failed_count,
        out.display()
    );
    Ok(())
}

#[cfg(windows)]
fn is_pixel_container(container: &[u8]) -> bool {
    let Ok(c) = larp_shader::Container::parse(container) else {
        return false;
    };
    let Some(dxil) = c.part(larp_shader::FourCC::DXIL) else {
        return false;
    };
    larp_shader::native_programs(dxil.data)
        .ok()
        .is_some_and(|progs| progs.iter().any(|p| p.stage == larp_shader::HwStage::Ps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_pipeline::cert::{CertManifestEntry, PROVENANCE_FILE};

    #[test]
    fn emit_from_manifests_and_inspect_round_trip() {
        let dir = std::env::temp_dir().join(format!("larp-cli-shader-cert-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let c0 = *blake3::hash(b"s0").as_bytes();
        let c1 = *blake3::hash(b"s1").as_bytes();
        let p0 = *blake3::hash(b"same-out").as_bytes();
        let p1_old = *blake3::hash(b"old-out").as_bytes();
        let p1_new = *blake3::hash(b"new-out").as_bytes();

        let old_m = CertManifest {
            build: [0x10; 32],
            host_profile_digest: [0x30; 32],
            entries: vec![
                CertManifestEntry {
                    container_blake3: c0,
                    wave32: 1,
                    flags: 0,
                    rules: [1; 32],
                    translated_blake3: p0,
                },
                CertManifestEntry {
                    container_blake3: c1,
                    wave32: 1,
                    flags: 0,
                    rules: [1; 32],
                    translated_blake3: p1_old,
                },
            ],
        };
        let new_m = CertManifest {
            build: [0x20; 32],
            host_profile_digest: [0x30; 32],
            entries: vec![
                CertManifestEntry {
                    container_blake3: c0,
                    wave32: 1,
                    flags: 0,
                    rules: [2; 32],
                    translated_blake3: p0,
                },
                CertManifestEntry {
                    container_blake3: c1,
                    wave32: 1,
                    flags: 0,
                    rules: [2; 32],
                    translated_blake3: p1_new,
                },
            ],
        };
        let old_path = dir.join("old.vicman");
        let new_path = dir.join("new.vicman");
        let cert_path = dir.join("translations.viccert");
        old_m.write_atomic(&old_path).unwrap();
        new_m.write_atomic(&new_path).unwrap();

        emit(
            &cert_path,
            Some(&old_path),
            Some(&new_path),
            None,
            None,
            Some(&encode_hex(&[0x10; 32])),
            Some(&encode_hex(&[0x20; 32])),
            Some(&encode_hex(&[0x30; 32])),
        )
        .unwrap();
        let cert = Cert::read(&cert_path).unwrap();
        assert_eq!(cert.entries.len(), 1);
        assert_eq!(cert.entries[0].container_blake3, c0);
        inspect(&cert_path).unwrap();

        // Mislabeled digest assertion MUST fail closed and never write an output file.
        let bad_out = dir.join("mislabeled.viccert");
        assert!(
            emit(
                &bad_out,
                Some(&old_path),
                Some(&new_path),
                None,
                None,
                None,
                Some(&encode_hex(&[0x99; 32])),
                None,
            )
            .is_err()
        );
        assert!(!bad_out.exists(), "mislabeled emit must not write a certificate");

        // Unverified directory without manifest.vicman provenance MUST fail closed.
        let bare_old = dir.join("bare-old");
        let bare_new = dir.join("bare-new");
        std::fs::create_dir_all(&bare_old).unwrap();
        std::fs::create_dir_all(&bare_new).unwrap();
        std::fs::write(bare_old.join(format!("{}.vsh4", encode_hex(&c0))), b"same-out").unwrap();
        std::fs::write(bare_new.join(format!("{}.vsh4", encode_hex(&c0))), b"same-out").unwrap();
        let dir_out = dir.join("dir.viccert");
        assert!(
            emit(
                &dir_out,
                None,
                None,
                Some(&bare_old),
                Some(&bare_new),
                Some(&encode_hex(&[0x10; 32])),
                Some(&encode_hex(&[0x20; 32])),
                Some(&encode_hex(&[0x30; 32])),
            )
            .is_err()
        );
        assert!(!dir_out.exists(), "unprovenanced directory emit must not write a certificate");

        // Even with provenance, supplying a stale copy of old_dir as new_dir MUST fail closed.
        let prov_old = dir.join("prov-old");
        std::fs::create_dir_all(&prov_old).unwrap();
        std::fs::write(
            prov_old.join(format!("{}.1.00.{}.vsh4", encode_hex(&c0), encode_hex(&[1; 32]))),
            b"same-out",
        )
        .unwrap();
        CertManifest {
            build: [0x10; 32],
            host_profile_digest: [0x30; 32],
            entries: vec![CertManifestEntry {
                container_blake3: c0,
                wave32: 1,
                flags: 0,
                rules: [1; 32],
                translated_blake3: *blake3::hash(b"same-out").as_bytes(),
            }],
        }
        .write_atomic(&prov_old.join(PROVENANCE_FILE))
        .unwrap();
        assert!(
            emit(
                &dir_out,
                None,
                None,
                Some(&prov_old),
                Some(&prov_old),
                Some(&encode_hex(&[0x10; 32])),
                Some(&encode_hex(&[0x20; 32])),
                Some(&encode_hex(&[0x30; 32])),
            )
            .is_err()
        );
        assert!(!dir_out.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
