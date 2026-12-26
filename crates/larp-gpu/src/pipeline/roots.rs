//! The root signatures of the title's host pipelines: one object each for
//! the whole run, made in the same order in every run.
//!
//! What the driver's shader cache has of a pipeline depends on the root
//! signatures alive when the pipeline is made and on the order they were
//! made in, not on the pipeline alone. A serialized root signature has one
//! object, kept for the run ([`get`]), and the list of them is kept on disk
//! in the order they were first made ([`FILE`] beside the pipelines' blobs:
//! a tag, then each behind its length). A run makes the listed ones first,
//! in that order, before the first of the title's pipelines, and appends
//! what it meets new.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};
use windows::core::Interface;

pub(super) const FILE: &str = "root-signatures.bin";
pub(super) const LOCK: &str = "root-signatures.lock";
pub(super) const TAG: &[u8; 8] = b"VICROOT1";

struct Roots {
    /// By serialized description.
    made: HashMap<Vec<u8>, ID3D12RootSignature>,
    dir: Option<PathBuf>,
}

static ROOTS: Mutex<Option<Roots>> = Mutex::new(None);
/// Per-device single-instance interning table for the canonical 31-DWORD universal PC root.
static UNIVERSAL_PC_ROOTS: Mutex<Option<HashMap<usize, ID3D12RootSignature>>> = Mutex::new(None);

/// The root signature of the serialized description `bytes`: the run's one
/// object for it. The first call makes the listed ones, in their order;
/// one not listed is made here and appended to the list.
pub(crate) fn get(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    let roots = roots.get_or_insert_with(|| listed(device));
    if let Some(root) = roots.made.get(bytes) {
        return Ok(root.clone());
    }
    // SAFETY: a serialized root signature, whole.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes) }?;
    roots.made.insert(bytes.to_vec(), root.clone());
    if let Some(dir) = roots.dir.as_deref()
        && let Err(e) = append(dir, bytes)
    {
        tracing::warn!(
            error = %e,
            "host root signatures: the list is not written, the next run makes those of this one in another order"
        );
        roots.dir = None;
    }
    Ok(root)
}

/// Interns **one** canonical 31-DWORD universal PC [`ID3D12RootSignature`] per D3D12 device
/// with zero per-PSO root fallback.
#[allow(dead_code)]
pub(crate) fn get_universal_pc(
    device: &ID3D12Device,
    canonical_blob: &[u8],
) -> windows::core::Result<ID3D12RootSignature> {
    let dev_key = device.as_raw() as usize;
    let mut table = UNIVERSAL_PC_ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = table.get_or_insert_with(HashMap::new);
    if let Some(existing) = map.get(&dev_key) {
        return Ok(existing.clone());
    }
    let root = get(device, canonical_blob)?;
    map.insert(dev_key, root.clone());
    Ok(root)
}

pub(super) fn with_list_lock<T>(dir: &Path, f: impl FnOnce() -> std::io::Result<T>) -> std::io::Result<T> {
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(LOCK))?;
    lock.lock()?;
    f()
}

pub(super) fn parse(bytes: &[u8]) -> (Vec<&[u8]>, usize) {
    let Some(mut rest) = bytes.strip_prefix(TAG) else {
        return (Vec::new(), 0);
    };
    let (mut list, mut whole) = (Vec::new(), TAG.len());
    while let Some((len, after)) = rest.split_first_chunk::<4>() {
        let Some((root, after)) = after.split_at_checked(u32::from_le_bytes(*len) as usize) else {
            break;
        };
        list.push(root);
        whole += 4 + root.len();
        rest = after;
    }
    (list, whole)
}

fn append(dir: &Path, root: &[u8]) -> std::io::Result<()> {
    with_list_lock(dir, || {
        let mut file = open_cut(&dir.join(FILE), |listed| listed.contains(&root))?;
        if let Some(file) = file.as_mut() {
            let mut record = (root.len() as u32).to_le_bytes().to_vec();
            record.extend_from_slice(root);
            file.write_all(&record)?;
        }
        Ok(())
    })
}

fn open_cut(path: &Path, has: impl FnOnce(&[&[u8]]) -> bool) -> std::io::Result<Option<std::fs::File>> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let (listed, whole) = parse(&bytes);
    if has(&listed) {
        return Ok(None);
    }
    file.set_len(whole as u64)?;
    file.seek(SeekFrom::Start(whole as u64))?;
    if whole == 0 {
        file.write_all(TAG)?;
    }
    Ok(Some(file))
}

/// The listed root signatures, made in the list's order, and the list's
/// file cut back to its last whole one (a kill can leave half of one) and
/// open at its end.
fn listed(device: &ID3D12Device) -> Roots {
    let mut made = HashMap::new();
    let Some(dir) = super::blobs::dir() else {
        return Roots { made, dir: None };
    };
    let path = dir.join(FILE);
    let mut refused = 0u32;
    let cut = with_list_lock(dir, || {
        let bytes = std::fs::read(&path).unwrap_or_default();
        for root in parse(&bytes).0 {
            // SAFETY: a serialized root signature a run wrote whole.
            let again: windows::core::Result<ID3D12RootSignature> = unsafe { device.CreateRootSignature(0, root) };
            match again {
                Ok(again) => {
                    made.insert(root.to_vec(), again);
                }
                Err(_) => refused += 1,
            }
        }
        open_cut(&path, |_| false).map(drop)
    });
    if let Err(e) = &cut {
        tracing::warn!(
            error = %e,
            path = %path.display(),
            "host root signatures: the list cannot be written, the next run makes those of this one in another order"
        );
    }
    tracing::info!(
        listed = made.len(),
        refused,
        "host root signatures: those of earlier runs are made again, in the order they were first made (the driver's \
         shader cache has a pipeline by them); the run keeps each and lists what it meets new"
    );
    Roots { made, dir: cut.ok().map(|()| dir.clone()) }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn list(roots: &[Vec<u8>]) -> Vec<u8> {
        let mut out = TAG.to_vec();
        for root in roots {
            out.extend_from_slice(&(root.len() as u32).to_le_bytes());
            out.extend_from_slice(root);
        }
        out
    }

    #[test]
    fn runtime_appends_racing_precompile_merges_keep_every_root_signature_once() {
        let base = std::env::temp_dir().join(format!("larp-roots-race-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let main = base.join("main");
        std::fs::create_dir_all(&main).unwrap();
        let theirs: Vec<Vec<Vec<u8>>> = (0..4u8)
            .map(|w| (0..4u8).map(|j| vec![b'w', w, j]).collect())
            .collect();
        let privates: Vec<PathBuf> = theirs
            .iter()
            .enumerate()
            .map(|(w, roots)| {
                let private = base.join(format!("w{w}"));
                std::fs::create_dir_all(&private).unwrap();
                std::fs::write(private.join(FILE), list(roots)).unwrap();
                private
            })
            .collect();
        let ours: Vec<Vec<u8>> = (0..4u8)
            .flat_map(|t| (0..8u8).map(move |i| vec![b'g', t, i]))
            .collect();
        let expected: HashSet<Vec<u8>> = ours.iter().chain(theirs.iter().flatten()).cloned().collect();
        for _ in 0..20 {
            let _ = std::fs::remove_file(main.join(FILE));
            std::thread::scope(|s| {
                for chunk in ours.chunks(8) {
                    let main = &main;
                    s.spawn(move || {
                        for root in chunk {
                            append(main, root).unwrap();
                            append(main, root).unwrap();
                        }
                    });
                }
                for private in &privates {
                    let main = &main;
                    s.spawn(move || super::super::precompile::merge_roots(private, main).unwrap());
                }
            });
            let bytes = std::fs::read(main.join(FILE)).unwrap();
            let (listed, whole) = parse(&bytes);
            assert_eq!(whole, bytes.len());
            assert_eq!(listed.len(), expected.len());
            let listed: HashSet<Vec<u8>> = listed.into_iter().map(<[u8]>::to_vec).collect();
            assert_eq!(listed, expected);
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
