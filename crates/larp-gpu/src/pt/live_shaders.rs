use super::{gpu, reuse};
use crate::rrdecode::frontdoor;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock, RwLockReadGuard};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

static GEN: AtomicU64 = AtomicU64::new(0);
static SEQUENCE: AtomicU64 = AtomicU64::new(0);
static WRITER: Mutex<()> = Mutex::new(());
static OVERRIDES: LazyLock<RwLock<Overrides>> = LazyLock::new(Default::default);

pub(crate) enum Selected<'a, T> {
    Builtin(&'a T),
    Live(Arc<T>),
}

impl<T> Deref for Selected<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Self::Builtin(pass) => pass,
            Self::Live(pass) => pass,
        }
    }
}

#[derive(Default)]
pub(crate) struct Overrides {
    pt: HashMap<&'static str, Arc<gpu::Pass>>,
    rr: HashMap<&'static str, Arc<crate::rrdecode::Pass>>,
}

impl Overrides {
    pub(super) fn pt(&self, name: &str) -> Option<Selected<'static, gpu::Pass>> {
        self.pt.get(name).cloned().map(Selected::Live)
    }

    pub(crate) fn rr(&self, name: &str) -> Option<Selected<'static, crate::rrdecode::Pass>> {
        self.rr.get(name).cloned().map(Selected::Live)
    }
}

#[inline]
pub(crate) fn active() -> Option<RwLockReadGuard<'static, Overrides>> {
    if GEN.load(Ordering::Acquire) == 0 {
        return None;
    }
    Some(OVERRIDES.read().unwrap_or_else(|error| error.into_inner()))
}

#[derive(Default)]
pub struct ReloadReport {
    pub generation: u64,
    pub reloaded: Vec<(&'static str, String, f64)>,
    pub errors: Vec<(&'static str, String)>,
}

impl ReloadReport {
    pub fn json(&self) -> Value {
        json!({"gen": self.generation, "reloaded": self.reloaded, "errors": self.errors})
    }
}

pub fn clear() -> ReloadReport {
    let _writer = WRITER.lock().unwrap_or_else(|error| error.into_inner());
    if GEN.load(Ordering::Acquire) != 0 {
        let mut overrides = OVERRIDES.write().unwrap_or_else(|error| error.into_inner());
        *overrides = Overrides::default();
        GEN.store(0, Ordering::Release);
    }
    ReloadReport::default()
}

pub fn reload_from_dir(dir: &Path) -> ReloadReport {
    match crate::host::made_host() {
        Some(host) => reload(&host.device, dir),
        None => ReloadReport {
            generation: GEN.load(Ordering::Acquire),
            errors: vec![("device", "host D3D12 device is not ready".into())],
            ..Default::default()
        },
    }
}

fn container_root(code: &[u8]) -> Option<&[u8]> {
    let word = |offset: usize| {
        Some(u32::from_le_bytes(code.get(offset..offset.checked_add(4)?)?.try_into().ok()?) as usize)
    };
    if !code.starts_with(b"DXBC") || word(24)? != code.len() {
        return None;
    }
    let count = word(28)?;
    let table = code.get(32..32usize.checked_add(count.checked_mul(4)?)?)?;
    for row in table.chunks_exact(4) {
        let offset = u32::from_le_bytes(row.try_into().ok()?) as usize;
        let start = offset.checked_add(8)?;
        let part = code.get(offset..start)?;
        if &part[..4] == b"RTS0" {
            return code.get(start..start.checked_add(word(offset + 4)?)?);
        }
    }
    None
}

fn compile_pt(device: &ID3D12Device, code: &[u8], builtin: &[u8]) -> Result<gpu::Pass, String> {
    if !code.starts_with(b"DXBC")
        || !code.get(4..20).is_some_and(|hash| hash.iter().any(|&byte| byte != 0))
    {
        return Err("expected a signed DXIL container".into());
    }
    let root = container_root(code).ok_or("missing embedded root signature")?;
    if Some(root) != container_root(builtin) {
        return Err("root signature differs from the recording ABI".into());
    }
    gpu::make_pass(device, code).map_err(|error| error.to_string())
}

fn reload(device: &ID3D12Device, dir: &Path) -> ReloadReport {
    let _writer = WRITER.lock().unwrap_or_else(|error| error.into_inner());
    let mut report = ReloadReport { generation: GEN.load(Ordering::Acquire), ..Default::default() };
    let mut staged = Overrides::default();
    for (name, builtin) in gpu::LIVE_SHADERS.into_iter().chain(reuse::live_shaders()) {
        if let Some(pass) = load(dir, name, "dxil", &mut report, |code| compile_pt(device, code, builtin)) {
            staged.pt.insert(name, Arc::new(pass));
        }
    }
    for (name, entry) in frontdoor::LIVE_SHADERS {
        if let Some(pass) = load(dir, name, "hlsl", &mut report, |code| {
            let source = std::str::from_utf8(code).map_err(|error| error.to_string())?;
            frontdoor::compile_live_pass(device, source, entry)
        }) {
            staged.rr.insert(name, Arc::new(pass));
        }
    }
    if !report.reloaded.is_empty() {
        let mut overrides = OVERRIDES.write().unwrap_or_else(|error| error.into_inner());
        overrides.pt.extend(staged.pt);
        overrides.rr.extend(staged.rr);
        report.generation = SEQUENCE.fetch_add(1, Ordering::Relaxed) + 1;
        GEN.store(report.generation, Ordering::Release);
    } else if report.errors.is_empty() {
        report.errors.push(("directory", format!("no supported shader files in {}", dir.display())));
    }
    report
}

fn load<T>(
    dir: &Path,
    name: &'static str,
    extension: &str,
    report: &mut ReloadReport,
    build: impl FnOnce(&[u8]) -> Result<T, String>,
) -> Option<T> {
    let path = dir.join(format!("{name}.{extension}"));
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            report.errors.push((name, error.to_string()));
            return None;
        }
    };
    let started = Instant::now();
    match build(&bytes) {
        Ok(pass) => {
            let hash = format!("{:x}", Sha256::digest(&bytes));
            report.reloaded.push((name, hash[..8].into(), started.elapsed().as_secs_f64() * 1_000.0));
            Some(pass)
        }
        Err(error) => {
            report.errors.push((name, error));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_dxil_replaces_the_pipeline_and_invalid_bytes_leave_it_live() {
        let device = crate::host::test_device();
        clear();
        assert!(active().is_none());
        let dir = std::env::temp_dir().join(format!("pt-live-shaders-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let name = "pt_standalone_ao";
        let path = dir.join(format!("{name}.dxil"));
        let builtin = super::super::selected_standalone_pass(&device).unwrap();
        std::fs::write(&path, gpu::STANDALONE_SHADER).unwrap();
        let step1_path = dir.join("pt_probe_step1.dxil");
        std::fs::write(&step1_path, gpu::PROBE_STEP1_SHADER.1).unwrap();
        let first = reload(&device, &dir);
        assert!(first.generation > 0 && first.errors.is_empty(), "{:?}", first.errors);
        let live = super::super::selected_standalone_pass(&device).unwrap();
        assert_ne!(live.pso, builtin.pso);
        assert_eq!(first.reloaded.len(), 2);
        let live_step1 = super::super::probe_step1::selected_pass(&device).unwrap();
        assert!(matches!(live_step1, Selected::Live(_)));
        std::fs::remove_file(step1_path).unwrap();
        let second = reload(&device, &dir);
        assert!(second.generation > first.generation);
        let live = super::super::selected_standalone_pass(&device).unwrap();
        std::fs::write(&path, b"DXBC").unwrap();
        let bad = reload(&device, &dir);
        assert_eq!(bad.generation, second.generation);
        assert_eq!(bad.errors.len(), 1);
        assert_eq!(super::super::selected_standalone_pass(&device).unwrap().pso, live.pso);
        clear();
        assert!(active().is_none());
        assert_eq!(super::super::selected_standalone_pass(&device).unwrap().pso, builtin.pso);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
