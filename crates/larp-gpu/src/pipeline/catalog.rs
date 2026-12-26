//! The pipeline catalogs' bytes: a read-only memory mapping of the file's
//! length at open, or a private copy where that is not wanted or not
//! possible (`LARP_CATALOG_MMAP=0`, a system without file mappings).
//!
//! The view covers the file's length at open. Later appends do not extend
//! the view, and a view must be dropped before its file is truncated. The valid length (the bytes up to the
//! first record that does not read) is worked out once, by the caller's
//! `valid_len`, and only those bytes are handed out ([`Catalog::bytes`]).
//!
//! A catalog whose last record is torn is copied instead: the writer
//! repairs it by truncating the file, and Windows does not truncate a file
//! with a mapped view. The copy is of the valid prefix only, as the whole
//! file was before. A clean catalog is only ever appended to by the writer,
//! which a mapping allows. A separate process must follow the same append
//! protocol while a view is live, including avoiding in-place prefix edits.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Guest bytecode from an immutable catalog prefix or a private allocation.
pub(super) enum ContainerBytes {
    Mapped { catalog: Arc<Catalog>, start: usize, len: usize },
    Owned(Arc<[u8]>),
}

impl Default for ContainerBytes {
    fn default() -> Self {
        Self::Owned(Arc::from([]))
    }
}

impl ContainerBytes {
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mapped { catalog, start, len } => {
                let end = start.checked_add(*len).expect("mapped shader range overflow");
                &catalog.bytes()[*start..end]
            }
            Self::Owned(bytes) => bytes,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[cfg(test)]
    pub(super) fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }
}

impl std::ops::Deref for ContainerBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for ContainerBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// File bytes, mapped or copied, with the valid length worked out at open.
pub(crate) struct Catalog {
    source: Source,
    valid: usize,
    /// The file's length when it was opened, before the valid prefix was cut.
    full_len: usize,
}

enum Source {
    #[cfg(windows)]
    Mapped(Mapped),
    Owned(Vec<u8>),
}

impl Catalog {
    /// The file at `path` as a read-only mapping (a private copy when
    /// `LARP_CATALOG_MMAP=0` or the mapping fails), cut at `valid_len`.
    /// A missing file is an empty catalog.
    pub(crate) fn open(path: &Path, valid_len: impl FnOnce(&[u8]) -> u64) -> io::Result<Self> {
        Self::open_with(path, mmap_enabled(), valid_len)
    }

    /// [`Catalog::open`] with the mapping choice given: tests use this, so
    /// that neither path depends on the process's environment.
    pub(crate) fn open_with(
        path: &Path,
        mmap: bool,
        valid_len: impl FnOnce(&[u8]) -> u64,
    ) -> io::Result<Self> {
        let mut catalog = Self::open_source(path, mmap)?;
        let whole = usize::try_from(valid_len(catalog.bytes()))
            .unwrap_or(0)
            .min(catalog.source.len());
        if whole < catalog.source.len() {
            // A torn last record. The next save truncates the file, so no
            // mapping may outlive this; keep the valid prefix in a copy.
            match &mut catalog.source {
                Source::Owned(bytes) => bytes.truncate(whole),
                #[cfg(windows)]
                Source::Mapped(_) => {
                    let mut prefix = Vec::new();
                    prefix.try_reserve_exact(whole).map_err(io::Error::other)?;
                    prefix.extend_from_slice(&catalog.bytes()[..whole]);
                    catalog.source = Source::Owned(prefix);
                }
            }
        }
        catalog.valid = whole;
        Ok(catalog)
    }

    /// Scan without retaining any bytes. The visitor stops at its own
    /// valid boundary and the view is dropped without copying a torn prefix.
    pub(crate) fn visit(path: &Path, visit: impl FnOnce(&[u8])) -> io::Result<(u64, bool)> {
        let catalog = Self::open_source(path, mmap_enabled())?;
        visit(catalog.bytes());
        Ok((catalog.full_len(), catalog.mapped()))
    }

    fn open_source(path: &Path, mmap: bool) -> io::Result<Self> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::empty()),
            Err(error) => return Err(error),
        };
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "catalog longer than an address space"))?;
        if len > isize::MAX as usize {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "catalog exceeds slice length"));
        }
        if len == 0 {
            return Ok(Self::empty());
        }
        #[cfg(windows)]
        let catalog = match mmap.then(|| unsafe { Mapped::new(&file, len).ok() }).flatten() {
            Some(mapped) => Self { source: Source::Mapped(mapped), valid: len, full_len: len },
            _ => Self::owned(file, len)?,
        };
        #[cfg(not(windows))]
        let catalog = {
            let _ = mmap;
            Self::owned(file, len)?
        };
        Ok(catalog)
    }

    pub(crate) fn empty() -> Self {
        Self { source: Source::Owned(Vec::new()), valid: 0, full_len: 0 }
    }

    /// The file's length when it was opened, before the valid prefix was cut.
    pub(crate) fn full_len(&self) -> u64 {
        self.full_len as u64
    }

    /// The valid bytes, as of the file's length when it was opened.
    pub(crate) fn bytes(&self) -> &[u8] {
        match &self.source {
            // SAFETY: the view is of `valid` bytes or more and lives as long
            // as this catalog; it is only read, and the file was opened
            // without write access.
            #[cfg(windows)]
            Source::Mapped(mapped) => unsafe { std::slice::from_raw_parts(mapped.view.Value.cast::<u8>(), self.valid) },
            Source::Owned(bytes) => &bytes[..self.valid],
        }
    }

    /// The valid length in bytes.
    pub(crate) fn len(&self) -> usize {
        self.valid
    }

    /// Whether the bytes are a memory mapping rather than a private copy.
    pub(crate) fn mapped(&self) -> bool {
        match &self.source {
            #[cfg(windows)]
            Source::Mapped(_) => true,
            Source::Owned(_) => false,
        }
    }

    fn owned(file: File, len: usize) -> io::Result<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(io::Error::other)?;
        file.take(len as u64).read_to_end(&mut bytes)?;
        Ok(Self { valid: bytes.len(), full_len: bytes.len(), source: Source::Owned(bytes) })
    }


}

impl Source {
    fn len(&self) -> usize {
        match self {
            #[cfg(windows)]
            Source::Mapped(mapped) => mapped.len,
            Source::Owned(bytes) => bytes.len(),
        }
    }
}

#[cfg(windows)]
struct Mapped {
    mapping: windows_sys::Win32::Foundation::HANDLE,
    view: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

// SAFETY: both handles belong to this object. Catalog exposes only shared
// slices of the fixed read-only view and Drops it after all readers are gone.
#[cfg(windows)]
unsafe impl Send for Mapped {}
#[cfg(windows)]
unsafe impl Sync for Mapped {}

#[cfg(windows)]
impl Mapped {
    /// # Safety
    /// `file` must stay open while the mapping is made (it is dropped by the
    /// caller afterwards); the mapping keeps the file's contents itself.
    unsafe fn new(file: &File, len: usize) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY,
        };
        let max = u64::try_from(len).unwrap_or(u64::MAX);
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle().cast(),
                std::ptr::null(),
                PAGE_READONLY,
                (max >> 32) as u32,
                max as u32,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
        if view.Value.is_null() {
            unsafe { CloseHandle(mapping) };
            return Err(io::Error::last_os_error());
        }
        Ok(Self { mapping, view, len })
    }
}

#[cfg(windows)]
impl Drop for Mapped {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: both came from the calls in `Mapped::new` and are closed
        // once, here.
        unsafe {
            UnmapViewOfFile(self.view);
            CloseHandle(self.mapping);
        }
    }
}

/// Whether catalogs are mapped: on unless `LARP_CATALOG_MMAP` says off.
/// The environment is read once, on the first catalog.
fn mmap_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_mmap(std::env::var("LARP_CATALOG_MMAP").ok().as_deref()))
}

pub(super) fn parse_mmap(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_mmap_switch_defaults_on_and_reads_the_usual_off_values() {
        assert!(parse_mmap(None));
        assert!(parse_mmap(Some("1")));
        assert!(parse_mmap(Some("on")));
        assert!(!parse_mmap(Some("0")));
        assert!(!parse_mmap(Some(" off ")));
        assert!(!parse_mmap(Some("false")));
        assert!(!parse_mmap(Some("NO")));
    }
}
