//! Translation certificates (`VICCERT2`): the containers whose translation a new build
//! produces byte for byte as an older build did, so a record kept under the older build's key
//! may be served under the new one after both the complete certificate checksum and the record's
//! payload hash are verified.

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::io::{Read, Write as _};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"VICCERT2";
pub const HEADER_LEN: usize = 8 + 32 + 32 + 32 + 4;
pub const ENTRY_LEN: usize = 32 + 1 + 1 + 32 + 32 + 32;
/// Trailing BLAKE3 integrity checksum covering the entire header and entry table.
pub const CHECKSUM_LEN: usize = blake3::OUT_LEN;
pub const MAX_ENTRIES: u32 = 1 << 20;
/// Flag bits an entry may carry: the translation's program flags and [`FLAG_QUAD_MASK`].
pub const KNOWN_FLAGS: u8 = 0b1000_0011;
/// The entry is the quad mask variant's translation, not the program's own.
pub const FLAG_QUAD_MASK: u8 = 0b1000_0000;
/// Header line for deterministic text manifests consumed by [`Cert::from_manifests`].
pub const MANIFEST_MAGIC: &str = "VICMAN1";
/// Build-generated provenance manifest filename required inside verified payload directories.
pub const PROVENANCE_FILE: &str = "manifest.vicman";

const INTEGRITY_DOMAIN: &[u8] = b"larp-viccert2-integrity-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertEntry {
    pub container_blake3: [u8; 32],
    pub wave32: u8,
    pub flags: u8,
    pub rules_old: [u8; 32],
    pub rules_new: [u8; 32],
    pub translated_blake3: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cert {
    pub old_build: [u8; 32],
    pub new_build: [u8; 32],
    pub host_profile_digest: [u8; 32],
    pub entries: Vec<CertEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertError {
    TooShort(usize),
    BadMagic,
    BadChecksum,
    TooManyEntries(u32),
    Length { expected: usize, actual: usize },
    BadWave32 { entry: usize, value: u8 },
    UnknownFlags { entry: usize, value: u8 },
    Duplicate { entry: usize },
    SameBuild,
    HostProfileMismatch,
    MissingProvenance(String),
    ProvenanceMismatch(String),
    Manifest(String),
    Io(String),
}

impl fmt::Display for CertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort(len) => write!(f, "{len} bytes is shorter than a VICCERT2 header"),
            Self::BadMagic => write!(f, "not a VICCERT2 certificate"),
            Self::BadChecksum => write!(f, "VICCERT2 integrity checksum mismatch"),
            Self::TooManyEntries(n) => write!(f, "{n} entries is more than {MAX_ENTRIES}"),
            Self::Length { expected, actual } => {
                write!(f, "expected {expected} bytes, found {actual}")
            }
            Self::BadWave32 { entry, value } => {
                write!(f, "entry {entry}: wave32 byte {value} is not 0 or 1")
            }
            Self::UnknownFlags { entry, value } => {
                write!(f, "entry {entry}: unknown flag bits {value:#04x}")
            }
            Self::Duplicate { entry } => {
                write!(f, "entry {entry}: a second entry for the same lookup")
            }
            Self::SameBuild => write!(f, "old and new build are the same"),
            Self::HostProfileMismatch => {
                write!(f, "old and new manifests were built for different host profiles")
            }
            Self::MissingProvenance(msg) => {
                write!(f, "missing build-generated provenance: {msg}")
            }
            Self::ProvenanceMismatch(msg) => {
                write!(f, "provenance mismatch: {msg}")
            }
            Self::Manifest(msg) => write!(f, "invalid translation manifest: {msg}"),
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CertError {}

/// What a translation is looked up by under the new build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CertLookup {
    pub container_blake3: [u8; 32],
    pub wave32: u8,
    pub flags: u8,
    pub rules_new: [u8; 32],
}

impl CertEntry {
    pub fn lookup(&self) -> CertLookup {
        CertLookup {
            container_blake3: self.container_blake3,
            wave32: self.wave32,
            flags: self.flags,
            rules_new: self.rules_new,
        }
    }

    /// Whether `payload` is the translation this entry certifies.
    pub fn certifies(&self, payload: &[u8]) -> bool {
        *blake3::hash(payload).as_bytes() == self.translated_blake3
    }
}

fn take<const N: usize>(bytes: &[u8], at: &mut usize) -> [u8; N] {
    let out = bytes[*at..*at + N]
        .try_into()
        .expect("bounds checked by the caller");
    *at += N;
    out
}

fn integrity_checksum(body: &[u8]) -> [u8; CHECKSUM_LEN] {
    let mut h = blake3::Hasher::new();
    h.update(&(INTEGRITY_DOMAIN.len() as u64).to_le_bytes());
    h.update(INTEGRITY_DOMAIN);
    h.update(&(body.len() as u64).to_le_bytes());
    h.update(body);
    *h.finalize().as_bytes()
}

impl Cert {
    pub fn encode(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(HEADER_LEN + self.entries.len() * ENTRY_LEN + CHECKSUM_LEN);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.old_build);
        out.extend_from_slice(&self.new_build);
        out.extend_from_slice(&self.host_profile_digest);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            out.extend_from_slice(&e.container_blake3);
            out.push(e.wave32);
            out.push(e.flags);
            out.extend_from_slice(&e.rules_old);
            out.extend_from_slice(&e.rules_new);
            out.extend_from_slice(&e.translated_blake3);
        }
        let checksum = integrity_checksum(&out);
        out.extend_from_slice(&checksum);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, CertError> {
        if bytes.len() < HEADER_LEN {
            return Err(CertError::TooShort(bytes.len()));
        }
        if &bytes[..8] != MAGIC {
            return Err(CertError::BadMagic);
        }
        let mut at = 8;
        let old_build = take::<32>(bytes, &mut at);
        let new_build = take::<32>(bytes, &mut at);
        let host_profile_digest = take::<32>(bytes, &mut at);
        let count = u32::from_le_bytes(take::<4>(bytes, &mut at));
        if count > MAX_ENTRIES {
            return Err(CertError::TooManyEntries(count));
        }
        let body_len = HEADER_LEN + count as usize * ENTRY_LEN;
        let expected = body_len + CHECKSUM_LEN;
        if bytes.len() != expected {
            return Err(CertError::Length {
                expected,
                actual: bytes.len(),
            });
        }
        let (body, trailer) = bytes.split_at(body_len);
        if integrity_checksum(body) != trailer {
            return Err(CertError::BadChecksum);
        }
        if old_build == new_build {
            return Err(CertError::SameBuild);
        }
        let mut entries = Vec::with_capacity(count as usize);
        let mut seen = std::collections::HashSet::with_capacity(count as usize);
        for entry in 0..count as usize {
            let e = CertEntry {
                container_blake3: take::<32>(body, &mut at),
                wave32: take::<1>(body, &mut at)[0],
                flags: take::<1>(body, &mut at)[0],
                rules_old: take::<32>(body, &mut at),
                rules_new: take::<32>(body, &mut at),
                translated_blake3: take::<32>(body, &mut at),
            };
            if e.wave32 > 1 {
                return Err(CertError::BadWave32 {
                    entry,
                    value: e.wave32,
                });
            }
            if e.flags & !KNOWN_FLAGS != 0 {
                return Err(CertError::UnknownFlags {
                    entry,
                    value: e.flags,
                });
            }
            if !seen.insert(e.lookup()) {
                return Err(CertError::Duplicate { entry });
            }
            entries.push(e);
        }
        Ok(Self {
            old_build,
            new_build,
            host_profile_digest,
            entries,
        })
    }

    /// Reads and decodes the certificate at `path`, refusing a file longer than the largest
    /// certificate before reading it.
    pub fn read(path: &Path) -> Result<Self, CertError> {
        let max = HEADER_LEN + MAX_ENTRIES as usize * ENTRY_LEN + CHECKSUM_LEN;
        let file = std::fs::File::open(path).map_err(|e| CertError::Io(e.to_string()))?;
        let len = file
            .metadata()
            .map_err(|e| CertError::Io(e.to_string()))?
            .len();
        if len > max as u64 {
            return Err(CertError::Length {
                expected: max,
                actual: len.min(usize::MAX as u64) as usize,
            });
        }
        let mut bytes = Vec::with_capacity(len as usize);
        file.take(max as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| CertError::Io(e.to_string()))?;
        Self::decode(&bytes)
    }

    /// The certificate's entries for this build and host, or `None` when it was made for
    /// another build or another host profile.
    pub fn arm(self, current_build: &[u8; 32], host_profile_digest: &[u8; 32]) -> Option<Armed> {
        if self.new_build != *current_build || self.host_profile_digest != *host_profile_digest {
            return None;
        }
        let index = self.entries.iter().map(|e| (e.lookup(), *e)).collect();
        Some(Armed {
            old_build: self.old_build,
            new_build: self.new_build,
            index,
        })
    }
}

/// A certificate accepted for the running build and host.
#[derive(Debug)]
pub struct Armed {
    pub old_build: [u8; 32],
    pub new_build: [u8; 32],
    index: HashMap<CertLookup, CertEntry>,
}

impl Armed {
    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn find(&self, lookup: &CertLookup) -> Option<&CertEntry> {
        self.index.get(lookup)
    }
}

/// One shader translation record inside a [`CertManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertManifestEntry {
    pub container_blake3: [u8; 32],
    pub wave32: u8,
    pub flags: u8,
    pub rules: [u8; 32],
    pub translated_blake3: [u8; 32],
}

/// Complete, deterministic summary of a single build's shader translations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertManifest {
    pub build: [u8; 32],
    pub host_profile_digest: [u8; 32],
    pub entries: Vec<CertManifestEntry>,
}

/// Counts emitted by [`Cert::from_manifests`] and [`Cert::from_verified_payload_dirs`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CertBuildStats {
    pub old_entries: usize,
    pub new_entries: usize,
    pub certified: usize,
    pub changed: usize,
    pub only_old: usize,
    pub only_new: usize,
}

/// Encodes `bytes` as lowercase hexadecimal.
pub fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Decodes a 64-character hexadecimal string into a 32-byte digest.
pub fn decode_hex_32(hex: &str) -> Result<[u8; 32], CertError> {
    let hex = hex.trim();
    if hex.len() != 64 {
        return Err(CertError::Manifest(format!(
            "expected 64 hex chars, got {}",
            hex.len()
        )));
    }
    let mut out = [0u8; 32];
    for (dst, chunk) in out.iter_mut().zip(hex.as_bytes().chunks_exact(2)) {
        let s = std::str::from_utf8(chunk)
            .map_err(|_| CertError::Manifest("non-ASCII hex digit".to_owned()))?;
        *dst = u8::from_str_radix(s, 16)
            .map_err(|_| CertError::Manifest(format!("invalid hex byte {s:?}")))?;
    }
    Ok(out)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), CertError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| CertError::Io(e.to_string()))?;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "cert".to_owned());
    let tmp = path.with_file_name(format!(".{file_name}.{}-{nanos}.tmp", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(CertError::Io(e.to_string()));
    }
    Ok(())
}

impl CertManifest {
    /// Encodes the manifest into canonical, deterministically sorted `VICMAN1` text.
    pub fn encode(&self) -> String {
        let mut sorted = self.entries.clone();
        sorted.sort_by_key(|e| {
            (
                e.container_blake3,
                e.wave32,
                e.flags,
                e.rules,
                e.translated_blake3,
            )
        });
        let mut out = String::with_capacity(192 + sorted.len() * 204);
        let _ = writeln!(out, "{MANIFEST_MAGIC}");
        let _ = writeln!(out, "build {}", encode_hex(&self.build));
        let _ = writeln!(out, "host_profile {}", encode_hex(&self.host_profile_digest));
        for e in &sorted {
            let _ = writeln!(
                out,
                "{} {} {:02x} {} {}",
                encode_hex(&e.container_blake3),
                e.wave32,
                e.flags,
                encode_hex(&e.rules),
                encode_hex(&e.translated_blake3),
            );
        }
        out
    }

    /// Parses and validates a `VICMAN1` manifest.
    pub fn decode(text: &str) -> Result<Self, CertError> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let magic = lines
            .next()
            .ok_or_else(|| CertError::Manifest("empty manifest".to_owned()))?;
        if magic != MANIFEST_MAGIC {
            return Err(CertError::Manifest(format!(
                "expected header {MANIFEST_MAGIC}, got {magic:?}"
            )));
        }
        let build_line = lines
            .next()
            .ok_or_else(|| CertError::Manifest("missing build line".to_owned()))?;
        let build_hex = build_line
            .strip_prefix("build ")
            .ok_or_else(|| CertError::Manifest(format!("bad build line: {build_line:?}")))?;
        let build = decode_hex_32(build_hex)?;

        let profile_line = lines
            .next()
            .ok_or_else(|| CertError::Manifest("missing host_profile line".to_owned()))?;
        let profile_hex = profile_line
            .strip_prefix("host_profile ")
            .ok_or_else(|| {
                CertError::Manifest(format!("bad host_profile line: {profile_line:?}"))
            })?;
        let host_profile_digest = decode_hex_32(profile_hex)?;

        let mut entries = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (entry, line) in lines.enumerate() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 5 || parts.len() > 6 {
                return Err(CertError::Manifest(format!(
                    "entry {entry}: expected 5 or 6 fields, found {}",
                    parts.len()
                )));
            }
            let container_blake3 = decode_hex_32(parts[0])?;
            let wave32: u8 = parts[1].parse().map_err(|_| {
                CertError::Manifest(format!("entry {entry}: invalid wave32 {:?}", parts[1]))
            })?;
            if wave32 > 1 {
                return Err(CertError::BadWave32 {
                    entry,
                    value: wave32,
                });
            }
            let flags = u8::from_str_radix(parts[2], 16).map_err(|_| {
                CertError::Manifest(format!("entry {entry}: invalid flags {:?}", parts[2]))
            })?;
            if flags & !KNOWN_FLAGS != 0 {
                return Err(CertError::UnknownFlags {
                    entry,
                    value: flags,
                });
            }
            let rules = decode_hex_32(parts[3])?;
            let translated_blake3 = decode_hex_32(parts[4])?;
            if !seen.insert((container_blake3, wave32, flags)) {
                return Err(CertError::Duplicate { entry });
            }
            entries.push(CertManifestEntry {
                container_blake3,
                wave32,
                flags,
                rules,
                translated_blake3,
            });
        }
        Ok(Self {
            build,
            host_profile_digest,
            entries,
        })
    }

    pub fn read(path: &Path) -> Result<Self, CertError> {
        let text = std::fs::read_to_string(path).map_err(|e| CertError::Io(e.to_string()))?;
        Self::decode(&text)
    }

    pub fn write_atomic(&self, path: &Path) -> Result<(), CertError> {
        atomic_write(path, self.encode().as_bytes())
    }
}

fn parse_payload_filename(name: &str) -> Option<([u8; 32], u8, u8, [u8; 32])> {
    let stem = name
        .strip_suffix(".vsh4")
        .or_else(|| name.strip_suffix(".dxil"))
        .or_else(|| name.strip_suffix(".bin"))?;
    let parts: Vec<&str> = stem.split('.').collect();
    match parts.as_slice() {
        [container_hex] => {
            let container_blake3 = decode_hex_32(container_hex).ok()?;
            Some((container_blake3, 1, 0, [0u8; 32]))
        }
        [container_hex, "quad"] => {
            let container_blake3 = decode_hex_32(container_hex).ok()?;
            Some((container_blake3, 1, FLAG_QUAD_MASK, [0u8; 32]))
        }
        [container_hex, wave_str, flags_hex, rules_hex] => {
            let container_blake3 = decode_hex_32(container_hex).ok()?;
            let wave32: u8 = wave_str.parse().ok()?;
            let flags = u8::from_str_radix(flags_hex, 16).ok()?;
            let rules = decode_hex_32(rules_hex).ok()?;
            if wave32 > 1 || (flags & !KNOWN_FLAGS) != 0 {
                return None;
            }
            Some((container_blake3, wave32, flags, rules))
        }
        _ => None,
    }
}

/// Loads and cross-checks a payload export directory against its mandatory build-generated
/// `manifest.vicman` provenance file. Refuses missing provenance, unrecorded/missing payload
/// files, or any byte hash that disagrees with the recorded manifest.
fn verified_manifest_from_payload_dir(dir: &Path) -> Result<CertManifest, CertError> {
    let prov_path = dir.join(PROVENANCE_FILE);
    if !prov_path.is_file() {
        return Err(CertError::MissingProvenance(format!(
            "{} not found in {}",
            PROVENANCE_FILE,
            dir.display()
        )));
    }
    let manifest = CertManifest::read(&prov_path)?;

    let mut expected_by_key: HashMap<([u8; 32], u8, u8), CertManifestEntry> =
        HashMap::with_capacity(manifest.entries.len());
    for (idx, &e) in manifest.entries.iter().enumerate() {
        if expected_by_key
            .insert((e.container_blake3, e.wave32, e.flags), e)
            .is_some()
        {
            return Err(CertError::Duplicate { entry: idx });
        }
    }

    let mut paths = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let rd = std::fs::read_dir(&cur).map_err(|e| CertError::Io(e.to_string()))?;
        for item in rd {
            let entry = item.map_err(|e| CertError::Io(e.to_string()))?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() && path != prov_path {
                paths.push(path);
            }
        }
    }
    paths.sort();

    let mut verified_keys = std::collections::HashSet::with_capacity(expected_by_key.len());
    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((container_blake3, wave32, flags, rules)) = parse_payload_filename(name) else {
            continue;
        };
        let key = (container_blake3, wave32, flags);
        if !verified_keys.insert(key) {
            return Err(CertError::Duplicate {
                entry: verified_keys.len() - 1,
            });
        }
        let Some(recorded) = expected_by_key.get(&key) else {
            return Err(CertError::ProvenanceMismatch(format!(
                "{} contains payload {} not recorded in {}",
                dir.display(),
                name,
                PROVENANCE_FILE
            )));
        };
        if recorded.rules != rules {
            return Err(CertError::ProvenanceMismatch(format!(
                "{}: rules in {} disagree with {}",
                dir.display(),
                name,
                PROVENANCE_FILE
            )));
        }
        let bytes = std::fs::read(&path).map_err(|e| CertError::Io(e.to_string()))?;
        let actual = *blake3::hash(&bytes).as_bytes();
        if actual != recorded.translated_blake3 {
            return Err(CertError::ProvenanceMismatch(format!(
                "{}: payload bytes in {} disagree with {}",
                dir.display(),
                name,
                PROVENANCE_FILE
            )));
        }
    }

    if verified_keys.len() != expected_by_key.len() {
        return Err(CertError::ProvenanceMismatch(format!(
            "{}: {} manifest entries have no matching payload file on disk",
            dir.display(),
            expected_by_key.len() - verified_keys.len()
        )));
    }
    Ok(manifest)
}

fn check_expected_provenance(
    old: &CertManifest,
    new: &CertManifest,
    expected_old_build: Option<[u8; 32]>,
    expected_new_build: Option<[u8; 32]>,
    expected_host_profile: Option<[u8; 32]>,
) -> Result<(), CertError> {
    if let Some(exp) = expected_old_build
        && old.build != exp
    {
        return Err(CertError::ProvenanceMismatch(format!(
            "old manifest build {} != expected {}",
            encode_hex(&old.build),
            encode_hex(&exp)
        )));
    }
    if let Some(exp) = expected_new_build
        && new.build != exp
    {
        return Err(CertError::ProvenanceMismatch(format!(
            "new manifest build {} != expected {}",
            encode_hex(&new.build),
            encode_hex(&exp)
        )));
    }
    if let Some(exp) = expected_host_profile
        && (old.host_profile_digest != exp || new.host_profile_digest != exp)
    {
        return Err(CertError::ProvenanceMismatch(format!(
            "manifest host profile does not match expected {}",
            encode_hex(&exp)
        )));
    }
    Ok(())
}

impl Cert {
    /// Deterministically builds a `VICCERT2` certificate from two build manifests,
    /// certifying every entry whose translated payload digest is bit-identical across builds
    /// and dropping every entry whose output changed or is missing in either build.
    pub fn from_manifests(
        old: &CertManifest,
        new: &CertManifest,
    ) -> Result<(Self, CertBuildStats), CertError> {
        if old.build == new.build {
            return Err(CertError::SameBuild);
        }
        if old.host_profile_digest != new.host_profile_digest {
            return Err(CertError::HostProfileMismatch);
        }
        let mut old_by_key: HashMap<([u8; 32], u8, u8), CertManifestEntry> =
            HashMap::with_capacity(old.entries.len());
        for (idx, &e) in old.entries.iter().enumerate() {
            if e.wave32 > 1 {
                return Err(CertError::BadWave32 {
                    entry: idx,
                    value: e.wave32,
                });
            }
            if e.flags & !KNOWN_FLAGS != 0 {
                return Err(CertError::UnknownFlags {
                    entry: idx,
                    value: e.flags,
                });
            }
            if old_by_key
                .insert((e.container_blake3, e.wave32, e.flags), e)
                .is_some()
            {
                return Err(CertError::Duplicate { entry: idx });
            }
        }

        let mut new_seen = std::collections::HashSet::with_capacity(new.entries.len());
        let mut entries = Vec::new();
        let mut stats = CertBuildStats {
            old_entries: old.entries.len(),
            new_entries: new.entries.len(),
            ..CertBuildStats::default()
        };
        for (idx, &ne) in new.entries.iter().enumerate() {
            if ne.wave32 > 1 {
                return Err(CertError::BadWave32 {
                    entry: idx,
                    value: ne.wave32,
                });
            }
            if ne.flags & !KNOWN_FLAGS != 0 {
                return Err(CertError::UnknownFlags {
                    entry: idx,
                    value: ne.flags,
                });
            }
            let key = (ne.container_blake3, ne.wave32, ne.flags);
            if !new_seen.insert(key) {
                return Err(CertError::Duplicate { entry: idx });
            }
            match old_by_key.get(&key) {
                Some(&oe) if oe.translated_blake3 == ne.translated_blake3 => {
                    entries.push(CertEntry {
                        container_blake3: ne.container_blake3,
                        wave32: ne.wave32,
                        flags: ne.flags,
                        rules_old: oe.rules,
                        rules_new: ne.rules,
                        translated_blake3: ne.translated_blake3,
                    });
                    stats.certified += 1;
                }
                Some(_) => {
                    stats.changed += 1;
                }
                None => {
                    stats.only_new += 1;
                }
            }
        }
        stats.only_old = old_by_key.len() - (stats.certified + stats.changed);
        if entries.len() > MAX_ENTRIES as usize {
            return Err(CertError::TooManyEntries(
                entries.len().min(u32::MAX as usize) as u32,
            ));
        }
        entries.sort_by_key(|e| (e.container_blake3, e.wave32, e.flags, e.rules_new));
        let cert = Self {
            old_build: old.build,
            new_build: new.build,
            host_profile_digest: new.host_profile_digest,
            entries,
        };
        Ok((cert, stats))
    }

    /// Builds a `VICCERT2` certificate from two build-generated manifests while asserting
    /// optional expected build/profile digests fail-closed.
    pub fn from_verified_manifests(
        old: &CertManifest,
        new: &CertManifest,
        expected_old_build: Option<[u8; 32]>,
        expected_new_build: Option<[u8; 32]>,
        expected_host_profile: Option<[u8; 32]>,
    ) -> Result<(Self, CertBuildStats), CertError> {
        check_expected_provenance(
            old,
            new,
            expected_old_build,
            expected_new_build,
            expected_host_profile,
        )?;
        Self::from_manifests(old, new)
    }

    /// Deterministically builds a `VICCERT2` certificate from two payload directories that each
    /// contain a build-generated `manifest.vicman` provenance file matching every payload file on
    /// disk. Never trusts raw CLI build IDs without matching provenance.
    pub fn from_verified_payload_dirs(
        old_dir: &Path,
        new_dir: &Path,
        expected_old_build: Option<[u8; 32]>,
        expected_new_build: Option<[u8; 32]>,
        expected_host_profile: Option<[u8; 32]>,
    ) -> Result<(Self, CertBuildStats), CertError> {
        let old = verified_manifest_from_payload_dir(old_dir)?;
        let new = verified_manifest_from_payload_dir(new_dir)?;
        Self::from_verified_manifests(
            &old,
            &new,
            expected_old_build,
            expected_new_build,
            expected_host_profile,
        )
    }

    /// Validates, encodes (including full-artifact integrity checksum), and atomically writes
    /// the certificate to `path`.
    pub fn write_atomic(&self, path: &Path) -> Result<(), CertError> {
        let bytes = self.encode();
        let _ = Self::decode(&bytes)?;
        atomic_write(path, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cert(n: usize) -> Cert {
        let entries = (0..n)
            .map(|i| {
                let b = i as u8;
                CertEntry {
                    container_blake3: [b.wrapping_add(1); 32],
                    wave32: (i & 1) as u8,
                    flags: (i & 3) as u8,
                    rules_old: [b.wrapping_add(2); 32],
                    rules_new: [b.wrapping_add(3); 32],
                    translated_blake3: *blake3::hash(&[b]).as_bytes(),
                }
            })
            .collect();
        Cert {
            old_build: [0xa0; 32],
            new_build: [0xb0; 32],
            host_profile_digest: [0xc0; 32],
            entries,
        }
    }

    fn resign(bytes: &mut [u8]) {
        let body_len = bytes.len() - CHECKSUM_LEN;
        let checksum = integrity_checksum(&bytes[..body_len]);
        bytes[body_len..].copy_from_slice(&checksum);
    }

    #[test]
    fn round_trips_byte_for_byte() {
        for n in [0, 1, 7] {
            let c = cert(n);
            let bytes = c.encode();
            assert_eq!(bytes.len(), HEADER_LEN + n * ENTRY_LEN + CHECKSUM_LEN);
            assert_eq!(&bytes[..8], MAGIC);
            assert_eq!(Cert::decode(&bytes).unwrap(), c);
            assert_eq!(Cert::decode(&bytes).unwrap().encode(), bytes);
        }
    }

    #[test]
    fn refuses_hostile_input_and_same_length_corruption() {
        let good = cert(3).encode();
        for cut in [0, 7, HEADER_LEN - 1] {
            assert_eq!(Cert::decode(&good[..cut]), Err(CertError::TooShort(cut)));
        }
        for cut in [HEADER_LEN, good.len() - 1] {
            assert!(matches!(
                Cert::decode(&good[..cut]),
                Err(CertError::Length { .. })
            ));
        }
        let mut longer = good.clone();
        longer.push(0);
        assert!(matches!(
            Cert::decode(&longer),
            Err(CertError::Length { .. })
        ));
        let mut legacy_v1 = good.clone();
        legacy_v1[7] = b'1';
        assert_eq!(Cert::decode(&legacy_v1), Err(CertError::BadMagic));
        let mut huge = good.clone();
        huge[HEADER_LEN - 4..HEADER_LEN].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            Cert::decode(&huge),
            Err(CertError::TooManyEntries(u32::MAX))
        );
        let mut lying = good.clone();
        lying[HEADER_LEN - 4..HEADER_LEN].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            Cert::decode(&lying),
            Err(CertError::Length { .. })
        ));

        // Same-length 1-bit flip in header, entry body, and trailer must fail checksum.
        for flip_at in [8, HEADER_LEN + 5, HEADER_LEN + ENTRY_LEN + 10, good.len() - 1] {
            let mut flipped = good.clone();
            flipped[flip_at] ^= 0x01;
            assert_eq!(
                Cert::decode(&flipped),
                Err(CertError::BadChecksum),
                "1-bit flip at offset {flip_at} must be rejected"
            );
        }

        // Mixed-generation same-length splice: incoming header from cert_new + entries from cert_old
        // (same entry count) with either trailer must fail closed with BadChecksum!
        let old_cert = cert(3);
        let mut new_cert = cert(3);
        new_cert.new_build = [0xd0; 32];
        new_cert.entries[1].translated_blake3 = [0xee; 32];
        let old_bytes = old_cert.encode();
        let new_bytes = new_cert.encode();
        assert_eq!(old_bytes.len(), new_bytes.len());
        let mut mixed_a = Vec::with_capacity(old_bytes.len());
        mixed_a.extend_from_slice(&new_bytes[..HEADER_LEN]);
        mixed_a.extend_from_slice(&old_bytes[HEADER_LEN..]);
        assert_eq!(Cert::decode(&mixed_a), Err(CertError::BadChecksum));
        let mut mixed_b = Vec::with_capacity(old_bytes.len());
        mixed_b.extend_from_slice(&new_bytes[..HEADER_LEN]);
        mixed_b.extend_from_slice(&old_bytes[HEADER_LEN..old_bytes.len() - CHECKSUM_LEN]);
        mixed_b.extend_from_slice(&new_bytes[new_bytes.len() - CHECKSUM_LEN..]);
        assert_eq!(Cert::decode(&mixed_b), Err(CertError::BadChecksum));

        // Structural checks still fire even if an attacker re-signs the checksum.
        let mut wave = good.clone();
        wave[HEADER_LEN + 32] = 2;
        resign(&mut wave);
        assert_eq!(
            Cert::decode(&wave),
            Err(CertError::BadWave32 { entry: 0, value: 2 })
        );
        let mut flags = good.clone();
        flags[HEADER_LEN + ENTRY_LEN + 33] = 0b0100_0000;
        resign(&mut flags);
        assert_eq!(
            Cert::decode(&flags),
            Err(CertError::UnknownFlags {
                entry: 1,
                value: 0b0100_0000
            })
        );
        let mut dup = cert(2);
        dup.entries[1] = dup.entries[0];
        dup.entries[1].translated_blake3 = [9; 32];
        assert_eq!(
            Cert::decode(&dup.encode()),
            Err(CertError::Duplicate { entry: 1 })
        );
        let mut same = cert(1);
        same.new_build = same.old_build;
        assert_eq!(Cert::decode(&same.encode()), Err(CertError::SameBuild));
        for n in 0..=255u8 {
            let mut fuzz = good.clone();
            let at = (n as usize * 37) % fuzz.len();
            fuzz[at] ^= n.max(1);
            assert!(Cert::decode(&fuzz).is_err());
        }
    }

    #[test]
    fn arms_only_for_its_build_and_host_and_finds_by_lookup() {
        let c = cert(4);
        assert!(c.clone().arm(&[0xa0; 32], &[0xc0; 32]).is_none());
        assert!(c.clone().arm(&[0xb0; 32], &[0xc1; 32]).is_none());
        let armed = c.clone().arm(&[0xb0; 32], &[0xc0; 32]).unwrap();
        assert_eq!(armed.len(), 4);
        assert_eq!(armed.old_build, [0xa0; 32]);
        for e in &c.entries {
            assert_eq!(armed.find(&e.lookup()), Some(e));
            let mut other = e.lookup();
            other.rules_new[0] ^= 1;
            assert_eq!(armed.find(&other), None);
        }
        assert!(c.entries[1].certifies(&[1]));
        assert!(!c.entries[1].certifies(&[2]));
    }

    #[test]
    fn reads_from_disk_and_refuses_an_oversized_file() {
        let dir = std::env::temp_dir().join(format!("larp-cert-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("translations.viccert");
        std::fs::write(&path, cert(2).encode()).unwrap();
        assert_eq!(Cert::read(&path).unwrap(), cert(2));
        assert!(matches!(
            Cert::read(&dir.join("missing.viccert")),
            Err(CertError::Io(_))
        ));
        let big = std::fs::File::create(dir.join("big.viccert")).unwrap();
        big.set_len((HEADER_LEN + MAX_ENTRIES as usize * ENTRY_LEN + CHECKSUM_LEN + 1) as u64)
            .unwrap();
        assert!(matches!(
            Cert::read(&dir.join("big.viccert")),
            Err(CertError::Length { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_round_trip_and_deterministic_cert_generation() {
        let mut old_entries = Vec::new();
        let mut new_entries = Vec::new();
        for i in 0u8..20 {
            let container = *blake3::hash(&[b'c', i]).as_bytes();
            let rules_old = *blake3::hash(&[b'r', 0, i]).as_bytes();
            let rules_new = *blake3::hash(&[b'r', 1, i]).as_bytes();
            let old_payload = *blake3::hash(&[b'p', i]).as_bytes();
            // Simulate 6 changed shaders out of 20.
            let new_payload = if i < 6 {
                *blake3::hash(&[b'q', i]).as_bytes()
            } else {
                old_payload
            };
            old_entries.push(CertManifestEntry {
                container_blake3: container,
                wave32: 1,
                flags: if i == 19 { FLAG_QUAD_MASK } else { 0 },
                rules: rules_old,
                translated_blake3: old_payload,
            });
            new_entries.push(CertManifestEntry {
                container_blake3: container,
                wave32: 1,
                flags: if i == 19 { FLAG_QUAD_MASK } else { 0 },
                rules: rules_new,
                translated_blake3: new_payload,
            });
        }
        let mut new_reversed = new_entries.clone();
        new_reversed.reverse();

        let old_m = CertManifest {
            build: [0x11; 32],
            host_profile_digest: [0x33; 32],
            entries: old_entries,
        };
        let new_m = CertManifest {
            build: [0x22; 32],
            host_profile_digest: [0x33; 32],
            entries: new_entries,
        };
        let new_m_rev = CertManifest {
            build: [0x22; 32],
            host_profile_digest: [0x33; 32],
            entries: new_reversed,
        };

        let encoded = old_m.encode();
        let decoded = CertManifest::decode(&encoded).unwrap();
        assert_eq!(decoded.encode(), encoded);

        let (cert_a, stats_a) = Cert::from_manifests(&old_m, &new_m).unwrap();
        let (cert_b, stats_b) = Cert::from_manifests(&old_m, &new_m_rev).unwrap();
        assert_eq!(cert_a.encode(), cert_b.encode(), "cert output must be deterministic");
        assert_eq!(stats_a, stats_b);
        assert_eq!(stats_a.certified, 14);
        assert_eq!(stats_a.changed, 6);
        assert_eq!(stats_a.only_old, 0);
        assert_eq!(stats_a.only_new, 0);

        let round = Cert::decode(&cert_a.encode()).unwrap();
        assert_eq!(round, cert_a);
        let armed = round.arm(&[0x22; 32], &[0x33; 32]).unwrap();
        assert_eq!(armed.len(), 14);

        let mut bad_profile = new_m.clone();
        bad_profile.host_profile_digest = [0x44; 32];
        assert_eq!(
            Cert::from_manifests(&old_m, &bad_profile),
            Err(CertError::HostProfileMismatch)
        );
        let mut same_build = new_m.clone();
        same_build.build = old_m.build;
        assert_eq!(
            Cert::from_manifests(&old_m, &same_build),
            Err(CertError::SameBuild)
        );
    }

    #[test]
    fn verified_payload_dirs_rejects_mislabeled_missing_or_tampered_exports() {
        let root = std::env::temp_dir().join(format!("larp-cert-dirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let old_dir = root.join("old");
        let new_dir = root.join("new");
        let stale_copy = root.join("stale-copy-of-old");
        std::fs::create_dir_all(&old_dir).unwrap();
        std::fs::create_dir_all(&new_dir).unwrap();
        std::fs::create_dir_all(&stale_copy).unwrap();

        let h0 = *blake3::hash(b"unchanged-base").as_bytes();
        let h1 = *blake3::hash(b"changed-base").as_bytes();
        let h2 = *blake3::hash(b"unchanged-quad").as_bytes();
        let r_old = [0xaa; 32];
        let r_new = [0xbb; 32];

        let write_payload = |dir: &Path, h: [u8; 32], wave32: u8, flags: u8, rules: [u8; 32], bytes: &[u8]| {
            std::fs::write(
                dir.join(format!("{}.{}.{:02x}.{}.vsh4", encode_hex(&h), wave32, flags, encode_hex(&rules))),
                bytes,
            )
            .unwrap();
            CertManifestEntry {
                container_blake3: h,
                wave32,
                flags,
                rules,
                translated_blake3: *blake3::hash(bytes).as_bytes(),
            }
        };

        let old_entries = vec![
            write_payload(&old_dir, h0, 1, 0, r_old, b"same-vsh4-bytes"),
            write_payload(&old_dir, h1, 1, 0, [0; 32], b"old-dxil"),
            write_payload(&old_dir, h2, 1, FLAG_QUAD_MASK, [0; 32], b"same-quad"),
        ];
        let new_entries = vec![
            write_payload(&new_dir, h0, 1, 0, r_new, b"same-vsh4-bytes"),
            write_payload(&new_dir, h1, 1, 0, [0; 32], b"new-dxil"),
            write_payload(&new_dir, h2, 1, FLAG_QUAD_MASK, [0; 32], b"same-quad"),
        ];

        // 1. Without build-generated `manifest.vicman` provenance, directory emit MUST fail closed!
        assert!(matches!(
            Cert::from_verified_payload_dirs(&old_dir, &new_dir, Some([1; 32]), Some([2; 32]), Some([3; 32])),
            Err(CertError::MissingProvenance(_))
        ));

        let old_m = CertManifest {
            build: [1; 32],
            host_profile_digest: [3; 32],
            entries: old_entries.clone(),
        };
        let new_m = CertManifest {
            build: [2; 32],
            host_profile_digest: [3; 32],
            entries: new_entries,
        };
        old_m.write_atomic(&old_dir.join(PROVENANCE_FILE)).unwrap();
        new_m.write_atomic(&new_dir.join(PROVENANCE_FILE)).unwrap();

        // 2. Stale copy of `old_dir` supplied as `new_dir` (even with CLI claiming new_build=[2;32])
        //    MUST fail closed before writing a certificate!
        for entry in std::fs::read_dir(&old_dir).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), stale_copy.join(entry.file_name())).unwrap();
        }
        assert!(matches!(
            Cert::from_verified_payload_dirs(&old_dir, &stale_copy, Some([1; 32]), Some([2; 32]), Some([3; 32])),
            Err(CertError::ProvenanceMismatch(_))
        ));
        assert_eq!(
            Cert::from_verified_payload_dirs(&old_dir, &stale_copy, None, None, None),
            Err(CertError::SameBuild)
        );

        // 3. Valid provenance + matching payloads produces the exact expected VICCERT2 cert.
        let (cert, stats) = Cert::from_verified_payload_dirs(
            &old_dir,
            &new_dir,
            Some([1; 32]),
            Some([2; 32]),
            Some([3; 32]),
        )
        .unwrap();
        assert_eq!(stats.certified, 2);
        assert_eq!(stats.changed, 1);

        let out = root.join("translations.viccert");
        cert.write_atomic(&out).unwrap();
        let loaded = Cert::read(&out).unwrap();
        assert_eq!(loaded, cert);

        // 4. Tampering with one payload file after manifest generation MUST fail closed!
        std::fs::write(
            new_dir.join(format!("{}.1.00.{}.vsh4", encode_hex(&h0), encode_hex(&r_new))),
            b"tampered-bytes",
        )
        .unwrap();
        assert!(matches!(
            Cert::from_verified_payload_dirs(&old_dir, &new_dir, None, None, None),
            Err(CertError::ProvenanceMismatch(_))
        ));

        let _ = std::fs::remove_dir_all(&root);
    }
}
