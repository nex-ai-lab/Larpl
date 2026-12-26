//! `NVTXP001` packs (`LARP_TTPF_PACKS`): untiled, GDeflate units of a `.ttpf` archive's
//! textures, written by DirectStorage straight into a mip change's texture. Anything the
//! pack cannot serve exactly stays on the stock read and detile.
use std::collections::HashMap;
use std::ffi::OsStr;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use larp_formats::texpack::{self, Header, Level, Pack, Unit};
use larp_formats::texture::Dimension;
use larp_formats::ttpf::{self, Block, Record};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, ID3D12Device,
};

use crate::mips::{Hold, TxpTarget};
use crate::pc_dstorage::{self as pc, PackFile};
use crate::texevents::Hosted;

pub const PACKS: &str = "LARP_TTPF_PACKS";
pub const CHECK: &str = "LARP_TTPF_PACKS_CHECK";
pub const SEAL: &str = "LARP_TTPF_PACKS_SEAL";
const INDEX_MOST: usize = 256 << 20;
const SEAL_CHUNK: usize = 4 << 20;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static GPU_BYTES: AtomicU64 = AtomicU64::new(0);
static CPU_READ_HITS: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static MISMATCHES: AtomicU64 = AtomicU64::new(0);
static SEEN: AtomicU64 = AtomicU64::new(0);
static PENDING: AtomicU64 = AtomicU64::new(0);

fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os(PACKS).filter(|v| !v.is_empty()).map(PathBuf::from))
        .as_deref()
}

pub fn wanted() -> bool {
    dir().is_some()
}

pub fn active() -> bool {
    ACTIVE.load(Relaxed)
}

fn every(value: Option<&OsStr>) -> u64 {
    value
        .and_then(OsStr::to_str)
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

fn check_every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| every(std::env::var_os(CHECK).as_deref()))
}

pub(crate) fn checking() -> bool {
    check_every() != 0
}

fn preflight(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("preflight"))
}

/// `LARP_TTPF_PACKS_SEAL=preflight`: the packs were checked offline, so a binding
/// skips the runtime BLAKE3 seal pass and serves from its first read.
pub(crate) fn preflighted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| preflight(std::env::var_os(SEAL).as_deref()))
}

fn due() -> bool {
    let n = check_every();
    n != 0 && SEEN.fetch_add(1, Relaxed) % n == 0
}

pub(crate) fn start(device: &ID3D12Device, queue: bool) {
    static START: std::sync::Once = std::sync::Once::new();
    let Some(dir) = dir() else { return };
    START.call_once(|| {
        let on = if !queue {
            tracing::warn!("ttpf_packs: no DirectStorage GPU queue with GDeflate, packs stay off");
            false
        } else if let Some(why) = footprint_disagreement(device) {
            tracing::warn!(%why, "ttpf_packs: GetCopyableFootprints disagrees with the packs' places, packs stay off");
            false
        } else {
            true
        };
        if on {
            tracing::info!(dir = %dir.display(), "ttpf_packs: active");
        }
        ACTIVE.store(on, Relaxed);
    });
}

pub(crate) fn summary() {
    if !wanted() {
        return;
    }
    tracing::info!(
        "ttpf_packs: ttpf_pack_hits={} ttpf_pack_misses={} ttpf_pack_pending={} ttpf_pack_gpu_bytes={} ttpf_pack_cpu_read_hits={} ttpf_pack_errors={} ttpf_pack_checked={} ttpf_pack_mismatches={} seal_preflighted={}",
        HITS.load(Relaxed),
        MISSES.load(Relaxed),
        PENDING.load(Relaxed),
        GPU_BYTES.load(Relaxed),
        CPU_READ_HITS.load(Relaxed),
        ERRORS.load(Relaxed),
        CHECKED.load(Relaxed),
        MISMATCHES.load(Relaxed),
        preflighted(),
    );
}

const SAMPLES: [[u32; 7]; 9] = [
    [256, 256, 1, 1, 71, 3, 6],
    [64, 64, 1, 1, 80, 3, 4],
    [128, 128, 4, 1, 98, 3, 5],
    [32, 32, 1, 1, 28, 2, 4],
    [64, 64, 6, 2, 98, 3, 4],
    [32, 32, 8, 3, 28, 2, 4],
    [1, 1, 1, 1, 28, 1, 0],
    [2, 2, 1, 1, 28, 2, 0],
    [4, 4, 1, 1, 71, 1, 2],
];

fn sample([width, height, depth, dimension, format, own, tail]: [u32; 7]) -> Record {
    Record {
        words: [
            (width - 1) | (height - 1) << 14 | tail << 28,
            own | format << 3 | (depth - 1) << 10 | dimension << 21,
            0,
            0,
        ],
    }
}

fn title_desc(record: &Record) -> [u32; 14] {
    let dimension = match record.dimension() {
        Dimension::Tex1d => 2,
        Dimension::Tex2d => 3,
        Dimension::Tex3d => 4,
    };
    [
        dimension,
        0,
        0,
        0,
        record.width(),
        0,
        record.height(),
        record.depth() | record.mips() << 16,
        record.format(),
        1,
        0,
        0x100 | record.desc().swizzle.0,
        0,
        0,
    ]
}

fn footprint_disagreement(device: &ID3D12Device) -> Option<String> {
    SAMPLES.iter().find_map(|&s| {
        let record = sample(s);
        let key = crate::resource::placed_desc_from(&title_desc(&record), 0, record.mips());
        let Some(desc) = crate::resource::placed_host_desc(&key) else {
            return Some(format!("{s:?}: no host description"));
        };
        let mips = record.mips();
        (0..record.entries()).find_map(|entry| {
            let levels = record.levels_of(entry);
            (0..record.slices()).find_map(|slice| {
                agrees(device, &desc, levels.start + slice * mips, &record, levels.clone())
                    .err()
                    .map(|why| format!("{s:?} entry {entry} slice {slice}: {why}"))
            })
        })
    })
}

fn agrees(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    first: u32,
    record: &Record,
    levels: Range<u32>,
) -> Result<u64, String> {
    let (places, size) = texpack::places(record, levels).ok_or("no places")?;
    let n = places.len();
    let mut parts = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut row_bytes = vec![0u64; n];
    let mut total = 0u64;
    unsafe {
        device.GetCopyableFootprints(
            desc,
            first,
            n as u32,
            0,
            Some(parts.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            Some(row_bytes.as_mut_ptr()),
            Some(&mut total),
        );
    }
    for (i, p) in places.iter().enumerate() {
        let f = &parts[i];
        let theirs = (f.Offset, f.Footprint.RowPitch, rows[i], row_bytes[i], f.Footprint.Depth);
        let ours = (p.offset, p.row_pitch, p.rows, u64::from(p.row_bytes), p.depth);
        if theirs != ours {
            return Err(format!("level {i}: footprint {theirs:?}, places {ours:?}"));
        }
    }
    if total != size {
        return Err(format!("{total} bytes, places {size}"));
    }
    Ok(size)
}

fn components(path: &Path) -> Vec<String> {
    path.with_extension("")
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(part) => Some(part.to_string_lossy().to_lowercase()),
            _ => None,
        })
        .collect()
}

type Catalog = Vec<(Vec<String>, PathBuf)>;

fn walk(dir: &Path, root: &Path, out: &mut Catalog) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            walk(&path, root, out);
        } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("txp"))
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push((components(rel), path.clone()));
        }
    }
}

fn catalog(dir: &Path) -> Arc<Catalog> {
    static CATALOGS: Mutex<Option<HashMap<PathBuf, Arc<Catalog>>>> = Mutex::new(None);
    let mut catalogs = CATALOGS.lock().unwrap_or_else(|e| e.into_inner());
    catalogs
        .get_or_insert_default()
        .entry(dir.to_owned())
        .or_insert_with(|| {
            let mut found = Vec::new();
            walk(dir, dir, &mut found);
            tracing::info!(packs = found.len(), dir = %dir.display(), "ttpf_packs: catalog");
            Arc::new(found)
        })
        .clone()
}

fn find(dir: &Path, archive: &Path) -> Option<PathBuf> {
    let want = components(archive);
    catalog(dir)
        .iter()
        .filter(|(key, _)| !key.is_empty() && want.ends_with(key))
        .max_by_key(|(key, _)| key.len())
        .map(|(_, path)| path.clone())
}

fn parse(path: &Path, len: u64, time: u64) -> Result<(Pack, Vec<u8>), String> {
    let (head, index) = pc::read_unbuffered(path, texpack::HEADER, |head, file_len| {
        let header = Header::decode(head).map_err(|e| e.0)?;
        if header.file_len != file_len {
            return Err("the pack's length is not its header's");
        }
        let n = header.index_len();
        if n > INDEX_MOST {
            return Err("an index too large");
        }
        Ok((header.payload_end, n))
    })?;
    let header = Header::decode(&head).map_err(|e| e.0)?;
    let pack = Pack::decode(&header, &index).map_err(|e| e.0)?;
    if (pack.source.len, pack.source.time) != (len, time) {
        return Err("made from another copy of the archive (length or write time)".into());
    }
    Ok((pack, head))
}

fn sealed(path: &Path, head: &[u8]) -> Result<(), &'static str> {
    let header = Header::decode(head).map_err(|e| e.0)?;
    let mut digest = blake3::Hasher::new();
    let mut same = true;
    pc::stream_unbuffered(path, header.file_len, SEAL_CHUNK, |at, bytes| {
        let skip = (texpack::HEADER as u64).saturating_sub(at).min(bytes.len() as u64) as usize;
        if skip > 0 {
            same &= bytes[..skip] == head[at as usize..at as usize + skip];
        }
        digest.update(&bytes[skip..]);
    })?;
    if !same {
        return Err("the pack's header changed after it was read");
    }
    digest.update(&head[..texpack::SEALED]);
    if *digest.finalize().as_bytes() != header.seal {
        return Err("the pack's bytes are not the ones its BLAKE3 seal covers");
    }
    Ok(())
}

pub struct Binding {
    pack: Pack,
    path: PathBuf,
    head: Vec<u8>,
    file: OnceLock<Option<PackFile>>,
    blocks: OnceLock<Option<Vec<Block>>>,
}

pub fn bind(archive_path: &Path, archive: &pc::Archive) -> Option<Arc<Binding>> {
    if !active() {
        return None;
    }
    bind_in(dir()?, archive_path, archive.size, archive.last_write_time)
}

fn bind_in(dir: &Path, archive_path: &Path, len: u64, time: u64) -> Option<Arc<Binding>> {
    type Bound = HashMap<(PathBuf, u64, u64), Option<Arc<Binding>>>;
    static BOUND: Mutex<Option<Bound>> = Mutex::new(None);
    if !archive_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ttpf"))
    {
        return None;
    }
    let key = (archive_path.to_owned(), len, time);
    if let Some(bound) = BOUND
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .get(&key)
    {
        return bound.clone();
    }
    let bound = find(dir, archive_path).and_then(|path| match parse(&path, len, time) {
        Ok((pack, head)) => {
            let binding = Arc::new(Binding { pack, path, head, file: OnceLock::new(), blocks: OnceLock::new() });
            if preflighted() {
                binding.open(false);
            } else {
                verify_later(binding.clone());
            }
            Some(binding)
        }
        Err(why) => {
            ERRORS.fetch_add(1, Relaxed);
            tracing::warn!(pack = %path.display(), %why, "ttpf_packs: pack refused, its archive stays on the stock path");
            None
        }
    });
    BOUND
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .insert(key, bound.clone());
    bound
}

fn verify_later(binding: Arc<Binding>) {
    type Seals = Option<std::sync::mpsc::Sender<Arc<Binding>>>;
    static SEALS: OnceLock<Seals> = OnceLock::new();
    let seals = SEALS.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Arc<Binding>>();
        std::thread::Builder::new()
            .name("ttpf seal".into())
            .spawn(move || {
                for binding in rx {
                    binding.open(true);
                }
            })
            .ok()
            .map(|_| tx)
    });
    let unsent = match seals {
        Some(tx) => tx.send(binding).err().map(|e| e.0),
        None => Some(binding),
    };
    if let Some(binding) = unsent {
        binding.refuse("no thread to check the pack's seal");
    }
}

impl Binding {
    fn ready(&self) -> Option<&PackFile> {
        self.file.get()?.as_ref()
    }

    fn open(&self, verify: bool) {
        let opened = if verify { sealed(&self.path, &self.head) } else { Ok(()) }
            .map_err(String::from)
            .and_then(|()| {
                pc::open_pack_file(&self.path).map_err(|hr| format!("DirectStorage cannot open it ({hr:#010x})"))
            });
        match opened {
            Ok(file) => {
                let _ = self.file.set(Some(file));
            }
            Err(why) => self.refuse(&why),
        }
    }

    fn refuse(&self, why: &str) {
        if self.file.set(None).is_ok() {
            ERRORS.fetch_add(1, Relaxed);
            tracing::warn!(pack = %self.path.display(), %why, "ttpf_packs: pack refused, its archive stays on the stock path");
        }
    }

    fn blocks(&self, archive: &pc::Archive) -> Option<&[Block]> {
        self.blocks
            .get_or_init(|| {
                let mut digest = blake3::Hasher::new();
                let read = ttpf::Archive::read(archive.size, |at, bytes| {
                    if !archive.read_into(at, bytes) {
                        return Err(std::io::Error::other("a DirectStorage read failed"));
                    }
                    digest.update(&at.to_le_bytes());
                    digest.update(bytes);
                    Ok(())
                });
                let why = match read {
                    Err(e) => e.to_string(),
                    Ok(_) if *digest.finalize().as_bytes() != self.pack.source.table => {
                        "the archive's table is not the one the pack was made from".into()
                    }
                    Ok(a) if self
                        .pack
                        .textures
                        .iter()
                        .any(|t| a.records.get(t.index as usize) != Some(&t.record)) =>
                    {
                        "a texture's record differs from the archive's".into()
                    }
                    Ok(a) => return Some(a.blocks),
                };
                ERRORS.fetch_add(1, Relaxed);
                tracing::warn!(%why, "ttpf_packs: pack refused, its archive stays on the stock path");
                None
            })
            .as_deref()
    }
}

type Finish = Box<dyn FnOnce(bool) + Send>;

enum Phase {
    Stock,
    Pending { waiting: Vec<Finish>, spoiled: bool },
    Done(bool),
}

impl Phase {
    fn pending() -> Self {
        Phase::Pending { waiting: Vec::new(), spoiled: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity {
    binding: usize,
    texture: u64,
    offset: u64,
}

impl Identity {
    fn covers(&self, position: u64, from: u64) -> bool {
        position.checked_sub(self.texture) == self.offset.checked_add(from)
    }
}

fn whole_block(blocks: &[Block], offset: u64, size: u32) -> Option<&Block> {
    blocks
        .get(blocks.partition_point(|b| b.at < offset))
        .filter(|b| b.at == offset && b.size == size)
}

pub struct Claim {
    phase: Mutex<Phase>,
    audit: Option<Arc<Audit>>,
    identity: Option<Identity>,
}

impl Claim {
    fn new(phase: Phase, audit: Option<Arc<Audit>>, identity: Option<Identity>) -> Arc<Self> {
        Arc::new(Self { phase: Mutex::new(phase), audit, identity })
    }

    fn lock(&self) -> MutexGuard<'_, Phase> {
        self.phase.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn serving(&self) -> bool {
        matches!(*self.lock(), Phase::Pending { .. } | Phase::Done(true))
    }

    /// Runs `finish` with the pack's outcome for the claimed buffer, now if it is known.
    pub fn attach(&self, finish: Box<dyn FnOnce(bool) + Send>) {
        let mut phase = self.lock();
        if let Phase::Pending { waiting, .. } = &mut *phase {
            waiting.push(finish);
            return;
        }
        let ok = matches!(*phase, Phase::Done(true));
        drop(phase);
        finish(ok);
    }

    fn finish(&self, publish: impl FnOnce() -> bool) -> bool {
        let mut phase = self.lock();
        let ok = matches!(*phase, Phase::Pending { spoiled: false, .. }) && publish();
        let Phase::Pending { waiting, .. } = std::mem::replace(&mut *phase, Phase::Done(ok)) else {
            unreachable!("a claim finishes once, from pending");
        };
        drop(phase);
        for finish in waiting {
            finish(ok);
        }
        ok
    }

    fn spoil(&self) -> bool {
        match &mut *self.lock() {
            Phase::Pending { spoiled, .. } => {
                *spoiled = true;
                true
            }
            _ => false,
        }
    }

    fn follows(&self, binding: &Arc<Binding>, archive: &pc::Archive, hold: &Hold, offset: u64, size: u32) -> bool {
        let Some(identity) = self.identity else { return false };
        Arc::as_ptr(binding) as usize == identity.binding
            && binding
                .blocks(archive)
                .and_then(|blocks| whole_block(blocks, offset, size))
                .is_some_and(|block| identity.covers(block.position, hold.from() as u64))
    }

    fn admits(&self, source: Option<(&Arc<Binding>, &pc::Archive)>, hold: &Hold, offset: u64, size: u32) -> bool {
        if !self.serving() {
            return false;
        }
        source.is_some_and(|(binding, archive)| self.follows(binding, archive, hold, offset, size)) || self.spoil()
    }
}

struct CpuRead {
    units: Vec<Unit>,
    level: Level,
}

struct Plan {
    identity: Identity,
    target: TxpTarget,
    fresh: Arc<Hosted>,
    ranges: Vec<(pc::Unit, u32, u32)>,
    cpu: Option<CpuRead>,
    bytes: u64,
}

enum Decision {
    Serve(Plan),
    Audit(Arc<Audit>),
}

/// Claims the buffer of a whole-block read at archive `offset` of the archive `source`
/// names for the pack, or leaves it to the stock read (`None`). A later read into a
/// claimed buffer joins the claim only as one of its blocks, where the buffer holds it;
/// any other read spoils a claim still in flight, so the whole buffer goes stock.
pub fn route(
    source: Option<(&Arc<Binding>, &pc::Archive)>,
    hold: &Hold,
    offset: u64,
    size: u32,
) -> Option<Arc<Claim>> {
    if !active() {
        return None;
    }
    if let Some(claim) = hold.txp().get() {
        return claim.admits(source, hold, offset, size).then(|| claim.clone());
    }
    let (binding, archive) = source?;
    let mut plan = None;
    let claim = hold
        .txp()
        .get_or_init(|| {
            let Some(ready) = binding.file.get() else {
                PENDING.fetch_add(1, Relaxed);
                return Claim::new(Phase::Stock, None, None);
            };
            let decided = match ready {
                Some(file) => decide(binding, file, archive, hold, offset, size),
                None => Err("the pack was refused"),
            };
            match decided {
                Ok(Decision::Serve(p)) => {
                    let identity = p.identity;
                    plan = Some(p);
                    Claim::new(Phase::pending(), None, Some(identity))
                }
                Ok(Decision::Audit(audit)) => Claim::new(Phase::Stock, Some(audit), None),
                Err(why) => {
                    MISSES.fetch_add(1, Relaxed);
                    tracing::trace!(why, offset, "ttpf_packs: stock read");
                    Claim::new(Phase::Stock, None, None)
                }
            }
        })
        .clone();
    if let Some(plan) = plan {
        launch(binding.clone(), plan, claim.clone());
        return Some(claim);
    }
    claim.admits(source, hold, offset, size).then_some(claim)
}

fn covering(units: &[Unit], new: (u32, u32), slices: u32) -> Result<Vec<Unit>, &'static str> {
    let mut out = Vec::new();
    for slice in 0..slices {
        let mut mine: Vec<&Unit> = units.iter().filter(|u| u32::from(u.slice) == slice).collect();
        mine.sort_by_key(|u| u.first);
        let mut next = new.0;
        for u in mine {
            let (a, z) = (u32::from(u.first), u32::from(u.first) + u32::from(u.levels));
            if z <= new.0 || a >= new.1 {
                continue;
            }
            if a != next || z > new.1 {
                return Err("the units do not tile the levels the change brings");
            }
            next = z;
            out.push(*u);
        }
        if next != new.1 {
            return Err("the units do not cover the levels the change brings");
        }
    }
    Ok(out)
}

fn pc_unit(u: &Unit) -> pc::Unit {
    pc::Unit { at: u.at, stored: u.stored, size: u.size }
}

fn decide(
    binding: &Arc<Binding>,
    file: &PackFile,
    archive: &pc::Archive,
    hold: &Hold,
    offset: u64,
    size: u32,
) -> Result<Decision, &'static str> {
    let blocks = binding.blocks(archive).ok_or("the archive is not the pack's")?;
    let block = whole_block(blocks, offset, size).ok_or("not a whole block")?;
    let texture = binding
        .pack
        .texture_at(block.position)
        .ok_or("no packed texture there")?;
    let record = texture.record;
    let target = crate::mips::txp_target(hold).ok_or("the buffer is not the pack's to fill")?;
    let identity = Identity {
        binding: Arc::as_ptr(binding) as usize,
        texture: record.position(),
        offset: target.offset,
    };
    if !identity.covers(block.position, hold.from() as u64) {
        return Err("the block is not where the buffer holds it");
    }
    if record.layout(0).as_ref() != Some(target.layout()) || record.slices() != target.slices {
        return Err("the title's description is not the record's");
    }
    let units = covering(binding.pack.units_of(texture), target.new, target.slices)?;
    if units.iter().any(|u| !pc_unit(u).fits()) {
        return Err("a unit larger than the staging buffer");
    }
    if due() {
        let audit = Arc::new(Audit { record, units, sides: Mutex::new((None, None)) });
        let expect = audit.clone();
        let pieces: Vec<_> = audit.units.iter().map(pc_unit).collect();
        pc::unpack_units(file, &pieces, move |bytes| expect.expect(bytes));
        return Ok(Decision::Audit(audit));
    }
    let cpu = if target.cpu_read && target.new.0 == 0 {
        if record.dimension() == Dimension::Tex3d {
            return Err("a CPU read of a volume");
        }
        let (row_bytes, rows) = target.cpu_rows().ok_or("no level 0")?;
        let level = texpack::places(&record, 0..1).ok_or("no places")?.0[0];
        if (level.row_bytes, level.rows) != (row_bytes, rows) {
            return Err("level 0's rows are not the CPU image's");
        }
        let units: Vec<Unit> = units.iter().filter(|u| u.first == 0).copied().collect();
        if units.len() as u32 != target.slices {
            return Err("level 0 is not in a unit per slice");
        }
        Some(CpuRead { units, level })
    } else {
        None
    };
    let fresh = target.fresh().ok_or("no texture for the change")?;
    let device = &crate::host::host_if_initialized().ok_or("no device")?.device;
    let mut ranges = Vec::with_capacity(units.len());
    let mut bytes = 0;
    for u in &units {
        let (first, count, slice) = (u32::from(u.first), u32::from(u.levels), u32::from(u.slice));
        let sub = target.subresource(&fresh, first, slice).ok_or("a level the texture does not hold")?;
        if (1..count).any(|k| target.subresource(&fresh, first + k, slice) != Some(sub + k)) {
            return Err("a unit's levels are not consecutive subresources");
        }
        let fits = agrees(device, fresh.desc(), sub, &record, first..first + count);
        if fits != Ok(u64::from(u.size)) {
            return Err("a unit's places are not the texture's footprints");
        }
        ranges.push((pc_unit(u), sub, count));
        bytes += u64::from(u.size);
    }
    Ok(Decision::Serve(Plan { identity, target, fresh, ranges, cpu, bytes }))
}

fn rows_of(bytes: &[u8], level: &Level) -> Option<Vec<u8>> {
    let (rows, pitch, width) = (
        level.rows as usize * level.depth as usize,
        level.row_pitch as usize,
        level.row_bytes as usize,
    );
    let mut out = Vec::with_capacity(rows * width);
    for row in 0..rows {
        let at = level.offset as usize + row * pitch;
        out.extend_from_slice(bytes.get(at..at + width)?);
    }
    Some(out)
}

fn cpu_slices(cpu: &CpuRead, bytes: Vec<Vec<u8>>) -> Option<Vec<(u32, Vec<u8>)>> {
    cpu.units
        .iter()
        .zip(bytes)
        .map(|(u, b)| {
            (texpack::crc32(&b) == u.crc).then_some(())?;
            Some((u32::from(u.slice), rows_of(&b, &cpu.level)?))
        })
        .collect()
}

fn launch(binding: Arc<Binding>, mut plan: Plan, claim: Arc<Claim>) {
    let Some(cpu) = plan.cpu.take() else {
        return write(binding, plan, Vec::new(), claim);
    };
    let reader = binding.clone();
    let Some(file) = reader.ready() else {
        claim.finish(|| false);
        return;
    };
    let units: Vec<_> = cpu.units.iter().map(pc_unit).collect();
    pc::unpack_units(file, &units, move |bytes| {
        match bytes.and_then(|b| cpu_slices(&cpu, b)) {
            Some(slices) => write(binding, plan, slices, claim),
            None => {
                ERRORS.fetch_add(1, Relaxed);
                tracing::warn!("ttpf_packs: level 0 of a CPU-read texture did not unpack, stock read");
                claim.finish(|| false);
            }
        }
    });
}

fn write(binding: Arc<Binding>, plan: Plan, cpu: Vec<(u32, Vec<u8>)>, claim: Arc<Claim>) {
    let Plan { target, fresh, ranges, bytes, .. } = plan;
    let (Some(file), Some(resource)) = (binding.ready(), fresh.made()) else {
        MISSES.fetch_add(1, Relaxed);
        claim.finish(|| false);
        return;
    };
    let cpu_read = !cpu.is_empty();
    let into = fresh.clone();
    let done = move |ok: bool| {
        if !ok {
            ERRORS.fetch_add(1, Relaxed);
            tracing::warn!("ttpf_packs: a GDeflate request failed, stock read");
        }
        let mut spoiled = ok;
        claim.finish(|| {
            spoiled = false;
            let hit = ok && target.publish(&into, cpu);
            if hit {
                HITS.fetch_add(1, Relaxed);
                GPU_BYTES.fetch_add(bytes, Relaxed);
                if cpu_read {
                    CPU_READ_HITS.fetch_add(1, Relaxed);
                }
            } else if ok {
                MISSES.fetch_add(1, Relaxed);
            }
            hit
        });
        if spoiled {
            MISSES.fetch_add(1, Relaxed);
        }
    };
    unsafe { pc::submit_ranges(file, resource, &ranges, done) };
}

type Pieces = Vec<((u32, u32), Option<Vec<u8>>)>;

pub(crate) struct Audit {
    record: Record,
    units: Vec<Unit>,
    sides: Mutex<(Option<Option<Vec<Vec<u8>>>>, Option<Pieces>)>,
}

impl Audit {
    fn level(&self, level: u32, slice: u32) -> Option<(usize, Level)> {
        let i = self.units.iter().position(|u| {
            u32::from(u.slice) == slice
                && (u32::from(u.first)..u32::from(u.first) + u32::from(u.levels)).contains(&level)
        })?;
        let u = &self.units[i];
        let (places, _) = texpack::places(&self.record, u32::from(u.first)..u32::from(u.first) + u32::from(u.levels))?;
        Some((i, places[(level - u32::from(u.first)) as usize]))
    }

    fn expect(&self, units: Option<Vec<Vec<u8>>>) {
        let mut sides = self.sides.lock().unwrap_or_else(|e| e.into_inner());
        sides.0 = Some(units);
        self.settle(sides);
    }

    fn stock(&self, pieces: Pieces) {
        let mut sides = self.sides.lock().unwrap_or_else(|e| e.into_inner());
        sides.1 = Some(pieces);
        self.settle(sides);
    }

    fn settle(&self, mut sides: MutexGuard<'_, (Option<Option<Vec<Vec<u8>>>>, Option<Pieces>)>) {
        if sides.0.is_none() || sides.1.is_none() {
            return;
        }
        let (Some(units), Some(pieces)) = (sides.0.take(), sides.1.take()) else { return };
        drop(sides);
        CHECKED.fetch_add(1, Relaxed);
        if let Err(why) = self.compare(units, pieces) {
            MISMATCHES.fetch_add(1, Relaxed);
            tracing::warn!(%why, position = self.record.position(), "ttpf_packs: check mismatch between the pack and the stock detile");
        }
    }

    fn compare(&self, units: Option<Vec<Vec<u8>>>, pieces: Pieces) -> Result<(), String> {
        let units = units.ok_or("the pack's units did not unpack")?;
        if let Some(u) = self.units.iter().zip(&units).find(|(u, b)| texpack::crc32(b) != u.crc) {
            return Err(format!("unit at {} fails its CRC", u.0.at));
        }
        if pieces.is_empty() {
            return Err("the stock read detiled nothing".into());
        }
        for ((level, slice), stock) in pieces {
            let (i, at) = self.level(level, slice).ok_or(format!("no unit holds level {level} slice {slice}"))?;
            if stock.is_none() || stock != rows_of(&units[i], &at) {
                return Err(format!("level {level} slice {slice} differs"));
            }
        }
        Ok(())
    }
}

pub(crate) fn audit_stock(
    claim: &Claim,
    done: &[(u32, u32)],
    copies: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    base: *const u8,
) {
    let Some(audit) = &claim.audit else { return };
    let pieces = done
        .iter()
        .zip(copies)
        .map(|(&(level, slice), (_, f))| {
            let rows = audit.level(level, slice).and_then(|(_, at)| {
                let width = at.row_bytes as usize;
                let pitch = f.Footprint.RowPitch as usize;
                (width <= pitch).then(|| {
                    (0..at.rows as usize * at.depth as usize)
                        .flat_map(|row| {
                            let from = f.Offset as usize + row * pitch;
                            unsafe { std::slice::from_raw_parts(base.add(from), width) }.iter().copied()
                        })
                        .collect()
                })
            });
            ((level, slice), rows)
        })
        .collect();
    audit.stock(pieces);
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_formats::texpack::{Source, Texture};
    use std::os::windows::fs::OpenOptionsExt;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ttpf-packs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pack_of(record: Record, len: u64, time: u64) -> (Vec<u8>, Pack, Vec<Vec<u8>>) {
        let placed = record.parts().unwrap();
        let mut payload = Vec::new();
        let mut units = Vec::new();
        let mut unpacked = Vec::new();
        for (i, part) in placed.parts.iter().enumerate() {
            let size = texpack::places(&record, part.levels.clone()).unwrap().1 as u32;
            let bytes: Vec<u8> = (0..size).map(|b| (b as usize * 7 + i * 13) as u8).collect();
            let stored = vec![i as u8 + 1; 64 + i];
            units.push(Unit {
                at: (texpack::HEADER + payload.len()) as u64,
                stored: stored.len() as u32,
                size,
                crc: texpack::crc32(&bytes),
                slice: part.slice as u16,
                entry: part.entry as u8,
                first: part.levels.start as u8,
                levels: part.levels.len() as u8,
            });
            payload.extend(stored);
            unpacked.push(bytes);
        }
        let pack = Pack {
            level: 1,
            source: Source { len, time, table: [7; 32] },
            textures: vec![Texture { record, index: 0, first: 0, units: units.len() as u32 }],
            units,
        };
        let header = pack.header((texpack::HEADER + payload.len()) as u64, [0; 32]);
        let mut file = header.encode().to_vec();
        file.extend(payload);
        file.extend(pack.index());
        let seal = seal_of(&file);
        file[texpack::SEALED..texpack::HEADER].copy_from_slice(&seal);
        (file, pack, unpacked)
    }

    fn seal_of(file: &[u8]) -> [u8; 32] {
        *blake3::Hasher::new()
            .update(&file[texpack::HEADER..])
            .update(&file[..texpack::SEALED])
            .finalize()
            .as_bytes()
    }

    fn large_pack(file_len: usize) -> Vec<u8> {
        let (small, mut pack, _) = pack_of(rgba(), 5000, 77);
        let grow = file_len - small.len();
        let index_at = small.len() - pack.index().len();
        pack.units.last_mut().unwrap().stored += grow as u32;
        let mut file = pack.header((index_at + grow) as u64, [0; 32]).encode().to_vec();
        file.extend_from_slice(&small[texpack::HEADER..index_at]);
        file.extend((0..grow).map(|i| (i * 131 % 251) as u8));
        file.extend(pack.index());
        assert_eq!(file.len(), file_len);
        let seal = seal_of(&file);
        file[texpack::SEALED..texpack::HEADER].copy_from_slice(&seal);
        file
    }

    fn rgba() -> Record {
        sample([32, 32, 1, 1, 28, 2, 4])
    }

    #[test]
    fn a_pack_parses_only_for_the_archive_it_was_made_from() {
        let dir = scratch("parse");
        let (bytes, pack, _) = pack_of(rgba(), 5000, 77);
        let path = dir.join("a.txp");
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(parse(&path, 5000, 77), Ok((pack.clone(), bytes[..texpack::HEADER].to_vec())));
        assert!(parse(&path, 5001, 77).is_err());
        assert!(parse(&path, 5000, 78).is_err());
        assert!(parse(&dir.join("absent.txp"), 5000, 77).is_err());
        let mut magic = bytes.clone();
        magic[0] ^= 1;
        std::fs::write(&path, &magic).unwrap();
        assert!(parse(&path, 5000, 77).is_err());
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(parse(&path, 5000, 77).is_err());
        let mut row = bytes.clone();
        let units_at = bytes.len() - pack.units.len() * texpack::UNIT_ROW;
        row[units_at] ^= 1;
        std::fs::write(&path, &row).unwrap();
        assert!(parse(&path, 5000, 77).is_err());
    }

    #[test]
    fn binding_fails_closed_and_counts_only_broken_packs() {
        let dir = scratch("bind");
        std::fs::create_dir_all(dir.join("x64")).unwrap();
        let (mut bytes, _, _) = pack_of(rgba(), 5000, 77);
        bytes[8] ^= 1;
        std::fs::write(dir.join("x64").join("broken.txp"), &bytes).unwrap();
        let before = ERRORS.load(Relaxed);
        assert!(bind_in(&dir, Path::new(r"Z:\game\x64\absent.ttpf"), 5000, 77).is_none());
        assert!(bind_in(&dir, Path::new(r"Z:\game\x64\broken.rpf"), 5000, 77).is_none());
        assert_eq!(ERRORS.load(Relaxed), before);
        assert!(bind_in(&dir, Path::new(r"Z:\game\x64\broken.ttpf"), 5000, 77).is_none());
        assert_eq!(ERRORS.load(Relaxed), before + 1);
        assert!(bind_in(&dir, Path::new(r"Z:\game\x64\broken.ttpf"), 5000, 77).is_none());
        assert_eq!(ERRORS.load(Relaxed), before + 1);
    }

    #[test]
    fn the_longest_matching_relative_path_names_the_pack() {
        let dir = scratch("find");
        std::fs::create_dir_all(dir.join("x64").join("Levels")).unwrap();
        for rel in ["a.txp", "x64/levels/A.txp", "x64/b.TXP", "x64/c.bin"] {
            std::fs::write(dir.join(rel), b"").unwrap();
        }
        let found = |p: &str| find(&dir, Path::new(p)).map(|f| components(f.strip_prefix(&dir).unwrap()));
        assert_eq!(found(r"Z:\g\X64\LEVELS\a.ttpf"), Some(vec!["x64".into(), "levels".into(), "a".into()]));
        assert_eq!(found(r"Z:\g\other\a.ttpf"), Some(vec!["a".into()]));
        assert_eq!(found(r"Z:\g\x64\b.ttpf"), Some(vec!["x64".into(), "b".into()]));
        assert_eq!(found(r"Z:\g\x64\c.ttpf"), None);
    }

    #[test]
    fn metadata_reads_close_their_handle_before_directstorage_opens_the_pack() {
        let dir = scratch("bypass");
        let path = dir.join("a.txp");
        let bytes: Vec<u8> = (0..12_288u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let exclusive = || std::fs::OpenOptions::new().read(true).share_mode(0).open(&path);
        {
            let _held = std::fs::OpenOptions::new().read(true).share_mode(1).open(&path).unwrap();
            assert!(exclusive().is_err(), "an open handle must refuse an exclusive open");
        }
        let (head, tail) = pc::read_unbuffered(&path, 128, |head, len| {
            assert_eq!((head.len(), len), (128, 12_288));
            Ok((5000, 300))
        })
        .unwrap();
        assert_eq!((head.as_slice(), tail.as_slice()), (&bytes[..128], &bytes[5000..5300]));
        assert!(exclusive().is_ok(), "the metadata handle is still open");
        let (pack, _, _) = pack_of(rgba(), 5000, 77);
        std::fs::write(&path, pack).unwrap();
        assert!(parse(&path, 5000, 77).is_ok());
        assert!(exclusive().is_ok(), "parsing left the pack open");
    }

    #[test]
    fn the_seal_covers_payload_index_and_header_and_closes_its_handle() {
        let dir = scratch("seal");
        let path = dir.join("a.txp");
        let (bytes, pack, _) = pack_of(rgba(), 5000, 77);
        let head = bytes[..texpack::HEADER].to_vec();
        let exclusive = || std::fs::OpenOptions::new().read(true).share_mode(0).open(&path);
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(sealed(&path, &head), Ok(()));
        assert!(exclusive().is_ok(), "the seal pass left the pack open");
        let tail = pack.units.iter().max_by_key(|u| u.first).unwrap();
        let index = bytes.len() - 1;
        for at in [tail.at as usize, texpack::HEADER, index] {
            let mut rotted = bytes.clone();
            rotted[at] ^= 1;
            std::fs::write(&path, &rotted).unwrap();
            assert!(sealed(&path, &head).is_err(), "byte {at}");
            assert!(exclusive().is_ok(), "a failed seal pass left the pack open");
        }
        let mut header = bytes.clone();
        header[30] ^= 1;
        std::fs::write(&path, &header).unwrap();
        assert!(sealed(&path, &head).is_err(), "a header that changed after the read");
        assert!(sealed(&path, &header[..texpack::HEADER]).is_err(), "a header the seal does not cover");
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(sealed(&path, &head).is_err(), "a short pack");
        std::fs::write(&path, [&bytes[..], &[0]].concat()).unwrap();
        assert!(sealed(&path, &head).is_err(), "a long pack");
    }

    #[test]
    fn the_seal_reads_packs_past_its_first_chunk() {
        let dir = scratch("seal-large");
        let path = dir.join("a.txp");
        let chunk = SEAL_CHUNK;
        for len in [chunk + 64, chunk + texpack::HEADER, 2 * chunk + 4097] {
            let bytes = large_pack(len);
            let head = bytes[..texpack::HEADER].to_vec();
            std::fs::write(&path, &bytes).unwrap();
            assert_eq!(sealed(&path, &head), Ok(()), "{len}");
            for at in [chunk, chunk + 10, len - 1] {
                let mut rotted = bytes.clone();
                rotted[at] ^= 1;
                std::fs::write(&path, &rotted).unwrap();
                assert!(sealed(&path, &head).is_err(), "{len}: byte {at}");
            }
            let mut header = bytes.clone();
            header[30] ^= 1;
            std::fs::write(&path, &header).unwrap();
            assert!(sealed(&path, &head).is_err(), "{len}: a header that changed after the read");
        }
    }

    #[test]
    fn unbuffered_streaming_hands_over_the_whole_file_in_order() {
        let dir = scratch("stream");
        let path = dir.join("a.txp");
        for len in [1usize, 4096, 4097, 3 * 4096 + 100, 5 * 4096] {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 31 % 253) as u8).collect();
            std::fs::write(&path, &bytes).unwrap();
            let mut seen = Vec::new();
            pc::stream_unbuffered(&path, len as u64, 4096, |at, chunk| {
                assert_eq!(at as usize, seen.len());
                seen.extend_from_slice(chunk);
            })
            .unwrap();
            assert_eq!(seen, bytes, "{len}");
            assert!(pc::stream_unbuffered(&path, len as u64 + 1, 4096, |_, _| ()).is_err());
        }
    }

    #[test]
    fn pack_switches_stay_out_of_shader_and_pipeline_cache_keys() {
        let all = larp_shader_abi::switch_values(|_| Some("1".into()));
        assert!(!all.is_empty(), "with every variable set the key has switches");
        assert!(all.iter().all(|(name, _)| ![PACKS, CHECK, SEAL].contains(name)));
        let ours = larp_shader_abi::switch_values(|name| [PACKS, CHECK, SEAL].contains(&name).then(|| r"Z:\packs".into()));
        assert!(ours.is_empty());
        let flags = crate::perf_flags::snapshot();
        for name in [PACKS, CHECK, SEAL] {
            assert!(flags.iter().any(|f| f.name == name && !f.default_on), "{name}");
        }
        assert_eq!((every(None), every(Some(OsStr::new("4"))), every(Some(OsStr::new("x")))), (0, 4, 0));
        let mode = |v: Option<&str>| preflight(v.map(OsStr::new));
        assert_eq!(
            (mode(None), mode(Some("preflight")), mode(Some("verify")), mode(Some("PREFLIGHT")), mode(Some("1"))),
            (false, true, false, false, false)
        );
    }

    fn unit(slice: u16, first: u8, levels: u8) -> Unit {
        Unit { at: 0, stored: 1, size: 1, crc: 0, slice, entry: 0, first, levels }
    }

    #[test]
    fn units_serve_a_change_only_when_they_tile_its_levels_in_every_slice() {
        let units = [unit(0, 3, 6), unit(0, 0, 1), unit(0, 2, 1), unit(0, 1, 1), unit(1, 0, 1), unit(1, 1, 8)];
        assert_eq!(covering(&units, (0, 9), 1).unwrap(), vec![units[1], units[3], units[2], units[0]]);
        assert_eq!(covering(&units, (2, 9), 1).unwrap(), vec![units[2], units[0]]);
        assert_eq!(covering(&units, (0, 9), 2).unwrap().len(), 6);
        assert!(covering(&units, (4, 9), 1).is_err());
        assert!(covering(&units, (2, 5), 1).is_err());
        assert!(covering(&units, (0, 9), 3).is_err());
        assert!(covering(&units[..3], (0, 9), 1).is_err());
    }

    #[test]
    fn a_claim_answers_each_read_once_whenever_it_attaches() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let note = |tag: u8| {
            let seen = seen.clone();
            Box::new(move |ok| seen.lock().unwrap().push((tag, ok))) as Finish
        };
        let claim = Claim::new(Phase::pending(), None, None);
        assert!(claim.serving());
        claim.attach(note(1));
        claim.attach(note(2));
        assert!(seen.lock().unwrap().is_empty());
        assert!(!claim.finish(|| false));
        assert!(!claim.serving());
        claim.attach(note(3));
        assert_eq!(*seen.lock().unwrap(), [(1, false), (2, false), (3, false)]);
        let done = Claim::new(Phase::pending(), None, None);
        assert!(done.finish(|| true));
        assert!(done.serving());
        done.attach(note(4));
        let stock = Claim::new(Phase::Stock, None, None);
        assert!(!stock.serving());
        stock.attach(note(5));
        assert_eq!(seen.lock().unwrap()[3..], [(4, true), (5, false)]);
    }

    #[test]
    fn a_foreign_read_spoils_a_claim_in_flight_and_cannot_join_a_finished_one() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let tx = seen.clone();
        let claim = Claim::new(Phase::pending(), None, None);
        assert!(claim.spoil(), "a claim in flight takes the foreign read and answers it");
        claim.attach(Box::new(move |ok| tx.lock().unwrap().push(ok)));
        let mut published = false;
        assert!(!claim.finish(|| {
            published = true;
            true
        }));
        assert!(!published, "a spoiled claim never publishes");
        assert_eq!(*seen.lock().unwrap(), [false]);
        assert!(!claim.serving());
        let done = Claim::new(Phase::pending(), None, None);
        assert!(done.finish(|| true));
        assert!(!done.spoil(), "a finished claim sends a foreign read stock");
        assert!(done.serving());
        assert!(!Claim::new(Phase::Stock, None, None).spoil());
    }

    #[test]
    fn a_follow_on_read_must_be_a_whole_block_where_the_claim_holds_it() {
        let block = |at, size, position| Block { at, packed: size, position, size, options: 0 };
        let blocks = [block(0x1000, 0x2000, 0x10000), block(0x3000, 0x1000, 0x12000), block(0x4000, 0x1000, 0x20000)];
        assert_eq!(whole_block(&blocks, 0x3000, 0x1000), Some(&blocks[1]));
        assert_eq!(whole_block(&blocks, 0x3000, 0x800), None);
        assert_eq!(whole_block(&blocks, 0x3400, 0xC00), None);
        assert_eq!(whole_block(&blocks, 0x5000, 0x1000), None);
        let identity = Identity { binding: 1, texture: 0x10000, offset: 0x100 };
        assert!(identity.covers(0x12000, 0x1F00));
        assert!(!identity.covers(0x12000, 0x2000));
        assert!(!identity.covers(0x0F000, 0));
        assert!(!identity.covers(0x10000, u64::MAX));
    }

    #[test]
    fn the_check_counts_a_stock_piece_that_differs_from_the_pack() {
        let record = rgba();
        let (_, pack, unpacked) = pack_of(record, 1, 1);
        let audit = |units: Option<Vec<Vec<u8>>>, pieces: Pieces| {
            let a = Audit { record, units: pack.units.clone(), sides: Mutex::new((None, None)) };
            let (checked, bad) = (CHECKED.load(Relaxed), MISMATCHES.load(Relaxed));
            a.stock(pieces);
            assert_eq!(CHECKED.load(Relaxed), checked);
            a.expect(units);
            (CHECKED.load(Relaxed) - checked, MISMATCHES.load(Relaxed) - bad)
        };
        let pieces: Pieces = (0..record.mips())
            .map(|level| {
                let a = Audit { record, units: pack.units.clone(), sides: Mutex::new((None, None)) };
                let (i, at) = a.level(level, 0).unwrap();
                ((level, 0), rows_of(&unpacked[i], &at))
            })
            .collect();
        assert_eq!(audit(Some(unpacked.clone()), pieces.clone()), (1, 0));
        let mut flipped = pieces.clone();
        flipped[2].1.as_mut().unwrap()[0] ^= 1;
        assert_eq!(audit(Some(unpacked.clone()), flipped), (1, 1));
        let mut torn = unpacked.clone();
        torn[0][0] ^= 1;
        assert_eq!(audit(Some(torn), pieces.clone()), (1, 1));
        assert_eq!(audit(None, pieces.clone()), (1, 1));
        assert_eq!(audit(Some(unpacked), vec![((0, 1), Some(Vec::new()))]), (1, 1));
    }

    #[test]
    fn footprints_agree_with_the_packs_places_on_the_device() {
        let host = crate::host::host().expect("a D3D12 device");
        assert_eq!(footprint_disagreement(&host.device), None);
        let bc1 = sample([256, 256, 1, 1, 71, 3, 6]);
        let bc7 = sample([256, 256, 1, 1, 98, 3, 6]);
        let key = crate::resource::placed_desc_from(&title_desc(&bc1), 0, bc1.mips());
        let desc = crate::resource::placed_host_desc(&key).unwrap();
        assert_eq!(agrees(&host.device, &desc, 0, &bc1, 0..9).map(|_| ()), Ok(()));
        assert!(agrees(&host.device, &desc, 0, &bc7, 0..9).is_err(), "another format's places must disagree");
    }

    fn gdeflate(data: &[u8]) -> Vec<u8> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        type Create = unsafe extern "system" fn(u8, u32, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> i32;
        #[repr(C)]
        struct Codec {
            unknown: [usize; 3],
            compress: unsafe extern "system" fn(*mut std::ffi::c_void, *const u8, usize, i32, *mut u8, usize, *mut usize) -> i32,
            decompress: usize,
            bound: unsafe extern "system" fn(*mut std::ffi::c_void, usize) -> usize,
        }
        const CODEC: windows::core::GUID = windows::core::GUID::from_u128(0x84ef5121_9b43_4d03_b5c1_cc34606b262d);
        let name: Vec<u16> = "dstorage.dll\0".encode_utf16().collect();
        unsafe {
            let lib = LoadLibraryW(name.as_ptr());
            assert!(!lib.is_null(), "dstorage.dll");
            let create: Create = std::mem::transmute(GetProcAddress(lib, c"DStorageCreateCompressionCodec".as_ptr().cast()).expect("the codec export"));
            let mut codec = std::ptr::null_mut();
            assert_eq!(create(1, 1, &CODEC, &mut codec), 0);
            let vt = &**codec.cast::<*const Codec>();
            let mut out = vec![0u8; (vt.bound)(codec, data.len())];
            let mut n = 0;
            assert_eq!((vt.compress)(codec, data.as_ptr(), data.len(), 0, out.as_mut_ptr(), out.len(), &mut n), 0);
            out.truncate(n);
            let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(vt.unknown[2]);
            release(codec);
            out
        }
    }

    struct Fixture {
        archive: PathBuf,
        record: Record,
        layout: larp_formats::texture::Layout,
        regions: Vec<(u64, u64)>,
        tiled: Vec<u8>,
        units: Vec<(Unit, Vec<u8>)>,
        sealed: bool,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Damage {
        None,
        BakedLevelZero,
        RottedMipTail,
    }

    fn txp_of(record: Record, source: Source, parts: &[(&Unit, Vec<u8>)]) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut units = Vec::new();
        for (unit, stored) in parts {
            units.push(Unit { at: (texpack::HEADER + payload.len()) as u64, stored: stored.len() as u32, ..**unit });
            payload.extend_from_slice(stored);
        }
        let pack = Pack {
            level: 6,
            source,
            textures: vec![Texture { record, index: 0, first: 0, units: units.len() as u32 }],
            units,
        };
        let mut txp = pack.header((texpack::HEADER + payload.len()) as u64, [0; 32]).encode().to_vec();
        txp.extend(payload);
        txp.extend(pack.index());
        let seal = seal_of(&txp);
        txp[texpack::SEALED..texpack::HEADER].copy_from_slice(&seal);
        txp
    }

    fn fixture(damage: Damage) -> Fixture {
        use std::os::windows::fs::MetadataExt;
        let dir = scratch("sdk");
        let packs = dir.join("packs");
        let game = dir.join("game").join("x64");
        std::fs::create_dir_all(packs.join("x64")).unwrap();
        std::fs::create_dir_all(&game).unwrap();
        unsafe { std::env::set_var(PACKS, &packs) };
        let record = Record { words: [0x60FF_C3FF, 0x0020_031B, 1, 0] };
        let layout = record.layout(0).unwrap();
        let placed = record.parts().unwrap();
        let mut regions = placed.regions.clone();
        regions.sort_unstable();
        let size = layout.slice_size;
        assert_eq!(regions.iter().map(|r| r.1).sum::<u64>(), size);
        assert!(regions.iter().all(|&(at, len)| at % 4096 == 0 && len % 4096 == 0), "{regions:?}");
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let tiled: Vec<u8> = (0..size)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed as u8
            })
            .collect();
        let position = record.position();
        let mut spans = vec![(0u64, position)];
        spans.extend(regions.iter().map(|&(at, len)| (position + at, len)));
        let records_at = (24 + 8 * (spans.len() as u64 + 1)).next_multiple_of(256);
        let data_at = (records_at + 32).next_multiple_of(4096);
        let mut file = vec![0u8; data_at as usize];
        let total = position + size;
        file[..4].copy_from_slice(b"RDS5");
        file[4..8].copy_from_slice(&(spans.len() as u32 + 2).to_le_bytes());
        file[8..12].copy_from_slice(&(total as u32).to_le_bytes());
        file[12..16].copy_from_slice(&((total >> 32) as u32).to_le_bytes());
        let entry = |at: u64, position: u64| (at >> 8) | (position >> 12) << 30;
        let mut entries = Vec::new();
        for &(position, len) in &spans {
            entries.push(entry(file.len() as u64, position));
            if position == 0 {
                file.extend(std::iter::repeat_n(0xEE, len as usize));
            } else {
                let at = (position - record.position()) as usize;
                file.extend_from_slice(&tiled[at..at + len as usize]);
            }
        }
        entries.push(entry(file.len() as u64, total));
        for (i, e) in entries.iter().enumerate() {
            file[24 + 8 * i..32 + 8 * i].copy_from_slice(&e.to_le_bytes());
        }
        let r = records_at as usize;
        file[r..r + 4].copy_from_slice(b"ETPF");
        file[r + 8..r + 12].copy_from_slice(&1u32.to_le_bytes());
        for (i, w) in record.words.iter().enumerate() {
            file[r + 16 + 4 * i..r + 20 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        let archive = game.join("tex.ttpf");
        std::fs::write(&archive, &file).unwrap();
        let mut digest = blake3::Hasher::new();
        let read = ttpf::Archive::read(file.len() as u64, |at, bytes| {
            bytes.copy_from_slice(&file[at as usize..at as usize + bytes.len()]);
            digest.update(&at.to_le_bytes());
            digest.update(bytes);
            Ok(())
        })
        .unwrap();
        assert_eq!(read.records, [record]);
        let time = std::fs::metadata(&archive).unwrap().last_write_time();
        let source = Source { len: file.len() as u64, time, table: *digest.finalize().as_bytes() };
        let tail = placed.parts.iter().map(|p| p.levels.start).max().unwrap();
        assert!(tail > 0, "a mip tail apart from level 0");
        let mut units = Vec::new();
        let mut good = Vec::new();
        let mut stored = Vec::new();
        for part in &placed.parts {
            let mut bytes = Vec::new();
            texpack::untile(&record, &placed, part, &tiled, &mut bytes).unwrap();
            let unit = Unit {
                at: 0,
                stored: 0,
                size: bytes.len() as u32,
                crc: texpack::crc32(&bytes),
                slice: part.slice as u16,
                entry: part.entry as u8,
                first: part.levels.start as u8,
                levels: part.levels.len() as u8,
            };
            let wrong = match damage {
                Damage::BakedLevelZero => part.levels.start == 0,
                Damage::RottedMipTail => part.levels.start == tail,
                Damage::None => false,
            };
            let mut on_disk = bytes.clone();
            if wrong {
                on_disk[0] ^= 1;
            }
            good.push(gdeflate(&bytes));
            stored.push(gdeflate(&on_disk));
            units.push((unit, bytes));
        }
        let pair = |streams: &[Vec<u8>]| units.iter().map(|u| &u.0).zip(streams.iter().cloned()).collect::<Vec<_>>();
        let mut txp = txp_of(record, source, &pair(&stored));
        if damage == Damage::RottedMipTail {
            let baked = txp_of(record, source, &pair(&good));
            txp[texpack::SEALED..texpack::HEADER].copy_from_slice(&baked[texpack::SEALED..texpack::HEADER]);
        }
        std::fs::write(packs.join("x64").join("tex.txp"), txp).unwrap();
        Fixture { archive, record, layout, regions, tiled, units, sealed: damage != Damage::RottedMipTail }
    }

    fn settle(binding: &Binding) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while binding.file.get().is_none() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
    }

    struct Loaded {
        handle: u64,
        ptr: *mut u8,
        holds: Vec<(crate::mips::Hold, u64, u32)>,
    }

    fn load(f: &Fixture, cpu_read: bool) -> (Arc<Binding>, pc::Archive, Loaded) {
        use crate::mips;
        assert!(pc::enabled(), "LARP_PC_DSTORAGE=1");
        crate::host::host().expect("host");
        assert!(active(), "packs active after the device check");
        let archive = pc::open_archive(&f.archive).unwrap().unwrap();
        let binding = bind(&f.archive, &archive).expect("the pack binds");
        settle(&binding);
        assert_eq!(binding.ready().is_some(), f.sealed || preflighted(), "the seal decides the pack's admission");
        let range = mips::Range {
            kind: mips::Kind::Whole,
            texinfo: 0x5678,
            class: 0,
            desc: [3, 0, 0, 0, 1024, 0, 1024, 1 | 9 << 16, 99, 1, 0, 0x10A, 0, 0],
            first: 0,
            size: f.layout.slice_size,
            cpu_read,
            shifted: false,
            content: None,
        };
        let handle = mips::hand_out(&range);
        let ptr = mips::read_into(handle, 0, range.size);
        mips::issued(handle);
        let blocks = binding.blocks(&archive).unwrap().to_vec();
        let holds = f
            .regions
            .iter()
            .map(|&(at, len)| {
                let mips::Destination::Buffer(hold) = mips::destination(ptr as usize + at as usize, len as usize) else {
                    panic!("a hold")
                };
                let block = blocks.iter().find(|b| b.position == f.record.position() + at).unwrap();
                (hold, block.at, block.size)
            })
            .collect();
        (binding, archive, Loaded { handle, ptr, holds })
    }

    fn claims(binding: &Arc<Binding>, archive: &pc::Archive, loaded: &Loaded) -> Vec<Arc<Claim>> {
        let claims: Vec<_> = loaded
            .holds
            .iter()
            .map(|(hold, at, size)| route(Some((binding, archive)), hold, *at, *size).expect("the pack claims the buffer"))
            .collect();
        assert!(claims.windows(2).all(|c| Arc::ptr_eq(&c[0], &c[1])), "one claim per buffer");
        claims
    }

    fn attach_all(claims: Vec<Arc<Claim>>) -> Vec<bool> {
        let (tx, rx) = std::sync::mpsc::channel();
        let n = claims.len();
        for (i, claim) in claims.into_iter().enumerate() {
            let tx = tx.clone();
            claim.attach(Box::new(move |ok| tx.send((i, ok)).unwrap()));
        }
        let mut seen: Vec<_> = (0..n).map(|_| rx.recv_timeout(std::time::Duration::from_secs(30)).unwrap()).collect();
        seen.sort_unstable();
        seen.into_iter().map(|s| s.1).collect()
    }

    fn stock_land(f: &Fixture, loaded: Loaded) -> u64 {
        unsafe { std::ptr::copy_nonoverlapping(f.tiled.as_ptr(), loaded.ptr, f.tiled.len()) };
        for (hold, _, _) in loaded.holds {
            crate::mips::landed(crate::mips::Destination::Buffer(hold), true);
        }
        loaded.handle
    }

    fn published(handle: u64) -> (Arc<Hosted>, Vec<crate::mips::Op>) {
        use crate::mips::Op;
        assert!(!crate::mips::reads_pending(handle));
        let ops = crate::mips::submission();
        let hosted = ops
            .iter()
            .find_map(|op| match op {
                Op::Shows { handle: h, hosted } if *h == handle => Some(hosted.clone()),
                _ => None,
            })
            .expect("the handle shows a texture");
        (hosted, ops)
    }

    fn read_back(f: &Fixture, hosted: &Arc<Hosted>, ops: &[crate::mips::Op]) {
        use crate::mips::Op;
        let host = crate::host::host().unwrap();
        let mut parts = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 9];
        let mut total = 0;
        unsafe {
            host.device.GetCopyableFootprints(hosted.desc(), 0, 9, 0, Some(parts.as_mut_ptr()), None, None, Some(&mut total));
        }
        let copies: Vec<_> = parts.iter().enumerate().map(|(i, p)| (i as u32, *p)).collect();
        let read = host.read_now(hosted.made().unwrap(), &copies, total).expect("readback");
        let mut staged = HashMap::new();
        for op in ops {
            if let Op::Upload { into, buffer, copies, .. } = op
                && Arc::ptr_eq(into, hosted)
            {
                for (sub, at) in copies {
                    staged.insert(*sub, (buffer.data().cast_const(), *at));
                }
            }
        }
        for (unit, bytes) in &f.units {
            let first = u32::from(unit.first);
            let (places, _) = texpack::places(&f.record, first..first + u32::from(unit.levels)).unwrap();
            for (k, at) in places.iter().enumerate() {
                let level = first + k as u32;
                for row in 0..at.rows as usize {
                    let ours = &bytes[at.offset as usize + row * at.row_pitch as usize..][..at.row_bytes as usize];
                    let theirs = match staged.get(&level) {
                        Some((base, p)) => unsafe {
                            std::slice::from_raw_parts(base.add(p.Offset as usize + row * p.Footprint.RowPitch as usize), at.row_bytes as usize)
                        },
                        None => {
                            let p = &parts[level as usize];
                            &read[p.Offset as usize + row * p.Footprint.RowPitch as usize..][..at.row_bytes as usize]
                        }
                    };
                    assert_eq!(ours, theirs, "level {level} row {row}");
                }
            }
        }
    }

    fn level_zero(f: &Fixture) -> Vec<u8> {
        let (unit, bytes) = f.units.iter().find(|u| u.0.first == 0).unwrap();
        let (places, _) = texpack::places(&f.record, 0..u32::from(unit.levels)).unwrap();
        rows_of(bytes, &places[0]).unwrap()
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_gpu_range() {
        let f = fixture(Damage::None);
        let (binding, archive, loaded) = load(&f, false);
        assert_eq!(attach_all(claims(&binding, &archive, &loaded)), [true; 4]);
        assert_eq!((HITS.load(Relaxed), CPU_READ_HITS.load(Relaxed), ERRORS.load(Relaxed)), (1, 0, 0));
        assert_eq!(GPU_BYTES.load(Relaxed), f.units.iter().map(|u| u64::from(u.0.size)).sum::<u64>());
        let (hosted, ops) = published(loaded.handle);
        assert!(matches!(&ops[..], [crate::mips::Op::Storage { .. }, crate::mips::Op::Shows { .. }]));
        read_back(&f, &hosted, &ops);
        crate::mips::release(loaded.handle);
        let queue1 = pc::gdeflate_queue1();
        eprintln!("txp: 9 BC7 levels over {} MULTIPLE_SUBRESOURCES_RANGE units match, CreateQueue1={queue1}", f.units.len());
        if let Some(want) = std::env::var_os("LARP_TEST_DSTORAGE_QUEUE1") {
            assert_eq!(queue1, want == "1", "the queue the SDK under test makes");
        }
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_damaged_mip_tail_never_reaches_the_gpu() {
        let f = fixture(Damage::RottedMipTail);
        let submitted = pc::gpu_requests();
        let (binding, archive, loaded) = load(&f, false);
        for (hold, at, size) in &loaded.holds {
            assert!(route(Some((&binding, &archive)), hold, *at, *size).is_none(), "a pack failing its seal claims nothing");
        }
        assert!(binding.ready().is_none(), "the seal refuses the pack");
        assert_eq!(
            (
                HITS.load(Relaxed),
                GPU_BYTES.load(Relaxed),
                ERRORS.load(Relaxed),
                pc::gpu_requests() - submitted,
                PENDING.load(Relaxed),
                MISSES.load(Relaxed)
            ),
            (0, 0, 1, 0, 0, 1)
        );
        let handle = stock_land(&f, loaded);
        let (hosted, ops) = published(handle);
        read_back(&f, &hosted, &ops);
        crate::mips::release(handle);
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_the_seal_thread_outlives_a_rotted_large_pack() {
        assert!(pc::enabled(), "LARP_PC_DSTORAGE=1");
        crate::host::host().expect("host");
        let dir = scratch("seal-thread");
        let (_, pack, _) = pack_of(rgba(), 5000, 77);
        let len = SEAL_CHUNK + 64;
        let checked = |name: &str, rot: bool| {
            let mut bytes = large_pack(len);
            if rot {
                bytes[SEAL_CHUNK + 10] ^= 1;
            }
            let path = dir.join(name);
            std::fs::write(&path, &bytes).unwrap();
            let binding = Arc::new(Binding {
                pack: pack.clone(),
                path,
                head: bytes[..texpack::HEADER].to_vec(),
                file: OnceLock::new(),
                blocks: OnceLock::new(),
            });
            verify_later(binding.clone());
            settle(&binding);
            binding.ready().is_some()
        };
        let errors = ERRORS.load(Relaxed);
        assert!(checked("first.txp", false), "a sound pack past one chunk is admitted");
        assert!(!checked("rotted.txp", true), "a byte rotted past the first chunk refuses the pack");
        assert!(checked("after.txp", false), "the seal thread still admits packs after a refusal");
        assert_eq!(ERRORS.load(Relaxed), errors + 1);
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_reads_before_the_seal_settles_go_stock() {
        let f = fixture(Damage::None);
        let (sealed, archive, loaded) = load(&f, false);
        let unsettled = Arc::new(Binding {
            pack: sealed.pack.clone(),
            path: sealed.path.clone(),
            head: sealed.head.clone(),
            file: OnceLock::new(),
            blocks: OnceLock::new(),
        });
        for (hold, at, size) in &loaded.holds {
            assert!(route(Some((&unsettled, &archive)), hold, *at, *size).is_none(), "an unchecked pack claims nothing");
            assert!(route(Some((&sealed, &archive)), hold, *at, *size).is_none(), "the buffer stays stock");
        }
        assert_eq!((PENDING.load(Relaxed), HITS.load(Relaxed), GPU_BYTES.load(Relaxed)), (1, 0, 0));
        let handle = stock_land(&f, loaded);
        let (hosted, ops) = published(handle);
        read_back(&f, &hosted, &ops);
        crate::mips::release(handle);
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_a_foreign_read_into_a_claim_in_flight_sends_the_buffer_stock() {
        let f = fixture(Damage::None);
        let (binding, archive, loaded) = load(&f, false);
        let [(first, at, size), (second, ..), ..] = &loaded.holds[..] else { panic!("four holds") };
        let claim = route(Some((&binding, &archive)), first, *at, *size).expect("the pack claims the buffer");
        let spoiler = route(Some((&binding, &archive)), second, *at, *size).expect("a foreign read joins the claim it spoils");
        assert!(Arc::ptr_eq(&claim, &spoiler));
        assert_eq!(attach_all(vec![claim, spoiler]), [false, false]);
        assert_eq!((HITS.load(Relaxed), ERRORS.load(Relaxed)), (0, 0));
        for (hold, at, size) in &loaded.holds {
            assert!(route(Some((&binding, &archive)), hold, *at, *size).is_none(), "a spoiled claim stays stock");
        }
        let handle = stock_land(&f, loaded);
        let (hosted, ops) = published(handle);
        read_back(&f, &hosted, &ops);
        crate::mips::release(handle);
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_follow_on_reads_must_be_the_claims_blocks() {
        let f = fixture(Damage::None);
        let (binding, archive, loaded) = load(&f, false);
        assert_eq!(attach_all(claims(&binding, &archive, &loaded)), [true; 4]);
        let (hold, at, size) = &loaded.holds[1];
        assert!(route(Some((&binding, &archive)), hold, *at, *size).is_some(), "the claim's own block");
        assert!(route(Some((&binding, &archive)), hold, *at, size - 4096).is_none(), "part of a block");
        let (_, other, other_size) = &loaded.holds[2];
        assert!(route(Some((&binding, &archive)), hold, *other, *other_size).is_none(), "another block's bytes");
        assert!(route(None, hold, *at, *size).is_none(), "a read from another file");
        assert_eq!((HITS.load(Relaxed), ERRORS.load(Relaxed)), (1, 0));
        let (hosted, ops) = published(loaded.handle);
        read_back(&f, &hosted, &ops);
        crate::mips::release(loaded.handle);
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_cpu_read_keeps_level_zero_from_the_pack() {
        let f = fixture(Damage::None);
        let (binding, archive, loaded) = load(&f, true);
        assert_eq!(attach_all(claims(&binding, &archive, &loaded)), [true; 4]);
        assert_eq!((HITS.load(Relaxed), CPU_READ_HITS.load(Relaxed), ERRORS.load(Relaxed)), (1, 1, 0));
        let (hosted, ops) = published(loaded.handle);
        read_back(&f, &hosted, &ops);
        let image = crate::mips::cpu_image(loaded.handle).expect("a CPU image of level 0");
        assert_eq!(&image.bytes[..], &level_zero(&f)[..]);
        crate::mips::release(loaded.handle);
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK"]
    fn sdk_txp_corrupt_unit_falls_back_to_the_stock_read() {
        let f = fixture(Damage::BakedLevelZero);
        let (binding, archive, loaded) = load(&f, true);
        assert!(attach_all(claims(&binding, &archive, &loaded)).iter().all(|ok| !ok));
        assert_eq!((HITS.load(Relaxed), CPU_READ_HITS.load(Relaxed), ERRORS.load(Relaxed)), (0, 0, 1));
        assert!(crate::mips::reads_pending(loaded.handle));
        let (hold, at, size) = &loaded.holds[0];
        assert!(route(Some((&binding, &archive)), hold, *at, *size).is_none(), "a failed claim stays failed");
        let handle = stock_land(&f, loaded);
        let (hosted, ops) = published(handle);
        read_back(&f, &hosted, &ops);
        let image = crate::mips::cpu_image(handle).expect("a CPU image of level 0");
        assert_eq!(&image.bytes[..], &level_zero(&f)[..]);
        crate::mips::release(handle);
    }

    #[test]
    #[ignore = "requires the DirectStorage SDK and LARP_TTPF_PACKS_CHECK=1"]
    fn sdk_txp_check_matches_the_stock_detile() {
        let f = fixture(Damage::None);
        let (binding, archive, loaded) = load(&f, false);
        for (hold, at, size) in &loaded.holds {
            assert!(route(Some((&binding, &archive)), hold, *at, *size).is_none(), "a checked read goes stock");
        }
        let handle = stock_land(&f, loaded);
        let (hosted, ops) = published(handle);
        read_back(&f, &hosted, &ops);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while CHECKED.load(Relaxed) == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!((CHECKED.load(Relaxed), MISMATCHES.load(Relaxed), HITS.load(Relaxed)), (1, 0, 0));
        crate::mips::release(handle);
    }
}
