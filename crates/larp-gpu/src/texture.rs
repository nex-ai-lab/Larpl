//! Host copies of the title's textures beside the statements that fill
//! them (`crate::texevents`, `crate::mips`): what the host GPU writes into
//! them by a copy or resolve ([`host_written`]), the copy that brings a
//! view the title placed in another format up to date with the texture the
//! host writes in its memory ([`alias`]), and the detiling the statements
//! use ([`detile_into`]).
//!
//! A texture the title fills gets its bytes only at a statement of the
//! title's or a copy on the card; until the first, its host copy holds
//! zeros. Nothing reads title memory at a use. Diagnostics count a use of
//! such a texture that neither has reached ([`used`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FootprintKey {
    dimension: D3D12_RESOURCE_DIMENSION,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
}

impl FootprintKey {
    fn of(desc: &D3D12_RESOURCE_DESC) -> Self {
        Self {
            dimension: desc.Dimension,
            width: desc.Width,
            height: desc.Height,
            depth_or_array_size: desc.DepthOrArraySize,
            mip_levels: desc.MipLevels,
            format: desc.Format,
        }
    }
}

struct Through {
    from_key: FootprintKey,
    to_key: FootprintKey,
    bytes: u64,
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

// Copy locations borrow live resources for the duration of CopyTextureRegion.
pub(crate) fn part(texture: &ID3D12Resource, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
    }
}

pub(crate) fn rows(buffer: &ID3D12Resource, row: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: row },
    }
}

fn copy_through(
    list: &ID3D12GraphicsCommandList,
    [from, to]: [&crate::resource::HostTexture; 2],
    through: &Through,
    parts: &[u32],
    placed: Option<crate::barriers::CopyState>,
    compute: bool,
) {
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let [enter, leave] = match placed {
        Some(state) if to.rest().is_none() => {
            crate::barriers::copy_write(&to.texture, state, compute).map(|barrier| vec![barrier])
        }
        _ => [Vec::new(), Vec::new()],
    };
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for &index in parts {
            let (of_written, _) = through.parts[index as usize];
            list.CopyTextureRegion(&rows(&through.buffer, of_written), 0, 0, 0, &part(&from.texture, index), None);
        }
        list.ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        crate::barriers::record_textures_q(list, &enter, compute);
        for &index in parts {
            let (_, of_read) = through.parts[index as usize];
            list.CopyTextureRegion(&part(&to.texture, index), 0, 0, 0, &rows(&through.buffer, of_read), None);
        }
        crate::barriers::record_textures_q(list, &leave, compute);
        list.ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
}

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it).
/// False if the copy cannot be made: the view shows what `placed`'s own
/// host copy holds.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const COPY_DEST: u32 = 0x400;
    const SHADER_READ: u32 = 0xc0;
    let (Some(to_copy), Some((from_copy, _))) = (
        crate::resource::host_copy(placed),
        crate::resource::host_side(source),
    ) else {
        return false;
    };
    let (to, from) = (&to_copy.texture, &from_copy.texture);
    let Some(host) = host() else { return false };
    // SAFETY: live textures.
    let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
    let (from_key, to_key) = (FootprintKey::of(&of_from), FootprintKey::of(&of_to));
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        let existing = map.get(&(placed as usize));
        match existing {
            Some(through) if through.from_key == from_key && through.to_key == to_key => {
                through.clone()
            }
            _ => {
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let buffer = match existing {
                    Some(prev) if prev.bytes == bytes[0] => prev.buffer.clone(),
                    _ => {
                        let Some(buffer) =
                            host.uav_buffer(crate::hostmem::Pool::Textures, bytes[0])
                        else {
                            return false;
                        };
                        crate::host::name(&buffer, || {
                            format!(
                                "alias copy {}x{} f{} to f{}",
                                of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                            )
                        });
                        buffer
                    }
                };
                tracing::debug!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "alias copies: a view placed in the memory of a texture the host writes, in another format, is read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    from_key,
                    to_key,
                    bytes: bytes[0],
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    let first = list.first_use(placed as usize);
    // Refresh on first use and whenever the source's write generation changes.
    // A source SRV read between a write and this alias copy must not hide it.
    let written = list.uses(source, &from_copy, SHADER_READ);
    let (alias_dirty, write_epoch) = list.alias_write_epoch(&to_copy, &from_copy);
    if !first && !written && !alias_dirty {
        return true;
    }
    crate::list::uses(list, placed, COPY_DEST);
    crate::formatviews::add(crate::formatviews::N::Copies, 1);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // The timing run's slowest programs: what this copy moves.
    #[cfg(feature = "diagnostics")]
    if crate::host::timing_run()
        && let Some(key) = crate::copystat::where_wanted("alias copy")
    {
        let side = |t: &ID3D12Resource| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!(
                "{}x{}x{} mips {} f{} {}",
                d.Width,
                d.Height,
                d.DepthOrArraySize,
                d.MipLevels,
                d.Format.0,
                crate::host::heap_kind(t)
            )
        };
        // SAFETY: a live buffer.
        let bytes = unsafe { through.buffer.GetDesc() }.Width;
        crate::copystat::where_note(
            key,
            format!(
                "from {source:?} ({}) through a buffer of {bytes:#x} bytes ({}) into {placed:?} ({}): two texture copies \
                 of {} parts, {}",
                side(from),
                crate::host::heap_kind(&through.buffer),
                side(to),
                through.parts.len(),
                if first { "the list's first read of the view" } else { "the source was used another way since the last copy" }
            ),
        );
    }
    crate::barriers::flush(list);
    list.mark_work();
    let total = through.parts.len() as u32;
    let states = list.copy_states(&from_copy, total);
    let may_run_ahead = first && to_copy.rest().is_none();
    let (mut here, mut ahead) = (Vec::new(), Vec::new());
    for (index, state) in (0..total).zip(states) {
        match state.or_else(|| if may_run_ahead { None } else { Some((from_copy.layout_of(index)?, None)) }) {
            Some(state) => here.push((index, state)),
            None => ahead.push(index),
        }
    }
    if !here.is_empty() {
        let compute = list.is_compute();
        let [enter, leave] = crate::barriers::copy_reads(from, total, &here, compute);
        let parts: Vec<u32> = here.iter().map(|&(index, _)| index).collect();
        crate::barriers::record_textures7_q(list.list7(), &enter, compute);
        let placed = to_copy.layout_of(0).map(|layout| (layout, None));
        copy_through(list.list(), [&from_copy, &to_copy], &through, &parts, placed, compute);
        crate::barriers::record_textures7_q(list.list7(), &leave, compute);
    }
    if !ahead.is_empty() {
        let (from, to, through, parts) = (from_copy.clone(), to_copy.clone(), through.clone(), ahead.clone());
        list.copy_ahead_with_dest(&from_copy, Some(&to_copy), ahead, move |list, states| {
            let placed = states.of(&to, &[0]).first().map(|&(_, state)| state);
            copy_through(list, [&from, &to], &through, &parts, placed, states.is_compute());
        });
    }
    list.alias_refreshed(&to_copy, &from_copy, write_epoch);
    list.keep(&through.buffer);
    true
}

/// A host copy or resolve writes `resource`: its contents are on the host,
/// not in title memory, which stays as it was (a flag on the resource,
/// `crate::resource::host_wrote`).
pub(crate) fn host_written(resource: This) {
    let new = crate::resource::note_host_written(resource);
    // Diagnostics: where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so (the first 200) if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is not where the copy
/// wrote: the copied texels are on the card in the other texture, and only
/// [`alias`] brings them to this view.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::debug!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "placed textures: a view lies in the memory of a texture the host copied into: its own host copy holds none of what the copy wrote (the first 200)"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory. `resource` is a live resource.
pub(crate) fn host_wrote(resource: usize) -> bool {
    crate::resource::host_wrote(resource as This)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    // Its memory may be given to other textures now (one run: most of the
    // lines of `placed_in_host_written` were views in memory a released
    // texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let gone = THROUGH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|through| through.remove(&resource));
    if let Some(gone) = gone {
        crate::host::retire(gone);
    }
}

/// Diagnostics, since the last line and since the start: uses of a texture
/// the title fills whose host copy no statement fed and no list wrote
/// ([`used`]).
#[cfg(feature = "diagnostics")]
static UNFED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Diagnostics: a use of title texture `resource`, one the title fills
/// ([`title_written`]): a table's read, a copy's source, the upscaler's
/// input (not the making of a slot). A host copy the title's events feed is
/// counted by them (`crate::texevents::serves`, with its check); one no
/// statement fed and no list wrote holds zeros, and is counted here and
/// named once per description (the first 64): what it is, how it came to
/// be and whether the title's events reach it
/// (`crate::resource::describe_at`). A kind named here in the world is a
/// kind of texture with no statement.
#[cfg(feature = "diagnostics")]
pub(crate) fn used(resource: This) {
    if crate::texevents::serves(resource) || crate::resource::host_wrote(resource) {
        return;
    }
    for n in &UNFED {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let (width, height, slices, levels, format) = desc.brief();
    let shape = format!("{width}x{height}x{slices}, {levels} levels, format {format}");
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 64 || seen.contains(&shape) {
            return;
        }
        seen.push(shape.clone());
    }
    tracing::debug!(
        frame = crate::frame::current(),
        address = format_args!("{:#x}", memory as usize),
        texture = %crate::resource::describe_at(memory as u64, Some(resource)),
        "a texture used before any statement of the title's or copy on the card reached it, of a description not \
         named yet: {shape}"
    );
}

/// Diagnostics: the line of [`used`], per frame since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn unfed_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "  textures used before any statement of the title's or copy on the card reached them (a table's read, a \
         copy's source, the upscaler's input; their host copies hold zeros) per frame: {:.2}, since the start {}",
        UNFED[0].swap(0, Relaxed) as f64 / frames,
        UNFED[1].load(Relaxed),
    );
}

/// Whether a host texture's contents are the title's to state (it fills
/// them itself): a texture the host GPU does not render to or write.
#[cfg(feature = "diagnostics")]
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// One subresource to detile into upload memory: the title's level and
/// array slice, and where its rows go (the footprint's offset is from
/// `data`) with their count.
pub(crate) struct Part {
    pub(crate) mip: u32,
    pub(crate) slice: u32,
    pub(crate) footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) rows: u32,
}

/// Detiles the subresources `parts` of a texture laid out as `layout` from
/// `tiled` (its memory from the start, at least as far as the levels named
/// reach) into upload memory at `data`. False if one could not be detiled
/// (said once).
pub(crate) fn detile_into(layout: &larp_formats::texture::Layout, tiled: &[u8], data: *mut u8, parts: &[Part]) -> bool {
    let _zone = larp_tracy::zone!("texture: detile");
    for p in parts {
        let f = p.footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * p.rows as usize * f.Depth as usize;
        // SAFETY: the caller's upload memory holds every part's footprint.
        let linear = unsafe { std::slice::from_raw_parts_mut(data.add(p.footprint.Offset as usize), len) };
        if let Err(e) = layout.detile(tiled, p.mip, p.slice, linear, pitch, pitch * p.rows as usize) {
            once!(?e, mip = p.mip, slice = p.slice, desc = ?layout.desc, "texture of a title event not detiled");
            return false;
        }
    }
    true
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

// The two questions above and below are not put to `VirtualQuery`, which
// answers with the length of the run of pages in the same state, found by
// walking the page tables to the run's end: 8.8 ms for one question in the
// title's 1.1 GB block (round 6). Asked three or more times for each of
// 3,000 textures a frame, the walks took 208-264 ms a frame, and
// the submitting thread's write-watch askings waited behind them (one run:
// 8-22 askings a frame of 6-21 ms each, 46-172 ms).

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries).
/// (Every build: `LARP_FILLED_LEVELS`, `crate::texevents`.)
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    // By 64 KiB block, one page asked of each: the title's memory is
    // mapped in blocks of that size (the console's page), and the
    // answer is a measure of how much of a texture has arrived, not a
    // promise that every byte can be read. By page, a texture half there
    // cost a failed kernel read for each of its missing pages at each
    // asking: 1,663 textures "uploaded in part", asked every frame, took
    // 90-160 ms a frame.
    const BLOCK: usize = 64 << 10;
    const KERNEL_PAGE: usize = 4096;
    let last_byte = start.saturating_add(len - 1);
    let (first, last) = (start / BLOCK, last_byte / BLOCK);
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut there = 0u64;
    let mut block = first;
    while block <= last {
        let n = (last - block + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            let lo = ((block + i) * BLOCK).max(start);
            entry.VirtualAddress = (lo & !(KERNEL_PAGE - 1)) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            let base = (block + i) * BLOCK;
            let lo = base.max(start);
            let hi = base.saturating_add(BLOCK).min(end);
            let probe = (lo & !(KERNEL_PAGE - 1)) as *const u8;
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(probe, &mut byte) {
                there += (hi - lo) as u64;
            }
        }
        block += n;
    }
    there
}

#[cfg(test)]
pub(crate) mod alias_refresh_tests {
    use std::ptr::{from_ref, null};
    use std::sync::Arc;
    use std::sync::atomic::AtomicI32;

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_UINT,
        DXGI_SAMPLE_DESC,
    };
    use windows::core::{IUnknown, Interface};

    use super::{THROUGH, alias};
    use crate::barriers::scope_hardware_test::Callback;
    use crate::barriers::{
        ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, LAYOUT_COMMON,
        LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, LAYOUT_UNDEFINED, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COPY,
        SYNC_NONE, SYNC_PIXEL_SHADING,
    };
    use crate::host::{Host, HostList, host, transition};
    use crate::object::{S_OK, This};
    use crate::resource::{self, HostTexture};

    const COPY_DEST: u32 = 0x400;
    const RENDER_TARGET: u32 = 0x4;
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    const PIXEL_SHADER_RESOURCE: u32 = 0x80;
    const COPY_SOURCE: u32 = 0x800;

    pub(crate) struct TitleTexture(IUnknown, pub(crate) Arc<HostTexture>);

    impl TitleTexture {
        pub(crate) fn new(format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> Self {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let mut raw = null();
            assert_eq!(
                resource::create_committed(
                    null(),
                    from_ref(&heap).cast(),
                    0,
                    from_ref(&desc).cast(),
                    D3D12_RESOURCE_STATE_COMMON.0 as u32,
                    null(),
                    &resource::PAGEABLE_IIDS[0],
                    &mut raw,
                ),
                S_OK
            );
            assert!(!raw.is_null());
            // SAFETY: `create_committed` returns one owned guest COM reference.
            let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
            let copy = resource::host_copy(raw).expect("host texture");
            Self(owner, copy)
        }

        pub(crate) fn guest(&self) -> This {
            self.0.as_raw().cast()
        }
    }

    fn copy_footprint(host: &Host, texture: &ID3D12Resource) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u64) {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        // SAFETY: live device and texture; output pointers are valid.
        unsafe {
            let desc = texture.GetDesc();
            host.device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut footprint),
                None,
                None,
                Some(&mut total),
            );
        }
        (footprint, total)
    }

    pub(crate) fn upload_fill(
        host: &Host,
        list: &HostList,
        texture: &ID3D12Resource,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
        word: u32,
    ) {
        let (footprint, total) = copy_footprint(host, texture);
        let (upload, ptr) = list.upload(host, total).expect("upload buffer");
        let pitch = footprint.Footprint.RowPitch as usize;
        let width = footprint.Footprint.Width as usize;
        let height = footprint.Footprint.Height as usize;
        let bytes = word.to_le_bytes();
        // SAFETY: `upload` is persistently mapped for `total` bytes.
        unsafe {
            std::ptr::write_bytes(ptr, 0, total as usize);
            for y in 0..height {
                for x in 0..width {
                    let dst = ptr.add(footprint.Offset as usize + y * pitch + x * 4);
                    dst.copy_from_nonoverlapping(bytes.as_ptr(), 4);
                }
            }
        }
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer never released by copy location.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer never released by copy location.
            pResource: unsafe { std::mem::transmute_copy(&upload) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        // SAFETY: open list and live resources.
        unsafe {
            if before != D3D12_RESOURCE_STATE_COPY_DEST {
                list.list().ResourceBarrier(&[transition(texture, before, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
            list.list().CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            if after != D3D12_RESOURCE_STATE_COPY_DEST {
                list.list().ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, after)]);
            }
        }
    }

    fn snapshot_placed(
        host: &Host,
        list: &HostList,
        placed: &ID3D12Resource,
    ) -> (ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT) {
        unsafe {
            list.list().ResourceBarrier(&[transition(
                placed,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        let snap = crate::capture::read_back(&host.device, list.list(), placed).expect("read_back");
        unsafe {
            list.list().ResourceBarrier(&[transition(
                placed,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        snap
    }

    pub(crate) fn read_uniform_word((buffer, footprint): &(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)) -> u32 {
        let mut ptr = std::ptr::null_mut();
        let pitch = footprint.Footprint.RowPitch as usize;
        let width = footprint.Footprint.Width as usize;
        let height = footprint.Footprint.Height as usize;
        let range = D3D12_RANGE { Begin: 0, End: footprint.Offset as usize + pitch * (height - 1) + width * 4 };
        // SAFETY: readback buffer after completed execute.
        unsafe {
            buffer.Map(0, Some(&range), Some(&mut ptr)).expect("map readback");
        }
        let base = ptr.cast::<u8>();
        let mut first = None;
        for y in 0..height {
            for x in 0..width {
                let mut bytes = [0u8; 4];
                // SAFETY: within mapped readback footprint.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        base.add(footprint.Offset as usize + y * pitch + x * 4),
                        bytes.as_mut_ptr(),
                        4,
                    );
                }
                let word = u32::from_le_bytes(bytes);
                match first {
                    None => first = Some(word),
                    Some(expected) => assert_eq!(word, expected, "inconsistent texel at ({x}, {y})"),
                }
            }
        }
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: matching unmap for `Map` above.
        unsafe {
            buffer.Unmap(0, Some(&empty));
        }
        first.expect("non-empty texture")
    }

    #[test]
    fn write_srv_read_then_alias_refreshes_copy() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let source = TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let placed = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
        let list = host.new_list().expect("open list");
        list.mark_work();
        let read_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, D3D12_RESOURCE_STATE_COMMON, read_state, 0x1122_3344);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap0 = snapshot_placed(host, &list, &placed.1.texture);

        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, read_state, read_state, 0x5566_7788);
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap1 = snapshot_placed(host, &list, &placed.1.texture);

        // SAFETY: restore resources to COMMON before close.
        unsafe {
            list.list().ResourceBarrier(&[
                transition(&source.1.texture, read_state, D3D12_RESOURCE_STATE_COMMON),
            ]);
        }
        list.close();
        host.execute(&[&list]);

        assert_eq!(read_uniform_word(&snap0), 0x1122_3344);
        assert_eq!(read_uniform_word(&snap1), 0x5566_7788);
    }

    #[test]
    fn no_write_srv_read_then_alias_skips_redundant_copy() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let source = TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let placed = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
        let list = host.new_list().expect("open list");
        list.mark_work();
        let read_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_COPY_SOURCE;
        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, D3D12_RESOURCE_STATE_COMMON, read_state, 0x1122_3344);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap0 = snapshot_placed(host, &list, &placed.1.texture);

        upload_fill(
            host,
            &list,
            &placed.1.texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COMMON,
            0xDEAD_BEEF,
        );
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap1 = snapshot_placed(host, &list, &placed.1.texture);

        list.uses(source.guest(), &source.1, NON_PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap2 = snapshot_placed(host, &list, &placed.1.texture);

        // SAFETY: restore resources to COMMON before close.
        unsafe {
            list.list().ResourceBarrier(&[
                transition(&source.1.texture, read_state, D3D12_RESOURCE_STATE_COMMON),
            ]);
        }
        list.close();
        host.execute(&[&list]);

        assert_eq!(read_uniform_word(&snap0), 0x1122_3344);
        assert_eq!(read_uniform_word(&snap1), 0xDEAD_BEEF);
        assert_eq!(read_uniform_word(&snap2), 0xDEAD_BEEF);
    }

    #[test]
    fn multiple_writes_across_interleaved_srv_reads_refresh_once_each() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let source = TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let placed = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
        let list = host.new_list().expect("open list");
        list.mark_work();
        let read_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, D3D12_RESOURCE_STATE_COMMON, read_state, 0x1111_0001);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap0 = snapshot_placed(host, &list, &placed.1.texture);

        upload_fill(
            host,
            &list,
            &placed.1.texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COMMON,
            0xAAAA_0001,
        );
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap1 = snapshot_placed(host, &list, &placed.1.texture);

        list.uses(source.guest(), &source.1, RENDER_TARGET);
        upload_fill(host, &list, &source.1.texture, read_state, read_state, 0x2222_0002);
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap2 = snapshot_placed(host, &list, &placed.1.texture);

        upload_fill(
            host,
            &list,
            &placed.1.texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COMMON,
            0xAAAA_0002,
        );
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap3 = snapshot_placed(host, &list, &placed.1.texture);

        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, read_state, read_state, 0x3333_0003);
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        list.uses(source.guest(), &source.1, NON_PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap4 = snapshot_placed(host, &list, &placed.1.texture);

        upload_fill(
            host,
            &list,
            &placed.1.texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COMMON,
            0xAAAA_0003,
        );
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap5 = snapshot_placed(host, &list, &placed.1.texture);

        // SAFETY: restore resources to COMMON before close.
        unsafe {
            list.list().ResourceBarrier(&[
                transition(&source.1.texture, read_state, D3D12_RESOURCE_STATE_COMMON),
            ]);
        }
        list.close();
        host.execute(&[&list]);

        assert_eq!(read_uniform_word(&snap0), 0x1111_0001);
        assert_eq!(read_uniform_word(&snap1), 0xAAAA_0001);
        assert_eq!(read_uniform_word(&snap2), 0x2222_0002);
        assert_eq!(read_uniform_word(&snap3), 0xAAAA_0002);
        assert_eq!(read_uniform_word(&snap4), 0x3333_0003);
        assert_eq!(read_uniform_word(&snap5), 0xAAAA_0003);
    }

    #[test]
    fn independent_aliases_both_refresh_after_source_write() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let source = TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let placed_a = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
        let placed_b = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
        let list = host.new_list().expect("open list");
        list.mark_work();
        let read_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, D3D12_RESOURCE_STATE_COMMON, read_state, 0x1010_1010);
        assert!(alias(&list, placed_a.guest(), source.guest()));
        assert!(alias(&list, placed_b.guest(), source.guest()));
        let a0 = snapshot_placed(host, &list, &placed_a.1.texture);
        let b0 = snapshot_placed(host, &list, &placed_b.1.texture);

        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, read_state, read_state, 0x2020_2020);
        assert!(alias(&list, placed_a.guest(), source.guest()));
        assert!(alias(&list, placed_b.guest(), source.guest()));
        let a1 = snapshot_placed(host, &list, &placed_a.1.texture);
        let b1 = snapshot_placed(host, &list, &placed_b.1.texture);

        // SAFETY: restore resources to COMMON before close.
        unsafe {
            list.list().ResourceBarrier(&[
                transition(&source.1.texture, read_state, D3D12_RESOURCE_STATE_COMMON),
            ]);
        }
        list.close();
        host.execute(&[&list]);

        assert_eq!(read_uniform_word(&a0), 0x1010_1010);
        assert_eq!(read_uniform_word(&b0), 0x1010_1010);
        assert_eq!(read_uniform_word(&a1), 0x2020_2020);
        assert_eq!(read_uniform_word(&b1), 0x2020_2020);
    }

    #[test]
    fn title_barrier_write_refreshes_alias_after_intervening_srv_read() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let source = TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let placed = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
        let list = host.new_list().expect("open list");
        list.mark_work();
        let common = D3D12_RESOURCE_STATE_COMMON;
        list.uses(source.guest(), &source.1, COPY_DEST);
        upload_fill(host, &list, &source.1.texture, common, common, 0x4141_0001);
        crate::barriers::title_transition(
            &list,
            source.guest() as usize,
            u32::MAX,
            common.0 as u32,
            PIXEL_SHADER_RESOURCE | COPY_SOURCE,
        );
        crate::barriers::flush(&list);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap0 = snapshot_placed(host, &list, &placed.1.texture);

        crate::barriers::title_transition(
            &list,
            source.guest() as usize,
            u32::MAX,
            PIXEL_SHADER_RESOURCE | COPY_SOURCE,
            COPY_DEST,
        );
        crate::barriers::flush(&list);
        upload_fill(
            host,
            &list,
            &source.1.texture,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_DEST,
            0x4242_0002,
        );
        crate::barriers::title_transition(
            &list,
            source.guest() as usize,
            u32::MAX,
            COPY_DEST,
            PIXEL_SHADER_RESOURCE | COPY_SOURCE,
        );
        crate::barriers::flush(&list);
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap1 = snapshot_placed(host, &list, &placed.1.texture);

        upload_fill(
            host,
            &list,
            &placed.1.texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COMMON,
            0xCCCC_0002,
        );
        list.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source.guest()));
        let snap2 = snapshot_placed(host, &list, &placed.1.texture);

        crate::barriers::title_transition(
            &list,
            source.guest() as usize,
            u32::MAX,
            PIXEL_SHADER_RESOURCE | COPY_SOURCE,
            common.0 as u32,
        );
        crate::barriers::flush(&list);
        list.close();
        host.execute(&[&list]);

        assert_eq!(read_uniform_word(&snap0), 0x4141_0001);
        assert_eq!(read_uniform_word(&snap1), 0x4242_0002);
        assert_eq!(read_uniform_word(&snap2), 0xCCCC_0002);
    }

    #[test]
    fn source_replacement_revalidates_through_footprint_format() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let source_rgba =
            TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let source_rg16f =
            TitleTexture::new(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let placed = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
        let list = host.new_list().expect("open list");
        list.mark_work();
        let read_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
        let cached_formats = |view: This| {
            let map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
            let entry = map
                .as_ref()
                .and_then(|m| m.get(&(view as usize)))
                .expect("THROUGH entry");
            (entry.parts[0].0.Footprint.Format, entry.parts[0].1.Footprint.Format)
        };

        list.uses(source_rgba.guest(), &source_rgba.1, COPY_DEST);
        upload_fill(
            host,
            &list,
            &source_rgba.1.texture,
            D3D12_RESOURCE_STATE_COMMON,
            read_state,
            0x1122_3344,
        );
        assert!(alias(&list, placed.guest(), source_rgba.guest()));
        assert_eq!(
            cached_formats(placed.guest()),
            (DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT)
        );
        let snap0 = snapshot_placed(host, &list, &placed.1.texture);

        list.uses(source_rg16f.guest(), &source_rg16f.1, COPY_DEST);
        upload_fill(
            host,
            &list,
            &source_rg16f.1.texture,
            D3D12_RESOURCE_STATE_COMMON,
            read_state,
            0x3C00_4000,
        );
        list.uses(source_rg16f.guest(), &source_rg16f.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source_rg16f.guest()));
        assert_eq!(
            cached_formats(placed.guest()),
            (DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_UINT)
        );
        let snap1 = snapshot_placed(host, &list, &placed.1.texture);

        list.uses(source_rgba.guest(), &source_rgba.1, COPY_DEST);
        upload_fill(
            host,
            &list,
            &source_rgba.1.texture,
            read_state,
            read_state,
            0x5566_7788,
        );
        list.uses(source_rgba.guest(), &source_rgba.1, PIXEL_SHADER_RESOURCE);
        assert!(alias(&list, placed.guest(), source_rgba.guest()));
        assert_eq!(
            cached_formats(placed.guest()),
            (DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT)
        );
        let snap2 = snapshot_placed(host, &list, &placed.1.texture);

        // SAFETY: restore resources to COMMON before close.
        unsafe {
            list.list().ResourceBarrier(&[
                transition(&source_rgba.1.texture, read_state, D3D12_RESOURCE_STATE_COMMON),
                transition(&source_rg16f.1.texture, read_state, D3D12_RESOURCE_STATE_COMMON),
            ]);
        }
        list.close();
        host.execute(&[&list]);

        assert_eq!(read_uniform_word(&snap0), 0x1122_3344);
        assert_eq!(read_uniform_word(&snap1), 0x3C00_4000);
        assert_eq!(read_uniform_word(&snap2), 0x5566_7788);
    }

    #[repr(C)]
    struct BarrierGroup {
        kind: u32,
        count: u32,
        records: *const u8,
    }

    #[repr(C)]
    struct TextureRecord {
        sync: [u32; 2],
        access: [u32; 2],
        layout: [u32; 2],
        resource: usize,
        sub: [u32; 6],
        flags: u32,
        _pad: u32,
    }

    pub(crate) fn title_barrier(list: &HostList, texture: &TitleTexture, before: [u32; 3], after: [u32; 3]) {
        const GROUP_TEXTURE: u32 = 1;
        let record = TextureRecord {
            sync: [before[0], after[0]],
            access: [before[1], after[1]],
            layout: [before[2], after[2]],
            resource: texture.guest() as usize,
            sub: crate::barriers::WHOLE,
            flags: 0,
            _pad: 0,
        };
        let group = BarrierGroup { kind: GROUP_TEXTURE, count: 1, records: from_ref(&record).cast() };
        let _ = crate::barriers::title_groups(list, 1, from_ref(&group).cast());
        crate::barriers::flush(list);
    }

    pub(crate) const FRESH: [u32; 3] = [SYNC_ALL, ACCESS_COMMON, LAYOUT_COMMON];
    pub(crate) const COPIED_TO: [u32; 3] = [SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_COPY_DEST];
    pub(crate) const SHADER_LAYOUTS: [u32; 2] = [6, 21];

    pub(crate) fn shader_read(layout: u32) -> [u32; 3] {
        read_by(SYNC_ALL_SHADING, layout)
    }

    pub(crate) fn read_by(sync: u32, layout: u32) -> [u32; 3] {
        [sync, ACCESS_SHADER_RESOURCE, layout]
    }

    pub(crate) fn title_upload(host: &Host, list: &HostList, texture: &TitleTexture, before: [u32; 3], word: u32) {
        title_barrier(list, texture, before, COPIED_TO);
        list.uses(texture.guest(), &texture.1, COPY_DEST);
        let copied = D3D12_RESOURCE_STATE_COPY_DEST;
        upload_fill(host, list, &texture.1.texture, copied, copied, word);
    }

    #[test]
    fn alias_refreshes_from_exact_shader_layouts_in_list_and_recorded_ahead() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        for layout in SHADER_LAYOUTS {
            assert!(!crate::barriers::holds(layout, ACCESS_COPY_SOURCE));
            let source = TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            let placed = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
            let list_a = host.new_list().expect("open list A");
            list_a.mark_work();
            title_upload(host, &list_a, &source, FRESH, 0x7171_0001);
            title_barrier(&list_a, &source, COPIED_TO, shader_read(layout));
            assert_eq!(list_a.layout_of_now(&source.1, 0), Some(layout));
            assert!(alias(&list_a, placed.guest(), source.guest()));
            let snap_a0 = snapshot_placed(host, &list_a, &placed.1.texture);

            title_upload(host, &list_a, &source, shader_read(layout), 0x7272_0002);
            title_barrier(&list_a, &source, COPIED_TO, shader_read(layout));
            title_barrier(&list_a, &source, shader_read(LAYOUT_UNDEFINED), shader_read(LAYOUT_UNDEFINED));
            list_a.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
            assert!(alias(&list_a, placed.guest(), source.guest()));
            let snap_a1 = snapshot_placed(host, &list_a, &placed.1.texture);

            let common = D3D12_RESOURCE_STATE_COMMON;
            upload_fill(host, &list_a, &placed.1.texture, common, common, 0xDEAD_7272);
            list_a.uses(source.guest(), &source.1, PIXEL_SHADER_RESOURCE);
            assert!(alias(&list_a, placed.guest(), source.guest()));
            let snap_a2 = snapshot_placed(host, &list_a, &placed.1.texture);
            list_a.close();

            assert_eq!(source.1.layout_of(0), Some(LAYOUT_COMMON));
            let list_b = host.new_list().expect("open list B before A submits");
            list_b.mark_work();
            assert!(alias(&list_b, placed.guest(), source.guest()));
            let snap_b0 = snapshot_placed(host, &list_b, &placed.1.texture);
            title_upload(host, &list_b, &source, shader_read(layout), 0x7373_0003);
            title_barrier(&list_b, &source, COPIED_TO, shader_read(layout));
            assert!(alias(&list_b, placed.guest(), source.guest()));
            let snap_b1 = snapshot_placed(host, &list_b, &placed.1.texture);
            title_barrier(&list_b, &source, shader_read(layout), FRESH);
            list_b.close();

            host.execute(&[&list_a, &list_b]);

            assert_eq!(read_uniform_word(&snap_a0), 0x7171_0001);
            assert_eq!(read_uniform_word(&snap_a1), 0x7272_0002);
            assert_eq!(read_uniform_word(&snap_a2), 0xDEAD_7272);
            assert_eq!(read_uniform_word(&snap_b0), 0x7272_0002);
            assert_eq!(read_uniform_word(&snap_b1), 0x7373_0003);
            assert_eq!(source.1.layout_of(0), Some(LAYOUT_COMMON));
        }
    }

    fn unsubmitted_writer(host: &Host, source: &TitleTexture, read: [u32; 3], word: u32) -> HostList {
        let list = host.new_list().expect("open the writing list");
        list.mark_work();
        title_upload(host, &list, source, FRESH, word);
        title_barrier(&list, source, COPIED_TO, read);
        assert_eq!(source.1.layout_of(0), Some(LAYOUT_COMMON));
        list
    }

    fn reader(host: &Host) -> HostList {
        let list = host.new_list().expect("open the reading list");
        list.mark_work();
        list
    }

    fn listen(host: &Host) -> Option<Callback> {
        static ERROR: AtomicI32 = AtomicI32::new(-1);
        Callback::listen(host, &ERROR)
    }

    fn new_pair() -> [TitleTexture; 2] {
        [
            TitleTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE),
        ]
    }

    #[test]
    fn alias_behind_a_memory_only_barrier_copies_from_the_layout_recorded_ahead() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let callback = listen(host);
        for (layout, sync) in SHADER_LAYOUTS.into_iter().flat_map(|layout| [(layout, SYNC_ALL_SHADING), (layout, SYNC_PIXEL_SHADING)]) {
            let [source, placed] = new_pair();
            let list_a = unsubmitted_writer(host, &source, read_by(sync, layout), 0x5151_0001);
            list_a.close();
            let list_b = reader(host);
            title_barrier(&list_b, &source, read_by(sync, LAYOUT_UNDEFINED), read_by(sync, LAYOUT_UNDEFINED));
            assert!(alias(&list_b, placed.guest(), source.guest()));
            let ahead = snapshot_placed(host, &list_b, &placed.1.texture);
            title_upload(host, &list_b, &source, read_by(sync, layout), 0x5252_0002);
            title_barrier(&list_b, &source, COPIED_TO, read_by(sync, layout));
            assert!(alias(&list_b, placed.guest(), source.guest()));
            let in_list = snapshot_placed(host, &list_b, &placed.1.texture);
            list_b.close();
            host.execute(&[&list_a, &list_b]);
            assert_eq!([&ahead, &in_list].map(read_uniform_word), [0x5151_0001, 0x5252_0002], "layout {layout} sync {sync:#x}");
            assert_eq!(source.1.layout_of(0), Some(layout));
        }
        callback.iter().for_each(Callback::assert_clean);
    }

    #[test]
    fn alias_recorded_ahead_restores_the_pixel_sync_the_next_barrier_waits_for() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let callback = listen(host);
        for layout in [SHADER_LAYOUTS[0], SHADER_LAYOUTS[1], LAYOUT_GENERIC_READ] {
            for waits_in_the_same_list in [true, false] {
                let [source, placed] = new_pair();
                let pixel = read_by(SYNC_PIXEL_SHADING, layout);
                let list_a = unsubmitted_writer(host, &source, pixel, 0x6161_0001);
                list_a.close();
                let list_b = reader(host);
                assert!(alias(&list_b, placed.guest(), source.guest()));
                let ahead = snapshot_placed(host, &list_b, &placed.1.texture);
                let list_c = reader(host);
                title_barrier(if waits_in_the_same_list { &list_b } else { &list_c }, &source, pixel, COPIED_TO);
                list_b.close();
                list_c.close();
                host.execute(&[&list_a, &list_b, &list_c]);
                assert_eq!(read_uniform_word(&ahead), 0x6161_0001, "layout {layout}");
                assert_eq!(source.1.layout_of(0), Some(LAYOUT_COPY_DEST));
            }
        }
        callback.iter().for_each(Callback::assert_clean);
    }

    #[test]
    fn alias_recorded_ahead_restores_the_sync_of_the_list_over_a_wider_submitted_one() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let callback = listen(host);
        for layout in SHADER_LAYOUTS {
            let [source, placed] = new_pair();
            let list_a = unsubmitted_writer(host, &source, shader_read(layout), 0x6262_0001);
            list_a.close();
            host.execute(&[&list_a]);
            let list_b = reader(host);
            assert!(alias(&list_b, placed.guest(), source.guest()));
            let ahead = snapshot_placed(host, &list_b, &placed.1.texture);
            title_barrier(&list_b, &source, read_by(SYNC_PIXEL_SHADING, layout), COPIED_TO);
            list_b.close();
            host.execute(&[&list_b]);
            assert_eq!(read_uniform_word(&ahead), 0x6262_0001, "layout {layout}");
        }
        callback.iter().for_each(Callback::assert_clean);
    }

    #[test]
    fn alias_recorded_ahead_restores_the_pixel_sync_of_the_placed_view() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let callback = listen(host);
        for layout in SHADER_LAYOUTS {
            let [source, placed] = new_pair();
            let pixel = read_by(SYNC_PIXEL_SHADING, layout);
            let list_a = unsubmitted_writer(host, &source, pixel, 0x6363_0001);
            title_barrier(&list_a, &placed, FRESH, pixel);
            list_a.close();
            let list_b = reader(host);
            assert!(alias(&list_b, placed.guest(), source.guest()));
            title_barrier(&list_b, &placed, pixel, [SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE]);
            let ahead = crate::capture::read_back(&host.device, list_b.list(), &placed.1.texture).expect("read_back");
            list_b.close();
            host.execute(&[&list_a, &list_b]);
            assert_eq!(read_uniform_word(&ahead), 0x6363_0001, "layout {layout}");
        }
        callback.iter().for_each(Callback::assert_clean);
    }

    #[test]
    fn alias_behind_a_barrier_with_no_sync_before_copies_in_an_earlier_submission() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let callback = listen(host);
        let unsynced = [SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED];
        let sends: [fn(&Host, &HostList); 2] = [|host, list| host.execute(&[list]), |host, list| host.wait_for_t4_test(&[list])];
        for (layout, send) in SHADER_LAYOUTS.into_iter().flat_map(|layout| sends.map(|send| (layout, send))) {
            for unsynced_source in [true, false] {
                let [source, placed] = new_pair();
                let pixel = read_by(SYNC_PIXEL_SHADING, layout);
                let list_a = unsubmitted_writer(host, &source, pixel, 0x6565_0001);
                title_barrier(&list_a, &placed, FRESH, pixel);
                list_a.close();
                host.execute(&[&list_a]);
                let list_b = reader(host);
                let named = if unsynced_source { &source } else { &placed };
                title_barrier(&list_b, named, unsynced, read_by(SYNC_PIXEL_SHADING, LAYOUT_UNDEFINED));
                assert!(alias(&list_b, placed.guest(), source.guest()));
                title_barrier(&list_b, &placed, pixel, [SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE]);
                let ahead = crate::capture::read_back(&host.device, list_b.list(), &placed.1.texture).expect("read_back");
                list_b.close();
                send(host, &list_b);
                assert_eq!(read_uniform_word(&ahead), 0x6565_0001, "layout {layout} unsynced source {unsynced_source}");
            }
        }
        callback.iter().for_each(Callback::assert_clean);
    }

    #[test]
    fn a_discard_behind_an_alias_recorded_ahead_waits_for_its_copy() {
        let Some(host) = host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let callback = listen(host);
        for layout in SHADER_LAYOUTS {
            let [source, placed] = new_pair();
            let other = TitleTexture::new(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
            let list_a = unsubmitted_writer(host, &source, shader_read(layout), 0x6464_0001);
            list_a.close();
            host.execute(&[&list_a]);
            let list_b = reader(host);
            assert!(alias(&list_b, placed.guest(), source.guest()));
            assert!(alias(&list_b, other.guest(), source.guest()));
            let backs = [&placed, &other].map(|view| snapshot_placed(host, &list_b, &view.1.texture));
            title_barrier(&list_b, &source, [SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED], COPIED_TO);
            list_b.close();
            host.execute(&[&list_b]);
            assert_eq!(backs.each_ref().map(read_uniform_word), [0x6464_0001; 2], "layout {layout}");
        }
        callback.iter().for_each(Callback::assert_clean);
    }
}
