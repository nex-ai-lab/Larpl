//! Views of a texture in another format. The
//! title packs light as R9G9B9E5 into R32_UINT textures with compute
//! shaders and reads them through shader views it places at the textures'
//! addresses in R9G9B9E5. Such a texture's host copy is made castable to
//! the other format (`crate::resource` `host_texture`), and the placed view
//! is made a view of it (`crate::resource::cast_at`,
//! `crate::descriptor::host::placed_texture`): the view names the texture
//! the shaders write, whose state the title's own barriers set. Without
//! the host's answer the view has a texture of its own, copied into from
//! the written one (`crate::texture::alias`).

#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Device10;

/// The pairs (format written, format read through a placed view): the
/// title states one (R32_UINT written, R9G9B9E5 read).
/// A pair is added only when a copy's first line ("read
/// from that texture by a copy on the host") names it.
const CASTS: [(u32, u32); 1] = [(42, 67)];

const DEPTH: u32 = 0x2;
const UNORDERED: u32 = 0x4;
const DENY_SHADER_RESOURCE: u32 = 0x8;

const DEPTH_CASTS: [&[u32]; 2] = [&[40, 41, 42], &[55, 56, 57]];
const SRGB_STORE_CASTS: [&[u32]; 2] = [&[29, 28, 30], &[91, 87]];

pub(crate) fn own_family_casts(format: u32, flags: u32) -> Option<&'static [u32]> {
    let table = if flags & DEPTH != 0 {
        if flags & DENY_SHADER_RESOURCE != 0 {
            return None;
        }
        &DEPTH_CASTS
    } else if flags & UNORDERED != 0 {
        &SRGB_STORE_CASTS
    } else {
        return None;
    };
    table.iter().copied().find(|casts| casts[0] == format)
}

pub(crate) fn keeps_concrete(format: u32, flags: u32) -> bool {
    let Some(casts) = own_family_casts(format, flags) else {
        return false;
    };
    if casting().is_none() {
        return false;
    }
    if flags & DEPTH != 0 {
        crate::host::host().is_some_and(|host| !host.is_amd())
    } else {
        crate::descriptor::host::typed_store(casts[1])
    }
}

/// The host device to make castable textures with: if the host has
/// `ID3D12Device10` and reports relaxed format casting. Asked once
/// (`Host::format_casting`), and said.
pub(crate) fn casting() -> Option<&'static ID3D12Device10> {
    static SAID: std::sync::Once = std::sync::Once::new();
    let host = crate::host::host()?;
    let (device, relaxed, device10) = host.format_casting();
    SAID.call_once(|| {
        tracing::info!(
            relaxed_format_casting = relaxed,
            device10,
            "format views: a texture shaders write in a format the pair table casts is made castable to the format it \
             is read in, and the views placed at its memory in that format are views of it (without the host's \
             answer: copied into a texture of their own)"
        );
    });
    device
}

/// Whether the pair table casts textures written as `written` to `read`.
pub(crate) fn pair(written: u32, read: u32) -> bool {
    CASTS.contains(&(written, read))
}

pub(crate) fn casts_for(format: u32, flags: u32, samples: u32, title: &[u32]) -> Vec<u32> {
    let paired = CASTS
        .iter()
        .filter(|pair| pair.0 == format && flags & UNORDERED != 0 && flags & DEPTH == 0 && samples <= 1)
        .map(|pair| pair.1);
    let own_family = own_family_casts(format, flags).unwrap_or(&[]).iter().copied();
    let mut casts = vec![format];
    for cast in own_family.chain(paired).chain(title.iter().map(|&f| crate::resource::pc_format(f))) {
        if cast != 0 && !casts.contains(&cast) {
            casts.push(cast);
        }
    }
    if casts.len() == 1 {
        casts.clear();
    }
    casts
}

/// Counts: since the start unless said.
#[derive(Clone, Copy)]
pub(crate) enum N {
    /// Host textures made castable.
    Made,
    /// Of them alive, their bytes, and those alive with a cast view made.
    Alive,
    AliveBytes,
    AliveViewed,
    /// Host textures that would have been castable, made as before: the
    /// host has no answer; its creation failed.
    NoCap,
    Failed,
    /// Slots of cast views made: views of the written texture.
    Views,
    /// Slots of views of a pair at a texture the host writes left to the
    /// copy: shapes the rule does not take, the texture's host copy not
    /// castable.
    LeftShape,
    LeftNotCastable,
    /// Per frame: the copies `crate::texture::alias` recorded.
    Copies,
    /// Per frame: commands that write a texture and read it through a cast
    /// view.
    #[cfg(feature = "diagnostics")]
    Both,
    /// Views refused as of another family (`crate::descriptor::host` `fits`).
    OtherFamily,
    /// Same-family views given the texture's own format, past the first
    /// 16 pairs.
    #[cfg(feature = "diagnostics")]
    SameFamilyOther,
    /// The title's committed resources (device 0x3f8) with a castable list.
    TitleLists,
}
const COUNTS: usize = 14;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn add(n: N, by: u64) {
    COUNT[n as usize].fetch_add(by, Relaxed);
}

pub(crate) fn sub(n: N, by: u64) {
    COUNT[n as usize].fetch_sub(by, Relaxed);
}

/// The programs of [`N::Both`] commands, the first 16, with their counts.
#[cfg(feature = "diagnostics")]
static BOTH: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// Same-family views given the texture's own format, by (texture format,
/// view format), the first 16 pairs, with their counts.
#[cfg(feature = "diagnostics")]
static SAME: Mutex<Vec<((u32, u32), u64)>> = Mutex::new(Vec::new());

/// A command (program `name`) writes a texture and reads it through a cast
/// view ([`N::Both`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn both_ways(name: &str) {
    add(N::Both, 1);
    let mut both = BOTH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = both.iter_mut().find(|e| e.0 == name) {
        e.1 += 1;
    } else if both.len() < 16 {
        both.push((name.to_owned(), 1));
    }
}

/// A view of a texture of format `own` in `view`, another format of its
/// family, was given the texture's format (`fits`).
#[cfg(feature = "diagnostics")]
pub(crate) fn same_family(own: u32, view: u32) {
    let mut same = SAME.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = same.iter_mut().find(|e| e.0 == (own, view)) {
        e.1 += 1;
    } else if same.len() < 16 {
        same.push(((own, view), 1));
    } else {
        add(N::SameFamilyOther, 1);
    }
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let per_frame = |n: N| COUNT[n as usize].swap(0, Relaxed) as f64 / frames.max(1.0);
    let (copies, both) = (per_frame(N::Copies), per_frame(N::Both));
    let programs: Vec<String> = BOTH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(name, n)| format!("{name} ({n})"))
        .collect();
    let same: Vec<String> = SAME
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|((own, view), n)| format!("{own}->{view} ({n})"))
        .collect();
    let at = |n: N| c[n as usize];
    tracing::debug!(
        "  format views: castable host textures made {}, alive {} ({:.1} MB), alive with a cast view {}; made \
         not castable: no host answer {}, creation failed {}; cast views made {}; left to the copy: shape {}, not \
         castable {}; per frame: alias copies {:.1}, commands writing a texture and reading its cast view \
         {:.1} (since the start, by program: {}); views of another family refused {}; same-family views given the \
         texture's format, by pair (texture->view): {}, other pairs {}; title castable lists {}",
        at(N::Made),
        at(N::Alive),
        at(N::AliveBytes) as f64 / 1e6,
        at(N::AliveViewed),
        at(N::NoCap),
        at(N::Failed),
        at(N::Views),
        at(N::LeftShape),
        at(N::LeftNotCastable),
        copies,
        both,
        if programs.is_empty() { "none".into() } else { programs.join(", ") },
        at(N::OtherFamily),
        if same.is_empty() { "none".into() } else { same.join(", ") },
        at(N::SameFamilyOther),
        at(N::TitleLists),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGET: u32 = 0x1;

    #[test]
    fn single_plane_depth_lists_its_own_format_first() {
        for samples in [1, 4] {
            assert_eq!(casts_for(40, DEPTH, samples, &[]), [40, 41, 42]);
            assert_eq!(casts_for(55, DEPTH, samples, &[]), [55, 56, 57]);
        }
        assert!(casts_for(40, DEPTH | DENY_SHADER_RESOURCE, 1, &[]).is_empty());
        assert!(casts_for(40, 0, 1, &[]).is_empty());
    }

    #[test]
    fn planar_and_typeless_depth_have_no_casts() {
        for format in [19, 20, 39, 44, 45, 53] {
            assert!(casts_for(format, DEPTH, 1, &[]).is_empty(), "{format}");
        }
    }

    #[test]
    fn srgb_storage_lists_linear_and_uint_twins() {
        assert_eq!(casts_for(29, TARGET | UNORDERED, 1, &[]), [29, 28, 30]);
        assert_eq!(casts_for(91, UNORDERED, 1, &[]), [91, 87]);
        assert!(casts_for(29, TARGET, 1, &[]).is_empty());
        assert!(casts_for(93, UNORDERED, 1, &[]).is_empty());
    }

    #[test]
    fn paired_and_title_formats_follow_the_own_format() {
        assert_eq!(casts_for(42, UNORDERED, 1, &[]), [42, 67]);
        assert!(casts_for(42, UNORDERED, 4, &[]).is_empty());
        assert!(casts_for(28, 0, 1, &[28]).is_empty());
        assert_eq!(casts_for(28, 0, 1, &[0, 29, 28]), [28, 29]);
        assert_eq!(casts_for(40, DEPTH, 1, &[41]), [40, 41, 42]);
    }
}
