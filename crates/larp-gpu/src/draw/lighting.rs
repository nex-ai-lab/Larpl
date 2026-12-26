// Ported from AURA v1.1.2 (nogueiraaaabb/aura, GPL-3.0-or-later), `crates/larp-gpu/src/draw/lighting.rs`, itself
// from Darner (TrustNo1, git.gtahub.st/TrustNo1/Darner, GPL-3.0-or-later); the hit programs left out from AURA v1.1.6.
//! The dispatches' share of the stand-in for traced light on a card without ray tracing
//! (`crate::ambient`): which title program a dispatch is, the views of its tables the stand-in's
//! passes read and write, and the programs left out where the title's rays find nothing.
//!
//! The views are found by the program's tables only (`Translated::used`): a pass of ours reads only
//! what the title's program just used, so every texture is in a layout the title's own barriers made
//! for that use. Each is made again in a slot of the list's own ([`State::single`]): the title's
//! program reads its tables through lists of host slots, and nothing else makes the host slot of the
//! same index as the title's (AURA: a pass bound there wrote through a null view, and rooms stayed
//! black whatever the estimate).

use larp_shader::{ResourceType, RootType};
use windows::Win32::Graphics::Direct3D12::*;

use super::{HeldResource, Root, State};
use crate::ambient::{AIR, ALPHA, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, RADIANCE, Role, RoleNote, Views};
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::Translated;
use crate::pipeline::host::HostPipeline;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::info!($($arg)*));
    }};
}

/// Whether the reflections' miss program for opaque surfaces is left out: `keep` is
/// `LARP_RAYMISS_KEEP` (`1` runs it always, `0` never); unset, it is left out while the
/// title's rays find nothing, unless the reflection stand-in follows it (`estimated`).
fn miss_left_out(keep: Option<bool>, rays_found: bool, estimated: impl FnOnce() -> bool) -> bool {
    match keep {
        Some(keep) => !keep,
        None => !rays_found && !estimated(),
    }
}

/// Whether the reflections' stand-in after a dispatch of the miss program takes the rays' image
/// alone (`crate::ambient::without_depth`): `depth` is that the picture's is there, `fill` that every
/// texel is asked to be filled so, `glass` that glass is held to the light around without a setting.
fn image_alone(layer: u32, depth: bool, fill: bool, glass: bool) -> bool {
    !depth || fill || (glass && layer == crate::ambient::MISS_ALPHA)
}

/// Whether the programs that shade ray hits are left out ([`State::ray_hits_left_out`]).
fn hits_left_out(keep: bool, rays_found: bool) -> bool {
    !keep && !rays_found
}

/// `LARP_RAYMISS_ESTIMATED=1` (off by default): the miss program runs without ray tracing too,
/// while the reflection stand-in follows it.
fn miss_estimated_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RAYMISS_ESTIMATED").is_ok_and(|v| v.trim() == "1"))
}

/// A depth-stencil texture's view of its stencil plane is no depth: the estimate made of it puts
/// every point far away with its normal to the camera. (The words are
/// D3D12_SHADER_RESOURCE_VIEW_DESC's: a 2D view's plane is word 6.)
fn stencil_words(d: &[u32; 10]) -> bool {
    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
}

/// A 2D texture of a format a scene's depth is in; `float`: of a 32-bit one.
fn depth_like(d: &D3D12_RESOURCE_DESC, float: bool) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
    };
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && (matches!(
            d.Format,
            DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        ) || (!float && matches!(d.Format, DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT)))
}

/// Whether depth `d` is of the picture whose rays' image `image` has half the size each way.
fn twice(d: &D3D12_RESOURCE_DESC, image: &D3D12_RESOURCE_DESC) -> bool {
    d.Width.abs_diff(image.Width * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(image.Height) * 2) <= 1
}

const R32_UINT: i32 = 42;
const R11G11B10_FLOAT: i32 = 26;

/// A view of the program's tables, as the title placed it, and the texture it shows.
type Found = (View, D3D12_RESOURCE_DESC);

impl State {
    /// Which surfaces a dispatch of the reflections' miss program is of: its first root
    /// constant (`crate::ambient::MISS_OPAQUE`, `MISS_ALPHA`, then water's); `u32::MAX` if
    /// unknown.
    fn miss_layer(&self, p: &HostPipeline) -> u32 {
        p.stages
            .first()
            .map(|s| s.translated())
            .and_then(|t| t.used.iter().find(|u| u.root == RootType::Constants))
            .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                Some(Root::Constants(c)) => c.first().copied(),
                _ => None,
            })
            .unwrap_or(u32::MAX)
    }

    /// Whether this dispatch of `p` is one left out where the title's rays find nothing
    /// ([`crate::rt::rays_found`]). Neither is, ever, with ray tracing.
    #[inline]
    pub(super) fn left_out_without_rays(&self, p: &HostPipeline) -> bool {
        let Some(parts) = p.stages.first().map(|s| s.shader.lighting) else { return false };
        (parts.hits || parts.ambient == Some(Role::Miss)) && (self.ray_hits_left_out(p) || self.sky_miss_left_out(p))
    }

    /// The reflections' miss program for opaque surfaces. Without rays nearly every ray the
    /// screen-space march does not resolve reaches it, and it gives each the sky's light: on floors
    /// seen at a grazing angle, a white grain the title's denoiser cannot smooth, and tunnels lit as
    /// if open to the sky. Left out, those rays keep what the screen-space passes found. Water's are
    /// kept. With ray tracing, a ray that reaches it missed for real: it runs.
    fn sky_miss_left_out(&self, p: &HostPipeline) -> bool {
        static KEEP: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let Some(Role::Miss) = p.stages.first().and_then(|s| s.shader.lighting.ambient) else {
            return false;
        };
        let left = self.miss_layer(p) == crate::ambient::MISS_OPAQUE
            && miss_left_out(
                *KEEP.get_or_init(|| std::env::var_os("LARP_RAYMISS_KEEP").map(|v| v != "0")),
                crate::rt::rays_found(),
                || {
                    (miss_estimated_asked() && crate::ambient::specular_on() || crate::ambient::fill_asked())
                        && crate::ambient::on(Role::Miss)
                },
            );
        if left {
            once!("reflections' miss program left out for opaque surfaces: no ray tracing (LARP_RAYMISS_KEEP=1 runs it)");
        }
        left
    }

    /// The programs that shade what the title's rays hit: there is nothing to shade. The counts and
    /// the hits they go by are the card's; where a pass before did not write them, they are what the
    /// memory held before, and every GPU hang reported to AURA on GTX 16 cards (39 of 39 whole logs)
    /// was in the list these fill. `LARP_RT_HITS_KEEP=1` runs them.
    fn ray_hits_left_out(&self, p: &HostPipeline) -> bool {
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let left = p.stages.first().is_some_and(|s| s.shader.lighting.hits)
            && hits_left_out(
                *KEEP.get_or_init(|| std::env::var("LARP_RT_HITS_KEEP").is_ok_and(|v| v.trim() == "1")),
                crate::rt::rays_found(),
            );
        if left {
            once!("programs that shade ray hits left out: the title's rays find nothing here (LARP_RT_HITS_KEEP=1 runs them)");
        }
        left
    }

    /// After a dispatch of `p` that ran: the stand-in's passes, where `p` is a program they follow;
    /// if they recorded anything, the next dispatch sets the title's root signature and pipeline
    /// again. `indirect`: only those that may have run nothing without harm.
    #[inline]
    pub(super) fn after_lighting(&mut self, list: &HostList, p: &HostPipeline, indirect: bool) {
        let Some(role) = p.stages.first().and_then(|s| s.shader.lighting.ambient) else { return };
        if indirect && !matches!(role, Role::Miss | Role::Alpha) {
            return;
        }
        if !crate::ambient::on(role) {
            return;
        }
        if self.ambient(list, p, role) {
            self.host_compute_lost();
        }
    }

    /// The title's view `dwords` into the table at root slot `slot` of its compute tables.
    pub(super) fn table_view(&self, slot: u8, dwords: u32) -> Option<View> {
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        if heap.samplers() || !dwords.is_multiple_of(8) {
            return None;
        }
        let view = if self.pc_heaps_bound() {
            self.pc_compute_view(slot, dwords / 8)?
        } else {
            let Some(Root::Table(base)) = self.roots_ref(true).get(usize::from(slot)) else { return None };
            let handle = crate::rrhit::checked_descriptor_handle(*base, u64::from(dwords), heap.start, heap.end())?;
            crate::descriptor::view_safe(handle, heap.owns_memory())?
        };
        Some(crate::descriptor::host::placed_texture(&view).unwrap_or(view))
    }

    /// The view of `kind` at place `at` of the program's tables, if the program declares one there,
    /// and its texture.
    fn lighting_view(&self, t: &Translated, kind: ResourceType, at: (u8, u32)) -> Option<Found> {
        t.used.iter().find(|u| u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == at)?;
        let view = self.table_view(at.0, at.1)?;
        let resource = match (&view, kind) {
            (View::Shader(r, _), ResourceType::Srv) | (View::Unordered(r, ..), ResourceType::Uav) if *r != 0 => *r,
            _ => return None,
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((view, desc))
    }

    /// [`Self::lighting_view`] of a depth: no view of a stencil plane.
    fn lighting_depth(&self, t: &Translated, at: (u8, u32)) -> Option<Found> {
        self.lighting_view(t, ResourceType::Srv, at).filter(|(v, _)| !matches!(v, View::Shader(_, Some(d)) if stencil_words(d)))
    }

    /// Variants of a program have their views at other places of their tables than the one found
    /// first: the first declared one of that kind that fits.
    fn lighting_scan(&self, t: &Translated, kind: ResourceType, fits: impl Fn(&D3D12_RESOURCE_DESC) -> bool) -> Option<Found> {
        t.used
            .iter()
            .filter(|u| u.kind == kind && u.root == RootType::Table)
            .filter_map(|u| {
                let at = (u.slot, u.table_offset_dwords);
                if kind == ResourceType::Srv { self.lighting_depth(t, at) } else { self.lighting_view(t, kind, at) }
            })
            .find(|(_, desc)| fits(desc))
    }

    /// `view` in a slot of the list's own, in the view heap the list has set: the PC heap a
    /// converted title's programs are bound with (`pc_pass`), or the title heap's host one. The
    /// two have slots of their own, and a slot of the one is something else in the other. Its
    /// texture is held with the list.
    pub(super) fn lighting_slot(&mut self, list: &HostList, view: &View) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        if self.pc_heaps_bound() {
            return self.pc_own_slot(list, view);
        }
        let key = self.heaps[0];
        if key == 0 || !self.heaps_bound() {
            return None;
        }
        let heap = crate::descriptor::heap(key as This).host()?;
        let index = self.single(key, heap)?;
        // (none: a null view was made there)
        let (resource, lease) = heap.make_held(index, view)?;
        self.held.push(HeldResource(resource, lease));
        Some(heap.gpu_handle(index))
    }

    /// The stand-in for the indirect light after a dispatch of `p` (`crate::ambient`).
    /// Whether it recorded anything.
    fn ambient(&mut self, list: &HostList, p: &HostPipeline, role: Role) -> bool {
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        // Which surfaces the miss program's rays are of: water's reflections are left as they are
        // (the depth here is of what lies under it). The alpha layer too unless
        // `LARP_AMBIENT_SPECULAR_ALPHA=0`.
        let layer = if role == Role::Miss { self.miss_layer(p) } else { 0 };
        if role == Role::Miss {
            static ALPHA_TOO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let alpha_too = *ALPHA_TOO.get_or_init(|| !std::env::var("LARP_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0"));
            if !(layer == crate::ambient::MISS_OPAQUE || (alpha_too && layer == crate::ambient::MISS_ALPHA)) {
                crate::ambient::note_miss(MissNote::Water);
                return false;
            }
        }
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Alpha => ALPHA,
            Role::Miss => MISS_LIGHT,
        };
        let image = self.lighting_view(t, ResourceType::Uav, at).or_else(|| {
            (role == Role::Miss)
                .then(|| {
                    self.lighting_scan(t, ResourceType::Uav, |d| {
                        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == R11G11B10_FLOAT
                    })
                })
                .flatten()
        });
        let Some((image, of)) = image else {
            return no_views(role);
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { R32_UINT } else { R11G11B10_FLOAT };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || volume != matches!(role, Role::Air | Role::Alpha) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            crate::ambient::note_role(role, RoleNote::OtherImage);
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        // The neutral probe light has no depth dependency.
        if role == Role::Resolve
            && crate::ambient::neutral_level().is_some()
            && matches!(&image, View::Unordered(_, _, words) if crate::ambient::neutral_uav(words.as_ref()))
            && let Some(handle) = self.lighting_slot(list, &image)
            && crate::ambient::neutral_after(list, role, &of, handle)
        {
            return true;
        }
        let depth = match role {
            Role::Resolve => self
                .lighting_depth(t, DEPTH)
                .or_else(|| self.lighting_scan(t, ResourceType::Srv, |d| depth_like(d, false) && (d.Width, d.Height) == (of.Width, of.Height)))
                .filter(|(_, d)| (d.Width, d.Height) == (of.Width, of.Height)),
            // The picture's depth: twice the rays' image each way.
            Role::Miss => self
                .lighting_depth(t, MISS_DEPTH)
                .filter(|(_, d)| twice(d, &of))
                .or_else(|| self.lighting_scan(t, ResourceType::Srv, |d| depth_like(d, true) && twice(d, &of))),
            Role::Radiance | Role::Air | Role::Alpha => None,
        };
        let size = [of.Width as u32, of.Height];
        let slices = u32::from(of.DepthOrArraySize);
        let glass = crate::ambient::glass_by_default();
        if role == Role::Miss && image_alone(layer, depth.is_some(), crate::ambient::fill_asked(), glass) {
            // The rays' image alone (`crate::ambient::without_depth`).
            let ran = self
                .lighting_slot(list, &image)
                .is_some_and(|image| crate::ambient::without_depth(list, &Views { image, depth: image, size, slices: 1, depth_size: size }));
            crate::ambient::note_miss(if ran { MissNote::Bound } else { MissNote::NotReady });
            if ran || depth.is_none() {
                return ran;
            }
        }
        if role == Role::Resolve && depth.is_none() {
            return no_views(role);
        }
        let Some(image) = self.lighting_slot(list, &image) else {
            return no_views(role);
        };
        // (Radiance and the volumes read no depth: the table is given the image's view.)
        let (depth, depth_size) = match depth {
            Some((view, d)) => match self.lighting_slot(list, &view) {
                Some(handle) => (handle, [d.Width as u32, d.Height]),
                None => return no_views(role),
            },
            None => (image, size),
        };
        let ran = crate::ambient::after(list, role, &Views { image, depth, size, slices, depth_size });
        if ran && role == Role::Miss {
            crate::ambient::note_miss(MissNote::Ran(layer));
        }
        crate::ambient::note_role(role, if ran { RoleNote::Ran } else { RoleNote::Off });
        ran
    }
}

/// No image or depth among the program's tables, or no slot for one: nothing recorded.
fn no_views(role: Role) -> bool {
    once!(?role, "no stand-in for the indirect light: other tables");
    crate::ambient::note_role(role, RoleNote::NoViews);
    if role == Role::Miss {
        crate::ambient::note_miss(MissNote::NotReady);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM};

    #[test]
    fn only_without_rays_is_anything_left_out() {
        for keep in [false, true] {
            assert!(!hits_left_out(keep, true));
        }
        assert!(hits_left_out(false, false));
        assert!(!hits_left_out(true, false));
        assert!(!miss_left_out(None, true, || false));
        assert!(miss_left_out(None, false, || false));
        assert!(!miss_left_out(None, false, || true));
        assert!(!miss_left_out(Some(true), false, || false));
        assert!(miss_left_out(Some(false), true, || true));
    }

    #[test]
    fn glass_needs_no_depth_unless_it_is_asked_for() {
        use crate::ambient::{MISS_ALPHA, MISS_OPAQUE};
        assert!(image_alone(MISS_ALPHA, true, false, true));
        assert!(!image_alone(MISS_ALPHA, true, false, false));
        assert!(!image_alone(MISS_OPAQUE, true, false, true));
        for layer in [MISS_OPAQUE, MISS_ALPHA] {
            assert!(image_alone(layer, false, false, false));
            assert!(image_alone(layer, true, true, false));
        }
    }

    #[test]
    fn a_stencil_plane_is_no_depth() {
        let mut d = [0u32; 10];
        (d[0], d[1]) = (41, 4); // R32_FLOAT, a 2D view
        assert!(!stencil_words(&d));
        d[6] = 1; // its second plane
        assert!(stencil_words(&d));
        d[6] = 0;
        d[0] = 47; // X24_TYPELESS_G8_UINT
        assert!(stencil_words(&d));
        d[0] = 120; // the console's own number of it
        assert!(stencil_words(&d));
    }

    #[test]
    fn a_depth_of_the_picture_is_told_by_format_and_size() {
        let of = |format: DXGI_FORMAT, w: u64, h: u32| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: format,
            Width: w,
            Height: h,
            ..Default::default()
        };
        assert!(depth_like(&of(DXGI_FORMAT_R32_TYPELESS, 1280, 720), true));
        assert!(depth_like(&of(DXGI_FORMAT_D24_UNORM_S8_UINT, 1280, 720), false));
        assert!(!depth_like(&of(DXGI_FORMAT_D24_UNORM_S8_UINT, 1280, 720), true));
        assert!(!depth_like(&of(DXGI_FORMAT_R8G8B8A8_UNORM, 1280, 720), false));
        let half = of(DXGI_FORMAT(R11G11B10_FLOAT), 640, 361);
        assert!(twice(&of(DXGI_FORMAT_R32_TYPELESS, 1280, 721), &half));
        assert!(!twice(&of(DXGI_FORMAT_R32_TYPELESS, 640, 361), &half));
    }
}
