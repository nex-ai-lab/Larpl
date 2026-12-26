//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock, Weak};

use larp_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    title_bias: i32,
    d16: bool,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: the only raw pointers are input semantic names in owned CString
// allocations. Moving the state does not move those allocations.
unsafe impl Send for GraphicsState {}
// SAFETY: shared access cannot mutate the descriptors or their owned names.
// Replacing an input layout requires an exclusive borrow of the state.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            title_bias: 0,
            d16: false,
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

/// The title's 16-bit depth with stencil is hosted as D24_UNORM_S8_UINT.
const D16_S8: u32 = 118;

/// A title bias step is 256 host steps when 16-bit depth is hosted as 24-bit depth.
fn d16_bias(bias: i32) -> i32 {
    bias.saturating_mul(256)
}

fn d16_bias_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_D16_BIAS").ok().as_deref().map(str::trim),
            Some("0" | "off")
        )
    })
}

impl GraphicsState {
    /// Either the rasterizer or the depth format may appear first in the stream.
    fn scale_bias(&mut self) {
        self.rasterizer.DepthBias =
            if self.d16 && d16_bias_on() { d16_bias(self.title_bias) } else { self.title_bias };
    }

    /// Whether render target 0 enables blending (used by runtime DoF skip safety, #108).
    pub(crate) fn rt0_blend_enabled(&self) -> bool {
        self.blend.RenderTarget[0].BlendEnable.as_bool()
    }
    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn shed_test_state() -> Self {
        let mut graphics = Self {
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ..Default::default()
        };
        graphics.depth.DepthEnable = false.into();
        graphics.targets.NumRenderTargets = 1;
        graphics.targets.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        graphics
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => {
                    self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned();
                    self.title_bias = self.rasterizer.DepthBias;
                    self.scale_bias();
                }
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                    self.d16 = f == D16_S8;
                    self.scale_bias();
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Collapses depth-biased shadow PSOs in verified depth formats to a single
    /// shared dynamic-depth-bias host PSO; zero-bias pipelines keep their existing cache entry.
    fn host_raster(&self, dynamic_bias: bool) -> (D3D12_RASTERIZER_DESC, Option<[f32; 3]>) {
        let r = self.rasterizer;
        let bias = [r.DepthBias as f32, r.DepthBiasClamp, r.SlopeScaledDepthBias];
        if dynamic_bias
            && matches!(
                self.depth_format,
                DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            )
            && r.DepthBias.unsigned_abs() <= 1 << 24
            && bias.iter().all(|v| v.is_finite())
            && bias != [0.0; 3]
        {
            (
                D3D12_RASTERIZER_DESC {
                    DepthBias: 0,
                    DepthBiasClamp: 0.0,
                    SlopeScaledDepthBias: 0.0,
                    ..r
                },
                Some(bias),
            )
        } else {
            (r, None)
        }
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn single_target(format: DXGI_FORMAT) -> Self {
        let mut state = Self { topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, ..Default::default() };
        state.depth.DepthEnable = false.into();
        state.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        state.targets.NumRenderTargets = 1;
        state.targets.RTFormats[0] = format;
        state
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        self.describe_raster(self.rasterizer)
    }

    fn describe_raster(&self, raster: D3D12_RASTERIZER_DESC) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            raster,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
pub(crate) const RECTANGLES: i32 = 19;

fn mesh_rects_ready(host: &crate::host::Host) -> bool {
    static WAVE32: OnceLock<bool> = OnceLock::new();
    host.mesh_shaders()
        && *WAVE32.get_or_init(|| {
            let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            let size = size_of_val(&o1) as u32;
            unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size) }
                .is_ok_and(|()| o1.WaveLaneCountMin >= 32)
        })
}

/// How a `RECTANGLES` (`TOPO(19)`) pipeline turns each 3-vertex console
/// rectangle into two triangles on the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RectMode {
    /// Not a rectangle pipeline, or falls back to CPU vertex-buffer expansion.
    None,
    /// Completed in a host geometry stage (`larp_shader::emit::rect_list_gs`):
    /// draws go out as 3 vertices per rectangle.
    GeometryShader,
    /// Completed directly in a pure-native `ms_6_6` mesh shader
    /// (`larp_shader::emit::RectTransform::MeshShader`): 32-thread 1-wave
    /// group (`10` rects/group) with NaN-tile pre-raster compaction.
    MeshShader,
    /// Completed directly in a pure-native `vs_6_6` vertex shader
    /// (`larp_shader::emit::RectTransform::ExpandTriangles`): `3 -> 6` vertex
    /// expansion into native `TRIANGLELIST`.
    ExpandTriangles,
    ExpandVertexBuffer,
}

impl RectMode {
    #[inline]
    pub(crate) const fn is_zero_gs(self) -> bool {
        matches!(self, Self::MeshShader | Self::ExpandTriangles | Self::ExpandVertexBuffer)
    }

    const fn uses_input_layout(self) -> bool {
        match self {
            Self::None | Self::GeometryShader | Self::ExpandVertexBuffer => true,
            Self::ExpandTriangles | Self::MeshShader => false,
        }
    }
}

struct PcRect<'a> {
    mode: RectMode,
    gs: Option<Vec<u8>>,
    quad: &'a PcQuad,
}

enum PcQuad {
    Off,
    Title,
    Generated(Vec<u8>),
}

impl PcQuad {
    fn masks(&self) -> bool {
        !matches!(self, Self::Off)
    }

    fn generated(&self) -> Option<&[u8]> {
        match self {
            Self::Generated(ps) => Some(ps),
            Self::Off | Self::Title => None,
        }
    }

    fn pixel<'a>(&'a self, pass: &'a super::pc_build::PcPass) -> Option<&'a [u8]> {
        self.generated().or_else(|| pass.shaders.get(1).map(|ps| &ps.dxil[..]))
    }
}

/// Configured zero-GS `TOPO(19)` policy (`LARP_ZERO_GS_RECT=vs|ms|off`, default `vs`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ZeroGsRectPolicy {
    Off,
    MeshShader,
    ExpandTriangles,
}

pub(crate) fn parse_zero_gs_rect_policy(raw: Option<&str>) -> ZeroGsRectPolicy {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no" | "gs") => ZeroGsRectPolicy::Off,
        Some("ms" | "mesh") => ZeroGsRectPolicy::MeshShader,
        _ => ZeroGsRectPolicy::ExpandTriangles,
    }
}

pub(crate) fn zero_gs_rect_policy() -> ZeroGsRectPolicy {
    static POLICY: std::sync::OnceLock<ZeroGsRectPolicy> = std::sync::OnceLock::new();
    *POLICY.get_or_init(|| {
        parse_zero_gs_rect_policy(std::env::var("LARP_ZERO_GS_RECT").ok().as_deref())
    })
}

pub(super) fn create_rect_mesh_signature(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    rect_draw_param: u32,
) -> Option<ID3D12CommandSignature> {
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: rect_draw_param,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: larp_shader::emit::RECT_DRAW_DWORDS,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: crate::indirect::RECT_MESH_RECORD_BYTES,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: `args` outlives the call and `root` matches `rect_draw_param`.
    match unsafe { device.CreateCommandSignature(&desc, root, &mut sig) } {
        Ok(()) => sig,
        Err(e) => {
            tracing::warn!(error = %e, rect_draw_param, "rect_list_ms command signature: refused");
            None
        }
    }
}
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Pre-filtered `(user_data_index, root_slot, dword)` for `RootType::Constants`
    /// entries, used by `draw::State`'s constant-only fast-bind path.
    pub(crate) const_user_data: Vec<(u32, u8, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    /// `W11-FLAT-TABLE-ULDC` `space3` flat-table Root CBVs: `(title_table_slot, host_root_param)`.
    pub(crate) flat_tables: Vec<(u8, u32)>,
    /// `W11-PROMO-CBV-ULDC` `space2` promoted constant-buffer Root CBVs: `(PromoCbv, host_root_param)`.
    pub(crate) promo_cbvs: Vec<(larp_shader::emit::PromoCbv, u32)>,
    /// Promoted `space4` static SRV/UAV descriptor-table views + root parameter index.
    pub(crate) static_views: Vec<larp_shader::emit::StaticView>,
    pub(crate) static_views_param: Option<u32>,
    pub(crate) promo_window: bool,
    pub(crate) canon_unused_cbvs: Vec<u32>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`crate::pipeline::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// Root parameter of the layer's constants (`b13 space50`, `crate::tonemap`) when bound.
    pub(crate) layer_constants: Option<u32>,
    pub(crate) nvapi_extn_param: Option<u32>,
    /// The stage fell back to the unreplaced translation after D3D12 refused
    /// a pipeline using a shader replacement (`Shader::unreplaced_translated`).
    pub(crate) fallback: bool,
    /// Optional specialized fallback translation (e.g. 64-DW root-sig ULDC fallback).
    pub(crate) specialized: Option<Arc<Translated>>,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
}

/// Remaining non-`Constants`, non-`Table`, non-`Other` `RootType` variants,
/// kept compact so [`UserDataStep`] stays within 12 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum UnlistedRootType {
    Descriptor,
    ImmediateSampler,
    ResourceHeap,
    SamplerHeap,
}

impl UnlistedRootType {
    pub(crate) const fn into_root_type(self) -> larp_shader::RootType {
        match self {
            Self::Descriptor => larp_shader::RootType::Descriptor,
            Self::ImmediateSampler => larp_shader::RootType::ImmediateSampler,
            Self::ResourceHeap => larp_shader::RootType::ResourceHeap,
            Self::SamplerHeap => larp_shader::RootType::SamplerHeap,
        }
    }
}

/// One pre-compiled step of `HostShader::user_data`, stored flat on [`Plan`]
/// so `draw::State::bind_stages` never matches `RootType` or resolves `Stage::translated()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UserDataStep {
    /// `RootType::Constants`: dword `dword` of root constant parameter `slot`.
    Constant { index: u32, slot: u8, dword: u32 },
    /// `RootType::Table`: listed table offset from `made`, else heap byte offset of `slot`.
    Table { index: u32, slot: u8 },
    /// `RootType::Other(USER_VIEW_BIAS)`: shadow-buffer byte bias of root view `slot`.
    ViewBias { index: u32, slot: u8 },
    /// `RootType::Other(USER_PROMO_DELTAS)`: packed promoted-CBV deltas.
    PromoDeltas { index: u32 },
    /// `RootType::Other(USER_PROMO_DELTAS_WIDE)`: wide promoted-CBV delta word `dword`.
    PromoDeltasWide { index: u32, dword: u32 },
    /// `RootType::Other(USER_QUAD_MASK)`: active quad sample mask.
    QuadMask { index: u32 },
    /// `RootType::Other(USER_MEMORY_BASE)`: host base index of title-memory directory.
    MemoryBase { index: u32 },
    /// `RootType::Other(USER_VIEW_ADDRESS)`: low 32 bits of view title address.
    ViewAddressLo { index: u32, slot: u8, dword: u32 },
    /// `RootType::Other(USER_VIEW_ADDRESS + 1)`: high 32 bits of view title address.
    ViewAddressHi { index: u32, slot: u8, dword: u32 },
    /// Constant `0` (`USER_GROUP_BASE`, `USER_ZERO`, `USER_RTAS..USER_RTAS+RTAS_VIEWS`).
    Zero { index: u32 },
    /// Any other `RootType::Other(kind)` (delegates to `host_word` warning + `0`).
    UnknownHost { index: u32, kind: u32, slot: u8 },
    /// Any remaining `RootType` (`Descriptor`, `ImmediateSampler`, `ResourceHeap`, `SamplerHeap`).
    UnlistedRoot { index: u32, slot: u8, root: UnlistedRootType },
}

const _: () = assert!(std::mem::size_of::<UserDataStep>() <= 12);

impl UserDataStep {
    pub(crate) fn from_user_data(u: &larp_shader::emit::UserData) -> Self {
        use larp_shader::RootType;
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_PROMO_DELTAS, USER_PROMO_DELTAS_WIDE,
            USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_ZERO, sites,
        };
        let index = u.index;
        match u.root {
            RootType::Constants => Self::Constant { index, slot: u.slot, dword: u.dword },
            RootType::Table => Self::Table { index, slot: u.slot },
            RootType::Descriptor => Self::UnlistedRoot { index, slot: u.slot, root: UnlistedRootType::Descriptor },
            RootType::ImmediateSampler => {
                Self::UnlistedRoot { index, slot: u.slot, root: UnlistedRootType::ImmediateSampler }
            }
            RootType::ResourceHeap => Self::UnlistedRoot { index, slot: u.slot, root: UnlistedRootType::ResourceHeap },
            RootType::SamplerHeap => Self::UnlistedRoot { index, slot: u.slot, root: UnlistedRootType::SamplerHeap },
            RootType::Other(kind) => match kind {
                USER_VIEW_BIAS => Self::ViewBias { index, slot: u.slot },
                USER_PROMO_DELTAS => Self::PromoDeltas { index },
                USER_PROMO_DELTAS_WIDE => Self::PromoDeltasWide { index, dword: u.dword },
                USER_QUAD_MASK => Self::QuadMask { index },
                USER_MEMORY_BASE => Self::MemoryBase { index },
                USER_VIEW_ADDRESS => Self::ViewAddressLo { index, slot: u.slot, dword: u.dword },
                k if k == USER_VIEW_ADDRESS + 1 => Self::ViewAddressHi { index, slot: u.slot, dword: u.dword },
                USER_GROUP_BASE | USER_ZERO => Self::Zero { index },
                k if k.wrapping_sub(sites::USER_RTAS) < u32::from(sites::RTAS_VIEWS) => Self::Zero { index },
                other => Self::UnknownHost { index, kind: other, slot: u.slot },
            },
        }
    }
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>` and/or `space3`/`space2`).
    pub(crate) lists: bool,
    /// It binds `t<SLOT_TABLES>` (`SLOT_TABLES` SRV table); false when all table reads use `space3`.
    pub(crate) needs_t252: bool,
    /// Promoted `space3` flat-table Root CBVs: `(title_table_slot, min_entries)`.
    pub(crate) flat_tables: Vec<(u8, u32)>,
    /// Promoted `space2` constant-buffer Root CBVs (`W11-PROMO-CBV-ULDC`).
    pub(crate) promo_cbvs: Vec<larp_shader::emit::PromoCbv>,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// Hoisted from `Translated` / `HostShader` so bind avoids `Stage::translated()`.
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) replaced: bool,
    pub(crate) picks_textures: bool,
    pub(crate) packed_shifts: bool,
    pub(crate) has_half_views: bool,
    pub(crate) store_provenance: larp_shader::emit::StoreProvenance,
    /// Pre-compiled `HostShader::user_data` steps in exact source order.
    pub(crate) user_data_steps: Vec<UserDataStep>,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries in shader order, with their indices in `tables`.
    pub(crate) table_used: Vec<(larp_shader::UsedResource, usize)>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
}

/// One table of a [`Plan`].
#[derive(Default)]
/// Keep the slot and slot-view tests together at the front.
#[repr(C)]
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Every entry supplies its slot. Otherwise consult `slot_bits`.
    pub(crate) every_slot: bool,
    /// Entries whose dword supplies the view's slot alone (bit k of the bitset).
    pub(crate) slot_bits: Vec<u64>,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// Half views and unnamed descriptors that receive fixed stores, sorted and unique.
    pub(crate) halves_with_provenance: Vec<u32>,
    pub(crate) writes_any_unknown_buf: bool,
    /// An inline mask for entries 0..64, all ones if buffer writes are unknown.
    pub(crate) written_uav_buf_low_bits: u64,
    /// Fixed buffer stores in entries 64..4096, one bit per entry.
    pub(crate) written_uav_buf_bits: Vec<u64>,
    pub(crate) written_uav_buf_overflow: Vec<u32>,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl TablePlan {
    pub(crate) fn with_store_provenance(mut self, stores: &larp_shader::emit::StoreProvenance) -> Self {
        use larp_shader::emit::StoreKind;

        const BITSET_ENTRIES: u32 = 4096;
        self.halves_with_provenance.clone_from(&self.halves);
        self.writes_any_unknown_buf = stores.writes_any_unknown_buffer();
        self.written_uav_buf_low_bits = if self.writes_any_unknown_buf { u64::MAX } else { 0 };
        for &(slot, dword, kind) in &stores.written_table_uavs {
            if slot != self.slot {
                continue;
            }
            let entry = dword / 8;
            if !self.named.get(entry as usize).is_some_and(Option::is_some) {
                self.halves_with_provenance.push(entry);
            }
            if self.writes_any_unknown_buf || kind != StoreKind::Buffer || dword % 8 != 0 {
                continue;
            }
            if entry < 64 {
                self.written_uav_buf_low_bits |= 1 << entry;
            } else if entry < BITSET_ENTRIES {
                let word = (entry / 64 - 1) as usize;
                if self.written_uav_buf_bits.len() <= word {
                    self.written_uav_buf_bits.resize(word + 1, 0);
                }
                self.written_uav_buf_bits[word] |= 1 << (entry % 64);
            } else {
                self.written_uav_buf_overflow.push(entry);
            }
        }
        self.halves_with_provenance.sort_unstable();
        self.halves_with_provenance.dedup();
        self.written_uav_buf_overflow.sort_unstable();
        self.written_uav_buf_overflow.dedup();
        self
    }
}

impl Plan {
    pub(crate) fn of(t: &Translated) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .chain(host.flat_tables.iter().map(|&(slot, _)| slot))
            .chain(host.promo_cbvs.iter().map(|c| c.table_slot))
            .chain(host.static_views.iter().map(|sv| sv.table_slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables: Vec<_> = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                for cbv in host.promo_cbvs.iter().filter(|c| c.table_slot == slot) {
                    let k = usize::from(cbv.entry_idx);
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(larp_shader::ResourceType::Cbv);
                }
                for sv in host.static_views.iter().filter(|sv| sv.table_slot == slot) {
                    let k = usize::from(sv.entry_idx);
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(if sv.uav {
                        larp_shader::ResourceType::Uav
                    } else {
                        larp_shader::ResourceType::Srv
                    });
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        // Fold bounded paint views into the existing slot mask once at
                        // pipeline creation. The draw path and graphics plans stay unchanged.
                        let slots = host.slot_views.iter()
                            .filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY)
                            .map(|v| v.1);
                        let paint = (host.stage == larp_shader::HwStage::Cs && crate::probes::rt_paint_bounded_enabled())
                            .then(|| crate::probes::ended_entries(&table_used, slot))
                            .into_iter()
                            .flatten();
                        for k in slots.chain(paint) {
                            let at = k as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (k % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                    ..TablePlan::default()
                }
                .with_store_provenance(&host.store_provenance)
            })
            .collect();
        let table_used = table_used.into_iter().map(|used| {
            let index = tables.binary_search_by_key(&used.slot, |table| table.slot)
                .expect("the plan contains all slots named by used resources");
            (used, index)
        }).collect();
        let needs_t252 = host.root_srvs.contains(&SLOT_TABLES);
        let user_data_steps = host.user_data.iter().map(UserDataStep::from_user_data).collect();
        Plan {
            lists: needs_t252 || !host.flat_tables.is_empty() || !host.promo_cbvs.is_empty() || !host.static_views.is_empty(),
            needs_t252,
            flat_tables: host.flat_tables.clone(),
            promo_cbvs: host.promo_cbvs.clone(),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            stores: t.stores,
            stores_by_address: t.stores_by_address,
            replaced: t.replaced,
            picks_textures: true,
            packed_shifts: t.packed_shifts,
            has_half_views: !host.half_views.is_empty(),
            store_provenance: host.store_provenance.clone(),
            user_data_steps,
            biased,
            structure_user,
            table_used,
            tables,
        }
    }

    /// Builds a [`Plan`] directly from explicit Phase 2 [`super::pc_root::PcPassPipelineMeta`]
    /// and [`larp_shader_abi::pc::PcAccessFlags`], replacing legacy slot-based `lists`,
    /// `memory`, `structures`, and `heap_structures` derivation (`host.rs:860-874`).
    #[allow(dead_code)]
    pub(crate) fn from_pc_meta(
        meta: &super::pc_root::PcPassPipelineMeta,
        stores: bool,
        stores_by_address: bool,
        store_provenance: larp_shader::emit::StoreProvenance,
        picks_textures: bool,
    ) -> Plan {
        Plan {
            lists: meta.needs_lists(),
            needs_t252: false,
            flat_tables: Vec::new(),
            promo_cbvs: Vec::new(),
            memory: meta.needs_memory(),
            structures: meta.needs_structures(),
            stores: stores || meta.access_summary.writes_uav,
            stores_by_address: stores_by_address || meta.needs_memory(),
            replaced: false,
            picks_textures,
            packed_shifts: false,
            has_half_views: false,
            store_provenance,
            user_data_steps: Vec::new(),
            biased: [0; 4],
            structure_user: [None; larp_shader::emit::sites::RTAS_VIEWS as usize],
            table_used: Vec::new(),
            tables: Vec::new(),
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

struct DxbcSigElem<'a> {
    name: &'a [u8],
    index: u32,
    sys_val: u32,
    mask: u8,
    rw_mask: u8,
}

fn parse_dxbc_sig(part: &[u8]) -> Option<Vec<DxbcSigElem<'_>>> {
    let u32_at = |at: usize| -> Option<u32> {
        let bytes: [u8; 4] = part.get(at..at + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let count = u32_at(0)? as usize;
    let base = u32_at(4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base.checked_add(32usize.checked_mul(i)?)?;
        let name_at = u32_at(at + 4)? as usize;
        let name = part.get(name_at..)?.split(|&b| b == 0).next()?;
        out.push(DxbcSigElem {
            name,
            index: u32_at(at + 8)?,
            sys_val: u32_at(at + 12)?,
            mask: *part.get(at + 24)?,
            rw_mask: *part.get(at + 25)?,
        });
    }
    Some(out)
}

pub(crate) fn writes_position(first_dxil: &[u8]) -> bool {
    larp_shader::Container::parse(first_dxil)
        .ok()
        .and_then(|first| parse_dxbc_sig(first.part(larp_shader::FourCC::OSG1)?.data))
        .is_some_and(|outputs| outputs.iter().any(|output| output.sys_val == 1))
}

fn zero_gs_ps_compatible(vs_dxil: &[u8], ps_dxil: Option<&[u8]>) -> bool {
    let Ok(vs) = larp_shader::Container::parse(vs_dxil) else {
        return false;
    };
    let Some(osg) = vs
        .part(larp_shader::FourCC::OSG1)
        .and_then(|p| parse_dxbc_sig(p.data))
    else {
        return false;
    };
    if !osg.iter().any(|e| e.sys_val == 1) {
        return false;
    }
    let Some(ps_bytes) = ps_dxil else {
        return true;
    };
    let Ok(ps) = larp_shader::Container::parse(ps_bytes) else {
        return false;
    };
    const D3D_SHADER_REQUIRES_BARYCENTRICS: u32 = 0x2_0000;
    if let Some(sfi) = ps.part(larp_shader::FourCC::SFI0) {
        let Some(flags) = sfi
            .data
            .get(0..4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
        else {
            return false;
        };
        if flags & D3D_SHADER_REQUIRES_BARYCENTRICS != 0 {
            return false;
        }
    }
    if let Some(isg) = ps.part(larp_shader::FourCC::ISG1) {
        let Some(inputs) = parse_dxbc_sig(isg.data) else {
            return false;
        };
        for inp in inputs {
            if inp.sys_val == 7 || inp.sys_val == 23 {
                return false;
            }
            if inp.sys_val == 0 && inp.rw_mask != 0 {
                let matched = osg.iter().any(|o| {
                    o.sys_val == 0
                        && o.index == inp.index
                        && o.name.eq_ignore_ascii_case(inp.name)
                        && (o.mask & inp.mask) == inp.mask
                });
                if !matched {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(feature = "runtime-shader-compiler")]
fn rect_gs_stage(vs: &[u8], ps: Option<&[u8]>, shaders: &dyn std::fmt::Debug) -> Option<Vec<u8>> {
    if let Some(packed) = crate::shader_cache::packed_helper(crate::shader_cache::Helper::RectListGs, &[Some(vs), ps]) {
        return Some(packed);
    }
    match larp_shader::emit::rect_list_gs(vs, ps) {
        Ok(gs) => {
            crate::shader_cache::note_helper(crate::shader_cache::Helper::RectListGs, &[Some(vs), ps], &gs);
            Some(gs)
        }
        Err(e) => {
            tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back");
            None
        }
    }
}

#[cfg(not(feature = "runtime-shader-compiler"))]
fn rect_gs_stage(vs: &[u8], ps: Option<&[u8]>, shaders: &dyn std::fmt::Debug) -> Option<Vec<u8>> {
    let helper = crate::shader_cache::Helper::RectListGs;
    let packed = crate::shader_cache::packed_helper(helper, &[Some(vs), ps]);
    if packed.is_none() {
        super::record_pack_only_miss(&format!("{shaders:?}"), helper.name(), "helper_shader_not_in_the_pack");
    }
    packed
}

/// Whether the program with this hash is listed for ray queries and may run with its walks: none
/// does where every ray of the title's misses (`rays_miss`), which leaves a listed program none.
fn walks_listed(hash: u64) -> bool {
    crate::pipeline::sites::listed(hash) && !larp_shader::emit::sites::rays_miss()
}

fn uses_heap_structures(hash: &str, replaced: bool, root_srvs: &[u8]) -> bool {
    if replaced {
        return crate::shader_replace::heap_structures(hash);
    }
    root_srvs.iter().copied().any(larp_shader::emit::sites::is_rtas_slot)
        && u64::from_str_radix(hash, 16).is_ok_and(crate::pipeline::sites::heap_views)
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if let Some(t) = &self.specialized {
            return t;
        }
        if self.quad {
            self.shader.quad_translated()
        } else if self.fallback {
            self.shader.unreplaced_translated()
        } else {
            self.shader.translated()
        }
        .expect("host pipelines are made from translated shaders")
    }
}

// A weak index lets existing warm-and-release policies reclaim driver objects.
type ShadowSlot = Mutex<Option<ID3D12PipelineState>>;
static SHADOWS: LazyLock<Mutex<HashMap<String, Weak<ShadowSlot>>>> = LazyLock::new(Default::default);

fn shadow_pipeline(
    name: &str,
    dynamic: bool,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<(ID3D12PipelineState, Option<Arc<ShadowSlot>>)> {
    // Idle driver calls must not hold the shared slot across creation.
    // A different title PSO with this exact host state can be requested
    // while the idle driver call is already under way.
    if !dynamic || super::blobs::is_cached_only() {
        return create().map(|pso| (pso, None));
    }
    let slot = {
        let mut shadows = SHADOWS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = shadows.get(name).and_then(Weak::upgrade) {
            slot
        } else {
            if shadows.len() == shadows.capacity() {
                shadows.retain(|_, slot| slot.strong_count() != 0);
            }
            let slot = Arc::new(Mutex::new(None));
            shadows.insert(name.to_owned(), Arc::downgrade(&slot));
            slot
        }
    };
    // Only builds for this exact shader code and normalized render state wait on each other.
    let mut entry = slot.lock().unwrap_or_else(|e| e.into_inner());
    let pso = match entry.as_ref() {
        Some(pso) => pso.clone(),
        None => {
            let pso = create()?;
            *entry = Some(pso.clone());
            pso
        }
    };
    drop(entry);
    Ok((pso, Some(slot)))
}

fn depth_writes_stencil(d: &D3D12_DEPTH_STENCIL_DESC) -> bool {
    d.StencilEnable.as_bool()
        && d.StencilWriteMask != 0
        && [
            d.FrontFace.StencilFailOp,
            d.FrontFace.StencilDepthFailOp,
            d.FrontFace.StencilPassOp,
            d.BackFace.StencilFailOp,
            d.BackFace.StencilDepthFailOp,
            d.BackFace.StencilPassOp,
        ]
        .iter()
        .any(|op| *op != D3D12_STENCIL_OP_KEEP)
}

fn premultiplied_over(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY, samples: DXGI_SAMPLE_DESC) -> bool {
    let b = &blend.RenderTarget[0];
    targets.NumRenderTargets == 1
        && targets.RTFormats[0] == DXGI_FORMAT_R8G8B8A8_UNORM
        && samples.Count <= 1
        && !blend.AlphaToCoverageEnable.as_bool()
        && b.BlendEnable.as_bool()
        && !b.LogicOpEnable.as_bool()
        && b.SrcBlend == D3D12_BLEND_ONE
        && b.DestBlend == D3D12_BLEND_INV_SRC_ALPHA
        && b.BlendOp == D3D12_BLEND_OP_ADD
        && b.SrcBlendAlpha == D3D12_BLEND_ONE
        && b.DestBlendAlpha == D3D12_BLEND_INV_SRC_ALPHA
        && b.BlendOpAlpha == D3D12_BLEND_OP_ADD
        && b.RenderTargetWriteMask == D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8
}

pub(crate) struct HostPipeline {
    pub(crate) premultiplied_over: bool,
    pub(crate) depth_bias: Option<[f32; 3]>,
    _shared_shadow: Option<Arc<ShadowSlot>>,
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    pub(crate) uber: Option<super::dual::Twin>,
    pub(crate) gfx_canon: bool,
    pub(crate) writes_stencil: bool,
    pub(crate) t4_shader_facts: std::sync::OnceLock<(bool, bool)>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// How this pipeline completes console `RECTANGLES` (`TOPO(19)`):
    /// pure-native `MeshShader`, pure-native `ExpandTriangles`,
    /// `GeometryShader` (`rect_list_gs`), or CPU fallback (`None`).
    pub(crate) rects: RectMode,
    /// Root parameter index for `rect_list_ms` draw-argument constants
    /// (`b0, space 51`: `[total_rects, start_vertex, start_instance]`).
    pub(crate) rect_draw_param: Option<u32>,
    /// 24-byte `[CONSTANT(3 DW), DISPATCH_MESH]` command signature bound to
    /// `self.root` for indirect `RectMode::MeshShader` draws.
    pub(crate) rect_mesh_sig: Option<ID3D12CommandSignature>,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: &'static str,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// Cached compute `USER_GROUP_BASE` `(root_param, dword_index)` for indirect
    /// dispatch, and `Some` when this compute shader requires indirect split clamping
    /// (`!indirect::bounded`). Avoids `Shader::translated()` + linear scan on every
    /// `ExecuteIndirect`.
    pub(crate) group_base: Option<(u32, u32)>,
    pub(crate) indirect_split: Option<(u32, u32)>,
    /// True when consecutive binds with only `Root::Constants` changes can
    /// safely skip descriptor table / root view resolution.
    #[cfg_attr(feature = "diagnostics", allow(dead_code, reason = "diagnostic recording bypasses the fast path"))]
    pub(crate) fast_bind_const_only: bool,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// True for exposure histogram sums (`214cae4f6e1ef745`), which the title
    /// dispatches right after clearing the histograms without a barrier.
    pub(crate) exposure_wait: bool,
    /// Root parameter indices whose RS 1.1 data volatility is static-while-set
    /// (or data-static), derived from the final root signature layout.
    pub(crate) static_data_params: u64,
    /// Root parameter indices bound to ray-tracing acceleration structure SRVs.
    pub(crate) rtas_params: u64,
    /// Cached CB override target for PostFX composite and local-exposure bilateral grid
    /// shaders when Vignette (Dark Edges) is off (`None` for all other pipelines).
    pub(crate) vignette_cb: Option<crate::tonemap::VignetteCbTarget>,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
    /// Phase 2 Native PC SM 6.6 Bindless explicit pipeline metadata (`None` for legacy pipelines).
    #[allow(dead_code)]
    pub(crate) pc_meta: Option<Arc<super::pc_root::PcPassPipelineMeta>>,
    pub(crate) native_plan: super::native_plan::NativePlan,
    pub(crate) native_refusal: std::sync::OnceLock<Option<crate::pc_bindless::emit::Fallback>>,
    pub(crate) first_bind: super::first_bind::FirstBind,
}

static PIPELINE_NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
static INTERN_CALLS: AtomicU64 = AtomicU64::new(0);
static INTERN_UNIQUE: AtomicU64 = AtomicU64::new(0);
static INTERN_WHILE_DRAWING: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MAKING_FOR_A_DRAW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) struct MakingForDraw(bool);

impl MakingForDraw {
    pub(super) fn enter() -> Self {
        Self(MAKING_FOR_A_DRAW.replace(true))
    }
}

impl Drop for MakingForDraw {
    fn drop(&mut self) {
        MAKING_FOR_A_DRAW.set(self.0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InternCounts {
    pub(crate) calls: u64,
    pub(crate) unique: u64,
    pub(crate) while_drawing: u64,
}

pub(crate) fn intern_counts() -> InternCounts {
    let [calls, unique, while_drawing] =
        [&INTERN_CALLS, &INTERN_UNIQUE, &INTERN_WHILE_DRAWING].map(|count| count.load(std::sync::atomic::Ordering::Relaxed));
    InternCounts { calls, unique, while_drawing }
}

pub(super) fn pipeline_name(shaders: &[Arc<Shader>]) -> &'static str {
    intern_pipeline_name(format!("{shaders:?}"))
}

fn intern_pipeline_name(name: impl AsRef<str>) -> &'static str {
    use std::sync::atomic::Ordering::Relaxed;
    INTERN_CALLS.fetch_add(1, Relaxed);
    if MAKING_FOR_A_DRAW.get() {
        INTERN_WHILE_DRAWING.fetch_add(1, Relaxed);
        debug_assert!(false, "a pipeline made for a waiting draw was not named when it was registered");
    }
    let (name, added) = intern_name(&PIPELINE_NAMES, name.as_ref());
    INTERN_UNIQUE.fetch_add(u64::from(added), Relaxed);
    name
}

fn intern_name(names: &Mutex<BTreeSet<&'static str>>, name: &str) -> (&'static str, bool) {
    let known = || names.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&kept) = known().get(name) {
        return (kept, false);
    }
    let made: Box<str> = Box::from(name);
    let mut names = known();
    if let Some(&kept) = names.get(name) {
        return (kept, false);
    }
    let kept: &'static str = Box::leak(made);
    names.insert(kept);
    (kept, true)
}

#[derive(Default)]
struct ParamMasks {
    data: u64,
    rtas: u64,
}

impl ParamMasks {
    fn mark(&mut self, param: u32, rtas: bool) {
        let Some(bit) = 1u64.checked_shl(param) else { return };
        self.data |= bit;
        if rtas {
            self.rtas |= bit;
        }
    }

    fn mark_rtas(&mut self, param: u32) {
        let Some(bit) = 1u64.checked_shl(param) else { return };
        self.rtas |= bit;
    }

    fn root_descriptor(&mut self, param: u32, kind: D3D12_ROOT_PARAMETER_TYPE, flags: D3D12_ROOT_DESCRIPTOR_FLAGS) {
        let static_data = match kind {
            D3D12_ROOT_PARAMETER_TYPE_CBV | D3D12_ROOT_PARAMETER_TYPE_SRV => {
                flags & D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE == D3D12_ROOT_DESCRIPTOR_FLAG_NONE
            }
            D3D12_ROOT_PARAMETER_TYPE_UAV => {
                let explicit = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC
                    | D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
                flags & explicit != D3D12_ROOT_DESCRIPTOR_FLAG_NONE
            }
            _ => false,
        };
        if static_data {
            self.mark(param, false);
        }
    }

    fn table(&mut self, param: u32, kind: D3D12_DESCRIPTOR_RANGE_TYPE, flags: D3D12_DESCRIPTOR_RANGE_FLAGS) {
        let static_data = match kind {
            D3D12_DESCRIPTOR_RANGE_TYPE_SRV | D3D12_DESCRIPTOR_RANGE_TYPE_CBV => {
                flags & D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE == D3D12_DESCRIPTOR_RANGE_FLAG_NONE
            }
            D3D12_DESCRIPTOR_RANGE_TYPE_UAV => {
                let explicit = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC
                    | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
                flags & explicit != D3D12_DESCRIPTOR_RANGE_FLAG_NONE
            }
            _ => false,
        };
        if static_data {
            self.mark(param, false);
        }
    }
}

fn mark_stage_rtas(masks: &mut ParamMasks, stages: &[Stage]) {
    for s in stages {
        for &(slot, param) in &s.root_srvs {
            if larp_shader::emit::sites::is_rtas_slot(slot) {
                masks.mark_rtas(param);
            }
        }
    }
}

fn derive_canonical_param_masks(stages: &[Stage]) -> (u64, u64) {
    let mut masks = ParamMasks::default();
    for s in stages {
        for &(_, param) in &s.flat_tables {
            masks.mark(param, false);
        }
        if let Some(param) = s.layer_constants {
            masks.mark(param, false);
        }
    }
    mark_stage_rtas(&mut masks, stages);
    (masks.data, masks.rtas)
}

fn derive_static_param_masks(stages: &[Stage], params: &[D3D12_ROOT_PARAMETER1]) -> (u64, u64) {
    let mut masks = ParamMasks::default();
    for (idx, p) in params.iter().enumerate() {
        let param = idx as u32;
        match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_CBV
            | D3D12_ROOT_PARAMETER_TYPE_SRV
            | D3D12_ROOT_PARAMETER_TYPE_UAV => {
                // SAFETY: union arm matches ParameterType.
                let flags = unsafe { p.Anonymous.Descriptor.Flags };
                masks.root_descriptor(param, p.ParameterType, flags);
            }
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                // SAFETY: union arm matches ParameterType and descriptor range slice is live.
                let dt = unsafe { p.Anonymous.DescriptorTable };
                if !dt.pDescriptorRanges.is_null() && dt.NumDescriptorRanges > 0 {
                    let slice = unsafe {
                        std::slice::from_raw_parts(dt.pDescriptorRanges, dt.NumDescriptorRanges as usize)
                    };
                    for r in slice {
                        masks.table(param, r.RangeType, r.Flags);
                    }
                }
            }
            _ => {}
        }
    }
    mark_stage_rtas(&mut masks, stages);
    (masks.data, masks.rtas)
}

/// Thread-safe negative fallback cache for mesh pipelines whose shader
/// replacement failed `CreatePipelineState` while the unreplaced translation
/// succeeded. Keyed by `(mesh_hash, pixel_hash, quad, dynamic)` so repeated graphics
/// state variants for the same failing shader pair skip the doomed replacement
/// compile directly instead of retrying ~2.5x per pair or mid-window.
type MeshFallbackKey = (String, Option<String>, bool, bool);

static REFUSED_MESH_REPLACEMENTS: LazyLock<RwLock<HashSet<MeshFallbackKey>>> =
    LazyLock::new(|| RwLock::new(HashSet::new()));

static REFUSED_MESH_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

static REFUSED_MESH_CACHE_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn mesh_fallback_key(
    mesh: Option<&Arc<Shader>>,
    pixel: Option<&Arc<Shader>>,
    quad: bool,
    dynamic: bool,
) -> Option<MeshFallbackKey> {
    let ms = mesh?;
    Some((ms.hash.clone(), pixel.map(|ps| ps.hash.clone()), quad, dynamic))
}

fn is_transient_pso_error(hresult: i32) -> bool {
    const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
    const DXGI_ERROR_DEVICE_REMOVED: i32 = 0x887A_0005u32 as i32;
    const DXGI_ERROR_DEVICE_HUNG: i32 = 0x887A_0006u32 as i32;
    const DXGI_ERROR_DEVICE_RESET: i32 = 0x887A_0007u32 as i32;
    matches!(
        hresult,
        E_OUTOFMEMORY | DXGI_ERROR_DEVICE_REMOVED | DXGI_ERROR_DEVICE_HUNG | DXGI_ERROR_DEVICE_RESET
    )
}

fn is_mesh_replacement_refused(key: &MeshFallbackKey) -> bool {
    if REFUSED_MESH_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let guard = REFUSED_MESH_REPLACEMENTS.read().unwrap_or_else(|e| e.into_inner());
    guard.contains(key)
}

fn record_mesh_replacement_refused(key: MeshFallbackKey) -> bool {
    let mut guard = REFUSED_MESH_REPLACEMENTS.write().unwrap_or_else(|e| e.into_inner());
    let inserted = guard.insert(key);
    if inserted {
        REFUSED_MESH_COUNT.store(guard.len(), std::sync::atomic::Ordering::Release);
    }
    inserted
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

fn warn_compute_unmade(hash: &str, why: &'static str) {
    static SAID: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    if SAID.lock().unwrap_or_else(|e| e.into_inner()).insert(hash.to_owned()) {
        tracing::warn!(shader = hash, why, "pc compute pipeline: none");
    }
}

fn hashed_ray_variant(shaders: &[Arc<Shader>]) -> Option<(u64, crate::shader_cache::pc::PcVariant)> {
    let [compute] = shaders else { return None };
    let program = u64::from_str_radix(&compute.hash, 16).ok()?;
    Some((program, crate::shader_cache::pc::PcVariant::rr_hashed(program)?))
}

fn hashed_or_stock<P>(
    stock_noise: &std::sync::atomic::AtomicU64,
    hashed: Option<crate::shader_cache::pc::PcVariant>,
    resolve: impl Fn(crate::shader_cache::pc::PcVariant) -> Option<P>,
) -> (Option<P>, bool) {
    let made = hashed.and_then(&resolve);
    if made.is_some() {
        return (made, true);
    }
    let stock = resolve(crate::shader_cache::pc::PcVariant::Stock);
    if hashed.is_some() && stock.is_some() {
        stock_noise.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    (stock, false)
}

pub(crate) const MAX_ROOT_SIGNATURE_DWORDS: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RootDataStatic {
    Off,
    AllReadOnly,
}

pub(crate) fn descriptor_range_flags(
    uav: bool,
    slot: u8,
    mode: RootDataStatic,
) -> D3D12_DESCRIPTOR_RANGE_FLAGS {
    if !uav && mode != RootDataStatic::Off && slot == larp_shader::emit::SLOT_TABLES {
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
    } else {
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
    }
}

pub(crate) fn root_descriptor_flags(
    kind: D3D12_ROOT_PARAMETER_TYPE,
    slot: u8,
    mode: RootDataStatic,
) -> D3D12_ROOT_DESCRIPTOR_FLAGS {
    if mode == RootDataStatic::Off || kind == D3D12_ROOT_PARAMETER_TYPE_UAV {
        return D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    }
    if kind == D3D12_ROOT_PARAMETER_TYPE_CBV {
        return D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
    }
    if kind == D3D12_ROOT_PARAMETER_TYPE_SRV {
        if slot == larp_shader::emit::SLOT_MEMORY || larp_shader::emit::sites::is_rtas_slot(slot) {
            return D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
        }
        if slot == larp_shader::emit::SLOT_SHIFTS || slot == larp_shader::emit::SLOT_STRIDES {
            return D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
        }
        if mode == RootDataStatic::AllReadOnly {
            return D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
        }
    }
    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
}

fn hdr_layer_constants(hash: &str) -> bool {
    crate::shader_replace::layer_constants(hash)
        || u64::from_str_radix(hash, 16).is_ok_and(larp_shader::emit::hdr_join::needs_layer_constants)
}

fn hdr_layer_cbv(visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                RegisterSpace: crate::tonemap::LAYER_CONSTANTS_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
            },
        },
        ShaderVisibility: visibility,
    }
}

pub(crate) fn root_signature_dwords(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params
        .iter()
        .map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            D3D12_ROOT_PARAMETER_TYPE_CBV
            | D3D12_ROOT_PARAMETER_TYPE_SRV
            | D3D12_ROOT_PARAMETER_TYPE_UAV => 2,
            _ => 0,
        })
        .sum()
}

fn w42_ps_uldc_preserve() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool_default_off(
        &ON,
        "LARP_W42_PS_ULDC_PRESERVE",
        "preserve pixel flat tables on >64 DWORD graphics roots",
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootBudgetRetry {
    DropPromo,
    DropNonPixelFlat,
    DropAllFlat,
}

impl RootBudgetRetry {
    fn next(
        params: &[D3D12_ROOT_PARAMETER1],
        dwords: u32,
        previous: Option<Self>,
        preserve_pixel_flat: bool,
    ) -> Option<Self> {
        if dwords <= MAX_ROOT_SIGNATURE_DWORDS || previous == Some(Self::DropAllFlat) {
            return None;
        }
        let mut any_promo = false;
        let mut pixel_flat = false;
        let mut non_pixel_flat = false;
        for p in params {
            if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_CBV {
                // SAFETY: A root CBV uses the Descriptor member.
                let space = unsafe { p.Anonymous.Descriptor.RegisterSpace };
                if space == larp_shader::emit::PROMO_CBV_SPACE {
                    any_promo = true;
                } else if space == larp_shader::emit::FLAT_TABLE_SPACE {
                    if p.ShaderVisibility == D3D12_SHADER_VISIBILITY_PIXEL {
                        pixel_flat = true;
                    } else {
                        non_pixel_flat = true;
                    }
                }
            }
        }
        if previous.is_none() && any_promo {
            Some(Self::DropPromo)
        } else if preserve_pixel_flat
            && pixel_flat
            && non_pixel_flat
            && previous != Some(Self::DropNonPixelFlat)
        {
            Some(Self::DropNonPixelFlat)
        } else if pixel_flat || non_pixel_flat {
            Some(Self::DropAllFlat)
        } else {
            None
        }
    }

    fn retranslate(self, visibility: D3D12_SHADER_VISIBILITY, flat: bool, promo: bool) -> bool {
        match self {
            Self::DropPromo => promo,
            Self::DropNonPixelFlat => visibility != D3D12_SHADER_VISIBILITY_PIXEL && flat,
            Self::DropAllFlat => flat || promo,
        }
    }
}

pub(crate) fn hash_root_blob(bytes: &[u8]) -> [u64; 2] {
    let h = blake3::hash(bytes);
    let b = h.as_bytes();
    [
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
    ]
}

impl HostPipeline {
    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn masks_quad(&self) -> bool {
        self.quad_stage || self.stages.iter().any(|stage| stage.quad)
    }

    /// Returns the Phase 2 Native PC Bindless pipeline metadata when built under the universal 31-DWORD root.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn pc_meta(&self) -> Option<&super::pc_root::PcPassPipelineMeta> {
        self.pc_meta.as_deref()
    }

    /// Whether this pipeline uses the single canonical 31-DWORD universal PC root signature.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_pc_bindless(&self) -> bool {
        self.pc_meta.is_some()
    }

    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        Self::named(pipeline_name(shaders), shaders, g, quad)
    }

    pub(super) fn named(
        pipeline_name: &'static str, shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool,
    ) -> Option<HostPipeline> {
        Self::make_with_zero_gs(pipeline_name, shaders, g, quad, true)
    }

    pub(crate) fn make_with_zero_gs(
        pipeline_name: &'static str,
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        allow_zero_gs: bool,
    ) -> Option<HostPipeline> {
        let policy = if allow_zero_gs {
            Some(zero_gs_rect_policy())
        } else {
            None
        };
        let dynamic = g.is_some_and(|g| g.host_raster(true).1.is_some()) && host()?.dynamic_depth_bias;
        let made = Self::build(pipeline_name, shaders, g, quad, dynamic, false, true, policy);
        if dynamic && made.is_none() && !super::blobs::passed_over() && !super::blobs::is_cached_only() {
            return Self::build(pipeline_name, shaders, g, quad, false, false, true, policy);
        }
        made
    }

    pub(super) fn distant_current(pipeline_name: &'static str, shaders: &[Arc<Shader>]) -> Option<Self> {
        if crate::pc_bindless::cut_mode().is_none() {
            return None;
        }
        Self::build_pc(pipeline_name, shaders, None, false, false, None, Some(crate::shader_cache::pc::PcVariant::RrDistantCurrent))
    }

    fn build_pc(
        pipeline_name: &'static str,
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        dynamic: bool,
        rect_policy: Option<ZeroGsRectPolicy>,
        variant: Option<crate::shader_cache::pc::PcVariant>,
    ) -> Option<HostPipeline> {
        use super::pc_build;
        use crate::shader_cache::pc::PcVariant;
        use larp_shader_abi::pc::{PC_INLINE_GROUP_X_BASE_DWORD, PcPipelineFamily, PcRootOrdinal};
        let host = host()?;
        let (family, ordered) = match pc_build::ordered(shaders) {
            Ok(ordered) => ordered,
            Err(error) => {
                tracing::warn!(%error, ?shaders, "pc pipeline: refused");
                return None;
            }
        };
        if family == PcPipelineFamily::Mesh && !host.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        if quad && family == PcPipelineFamily::Compute {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        let policies = pc_build::PcPolicies::current(host.mesh_shaders());
        let root = match super::pc_root::universal_pc_root(&host.device) {
            Ok(root) => root,
            Err(error) => {
                tracing::warn!(?error, ?shaders, "pc pipeline: no universal root");
                return None;
            }
        };
        let pc_stages = |pass: &pc_build::PcPass| -> Vec<Stage> {
            ordered
                .iter()
                .zip(&pass.shaders)
                .map(|(shader, pc)| Stage {
                    quad: quad && shader.stage == "pixel",
                    ..pc_build::stage(shader, pc, &pass.meta)
                })
                .collect()
        };
        let quad_pass = |pass: Arc<pc_build::PcPass>| -> Option<(Arc<pc_build::PcPass>, PcQuad)> {
            if !quad {
                return Some((pass, PcQuad::Off));
            }
            match pc_build::resolve_quad(&ordered, family, &pass, |key| pc_build::resolve(&ordered, key, &policies))? {
                pc_build::PcQuadPass::Title(masked) => Some((Arc::new(masked), PcQuad::Title)),
                pc_build::PcQuadPass::Generated(ps) => Some((pass, PcQuad::Generated(ps))),
            }
        };
        let rectangles = g.is_some_and(|g| g.topology.0 == RECTANGLES);
        let request = rect_policy.filter(|_| rectangles).map(|policy| pc_build::PcRectRequest {
            policy,
            auto_zero_gs: larp_shader::emit::auto_zero_gs(),
            rect_list: std::env::var_os("LARP_ZERO_GS_RECT").is_some(),
            mesh_rects: mesh_rects_ready(host),
        });
        for (variant, mode) in pc_build::rect_candidates(family, request) {
            let key = pc_build::pass_key(family, &ordered, variant);
            let Some(pass) = pc_build::probe(&ordered, key, &policies) else {
                continue;
            };
            let expanded = matches!(variant, PcVariant::RectExpand | PcVariant::RectExpandVertexBuffer);
            let Some((pass, quad)) = quad_pass(pass) else {
                continue;
            };
            if expanded && !zero_gs_ps_compatible(pass.dxil(0), quad.pixel(&pass)) {
                continue;
            }
            let rect = PcRect { mode, gs: None, quad: &quad };
            if let Some(made) = Self::build_pc_graphics(pipeline_name, shaders, g, dynamic, &pass, root.clone(), pc_stages(&pass), rect) {
                return Some(made);
            }
        }
        let hashed = hashed_ray_variant(&ordered);
        let fallback = hashed.map_or(&crate::rrhit::RR_HASHED_FALLBACK, |(program, _)| crate::rrhit::hashed_fallbacks(program));
        let resolve = |variant| pc_build::resolve(&ordered, pc_build::pass_key(family, &ordered, variant), &policies);
        let (pass, traces_hashed_rays) = match variant {
            Some(variant) => (resolve(variant), false),
            None => hashed_or_stock(fallback, hashed.map(|(_, variant)| variant), resolve),
        };
        if hashed.is_some() && !traces_hashed_rays {
            tracing::warn!(shader = %ordered[0].hash, "RR hashed-ray pipeline unavailable");
        }
        let Some(pass) = pass else {
            if family == PcPipelineFamily::Compute {
                warn_compute_unmade(&ordered[0].hash, "no PC build of its pass");
            }
            return None;
        };
        if family != PcPipelineFamily::Compute {
            let Some((pass, quad)) = quad_pass(pass) else {
                return refuse("a quad mask variant whose masked pixel stage is unavailable", shaders);
            };
            let gs = if rectangles && family == PcPipelineFamily::Graphics {
                rect_gs_stage(pass.dxil(0), quad.pixel(&pass), &shaders)
            } else {
                None
            };
            if gs.is_some() {
                tracing::warn!(?shaders, "pc pipeline: rectangle list falls back to a geometry shader");
                let rect = PcRect { mode: RectMode::GeometryShader, gs, quad: &quad };
                let made = Self::build_pc_graphics(pipeline_name, shaders, g, dynamic, &pass, root.clone(), pc_stages(&pass), rect);
                if made.is_some() || super::blobs::passed_over() {
                    return made;
                }
            }
            let rect = PcRect { mode: RectMode::None, gs: None, quad: &quad };
            return Self::build_pc_graphics(pipeline_name, shaders, g, dynamic, &pass, root, pc_stages(&pass), rect);
        }
        let stages = pc_stages(&pass);
        let pso = match compute_pipeline(&host.device, &root, pc_code(pass.dxil(0)), &pass.blob_name("compute", ""), pass.native()) {
            Ok(pso) => pso,
            Err(_) if super::blobs::passed_over() => {
                warn_compute_unmade(&ordered[0].hash, "its driver blob was passed over");
                return None;
            }
            Err(error) => {
                tracing::warn!(%error, ?shaders, "pc pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        if traces_hashed_rays {
            tracing::info!(shader = %ordered[0].hash, "RR hashed-ray pipeline made");
        }
        crate::host::name(&pso, || format!("{shaders:?}"));
        let group_base = (PcRootOrdinal::InlineConstants.as_u32(), PC_INLINE_GROUP_X_BASE_DWORD);
        let unbounded = stages.first().is_some_and(|stage| crate::indirect::bounded(&stage.shader.hash).is_none());
        Some(HostPipeline {
            writes_stencil: false,
            premultiplied_over: false,
            depth_bias: None,
            _shared_shadow: None,
            compute: true,
            mesh: false,
            pso,
            root,
            stages,
            uber: None,
            gfx_canon: false,
            t4_shader_facts: Default::default(),
            slots: 0,
            inputs: Vec::new(),
            rects: RectMode::None,
            rect_draw_param: None,
            rect_mesh_sig: None,
            name: pipeline_name,
            state: String::new(),
            samples: 1,
            sample_mask: u32::MAX,
            group_base: Some(group_base),
            indirect_split: Some(group_base).filter(|_| unbounded),
            fast_bind_const_only: false,
            quad_stage: false,
            exposure_wait: shaders.iter().any(|s| s.hash == "214cae4f6e1ef745"),
            static_data_params: super::pc_root::PC_BANK_PARAMS,
            rtas_params: 0,
            vignette_cb: None,
            card_name: std::sync::OnceLock::new(),
            pc_meta: Some(pass.meta.clone()),
            native_plan: super::native_plan::NativePlan::new(&pass.meta),
            native_refusal: std::sync::OnceLock::new(),
            first_bind: Default::default(),
        })
    }

    fn build_pc_graphics(
        pipeline_name: &'static str,
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        dynamic: bool,
        pass: &super::pc_build::PcPass,
        root: ID3D12RootSignature,
        stages: Vec<Stage>,
        rect: PcRect<'_>,
    ) -> Option<HostPipeline> {
        let host = host()?;
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let mesh_family = pass.key.family == larp_shader_abi::pc::PcPipelineFamily::Mesh;
        let rect_mesh = rect.mode == RectMode::MeshShader;
        let rect_mesh_sig = if rect_mesh {
            Some(super::pc_root::create_pc_rect_mesh_signature(&host.device, &root)?)
        } else {
            None
        };
        let input_layout = !mesh_family && rect.mode.uses_input_layout();
        let vertex = pc_code(pass.dxil(0));
        let pixel = pc_code(rect.quad.pixel(pass).unwrap_or_default());
        let depth_bounds = g.depth_bounds && host.depth_bounds();
        let (raster, depth_bias) = g.host_raster(dynamic);
        let mut state = g.describe_raster(raster);
        let flags = if depth_bias.is_some() {
            state.push_str(" dynamic depth bias");
            D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS
        } else {
            D3D12_PIPELINE_STATE_FLAG_NONE
        };
        if depth_bounds {
            state.push_str(" depth bounds");
        }
        let sample_mask = if rect.quad.masks() { u32::MAX } else { g.sample_mask };
        if rect.quad.masks() {
            state.push_str(" quad mask");
        }
        if let Some(ps) = rect.quad.generated() {
            state.push_str(&format!(" {}", &blake3::hash(ps).to_hex()[..16]));
        }
        let made = if mesh_family {
            let kind = if rect_mesh { "mesh rectangles" } else { "mesh triangles" };
            let name = pass.blob_name(kind, &state);
            shadow_pipeline(&name, depth_bias.is_some(), || {
                mesh_pipeline(&host.device, &root, vertex, pixel, g, raster, flags, sample_mask, depth_bounds, &name)
            })
        } else {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: vertex,
                PS: pixel,
                GS: rect.gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }),
                BlendState: host_blend(&g.blend, &g.targets),
                SampleMask: sample_mask,
                RasterizerState: raster,
                Flags: flags,
                DepthStencilState: g.depth,
                InputLayout: if input_layout {
                    D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: g.inputs.as_ptr(), NumElements: g.inputs.len() as u32 }
                } else {
                    D3D12_INPUT_LAYOUT_DESC::default()
                },
                IBStripCutValue: g.strip_cut,
                PrimitiveTopologyType: match g.topology.0 {
                    RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    _ => g.topology,
                },
                NumRenderTargets: g.targets.NumRenderTargets,
                RTVFormats: g.targets.RTFormats,
                DSVFormat: g.depth_format,
                SampleDesc: g.samples,
                ..Default::default()
            };
            let kind = match rect.mode {
                RectMode::GeometryShader => "graphics rectangles",
                RectMode::ExpandTriangles => "graphics rectangles zero-gs",
                RectMode::ExpandVertexBuffer => "graphics rectangles vertex buffer",
                RectMode::None | RectMode::MeshShader => "graphics",
            };
            let name = pass.blob_name(kind, &state);
            shadow_pipeline(&name, depth_bias.is_some(), || {
                if depth_bounds {
                    return graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name);
                }
                super::blobs::pipeline(
                    &name,
                    "graphics",
                    |cached| unsafe {
                        host.device.CreateGraphicsPipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                    },
                )
            })
        };
        let (pso, shared) = match made {
            Ok(made) => made,
            Err(_) if super::blobs::passed_over() => return None,
            Err(error) => {
                tracing::warn!(%error, ?shaders, rects = ?rect.mode, "pc pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        crate::host::name(&pso, || format!("{shaders:?}"));
        Some(HostPipeline {
            writes_stencil: depth_writes_stencil(&g.depth),
            premultiplied_over: premultiplied_over(&g.blend, &g.targets, g.samples),
            depth_bias,
            _shared_shadow: shared,
            compute: false,
            mesh: mesh_family && !rect_mesh,
            pso,
            root,
            stages,
            uber: None,
            gfx_canon: false,
            t4_shader_facts: Default::default(),
            slots: if input_layout { g.slots() } else { 0 },
            inputs: if input_layout { g.elements() } else { Vec::new() },
            rects: rect.mode,
            rect_draw_param: rect_mesh.then_some(super::pc_root::PC_RECT_DRAW_ROOT_ORDINAL),
            rect_mesh_sig,
            name: pipeline_name,
            state,
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            group_base: None,
            indirect_split: None,
            fast_bind_const_only: false,
            quad_stage: rect.quad.generated().is_some(),
            exposure_wait: false,
            static_data_params: super::pc_root::PC_BANK_PARAMS,
            rtas_params: 0,
            vignette_cb: None,
            card_name: std::sync::OnceLock::new(),
            pc_meta: Some(pass.meta.clone()),
            native_plan: super::native_plan::NativePlan::new(&pass.meta),
            native_refusal: std::sync::OnceLock::new(),
            first_bind: Default::default(),
        })
    }

    fn build(
        pipeline_name: &'static str,
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        dynamic: bool,
        fallback: bool,
        try_gfx_canon: bool,
        rect_policy: Option<ZeroGsRectPolicy>,
    ) -> Option<HostPipeline> {
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        if crate::pc_bindless::cut_mode().is_some() && !fallback {
            let made = Self::build_pc(pipeline_name, shaders, g, quad, dynamic, rect_policy, None);
            let legacy = crate::pc_bindless::identity_mode() && !dynamic && !super::blobs::passed_over() && !super::blobs::is_cached_only();
            if made.is_some() || !legacy {
                return made;
            }
            tracing::info!(?shaders, "pc pipeline: none, the pass keeps its legacy pipeline");
        }
        if let Some((program, _)) = hashed_ray_variant(shaders) {
            crate::rrhit::hashed_fallbacks(program).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let pixel = find("pixel");
        let mesh_key = if !fallback && mesh.is_some() {
            if REFUSED_MESH_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
                mesh_fallback_key(mesh, pixel, quad, dynamic)
            } else {
                None
            }
        } else {
            None
        };
        let fallback = if !fallback
            && let Some(ref key) = mesh_key
            && is_mesh_replacement_refused(key)
        {
            let hits = REFUSED_MESH_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            tracing::debug!(
                ?shaders,
                cache_hits = hits,
                "host mesh pipeline: skipping known-refused shader replacement via negative fallback cache"
            );
            true
        } else {
            fallback
        };
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        #[cfg_attr(not(feature = "runtime-shader-compiler"), allow(unused_mut))]
        let mut stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        fn translation(s: &Shader, quad: bool, fallback: bool) -> Option<&Translated> {
            if super::blobs::is_cached_only() {
                return if quad {
                    s.quad.get()?.as_deref()
                } else if fallback {
                    s.unreplaced.get()?.as_deref()
                } else {
                    s.translated.get()?.as_deref()
                };
            }
            if quad {
                s.quad_translated()
            } else if fallback {
                s.unreplaced_translated()
            } else {
                s.translated()
            }
        }
        let mut can_fallback = false;
        for &(s, _, quad) in &stages {
            let t = translation(s, quad, fallback)?;
            if !fallback && !quad && t.replaced {
                can_fallback = true;
            }
        }
        // Pre-PSO inter-stage 16-bit/32-bit signature linkage check: avoids a
        // wasted CreatePipelineState E_INVALIDARG if a replacement ever disagrees
        // with a translated partner stage (e.g. if W6-MESH-F16-INTRINSIC-SRAM=0).
        if !fallback && can_fallback && compute.is_none() && stages.len() >= 2 {
            for pair in stages.windows(2) {
                let prod = translation(pair[0].0, pair[0].2, false)?;
                let cons = translation(pair[1].0, pair[1].2, false)?;
                let matched = prod.dxil_bytes(pair[0].0).zip(cons.dxil_bytes(pair[1].0)).is_some_and(|(prod, cons)| {
                    crate::shader_replace::stages_link_compatible(&prod, &cons)
                });
                if !matched {
                    tracing::warn!(
                        ?shaders,
                        "host pipeline: stage signature width mismatch with shader replacement, using translation"
                    );
                    return Self::build(pipeline_name, shaders, g, quad, dynamic, true, try_gfx_canon, rect_policy);
                }
            }
        }
        if compute.is_none() && g.is_none() {
            return refuse("graphics state not kept (plain description)", shaders);
        }
        let host = host()?;
        // System root SRVs bound to the same GPU VA in every stage (the heap's
        // shifts/strides tables and the title-memory directory): when both
        // stages of a graphics pipeline declare one, share a single root
        // parameter (`SHADER_VISIBILITY_ALL`, bounded by the `DENY_*` flags) to
        // shrink the root signature and skip duplicate root-view binds.
        let is_shared_sys_srv = |slot: u8| {
            slot == larp_shader::emit::SLOT_SHIFTS
                || slot == larp_shader::emit::SLOT_STRIDES
                || slot == larp_shader::emit::SLOT_MEMORY
        };
        let mut shared_sys_srvs: Vec<(u8, u32)> = Vec::new();

        let bank0 = super::cs_canon::cs_bank0();
        let cs_canon_on = bank0.s23() || bank0.single_root() || super::cs_canon::cs_canon_root_env_enabled();
        let cs_single_root = bank0.single_root();
        let mut specialized_stages: Vec<Option<Arc<Translated>>> = vec![None; stages.len()];
        let mut rect_mode_target = RectMode::None;
        if compute.is_none()
            && mesh.is_none()
            && g.is_some_and(|g| g.topology.0 == RECTANGLES)
            && let Some(policy) = rect_policy
            && policy != ZeroGsRectPolicy::Off
        {
            let (vs_shader, _, _) = stages[0];
            let vs_live = translation(vs_shader, false, fallback);
            let vs_replaced = vs_live.is_some_and(|t| t.replaced);
            let ps_dxil = stages.get(1).and_then(|&(ps, _, q)| {
                translation(ps, q, fallback).and_then(|t| t.dxil_bytes(ps))
            });
            let ps_slice = ps_dxil.as_deref();
            if !fallback
                && !vs_replaced
                && larp_shader::emit::auto_zero_gs()
                && let Some((vs_exp, plan)) = vs_shader.rect_expanded_translated()
                && let Some(exp_dxil) = vs_exp.dxil_bytes(vs_shader)
                && zero_gs_ps_compatible(&exp_dxil, ps_slice)
            {
                if plan.expands_in_vs() {
                    specialized_stages[0] = Some(vs_exp);
                    rect_mode_target = RectMode::ExpandTriangles;
                } else if plan == larp_shader::emit::RectVsPlan::AffineVertexBuffer {
                    rect_mode_target = RectMode::ExpandVertexBuffer;
                }
            }
            #[cfg(feature = "runtime-shader-compiler")]
            if rect_mode_target == RectMode::None
                && std::env::var_os("LARP_ZERO_GS_RECT").is_some()
                && let Some(vs_dxil) = vs_live.filter(|t| !t.replaced).and_then(|t| t.dxil_bytes(vs_shader))
            {
                let try_ms = policy == ZeroGsRectPolicy::MeshShader
                    && host.mesh_shaders()
                    && host.wave_lane_count_min() >= 32;
                if try_ms
                    && larp_shader::emit::vs_dxil_zero_gs_eligible(
                        &vs_dxil,
                        ps_slice,
                        larp_shader::emit::RectTransform::MeshShader,
                    )
                    && let Some(ms_t) = vs_shader.translated_rect(
                        ps_slice,
                        larp_shader::emit::RectTransform::MeshShader,
                    )
                {
                    specialized_stages[0] = Some(ms_t);
                    stages[0].1 = D3D12_SHADER_VISIBILITY_MESH;
                    rect_mode_target = RectMode::MeshShader;
                } else if larp_shader::emit::vs_dxil_zero_gs_eligible(
                    &vs_dxil,
                    ps_slice,
                    larp_shader::emit::RectTransform::ExpandTriangles,
                ) && let Some(vs_t) = vs_shader.translated_rect(
                    ps_slice,
                    larp_shader::emit::RectTransform::ExpandTriangles,
                ) {
                    specialized_stages[0] = Some(vs_t);
                    rect_mode_target = RectMode::ExpandTriangles;
                }
            }
        }
        let next_rect_fallback = match rect_mode_target {
            RectMode::MeshShader => Some(ZeroGsRectPolicy::ExpandTriangles),
            RectMode::ExpandTriangles | RectMode::ExpandVertexBuffer | RectMode::GeometryShader | RectMode::None => None,
        };
        fn resolve_stage<'a>(
            stages: &'a [(&'a Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
            spec: &'a [Option<Arc<Translated>>],
            i: usize,
            fallback: bool,
        ) -> Option<&'a Translated> {
            if let Some(s) = spec.get(i).and_then(|o| o.as_deref()) {
                return Some(s);
            }
            stages.get(i).and_then(|&(s, _, q)| translation(s, q, fallback))
        }

        let uses_nvapi = |shader: &Shader, translated: &Translated| -> Option<bool> {
            if compute.is_none() || !larp_shader::emit::sites::nvapi_op98() { return Some(false) }
            Some(larp_shader::emit::uses_nvapi_op98(&translated.dxil_bytes(shader)?))
        };
        let mut bound = Vec::with_capacity(stages.len());
        let mut places = Vec::new();
        let mut rect_draw_param: Option<u32> = None;
        let mut canon_made: Option<(ID3D12RootSignature, Arc<[u8]>)> = None;
        let aniso16 = super::samplers::aniso16_enabled();
        let mut gfx_canon = false;
        let has_layer_constants = stages
            .iter()
            .any(|(s, _, _)| hdr_layer_constants(&s.hash));
        let hdr_mode = stages.iter().find_map(|(shader, _, _)| {
            u64::from_str_radix(&shader.hash, 16).ok().and_then(larp_shader::emit::hdr_join::cache_tag)
        });
        if try_gfx_canon
            && !has_layer_constants
            && compute.is_none()
            && !quad
            && g.is_some_and(|g| g.topology.0 != RECTANGLES)
            && super::gfx_canon::unified_root()
        {
            let mut hosts = Vec::with_capacity(stages.len());
            for (i, &(_, visibility, _)) in stages.iter().enumerate() {
                let translated = resolve_stage(&stages, &specialized_stages, i, fallback)?;
                hosts.push((&translated.host, visibility, translated.replaced));
            }
            if let Ok(mapped) = super::gfx_canon::try_map(&hosts, true) {
                let (params, _ranges) = super::gfx_canon::desc(mapped.kind, RootDataStatic::Off);
                let flags = root_flags(false, mapped.kind.mesh(), true, !mapped.kind.mesh(), host.mesh_shaders());
                let samplers = super::gfx_canon::shared_samplers(aniso16);
                if let Ok(root) = root_signature(&host.device, &params, &samplers, flags) {
                    places = super::samplers::places(&host.device, &super::cs_canon::title_static_samplers(aniso16));
                    for (i, mapped) in mapped.stages.into_iter().enumerate() {
                        let (shader, _, quad) = stages[i];
                        let translated = resolve_stage(&stages, &specialized_stages, i, fallback)?;
                        let t = &translated.host;
                        bound.push(Stage {
                            shader: shader.clone(),
                            user_data: mapped.user_data,
                            const_user_data: t.user_data.iter()
                                .filter(|u| u.root == larp_shader::native::RootType::Constants)
                                .map(|u| (u.index, u.slot, u.dword))
                                .collect(),
                            root_cbvs: Vec::new(),
                            flat_tables: mapped.flat_tables,
                            promo_cbvs: mapped.promo_cbvs,
                            static_views: mapped.static_views,
                            static_views_param: mapped.static_views_param,
                            promo_window: t.user_data.iter().any(|u| {
                                u.root == larp_shader::native::RootType::Other(larp_shader::emit::USER_PROMO_DELTAS_WIDE)
                            }),
                            canon_unused_cbvs: mapped.unused_cbv_params,
                            root_srvs: mapped.root_srvs,
                            root_uavs: Vec::new(),
                            walks_listed: u64::from_str_radix(&shader.hash, 16).is_ok_and(walks_listed),
                            heap_structures: uses_heap_structures(&shader.hash, translated.replaced, &t.root_srvs),
                            quad,
                            layer_constants: None,
                            nvapi_extn_param: None,
                            fallback,
                            specialized: specialized_stages[i].clone(),
                            plan: Plan::of(translated),
                        });
                    }
                    canon_made = Some(root);
                    gfx_canon = true;
                }
            }
        }

        if !has_layer_constants && cs_canon_on && compute.is_some() && stages.len() == 1 {
            let (shader, _, quad) = stages[0];
            let translated = resolve_stage(&stages, &specialized_stages, 0, fallback)?;
            let t = &translated.host;
            let native = uses_nvapi(shader, translated)?;
            let global = cs_single_root && super::cs_canon::global_title_eligible(t, translated.replaced);
            let (promoted_samplers, mapped) = if global {
                (super::cs_canon::title_static_samplers(aniso16), super::cs_canon::map_compute_stage_global(t, native))
            } else {
                let (registers, promoted) = super::cs_canon::declared_static_samplers(t, aniso16);
                let mapped = super::cs_canon::map_compute_stage_with_samplers(t, &registers, &promoted, native);
                (promoted, mapped)
            };
            let root_key = |key: super::cs_canon::CsCanonKey| {
                if global {
                    super::cs_canon::CsCanonRootKey::GlobalTitle {
                        kind: key.kind,
                        nvapi_extn: key.nvapi_extn,
                        root_data: RootDataStatic::Off,
                        aniso16,
                    }
                } else {
                    super::cs_canon::CsCanonRootKey::Keyed(key, RootDataStatic::Off)
                }
            };
            match mapped.map(|mapped| (root_key(mapped.key.clone()), mapped)) {
                Ok((key, mapped)) => match key.blob() {
                    Ok((bytes, _hash)) => match key.root(&host.device, &bytes) {
                        Ok(root) => {
                            places = super::samplers::places(&host.device, &promoted_samplers);
                            let promo_window = t.user_data.iter().any(|u| {
                                u.root == larp_shader::RootType::Other(larp_shader::emit::USER_PROMO_DELTAS_WIDE)
                            });
                            bound.push(Stage {
                                shader: shader.clone(),
                                user_data: mapped.user_data,
                                const_user_data: t
                                    .user_data
                                    .iter()
                                    .filter(|u| u.root == larp_shader::native::RootType::Constants)
                                    .map(|u| (u.index, u.slot, u.dword))
                                    .collect(),
                                root_cbvs: Vec::new(),
                                flat_tables: mapped.flat_tables,
                                promo_cbvs: mapped.promo_cbvs,
                                static_views: mapped.static_views,
                                static_views_param: mapped.static_views_param,
                                promo_window,
                                canon_unused_cbvs: mapped.unused_cbv_params,
                                root_srvs: mapped.root_srvs,
                                root_uavs: mapped.root_uavs,
                                walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                                    && u64::from_str_radix(&shader.hash, 16).is_ok_and(walks_listed),
                                heap_structures: uses_heap_structures(&shader.hash, translated.replaced, &t.root_srvs),
                                quad,
                                layer_constants: None,
                                nvapi_extn_param: mapped.nvapi_extn_param,
                                fallback,
                                specialized: specialized_stages[0].clone(),
                                plan: Plan::of(translated),
                            });
                            super::cs_canon::record_hit(key.kind());
                            canon_made = Some((root, Arc::<[u8]>::from(bytes)));
                        }
                        Err(e) => {
                            super::cs_canon::record_fallback();
                            tracing::warn!(error = %e, ?shaders, ?key, "cs_canon root signature: create failed, falling back to bespoke");
                        }
                    },
                    Err(e) => {
                        super::cs_canon::record_fallback();
                        tracing::warn!(error = %e, ?shaders, ?key, "cs_canon root signature: serialize failed, falling back to bespoke");
                    }
                },
                Err(reason) => {
                    let _ = reason;
                    super::cs_canon::record_fallback();
                }
            }
        }

        let (root, root_blob, static_data_params, rtas_params) = if let Some((root, root_blob)) = canon_made {
            let (static_data_params, rtas_params) = derive_canonical_param_masks(&bound);
            (root, root_blob, static_data_params, rtas_params)
        } else {
            // The root signature the translated shaders' bindings define.
            let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
            // The ranges table parameters point at, alive until the root
            // signature is made.
            let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
            let mut samplers = Vec::new();
            // Rebuild once per fallback: promo, non-pixel flat tables, then all flat tables.
            let mut previous_retry = None;
            loop {
                params.clear();
                ranges.clear();
                samplers.clear();
                bound.clear();
                rect_draw_param = None;
                places.clear();
                shared_sys_srvs.clear();
                let both_use_sys_srv = |slot: u8| {
                    compute.is_none()
                        && stages.len() >= 2
                        && is_shared_sys_srv(slot)
                        && (0..stages.len()).all(|i| {
                            resolve_stage(&stages, &specialized_stages, i, fallback)
                                .is_some_and(|tr| tr.host.root_srvs.contains(&slot))
                        })
                };
                for (i, &(shader, visibility, quad)) in stages.iter().enumerate() {
                    let translated = resolve_stage(&stages, &specialized_stages, i, fallback)?;
                    let t = &translated.host;
                    let promo_window = t.user_data.iter().any(|u| {
                        u.root == larp_shader::RootType::Other(larp_shader::emit::USER_PROMO_DELTAS_WIDE)
                    });
                    let mut stage = Stage {
                        shader: shader.clone(),
                        user_data: None,
                        const_user_data: t
                            .user_data
                            .iter()
                            .filter(|u| u.root == larp_shader::native::RootType::Constants)
                            .map(|u| (u.index, u.slot, u.dword))
                            .collect(),
                        root_cbvs: Vec::new(),
                        flat_tables: Vec::new(),
                        promo_cbvs: Vec::new(),
                        static_views: Vec::new(),
                        static_views_param: None,
                        promo_window,
                        canon_unused_cbvs: Vec::new(),
                        root_srvs: Vec::new(),
                        root_uavs: Vec::new(),
                        walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                            && u64::from_str_radix(&shader.hash, 16).is_ok_and(walks_listed),
                        heap_structures: uses_heap_structures(&shader.hash, translated.replaced, &t.root_srvs),
                        quad,
                        layer_constants: None,
                        nvapi_extn_param: None,
                        fallback,
                        specialized: specialized_stages[i].clone(),
                        plan: Plan::of(translated),
                    };
                    if uses_nvapi(shader, translated)? {
                        stage.nvapi_extn_param = Some(params.len() as u32);
                        super::cs_canon::push_nvapi_table(&mut params, &mut ranges, visibility);
                    }
                    if hdr_layer_constants(&shader.hash) {
                        stage.layer_constants = Some(params.len() as u32);
                        params.push(hdr_layer_cbv(visibility));
                    }
                    if i == 0 && rect_mode_target == RectMode::MeshShader {
                        rect_draw_param = Some(params.len() as u32);
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Constants: D3D12_ROOT_CONSTANTS {
                                    ShaderRegister: larp_shader::emit::RECT_DRAW_REGISTER,
                                    RegisterSpace: larp_shader::emit::RECT_DRAW_SPACE,
                                    Num32BitValues: larp_shader::emit::RECT_DRAW_DWORDS,
                                },
                            },
                            ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
                        });
                    }
                    let dwords = t.user_data_dwords();
                    if dwords > 0 {
                        stage.user_data = Some((params.len() as u32, dwords));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Constants: D3D12_ROOT_CONSTANTS {
                                    ShaderRegister: 0,
                                    RegisterSpace: USER_DATA_SPACE,
                                    Num32BitValues: dwords,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                    }
                    for (slots, kind, out) in [
                        (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV, &mut stage.root_cbvs),
                        (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV, &mut stage.root_srvs),
                        (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV, &mut stage.root_uavs),
                    ] {
                        for &slot in slots {
                            let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                            let tabled = if uav {
                                !(slot == larp_shader::emit::SLOT_FAULTS
                                    || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                                    || crate::rt::is_positions_slot(slot))
                            } else {
                                kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
                            };
                            if tabled {
                                let range_flags = if uav {
                                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                                } else {
                                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                };
                                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                                    RangeType: if uav {
                                        D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                    } else {
                                        D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                                    },
                                    NumDescriptors: 1,
                                    BaseShaderRegister: u32::from(slot),
                                    RegisterSpace: ROOT_CBV_SPACE,
                                    Flags: range_flags,
                                    OffsetInDescriptorsFromTableStart: 0,
                                }));
                                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                                out.push((slot, params.len() as u32));
                                params.push(D3D12_ROOT_PARAMETER1 {
                                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                            NumDescriptorRanges: 1,
                                            pDescriptorRanges: range,
                                        },
                                    },
                                    ShaderVisibility: visibility,
                                });
                            } else if kind == D3D12_ROOT_PARAMETER_TYPE_SRV && both_use_sys_srv(slot) {
                                let param = match shared_sys_srvs.iter().find(|&&(s, _)| s == slot) {
                                    Some(&(_, p)) => p,
                                    None => {
                                        let p = params.len() as u32;
                                        shared_sys_srvs.push((slot, p));
                                        params.push(D3D12_ROOT_PARAMETER1 {
                                            ParameterType: kind,
                                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                                    ShaderRegister: u32::from(slot),
                                                    RegisterSpace: ROOT_CBV_SPACE,
                                                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                                },
                                            },
                                            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                                        });
                                        p
                                    }
                                };
                                out.push((slot, param));
                            } else {
                                out.push((slot, params.len() as u32));
                                let desc_flags = if kind == D3D12_ROOT_PARAMETER_TYPE_SRV
                                    && larp_shader::emit::sites::is_rtas_slot(slot)
                                {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                } else {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                                };
                                params.push(D3D12_ROOT_PARAMETER1 {
                                    ParameterType: kind,
                                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                            ShaderRegister: u32::from(slot),
                                            RegisterSpace: ROOT_CBV_SPACE,
                                            Flags: desc_flags,
                                        },
                                    },
                                    ShaderVisibility: visibility,
                                });
                            }
                        }
                    }
                    for &(slot, _) in &t.flat_tables {
                        stage.flat_tables.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                    ShaderRegister: u32::from(slot),
                                    RegisterSpace: larp_shader::emit::FLAT_TABLE_SPACE,
                                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                    }
                    let stage_cap = larp_shader::emit::stage_max_promo(t.stage);
                    for &cbv in &t.promo_cbvs {
                        if usize::from(cbv.reg) >= stage_cap {
                            return refuse("promo CBV register exceeds stage cap", shaders);
                        }
                        stage.promo_cbvs.push((cbv, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                    ShaderRegister: u32::from(cbv.reg),
                                    RegisterSpace: larp_shader::emit::PROMO_CBV_SPACE,
                                    // Must stay DATA_VOLATILE (parity with cs_canon.rs): direct promo CBVs
                                    // can bind into shadow.buffer refreshed in place across unchanged VAs.
                                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                    }
                    if !t.static_views.is_empty() {
                        stage.static_views = t.static_views.clone();
                        stage.static_views_param = Some(params.len() as u32);
                        if visibility == D3D12_SHADER_VISIBILITY_PIXEL {
                            super::gfx_canon::push_ps_static_views_table(&mut params);
                        } else {
                            super::cs_canon::push_static_views_table(&mut params, visibility);
                        }
                    }
                    let (registers, declared_desc) = super::cs_canon::declared_static_samplers(t, aniso16);
                    places.extend(super::samplers::places(&host.device, &declared_desc));
                    for (register, s) in registers.into_iter().zip(declared_desc) {
                        samplers.push(D3D12_STATIC_SAMPLER_DESC {
                            Filter: D3D12_FILTER(s.filter as i32),
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                            MipLODBias: s.mip_lod_bias,
                            MaxAnisotropy: s.max_anisotropy,
                            ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                            BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                            MinLOD: s.min_lod,
                            MaxLOD: s.max_lod,
                            ShaderRegister: register,
                            RegisterSpace: SAMPLER_SPACE,
                            ShaderVisibility: visibility,
                        });
                    }
                    bound.push(stage);
                }
                let preserve_ps_flat = w42_ps_uldc_preserve();
                let dwords = root_signature_dwords(&params);
                let Some(retry) = RootBudgetRetry::next(&params, dwords, previous_retry, preserve_ps_flat) else {
                    break;
                };
                previous_retry = Some(retry);
                match retry {
                    RootBudgetRetry::DropPromo => {
                        crate::host::PROMO_CBV_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        tracing::info!(?shaders, dwords, "promo-cbv ULDC: root signature > 64 DWORDs; retrying without promo CBVs");
                    }
                    RootBudgetRetry::DropNonPixelFlat => {
                        tracing::info!(?shaders, dwords, "flat-table ULDC: root signature > 64 DWORDs; retrying with pixel flat tables only");
                    }
                    RootBudgetRetry::DropAllFlat => {
                        tracing::info!(?shaders, dwords, "flat-table ULDC: root signature > 64 DWORDs; falling back to t252");
                    }
                }
                for (i, &(shader, visibility, q)) in stages.iter().enumerate() {
                    let resolved = resolve_stage(&stages, &specialized_stages, i, fallback)?;
                    let t = &resolved.host;
                    if retry.retranslate(
                        visibility,
                        !t.flat_tables.is_empty(),
                        !t.promo_cbvs.is_empty(),
                    ) {
                        if i == 0 && rect_mode_target.is_zero_gs() {
                            return Self::build(pipeline_name, shaders, g, quad, dynamic, fallback, try_gfx_canon, next_rect_fallback);
                        }
                        if resolved.replaced {
                            tracing::warn!(
                                hash = %shader.hash,
                                stage = shader.stage,
                                ?retry,
                                dwords,
                                "root budget retry (> 64 DWORDs): dropping shader replacement with retained flat_tables in favor of ULDC-free translation"
                            );
                        }
                        let translated = if retry == RootBudgetRetry::DropPromo {
                            if preserve_ps_flat {
                                shader
                                    .translated_without_uldc(q, false, true, true)
                                    .or_else(|| shader.translated_without_uldc(q, true, true, true))
                            } else {
                                shader.translated_without_uldc(q, false, true, false)
                            }
                        } else {
                            shader.translated_without_uldc(q, true, true, preserve_ps_flat)
                        };
                        let Some(translated) = translated else {
                            if can_fallback {
                                return Self::build(pipeline_name, shaders, g, quad, dynamic, true, try_gfx_canon, rect_policy);
                            }
                            return None;
                        };
                        specialized_stages[i] = Some(translated);
                    }
                }
            }
            if has_layer_constants {
                let dwords = root_signature_dwords(&params);
                if dwords > MAX_ROOT_SIGNATURE_DWORDS {
                    if can_fallback {
                        return Self::build(pipeline_name, shaders, g, quad, dynamic, true, try_gfx_canon, rect_policy);
                    }
                    tracing::warn!(?shaders, dwords, "HDR root signature exceeds the DWORD limit");
                    return None;
                }
                tracing::debug!(?shaders, dwords, "HDR root signature with layer CBV");
            }
            if rect_mode_target.is_zero_gs() && root_signature_dwords(&params) > MAX_ROOT_SIGNATURE_DWORDS {
                tracing::info!(?shaders, ?rect_mode_target, "zero-GS rect root signature exceeds 64 DWORDs; falling back");
                return Self::build(pipeline_name, shaders, g, quad, dynamic, fallback, try_gfx_canon, next_rect_fallback);
            }
            let has_pixel = stages.iter().any(|&(_, vis, _)| vis == D3D12_SHADER_VISIBILITY_PIXEL);
            let is_rect_ms = rect_mode_target == RectMode::MeshShader;
            let has_mesh_stage = mesh.is_some() || is_rect_ms;
            let has_inputs = compute.is_none()
                && !has_mesh_stage
                && rect_mode_target.uses_input_layout()
                && g.is_some_and(|g| !g.inputs.is_empty());
            let (static_data_params, rtas_params) = derive_static_param_masks(&bound, &params);
            let flags = root_flags(compute.is_some(), has_mesh_stage, has_pixel, has_inputs, host.mesh_shaders());
            match root_signature(&host.device, &params, &samplers, flags) {
                Ok((root, root_blob)) => (root, root_blob, static_data_params, rtas_params),
                Err(e) if rect_mode_target.is_zero_gs() => {
                    tracing::warn!(error = %e, ?shaders, ?rect_mode_target, "zero-GS rect root signature: refused, falling back");
                    return Self::build(pipeline_name, shaders, g, quad, dynamic, fallback, try_gfx_canon, next_rect_fallback);
                }
                Err(e) if can_fallback => {
                    tracing::warn!(error = %e, ?shaders, "host root signature: refused with a shader replacement, retrying with the translation");
                    return Self::build(pipeline_name, shaders, g, quad, dynamic, true, try_gfx_canon, rect_policy);
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                    return None;
                }
            }
        };
        // Only names the cached blobs from here on.
        let root_blob: std::borrow::Cow<'_, [u8]> = if places.is_empty() {
            std::borrow::Cow::Borrowed(&root_blob)
        } else {
            let mut blob = Vec::with_capacity(root_blob.len() + places.len());
            blob.extend_from_slice(&root_blob);
            blob.extend(places);
            std::borrow::Cow::Owned(blob)
        };
        // Lease all present stages through descriptor hashing and the final
        // driver call. Only an absent optional stage gets a null descriptor.
        let mut bytecode = Vec::with_capacity(stages.len());
        for i in 0..stages.len() {
            let stage = resolve_stage(&stages, &specialized_stages, i, fallback)?;
            let Some(bytes) = stage.dxil_bytes(stages[i].0).filter(|bytes| !bytes.is_empty()) else {
                tracing::warn!(?shaders, stage = stages[i].0.stage, "host pipeline: translated DXIL unavailable");
                if can_fallback {
                    return Self::build(pipeline_name, shaders, g, quad, dynamic, true, try_gfx_canon, rect_policy);
                }
                return None;
            };
            bytecode.push(bytes);
        }
        let code = |i: usize| {
            bytecode.get(i).map_or(D3D12_SHADER_BYTECODE::default(), |bytes| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                }
            })
        };
        if compute.is_some() {
            let native = bound[0].nvapi_extn_param.is_some();
            let salt = if native { "nvapi-u127-s99" } else { "" };
            let hdr_layer = has_layer_constants;
            let name = super::blobs::name_with_hdr_mode("compute", &root_blob, &[code_bytes(&code(0))], salt, hdr_layer, hdr_mode);
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = compute_pipeline(&host.device, &root, code(0), &name, native);
            let pso = match made {
                Ok(pso) => pso,
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) if can_fallback => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused with a shader replacement, retrying with the translation");
                    host.log_messages();
                    return Self::build(pipeline_name, shaders, g, quad, dynamic, true, try_gfx_canon, rect_policy);
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let group_base = bound.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let base = larp_shader::native::RootType::Other(larp_shader::emit::USER_GROUP_BASE);
                let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
                Some((param, word.index))
            });
            let indirect_split = group_base.filter(|_| {
                bound
                    .first()
                    .and_then(|stage| crate::indirect::bounded(stage.shader.hash.as_str()))
                    .is_none()
            });
            let vignette_cb = bound.last().and_then(|s| crate::tonemap::vignette_cb_target(&s.shader.hash));
            let fast_bind_const_only = vignette_cb.is_none() && bound.iter().all(|s| {
                !s.plan.memory
                    && !s.plan.structures
                    && !s.heap_structures
                    && s.layer_constants.is_none()
                    && s.nvapi_extn_param.is_none()
                    && !s.walks_listed
                    && s.flat_tables.is_empty()
                    && s.promo_cbvs.is_empty()
                    && s.static_views.is_empty()
                    && s.canon_unused_cbvs.is_empty()
                    && s.plan.tables.iter().all(|tp| tp.indexed.is_empty())
            });
            let uber = bound.first().and_then(|stage| super::dual::load_compute(stage, &bytecode[0], &host.device, &root));
            return Some(HostPipeline {
                premultiplied_over: false,
                uber,
                gfx_canon: false,
                writes_stencil: false,
                t4_shader_facts: Default::default(),
                depth_bias: None,
                _shared_shadow: None,
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: pipeline_name,
                slots: 0,
                inputs: Vec::new(),
                rects: RectMode::None,
                rect_draw_param: None,
                rect_mesh_sig: None,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                group_base,
                indirect_split,
                fast_bind_const_only: fast_bind_const_only && rtas_params == 0,
                quad_stage: false,
                exposure_wait: shaders.iter().any(|s| s.hash == "214cae4f6e1ef745"),
                static_data_params,
                rtas_params,
                vignette_cb,
                card_name: std::sync::OnceLock::new(),
            pc_meta: None,
            native_plan: Default::default(),
            native_refusal: std::sync::OnceLock::new(),
            first_bind: Default::default(),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let (raster, depth_bias) = g.host_raster(dynamic);
        let mut state = g.describe_raster(raster);
        if quad {
            state.push_str(" quad mask");
        }
        let flags = if depth_bias.is_some() {
            state.push_str(" dynamic depth bias");
            D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS
        } else {
            D3D12_PIPELINE_STATE_FLAG_NONE
        };
        let hdr_layer = has_layer_constants;
        if rect_mode_target == RectMode::MeshShader {
            let name = super::blobs::name_with_hdr_mode(
                "graphics rectangles ms",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1))],
                &state,
                hdr_layer,
                hdr_mode,
            );
            let Some(draw_param) = rect_draw_param else {
                return Self::build(pipeline_name, shaders, Some(g), quad, dynamic, fallback, try_gfx_canon, next_rect_fallback);
            };
            let Some(sig) = create_rect_mesh_signature(&host.device, &root, draw_param) else {
                return Self::build(pipeline_name, shaders, Some(g), quad, dynamic, fallback, try_gfx_canon, next_rect_fallback);
            };
            tracing::trace!(?shaders, "host rect mesh pipeline: creating");
            let made = shadow_pipeline(&name, depth_bias.is_some(), || {
                mesh_pipeline(
                    &host.device,
                    &root,
                    code(0),
                    code(1),
                    g,
                    raster,
                    flags,
                    sample_mask,
                    depth_bounds,
                    &name,
                )
            });
            let (pso, shared) = match made {
                Ok(pso) => pso,
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host rect mesh pipeline: refused, falling back");
                    host.log_messages();
                    return Self::build(pipeline_name, shaders, Some(g), quad, dynamic, fallback, try_gfx_canon, next_rect_fallback);
                }
            };
            tracing::trace!(?shaders, "host rect mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let vignette_cb = bound.last().and_then(|s| crate::tonemap::vignette_cb_target(&s.shader.hash));
            let fast_bind_const_only = vignette_cb.is_none() && bound.iter().all(|s| {
                !s.plan.memory
                    && !s.plan.structures
                    && !s.heap_structures
                    && s.layer_constants.is_none()
                    && s.nvapi_extn_param.is_none()
                    && !s.walks_listed
                    && s.flat_tables.is_empty()
                    && s.promo_cbvs.is_empty()
                    && s.static_views.is_empty()
                    && s.canon_unused_cbvs.is_empty()
                    && s.plan.tables.iter().all(|tp| tp.indexed.is_empty())
            });
            return Some(HostPipeline {
                premultiplied_over: false,
                uber: None,
                gfx_canon,
                writes_stencil: depth_writes_stencil(&g.depth),
                t4_shader_facts: Default::default(),
                depth_bias,
                _shared_shadow: shared,
                compute: false,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: pipeline_name,
                slots: 0,
                inputs: Vec::new(),
                rects: RectMode::MeshShader,
                rect_draw_param: Some(draw_param),
                rect_mesh_sig: Some(sig),
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                group_base: None,
                indirect_split: None,
                fast_bind_const_only: fast_bind_const_only && rtas_params == 0,
                quad_stage: quad_stage.is_some(),
                exposure_wait: false,
                static_data_params,
                rtas_params,
                vignette_cb,
                card_name: std::sync::OnceLock::new(),
            pc_meta: None,
            native_plan: Default::default(),
            native_refusal: std::sync::OnceLock::new(),
            first_bind: Default::default(),
            });
        }
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name_with_hdr_mode(
                "mesh triangles",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1))],
                &state,
                hdr_layer,
                hdr_mode,
            );
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = shadow_pipeline(&name, depth_bias.is_some(), || {
                mesh_pipeline(
                    &host.device,
                    &root,
                    code(0),
                    code(1),
                    g,
                    raster,
                    flags,
                    sample_mask,
                    depth_bounds,
                    &name,
                )
            });
            let (pso, shared) = match made {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(_) if gfx_canon => return Self::build(pipeline_name, shaders, Some(g), quad, dynamic, fallback, false, rect_policy),
                Err(e) if can_fallback => {
                    let transient = is_transient_pso_error(e.code().0);
                    tracing::warn!(error = %e, transient, ?shaders, "host mesh pipeline: refused with a shader replacement, retrying with the translation");
                    host.log_messages();
                    let retried = Self::build(pipeline_name, shaders, Some(g), quad, dynamic, true, try_gfx_canon, rect_policy);
                    if retried.is_some()
                        && !transient
                        && let Some(key) = mesh_key.or_else(|| mesh_fallback_key(mesh, pixel, quad, dynamic))
                        && record_mesh_replacement_refused(key)
                    {
                        tracing::info!(
                            ?shaders,
                            "host mesh pipeline: cached refused replacement pair for direct translation fallback"
                        );
                    }
                    return retried;
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let vignette_cb = bound.last().and_then(|s| crate::tonemap::vignette_cb_target(&s.shader.hash));
            let fast_bind_const_only = vignette_cb.is_none() && bound.iter().all(|s| {
                !s.plan.memory
                    && !s.plan.structures
                    && !s.heap_structures
                    && s.layer_constants.is_none()
                    && s.nvapi_extn_param.is_none()
                    && !s.walks_listed
                    && s.flat_tables.is_empty()
                    && s.promo_cbvs.is_empty()
                    && s.static_views.is_empty()
                    && s.canon_unused_cbvs.is_empty()
                    && s.plan.tables.iter().all(|tp| tp.indexed.is_empty())
            });
            return Some(HostPipeline {
                premultiplied_over: false,
                uber: None,
                gfx_canon,
                writes_stencil: depth_writes_stencil(&g.depth),
                t4_shader_facts: Default::default(),
                depth_bias,
                _shared_shadow: shared,
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: pipeline_name,
                slots: 0,
                inputs: Vec::new(),
                rects: RectMode::None,
                rect_draw_param: None,
                rect_mesh_sig: None,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                group_base: None,
                indirect_split: None,
                fast_bind_const_only: fast_bind_const_only && rtas_params == 0,
                quad_stage: quad_stage.is_some(),
                exposure_wait: false,
                static_data_params,
                rtas_params,
                vignette_cb,
                card_name: std::sync::OnceLock::new(),
            pc_meta: None,
            native_plan: Default::default(),
            native_refusal: std::sync::OnceLock::new(),
            first_bind: Default::default(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let zero_gs_expand = rect_mode_target == RectMode::ExpandTriangles;
        let zero_gs_vb = rect_mode_target == RectMode::ExpandVertexBuffer;
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES && !zero_gs_expand && !zero_gs_vb {
            rect_gs = rect_gs_stage(&bytecode[0], bytecode.get(1).map(AsRef::as_ref), &shaders);
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: raster,
            Flags: flags,
            DepthStencilState: g.depth,
            InputLayout: if zero_gs_expand {
                D3D12_INPUT_LAYOUT_DESC::default()
            } else {
                D3D12_INPUT_LAYOUT_DESC {
                    pInputElementDescs: g.inputs.as_ptr(),
                    NumElements: g.inputs.len() as u32,
                }
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::blobs::name_with_hdr_mode(
                "graphics rectangles",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1)), &gs[..]],
                &state,
                hdr_layer,
                hdr_mode,
            ),
            None if zero_gs_expand => super::blobs::name_with_hdr_mode(
                "graphics rectangles zero-gs",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1))],
                &state,
                hdr_layer,
                hdr_mode,
            ),
            None => super::blobs::name_with_hdr_mode(
                "graphics",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1))],
                &state,
                hdr_layer,
                hdr_mode,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            shadow_pipeline(name, depth_bias.is_some(), || {
                if depth_bounds {
                    return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
                }
                super::blobs::pipeline(
                    name,
                    "graphics",
                    // SAFETY: the description points at live data; the cached
                    // blob outlives the call.
                    |cached| unsafe {
                        host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                    },
                )
            })
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && super::blobs::passed_over() {
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            return None;
        }
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let (pso, shared) = match made {
            Ok(pso) => pso,
            Err(e) if zero_gs_expand || zero_gs_vb => {
                tracing::warn!(error = %e, ?shaders, ?rect_mode_target, "host zero-GS expand rect pipeline: refused, falling back to GS");
                host.log_messages();
                return Self::build(pipeline_name, shaders, Some(g), quad, dynamic, fallback, try_gfx_canon, None);
            }
            Err(_) if gfx_canon => return Self::build(pipeline_name, shaders, Some(g), quad, dynamic, fallback, false, rect_policy),
            Err(e) if can_fallback => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused with a shader replacement, retrying with the translation");
                host.log_messages();
                return Self::build(pipeline_name, shaders, Some(g), quad, dynamic, true, try_gfx_canon, rect_policy);
            }
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        let vignette_cb = bound.last().and_then(|s| crate::tonemap::vignette_cb_target(&s.shader.hash));
        let fast_bind_const_only = vignette_cb.is_none() && bound.iter().all(|s| {
            !s.plan.memory
                && !s.plan.structures
                && !s.heap_structures
                && s.layer_constants.is_none()
                && s.nvapi_extn_param.is_none()
                && !s.walks_listed
                && s.flat_tables.is_empty()
                && s.promo_cbvs.is_empty()
                && s.static_views.is_empty()
                && s.canon_unused_cbvs.is_empty()
                && s.plan.tables.iter().all(|tp| tp.indexed.is_empty())
        });
        let uber = bound.iter().enumerate().rev().find_map(|(i, stage)| {
            super::dual::load(stage, &bytecode[i]).and_then(|candidate| {
                // SAFETY: every pointer in the D3D12 description borrows
                // state that outlives both PSO creations.
                let mut twin_desc = unsafe { std::ptr::read(&desc) };
                if i == 0 {
                    twin_desc.VS = candidate.bytecode();
                } else {
                    twin_desc.PS = candidate.bytecode();
                }
                let key = candidate.pso_key(&name(rect_gs.as_ref()));
                let (pso, _) = make(&twin_desc, &key).ok()?;
                Some(candidate.finish(pso))
            })
        });
        Some(HostPipeline {
            premultiplied_over: premultiplied_over(&g.blend, &g.targets, g.samples),
            uber,
            gfx_canon,
            writes_stencil: depth_writes_stencil(&g.depth),
            t4_shader_facts: Default::default(),
            depth_bias,
            _shared_shadow: shared,
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: pipeline_name,
            slots: if zero_gs_expand { 0 } else { g.slots() },
            inputs: if zero_gs_expand { Vec::new() } else { g.elements() },
            rects: if zero_gs_expand {
                RectMode::ExpandTriangles
            } else if zero_gs_vb {
                RectMode::ExpandVertexBuffer
            } else if rect_gs.is_some() {
                RectMode::GeometryShader
            } else {
                RectMode::None
            },
            rect_draw_param: None,
            rect_mesh_sig: None,
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            group_base: None,
            indirect_split: None,
            fast_bind_const_only: fast_bind_const_only && rtas_params == 0,
            quad_stage: quad_stage.is_some(),
            exposure_wait: false,
            static_data_params,
            rtas_params,
            vignette_cb,
            card_name: std::sync::OnceLock::new(),
            pc_meta: None,
            native_plan: Default::default(),
            native_refusal: std::sync::OnceLock::new(),
            first_bind: Default::default(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} alpha-src {} alpha-dst {} alpha-op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.SrcBlendAlpha.0,
                    b.DestBlendAlpha.0,
                    b.BlendOpAlpha.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        flags: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, d.Flags),
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
#[allow(clippy::too_many_arguments)]
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    raster: D3D12_RASTERIZER_DESC,
    flags: D3D12_PIPELINE_STATE_FLAGS,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            flags: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, flags),
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, raster),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            flags: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, flags),
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, raster),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

fn compute_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    cs: D3D12_SHADER_BYTECODE,
    name: &str,
    native: bool,
) -> windows::core::Result<ID3D12PipelineState> {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        CS: cs,
        ..Default::default()
    };
    super::blobs::pipeline(
        name,
        "compute",
        // SAFETY: the description points at live data; the cached
        // blob outlives the call.
        |cached| unsafe {
            let _slot = native.then(|| crate::nvapi::enter_extn_slot_space(
                device, crate::nvapi::NVAPI_EXTN_REGISTER, crate::nvapi::NVAPI_EXTN_SPACE)).transpose()?;
            device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
        },
    )
}

fn pc_code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    if bytes.is_empty() {
        return D3D12_SHADER_BYTECODE::default();
    }
    D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes<'a>(code: &'a D3D12_SHADER_BYTECODE) -> &'a [u8] {
    if code.pShaderBytecode.is_null() {
        return &[];
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }
}

/// Root signature flags tailored to the active stages of the pipeline.
/// Denying unused stages lets the driver omit per-stage root-argument
/// state updates and avoid IA setup on mesh or input-less vertex draws.
fn root_flags(
    compute: bool,
    mesh: bool,
    has_pixel: bool,
    has_inputs: bool,
    mesh_shaders: bool,
) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let mut flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    if compute {
        return flags;
    }
    flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
    if mesh {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
    } else {
        if has_inputs {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        }
        if mesh_shaders {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS
                | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS;
        }
    }
    if !has_pixel {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS;
    }
    flags
}

#[derive(Hash, PartialEq, Eq)]
enum RootParamKey {
    Constants { reg: u32, space: u32, count: u32, vis: i32 },
    Descriptor { kind: i32, reg: u32, space: u32, flags: i32, vis: i32 },
    Table1 { range_type: i32, reg: u32, space: u32, flags: i32, vis: i32 },
}

#[derive(Hash, PartialEq, Eq)]
struct StaticSamplerKey {
    filter: i32,
    address: [i32; 3],
    mip_lod_bias: u32,
    max_anisotropy: u32,
    comparison: i32,
    border: i32,
    min_lod: u32,
    max_lod: u32,
    reg: u32,
    space: u32,
    vis: i32,
}

#[derive(Hash, PartialEq, Eq)]
struct RootKey {
    device: usize,
    flags: i32,
    params: Vec<RootParamKey>,
    samplers: Vec<StaticSamplerKey>,
}

struct CachedRoot(ID3D12RootSignature, Arc<[u8]>);
// SAFETY: D3D12 root signatures are immutable, free-threaded COM objects.
unsafe impl Send for CachedRoot {}
// SAFETY: as above.
unsafe impl Sync for CachedRoot {}

static ROOT_CACHE: RwLock<Option<HashMap<RootKey, CachedRoot>>> = RwLock::new(None);

fn root_key(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> RootKey {
    let params = params
        .iter()
        .map(|p| {
            // SAFETY: union arm matches `p.ParameterType`; single-range tables
            // point to live `D3D12_DESCRIPTOR_RANGE1` owned by our caller.
            unsafe {
                match p.ParameterType {
                    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                        let c = p.Anonymous.Constants;
                        RootParamKey::Constants {
                            reg: c.ShaderRegister,
                            space: c.RegisterSpace,
                            count: c.Num32BitValues,
                            vis: p.ShaderVisibility.0,
                        }
                    }
                    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                        let t = p.Anonymous.DescriptorTable;
                        let r = *t.pDescriptorRanges;
                        RootParamKey::Table1 {
                            range_type: r.RangeType.0,
                            reg: r.BaseShaderRegister,
                            space: r.RegisterSpace,
                            flags: r.Flags.0,
                            vis: p.ShaderVisibility.0,
                        }
                    }
                    kind => {
                        let d = p.Anonymous.Descriptor;
                        RootParamKey::Descriptor {
                            kind: kind.0,
                            reg: d.ShaderRegister,
                            space: d.RegisterSpace,
                            flags: d.Flags.0,
                            vis: p.ShaderVisibility.0,
                        }
                    }
                }
            }
        })
        .collect();
    let samplers = samplers
        .iter()
        .map(|s| StaticSamplerKey {
            filter: s.Filter.0,
            address: [s.AddressU.0, s.AddressV.0, s.AddressW.0],
            mip_lod_bias: s.MipLODBias.to_bits(),
            max_anisotropy: s.MaxAnisotropy,
            comparison: s.ComparisonFunc.0,
            border: s.BorderColor.0,
            min_lod: s.MinLOD.to_bits(),
            max_lod: s.MaxLOD.to_bits(),
            reg: s.ShaderRegister,
            space: s.RegisterSpace,
            vis: s.ShaderVisibility.0,
        })
        .collect();
    RootKey { device: device.as_raw() as usize, flags: flags.0, params, samplers }
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    let key = root_key(device, params, samplers, flags);
    if let Some(cached) = ROOT_CACHE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&key))
    {
        return Ok((cached.0.clone(), cached.1.clone()));
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    let (root, bytes) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        // The run's one object for it, made in the same order in every run
        // (`super::roots`: the driver's shader cache has a pipeline by them).
        (super::roots::get(device, bytes)?, Arc::<[u8]>::from(bytes))
    };
    let mut cache = ROOT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let entry = cache
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert_with(|| CachedRoot(root, bytes));
    Ok((entry.0.clone(), entry.1.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ray_prepass_is_counted_only_when_stock_noise_takes_the_place_of_its_hashed_pass() {
        use crate::shader_cache::pc::PcVariant::{self, RrHashed, Stock};
        let made = |hashed: Option<PcVariant>, packed: &[PcVariant]| {
            let stock_noise = std::sync::atomic::AtomicU64::new(0);
            let resolve = |variant| packed.contains(&variant).then_some(variant);
            (hashed_or_stock(&stock_noise, hashed, resolve), stock_noise.into_inner())
        };
        assert_eq!(made(Some(RrHashed), &[RrHashed, Stock]), ((Some(RrHashed), true), 0));
        assert_eq!(made(Some(RrHashed), &[Stock]), ((Some(Stock), false), 1));
        assert_eq!(made(Some(RrHashed), &[]), ((None, false), 0));
        assert_eq!(made(None, &[RrHashed, Stock]), ((Some(Stock), false), 0), "hashed rays switched off on purpose");
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn pc_build_makes_quad_masked_pipelines_on_the_universal_root() {
        const CASE: &str = "LARP_TEST_PC_QUAD_PIPELINE_CHILD";
        const VS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/vs-fp16-pack2.bin");
        const MS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ms-fp16-pack2.bin");
        const PS: &[u8] = include_bytes!("../../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");
        if std::env::var_os(CASE).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env(CASE, "1")
                .env("LARP_PC_BINDLESS", "cut1")
                .env("LARP_SHADER_REPLACE", "0")
                .env("VKD3D_SHADER_MODEL", "6_6")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success() && stdout.contains("1 passed;"), "{stdout}{stderr}");
            print!("{stdout}{stderr}");
            return;
        }
        crate::shader_replace::open().unwrap();
        let made = |stages: &[(&'static str, &[u8])], sample_mask| {
            let shaders: Vec<_> = stages.iter().map(|(stage, bytes)| super::super::shader(stage, bytes)).collect();
            let names: Vec<CString> = ["POSITION", "NORMAL"].map(|name| CString::new(name).unwrap()).into();
            let inputs = names
                .iter()
                .zip([DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R16G16_FLOAT])
                .map(|(name, format)| D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                    Format: format,
                    AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                    ..Default::default()
                })
                .collect();
            let state = GraphicsState {
                sample_mask,
                inputs,
                names,
                topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                ..Default::default()
            };
            [false, true].map(|quad| HostPipeline::new(&shaders, Some(&state), quad))
        };
        let host = host().expect("a host device");
        let root = super::super::pc_root::universal_pc_root(&host.device).expect("the universal root");
        let passes = [
            (&[("vertex", VS), ("pixel", PS)][..], false),
            (&[("vertex", VS)][..], true),
            (&[("mesh", MS), ("pixel", PS)][..], false),
            (&[("mesh", MS)][..], true),
        ];
        for (stages, generated) in passes {
            if stages[0].0 == "mesh" && !host.mesh_shaders() {
                println!("SKIP mesh quad mask pipeline: no mesh shaders");
                continue;
            }
            let [stock, quad] = made(stages, 0x5).map(|made| made.expect("a pipeline"));
            assert!(!stock.masks_quad() && quad.masks_quad());
            assert_eq!(quad.quad_stage, generated);
            assert_eq!((stock.sample_mask, quad.sample_mask), (0x5, 0x5));
            assert_eq!((&stock.root, &quad.root), (&root, &root));
            assert_ne!(stock.pso, quad.pso);
            assert_eq!(stock.pc_meta().unwrap(), quad.pc_meta().unwrap());
            println!("PASS quad mask pipeline on the universal root: {} generated={generated}", quad.name);
        }
    }

    #[test]
    fn a_16_bit_depth_bias_counts_24_bit_steps() {
        assert_eq!(d16_bias(0), 0);
        assert_eq!(d16_bias(2), 512);
        assert_eq!(d16_bias(-4), -1024);
        assert_eq!(d16_bias(i32::MAX), i32::MAX);
        assert_eq!(d16_bias(i32::MIN), i32::MIN);
    }

    #[test]
    fn d16_bias_uses_the_title_format_in_either_stream_order() {
        #[repr(C)]
        struct Raster {
            kind: u32,
            desc: D3D12_RASTERIZER_DESC,
        }
        let raster = Raster {
            kind: 10,
            desc: D3D12_RASTERIZER_DESC {
                DepthBias: -4,
                DepthBiasClamp: 0.5,
                SlopeScaledDepthBias: 1.5,
                ..Default::default()
            },
        };
        assert_eq!(std::mem::offset_of!(Raster, desc), 4);
        let d16 = [16, D16_S8];
        let d24 = [16, 45]; // The title's native D24_UNORM_S8_UINT.
        let subobjects = [(10, std::ptr::from_ref(&raster).cast()), (16, d16.as_ptr().cast())];
        for order in [subobjects, [subobjects[1], subobjects[0]]] {
            let mut g = GraphicsState::default();
            for (kind, data) in order {
                assert!(unsafe { g.read(kind, data) });
            }
            assert_eq!(g.depth_format, DXGI_FORMAT_D24_UNORM_S8_UINT);
            let (host, dynamic) = g.host_raster(true);
            assert_eq!(host.DepthBias, if d16_bias_on() { -1024 } else { -4 });
            assert_eq!(host.DepthBiasClamp, 0.5);
            assert_eq!(host.SlopeScaledDepthBias, 1.5);
            assert_eq!(dynamic, None);
            assert!(unsafe { g.read(16, d24.as_ptr().cast()) });
            assert_eq!(g.depth_format, DXGI_FORMAT_D24_UNORM_S8_UINT);
            assert_eq!(g.host_raster(true).0.DepthBias, -4);
        }
    }

    #[test]
    fn zero_gs_rect_policy_parses_env_modes() {
        assert_eq!(parse_zero_gs_rect_policy(None), ZeroGsRectPolicy::ExpandTriangles);
        assert_eq!(parse_zero_gs_rect_policy(Some("ms")), ZeroGsRectPolicy::MeshShader);
        assert_eq!(parse_zero_gs_rect_policy(Some("mesh")), ZeroGsRectPolicy::MeshShader);
        assert_eq!(parse_zero_gs_rect_policy(Some("vs")), ZeroGsRectPolicy::ExpandTriangles);
        assert_eq!(parse_zero_gs_rect_policy(Some("expand")), ZeroGsRectPolicy::ExpandTriangles);
        assert_eq!(parse_zero_gs_rect_policy(Some("off")), ZeroGsRectPolicy::Off);
        assert_eq!(parse_zero_gs_rect_policy(Some("0")), ZeroGsRectPolicy::Off);
        assert_eq!(parse_zero_gs_rect_policy(Some("gs")), ZeroGsRectPolicy::Off);
    }

    #[test]
    fn rect_mode_blob_cache_keys_are_distinct() {
        let root = b"root";
        let code = [b"vs".as_slice(), b"ps".as_slice()];
        let k_plain = super::super::blobs::name_with_hdr_mode("graphics", root, &code, "state", false, None);
        let k_gs = super::super::blobs::name_with_hdr_mode(
            "graphics rectangles",
            root,
            &[code[0], code[1], b"gs".as_slice()],
            "state",
            false,
            None,
        );
        let k_vs = super::super::blobs::name_with_hdr_mode(
            "graphics rectangles zero-gs",
            root,
            &code,
            "state",
            false,
            None,
        );
        let k_ms = super::super::blobs::name_with_hdr_mode(
            "graphics rectangles ms",
            root,
            &code,
            "state",
            false,
            None,
        );
        assert_ne!(k_plain, k_gs);
        assert_ne!(k_plain, k_vs);
        assert_ne!(k_plain, k_ms);
        assert_ne!(k_gs, k_vs);
        assert_ne!(k_gs, k_ms);
        assert_ne!(k_vs, k_ms);
    }

    #[test]
    fn root_budget_preserves_pixel_flat_tables_when_pre_raster_fallback_fits() {
        fn flat_table(visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        RegisterSpace: larp_shader::emit::FLAT_TABLE_SPACE,
                        ..Default::default()
                    },
                },
                ShaderVisibility: visibility,
            }
        }
        for pre_raster in [D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_MESH] {
            let mut params = [
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            Num32BitValues: 61,
                            ..Default::default()
                        },
                    },
                    ..Default::default()
                },
                flat_table(pre_raster),
                flat_table(D3D12_SHADER_VISIBILITY_PIXEL),
            ];
            let dwords = root_signature_dwords(&params);
            assert_eq!(dwords, 65);
            let mut promoted = flat_table(D3D12_SHADER_VISIBILITY_PIXEL);
            promoted.Anonymous.Descriptor = D3D12_ROOT_DESCRIPTOR1 {
                RegisterSpace: larp_shader::emit::PROMO_CBV_SPACE,
                ..Default::default()
            };
            let mut with_promo = params.to_vec();
            with_promo.push(promoted);
            let preserve_on = crate::perf_flags::with_forced("LARP_W42_PS_ULDC_PRESERVE", true, w42_ps_uldc_preserve);
            assert!(preserve_on);
            assert_eq!(
                RootBudgetRetry::next(&with_promo, root_signature_dwords(&with_promo), None, preserve_on),
                Some(RootBudgetRetry::DropPromo)
            );
            let retry = RootBudgetRetry::next(&params, dwords, Some(RootBudgetRetry::DropPromo), preserve_on).unwrap();
            assert_eq!(retry, RootBudgetRetry::DropNonPixelFlat);
            // A cached or otherwise unchanged pre-raster variant must advance to the final retry.
            assert_eq!(
                RootBudgetRetry::next(&params, dwords, Some(retry), preserve_on),
                Some(RootBudgetRetry::DropAllFlat)
            );
            assert_eq!(RootBudgetRetry::next(&params, dwords, Some(RootBudgetRetry::DropAllFlat), preserve_on), None);
            let fallback_stages: Vec<_> = params[1..]
                .iter()
                .filter(|p| retry.retranslate(p.ShaderVisibility, true, false))
                .map(|p| p.ShaderVisibility)
                .collect();
            assert_eq!(fallback_stages, [pre_raster]);

            // Moving the pre-raster accesses back to t252 can introduce a table.
            let range = D3D12_DESCRIPTOR_RANGE1 {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                BaseShaderRegister: u32::from(larp_shader::emit::SLOT_TABLES),
                RegisterSpace: ROOT_CBV_SPACE,
                NumDescriptors: 1,
                ..Default::default()
            };
            params[1] = D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: pre_raster,
            };
            let dwords = root_signature_dwords(&params);
            assert_eq!(dwords, 64);
            assert_eq!(RootBudgetRetry::next(&params, dwords, Some(retry), preserve_on), None);
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_ptr(),
                        Flags: root_flags(false, pre_raster == D3D12_SHADER_VISIBILITY_MESH, true, false, true),
                        ..Default::default()
                    },
                },
            };
            let mut blob: Option<ID3DBlob> = None;
            // SAFETY: The root parameters and descriptor range live through serialization.
            unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }
                .expect("the PIXEL flat table fits with the pre-raster t252 binding");
            params[0].Anonymous.Constants = D3D12_ROOT_CONSTANTS {
                Num32BitValues: 62,
                ..Default::default()
            };
            let dwords = root_signature_dwords(&params);
            assert_eq!(dwords, 65);
            let retry = RootBudgetRetry::next(&params, dwords, Some(retry), preserve_on).unwrap();
            assert_eq!(retry, RootBudgetRetry::DropAllFlat);
            assert!(retry.retranslate(D3D12_SHADER_VISIBILITY_PIXEL, true, false));
        }
    }

    #[test]
    fn canonical_28_32_dw_and_bespoke_sparse_flat_table_roots_serialize_legally() {
        for (kind, expected_dw) in [
            (super::super::gfx_canon::GfxCanonKind::MeshS23, super::super::gfx_canon::MS_S23_DWORDS),
            (super::super::gfx_canon::GfxCanonKind::VertexS23, super::super::gfx_canon::VS_S23_DWORDS),
        ] {
            let (params, _ranges) = super::super::gfx_canon::desc(kind, RootDataStatic::Off);
            assert_eq!(root_signature_dwords(&params), expected_dw);
            let samplers = super::super::gfx_canon::shared_samplers(false);
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_ptr(),
                        NumStaticSamplers: samplers.len() as u32,
                        pStaticSamplers: samplers.as_ptr(),
                        Flags: root_flags(false, kind.mesh(), true, !kind.mesh(), true),
                    },
                },
            };
            let mut blob: Option<ID3DBlob> = None;
            // SAFETY: params, ranges, and static samplers live through serialization.
            unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }
                .expect("canonical 28/32-DW root signature must serialize cleanly");
            assert!(blob.is_some());
        }

        // Bespoke root signature: dense MS (4 DW) + replaced PS with uncompacted sparse user_data (20 DW)
        // + retained b0 space3 FLAT_TABLE_SPACE CBV (2 DW) = 26 DW <= 64 DW.
        let bespoke_params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: 4,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: 20,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: larp_shader::emit::FLAT_TABLE_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        assert_eq!(root_signature_dwords(&bespoke_params), 26);
        let bespoke_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: bespoke_params.len() as u32,
                    pParameters: bespoke_params.as_ptr(),
                    Flags: root_flags(false, true, true, false, true),
                    ..Default::default()
                },
            },
        };
        let mut bespoke_blob: Option<ID3DBlob> = None;
        // SAFETY: bespoke_params lives through serialization.
        unsafe { D3D12SerializeVersionedRootSignature(&bespoke_desc, &mut bespoke_blob, None) }
            .expect("bespoke dense-MS + sparse-replaced-PS + FLAT_TABLE_SPACE root signature must serialize cleanly");
        assert!(bespoke_blob.is_some());
    }

    #[test]
    fn hdr_layer_uses_two_root_dwords_at_b13_space50() {
        let param = hdr_layer_cbv(D3D12_SHADER_VISIBILITY_PIXEL);
        assert_eq!(root_signature_dwords(&[param]), 2);
        assert_eq!(param.ParameterType, D3D12_ROOT_PARAMETER_TYPE_CBV);
        let descriptor = unsafe { param.Anonymous.Descriptor };
        assert_eq!((descriptor.ShaderRegister, descriptor.RegisterSpace), (13, 50));
    }

    #[test]
    fn root_budget_default_off_falls_back_to_all_flat_directly() {
        fn flat_table(visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        RegisterSpace: larp_shader::emit::FLAT_TABLE_SPACE,
                        ..Default::default()
                    },
                },
                ShaderVisibility: visibility,
            }
        }
        let preserve_off = crate::perf_flags::with_forced("LARP_W42_PS_ULDC_PRESERVE", false, w42_ps_uldc_preserve);
        assert!(!preserve_off);
        for pre_raster in [D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_MESH] {
            let params = [
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            Num32BitValues: 61,
                            ..Default::default()
                        },
                    },
                    ..Default::default()
                },
                flat_table(pre_raster),
                flat_table(D3D12_SHADER_VISIBILITY_PIXEL),
            ];
            let dwords = root_signature_dwords(&params);
            assert_eq!(dwords, 65);
            let mut promoted = flat_table(D3D12_SHADER_VISIBILITY_PIXEL);
            promoted.Anonymous.Descriptor = D3D12_ROOT_DESCRIPTOR1 {
                RegisterSpace: larp_shader::emit::PROMO_CBV_SPACE,
                ..Default::default()
            };
            let mut with_promo = params.to_vec();
            with_promo.push(promoted);
            assert_eq!(
                RootBudgetRetry::next(&with_promo, root_signature_dwords(&with_promo), None, preserve_off),
                Some(RootBudgetRetry::DropPromo)
            );
            assert_eq!(
                RootBudgetRetry::next(&params, dwords, None, preserve_off),
                Some(RootBudgetRetry::DropAllFlat)
            );
            assert_eq!(
                RootBudgetRetry::next(&params, dwords, Some(RootBudgetRetry::DropPromo), preserve_off),
                Some(RootBudgetRetry::DropAllFlat)
            );
            assert_eq!(
                RootBudgetRetry::next(&params, dwords, Some(RootBudgetRetry::DropAllFlat), preserve_off),
                None
            );
        }
        // Cache keys for OFF vs ON specialization modes must remain disjoint.
        let k_off = super::super::Shader::translated_without_uldc_cache_key("abc", false, false, true, false);
        let k_on = super::super::Shader::translated_without_uldc_cache_key("abc", false, false, true, true);
        assert_ne!(k_off, k_on);
    }

    #[test]
    fn rectangle_root_flags_follow_input_layout() {
        let allow_ia = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        for (mode, uses_layout) in [
            (RectMode::None, true),
            (RectMode::GeometryShader, true),
            (RectMode::ExpandVertexBuffer, true),
            (RectMode::ExpandTriangles, false),
            (RectMode::MeshShader, false),
        ] {
            assert_eq!(mode.uses_input_layout(), uses_layout, "{mode:?}");
            for inputs_present in [false, true] {
                let mesh = mode == RectMode::MeshShader;
                let has_inputs = !mesh && mode.uses_input_layout() && inputs_present;
                let flags = root_flags(false, mesh, true, has_inputs, true);
                assert_eq!(
                    flags & allow_ia == allow_ia,
                    uses_layout && inputs_present,
                    "{mode:?}, inputs_present={inputs_present}"
                );
            }
        }
    }

    #[test]
    fn root_flags_deny_unused_stages() {
        let cs = root_flags(true, false, false, false, true);
        assert_eq!(
            cs,
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
        );

        let ms_ps = root_flags(false, true, true, false, true);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);

        let vs_only = root_flags(false, false, false, false, true);
        assert_eq!(vs_only & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(vs_only & D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(vs_only & D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);

        let vs_ia = root_flags(false, false, true, true, true);
        assert_ne!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
    }

    #[test]
    fn serialize_mesh_and_shared_sys_srv_root_signature() {
        let range = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: u32::from(larp_shader::emit::SLOT_TABLES),
            RegisterSpace: ROOT_CBV_SPACE,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: 8,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: u32::from(larp_shader::emit::SLOT_SHIFTS),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let flags = root_flags(false, true, true, false, true);
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: flags,
                },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        // SAFETY: live stack description with valid pointers.
        let res = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) };
        assert!(res.is_ok(), "root signature serialization failed: {res:?}");
        assert!(blob.is_some());
    }
}

#[cfg(test)]
mod mesh_fallback_cache_tests {
    use super::*;

    #[test]
    fn negative_mesh_fallback_cache_records_and_isolates_pairs() {
        let k1: MeshFallbackKey = ("deadbeef00000001".to_owned(), Some("cafebabe00000002".to_owned()), false, false);
        let k2: MeshFallbackKey = ("deadbeef00000001".to_owned(), Some("cafebabe00000002".to_owned()), true, false);
        let k3: MeshFallbackKey = ("deadbeef00000001".to_owned(), None, false, false);
        let k4: MeshFallbackKey = ("deadbeef00000001".to_owned(), Some("cafebabe00000002".to_owned()), false, true);

        assert!(!is_mesh_replacement_refused(&k1));
        assert!(!is_mesh_replacement_refused(&k2));
        assert!(!is_mesh_replacement_refused(&k3));
        assert!(!is_mesh_replacement_refused(&k4));

        assert!(record_mesh_replacement_refused(k1.clone()));
        assert!(!record_mesh_replacement_refused(k1.clone()));
        assert!(is_mesh_replacement_refused(&k1));
        assert!(!is_mesh_replacement_refused(&k2));
        assert!(!is_mesh_replacement_refused(&k3));
        assert!(!is_mesh_replacement_refused(&k4));

        assert!(record_mesh_replacement_refused(k3.clone()));
        assert!(is_mesh_replacement_refused(&k3));

        assert!(is_transient_pso_error(0x8007_000Eu32 as i32));
        assert!(is_transient_pso_error(0x887A_0005u32 as i32));
        assert!(!is_transient_pso_error(0x8007_0057u32 as i32));
    }
}

#[cfg(test)]
impl Plan {
    pub(crate) fn empty_for_test() -> Self {
        Plan {
            lists: false, needs_t252: false, flat_tables: vec![], promo_cbvs: vec![],
            memory: false, structures: false, stores: false, stores_by_address: false,
            replaced: false, picks_textures: false, packed_shifts: false, has_half_views: false,
            store_provenance: larp_shader::emit::StoreProvenance::no_stores(),
            user_data_steps: vec![], biased: [0; 4],
            structure_user: [None; larp_shader::emit::sites::RTAS_VIEWS as usize],
            table_used: vec![], tables: vec![],
        }
    }
}

#[cfg(test)]
mod interface_blend_tests {
    use super::*;

    #[test]
    fn only_the_title_s_premultiplied_blend_into_one_rgba8_target_can_be_replayed() {
        let over = || {
            let mut blend = D3D12_BLEND_DESC::default();
            blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D12_BLEND_ONE,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                RenderTargetWriteMask: 0xf,
                ..Default::default()
            };
            let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
            targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            (blend, targets, DXGI_SAMPLE_DESC { Count: 1, Quality: 0 })
        };
        type State = (D3D12_BLEND_DESC, D3D12_RT_FORMAT_ARRAY, DXGI_SAMPLE_DESC);
        let replayed = |change: fn(&mut State)| {
            let mut state = over();
            change(&mut state);
            premultiplied_over(&state.0, &state.1, state.2)
        };
        assert!(replayed(|_| {}));
        assert!(!replayed(|s| s.0.RenderTarget[0].BlendEnable = false.into()));
        assert!(!replayed(|s| s.0.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA));
        assert!(!replayed(|s| s.0.RenderTarget[0].DestBlend = D3D12_BLEND_ONE));
        assert!(!replayed(|s| s.0.RenderTarget[0].BlendOp = D3D12_BLEND_OP_MAX));
        assert!(!replayed(|s| s.0.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ZERO));
        assert!(!replayed(|s| s.0.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE));
        assert!(!replayed(|s| s.0.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO));
        assert!(!replayed(|s| s.0.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_MAX));
        assert!(!replayed(|s| s.0.RenderTarget[0].RenderTargetWriteMask = 0x7));
        assert!(!replayed(|s| s.0.AlphaToCoverageEnable = true.into()));
        assert!(!replayed(|s| s.1.NumRenderTargets = 2));
        assert!(!replayed(|s| s.1.RTFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert!(!replayed(|s| s.2.Count = 4));
    }
}

#[cfg(test)]
impl HostPipeline {
    pub(crate) fn test_indirect_split_compute(
        shader: Arc<Shader>,
        plan: Plan,
        group_base: (u32, u32),
    ) -> Self {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::s;

        let device = &crate::host::host().expect("D3D12 host device").device;
        let hlsl = "cbuffer B : register(b0) { uint4 g; }; StructuredBuffer<uint> t : register(t0); [numthreads(1,1,1)] void main() {}";
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: static strings live through the call; out blobs owned.
        unsafe {
            D3DCompile(
                hlsl.as_ptr().cast(),
                hlsl.len(),
                s!("test_split_cs"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
            .expect("compile test compute shader");
        }
        let code = code.expect("compiled shader blob");
        // bind_stage_root_views sends SLOT_TABLES via SetComputeRootDescriptorTable.
        let table_range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            ..Default::default()
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 4,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &table_range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            ..Default::default()
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: valid root signature descriptor and compiled bytecode.
        let (root, pso) = unsafe {
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .expect("serialize root sig");
            let blob = blob.expect("serialized root sig");
            let root_bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, root_bytes)
                .expect("create root sig");
            let cs_bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: cs_bytes.as_ptr().cast(),
                        BytecodeLength: cs_bytes.len(),
                    },
                    ..Default::default()
                })
                .expect("create compute PSO");
            (root, pso)
        };
        let stage = Stage {
            shader: shader.clone(),
            user_data: Some((group_base.0, 4)),
            const_user_data: Vec::new(),
            root_cbvs: Vec::new(),
            flat_tables: Vec::new(),
            promo_cbvs: Vec::new(),
            static_views: Vec::new(),
            static_views_param: None,
            promo_window: false,
            canon_unused_cbvs: Vec::new(),
            root_srvs: vec![(larp_shader::emit::SLOT_TABLES, 1)],
            root_uavs: Vec::new(),
            walks_listed: false,
            heap_structures: false,
            quad: false,
            layer_constants: None,
            nvapi_extn_param: None,
            fallback: false,
            specialized: None,
            plan,
        };
        HostPipeline {
            premultiplied_over: false,
            uber: None,
            gfx_canon: false,
            writes_stencil: false,
            t4_shader_facts: Default::default(),
            depth_bias: None,
            _shared_shadow: None,
            compute: true,
            mesh: false,
            pso,
            root,
            stages: vec![stage],
            name: intern_pipeline_name(format!("test-{}", shader.hash)),
            slots: 0,
            inputs: Vec::new(),
            rects: RectMode::None,
            rect_draw_param: None,
            rect_mesh_sig: None,
            state: String::new(),
            samples: 1,
            sample_mask: u32::MAX,
            group_base: Some(group_base),
            indirect_split: Some(group_base),
            fast_bind_const_only: true,
            quad_stage: false,
            exposure_wait: false,
            static_data_params: 0,
            rtas_params: 0,
            vignette_cb: None,
            card_name: std::sync::OnceLock::new(),
            pc_meta: None,
            native_plan: Default::default(),
            native_refusal: std::sync::OnceLock::new(),
            first_bind: Default::default(),
        }
    }
}

#[cfg(test)]
mod native_rt_hardware {
    use super::*;

    #[test]
    #[ignore = "requires native NVIDIA D3D12 and LARP_RT_TEST_CORPUS"]
    fn native_rt_position_psos() {
        crate::shader_replace::open().unwrap();
        let host = host().expect("D3D12 host");
        crate::nvapi::qualify_rt_positions();
        assert!(larp_shader::emit::sites::nvapi_op98(), "candidate and committed boot readbacks must match");
        eprintln!("NVAPI u0 space99 op97/op98 boot readback passed");
        let dir = std::path::PathBuf::from(std::env::var_os("LARP_RT_TEST_CORPUS").unwrap());
        let views: u32 = std::env::var("LARP_RT_TEST_VIEWS").unwrap().parse().unwrap();
        crate::descriptor::host::probe_view_limit();
        larp_shader::emit::set_view_heap_limit(views - 1);
        larp_shader::emit::set_view_title_limit(views - (2 + (1 << 17) + (1 << 18)));
        for hash in ["08e50a381bf0a55d", "0fa0a1fcb90a8d21", "41d9434155880e8a",
                     "381ef16494cc782d", "6d7fe7745ab9c6d8", "8e5d070d8d4793ea"] {
            let bytes = std::fs::read(dir.join(format!("{hash}.dxbc"))).unwrap();
            let shader = super::super::shader("compute", &bytes);
            let pipeline = HostPipeline::new(std::slice::from_ref(&shader), None, false).expect("native compute PSO");
            assert_eq!(larp_shader::emit::view_heap_limit(), views - 1);
            let stage = &pipeline.stages[0];
            let code = stage.translated().dxil_bytes(&shader).unwrap();
            assert!(larp_shader::emit::uses_nvapi_op98(&code));
            assert!(!stage.translated().replaced);
            let param = stage.nvapi_extn_param.expect("extension root parameter");
            eprintln!("PSO {hash} views={views} root={param} dxil={}", blake3::hash(&code));
        }
        unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    }
}

#[cfg(test)]
mod pipeline_name_tests {
    use super::*;

    #[test]
    fn a_name_made_again_is_the_same_string_and_adds_no_entry() {
        let names = Mutex::new(BTreeSet::new());
        let (first, first_added) = intern_name(&names, "[vertex 01, pixel 02]");
        let (other, other_added) = intern_name(&names, "[vertex 01, pixel 03]");
        assert!(first_added && other_added);
        assert_eq!((first, other), ("[vertex 01, pixel 02]", "[vertex 01, pixel 03]"));
        assert!(!std::ptr::eq(first, other));
        for _ in 0..64 {
            let (again, added) = intern_name(&names, &String::from("[vertex 01, pixel 02]"));
            assert!(std::ptr::eq(again, first) && !added);
        }
        assert_eq!(names.lock().unwrap().len(), 2);
    }

    #[test]
    fn threads_that_make_one_pipeline_share_its_name() {
        let names = Mutex::new(BTreeSet::new());
        let made: Vec<(&'static str, bool)> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8).map(|_| scope.spawn(|| intern_name(&names, "[compute 04]"))).collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        assert!(made.iter().all(|(name, _)| std::ptr::eq(*name, made[0].0)));
        assert_eq!(made.iter().filter(|(_, added)| *added).count(), 1);
        assert_eq!(names.lock().unwrap().len(), 1);
    }
}

#[cfg(test)]
pub(crate) fn interned_pipeline_names() -> Vec<&'static str> {
    PIPELINE_NAMES.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect()
}

#[cfg(test)]
mod static_param_mask_tests {
    use super::*;

    #[test]
    fn static_param_masks_cover_rs11_range_defaults_and_explicit_flags() {
        let mut masks = ParamMasks::default();
        for kind in [D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_CBV] {
            masks.table(0, kind, D3D12_DESCRIPTOR_RANGE_FLAG_NONE);
            masks.table(1, kind, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE);
            masks.table(2, kind, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE);
            masks.table(3, kind, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE);
            masks.table(4, kind, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC);
            assert_eq!(masks.data, 0b11011);
            masks = ParamMasks::default();
        }
        let uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        masks.table(0, uav, D3D12_DESCRIPTOR_RANGE_FLAG_NONE);
        masks.table(1, uav, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE);
        masks.table(2, uav, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC);
        masks.table(3, uav, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE);
        masks.table(4, D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE);
        assert_eq!((masks.data, masks.rtas), (0b01100, 0));
    }

    #[test]
    fn static_param_masks_cover_root_descriptors_and_never_wrap_oversized_indices() {
        let mut masks = ParamMasks::default();
        masks.root_descriptor(0, D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_DESCRIPTOR_FLAG_NONE);
        masks.root_descriptor(1, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE);
        masks.root_descriptor(2, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE);
        masks.root_descriptor(3, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_DESCRIPTOR_FLAG_NONE);
        masks.root_descriptor(4, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC);
        assert_eq!((masks.data, masks.rtas), (0b10101, 0));

        let mut wrap = ParamMasks::default();
        wrap.mark(63, true);
        wrap.mark(64, true);
        wrap.mark_rtas(64);
        wrap.mark(u32::MAX, false);
        assert_eq!((wrap.data, wrap.rtas), (1 << 63, 1 << 63));
    }
}

#[cfg(test)]
#[cfg(all(test, feature = "runtime-shader-compiler"))]
#[path = "rect_hw_test.rs"]
mod rect_hw_test;
