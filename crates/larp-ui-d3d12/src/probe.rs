use larp_ui::raster::Image;
use larp_ui::shade::{linear_to_srgb, srgb_decode_lut};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::device::Gpu;
use crate::renderer::{
    ExternalTarget, RenderError, Result, committed, read_texture, texture_desc, transition,
    upload_texture,
};
use crate::upload::{SizedResource, UploadError, f16_to_f32, f32_to_f16};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OffscreenFormat {
    Srgb8,
    Rgb10,
    Fp16 { scale: f32 },
}

impl OffscreenFormat {
    fn resource(self) -> DXGI_FORMAT {
        match self {
            OffscreenFormat::Srgb8 => DXGI_FORMAT_R8G8B8A8_TYPELESS,
            OffscreenFormat::Rgb10 => DXGI_FORMAT_R10G10B10A2_UNORM,
            OffscreenFormat::Fp16 { .. } => DXGI_FORMAT_R16G16B16A16_FLOAT,
        }
    }

    fn backdrop(self) -> DXGI_FORMAT {
        match self {
            OffscreenFormat::Srgb8 => DXGI_FORMAT_R8G8B8A8_UNORM,
            OffscreenFormat::Rgb10 => DXGI_FORMAT_R10G10B10A2_UNORM,
            OffscreenFormat::Fp16 { .. } => DXGI_FORMAT_R16G16B16A16_FLOAT,
        }
    }

    pub fn rtv(self) -> DXGI_FORMAT {
        match self {
            OffscreenFormat::Srgb8 => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            OffscreenFormat::Rgb10 => DXGI_FORMAT_R10G10B10A2_UNORM,
            OffscreenFormat::Fp16 { .. } => DXGI_FORMAT_R16G16B16A16_FLOAT,
        }
    }
}

/// A probe-only render target with its own backdrop copy and readback, kept
/// apart from the live path so no caller target is ever read back.
pub struct Offscreen {
    format: OffscreenFormat,
    target: ID3D12Resource,
    backdrop: ID3D12Resource,
    rtv_heap: ID3D12DescriptorHeap,
    sized: SizedResource,
}

impl Offscreen {
    pub fn new(gpu: &Gpu, width: u32, height: u32, format: OffscreenFormat) -> Result<Self> {
        let device = &gpu.device;
        let target = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                width,
                height,
                format.resource(),
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        let backdrop = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(width, height, format.backdrop(), D3D12_RESOURCE_FLAG_NONE),
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })?
        };
        unsafe {
            device.CreateRenderTargetView(
                &target,
                Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: format.rtv(),
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                rtv_heap.GetCPUDescriptorHandleForHeapStart(),
            );
        }
        Ok(Self {
            format,
            target,
            backdrop,
            rtv_heap,
            sized: SizedResource {
                width,
                height,
                generation: 0,
            },
        })
    }

    pub fn format(&self) -> OffscreenFormat {
        self.format
    }

    pub fn keep_alive(&self) -> (ID3D12Resource, ID3D12Resource, ID3D12DescriptorHeap) {
        (
            self.target.clone(),
            self.backdrop.clone(),
            self.rtv_heap.clone(),
        )
    }

    pub fn generation(&self) -> u64 {
        self.sized.generation
    }

    pub fn set_backdrop(&mut self, gpu: &mut Gpu, img: &Image, generation: u64) -> Result<()> {
        self.sized.check(img.width, img.height, generation)?;
        if !img.is_consistent() {
            return Err(RenderError::Upload(UploadError::SourceSize {
                expected: img.width as usize * img.height as usize * 4,
                got: img.rgba.len(),
            }));
        }
        match self.format {
            OffscreenFormat::Rgb10 => {
                let mut data = Vec::with_capacity(img.rgba.len());
                for px in img.rgba.as_chunks::<4>().0 {
                    let code = |i: usize| (u32::from(px[i]) * 1023 + 127) / 255;
                    let word = code(0) | code(1) << 10 | code(2) << 20 | 3 << 30;
                    data.extend_from_slice(&word.to_le_bytes());
                }
                upload_texture(
                    gpu,
                    &self.backdrop,
                    &data,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COMMON,
                )
            }
            OffscreenFormat::Srgb8 => upload_texture(
                gpu,
                &self.backdrop,
                &img.rgba,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            OffscreenFormat::Fp16 { scale } => {
                let lut = srgb_decode_lut();
                let mut rows = Vec::with_capacity(img.rgba.len() * 2);
                for px in img.rgba.as_chunks::<4>().0 {
                    for c in 0..3 {
                        rows.extend_from_slice(
                            &f32_to_f16(lut[px[c] as usize] * scale).to_le_bytes(),
                        );
                    }
                    rows.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
                }
                upload_texture(
                    gpu,
                    &self.backdrop,
                    &rows,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COMMON,
                )
            }
        }
    }

    pub fn restore(&self, list: &ID3D12GraphicsCommandList, rest: D3D12_RESOURCE_STATES) {
        unsafe {
            let mut before = vec![transition(
                &self.backdrop,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )];
            if rest != D3D12_RESOURCE_STATE_COPY_DEST {
                before.push(transition(
                    &self.target,
                    rest,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
            }
            list.ResourceBarrier(&before);
            list.CopyResource(&self.target, &self.backdrop);
            let mut after = vec![transition(
                &self.backdrop,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )];
            if rest != D3D12_RESOURCE_STATE_COPY_DEST {
                after.push(transition(
                    &self.target,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    rest,
                ));
            }
            list.ResourceBarrier(&after);
        }
    }

    pub fn target(&self, rest: D3D12_RESOURCE_STATES, supports_srv: bool) -> ExternalTarget<'_> {
        ExternalTarget {
            resource: &self.target,
            rtv: unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() },
            rtv_format: self.format.rtv(),
            width: self.sized.width,
            height: self.sized.height,
            initial_state: rest,
            final_state: rest,
            supports_srv,
        }
    }

    pub fn read(&self, gpu: &mut Gpu, rest: D3D12_RESOURCE_STATES) -> Result<Image> {
        let (w, h) = (self.sized.width, self.sized.height);
        let pixels = w as usize * h as usize;
        match self.format {
            OffscreenFormat::Rgb10 => {
                let mut rgba = vec![0u8; pixels * 4];
                read_texture(gpu, &self.target, rest, &mut rgba)?;
                for px in rgba.as_chunks_mut::<4>().0 {
                    let word = u32::from_le_bytes(*px);
                    let code = |shift: u32| ((((word >> shift) & 1023) * 255 + 511) / 1023) as u8;
                    *px = [code(0), code(10), code(20), 255];
                }
                Ok(Image {
                    width: w,
                    height: h,
                    rgba,
                })
            }
            OffscreenFormat::Srgb8 => {
                let mut rgba = vec![0u8; pixels * 4];
                read_texture(gpu, &self.target, rest, &mut rgba)?;
                Ok(Image {
                    width: w,
                    height: h,
                    rgba,
                })
            }
            OffscreenFormat::Fp16 { scale } => {
                let mut raw = vec![0u8; pixels * 8];
                read_texture(gpu, &self.target, rest, &mut raw)?;
                let mut rgba = Vec::with_capacity(pixels * 4);
                for px in raw.as_chunks::<8>().0 {
                    for c in 0..3 {
                        let v = f16_to_f32(u16::from_le_bytes([px[2 * c], px[2 * c + 1]])) / scale;
                        rgba.push((linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8);
                    }
                    rgba.push(255);
                }
                Ok(Image {
                    width: w,
                    height: h,
                    rgba,
                })
            }
        }
    }

    pub fn read_rgb10(&self, gpu: &mut Gpu, rest: D3D12_RESOURCE_STATES) -> Result<Vec<u32>> {
        if self.format != OffscreenFormat::Rgb10 {
            return Err(RenderError::UnsupportedFormat(self.format.rtv()));
        }
        let mut words = vec![0u32; self.sized.width as usize * self.sized.height as usize];
        read_texture(gpu, &self.target, rest, bytemuck::cast_slice_mut(&mut words))?;
        Ok(words)
    }

    pub fn read_linear(&self, gpu: &mut Gpu, rest: D3D12_RESOURCE_STATES) -> Result<Vec<f32>> {
        let pixels = self.sized.width as usize * self.sized.height as usize;
        match self.format {
            OffscreenFormat::Fp16 { .. } => {
                let mut raw = vec![0u8; pixels * 8];
                read_texture(gpu, &self.target, rest, &mut raw)?;
                Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                    .collect())
            }
            OffscreenFormat::Srgb8 | OffscreenFormat::Rgb10 => {
                Err(RenderError::UnsupportedFormat(self.format.rtv()))
            }
        }
    }
}

/// A probe-only float texture filled from host data, used as a resolve input
/// or output whose contents are compared against the CPU reference.
pub struct FloatTexture {
    res: ID3D12Resource,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
}

impl FloatTexture {
    pub fn new(
        gpu: &Gpu,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        unordered: bool,
    ) -> Result<Self> {
        let flags = if unordered {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        };
        let res = committed(
            &gpu.device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(width, height, format, flags),
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        Ok(Self {
            res,
            format,
            width,
            height,
        })
    }

    pub fn resource(&self) -> &ID3D12Resource {
        &self.res
    }

    pub fn format(&self) -> DXGI_FORMAT {
        self.format
    }

    pub fn fill(&self, gpu: &mut Gpu, texels: &[[f32; 4]]) -> Result<()> {
        let expected = self.width as usize * self.height as usize;
        if texels.len() != expected {
            return Err(RenderError::Upload(UploadError::SourceSize {
                expected,
                got: texels.len(),
            }));
        }
        let bytes: Vec<u8> = texels
            .iter()
            .flat_map(|t| t.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        upload_texture(
            gpu,
            &self.res,
            &bytes,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COMMON,
        )
    }

    pub fn read(&self, gpu: &mut Gpu) -> Result<Vec<[f32; 4]>> {
        let n = self.width as usize * self.height as usize;
        let mut raw = vec![0u8; n * 16];
        read_texture(gpu, &self.res, D3D12_RESOURCE_STATE_COMMON, &mut raw)?;
        Ok(raw
            .as_chunks::<16>()
            .0
            .iter()
            .map(|t| {
                std::array::from_fn(|c| {
                    f32::from_le_bytes([t[4 * c], t[4 * c + 1], t[4 * c + 2], t[4 * c + 3]])
                })
            })
            .collect())
    }
}

pub fn transition_all(
    list: &ID3D12GraphicsCommandList,
    resources: &[&ID3D12Resource],
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let barriers: Vec<D3D12_RESOURCE_BARRIER> = resources
        .iter()
        .map(|r| transition(r, before, after))
        .collect();
    unsafe { list.ResourceBarrier(&barriers) };
}
