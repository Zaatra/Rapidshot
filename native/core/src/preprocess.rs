//! GPU preprocessing: captured BGRA8 texture -> linear NCHW float32 tensor.
//!
//! This is the step that makes zero-copy inference actually pay off. Milestone 2
//! established that the duplicated desktop surface can be opened on a D3D12
//! device, but DirectML does not consume textures — it consumes *linear buffers*
//! in NCHW float32. The desktop surface is a tiled BGRA8 texture, so a
//! conversion is unavoidable.
//!
//! Doing it here, on the GPU, is what removes the CPU round-trip. Measured on
//! the CPU path for a 1920x1080 frame:
//!
//! * 2.27 ms reading the mapped staging surface
//! * 1.74 ms BGRA -> RGB conversion
//! * 3.80 ms resize / normalise / transpose to NCHW
//!
//! All three collapse into one dispatch that never leaves the GPU. Because the
//! shader is already touching every pixel, folding the resize and normalisation
//! in costs essentially nothing extra — which is why Stage 6b is not a separate
//! piece of work.

use windows::core::PCSTR;
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;

/// Compute shader source.
///
/// Reading through a `Texture2D<float4>` SRV means the hardware's texture unit
/// handles the tiled layout, the UNORM->float conversion *and* the BGRA channel
/// swizzle in one step, so the shader sees normalised 0..1 values already in
/// semantic RGBA order. No manual unpacking, and no channel reversal — see the
/// channel-order comment in the shader body for why that last part matters.
const SHADER_SOURCE: &str = r#"
Texture2D<float4> Source : register(t0);
RWStructuredBuffer<float> Output : register(u0);

cbuffer Params : register(b0)
{
    uint OutWidth;
    uint OutHeight;
    uint SrcWidth;
    uint SrcHeight;
    float Scale;      // multiply after the 0..1 texture fetch
    float Bias;       // then add
    uint  ChannelOrder; // 0 = RGB, 1 = BGR
    uint  _pad;
    // The rectangle of the texture to convert, in texels. The whole texture
    // unless the caller passes one -- and then CropX/CropY are 0 and
    // CropW/CropH are SrcWidth/SrcHeight, which makes the mapping below the
    // exact expression it replaced, so whole-texture output is unchanged bit
    // for bit. It exists because a region camera's texture is the whole
    // output: sizing from the texture resized the entire monitor (2026-09-14).
    uint  CropX;
    uint  CropY;
    uint  CropW;
    uint  CropH;
};

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= OutWidth || tid.y >= OutHeight)
        return;

    // Nearest-neighbour sampling. Deliberate: it is exact and cheap, and any
    // filtering choice belongs to the caller's model, not to the capture layer.
    uint sx = CropX + ((CropW == OutWidth ) ? tid.x : (tid.x * CropW / OutWidth ));
    uint sy = CropY + ((CropH == OutHeight) ? tid.y : (tid.y * CropH / OutHeight));

    // The hardware presents texture components *semantically*, not in memory
    // order: for DXGI_FORMAT_B8G8R8A8_UNORM it swizzles on the fly, so .x is
    // RED even though blue is stored first. Verified empirically -- an earlier
    // version swapped these by hand and produced BGR while reporting RGB, which
    // is silently wrong model input rather than an visible error.
    float4 texel = Source.Load(int3(sx, sy, 0));   // .x=R .y=G .z=B .w=A

    float c0 = (ChannelOrder == 0) ? texel.x : texel.z;   // RGB->R, BGR->B
    float c1 = texel.y;                                   // G either way
    float c2 = (ChannelOrder == 0) ? texel.z : texel.x;   // RGB->B, BGR->R

    // NCHW: each channel is a contiguous plane, which is the layout ONNX
    // Runtime and DirectML expect for image models.
    uint plane = OutWidth * OutHeight;
    uint idx   = tid.y * OutWidth + tid.x;

    Output[0 * plane + idx] = c0 * Scale + Bias;
    Output[1 * plane + idx] = c1 * Scale + Bias;
    Output[2 * plane + idx] = c2 * Scale + Bias;
}
"#;

/// Constant buffer layout. Must stay 16-byte aligned to match HLSL packing:
/// D3D11 refuses a constant buffer whose `ByteWidth` is not a multiple of 16,
/// which is why the crop adds exactly four fields (32 -> 48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Params {
    pub out_width: u32,
    pub out_height: u32,
    pub src_width: u32,
    pub src_height: u32,
    pub scale: f32,
    pub bias: f32,
    pub channel_order: u32,
    pub _pad: u32,
    pub crop_x: u32,
    pub crop_y: u32,
    pub crop_width: u32,
    pub crop_height: u32,
}

const _: () = assert!(std::mem::size_of::<Params>().is_multiple_of(16));

/// Everything needed to run the conversion, built once and reused per frame.
pub struct Preprocessor {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    shader: ID3D11ComputeShader,
    pub out_width: u32,
    pub out_height: u32,
    output: ID3D11Buffer,
    uav: ID3D11UnorderedAccessView,
    constants: ID3D11Buffer,
    staging: ID3D11Buffer,
}

// SAFETY: D3D11 devices, resources and views are free-threaded. The immediate
// context is not, but releasing it is only a reference count, and `new` and
// `process` use it while the caller holds the captured frame, which keeps the
// camera off it.
unsafe impl Send for Preprocessor {}

fn compile_shader() -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;

    let result = unsafe {
        D3DCompile(
            SHADER_SOURCE.as_ptr() as *const _,
            SHADER_SOURCE.len(),
            None,
            None,
            None,
            PCSTR(c"CSMain".as_ptr().cast()),
            PCSTR(c"cs_5_0".as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };

    if let Err(error) = &result {
        if let Some(errors) = errors {
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer() as *const u8,
                    errors.GetBufferSize(),
                )
            };
            let text = String::from_utf8_lossy(text);
            return Err(windows::core::Error::new(
                error.code(),
                format!("shader compilation failed: {text}"),
            ));
        }
        result?;
    }
    code.ok_or_else(|| {
        windows::core::Error::new(
            windows::Win32::Foundation::E_FAIL,
            "shader compiled but produced no bytecode",
        )
    })
}

impl Preprocessor {
    /// Build the pipeline for a fixed output size.
    ///
    /// The buffers are allocated once and reused, so the per-frame path is just
    /// a dispatch — no allocation, which is the whole point of avoiding the CPU.
    pub fn new(
        device: ID3D11Device,
        out_width: u32,
        out_height: u32,
    ) -> windows::core::Result<Self> {
        let context = unsafe { device.GetImmediateContext()? };
        // Frees what a released one left. NVIDIA's driver keeps its buffers, 12 MB
        // each at 1024x1024, until the next flush, and neither a dispatch nor a
        // `Map` is one.
        unsafe { context.Flush() };

        let bytecode = compile_shader()?;
        let shader = unsafe {
            let slice = std::slice::from_raw_parts(
                bytecode.GetBufferPointer() as *const u8,
                bytecode.GetBufferSize(),
            );
            let mut shader = None;
            device.CreateComputeShader(slice, None, Some(&mut shader))?;
            shader.expect("CreateComputeShader reported success")
        };

        let element_count = out_width * out_height * 3;
        let byte_size = element_count * 4;

        // Output buffer.
        //
        // Note the absence of sharing flags — deliberately, because none work.
        // D3D11 can share only 2D non-mipmapped textures, never buffers: all six
        // configurations were probed (structured / raw / plain, each with
        // NT-handle and legacy sharing) and none produced a buffer D3D12 could
        // open. See `probe_shareable_buffers`.
        //
        // That is why `preprocess12.rs` exists: the D3D12 version of this shader
        // writes a buffer already resident on the DirectML device, so no sharing
        // step is needed. This D3D11 path remains useful for callers who want
        // GPU-side preprocessing without DirectML.
        let output = unsafe {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: byte_size,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
                CPUAccessFlags: 0,
                MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                StructureByteStride: 4,
            };
            let mut buffer = None;
            device.CreateBuffer(&desc, None, Some(&mut buffer))?;
            buffer.expect("CreateBuffer reported success")
        };

        let uav = unsafe {
            let mut desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
                ..Default::default()
            };
            desc.Anonymous.Buffer = D3D11_BUFFER_UAV {
                FirstElement: 0,
                NumElements: element_count,
                Flags: 0,
            };
            let mut uav = None;
            device.CreateUnorderedAccessView(&output, Some(&desc), Some(&mut uav))?;
            uav.expect("CreateUnorderedAccessView reported success")
        };

        let constants = unsafe {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: std::mem::size_of::<Params>() as u32,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                MiscFlags: 0,
                StructureByteStride: 0,
            };
            let mut buffer = None;
            device.CreateBuffer(&desc, None, Some(&mut buffer))?;
            buffer.expect("CreateBuffer reported success")
        };

        // Readback buffer, used only by the verification path. The production
        // path never touches it — that is the entire point.
        let staging = unsafe {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: byte_size,
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
                StructureByteStride: 0,
            };
            let mut buffer = None;
            device.CreateBuffer(&desc, None, Some(&mut buffer))?;
            buffer.expect("CreateBuffer reported success")
        };

        Ok(Self {
            device,
            context,
            shader,
            out_width,
            out_height,
            output,
            uav,
            constants,
            staging,
        })
    }

    /// Run the conversion for one captured texture. GPU-only; nothing is read back.
    ///
    /// `crop` is the rectangle of the texture to convert, in texels; `None` is
    /// the whole texture. A region camera's frame covers only part of its
    /// texture, so the caller must pass the region or the whole monitor is
    /// resized into a correctly shaped tensor. Refused rather than clamped when
    /// it does not fit.
    pub fn dispatch(
        &self,
        texture: &ID3D11Texture2D,
        scale: f32,
        bias: f32,
        channel_order: u32,
        crop: Option<super::converter12::Crop>,
    ) -> windows::core::Result<()> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };

        let crop = crop.unwrap_or(super::converter12::Crop {
            x: 0,
            y: 0,
            width: desc.Width,
            height: desc.Height,
        });
        let fits = crop.width > 0
            && crop.height > 0
            && crop.x as u64 + crop.width as u64 <= desc.Width as u64
            && crop.y as u64 + crop.height as u64 <= desc.Height as u64;
        if !fits {
            return Err(windows::core::Error::new(
                windows::Win32::Foundation::E_INVALIDARG,
                format!(
                    "crop {}x{} at ({}, {}) does not fit inside the {}x{} texture",
                    crop.width, crop.height, crop.x, crop.y, desc.Width, desc.Height
                ),
            ));
        }

        let srv = unsafe {
            let mut view_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                // The duplicated surface is BGRA8_UNORM; state it explicitly so
                // the fetch returns normalised floats rather than raw integers.
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                ViewDimension: windows::Win32::Graphics::Direct3D::D3D_SRV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            view_desc.Anonymous.Texture2D = D3D11_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
            };
            let mut srv = None;
            self.device
                .CreateShaderResourceView(texture, Some(&view_desc), Some(&mut srv))?;
            srv.expect("CreateShaderResourceView reported success")
        };

        let params = Params {
            out_width: self.out_width,
            out_height: self.out_height,
            src_width: desc.Width,
            src_height: desc.Height,
            scale,
            bias,
            channel_order,
            _pad: 0,
            crop_x: crop.x,
            crop_y: crop.y,
            crop_width: crop.width,
            crop_height: crop.height,
        };

        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context.Map(
                &self.constants,
                0,
                D3D11_MAP_WRITE_DISCARD,
                0,
                Some(&mut mapped),
            )?;
            std::ptr::copy_nonoverlapping(
                &params as *const Params as *const u8,
                mapped.pData as *mut u8,
                std::mem::size_of::<Params>(),
            );
            self.context.Unmap(&self.constants, 0);

            self.context.CSSetShader(&self.shader, None);
            self.context
                .CSSetShaderResources(0, Some(&[Some(srv.clone())]));
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(self.uav.clone())), None);
            self.context
                .CSSetConstantBuffers(0, Some(&[Some(self.constants.clone())]));

            // 8x8 threadgroups, rounded up to cover the output.
            let groups_x = self.out_width.div_ceil(8);
            let groups_y = self.out_height.div_ceil(8);
            self.context.Dispatch(groups_x, groups_y, 1);

            // Unbind so the next frame's SRV creation is not blocked by a stale
            // binding on the same resource.
            self.context.CSSetShaderResources(0, Some(&[None]));
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(&None), None);
        }
        Ok(())
    }

    /// Copy the result to the CPU. Verification only — the production path
    /// keeps the tensor on the GPU.
    pub fn read_back(&self) -> windows::core::Result<Vec<f32>> {
        let count = (self.out_width * self.out_height * 3) as usize;
        let mut out = vec![0f32; count];
        unsafe {
            self.context.CopyResource(&self.staging, &self.output);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            std::ptr::copy_nonoverlapping(mapped.pData as *const f32, out.as_mut_ptr(), count);
            self.context.Unmap(&self.staging, 0);
        }
        Ok(out)
    }

    /// Address of the output buffer, for milestone 3b's DirectML binding.
    pub fn output_buffer_address(&self) -> usize {
        use windows::core::Interface;
        self.output.as_raw() as usize
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// The declarations inside a shader's `cbuffer Params { ... };`.
    fn cbuffer_fields(shader: &str) -> Vec<&str> {
        let start = shader.find("cbuffer Params").expect("cbuffer Params");
        let open = start + shader[start..].find('{').expect("opening brace") + 1;
        let close = open + shader[open..].find("};").expect("closing brace");
        shader[open..close]
            .lines()
            .map(|line| line.split("//").next().unwrap_or("").trim())
            .filter(|line| line.ends_with(';'))
            .collect()
    }

    #[test]
    fn params_follow_hlsl_constant_buffer_packing() {
        // Twelve 4-byte values, no padding, and a multiple of 16 as D3D11
        // requires of a constant buffer's ByteWidth.
        assert_eq!(size_of::<Params>(), 48);
        assert_eq!(offset_of!(Params, out_width), 0);
        assert_eq!(offset_of!(Params, scale), 16);
        assert_eq!(offset_of!(Params, channel_order), 24);
        assert_eq!(offset_of!(Params, crop_x), 32);
        assert_eq!(offset_of!(Params, crop_height), 44);
    }

    #[test]
    fn params_mirror_the_shader_cbuffer() {
        assert_eq!(cbuffer_fields(SHADER_SOURCE).len() * 4, size_of::<Params>());
    }
}
