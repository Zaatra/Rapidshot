//! NV12 through the GPU's video processor: the other route to an encoder's
//! input, measured against `Converter12`'s `Nv12Texture` output.
//!
//! The video processor is a fixed-function block, the one video players use
//! to scale and convert, driven through D3D11. One `VideoProcessorBlt` takes
//! the captured BGRA texture -- the desktop image itself, on the device that
//! captured it -- crops it, scales it and converts it to NV12 into a texture on
//! that same device, which is where a hardware encoder reads it.
//!
//! What it cannot promise is the converter's exactness. The matrix, range,
//! chroma siting and scaling filter are the driver's; this asks for BT.709,
//! limited range, left-sited chroma (`DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709`)
//! and records whether the driver says it supports that conversion, but the
//! bytes differ by vendor and driver version. `tests` and the `nv12_routes`
//! benchmark measure how far they are from the converter on this machine.
//!
//! It needs no D3D12, which the oldest GPUs lack. Two things it does are up to the
//! driver, and can be asked for: turning a rotated display's picture upright
//! ([`VideoProcessorNv12::can_turn`]), and an output that an encoder on another device
//! can read ([`VideoProcessorNv12::shareable`]).

use windows::core::{Interface, Owned, BOOL, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709,
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_NV12, DXGI_RATIONAL, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{IDXGIDevice2, IDXGIResource1};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::converter12::{on_surface, Crop};

/// A source rectangle in texels of the input texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

pub struct VideoProcessorNv12 {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    video_context: ID3D11VideoContext1,
    video_device: ID3D11VideoDevice,
    enumerator: ID3D11VideoProcessorEnumerator,
    processor: ID3D11VideoProcessor,
    output: ID3D11Texture2D,
    output_view: ID3D11VideoProcessorOutputView,
    staging: Option<ID3D11Texture2D>,
    /// Takes a corner of the output, for `wait`.
    corner: ID3D11Texture2D,
    /// The input view for the last texture seen, keyed by its address. A
    /// desktop surface keeps its address across frames, so this is one view
    /// for the life of a capture rather than one per frame.
    cached_input: Option<(usize, ID3D11VideoProcessorInputView)>,
    can_turn: bool,
    shareable: bool,
    pub input_width: u32,
    pub input_height: u32,
    pub out_width: u32,
    pub out_height: u32,
    /// Whether the driver says it supports exactly the conversion asked for
    /// (`CheckVideoProcessorFormatConversion`). `None` when it cannot be asked.
    pub conversion_supported: Option<bool>,
}

/// Whether the texture can be opened on another device, tried on its own one.
fn opens_elsewhere(texture: &ID3D11Texture2D) -> windows::core::Result<()> {
    unsafe {
        let handle = texture.cast::<IDXGIResource1>()?.CreateSharedHandle(
            None,
            GENERIC_ALL.0,
            PCWSTR::null(),
        )?;
        let opened = texture
            .GetDevice()?
            .cast::<ID3D11Device1>()
            .and_then(|device| device.OpenSharedResource1::<ID3D11Texture2D>(handle));
        let _ = CloseHandle(handle);
        opened.map(|_| ())
    }
}

fn invalid(message: &str) -> windows::core::Error {
    windows::core::Error::new(windows::Win32::Foundation::E_INVALIDARG, message)
}

impl VideoProcessorNv12 {
    /// A processor converting `input_width` x `input_height` BGRA textures on
    /// `device` into an `out_width` x `out_height` NV12 texture. For a rotated
    /// display the input is as it is stored, and the output is upright.
    pub fn new(
        device: &ID3D11Device,
        input_width: u32,
        input_height: u32,
        out_width: u32,
        out_height: u32,
    ) -> windows::core::Result<Self> {
        if out_width == 0
            || out_height == 0
            || !out_width.is_multiple_of(2)
            || !out_height.is_multiple_of(2)
        {
            return Err(invalid(
                "NV12 output needs a non-zero, even width and height",
            ));
        }
        let video_device: ID3D11VideoDevice = device.cast().map_err(|error| {
            windows::core::Error::new(
                error.code(),
                "this graphics driver has no Direct3D 11 video interface",
            )
        })?;
        let context = unsafe { device.GetImmediateContext()? };
        let video_context: ID3D11VideoContext1 = context.cast()?;

        let rate = DXGI_RATIONAL {
            Numerator: 60,
            Denominator: 1,
        };
        let content = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
            InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            InputFrameRate: rate,
            InputWidth: input_width,
            InputHeight: input_height,
            OutputFrameRate: rate,
            OutputWidth: out_width,
            OutputHeight: out_height,
            Usage: D3D11_VIDEO_USAGE_OPTIMAL_SPEED,
        };
        let enumerator = unsafe { video_device.CreateVideoProcessorEnumerator(&content)? };
        let supports = |format: DXGI_FORMAT, flag: D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT| -> bool {
            unsafe { enumerator.CheckVideoProcessorFormat(format) }
                .map(|f| f & flag.0 as u32 != 0)
                .unwrap_or(false)
        };
        if !supports(
            DXGI_FORMAT_B8G8R8A8_UNORM,
            D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT,
        ) {
            return Err(invalid("this video processor does not take BGRA input"));
        }
        if !supports(
            DXGI_FORMAT_NV12,
            D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT,
        ) {
            return Err(invalid("this video processor does not write NV12"));
        }
        let conversion_supported = enumerator
            .cast::<ID3D11VideoProcessorEnumerator1>()
            .ok()
            .and_then(|e| unsafe {
                e.CheckVideoProcessorFormatConversion(
                    DXGI_FORMAT_B8G8R8A8_UNORM,
                    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
                    DXGI_FORMAT_NV12,
                    DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709,
                )
                .ok()
            })
            .map(|b: BOOL| b.as_bool());
        let processor = unsafe { video_device.CreateVideoProcessor(&enumerator, 0)? };

        let mut caps = D3D11_VIDEO_PROCESSOR_CAPS::default();
        unsafe { enumerator.GetVideoProcessorCaps(&mut caps)? };
        let can_turn = caps.FeatureCaps & D3D11_VIDEO_PROCESSOR_FEATURE_CAPS_ROTATION.0 as u32 != 0;

        // Sharing NV12 is optional too, and a driver may say no at any of the steps.
        let output = |bind: i32, misc: i32| unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: out_width,
                Height: out_height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: bind as u32,
                CPUAccessFlags: 0,
                MiscFlags: misc as u32,
            };
            let mut texture = None;
            device.CreateTexture2D(&desc, None, Some(&mut texture))?;
            Ok::<_, windows::core::Error>(texture.expect("CreateTexture2D reported success"))
        };
        let output_view = |output: &ID3D11Texture2D| unsafe {
            let desc = D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
                ViewDimension: D3D11_VPOV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_VPOV { MipSlice: 0 },
                },
            };
            let mut view = None;
            video_device.CreateVideoProcessorOutputView(
                output,
                &enumerator,
                &desc,
                Some(&mut view),
            )?;
            Ok::<_, windows::core::Error>(
                view.expect("CreateVideoProcessorOutputView reported success"),
            )
        };
        let shared = output(
            D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0,
            D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0,
        )
        .and_then(|texture| {
            opens_elsewhere(&texture)?;
            let view = output_view(&texture)?;
            Ok((texture, view))
        });
        let shareable = shared.is_ok();
        let corner = unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 2,
                Height: 2,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let mut texture = None;
            device.CreateTexture2D(&desc, None, Some(&mut texture))?;
            texture.expect("CreateTexture2D reported success")
        };
        let (output, output_view) = shared.or_else(|_| {
            let texture = output(D3D11_BIND_RENDER_TARGET.0, 0)?;
            let view = output_view(&texture)?;
            Ok::<_, windows::core::Error>((texture, view))
        })?;

        unsafe {
            video_context.VideoProcessorSetStreamFrameFormat(
                &processor,
                0,
                D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            );
            // No driver "enhancements": they change the pixels by heuristic.
            video_context.VideoProcessorSetStreamAutoProcessingMode(&processor, 0, false);
            video_context.VideoProcessorSetStreamColorSpace1(
                &processor,
                0,
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
            );
            video_context.VideoProcessorSetOutputColorSpace1(
                &processor,
                DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709,
            );
            let whole = RECT {
                left: 0,
                top: 0,
                right: out_width as i32,
                bottom: out_height as i32,
            };
            video_context.VideoProcessorSetStreamDestRect(&processor, 0, true, Some(&whole));
            video_context.VideoProcessorSetOutputTargetRect(&processor, true, Some(&whole));
        }

        Ok(Self {
            device: device.clone(),
            context,
            video_context,
            video_device,
            enumerator,
            processor,
            output,
            output_view,
            staging: None,
            corner,
            cached_input: None,
            can_turn,
            shareable,
            input_width,
            input_height,
            out_width,
            out_height,
            conversion_supported,
        })
    }

    /// The NV12 texture, on the input's device: what an encoder reads.
    pub fn output(&self) -> &ID3D11Texture2D {
        &self.output
    }

    /// Whether another device on this GPU can read [`output`](Self::output), as
    /// [`Encoder`](crate::encoder::Encoder) does. After `process`, `wait` before it does.
    pub fn shareable(&self) -> bool {
        self.shareable
    }

    /// Whether the driver turns pictures, as `process_turned` needs for any but 0 turns.
    pub fn can_turn(&self) -> bool {
        self.can_turn
    }

    fn input_view(
        &mut self,
        texture: &ID3D11Texture2D,
    ) -> windows::core::Result<ID3D11VideoProcessorInputView> {
        let key = texture.as_raw() as usize;
        if let Some((cached, view)) = &self.cached_input {
            if *cached == key {
                return Ok(view.clone());
            }
        }
        // The driver would take another size without a word, and read the wrong part.
        let mut found = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut found) };
        if (found.Width, found.Height) != (self.input_width, self.input_height)
            || found.Format != DXGI_FORMAT_B8G8R8A8_UNORM
            || unsafe { texture.GetDevice()? } != self.device
        {
            return Err(invalid(&format!(
                "this was made for {}x{} BGRA pictures of one device, and here is another: \
                 {}x{}, {:?}",
                self.input_width, self.input_height, found.Width, found.Height, found.Format
            )));
        }
        let desc = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
            FourCC: 0,
            ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
            Anonymous: D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0 {
                Texture2D: D3D11_TEX2D_VPIV {
                    MipSlice: 0,
                    ArraySlice: 0,
                },
            },
        };
        let mut view = None;
        unsafe {
            self.video_device.CreateVideoProcessorInputView(
                texture,
                &self.enumerator,
                &desc,
                Some(&mut view),
            )?;
        }
        let view = view.expect("CreateVideoProcessorInputView reported success");
        self.cached_input = Some((key, view.clone()));
        Ok(view)
    }

    /// Convert `texture` (or the `crop` of it) into the NV12 output, scaled to
    /// the output size. Waits until the picture is in `texture`, submits the work and returns; `wait` blocks until the
    /// GPU has finished it.
    pub fn process(
        &mut self,
        texture: &ID3D11Texture2D,
        crop: Option<SourceRect>,
    ) -> windows::core::Result<()> {
        self.process_turned(texture, crop, 0)
    }

    /// `process` for a rotated display, whose surface is stored unrotated. `turns` is how
    /// many quarter turns clockwise bring it upright, and `crop` is of the upright
    /// picture, both as for `Converter12::process`.
    pub fn process_turned(
        &mut self,
        texture: &ID3D11Texture2D,
        crop: Option<SourceRect>,
        turns: u32,
    ) -> windows::core::Result<()> {
        if turns > 3 {
            return Err(invalid(&format!(
                "turns is 0 to 3 quarter turns, got {turns}"
            )));
        }
        if turns != 0 && !self.can_turn {
            return Err(windows::core::Error::new(
                windows::Win32::Graphics::Dxgi::DXGI_ERROR_UNSUPPORTED,
                "this GPU's video processor does not turn pictures, so it cannot convert a \
                 rotated display's",
            ));
        }
        let stored = (self.input_width, self.input_height);
        let (width, height) = if turns % 2 == 1 {
            (stored.1, stored.0)
        } else {
            stored
        };
        let shown = match crop {
            None => Crop {
                x: 0,
                y: 0,
                width,
                height,
            },
            Some(c)
                if 0 <= c.left
                    && c.left < c.right
                    && c.right as u32 <= width
                    && 0 <= c.top
                    && c.top < c.bottom
                    && c.bottom as u32 <= height =>
            {
                Crop {
                    x: c.left as u32,
                    y: c.top as u32,
                    width: (c.right - c.left) as u32,
                    height: (c.bottom - c.top) as u32,
                }
            }
            Some(c) => {
                return Err(invalid(&format!(
                    "{c:?} is not inside the {width}x{height} picture"
                )))
            }
        };
        let view = self.input_view(texture)?;
        // What was drawn or copied into the texture may still be waiting to be sent to the
        // GPU, and the video processor overtakes it.
        wait_for_device(&self.device, &self.context)?;
        let source = on_surface(shown, stored, turns);
        let rect = RECT {
            left: source.x as i32,
            top: source.y as i32,
            right: (source.x + source.width) as i32,
            bottom: (source.y + source.height) as i32,
        };
        unsafe {
            if self.can_turn {
                self.video_context.VideoProcessorSetStreamRotation(
                    &self.processor,
                    0,
                    turns != 0,
                    // Clockwise, and numbered by quarter turns.
                    D3D11_VIDEO_PROCESSOR_ROTATION(turns as i32),
                );
            }
            self.video_context.VideoProcessorSetStreamSourceRect(
                &self.processor,
                0,
                true,
                Some(&rect),
            );
            let stream = D3D11_VIDEO_PROCESSOR_STREAM {
                Enable: true.into(),
                // Borrowed: the call reads the pointer and the ManuallyDrop
                // must not keep a reference nothing would release.
                pInputSurface: std::mem::transmute_copy(&view),
                ..Default::default()
            };
            self.video_context.VideoProcessorBlt(
                &self.processor,
                &self.output_view,
                0,
                &[stream],
            )?;
        }
        Ok(())
    }

    /// Block until the output holds the picture, for any device.
    ///
    /// The video processor can be an engine of its own, and `wait_for_device` hears from
    /// the 3D engine, which does not wait for the other. A copy out of the output has to
    /// wait for it, and the event for the copy.
    pub fn wait(&self) -> windows::core::Result<()> {
        let corner = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: 2,
            bottom: 2,
            back: 1,
        };
        unsafe {
            self.context.CopySubresourceRegion(
                &self.corner,
                0,
                0,
                0,
                0,
                &self.output,
                0,
                Some(&corner),
            );
        }
        wait_for_device(&self.device, &self.context)
    }

    /// The output as tightly packed NV12 bytes (Y rows, then Cb/Cr rows), the
    /// layout `Converter12` reads back, so the two can be compared directly.
    pub fn read_back(&mut self) -> windows::core::Result<Vec<u8>> {
        if self.staging.is_none() {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: self.out_width,
                Height: self.out_height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut texture = None;
            unsafe {
                self.device
                    .CreateTexture2D(&desc, None, Some(&mut texture))?
            };
            self.staging = texture;
        }
        let staging = self.staging.clone().expect("created above");
        read_back_nv12(
            &self.context,
            &staging,
            &self.output,
            self.out_width,
            self.out_height,
        )
    }
}

/// Copy an NV12 texture through `staging` and pack it as Y rows then Cb/Cr rows.
pub fn read_back_nv12(
    context: &ID3D11DeviceContext,
    staging: &ID3D11Texture2D,
    texture: &ID3D11Texture2D,
    width: u32,
    height: u32,
) -> windows::core::Result<Vec<u8>> {
    let (width, height) = (width as usize, height as usize);
    let mut out = Vec::with_capacity(width * height * 3 / 2);
    unsafe {
        context.CopyResource(staging, texture);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        let base = mapped.pData as *const u8;
        let pitch = mapped.RowPitch as usize;
        // D3D11 maps NV12 as one block: the Y plane, then the Cb/Cr plane
        // starting `height` rows down, at the same pitch.
        for row in 0..height + height / 2 {
            out.extend_from_slice(std::slice::from_raw_parts(base.add(row * pitch), width));
        }
        context.Unmap(staging, 0);
    }
    Ok(out)
}

/// Block until the GPU has finished what was drawn, copied or computed on `device`. Not
/// what its video processor does: see [`VideoProcessorNv12::wait`].
pub fn wait_for_device(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
) -> windows::core::Result<()> {
    unsafe {
        let done = Owned::new(CreateEventW(None, true, false, None)?);
        // Sends off what is recorded, and sets the event when all of it is finished.
        // The thread sleeps meanwhile: asking a query over and over took it a core.
        context
            .GetDevice()?
            .cast::<IDXGIDevice2>()?
            .EnqueueSetEvent(*done)?;
        // Nothing promises the event for a GPU that was lost.
        while WaitForSingleObject(*done, 100) != WAIT_OBJECT_0 {
            device.GetDeviceRemovedReason()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::converter12::{Converter12, Matrix, OutputFormat, Sampling, ToneMap, YuvOptions};
    use crate::encoder::{Codec, Encoder, Error, Output, Rate, Settings};
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
    use windows::Win32::Graphics::Dxgi::IDXGIDevice;

    fn device() -> Option<ID3D11Device> {
        let mut device = None;
        let made = unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
        };
        let device = made.ok().and(device)?;
        // Windows' own software driver has none. A real one has to.
        if device.cast::<ID3D11VideoDevice>().is_err() {
            let adapter = unsafe { device.cast::<IDXGIDevice>().unwrap().GetAdapter() };
            let vendor = unsafe { adapter.unwrap().GetDesc() }.unwrap().VendorId;
            assert_eq!(vendor, 0x1414, "a GPU without a video interface");
            eprintln!("skipped: the software driver has no video interface");
            return None;
        }
        Some(device)
    }

    /// Smooth, so that the two routes' filters agree, and different in each corner.
    fn picture(device: &ID3D11Device, width: u32, height: u32) -> ID3D11Texture2D {
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let (across, down) = (x * 255 / width, y * 255 / height);
                pixels.extend([across as u8, down as u8, (255 - across / 2) as u8, 255]);
            }
        }
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0)
                as u32,
        };
        let data = D3D11_SUBRESOURCE_DATA {
            pSysMem: pixels.as_ptr().cast(),
            SysMemPitch: width * 4,
            SysMemSlicePitch: 0,
        };
        let mut texture = None;
        unsafe {
            device
                .CreateTexture2D(&desc, Some(&data), Some(&mut texture))
                .unwrap();
        }
        let texture = texture.unwrap();
        wait_for_device(device, &unsafe { device.GetImmediateContext() }.unwrap()).unwrap();
        texture
    }

    #[test]
    fn a_picture_that_was_just_uploaded_is_the_one_converted() {
        for _ in 0..5 {
            // The first of a new device came out black.
            let Some(device) = device() else { return };
            let texture = crate::screen::texture(&device, 640, 360).unwrap();
            let mut vp = VideoProcessorNv12::new(&device, 640, 360, 640, 360).unwrap();
            for grey in [200u8, 60, 130] {
                let pixels = vec![grey; 640 * 360 * 4];
                unsafe {
                    let context = device.GetImmediateContext().unwrap();
                    let bytes = pixels.as_ptr().cast();
                    context.UpdateSubresource(&texture, 0, None, bytes, 640 * 4, 0);
                }
                vp.process(&texture, None).unwrap();
                vp.wait().unwrap();
                let luma = vp.read_back().unwrap()[640 * 180 + 320] as i32;
                let expected = 16 + grey as i32 * 219 / 255;
                assert!((luma - expected).abs() <= 2, "{luma}, not {expected}");
            }
        }
    }

    #[test]
    fn a_picture_of_another_size_or_device_is_refused() {
        let Some(device) = device() else { return };
        let mut vp = VideoProcessorNv12::new(&device, 640, 360, 640, 360).unwrap();
        vp.process(&picture(&device, 640, 360), None).unwrap();
        for other in [
            picture(&device, 640, 400),
            picture(&self::device().unwrap(), 640, 360),
        ] {
            let error = vp.process(&other, None).unwrap_err();
            assert!(error.message().contains("here is another"), "{error}");
        }
    }

    /// The mean difference, of the brightness and of the colour.
    fn apart(a: &[u8], b: &[u8], pixels: usize) -> (f64, f64) {
        assert_eq!((a.len(), b.len()), (pixels * 3 / 2, pixels * 3 / 2));
        let mean = |a: &[u8], b: &[u8]| {
            let sum: u64 = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as u64).sum();
            sum as f64 / a.len() as f64
        };
        (
            mean(&a[..pixels], &b[..pixels]),
            mean(&a[pixels..], &b[pixels..]),
        )
    }

    #[test]
    fn a_rotated_picture_comes_out_as_from_the_other_converter() {
        let Some(device) = device() else {
            eprintln!("skipped: no D3D11 device");
            return;
        };
        let (width, height) = (640, 368);
        let frame = picture(&device, width, height);
        let part = SourceRect {
            left: 32,
            top: 64,
            right: 288,
            bottom: 256,
        };
        for turns in 0..4 {
            let upright = if turns % 2 == 1 {
                (height, width)
            } else {
                (width, height)
            };
            for (crop, (w, h)) in [
                (None, upright),
                (Some(part), (256, 192)),
                (Some(part), (128, 96)),
            ] {
                let mut vp = VideoProcessorNv12::new(&device, width, height, w, h).unwrap();
                if turns != 0 && !vp.can_turn() {
                    let refused = vp.process_turned(&frame, crop, turns).unwrap_err();
                    assert!(refused.message().contains("does not turn"));
                    continue;
                }
                vp.process_turned(&frame, crop, turns).unwrap();
                let got = vp.read_back().unwrap();

                let yuv = YuvOptions {
                    matrix: Matrix::Bt709,
                    full_range: false,
                };
                let made = Converter12::new(
                    &frame,
                    w,
                    h,
                    Sampling::Bilinear,
                    OutputFormat::Nv12,
                    yuv,
                    1,
                    None,
                );
                let Ok(converter) = made else {
                    eprintln!("not compared: no D3D12");
                    continue;
                };
                let crops: Vec<Crop> = crop
                    .iter()
                    .map(|c| Crop {
                        x: c.left as u32,
                        y: c.top as u32,
                        width: (c.right - c.left) as u32,
                        height: (c.bottom - c.top) as u32,
                    })
                    .collect();
                converter
                    .process(
                        &frame,
                        1,
                        [1.0; 3],
                        [0.0; 3],
                        0,
                        ToneMap::None,
                        turns,
                        &crops,
                        &[],
                    )
                    .unwrap();
                let want = converter.read_back().unwrap();
                let (luma, chroma) = apart(&got, &want, (w * h) as usize);
                eprintln!("{turns} turns, {crop:?} to {w}x{h}: {luma:.2} {chroma:.2}");
                assert!(
                    luma < 1.5 && chroma < 1.5,
                    "{turns} turns, {crop:?}: {luma} {chroma}"
                );
            }
        }
    }

    #[test]
    fn turning_does_not_stay_for_the_next_picture() {
        let Some(device) = device() else {
            return;
        };
        let frame = picture(&device, 256, 256);
        let mut vp = VideoProcessorNv12::new(&device, 256, 256, 256, 256).unwrap();
        vp.process(&frame, None).unwrap();
        let upright = vp.read_back().unwrap();
        if vp.can_turn() {
            vp.process_turned(&frame, None, 1).unwrap();
            assert!(apart(&vp.read_back().unwrap(), &upright, 256 * 256).0 > 10.0);
        }
        vp.process(&frame, None).unwrap();
        assert!(vp.read_back().unwrap() == upright);
    }

    #[test]
    fn what_cannot_be_is_refused() {
        let Some(device) = device() else {
            return;
        };
        let frame = picture(&device, 320, 192);
        let mut vp = VideoProcessorNv12::new(&device, 320, 192, 64, 64).unwrap();
        assert!(vp.process_turned(&frame, None, 4).is_err());
        let to = |right, bottom| {
            Some(SourceRect {
                left: 0,
                top: 0,
                right,
                bottom,
            })
        };
        for crop in [to(321, 10), to(10, 193), to(0, 10), to(-5, 10)] {
            assert!(vp.process(&frame, crop).is_err(), "{crop:?}");
        }
        assert!(vp.process(&frame, to(320, 192)).is_ok());
        if vp.can_turn() {
            // Upright it is 192 wide and 320 high.
            assert!(vp.process_turned(&frame, to(320, 192), 1).is_err());
            assert!(vp.process_turned(&frame, to(192, 320), 1).is_ok());
        }
    }

    #[test]
    fn another_device_sees_each_picture_after_the_wait() {
        let (Some(here), Some(there)) = (device(), device()) else {
            return;
        };
        let (width, height) = (1920, 1080);
        let frame = picture(&here, width, height);
        let mut vp = VideoProcessorNv12::new(&here, width, height, width, height).unwrap();
        if !vp.shareable() {
            eprintln!("skipped: this driver does not share NV12");
            return;
        }
        let (shared, context) = unsafe {
            let handle = vp
                .output()
                .cast::<IDXGIResource1>()
                .unwrap()
                .CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null())
                .unwrap();
            let shared: ID3D11Texture2D = there
                .cast::<ID3D11Device1>()
                .unwrap()
                .OpenSharedResource1(handle)
                .unwrap();
            let _ = CloseHandle(handle);
            (shared, there.GetImmediateContext().unwrap())
        };
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { shared.GetDesc(&mut desc) };
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
        desc.MiscFlags = 0;
        let mut staging = None;
        unsafe { there.CreateTexture2D(&desc, None, Some(&mut staging)) }.unwrap();
        let staging = staging.unwrap();
        let here = unsafe { here.GetImmediateContext() }.unwrap();
        for i in 0..30 {
            let (grey, luma) = [(40u8, 30..70), (200, 170..210)][i % 2].clone();
            let pixels = vec![grey; (width * height * 4) as usize];
            unsafe {
                here.UpdateSubresource(&frame, 0, None, pixels.as_ptr().cast(), width * 4, 0);
            }
            vp.process(&frame, None).unwrap();
            vp.wait().unwrap();
            let seen = read_back_nv12(&context, &staging, &shared, width, height).unwrap();
            let seen = &seen[..(width * height) as usize];
            let old = seen.iter().filter(|value| !luma.contains(*value)).count();
            assert_eq!(old, 0, "picture {i} was not finished");
        }
    }

    #[test]
    fn the_encoder_reads_its_output() {
        let Some(device) = device() else {
            return;
        };
        let frame = picture(&device, 640, 368);
        let mut vp = VideoProcessorNv12::new(&device, 640, 368, 640, 368).unwrap();
        let settings = Settings::new(Codec::H264, 60_000, Rate::Bitrate(8_000_000));
        let mut encoder = match Encoder::new(vp.output(), settings) {
            Ok(encoder) => encoder,
            Err(Error::Unsupported(why)) => {
                eprintln!("skipped: {why}");
                return;
            }
            Err(e) => panic!("{e:?}"),
        };
        assert!(vp.shareable());
        let mut size = |texture: &ID3D11Texture2D| {
            vp.process(texture, None).unwrap();
            vp.wait().unwrap();
            match encoder.encode(false).unwrap() {
                Output::Packet(packet) => packet.bytes.len(),
                _ => panic!("no packet"),
            }
        };
        for _ in 0..20 {
            size(&frame);
        }
        let still = size(&frame);
        // Many edges, so it cannot be cheap to encode.
        let checks: Vec<u8> = (0..640 * 368)
            .flat_map(|i| {
                [if (i % 640 / 5 + i / 640 / 5) % 2 == 0 {
                    0
                } else {
                    255
                }; 4]
            })
            .collect();
        unsafe {
            let context = device.GetImmediateContext().unwrap();
            context.UpdateSubresource(&frame, 0, None, checks.as_ptr().cast(), 640 * 4, 0);
        }
        let changed = size(&frame);
        assert!(
            changed > 5 * still,
            "it saw the new picture: {still} then {changed}"
        );
    }

    #[test]
    fn a_texture_that_cannot_be_shared_is_named() {
        let Some(device) = device() else {
            return;
        };
        let desc = D3D11_TEXTURE2D_DESC {
            Width: 64,
            Height: 64,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_NV12,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }.unwrap();
        let settings = Settings::new(Codec::H264, 60_000, Rate::Bitrate(8_000_000));
        let error = Encoder::new(&texture.unwrap(), settings).err().unwrap();
        assert!(matches!(&error, Error::Unsupported(m) if m.contains("cannot be shared")));
    }
}
