//! "Is this the same picture as the last one?", for a captured texture and before
//! anything is converted.
//!
//! Windows can hand over a new frame of the same picture: a window left out of the capture
//! (`WDA_EXCLUDEFROMCAPTURE`) makes one with each repaint, and nothing that comes with the
//! frame says so. Only the pixels do.
//!
//! A compute shader compares the captured surface with our copy of the last picture, in
//! every bit, and 8 bytes come back to the CPU. Only a picture that changed is copied: the
//! surface belongs to Windows and is drawn over.
//!
//! It is exact, and whatever cannot be compared is a change. One thing gets lost: which
//! NaN an HDR value is. Drivers do not keep that when they copy, and it is not to be seen.
//! It needs Direct3D 11 alone, as [`VideoProcessorNv12`](crate::video_processor) does.
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::converter12::{compile_for, on_surface, Crop, SUPPORTED_SOURCE_FORMATS};
use crate::video_processor::wait_for_device;

type Res<T> = windows::core::Result<T>;

/// Compared as bits, not as numbers: 0 and -0 would be the same and NaN never the same as
/// itself, and an HDR desktop can hold them.
const SHADER: &str = r#"
Texture2D<float4> New : register(t0);
Texture2D<float4> Last : register(t1);
RWByteAddressBuffer Answer : register(u0);
cbuffer Params : register(b0) { uint2 From; uint2 Size; };

[numthreads(16, 16, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (all(id.xy < Size) && any(asuint(New[From + id.xy]) != asuint(Last[id.xy])))
        Answer.Store(0, 1);
    if (all(id == 0))
        Answer.Store(4, 1); // it ran
}
"#;

/// What has to stay the same for two pictures to be comparable at all.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Kind {
    source: u64,
    turns: u32,
    format: DXGI_FORMAT,
    surface: (u32, u32),
    part: Crop,
}

/// Compares each picture with the one before. Costs nothing until the first call of
/// [`changed`](Self::changed); from then on it keeps a copy of the picture, 8 MB at
/// 1920x1080.
///
/// Use it on the thread that captures: it shares the capturing device's context.
#[derive(Default)]
pub struct PictureCheck {
    compare: Option<Compare>,
    /// Of the picture in the copy.
    last: Option<Kind>,
}

// SAFETY: D3D11 devices, resources and views are free-threaded. The immediate context is
// not, but releasing it is only a reference count, and `changed` uses it while the caller
// holds the captured frame, which keeps the camera off it. As `Preprocessor`.
unsafe impl Send for PictureCheck {}

impl PictureCheck {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `texture` shows anything else than at the last call, in any bit of any
    /// pixel. Waits for the GPU's answer.
    ///
    /// `crop` is the part that matters, of the upright picture, and `turns` how many
    /// quarter turns clockwise bring it upright, both as for `Converter12::process`.
    /// `source` is a number of your choice that tells one display or window from another.
    ///
    /// The first picture is a change, and so is the first after one of these, the size, the
    /// format or the GPU has become another, or after an error.
    pub fn changed(
        &mut self,
        texture: &ID3D11Texture2D,
        crop: Option<Crop>,
        turns: u32,
        source: u64,
    ) -> Res<bool> {
        // Put back only once the copy of this picture is known to be there.
        let last = self.last.take();
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        let kind = Kind {
            source,
            turns,
            format: desc.Format,
            surface: (desc.Width, desc.Height),
            part: part(&desc, crop, turns)?,
        };
        let device = unsafe { texture.GetDevice()? };
        let size = (kind.part.width, kind.part.height);
        let fits = |c: &Compare| c.device == device && c.format == kind.format && c.size == size;
        let kept = self.compare.take().filter(fits);
        // Of another device there is nothing to compare with, whatever `last` says.
        let comparable = kept.is_some() && last == Some(kind);
        let mut compare = match kept {
            Some(compare) => compare,
            None => Compare::new(device, kind.format, size)?,
        };
        let changed = !comparable || compare.differs(texture, &desc, kind.part)?;
        if changed {
            compare.copy(texture, kind.part, &compare.last.0);
        }
        self.compare = Some(compare);
        self.last = Some(kind);
        Ok(changed)
    }

    /// The next picture is a change, whatever it shows. For when the last one did not get
    /// to where it should, or you will do something else with the next. Also gives the
    /// memory back.
    pub fn forget(&mut self) {
        *self = Self::default();
    }
}

fn invalid(message: String) -> windows::core::Error {
    windows::core::Error::new(E_INVALIDARG, message)
}

/// The part of the surface to look at. A copy from outside it, or from several samples a
/// pixel, would fail without a word, and nothing would ever change.
fn part(desc: &D3D11_TEXTURE2D_DESC, crop: Option<Crop>, turns: u32) -> Res<Crop> {
    if turns > 3 {
        return Err(invalid(format!(
            "turns is 0 to 3 quarter turns, got {turns}"
        )));
    }
    if desc.SampleDesc.Count != 1 {
        return Err(invalid("a texture with several samples a pixel".into()));
    }
    let surface = (desc.Width, desc.Height);
    let (width, height) = if turns % 2 == 1 {
        (surface.1, surface.0)
    } else {
        surface
    };
    let crop = crop.unwrap_or(Crop {
        x: 0,
        y: 0,
        width,
        height,
    });
    let inside = |from: u32, length: u32, whole: u32| {
        length > 0 && from.checked_add(length).is_some_and(|end| end <= whole)
    };
    if !inside(crop.x, crop.width, width) || !inside(crop.y, crop.height, height) {
        return Err(invalid(format!(
            "{crop:?} is not inside the {width}x{height} picture"
        )));
    }
    Ok(on_surface(crop, surface, turns))
}

fn made<T>(what: &str, make: impl FnOnce(&mut Option<T>) -> Res<()>) -> Res<T> {
    let mut out = None;
    make(&mut out)?;
    out.ok_or_else(|| windows::core::Error::new(E_FAIL, format!("{what} gave nothing")))
}

/// A texture that a shader can read.
fn readable(device: &ID3D11Device, size: (u32, u32), format: DXGI_FORMAT) -> Res<Readable> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: size.0,
        Height: size.1,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let texture: ID3D11Texture2D = made("CreateTexture2D", |out| unsafe {
        device.CreateTexture2D(&desc, None, Some(out))
    })?;
    let view = view(device, &texture)?;
    Ok((texture, view))
}

fn view(device: &ID3D11Device, texture: &ID3D11Texture2D) -> Res<ID3D11ShaderResourceView> {
    made("CreateShaderResourceView", |out| unsafe {
        device.CreateShaderResourceView(texture, None, Some(out))
    })
}

type Readable = (ID3D11Texture2D, ID3D11ShaderResourceView);

/// For one device, format and size.
struct Compare {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    format: DXGI_FORMAT,
    size: (u32, u32),
    shader: ID3D11ComputeShader,
    last: Readable,
    /// For a picture that a shader cannot read where it is.
    new: Option<Readable>,
    /// Where the part begins, and its size.
    params: ID3D11Buffer,
    answer: ID3D11Buffer,
    answer_view: ID3D11UnorderedAccessView,
    readback: ID3D11Buffer,
}

impl Compare {
    fn new(device: ID3D11Device, format: DXGI_FORMAT, size: (u32, u32)) -> Res<Self> {
        if !SUPPORTED_SOURCE_FORMATS.contains(&format) {
            return Err(invalid(format!(
                "no captured picture has the format {format:?}"
            )));
        }
        let code = compile_for(SHADER, c"cs_5_0", "picture check")?;
        let buffer = |bytes, usage: D3D11_USAGE, bind: D3D11_BIND_FLAG, cpu, misc| {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: bytes,
                Usage: usage,
                BindFlags: bind.0 as u32,
                CPUAccessFlags: cpu,
                MiscFlags: misc,
                StructureByteStride: 0,
            };
            made("CreateBuffer", |out| unsafe {
                device.CreateBuffer(&desc, None, Some(out))
            })
        };
        let answer = buffer(
            8,
            D3D11_USAGE_DEFAULT,
            D3D11_BIND_UNORDERED_ACCESS,
            0,
            D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
        )?;
        let raw = D3D11_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
            Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D11_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: 2,
                    Flags: D3D11_BUFFER_UAV_FLAG_RAW.0 as u32,
                },
            },
        };
        Ok(Self {
            context: unsafe { device.GetImmediateContext()? },
            format,
            size,
            shader: made("CreateComputeShader", |out| unsafe {
                let bytes = std::slice::from_raw_parts(
                    code.GetBufferPointer().cast::<u8>(),
                    code.GetBufferSize(),
                );
                device.CreateComputeShader(bytes, None, Some(out))
            })?,
            last: readable(&device, size, format)?,
            new: None,
            params: buffer(16, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0)?,
            answer_view: made("CreateUnorderedAccessView", |out| unsafe {
                device.CreateUnorderedAccessView(&answer, Some(&raw), Some(out))
            })?,
            answer,
            readback: buffer(
                8,
                D3D11_USAGE_STAGING,
                D3D11_BIND_FLAG(0),
                D3D11_CPU_ACCESS_READ.0 as u32,
                0,
            )?,
            device,
        })
    }

    fn copy(&self, texture: &ID3D11Texture2D, part: Crop, to: &ID3D11Texture2D) {
        let from = D3D11_BOX {
            left: part.x,
            top: part.y,
            front: 0,
            right: part.x + part.width,
            bottom: part.y + part.height,
            back: 1,
        };
        unsafe {
            self.context
                .CopySubresourceRegion(to, 0, 0, 0, 0, texture, 0, Some(&from));
        }
    }

    fn differs(
        &mut self,
        texture: &ID3D11Texture2D,
        desc: &D3D11_TEXTURE2D_DESC,
        part: Crop,
    ) -> Res<bool> {
        let direct = desc.BindFlags & D3D11_BIND_SHADER_RESOURCE.0 as u32 != 0;
        let (new, from) = if direct {
            (view(&self.device, texture)?, [part.x, part.y])
        } else {
            if self.new.is_none() {
                self.new = Some(readable(&self.device, self.size, self.format)?);
            }
            let (own, view) = self.new.as_ref().expect("made above");
            self.copy(texture, part, own);
            (view.clone(), [0, 0])
        };
        let context = &self.context;
        let (width, height) = self.size;
        let params = [from[0], from[1], width, height];
        let [differ, ran] = unsafe {
            context.UpdateSubresource(&self.params, 0, None, params.as_ptr().cast(), 0, 0);
            context.ClearUnorderedAccessViewUint(&self.answer_view, &[0; 4]);
            context.CSSetShader(&self.shader, None);
            context.CSSetShaderResources(0, Some(&[Some(new), Some(self.last.1.clone())]));
            context.CSSetUnorderedAccessViews(0, 1, Some(&Some(self.answer_view.clone())), None);
            context.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            context.Dispatch(width.div_ceil(16), height.div_ceil(16), 1);
            // The next picture is drawn and copied into these.
            context.CSSetShaderResources(0, Some(&[None, None]));
            context.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            context.CSSetConstantBuffers(0, Some(&[None]));
            context.CSSetShader(None, None);
            context.CopyResource(&self.readback, &self.answer);
            wait_for_device(&self.device, context)?;
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&self.readback, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let answer = mapped.pData.cast::<[u32; 2]>().read();
            context.Unmap(&self.readback, 0);
            answer
        };
        if ran == 0 {
            return Err(windows::core::Error::new(
                E_FAIL,
                "the GPU did not compare the pictures",
            ));
        }
        Ok(differ != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;

    fn device() -> Option<ID3D11Device> {
        let mut device = None;
        let made = unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
        };
        if made.is_err() {
            eprintln!("skipped: no GPU");
        }
        made.ok().and(device)
    }

    /// A captured surface, drawn over in place as the real one is.
    struct Screen {
        device: ID3D11Device,
        texture: ID3D11Texture2D,
        width: usize,
        pixel: usize,
        bytes: Vec<u8>,
    }

    impl Screen {
        fn new(device: &ID3D11Device, width: u32, height: u32, format: DXGI_FORMAT) -> Self {
            Self::bound(device, width, height, format, D3D11_BIND_SHADER_RESOURCE)
        }

        fn bound(
            device: &ID3D11Device,
            width: u32,
            height: u32,
            format: DXGI_FORMAT,
            bind: D3D11_BIND_FLAG,
        ) -> Self {
            let pixel = match format {
                DXGI_FORMAT_R16G16B16A16_FLOAT => 8,
                DXGI_FORMAT_R32G32B32A32_FLOAT => 16,
                _ => 4,
            };
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: bind.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let texture = made("a texture", |out| unsafe {
                device.CreateTexture2D(&desc, None, Some(out))
            });
            let length = width as usize * height as usize * pixel;
            let mut screen = Self {
                device: device.clone(),
                texture: texture.unwrap(),
                width: width as usize,
                pixel,
                bytes: (0..length).map(|i| (i * 7 + i / 251) as u8).collect(),
            };
            if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                // No NaN: one is as good as another.
                let high = screen.bytes.iter_mut().skip(1).step_by(2);
                high.for_each(|byte| *byte &= 0xbf);
            }
            screen.draw();
            screen
        }

        fn draw(&self) {
            let row = (self.width * self.pixel) as u32;
            unsafe {
                let context = self.device.GetImmediateContext().unwrap();
                let bytes = self.bytes.as_ptr().cast();
                context.UpdateSubresource(&self.texture, 0, None, bytes, row, 0);
            }
        }

        /// Another lowest bit in one byte of one pixel.
        fn flip(&mut self, x: usize, y: usize, byte: usize) {
            self.bytes[(y * self.width + x) * self.pixel + byte] ^= 1;
            self.draw();
        }
    }

    fn rect(x: u32, y: u32, width: u32, height: u32) -> Option<Crop> {
        Some(Crop {
            x,
            y,
            width,
            height,
        })
    }

    #[test]
    fn one_bit_of_one_pixel_is_a_change_and_nothing_is_not() {
        let Some(device) = device() else { return };
        // The second cannot be read where it is.
        let binds = [D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_RENDER_TARGET];
        for (format, bind) in SUPPORTED_SOURCE_FORMATS
            .into_iter()
            .flat_map(|format| binds.map(|bind| (format, bind)))
        {
            // Not a multiple of the shader's groups.
            let (width, height) = (1367, 769);
            let mut screen = Screen::bound(&device, width, height, format, bind);
            let mut check = PictureCheck::new();
            let mut changed = |screen: &Screen| check.changed(&screen.texture, None, 0, 1).unwrap();
            assert!(changed(&screen), "the first");
            assert!(!changed(&screen), "{format:?}");
            let (right, bottom) = (width as usize - 1, height as usize - 1);
            for (x, y) in [(0, 0), (right, 0), (0, bottom), (right, bottom), (700, 333)] {
                for byte in 0..screen.pixel {
                    screen.flip(x, y, byte);
                    assert!(changed(&screen), "{format:?} at {x}, {y}, byte {byte}");
                    screen.draw();
                    assert!(!changed(&screen), "drawn again, {format:?}");
                }
            }
        }
    }

    #[test]
    fn hdr_values_are_compared_as_bits() {
        let Some(device) = device() else { return };
        let mut screen = Screen::new(&device, 64, 64, DXGI_FORMAT_R16G16B16A16_FLOAT);
        let mut check = PictureCheck::new();
        let mut set = |half: u16| {
            screen.bytes[80..82].copy_from_slice(&half.to_le_bytes());
            screen.draw();
            check.changed(&screen.texture, None, 0, 1).unwrap()
        };
        let (zero, minus_zero, nan, smallest) = (0, 0x8000, 0x7e01, 1);
        set(zero);
        assert!(set(minus_zero) && !set(minus_zero));
        assert!(set(nan) && !set(nan), "NaN is not equal to itself");
        assert!(set(smallest) && set(zero));
    }

    #[test]
    fn another_source_size_format_or_rotation_is_a_change() {
        let Some(device) = device() else { return };
        const BGRA: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
        let screen = Screen::new(&device, 128, 128, BGRA);
        let mut check = PictureCheck::new();
        // Twice each: a change, then none.
        let mut both = |s: &Screen, crop, turns, source| {
            let mut ask = || check.changed(&s.texture, crop, turns, source).unwrap();
            (ask(), ask())
        };
        assert_eq!(both(&screen, None, 0, 1), (true, false));
        assert_eq!(both(&screen, None, 0, 2), (true, false), "source");
        assert_eq!(both(&screen, None, 2, 2), (true, false), "rotation");
        assert_eq!(both(&screen, rect(0, 0, 64, 64), 2, 2), (true, false));
        assert_eq!(both(&screen, rect(1, 0, 64, 64), 2, 2), (true, false));
        let taller = Screen::new(&device, 128, 160, BGRA);
        assert_eq!(both(&taller, None, 0, 2), (true, false), "size");
        // The same bytes, meaning other colours.
        let rgba = Screen::new(&device, 128, 160, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(both(&rgba, None, 0, 2), (true, false), "format");
        let gpu = self::device().unwrap();
        let other_device = Screen::new(&gpu, 128, 160, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(both(&other_device, None, 0, 2), (true, false), "device");
        check.forget();
        assert!(check.changed(&other_device.texture, None, 0, 2).unwrap());
    }

    #[test]
    fn only_the_crop_counts_on_a_rotated_display_too() {
        let Some(device) = device() else { return };
        for bind in [D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_RENDER_TARGET] {
            // On the surface: 40 pixels from the left and 20 from the top, 30 by 10.
            for (turns, crop) in [
                (0, rect(40, 20, 30, 10)),
                (1, rect(100 - 20 - 10, 40, 10, 30)),
                (2, rect(200 - 40 - 30, 100 - 20 - 10, 30, 10)),
                (3, rect(20, 200 - 40 - 30, 10, 30)),
            ] {
                let mut screen = Screen::bound(&device, 200, 100, DXGI_FORMAT_B8G8R8A8_UNORM, bind);
                let mut check = PictureCheck::new();
                let mut after = |x, y| {
                    check.changed(&screen.texture, crop, turns, 1).unwrap();
                    screen.flip(x, y, 0);
                    check.changed(&screen.texture, crop, turns, 1).unwrap()
                };
                assert!(after(40, 20) && after(69, 29), "inside, {turns} turns");
                let outside = [(39, 20), (40, 19), (70, 29), (69, 30)];
                assert!(!outside.map(|(x, y)| after(x, y)).contains(&true));
            }
        }
    }

    #[test]
    fn what_cannot_be_compared_is_refused_and_then_a_change() {
        let Some(device) = device() else { return };
        let screen = Screen::new(&device, 64, 32, DXGI_FORMAT_B8G8R8A8_UNORM);
        let odd = Screen::new(&device, 64, 32, DXGI_FORMAT_R32G32B32A32_FLOAT);
        let mut check = PictureCheck::new();
        for (texture, crop, turns, why) in [
            (&screen, rect(0, 0, 65, 32), 0, "not inside the 64x32"),
            (&screen, rect(0, 0, 64, 32), 1, "not inside the 32x64"),
            (&screen, rect(u32::MAX, 0, 2, 2), 0, "not inside"),
            (&screen, rect(0, 0, 0, 2), 0, "not inside"),
            (&screen, None, 4, "quarter turns"),
            (&odd, None, 0, "no captured picture has the format"),
        ] {
            check.changed(&screen.texture, None, 0, 1).unwrap();
            assert!(!check.changed(&screen.texture, None, 0, 1).unwrap());
            let error = check.changed(&texture.texture, crop, turns, 1).unwrap_err();
            assert!(error.message().contains(why), "{error}");
            assert!(check.changed(&screen.texture, None, 0, 1).unwrap(), "{why}");
        }
    }
}
