//! The mouse pointer, drawn into what Desktop Duplication captured.
//!
//! Desktop Duplication hands over the screen without the pointer, and tells where that is
//! and what it looks like. This keeps a copy of the screen with the pointer in it: a
//! texture that another device on the GPU can read, at one address for as long as the
//! screen keeps its size and format. What is under the pointer is kept too, so a pointer
//! that moves over a still screen costs two small copies and not a new picture.
//!
//! The three kinds of pointer that Windows has come down to two things done to a pixel:
//! blend a colour over it, or flip its bits, as the text cursor does to stay visible on any
//! background. Both are defined for 8-bit sRGB. On an HDR screen the flip is therefore made
//! on the sRGB value of the pixel, relative to the white of ordinary content, and the blend
//! on linear light, which leaves a highlight under a pointer's shadow brighter than white.
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::converter12::{compile_entry, on_surface, Crop, SUPPORTED_SOURCE_FORMATS};
use crate::duplicator::PointerShape;
use crate::screen;

type Res<T> = windows::core::Result<T>;

const SHADER: &str = r#"
Texture2D<float4> Under : register(t0);
Texture2D<uint2> Pointer : register(t1);
cbuffer Params : register(b0) { int2 From; uint Linear; float White; };

// One triangle over all of the viewport, which is where the pointer is.
float4 VSMain(uint id : SV_VertexID) : SV_Position
{
    return float4(id == 2 ? 3 : -1, id == 1 ? 3 : -1, 0, 1);
}

float3 Encoded(float3 light)
{
    light = saturate(light / White);
    return light <= 0.0031308 ? light * 12.92 : 1.055 * pow(light, 1 / 2.4) - 0.055;
}

float3 Light(float3 value)
{
    return White * (value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4));
}

float4 PSMain(float4 position : SV_Position) : SV_Target
{
    int3 at = int3(int2(position.xy) - From, 0);
    uint2 pointer = Pointer.Load(at);
    uint3 colour = (pointer.x >> uint3(16, 8, 0)) & 255;
    uint alpha = pointer.x >> 24;
    if (pointer.y == 0 && alpha == 0)
        discard; // to the last bit what it was
    float4 under = Under.Load(at);
    float3 drawn;
    if (pointer.y != 0) {
        float3 value = Linear ? Encoded(under.rgb) : saturate(under.rgb);
        drawn = (uint3(round(value * 255)) ^ colour) / 255.0;
        if (Linear)
            drawn = Light(drawn);
    } else {
        float opaque = alpha / 255.0;
        drawn = colour / 255.0; // times opaque
        if (Linear)
            drawn = Light(saturate(drawn / opaque)) * opaque;
        drawn += under.rgb * (1 - opaque);
    }
    return float4(drawn, under.a);
}
"#;

/// A pointer, and where the top left pixel of its shape is on the upright screen.
#[derive(Clone, Copy, Debug)]
pub struct Pointer<'a> {
    pub x: i32,
    pub y: i32,
    pub shape: &'a PointerShape,
}

/// How the surface holds its colours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Colours {
    /// sRGB values, as every 8-bit desktop has.
    Encoded,
    /// Linear light, as an HDR desktop has. `white` is that of ordinary content: nits / 80.
    Linear { white: f32 },
}

/// What is drawn now: the same again changes nothing.
#[derive(Clone, PartialEq, Debug)]
struct Drawn {
    /// On the surface.
    at: Crop,
    shape: PointerShape,
    /// What of the shape is on the screen.
    part: Crop,
    turns: u32,
    colours: Colours,
}

struct Image {
    texture: ID3D11Texture2D,
    target: ID3D11RenderTargetView,
    size: (u32, u32),
    format: DXGI_FORMAT,
}

/// A texture that a shader reads, and its size.
type Patch = (ID3D11Texture2D, ID3D11ShaderResourceView, (u32, u32));

/// Keeps a picture of the screen with the pointer in it.
///
/// Use it on the thread that captures: it shares the capturing device's context, and leaves
/// no state of its own there. The GPU may still be drawing when [`draw`](Self::draw)
/// returns, as with a frame from Windows.
pub struct PointerOverlay {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    vertices: ID3D11VertexShader,
    pixels: ID3D11PixelShader,
    params: ID3D11Buffer,
    image: Option<Image>,
    under: Option<Patch>,
    pointer: Option<Patch>,
    drawn: Option<Drawn>,
}

// SAFETY: as `PictureCheck`.
unsafe impl Send for PointerOverlay {}

impl PointerOverlay {
    pub fn new(device: &ID3D11Device) -> Res<Self> {
        let bytes = |entry, target| -> Res<Vec<u8>> {
            let code = compile_entry(SHADER, entry, target, "pointer overlay")?;
            let (start, length) = unsafe { (code.GetBufferPointer(), code.GetBufferSize()) };
            Ok(unsafe { std::slice::from_raw_parts(start.cast::<u8>(), length) }.to_vec())
        };
        let (vertices, pixels) = (bytes(c"VSMain", c"vs_4_0")?, bytes(c"PSMain", c"ps_4_0")?);
        let params = D3D11_BUFFER_DESC {
            ByteWidth: 16,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        };
        Ok(Self {
            context: unsafe { device.GetImmediateContext()? },
            vertices: made(|out| unsafe { device.CreateVertexShader(&vertices, None, Some(out)) })?,
            pixels: made(|out| unsafe { device.CreatePixelShader(&pixels, None, Some(out)) })?,
            params: made(|out| unsafe { device.CreateBuffer(&params, None, Some(out)) })?,
            device: device.clone(),
            image: None,
            under: None,
            pointer: None,
            drawn: None,
        })
    }

    /// The screen with the pointer; `None` before the first image.
    pub fn texture(&self) -> Option<&ID3D11Texture2D> {
        self.image.as_ref().map(|image| &image.texture)
    }

    /// Show `pointer`, or none, over `image`, or over the last one if that is `None`.
    /// `turns` is how many quarter turns clockwise bring the image upright, as for
    /// `Converter12::process`.
    ///
    /// Returns which parts of the surface the pointer changed, as against the last call.
    /// What is new in the image itself is not among them.
    ///
    /// A shape that cannot be read is an error, and then nothing was changed.
    pub fn draw(
        &mut self,
        image: Option<&ID3D11Texture2D>,
        pointer: Option<Pointer>,
        turns: u32,
        colours: Colours,
    ) -> Res<Vec<Crop>> {
        if turns > 3 {
            return Err(invalid(format!("turns is 0 to 3, got {turns}")));
        }
        if matches!(colours, Colours::Linear { white } if !(white.is_finite() && white > 0.0)) {
            return Err(invalid(format!("not a white to draw with: {colours:?}")));
        }
        let pointer = match pointer {
            Some(pointer) => Some((pointer, Cells::of(pointer.shape)?)),
            None => None,
        };
        let before = self.drawn.take();
        match image {
            Some(image) => self.take(image)?,
            None => {
                if let Some(drawn) = &before {
                    self.put_back(drawn.at);
                }
            }
        }
        let Some(size) = self.image.as_ref().map(|image| image.size) else {
            return Ok(Vec::new()); // nothing to draw on yet
        };
        if let Some((pointer, cells)) = pointer {
            if let Some((at, part)) = placed(&pointer, cells.size, size, turns) {
                let now = Drawn {
                    at,
                    shape: pointer.shape.clone(),
                    part,
                    turns,
                    colours,
                };
                self.paint(&now, &cells)?;
                self.drawn = Some(now);
            }
        }
        if self.drawn == before {
            return Ok(Vec::new());
        }
        Ok([&before, &self.drawn]
            .into_iter()
            .flatten()
            .map(|drawn| drawn.at)
            .collect())
    }

    fn take(&mut self, image: &ID3D11Texture2D) -> Res<()> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { image.GetDesc(&mut desc) };
        let (size, format) = ((desc.Width, desc.Height), desc.Format);
        if !matches!(&self.image, Some(own) if own.size == size && own.format == format) {
            if !SUPPORTED_SOURCE_FORMATS.contains(&format) {
                return Err(invalid(format!(
                    "no captured screen has the format {format:?}"
                )));
            }
            let texture = screen::shareable(&self.device, size.0, size.1, format)?;
            let target = made(|out| unsafe {
                self.device
                    .CreateRenderTargetView(&texture, None, Some(out))
            })?;
            (self.under, self.pointer) = (None, None);
            self.image = Some(Image {
                texture,
                target,
                size,
                format,
            });
        }
        let own = &self.image.as_ref().expect("made above").texture;
        unsafe { self.context.CopyResource(own, image) };
        Ok(())
    }

    fn put_back(&self, at: Crop) {
        let (Some(image), Some(under)) = (&self.image, &self.under) else {
            return;
        };
        let part = boxed(0, 0, at);
        unsafe {
            self.context.CopySubresourceRegion(
                &image.texture,
                0,
                at.x,
                at.y,
                0,
                &under.0,
                0,
                Some(&part),
            );
        }
    }

    fn paint(&mut self, drawn: &Drawn, cells: &Cells) -> Res<()> {
        let image = self.image.as_ref().expect("checked by draw");
        let at = drawn.at;
        let needed = (at.width, at.height);
        let fits = |patch: &Option<Patch>| matches!(patch, Some((.., size)) if size.0 >= needed.0 && size.1 >= needed.1);
        if !fits(&self.under) {
            self.under = Some(patch(&self.device, needed, image.format)?);
        }
        if !fits(&self.pointer) {
            self.pointer = Some(patch(&self.device, needed, DXGI_FORMAT_R32G32_UINT)?);
        }
        let under = self.under.as_ref().expect("made above");
        let pointer = self.pointer.as_ref().expect("made above");
        let cells = cells.on_surface(drawn.part, drawn.turns);
        let (linear, white) = match drawn.colours {
            Colours::Encoded => (0, 1.0f32),
            Colours::Linear { white } => (1, white),
        };
        let params = [at.x, at.y, linear, white.to_bits()];
        let viewport = D3D11_VIEWPORT {
            TopLeftX: at.x as f32,
            TopLeftY: at.y as f32,
            Width: at.width as f32,
            Height: at.height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let context = &self.context;
        unsafe {
            context.CopySubresourceRegion(
                &under.0,
                0,
                0,
                0,
                0,
                &image.texture,
                0,
                Some(&boxed(at.x, at.y, at)),
            );
            context.UpdateSubresource(
                &pointer.0,
                0,
                Some(&boxed(0, 0, at)),
                cells.as_ptr().cast(),
                at.width * 8,
                0,
            );
            context.UpdateSubresource(&self.params, 0, None, params.as_ptr().cast(), 0, 0);
            context.IASetInputLayout(None);
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.VSSetShader(&self.vertices, None);
            context.HSSetShader(None, None);
            context.DSSetShader(None, None);
            context.GSSetShader(None, None);
            context.RSSetState(None);
            context.RSSetViewports(Some(&[viewport]));
            context.PSSetShader(&self.pixels, None);
            context
                .PSSetShaderResources(0, Some(&[Some(under.1.clone()), Some(pointer.1.clone())]));
            context.PSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            context.OMSetBlendState(None, None, u32::MAX);
            context.OMSetDepthStencilState(None, 0);
            context.OMSetRenderTargets(Some(&[Some(image.target.clone())]), None);
            context.Draw(3, 0);
            // The next screen is copied into these.
            context.OMSetRenderTargets(Some(&[None]), None);
            context.PSSetShaderResources(0, Some(&[None, None]));
            context.PSSetConstantBuffers(0, Some(&[None]));
            context.PSSetShader(None, None);
            context.VSSetShader(None, None);
        }
        Ok(())
    }
}

fn invalid(message: String) -> windows::core::Error {
    windows::core::Error::new(E_INVALIDARG, message)
}

fn made<T>(make: impl FnOnce(&mut Option<T>) -> Res<()>) -> Res<T> {
    let mut out = None;
    make(&mut out)?;
    out.ok_or_else(|| windows::core::Error::new(E_FAIL, "Direct3D gave nothing"))
}

fn boxed(left: u32, top: u32, size: Crop) -> D3D11_BOX {
    D3D11_BOX {
        left,
        top,
        front: 0,
        right: left + size.width,
        bottom: top + size.height,
        back: 1,
    }
}

fn patch(device: &ID3D11Device, size: (u32, u32), format: DXGI_FORMAT) -> Res<Patch> {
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
        ..Default::default()
    };
    let texture: ID3D11Texture2D =
        made(|out| unsafe { device.CreateTexture2D(&desc, None, Some(out)) })?;
    let view = made(|out| unsafe { device.CreateShaderResourceView(&texture, None, Some(out)) })?;
    Ok((texture, view, size))
}

/// Where the pointer comes on the surface, and which part of it. `None` if it is beside
/// the screen.
fn placed(
    pointer: &Pointer,
    shape: (u32, u32),
    surface: (u32, u32),
    turns: u32,
) -> Option<(Crop, Crop)> {
    let (width, height) = match turns % 2 {
        1 => (surface.1, surface.0),
        _ => surface,
    };
    let along = |from: i32, length: u32, whole: u32| {
        let (start, end) = (from as i64, from as i64 + length as i64);
        let (first, last) = (start.max(0), end.min(whole as i64));
        (first < last).then(|| (first as u32, (first - start) as u32, (last - first) as u32))
    };
    let (x, skip_x, width) = along(pointer.x, shape.0, width)?;
    let (y, skip_y, height) = along(pointer.y, shape.1, height)?;
    let crop = |x, y| Crop {
        x,
        y,
        width,
        height,
    };
    Some((on_surface(crop(x, y), surface, turns), crop(skip_x, skip_y)))
}

/// What to do to each pixel under the pointer: a colour as 0xAARRGGBB, and 0 to blend it or
/// 1 to flip the bits that are set in it. One to blend is multiplied by its alpha already.
struct Cells {
    size: (u32, u32),
    cells: Vec<[u32; 2]>,
}

impl Cells {
    fn of(shape: &PointerShape) -> Res<Self> {
        let (width, pitch) = (shape.width as usize, shape.pitch as usize);
        // The two masks of a monochrome pointer are one above the other.
        let (height, row) = match shape.kind {
            1 => (shape.height as usize / 2, width.div_ceil(8)),
            2 | 4 => (shape.height as usize, width * 4),
            kind => return Err(invalid(format!("there is no kind {kind} of pointer"))),
        };
        let length = pitch.checked_mul(shape.height as usize);
        if width == 0
            || height == 0
            || pitch < row
            || !matches!(length, Some(length) if length <= shape.data.len())
        {
            return Err(invalid(format!(
                "a pointer of {}x{}, {pitch} bytes a row, is not in {} bytes",
                shape.width,
                shape.height,
                shape.data.len()
            )));
        }
        let bit = |x: usize, y: usize| shape.data[y * pitch + x / 8] & (0x80 >> (x % 8)) != 0;
        let colour = |x: usize, y: usize| {
            let at = y * pitch + x * 4;
            u32::from_le_bytes(shape.data[at..at + 4].try_into().expect("four bytes"))
        };
        // Windows gives them multiplied (seen on build 26300), and Microsoft's own sample
        // takes them for not. A colour above its alpha tells which it is.
        let plain = shape.kind == 2
            && (0..height).any(|y| {
                (0..width).any(|x| {
                    let [b, g, r, a] = colour(x, y).to_le_bytes();
                    b.max(g).max(r) > a
                })
            });
        let multiplied = |value: u32| {
            let [b, g, r, a] = value.to_le_bytes();
            let times = |c: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
            u32::from_le_bytes([times(b), times(g), times(r), a])
        };
        const OPAQUE: u32 = 0xff00_0000;
        let cell = |x, y| match shape.kind {
            1 => match (bit(x, y), bit(x, y + height)) {
                (false, false) => [OPAQUE, 0],
                (false, true) => [0xffff_ffff, 0],
                (true, false) => [0, 0],
                (true, true) => [0x00ff_ffff, 1],
            },
            2 if plain => [multiplied(colour(x, y)), 0],
            2 => [colour(x, y), 0],
            _ => match colour(x, y) {
                solid if solid >> 24 == 0 => [solid | OPAQUE, 0],
                flip if flip << 8 == 0 => [0, 0],
                flip => [flip, 1],
            },
        };
        Ok(Self {
            size: (width as u32, height as u32),
            cells: (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .map(|(x, y)| cell(x, y))
                .collect(),
        })
    }

    /// A part of it turned as the surface is.
    fn on_surface(&self, part: Crop, turns: u32) -> Vec<[u32; 2]> {
        let (width, height) = (part.width, part.height);
        let (columns, rows) = match turns % 2 {
            1 => (height, width),
            _ => (width, height),
        };
        let mut out = vec![[0; 2]; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let one = Crop {
                    x,
                    y,
                    width: 1,
                    height: 1,
                };
                let to = on_surface(one, (columns, rows), turns);
                out[(to.y * columns + to.x) as usize] =
                    self.cells[((part.y + y) * self.size.0 + part.x + x) as usize];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_processor::{wait_for_device, VideoProcessorNv12};
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;

    const BGRA: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
    const TEN: DXGI_FORMAT = DXGI_FORMAT_R10G10B10A2_UNORM;
    const HALF: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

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

    fn half(value: f64) -> u16 {
        // Enough for the numbers here: 0, and 2^-14 to 65504.
        if value < 6.2e-5 {
            return 0;
        }
        let exponent = value.log2().floor();
        let bits = ((value / exponent.exp2() - 1.0) * 1024.0).round() as u16;
        (((exponent + 15.0) as u16) << 10) + bits
    }

    fn from_half(bits: u16) -> f64 {
        let (exponent, fraction) = ((bits >> 10 & 31) as i32, (bits & 1023) as f64 / 1024.0);
        match exponent {
            0 => fraction * 2f64.powi(-14),
            _ => (1.0 + fraction) * 2f64.powi(exponent - 15),
        }
    }

    /// Red, green, blue, alpha of a pixel, and back.
    fn read(format: DXGI_FORMAT, at: &[u8]) -> [f64; 4] {
        let word = || u32::from_le_bytes(at[..4].try_into().unwrap());
        match format {
            HALF => [0, 2, 4, 6].map(|i| from_half(u16::from_le_bytes([at[i], at[i + 1]]))),
            TEN => [0, 10, 20, 30].map(|s| match s {
                30 => (word() >> 30) as f64 / 3.0,
                _ => (word() >> s & 1023) as f64 / 1023.0,
            }),
            BGRA => [2, 1, 0, 3].map(|i| at[i] as f64 / 255.0),
            _ => [0, 1, 2, 3].map(|i| at[i] as f64 / 255.0),
        }
    }

    fn texture(
        device: &ID3D11Device,
        size: (u32, u32),
        format: DXGI_FORMAT,
        bytes: &[u8],
    ) -> ID3D11Texture2D {
        let (texture, ..) = patch(device, size, format).unwrap();
        let row = (bytes.len() / size.1 as usize) as u32;
        unsafe {
            let context = device.GetImmediateContext().unwrap();
            context.UpdateSubresource(&texture, 0, None, bytes.as_ptr().cast(), row, 0);
        }
        texture
    }

    fn contents(texture: &ID3D11Texture2D) -> Vec<u8> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe {
            texture.GetDesc(&mut desc);
            let device = texture.GetDevice().unwrap();
            let context = device.GetImmediateContext().unwrap();
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.MiscFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            let staging: ID3D11Texture2D =
                made(|out| device.CreateTexture2D(&desc, None, Some(out))).unwrap();
            context.CopyResource(&staging, texture);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .unwrap();
            let pixel = if desc.Format == HALF { 8 } else { 4 };
            let row = desc.Width as usize * pixel;
            let out = (0..desc.Height as usize)
                .flat_map(|y| {
                    let start = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                    std::slice::from_raw_parts(start, row).to_vec()
                })
                .collect();
            context.Unmap(&staging, 0);
            out
        }
    }

    /// Numbers that look random and are the same every time.
    fn noise(length: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2654435769) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 11) as u8
        };
        (0..length).map(|_| next()).collect()
    }

    fn screen(format: DXGI_FORMAT, size: (u32, u32), seed: u32) -> Vec<u8> {
        let pixels = (size.0 * size.1) as usize;
        if format != HALF {
            return noise(pixels * 4, seed);
        }
        // From nothing to three times white, each channel.
        let value = |n: &u8| half((*n as f64 / 255.0).powi(2) * 9.0);
        noise(pixels * 4, seed)
            .iter()
            .flat_map(|n| value(n).to_le_bytes())
            .collect()
    }

    fn shape(kind: u32, width: u32, height: u32, seed: u32) -> PointerShape {
        let row = if kind == 1 {
            width.div_ceil(8)
        } else {
            width * 4
        };
        let rows = if kind == 1 { height * 2 } else { height };
        let pitch = row + 4;
        let mut data = noise((pitch * rows) as usize, seed);
        if kind == 4 {
            // Its mask is all or nothing.
            data.iter_mut()
                .skip(3)
                .step_by(4)
                .for_each(|m| *m = if *m < 128 { 0 } else { 255 });
        }
        if kind == 2 && seed % 2 == 1 {
            // Multiplied, as Windows gives them.
            for pixel in data.chunks_mut(4) {
                let alpha = pixel[3] as u32;
                pixel[..3]
                    .iter_mut()
                    .for_each(|c| *c = (*c as u32 * alpha / 255) as u8);
            }
        }
        PointerShape {
            kind,
            width,
            height: rows,
            pitch,
            data,
            ..Default::default()
        }
    }

    fn encoded(light: f64) -> f64 {
        let light = light.clamp(0.0, 1.0);
        if light <= 0.0031308 {
            light * 12.92
        } else {
            1.055 * light.powf(1.0 / 2.4) - 0.055
        }
    }

    fn light(value: f64) -> f64 {
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }

    /// What Microsoft's documentation of the three kinds says becomes of one channel of a
    /// pixel, for the pixel `x`, `y` of the shape. `None` where it stays.
    fn documented(
        s: &PointerShape,
        x: usize,
        y: usize,
        channel: usize,
        under: f64,
        white: Option<f64>,
    ) -> Option<f64> {
        let at = y * s.pitch as usize;
        let byte = |v: f64| match white {
            Some(white) => (encoded(v / white) * 255.0).round() as u8,
            None => (v.min(1.0) * 255.0).round() as u8,
        };
        let value = |b: u8| match white {
            Some(white) => light(b as f64 / 255.0) * white,
            None => b as f64 / 255.0,
        };
        if s.kind == 1 {
            let bit = |row: usize| s.data[row + x / 8] >> (7 - x % 8) & 1;
            let below = s.height as usize / 2 * s.pitch as usize;
            return match (bit(at), bit(at + below)) {
                (0, xor) => Some(value(255 * xor)),
                (_, 0) => None,
                _ => Some(value(!byte(under))),
            };
        }
        let pixel = &s.data[at + x * 4..][..4];
        let colour = pixel[2 - channel];
        match (s.kind, pixel[3]) {
            (2, 0) => None,
            (2, alpha) => {
                let alpha = alpha as f64 / 255.0;
                let pixels = || {
                    s.data
                        .chunks(s.pitch as usize)
                        .flat_map(|row| row[..s.width as usize * 4].chunks(4))
                };
                let plain = pixels().any(|p| p[..3].iter().any(|c| *c > p[3]));
                // Multiplied in sRGB, in steps of 8 bits, whoever does it.
                let colour = match plain {
                    true => (colour as f64 * alpha).round() / 255.0,
                    false => colour as f64 / 255.0,
                };
                let drawn = match white {
                    Some(white) => light((colour / alpha).min(1.0)) * white * alpha,
                    None => colour,
                };
                Some(drawn + under * (1.0 - alpha))
            }
            (_, 0) => Some(value(colour)),
            _ if pixel[..3] == [0, 0, 0] => None,
            _ => Some(value(byte(under) ^ colour)),
        }
    }

    struct Case<'a> {
        format: DXGI_FORMAT,
        size: (u32, u32),
        turns: u32,
        white: Option<f64>,
        clean: &'a [u8],
    }

    /// The largest difference from what is documented, in steps of an 8-bit value, after
    /// checking that every pixel which should not change has not by one bit.
    fn furthest(case: &Case, got: &[u8], pointer: Option<Pointer>) -> f64 {
        let (width, height) = (case.size.0 as usize, case.size.1 as usize);
        let bytes = if case.format == HALF { 8 } else { 4 };
        let mut worst = 0f64;
        for y in 0..height {
            for x in 0..width {
                // Where this pixel of the surface is on the upright screen.
                let (up_x, up_y) = match case.turns {
                    0 => (x, y),
                    1 => (height - 1 - y, x),
                    2 => (width - 1 - x, height - 1 - y),
                    _ => (y, width - 1 - x),
                };
                let at = (y * width + x) * bytes;
                let (was, is) = (&case.clean[at..at + bytes], &got[at..at + bytes]);
                let inside = pointer.and_then(|p| {
                    let (px, py) = (up_x as i32 - p.x, up_y as i32 - p.y);
                    let rows = p.shape.height / if p.shape.kind == 1 { 2 } else { 1 };
                    let within =
                        px >= 0 && py >= 0 && px < p.shape.width as i32 && py < rows as i32;
                    within.then_some((p.shape, px as usize, py as usize))
                });
                let (before, after) = (read(case.format, was), read(case.format, is));
                let expected: Vec<Option<f64>> = (0..3)
                    .map(|c| {
                        inside
                            .and_then(|(s, px, py)| documented(s, px, py, c, before[c], case.white))
                    })
                    .collect();
                if expected.iter().all(Option::is_none) {
                    assert_eq!(was, is, "at {x}, {y} with {} turns", case.turns);
                    continue;
                }
                assert_eq!(before[3], after[3], "alpha at {x}, {y}");
                for c in 0..3 {
                    let (expected, got) = (expected[c].unwrap_or(before[c]), after[c]);
                    let off = match case.white {
                        // A step of sRGB below white, a part of the light above it.
                        Some(w) if expected.max(got) <= w => {
                            encoded(expected / w) - encoded(got / w)
                        }
                        None if expected.max(got) <= 1.0 => expected - got,
                        _ => expected / got - 1.0,
                    };
                    worst = worst.max(off.abs() * 255.0);
                }
            }
        }
        worst
    }

    const POSITIONS: [(i32, i32); 9] = [
        (20, 30),
        (21, 30),
        (-7, 12),
        (50, -9),
        (-40, 0),
        (0, 0),
        (143, 84),
        (150, 60),
        (500, 10),
    ];

    #[test]
    fn every_kind_is_drawn_as_documented_in_every_format_and_rotation() {
        let Some(device) = device() else { return };
        let (rgba, scrgb) = (DXGI_FORMAT_R8G8B8A8_UNORM, Some(2.5));
        for (format, white) in [
            (BGRA, None),
            (rgba, None),
            (TEN, None),
            (TEN, Some(1.0)),
            (HALF, scrgb),
            (HALF, None),
        ] {
            for turns in 0..4 {
                let size = if turns % 2 == 1 { (91, 157) } else { (157, 91) };
                let mut overlay = PointerOverlay::new(&device).unwrap();
                let colours = match white {
                    Some(white) => Colours::Linear {
                        white: white as f32,
                    },
                    None => Colours::Encoded,
                };
                // Half of the format's own steps, which for 10 bits of linear light are
                // wide near black: 12.92 / 1023.
                let allowed = match (format, white) {
                    (TEN, Some(_)) => 1.66,
                    _ => 1.01,
                };
                let mut clean = screen(format, size, 7);
                for (i, kind) in [1, 2, 4, 2, 1].into_iter().enumerate() {
                    let shape = shape(
                        kind,
                        24 + i as u32 * 8,
                        19 + i as u32,
                        i as u32 * 2 + i as u32 / 3,
                    );
                    for (j, (x, y)) in POSITIONS.into_iter().enumerate() {
                        // Each second time over a screen that stands still.
                        let new = (j % 2 == 0).then(|| {
                            clean = screen(format, size, (i * 10 + j) as u32);
                            texture(&device, size, format, &clean)
                        });
                        let pointer = Pointer {
                            x,
                            y,
                            shape: &shape,
                        };
                        overlay
                            .draw(new.as_ref(), Some(pointer), turns, colours)
                            .unwrap();
                        let case = Case {
                            format,
                            size,
                            turns,
                            white,
                            clean: &clean,
                        };
                        let got = contents(overlay.texture().unwrap());
                        let off = furthest(&case, &got, Some(pointer));
                        assert!(off <= allowed, "{off} steps: {format:?} {white:?}, kind {kind} at {x}, {y}, {turns} turns");
                    }
                }
                overlay.draw(None, None, turns, colours).unwrap();
                assert!(
                    contents(overlay.texture().unwrap()) == clean,
                    "the screen without it"
                );
            }
        }
    }

    #[test]
    fn what_it_says_has_changed_is_all_that_has() {
        let Some(device) = device() else { return };
        let (size, colours) = ((157, 91), Colours::Encoded);
        for turns in 0..4 {
            let mut overlay = PointerOverlay::new(&device).unwrap();
            let image = texture(&device, size, BGRA, &screen(BGRA, size, 1));
            assert!(overlay.draw(None, None, turns, colours).unwrap().is_empty());
            assert!(overlay.texture().is_none());
            overlay.draw(Some(&image), None, turns, colours).unwrap();
            let address = overlay.texture().unwrap().clone();
            let mut before = contents(overlay.texture().unwrap());
            let shapes = [shape(2, 32, 32, 1), shape(1, 32, 32, 2)];
            for (i, (x, y)) in POSITIONS.into_iter().chain(POSITIONS).enumerate() {
                let pointer = (i % 5 != 4).then(|| Pointer {
                    x,
                    y,
                    shape: &shapes[i % 3 / 2],
                });
                let changed = overlay.draw(None, pointer, turns, colours).unwrap();
                let after = contents(overlay.texture().unwrap());
                for (n, (a, b)) in before.chunks(4).zip(after.chunks(4)).enumerate() {
                    let (x, y) = (n as u32 % size.0, n as u32 / size.0);
                    let told = changed.iter().any(|c| {
                        (c.x..c.x + c.width).contains(&x) && (c.y..c.y + c.height).contains(&y)
                    });
                    assert!(a == b || told, "{x}, {y} changed, and {changed:?} was told");
                }
                let again = overlay.draw(Some(&image), pointer, turns, colours).unwrap();
                assert!(again.is_empty(), "the same pointer on the same screen");
                assert!(contents(overlay.texture().unwrap()) == after);
                assert_eq!(overlay.texture().unwrap(), &address);
                before = after;
            }
        }
    }

    #[test]
    fn a_shape_that_is_not_there_is_refused_and_changes_nothing() {
        let Some(device) = device() else { return };
        let size = (64, 64);
        let image = texture(&device, size, BGRA, &screen(BGRA, size, 1));
        let good = shape(2, 32, 32, 1);
        let mut overlay = PointerOverlay::new(&device).unwrap();
        let mut draw = |image: Option<&ID3D11Texture2D>, shape: &PointerShape| {
            let pointer = Pointer { x: 3, y: 4, shape };
            overlay
                .draw(image, Some(pointer), 0, Colours::Encoded)
                .map(|changed| (changed.len(), contents(overlay.texture().unwrap())))
        };
        let (_, before) = draw(Some(&image), &good).unwrap();
        let bad = |change: &dyn Fn(&mut PointerShape)| {
            let mut shape = good.clone();
            change(&mut shape);
            shape
        };
        for shape in [
            bad(&|s| s.kind = 3),
            bad(&|s| s.width = 0),
            bad(&|s| s.height = 33),
            bad(&|s| s.height = u32::MAX),
            bad(&|s| s.pitch = 127),
            bad(&|s| s.data.truncate(4000)),
            bad(&|s| (s.kind, s.height) = (1, 1)),
        ] {
            let error = draw(None, &shape).unwrap_err();
            assert_eq!(error.code(), E_INVALIDARG, "{error}");
            assert_eq!(draw(None, &good).unwrap(), (0, before.clone()));
        }
    }

    /// The video processor is another engine of the GPU. It must not read the screen from
    /// before the pointer was drawn.
    #[test]
    fn the_video_processor_sees_the_pointer() {
        let Some(device) = device() else { return };
        let size = (1920, 1080);
        let plain = |grey: u8| texture(&device, size, BGRA, &vec![grey; 1920 * 1080 * 4]);
        let screens = [plain(40), plain(200)];
        let white = PointerShape {
            kind: 2,
            width: 64,
            height: 64,
            pitch: 256,
            data: vec![255; 256 * 64],
            ..Default::default()
        };
        let mut overlay = PointerOverlay::new(&device).unwrap();
        let Ok(mut converter) = VideoProcessorNv12::new(&device, 1920, 1080, 1920, 1080) else {
            eprintln!("skipped: no video processor");
            return;
        };
        let context = unsafe { device.GetImmediateContext().unwrap() };
        wait_for_device(&device, &context).unwrap();
        for i in 0..60usize {
            let (x, y) = ((i * 28 % 1800) as i32, (i * 16 % 1000) as i32);
            let pointer = Pointer {
                x,
                y,
                shape: &white,
            };
            let image = (i % 3 != 2).then(|| &screens[i % 2]);
            overlay
                .draw(image, Some(pointer), 0, Colours::Encoded)
                .unwrap();
            converter.process(overlay.texture().unwrap(), None).unwrap();
            let nv12 = converter.read_back().unwrap();
            let luma = |x: i32, y: i32| nv12[(y + 32) as usize * 1920 + (x + 32) as usize];
            assert!(luma(x, y) > 225, "picture {i}: no pointer, {}", luma(x, y));
        }
    }
}
