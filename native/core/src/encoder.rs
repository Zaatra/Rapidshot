//! H.264 and HEVC on the GPU that holds the picture: Intel's through oneVPL
//! ([`crate::vpl`]), NVIDIA's through NVENC ([`crate::nvenc`]).
//!
//! Both read the NV12 texture a [`Converter12`](crate::converter12::Converter12)
//! writes, encode one frame at a time and give one packet for each. Both use a
//! D3D11 device of their own on the texture's adapter: the capture device has one
//! immediate context, which belongs to whoever is capturing.
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HMODULE};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_NV12;
use windows::Win32::Graphics::Dxgi::*;

use crate::converter12::Matrix;
use crate::{nvenc, vpl};

const INTEL: u32 = 0x8086;
const NVIDIA: u32 = 0x10DE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
}

impl std::fmt::Display for Codec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Codec::H264 => "H.264",
            Codec::Hevc => "HEVC",
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub codec: Codec,
    /// Frames a second the bitrate is meant for, times 1000.
    pub fps_milli: u32,
    /// The most bits a second; a quiet screen takes fewer.
    pub bitrate: u32,
    /// What the picture was converted with; written into the stream.
    pub matrix: Matrix,
    pub full_range: bool,
}

impl Settings {
    /// The matrix's number in the H.264 and HEVC standards.
    pub(crate) fn matrix_code(&self) -> u16 {
        match self.matrix {
            Matrix::Bt709 => 1,
            Matrix::Bt601 => 6,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    /// This GPU, driver or size cannot do it, and never will.
    Unsupported(String),
    /// The GPU device is gone; a new encoder may work.
    Lost(String),
    Failed(String),
}

impl Error {
    pub fn message(&self) -> &str {
        match self {
            Error::Unsupported(m) | Error::Lost(m) | Error::Failed(m) => m,
        }
    }

    /// Tell a failure on a lost device from any other.
    pub(crate) fn on(self, device: &ID3D11Device) -> Self {
        match (self, unsafe { device.GetDeviceRemovedReason() }) {
            (Error::Failed(m), Err(why)) => Error::Lost(format!("{m}; {why}")),
            (error, _) => error,
        }
    }
}

pub(crate) type Res<T> = Result<T, Error>;

pub struct Packet {
    /// Annex B: start codes, and the parameter sets before each keyframe.
    pub bytes: Vec<u8>,
    pub keyframe: bool,
}

pub enum Encoder {
    Intel(Box<vpl::Encoder>),
    Nvidia(nvenc::Encoder),
}

impl Encoder {
    /// An encoder for what a `Converter12` writes into `nv12`, its
    /// `output_texture()`.
    pub fn new(nv12: &ID3D11Texture2D, settings: Settings) -> Res<Self> {
        let picture = Picture::of(nv12)?;
        match picture.vendor {
            INTEL => {
                vpl::Encoder::new(&picture, settings).map(|encoder| Self::Intel(Box::new(encoder)))
            }
            NVIDIA => nvenc::Encoder::new(&picture, settings).map(Self::Nvidia),
            _ => Err(Error::Unsupported(format!(
                "the picture is on {}, and only Intel and NVIDIA GPUs can encode it so far",
                picture.gpu
            ))),
        }
    }

    /// Encode what is in the texture now, and wait for the packet. The
    /// converter's own work must have finished, and must not start again before
    /// this returns.
    pub fn encode(&mut self, keyframe: bool) -> Res<Packet> {
        match self {
            Self::Intel(encoder) => encoder.encode(keyframe),
            Self::Nvidia(encoder) => encoder.encode(keyframe),
        }
    }

    /// Change the bitrate from the next frame on. Returns whether that takes a
    /// new sequence, which starts with a keyframe.
    pub fn set_bitrate(&mut self, bitrate: u32) -> Res<bool> {
        match self {
            Self::Intel(encoder) => encoder.set_bitrate(bitrate),
            Self::Nvidia(encoder) => encoder.set_bitrate(bitrate).map(|()| false),
        }
    }

    /// What does the work, for people.
    pub fn engine(&self) -> &'static str {
        match self {
            Self::Intel(encoder) if encoder.low_power() => "oneVPL, low power",
            Self::Intel(_) => "oneVPL",
            Self::Nvidia(_) => "NVENC",
        }
    }
}

/// The converter's NV12 texture, and the GPU it is on.
pub(crate) struct Picture<'a> {
    texture: &'a ID3D11Texture2D,
    pub adapter: IDXGIAdapter,
    pub vendor: u32,
    pub gpu: String,
    pub width: u32,
    pub height: u32,
}

impl<'a> Picture<'a> {
    fn of(texture: &'a ID3D11Texture2D) -> Res<Self> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        if desc.Format != DXGI_FORMAT_NV12 {
            return Err(Error::Failed("the encoder reads an NV12 texture".into()));
        }
        let adapter = d3d("the texture's adapter", unsafe {
            texture
                .GetDevice()
                .and_then(|device| device.cast::<IDXGIDevice>())
                .and_then(|device| device.GetAdapter())
        })?;
        let gpu = d3d("GetDesc", unsafe { adapter.GetDesc() })?;
        Ok(Self {
            texture,
            adapter,
            vendor: gpu.VendorId,
            gpu: String::from_utf16_lossy(&gpu.Description)
                .trim_end_matches('\0')
                .to_owned(),
            width: desc.Width,
            height: desc.Height,
        })
    }

    /// Another device on the same adapter, for any thread.
    pub fn new_device(&self) -> Res<ID3D11Device> {
        let mut device = None;
        d3d("D3D11CreateDevice", unsafe {
            D3D11CreateDevice(
                &self.adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
        })?;
        let device: ID3D11Device = device.expect("D3D11CreateDevice reported success");
        unsafe {
            let _ = d3d("ID3D11Multithread", device.cast::<ID3D11Multithread>())?
                .SetMultithreadProtected(true);
        }
        Ok(device)
    }

    /// The texture on another device of the same adapter.
    pub fn open_on(&self, device: &ID3D11Device) -> Res<ID3D11Texture2D> {
        d3d("sharing the NV12 texture", unsafe {
            self.texture
                .cast::<IDXGIResource1>()
                .and_then(|r| r.CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null()))
                .and_then(|handle| {
                    let opened = device
                        .cast::<ID3D11Device1>()
                        .and_then(|device| device.OpenSharedResource1(handle));
                    let _ = CloseHandle(handle);
                    opened
                })
        })
    }
}

pub(crate) fn d3d<T>(what: &str, result: windows::core::Result<T>) -> Res<T> {
    result.map_err(|e| match e.code() {
        DXGI_ERROR_DEVICE_REMOVED
        | DXGI_ERROR_DEVICE_HUNG
        | DXGI_ERROR_DEVICE_RESET
        | DXGI_ERROR_DRIVER_INTERNAL_ERROR => Error::Lost(format!("{what}: {e}")),
        _ => Error::Failed(format!("{what}: {e}")),
    })
}
