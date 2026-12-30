//! H.264 or HEVC encoding of captured frames on an NVIDIA GPU, in place,
//! through the NVENC API. A measurement binary for ROADMAP § 7.3a and § 7.7.
//!
//! PyAV reaches NVENC from system memory or from CUDA memory. This is NVENC
//! reading a D3D11 texture on the device that captured it, with no CUDA:
//!
//! - `nvenc_encode --seconds 5 --out run.h264 --times run.json [--codec hevc]
//!   [--input nv12|bgra] [--fps 165] [--bitrate 20000000] [--verify DIR]`
//! - `nvenc_encode --synthetic --out test.h264`: 120 drawn frames on the first
//!   NVIDIA GPU, without capturing. Capture hands frames to the GPU that drives
//!   the display, so on a hybrid laptop this is all it can do.
//!
//! `--input bgra` gives the encoder the captured picture, which it converts
//! itself; `nv12` runs `Converter12` first. One frame at a time: the next is
//! captured once the last has been encoded, so it is always the newest.
//! `run.json` has the layout of `mf_encode`'s, and
//! `benchmarks/encode_latency.py` judges the stream.
//!
//! `nvEncodeAPI64.dll` is part of NVIDIA's driver. Sizes and offsets below
//! were computed from the API's published header, version 13.1
//! (github.com/FFmpeg/nv-codec-headers, nvEncodeAPI.h, MIT, Copyright NVIDIA
//! Corporation); structures are plain buffers of those sizes.
use std::ffi::{c_char, c_void, CStr};
use std::fs;
use std::io::Write;
use std::time::{Duration, Instant};

use rapidshot_core::converter12::{
    Converter12, Crop, Matrix, OutputFormat, Sampling, ToneMap, YuvOptions,
};
use rapidshot_core::duplicator::Duplicator;
use windows::core::{s, w, Interface, GUID};
use windows::Win32::Foundation::{FILETIME, HMODULE};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
type Handle = *mut c_void;

const VERIFY_EVERY: u64 = 10;
const API_VERSION: u32 = 13 | (1 << 24);
const fn version(structure: u32) -> u32 {
    API_VERSION | (structure << 16) | (0x7 << 28)
}
const LATEST: u32 = 1 << 31;

const H264: GUID = GUID::from_u128(0x6bc82762_4e63_4ca4_aa85_1e50f321f6bf);
const HEVC: GUID = GUID::from_u128(0x790cdc88_4522_4d7b_9425_bda9975f7603);
const H264_MAIN: GUID = GUID::from_u128(0x60b5c1d4_67fe_4790_94d5_c4726d7b6e6d);
const HEVC_MAIN: GUID = GUID::from_u128(0xb514c39a_b55b_40fa_878f_f1253b4dfdec);
const PRESET_P1: GUID = GUID::from_u128(0xfc0a8d3e_45f8_4cf8_80c7_298871590ebf);
const ULTRA_LOW_LATENCY: u32 = 3;
const FORMAT_NV12: u32 = 1;
const FORMAT_ARGB: u32 = 0x0100_0000;

/// A zeroed NVENC structure of a known size, written and read by offset.
struct Block(Vec<u64>);

impl Block {
    fn new(bytes: usize, version: u32) -> Self {
        let mut block = Self(vec![0u64; bytes.div_ceil(8)]);
        block.put(0, version);
        block
    }
    fn put<T: Copy>(&mut self, offset: usize, value: T) {
        assert!(offset + std::mem::size_of::<T>() <= self.0.len() * 8);
        unsafe {
            self.0
                .as_mut_ptr()
                .cast::<u8>()
                .add(offset)
                .cast::<T>()
                .write_unaligned(value)
        }
    }
    fn get<T: Copy>(&self, offset: usize) -> T {
        assert!(offset + std::mem::size_of::<T>() <= self.0.len() * 8);
        unsafe {
            self.0
                .as_ptr()
                .cast::<u8>()
                .add(offset)
                .cast::<T>()
                .read_unaligned()
        }
    }
    fn ptr(&mut self) -> Handle {
        self.0.as_mut_ptr().cast()
    }
}

/// An open encoder session on one D3D11 device.
struct Nvenc {
    functions: Block,
    encoder: Handle,
    bitstream: Handle,
    codec: GUID,
}

type Call = unsafe extern "system" fn(Handle, Handle) -> u32;

impl Nvenc {
    /// One of the entry points that take the encoder and one pointer.
    fn call(&self, what: &str, offset: usize, argument: Handle) -> Res<()> {
        let status = unsafe {
            std::mem::transmute::<usize, Call>(self.functions.get(offset))(self.encoder, argument)
        };
        self.check(what, status)
    }

    fn check(&self, what: &str, status: u32) -> Res<()> {
        if status == 0 {
            return Ok(());
        }
        let why = if self.encoder.is_null() {
            String::new()
        } else {
            type Last = unsafe extern "system" fn(Handle) -> *const c_char;
            let text = unsafe {
                std::mem::transmute::<usize, Last>(self.functions.get(304))(self.encoder)
            };
            if text.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(text) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        Err(format!("{what}: NVENC status {status} {why}").into())
    }

    #[allow(clippy::too_many_arguments)]
    fn open(
        device: &ID3D11Device,
        hevc: bool,
        width: u32,
        height: u32,
        fps: u32,
        bitrate: u32,
        format: u32,
    ) -> Res<Self> {
        let library =
            unsafe { LoadLibraryExW(w!("nvEncodeAPI64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .map_err(|e| format!("no NVENC in this driver: {e}"))?;
        let create = unsafe { GetProcAddress(library, s!("NvEncodeAPICreateInstance")) }
            .ok_or("nvEncodeAPI64.dll has no NvEncodeAPICreateInstance")?;
        let mut nvenc = Self {
            functions: Block::new(2552, version(2)),
            encoder: std::ptr::null_mut(),
            bitstream: std::ptr::null_mut(),
            codec: if hevc { HEVC } else { H264 },
        };
        let status = unsafe {
            std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "system" fn(Handle) -> u32,
            >(create)(nvenc.functions.ptr())
        };
        nvenc.check("NvEncodeAPICreateInstance", status)?;

        let mut session = Block::new(1552, version(1));
        session.put(8, device.as_raw()); // device type 0 is DirectX
        session.put(24, API_VERSION);
        let mut encoder: Handle = std::ptr::null_mut();
        let status = unsafe {
            std::mem::transmute::<usize, unsafe extern "system" fn(Handle, *mut Handle) -> u32>(
                nvenc.functions.get(240),
            )(session.ptr(), &mut encoder)
        };
        nvenc.check("OpenEncodeSessionEx", status)?;
        nvenc.encoder = encoder;

        // The preset FFmpeg's `preset=p1 tune=ull` asks for, then its settings.
        const CONFIG: usize = 8;
        let mut preset = Block::new(5128, version(5) | LATEST);
        preset.put(CONFIG, version(9) | LATEST);
        type Preset = unsafe extern "system" fn(Handle, GUID, GUID, u32, Handle) -> u32;
        let status = unsafe {
            std::mem::transmute::<usize, Preset>(nvenc.functions.get(320))(
                encoder,
                nvenc.codec,
                PRESET_P1,
                ULTRA_LOW_LATENCY,
                preset.ptr(),
            )
        };
        nvenc.check("GetEncodePresetConfigEx", status)?;
        preset.put(CONFIG + 4, if hevc { HEVC_MAIN } else { H264_MAIN });
        preset.put(CONFIG + 20, fps * 2); // GOP length
        preset.put(CONFIG + 24, 1i32); // every frame I or P
        let rate = CONFIG + 40;
        preset.put(rate + 4, 2u32); // constant bitrate
        preset.put(rate + 20, bitrate);
        preset.put(rate + 24, bitrate);
        preset.put(rate + 28, bitrate * 2); // FFmpeg's buffer when none is given
        preset.put(CONFIG + 168 + if hevc { 20 } else { 8 }, fps * 2); // IDR period

        let mut init = Block::new(1800, version(7) | LATEST);
        init.put(4, nvenc.codec);
        init.put(20, PRESET_P1);
        for (offset, value) in [
            (36, width),
            (40, height),
            (44, width),
            (48, height),
            (52, fps),
            (56, 1),
            (64, 1), // NVENC decides picture types
            (96, width),
            (100, height),
            (136, ULTRA_LOW_LATENCY),
            (140, format),
        ] {
            init.put(offset, value);
        }
        let config: Handle = unsafe { preset.ptr().cast::<u8>().add(CONFIG).cast() };
        init.put(88, config);
        nvenc.call("InitializeEncoder", 96, init.ptr())?;

        let mut buffer = Block::new(776, version(1));
        nvenc.call("CreateBitstreamBuffer", 120, buffer.ptr())?;
        nvenc.bitstream = buffer.get(16);
        Ok(nvenc)
    }

    fn register(&self, texture: &ID3D11Texture2D, w: u32, h: u32, format: u32) -> Res<Handle> {
        let mut resource = Block::new(1536, version(5));
        resource.put(8, w);
        resource.put(12, h);
        resource.put(24, texture.as_raw());
        resource.put(40, format);
        self.call("RegisterResource", 248, resource.ptr())?;
        Ok(resource.get(32))
    }

    /// Encode one registered texture and wait for its packet.
    fn encode(&self, registered: Handle, w: u32, h: u32, pts: u64) -> Res<Vec<u8>> {
        let mut map = Block::new(1544, version(4));
        map.put(16, registered);
        self.call("MapInputResource", 208, map.ptr())?;
        let mapped: Handle = map.get(24);
        let mut picture = Block::new(3360, version(7) | LATEST);
        picture.put(4, w);
        picture.put(8, h);
        picture.put(12, w);
        picture.put(20, pts as u32);
        picture.put(24, pts);
        picture.put(40, mapped);
        picture.put(48, self.bitstream);
        picture.put(64, map.get::<u32>(32));
        picture.put(68, 1u32); // a whole frame
        self.call("EncodePicture", 136, picture.ptr())?;
        let mut lock = Block::new(1544, version(2) | LATEST);
        lock.put(8, self.bitstream);
        self.call("LockBitstream", 144, lock.ptr())?;
        let bytes = unsafe {
            std::slice::from_raw_parts(lock.get::<*const u8>(56), lock.get::<u32>(36) as usize)
        }
        .to_vec();
        self.call("UnlockBitstream", 152, self.bitstream)?;
        self.call("UnmapInputResource", 216, mapped)?;
        Ok(bytes)
    }
}

fn qpc() -> i64 {
    let mut v = 0i64;
    unsafe {
        let _ = QueryPerformanceCounter(&mut v);
    }
    v
}

fn process_cpu_seconds() -> f64 {
    let mut t = [FILETIME::default(); 4];
    let [created, exited, kernel, user] = &mut t;
    unsafe {
        let _ = GetProcessTimes(GetCurrentProcess(), created, exited, kernel, user);
    }
    let ticks = |t: FILETIME| ((t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64) as f64;
    (ticks(t[2]) + ticks(t[3])) / 1e7
}

fn device_on(adapter: &IDXGIAdapter1) -> Res<ID3D11Device> {
    let mut device = None;
    unsafe {
        D3D11CreateDevice(
            adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
            None,
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            None,
        )?;
    }
    Ok(device.unwrap())
}

fn texture(
    device: &ID3D11Device,
    (width, height): (u32, u32),
    format: DXGI_FORMAT,
    shared: bool,
) -> Res<ID3D11Texture2D> {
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
        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: if shared {
            (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32
        } else {
            0
        },
    };
    let mut made = None;
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut made))? };
    Ok(made.unwrap())
}

/// Drawn frames on the first NVIDIA GPU: a ramp that moves a pixel a frame.
fn synthetic(factory: &IDXGIFactory1, hevc: bool, format: u32, out: &str) -> Res<()> {
    let mut index = 0;
    let adapter = loop {
        let adapter = unsafe { factory.EnumAdapters1(index) }.map_err(|_| "no NVIDIA GPU")?;
        if unsafe { adapter.GetDesc1()? }.VendorId == 0x10DE {
            break adapter;
        }
        index += 1;
    };
    let device = device_on(&adapter)?;
    let context = unsafe { device.GetImmediateContext()? };
    let (width, height) = (2560u32, 1600u32);
    let nvenc = Nvenc::open(&device, hevc, width, height, 60, 20_000_000, format)?;
    let nv12 = format == FORMAT_NV12;
    let (kind, pixel) = if nv12 {
        (DXGI_FORMAT_NV12, 1)
    } else {
        (DXGI_FORMAT_B8G8R8A8_UNORM, 4)
    };
    let input = texture(&device, (width, height), kind, false)?;
    let registered = nvenc.register(&input, width, height, format)?;
    let mut file = fs::File::create(out)?;
    let (mut times, mut total) = (Vec::new(), 0);
    let mut freq = 0i64;
    unsafe {
        let _ = QueryPerformanceFrequency(&mut freq);
    }
    let rows = if nv12 { height * 3 / 2 } else { height };
    let mut data = vec![128u8; (width * pixel * rows) as usize];
    for frame in 0..120u64 {
        for y in 0..height as usize {
            for x in 0..width as usize {
                let v = (16 + (x + frame as usize) % 220) as u8;
                let at = (y * width as usize + x) * pixel as usize;
                data[at..at + pixel as usize].fill(v);
            }
        }
        unsafe {
            context.UpdateSubresource(&input, 0, None, data.as_ptr().cast(), width * pixel, 0)
        };
        let before = qpc();
        let bytes = nvenc.encode(registered, width, height, frame)?;
        times.push((qpc() - before) as f64 * 1000.0 / freq as f64);
        total += bytes.len();
        file.write_all(&bytes)?;
    }
    times.sort_by(f64::total_cmp);
    println!(
        "NVENC {}: 120 drawn frames, {total} bytes, {:.2} ms a frame p50",
        if hevc { "hevc" } else { "h264" },
        times[60]
    );
    Ok(())
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let seconds: f64 = arg("--seconds").map_or(5.0, |v| v.parse().unwrap());
    let fps: u32 = arg("--fps").map_or(60, |v| v.parse().unwrap());
    let bitrate: u32 = arg("--bitrate").map_or(20_000_000, |v| v.parse().unwrap());
    let codec = arg("--codec").unwrap_or_else(|| "h264".into());
    let input = arg("--input").unwrap_or_else(|| "nv12".into());
    let out_path = arg("--out").unwrap_or_else(|| "nvenc_encode.h264".into());
    let times_path = arg("--times").unwrap_or_else(|| "nvenc_encode.json".into());
    let verify_dir = arg("--verify");
    let hevc = match codec.as_str() {
        "h264" => false,
        "hevc" => true,
        other => return Err(format!("--codec is h264 or hevc, not {other}").into()),
    };
    let format = match input.as_str() {
        "nv12" => FORMAT_NV12,
        "bgra" => FORMAT_ARGB,
        other => return Err(format!("--input is nv12 or bgra, not {other}").into()),
    };
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
    if args.iter().any(|a| a == "--synthetic") {
        return synthetic(&factory, hevc, format, &out_path);
    }

    let adapter = unsafe { factory.EnumAdapters1(0)? };
    let desc = unsafe { adapter.GetDesc1()? };
    let gpu = String::from_utf16_lossy(&desc.Description)
        .trim_end_matches('\0')
        .to_owned();
    if desc.VendorId != 0x10DE {
        return Err(format!("{gpu} drives the display, not an NVIDIA GPU").into());
    }
    let output: IDXGIOutput1 = unsafe { adapter.EnumOutputs(0)?.cast()? };
    let device = device_on(&adapter)?;
    let context = unsafe { device.GetImmediateContext()? };

    // One frame to size everything by.
    let mut dup = Duplicator::new(&output, &device, 20)?;
    let first = loop {
        dup.update_frame()?;
        if dup.updated {
            break dup
                .texture()
                .cloned()
                .expect("updated frames carry a texture");
        }
        dup.release_frame();
    };
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { first.GetDesc(&mut desc) };
    dup.release_frame();
    if desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM {
        return Err(format!("desktop is {:?}, not BGRA8", desc.Format).into());
    }
    let size = (desc.Width & !1, desc.Height & !1);
    let (width, height) = size;
    let captured_copy = texture(
        &device,
        (desc.Width, desc.Height),
        DXGI_FORMAT_B8G8R8A8_UNORM,
        true,
    )?;
    let converter = Converter12::new(
        &captured_copy,
        width,
        height,
        Sampling::Nearest,
        OutputFormat::Nv12Texture,
        YuvOptions {
            matrix: Matrix::Bt709,
            full_range: false,
        },
        1,
        None,
    )?;
    // One frame at a time, so the encoder reads the converter's own texture:
    // it is not written again before the packet is out.
    let source = if format == FORMAT_NV12 {
        converter
            .output_texture()
            .ok_or("the converter made no NV12 texture")?
            .clone()
    } else {
        texture(&device, size, DXGI_FORMAT_B8G8R8A8_UNORM, false)?
    };
    let nvenc = Nvenc::open(&device, hevc, width, height, fps, bitrate, format)?;
    let registered = nvenc.register(&source, width, height, format)?;

    if let Some(dir) = &verify_dir {
        fs::create_dir_all(dir)?;
    }
    let region: Vec<Crop> = Vec::new();
    // Per frame: pts, present, captured, input ready, submitted; and the packet.
    let mut frames: Vec<(u64, i64, i64, i64, i64)> = Vec::new();
    let mut packets: Vec<(u64, i64, Vec<u8>)> = Vec::new();
    let mut pts = 0u64;
    let cpu0 = process_cpu_seconds();
    let start = Instant::now();
    let deadline = start + Duration::from_secs_f64(seconds);
    while Instant::now() < deadline {
        dup.update_frame()?;
        if !dup.updated {
            dup.release_frame();
            continue;
        }
        let captured = qpc();
        let present = dup.last_present_time;
        let frame = dup
            .texture()
            .cloned()
            .expect("updated frames carry a texture");
        if format == FORMAT_NV12 {
            unsafe { context.CopyResource(&captured_copy, &frame) };
        } else {
            unsafe {
                context.CopySubresourceRegion(
                    &source,
                    0,
                    0,
                    0,
                    0,
                    &frame,
                    0,
                    Some(&D3D11_BOX {
                        left: 0,
                        top: 0,
                        front: 0,
                        right: width,
                        bottom: height,
                        back: 1,
                    }),
                );
                context.Flush();
            }
        }
        dup.release_frame();
        if format == FORMAT_NV12 {
            converter.process(
                &captured_copy,
                1,
                [1.0; 3],
                [0.0; 3],
                0,
                ToneMap::None,
                0,
                &region,
                &[],
            )?;
        }
        let ready = qpc();
        if let (Some(dir), FORMAT_NV12) = (&verify_dir, format) {
            if pts.is_multiple_of(VERIFY_EVERY) {
                fs::write(format!("{dir}/frame_{pts:06}.nv12"), converter.read_back()?)?;
            }
        }
        let submitted = qpc();
        let bytes = nvenc.encode(registered, width, height, pts)?;
        packets.push((pts, qpc(), bytes));
        frames.push((pts, present, captured, ready, submitted));
        pts += 1;
    }
    let wall = start.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu0;

    let mut file = fs::File::create(&out_path)?;
    for (_, _, bytes) in &packets {
        file.write_all(bytes)?;
    }
    let mut freq = 0i64;
    unsafe {
        let _ = QueryPerformanceFrequency(&mut freq);
    }
    let rows: Vec<String> = frames
        .iter()
        .map(|(p, a, b, c, d)| format!("[{p},{a},{b},{c},{d}]"))
        .collect();
    let out: Vec<String> = packets
        .iter()
        .map(|(p, at, bytes)| format!("[{p},{at},{}]", bytes.len()))
        .collect();
    fs::write(
        &times_path,
        format!(
            "{{\"gpu\":{gpu:?},\"encoder\":\"NVENC {codec}\",\"width\":{width},\"height\":{height},\
             \"fps\":{fps},\"bitrate\":{bitrate},\"qpc_frequency\":{freq},\"wall_s\":{wall},\
             \"cpu_s\":{cpu},\"error\":null,\"failure\":null,\
             \"applied\":\"NVENC 13.1, preset P1, ultra low latency, {input} in\",\
             \"frames\":[{}],\"packets\":[{}]}}",
            rows.join(","),
            out.join(","),
        ),
    )?;
    println!(
        "NVENC {codec} from {input} on {gpu}: {} frames, {:.1} fps, {:.2} ms CPU a frame",
        frames.len(),
        frames.len() as f64 / wall,
        cpu * 1000.0 / frames.len().max(1) as f64,
    );
    Ok(())
}
