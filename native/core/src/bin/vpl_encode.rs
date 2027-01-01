//! H.264, HEVC or AV1 encoding of captured frames on an Intel GPU, in place, through
//! oneVPL (Quick Sync). A measurement binary for ROADMAP § 7.3a and § 7.7.
//!
//! `mf_encode` fed the same NV12 texture to Intel's encoder through Media
//! Foundation and lost: 14.9 ms a frame. FFmpeg reaches the same hardware
//! through oneVPL in about 10 ms, but only from system memory. This is oneVPL
//! without the system memory: the NV12 texture `Converter12` writes is copied
//! on the GPU into a surface the encoder allocated, and encoded.
//!
//! - `vpl_encode --seconds 5 --out run.h264 --times run.json [--codec hevc|av1]
//!   [--rate vbr] [--qp 120] [--min-qp 60] [--usage 4] [--change BPS]
//!   [--keyframe-at N]
//!   [--depth 2] [--low-power] [--fps 165] [--bitrate 20000000] [--verify DIR]`
//!
//! `--depth` 1 captures the next picture once the encoder has finished the last,
//! so it is always the newest; 2 captures and converts it meanwhile. The encoder
//! itself never holds more than one. `run.json` has the layout of
//! `mf_encode`'s, and `benchmarks/encode_latency.py` judges the stream.
//!
//! `rapidshot_core::vpl` is what became of it. This stays to repeat the
//! measurement, with the choices that lost: `--depth 2`, `--no-low-power`.
use std::fs;
use std::io::Write;
use std::mem::size_of;
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rapidshot_core::converter12::{
    Converter12, Crop, Matrix, OutputFormat, Sampling, ToneMap, YuvOptions,
};
use rapidshot_core::duplicator::Duplicator;
use rapidshot_core::vpl::sys::*;
use windows::core::{Interface, BOOL};
use windows::Win32::Foundation::{FILETIME, HMODULE};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
const VERIFY_EVERY: u64 = 10;

/// Errors are negative; warnings are positive, and reported by the caller.
fn check(what: &str, status: Status) -> Res<Status> {
    if status < 0 {
        return Err(format!("{what}: oneVPL error {status}").into());
    }
    Ok(status)
}

fn qpc() -> i64 {
    let mut v = 0i64;
    unsafe {
        let _ = QueryPerformanceCounter(&mut v);
    }
    v
}

fn process_cpu_seconds() -> f64 {
    let (mut created, mut exited, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    unsafe {
        let _ = GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        );
    }
    let ticks = |t: FILETIME| ((t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64) as f64;
    (ticks(kernel) + ticks(user)) / 1e7
}

/// A frame the encoder has, on its way to the thread that waits for it.
struct Pending {
    pts: u64,
    sync: Handle,
    stream: Box<Bitstream>,
    _bytes: Vec<u8>,
}
// SAFETY: the pointers are a oneVPL sync point, which any thread of the session
// may wait on, and the heap buffer that travels with it.
unsafe impl Send for Pending {}

struct Session(Handle);
// SAFETY: a oneVPL session may be used from several threads.
unsafe impl Send for Session {}

struct Packet {
    pts: u64,
    /// The driver calls it a keyframe.
    key: bool,
    out_qpc: i64,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Flight {
    frames: usize,
    error: Option<String>,
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let seconds: f64 = arg("--seconds").map_or(5.0, |v| v.parse().unwrap());
    let fps: u32 = arg("--fps").map_or(60, |v| v.parse().unwrap());
    let bitrate: u32 = arg("--bitrate").map_or(20_000_000, |v| v.parse().unwrap());
    let depth: usize = arg("--depth").map_or(1, |v| v.parse().unwrap());
    let codec = arg("--codec").unwrap_or_else(|| "h264".into());
    let out_path = arg("--out").unwrap_or_else(|| "vpl_encode.h264".into());
    let times_path = arg("--times").unwrap_or_else(|| "vpl_encode.json".into());
    let verify_dir = arg("--verify");
    let (codec_id, profile) = match codec.as_str() {
        "h264" => (fourcc(b"AVC "), 77),
        "hevc" => (fourcc(b"HEVC"), 1),
        "av1" => (fourcc(b"AV1 "), 1),
        other => return Err(format!("--codec is h264, hevc or av1, not {other}").into()),
    };
    if !(1..=2).contains(&depth) {
        return Err("--depth is 1 or 2".into());
    }

    // The adapter that drives the primary display, and a device on it.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
    let adapter = unsafe { factory.EnumAdapters1(0)? };
    let gpu = String::from_utf16_lossy(&unsafe { adapter.GetDesc1()? }.Description)
        .trim_end_matches('\0')
        .to_owned();
    let output: IDXGIOutput1 = unsafe { adapter.EnumOutputs(0)?.cast()? };
    let mut device = None;
    unsafe {
        D3D11CreateDevice(
            &adapter,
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
    let device: ID3D11Device = device.unwrap();
    // The encoder calls into this device from its own threads.
    unsafe {
        let _ = device
            .cast::<ID3D11Multithread>()?
            .SetMultithreadProtected(true);
    }
    let context = unsafe { device.GetImmediateContext()? };

    // A hardware session through D3D11, on that device.
    let vpl = Vpl::load()?;
    let loader = unsafe { (vpl.load_dispatcher)() };
    for (name, value) in [
        (c"mfxImplDescription.Impl", 2u64),
        (c"mfxImplDescription.AccelerationMode", 0x300),
    ] {
        let config = unsafe { (vpl.create_config)(loader) };
        let value = Variant {
            version: 0x101,
            kind: 5, // a u32
            value,
        };
        check("filter", unsafe {
            (vpl.set_filter)(config, name.as_ptr().cast(), value)
        })?;
    }
    let mut session: Handle = std::ptr::null_mut();
    check("no hardware oneVPL implementation", unsafe {
        (vpl.create_session)(loader, 0, &mut session)
    })?;
    check("SetHandle(D3D11 device)", unsafe {
        (vpl.set_handle)(session, 3, device.as_raw())
    })?;
    let mut version = 0u32;
    unsafe { (vpl.query_version)(session, &mut version) };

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
    let (width, height) = (desc.Width & !1, desc.Height & !1);

    let shared_src = {
        let mut d = desc;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32;
        d.CPUAccessFlags = 0;
        d.MiscFlags = (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32;
        let mut t = None;
        unsafe { device.CreateTexture2D(&d, None, Some(&mut t))? };
        t.unwrap()
    };
    let converter = Converter12::new(
        &shared_src,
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
    let nv12 = converter
        .output_texture()
        .ok_or("the converter made no NV12 texture")?
        .clone();

    // SAFETY: plain numbers and null pointers, which zero is valid for.
    let mut param: VideoParam = unsafe { std::mem::zeroed() };
    // Always one. At two, this driver answers MFX_ERR_MORE_DATA to the first
    // frame and hands its packet out only with the next one (measured, H.264
    // and HEVC): a frame of latency.
    param.async_depth = 1;
    param.io_pattern = 1; // input in video memory
    param.mfx.codec_id = codec_id;
    param.mfx.codec_profile = profile;
    // 7 is best speed, as the FFmpeg runs ask for
    param.mfx.target_usage = arg("--usage").map_or(7, |v| v.parse().unwrap());
    param.mfx.gop_pic_size = (fps * 2) as u16;
    param.mfx.gop_ref_dist = 1; // no B-frames
    param.mfx.rate_control = match arg("--rate").as_deref() {
        None | Some("cbr") => 1,
        Some("vbr") => 2,
        Some(other) => return Err(format!("--rate is cbr or vbr, not {other}").into()),
    };
    param.mfx.target_kbps = (bitrate / 1000) as u16;
    param.mfx.max_kbps = (bitrate / 1000) as u16;
    if let Some(qp) = arg("--qp") {
        // One quantiser for every frame, in the fields the rates were in.
        let qp: u16 = qp.parse()?;
        param.mfx.rate_control = 3;
        param.mfx.initial_delay_kb = qp;
        param.mfx.target_kbps = qp;
        param.mfx.max_kbps = qp;
    }
    param.mfx.low_power = if has("--low-power") {
        0x10
    } else if has("--no-low-power") {
        0x20
    } else {
        0
    };
    let info = &mut param.mfx.frame_info;
    info.fourcc = fourcc(b"NV12");
    info.chroma_format = 1;
    info.pic_struct = 1;
    info.width = ((width + 15) & !15) as u16;
    info.height = ((height + 15) & !15) as u16;
    info.crop_w = width as u16;
    info.crop_h = height as u16;
    info.frame_rate_n = fps;
    info.frame_rate_d = 1;
    // The finest quantiser a frame may get, as an extension buffer.
    let mut limits = CodingOption2 {
        header: ExtBuffer {
            id: fourcc(b"CDO2"),
            size: size_of::<CodingOption2>() as u32,
        },
        before: [0; 20],
        qp: [0; 6],
        after: [0; 7],
    };
    let mut extensions = [(&raw mut limits).cast::<std::ffi::c_void>()];
    if let Some(finest) = arg("--min-qp") {
        limits.qp = [finest.parse()?, 0, finest.parse()?, 0, 0, 0];
        param.ext_param = extensions.as_mut_ptr().cast();
        param.num_ext_param = 1;
    }
    let mut accepted = param;
    let queried = check("ENCODE_Query", unsafe {
        (vpl.query)(session, &mut param, &mut accepted)
    })?;
    let initialised = check("ENCODE_Init", unsafe { (vpl.init)(session, &mut accepted) })?;
    let mut in_use = accepted;
    let finest = limits.qp;
    limits.qp = [0; 6];
    check("ENCODE_GetVideoParam", unsafe {
        (vpl.get_param)(session, &mut in_use)
    })?;
    // What the encoder settled on, since a setting it dropped would otherwise
    // be measured as if it applied.
    let applied = format!(
        "Query {queried}, Init {initialised}; async depth {}, target usage {}, GOP {} / ref \
         distance {}, rate control {}, {} kbps, low power {:#x}, {} reference frames, buffer {} KB, finest quantiser asked \
         for {finest:?}, in use {:?}",
        in_use.async_depth,
        in_use.mfx.target_usage,
        in_use.mfx.gop_pic_size,
        in_use.mfx.gop_ref_dist,
        in_use.mfx.rate_control,
        in_use.mfx.target_kbps as u32 * in_use.mfx.brc_multiplier.max(1) as u32,
        in_use.mfx.low_power,
        in_use.mfx.num_ref_frame,
        in_use.mfx.buffer_size_kb as u32 * in_use.mfx.brc_multiplier.max(1) as u32,
        limits.qp,
    );
    // `--change BPS`: that bitrate from the middle of the run on, without a new sequence;
    // `--keyframe-at N`: ask for one.
    let mut change: Option<u32> = arg("--change").map(|v| v.parse().unwrap());
    let keyframe_at: Option<u64> = arg("--keyframe-at").map(|v| v.parse().unwrap());
    let packet_bytes =
        (in_use.mfx.buffer_size_kb as usize * in_use.mfx.brc_multiplier.max(1) as usize * 1000)
            .max(4 << 20);

    let flight = Arc::new((Mutex::new(Flight::default()), Condvar::new()));
    let packets = Arc::new(Mutex::new(Vec::<Packet>::new()));
    let (submit, submitted) = channel::<Pending>();
    let waiter = {
        let (flight, packets, session) = (flight.clone(), packets.clone(), Session(session));
        std::thread::spawn(move || {
            let session = session;
            for pending in submitted {
                let status = unsafe { (vpl.sync)(session.0, pending.sync, 10_000) };
                let out_qpc = qpc();
                if status == 0 {
                    let s = &pending.stream;
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            s.data.add(s.data_offset as usize),
                            s.data_length as usize,
                        )
                    }
                    .to_vec();
                    packets.lock().unwrap().push(Packet {
                        pts: pending.pts,
                        key: s.frame_type & 0x80 != 0,
                        out_qpc,
                        bytes,
                    });
                }
                let mut f = flight.0.lock().unwrap();
                f.frames -= 1;
                if status != 0 {
                    f.error = Some(format!("SyncOperation: oneVPL status {status}"));
                }
                flight.1.notify_all();
            }
        })
    };

    if let Some(dir) = &verify_dir {
        fs::create_dir_all(dir)?;
    }
    // Marks the copy out of the converter's texture as done: the converter,
    // on D3D12, must not rewrite it before that.
    let copied = {
        let mut query = None;
        let desc = D3D11_QUERY_DESC {
            Query: D3D11_QUERY_EVENT,
            MiscFlags: 0,
        };
        unsafe { device.CreateQuery(&desc, Some(&mut query))? };
        query.unwrap()
    };
    let region: Vec<Crop> = Vec::new();
    // Per frame: pts, present, captured, nv12 ready, submitted.
    let mut frames: Vec<(u64, i64, i64, i64, i64)> = Vec::new();
    let mut pts = 0u64;
    let mut failure = None;
    let mut resource_kind = 0u32;
    let cpu0 = process_cpu_seconds();
    let start = Instant::now();
    let deadline = start + Duration::from_secs_f64(seconds);
    let wait_for_room = |depth: usize| {
        let mut f = flight.0.lock().unwrap();
        while f.frames >= depth && f.error.is_none() {
            f = flight.1.wait(f).unwrap();
        }
        f.error.is_none()
    };
    'run: while Instant::now() < deadline {
        // Room in the encoder first, then the newest picture: the other way
        // round, the picture ages while it waits.
        if !wait_for_room(depth) {
            break;
        }
        if let Err(e) = dup.update_frame() {
            failure = Some(format!("capture: {e:?}"));
            break;
        }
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
        unsafe { context.CopyResource(&shared_src, &frame) };
        dup.release_frame();
        // "Not yet" is a success code, so the answer is in `done`.
        let mut done = BOOL(0);
        while pts > 0 && !done.as_bool() {
            unsafe {
                context.GetData(
                    &copied,
                    Some((&mut done as *mut BOOL).cast()),
                    size_of::<BOOL>() as u32,
                    0,
                )?
            };
            if !done.as_bool() {
                std::thread::yield_now();
            }
        }
        converter.process(
            &shared_src,
            1,
            [1.0; 3],
            [0.0; 3],
            0,
            ToneMap::None,
            0,
            &region,
            &[],
        )?;
        let ready = qpc();
        if let Some(dir) = &verify_dir {
            if pts.is_multiple_of(VERIFY_EVERY) {
                fs::write(format!("{dir}/frame_{pts:06}.nv12"), converter.read_back()?)?;
            }
        }

        if !wait_for_room(1) {
            break;
        }
        let mut surface: *mut Surface = std::ptr::null_mut();
        check("GetSurfaceForEncode", unsafe {
            (vpl.surface_for_encode)(session, &mut surface)
        })?;
        let interface = unsafe { &*(*surface).interface };
        let mut native: Handle = std::ptr::null_mut();
        check("GetNativeHandle", unsafe {
            (interface.native_handle)(surface, &mut native, &mut resource_kind)
        })?;
        if resource_kind != 5 {
            return Err(format!("the encoder's surface is kind {resource_kind}, not D3D11").into());
        }
        let target = unsafe { ID3D11Texture2D::from_raw_borrowed(&native) }
            .ok_or("the encoder gave no texture")?;
        unsafe {
            context.CopySubresourceRegion(target, 0, 0, 0, 0, &nv12, 0, None);
            context.End(&copied);
            context.Flush();
            (*surface).data.time_stamp = pts;
        }

        if let Some(to) = change.filter(|_| start.elapsed().as_secs_f64() > seconds / 2.0) {
            change = None;
            let mut option = ResetOption {
                header: ExtBuffer {
                    id: fourcc(b"ENRO"),
                    size: size_of::<ResetOption>() as u32,
                },
                start_new_sequence: 0x20,
                reserved: [0; 11],
            };
            let mut buffers = [(&raw mut option).cast::<std::ffi::c_void>()];
            let mut new = in_use;
            new.mfx.target_kbps = (to / 1000) as u16;
            new.mfx.max_kbps = (to / 1000) as u16;
            new.ext_param = buffers.as_mut_ptr().cast();
            new.num_ext_param = 1;
            let status = unsafe { (vpl.reset)(session, &mut new) };
            println!("at frame {pts}: {to} bits a second, status {status}");
        }
        // SAFETY: numbers and null pointers.
        let mut control: EncodeCtrl = unsafe { std::mem::zeroed() };
        control.frame_type = 0x1 | 0x40 | 0x80;
        let control: *mut EncodeCtrl = if keyframe_at == Some(pts) {
            &mut control
        } else {
            std::ptr::null_mut()
        };

        let mut bytes = vec![0u8; packet_bytes];
        let mut stream = Box::new(unsafe { std::mem::zeroed::<Bitstream>() });
        stream.data = bytes.as_mut_ptr();
        stream.max_length = packet_bytes as u32;
        let mut sync: Handle = std::ptr::null_mut();
        loop {
            let status =
                unsafe { (vpl.encode)(session, control, surface, &mut *stream, &mut sync) };
            if status == WRN_DEVICE_BUSY {
                std::thread::yield_now();
                continue;
            }
            if status < 0 || sync.is_null() {
                // More data would mean it is holding frames back.
                failure = Some(format!(
                    "EncodeFrameAsync: status {status}{}",
                    if status == ERR_MORE_DATA {
                        ", it is buffering"
                    } else {
                        ""
                    }
                ));
                unsafe { (interface.release)(surface) };
                break 'run;
            }
            break;
        }
        unsafe { (interface.release)(surface) };
        frames.push((pts, present, captured, ready, qpc()));
        flight.0.lock().unwrap().frames += 1;
        submit.send(Pending {
            pts,
            sync,
            stream,
            _bytes: bytes,
        })?;
        pts += 1;
    }
    let wall = start.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu0;
    drop(submit);
    let _ = waiter.join();
    let error = flight.0.lock().unwrap().error.clone();

    let packets = std::mem::take(&mut *packets.lock().unwrap());
    let mut file = fs::File::create(&out_path)?;
    for p in &packets {
        file.write_all(&p.bytes)?;
    }
    let mut freq = 0i64;
    unsafe {
        let _ = QueryPerformanceFrequency(&mut freq);
    }
    let text = |v: &Option<String>| v.as_ref().map_or("null".into(), |e| format!("{e:?}"));
    let join = |rows: Vec<String>| rows.join(",");
    fs::write(
        &times_path,
        format!(
            "{{\"gpu\":{gpu:?},\"encoder\":\"oneVPL {codec} {}.{}\",\"width\":{width},\
             \"height\":{height},\"fps\":{fps},\"bitrate\":{bitrate},\"depth\":{depth},\
             \"qpc_frequency\":{freq},\"wall_s\":{wall},\"cpu_s\":{cpu},\"error\":{},\
             \"failure\":{},\"applied\":{applied:?},\"frames\":[{}],\"packets\":[{}]}}",
            version >> 16,
            version & 0xffff,
            text(&error),
            text(&failure),
            join(
                frames
                    .iter()
                    .map(|(p, a, b, c, d)| format!("[{p},{a},{b},{c},{d}]"))
                    .collect()
            ),
            join(
                packets
                    .iter()
                    .map(|p| format!("[{},{},{}]", p.pts, p.out_qpc, p.bytes.len()))
                    .collect()
            ),
        ),
    )?;
    let keys: Vec<u64> = packets.iter().filter(|p| p.key).map(|p| p.pts).collect();
    println!("keyframes: {keys:?}");
    println!(
        "oneVPL {codec} on {gpu}: {} frames, {} packets, {:.1} fps, {:.2} ms CPU a frame{}{}\n  {applied}",
        frames.len(),
        packets.len(),
        frames.len() as f64 / wall,
        cpu * 1000.0 / frames.len().max(1) as f64,
        error.map_or(String::new(), |e| format!(", encoder error: {e}")),
        failure.map_or(String::new(), |e| format!(", stopped: {e}")),
    );
    unsafe {
        (vpl.close_encoder)(session);
        (vpl.close_session)(session);
        (vpl.unload)(loader);
    }
    Ok(())
}
