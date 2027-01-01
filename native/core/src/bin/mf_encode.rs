//! Hardware H.264 encoding of captured frames, in place on the GPU.
//!
//! ROADMAP § 7.3a step 4. The PyAV measurements showed the encoder is not the
//! bottleneck: getting NV12 to it is -- the readback to system memory alone
//! was 6.5 ms of a 25.7 ms screen-to-packet. `Converter12` already writes NV12
//! into a D3D11 texture on the capture device; this feeds that texture to a
//! hardware Media Foundation encoder on the same device, with no readback and
//! no CPU copy, and measures it.
//!
//! - `mf_encode --list`: the hardware encoders, their adapters, and
//!   whether each activates.
//! - `mf_encode --seconds 5 --out run.h264 --times run.json [--verify DIR]`:
//!   capture the primary display for that long and encode every new frame.
//!   `run.json` holds, per frame, the QPC times of Windows' present, the
//!   capture, the finished NV12 texture, the submission, and the packet
//!   coming out; the Python harness decodes `run.h264` and judges it. With
//!   `--verify`, every 10th frame's NV12 is also read back to DIR -- which
//!   costs time, so a verify run is for correctness, not for timing.
//!
//! `--timer-1ms` and `--own-device` are what makes it fast; without them it is the
//! measurement of November (`benchmarks/mf-tuning-intel-only-2026-12-30.md`).
//! `--codec`, `--rate`, `--strip-padding`, `--quality-vs-speed`, `--remoting` and `--wait-packet` vary
//! the rest.
//!
//! `--software` is Microsoft's own H.264 encoder instead, from system memory; `--threads`,
//! `--qp` and `--settings-first` were tried on it
//! (`benchmarks/av1-and-software-encoder-intel-only-2026-12-30.md`).
//!
//! Hardware MFTs are asynchronous: "need input" and "have output" arrive as
//! events. A thread of its own waits for them, so a packet is timed when the
//! encoder produces it rather than when the capture loop next looks. Media
//! Foundation needs a multithreaded COM apartment (measured in
//! `encode_latency.py`: FFmpeg's MF encoder refuses an STA thread).
//!
//! The converter rewrites its NV12 texture every frame, and the encoder may
//! still be reading the last one, so each frame is first copied on the GPU
//! into a ring slot the encoder owns until it is done with it.
use std::collections::VecDeque;
use std::fs;
use std::io::Write;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rapidshot_core::converter12::{
    Converter12, Crop, Matrix, OutputFormat, Sampling, ToneMap, YuvOptions,
};
use rapidshot_core::duplicator::Duplicator;
use windows::core::{IUnknown, Interface, GUID, PCWSTR, PWSTR};
use windows::Win32::Foundation::{
    CloseHandle, FILETIME, GENERIC_ALL, HMODULE, LUID, VARIANT_FALSE, VARIANT_TRUE,
};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Media::timeBeginPeriod;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::System::Threading::*;
use windows::Win32::System::Variant::{VARIANT, VT_BOOL, VT_UI4, VT_UI8};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// How much of a packet is left without its padding. At a constant bitrate Intel's
/// encoder fills frames up with zero bytes after the picture (`trailing_zero_8bits`).
/// They are never the picture's own: H.264 and HEVC forbid a NAL unit to end in one.
fn without_padding(packet: &[u8]) -> usize {
    packet.iter().rposition(|&b| b != 0).map_or(0, |at| at + 1)
}

#[test]
fn only_padding_is_cut_off() {
    for (packet, left) in [
        (&[0, 0, 1, 0x41, 0x9a, 0x80, 0, 0, 0, 0][..], 6),
        (&[0, 0, 1, 0x41, 0x9a, 0x80], 6),
        (&[0, 0, 1, 0x41, 0, 0, 3, 0], 7),
        (&[0, 0, 0], 0),
        (&[], 0),
    ] {
        assert_eq!(without_padding(packet), left, "{packet:?}");
    }
}

fn process_cpu_seconds() -> f64 {
    let mut times = [FILETIME::default(); 4];
    let [created, exited, kernel, user] = &mut times;
    unsafe {
        let _ = GetProcessTimes(GetCurrentProcess(), created, exited, kernel, user);
    }
    let ticks = |t: FILETIME| ((t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64) as f64;
    (ticks(times[2]) + ticks(times[3])) / 1e7
}

/// Ask Windows for a 1 ms timer (`--timer-1ms`). Intel's encoder waits on the
/// Windows clock, so at the default 15.6 ms tick a frame takes one tick. Windows
/// 11 ignores the request from a process with no visible window unless it opts
/// out of that first. The process's end undoes both.
fn one_ms_timer() -> Res<()> {
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        StateMask: 0,
    };
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        )?;
        if timeBeginPeriod(1) != 0 {
            return Err("timeBeginPeriod(1) was refused".into());
        }
    }
    Ok(())
}

const RING: usize = 4;
const VERIFY_EVERY: u64 = 10;

fn qpc() -> i64 {
    let mut v = 0i64;
    unsafe {
        let _ = QueryPerformanceCounter(&mut v);
    }
    v
}

fn variant_bool(value: bool) -> VARIANT {
    let mut v = VARIANT::default();
    unsafe {
        let inner = &mut *v.Anonymous.Anonymous;
        inner.vt = VT_BOOL;
        inner.Anonymous.boolVal = if value { VARIANT_TRUE } else { VARIANT_FALSE };
    }
    v
}

fn variant_u32(value: u32) -> VARIANT {
    let mut v = VARIANT::default();
    unsafe {
        let inner = &mut *v.Anonymous.Anonymous;
        inner.vt = VT_UI4;
        inner.Anonymous.ulVal = value;
    }
    v
}

fn variant_u64(value: u64) -> VARIANT {
    let mut v = VARIANT::default();
    unsafe {
        let inner = &mut v.Anonymous.Anonymous;
        inner.vt = VT_UI8;
        inner.Anonymous.ullVal = value;
    }
    v
}

fn luid_u64(luid: LUID) -> u64 {
    ((luid.HighPart as u32 as u64) << 32) | luid.LowPart as u64
}

/// A COM pointer used from the event thread. Media Foundation objects here
/// live in the multithreaded apartment, where that is allowed; windows-rs
/// cannot know it, so the claim is made once, here.
struct Mta<T>(T);
unsafe impl<T> Send for Mta<T> {}
unsafe impl<T> Sync for Mta<T> {}

struct HwEncoder {
    name: String,
    activate: IMFActivate,
}

fn hardware_encoders(subtype: GUID) -> Res<Vec<HwEncoder>> {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: MFVideoFormat_NV12,
    };
    let output = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: subtype,
    };
    let mut list: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count = 0u32;
    unsafe {
        MFTEnumEx(
            MFT_CATEGORY_VIDEO_ENCODER,
            MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
            Some(&input),
            Some(&output),
            &mut list,
            &mut count,
        )?;
    }
    let mut found = Vec::new();
    for i in 0..count as usize {
        let Some(activate) = (unsafe { (*list.add(i)).take() }) else {
            continue;
        };
        let name = unsafe {
            let mut text = PWSTR::null();
            let mut len = 0u32;
            if activate
                .GetAllocatedString(&MFT_FRIENDLY_NAME_Attribute, &mut text, &mut len)
                .is_ok()
            {
                let s = text.to_string().unwrap_or_default();
                CoTaskMemFree(Some(text.0 as *const _));
                s
            } else {
                "(unnamed)".into()
            }
        };
        found.push(HwEncoder { name, activate });
    }
    unsafe { CoTaskMemFree(Some(list as *const _)) };
    Ok(found)
}

fn transform_luid(transform: &IMFTransform) -> Option<u64> {
    let attributes = unsafe { transform.GetAttributes() }.ok()?;
    let mut blob = [0u8; 8];
    let mut size = 0u32;
    if unsafe { attributes.GetBlob(&MFT_ENUM_ADAPTER_LUID, &mut blob, Some(&mut size)) }.is_ok()
        && size == 8
    {
        return Some(u64::from_le_bytes(blob));
    }
    unsafe { attributes.GetUINT64(&MFT_ENUM_ADAPTER_LUID) }.ok()
}

fn list() -> Res<()> {
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
    let mut adapters = Vec::new();
    let mut i = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(i) } {
        let desc = unsafe { adapter.GetDesc1()? };
        adapters.push((
            luid_u64(desc.AdapterLuid),
            String::from_utf16_lossy(&desc.Description)
                .trim_end_matches('\0')
                .to_owned(),
        ));
        i += 1;
    }
    println!("adapters:");
    for (luid, name) in &adapters {
        println!("  {luid:#018x}  {name}");
    }
    for (codec, subtype) in [
        ("H.264", MFVideoFormat_H264),
        ("HEVC", MFVideoFormat_HEVC),
        ("AV1", MFVideoFormat_AV1),
    ] {
        println!("hardware {codec} encoders (NV12 in), in Media Foundation's order:");
        for e in hardware_encoders(subtype)? {
            match unsafe { e.activate.ActivateObject::<IMFTransform>() } {
                Ok(transform) => {
                    let adapter = transform_luid(&transform)
                        .and_then(|l| adapters.iter().find(|(a, _)| *a == l))
                        .map_or("no adapter LUID reported".to_owned(), |(_, n)| n.clone());
                    let aware = unsafe { transform.GetAttributes() }
                        .and_then(|a| unsafe { a.GetUINT32(&MF_SA_D3D11_AWARE) })
                        .unwrap_or(0)
                        != 0;
                    println!(
                        "  {} | activates | adapter: {adapter} | D3D11-aware: {aware}",
                        e.name
                    );
                }
                Err(err) => println!("  {} | REFUSES to activate: {err}", e.name),
            }
            unsafe {
                let _ = e.activate.ShutdownObject();
            }
        }
    }
    Ok(())
}

struct Settings {
    /// H.264 or HEVC (`--codec`).
    subtype: GUID,
    /// `--rate`: cbr, vbr, peak or low-delay.
    rate: String,
    /// `--max-bitrate`; with `--rate peak` it is the bitrate unless given.
    max_bitrate: Option<u32>,
    /// `--buffer`, in bytes, and `--min-qp`, `--max-qp`.
    buffer: Option<u32>,
    min_qp: Option<u32>,
    max_qp: Option<u32>,
    /// `--qp`, with `--rate quality`, and `--threads`.
    qp: Option<u32>,
    threads: Option<u32>,
    /// `--settings-first`: before the media types instead of after them.
    settings_first: bool,
    width: u32,
    height: u32,
    fps: u32,
    bitrate: u32,
    /// CODECAPI_AVEncCommonQualityVsSpeed, 0 (fastest) to 100; None leaves the encoder's default.
    speed: Option<u32>,
    low_latency: bool,
    /// Say that this is a remote desktop (`--remoting`).
    remoting: bool,
}

/// Which codec properties the encoder accepted; reported, because a refused
/// low-latency switch would otherwise be measured as if it applied.
fn configure(transform: &IMFTransform, s: &Settings) -> Res<Vec<(String, String)>> {
    let mut applied = Vec::new();
    if s.settings_first {
        apply_settings(transform, s, &mut applied)?;
    }
    unsafe {
        if let Ok(attributes) = transform.GetAttributes() {
            let _ = attributes.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1);
            let _ = attributes.SetUINT32(&MF_LOW_LATENCY, s.low_latency as u32);
        }

        let out = MFCreateMediaType()?;
        out.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
        out.SetGUID(&MF_MT_SUBTYPE, &s.subtype)?;
        out.SetUINT32(&MF_MT_AVG_BITRATE, s.bitrate)?;
        out.SetUINT64(
            &MF_MT_FRAME_SIZE,
            ((s.width as u64) << 32) | s.height as u64,
        )?;
        out.SetUINT64(&MF_MT_FRAME_RATE, ((s.fps as u64) << 32) | 1)?;
        out.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
        let profile = if s.subtype == MFVideoFormat_HEVC {
            eAVEncH265VProfile_Main_420_8.0
        } else if s.subtype == MFVideoFormat_AV1 {
            eAVEncAV1VProfile_Main_420_8.0
        } else {
            eAVEncH264VProfile_Main.0
        };
        out.SetUINT32(&MF_MT_MPEG2_PROFILE, profile as u32)?;
        transform.SetOutputType(0, &out, 0)?;

        let input = MFCreateMediaType()?;
        input.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
        input.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12)?;
        input.SetUINT64(
            &MF_MT_FRAME_SIZE,
            ((s.width as u64) << 32) | s.height as u64,
        )?;
        input.SetUINT64(&MF_MT_FRAME_RATE, ((s.fps as u64) << 32) | 1)?;
        input.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
        transform.SetInputType(0, &input, 0)?;
    }
    if !s.settings_first {
        apply_settings(transform, s, &mut applied)?;
    }
    Ok(applied)
}

fn apply_settings(
    transform: &IMFTransform,
    s: &Settings,
    applied: &mut Vec<(String, String)>,
) -> Res<()> {
    unsafe {
        if let Ok(codec) = transform.cast::<ICodecAPI>() {
            let mut set = |name: &str, key: &windows::core::GUID, value: VARIANT| {
                let result = codec.SetValue(key, &value);
                applied.push((
                    name.to_owned(),
                    match result {
                        Ok(()) => "applied".to_owned(),
                        Err(e) => format!("refused: {e}"),
                    },
                ));
            };
            set(
                &format!("AVLowLatencyMode={}", s.low_latency),
                &CODECAPI_AVLowLatencyMode,
                variant_bool(s.low_latency),
            );
            set(
                &format!("AVEncCommonRateControlMode={}", s.rate),
                &CODECAPI_AVEncCommonRateControlMode,
                variant_u32(match s.rate.as_str() {
                    "cbr" => eAVEncCommonRateControlMode_CBR.0,
                    "vbr" => eAVEncCommonRateControlMode_UnconstrainedVBR.0,
                    "peak" => eAVEncCommonRateControlMode_PeakConstrainedVBR.0,
                    "low-delay" => eAVEncCommonRateControlMode_LowDelayVBR.0,
                    "quality" => eAVEncCommonRateControlMode_Quality.0,
                    other => return Err(format!("--rate {other}?").into()),
                } as u32),
            );
            if let Some(most) = s.max_bitrate.or((s.rate == "peak").then_some(s.bitrate)) {
                set(
                    &format!("AVEncCommonMaxBitRate={most}"),
                    &CODECAPI_AVEncCommonMaxBitRate,
                    variant_u32(most),
                );
            }
            for (name, key, value) in [
                (
                    "AVEncCommonBufferSize",
                    &CODECAPI_AVEncCommonBufferSize,
                    s.buffer,
                ),
                ("AVEncVideoMinQP", &CODECAPI_AVEncVideoMinQP, s.min_qp),
                ("AVEncVideoMaxQP", &CODECAPI_AVEncVideoMaxQP, s.max_qp),
                (
                    "AVEncNumWorkerThreads",
                    &CODECAPI_AVEncNumWorkerThreads,
                    s.threads,
                ),
            ] {
                if let Some(value) = value {
                    set(&format!("{name}={value}"), key, variant_u32(value));
                }
            }
            if let Some(qp) = s.qp {
                // The one setting here that is a 64-bit number; 32 bits are refused.
                set(
                    &format!("AVEncVideoEncodeQP={qp}"),
                    &CODECAPI_AVEncVideoEncodeQP,
                    variant_u64(qp as u64),
                );
            }
            set(
                "AVEncCommonMeanBitRate",
                &CODECAPI_AVEncCommonMeanBitRate,
                variant_u32(s.bitrate),
            );
            set(
                "AVEncMPVDefaultBPictureCount=0",
                &CODECAPI_AVEncMPVDefaultBPictureCount,
                variant_u32(0),
            );
            set(
                "AVEncMPVGOPSize",
                &CODECAPI_AVEncMPVGOPSize,
                variant_u32(s.fps * 2),
            );
            if s.remoting {
                set(
                    "AVScenarioInfo=DisplayRemoting",
                    &CODECAPI_AVScenarioInfo,
                    variant_u32(eAVScenarioInfo_DisplayRemoting.0 as u32),
                );
            }
            if let Some(speed) = s.speed {
                set(
                    &format!("AVEncCommonQualityVsSpeed={speed}"),
                    &CODECAPI_AVEncCommonQualityVsSpeed,
                    variant_u32(speed),
                );
            }
        } else {
            applied.push(("ICodecAPI".into(), "not exposed".into()));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Credits {
    need_input: u32,
    packets: u64,
    drained: bool,
    error: Option<String>,
}

struct Packet {
    sample_time: i64,
    /// The quantiser the encoder says it used; -1 if it does not say.
    qp: i64,
    out_qpc: i64,
    bytes: Vec<u8>,
}

/// One finished packet; `None` when the encoder needs more input first, or has just
/// settled its output type.
fn take_packet(transform: &IMFTransform, strip: bool) -> windows::core::Result<Option<Packet>> {
    let info = unsafe { transform.GetOutputStreamInfo(0) };
    let provides_samples = info
        .as_ref()
        .is_ok_and(|i| i.dwFlags & MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32 != 0);
    let mut buffer = MFT_OUTPUT_DATA_BUFFER::default();
    if !provides_samples {
        let size = info.map_or(0, |i| i.cbSize).max(4 << 20);
        let sample = unsafe { MFCreateSample()? };
        unsafe { sample.AddBuffer(&MFCreateMemoryBuffer(size)?)? };
        buffer.pSample = ManuallyDrop::new(Some(sample));
    }
    let mut status = 0u32;
    let result =
        unsafe { transform.ProcessOutput(0, std::slice::from_mut(&mut buffer), &mut status) };
    let out_qpc = qpc();
    let sample = unsafe { ManuallyDrop::take(&mut buffer.pSample) };
    unsafe { drop(ManuallyDrop::take(&mut buffer.pEvents)) };
    match result {
        Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(None),
        Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
            // The encoder settled its output type: take it as offered.
            unsafe {
                transform.SetOutputType(0, &transform.GetOutputAvailableType(0, 0)?, 0)?;
            }
            return Ok(None);
        }
        other => other?,
    }
    let Some(sample) = sample else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    unsafe {
        let media = sample.ConvertToContiguousBuffer()?;
        let (mut data, mut len) = (std::ptr::null_mut(), 0u32);
        media.Lock(&mut data, None, Some(&mut len))?;
        let all = std::slice::from_raw_parts(data, len as usize);
        let left = if strip {
            without_padding(all)
        } else {
            all.len()
        };
        bytes.extend_from_slice(&all[..left]);
        media.Unlock()?;
    }
    Ok(Some(Packet {
        sample_time: unsafe { sample.GetSampleTime() }.unwrap_or(-1),
        qp: unsafe { sample.GetUINT64(&MFSampleExtension_VideoEncodeQP) }
            .map_or(-1, |v| (v & 0xffff) as i64),
        out_qpc,
        bytes,
    }))
}

/// Wait for encoder events: count "need input", take every output.
fn event_loop(
    transform: Mta<IMFTransform>,
    credits: Arc<(Mutex<Credits>, Condvar)>,
    packets: Arc<Mutex<Vec<Packet>>>,
    strip: bool,
) {
    let transform = transform.0;
    let failed = |what: String| {
        credits.0.lock().unwrap().error = Some(what);
        credits.1.notify_all();
    };
    let generator: IMFMediaEventGenerator = match transform.cast() {
        Ok(g) => g,
        Err(e) => return failed(format!("no event generator: {e}")),
    };
    loop {
        let event = match unsafe { generator.GetEvent(MEDIA_EVENT_GENERATOR_GET_EVENT_FLAGS(0)) } {
            Ok(e) => e,
            Err(e) => return failed(format!("GetEvent: {e}")),
        };
        let kind = unsafe { event.GetType() }.unwrap_or(0);
        if kind == METransformNeedInput.0 as u32 {
            credits.0.lock().unwrap().need_input += 1;
            credits.1.notify_all();
        } else if kind == METransformHaveOutput.0 as u32 {
            match take_packet(&transform, strip) {
                Ok(Some(packet)) => {
                    packets.lock().unwrap().push(packet);
                    credits.0.lock().unwrap().packets += 1;
                    credits.1.notify_all();
                }
                Ok(None) => {}
                Err(e) => return failed(format!("ProcessOutput: {e}")),
            }
        } else if kind == METransformDrainComplete.0 as u32 {
            credits.0.lock().unwrap().drained = true;
            credits.1.notify_all();
            return;
        }
    }
}

fn texture_like(device: &ID3D11Device, like: &ID3D11Texture2D) -> Res<ID3D11Texture2D> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { like.GetDesc(&mut desc) };
    desc.MiscFlags = 0;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE.0 as u32;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.CPUAccessFlags = 0;
    let mut texture = None;
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
    Ok(texture.unwrap())
}

/// The texture on another device of the same adapter.
fn opened_on(device: &ID3D11Device, texture: &ID3D11Texture2D) -> Res<ID3D11Texture2D> {
    unsafe {
        let handle = texture.cast::<IDXGIResource1>()?.CreateSharedHandle(
            None,
            GENERIC_ALL.0,
            PCWSTR::null(),
        )?;
        let opened = device
            .cast::<ID3D11Device1>()
            .and_then(|d| d.OpenSharedResource1(handle));
        let _ = CloseHandle(handle);
        Ok(opened?)
    }
}

fn encode(args: &[String]) -> Res<()> {
    let arg = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let seconds: f64 = arg("--seconds").map_or(5.0, |v| v.parse().unwrap());
    let fps: u32 = arg("--fps").map_or(60, |v| v.parse().unwrap());
    let bitrate: u32 = arg("--bitrate").map_or(20_000_000, |v| v.parse().unwrap());
    let speed: Option<u32> = arg("--quality-vs-speed").map(|v| v.parse().unwrap());
    let low_latency = !args.iter().any(|a| a == "--no-low-latency");
    let subtype = match arg("--codec").as_deref() {
        None | Some("h264") => MFVideoFormat_H264,
        Some("hevc") => MFVideoFormat_HEVC,
        Some("av1") => MFVideoFormat_AV1,
        Some(other) => return Err(format!("--codec {other}?").into()),
    };
    let out_path = arg("--out").unwrap_or_else(|| "mf_encode.h264".into());
    let times_path = arg("--times").unwrap_or_else(|| "mf_encode.json".into());
    let verify_dir = arg("--verify");
    // Encode copies of one converted frame and capture nothing: the encoder's
    // own speed, with nothing else on the GPU.
    let encode_only = args.iter().any(|a| a == "--encode-only");
    if args.iter().any(|a| a == "--timer-1ms") {
        one_ms_timer()?;
    }
    // Two ways to keep the capture's wait for a frame out of the encoder's way.
    let own_device = args.iter().any(|a| a == "--own-device");
    let wait_packet = args.iter().any(|a| a == "--wait-packet");

    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
    let adapter = unsafe { factory.EnumAdapters1(0)? };
    let adapter_desc = unsafe { adapter.GetDesc1()? };
    let gpu = String::from_utf16_lossy(&adapter_desc.Description)
        .trim_end_matches('\0')
        .to_owned();
    let capture_luid = luid_u64(adapter_desc.AdapterLuid);
    let output: IDXGIOutput1 = unsafe { adapter.EnumOutputs(0)?.cast()? };
    let new_device = || -> Res<ID3D11Device> {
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
        let multithread: ID3D11Multithread = device.cast()?;
        unsafe {
            let _ = multithread.SetMultithreadProtected(true);
        }
        Ok(device)
    };
    let device = new_device()?;
    let context = unsafe { device.GetImmediateContext()? };
    let encoder_device = if own_device {
        new_device()?
    } else {
        device.clone()
    };
    let encoder_context = unsafe { encoder_device.GetImmediateContext()? };

    // Microsoft's encoder: on the CPU, from system memory, and synchronous.
    let software = args.iter().any(|a| a == "--software");
    // The encoder on the capture adapter.
    let mut chosen = None;
    if software {
        let t: IMFTransform =
            unsafe { CoCreateInstance(&CLSID_MSH264EncoderMFT, None, CLSCTX_INPROC_SERVER)? };
        chosen = Some(("Microsoft H264 Encoder MFT".to_owned(), t, None));
    }
    let candidates = if software {
        Vec::new()
    } else {
        hardware_encoders(subtype)?
    };
    for e in candidates {
        if let Ok(t) = unsafe { e.activate.ActivateObject::<IMFTransform>() } {
            let luid = transform_luid(&t);
            if luid.is_none() || luid == Some(capture_luid) {
                chosen = Some((e.name.clone(), t, Some(e.activate)));
                break;
            }
            let _ = unsafe { e.activate.ShutdownObject() };
        }
    }
    let (encoder_name, transform, activate) =
        chosen.ok_or("no hardware encoder for it activates on the capture adapter")?;
    // An asynchronous MFT refuses every call until unlocked
    // (MF_E_TRANSFORM_ASYNC_LOCKED), including the D3D manager below.
    if !software {
        unsafe {
            transform
                .GetAttributes()?
                .SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1)?;
        }
    }

    let mut token = 0u32;
    let mut manager = None;
    unsafe { MFCreateDXGIDeviceManager(&mut token, &mut manager)? };
    let manager: IMFDXGIDeviceManager = manager.unwrap();
    unsafe { manager.ResetDevice(&encoder_device, token)? };
    if !software {
        unsafe {
            transform.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, manager.as_raw() as usize)?;
        }
    }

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
    let nv12 = if own_device {
        opened_on(&encoder_device, &nv12)?
    } else {
        nv12
    };
    let ring: Vec<ID3D11Texture2D> = (0..RING)
        .map(|_| texture_like(&encoder_device, &nv12))
        .collect::<Res<_>>()?;

    let settings = Settings {
        subtype,
        rate: arg("--rate").unwrap_or_else(|| "cbr".into()),
        max_bitrate: arg("--max-bitrate").map(|v| v.parse().unwrap()),
        buffer: arg("--buffer").map(|v| v.parse().unwrap()),
        min_qp: arg("--min-qp").map(|v| v.parse().unwrap()),
        max_qp: arg("--max-qp").map(|v| v.parse().unwrap()),
        qp: arg("--qp").map(|v| v.parse().unwrap()),
        threads: arg("--threads").map(|v| v.parse().unwrap()),
        settings_first: args.iter().any(|a| a == "--settings-first"),
        width,
        height,
        fps,
        bitrate,
        speed,
        low_latency,
        remoting: args.iter().any(|a| a == "--remoting"),
    };
    let applied = configure(&transform, &settings)?;

    let credits = Arc::new((Mutex::new(Credits::default()), Condvar::new()));
    let packets = Arc::new(Mutex::new(Vec::<Packet>::new()));
    let strip = args.iter().any(|a| a == "--strip-padding");
    unsafe {
        transform.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)?;
        transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)?;
    }
    let events = (!software).then(|| {
        let t = Mta(transform.clone());
        let c = credits.clone();
        let p = packets.clone();
        std::thread::spawn(move || event_loop(t, c, p, strip))
    });

    if let Some(dir) = &verify_dir {
        fs::create_dir_all(dir)?;
    }
    let region: Vec<Crop> = Vec::new();
    // Per frame: pts, present, captured, nv12 ready, submitted.
    let mut frames: Vec<(u64, i64, i64, i64, i64)> = Vec::new();
    let mut pts = 0u64;
    let mut recent: VecDeque<usize> = VecDeque::new();
    let cpu0 = process_cpu_seconds();
    let start = Instant::now();
    let deadline = start + Duration::from_secs_f64(seconds);
    let mut failure = None;
    let mut converted_once = false;
    // Halfway through: `--change BPS`, `--change-qp N`. At a frame: `--keyframe-at N`.
    let mut changes = Vec::new();
    if let Some(v) = arg("--change") {
        let value = variant_u32(v.parse()?);
        changes.push(("bitrate", CODECAPI_AVEncCommonMeanBitRate, value));
    }
    if let Some(v) = arg("--change-qp") {
        let value = variant_u64(v.parse()?);
        changes.push(("quantiser", CODECAPI_AVEncVideoEncodeQP, value));
    }
    let keyframe_at: Option<u64> = arg("--keyframe-at").map(|v| v.parse().unwrap());
    while Instant::now() < deadline {
        let codec = transform.cast::<ICodecAPI>();
        if let (true, Ok(codec)) = (start.elapsed().as_secs_f64() > seconds / 2.0, &codec) {
            for (name, key, value) in changes.drain(..) {
                let done = unsafe { codec.SetValue(&key, &value) };
                println!("at frame {pts}: {name}: {done:?}");
            }
        }
        if let (true, Ok(codec)) = (keyframe_at == Some(pts), &codec) {
            let done =
                unsafe { codec.SetValue(&CODECAPI_AVEncVideoForceKeyFrame, &variant_u32(1)) };
            println!("at frame {pts}: keyframe: {done:?}");
        }
        let (captured, present);
        if encode_only && converted_once {
            captured = qpc();
            present = 0;
        } else {
            if let Err(e) = dup.update_frame() {
                failure = Some(format!("capture: {e:?}"));
                break;
            }
            if !dup.updated {
                dup.release_frame();
                continue;
            }
            captured = qpc();
            present = dup.last_present_time;
            let frame = dup
                .texture()
                .cloned()
                .expect("updated frames carry a texture");
            unsafe { context.CopyResource(&shared_src, &frame) };
            dup.release_frame();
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
            converted_once = true;
        }
        let in_memory = if software {
            Some(converter.read_back()?)
        } else {
            None
        };
        let ready = qpc();
        if let Some(dir) = &verify_dir {
            if pts.is_multiple_of(VERIFY_EVERY) {
                fs::write(format!("{dir}/frame_{pts:06}.nv12"), converter.read_back()?)?;
            }
        }

        if let Some(picture) = in_memory {
            let sample = unsafe { MFCreateSample()? };
            unsafe {
                let media = MFCreateMemoryBuffer(picture.len() as u32)?;
                let mut to = std::ptr::null_mut();
                media.Lock(&mut to, None, None)?;
                std::ptr::copy_nonoverlapping(picture.as_ptr(), to, picture.len());
                media.Unlock()?;
                media.SetCurrentLength(picture.len() as u32)?;
                sample.AddBuffer(&media)?;
                sample.SetSampleTime((pts as i64) * 10_000_000 / fps as i64)?;
                sample.SetSampleDuration(10_000_000 / fps as i64)?;
            }
            frames.push((pts, present, captured, ready, qpc()));
            pts += 1;
            unsafe { transform.ProcessInput(0, &sample, 0)? };
            while let Some(packet) = take_packet(&transform, strip)? {
                packets.lock().unwrap().push(packet);
            }
            continue;
        }

        // Wait for the encoder to ask for input.
        {
            let (lock, cv) = &*credits;
            let mut c = lock.lock().unwrap();
            while c.need_input == 0 && c.error.is_none() {
                c = cv.wait(c).unwrap();
            }
            if let Some(e) = &c.error {
                failure = Some(e.clone());
                break;
            }
            c.need_input -= 1;
        }
        let slot = (pts as usize) % RING;
        recent.push_back(slot);
        unsafe { encoder_context.CopyResource(&ring[slot], &nv12) };
        let surface: IUnknown = ring[slot].cast()?;
        let media =
            unsafe { MFCreateDXGISurfaceBuffer(&ID3D11Texture2D::IID, &surface, 0, false)? };
        if let Ok(max) = unsafe { media.GetMaxLength() } {
            let _ = unsafe { media.SetCurrentLength(max) };
        }
        let sample = unsafe { MFCreateSample()? };
        unsafe {
            sample.AddBuffer(&media)?;
            sample.SetSampleTime((pts as i64) * 10_000_000 / fps as i64)?;
            sample.SetSampleDuration(10_000_000 / fps as i64)?;
            transform.ProcessInput(0, &sample, 0)?;
        }
        frames.push((pts, present, captured, ready, qpc()));
        pts += 1;
        if wait_packet {
            let (lock, cv) = &*credits;
            let _ = cv.wait_timeout_while(lock.lock().unwrap(), Duration::from_millis(500), |c| {
                c.packets < pts && c.error.is_none()
            });
        }
    }

    let wall = start.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu0;
    unsafe {
        let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
        let _ = transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
    }
    if software {
        while let Some(packet) = take_packet(&transform, strip)? {
            packets.lock().unwrap().push(packet);
        }
        credits.0.lock().unwrap().drained = true;
    } else {
        let (lock, cv) = &*credits;
        let c = lock.lock().unwrap();
        let _ = cv.wait_timeout_while(c, Duration::from_secs(5), |c| {
            !c.drained && c.error.is_none()
        });
    }
    let drained_ok = credits.0.lock().unwrap().drained;
    if let (true, Some(events)) = (drained_ok, events) {
        let _ = events.join();
    }
    let error = credits.0.lock().unwrap().error.clone();

    let packets = std::mem::take(&mut *packets.lock().unwrap());
    let mut stream = fs::File::create(&out_path)?;
    for p in &packets {
        stream.write_all(&p.bytes)?;
    }
    let mut freq = 0i64;
    unsafe {
        let _ = QueryPerformanceFrequency(&mut freq);
    }
    let mut json = String::new();
    json.push_str(&format!(
        "{{\"gpu\":{:?},\"encoder\":{:?},\"width\":{width},\"height\":{height},\"fps\":{fps},\
         \"bitrate\":{bitrate},\"qpc_frequency\":{freq},\"ring\":{RING},\"wall_s\":{wall},\"cpu_s\":{cpu},\"drained\":{drained_ok},\
         \"error\":{},\"failure\":{},\"applied\":[",
        gpu,
        encoder_name,
        error
            .as_ref()
            .map_or("null".to_owned(), |e| format!("{e:?}")),
        failure
            .as_ref()
            .map_or("null".to_owned(), |e| format!("{e:?}")),
    ));
    json.push_str(
        &applied
            .iter()
            .map(|(k, v)| format!("[{k:?},{v:?}]"))
            .collect::<Vec<_>>()
            .join(","),
    );
    json.push_str("],\"frames\":[");
    json.push_str(
        &frames
            .iter()
            .map(|(p, a, b, c, d)| format!("[{p},{a},{b},{c},{d}]"))
            .collect::<Vec<_>>()
            .join(","),
    );
    json.push_str("],\"packets\":[");
    json.push_str(
        &packets
            .iter()
            .map(|p| format!("[{},{},{}]", p.sample_time, p.out_qpc, p.bytes.len()))
            .collect::<Vec<_>>()
            .join(","),
    );
    json.push_str("],\"qp\":[");
    json.push_str(
        &packets
            .iter()
            .map(|p| p.qp.to_string())
            .collect::<Vec<_>>()
            .join(","),
    );
    json.push_str("]}");
    fs::write(&times_path, json)?;
    println!(
        "{encoder_name} on {gpu}: {} frames, {} packets, {} bytes, drained {drained_ok}{}{}",
        frames.len(),
        packets.len(),
        packets.iter().map(|p| p.bytes.len()).sum::<usize>(),
        error.map_or(String::new(), |e| format!(", encoder error: {e}")),
        failure.map_or(String::new(), |e| format!(", stopped: {e}")),
    );
    for (k, v) in &applied {
        println!("  {k}: {v}");
    }
    if let Some(activate) = activate {
        let _ = unsafe { activate.ShutdownObject() };
    }
    drop(recent);
    Ok(())
}

fn main() -> Res<()> {
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).ok()? };
    unsafe { MFStartup(MF_VERSION, MFSTARTUP_FULL)? };
    let args: Vec<String> = std::env::args().collect();
    let result = if args.iter().any(|a| a == "--list") {
        list()
    } else {
        encode(&args)
    };
    unsafe {
        let _ = MFShutdown();
    }
    result
}
