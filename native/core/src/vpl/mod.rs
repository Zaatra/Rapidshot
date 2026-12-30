//! H.264 and HEVC on an Intel GPU, in place, through oneVPL (Quick Sync).
//!
//! The NV12 texture [`Converter12`](crate::converter12::Converter12) writes is
//! copied, on the GPU, into a surface the encoder allocated, and encoded there.
//! Nothing is read back but the packet. Measured on an Intel UHD at 2560x1600,
//! screen to packet: 20.0 ms, against 25.9 for the best path through system
//! memory (`benchmarks/encode-in-place-hybrid-2026-12-29.md`).
//!
//! What that measurement settled, and this does:
//!
//! - **One frame at a time.** With `AsyncDepth` 2 the driver holds a frame back,
//!   and converting the next picture meanwhile lets it age.
//! - **The fixed-function engine** (`LowPower`), which the driver does not choose
//!   by itself: HEVC in 3.4 ms instead of 9.6.
//! - **No constant bitrate**, which this driver reaches by padding with zeros.
//! - **A D3D11 device of its own**, on the texture's adapter. The capture device
//!   has one immediate context, which belongs to whoever is capturing; the
//!   encoder uses its device from threads of its own.
use std::ffi::c_void;
use std::mem::{forget, replace, size_of, take, zeroed, ManuallyDrop};
use std::ptr::null_mut;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::*;

use crate::encoder::{d3d, Codec, Error, Packet, Picture, Res, Settings};

pub mod sys;
use sys::*;

/// How long the GPU may take for one frame before it counts as hung. Windows
/// resets a hung GPU after 2 s by itself.
const HUNG: Duration = Duration::from_secs(10);
/// I, reference, IDR.
const KEYFRAME: u16 = 0x1 | 0x40 | 0x80;

/// The oneVPL objects, closed in the order they need.
struct Session {
    vpl: Vpl,
    loader: Handle,
    session: Handle,
    initialised: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            if self.initialised {
                (self.vpl.close_encoder)(self.session);
            }
            if !self.session.is_null() {
                (self.vpl.close_session)(self.session);
            }
            if !self.loader.is_null() {
                (self.vpl.unload)(self.loader);
            }
        }
    }
}

/// The parameters with the extension buffers they point to.
struct Parameters {
    video: VideoParam,
    signal: VideoSignalInfo,
}

pub struct Encoder {
    // Closed first, by `drop`: it writes to `buffer` and reads the textures.
    session: ManuallyDrop<Session>,
    stream: Box<Bitstream>,
    buffer: Vec<u8>,
    parameters: Parameters,
    /// The converter's output, as this device sees it.
    input: ID3D11Texture2D,
    context: ID3D11DeviceContext,
    device: ID3D11Device,
    width: u32,
    height: u32,
    /// The GPU may still be writing to `buffer`, after a wait that gave up.
    stuck: bool,
    settings: Settings,
}

// SAFETY: oneVPL sessions and D3D11 devices may be used from any thread, and the
// context is on a device that is protected for it and that nothing else uses.
// The pointers in `stream` and `parameters` are to memory the encoder owns. Not
// `Sync`: one call at a time.
unsafe impl Send for Encoder {}

impl Drop for Encoder {
    fn drop(&mut self) {
        if self.stuck {
            // Closing would wait for the frame, forever. Leave it all to it.
            forget(take(&mut self.buffer));
            // SAFETY: numbers and null pointers.
            forget(replace(&mut self.stream, Box::new(unsafe { zeroed() })));
        } else {
            // SAFETY: once, here.
            unsafe { ManuallyDrop::drop(&mut self.session) };
        }
    }
}

impl Encoder {
    pub(crate) fn new(picture: &Picture, settings: Settings) -> Res<Self> {
        let (width, height) = (picture.width, picture.height);
        // From Intel's driver (media-driver, `m_hevcVDEncMinWidth`). oneVPL takes
        // smaller ones, and then the first frame never comes out: seen at 2x2.
        let smallest = match settings.codec {
            Codec::H264 => 32,
            Codec::Hevc => 128,
        };
        if width.min(height) < smallest {
            return Err(Error::Unsupported(format!(
                "{width}x{height} is too small: {} needs {smallest}x{smallest}",
                settings.codec
            )));
        }
        if width > u16::MAX as u32 - 15 || height > u16::MAX as u32 - 15 {
            return Err(Error::Unsupported(format!("{width}x{height} is too large")));
        }
        let device = picture.new_device()?;
        let input = picture.open_on(&device)?;
        let context = d3d("GetImmediateContext", unsafe {
            device.GetImmediateContext()
        })?;

        let mut session = open_session(adapter_number(&picture.adapter)?)?;
        vpl("SetHandle", unsafe {
            (session.vpl.set_handle)(session.session, 3, device.as_raw())
        })?;
        let parameters = initialise(&mut session, width, height, settings)?;
        let mut encoder = Self {
            session: ManuallyDrop::new(session),
            stream: Box::new(unsafe { zeroed() }),
            buffer: Vec::new(),
            parameters,
            input,
            context,
            device,
            width,
            height,
            stuck: false,
            settings,
        };
        encoder.make_room()?;
        Ok(encoder)
    }

    pub fn encode(&mut self, keyframe: bool) -> Res<Packet> {
        if self.stuck {
            return Err(Error::Lost("the encoder hung before".into()));
        }
        self.try_encode(keyframe).map_err(|e| e.on(&self.device))
    }

    fn try_encode(&mut self, keyframe: bool) -> Res<Packet> {
        let (api, session) = (self.session.vpl, self.session.session);
        let mut surface: *mut Surface = null_mut();
        vpl("GetSurfaceForEncode", unsafe {
            (api.surface_for_encode)(session, &mut surface)
        })?;
        let filled = self.fill(surface);
        let submitted = filled.and_then(|()| self.submit(surface, keyframe));
        // Ours is one reference; the encoder has another for as long as it reads.
        unsafe { ((*(*surface).interface).release)(surface) };
        let sync = submitted?;

        let started = Instant::now();
        loop {
            match unsafe { (api.sync)(session, sync, 1000) } {
                0 => break,
                WRN_IN_EXECUTION if started.elapsed() < HUNG => {}
                WRN_IN_EXECUTION => {
                    self.stuck = true;
                    return Err(Error::Lost(format!("no packet within {HUNG:?}")));
                }
                status => {
                    // The driver noticed by itself; it still never lets go.
                    self.stuck = status == ERR_GPU_HANG;
                    vpl("SyncOperation", status)?;
                    return Err(Error::Failed(format!("SyncOperation: status {status}")));
                }
            }
        }
        let stream = &self.stream;
        let from = stream.data_offset as usize;
        Ok(Packet {
            bytes: self.buffer[from..from + stream.data_length as usize].to_vec(),
            keyframe: stream.frame_type & 0x80 != 0,
        })
    }

    /// Copy the picture into the encoder's surface.
    fn fill(&self, surface: *mut Surface) -> Res<()> {
        let (mut native, mut kind): (Handle, u32) = (null_mut(), 0);
        vpl("GetNativeHandle", unsafe {
            ((*(*surface).interface).native_handle)(surface, &mut native, &mut kind)
        })?;
        const D3D11_TEXTURE: u32 = 5;
        let target = unsafe { ID3D11Texture2D::from_raw_borrowed(&native) }
            .filter(|_| kind == D3D11_TEXTURE)
            .ok_or_else(|| {
                Error::Unsupported(format!("the encoder's surface is of kind {kind}"))
            })?;
        unsafe {
            self.context
                .CopySubresourceRegion(target, 0, 0, 0, 0, &self.input, 0, None);
            self.context.Flush();
        }
        Ok(())
    }

    fn submit(&mut self, surface: *mut Surface, keyframe: bool) -> Res<Handle> {
        let (api, session) = (self.session.vpl, self.session.session);
        // SAFETY: numbers and null pointers.
        let mut control: EncodeCtrl = unsafe { zeroed() };
        control.frame_type = KEYFRAME;
        let control = if keyframe {
            &mut control
        } else {
            null_mut() as *mut _
        };
        self.stream.data_offset = 0;
        self.stream.data_length = 0;
        self.stream.frame_type = 0;
        let started = Instant::now();
        loop {
            let mut sync: Handle = null_mut();
            let status =
                unsafe { (api.encode)(session, control, surface, &mut *self.stream, &mut sync) };
            if status == WRN_DEVICE_BUSY && started.elapsed() < HUNG {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            vpl("EncodeFrameAsync", status)?;
            if sync.is_null() {
                return Err(Error::Failed(format!(
                    "EncodeFrameAsync: status {status} and no packet to come"
                )));
            }
            return Ok(sync);
        }
    }

    /// Change the bitrate from the next frame on. Returns whether that takes a
    /// new sequence, which starts with a keyframe.
    pub fn set_bitrate(&mut self, bitrate: u32) -> Res<bool> {
        if self.stuck {
            return Err(Error::Lost("the encoder hung before".into()));
        }
        let before = self.parameters.video;
        let settings = Settings {
            bitrate,
            ..self.settings
        };
        set_rate(&mut self.parameters.video, told(settings).1);
        let mut result = Ok(());
        for (option, new_sequence) in [(OFF, false), (ON, true)] {
            result = self.reset(option);
            if result.is_ok() {
                self.make_room()?;
                return Ok(new_sequence);
            }
        }
        self.parameters.video = before;
        if let Err(Error::Failed(_)) = result {
            // More than its buffer was made for. A new encoder in the same session.
            unsafe { (self.session.vpl.close_encoder)(self.session.session) };
            self.session.initialised = false;
            result = initialise(&mut self.session, self.width, self.height, settings).and_then(
                |parameters| {
                    self.parameters = parameters;
                    self.make_room()
                },
            );
        }
        result.map(|()| true).map_err(|e| e.on(&self.device))
    }

    fn reset(&mut self, start_new_sequence: u16) -> Res<()> {
        let mut option = ResetOption {
            header: ExtBuffer {
                id: fourcc(b"ENRO"),
                size: size_of::<ResetOption>() as u32,
            },
            start_new_sequence,
            reserved: [0; 11],
        };
        let mut signal = self.parameters.signal;
        let mut promise = no_buffer_promise();
        let mut buffers = [
            address(&mut option),
            address(&mut signal),
            address(&mut promise),
        ];
        let mut video = self.parameters.video;
        video.ext_param = buffers.as_mut_ptr().cast();
        video.num_ext_param = buffers.len() as u16;
        vpl("Reset", unsafe {
            (self.session.vpl.reset)(self.session.session, &mut video)
        })
        .map(|_| ())
    }

    /// A buffer for the largest packet the encoder says it can make.
    fn make_room(&mut self) -> Res<()> {
        let mut now: VideoParam = unsafe { zeroed() };
        vpl("GetVideoParam", unsafe {
            (self.session.vpl.get_param)(self.session.session, &mut now)
        })?;
        let largest =
            now.mfx.buffer_size_kb as usize * now.mfx.brc_multiplier.max(1) as usize * 1000;
        // No coded picture is larger than the picture itself.
        let raw = self.width as usize * self.height as usize * 3 / 2;
        let bytes = largest.max(raw).max(1 << 20);
        if bytes > self.buffer.len() {
            self.buffer = vec![0; bytes];
        }
        self.stream.data = self.buffer.as_mut_ptr();
        self.stream.max_length = self.buffer.len() as u32;
        Ok(())
    }

    /// Whether the fixed-function engine is in use.
    pub fn low_power(&self) -> bool {
        self.parameters.video.mfx.low_power == ON
    }
}

/// No promise in the stream about a decoder's buffer (HRD). With one, a new
/// bitrate takes a new sequence for H.264, and HEVC refuses it with status -14:
/// measured, and nothing else about the call made a difference.
fn no_buffer_promise() -> CodingOption {
    // SAFETY: plain numbers.
    let mut option: CodingOption = unsafe { zeroed() };
    option.header = ExtBuffer {
        id: fourcc(b"CDOP"),
        size: size_of::<CodingOption>() as u32,
    };
    option.nal_hrd_conformance = OFF;
    option.vui_nal_hrd_parameters = OFF;
    option
}

fn address<T>(of: &mut T) -> *mut c_void {
    (of as *mut T).cast()
}

/// Errors are negative, warnings positive.
fn vpl(what: &str, status: Status) -> Res<Status> {
    match status {
        ERR_DEVICE_LOST | ERR_DEVICE_FAILED | ERR_GPU_HANG => {
            Err(Error::Lost(format!("{what}: oneVPL status {status}")))
        }
        ERR_MORE_DATA => Err(Error::Failed(format!(
            "{what}: the encoder is holding frames back"
        ))),
        s if s < 0 => Err(Error::Failed(format!("{what}: oneVPL status {status}"))),
        _ => Ok(status),
    }
}

/// oneVPL picks a GPU by its number in DXGI's list.
fn adapter_number(adapter: &IDXGIAdapter) -> Res<u32> {
    let wanted = d3d("GetDesc", unsafe { adapter.GetDesc() })?.AdapterLuid;
    let factory: IDXGIFactory1 = d3d("CreateDXGIFactory1", unsafe { CreateDXGIFactory1() })?;
    let mut index = 0;
    loop {
        let other = d3d("the adapter is not listed", unsafe {
            factory.EnumAdapters1(index)
        })?;
        let luid = d3d("GetDesc1", unsafe { other.GetDesc1() })?.AdapterLuid;
        if (luid.LowPart, luid.HighPart) == (wanted.LowPart, wanted.HighPart) {
            return Ok(index);
        }
        index += 1;
    }
}

/// A hardware session through D3D11, on the adapter with that number.
fn open_session(adapter_index: u32) -> Res<Session> {
    let vpl = Vpl::load().map_err(|e| {
        Error::Unsupported(format!(
            "{e}. It comes with Intel's graphics driver; update that"
        ))
    })?;
    let mut opened = Session {
        vpl,
        loader: unsafe { (vpl.load_dispatcher)() },
        session: null_mut(),
        initialised: false,
    };
    const U32: u32 = 5;
    for (name, value) in [
        (c"mfxImplDescription.Impl", 2),                 // hardware
        (c"mfxImplDescription.AccelerationMode", 0x300), // D3D11
        // The surfaces the encoder allocates itself came with 2.0.
        (c"mfxImplDescription.ApiVersion.Version", 2 << 16),
        (c"DXGIAdapterIndex", adapter_index),
    ] {
        let config = unsafe { (vpl.create_config)(opened.loader) };
        let value = Variant {
            version: 0x101,
            kind: U32,
            value: value as u64,
        };
        let status = unsafe { (vpl.set_filter)(config, name.as_ptr().cast(), value) };
        if status < 0 {
            return Err(Error::Unsupported(format!(
                "oneVPL does not know {name:?} (status {status})"
            )));
        }
    }
    let status = unsafe { (vpl.create_session)(opened.loader, 0, &mut opened.session) };
    if status < 0 || opened.session.is_null() {
        return Err(Error::Unsupported(format!(
            "this Intel GPU or its driver has no oneVPL 2 encoder (status {status}); 11th \
             generation Core processors and later have one"
        )));
    }
    Ok(opened)
}

/// Set up the encoder with the fastest engine that takes these settings.
fn initialise(session: &mut Session, width: u32, height: u32, s: Settings) -> Res<Parameters> {
    // SAFETY: plain numbers and null pointers, which zero is valid for.
    let mut video: VideoParam = unsafe { zeroed() };
    video.async_depth = 1;
    video.io_pattern = 1; // input in video memory
    let mfx = &mut video.mfx;
    (mfx.codec_id, mfx.codec_profile) = match s.codec {
        Codec::H264 => (fourcc(b"AVC "), 77),
        Codec::Hevc => (fourcc(b"HEVC"), 1),
    };
    mfx.target_usage = 7; // best speed

    // Keyframes come when they are asked for. At this number one more does, and
    // `idr_interval` makes it one a decoder can start at, for HEVC as well.
    mfx.gop_pic_size = u16::MAX;
    mfx.gop_ref_dist = 1; // no B-frames
    mfx.idr_interval = if s.codec == Codec::Hevc { 1 } else { 0 };
    // Variable, with the maximum at the target. Constant bitrate fills every
    // packet up with zeros: 16.7 KB a frame for a blinking cursor at 8 Mbit/s and
    // 60 fps, against 0.2 KB, and the same rate for a picture that needs it.
    mfx.rate_control = 2;
    let info = &mut mfx.frame_info;
    info.fourcc = fourcc(b"NV12");
    info.chroma_format = 1;
    info.pic_struct = 1;
    info.width = width.next_multiple_of(16) as u16;
    info.height = height.next_multiple_of(16) as u16;
    info.crop_w = width as u16;
    info.crop_h = height as u16;
    let (fps_milli, bitrate) = told(s);
    info.frame_rate_n = fps_milli;
    info.frame_rate_d = 1000;
    set_rate(&mut video, bitrate);

    let given = VideoSignalInfo {
        header: ExtBuffer {
            id: fourcc(b"VSIN"),
            size: size_of::<VideoSignalInfo>() as u32,
        },
        video_format: 5, // unspecified
        full_range: s.full_range as u16,
        described: 1,
        primaries: 1,
        transfer: 1,
        matrix: s.matrix_code(),
    };

    let (api, handle) = (session.vpl, session.session);
    let mut refused = 0;
    for low_power in [ON, OFF] {
        video.mfx.low_power = low_power;
        let mut accepted = video;
        let mut signal = given; // the encoder may write to it
        let mut promise = no_buffer_promise();
        let mut buffers = [address(&mut signal), address(&mut promise)];
        for v in [&mut video, &mut accepted] {
            v.ext_param = buffers.as_mut_ptr().cast();
            v.num_ext_param = buffers.len() as u16;
        }
        refused = unsafe { (api.query)(handle, &mut video, &mut accepted) };
        if refused < 0 || refused == WRN_PARTIAL_ACCELERATION || accepted.mfx.low_power != low_power
        {
            continue;
        }
        let status = unsafe { (api.init)(handle, &mut accepted) };
        if status < 0 || status == WRN_PARTIAL_ACCELERATION {
            refused = status;
            unsafe { (api.close_encoder)(handle) };
            continue;
        }
        session.initialised = true;
        accepted.ext_param = null_mut();
        accepted.num_ext_param = 0;
        // What it chose by itself. Left at 0, it would choose again with every new
        // bitrate, and another level or buffer takes a new sequence.
        let mut chosen: VideoParam = unsafe { zeroed() };
        vpl("GetVideoParam", unsafe {
            (api.get_param)(handle, &mut chosen)
        })?;
        accepted.mfx.codec_level = chosen.mfx.codec_level;
        accepted.mfx.brc_multiplier = chosen.mfx.brc_multiplier;
        accepted.mfx.buffer_size_kb = chosen.mfx.buffer_size_kb;
        accepted.mfx.initial_delay_kb = chosen.mfx.initial_delay_kb;
        return Ok(Parameters {
            video: accepted,
            signal: given,
        });
    }
    Err(Error::Unsupported(format!(
        "this Intel GPU does not encode {} at {width}x{height}, {} frames and {} bits a second \
         (status {refused})",
        s.codec,
        s.fps_milli as f64 / 1000.0,
        s.bitrate,
    )))
}

/// The frame and bit rate to give the driver. Its H.264 encoder refuses more than 172
/// frames a second, the standard's own limit for all but its highest levels, at any
/// size. What counts is the share of one frame, and that stays.
fn told(s: Settings) -> (u32, u32) {
    const MOST: u32 = 172_000;
    if s.codec != Codec::H264 || s.fps_milli <= MOST {
        return (s.fps_milli, s.bitrate);
    }
    let bitrate = s.bitrate as u64 * MOST as u64 / s.fps_milli as u64;
    (MOST, bitrate as u32)
}

/// The rates and buffer sizes are 16-bit numbers in units of `brc_multiplier`. A new
/// bitrate takes no keyframe as long as the buffer stays what it was, to the last
/// kilobyte, so the unit is kept: other units round.
fn set_rate(video: &mut VideoParam, bitrate: u32) {
    const FIRST: u32 = 4; // up to 262 Mbit/s; H.264 makes it the smallest that does
    let mfx = &mut video.mfx;
    let before = match mfx.brc_multiplier {
        0 => FIRST,
        unit => unit as u32,
    };
    let kbps = (bitrate / 1000).max(1);
    let unit = before.max(kbps.div_ceil(u16::MAX as u32));
    mfx.brc_multiplier = unit as u16;
    mfx.target_kbps = (kbps / unit).max(1) as u16;
    mfx.max_kbps = mfx.target_kbps;
    for size in [&mut mfx.buffer_size_kb, &mut mfx.initial_delay_kb] {
        *size = (*size as u32 * before / unit) as u16;
    }
}
