//! H.264, HEVC and AV1 on an Intel GPU, in place, through oneVPL (Quick Sync).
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
//! - **No constant bitrate**, which this driver reaches by padding with zeros. But for
//!   AV1: only then does it keep to its bitrate, and follow a new one at once instead of
//!   in 2 to 3 seconds. There the zeros are cut off again ([`crate::obu`]).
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

use crate::encoder::{
    d3d, Codec, Coded, Engine, Error, Facts, Picture, Preset, Rate, Res, Settings,
};
use crate::obu;

pub mod sys;
use sys::*;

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
    /// The finest quantiser, where one was asked for and the driver took it.
    limits: Option<CodingOption2>,
}

pub(crate) struct Encoder {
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
    /// The frame being encoded: the GPU may still be writing to `buffer`.
    pending: Option<Handle>,
    settings: Settings,
    rate: Rate,
}

// SAFETY: oneVPL sessions and D3D11 devices may be used from any thread, and the
// context is on a device that is protected for it and that nothing else uses.
// The pointers in `stream` and `parameters` are to memory the encoder owns. Not
// `Sync`: one call at a time.
unsafe impl Send for Encoder {}

impl Drop for Encoder {
    fn drop(&mut self) {
        if self.pending.is_some() {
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
    pub(crate) fn new(picture: &Picture, settings: Settings, low_power: bool) -> Res<Self> {
        let (width, height) = (picture.width, picture.height);
        // From Intel's driver (media-driver, `m_hevcVDEncMinWidth`). oneVPL takes
        // smaller ones, and then the first frame never comes out: seen at 2x2.
        let (least_width, least_height) = match settings.codec {
            Codec::H264 => (32, 32),
            Codec::Hevc => (128, 128),
            Codec::Av1 => (114, 82), // 128x96 in whole blocks; tried on a Core Ultra 5 235
        };
        if width < least_width || height < least_height {
            return Err(Error::Unsupported(format!(
                "{width}x{height} is too small: {} needs {least_width}x{least_height}",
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
        let parameters = initialise(&mut session, width, height, settings, low_power)?;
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
            pending: None,
            settings,
            rate: settings.rate,
        };
        encoder.make_room()?;
        Ok(encoder)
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

    /// `None` if the encoder had no room for it in that time.
    fn start(
        &mut self,
        surface: *mut Surface,
        keyframe: bool,
        limit: Duration,
    ) -> Res<Option<Handle>> {
        let (api, session) = (self.session.vpl, self.session.session);
        // SAFETY: numbers and null pointers.
        let mut control: EncodeCtrl = unsafe { zeroed() };
        if keyframe {
            control.frame_type = KEYFRAME;
        }
        if let Rate::Quantiser(quantiser) = self.rate {
            control.qp = quantiser as u16;
        }
        let control = if keyframe || control.qp != 0 {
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
            if status == WRN_DEVICE_BUSY {
                if started.elapsed() >= limit {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            vpl("EncodeFrameAsync", status)?;
            if sync.is_null() {
                return Err(Error::Failed(format!(
                    "EncodeFrameAsync: status {status} and no packet to come"
                )));
            }
            return Ok(Some(sync));
        }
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
        let mut limits = self.parameters.limits;
        let mut buffers = vec![
            address(&mut option),
            address(&mut signal),
            address(&mut promise),
        ];
        buffers.extend(limits.as_mut().map(address));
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
        let now = self.now()?;
        let largest =
            now.mfx.buffer_size_kb as usize * now.mfx.brc_multiplier.max(1) as usize * 1000;
        // No coded picture is larger than this: a block takes at most 400 bytes (H.264,
        // A.3.1), and is 384 as it is. Matters with a fine quantiser.
        let raw = self.width as usize * self.height as usize * 3 / 2;
        // AV1 has no such limit: noise at quantiser 1 took 1.13 times the picture.
        let spare = match self.settings.codec {
            Codec::Av1 => raw / 2,
            _ => raw / 16,
        };
        let bytes = largest.max(raw + spare).max(1 << 20);
        if bytes > self.buffer.len() {
            self.buffer = vec![0; bytes];
        }
        self.stream.data = self.buffer.as_mut_ptr();
        self.stream.max_length = self.buffer.len() as u32;
        Ok(())
    }

    /// What the driver works with now.
    fn now(&self) -> Res<VideoParam> {
        let mut now: VideoParam = unsafe { zeroed() };
        vpl("GetVideoParam", unsafe {
            (self.session.vpl.get_param)(self.session.session, &mut now)
        })?;
        Ok(now)
    }
}

impl Engine for Encoder {
    fn name(&self) -> &'static str {
        if self.parameters.video.mfx.low_power == ON {
            "oneVPL, low power"
        } else {
            "oneVPL"
        }
    }

    fn submit(&mut self, keyframe: bool, limit: Duration) -> Res<bool> {
        let (api, session) = (self.session.vpl, self.session.session);
        let mut surface: *mut Surface = null_mut();
        vpl("GetSurfaceForEncode", unsafe {
            (api.surface_for_encode)(session, &mut surface)
        })
        .map_err(|e| e.on(&self.device))?;
        let started = self
            .fill(surface)
            .and_then(|()| self.start(surface, keyframe, limit));
        // Ours is one reference; the encoder has another for as long as it reads.
        unsafe { ((*(*surface).interface).release)(surface) };
        self.pending = started.map_err(|e| e.on(&self.device))?;
        Ok(self.pending.is_some())
    }

    fn wait(&mut self, limit: Duration) -> Res<Option<Coded>> {
        let Some(sync) = self.pending else {
            return Err(Error::Failed("no frame is being encoded".into()));
        };
        let (api, session) = (self.session.vpl, self.session.session);
        let until = Instant::now() + limit;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            // Whole milliseconds, and never one too few.
            let ms = left.as_micros().div_ceil(1000).min(1000) as u32;
            match unsafe { (api.sync)(session, sync, ms) } {
                0 => break,
                WRN_IN_EXECUTION if left.is_zero() => return Ok(None),
                WRN_IN_EXECUTION => {}
                status => {
                    // The driver noticed a hang by itself; it still never lets go.
                    if status != ERR_GPU_HANG {
                        self.pending = None;
                    }
                    let error = vpl("SyncOperation", status).err().unwrap_or_else(|| {
                        Error::Failed(format!("SyncOperation: status {status}"))
                    });
                    return Err(error.on(&self.device));
                }
            }
        }
        self.pending = None;
        let stream = &self.stream;
        let from = stream.data_offset as usize;
        let packet = &self.buffer[from..from + stream.data_length as usize];
        let cut = match self.settings.codec {
            Codec::Av1 => obu::without_padding(packet),
            _ => None,
        };
        Ok(Some((
            cut.unwrap_or_else(|| packet.to_vec()),
            stream.frame_type & 0x80 != 0,
        )))
    }

    fn set_rate(&mut self, rate: Rate) -> Res<bool> {
        self.rate = rate;
        if let Rate::Quantiser(_) = rate {
            return Ok(false); // it goes in with each frame
        }
        let before = self.parameters.video;
        let settings = Settings {
            rate,
            ..self.settings
        };
        set_rate(&mut self.parameters.video, told(settings).1);
        let mut result = Ok(());
        for (option, new_sequence) in [(OFF, false), (ON, true)] {
            if new_sequence {
                // Then the buffer can change too, to its length at this bitrate.
                set_buffer(&mut self.parameters.video, settings);
            }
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
            let low_power = before.mfx.low_power == ON;
            let (width, height) = (self.width, self.height);
            let mut opened = initialise(&mut self.session, width, height, settings, low_power);
            if opened.is_err() {
                // The other engine may have room for it.
                opened = initialise(&mut self.session, width, height, settings, !low_power);
            }
            result = opened.and_then(|parameters| {
                self.parameters = parameters;
                self.make_room()
            });
        }
        result.map(|()| true).map_err(|e| e.on(&self.device))
    }

    fn settings(&self) -> Facts {
        let Ok(now) = self.now() else {
            return Vec::new();
        };
        let mfx = &now.mfx;
        let unit = mfx.brc_multiplier.max(1) as u64;
        let thousands = |n: u16| (n as u64 * unit * 1000).to_string();
        let control = match mfx.rate_control {
            1 => "constant".into(),
            2 => "variable".into(),
            3 => "constant quantiser".into(),
            other => format!("method {other}"),
        };
        let mut facts = vec![("rate control", control)];
        facts.extend(match self.rate {
            Rate::Bitrate(_) => vec![
                ("bitrate", thousands(mfx.target_kbps)),
                ("highest bitrate", thousands(mfx.max_kbps)),
                ("buffer in bytes", thousands(mfx.buffer_size_kb)),
            ],
            Rate::Quantiser(quantiser) => vec![("quantiser", quantiser.to_string())],
        });
        if let Some(limits) = self.parameters.limits {
            facts.push(("finest quantiser", limits.qp[0].to_string()));
        }
        facts.extend([
            ("target usage", mfx.target_usage.to_string()),
            ("reference frames", mfx.num_ref_frame.to_string()),
        ]);
        facts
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

/// Set up the encoder, on the fixed-function engine or on the other one.
fn initialise(
    session: &mut Session,
    width: u32,
    height: u32,
    s: Settings,
    low_power: bool,
) -> Res<Parameters> {
    let finest = s.finest.filter(|_| matches!(s.rate, Rate::Bitrate(_)));
    match with_finest(session, width, height, s, low_power, finest) {
        // A driver without that limit still encodes.
        Err(_) if finest.is_some() => with_finest(session, width, height, s, low_power, None),
        done => done,
    }
}

fn with_finest(
    session: &mut Session,
    width: u32,
    height: u32,
    s: Settings,
    low_power: bool,
    finest: Option<u8>,
) -> Res<Parameters> {
    // SAFETY: plain numbers and null pointers, which zero is valid for.
    let mut video: VideoParam = unsafe { zeroed() };
    video.async_depth = 1;
    video.io_pattern = 1; // input in video memory
    let by_quantiser = matches!(s.rate, Rate::Quantiser(_));
    let mfx = &mut video.mfx;
    (mfx.codec_id, mfx.codec_profile) = match s.codec {
        // High, against Main, is 0.3 dB on a moving picture at the same rate.
        Codec::H264 if by_quantiser => (fourcc(b"AVC "), 100),
        Codec::H264 => (fourcc(b"AVC "), 77),
        Codec::Hevc => (fourcc(b"HEVC"), 1),
        Codec::Av1 => (fourcc(b"AV1 "), 1),
    };
    mfx.target_usage = match s.preset {
        Preset::Fast => 7,
        Preset::Balanced => 4,
        Preset::Quality => 1,
    };

    // Keyframes come when they are asked for. At this number one more does, and
    // `idr_interval` makes it one a decoder can start at, for HEVC as well.
    mfx.gop_pic_size = u16::MAX;
    mfx.gop_ref_dist = 1; // no B-frames
    mfx.idr_interval = if s.codec == Codec::Hevc { 1 } else { 0 };
    let info = &mut mfx.frame_info;
    info.fourcc = fourcc(b"NV12");
    info.chroma_format = 1;
    info.pic_struct = 1;
    info.width = width.next_multiple_of(16) as u16;
    info.height = height.next_multiple_of(16) as u16;
    info.crop_w = width as u16;
    info.crop_h = height as u16;
    let (fps_milli, rate) = told(s);
    info.frame_rate_n = fps_milli;
    info.frame_rate_d = 1000;
    set_rate(&mut video, rate);
    set_buffer(&mut video, s);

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
    let wanted = if low_power { ON } else { OFF };
    video.mfx.low_power = wanted;
    let mut accepted = video;
    let mut signal = given; // the encoder may write to it
    let mut promise = no_buffer_promise();
    let mut limits = finest.map(|finest| CodingOption2 {
        header: ExtBuffer {
            id: fourcc(b"CDO2"),
            size: size_of::<CodingOption2>() as u32,
        },
        before: [0; 20],
        qp: [finest, 0, finest, 0, finest, 0],
        after: [0; 7],
    });
    let mut buffers = vec![address(&mut signal), address(&mut promise)];
    buffers.extend(limits.as_mut().map(address));
    for v in [&mut video, &mut accepted] {
        v.ext_param = buffers.as_mut_ptr().cast();
        v.num_ext_param = buffers.len() as u16;
    }
    let refused = |status| {
        Error::Unsupported(format!(
            "this Intel GPU does not encode {} at {width}x{height}, {} frames a second and {} \
             (status {status})",
            s.codec,
            s.fps_milli as f64 / 1000.0,
            s.rate,
        ))
    };
    let status = unsafe { (api.query)(handle, &mut video, &mut accepted) };
    if status < 0 || status == WRN_PARTIAL_ACCELERATION || accepted.mfx.low_power != wanted {
        return Err(refused(status));
    }
    let status = unsafe { (api.init)(handle, &mut accepted) };
    if status < 0 || status == WRN_PARTIAL_ACCELERATION {
        unsafe { (api.close_encoder)(handle) };
        return Err(refused(status));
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
    Ok(Parameters {
        video: accepted,
        signal: given,
        limits,
    })
}

/// The frame and bit rate to give the driver. Its H.264 encoder refuses more than 172
/// frames a second, the standard's own limit for all but its highest levels, at any
/// size. What counts is the share of one frame, and that stays.
pub(crate) fn told(s: Settings) -> (u32, Rate) {
    const MOST: u32 = 172_000;
    if s.codec != Codec::H264 || s.fps_milli <= MOST {
        return (s.fps_milli, s.rate);
    }
    let rate = match s.rate {
        Rate::Bitrate(bitrate) => {
            Rate::Bitrate((bitrate as u64 * MOST as u64 / s.fps_milli as u64) as u32)
        }
        quantiser => quantiser,
    };
    (MOST, rate)
}

/// Its length, if one was asked for. In bytes it is that of the real bitrate, also where
/// `told` gives the driver another one: it holds as many frames then.
fn set_buffer(video: &mut VideoParam, s: Settings) {
    let Rate::Bitrate(bitrate) = s.rate else {
        return;
    };
    if let Some(bits) = s.buffer_bits(bitrate) {
        let mfx = &mut video.mfx;
        let size = bits.div_ceil(8000 * mfx.brc_multiplier as u64);
        mfx.buffer_size_kb = size.clamp(1, u16::MAX as u64) as u16;
        mfx.initial_delay_kb = (mfx.buffer_size_kb / 2).max(1);
    }
}

/// The rates and buffer sizes are 16-bit numbers in units of `brc_multiplier`. A new
/// bitrate takes no keyframe as long as the buffer stays what it was, to the last
/// kilobyte, so the unit is kept: other units round.
fn set_rate(video: &mut VideoParam, rate: Rate) {
    const FIRST: u32 = 4; // up to 262 Mbit/s; H.264 makes it the smallest that does
    let mfx = &mut video.mfx;
    let bitrate = match rate {
        Rate::Bitrate(bitrate) => bitrate,
        Rate::Quantiser(quantiser) => {
            mfx.rate_control = 3;
            // Quantisers then, for keyframes, the others, and B-frames.
            mfx.initial_delay_kb = quantiser as u16;
            mfx.target_kbps = quantiser as u16;
            mfx.max_kbps = quantiser as u16;
            return;
        }
    };
    // Variable, with the maximum at the target. Constant bitrate fills every
    // packet up with zeros: 16.7 KB a frame for a blinking cursor at 8 Mbit/s and
    // 60 fps, against 0.2 KB, and the same rate for a picture that needs it. AV1 keeps to
    // its bitrate only this way, and its zeros can be cut off.
    mfx.rate_control = if mfx.codec_id == fourcc(b"AV1 ") {
        1
    } else {
        2
    };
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
