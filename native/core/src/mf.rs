//! H.264 and HEVC through Media Foundation: the encoder a GPU's driver gives to Windows,
//! or Microsoft's own H.264 encoder on the CPU. For PCs where the GPU maker's own
//! interface is missing: Intel GPUs before the 11th generation Core, and AMD's.
//!
//! What measuring settled (`benchmarks/mf-tuning-intel-only-2026-12-30.md` and
//! `av1-and-software-encoder-intel-only-2026-12-30.md`), and this does:
//!
//! - **A 1 ms Windows timer** while a hardware encoder is open: Intel's waits on the
//!   Windows clock, 14.9 ms a frame without it and 3.6 with. See [`Timer`].
//! - **A limited bitrate, not a constant one.** Intel's says yes to a new constant bitrate
//!   and keeps the old one. Microsoft's sends far more than a constant one, then freezes
//!   the picture for seconds. The price: at a high bitrate Intel's stops at a quality
//!   below the limit.
//! - **Microsoft's is opened again for a new bitrate**, so the next picture is a keyframe:
//!   it takes one while it runs, and goes on much as before.
//! - **The colours are written into the stream here** ([`crate::sps`]): neither does it.
//! - **A device of its own**, as the other encoders have.
//! - **A trial at the start.** Encoders differ in what they accept and in what they then
//!   do. One that holds a picture back until the next goes in, or gives no keyframe when
//!   asked, is not used.
//!
//! All of it runs on the encoder's own thread ([`Threaded`](crate::encoder::Threaded)):
//! Media Foundation needs a multithreaded COM apartment, which a caller's thread may not
//! be, and waits for its events without a limit.
//!
//! `mfplat.dll` is loaded when it is needed. Editions of Windows without media features
//! do not have it, and nothing else here should fail to load there.
use std::ffi::c_void;
use std::mem::{size_of, ManuallyDrop};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::core::{s, w, IUnknown, Interface, GUID, HRESULT, PWSTR};
use windows::Win32::Foundation::{VARIANT_FALSE, VARIANT_TRUE};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
    COINIT_MULTITHREADED,
};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
};
use windows::Win32::System::Threading::*;
use windows::Win32::System::Variant::{VARIANT, VT_BOOL, VT_UI4, VT_UI8};

use crate::converter12::Matrix;
use crate::encoder::{
    d3d, Blocking, Codec, Coded, Error, Facts, Picture, Preset, Rate, Res, Settings,
};
use crate::sps::{label, Colours};
use crate::vpl::told;

/// How long the first pictures may take. Generous: the driver builds its programs then.
const TRIAL: Duration = Duration::from_secs(2);

/// With less, Microsoft's encoder sends more than it was asked to, not less: 15.9 Mbit/s
/// of scrolling text for 1, against 1.6.
const SOFTWARE_BUFFER: u32 = 4_000_000;

/// Below it, Microsoft's encoder writes pictures that decode to something else.
const SOFTWARE_FINEST: u8 = 12;

macro_rules! entry_points {
    ($($field:ident: $symbol:literal, fn($($arg:ty),*);)*) => {
        /// The functions of `mfplat.dll`.
        #[derive(Clone, Copy)]
        struct Api { $($field: unsafe extern "system" fn($($arg),*) -> HRESULT,)* }

        impl Api {
            fn load() -> Result<Self, String> {
                let library = unsafe {
                    LoadLibraryExW(w!("mfplat.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
                }
                .map_err(|e| format!("this Windows has no Media Foundation (mfplat.dll): {e}"))?;
                Ok(Self { $($field: unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn() -> isize,
                        unsafe extern "system" fn($($arg),*) -> HRESULT,
                    >(GetProcAddress(library, s!($symbol))
                        .ok_or(concat!("mfplat.dll has no ", $symbol))?)
                },)* })
            }
        }
    };
}

type Out = *mut *mut c_void;

entry_points! {
    startup: "MFStartup", fn(u32, u32);
    shutdown: "MFShutdown", fn();
    attributes: "MFCreateAttributes", fn(Out, u32);
    media_type: "MFCreateMediaType", fn(Out);
    sample: "MFCreateSample", fn(Out);
    memory: "MFCreateMemoryBuffer", fn(u32, Out);
    surface: "MFCreateDXGISurfaceBuffer", fn(*const GUID, *mut c_void, u32, i32, Out);
    manager: "MFCreateDXGIDeviceManager", fn(*mut u32, Out);
    list: "MFTEnum2", fn(GUID, i32, *const MFT_REGISTER_TYPE_INFO, *const MFT_REGISTER_TYPE_INFO,
        *mut c_void, *mut *mut Option<IMFActivate>, *mut u32);
}

/// The COM object a function gives.
fn made<T: Interface>(make: impl FnOnce(Out) -> HRESULT) -> windows::core::Result<T> {
    let mut object = std::ptr::null_mut();
    make(&mut object).ok()?;
    // SAFETY: ours to release, and of the kind the function is for.
    Ok(unsafe { T::from_raw(object) })
}

/// COM and Media Foundation on this thread. Dropped after everything made with it.
struct Runtime {
    api: Api,
}

impl Runtime {
    fn start() -> Res<Self> {
        let api = Api::load().map_err(Error::Unsupported)?;
        mf("CoInitializeEx", unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok()
        })?;
        let started = unsafe { (api.startup)(MF_VERSION, MFSTARTUP_FULL) }.ok();
        if started.is_err() {
            unsafe { CoUninitialize() };
        }
        mf("MFStartup", started)?;
        Ok(Self { api })
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.shutdown)();
            CoUninitialize();
        }
    }
}

/// A 1 ms Windows timer for the whole process, for as long as one of these exists.
///
/// Windows 11 ignores the wish of a process without a visible window, unless that opts
/// out of it. The last one to go puts that back.
struct Timer;

/// How many there are, and the process's own choice before the first, if it had one.
static TIMERS: Mutex<(u32, Option<PROCESS_POWER_THROTTLING_STATE>)> = Mutex::new((0, None));

impl Timer {
    fn start() -> Self {
        let mut timers = TIMERS.lock().unwrap_or_else(|e| e.into_inner());
        if timers.0 == 0 {
            timers.1 = throttling();
            let mut wanted = timers.1.unwrap_or_default();
            wanted.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
            wanted.ControlMask |= PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
            wanted.StateMask &= !PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
            // Refused by Windows 10, which does not ignore anybody's timer either.
            throttle(&wanted);
        }
        timers.0 += 1;
        unsafe { timeBeginPeriod(1) };
        Self
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let mut timers = TIMERS.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { timeEndPeriod(1) };
        timers.0 -= 1;
        if timers.0 > 0 {
            return;
        }
        let bit = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        let before = timers.1.take().unwrap_or_default();
        // Only this bit: the program may have changed others meanwhile.
        let mut now = throttling().unwrap_or(before);
        now.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        now.ControlMask = now.ControlMask & !bit | before.ControlMask & bit;
        now.StateMask = now.StateMask & !bit | before.StateMask & bit;
        throttle(&now);
    }
}

fn throttling() -> Option<PROCESS_POWER_THROTTLING_STATE> {
    let mut state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ..Default::default()
    };
    unsafe {
        GetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw mut state).cast(),
            size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        )
    }
    .ok()
    .map(|()| state)
}

fn throttle(state: &PROCESS_POWER_THROTTLING_STATE) {
    let _ = unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (state as *const PROCESS_POWER_THROTTLING_STATE).cast(),
            size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        )
    };
}

/// What an encoder needs of a picture, to be taken to its thread.
pub(crate) struct Source {
    device: ID3D11Device,
    input: ID3D11Texture2D,
    luid: [u8; 8],
    width: u32,
    height: u32,
}

// SAFETY: a D3D11 device that is protected for use from any thread, and a texture on it.
unsafe impl Send for Source {}

impl Source {
    pub fn of(picture: &Picture) -> Res<Self> {
        let device = picture.new_device()?;
        let luid = d3d("GetDesc", unsafe { picture.adapter.GetDesc() })?.AdapterLuid;
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
        bytes[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
        Ok(Self {
            input: picture.open_on(&device)?,
            device,
            luid: bytes,
            width: picture.width,
            height: picture.height,
        })
    }
}

/// Where the encoder reads its pictures.
enum Input {
    /// Copies on the GPU. Two, since an encoder may look at the last one a little longer.
    Textures([ID3D11Texture2D; 2]),
    /// Through this into system memory.
    Memory(ID3D11Texture2D),
}

pub(crate) struct Encoder {
    transform: IMFTransform,
    codec_api: ICodecAPI,
    /// Where an asynchronous one says what it wants. The software one has none.
    events: Option<IMFMediaEventGenerator>,
    /// Pictures it has asked for and not got yet.
    asked_for: u32,
    /// SPS and PPS, for one that leaves them out of the stream.
    header: Vec<u8>,
    input: Input,
    context: ID3D11DeviceContext,
    source: Source,
    settings: Settings,
    /// Its place in `list`; not for Microsoft's.
    number: usize,
    frames: u64,
    title: String,
    low_latency: bool,
    software: bool,
    activate: Option<IMFActivate>,
    _manager: Option<IMFDXGIDeviceManager>,
    _timer: Option<Timer>,
    // Last: everything above was made with it.
    runtime: Runtime,
}

impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe {
            let _ = self
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
            if let Some(activate) = &self.activate {
                let _ = activate.ShutdownObject();
            }
        }
    }
}

impl Encoder {
    /// The first of the driver's encoders that passes its trial.
    pub(crate) fn hardware(source: Source, settings: Settings) -> Res<Self> {
        enough(source.width, source.height, settings.codec, false)?;
        if settings.codec == Codec::Hevc
            && (settings.full_range || settings.matrix != Matrix::Bt709)
        {
            // `sps.rs` knows H.264's only. Unlabelled is taken for BT.709, limited.
            return Err(Error::Unsupported(
                "HEVC through Windows is BT.709 in limited range only".into(),
            ));
        }
        let runtime = Runtime::start()?;
        let found = registered(runtime.api, settings.codec, &source.luid)?;
        drop(runtime);
        let mut refused = Vec::new();
        for number in 0..found {
            match Self::numbered(number, &source, settings) {
                Ok(encoder) => return Ok(encoder),
                Err(Error::Lost(why)) => return Err(Error::Lost(why)),
                Err(error) => refused.push(error.message().to_owned()),
            }
        }
        Err(Error::Unsupported(if refused.is_empty() {
            format!(
                "Windows has no {} encoder of this GPU's driver",
                settings.codec
            )
        } else {
            refused.join("; ")
        }))
    }

    /// One of `list`, with all of its own, so that one that fails leaves nothing behind.
    fn numbered(number: usize, source: &Source, settings: Settings) -> Res<Self> {
        let runtime = Runtime::start()?;
        let listed = list(runtime.api, settings.codec, &source.luid)?;
        let Some((title, activate)) = listed.into_iter().nth(number) else {
            return Err(Error::Failed(
                "the encoder is not registered any more".into(),
            ));
        };
        let mut encoder = Self::open(runtime, Some(activate), title.clone(), source, settings)
            .map_err(|e| match e {
                Error::Lost(why) => Error::Lost(why),
                other => Error::Unsupported(format!("{title}: {}", other.message())),
            })?;
        encoder.number = number;
        Ok(encoder)
    }

    /// Microsoft's, on the CPU.
    pub(crate) fn software(source: Source, settings: Settings) -> Res<Self> {
        if settings.codec != Codec::H264 {
            return Err(Error::Unsupported(format!(
                "Windows has no {} encoder for the CPU",
                settings.codec
            )));
        }
        enough(source.width, source.height, settings.codec, true)?;
        let title = "Microsoft H264 Encoder MFT".to_owned();
        Self::open(Runtime::start()?, None, title, &source, settings)
    }

    /// The one to `activate`, or Microsoft's.
    fn open(
        runtime: Runtime,
        activate: Option<IMFActivate>,
        title: String,
        source: &Source,
        settings: Settings,
    ) -> Res<Self> {
        let api = runtime.api;
        let software = activate.is_none();
        let transform: IMFTransform = match &activate {
            Some(activate) => mf("ActivateObject", unsafe { activate.ActivateObject() })?,
            None => mf("Microsoft's H.264 encoder", unsafe {
                CoCreateInstance(&CLSID_MSH264EncoderMFT, None, CLSCTX_INPROC_SERVER)
            })?,
        };
        let device = source.device.clone();
        let context = d3d("GetImmediateContext", unsafe {
            device.GetImmediateContext()
        })?;
        let attributes = unsafe { transform.GetAttributes() }.ok();
        let has = |key: &GUID| {
            attributes
                .as_ref()
                .is_some_and(|a| unsafe { a.GetUINT32(key) }.unwrap_or(0) != 0)
        };
        let asynchronous = has(&MF_TRANSFORM_ASYNC);
        let mut manager = None;
        if let Some(attributes) = &attributes {
            unsafe {
                // Before this it refuses every other call.
                let _ = attributes.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1);
                let _ = attributes.SetUINT32(&MF_LOW_LATENCY, 1);
            }
        }
        let on_gpu = !software && has(&MF_SA_D3D11_AWARE);
        if on_gpu {
            let mut token = 0;
            let made: IMFDXGIDeviceManager = mf(
                "MFCreateDXGIDeviceManager",
                made(|out| unsafe { (api.manager)(&mut token, out) }),
            )?;
            mf("ResetDevice", unsafe { made.ResetDevice(&device, token) })?;
            mf("SET_D3D_MANAGER", unsafe {
                transform.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, made.as_raw() as usize)
            })?;
            manager = Some(made);
        }

        let codec_api: ICodecAPI = mf("ICodecAPI", transform.cast())?;
        // Microsoft's takes its buffer and quantiser only before the media types, and
        // says yes to them afterwards too. Some of the drivers' refuse most of it until
        // the types are set.
        configure(&codec_api, settings, software);
        set_types(api, &transform, source, settings)?;
        let low_latency = configure(&codec_api, settings, software);

        let events = match asynchronous {
            true => Some(mf("IMFMediaEventGenerator", transform.cast())?),
            false => None,
        };
        let (width, height) = (source.width, source.height);
        let input = if on_gpu {
            let bind = D3D11_BIND_SHADER_RESOURCE;
            let one = || texture(&device, width, height, D3D11_USAGE_DEFAULT, bind.0, 0);
            Input::Textures([one()?, one()?])
        } else {
            let read = D3D11_CPU_ACCESS_READ.0;
            let staging = texture(&device, width, height, D3D11_USAGE_STAGING, 0, read)?;
            Input::Memory(staging)
        };
        let mut encoder = Self {
            header: header(&transform),
            transform,
            codec_api,
            events,
            asked_for: 0,
            input,
            context,
            source: Source {
                device,
                input: source.input.clone(),
                ..*source
            },
            settings,
            number: 0,
            frames: 0,
            title,
            low_latency,
            software,
            activate,
            _manager: manager,
            _timer: (!software).then(Timer::start),
            runtime,
        };
        for message in [
            MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
            MFT_MESSAGE_NOTIFY_START_OF_STREAM,
        ] {
            mf("starting the stream", unsafe {
                encoder.transform.ProcessMessage(message, 0)
            })?;
        }
        encoder.trial()?;
        Ok(encoder)
    }

    /// Two pictures that nobody gets to see. The caller's first is a keyframe again.
    fn trial(&mut self) -> Res<()> {
        works(|keyframe| {
            let until = Instant::now() + TRIAL;
            self.put(keyframe, Some(until))?;
            Ok(self.take(Some(until))?.map(|(_, is_keyframe)| is_keyframe))
        })?;
        self.frames = 0;
        Ok(())
    }

    /// One picture in.
    fn put(&mut self, keyframe: bool, until: Option<Instant>) -> Res<()> {
        while self.events.is_some() && self.asked_for == 0 {
            if self.event(until)?.is_none() {
                return Err(Error::Unsupported("it asks for no picture".into()));
            }
        }
        if keyframe || self.frames == 0 {
            mf("AVEncVideoForceKeyFrame", unsafe {
                self.codec_api
                    .SetValue(&CODECAPI_AVEncVideoForceKeyFrame, &number(1))
            })?;
        }
        let media = match &self.input {
            Input::Textures(textures) => {
                let texture = &textures[self.frames as usize % 2];
                unsafe { self.context.CopyResource(texture, &self.source.input) };
                let unknown: IUnknown = mf("the texture", texture.cast())?;
                let media: IMFMediaBuffer = mf(
                    "MFCreateDXGISurfaceBuffer",
                    made(|out| unsafe {
                        let api = self.runtime.api;
                        (api.surface)(&ID3D11Texture2D::IID, unknown.as_raw(), 0, 0, out)
                    }),
                )?;
                unsafe {
                    if let Ok(length) = media.GetMaxLength() {
                        let _ = media.SetCurrentLength(length);
                    }
                }
                media
            }
            Input::Memory(staging) => self.read_back(staging)?,
        };
        let sample: IMFSample = mf(
            "MFCreateSample",
            made(|out| unsafe { (self.runtime.api.sample)(out) }),
        )?;
        let fps_milli = told(self.settings).0 as u64;
        let time = |frame: u64| (frame * 10_000_000_000 / fps_milli) as i64;
        unsafe {
            mf("AddBuffer", sample.AddBuffer(&media))?;
            let (from, to) = (time(self.frames), time(self.frames + 1));
            mf("SetSampleTime", sample.SetSampleTime(from))?;
            mf("SetSampleDuration", sample.SetSampleDuration(to - from))?;
            mf("ProcessInput", self.transform.ProcessInput(0, &sample, 0))?;
        }
        self.asked_for = self.asked_for.saturating_sub(1);
        self.frames += 1;
        Ok(())
    }

    /// The picture in system memory, its rows without gaps.
    fn read_back(&self, staging: &ID3D11Texture2D) -> Res<IMFMediaBuffer> {
        let (width, height) = (self.source.width as usize, self.source.height as usize);
        let size = width * height * 3 / 2;
        let media: IMFMediaBuffer = mf(
            "MFCreateMemoryBuffer",
            made(|out| unsafe { (self.runtime.api.memory)(size as u32, out) }),
        )?;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            self.context.CopyResource(staging, &self.source.input);
            d3d(
                "reading the picture back",
                self.context
                    .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)),
            )?;
            let mut to = std::ptr::null_mut();
            let locked = media.Lock(&mut to, None, None);
            if locked.is_ok() {
                let from = mapped.pData as *const u8;
                for row in 0..height * 3 / 2 {
                    std::ptr::copy_nonoverlapping(
                        from.add(row * mapped.RowPitch as usize),
                        to.add(row * width),
                        width,
                    );
                }
                let _ = media.Unlock();
            }
            self.context.Unmap(staging, 0);
            mf("Lock", locked)?;
            mf("SetCurrentLength", media.SetCurrentLength(size as u32))?;
        }
        Ok(media)
    }

    /// The packet of the picture that went in; `None` if there is none by then. Without
    /// a time it waits for as long as it takes.
    fn take(&mut self, until: Option<Instant>) -> Res<Option<Coded>> {
        loop {
            if self.events.is_some() {
                match self.event(until)? {
                    None => return Ok(None),
                    Some(kind) if kind != METransformHaveOutput => continue,
                    Some(_) => {}
                }
            }
            match self.output()? {
                Taken::Packet(bytes) => return self.finish(bytes).map(Some),
                Taken::Again => {}
                // An asynchronous one says when it has something.
                Taken::Nothing if self.events.is_none() => return Ok(None),
                Taken::Nothing => {}
            }
        }
    }

    /// The next event, counting the pictures asked for; `None` if there is none by then.
    fn event(&mut self, until: Option<Instant>) -> Res<Option<MF_EVENT_TYPE>> {
        let events = self.events.as_ref().expect("an asynchronous encoder");
        let flags = match until {
            Some(_) => MF_EVENT_FLAG_NO_WAIT,
            None => MEDIA_EVENT_GENERATOR_GET_EVENT_FLAGS(0),
        };
        let event = loop {
            match unsafe { events.GetEvent(flags) } {
                Err(e) if e.code() == MF_E_NO_EVENTS_AVAILABLE => {
                    if until.is_some_and(|until| Instant::now() >= until) {
                        return Ok(None);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                event => break mf("GetEvent", event)?,
            }
        };
        unsafe {
            mf("an event", event.GetStatus().and_then(|status| status.ok()))?;
            let kind = MF_EVENT_TYPE(mf("an event", event.GetType())? as i32);
            if kind == METransformNeedInput {
                self.asked_for += 1;
            }
            Ok(Some(kind))
        }
    }

    fn output(&mut self) -> Res<Taken> {
        let info = mf("GetOutputStreamInfo", unsafe {
            self.transform.GetOutputStreamInfo(0)
        })?;
        let mut buffer = MFT_OUTPUT_DATA_BUFFER::default();
        let its_own =
            MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0;
        if info.dwFlags & its_own as u32 == 0 {
            // Noise at quantiser 8 took more than the picture itself, by a twelfth.
            let raw = self.source.width * self.source.height * 3 / 2;
            let size = info.cbSize.max(raw * 2).max(1 << 20);
            let api = self.runtime.api;
            let sample: IMFSample = mf("MFCreateSample", made(|out| unsafe { (api.sample)(out) }))?;
            let media: IMFMediaBuffer = mf(
                "MFCreateMemoryBuffer",
                made(|out| unsafe { (api.memory)(size, out) }),
            )?;
            mf("AddBuffer", unsafe { sample.AddBuffer(&media) })?;
            buffer.pSample = ManuallyDrop::new(Some(sample));
        }
        let mut status = 0;
        let result = unsafe {
            self.transform
                .ProcessOutput(0, std::slice::from_mut(&mut buffer), &mut status)
        };
        // SAFETY: each once, and neither is used again.
        let sample = unsafe {
            drop(ManuallyDrop::take(&mut buffer.pEvents));
            ManuallyDrop::take(&mut buffer.pSample)
        };
        match result {
            Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(Taken::Nothing),
            Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                // It settled its output type: take it as offered.
                mf("the new output type", unsafe {
                    self.transform
                        .GetOutputAvailableType(0, 0)
                        .and_then(|kind| self.transform.SetOutputType(0, &kind, 0))
                })?;
                self.header = header(&self.transform);
                return Ok(Taken::Again);
            }
            result => mf("ProcessOutput", result)?,
        }
        let Some(sample) = sample else {
            return Ok(Taken::Again);
        };
        unsafe {
            let media = mf("the packet", sample.ConvertToContiguousBuffer())?;
            let (mut data, mut length) = (std::ptr::null_mut(), 0);
            mf("Lock", media.Lock(&mut data, None, Some(&mut length)))?;
            let all = std::slice::from_raw_parts(data, length as usize);
            let bytes = without_padding(all).to_vec();
            let _ = media.Unlock();
            Ok(Taken::Packet(bytes))
        }
    }

    /// A packet as the others give it: parameter sets in front of each keyframe.
    fn finish(&self, bytes: Vec<u8>) -> Res<Coded> {
        if bytes.is_empty() {
            return Err(Error::Failed(format!(
                "{} gave an empty packet",
                self.title
            )));
        }
        let (keyframe, complete) = contents(self.settings.codec, &bytes);
        if !keyframe {
            return Ok((bytes, false));
        }
        let mut whole = if complete {
            bytes
        } else {
            [&self.header[..], &bytes].concat()
        };
        if !contents(self.settings.codec, &whole).1 {
            return Err(Error::Failed(format!(
                "{} gave a keyframe without its parameter sets",
                self.title
            )));
        }
        if self.settings.codec == Codec::H264 {
            whole = label(&whole, colours(self.settings)).ok_or_else(|| {
                Error::Failed(format!("{} wrote an SPS nobody can read", self.title))
            })?;
        }
        Ok((whole, true))
    }

    /// One picture in and its packet out.
    fn one(&mut self, keyframe: bool) -> Res<Coded> {
        self.put(keyframe, None)
            .and_then(|()| self.take(None))
            .and_then(|packet| {
                packet.ok_or_else(|| Error::Failed("the encoder is holding frames back".into()))
            })
            .map_err(|e| e.on(&self.source.device))
    }

    /// The same encoder, opened again.
    fn again(&self, settings: Settings) -> Res<Self> {
        let source = Source {
            device: self.source.device.clone(),
            input: self.source.input.clone(),
            ..self.source
        };
        if self.software {
            Self::software(source, settings)
        } else {
            Self::numbered(self.number, &source, settings)
        }
    }

    fn fact(&self, key: &GUID) -> Option<u64> {
        let value = unsafe { self.codec_api.GetValue(key) }.ok()?;
        // SAFETY: the kind says which field is there.
        unsafe {
            let inner = &value.Anonymous.Anonymous;
            match inner.vt {
                VT_UI4 => Some(inner.Anonymous.ulVal as u64),
                VT_UI8 => Some(inner.Anonymous.ullVal),
                _ => None,
            }
        }
    }
}

enum Taken {
    Packet(Vec<u8>),
    /// Only news about the stream; ask again.
    Again,
    Nothing,
}

impl Blocking for Encoder {
    fn name(&self) -> &'static str {
        if self.software {
            "Media Foundation, on the CPU"
        } else {
            "Media Foundation"
        }
    }

    fn encode(&mut self, keyframe: bool) -> Res<Coded> {
        match self.one(keyframe) {
            // Intel's sometimes stops for good when its bitrate goes down from 200 Mbit/s.
            // The picture is still there, so a new one takes it.
            Err(Error::Failed(_)) if self.frames > 1 => {
                *self = self
                    .again(self.settings)
                    .map_err(|e| e.on(&self.source.device))?;
                self.one(true)
            }
            other => other,
        }
    }

    fn set_rate(&mut self, rate: Rate) -> Res<bool> {
        if rate == self.settings.rate {
            return Ok(false);
        }
        let settings = Settings {
            rate,
            ..self.settings
        };
        let (key, value, wanted) = match told(settings).1 {
            Rate::Bitrate(b) => (&CODECAPI_AVEncCommonMeanBitRate, number(b), b as u64),
            Rate::Quantiser(q) => {
                let q = finest(q, self.software);
                (&CODECAPI_AVEncVideoEncodeQP, large_number(q), q)
            }
        };
        let deaf = self.software && matches!(rate, Rate::Bitrate(_));
        let set = unsafe {
            if let Rate::Bitrate(b) = told(settings).1 {
                let most = &CODECAPI_AVEncCommonMaxBitRate;
                let _ = self.codec_api.SetValue(most, &number(b));
                if let Some(bits) = settings.buffer_bits(b) {
                    let bytes = number((bits / 8).min(u32::MAX as u64) as u32);
                    let buffer = &CODECAPI_AVEncCommonBufferSize;
                    let _ = self.codec_api.SetValue(buffer, &bytes);
                }
            }
            self.codec_api.SetValue(key, &value)
        };
        // Intel's constant bitrate says yes, keeps the old one, and admits it when asked.
        let kept =
            matches!(rate, Rate::Bitrate(_)) && self.fact(key).is_some_and(|now| now != wanted);
        if set.is_ok() && !kept && !deaf {
            self.settings.rate = rate;
            return Ok(false);
        }
        *self = self
            .again(settings)
            .map_err(|e| e.on(&self.source.device))?;
        Ok(true)
    }

    fn settings(&self) -> Facts {
        let or_unknown = |key| match self.fact(key) {
            Some(0) if *key == CODECAPI_AVEncCommonBufferSize => "its own choice".to_owned(),
            Some(value) => value.to_string(),
            None => "not said".to_owned(),
        };
        let control = match self.fact(&CODECAPI_AVEncCommonRateControlMode) {
            Some(mode) if mode == eAVEncCommonRateControlMode_CBR.0 as u64 => "constant".into(),
            Some(mode) if mode == eAVEncCommonRateControlMode_PeakConstrainedVBR.0 as u64 => {
                "variable".into()
            }
            Some(mode) if mode == eAVEncCommonRateControlMode_Quality.0 as u64 => {
                "constant quantiser".into()
            }
            Some(mode) => format!("method {mode}"),
            None => "not said".into(),
        };
        let mut facts = vec![("encoder", self.title.clone()), ("rate control", control)];
        facts.extend(match self.settings.rate {
            Rate::Bitrate(_) => vec![
                ("bitrate", or_unknown(&CODECAPI_AVEncCommonMeanBitRate)),
                (
                    "buffer in bytes",
                    or_unknown(&CODECAPI_AVEncCommonBufferSize),
                ),
            ],
            Rate::Quantiser(_) => {
                vec![("quantiser", or_unknown(&CODECAPI_AVEncVideoEncodeQP))]
            }
        });
        facts.extend([
            (
                "quality, not speed",
                or_unknown(&CODECAPI_AVEncCommonQualityVsSpeed),
            ),
            (
                "low latency",
                if self.low_latency { "yes" } else { "refused" }.to_owned(),
            ),
        ]);
        facts
    }
}

/// Media Foundation's own errors among the rest.
fn mf<T>(what: &str, result: windows::core::Result<T>) -> Res<T> {
    d3d(what, result)
}

fn number(value: u32) -> VARIANT {
    let mut variant = VARIANT::default();
    unsafe {
        let inner = &mut *variant.Anonymous.Anonymous;
        inner.vt = VT_UI4;
        inner.Anonymous.ulVal = value;
    }
    variant
}

fn large_number(value: u64) -> VARIANT {
    let mut variant = VARIANT::default();
    unsafe {
        let inner = &mut *variant.Anonymous.Anonymous;
        inner.vt = VT_UI8;
        inner.Anonymous.ullVal = value;
    }
    variant
}

fn truth(value: bool) -> VARIANT {
    let mut variant = VARIANT::default();
    unsafe {
        let inner = &mut *variant.Anonymous.Anonymous;
        inner.vt = VT_BOOL;
        inner.Anonymous.boolVal = if value { VARIANT_TRUE } else { VARIANT_FALSE };
    }
    variant
}

/// Whether it encodes as it should. `one` takes one picture, as a keyframe or not, and
/// says whether its packet is a keyframe; `None` if none came.
fn works(mut one: impl FnMut(bool) -> Res<Option<bool>>) -> Res<()> {
    for keyframe in [false, true] {
        let why = match one(keyframe)? {
            Some(is_keyframe) if is_keyframe || !keyframe => continue,
            Some(_) => "it makes no keyframe when asked for one".into(),
            // Does it come with the next one, or never? An old one of Intel's does that.
            None if one(false)?.is_some() => {
                "it gives a picture only when the next one goes in".into()
            }
            None => format!("no packet within {TRIAL:?}"),
        };
        return Err(Error::Unsupported(why));
    }
    Ok(())
}

/// The encoders of that GPU's driver.
fn list(api: Api, codec: Codec, luid: &[u8; 8]) -> Res<Vec<(String, IMFActivate)>> {
    let kind = |subtype| MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: subtype,
    };
    let (input, output) = (kind(MFVideoFormat_NV12), kind(subtype(codec)));
    let gpu: IMFAttributes = mf(
        "MFCreateAttributes",
        made(|out| unsafe { (api.attributes)(out, 1) }),
    )?;
    mf("the GPU's number", unsafe {
        gpu.SetBlob(&MFT_ENUM_ADAPTER_LUID, luid)
    })?;
    let (mut found, mut count) = (std::ptr::null_mut(), 0);
    mf("MFTEnum2", unsafe {
        let flags = MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER;
        (api.list)(
            MFT_CATEGORY_VIDEO_ENCODER,
            flags.0,
            &input,
            &output,
            gpu.as_raw(),
            &mut found,
            &mut count,
        )
        .ok()
    })?;
    let mut encoders: Vec<(String, String, IMFActivate)> = Vec::new();
    for i in 0..count as usize {
        // SAFETY: an array of that many, each ours to release.
        let Some(activate) = (unsafe { (*found.add(i)).take() }) else {
            continue;
        };
        let title = text(&activate, &MFT_FRIENDLY_NAME_Attribute);
        let url = text(&activate, &MFT_ENUM_HARDWARE_URL_Attribute);
        encoders.push((title, url, activate));
    }
    unsafe { CoTaskMemFree(Some(found as *const c_void)) };
    Ok(once(encoders))
}

/// By title and address: Intel's driver registers one of its encoders twice.
fn once<T>(encoders: Vec<(String, String, T)>) -> Vec<(String, T)> {
    let mut seen = Vec::new();
    let mut left = Vec::new();
    for (title, url, encoder) in encoders {
        let name = (title.clone(), url);
        if !seen.contains(&name) {
            seen.push(name);
            left.push((title, encoder));
        }
    }
    left
}

fn registered(api: Api, codec: Codec, luid: &[u8; 8]) -> Res<usize> {
    list(api, codec, luid).map(|encoders| encoders.len())
}

fn text(activate: &IMFActivate, key: &GUID) -> String {
    let (mut text, mut length) = (PWSTR::null(), 0);
    unsafe {
        if activate
            .GetAllocatedString(key, &mut text, &mut length)
            .is_err()
        {
            return String::new();
        }
        let copy = text.to_string().unwrap_or_default();
        CoTaskMemFree(Some(text.0 as *const c_void));
        copy
    }
}

/// `encoder::order` does not come here with AV1: Intel's AV1 encoder in Windows starts,
/// and can write frames that nothing decodes.
fn subtype(codec: Codec) -> GUID {
    match codec {
        Codec::H264 => MFVideoFormat_H264,
        Codec::Hevc => MFVideoFormat_HEVC,
        Codec::Av1 => MFVideoFormat_AV1,
    }
}

/// Ask for everything. What an encoder refuses shows in its facts or in its trial.
/// Whether it took the low latency.
fn configure(codec: &ICodecAPI, settings: Settings, software: bool) -> bool {
    let set = |key: &GUID, value: VARIANT| unsafe { codec.SetValue(key, &value) }.is_ok();
    let low_latency = set(&CODECAPI_AVLowLatencyMode, truth(true));
    match told(settings).1 {
        Rate::Bitrate(bitrate) => {
            set(
                &CODECAPI_AVEncCommonRateControlMode,
                number(eAVEncCommonRateControlMode_PeakConstrainedVBR.0 as u32),
            );
            set(&CODECAPI_AVEncCommonMaxBitRate, number(bitrate));
            set(&CODECAPI_AVEncCommonMeanBitRate, number(bitrate));
            let bytes = settings
                .buffer_bits(bitrate)
                .map(|bits| (bits / 8).min(u32::MAX as u64) as u32);
            let bytes = match software {
                true => Some(bytes.unwrap_or(0).max(SOFTWARE_BUFFER)),
                false => bytes,
            };
            if let Some(bytes) = bytes {
                set(&CODECAPI_AVEncCommonBufferSize, number(bytes));
            }
        }
        Rate::Quantiser(quantiser) => {
            set(
                &CODECAPI_AVEncCommonRateControlMode,
                number(eAVEncCommonRateControlMode_Quality.0 as u32),
            );
            // Given 32 bits, some say yes and do nothing.
            set(
                &CODECAPI_AVEncVideoEncodeQP,
                large_number(finest(quantiser, software)),
            );
        }
    }
    set(&CODECAPI_AVEncMPVDefaultBPictureCount, number(0));
    // Keyframes only when asked for.
    set(&CODECAPI_AVEncMPVGOPSize, number(u32::MAX));
    set(
        &CODECAPI_AVScenarioInfo,
        number(eAVScenarioInfo_DisplayRemoting.0 as u32),
    );
    set(
        &CODECAPI_AVEncCommonQualityVsSpeed,
        number(match settings.preset {
            Preset::Fast => 0,
            Preset::Balanced => 50,
            Preset::Quality => 100,
        }),
    );
    low_latency
}

fn set_types(api: Api, transform: &IMFTransform, source: &Source, settings: Settings) -> Res<()> {
    let (fps_milli, rate) = told(settings);
    let pair = |high: u32, low: u32| (high as u64) << 32 | low as u64;
    let of = |subtype: GUID| -> windows::core::Result<IMFMediaType> {
        let kind: IMFMediaType = made(|out| unsafe { (api.media_type)(out) })?;
        let range = match settings.full_range {
            true => MFNominalRange_0_255,
            false => MFNominalRange_16_235,
        };
        let matrix = match settings.matrix {
            Matrix::Bt601 => MFVideoTransferMatrix_BT601,
            Matrix::Bt709 => MFVideoTransferMatrix_BT709,
        };
        unsafe {
            kind.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            kind.SetGUID(&MF_MT_SUBTYPE, &subtype)?;
            kind.SetUINT64(&MF_MT_FRAME_SIZE, pair(source.width, source.height))?;
            kind.SetUINT64(&MF_MT_FRAME_RATE, pair(fps_milli, 1000))?;
            kind.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, pair(1, 1))?;
            kind.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
            kind.SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, range.0 as u32)?;
            kind.SetUINT32(&MF_MT_YUV_MATRIX, matrix.0 as u32)?;
            kind.SetUINT32(&MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709.0 as u32)?;
            kind.SetUINT32(&MF_MT_TRANSFER_FUNCTION, MFVideoTransFunc_709.0 as u32)?;
        }
        Ok(kind)
    };
    let output = mf("the output type", of(subtype(settings.codec)))?;
    let profile = match (settings.codec, settings.rate) {
        (Codec::H264, Rate::Bitrate(_)) => eAVEncH264VProfile_Main.0,
        (Codec::H264, Rate::Quantiser(_)) => eAVEncH264VProfile_High.0,
        (Codec::Hevc, _) => eAVEncH265VProfile_Main_420_8.0,
        (Codec::Av1, _) => eAVEncAV1VProfile_Main_420_8.0,
    };
    let bitrate = match rate {
        Rate::Bitrate(bitrate) => bitrate,
        Rate::Quantiser(_) => 20_000_000, // asked for all the same, and not used
    };
    unsafe {
        mf(
            "the output type",
            output
                .SetUINT32(&MF_MT_AVG_BITRATE, bitrate)
                .and_then(|()| output.SetUINT32(&MF_MT_MPEG2_PROFILE, profile as u32)),
        )?;
        let does_not = |e: Error, what: &str| {
            Error::Unsupported(format!(
                "it does not {what} {}x{} at {} frames a second: {}",
                source.width,
                source.height,
                settings.fps_milli as f64 / 1000.0,
                e.message()
            ))
        };
        mf("SetOutputType", transform.SetOutputType(0, &output, 0))
            .map_err(|e| does_not(e, "make"))?;
        let input = mf("the input type", of(MFVideoFormat_NV12))?;
        mf("SetInputType", transform.SetInputType(0, &input, 0)).map_err(|e| does_not(e, "take"))
    }
}

/// The quantiser to give it.
fn finest(quantiser: u8, software: bool) -> u64 {
    quantiser.max(if software { SOFTWARE_FINEST } else { 0 }) as u64
}

/// The driver's sizes begin at 32, as in oneVPL, and Microsoft's above it.
fn enough(width: u32, height: u32, codec: Codec, software: bool) -> Res<()> {
    let smallest = match (codec, software) {
        (Codec::H264, false) => 32,
        (Codec::H264, true) => 34,
        (Codec::Hevc, _) => 128,
        (Codec::Av1, _) => {
            return Err(Error::Unsupported(
                "AV1 is not offered through Windows".into(),
            ))
        }
    };
    if width.min(height) < smallest {
        return Err(Error::Unsupported(format!(
            "{width}x{height} is too small: {codec} needs {smallest}x{smallest}"
        )));
    }
    Ok(())
}

/// The same numbers as the other encoders write.
fn colours(settings: Settings) -> Colours {
    Colours {
        full_range: settings.full_range,
        primaries: 1,
        transfer: 1,
        matrix: settings.matrix_code() as u8,
    }
}

/// The parameter sets, if the encoder tells them apart from the stream.
fn header(transform: &IMFTransform) -> Vec<u8> {
    unsafe {
        let Ok(kind) = transform.GetOutputCurrentType(0) else {
            return Vec::new();
        };
        let size = kind.GetBlobSize(&MF_MT_MPEG_SEQUENCE_HEADER).unwrap_or(0);
        let mut bytes = vec![0; size as usize];
        match kind.GetBlob(&MF_MT_MPEG_SEQUENCE_HEADER, &mut bytes, None) {
            Ok(()) => bytes,
            Err(_) => Vec::new(),
        }
    }
}

fn texture(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    usage: D3D11_USAGE,
    bind: i32,
    cpu: i32,
) -> Res<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_NV12,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: usage,
        BindFlags: bind as u32,
        CPUAccessFlags: cpu as u32,
        MiscFlags: 0,
    };
    let mut texture = None;
    d3d("the encoder's texture", unsafe {
        device.CreateTexture2D(&desc, None, Some(&mut texture))
    })?;
    Ok(texture.expect("CreateTexture2D reported success"))
}

/// A packet without the zero bytes that fill it up to a constant bitrate. They are never
/// the picture's own: H.264 and HEVC forbid a NAL unit to end in one.
fn without_padding(packet: &[u8]) -> &[u8] {
    let end = packet.iter().rposition(|&b| b != 0).map_or(0, |at| at + 1);
    &packet[..end]
}

/// Whether a decoder can start at this packet, and whether its parameter sets are there.
fn contents(codec: Codec, packet: &[u8]) -> (bool, bool) {
    let (mut keyframe, mut sequence, mut picture) = (false, false, false);
    for at in 3..packet.len() {
        if packet[at - 3..at] != [0, 0, 1] {
            continue;
        }
        match codec {
            Codec::H264 => match packet[at] & 0x1f {
                5 => keyframe = true,
                7 => sequence = true,
                8 => picture = true,
                _ => {}
            },
            Codec::Hevc => match packet[at] >> 1 & 0x3f {
                16..=21 => keyframe = true,
                33 => sequence = true,
                34 => picture = true,
                _ => {}
            },
            Codec::Av1 => {} // has no start codes
        }
    }
    (keyframe, sequence && picture)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_encoder_that_holds_a_picture_back_is_not_used() {
        /// What `works` says of one that answers like this.
        fn said(answers: &[Option<bool>]) -> String {
            let mut answers = answers.iter();
            works(|_| Ok(*answers.next().expect("no more pictures")))
                .map_or_else(|e| e.message().to_owned(), |()| "works".into())
        }
        assert_eq!(said(&[Some(true), Some(true)]), "works");
        assert!(said(&[None, Some(true)]).contains("only when the next one goes in"));
        assert!(said(&[Some(true), None, Some(true)]).contains("only when the next one"));
        assert!(said(&[None, None]).contains("no packet"));
        assert!(said(&[Some(true), Some(false)]).contains("no keyframe"));
    }

    #[test]
    fn one_that_is_listed_twice_is_tried_once() {
        let listed = |title: &str, url: &str, n| (title.to_owned(), url.to_owned(), n);
        let left = once(vec![
            listed("H.264", "a", 1),
            listed("H.264", "a", 2),
            listed("H.264", "b", 3),
        ]);
        assert_eq!(left, [("H.264".to_owned(), 1), ("H.264".to_owned(), 3)]);
    }

    #[test]
    fn microsofts_gets_no_quantiser_below_12() {
        assert_eq!([1, 11, 12, 51].map(|q| finest(q, true)), [12, 12, 12, 51]);
        assert_eq!(finest(1, false), 1);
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
            assert_eq!(without_padding(packet).len(), left, "{packet:?}");
        }
    }

    #[test]
    fn a_keyframe_is_told_by_what_is_in_it() {
        let h264 = |kinds: &[u8]| -> Vec<u8> {
            kinds.iter().flat_map(|k| [0, 0, 1, 0x60 | k, 9]).collect()
        };
        let hevc =
            |kinds: &[u8]| -> Vec<u8> { kinds.iter().flat_map(|k| [0, 0, 1, k << 1, 1]).collect() };
        for (codec, packet, expected) in [
            (Codec::H264, h264(&[9, 1]), (false, false)),
            (Codec::H264, h264(&[7, 8, 5]), (true, true)),
            (Codec::H264, h264(&[8, 5]), (true, false)),
            (Codec::Hevc, hevc(&[1]), (false, false)),
            (Codec::Hevc, hevc(&[32, 33, 34, 19]), (true, true)),
            (Codec::Hevc, hevc(&[20]), (true, false)),
            (Codec::H264, vec![0, 0, 1], (false, false)),
        ] {
            assert_eq!(contents(codec, &packet), expected, "{packet:?}");
        }
    }

    #[test]
    fn the_timer_is_put_back() {
        let masks = || throttling().map(|s| (s.ControlMask, s.StateMask));
        let bit = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        let before = masks();
        let (one, two) = (Timer::start(), Timer::start());
        if let Some((control, state)) = masks() {
            assert_eq!((control & bit, state & bit), (bit, 0));
        }
        drop(one);
        if before.is_some() {
            assert_ne!(masks(), before, "the other still needs it");
        }
        drop(two);
        assert_eq!(masks(), before);
    }
}
