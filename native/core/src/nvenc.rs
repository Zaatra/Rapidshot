//! H.264 and HEVC on an NVIDIA GPU, in place, through NVENC.
//!
//! NVENC reads the NV12 texture [`Converter12`](crate::converter12::Converter12)
//! writes, where it is. Measured on an RTX 4060 laptop at 2560x1600, screen to
//! packet: 15.7 ms, against 28.2 through system memory and 19.1 through CUDA
//! (`benchmarks/encode-in-place-nvidia-2026-12-29.md`).
//!
//! `nvEncodeAPI64.dll` is part of NVIDIA's driver. This speaks version 11.1 of its
//! interface, which drivers from 471.41 (July 2021) have and later ones still take;
//! the newest version would refuse every driver before 610.
//!
//! The structures are plain buffers of the right size, written by offset. Sizes,
//! offsets and versions were computed from the published header
//! (github.com/FFmpeg/nv-codec-headers, tag n11.1.5.3, MIT, Copyright NVIDIA
//! Corporation; see NOTICE.md).
use std::ffi::{c_char, c_void, CStr};
use std::mem::{size_of, transmute};
use std::ptr::null_mut;
use std::sync::{Mutex, PoisonError};

use windows::core::{s, w, Interface, GUID};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
};

use crate::encoder::{
    d3d, Blocking, Codec, Coded, Error, Facts, Picture, Preset, Rate, Res, Settings,
};

type Handle = *mut c_void;

const API: u32 = 11 | (1 << 24);
const fn version(structure: u32) -> u32 {
    API | (structure << 16) | (0x7 << 28)
}
/// In the version of the structures that say so in the header.
const TOP: u32 = 1 << 31;

const H264: GUID = GUID::from_u128(0x6bc82762_4e63_4ca4_aa85_1e50f321f6bf);
const HEVC: GUID = GUID::from_u128(0x790cdc88_4522_4d7b_9425_bda9975f7603);
const H264_MAIN: GUID = GUID::from_u128(0x60b5c1d4_67fe_4790_94d5_c4726d7b6e6d);
const H264_HIGH: GUID = GUID::from_u128(0xe7cbc309_4f7a_4b89_af2a_d537c92be310);
const HEVC_MAIN: GUID = GUID::from_u128(0xb514c39a_b55b_40fa_878f_f1253b4dfdec);
const P1: GUID = GUID::from_u128(0xfc0a8d3e_45f8_4cf8_80c7_298871590ebf);
const P4: GUID = GUID::from_u128(0x90a7b826_df06_4862_b9d2_cd6d73a08681);
const P7: GUID = GUID::from_u128(0x84848c12_6f71_4c13_931b_53e283f57974);
const ULTRA_LOW_LATENCY: u32 = 3;
const NV12: u32 = 1;
const NEVER: u32 = u32::MAX;
const CONSTANT_QUANTISER: u32 = 0;
const VARIABLE_BITRATE: u32 = 1;
/// A keyframe a decoder can start at, with its parameter sets.
const KEYFRAME: u32 = 0x2 | 0x4;
const IDR: u32 = 3;

// Entry points, by their place in the function list.
const GET_CAPS: usize = 64;
const INITIALIZE: usize = 96;
const CREATE_BITSTREAM: usize = 120;
const DESTROY_BITSTREAM: usize = 128;
const ENCODE: usize = 136;
const LOCK_BITSTREAM: usize = 144;
const UNLOCK_BITSTREAM: usize = 152;
const MAP_INPUT: usize = 208;
const UNMAP_INPUT: usize = 216;
const DESTROY: usize = 224;
const OPEN_SESSION: usize = 240;
const REGISTER: usize = 248;
const UNREGISTER: usize = 256;
const RECONFIGURE: usize = 264;
const LAST_ERROR: usize = 304;
const GET_PRESET: usize = 320;

// Statuses that say more than "failed".
const NO_ENCODE_DEVICE: u32 = 1;
const UNSUPPORTED_DEVICE: u32 = 2;
const DEVICE_NOT_EXIST: u32 = 5;
const INVALID_PARAM: u32 = 8;
const OUT_OF_MEMORY: u32 = 10;
const UNSUPPORTED_PARAM: u32 = 12;
const INVALID_VERSION: u32 = 15;
const INCOMPATIBLE_CLIENT_KEY: u32 = 21;

/// A zeroed structure of a known size, written and read by offset.
struct Block(Vec<u64>);

impl Block {
    fn new(bytes: usize, version: u32) -> Self {
        let mut block = Self(vec![0u64; bytes.div_ceil(8)]);
        block.put(0, version);
        block
    }

    fn at<T>(&self, offset: usize) -> *mut T {
        assert!(offset + size_of::<T>() <= self.0.len() * 8);
        // SAFETY: inside the buffer, as was just checked.
        unsafe { self.0.as_ptr().cast::<u8>().add(offset) as *mut T }
    }

    fn put<T: Copy>(&mut self, offset: usize, value: T) {
        // SAFETY: inside the buffer.
        unsafe { self.at::<T>(offset).write_unaligned(value) }
    }

    fn get<T: Copy>(&self, offset: usize) -> T {
        // SAFETY: inside the buffer; only numbers and pointers are read.
        unsafe { self.at::<T>(offset).read_unaligned() }
    }

    fn set_bit(&mut self, offset: usize, bit: u32) {
        self.put(offset, self.get::<u32>(offset) | 1 << bit);
    }

    fn ptr(&mut self) -> Handle {
        self.0.as_mut_ptr().cast()
    }
}

/// An open session and what was made in it, closed in the order it needs.
struct Session {
    functions: Block,
    encoder: Handle,
    bitstream: Handle,
    input: Handle,
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.encoder.is_null() {
            return;
        }
        // Whatever fails on a lost device, the session has to go.
        if !self.input.is_null() {
            let _ = self.status(UNREGISTER, self.input);
        }
        if !self.bitstream.is_null() {
            let _ = self.status(DESTROY_BITSTREAM, self.bitstream);
        }
        unsafe {
            transmute::<usize, unsafe extern "system" fn(Handle) -> u32>(
                self.functions.get(DESTROY),
            )(self.encoder)
        };
    }
}

impl Session {
    /// One of the entry points that take the encoder and one pointer.
    fn status(&self, function: usize, argument: Handle) -> u32 {
        type Call = unsafe extern "system" fn(Handle, Handle) -> u32;
        unsafe { transmute::<usize, Call>(self.functions.get(function))(self.encoder, argument) }
    }

    fn call(&self, what: &str, function: usize, argument: Handle) -> Res<()> {
        match self.status(function, argument) {
            0 => Ok(()),
            status => Err(self.failure(what, status)),
        }
    }

    fn failure(&self, what: &str, status: u32) -> Error {
        let mut said = String::new();
        if !self.encoder.is_null() {
            type Last = unsafe extern "system" fn(Handle) -> *const c_char;
            let text =
                unsafe { transmute::<usize, Last>(self.functions.get(LAST_ERROR))(self.encoder) };
            if !text.is_null() {
                said = unsafe { CStr::from_ptr(text) }.to_string_lossy().into();
            }
        }
        let message = format!("{what}: NVENC status {status} {said}");
        let message = message.trim_end().to_owned();
        if status == DEVICE_NOT_EXIST {
            Error::Lost(message)
        } else {
            Error::Failed(message)
        }
    }

    fn open(device: &ID3D11Device) -> Res<Self> {
        let old = |e: String| {
            Error::Unsupported(format!(
                "{e}. NVIDIA's driver brings the encoder, from version 471.41 on; update it"
            ))
        };
        let library =
            unsafe { LoadLibraryExW(w!("nvEncodeAPI64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .map_err(|e| old(format!("no NVENC (nvEncodeAPI64.dll) in System32: {e}")))?;
        let create = unsafe { GetProcAddress(library, s!("NvEncodeAPICreateInstance")) }
            .ok_or_else(|| old("nvEncodeAPI64.dll has no NvEncodeAPICreateInstance".into()))?;
        let mut session = Self {
            functions: Block::new(2552, version(2)),
            encoder: null_mut(),
            bitstream: null_mut(),
            input: null_mut(),
        };
        let status = unsafe {
            transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "system" fn(Handle) -> u32,
            >(create)(session.functions.ptr())
        };
        match status {
            0 => {}
            INVALID_VERSION => return Err(old("this driver is too old for NVENC 11.1".into())),
            other => return Err(session.failure("NvEncodeAPICreateInstance", other)),
        }

        let mut how = Block::new(1552, version(1));
        how.put(8, device.as_raw()); // device type 0 is DirectX
        how.put(24, API);
        let mut encoder: Handle = null_mut();
        type Open = unsafe extern "system" fn(Handle, *mut Handle) -> u32;
        let status = unsafe {
            transmute::<usize, Open>(session.functions.get(OPEN_SESSION))(how.ptr(), &mut encoder)
        };
        // The header asks for the session to be destroyed even if this failed.
        session.encoder = encoder;
        match status {
            0 => Ok(session),
            NO_ENCODE_DEVICE | UNSUPPORTED_DEVICE => Err(Error::Unsupported(
                "this NVIDIA GPU has no video encoder".into(),
            )),
            INVALID_VERSION => Err(old("this driver is too old for NVENC 11.1".into())),
            OUT_OF_MEMORY | INCOMPATIBLE_CLIENT_KEY => Err(too_many(status)),
            other => Err(session.failure("OpenEncodeSessionEx", other)),
        }
    }

    /// A limit of this GPU for the codec.
    fn limit(&self, codec: GUID, which: u32) -> Option<u32> {
        let mut question = Block::new(256, version(1));
        question.put(4, which);
        let mut answer = 0i32;
        type Caps = unsafe extern "system" fn(Handle, GUID, Handle, *mut i32) -> u32;
        let status = unsafe {
            transmute::<usize, Caps>(self.functions.get(GET_CAPS))(
                self.encoder,
                codec,
                question.ptr(),
                &mut answer,
            )
        };
        (status == 0).then_some(answer.max(0) as u32)
    }
}

/// A D3D11 device that goes to the next encoder on the same GPU when this one closes.
///
/// The driver leaves two handles behind for each device that had a session on it,
/// whatever is closed (621.47, with this version of the interface and with 13.1). A
/// program that opens an encoder for every viewer would collect them. One device for
/// all encoders would do too, but makes those that run at once a fifth slower.
struct Lent {
    gpu: (u32, i32),
    device: ID3D11Device,
}

static IDLE: Mutex<Vec<Lent>> = Mutex::new(Vec::new());

impl Lent {
    fn new(picture: &Picture) -> Res<Self> {
        let luid = d3d("GetDesc", unsafe { picture.adapter.GetDesc() })?.AdapterLuid;
        let gpu = (luid.LowPart, luid.HighPart);
        let mut idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner);
        // A lost device stays lost.
        idle.retain(|lent| unsafe { lent.device.GetDeviceRemovedReason() }.is_ok());
        if let Some(index) = idle.iter().position(|lent| lent.gpu == gpu) {
            return Ok(idle.swap_remove(index));
        }
        drop(idle);
        Ok(Self {
            gpu,
            device: picture.new_device()?,
        })
    }
}

/// Gives the device back once the encoder on it is closed.
struct Lease(Option<Lent>);

impl Lease {
    fn device(&self) -> &ID3D11Device {
        &self.0.as_ref().expect("until it is dropped").device
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let lent = self.0.take().expect("dropped once");
        // D3D11 frees what was released, such as the texture, no sooner than this.
        unsafe {
            if let Ok(context) = lent.device.GetImmediateContext() {
                context.Flush();
            }
        }
        IDLE.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(lent);
    }
}

fn too_many(status: u32) -> Error {
    Error::Failed(format!(
        "NVENC opens no other encoder now (status {status}). NVIDIA limits how many run at once \
         on GeForce GPUs, over all programs; close one"
    ))
}

const PRESET_CONFIG: usize = 8;
/// In an encoder configuration.
const RATE: usize = 40;
const CODEC: usize = 168;

pub(crate) struct Encoder {
    // First: it reads the texture and uses the device.
    session: Session,
    /// The configuration, inside the preset it came in.
    preset: Block,
    init: Block,
    settings: Settings,
    rate: Rate,
    frames: u64,
    width: u32,
    height: u32,
    _input: ID3D11Texture2D,
    // Last: what is above is closed when the next encoder gets the device.
    lease: Lease,
}

// SAFETY: an NVENC session may be used from any thread, one call at a time, and its
// D3D11 device is protected for it and used by nothing else. The pointers in the
// blocks are to memory the encoder owns. Not `Sync`.
unsafe impl Send for Encoder {}

impl Encoder {
    pub(crate) fn new(picture: &Picture, settings: Settings) -> Res<Self> {
        if settings.codec == Codec::Av1 {
            // It takes a newer interface than the one used here (`version`).
            return Err(Error::Unsupported(
                "AV1 is not supported on NVIDIA GPUs yet; HEVC is".into(),
            ));
        }
        let lease = Lease(Some(Lent::new(picture)?));
        let device = lease.device().clone();
        let input = picture.open_on(&device)?;
        Self::on(lease, input, picture.width, picture.height, settings).map_err(|e| e.on(&device))
    }

    fn on(lease: Lease, input: ID3D11Texture2D, width: u32, height: u32, s: Settings) -> Res<Self> {
        let hevc = s.codec == Codec::Hevc;
        let codec = if hevc { HEVC } else { H264 };
        let mut session = Session::open(lease.device())?;

        let limits = [45, 46, 16, 17].map(|which| session.limit(codec, which));
        let [Some(min_w), Some(min_h), Some(max_w), Some(max_h)] = limits else {
            return Err(Error::Unsupported(format!(
                "this NVIDIA GPU does not encode {}",
                s.codec
            )));
        };
        if width < min_w || height < min_h || width > max_w || height > max_h {
            return Err(Error::Unsupported(format!(
                "{width}x{height} is too {}: this NVIDIA GPU encodes {} from {min_w}x{min_h} to \
                 {max_w}x{max_h}",
                if width < min_w || height < min_h {
                    "small"
                } else {
                    "large"
                },
                s.codec
            )));
        }

        let speed = match s.preset {
            Preset::Fast => P1,
            Preset::Balanced => P4,
            Preset::Quality => P7,
        };
        let mut preset = Block::new(5128, version(4) | TOP);
        preset.put(PRESET_CONFIG, version(7) | TOP);
        type GetPreset = unsafe extern "system" fn(Handle, GUID, GUID, u32, Handle) -> u32;
        let status = unsafe {
            transmute::<usize, GetPreset>(session.functions.get(GET_PRESET))(
                session.encoder,
                codec,
                speed,
                ULTRA_LOW_LATENCY,
                preset.ptr(),
            )
        };
        if status != 0 {
            return Err(session.failure("GetEncodePresetConfigEx", status));
        }
        let profile = match (s.codec, s.rate) {
            (Codec::Hevc | Codec::Av1, _) => HEVC_MAIN,
            (Codec::H264, Rate::Quantiser(_)) => H264_HIGH, // as on Intel GPUs
            (Codec::H264, Rate::Bitrate(_)) => H264_MAIN,
        };
        preset.put(PRESET_CONFIG + 4, profile);
        // Keyframes come when they are asked for.
        preset.put(PRESET_CONFIG + 20, NEVER);
        preset.put(PRESET_CONFIG + 24, 1i32); // no B-frames
        let config = PRESET_CONFIG + CODEC;
        let (flags, repeat_headers, idr_period, signal) = if hevc {
            (config + 16, 7, config + 20, config + 64)
        } else {
            (config, 12, config + 8, config + 72)
        };
        preset.set_bit(flags, repeat_headers);
        preset.put(idr_period, NEVER);
        for (offset, value) in [
            (8, 1), // says how the picture was made
            (12, 5),
            (16, s.full_range as u32),
            (20, 1), // and with which colours
            (24, 1),
            (28, 1),
            (32, s.matrix_code() as u32),
        ] {
            preset.put(signal + offset, value);
        }

        let mut init = Block::new(1808, version(5) | TOP);
        init.put(4, codec);
        init.put(20, speed);
        for (offset, value) in [
            (36, width),
            (40, height),
            (44, width),
            (48, height),
            (52, s.fps_milli),
            (56, 1000),
            (64, 1), // NVENC decides picture types
            (96, width),
            (100, height),
            (136, ULTRA_LOW_LATENCY),
        ] {
            init.put(offset, value);
        }
        set_rate(&mut preset, s, s.rate);
        // The blocks own memory of their own, which stays where it is when they move.
        init.put(88, preset.at::<c_void>(PRESET_CONFIG));
        match session.status(INITIALIZE, init.ptr()) {
            0 => {}
            OUT_OF_MEMORY | INCOMPATIBLE_CLIENT_KEY => return Err(too_many(OUT_OF_MEMORY)),
            INVALID_PARAM | UNSUPPORTED_PARAM => {
                return Err(Error::Unsupported(format!(
                    "this NVIDIA GPU does not encode {} at {width}x{height}, {} frames a second \
                     and {}",
                    s.codec,
                    s.fps_milli as f64 / 1000.0,
                    s.rate,
                )))
            }
            other => return Err(session.failure("InitializeEncoder", other)),
        }

        let mut buffer = Block::new(776, version(1));
        session.call("CreateBitstreamBuffer", CREATE_BITSTREAM, buffer.ptr())?;
        session.bitstream = buffer.get(16);

        let mut resource = Block::new(1536, version(3));
        resource.put(8, width);
        resource.put(12, height);
        resource.put(24, input.as_raw()); // resource type 0 is DirectX
        resource.put(40, NV12);
        session.call("RegisterResource", REGISTER, resource.ptr())?;
        session.input = resource.get(32);

        Ok(Self {
            session,
            preset,
            init,
            settings: s,
            rate: s.rate,
            frames: 0,
            width,
            height,
            _input: input,
            lease,
        })
    }

    fn encode_mapped(&mut self, mapped: Handle, format: u32, keyframe: bool) -> Res<Coded> {
        let session = &self.session;
        let mut picture = Block::new(3344, version(4) | TOP);
        for (offset, value) in [
            (4, self.width),
            (8, self.height),
            (12, self.width),
            (16, if keyframe { KEYFRAME } else { 0 }),
            (20, self.frames as u32),
            (64, format),
            (68, 1), // a whole frame
        ] {
            picture.put(offset, value);
        }
        picture.put(24, self.frames);
        picture.put(40, mapped);
        picture.put(48, session.bitstream);
        session.call("EncodePicture", ENCODE, picture.ptr())?;
        self.frames += 1;

        let mut lock = Block::new(1544, version(1));
        lock.put(8, session.bitstream);
        session.call("LockBitstream", LOCK_BITSTREAM, lock.ptr())?; // waits for the packet
        let (data, length): (*const u8, u32) = (lock.get(56), lock.get(36));
        let bytes = if data.is_null() {
            Vec::new()
        } else {
            // SAFETY: NVENC's until it is unlocked.
            unsafe { std::slice::from_raw_parts(data, length as usize) }.to_vec()
        };
        session.call("UnlockBitstream", UNLOCK_BITSTREAM, session.bitstream)?;
        if bytes.is_empty() {
            return Err(Error::Failed("NVENC gave an empty packet".into()));
        }
        Ok((bytes, lock.get::<u32>(64) == IDR))
    }
}

impl Blocking for Encoder {
    fn name(&self) -> &'static str {
        "NVENC"
    }

    /// Blocks until the packet is there: NVENC waits without a limit.
    fn encode(&mut self, keyframe: bool) -> Res<Coded> {
        // Mapping also tells NVENC that the picture is a new one.
        let mut map = Block::new(1544, version(4));
        map.put(16, self.session.input);
        self.session
            .call("MapInputResource", MAP_INPUT, map.ptr())
            .map_err(|e| e.on(self.lease.device()))?;
        let mapped: Handle = map.get(24);
        let packet = self.encode_mapped(mapped, map.get(32), keyframe);
        let unmapped = self.session.call("UnmapInputResource", UNMAP_INPUT, mapped);
        packet
            .and_then(|packet| unmapped.map(|()| packet))
            .map_err(|e| e.on(self.lease.device()))
    }

    fn set_rate(&mut self, rate: Rate) -> Res<bool> {
        let before = self.rate;
        set_rate(&mut self.preset, self.settings, rate);
        let mut change = Block::new(1824, version(1) | TOP);
        // `init` is a structure inside this one; it points to the new rate.
        change.0[1..1 + self.init.0.len()].copy_from_slice(&self.init.0);
        let result = self
            .session
            .call("ReconfigureEncoder", RECONFIGURE, change.ptr());
        if result.is_err() {
            set_rate(&mut self.preset, self.settings, before);
        } else {
            self.rate = rate;
        }
        result
            .map(|()| false)
            .map_err(|e| e.on(self.lease.device()))
    }

    fn settings(&self) -> Facts {
        let rate = PRESET_CONFIG + RATE;
        let number = |offset| self.preset.get::<u32>(rate + offset).to_string();
        let mut facts = match self.rate {
            Rate::Bitrate(_) => vec![
                ("rate control", "variable".into()),
                ("bitrate", number(20)),
                ("highest bitrate", number(24)),
                ("buffer in bits", number(28)),
            ],
            Rate::Quantiser(_) => vec![
                ("rate control", "constant quantiser".into()),
                ("quantiser", number(8)),
            ],
        };
        let speed = match self.settings.preset {
            Preset::Fast => "P1",
            Preset::Balanced => "P4",
            Preset::Quality => "P7",
        };
        facts.push(("preset", format!("{speed}, ultra low latency")));
        facts
    }
}

fn set_rate(preset: &mut Block, settings: Settings, rate: Rate) {
    let at = PRESET_CONFIG + RATE;
    match rate {
        // The average is the maximum: a limit, of which a quiet screen takes little.
        Rate::Bitrate(bitrate) => {
            preset.put(at + 4, VARIABLE_BITRATE);
            preset.put(at + 20, bitrate);
            preset.put(at + 24, bitrate);
            // A second's worth unless told otherwise, all of it there at the start.
            let buffer = settings.buffer_bits(bitrate).unwrap_or(bitrate as u64);
            let buffer = buffer.min(u32::MAX as u64) as u32;
            preset.put(at + 28, buffer);
            preset.put(at + 32, buffer);
        }
        Rate::Quantiser(quantiser) => {
            preset.put(at + 4, CONSTANT_QUANTISER);
            for picture_type in [8, 12, 16] {
                preset.put(at + picture_type, quantiser as u32);
            }
        }
    }
}
