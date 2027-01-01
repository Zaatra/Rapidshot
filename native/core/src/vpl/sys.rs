//! oneVPL's C API, as far as RapidShot uses it. Written by hand from the
//! published headers (github.com/intel/libvpl, MIT, Copyright Intel
//! Corporation); sizes are checked at compile time. `libvpl.dll`, Intel's
//! dispatcher, is loaded from System32, where Intel's driver puts it.
use std::ffi::c_void;
use std::mem::size_of;

use windows::core::{s, w};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
};

pub type Status = i32;
pub type Handle = *mut c_void;

pub const WRN_IN_EXECUTION: Status = 1;
pub const WRN_DEVICE_BUSY: Status = 2;
pub const WRN_PARTIAL_ACCELERATION: Status = 4;
pub const ERR_MORE_DATA: Status = -10;
pub const ERR_DEVICE_LOST: Status = -13;
pub const ERR_DEVICE_FAILED: Status = -17;
pub const ERR_GPU_HANG: Status = -21;
/// The two answers of a coding option.
pub const ON: u16 = 0x10;
pub const OFF: u16 = 0x20;

pub const fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*code)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FrameInfo {
    pub reserved: [u32; 4],
    pub channel_id: u16,
    pub bit_depth_luma: u16,
    pub bit_depth_chroma: u16,
    pub shift: u16,
    pub frame_id: [u16; 4],
    pub fourcc: u32,
    pub width: u16,
    pub height: u16,
    pub crop_x: u16,
    pub crop_y: u16,
    pub crop_w: u16,
    pub crop_h: u16,
    pub frame_rate_n: u32,
    pub frame_rate_d: u32,
    pub reserved3: u16,
    pub aspect_w: u16,
    pub aspect_h: u16,
    pub pic_struct: u16,
    pub chroma_format: u16,
    pub reserved2: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InfoMfx {
    pub reserved: [u32; 7],
    pub low_power: u16,
    pub brc_multiplier: u16,
    pub frame_info: FrameInfo,
    pub codec_id: u32,
    pub codec_profile: u16,
    pub codec_level: u16,
    pub num_thread: u16,
    pub target_usage: u16,
    pub gop_pic_size: u16,
    pub gop_ref_dist: u16,
    pub gop_opt_flag: u16,
    pub idr_interval: u16,
    pub rate_control: u16,
    pub initial_delay_kb: u16,
    pub buffer_size_kb: u16,
    pub target_kbps: u16,
    pub max_kbps: u16,
    pub num_slice: u16,
    pub num_ref_frame: u16,
    pub encoded_order: u16,
    /// The rest of the union with the video-processing parameters.
    pub vpp: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VideoParam {
    pub alloc_id: u32,
    pub reserved: [u32; 2],
    pub reserved3: u16,
    pub async_depth: u16,
    pub mfx: InfoMfx,
    pub protected: u16,
    pub io_pattern: u16,
    pub ext_param: *mut c_void,
    pub num_ext_param: u16,
    pub reserved2: u16,
}

#[repr(C)]
pub struct FrameData {
    pub ext_param: *mut c_void,
    pub num_ext_param: u16,
    pub reserved: [u16; 9],
    pub mem_type: u16,
    pub pitch_high: u16,
    pub time_stamp: u64,
    pub frame_order: u32,
    pub locked: u16,
    pub pitch: u16,
    pub planes: [*mut u8; 4],
    pub mem_id: Handle,
    pub corrupted: u16,
    pub data_flag: u16,
}

#[repr(C)]
pub struct Surface {
    pub interface: *mut SurfaceInterface,
    pub version: u16,
    pub reserved1: [u16; 3],
    pub info: FrameInfo,
    pub data: FrameData,
}

#[repr(C)]
pub struct SurfaceInterface {
    pub context: Handle,
    pub version: u16,
    pub reserved1: [u16; 3],
    pub add_ref: unsafe extern "C" fn(*mut Surface) -> Status,
    pub release: unsafe extern "C" fn(*mut Surface) -> Status,
    pub ref_counter: Handle,
    pub map: Handle,
    pub unmap: Handle,
    pub native_handle: unsafe extern "C" fn(*mut Surface, *mut Handle, *mut u32) -> Status,
}

#[repr(C)]
pub struct Bitstream {
    pub reserved: [u32; 6],
    pub decode_time_stamp: i64,
    pub time_stamp: u64,
    pub data: *mut u8,
    pub data_offset: u32,
    pub data_length: u32,
    pub max_length: u32,
    pub pic_struct: u16,
    pub frame_type: u16,
    pub data_flag: u16,
    pub reserved2: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Variant {
    pub version: u16,
    pub kind: u32,
    pub value: u64,
}

/// What an extension buffer starts with.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExtBuffer {
    pub id: u32,
    pub size: u32,
}

/// Per-frame control; only `frame_type` is used here.
#[repr(C)]
pub struct EncodeCtrl {
    pub header: ExtBuffer,
    pub reserved: [u32; 4],
    pub reserved1: u16,
    pub nal_unit_type: u16,
    pub skip_frame: u16,
    pub qp: u16,
    pub frame_type: u16,
    pub num_ext_param: u16,
    pub num_payload: u16,
    pub reserved2: u16,
    pub ext_param: *mut c_void,
    pub payload: *mut c_void,
}

/// What the numbers in the stream mean, for whoever decodes it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VideoSignalInfo {
    pub header: ExtBuffer,
    pub video_format: u16,
    pub full_range: u16,
    pub described: u16,
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
}

/// Only the two HRD answers are used.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CodingOption {
    pub header: ExtBuffer,
    pub before: [u16; 13],
    pub nal_hrd_conformance: u16,
    pub between: [u16; 13],
    pub vui_nal_hrd_parameters: u16,
}

/// `mfxExtCodingOption2`; only the quantiser limits are used: finest and coarsest, for
/// I, P and B frames.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CodingOption2 {
    pub header: ExtBuffer,
    pub before: [u16; 20],
    pub qp: [u8; 6],
    pub after: [u16; 7],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResetOption {
    pub header: ExtBuffer,
    pub start_new_sequence: u16,
    pub reserved: [u16; 11],
}

const _: () = assert!(size_of::<FrameInfo>() == 68);
const _: () = assert!(size_of::<InfoMfx>() == 168);
const _: () = assert!(size_of::<VideoParam>() == 208);
const _: () = assert!(size_of::<FrameData>() == 96);
const _: () = assert!(size_of::<Surface>() == 184);
const _: () = assert!(size_of::<Bitstream>() == 72);
const _: () = assert!(size_of::<Variant>() == 16);
const _: () = assert!(size_of::<EncodeCtrl>() == 56);
const _: () = assert!(size_of::<VideoSignalInfo>() == 20);
const _: () = assert!(size_of::<ResetOption>() == 32);
const _: () = assert!(size_of::<CodingOption>() == 64);
const _: () = assert!(size_of::<CodingOption2>() == 68);

macro_rules! entry_points {
    ($($field:ident: $symbol:literal, fn($($arg:ty),*) -> $ret:ty;)*) => {
        #[derive(Clone, Copy)]
        pub struct Vpl { $(pub $field: unsafe extern "C" fn($($arg),*) -> $ret,)* }
        impl Vpl {
            pub fn load() -> Result<Self, String> {
                let library = unsafe {
                    LoadLibraryExW(w!("libvpl.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
                }
                .map_err(|e| format!("no oneVPL dispatcher (libvpl.dll) in System32: {e}"))?;
                Ok(Self { $($field: unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn() -> isize,
                        unsafe extern "C" fn($($arg),*) -> $ret,
                    >(GetProcAddress(library, s!($symbol))
                        .ok_or(concat!("libvpl.dll has no ", $symbol))?)
                },)* })
            }
        }
    };
}

entry_points! {
    load_dispatcher: "MFXLoad", fn() -> Handle;
    unload: "MFXUnload", fn(Handle) -> ();
    create_config: "MFXCreateConfig", fn(Handle) -> Handle;
    set_filter: "MFXSetConfigFilterProperty", fn(Handle, *const u8, Variant) -> Status;
    create_session: "MFXCreateSession", fn(Handle, u32, *mut Handle) -> Status;
    close_session: "MFXClose", fn(Handle) -> Status;
    query_version: "MFXQueryVersion", fn(Handle, *mut u32) -> Status;
    set_handle: "MFXVideoCORE_SetHandle", fn(Handle, u32, Handle) -> Status;
    sync: "MFXVideoCORE_SyncOperation", fn(Handle, Handle, u32) -> Status;
    query: "MFXVideoENCODE_Query", fn(Handle, *mut VideoParam, *mut VideoParam) -> Status;
    init: "MFXVideoENCODE_Init", fn(Handle, *mut VideoParam) -> Status;
    get_param: "MFXVideoENCODE_GetVideoParam", fn(Handle, *mut VideoParam) -> Status;
    reset: "MFXVideoENCODE_Reset", fn(Handle, *mut VideoParam) -> Status;
    encode: "MFXVideoENCODE_EncodeFrameAsync",
        fn(Handle, *mut EncodeCtrl, *mut Surface, *mut Bitstream, *mut Handle) -> Status;
    close_encoder: "MFXVideoENCODE_Close", fn(Handle) -> Status;
    surface_for_encode: "MFXMemory_GetSurfaceForEncode", fn(Handle, *mut *mut Surface) -> Status;
}
