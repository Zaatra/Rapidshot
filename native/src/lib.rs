//! Native GPU interop shim for Rapidshot (Stage 6), and since 0.4.0 the Python
//! binding over `rapidshot-core`, where the implementation lives.
//!
//! Scope discipline matters here. Profiling showed the DXGI capture loop costs
//! ~0.003 ms/frame in Python binding overhead, so speed was never a reason to
//! move it, and the Python `Duplicator` is still the default. 0.4.0 adds a
//! native one (`DesktopDuplicator`, opt-in) for a different reason: the Rust
//! remote-support helper captures through `rapidshot-core`, and one
//! implementation is better than two that drift. What Python *cannot* do is hand a D3D11 texture to DirectML: ONNX Runtime's
//! `OrtDmlApi::CreateGPUAllocationFromD3DResource` has no Python binding, and
//! the `data_ptr()` of a DML `OrtValue` is a host-side opaque handle that cannot
//! be synthesised from a texture. That single gap is what this crate exists to
//! close — nothing else belongs here.
//!
//! What this crate does: receive the `ID3D11Texture2D` that
//! `frame.d3d11_texture` exposes, share it to a D3D12 device, and run a compute
//! shader that converts it to a linear NCHW float32 tensor resident on the
//! DirectML device. Callers bind that resource to ONNX Runtime themselves —
//! `output_resource_address` is the contract. Owning ORT's bindings would couple
//! this library to its ABI and release cadence for one optional feature.
//!
//! The diagnostics here (`probe_*`) exist because each answered a question that
//! changed the design, and would otherwise have to be rediscovered.

mod py_duplicator;
mod py_encoder;
mod py_frame_ring;
mod py_kernels;
mod py_picture_check;
mod py_pointer_overlay;
mod py_screen;
mod py_video_processor;

// The implementation lives in `rapidshot-core`; this crate is the binding.
use rapidshot_core::{converter12, cross_adapter, preprocess, preprocess12, wgc};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D11::{ID3D11Device, ID3D11Texture2D, D3D11_TEXTURE2D_DESC};

/// Hand a float tensor to Python as raw bytes rather than as a list.
///
/// Returning `Vec<f32>` makes PyO3 build a Python list — one heap-allocated
/// `float` object per element, so a 640×640 tensor produced 1,228,800 of them
/// per call. That cost *dominated* `pipeline.gpu_plus_readback`, the benchmark
/// whose entire purpose is to price the GPU→CPU round-trip: `np.asarray` over
/// the resulting list measured 21 ms on its own, against a 4.92 MB copy that
/// should cost a fraction of that (ROADMAP § 10).
///
/// Bytes are one memcpy, and `np.frombuffer` reinterprets them with no
/// per-element work. Callers get the same numbers with the measurement noise
/// removed.
fn floats_as_bytes<'py>(py: Python<'py>, data: &[f32]) -> Bound<'py, PyBytes> {
    // f32 has no padding or invalid bit patterns, so viewing it as bytes is
    // always well-defined; the length is taken from the slice rather than
    // recomputed, so it cannot disagree with the data.
    let raw = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    PyBytes::new(py, raw)
}

/// Human-readable name for the DXGI formats desktop duplication can produce.
fn format_name(format: u32) -> &'static str {
    match format {
        87 => "B8G8R8A8_UNORM",
        28 => "R8G8B8A8_UNORM",
        24 => "R10G10B10A2_UNORM",
        10 => "R16G16B16A16_FLOAT",
        _ => "other",
    }
}

/// Borrow a raw COM pointer as an `ID3D11Texture2D` and run `f` against it.
///
/// The Python side owns this reference for the lifetime of its `Frame`, and
/// releasing it here would corrupt that refcount — the precise failure mode
/// that stalled capture before Stage 1. `from_raw_borrowed` yields a reference
/// that does not run `Release` on drop.
///
/// This takes a closure rather than returning the reference because the
/// borrowed handle is tied to a local raw pointer; handing it back out would
/// let it outlive the value it borrows from.
/// Wait on an event from a `*_deferred` call with the interpreter released,
/// then close it. `None` means the GPU had already finished.
///
/// The GPU wait is most of a conversion -- 6.9 ms of `GpuConverter.process`
/// for 2560x1600 NV12 on an Intel UHD (2026-11-17) -- and holding the GIL
/// through it left another Python thread 36% of its idle progress.
fn wait_detached(py: Python<'_>, event: Option<windows::Win32::Foundation::HANDLE>) {
    if let Some(event) = event {
        let raw = event.0 as usize;
        py.detach(move || unsafe {
            let event = windows::Win32::Foundation::HANDLE(raw as *mut core::ffi::c_void);
            windows::Win32::System::Threading::WaitForSingleObject(
                event,
                windows::Win32::System::Threading::INFINITE,
            );
            let _ = windows::Win32::Foundation::CloseHandle(event);
        });
    }
}

/// `wait_detached` for a `Drop`, whose own wait would hold the interpreter: a
/// transfer queued behind a consumer that has yet to signal, from Python, then
/// never finished (reproduced 2026-12-29).
fn wait_before_drop(event: Option<windows::Win32::Foundation::HANDLE>) {
    if let Some(handle) = event {
        // None while Python shuts down: the drop waits, as it always did.
        if Python::try_attach(|py| wait_detached(py, event)).is_none() {
            let _ = unsafe { windows::Win32::Foundation::CloseHandle(handle) };
        }
    }
}

unsafe fn with_texture<T>(
    pointer: usize,
    f: impl FnOnce(&ID3D11Texture2D) -> PyResult<T>,
) -> PyResult<T> {
    if pointer == 0 {
        return Err(PyValueError::new_err(
            "texture pointer is null; the Frame was probably already released",
        ));
    }
    let raw = pointer as *mut core::ffi::c_void;
    let texture = ID3D11Texture2D::from_raw_borrowed(&raw).ok_or_else(|| {
        PyRuntimeError::new_err("could not interpret the pointer as an ID3D11Texture2D")
    })?;
    f(texture)
}

/// Read a texture's description.
unsafe fn texture_desc(pointer: usize) -> PyResult<D3D11_TEXTURE2D_DESC> {
    with_texture(pointer, |texture| {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        texture.GetDesc(&mut desc);
        Ok(desc)
    })
}

/// Read back an `ID3D11Texture2D`'s description.
///
/// Takes the integer address of the texture — obtained on the Python side from
/// a live `Frame` — and returns its dimensions, format and binding flags.
///
/// The caller must keep the `Frame` alive (i.e. call this inside the `with`
/// block); this borrows the texture and never releases it.
#[pyfunction]
fn describe_texture(py: Python<'_>, pointer: usize) -> PyResult<Py<PyDict>> {
    let desc = unsafe { texture_desc(pointer)? };

    let out = PyDict::new(py);
    out.set_item("width", desc.Width)?;
    out.set_item("height", desc.Height)?;
    out.set_item("mip_levels", desc.MipLevels)?;
    out.set_item("array_size", desc.ArraySize)?;
    out.set_item("format", desc.Format.0)?;
    out.set_item("format_name", format_name(desc.Format.0 as u32))?;
    out.set_item("sample_count", desc.SampleDesc.Count)?;
    out.set_item("usage", desc.Usage.0)?;
    out.set_item("bind_flags", desc.BindFlags)?;
    out.set_item("cpu_access_flags", desc.CPUAccessFlags)?;
    out.set_item("misc_flags", desc.MiscFlags)?;
    Ok(out.into())
}

/// Report whether the texture can be shared with another device (e.g. D3D12
/// for DirectML).
///
/// The duplicated desktop surface turns out to carry
/// `SHARED_NTHANDLE | SHARED_KEYEDMUTEX | RESTRICT_SHARED_RESOURCE`
/// (`misc_flags = 0x2900`), so it *is* shareable and opens on D3D12 directly —
/// no intermediate copy needed. That was not a given, hence this reporting every
/// flag by name rather than a single verdict.
#[pyfunction]
fn texture_sharing_info(py: Python<'_>, pointer: usize) -> PyResult<Py<PyDict>> {
    const SHARED: u32 = 0x2;
    const SHARED_KEYEDMUTEX: u32 = 0x100;
    const GDI_COMPATIBLE: u32 = 0x200;
    const SHARED_NTHANDLE: u32 = 0x800;
    const RESTRICTED_CONTENT: u32 = 0x1000;
    const RESTRICT_SHARED_RESOURCE: u32 = 0x2000;
    const RESTRICT_SHARED_RESOURCE_DRIVER: u32 = 0x4000;
    const GUARDED: u32 = 0x8000;

    let desc = unsafe { texture_desc(pointer)? };
    let misc = desc.MiscFlags;

    let out = PyDict::new(py);
    out.set_item("misc_flags", misc)?;
    out.set_item("shared", misc & SHARED != 0)?;
    out.set_item("shared_nthandle", misc & SHARED_NTHANDLE != 0)?;
    out.set_item("keyed_mutex", misc & SHARED_KEYEDMUTEX != 0)?;
    out.set_item("gdi_compatible", misc & GDI_COMPATIBLE != 0)?;
    out.set_item("restricted_content", misc & RESTRICTED_CONTENT != 0)?;
    out.set_item(
        "restrict_shared_resource",
        misc & RESTRICT_SHARED_RESOURCE != 0,
    )?;
    out.set_item(
        "restrict_shared_resource_driver",
        misc & RESTRICT_SHARED_RESOURCE_DRIVER != 0,
    )?;
    out.set_item("guarded", misc & GUARDED != 0)?;

    // Names of every flag actually set, so unexpected combinations are visible
    // rather than hidden behind a bitmask.
    let mut names: Vec<&str> = Vec::new();
    for (bit, name) in [
        (SHARED, "SHARED"),
        (SHARED_KEYEDMUTEX, "SHARED_KEYEDMUTEX"),
        (GDI_COMPATIBLE, "GDI_COMPATIBLE"),
        (SHARED_NTHANDLE, "SHARED_NTHANDLE"),
        (RESTRICTED_CONTENT, "RESTRICTED_CONTENT"),
        (RESTRICT_SHARED_RESOURCE, "RESTRICT_SHARED_RESOURCE"),
        (
            RESTRICT_SHARED_RESOURCE_DRIVER,
            "RESTRICT_SHARED_RESOURCE_DRIVER",
        ),
        (GUARDED, "GUARDED"),
    ] {
        if misc & bit != 0 {
            names.push(name);
        }
    }
    out.set_item("flags", names)?;

    // Whether the surface can be opened on another device at all. Being
    // shareable is necessary but not sufficient: RESTRICT_SHARED_RESOURCE
    // narrows who may open the handle, so this is a hint for the interop work
    // rather than a guarantee.
    let shareable = misc & (SHARED | SHARED_NTHANDLE) != 0;
    out.set_item("shareable", shareable)?;
    out.set_item("needs_intermediate_copy", !shareable)?;
    Ok(out.into())
}

/// Return the address of the `ID3D11Device` that owns a texture.
///
/// The DML interop has to run against the same device the capture used, so
/// being able to recover it from the texture avoids threading a second handle
/// through the Python API.
///
/// The address is **borrowed**: the `AddRef` from `GetDevice` is balanced by the
/// `Release` when this function returns. That is deliberate — leaking a
/// reference Python would never drop is worse — and the device stays alive
/// regardless, because both the texture and the Python-side `Device` hold their
/// own references. Do not use the address after the capture session is released.
#[pyfunction]
fn get_device_pointer(pointer: usize) -> PyResult<usize> {
    unsafe {
        with_texture(pointer, |texture| {
            let device: ID3D11Device = texture.GetDevice().map_err(|e| {
                PyRuntimeError::new_err(format!("texture reported no owning device: {e}"))
            })?;
            Ok(device.as_raw() as usize)
        })
    }
}

/// Probe whether the captured surface can be opened on a D3D12 device.
///
/// This is the question milestone 2 exists to answer. DirectML runs on D3D12,
/// so getting the duplicated desktop surface onto a D3D12 device is the
/// precondition for zero-copy inference. Milestone 1 found the surface already
/// carries `SHARED_NTHANDLE`, which suggests it can be opened directly rather
/// than staged through an intermediate copy — but it also carries
/// `RESTRICT_SHARED_RESOURCE`, which narrows who may open the handle, so this
/// has to be tested rather than assumed.
///
/// Every step reports separately: a failure here should say *which* part of the
/// chain broke, not just that the chain broke.
#[pyfunction]
fn probe_d3d12_sharing(py: Python<'_>, pointer: usize) -> PyResult<Py<PyDict>> {
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device, ID3D12Resource};
    use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice, IDXGIResource1};

    const DXGI_SHARED_RESOURCE_READ: u32 = 0x8000_0000;

    let out = PyDict::new(py);
    let mut shared_handle = HANDLE::default();

    let result: PyResult<()> = unsafe {
        with_texture(pointer, |texture| {
            // 1. The texture must expose IDXGIResource1 to produce an NT handle.
            let resource: IDXGIResource1 = match texture.cast() {
                Ok(r) => {
                    out.set_item("idxgiresource1", true)?;
                    r
                }
                Err(e) => {
                    out.set_item("idxgiresource1", false)?;
                    out.set_item("failed_at", "QueryInterface(IDXGIResource1)")?;
                    out.set_item("error", format!("{e}"))?;
                    return Ok(());
                }
            };

            // 2. Create the shared NT handle.
            shared_handle = match resource.CreateSharedHandle(None, DXGI_SHARED_RESOURCE_READ, None)
            {
                Ok(h) => {
                    out.set_item("create_shared_handle", true)?;
                    out.set_item("handle", h.0 as usize)?;
                    h
                }
                Err(e) => {
                    out.set_item("create_shared_handle", false)?;
                    out.set_item("failed_at", "IDXGIResource1::CreateSharedHandle")?;
                    out.set_item("error", format!("{e}"))?;
                    out.set_item(
                        "interpretation",
                        "The surface cannot produce an NT handle, so the interop \
                         must copy into an intermediate shared resource first.",
                    )?;
                    return Ok(());
                }
            };

            // 3. Find the adapter the capture device is on. DirectML has to run
            //    on the same adapter or the handle is meaningless.
            let d3d11_device: ID3D11Device = texture
                .GetDevice()
                .map_err(|e| PyRuntimeError::new_err(format!("GetDevice failed: {e}")))?;
            let dxgi_device: IDXGIDevice = d3d11_device
                .cast()
                .map_err(|e| PyRuntimeError::new_err(format!("cast to IDXGIDevice failed: {e}")))?;
            let adapter: IDXGIAdapter = match dxgi_device.GetAdapter() {
                Ok(a) => {
                    out.set_item("got_adapter", true)?;
                    a
                }
                Err(e) => {
                    out.set_item("got_adapter", false)?;
                    out.set_item("failed_at", "IDXGIDevice::GetAdapter")?;
                    out.set_item("error", format!("{e}"))?;
                    return Ok(());
                }
            };

            // 4. Create a D3D12 device on that same adapter.
            let mut d3d12: Option<ID3D12Device> = None;
            if let Err(e) = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d3d12) {
                out.set_item("d3d12_device", false)?;
                out.set_item("failed_at", "D3D12CreateDevice")?;
                out.set_item("error", format!("{e}"))?;
                out.set_item(
                    "interpretation",
                    "No D3D12 device on the capture adapter, so DirectML cannot \
                     run there at all.",
                )?;
                return Ok(());
            }
            let d3d12 = d3d12.expect("D3D12CreateDevice reported success");
            out.set_item("d3d12_device", true)?;

            // 5. The actual question: open the D3D11 surface on D3D12.
            let mut resource12: Option<ID3D12Resource> = None;
            match d3d12.OpenSharedHandle(shared_handle, &mut resource12) {
                Ok(()) => {
                    let resource12 = resource12.ok_or_else(|| {
                        PyRuntimeError::new_err(
                            "OpenSharedHandle reported success but returned nothing",
                        )
                    })?;
                    let desc = resource12.GetDesc();
                    out.set_item("open_on_d3d12", true)?;
                    out.set_item("d3d12_width", desc.Width)?;
                    out.set_item("d3d12_height", desc.Height)?;
                    out.set_item("d3d12_format", desc.Format.0)?;
                    out.set_item("zero_copy_possible", true)?;
                    out.set_item(
                        "interpretation",
                        "The captured surface opens directly on D3D12. DirectML \
                         can bind it without an intermediate copy.",
                    )?;
                }
                Err(e) => {
                    out.set_item("open_on_d3d12", false)?;
                    out.set_item("failed_at", "ID3D12Device::OpenSharedHandle")?;
                    out.set_item("error", format!("{e}"))?;
                    out.set_item("zero_copy_possible", false)?;
                    out.set_item(
                        "interpretation",
                        "Likely RESTRICT_SHARED_RESOURCE refusing a cross-API \
                         open. Fall back to copying the surface into an \
                         intermediate resource created with sharing flags we \
                         control -- still GPU-local, still far cheaper than the \
                         CPU round-trip.",
                    )?;
                }
            }
            Ok(())
        })
    };

    // The handle is ours; leaking one per probe would exhaust the process.
    if !shared_handle.is_invalid() {
        unsafe {
            let _ = CloseHandle(shared_handle);
        }
    }
    result?;
    Ok(out.into())
}

/// GPU preprocessor: captured texture -> NCHW float32 tensor, on the GPU.
///
/// Built once for a given output size and reused per frame, so steady-state
/// capture does no allocation. Replaces the staging read, colour conversion,
/// resize and normalisation that the CPU path spends ~8 ms/frame on at 1080p.
#[pyclass(name = "GpuPreprocessor")]
struct GpuPreprocessor {
    inner: Mutex<preprocess::Preprocessor>,
}

#[pymethods]
impl GpuPreprocessor {
    /// Build a preprocessor bound to the device that owns `texture_ptr`.
    ///
    /// Args:
    ///     texture_ptr: address of a live ID3D11Texture2D (from a Frame)
    ///     out_width / out_height: model input size; the shader resizes to this
    #[new]
    fn new(texture_ptr: usize, out_width: u32, out_height: u32) -> PyResult<Self> {
        if out_width == 0 || out_height == 0 {
            return Err(PyValueError::new_err("output dimensions must be non-zero"));
        }
        let device = unsafe {
            with_texture(texture_ptr, |texture| {
                texture.GetDevice().map_err(|e| {
                    PyRuntimeError::new_err(format!("could not get the capture device: {e}"))
                })
            })?
        };
        let inner = preprocess::Preprocessor::new(device, out_width, out_height)
            .map_err(|e| PyRuntimeError::new_err(format!("preprocessor setup failed: {e}")))?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Convert one frame. Stays entirely on the GPU.
    ///
    /// Args:
    ///     texture_ptr: address of a live ID3D11Texture2D
    ///     scale / bias: applied as `value * scale + bias` after the 0..1 fetch.
    ///         Defaults give 0..1; pass scale=2.0, bias=-1.0 for -1..1.
    ///     bgr: emit BGR channel order instead of RGB
    ///     crop: `(x, y, width, height)` in texels of the texture, keyword-only;
    ///         `None` is the whole texture. The Python wrapper passes a frame's
    ///         region; a raw caller that omits it converts the whole texture.
    #[pyo3(signature = (texture_ptr, scale=1.0, bias=0.0, bgr=false, *, crop=None))]
    fn process(
        &self,
        texture_ptr: usize,
        scale: f32,
        bias: f32,
        bgr: bool,
        crop: Option<(u32, u32, u32, u32)>,
    ) -> PyResult<()> {
        let inner = self.inner.lock().map_err(|_| {
            PyRuntimeError::new_err("preprocessor lock poisoned by an earlier panic")
        })?;
        let crop = crop.map(|(x, y, width, height)| converter12::Crop {
            x,
            y,
            width,
            height,
        });
        unsafe {
            with_texture(texture_ptr, |texture| {
                inner
                    .dispatch(texture, scale, bias, if bgr { 1 } else { 0 }, crop)
                    .map_err(|e| PyRuntimeError::new_err(format!("dispatch failed: {e}")))
            })
        }
    }

    /// Copy the tensor back to the CPU as a flat NCHW float list.
    ///
    /// Verification and debugging only — reading back reintroduces exactly the
    /// CPU round-trip this path exists to avoid.
    fn read_back<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.inner.lock().map_err(|_| {
            PyRuntimeError::new_err("preprocessor lock poisoned by an earlier panic")
        })?;
        let data = inner
            .read_back()
            .map_err(|e| PyRuntimeError::new_err(format!("readback failed: {e}")))?;
        Ok(floats_as_bytes(py, &data))
    }

    /// Shape of the produced tensor, as (1, 3, H, W).
    #[getter]
    fn shape(&self) -> PyResult<(u32, u32, u32, u32)> {
        let inner = self.inner.lock().map_err(|_| {
            PyRuntimeError::new_err("preprocessor lock poisoned by an earlier panic")
        })?;
        Ok((1, 3, inner.out_height, inner.out_width))
    }

    /// Address of the GPU output buffer, for milestone 3b's DirectML binding.
    #[getter]
    fn output_buffer_address(&self) -> PyResult<usize> {
        let inner = self.inner.lock().map_err(|_| {
            PyRuntimeError::new_err("preprocessor lock poisoned by an earlier panic")
        })?;
        Ok(inner.output_buffer_address())
    }
}

/// Check that ONNX Runtime can be reached from the native shim.
///
/// This is the safe half of the DirectML binding. `OrtApiBase` has exactly two
/// members and its layout is fixed forever, so traversing it carries no risk —
/// unlike `OrtApi`, which has hundreds of function pointers and would need the
/// header to index correctly.
///
/// Loading the DLL by name at runtime (rather than linking against it) keeps
/// ONNX Runtime an optional dependency: users who never do GPU inference are not
/// asked to install it.
#[pyfunction]
#[pyo3(signature = (dll_path=None))]
fn probe_onnxruntime(py: Python<'_>, dll_path: Option<String>) -> PyResult<Py<PyDict>> {
    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    /// The two-member root of the ONNX Runtime C API. Stable by contract.
    #[repr(C)]
    struct OrtApiBase {
        get_api: Option<unsafe extern "system" fn(u32) -> *const std::ffi::c_void>,
        get_version_string: Option<unsafe extern "system" fn() -> *const i8>,
    }

    let out = PyDict::new(py);
    let name = dll_path.unwrap_or_else(|| "onnxruntime.dll".to_string());
    out.set_item("dll", &name)?;

    let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    let module = match unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) } {
        Ok(m) => m,
        Err(e) => {
            out.set_item("loaded", false)?;
            out.set_item("error", format!("{e}"))?;
            out.set_item(
                "hint",
                "onnxruntime.dll was not found on the DLL search path. It ships \
                 with the onnxruntime Python package; add that package's \
                 directory to PATH, or pass an explicit path.",
            )?;
            return Ok(out.into());
        }
    };
    out.set_item("loaded", true)?;

    let symbol = unsafe { GetProcAddress(module, PCSTR(c"OrtGetApiBase".as_ptr().cast())) };
    let Some(symbol) = symbol else {
        out.set_item("ort_get_api_base", false)?;
        unsafe {
            let _ = FreeLibrary(module);
        }
        return Ok(out.into());
    };
    out.set_item("ort_get_api_base", true)?;

    let get_api_base: unsafe extern "system" fn() -> *const OrtApiBase =
        unsafe { std::mem::transmute(symbol) };
    let base = unsafe { get_api_base() };
    if base.is_null() {
        out.set_item("api_base", false)?;
        unsafe {
            let _ = FreeLibrary(module);
        }
        return Ok(out.into());
    }
    out.set_item("api_base", true)?;

    unsafe {
        if let Some(get_version) = (*base).get_version_string {
            let ptr = get_version();
            if !ptr.is_null() {
                let text = std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned();
                out.set_item("version", text)?;
            }
        }
        // Probe which API versions this runtime supports. GetApi returns null
        // for versions it does not implement, so this is a safe query — and it
        // is what makes a pinned struct layout safe: the C API is append-only,
        // so requesting version N guarantees N's layout for members up to N.
        let mut supported: Vec<u32> = Vec::new();
        if let Some(get_api) = (*base).get_api {
            for version in 1..=25u32 {
                if !get_api(version).is_null() {
                    supported.push(version);
                }
            }
        }
        out.set_item("max_api_version", supported.last().copied().unwrap_or(0))?;
        out.set_item("supported_api_versions", supported)?;
        let _ = FreeLibrary(module);
    }
    Ok(out.into())
}

/// GPU preprocessor running on D3D12, where DirectML can reach the output.
///
/// Functionally identical to `GpuPreprocessor`, but the tensor lands in a D3D12
/// `DEFAULT`-heap buffer on the DirectML device instead of a D3D11 buffer that
/// `TensorTransfer` — ordering B from ROADMAP § 6.1, finally selectable.
///
/// `CrossAdapterTransfer` moves the frame and converts on arrival (ordering
/// A). This converts first and moves the result, which § 6.1 measured as the
/// winner at every size at 2560×1600 and up to 640² FP16 at 1080p — but which
/// nothing could actually *do*, because the converter writes a buffer and
/// `CrossAdapterTransfer` takes a texture.
///
/// Built from a `GpuConverter12`, whose dtype decides what crosses.
#[pyclass(name = "TensorTransfer")]
struct TensorTransfer {
    inner: Mutex<cross_adapter::TensorTransfer>,
}

#[pymethods]
impl TensorTransfer {
    #[new]
    fn new(converter: &GpuConverter12) -> PyResult<Self> {
        let source = converter
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        let inner = cross_adapter::TensorTransfer::new(&source)
            .map_err(|e| PyRuntimeError::new_err(format!("tensor transfer setup failed: {e}")))?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Copy the converter's current output to the destination adapter.
    ///
    /// Call `process()` first: this moves whatever is in the buffer, and a
    /// buffer never written is zeros rather than an error.
    fn transfer(&self, converter: &GpuConverter12) -> PyResult<()> {
        let _in_use = converter.begin()?;
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        let source = converter
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        inner
            .transfer(&source)
            .map_err(|e| PyRuntimeError::new_err(format!("tensor transfer failed: {e}")))
    }

    /// Destination-side bytes. Verification only.
    fn read_back_destination<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        let data = inner
            .read_back_destination()
            .map_err(|e| PyRuntimeError::new_err(format!("destination readback failed: {e}")))?;
        Ok(PyBytes::new(py, &data))
    }

    #[getter]
    fn source(&self) -> PyResult<String> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        Ok(inner.source().to_string())
    }

    #[getter]
    fn destination(&self) -> PyResult<String> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        Ok(inner.destination().to_string())
    }

    #[getter]
    fn destination_is_software(&self) -> PyResult<bool> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        Ok(inner.destination_is_software())
    }

    #[getter]
    fn total_bytes(&self) -> PyResult<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        Ok(inner.total_bytes())
    }

    #[getter]
    fn shared_destination_handle(&self) -> PyResult<isize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        Ok(inner.shared_destination_handle())
    }

    #[getter]
    fn destination_resource_address(&self) -> PyResult<usize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        Ok(inner.destination_resource_address())
    }

    fn destination_luid<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("transfer lock poisoned"))?;
        Ok(PyBytes::new(py, &inner.destination_luid()))
    }
}

/// One number for all three colours, or red, green and blue.
#[derive(FromPyObject)]
enum PerColour {
    One(f32),
    Rgb(f32, f32, f32),
}

impl PerColour {
    fn rgb(&self) -> [f32; 3] {
        match *self {
            Self::One(value) => [value; 3],
            Self::Rgb(red, green, blue) => [red, green, blue],
        }
    }
}

/// `GpuConverter12` — the 2.6 transform path (ROADMAP § 7.2).
///
/// Separate from `GpuPreprocessor12` on purpose; `converter12.rs` explains
/// why at length. The short version: bilinear changes the numbers that
/// `tests/test_gpu_preprocess.py` pins, and an A/B that cannot say which
/// sampling it timed is not a measurement.
///
/// `sampling` is `"nearest"` or `"bilinear"`. `dtype` is `"float32"`,
/// `"float16"` or `"bgra8"` — the last being a *resized frame* rather than a
/// tensor, which is the cheap payload § 6.1's ordering question needs.
///
/// `pad` makes it a letterbox: every `process` then says with `targets` which
/// part of the output each region fills, and the rest holds `pad`, an RGB
/// display value in 0..1. The Python layer decides the rectangles, because
/// mapping a model's boxes back needs the same numbers.
#[pyclass(name = "GpuConverter12")]
struct GpuConverter12 {
    inner: Mutex<converter12::Converter12>,
    /// Held by a call for as long as it uses the output or the readback buffer,
    /// which is longer than it holds `inner`: the GPU wait runs without it.
    busy: AtomicBool,
}

impl Drop for GpuConverter12 {
    fn drop(&mut self) {
        if let Ok(inner) = self.inner.get_mut() {
            wait_before_drop(inner.unfinished().ok().flatten());
        }
    }
}

/// One call's use of a converter; see `GpuConverter12::busy`.
struct InUse<'a>(&'a AtomicBool);

impl Drop for InUse<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl GpuConverter12 {
    /// Refused rather than queued: the second call would overwrite the output
    /// the first is about to hand to its caller.
    fn begin(&self) -> PyResult<InUse<'_>> {
        if self.busy.swap(true, Ordering::Acquire) {
            return Err(PyRuntimeError::new_err(
                "this converter is in use on another thread; any thread may use it, but one \
                 at a time",
            ));
        }
        Ok(InUse(&self.busy))
    }
}

#[pymethods]
impl GpuConverter12 {
    #[new]
    #[pyo3(signature = (
        texture_ptr, out_width, out_height, *,
        sampling="bilinear", dtype="float32", matrix="bt709", full_range=false, batch=1,
        layout=None, pad=None, watch_changes=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        texture_ptr: usize,
        out_width: u32,
        out_height: u32,
        sampling: &str,
        dtype: &str,
        matrix: &str,
        full_range: bool,
        batch: u32,
        layout: Option<&str>,
        pad: Option<(f32, f32, f32)>,
        watch_changes: bool,
    ) -> PyResult<Self> {
        let sampling = match sampling {
            "nearest" => converter12::Sampling::Nearest,
            "bilinear" => converter12::Sampling::Bilinear,
            other => {
                return Err(PyValueError::new_err(format!(
                    "sampling must be 'nearest' or 'bilinear', got {other:?}"
                )))
            }
        };
        // `layout` chooses between the two float layouts. Omitted, it is each
        // dtype's own layout -- NCHW for floats, as before `layout` existed, so
        // existing callers are unaffected. The other outputs have exactly one
        // layout each, so an explicit mismatch is refused rather than ignored.
        use converter12::OutputFormat as F;
        let format = match (dtype, layout) {
            ("float32", None | Some("nchw")) => F::Fp32Nchw,
            ("float32", Some("nhwc")) => F::Fp32Nhwc,
            ("float16", None | Some("nchw")) => F::Fp16Nchw,
            ("float16", Some("nhwc")) => F::Fp16Nhwc,
            ("bgra8", None | Some("nhwc")) => F::Bgra8Nhwc,
            ("nv12", None) => F::Nv12,
            // The same bytes as `nv12`, in a DXGI_FORMAT_NV12 texture on the
            // capture device, by a different kernel: 1.82 against 9.69 ms p50
            // at 2560x1600 on an Intel UHD (2026-11-17, `nv12_routes`).
            ("nv12_texture", None) => F::Nv12Texture,
            ("p010", None) => F::P010,
            ("float32" | "float16" | "bgra8" | "nv12" | "nv12_texture" | "p010", Some(other)) => {
                return Err(PyValueError::new_err(format!(
                    "layout {other:?} is not available for dtype {dtype:?}: float32 and \
                     float16 take 'nchw' or 'nhwc', bgra8 is 'nhwc', nv12/p010 take none"
                )))
            }
            (other, _) => {
                return Err(PyValueError::new_err(format!(
                    "dtype must be 'float32', 'float16', 'bgra8', 'nv12' or 'p010', got {other:?}"
                )))
            }
        };
        let yuv = converter12::YuvOptions {
            matrix: match matrix {
                "bt709" => converter12::Matrix::Bt709,
                "bt601" => converter12::Matrix::Bt601,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "matrix must be 'bt709' or 'bt601', got {other:?}"
                    )))
                }
            },
            full_range,
        };
        let inner = unsafe {
            with_texture(texture_ptr, |texture| {
                converter12::Converter12::new(
                    texture,
                    out_width,
                    out_height,
                    sampling,
                    format,
                    yuv,
                    batch,
                    pad.map(|(r, g, b)| [r, g, b]),
                )
                .and_then(|mut converter| {
                    if watch_changes {
                        converter.watch_changes()?;
                    }
                    Ok(converter)
                })
                .map_err(|e| py_frame_ring::error("D3D12 converter setup failed", e))
            })?
        };
        Ok(Self {
            inner: Mutex::new(inner),
            busy: AtomicBool::new(false),
        })
    }

    /// `scale`/`bias` are ignored for `dtype="bgra8"`, which reproduces the
    /// captured pixels rather than normalising them. Each is one number, or
    /// `(red, green, blue)`, whatever `bgr` is. `value * scale + bias` of 0..1.
    ///
    /// `crop` is one `(x, y, width, height)` and `regions` a list of them, in
    /// texels of the captured surface — *not* frame coordinates; the Python
    /// layer translates a frame's region. Give at most one of the two. All
    /// regions run in one dispatch, into slots `0..len(regions)`.
    ///
    /// `rotation` is the display's, in degrees: the result is upright, and `crop`
    /// and `regions` are of the upright picture.
    ///
    /// `tone_map` is `None` for a frame used as it is, or `"clip"` /
    /// `"max_rgb"` for linear scRGB to be brought into sRGB first, with
    /// `sdr_white` the display's SDR white in scRGB units (`nits / 80`). It is
    /// per call because whether a frame is linear is per frame; the Python
    /// layer decides from `Frame.color_space`.
    #[pyo3(signature = (
        texture_ptr, scale=PerColour::One(1.0), bias=PerColour::One(0.0), bgr=false, *, source_id=0, crop=None, regions=None,
        tone_map=None, sdr_white=1.0, lease=None, wait=true, targets=None, rotation=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn process(
        &self,
        py: Python<'_>,
        texture_ptr: usize,
        scale: PerColour,
        bias: PerColour,
        bgr: bool,
        source_id: u64,
        crop: Option<(u32, u32, u32, u32)>,
        regions: Option<Vec<(u32, u32, u32, u32)>>,
        tone_map: Option<&str>,
        sdr_white: f32,
        lease: Option<PyRef<'_, py_frame_ring::PyRingLease>>,
        wait: bool,
        targets: Option<Vec<(u32, u32, u32, u32)>>,
        rotation: u32,
    ) -> PyResult<()> {
        if !matches!(rotation, 0 | 90 | 180 | 270) {
            return Err(PyValueError::new_err(format!(
                "rotation must be 0, 90, 180 or 270, got {rotation}"
            )));
        }
        if lease.is_none() && !wait {
            // Nothing would keep the captured surface as it is until then.
            return Err(PyValueError::new_err("wait=False needs a lease"));
        }
        let _in_use = self.begin()?;
        // Work a call with wait=False left running, before taking the lock.
        let unfinished = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?
            .unfinished()
            .map_err(|e| PyRuntimeError::new_err(format!("D3D12 fence failed: {e}")))?;
        wait_detached(py, unfinished);
        let tone_map = match tone_map {
            None => converter12::ToneMap::None,
            Some("clip") => converter12::ToneMap::Clip { sdr_white },
            Some("max_rgb") => converter12::ToneMap::MaxRgb { sdr_white },
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "tone_map must be None, 'clip' or 'max_rgb', got {other:?}"
                )))
            }
        };
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        let to_crops = |rects: Vec<(u32, u32, u32, u32)>| -> Vec<converter12::Crop> {
            rects
                .into_iter()
                .map(|(x, y, width, height)| converter12::Crop {
                    x,
                    y,
                    width,
                    height,
                })
                .collect()
        };
        let targets = to_crops(targets.unwrap_or_default());
        let rects = to_crops(match (crop, regions) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("give crop or regions, not both"))
            }
            (Some(one), None) => vec![one],
            (None, Some(many)) => {
                if many.is_empty() {
                    return Err(PyValueError::new_err("regions must not be empty"));
                }
                many
            }
            (None, None) => Vec::new(),
        });
        // Submit under the lock, then drop it before waiting: the wait runs
        // with the interpreter released, and a thread holding the GIL while
        // blocked on this lock would otherwise deadlock against it.
        let turns = rotation / 90;
        let channel_order = if bgr { 1 } else { 0 };
        let (scale, bias) = (scale.rgb(), bias.rgb());
        let armed = if let Some(lease) = lease {
            // The texture is the lease's, and its ring is what identifies it.
            inner
                .process_leased(
                    &lease.lease,
                    scale,
                    bias,
                    channel_order,
                    tone_map,
                    turns,
                    &rects,
                    &targets,
                    wait,
                )
                .map_err(|e| py_frame_ring::error("D3D12 dispatch failed", e))
        } else {
            unsafe {
                with_texture(texture_ptr, |texture| {
                    inner
                        .process_deferred(
                            texture,
                            source_id,
                            scale,
                            bias,
                            channel_order,
                            tone_map,
                            turns,
                            &rects,
                            &targets,
                        )
                        .map_err(|e| py_frame_ring::error("D3D12 dispatch failed", e))
                })
            }
        }?;
        drop(inner);
        wait_detached(py, armed);
        Ok(())
    }

    /// Raw output bytes. Interpret with the `dtype` and `shape` properties.
    /// Verification only — production keeps the result on the GPU.
    fn read_back<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let _in_use = self.begin()?;
        let lock = || {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))
        };
        let failed = |e: windows::core::Error| {
            PyRuntimeError::new_err(format!("D3D12 readback failed: {e}"))
        };
        let deferred = lock()?.read_back_deferred().map_err(failed)?;
        let data = match deferred {
            // Texture output reads back on a copy queue of its own.
            None => lock()?.read_back().map_err(failed)?,
            Some(event) => {
                wait_detached(py, event);
                lock()?.finish_read_back().map_err(failed)?
            }
        };
        Ok(PyBytes::new(py, &data))
    }

    /// Whether the last `process` wrote anything else than the one before; `None`
    /// without `watch_changes`. Decided on the GPU.
    #[getter]
    fn changed(&self, py: Python<'_>) -> PyResult<Option<bool>> {
        let _in_use = self.begin()?;
        let lock = || {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))
        };
        let unfinished = lock()?
            .unfinished()
            .map_err(|e| PyRuntimeError::new_err(format!("D3D12 fence failed: {e}")))?;
        wait_detached(py, unfinished);
        let changed = lock()?.changed();
        Ok(changed)
    }

    #[getter]
    fn shape(&self) -> PyResult<Vec<u32>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        let (w, h, n) = (inner.out_width, inner.out_height, inner.batch);
        // The leading dimension is the buffer's capacity. How many slots the
        // last call filled is the Python layer's to report.
        Ok(match inner.format {
            converter12::OutputFormat::Bgra8Nhwc => vec![n, h, w, 4],
            converter12::OutputFormat::Fp32Nhwc | converter12::OutputFormat::Fp16Nhwc => {
                vec![n, h, w, 3]
            }
            // The conventional array form of a 4:2:0 frame (OpenCV, FFmpeg):
            // the Y plane's H rows, then H/2 rows of interleaved chroma.
            converter12::OutputFormat::Nv12
            | converter12::OutputFormat::P010
            | converter12::OutputFormat::Nv12Texture => {
                vec![h * 3 / 2, w]
            }
            _ => vec![n, 3, h, w],
        })
    }

    /// Most regions one `process` call can convert.
    #[getter]
    fn batch(&self) -> PyResult<u32> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(inner.batch)
    }

    #[getter]
    fn dtype(&self) -> PyResult<&'static str> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(match inner.format {
            converter12::OutputFormat::Fp32Nchw | converter12::OutputFormat::Fp32Nhwc => "float32",
            converter12::OutputFormat::Fp16Nchw | converter12::OutputFormat::Fp16Nhwc => "float16",
            converter12::OutputFormat::Bgra8Nhwc => "uint8",
            converter12::OutputFormat::Nv12 | converter12::OutputFormat::Nv12Texture => "uint8",
            converter12::OutputFormat::P010 => "uint16",
        })
    }

    /// `(matrix, full_range)` the YUV outputs quantise with. Reported for every
    /// output so a caller never has to know which ones ignore it.
    #[getter]
    fn yuv(&self) -> PyResult<(&'static str, bool)> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        let matrix = match inner.yuv.matrix {
            converter12::Matrix::Bt709 => "bt709",
            converter12::Matrix::Bt601 => "bt601",
        };
        Ok((matrix, inner.yuv.full_range))
    }

    /// `"nv12"`, `"p010"`, or `None` for the tensor and BGRA outputs, which
    /// `dtype` already describes.
    /// `nv12_texture` only: the address of the `ID3D11Texture2D` (NV12) on the
    /// capture device that `process` wrote, for an encoder there. Borrowed:
    /// valid while this converter lives, until the next `process`.
    #[getter]
    fn output_texture_address(&self) -> PyResult<usize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        inner
            .output_texture()
            .map(|texture| texture.as_raw() as usize)
            .ok_or_else(|| PyRuntimeError::new_err("output_texture_address needs nv12_texture"))
    }

    #[getter]
    fn pixel_format(&self) -> PyResult<Option<&'static str>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(match inner.format {
            converter12::OutputFormat::Nv12 => Some("nv12"),
            converter12::OutputFormat::Nv12Texture => Some("nv12_texture"),
            converter12::OutputFormat::P010 => Some("p010"),
            _ => None,
        })
    }

    /// Name of the captured surface's DXGI format, or "none" before the first
    /// frame. An HDR desktop and an SDR one are otherwise indistinguishable
    /// from the output, so this is how a caller finds out which it got.
    #[getter]
    fn source_format(&self) -> PyResult<&'static str> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(inner.source_format())
    }

    #[getter]
    fn sampling(&self) -> PyResult<&'static str> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(match inner.sampling {
            converter12::Sampling::Nearest => "nearest",
            converter12::Sampling::Bilinear => "bilinear",
        })
    }

    #[getter]
    fn shared_output_handle(&self) -> PyResult<isize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(inner.shared_output_handle())
    }

    #[getter]
    fn output_byte_size(&self) -> PyResult<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(inner.output_byte_size())
    }

    #[getter]
    fn output_resource_address(&self) -> PyResult<usize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(inner.output_resource_address())
    }

    #[getter]
    fn output_gpu_address(&self) -> PyResult<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(inner.output_gpu_address())
    }

    fn adapter_luid<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("converter lock poisoned"))?;
        Ok(PyBytes::new(py, &inner.adapter_luid()))
    }
}

/// can never get there — D3D11 shares only 2D textures, never buffers.
#[pyclass(name = "GpuPreprocessor12")]
struct GpuPreprocessor12 {
    inner: Mutex<preprocess12::Preprocessor12>,
}

#[pymethods]
impl GpuPreprocessor12 {
    #[new]
    fn new(texture_ptr: usize, out_width: u32, out_height: u32) -> PyResult<Self> {
        if out_width == 0 || out_height == 0 {
            return Err(PyValueError::new_err("output dimensions must be non-zero"));
        }
        let inner = unsafe {
            with_texture(texture_ptr, |texture| {
                preprocess12::Preprocessor12::new(texture, out_width, out_height).map_err(|e| {
                    PyRuntimeError::new_err(format!("D3D12 preprocessor setup failed: {e}"))
                })
            })?
        };
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    // `source_id` is keyword-only and last: inserting it among the positional
    // parameters silently repurposed existing callers' `scale` as the id, which
    // broke `benchmarks/cross_adapter_ordering.py` with a TypeError. A new
    // optional argument must not move the ones already in use.
    //
    // `crop` is `(x, y, width, height)` in texels of the surface, keyword-only
    // for the same reason. The Python wrapper passes the frame's region; a raw
    // caller that omits it converts the whole surface, as before.
    #[pyo3(signature = (texture_ptr, scale=1.0, bias=0.0, bgr=false, *, source_id=0, crop=None))]
    fn process(
        &self,
        texture_ptr: usize,
        scale: f32,
        bias: f32,
        bgr: bool,
        source_id: u64,
        crop: Option<(u32, u32, u32, u32)>,
    ) -> PyResult<()> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        let crop = crop.map(|(x, y, width, height)| converter12::Crop {
            x,
            y,
            width,
            height,
        });
        unsafe {
            with_texture(texture_ptr, |texture| {
                inner
                    .process(
                        texture,
                        source_id,
                        scale,
                        bias,
                        if bgr { 1 } else { 0 },
                        crop,
                    )
                    .map_err(|e| PyRuntimeError::new_err(format!("D3D12 dispatch failed: {e}")))
            })
        }
    }

    /// Copy the tensor back to the CPU as **raw float32 bytes**, not a list.
    ///
    /// `np.frombuffer(..., dtype=np.float32)` reinterprets them; the shape is
    /// `(1, 3, H, W)`. Bytes rather than a `Vec<f32>` because PyO3 turns the
    /// latter into one Python float per element — 1.2M for a 640×640 tensor,
    /// which dominated the benchmark meant to price the readback.
    ///
    /// Verification only — doing this in production reintroduces the
    /// round-trip the whole path exists to avoid.
    fn read_back<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        let data = inner
            .read_back()
            .map_err(|e| PyRuntimeError::new_err(format!("D3D12 readback failed: {e}")))?;
        Ok(floats_as_bytes(py, &data))
    }

    #[getter]
    fn shape(&self) -> PyResult<(u32, u32, u32, u32)> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        Ok((1, 3, inner.out_height, inner.out_width))
    }

    /// Break the per-dispatch cost into phases. Diagnostic only.
    ///
    /// Returns microseconds per phase over `iterations` runs, each as both a
    /// minimum and a median.
    ///
    /// `wait` is the fence, and it is the only phase that could be removed
    /// without changing what `process` promises — so it is the one worth
    /// sizing before anyone tries. **Read its median, not its minimum**: the
    /// wait is bimodal, clearing instantly whenever the GPU already finished,
    /// so its minimum reports ~0 and describes nothing a caller experiences.
    #[pyo3(signature = (texture_ptr, iterations=200, *, source_id=0))]
    fn probe_dispatch_phases<'py>(
        &self,
        py: Python<'py>,
        texture_ptr: usize,
        iterations: u32,
        source_id: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        let phases = unsafe {
            with_texture(texture_ptr, |texture| {
                inner
                    .probe_dispatch_phases(texture, source_id, iterations)
                    .map_err(|e| PyRuntimeError::new_err(format!("probe failed: {e}")))
            })?
        };
        drop(inner); // before any Python object is made; see `probe_shared_handles`
        let out = PyDict::new(py);
        for (name, (min, median)) in ["record", "submit", "signal", "wait"]
            .iter()
            .zip(phases.iter())
        {
            out.set_item(format!("{name}_us_min"), *min)?;
            out.set_item(format!("{name}_us_p50"), *median)?;
        }
        out.set_item(
            "total_us_p50",
            phases.iter().map(|(_, median)| median).sum::<f64>(),
        )?;
        Ok(out)
    }

    /// Shared NT handle for the output tensor, as an integer.
    ///
    /// This is what CUDA's `cudaImportExternalMemory` takes with
    /// `cudaExternalMemoryHandleTypeD3D12Resource`, and what a second D3D12
    /// device would pass to `OpenSharedHandle`. Without it a GPU consumer
    /// outside this device has no route to the tensor at all.
    ///
    /// **Borrowed, not owned.** Closed when this preprocessor is dropped;
    /// importing APIs reference the handle rather than taking ownership, so
    /// callers must not close it and must not use it afterwards.
    #[getter]
    fn shared_output_handle(&self) -> PyResult<isize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        Ok(inner.shared_output_handle())
    }

    /// Address of the capture texture currently cached, or 0. Diagnostic:
    /// lets a test assert the cache re-keyed rather than infer it.
    #[getter]
    fn cached_texture_address(&self) -> PyResult<usize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        Ok(inner.cached_texture_address())
    }

    /// Size of the output tensor in bytes — what an importer must map.
    #[getter]
    fn output_byte_size(&self) -> PyResult<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        Ok(inner.output_byte_size())
    }

    /// LUID of the adapter holding the tensor, as 8 little-endian bytes.
    ///
    /// Compare against `cuDeviceGetLuid` to find the CUDA device that can
    /// import this tensor — or to discover that none can, which is the normal
    /// case on a hybrid laptop capturing on the iGPU. Counting CUDA devices
    /// does not detect that: there is exactly one, and it is the wrong one.
    #[getter]
    fn adapter_luid<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        Ok(PyBytes::new(py, &inner.adapter_luid()))
    }

    /// Address of the `ID3D12Resource` holding the tensor. This is what
    /// `OrtDmlApi::CreateGPUAllocationFromD3DResource` will take.
    #[getter]
    fn output_resource_address(&self) -> PyResult<usize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        Ok(inner.output_resource_address())
    }

    /// GPU virtual address of the output buffer.
    #[getter]
    fn output_gpu_address(&self) -> PyResult<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("preprocessor lock poisoned"))?;
        Ok(inner.output_gpu_address())
    }
}

/// Moves a captured frame to a second GPU (ROADMAP.md § 6.1).
///
/// On a hybrid laptop Desktop Duplication only runs against the adapter driving
/// the display, so a GPU-resident frame lands on the iGPU while the caller's
/// model lives on the dGPU. This carries it across, via a shared cross-adapter
/// heap, without a CPU round-trip.
///
/// Build one per capture session and reuse it: the heap and both placed
/// resources are allocated in the constructor, so only the copy is per-frame.
#[pyclass(name = "CrossAdapterTransfer")]
struct CrossAdapterTransfer {
    inner: Mutex<cross_adapter::CrossAdapterTransfer>,
}

impl Drop for CrossAdapterTransfer {
    fn drop(&mut self) {
        if let Ok(inner) = self.inner.get_mut() {
            // A quarantined copy may never finish, and is not waited for.
            if !inner.submission_quarantined() {
                let submitted = inner.shared_fence_submitted();
                let event = inner.arm_shared_fence_wait(submitted).ok().flatten();
                wait_before_drop(
                    event.map(|raw| windows::Win32::Foundation::HANDLE(raw as *mut _)),
                );
            }
        }
    }
}

#[pymethods]
impl CrossAdapterTransfer {
    #[new]
    fn new(texture_ptr: usize) -> PyResult<Self> {
        let inner = unsafe {
            with_texture(texture_ptr, |texture| {
                cross_adapter::CrossAdapterTransfer::new(texture).map_err(|e| {
                    PyRuntimeError::new_err(format!("cross-adapter setup failed: {e}"))
                })
            })?
        };
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Copy one frame across. Blocks until the source GPU has finished, so the
    /// frame is readable on the destination adapter when this returns.
    ///
    /// Submits as `transfer_async` does, and waits without the interpreter.
    #[pyo3(signature = (texture_ptr, source_id=0))]
    fn transfer(&self, py: Python<'_>, texture_ptr: usize, source_id: u64) -> PyResult<()> {
        let value = self.submit(py, texture_ptr, "transfer", |inner, texture| {
            inner.transfer_async(texture, source_id)
        })?;
        self.wait_shared_fence(py, value)
    }

    /// Transfer a frame and return a source-side copy of the same bytes, taken
    /// in the same command list.
    ///
    /// Verification only. This is the reference `read_back_destination` is
    /// compared against: the duplicated surface is live, so two separately
    /// submitted copies genuinely see different pixels, and comparing against a
    /// CPU capture does not work either — Desktop Duplication reports only
    /// changed content, so consecutive frames differ by construction.
    #[pyo3(signature = (texture_ptr, source_id=0))]
    fn transfer_with_reference(
        &self,
        py: Python<'_>,
        texture_ptr: usize,
        source_id: u64,
    ) -> PyResult<Vec<u8>> {
        let value = self.transfer_async_with_reference(py, texture_ptr, source_id)?;
        self.wait_shared_fence(py, value)?;
        self.read_back_source(py)
    }

    /// Submit a diagnostic async transfer that writes the shared destination
    /// and a source-side reference from one frozen snapshot.
    #[pyo3(signature = (texture_ptr, source_id=0))]
    fn transfer_async_with_reference(
        &self,
        py: Python<'_>,
        texture_ptr: usize,
        source_id: u64,
    ) -> PyResult<u64> {
        self.submit(py, texture_ptr, "reference transfer", |inner, texture| {
            inner.transfer_async_with_reference(texture, source_id)
        })
    }

    /// Source-side bytes written by `transfer_async_with_reference`.
    fn read_back_source(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        let inner = self.settled(py)?;
        inner
            .read_back_source()
            .map_err(|e| PyRuntimeError::new_err(format!("source readback failed: {e}")))
    }

    /// Read the frame back through the destination device.
    ///
    /// Verification only: in production a consumer on that adapter binds
    /// `destination_resource_address` and never touches the CPU. Rows are
    /// `row_pitch` bytes apart, which is padded to D3D12's 256-byte alignment
    /// and so is not always `width * bytes_per_pixel`.
    fn read_back_destination(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        let inner = self.settled(py)?;
        inner
            .read_back_destination()
            .map_err(|e| PyRuntimeError::new_err(format!("destination readback failed: {e}")))
    }

    /// Split one transfer into phases, in microseconds.
    ///
    /// Returns a dict of `{phase: {"min": us, "median": us}}` for `open`,
    /// `record`, `submit`, `signal`, `wait` and `close`. **Read `wait` as the
    /// median**: it is bimodal, ~0 whenever the GPU already finished.
    ///
    /// Sizes what a shared fence would buy -- only `wait` is removable.
    #[pyo3(signature = (frame_texture_ptr, iterations=200, use_cache=true, source_id=0))]
    fn probe_transfer_phases(
        &self,
        py: Python<'_>,
        frame_texture_ptr: usize,
        iterations: u32,
        use_cache: bool,
        source_id: u64,
    ) -> PyResult<Py<PyDict>> {
        let inner = self.settled(py)?;
        let phases = unsafe {
            with_texture(frame_texture_ptr, |texture| {
                inner
                    .probe_transfer_phases(texture, iterations, use_cache, source_id)
                    .map_err(|e| PyRuntimeError::new_err(format!("phase probe failed: {e}")))
            })?
        };
        drop(inner); // before any Python object is made; see `probe_shared_handles`
        let names = ["open", "record", "submit", "signal", "wait", "close"];
        let out = PyDict::new(py);
        for (name, (min, median)) in names.iter().zip(phases) {
            let row = PyDict::new(py);
            row.set_item("min", min)?;
            row.set_item("median", median)?;
            out.set_item(*name, row)?;
        }
        Ok(out.unbind())
    }

    /// Which objects will yield an NT handle for the transferred frame.
    ///
    /// Diagnostic, not a shipping API: it exists to settle empirically which
    /// handle a CUDA consumer on the destination adapter can import, rather
    /// than picking one from documentation that does not say. Returns a list of
    /// dicts with `label`, `cuda_handle_type` (4 = D3D12_HEAP,
    /// 5 = D3D12_RESOURCE), `ok`, and either `handle` or `error`.
    ///
    /// **Leaks nothing**: every handle minted is closed before returning, so
    /// the result reports whether the call is permitted rather than handing
    /// back a handle the caller did not ask to own. For a usable handle, see
    /// `shared_destination_handle`.
    ///
    fn probe_shared_handles(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        // Before any Python object is made: that can run a finaliser, which may
        // let in a thread that wants this lock.
        let results = self.lock()?.probe_shared_handles();
        let out = PyList::empty(py);
        for (label, kind, result) in results {
            let row = PyDict::new(py);
            row.set_item("label", label)?;
            row.set_item("cuda_handle_type", kind)?;
            match result {
                Ok(()) => {
                    row.set_item("ok", true)?;
                }
                Err(e) => {
                    row.set_item("ok", false)?;
                    row.set_item("error", e)?;
                }
            }
            out.append(row)?;
        }
        Ok(out.unbind())
    }

    /// Submit a transfer without blocking; returns the fence value to wait on.
    ///
    /// `transfer()` blocks until the copy completes, which is most of its cost.
    /// This returns the calling thread instead and leaves synchronisation to
    /// the caller: either `wait_shared_fence(value)`, or a GPU-side wait on the
    /// destination adapter using `shared_fence_handle`.
    ///
    /// Still waits for the *previous* submission before recording, because the
    /// command allocator cannot be reset while the GPU is reading it. Pipelines
    /// to depth one.
    #[pyo3(signature = (texture_ptr, source_id=0))]
    fn transfer_async(&self, py: Python<'_>, texture_ptr: usize, source_id: u64) -> PyResult<u64> {
        self.submit(py, texture_ptr, "async transfer", |inner, texture| {
            inner.transfer_async(texture, source_id)
        })
    }

    /// Block until the shared fence reaches `value`.
    fn wait_shared_fence(&self, py: Python<'_>, value: u64) -> PyResult<()> {
        // Arm under the GIL -- that touches this object's state -- then drop
        // the guard and release the interpreter for the blocking half. Only a
        // raw event handle crosses into the detached closure, so nothing
        // interior-mutable does.
        //
        // The whole point of the async path is handing the caller its thread
        // back, and a thread that cannot run Python is no gift: measured
        // 2026-08-22, a second thread made zero progress across a 7 ms wait
        // before this.
        let event = {
            let inner = self.lock()?;
            inner
                .arm_shared_fence_wait(value)
                .map_err(|e| PyRuntimeError::new_err(format!("fence wait failed: {e}")))?
        };
        wait_detached(
            py,
            event.map(|raw| windows::Win32::Foundation::HANDLE(raw as *mut _)),
        );
        Ok(())
    }

    /// Adopt the consumer's fence, so the producer can wait for it GPU-side.
    ///
    /// `handle` is a shared NT handle for a D3D12 fence the consumer signals
    /// after it has finished reading the destination buffer. Opened once on
    /// the source device; call again to replace it.
    fn set_consumer_fence(&self, handle: isize) -> PyResult<()> {
        self.lock()?
            .set_consumer_fence(handle)
            .map_err(|e| PyRuntimeError::new_err(format!("consumer fence setup failed: {e}")))
    }

    /// Queue a GPU-side wait for the consumer to reach `value`.
    ///
    /// Enqueued on the source queue, so it orders ahead of the next copy
    /// without blocking the calling thread. This is what stops the producer
    /// overwriting the shared buffer while the consumer is still reading it.
    fn wait_for_consumer(&self, value: u64) -> PyResult<()> {
        self.lock()?
            .wait_for_consumer(value)
            .map_err(|e| PyRuntimeError::new_err(format!("consumer wait failed: {e}")))
    }

    /// Value the shared fence has reached on the GPU, versus what was
    /// submitted. Diagnostic, and the instrument for checking whether an
    /// external consumer can signal this fence at all.
    #[getter]
    fn shared_fence_completed(&self) -> PyResult<u64> {
        Ok(self.lock()?.shared_fence_completed())
    }

    #[getter]
    fn shared_fence_submitted(&self) -> PyResult<u64> {
        Ok(self.lock()?.shared_fence_submitted())
    }

    /// True only for the catastrophic post-submit case where neither fence
    /// could prove completion while the D3D12 device still reported itself
    /// alive. Python uses this to keep the acquired DXGI frame unreleased.
    #[getter]
    fn submission_quarantined(&self) -> PyResult<bool> {
        Ok(self.lock()?.submission_quarantined())
    }

    /// NT handle for the cross-adapter fence, for a GPU-side wait on the
    /// destination adapter. Borrowed: closed when this transfer is dropped.
    #[getter]
    fn shared_fence_handle(&self) -> PyResult<isize> {
        Ok(self.lock()?.shared_fence_handle())
    }

    /// Raw pointer of the capture texture currently cached, or 0. For tests:
    /// a change that disabled the per-frame handle cache would cost 411 us a
    /// frame while producing identical output, so the assertion is on the key.
    #[getter]
    fn cached_texture_address(&self) -> PyResult<usize> {
        Ok(self.lock()?.cached_texture_address())
    }

    /// `source_id` of the cached entry, or 0. The texture pointer alone is not
    /// an identity -- COM addresses are recycled -- so both halves are exposed.
    #[getter]
    fn cached_source_id(&self) -> PyResult<u64> {
        Ok(self.lock()?.cached_source_id())
    }

    /// NT handle for the destination heap, for a consumer on that adapter.
    ///
    /// Borrowed: closed when this transfer is dropped, and the heap goes with
    /// it. A consumer holding only the integer, or a device pointer mapped
    /// from it, has nothing that looks wrong afterwards -- keep the transfer
    /// alive for as long as anything reads the frame.
    ///
    /// Import as a **heap** (`CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP` = 4),
    /// size `total_bytes`, offset 0. Not as a resource: the transferred buffers
    /// are *placed* resources and cannot be shared at all, which
    /// `probe_shared_handles()` demonstrates.
    #[getter]
    fn shared_destination_handle(&self) -> PyResult<isize> {
        Ok(self.lock()?.shared_destination_handle())
    }

    /// Address of the `ID3D12Resource` on the destination adapter. Borrowed,
    /// not owned: valid only while this object is alive.
    #[getter]
    fn destination_resource_address(&self) -> PyResult<usize> {
        Ok(self.lock()?.destination_resource_address())
    }

    /// Address of the destination `ID3D12Device`, for a consumer that must
    /// build its own resources on the same device.
    #[getter]
    fn destination_device_address(&self) -> PyResult<usize> {
        Ok(self.lock()?.destination_device_address())
    }

    #[getter]
    fn source(&self) -> PyResult<String> {
        Ok(self.lock()?.source_name.clone())
    }

    #[getter]
    fn destination(&self) -> PyResult<String> {
        Ok(self.lock()?.destination_name.clone())
    }

    /// True when the only second adapter is WARP. The path is exercised in
    /// full, but timings from it say nothing about a real iGPU-to-dGPU move.
    #[getter]
    fn destination_is_software(&self) -> PyResult<bool> {
        Ok(self.lock()?.destination_is_software)
    }

    #[getter]
    fn total_bytes(&self) -> PyResult<u64> {
        Ok(self.lock()?.total_bytes())
    }

    /// Numeric DXGI_FORMAT of the raw pixels in the destination buffer.
    #[getter]
    fn dxgi_format(&self) -> PyResult<i32> {
        Ok(self.lock()?.dxgi_format())
    }

    #[getter]
    fn bytes_per_pixel(&self) -> PyResult<u32> {
        Ok(self.lock()?.bytes_per_pixel())
    }

    #[getter]
    fn row_pitch(&self) -> PyResult<u32> {
        Ok(self.lock()?.row_pitch())
    }

    #[getter]
    fn width(&self) -> PyResult<u32> {
        Ok(self.lock()?.width)
    }

    #[getter]
    fn height(&self) -> PyResult<u32> {
        Ok(self.lock()?.height)
    }
}

impl CrossAdapterTransfer {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, cross_adapter::CrossAdapterTransfer>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("cross-adapter transfer lock poisoned"))
    }

    /// The core object, once its last copy has finished.
    ///
    /// Every call that touches what the copy uses has to wait for it. The core
    /// does so itself, but with the interpreter held: a copy queued behind a
    /// consumer that signals from another Python thread then never finishes
    /// (reproduced 2026-12-29).
    fn settled(
        &self,
        py: Python<'_>,
    ) -> PyResult<std::sync::MutexGuard<'_, cross_adapter::CrossAdapterTransfer>> {
        loop {
            let inner = self.lock()?;
            if inner.submission_quarantined() {
                return Ok(inner); // which refuses the call
            }
            let event = inner
                .arm_shared_fence_wait(inner.shared_fence_submitted())
                .map_err(|e| PyRuntimeError::new_err(format!("fence wait failed: {e}")))?;
            let Some(raw) = event else { return Ok(inner) };
            drop(inner);
            wait_detached(py, Some(windows::Win32::Foundation::HANDLE(raw as *mut _)));
        }
    }

    /// Submit a copy and return its fence value.
    fn submit(
        &self,
        py: Python<'_>,
        texture_ptr: usize,
        what: &str,
        copy: impl FnOnce(
            &cross_adapter::CrossAdapterTransfer,
            &ID3D11Texture2D,
        ) -> windows::core::Result<u64>,
    ) -> PyResult<u64> {
        let inner = self.settled(py)?;
        unsafe {
            with_texture(texture_ptr, |texture| {
                copy(&inner, texture)
                    .map_err(|e| PyRuntimeError::new_err(format!("{what} failed: {e}")))
            })
        }
    }
}

/// Find a buffer configuration that a compute shader can write AND that can be
/// shared with D3D12 for DirectML.
///
/// Milestone 3a hit a wall: D3D11 rejects `BUFFER_STRUCTURED` combined with
/// `SHARED_NTHANDLE` (E_INVALIDARG), so the shader's output buffer cannot reach
/// D3D12 as-is. Rather than guess which alternative works, this tries each
/// candidate and reports how far it gets — buffer creation, shared-handle
/// creation, then opening on D3D12.
///
/// Every candidate includes `BIND_UNORDERED_ACCESS`, since a configuration the
/// shader cannot write to is useless regardless of how well it shares.
#[pyfunction]
fn probe_shareable_buffers(py: Python<'_>) -> PyResult<Py<PyDict>> {
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D11::{
        ID3D11Buffer, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC,
        D3D11_USAGE_DEFAULT,
    };
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device, ID3D12Resource};
    use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice, IDXGIResource1};

    const SHARED: u32 = 0x2;
    const ALLOW_RAW_VIEWS: u32 = 0x20;
    const STRUCTURED: u32 = 0x40;
    const SHARED_KEYEDMUTEX: u32 = 0x100;
    const SHARED_NTHANDLE: u32 = 0x800;
    const DXGI_SHARED_RESOURCE_READ: u32 = 0x8000_0000;

    // (label, misc flags, structure stride)
    let candidates: [(&str, u32, u32); 6] = [
        (
            "structured + NTHANDLE + keyedmutex",
            STRUCTURED | SHARED_NTHANDLE | SHARED_KEYEDMUTEX,
            4,
        ),
        ("structured + SHARED (legacy)", STRUCTURED | SHARED, 4),
        (
            "raw + NTHANDLE + keyedmutex",
            ALLOW_RAW_VIEWS | SHARED_NTHANDLE | SHARED_KEYEDMUTEX,
            0,
        ),
        ("raw + SHARED (legacy)", ALLOW_RAW_VIEWS | SHARED, 0),
        (
            "plain + NTHANDLE + keyedmutex",
            SHARED_NTHANDLE | SHARED_KEYEDMUTEX,
            0,
        ),
        ("plain + SHARED (legacy)", SHARED, 0),
    ];

    let device = create_test_device()
        .map_err(|e| PyRuntimeError::new_err(format!("could not create a D3D11 device: {e}")))?;

    // A D3D12 device on the same adapter, to test the open step.
    let d3d12: Option<ID3D12Device> = unsafe {
        (|| {
            let dxgi: IDXGIDevice = device.cast().ok()?;
            let adapter: IDXGIAdapter = dxgi.GetAdapter().ok()?;
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).ok()?;
            dev
        })()
    };

    let out = PyDict::new(py);
    out.set_item("d3d12_available", d3d12.is_some())?;
    let results = PyDict::new(py);

    for (label, misc, stride) in candidates {
        let entry = PyDict::new(py);
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: 4096,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: misc,
            StructureByteStride: stride,
        };

        let mut buffer: Option<ID3D11Buffer> = None;
        let created = unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) };
        match created {
            Ok(()) => entry.set_item("created", true)?,
            Err(e) => {
                entry.set_item("created", false)?;
                entry.set_item("error", format!("{e}"))?;
                entry.set_item("usable", false)?;
                results.set_item(label, entry)?;
                continue;
            }
        }
        let buffer = buffer.expect("CreateBuffer reported success");

        // Can it produce a handle D3D12 can open?
        let mut handle = HANDLE::default();
        let shared_ok = unsafe {
            match buffer.cast::<IDXGIResource1>() {
                Ok(res) => match res.CreateSharedHandle(None, DXGI_SHARED_RESOURCE_READ, None) {
                    Ok(h) => {
                        handle = h;
                        true
                    }
                    Err(e) => {
                        entry.set_item("share_error", format!("{e}"))?;
                        false
                    }
                },
                Err(e) => {
                    entry.set_item("share_error", format!("no IDXGIResource1: {e}"))?;
                    false
                }
            }
        };
        entry.set_item("shared_handle", shared_ok)?;

        let mut opened = false;
        if shared_ok {
            if let Some(ref dev12) = d3d12 {
                let mut res12: Option<ID3D12Resource> = None;
                match unsafe { dev12.OpenSharedHandle(handle, &mut res12) } {
                    Ok(()) => opened = res12.is_some(),
                    Err(e) => entry.set_item("open_error", format!("{e}"))?,
                }
            }
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
        entry.set_item("opened_on_d3d12", opened)?;
        // Usable means: the shader can write it AND DirectML can see it.
        entry.set_item("usable", opened)?;
        results.set_item(label, entry)?;
    }

    out.set_item("candidates", results)?;
    Ok(out.into())
}

/// Create a D3D11 device for test fixtures and probes, preferring real hardware.
///
/// Falls back to WARP, Microsoft's software rasteriser, so these paths still run
/// on machines with no GPU — CI runners in particular. WARP is slow but
/// functionally complete for compute, which is all the correctness tests need.
fn create_test_device() -> windows::core::Result<ID3D11Device> {
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
    use windows::Win32::Graphics::Direct3D11::{D3D11CreateDevice, D3D11_SDK_VERSION};

    let mut last_error = None;
    for driver in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
        let mut device: Option<ID3D11Device> = None;
        let result = unsafe {
            D3D11CreateDevice(
                None,
                driver,
                // Software rasteriser module. windows-rs 0.59 changed this
                // from Option<HMODULE> to a bare HMODULE; the default is the
                // null handle, meaning "no software module", which is what
                // passing None meant before.
                HMODULE::default(),
                Default::default(),
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
        };
        match result {
            Ok(()) => {
                if let Some(device) = device {
                    return Ok(device);
                }
            }
            Err(e) => last_error = Some(e),
        }
    }
    Err(last_error.unwrap_or_else(|| {
        windows::core::Error::new(
            windows::Win32::Foundation::E_FAIL,
            "no D3D11 device could be created, with hardware or WARP",
        )
    }))
}

/// A texture with caller-supplied contents, for deterministic testing.
///
/// Verifying the preprocessor against live capture is unreliable: Desktop
/// Duplication only reports *changed* content, so an idle screen produces no
/// frames, and two captures taken moments apart are not guaranteed identical.
/// This creates a texture whose exact contents Python chose, so the shader's
/// output can be compared against a reference with no ambiguity.
/// A Windows.Graphics.Capture session on a capture device (see `wgc.rs`).
///
/// A camera creates it on the caller's thread, and its capture thread acquires
/// from it after `start()`.
/// Every call goes through the mutex, and `acquire` releases the GIL while it
/// waits for a frame.
#[pyclass(name = "WgcSession")]
struct WgcSession {
    inner: Mutex<wgc::WgcSession>,
}

fn wgc_target(monitor: isize, window: isize) -> PyResult<wgc::Target> {
    match (monitor, window) {
        (0, 0) => Err(PyValueError::new_err("give monitor= or window=")),
        (m, 0) => Ok(wgc::Target::Monitor(m)),
        (0, w) => Ok(wgc::Target::Window(w)),
        _ => Err(PyValueError::new_err("give monitor= or window=, not both")),
    }
}

#[pymethods]
impl WgcSession {
    /// Start capturing `monitor` (an HMONITOR) or `window` (an HWND) on the
    /// D3D11 device at `device_ptr` (borrowed; the caller keeps it alive).
    ///
    /// `cursor` draws the pointer into the image; off by default, to match
    /// Desktop Duplication, whose image never contains it. `border` asks for
    /// the yellow capture border. `client_area` leaves out a window's title bar,
    /// menu and frame. `min_update_interval_us` is the shortest
    /// gap WGC leaves between frames: its default (16 ms on Windows 11 build
    /// 26300) holds a 165 Hz display to 55 fps.
    #[new]
    #[pyo3(signature = (
        device_ptr, *, monitor=0, window=0, pixel_format="bgra", buffers=wgc::DEFAULT_BUFFERS,
        cursor=false, border=false, client_area=false, min_update_interval_us=1000
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        device_ptr: usize,
        monitor: isize,
        window: isize,
        pixel_format: &str,
        buffers: i32,
        cursor: bool,
        border: bool,
        client_area: bool,
        min_update_interval_us: i64,
    ) -> PyResult<Self> {
        let target = wgc_target(monitor, window)?;
        let format = wgc::Format::parse(pixel_format).ok_or_else(|| {
            PyValueError::new_err(format!(
                "pixel_format must be 'bgra' or 'fp16', got {pixel_format:?}"
            ))
        })?;
        if device_ptr == 0 {
            return Err(PyValueError::new_err("device pointer is null"));
        }
        let raw = device_ptr as *mut core::ffi::c_void;
        let device = unsafe { ID3D11Device::from_raw_borrowed(&raw) }.ok_or_else(|| {
            PyRuntimeError::new_err("could not interpret the pointer as an ID3D11Device")
        })?;
        let options = wgc::Options {
            buffers,
            cursor,
            border,
            client_area,
            min_update_interval_100ns: min_update_interval_us.saturating_mul(10),
        };
        let inner = wgc::WgcSession::with_options(device, target, format, options)
            .map_err(|e| PyRuntimeError::new_err(format!("WGC session setup failed: {e}")))?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Wait up to `timeout_ms` for a frame and copy the newest into the
    /// session's own shareable texture.
    ///
    /// Returns a dict whose ``status`` is ``"frame"`` (with ``texture``, the
    /// borrowed address of that texture, valid until the next acquire or
    /// close; ``width``, ``height``, ``dxgi_format``, ``arrived_qpc`` (the
    /// frame's time), ``acquired_qpc``,
    /// ``system_relative_qpc``, ``serial``, ``skipped``), ``"timeout"``,
    /// ``"resized"`` (with the new ``width``/``height``: rebuild the session)
    /// or ``"closed"`` (the window is gone).
    fn acquire(&self, py: Python<'_>, timeout_ms: u32) -> PyResult<Py<PyDict>> {
        let outcome = py
            .detach(|| {
                let mut inner = self
                    .inner
                    .lock()
                    .map_err(|_| "WGC session lock poisoned".to_string())?;
                inner.acquire(timeout_ms).map_err(|e| e.to_string())
            })
            .map_err(|e| PyRuntimeError::new_err(format!("WGC acquire failed: {e}")))?;
        let out = PyDict::new(py);
        match outcome {
            wgc::Outcome::Frame(frame) => {
                out.set_item("status", "frame")?;
                out.set_item("texture", frame.texture)?;
                out.set_item("width", frame.width)?;
                out.set_item("height", frame.height)?;
                out.set_item("dxgi_format", frame.dxgi_format)?;
                out.set_item("arrived_qpc", frame.arrived_qpc)?;
                out.set_item("acquired_qpc", frame.acquired_qpc)?;
                out.set_item("system_relative_qpc", frame.system_relative_qpc)?;
                out.set_item("serial", frame.serial)?;
                out.set_item("skipped", frame.skipped)?;
            }
            wgc::Outcome::Timeout => out.set_item("status", "timeout")?,
            wgc::Outcome::Resized(width, height) => {
                out.set_item("status", "resized")?;
                out.set_item("width", width)?;
                out.set_item("height", height)?;
            }
            wgc::Outcome::Closed => out.set_item("status", "closed")?,
        }
        Ok(out.into())
    }

    /// Stop capturing and wait for WGC to finish tearing the session down
    /// (see `wgc.rs`). Idempotent; the owned texture is released. Returns how
    /// long the teardown took, in milliseconds.
    fn close(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| {
            self.inner
                .lock()
                .map(|mut inner| inner.close())
                .map_err(|_| "WGC session lock poisoned".to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// ``(width, height)`` the session captures at.
    #[getter]
    fn size(&self) -> PyResult<(u32, u32)> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("WGC session lock poisoned"))?
            .size())
    }

    /// ``"bgra"`` or ``"fp16"``.
    #[getter]
    fn pixel_format(&self) -> PyResult<&'static str> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("WGC session lock poisoned"))?;
        Ok(match inner.format() {
            wgc::Format::Bgra8 => "bgra",
            wgc::Format::Fp16 => "fp16",
        })
    }

    /// Settings this Windows build refused (``"cursor"``, ``"border"``,
    /// ``"min_update_interval"``); capture runs without them.
    #[getter]
    fn unsupported(&self) -> PyResult<Vec<&'static str>> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("WGC session lock poisoned"))?
            .unsupported
            .clone())
    }
}

/// Drop the cached capture items (see `wgc::release_items`). For process
/// exit, before COM is uninitialised. Returns how many were dropped.
#[pyfunction]
fn wgc_release_items() -> usize {
    wgc::release_items()
}

/// `(left, top, width, height)` on the desktop, in physical pixels, of the part of a
/// window that `client_area=True` captures; None while it has none, as when minimised.
#[pyfunction]
fn window_client_area(window: isize) -> Option<(i32, i32, u32, u32)> {
    let area = wgc::client_area(window)?;
    Some((area.left, area.top, area.width, area.height))
}

/// Whether Windows.Graphics.Capture is available on this system.
#[pyfunction]
fn wgc_is_supported() -> bool {
    wgc::is_supported()
}

/// ``(width, height)`` WGC would capture `monitor` (HMONITOR) or `window`
/// (HWND) at, without starting a capture.
#[pyfunction]
#[pyo3(signature = (*, monitor=0, window=0))]
fn wgc_item_size(monitor: isize, window: isize) -> PyResult<(u32, u32)> {
    let target = wgc_target(monitor, window)?;
    wgc::item_size(target).map_err(|e| PyRuntimeError::new_err(format!("WGC item failed: {e}")))
}

#[pyclass(name = "TestTexture")]
struct TestTexture {
    // Field order matters: the texture must drop before the device that made it.
    texture: ID3D11Texture2D,
    #[allow(dead_code)]
    device: ID3D11Device,
    #[pyo3(get)]
    width: u32,
    #[pyo3(get)]
    height: u32,
}

// SAFETY: D3D11 devices and textures are free-threaded. `update` uses the
// immediate context, and holds the interpreter's lock throughout.
unsafe impl Send for TestTexture {}
unsafe impl Sync for TestTexture {}

#[pymethods]
impl TestTexture {
    /// Build a BGRA8 texture from raw bytes (4 per pixel, BGRA order).
    ///
    /// `shared` adds the sharing flags the real duplicated desktop surface
    /// carries, which is required to exercise the D3D12 path but changes how the
    /// resource must be used — hence being able to turn it off. `unkeyed` (with
    /// `keyed_mutex=False`) shares it without a mutex, so that D3D11 can copy
    /// from it as it does from the captured surface.
    #[new]
    #[pyo3(signature = (width, height, data, shared=false, keyed_mutex=true, unkeyed=false))]
    fn new(
        width: u32,
        height: u32,
        data: Vec<u8>,
        shared: bool,
        keyed_mutex: bool,
        unkeyed: bool,
    ) -> PyResult<Self> {
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_TEXTURE2D_DESC,
            D3D11_USAGE_DEFAULT,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
        };

        let expected = (width as usize) * (height as usize) * 4;
        if data.len() != expected {
            return Err(PyValueError::new_err(format!(
                "expected {expected} bytes for {width}x{height} BGRA, got {}",
                data.len()
            )));
        }

        let device = create_test_device().map_err(|e| {
            PyRuntimeError::new_err(format!("could not create a D3D11 device: {e}"))
        })?;

        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            // As a captured surface has. A video processor takes no other.
            BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: if shared {
                // SHARED_NTHANDLE, optionally with SHARED_KEYEDMUTEX or SHARED
                0x800u32 | if keyed_mutex { 0x100 } else { 0 } | if unkeyed { 0x2 } else { 0 }
            } else {
                0
            },
        };
        // Shared textures cannot be created with initial data — D3D11 ignores
        // pInitialData for resources carrying sharing flags, leaving the surface
        // zeroed. Create it empty and upload separately.
        let texture = unsafe {
            let mut texture = None;
            device
                .CreateTexture2D(&desc, None, Some(&mut texture))
                .map_err(|e| PyRuntimeError::new_err(format!("CreateTexture2D failed: {e}")))?;
            texture.expect("CreateTexture2D reported success")
        };

        unsafe {
            let context = device
                .GetImmediateContext()
                .map_err(|e| PyRuntimeError::new_err(format!("GetImmediateContext failed: {e}")))?;
            context.UpdateSubresource(&texture, 0, None, data.as_ptr() as *const _, width * 4, 0);
            // Make the upload visible before any other device opens the shared
            // handle; otherwise readers can observe the zeroed surface.
            context.Flush();
        }

        Ok(Self {
            texture,
            device,
            width,
            height,
        })
    }

    /// Replace the picture, as the next captured frame would.
    fn update(&self, data: Vec<u8>) -> PyResult<()> {
        if data.len() != self.width as usize * self.height as usize * 4 {
            return Err(PyValueError::new_err("the picture must keep its size"));
        }
        unsafe {
            let context = self
                .device
                .GetImmediateContext()
                .map_err(|e| PyRuntimeError::new_err(format!("GetImmediateContext failed: {e}")))?;
            let pitch = self.width * 4;
            context.UpdateSubresource(&self.texture, 0, None, data.as_ptr() as *const _, pitch, 0);
        }
        Ok(())
    }

    /// Address of the texture, for passing to the preprocessor.
    #[getter]
    fn pointer(&self) -> usize {
        use windows::core::Interface;
        self.texture.as_raw() as usize
    }
}

/// Build identity, so Python can report which native shim it loaded.
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("version", env!("CARGO_PKG_VERSION"))?;
    out.set_item("stage", "6-m3b-d3d12-preprocess")?;
    Ok(out.into())
}

#[pymodule]
fn _rapidshot_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(describe_texture, m)?)?;
    m.add_function(wrap_pyfunction!(texture_sharing_info, m)?)?;
    m.add_function(wrap_pyfunction!(get_device_pointer, m)?)?;
    m.add_function(wrap_pyfunction!(probe_d3d12_sharing, m)?)?;
    m.add_function(wrap_pyfunction!(probe_shareable_buffers, m)?)?;
    m.add_function(wrap_pyfunction!(py_kernels::probe_cross_adapter, m)?)?;
    m.add_function(wrap_pyfunction!(py_kernels::probe_cross_adapter_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(probe_onnxruntime, m)?)?;
    m.add_function(wrap_pyfunction!(py_kernels::bgra_to_gray_into, m)?)?;
    m.add_function(wrap_pyfunction!(py_kernels::bgra_swizzle_into, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(wgc_is_supported, m)?)?;
    m.add_function(wrap_pyfunction!(window_client_area, m)?)?;
    m.add_function(wrap_pyfunction!(wgc_item_size, m)?)?;
    m.add_function(wrap_pyfunction!(wgc_release_items, m)?)?;
    m.add_class::<GpuPreprocessor>()?;
    m.add_class::<GpuPreprocessor12>()?;
    m.add_class::<GpuConverter12>()?;
    m.add_class::<TensorTransfer>()?;
    m.add_class::<TestTexture>()?;
    m.add_class::<CrossAdapterTransfer>()?;
    m.add_class::<WgcSession>()?;
    m.add_class::<py_picture_check::PictureCheck>()?;
    m.add_class::<py_pointer_overlay::PointerOverlay>()?;
    m.add_class::<py_screen::ScreenTexture>()?;
    m.add_class::<py_video_processor::VideoProcessor>()?;
    m.add_function(wrap_pyfunction!(py_screen::display_area, m)?)?;
    m.add_function(wrap_pyfunction!(py_screen::screen_pixels, m)?)?;
    py_duplicator::register(m)?;
    py_frame_ring::register(m)?;
    py_encoder::register(m)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    #[test]
    fn format_names_use_the_real_dxgi_values() {
        // The match arms are bare integers; hold them to the SDK's constants.
        assert_eq!(
            format_name(DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32),
            "B8G8R8A8_UNORM"
        );
        assert_eq!(
            format_name(DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32),
            "R8G8B8A8_UNORM"
        );
        assert_eq!(
            format_name(DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32),
            "R10G10B10A2_UNORM"
        );
        assert_eq!(
            format_name(DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32),
            "R16G16B16A16_FLOAT"
        );
        assert_eq!(format_name(0), "other");
    }
}
