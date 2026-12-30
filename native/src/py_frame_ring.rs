//! `FrameRing` and `RingLease`: the core crate's GPU frame ring, for Python.
//! For `rapidshot/frame_bus.py` only (ROADMAP § 7.5).

use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{ID3D12Device5, ID3D12Fence, D3D12_FENCE_FLAG_NONE};

use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
    DXGI_ERROR_DRIVER_INTERNAL_ERROR,
};

use rapidshot_core::frame_ring::{FrameRing, Lease, Nothing};
use rapidshot_core::preprocess12::device_for_texture;

use crate::with_texture;

pyo3::create_exception!(
    _rapidshot_native,
    DeviceLost,
    PyRuntimeError,
    "The GPU device is gone. D3D12 has one per adapter and process, and makes no \
     new one until everything of the old is let go."
);

/// `DeviceLost`, which is a `RuntimeError`, or a plain one.
pub(crate) fn error(what: &str, e: windows::core::Error) -> PyErr {
    let message = format!("{what}: {e}");
    if matches!(
        e.code(),
        DXGI_ERROR_DEVICE_REMOVED
            | DXGI_ERROR_DEVICE_HUNG
            | DXGI_ERROR_DEVICE_RESET
            | DXGI_ERROR_DRIVER_INTERNAL_ERROR
    ) {
        return DeviceLost::new_err(message);
    }
    PyRuntimeError::new_err(message)
}

fn failed(e: windows::core::Error) -> PyErr {
    error("frame ring", e)
}

#[pyclass(name = "FrameRing")]
pub struct PyFrameRing {
    ring: Arc<FrameRing>,
}

#[pymethods]
impl PyFrameRing {
    #[new]
    fn new(texture_ptr: usize, slots: usize) -> PyResult<Self> {
        let ring = unsafe {
            with_texture(texture_ptr, |texture| {
                FrameRing::new(texture, slots).map_err(failed)
            })?
        };
        Ok(Self { ring })
    }

    /// Whether its GPU device is gone.
    #[getter]
    fn lost(&self) -> bool {
        self.ring.lost()
    }

    /// Whether `publish` can take this surface.
    fn fits(&self, texture_ptr: usize) -> PyResult<bool> {
        unsafe { with_texture(texture_ptr, |t| self.ring.fits(t).map_err(failed)) }
    }

    /// Only while the surface's frame is held: it uses the capture device's
    /// immediate context.
    fn publish(&self, py: Python<'_>, texture_ptr: usize) -> PyResult<Option<u64>> {
        // Other threads may hold the ring's lock and want the interpreter's.
        py.detach(|| unsafe { with_texture(texture_ptr, |t| self.ring.publish(t).map_err(failed)) })
    }

    fn add_consumer(&self, limit: usize) -> PyResult<u32> {
        self.ring
            .add_consumer(limit)
            .map_err(|e| PyValueError::new_err(e.message()))
    }

    fn remove_consumer(&self, consumer: u32) {
        self.ring.remove_consumer(consumer);
    }

    fn in_use(&self, consumer: u32) -> usize {
        self.ring.in_use(consumer)
    }

    /// `(lease, None)`, or `(None, why)` with why `"new"`, `"room"` or `"closed"`.
    #[pyo3(signature = (consumer, after=0))]
    fn acquire(
        &self,
        consumer: u32,
        after: u64,
    ) -> PyResult<(Option<PyRingLease>, Option<&'static str>)> {
        Ok(match self.ring.acquire(consumer, after).map_err(failed)? {
            Ok(lease) => (Some(PyRingLease { lease }), None),
            Err(Nothing::New) => (None, Some("new")),
            Err(Nothing::Room) => (None, Some("room")),
            Err(Nothing::Closed) => (None, Some("closed")),
        })
    }

    fn close(&self) {
        self.ring.close();
    }

    #[getter]
    fn id(&self) -> u64 {
        self.ring.id()
    }

    #[getter]
    fn byte_size(&self) -> u64 {
        self.ring.byte_size()
    }

    /// `(published, refused)`.
    #[getter]
    fn counters(&self) -> (u64, u64) {
        self.ring.counters()
    }
}

#[pyclass(name = "RingLease")]
pub struct PyRingLease {
    pub(crate) lease: Lease,
}

#[pymethods]
impl PyRingLease {
    /// Address of the `ID3D11Texture2D`, valid while this object is.
    #[getter]
    fn pointer(&self) -> usize {
        self.lease.texture().as_raw() as usize
    }

    #[getter]
    fn sequence(&self) -> u64 {
        self.lease.sequence()
    }

    #[getter]
    fn ring_id(&self) -> u64 {
        self.lease.ring_id()
    }

    fn give_back(&self) -> bool {
        self.lease.give_back()
    }

    /// The texture is in use until a `TestFence` reaches `value`.
    fn used_until(&self, fence: &TestFence, value: u64) -> PyResult<()> {
        let fence = fence.fence.lock().unwrap_or_else(|e| e.into_inner());
        self.lease.used_until(&fence.0, value).map_err(failed)
    }
}

struct Shared(ID3D12Fence);
// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Shared {}

/// A D3D12 fence a test signals from the CPU, to stand in for GPU work that
/// takes as long as the test wants.
#[pyclass(name = "TestFence")]
pub struct TestFence {
    fence: Mutex<Shared>,
}

#[pymethods]
impl TestFence {
    #[new]
    fn new(texture_ptr: usize) -> PyResult<Self> {
        let fence: ID3D12Fence = unsafe {
            with_texture(texture_ptr, |texture| {
                device_for_texture(texture)
                    .and_then(|device| device.CreateFence(0, D3D12_FENCE_FLAG_NONE))
                    .map_err(failed)
            })?
        };
        Ok(Self {
            fence: Mutex::new(Shared(fence)),
        })
    }

    /// Lose the D3D12 device, as a driver crash or an update does: for the whole
    /// process, and for good while anything still holds it.
    fn lose_device(&self) -> PyResult<()> {
        let fence = self.fence.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut device: Option<ID3D12Device5> = None;
            fence.0.GetDevice(&mut device).map_err(failed)?;
            device.expect("GetDevice reported success").RemoveDevice();
        }
        Ok(())
    }

    fn signal(&self, value: u64) -> PyResult<()> {
        let fence = self.fence.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { fence.0.Signal(value) }.map_err(failed)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFrameRing>()?;
    m.add_class::<PyRingLease>()?;
    m.add_class::<TestFence>()?;
    m.add("DeviceLost", m.py().get_type::<DeviceLost>())?;
    Ok(())
}
