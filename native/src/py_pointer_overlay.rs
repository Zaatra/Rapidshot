//! `PointerOverlay`: the core crate's, for `rapidshot/core/cursor_overlay.py`.

use std::sync::Mutex;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use windows::core::Interface;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D11::{ID3D11Device, ID3D11Texture2D};

use rapidshot_core::duplicator::PointerShape;
use rapidshot_core::pointer_overlay::{self, Colours, Pointer};

use crate::py_frame_ring::error;

/// `(x, y, type, width, height, pitch, bytes)`, as Desktop Duplication tells them.
type Shown = (i32, i32, u32, u32, u32, u32, Vec<u8>);

fn failed(e: windows::core::Error) -> PyErr {
    match e.code() {
        E_INVALIDARG => PyValueError::new_err(e.message()),
        _ => error("pointer overlay", e),
    }
}

#[pyclass(name = "PointerOverlay")]
pub struct PointerOverlay {
    inner: Mutex<pointer_overlay::PointerOverlay>,
}

#[pymethods]
impl PointerOverlay {
    /// On the capturing device, which must be the one of the images.
    #[new]
    fn new(device_ptr: usize) -> PyResult<Self> {
        let raw = device_ptr as *mut core::ffi::c_void;
        let device = unsafe { ID3D11Device::from_raw_borrowed(&raw) }
            .ok_or_else(|| PyValueError::new_err("device pointer is null"))?;
        let inner = pointer_overlay::PointerOverlay::new(device).map_err(failed)?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Show `pointer`, or none, over the image at `image_ptr`, or over the last one if that
    /// is 0. `rotation` is the display's in degrees, `linear_white` the scRGB level of SDR
    /// white for an image that holds linear light, and None for one that holds sRGB.
    ///
    /// Returns what the pointer changed, `(left, top, right, bottom)` on the surface. A
    /// ValueError is a pointer that cannot be drawn, and then nothing was changed.
    #[pyo3(signature = (image_ptr, pointer=None, *, rotation=0, linear_white=None))]
    fn draw(
        &self,
        py: Python<'_>,
        image_ptr: usize,
        pointer: Option<Shown>,
        rotation: u32,
        linear_white: Option<f32>,
    ) -> PyResult<Vec<(u32, u32, u32, u32)>> {
        if !matches!(rotation, 0 | 90 | 180 | 270) {
            return Err(PyValueError::new_err(format!(
                "rotation must be 0, 90, 180 or 270, got {rotation}"
            )));
        }
        let pointer = pointer.map(|(x, y, kind, width, height, pitch, data)| {
            let shape = PointerShape {
                kind,
                width,
                height,
                pitch,
                data,
                ..Default::default()
            };
            (x, y, shape)
        });
        let colours = match linear_white {
            Some(white) => Colours::Linear { white },
            None => Colours::Encoded,
        };
        let changed = py.detach(|| {
            let raw = image_ptr as *mut core::ffi::c_void;
            let image = unsafe { ID3D11Texture2D::from_raw_borrowed(&raw) };
            let pointer = pointer.as_ref().map(|(x, y, shape)| Pointer {
                x: *x,
                y: *y,
                shape,
            });
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.draw(image, pointer, rotation / 90, colours)
        });
        Ok(changed
            .map_err(failed)?
            .into_iter()
            .map(|c| (c.x, c.y, c.x + c.width, c.y + c.height))
            .collect())
    }

    /// `ID3D11Texture2D*` of the image with the pointer, 0 before the first. Borrowed, and
    /// the same until an image of another size or format.
    #[getter]
    fn texture_address(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.texture().map_or(0, |t| t.as_raw() as usize)
    }
}
