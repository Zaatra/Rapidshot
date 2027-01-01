//! The screen as it is now, for `ScreenCapture.grab(now=True)` and `grab_frame(now=True)`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D11::{ID3D11Device, ID3D11Texture2D};

use rapidshot_core::screen::{self, Area};

use crate::py_frame_ring::error;

fn failed(e: windows::core::Error) -> PyErr {
    error("screen", e)
}

/// `(left, top, width, height)` of a display now, in physical pixels, by GDI name.
#[pyfunction]
pub fn display_area(name: &str) -> PyResult<(i32, i32, u32, u32)> {
    let area = screen::display_area(name).map_err(failed)?;
    Ok((area.left, area.top, area.width, area.height))
}

/// A rectangle of the desktop as BGRA bytes, with the mouse pointer if `cursor`.
#[pyfunction]
#[pyo3(signature = (left, top, width, height, *, cursor=false))]
pub fn screen_pixels(
    py: Python<'_>,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    cursor: bool,
) -> PyResult<Bound<'_, PyBytes>> {
    let area = Area {
        left,
        top,
        width,
        height,
    };
    let pixels = py.detach(|| screen::pixels(area, cursor)).map_err(failed)?;
    Ok(PyBytes::new(py, &pixels))
}

/// A BGRA texture on the device at `device_ptr`, to copy the desktop into.
#[pyclass(name = "ScreenTexture")]
pub struct ScreenTexture {
    texture: ID3D11Texture2D,
}

#[pymethods]
impl ScreenTexture {
    #[new]
    fn new(device_ptr: usize, width: u32, height: u32) -> PyResult<Self> {
        let raw = device_ptr as *mut core::ffi::c_void;
        let device = unsafe { ID3D11Device::from_raw_borrowed(&raw) }
            .ok_or_else(|| PyValueError::new_err("device pointer is null"))?;
        let texture = screen::texture(device, width, height).map_err(failed)?;
        Ok(Self { texture })
    }

    /// Copy what is on the desktop now, from `left` and `top`, with the mouse pointer if
    /// `cursor`.
    #[pyo3(signature = (left, top, *, cursor=false))]
    fn update(&self, py: Python<'_>, left: i32, top: i32, cursor: bool) -> PyResult<()> {
        py.detach(|| screen::update(&self.texture, left, top, cursor))
            .map_err(failed)
    }

    /// `ID3D11Texture2D*`, valid while this object lives.
    #[getter]
    fn texture_address(&self) -> usize {
        self.texture.as_raw() as usize
    }
}
