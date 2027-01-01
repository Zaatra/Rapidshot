//! `PictureCheck`: the core crate's, for `rapidshot/picture_check.py`.

use std::sync::Mutex;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use windows::Win32::Foundation::E_INVALIDARG;

use rapidshot_core::converter12::Crop;
use rapidshot_core::picture_check;

use crate::py_frame_ring::error;
use crate::with_texture;

#[pyclass(name = "PictureCheck")]
#[derive(Default)]
pub struct PictureCheck {
    inner: Mutex<picture_check::PictureCheck>,
}

impl PictureCheck {
    /// With the interpreter released: `changed` waits for the GPU.
    fn with<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut picture_check::PictureCheck) -> T + Send,
    ) -> T {
        py.detach(|| f(&mut self.inner.lock().unwrap_or_else(|e| e.into_inner())))
    }
}

#[pymethods]
impl PictureCheck {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Whether the captured texture shows anything else than at the last call. `crop` is
    /// `(x, y, width, height)` of the upright picture, `rotation` the display's in degrees.
    #[pyo3(signature = (texture_ptr, *, source_id, crop=None, rotation=0))]
    fn changed(
        &self,
        py: Python<'_>,
        texture_ptr: usize,
        source_id: u64,
        crop: Option<(u32, u32, u32, u32)>,
        rotation: u32,
    ) -> PyResult<bool> {
        if !matches!(rotation, 0 | 90 | 180 | 270) {
            return Err(PyValueError::new_err(format!(
                "rotation must be 0, 90, 180 or 270, got {rotation}"
            )));
        }
        let crop = crop.map(|(x, y, width, height)| Crop {
            x,
            y,
            width,
            height,
        });
        self.with(py, |check| unsafe {
            with_texture(texture_ptr, |texture| {
                check
                    .changed(texture, crop, rotation / 90, source_id)
                    .map_err(|e| match e.code() {
                        E_INVALIDARG => PyValueError::new_err(e.message()),
                        _ => error("picture check", e),
                    })
            })
        })
    }

    fn forget(&self, py: Python<'_>) {
        self.with(py, |check| check.forget());
    }
}
