//! `VideoProcessor`: NV12 for an encoder where Direct3D 12 is missing, for
//! `rapidshot/encoder.py`.

use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;

use rapidshot_core::video_processor::{SourceRect, VideoProcessorNv12};

use crate::py_frame_ring::error;
use crate::with_texture;

#[pyclass(name = "VideoProcessor")]
pub struct VideoProcessor {
    inner: Mutex<VideoProcessorNv12>,
}

#[pymethods]
impl VideoProcessor {
    /// For surfaces like the one at `texture_ptr`.
    #[new]
    fn new(texture_ptr: usize, out_width: u32, out_height: u32) -> PyResult<Self> {
        let inner = unsafe {
            with_texture(texture_ptr, |texture| {
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                texture.GetDesc(&mut desc);
                if desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM {
                    return Err(PyRuntimeError::new_err(
                        "the GPU's video processor takes only 8-bit BGRA pictures, and an HDR \
                         display gives others",
                    ));
                }
                texture
                    .GetDevice()
                    .and_then(|device| {
                        VideoProcessorNv12::new(
                            &device,
                            desc.Width,
                            desc.Height,
                            out_width,
                            out_height,
                        )
                    })
                    .map_err(|e| error("video processor", e))
            })?
        };
        if !inner.shareable() {
            return Err(PyRuntimeError::new_err(
                "the GPU's video processor cannot write a picture that an encoder can open",
            ));
        }
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Convert, and wait until the picture is there. `crop` is `(x, y, width, height)` of
    /// the upright picture, `rotation` the display's in degrees.
    #[pyo3(signature = (texture_ptr, *, crop=None, rotation=0))]
    fn process(
        &self,
        py: Python<'_>,
        texture_ptr: usize,
        crop: Option<(i32, i32, i32, i32)>,
        rotation: u32,
    ) -> PyResult<()> {
        if !matches!(rotation, 0 | 90 | 180 | 270) {
            return Err(PyValueError::new_err(format!(
                "rotation must be 0, 90, 180 or 270, got {rotation}"
            )));
        }
        let crop = crop.map(|(x, y, width, height)| SourceRect {
            left: x,
            top: y,
            right: x.saturating_add(width),
            bottom: y.saturating_add(height),
        });
        py.detach(|| unsafe {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            with_texture(texture_ptr, |texture| {
                inner
                    .process_turned(texture, crop, rotation / 90)
                    .and_then(|()| inner.wait())
                    .map_err(|e| error("video processor", e))
            })
        })
    }

    #[getter]
    fn output_texture_address(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.output().as_raw() as usize
    }
}
