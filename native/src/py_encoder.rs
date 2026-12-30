//! `VideoEncoder`: the core crate's encoders, for `rapidshot/encoder.py`.

use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use rapidshot_core::converter12::Matrix;
use rapidshot_core::encoder::{Codec, Encoder, Error, Settings};

use crate::py_frame_ring::DeviceLost;
use crate::with_texture;

pyo3::create_exception!(
    _rapidshot_native,
    EncoderUnsupported,
    PyRuntimeError,
    "This GPU, its driver, or this size cannot do it. Trying again will not help."
);

fn failed(e: Error) -> PyErr {
    let message = e.message().to_owned();
    match e {
        Error::Unsupported(_) => EncoderUnsupported::new_err(message),
        Error::Lost(_) => DeviceLost::new_err(message),
        Error::Failed(_) => PyRuntimeError::new_err(format!("encoder: {message}")),
    }
}

#[pyclass(name = "VideoEncoder")]
pub struct VideoEncoder {
    /// None once closed.
    inner: Mutex<Option<Encoder>>,
}

impl VideoEncoder {
    /// One call at a time, with the interpreter released: waiting for the lock
    /// while holding it would block the thread that has the lock.
    fn with<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Encoder) -> Result<T, Error> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match inner.as_mut() {
                Some(encoder) => f(encoder).map_err(failed),
                None => Err(PyRuntimeError::new_err("this encoder is closed")),
            }
        })
    }
}

#[pymethods]
impl VideoEncoder {
    /// For the NV12 texture at `texture_ptr`, a `GpuConverter12`'s
    /// `output_texture_address`. `fps` is what `bitrate`, in bits a second, is
    /// spread over; `matrix` and `full_range` are what the converter used.
    #[new]
    #[pyo3(signature = (texture_ptr, codec, *, fps, bitrate, matrix="bt709", full_range=false))]
    fn new(
        py: Python<'_>,
        texture_ptr: usize,
        codec: &str,
        fps: f64,
        bitrate: u32,
        matrix: &str,
        full_range: bool,
    ) -> PyResult<Self> {
        let settings = Settings {
            codec: match codec {
                "h264" => Codec::H264,
                "hevc" => Codec::Hevc,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "codec must be 'h264' or 'hevc', got {other:?}"
                    )))
                }
            },
            fps_milli: (fps * 1000.0).round() as u32,
            bitrate,
            matrix: match matrix {
                "bt709" => Matrix::Bt709,
                "bt601" => Matrix::Bt601,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "matrix must be 'bt709' or 'bt601', got {other:?}"
                    )))
                }
            },
            full_range,
        };
        let encoder = py.detach(|| unsafe {
            with_texture(texture_ptr, |texture| {
                Encoder::new(texture, settings).map_err(failed)
            })
        })?;
        Ok(Self {
            inner: Mutex::new(Some(encoder)),
        })
    }

    /// `(packet, keyframe)` for what is in the texture now. The converter must
    /// not write to it before this returns.
    #[pyo3(signature = (keyframe=false))]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        keyframe: bool,
    ) -> PyResult<(Bound<'py, PyBytes>, bool)> {
        let packet = self.with(py, |encoder| encoder.encode(keyframe))?;
        Ok((PyBytes::new(py, &packet.bytes), packet.keyframe))
    }

    /// From the next frame on. Whether that one becomes a keyframe.
    fn set_bitrate(&self, py: Python<'_>, bitrate: u32) -> PyResult<bool> {
        self.with(py, |encoder| encoder.set_bitrate(bitrate))
    }

    /// What does the work, for people.
    #[getter]
    fn engine(&self, py: Python<'_>) -> PyResult<&'static str> {
        self.with(py, |encoder| Ok(encoder.engine()))
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| drop(self.inner.lock().unwrap_or_else(|e| e.into_inner()).take()));
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VideoEncoder>()?;
    m.add(
        "EncoderUnsupported",
        m.py().get_type::<EncoderUnsupported>(),
    )
}
