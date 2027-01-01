//! `VideoEncoder`: the core crate's encoders, for `rapidshot/encoder.py`.

use std::sync::Mutex;
use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use rapidshot_core::converter12::Matrix;
use rapidshot_core::encoder::{Codec, Encoder, Error, Kind, Output, Preset, Rate, Settings, HUNG};

use crate::py_frame_ring::DeviceLost;
use crate::with_texture;

pyo3::create_exception!(
    _rapidshot_native,
    EncoderUnsupported,
    PyRuntimeError,
    "This GPU, its driver, or this size cannot do it. Trying again will not help."
);

pyo3::create_exception!(
    _rapidshot_native,
    EncodeTimeout,
    PyRuntimeError,
    "No packet within the time allowed. The next frame can be encoded."
);

/// What `VideoEncoder.chosen` gives: engine, GPU, settings, and what was refused why.
type Chosen = (
    &'static str,
    String,
    Vec<(&'static str, String)>,
    Vec<(&'static str, String)>,
);

fn failed(e: Error) -> PyErr {
    let message = e.message().to_owned();
    match e {
        Error::Unsupported(_) => EncoderUnsupported::new_err(message),
        Error::Lost(_) => DeviceLost::new_err(message),
        _ => PyRuntimeError::new_err(format!("encoder: {message}")),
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
    /// `output_texture_address`. Either `bitrate`, in bits a second, or `quantiser`.
    /// `fps` is what the bitrate is spread over; `matrix` and `full_range` are what the converter used. `timeout`
    /// is how many seconds `encode` may wait; `buffer` is in seconds too. `only` is
    /// "maker", "windows" or "software": that kind of encoder and no other. `finest` is
    /// the finest quantiser a bitrate may use, on Intel GPUs.
    #[new]
    #[pyo3(signature = (texture_ptr, codec, *, fps, bitrate=None, quantiser=None, matrix="bt709", full_range=false,
                        timeout=None, preset=None, buffer=None, only=None, finest=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        texture_ptr: usize,
        codec: &str,
        fps: f64,
        bitrate: Option<u32>,
        quantiser: Option<u8>,
        matrix: &str,
        full_range: bool,
        timeout: Option<f64>,
        preset: Option<&str>,
        buffer: Option<f64>,
        only: Option<&str>,
        finest: Option<u8>,
    ) -> PyResult<Self> {
        let codec = match codec {
            "h264" => Codec::H264,
            "hevc" => Codec::Hevc,
            "av1" => Codec::Av1,
            other => {
                return Err(PyValueError::new_err(format!(
                    "codec must be 'h264', 'hevc' or 'av1', got {other:?}"
                )))
            }
        };
        let fps_milli = (fps * 1000.0).round() as u32;
        let rate = match (bitrate, quantiser) {
            (Some(bitrate), None) => Rate::Bitrate(bitrate),
            (None, Some(quantiser)) => Rate::Quantiser(quantiser),
            _ => {
                return Err(PyValueError::new_err(
                    "give either a bitrate or a quantiser",
                ))
            }
        };
        let mut settings = Settings::new(codec, fps_milli, rate);
        settings.matrix = match matrix {
            "bt709" => Matrix::Bt709,
            "bt601" => Matrix::Bt601,
            other => {
                return Err(PyValueError::new_err(format!(
                    "matrix must be 'bt709' or 'bt601', got {other:?}"
                )))
            }
        };
        settings.full_range = full_range;
        settings.finest = finest;
        let time = |name: &str, seconds: Option<f64>| {
            seconds
                .map(Duration::try_from_secs_f64)
                .transpose()
                .map_err(|e| PyValueError::new_err(format!("{name}: {e}")))
        };
        settings.wait = time("timeout", timeout)?.unwrap_or(HUNG).min(HUNG);
        // What is not given stays as the core chose it.
        settings.buffer = time("buffer", buffer)?.or(settings.buffer);
        settings.preset = match preset {
            None => settings.preset,
            Some("fast") => Preset::Fast,
            Some("balanced") => Preset::Balanced,
            Some("quality") => Preset::Quality,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "preset must be 'fast', 'balanced' or 'quality', got {other:?}"
                )))
            }
        };
        settings.only = match only {
            None => None,
            Some("maker") => Some(Kind::Maker),
            Some("windows") => Some(Kind::Windows),
            Some("software") => Some(Kind::Software),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "only must be 'maker', 'windows' or 'software', got {other:?}"
                )))
            }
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

    /// `(packet, keyframe)` for what is in the texture now, or `None` from an encoder
    /// that wants more pictures first. The converter must not write to the texture
    /// before this returns.
    #[pyo3(signature = (keyframe=false))]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        keyframe: bool,
    ) -> PyResult<Option<(Bound<'py, PyBytes>, bool)>> {
        match self.with(py, |encoder| encoder.encode(keyframe))? {
            Output::Packet(packet) => {
                let bytes = PyBytes::new(py, &packet.bytes);
                Ok(Some((bytes, packet.keyframe)))
            }
            Output::NotYet => Ok(None),
            Output::TimedOut => Err(EncodeTimeout::new_err("no packet within the time allowed")),
            _ => Err(PyRuntimeError::new_err(
                "the encoder gave an unknown answer",
            )),
        }
    }

    /// From the next frame on. Whether that one becomes a keyframe.
    fn set_bitrate(&self, py: Python<'_>, bitrate: u32) -> PyResult<bool> {
        self.with(py, |encoder| encoder.set_bitrate(bitrate))
    }

    /// From the next frame on, without a keyframe.
    fn set_quantiser(&self, py: Python<'_>, quantiser: u8) -> PyResult<()> {
        self.with(py, |encoder| encoder.set_quantiser(quantiser))
    }

    /// What does the work, for people.
    #[getter]
    fn engine(&self, py: Python<'_>) -> PyResult<&'static str> {
        self.with(py, |encoder| Ok(encoder.engine()))
    }

    /// The encoder that was opened: `(engine, gpu, settings, refused)`, the last two as
    /// pairs of a name with a value or a reason.
    #[getter]
    fn chosen(&self, py: Python<'_>) -> PyResult<Chosen> {
        self.with(py, |encoder| {
            let c = encoder.chosen();
            let refused = c.refused.into_iter().map(|r| (r.engine, r.why)).collect();
            Ok((c.engine, c.gpu, c.settings, refused))
        })
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| drop(self.inner.lock().unwrap_or_else(|e| e.into_inner()).take()));
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VideoEncoder>()?;
    m.add("EncodeTimeout", m.py().get_type::<EncodeTimeout>())?;
    m.add(
        "EncoderUnsupported",
        m.py().get_type::<EncoderUnsupported>(),
    )
}
