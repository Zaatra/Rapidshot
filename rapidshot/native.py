"""Optional native GPU-interop shim (Stage 6).

The native extension is **optional by design**. Rapidshot's capture path is pure
Python and stays that way — profiling put the Python/COM binding overhead at
about 0.003 ms per frame, which is not worth a build dependency. The extension
exists only for the one thing Python genuinely cannot do: hand a captured
Direct3D texture to a GPU consumer such as DirectML, whose
``CreateGPUAllocationFromD3DResource`` has no Python binding.

So `pip install rapidshot` works with no toolchain, and everything except
GPU-tensor interop behaves identically. Callers check availability with
:func:`is_available` and get a clear, actionable error from :func:`require`
rather than an ImportError from somewhere deep in the stack.

Building it (needs Rust and the MSVC C++ toolset)::

    cd native && cargo build --release
    python native/install_dev.py     # copies the artifact next to this file
"""

from __future__ import annotations

import functools
import logging
import re
from typing import Any, Dict, Optional, Tuple

from rapidshot.util.failure import warn_caller
from rapidshot.util.errors import (
    NativeExtensionError, OperationFailedError, RapidshotError, RapidShotDeviceError,
)

logger = logging.getLogger(__name__)

_ext: Optional[Any] = None
_import_error: Optional[BaseException] = None

_ext_source: Optional[str] = None

# Two places, in this order, and the order matters.
#
# 1. Inside the package, where `native/install_dev.py` puts it. A developer who
#    just rebuilt the extension expects to be testing *that* build, not a wheel
#    that happens to be installed alongside it. Silently preferring the wheel
#    would make a rebuild appear to do nothing.
# 2. The `rapidshot-native` wheel, which is how anyone who has not installed a
#    Rust toolchain gets it.
#
# Both provide the same module; only the path differs.
try:  # pragma: no cover - depends on whether the extension was built
    from rapidshot import _rapidshot_native as _ext  # type: ignore[attr-defined]
    _ext_source = "development build (rapidshot/_rapidshot_native)"
except ImportError as exc:  # pragma: no cover
    _import_error = exc
    try:
        from rapidshot_native import _rapidshot_native as _ext  # type: ignore[import-not-found]
        _ext_source = "rapidshot-native wheel"
        _import_error = None
    except ImportError as wheel_exc:
        # Report the in-package failure, not this one: "no module named
        # rapidshot_native" sends someone looking for the wrong thing when the
        # real answer is that no extension is installed by either route.
        logger.debug(
            f"Native GPU interop shim not present: {exc} "
            f"(rapidshot-native also absent: {wheel_exc})"
        )


BUILD_HINT = (
    "The native GPU interop extension is not installed. Everything except "
    "GPU-tensor interop and cross-adapter transfer works without it.\n"
    "\n"
    "Install the prebuilt wheel -- no toolchain needed:\n"
    "    pip install rapidshot-native\n"
    "\n"
    "Or build it from source, which needs Rust (https://rustup.rs) and the "
    "MSVC C++ build tools:\n"
    "    cd native && cargo build --release\n"
    "    python native/install_dev.py"
)


def _validate_crop(frame, crop, upright: bool = False) -> Tuple[int, int, int, int]:
    """Check a frame-coordinate crop against the frame; return it as ints.

    Refused rather than clamped: a clamped crop is a correctly shaped image of
    a region nobody asked for. ``upright``: the caller turns a rotated display's
    picture, so that frame coordinates mean something on it.
    """
    try:
        left, top, right, bottom = (int(v) for v in crop)
    except (TypeError, ValueError):
        raise ValueError(
            f"crop must be (left, top, right, bottom), got {crop!r}"
        ) from None
    if not upright and getattr(frame, "rotation_angle", 0):
        raise ValueError(
            f"crop is not supported on a rotated display (rotation "
            f"{frame.rotation_angle}): the captured surface is unrotated and "
            "frame coordinates are not translated onto it"
        )
    width, height = frame.width, frame.height
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(
            f"crop {(left, top, right, bottom)} must be non-empty and inside "
            f"the {width}x{height} frame, as (left, top, right, bottom)"
        )
    return left, top, right, bottom


def _texture_crop(frame, crop, upright: bool = False) -> Optional[Tuple[int, int, int, int]]:
    """Frame-coordinate crop -> ``(x, y, width, height)`` in surface texels, or of
    the upright picture for a caller that turns it.

    The frame's region is where the frame sits on the surface, so it is the
    offset — and, with no crop, the rectangle itself. ``None`` means the whole
    surface, which is only right when the frame has no region to honour.
    """
    region = getattr(frame, "region", None)
    if crop is None:
        if region is None or (not upright and getattr(frame, "rotation_angle", 0)):
            return None
        crop = (0, 0, frame.width, frame.height)
    left, top, right, bottom = crop
    x0, y0 = (region[0], region[1]) if region is not None else (0, 0)
    return (x0 + left, y0 + top, right - left, bottom - top)


def is_available() -> bool:
    """True if the native GPU interop extension is loaded."""
    return _ext is not None


def require() -> Any:
    """
    Return the native module, or raise with instructions for building it.

    Raises:
        RuntimeError: If the extension is not available.
    """
    if _ext is None:
        raise NativeExtensionError(f"{BUILD_HINT}\n\nOriginal import error: {_import_error}")
    return _ext


@functools.lru_cache(maxsize=None)
def _lost_class(native_class) -> type:
    """Both the extension's error for a lost GPU and RapidShot's, for who catches either."""
    return type("GpuLostError", (RapidShotDeviceError, native_class), {"__module__": __name__})


def raises_ours(call):
    """Decorator: what the extension raises is a :class:`~rapidshot.RapidshotError` too.

    It knows only built-in errors and a few of its own. They come out with the same message, and
    are still what they were. Errors of other packages, such as CuPy's, pass as they are.
    """
    @functools.wraps(call)
    def translated(*args, **kwargs):
        try:
            return call(*args, **kwargs)
        except RapidshotError:
            raise
        except RuntimeError as error:
            lost = getattr(_ext, "DeviceLost", None)
            if lost is not None and isinstance(error, lost):
                ours: RapidshotError = _lost_class(lost)(*error.args)
            elif type(error) is RuntimeError:
                ours = OperationFailedError(*error.args)
            else:
                raise
            try:
                raise ours.with_traceback(error.__traceback__) from error.__cause__
            finally:
                # This frame is in its traceback: a cycle, which would keep the converter
                # and its lost GPU, and Direct3D 12 gives no new one until it is let go.
                del ours
    return translated


#: Native symbols RapidShot calls, against the `rapidshot-native` version that
#: first exported each one.
#:
#: This exists because `native = ["rapidshot-native>=0.1.0"]` shipped while 2.6
#: was calling `GpuConverter` and `TensorTransfer`, neither of which is in 0.1.0
#: -- the extra resolved happily and the transform path then died on
#: `AttributeError: module '_rapidshot_native' has no attribute 'GpuConverter'`,
#: which names neither the cause nor the fix. The floor in `pyproject.toml` is
#: the real repair; this is the backstop for anyone who gets an old wheel past
#: it, by pinning it themselves or by having a stale local build in the package
#: directory (which :data:`_ext_source` shows is preferred over the wheel).
#: Keys are the *native* class names, which are not always the Python ones:
#: `rapidshot.GpuConverter` is backed by `GpuConverter12`.
_FEATURE_SINCE: Dict[str, str] = {
    "GpuConverter12": "0.2.0",
    "TensorTransfer": "0.2.0",
    "WgcSession": "0.3.0",
}

#: Behaviour RapidShot documents, against the `rapidshot-native` version that
#: first behaved that way. `_FEATURE_SINCE` cannot see these: the symbol is the
#: same in the older build, and only its output differs.
_BEHAVIOUR_SINCE: Dict[str, str] = {
    # NV12/P010 chroma left-sited, as H.264/HEVC assume; 0.3.0 and earlier
    # averaged each 2x2 block (centre-sited).
    "left-sited NV12/P010 chroma": "0.3.1",
    # GpuConverter(..., output="texture"): NV12 written into a texture an
    # encoder reads. An older extension refuses the native format name with a
    # message about dtypes, which names the wrong cause.
    "NV12 texture output": "0.5.0",
}


def _version_tuple(version: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:3])


def require_behaviour(name: str) -> None:
    """Refuse a loaded extension older than the one that behaves as documented.

    A version the extension does not report is let through: every build that
    has the symbols these behaviours belong to reports one.

    Raises:
        RuntimeError: The extension reports a version older than `name` needs.
    """
    since = _BEHAVIOUR_SINCE[name]
    installed = extension_version()
    if installed is None or _version_tuple(installed) >= _version_tuple(since):
        return
    raise NativeExtensionError(
        f"{name} requires rapidshot-native >= {since}; the installed extension "
        f"is version {installed}, from {_ext_source}, which would produce "
        "different bytes than RapidShot documents.\n"
        "\n"
        "Upgrade the prebuilt wheel:\n"
        "    pip install --upgrade 'rapidshot-native>=" + since + "'\n"
        "\n"
        "If you build the extension yourself, rebuild it:\n"
        "    cd native && cargo build --release\n"
        "    python native/install_dev.py"
    )


def extension_version() -> Optional[str]:
    """The loaded extension's version, or None if it is absent.

    Read from the extension's own `build_info()`, which reports
    `CARGO_PKG_VERSION`, so it describes the binary that is actually answering
    rather than whatever wheel metadata happens to be installed beside it.
    """
    if _ext is None:
        return None
    try:
        return str(dict(_ext.build_info()).get("version")) or None
    except Exception:  # pragma: no cover - a build too old to report one
        return None


def require_feature(name: str) -> Any:
    """Return native symbol `name`, or explain which version provides it.

    Args:
        name: The attribute to fetch from the extension.

    Returns:
        The native attribute.

    Raises:
        RuntimeError: The extension is absent, or is too old to export `name`.
    """
    ext = require()
    feature = getattr(ext, name, None)
    if feature is not None:
        return feature

    since = _FEATURE_SINCE.get(name)
    installed = extension_version()
    detail = f"version {installed}" if installed else "an unknown version"
    if since is None:
        raise NativeExtensionError(
            f"The native extension does not export {name!r}. The installed "
            f"extension is {detail}, from {_ext_source}.\n\n{BUILD_HINT}"
        )
    raise NativeExtensionError(
        f"{name} requires rapidshot-native >= {since}; the installed extension "
        f"is {detail}, from {_ext_source}.\n"
        "\n"
        "Upgrade the prebuilt wheel:\n"
        "    pip install --upgrade 'rapidshot-native>=" + since + "'\n"
        "\n"
        "If you build the extension yourself, rebuild it -- a stale artifact in "
        "the package directory is preferred over the installed wheel:\n"
        "    cd native && cargo build --release\n"
        "    python native/install_dev.py"
    )


def build_info() -> Optional[Dict[str, Any]]:
    """Version/stage of the loaded extension, or None if absent.

    Includes `source`, naming which of the two installation routes provided it.
    A developer with both a local build and the wheel installed otherwise has no
    way to tell which one is answering, and the two can differ.
    """
    if _ext is None:
        return None
    info = dict(_ext.build_info())
    info["source"] = _ext_source
    if _ext_source == "rapidshot-native wheel":
        try:
            import rapidshot_native  # type: ignore[import-not-found]
            info["wheel_version"] = rapidshot_native.__version__
        except Exception:  # pragma: no cover - the import above already worked
            pass
    return info


def _addressable(src, dst, channels) -> bool:
    """Whether the kernels can address this pair of arrays directly.

    Shared by both conversion wrappers. Everything refused here is a layout where
    the arrays' strides would not describe the memory a raw-pointer kernel is
    about to walk -- a 3-channel source, a column slice, a transposed view. All
    are legitimate inputs to the NumPy path, so refusing is routine.
    """
    if src.dtype != "uint8" or src.ndim != 3 or src.shape[2] != 4:
        return False
    if src.strides[2] != 1 or src.strides[1] != 4 or src.strides[0] < src.shape[1] * 4:
        return False

    if dst.dtype != "uint8" or dst.shape[:2] != src.shape[:2]:
        return False
    if channels == 1:
        if dst.ndim != 2 or dst.strides[1] != 1 or dst.strides[0] < dst.shape[1]:
            return False
    else:
        if dst.ndim != 3 or dst.shape[2] != channels:
            return False
        # Pixels must be packed within a row; rows themselves may be strided.
        if dst.strides[2] != 1 or dst.strides[1] != channels:
            return False
        if dst.strides[0] < dst.shape[1] * channels:
            return False
    return True


def bgra_swizzle_into(src, dst, mode: str) -> bool:
    """
    Reorder BGRA `src` into `dst` for mode RGB, BGR or RGBA.

    Returns True if the native path ran, False if the layout is not one it can
    address, in which case the caller must fall back to NumPy. Byte-identical to
    what `NumpyProcessor.convert_into` produces for the same mode.

    These are the most-used modes, and the ones furthest from the memory system's
    limit: the NumPy path assigns one channel at a time, so it makes three
    strided passes over the frame where one pass suffices. See `native/src/
    swizzle.rs` for the measured gap.

    Both row pitches come from the arrays' own strides, so a dirty-rect
    sub-rectangle of the accumulator is written in place without a copy.
    """
    if _ext is None:
        return False

    channels = 4 if mode == "RGBA" else 3
    if mode not in ("RGB", "BGR", "RGBA"):
        return False
    if not _addressable(src, dst, channels):
        return False

    height, width = dst.shape[:2]
    pitch, dst_pitch = src.strides[0], dst.strides[0]
    src_len = pitch * (height - 1) + width * 4
    dst_len = dst_pitch * (height - 1) + width * channels

    _ext.bgra_swizzle_into(
        src.ctypes.data, src_len, dst.ctypes.data, dst_len,
        width, height, mode, pitch, dst_pitch,
    )
    return True


def bgra_to_gray_into(src, dst) -> bool:
    """
    Convert BGRA `src` into single-channel `dst` using the native kernel.

    Returns True if the native path ran, False if this pair of arrays is not
    something it can address, in which case the caller must fall back to NumPy.
    Returning a flag rather than raising is deliberate: an unsupported layout is
    an ordinary occurrence, not an error, and the NumPy path is always correct.

    Byte-identical to `rapidshot.processor.numpy_processor.bgra_to_gray` -- the
    Rust side asserts that over all 2^24 BGR triples and the Python suite checks
    it again through this wrapper. Measured 0.686 ms against NumPy's 9.4 ms on a
    1920x1080 frame (`benchmarks/gray_kernel.py`).

    The geometry is passed explicitly because the kernel takes raw addresses:
    both row pitches come from the arrays' own strides, so a sub-rectangle of a
    larger buffer is addressed correctly without being copied first. Everything
    this function refuses is a layout where those strides would not describe the
    memory the kernel is about to walk.
    """
    if _ext is None:
        return False
    if not _addressable(src, dst, 1):
        return False

    height, width = dst.shape
    pitch, dst_pitch = src.strides[0], dst.strides[0]
    # The span each view actually owns, from its own first byte to its last.
    # Passing these lets the kernel cross-check the geometry it was handed
    # against the buffer it was pointed at, instead of trusting either alone.
    src_len = pitch * (height - 1) + width * 4
    dst_len = dst_pitch * (height - 1) + width

    _ext.bgra_to_gray_into(
        src.ctypes.data, src_len, dst.ctypes.data, dst_len,
        width, height, pitch, dst_pitch,
    )
    return True


@raises_ours
def describe_texture(frame) -> Dict[str, Any]:
    """
    Read the Direct3D description of a live :class:`~rapidshot.frame.Frame`.

    Args:
        frame: A Frame that has not been released.

    Returns:
        Dimensions, format and flags of the underlying texture.

    Raises:
        RuntimeError: If the extension is unavailable.
        FrameReleasedError: If the frame was already released.
    """
    return dict(require().describe_texture(_texture_address(frame)))


@raises_ours
def texture_sharing_info(frame) -> Dict[str, Any]:
    """
    Report whether a frame's texture can be shared with another device.

    Stage 6 needs the captured surface visible to the DirectML device. Desktop
    duplication surfaces are not created with sharing flags, so
    ``needs_intermediate_copy`` is expected to be True — meaning the interop has
    to route through a shared intermediate resource rather than binding the
    duplicated surface directly.
    """
    return dict(require().texture_sharing_info(_texture_address(frame)))


def _warn_of_old_preprocessor(name, width, height) -> None:
    warn_caller(
        f"RapidShot 3.0 removes {name}. Use rapidshot.GpuConverter(frame, size=({int(width)}, {int(height)})). It "
        'averages pixels when it shrinks a picture; sampling="nearest" skips them, as this class does. For scale '
        "and bias it has normalize, mean and std.", DeprecationWarning)


class GpuPreprocessor:
    """
    Gone in 3.0: use :class:`rapidshot.GpuConverter`.

    Converts captured frames into model-ready NCHW float32 tensors, on the GPU.

    Replaces the staging read, color conversion, resize and normalisation that
    the CPU path spends roughly 8 ms/frame on at 1080p. Built once for a given
    output size and reused, so the per-frame path allocates nothing.

    ::

        pre = GpuPreprocessor(frame, 640, 640)
        with camera.grab_frame() as frame:
            pre.process(frame)            # stays on the GPU

    Args:
        frame: A live Frame, used to bind to the capture device.
        out_width / out_height: Model input size; the shader resizes to it.
    """

    @raises_ours
    def __init__(self, frame, out_width: int, out_height: int) -> None:
        ext = require()
        _warn_of_old_preprocessor("GpuPreprocessor", out_width, out_height)
        self._impl = ext.GpuPreprocessor(
            _texture_address(frame), int(out_width), int(out_height)
        )
        self.out_width = int(out_width)
        self.out_height = int(out_height)

    @raises_ours
    def process(self, frame, scale: float = 1.0, bias: float = 0.0,
                bgr: bool = False) -> None:
        """
        Convert one frame. Nothing is copied to the CPU.

        Converts the frame's **region**, not the whole texture. A camera created
        with ``region=`` hands back frames whose texture is still the whole
        output; until 2026-09-14 this resized the entire monitor into a
        correctly shaped tensor. On a rotated display the region is not
        translated and the whole unrotated texture is converted, as before.

        Args:
            frame: A live Frame.
            scale / bias: Applied as ``value * scale + bias`` after the 0..1
                texture fetch. Defaults give 0..1; use scale=2, bias=-1 for -1..1.
            bgr: Emit BGR channel order instead of RGB.
        """
        self._impl.process(_texture_address(frame), scale, bias, bgr,
                           crop=_texture_crop(frame, None))

    @raises_ours
    def read_back(self):
        """
        Copy the tensor to the CPU as a NumPy array of shape (1, 3, H, W).

        Verification and debugging only — this reintroduces the CPU round-trip
        the GPU path exists to avoid.
        """
        import numpy as np

        # The extension hands back raw bytes, not a list of floats: a list cost
        # one Python object per element and dominated the readback benchmark it
        # was meant to price. `frombuffer` is a reinterpret, not a conversion.
        flat = np.frombuffer(self._impl.read_back(), dtype=np.float32)
        return flat.reshape(1, 3, self.out_height, self.out_width)

    @property
    def shape(self):
        """Tensor shape as (1, 3, H, W)."""
        return tuple(self._impl.shape)

    @property
    def output_buffer_address(self) -> int:
        """GPU buffer address, for DirectML binding (milestone 3b)."""
        return int(self._impl.output_buffer_address)

    def __repr__(self) -> str:
        return f"<GpuPreprocessor -> {self.shape}>"


@raises_ours
def probe_d3d12_sharing(frame) -> Dict[str, Any]:
    """
    Test whether a captured frame can be opened on a D3D12 device.

    DirectML runs on D3D12, so this is the precondition for zero-copy inference.
    Each step of the chain reports separately, so a failure identifies which
    link broke rather than just that the chain did.

    Returns a dict containing at least ``zero_copy_possible``; on failure it also
    carries ``failed_at``, ``error`` and an ``interpretation`` describing the
    fallback.
    """
    return dict(require().probe_d3d12_sharing(_texture_address(frame)))


class GpuPreprocessor12:
    """
    Gone in 3.0: use :class:`rapidshot.GpuConverter`.

    Like :class:`GpuPreprocessor`, but the tensor lands on the **DirectML device**.

    The D3D11 version produces a correct tensor that DirectML can never reach:
    D3D11 shares only 2D textures, never buffers, so a D3D11-written buffer has
    no route to a D3D12 device. Running the same shader on D3D12 removes that
    problem — the captured texture *is* shareable, and the output buffer is then
    already resident where DirectML binds.

    Use this when the tensor is destined for inference; use the D3D11 version
    when you just want GPU-side preprocessing.

    Args:
        frame: A live Frame, used to pick the adapter and validate shareability.
        out_width / out_height: Model input size.

    Raises:
        RuntimeError: If the frame's texture is not shareable — checked at
            construction rather than on the first dispatch.
    """

    @raises_ours
    def __init__(self, frame, out_width: int, out_height: int) -> None:
        ext = require()
        _warn_of_old_preprocessor("GpuPreprocessor12", out_width, out_height)
        self._impl = ext.GpuPreprocessor12(
            _texture_address(frame), int(out_width), int(out_height)
        )
        self.out_width = int(out_width)
        self.out_height = int(out_height)

    @raises_ours
    def process(self, frame, scale: float = 1.0, bias: float = 0.0,
                bgr: bool = False) -> None:
        """Convert one frame. The result stays on the DirectML device.

        Converts the frame's **region**, not the whole texture. A camera
        created with ``region=`` hands back frames whose texture is still the
        whole output; until 2026-09-14 this resized the entire monitor into a
        correctly shaped tensor. On a rotated display the region is not
        translated and the whole unrotated surface is converted, as before.
        """
        # The texture address alone is not an identity -- COM addresses get
        # recycled -- so the frame's source_id goes with it. See Frame.source_id.
        self._impl.process(_texture_address(frame), scale, bias, bgr,
                           source_id=getattr(frame, "source_id", 0),
                           crop=_texture_crop(frame, None))

    @raises_ours
    def read_back(self):
        """Copy the tensor to the CPU as (1, 3, H, W). Verification only."""
        import numpy as np

        # Raw bytes rather than a list of floats — see the note on the D3D11
        # preprocessor's read_back.
        flat = np.frombuffer(self._impl.read_back(), dtype=np.float32)
        return flat.reshape(1, 3, self.out_height, self.out_width)

    @property
    def shape(self):
        return tuple(self._impl.shape)

    @property
    @raises_ours
    def shared_output_handle(self) -> int:
        """
        Shared NT handle for the tensor, for a consumer on another device or API.

        This is what CUDA's ``cudaImportExternalMemory`` takes with
        ``cudaExternalMemoryHandleTypeD3D12Resource``. Pair it with
        :attr:`output_byte_size`, which is the size such an importer must map.

        **Borrowed, not owned.** It is closed when this preprocessor is dropped;
        do not close it yourself, and do not use it after that point.
        """
        return int(self._impl.shared_output_handle)

    @property
    def output_byte_size(self) -> int:
        """Size of the tensor in bytes — what an importer must map."""
        return int(self._impl.output_byte_size)

    @property
    def adapter_luid(self) -> bytes:
        """
        LUID of the adapter holding the tensor, as 8 little-endian bytes.

        The tensor is not cross-adapter, so only a consumer on *this* adapter
        can import it. CUDA exposes the same identity via ``cuDeviceGetLuid``,
        which is how a caller picks the right device — and how it finds out
        there isn't one. That is the ordinary hybrid-laptop case: capture runs
        on the iGPU, CUDA reports exactly one device, and it is the wrong one,
        so counting devices cannot detect the mismatch.
        """
        return bytes(self._impl.adapter_luid)

    @property
    def output_resource_address(self) -> int:
        """
        Address of the ``ID3D12Resource`` holding the tensor.

        This is what ``OrtDmlApi::CreateGPUAllocationFromD3DResource`` takes.
        """
        return int(self._impl.output_resource_address)

    @property
    def output_gpu_address(self) -> int:
        """GPU virtual address of the tensor buffer."""
        return int(self._impl.output_gpu_address)

    def __repr__(self) -> str:
        return f"<GpuPreprocessor12 -> {self.shape} on the DirectML device>"


@raises_ours
def probe_onnxruntime(dll_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Check that ONNX Runtime is reachable from the native shim.

    Loads ``onnxruntime.dll`` at runtime rather than linking against it, so ORT
    stays an optional dependency.

    **Never loads by name.** With no ``dll_path`` this probes the DLL that
    ships with the installed ``onnxruntime`` Python package
    (:func:`onnxruntime_dll_path`), and reports ``loaded: False`` without
    loading anything if that package is absent. A given path must name an
    existing file, and is resolved to an absolute one before it is loaded.

    It used to pass the bare name ``onnxruntime.dll`` to ``LoadLibraryW``,
    which walks the DLL search path. That finds whatever ONNX Runtime comes
    first -- on Windows 11 usually the copy the OS ships in System32 (1.17),
    not the package's -- and, where no such copy exists, carries on into the
    working directory and ``PATH``, where a planted DLL would run. Since
    :func:`rapidshot.capabilities` and :func:`rapidshot.diagnose` call this,
    that search happened whenever someone asked for a diagnostic.

    Returns:
        ``loaded``, ``version``, ``max_api_version`` and
        ``supported_api_versions``; on failure, ``error`` and a ``hint``.
    """
    from pathlib import Path

    if dll_path is None:
        dll_path = onnxruntime_dll_path()
        if dll_path is None:
            return {"dll": None, "loaded": False,
                    "error": "the onnxruntime Python package is not installed",
                    "hint": "Install onnxruntime (or onnxruntime-gpu / "
                            "onnxruntime-directml), or pass the full path of "
                            "an onnxruntime.dll."}
    resolved = Path(dll_path).resolve()
    if not resolved.is_file():
        return {"dll": str(dll_path), "loaded": False,
                "error": f"no such file: {resolved}",
                "hint": "Pass the full path of an existing onnxruntime.dll; "
                        "loading by bare name is not supported."}
    return dict(require().probe_onnxruntime(str(resolved)))


def onnxruntime_dll_path() -> Optional[str]:
    """
    Locate the ``onnxruntime.dll`` that ships with the installed Python package.

    Returns None if onnxruntime is not installed.
    """
    try:
        import onnxruntime
    except ImportError:
        return None
    from pathlib import Path

    package = Path(onnxruntime.__file__).parent
    candidate = package / "capi" / "onnxruntime.dll"
    if candidate.exists():
        return str(candidate)
    found = list(package.rglob("onnxruntime.dll"))
    return str(found[0]) if found else None


@raises_ours
def probe_shareable_buffers() -> Dict[str, Any]:
    """
    Report which D3D11 buffer configurations can be shared with D3D12.

    A diagnostic kept because its answer is surprising and load-bearing: on
    Windows, **no** D3D11 buffer configuration is shareable. Only 2D
    non-mipmapped textures can be shared, so a tensor written by a D3D11 compute
    shader cannot be handed to DirectML — the conversion has to happen on the
    D3D12 device instead.

    Returns a dict with ``d3d12_available`` and a ``candidates`` mapping, each
    entry reporting how far that configuration got (created / shared_handle /
    opened_on_d3d12) and a ``usable`` verdict.
    """
    return dict(require().probe_shareable_buffers())


@raises_ours
def probe_cross_adapter(
    width: int = 1920, height: int = 1080, iterations: int = 50
) -> Dict[str, Any]:
    """
    Report whether a frame can be moved to a second adapter, and what it costs.

    On a hybrid-GPU laptop Desktop Duplication only runs against the adapter
    driving the display, so a GPU-resident frame is produced on the iGPU while
    the model usually lives on the dGPU. Getting it across means a cross-adapter
    shared heap.

    Two corrections worth carrying: the shared heap lives in **system memory**,
    not either adapter's VRAM — this is not peer-to-peer VRAM-to-VRAM DMA — and
    the mechanism is ``D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER``, not
    ``IDXGIAdapter3`` (which is video-memory budgeting).

    The timing covers the half Rapidshot owns: the copy from a GPU-local texture
    on the capture adapter into the shared heap. Check ``representative`` before
    quoting the number — it is False when the only available second adapter is
    WARP, which proves the mechanism works but says nothing about the cost of a
    real iGPU-to-dGPU transfer.

    Returns a dict with ``adapters``, ``supported``, ``representative``,
    ``copy_ms_min`` / ``copy_ms_median``, ``throughput_mb_s``, and the
    ``CrossAdapterRowMajorTextureSupported`` capability for both devices. When
    sharing is not possible, ``supported`` is False and ``reason`` says why.
    """
    return dict(
        require().probe_cross_adapter(
            width=width, height=height, iterations=iterations
        )
    )


def _source_id(frame) -> int:
    """Which duplicator produced this frame, for cache keys.

    A texture address alone is not an identity: COM addresses are recycled, so
    a released surface and a later unrelated one can share a pointer. See
    ``Frame.source_id``.
    """
    return int(getattr(frame, "source_id", 0))


class CrossAdapterTransfer:
    """Carries captured frames to a second GPU (ROADMAP.md 6.1).

    On a hybrid laptop Desktop Duplication only runs against the adapter that
    drives the display, so a GPU-resident frame lands on the iGPU while the
    model usually lives on the dGPU. This moves it across through a shared
    cross-adapter heap, with no CPU round-trip.

    Build one per capture session and reuse it. The heap and both placed
    resources are allocated up front, because none of them depend on the frame;
    only the copy is per-frame work.

        transfer = native.cross_adapter_transfer(frame)
        with camera.grab_frame() as frame:
            transfer.transfer(frame)
            # consume transfer.destination_resource_address on the other adapter

    The frame passed to :meth:`transfer` must have the same dimensions and DXGI
    format as the one the transfer was built from; rebuild it after a
    resolution or SDR/HDR mode change.

    Pixels cross losslessly in their source format; this layer does not convert
    HDR or 10-bit content to BGRA8. Inspect :attr:`dxgi_format` and
    :attr:`bytes_per_pixel` before interpreting the destination buffer.

    Note that the shared heap lives in **system memory**, not either adapter's
    VRAM. This is not peer-to-peer VRAM-to-VRAM DMA — the win is that a GPU copy
    engine moves the bytes instead of CPU cores.
    """

    @raises_ours
    def __init__(self, frame):
        self._inner = require().CrossAdapterTransfer(_texture_address(frame))

    @raises_ours
    def transfer(self, frame) -> None:
        """Copy one frame across.

        Blocks until the source GPU has finished, so the frame is readable from
        the destination adapter when this returns. Other Python threads run
        meanwhile, so the copy may be queued behind a consumer that signals
        from one of them; see :meth:`wait_for_consumer`.
        """
        self._submit("transfer", frame)

    @raises_ours
    def _submit(self, name: str, frame):
        """Call the native method ``name`` with ``frame``."""
        try:
            return getattr(self._inner, name)(_texture_address(frame), _source_id(frame))
        except Exception as exc:
            # ExecuteCommandLists has no return value, so a later Signal failure
            # can leave real GPU work with no completion marker. The native
            # layer first tries a private fallback fence and checks for device
            # removal. Only the remaining, genuinely untrackable case reports
            # `submission_quarantined`.
            if self.submission_quarantined:
                quarantine = getattr(frame, "_quarantine_release", None)
                if quarantine is not None:
                    quarantine(str(exc))
            raise

    @raises_ours
    def read_back_destination(self) -> bytes:
        """Read the frame back through the destination device.

        Verification only — in production, bind
        :attr:`destination_resource_address` on that adapter instead. Rows are
        :attr:`row_pitch` bytes apart, which is padded to D3D12's 256-byte copy
        alignment and so is not always ``width * bytes_per_pixel``. Pixels stay
        in :attr:`dxgi_format`; this method performs no colour conversion.
        """
        return bytes(self._inner.read_back_destination())

    @raises_ours
    def transfer_with_reference(self, frame) -> bytes:
        """Transfer, and return a source-side copy of the same bytes.

        Verification only. Both copies come from one snapshot of the frame taken
        in a single command list, because the duplicated surface is live: copies
        submitted separately genuinely observe different pixels.
        """
        return bytes(self._submit("transfer_with_reference", frame))

    @raises_ours
    def transfer_async(self, frame) -> int:
        """Submit a transfer without blocking; returns the fence value to await.

        :meth:`transfer` blocks until the copy completes, and on a hybrid
        laptop that is most of its cost -- measured 2026-08-22 at 2.67 ms of a
        2.70 ms transfer (Intel iGPU to RTX 4060, 2560x1600). This hands the
        calling thread back instead and leaves synchronisation to you::

            value = transfer.transfer_async(frame)
            ...                                   # your work overlaps the copy
            transfer.wait_shared_fence(value)     # or wait GPU-side, below

        Measured against the blocking path with 2 ms of consumer work per
        frame: **wall clock 6.22 -> 3.59 ms (42% faster), and 98% of
        calling-thread time returned.** The gain is real overlap, not
        bookkeeping -- the copy runs while the caller works.

        It still waits for the *previous* submission before recording, because
        the command allocator cannot be reset while the GPU is reading it, so
        this pipelines to depth one. Frame N's copy overlaps whatever you do
        next; you pay at the start of frame N+1 only if the GPU has not
        finished.

        A consumer on the destination adapter can skip the CPU round-trip
        entirely by opening :attr:`shared_fence_handle` and waiting on it from
        its own queue.

        .. warning::

            **Every transfer reuses one destination buffer, and this fence
            says nothing about the consumer.** It reports that the *copy*
            finished. If your consumer is still reading frame N when you submit
            frame N+1, the copy overwrites the buffer underneath it and the
            consumer silently reads a mixture -- nothing raises.

            Measured 2026-08-22 over a 60-frame loop whose consumer was slower
            than the producer: **28 of 60 frames were wrong** without a
            handshake, and 0 with one. With a fast consumer the same loop shows
            no corruption at all over 100 frames, which is why this is easy to
            miss until a real workload arrives.

            If your consumer is asynchronous, use :meth:`set_consumer_fence`
            and :meth:`wait_for_consumer`. If it synchronises on the CPU
            between frames, you do not need them.
        """
        value = int(self._submit("transfer_async", frame))
        # Keep the captured surface acquired until this copy finishes.
        #
        # The duplicated surface is only valid between AcquireNextFrame and
        # ReleaseFrame, and this call returns while the GPU is still reading
        # it. The documented idiom -- `with camera.grab_frame() as frame:` --
        # releases at scope exit, so without this the surface goes back to DXGI
        # mid-copy, DXGI recycles it, and the destination silently receives a
        # blend of two frames. Nothing raises; the pixels are just wrong.
        #
        # Releasing therefore waits for this fence. That does not undo the
        # async win: the calling thread is free between submit and release, and
        # a consumer that waits GPU-side on `shared_fence_handle` pays nothing
        # extra, because by the time it releases the copy has long finished.
        defer = getattr(frame, "defer_release_until", None)
        if defer is not None:
            defer(lambda: self.wait_shared_fence(value),
                  quarantine_on_failure=True)
        return value

    @raises_ours
    def transfer_async_with_reference(self, frame) -> int:
        """Submit an async transfer that also snapshots the source. Diagnostic.

        The async counterpart of :meth:`transfer_with_reference`. Both copies
        come from one frozen snapshot taken in a single command list, so they
        describe the same pixels even though the duplicated surface is live.

        Unlike the blocking form this returns the **fence value**, not the
        bytes -- the copies have not happened yet when it returns. Wait, then
        read both sides::

            value = transfer.transfer_async_with_reference(frame)
            transfer.wait_shared_fence(value)
            assert transfer.read_back_source() == transfer.read_back_destination()

        Verification only, and expensive: it adds a source-side readback that
        the normal path does not perform. Do not use it in a capture loop.
        """
        value = int(self._submit("transfer_async_with_reference", frame))
        # Same reasoning as `transfer_async`: the duplicated surface stays valid
        # only until ReleaseFrame, and this returns while the GPU is still
        # reading it. Without deferring, `with camera.grab_frame()` hands the
        # surface back mid-copy and both readbacks describe a blend of frames.
        defer = getattr(frame, "defer_release_until", None)
        if defer is not None:
            defer(lambda: self.wait_shared_fence(value),
                  quarantine_on_failure=True)
        return value

    @raises_ours
    def read_back_source(self) -> bytes:
        """Source-side bytes captured by :meth:`transfer_async_with_reference`.

        Empty until that method has run and its fence has been waited on. Rows
        are :attr:`row_pitch` bytes apart, exactly as for
        :meth:`read_back_destination`, so the two are comparable directly.
        """
        return bytes(self._inner.read_back_source())

    @raises_ours
    def probe_transfer_phases(self, frame, iterations: int = 200,
                              use_cache: bool = True) -> dict:
        """Split one transfer into phases, in microseconds.

        Returns ``{phase: {"min": us, "median": us}}`` for ``open``, ``record``,
        ``submit``, ``signal``, ``wait`` and ``close``.

        **Read ``wait`` as the median, not the minimum.** It is bimodal: near
        zero whenever the GPU has already finished, and the full copy time when
        it has not, so a minimum reports the lucky case as if it were typical.

        ``use_cache`` toggles the shared-handle cache, so the two can be
        compared inside one harness rather than across two runs whose machine
        state differs.
        """
        return dict(self._inner.probe_transfer_phases(
            _texture_address(frame), int(iterations), bool(use_cache),
            _source_id(frame)))

    @property
    def submission_quarantined(self) -> bool:
        """True when a submission could not be proven complete or failed.

        The catastrophic post-submit case: `ExecuteCommandLists` has no return
        value, so a later `Signal` failure can leave real GPU work with no
        completion marker while the device still reports itself alive. Real GPU
        work may still be reading the source surface, so releasing the DXGI
        frame would hand a live buffer back to the compositor.

        Capture keeps the frame unreleased when this is set. Exposed because a
        caller holding its own resources needs the same signal.
        """
        try:
            return bool(self._inner.submission_quarantined)
        except Exception:
            return False

    @raises_ours
    def wait_shared_fence(self, value: int) -> None:
        """Block until the shared fence reaches ``value``. 0 returns at once."""
        self._inner.wait_shared_fence(int(value))

    @raises_ours
    def set_consumer_fence(self, handle: int) -> None:
        """Adopt the consumer's fence so the producer can wait on it.

        `handle` is a shared NT handle for a D3D12 fence that the consumer
        signals once it has finished reading the destination buffer. A CUDA
        consumer produces one by importing this transfer's own fence style --
        ``cuImportExternalSemaphore`` then ``cuSignalExternalSemaphoresAsync``
        -- which is verified to work across vendors here: CUDA on an NVIDIA
        dGPU signalled a fence created by an Intel iGPU's D3D12 device and the
        producer observed it.

        Opened once on the source device; calling again replaces it.
        """
        self._inner.set_consumer_fence(int(handle))

    @raises_ours
    def wait_for_consumer(self, value: int) -> None:
        """Make the next copy wait until the consumer has reached `value`.

        **Every transfer reuses one destination buffer.** The producer fence
        only says "the copy finished"; it says nothing about whether the
        consumer is still reading. Without this, an asynchronous consumer that
        waits GPU-side on :attr:`shared_fence_handle` can still be reading
        frame N when the copy for frame N+1 overwrites the allocation under it
        -- the two frames blend, and nothing raises.

        The wait is queued on the source queue, so it orders ahead of the next
        copy without blocking the calling thread. The loop is::

            transfer.set_consumer_fence(consumer_handle)   # once
            v = transfer.transfer_async(frame)             # frame N
            # consumer waits for v GPU-side, reads, signals consumer fence = N
            transfer.wait_for_consumer(N)                  # before frame N+1
            v = transfer.transfer_async(next_frame)

        A consumer that synchronises on the CPU between frames does not need
        this; one that stays asynchronous does.
        """
        self._inner.wait_for_consumer(int(value))

    @property
    @raises_ours
    def shared_fence_completed(self) -> int:
        """Value the shared fence has actually reached on the GPU.

        Diagnostic. :attr:`shared_fence_submitted` is what was handed to the
        queue; this is what has completed.
        """
        return int(self._inner.shared_fence_completed)

    @property
    @raises_ours
    def shared_fence_submitted(self) -> int:
        """Highest value submitted to the shared fence so far."""
        return int(self._inner.shared_fence_submitted)

    @property
    @raises_ours
    def shared_fence_handle(self) -> int:
        """NT handle for the cross-adapter fence, for a GPU-side wait.

        Open it on the destination adapter with
        ``ID3D12Device::OpenSharedHandle`` and wait on it from that queue, so
        the copy and the consuming work overlap with no CPU involvement. The
        fence is created with ``SHARED | SHARED_CROSS_ADAPTER``, which is the
        only configuration both adapters can observe.

        Waiting on this tells you the copy landed. It does **not** coordinate
        the other direction: see the warning on :meth:`transfer_async` about
        the shared destination buffer, and :meth:`wait_for_consumer` for the
        return path.

        Borrowed, like :attr:`shared_destination_handle`: closed when this
        transfer is dropped, and likewise **not yours to close**.
        """
        return int(self._inner.shared_fence_handle)

    @property
    def cached_texture_address(self) -> int:
        """Raw pointer of the capture texture currently cached, or 0.

        Opening the captured texture is cached per texture rather than redone
        per frame. Measured 2026-08-22, Intel iGPU to RTX 4060: that removed
        268 us of opening and 114 us of closing from every transfer, 10.3% of
        the whole. Keyed on the pointer, so a changed surface reopens.

        Exposed because the cache produces identical output either way, so a
        change that silently disabled it would be a large regression with no
        visible symptom -- tests assert on this key, not on pixels.
        """
        return int(self._inner.cached_texture_address)

    @property
    def cached_source_id(self) -> int:
        """``source_id`` of the cached capture texture, or 0.

        The other half of the cache key. The texture address alone is not an
        identity, so tests assert on both.
        """
        return int(self._inner.cached_source_id)

    @property
    @raises_ours
    def shared_destination_handle(self) -> int:
        """NT handle for the destination heap, for a consumer on that adapter.

        This is what makes the Optimus path complete. Capture runs on the
        integrated GPU, so the Stage 6 tensor lands on an adapter CUDA cannot
        see (ROADMAP.md 6.1); the frame crosses here, and this handle is how a
        consumer on the destination adapter gets at it.

        **Import it as a heap, not a resource.** The transferred buffers are
        *placed* resources and cannot be shared at all -- ``CreateSharedHandle``
        refuses them with E_INVALIDARG on both devices, which
        ``probe_shared_handles()`` demonstrates. So the shared object is the
        heap, and CUDA imports it as
        ``CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP`` (4), size
        :attr:`total_bytes`, offset 0. This differs from
        :attr:`GpuPreprocessor12.shared_output_handle`, which is a committed
        resource and imports as type 5.

        **Borrowed, not owned. Do not close it.** This transfer closes it on
        drop, and Windows recycles handle *values* -- so closing it yourself
        leaves the transfer holding a number that may by then name an unrelated
        file, event or socket, which it will duly close later. Import from it
        and leave it alone.

        A consumer holding the integer, or a device pointer mapped from it, has
        nothing that looks wrong once the transfer is gone, so keep the
        transfer alive for as long as anything reads the frame. If you need an
        independently owned handle, duplicate it with ``DuplicateHandle``.

        Verified 2026-08-22 on an Intel iGPU -> RTX 4060 pair: the imported
        buffer reads byte-identical to :meth:`read_back_destination`, and
        observes later :meth:`transfer` calls without re-importing.
        """
        return int(self._inner.shared_destination_handle)

    @raises_ours
    def probe_shared_handles(self) -> list:
        """Which objects on this transfer will yield a shareable NT handle.

        Diagnostic, for bringing up a new adapter pairing: the answer is a
        property of the driver pair, and this project has verified exactly one
        (Intel iGPU to NVIDIA dGPU). Run it before assuming
        :attr:`shared_destination_handle` behaves the same elsewhere.

        Leaks nothing -- every handle it mints is closed before returning, so
        the result reports whether each call is permitted rather than handing
        back handles to clean up.

        Returns a list of dicts with ``label``, ``cuda_handle_type``
        (4 = D3D12_HEAP, 5 = D3D12_RESOURCE), ``ok``, and ``error`` when not ok.
        """
        return [dict(row) for row in self._inner.probe_shared_handles()]

    @property
    @raises_ours
    def destination_resource_address(self) -> int:
        """Address of the ``ID3D12Resource`` on the destination adapter.

        Borrowed, not owned: valid only while this object is alive.
        """
        return int(self._inner.destination_resource_address)

    @property
    @raises_ours
    def destination_device_address(self) -> int:
        return int(self._inner.destination_device_address)

    @property
    @raises_ours
    def source(self) -> str:
        return self._inner.source

    @property
    @raises_ours
    def destination(self) -> str:
        return self._inner.destination

    @property
    @raises_ours
    def destination_is_software(self) -> bool:
        """True when the only second adapter is WARP.

        The path is exercised in full, but timings from it say nothing about a
        real iGPU-to-dGPU move.
        """
        return bool(self._inner.destination_is_software)

    @property
    def total_bytes(self) -> int:
        return int(self._inner.total_bytes)

    @property
    def dxgi_format(self) -> int:
        """Numeric DXGI_FORMAT of the raw pixels in the shared destination."""
        return int(self._inner.dxgi_format)

    @property
    def bytes_per_pixel(self) -> int:
        """Storage bytes per pixel for :attr:`dxgi_format`."""
        return int(self._inner.bytes_per_pixel)

    @property
    def row_pitch(self) -> int:
        return int(self._inner.row_pitch)

    @property
    def width(self) -> int:
        return int(self._inner.width)

    @property
    def height(self) -> int:
        return int(self._inner.height)

    def __repr__(self) -> str:
        return (f"<CrossAdapterTransfer {self.width}x{self.height} "
                f"{self.source!r} -> {self.destination!r}>")


def cross_adapter_transfer(frame) -> CrossAdapterTransfer:
    """Build a :class:`CrossAdapterTransfer` for frames shaped like this one.

    Raises RuntimeError if this system has only one adapter, since there is then
    nowhere to transfer to. Check ``rapidshot.topology_info()`` first if you
    need to branch on that rather than handle an exception.
    """
    return CrossAdapterTransfer(frame)


@raises_ours
def device_address(frame) -> int:
    """
    Address of the ``ID3D11Device`` that owns a frame's texture.

    Borrowed, not owned: valid only while the capture session is alive.
    """
    return int(require().get_device_pointer(_texture_address(frame)))


def _texture_address(frame, *, leased: bool = False) -> int:
    """
    Integer address of a Frame's ID3D11Texture2D.

    Accessing ``frame.d3d11_texture`` raises if the frame was released, which is
    what we want — the pointer would otherwise be dangling by the time it
    reached Rust.

    Only a caller that orders its reads by the frame's lease says ``leased``. The
    others order them through the capture device's context, which the thread of a
    frame-bus consumer must not touch.
    """
    from rapidshot.util.ctypes_helpers import pointer_to_address

    if not leased and getattr(frame, "_ring_lease", None) is not None:
        raise TypeError("frames of a SharedFrameBus can only be used with GpuConverter")

    texture = frame.d3d11_texture
    address = pointer_to_address(texture)
    if not address:
        raise ValueError("Frame's texture pointer is null")
    return int(address)
