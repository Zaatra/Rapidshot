"""`GpuConverter` and `GpuTensor` — the 2.6 transform boundary (ROADMAP § 7.2).

Two objects, and the split between them is the point:

``GpuConverter``
    Owns the D3D12 pipeline and the output buffer. Built once, reused per
    frame. Configured with size, dtype, layout, sampling and normalisation.

``GpuTensor``
    A *handle* to the converter's output, and the only place framework interop
    lives. ``.to_torch()``, ``.to_cupy()`` and ``.to_dlpack()`` are here.

**Why not on `Frame`.** ROADMAP § 7.2 is explicit: a `Frame` is a captured
surface, not a tensor. Putting DLPack on it would promise that any frame can
become a model input, when what actually makes that true is a transform that
has to be configured and that allocates a buffer. Keeping the boundary at the
transform output means the type you can export from is the type that was
produced *for* export.

**What is verified where.** The conversion itself — every dtype, both sampling
modes — is verified on Machine A against live capture in
``tests/test_gpu_converter.py``. The CUDA export path is **not** verified on
Machine A, which has an Intel iGPU and no CUDA device at all; it needs Machine
B. ROADMAP § 5's rule applies: anything not run before a release is not
verified for that release.
"""

from __future__ import annotations

import ctypes
import inspect
import logging
import math
from typing import Optional, Sequence, Tuple, Union
import warnings
import weakref

import numpy as np

from . import native
from .geometry import TensorGeometry, letterbox_target
# Region and crop translation is shared with native.GpuPreprocessor12, which
# needs it for the same reason and must not drift from this path.
from .native import _texture_crop, _validate_crop
from .util.errors import (
    NativeExtensionError, NotPossibleError, OperationFailedError, StateError, UnavailableError,
)

__all__ = ["GpuConverter", "GpuTensor", "TensorTransfer", "CrossAdapterRequired"]

logger = logging.getLogger(__name__)

# Mirrors examples/gpu_tensor_to_cupy.py, which stays as the worked example.
CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE = 5
CUDA_EXTERNAL_MEMORY_DEDICATED = 0x1

_DTYPE_BYTES = {"float32": 4, "float16": 2, "uint8": 1}
# Every dtype a converter can report, including P010's uint16, which is not a
# dtype a caller can ask for.
_ITEMSIZE = dict(_DTYPE_BYTES, uint16=2)
_PIXEL_FORMATS = ("nv12", "p010")
_MATRICES = ("bt709", "bt601")
# Each tone map's native name. "auto" names the policy, the native side the
# curve, so "auto" can change curve without changing what callers pass.
_TONE_MAPS = {"none": None, "clip": "clip", "auto": "max_rgb"}
_OUTPUT_COLOR_SPACES = ("srgb",)
#: The native release whose GpuConverter12.process takes a tone map.
_TONE_MAP_SINCE = "0.3.0"
#: NV12 output accepts a tone map (an HDR desktop to SDR for an encoder) from
#: this version; older builds refuse it. Checked where it is asked for, not as
#: an install floor: nothing else needs this version.
_NV12_TONE_MAP_SINCE = "0.4.0"
#: The native release whose GpuConverter12 takes `pad`, for letterboxing, and a
#: `scale` and `bias` per colour, for a mean and std.
_LETTERBOX_SINCE = "0.8.0"
#: The native release whose GpuConverter12 compares its output with the last.
_CHANGES_SINCE = "0.9.0"
_FITS = ("stretch", "letterbox")
#: ``normalize="..."``: (mean, std) of 0..1 red, green, blue, as torchvision's
#: weights and OpenAI's CLIP publish them.
_NORMALIZATIONS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}


def _takes_tone_map(gpu_converter) -> bool:
    """Whether this native build's converter accepts ``tone_map``.

    ``require_feature`` gates on symbol names, and ``GpuConverter12`` exists
    in every 0.2 build too -- one too old would accept the converter and then
    fail on the first HDR frame with an unexpected-keyword ``TypeError``.
    """
    try:
        parameters = inspect.signature(gpu_converter.process).parameters.values()
    except (TypeError, ValueError):
        return True     # no signature to read; the call itself will say
    return any(p.name == "tone_map" or p.kind is p.VAR_KEYWORD for p in parameters)


def _takes_watch_changes(gpu_converter) -> bool:
    return hasattr(gpu_converter, "changed")


def _rgb(given) -> Sequence[float]:
    """One value or three as three floats, or nothing if it is neither."""
    try:
        values = [float(v) for v in ((given,) * 3 if np.ndim(given) == 0 else given)]
    except (TypeError, ValueError):
        return []
    return values if len(values) == 3 else []


def _scale_and_bias(normalize, mean, std, linear: bool):
    """What ``normalize``, ``mean`` and ``std`` make of a 0..1 value: ``value *
    scale + bias``, each one float, or red, green and blue where they differ.
    Extensions before 0.8.0 only take one."""
    if isinstance(normalize, str):
        if normalize not in _NORMALIZATIONS:
            raise ValueError(
                f"normalize must be True, False or one of {tuple(_NORMALIZATIONS)}, got {normalize!r}")
        if mean is not None or std is not None:
            raise ValueError(f"normalize={normalize!r} has a mean and std of its own; drop mean and std")
        mean, std = _NORMALIZATIONS[normalize]
    top = 1.0 if normalize else 255.0
    means = _rgb(0.0 if mean is None else mean)
    stds = _rgb(1.0 if std is None else std)
    if not means or not all(map(math.isfinite, means)):
        raise ValueError(f"mean must be one number or (red, green, blue), got {mean!r}")
    if not stds or not all(0 < v < math.inf for v in stds):
        raise ValueError(f"std must be one number above 0 or (red, green, blue), got {std!r}")
    # The mistake that nothing else would show: the model runs, and is worse.
    if normalize and max(means) > 1 and not linear:
        raise ValueError(
            f"mean={mean!r} is for 0 to 255, and normalize=True gives 0 to 1. Divide mean "
            "and std by 255, or pass normalize=False")
    if not normalize and 0 < max(means) <= 1:
        raise ValueError(
            f"mean={mean!r} is for 0 to 1, and normalize=False gives 0 to 255. Drop "
            "normalize=False, or multiply mean and std by 255")
    scale = tuple(top / s for s in stds)
    bias = tuple(0.0 - m / s for m, s in zip(means, stds))
    if len(set(scale)) == len(set(bias)) == 1:
        return scale[0], bias[0]
    return scale, bias


def _pad_rgb(pad_color, default: int) -> Tuple[float, float, float]:
    """``pad_color`` as display RGB in 0..1."""
    values = _rgb(default if pad_color is None else pad_color)
    if not values or not all(0 <= v <= 255 for v in values):
        raise ValueError(
            f"pad_color must be one value or (red, green, blue), each 0 to 255, got {pad_color!r}")
    return values[0] / 255.0, values[1] / 255.0, values[2] / 255.0


def _takes_letterbox(gpu_converter) -> bool:
    """Whether this native build's converter accepts ``pad``. Asked of the
    signature, as :func:`_takes_tone_map` does and for the same reason. The same
    release brought ``scale`` and ``bias`` per colour, which no signature shows."""
    try:
        parameters = inspect.signature(gpu_converter).parameters.values()
    except (TypeError, ValueError):
        return True     # no signature to read; the call itself will say
    return any(p.name == "pad" or p.kind is p.VAR_KEYWORD for p in parameters)


def _takes_rotation(gpu_converter) -> bool:
    """Whether this native build turns the picture of a rotated display (0.8.0).
    Asked of the signature, like :func:`_takes_letterbox`."""
    try:
        parameters = inspect.signature(gpu_converter.process).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return True
    return any(p.name == "rotation" or p.kind is p.VAR_KEYWORD for p in parameters)


def _require_0_8(gpu_converter, what: str) -> None:
    if not _takes_letterbox(gpu_converter):
        installed = native.extension_version() or "an unknown version"
        raise NativeExtensionError(
            f"{what} requires rapidshot-native >= {_LETTERBOX_SINCE}; the installed "
            f"extension is {installed}. Upgrade it, or rebuild it if you build it yourself.")


def _sdr_white_scale(nits: float) -> float:
    """SDR white in scRGB units, quantised to thousandths as
    :func:`rapidshot.core.hdr.to_bgra8` quantises it, so the GPU divides by
    exactly the number ``grab()`` divides by. Windows reports the level in
    thousandths of 80 nits, so a real setting loses nothing here."""
    return max(1, int(round(nits / 80.0 * 1000))) / 1000.0


class CrossAdapterRequired(UnavailableError, RuntimeError):
    """The tensor is on an adapter the consumer's CUDA device cannot see.

    Distinct from a bare RuntimeError because the two need different
    responses: this one is routine on any Optimus laptop and is fixed by
    transferring the frame first, whereas an import failure is a bug.
    """


def _load_cuda_driver():
    """``nvcuda.dll``, or an error naming the situation rather than the file.

    This module already separates the two answers a caller has to tell apart:
    :class:`CrossAdapterRequired`, which is routine on a hybrid laptop, and an
    import failure, which is a bug. A machine with no NVIDIA driver at all is a
    third case, and it was getting the least useful message of the three --
    ``OSError: [WinError 126] The specified module could not be found``, which
    names a DLL and not the reason it is missing.
    """
    try:
        return ctypes.WinDLL("nvcuda.dll")
    except OSError as exc:
        raise NotPossibleError(
            "the NVIDIA CUDA driver (nvcuda.dll) is not present on this "
            "machine, so a GPU tensor cannot be exported to CUDA. This is "
            "not the hybrid-laptop case CrossAdapterRequired describes: there "
            "is no CUDA driver to reach at all."
        ) from exc


class _Win32Handle(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("name", ctypes.c_void_p)]


class _HandleUnion(ctypes.Union):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("win32", _Win32Handle),
        ("nvSciBufObject", ctypes.c_void_p),
    ]


class _ExternalMemoryHandleDesc(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _HandleUnion),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _ExternalMemoryBufferDesc(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class GpuTensor:
    """A handle to a converter's output, still resident on the GPU.

    Returned by :meth:`GpuConverter.process`. It does **not** own the memory —
    the converter does, and reuses it every frame. So a tensor is only valid
    until the next ``process()`` call, exactly like the buffer underneath it.
    Exporting is cheap and the import is cached; what is not free is assuming
    the contents stand still.

    **Ordering is the caller's, and no API here provides it.** ``process()``
    blocks on the D3D12 fence, so the tensor is complete when it returns. It
    knows nothing about CUDA work queued against the same memory. A kernel
    still reading while the next dispatch lands reads a half-written frame —
    which surfaces as wrong numbers, never as an error. Call
    :meth:`sync` before reusing the buffer.
    """

    def __init__(self, converter: "GpuConverter") -> None:
        # Strong, and the only strong edge between the two: a tensor keeps
        # the memory it describes alive, and the converter holds its tensor
        # weakly, so nothing loops (see _CudaView).
        self._converter = converter

    @property
    def _cuda_view(self):
        return self._converter._cuda_view

    # -- description ------------------------------------------------------

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._converter.shape

    @property
    def dtype(self) -> str:
        return self._converter.dtype

    @property
    @native.raises_ours
    def changed(self) -> bool:
        """Whether this tensor differs from the one before it, in any bit.

        Compared on the GPU by a converter made with ``detect_changes=True``. A
        model given an unchanged tensor would only say again what it said last.
        The first tensor is a change. What it shows may still have moved on the
        screen: :meth:`to_screen` is of the newest frame."""
        converter = self._converter
        if not converter._detects_changes:
            raise StateError("this converter does not compare: make it with detect_changes=True")
        return converter._resized or converter._impl.changed

    @property
    def nbytes(self) -> int:
        """Bytes of this result: the regions the last call filled, not the
        whole buffer. See :attr:`GpuConverter.output_byte_size` for that."""
        count = 1
        for dim in self.shape:
            count *= dim
        return count * _ITEMSIZE[self.dtype]

    @property
    @native.raises_ours
    def shared_handle(self) -> int:
        """Borrowed NT handle. Owned by the converter; do not close it."""
        return self._converter._impl.shared_output_handle

    @property
    @native.raises_ours
    def adapter_luid(self) -> bytes:
        """LUID of the adapter holding this tensor, 8 little-endian bytes."""
        return bytes(self._converter._impl.adapter_luid())

    # -- back to the screen -----------------------------------------------

    @property
    def geometry(self) -> Tuple[TensorGeometry, ...]:
        """How the last :meth:`GpuConverter.process` placed the screen in this
        tensor, one :class:`TensorGeometry` for each region: scale, padding, and
        :meth:`TensorGeometry.to_screen`.

        They do not change with the next frame. Keep them where the model's
        answer comes later than that.
        """
        return self._converter._geometry()

    def to_screen(self, boxes, index: Optional[int] = None, *, clip: bool = True):
        """Map a model's boxes from tensor pixels to the desktop.

        Undoes everything between the two: letterbox or stretch, crop, the
        camera's region, the rotation of the display, and the position of the
        display or window. The result is in physical pixels of the virtual
        desktop, as :class:`rapidshot.Region` and ``SetCursorPos`` take them.

        Args:
            boxes: ``(left, top, right, bottom)`` in the last dimension, in
                pixels of this tensor: a list, a NumPy or CuPy array, or a Torch
                tensor. Further columns, such as confidence and class, are left
                as they are.
            index: which region of a batch the boxes are from. Only needed when
                there is more than one.
            clip: cut boxes off at the edge of what was converted (default). A
                model's boxes can reach into the padding, which is not on the
                screen, or is where another window or display is.

        Returns:
            A new array of the same kind, on the same device. Integers and half
            precision come back as wider floats: ``float16`` cannot hold every
            pixel above 2048.

        It is about the **last** frame converted, like the tensor itself; see
        :attr:`geometry`. A window is taken to be where it was when the frame was
        captured.
        """
        geometry = self.geometry
        if index is None:
            if len(geometry) != 1:
                raise ValueError(
                    f"this tensor holds {len(geometry)} regions; say with index= which one "
                    "the boxes are from")
            index = 0
        return geometry[index].to_screen(boxes, clip=clip)

    # -- CPU escape hatch -------------------------------------------------

    @native.raises_ours
    def numpy(self):
        """Copy to the CPU as a NumPy array. **Verification only.**

        This is the round-trip the whole path exists to avoid; ROADMAP § 3
        measures it as slower than doing the work on the CPU in the first
        place. It exists so tests can check the numbers.
        """
        return self._converter._slots(self._converter._impl.read_back())

    # -- framework interop ------------------------------------------------

    def to_cupy(self, device: Optional[int] = None):
        """Zero-copy ``cupy.ndarray`` view of this tensor.

        The external-memory import happens once and is cached: a capture loop
        pays nothing per frame to keep the view, because ``process()``
        overwrites the same buffer the array points at.

        Raises:
            CrossAdapterRequired: if no CUDA device matches this tensor's
                adapter — the ordinary Optimus case, where capture runs on the
                iGPU and the only CUDA device is the discrete GPU.
        """
        # The import covers every batch slot and is cached on the converter;
        # each call hands back a view of only the slots the last process()
        # filled.
        return self._converter._cuda_array(device)[: self.shape[0]]

    def to_dlpack(self):
        """DLPack capsule, for any framework implementing the protocol.

        Routed through CuPy, which already implements DLPack over a device
        pointer. That makes this CUDA-only, which matches what the tensor can
        actually reach: DirectML consumers bind
        :attr:`GpuConverter.output_resource_address` instead, and that is the
        vendor-neutral route ROADMAP § 8 documents.

        Uses ``__dlpack__()`` rather than CuPy's ``toDlpack()``, which is
        deprecated and emitted a ``VisibleDeprecationWarning`` on every call.
        The return type is unchanged -- both hand back a PyCapsule, and
        ``cupy.from_dlpack`` and ``torch.from_dlpack`` accept it either way
        (checked against CuPy 14.1.1 and Torch 2.11).
        """
        return self.to_cupy().__dlpack__()

    def to_torch(self, device: Optional[int] = None):
        """Zero-copy ``torch.Tensor`` sharing this tensor's memory.

        Goes through DLPack so no pixels move. The result aliases the
        converter's buffer, so the reuse warning in the class docstring
        applies to it too — clone it if you need it to outlive the next
        ``process()``.
        """
        # The CuPy view first: it refuses what cannot be exported at all (a
        # texture output, a tensor on a GPU CUDA cannot see) with the reason,
        # where importing Torch first answered a texture with "No module named
        # 'torch'" on a machine without Torch.
        array = self.to_cupy(device)
        import torch

        # from_dlpack is the documented zero-copy route; torch.as_tensor over
        # __cuda_array_interface__ would also work but copies on some versions,
        # which would silently undo the point of this method.
        #
        # The array is passed directly rather than as a capsule: Torch then
        # calls `__dlpack__` itself, which avoids CuPy's deprecated
        # `toDlpack()` and its per-call warning. A capsule is also single-use,
        # so handing over the object is the more forgiving of the two.
        return torch.from_dlpack(array)

    def sync(self) -> None:
        """Block until CUDA work against this memory has finished.

        A full stream synchronise — blunt, but correct. The version that
        overlaps instead of stalling needs a shared D3D12 fence imported with
        ``cuImportExternalSemaphore``; that is the same work ROADMAP § 6.1
        shipped for the cross-adapter path and has not been applied here.
        """
        if self._cuda_view is not None:
            self._cuda_view.sync()

    def __repr__(self) -> str:
        return (
            f"<GpuTensor {self.shape} {self.dtype} "
            f"({self.nbytes} bytes) on the capture adapter>"
        )


class _CudaView:
    """The ~60 lines of ctypes that ROADMAP § 7.2 asks be collapsed to one call.

    Kept private: it is an implementation detail of ``to_cupy()``, not an API.
    ``examples/gpu_tensor_to_cupy.py`` remains the worked, commented version.

    **Nothing here may point back at whatever points at it.** The converter
    holds this view and the array; the array's memory holds this view (its
    ``owner``); this view holds only the native converter. With no reference
    loop, the last owner to let go frees the mapping and then the D3D12
    resource at once. A loop left that to the cyclic collector, which runs
    some time later on whichever thread triggers it -- where the native classes
    before ``rapidshot-native`` 0.8.0 refuse to be dropped, and leak. Use
    :meth:`map` to build one.
    """

    @classmethod
    def map(cls, converter: "GpuConverter", device: Optional[int]):
        """``(view, array)``: the imported mapping and a CuPy array over it."""
        view = cls(converter, device)
        cp = view._cp
        # UnownedMemory because the allocation belongs to D3D12: CuPy must
        # not free it. `owner=view` keeps the mapping alive as long as any
        # array over it is.
        memory = cp.cuda.UnownedMemory(
            view._device_ptr, converter.output_byte_size, owner=view, device_id=view._device
        )
        array = cp.ndarray(
            converter._capacity_shape,
            dtype=cp.dtype(converter.dtype),
            memptr=cp.cuda.MemoryPointer(memory, 0),
        )
        return view, array

    def __init__(self, converter: "GpuConverter", device: Optional[int]) -> None:
        import cupy as cp

        self._cp = cp
        self._cuda = _load_cuda_driver()
        # Declared so ctypes converts each argument to the width the driver
        # reads, instead of guessing from the Python value.
        # _v2: the plain name is still exported, for programs from before 64-bit
        # device pointers, and always fails with 201 in a context of today's.
        self._cuda.cuMemFree_v2.argtypes = [ctypes.c_ulonglong]
        self._cuda.cuImportExternalMemory.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_ExternalMemoryHandleDesc)
        ]
        self._cuda.cuExternalMemoryGetMappedBuffer.argtypes = [
            ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_void_p,
            ctypes.POINTER(_ExternalMemoryBufferDesc),
        ]
        self._cuda.cuDestroyExternalMemory.argtypes = [ctypes.c_void_p]
        self._ext = ctypes.c_void_p()
        self._device_ptr = None
        # The native converter, not the Python one: it keeps the D3D12
        # resource and its shared handle alive for as long as the mapping
        # into them, without forming a loop through GpuConverter.
        self._owner = converter._impl

        self._device = (
            device if device is not None
            else _device_for_adapter(cp, bytes(converter._impl.adapter_luid()))
        )

        desc = _ExternalMemoryHandleDesc()
        ctypes.memset(ctypes.byref(desc), 0, ctypes.sizeof(desc))
        desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE
        desc.handle.win32.handle = ctypes.c_void_p(converter._impl.shared_output_handle)
        # The whole buffer, not this call's slots: the import is cached across
        # calls whose region count differs.
        nbytes = converter.output_byte_size
        desc.size = nbytes
        # A committed D3D12 resource is a dedicated allocation; omitting this
        # flag makes the import fail on some drivers and succeed on others.
        desc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED

        with cp.cuda.Device(self._device):
            # The import below is a driver-API call, and it needs a current
            # context. Entering the Device block does not create one: when this
            # is the first CUDA work in the process -- a fresh script doing
            # capture, convert, to_cupy() -- nothing has made the primary
            # context current yet, and the import fails with CUDA error 201
            # (INVALID_CONTEXT). cudaFree(0) is the runtime's documented way to
            # initialise it, and a no-op once it exists.
            cp.cuda.runtime.free(0)
            _check(
                self._cuda.cuImportExternalMemory(ctypes.byref(self._ext), ctypes.byref(desc)),
                "cuImportExternalMemory",
            )
            buf = _ExternalMemoryBufferDesc()
            ctypes.memset(ctypes.byref(buf), 0, ctypes.sizeof(buf))
            buf.offset = 0
            buf.size = nbytes
            ptr = ctypes.c_ulonglong()
            _check(
                self._cuda.cuExternalMemoryGetMappedBuffer(
                    ctypes.byref(ptr), self._ext, ctypes.byref(buf)
                ),
                "cuExternalMemoryGetMappedBuffer",
            )
            self._device_ptr = ptr.value

    def sync(self) -> None:
        with self._cp.cuda.Device(self._device):
            self._cp.cuda.runtime.deviceSynchronize()

    def close(self) -> None:
        # Teardown carries on past a failure -- the handles are dropped either
        # way -- but says so, rather than leaking a mapping without a trace.
        if self._device_ptr is not None or self._ext:
            # On its own device throughout: the driver calls use the calling
            # thread's current context, and this may be any thread.
            with self._cp.cuda.Device(self._device):
                self._cp.cuda.runtime.deviceSynchronize()
                if self._device_ptr is not None:
                    code = self._cuda.cuMemFree_v2(ctypes.c_ulonglong(self._device_ptr))
                    if code:
                        logger.warning(f"cuMemFree_v2 failed with CUDA error {code}")
                    self._device_ptr = None
                if self._ext:
                    code = self._cuda.cuDestroyExternalMemory(self._ext)
                    if code:
                        logger.warning(f"cuDestroyExternalMemory failed with CUDA error {code}")
                    self._ext = ctypes.c_void_p()
        # Unmapped first, then the resource may go.
        self._owner = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _check(code: int, what: str) -> None:
    if code != 0:
        raise OperationFailedError(f"{what} failed with CUDA error {code}")


def _cuda_device_luid(cuda, ordinal: int) -> bytes:
    """LUID of a CUDA device as the full 8 bytes.

    Raises RuntimeError naming the call and code if the driver cannot say.

    Read from the driver API rather than CuPy's device properties, which
    cannot be trusted for this. CuPy converts the fixed-size ``char luid[8]``
    field to Python bytes as though it were a C string, so the value stops at
    its first zero byte — and a LUID almost always contains one. The RTX 4060
    here reports 8 bytes as ``3234010000000000`` and CuPy hands back three.
    Comparing that against a real LUID never matches, on any adapter.
    """
    dev = ctypes.c_int()
    _check(cuda.cuDeviceGet(ctypes.byref(dev), ordinal), f"cuDeviceGet({ordinal})")
    buf = (ctypes.c_char * 8)()
    node_mask = ctypes.c_uint()
    _check(cuda.cuDeviceGetLuid(buf, ctypes.byref(node_mask), dev),
           f"cuDeviceGetLuid({ordinal})")
    return bytes(buf)


def _device_for_adapter(cp, luid: bytes) -> int:
    """Find the CUDA device sitting on a given adapter, by LUID.

    Counting devices cannot do this. On a hybrid laptop CUDA reports exactly
    one device and it is the *wrong* one — capture is on the iGPU. Matching
    LUIDs is what distinguishes "pick device 0" from "there is no device here".
    """
    count = cp.cuda.runtime.getDeviceCount()
    cuda = _load_cuda_driver()
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGetLuid.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint), ctypes.c_int
    ]
    # Harmless once CuPy has already initialised the driver; required when it
    # has not, because a device query before cuInit fails. Checked, because a
    # driver that will not start is not a hybrid laptop and must not be
    # reported as one.
    _check(cuda.cuInit(0), "cuInit")
    failures = []
    for index in range(count):
        try:
            if _cuda_device_luid(cuda, index) == luid[:8]:
                return index
        except RuntimeError as e:
            failures.append(str(e))
    if failures:
        # A device that could not be described may be the one on this
        # adapter, so "no device here" has not been established.
        raise OperationFailedError(
            f"could not match a CUDA device to the adapter holding this tensor "
            f"(LUID {luid.hex()}): {'; '.join(failures)}"
        )
    raise CrossAdapterRequired(
        f"no CUDA device is on the adapter holding this tensor (LUID {luid.hex()}); "
        f"{count} CUDA device(s) present, none matching. This is the ordinary "
        "hybrid-laptop case: capture is on the integrated GPU. Transfer the "
        "frame to the CUDA adapter first."
    )


class TensorTransfer:
    """Move a converted tensor to another adapter — ordering **B** of § 6.1.

    The library has always been able to move a *frame* across adapters and let
    the consumer convert on arrival (ordering A, ``native.CrossAdapterTransfer``).
    ROADMAP § 6.1 measured the other order — convert first, then move the much
    smaller result — and found it wins at every size at 2560×1600, and up to
    640² FP16 at 1080p. Selecting it was impossible until now: the converter
    writes a buffer and the frame transfer takes a texture.

    **The dtype is the decision.** What crosses is whatever the converter
    produced, so at 640² that is 1.64 MB as ``uint8``, 2.46 MB as
    ``float16``, or 4.92 MB as ``float32`` — against a 1080p frame's 8.29 MB
    or a 1600p frame's 16.38 MB. At 1080p, ``float16`` is on the winning side
    of § 6.1 and ``float32`` is not.

    Usage::

        converter = rapidshot.GpuConverter(frame, (640, 640), dtype="float16")
        transfer = rapidshot.TensorTransfer(converter)

        with camera.grab_frame() as frame:
            converter.process(frame)
            transfer.transfer()
        # the tensor is now readable on transfer.destination

    Raises:
        RuntimeError: if this machine has only one adapter — there is then
            nothing to transfer to, and ``GpuTensor.shared_handle`` already
            reaches the tensor where it is.
    """

    @native.raises_ours
    def __init__(self, converter: "GpuConverter") -> None:
        self._converter = converter
        self._impl = native.require_feature("TensorTransfer")(converter._impl)
        converter._transfers.add(self)

    @native.raises_ours
    def transfer(self) -> None:
        """Copy the converter's current output across. Blocks until complete.

        Call :meth:`GpuConverter.process` first: this moves whatever is in the
        buffer, and a buffer never written is zeros rather than an error.
        """
        if self._impl is None:
            raise StateError(
                "the GPU device this transfer reads from was lost, and its reader has a new converter: "
                "make another TensorTransfer from that")
        self._impl.transfer(self._converter._impl)

    @native.raises_ours
    def read_back_destination(self):
        """Destination-side bytes as a NumPy array. **Verification only.**"""
        return self._converter._slots(self._impl.read_back_destination())

    @property
    def source(self) -> str:
        """Adapter the tensor was produced on — the capture adapter."""
        return self._impl.source

    @property
    def destination(self) -> str:
        return self._impl.destination

    @property
    def destination_is_software(self) -> bool:
        """True when the destination is WARP.

        Machine A has no second hardware GPU, so its measurements land here.
        Only the *source* side of a WARP transfer is representative.
        """
        return bool(self._impl.destination_is_software)

    @property
    def total_bytes(self) -> int:
        """Bytes that cross — the whole point of choosing this ordering."""
        return int(self._impl.total_bytes)

    @property
    @native.raises_ours
    def shared_destination_handle(self) -> int:
        """Borrowed NT handle for the destination heap, for a consumer there.

        Owned by this transfer and closed with it; do not close it yourself.
        """
        return int(self._impl.shared_destination_handle)

    @property
    @native.raises_ours
    def destination_resource_address(self) -> int:
        """``ID3D12Resource`` address on the destination adapter."""
        return int(self._impl.destination_resource_address)

    @property
    @native.raises_ours
    def destination_luid(self) -> bytes:
        """LUID of the destination adapter, as 8 little-endian bytes.

        Pair with CUDA's ``cuDeviceGetLuid`` to find the device that can
        import the transferred tensor.
        """
        return bytes(self._impl.destination_luid())

    def __repr__(self) -> str:
        return (
            f"<TensorTransfer {self.total_bytes / 1e6:.2f} MB "
            f"{self.source!r} -> {self.destination!r}>"
        )


def _on_software_adapter(impl) -> bool:
    """Whether a native converter's adapter is a software one (WARP).

    By LUID against DXGI's list, in Python, so a released native extension
    answers it too. False whenever it cannot tell: a warning must never come
    from a guess.
    """
    try:
        luid = bytes(impl.adapter_luid())
    except Exception:  # noqa: BLE001 -- an extension without the getter
        return False
    from rapidshot.util.topology import software_adapter_luids

    return luid in software_adapter_luids()


class GpuConverter:
    """Resize, convert and normalise a captured frame, entirely on the GPU.

    Args:
        frame: A live frame, used to pick the adapter and check shareability.
            Nothing is read from it at construction.
        size: ``(width, height)`` of the output.
        dtype: ``"float32"``, ``"float16"``, or ``"uint8"`` for a resized
            BGRA frame rather than a tensor.
        layout: ``"nchw"`` (default) or ``"nhwc"`` for the float dtypes —
            ``(N, 3, H, W)`` or ``(N, H, W, 3)``, the same values in either
            order. ``uint8`` is inherently interleaved and must be ``"nhwc"``.
        sampling: ``"bilinear"`` (default) or ``"nearest"``.
        normalize: emit 0..1 (the default). ``False`` emits 0..255 instead.
            Note this is not a division: the capture format is UNORM, so the
            GPU hands the shader 0..1 already and the byte range is what has
            to be reconstructed. ``"imagenet"`` and ``"clip"`` emit 0..1 with the
            mean and std of torchvision's ImageNet weights, or of OpenAI's CLIP.
        mean, std: ``(value - mean) / std``, in the same dispatch: each one
            number, or ``(red, green, blue)`` **whatever ``bgr`` is**. In the
            range that ``normalize`` gives: 0..1, or 0..255 with ``False``; a
            mean that is plainly for the other range is refused. ``mean=0.5,
            std=0.5`` gives -1..1. Values that differ between the colours need
            rapidshot-native 0.8.0. Not for ``uint8`` or ``pixel_format``.
        bgr: emit BGR instead of RGB. Ignored for ``uint8``.
        pixel_format: ``"nv12"`` or ``"p010"`` for a 4:2:0 frame an encoder
            accepts, instead of a tensor. Mutually exclusive with ``dtype``,
            ``layout``, ``normalize`` and ``bgr``, which describe tensors.
        crop: ``(left, top, right, bottom)`` in **frame coordinates** — the
            same convention as :attr:`Frame.region` and ``dirty_rects`` — to
            convert only that part of the frame. ``None`` (default) is the
            whole frame. Overridable per call in :meth:`process`.
        matrix: ``"bt709"`` (default) or ``"bt601"``. YUV output only.
        full_range: ``False`` (default) for limited range — Y 16–235, what
            encoders assume — or ``True`` for 0–255. YUV output only.
        batch: most regions one :meth:`process` call can convert (default 1).
            The output buffer is allocated for this many at construction.
            Not available with ``pixel_format``.
        allow_linear: ``False`` (default) refuses a frame whose
            :attr:`~rapidshot.Frame.color_space` is ``"scrgb"`` -- linear light
            from an HDR desktop, 1.0 = 80 nits -- unless ``tone_map`` converts
            it, because an sRGB-shaped tensor would carry numbers no model was
            trained on. ``True`` passes scRGB through for float output, for a
            caller that handles linear light itself. YUV output refuses it
            regardless: a Y'CbCr matrix expects gamma-encoded values.
        tone_map: what to do with an ``"scrgb"`` frame. ``"clip"`` converts
            it to sRGB exactly as :meth:`~rapidshot.ScreenCapture.grab` does:
            divide by the display's SDR white, clip each channel, sRGB
            transfer function. ``"auto"`` is the same for every pixel at or
            below SDR white, and above it scales the pixel by its brightest
            channel instead of clipping each one, so a highlight keeps its
            hue. Either way it happens inside the same dispatch, before
            resizing, so bilinear filtering averages linear light. SDR frames
            are untouched, so one converter serves a display whose HDR state
            changes. ``"none"`` refuses an scRGB frame, as above. Not
            available with P010 or ``allow_linear``; with ``pixel_format="nv12"``
            it needs rapidshot-native 0.4.0.

            ``None`` (default) is ``"auto"`` for tensor and ``uint8`` output,
            and ``"none"`` where a tone map was not asked for and cannot apply
            as it stands: with ``allow_linear=True``, with ``pixel_format``
            (NV12 tone-maps on request only), or on a native build too old to
            tone map. :attr:`tone_map` reports which one was chosen. In 2.7.2
            and earlier the default was ``"none"``.
        output_color_space: what the tone map produces. ``"srgb"`` is the
            only value: HDR10 output (PQ, BT.2020) is not implemented.
        output: where NV12 lands. ``"buffer"`` (default) is a linear buffer,
            the one :meth:`GpuTensor.to_cupy` and friends import. ``"texture"``
            is a ``DXGI_FORMAT_NV12`` texture on the capture device -- what a
            hardware encoder reads -- written by a different kernel: same
            bytes, and measured 5x faster at 2560x1600 on an Intel UHD (1.82
            against 9.69 ms p50 for ``process``). :meth:`GpuTensor.numpy`
            returns the same array either way;
            :attr:`output_texture_address` hands the texture to native code.
            The CUDA exports refuse it. ``pixel_format="nv12"`` only; needs a
            GPU with typed UAV writes to NV12, refused clearly where missing.
        fit: ``"stretch"`` (default) fills the output, and distorts whatever has
            another shape. ``"letterbox"`` keeps the shape: the picture is made
            as large as fits, centred, and padded. In the same dispatch, and for
            each region of a batch on its own. Rounded as Ultralytics does it.
            Needs rapidshot-native 0.8.0.
        pad_color: what the padding holds: one value or ``(red, green, blue)``,
            each 0 to 255 whatever the output's range is. 114 by default, as YOLO
            models are trained with, and black for ``pixel_format``. It goes
            through ``normalize``, ``mean``, ``std`` and ``bgr`` like a pixel, and is not tone
            mapped. ``fit="letterbox"`` only.
        detect_changes: compare each tensor with the one before, on the GPU, for
            :attr:`GpuTensor.changed`. Not for ``output="texture"``. Needs
            rapidshot-native 0.9.0.

    **Threads.** Any thread may use a converter and any may release it, one at a
    time: ``process()`` during another thread's ``process()`` or ``numpy()``
    raises. The output is one buffer, so give threads that work side by side a
    converter each. Before rapidshot-native 0.8.0, only the thread that created
    it may do either.

    **Boxes back to the screen:** :meth:`GpuTensor.to_screen` maps what a model
    found to desktop coordinates, whichever of the above was used.

    **Multi-ROI.** ``process(frame, regions=[...])`` converts every region to
    the same output size in **one** GPU dispatch and returns an
    ``(N, 3, H, W)`` tensor (``(N, H, W, 4)`` for ``uint8``), one slot per
    region in the order given. ``N`` is the number of regions in that call, up
    to ``batch``, so a caller tracking a varying number of windows builds one
    converter and does not reallocate::

        conv = rapidshot.GpuConverter(frame, (224, 224), batch=8)
        tensor = conv.process(frame, regions=[(0, 0, 400, 300), (800, 40, 1000, 240)])
        tensor.shape   # (2, 3, 224, 224)

    Slots past ``N`` keep whatever an earlier call wrote; :attr:`GpuTensor.shape`
    and every export stop at ``N``, but a consumer binding
    :attr:`output_resource_address` directly sees the whole buffer.

    **NV12 and P010** are laid out the standard way: the Y plane, then Cb/Cr
    interleaved at half resolution, so :meth:`GpuTensor.numpy` returns shape
    ``(H * 3 // 2, W)`` — ``uint8`` for NV12, ``uint16`` for P010 with the value
    in the high ten bits. Width and height must be even. Chroma is left-sited,
    as H.264 and HEVC assume by default: a ``[1 2 1] / 4`` filter centred on
    each even column, averaged over the two rows (centre-sited 2×2 averages
    before 2.7.1). The source is taken as gamma-encoded
    BT.709 RGB, which a UNORM desktop surface is; an HDR ``R16G16B16A16_FLOAT``
    surface is refused, because it holds linear light and no tone-mapping or
    PQ decision has been made for this output.

    **Crop is applied before resizing, and the frame's region is honoured.** A
    camera created with ``region=`` hands back frames whose texture is still
    the whole monitor; the converter reads only the region, and ``crop`` is
    relative to it. (Before crop existed this path resized the entire monitor
    and ignored the region, with the output shape giving no sign of it.) With
    bilinear sampling the filter never reaches outside the crop, so upscaling a
    small crop does not blend in the pixels beyond its edge. A crop reaching
    outside the frame is refused rather than clamped.

    **Rotated displays** come out upright, as from ``grab()``, in the same
    dispatch, and ``crop`` and ``regions`` are of the upright picture. Before
    rapidshot-native 0.8.0 the result is unrotated, with a warning, and ``crop``
    is refused.

    **The default is bilinear, and that is a deliberate break with
    `GpuPreprocessor12`.** The old path samples with ``Load()``, which at
    2560×1600 → 640² discards roughly fifteen of every sixteen pixels rather
    than filtering them — aliasing exactly the small text and thin borders
    desktop capture is usually pointed at. The old path is unchanged and still
    available; pass ``sampling="nearest"`` to reproduce it here.
    """

    @native.raises_ours
    def __init__(
        self,
        frame,
        size: Tuple[int, int],
        *,
        dtype: Optional[str] = None,
        layout: Optional[str] = None,
        sampling: str = "bilinear",
        normalize: Union[bool, str] = True,
        bgr: bool = False,
        pixel_format: Optional[str] = None,
        crop: Optional[Tuple[int, int, int, int]] = None,
        matrix: str = "bt709",
        full_range: bool = False,
        batch: int = 1,
        allow_linear: bool = False,
        tone_map: Optional[str] = None,
        output_color_space: str = "srgb",
        output: str = "buffer",
        fit: str = "stretch",
        pad_color=None,
        mean=None,
        std=None,
        detect_changes: bool = False,
    ) -> None:
        gpu_converter = native.require_feature("GpuConverter12")
        self._turns = _takes_rotation(gpu_converter)
        self._warned_of_rotation = False
        if fit not in _FITS:
            raise ValueError(f"fit must be one of {_FITS}, got {fit!r}")
        if pad_color is not None and fit != "letterbox":
            raise ValueError("pad_color needs fit='letterbox'; a stretched picture has no padding")
        if output not in ("buffer", "texture"):
            raise ValueError(f"output must be 'buffer' or 'texture', got {output!r}")
        if output == "texture" and (pixel_format or "").lower() != "nv12":
            raise ValueError(
                "output='texture' is NV12 for an encoder: it needs pixel_format='nv12', "
                f"got pixel_format={pixel_format!r}")
        self._allow_linear = bool(allow_linear)
        if tone_map is None:
            # The default: tone map where it can apply, and nowhere it would
            # turn a working call into a refusal. Every pair refused below
            # names two things the caller asked for; a default asks for none.
            tone_map = ("none" if allow_linear or pixel_format is not None
                        or not _takes_tone_map(gpu_converter) else "auto")
        if tone_map not in _TONE_MAPS:
            raise ValueError(f"tone_map must be one of {tuple(_TONE_MAPS)}, got {tone_map!r}")
        if output_color_space not in _OUTPUT_COLOR_SPACES:
            raise ValueError(
                f"output_color_space must be one of {_OUTPUT_COLOR_SPACES}, got "
                f"{output_color_space!r}: HDR10 output (PQ, BT.2020) is not implemented"
            )
        if tone_map != "none":
            # Refused rather than resolved: each pair asks for two different
            # things to happen to the same linear light.
            if allow_linear:
                raise ValueError(
                    f"tone_map={tone_map!r} converts scRGB to sRGB and allow_linear=True "
                    "passes it through unchanged; choose one")
            # NV12 is 8-bit SDR for an encoder, so a tone map to sRGB is exactly
            # the decision it needs. P010 is where HDR10 (PQ + BT.2020) belongs.
            if pixel_format is not None and pixel_format.lower() != "nv12":
                raise ValueError(
                    f"tone_map={tone_map!r} is not available with pixel_format="
                    f"{pixel_format!r}: a 10-bit encoder input is where HDR10 (PQ + "
                    "BT.2020) belongs, which P010 output has not implemented. Use "
                    "pixel_format='nv12' for SDR")
            installed = native.extension_version()
            if (pixel_format is not None and installed is not None
                    and native._version_tuple(installed) < native._version_tuple(_NV12_TONE_MAP_SINCE)):
                raise NativeExtensionError(
                    f"tone_map={tone_map!r} with pixel_format='nv12' requires rapidshot-native >= "
                    f"{_NV12_TONE_MAP_SINCE}; the installed extension is {installed}. Upgrade it, or "
                    "rebuild it if you build it yourself.")
            if not _takes_tone_map(gpu_converter):
                installed = native.extension_version() or "an unknown version"
                raise NativeExtensionError(
                    f"tone_map={tone_map!r} requires rapidshot-native >= {_TONE_MAP_SINCE}; "
                    f"the installed extension is {installed}. Upgrade it, or rebuild it "
                    "if you build it yourself.")
        self._tone_map = tone_map
        self._output_color_space = output_color_space
        width, height = int(size[0]), int(size[1])
        self._crop = None if crop is None else _validate_crop(frame, crop, self._turns)

        if isinstance(batch, bool) or int(batch) != batch or batch < 1:
            raise ValueError(f"batch must be a positive integer, got {batch!r}")
        batch = int(batch)
        if pixel_format is not None and batch != 1:
            raise ValueError(
                f"pixel_format={pixel_format!r} is one frame for an encoder, "
                f"not a batch; got batch={batch}"
            )

        if matrix not in _MATRICES:
            raise ValueError(f"matrix must be one of {_MATRICES}, got {matrix!r}")

        if pixel_format is not None:
            pixel_format = pixel_format.lower()
            if pixel_format not in _PIXEL_FORMATS:
                raise ValueError(
                    f"pixel_format must be one of {_PIXEL_FORMATS}, got {pixel_format!r}"
                )
            # Refuse rather than ignore: a caller passing bgr=True to an NV12
            # converter believes something about the output that is not true.
            conflicting = [
                name
                for name, given in (
                    ("dtype", dtype is not None),
                    ("layout", layout is not None),
                    ("normalize", normalize is not True),
                    ("mean", mean is not None),
                    ("std", std is not None),
                    ("bgr", bgr),
                )
                if given
            ]
            if conflicting:
                raise ValueError(
                    f"pixel_format={pixel_format!r} produces a YUV frame, so "
                    f"{', '.join(conflicting)} does not apply; drop it"
                )
            if width % 2 or height % 2:
                raise ValueError(
                    f"{pixel_format} requires even width and height, got "
                    f"{width}x{height}: 4:2:0 subsamples in 2x2 blocks"
                )
            native.require_behaviour("left-sited NV12/P010 chroma")
            native_dtype, native_layout = pixel_format, None
            if output == "texture":
                native.require_behaviour("NV12 texture output")
                native_dtype = "nv12_texture"
            layout = "yuv420"
        else:
            dtype, layout, native_dtype = self._tensor_format(dtype, layout)
            native_layout = layout
        self._refuse_linear(frame, yuv=layout == "yuv420", dtype=dtype)

        if dtype == "uint8" and (isinstance(normalize, str) or mean is not None or std is not None):
            raise ValueError(
                "dtype='uint8' is a resized frame, which has no room for a mean and std; use "
                "'float32' or 'float16'")
        self._scale, self._bias = _scale_and_bias(normalize, mean, std, self._allow_linear)
        if isinstance(self._scale, tuple):
            _require_0_8(gpu_converter, "a mean and std that differ between the colours")

        letterbox = {}      # an older extension does not know the argument
        if fit == "letterbox":
            letterbox["pad"] = _pad_rgb(pad_color, 114 if pixel_format is None else 0)
            _require_0_8(gpu_converter, "fit='letterbox'")
        if detect_changes:
            if output == "texture":
                raise ValueError("detect_changes compares a tensor, not the NV12 texture of an encoder")
            if not _takes_watch_changes(gpu_converter):
                raise NativeExtensionError(
                    f"detect_changes=True requires rapidshot-native >= {_CHANGES_SINCE}; the installed extension is "
                    f"{native.extension_version() or 'an unknown version'}. Upgrade it, or rebuild it if you build "
                    "it yourself.")
            letterbox["watch_changes"] = True
        self._detects_changes = bool(detect_changes)
        self._resized = False       # to another number of regions, by the last process()
        self._fit = fit
        # (surface, source rectangles, targets) of the last process()
        self._placed = None

        self._impl = gpu_converter(
            native._texture_address(frame, leased=True),
            width,
            height,
            sampling=sampling,
            dtype=native_dtype,
            matrix=matrix,
            full_range=bool(full_range),
            batch=batch,
            layout=native_layout,
            **letterbox,
        )
        self.out_width = width
        self.out_height = height
        self._output = output
        # Slots the last process() filled. The whole capacity until one runs,
        # since nothing narrower has been asked for.
        self._count = batch
        self._layout = layout
        self._bgr = bool(bgr)
        # Held weakly: the tensor holds this converter, and a strong edge
        # back made a loop only the cyclic collector could free, late and on
        # whichever thread ran it; see _CudaView.
        self._tensor_ref = None
        self._transfers: weakref.WeakSet = weakref.WeakSet()    # the TensorTransfers from it
        # The CUDA import, cached here rather than on a tensor that may come
        # and go: see _CudaView for why neither points back at this object.
        self._cuda_view = None
        self._cuda_array_cache = None
        self._on_software_gpu = _on_software_adapter(self._impl)
        if self._on_software_gpu:
            from rapidshot.util.topology import SoftwareGpuWarning

            warnings.warn(
                "GpuConverter is running on a software adapter (WARP: no GPU, e.g. "
                "a virtual machine or server), so its 'GPU' work runs on the CPU, "
                "emulated, across most cores -- measured at 10-320 ms of CPU a frame "
                "where a real GPU needs under 2 ms. ScreenCapture.grab() converts "
                "on one core in about 0.2 ms for 1080p RGB; use it here, with "
                "to_nchw() for a tensor.",
                SoftwareGpuWarning,
                stacklevel=2,
            )

    @property
    def on_software_gpu(self) -> bool:
        """True when this converter runs on a software adapter (WARP), where
        GPU work is emulated on the CPU; see :class:`rapidshot.SoftwareGpuWarning`."""
        return self._on_software_gpu

    @property
    def _tensor(self) -> GpuTensor:
        """The tensor handle: the same object for as long as anyone holds it."""
        tensor = self._tensor_ref() if self._tensor_ref is not None else None
        if tensor is None:
            tensor = GpuTensor(self)
            self._tensor_ref = weakref.ref(tensor)
        return tensor

    def _cuda_array(self, device: Optional[int]):
        if self._impl is None:
            raise StateError("this GpuConverter is closed")
        if getattr(self, "_output", "buffer") == "texture":
            raise StateError(
                "output='texture' writes an NV12 texture for an encoder, which CUDA "
                "cannot import as a linear array; use output='buffer' for to_cupy(), "
                "to_dlpack() and to_torch()")
        if self._cuda_array_cache is None:
            self._cuda_view, self._cuda_array_cache = _CudaView.map(self, device)
        return self._cuda_array_cache

    def close(self) -> None:
        """Release this converter's GPU memory now, on any thread.

        Optional: dropping the last reference to the converter and its tensors
        frees the same things. A CuPy or Torch array you still hold keeps the
        memory valid until you drop it too, and a ``process()`` running on
        another thread until it returns. Idempotent; ``process()`` raises
        afterwards.

        With ``rapidshot-native`` before 0.8.0, use and release a converter on
        the thread that created it: anywhere else it is refused, and its memory
        leaks.
        """
        self._cuda_array_cache = None
        self._cuda_view = None
        self._impl = None

    def _let_go_of_lost_device(self) -> None:
        """close(), and the transfers that read from it. While anything in the
        process holds a lost D3D12 device, Windows makes no new one."""
        for transfer in list(self._transfers):
            transfer._impl = None
        self.close()

    def __enter__(self) -> "GpuConverter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _refuse_linear(self, frame, *, yuv: bool, dtype: Optional[str]) -> None:
        """Refuse linear scRGB input rather than convert it into wrong numbers.

        On an HDR desktop the captured texture is FP16 or R10G10B10A2 holding
        linear light. Tensors treated it as sRGB-encoded, and NV12/P010 put it
        through a Y'CbCr matrix -- the 10-bit case with no error at all.
        Frames that do not say (built elsewhere) are taken at their word.
        """
        if getattr(frame, "color_space", "srgb") != "scrgb":
            return
        # A tone map is only accepted with NV12 among the YUV formats (see
        # __init__), and it makes the frame sRGB before the matrix.
        if self._tone_map != "none":
            return
        if yuv:
            raise ValueError(
                f"this frame is linear scRGB from an HDR desktop "
                f"({frame.pixel_format}), which NV12/P010 cannot encode as it is: a "
                "Y'CbCr matrix expects gamma-encoded values. Pass tone_map='clip' or "
                "'auto' with pixel_format='nv12' to encode it as SDR, turn HDR off, "
                "or use grab(), which converts HDR to sRGB.")
        if self._allow_linear and dtype in ("float16", "float32"):
            return
        raise ValueError(
            f"this frame is linear scRGB from an HDR desktop ({frame.pixel_format}, "
            f"SDR white {frame.sdr_white_nits:.0f} nits), and this GpuConverter does "
            "not tone map: its tensor would hold linear light where a model expects "
            "sRGB. Pass tone_map='auto' (or 'clip', which matches grab() exactly) to "
            "convert it to sRGB, or allow_linear=True with float output to receive "
            "scRGB as it is.")

    def _tone_map_args(self, frame) -> dict:
        """The native tone-map arguments for this frame: none unless it is
        linear scRGB and a tone map was asked for. Decided per frame, because
        the display's HDR state can change between two frames."""
        if self._tone_map == "none" or getattr(frame, "color_space", "srgb") != "scrgb":
            return {}
        return dict(
            tone_map=_TONE_MAPS[self._tone_map],
            sdr_white=_sdr_white_scale(frame.sdr_white_nits),
        )

    @property
    def tone_map(self) -> str:
        """``"none"``, ``"clip"`` or ``"auto"``: as passed, or what the
        default resolved to for this converter."""
        return self._tone_map

    @property
    def output_color_space(self) -> str:
        """What a tone-mapped frame is converted to; always ``"srgb"``."""
        return self._output_color_space

    @staticmethod
    def _tensor_format(dtype: Optional[str], layout: Optional[str]):
        dtype = "float32" if dtype is None else dtype
        if dtype not in _DTYPE_BYTES:
            raise ValueError(
                f"dtype must be one of {sorted(_DTYPE_BYTES)}, got {dtype!r}"
            )
        layout = "nchw" if layout is None else layout.lower()
        # "hwc" names the same memory as "nhwc"; the batch dimension is there
        # either way, so it is normalised rather than kept as a second spelling.
        if layout == "hwc":
            layout = "nhwc"
        if dtype == "uint8":
            if layout != "nhwc":
                raise ValueError(
                    "uint8 output is an interleaved BGRA frame, so layout must "
                    f"be 'nhwc'; got {layout!r}"
                )
            return dtype, layout, "bgra8"
        if layout not in ("nchw", "nhwc"):
            raise ValueError(
                f"layout must be 'nchw' or 'nhwc' for {dtype}; got {layout!r}"
            )
        return dtype, layout, dtype

    @property
    def layout(self) -> str:
        """``"nchw"`` or ``"nhwc"`` for tensors and BGRA, ``"yuv420"`` for
        NV12/P010."""
        return self._layout

    @native.raises_ours
    def process(
        self,
        frame,
        crop: Optional[Tuple[int, int, int, int]] = None,
        *,
        regions: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> GpuTensor:
        """Convert one frame and return a handle to the result.

        Args:
            frame: A live frame.
            crop: ``(left, top, right, bottom)`` in frame coordinates for this
                call only; ``None`` uses the constructor's ``crop``. Per call
                because the region worth converting usually moves.
            regions: several crops, same coordinates, converted together in
                one dispatch into slots ``0..len(regions)``. At most ``batch``;
                not combinable with ``crop``.

        The returned :class:`GpuTensor` is the *same object* every call while
        you hold it — it describes a buffer that is reused, so holding two of
        them would imply two results that do not exist.
        """
        impl = self._impl       # which close() on another thread takes away
        if impl is None:
            raise StateError("this GpuConverter is closed")
        self._refuse_linear(frame, yuv=self._layout == "yuv420", dtype=self.dtype)
        if regions is not None:
            if crop is not None:
                raise ValueError("give crop or regions, not both")
            regions = list(regions)
            if not regions:
                raise ValueError("regions must not be empty")
            if len(regions) > self.batch:
                raise ValueError(
                    f"{len(regions)} regions given, but this converter was built "
                    f"with batch={self.batch}"
                )
            texture_regions = []
            for index, region in enumerate(regions):
                try:
                    checked = _validate_crop(frame, region, self._turns)
                except ValueError as error:
                    raise ValueError(f"regions[{index}]: {error}") from None
                texture_regions.append(_texture_crop(frame, checked, self._turns))
            native_args = dict(regions=texture_regions)
            sources = texture_regions
            count = len(regions)
        else:
            source = _texture_crop(
                frame, self._crop if crop is None else _validate_crop(frame, crop, self._turns),
                self._turns,
            )
            native_args = dict(crop=source)
            sources = [source]
            count = 1
        surface = getattr(frame, "_surface", None)
        rotation = getattr(frame, "rotation_angle", 0)
        if rotation and self._turns:
            native_args["rotation"] = rotation
            surface = surface and surface.upright()
        elif rotation and not self._warned_of_rotation:
            self._warned_of_rotation = True
            warnings.warn(
                f"the display is rotated by {rotation} degrees, and rapidshot-native "
                f"{native.extension_version() or ''} cannot turn the picture: the result is "
                f"unrotated. {_LETTERBOX_SINCE} and later make it upright.",
                RuntimeWarning, stacklevel=2)
        if sources[0] is None and surface is not None:
            sources = [(0, 0, surface.width, surface.height)]   # all of it
        size = (self.out_width, self.out_height)
        if self._fit == "letterbox":
            if sources[0] is None:
                raise ValueError(
                    "fit='letterbox' needs to know the size of what was captured, which this "
                    "frame does not say")
            targets = [letterbox_target(source[2:], size) for source in sources]
            native_args["targets"] = targets
        else:
            targets = [(0, 0) + size] * count
        # The SRV is B8G8R8A8_UNORM, so the texture fetch *already* returns
        # 0..1 — the hardware normalises on read. Dividing by 255 here would
        # normalise twice and hand the model a tensor 255x too dark, which is
        # a plausible-looking array that no shape or dtype check would catch.
        # So 0..1 is scale=1.0, and the un-normalised 0..255 range is the one
        # that costs a multiply. See _scale_and_bias().
        # The texture address alone is not an identity (COM addresses get
        # recycled), so the frame's source_id goes with it.
        lease = getattr(frame, "_ring_lease", None)     # of a frame bus
        if lease is not None:
            native_args["lease"] = lease
        impl.process(
            native._texture_address(frame, leased=True),
            self._scale,
            self._bias,
            self._bgr,
            source_id=getattr(frame, "source_id", 0),
            **native_args,
            **self._tone_map_args(frame),
        )
        # Only after the dispatch succeeded: a refused call must not shrink
        # the shape describing the result that is still in the buffer.
        self._resized, self._count = count != self._count, count
        self._placed = surface, sources, targets
        return self._tensor

    def _geometry(self) -> Tuple[TensorGeometry, ...]:
        if self._placed is None:
            raise StateError("nothing has been converted yet; call process() first")
        surface, sources, targets = self._placed
        if sources[0] is None:
            raise StateError(
                "this frame does not say how large the surface is that it was captured from")
        return tuple(
            TensorGeometry(
                size=(self.out_width, self.out_height),
                content=(tx, ty, tx + tw, ty + th),
                source=(x, y, x + w, y + h),
                surface=surface,
            )
            for (x, y, w, h), (tx, ty, tw, th) in zip(sources, targets)
        )

    @property
    def fit(self) -> str:
        """``"stretch"`` or ``"letterbox"``."""
        return self._fit

    @property
    def crop(self) -> Optional[Tuple[int, int, int, int]]:
        """The default crop, in frame coordinates, or ``None`` for the whole frame."""
        return self._crop

    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape of the last result: leading dimension is its region count."""
        shape = self._capacity_shape
        if self.pixel_format is not None:
            return shape
        return (self._count,) + shape[1:]

    @property
    def batch(self) -> int:
        """Most regions one :meth:`process` call can convert."""
        return int(self._impl.batch)

    @property
    def _capacity_shape(self) -> Tuple[int, ...]:
        """Shape of the whole buffer, every batch slot."""
        return tuple(self._impl.shape)

    def _slots(self, raw):
        """Whole-buffer bytes -> the slots the last call filled, as NumPy."""
        array = np.frombuffer(raw, dtype=np.dtype(self.dtype)).reshape(self._capacity_shape)
        return array if self.pixel_format is not None else array[: self._count]

    @property
    def dtype(self) -> str:
        return self._impl.dtype

    @property
    def sampling(self) -> str:
        return self._impl.sampling

    @property
    def pixel_format(self) -> Optional[str]:
        """``"nv12"``, ``"p010"``, or ``None`` for a tensor or BGRA output.
        Where NV12 lands is :attr:`output`."""
        native_format = self._impl.pixel_format
        return "nv12" if native_format == "nv12_texture" else native_format

    @property
    def output(self) -> str:
        """``"buffer"`` or ``"texture"``: where the result is written."""
        return self._output

    @property
    def output_texture_address(self) -> int:
        """The ``ID3D11Texture2D*`` (NV12) an encoder on the capture device
        reads, valid until the next :meth:`process` and while this converter
        lives. ``output="texture"`` only."""
        if self._output != "texture":
            raise StateError("output_texture_address needs output='texture'")
        return int(self._impl.output_texture_address)

    @property
    def matrix(self) -> str:
        return self._impl.yuv[0]

    @property
    def full_range(self) -> bool:
        return bool(self._impl.yuv[1])

    @property
    def source_format(self) -> str:
        """DXGI format of the captured surface, or ``"none"`` before the first
        frame.

        All four formats ``DuplicateOutput1`` requests are accepted:
        ``B8G8R8A8_UNORM``, ``R8G8B8A8_UNORM``, ``R10G10B10A2_UNORM`` and
        ``R16G16B16A16_FLOAT``. They need no separate shader — a
        ``Texture2D<float4>`` read returns RGBA order for all of them — but
        the SRV follows the surface, because declaring BGRA8 over a 10-bit one
        reinterprets the bits instead of converting them.

        **Range differs, and only for HDR.** The three UNORM formats normalise
        to 0..1 on read. ``R16G16B16A16_FLOAT`` is scRGB and is not bounded by
        1.0: a highlight legitimately reads above it, and float outputs pass
        that through rather than clamping, since clamping would discard what
        the format exists to carry. ``dtype="uint8"`` saturates, having no
        choice. With a tone map -- the default for tensor and ``uint8``
        output -- an HDR frame is converted to sRGB instead, and every output
        then has an SDR frame's range.
        """
        return self._impl.source_format

    @property
    def output_byte_size(self) -> int:
        return int(self._impl.output_byte_size)

    @property
    def output_resource_address(self) -> int:
        """``ID3D12Resource`` address — what DirectML and ONNX Runtime bind."""
        return int(self._impl.output_resource_address)

    @property
    def output_gpu_address(self) -> int:
        return int(self._impl.output_gpu_address)

    def __repr__(self) -> str:
        return (
            f"<GpuConverter -> {self.shape} {self.dtype} "
            f"({self.sampling}) on the capture adapter>"
        )
