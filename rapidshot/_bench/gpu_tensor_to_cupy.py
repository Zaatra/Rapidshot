# Copied from examples/gpu_tensor_to_cupy.py so that `rapidshot benchmark` can
# run from a wheel, where examples/ does not exist. The only difference is the
# sys.path line the example needs to run from a checkout, which here would put
# rapidshot/ itself on the path. tests/test_bench_package.py pins the rest.
"""Capture straight into a CuPy tensor, with no CPU round-trip.

    python examples/gpu_tensor_to_cupy.py

RapidShot produces an `ID3D12Resource` holding a model-ready NCHW float32
tensor and a shared NT handle for it. This example is the ~60 lines of ctypes
that turn that handle into a `cupy.ndarray`. It lives in `examples/` rather
than in the package on purpose: RapidShot produces frames and does not own its
consumers' bindings (ROADMAP § 11). Copy it, do not import it.

Why the CUDA *driver* API rather than the runtime API: `nvcuda.dll` ships with
the display driver and is always present, whereas the runtime lives in a
versioned `cudart64_*.dll` you would have to locate. CuPy drives a primary
context on the driver API anyway, so the imported pointer lands in the context
CuPy is already using.

Requires: an NVIDIA GPU, CuPy, and the RapidShot native extension.
"""
import ctypes
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import cupy as cp
except ImportError:
    sys.exit("this example needs CuPy:  pip install cupy-cuda13x")

import rapidshot  # noqa: E402
from rapidshot import native  # noqa: E402

# --------------------------------------------------------------------------
# CUDA external-memory import
# --------------------------------------------------------------------------

CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE = 5
CUDA_EXTERNAL_MEMORY_DEDICATED = 0x1


class CrossAdapterRequired(RuntimeError):
    """The captured frame is on an adapter CUDA cannot see.

    Raised instead of a bare RuntimeError so a caller can tell "this frame is
    on the wrong GPU, transfer it first" apart from "the import is broken".
    They need different responses: the first is routine on any Optimus laptop
    and is fixed by ``native.cross_adapter_transfer()``; the second is a bug.

    Verified 2026-08-22 on a real Optimus system (ROADMAP section 6.1): capture
    runs on the Intel iGPU, CUDA reports exactly one device, and that device is
    the discrete GPU.
    """


class _Win32Handle(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("name", ctypes.c_void_p)]


class _HandleUnion(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("win32", _Win32Handle),
                ("nvSciBufObject", ctypes.c_void_p)]


class ExternalMemoryHandleDesc(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _HandleUnion),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class ExternalMemoryBufferDesc(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class CudaTensor:
    """A `cupy.ndarray` view of a RapidShot GPU tensor.

    The import happens once. After that the device pointer stays valid for the
    preprocessor's lifetime, so a capture loop pays nothing per frame to keep
    the view — `process()` overwrites the same buffer the CuPy array points at.

    **That reuse needs ordering, and the two APIs do not provide it for each
    other.** `pre.process()` blocks on the D3D12 fence, so the tensor is
    complete when it returns — but it knows nothing about CUDA work you have
    queued against the same memory. A kernel still reading the array when the
    next dispatch lands reads a half-overwritten frame, and `close()` can
    destroy the mapping out from under pending work. Neither shows up as an
    error; both show up as wrong numbers.

    Call `sync()` before reusing the buffer and before closing. It is a full
    stream synchronise, which is the blunt-but-correct option; a shared D3D12
    fence imported with `cuImportExternalSemaphore` is the version that would
    overlap instead of stalling, and is the same work ROADMAP § 6.1 defers for
    the cross-adapter path.
    """

    def __init__(self, preprocessor, shape, device=None):
        self._cuda = ctypes.WinDLL("nvcuda.dll")
        self._cuda.cuMemFree_v2.argtypes = [ctypes.c_ulonglong]
        # Set before anything can fail, so close() on a partial construction
        # still knows which device to synchronise.
        self._device = 0
        self._ext = ctypes.c_void_p()
        self._device_ptr = None
        # Hold the preprocessor. It owns the D3D12 resource this array points
        # into *and* the shared handle, both released when it is collected --
        # so without this reference `CudaTensor(shared_output(converter, tensor))`
        # would leave `self.array` addressing freed VRAM as soon as the
        # temporary went out of scope. The handle is an integer; nothing about
        # it would look wrong afterwards.
        self._preprocessor = preprocessor

        # The tensor is NOT cross-adapter: only the CUDA device owning the D3D12
        # adapter that captured the frame can import it. Find that device by
        # LUID rather than guessing an ordinal.
        #
        # Counting devices is not enough, and the case it misses is the common
        # one. On an Optimus laptop Desktop Duplication captures on the Intel
        # iGPU while CUDA reports exactly one device — the discrete GPU. A count
        # of 1 looks unambiguous, ordinal 0 gets selected, and the import fails
        # with an opaque error because the resource belongs to an adapter CUDA
        # cannot see at all.
        if device is None:
            device = self._device_for_adapter(preprocessor.adapter_luid)
            if device is None:
                raise CrossAdapterRequired(
                    "no CUDA device owns the adapter this frame was captured "
                    "on. On a hybrid laptop that is expected: capture runs on "
                    "the integrated GPU and CUDA only sees the discrete one. "
                    "The frame has to cross adapters first — see "
                    "native.cross_adapter_transfer() and ROADMAP § 6.1.")

        # CuPy's primary context must exist before anything is imported into it.
        cp.cuda.Device(device).use()
        cp.zeros(1)
        self._device = device

        desc = ExternalMemoryHandleDesc()
        desc.type = getattr(preprocessor, "cuda_handle_type",
                            CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE)
        desc.handle.win32.handle = ctypes.c_void_p(
            preprocessor.shared_output_handle)
        desc.handle.win32.name = None
        desc.size = preprocessor.output_byte_size
        # A committed D3D12 resource is a dedicated allocation, and CUDA rejects
        # the import without this flag — with a bare INVALID_VALUE that names no
        # field, so it is an expensive one to omit.
        desc.flags = (CUDA_EXTERNAL_MEMORY_DEDICATED
                      if getattr(preprocessor, "cuda_dedicated", True) else 0)

        self._check(
            self._cuda.cuImportExternalMemory(
                ctypes.byref(self._ext), ctypes.byref(desc)),
            "cuImportExternalMemory")

        # Everything past the import must undo it on failure. Without this an
        # exception here leaves an imported external-memory object with no
        # reference to close it, so repeated setup failures leak handles.
        try:
            # The caller supplies `shape`, but the mapping is only
            # output_byte_size. A larger shape would build a perfectly ordinary
            # CuPy array that reads past the end of mapped GPU memory.
            elements = 1
            for dimension in shape:
                elements *= int(dimension)
            needed = elements * 4                      # float32
            if needed != preprocessor.output_byte_size:
                raise ValueError(
                    f"shape {tuple(shape)} is {needed} bytes but the tensor is "
                    f"{preprocessor.output_byte_size}; the view must match the "
                    f"mapping exactly")

            buf = ExternalMemoryBufferDesc()
            buf.offset = 0
            buf.size = preprocessor.output_byte_size
            buf.flags = 0

            ptr = ctypes.c_ulonglong()
            self._check(
                self._cuda.cuExternalMemoryGetMappedBuffer(
                    ctypes.byref(ptr), self._ext, ctypes.byref(buf)),
                "cuExternalMemoryGetMappedBuffer")

            # `UnownedMemory` because the allocation belongs to D3D12 and
            # CuPy must never free it. `owner=self` keeps the chain alive: the
            # array holds the memory, which holds this object, which holds both
            # the CUDA import and the preprocessor. Hand back an array whose
            # owner is None and the caller can drop everything keeping its
            # storage mapped while still holding a normal-looking array.
            #
            # CUDA requires this pointer be released with cuMemFree_v2 *before*
            # the external-memory object is destroyed; destroying the object
            # does not release the mapping. Held so close() can order that.
            self._device_ptr = ptr.value

            memory = cp.cuda.UnownedMemory(
                ptr.value, preprocessor.output_byte_size, owner=self)
            self.array = cp.ndarray(
                shape, dtype=cp.float32,
                memptr=cp.cuda.MemoryPointer(memory, 0))
            self.device_ptr = ptr.value
        except BaseException:
            self.close()
            raise

    def _device_for_adapter(self, luid):
        """Ordinal of the CUDA device on `luid`, or None if there isn't one.

        `cuDeviceGetLuid` reports the same 8-byte adapter identity D3D12 does,
        so this is an equality test rather than a heuristic — and a clean "no"
        when the capturing adapter has no CUDA device at all.
        """
        cuda = self._cuda
        cuda.cuInit(0)                       # idempotent; CuPy may not have run
        count = ctypes.c_int()
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return None

        buffer = ctypes.create_string_buffer(8)
        node_mask = ctypes.c_uint()
        for ordinal in range(count.value):
            handle = ctypes.c_int()
            if cuda.cuDeviceGet(ctypes.byref(handle), ordinal) != 0:
                continue
            if cuda.cuDeviceGetLuid(buffer, ctypes.byref(node_mask),
                                    handle) != 0:
                continue
            if buffer.raw[:8] == luid:
                return ordinal
        return None

    def _check(self, code, what):
        if code != 0:
            name = ctypes.c_char_p()
            self._cuda.cuGetErrorName(code, ctypes.byref(name))
            raise RuntimeError(
                f"{what} failed: {code} "
                f"({name.value.decode() if name.value else '?'})")

    def sync(self):
        """Wait for queued CUDA work on this array to finish.

        Required before letting `process()` overwrite the buffer, and before
        `close()`. See the class docstring for why neither API does it for you.

        Synchronises the **device**, not the current stream. A consumer that
        launches on its own stream -- a PyTorch stream, or
        `cp.cuda.Stream(non_blocking=True)` -- has usually left that stream's
        context by the time this is called, so the current stream is the
        default one and the stream actually reading the tensor would not be
        waited on. That failure is silent: the next dispatch overwrites the
        buffer mid-read and the model sees a blend of two frames.
        """
        cp.cuda.Device(self._device).synchronize()

    def close(self):
        """Release the CUDA mapping.

        `self.array` must not be read afterwards: the mapping it addresses is
        gone. It will very likely keep returning the right pixels anyway, until
        something else claims that memory — so this is not a mistake testing
        will catch for you.
        """
        # Order matters: free the mapping, then destroy the object that owns it.
        # Never unmap while CUDA work is still queued against the pointer.
        self.sync()  # On failure retain the mapping; freeing in-flight memory is unsafe.
        if self._device_ptr is not None:
            self._cuda.cuMemFree_v2(ctypes.c_ulonglong(self._device_ptr))
            self._device_ptr = None
        if self._ext:
            self._cuda.cuDestroyExternalMemory(self._ext)
            self._ext = ctypes.c_void_p()
        self.array = None

    def __del__(self):
        # The documented one-liner keeps only `.array`, which holds this object
        # alive through UnownedMemory(owner=self) but gives the caller nothing
        # to close. Without this, dropping the array would leak the import.
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------
# capture -> tensor -> CuPy
# --------------------------------------------------------------------------

OUT = 640


def shared_output(converter, tensor):
    """What `CudaTensor` needs to know about a `GpuConverter`'s output.

    `tensor.to_cupy()` does all of this for you. The handle is the converter's,
    so the converter comes along to keep it open.
    """
    return SimpleNamespace(converter=converter, adapter_luid=tensor.adapter_luid,
                           shared_output_handle=tensor.shared_handle, output_byte_size=tensor.nbytes)


def main() -> int:
    if not native.is_available():
        print("the native extension is not built; see ROADMAP § 2")
        return 1

    camera = rapidshot.create(output_color="BGRA")
    try:
        # Desktop Duplication only reports changed content, so an idle screen
        # produces nothing. Poll rather than assume the first call succeeds.
        frame = None
        for _ in range(600):
            frame = camera.grab_frame()
            if frame is not None:
                break
        if frame is None:
            print("no frame captured — the screen must be changing")
            return 1

        print(f"captured {frame.width}x{frame.height}")

        pre = rapidshot.GpuConverter(frame, size=(OUT, OUT))
        converted = pre.process(frame)

        with CudaTensor(shared_output(pre, converted), (1, 3, OUT, OUT)) as view:
            tensor = view.array
            print(f"tensor  {tensor.shape} {tensor.dtype} "
                  f"on {tensor.device} at 0x{view.device_ptr:x}")

            # The check that matters. Shape and dtype would agree even if the
            # import had mapped unrelated memory; the pixels would not.
            reference = converted.numpy()
            if not np.array_equal(cp.asnumpy(tensor), reference):
                print("MISMATCH: the CuPy view disagrees with numpy()")
                return 1
            print("verified: CuPy view is byte-identical to numpy()")

            # --- what the tensor path costs, per frame -----------------------
            #
            # Deliberately one frame reprocessed, not a capture loop: the
            # figures below are the dispatch and the consumer read, isolated
            # from however long DXGI happens to make you wait for new content.
            # A real loop reacquires each pass -- see the README snippet.
            def timed(fn, reps=100):
                fn()
                xs = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    fn()
                    xs.append((time.perf_counter() - t0) * 1e3)
                xs.sort()
                return xs[0], xs[len(xs) // 2]

            def to_gpu_tensor():
                pre.process(frame)

            def gpu_then_touch():
                # Include a CUDA kernel so the timing covers a consumer really
                # reading the tensor, not just the dispatch that produced it.
                # sync() first: the previous iteration's reduction may still be
                # queued against the buffer this dispatch is about to overwrite.
                view.sync()
                pre.process(frame)
                float(tensor.sum())

            d_min, d_p50 = timed(to_gpu_tensor)
            t_min, t_p50 = timed(gpu_then_touch, 50)

            print()
            print(f"  dispatch only          min {d_min:6.3f} ms  p50 {d_p50:6.3f} ms")
            print(f"  dispatch + CUDA reduce min {t_min:6.3f} ms  p50 {t_p50:6.3f} ms")
            print()
            print("  The tensor never touches the CPU. The import is paid once;")
            print("  per frame the CuPy array simply sees the new contents.")

        frame.release()
        return 0
    finally:
        camera.release()


if __name__ == "__main__":
    raise SystemExit(main())
