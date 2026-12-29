"""An ONNX Runtime DirectML session that reads a GpuConverter's buffer in place."""
import contextlib
import ctypes
import math
import os
import threading
from ctypes import byref, c_char_p, c_int, c_int64, c_size_t, c_void_p, c_wchar_p
from typing import Dict, List, NamedTuple, Tuple

import numpy as np

from rapidshot_ort import _capi
from rapidshot_ort._capi import ELEMENT_OF, ELEMENT_TYPES, OrtBridgeError

#: OrtAllocatorType / OrtMemType values used here.
_DEVICE_ALLOCATOR, _ARENA_ALLOCATOR, _MEM_DEFAULT = 0, 1, 0


class TensorInfo(NamedTuple):
    """A model input or output: name, NumPy dtype name, and shape (-1 is dynamic)."""
    name: str
    dtype: str
    shape: Tuple[int, ...]


class Session:
    """A DirectML inference session that reads one :class:`rapidshot.GpuConverter`.

    ::

        converter = rapidshot.GpuConverter(frame, (640, 640), dtype="float16")
        session = rapidshot_ort.Session("model.onnx", converter)
        tensor = converter.process(frame)
        outputs = session.run(tensor)          # {name: numpy.ndarray}

    The model's input is the converter's output buffer itself: nothing is copied
    to the CPU or uploaded again. ONNX Runtime runs on the converter's own D3D12
    device, so on whichever GPU captured the frame. Outputs come back as NumPy.

    **Convert and run in turn.** :meth:`~rapidshot.GpuConverter.process` returns
    when its GPU work has finished, and :meth:`run` when the model's has. A
    ``process()`` on another thread while the model runs overwrites what the
    model is reading. A second ``run()`` at the same time is refused.

    For models with one input, of the converter's ``dtype`` and shape. The
    session keeps the converter's buffer until :meth:`close`, which ``with``
    calls, as does dropping it.
    """

    def __init__(self, model: "os.PathLike[str] | str", converter) -> None:
        if converter.pixel_format is not None:
            raise OrtBridgeError(
                f"this converter makes {converter.pixel_format}, a model needs a tensor: "
                'build it with dtype="float16" or "float32"')
        self._api = _capi.api()
        self._converter = converter
        self._running = threading.Lock()
        self._values: Dict[Tuple[int, ...], c_void_p] = {}
        self._device = self._queue = self._dml = 0
        self._session = c_void_p()
        self._allocation = c_void_p()
        self._memory = c_void_p()
        try:
            self._open(os.fspath(model))
        except BaseException:
            self.close()
            raise

    # -- construction ---------------------------------------------------------

    def _open(self, model: str) -> None:
        api = self._api
        converter = self._converter
        resource = converter.output_resource_address
        self._device, self._queue, self._dml = _capi.device_queue_and_dml(resource)

        options = c_void_p()
        api.call("CreateSessionOptions", [c_void_p], byref(options))
        try:
            # DirectML's documented requirements: no memory pattern, sequential.
            api.call("DisableMemPattern", [c_void_p], options)
            api.call("SetSessionExecutionMode", [c_void_p, c_int], options, 0)
            api.call("SessionOptionsAppendExecutionProvider_DML1",
                     [c_void_p, c_void_p, c_void_p], options, c_void_p(self._dml),
                     c_void_p(self._queue))
            api.call("CreateSession", [c_void_p, c_wchar_p, c_void_p, c_void_p],
                     _capi.env(), model, options, byref(self._session))
        finally:
            api.release("ReleaseSessionOptions", options)

        self.inputs = self._describe("Input")
        self.outputs = self._describe("Output")
        if len(self.inputs) != 1:
            raise OrtBridgeError(
                f"the model has {len(self.inputs)} inputs; this binds one, the converter's tensor")
        model_input = self.inputs[0]
        if model_input.dtype != converter.dtype:
            raise OrtBridgeError(
                f"the model's input {model_input.name!r} is {model_input.dtype}, the "
                f"converter makes {converter.dtype}; build the converter with "
                f"dtype={model_input.dtype!r}")
        self._check_shape(converter.shape)

        api.call("CreateMemoryInfo", [c_char_p, c_int, c_int, c_int, c_void_p],
                 b"DML", _DEVICE_ALLOCATOR, 0, _MEM_DEFAULT, byref(self._memory))
        api.call("CreateGPUAllocationFromD3DResource", [c_void_p, c_void_p],
                 c_void_p(resource), byref(self._allocation))
        self._in_names = (c_char_p * 1)(model_input.name.encode())
        self._out_names = (c_char_p * len(self.outputs))(
            *(o.name.encode() for o in self.outputs))

    def _describe(self, kind: str) -> List[TensorInfo]:
        api = self._api
        count = c_size_t()
        api.call(f"SessionGet{kind}Count", [c_void_p, c_void_p], self._session, byref(count))
        allocator = c_void_p()
        api.call("GetAllocatorWithDefaultOptions", [c_void_p], byref(allocator))
        described = []
        for index in range(count.value):
            raw = c_void_p()
            api.call(f"SessionGet{kind}Name", [c_void_p, c_size_t, c_void_p, c_void_p],
                     self._session, index, allocator, byref(raw))
            name = ctypes.string_at(raw.value).decode()
            api.call("AllocatorFree", [c_void_p, c_void_p], allocator, raw)
            type_info = c_void_p()
            api.call(f"SessionGet{kind}TypeInfo", [c_void_p, c_size_t, c_void_p],
                     self._session, index, byref(type_info))
            try:
                tensor_info = c_void_p()
                api.call("CastTypeInfoToTensorInfo", [c_void_p, c_void_p], type_info,
                         byref(tensor_info))
                if not tensor_info.value:
                    raise OrtBridgeError(f"{kind.lower()} {name!r} is not a tensor")
                dtype, shape = self._tensor_info(tensor_info)
            finally:
                api.release("ReleaseTypeInfo", type_info)
            described.append(TensorInfo(name, dtype, shape))
        return described

    def _tensor_info(self, info: c_void_p) -> Tuple[str, Tuple[int, ...]]:
        api = self._api
        element, ndim = c_int(), c_size_t()
        api.call("GetTensorElementType", [c_void_p, c_void_p], info, byref(element))
        api.call("GetDimensionsCount", [c_void_p, c_void_p], info, byref(ndim))
        dims = (c_int64 * ndim.value)()
        api.call("GetDimensions", [c_void_p, c_void_p, c_size_t], info, dims, ndim.value)
        dtype = ELEMENT_TYPES.get(element.value)
        if dtype is None:
            raise OrtBridgeError(f"element type {element.value} has no NumPy equivalent here")
        return dtype, tuple(int(d) for d in dims)

    def _check_shape(self, shape: Tuple[int, ...]) -> None:
        # The first dimension is how many regions a call converts, and a fixed
        # one is checked by run(), where that number is known.
        name, _, wanted = self.inputs[0]
        if len(wanted) != len(shape) or any(
                w > 0 and w != s for w, s in zip(wanted[1:], shape[1:])):
            raise OrtBridgeError(
                f"the model's input {name!r} is {wanted}, the converter makes {shape}; "
                "-1 is any size")

    # -- running --------------------------------------------------------------

    def _value(self, shape: Tuple[int, ...]) -> c_void_p:
        """The OrtValue over the converter's buffer, at this result's shape."""
        value = self._values.get(shape)
        if value is None:
            wanted = self.inputs[0].shape[0]
            if wanted > 0 and wanted != shape[0]:
                raise OrtBridgeError(
                    f"the model takes a batch of {wanted}, this tensor has {shape[0]}")
            value = self._tensor_over(self._memory, self._allocation, shape,
                                      self._converter.dtype)
            self._values[shape] = value
        return value

    def _tensor_over(self, memory, data, shape: Tuple[int, ...], dtype: str) -> c_void_p:
        value = c_void_p()
        nbytes = math.prod(shape) * np.dtype(dtype).itemsize
        self._api.call("CreateTensorWithDataAsOrtValue",
                       [c_void_p, c_void_p, c_size_t, c_void_p, c_size_t, c_int, c_void_p],
                       memory, data, nbytes, (c_int64 * len(shape))(*shape), len(shape),
                       ELEMENT_OF[dtype], byref(value))
        return value

    @contextlib.contextmanager
    def _in_use(self, tensor):
        """This session, for one call: DirectML takes no two runs at once."""
        if not self._running.acquire(blocking=False):
            raise OrtBridgeError("this Session is running on another thread")
        try:
            if not self._session:
                raise OrtBridgeError("this Session is closed")
            if getattr(tensor, "_converter", None) is not self._converter:
                raise OrtBridgeError(
                    "run() takes the tensor that process() of this Session's converter "
                    "returned, not another converter's or an array")
            if self._converter._impl is None:
                raise OrtBridgeError("this Session's converter is closed")
            yield
        finally:
            self._running.release()

    def run(self, tensor) -> Dict[str, np.ndarray]:
        """Run the model on what ``process()`` just returned; ``{output name: array}``."""
        with self._in_use(tensor):
            return self._run(self._value(tensor.shape))

    def _run(self, value: c_void_p) -> Dict[str, np.ndarray]:
        api = self._api
        outputs = (c_void_p * len(self.outputs))()
        api.call("Run", [c_void_p, c_void_p, c_void_p, c_void_p, c_size_t, c_void_p,
                         c_size_t, c_void_p],
                 self._session, None, self._in_names, (c_void_p * 1)(value), 1,
                 self._out_names, len(self.outputs), outputs)
        results = {}
        try:
            for info, out in zip(self.outputs, outputs):
                shape_info = c_void_p()
                api.call("GetTensorTypeAndShape", [c_void_p, c_void_p], out, byref(shape_info))
                try:
                    dtype, shape = self._tensor_info(shape_info)
                finally:
                    api.release("ReleaseTensorTypeAndShapeInfo", shape_info)
                data = c_void_p()
                api.call("GetTensorMutableData", [c_void_p, c_void_p], out, byref(data))
                count = math.prod(shape)
                nbytes = count * np.dtype(dtype).itemsize
                buffer = (ctypes.c_char * nbytes).from_address(data.value) if nbytes else b""
                results[info.name] = np.frombuffer(buffer, dtype).reshape(shape).copy()
        finally:
            for out in outputs:
                api.release("ReleaseValue", out)
        return results

    def verify(self, tensor, rtol: float = 1e-3, atol: float = 1e-3) -> float:
        """Check the binding by its numbers; return the largest difference.

        Runs the model on the bound buffer, and again on a copy of it
        (``tensor.numpy()``) that ONNX Runtime uploads itself. ONNX Runtime takes
        any pointer for a DirectML tensor unchecked, so a run that succeeds does
        not show what it read. Once after building the session is enough.

        Raises:
            OrtBridgeError: the two differ by more than ``rtol`` and ``atol`` allow.
        """
        with self._in_use(tensor):
            bound = self._run(self._value(tensor.shape))
            host = np.ascontiguousarray(tensor.numpy())
            memory, value = c_void_p(), c_void_p()
            self._api.call("CreateCpuMemoryInfo", [c_int, c_int, c_void_p], _ARENA_ALLOCATOR,
                           _MEM_DEFAULT, byref(memory))
            try:
                value = self._tensor_over(memory, host.ctypes.data_as(c_void_p), host.shape,
                                          host.dtype.name)
                copied = self._run(value)
            finally:
                self._api.release("ReleaseValue", value)
                self._api.release("ReleaseMemoryInfo", memory)
        worst = 0.0
        for name, got in bound.items():
            want = copied[name]
            a, b = got.astype(np.float64), want.astype(np.float64)
            same = a.shape == b.shape
            diff = float(np.abs(a - b).max()) if same and a.size else 0.0
            worst = max(worst, diff)
            if not same or not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
                raise OrtBridgeError(
                    f"output {name!r} differs between the bound buffer and a copy of it "
                    f"(max |difference| {diff:g}): the binding is not reading the "
                    "converter's tensor")
        return worst

    # -- lifetime ---------------------------------------------------------------

    def close(self) -> None:
        """Release the session and its hold on the converter's buffer.

        Waits for a :meth:`run` on another thread. Safe to call twice.
        """
        with self._running:
            api = self._api
            for value in self._values.values():
                api.release("ReleaseValue", value)
            self._values.clear()
            api.release("ReleaseSession", self._session)
            if self._allocation:
                api.call("FreeGPUAllocation", [c_void_p], self._allocation)
            api.release("ReleaseMemoryInfo", self._memory)
            self._session, self._allocation, self._memory = c_void_p(), c_void_p(), c_void_p()
            for name in ("_dml", "_queue", "_device"):
                _capi.com_release(getattr(self, name))
                setattr(self, name, 0)
            self._converter = None

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 -- half built, or Python is shutting down
            pass

    def __repr__(self) -> str:
        state = "closed" if not self._session else (
            f"{self.inputs[0].name} {self.inputs[0].shape} -> "
            f"{', '.join(o.name for o in self.outputs)}")
        return f"<rapidshot_ort.Session {state}>"
