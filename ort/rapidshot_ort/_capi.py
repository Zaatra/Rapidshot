"""The slice of ONNX Runtime's C API this package calls, through ctypes.

**Why not the onnxruntime Python API.** The ``onnxruntime`` package links ORT
statically into its extension module; the ``onnxruntime.dll`` beside it is a
separate copy that Python never loads. A DirectML allocation made through one
copy means nothing to the other, so RapidShot's ``ID3D12Resource`` cannot be
bound into an ``onnxruntime.InferenceSession``. This module drives
``onnxruntime.dll`` end to end instead, and the session it makes is its own.

**Why fixed slot numbers.** ``OrtApi`` is a table of function pointers that ORT
only appends to, so a function's slot never moves, and asking for
:data:`ORT_API_VERSION` returns that layout from any later ORT. The slots below
were counted by a script from the published headers of 1.24.4, 1.30.0, 1.30.1 and
1.32.0 (2026-12-29), and every pointer is checked to lie inside
``onnxruntime.dll`` before it is called.
"""
import ctypes
import importlib.util
import os
import threading
from ctypes import byref, c_char_p, c_int, c_uint32, c_void_p
from typing import Dict, Optional, Tuple

#: The OrtApi layout requested. 24 is onnxruntime 1.24; any later ORT serves it.
ORT_API_VERSION = 24

#: OrtApi slots, from onnxruntime_c_api.h.
SLOTS: Dict[str, int] = {
    "GetErrorMessage": 2, "CreateEnv": 3, "CreateSession": 7, "Run": 9,
    "CreateSessionOptions": 10, "SetSessionExecutionMode": 13, "DisableMemPattern": 17,
    "SessionGetInputCount": 30, "SessionGetOutputCount": 31,
    "SessionGetInputTypeInfo": 33, "SessionGetOutputTypeInfo": 34,
    "SessionGetInputName": 36, "SessionGetOutputName": 37,
    "CreateTensorWithDataAsOrtValue": 49, "GetTensorMutableData": 51,
    "CastTypeInfoToTensorInfo": 55, "GetTensorElementType": 60,
    "GetDimensionsCount": 61, "GetDimensions": 62, "GetTensorTypeAndShape": 65,
    "CreateMemoryInfo": 68, "CreateCpuMemoryInfo": 69, "AllocatorFree": 76,
    "GetAllocatorWithDefaultOptions": 78, "ReleaseStatus": 93, "ReleaseMemoryInfo": 94,
    "ReleaseSession": 95, "ReleaseValue": 96, "ReleaseTypeInfo": 98,
    "ReleaseTensorTypeAndShapeInfo": 99, "ReleaseSessionOptions": 100,
    "GetExecutionProviderApi": 195,
}

#: OrtDmlApi slots, from dml_provider_factory.h.
DML_SLOTS: Dict[str, int] = {
    "SessionOptionsAppendExecutionProvider_DML1": 1,
    "CreateGPUAllocationFromD3DResource": 2,
    "FreeGPUAllocation": 3,
}

#: ONNXTensorElementDataType -> NumPy dtype name.
ELEMENT_TYPES: Dict[int, str] = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32",
    7: "int64", 9: "bool", 10: "float16", 11: "float64", 12: "uint32", 13: "uint64",
}
ELEMENT_OF = {name: code for code, name in ELEMENT_TYPES.items()}

#: OrtLoggingLevel ORT_LOGGING_LEVEL_ERROR: warnings go nowhere a user reads.
_LOG_ERROR = 3


_NEEDS_DIRECTML = (
    "This package needs an ONNX Runtime with DirectML, which plain onnxruntime is not: "
    "uninstall every onnxruntime package, then pip install \"rapidshot-ort[windowsml]\"")


class OrtBridgeError(RuntimeError):
    """ONNX Runtime, DirectML or the binding refused; the message says which."""


class _ModuleInfo(ctypes.Structure):
    _fields_ = [("base", c_void_p), ("size", c_uint32), ("entry", c_void_p)]


def _module_range(handle: int) -> Tuple[int, int]:
    psapi = ctypes.WinDLL("psapi")
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = c_void_p
    psapi.GetModuleInformation.argtypes = [c_void_p, c_void_p, c_void_p, c_uint32]
    info = _ModuleInfo()
    if not psapi.GetModuleInformation(kernel32.GetCurrentProcess(), c_void_p(handle),
                                      byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError()
    return info.base, info.base + info.size


def onnxruntime_directory() -> str:
    """The ``onnxruntime/capi`` directory, found without importing onnxruntime.

    Importing it would load the Python API's own copy of ORT for nothing.
    """
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        raise OrtBridgeError(f"ONNX Runtime is not installed. {_NEEDS_DIRECTML}")
    return os.path.join(list(spec.submodule_search_locations)[0], "capi")


class Api:
    """``onnxruntime.dll``'s OrtApi and OrtDmlApi, each pointer range-checked."""

    def __init__(self, directory: Optional[str] = None):
        self._functions: Dict[tuple, object] = {}
        directory = directory or onnxruntime_directory()
        path = os.path.join(directory, "onnxruntime.dll")
        for needed in (path, os.path.join(directory, "DirectML.dll")):
            if not os.path.isfile(needed):
                raise OrtBridgeError(f"{needed} does not exist. {_NEEDS_DIRECTML}")
        # By full path: a bare name could find another onnxruntime.dll, or the
        # older DirectML.dll of Windows itself.
        self._dll_directory = os.add_dll_directory(directory)
        self.directml = ctypes.WinDLL(os.path.join(directory, "DirectML.dll"))
        self.dll = ctypes.WinDLL(path)
        self.lo, self.hi = _module_range(self.dll._handle)
        self.path = path

        get_base = self.dll.OrtGetApiBase
        get_base.restype = c_void_p
        base = get_base()
        get_api = ctypes.WINFUNCTYPE(c_void_p, c_uint32)(self._checked(base, 0, "GetApi"))
        version = ctypes.WINFUNCTYPE(c_char_p)(self._checked(base, 1, "GetVersionString"))
        self.version = version().decode()
        api = get_api(ORT_API_VERSION)
        if not api:
            raise OrtBridgeError(
                f"ONNX Runtime {self.version} is too old: this package needs 1.24 or later")
        self._fn = {name: self._checked(api, slot, name) for name, slot in SLOTS.items()}

        dml = c_void_p()
        try:
            self.call("GetExecutionProviderApi", [c_char_p, c_uint32, c_void_p],
                      b"DML", ORT_API_VERSION, byref(dml))
            if not dml:
                raise OrtBridgeError("it returned no DirectML functions")
        except OrtBridgeError as error:
            # Also what a plain onnxruntime installed over a DirectML one gives:
            # its own onnxruntime.dll beside the other's DirectML.dll.
            raise OrtBridgeError(f"ONNX Runtime {self.version} in {directory} was built "
                                 f"without DirectML ({error}). {_NEEDS_DIRECTML}") from None
        self._fn.update({name: self._checked(dml.value, slot, f"OrtDmlApi.{name}")
                         for name, slot in DML_SLOTS.items()})

        self.directml.DMLCreateDevice.argtypes = [c_void_p, c_int, c_void_p, c_void_p]
        self.directml.DMLCreateDevice.restype = ctypes.HRESULT

    def _checked(self, table: int, slot: int, name: str) -> int:
        pointer = c_void_p.from_address(table + 8 * slot).value
        if not pointer or not self.lo <= pointer < self.hi:
            raise OrtBridgeError(
                f"{name} (slot {slot}) does not point into {self.path}; this onnxruntime "
                "does not have the layout rapidshot-ort was written against")
        return pointer

    def _function(self, name: str, restype, argtypes):
        # Made once: a ctypes prototype for each call cost 0.2 ms a run().
        key = (name, restype, tuple(argtypes))
        function = self._functions.get(key)
        if function is None:
            function = ctypes.WINFUNCTYPE(restype, *argtypes)(self._fn[name])
            self._functions[key] = function
        return function

    def call(self, name: str, argtypes, *args) -> None:
        """Call an ORT function returning ``OrtStatus*``; raise on failure."""
        status = self._function(name, c_void_p, argtypes)(*args)
        if status:
            message = self._function("GetErrorMessage", c_char_p, [c_void_p])(status)
            self._function("ReleaseStatus", None, [c_void_p])(status)
            raise OrtBridgeError(f"{name}: {message.decode(errors='replace')}")

    def release(self, name: str, handle) -> None:
        if handle:
            self._function(name, None, [c_void_p])(handle)


_api: Optional[Api] = None
_env = c_void_p()
_loading = threading.RLock()


def api() -> Api:
    """The process's one ``Api``; loaded on first use."""
    global _api
    with _loading:
        if _api is None:
            _api = Api()
        return _api


def env() -> c_void_p:
    """The process's one ``OrtEnv``. ORT wants one, and this one is never released."""
    with _loading:
        if not _env.value:
            api().call("CreateEnv", [c_int, c_char_p, c_void_p], _LOG_ERROR, b"rapidshot-ort",
                       byref(_env))
        return _env


# -- COM, by vtable slot: the three calls the session needs -------------------

class _Guid(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16),
                ("d", ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, text: str) -> "_Guid":
        h = text.replace("-", "")
        return cls(int(h[0:8], 16), int(h[8:12], 16), int(h[12:16], 16),
                   (ctypes.c_ubyte * 8)(*bytes.fromhex(h[16:])))


IID_ID3D12Device = _Guid.parse("189819f1-1db6-4b57-be54-1821339b85f7")
IID_ID3D12CommandQueue = _Guid.parse("0ec870a6-5d7e-4c22-8cfc-5baae07616ed")
IID_IDMLDevice = _Guid.parse("6dbd6437-96fd-423f-a98c-ae5e7c2a573f")

#: Vtable slots: IUnknown (3) + ID3D12Object (4) come first in each.
RESOURCE_GET_DEVICE = 7          # ID3D12DeviceChild::GetDevice
DEVICE_CREATE_COMMAND_QUEUE = 8  # ID3D12Device::CreateCommandQueue
UNKNOWN_RELEASE = 2


class _QueueDesc(ctypes.Structure):
    _fields_ = [("Type", c_int), ("Priority", c_int), ("Flags", c_int), ("NodeMask", c_uint32)]


def com(obj: int, slot: int, argtypes, *args, restype=ctypes.HRESULT):
    vtable = c_void_p.from_address(obj).value
    method = c_void_p.from_address(vtable + 8 * slot).value
    return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(method)(obj, *args)


def com_release(obj: int) -> None:
    if obj:
        com(obj, UNKNOWN_RELEASE, [], restype=ctypes.c_ulong)


def device_queue_and_dml(resource: int) -> Tuple[int, int, int]:
    """For a D3D12 resource: its device, a new direct queue on it, and a
    DirectML device over it -- each owned by the caller."""
    device, queue, dml = c_void_p(), c_void_p(), c_void_p()
    com(resource, RESOURCE_GET_DEVICE, [c_void_p, c_void_p], byref(IID_ID3D12Device),
        byref(device))
    try:
        desc = _QueueDesc(0, 0, 0, 0)   # D3D12_COMMAND_LIST_TYPE_DIRECT
        com(device.value, DEVICE_CREATE_COMMAND_QUEUE, [c_void_p, c_void_p, c_void_p],
            byref(desc), byref(IID_ID3D12CommandQueue), byref(queue))
        api().directml.DMLCreateDevice(device, 0, byref(IID_IDMLDevice), byref(dml))
    except OSError as e:
        com_release(queue.value)
        com_release(device.value)
        raise OrtBridgeError(f"could not set DirectML up on the converter's device: {e}") from e
    return device.value, queue.value, dml.value
