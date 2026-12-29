"""rapidshot_ort.Session on a real DirectML device, checked by its numbers.

ONNX Runtime takes any pointer for a DirectML tensor, so a session that builds and
runs does not show what it read. The models are made here: ``x * 2`` is exact in both
float types, so its output says what the input was, element for element.
"""
import ctypes
import gc
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from rapidshot import GpuConverter, native  # noqa: E402
from rapidshot.geometry import Surface  # noqa: E402
from rapidshot.util.gpu_memory import process_gpu_memory_mb  # noqa: E402

import rapidshot_ort  # noqa: E402
from rapidshot_ort import OrtBridgeError, _capi  # noqa: E402
from test_letterbox import frame_of, noise  # noqa: E402,F401

SIZE = 64
CROPS = [(0, 0, 400, 300), (400, 300, 800, 600), (100, 50, 900, 700)]
FLOAT = {"float16": TensorProto.FLOAT16, "float32": TensorProto.FLOAT}


@pytest.fixture(autouse=True)
def directml():
    if not native.is_available():
        pytest.skip("needs rapidshot-native")
    try:
        _capi.api()
    except OrtBridgeError as error:
        pytest.skip(str(error))


@pytest.fixture
def frame(frame_of):  # noqa: F811
    return frame_of(noise(1920, 1080))


@pytest.fixture
def model(tmp_path):
    """Saves a model and returns its path."""
    def save(nodes, inputs, outputs, constants=()):
        info = helper.make_tensor_value_info
        graph = helper.make_graph(nodes, "test", [info(*i) for i in inputs], [info(*o) for o in outputs],
                                  [numpy_helper.from_array(v, k) for k, v in dict(constants).items()])
        path = tmp_path / f"model{len(list(tmp_path.iterdir()))}.onnx"
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), str(path))
        return path
    return save


@pytest.fixture
def doubling(model):
    def make(shape=(1, 3, SIZE, SIZE), dtype="float16"):
        kind = FLOAT[dtype]
        return model([helper.make_node("Mul", ["x", "two"], ["y"]),
                      helper.make_node("ReduceMean", ["x"], ["mean"], keepdims=0)],
                     [("x", kind, shape)], [("y", kind, shape), ("mean", kind, [])],
                     {"two": np.array(2, dtype)})
    return make


@pytest.fixture
def slow(model):
    """Makes a model that takes a while: ``layers`` convolutions of a large picture."""
    weights = np.zeros((3, 3, 7, 7), np.float32)

    def make(layers):
        nodes = [helper.make_node("Conv", [f"x{i}" if i else "x", "w"], [f"x{i + 1}" if i + 1 < layers else "y"],
                                  pads=[3] * 4) for i in range(layers)]
        return model(nodes, [("x", TensorProto.FLOAT, (1, 3, 1024, 1024))],
                     [("y", TensorProto.FLOAT, (1, 3, 1024, 1024))], {"w": weights})
    return make


@pytest.mark.parametrize("options", [
    {}, {"dtype": "float32"}, {"layout": "nhwc"}, {"crop": CROPS[1]},
    {"fit": "letterbox", "normalize": "imagenet"}, {"sampling": "nearest", "bgr": True},
], ids=str)
def test_the_model_reads_the_converters_tensor(frame, doubling, options):
    converter = GpuConverter(frame, (SIZE, SIZE * 2), **{"dtype": "float16", **options})
    tensor = converter.process(frame)
    with rapidshot_ort.Session(doubling(tensor.shape, tensor.dtype), converter) as session:
        outputs = session.run(tensor)
        expected = tensor.numpy()
        assert expected.std() > 0
        np.testing.assert_array_equal(outputs["y"], expected * 2)
        assert outputs["mean"] == pytest.approx(expected.astype(np.float64).mean(), abs=1e-3)
        assert session.verify(tensor) <= 1e-3


def test_a_display_that_is_rotated(frame_of, doubling):  # noqa: F811
    frame = frame_of(noise(1920, 1080), region=(0, 0, 1080, 1920), rotation=90)
    converter = GpuConverter(frame, (SIZE, SIZE), dtype="float16")
    tensor = converter.process(frame)
    with rapidshot_ort.Session(doubling(), converter) as session:
        np.testing.assert_array_equal(session.run(tensor)["y"], tensor.numpy() * 2)


def test_each_run_reads_what_was_just_converted(frame, doubling):
    converter = GpuConverter(frame, (SIZE, SIZE), dtype="float16")
    expected = [converter.process(frame, crop).numpy() * 2 for crop in CROPS]
    assert not np.array_equal(expected[0], expected[1])
    with rapidshot_ort.Session(doubling(), converter) as session:
        for i in range(150):
            tensor = converter.process(frame, CROPS[i % 3])
            np.testing.assert_array_equal(session.run(tensor)["y"], expected[i % 3])


def test_a_batch_binds_as_many_regions_as_were_converted(frame, doubling):
    converter = GpuConverter(frame, (SIZE, SIZE), dtype="float16", batch=3)
    with rapidshot_ort.Session(doubling(("batch", 3, SIZE, SIZE)), converter) as session:
        assert session.inputs[0].shape == (-1, 3, SIZE, SIZE)
        for count in (3, 1, 2, 3):
            tensor = converter.process(frame, regions=CROPS[:count])
            result = session.run(tensor)["y"]
            assert result.shape[0] == count
            np.testing.assert_array_equal(result, tensor.numpy() * 2)


def test_a_fixed_batch_takes_that_many_regions(frame, doubling):
    converter = GpuConverter(frame, (SIZE, SIZE), dtype="float16", batch=2)
    with rapidshot_ort.Session(doubling((2, 3, SIZE, SIZE)), converter) as session:
        tensor = converter.process(frame, regions=CROPS[:2])
        np.testing.assert_array_equal(session.run(tensor)["y"], tensor.numpy() * 2)
        with pytest.raises(OrtBridgeError, match="takes a batch of 2, this tensor has 1"):
            session.run(converter.process(frame))


def test_what_the_model_finds_is_put_back_on_the_screen(frame_of, model):  # noqa: F811
    """The whole way: letterboxed tensor, a model that finds the brightest spot, to_screen()."""
    path = model([helper.make_node("ReduceSum", ["x", "colours"], ["sum"], keepdims=0),
                  helper.make_node("Reshape", ["sum", "flat"], ["line"]),
                  helper.make_node("ArgMax", ["line"], ["where"], axis=0, keepdims=0)],
                 [("x", TensorProto.FLOAT, (1, 3, 640, 640))], [("where", TensorProto.INT64, [])],
                 {"colours": np.array([1]), "flat": np.array([-1])})
    image = np.zeros((1080, 1920, 4), np.uint8)
    frame = frame_of(image)
    converter = GpuConverter(frame, (640, 640), dtype="float32", fit="letterbox", pad_color=0)
    with rapidshot_ort.Session(path, converter) as session:
        for left, top in ((40, 60), (1700, 900), (960, 540)):
            image[:] = 0
            image[top:top + 30, left:left + 30] = 255
            tensor = converter.process(frame_of(image, surface=Surface(0, 0, 1920, 1080)))
            y, x = divmod(int(session.run(tensor)["where"]), 640)
            (found,) = tensor.to_screen([[x, y, x + 1, y + 1]])
            assert left <= found[0] + 1.5 and found[2] - 1.5 <= left + 30
            assert top <= found[1] + 1.5 and found[3] - 1.5 <= top + 30


YOLO = Path(__file__).resolve().parents[2] / "build" / "section7" / "model" / "yolo11n.onnx"


@pytest.mark.skipif(not YOLO.is_file(), reason="needs benchmarks/prepare_model.py to have been run")
def test_yolo11n_agrees_with_the_cpu_provider(frame_of):  # noqa: F811
    """A real detector, against an engine that shares nothing with DirectML; then the
    README's way from its output to the screen."""
    import onnxruntime
    image = np.full((900, 1600, 4), 200, np.uint8)
    image[300:, 500:1100] = noise(600, 600)
    frame = frame_of(image, surface=Surface(100, 50, 1600, 900))
    converter = GpuConverter(frame, (640, 640), dtype="float32", fit="letterbox")
    tensor = converter.process(frame)
    with rapidshot_ort.Session(YOLO, converter) as session:
        outputs = session.run(tensor)
        assert session.verify(tensor) <= 1e-3
    cpu = onnxruntime.InferenceSession(str(YOLO), providers=["CPUExecutionProvider"])
    expected = cpu.run(None, {"images": tensor.numpy()})[0]
    assert outputs["output0"].shape == (1, 84, 8400)
    np.testing.assert_allclose(outputs["output0"][:, 4:], expected[:, 4:], atol=1e-3)       # scores
    # Tensor pixels. Intel's own kernels for DirectML move some boxes by up to 1.4,
    # plain onnxruntime's as much; with them turned off, or on NVIDIA, it is 0.003.
    np.testing.assert_allclose(outputs["output0"][:, :4], expected[:, :4], atol=2)

    names = {"outputs": outputs, "tensor": tensor}
    exec(README_EXAMPLES[1], names)     # noqa: S102
    left, top, right, bottom = names["box"][0]
    assert 100 <= left < right <= 1700 and 50 <= top < bottom <= 950


README_EXAMPLES = re.findall(r"```python\n(.*?)```", (Path(__file__).parents[1] / "README.md").read_text("utf-8"), re.S)


def test_the_readmes_example(frame_of, model, monkeypatch):  # noqa: F811
    """Run as it stands, on a camera that reports no change, then two frames, then stops."""
    path = model([helper.make_node("ReduceMean", ["x"], ["mean"], keepdims=0)],
                 [("x", TensorProto.FLOAT16, (1, 3, 640, 640))], [("mean", TensorProto.FLOAT16, [])])
    given = iter([None, frame_of(noise(seed=1)), None, frame_of(noise(seed=2))])
    monkeypatch.setattr("rapidshot.create", lambda: SimpleNamespace(grab_frame=lambda: next(given)))
    names = {}
    with pytest.raises(StopIteration):
        exec(README_EXAMPLES[0].replace('"model.onnx"', repr(str(path))), names)      # noqa: S102
    assert names["outputs"]["mean"] == pytest.approx(names["tensor"].numpy().mean(dtype=np.float64), abs=1e-3)
    names["session"].close()


# --------------------------------------------------------------------------
# verify()
# --------------------------------------------------------------------------

def test_verify_catches_a_session_that_reads_another_buffer(frame, doubling):
    converter, other = (GpuConverter(frame, (SIZE, SIZE), dtype="float16") for _ in range(2))
    tensor = converter.process(frame, CROPS[0])
    other.process(frame, CROPS[1])
    with rapidshot_ort.Session(doubling(), converter) as session:
        assert session.verify(tensor) == 0.0
        api, wrong = _capi.api(), ctypes.c_void_p()
        api.call("CreateGPUAllocationFromD3DResource", [ctypes.c_void_p, ctypes.c_void_p],
                 ctypes.c_void_p(other.output_resource_address), ctypes.byref(wrong))
        api.release("ReleaseValue", session._values.pop(tensor.shape))
        api.call("FreeGPUAllocation", [ctypes.c_void_p], session._allocation)
        session._allocation = wrong
        session.run(tensor)             # raises nothing: ONNX Runtime cannot tell
        with pytest.raises(OrtBridgeError, match="not reading the converter's tensor"):
            session.verify(tensor)


# --------------------------------------------------------------------------
# threads, and letting go
# --------------------------------------------------------------------------

def test_another_thread_may_run_it_but_not_two_at_once(frame, slow):
    converter = GpuConverter(frame, (1024, 1024), dtype="float32")
    tensor = converter.process(frame)
    # A CPU posing as a GPU, as on GitHub, takes about a second for each layer.
    session = rapidshot_ort.Session(slow(2 if converter.on_software_gpu else 60), converter)
    session.run(tensor)
    results = []
    thread = threading.Thread(target=lambda: results.append(session.run(tensor)))
    thread.start()
    deadline = time.monotonic() + 10
    while not session._running.locked() and not results:    # Python runs meanwhile
        assert time.monotonic() < deadline
    assert not results, "the model was too quick for this test"
    with pytest.raises(OrtBridgeError, match="another thread"):
        session.run(tensor)
    session.close()                     # waits for it
    thread.join(60)
    assert results and results[0]["y"].shape == (1, 3, 1024, 1024)


def test_closing_gives_everything_back(frame, doubling):
    path = doubling((1, 3, 1024, 1024), "float32")
    converter = GpuConverter(frame, (1024, 1024), dtype="float32")
    tensor = converter.process(frame)

    def once(close):
        session = rapidshot_ort.Session(path, converter)
        session.run(tensor)
        if close:
            session.close()
            session.close()
            with pytest.raises(OrtBridgeError, match="closed"):
                session.run(tensor)

    for _ in range(3):
        once(True)
    gc.collect()
    before = sum(process_gpu_memory_mb().values())
    for i in range(12):
        once(close=i % 2)
    gc.collect()
    assert sum(process_gpu_memory_mb().values()) - before < 20      # one session's output alone is 12 MB


def references(address):
    """How many references a COM object has: AddRef() and Release() return it."""
    _capi.com(address, 1, [], restype=ctypes.c_ulong)
    return _capi.com(address, _capi.UNKNOWN_RELEASE, [], restype=ctypes.c_ulong)


def test_closing_lets_go_of_the_buffer_and_the_device(frame, doubling, monkeypatch):
    converter = GpuConverter(frame, (SIZE, SIZE), dtype="float16")
    tensor = converter.process(frame)
    buffer = converter.output_resource_address
    session = rapidshot_ort.Session(doubling(), converter)
    session.run(tensor)
    device, value = session._device, session._values[tensor.shape].value
    ours = ctypes.c_void_p(device)
    _capi.com(device, 1, [], restype=ctypes.c_ulong)    # so that it can be counted afterwards
    held = references(buffer), references(device)
    released = []
    release = _capi.Api.release
    monkeypatch.setattr(_capi.Api, "release", lambda self, name, handle: (
        released.append((name, getattr(handle, "value", handle))), release(self, name, handle)))
    session.close()
    assert ("ReleaseValue", value) in released
    assert references(buffer) == 1 < held[0]
    after = references(device)
    _capi.com_release(ours.value)
    again = rapidshot_ort.Session(doubling(), converter)
    again.run(tensor)
    again.close()
    assert after < held[1] and references(device) == after - 1


def test_a_session_whose_converter_was_closed(frame, doubling):
    converter = GpuConverter(frame, (SIZE, SIZE), dtype="float16")
    tensor = converter.process(frame)
    session = rapidshot_ort.Session(doubling(), converter)
    session.run(tensor)
    converter.close()
    with pytest.raises(OrtBridgeError, match="converter is closed"):
        session.run(tensor)
    session.close()


# --------------------------------------------------------------------------
# what it refuses
# --------------------------------------------------------------------------

@pytest.mark.parametrize("size, options, message", [
    ((SIZE, SIZE), {"dtype": "float32"}, "dtype='float16'"),
    ((SIZE * 2, SIZE), {"dtype": "float16"}, r"is \(1, 3, 64, 64\), the converter makes"),
    ((SIZE, SIZE), {"dtype": "float16", "layout": "nhwc"}, "the converter makes"),
    ((SIZE, SIZE), {"pixel_format": "nv12"}, "makes nv12, a model needs a tensor"),
])
def test_a_converter_that_does_not_fit_the_model(frame, doubling, size, options, message):
    with pytest.raises(OrtBridgeError, match=message):
        rapidshot_ort.Session(doubling(), GpuConverter(frame, size, **options))


def test_a_model_with_two_inputs(frame, model):
    shape = (1, 3, SIZE, SIZE)
    path = model([helper.make_node("Add", ["a", "b"], ["c"])],
                 [("a", FLOAT["float16"], shape), ("b", FLOAT["float16"], shape)], [("c", FLOAT["float16"], shape)])
    with pytest.raises(OrtBridgeError, match="2 inputs"):
        rapidshot_ort.Session(path, GpuConverter(frame, (SIZE, SIZE), dtype="float16"))


def test_a_model_that_is_not_there(frame, tmp_path):
    with pytest.raises(OrtBridgeError, match="CreateSession.*missing.onnx"):
        rapidshot_ort.Session(tmp_path / "missing.onnx", GpuConverter(frame, (SIZE, SIZE), dtype="float16"))


def test_only_its_own_converters_tensor(frame, doubling):
    converter, other = (GpuConverter(frame, (SIZE, SIZE), dtype="float16") for _ in range(2))
    tensor, foreign = converter.process(frame), other.process(frame)
    with rapidshot_ort.Session(doubling(), converter) as session:
        for wrong in (foreign, tensor.numpy()):
            with pytest.raises(OrtBridgeError, match="this Session's converter"):
                session.run(wrong)


# --------------------------------------------------------------------------
# finding ONNX Runtime
# --------------------------------------------------------------------------

@pytest.mark.parametrize("present, missing", [([], "onnxruntime.dll"), (["onnxruntime.dll"], "DirectML.dll")])
def test_an_onnxruntime_without_directml(tmp_path, present, missing):
    for name in present:
        (tmp_path / name).write_bytes(b"")
    with pytest.raises(OrtBridgeError, match=rf"{missing} does not exist.*rapidshot-ort\[windowsml\]"):
        _capi.Api(str(tmp_path))


def test_a_plain_onnxruntime_installed_over_one_with_directml(monkeypatch):
    """Both install into one folder, so DirectML.dll is there and its provider is not."""
    call = _capi.Api.call

    def without(self, name, argtypes, *args):
        if name == "GetExecutionProviderApi":
            args = (b"no such provider",) + args[1:]
        return call(self, name, argtypes, *args)
    monkeypatch.setattr(_capi.Api, "call", without)
    with pytest.raises(OrtBridgeError, match=r"built without DirectML.*rapidshot-ort\[windowsml\]"):
        _capi.Api()


def test_a_function_outside_the_dll_is_not_called():
    api = object.__new__(_capi.Api)
    api.lo, api.hi, api.path = 0x1000, 0x2000, "onnxruntime.dll"
    table = (ctypes.c_void_p * 3)(0x1800, 0x9000, None)
    assert api._checked(ctypes.addressof(table), 0, "inside") == 0x1800
    for slot in (1, 2):
        with pytest.raises(OrtBridgeError, match="does not point into"):
            api._checked(ctypes.addressof(table), slot, "outside")
