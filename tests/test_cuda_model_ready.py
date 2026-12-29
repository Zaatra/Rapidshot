"""What 2.11 added to GpuConverter, read through CUDA: with CuPy and with Torch.

On frames made from pixels, so no changing screen is needed. The first GPU must be the
NVIDIA one, which on a hybrid laptop means NVIDIA-only mode; otherwise these skip.
"""
import ctypes
import gc
import threading

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")
cp = pytest.importorskip("cupy", reason="CuPy not installed")

from rapidshot import CrossAdapterRequired, GpuConverter, native  # noqa: E402
from rapidshot.geometry import Surface  # noqa: E402
from rapidshot.util.gpu_memory import process_gpu_memory_mb  # noqa: E402
from test_letterbox import frame_of, noise  # noqa: E402,F401

pytestmark = pytest.mark.skipif(not native.is_available(), reason="native extension not built")

OPTIONS = {
    "letterbox": dict(fit="letterbox"),
    "imagenet": dict(normalize="imagenet"),
    "clip-letterbox-bgr": dict(normalize="clip", fit="letterbox", bgr=True),
    "fp32-crop": dict(dtype="float32", mean=(0.5, 0.4, 0.3), std=(0.2, 0.3, 0.4), crop=(10, 20, 190, 120)),
}


@pytest.fixture
def converted(frame_of):  # noqa: F811
    """(converter, its tensor, make another frame), or a skip where CUDA cannot reach it."""
    def make(rotation=0, **options):
        def frame(seed):
            image = noise(seed=seed)
            stored = np.rot90(image, rotation // 90).copy()
            height, width = image.shape[:2]
            return frame_of(stored, region=(0, 0, width, height), rotation=rotation,
                            surface=Surface(300, 40, stored.shape[1], stored.shape[0], rotation))
        first = frame(1)
        converter = GpuConverter(first, (160, 96), **{"dtype": "float16", **options})
        tensor = converter.process(first)
        try:
            tensor.to_cupy()
        except CrossAdapterRequired as error:
            pytest.skip(str(error))
        return converter, tensor, frame
    return make


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS)
def test_cupy_reads_what_was_converted(converted, options, rotation):
    converter, tensor, frame = converted(rotation, **options)
    array = tensor.to_cupy()
    for seed in (2, 3):                     # one view, and new frames through it
        converter.process(frame(seed))
        expected = tensor.numpy()
        assert expected.std() > 0
        np.testing.assert_array_equal(cp.asnumpy(array), expected)


@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS)
def test_torch_reads_it_and_maps_boxes_on_the_gpu(converted, options):
    torch = pytest.importorskip("torch", reason="Torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("this Torch has no CUDA")
    _, tensor, _ = converted(90, **options)
    shared = tensor.to_torch()
    assert shared.device.type == "cuda"
    np.testing.assert_array_equal(shared.cpu().numpy(), tensor.numpy())

    boxes = np.array([[10, 20, 60, 70, 0.9, 5], [-30, 0, 400, 96, 0.4, 1]], np.float32)
    mapped = tensor.to_screen(torch.from_numpy(boxes).cuda())
    assert mapped.device.type == "cuda"
    np.testing.assert_allclose(mapped.cpu().numpy(), tensor.to_screen(boxes), atol=1e-3)
    np.testing.assert_allclose(cp.asnumpy(tensor.to_screen(cp.asarray(boxes))), tensor.to_screen(boxes), atol=1e-3)


def test_released_on_another_thread_with_cuda_reading_it(converted):
    """Until 2.11 this leaked the buffer and its handles, without an error."""
    kernel32 = ctypes.WinDLL("kernel32")
    source = converted()[2](1)

    def held():
        gc.collect()
        count = ctypes.c_ulong()
        kernel32.GetProcessHandleCount(ctypes.c_void_p(-1), ctypes.byref(count))
        return count.value, sum(process_gpu_memory_mb().values())

    def once():
        converter = GpuConverter(source, (1024, 1024), dtype="float16")
        things = [converter, converter.process(source)]
        del converter
        things.append(things[1].to_cupy())
        assert float(things[2].max()) > 0
        thread = threading.Thread(target=things.clear)
        thread.start()
        thread.join(30)
        assert not thread.is_alive()

    for _ in range(3):
        once()
    handles, memory = held()
    for _ in range(20):
        once()
    after = held()                          # one converter holds 24 MB or more
    assert after[0] - handles < 20 and after[1] - memory < 20, (handles, memory, after)
