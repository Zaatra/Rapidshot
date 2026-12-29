"""The converter's fence for CUDA, of the overlap experiment (ROADMAP 2.11), as far as
it can be tested without CUDA: another D3D12 user waits for it instead."""
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from rapidshot import GpuConverter, native  # noqa: E402
from test_letterbox import frame_of, noise  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not native.is_available() or not hasattr(native.require().GpuConverter12, "shared_fence_handle"),
    reason="native extension not built, or without the shared fence")


def test_the_fence_says_when_a_conversion_is_done(frame_of):  # noqa: F811
    frame = frame_of(noise())
    converter = GpuConverter(frame, (64, 64))
    impl = converter._impl
    converter.process(frame)
    assert impl.shared_fence_completed is None              # nobody asked for it
    handle = impl.shared_fence_handle
    assert handle and impl.shared_fence_handle == handle
    assert impl.shared_fence_completed == impl.shared_fence_submitted   # what was before counts
    before = impl.shared_fence_submitted
    converter.process(frame)
    assert impl.shared_fence_submitted > before
    assert impl.shared_fence_completed == impl.shared_fence_submitted


def test_without_waiting_the_result_is_the_same(frame_of):  # noqa: F811
    first, second = frame_of(noise(seed=1)), frame_of(noise(seed=2))
    converter = GpuConverter(first, (96, 64))
    impl = converter._impl
    impl.shared_fence_handle
    expected = [converter.process(frame).numpy().copy() for frame in (first, second)]
    assert not np.array_equal(*expected)
    for turn in range(20):
        frame = (first, second)[turn % 2]
        impl.process(native._texture_address(frame), 1.0, 0.0, False, source_id=frame.source_id,
                     wait=False, held=True)
        impl.wait_submitted()
        assert impl.shared_fence_completed == impl.shared_fence_submitted
        assert np.array_equal(converter._tensor.numpy(), expected[turn % 2])


def test_not_waiting_needs_a_frame_that_stays(frame_of):  # noqa: F811
    frame = frame_of(noise())
    converter = GpuConverter(frame, (64, 64))
    with pytest.raises(ValueError, match="held=True"):
        converter._impl.process(native._texture_address(frame), wait=False)


OTHER_USER = """
import numpy as np, sys
sys.path.insert(0, "tests")
from rapidshot import native
ext = native.require()
source = ext.TestTexture(64, 64, bytes(64 * 64 * 4), shared=True, keyed_mutex=False, unkeyed=True)
try:
    transfer = ext.CrossAdapterTransfer(source.pointer)
except RuntimeError as error:
    sys.exit(f"not on this machine: {error}")
converter = ext.GpuConverter12(source.pointer, 32, 32)
transfer.set_consumer_fence(converter.shared_fence_handle)
transfer.wait_for_consumer(converter.shared_fence_submitted + 1)
value = transfer.transfer_async(source.pointer)
import time; time.sleep(0.1)
assert transfer.shared_fence_completed < value, "it did not wait"
converter.process(source.pointer, wait=False, held=True)
transfer.wait_shared_fence(value)       # hangs if the fence never says so
converter.wait_submitted()
print("done")
"""


def test_another_queue_can_wait_for_it():
    ran = subprocess.run([sys.executable, "-c", OTHER_USER], capture_output=True, text=True, timeout=60)
    if "not on this machine" in ran.stderr:
        pytest.skip(ran.stderr.strip()[-200:])
    assert ran.stdout.strip() == "done", ran.stderr
