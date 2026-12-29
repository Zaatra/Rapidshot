"""GpuConverter must let other Python threads run while the GPU works.

`GpuConverter12.process()` and `read_back()` held the GIL through their GPU
waits. Measured 2026-11-17 on an Intel UHD at 2560x1600 NV12: a second Python
thread made 36% of its idle progress during `process()`, and an encoder thread
beside a capture thread saw NVENC's 4.2 ms call take 13.5 ms. After the fix,
100% and 96% (with readback). The older GpuPreprocessor12 had the same fix in
2026-08 for the same reason.

Needs a real capture and the native extension; skips without them, and on a
software adapter (WARP: a CI runner, a VM without a GPU). There the "GPU" work
is emulated on CPU threads across most cores -- measured 2026-11-22 at 322 ms
of CPU for a 2560x1600 NV12 frame that takes 12 ms -- so another thread is
starved of cores, not of the GIL, and its share says nothing about the GIL.
Loosening the bound to pass there (0.36, PR #15) left it level with the bug
itself (0.34-0.36): it is skipped there instead, and the bound on a real GPU
is 0.6 -- 0.34 with the bug, 1.0 without it -- loose enough that load on the
machine does not make it flaky.

A CI runner's display adapter can be emulated without DXGI calling it software,
and the share there was 57% once and above 60% the other times (2026-12-29). So
the CPU time is measured too: waiting for a real GPU costs none, and the process
then uses the one core of the counting thread. The best of three tries counts,
because the bug lowers every one of them.
"""

import threading
import time

import pytest

rapidshot = pytest.importorskip("rapidshot")
from rapidshot import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or rapidshot.GpuConverter is None,
    reason="native extension not built")


def _held_frame(camera, tries=600):
    for _ in range(tries):
        frame = camera.grab_frame()
        if frame is not None:
            return frame
    pytest.skip("no frame captured -- the screen must be changing")


def _other_thread_progress(work, seconds=0.6):
    """The other thread's progress beside ``work`` against its progress alone,
    and how many cores this process kept busy meanwhile."""
    count, stop = [0], threading.Event()

    def spin():
        while not stop.is_set():
            count[0] += 1

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    time.sleep(0.1)

    def rate(job):
        start_count, start = count[0], time.perf_counter()
        while time.perf_counter() - start < seconds:
            job()
        return (count[0] - start_count) / (time.perf_counter() - start)

    try:
        idle = rate(lambda: time.sleep(0.005))
        cpu, wall = time.process_time(), time.perf_counter()
        busy = rate(work)
        cores = (time.process_time() - cpu) / (time.perf_counter() - wall)
    finally:
        stop.set()
        thread.join()
    return busy / idle, cores


@pytest.mark.parametrize("readback", [False, True], ids=["process", "process+numpy"])
def test_another_thread_keeps_running_during_a_conversion(readback):
    try:
        camera = rapidshot.create(output_color="BGRA")
    except Exception as exc:  # noqa: BLE001 - no capture on this machine
        pytest.skip(f"capture unavailable: {type(exc).__name__}: {exc}")
    try:
        frame = _held_frame(camera)
        with frame:
            converter = rapidshot.GpuConverter(
                frame, (camera.width, camera.height), pixel_format="nv12")
            if converter.on_software_gpu:
                converter.close()
                pytest.skip("software adapter: its 'GPU' work occupies the CPU "
                            "cores, which measures core contention, not the GIL")
            converter.process(frame)

            def work():
                tensor = converter.process(frame)
                if readback:
                    tensor.numpy()

            tries = []
            while len(tries) < 3 and (not tries or tries[-1][0] <= 0.6):
                tries.append(_other_thread_progress(work))
            converter.close()
    finally:
        camera.release()
    share, cores = max(tries)
    if share <= 0.6 and cores > 1.5:
        pytest.skip(f"emulated GPU: {cores:.1f} cores busy while the other thread made "
                    f"{share:.0%} of its idle progress, which is core contention")
    assert share > 0.6, (
        f"another Python thread made {share:.0%} of its idle progress at best during "
        f"GpuConverter work, with {cores:.1f} cores busy: the GPU wait is holding the "
        f"GIL (progress and cores of each try: {tries})")
