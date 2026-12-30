"""camera.share(): the public side of the frame bus.

What the ring itself promises is in test_frame_bus.py, whose stand-in for a camera
is used here too. The last tests use the real screen and a real window.
"""
import _thread
import gc
import importlib.util
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import SharedFrameBus, native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or not hasattr(native.require(), "FrameRing"),
    reason="native extension not built, or without FrameRing")

from rapidshot.core import wgc  # noqa: E402
from test_frame_bus import HEIGHT, WIDTH, Screen, show  # noqa: E402
from test_letterbox_live import MARK, MarkedWindow  # noqa: E402

PIXELS = dict(dtype="uint8", layout="nhwc", sampling="nearest")


@pytest.fixture
def screen():
    yield Screen()
    gc.collect()        # A test texture must go on the thread that made it


@pytest.fixture
def bus(screen):
    """Not started: a test calls _pump()."""
    with SharedFrameBus(screen, slots=5) as made:
        yield made


def number(tensor):
    if tensor is None:
        return None
    found = np.unique(tensor.numpy())
    assert len(found) == 1, f"a mixture of {found}"
    return int(found[0])


# --------------------------------------------------------------------------
# readers of tensors
# --------------------------------------------------------------------------

def test_tensors_are_what_the_screen_showed(screen, bus):
    small, large = bus.tensors((16, 8), **PIXELS), bus.tensors((WIDTH, HEIGHT), **PIXELS)
    show(screen, bus)
    assert number(small.latest()) == 1 and small.latest() is None, "each frame once"
    show(screen, bus, 2)
    assert number(small.latest()) == 3 == number(large.latest())
    assert (small.frame.sequence, small.frames, small.rebuilds) == (3, 2, 0)
    assert small.frame.released, "nothing is held between two frames"
    assert small.stats == {"frames_consumed": 2, "frames_skipped": 1}
    assert large.stats == {"frames_consumed": 1, "frames_skipped": 0}, "what came before it is not counted"
    assert "2 tensors" in repr(small) and "2 readers" in repr(bus)


def test_regions_and_options_go_to_the_converter(screen, bus):
    regions = ((x, 0, x + 64, 64) for x in (0, 64, 128))      # which can be read once only
    reader = bus.tensors((32, 32), regions=regions, dtype="float16", fit="letterbox")
    show(screen, bus)
    tensor = reader.latest()
    assert tensor.shape == (3, 3, 32, 32) and tensor.dtype == "float16"
    assert tensor.to_screen([[0, 0, 32, 32]], index=1).tolist() == [[-236, 40, -172, 104]]


def test_a_reader_follows_the_screen_to_another_size(screen, bus):
    reader = bus.tensors((16, 16), **PIXELS)
    for size in [(256, 128), (128, 64), (512, 256)]:
        screen.recover(*size)
        show(screen, bus)
        assert number(reader.latest()) == screen.number
        assert reader.frame.width == size[0]


def test_work_on_the_last_tensor_is_waited_for(screen, bus, monkeypatch):
    waited = []
    monkeypatch.setattr(rapidshot.GpuTensor, "sync", lambda tensor: waited.append(screen.number))
    reader, other = bus.tensors((16, 8), **PIXELS), bus.tensors((16, 8), sync=False, **PIXELS)
    for _ in range(3):
        show(screen, bus)
        reader.latest(), other.latest()
    assert waited == [2, 3]


def test_loops_end_with_the_bus(screen):
    with SharedFrameBus(screen, slots=5) as bus:
        got = {"tensors": [], "frames": []}

        def tensors():
            for tensor in bus.tensors((16, 8), **PIXELS):
                got["tensors"].append(number(tensor))

        def frames():
            for frame in bus.frames():
                with frame:
                    got["frames"].append(frame.sequence)
        threads = [threading.Thread(target=target) for target in (tensors, frames)]
        for thread in threads:
            thread.start()
        while len(bus._consumers) < 2:
            time.sleep(0.001)
        for _ in range(30):
            show(screen, bus)
            time.sleep(0.005)
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    for numbers in got.values():
        assert numbers == sorted(set(numbers)) and numbers[-1] == 30


@pytest.mark.parametrize("make", [lambda bus: bus.frames(), lambda bus: bus.tensors((16, 8))], ids=["frames", "tensors"])
def test_a_loop_ends_when_its_reader_is_closed(bus, make):
    reader, ended = make(bus), threading.Event()
    thread = threading.Thread(target=lambda: (list(reader), ended.set()))
    thread.start()
    time.sleep(0.05)
    reader.close()
    assert ended.wait(5) and reader.closed and not bus.closed
    assert list(reader) == [], "and stays ended"
    with pytest.raises(RuntimeError, match="closed"):
        reader.latest()


def test_ctrl_c_ends_a_wait(bus):
    """On a still screen a loop in the main thread waits for as long as it takes."""
    reader = bus.frames()
    threading.Timer(0.2, _thread.interrupt_main).start()
    rescue = threading.Timer(8, bus.close)
    rescue.start()
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        list(reader)
    rescue.cancel()
    assert time.monotonic() - started < 4


# --------------------------------------------------------------------------
# limits
# --------------------------------------------------------------------------

def test_max_rate(screen, bus):
    reader, every = bus.frames(max_rate=20), bus.frames()
    started, taken = time.monotonic(), []
    while time.monotonic() - started < 1:
        show(screen, bus)
        every.latest().release()
        frame = reader.latest()
        if frame is not None:
            frame.release()
            taken.append(time.monotonic())
        time.sleep(0.002)
    assert 15 <= len(taken) <= 21
    assert reader.stats["frames_skipped"] > 50 and every.stats["frames_skipped"] == 0
    # The screen goes still now, and what it shows is still handed out, when it may be.
    show(screen, bus)
    with reader.latest(1) as frame:
        assert frame.sequence == screen.number


def test_a_reader_that_was_away_gets_no_burst(screen, bus):
    reader = bus.frames(max_rate=5)
    show(screen, bus)
    reader.latest().release()
    time.sleep(0.5)
    show(screen, bus)
    reader.latest().release()
    show(screen, bus)
    assert reader.latest(0.05) is None


def test_max_age(screen, bus):
    fresh, any_age = bus.frames(max_age_ms=40), bus.frames()
    show(screen, bus)
    time.sleep(0.08)
    assert fresh.latest(0.02) is None, "capture has not looked for too long"
    any_age.latest().release()

    screen._last_grab_unchanged = False     # it looked, and did not see: protected content, say
    assert not bus._pump() and fresh.latest() is None
    screen._last_grab_unchanged = True
    got = []
    thread = threading.Thread(target=lambda: got.append(fresh.latest(5)))
    thread.start()
    time.sleep(0.02)
    assert not bus._pump()                  # nothing new, so the screen still shows it
    thread.join(1)
    assert got and got[0].sequence == 1
    got[0].release()


def test_slots_limit_the_readers(screen):
    with SharedFrameBus(screen, slots=4) as bus:
        first = bus.tensors((16, 8))
        bus.frames(max_in_use=2)
        with pytest.raises(ValueError, match="slots=4 leaves no room.*3 are reserved"):
            bus.frames()
        first.close()
        bus.frames()


@pytest.mark.parametrize("options", [
    dict(max_in_use=0), dict(max_in_use=True), dict(max_in_use=1.5), dict(max_rate=0), dict(max_rate=-1),
    dict(max_rate=float("nan")), dict(max_rate=float("inf")), dict(max_rate="5"), dict(max_age_ms=0), dict(max_age_ms=True)])
def test_bad_limits_are_refused(bus, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        bus.frames(**options)


def test_a_refused_reader_takes_no_slot(bus):
    with pytest.raises(ValueError):
        bus.tensors((16, 8), regions=[])
    with pytest.raises((TypeError, ValueError)):
        bus.tensors(("wide", 8))
    assert not bus._consumers


@pytest.mark.parametrize("slots", [1, 0, 2.5, True, "9"])
def test_bad_slots_are_refused(screen, slots):
    with pytest.raises(ValueError, match="slots"):
        SharedFrameBus(screen, slots=slots)


def test_a_closed_bus_takes_no_readers(bus):
    bus.close()
    with pytest.raises(RuntimeError, match="closed"):
        bus.tensors((16, 8))
    assert bus.closed and "closed" in repr(bus)


# --------------------------------------------------------------------------
# recovery
# --------------------------------------------------------------------------

def test_the_image_of_a_still_screen_is_asked_for(screen):
    """At the start, and after a loss whose first image nobody could take."""
    with SharedFrameBus(screen, slots=4) as bus:
        reader = bus.frames()
        ask = screen._show_the_still_screen
        screen._show_the_still_screen = lambda: (ask(), screen.show())
        bus._start()
        with reader.latest(5) as frame:
            assert frame.sequence == 1
        time.sleep(0.4)
        assert screen.asked == 1, "it has one now"
        bus._drop_ring()
        with reader.latest(5):
            assert screen.asked == 2


def test_an_older_native_build_is_named(screen, monkeypatch):
    monkeypatch.setattr(native, "extension_version", lambda: "0.7.0")
    with pytest.raises(RuntimeError, match=r"shared frame bus requires rapidshot-native >= 0\.8\.0.* is 0\.7\.0"):
        SharedFrameBus(screen)


LOSS = """
import sys
sys.path[:0] = sys.argv[1:]
import threading, time
from test_shared_frame_bus import PIXELS, Screen, SharedFrameBus, native, number

screen = Screen()
bus = SharedFrameBus(screen)
readers = [bus.tensors((16, 8), **PIXELS) for _ in range(2)]

def capture(count=1):
    for _ in range(count):
        screen.show()
        bus._pump()

for lost in range(1, 4):
    capture()
    tensors = [reader.latest() for reader in readers]
    assert [number(tensor) for tensor in tensors] == [screen.number] * 2
    fence = native.require().TestFence(screen.pointer)
    fence.lose_device()
    del fence
    capture(2)
    # Nobody has to be told: they let go by themselves, though their last tensors are still referenced.
    assert readers[0].latest() is None
    capture(2)
    assert readers[0].latest() is None and bus._rings == lost, "one reader still has the old device"
    assert readers[1].latest() is None
    capture()
    assert [number(reader.latest()) for reader in readers] == [screen.number] * 2
    assert [reader.rebuilds for reader in readers] == [lost] * 2 and bus._rings == lost + 1
print("recovered")
"""


def test_readers_of_tensors_get_over_a_lost_device(screen):
    """In a process of its own: the device is the whole process's."""
    here = Path(__file__).resolve().parent
    done = subprocess.run([sys.executable, "-c", LOSS, str(here.parent), str(here)],
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip().endswith("recovered"), done.stderr[-2000:]


CROSSED = """
import sys
sys.path[:0] = sys.argv[1:]
import rapidshot
from test_shared_frame_bus import Screen, SharedFrameBus, native

screen = Screen()
bus = SharedFrameBus(screen)
reader = bus.tensors((16, 8), dtype="uint8", layout="nhwc", sampling="nearest")
transfer = None
for lost in range(3):
    screen.show()
    assert bus._pump()
    tensor = reader.latest()
    assert reader.rebuilds == lost
    if transfer is not None:
        try:
            transfer.transfer()
        except RuntimeError as error:
            assert "make another TensorTransfer" in str(error)
        else:
            raise AssertionError("it belongs to a device that is gone")
    try:
        transfer = rapidshot.TensorTransfer(reader.converter)
    except RuntimeError as error:
        assert "only one adapter" in str(error), error
        print("skipped")
        break
    transfer.transfer()
    assert (transfer.read_back_destination() == screen.number).all()
    fence = native.require().TestFence(screen.pointer)
    fence.lose_device()
    del fence
    screen.show()
    assert not bus._pump() and reader.latest() is None
else:
    print("recovered")
"""


def test_a_transfer_to_another_adapter_does_not_keep_a_lost_device(screen):
    """Its owner cannot know that it has to go: the loop just waits for a tensor."""
    here = Path(__file__).resolve().parent
    done = subprocess.run([sys.executable, "-c", CROSSED, str(here.parent), str(here)],
                          capture_output=True, text=True, timeout=60)
    if done.stdout.strip().endswith("skipped"):
        pytest.skip("single-adapter machine; nothing to transfer to")
    assert done.stdout.strip().endswith("recovered"), done.stderr[-2000:]


# --------------------------------------------------------------------------
# on the real screen
# --------------------------------------------------------------------------

BACKENDS = ["dxgi", pytest.param("wgc", marks=pytest.mark.skipif(
    not wgc.is_available(), reason="Windows.Graphics.Capture is not available"))]


@pytest.fixture(params=BACKENDS)
def camera(motion, request):
    camera = rapidshot.create(output_color="BGRA", backend=request.param)
    yield camera
    camera.release()


def test_live_two_readers_at_their_own_pace(camera):
    with camera.share() as bus:
        fast, slow = bus.tensors((64, 64), **PIXELS), bus.tensors((320, 320), dtype="float16", fit="letterbox", max_rate=10)
        until, seen = time.monotonic() + 2, []
        other = threading.Thread(target=lambda: seen.extend(slow.frame.sequence for _ in slow))
        other.start()
        numbers = []
        while time.monotonic() < until:
            if fast.latest(0.5) is not None:
                numbers.append(fast.frame.sequence)
    other.join(5)
    assert not other.is_alive()
    assert len(numbers) > 30 and numbers == sorted(set(numbers))
    assert 10 <= len(seen) <= 22 and seen == sorted(set(seen))


def test_live_the_example(motion, capsys):
    path = Path(__file__).resolve().parent.parent / "examples" / "share_one_capture.py"
    spec = importlib.util.spec_from_file_location("share_one_capture", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    detector, archive = example.main(2.0)
    assert detector["frames_consumed"] > 10 * archive["frames_consumed"] > 10
    assert "archived 320x180" in capsys.readouterr().out


def test_live_a_shared_camera_is_only_for_the_bus(camera):
    calls = dict(grab=camera.grab, grab_frame=camera.grab_frame, start=camera.start, share=camera.share,
                 grab_tiles=camera.grab_tiles, grab_with_changes=camera.grab_with_changes)
    with camera.share() as bus:
        reader = bus.frames()
        for name, call in calls.items():
            for _ in range(5):          # whatever the bus is doing at the moment
                with pytest.raises(RuntimeError, match=rf"{name}\(\) called while the camera is shared"):
                    call()
        reader.latest(5).release()
    assert camera._shared_bus is None
    camera.start()
    try:
        assert camera.get_latest_frame() is not None
        with pytest.raises(RuntimeError, match="share.. called while continuous capture"):
            camera.share()
    finally:
        camera.stop()
    with camera.share() as again:
        again.frames().latest(5).release()


def test_live_an_unreleased_frame_is_named(camera):
    frame = None
    for _ in range(100):
        frame = frame or camera.grab_frame()
    with frame:
        with pytest.raises(RuntimeError, match="has not been released"):
            camera.share()
    assert camera.__dict__.get("_shared_bus") is None


def test_live_releasing_the_camera_ends_the_bus(camera):
    bus, count = camera.share(), []
    loop = threading.Thread(target=lambda: count.extend(1 for _ in bus.tensors((64, 64), **PIXELS)))
    loop.start()
    time.sleep(0.3)
    camera.release()
    loop.join(5)
    assert not loop.is_alive() and bus.closed and count
    with pytest.raises(RuntimeError, match="released camera"):
        camera.share()


def test_live_a_camera_is_freed_at_once_after_sharing(camera):
    """With no help from the cyclic collector: DXGI allows few duplications."""
    mine = rapidshot.capture.ScreenCapture.__new__(rapidshot.capture.ScreenCapture)
    with SharedFrameBus(Screen()) as bus:
        mine._shared_bus, bus._camera = bus, mine
        bus.close()
    del bus
    gone = weakref.ref(mine)
    gc.disable()
    try:
        del mine
        assert gone() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("backend", BACKENDS)
def test_live_a_screen_that_was_captured_before(backend):
    """What it shows now is delivered, though an earlier grab() had the last change."""
    camera = rapidshot.create(output_color="BGRA", backend=backend)
    try:
        for _ in range(3):
            camera.grab()
        for _ in range(3):
            with camera.share() as bus:
                frame = bus.frames().latest(10)
                assert frame is not None
                frame.release()
    finally:
        camera.release()


@pytest.mark.skipif(not wgc.is_available(), reason="Windows.Graphics.Capture is not available")
def test_live_a_window_that_moves_and_grows(tk_root):
    window = MarkedWindow(tk_root, bare=True)
    camera = None
    try:
        window.move(240, 160)
        camera = rapidshot.create(source=rapidshot.Window(window.handle), output_color="BGRA")
        with camera.share() as bus:
            reader = bus.tensors((300, 300), fit="letterbox", **PIXELS)
            for place in [(240, 160, 300, 200), (300, 220, 300, 200), (260, 180, 420, 260), (260, 180, 300, 200)]:
                window.move(*place)
                until, box = time.monotonic() + 10, None
                while time.monotonic() < until:
                    window.redraw()
                    tensor = reader.latest(0.2)
                    if tensor is None:
                        continue
                    image = tensor.numpy()[0]
                    rows, columns = np.nonzero((image[..., 0] > 200) & (image[..., 1] < 60) & (image[..., 2] > 200))
                    if len(rows):
                        box = tensor.to_screen([[columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]])[0]
                        if abs(box - window.mark).max() <= 2:
                            break
                else:
                    if box is None:
                        pytest.skip("the window was never captured")
                    raise AssertionError(f"{MARK} mapped to {box}, and it is at {window.mark}")
            assert bus._rings >= 3, "each size has a ring"
    finally:
        if camera is not None:
            camera.release()
        window.top.destroy()
        tk_root.update()


def test_live_a_window_that_closes_ends_the_loop_with_an_error(tk_root):
    if not wgc.is_available():
        pytest.skip("Windows.Graphics.Capture is not available")
    window = MarkedWindow(tk_root, bare=True)
    window.move(240, 160)
    camera = rapidshot.create(source=rapidshot.Window(window.handle), output_color="BGRA")
    try:
        with camera.share() as bus:
            reader = bus.tensors((64, 64), **PIXELS)
            window.redraw()
            if reader.latest(5) is None:
                pytest.skip("the window was never captured")
            window.top.destroy()
            tk_root.update()
            with pytest.raises(RuntimeError, match="stopped") as caught:
                while reader.latest(10) is not None:
                    pass
            assert "permanently failed" in str(caught.value.__cause__)
    finally:
        camera.release()
