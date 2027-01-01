"""Video of a shared capture: ``bus.encode()`` (rapidshot/frame_bus.py).

The first half has a stand-in for the hardware encoder, behind the real bus and the
real converter, so it runs on WARP. The second half encodes on a real GPU.
"""
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import encoder as encoder_module  # noqa: E402
from rapidshot import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or not hasattr(native.require(), "FrameRing"),
    reason="native extension not built, or without FrameRing")

from test_encoder import decode, real  # noqa: E402,F401
from test_frame_bus import Screen, SharedFrameBus, bus, screen, show  # noqa: E402,F401


class Encoding:
    """What the native encoder is asked for."""

    def __init__(self):
        self.asked, self.rates, self.quantisers, self.settings, self.open = [], [], [], [], 0
        self.errors = []
        outer = self

        class VideoEncoder:
            def __init__(self, texture, codec, **settings):
                outer.settings.append(settings)
                outer.open += 1
                self.first = True

            def encode(self, keyframe):
                if outer.errors:
                    raise outer.errors.pop(0)
                keyframe, self.first = keyframe or self.first, False
                outer.asked.append(keyframe)
                return b"packet", keyframe

            def set_bitrate(self, value):
                outer.rates.append(value)

            def set_quantiser(self, value):
                outer.quantisers.append(value)

            def close(self):
                outer.open -= 1

        self.native = SimpleNamespace(VideoEncoder=VideoEncoder, DeviceLost=native.require().DeviceLost,
                                      EncoderUnsupported=type("EncoderUnsupported", (RuntimeError,), {}),
                                      EncodeTimeout=type("EncodeTimeout", (RuntimeError,), {}))


@pytest.fixture
def encoding(monkeypatch):
    made = Encoding()
    monkeypatch.setattr(encoder_module, "_native_encoder", lambda: made.native)
    return made


def test_a_packet_for_each_frame(screen, bus, encoding):
    video = bus.encode(keyframe_interval=None)
    assert video.latest() is None
    for _ in range(5):
        show(screen, bus)
        assert video.latest().data == b"packet" and video.latest() is None
    assert encoding.asked == [True] + [False] * 4
    assert video.stats == {"frames_consumed": 5, "frames_skipped": 0, "frames_repeated": 0}


def test_a_keyframe_on_a_still_screen_is_the_last_picture_again(screen, bus, encoding):
    video = bus.encode(keyframe_interval=None)
    show(screen, bus)
    first = video.latest()
    video.request_keyframe()
    video.request_keyframe()
    again = video.latest()
    assert again.keyframe and again.timestamp == first.timestamp
    assert video.latest() is None, "two requests are one keyframe"
    assert encoding.asked == [True, True] and video.stats["frames_repeated"] == 1
    show(screen, bus)
    assert not video.latest().keyframe


def test_a_request_wakes_a_waiting_reader(screen, bus, encoding):
    video, got = bus.encode(keyframe_interval=None), []
    show(screen, bus)
    video.latest()
    thread = threading.Thread(target=lambda: got.append(video.latest(20)))
    thread.start()
    time.sleep(0.1)
    video.request_keyframe()
    thread.join(5)
    assert got and got[0].keyframe


def test_a_new_frame_is_the_keyframe_if_there_is_one(screen, bus, encoding):
    video = bus.encode(keyframe_interval=None)
    show(screen, bus)
    video.latest()
    video.request_keyframe()
    show(screen, bus)
    assert video.latest().keyframe and video.latest() is None
    assert video.stats["frames_repeated"] == 0


def test_nothing_from_before_a_loss_is_repeated(screen, bus, encoding):
    video = bus.encode(keyframe_interval=None)
    show(screen, bus)
    video.latest()
    screen._needs_reinit = True
    assert not bus._pump()
    video.request_keyframe()
    assert video.latest(0.05) is None, "what the screen shows now is not known"
    screen.recover()
    show(screen, bus)
    assert video.latest().keyframe and video.stats["frames_repeated"] == 0


def test_a_request_before_the_first_frame(screen, bus, encoding):
    video = bus.encode(keyframe_interval=None)
    video.request_keyframe()
    assert video.latest() is None
    show(screen, bus)
    assert video.latest().keyframe and video.latest() is None


def test_requests_keep_to_max_rate(screen, bus, encoding):
    video = bus.encode(keyframe_interval=None, max_rate=2)
    show(screen, bus)
    started = time.monotonic()      # the rate counts from here, and the first encode takes some of it
    video.latest()
    video.request_keyframe()
    assert video.latest(0.05) is None
    assert video.latest(5).keyframe and time.monotonic() - started > 0.45


@pytest.mark.parametrize("options, fps", [({}, 60), (dict(max_rate=30), 30), (dict(max_rate=30, fps=25), 25),
                                          (dict(max_rate=0.5), 1), (dict(max_rate=5000), 1000)])
def test_the_bitrate_is_spread_over_max_rate(screen, bus, encoding, options, fps):
    video = bus.encode("hevc", **options)
    show(screen, bus)
    video.latest()
    assert encoding.settings[0]["fps"] == fps


def test_the_bitrate_changes_while_running(screen, bus, encoding):
    video = bus.encode(bitrate=5_000_000)
    show(screen, bus)
    video.latest()
    video.bitrate = 1_000_000
    show(screen, bus)
    video.latest()
    assert encoding.rates == [1_000_000] and video.bitrate == video.encoder.bitrate == 1_000_000


def test_the_quantiser_changes_while_running(screen, bus, encoding):
    video = bus.encode(quantiser=35)
    show(screen, bus)
    video.latest()
    video.quantiser = 28
    show(screen, bus)
    video.latest()
    assert encoding.settings[0]["quantiser"] == 35 and encoding.quantisers == [28]
    assert video.quantiser == 28 and video.bitrate is None


def test_what_is_refused_takes_no_slot(bus, encoding):
    for options, error in ((dict(codec="vp9"), ValueError), (dict(bitrate=1), ValueError), (dict(max_rate=0), ValueError),
                           (dict(pixel_format="p010"), TypeError)):
        with pytest.raises(error):
            bus.encode(**options)
    assert not bus._consumers


@pytest.mark.parametrize("end", ["the bus", "the reader"])
def test_loops_end_and_the_encoder_is_freed(screen, encoding, end):
    with SharedFrameBus(screen) as bus:
        video, got = bus.encode(), []
        thread = threading.Thread(target=lambda: got.extend(video))
        thread.start()
        show(screen, bus)
        for _ in range(500):
            if got:
                break
            time.sleep(0.01)
        (bus if end == "the bus" else video).close()
        thread.join(5)
        assert not thread.is_alive() and len(got) == 1 and encoding.open == 0 and video.closed
    if end == "the reader":
        with pytest.raises(RuntimeError, match="closed"):
            video.latest()
        video.request_keyframe()        # too late, and no harm


def test_a_gpu_that_cannot_says_so(screen, bus, encoding):
    video = bus.encode()
    encoding.errors.append(encoding.native.EncoderUnsupported("on Some GPU"))
    show(screen, bus)
    with pytest.raises(rapidshot.EncoderUnavailable, match="on Some GPU"):
        next(video)


def test_an_encoder_that_lost_its_device_goes_on(screen, bus, encoding):
    video = bus.encode(keyframe_interval=None)
    show(screen, bus)
    video.latest()
    encoding.errors.append(encoding.native.DeviceLost("gone"))
    show(screen, bus)
    assert video.latest() is None
    show(screen, bus)
    assert video.latest().keyframe and video.encoder.restarts == 1


def test_a_picture_that_came_too_late_is_sent_again(screen, bus, encoding):
    """Or it would be missing for as long as the screen stands still."""
    video = bus.encode(keyframe_interval=None, timeout=0.5)
    show(screen, bus)
    video.latest()
    encoding.errors.append(encoding.native.EncodeTimeout())
    show(screen, bus)
    assert video.latest() is None
    late = video.encoder._last_timestamp
    assert video.latest().timestamp == late and video.stats["frames_repeated"] == 1
    assert video.latest() is None, "once is enough"

    encoding.errors.append(encoding.native.EncodeTimeout())
    show(screen, bus)
    assert video.latest() is None
    show(screen, bus)
    assert video.latest().timestamp > late and video.stats["frames_repeated"] == 1, "a newer one is better"
    assert video.latest() is None


def test_any_other_failure_is_raised(screen, bus, encoding):
    video = bus.encode()
    encoding.errors.append(RuntimeError("something else"))
    show(screen, bus)
    with pytest.raises(RuntimeError, match="something else"):
        next(video)


# --------------------------------------------------------------------------
# on an Intel or NVIDIA GPU
# --------------------------------------------------------------------------

def grays(codec, packets):
    return [int(f.to_ndarray(format="gray").mean()) for f in decode(codec, packets)]


@pytest.fixture
def codec(real):  # noqa: F811
    """One that this GPU encodes, or a skip."""
    return real().codec


def test_two_videos_and_a_tensor_of_one_capture(screen, codec):
    with SharedFrameBus(screen) as bus:
        videos = [bus.encode(codec, keyframe_interval=None), bus.encode(codec, size=(192, 160), max_rate=1000)]
        detector = bus.tensors((16, 8), dtype="uint8", layout="nhwc")
        packets = [[], []]
        for number in range(10, 210, 10):
            screen.show(number=number)
            assert bus._pump()
            for video, got in zip(videos, packets):
                got.append(video.latest(1))
            assert int(detector.latest().numpy()[0, 0, 0, 0]) == number
        for got in packets:
            seen = grays(codec, got)
            assert len(seen) == 20 and all(b > a for a, b in zip(seen, seen[1:])), seen
        assert videos[1].encoder.size == (192, 160)


def test_somebody_joins_a_still_screen(screen, codec):
    """Whoever joins has nothing but that one keyframe."""
    with SharedFrameBus(screen) as bus:
        video = bus.encode(codec, keyframe_interval=None)
        for number in (40, 90, 200):
            screen.show(number=number)
            assert bus._pump()
            video.latest()
        assert not bus._pump()
        video.request_keyframe()
        joined = [video.latest()]
        assert joined[0].keyframe
        for number in (100, 60):
            screen.show(number=number)
            assert bus._pump()
            joined.append(video.latest())
        still, second, third = grays(codec, joined)
        assert still > second > third and abs(still - (16 + 200 * 219 / 255)) < 20


def test_the_screen_changes_size(screen, codec):
    with SharedFrameBus(screen) as bus:
        video = bus.encode(codec, keyframe_interval=None)
        show(screen, bus)
        assert video.latest().keyframe and video.encoder.size == (256, 128)
        screen._needs_reinit = True
        bus._pump()
        screen.recover(320, 200)
        show(screen, bus)
        assert video.latest().keyframe and video.encoder.size == (320, 200) and video.encoder.restarts == 1


LOSS = """
import sys
sys.path[:0] = sys.argv[2:]
from test_bus_encode import Screen, SharedFrameBus, native

screen = Screen()
bus = SharedFrameBus(screen)
video, tensors = bus.encode(sys.argv[1], keyframe_interval=None), bus.tensors((16, 8))

def capture(count=1):
    for _ in range(count):
        screen.show()
        bus._pump()

for lost in range(1, 4):
    capture()
    assert video.latest().keyframe and tensors.latest() is not None
    capture()
    assert not video.latest().keyframe
    fence = native.require().TestFence(screen.pointer)
    fence.lose_device()
    del fence
    capture(2)
    assert video.latest() is None and tensors.latest() is None
    capture()
    assert video.encoder.restarts == lost - 1
video.request_keyframe()
packet = video.latest()
assert packet.keyframe and video.encoder.restarts == 3, video
print("recovered")
"""


def test_a_real_loss_of_the_gpu_device(codec):
    """In a process of its own: the device is the whole process's."""
    here = Path(__file__).resolve().parent
    done = subprocess.run([sys.executable, "-c", LOSS, codec, str(here.parent), str(here)],
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip().endswith("recovered"), done.stderr[-2000:]


def test_live_a_model_and_a_video_from_one_camera(motion, codec):
    camera = rapidshot.create()
    try:
        with camera.share() as bus:
            video, tensors, packets, count = bus.encode(codec), bus.tensors((64, 64)), [], []

            def detect():
                for _ in tensors:
                    count.append(1)
            thread = threading.Thread(target=detect)
            thread.start()
            for packet in video:
                packets.append(packet)
                if len(packets) == 30:
                    break
        thread.join(5)
        assert not thread.is_alive() and len(count) > 5
        assert len(decode(codec, packets)) == 30 and packets[0].keyframe
        times = [packet.timestamp for packet in packets]
        assert times == sorted(times)
    finally:
        camera.release()
