"""rapidshot.Encoder.

The first half replaces the native classes, and runs anywhere. The second
encodes drawn pictures on a real Intel or NVIDIA GPU and decodes them again with PyAV: each
picture holds its own number, so a stale, repeated or skipped one shows.
"""
import ctypes
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import encoder as encoder_module  # noqa: E402
from rapidshot import native  # noqa: E402
from rapidshot.frame import Frame, _qpc_freq  # noqa: E402
from rapidshot.frame_bus import _texture_at  # noqa: E402
from rapidshot.util.errors import RapidShotDeviceError  # noqa: E402

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# without a GPU
# --------------------------------------------------------------------------

class DeviceLost(RuntimeError):
    pass


class EncoderUnsupported(RuntimeError):
    pass


class FakeNative:
    """The native encoder and the converter in front of it, as Encoder sees them."""

    def __init__(self, monkeypatch):
        self.encoders, self.converters = [], []
        self.fail_encode, self.fail_process, self.fail_open = [], [], []
        fake = self

        class VideoEncoder:
            def __init__(self, texture, codec, **settings):
                if fake.fail_open:
                    raise fake.fail_open.pop(0)
                self.codec, self.settings = codec, settings
                self.asked, self.rates, self.closed = [], [], False
                fake.encoders.append(self)

            def encode(self, keyframe):
                assert not self.closed
                if fake.fail_encode:
                    raise fake.fail_encode.pop(0)
                self.asked.append(keyframe)
                return b"packet", keyframe or len(self.asked) == 1

            def set_bitrate(self, value):
                self.rates.append(value)
                return False

            def close(self):
                self.closed = True

        class Converter:
            output_texture_address, matrix, full_range = 7, "bt709", False

            def __init__(self, frame, size, **options):
                self.out_width, self.out_height = size
                self.options, self.closed = options, False
                fake.converters.append(self)

            def process(self, frame):
                assert not self.closed
                if fake.fail_process:
                    raise fake.fail_process.pop(0)

            def _let_go_of_lost_device(self):
                self.closed = True

        self.VideoEncoder = VideoEncoder
        self.DeviceLost, self.EncoderUnsupported = DeviceLost, EncoderUnsupported
        monkeypatch.setattr(encoder_module.native, "require", lambda: self)
        monkeypatch.setattr(encoder_module._converter, "GpuConverter", Converter)


class Picture:
    def __init__(self, timestamp=0.0, size=(640, 480), source_id=1):
        (self.width, self.height), self.timestamp, self.source_id = size, timestamp, source_id
        self.released = False

    def release(self):
        self.released = True


@pytest.fixture
def fake(monkeypatch):
    return FakeNative(monkeypatch)


def keyframes(encoder, times):
    return [t for t in times if encoder.encode(Picture(t)).keyframe]


def test_keyframes_come_by_the_time_of_the_pictures(fake):
    encoder = rapidshot.Encoder(keyframe_interval=2)
    assert keyframes(encoder, [10, 11, 11.9, 12, 13, 13.9, 14.5, 16, 16.5]) == [10, 12, 14.5, 16.5]


def test_no_interval_leaves_only_the_first_and_the_requested(fake):
    encoder = rapidshot.Encoder(keyframe_interval=None)
    assert keyframes(encoder, [0, 1, 1000]) == [0]
    encoder.request_keyframe()
    encoder.request_keyframe()
    assert keyframes(encoder, [1001, 1002]) == [1001], "two requests are one keyframe"
    assert fake.encoders[0].asked == [False, False, False, True, False]


def test_a_requested_keyframe_starts_the_interval_again(fake):
    encoder = rapidshot.Encoder(keyframe_interval=2)
    encoder.encode(Picture(0))
    encoder.encode(Picture(1))
    encoder.request_keyframe()
    assert keyframes(encoder, [1.5, 2.5, 3.5]) == [1.5, 3.5]


def test_a_request_survives_a_frame_that_failed(fake):
    encoder = rapidshot.Encoder(keyframe_interval=None)
    encoder.encode(Picture(0))
    encoder.request_keyframe()
    fake.fail_encode.append(RuntimeError("once"))
    with pytest.raises(RuntimeError, match="once"):
        encoder.encode(Picture(1))
    assert encoder.encode(Picture(2)).keyframe
    assert encoder.restarts == 0


def test_a_new_bitrate_is_applied_once_before_the_next_frame(fake):
    encoder = rapidshot.Encoder(bitrate=5e6)
    encoder.encode(Picture())
    assert fake.encoders[0].settings["bitrate"] == 5_000_000 and fake.encoders[0].rates == []
    encoder.bitrate = 3_000_000
    encoder.bitrate = 2_000_000
    encoder.encode(Picture())
    encoder.encode(Picture())
    assert fake.encoders[0].rates == [2_000_000] and encoder.bitrate == 2_000_000


def test_a_new_size_begins_a_new_stream(fake):
    encoder = rapidshot.Encoder()
    encoder.encode(Picture(0))
    encoder.encode(Picture(0.1))
    assert encoder.encode(Picture(0.2, size=(801, 601))).keyframe
    assert encoder.size == (800, 600) and encoder.restarts == 1
    assert fake.encoders[0].closed and fake.converters[0].closed
    assert fake.converters[1].options["crop"] == (0, 0, 800, 600), "cut, not resized by one pixel"


def test_a_fixed_size_goes_on_through_a_new_size(fake):
    encoder = rapidshot.Encoder(size=(320, 240), fit="letterbox")
    assert encoder.size == (320, 240)
    encoder.encode(Picture(0))
    encoder.encode(Picture(0.1, size=(801, 601)))
    assert len(fake.encoders) == 1 and encoder.restarts == 0
    assert "crop" not in fake.converters[0].options
    assert fake.converters[0].options["fit"] == "letterbox"


def test_the_size_is_that_of_the_crop(fake):
    encoder = rapidshot.Encoder(crop=(10, 20, 111, 221))
    encoder.encode(Picture())
    assert encoder.size == (100, 200) and fake.converters[0].options["crop"] == (10, 20, 110, 220)


def test_an_hdr_desktop_is_tone_mapped_unless_told_otherwise(fake):
    rapidshot.Encoder().encode(Picture())
    rapidshot.Encoder(tone_map="none").encode(Picture())
    assert [c.options["tone_map"] for c in fake.converters] == ["auto", "none"]


@pytest.mark.parametrize("where", ["fail_encode", "fail_process", "fail_open"])
def test_a_lost_device_is_said_once_and_the_next_frame_starts_again(fake, where):
    encoder = rapidshot.Encoder(keyframe_interval=None)
    if where != "fail_open":
        encoder.encode(Picture(0))
    getattr(fake, where).append(DeviceLost("gone"))
    with pytest.raises(RapidShotDeviceError, match="gone"):
        encoder.encode(Picture(1))
    assert all(made.closed for made in fake.encoders), "while one is held Windows makes no new device"
    assert encoder.encode(Picture(2, source_id=2)).keyframe


def test_a_frame_of_another_capture_starts_again_only_if_it_must(fake):
    encoder = rapidshot.Encoder()
    encoder.encode(Picture(0, source_id=1))
    encoder.encode(Picture(0.1, source_id=2))
    assert encoder.restarts == 0, "the same GPU: nothing to do"
    fake.fail_process.append(RuntimeError("another GPU"))
    assert encoder.encode(Picture(0.2, source_id=3)).keyframe and encoder.restarts == 1
    fake.fail_process.append(RuntimeError("a real fault"))
    with pytest.raises(RuntimeError, match="a real fault"):
        encoder.encode(Picture(0.3, source_id=3))
    assert encoder.restarts == 1, "a fault must not hide behind a new encoder for each frame"


def test_a_gpu_that_cannot_is_named(fake):
    fake.fail_open.append(EncoderUnsupported("the picture is on Some GPU"))
    with pytest.raises(rapidshot.EncoderUnavailable, match="on Some GPU.*PyAV"):
        rapidshot.Encoder().encode(Picture())


def test_a_frame_is_given_back_before_it_is_encoded_if_asked(fake):
    encoder, frame, seen = rapidshot.Encoder(), Picture(), []
    encoder.encode(frame)
    assert not frame.released
    encode = fake.encoders[0].encode
    fake.encoders[0].encode = lambda keyframe: seen.append(frame.released) or encode(keyframe)
    encoder.encode(frame, release=True)
    assert seen == [True], "capture goes on meanwhile"


@pytest.mark.parametrize("where", ["fail_open", "fail_process", "fail_encode", "closed"])
def test_a_frame_to_be_given_back_is_whatever_happens(fake, where):
    encoder, frame = rapidshot.Encoder(), Picture()
    if where == "closed":
        encoder.close()
    else:
        encoder.encode(Picture()) if where != "fail_open" else None
        getattr(fake, where).append(RuntimeError("no"))
    with pytest.raises(RuntimeError):
        encoder.encode(frame, release=True)
    assert frame.released


def test_closed_is_closed(fake):
    with rapidshot.Encoder() as encoder:
        encoder.encode(Picture())
    encoder.close()
    assert encoder.closed and fake.encoders[0].closed and "closed" in repr(encoder)
    with pytest.raises(RuntimeError, match="closed"):
        encoder.encode(Picture())
    with rapidshot.Encoder() as unused:
        assert unused.size is None


@pytest.mark.parametrize("arguments, error, says", [
    (dict(codec="av1"), ValueError, "codec"),
    (dict(bitrate=0), ValueError, "bitrate"),
    (dict(bitrate=True), ValueError, "bitrate"),
    (dict(bitrate=float("nan")), ValueError, "bitrate"),
    (dict(bitrate="8M"), ValueError, "bitrate"),
    (dict(fps=0), ValueError, "fps"),
    (dict(fps=float("inf")), ValueError, "fps"),
    (dict(keyframe_interval=0), ValueError, "keyframe_interval"),
    (dict(size=(641, 480)), ValueError, "even"),
    (dict(size=(0, 480)), ValueError, "even"),
    (dict(pixel_format="p010"), TypeError, "pixel_format"),
    (dict(output="buffer"), TypeError, "output"),
])
def test_what_cannot_be_is_refused_at_once(fake, arguments, error, says):
    with pytest.raises(error, match=says):
        rapidshot.Encoder(**arguments)


def test_a_bad_bitrate_leaves_the_old_one(fake):
    encoder = rapidshot.Encoder(bitrate=4_000_000)
    with pytest.raises(ValueError):
        encoder.bitrate = -1
    assert encoder.bitrate == 4_000_000


def test_an_older_native_build_is_named(monkeypatch):
    monkeypatch.setattr(encoder_module.native, "require", lambda: object())
    monkeypatch.setattr(encoder_module.native, "extension_version", lambda: "0.8.0")
    with pytest.raises(RuntimeError, match=r"requires rapidshot-native >= 0\.9\.0.*0\.8\.0"):
        rapidshot.Encoder()


# --------------------------------------------------------------------------
# on an Intel or NVIDIA GPU
# --------------------------------------------------------------------------

BLOCK = 32      # pixels; large enough to survive any quality


class Drawn:
    """Pictures with their number in them, as frames."""

    def __init__(self, width=640, height=360, source_id=1):
        self.size, self.source_id = (width, height), source_id
        y, x = np.mgrid[:height, :width]
        self.background = np.zeros((height, width, 4), np.uint8)
        self.background[..., 0], self.background[..., 1] = x % 256, y % 256
        self.background[..., 2], self.background[..., 3] = 90, 255
        self.texture = native.require().TestTexture(
            width, height, self.pixels(0).tobytes(), shared=True, keyed_mutex=False, unkeyed=True)

    def pixels(self, number):
        picture = self.background.copy()
        for bit in range(8):
            picture[:BLOCK, bit * BLOCK:(bit + 1) * BLOCK, :3] = 255 * (number >> bit & 1)
        return picture

    def frame(self, number, timestamp=None):
        self.texture.update(self.pixels(number).tobytes())
        timestamp = number / 60 if timestamp is None else timestamp
        return Frame(texture=_texture_at(self.texture.pointer), on_release=lambda: None,
                     region=(0, 0, *self.size), present_time_qpc=int(timestamp * _qpc_freq()),
                     sequence=number, source_id=self.source_id)


def number_in(luma):
    middle = BLOCK // 2
    return sum((luma[middle, bit * BLOCK + middle] > 128) << bit for bit in range(8))


def decode(codec, packets):
    av = pytest.importorskip("av", reason="decoding needs PyAV")
    decoder, frames = av.CodecContext.create(codec, "r"), []
    for packet in packets:
        frames += decoder.decode(av.Packet(packet.data))
    return frames + decoder.decode(None)


def encode(encoder, drawn, numbers, release=False):
    packets = []
    for number in numbers:
        with drawn.frame(number) as frame:
            packets.append(encoder.encode(frame, release=release))
    return packets


@pytest.fixture(params=["h264", "hevc"])
def real(request):
    """A function that makes encoders of one codec, or a skip."""
    if not native.is_available() or not hasattr(native.require(), "VideoEncoder"):
        pytest.skip("native extension not built, or without VideoEncoder")
    made = []

    def make(**options):
        encoder = rapidshot.Encoder(request.param, **options)
        made.append(encoder)
        return encoder

    try:
        encode(make(), Drawn(), [0])
    except rapidshot.EncoderUnavailable as why:
        pytest.skip(str(why))
    except RuntimeError as why:
        if "NV12" in str(why):
            pytest.skip(str(why))
        raise
    yield make
    for encoder in made:
        encoder.close()


def numbers_in(frames):
    return [number_in(frame.to_ndarray(format="gray")) for frame in frames]


def test_every_picture_comes_out_once_in_order(real):
    encoder = real()
    packets = encode(encoder, Drawn(), range(100))
    assert numbers_in(decode(encoder.codec, packets)) == list(range(100))
    assert [i for i, p in enumerate(packets) if p.keyframe] == [0]
    assert [p.timestamp for p in packets] == pytest.approx([i / 60 for i in range(100)], abs=1e-6)
    assert encoder.packets == 100


@pytest.mark.parametrize("size", [(640, 360), (1366, 768), (1920, 1080), (642, 362)])
def test_the_picture_is_right_to_its_edges(real, size):
    """Encoders work in blocks of 16; what is beyond the picture must not show."""
    encoder, drawn = real(bitrate=40_000_000), Drawn(*size)
    frames = decode(encoder.codec, encode(encoder, drawn, [3] * 12))
    with drawn.frame(3) as frame:
        expected = rapidshot.GpuConverter(frame, size, pixel_format="nv12").process(frame).numpy()
    got = frames[-1].to_ndarray(format="nv12").reshape(expected.shape).astype(float)
    assert (frames[-1].width, frames[-1].height) == size
    height = size[1]
    for name, part in (("luma", slice(0, height)), ("last rows", slice(height - 8, height)),
                       ("chroma", slice(height, None))):
        error = np.abs(got[part] - expected[part]).mean()
        assert error < 3, f"{name}: {error:.1f} levels off"


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_a_rotated_display_is_upright(real, angle):
    encoder, drawn = real(bitrate=30_000_000), Drawn()
    width, height = drawn.size if angle == 180 else drawn.size[::-1]

    def frame():
        made = drawn.frame(5)
        return Frame(texture=made.d3d11_texture, on_release=lambda: None, region=(0, 0, width, height),
                     rotation_angle=angle, source_id=1)

    packets = []
    for _ in range(6):
        with frame() as turned:
            packets.append(encoder.encode(turned))
    with frame() as turned:
        expected = rapidshot.GpuConverter(turned, (width, height), pixel_format="nv12").process(turned).numpy()
    picture = decode(encoder.codec, packets)[-1]
    assert (picture.width, picture.height) == (width, height)
    got = picture.to_ndarray(format="nv12").astype(float)
    assert np.abs(got - expected.reshape(got.shape)).mean() < 2


def test_a_decoder_can_start_at_a_requested_keyframe(real):
    encoder, drawn = real(keyframe_interval=None), Drawn()
    encode(encoder, drawn, range(10))
    encoder.request_keyframe()
    packets = encode(encoder, drawn, range(10, 30))
    assert packets[0].keyframe and not any(p.keyframe for p in packets[1:])
    assert numbers_in(decode(encoder.codec, packets)) == list(range(10, 30))


def test_a_frame_given_back_early_may_be_drawn_over(real):
    """Its texture is the next picture's as soon as it is released."""
    encoder, drawn, packets = real(), Drawn(), []
    wrong = drawn.pixels(170).tobytes()
    for number in range(60):
        frame = drawn.frame(number)
        frame._on_release = lambda: drawn.texture.update(wrong)
        packets.append(encoder.encode(frame, release=True))
    assert numbers_in(decode(encoder.codec, packets)) == list(range(60))


def test_the_colours_are_labelled(real):
    for matrix, full_range, code in (("bt709", False, 1), ("bt601", True, 6)):
        encoder = real(matrix=matrix, full_range=full_range)
        frame = decode(encoder.codec, encode(encoder, Drawn(), range(3)))[0]
        assert int(frame.colorspace) == code and int(frame.color_range) == (2 if full_range else 1)


def noisy(drawn, count, seed=0):
    rng = np.random.default_rng(seed)
    width, height = drawn.size
    pictures = [rng.integers(60, 200, (height // 4, width // 4, 4), np.uint8).repeat(4, 0).repeat(4, 1).tobytes()
                for _ in range(4)]
    for i in range(count):
        frame = drawn.frame(i)
        drawn.texture.update(pictures[i % 4])
        yield frame


def test_a_new_bitrate_takes_effect_without_a_keyframe(real):
    encoder, drawn = real(bitrate=30_000_000, keyframe_interval=None), Drawn(1280, 720)

    def rate(count):
        packets = [encoder.encode(frame) for frame in noisy(drawn, count)]
        assert not any(p.keyframe for p in packets[1:])
        settled = packets[count // 2:]
        return sum(len(p.data) for p in settled) * 8 * 60 / len(settled), packets[0].keyframe

    before, _ = rate(60)
    encoder.bitrate = 15_000_000
    after, keyframe = rate(60)
    assert not keyframe
    assert before > after * 1.5 and after < 15_000_000 * 1.2


@pytest.mark.parametrize("before, after, keyframe", [
    (70, 60, False), (60, 70, False), (200, 150, False), (66, 65, False),     # over 16 bits of kbit/s
    (10, 60, None), (1, 60, None), (60, 1, False), (0.1, 700, None)])         # may take a keyframe
def test_any_bitrate_can_follow_any_other(real, before, after, keyframe):
    encoder, drawn = real(bitrate=int(before * 1e6), keyframe_interval=None), Drawn(1280, 720)
    packets = [encoder.encode(drawn.frame(i)) for i in range(3)]
    encoder.bitrate = int(after * 1e6)
    packets += [encoder.encode(drawn.frame(i)) for i in range(3, 6)]
    assert [p.keyframe for p in packets[1:3] + packets[4:]] == [False] * 4
    if keyframe is not None:
        assert packets[3].keyframe == keyframe
    assert numbers_in(decode(encoder.codec, packets)) == list(range(6))


def test_a_high_frame_rate_keeps_to_the_bitrate(real):
    """Intel's H.264 encoder refuses more than 172 frames a second. Told 172 and
    nothing else, it makes 416 Mbit/s here where 150 were asked for."""
    encoder, drawn = real(bitrate=200_000_000, fps=480, keyframe_interval=None), Drawn(1280, 720)

    def rate():
        settled = [encoder.encode(frame) for frame in noisy(drawn, 80)][40:]
        return sum(len(p.data) for p in settled) * 8 * 480 / len(settled)

    assert 200_000_000 * 0.5 < rate() < 200_000_000 * 1.3
    encoder.bitrate = 150_000_000
    assert 150_000_000 * 0.5 < rate() < 150_000_000 * 1.3


def test_a_quiet_screen_is_not_padded_to_the_bitrate(real):
    """Constant bitrate would send 41,666 bytes a frame here, nearly all zeros."""
    encoder = real(bitrate=20_000_000)
    packets = encode(encoder, Drawn(), [i % 2 for i in range(60)])
    assert np.median([len(p.data) for p in packets[20:]]) < 4000


def test_a_window_that_changes_size(real):
    encoder = real()
    first = encode(encoder, Drawn(640, 360), range(5))
    second = encode(encoder, Drawn(801, 451), range(5, 10))
    assert second[0].keyframe and encoder.restarts == 1
    frames = decode(encoder.codec, first + second)
    assert numbers_in(frames) == list(range(10)), "one decoder reads both streams"
    assert (frames[-1].width, frames[-1].height) == (800, 450)


def test_two_encoders_at_once(real):
    encoders, results = [real(), real()], {}

    def work(index):
        drawn = Drawn()
        results[index] = encode(encoders[index], drawn, range(index, 60 + index))
        del drawn

    threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    for index, encoder in enumerate(encoders):
        assert numbers_in(decode(encoder.codec, results[index])) == list(range(index, 60 + index))


def test_closing_from_another_thread_while_it_encodes(real):
    encoder, drawn = real(), Drawn()
    encode(encoder, drawn, [0])     # which opens it
    timer = threading.Timer(0.2, encoder.close)
    timer.start()
    with pytest.raises(RuntimeError, match="closed"):
        for number in range(100_000):
            encode(encoder, drawn, [number % 256])
    timer.join()
    assert encoder.packets > 5


def test_other_threads_run_while_it_encodes(real):
    """The GPU is waited for without the interpreter's lock."""
    encoder, drawn = real(), Drawn(1920, 1080)
    count, stop = [0], threading.Event()

    def spin():
        while not stop.is_set():
            count[0] += 1

    encode(encoder, drawn, [0])
    with drawn.frame(1) as frame:
        thread = threading.Thread(target=spin, daemon=True)
        thread.start()
        time.sleep(0.05)
        start, began = count[0], time.perf_counter()
        time.sleep(0.2)
        alone = (count[0] - start) / (time.perf_counter() - began)
        start, began = count[0], time.perf_counter()
        for _ in range(60):
            encoder.encode(frame)
        beside = (count[0] - start) / (time.perf_counter() - began)
        stop.set()
        thread.join()
    assert beside > 0.4 * alone


def test_sizes_it_cannot_do_are_refused(real):
    """Too small ones first: oneVPL takes them, and never finishes the frame."""
    with pytest.raises(rapidshot.EncoderUnavailable, match="2x2 is too small") as refused:
        encode(real(size=(2, 2)), Drawn(), [0])
    width, height = (int(side) + int(side) % 2 for side in
                     re.search(r"too small.*? (\d+)x(\d+)", str(refused.value)).groups())
    for size in ((width - 2, height), (width, height - 2)):
        with pytest.raises(rapidshot.EncoderUnavailable, match=f"{size[0]}x{size[1]} is too small"):
            encode(real(size=size), Drawn(), [0])
    try:
        packet = encode(real(size=(width, height)), Drawn(), [0])[0]
    except rapidshot.EncoderUnavailable:
        # A GPU's own minimum can be higher: a Core Ultra 5 235 refuses H.264 below 64x64.
        packet = encode(real(size=(2 * width, 2 * height)), Drawn(), [0])[0]
    assert packet.keyframe
    with pytest.raises((rapidshot.EncoderUnavailable, RapidShotDeviceError)):
        encode(real(size=(16384, 16384)), Drawn(), [0])


def test_frames_of_a_shared_capture(real):
    from test_frame_bus import Screen
    from rapidshot import SharedFrameBus

    screen, encoder = Screen(256, 128), real()
    with SharedFrameBus(screen) as bus:
        reader, packets = bus.frames(), []
        for _ in range(20):
            screen.show(number=screen.number + 10)
            assert bus._pump()
            with reader.latest() as frame:
                packets.append(encoder.encode(frame))
        seen = [int(f.to_ndarray(format="gray").mean()) for f in decode(encoder.codec, packets)]
    assert len(seen) == 20 and all(b > a for a, b in zip(seen, seen[1:])), seen


LOSS = """
import sys
sys.path[:0] = sys.argv[2:]
from test_encoder import Drawn, RapidShotDeviceError, encode, native, rapidshot

encoder = rapidshot.Encoder(sys.argv[1], keyframe_interval=None)
for lost in range(1, 4):
    drawn = Drawn(source_id=lost)
    packets = encode(encoder, drawn, range(5))
    assert [p.keyframe for p in packets] == [True] + [False] * 4 and encoder.restarts == lost - 1
    fence = native.require().TestFence(drawn.texture.pointer)
    fence.lose_device()
    del fence
    try:
        encode(encoder, drawn, [5])
    except RapidShotDeviceError:
        continue
    raise AssertionError("it encoded on a device that is gone")
assert encode(encoder, Drawn(source_id=9), [1])[0].keyframe
print("recovered")
"""


def test_it_gets_over_a_lost_device(real):
    """In a process of its own: the device is the whole process's."""
    done = subprocess.run([sys.executable, "-c", LOSS, real().codec, str(HERE.parent), str(HERE)],
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip().endswith("recovered"), done.stderr[-2000:]


def test_opening_and_closing_leaves_no_handles_behind(real):
    """NVIDIA's driver leaves two for each D3D11 device that had an encoder on it."""
    count = ctypes.c_ulong()

    def handles():
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        assert kernel32.GetProcessHandleCount(ctypes.c_void_p(kernel32.GetCurrentProcess()), ctypes.byref(count))
        return count.value

    def cycle(times):
        for _ in range(times):
            with real() as encoder:
                encode(encoder, drawn, [0])

    drawn = Drawn()
    cycle(5)
    before = handles()
    cycle(20)
    assert handles() - before < 20
