"""rapidshot.Encoder.

The first half replaces the native classes, and runs anywhere. The second
encodes drawn pictures on a real Intel or NVIDIA GPU and decodes them again with PyAV: each
picture holds its own number, so a stale, repeated or skipped one shows.
"""
import ctypes
import os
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


class EncodeTimeout(RuntimeError):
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
                self.asked, self.rates, self.quantisers, self.closed = [], [], [], False
                fake.encoders.append(self)

            def encode(self, keyframe):
                assert not self.closed
                if fake.fail_encode:
                    raise fake.fail_encode.pop(0)
                self.asked.append(keyframe)
                return b"packet", keyframe or len(self.asked) == 1

            chosen = ("good", "Some GPU", [("bitrate", "8000000")], [("best", "too old")])

            def set_bitrate(self, value):
                self.rates.append(value)
                return False

            def set_quantiser(self, value):
                self.quantisers.append(value)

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
        self.EncodeTimeout = EncodeTimeout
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
    monkeypatch.delenv("RAPIDSHOT_ENCODER", raising=False)      # for the real ones, further down
    monkeypatch.delenv("RAPIDSHOT_CONVERTER", raising=False)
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


class VideoProcessor:
    output_texture_address = 9

    def __init__(self, texture, width, height):
        self.size, self.asked = (width, height), []

    def process(self, texture, **where):
        self.asked.append(where)


@pytest.fixture
def without_d3d12(fake, monkeypatch):
    def refuse(*args, **options):
        raise RuntimeError("no Direct3D 12 here")

    monkeypatch.setattr(encoder_module._converter, "GpuConverter", refuse)
    monkeypatch.setattr(encoder_module.native, "_texture_address", lambda frame: 7)
    fake.VideoProcessor = VideoProcessor
    return fake


def test_without_direct3d_12_the_video_processor_converts(without_d3d12, caplog):
    encoder = rapidshot.Encoder(crop=(10, 20, 110, 220))
    with caplog.at_level("WARNING"):
        assert encoder.encode(Picture(0)).keyframe
        assert not encoder.encode(Picture(0.1)).keyframe
    assert encoder._converter._impl.asked == [dict(crop=(10, 20, 100, 200), rotation=0)] * 2
    assert encoder.size == (100, 200)
    assert encoder.chosen.refused == {"Direct3D 12": "no Direct3D 12 here", "best": "too old"}
    assert len([r for r in caplog.records if "Direct3D 12" in r.message]) == 1, "said once"


@pytest.mark.parametrize("option", [dict(fit="letterbox"), dict(matrix="bt601"), dict(full_range=True),
                                    dict(tone_map="clip"), dict(sampling="nearest")])
def test_what_the_video_processor_cannot_do_is_refused(without_d3d12, option):
    with pytest.raises(rapidshot.EncoderUnavailable, match=r"no Direct3D 12 here.*needs Direct3D 12"):
        rapidshot.Encoder(**option).encode(Picture())


@pytest.mark.parametrize("converter", ["", "d3d11"])
def test_a_driver_that_converts_neither_way_is_unavailable(without_d3d12, monkeypatch, converter):
    def refuse(*args):
        raise RuntimeError("no video interface")

    without_d3d12.VideoProcessor = refuse
    monkeypatch.setenv("RAPIDSHOT_CONVERTER", converter)
    with pytest.raises(rapidshot.EncoderUnavailable, match="no video interface"):
        rapidshot.Encoder().encode(Picture())


def test_an_older_native_build_gives_the_first_reason(without_d3d12):
    del without_d3d12.VideoProcessor
    with pytest.raises(RuntimeError, match="^no Direct3D 12 here$"):
        rapidshot.Encoder().encode(Picture())


def test_another_kind_of_surface_starts_the_video_processor_again(without_d3d12):
    encoder = rapidshot.Encoder()
    encoder.encode(Picture(0))
    encoder._converter._impl.process = lambda *args, **where: (_ for _ in ()).throw(RuntimeError("another"))
    assert encoder.encode(Picture(0.1)).keyframe and encoder.restarts == 1


def test_a_lost_device_is_no_reason_for_the_video_processor(without_d3d12, monkeypatch):
    def lost(*args, **options):
        raise DeviceLost("gone")

    monkeypatch.setattr(encoder_module._converter, "GpuConverter", lost)
    with pytest.raises(RapidShotDeviceError, match="gone"):
        rapidshot.Encoder().encode(Picture())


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
    (dict(codec="vp9"), ValueError, "codec"),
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


def test_another_encoder_can_be_asked_for_by_environment(fake, monkeypatch):
    for asked, given in (("windows", "windows"), (" Software ", "software"), ("", None)):
        monkeypatch.setenv("RAPIDSHOT_ENCODER", asked)
        rapidshot.Encoder().encode(Picture())
        assert fake.encoders[-1].settings.get("only") == given
    monkeypatch.setenv("RAPIDSHOT_ENCODER", "amd")
    with pytest.raises(ValueError, match="RAPIDSHOT_ENCODER.*maker.*windows.*software.*'amd'"):
        rapidshot.Encoder()
    monkeypatch.setenv("RAPIDSHOT_ENCODER", "windows")
    del fake.EncodeTimeout
    with pytest.raises(RuntimeError, match="RAPIDSHOT_ENCODER requires rapidshot-native >= 0.10.0"):
        rapidshot.Encoder()


def test_a_windows_without_media_foundation_can_still_load_the_extension():
    if not native.is_available():
        pytest.skip("native extension not built")
    binary = Path(native.require().__file__).read_bytes().lower()
    assert b"d3d11.dll\0" in binary, "the names of the fixed imports look like this"
    for name in (b"mfplat.dll\0", b"mf.dll\0", b"mfreadwrite.dll\0"):
        assert name not in binary


def test_a_quantiser_for_each_picture(fake):
    encoder = rapidshot.Encoder(quantiser=35, keyframe_interval=None)
    assert (encoder.quantiser, encoder.bitrate) == (35, None) and "quantiser 35" in repr(encoder)
    encoder.encode(Picture(0))
    made = fake.encoders[0]
    assert made.settings["quantiser"] == 35 and "bitrate" not in made.settings and not made.quantisers
    encoder.quantiser = 40
    encoder.quantiser = 30
    encoder.encode(Picture(1))
    encoder.encode(Picture(2))
    encoder.quantiser = 20
    assert encoder.encode_again().timestamp == 2
    assert made.quantisers == [30, 20] and made.asked == [False] * 4
    encoder.encode(Picture(3, size=(320, 240)))
    assert fake.encoders[1].settings["quantiser"] == 20, "a new stream goes on with the last"


def test_bitrate_or_quantiser(fake):
    with pytest.raises(ValueError, match="not both"):
        rapidshot.Encoder(bitrate=5_000_000, quantiser=30)
    for wrong in (0, 52, 30.5, "30", True):
        with pytest.raises(ValueError, match="quantiser"):
            rapidshot.Encoder(quantiser=wrong)
    encoder = rapidshot.Encoder(quantiser=30)
    with pytest.raises(ValueError, match="quantiser"):
        encoder.quantiser = 99
    with pytest.raises(RuntimeError, match="takes no bitrate"):
        encoder.bitrate = 5_000_000
    encoder = rapidshot.Encoder()
    assert (encoder.bitrate, encoder.quantiser) == (8_000_000, None)
    with pytest.raises(RuntimeError, match="made for a bitrate"):
        encoder.quantiser = 30


def test_preset_and_buffer_reach_the_encoder_only_if_given(fake):
    rapidshot.Encoder(preset="balanced", buffer=0.5).encode(Picture())
    rapidshot.Encoder().encode(Picture())
    given, default = (made.settings for made in fake.encoders)
    assert (given["preset"], given["buffer"]) == ("balanced", 0.5)
    assert not {"preset", "buffer", "timeout"} & set(default)
    for wrong in (dict(preset="slow"), dict(buffer=0), dict(buffer=11), dict(buffer="1"), dict(buffer=True),
                  dict(buffer=1, quantiser=30)):
        with pytest.raises(ValueError, match="preset|buffer"):
            rapidshot.Encoder(**wrong)


def test_a_frame_that_takes_too_long_costs_only_itself(fake):
    encoder = rapidshot.Encoder(keyframe_interval=None, timeout=0.5)
    assert encoder.encode(Picture(0)).keyframe
    encoder.request_keyframe()
    fake.fail_encode.append(EncodeTimeout())
    late = Picture(1)
    with pytest.raises(rapidshot.EncoderTimeout, match="0.5 s"):
        encoder.encode(late, release=True)
    assert late.released
    assert encoder.encode(Picture(2)).keyframe, "the request was for a packet, and still is"
    assert len(fake.encoders) == 1 and encoder.restarts == 0 and encoder.packets == 2
    assert fake.encoders[0].settings["timeout"] == 0.5


@pytest.mark.parametrize("timeout", [0, -1, 11, "1", True, float("nan")])
def test_a_wrong_timeout_is_refused(fake, timeout):
    with pytest.raises(ValueError, match="timeout"):
        rapidshot.Encoder(timeout=timeout)


def test_a_quantiser_is_checked_against_its_codec(fake):
    rapidshot.Encoder("av1", quantiser=255).quantiser = 200
    rapidshot.Encoder("av1", finest_quantiser=60).encode(Picture())
    assert fake.encoders[0].settings["finest"] == 60
    for codec, quantiser in (("av1", 0), ("av1", 256), ("hevc", 52), ("h264", 60)):
        for name in ("quantiser", "finest_quantiser"):
            with pytest.raises(ValueError, match=f"^{name} must be .* for {codec}"):
                rapidshot.Encoder(codec, **{name: quantiser})
    with pytest.raises(ValueError, match="for h264"):
        rapidshot.Encoder(quantiser=30).quantiser = 60
    with pytest.raises(ValueError, match="goes with a bitrate"):
        rapidshot.Encoder("av1", quantiser=60, finest_quantiser=30)


def test_it_says_which_encoder_was_chosen(fake):
    encoder = rapidshot.Encoder()
    assert encoder.chosen is None
    encoder.encode(Picture())
    assert encoder.chosen == ("good", "Some GPU", {"bitrate": "8000000"}, {"best": "too old"})
    encoder.close()
    assert encoder.chosen is None


def test_an_older_extension_still_encodes(fake):
    """0.9.0 has the encoder, without a time limit and without saying what it chose."""
    del fake.EncodeTimeout, fake.VideoEncoder.chosen, fake.VideoEncoder.set_quantiser
    encoder = rapidshot.Encoder()
    assert encoder.encode(Picture()).keyframe
    assert "timeout" not in fake.encoders[0].settings
    with pytest.raises(RuntimeError, match="Encoder.chosen requires rapidshot-native >= 0.10.0"):
        encoder.chosen
    with pytest.raises(RuntimeError, match="av1.* requires rapidshot-native >= 0.10.0"):
        rapidshot.Encoder("av1")
    for option in (dict(timeout=1), dict(preset="fast"), dict(buffer=1), dict(finest_quantiser=30)):
        with pytest.raises(RuntimeError, match=f"{[*option][0]}=...* requires rapidshot-native >= 0.10.0"):
            rapidshot.Encoder(**option)
    with pytest.raises(RuntimeError, match="quantiser=...* requires rapidshot-native >= 0.10.0"):
        rapidshot.Encoder(quantiser=30)
    fake.fail_encode.append(DeviceLost())
    with pytest.raises(RapidShotDeviceError):
        encoder.encode(Picture(1))


# --------------------------------------------------------------------------
# on an Intel or NVIDIA GPU
# --------------------------------------------------------------------------

BLOCK = 32      # pixels; large enough to survive any quality


#: The tests below also run with RAPIDSHOT_CONVERTER=d3d11, but for these.
needs_direct3d_12 = pytest.mark.skipif(
    os.environ.get("RAPIDSHOT_CONVERTER") == "d3d11", reason="the video processor cannot do this")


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
    # FFmpeg's own AV1 decoder needs a GPU that decodes it.
    decoder, frames = av.CodecContext.create("libdav1d" if codec == "av1" else codec, "r"), []
    for packet in packets:
        frames += decoder.decode(av.Packet(packet.data))
    return frames + decoder.decode(None)


def encode(encoder, drawn, numbers, release=False):
    packets = []
    for number in numbers:
        with drawn.frame(number) as frame:
            packets.append(encoder.encode(frame, release=release))
    return packets


@pytest.fixture(params=["h264", "hevc", "av1"])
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


@needs_direct3d_12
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


def on_the_cpu(encoder):
    return encoder.chosen.engine.endswith("on the CPU")


def through_windows(encoder):
    """There, a new bitrate may take a keyframe: the driver makes one when it likes, and
    Microsoft's encoder is opened again."""
    return encoder.chosen.engine.startswith("Media Foundation")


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
    assert not keyframe or through_windows(encoder)
    if on_the_cpu(encoder):
        assert after < 21_000_000, "its coarsest pictures of this take 20 Mbit/s"
        return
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
    if keyframe is not None and not through_windows(encoder):
        assert packets[3].keyframe == keyframe
    assert numbers_in(decode(encoder.codec, packets)) == list(range(6))


@pytest.mark.parametrize("preset", ["fast", "balanced", "quality"])
def test_each_preset_makes_a_stream_that_decodes(real, preset):
    encoder = real(preset=preset, keyframe_interval=None)
    packets = encode(encoder, Drawn(1280, 720), range(12))
    assert numbers_in(decode(encoder.codec, packets)) == list(range(12))
    said = encoder.chosen.settings
    if "quality, not speed" in said:
        assert said["quality, not speed"] == {"fast": "0", "balanced": "50", "quality": "100"}[preset]
    elif "target usage" in said:
        assert said["target usage"] == {"fast": "7", "balanced": "4", "quality": "1"}[preset]
    else:
        assert said["preset"].startswith({"fast": "P1", "balanced": "P4", "quality": "P7"}[preset])


def test_the_buffer_is_as_long_as_asked(real):
    encoder, drawn = real(bitrate=4_000_000, buffer=0.5, keyframe_interval=None), Drawn(1280, 720)

    def seconds():
        said = encoder.chosen.settings
        bits = int(said["buffer in bits"]) if "buffer in bits" in said else 8 * int(said["buffer in bytes"])
        return bits / int(said["bitrate"])

    encode(encoder, drawn, range(3))
    if on_the_cpu(encoder):
        assert encoder.chosen.settings["buffer in bytes"] == "4000000", "with less it sends more"
        return
    assert seconds() == pytest.approx(0.5, rel=0.05)
    # Three times as much is a new stream in AV1.
    for bitrate in (1_000_000, 4_000_000, 10_000_000 if encoder.codec == "av1" else 12_000_000):
        encoder.bitrate = bitrate
        assert not encode(encoder, drawn, [4])[0].keyframe or through_windows(encoder)
    encoder.bitrate = 60_000_000
    encode(encoder, drawn, [5])
    assert seconds() == pytest.approx(0.5, rel=0.05), "a new stream has room for it again"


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


def test_a_limit_to_how_fine_a_picture_gets(real):
    if real().codec == "av1":
        limit = 180
    else:
        limit = 40
    drawn, sizes, said = Drawn(1280, 720), [], []
    for options in ({}, {"finest_quantiser": limit}):
        encoder = real(bitrate=100_000_000, keyframe_interval=None, **options)
        packets = [encoder.encode(frame) for frame in noisy(drawn, 30)]
        sizes.append(sum(len(p.data) for p in packets[10:]))
        said.append(encoder.chosen.settings.get("finest quantiser"))
        encoder.bitrate = 90_000_000
        assert not encoder.encode(drawn.frame(1)).keyframe or through_windows(encoder)
    assert said[0] is None
    if encoder.chosen.engine.startswith("oneVPL"):
        assert said[1] == str(limit) and sizes[1] < sizes[0] / 2
    else:
        assert said[1] is None, "it does not do this, and must not say so"


def obus(data):
    """The kinds of what is in an AV1 packet; every one of them has its size."""
    at, kinds = 0, []
    while at < len(data):
        header, size, shift = data[at], 0, 0
        assert header & 2
        at += 1 + (header >> 2 & 1)
        while True:
            size |= (data[at] & 127) << shift
            at, shift = at + 1, shift + 7
            if not data[at - 1] & 128:
                break
        kinds.append(header >> 3 & 15)
        at += size
    assert at == len(data)
    return kinds


def test_an_av1_packet_is_one_temporal_unit(real):
    encoder = real(bitrate=20_000_000, keyframe_interval=None)
    if encoder.codec != "av1":
        pytest.skip("only of AV1")
    drawn, (delimiter, sequence, frame) = Drawn(), (2, 1, 6)
    packets = encode(encoder, drawn, [3] * 40)
    encoder.request_keyframe()
    packets += encode(encoder, drawn, [4])
    for packet in packets:
        assert obus(packet.data) == ([delimiter, sequence, frame] if packet.keyframe else [delimiter, frame])
        assert not packet.data.endswith(b"\0\0"), "filled up to the bitrate"
    assert [p.keyframe for p in packets] == [True] + [False] * 39 + [True]


@pytest.mark.parametrize("kind", ["windows", "software"])
def test_av1_is_never_left_to_another_encoder(real, monkeypatch, kind):
    """Intel's in Windows can write frames that nothing decodes."""
    if real().codec != "av1":
        pytest.skip("only of AV1")
    monkeypatch.setenv("RAPIDSHOT_ENCODER", kind)
    with pytest.raises(rapidshot.EncoderUnavailable, match="there is no AV1 encoder for .* of the kind"):
        encode(real(), Drawn(), [0])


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


@needs_direct3d_12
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


def test_each_picture_is_as_fine_as_its_quantiser(real):
    encoder, drawn = real(quantiser=45, keyframe_interval=None), Drawn(1280, 720)
    packets, given = [], [45, 45, 38, 30, 24, 18, 10, 45, 10]
    if encoder.codec == "av1":
        given = [4 * quantiser for quantiser in given]     # it counts to 255

    def draw(number):
        """A different picture each time, so that nothing is left over from the last."""
        blocks = np.random.default_rng(number).integers(0, 256, (90, 160, 3))
        drawn.background[..., :3] = blocks.repeat(8, axis=0).repeat(8, axis=1)

    for number, quantiser in enumerate(given):
        encoder.quantiser = quantiser
        draw(number)
        packets += encode(encoder, drawn, [number])
    assert int(encoder.chosen.settings["quantiser"]) == (12 if on_the_cpu(encoder) else given[-1])
    assert [p.keyframe for p in packets] == [True] + [False] * 8, "changing it takes no keyframe"
    frames = decode(encoder.codec, packets)
    assert numbers_in(frames) == list(range(9))

    def error(number):
        draw(number)
        with drawn.frame(number) as frame:
            right = rapidshot.GpuConverter(frame, drawn.size, pixel_format="nv12").process(frame).numpy()
        return np.square(frames[number].to_ndarray(format="nv12")[:720] - right[:720].astype(float)).mean()

    errors = [round(float(error(number)), 2) for number in range(9)]
    finer = errors[1:7]
    assert all(b < a for a, b in zip(finer, finer[1:])), errors
    assert errors[7] > 4 * errors[6] and errors[8] < errors[7] / 4, errors


def test_the_largest_packet_there_is_fits(real):
    """Noise at the finest quantiser: larger than the picture itself."""
    encoder, drawn = real(quantiser=1), Drawn(1920, 1080)
    drawn.background[..., :3] = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3))
    packets = encode(encoder, drawn, [5, 6])
    assert len(packets[0].data) > 1920 * 1080
    assert numbers_in(decode(encoder.codec, packets)) == [5, 6]


def test_frames_that_come_too_late_leave_a_stream_that_decodes(real):
    """With hardly any time, most packets are thrown away. What does come out has to be
    the picture it is said to be, and decode without the ones that did not."""
    encoder, drawn = real(keyframe_interval=None, timeout=0.002), Drawn(1920, 1080)
    packets, given, late = [], [], 0
    for number in range(120):
        with drawn.frame(number) as frame:
            try:
                packets.append(encoder.encode(frame))
                given.append(number)
            except rapidshot.EncoderTimeout:
                late += 1
    assert late, "2 ms was enough for every frame; this GPU needs a harder test"
    if packets:
        assert numbers_in(decode(encoder.codec, packets)) == given
    encoder.close()                                 # with a frame still in it, or not


def test_the_real_encoder_says_what_it_chose(real):
    encoder = real(bitrate=6_000_000)
    encode(encoder, Drawn(), [0])
    chosen = encoder.chosen
    assert chosen.engine.startswith(("oneVPL", "NVENC", "Media Foundation")) and chosen.gpu
    assert int(chosen.settings["bitrate"]) == 6_000_000
    encoder.bitrate = 3_000_000
    encode(encoder, Drawn(), [1])
    assert int(encoder.chosen.settings["bitrate"]) == 3_000_000


@needs_direct3d_12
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
    encoder = real()
    encode(encoder, drawn, [0])
    if encoder.chosen.engine == "Media Foundation":
        pytest.skip("Intel's driver leaves 4 each time, even when it refuses the size")
    encoder.close()
    before = handles()
    cycle(20)
    assert handles() - before < 20
