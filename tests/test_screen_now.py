"""grab(now=True) and grab_frame(now=True): the screen as it is, changed or not.

The first half replaces the native side. The second needs a real, unlocked desktop."""
import ctypes
import time

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import native  # noqa: E402
from rapidshot.capture import ScreenCapture  # noqa: E402
from rapidshot.recovery import DuplicationLock  # noqa: E402
from rapidshot.util.errors import RapidShotError  # noqa: E402


class Output:
    devicename = r"\\.\DISPLAY7"


class Extension:
    ScreenTexture = None

    class DeviceLost(RuntimeError):
        pass

    def __init__(self):
        self.area, self.asked, self.fail = (-640, 100, 64, 48), [], None

    def display_area(self, name):
        assert name == Output.devicename
        return self.area

    def screen_pixels(self, left, top, width, height):
        self.asked.append((left, top, width, height))
        if self.fail:
            raise self.fail
        return bytes([1, 2, 3, 255]) * (width * height)


@pytest.fixture
def camera(monkeypatch):
    """A camera without a display, on an extension that notes what it is asked."""
    extension = Extension()
    monkeypatch.setattr(native, "require", lambda: extension)
    camera = ScreenCapture.__new__(ScreenCapture)
    camera.__dict__.update(
        extension=extension, _output=Output(), width=64, height=48, region=(0, 0, 64, 48),
        output_color="RGB", nvidia_gpu=False, _now_processor=None, _now_texture=None, _sequence=4,
        _camera_id=3, _generation=2, _needs_reinit=False, _capture_permanently_failed=False,
        _suspended_reason=None, _init_error=None, _pool_output=True, _live_frame=None,
        is_capturing=False, rebuilds=[], _duplication_lock=DuplicationLock())
    monkeypatch.setattr(ScreenCapture, "_dup_lock", lambda self: self._duplication_lock)
    monkeypatch.setattr(ScreenCapture, "_refuse_while_capturing", lambda self, caller: None)
    monkeypatch.setattr(ScreenCapture, "_ensure_no_live_frame", lambda self, caller: None)
    monkeypatch.setattr(ScreenCapture, "__del__", lambda self: None, raising=False)

    def note(self, reason):
        self._needs_reinit = True

    def rebuild(self):
        self.rebuilds.append(self.extension.area)
        return False

    monkeypatch.setattr(ScreenCapture, "_note_recovery_needed", note)
    monkeypatch.setattr(ScreenCapture, "_attempt_reinitialization", rebuild)
    return camera


def test_the_region_is_taken_from_where_the_display_is_now(camera):
    picture, frame_id = camera.grab((10, 20, 30, 28), now=True, with_id=True)
    assert camera.extension.asked == [(-630, 120, 20, 8)]
    assert picture.shape == (8, 20, 3) and (picture == [3, 2, 1]).all()
    assert (frame_id.sequence, frame_id.generation, frame_id.camera) == (5, 2, 3)
    picture.release()


def test_it_raises_rather_than_return_none(camera):
    camera.extension.fail = RuntimeError("screen: the display is asleep")
    with pytest.raises(RapidShotError, match="the display is asleep"):
        camera.grab(now=True)


def test_a_new_resolution_is_noticed_before_the_next_frame(camera):
    camera.extension.area = (0, 0, 32, 24)
    with pytest.raises(RapidShotError):
        camera.grab(now=True)
    assert camera.rebuilds == [(0, 0, 32, 24)] and camera.extension.asked == []


def test_a_window_is_refused(camera):
    camera._output.hwnd = 5
    with pytest.raises(ValueError, match="other windows may cover"):
        camera.grab(now=True)


def test_an_older_native_build_is_named(camera, monkeypatch):
    monkeypatch.setattr(native, "require", lambda: object())
    monkeypatch.setattr(native, "extension_version", lambda: "0.9.0")
    with pytest.raises(RuntimeError, match=r"requires rapidshot-native >= 0\.10\.0"):
        camera.grab(now=True)


# --------------------------------------------------------------------------
# on a real desktop
# --------------------------------------------------------------------------

REGION = (250, 250, 400, 350)


@pytest.fixture
def real():
    if not native.is_available() or not hasattr(native.require(), "ScreenTexture"):
        pytest.skip("native extension not built, or without ScreenTexture")
    try:
        camera = rapidshot.create(output_color="BGRA")
        camera.grab(now=True)
    except Exception as why:
        pytest.skip(f"no desktop to copy: {why}")
    yield camera
    camera.release()


@pytest.fixture
def paint(real, tk_root):
    """A window over REGION of the captured display, and a function that colours it."""
    import tkinter

    left, top = real._output.screen_origin()
    window = tkinter.Toplevel(tk_root)
    window.overrideredirect(True)
    window.attributes("-topmost", True)
    window.geometry(f"250x200+{left + 200}+{top + 200}")

    def paint(red, green, blue):
        window.config(bg=f"#{red:02x}{green:02x}{blue:02x}")
        window.update()
        for _ in range(2):
            ctypes.windll.dwmapi.DwmFlush()

    paint(0, 0, 0)
    time.sleep(0.3)
    yield paint
    window.destroy()
    tk_root.update()


def test_it_is_never_an_older_picture(real, paint):
    converter, wrong = None, []
    for i in range(20):
        colour = (i * 37 % 256, i * 91 % 256, i * 13 % 256)
        paint(*colour)
        picture = real.grab(REGION, now=True)
        with real.grab_frame(REGION, now=True) as frame:
            assert (frame.pixel_format, frame.rotation_angle) == ("B8G8R8A8_UNORM", 0)
            if converter is None:
                converter = rapidshot.GpuConverter(frame, (150, 100), dtype="uint8", layout="nhwc")
            on_gpu = converter.process(frame).numpy()
        for name, got in (("grab", picture), ("grab_frame", on_gpu.reshape(100, 150, 4))):
            if not (got[..., 2::-1] == colour).all():
                wrong.append((i, name, colour, got[50, 75].tolist()))
    assert wrong == []


def test_a_normal_grab_shows_the_same(real, paint):
    paint(64, 128, 192)
    captured, end = None, time.monotonic() + 3
    while captured is None and time.monotonic() < end:
        captured = real.grab(REGION)
    if captured is None:
        pytest.skip("Windows delivered no frame")
    assert (np.asarray(real.grab(REGION, now=True)) == np.asarray(captured)).all()


def test_the_first_frame_encodes_without_direct3d_12(real, paint, monkeypatch):
    """The first of a camera was black: the converter overtook the upload."""
    monkeypatch.setenv("RAPIDSHOT_CONVERTER", "d3d11")
    paint(255, 255, 255)
    with rapidshot.Encoder("h264", crop=REGION) as encoder:
        with real.grab_frame(now=True) as frame:
            try:
                packet = encoder.encode(frame)
            except rapidshot.EncoderUnavailable as why:
                pytest.skip(str(why))
    av = pytest.importorskip("av", reason="decoding needs PyAV")
    decoder = av.CodecContext.create("h264", "r")
    pictures = decoder.decode(av.Packet(packet.data)) + decoder.decode(None)
    assert pictures[0].to_ndarray(format="gray")[50, 75] > 240


def test_a_still_screen_is_no_change_after_it(real):
    check, answers = rapidshot.PictureCheck(), []
    for _ in range(2):
        with real.grab_frame((0, 0, 8, 8), now=True) as frame:
            answers.append(check.changed(frame))
    assert answers == [True, False]
