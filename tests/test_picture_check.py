"""PictureCheck: the Python side, and the GPU's answer through it. The comparison itself is
tested in native/core/src/picture_check.rs."""

import numpy as np
import pytest

import rapidshot
from rapidshot import native
from rapidshot import picture_check as module
from rapidshot.frame import Frame
from rapidshot.frame_bus import _texture_at
from rapidshot.util.errors import RapidShotDeviceError


class DeviceLost(RuntimeError):
    pass


class FakeNative:
    """Says "changed" always, and remembers what it was asked."""

    DeviceLost = DeviceLost

    def __init__(self, monkeypatch):
        self.asked, self.forgotten, self.fail = [], 0, []
        fake = self

        class PictureCheck:
            def changed(self, texture, **options):
                if fake.fail:
                    raise fake.fail.pop(0)
                fake.asked.append((texture, options))
                return True

            def forget(self):
                fake.forgotten += 1

        self.PictureCheck = PictureCheck
        monkeypatch.setattr(module.native, "require", lambda: self)
        monkeypatch.setattr(module.native, "_texture_address", lambda frame: 7)


class Picture:
    def __init__(self, region=(0, 0, 640, 480), rotation=0, source_id=1, white=None):
        self.region, self.rotation_angle, self.source_id = region, rotation, source_id
        self.width, self.height = region[2] - region[0], region[3] - region[1]
        self.color_space, self.sdr_white_nits = "scrgb" if white else "srgb", white


@pytest.fixture
def fake(monkeypatch):
    return FakeNative(monkeypatch)


def test_a_region_and_a_crop_are_where_the_converter_would_look(fake):
    check = rapidshot.PictureCheck()
    check.changed(Picture())
    check.changed(Picture(region=(100, 50, 300, 250), rotation=90, source_id=4))
    check.changed(Picture(region=(100, 50, 300, 250)), crop=(10, 20, 40, 60))
    assert fake.asked == [
        (7, dict(source_id=1, crop=(0, 0, 640, 480), rotation=0)),
        (7, dict(source_id=4, crop=(100, 50, 200, 200), rotation=90)),
        (7, dict(source_id=1, crop=(110, 70, 30, 40), rotation=0))]


def test_another_sdr_brightness_forgets_the_picture(fake):
    check = rapidshot.PictureCheck()
    check.changed(Picture(white=200.0))
    before = fake.forgotten
    check.changed(Picture(white=200.0))
    assert fake.forgotten == before
    check.changed(Picture(white=240.0))
    check.changed(Picture())
    assert fake.forgotten == before + 2


def test_an_error_forgets_the_picture_and_a_lost_gpu_has_its_own(fake):
    check = rapidshot.PictureCheck()
    check.changed(Picture())
    before = fake.forgotten
    with pytest.raises(ValueError, match="crop"):
        check.changed(Picture(), crop=(0, 0, 641, 480))
    assert fake.forgotten == before + 1
    fake.fail.append(DeviceLost("gone"))
    with pytest.raises(RapidShotDeviceError, match="gone"):
        check.changed(Picture())
    assert fake.forgotten == before + 2


def test_an_older_native_build_is_named(monkeypatch):
    monkeypatch.setattr(module.native, "require", lambda: object())
    monkeypatch.setattr(module.native, "extension_version", lambda: "0.9.0")
    with pytest.raises(RuntimeError, match=r"requires rapidshot-native >= 0\.10\.0.*0\.9\.0"):
        rapidshot.PictureCheck()


@pytest.fixture
def screen():
    if not native.is_available() or not hasattr(native.require(), "PictureCheck"):
        pytest.skip("native extension not built, or without PictureCheck")

    class Screen:
        pixels = np.random.default_rng(1).integers(0, 256, (360, 640, 4), np.uint8)

        def __init__(self):
            try:
                self.texture = native.require().TestTexture(640, 360, self.pixels.tobytes())
            except RuntimeError as why:
                pytest.skip(str(why))

        def frame(self, region=(0, 0, 640, 360), **options):
            self.texture.update(self.pixels.tobytes())
            return Frame(texture=_texture_at(self.texture.pointer), on_release=lambda: None,
                         region=region, present_time_qpc=1, **options)

    return Screen()


def test_one_pixel_is_a_change_and_nothing_is_not(screen):
    check = rapidshot.PictureCheck()

    def changed(crop=None, **options):
        with screen.frame(**options) as frame:
            return check.changed(frame, crop)

    assert [changed(), changed(), changed()] == [True, False, False]
    screen.pixels = screen.pixels.copy()
    screen.pixels[359, 639, 1] ^= 1
    assert [changed(), changed()] == [True, False]
    check.forget()
    assert [changed(), changed()] == [True, False]
    assert [changed(source_id=9), changed(source_id=9)] == [True, False]
    # A camera with a region gets the whole display's texture all the same.
    region = dict(region=(100, 100, 200, 200), source_id=9)
    assert [changed(**region), changed(**region)] == [True, False]
    screen.pixels[99, 100] ^= 1
    assert not changed(**region), "outside the region"
    screen.pixels[100, 100] ^= 1
    assert changed(**region)
    assert changed((1, 1, 50, 50), **region), "another crop"
    screen.pixels[100, 100] ^= 1
    assert not changed((1, 1, 50, 50), **region), "outside the crop"


def test_a_released_frame_is_refused(screen):
    frame = screen.frame()
    frame.release()
    with pytest.raises(rapidshot.frame.FrameReleasedError):
        rapidshot.PictureCheck().changed(frame)
