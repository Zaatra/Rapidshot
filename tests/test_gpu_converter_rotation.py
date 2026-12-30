"""Rotated displays in GpuConverter: the picture comes out upright, as grab()'s does.

A rotated display's texture is stored unrotated. Here the same picture is converted
twice: stored as a rotated display stores it, and as an unrotated one does.
``as_desktop`` is the replay source's rotation, which grab() is tested against.
tests/test_letterbox_live.py runs on whatever rotation the real displays have.
"""
import types
import warnings

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from _replay import as_desktop  # noqa: E402
from rapidshot import GpuConverter, native  # noqa: E402
from rapidshot.converter import _takes_rotation  # noqa: E402
from rapidshot.geometry import Surface  # noqa: E402
from test_converter_paths import FakeImpl, ext, frame  # noqa: E402,F401
from test_letterbox import frame_of, noise  # noqa: E402,F401

needs_native = pytest.mark.skipif(
    not native.is_available() or not _takes_rotation(native.require().GpuConverter12),
    reason="native extension not built, or does not turn pictures")
ROTATIONS = [90, 180, 270]


@pytest.fixture
def both(frame_of):  # noqa: F811
    """A picture on a rotated display and on an unrotated one: (rotated, plain) frames."""
    def make(upright, rotation, region=None, origin=(0, 0)):
        stored = np.ascontiguousarray(np.rot90(upright, k=rotation // 90))
        assert np.array_equal(as_desktop(stored, rotation), upright)
        height, width = upright.shape[:2]
        region = region or (0, 0, width, height)
        return (frame_of(stored, region=region, rotation=rotation,
                         surface=Surface(*origin, stored.shape[1], stored.shape[0], rotation)),
                frame_of(upright, region=region, surface=Surface(*origin, width, height)))
    return make


FORMATS = [dict(), dict(dtype="float16"), dict(layout="nhwc"), dict(dtype="float16", layout="nhwc", bgr=True),
           dict(normalize="imagenet"), dict(dtype="uint8", layout="nhwc"), dict(pixel_format="nv12"),
           dict(pixel_format="p010")]


@needs_native
@pytest.mark.parametrize("rotation", ROTATIONS)
@pytest.mark.parametrize("options", FORMATS, ids=lambda o: "-".join(map(str, o.values())) or "float32")
@pytest.mark.parametrize("fit", ["stretch", "letterbox"])
def test_the_same_as_from_an_unrotated_display(both, rotation, options, fit):
    """Nearest: the same bytes, at a size where most pixels are skipped or repeated."""
    turned, plain = both(noise(150, 230, seed=rotation), rotation)
    for size in [(150, 230), (64, 64), (202, 98)]:
        got, expected = (GpuConverter(f, size, sampling="nearest", fit=fit, **options).process(f).numpy()
                         for f in (turned, plain))
        assert np.array_equal(got, expected)


@needs_native
@pytest.mark.parametrize("rotation", ROTATIONS)
@pytest.mark.parametrize("fit", ["stretch", "letterbox"])
def test_filtered(both, rotation, fit):
    turned, plain = both(noise(150, 230, seed=rotation), rotation)
    for size in [(150, 230), (64, 64), (402, 98), (300, 600)]:
        got, expected = (GpuConverter(f, size, normalize=False, fit=fit).process(f).numpy() for f in (turned, plain))
        # The filter's own weights have 8 bits, and are rounded in the direction
        # the texture is stored in.
        assert np.abs(got - expected).max() <= 2.0
        assert np.abs(got - expected).mean() <= 0.2


@needs_native
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_crops_regions_and_the_cameras_region_are_upright(both, rotation):
    rng = np.random.default_rng(rotation)
    turned, plain = both(noise(150, 230), rotation, region=(11, 7, 140, 222))
    converters = [GpuConverter(f, (48, 64), batch=6, sampling="nearest", fit="letterbox") for f in (turned, plain)]
    for _ in range(25):
        regions = []
        for _ in range(int(rng.integers(1, 7))):
            left, top = int(rng.integers(0, 128)), int(rng.integers(0, 214))
            regions.append((left, top, int(rng.integers(left + 1, 130)), int(rng.integers(top + 1, 216))))
        got, expected = (c.process(f, regions=regions) for c, f in zip(converters, (turned, plain)))
        assert np.array_equal(got.numpy(), expected.numpy())
        assert got.geometry == expected.geometry
        got, expected = (c.process(f, crop=regions[0]).numpy() for c, f in zip(converters, (turned, plain)))
        assert np.array_equal(got, expected)
    got, expected = (c.process(f).numpy() for c, f in zip(converters, (turned, plain)))
    assert np.array_equal(got, expected)


@needs_native
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_crop_does_not_bleed(both, rotation):
    upright = np.full((230, 150, 4), 255, np.uint8)
    upright[90:113, 40:97, :3] = 0
    turned, _ = both(upright, rotation)
    got = GpuConverter(turned, (400, 300), crop=(40, 90, 97, 113)).process(turned).numpy()
    assert (got == 0).all()


@needs_native
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_from_a_frame_bus(both, rotation):
    """Leased frames take another way through the extension."""
    from rapidshot.frame_bus import SharedFrameBus
    if not hasattr(native.require(), "FrameRing"):
        pytest.skip("the extension has no frame ring")
    turned, plain = both(noise(150, 230), rotation)
    expected = GpuConverter(plain, (64, 64), sampling="nearest").process(plain).numpy()
    camera = types.SimpleNamespace(grab_frame=lambda: turned, generation=0, _needs_reinit=False,
                                   _gap_suspended=False, _capture_permanently_failed=False)
    with SharedFrameBus(camera, slots=3) as bus:
        consumer = bus.frames()
        assert bus._pump()
        with consumer.latest() as leased:
            tensor = GpuConverter(leased, (64, 64), sampling="nearest").process(leased)
            assert leased._ring_lease is not None and np.array_equal(tensor.numpy(), expected)


@needs_native
def test_native_checks_the_upright_size(both):
    turned, _ = both(noise(150, 230), 90)
    pointer = native._texture_address(turned)
    impl = native.require().GpuConverter12(pointer, 8, 8)
    impl.process(pointer, crop=(0, 0, 150, 230), rotation=90)
    with pytest.raises(RuntimeError, match="inside the 150x230 surface"):
        impl.process(pointer, crop=(0, 0, 230, 150), rotation=90)
    with pytest.raises(RuntimeError, match="inside the 230x150 surface"):
        impl.process(pointer, crop=(0, 0, 150, 230), rotation=180)
    for wrong in (45, 360, 1):
        with pytest.raises(ValueError, match="0, 90, 180 or 270"):
            impl.process(pointer, rotation=wrong)


# -- to_screen(), exactly --------------------------------------------------

def ramp(width, height):
    """Every pixel's value is its own position, modulo 256: x in red, y in green.
    A filtered value then tells where between two pixels the sample was taken."""
    image = np.zeros((height, width, 4), np.uint8)
    image[..., 2] = np.arange(width) % 256
    image[..., 1] = (np.arange(height) % 256)[:, None]
    image[..., 3] = 255
    return image


@needs_native
@pytest.mark.parametrize("rotation", [0] + ROTATIONS)
@pytest.mark.parametrize("fit", ["stretch", "letterbox"])
@pytest.mark.parametrize("shown,size,crop", [
    ((1920, 1080), (640, 640), None),
    ((3840, 2160), (640, 640), None),
    ((2560, 1600), (640, 384), (201, 99, 2222, 1501)),
    ((1366, 768), (640, 640), (300, 200, 417, 291)),
], ids=["1080p", "4k", "crop", "enlarged"])
def test_to_screen_says_where_a_tensor_pixel_was_sampled(both, rotation, fit, shown, size, crop):
    """No detector and no edge to find: the picture itself tells the position. So this
    is the error of the mapping, and of nothing else."""
    upright = ramp(*(shown if rotation in (0, 180) else shown[::-1]))
    crop = crop if crop is None or rotation in (0, 180) else (crop[1], crop[0], crop[3], crop[2])
    source = both(upright, rotation, origin=(-1920, 37))[0] if rotation else both(upright, 90, origin=(-1920, 37))[1]
    tensor = GpuConverter(source, size, normalize=False, fit=fit, crop=crop).process(source)
    values = tensor.numpy()[0]
    left, top, right, bottom = tensor.geometry[0].content
    errors = []
    # The centre of a tensor pixel, as an empty box
    y, x = (a.ravel() + 0.5 for a in np.mgrid[top:bottom, left:right])
    centre = tensor.to_screen(np.stack([x, y, x, y], axis=-1))
    for axis, channel, origin in ((0, 0, -1920), (1, 1, 37)):
        expected = centre[:, axis] - origin - 0.5       # pixel 0 has its centre at 0.5
        value = values[channel, top:bottom, left:right].ravel()
        # Not across the jump from 255 to 0, nor where the filter is clamped at the edge.
        extent = (upright.shape[1], upright.shape[0])[axis]
        low, high = (crop[axis], crop[axis + 2]) if crop else (0, extent)
        usable = (expected % 256 < 255) & (expected > low) & (expected < high - 1)
        assert usable.mean() > 0.9
        errors.append(np.abs(value - expected % 256)[usable].max())
    # The hardware's filter weights have 8 bits: 1/256 of a pixel, and rounding.
    assert max(errors) <= 0.01, errors


# -- what goes to the extension --------------------------------------------

def test_only_a_rotated_frame_says_so(ext):  # noqa: F811
    converter = GpuConverter(frame(), (64, 64))
    converter.process(frame())
    converter.process(frame(rotation=270), crop=(1, 2, 30, 40))
    assert "rotation" not in converter._impl.calls[0]
    assert converter._impl.calls[1]["rotation"] == 270 and converter._impl.calls[1]["crop"] == (1, 2, 29, 38)


def test_an_older_extension_warns_once_and_does_as_before(ext, monkeypatch):  # noqa: F811
    class Older(FakeImpl):
        def process(self, texture, scale, bias, bgr, *, source_id=0, crop=None, regions=None):
            super().process(texture, scale, bias, bgr, source_id=source_id, crop=crop, regions=regions)
    ext.GpuConverter12 = Older
    monkeypatch.setattr(native, "extension_version", lambda: "0.7.0")
    converter = GpuConverter(frame(), (64, 64))
    with pytest.warns(RuntimeWarning, match=r"rotated by 90 degrees, and rapidshot-native 0\.7\.0 cannot"):
        converter.process(frame(rotation=90))
    assert converter._impl.calls[0]["crop"] is None         # all of it, unrotated
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        converter.process(frame(rotation=90))
    with pytest.raises(ValueError, match="crop is not supported on a rotated display"):
        converter.process(frame(rotation=90), crop=(0, 0, 5, 5))
    with pytest.raises(ValueError, match="crop is not supported on a rotated display"):
        GpuConverter(frame(rotation=90), (64, 64), crop=(0, 0, 5, 5))
