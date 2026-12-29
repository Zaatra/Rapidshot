"""Letterboxing in GpuConverter, and boxes mapped back to the screen.

The pictures are test textures, so the expected pixels are known and CI runs this
on WARP. tests/test_letterbox_live.py does it with a window on the real screen.
"""
import itertools

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from _replay import as_desktop  # noqa: E402
from rapidshot import native  # noqa: E402
from rapidshot.converter import _takes_letterbox  # noqa: E402
from rapidshot.frame import Frame  # noqa: E402
from rapidshot.geometry import Surface, letterbox_target  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or not _takes_letterbox(native.require().GpuConverter12),
    reason="native extension not built, or without letterboxing")

WIDTH, HEIGHT = 320, 200
#: A GPU's bilinear filter has 8 bits between two texels. NVIDIA rounds x, y and
#: their product to them, each at most half a step off; predicted that way, an RTX
#: 4060's output is matched to 0.002 of a level. Intel stays within 0.72.
FILTER_ERROR = 3 * 255 / 512
MARK = (255, 0, 255)


def noise(width=WIDTH, height=HEIGHT, seed=0):
    image = np.random.default_rng(seed).integers(0, 256, (height, width, 4), np.uint8)
    image[..., 3] = 255
    return image


@pytest.fixture
def frame_of():
    """Turns a BGRA image into a frame that a converter reads."""
    from rapidshot._frame_bus import _texture_at
    textures = []

    def make(image, region=None, surface=None, rotation=0):
        height, width = image.shape[:2]
        textures.append(native.require().TestTexture(
            width, height, np.ascontiguousarray(image).tobytes(), shared=True, keyed_mutex=False, unkeyed=True))
        return Frame(texture=_texture_at(textures[-1].pointer), on_release=lambda: None,
                     region=region or (0, 0, width, height), rotation_angle=rotation, source_id=len(textures),
                     surface=surface)
    yield make
    textures.clear()


def resized(image, width, height, sampling="bilinear"):
    """Crop-then-resize on the CPU: half-pixel centres, clamped to the edge."""
    image = image.astype(np.float64)
    h, w = image.shape[:2]
    if sampling == "nearest":
        return image[np.arange(height) * h // height][:, np.arange(width) * w // width]
    x = np.clip((np.arange(width) + 0.5) * w / width - 0.5, 0, w - 1)
    y = np.clip((np.arange(height) + 0.5) * h / height - 0.5, 0, h - 1)
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[None, :, None], (y - y0)[:, None, None]
    upper = image[y0][:, x0] * (1 - fx) + image[y0][:, x1] * fx
    lower = image[y1][:, x0] * (1 - fx) + image[y1][:, x1] * fx
    return upper * (1 - fy) + lower * fy


def letterboxed(image, size, pad=(114, 114, 114), sampling="bilinear"):
    """The reference: BGRA in, RGB 0..255 out. The layout is worked out here again,
    from what Ultralytics' LetterBox does, not taken from the code under test."""
    h, w = image.shape[:2]
    ratio = min(size[0] / w, size[1] / h)
    new_w, new_h = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
    left = int(round((size[0] - new_w) / 2 - 0.1))
    top = int(round((size[1] - new_h) / 2 - 0.1))
    out = np.empty((size[1], size[0], 3))
    out[:] = pad
    out[top:top + new_h, left:left + new_w] = resized(image[..., 2::-1], new_w, new_h, sampling)
    return out


# -- the picture -----------------------------------------------------------

SIZES = [(320, 320), (128, 128), (64, 300), (402, 96), (640, 400), (2, 50)]


@pytest.mark.parametrize("sampling", ["bilinear", "nearest"])
@pytest.mark.parametrize("size", SIZES)
def test_it_is_a_resize_in_the_middle_of_padding(frame_of, size, sampling):
    image = noise()
    got = rapidshot.GpuConverter(frame_of(image), size, fit="letterbox", sampling=sampling,
                                 normalize=False).process(frame_of(image)).numpy()[0].transpose(1, 2, 0)
    expected = letterboxed(image, size, sampling=sampling)
    assert np.abs(got - expected).max() <= (FILTER_ERROR if sampling == "bilinear" else 0)


def test_it_is_what_opencv_makes(frame_of):
    """An implementation that is not ours: cv2.resize and copyMakeBorder, as in YOLO."""
    cv2 = pytest.importorskip("cv2")
    image, size = noise(333, 200), 320
    resized_by_cv2 = cv2.resize(image[..., :3], (320, 192), interpolation=cv2.INTER_LINEAR)
    expected = cv2.copyMakeBorder(resized_by_cv2, 64, 64, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    frame = frame_of(image)
    got = rapidshot.GpuConverter(frame, (size, size), dtype="uint8", layout="nhwc", fit="letterbox").process(frame).numpy()[0]
    # Both round, and cv2 has 11 bits between two pixels.
    assert np.abs(got[..., :3].astype(int) - expected).max() <= 2
    assert np.array_equal(got[:64, :, :3], expected[:64]) and np.array_equal(got[256:, :, :3], expected[256:])
    assert (got[..., 3] == 255).all()


@pytest.mark.parametrize("dtype,layout,normalize,bgr", list(itertools.product(
    ["float32", "float16"], ["nchw", "nhwc"], [True, False], [True, False])))
def test_padding_is_a_pixel_like_any_other(frame_of, dtype, layout, normalize, bgr):
    """In every float format, with the range and the channel order of the picture."""
    image, size, pad = noise(), (160, 162), (200, 30, 7)
    frame = frame_of(image)
    converter = rapidshot.GpuConverter(frame, size, dtype=dtype, layout=layout, normalize=normalize, bgr=bgr,
                                       fit="letterbox", pad_color=pad)
    got = converter.process(frame).numpy()[0].astype(np.float64)
    got = got if layout == "nhwc" else got.transpose(1, 2, 0)
    got = (got[..., ::-1] if bgr else got) * (255 if normalize else 1)
    assert np.abs(got - letterboxed(image, size, pad)).max() <= FILTER_ERROR


def test_uint8_keeps_the_order_of_a_captured_frame(frame_of):
    image = noise()
    frame = frame_of(image)
    got = rapidshot.GpuConverter(frame, (160, 160), dtype="uint8", layout="nhwc", fit="letterbox",
                                 pad_color=(200, 30, 7)).process(frame).numpy()[0]
    assert np.abs(got[..., 2::-1] - letterboxed(image, (160, 160), (200, 30, 7))).max() <= FILTER_ERROR + 0.5
    assert (got[..., 3] == 255).all()


@pytest.mark.parametrize("pixel_format,black", [("nv12", (16, 128)), ("p010", (64 << 6, 512 << 6))])
def test_video_gets_black_bars(frame_of, pixel_format, black):
    frame = frame_of(noise())
    got = rapidshot.GpuConverter(frame, (320, 320), pixel_format=pixel_format, fit="letterbox").process(frame).numpy()
    luma, chroma = got[:320], got[320:]
    assert (luma[:60] == black[0]).all() and (luma[260:] == black[0]).all()
    assert (chroma[:30] == black[1]).all() and (chroma[130:] == black[1]).all()
    plain = rapidshot.GpuConverter(frame, (320, 200), pixel_format=pixel_format).process(frame).numpy()
    assert np.array_equal(luma[60:260], plain[:200])
    assert np.array_equal(chroma[30:130], plain[200:])


def test_every_region_of_a_batch_has_its_own_shape(frame_of):
    image, size = noise(), (96, 96)
    regions = [(0, 0, 320, 200), (10, 20, 50, 180), (3, 3, 203, 13), (100, 50, 196, 146)]
    frame = frame_of(image)
    converter = rapidshot.GpuConverter(frame, size, batch=5, normalize=False, fit="letterbox")
    for chosen in (regions, regions[1:3], regions[::-1]):
        tensor = converter.process(frame, regions=chosen)
        got = tensor.numpy().transpose(0, 2, 3, 1)
        assert len(got) == len(chosen) == len(tensor.geometry)
        for slot, (left, top, right, bottom) in enumerate(chosen):
            assert np.abs(got[slot] - letterboxed(image[top:bottom, left:right], size)).max() <= FILTER_ERROR


def test_nothing_from_outside_the_crop_gets_in(frame_of):
    image = np.full((HEIGHT, WIDTH, 4), 255, np.uint8)
    image[50:70, 40:100] = (0, 0, 0, 255)
    frame = frame_of(image)
    got = rapidshot.GpuConverter(frame, (400, 400), normalize=False, fit="letterbox", pad_color=9,
                                 crop=(40, 50, 100, 70)).process(frame).numpy()
    assert set(np.unique(got)) == {0.0, 9.0}


def test_the_shape_of_the_output_fits_exactly(frame_of):
    """No padding, and then the same bytes as a stretch."""
    frame = frame_of(noise())
    fitted, stretched = (rapidshot.GpuConverter(frame, (160, 100), fit=fit).process(frame) for fit in
                         ("letterbox", "stretch"))
    assert fitted.geometry[0].padding == (0, 0, 0, 0)
    assert np.array_equal(fitted.numpy(), stretched.numpy())


def test_native_refuses_targets_it_cannot_fill(frame_of):
    frame = frame_of(noise())
    pointer = native._texture_address(frame)
    boxed = native.require().GpuConverter12(pointer, 64, 64, pad=(0.0, 0.0, 0.0))
    whole = (0, 0, WIDTH, HEIGHT)
    for targets, message in [(None, "needs 1"), ([], "needs 1"), ([(0, 0, 64, 64)] * 2, "needs 1"),
                             ([(1, 0, 64, 64)], "does not fit"), ([(0, 0, 64, 65)], "does not fit"),
                             ([(0, 0, 0, 64)], "does not fit")]:
        with pytest.raises(RuntimeError, match=message):
            boxed.process(pointer, crop=whole, targets=targets)
    with pytest.raises(RuntimeError, match="needs 0"):
        native.require().GpuConverter12(pointer, 64, 64).process(pointer, crop=whole, targets=[(0, 0, 64, 64)])


# -- and back --------------------------------------------------------------

def found(tensor, slot=0):
    """Where the mark is in the tensor, in tensor pixels, to a fraction of one: from
    the pixels of exactly its colour out to where half of it is left, which is where a
    filtered edge is. A real screen has other pinks, further away."""
    image = tensor.numpy()[slot].astype(np.float64)
    marked = np.clip((image[0] + image[2]) / 2 - image[1], 0, 1)
    rows, columns = np.nonzero(marked > 0.99)

    def ends(line, first, last):
        while first and line[first - 1] >= 0.5:
            first -= 1
        while last + 1 < len(line) and line[last + 1] >= 0.5:
            last += 1
        before = line[first - 1] if first else 0.0
        after = line[last + 1] if last + 1 < len(line) else 0.0
        return (first - (line[first] - 0.5) / (line[first] - before) + 0.5,
                last + (line[last] - 0.5) / (line[last] - after) + 0.5)
    left, right = ends(marked[rows.min():rows.max() + 1].max(axis=0), columns.min(), columns.max())
    top, bottom = ends(marked[:, columns.min():columns.max() + 1].max(axis=1), rows.min(), rows.max())
    return [left, top, right, bottom]


@pytest.mark.parametrize("fit", ["letterbox", "stretch"])
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("seed", range(4))
def test_a_mark_found_in_the_tensor_is_where_it_was_on_the_desktop(frame_of, fit, rotation, seed):
    """Drawn on a desktop, stored as that display stores it, converted, found, mapped
    back. The storing is the replay source's, which the capture tests rely on."""
    rng = np.random.default_rng([seed, rotation])
    surface_size = (260, 180)
    stored = np.zeros((180, 260, 4), np.uint8)
    stored[..., 3] = 255
    desktop = as_desktop(stored, rotation).copy()
    height, width = desktop.shape[:2]
    left, top = int(rng.integers(20, width - 60)), int(rng.integers(20, height - 60))
    box = left, top, left + int(rng.integers(12, 40)), top + int(rng.integers(12, 40))
    desktop[box[1]:box[3], box[0]:box[2], :3] = MARK
    image = np.rot90(desktop, k=rotation // 90)
    assert image.shape == stored.shape and np.array_equal(as_desktop(image, rotation), desktop)

    origin = int(rng.integers(-3000, 3000)), int(rng.integers(-2000, 2000))
    frame = frame_of(image, region=(0, 0, width, height), rotation=rotation, surface=Surface(*origin, *surface_size, rotation))
    options = dict(crop=(max(0, left - 15), max(0, top - 9), min(width, box[2] + 30), min(height, box[3] + 5)))
    tensor = rapidshot.GpuConverter(frame, (320, 288), fit=fit, **options).process(frame)
    mapped = tensor.to_screen([found(tensor)])[0]
    expected = np.add(box, origin * 2)
    assert np.abs(mapped - expected).max() <= 1.0, (mapped, expected)


def test_regions_and_batches_map_back(frame_of):
    """A camera's region, and several crops of it, each with a mark of its own."""
    image = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    marks = [(60, 50, 80, 66), (150, 90, 163, 120), (230, 140, 260, 150)]
    for left, top, right, bottom in marks:
        image[top:bottom, left:right, :3] = MARK
    region = (40, 30, 300, 180)
    frame = frame_of(image, region=region, surface=Surface(-1920, 200, WIDTH, HEIGHT))
    crops = [(5, 5, 60, 50), (100, 40, 130, 110), (180, 100, 260, 130)]
    tensor = rapidshot.GpuConverter(frame, (128, 96), batch=3, fit="letterbox").process(frame, regions=crops)
    for slot, mark in enumerate(marks):
        mapped = tensor.to_screen([found(tensor, slot)], slot)[0]
        assert np.abs(mapped - np.add(mark, (-1920, 200) * 2)).max() <= 1.0
    with pytest.raises(ValueError, match="holds 3 regions; say with index="):
        tensor.to_screen([[0, 0, 1, 1]])


def test_geometry_outlasts_the_next_frame(frame_of):
    frame = frame_of(noise(), surface=Surface(0, 0, WIDTH, HEIGHT))
    converter = rapidshot.GpuConverter(frame, (100, 100), fit="letterbox")
    tensor = converter.process(frame, crop=(0, 0, 100, 100))
    kept, box = tensor.geometry[0], [[10, 10, 20, 20]]
    converter.process(frame, crop=(100, 50, 300, 150))
    assert kept.to_screen(box).tolist() == [[10, 10, 20, 20]]
    assert tensor.to_screen(box, clip=False).tolist() == [[120, 20, 140, 40]]
    assert tensor.to_screen(box).tolist() == [[120, 50, 140, 50]]       # all of it in the padding


def test_a_refused_call_leaves_the_geometry_of_the_last_result(frame_of):
    frame = frame_of(noise(), surface=Surface(0, 0, WIDTH, HEIGHT))
    converter = rapidshot.GpuConverter(frame, (100, 100), fit="letterbox")
    tensor = converter.process(frame, crop=(0, 0, 50, 50))
    kept = tensor.geometry
    with pytest.raises(ValueError):
        converter.process(frame, crop=(0, 0, 5000, 50))
    assert tensor.geometry == kept


def test_layouts_agree_with_the_reference_for_every_shape():
    rng = np.random.default_rng(3)
    for _ in range(3000):
        w, h, ow, oh = (int(v) for v in rng.integers(1, 5000, 4))
        x, y, tw, th = letterbox_target((w, h), (ow, oh))
        assert 0 <= x and 0 <= y and tw >= 1 and th >= 1 and x + tw <= ow and y + th <= oh
        assert tw == ow or th == oh
        assert 0 <= (ow - tw - x) - x <= 1 and 0 <= (oh - th - y) - y <= 1
