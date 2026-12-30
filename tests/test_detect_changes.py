"""GpuConverter(detect_changes=True): is this tensor another than the last?

The answer is the GPU's. What it is held against is the tensors themselves, read back.
"""
import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import converter as converter_module  # noqa: E402
from rapidshot import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or not hasattr(native.require().GpuConverter12, "changed"),
    reason="native extension not built, or without change detection")

from test_frame_bus import Screen, SharedFrameBus, bus, screen  # noqa: E402,F401
from test_letterbox import frame_of, noise  # noqa: E402,F401


@pytest.fixture
def screen_of(frame_of):  # noqa: F811
    """A converter's answers for a picture that is drawn on."""
    from rapidshot.frame import Frame

    def make(image, size, **options):
        height, width = image.shape[:2]
        texture = native.require().TestTexture(width, height, image.tobytes(), shared=True, keyed_mutex=False,
                                               unkeyed=True)
        from rapidshot.frame_bus import _texture_at

        def frame():
            texture.update(image.tobytes())
            return Frame(texture=_texture_at(texture.pointer), on_release=lambda: None,
                         region=(0, 0, width, height), rotation_angle=0, source_id=1)
        converter = rapidshot.GpuConverter(frame(), size, detect_changes=True, **options)
        return lambda **how: converter.process(frame(), **how)
    return make


FORMATS = [dict(dtype="float32"), dict(dtype="float16"), dict(dtype="float32", normalize="imagenet"),
           dict(dtype="uint8", layout="nhwc"), dict(pixel_format="nv12"), dict(dtype="float16", fit="letterbox")]


@pytest.mark.parametrize("options", FORMATS, ids=lambda o: "-".join(map(str, o.values())))
def test_the_answer_is_that_of_a_comparison_on_the_cpu(screen_of, options):
    image, rng, last, answers = noise(), np.random.default_rng(1), None, set()
    process = screen_of(image, (320, 200), sampling="nearest", **options)
    for number in range(40):
        if number % 2:
            y, x, channel = rng.integers(200), rng.integers(320), rng.integers(4)     # alpha is in no tensor
            image[y, x, channel] ^= 1 << rng.integers(8)
        tensor = process()
        now = tensor.numpy().tobytes()
        assert tensor.changed == (now != last), number
        answers.add(tensor.changed)
        last = now
    assert answers == {True, False}


@pytest.mark.parametrize("size", [(1, 1), (2, 3), (5, 1), (64, 4), (67, 41)])
def test_a_difference_in_the_last_byte_is_seen(screen_of, size):
    """Sizes that are no multiple of what one thread of the shader compares."""
    image = noise(*size)
    process = screen_of(image, size, dtype="uint8", layout="nhwc", sampling="nearest")
    assert process().changed and not process().changed
    image[-1, -1, 0] ^= 1
    assert process().changed and not process().changed


def test_the_first_tensor_is_a_change_even_if_it_is_all_zeros(screen_of):
    process = screen_of(np.zeros((20, 20, 4), np.uint8), (20, 20))
    assert process().changed
    assert not process().changed


def test_only_the_crop_counts(screen_of):
    image = noise()
    process = screen_of(image, (100, 100), crop=(0, 0, 100, 100))
    process()
    image[150:, 200:] = 0
    assert not process().changed
    image[:10, :10] = 0
    assert process().changed


def test_another_number_of_regions_is_a_change(screen_of):
    """What the slots beyond hold is what they held before."""
    a, b = (0, 0, 50, 50), (100, 100, 150, 150)
    process = screen_of(noise(), (50, 50), batch=2)
    process(regions=[a, b])
    assert not process(regions=[a, b]).changed
    assert process(regions=[a]).changed
    assert not process(regions=[a]).changed
    assert process(regions=[a, b]).changed
    assert process(regions=[b, a]).changed


def test_asking_twice_gives_the_same_answer(screen_of):
    tensor = screen_of(noise(), (30, 30))()
    assert tensor.changed and tensor.changed


def test_nothing_is_compared_unless_asked_for(frame_of):  # noqa: F811
    frame = frame_of(noise())
    tensor = rapidshot.GpuConverter(frame, (30, 30)).process(frame)
    with pytest.raises(RuntimeError, match="detect_changes=True"):
        tensor.changed


def test_an_encoders_texture_is_refused(frame_of):  # noqa: F811
    with pytest.raises(ValueError, match="not the NV12 texture"):
        rapidshot.GpuConverter(frame_of(noise()), (320, 200), pixel_format="nv12", output="texture",
                               detect_changes=True)


def test_an_older_extension_is_named(frame_of, monkeypatch):  # noqa: F811
    monkeypatch.setattr(converter_module, "_takes_watch_changes", lambda converter: False)
    with pytest.raises(RuntimeError, match=r"rapidshot-native >= 0\.9\.0"):
        rapidshot.GpuConverter(frame_of(noise()), (30, 30), detect_changes=True)


def test_a_reader_of_a_shared_capture(bus, screen):  # noqa: F811
    tensors = bus.tensors((32, 32), detect_changes=True)
    answers = []
    for number in (1, 1, 2, 2, 2, 1):
        screen.show(number)
        assert bus._pump()
        answers.append(tensors.latest(1).changed)
    assert answers == [True, False, True, False, False, True]
