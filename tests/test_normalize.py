"""A mean and std per colour in GpuConverter, against the usual CPU recipe:
``(rgb / 255 - mean) / std``, with the numbers written out here again.
"""
import itertools

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from rapidshot import GpuConverter, native  # noqa: E402
from rapidshot.converter import _NORMALIZATIONS, _takes_letterbox  # noqa: E402
from test_converter_paths import FakeImpl, ext, frame  # noqa: E402,F401
from test_letterbox import FILTER_ERROR, frame_of, letterboxed, noise, resized  # noqa: E402,F401

needs_native = pytest.mark.skipif(
    not native.is_available() or not _takes_letterbox(native.require().GpuConverter12),
    reason="native extension not built, or without a scale per colour")

IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def usual(rgb, mean, std, top=1.0):
    """rgb: 0..255, (H, W, 3)"""
    return (rgb * (top / 255.0) - np.asarray(mean)) / np.asarray(std)


# -- the numbers -----------------------------------------------------------

@needs_native
@pytest.mark.parametrize("dtype,layout,bgr,preset", list(itertools.product(
    ["float32", "float16"], ["nchw", "nhwc"], [False, True], ["imagenet", "clip"])))
def test_presets_are_the_usual_preprocessing(frame_of, dtype, layout, bgr, preset):  # noqa: F811
    """The size of the source, so that nothing is resized and the reference is exact."""
    image = noise(160, 96)
    source = frame_of(image)
    got = GpuConverter(source, (160, 96), dtype=dtype, layout=layout, bgr=bgr, normalize=preset,
                       sampling="nearest").process(source).numpy()[0]
    got = got if layout == "nhwc" else got.transpose(1, 2, 0)
    expected = usual(image[..., 2::-1].astype(np.float64), *(IMAGENET if preset == "imagenet" else CLIP))
    expected = expected[..., ::-1] if bgr else expected
    # float16 has 11 bits: up to 2**-10 between the values from 2 to 4, and half of
    # that when rounded. D3D may also round towards zero.
    assert np.abs(got - expected).max() <= (2e-6 if dtype == "float32" else 2 ** -9)


@needs_native
@pytest.mark.parametrize("fit", ["stretch", "letterbox"])
def test_resized_and_padded_first_then_normalised(frame_of, fit):  # noqa: F811
    image, size = noise(), (224, 224)
    source = frame_of(image)
    got = GpuConverter(source, size, normalize="imagenet", fit=fit).process(source).numpy()[0].transpose(1, 2, 0)
    rgb = letterboxed(image, size) if fit == "letterbox" else resized(image[..., 2::-1], *size)
    assert (np.abs(got - usual(rgb, *IMAGENET)) * IMAGENET[1]).max() <= FILTER_ERROR / 255


@needs_native
def test_every_region_of_a_batch(frame_of):  # noqa: F811
    image = noise()
    source = frame_of(image)
    regions = [(0, 0, 64, 64), (100, 20, 164, 84), (250, 130, 314, 194)]
    got = GpuConverter(source, (64, 64), batch=3, normalize="clip", sampling="nearest").process(source, regions=regions).numpy()
    for slot, (left, top, right, bottom) in enumerate(regions):
        expected = usual(image[top:bottom, left:right, 2::-1].astype(np.float64), *CLIP)
        assert np.abs(got[slot].transpose(1, 2, 0) - expected).max() <= 2e-6


@needs_native
@pytest.mark.parametrize("normalize,mean,std", [
    (False, (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)),    # ImageNet as mmdetection has it
    (False, (123.675, 116.28, 103.53), None),
    (True, None, (0.2, 0.3, 0.4)),
    (True, 0.5, 0.5),
    (True, (0.1, 0.2, 0.3), 0.5),
])
def test_other_numbers(frame_of, normalize, mean, std):  # noqa: F811
    image = noise(64, 48)
    source = frame_of(image)
    got = GpuConverter(source, (64, 48), normalize=normalize, mean=mean, std=std,
                       sampling="nearest").process(source).numpy()[0].transpose(1, 2, 0)
    expected = usual(image[..., 2::-1].astype(np.float64), 0 if mean is None else mean, 1 if std is None else std,
                     top=1.0 if normalize else 255.0)
    assert np.abs(got - expected).max() <= np.abs(expected).max() * 1e-6


def test_torchvision_has_the_same_numbers():
    presets = pytest.importorskip("torchvision.transforms._presets", reason="torchvision not installed")
    weights = presets.ImageClassification(crop_size=224)
    assert (tuple(weights.mean), tuple(weights.std)) == IMAGENET


# -- the arguments ---------------------------------------------------------

def test_the_presets():
    assert _NORMALIZATIONS == {"imagenet": IMAGENET, "clip": CLIP}


@pytest.mark.parametrize("options,scale,bias", [
    ({}, 1.0, 0.0),
    ({"normalize": False}, 255.0, 0.0),
    ({"mean": 0.5, "std": 0.5}, 2.0, -1.0),
    ({"mean": (0.5, 0.5, 0.5), "std": np.full(3, 0.5)}, 2.0, -1.0),
])
def test_what_is_the_same_for_all_colours_is_one_number(ext, monkeypatch, options, scale, bias):  # noqa: F811
    """Which is all that extensions before 0.8.0 take."""
    import rapidshot.converter as module
    monkeypatch.setattr(module, "_takes_letterbox", lambda converter: False)
    converter = GpuConverter(frame(), (64, 64), **options)
    converter.process(frame())
    call = converter._impl.calls[0]
    assert (call["scale"], call["bias"]) == (scale, bias) and type(call["scale"]) is type(call["bias"]) is float


def test_an_older_extension_is_named(ext, monkeypatch):  # noqa: F811
    class Older(FakeImpl):
        def __init__(self, texture, width, height, *, sampling, dtype, matrix, full_range, batch, layout):
            super().__init__(texture, width, height, sampling=sampling, dtype=dtype, matrix=matrix,
                             full_range=full_range, batch=batch, layout=layout)
    ext.GpuConverter12 = Older
    monkeypatch.setattr(native, "extension_version", lambda: "0.7.0")
    with pytest.raises(RuntimeError, match=r"differ between the colours requires rapidshot-native >= 0\.8\.0; the "
                                           r"installed extension is 0\.7\.0"):
        GpuConverter(frame(), (64, 64), normalize="imagenet")


@pytest.mark.parametrize("options,message", [
    ({"normalize": "ImageNet"}, "one of .'imagenet', 'clip'.*got 'ImageNet'"),
    ({"normalize": "clip", "std": 1}, "has a mean and std of its own"),
    ({"normalize": "clip", "mean": 0}, "has a mean and std of its own"),
    ({"mean": (0.1, 0.2)}, "mean must be"),
    ({"mean": float("nan")}, "mean must be"),
    ({"mean": "grey"}, "mean must be"),
    ({"std": 0}, "std must be"),
    ({"std": (0.2, -0.2, 0.2)}, "std must be"),
    ({"std": float("inf")}, "std must be"),
    ({"mean": (123.675, 116.28, 103.53), "std": (58.395, 57.12, 57.375)}, "is for 0 to 255"),
    ({"normalize": False, "mean": (0.485, 0.456, 0.406)}, "is for 0 to 1"),
    ({"normalize": "clip", "dtype": "uint8", "layout": "nhwc"}, "no room for a mean and std"),
    ({"mean": 0.5, "dtype": "uint8", "layout": "nhwc"}, "no room for a mean and std"),
    ({"std": 0.5, "dtype": "uint8", "layout": "nhwc"}, "no room for a mean and std"),
    ({"normalize": "clip", "pixel_format": "nv12"}, "normalize does not apply"),
    ({"mean": 0.5, "std": 0.5, "pixel_format": "nv12"}, "mean, std does not apply"),
])
def test_wrong_arguments_are_refused(ext, options, message):  # noqa: F811
    with pytest.raises(ValueError, match=message):
        GpuConverter(frame(), (64, 64), **options)


def test_unbounded_light_can_have_any_mean(ext):  # noqa: F811
    """allow_linear passes scRGB through, where 1.0 is only 80 nits."""
    converter = GpuConverter(frame(), (64, 64), allow_linear=True, mean=2.5)
    assert converter._bias == -2.5
