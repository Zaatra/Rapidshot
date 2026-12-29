"""TensorGeometry and the arguments around letterboxing. Arithmetic and fakes: this
needs neither the native extension nor a screen."""
import types

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from rapidshot import GpuConverter, native  # noqa: E402
from rapidshot.capture import ScreenCapture  # noqa: E402
from rapidshot.geometry import Surface, TensorGeometry  # noqa: E402
from test_converter_paths import FakeImpl, ext, frame  # noqa: E402,F401

DISPLAY = Surface(-1920, 40, 1920, 1080)


def geometry(**changes):
    return TensorGeometry(**{**dict(size=(640, 640), content=(0, 140, 640, 500), source=(0, 0, 1920, 1080),
                                    surface=DISPLAY), **changes})


def test_scale_and_padding():
    assert geometry().scale == (640 / 1920, 360 / 1080)
    assert geometry().padding == (0, 140, 0, 140)
    assert geometry(size=(641, 641), content=(0, 140, 641, 500)).padding == (0, 140, 0, 141)


def test_a_box_goes_back_to_the_desktop():
    assert geometry().to_screen([[64, 176, 128, 212]]).tolist() == [[-1728, 148, -1536, 256]]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotation_undoes_what_capture_does(rotation):
    """region_to_memory_region() takes a desktop region to the texture; a tensor of
    exactly that part of the texture must come back to the region."""
    texture = (1920, 1080)
    desktop = texture if rotation in (0, 180) else texture[::-1]
    output = types.SimpleNamespace(rotation_angle=rotation, surface_size=texture)
    rng = np.random.default_rng(rotation)
    for _ in range(300):
        left, top = int(rng.integers(desktop[0] - 1)), int(rng.integers(desktop[1] - 1))
        region = left, top, int(rng.integers(left + 1, desktop[0] + 1)), int(rng.integers(top + 1, desktop[1] + 1))
        source = ScreenCapture.region_to_memory_region(None, region, rotation, output)
        made = geometry(source=source, surface=Surface(300, -70, *texture, rotation))
        assert np.allclose(made.to_screen([list(made.content)])[0], np.add(region, (300, -70) * 2), atol=1e-6)


def test_boxes_are_cut_off_where_the_picture_ends():
    whole = [[-1920, 40, 0, 1120]]
    assert geometry().to_screen([[-50, 0, 900, 640]]).tolist() == whole
    assert geometry().to_screen([[-50, 0, 900, 640]], clip=False).tolist() == [[-2070, -380, 780, 1540]]
    padding_only = geometry().to_screen([[10, 0, 20, 100]])[0]
    assert padding_only[1] == padding_only[3] == 40


def test_other_columns_shapes_and_the_input_are_left_alone():
    given = np.array([[[64, 176, 128, 212, 0.25, 7]]], np.float32)
    before = given.copy()
    out = geometry().to_screen(given)
    assert out.dtype == np.float32 and out.shape == given.shape
    assert out[0, 0].tolist() == [-1728, 148, -1536, 256, 0.25, 7]
    assert np.array_equal(given, before)
    assert geometry().to_screen([64, 176, 128, 212]).tolist() == [-1728, 148, -1536, 256]


@pytest.mark.parametrize("dtype,back", [(np.float16, np.float32), (np.int32, np.float64), (np.float64, np.float64)])
def test_the_result_can_hold_every_pixel(dtype, back):
    wide = geometry(size=(8, 8), content=(0, 0, 8, 8), source=(5001, 0, 5009, 8), surface=Surface(0, 0, 7680, 4320))
    out = wide.to_screen(np.array([[0, 0, 8, 8]], dtype))
    assert out.dtype == back and out.tolist() == [[5001, 0, 5009, 8]]


@pytest.mark.parametrize("nothing", [[], np.zeros((0, 4)), np.zeros((0, 6), np.float32)])
def test_nothing_found_is_nothing_on_the_screen(nothing):
    out = geometry().to_screen(nothing)
    assert out.shape == (0, 4 if len(np.shape(nothing)) == 1 else np.shape(nothing)[1])


@pytest.mark.parametrize("wrong", [[[1, 2, 3]], 5, [[]]])
def test_what_is_not_a_box_is_refused(wrong):
    with pytest.raises(ValueError, match="in the last dimension"):
        geometry().to_screen(wrong)


def test_an_unknown_place_is_an_error_and_not_a_guess():
    with pytest.raises(RuntimeError, match="does not say where on the desktop"):
        geometry(surface=None).to_screen([[0, 0, 1, 1]])


def test_torch_tensors_stay_torch_tensors():
    torch = pytest.importorskip("torch", reason="Torch not installed")
    for dtype, back in [(torch.float32, torch.float32), (torch.float16, torch.float32),
                        (torch.int64, torch.float32), (torch.float64, torch.float64)]:
        given = torch.tensor([[64, 176, 128, 212, 1, 7]], dtype=dtype)
        out = geometry().to_screen(given)
        assert out.dtype == back and out.tolist() == [[-1728, 148, -1536, 256, 1, 7]]
        assert given.tolist() == [[64, 176, 128, 212, 1, 7]]
        assert geometry().to_screen(torch.tensor([[-50, 0, 900, 640]], dtype=dtype)).tolist() == [[-1920, 40, 0, 1120]]
    if torch.cuda.is_available():
        assert geometry().to_screen(torch.zeros((3, 6), device="cuda")).device.type == "cuda"


def test_cupy_arrays_stay_on_the_gpu():
    cp = pytest.importorskip("cupy", reason="CuPy not installed")
    out = geometry().to_screen(cp.array([[64, 176, 128, 212, 1]], cp.float16))
    assert isinstance(out, cp.ndarray) and out.dtype == cp.float32
    assert out.get().tolist() == [[-1728, 148, -1536, 256, 1]]


# -- the converter's arguments ---------------------------------------------

def test_the_native_converter_is_told_only_what_it_needs(ext):  # noqa: F811
    plain = GpuConverter(frame(), (64, 64))
    plain.process(frame())
    assert "pad" not in plain._impl.args and "targets" not in plain._impl.calls[0]     # 0.5 to 0.7 go on working
    boxed = GpuConverter(frame(), (64, 64), fit="letterbox", pad_color=(255, 51, 0))
    boxed.process(frame())
    assert boxed._impl.args["pad"] == (1.0, 0.2, 0.0)
    assert boxed._impl.calls[0]["targets"] == [(0, 16, 64, 32)]
    assert (plain.fit, boxed.fit) == ("stretch", "letterbox")


@pytest.mark.parametrize("options,pad", [({}, 114), ({"dtype": "uint8", "layout": "nhwc"}, 114),
                                         ({"pixel_format": "nv12"}, 0), ({"pixel_format": "nv12", "pad_color": 9}, 9)])
def test_default_padding(ext, options, pad):  # noqa: F811
    assert GpuConverter(frame(), (64, 64), fit="letterbox", **options)._impl.args["pad"] == (pad / 255,) * 3


@pytest.mark.parametrize("options,message", [
    ({"fit": "crop"}, "fit must be one of"),
    ({"pad_color": 0}, "pad_color needs fit='letterbox'"),
    ({"fit": "letterbox", "pad_color": 256}, "each 0 to 255"),
    ({"fit": "letterbox", "pad_color": -1}, "each 0 to 255"),
    ({"fit": "letterbox", "pad_color": float("nan")}, "each 0 to 255"),
    ({"fit": "letterbox", "pad_color": (1, 2)}, "each 0 to 255"),
    ({"fit": "letterbox", "pad_color": "grey"}, "each 0 to 255"),
])
def test_wrong_arguments_are_refused(ext, options, message):  # noqa: F811
    with pytest.raises(ValueError, match=message):
        GpuConverter(frame(), (64, 64), **options)


def test_an_older_extension_is_named(ext, monkeypatch):  # noqa: F811
    class Older(FakeImpl):
        def __init__(self, texture, width, height, *, sampling, dtype, matrix, full_range, batch, layout):
            super().__init__(texture, width, height, sampling=sampling, dtype=dtype, matrix=matrix,
                             full_range=full_range, batch=batch, layout=layout)
    ext.GpuConverter12 = Older
    monkeypatch.setattr(native, "extension_version", lambda: "0.7.0")
    GpuConverter(frame(), (64, 64))
    with pytest.raises(RuntimeError, match=r"requires rapidshot-native >= 0\.8\.0; the installed extension is 0\.7\.0"):
        GpuConverter(frame(), (64, 64), fit="letterbox")


def test_a_failed_dispatch_keeps_the_geometry_of_what_is_in_the_buffer(ext):  # noqa: F811
    converter = GpuConverter(frame(), (64, 64), fit="letterbox")
    tensor = converter.process(frame(), crop=(0, 0, 10, 10))
    kept = tensor.geometry
    converter._impl.fail = RuntimeError("device removed")
    with pytest.raises(RuntimeError, match="device removed"):
        converter.process(frame(), crop=(0, 0, 50, 20))
    assert tensor.geometry == kept


def test_there_is_no_geometry_before_the_first_frame(ext):  # noqa: F811
    converter = GpuConverter(frame(), (64, 64))
    with pytest.raises(RuntimeError, match="call process"):
        converter._tensor.to_screen([[0, 0, 1, 1]])


def test_a_rotated_frame_from_an_extension_that_does_not_turn_it(ext):  # noqa: F811
    """The tensor is unrotated then, and to_screen() turns the boxes instead."""
    class Older(FakeImpl):
        def process(self, texture, scale, bias, bgr, *, source_id=0, crop=None, regions=None):
            super().process(texture, scale, bias, bgr, source_id=source_id, crop=crop, regions=regions)
    ext.GpuConverter12 = Older
    converter = GpuConverter(frame(), (64, 64))
    turned = frame(region=(0, 0, 100, 200), rotation=90)
    with pytest.warns(RuntimeWarning, match="cannot turn"):
        converter.process(turned)
    with pytest.raises(RuntimeError, match="how large the surface is"):
        converter._tensor.geometry
    turned._surface = Surface(10, 20, 200, 100, 90)
    converter.process(turned)
    assert converter._tensor.to_screen([[0, 0, 32, 64]]).tolist() == [[10, 20, 110, 120]]


def test_upright():
    assert Surface(1, 2, 30, 40, 90).upright() == Surface(1, 2, 30, 40, 270).upright() == Surface(1, 2, 40, 30)
    assert Surface(1, 2, 30, 40, 180).upright() == Surface(1, 2, 30, 40)
