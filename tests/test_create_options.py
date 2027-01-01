"""The forms of create()'s options that stay in 3.0, against the ones they replace:
``source=`` for ``device_idx``/``output_idx``, ``output_memory=`` for ``nvidia_gpu``."""
import re
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import ConfigurationError, Monitor, UnavailableError  # noqa: E402

from _replay import pipeline  # noqa: E402,F401
from test_cupy_processor_paths import NumpyAsCupy  # noqa: E402
from test_factory_paths import FakeDevice, FakeOutput, factory_over  # noqa: E402


@pytest.fixture
def factory(monkeypatch):
    """Two adapters with three displays, the primary one on the second adapter."""
    from rapidshot import planner

    monkeypatch.setattr(planner, "cached_backend", lambda *_: None)
    outputs = [[FakeOutput("A"), FakeOutput("B", (1080, 1920), 90, at=(-1080, 0))], [FakeOutput("C", at=(1920, 0))]]
    made = factory_over(monkeypatch, [FakeDevice("one"), FakeDevice("two")], outputs,
                        metadata={"A": (None, False), "B": (None, False), "C": (None, True)})
    made.release_all = lambda: [camera.release() for camera in made._screencapture_instances.values()]
    return made


def cupy(monkeypatch, count=1, **missing):
    """A CuPy that finds ``count`` devices, or raises what ``count`` is."""
    def devices():
        if isinstance(count, Exception):
            raise count
        return count

    module = NumpyAsCupy()
    module.cuda = SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=devices))
    monkeypatch.setitem(sys.modules, "cupy", module)


# --------------------------------------------------------------------------
# source=
# --------------------------------------------------------------------------

@pytest.mark.old_form
def test_each_display_has_a_monitor_and_the_listing_names_it(factory):
    lines = factory.output_info().splitlines()
    assert len(lines) == 3
    for line in lines:
        device, output, number = map(int, re.fullmatch(r"Device\[(\d)] Output\[(\d)]: .* Source:Monitor\((\d)\)", line).groups())
        old = factory.create(device_idx=device, output_idx=output)
        assert factory.create(source=Monitor(number)) is old, "the same display, so the same camera"
        assert old.kwargs["output"] is factory.outputs[device][output]
        assert f"Resolution:{old.kwargs['output'].resolution}" in line


def test_monitor_is_the_primary_display_on_any_adapter(factory):
    assert factory.create(source=Monitor()).kwargs["output"].devicename == "C"
    assert factory.create().kwargs["output"].devicename == "A", "2.x looks at the first adapter only"


def test_a_source_and_indices_do_not_mix(factory):
    for indices in ({"device_idx": 1}, {"output_idx": 0}):
        with pytest.raises(ConfigurationError, match="names the display"):
            factory.create(source=Monitor(1), **indices)


def test_the_listing_on_this_pc():
    try:
        lines = rapidshot.output_info().splitlines()
    except rapidshot.RapidshotError as error:
        pytest.skip(f"no display here: {error}")
    for number, line in enumerate(lines):
        assert line.endswith(f"Source:Monitor({number})")
        camera = rapidshot.create(source=Monitor(number))
        try:
            assert f"Resolution:{camera._output.resolution}" in line
            assert "Position:({}, {})".format(*camera._output.screen_origin()) in line
        finally:
            camera.release()


# --------------------------------------------------------------------------
# output_memory=
# --------------------------------------------------------------------------

@pytest.mark.old_form
def test_both_forms_ask_for_the_same_camera(factory, monkeypatch):
    cupy(monkeypatch)
    camera = factory.create(output_memory="gpu")
    assert camera.kwargs["nvidia_gpu"] is True
    assert factory.create(nvidia_gpu=True) is camera
    for other in ({}, {"output_memory": "cpu"}, {"nvidia_gpu": False}):
        with pytest.raises(ConfigurationError, match=r"output_memory='gpu' \(asked for 'cpu'\)"):
            factory.create(**other)
    camera.release()
    camera = factory.create(output_memory="cpu")
    assert camera.kwargs["nvidia_gpu"] is False
    assert factory.create() is camera


@pytest.mark.parametrize("count, why", [(0, "no CUDA device"), (OSError("no driver"), "no driver")])
@pytest.mark.old_form
def test_it_raises_where_the_old_form_gives_something_else(factory, monkeypatch, count, why):
    cupy(monkeypatch, count)
    with pytest.raises(UnavailableError, match=why) as caught:
        factory.create(output_memory="gpu")
    assert "GpuConverter" in str(caught.value), "what works on any GPU"
    monkeypatch.setitem(sys.modules, "cupy", None)          # not installed
    with pytest.raises(UnavailableError, match="need CuPy and an NVIDIA GPU"):
        factory.create(output_memory="gpu")
    assert not factory._screencapture_instances
    assert factory.create(nvidia_gpu=True).kwargs["nvidia_gpu"] is False


def test_what_makes_no_sense(factory, monkeypatch):
    cupy(monkeypatch)
    for memory in ("gpu", "cpu"):
        with pytest.raises(ConfigurationError, match="replaces nvidia_gpu"):
            factory.create(output_memory=memory, nvidia_gpu=True)
    for memory in ("cuda", "GPU", True, ""):
        with pytest.raises(ConfigurationError, match="'cpu' or 'gpu'"):
            factory.create(output_memory=memory)


def test_a_recording_takes_it_too(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    played = []
    monkeypatch.setattr(rapidshot, "_play", lambda source, **options: played.append(options))
    source = rapidshot.Recording("any.rsrec")
    rapidshot.create(source=source, output_memory="cpu")
    assert played[0]["nvidia_gpu"] is False
    with pytest.raises(UnavailableError):
        rapidshot.create(source=source, output_memory="gpu")
    cupy(monkeypatch)
    rapidshot.create(source=source, output_memory="gpu")
    assert played[1]["nvidia_gpu"] is True


def test_the_camera_says_where_its_pixels_are(pipeline, monkeypatch):  # noqa: F811
    from rapidshot import capture

    assert pipeline()[0].output_memory == "cpu"
    monkeypatch.setattr(capture, "cupy_available", lambda: False)
    assert pipeline(nvidia_gpu=True)[0].output_memory == "cpu", "it fell back"
    monkeypatch.setattr(rapidshot.ScreenCapture, "nvidia_gpu", True, raising=False)
    assert object.__new__(rapidshot.ScreenCapture).output_memory == "gpu"


def test_the_pixels_are_there():
    """On a PC with CuPy and an NVIDIA GPU."""
    module = pytest.importorskip("cupy", reason="CuPy not installed")
    try:
        camera = rapidshot.create(source=Monitor(), output_memory="gpu")
    except UnavailableError as error:
        pytest.skip(str(error))
    try:
        assert camera.output_memory == "gpu"
        image = camera.grab(now=True)
        assert isinstance(getattr(image, "array", image), module.ndarray)
    finally:
        camera.release()
