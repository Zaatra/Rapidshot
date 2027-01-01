"""What 3.0 removes or changes says so in 2.13, at the caller's line, with what to write instead."""
import inspect
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
import rapidshot.dxcam_compat as dxcam  # noqa: E402
from rapidshot import ConfigurationError, Monitor, native, planner  # noqa: E402

from _replay import Timeline, pipeline, replay  # noqa: E402,F401
from conftest import first_image  # noqa: E402
from test_create_options import cupy, factory  # noqa: E402,F401
from test_factory_paths import FakeDevice, FakeOutput, factory_over  # noqa: E402


@pytest.fixture
def heard():
    """What was said since the last call, as [(category, text)]. Each has to blame this file."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        def since():
            said = [(w.category, str(w.message)) for w in caught if "RapidShot" in str(w.message)]
            assert all(w.filename == __file__ for w in caught if "RapidShot" in str(w.message))
            caught.clear()
            return said

        yield since


@pytest.fixture(params=["create", "factory"])
def create(request, monkeypatch, factory):  # noqa: F811
    monkeypatch.setattr(rapidshot, "get_factory", lambda: factory)
    return rapidshot.create if request.param == "create" else factory.create


# --------------------------------------------------------------------------
# create()
# --------------------------------------------------------------------------

@pytest.mark.parametrize("old, new", [
    (dict(device_idx=0), "source=rapidshot.Monitor(0)"),
    (dict(output_idx=0), "source=rapidshot.Monitor(0)"),
    (dict(output_idx=1), "source=rapidshot.Monitor(1)"),
    (dict(device_idx=1), "source=rapidshot.Monitor()"),             # the primary, wherever it goes
    (dict(device_idx=1, output_idx=None), "source=rapidshot.Monitor()"),
    (dict(device_idx=1, output_idx=0), "source=rapidshot.Monitor(2)"),
    (dict(output_idx=1, nvidia_gpu=True), 'source=rapidshot.Monitor(1), output_memory="gpu"'),
    (dict(source=Monitor(1), nvidia_gpu=True), 'output_memory="gpu"'),
])
def test_what_the_warning_names_gives_the_same_camera(monkeypatch, heard, create, factory, old, new):  # noqa: F811
    cupy(monkeypatch)
    camera = create(**old, output_color="BGR")
    ((category, text),) = heard()
    assert category is DeprecationWarning
    for name, value in old.items():
        assert name == "source" or value is None or f"{name}={value}" in text
    assert re.search(r"Use create\((.*?)\), and", text).group(1) == new
    options = eval(f"dict({new})", {"rapidshot": rapidshot})
    options.setdefault("source", old.get("source"))
    assert create(**options, output_color="BGR") is camera
    assert heard() == []


def test_given_by_position(heard, create, factory):  # noqa: F811
    assert create(0, 1, None, "BGR").kwargs["output"].devicename == "B"
    ((_, text),) = heard()
    assert "device_idx=0, output_idx=1." in text and "Monitor(1)" in text and "give other options by name" in text


@pytest.mark.parametrize("old", [dict(nvidia_gpu=False), dict(prefer_integrated=False),
                                 dict(nvidia_gpu=False, prefer_integrated=False), dict(source=Monitor(1), device_idx=0)])
def test_an_option_that_did_nothing_still_has_to_go(heard, create, old):
    options = {"source": Monitor(), **old}
    camera = create(**options)
    ((category, text),) = heard()
    assert category is DeprecationWarning and ("Leave it out." if len(old) == 1 or "source" in old else "Leave them out.") in text
    assert create(source=options["source"]) is camera


def test_prefer_integrated_names_the_display_it_chose(monkeypatch, heard):
    made = factory_over(monkeypatch, [FakeDevice("NVIDIA"), FakeDevice("Intel")], [[FakeOutput("A")], [FakeOutput("B")]],
                        metadata={"A": (None, True), "B": (None, False)})
    monkeypatch.setattr(planner, "cached_backend", lambda *_: None)
    camera = made.create(prefer_integrated=True)
    assert camera.kwargs["output"].devicename == "B"
    ((_, text),) = heard()
    assert "create(source=rapidshot.Monitor(1))" in text and "no successor" in text


@pytest.mark.parametrize("measured, backend, added", [("wgc", "auto", True), ("dxgi", "auto", False),
                                                      (None, "auto", False), ("wgc", "dxgi", False)])
def test_a_source_would_also_follow_what_was_measured(monkeypatch, heard, factory, measured, backend, added):  # noqa: F811
    monkeypatch.setattr(planner, "cached_backend", lambda *_: measured)
    factory.create(output_idx=1, backend=backend)
    ((_, text),) = heard()
    assert ('backend="dxgi"' in text) is added


def test_plain_create_where_3_0_takes_another_display(heard, create):
    camera = create()
    ((category, text),) = heard()
    assert category is FutureWarning and "the primary one, Monitor(2)" in text
    assert "create(source=rapidshot.Monitor(0))" in text and create(source=Monitor(0)) is camera


def test_the_forms_that_stay_say_nothing(monkeypatch, heard, factory):  # noqa: F811
    cupy(monkeypatch)
    factory.create(source=Monitor(), output_memory="gpu", pool_output=False, output_color="BGR")
    factory.create(source=Monitor(0), output_memory="cpu", region=(0, 0, 9, 9), timeout_ms=0, backend="dxgi")
    factory.output_metadata = {"A": (None, True)}
    factory.create(source=Monitor(1))
    factory.release_all()
    factory.create()                                                  # A is the primary one now
    factory.output_metadata = {}
    factory.release_all()
    factory.create()
    assert heard() == []


def test_as_an_error_it_comes_before_there_is_a_camera(factory):  # noqa: F811
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(DeprecationWarning):
            factory.create(output_idx=1)
    assert not factory._screencapture_instances


def test_a_wrong_index_is_an_error_and_no_warning(heard, create):
    for wrong in (dict(device_idx=2), dict(device_idx=-1), dict(output_idx=2), dict(output_idx=-1)):
        with pytest.raises(rapidshot.RapidshotError, match="Invalid"):
            create(**wrong)
    with pytest.raises(ConfigurationError, match="names the display"):
        create(source=Monitor(), output_idx=0)
    assert heard() == []


def test_a_recording(tmp_path, heard, replay):  # noqa: F811
    camera, _ = replay(Timeline())
    path = tmp_path / "a.rsrec"
    with camera.record(path):
        camera.grab().release()
    rapidshot.create(source=rapidshot.Recording(path)).release()
    assert heard() == []
    rapidshot.create(source=rapidshot.Recording(path), nvidia_gpu=False).release()
    ((_, text),) = heard()
    assert "nvidia_gpu=False. Leave it out." in text


# --------------------------------------------------------------------------
# two histories
# --------------------------------------------------------------------------

def test_mixing_the_two_change_calls(replay, heard):  # noqa: F811
    timeline = Timeline()
    for at in range(10, 100, 10):
        timeline.draw(at, (3, 3, 50, 50))
    camera, player = replay(timeline, output_color="BGRA", pool_size_frames=4)
    calls = [camera.grab_tiles, camera.grab_tiles, camera.grab_with_changes, camera.grab_tiles, camera.grab_with_changes]
    said = []
    for number, call in enumerate(calls):
        player.skip_to(10 * number + 5)
        call().release()
        said.append(heard())
    assert [len(one) for one in said] == [0, 0, 1, 0, 0]
    assert said[2][0][0] is FutureWarning and "track_changes()" in said[2][0][1]


def test_what_it_suggests_says_nothing(replay, heard):  # noqa: F811
    timeline = Timeline()
    timeline.draw(10, (3, 3, 50, 50))
    camera, player = replay(timeline, output_color="BGRA", pool_size_frames=4)
    tiles, whole = camera.track_changes(), camera.track_changes()
    for now in (5, 15):
        player.skip_to(now)
        for call in (tiles.grab_tiles, whole.grab_with_changes, tiles.grab_with_changes):
            image = call()
            if image is not None:
                image.release()
    assert heard() == []


# --------------------------------------------------------------------------
# the preprocessors, and DXcam's interface
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["GpuPreprocessor", "GpuPreprocessor12"])
def test_the_old_preprocessors(monkeypatch, heard, name):
    made = []
    monkeypatch.setattr(native, "require", lambda: SimpleNamespace(**{name: lambda *args: made.append(args)}))
    monkeypatch.setattr(native, "_texture_address", lambda frame: 7)
    getattr(native, name)(object(), 640, 480)
    ((category, text),) = heard()
    assert made == [(7, 640, 480)] and category is DeprecationWarning
    assert f"removes {name}. Use rapidshot.GpuConverter(frame, size=(640, 480))" in text
    assert {"size", "sampling", "normalize", "mean", "std"} <= set(inspect.signature(rapidshot.GpuConverter).parameters)


def test_a_dxcam_program_cannot_change_rapidshots_options(monkeypatch, heard, factory):  # noqa: F811
    monkeypatch.setattr(rapidshot, "get_factory", lambda: factory)
    for place, name in (((), "A"), ((0, 1), "B"), ((1,), "C"), ((1, 0), "C")):
        assert dxcam.create(*place).rapidshot_camera.kwargs["output"].devicename == name
    with pytest.raises(rapidshot.RapidshotError, match="Invalid output index"):
        dxcam.create(0, 5)
    assert dxcam.create(source=Monitor(1)).rapidshot_camera.kwargs["output"].devicename == "B"
    assert heard() == []
    with pytest.raises(ConfigurationError, match="names the display"):
        dxcam.create(0, 1, source=Monitor(1))


def test_live(heard):
    """The whole way on a real display."""
    try:
        camera = rapidshot.create(source=Monitor(), output_color="BGRA")
    except rapidshot.RapidshotError as error:
        pytest.skip(f"no capture here: {error}")
    try:
        image = first_image(camera)
        assert np.asarray(getattr(image, "array", image)).ndim == 3
    finally:
        camera.release()
    assert heard() == []
