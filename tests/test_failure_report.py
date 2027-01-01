"""A camera that will never have another image says so.

Until 3.0 its calls return None, the same as when nothing is new, and the first
one warns. With ``create(raise_on_failure=True)`` each raises.
"""
import threading
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import ConfigurationError, MisuseError, SourceGoneError, TensorStream  # noqa: E402
from rapidshot.frame_bus import SharedFrameBus  # noqa: E402
from rapidshot.util.errors import (  # noqa: E402
    CaptureFailedError, RapidShotReinitError, RapidShotSourceClosedError, StateError, StreamEndedError)

from rapidshot.util.failure import reported_here  # noqa: E402

from _replay import FakeDuplicator, Timeline, pipeline, replay, wait_until  # noqa: E402,F401
from conftest import first_image  # noqa: E402

GONE = "Window 0x1234 was closed."
ONE_SHOT = {
    "grab": lambda camera: camera.grab(),
    "grab_with_id": lambda camera: camera.grab(with_id=True)[0],
    "grab_view": lambda camera: camera.grab_view(),
    "grab_frame": lambda camera: camera.grab_frame(),
    "grab_with_changes": lambda camera: camera.grab_with_changes(),
    "grab_tiles": lambda camera: camera.grab_tiles(),
    "tracker.grab_tiles": lambda camera: camera.track_changes().grab_tiles(),
    "tracker.grab_with_changes": lambda camera: camera.track_changes().grab_with_changes(),
    "shot": lambda camera: camera.shot(np.empty((camera.height, camera.width, 4), np.uint8)) or None,
}
READERS = ["get_latest_frame", "get_next_frame", "get_latest_frame_buffer", "get_next_frame_buffer"]


def closed(pipeline, script=(), **options):  # noqa: F811
    """A camera whose window is closed after the steps of ``script``."""
    return pipeline(script=[*script, RapidShotSourceClosedError(GONE)], output_color="BGRA", **options)[0]


# --------------------------------------------------------------------------
# one call at a time
# --------------------------------------------------------------------------

@pytest.mark.parametrize("call", ONE_SHOT)
def test_a_call_raises_from_the_first_that_fails(pipeline, call):  # noqa: F811
    camera = closed(pipeline, raise_on_failure=True)
    for _ in range(3):
        with pytest.raises(RapidShotSourceClosedError, match=GONE) as caught:
            ONE_SHOT[call](camera)
        assert isinstance(caught.value, SourceGoneError)


@pytest.mark.parametrize("call", ONE_SHOT)
def test_or_it_warns_once_about_the_callers_line(pipeline, call):  # noqa: F811
    camera = closed(pipeline)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert [ONE_SHOT[call](camera) for _ in range(3)] == [None] * 3
    assert [warning.category for warning in seen] == [FutureWarning]
    assert seen[0].filename == __file__
    for part in (GONE, call.partition("_with_id")[0].rpartition(".")[2], "RapidShotSourceClosedError",
                 "raise_on_failure=True"):
        assert part in str(seen[0].message)


def test_the_warning_is_shown_without_any_setting():
    assert not issubclass(FutureWarning, DeprecationWarning), "Python hides those outside __main__"


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("step", ["idle", "timeout", RapidShotReinitError("access lost")], ids=str)
def test_what_passes_is_none_and_no_warning(pipeline, step, raises):  # noqa: F811
    camera, *_ = pipeline(script=["frame", step], output_color="BGRA", raise_on_failure=raises)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        camera.grab().release()
        for call in ("grab", "grab_view", "grab_frame"):
            assert ONE_SHOT[call](camera) is None


def test_a_rebuild_that_never_works(pipeline):  # noqa: F811
    camera, *_ = pipeline(script=["frame", RapidShotReinitError("access lost")], raise_on_failure=True)
    camera.grab().release()
    camera._waits_to_retry = True
    FakeDuplicator.construct_errors = [RapidShotReinitError("denied")] * 200
    nothing = 0
    with pytest.raises(CaptureFailedError, match="^Capture has failed for good: .*after 5 attempts"):
        for nothing in range(20):
            assert camera.grab() is None
    assert nothing, "each attempt before the last is not the end"


@pytest.mark.parametrize("call", ONE_SHOT)
def test_a_released_camera(pipeline, call):  # noqa: F811
    camera, *_ = pipeline(script=["frame"], output_color="BGRA", raise_on_failure=True)
    camera.release()
    with pytest.raises(MisuseError, match="released camera"):
        ONE_SHOT[call](camera)
    with pytest.raises(StateError, match=r"start\(\) called on a released camera"):
        camera.start()


def test_a_released_camera_stays_released(pipeline):  # noqa: F811
    """It used to open the display again, and keep it from the next camera."""
    camera, *_ = pipeline(script=["frame"], output_color="BGRA")
    camera.release()
    built = len(FakeDuplicator.built)
    with pytest.warns(FutureWarning, match="StateError"):
        assert ONE_SHOT["shot"](camera) is None
    camera._needs_reinit = True
    for call in ("grab", "grab_view", "grab_frame", "shot"):
        assert ONE_SHOT[call](camera) is None
    camera._on_output_change()
    camera.start()
    assert not camera.is_capturing and camera._capture_thread is None
    assert len(FakeDuplicator.built) == built
    with pytest.raises(StateError):
        camera._now(None)


# --------------------------------------------------------------------------
# streams
# --------------------------------------------------------------------------

def finished(camera):
    camera._capture_thread.join(5)
    assert not camera._capture_thread.is_alive()


@pytest.mark.parametrize("call", READERS)
def test_a_stream_hands_out_what_it_has_first(pipeline, call):  # noqa: F811
    camera = closed(pipeline, ["frame"] * 3, raise_on_failure=True, pool_size_frames=6)
    camera.start(policy="drop_oldest")
    finished(camera)
    assert getattr(camera, call)() is not None
    while camera._pooled_frames_deque:
        getattr(camera, call)()
    for _ in range(2):
        started = time.perf_counter()
        with pytest.raises(RapidShotSourceClosedError, match=GONE):
            getattr(camera, call)()
        assert time.perf_counter() - started < 0.5, "there is nothing to wait for"


def test_a_reader_that_waits_learns_it_at_once(pipeline):  # noqa: F811
    go = threading.Event()

    class Later(RapidShotSourceClosedError):
        pass

    camera, *_ = pipeline(script=["timeout"], raise_on_failure=True)
    camera.start()
    found = []

    def read():
        started = time.perf_counter()
        go.set()
        try:
            camera.get_latest_frame()
        except SourceGoneError:
            found.append(time.perf_counter() - started)

    reader = threading.Thread(target=read)
    reader.start()
    go.wait(5)
    FakeDuplicator.script = [Later(GONE)]
    reader.join(5)
    assert found and found[0] < 0.8


def test_an_old_reader_is_still_slowed_down(pipeline):  # noqa: F811
    camera = closed(pipeline)
    camera.start()
    finished(camera)
    started = time.perf_counter()
    with pytest.warns(FutureWarning, match=r"get_latest_frame\(\) returned None"):
        assert camera.get_latest_frame() is None
    assert time.perf_counter() - started > 0.9, "a loop that polls would use a whole core"


def test_starting_what_has_failed(pipeline):  # noqa: F811
    camera = closed(pipeline, raise_on_failure=True)
    with pytest.raises(SourceGoneError):
        camera.grab()
    with pytest.raises(SourceGoneError):
        camera.start()
    assert not camera.is_capturing


def test_after_stop_and_release_there_simply_is_no_frame(pipeline):  # noqa: F811
    camera, *_ = pipeline(script=["frame"], raise_on_failure=True)
    camera.start()
    camera.stop()
    assert camera.get_latest_frame() is None
    camera.release()
    assert camera.get_latest_frame() is None, "a reader thread may come a moment late"


def tiles(replay, **options):  # noqa: F811
    timeline = Timeline(64, 64)
    timeline.draw(1000, (0, 0, 8, 8))
    camera, player = replay(timeline, pool_size_frames=4, **options)
    player.start(tiles=True)
    player.play_to(50)
    return camera, player


def fail(camera, gone=True):
    camera._last_capture_error_message, camera._source_is_gone = GONE, gone
    camera._capture_permanently_failed = True
    finished(camera)


@pytest.mark.parametrize("call", ["get_latest_tiles", "get_next_tiles"])
@pytest.mark.parametrize("gone, error", [(True, RapidShotSourceClosedError), (False, CaptureFailedError)])
def test_tile_readers(replay, call, gone, error):  # noqa: F811
    camera, _ = tiles(replay, raise_on_failure=True)
    other = camera.add_reader()
    with other.get_latest_tiles():
        pass
    before = camera.wait_for_change(after=None)
    fail(camera, gone)
    with getattr(camera, call)() as frame:
        assert frame.changes.indices, "what was captured before is handed out first"
    errors = []
    for reader in (camera, other, other):
        started = time.perf_counter()
        with pytest.raises(error, match=GONE) as caught:
            getattr(reader, call)()
        assert time.perf_counter() - started < 0.5
        errors.append(caught.value)
    assert len({id(error) for error in errors}) == 3, "each has its own traceback"
    other.close()
    assert getattr(other, call)() is None
    with pytest.raises(error, match=GONE):
        camera.wait_for_change(after=before, timeout=1)
    before.release()


def test_tile_readers_warn_once_for_the_camera(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.1)
    camera, _ = tiles(replay)
    with camera.get_latest_tiles():
        pass
    other = camera.add_reader()
    with other.get_latest_tiles():
        pass
    fail(camera)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert camera.get_latest_tiles() is None and other.get_next_tiles() is None
        assert camera.get_latest_tiles() is None
    assert len(seen) == 1 and seen[0].filename == __file__ and "get_latest_tiles()" in str(seen[0].message)


def test_a_frame_that_only_max_rate_holds_back_is_not_lost(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.05)
    camera, player = tiles(replay, raise_on_failure=True)
    slow = camera.add_reader(max_rate=0.5)
    with slow.get_latest_tiles():
        pass
    player.play_to(1100)
    fail(camera)
    assert slow._waits_for_its_turn()
    assert slow.get_latest_tiles() is None, "it is not its turn yet, and there is one more"


def test_failure_comes_before_a_screen_that_is_refused(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.05)
    camera, _ = tiles(replay, raise_on_failure=True)
    with camera.get_latest_tiles():
        pass
    camera._tile_stream.refused = "Exact tiles require a BGRA8 SDR capture surface"
    with pytest.raises(ValueError, match="BGRA8"):
        camera.get_latest_tiles()
    fail(camera)
    with pytest.raises(SourceGoneError):
        camera.get_latest_tiles()


@pytest.mark.parametrize("raises", [False, True])
def test_a_callback_just_ends(replay, monkeypatch, caplog, raises):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.05)
    crashed = []
    monkeypatch.setattr(threading, "excepthook", lambda args: crashed.append(args.exc_type))
    camera, _ = tiles(replay, raise_on_failure=raises)
    called = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        subscription = camera.on_change(lambda frame: called.append(1))
        assert wait_until(lambda: called)
        fail(camera)
        assert wait_until(lambda: subscription.closed)
    assert f"on_change() ends. {GONE}" in caplog.text and not crashed and not seen


# --------------------------------------------------------------------------
# our own loops, which tell it in their own way
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raises", [False, True])
def test_a_tensor_stream(pipeline, raises):  # noqa: F811
    camera = closed(pipeline, raise_on_failure=raises)
    stream = object.__new__(TensorStream)
    stream._camera, stream._timeout = camera, 5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(StreamEndedError, match=GONE):
            stream._next_frame()


@pytest.mark.parametrize("raises", [False, True])
def test_the_shared_bus(pipeline, raises):  # noqa: F811
    camera = closed(pipeline, raise_on_failure=raises)
    bus = SimpleNamespace(_camera=camera, _ring=None, _newest=None, _interrupted=lambda: False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert SharedFrameBus._pump(bus) is False
    assert camera._capture_permanently_failed


def test_a_wrapper_keeps_its_own_grab_frame(pipeline):  # noqa: F811
    camera, *_ = pipeline(script=["frame"])
    frame = object()

    class Wrapper:
        def grab_frame(self):
            return frame

        def __getattr__(self, name):
            return getattr(camera, name)

    stream = object.__new__(TensorStream)
    stream._camera, stream._timeout = Wrapper(), 5
    assert stream._next_frame() is frame


def test_after_our_loop_the_caller_is_told_again(pipeline):  # noqa: F811
    camera = closed(pipeline, raise_on_failure=True)
    with pytest.raises(ZeroDivisionError):
        with reported_here():
            assert camera.grab_frame() is None
            1 / 0
    with pytest.raises(SourceGoneError):
        camera.grab_frame()


# --------------------------------------------------------------------------
# create()
# --------------------------------------------------------------------------

@pytest.fixture
def display():
    try:
        camera = rapidshot.create()
    except rapidshot.RapidshotError as error:
        pytest.skip(f"no display to capture here: {error}")
    camera.release()


def test_create_replaces_a_camera_that_has_failed(display):
    first = rapidshot.create(raise_on_failure=True)
    try:
        assert rapidshot.create(raise_on_failure=True) is first
        with pytest.raises(ConfigurationError, match="raise_on_failure=True"):
            rapidshot.create()
        first._source_closed(RapidShotSourceClosedError(GONE))
        second = rapidshot.create(output_color="BGRA")      # its settings do not matter any more
        try:
            assert second is not first and first.released
            first_image(second).release()
        finally:
            second.release()
    finally:
        first.release()


def test_a_group_looks_for_itself(display):
    with rapidshot.MonitorGroup() as group, warnings.catch_warnings():
        warnings.simplefilter("error")
        for part in group._displays:
            def close(camera=part.camera):
                raise RapidShotSourceClosedError(GONE)
            part.camera._duplicator.update_frame = close
        with pytest.raises(rapidshot.RapidshotError, match=GONE):
            for _ in range(3):
                group.capture()
