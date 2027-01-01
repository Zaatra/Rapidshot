"""``camera.grab_view()``: the captured pixels themselves, without a copy.

Two things can go wrong that a copy does not have. The memory can be taken back while an
array still shows it, which ends the program rather than raising; and a texture that is
only updated where Windows says something changed can miss a change.
"""
import gc
import random
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("comtypes")

import rapidshot  # noqa: E402
from rapidshot import BufferReleasedError, FrameView, PoolExhaustedError  # noqa: E402
from rapidshot.core import hdr  # noqa: E402
from rapidshot.core.stagesurf import StageSurface  # noqa: E402
from rapidshot.frame_view import _Surface  # noqa: E402
from rapidshot.util.errors import RapidShotReinitError  # noqa: E402

from _replay import Timeline, as_desktop, pipeline, replay  # noqa: E402,F401

WHOLE = (0, 0, 320, 312)


def copies(camera):
    """The boxes brought from the GPU since the last time, on a fake device."""
    log = camera._device.im_context.log
    boxes = [(right - left, bottom - top) for what, box in log if what == "copy" for left, top, right, bottom, *_ in [box]]
    log.clear()
    return boxes


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_it_shows_the_image_upright_as_bgra(pipeline, rotation):  # noqa: F811
    camera, _, desktop, _ = pipeline(rotation=rotation, output_color="RGB")
    want = desktop.as_desktop("BGRA")
    with camera.grab_view() as view:
        assert isinstance(view, FrameView) and np.array_equal(view.pixels, want)
        assert view.region == camera.region
        assert view.frame_id == camera._last_frame_id
    with camera.grab_view(region=(3, 5, 20, 21)) as view:
        assert np.array_equal(view.pixels, want[5:21, 3:20])
        assert view.region == (3, 5, 20, 21)


def test_nothing_new_is_none(pipeline):  # noqa: F811
    camera, *_ = pipeline(script=["timeout", "idle", "frame"])
    assert camera.grab_view() is None and camera.grab_view() is None
    camera.grab_view().release()
    assert not camera._duplicator._frame_acquired


@pytest.mark.parametrize("rotation", [0, 90])
def test_it_cannot_be_written(pipeline, rotation):  # noqa: F811
    camera, *_ = pipeline(rotation=rotation)
    pixels = camera.grab_view().pixels
    with pytest.raises(ValueError):
        pixels[0, 0] = 0
    with pytest.raises(ValueError):
        pixels.flags.writeable = True


def test_after_the_release_it_says_so(pipeline):  # noqa: F811
    camera, *_ = pipeline()
    view = camera.grab_view()
    with view:
        assert not view.released
    view.release()
    assert view.released and view.frame_id is not None and "released" in repr(view)
    with pytest.raises(BufferReleasedError):
        view.pixels
    with pytest.raises(BufferReleasedError):
        view.__enter__()


def test_an_array_cut_out_of_it_keeps_the_memory(pipeline):  # noqa: F811
    camera, _, desktop, _ = pipeline(pool_size_frames=2)
    first = camera.grab_view()
    corner, want = first.pixels[:4, :4], first.pixels[:4, :4].copy()
    first.release()
    surfaces = camera._view_surfaces
    assert not surfaces.free
    for seed in range(1, 4):
        desktop.refresh(seed)
        camera.grab_view().release()
    assert np.array_equal(corner, want)
    assert len(surfaces.made) == 2
    del corner
    assert len(surfaces.free) == 2


def test_forgetting_to_release_is_harmless(pipeline):  # noqa: F811
    camera, *_ = pipeline(pool_size_frames=2)
    for _ in range(10):
        view = camera.grab_view()
    assert view is not None and len(camera._view_surfaces.made) == 2


def test_too_many_in_hand_is_refused_before_an_update_is_used_up(pipeline):  # noqa: F811
    camera, *_ = pipeline(pool_size_frames=2)
    held = [camera.grab_view(), camera.grab_view()]
    acquired = camera._duplicator.calls
    with pytest.raises(PoolExhaustedError, match="All 2 views are in use"):
        camera.grab_view()
    assert camera._duplicator.calls == acquired
    held.pop().release()
    camera.grab_view().release()


def test_the_camera_goes_on_while_views_are_held(pipeline):  # noqa: F811
    camera, _, desktop, _ = pipeline(output_color="BGRA")
    view, want = camera.grab_view(), desktop.as_desktop("BGRA")
    desktop.refresh(5)
    image = camera.grab()
    assert np.array_equal(np.asarray(image), desktop.as_desktop("BGRA")) and np.array_equal(view.pixels, want)
    image.release()
    camera.grab_tiles().release()
    camera.grab_frame().release()


def test_it_is_refused_where_grab_is(pipeline):  # noqa: F811
    camera, *_ = pipeline()
    with camera.grab_frame():
        with pytest.raises(RuntimeError, match=r"grab_view\(\) cannot start"):
            camera.grab_view()
    with pytest.raises(ValueError):
        camera.grab_view(region=(0, 0, 9999, 10))
    camera.start(target_fps=30)
    try:
        with pytest.raises(RuntimeError, match=r"grab_view\(\) called while"):
            camera.grab_view()
    finally:
        camera.stop()


def test_views_outlive_a_rebuild_and_the_camera(pipeline):  # noqa: F811
    camera, _, desktop, _ = pipeline(script=["frame", RapidShotReinitError("lost"), "frame"])
    view, want = camera.grab_view(), desktop.as_desktop("BGRA")
    assert camera.grab_view() is None
    desktop.refresh(3)
    after = camera.grab_view()
    assert after.frame_id.generation == view.frame_id.generation + 1
    newer = after.pixels.copy()
    camera.release()
    assert np.array_equal(view.pixels, want) and np.array_equal(after.pixels, newer)


def test_a_failed_copy_gives_the_texture_back(pipeline, monkeypatch):  # noqa: F811
    camera, *_ = pipeline(pool_size_frames=1)
    camera.grab_view().release()
    surface = camera._view_surfaces.made[0]
    monkeypatch.setattr(surface.stage, "map", lambda: 1 / 0, raising=False)
    assert camera.grab_view() is None
    assert "division" in camera.last_capture_error
    assert not camera._duplicator._frame_acquired
    camera.grab_view().release()            # after a rebuild, with a new texture


def test_memory_stats_count_them(pipeline):  # noqa: F811
    camera, *_ = pipeline()
    before = camera.memory_stats()["staging_bytes"]
    held = [camera.grab_view(), camera.grab_view(region=(0, 0, 10, 10))]
    assert camera.memory_stats()["staging_bytes"] == before + 64 * 48 * 4 + 400
    del held


# -- only what changed --------------------------------------------------------

def drawing(*areas, **options):
    timeline = Timeline(**options)
    for number, area in enumerate(areas, 1):
        timeline.draw(number * 10, *area)
    return timeline


def on_screen(player, region=None):
    shown = player.timeline.on_screen(player.now)
    image = as_desktop(shown.image, shown.rotation)
    left, top, right, bottom = region or (0, 0, image.shape[1], image.shape[0])
    return image[top:bottom, left:right]


def grab(camera, player, region=None):
    """A view, which has to show what is on the screen."""
    view = camera.grab_view(region)
    assert np.array_equal(view.pixels, on_screen(player, region))
    return view


def test_only_what_changed_is_brought(replay):  # noqa: F811
    camera, player = replay(drawing([(10, 20, 30, 25)], [(0, 0, 5, 6), (100, 100, 107, 108)]))
    brought = []
    for _ in range(3):
        grab(camera, player).release()
        brought.append(copies(camera))
    assert brought == [[(320, 312)], [(20, 5)], [(5, 6), (7, 8)]]


def test_a_change_outside_the_region_brings_nothing(replay):  # noqa: F811
    camera, player = replay(drawing([(200, 200, 210, 210)], [(40, 40, 60, 60)]))
    region, brought = (0, 0, 50, 50), []
    for _ in range(3):
        grab(camera, player, region).release()
        brought.append(copies(camera))
    assert brought == [[(50, 50)], [], [(10, 10)]]


@pytest.mark.parametrize("between", ["grab", "another region", "another place of the same size"])
def test_all_is_brought_if_an_image_was_missed(replay, between):  # noqa: F811
    camera, player = replay(drawing(*[[(10 * n, 0, 10 * n + 5, 5)] for n in range(4)]))
    if between == "another place of the same size":
        grab(camera, player, (0, 0, 50, 50)).release()
        copies(camera)
        grab(camera, player, (10, 0, 60, 50)).release()
        assert copies(camera) == [(50, 50)]
        return
    view = grab(camera, player)
    view.release()
    if between == "grab":
        camera.grab().release()
    else:
        grab(camera, player, (0, 0, 50, 50)).release()
    copies(camera)
    grab(camera, player).release()
    assert copies(camera) == [(320, 312)]


def test_a_texture_catches_up_while_another_is_in_use(replay):  # noqa: F811
    camera, player = replay(drawing(*[[(10 * n, 0, 10 * n + n, 5)] for n in range(1, 9)]))
    last, brought = None, []
    for _ in range(4):
        last = grab(camera, player)         # the one before is still held meanwhile
        brought.append(copies(camera))
    assert brought == [[(320, 312)], [(320, 312)], [(1, 5), (2, 5)], [(2, 5), (3, 5)]]
    for _ in range(4):
        other = grab(camera, player)        # `last` is held for more images than are remembered
        other.release()
    assert copies(camera)[-1] == (7, 5)
    last.release()
    held = [grab(camera, player), camera._view_surfaces.take(lambda: None)]
    assert camera._view_surfaces.missing(held[1], (320, 312)) == [(0, 0, 320, 312)]


def test_an_older_texture_does_not_skip_protected_content(replay):  # noqa: F811
    timeline = Timeline()
    timeline.show(10, timeline.image ^ 1, [(0, 0, 1, 1)], protected=True)
    timeline.show(20, timeline.image ^ 2, [(0, 0, 1, 1)])
    camera, player = replay(timeline)
    before, during = grab(camera, player), grab(camera, player)
    before.release()
    grab(camera, player).release()
    during.release()


def test_all_is_brought_if_the_rectangles_say_too_little(replay):  # noqa: F811
    timeline = Timeline()
    image = timeline.image
    timeline.show(10, image ^ 1, [])                                                # none at all
    timeline.show(20, image ^ 2, [(0, 0, 1, 1)], moves=[(0, 0, 50, 50, 99, 99)])    # something moved
    timeline.show(30, image ^ 3, [WHOLE], protected=True)
    timeline.show(40, image ^ 4, [(0, 0, 1, 1)])                                    # the protection went
    timeline.show(50, image ^ 5, [(0, 0, 320, 200), (0, 100, 320, 312)])            # more than all of it
    timeline.show(60, image ^ 6, [(0, n, 320, n + 1) for n in range(17)] + [WHOLE])
    camera, player = replay(timeline)
    for _ in range(7):
        grab(camera, player).release()
        assert copies(camera) == [(320, 312)]


@pytest.mark.parametrize("seed", range(12))
def test_every_view_shows_the_screen_and_stays(replay, seed):  # noqa: F811
    """Random screens, with other calls and losses in between, and views held for a while."""
    rng = random.Random(seed)
    rotation = 90 * (seed % 4)
    timeline, at = Timeline(160, 120, rotation, seed=seed), 0
    for _ in range(150):
        at += rng.choice([2, 5, 12])
        what = rng.random()
        height, width = timeline.image.shape[:2]
        rects = []
        for _ in range(rng.choice([1, 1, 2, 5, 18])):
            left, top = rng.randrange(width - 1), rng.randrange(height - 1)
            rects.append((left, top, rng.randrange(left + 1, width + 1), rng.randrange(top + 1, height + 1)))
        if what < 0.03:
            timeline.lose(at, rotation=rng.choice([0, 90, 180, 270]))
            at += 1500          # a rebuild takes a while
        elif what < 0.08:
            timeline.show(at, timeline._noise(height, width), [])
        elif what < 0.13:
            image = timeline.image.copy()
            image[50:90, 10:60] = timeline.image[10:50, 30:80]
            timeline.show(at, image, [], moves=[(30, 10, 10, 50, 60, 90)])
        elif what < 0.2:
            timeline.move_cursor(at)
        else:
            timeline.draw(at, *rects, protected=what > 0.95)
    camera, player = replay(timeline, pool_size_frames=3)
    held, seen = [], 0
    while player.now < at:
        what, before = rng.random(), player.now
        region = rng.choice([None, None, None, (5, 7, 100, 90)])
        if what < 0.1:
            other = rng.choice([camera.grab, camera.grab_frame, camera.grab_tiles])()
            if other is not None:
                other.release()
            continue
        view = camera.grab_view(region)
        if view is not None:
            seen += 1
            want = on_screen(player, region)
            assert np.array_equal(view.pixels, want)
            held.append((view, want))
        elif player.now == before:
            player.skip_to(before + 1)
        while len(held) > 2 or (held and rng.random() < 0.7):
            view, want = held.pop(rng.randrange(len(held)))
            assert np.array_equal(view.pixels, want), "a view that was held has changed"
            view.release()
    assert seen > 50
    parts = [box for what, box in camera._device.im_context.log if what == "copy" and box[2] - box[0] not in (160, 120, 95)]
    assert len(parts) > 20


# -- other formats ------------------------------------------------------------

def test_an_hdr_image_is_converted_and_kept_as_long():
    linear = np.zeros((2, 3, 4), np.float16)
    linear[..., 0], linear[..., 1] = 3.0, 0.0           # red at SDR white, 240 nits
    stage = object.__new__(StageSurface)
    stage.width, stage.height, stage.dxgi_format = 3, 2, hdr.DXGI_FORMAT_R16G16B16A16_FLOAT
    stage.color, stage._mapped, unmapped = hdr.DisplayColor(True, 240.0), False, []
    stage._map_raw = lambda: SimpleNamespace(pBits=linear.ctypes.data, Pitch=24)
    stage._unmap_raw = lambda: unmapped.append(1)
    surface, free = _Surface(stage), deque()
    pixels = surface.map(free)
    assert unmapped == [1]
    assert (pixels == (0, 0, 255, 255)).all() and not pixels.flags.writeable
    part = pixels[0]
    del pixels
    assert not free and (part == (0, 0, 255, 255)).all()
    del part
    assert list(free) == [surface]
    surface.unmap()
    assert unmapped == [1], "it was unmapped after the conversion"


# -- on a real screen ---------------------------------------------------------

def _a_camera(**options):
    try:
        return rapidshot.create(output_color="BGRA", backend="dxgi", timeout_ms=5, **options)
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"cannot capture here: {error}")


@pytest.fixture
def moving(tk_root):
    """Windows that change size, place and colour each time it is called."""
    import tkinter as tk

    rng, windows = random.Random(1), [tk.Toplevel(tk_root) for _ in range(3)]
    for window in windows:
        window.overrideredirect(True)
        window.attributes("-topmost", True)

    def move():
        window = rng.choice(windows)
        window.config(bg=f"#{rng.randrange(1 << 24):06x}")
        window.geometry(f"{rng.randrange(20, 500)}x{rng.randrange(20, 400)}+{rng.randrange(900)}+{rng.randrange(400)}")
        tk_root.update()

    yield move
    for window in windows:
        window.destroy()
    tk_root.update()


def test_live_every_view_is_the_whole_image(moving):
    """Against a full copy of the same image."""
    camera = _a_camera()
    size, real, wrong, partly = (camera.width, camera.height), camera._view_locked, [], []

    def both(region):
        duplicator, stage = camera._duplicator, camera._stagesurf
        camera._prepare_stage(size)
        stage.copy_bgra_regions(camera._device.im_context, duplicator.texture, (0, 0, *size), [(0, 0, *size)])
        view = real(region)
        image = stage._map_raw()
        try:
            if stage.dxgi_format == hdr.DXGI_FORMAT_B8G8R8A8_UNORM:
                whole = np.rot90(stage.bgra_view(image), k=-(camera.rotation_angle // 90))
                wrong.append(not np.array_equal(view.pixels, whole))
        finally:
            stage._unmap_raw()
        return view

    camera._view_locked = both
    missing = camera._view_surfaces.missing
    camera._view_surfaces.missing = lambda *of: partly.append(missing(*of)) or partly[-1]
    try:
        end = time.monotonic() + 3
        while time.monotonic() < end:
            moving()
            view = camera.grab_view()
            if view is not None and len(wrong) % 3:
                view.release()          # and otherwise keep it until the next has come
        if not wrong:
            pytest.skip("no 8-bit image came")
        assert not any(wrong), f"{sum(wrong)} of {len(wrong)}"
        assert any(boxes != [(0, 0, *size)] for boxes in partly)
    finally:
        camera.release()


def test_live_arrays_may_outlive_everything(moving):
    """Arrays dropped on other threads, after their view, a rebuild and the camera. Memory
    taken back too early would end the test run here."""
    queue, sums, stop = deque(), [], threading.Event()

    def reader():
        rng = random.Random(7)
        while not stop.is_set() or queue:
            try:
                part, want = queue.popleft()
            except IndexError:
                time.sleep(0.001)
                continue
            time.sleep(rng.random() * 0.01)
            sums.append(int(part.sum()) == want)
            del part

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(3):
            camera = _a_camera(pool_size_frames=6)
            for step in range(60):
                moving()
                if step == 30:
                    camera._note_recovery_needed("the test says so")
                try:
                    view = camera.grab_view()
                except PoolExhaustedError:
                    continue
                if view is not None:
                    part = view.pixels[::16, ::16]
                    queue.append((part, int(part.sum())))
                    view.release()
                    del part
            last = camera.grab_view() if camera._view_surfaces.free else None
            camera.release()
            del camera
            gc.collect()
            if last is not None:
                int(last.pixels.sum())
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert len(sums) > 20 and all(sums)
