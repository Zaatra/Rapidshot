"""Exact tiles of a single window, replayed.

Windows.Graphics.Capture reports no dirty regions through rapidshot-native
0.6.0, so every image is compared in full. The live half is in
tests/test_wgc_live.py.
"""
import asyncio

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from _replay import ReplayDuplicator, Timeline, as_desktop, replay, wait_until  # noqa: E402,F401
from rapidshot import Window  # noqa: E402
from rapidshot.capture import QUEUE_POLICIES  # noqa: E402
from rapidshot.core import wgc  # noqa: E402
from rapidshot.util.errors import RapidShotError, RapidShotReinitError, RapidShotSourceClosedError  # noqa: E402
from test_async_and_callbacks import Checked  # noqa: E402
from test_change_map_fuzz import SEED, scan, tile_grid  # noqa: E402
from test_tile_stream import advance, main  # noqa: E402

INSIDE = (10, 10, 20, 20)


class ReplayWindow(ReplayDuplicator):
    """The same timeline as WgcBackend hands it over."""

    def update_frame(self):
        result = super().update_frame()
        self.dirty_rects = self.move_rects = None
        return result


@pytest.fixture
def window(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr(wgc, "WgcBackend", ReplayWindow)

    def make(timeline, **options):
        return replay(timeline, backend="wgc", source=Window(0x1234), **options)
    return make


def on_screen(player):
    event = player.timeline.on_screen(player.now)
    return as_desktop(event.image, event.rotation)


def random_window(rng):
    """Edits, repaints, changes that are undone, and resizes."""
    timeline, at, older = Timeline(seed=int(rng.integers(1 << 30))), 0, None
    for _ in range(50):
        at += int(rng.integers(1, 30))
        height, width = timeline.image.shape[:2]
        kind = rng.random()
        if kind < 0.08:
            size = int(rng.integers(130, 400)), int(rng.integers(130, 400))
            timeline.lose(at, RapidShotReinitError("resized"), size=size)
            at, older = at + 400, None
        elif kind < 0.3 and older is not None:
            timeline.show(at, older, [])
        else:
            older = timeline.image
            left, top = int(rng.integers(width - 1)), int(rng.integers(height - 1))
            timeline.draw(at, (left, top, int(rng.integers(left + 1, width + 1)), int(rng.integers(top + 1, height + 1))))
    return timeline, at


@pytest.mark.parametrize("method", ["grab_tiles", "grab_with_changes"])
@pytest.mark.parametrize("seed", range(3))
def test_one_shot_maps_match_a_full_scan(window, method, seed):
    rng = np.random.default_rng([SEED, 1001, seed])
    timeline, end = random_window(rng)
    camera, player = window(timeline)
    image, count = None, 0
    for at in range(5, end + 1000, int(rng.integers(10, 60))):
        player.skip_to(at)
        frame = getattr(camera, method)(tight_rectangles=True)
        if frame is None:
            continue
        with frame:
            changes = frame.changes
            now = frame.materialize() if method == "grab_tiles" else frame.pixels.copy()
        if changes.reason in ("initial", "reset"):
            assert len(changes.indices) == len(tile_grid(*changes.size))
        else:
            expected = scan(image, now)
            assert changes.indices == tuple(expected)
            assert changes.tight_rectangles == tuple(expected.values())
        image, count = now, count + 1
    assert np.array_equal(image, on_screen(player)) and count > 8


@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_stream_maps_match_a_full_scan(window, policy):
    rng = np.random.default_rng([SEED, 1002, QUEUE_POLICIES.index(policy)])
    timeline, end = random_window(rng)
    camera, player = window(timeline, pool_size_frames=4)
    player.start(tiles=True, policy=policy)
    handled = Checked()
    for at in range(20, end + 1000, 20):
        advance(camera, player, at)
        while main(camera)._queue:
            frame = camera.get_next_tiles() if rng.random() < 0.5 else camera.get_latest_tiles()
            if frame is not None:       # None: dropped by a resize
                with frame:
                    handled(frame)
    assert np.array_equal(handled.image, on_screen(player)) and handled.count > 15


def test_no_hint_is_claimed(window):
    timeline = Timeline()
    timeline.draw(100, INSIDE)
    camera, player = window(timeline)
    player.skip_to(50)
    camera.grab_tiles().release()
    player.skip_to(150)
    with camera.grab_tiles() as frame:
        assert frame.changes.fallback_reason == "metadata_unavailable"
        assert frame.changes.indices == (0,)


def closing():
    timeline = Timeline()
    timeline.draw(100, INSIDE)
    timeline.lose(200, RapidShotSourceClosedError("the window was closed"))
    return timeline


def test_wait_for_change_and_a_window_that_closes(window):
    camera, player = window(closing())
    player.start(tiles=True)
    player.play_to(50)
    with camera.get_latest_tiles() as before:
        player.play_to(150)
        with camera.wait_for_change(after=before, timeout=5) as frame:
            assert frame.changes.indices == (0,)
    player.play_until(250, lambda: not camera._capture_thread.is_alive())
    with pytest.raises(RapidShotError, match="window was closed"):
        camera.wait_for_change(after=None, timeout=5)


def test_callbacks_and_loops_end_when_the_window_closes(window):
    camera, player = window(closing())
    player.start(tiles=True)
    player.play_to(50)
    handled = Checked()
    subscription = camera.on_change(handled)

    async def play():
        seen = []

        async def consume():
            async for frame in camera.add_reader():
                with frame:
                    seen.append(frame.changes.reason)
        task = asyncio.ensure_future(consume())
        while not seen:
            await asyncio.sleep(0.002)
        player.play_to(150)
        while len(seen) < 2:
            await asyncio.sleep(0.002)
        assert wait_until(lambda: handled.count == 2)
        player.play_until(250, lambda: not camera._capture_thread.is_alive())
        with pytest.raises(RapidShotError, match="window was closed"):
            await asyncio.wait_for(task, 5)
    asyncio.run(play())
    assert wait_until(lambda: subscription.closed)
