"""camera.wait_for_change(): wait until the screen differs from an earlier frame.

It must see a change made before the call, and must not end for anything that is
not a difference: changes elsewhere, changes undone, and capture being rebuilt.
"""
import gc
import threading
import time

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot._consumers as consumers  # noqa: E402
import rapidshot.tile_stream as tile_stream  # noqa: E402
from _replay import FakeDuplicator, FakeTexture, Timeline, as_desktop, replay, wait_until  # noqa: E402,F401
from rapidshot.memory_pool import BufferReleasedError, PoolExhaustedError  # noqa: E402
from rapidshot.util.errors import RapidShotDXGIError, RapidShotError  # noqa: E402
from test_change_map_fuzz import SEED, scan, tile_grid  # noqa: E402
from test_reader_regions import BESIDE, CORNER, FAR, INSIDE, random_region  # noqa: E402
from test_tile_stream import advance, drawing, random_timeline, stream  # noqa: E402


class Waiting:
    """A wait_for_change() on a thread of its own."""

    def __init__(self, camera, *args, **options):
        self.result = self.error = None
        self.thread = threading.Thread(target=self._run, args=(camera, args, options), daemon=True)
        self.thread.start()
        time.sleep(0.03)

    def _run(self, camera, args, options):
        try:
            self.result = camera.wait_for_change(*args, **options)
        except BaseException as error:
            self.error = error

    @property
    def over(self):
        time.sleep(0.03)
        return not self.thread.is_alive()

    def end(self):
        self.thread.join(5)
        assert not self.thread.is_alive(), "still waiting"
        if self.error is not None:
            raise self.error
        return self.result


def up_to_date(camera, player):
    """Whether capture has seen the screen as it is now: not while it is rebuilt."""
    stream_ = camera._tile_stream
    return wait_until(lambda: stream_._newest is not None and stream_._current_qpc >= player.qpc(), timeout=0.05)


def check(frame, before, now, *, tight=False):
    """The map must be what a full comparison of the two images says."""
    grid, expected = tile_grid(now.shape[1], now.shape[0]), scan(before, now)
    assert expected and np.array_equal(frame.materialize(), now)
    assert frame.changes.indices == tuple(expected)
    assert frame.changes.rectangles == tuple(grid[index] for index in expected)
    assert frame.changes.tight_rectangles == (tuple(expected.values()) if tight else None)


def screen(player, region=None):
    event = player.timeline.on_screen(player.now)
    image = as_desktop(event.image, event.rotation)
    return image if region is None else image[region[1]:region[3], region[0]:region[2]]


# --------------------------------------------------------------------------
# what ends it, and what does not
# --------------------------------------------------------------------------

def test_a_change_made_before_the_call_ends_it_at_once(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    assert before.changes.reason == "initial" and before.changes.since is None
    was = before.materialize()
    player.play_to(150)
    started = time.perf_counter()
    frame = camera.wait_for_change(CORNER, after=before, timeout=5)
    assert time.perf_counter() - started < 0.5
    left, top, right, bottom = CORNER
    check(frame, was[top:bottom, left:right], screen(player, CORNER))
    assert frame.changes.reason == "changed" and frame.changes.since == before.frame_id


def test_a_later_change_wakes_it(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    waiting = Waiting(camera, after=before)
    player.play_to(90)
    assert not waiting.over
    started = time.perf_counter()
    player.play_to(150)
    frame = waiting.end()
    assert time.perf_counter() - started < 0.5, "woken, not found at the next look"
    check(frame, before.materialize(), screen(player))


def test_changes_elsewhere_do_not_end_it(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(FAR, BESIDE, INSIDE))
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    waiting = Waiting(camera, CORNER, after=before)
    player.play_to(250)
    assert not waiting.over, "BESIDE is in a tile the region shares, but not in the region"
    player.play_to(350)
    assert waiting.end().changes.indices == (0,)


@pytest.mark.parametrize("region", [None, CORNER])
def test_a_change_that_was_undone_is_no_difference(replay, region):  # noqa: F811
    timeline = Timeline()
    first = timeline.image
    timeline.draw(100, INSIDE)
    timeline.show(200, first, [INSIDE])
    timeline.draw(300, INSIDE)
    camera, player, _ = stream(replay, timeline)
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    player.play_to(250)
    waiting = Waiting(camera, region, after=before)
    assert not waiting.over
    player.play_to(350)
    assert waiting.end().changes.reason == "changed"


def test_it_goes_on_from_the_frame_it_returned(replay):  # noqa: F811
    """Whatever region that frame is of, it knows the whole screen."""
    camera, player, _ = stream(replay, drawing(INSIDE, FAR, INSIDE))
    player.play_to(50)
    seen = camera.wait_for_change(CORNER, after=None)
    player.play_to(150)
    with seen:
        newer = camera.wait_for_change(CORNER, after=seen, timeout=0)
    assert camera.wait_for_change(CORNER, after=newer, timeout=0) is None
    player.play_to(250)
    with newer:
        frame = camera.wait_for_change(FAR, after=newer, timeout=0)
        assert frame.changes.size == (40, 40)
    assert frame.changes.since == newer.frame_id
    frame.release()


def test_a_readers_frame_will_do(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    before = camera.add_reader(region=FAR).get_latest_tiles()
    player.play_to(150)
    assert camera.wait_for_change(CORNER, after=before, timeout=0).changes.since == before.frame_id


@pytest.mark.parametrize("part", range(6))
def test_random_screens_match_a_full_scan(replay, part):  # noqa: F811
    """Any region, any two moments, with rebuilds and rotations in between."""
    rng = np.random.default_rng([SEED, 991, part])
    timeline, end = random_timeline(rng)
    camera, player, _ = stream(replay, timeline)
    player.play_to(1)
    kept, held, at, ended, passed = None, None, 1, 0, 0
    while at < end:
        if up_to_date(camera, player) and (held is None or rng.random() < 0.4):
            if held is not None:
                held.release()
            held = camera.wait_for_change(after=None, timeout=2)
            kept, shown = held.materialize(), (camera.width, camera.height)
            assert np.array_equal(kept, screen(player))
        at += int(rng.integers(1, 80))
        advance(camera, player, at)
        if held is None or not up_to_date(camera, player):
            continue                # being rebuilt
        now, tight = screen(player), bool(rng.random() < 0.5)
        for _ in range(3):
            region = random_region(rng, *now.shape[1::-1])
            left, top, right, bottom = region
            frame = camera.wait_for_change(region, after=held, timeout=0, tight_rectangles=tight)
            if (camera.width, camera.height) != shown:
                assert frame.changes.reason == "reset" and frame.changes.since is None
                assert len(frame.changes.indices) == len(tile_grid(right - left, bottom - top))
            elif np.array_equal(kept[top:bottom, left:right], now[top:bottom, left:right]):
                assert frame is None
                passed += 1
                continue
            else:
                check(frame, kept[top:bottom, left:right], now[top:bottom, left:right], tight=tight)
                assert frame.changes.since == held.frame_id
                ended += 1
            frame.release()
    assert ended > 3 and passed > 0, (ended, passed)


# --------------------------------------------------------------------------
# what the screen shows now
# --------------------------------------------------------------------------

def test_now_means_seen_since_the_call(replay):  # noqa: F811
    """The poll under way when the call is made may have looked before the last
    change. It ends after the call began, and says that nothing has changed."""
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    duplicator, polls, go = camera._duplicator, threading.Semaphore(0), threading.Semaphore(0)
    update_frame = duplicator.update_frame

    def held_poll():
        result = update_frame()
        polls.release()
        assert go.acquire(timeout=10)
        return result
    duplicator.update_frame = held_poll
    try:
        assert polls.acquire(timeout=5)
        player.skip_to(120)         # INSIDE is drawn
        waiting = Waiting(camera, after=None)
        go.release()                # The poll that did not see it ends
        assert polls.acquire(timeout=5)
        assert not waiting.over
    finally:
        del duplicator.update_frame
        go.release(100)
    assert np.array_equal(waiting.end().materialize(), screen(player))


def test_a_still_screen_is_seen_too(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    for _ in range(3):
        waiting = Waiting(camera, FAR, after=None)
        player.play_to(player.now + 50)
        with waiting.end() as frame:
            assert frame.changes.indices == (0,) and frame.changes.reason == "initial"


@pytest.mark.parametrize("earlier", ["grab_tiles", "grab", "stream"])
def test_a_still_screen_that_was_captured_before(replay, earlier):  # noqa: F811
    """Windows delivers each update once, and somebody had this one."""
    camera, player = replay(Timeline())
    player.horizon = 0
    if earlier == "stream":
        player.start(tiles=True)
        player.play_to(20)
        camera.stop()
    else:
        assert getattr(camera, earlier)() is not None
    player.start(tiles=True)
    player.play_to(100)
    with camera.wait_for_change(after=None, timeout=2) as frame:
        assert np.array_equal(frame.materialize(), screen(player))
    assert camera.recovery_count == 0 and not camera.capture_gaps
    built = len(FakeDuplicator.built)
    player.play_to(500)
    assert len(FakeDuplicator.built) == built == 2, "once"


@pytest.mark.parametrize("call", ["grab_tiles", "grab_with_changes"])
def test_one_shot_maps_go_on_after_such_a_stream(replay, call):  # noqa: F811
    """They are still relative to the frame that call returned last."""
    timeline = Timeline()
    timeline.draw(10, BESIDE)
    timeline.draw(1000, (200, 200, 210, 210))
    timeline.draw(1200, FAR)
    camera, player = replay(timeline)
    player.horizon = 0
    getattr(camera, call)().release()
    player.skip_to(10)
    # The second frame of its duplicator. The one after the stream is the third
    # of another, which must not be taken for the next.
    with getattr(camera, call)() as frame:
        first, was = frame.frame_id, screen(player)
    player.start(tiles=True)
    player.play_to(1100)
    assert len(FakeDuplicator.built) == 2
    camera.stop()
    player.horizon = float("inf")
    frame = None
    while frame is None:
        frame = getattr(camera, call)()
    assert frame.changes.since == first
    assert frame.changes.indices == tuple(scan(was, screen(player))) == (0, 4)


def test_a_screen_that_cannot_be_tiles_is_not_restarted_for(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr(FakeTexture, "dxgi_format", 10)
    camera, player, _ = stream(replay, Timeline())
    player.play_to(300)
    assert len(FakeDuplicator.built) == 1


def test_a_restart_that_fails_is_retried(replay):  # noqa: F811
    camera, player = replay(Timeline())
    player.horizon = 0
    camera.grab_tiles()
    FakeDuplicator.construct_errors = [RapidShotDXGIError("not now")]
    player.start(tiles=True)
    player.play_to(2000)
    assert camera.wait_for_change(after=None, timeout=2) is not None


# --------------------------------------------------------------------------
# interruptions
# --------------------------------------------------------------------------

def test_a_rebuild_is_no_change(replay):  # noqa: F811
    """The dialog has not opened because the PC was locked meanwhile."""
    timeline = Timeline()
    timeline.outage(100, 1000, "the session is locked")
    timeline.draw(3000, INSIDE)
    camera, player, _ = stream(replay, timeline)
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    waiting = Waiting(camera, CORNER, after=before)
    player.play_to(2900)
    assert camera.recovery_count and camera._tile_stream._newest is not None
    assert not waiting.over
    player.play_to(3100)
    left, top, right, bottom = CORNER
    frame = waiting.end()
    check(frame, before.materialize((left, top, right, bottom)), screen(player, CORNER))
    assert frame.changes.since == before.frame_id and frame.changes.fallback_reason is None
    assert frame.changes.accumulated_frames >= 1


def test_another_screen_size_is_a_change_of_everything(replay):  # noqa: F811
    timeline = Timeline()
    timeline.lose(100, size=(312, 320))
    camera, player, _ = stream(replay, timeline)
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    player.play_to(1000)
    changes = camera.wait_for_change(CORNER[:2] + (290, 290), after=before, timeout=0).changes
    assert changes.reason == "reset" and changes.since is None and changes.indices == (0, 1, 2, 3)


@pytest.mark.parametrize("changed", [False, True])
def test_a_frame_from_before_the_stream_was_restarted(replay, changed):  # noqa: F811
    timeline = Timeline()
    timeline.draw(100, INSIDE if changed else (0, 0, 1, 1))
    camera, player, _ = stream(replay, timeline)
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    was = before.materialize()
    camera.stop()
    player.skip_to(150)
    player.start(tiles=True)
    player.play_to(200)
    assert camera._tile_stream._newest.snapshot.step == 1, "the first of the new stream"
    frame = camera.wait_for_change(after=before, timeout=0)
    check(frame, was, screen(player))
    assert frame.changes.accumulated_frames >= 0
    assert (camera.wait_for_change(CORNER, after=before, timeout=0) is not None) is changed


# --------------------------------------------------------------------------
# how it ends otherwise
# --------------------------------------------------------------------------

def test_the_timeout(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    for timeout in (0, 0.2, 1.3):
        started = time.perf_counter()
        assert camera.wait_for_change(after=before, timeout=timeout) is None
        assert timeout <= time.perf_counter() - started + 0.02 < timeout + 0.3


def another_frame(stream_, qpc):
    """Capture delivers a frame, in which nothing changed."""
    with stream_.lock:
        newest = stream_._newest.snapshot
        stream_._newest = tile_stream._Captured(newest._replace(step=newest.step + 2), None, 0, qpc)
        stream_._delivered.notify_all()


def test_a_busy_screen_does_not_put_the_timeout_off(replay, monkeypatch):  # noqa: F811
    """Each time it has looked at a frame, the next one is there."""
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    before, compare, looks = camera.wait_for_change(after=None), tile_stream._changes_between, []

    def busy(*args):
        looks.append(time.perf_counter())
        assert looks[-1] - looks[0] < 3, "for ever"
        another_frame(camera._tile_stream, player.qpc())
        return compare(*args)
    monkeypatch.setattr(tile_stream, "_changes_between", busy)
    assert camera.wait_for_change(after=before, timeout=0.3) is None
    assert 0.2 < looks[-1] - looks[0] < 0.6


def test_nor_what_is_wrong(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    stream_, stop = camera._tile_stream, threading.Event()

    def busy():
        while not stop.is_set():
            another_frame(stream_, player.qpc())
    thread = threading.Thread(target=busy)
    thread.start()
    try:
        started = time.perf_counter()
        with pytest.raises(ValueError, match="not on the captured screen"):
            stream_.wait_for_change(before._snapshot, (0, 0, 400, 400), None, False)
        assert time.perf_counter() - started < 3
    finally:
        stop.set()
        thread.join()


@pytest.mark.parametrize("how", ["stop", "release"])
@pytest.mark.parametrize("known", [True, False])
def test_stopping_ends_it_at_once(replay, how, known):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    if not known:
        # Nothing to return: capture lost the screen.
        camera._tile_stream.interrupt(only_latest=True)
    waiting = Waiting(camera, after=before if known else None)
    started = time.perf_counter()
    getattr(camera, how)()
    assert waiting.end() is None and time.perf_counter() - started < 0.5
    before.release()
    del waiting, before
    gc.collect()
    assert not [o for o in gc.get_objects() if type(o) is consumers._Snapshot]


def test_it_does_not_wait_for_capture_that_has_failed(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    waiting = Waiting(camera, after=before)
    camera._last_capture_error_message = "the adapter is gone"
    camera._capture_permanently_failed = True       # The capture thread looks at this before each grab
    with pytest.raises(RapidShotError, match="failed for good: the adapter is gone"):
        waiting.end()


@pytest.mark.parametrize("timeout", [None, 0.02])
def test_a_screen_that_cannot_be_captured_as_tiles(replay, monkeypatch, timeout):  # noqa: F811
    monkeypatch.setattr(tile_stream, "WAIT_S", 0.1)
    monkeypatch.setattr(FakeTexture, "dxgi_format", 10)
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(150)
    with pytest.raises(ValueError, match="BGRA8 SDR"):
        camera.wait_for_change(after=None, timeout=timeout)


# --------------------------------------------------------------------------
# what it takes, and gives back
# --------------------------------------------------------------------------

def test_frames_in_hand_are_limited_and_come_back(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    for _ in range(5):
        assert camera.wait_for_change(after=before, timeout=0) is None
    player.play_to(150)
    frame = camera.wait_for_change(after=before, timeout=0)
    with pytest.raises(PoolExhaustedError):
        camera.wait_for_change(after=before, timeout=0)
    assert camera.memory_stats()["total_bytes"] > 0
    frame.release()
    assert frame._snapshot is None, "a released frame keeps no pixels"
    with camera.wait_for_change(after=before, timeout=0):
        pass


def test_readers_do_not_notice(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(INSIDE, FAR), pool=4)
    player.play_to(50)
    consumer.handle()
    before = camera.wait_for_change(after=None)
    player.play_to(150)
    with camera.wait_for_change(after=before, timeout=0):
        pass
    player.play_to(250)
    assert consumer.handle().reason == "changed"
    assert camera.stream_stats["frames_consumed"] == 2


def test_what_it_refuses(replay):  # noqa: F811
    camera, player = replay(Timeline())
    with pytest.raises(TypeError, match="after"):
        camera.wait_for_change()
    with pytest.raises(RuntimeError, match=r"start\(tiles=True\)"):
        camera.wait_for_change(after=None)
    player.horizon = 0
    one_shot = camera.grab_tiles()
    player.start(tiles=True, region=(10, 10, 300, 300))
    player.play_to(50)
    with pytest.raises(ValueError, match="stream of this camera"):
        camera.wait_for_change(after=one_shot)
    before = camera.wait_for_change(after=None)
    for region in ((0, 0, 50, 50), (20, 20, 310, 50), (20, 20, 20, 50)):
        with pytest.raises(ValueError):
            camera.wait_for_change(region, after=before)
    for timeout in (-1, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError, match="timeout"):
            camera.wait_for_change(after=before, timeout=timeout)
    with pytest.raises(TypeError, match="TiledFrame"):
        camera.wait_for_change(after=before.frame_id)
    camera._camera_id += 1
    with pytest.raises(ValueError, match="stream of this camera"):
        camera.wait_for_change(after=before)
    camera._camera_id -= 1
    before.release()
    with pytest.raises(BufferReleasedError, match="not before"):
        camera.wait_for_change(after=before)


def test_a_region_is_in_screen_coordinates(replay):  # noqa: F811
    camera, player = replay(drawing((120, 120, 130, 130)))
    player.start(tiles=True, region=(100, 100, 300, 300))
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    player.play_to(150)
    assert camera.wait_for_change((100, 100, 120, 300), after=before, timeout=0) is None
    changes = camera.wait_for_change((110, 110, 140, 140), after=before, timeout=0, tight_rectangles=True).changes
    assert changes.size == (30, 30) and changes.tight_rectangles == ((10, 10, 20, 20),)
