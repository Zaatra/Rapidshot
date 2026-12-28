"""Exact changed tiles from a running stream: start(tiles=True).

Every map is compared with an independent scan of two images: the last one the
consumer finished, and the one it was handed. The consumer here forgets to
finish, fails, reads too slowly and reads in any order.
"""
import threading
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot._consumers as consumers  # noqa: E402
import rapidshot.capture as capture_module  # noqa: E402
from _replay import FakeTexture, Timeline, replay, wait_until  # noqa: E402,F401
from rapidshot.capture import QUEUE_POLICIES  # noqa: E402
from rapidshot.memory_pool import BufferReleasedError, PoolExhaustedError  # noqa: E402
from test_change_map_fuzz import SEED, scan, tile_grid  # noqa: E402

A, B, C = (0, 0, 40, 40), (200, 200, 260, 290), (130, 0, 180, 50)


def main(camera):
    return camera._tile_stream.main


class Consumer:
    """Reads a stream, and checks each map against the pixels themselves."""

    def __init__(self, camera, player, reader=None):
        self.camera, self.player = camera, player
        self.source = reader or camera
        self.image = self.id = None

    def take(self, call="get_latest_tiles", **options):
        frame = getattr(self.source, call)(**options)
        if frame is None:
            return None
        changes, now = frame.changes, frame.materialize()
        self.player.number_of(now, self.camera.region if self.camera._region_set_by_user else None)
        grid = tile_grid(*changes.size)
        if self.id is None or self.id.generation != frame.frame_id.generation:
            assert changes.since is None and changes.fallback_reason == "baseline"
            assert changes.reason == ("initial" if self.id is None else "reset")
            expected = dict(enumerate(grid))
        else:
            assert changes.since == self.id
            expected = scan(self.image, now)
            assert changes.reason == ("changed" if expected else "identical")
        assert changes.indices == tuple(expected)
        assert changes.rectangles == tuple(grid[index] for index in expected)
        assert changes.tight_rectangles == (tuple(expected.values()) if options.get("tight_rectangles") else None)
        for tile, (left, top, right, bottom) in zip(frame.tiles, changes.rectangles):
            assert np.array_equal(tile, now[top:bottom, left:right])
        return frame

    def finish(self, frame):
        image = frame.materialize()
        frame.finish()
        self.image, self.id = image, frame.frame_id

    def handle(self, *args, **options):
        frame = self.take(*args, **options)
        self.finish(frame)
        return frame.changes


def drawing(*rects, every=100):
    timeline = Timeline()
    for number, rect in enumerate(rects, 1):
        timeline.draw(number * every, rect)
    return timeline


def stream(replay, timeline, *, pool=2, **options):  # noqa: F811
    camera, player = replay(timeline, pool_size_frames=pool)
    player.start(tiles=True, **options)
    return camera, player, Consumer(camera, player)


# --------------------------------------------------------------------------
# exact, whatever the policy and the consumer do
# --------------------------------------------------------------------------

def random_timeline(rng):
    """Small edits, redraws, changes that are undone, and rebuilds."""
    timeline, at, older = Timeline(seed=int(rng.integers(1 << 30))), 0, None
    for _ in range(60):
        at += int(rng.integers(1, 30))
        kind = rng.random()
        height, width = timeline.image.shape[:2]
        if kind < 0.05:
            turned = rng.random() < 0.5
            timeline.lose(at, size=(312, 320) if width == 320 and turned else None,
                          rotation=int(rng.choice([0, 90, 180, 270])) if turned else None)
            at, older = at + 400, None
        elif kind < 0.25 and older is not None:
            timeline.show(at, older, [(0, 0, width, height)])
        else:
            older = timeline.image
            rects = []
            for _ in range(rng.integers(1, 4)):
                left, top = int(rng.integers(width - 1)), int(rng.integers(height - 1))
                rects.append((left, top, int(rng.integers(left + 1, width + 1)), int(rng.integers(top + 1, height + 1))))
            timeline.draw(at, *(rects if rng.random() < 0.8 else [(0, 0, width, height)]))
    return timeline, at


def advance(camera, player, ms):
    """Let capture run to a time, or until a full "block" queue holds it back."""
    with player._changed:
        player.caught_up = False
    player.play_until(ms, lambda: player.caught_up or (
        camera._tile_stream.held_back()))


@pytest.mark.parametrize("part", range(4))
@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_every_map_matches_a_full_pixel_scan(replay, monkeypatch, policy, part):  # noqa: F811
    monkeypatch.setattr(consumers, "WHOLE_FRAME_TILES", 1)
    rng = np.random.default_rng([SEED, QUEUE_POLICIES.index(policy), part])
    timeline, end = random_timeline(rng)
    region = (10, 20, 300, 290) if part == 3 else None
    camera, player, consumer = stream(replay, timeline, pool=[2, 2, 5, 4][part], policy=policy, region=region)
    seen, unfinished = Counter(), None
    while player.now < end:
        goal = min(end, player.now + int(rng.integers(1, 90)))
        advance(camera, player, goal)
        for _ in range(rng.integers(0, 4)):
            if not main(camera)._queue and unfinished is None:
                break
            call = "get_latest_tiles" if rng.random() < 0.5 else "get_next_tiles"
            frame = consumer.take(call, tight_rectangles=bool(rng.random() < 0.3))
            if frame is None:           # dropped by a rebuild
                unfinished = None
                break
            seen[frame.changes.reason] += 1
            seen["offered again"] += unfinished == frame.frame_id
            if rng.random() < 0.7:
                consumer.finish(frame)
                unfinished = None
            else:
                frame.release()
                unfinished = frame.frame_id
                seen["failed"] += 1
    assert seen["changed"] > 5 and seen["failed"] > 2 and seen["initial"], seen
    assert camera.last_capture_error == "" or camera.recovery_count


def test_a_slow_consumer_gets_everything_it_skipped(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B, C))
    player.play_to(50)
    assert consumer.handle().reason == "initial"
    player.play_to(350)
    changes = consumer.handle()
    assert changes.indices == (0, 1, 4, 5, 7, 8)
    assert changes.accumulated_frames == 3
    stats = camera.stream_stats
    assert (stats["frames_captured"], stats["frames_consumed"], stats["stale_frames_replaced"]) == (4, 2, 2)


def test_a_change_that_was_undone_is_not_reported(replay):  # noqa: F811
    timeline = Timeline()
    first = timeline.image
    timeline.draw(100, A)
    timeline.show(200, first, [A])
    camera, player, consumer = stream(replay, timeline)
    player.play_to(50)
    consumer.handle()
    player.play_to(250)
    assert consumer.handle().reason == "identical"


def test_block_delivers_every_frame_in_order(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B, C, A, B, every=1), policy="block", pool=3)
    maps = []
    for _ in range(6):
        player.play_until(1000, lambda: main(camera)._queue)
        maps.append(consumer.handle("get_next_tiles"))
    assert sum(m.accumulated_frames for m in maps[1:]) + maps[0].accumulated_frames == 6
    assert [m.since for m in maps[1:]] == [m.frame_id for m in maps[:-1]]
    assert [m.frame_id.sequence for m in maps] == list(range(1, 7))


# --------------------------------------------------------------------------
# a frame counts only when it was handled
# --------------------------------------------------------------------------

def test_a_frame_whose_handling_failed_is_offered_again_on_a_still_screen(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A))
    player.play_to(50)
    consumer.handle()
    player.play_to(5000)
    with pytest.raises(ZeroDivisionError):
        with consumer.take() as failed:
            1 / 0
    assert failed.released
    again = consumer.take()
    assert again.frame_id == failed.frame_id and again.changes.indices == (0,)
    consumer.finish(again)
    assert camera.stream_stats["frames_consumed"] == 2, "the same frame counts once"
    assert camera.get_latest_tiles() is None


def test_a_with_block_finishes_the_frame(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B))
    player.play_to(50)
    with camera.get_latest_tiles() as frame:
        pass
    assert frame.released
    player.play_to(150)
    with camera.get_latest_tiles() as second:
        second.release()        # early, to give the pixels back
        with pytest.raises(BufferReleasedError):
            second.tiles
    assert second.changes.since == frame.frame_id
    player.play_to(250)
    assert camera.get_latest_tiles().changes.since == second.frame_id


def test_a_newer_frame_covers_the_one_that_failed(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B))
    player.play_to(50)
    consumer.handle()
    player.play_to(150)
    consumer.take().release()
    player.play_to(250)
    assert consumer.handle().indices == (0, 4, 5, 7, 8)


def test_in_order_the_failed_frame_comes_before_the_next(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B), policy="block", pool=5)
    player.play_to(250)
    first = consumer.take("get_next_tiles")
    first.release()
    again = consumer.take("get_next_tiles")
    assert again.frame_id == first.frame_id
    consumer.finish(again)
    assert consumer.handle("get_next_tiles").indices == (0,)
    assert consumer.handle("get_next_tiles").indices == (4, 5, 7, 8)


def test_the_newest_is_offered_again_before_an_older_one(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B), policy="drop_oldest", pool=4)
    player.play_to(250)
    newest = consumer.take()
    newest.release()
    again = consumer.take()
    assert again.frame_id == newest.frame_id
    consumer.finish(again)
    older = consumer.take()
    assert older.frame_id.sequence == newest.frame_id.sequence - 1
    assert older.changes.indices == (4, 5, 7, 8), "the same tiles, seen from the other side"


def test_a_failed_newest_frame_is_not_lost_by_reading_older_ones(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B), policy="drop_oldest", pool=5)
    player.play_to(250)
    consumer.take().release()
    sequences = []
    for _ in range(3):
        frame = consumer.take("get_next_tiles")
        consumer.finish(frame)
        sequences.append(frame.frame_id.sequence)
    assert sequences == [1, 2, 3]
    assert camera.get_next_tiles() is None


def test_taking_the_next_frame_gives_up_on_the_last(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B))
    player.play_to(50)
    first = camera.get_latest_tiles()
    player.play_to(150)
    second = camera.get_latest_tiles()
    with pytest.raises(RuntimeError, match="before this one was finished"):
        first.finish()
    assert second.changes.since is None
    second.finish()


# --------------------------------------------------------------------------
# freshness, interruptions, refusals
# --------------------------------------------------------------------------

def test_expired_frames_are_skipped_and_their_changes_are_not(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B, C), policy="block", pool=3, max_age_ms=30)
    player.play_to(20)
    consumer.handle("get_next_tiles")
    player.play_until(1000, camera._tile_stream.held_back)       # A and B wait; C cannot come in
    player.now += 100
    taken = []
    reader = threading.Thread(target=lambda: taken.append(consumer.take("get_next_tiles")))
    reader.start()
    reader.join(5)
    assert camera.stream_stats["frames_expired"] == 2
    assert taken[0].changes.indices == (0, 1, 4, 5, 7, 8)


@pytest.mark.parametrize("fresh", [True, False])
def test_an_unfinished_frame_expires_like_any_other(replay, fresh):  # noqa: F811
    """On a still screen it stays current for as long as capture sees that."""
    camera, player, consumer = stream(replay, drawing(A), max_age_ms=50)
    player.play_to(110)
    consumer.take().release()
    player.play_to(4000)
    if fresh:
        assert consumer.take().frame_id.sequence == 2
    else:
        with camera._dup_lock():        # capture stalled
            player.now += 60
            assert camera.get_latest_tiles() is None
        assert camera.stream_stats["frames_expired"] == 1


@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_after_an_outage_every_tile_is_reported(replay, policy):  # noqa: F811
    timeline = drawing(A)
    timeline.outage(200, 60_000)
    timeline.draw(62_000, B)
    camera, player, consumer = stream(replay, timeline, policy=policy, pool=4)
    player.play_to(50)
    consumer.handle()
    player.play_to(150)
    failed = consumer.take()
    failed.release()
    player.play_to(30_000)
    assert camera.suspended_reason
    if policy == "latest":
        assert main(camera)._unfinished is None, "no longer what the screen shows"
    player.play_to(61_500)
    changes = consumer.handle()
    assert (changes.reason, len(changes.indices)) == ("reset", 9)
    player.play_to(62_100)
    assert consumer.handle().indices == (4, 5, 7, 8)


def test_hdr_is_refused_and_the_stream_recovers(replay, monkeypatch):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B, C, A))
    player.play_to(50)
    consumer.handle()
    monkeypatch.setattr(FakeTexture, "dxgi_format", 10)
    player.play_to(250)
    with pytest.raises(ValueError, match="BGRA8 SDR"):
        camera.get_latest_tiles()
    assert "BGRA8 SDR" in camera.last_capture_error
    monkeypatch.setattr(FakeTexture, "dxgi_format", 87)
    player.play_to(350)
    with camera.get_latest_tiles() as frame:
        assert frame.changes.reason == "reset" and len(frame.changes.indices) == 9
    player.play_to(450)
    with camera.get_latest_tiles() as frame:
        assert frame.changes.indices == (0,)
    assert camera.get_latest_tiles() is None, "nothing new, and no longer refused"


# --------------------------------------------------------------------------
# beside the other calls
# --------------------------------------------------------------------------

@pytest.mark.parametrize("settings, options, message", [
    ({"output_color": "RGB"}, {}, "BGRA8 SDR"),
    ({}, {"video_mode": True}, "video_mode"),
])
def test_what_cannot_be_streamed_as_tiles(replay, settings, options, message):  # noqa: F811
    camera, _ = replay(Timeline(), **settings)
    with pytest.raises(ValueError, match=message):
        camera.start(tiles=True, **options)
    assert not camera.is_capturing


def test_a_window_cannot_be_streamed_as_tiles(replay):  # noqa: F811
    camera, _ = replay(Timeline())
    camera._backend_name = "wgc"
    with pytest.raises(ValueError, match="DXGI"):
        camera.start(tiles=True)


READERS = "get_latest_frame", "get_next_frame", "get_latest_frame_buffer", "get_next_frame_buffer"


def test_each_kind_of_stream_has_its_own_readers(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A))
    player.play_to(50)
    for call in READERS:
        with pytest.raises(RuntimeError, match="get_latest_tiles"):
            getattr(camera, call)()
    with pytest.raises(ValueError, match="get_latest_tiles"):
        camera.grab_tiles()
    consumer.handle()
    camera.stop()
    assert camera.get_latest_tiles() is None and camera.get_next_tiles() is None, "stopped"
    player.start()
    for call in ("get_latest_tiles", "get_next_tiles"):
        with pytest.raises(RuntimeError, match="tiles=True"):
            getattr(camera, call)()
    player.play_to(150)
    assert camera.get_latest_frame() is not None


def test_grab_tiles_stays_relative_to_its_own_last_frame(replay):  # noqa: F811
    camera, player = replay(drawing(A, B))
    with camera.grab_tiles() as before:
        pass
    player.start(tiles=True)
    player.play_to(150)
    with camera.get_latest_tiles() as frame:
        assert frame.changes.reason == "initial"
    camera.stop()
    player.horizon = float("inf")       # one-shot calls move the clock themselves
    after = None
    while after is None:
        after = camera.grab_tiles()
    assert after.changes.since == before.frame_id
    assert after.changes.indices == (0, 4, 5, 7, 8)


def test_a_new_start_begins_with_every_tile(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B))
    player.play_to(50)
    held = consumer.take()
    camera.stop()
    assert held.materialize().shape == (312, 320, 4), "a frame outlives its stream"
    player.start(tiles=True)
    player.play_to(150)
    held.finish()
    with camera.get_latest_tiles() as frame:
        assert frame.changes.reason == "initial"


def test_leases_are_limited_and_come_back(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B, C))
    held = []
    for at in (50, 150):
        player.play_to(at)
        held.append(camera.get_latest_tiles())
    player.play_to(250)
    with pytest.raises(PoolExhaustedError):
        camera.get_latest_tiles()
    assert len(main(camera)._queue) == 1, "refused before it took the frame"
    held[0].release()
    camera.get_latest_tiles().finish()
    held[1].release()
    for _ in range(3):
        assert camera.get_latest_tiles() is None        # an empty wait keeps no slot
    assert main(camera)._leases._free == 2


def test_stop_and_release_let_go_of_everything(replay):  # noqa: F811
    import gc
    camera, player, consumer = stream(replay, drawing(A, B), policy="block", pool=5)
    player.play_to(250)
    consumer.handle("get_next_tiles")
    camera.stop()
    gc.collect()
    assert not [o for o in gc.get_objects() if type(o) is consumers._Snapshot]
    assert main(camera)._unfinished is None and not main(camera)._queue


def test_one_buffer_is_enough_for_tiles(replay, monkeypatch):  # noqa: F811
    warnings = []
    monkeypatch.setattr(capture_module.logger, "warning", warnings.append)
    camera, player, consumer = stream(replay, drawing(A, B), pool=1, policy="drop_oldest")
    for at in (50, 150, 250):
        player.play_to(at)
        consumer.handle()
    assert not warnings


def test_only_what_changed_is_read_back(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A))
    player.play_to(50)
    player.play_to(150)
    assert camera._last_tile_capture_cost["gpu_readback_bytes"] == 128 * 128 * 4


def test_a_viewer_thread_rebuilds_the_screen_from_tiles(replay):  # noqa: F811
    """Consumer and capture on their own threads, one failure in four."""
    timeline = drawing(*[(A, B, C)[n % 3] for n in range(300)], every=1)
    camera, player, _ = stream(replay, timeline, target_fps=0)
    own, errors, frames = None, [], Counter()
    stop = threading.Event()

    def view():
        nonlocal own
        n = 0
        try:
            while not stop.is_set():
                frame = camera.get_latest_tiles()
                if frame is None:
                    continue
                n += 1
                try:
                    with frame:
                        if n % 4 == 0:
                            raise KeyError
                        if own is None:
                            own = np.zeros((312, 320, 4), np.uint8)
                        for tile, (left, top, right, bottom) in zip(frame.tiles, frame.changes.rectangles):
                            own[top:bottom, left:right] = tile
                        assert np.array_equal(own, frame.materialize())
                        frames["handled"] += 1
                except KeyError:
                    frames["failed"] += 1
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=view)
    thread.start()
    for at in range(0, 320, 4):
        player.play_to(at)
        threading.Event().wait(0.002)
    final = timeline.image
    assert wait_until(lambda: errors or (own is not None and np.array_equal(own, final))), frames
    stop.set()
    thread.join(5)
    assert not errors, errors[0]
    assert frames["handled"] > 10 and frames["failed"] > 3
