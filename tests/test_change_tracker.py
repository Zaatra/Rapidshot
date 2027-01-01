"""camera.track_changes(): one change history for each consumer.

What a map has to say comes from a plain scan of the two images, and which image
a tracker returned last is remembered here, not asked of it.
"""
import gc
import threading

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from _replay import FakeDuplicator, FakeStageSurface, FakeTexture, Timeline, as_desktop, replay  # noqa: E402,F401
import rapidshot  # noqa: E402
from rapidshot._consumers import ConsumerHistory  # noqa: E402
from rapidshot.memory_pool import BaseMemoryPool, PoolExhaustedError  # noqa: E402
from test_change_map_fuzz import JUNK, SEED, check, scan  # noqa: E402

A, B, FAR = (0, 0, 40, 40), (130, 0, 180, 60), (200, 200, 300, 300)
IMAGE = 320 * 312 * 4
CALLS = "grab_tiles", "grab_with_changes"


def drawing(*rects, every=100):
    timeline = Timeline()
    for number, rect in enumerate(rects, 1):
        timeline.draw(number * every, rect)
    return timeline


def screen(player, region=None):
    shown = player.timeline.on_screen(player.now)
    image = as_desktop(shown.image, shown.rotation)
    left, top, right, bottom = region or (0, 0, image.shape[1], image.shape[0])
    return image[top:bottom, left:right]


def pixels_of(frame):
    return frame.pixels if isinstance(frame, rapidshot.ChangedFrame) else frame.materialize()


class Consumer:
    """A tracker, and what it returned last."""

    def __init__(self, camera, player, region=None):
        self.camera, self.player, self.region = camera, player, region
        self.tracker = camera.track_changes(region)
        self.image = self.id = self.generation = None
        self.held = []

    def grab(self, call, tight=False):
        frame = getattr(self.tracker, call)(tight_rectangles=tight)
        if frame is None:
            return None
        image = pixels_of(frame).copy()
        assert np.array_equal(image, screen(self.player, self.region)), "not what the screen shows"
        changes = frame.changes
        if changes.since is None:
            assert self.image is None or self.generation != self.camera.generation, "a needless baseline"
            check(changes, None, image, tight=tight)
        else:
            assert changes.since == self.id, "relative to something this tracker did not return last"
            check(changes, self.image, image, tight=tight)
        if call == "grab_tiles":
            for tile, (left, top, right, bottom) in zip(frame.tiles, changes.rectangles):
                assert np.array_equal(tile, image[top:bottom, left:right])
        self.image, self.id, self.generation = image, frame.frame_id, self.camera.generation
        return frame

    def keep(self, frame, image):
        self.held.append((frame, image))


def random_timeline(rng, rotation):
    timeline, at, older = Timeline(300, 270, rotation, seed=rotation), 0.0, []
    for _ in range(1200):
        at += float(rng.choice([1, 4, 16, 30]))
        height, width = timeline.image.shape[:2]
        what = rng.random()
        if what < 0.008:
            timeline.lose(at, refusals=int(rng.integers(0, 3)))
            at += float(rng.choice([0, 4000]))
        elif what < 0.016:
            timeline.lose(at, size=[(300, 270), (129, 260), (257, 128)][rng.integers(3)],
                          rotation=int(rng.choice([0, 90, 180, 270])))
        elif what < 0.05:
            timeline.move_cursor(at)
        elif what < 0.3 and older and older[-1].shape == timeline.image.shape:
            timeline.show(at, older[-1], [(0, 0, width, height)])       # back to what it was
        elif what < 0.5:
            timeline.draw(at, (0, 0, width, height))
        else:
            left, top = int(rng.integers(width)), int(rng.integers(height))
            timeline.draw(at, (left, top, min(left + int(rng.integers(1, 150)), width),
                               min(top + int(rng.integers(1, 150)), height)))
        older = [*older, timeline.image][-2:]
    return timeline, at


class Interrupted(Exception):
    pass


@pytest.mark.parametrize("part", range(3))
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.old_form
def test_every_map_of_every_tracker_matches_a_full_pixel_scan(replay, monkeypatch, rotation, part):  # noqa: F811
    """Trackers that come and go, both methods, other calls and failures, in any order."""
    rng = np.random.default_rng([SEED, 41, rotation, part])
    timeline, end = random_timeline(rng, rotation)
    camera, player = replay(timeline, pool_size_frames=4)
    consumers, taken, seen = [], False, dict.fromkeys(("frames", "nothing", "failed", "outside", "skipped"), 0)
    while player.now < end:
        if len(consumers) < 4 and rng.random() < (1 if not consumers else 0.05):
            region = None
            if rng.random() < 0.5:
                left, top = int(rng.integers(camera.width - 1)), int(rng.integers(camera.height - 1))
                region = (left, top, int(rng.integers(left, camera.width)) + 1,
                          int(rng.integers(top, camera.height)) + 1)
            consumers.append(Consumer(camera, player, region))
        if rng.random() < 0.15:
            player.skip_to(player.now + float(rng.integers(1, 80)))
        if rng.random() < 0.1:
            frame = getattr(camera, str(rng.choice(["grab", *CALLS])))()
            if frame is not None:
                taken = True
                frame.release()
            continue
        consumer = consumers[rng.integers(len(consumers))]
        call, tight = str(rng.choice(CALLS)), bool(rng.integers(2))
        if rng.random() < 0.05:
            with monkeypatch.context() as patch:
                def fail(*args, **kwargs):
                    raise Interrupted

                where = (ConsumerHistory, "changes") if rng.random() < 0.5 else (BaseMemoryPool, "checkout")
                patch.setattr(*where, fail)
                try:
                    frame = consumer.grab(call, tight)
                    if frame is not None:       # It needed no buffer, say
                        frame.release()
                except Interrupted:
                    seen["failed"] += 1
                except ValueError as error:
                    assert "not on the captured screen" in str(error)
            continue
        try:
            last = consumer.id
            frame = consumer.grab(call, tight)
        except ValueError as error:
            assert "not on the captured screen" in str(error)
            assert consumer.region[2] > camera.width or consumer.region[3] > camera.height
            seen["outside"] += 1
            if rng.random() < 0.2:
                consumer.tracker.close()
                consumers.remove(consumer)
            continue
        if frame is None:
            if camera._last_grab_unchanged and not taken:
                assert np.array_equal(consumer.image, screen(player, consumer.region)), "said nothing was new"
                seen["nothing"] += 1
        else:
            seen["frames"] += 1
            seen["skipped"] += last is not None and frame.frame_id.sequence > last.sequence + 1
            taken = False
            if call == "grab_with_changes":
                frame.pixels[...] = JUNK        # It is the caller's
            consumer.keep(frame, None if call == "grab_with_changes" else consumer.image)
        while len(consumer.held) > int(rng.integers(0, 2)):
            held, image = consumer.held.pop(0)
            if image is not None:
                assert np.array_equal(held.materialize(), image), "a frame in use was written to"
            held.release()
        if rng.random() < 0.02:
            for held, _ in consumer.held:
                held.release()
            consumer.tracker.close()
            consumers.remove(consumer)
    assert seen["frames"] > 300 and seen["nothing"] and seen["failed"] and seen["skipped"], seen


def test_both_methods_share_one_history_and_cost_one_read(replay):  # noqa: F811
    camera, player = replay(drawing(A, B, FAR))
    consumer = Consumer(camera, player)
    consumer.grab("grab_with_changes").release()
    log = camera._device.im_context.log
    for number, (call, tiles) in enumerate([("grab_tiles", (0,)), ("grab_with_changes", (1,)),
                                            ("grab_tiles", (4, 5, 7, 8))], 1):
        player.skip_to(100 * number)
        log.clear()
        with consumer.grab(call) as frame:
            assert frame.changes.indices == tiles
            assert frame.changes.fallback_reason is None, "the dirty rectangles were not used"
        assert all((right - left, bottom - top) != (320, 312)
                   for name, (left, top, right, bottom, *_) in [e for e in log if e[0] == "copy"]), "a full read"
    assert camera.memory_stats()["tile_bytes"] == IMAGE and not camera.memory_stats()["history_bytes"]


def test_what_one_tracker_captured_is_there_for_the_others(replay):  # noqa: F811
    """Windows delivers each update once, and the screen may then stay still."""
    camera, player = replay(drawing(A))
    first, second = Consumer(camera, player), Consumer(camera, player)
    first.grab("grab_tiles").release()
    second.grab("grab_with_changes").release()
    player.skip_to(100)
    copies = [e for e in camera._device.im_context.log if e[0] == "copy"]
    with first.grab("grab_tiles") as one, second.grab("grab_tiles") as other:
        assert one.frame_id == other.frame_id and one.changes.indices == other.changes.indices == (0,)
    assert len([e for e in camera._device.im_context.log if e[0] == "copy"]) == len(copies) + 1
    assert first.grab("grab_tiles") is second.grab("grab_with_changes") is None
    assert len(FakeDuplicator.built) == 1


@pytest.mark.old_form
def test_the_old_calls_keep_their_own_histories(replay):  # noqa: F811
    """Until 3.0, trackers or not, each compares with what that call returned."""
    camera, player = replay(drawing(A, B, FAR))
    tiles = camera.grab_tiles()
    player.skip_to(100)
    with camera.track_changes() as tracker:
        tracker.grab_tiles().release()
        player.skip_to(200)
        with camera.grab_with_changes() as whole:
            assert whole.changes.since is None
        player.skip_to(300)
        with camera.grab_tiles() as frame:
            assert frame.changes.since == tiles.frame_id
            assert frame.changes.indices == (0, 1, 4, 5, 7, 8)
    tiles.release()


@pytest.mark.parametrize("call", CALLS)
def test_a_new_tracker_gets_the_still_screen_although_another_call_had_it(replay, call):  # noqa: F811
    camera, player = replay(drawing(A, every=5000))
    kept = camera.grab_tiles()
    consumer = Consumer(camera, player)
    frame = consumer.grab(call) or consumer.grab(call)
    assert frame.changes.reason == "initial"
    frame.release()
    for _ in range(5):
        assert consumer.grab(call) is None
    assert len(FakeDuplicator.built) == 2, "restarted once"
    player.skip_to(5000)
    with camera.grab_tiles() as after:
        assert after.changes.since == kept.frame_id and after.changes.indices == (0,)
    kept.release()


def test_an_update_another_call_took_is_covered_by_the_next_map(replay):  # noqa: F811
    camera, player = replay(drawing(A, FAR))
    consumer = Consumer(camera, player)
    consumer.grab("grab_tiles").release()
    player.skip_to(100)
    camera.grab().release()
    assert consumer.grab("grab_tiles") is None, "an old image is not offered as the newest"
    player.skip_to(200)
    with consumer.grab("grab_tiles") as frame:
        assert frame.changes.indices == (0, 4, 5, 7, 8)


def test_a_full_pool_or_no_lease_loses_nothing(replay):  # noqa: F811
    camera, player = replay(drawing(A, B), pool_size_frames=1)
    consumer = Consumer(camera, player)
    held = consumer.grab("grab_tiles")
    buffer = Consumer(camera, player).grab("grab_with_changes")
    player.skip_to(100)
    for call in CALLS:
        with pytest.raises(PoolExhaustedError, match="Release a"):
            consumer.grab(call)
    held.release()
    buffer.release()
    buffer.release()
    with consumer.grab("grab_with_changes") as frame:
        assert frame.changes.indices == (0,)


def test_a_stream_in_between_does_not_move_a_tracker(replay):  # noqa: F811
    camera, player = replay(drawing(A, B, FAR, every=1000))
    consumer = Consumer(camera, player)
    player.horizon = 0
    consumer.grab("grab_tiles").release()
    player.start(tiles=True)
    with pytest.raises(ValueError, match="one-shot capture only"):
        consumer.tracker.grab_tiles()
    player.play_to(2500)
    with camera.wait_for_change(after=None, timeout=2) as frame:
        assert frame.changes.reason == "initial"
    camera.stop()
    player.horizon = float("inf")
    player.skip_to(3000)
    with consumer.grab("grab_with_changes") as frame:
        assert frame.changes.indices == (0, 1, 4, 5, 7, 8)


def test_protected_content_seen_by_another_call_resets_the_trackers(replay):  # noqa: F811
    """What it covered may have changed without a dirty rectangle."""
    camera, player = replay(drawing(A, B))
    consumer = Consumer(camera, player)
    consumer.grab("grab_tiles").release()
    camera.grab_tiles()
    camera._duplicator.protected_content_detected = True
    assert camera.grab_tiles() is None
    assert camera._tracked().history.images() == []
    camera._duplicator.protected_content_detected = False


def test_what_cannot_be_tracked(replay, monkeypatch):  # noqa: F811
    camera, player = replay(drawing(A), region=(0, 0, 200, 200))
    for region in ((0, 0, 201, 200), (5, 5, 5, 9), (-1, 0, 9, 9)):
        with pytest.raises(ValueError):
            camera.track_changes(region)
    tracker = camera.track_changes((10, 10, 200, 150))
    assert tracker.region == (10, 10, 200, 150) and not tracker.closed
    with monkeypatch.context() as patch:
        patch.setattr(FakeTexture, "dxgi_format", 10, raising=False)
        with pytest.raises(ValueError, match="SDR"):
            tracker.grab_tiles()
    tracker.close()
    tracker.close()
    with pytest.raises(RuntimeError, match="after close"):
        tracker.grab_tiles()
    last = camera.track_changes()
    camera.release()
    assert last.closed
    with pytest.raises(RuntimeError, match="released"):
        last.grab_with_changes()
    with pytest.raises(RuntimeError, match="released"):
        camera.track_changes()


def test_rgb_cameras_are_refused(replay):  # noqa: F811
    camera, _ = replay(drawing(A), output_color="RGB")
    with pytest.raises(ValueError, match="BGRA8"):
        camera.track_changes()


def test_the_last_tracker_frees_the_shared_image(replay):  # noqa: F811
    camera, player = replay(drawing(*[(0, 0, 320, 312)] * 4))
    first, second = Consumer(camera, player), Consumer(camera, player)
    first.grab("grab_tiles").release()
    second.grab("grab_tiles").release()
    assert camera.memory_stats()["tile_bytes"] == IMAGE, "shared"
    for at in (100, 200, 300):
        player.skip_to(at)
        first.grab("grab_tiles").release()
    assert camera.memory_stats()["tile_bytes"] == 2 * IMAGE, "the newest, and what the second one compares with"
    second.tracker.close()
    assert camera.memory_stats()["tile_bytes"] == IMAGE
    first.tracker = None        # without close()
    gc.collect()
    assert camera.memory_stats()["tile_bytes"] == 0 == camera.memory_stats()["spare_bytes"]


def test_a_failed_read_starts_every_tracker_over(replay, monkeypatch):  # noqa: F811
    camera, player = replay(drawing(A, B))
    first, second = Consumer(camera, player), Consumer(camera, player)
    first.grab("grab_tiles").release()
    second.grab("grab_tiles").release()
    player.skip_to(100)
    with monkeypatch.context() as patch:
        patch.setattr(FakeStageSurface, "null_bits", True)
        assert first.tracker.grab_tiles() is None
    for consumer in (first, second):
        frame = consumer.tracker.grab_tiles() or consumer.tracker.grab_tiles()
        with frame:
            assert frame.changes.since is None and frame.changes.reason == "reset"
            assert np.array_equal(frame.materialize(), screen(player))


def test_a_tracked_frame_can_be_waited_for(replay):  # noqa: F811
    """It keeps its pixels, so wait_for_change() can compare with it."""
    camera, player = replay(drawing(A, every=1000))
    player.horizon = 0
    with camera.track_changes() as tracker:
        base = tracker.grab_tiles()
    player.start(tiles=True)
    player.play_to(1100)
    with camera.wait_for_change(after=base, timeout=2) as frame:
        assert frame.changes.indices == tuple(scan(base.materialize(), screen(player))) == (0,)
    base.release()


def test_trackers_in_threads_of_their_own(replay):  # noqa: F811
    """Whoever captures an update, each thread can rebuild every image from its own maps."""
    camera, player = replay(drawing(*[A, B, FAR] * 60, every=7), pool_size_frames=4)
    problems, counts = [], []

    def follow(region, call):
        try:
            with camera.track_changes(region) as tracker:
                image = last = None
                frames = 0
                while player.now < 180 * 7:
                    frame = getattr(tracker, call)()
                    if frame is None:
                        continue
                    with frame:
                        now = pixels_of(frame).copy()
                    if image is not None:
                        assert frame.changes.since == last
                        for left, top, right, bottom in frame.changes.rectangles:
                            image[top:bottom, left:right] = now[top:bottom, left:right]
                        assert np.array_equal(image, now), "a change was missed"
                    image, last, frames = now, frame.frame_id, frames + 1
                counts.append(frames)
        except BaseException as error:
            problems.append(error)

    threads = [threading.Thread(target=follow, args=options) for options in (
        (None, "grab_tiles"), (None, "grab_with_changes"), ((100, 0, 290, 260), "grab_tiles"))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not problems and len(counts) == 3, problems
    assert sum(counts) > 180, counts
