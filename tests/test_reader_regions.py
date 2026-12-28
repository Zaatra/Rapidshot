"""Readers with a region and a max_rate of their own: camera.add_reader(region=, max_rate=).

A region's map must be what a full comparison of the region alone says, with
tiles counted from its own corner. A frame arrives only if the region changed,
and no change may go missing: once nothing is on offer, the reader has what the
screen shows.
"""
import threading
import time
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot._consumers as consumers  # noqa: E402
from _replay import QPC_PER_MS, Timeline, as_desktop, replay, wait_until  # noqa: E402,F401
from rapidshot.capture import QUEUE_POLICIES  # noqa: E402
from rapidshot.changes import _rectangles  # noqa: E402
from test_change_map_fuzz import SEED, scan, tile_grid  # noqa: E402
from test_tile_stream import advance, drawing, random_timeline, stream  # noqa: E402

SCREEN = (320, 312)
CORNER = (100, 100, 290, 300)       # touches captured tiles 0-8, lines up with none
FAR = (0, 0, 40, 40)                # in none of the region's captured tiles but 0
BESIDE = (60, 60, 90, 90)           # in captured tile 0, not in CORNER
INSIDE = (110, 110, 120, 115)       # in captured tile 0 and in CORNER


class RegionConsumer:
    """Checks every map against the region's own pixels."""

    def __init__(self, camera, player, **options):
        self.player = player
        self.source = camera.add_reader(**options)
        self.region = options.get("region")
        self.image = self.id = None

    def take(self, call="get_latest_tiles", tight=False):
        frame = getattr(self.source, call)(tight_rectangles=tight)
        if frame is None:
            return None
        changes, now = frame.changes, frame.materialize()
        self.player.number_of(now, self.region)
        if self.region is not None:
            assert changes.size == (self.region[2] - self.region[0], self.region[3] - self.region[1])
        grid = tile_grid(*changes.size)
        if self.id is None or self.id.generation != frame.frame_id.generation:
            assert changes.since is None and changes.reason == ("initial" if self.id is None else "reset")
            expected = dict(enumerate(grid))
        else:
            assert changes.since == self.id
            expected = scan(self.image, now)
            assert expected or self.region is None, "a frame without a change in the region"
        assert changes.indices == tuple(expected)
        assert changes.rectangles == tuple(grid[index] for index in expected)
        assert changes.tight_rectangles == (tuple(expected.values()) if tight else None)
        for tile, (left, top, right, bottom) in zip(frame.tiles, changes.rectangles):
            assert np.array_equal(tile, now[top:bottom, left:right]) and not tile.flags.writeable
        return frame

    def finish(self, frame):
        image = frame.materialize()
        frame.finish()
        self.image, self.id = image, frame.frame_id

    def handle(self, *args, **options):
        frame = self.take(*args, **options)
        self.finish(frame)
        return frame.changes

    @property
    def on_offer(self):
        reader = self.source
        return bool(reader._queue) or reader._unfinished is not None or reader._next is not None


def pass_time(camera, player, ms):
    """The clock stands still while capture is held back, unlike a real one."""
    advance(camera, player, player.now + ms)
    if camera._tile_stream.held_back():
        with camera._dup_lock():
            player.now += ms


def on_screen(timeline, region=None):
    image = as_desktop(timeline.presents[-1].image, timeline.presents[-1].rotation)
    return image if region is None else image[region[1]:region[3], region[0]:region[2]]


# --------------------------------------------------------------------------
# exact
# --------------------------------------------------------------------------

def random_region(rng, width, height):
    left, right = sorted(rng.choice(width + 1, 2, replace=False).tolist())
    top, bottom = sorted(rng.choice(height + 1, 2, replace=False).tolist())
    kind = rng.random()
    if kind < 0.2:                  # on the captured tiles' corner
        left, top = left // 128 * 128, top // 128 * 128
    elif kind < 0.3:
        return 0, 0, width, height
    return left, top, right, bottom


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("part", range(4))
def test_any_region_of_any_two_snapshots_matches_a_scan(monkeypatch, whole, part):
    """Tiles in pages of their own or in one image, few or many compared at once."""
    monkeypatch.setattr(consumers, "WHOLE_FRAME_TILES", [1, 4, 24, 1000][part])
    rng = np.random.default_rng([SEED, 77, whole, part])
    seen = Counter()
    for _ in range(12):
        width, height = (int(n) for n in rng.integers(1, 700, 2))
        if width * height < 2:
            continue
        rectangles = _rectangles(width, height)
        images = [rng.integers(0, 256, (height, width, 4), np.uint8)]
        for _ in range(5):
            image = images[int(rng.integers(len(images)))].copy() if rng.random() < 0.3 else images[-1].copy()
            for _ in range(rng.integers(0, 6)):
                x, y = int(rng.integers(width)), int(rng.integers(height))
                image[y:y + int(rng.choice([1, 9, 200])), x:x + int(rng.choice([1, 9, 200]))] ^= 1
            images.append(image)
        snapshots, epoch, last = [], object(), np.zeros(len(rectangles), np.int64)
        before = last
        for step, image in enumerate(images, 1):
            changed = list(range(len(rectangles))) if step == 1 else list(scan(images[step - 2], image))
            before, last = before.copy(), last.copy()
            before[changed] = last[changed]
            last[changed] = step
            if step == 1:
                before = last.copy()
            # One image, tiles of their own, or some of each, as while a busy screen calms down.
            shared = 0 if not whole else [1, 0.5, 1, 0][step % 4]
            pages, kept = [], image.copy()
            for l, t, r, b in rectangles:
                pages.append(kept if rng.random() < shared else image[t:b, l:r].tobytes())
                if pages[-1] is not kept:
                    kept[t:b, l:r] ^= 255       # It no longer holds what moved to a page of its own
            newest = consumers.ChangeSet(tuple(changed), (), (width, height), "changed", 0, 1, None)
            snapshots.append(consumers._Snapshot(tuple(pages), newest, rectangles, epoch, step, step, last, before))
        for _ in range(12):
            region = random_region(rng, width, height)
            left, top, right, bottom = region
            if (right - left) * (bottom - top) == 0:
                continue
            view = consumers.RegionView((width, height), region)
            a, b = (int(n) for n in rng.choice(len(images), 2, replace=False))
            expected = scan(images[a][top:bottom, left:right], images[b][top:bottom, left:right])
            for tight in (False, True):
                changes = consumers._changes_between(snapshots[a], snapshots[b], tight, view)
                assert changes.indices == tuple(expected), (region, a, b)
                assert changes.tight_rectangles == (tuple(expected.values()) if tight else None)
            pages = view.pages(snapshots[b])
            for index, (l, t, r, d) in enumerate(view.rectangles):
                tile = consumers._page_array(pages[index], (l, t, r, d))
                assert np.array_equal(tile, images[b][top + t:top + d, left + l:left + r])
            seen["changed" if expected else "same"] += 1
            if expected and not view.changed_in(snapshots[b]):
                seen["not in this one"] += 1
            if b and scan(images[b - 1][top:bottom, left:right], images[b][top:bottom, left:right]):
                assert view.changed_in(snapshots[b]), "the capture thread would have missed it"
    assert seen["changed"] > 20 and seen["same"] > 5, seen


@pytest.mark.parametrize("part", range(8))
def test_random_regions_rates_and_policies_miss_nothing(replay, monkeypatch, part):  # noqa: F811
    monkeypatch.setattr(consumers, "WHOLE_FRAME_TILES", 1)
    rng = np.random.default_rng([SEED, 992, part])
    timeline, end = random_timeline(rng)
    camera, player, _ = stream(replay, timeline, pool=int(rng.integers(2, 5)))
    seen, everyone = Counter(), []
    for number in range(5):
        options = {"policy": QUEUE_POLICIES[number % 3]}
        if number != 4:
            region = random_region(rng, 312, 312)       # on the screen either way it is turned
            if region[0] < region[2] and region[1] < region[3]:
                options["region"] = region
        if rng.random() < 0.6:
            options["max_rate"] = float(rng.choice([5, 20, 100]))
        consumer = RegionConsumer(camera, player, **options)
        consumer.chance, consumer.fails = rng.choice([1.0, 0.4]), rng.choice([0.0, 0.3])
        everyone.append(consumer)

    def read(consumer, fails):
        # Newest first can end on an older frame, where more than one waits.
        ordered = consumer.source._policy == "block" or rng.random() < 0.5
        frame = consumer.take("get_next_tiles" if ordered else "get_latest_tiles", tight=bool(rng.random() < 0.2))
        if frame is None:
            seen["nothing now"] += 1
            return False
        seen[frame.changes.reason] += 1
        if rng.random() < fails:
            frame.release()
            seen["failed"] += 1
        else:
            consumer.finish(frame)
        return True

    # The clock stands still while this reads, so a call that finds nothing only waits.
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.01)
    while player.now < end:
        pass_time(camera, player, int(rng.integers(1, 60)))
        for consumer in everyone:
            while rng.random() < consumer.chance and consumer.on_offer:
                if not read(consumer, consumer.fails):
                    break
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        pass_time(camera, player, 250)
        for consumer in everyone:
            while consumer.on_offer and read(consumer, 0):
                pass
        if player.caught_up and not any(consumer.on_offer for consumer in everyone):
            break
    for consumer in everyone:
        if consumer.source._policy != "drop_oldest":
            assert np.array_equal(consumer.image, on_screen(timeline, consumer.region)), consumer.source
    assert seen["changed"] > 5 and seen["initial"] >= 5, seen


def test_a_region_on_the_captured_tiles_copies_nothing(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing((0, 0, 40, 40)))
    reader = camera.add_reader(region=(128, 128, 320, 312))
    whole = camera.add_reader()
    player.play_to(50)
    with reader.get_latest_tiles() as part, whole.get_latest_tiles() as frame:
        assert [part._pages[n] is frame._pages[m] for n, m in enumerate((4, 5, 7, 8))] == [True] * 4
        assert part.materialize((100, 100, 190, 180)).tobytes() == frame.materialize((228, 228, 318, 308)).tobytes()
        with pytest.raises(ValueError):
            part.materialize((0, 0, 193, 10))


# --------------------------------------------------------------------------
# only when the region changed
# --------------------------------------------------------------------------

def test_changes_elsewhere_do_not_wake_it(replay, monkeypatch):  # noqa: F811
    """Neither in other captured tiles nor in the same one beside the region."""
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.05)
    camera, player, _ = stream(replay, drawing((0, 0, 40, 40), BESIDE, (300, 0, 320, 20), INSIDE))
    reader = RegionConsumer(camera, player, region=CORNER)
    small = RegionConsumer(camera, player, region=(300, 300, 320, 312))
    player.play_to(50)
    first = reader.handle()
    small.handle()
    player.play_to(350)
    assert reader.source.get_latest_tiles() is None
    player.play_to(450)
    changes = reader.handle()
    assert (changes.since, changes.indices, changes.accumulated_frames) == (first.frame_id, (0,), 4)
    assert not small.on_offer
    stats = reader.source.stream_stats
    assert (stats["frames_captured"], stats["frames_consumed"]) == (5, 2)
    assert stats["frames_unchanged"] + stats["stale_frames_replaced"] == 3
    assert small.source.stream_stats["frames_unchanged"] == 4
    assert reader.source._leases._free == 2


def test_a_change_that_was_undone_before_it_was_read_is_none(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.05)
    timeline = Timeline()
    before = timeline.image
    timeline.draw(100, INSIDE)
    timeline.show(200, before, [INSIDE])
    timeline.draw(300, INSIDE)
    camera, player, _ = stream(replay, timeline)
    reader = RegionConsumer(camera, player, region=CORNER)
    player.play_to(50)
    reader.handle()
    player.play_to(250)
    assert reader.source.get_latest_tiles() is None
    assert reader.source._changes._taken is None, "and keeps no frame for it"
    player.play_to(350)
    assert reader.handle().indices == (0,)


def test_changes_elsewhere_do_not_fill_a_block_readers_queue(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(*[(280, 0, 320, 40)] * 20, INSIDE, every=10))
    reader = RegionConsumer(camera, player, region=(0, 0, 128, 128), policy="block", max_buffer_len=3)
    player.play_to(500)
    assert camera.stream_stats["frames_captured"] == 22
    assert [reader.handle("get_next_tiles").frame_id.sequence for _ in range(2)] == [1, 22]


def test_a_still_region_stays_fresh_while_the_rest_moves(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE, *[(300, 0, 320, 40)] * 30, every=10))
    reader = RegionConsumer(camera, player, region=(100, 100, 128, 128), max_age_ms=30)
    player.play_to(310)
    assert reader.handle().frame_id.sequence == 2, "shown for 300 ms, and still"


def test_an_interruption_does_not_hide_what_was_withdrawn(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE, (300, 0, 320, 40)))
    reader = RegionConsumer(camera, player, region=(100, 100, 128, 128))
    player.play_to(50)
    reader.handle()
    player.play_to(150)
    assert reader.on_offer
    camera._tile_stream.interrupt(only_latest=True)
    assert not reader.on_offer
    player.play_to(250)
    assert reader.handle().indices == (0,), "the change that came before it"


def test_a_change_elsewhere_confirms_the_region_too(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    reader = camera.add_reader(region=(100, 100, 128, 128))
    newest = camera._tile_stream._newest.snapshot
    last = newest.last.copy()
    last[8] = newest.step + 1
    with camera._dup_lock():
        camera._tile_stream.deliver(newest._replace(step=newest.step + 1, last=last), 0, 12345)
        assert reader._showing.confirmed_qpc == 12345 and reader._showing.snapshot is newest


def test_without_a_region_a_change_that_was_undone_is_still_reported(replay):  # noqa: F811
    """Such a reader is told about every screen update, as it was before regions."""
    timeline = Timeline()
    before = timeline.image
    timeline.draw(100, INSIDE)
    timeline.show(200, before, [INSIDE])
    camera, player, consumer = stream(replay, timeline)
    player.play_to(50)
    consumer.handle()
    player.play_to(250)
    assert consumer.handle().reason == "identical"


def test_what_expired_comes_back_when_capture_sees_it_again(replay, monkeypatch):  # noqa: F811
    """Else a region that changes once a minute would miss a change for a minute."""
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.05)
    camera, player, _ = stream(replay, drawing(INSIDE))
    readers = [RegionConsumer(camera, player, region=CORNER, max_age_ms=50, policy=policy,
                                max_buffer_len=3) for policy in QUEUE_POLICIES]
    player.play_to(50)
    for reader in readers:
        reader.handle()
    player.play_to(150)
    with camera._dup_lock():
        player.now += 60
        for reader in readers:
            assert reader.source.get_latest_tiles() is None
            assert reader.source.get_next_tiles() is None
            assert reader.source.stream_stats["frames_expired"] == 1
    player.play_to(400)
    for reader in readers:
        assert reader.handle().indices == (0,)
        assert reader.source.stream_stats["frames_expired"] == 0
        assert reader.source.stream_stats["frames_consumed"] == 2


def test_a_waiting_reader_is_woken_when_an_expired_frame_is_seen_again(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    reader, results = camera.add_reader(region=CORNER, max_age_ms=50), []
    with camera._dup_lock():
        player.now += 60
        thread = threading.Thread(target=lambda: results.append((reader.get_latest_tiles(), time.perf_counter())))
        thread.start()
        assert wait_until(lambda: reader.stream_stats["frames_expired"] == 1)
    player.play_to(200)
    seen = time.perf_counter()
    thread.join(5)
    assert results[0][0] is not None and results[0][1] < seen + 0.3


def test_a_frame_already_on_its_way_does_not_push_one_out_of_a_full_block_queue(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    reader = RegionConsumer(camera, player, policy="block", max_buffer_len=1)
    assert camera._tile_stream.held_back()
    newest = camera._tile_stream._newest.snapshot
    with camera._tile_stream.lock:
        reader.source._put(newest._replace(step=newest.step + 1), (0, 0), 0, player.qpc())
    assert camera._tile_stream.held_back() and reader.source.stream_stats["consumer_drops"] == 0
    steps = []
    for _ in range(2):
        frame = reader.source.get_next_tiles()
        steps.append(reader.source._changes._taken.step)
        frame.finish()
    assert steps == [newest.step, newest.step + 1]


# --------------------------------------------------------------------------
# max_rate
# --------------------------------------------------------------------------

@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_max_rate_is_kept_and_the_last_change_is_not_lost(replay, monkeypatch, policy):  # noqa: F811
    """A change every 10 ms for 1 s, read as fast as possible, at 10 a second."""
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.002)
    timeline = drawing(*[(n, 0, n + 5, 5) for n in range(100)], every=10)
    camera, player, _ = stream(replay, timeline, pool=4)
    player.play_to(0)
    reader = RegionConsumer(camera, player, policy=policy, max_rate=10)
    quick = RegionConsumer(camera, player)
    times = []
    for at in range(0, 1500, 10):
        player.play_to(at)
        if quick.on_offer:
            quick.handle()
        if reader.on_offer:
            frame = reader.take("get_next_tiles")
            if frame is not None:
                times.append(at)
                reader.finish(frame)
    assert 10 <= len(times) <= 12, times
    assert min(b - a for a, b in zip(times, times[1:])) >= 90
    assert np.array_equal(reader.image, on_screen(timeline))
    stats = reader.source.stream_stats
    assert stats["max_rate"] == 10
    assert stats["frames_skipped"] + stats["frames_consumed"] == stats["frames_captured"] == 101
    assert quick.source.stream_stats["frames_consumed"] == 101, "nobody else is held to it"


def test_a_block_reader_at_a_low_rate_does_not_hold_capture_to_it(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(*[(n, 0, n + 5, 5) for n in range(100)], every=10))
    reader = RegionConsumer(camera, player, policy="block", max_rate=5, max_buffer_len=20)
    player.play_to(1300)
    assert camera.stream_stats["frames_captured"] == 101
    waiting = [reader.handle("get_next_tiles").frame_id.sequence for _ in range(len(reader.source._queue))]
    assert len(waiting) == 7 and waiting[0] == 1 and waiting == sorted(waiting)
    assert np.array_equal(reader.image, on_screen(player.timeline))


def test_latest_with_a_rate_hands_out_the_newest_not_the_first(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.01)
    camera, player, _ = stream(replay, drawing(*[(n, 0, n + 5, 5) for n in range(30)], every=10))
    reader = RegionConsumer(camera, player, max_rate=10)
    player.play_to(5)
    reader.handle()
    player.play_to(85)
    assert reader.source.get_latest_tiles() is None, "too soon"
    player.play_to(125)
    assert reader.handle().frame_id.sequence == 13


def test_a_failed_frame_is_retried_at_that_rate(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.005)
    camera, player, _ = stream(replay, Timeline())
    for policy in QUEUE_POLICIES:
        reader = RegionConsumer(camera, player, policy=policy, max_rate=10)
        start, tries = int(player.now), 0
        for at in range(start, start + 500, 10):
            player.play_to(at)
            frame = reader.take()
            if frame is not None:
                frame.release()
                tries += 1
        assert 4 <= tries <= 6, (policy, tries)
        assert reader.source.stream_stats["frames_consumed"] == 1


@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_waiting_ends_when_the_rate_allows_the_next(replay, monkeypatch, policy):  # noqa: F811
    """On the real clock, and with a capture thread that says nothing in between."""
    from rapidshot import frame as frame_module
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    monkeypatch.setattr(frame_module, "_qpc_now", lambda: int(time.perf_counter() * 1000 * QPC_PER_MS))
    camera._tile_stream._newest.confirmed_qpc = frame_module._qpc_now()
    reader = camera.add_reader(policy=policy, max_rate=5)
    monkeypatch.setattr(type(reader), "_still", lambda self, now: None)
    reader.get_latest_tiles().finish()
    started = time.perf_counter()
    newest = camera._tile_stream._newest.snapshot
    with camera._tile_stream.lock:
        reader._put(newest._replace(step=newest.step + 1), (0, 0), 0, frame_module._qpc_now())
    assert reader.get_latest_tiles() is not None
    assert 0.1 < time.perf_counter() - started < 0.5


@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_every_captured_frame_is_accounted_for_once(replay, monkeypatch, policy):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.002)
    rng = np.random.default_rng([SEED, 993, QUEUE_POLICIES.index(policy)])
    rects = [(INSIDE, BESIDE, (300, 0, 320, 20), (200, 200, 260, 290))[n] for n in rng.integers(0, 4, 80)]
    camera, player, _ = stream(replay, drawing(*rects, every=10), pool=3)
    player.play_to(0)
    readers = [camera.add_reader(policy=policy, region=region, max_rate=rate, max_buffer_len=3)
               for region in (None, CORNER) for rate in (None, 30)]
    while player.now < 900:
        advance(camera, player, player.now + int(rng.integers(1, 40)))
        for reader in readers:
            while (reader._queue or reader._unfinished) and rng.random() < 0.7:
                frame = getattr(reader, rng.choice(["get_latest_tiles", "get_next_tiles"]))()
                if frame is None:
                    break
                frame.finish() if rng.random() < 0.7 else frame.release()
        for reader in readers:
            waiting = [c for c in (*reader._queue, reader._next) if c is not None and not c.handed_out]
            stats = reader.stream_stats
            assert len(waiting) + sum(stats[key] for key in reader._counters) == stats["frames_captured"], stats
    assert readers[1].stream_stats["frames_skipped"] and readers[2].stream_stats["frames_unchanged"]


def test_being_a_little_late_does_not_slow_it_down(replay):  # noqa: F811
    camera, _, _ = stream(replay, Timeline())
    reader = camera.add_reader(max_rate=10)
    ms = QPC_PER_MS
    assert reader._after(100 * ms, 115 * ms) == 200 * ms
    assert reader._after(100 * ms, 190 * ms) == 290 * ms, "but after a pause it starts anew"
    assert camera.add_reader()._after(5.0, 7) == 0.0


# --------------------------------------------------------------------------
# where a region may be
# --------------------------------------------------------------------------

def test_a_region_is_in_screen_coordinates(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE), region=(50, 60, 300, 310))
    reader = RegionConsumer(camera, player, region=CORNER)
    player.play_to(50)
    reader.handle()
    player.play_to(150)
    assert reader.handle(tight=True).tight_rectangles[0][:2] == (10, 10)
    assert reader.source.region == CORNER and "region=(100, 100, 290, 300)" in repr(reader.source)
    for region in ((49, 60, 300, 310), (50, 59, 60, 70), (60, 60, 301, 70), (60, 60, 70, 311)):
        with pytest.raises(ValueError, match="inside the captured one"):
            camera.add_reader(region=region)


@pytest.mark.parametrize("options", [
    {"region": (0, 0, 400, 100)}, {"region": (10, 10, 10, 20)}, {"region": (1, 2, 3)}, {"region": "all"},
    {"max_rate": 0}, {"max_rate": -1}, {"max_rate": True}, {"max_rate": "5"}, {"max_rate": float("inf")},
    {"max_rate": float("nan")},
])
def test_settings_are_checked(replay, options):  # noqa: F811
    camera, _, _ = stream(replay, Timeline())
    with pytest.raises(ValueError):
        camera.add_reader(**options)
    assert len(camera._tile_stream._readers) == 1


def test_a_region_that_left_the_screen_says_so_and_comes_back(replay):  # noqa: F811
    timeline = Timeline()
    timeline.lose(100, size=(200, 200))
    timeline.lose(1500, size=SCREEN)
    camera, player, _ = stream(replay, timeline)
    lost, kept = (RegionConsumer(camera, player, region=region) for region in (CORNER, (10, 10, 150, 150)))
    player.play_to(50)
    lost.handle()
    kept.handle()
    player.play_to(1000)
    with pytest.raises(ValueError, match="not on the captured screen, which is now \\(0, 0, 200, 200\\)"):
        lost.source.get_latest_tiles()
    assert lost.source._leases._free == 2
    assert kept.handle().reason == "reset"
    player.play_to(2500)
    assert lost.handle().reason == "reset"


# --------------------------------------------------------------------------
# together
# --------------------------------------------------------------------------

def test_four_regions_cause_one_capture_a_frame(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.01)
    camera, player, _ = stream(replay, drawing((0, 0, 40, 40), (200, 200, 260, 290), (130, 0, 180, 50)))
    everyone = [RegionConsumer(camera, player, region=region) for region in (
        CORNER, (0, 0, 60, 60), (150, 150, 300, 300), (120, 0, 200, 140))]
    for at in (50, 150, 250, 350):
        player.play_to(at)
        for consumer in everyone:
            frame = consumer.take()
            if frame is not None:
                consumer.finish(frame)
                assert np.array_equal(consumer.image, on_screen(player.timeline, consumer.region)) or at < 350
    log = camera._device.im_context.log
    assert len([1 for event, _ in log if event == "copy"]) == 4, "one per screen update"
    assert camera.stream_stats["frames_captured"] == 4


def test_threads_with_regions_and_rates_all_end_on_the_screen(replay):  # noqa: F811
    timeline = drawing(*[[(0, 0, 40, 40), INSIDE, (200, 200, 260, 290)][n % 3] for n in range(300)], every=1)
    camera, player, _ = stream(replay, timeline, pool=4)
    stop, errors = threading.Event(), []
    everyone = [RegionConsumer(camera, player, **options) for options in (
        {"region": CORNER}, {"region": (0, 0, 60, 60), "max_rate": 50}, {"region": (190, 190, 320, 312),
                                                                        "policy": "block"},
        {"region": CORNER, "policy": "block", "max_rate": 200}, {"max_rate": 30})]

    def view(number, consumer):
        n = 0
        try:
            while not stop.is_set():
                frame = consumer.take("get_next_tiles", tight=n % 7 == 0)
                if frame is None:
                    continue
                n += 1
                frame.release() if n % 4 == 0 else consumer.finish(frame)
                threading.Event().wait(number * 0.001)
        except BaseException as error:
            errors.append((number, error))

    for consumer in everyone:       # The table of known images is not made for threads
        player.number_of(on_screen(timeline, consumer.region), consumer.region)
    threads = [threading.Thread(target=view, args=item) for item in enumerate(everyone)]
    for thread in threads:
        thread.start()
    for at in range(0, 2000, 4):
        advance(camera, player, at)

    def settled():
        pass_time(camera, player, 20)       # For the ones that max_rate still holds
        return errors or all(c.image is not None and np.array_equal(c.image, on_screen(timeline, c.region))
                             for c in everyone)
    assert wait_until(settled, 10)
    stop.set()
    for thread in threads:
        thread.join(5)
    assert not errors, errors[0]
