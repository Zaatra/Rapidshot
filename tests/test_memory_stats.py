"""camera.memory_stats(), reader.memory_stats() and start(max_memory_mb=).

What the statistics say is compared with a walk over the objects that really
exist, and the limit with the statistics, while readers hold frames in every way.
"""
import gc

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot.changes as changes_module  # noqa: E402
from _replay import Timeline, replay  # noqa: E402,F401
from rapidshot.capture import QUEUE_POLICIES  # noqa: E402
from test_change_map_fuzz import SEED  # noqa: E402
from test_reader_regions import CORNER, INSIDE, RegionConsumer, on_screen, pass_time  # noqa: E402
from test_tile_stream import advance, drawing, stream  # noqa: E402

IMAGE = 320 * 312 * 4
TILE = 128 * 128 * 4
ALL = (0, 0, 320, 312)


def busy(count, every=10):
    """The whole screen is redrawn each time, so each frame is an image of its own."""
    return drawing(*[ALL] * count, every=every)


def walk():
    """Bytes of all pages of all snapshots and frames alive in this process."""
    gc.collect()
    pages = {}
    for thing in gc.get_objects():
        if type(thing) is changes_module.TiledFrame:
            held = thing._pages
        elif type(thing).__name__ == "_Snapshot":
            held = thing.pages
        elif type(thing) is changes_module._TiledHistory:
            held = thing._pages
        else:
            continue
        held = getattr(held, "captured", held)
        pages.update({id(page): page for page in held or ()})
    return sum(len(page) if isinstance(page, bytes) else page.nbytes for page in pages.values())


@pytest.fixture(autouse=True)
def nothing_left_over():
    gc.collect()


@pytest.mark.old_form
def test_what_a_camera_keeps_without_a_stream(replay):  # noqa: F811
    camera, player = replay(busy(5), pool_size_frames=3)
    player.horizon = float("inf")
    stats = camera.memory_stats()
    assert (stats["pool_bytes"], stats["pool_in_use_bytes"], stats["tile_bytes"]) == (3 * IMAGE, 0, 0)
    assert stats["staging_bytes"] == IMAGE and stats["total_bytes"] == 4 * IMAGE
    frame = camera.grab()
    assert camera.memory_stats()["pool_in_use_bytes"] == IMAGE
    frame.release()
    player.now = 15
    with camera.grab_with_changes():
        pass
    assert camera.memory_stats()["history_bytes"] == IMAGE
    player.now = 25
    first = camera.grab_tiles()
    assert camera.memory_stats()["tile_bytes"] == IMAGE, "shared by the history and the frame"
    player.now = 35
    camera.grab_tiles().release()
    assert camera.memory_stats()["tile_bytes"] == 2 * IMAGE == walk()
    first.release()
    assert camera.memory_stats()["tile_bytes"] == IMAGE
    camera.release()
    assert camera.memory_stats()["total_bytes"] == 0


def test_waiting_frames_of_a_plain_stream(replay):  # noqa: F811
    camera, player = replay(busy(5), pool_size_frames=4, output_color="RGB")
    player.start(policy="drop_oldest")
    player.play_to(100)
    stats = camera.memory_stats()
    assert stats["queued_bytes"] + stats["pool_in_use_bytes"] == 6 * 320 * 312 * 3
    assert stats["max_memory_mb"] is None


def test_shared_pixels_count_once_and_each_reader_knows_its_own(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(INSIDE, INSIDE))
    slow = camera.add_reader()
    player.play_to(50)
    consumer.handle()
    slow.get_latest_tiles().finish()
    assert camera.memory_stats()["tile_bytes"] == IMAGE
    player.play_to(150)
    consumer.handle()
    # One tile changed. The slow reader still has the old one, and waits with the new.
    assert camera.memory_stats()["tile_bytes"] == IMAGE + TILE == walk()
    assert slow.memory_stats() == {"retained_bytes": IMAGE + TILE, "exclusive_bytes": TILE,
                                   "frames_waiting": 1, "frames_in_hand": 0}
    frame = slow.get_latest_tiles()
    assert slow.memory_stats()["frames_in_hand"] == 1
    frame.release()
    slow.close()
    assert slow.memory_stats()["retained_bytes"] == 0
    assert camera.memory_stats()["tile_bytes"] == IMAGE


def test_a_frame_kept_after_its_stream_still_counts(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    with camera.add_reader(region=CORNER) as reader:
        frame = reader.get_latest_tiles()
    camera.stop()
    assert camera.memory_stats()["tile_bytes"] == IMAGE, "all of it, though it shows only a region"
    del frame
    assert camera.memory_stats()["tile_bytes"] == 0


def test_whole_images_are_counted_as_new_or_reused(replay):  # noqa: F811
    camera, player, consumer = stream(replay, busy(20))
    for at in range(5, 205, 10):
        player.play_to(at)
        consumer.handle()
    stats = camera.memory_stats()
    assert stats["images_allocated"] + stats["images_reused"] >= 17
    assert stats["images_allocated"] <= 4
    spares = camera._tile_stream.history._spares
    assert len(spares) and stats["spare_bytes"] == len(spares) * IMAGE


# --------------------------------------------------------------------------
# max_memory_mb
# --------------------------------------------------------------------------

def least(readers, pool=2):
    return (2 + readers * (2 + pool)) * IMAGE / 1e6


@pytest.mark.parametrize("part", range(6))
def test_the_limit_holds_whatever_the_readers_do(replay, monkeypatch, part):  # noqa: F811
    monkeypatch.setattr("rapidshot.tile_stream.WAIT_S", 0.005)
    rng = np.random.default_rng([SEED, 994, part])
    rects = [ALL if rng.random() < [1, 0.5, 0.1][part % 3] else INSIDE for _ in range(120)]
    camera, player, _ = stream(replay, drawing(*rects, every=10), max_memory_mb=least(4) * 1.05)
    readers = [RegionConsumer(camera, player, policy=policy, max_buffer_len=None if policy == "latest" else 30,
                              region=CORNER if policy == "latest" and part % 2 else None,
                              max_rate=40 if part > 2 else None)
               for policy in QUEUE_POLICIES]
    by_policy = dict(zip(QUEUE_POLICIES, readers))
    held, most = [], 0
    while player.now < 1300:
        pass_time(camera, player, int(rng.integers(1, 60)))
        for number, reader in enumerate(readers):
            # In half of the runs "block" keeps up, so that it is not what holds the memory.
            eager = part > 2 and reader is by_policy["block"]
            while reader.on_offer and rng.random() < (1 if eager else 0.4):
                if sum(owner == number for owner, _ in held) == 2:
                    break
                frame = reader.source.get_next_tiles()
                if frame is None:
                    break
                kind = rng.random()
                if eager or kind < 0.5:
                    frame.finish()
                elif kind < 0.7:
                    frame.release()
                else:
                    held.append((number, frame))
        while held and rng.random() < 0.5:
            held.pop(int(rng.integers(len(held))))[1].release()
        stats = camera.memory_stats()
        kept = stats["tile_bytes"] + stats["spare_bytes"]
        most = max(most, kept)
        assert kept <= stats["max_memory_mb"] * 1e6, (player.now, stats)
        assert by_policy["block"].source.stream_stats["consumer_drops"] == 0
    assert most > 0.5 * least(4) * 1e6
    assert part != 3 or by_policy["drop_oldest"].source.stream_stats["consumer_drops"]


def test_a_block_reader_makes_capture_wait_for_memory(replay):  # noqa: F811
    camera, player, quick = stream(replay, busy(40), max_memory_mb=least(2))
    reader = RegionConsumer(camera, player, policy="block", max_buffer_len=30)
    player.play_until(1000, camera._tile_stream.held_back)
    waiting = len(reader.source._queue)
    assert 1 < waiting < 12, "long before its queue is full"
    sequences = []
    while len(sequences) < 41:
        advance(camera, player, 1000)
        sequences.append(reader.handle("get_next_tiles").frame_id.sequence)
        if camera._tile_stream.main._queue:
            quick.handle()
        if sequences[-1] == camera.stream_stats["frames_captured"] and player.caught_up:
            break
    assert sequences == list(range(1, len(sequences) + 1)), "and none is lost"


def test_nothing_is_dropped_that_another_reader_keeps_alive(replay):  # noqa: F811
    camera, player, _ = stream(replay, busy(40), max_memory_mb=least(3))
    dropping = camera.add_reader(policy="drop_oldest", max_buffer_len=30)
    blocking = RegionConsumer(camera, player, policy="block", max_buffer_len=30)
    player.play_until(1000, camera._tile_stream.held_back)
    assert dropping.stream_stats["consumer_drops"] == 0, "it would free nothing"
    while len(blocking.source._queue) > 1:
        blocking.handle("get_next_tiles")
    pass_time(camera, player, 100)
    assert dropping.stream_stats["consumer_drops"] > 0, "now it is what stands in the way"


def test_no_more_is_dropped_than_needed(replay):  # noqa: F811
    camera, player, _ = stream(replay, busy(40), max_memory_mb=least(2))
    reader = camera.add_reader(policy="drop_oldest", max_buffer_len=30)
    player.play_to(500)
    assert len(reader._queue) in (9, 10), "of the ten images there is room for"
    assert reader.stream_stats["consumer_drops"] == camera.stream_stats["frames_captured"] - len(reader._queue)


@pytest.mark.parametrize("policy", ["drop_oldest", "block"])
def test_one_frame_always_waits_and_never_stops_capture(replay, policy):  # noqa: F811
    """Even if frames in use leave no room at all, which start() cannot rule out."""
    camera, player, _ = stream(replay, busy(20), max_memory_mb=least(2))
    reader = RegionConsumer(camera, player, policy=policy, max_buffer_len=30)
    camera._tile_stream.budget = IMAGE
    for at in range(5, 205, 10):
        player.play_to(at)
        assert reader.source.memory_stats()["frames_waiting"] == 1
        assert reader.handle().frame_id.sequence == camera.stream_stats["frames_captured"]


def test_the_last_change_of_a_region_is_kept_though_the_screen_moved_on(replay):  # noqa: F811
    region, away = (130, 130, 290, 300), (0, 0, 320, 90)      # no tile in common
    camera, player, _ = stream(replay, drawing(ALL, ALL, ALL, ALL, *[away] * 12, every=10), max_memory_mb=least(2))
    reader = RegionConsumer(camera, player, region=region, policy="drop_oldest", max_buffer_len=30)
    camera._tile_stream.budget = IMAGE
    player.play_to(200)
    assert reader.source.memory_stats()["frames_waiting"] == 1
    reader.handle()
    assert np.array_equal(reader.image, on_screen(player.timeline, region))


def test_without_a_limit_nothing_is_dropped_for_memory(replay):  # noqa: F811
    camera, player, _ = stream(replay, busy(25))
    reader = camera.add_reader(policy="drop_oldest", max_buffer_len=30)
    player.play_to(300)
    assert reader.stream_stats["consumer_drops"] == 0
    assert reader.memory_stats()["retained_bytes"] >= 24 * IMAGE


def test_small_changes_cost_little_of_the_limit(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(*[INSIDE] * 25, every=10), max_memory_mb=least(2))
    reader = camera.add_reader(policy="drop_oldest", max_buffer_len=30)
    player.play_to(300)
    assert reader.stream_stats["consumer_drops"] == 0, "26 frames, one tile each"


def test_a_limit_too_small_for_frames_in_use_is_refused(replay):  # noqa: F811
    camera, player = replay(Timeline())
    with pytest.raises(ValueError, match="too little for 1 reader"):
        player.start(tiles=True, max_memory_mb=least(1) * 0.99)
    assert not camera.is_capturing
    player.start(tiles=True, max_memory_mb=least(2))
    second = camera.add_reader()
    with pytest.raises(ValueError, match="too little for 3 reader"):
        camera.add_reader()
    second.close()
    assert camera.add_reader() is not None, "there is room again"


def test_images_in_use_while_readers_come_and_go_are_not_lost_track_of(replay):  # noqa: F811
    """They used to go back to a list of spares nobody looked at any more."""
    camera, player, consumer = stream(replay, busy(30))
    for at in (5, 15, 25, 35):      # Whole images are kept once the screen is found busy
        player.play_to(at)
        consumer.handle()
    player.play_to(45)
    first = consumer.take()
    slow = camera.add_reader(policy="drop_oldest", max_buffer_len=5)
    player.play_to(55)
    spares = camera._tile_stream.history._spares
    owner = first._pages[0].base
    assert owner._spares is spares and spares.limit > 1
    slow.close()


@pytest.mark.parametrize("options", [
    {"tiles": True, "max_memory_mb": 0}, {"tiles": True, "max_memory_mb": True}, {"max_memory_mb": 100},
    {"tiles": True, "max_memory_mb": "1"}, {"tiles": True, "max_memory_mb": float("inf")},
])
def test_settings_are_checked(replay, options):  # noqa: F811
    camera, player = replay(Timeline())
    with pytest.raises(ValueError):
        player.start(**options)
    assert not camera.is_capturing
