"""Several readers of one start(tiles=True) stream: camera.add_reader().

Each is checked on its own, against the last image *it* finished. Whatever one
does (fails, stops reading, closes), the others must not notice, except that a
"block" reader is allowed to hold capture back.
"""
import gc
import threading
import time
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
import rapidshot._consumers as consumers  # noqa: E402
import rapidshot.tile_stream as tile_stream_module  # noqa: E402
from _replay import FakeTexture, Timeline, replay, wait_until  # noqa: E402,F401
from rapidshot.capture import QUEUE_POLICIES  # noqa: E402
from rapidshot.memory_pool import PoolExhaustedError  # noqa: E402
from test_change_map_fuzz import SEED  # noqa: E402
from test_tile_stream import A, B, C, Consumer, advance, drawing, random_timeline, stream  # noqa: E402

A_TILES, B_TILES, C_TILES = (0,), (4, 5, 7, 8), (1,)


def add(camera, player, **options):
    return Consumer(camera, player, camera.add_reader(**options))


# --------------------------------------------------------------------------
# each exact, whatever the others do
# --------------------------------------------------------------------------

@pytest.mark.parametrize("part", range(6))
def test_readers_coming_going_and_failing_each_get_exact_maps(replay, monkeypatch, part):  # noqa: F811
    monkeypatch.setattr(consumers, "WHOLE_FRAME_TILES", 1)
    rng = np.random.default_rng([SEED, 991, part])
    timeline, end = random_timeline(rng)
    camera, player, _ = stream(replay, timeline, pool=int(rng.integers(2, 5)))
    seen, readers, pending = Counter(), [], {}

    def join(policy=None):
        options = {"policy": policy or QUEUE_POLICIES[rng.integers(3)]}
        if rng.random() < 0.5:
            options["max_buffer_len"] = int(rng.integers(1, 5))
        consumer = add(camera, player, **options)
        consumer.chance = rng.choice([1.0, 0.5, 0.15])
        readers.append(consumer)
        seen[options["policy"]] += 1

    # One of each. Left to chance, a policy was missing now and then: what is drawn
    # also depends on how far the capture thread has got, so a seed repeats no run.
    for policy in rng.permutation(QUEUE_POLICIES):
        join(str(policy))
    while player.now < end:
        advance(camera, player, min(end, player.now + int(rng.integers(1, 60))))
        # The first step always has one join and one close, for the same reason.
        if rng.random() < 0.15 or not seen["closed"]:
            join()
        if len(readers) > 3 and (rng.random() < 0.2 or not seen["closed"]):
            readers.pop(rng.integers(len(readers))).source.close()
            seen["closed"] += 1
        for consumer in readers:
            while rng.random() < consumer.chance:
                if not consumer.source._queue and consumer.source._unfinished is None:
                    break
                call = "get_latest_tiles" if rng.random() < 0.5 else "get_next_tiles"
                frame = consumer.take(call, tight_rectangles=bool(rng.random() < 0.2))
                if frame is None:
                    break
                seen[frame.changes.reason] += 1
                if rng.random() < 0.75:
                    consumer.finish(frame)
                else:
                    frame.release()
                    seen["failed"] += 1
    assert min(seen[kind] for kind in ("initial", "changed", "failed", "closed", *QUEUE_POLICIES)) > 0, seen


def test_each_map_is_relative_to_what_that_reader_finished(replay):  # noqa: F811
    camera, player, quick = stream(replay, drawing(A, B, C))
    slow, failing = add(camera, player), add(camera, player)
    player.play_to(50)
    for consumer in (quick, slow, failing):
        assert consumer.handle().reason == "initial"
    player.play_to(150)
    assert quick.handle().indices == A_TILES
    failing.take().release()
    player.play_to(250)
    assert quick.handle().indices == B_TILES
    assert failing.handle().indices == A_TILES + B_TILES
    player.play_to(350)
    assert quick.handle().indices == C_TILES
    assert slow.handle().indices == tuple(sorted(A_TILES + B_TILES + C_TILES))
    assert failing.handle().indices == C_TILES


def test_threads_each_rebuild_the_screen(replay):  # noqa: F811
    """Five readers at five speeds, one failure in four, capture on its own thread."""
    timeline = drawing(*[(A, B, C)[n % 3] for n in range(300)], every=1)
    camera, player, _ = stream(replay, timeline, pool=4)
    stop, errors, own, done = threading.Event(), [], {}, Counter()

    def view(number, reader):
        n = 0
        try:
            while not stop.is_set():
                frame = reader.get_next_tiles() if number == 1 else reader.get_latest_tiles()
                if frame is None:
                    continue
                n += 1
                try:
                    with frame:
                        if n % 4 == 0:
                            raise KeyError
                        image = own.setdefault(number, np.zeros((312, 320, 4), np.uint8))
                        for tile, (left, top, right, bottom) in zip(frame.tiles, frame.changes.rectangles):
                            image[top:bottom, left:right] = tile
                        assert np.array_equal(image, frame.materialize())
                        done[number] += 1
                except KeyError:
                    pass
                threading.Event().wait(number * 0.002)
        except BaseException as error:
            errors.append(error)

    readers = [camera.add_reader(policy=policy) for policy in ("latest", "block", "latest", "drop_oldest", "latest")]
    threads = [threading.Thread(target=view, args=item) for item in enumerate(readers)]
    for thread in threads:
        thread.start()
    for at in range(0, 320, 4):
        advance(camera, player, at)
        threading.Event().wait(0.002)
    advance(camera, player, 400)
    assert wait_until(lambda: errors or player.caught_up)
    # drop_oldest works back through older frames, so it need not end on the last.
    assert wait_until(lambda: errors or all(
        n in own and np.array_equal(own[n], timeline.image) for n in (0, 1, 2, 4))), done
    stop.set()
    for thread in threads:
        thread.join(5)
    assert not errors, errors[0]
    assert min(done[n] for n in range(5)) > 5, done


# --------------------------------------------------------------------------
# one capture, and nobody waits for anybody
# --------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [0, 4])
def test_more_readers_do_not_capture_or_copy_more(replay, extra):  # noqa: F811
    camera, player, first = stream(replay, drawing(A, B, C))
    everyone = [first] + [add(camera, player) for _ in range(extra)]
    for at in (50, 150, 250, 350):
        player.play_to(at)
        frames = [consumer.take() for consumer in everyone]
        assert all(frame._pages is frames[0]._pages for frame in frames), "the same memory for all"
        for consumer, frame in zip(everyone, frames):
            consumer.finish(frame)
    copies = [value for event, value in camera._device.im_context.log if event == "copy"]
    assert len(copies) == 4, "one per screen update"
    assert camera.stream_stats["frames_captured"] == 4


@pytest.mark.parametrize("policy", ["latest", "drop_oldest"])
def test_a_reader_that_stopped_reading_costs_the_others_nothing(replay, policy):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(*[(A, B, C)[n % 3] for n in range(40)], every=10), pool=3)
    stuck = add(camera, player, policy=policy)
    player.play_to(5)
    held = stuck.take()
    for n in range(41):
        player.play_to(n * 10 + 5)
        consumer.handle()
    stats = camera.stream_stats
    assert (stats["frames_captured"], stats["frames_consumed"], stats["stale_frames_replaced"]) == (41, 41, 0)
    waiting = 1 if policy == "latest" else 2
    assert len(stuck.source._queue) == waiting
    gc.collect()
    alive = sum(type(o) is consumers._Snapshot for o in gc.get_objects())
    assert alive <= waiting + 2, "what waits, what it holds, and the newest"
    stuck.finish(held)
    assert stuck.handle().since == held.frame_id


def test_a_block_reader_gets_every_frame_and_holds_capture_back(replay):  # noqa: F811
    camera, player, quick = stream(replay, drawing(A, B, C, A, B, every=10))
    recorder = add(camera, player, policy="block", max_buffer_len=2)
    player.play_until(1000, camera._tile_stream.held_back)
    assert quick.handle().frame_id.sequence == 2, "as far as capture got"
    sequences = []
    while len(sequences) < 4:
        assert wait_until(lambda: recorder.source._queue)
        sequences.append(recorder.handle("get_next_tiles").frame_id.sequence)
    assert sequences == [1, 2, 3, 4]
    assert recorder.source.stream_stats["consumer_drops"] == 0


@pytest.mark.parametrize("how", ["close", "forget"])
def test_a_block_reader_that_is_gone_no_longer_does(replay, how):  # noqa: F811
    camera, player, quick = stream(replay, drawing(A, B, C, every=10))
    recorder = camera.add_reader(policy="block")
    player.play_until(1000, camera._tile_stream.held_back)
    if how == "close":
        recorder.close()
        assert recorder.closed and recorder.get_next_tiles() is None
        recorder.close()
    else:
        del recorder
        gc.collect()
    player.play_to(1000)
    assert quick.handle().frame_id.sequence == camera.stream_stats["frames_captured"] >= 2
    assert np.array_equal(quick.image, player.timeline.image)


def test_a_with_block_closes_the_reader(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A))
    player.play_to(50)
    with camera.add_reader() as reader:
        frame = reader.get_latest_tiles()
    assert reader.closed
    assert frame.materialize().shape == (312, 320, 4), "a taken frame stays"
    frame.finish()


# --------------------------------------------------------------------------
# joining late
# --------------------------------------------------------------------------

@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_a_late_reader_sees_a_still_screen_at_once(replay, policy):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A))
    player.play_to(5000)
    consumer.handle()
    late = add(camera, player, policy=policy, max_age_ms=50)
    changes = late.handle()
    assert changes.reason == "initial" and changes.frame_id == consumer.id


def test_a_late_reader_is_not_shown_a_screen_that_is_gone(replay):  # noqa: F811
    timeline = drawing(A)
    timeline.outage(200, 10_000)
    camera, player, _ = stream(replay, timeline)
    player.play_to(5000)
    assert camera.suspended_reason
    late = add(camera, player)
    assert not late.source._queue
    player.play_to(11_500)
    assert late.handle().frame_id.generation == 1


# --------------------------------------------------------------------------
# its own policy, freshness, leases and statistics
# --------------------------------------------------------------------------

def test_an_outage_withdraws_only_the_waiting_frames_of_latest_readers(replay):  # noqa: F811
    timeline = drawing(A, B)
    timeline.outage(300, 10_000)
    camera, player, _ = stream(replay, timeline, policy="drop_oldest", pool=5)
    latest, ordered = add(camera, player), add(camera, player, policy="drop_oldest", max_buffer_len=5)
    player.play_to(5000)
    assert not latest.source._queue
    assert [ordered.handle("get_next_tiles").frame_id.sequence for _ in range(3)] == [1, 2, 3]
    player.play_to(11_500)
    (gap,) = camera.capture_gaps
    assert gap.frames_dropped == 3, "the camera's own, as in its statistics"
    for consumer in (latest, ordered):
        assert len(consumer.handle().indices) == 9


def test_freshness_is_each_readers_own(replay):  # noqa: F811
    camera, player, patient = stream(replay, drawing(A))
    strict = add(camera, player, max_age_ms=50)
    player.play_to(4000)        # still, and capture keeps seeing that
    assert strict.take().frame_id.sequence == 2
    with camera._dup_lock():    # capture stalled
        player.now += 60
        assert strict.source.get_latest_tiles() is None
        assert strict.source.stream_stats["frames_expired"] == 1
        assert patient.handle().frame_id.sequence == 2
    assert camera.stream_stats["frames_expired"] == 0
    assert (camera.stream_stats["max_age_ms"], strict.source.stream_stats["max_age_ms"]) == (None, 50.0)


def test_each_expired_frame_is_counted_once(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A, B))
    reader = camera.add_reader(policy="drop_oldest", max_buffer_len=5, max_age_ms=50)
    player.play_to(250)
    with camera._dup_lock():
        player.now += 1000
        assert reader.get_latest_tiles() is None
    assert reader.stream_stats["frames_expired"] == 3


def test_statistics_are_each_readers_own(replay):  # noqa: F811
    camera, player, quick = stream(replay, drawing(A, B, C))
    slow = add(camera, player)
    queueing = add(camera, player, policy="drop_oldest", max_buffer_len=2)
    for at in (50, 150, 250, 350):
        player.play_to(at)
        quick.handle()
    slow.handle()
    wanted = ("policy", "frames_captured", "frames_consumed", "stale_frames_replaced", "consumer_drops")

    def stats(source):
        return tuple(source.stream_stats[key] for key in wanted)

    assert stats(camera) == ("latest", 4, 4, 0, 0)
    assert stats(slow.source) == ("latest", 4, 1, 3, 0)
    assert stats(queueing.source) == ("drop_oldest", 4, 0, 0, 2)
    assert slow.source.stream_stats["age_ms_last"] == pytest.approx(50, abs=1)
    assert queueing.source.stream_stats["age_ms_mean"] is None
    assert set(slow.source.stream_stats) == set(camera.stream_stats)
    camera.stop()
    assert stats(slow.source) == ("latest", 4, 1, 3, 0), "readable afterwards"


def test_one_readers_leases_are_not_anothers(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B, C))
    greedy = camera.add_reader()
    held = []
    for at in (50, 150):
        player.play_to(at)
        held.append(greedy.get_latest_tiles())
        consumer.handle()
    player.play_to(250)
    with pytest.raises(PoolExhaustedError):
        greedy.get_latest_tiles()
    consumer.handle()


@pytest.mark.parametrize("policy, given, pool, expected", [
    ("latest", 9, 4, 1), ("latest", None, 4, 1), ("block", None, 4, 3), ("block", None, 1, 1),
    ("drop_oldest", 9, 2, 9), ("drop_oldest", None, 100, 64),
])
def test_how_many_frames_may_wait(replay, policy, given, pool, expected):  # noqa: F811
    camera, _, _ = stream(replay, Timeline(), pool=pool)
    assert camera.add_reader(policy=policy, max_buffer_len=given)._queue.maxlen == expected


def test_memory_kept_for_reuse_follows_the_readers_up_to_a_limit(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A, B, C, A))
    history = camera._tile_stream.history
    player.play_to(50)
    assert history._spares.limit == 1 + 2
    readers = [camera.add_reader()]
    player.play_to(150)
    assert history._spares.limit == 1 + 4
    readers.append(camera.add_reader(policy="block", max_buffer_len=50))
    player.play_to(250)
    assert history._spares.limit == tile_stream_module.MAX_SPARE_IMAGES
    readers.clear()
    gc.collect()
    player.play_to(350)
    assert history._spares.limit == 1 + 2


# --------------------------------------------------------------------------
# beginning and end
# --------------------------------------------------------------------------

def test_stop_ends_every_reader_at_once(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A))
    player.play_to(50)
    readers = [camera.add_reader(policy=policy) for policy in QUEUE_POLICIES]
    for reader in readers:
        reader.get_latest_tiles().finish()
    results = []
    threads = [threading.Thread(target=lambda r=r: results.append(r.get_latest_tiles())) for r in readers]
    for thread in threads:
        thread.start()
    threading.Event().wait(0.05)
    started = time.perf_counter()
    camera.stop()
    for thread in threads:
        thread.join(5)
    assert time.perf_counter() - started < 0.5, "without waiting out the second"
    assert results == [None] * 3 and all(reader.closed for reader in readers)
    with pytest.raises(RuntimeError, match="start\\(tiles=True\\)"):
        camera.add_reader()
    gc.collect()
    assert not [o for o in gc.get_objects() if type(o) is consumers._Snapshot]

    player.start(tiles=True)
    player.play_to(150)
    assert readers[0].closed and readers[0].get_latest_tiles() is None, "of the stream that ended"
    assert camera.add_reader().get_latest_tiles().changes.reason == "initial"


def test_release_ends_them_too(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A))
    reader = camera.add_reader()
    camera.release()
    assert reader.closed and reader.get_latest_tiles() is None


def test_release_ends_them_even_if_capture_does_not_stop(replay, monkeypatch):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A))
    player.play_to(50)
    reader, stop = camera.add_reader(), camera.stop
    monkeypatch.setattr(camera, "stop", lambda: False)
    camera.release()
    assert reader.closed
    stop()


def test_readers_need_a_running_tile_stream(replay):  # noqa: F811
    camera, player = replay(Timeline())
    with pytest.raises(RuntimeError, match="start\\(tiles=True\\)"):
        camera.add_reader()
    player.start()
    with pytest.raises(RuntimeError, match="start\\(tiles=True\\)"):
        camera.add_reader()


@pytest.mark.parametrize("options", [
    {"policy": "all"}, {"policy": "newest"}, {"max_age_ms": 0}, {"max_age_ms": True},
    {"policy": "block", "max_buffer_len": 0}, {"max_buffer_len": 2.5},
])
def test_settings_are_checked(replay, options):  # noqa: F811
    camera, _, _ = stream(replay, Timeline())
    with pytest.raises((ValueError, TypeError)):
        camera.add_reader(**options)
    assert len(camera._tile_stream._readers) == 1


def test_every_reader_is_told_about_hdr(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr(FakeTexture, "dxgi_format", 10)
    camera, player, _ = stream(replay, drawing(A))
    reader = camera.add_reader()
    player.play_to(150)
    for source in (camera, reader):
        with pytest.raises(ValueError, match="BGRA8 SDR"):
            source.get_latest_tiles()


def test_it_is_public():
    assert rapidshot.TileReader is tile_stream_module.TileReader and "TileReader" in rapidshot.__all__
