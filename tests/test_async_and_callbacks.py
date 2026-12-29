"""``async for`` over a reader, and camera.on_change(callback).

Both are readers underneath, whose maps are tested elsewhere. This is about what
they add: waking up, ending, and leaving nothing behind.
"""
import asyncio
import gc
import logging
import threading
import time

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
import rapidshot._consumers as consumers  # noqa: E402
import rapidshot.tile_stream as tile_stream  # noqa: E402
from _replay import FakeTexture, Timeline, as_desktop, replay, wait_until  # noqa: E402,F401
from rapidshot.capture import QUEUE_POLICIES  # noqa: E402
from rapidshot.util.errors import RapidShotError  # noqa: E402
from test_change_map_fuzz import SEED, scan  # noqa: E402
from test_reader_regions import CORNER, FAR, INSIDE  # noqa: E402
from test_tile_stream import A, B, advance, drawing, random_timeline, stream  # noqa: E402


def pause(seconds=0.03):
    threading.Event().wait(seconds)


def screen(player):
    event = player.timeline.on_screen(player.now)
    return as_desktop(event.image, event.rotation)


def on_change_threads():
    return [thread for thread in threading.enumerate() if thread.name == "RapidShotOnChange"]


class Checked:
    """Handles frames, and checks each map against the frame handled before."""

    def __init__(self):
        self.image = self.id = None
        self.maps = []

    def __call__(self, frame):
        changes, now = frame.changes, frame.materialize()
        if changes.since is None:
            assert len(changes.indices) == len(scan(np.zeros_like(now), now | 1))
        else:
            assert changes.since == self.id
            expected = scan(self.image, now)
            assert changes.indices == tuple(expected)
            if changes.tight_rectangles is not None:
                assert changes.tight_rectangles == tuple(expected.values())
        self.image, self.id = now, frame.frame_id
        self.maps.append(changes)

    @property
    def count(self):
        return len(self.maps)


async def until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "never happened"
        await asyncio.sleep(0.002)


def test_they_are_public():
    assert rapidshot.ChangeSubscription is tile_stream.ChangeSubscription
    assert "ChangeSubscription" in rapidshot.__all__


# --------------------------------------------------------------------------
# async for
# --------------------------------------------------------------------------

@pytest.mark.parametrize("tight", [False, True])
@pytest.mark.parametrize("policy", QUEUE_POLICIES)
def test_async_maps_match_a_full_scan(replay, policy, tight):  # noqa: F811
    rng = np.random.default_rng([SEED, 992, QUEUE_POLICIES.index(policy), tight])
    timeline, end = random_timeline(rng)
    camera, player, _ = stream(replay, timeline, pool=4)
    handled = Checked()

    async def consume(reader):
        async for frame in reader.frames(tight_rectangles=tight):
            if rng.random() < 0.2:
                frame.release()             # Not handled, so it is offered again
                continue
            with frame:
                handled(frame)
            if rng.random() < 0.3:
                await asyncio.sleep(0.003)

    async def play():
        reader = camera.add_reader(policy=policy)
        consumer = asyncio.ensure_future(consume(reader))
        for at in range(20, end + 1000, 20):
            advance(camera, player, at)
            await asyncio.sleep(0.002)
        await until(lambda: handled.image is not None and np.array_equal(handled.image, screen(player)))
        camera.stop()
        await asyncio.wait_for(consumer, 1)
    asyncio.run(play())
    assert handled.count > 15


def test_it_waits_without_polling_and_a_change_wakes_it(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    threads, handled = threading.active_count(), Checked()

    async def main():
        reader = camera.add_reader(region=CORNER)

        async def consume():
            async for frame in reader:
                with frame:
                    handled(frame)
        task = asyncio.ensure_future(consume())
        await until(lambda: len(reader._arrived.wakers) == 1)
        picks, pick = [], reader._pick
        reader._pick = lambda newest: picks.append(1) or pick(newest)
        await asyncio.sleep(0.2)
        assert not picks and handled.count == 1
        assert threading.active_count() == threads
        started = time.perf_counter()
        player.play_to(150)
        await until(lambda: handled.count == 2)
        assert time.perf_counter() - started < 0.5
        task.cancel()
    asyncio.run(main())


@pytest.mark.parametrize("how", ["stop", "close", "release"])
def test_the_loop_ends_with_the_stream_or_the_reader(replay, how):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)

    async def main():
        reader = camera.add_reader()
        seen = []

        async def consume():
            async for frame in reader:
                with frame:
                    seen.append(frame.frame_id)
        task = asyncio.ensure_future(consume())
        await until(lambda: reader._arrived.wakers)
        started = time.perf_counter()
        ending = threading.Thread(target=reader.close if how == "close" else getattr(camera, how))
        ending.start()
        await asyncio.wait_for(task, 5)
        assert time.perf_counter() - started < 0.5, "woken, not found at the next look"
        ending.join(5)
        assert len(seen) == 1
        async for _ in reader:
            raise AssertionError("a closed reader has nothing more")
    asyncio.run(main())


def test_cancelling_leaves_nothing_behind(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE, FAR))
    player.play_to(50)
    threads = threading.active_count()

    async def main():
        with camera.add_reader() as reader:
            in_hand = []

            async def consume(hold):
                async for frame in reader:
                    with frame:
                        in_hand.append(frame.changes)
                        if hold:
                            await asyncio.sleep(60)

            waiting = asyncio.ensure_future(consume(False))
            await until(lambda: reader._arrived.wakers)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert not reader._arrived.wakers and reader._leases._free == reader._leases.count

            player.play_to(150)
            holding = asyncio.ensure_future(consume(True))
            await until(lambda: len(in_hand) == 2)
            holding.cancel()
            with pytest.raises(asyncio.CancelledError):
                await holding
            assert reader._leases._free == reader._leases.count
            # What was being handled was not finished.
            async for frame in reader:
                with frame:
                    assert frame.changes == in_hand[1] and frame.changes.reason == "changed"
                break
        assert reader.closed and len(camera._tile_stream._readers) == 1
    asyncio.run(main())
    assert threading.active_count() == threads
    camera.stop()
    gc.collect()
    assert not [o for o in gc.get_objects() if type(o) is consumers._Snapshot]


def test_other_tasks_run_even_if_a_frame_is_always_there(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)

    async def main():
        ticks = []

        async def tick():
            while True:
                ticks.append(1)
                await asyncio.sleep(0)
        other, taken = asyncio.ensure_future(tick()), 0
        async for frame in camera.add_reader():
            frame.release()             # Not finished: offered again at once
            taken += 1
            if taken == 50:
                break
        assert len(ticks) >= 49
        other.cancel()
    asyncio.run(main())


def test_max_rate_lets_the_last_change_through(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A, B, every=10))
    handled = Checked()

    async def main():
        reader = camera.add_reader(max_rate=10)

        async def consume():
            async for frame in reader:
                with frame:
                    handled(frame)
        task = asyncio.ensure_future(consume())
        player.play_to(5)
        await until(lambda: handled.count == 1)
        player.play_to(50)
        await asyncio.sleep(0.05)
        assert handled.count == 1
        # Nothing announces that it may be handed out now.
        player.play_to(120)
        await until(lambda: handled.count == 2)
        assert np.array_equal(handled.image, screen(player))
        task.cancel()
    asyncio.run(main())


def test_a_loop_that_is_gone_does_not_harm_capture(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(INSIDE, FAR))
    player.play_to(50)
    reader = camera.add_reader()
    consumer.handle()
    loop = asyncio.new_event_loop()

    async def consume():
        async for frame in reader:
            frame.finish()
            frame.release()
    task = loop.create_task(consume())
    loop.run_until_complete(asyncio.sleep(0.05))
    assert reader._arrived.wakers
    loop.close()
    player.play_to(150)
    assert consumer.handle().reason == "changed"
    player.play_to(250)
    assert consumer.handle().reason == "changed" and camera.is_capturing
    task._log_destroy_pending = False


def test_the_loop_says_why_there_is_nothing(replay, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tile_stream, "WAIT_S", 0.1)
    monkeypatch.setattr(FakeTexture, "dxgi_format", 10)
    camera, player, _ = stream(replay, drawing(A))
    player.play_to(150)

    async def first(reader):
        async for frame in reader:
            return frame
    with pytest.raises(ValueError, match="BGRA8 SDR"):
        asyncio.run(asyncio.wait_for(first(camera.add_reader()), 5))


def fail(camera):
    camera._last_capture_error_message = "the adapter is gone"
    camera._capture_permanently_failed = True


def test_the_loop_does_not_wait_for_capture_that_has_failed(replay):  # noqa: F811
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)

    async def consume(reader):
        async for frame in reader:
            frame.finish()

    async def main():
        reader = camera.add_reader()
        task = asyncio.ensure_future(consume(reader))
        await until(lambda: reader._arrived.wakers)
        started = time.perf_counter()
        fail(camera)
        with pytest.raises(RapidShotError, match="failed for good: the adapter is gone"):
            await asyncio.wait_for(task, 5)
        assert time.perf_counter() - started < 0.5, "woken, not found at the next look"
    asyncio.run(main())


# --------------------------------------------------------------------------
# on_change
# --------------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["latest", "drop_oldest"])
def test_callback_maps_match_a_full_scan(replay, policy, monkeypatch):  # noqa: F811
    rng = np.random.default_rng([SEED, 993, policy == "latest"])
    timeline, end = random_timeline(rng)
    camera, player, _ = stream(replay, timeline, pool=4)
    handled, errors = Checked(), []

    def callback(frame):
        try:
            handled(frame)
        except BaseException as error:
            errors.append(error)
            raise
        if rng.random() < 0.3:
            pause(0.003)
        if rng.random() < 0.1:
            handled.image, handled.id = before[:]
            handled.maps.pop()
            raise OSError("the other end is gone")
        before[:] = handled.image, handled.id
    before = [None, None]
    monkeypatch.setattr(tile_stream.logger, "exception", lambda *args: None)     # Not a hundred tracebacks
    subscription = camera.on_change(callback, policy=policy, tight_rectangles=True)
    for at in range(20, end + 1000, 20):
        advance(camera, player, at)
    assert wait_until(lambda: errors or subscription._reader._arrived._waiters)
    assert not errors, errors[0]
    assert handled.count > 15
    assert subscription.close() and not on_change_threads()


def test_first_what_is_there_then_each_change(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE, FAR))
    player.play_to(50)
    handled, frames = Checked(), []
    subscription = camera.on_change(lambda frame: (handled(frame), frames.append(frame)))
    assert wait_until(lambda: handled.count == 1)
    for number in (2, 3):
        player.play_to(100 * number - 50)
        assert wait_until(lambda: handled.count == number)
    assert [changes.reason for changes in handled.maps] == ["initial", "changed", "changed"]
    assert wait_until(lambda: all(frame.released for frame in frames))
    assert not subscription.closed and subscription.stream_stats["frames_consumed"] == 3
    assert subscription.memory_stats()["frames_waiting"] == 0 and subscription.region is None


def test_only_for_a_difference(replay):  # noqa: F811
    """Not for changes elsewhere, updates without one, or one that was undone."""
    timeline = Timeline()
    first = timeline.image
    timeline.show(100, first, [INSIDE])         # Windows says so, but it is the same
    timeline.draw(200, FAR)
    timeline.draw(300, INSIDE)
    camera, player, _ = stream(replay, timeline)
    player.play_to(50)
    corner, whole = Checked(), Checked()
    with camera.on_change(corner, region=CORNER) as one, camera.on_change(whole):
        assert wait_until(lambda: corner.count == whole.count == 1)
        player.play_to(150)
        pause()
        assert (corner.count, whole.count) == (1, 1)
        player.play_to(250)
        assert wait_until(lambda: whole.count == 2)
        assert whole.maps[1].since == whole.maps[0].frame_id, "which it was given, not the update without one"
        assert corner.count == 1 and one.region == CORNER
        player.play_to(350)
        assert wait_until(lambda: (corner.count, whole.count) == (2, 3))
    assert not on_change_threads()


def test_a_callback_may_release_the_frame_early(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE, FAR))
    player.play_to(50)
    maps = []
    camera.on_change(lambda frame: (maps.append(frame.changes), frame.release()))
    assert wait_until(lambda: len(maps) == 1)
    player.play_to(150)
    assert wait_until(lambda: len(maps) == 2)
    assert maps[1].since == maps[0].frame_id


def test_a_slow_callback_holds_up_nobody(replay):  # noqa: F811
    camera, player, consumer = stream(replay, drawing(A, B, INSIDE, FAR))
    player.play_to(50)
    go, slow, quick = threading.Event(), Checked(), Checked()

    def wait(frame):
        slow(frame)
        assert go.wait(10)
    camera.on_change(wait)
    camera.on_change(quick)
    assert wait_until(lambda: slow.count == quick.count == 1)
    for number in range(2, 6):
        player.play_to(100 * number - 50)
        assert consumer.handle().accumulated_frames == 1
        assert wait_until(lambda: quick.count == number)
    assert slow.count == 1
    go.set()
    assert wait_until(lambda: slow.count == 2)
    assert np.array_equal(slow.image, screen(player)), "the newest, with all changes since"
    assert slow.maps[1].accumulated_frames == 4


def test_a_callback_that_raises(replay, caplog):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE, FAR))
    player.play_to(50)
    handled, calls = Checked(), []

    def callback(frame):
        calls.append(frame.changes)
        if len(calls) == 2:
            raise OSError("the other end is gone")
        handled(frame)
    with caplog.at_level(logging.ERROR, logger="rapidshot"):
        subscription = camera.on_change(callback)
        assert wait_until(lambda: len(calls) == 1)
        player.play_to(150)
        assert wait_until(lambda: "the other end is gone" in caplog.text)
        pause(0.1)
        assert len(calls) == 2, "not again for the same frame"
        player.play_to(250)
        assert wait_until(lambda: handled.count == 2)
    assert calls[2].since == calls[0].frame_id and calls[2].accumulated_frames == 2
    assert not subscription.closed
    assert subscription._reader._leases.pages_in_hand() == []


def test_close_waits_for_the_callback(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE, FAR))
    player.play_to(50)
    begun, go, calls = threading.Event(), threading.Event(), []

    def callback(frame):
        calls.append(frame.frame_id)
        begun.set()
        assert go.wait(10)
        calls.append("done")
    subscription = camera.on_change(callback)
    assert begun.wait(5)
    started = time.perf_counter()
    assert subscription.close(timeout=0.1) is False
    assert 0.05 < time.perf_counter() - started < 1 and subscription.closed
    threading.Timer(0.1, go.set).start()
    assert subscription.close() is True and calls[-1] == "done"
    player.play_to(250)
    pause()
    assert len(calls) == 2 and not on_change_threads()


def test_no_callback_begins_after_close(replay, monkeypatch):  # noqa: F811
    """Not for a frame that had been taken by then either."""
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    take, calls = tile_stream.TileReader._take, []

    def take_and_close(reader, *args):
        frame = take(reader, *args)
        reader.close()
        return frame
    monkeypatch.setattr(tile_stream.TileReader, "_take", take_and_close)
    subscription = camera.on_change(lambda frame: calls.append(1))
    assert wait_until(lambda: subscription.closed) and subscription.close()
    assert not calls


@pytest.mark.parametrize("how", ["close", "stop", "release"])
def test_it_can_be_ended_from_the_callback(replay, how):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    ready, results = threading.Event(), []

    def callback(frame):
        assert ready.wait(5)
        results.append(subscription.close() if how == "close" else getattr(camera, how)())
        results.append(frame.materialize().shape)       # It is still in hand
    subscription = camera.on_change(callback)
    ready.set()
    assert wait_until(lambda: len(results) == 2)
    assert results == [{"close": False, "stop": True, "release": None}[how], (312, 320, 4)]
    assert wait_until(lambda: not on_change_threads()) and subscription.closed
    assert camera.is_capturing is (how == "close")


def test_stop_ends_it_at_once(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(INSIDE))
    player.play_to(50)
    calls = []
    subscription = camera.on_change(lambda frame: calls.append(1))
    assert wait_until(lambda: calls)
    started = time.perf_counter()
    camera.stop()
    assert subscription.close() and time.perf_counter() - started < 0.5
    gc.collect()
    assert not [o for o in gc.get_objects() if type(o) is consumers._Snapshot]
    player.start(tiles=True)
    player.play_to(150)
    pause()
    assert len(calls) == 1 and subscription.closed, "of the stream that ended"


def test_after_an_interruption_it_is_told_everything(replay):  # noqa: F811
    timeline = Timeline()
    timeline.lose(100)
    camera, player, _ = stream(replay, timeline)
    player.play_to(50)
    handled = Checked()
    camera.on_change(handled)
    assert wait_until(lambda: handled.count == 1)
    player.play_to(1000)
    assert wait_until(lambda: handled.count == 2)
    assert handled.maps[1].reason == "reset" and handled.maps[1].since is None


def test_drop_oldest_is_called_for_each_frame(replay):  # noqa: F811
    camera, player, _ = stream(replay, drawing(A, B, INSIDE, FAR))
    player.play_to(50)
    go, handled = threading.Event(), Checked()

    def callback(frame):
        handled(frame)
        assert go.wait(10)
    camera.on_change(callback, policy="drop_oldest", max_buffer_len=3)
    assert wait_until(lambda: handled.count == 1)
    player.play_to(450)
    go.set()
    assert wait_until(lambda: handled.count == 4)
    assert [changes.accumulated_frames for changes in handled.maps[1:]] == [2, 1, 1]


def test_it_says_once_why_it_is_not_called(replay, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setattr(tile_stream, "WAIT_S", 0.03)
    monkeypatch.setattr(FakeTexture, "dxgi_format", 10)
    camera, player, _ = stream(replay, drawing(A))
    calls = []
    with caplog.at_level(logging.ERROR, logger="rapidshot"):
        subscription = camera.on_change(lambda frame: calls.append(1))
        player.play_to(50)
        assert wait_until(lambda: "on_change() waits" in caplog.text)
        pause(0.2)
        assert caplog.text.count("on_change() waits") == 1
        monkeypatch.setattr(FakeTexture, "dxgi_format", FakeTexture.__dict__.get("SDR", 87))
        player.play_to(150)
        assert wait_until(lambda: calls), "it goes on when the screen is SDR again"
    assert not subscription.closed


def test_it_ends_when_capture_has_failed(replay, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setattr(tile_stream, "WAIT_S", 0.05)
    camera, player, _ = stream(replay, Timeline())
    player.play_to(50)
    calls = []
    with caplog.at_level(logging.ERROR, logger="rapidshot"):
        subscription = camera.on_change(lambda frame: calls.append(1))
        assert wait_until(lambda: calls)
        fail(camera)
        assert wait_until(lambda: subscription.closed)
    assert "on_change() ends. Capture has failed for good" in caplog.text


def test_what_on_change_refuses(replay):  # noqa: F811
    camera, player = replay(Timeline())
    with pytest.raises(RuntimeError, match=r"start\(tiles=True\)"):
        camera.on_change(print)
    player.start(tiles=True)
    with pytest.raises(TypeError, match="callable"):
        camera.on_change(None)
    with pytest.raises(ValueError, match="add_reader"):
        camera.on_change(print, policy="block")
    with pytest.raises(ValueError):
        camera.on_change(print, region=(0, 0, 9999, 10))
    assert len(camera._tile_stream._readers) == 1 and not on_change_threads()
