"""``start(video_mode=True)``: a frame at every tick, whatever the screen and the readers do.

Until 2.13 a repeat was copied from the newest queued frame, so it stopped as soon as a
reader had taken that, which a recorder does at once."""
import collections
import logging
import time
import types

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot.capture as capture_module  # noqa: E402
from rapidshot.util import timer as timer_module  # noqa: E402
from rapidshot.util.timer import Pacer  # noqa: E402

from _replay import Timeline, pipeline, replay, wait_until  # noqa: E402,F401
from test_cupy_processor_paths import NumpyAsCupy  # noqa: E402

READERS = ("get_next_frame", "get_latest_frame", "get_next_frame_buffer", "get_latest_frame_buffer")
COLORS = {
    "BGRA": lambda image: image,
    "RGB": lambda image: image[..., 2::-1],
    "BGR": lambda image: image[..., :3],
    "RGBA": lambda image: np.dstack([image[..., 2::-1], image[..., 3]]),
    "GRAY": None,
}


def complaints(caplog):
    """About the stream, and not about the versions of NumPy and OpenCV."""
    return [record for record in caplog.records if record.name != "rapidshot.processor.base"]


def waiting(camera):
    return len(camera._pooled_frames_deque)


def read(camera, how):
    frame, frame_id = getattr(camera, how)(with_id=True)
    pixels = np.array(getattr(frame, "array", frame))
    if hasattr(frame, "release"):
        frame.release()
    return pixels, frame_id


# --------------------------------------------------------------------------
# repeats
# --------------------------------------------------------------------------

@pytest.mark.parametrize("how", READERS)
@pytest.mark.parametrize("pooled", [True, False], ids=["pool", "plain"])
@pytest.mark.parametrize("color", COLORS)
def test_a_reader_that_takes_every_frame_gets_one_each_tick(replay, caplog, color, pooled, how):  # noqa: F811
    timeline = Timeline()
    timeline.draw(190, (3, 3, 50, 50))
    camera, player = replay(timeline, output_color=color, pool_output=pooled, pool_size_frames=2)
    with caplog.at_level(logging.WARNING, logger="rapidshot"):
        player.start(video_mode=True, target_fps=50)
        frames = []
        for now in range(0, 400, 20):
            player.play_to(now)
            assert waiting(camera) == 1, f"at {now} ms"
            frames.append(read(camera, how))
    assert not complaints(caplog)
    for number, event in enumerate(timeline.presents):
        shown = frames[:10] if number == 0 else frames[10:]
        assert {frame_id.sequence for _, frame_id in shown} == {number + 1}
        assert {frame_id.timestamp_qpc for _, frame_id in shown} == {player.qpc(event.at)}
        for pixels, _ in shown:
            np.testing.assert_array_equal(pixels, shown[0][0])
        if COLORS[color] is not None:
            np.testing.assert_array_equal(shown[0][0], COLORS[color](event.image))
    assert frames[0][0].shape == frames[-1][0].shape and (frames[0][0] != frames[-1][0]).any()
    stats = camera.stream_stats
    assert (stats["frames_captured"], stats["frames_duplicated"], stats["consumer_drops"]) == (2, 18, 0)
    camera.stop()
    for pool in (camera.memory_pool, camera._output_pool):
        assert pool is None or pool.get_stats()["in_use"] == 0


@pytest.mark.parametrize("color", COLORS)
@pytest.mark.parametrize("pooled", [True, False], ids=["pool", "plain"])
def test_without_a_reader_the_queue_fills_and_goes_on(replay, caplog, color, pooled):  # noqa: F811
    """RGBA took its repeats from the staging buffers, of which there is one."""
    camera, player = replay(Timeline(), output_color=color, pool_output=pooled, max_buffer_len=5, pool_size_frames=7)
    with caplog.at_level(logging.WARNING, logger="rapidshot"):
        player.start(video_mode=True, target_fps=100)
        player.play_to(500)
    assert not complaints(caplog)
    assert waiting(camera) == 5 and camera.stream_stats["frames_duplicated"] == 50


@pytest.mark.parametrize("color", ["BGRA", "RGB"])
def test_readers_that_hold_every_buffer_do_not_stop_it(replay, color):  # noqa: F811
    camera, player = replay(Timeline(), output_color=color, pool_size_frames=3)
    player.start(video_mode=True, target_fps=50)
    held = []
    for now in range(0, 400, 20):
        player.play_to(now)
        held.append(camera.get_next_frame_buffer())
    assert all(frame is not None for frame in held)
    images = [np.asarray(getattr(frame, "array", frame)) for frame in held]
    assert not any(np.shares_memory(images[0], image) for image in images[1:])
    for frame in held:
        frame.release()


@pytest.mark.parametrize("color", ["BGRA", "RGB"])
def test_on_a_rotated_screen(replay, caplog, color):  # noqa: F811
    """The staging buffers have the panel's shape, and the images the desktop's."""
    camera, player = replay(Timeline(rotation=90), output_color=color, pool_size_frames=4)
    player.start(video_mode=True, target_fps=50)
    images = []
    for now in range(0, 200, 20):
        player.play_to(now)
        images.append(read(camera, "get_next_frame")[0])
    assert not complaints(caplog) and images[0].shape[:2] == (320, 312)
    for image in images:
        np.testing.assert_array_equal(image, images[0])


def test_what_a_reader_draws_is_its_own(replay):  # noqa: F811
    camera, player = replay(Timeline(), pool_size_frames=3)
    player.start(video_mode=True, target_fps=50)
    for now in range(0, 400, 20):
        player.play_to(now)
        frame = camera.get_latest_frame_buffer()
        assert player.number_of(frame.array) == 0
        frame.array[...] = 0
        frame.release()


def test_repeats_are_as_fresh_as_the_last_look(replay):  # noqa: F811
    """max_age_ms counts from when the screen was last seen to be like this."""
    camera, player = replay(Timeline())
    player.start(video_mode=True, target_fps=50, max_age_ms=30)
    for now in range(0, 1000, 20):
        player.play_to(now)
        assert read(camera, "get_next_frame")[1].sequence == 1
    assert camera.stream_stats["frames_expired"] == 0
    assert camera.stream_stats["age_ms_last"] == 980


def test_after_a_rebuild_nothing_old_is_repeated(replay):  # noqa: F811
    timeline = Timeline()
    timeline.lose(200, size=(200, 100))
    camera, player = replay(timeline)
    player.start(video_mode=True, target_fps=50)
    shapes = []
    for now in range(0, 1400, 20):
        player.play_to(now)
        while waiting(camera):
            shapes.append(read(camera, "get_next_frame")[0].shape[:2])
    assert shapes.count((312, 320)) >= 10 and shapes.count((100, 200)) >= 10
    assert shapes == sorted(shapes, reverse=True), "the old size came back"


def test_a_rebuild_while_the_copy_is_made(pipeline, monkeypatch):  # noqa: F811
    cam, _, _, _ = pipeline(output_color="BGRA", pool_size_frames=3)
    cam._pooled_frames_deque = collections.deque(maxlen=4)
    cam._keep_for_repeats(np.zeros((48, 64, 4), np.uint8), 1, 1, None)
    copy = cam._copy_to_hand_out

    def interrupted(image):
        frame = copy(image)
        cam._drain_frame_queue()
        return frame

    monkeypatch.setattr(cam, "_copy_to_hand_out", interrupted)
    cam._queue_a_repeat()
    assert waiting(cam) == 0 and cam.memory_pool.get_stats()["in_use"] == 0


def test_a_copy_that_fails_is_reported_and_not_fatal(pipeline, monkeypatch, caplog):  # noqa: F811
    cam, _, _, _ = pipeline()
    cam._pooled_frames_deque = collections.deque(maxlen=4)
    cam._queue_a_repeat()                                   # nothing captured yet
    cam._keep_for_repeats(np.zeros((48, 64, 3), np.uint8), 1, 1, None)

    def fail(image):
        raise MemoryError("no memory")

    monkeypatch.setattr(cam, "_copy_to_hand_out", fail)
    cam._queue_a_repeat()
    assert waiting(cam) == 0 and "could not repeat the last frame: no memory" in caplog.text


def test_on_the_gpu_a_frame_is_copied_before_a_reader_can_have_it(pipeline, monkeypatch):  # noqa: F811
    """A CuPy copy is only queued when the call returns."""
    cam, _, _, _ = pipeline(output_color="BGRA", pool_size_frames=3)
    cam._pooled_frames_deque = collections.deque(maxlen=4)
    cam.nvidia_gpu = True
    waited = []
    fake = NumpyAsCupy()
    fake.cuda = types.SimpleNamespace(get_current_stream=lambda: types.SimpleNamespace(
        synchronize=lambda: waited.append((cam._repeat is None, waiting(cam)))))
    monkeypatch.setattr(capture_module, "_require_cupy", lambda: fake)
    cam._keep_for_repeats(np.full((48, 64, 4), 7, np.uint8), 1, 1, None)
    cam._queue_a_repeat()
    assert waited == [(True, 0), (False, 0)], "each copy before its image is given on"
    cam._keep_for_repeats(np.full((48, 64, 4), 8, np.uint8), 1, 1, None)
    assert [(frame.array == 7).all() for frame in cam._pooled_frames_deque] == [True]
    cam._drain_frame_queue()


# --------------------------------------------------------------------------
# a screen that stands still from the start
# --------------------------------------------------------------------------

@pytest.mark.parametrize("video", [True, False])
@pytest.mark.parametrize("fps", [0, 50])
def test_a_stream_starts_with_what_is_on_the_screen(replay, video, fps):  # noqa: F811
    """Windows hands out an unchanged image once, and here grab() has had it."""
    camera, player = replay(Timeline())
    camera.grab().release()
    for _ in range(2):
        player.start(video_mode=video, target_fps=fps)
        player.play_to(player.now + 200)
        frame = camera.get_latest_frame()
        assert frame is not None and player.number_of(frame) == 0
        assert camera.stream_stats["frames_captured"] == 1
        camera.stop()


# --------------------------------------------------------------------------
# the rate
# --------------------------------------------------------------------------

@pytest.mark.parametrize("fps", [0.5, 23.976, 24, 29.97, 30, 60, 90, 120, 144, 165, 240, 1000, 2500])
def test_a_tick_is_never_early_and_none_is_lost(fps):
    now = [5.0]
    pacer = Pacer(fps, lambda: now[0])
    due = [pacer.next()]
    for _ in range(5000):
        due.append(pacer.next())
        now[0] = max(now[0], due[-1]) + 0.1 / fps       # work that takes a tenth of the time
    np.testing.assert_allclose(np.array(due) - 5.0, np.arange(5001) / fps, atol=1e-6)


def test_missed_ticks():
    now = [0.0]
    skips, catches_up = Pacer(100, lambda: now[0]), Pacer(100, lambda: now[0], catch_up_s=1.0)
    for pacer in (skips, catches_up):
        assert pacer.next() == 0
    now[0] = 0.055
    assert skips.next() == pytest.approx(0.05), "the five missed are one, at once"
    assert skips.next() == pytest.approx(0.06), "and it is on time again"
    assert [round(catches_up.next(), 6) for _ in range(6)] == [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    now[0] = 10.005
    assert catches_up.next() == pytest.approx(10.0), "not a thousand of them"
    catches_up.undo()
    assert catches_up.next() == pytest.approx(10.0)


@pytest.mark.parametrize("fps", [24, 60, 144, 240, 1000])
def test_the_number_of_frames_is_the_length_of_the_video(replay, fps):  # noqa: F811
    """Also above 100 a second, where waiting for a change took longer than a tick."""
    timeline = Timeline(140, 130)
    for at in range(100, 900, 7):
        timeline.draw(at, (3, 3, 50, 50))
    camera, player = replay(timeline, output_color="BGR")
    player.start(video_mode=True, target_fps=fps)
    player.play_to(2000)
    stats = camera.stream_stats
    assert stats["frames_captured"] + stats["frames_duplicated"] == 2 * fps + 1
    camera.stop()
    assert camera._duplicator.timeout_ms == 10, "as before the stream"


def test_a_stream_held_back_for_a_moment_makes_up_for_it(replay):  # noqa: F811
    camera, player = replay(Timeline(), output_color="BGR", max_buffer_len=4)
    player.start(video_mode=True, target_fps=100, policy="block")
    player.play_until(300, lambda: waiting(camera) == 4)
    player.skip_to(300)
    count = 0
    while count < 31:
        assert wait_until(lambda: waiting(camera))
        camera.get_next_frame()
        count += 1
    player.play_to(300)
    assert waiting(camera) == 0, "31 ticks from 0 to 300 ms, and no more"


def test_a_real_timer_waits_as_long_as_it_is_told():
    handle = timer_module.create_high_resolution_timer()
    try:
        for seconds in (0.0, 0.0125, 0.05):
            start = time.perf_counter()
            timer_module.set_timer(handle, seconds)
            assert timer_module.wait_for_timer(handle, 5000) == 0
            assert seconds - 0.002 <= time.perf_counter() - start < seconds + 1
    finally:
        timer_module.close_timer(handle)


@pytest.mark.parametrize("value", [None, "60", True, float("nan"), float("inf")])
def test_a_rate_that_is_no_number(pipeline, value):  # noqa: F811
    cam, _, _, _ = pipeline()
    with pytest.raises(ValueError, match="target_fps must be a number"):
        cam.start(target_fps=value)
    assert not cam.is_capturing


def test_a_slow_rate_does_not_hold_up_stop(pipeline, monkeypatch):  # noqa: F811
    cam, _, _, _ = pipeline()
    asked = []
    monkeypatch.setattr(capture_module, "set_timer", lambda handle, seconds: asked.append(seconds))
    cam.start(target_fps=0.01)
    assert wait_until(lambda: asked)
    assert cam.stop() is True and max(asked) <= 0.5
