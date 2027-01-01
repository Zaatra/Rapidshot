"""Timing, merged frames and recovery, replayed on a clock the test controls.

These are the things a live desktop cannot be asked to do on demand: present
three times while the consumer is busy, lose the duplication between two
frames, change size in the middle of a stream. See tests/_replay.py for what
the replay does and does not model.
"""
import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from _replay import Timeline, replay  # noqa: E402,F401
from rapidshot.util.errors import RapidShotDeviceError, RapidShotProtectedContentError  # noqa: E402
from test_change_map_fuzz import check  # noqa: E402

A, B, C = (0, 0, 40, 40), (130, 0, 180, 60), (200, 200, 300, 300)


def steady(presents, every_ms=10, **options):
    """A screen that changes one tile at a time, at an even rate."""
    timeline = Timeline(**options)
    for number in range(1, presents):
        timeline.draw(number * every_ms, (A, B, C)[number % 3])
    return timeline


def take(camera, player, call="get_latest_frame_buffer", region=None):
    """The number of the present a reader is handed, or None."""
    frame = getattr(camera, call)()
    if frame is None:
        return None
    number = player.number_of(getattr(frame, "array", frame), region)
    if hasattr(frame, "release"):       # not when the region is off the pool's size
        frame.release()
    return number


def waiting(camera):
    return len(camera._pooled_frames_deque)


# --------------------------------------------------------------------------
# one grab at a time
# --------------------------------------------------------------------------

def test_a_grab_waits_for_the_next_present_and_no_longer_than_its_timeout(replay):  # noqa: F811
    timeline = Timeline()
    timeline.draw(6, A)
    timeline.draw(40, B)
    camera, player = replay(timeline, timeout_ms=10)
    seen = []
    for _ in range(5):
        frame = camera.grab()
        seen.append((None if frame is None else player.number_of(frame.array), player.now))
        if frame is not None:
            frame.release()
    # The third present is 34 ms after the second: three timeouts, then it.
    assert seen == [(0, 0), (1, 6), (None, 16), (None, 26), (None, 36)]
    camera.grab().release()
    assert player.now == 40


def test_updates_the_consumer_was_too_slow_for_are_merged(replay):  # noqa: F811
    timeline = Timeline()
    timeline.draw(10, A)
    timeline.draw(20, B)
    timeline.draw(30, C)
    camera, player = replay(timeline)
    camera.grab_tiles().release()
    player.skip_to(35)
    with camera.grab_tiles() as merged:
        assert merged.changes.accumulated_frames == 3
        assert merged.changes.fallback_reason == "accumulated_frames"
        assert merged.changes.indices == (0, 1, 4, 5, 7, 8)
        assert merged.changes.present_time_qpc == player.qpc(30)
        assert player.number_of(merged.materialize()) == 3


def test_a_pointer_move_is_not_a_new_image(replay):  # noqa: F811
    timeline = Timeline()
    timeline.move_cursor(5)
    timeline.draw(8, A)
    camera, player = replay(timeline)
    camera.grab_tiles().release()
    assert camera.grab_tiles() is None
    assert player.now == 5
    with camera.grab_tiles() as frame:
        assert frame.changes.fallback_reason is None, "the pointer must not cost a full comparison"
        assert frame.changes.indices == (0,)


@pytest.mark.parametrize("call", ["grab_tiles", "grab_with_changes"])
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_exact_changes_through_gaps_losses_and_mode_changes(replay, call, rotation):  # noqa: F811
    """Every map equals a pixel scan against the last image this call returned.

    Presents come faster than the consumer some of the time, and the display is
    lost now and then, sometimes to come back with another size or rotation.
    """
    rng = np.random.default_rng([rotation, len(call)])
    timeline, at = Timeline(300, 270, rotation, seed=rotation), 0.0
    for _ in range(250):
        at += float(rng.choice([1, 4, 16, 30]))
        height, width = timeline.image.shape[:2]
        what = rng.random()
        if what < 0.06:
            # Sometimes more happens while the back-off waits, sometimes not.
            timeline.lose(at, refusals=int(rng.integers(0, 3)))
            at += float(rng.choice([0, 4000]))
        elif what < 0.08:
            size = [(300, 270), (129, 260), (257, 128)][rng.integers(3)]
            timeline.lose(at, size=size, rotation=int(rng.choice([0, 90, 180, 270])))
        elif what < 0.13:
            timeline.move_cursor(at)
        else:
            left, top = int(rng.integers(width)), int(rng.integers(height))
            timeline.draw(at, (left, top, min(left + int(rng.integers(1, 150)), width),
                               min(top + int(rng.integers(1, 150)), height)))
    camera, player = replay(timeline)
    before = generation = None
    reasons, numbers, resets = set(), [], 0
    while player.now < at:
        tight = bool(rng.integers(2))
        frame = getattr(camera, call)(tight_rectangles=tight)
        if frame is None:
            continue
        with frame:
            image = frame.pixels.copy() if call == "grab_with_changes" else frame.materialize()
            numbers.append(player.number_of(image))
            assert timeline.presents[numbers[-1]] is timeline.on_screen(player.now), "not the newest image"
            if generation != camera.generation:
                resets += generation is not None
                generation, before = camera.generation, None
            check(frame.changes, before, image, tight=tight)
            reasons.add(frame.changes.fallback_reason)
            before = image
        if rng.random() < 0.3:
            player.skip_to(player.now + float(rng.integers(1, 80)))
    assert numbers == sorted(numbers)
    assert resets >= 3 and "baseline" in reasons
    if not rotation:
        assert {None, "accumulated_frames"} <= reasons


def test_masked_protected_content_is_compared_in_full(replay):  # noqa: F811
    timeline = Timeline()
    timeline.draw(5, A, protected=True)
    timeline.draw(10, A)
    timeline.draw(15, A)
    camera, _ = replay(timeline)
    reasons = []
    for _ in range(4):
        with camera.grab_tiles() as frame:
            reasons.append(frame.changes.fallback_reason)
    assert reasons == ["baseline", "protected_content", "protected_content", None]


# --------------------------------------------------------------------------
# a running stream
# --------------------------------------------------------------------------

def test_latest_hands_out_the_image_on_screen(replay):  # noqa: F811
    camera, player = replay(steady(13))
    player.start(policy="latest")
    for now, expected in [(0, 0), (35, 3), (40, 4), (119, 11)]:
        player.play_to(now)
        assert take(camera, player) == expected
        assert waiting(camera) == 0
    player.play_to(500)
    stats = camera.stream_stats
    assert (stats["frames_captured"], stats["frames_consumed"]) == (13, 4)
    assert (stats["stale_frames_replaced"], stats["capture_drops"], stats["consumer_drops"]) == (8, 0, 0)


def test_drop_oldest_keeps_the_newest_frames_in_order(replay):  # noqa: F811
    camera, player = replay(steady(10), max_buffer_len=4, pool_size_frames=6)
    player.start(policy="drop_oldest")
    player.play_to(95)
    assert [take(camera, player, "get_next_frame_buffer") for _ in range(4)] == [6, 7, 8, 9]
    assert camera.stream_stats["consumer_drops"] == 6


def test_block_drops_nothing_and_windows_merges_the_rest(replay):  # noqa: F811
    camera, player = replay(steady(20), max_buffer_len=3, pool_size_frames=6)
    player.start(policy="block")
    player.play_until(100, lambda: waiting(camera) == 3)
    player.skip_to(100)             # the screen goes on while capture is held back
    assert take(camera, player, "get_next_frame_buffer") == 0
    player.play_until(100, lambda: waiting(camera) == 3)
    assert [take(camera, player, "get_next_frame_buffer") for _ in range(3)] == [1, 2, 10]
    stats = camera.stream_stats
    assert (stats["capture_drops"], stats["consumer_drops"]) == (7, 0), "presents 3 to 9 became one frame"


def test_a_stream_slower_than_the_screen_counts_what_it_missed(replay):  # noqa: F811
    camera, player = replay(steady(101, every_ms=4))
    player.start(policy="latest", target_fps=50)
    player.play_to(400)
    assert take(camera, player) == 100
    stats = camera.stream_stats
    # One frame each 20 ms, five presents apart. The first frame is the one the
    # desktop already had, and what led up to it is not a drop.
    assert (stats["frames_captured"], stats["capture_drops"]) == (21, 20 * 4)


def test_age_runs_from_the_present_not_from_a_late_capture(replay):  # noqa: F811
    timeline = Timeline()
    timeline.draw(25, A)
    camera, player = replay(timeline)
    player.start(target_fps=50)
    player.play_to(50)          # captured by the tick at 40
    assert take(camera, player) == 1
    assert camera.stream_stats["age_ms_last"] == 25


def test_max_age_follows_the_last_look_at_the_screen(replay):  # noqa: F811
    camera, player = replay(steady(3))
    player.start(policy="latest", max_age_ms=25)
    player.play_to(300)
    # Presented 280 ms ago and seen unchanged just now: still what is on screen.
    assert take(camera, player) == 2
    assert camera.stream_stats["age_ms_last"] == 280


def test_a_frame_from_before_a_long_rebuild_is_too_old(replay):  # noqa: F811
    timeline = steady(3)
    timeline.lose(30, refusals=2)
    timeline.draw(60, A)
    camera, player = replay(timeline, max_buffer_len=4, pool_size_frames=6)
    player.start(policy="drop_oldest", max_age_ms=25)
    player.play_to(29)
    assert waiting(camera) == 3
    player.play_to(4000)
    assert player.waits == [0.1, 0.5, 0.1, 1.0, 0.1, 2.0], "each refused rebuild waits longer"
    # The queue belonged to the lost duplication. What is there now is the
    # rebuilt one's first frame: the screen as it is after the wait.
    assert waiting(camera) == 1
    assert take(camera, player) == 3
    assert (camera.generation, camera.recovery_count) == (1, 1)


@pytest.mark.parametrize("policy", ["latest", "drop_oldest"])
def test_a_mode_change_during_a_stream(replay, policy):  # noqa: F811
    timeline = steady(5)
    timeline.lose(50, size=(200, 180), rotation=90)
    timeline.draw(5000, A)
    camera, player = replay(timeline, max_buffer_len=4, pool_size_frames=6)
    player.start(policy=policy)
    player.play_to(45)
    player.play_to(5000)
    frame = camera.get_latest_frame()
    assert frame.shape == (200, 180, 4)
    assert player.number_of(frame) == 6
    assert camera.is_capturing and (camera.width, camera.height) == (180, 200)


def test_a_streamed_region_survives_losing_the_display(replay):  # noqa: F811
    region = (20, 30, 160, 170)
    timeline = Timeline()
    timeline.draw(10, (100, 100, 150, 150))
    timeline.lose(20, size=(100, 100))
    timeline.lose(3000, size=(320, 312))
    camera, player = replay(timeline)
    player.start(region=region)
    player.play_to(15)
    assert take(camera, player, region=region) == 1
    player.play_to(2000)
    assert take(camera, player) == 2, "too small for the region: the whole screen"
    player.play_to(6000)
    assert take(camera, player, region=region) == 3, "and the region again once it fits"


def test_video_mode_repeats_the_last_image_while_the_screen_is_still(replay):  # noqa: F811
    timeline = Timeline()
    timeline.draw(100, A)
    camera, player = replay(timeline, max_buffer_len=7, pool_size_frames=9)
    player.start(video_mode=True, target_fps=50)
    player.play_to(200)
    assert [take(camera, player, "get_next_frame_buffer") for _ in range(waiting(camera))] == [0] + [1] * 6
    stats = camera.stream_stats
    assert (stats["frames_captured"], stats["frames_duplicated"], stats["consumer_drops"]) == (2, 9, 4)


def test_drawing_on_a_frame_does_not_show_up_in_later_repeats(replay):  # noqa: F811
    """A frame handed out is the caller's to draw on, and its buffer may be one
    the first repeats were copied from. Each repeat must come from the one
    before it, which is still in the queue."""
    camera, player = replay(Timeline(), max_buffer_len=3, pool_size_frames=5)
    player.start(video_mode=True, target_fps=50)
    for now in range(200, 1200, 60):
        player.play_to(now)
        frame = camera.get_next_frame_buffer()
        assert player.number_of(frame.array) == 0
        frame.array[...] = 0
        frame.release()
    assert camera.stream_stats["frames_duplicated"] > 50


@pytest.mark.parametrize("error,rebuilds", [
    (RapidShotDeviceError("the adapter was reset"), 1),
    (RapidShotProtectedContentError("a protected player is open"), 0),
])
def test_what_a_stream_does_after_each_kind_of_loss(replay, error, rebuilds):  # noqa: F811
    timeline = steady(3)
    timeline.lose(30, error)
    timeline.draw(2000, A)
    camera, player = replay(timeline)
    player.start()
    player.play_to(25)
    assert take(camera, player) == 2
    player.play_to(2500)
    assert take(camera, player) == 3
    assert camera.recovery_count == rebuilds
    if not rebuilds:
        assert "protected player" in camera.last_capture_error


@pytest.mark.old_form
def test_a_display_that_never_comes_back_ends_the_stream(replay):  # noqa: F811
    timeline = steady(3)
    timeline.lose(30, refusals=1000)
    camera, player = replay(timeline)
    player.start()
    player.play_until(1e6, lambda: not camera._capture_thread.is_alive())
    assert "Re-initialization failed after" in camera.last_capture_error
    assert player.now == pytest.approx(30 + 11.5e3, abs=600), "0.5 + 1 + 2 + 3 + 5 seconds of back-off"
    assert camera.stop()
    assert camera.grab_frame() is None


# --------------------------------------------------------------------------
# random streams
# --------------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["latest", "drop_oldest", "block"])
def test_random_streams_hand_out_real_images_in_order_and_account_for_all(replay, policy):  # noqa: F811
    rng = np.random.default_rng(["latest", "drop_oldest", "block"].index(policy))
    timeline, at = Timeline(140, 130, seed=1), 0.0
    for _ in range(300):
        at += float(rng.choice([1, 2, 8, 17, 40]))
        timeline.draw(at, A if rng.random() < 0.5 else (100, 100, 140, 130))
    size = 1 if policy == "latest" else 4
    camera, player = replay(timeline, max_buffer_len=size, pool_size_frames=size + 2)
    player.start(policy=policy)
    now, taken, held = 0.0, [], None
    while now <= at:
        now += float(rng.integers(0, 90))
        if policy == "block":
            player.skip_to(now)
            player.play_until(now, lambda: waiting(camera) == size or player.caught_up)
        else:
            player.play_to(now)
        for _ in range(min(int(rng.integers(0, 3)), waiting(camera))):
            frame = camera.get_next_frame_buffer()
            taken.append(player.number_of(frame.array))
            if policy == "latest":
                assert timeline.presents[taken[-1]] is timeline.on_screen(player.now)
            if held is not None:
                kept, pixels = held
                assert np.array_equal(kept.array, pixels), "a held buffer was written to"
                kept.release()
            held = frame, frame.array.copy()
    assert taken == sorted(set(taken)), "out of order, or handed out twice"
    assert len(taken) > 30
    if policy == "block":
        player.play_until(now, lambda: waiting(camera) == size or player.caught_up)
    stats = camera.stream_stats
    assert stats["frames_consumed"] == len(taken)
    assert stats["frames_captured"] == (len(taken) + waiting(camera) + stats["stale_frames_replaced"]
                                        + stats["consumer_drops"] + stats["frames_expired"])
    assert (stats["consumer_drops"] > 0) == (policy == "drop_oldest")
    if policy != "block":
        assert stats["frames_captured"] + stats["capture_drops"] == len(timeline.presents)
