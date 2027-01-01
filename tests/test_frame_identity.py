"""Every way of capturing says which image it returned (rapidshot.FrameId).

The replayed desktop knows which image each buffer holds, so an id can be
checked against the pixels it came with: one id for one image, always.
"""
import threading
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from _replay import FakeDuplicator, Timeline, pipeline, replay  # noqa: E402,F401
from rapidshot.frame import Frame  # noqa: E402

A, B = (0, 0, 40, 40), (100, 100, 140, 130)
ONE_SHOT = ["grab", "grab_frame", "grab_with_changes", "grab_tiles"]


def steady(count, step=10):
    timeline = Timeline(140, 130)
    for number in range(1, count):
        timeline.draw(number * step, A if number % 2 else B)
    return timeline


def waiting(camera):
    return len(camera._pooled_frames_deque)


def one_shot(camera, call):
    """(number of the image or None, frame_id) for any one-shot call."""
    if call == "grab":
        frame, frame_id = camera.grab(with_id=True)
        pixels = None if frame is None else frame.array.copy()
    else:
        frame = getattr(camera, call)()
        frame_id = None if frame is None else frame.frame_id
        pixels = {"grab_with_changes": lambda: frame.pixels.copy(),
                  "grab_tiles": lambda: frame.materialize(),
                  "grab_frame": lambda: None}[call]() if frame is not None else None
    if frame is not None:
        frame.release()
    return pixels, frame_id


# --------------------------------------------------------------------------
# one-shot calls
# --------------------------------------------------------------------------

@pytest.mark.parametrize("call", ONE_SHOT)
def test_each_image_gets_the_next_number(replay, call):  # noqa: F811
    camera, player = replay(steady(6))
    ids = []
    while player.now < 80:
        pixels, frame_id = one_shot(camera, call)
        if frame_id is None:
            assert pixels is None
            continue
        ids.append(frame_id)
        if pixels is not None:
            assert player.number_of(pixels) == len(ids) - 1
        assert frame_id.timestamp_qpc == player.qpc(player.timeline.presents[len(ids) - 1].at)
    assert [i.sequence for i in ids] == [1, 2, 3, 4, 5, 6]
    assert {(i.camera, i.generation) for i in ids} == {(camera._camera_id, 0)}


@pytest.mark.old_form
def test_calls_of_every_kind_share_one_numbering(replay):  # noqa: F811
    """shot() returns no id, but the image it took still shows as a gap."""
    camera, player = replay(steady(20))
    order = ["grab", "grab_tiles", "shot", "grab_frame", "grab_with_changes", "shot", "grab"]
    seen = []
    for call in order:
        while True:
            if call == "shot":
                if camera.shot(np.zeros((130, 140, 4), np.uint8)):
                    break
                continue
            _, frame_id = one_shot(camera, call)
            if frame_id is not None:
                seen.append(frame_id.sequence)
                break
    assert seen == [1, 2, 4, 5, 7]


def test_without_the_argument_nothing_changes_shape(replay):  # noqa: F811
    camera, player = replay(steady(3))
    frame = camera.grab()
    assert frame.array.shape == (130, 140, 4)
    frame.release()
    player.start()
    player.play_to(100)
    assert isinstance(camera.get_latest_frame(), np.ndarray)


def test_nothing_new_unpacks_too(replay):  # noqa: F811
    camera, player = replay(steady(1))
    camera.grab().release()
    assert camera.grab(with_id=True) == (None, None)


def test_a_grab_in_another_colour_has_an_id_as_well(replay):  # noqa: F811
    """These return plain arrays, which have nowhere to keep one."""
    camera, _ = replay(steady(2), output_color="RGB", pool_output=False)
    frame, frame_id = camera.grab(with_id=True)
    assert type(frame) is np.ndarray and frame_id.sequence == 1


def test_an_image_that_was_lost_leaves_a_gap(replay, monkeypatch):  # noqa: F811
    camera, player = replay(steady(4))
    camera.grab().release()
    process = camera._processor.process
    monkeypatch.setattr(camera._processor, "process", lambda *a, **k: 1 / 0)
    while camera.grab() is None and not camera._needs_reinit:
        pass
    monkeypatch.setattr(camera._processor, "process", process)
    frame_id = None
    while frame_id is None:
        _, frame_id = one_shot(camera, "grab")
    assert (frame_id.sequence, frame_id.generation) == (3, 1)


def test_ids_from_two_threads_belong_to_their_own_image(replay):  # noqa: F811
    camera, player = replay(steady(400, step=1))
    got, errors = [], []

    def work():
        try:
            while player.now < 500:
                frame, frame_id = camera.grab(with_id=True)
                if frame is not None:
                    got.append((frame_id, frame.array.copy()))
                    frame.release()
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not errors
    assert len({frame_id for frame_id, _ in got}) == len(got) > 50
    for frame_id, pixels in got:
        assert frame_id.timestamp_qpc == player.qpc(player.timeline.presents[player.number_of(pixels)].at)


# --------------------------------------------------------------------------
# streams
# --------------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["latest", "drop_oldest", "block"])
@pytest.mark.parametrize("newest", [True, False])
def test_a_streams_ids_match_its_images_and_count_what_was_missed(replay, policy, newest):  # noqa: F811
    rng = np.random.default_rng(3)
    timeline, at = Timeline(140, 130, seed=4), 0.0
    for _ in range(200):
        at += float(rng.choice([2, 8, 17, 40]))
        timeline.draw(at, A if rng.random() < 0.5 else B)
    size = 1 if policy == "latest" else 4
    camera, player = replay(timeline, max_buffer_len=size, pool_size_frames=size + 2)
    player.start(policy=policy)
    now, ids = 0.0, []
    read = camera.get_latest_frame if newest else camera.get_next_frame
    while now <= at:
        now += float(rng.integers(0, 90))
        if policy == "block":
            player.skip_to(now)
            player.play_until(now, lambda: waiting(camera) == size or player.caught_up)
        else:
            player.play_to(now)
        if waiting(camera):
            pixels, frame_id = read(with_id=True)
            assert frame_id.timestamp_qpc == player.qpc(timeline.presents[player.number_of(pixels)].at)
            ids.append(frame_id.sequence)
    assert len(ids) == len(set(ids)) > 30
    stats = camera.stream_stats
    assert max(ids) <= stats["frames_captured"]
    if not newest:
        # In order, so every number missing in between was dropped unread.
        assert ids == sorted(ids)
        missed = ids[-1] - len(ids)
        dropped = stats["consumer_drops"] + stats["stale_frames_replaced"]
        assert stats["frames_captured"] == len(ids) + dropped + waiting(camera)
        assert missed <= dropped <= missed + (stats["frames_captured"] - ids[-1])
        assert (missed == 0) == (policy == "block")


def test_a_repeat_in_video_mode_is_the_same_image_with_the_same_id(replay):  # noqa: F811
    timeline = Timeline()
    timeline.draw(100, A)
    camera, player = replay(timeline, max_buffer_len=20, pool_size_frames=22)
    player.start(video_mode=True, target_fps=50)
    player.play_to(200)
    pairs = []
    while waiting(camera):
        pixels, frame_id = camera.get_next_frame(with_id=True)
        pairs.append((player.number_of(pixels), frame_id.sequence))
    assert len(pairs) > 8 and set(pairs) == {(0, 1), (1, 2)} and pairs == sorted(pairs)


def test_the_numbers_go_on_across_stop_start_and_recovery(replay):  # noqa: F811
    timeline = steady(3)
    timeline.lose(1000)
    timeline.draw(3000, A)
    timeline.draw(4000, B)
    camera, player = replay(timeline)
    player.start()
    player.play_to(500)
    first = camera.get_latest_frame(with_id=True)[1]
    player.play_to(3500)
    second = camera.get_latest_frame(with_id=True)[1]
    camera.stop()
    player.start()
    player.play_to(4500)
    buffer, third = camera.get_next_frame_buffer(with_id=True)
    buffer.release()
    assert (first.sequence, first.generation) == (3, 0)
    assert (second.sequence, second.generation) == (5, 1)   # 4 was the image on recovery
    # 6 is the still screen that the second start() found.
    assert third.sequence == 7 and third.generation == 1
    assert first.camera == second.camera == third.camera


def test_a_confirmed_or_skipped_frame_keeps_its_id(replay):  # noqa: F811
    """max_age_ms renews the newest frame while the screen is still, and skips
    frames that are too old."""
    camera, player = replay(steady(3))
    player.start(max_age_ms=50)
    player.play_to(900)
    assert camera.get_latest_frame(with_id=True)[1].sequence == 3


def test_no_frame_in_time_unpacks_too(pipeline):  # noqa: F811
    camera, _, _, _ = pipeline(script=["timeout"])
    camera.start(target_fps=0)
    for read in (camera.get_latest_frame, camera.get_next_frame_buffer):
        assert read(with_id=True) == (None, None)


# --------------------------------------------------------------------------
# what a change map is relative to
# --------------------------------------------------------------------------

@pytest.mark.parametrize("call", ["grab_with_changes", "grab_tiles"])
def test_a_change_map_names_the_frame_it_is_relative_to(replay, call):  # noqa: F811
    """Other calls take images in between; the map skips over them."""
    timeline = steady(30)
    timeline.lose(300)
    timeline.draw(3000, A)
    camera, player = replay(timeline)
    images, last, baselines = {}, None, 0
    while player.now < 3500:
        if len(images) % 3 == 1 and player.now < 250:
            one_shot(camera, "grab")
        frame = getattr(camera, call)()
        if frame is None:
            continue
        with frame:
            image = frame.pixels.copy() if call == "grab_with_changes" else frame.materialize()
        changes = frame.changes
        assert frame.frame_id == changes.frame_id, "readable after release"
        if changes.since is None:
            assert changes.fallback_reason == "baseline"
            baselines += 1
        else:
            assert changes.since == last
            patched = images[changes.since].copy()
            for left, top, right, bottom in changes.rectangles:
                patched[top:bottom, left:right] = image[top:bottom, left:right]
            assert np.array_equal(patched, image)
        images[frame.frame_id] = image
        last = frame.frame_id
    assert baselines == 2 and len(images) > 10


# --------------------------------------------------------------------------
# the value itself
# --------------------------------------------------------------------------

def test_two_cameras_never_share_an_id(pipeline):  # noqa: F811
    first, output, _, device = pipeline()
    second = type(first)(output=output, device=device, output_color="BGRA")
    try:
        ids = [one_shot(camera, "grab")[1] for camera in (first, second)]
        assert ids[0].sequence == ids[1].sequence == 1
        assert ids[0] != ids[1] and ids[0].camera != ids[1].camera
    finally:
        second.release()


def test_an_id_is_a_plain_value():
    one, same = rapidshot.FrameId(1, 2, 0, 9), rapidshot.FrameId(1, 2, 0, 9)
    assert one == same and len({one, same}) == 1
    with pytest.raises(FrozenInstanceError):
        one.sequence = 3


def test_a_frame_built_by_hand_still_has_one():
    frame = Frame(object(), lambda: None, (0, 0, 4, 4), sequence=5, generation=2, present_time_qpc=7)
    assert frame.frame_id == rapidshot.FrameId(0, 5, 2, 7)
