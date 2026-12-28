"""Capture outlasts a sleeping display, a locked session and an unplugged monitor.

It used to try five times over 11.5 seconds and then fail for good, so an
unattended stream ended the first time the display went to sleep. The outages
here are replayed (tests/_replay.py): an hour of one takes no time.
"""
import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot.capture as capture_module  # noqa: E402
import rapidshot.core.output as output_module  # noqa: E402
from _replay import FakeDuplicator, Timeline, pipeline, replay, wait_until  # noqa: E402,F401
from rapidshot.recovery import CaptureGap, DuplicationLock  # noqa: E402
from rapidshot.util.desktop import DesktopState  # noqa: E402
from rapidshot.util.errors import (  # noqa: E402
    RapidShotDXGIError,
    RapidShotProtectedContentError,
    RapidShotReinitError,
)
from test_change_map_fuzz import check  # noqa: E402

SECOND = 1000.0
A, B = (0, 0, 40, 40), (100, 100, 140, 130)
real_wait_or_stop = capture_module._wait_or_stop


def small():
    timeline = Timeline(140, 130)
    timeline.draw(10, A)
    return timeline


def outages(*spans, **options):
    """A screen that changes just before and shortly after each outage."""
    timeline = small()
    for start, end in spans:
        timeline.draw(start - 5, B)
        timeline.outage(start, end, **options)
        timeline.draw(end + 1500, A)
    return timeline


def take(camera, player, call="get_latest_frame_buffer"):
    frame = getattr(camera, call)()
    number = player.number_of(getattr(frame, "array", frame))
    if hasattr(frame, "release"):
        frame.release()
    return number


def waiting(camera):
    return len(camera._pooled_frames_deque)


def assert_nothing_leaked(camera):
    """One duplicator alive, and every buffer accounted for."""
    alive = [dup for dup in FakeDuplicator.built if not dup.released]
    assert alive == [camera._duplicator]
    in_use = camera.memory_pool.get_stats()["in_use"]
    assert in_use == (waiting(camera) if camera.is_capturing else 0)


# --------------------------------------------------------------------------
# however long it lasts
# --------------------------------------------------------------------------

@pytest.mark.parametrize("seconds", [30, 300, 3600])
@pytest.mark.parametrize("unexplained_ms", [0, 4000])
def test_a_stream_outlasts_a_sleeping_display(replay, seconds, unexplained_ms):  # noqa: F811
    """Windows refuses for four seconds before it reports the display asleep."""
    start, end = 5 * SECOND, (5 + seconds) * SECOND
    camera, player = replay(outages((start, end), unexplained_ms=unexplained_ms))
    heard = []
    camera.on_capture_gap = heard.append
    player.start()
    player.play_to(start - 1)
    assert take(camera, player) == 2

    player.play_to(end - 1)
    assert "display is asleep" in camera.suspended_reason
    assert "Capture is suspended: the display is asleep" == camera.last_capture_error
    assert waiting(camera) == 0
    assert player.refused <= seconds + 10, "about one look a second, not a busy loop"
    assert max(player.waits) <= (3.0 if unexplained_ms else 1.0)

    player.play_to(end + 1100)
    assert camera.suspended_reason is None
    assert take(camera, player) == 2, "what the screen shows on waking"
    player.play_to(end + 2000)
    assert take(camera, player) == 3
    assert (camera.generation, camera.recovery_count) == (1, 1)

    (gap,) = camera.capture_gaps
    assert [g.state for g in heard] == ["suspended", "recovered"] and heard[1] is gap
    assert (heard[0].ended_qpc, heard[0].duration_ms) == (None, None)
    assert gap.suspended and "asleep" in gap.reason and gap.generation == 1
    assert gap.started_qpc == player.qpc(start)
    assert seconds * SECOND <= gap.duration_ms <= (seconds + 1.01) * SECOND
    stats = camera.stream_stats
    assert (stats["capture_gaps"], stats["capture_gap_ms"]) == (1, gap.duration_ms)
    assert_nothing_leaked(camera)


@pytest.mark.parametrize("seconds", [30, 3600])
@pytest.mark.parametrize("call", ["grab", "grab_frame", "grab_tiles", "grab_with_changes"])
def test_a_grab_loop_outlasts_one_too(replay, call, seconds):  # noqa: F811
    end = (1 + seconds) * SECOND
    camera, player = replay(outages((SECOND, end)))
    seen, calls = [], 0
    while player.now < end + 2 * SECOND:
        calls += player.now > 2 * SECOND
        frame = getattr(camera, call)()
        if frame is not None:
            seen.append(player.now)
            frame.release()
    assert not [now for now in seen if SECOND < now < end]
    assert end <= next(now for now in seen if now > SECOND) <= end + 1100
    assert seen[-1] == end + 1500
    assert calls < 3 * seconds + 200, "the waiting is done inside the call"
    assert_nothing_leaked(camera)


def test_shot_outlasts_one_too(replay):  # noqa: F811
    camera, player = replay(outages((SECOND, 60 * SECOND)))
    into = np.zeros((130, 140, 4), np.uint8)
    good, told = [], []
    camera.on_capture_gap = lambda gap: told.append((gap.state, player.now))
    while player.now < 62 * SECOND:
        if camera.shot(into):
            good.append((player.now, player.number_of(into)))
    assert not [now for now, _ in good if SECOND < now < 60 * SECOND]
    assert good[-1] == (61.5 * SECOND, 3)
    assert [state for state, _ in told] == ["suspended", "recovered"]
    assert told[0][1] <= 1.2 * SECOND, "known at the first refusal, not after twelve"
    assert_nothing_leaked(camera)


def test_locking_and_unlocking_again_and_again(replay):  # noqa: F811
    cycles = 100
    spans = [(n * 60 * SECOND, (n * 60 + 20) * SECOND) for n in range(1, cycles + 1)]
    camera, player = replay(outages(*spans, reason="the workstation is locked"))
    heard = []
    camera.on_capture_gap = heard.append
    player.start()
    threads = threading.active_count()
    for number, (start, end) in enumerate(spans):
        player.play_to(start + 5 * SECOND)
        assert "locked" in camera.suspended_reason and waiting(camera) == 0
        player.play_to(end + 5 * SECOND)
        assert take(camera, player) == 3 + 2 * number, "the newest image, every time"
        assert_nothing_leaked(camera)
    assert [gap.state for gap in heard] == ["suspended", "recovered"] * cycles
    assert (camera.generation, camera.recovery_count) == (cycles, cycles)
    assert camera.stream_stats["capture_gaps"] == cycles
    assert len(camera.capture_gaps) == 64, "the history is bounded"
    assert threading.active_count() == threads
    assert not camera._dup_lock().pending


@pytest.mark.parametrize("size,rotation", [(None, None), ((90, 200), 0), ((140, 130), 90)])
def test_a_monitor_unplugged_and_plugged_back_in(replay, size, rotation):  # noqa: F811
    timeline = small()
    timeline.outage(SECOND, 600 * SECOND, unplugged=True, size=size, rotation=rotation)
    timeline.draw(602 * SECOND, A)
    camera, player = replay(timeline)
    player.start()
    player.play_to(500 * SECOND)
    assert "disconnected" in camera.suspended_reason
    assert player.refused == 0, "a display that is not there is not asked to duplicate"
    player.play_to(603 * SECOND)
    frame = camera.get_latest_frame()
    assert player.timeline.presents[player.number_of(frame)] is timeline.on_screen(player.now)
    assert frame.shape[:2] == (camera.height, camera.width)
    assert_nothing_leaked(camera)


def test_a_new_reason_while_suspended_is_the_same_gap(replay):  # noqa: F811
    """Locked, then asleep, then for a while no reason at all."""
    timeline = small()
    timeline.outage(SECOND, 40 * SECOND, reason="the workstation is locked")
    timeline.outage(40 * SECOND, 80 * SECOND)
    timeline.outage(80 * SECOND, 84 * SECOND, unexplained_ms=9e9)
    timeline.draw(90 * SECOND, A)
    camera, player = replay(timeline)
    heard = []
    camera.on_capture_gap = heard.append
    player.start()
    player.play_to(30 * SECOND)
    assert "locked" in camera.suspended_reason
    player.play_to(70 * SECOND)
    assert "asleep" in camera.suspended_reason
    player.play_to(82 * SECOND)
    assert camera.suspended_reason is None and not camera._capture_permanently_failed
    player.play_to(91 * SECOND)
    assert take(camera, player) == 2
    assert [gap.state for gap in heard] == ["suspended", "recovered"]


# --------------------------------------------------------------------------
# a genuine failure still ends capture
# --------------------------------------------------------------------------

def test_an_unexplained_refusal_is_still_bounded(replay):  # noqa: F811
    camera, player = replay(outages((SECOND, 1e9), unexplained_ms=9e9))
    heard = []
    camera.on_capture_gap = heard.append
    player.start()
    player.play_until(100 * SECOND, lambda: not camera._capture_thread.is_alive())
    assert player.refused == 5 and [w for w in player.waits if w != 0.1] == [0.5, 1.0, 2.0, 3.0, 5.0]
    assert "after 5 attempts: duplication was denied" in camera.last_capture_error
    (gap,) = heard
    assert (gap.state, gap.suspended, camera.suspended_reason) == ("failed", False, None)
    assert "duplication was denied" in gap.reason


def test_failures_before_a_suspension_do_not_count_after_it(replay):  # noqa: F811
    """Three unexplained failures and then four more are not five in a row."""
    timeline = small()
    timeline.outage(SECOND, 60 * SECOND, unexplained_ms=4000)
    timeline.outage(60 * SECOND, 67 * SECOND, unexplained_ms=9e9)
    timeline.draw(75 * SECOND, A)
    camera, player = replay(timeline)
    player.start()
    player.play_to(76 * SECOND)
    assert take(camera, player) == 2


def test_a_quick_rebuild_is_a_gap_but_not_a_suspension(replay):  # noqa: F811
    timeline = small()
    timeline.lose(20)
    timeline.draw(2 * SECOND, A)
    camera, player = replay(timeline)
    heard = []
    camera.on_capture_gap = heard.append
    player.start()
    player.play_to(3 * SECOND)
    (gap,) = heard
    assert (gap.state, gap.suspended) == ("recovered", False)
    assert gap.duration_ms == pytest.approx(600)
    assert gap.frames_dropped == 1, "the frame from before it, still unread"


# --------------------------------------------------------------------------
# no frame from before
# --------------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["latest", "drop_oldest", "block"])
def test_what_happens_to_frames_already_queued(replay, policy):  # noqa: F811
    """'latest' promises the screen as it is, so its frame goes at once. The
    ordered policies promise history, so theirs can be read until capture is back."""
    timeline = outages((SECOND, 60 * SECOND))
    camera, player = replay(timeline, max_buffer_len=5, pool_size_frames=7)
    player.start(policy=policy)
    player.play_to(30 * SECOND)
    queued = 0 if policy == "latest" else 3
    assert waiting(camera) == queued
    if queued:
        assert take(camera, player, "get_next_frame_buffer") == 0
    player.play_to(61.2 * SECOND)
    assert waiting(camera) == 1 and take(camera, player) == 2
    (gap,) = camera.capture_gaps
    assert gap.frames_dropped == (1 if policy == "latest" else 2)
    assert_nothing_leaked(camera)


def test_exact_changes_start_again_from_a_whole_image(replay):  # noqa: F811
    camera, player = replay(outages((SECOND, 40 * SECOND)))
    before, reasons = None, []
    while player.now < 42 * SECOND:
        frame = camera.grab_tiles()
        if frame is None:
            continue
        with frame:
            image = frame.materialize()
            if camera.generation and len(reasons) == 3:
                before = None
            check(frame.changes, before, image, tight=False)
            reasons.append(frame.changes.fallback_reason)
            before = image
    assert reasons == ["baseline", None, None, "baseline", None]


def test_random_streams_through_outages_account_for_every_frame(replay):  # noqa: F811
    rng = np.random.default_rng(5)
    timeline, at, spans = Timeline(140, 130, seed=2), 0.0, 0
    for _ in range(400):
        at += float(rng.choice([5, 20, 300]))
        if rng.random() < 0.08:
            end = at + float(rng.choice([200, 3000, 9000, 20000]))
            timeline.outage(at, end, unexplained_ms=float(rng.choice([0, 4000])),
                            unplugged=bool(rng.random() < 0.3))
            at, spans = end + 1, spans + 1
        else:
            timeline.draw(at, A if rng.random() < 0.5 else B)
    camera, player = replay(timeline, max_buffer_len=4, pool_size_frames=6)
    player.start(policy="drop_oldest")
    taken, now = [], 0.0
    while now <= at:
        now += float(rng.integers(0, 4000))
        player.play_to(now)
        for _ in range(min(int(rng.integers(0, 4)), waiting(camera))):
            taken.append(take(camera, player, "get_next_frame_buffer"))
    stats, gaps = camera.stream_stats, camera.capture_gaps
    assert spans > 20 and taken == sorted(taken)
    assert camera.generation == camera.recovery_count == len(gaps) == stats["capture_gaps"]
    assert stats["frames_captured"] == (len(taken) + waiting(camera) + stats["consumer_drops"]
                                        + sum(gap.frames_dropped for gap in gaps))
    assert_nothing_leaked(camera)


# --------------------------------------------------------------------------
# stopping
# --------------------------------------------------------------------------

def test_stopping_while_suspended_and_starting_again(replay):  # noqa: F811
    camera, player = replay(outages((SECOND, 60 * SECOND)))
    player.start()
    player.play_to(30 * SECOND)
    assert camera.suspended_reason and camera.stop() is True
    assert not camera.is_capturing
    player.start()
    player.play_to(62 * SECOND)
    assert take(camera, player) == 3
    assert_nothing_leaked(camera)


@pytest.mark.parametrize("explained", [True, False])
def test_stop_does_not_wait_out_the_back_off(pipeline, monkeypatch, explained):  # noqa: F811
    """In real time, with the real wait, which is a minute long here."""
    camera, _, _, _ = pipeline(script=["frame", RapidShotReinitError("lost")])
    FakeDuplicator.construct_errors = [RapidShotDXGIError("refused")] * 100
    entered = threading.Event()

    def wait(event, seconds):
        entered.set()
        return real_wait_or_stop(event, 60)

    monkeypatch.setattr(capture_module, "_wait_or_stop", wait)
    if explained:
        camera._suspend("the display is asleep")
    camera.start(target_fps=0)
    assert entered.wait(5)
    began = time.monotonic()
    assert camera.stop() is True
    assert time.monotonic() - began < 1.0
    assert camera._reinit_attempts == 0, "a wait that was cut short is not a failed attempt"


def test_release_while_suspended(replay):  # noqa: F811
    camera, player = replay(outages((SECOND, 60 * SECOND)))
    player.start()
    player.play_to(30 * SECOND)
    thread = camera._capture_thread
    camera.release()
    assert not thread.is_alive()
    assert all(dup.released for dup in FakeDuplicator.built)


# --------------------------------------------------------------------------
# telling the user
# --------------------------------------------------------------------------

def test_a_callback_can_use_the_camera_and_cannot_break_it(replay, caplog):  # noqa: F811
    """It runs with no lock held, or a callback that waits for another thread
    would deadlock against that thread's use of the camera."""
    camera, player = replay(outages((SECOND, 60 * SECOND)))
    free = []

    def callback(gap):
        def try_lock():
            got = camera._dup_lock().acquire(timeout=2)
            free.append(got)
            if got:
                camera._dup_lock().release()
        other = threading.Thread(target=try_lock)
        other.start()
        other.join()
        raise RuntimeError("the user's bug")

    camera.on_capture_gap = callback
    player.start()
    player.play_to(62 * SECOND)
    assert free == [True, True]
    assert take(camera, player) == 3
    assert "the user's bug" in caplog.text


def test_a_callback_can_stop_the_stream(replay):  # noqa: F811
    camera, player = replay(outages((SECOND, 60 * SECOND)))
    camera.on_capture_gap = lambda gap: camera.stop()
    player.start()
    thread = camera._capture_thread
    player.play_until(30 * SECOND, lambda: not thread.is_alive())
    assert not camera.is_capturing


def test_the_lock_makes_calls_only_when_it_is_really_free():
    lock, made = DuplicationLock(), []
    with lock:
        with lock:
            lock.pending.append((made.append, 1))
        assert made == []
        assert lock.acquire(timeout=1)
        lock.release()
        assert made == []
    assert made == [1]


def test_a_released_camera_is_freed_without_the_garbage_collector(pipeline):  # noqa: F811
    """The lock must not point back at the camera: __del__ is what releases a
    camera nobody released."""
    import gc
    import weakref
    camera, output, _, device = pipeline()
    camera = capture_module.ScreenCapture(output=output, device=device, output_color="RGB")
    gone = weakref.ref(camera)
    gc.collect()
    gc.disable()
    try:
        del camera
        assert gone() is None
    finally:
        gc.enable()


# --------------------------------------------------------------------------
# recognising it
# --------------------------------------------------------------------------

@pytest.mark.parametrize("call", ["grab", "grab_frame"])
@pytest.mark.parametrize("asleep", [True, False])
def test_an_acquire_refused_by_the_desktop_schedules_a_rebuild(pipeline, monkeypatch, call, asleep):  # noqa: F811
    """Protected content by itself does not: a rebuild cannot help with that."""
    camera, _, _, _ = pipeline(script=[RapidShotProtectedContentError("denied"), "frame"])
    reason = "the display is asleep" if asleep else None
    monkeypatch.setattr(capture_module, "describe_desktop_access",
                        lambda: DesktopState("Default", "Default", True, reason))
    assert getattr(camera, call)() is None
    assert camera._needs_reinit is asleep


class FakeDxgiOutput:
    def __init__(self, name, attached=True):
        self.name, self.attached = name, attached

    def GetDesc(self, ref):
        ref._obj.DeviceName, ref._obj.AttachedToDesktop = self.name, self.attached


def test_an_output_finds_its_display_again(monkeypatch):
    output = output_module.Output(FakeDxgiOutput("DISPLAY2"))
    displays = [[FakeDxgiOutput("DISPLAY1")], [FakeDxgiOutput("DISPLAY2")]]
    monkeypatch.setattr(output_module, "enum_dxgi_adapters", lambda: range(len(displays)))
    monkeypatch.setattr(output_module, "enum_dxgi_outputs", lambda n: displays[n])
    assert output.reconnect() and output.output is displays[1][0]

    displays[1] = [FakeDxgiOutput("DISPLAY2", attached=False)]
    assert not output.reconnect() and not output.connected
    displays[1] = []
    assert not output.reconnect()

    def broken():
        raise OSError("no factory")

    displays[1] = [FakeDxgiOutput("DISPLAY2")]
    assert output.reconnect() and output.connected
    held = output.output
    monkeypatch.setattr(output_module, "enum_dxgi_adapters", broken)
    assert output.reconnect() and output.output is held, "not knowing is not the same as not there"


def test_wgc_treats_an_unplugged_display_as_recoverable_and_a_closed_window_as_not():
    from rapidshot.core import wgc
    from rapidshot.util.errors import RapidShotSourceClosedError
    backend = wgc.WgcBackend.__new__(wgc.WgcBackend)
    backend.timeout_ms = 1
    backend._session = types.SimpleNamespace(acquire=lambda timeout: {"status": "closed"})
    backend.geometry = wgc.WgcMonitorGeometry.__new__(wgc.WgcMonitorGeometry)
    backend.geometry.output, backend.geometry._size = types.SimpleNamespace(devicename="DISPLAY1"), (1, 1)
    with pytest.raises(RapidShotReinitError, match="disconnected"):
        backend.update_frame()
    backend.geometry = "a window"
    with pytest.raises(RapidShotSourceClosedError):
        backend.update_frame()


def test_a_gap_is_a_plain_value():
    gap = CaptureGap("recovered", "asleep", 1, 2, 3.0, True, 0, 1)
    with pytest.raises(AttributeError):
        gap.state = "failed"
