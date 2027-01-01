"""``MonitorGroup``: several displays as one, and how well their images fit together.

Above the cameras everything is decided by times, so the displays here are scripted: what
each shows, from when, and how late Windows tells. At the end, the real ones.
"""
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("comtypes")

import rapidshot  # noqa: E402
from rapidshot import BufferReleasedError, FrameBundle, FrameId, Monitor, MonitorGroup, PoolExhaustedError, Region  # noqa: E402,E501
from rapidshot import capture as capture_module  # noqa: E402
from rapidshot import monitor_group  # noqa: E402
from rapidshot.util.errors import RapidShotError, RapidShotReinitError  # noqa: E402

from _replay import pipeline  # noqa: E402,F401
from test_sources import two_displays  # noqa: E402


class Clock:
    """Time passes when somebody sleeps or asks a display."""

    now = 1000.0
    sleeps = 0

    def sleep(self, seconds):
        self.now += seconds * 1000
        self.sleeps += 1


class Screen:
    """A camera on a display that shows ``updates``: (from when, a value for all pixels)."""

    def __init__(self, clock, number, left, top, width, height, updates, delay=0.2):
        self.clock, self.number, self.delay = clock, number, delay
        self.updates = [(1000.0 + at, value) for at, value in updates]
        self.width, self.height = width, height
        self.place = left, top
        self._output = SimpleNamespace(screen_origin=lambda: self.place)
        self._retry_at = self.suspended_reason = None
        self._capture_permanently_failed = self._last_grab_unchanged = self.released = False
        self.last_capture_error = ""
        self.taken, self.regions, self.blind, self.refusal = 0, [], False, None

    def grab_view(self, region):
        self.clock.now += 0.01
        self.regions.append(region)
        self._last_grab_unchanged = False
        if self.refusal is not None:
            raise self.refusal
        if self.blind or self.suspended_reason:
            return None
        ready = sum(at + self.delay <= self.clock.now for at, _ in self.updates)
        if ready <= self.taken:
            self._last_grab_unchanged = True
            return None
        self.taken = ready
        self.clock.now += 0.5           # the copy
        at, value = self.updates[ready - 1]
        left, top, right, bottom = region
        pixels = np.full((bottom - top, right - left, 4), value, np.uint8)
        return SimpleNamespace(pixels=pixels, frame_id=FrameId(self.number, ready, 0, int(at * 1000)))

    def release(self):
        self.released = True


@pytest.fixture
def group(monkeypatch):
    """make(screen options...) -> (group, screens, clock)."""
    clock = Clock()
    monkeypatch.setattr(monitor_group, "_now_ms", lambda: clock.now)
    monkeypatch.setattr(monitor_group, "_ms_of", lambda frame_id: frame_id.timestamp_qpc / 1000)
    monkeypatch.setattr(monitor_group, "time", SimpleNamespace(sleep=clock.sleep, monotonic=lambda: clock.now / 1000))

    def make(*screens, source=None, **options):
        made = [Screen(clock, number, *place, updates, **more)
                for number, (place, updates, more) in enumerate(screens)]
        factory = SimpleNamespace(_indices_for_group=lambda source: range(len(made)),
                                  _create_for_group=lambda index, **options: made[index])
        monkeypatch.setattr(rapidshot, "get_factory", lambda: factory)
        return MonitorGroup(source, **options), made, clock

    return make


LEFT, RIGHT = (0, 0, 8, 6), (8, 0, 8, 6)


def values(bundle):
    return [int(part.pixels[0, 0, 0]) for part in bundle.parts]


def test_the_first_waits_for_every_display(group):
    made, _, clock = group((LEFT, [(0, 1)], {}), (RIGHT, [(40, 2)], {}))
    bundle = made.capture()
    assert values(bundle) == [1, 2] and not bundle.missing
    assert [part.changed for part in bundle.parts] == [True, True]
    assert clock.now < 1045


def test_it_does_not_wait_for_ever(group):
    made, _, clock = group((LEFT, [(0, 1)], {}), (RIGHT, [], {}))
    bundle = made.capture()
    assert values(bundle) == [1] and "not delivered" in bundle.missing[Monitor(1)]
    assert 1500 <= clock.now < 1510
    assert made.capture() is None and clock.now < 1530, "only the first does"


def test_nothing_changed_is_none_after_the_wait(group):
    made, _, clock = group((LEFT, [(0, 1), (100, 3)], {}), (RIGHT, [(0, 2)], {}))
    made.capture()
    before = clock.now
    assert made.capture() is None and 10 <= clock.now - before < 13
    before = clock.now
    assert made.capture(timeout_ms=0) is None and clock.now - before < 1
    bundle = made.capture(timeout_ms=500)
    assert values(bundle) == [3, 2] and [part.changed for part in bundle.parts] == [True, False]


def test_a_display_that_stood_still_for_a_minute_is_not_behind(group):
    made, _, clock = group((LEFT, [(0, 1), (60_000, 3)], {}), (RIGHT, [(0, 2)], {}))
    made.capture()
    clock.now = 60_999.0
    bundle = made.capture()
    assert values(bundle) == [3, 2] and bundle.skew_ms == 0
    old = bundle.parts[1]
    assert old.shown_ms == 1000.0 and old.seen_ms >= 61_000


@pytest.mark.parametrize("first", [0, 1])
def test_the_others_get_time_to_show_the_same_update(group, first):
    """One update reaches the two displays 0.3 ms apart, whichever is asked first."""
    later = [(20, 11), (20.3, 12)] if first else [(20.3, 11), (20, 12)]
    made, screens, clock = group((LEFT, [(0, 1), later[0]], {}), (RIGHT, [(0, 2), later[1]], {}))
    made.capture()
    clock.now = 1020.21
    bundle = made.capture()
    assert values(bundle) == [11, 12] and bundle.skew_ms == 0


def test_a_display_that_does_not_follow_costs_a_millisecond(group):
    made, _, clock = group((LEFT, [(0, 1), (20, 3)], {}), (RIGHT, [(0, 2)], {}))
    made.capture()
    clock.now = 1020.2
    assert values(made.capture()) == [3, 2] and 1021 <= clock.now < 1021.1


def test_it_does_not_settle_for_ever(group):
    """Each of the two changes again just when the other has settled."""
    made, _, clock = group((LEFT, [(n * 2.2, n % 200) for n in range(500)], {}),
                           (RIGHT, [(n * 2.2 + 1.1, n % 200) for n in range(500)], {}))
    for _ in range(20):
        before = clock.now
        assert made.capture() is not None
        assert clock.now - before < 9


def test_the_skew_is_the_time_without_a_common_moment(group):
    """The second display cannot be seen any more when the first changes."""
    made, screens, clock = group((LEFT, [(0, 1), (30, 3)], {}), (RIGHT, [(0, 2), (30, 4)], {}))
    made.capture()
    assert made.capture(timeout_ms=10) is None
    seen = clock.now
    screens[1].blind = True
    clock.now = 1031.0
    bundle = made.capture()
    assert values(bundle) == [3, 2], "the old image, and it says so"
    assert seen - 3 < bundle.parts[1].seen_ms <= seen
    assert bundle.skew_ms == pytest.approx(1030 - bundle.parts[1].seen_ms)
    assert f"skew {bundle.skew_ms:.2f} ms" in repr(bundle)


def test_a_sleeping_display_is_missing_and_comes_back(group):
    made, screens, clock = group((LEFT, [(0, 1), (30, 3), (60, 5)], {}), (RIGHT, [(0, 2)], {}))
    made.capture()
    screens[1].suspended_reason = "the display is asleep"
    clock.now = 1031.0
    bundle = made.capture()
    assert values(bundle) == [3] and bundle.missing == {Monitor(1): "the display is asleep"} == made.missing
    assert bundle.area == (0, 0, 16, 6)
    assert (bundle.compose()[:, :8] == 3).all() and (bundle.compose()[:, 8:] == 0).all()
    screens[1].suspended_reason, screens[1].taken = None, 0
    bundle = made.capture()
    assert values(bundle) == [3, 2] and not bundle.missing and not made.missing


def test_a_camera_that_rests_is_left_alone(group):
    made, screens, clock = group((LEFT, [(0, 1), (30, 3)], {}), (RIGHT, [(0, 2)], {}))
    made.capture()
    screens[1]._retry_at = 2.0              # seconds: not before 2000 ms
    asked = len(screens[1].regions)
    clock.now = 1030.5
    assert values(made.capture()) == [3, 2] and clock.now < 1032
    assert len(screens[1].regions) == asked
    clock.now = 2001.0
    made.capture()
    assert len(screens[1].regions) > asked


def test_failure_of_one_and_of_all(group):
    made, screens, clock = group((LEFT, [(0, 1), (30, 3)], {}), (RIGHT, [(0, 2)], {}))
    made.capture()
    screens[1]._capture_permanently_failed, screens[1].last_capture_error = True, "gone for good"
    clock.now = 1031.0
    assert made.capture().missing == {Monitor(1): "gone for good"}
    screens[0]._capture_permanently_failed = True
    with pytest.raises(RapidShotError, match=r"Monitor\(1\): gone for good"):
        made.capture()


def test_a_region_over_two_displays(group):
    made, screens, _ = group((LEFT, [(0, 1)], {}), (RIGHT, [(0, 2)], {}), source=Region(5, 2, 12, 5))
    bundle = made.capture()
    assert made.area == bundle.area == (5, 2, 12, 5)
    assert screens[0].regions[-1] == (5, 2, 8, 5) and screens[1].regions[-1] == (0, 2, 4, 5)
    assert [part.area for part in bundle.parts] == [(5, 2, 8, 5), (8, 2, 12, 5)]
    image = bundle.compose()
    assert image.shape == (3, 7, 3) and (image[:, :3] == 1).all() and (image[:, 3:] == 2).all()
    screens[1].place = (100, 0)             # moved away in the Windows settings
    made.capture()
    assert "no longer" in made.missing[Monitor(1)] and made.area == (5, 2, 12, 5)


def test_a_display_that_changes_size_meanwhile(group):
    made, screens, clock = group((LEFT, [(0, 1)], {}), (RIGHT, [(0, 2)], {}))
    made.capture()
    screens[1].refusal = ValueError("the region is outside")
    assert made.capture() is None
    screens[1].refusal, screens[1].width, screens[1].taken = None, 12, 0
    assert made.capture().area == (0, 0, 20, 6)


@pytest.mark.parametrize("color", ["RGB", "BGR", "RGBA", "BGRA", "GRAY"])
def test_compose_puts_everything_in_its_place(color):
    """Displays of different sizes, left of and above the primary, with a hole."""
    from rapidshot.processor.numpy_processor import NumpyProcessor

    rng, desktop = np.random.default_rng(1), np.zeros((70, 90, 4), np.uint8)
    areas, parts = [(-40, -20, 0, 50), (0, 0, 50, 30)], []
    for left, top, right, bottom in areas:
        pixels = rng.integers(0, 256, (bottom - top, right - left, 4), np.uint8)
        desktop[top + 20:bottom + 20, left + 40:right + 40] = pixels
        parts.append(monitor_group.BundlePart(Monitor(0), (left, top, right, bottom), True, None, 1, 1, pixels))
    want = np.empty(desktop.shape[:2] + (NumpyProcessor(color).output_channels,), np.uint8)
    NumpyProcessor(color).convert_into(desktop, want)
    bundle = FrameBundle(parts, (-40, -20, 50, 50), {}, color)
    assert np.array_equal(bundle.compose(), want)
    out = np.full_like(want, 77)
    assert bundle.compose(out) is out and np.array_equal(out, want)
    for bad in (out[1:], out.astype(np.int16), np.broadcast_to(out, out.shape)):
        with pytest.raises(ValueError, match="writable uint8"):
            bundle.compose(bad)


def test_mirrored_displays_leave_no_garbage():
    """Two images of one place, and nothing elsewhere: the areas add up, and do not cover it."""
    part = monitor_group.BundlePart(Monitor(0), (0, 0, 4, 4), True, None, 1, 1, np.full((4, 4, 4), 9, np.uint8))
    bundle = FrameBundle([part, part], (0, 0, 8, 4), {}, "BGRA")
    out = bundle.compose(np.full((4, 8, 4), 5, np.uint8))
    assert (out[:, :4] == 9).all() and (out[:, 4:] == 0).all()


def test_releases(group):
    made, screens, _ = group((LEFT, [(0, 1)], {}), (RIGHT, [(0, 2)], {}))
    bundle = made.capture()
    with bundle:
        image = bundle.compose()
    assert bundle.released and (image[:, :8] == 1).all()
    for use in (bundle.compose, bundle.__enter__, lambda: bundle.parts[0].pixels):
        with pytest.raises(BufferReleasedError):
            use()
    made.release()
    assert made.released and all(screen.released for screen in screens)
    with pytest.raises(RuntimeError, match="released"):
        made.capture()


def test_too_many_bundles_are_named(group):
    made, screens, _ = group((LEFT, [(0, 1)], {}), max_in_use=3)
    assert screens[0]._view_surfaces.count == 5 and screens[0]._waits_to_retry is False
    screens[0].refusal = PoolExhaustedError("views")
    with pytest.raises(PoolExhaustedError, match="max_in_use=3 bundles"):
        made.capture()


# -- the factory --------------------------------------------------------------

def test_which_displays(monkeypatch):
    factory, *_ = two_displays(monkeypatch, primary="DISPLAY2")
    assert factory._indices_for_group(None) == [0, 1]
    assert factory._indices_for_group(Region(1900, 0, 2000, 50)) == [0, 1]
    assert factory._indices_for_group(Region(2000, 0, 2100, 50)) == [1]
    assert factory._indices_for_group([Monitor(1), Monitor(0)]) == [1, 0]
    assert factory._indices_for_group(Monitor()) == [1]
    with pytest.raises(rapidshot.OutputError):
        factory._indices_for_group(Region(9000, 0, 9100, 50))
    for wrong in ([], [Region(0, 0, 1, 1)], rapidshot.Window(5), [Monitor(), Monitor(1)]):
        with pytest.raises((rapidshot.ConfigurationError, TypeError)):
            factory._indices_for_group(wrong)


def test_a_display_has_one_user(monkeypatch):
    factory, *_ = two_displays(monkeypatch)
    camera = factory.create(source=Monitor(0))
    with pytest.raises(rapidshot.ConfigurationError):
        factory._create_for_group(0, backend="auto", cursor=False)
    same = factory.create(source=Monitor(1), output_color="BGRA", timeout_ms=0, pool_size_frames=1)
    with pytest.raises(rapidshot.ConfigurationError, match="already has a camera"):
        factory._create_for_group(1, backend="auto", cursor=False)
    del same, camera
    mine = factory._create_for_group(1, backend="auto", cursor=True)
    assert mine.kwargs["cursor"] and mine.kwargs["output_color"] == "BGRA"
    with pytest.raises(rapidshot.ConfigurationError, match="belongs to a MonitorGroup"):
        factory.create(source=Monitor(1))


def test_a_failed_group_gives_the_cameras_back(monkeypatch):
    clock, made = Clock(), []

    def create(index, **options):
        if index == 1:
            raise rapidshot.ConfigurationError("no")
        made.append(Screen(clock, 0, *LEFT, []))
        return made[0]

    monkeypatch.setattr(rapidshot, "get_factory", lambda: SimpleNamespace(
        _indices_for_group=lambda source: [0, 1], _create_for_group=create))
    with pytest.raises(rapidshot.ConfigurationError):
        MonitorGroup()
    assert made[0].released


@pytest.mark.parametrize("options", [dict(max_in_use=0), dict(max_in_use=True), dict(output_color="CMYK")])
def test_bad_options_are_refused(options):
    with pytest.raises(ValueError):
        MonitorGroup(**options)


# -- a camera that does not wait ----------------------------------------------

def test_a_rebuild_does_not_hold_up_the_others(pipeline, monkeypatch):  # noqa: F811
    camera, *_ = pipeline(script=["frame", RapidShotReinitError("lost"), "frame"])
    camera._waits_to_retry = False
    now, slept = [100.0], []
    monkeypatch.setattr(capture_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(camera, "_pause", slept.append)
    camera.grab_view().release()
    for _ in range(5):
        assert camera.grab_view() is None
    assert camera._retry_at == 100.0 + camera._reinit_backoff_seconds[0] and camera.generation == 0
    now[0] += camera._reinit_backoff_seconds[0]
    view = camera.grab_view()
    assert view is not None and view.frame_id.generation == 1 and not slept and camera._retry_at is None


# -- on real displays ---------------------------------------------------------

@pytest.fixture
def real():
    try:
        made = MonitorGroup(backend="dxgi")
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"cannot capture here: {error}")
    yield made
    made.release()


def test_live_the_whole_desktop(real, tk_root):
    """A window on each display, or one over two, in the composed picture where it is."""
    import tkinter as tk

    window = tk.Toplevel(tk_root)
    window.overrideredirect(True)
    window.attributes("-topmost", True)
    try:
        real.capture().release()
        left, top, right, bottom = real.area
        rects = [display.rect for display in real._displays]
        places = [(r[0] + 50, r[1] + 60, r[0] + 250, r[1] + 160) for r in rects]
        for a in rects:             # and over every edge that two displays share
            places += [(a[2] - 100, max(a[1], b[1]) + 200, a[2] + 100, max(a[1], b[1]) + 260)
                       for b in rects if b[0] == a[2] and max(a[1], b[1]) + 260 <= min(a[3], b[3])]
        for number, (l, t, r, b) in enumerate(places):
            colour = (200, 30 + number * 20, 90)
            window.config(bg="#%02x%02x%02x" % colour)
            window.geometry(f"{r - l}x{b - t}{l:+d}{t:+d}")
            image, end = None, time.monotonic() + 1.0
            while time.monotonic() < end:
                tk_root.update()
                bundle = real.capture()
                if bundle is not None:
                    with bundle:
                        image = bundle.compose()
                        assert bundle.skew_ms < 1000 and not bundle.missing
                        assert image.shape == (bottom - top, right - left, 3)
            assert image is not None
            shown = image[t - top:b - top, l - left:r - left]
            assert (shown == colour).all(), f"at {l}, {t}: {(shown == colour).mean():.3f}"
    finally:
        window.destroy()
        tk_root.update()


def test_live_times_are_true(real, tk_root):
    """The next image tells when the one before was really replaced."""
    import tkinter as tk

    windows = []
    for display in real._displays:
        window = tk.Toplevel(tk_root)
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        window.geometry(f"200x200{display.rect[0] + 50:+d}{display.rect[1] + 50:+d}")
        windows.append(window)
    seen = []
    try:
        end, n = time.monotonic() + 2, 0
        while time.monotonic() < end:
            n += 1
            for window in windows:
                window.config(bg=f"#{n * 7919 % 0xffffff:06x}")
            tk_root.update()
            bundle = real.capture()
            if bundle is not None:
                with bundle:
                    assert all(part.shown_ms <= part.seen_ms <= monitor_group._now_ms() for part in bundle.parts)
                    if sys.version_info >= (3, 10):
                        assert abs(bundle.parts[0].seen_ms - time.perf_counter() * 1000) < 1000
                    seen.append({part.monitor: part for part in bundle.parts})
        assert len(seen) > 10
        late = [now[m].seen_ms - following[m].shown_ms for now, following in zip(seen, seen[1:])
                for m in now if m in following and following[m].changed]
        assert late and np.median(late) <= 0 and np.percentile(late, 95) < 5, "said to be newest when it was not"
    finally:
        for window in windows:
            window.destroy()
        tk_root.update()
