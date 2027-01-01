"""A desktop that needs no display: the real capture code over replayed frames.

Everything above the D3D11 and DXGI calls is the real thing: ScreenCapture, its
capture thread, the processors, the memory pools, the change histories and
StageSurface's own copy and row handling. What is replaced is the duplicator,
the staging texture, the output and the timers. There are two ways to feed it.

``pipeline`` runs a *script*: each acquire takes the next step ("frame",
"idle", "timeout", or an exception to raise). It suits a test about one call
and what goes wrong in it.

``replay`` plays a :class:`Timeline`: screen updates with times, on a clock the
test controls. Nobody writes down which frame is merged or skipped. As on a
real desktop, that follows from when capture next asks:

* An acquire delivers the newest image, the rectangles of every update since
  the last acquire, and how many updates that was.
* With nothing new, an acquire waits until the next update or its timeout.
* After an access loss the duplicator is dead. The one built in its place
  starts with the whole screen as it is by then, and whatever else happened
  while there was no duplicator is not reported to it.

Time passes only in an acquire, in a sleep, in a periodic timer, or when the
test says so. ``play_to(ms)`` lets a capture thread run to a moment and waits
until it has seen everything up to there, so a test of continuous capture gives
the same result on every run.

A model, not a recording. It does not reproduce a driver's own quirks, GPU
timing, or a frame that mixes two desktop updates. One known difference: a real
new duplicator's first acquire carries no image, and the whole screen follows
2-13 ms later (measured on a still screen, 2026-12-28); here it comes at once.
"""
import ctypes
import threading
import time as real_time
from dataclasses import dataclass

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot.capture as capture_module  # noqa: E402
from rapidshot import frame as frame_module  # noqa: E402
from rapidshot.capture import ScreenCapture  # noqa: E402
from rapidshot.core.stagesurf import StageSurface  # noqa: E402
from rapidshot.util.desktop import DesktopState  # noqa: E402
from rapidshot.util.errors import (  # noqa: E402
    RapidShotConfigError,
    RapidShotDeviceError,
    RapidShotDXGIError,
    RapidShotProtectedContentError,
    RapidShotReinitError,
)

_real_sleep = real_time.sleep
QPC_PER_MS = 10_000             # Windows counts 10 MHz
UNWRITTEN = 0xAD                # what memory holds before anything is copied to it


def wait_until(predicate, timeout=5.0):
    """Poll without time.sleep, which the fixtures replace."""
    deadline = real_time.monotonic() + timeout
    tick = threading.Event()
    while real_time.monotonic() < deadline:
        if predicate():
            return True
        tick.wait(0.002)
    return predicate()


# --------------------------------------------------------------------------
# the parts both feeds share
# --------------------------------------------------------------------------

class FakeOutput:
    def __init__(self, width, height, rotation):
        self.devicename = r"\\.\FAKE1"
        self._native = (width, height)       # the panel's own orientation
        self.rotation_angle = rotation
        self.update_desc_error = None

    @property
    def surface_size(self):
        return self._native

    def screen_origin(self):
        return 0, 0

    @property
    def resolution(self):
        width, height = self._native
        return (height, width) if self.rotation_angle in (90, 270) else (width, height)

    def update_desc(self):
        if self.update_desc_error is not None:
            raise self.update_desc_error


def as_desktop(image, rotation, color="BGRA"):
    """What a correct capture of a panel-orientation BGRA image returns.

    Turned clockwise, which is what DXGI_MODE_ROTATION_ROTATE90 means
    (Microsoft's Desktop Duplication sample; test_cupy_rotation's
    desktop_from_texture builds it pixel by pixel).
    """
    image = np.ascontiguousarray(np.rot90(image, k=-(rotation // 90)))
    return {"RGB": image[..., [2, 1, 0]], "BGRA": image}[color]


class FakeDesktop:
    """The duplicated texture: BGRA, panel orientation."""

    def __init__(self, output, seed=0):
        self.output = output
        self.refresh(seed)

    def refresh(self, seed):
        width, height = self.output.surface_size
        rng = np.random.default_rng(seed)
        self.image = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)

    def as_desktop(self, color="RGB"):
        return as_desktop(self.image, self.output.rotation_angle, color)


class FakeTexture:
    """An acquired desktop surface. Its pixels are gone once it is released."""

    dxgi_format = 87           # B8G8R8A8_UNORM, as an SDR desktop duplicates

    def __init__(self, source):
        self._source = source

    @property
    def image(self):
        assert self._source is not None, "read a desktop surface after ReleaseFrame"
        return self._source.image

    def release(self):
        self._source = None


class FakeContext:
    def __init__(self):
        self.log = []

    def CopySubresourceRegion(self, dst, dst_sub, x, y, z, src, src_sub, box_ref):
        box = box_ref._obj
        left, top, right, bottom = box.left, box.top, box.right, box.bottom
        self.log.append(("copy", (left, top, right, bottom, x, y)))
        image = src.image
        assert not dst.mapped and dst_sub == src_sub == z == 0
        assert 0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]
        assert x + right - left <= dst.width and y + bottom - top <= dst.height
        dst.buffer[y:y + bottom - top, x:x + right - left] = image[top:bottom, left:right]


class FakeDevice:
    def __init__(self):
        self.im_context = FakeContext()


class FakeMappedRect(ctypes.Structure):
    _fields_ = [("Pitch", ctypes.c_int), ("pBits", ctypes.c_void_p)]


class FakeStageSurface:
    """A staging texture whose rows are padded, as a driver's usually are."""

    null_bits = False
    rebuild_error = None
    release_error = None
    dxgi_format = 87
    color = None

    copy_bgra_regions = StageSurface.copy_bgra_regions
    bgra_view = StageSurface.bgra_view

    @staticmethod
    def format_of(texture):
        return getattr(texture, "dxgi_format", 87)

    def ensure(self, output, device, dim, source_format):
        if (self.width, self.height) != tuple(dim) or self.dxgi_format != source_format:
            self.release()
            self.dxgi_format = source_format
            self.rebuild(output, device, dim)

    def __init__(self, output=None, device=None):
        self.log = getattr(device, "im_context", None)
        self.rebuild(output, device)

    def rebuild(self, output, device, dim=None):
        if FakeStageSurface.rebuild_error is not None:
            raise FakeStageSurface.rebuild_error
        self.width, self.height = dim if dim is not None else output.surface_size
        self.pitch = self.width * 4 + 32
        self.storage = np.full((self.height, self.pitch), UNWRITTEN, np.uint8)
        self.buffer = self.storage[:, :self.width * 4].reshape(self.height, self.width, 4)
        self.texture = self
        self.mapped = False

    def release(self):
        if FakeStageSurface.release_error is not None:
            raise FakeStageSurface.release_error
        self.width = self.height = 0

    def map(self):
        if self.log is not None:
            self.log.log.append(("map", None))
        self.mapped = True
        rect = FakeMappedRect()
        rect.Pitch = self.pitch
        rect.pBits = None if FakeStageSurface.null_bits else self.storage.ctypes.data
        return rect

    def unmap(self):
        self.mapped = False

    def _map_raw(self):
        return self.map()

    def _unmap_raw(self):
        self.unmap()


class FakeDuplicator:
    """update_frame() follows `script`, one step per call, repeating the last.

    The position is shared by every duplicator built, so a script reads as the
    camera's history: an access loss followed by frames means the *rebuilt*
    duplicator delivers the frames, rather than replaying the loss.

    Steps: "frame" (new content), "idle" (acquired, nothing new), "timeout"
    (not acquired), or an exception instance to raise.
    """

    script = ["frame"]
    position = 0
    built = []
    construct_errors = []
    desktop = None

    def __init__(self, output=None, device=None, timeout_ms=10):
        if FakeDuplicator.construct_errors:
            raise FakeDuplicator.construct_errors.pop(0)
        self.device = device
        self.timeout_ms = timeout_ms
        self.updated = False
        self._frame_acquired = False
        self.texture = None
        self.dirty_rects = None
        # `[]` -- "this frame carried no move metadata" -- is what a real
        # duplicator reports for an ordinary frame; it reassigns this per
        # acquire. `None` means "could not be read", which forces a full
        # convert, and leaving it here made the fake model a display whose
        # move metadata failed on every single frame.
        self.move_rects = []
        self.rects_coalesced = False
        self.last_present_time = 0
        self.accumulated_frames = 0
        self.instance_id = len(FakeDuplicator.built) + 1
        self.protected_content_detected = False
        self.cursor_visible = False
        self.cursor = None
        self.released = False
        self.calls = 0
        self.frame_serial = 0         # frames with new content, as Duplicator counts them
        self.numbers_frames = True
        FakeDuplicator.built.append(self)

    def update_frame(self):
        script = FakeDuplicator.script
        step = script[min(FakeDuplicator.position, len(script) - 1)]
        FakeDuplicator.position += 1
        self.calls += 1
        self.updated = False
        if isinstance(step, BaseException):
            raise step
        if step == "unhealthy":
            return False
        if step == "timeout":
            return True
        self._frame_acquired = True
        if step == "frame":
            self.updated = True
            self.texture = FakeTexture(FakeDuplicator.desktop)
            if self.numbers_frames:
                self.frame_serial += 1
        return True

    def release_frame(self):
        log = getattr(self.device, "im_context", None)
        if log is not None:
            log.log.append(("release_frame", None))
        self._frame_acquired = False
        if self.texture is not None:
            self.texture.release()
        self.texture = None

    def release(self):
        self.released = True


class FakeTimers:
    def __init__(self):
        self.created = self.cancelled = self.closed = 0
        self.due_s = None
        self.wait_result = 0
        self.cancel_error = None
        self.close_error = None

    def install(self, monkeypatch):
        monkeypatch.setattr(capture_module, "create_high_resolution_timer", self.create)
        monkeypatch.setattr(capture_module, "set_timer", self.set)
        monkeypatch.setattr(capture_module, "wait_for_timer", self.wait)
        monkeypatch.setattr(capture_module, "cancel_timer", self.cancel)
        monkeypatch.setattr(capture_module, "close_timer", self.close)

    def create(self):
        self.created += 1
        return 0xABC

    def set(self, handle, seconds):
        self.due_s = seconds

    def wait(self, handle, timeout):
        _real_sleep(0.001)
        return self.wait_result

    def cancel(self, handle):
        self.cancelled += 1
        if self.cancel_error is not None:
            raise self.cancel_error

    def close(self, handle):
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error


def _install(monkeypatch, duplicator, timers, sleep, wait_or_stop=None, blocked_reason=lambda: None):
    """Put the fakes where capture.py looks, with nothing left from another test."""
    FakeDuplicator.script = ["frame"]
    FakeDuplicator.position = 0
    FakeDuplicator.built = []
    FakeDuplicator.construct_errors = []
    FakeDuplicator.desktop = None
    FakeStageSurface.null_bits = False
    FakeStageSurface.rebuild_error = None
    FakeStageSurface.release_error = None
    monkeypatch.setattr(capture_module, "Duplicator", duplicator)
    monkeypatch.setattr(capture_module, "StageSurface", FakeStageSurface)
    monkeypatch.setattr(capture_module.time, "sleep", sleep)

    def wait(event, seconds):
        sleep(seconds)
        return event is not None and event.is_set()

    # Not raising=True: the tests that show an old capture.py failing need it to load.
    monkeypatch.setattr(capture_module, "_wait_or_stop", wait_or_stop or wait, raising=False)
    # Whether this PC is locked just now is not part of any test.
    monkeypatch.setattr(capture_module, "describe_desktop_access",
                        lambda: DesktopState("Default", "Default", True, blocked_reason()), raising=False)
    timers.install(monkeypatch)


@pytest.fixture
def pipeline(monkeypatch):
    """Returns make(script=..., **kwargs) -> (camera, output, desktop, device)."""
    sleeps, timers, cameras = [], FakeTimers(), []
    _install(monkeypatch, FakeDuplicator, timers, sleeps.append)

    def make(*, width=64, height=48, rotation=0, script=("frame",), **kwargs):
        FakeDuplicator.script = list(script)
        output = FakeOutput(width, height, rotation)
        desktop = FakeDuplicator.desktop = FakeDesktop(output)
        device = FakeDevice()
        kwargs.setdefault("output_color", "RGB")
        cam = ScreenCapture(output=output, device=device, **kwargs)
        cameras.append(cam)
        return cam, output, desktop, device

    make.sleeps = sleeps
    make.timers = timers
    yield make
    for cam in cameras:
        cam.release()


# --------------------------------------------------------------------------
# the timeline
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Present:
    """The compositor put a new image on screen."""

    at: float
    image: np.ndarray
    dirty: tuple
    moves: tuple
    protected: bool
    rotation: int


@dataclass(frozen=True)
class CursorMove:
    """The pointer moved and the image did not change."""

    at: float


@dataclass(frozen=True)
class Loss:
    """An acquire failed: the duplication died, or was refused this once.

    The display may have changed at the same time.
    """

    at: float
    error: Exception
    refusals: int
    size: tuple
    rotation: int
    until: float = 0            # nothing can be duplicated before this
    reason: str = None          # what Windows says is the matter meanwhile
    explained_from: float = 0   # and from when it says so
    unplugged: bool = False


class Timeline:
    """What the screen does and when, in milliseconds from the start.

    Images are BGRA in the panel's own orientation, and so are the rectangles:
    that is how DXGI hands them over. Events are added in time order.
    """

    def __init__(self, width=320, height=312, rotation=0, seed=0):
        self._rng = np.random.default_rng(seed)
        self.rotation = rotation
        self.events = []
        self.image = None
        self._redraw(0, width, height)

    def _add(self, event):
        assert not self.events or event.at >= self.events[-1].at, "events go in time order"
        self.events.append(event)

    def _noise(self, height, width):
        return self._rng.integers(0, 256, (height, width, 4), dtype=np.uint8)

    def _redraw(self, at, width, height):
        self.show(at, self._noise(height, width), [(0, 0, width, height)])

    def show(self, at, image, dirty, *, moves=(), protected=False):
        """Present a whole image, with whatever rectangles the test claims."""
        image = np.array(image, dtype=np.uint8)
        image.setflags(write=False)
        self.image = image
        self._add(Present(at, image, tuple(dirty), tuple(moves), protected, self.rotation))

    def draw(self, at, *rects, protected=False):
        """Present new pixels in the given rectangles, and report exactly those."""
        image = self.image.copy()
        for left, top, right, bottom in rects:
            before = image[top:bottom, left:right].copy()
            image[top:bottom, left:right] = self._noise(bottom - top, right - left)
            image[top, left] = before[0, 0] ^ 1     # never the same image by chance
        self.show(at, image, rects, protected=protected)

    def move_cursor(self, at):
        self._add(CursorMove(at))

    def outage(self, at, until, reason="the display is asleep", *, unexplained_ms=0, unplugged=False,
               size=None, rotation=None):
        """Capture is refused from `at` to `until`, for a reason Windows gives.

        It may give it late: a display going to sleep is refused for about four
        seconds before Windows reports it.
        """
        self.lose(at, size=size, rotation=rotation, until=until, reason=None if unplugged else reason,
                  explained_from=at + unexplained_ms, unplugged=unplugged)

    def lose(self, at, error=None, *, refusals=0, size=None, rotation=None, **outage):
        """Lose the duplication, refusing `refusals` rebuilds before one works.

        A new `size` or `rotation` is a mode change: the screen is redrawn.
        """
        height, width = self.image.shape[:2]
        changed = size is not None or rotation is not None
        width, height = size or (width, height)
        self.rotation = self.rotation if rotation is None else rotation
        self._add(Loss(at, error or RapidShotReinitError("access lost"), refusals, (width, height),
                       self.rotation, **outage))
        if changed:
            self._redraw(at, width, height)

    @property
    def presents(self):
        return [event for event in self.events if isinstance(event, Present)]

    def on_screen(self, ms):
        """The update being shown at a time."""
        return [event for event in self.presents if event.at <= ms][-1]


class ReplayDuplicator(FakeDuplicator):
    """Desktop Duplication's delivery rules over the player's timeline."""

    player = None

    def __init__(self, output=None, device=None, timeout_ms=10):
        ReplayDuplicator.player.refuse_during_an_outage()
        super().__init__(output, device, timeout_ms)
        self.dirty_rects = self.move_rects = None
        self._started = False
        self._lost = None

    def update_frame(self):
        self.calls += 1
        self.updated = self._frame_acquired = False
        if self._lost is not None:
            raise self._lost
        try:
            due, first = ReplayDuplicator.player.acquire(self.timeout_ms, fresh=not self._started)
        except (RapidShotReinitError, RapidShotDeviceError) as error:
            # Dead until rebuilt. Any other error is one refused acquire.
            self._lost = error
            raise
        if not due and first is None:
            return True             # timed out
        self._frame_acquired = True
        presents = [event for event in due if isinstance(event, Present)]
        newest = presents[-1] if presents else first
        if newest is None:
            return True             # only the pointer moved
        height, width = newest.image.shape[:2]
        self._started = self.updated = True
        self.texture = FakeTexture(newest)
        self.frame_serial += 1
        self.protected_content_detected = newest.protected
        self.last_present_time = ReplayDuplicator.player.qpc(newest.at)
        if first is not None:
            # A new duplicator knows nothing of what came before it.
            self.accumulated_frames, self.dirty_rects, self.move_rects = 1, [(0, 0, width, height)], []
        else:
            self.accumulated_frames = len(presents)
            self.dirty_rects = [rect for event in presents for rect in event.dirty]
            self.move_rects = [rect for event in presents for rect in event.moves]
        return True


class ReplayOutput(FakeOutput):
    player = None
    connected = True

    def update_desc(self):
        super().update_desc()
        self.player.settle()

    def reconnect(self):
        outage = self.player.outage()
        self.connected = outage is None or not outage.unplugged
        return self.connected


class Player(FakeTimers):
    """Runs one timeline on a clock that only moves when something waits."""

    def __init__(self):
        super().__init__()
        self._changed = threading.Condition()
        self.now = 0.0
        self.horizon = float("inf")
        self._next = 0              # the first event no acquire has consumed
        self.caught_up = False
        self._numbers = {}
        self.waits = []
        self.paced = False
        self.refused = 0            # duplicators asked for during an outage
        self.timeline = self.output = self.camera = None

    # -- clock -----------------------------------------------------------

    def qpc(self, ms=None):
        """A time on the virtual clock as a QPC value. Zero means "none" to DXGI."""
        return int((1_000 + (self.now if ms is None else ms)) * QPC_PER_MS)

    def skip_to(self, ms):
        """The screen moves on to `ms`, whether or not capture is looking."""
        with self._changed:
            self.now = max(self.now, ms)
            if self.horizon != float("inf"):
                self.horizon = max(self.horizon, self.now)
            self.caught_up = False

    def sleep(self, seconds):
        """time.sleep() in capture code: a rebuild's back-off takes time too."""
        with self._changed:
            self.now += seconds * 1000

    def wait_or_stop(self, event, seconds):
        """A wait that stop() cuts short. On the capture thread it stays within
        the time the test has allowed."""
        if event is None:
            self.sleep(seconds)
            return False
        with self._changed:
            self.waits.append(seconds)
            until = self.now + seconds * 1000
            while not event.is_set():
                if until <= self.horizon:
                    self.now = max(self.now, until)
                    return False
                self.now = max(self.now, self.horizon)
                self._pause()
        return True

    def outage(self):
        """What makes duplication impossible right now, if anything does."""
        return next((event for event in self.timeline.events
                     if isinstance(event, Loss) and event.at <= self.now < event.until), None)

    def blocked_reason(self):
        outage = self.outage()
        return outage.reason if outage and self.now >= outage.explained_from else None

    def refuse_during_an_outage(self):
        if self.outage() is not None:
            self.refused += 1
            error = RapidShotConfigError if self.blocked_reason() else RapidShotProtectedContentError
            raise error("duplication was denied", hresult=-2147024891)

    def wait(self, handle, timeout):
        """The timer that the capture thread waits for its next tick with."""
        with self._changed:
            tick = round(self.now + self.due_s * 1000, 6)
            while not self.camera._stop_capture_event.is_set():
                if tick <= self.horizon:
                    self.now = tick
                    break
                # The next tick is after the moment the test asked for, so the
                # work of every tick up to it is done.
                self.now = max(self.now, self.horizon)
                self._pause()
        return self.wait_result

    def _pause(self):
        """The capture thread has nothing left to do before the horizon."""
        self.caught_up = True
        self._changed.notify_all()
        self._changed.wait(0.001)

    # -- what the duplicator asks ----------------------------------------

    def _take_due(self):
        due = []
        while self._next < len(self.timeline.events):
            event = self.timeline.events[self._next]
            if event.at > self.now:
                break
            self._next += 1
            if isinstance(event, Loss):
                self._apply(event)
                FakeDuplicator.construct_errors = [RapidShotDXGIError("still switching")] * event.refusals
                raise event.error
            due.append(event)
        return due

    def _apply(self, loss):
        self.output._native, self.output.rotation_angle = loss.size, loss.rotation

    def settle(self):
        """Catch up on what happened while there was no duplicator to tell."""
        with self._changed:
            while self._next < len(self.timeline.events) and self.timeline.events[self._next].at <= self.now:
                event = self.timeline.events[self._next]
                if isinstance(event, Loss):
                    self._apply(event)
                self._next += 1

    def acquire(self, timeout_ms, *, fresh):
        """The events since the last acquire, and the current image if `fresh`."""
        with self._changed:
            due = self._take_due()
            if fresh:
                shown = [event for event in self.timeline.events[:self._next] if isinstance(event, Present)]
                return due, shown[-1]
            if not due:
                upcoming = self.timeline.events[self._next].at if self._next < len(self.timeline.events) else None
                if self.now >= self.horizon:
                    if not self.paced:
                        # Whatever the last acquire delivered is queued by now,
                        # or this one would not be here.
                        self._pause()
                    return [], None
                wake = min(self.now + timeout_ms, self.horizon)
                self.now = wake if upcoming is None else max(self.now, min(wake, upcoming))
                due = self._take_due()
            return due, None

    # -- what a test asks ------------------------------------------------

    def start(self, **options):
        """camera.start(), stopped at the first instant until play_to()."""
        self.horizon = self.now
        self.caught_up = False
        options.setdefault("target_fps", 0)
        self.paced = options["target_fps"] > 0
        self.camera.start(**options)

    def play_to(self, ms):
        """Let the capture thread run to `ms`, and wait until it has."""
        with self._changed:
            self.horizon = max(self.horizon, ms)
            self.caught_up = False
            done = self._changed.wait_for(lambda: self.caught_up, timeout=10)
        assert done, (f"capture did not reach {ms} ms: at {self.now} ms, next event {self._next}, "
                      f"alive={self.camera._capture_thread and self.camera._capture_thread.is_alive()}, "
                      f"last error {self.camera.last_capture_error!r}")

    def play_until(self, ms, predicate):
        """Let capture run towards `ms` until something holds it back."""
        with self._changed:
            self.horizon = max(self.horizon, ms)
        assert wait_until(predicate), f"never happened by {self.now} ms"

    def number_of(self, pixels, region=None):
        """Which present, counting from 0, a captured BGRA array shows."""
        known = self._numbers.get(region)
        if known is None:
            known = self._numbers[region] = {}
            for number, event in enumerate(self.timeline.presents):
                image = as_desktop(event.image, event.rotation)
                if region is not None:
                    left, top, right, bottom = region
                    image = image[top:bottom, left:right]
                known[image.shape, image.tobytes()] = number
        number = known.get((pixels.shape, np.asarray(pixels).tobytes()))
        assert number is not None, "captured an image that was never on screen"
        return number


@pytest.fixture
def replay(monkeypatch):
    """Returns play(timeline, **camera_kwargs) -> (camera, player)."""
    player = Player()
    _install(monkeypatch, ReplayDuplicator, player, player.sleep, player.wait_or_stop,
             player.blocked_reason)
    monkeypatch.setattr(ReplayDuplicator, "player", player)
    monkeypatch.setattr(capture_module, "_clock", lambda: player.now / 1000)
    monkeypatch.setattr(frame_module, "_qpc_now", player.qpc)
    monkeypatch.setattr(frame_module, "_qpc_freq", lambda: QPC_PER_MS * 1000)

    def play(timeline, **kwargs):
        assert player.camera is None, "one replay per test: the clock is shared"
        first = timeline.presents[0]
        height, width = first.image.shape[:2]
        player.timeline = timeline
        player.output = ReplayOutput(width, height, first.rotation)
        player.output.player = player
        kwargs.setdefault("output_color", "BGRA")
        player.camera = ScreenCapture(output=player.output, device=FakeDevice(), **kwargs)
        return player.camera, player

    yield play
    if player.camera is not None:
        player.camera.release()
