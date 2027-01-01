"""Several displays at once, or a part of the desktop that lies on several.

Every display is captured separately, and Windows does not put a new picture on all of
them at the same moment. So this is not synchronisation, and a bundle says how well its
images fit together.

What that means is not obvious, because a display is only delivered when it changes. The
image of one that has been still for a minute is a minute old, and still exactly what it
shows. So each image has two times: since when it was shown, and until when it is known to
have been the newest. Where those spans overlap there was a moment with all of the images
on the screen, and the skew is 0. Otherwise it is the gap between them.

Two images can be on the screen together and yet belong to different updates: on the PC
this was measured on, one update reached two displays 0.25 ms apart. When one display
changes, the others therefore get ``SETTLE_MS`` to follow.
"""
import time
from threading import RLock
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from rapidshot.frame_view import _ViewSurfaces
from rapidshot.identity import FrameId
from rapidshot.memory_pool import BufferReleasedError, PoolExhaustedError
from rapidshot.sources import Monitor, Region
from rapidshot.util.failure import reported_here
from rapidshot.util.errors import CaptureFailedError, StateError

Rect = Tuple[int, int, int, int]

#: How long the other displays have to show the same update.
SETTLE_MS = 1.0
#: The longest all of that may take, where the displays change without a pause.
LONGEST_SETTLE_MS = 5.0
#: How long the first capture waits for a display that has delivered nothing yet.
FIRST_IMAGE_MS = 500.0


def _now_ms() -> float:
    from rapidshot.frame import _qpc_freq, _qpc_now

    return _qpc_now() * 1000 / _qpc_freq()


def _overlap(a: Rect, b: Rect) -> Optional[Rect]:
    left, top, right, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (left, top, right, bottom) if left < right and top < bottom else None


class BundlePart:
    """What one display shows, in a :class:`FrameBundle`."""

    __slots__ = ("monitor", "area", "changed", "frame_id", "shown_ms", "seen_ms", "_pixels")

    def __init__(self, monitor, area, changed, frame_id, shown_ms, seen_ms, pixels):
        #: The :class:`~rapidshot.Monitor`, always with its number.
        self.monitor: Monitor = monitor
        #: Where the image is on the desktop: left, top, right, bottom.
        self.area: Rect = area
        #: Whether the image is another one than in the bundle before.
        self.changed: bool = changed
        #: The :class:`~rapidshot.FrameId` of the image.
        self.frame_id: Optional[FrameId] = frame_id
        #: When Windows showed it, in ms on the clock of ``time.perf_counter()``. (In Python
        #: 3.9 that one starts with the program, and this one with Windows.)
        self.shown_ms: float = shown_ms
        #: Until when it is known to have been the display's newest, on the same clock.
        self.seen_ms: float = seen_ms
        self._pixels: Optional[np.ndarray] = pixels

    @property
    def pixels(self) -> np.ndarray:
        """``(height, width, 4)`` BGRA, read-only, as :attr:`FrameView.pixels
        <rapidshot.FrameView.pixels>`."""
        if self._pixels is None:
            raise BufferReleasedError("This bundle has been released. Copy the pixels you need before that.")
        return self._pixels

    def __repr__(self) -> str:
        return f"<BundlePart {self.monitor} at {self.area}{' changed' if self.changed else ''}>"


class FrameBundle:
    """The images of several displays. From :meth:`MonitorGroup.capture`.

    ``release()`` it, or use ``with``, as for a :class:`~rapidshot.FrameView`.
    """

    __slots__ = ("parts", "area", "missing", "skew_ms", "_color", "_released")

    def __init__(self, parts, area, missing, color):
        #: A :class:`BundlePart` for each display there is an image of.
        self.parts: Tuple[BundlePart, ...] = tuple(parts)
        #: What part of the desktop this is: left, top, right, bottom.
        self.area: Rect = area
        #: The displays there is no image of, and why: ``{Monitor(1): "the display is asleep"}``.
        self.missing: Dict[Monitor, str] = dict(missing)
        #: 0 if there was a moment when all of these images were on the screen. Otherwise, by how
        #: many ms the first was gone before the last appeared. Known to within the time Windows
        #: takes to deliver an image: usually 0.1 to 0.5 ms, rarely several.
        self.skew_ms: float = max(0.0, max(part.shown_ms for part in self.parts)
                                  - min(part.seen_ms for part in self.parts))
        self._color = color
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def compose(self, out: Optional[np.ndarray] = None) -> np.ndarray:
        """
        One picture of :attr:`area`, in the group's ``output_color``.

        Its pixel ``[y, x]`` is the desktop's ``(area[0] + x, area[1] + y)``. Where there is no
        display, or none that could be captured, it is 0. The array is yours, and stays valid.

        Args:
            out: An array to write to instead of a new one, of this shape. Faster.
        """
        from rapidshot.processor.numpy_processor import NumpyProcessor

        if self._released:
            raise BufferReleasedError("This bundle has been released.")
        processor = NumpyProcessor(self._color)
        left, top, right, bottom = self.area
        shape = bottom - top, right - left, processor.output_channels
        if out is None:
            out = np.empty(shape, np.uint8)
        elif out.shape != shape or out.dtype != np.uint8 or not out.flags.writeable:
            raise ValueError(f"out must be a writable uint8 array of shape {shape}, got {out.dtype} {out.shape}")
        areas = [part.area for part in self.parts]
        covered = sum((a[2] - a[0]) * (a[3] - a[1]) for a in areas)
        if covered != shape[0] * shape[1] or any(_overlap(a, b) for n, a in enumerate(areas) for b in areas[:n]):
            out[:] = 0
        for part in self.parts:
            x, y, end_x, end_y = part.area
            processor.convert_into(part.pixels, out[y - top:end_y - top, x - left:end_x - left])
        return out

    def release(self) -> None:
        """Give the memory back. Releasing twice has no effect."""
        self._released = True
        for part in self.parts:
            part._pixels = None

    def __enter__(self) -> "FrameBundle":
        if self._released:
            raise BufferReleasedError("This bundle has been released.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()

    def __repr__(self) -> str:
        left, top, right, bottom = self.area
        missing = f", {len(self.missing)} missing" if self.missing else ""
        return f"<FrameBundle {right - left}x{bottom - top}, {len(self.parts)} displays{missing}, skew {self.skew_ms:.2f} ms>"


class _Display:
    """One display of a group, its camera and its newest image."""

    def __init__(self, monitor: Monitor, camera):
        self.monitor, self.camera = monitor, camera
        self.reason = "it has not delivered an image yet"
        self.pixels: Optional[np.ndarray] = None
        self.area: Optional[Rect] = None
        self.frame_id: Optional[FrameId] = None
        self.shown = self.seen = 0.0
        self.changed = False

    @property
    def rect(self) -> Rect:
        left, top = self.camera._output.screen_origin()
        return left, top, left + self.camera.width, top + self.camera.height

    @property
    def failed(self) -> bool:
        return self.camera._capture_permanently_failed

    @property
    def resting(self) -> bool:
        """There is no sense in asking now."""
        retry_at = self.camera._retry_at
        return self.failed or (retry_at is not None and time.monotonic() < retry_at)

    def _lose(self, reason: str) -> None:
        self.pixels, self.reason, self.changed = None, reason, False

    def ask(self, area: Optional[Rect]) -> None:
        """Take a new image, or learn that the last is still the newest."""
        camera = self.camera
        if self.failed:
            self._lose(camera.last_capture_error)
        if self.resting:
            return
        whole = self.rect
        here = whole if area is None else _overlap(area, whole)
        if here is None:
            self._lose("it is no longer in the captured part of the desktop")
            return
        asked = _now_ms()       # Before the call: what came since is not known to be absent
        try:
            with reported_here():
                view = camera.grab_view((here[0] - whole[0], here[1] - whole[1], here[2] - whole[0],
                                         here[3] - whole[1]))
        except ValueError:
            return              # The display changed its size just now; `rect` knows next time
        if view is not None:
            self.pixels, self.area, self.frame_id, self.changed = view.pixels, here, view.frame_id, True
            self.shown = _ms_of(view.frame_id) or asked
            self.seen = max(asked, self.shown)
        elif camera._last_grab_unchanged:
            self.seen = max(asked, self.seen)
        elif self.failed:       # just now
            self._lose(camera.last_capture_error)
        elif camera.suspended_reason is not None:
            self._lose(camera.suspended_reason)

    def part(self) -> BundlePart:
        part = BundlePart(self.monitor, self.area, self.changed, self.frame_id, self.shown, self.seen, self.pixels)
        self.changed = False
        return part


def _ms_of(frame_id: Optional[FrameId]) -> float:
    from rapidshot.frame import _qpc_freq

    return 0.0 if frame_id is None else frame_id.timestamp_qpc * 1000 / _qpc_freq()


class MonitorGroup:
    """
    Several displays as one. ::

        with rapidshot.MonitorGroup() as group:             # every display
            bundle = group.capture()                        # None when nothing has changed
            if bundle is not None:
                with bundle:
                    picture = bundle.compose()              # all of them in one NumPy array
                    print(bundle.skew_ms, bundle.missing)

    A display that is asleep or unplugged does not hold up the others: it is in
    :attr:`FrameBundle.missing` until it is back.

    For NumPy. For tensors or video, use :func:`rapidshot.create` for each display.

    Args:
        source: What to capture: a :class:`~rapidshot.Region` of the desktop, which may lie on
            several displays; a list of :class:`~rapidshot.Monitor`; or ``None`` for every display.
        output_color: What :meth:`FrameBundle.compose` makes: RGB, RGBA, BGR, BGRA or GRAY.
        backend: As for :func:`rapidshot.create`.
        cursor: Draw the mouse pointer into the images.
        timeout_ms: How long :meth:`capture` waits for a change.
        max_in_use: How many bundles you may hold at once.

    Raises:
        ConfigurationError: a display already has a camera with this backend. Windows allows a
            program one Desktop Duplication for each.
    """

    def __init__(self, source: Union[None, Region, Sequence[Monitor]] = None, *, output_color: str = "RGB",
                 backend: str = "auto", cursor: bool = False, timeout_ms: int = 10, max_in_use: int = 2):
        import rapidshot
        from rapidshot.processor.base import validate_color_mode

        self._color = validate_color_mode(output_color)
        if not isinstance(max_in_use, int) or isinstance(max_in_use, bool) or max_in_use < 1:
            raise ValueError(f"max_in_use must be a positive int, got {max_in_use!r}")
        self.timeout_ms = timeout_ms
        self._max_in_use = max_in_use
        self._region: Optional[Rect] = None
        self._lock = RLock()
        self._released = False
        self._opened = _now_ms()
        self._displays: List[_Display] = []
        factory = rapidshot.get_factory()
        if isinstance(source, Region):
            self._region = (source.left, source.top, source.right, source.bottom)
        try:
            for index in factory._indices_for_group(source):
                camera = factory._create_for_group(index, backend=backend, cursor=cursor)
                camera._waits_to_retry = False
                # One for each bundle the caller has, one of the newest image, one for the next.
                camera._view_surfaces = _ViewSurfaces(max_in_use + 2)
                self._displays.append(_Display(Monitor(index), camera))
        except BaseException:
            self.release()
            raise

    @property
    def monitors(self) -> Tuple[Monitor, ...]:
        """The displays in this group."""
        return tuple(display.monitor for display in self._displays)

    @property
    def area(self) -> Rect:
        """What :meth:`capture` covers, in desktop coordinates: left, top, right, bottom. Without a
        region it is the smallest rectangle around the displays, and changes with them."""
        if self._region is not None:
            return self._region
        rects = [display.rect for display in self._displays]
        return (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))

    @property
    def missing(self) -> Dict[Monitor, str]:
        """The displays there is no image of, and why."""
        return {display.monitor: display.reason for display in self._displays if display.pixels is None}

    @property
    def released(self) -> bool:
        return self._released

    def capture(self, timeout_ms: Optional[int] = None) -> Optional[FrameBundle]:
        """
        The newest image of every display, once any of them has changed.

        The first call waits up to half a second for an image of each.

        Args:
            timeout_ms: How long to wait for a change, instead of the group's ``timeout_ms``.

        Returns:
            A :class:`FrameBundle` to release, or ``None`` if nothing has changed.

        Raises:
            PoolExhaustedError: more than ``max_in_use`` bundles are in use.
            RapidShotError: no display of the group can be captured any more.
        """
        with self._lock:
            if self._released or any(display.camera.released for display in self._displays):
                raise StateError("capture() called on a released MonitorGroup")
            start = _now_ms()
            deadline = start + (self.timeout_ms if timeout_ms is None else timeout_ms)
            while True:
                self._ask(self._displays)
                self._settle()
                have = [display for display in self._displays if display.pixels is not None]
                if all(display.failed for display in self._displays):
                    raise CaptureFailedError("no display of the group can be captured: " + "; ".join(
                        f"{monitor}: {why}" for monitor, why in self.missing.items()))
                now = _now_ms()
                starting = now < self._opened + FIRST_IMAGE_MS and any(
                    display.pixels is None and display.camera.suspended_reason is None and not display.failed
                    for display in self._displays)
                if not starting and any(display.changed for display in have):
                    self._opened = float("-inf")
                    return FrameBundle([display.part() for display in have], self.area, self.missing, self._color)
                if not starting and now >= deadline:
                    return None
                time.sleep(0.001)

    def _ask(self, displays: Sequence[_Display]) -> None:
        for display in displays:
            try:
                display.ask(self._region)
            except PoolExhaustedError:
                raise PoolExhaustedError(
                    f"More than max_in_use={self._max_in_use} bundles are in use. Release them, and copy() "
                    "what you keep of their pixels.") from None

    def _settle(self) -> None:
        """After a change, give the other displays the time to follow."""
        give_up = None
        while True:
            have = [display for display in self._displays if display.pixels is not None]
            if len(have) < 2 or not any(display.changed for display in have):
                return
            newest = max(display.shown for display in have)
            # Not asked since the newest image came, or still on the update before that one.
            late = [display for display in have if not display.resting
                    and (display.seen < newest
                         or display.shown < newest - SETTLE_MS and display.seen < newest + SETTLE_MS)]
            now = _now_ms()
            give_up = now + LONGEST_SETTLE_MS if give_up is None else give_up
            if not late or now >= give_up:
                return
            self._ask(late)

    def release(self) -> None:
        """Release the cameras. Bundles in use stay valid."""
        with self._lock:
            self._released = True
            for display in self._displays:
                display.pixels = None
                display.camera.release()

    def __enter__(self) -> "MonitorGroup":
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()

    def __repr__(self) -> str:
        return f"<MonitorGroup {', '.join(map(str, self.monitors))}{' released' if self._released else ''}>"
