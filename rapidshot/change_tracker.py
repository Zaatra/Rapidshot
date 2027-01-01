"""One change history for each part of a program that grabs on demand.

``camera.grab_tiles()`` and ``camera.grab_with_changes()`` each compare with the
last image that same method returned, for whoever called it. Two callers of one
method therefore take changes away from each other, and using both methods keeps
two private images. A :class:`ChangeTracker` is one caller: both of its methods
compare with the last image *it* returned, in either form.

All trackers of a camera share one private image. An update that Windows
delivered to one of them is there for the others too, without another capture,
and nobody else's calls move what a tracker's map is relative to. The comparing
is :mod:`rapidshot._consumers`, as for the readers of a stream.
"""
from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, List, Optional
from weakref import WeakSet

import numpy as np

from rapidshot._consumers import ConsumerHistory, RegionView, _Snapshot
from rapidshot.changes import (
    ChangedFrame, ChangeSet, Rectangle, TiledFrame, _copy_out, _LeaseSlots, _RegionPages, _TiledHistory,
)
from rapidshot.memory_pool import PoolExhaustedError
from rapidshot.tile_stream import MAX_SPARE_IMAGES, _not_on_screen, _view_of
from rapidshot.util.errors import StateError

if TYPE_CHECKING:
    from rapidshot.capture import ScreenCapture


class _TrackedScreen:
    """The image all trackers of a camera share.

    The trackers hold it and the camera only refers to it, so its memory goes
    with the last tracker. Used under the camera's duplication lock, except for
    :meth:`images`.
    """

    def __init__(self):
        self.history = _TiledHistory()
        self.published = ConsumerHistory()
        self._lock = Lock()
        self._trackers: "WeakSet[ChangeTracker]" = WeakSet()

    def add(self, tracker: "ChangeTracker") -> None:
        with self._lock:
            self._trackers.add(tracker)

    def discard(self, tracker: "ChangeTracker") -> None:
        with self._lock:
            self._trackers.discard(tracker)

    def trackers(self) -> List["ChangeTracker"]:
        with self._lock:
            return list(self._trackers)

    def images(self) -> list:
        """The pages of every image kept: the newest, and those the trackers compare with."""
        kept = [self.published.latest, *[tracker._last for tracker in self.trackers()]]
        return self.history.images() + [snapshot.pages for snapshot in kept if snapshot is not None]

    def capture(self, camera: "ScreenCapture") -> bool:
        """Look for a new image. Whether the newest one here is what the screen shows."""
        self.history.expect_holders(min(MAX_SPARE_IMAGES, len(self.trackers())) - 1)
        frame = camera._grab_tiled_locked(self.history, lease=False)
        if frame is not None:
            self.published.publish(frame, camera.region[:2])
            return True
        return camera._last_grab_unchanged and self._is_current(camera)

    def _is_current(self, camera) -> bool:
        """Whether no other call on the camera took an update since the newest image."""
        history, duplicator = self.history, camera._duplicator
        if history._identity is None or history._serial is None or self.published.latest is None:
            return False
        source, region = history._identity[:2]
        return (source is not None and source[:2] == (duplicator.instance_id, camera._generation)
                and history._serial == duplicator.frame_serial and region == camera.region)


class ChangeTracker:
    """One consumer of a camera's images, from
    :meth:`ScreenCapture.track_changes <rapidshot.ScreenCapture.track_changes>`.

    Every change map is relative to the last image this tracker returned, by
    either method. What other trackers and other calls on the camera do in
    between does not matter. Use one tracker from one thread at a time.

    Close it when done, or use it in a ``with`` block. The last one frees the
    image they share.
    """

    def __init__(self, camera: "ScreenCapture", screen: _TrackedScreen, region: Optional[Rectangle], leases: int):
        self._camera = camera
        self._screen: Optional[_TrackedScreen] = screen
        self._region = region
        self._leases = _LeaseSlots(leases)
        self._last: Optional[_Snapshot] = None      # the image returned last
        self._restarted = False     # duplication, to get the image of a still screen
        self._view: Optional[RegionView] = None
        self._view_for: object = None       # the origin and size that is for
        screen.add(self)

    @property
    def region(self) -> Optional[Rectangle]:
        """The part of the screen it reads, or None for all that is captured."""
        return self._region

    @property
    def closed(self) -> bool:
        return self._screen is None

    def close(self) -> None:
        """Stop tracking. Frames already returned stay valid until released."""
        with self._camera._dup_lock():
            self._end()

    def _end(self) -> None:
        screen, self._screen, self._last = self._screen, None, None
        if screen is not None:
            screen.discard(self)

    def __enter__(self) -> "ChangeTracker":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def grab_tiles(self, *, tight_rectangles: bool = False) -> Optional[TiledFrame]:
        """The screen as tiles, and exactly those that changed since the last
        image this tracker returned.

        None if there is no image it has not returned yet. Otherwise as
        :meth:`ScreenCapture.grab_tiles <rapidshot.ScreenCapture.grab_tiles>`.

        Raises:
            PoolExhaustedError: If ``pool_size_frames`` tiled frames of this
                tracker are not released yet. No change is lost by that.
        """
        with self._camera._dup_lock():
            snapshot = self._next("grab_tiles()", self._require_a_lease)
            if snapshot is None:
                return self._camera._no_image("grab_tiles()")
            pages, changes = self._compare(snapshot, tight_rectangles)
            frame = TiledFrame(pages, changes, release_token=self._leases.take(), snapshot=snapshot)
            self._camera._tile_lease_slots.note(self._leases.note(frame))
            self._last = snapshot
            return frame

    def grab_with_changes(self, *, tight_rectangles: bool = False) -> Optional[ChangedFrame]:
        """The same image and change map, with all its pixels in one writable array.

        None if there is no image it has not returned yet. Otherwise as
        :meth:`ScreenCapture.grab_with_changes <rapidshot.ScreenCapture.grab_with_changes>`.

        Raises:
            PoolExhaustedError: If every buffer of the camera's pool is in use.
                No change is lost by that.
        """
        with self._camera._dup_lock():
            snapshot = self._next("grab_with_changes()", self._require_a_buffer)
            if snapshot is None:
                return self._camera._no_image("grab_with_changes()")
            pages, changes = self._compare(snapshot, tight_rectangles)
            width, height = changes.size
            pool = self._pool_for(width, height)
            buffer = pool.checkout() if pool is not None else np.empty((height, width, 4), np.uint8)
            try:
                image = buffer if pool is None else buffer.array
                if isinstance(pages, _RegionPages):
                    pages.copy((0, 0, width, height), image)
                else:
                    _copy_out(pages, (width, height), (0, 0, width, height), image)
            except BaseException:
                if pool is not None:
                    buffer.release()
                raise
            # Only now: had anything failed, the next map would still cover this image.
            self._last = snapshot
            return ChangedFrame(buffer, changes)

    # -- under the camera's duplication lock -----------------------------------

    def _next(self, call: str, require_room) -> Optional[_Snapshot]:
        """An image this tracker has not returned yet, or None."""
        screen, camera = self._screen, self._camera
        camera._require_exact_capture(f"The tracker's {call}")
        if screen is None:
            raise StateError(f"The tracker's {call} called after close()")
        require_room()
        current = screen.capture(camera)
        if (not current and self._last is None and not self._restarted and camera._last_grab_unchanged
                and camera._duplicator.frame_serial):
            # Another call had the last update. Without this, a tracker on a
            # still screen would see nothing until something changes.
            self._restarted = True
            camera._show_the_still_screen()
            current = screen.capture(camera)
        newest = screen.published.latest
        return newest if current and newest is not self._last else None

    def _compare(self, snapshot: _Snapshot, tight_rectangles: bool):
        """The pages to show and what differs from the last image returned."""
        view = None
        if self._region is not None:
            shown = snapshot.origin, snapshot.changes.size
            if self._view_for != shown:
                self._view_for, self._view = shown, _view_of(self._region, snapshot)
            view = self._view
            if view is None:
                raise ValueError(_not_on_screen(self._region, snapshot))
        changes: ChangeSet = self._screen.published.changes(self._last, snapshot, tight_rectangles, view)
        return snapshot.pages if view is None else view.pages(snapshot), changes

    def _require_a_lease(self) -> None:
        if not self._leases.has_available():
            raise PoolExhaustedError("No tile snapshot slots available. Release a tiled frame.")

    def _require_a_buffer(self) -> None:
        left, top, right, bottom = self._region or self._camera.region
        pool = self._pool_for(right - left, bottom - top)
        if pool is not None and not pool.has_available():
            raise PoolExhaustedError("No buffers available in the pool. Release a frame.")

    def _pool_for(self, width: int, height: int):
        """The camera's pool, if its buffers have this size and callers may hold them."""
        pool = self._camera.memory_pool
        fits = self._camera._pool_output and pool is not None and tuple(pool.buffer_shape) == (height, width, 4)
        return pool if fits else None
