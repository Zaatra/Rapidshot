"""One running capture, read by several consumers that do not wait for each other.

``start(tiles=True)`` captures each screen update once, as a snapshot of tile
pages that never change. Every reader queues the same snapshots, without copying
pixels, under its own policy, and gets change maps relative to the last frame *it*
finished (:mod:`rapidshot._consumers`).
"""
from __future__ import annotations

import time
from collections import Counter, deque
from threading import Condition, Lock
from typing import Any, Deque, Optional, Tuple
from weakref import WeakSet

from rapidshot._consumers import ChangeReader, ConsumerHistory, RegionView
from rapidshot.changes import (
    Rectangle, TiledFrame, _LeaseSlots, _page_sizes, _shared_bytes, _TiledHistory,
)

__all__ = ["TileReader"]

#: How long a reader waits for a frame, as for every stream.
WAIT_S = 1.0

#: At most this many whole images are kept for reuse on a busy screen, whatever
#: the readers could hold (32 MiB each at 4K).
MAX_SPARE_IMAGES = 8


def _clock() -> Tuple[int, float]:
    """Now, and how many milliseconds a count of that clock is."""
    from rapidshot import frame
    return frame._qpc_now(), 1000.0 / frame._qpc_freq()


class _Captured:
    """A snapshot in a reader's queue, or in the hands of its consumer."""

    __slots__ = ("snapshot", "view", "pixels_qpc", "confirmed_qpc", "expired", "handed_out")

    def __init__(self, snapshot, view: Optional[RegionView], pixels_qpc: int, confirmed_qpc: int):
        self.snapshot = snapshot
        self.view = view
        self.pixels_qpc = pixels_qpc
        #: When capture last saw the screen showing it.
        self.confirmed_qpc = confirmed_qpc
        self.expired = False        # and counted as that
        self.handed_out = False     # and counted as consumed


class _TileStream:
    """The capture side: publishes to the readers and knows when to wait for one.

    ``counters`` is the camera's own dictionary of what capture did, which each
    reader's statistics include.
    """

    def __init__(self, counters: dict, *, leases: int, handed_out: _LeaseSlots, size: Tuple[int, int],
                 budget: Optional[int] = None, **main_reader):
        # Its own history, not grab_tiles()'s: that one's next map must stay
        # relative to the last frame grab_tiles() returned.
        self.history = _TiledHistory()
        self.counters = counters
        self.leases = leases
        self.handed_out = handed_out    # the camera's list of frames consumers have
        #: The most bytes to keep, or None. See :meth:`_over_budget`.
        self.budget = budget
        self._image_bytes = size[0] * size[1] * 4
        self.closed = False
        #: Why the screen cannot be captured as tiles just now, or None.
        self.refused: Optional[str] = None
        self.lock = Lock()
        self._published = ConsumerHistory()
        self._origin = 0, 0     # of the captured image on the screen
        self._newest: Optional[_Captured] = None    # what the screen still shows
        # Weak: a reader that was dropped without close() must not hold capture
        # back or keep frames.
        self._readers: "WeakSet[TileReader]" = WeakSet()
        self._holders = 0
        #: The one behind the camera's own get_latest_tiles().
        self.main = self.add_reader(**main_reader)

    # -- readers -----------------------------------------------------------

    def add_reader(self, **options) -> "TileReader":
        reader = TileReader(self, self._published.reader(), **options)
        with self.lock:
            if self.closed:
                raise RuntimeError("The stream has stopped.")
            needed = self._least_bytes(len(self._readers) + 1)
            if self.budget is not None and needed > self.budget:
                raise ValueError(
                    f"max_memory_mb={self.budget / 1e6:g} is too little for {len(self._readers) + 1} reader(s) of "
                    f"this screen: what they may hold at once takes up to {needed / 1e6:.0f} MB. Allow more, "
                    f"capture a smaller region, or lower pool_size_frames ({self.leases}).")
            self._readers.add(reader)
            newest = self._newest
            if newest is not None:
                # Windows sends nothing while the screen is still, so a late
                # reader would otherwise wait for the next change to see it.
                reader._put(newest.snapshot, self._origin, newest.pixels_qpc, newest.confirmed_qpc)
        return reader

    def _least_bytes(self, readers: int) -> int:
        """What frames in use can take, which no budget can get back: the image
        captured last and the next one, and for each reader the frame its changes
        are relative to, one that waits, and those its consumer holds."""
        return self._image_bytes * (2 + readers * (2 + self.leases))

    def remove(self, reader: "TileReader") -> None:
        with self.lock:
            self._readers.discard(reader)
            reader._shut()

    # -- the capture thread --------------------------------------------------

    def prepare(self) -> None:
        """Keep memory for as many frames as the readers may give back at once."""
        with self.lock:
            # What waits, and the frame a reader's changes are relative to.
            holders = min(MAX_SPARE_IMAGES - 1, sum(reader._queue.maxlen + 1 for reader in self._readers))
        if holders != self._holders:
            self._holders = holders
            self.history.expect_holders(holders)

    def publish(self, frame: TiledFrame, region: Rectangle):
        """Make a frame the newest. ``region`` is the part of the screen it shows."""
        self._origin = region[:2]
        self._image_bytes = frame.changes.size[0] * frame.changes.size[1] * 4
        return self._published.publish(frame)

    def deliver(self, snapshot, pixels_qpc: int, captured_qpc: int) -> None:
        """Queue a snapshot for every reader."""
        with self.lock:
            if self.closed:
                return
            self._newest = _Captured(snapshot, None, pixels_qpc, captured_qpc)
            for reader in self._readers:
                reader._put(snapshot, self._origin, pixels_qpc, captured_qpc)

    def confirm(self) -> None:
        """A poll found the screen unchanged: the newest frame is still current."""
        now, _ = _clock()
        with self.lock:
            if self._newest is not None:
                self._newest.confirmed_qpc = now
            for reader in self._readers:
                reader._still(now)

    def held_back(self) -> bool:
        """Whether a ``"block"`` reader has no room for another frame, or there
        is no memory for one."""
        now, _ = _clock()
        with self.lock:
            return any(reader._holds_back(now) for reader in self._readers) or self._over_budget()

    def _over_budget(self) -> bool:
        """Make room for one more image within the budget. True if only a
        ``"block"`` reader's frames are left to go, so capture has to wait for it.

        First the images kept for reuse go, then the oldest frames that wait for
        a ``"drop_oldest"`` reader, whoever has most first. Never one that would
        free nothing, because another reader has it too.
        """
        budget, spares, image = self.budget, self.history._spares, self._image_bytes
        if budget is None:
            return False
        # A whole image and at most as much in single tiles for each, which
        # settles it most of the time.
        if (2 * len(self._images()) + 1) * image + self.history.spare_bytes <= budget:
            return False

        fixed: dict = {}
        for pages in self._images(droppable=False):
            fixed.update(_page_sizes(pages))
        older = {reader: deque({page: size for page, size in _page_sizes(one.snapshot.pages).items()
                                if page not in fixed} for one in reader._droppable())
                 for reader in self._readers}
        sizes = {page: size for frames in older.values() for own in frames for page, size in own.items()}
        uses = Counter(page for frames in older.values() for own in frames for page in own)
        kept = sum(fixed.values()) + sum(sizes.values())
        while kept + self.history.spare_bytes + (0 if spares else image) > budget:
            if len(spares) > 1:
                spares.popleft()
                continue
            worth = [reader for reader, frames in older.items() if any(frames)]
            if not worth:
                return any(reader._policy == "block" and reader._waiting() > 1 for reader in self._readers)
            longest = max(worth, key=lambda reader: len(older[reader]))
            longest._lose(longest._queue.popleft(), "consumer_drops")
            for page in older[longest].popleft():
                uses[page] -= 1
                if not uses[page]:
                    kept -= sizes[page]     # A whole image is a spare from here on
        return False

    def images(self) -> list:
        """The pages of every image that is kept for this stream."""
        with self.lock:
            return self._images()

    def _images(self, droppable: bool = True) -> list:
        images = [pages for reader in self._readers for pages in reader._images(droppable)]
        images += self.history.images() + self.handed_out.pages_in_hand()
        return list({id(pages): pages for pages in images}.values())

    def interrupt(self, *, only_latest: bool) -> int:
        """Capture lost the screen. Withdraw what is no longer on it. The ordered
        policies keep theirs until capture is rebuilt: those frames did happen.

        Returns how many the camera's own reader lost, which is whom the
        camera's statistics are about."""
        dropped = 0
        with self.lock:
            self._newest = None
            for reader in self._readers:
                if only_latest and reader._policy != "latest":
                    continue
                lost = reader._withdraw()
                if reader is self.main:
                    dropped = lost
        return dropped

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._newest = None
            for reader in list(self._readers):
                reader._shut()
            self._readers.clear()
            self._published = ConsumerHistory()
            self.history = _TiledHistory()


class TileReader:
    """One consumer of a ``start(tiles=True)`` stream, from
    :meth:`ScreenCapture.add_reader <rapidshot.ScreenCapture.add_reader>`.

    It has its own region, queue, policy, rate and freshness limits and
    statistics, and its change maps are relative to the last frame it finished.
    Other readers do not affect it, except that a ``"block"`` reader whose queue
    is full holds capture back for all. Use one reader from one thread at a time.

    A reader ends with :meth:`close`, with its ``with`` block, or with the
    stream's ``stop()``.
    """

    def __init__(self, stream: _TileStream, changes: ChangeReader, *, policy: str, max_age_ms: Optional[float],
                 limit: int, region: Optional[Rectangle] = None, max_rate: Optional[float] = None):
        self._stream = stream
        self._changes = changes
        self._policy = policy
        self._max_age_ms = max_age_ms
        self._region = region
        self._max_rate = max_rate
        self._interval = 0.0 if max_rate is None else 1000.0 / max_rate / _clock()[1]
        self._leases = _LeaseSlots(stream.leases)
        # Everything below is read and written under the stream's lock.
        self._arrived = Condition(stream.lock)
        self._queue: Deque[_Captured] = deque(maxlen=limit)
        self._next: Optional[_Captured] = None      # for the queue, once max_rate and its length allow
        self._showing: Optional[_Captured] = None   # the newest one, if the region still shows it
        self._unfinished: Optional[_Captured] = None    # handed out, and may be offered again
        self._queue_at = 0.0    # max_rate: no frame joins an ordered queue before this
        self._hand_out_at = 0.0     # and none is handed out, with "latest", or again
        self._looked_at = 0     # when the queue was last searched
        self._view: Optional[RegionView] = None
        self._view_of: Any = None       # the epoch and origin that is for
        self._outside: Optional[str] = None     # why the region cannot be shown
        self._closed = False
        self._counters = dict.fromkeys(("frames_consumed", "stale_frames_replaced", "consumer_drops",
                                        "frames_expired", "frames_skipped", "frames_unchanged"), 0)
        self._age_sum_ms, self._age_count, self._age_last_ms = 0.0, 0, None

    # -- the capture side, under the stream's lock -----------------------------

    def _put(self, snapshot, origin, pixels_qpc: int, captured_qpc: int) -> None:
        view = self._view_on(snapshot, origin)
        if self._outside is not None:
            self._showing = None
            self._counters["frames_unchanged"] += 1
            self._arrived.notify_all()
            return
        if view is not None and self._showing is not None and not view.changed_in(snapshot):
            # Only for what it still shows: after an interruption the change may
            # have been in a frame that was withdrawn.
            self._counters["frames_unchanged"] += 1
            self._still(captured_qpc)
            return

        self._move_up(captured_qpc)     # An earlier one may have been due
        captured = self._showing = _Captured(snapshot, view, pixels_qpc, captured_qpc)
        if self._policy == "latest":
            if self._queue:
                self._lose(self._queue.pop(), "frames_skipped" if captured_qpc <= self._hand_out_at
                           else "stale_frames_replaced")
            self._queue.append(captured)
            self._arrived.notify_all()
            return
        if self._next is not None:
            self._lose(self._next, "frames_skipped")
        self._next = captured
        self._move_up(captured_qpc)
        self._arrived.notify_all()

    def _move_up(self, now: int) -> None:
        """Let the frame that waited for its turn into an ordered queue."""
        full = len(self._queue) == self._queue.maxlen
        if self._next is None or now < self._queue_at or (full and self._policy == "block"):
            return
        if full:
            self._lose(self._queue.popleft(), "consumer_drops")
        self._queue.append(self._next)
        self._next = None
        self._queue_at = self._after(self._queue_at, now)
        self._arrived.notify_all()

    def _after(self, allowed: float, now: int) -> float:
        """When max_rate allows the next one, after one that was allowed at
        ``allowed`` and happened now. Being a little late does not add up."""
        if not self._interval:
            return 0.0      # Always: `now` is read before the lock is taken, so it can lag behind
        return (allowed if now - allowed < self._interval / 2 else now) + self._interval

    def _still(self, now: int) -> None:
        """Capture saw the screen, and this region had not changed."""
        self._move_up(now)
        showing = self._showing
        if showing is not None:
            showing.confirmed_qpc = now
            if showing.expired:
                self._arrived.notify_all()

    def _holds_back(self, now: int) -> bool:
        return self._policy == "block" and len(self._queue) == self._queue.maxlen and now >= self._queue_at

    def _lose(self, captured: _Captured, counter: str) -> None:
        if not (captured.expired or captured.handed_out):
            self._counters[counter] += 1

    def _withdraw(self) -> int:
        """Forget what waits, and say how many frames that was."""
        lost = self._waiting()
        self._queue.clear()
        self._next = self._unfinished = self._showing = None
        return lost

    def _shut(self) -> None:
        self._closed = True
        self._withdraw()
        # The frame the changes are relative to can be a whole image.
        self._changes = None
        self._arrived.notify_all()

    def _view_on(self, snapshot, origin) -> Optional[RegionView]:
        """How this reader's region lies in the captured image."""
        if self._region is None:
            return None
        if self._view_of != (snapshot.epoch, origin):
            self._view_of = snapshot.epoch, origin
            (x, y), (width, height) = origin, snapshot.changes.size
            left, top, right, bottom = self._region
            region = left - x, top - y, right - x, bottom - y
            if region[0] >= 0 and region[1] >= 0 and region[2] <= width and region[3] <= height:
                self._view, self._outside = RegionView((width, height), region), None
            else:
                self._view = None
                self._outside = (f"The reader's region {self._region} is not on the captured screen, which is now "
                                 f"{(x, y, x + width, y + height)}. It continues when it is again.")
        return self._view

    # -- the consumer ----------------------------------------------------------

    @property
    def closed(self) -> bool:
        """True once this reader or its stream has ended. It delivers no more."""
        return self._closed

    @property
    def region(self) -> Optional[Rectangle]:
        """The part of the screen it reads, or None for all that is captured."""
        return self._region

    def _waiting(self) -> int:
        return len(self._queue) + (self._next is not None)

    def _droppable(self) -> list:
        """The waiting frames that ``"drop_oldest"`` can do without: all but the newest."""
        if self._policy != "drop_oldest":
            return []
        return list(self._queue)[:self._waiting() - 1]

    def _images(self, droppable: bool = True) -> list:
        """The pages of every frame it keeps, under the stream's lock."""
        waiting = list(self._queue)
        if not droppable:
            waiting = waiting[len(self._droppable()):]
        captured = [*waiting, self._next, self._unfinished]
        snapshots = [one.snapshot for one in captured if one is not None]
        if self._changes is not None:
            snapshots += self._changes.held()
        return [snapshot.pages for snapshot in snapshots] + self._leases.pages_in_hand()

    def memory_stats(self) -> dict:
        """What this reader keeps in memory, in bytes.

        - ``retained_bytes``: every frame it holds: waiting, in the consumer's
          hands, or the one its changes are relative to.
        - ``exclusive_bytes``: the part nobody else on this stream holds, so what
          closing it would free.
        - ``frames_waiting`` and ``frames_in_hand``.

        Readers share pixels, so the first does not add up over readers.
        :meth:`ScreenCapture.memory_stats <rapidshot.ScreenCapture.memory_stats>`
        has the total.
        """
        stream = self._stream
        with stream.lock:
            own = self._images()
            others = [pages for reader in stream._readers if reader is not self for pages in reader._images()]
            others += stream.history.images()
            waiting = self._waiting()
        return {
            "retained_bytes": _shared_bytes(own),
            "exclusive_bytes": _shared_bytes(own + others) - _shared_bytes(others),
            "frames_waiting": waiting,
            "frames_in_hand": len(self._leases.pages_in_hand()),
        }

    def close(self) -> None:
        """Stop reading. Frames already taken stay valid until released."""
        self._stream.remove(self)

    def __enter__(self) -> "TileReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def get_latest_tiles(self, *, tight_rectangles: bool = False) -> Optional[TiledFrame]:
        """The newest frame, with exactly the tiles that changed since the last
        frame this reader finished. As
        :meth:`ScreenCapture.get_latest_tiles <rapidshot.ScreenCapture.get_latest_tiles>`,
        which is the same call on the stream's built-in reader.

        Returns None if no frame arrived within a second, and at once when the
        reader is closed. With a region, a frame arrives only when the region
        changed.
        """
        return self._take(True, tight_rectangles)

    def get_next_tiles(self, *, tight_rectangles: bool = False) -> Optional[TiledFrame]:
        """The oldest waiting frame: frames in the order they were captured.
        Otherwise as :meth:`get_latest_tiles`."""
        return self._take(False, tight_rectangles)

    @property
    def stream_stats(self) -> dict:
        """As :attr:`ScreenCapture.stream_stats <rapidshot.ScreenCapture.stream_stats>`.

        What was captured is the same for every reader. What was consumed,
        replaced, dropped or expired, and how old the pixels were, is this
        reader's. Two more say what it did not have to handle:
        ``frames_unchanged`` had no change in its region, and ``frames_skipped``
        were left out by ``max_rate``. Readable after it is closed.
        """
        captured: Any = {key: value for key, value in dict(self._stream.counters).items() if not key.startswith("_")}
        with self._stream.lock:
            captured.update(self._counters)
            captured["age_ms_last"] = self._age_last_ms
            captured["age_ms_mean"] = self._age_sum_ms / self._age_count if self._age_count else None
        captured["policy"] = self._policy
        captured["max_age_ms"] = self._max_age_ms
        captured["max_rate"] = self._max_rate
        return captured

    def _take(self, newest: bool, tight_rectangles: bool) -> Optional[TiledFrame]:
        deadline = time.monotonic() + WAIT_S
        release_slot = self._leases.take()
        frame = None
        try:
            while True:
                changes = self._changes
                captured = None if changes is None else self._wait(newest, deadline)
                if captured is None:
                    refused = self._stream.refused or self._outside
                    if refused is not None and not self._closed:
                        raise ValueError(refused)
                    return None

                def finished(_, captured=captured):
                    with self._stream.lock:
                        if self._unfinished is captured:
                            self._unfinished = None

                taken = changes.take(captured.snapshot, view=captured.view, tight_rectangles=tight_rectangles,
                                     release_token=release_slot, on_finish=finished)
                if captured.view is not None and taken.changes.reason == "identical":
                    # Something changed beside the region, or in it and back.
                    changes.give_up()
                    self._handed_out(captured, unchanged=True)
                    continue
                self._handed_out(captured)
                frame = self._stream.handed_out.note(self._leases.note(taken))
                return frame
        finally:
            if frame is None:
                release_slot()

    def _wait(self, newest: bool, deadline: float) -> Optional[_Captured]:
        """The next frame to hand out, or None if there was none in time."""
        with self._stream.lock:
            while not self._closed:
                captured = self._pick(newest)
                if captured is not None:
                    return captured
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._arrived.wait(min(remaining, self._until_allowed()))
        return None

    def _until_allowed(self) -> float:
        """Seconds until max_rate lets something through that waits only for it."""
        now, ms = _clock()
        allowed = [self._queue_at] if self._next is not None else []
        if self._unfinished is not None or (self._queue and self._policy == "latest"):
            allowed.append(self._hand_out_at)
        # One that was allowed when the queue was searched waits for something
        # else, which will wake this up.
        return min([max(0.0005, (at - now) * ms / 1000) for at in allowed if at > self._looked_at] + [WAIT_S])

    def _pick(self, newest: bool) -> Optional[_Captured]:
        """The newest or the oldest frame on offer that is fresh enough.

        One that was handed out and not finished is still on offer: nothing new
        may come to replace it while the screen is still.
        """
        now, ms = _clock()
        self._looked_at = now
        self._move_up(now)
        queue = self._queue
        while queue or self._unfinished is not None:
            captured = self._unfinished
            waiting = queue[-1 if newest else 0] if queue else None
            again = captured is not None and (
                waiting is None or (waiting.snapshot.step < captured.snapshot.step) == newest)
            if not again:
                captured = waiting
            if now < self._hand_out_at and (captured.handed_out or self._policy == "latest"):
                return None

            if self._max_age_ms is not None and (now - captured.confirmed_qpc) * ms > self._max_age_ms:
                if not captured.expired:
                    captured.expired = True
                    self._counters["frames_expired"] += 1
                if newest and not again:
                    # Everything behind the newest is older still.
                    while queue[0] is not captured:
                        self._lose(queue.popleft(), "frames_expired")
                if captured is self._showing:
                    # Still the newest there is. If capture sees the screen
                    # unchanged later, that is all it would say.
                    return None
                if again:
                    self._unfinished = None
                else:
                    queue.remove(captured)
                continue

            if captured.expired:        # Confirmed since
                captured.expired = False
                self._counters["frames_expired"] -= 1
            if not again:
                queue.remove(captured)
                failed, self._unfinished = self._unfinished, captured
                if failed is not None and failed.snapshot.step > captured.snapshot.step:
                    # Reading on in older frames does not cover it. It waits its turn.
                    queue.insert(sum(other.snapshot.step < failed.snapshot.step for other in queue), failed)
                self._move_up(now)
            return captured
        return None

    def _handed_out(self, captured: _Captured, unchanged: bool = False) -> None:
        now, ms = _clock()
        with self._stream.lock:
            if unchanged:
                self._lose(captured, "frames_unchanged")
                if self._unfinished is captured:
                    self._unfinished = None
                return
            self._hand_out_at = self._after(self._hand_out_at, now)
            if not captured.handed_out:
                captured.handed_out = True
                self._counters["frames_consumed"] += 1
                self._age_last_ms = max(0.0, (now - captured.pixels_qpc) * ms)
                self._age_sum_ms += self._age_last_ms
                self._age_count += 1

    def __repr__(self) -> str:
        region = "" if self._region is None else f" region={self._region}"
        rate = "" if self._max_rate is None else f" max_rate={self._max_rate:g}"
        return f"<TileReader policy={self._policy!r}{region}{rate}{' closed' if self._closed else ''}>"
