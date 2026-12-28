"""One running capture, read by several consumers that do not wait for each other.

``start(tiles=True)`` captures each screen update once, as a snapshot of tile
pages that never change. Every reader queues the same snapshots, without copying
pixels, under its own policy, and gets change maps relative to the last frame *it*
finished (:mod:`rapidshot._consumers`).
"""
from __future__ import annotations

import time
from collections import deque
from threading import Condition, Lock
from typing import Any, Deque, Optional
from weakref import WeakSet

from rapidshot._consumers import ChangeReader, ConsumerHistory
from rapidshot.changes import TiledFrame, _LeaseSlots, _TiledHistory

__all__ = ["TileReader"]

#: How long a reader waits for a frame, as for every stream.
WAIT_S = 1.0

#: At most this many whole images are kept for reuse on a busy screen, whatever
#: the readers could hold (32 MiB each at 4K).
MAX_SPARE_IMAGES = 8


def _qpc_now() -> int:
    from rapidshot import frame
    return frame._qpc_now()


class _Captured:
    """A snapshot and its times. All readers share one, so a poll that finds the
    screen unchanged renews it for all of them."""

    __slots__ = ("snapshot", "pixels_qpc", "confirmed_qpc")

    def __init__(self, snapshot, pixels_qpc: int, confirmed_qpc: int):
        self.snapshot = snapshot
        self.pixels_qpc = pixels_qpc
        self.confirmed_qpc = confirmed_qpc


class _TileStream:
    """The capture side: publishes to the readers and knows when to wait for one.

    ``counters`` is the camera's own dictionary of what capture did, which each
    reader's statistics include.
    """

    def __init__(self, counters: dict, *, leases: int, **main_reader):
        # Its own history, not grab_tiles()'s: that one's next map must stay
        # relative to the last frame grab_tiles() returned.
        self.history = _TiledHistory()
        self.counters = counters
        self.leases = leases
        self.closed = False
        #: Why the screen cannot be captured as tiles just now, or None.
        self.refused: Optional[str] = None
        self.lock = Lock()
        self._published = ConsumerHistory()
        self._newest: Optional[_Captured] = None    # what the screen still shows
        # Weak: a reader that was dropped without close() must not hold capture
        # back or keep frames.
        self._readers: "WeakSet[TileReader]" = WeakSet()
        self._holders = 0
        #: The one behind the camera's own get_latest_tiles().
        self.main = self.add_reader(**main_reader)

    # -- readers -----------------------------------------------------------

    def add_reader(self, *, policy: str, max_age_ms: Optional[float], limit: int) -> "TileReader":
        reader = TileReader(self, self._published.reader(), policy, max_age_ms, limit)
        with self.lock:
            if self.closed:
                raise RuntimeError("The stream has stopped.")
            self._readers.add(reader)
            if self._newest is not None:
                # Windows sends nothing while the screen is still, so a late
                # reader would otherwise wait for the next change to see it.
                reader._queue.append(self._newest)
        return reader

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

    def publish(self, frame: TiledFrame):
        return self._published.publish(frame)

    def deliver(self, snapshot, pixels_qpc: int, captured_qpc: int) -> None:
        """Queue a snapshot for every reader."""
        captured = _Captured(snapshot, pixels_qpc, captured_qpc)
        with self.lock:
            if self.closed:
                return
            self._newest = captured
            for reader in self._readers:
                reader._put(captured)

    def confirm(self, now_qpc: int) -> None:
        """A poll found the screen unchanged: the newest frame is still current."""
        with self.lock:
            if self._newest is not None:
                self._newest.confirmed_qpc = now_qpc

    def held_back(self) -> bool:
        """Whether a ``"block"`` reader has no room for another frame."""
        with self.lock:
            return any(reader._policy == "block" and len(reader._queue) == reader._queue.maxlen
                       for reader in self._readers)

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
                if reader is self.main:
                    dropped = len(reader._queue)
                reader._queue.clear()
                reader._unfinished = None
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

    It has its own queue, policy, freshness limit and statistics, and its change
    maps are relative to the last frame it finished. Other readers do not affect
    it, except that a ``"block"`` reader whose queue is full holds capture back
    for all. Use one reader from one thread at a time.

    A reader ends with :meth:`close`, with its ``with`` block, or with the
    stream's ``stop()``.
    """

    def __init__(self, stream: _TileStream, changes: ChangeReader, policy: str,
                 max_age_ms: Optional[float], limit: int):
        self._stream = stream
        self._changes = changes
        self._policy = policy
        self._max_age_ms = max_age_ms
        self._leases = _LeaseSlots(stream.leases)
        # Everything below is read and written under the stream's lock.
        self._arrived = Condition(stream.lock)
        self._queue: Deque[_Captured] = deque(maxlen=limit)
        self._unfinished: Optional[_Captured] = None    # handed out, and may be offered again
        self._closed = False
        self._counters = dict.fromkeys(
            ("frames_consumed", "stale_frames_replaced", "consumer_drops", "frames_expired"), 0)
        self._age_sum_ms, self._age_count, self._age_last_ms = 0.0, 0, None

    # -- the capture side, under the stream's lock -----------------------------

    def _put(self, captured: _Captured) -> None:
        if len(self._queue) == self._queue.maxlen:
            self._counters["stale_frames_replaced" if self._policy == "latest" else "consumer_drops"] += 1
        self._queue.append(captured)
        self._arrived.notify_all()

    def _shut(self) -> None:
        self._closed = True
        self._queue.clear()
        self._unfinished = None
        # The frame the changes are relative to can be a whole image.
        self._changes = None
        self._arrived.notify_all()

    # -- the consumer ----------------------------------------------------------

    @property
    def closed(self) -> bool:
        """True once this reader or its stream has ended. It delivers no more."""
        return self._closed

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
        reader is closed.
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
        reader's. Readable after it is closed.
        """
        captured: Any = {key: value for key, value in dict(self._stream.counters).items() if not key.startswith("_")}
        with self._stream.lock:
            captured.update(self._counters)
            captured["age_ms_last"] = self._age_last_ms
            captured["age_ms_mean"] = self._age_sum_ms / self._age_count if self._age_count else None
        captured["policy"] = self._policy
        captured["max_age_ms"] = self._max_age_ms
        return captured

    def _take(self, newest: bool, tight_rectangles: bool) -> Optional[TiledFrame]:
        release_slot = self._leases.take()
        frame = None
        try:
            changes = self._changes
            captured = None if changes is None else self._wait(newest)
            if captured is None:
                if self._stream.refused is not None and not self._closed:
                    raise ValueError(self._stream.refused)
                return None

            def finished(snapshot):
                with self._stream.lock:
                    if self._unfinished is captured:
                        self._unfinished = None

            frame = changes.take(captured.snapshot, tight_rectangles=tight_rectangles,
                                 release_token=release_slot, on_finish=finished)
            return frame
        finally:
            if frame is None:
                release_slot()

    def _wait(self, newest: bool) -> Optional[_Captured]:
        """The next frame to hand out. Waits up to a second in all, including any
        time spent on frames older than ``max_age_ms``."""
        deadline = time.monotonic() + WAIT_S
        with self._stream.lock:
            while not self._closed:
                captured = self._pick(newest)
                if captured is not None:
                    return captured
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._arrived.wait(remaining)
        return None

    def _pick(self, newest: bool) -> Optional[_Captured]:
        """The newest or the oldest frame on offer that is fresh enough.

        One that was handed out and not finished is still on offer: nothing new
        may come to replace it while the screen is still.
        """
        queue = self._queue
        while queue or self._unfinished is not None:
            captured = self._unfinished
            waiting = queue[-1 if newest else 0] if queue else None
            again = captured is not None and (
                waiting is None or (waiting.snapshot.step < captured.snapshot.step) == newest)
            if not again:
                captured = queue.pop() if newest else queue.popleft()

            from rapidshot.frame import _qpc_freq
            now, ms = _qpc_now(), 1000.0 / _qpc_freq()
            if self._max_age_ms is not None and (now - captured.confirmed_qpc) * ms > self._max_age_ms:
                self._counters["frames_expired"] += 1
                if again:
                    self._unfinished = None
                elif newest:
                    # Everything behind the newest is older still.
                    self._counters["frames_expired"] += len(queue)
                    queue.clear()
                continue

            if not again:
                failed, self._unfinished = self._unfinished, captured
                if failed is not None and failed.snapshot.step > captured.snapshot.step:
                    # Reading on in older frames does not cover it. It waits its turn.
                    queue.insert(sum(other.snapshot.step < failed.snapshot.step for other in queue), failed)
                self._counters["frames_consumed"] += 1
                self._age_last_ms = max(0.0, (now - captured.pixels_qpc) * ms)
                self._age_sum_ms += self._age_last_ms
                self._age_count += 1
            return captured
        return None

    def __repr__(self) -> str:
        return f"<TileReader policy={self._policy!r}{' closed' if self._closed else ''}>"
