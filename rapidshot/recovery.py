"""What a camera says about the times it could not see the screen.

Capture is interrupted when the duplication is lost: a mode change, a locked
display going to sleep, a monitor unplugged. Most rebuilds succeed at once. When
Windows says why capture is impossible for now, the camera *suspends*: it waits,
cheaply and for as long as it takes, and carries on by itself. Either way the
screen went unseen for a while, and a :class:`CaptureGap` says for how long.
"""
from __future__ import annotations

import collections
import logging
from dataclasses import dataclass
from threading import RLock
from typing import Optional

__all__ = ["CaptureGap"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaptureGap:
    """One stretch of time a camera could not capture.

    Attributes:
        state: ``"suspended"`` when capture has begun to wait (the gap is still
            open), ``"recovered"`` once it is running again, ``"failed"`` if it
            has given up.
        reason: Why, in words.
        started_qpc: When the camera noticed, in QPC ticks. A camera that is
            polled notices at the next call.
        ended_qpc: When it was over, or None while it is still open.
        duration_ms: Milliseconds from one to the other, or None while open.
        suspended: Whether the camera waited for the desktop to come back,
            rather than rebuilding at once.
        frames_dropped: Queued frames that had not been read and were thrown
            away because of the gap.
        generation: ``camera.generation`` when this was reported. Frames taken
            after a recovery carry the new one.
    """

    state: str
    reason: str
    started_qpc: int
    ended_qpc: Optional[int]
    duration_ms: Optional[float]
    suspended: bool
    frames_dropped: int
    generation: int


class DuplicationLock:
    """A re-entrant lock that makes calls left in ``pending`` once it is free.

    A camera learns of a gap while it holds this lock. A user's callback run
    there could wait for a thread that is itself waiting for the camera, so it
    runs after the outermost release instead. Holds no reference to the camera,
    which must still be freed as soon as its last user lets go.
    """

    def __init__(self):
        self._lock = RLock()
        self._depth = 0
        self.pending: collections.deque = collections.deque()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        acquired = self._lock.acquire(blocking, timeout)
        if acquired:
            self._depth += 1
        return acquired

    def release(self) -> None:
        self._depth -= 1
        outermost = not self._depth
        self._lock.release()
        if outermost and self.pending:
            self._make_pending_calls()

    def __enter__(self):
        self._lock.acquire()
        self._depth += 1
        return self

    def __exit__(self, *exc_info):
        self.release()

    def _make_pending_calls(self) -> None:
        while True:
            try:
                callback, argument = self.pending.popleft()
            except IndexError:
                return
            try:
                callback(argument)
            except Exception:
                logger.exception("on_capture_gap raised; capture carries on")
