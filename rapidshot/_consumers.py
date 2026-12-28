"""Prototype: several consumers of one capture, each with its own change map.

**Private, and not used by the camera yet** (ROADMAP § 7.7, 2.10). Nothing here
is public API.

One capture publishes its tile snapshots. Each reader takes the newest and gets
the tiles that differ from the last frame *it finished with*, however many it
skipped and whatever the other readers do. A frame counts as finished only when
the reader says so: if handling it failed, the next map still covers it.

Why it is cheap
---------------
Each published map is exact: a tile it lists differs from the frame before, and
every other tile is the same. So for each tile it is enough to remember its last
two changes:

- not changed since the reader's frame: the same, nothing to do;
- changed once since then: different, nothing to compare;
- changed twice or more: it may have changed back, so its pixels are compared.

That is two numbers a tile, however far behind a reader is, and no log to bound.
"""
from __future__ import annotations

from threading import Lock
from typing import Dict, NamedTuple, Optional, Tuple

import numpy as np

from rapidshot.changes import (
    SAMPLE_OFFSET, SAMPLE_STEP, ChangeSet, TiledFrame, _page_array, _pixel_words, _rectangles, _sample_changes,
)
from rapidshot.identity import FrameId

#: From this many undecided tiles, two whole frames are compared a row of tiles
#: at a time instead of tile by tile.
WHOLE_FRAME_TILES = 24


class _Snapshot(NamedTuple):
    pages: tuple
    changes: ChangeSet
    epoch: int              # frames of different epochs cannot be compared
    step: int               # counts published frames
    updates: int            # screen updates up to here


def _same_tile(before, after, rect) -> bool:
    """Whether two pages hold the same pixels, without copying either."""
    if isinstance(before, bytes) and isinstance(after, bytes):
        return before == after
    before, after = _pixel_words(_page_array(before, rect)), _pixel_words(_page_array(after, rect))
    # Most tiles that changed twice are different, and a few rows show it.
    rows = slice(SAMPLE_OFFSET, None, SAMPLE_STEP)
    if (before[rows] != after[rows]).any():
        return False
    return not (before != after).any()


def _whole_frame(pages):
    """The one image all pages belong to, or None."""
    first = pages[0]
    return None if isinstance(first, bytes) or any(page is not first for page in pages) else first


def _changed_back_in_frame(old, new, indices, rectangles) -> set:
    """:func:`_changed_back` for two whole frames, a row of tiles at a time.

    Twice as fast as one tile at a time when all of them have to be read.
    """
    old, new = _pixel_words(old), _pixel_words(new)
    proven, _ = _sample_changes(old, new)
    rows: Dict[int, list] = {}
    for index in indices:
        if not proven[index]:
            rows.setdefault(rectangles[index][1], []).append(index)
    same = set()
    for top, tiles in rows.items():
        left, bottom, right = rectangles[tiles[0]][0], rectangles[tiles[0]][3], rectangles[tiles[-1]][2]
        differs = (old[top:bottom, left:right] != new[top:bottom, left:right]).any(axis=0).tobytes()
        for index in tiles:
            if differs.find(1, rectangles[index][0] - left, rectangles[index][2] - left) < 0:
                same.add(index)
    return same


def _changed_back(before, after, indices, rectangles) -> set:
    """Those of ``indices`` whose pixels are the same in both snapshots."""
    if len(indices) >= WHOLE_FRAME_TILES:
        old, new = _whole_frame(before), _whole_frame(after)
        if old is not None and new is not None:
            return _changed_back_in_frame(old, new, indices, rectangles)
    return {index for index in indices if _same_tile(before[index], after[index], rectangles[index])}


class ConsumerHistory:
    """The newest tile snapshot, and when each tile last changed.

    One thread publishes. Any number of readers, each used by one thread, take.
    """

    def __init__(self):
        self._lock = Lock()
        self._latest: Optional[_Snapshot] = None
        self._rectangles: Tuple = ()
        self._last = self._before = np.zeros(0, np.int64)
        # Readers at the same frame get the same answer, worked out once.
        self._known: Dict[int, ChangeSet] = {}

    def publish(self, frame: TiledFrame) -> None:
        """Make a tiled frame the newest. It can be released afterwards."""
        pages, changes = frame._live_pages(), frame.changes
        if changes.frame_id is None:
            raise ValueError("A published frame needs an id")
        with self._lock:
            latest = self._latest
            step = 1 if latest is None else latest.step + 1
            updates = changes.accumulated_frames + (0 if latest is None else latest.updates)
            # `since`, not the sequence: another call on the camera may take an
            # image, which leaves a gap in the numbers but none in the changes.
            # And a map relative to a frame that was never published says
            # nothing about the one that was.
            if latest is not None and changes.since is not None and changes.since == latest.changes.frame_id:
                epoch = latest.epoch
                changed = list(changes.indices)
                self._before[changed] = self._last[changed]
                self._last[changed] = step
            else:
                epoch = step
                self._rectangles = _rectangles(*changes.size)
                self._last = np.full(len(self._rectangles), step, np.int64)
                self._before = self._last.copy()
            self._latest = _Snapshot(pages, changes, epoch, step, updates)
            self._known.clear()

    def reader(self) -> "ChangeReader":
        return ChangeReader(self)

    def _read(self, base: Optional[_Snapshot]):
        """The newest snapshot, and its changes relative to ``base``."""
        with self._lock:
            latest = self._latest
            if latest is None or (base is not None and base.step == latest.step):
                return None, None
            rectangles = self._rectangles
            if base is None or base.epoch != latest.epoch:
                reason = "initial" if base is None else "reset"
                return latest, self._describe(latest, None, tuple(range(len(rectangles))), rectangles, reason)
            if base.step == latest.step - 1:
                return latest, latest.changes
            known = self._known.get(base.step)
            if known is not None:
                return latest, known
            changed = np.flatnonzero(self._last > base.step)
            unsure = changed[self._before[changed] > base.step].tolist()
            changed = changed.tolist()

        # Snapshots never change, so the pixels are compared without the lock.
        if unsure:
            same = _changed_back(base.pages, latest.pages, unsure, rectangles)
            if same:
                changed = [index for index in changed if index not in same]
        changes = self._describe(latest, base, tuple(changed), rectangles, "changed" if changed else "identical")
        with self._lock:
            if self._latest is latest:
                self._known[base.step] = changes
        return latest, changes

    @staticmethod
    def _describe(latest, base, indices, rectangles, reason) -> ChangeSet:
        newest = latest.changes
        return ChangeSet(
            indices=indices,
            rectangles=tuple([rectangles[index] for index in indices]),
            size=newest.size,
            reason=reason,
            present_time_qpc=newest.present_time_qpc,
            accumulated_frames=newest.accumulated_frames if base is None else latest.updates - base.updates,
            fallback_reason="baseline" if base is None else None,
            frame_id=newest.frame_id,
            since=None if base is None else base.changes.frame_id,
        )


class ChangeReader:
    """One consumer's place in a :class:`ConsumerHistory`.

    Holds at most two snapshots: the last one finished, and the one handed out.
    """

    def __init__(self, history: ConsumerHistory):
        self._history = history
        self._base: Optional[_Snapshot] = None
        self._taken: Optional[_Snapshot] = None

    @property
    def last_finished(self) -> Optional[FrameId]:
        return None if self._base is None else self._base.changes.frame_id

    def take(self) -> Optional[TiledFrame]:
        """The newest frame and what changed since the last finished one.

        None when that is the newest. Without :meth:`finish`, the next call
        reports against the same frame again.
        """
        latest, changes = self._history._read(self._base)
        if latest is None:
            return None
        self._taken = latest
        return TiledFrame(latest.pages, changes)

    def finish(self, frame: TiledFrame) -> None:
        """This frame was handled: the next changes are relative to it."""
        taken = self._taken
        if taken is None or taken.changes.frame_id != frame.frame_id:
            raise ValueError("Only the frame taken last can be finished, and only once")
        self._base, self._taken = taken, None
