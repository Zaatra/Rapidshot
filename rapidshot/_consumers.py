"""Change maps relative to the last frame a consumer finished with.

**Private.** ``start(tiles=True)`` has one reader, behind ``get_latest_tiles()``
and ``get_next_tiles()``. Several readers of one capture work here but have no
public API yet (ROADMAP § 7.5, 2.10).

One capture publishes its tile snapshots. A reader takes one and gets the tiles
that differ from the last frame *it finished with*, however many it skipped and
whatever the other readers do. A frame counts as finished only when the reader
says so: if handling it failed, the next map still covers it.

Why it is cheap
---------------
Each published map is exact: a tile it lists differs from the frame before, and
every other tile is the same. So for each tile it is enough to remember its last
two changes:

- not changed since the reader's frame: the same, nothing to do;
- changed once since then: different, nothing to compare;
- changed twice or more: it may have changed back, so its pixels are compared.

That is two numbers a tile, however far behind a reader is, and no log to bound.
Each snapshot has its own, so any two can be compared, the older one second too:
the tiles that differ are the same either way round.
"""
from __future__ import annotations

from threading import Lock
from typing import Dict, NamedTuple, Optional, Tuple

import numpy as np

from rapidshot.changes import (
    SAMPLE_OFFSET, SAMPLE_STEP, ChangeSet, TiledFrame, _bounds, _page_array, _pixel_words, _rectangles,
    _sample_changes,
)
from rapidshot.identity import FrameId

#: From this many undecided tiles, two whole frames are compared a row of tiles
#: at a time instead of tile by tile.
WHOLE_FRAME_TILES = 24


class _Snapshot(NamedTuple):
    pages: tuple
    changes: ChangeSet      # relative to the snapshot before
    rectangles: tuple
    epoch: object           # frames of different epochs cannot be compared
    step: int               # counts published frames
    updates: int            # screen updates up to here
    last: np.ndarray        # per tile, the step it last changed at
    before: np.ndarray      # and the time before that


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


def _tight(before, after, indices, rectangles) -> dict:
    """The bounding box of what differs in each tile. Tiles that do not are left out."""
    old, new = _whole_frame(before), _whole_frame(after)
    filled = None
    if old is not None and new is not None and len(indices) >= WHOLE_FRAME_TILES:
        _, filled = _sample_changes(_pixel_words(old), _pixel_words(new))
    found = {}
    for index in indices:
        rect = rectangles[index]
        if filled is not None and filled[index]:
            found[index] = rect
            continue
        bound = _bounds(_pixel_words(_page_array(before[index], rect)) != _pixel_words(_page_array(after[index], rect)),
                        rect)
        if bound is not None:
            found[index] = bound
    return found


def _changes_between(base: Optional[_Snapshot], snapshot: _Snapshot, tight: bool = False) -> ChangeSet:
    """The exact map of ``snapshot`` relative to ``base``, or a baseline."""
    newest, rectangles = snapshot.changes, snapshot.rectangles
    comparable = base is not None and base.epoch is snapshot.epoch
    if comparable and base.step == snapshot.step - 1 and not tight:
        return newest

    if not comparable:
        indices = range(len(rectangles))
        boxes = rectangles if tight else None
        reason = "initial" if base is None else "reset"
        accumulated = newest.accumulated_frames
    else:
        older, newer = (base, snapshot) if base.step < snapshot.step else (snapshot, base)
        changed = np.flatnonzero(newer.last > older.step)
        if tight:
            # Every box needs its tile's pixels, so that settles the rest too.
            found = _tight(base.pages, snapshot.pages, changed.tolist(), rectangles)
            indices, boxes = list(found), tuple(found.values())
        else:
            unsure = changed[newer.before[changed] > older.step].tolist()
            indices, boxes = changed.tolist(), None
            same = _changed_back(base.pages, snapshot.pages, unsure, rectangles) if unsure else ()
            if same:
                indices = [index for index in indices if index not in same]
        reason = "changed" if indices else "identical"
        accumulated = newer.updates - older.updates
    return ChangeSet(
        indices=tuple(indices),
        rectangles=tuple([rectangles[index] for index in indices]),
        size=newest.size,
        reason=reason,
        present_time_qpc=newest.present_time_qpc,
        accumulated_frames=accumulated,
        fallback_reason=None if comparable else "baseline",
        tight_rectangles=boxes,
        frame_id=newest.frame_id,
        since=base.changes.frame_id if comparable else None,
    )


class ConsumerHistory:
    """The newest tile snapshot, and when each tile last changed.

    One thread publishes. Any number of readers, each used by one thread, take.
    """

    def __init__(self):
        self._lock = Lock()
        self.latest: Optional[_Snapshot] = None
        # Readers at the same frame get the same answer, worked out once.
        self._known: Dict[Tuple[int, int, bool], ChangeSet] = {}

    def publish(self, frame: TiledFrame) -> _Snapshot:
        """Make a tiled frame the newest. It can be released afterwards."""
        pages, changes = frame._live_pages(), frame.changes
        if changes.frame_id is None:
            raise ValueError("A published frame needs an id")
        latest = self.latest
        step = 1 if latest is None else latest.step + 1
        updates = changes.accumulated_frames + (0 if latest is None else latest.updates)
        # `since`, not the sequence: another call on the camera may take an
        # image, which leaves a gap in the numbers but none in the changes. And
        # a map relative to a frame that was never published says nothing about
        # the one that was.
        if latest is not None and changes.since is not None and changes.since == latest.changes.frame_id:
            epoch, rectangles = latest.epoch, latest.rectangles
            last, before = latest.last, latest.before
            if changes.indices:
                changed = list(changes.indices)
                before = before.copy()
                before[changed] = last[changed]
                last = last.copy()
                last[changed] = step
        else:
            epoch, rectangles = object(), _rectangles(*changes.size)
            last = before = np.full(len(rectangles), step, np.int64)
        snapshot = _Snapshot(pages, changes, rectangles, epoch, step, updates, last, before)
        with self._lock:
            self.latest = snapshot
            self._known.clear()
        return snapshot

    def reader(self) -> "ChangeReader":
        return ChangeReader(self)

    def changes(self, base: Optional[_Snapshot], snapshot: _Snapshot, tight: bool = False) -> ChangeSet:
        """:func:`_changes_between`, shared by all who ask the same of the newest."""
        if base is None or snapshot is not self.latest or base.epoch is not snapshot.epoch:
            return _changes_between(base, snapshot, tight)
        key = base.step, snapshot.step, tight
        known = self._known.get(key)
        if known is None:
            # Snapshots never change, so the pixels are compared without the lock.
            known = _changes_between(base, snapshot, tight)
            with self._lock:
                if self.latest is snapshot:
                    self._known[key] = known
        return known


class ChangeReader:
    """One consumer's place in a :class:`ConsumerHistory`.

    Holds at most two snapshots: the last one finished, and the one handed out.
    """

    def __init__(self, history: ConsumerHistory):
        self._history = history
        self._lock = Lock()
        self._base: Optional[_Snapshot] = None
        self._taken: Optional[_Snapshot] = None

    @property
    def last_finished(self) -> Optional[FrameId]:
        return None if self._base is None else self._base.changes.frame_id

    def take(self, snapshot: Optional[_Snapshot] = None, *, tight_rectangles: bool = False,
             release_token=None, on_finish=None) -> Optional[TiledFrame]:
        """A frame and what changed since the last finished one.

        The newest, or None when that was finished already, unless a snapshot is
        given. Until ``finish()`` on the frame, the next one is still relative to
        the same earlier frame.
        """
        with self._lock:
            base = self._base
            if snapshot is None:
                snapshot = self._history.latest
                if snapshot is None or snapshot is base:
                    return None
            self._taken = snapshot
        changes = self._history.changes(base, snapshot, tight_rectangles)

        # Numbers only: a released frame somebody keeps must not keep its pixels.
        step, base_step = snapshot.step, None if base is None else base.step

        def finish():
            with self._lock:
                taken, now = self._taken, None if self._base is None else self._base.step
                # Taking another frame gives up on this one: that frame's map is
                # not relative to it, so the two cannot follow each other.
                if taken is None or (taken.step, now) != (step, base_step):
                    raise RuntimeError(
                        "Another frame was taken from this stream before this one was finished. Finish each "
                        "frame before taking the next. The later frame's map covers both.")
                self._base, self._taken = taken, None
            if on_finish is not None:
                on_finish(taken)

        return TiledFrame(snapshot.pages, changes, release_token=release_token, on_finish=finish)
