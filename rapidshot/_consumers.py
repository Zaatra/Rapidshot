"""Change maps relative to the last frame a consumer finished with.

**Private.** This compares frames. Which frames a consumer is given, and when, is
:mod:`rapidshot.tile_stream`'s business (ROADMAP § 7.5, 2.10).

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

A region
--------
A reader may want only a part of the image, with tiles counted from that part's
own corner, as if it alone had been captured. Its tiles then lie across captured
ones, so a captured tile that changed no longer proves that the region's tile
did: only the part inside may be the same. Those parts are compared
(:class:`RegionView`).
"""
from __future__ import annotations

from threading import Lock
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from rapidshot.changes import (
    SAMPLE_OFFSET, SAMPLE_STEP, TILE_SIZE, ChangeSet, Rectangle, TiledFrame, _bounds, _page_array, _pixel_words,
    _rectangles, _RegionPages, _sample_changes,
)
from rapidshot.identity import FrameId
from rapidshot.util.errors import StateError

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
    origin: Tuple[int, int] = (0, 0)    # of the captured image on the screen


def _tile_words(page, rect):
    """A tile's pixels as 32-bit words.

    Taken before cutting: NumPy below 1.23 cannot reinterpret a cut-out.
    """
    left, top, right, bottom = rect
    if isinstance(page, bytes):
        return _pixel_words(_page_array(page, rect))
    return _pixel_words(page)[top:bottom, left:right]


def _same_tile(before, after, rect) -> bool:
    """Whether two pages hold the same pixels, without copying either."""
    if isinstance(before, bytes) and isinstance(after, bytes):
        return before == after
    before, after = _tile_words(before, rect), _tile_words(after, rect)
    # Most tiles that changed twice are different, and a few rows show it.
    rows = slice(SAMPLE_OFFSET, None, SAMPLE_STEP)
    if (before[rows] != after[rows]).any():
        return False
    return not (before != after).any()


def _whole_frame(pages):
    """The one image all pages belong to, or None."""
    first = pages[0]
    return None if isinstance(first, bytes) or any(page is not first for page in pages) else first


def _whole_words(before, after, indices):
    """Both frames' pixel words, if each is one image and enough of it is read."""
    if len(indices) < WHOLE_FRAME_TILES:
        return None
    old, new = _whole_frame(before), _whole_frame(after)
    return None if old is None or new is None else (_pixel_words(old), _pixel_words(new))


def _changed_back_in_frame(old, new, indices, rectangles) -> set:
    """:func:`_changed_back` for the words of two whole frames, a row of tiles at a time.

    Twice as fast as one tile at a time when all of them have to be read.
    """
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
    words = _whole_words(before, after, indices)
    if words is not None:
        return _changed_back_in_frame(*words, indices, rectangles)
    return {index for index in indices if _same_tile(before[index], after[index], rectangles[index])}


def _tight_in_frame(old, new, indices, rectangles) -> dict:
    """:func:`_tight` for the words of two whole frames."""
    _, filled = _sample_changes(old, new)
    found = {}
    for index in indices:
        rect = rectangles[index]
        left, top, right, bottom = rect
        bound = rect if filled[index] else _bounds(old[top:bottom, left:right] != new[top:bottom, left:right], rect)
        if bound is not None:
            found[index] = bound
    return found


def _tight(before, after, indices, rectangles) -> dict:
    """The bounding box of what differs in each tile. Tiles that do not are left out."""
    words = _whole_words(before, after, indices)
    if words is not None:
        return _tight_in_frame(*words, indices, rectangles)
    found = {}
    for index in indices:
        rect = rectangles[index]
        bound = _bounds(_tile_words(before[index], rect) != _tile_words(after[index], rect), rect)
        if bound is not None:
            found[index] = bound
    return found


class RegionView:
    """How a region's own tiles lie on the captured ones.

    ``region`` is relative to the captured image, whose size is ``size``.
    """

    def __init__(self, size: Tuple[int, int], region: Rectangle):
        self.captured_size, self.region = size, region
        left, top, right, bottom = region
        self.size = right - left, bottom - top
        columns = (size[0] + TILE_SIZE - 1) // TILE_SIZE
        across = np.arange(left // TILE_SIZE, (right - 1) // TILE_SIZE + 1)
        down = np.arange(top // TILE_SIZE, (bottom - 1) // TILE_SIZE + 1)
        self._captured = (down[:, None] * columns + across).ravel()
        self._ready = False

    def changed_in(self, snapshot: _Snapshot) -> bool:
        """Whether a captured tile the region touches changed in this very snapshot.

        Cheap, for the capture thread. The region itself may still be the same.
        """
        return bool((snapshot.last[self._captured] == snapshot.step).any())

    def _prepare(self) -> None:
        """Work out the pieces. Left to the reader's thread, and done once."""
        if self._ready:
            return
        width, height = self.captured_size
        left, top, right, bottom = self.region

        def cut(start, end):
            """``(own tile, captured tile, from, to)`` along one side."""
            cuts = sorted({start, end, *range(start, end, TILE_SIZE),
                           *range((start // TILE_SIZE + 1) * TILE_SIZE, end, TILE_SIZE)})
            return [((a - start) // TILE_SIZE, a // TILE_SIZE, a, b) for a, b in zip(cuts, cuts[1:])]

        across, down = cut(left, right), cut(top, bottom)
        own_columns = (right - left + TILE_SIZE - 1) // TILE_SIZE
        columns = (width + TILE_SIZE - 1) // TILE_SIZE
        rectangles = _rectangles(*self.size)
        pieces: List[list] = [[] for _ in rectangles]
        tile_of, captured_of, whole = [], [], []
        for row, captured_row, y0, y1 in down:
            for column, captured_column, x0, x1 in across:
                own, captured = row * own_columns + column, captured_row * columns + captured_column
                x, y = captured_column * TILE_SIZE, captured_row * TILE_SIZE
                source = x, y, min(x + TILE_SIZE, width), min(y + TILE_SIZE, height)
                part = x0, y0, x1, y1
                pieces[own].append((captured, source, part))
                tile_of.append(own)
                captured_of.append(captured)
                whole.append(part == source)
        self.rectangles, self._pieces = rectangles, pieces
        self._tile_of, self._captured_of, self._whole = np.array(tile_of), np.array(captured_of), np.array(whole)
        self._ready = True

    def pages(self, snapshot: _Snapshot) -> _RegionPages:
        self._prepare()
        return _RegionPages(snapshot.pages, self.captured_size, self.region, self.rectangles, self._pieces)

    def changed(self, base: _Snapshot, snapshot: _Snapshot, tight: bool):
        """``(indices, tight boxes or None)`` of the region's tiles that differ."""
        self._prepare()
        older, newer = (base, snapshot) if base.step < snapshot.step else (snapshot, base)
        touched = newer.last[self._captured_of] > older.step
        candidates = np.unique(self._tile_of[touched]).tolist()
        if tight:
            found = self._tight(base, snapshot, candidates, newer.last, older.step)
            return list(found), tuple(found.values())
        # A captured tile that lies wholly inside and changed once does differ.
        sure = set(self._tile_of[touched & self._whole & (newer.before[self._captured_of] <= older.step)].tolist())
        unsure = [index for index in candidates if index not in sure]
        images = self._images(base, snapshot, unsure)
        if images is not None:
            same = _changed_back_in_frame(*images, unsure, self.rectangles)
        else:
            same = {index for index in unsure if not any(
                newer.last[captured] > older.step and not _same_part(
                    base.pages[captured], snapshot.pages[captured], source, part)
                for captured, source, part in self._pieces[index])}
        return [index for index in candidates if index not in same], None

    def _images(self, base, snapshot, indices):
        """:func:`_whole_words`, of the region alone."""
        words = _whole_words(base.pages, snapshot.pages, indices)
        if words is None:
            return None
        left, top, right, bottom = self.region
        return tuple([image[top:bottom, left:right] for image in words])

    def _tight(self, base, snapshot, candidates, last, step):
        images = self._images(base, snapshot, candidates)
        if images is not None:
            return _tight_in_frame(*images, candidates, self.rectangles)
        x, y = self.region[:2]
        found = {}
        for index in candidates:
            boxes = []
            for captured, source, part in self._pieces[index]:
                if last[captured] > step:
                    before, after = (_part(which.pages[captured], source, part) for which in (base, snapshot))
                    box = _bounds(before != after, part)
                    if box is not None:
                        boxes.append(box)
            if boxes:
                lefts, tops, rights, bottoms = zip(*boxes)
                found[index] = min(lefts) - x, min(tops) - y, max(rights) - x, max(bottoms) - y
        return found


def _part(page, source, part):
    """The pixel words of a part of a captured tile."""
    x, y = source[:2]
    left, top, right, bottom = part
    return _tile_words(page, source)[top - y:bottom - y, left - x:right - x]


def _same_part(before, after, source, part) -> bool:
    if before is after:
        return True
    before, after = _part(before, source, part), _part(after, source, part)
    rows = slice(None, None, SAMPLE_STEP)
    if (before[rows] != after[rows]).any():
        return False
    return not (before != after).any()


def _across_interruptions(base: _Snapshot, snapshot: _Snapshot) -> _Snapshot:
    """``base``, made comparable with a snapshot from after capture was rebuilt.

    What changed in between was not recorded, so every tile counts as one that
    may have changed back, and its pixels decide. If the image has another size
    or shows another part of the screen, it stays what cannot be compared.
    """
    if (base.epoch is snapshot.epoch
            or (base.origin, base.changes.size) != (snapshot.origin, snapshot.changes.size)):
        return base
    # Before every step, but not the one right before the first.
    return base._replace(epoch=snapshot.epoch, step=-1,
                         updates=snapshot.updates - snapshot.changes.accumulated_frames)


def _changes_between(base: Optional[_Snapshot], snapshot: _Snapshot, tight: bool = False,
                     view: Optional[RegionView] = None) -> ChangeSet:
    """The exact map of ``snapshot`` relative to ``base``, or a baseline."""
    newest, rectangles = snapshot.changes, snapshot.rectangles
    comparable = base is not None and base.epoch is snapshot.epoch
    if comparable and base.step == snapshot.step - 1 and not tight and view is None:
        return newest
    if view is not None:
        view._prepare()
        rectangles = view.rectangles

    if not comparable:
        indices = range(len(rectangles))
        boxes = rectangles if tight else None
        reason = "initial" if base is None else "reset"
        accumulated = newest.accumulated_frames
    else:
        older, newer = (base, snapshot) if base.step < snapshot.step else (snapshot, base)
        changed = np.flatnonzero(newer.last > older.step)
        if view is not None:
            indices, boxes = view.changed(base, snapshot, tight)
        elif tight:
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
        size=newest.size if view is None else view.size,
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
        self._known: Dict[tuple, ChangeSet] = {}

    def publish(self, frame: TiledFrame, origin: Tuple[int, int] = (0, 0)) -> _Snapshot:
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
        snapshot = _Snapshot(pages, changes, rectangles, epoch, step, updates, last, before, origin)
        with self._lock:
            self.latest = snapshot
            self._known.clear()
        return snapshot

    def reader(self) -> "ChangeReader":
        return ChangeReader(self)

    def changes(self, base: Optional[_Snapshot], snapshot: _Snapshot, tight: bool = False,
                view: Optional[RegionView] = None) -> ChangeSet:
        """:func:`_changes_between`, shared by all who ask the same of the newest."""
        if base is None or snapshot is not self.latest or base.epoch is not snapshot.epoch:
            return _changes_between(base, snapshot, tight, view)
        key = base.step, snapshot.step, tight, None if view is None else view.region
        known = self._known.get(key)
        if known is None:
            # Snapshots never change, so the pixels are compared without the lock.
            known = _changes_between(base, snapshot, tight, view)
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
             view: Optional[RegionView] = None, release_token=None, on_finish=None) -> Optional[TiledFrame]:
        """A frame, or its region, and what changed since the last finished one.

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
        changes = self._history.changes(base, snapshot, tight_rectangles, view)

        # Numbers only: a released frame somebody keeps must not keep its pixels.
        step, base_step = snapshot.step, None if base is None else base.step

        def finish():
            with self._lock:
                taken, now = self._taken, None if self._base is None else self._base.step
                # Taking another frame gives up on this one: that frame's map is
                # not relative to it, so the two cannot follow each other.
                if taken is None or (taken.step, now) != (step, base_step):
                    raise StateError(
                        "Another frame was taken from this stream before this one was finished. Finish each "
                        "frame before taking the next. The later frame's map covers both.")
                self._base, self._taken = taken, None
            if on_finish is not None:
                on_finish(taken)

        pages = snapshot.pages if view is None else view.pages(snapshot)
        return TiledFrame(pages, changes, release_token=release_token, on_finish=finish, snapshot=snapshot)

    def held(self) -> List[_Snapshot]:
        """What it keeps: the frame finished last and the one handed out."""
        with self._lock:
            return [snapshot for snapshot in (self._base, self._taken) if snapshot is not None]

    def give_up(self) -> None:
        """The frame handed out will not be finished, so it need not be kept."""
        with self._lock:
            self._taken = None
