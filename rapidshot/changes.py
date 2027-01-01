"""Exact CPU change maps and the frame leases that carry them."""

from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union
from weakref import WeakSet

import numpy as np

from rapidshot.identity import FrameId
from rapidshot.memory_pool import BufferReleasedError, PooledBuffer, PoolExhaustedError
from rapidshot.util.errors import OperationFailedError


TILE_SIZE = 128
# Tiled capture keeps a busy screen as one whole frame instead of tile by tile.
# It does so when at least BUSY_SHARE of the tiles must be read, and at least
# BUSY_ACCURACY of the tiles in the last such read had really changed. DXGI's
# hint alone is not enough: it can mark half the screen for a handful of tiles.
BUSY_SHARE = 0.5
BUSY_ACCURACY = 0.5
# Rows compared first on a busy screen. One differing pixel proves a change.
SAMPLE_OFFSET, SAMPLE_STEP = 7, 16
# Tiles moved out of a whole frame by each later update, so it can be freed.
PACK_PER_UPDATE = 16
Rectangle = Tuple[int, int, int, int]


@dataclass(frozen=True)
class ChangeSet:
    """An immutable map of changed 128-pixel tiles in frame coordinates."""

    indices: Tuple[int, ...]
    rectangles: Tuple[Rectangle, ...]
    size: Tuple[int, int]
    reason: str
    present_time_qpc: Optional[int]
    accumulated_frames: int
    fallback_reason: Optional[str]
    tight_rectangles: Optional[Tuple[Rectangle, ...]] = None
    #: The frame this map describes.
    frame_id: Optional[FrameId] = None
    #: The frame it is relative to: the one this method returned before, or on a
    #: stream the last one finished. None for a baseline, which reports every
    #: tile because there is nothing to compare.
    since: Optional[FrameId] = None


@dataclass(frozen=True)
class ChangeAuditStats:
    """Lifetime counts from full comparisons of frames with usable dirty hints."""

    audited_frames: int = 0
    miss_frames: int = 0
    missed_tiles: int = 0


class ChangedFrame:
    """CPU BGRA pixels leased until :meth:`release` and their exact tile map."""

    __slots__ = ("_pixels", "_owner", "_changes")

    def __init__(self, frame: Union[np.ndarray, PooledBuffer], changes: ChangeSet):
        self._owner = frame if isinstance(frame, PooledBuffer) else None
        self._pixels = frame.array if self._owner is not None else frame
        self._changes = changes

    @property
    def pixels(self) -> np.ndarray:
        """Writable pixels valid while this lease is live."""
        if self._pixels is None:
            raise BufferReleasedError("This frame has been released. Copy pixels before releasing the frame.")
        return self._pixels

    @property
    def changes(self) -> ChangeSet:
        """The tile map remains readable after the frame is released."""
        return self._changes

    @property
    def frame_id(self) -> Optional[FrameId]:
        """Which capture this is. Readable after the frame is released."""
        return self._changes.frame_id

    @property
    def released(self) -> bool:
        return self._pixels is None

    def release(self) -> None:
        """End this lease. Releasing it twice has no effect."""
        owner = self._owner
        self._owner = None
        self._pixels = None
        if owner is not None:
            owner.release()

    def __enter__(self) -> "ChangedFrame":
        if self.released:
            raise BufferReleasedError("This frame has been released.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


class _LeaseSlots:
    """Counts the tiled frames a caller may hold at once.

    One grab at a time takes slots, while any thread may return one. So a slot
    seen free stays free until that grab takes it, and an idle grab only looks.
    """

    def __init__(self, count: int):
        self._lock = Lock()
        self._free = self.count = count
        self._frames: "WeakSet[TiledFrame]" = WeakSet()

    def has_available(self) -> bool:
        return self._free > 0

    def note(self, frame: "TiledFrame") -> "TiledFrame":
        """Remember what was handed out, for the memory statistics alone."""
        with self._lock:
            self._frames.add(frame)
        return frame

    def pages_in_hand(self) -> list:
        """The pages of every frame that was not released yet."""
        with self._lock:
            pages = [frame._pages for frame in self._frames]
        return [getattr(held, "captured", held) for held in pages if held is not None]

    def take(self) -> Callable[[], None]:
        """Take a slot and return the call that gives it back, once."""
        with self._lock:
            if self._free <= 0:
                raise PoolExhaustedError("No tile snapshot slots available. Release a tiled frame.")
            self._free -= 1
        returned = False

        def release():
            nonlocal returned
            with self._lock:
                if not returned:
                    returned = True
                    self._free += 1

        return release


class TiledFrame:
    """A snapshot of BGRA tile pages and its exact change map."""

    __slots__ = ("_pages", "_changes", "_release_token", "_on_finish", "_snapshot", "__weakref__")

    def __init__(self, pages, changes, *, release_token=None, on_finish=None, snapshot=None):
        self._pages = pages
        self._changes = changes
        self._release_token = release_token
        self._on_finish = on_finish
        self._snapshot = snapshot   # of a stream: the whole image this shows, or shows a region of

    @property
    def changes(self) -> ChangeSet:
        """The change map remains readable after the frame is released."""
        return self._changes

    @property
    def frame_id(self) -> Optional[FrameId]:
        """Which capture this is. Readable after the frame is released."""
        return self._changes.frame_id

    @property
    def tiles(self) -> Tuple[np.ndarray, ...]:
        """Read-only BGRA views in ``changes.indices`` order."""
        pages = self._live_pages()
        return tuple(_page_array(pages[index], rect)
                     for index, rect in zip(self._changes.indices, self._changes.rectangles))

    @property
    def released(self) -> bool:
        return self._pages is None

    def _live_pages(self):
        if self._pages is None:
            raise BufferReleasedError("This frame has been released.")
        return self._pages

    def materialize(self, rect: Optional[Rectangle] = None) -> np.ndarray:
        """Copy a frame-local half-open rectangle to an independently owned BGRA array."""
        pages = self._live_pages()
        width, height = self._changes.size
        if rect is None:
            rect = 0, 0, width, height
        try:
            left, top, right, bottom = rect
        except (TypeError, ValueError) as exc:
            raise ValueError("A materialization rectangle must have four integer coordinates") from exc
        coordinates = left, top, right, bottom
        if not all(isinstance(value, (int, np.integer)) and not isinstance(value, bool) for value in coordinates):
            raise ValueError("A materialization rectangle must have four integer coordinates")
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("A materialization rectangle must have positive area within the frame")

        coordinates = int(left), int(top), int(right), int(bottom)
        if isinstance(pages, _RegionPages):
            return pages.copy(coordinates)
        return _copy_out(pages, (width, height), coordinates)

    def finish(self) -> None:
        """This frame was handled. Releases it if that has not happened yet.

        On a stream the next change map is then relative to this frame. A clean
        end of a ``with`` block calls this. Finishing it twice has no effect, and
        a frame from :meth:`~rapidshot.ScreenCapture.grab_tiles` has nothing
        more to do than release.

        Raises:
            RuntimeError: If another frame was taken from the stream since. Its
                map was not relative to this one.
        """
        on_finish, self._on_finish = self._on_finish, None
        self.release()
        if on_finish is not None:
            on_finish()

    def release(self) -> None:
        """End the lease and return its slot. Releasing it twice has no effect.

        This does not count as handling a stream's frame: see :meth:`finish`.
        """
        token = self._release_token
        self._release_token = None
        self._pages = self._snapshot = None
        if token is not None:
            token()

    def __enter__(self) -> "TiledFrame":
        self._live_pages()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.finish()
        else:
            self.release()


def _copy_out(pages, size, rect, image=None):
    """One rectangle of a tiled image, in a new array or in the one given."""
    width, height = size
    left, top, right, bottom = rect
    if image is None:
        image = np.empty((bottom - top, right - left, 4), dtype=np.uint8)
    first = pages[0]
    if not isinstance(first, bytes) and all(page is first for page in pages):
        np.copyto(image, first[top:bottom, left:right])
        return image
    columns = (width + TILE_SIZE - 1) // TILE_SIZE
    for row in range(top // TILE_SIZE, (bottom - 1) // TILE_SIZE + 1):
        tile_top = row * TILE_SIZE
        tile_bottom = min(tile_top + TILE_SIZE, height)
        y0, y1 = max(top, tile_top), min(bottom, tile_bottom)
        for column in range(left // TILE_SIZE, (right - 1) // TILE_SIZE + 1):
            tile_left = column * TILE_SIZE
            tile_right = min(tile_left + TILE_SIZE, width)
            x0, x1 = max(left, tile_left), min(right, tile_right)
            tile = _page_array(pages[row * columns + column], (tile_left, tile_top, tile_right, tile_bottom))
            image[y0 - top:y1 - top, x0 - left:x1 - left] = tile[
                y0 - tile_top:y1 - tile_top, x0 - tile_left:x1 - tile_left
            ]
    return image


class _RegionPages:
    """The pages of a region's own tiles, made from the captured ones when asked for.

    ``pieces`` says, for each tile of the region, which captured tiles it covers:
    ``(index, their rectangle, the part it covers)``. Nothing is copied when the
    tile is a captured tile, or when they all belong to one whole image.
    """

    __slots__ = ("_pages", "_size", "_region", "_rectangles", "_pieces")

    def __init__(self, pages, size, region, rectangles, pieces):
        self._pages, self._size, self._region = pages, size, region
        self._rectangles, self._pieces = rectangles, pieces

    @property
    def captured(self):
        """All that this keeps in memory: the captured image's pages."""
        return self._pages

    def __getitem__(self, index):
        pieces = self._pieces[index]
        page = self._pages[pieces[0][0]]
        if isinstance(page, bytes):
            if len(pieces) == 1 and pieces[0][1] == pieces[0][2]:
                return page
        elif all(self._pages[source] is page for source, _, _ in pieces):
            left, top, right, bottom = self._region
            return page[top:bottom, left:right]
        return self.copy(self._rectangles[index]).tobytes()

    def copy(self, rect, image=None):
        x, y = self._region[:2]
        left, top, right, bottom = rect
        return _copy_out(self._pages, self._size, (left + x, top + y, right + x, bottom + y), image)


def _page_array(page, rect):
    """A read-only view of a tile, from its own bytes or from a whole frame."""
    left, top, right, bottom = rect
    if isinstance(page, bytes):
        return np.frombuffer(page, dtype=np.uint8).reshape(bottom - top, right - left, 4)
    return page[top:bottom, left:right]


def _page_bytes(page, rect):
    return page if isinstance(page, bytes) else _page_array(page, rect).tobytes()


def _pixel_words(image):
    """View C-contiguous BGRA as one 32-bit word per pixel.

    Any differing byte makes the whole word differ, alpha included, so one
    comparison per pixel is as exact as one per channel.
    """
    return image.view(np.uint32)[..., 0]


def _bounds(changed, rect):
    """Bound the true pixels of a tile's comparison, or None if there are none."""
    left, top = rect[:2]
    rows = changed.any(axis=1).tobytes()
    first = rows.find(1)
    if first < 0:
        return None
    columns = changed.any(axis=0).tobytes()
    return (left + columns.find(1), top + first, left + columns.rfind(1) + 1, top + rows.rfind(1) + 1)


def _tight_rectangle(previous, current, rect):
    """Bound the unequal pixels of a tile whose packed BGRA bytes differ."""
    left, top, right, bottom = rect
    shape = bottom - top, right - left
    return _bounds(np.frombuffer(previous, dtype=np.uint32).reshape(shape)
                   != np.frombuffer(current, dtype=np.uint32).reshape(shape), rect)


def _sample_changes(previous, current):
    """Compare a few rows of two frames of pixel words, and answer for each tile.

    The first list says whether a difference was found. True proves the tile
    changed. False proves nothing, and that tile still needs a full comparison.
    The second says whether differences were found on all four sides, which
    makes the tile its own tight rectangle.
    """
    height, width = current.shape
    lefts, tops = np.arange(0, width, TILE_SIZE), np.arange(0, height, TILE_SIZE)
    rights = np.minimum(lefts + TILE_SIZE, width) - 1
    bottoms = np.minimum(tops + TILE_SIZE, height) - 1
    sampled = slice(SAMPLE_OFFSET, None, SAMPLE_STEP)
    differs = previous[sampled] != current[sampled]
    bands = np.arange(height)[sampled] // TILE_SIZE
    starts = np.flatnonzero(np.diff(bands, prepend=-1))

    def per_tile(flags):
        found = np.zeros((len(tops), len(lefts)), dtype=bool)
        if len(starts):
            found[bands[starts]] = np.logical_or.reduceat(flags, starts, axis=0)
        return found

    def line(rows):
        return np.logical_or.reduceat(previous[rows] != current[rows], lefts, axis=1)

    top, bottom = line(tops), line(bottoms)
    changed = per_tile(np.logical_or.reduceat(differs, lefts, axis=1)) | top | bottom
    filled = per_tile(differs[:, lefts]) & per_tile(differs[:, rights]) & top & bottom
    return changed.ravel().tolist(), filled.ravel().tolist()


def _merged_boxes(indices, rectangles, columns):
    """Cover exactly the given ascending tiles with fewer, larger boxes.

    Neighbours in a row become one run, and runs with the same sides in
    consecutive rows become one box, so a copy costs one call per box instead
    of one per tile. No pixel outside the given tiles is covered.
    """
    boxes = []
    open_boxes = {}
    position = 0
    while position < len(indices):
        first = last = indices[position]
        position += 1
        while position < len(indices) and indices[position] == last + 1 and indices[position] % columns:
            last = indices[position]
            position += 1
        left, top, _, bottom = rectangles[first]
        right = rectangles[last][2]
        above = open_boxes.get((left, right))
        if above is not None and boxes[above][3] == top:
            boxes[above] = (left, boxes[above][1], right, bottom)
        else:
            open_boxes[left, right] = len(boxes)
            boxes.append((left, top, right, bottom))
    return tuple(boxes)


def _rectangles(width: int, height: int) -> Tuple[Rectangle, ...]:
    return tuple(
        (left, top, min(left + TILE_SIZE, width), min(top + TILE_SIZE, height))
        for top in range(0, height, TILE_SIZE)
        for left in range(0, width, TILE_SIZE)
    )


def _candidate_tiles(dirty_rects, region, output_size, columns):
    """Validate output-space hints, then clip and rebase them into the crop."""
    crop_left, crop_top, crop_right, crop_bottom = region
    out_width, out_height = output_size
    candidates = set()
    for rect in dirty_rects:
        if len(rect) != 4 or not all(isinstance(value, (int, np.integer)) for value in rect):
            return None
        left, top, right, bottom = map(int, rect)
        if not (0 <= left < right <= out_width and 0 <= top < bottom <= out_height):
            return None
        left, right = max(left, crop_left), min(right, crop_right)
        top, bottom = max(top, crop_top), min(bottom, crop_bottom)
        if left >= right or top >= bottom:
            continue
        x0, x1 = (left - crop_left) // TILE_SIZE, (right - 1 - crop_left) // TILE_SIZE
        y0, y1 = (top - crop_top) // TILE_SIZE, (bottom - 1 - crop_top) // TILE_SIZE
        for y in range(y0, y1 + 1):
            candidates.update(range(y * columns + x0, y * columns + x1 + 1))
    return sorted(candidates)


def _metadata_fallback(previous_serial, source, serial, dirty, moves, accumulated, rotation):
    if rotation:
        return "rotation"
    if source is None or serial is None or previous_serial is None or serial != previous_serial + 1:
        return "frame_gap"
    if accumulated != 1:
        return "accumulated_frames"
    if dirty is None or moves is None:
        return "metadata_unavailable"
    if moves:
        return "move_rects"
    if not dirty:
        return "empty_dirty_rects"
    return None


def _valid_candidates(dirty_rects, region, output_size, width):
    try:
        columns = (width + TILE_SIZE - 1) // TILE_SIZE
        return _candidate_tiles(dirty_rects, region, output_size, columns)
    except TypeError:
        # A malformed rectangle has no trustworthy candidate area.
        return None


def _moved_to(history, old_instance, new_instance) -> None:
    """The same screen is captured through another duplicator from now on.

    Its first image is compared with the kept one in full. A serial that is not
    known means the dirty rectangles cannot be used.
    """
    if history is None or history._identity is None or history._identity[0] is None:
        return
    (instance, *source), *rest = history._identity
    if instance == old_instance:
        history._identity, history._serial = ((new_instance, *source), *rest), None


class _ChangeHistory:
    """A private BGRA image which never shares storage with a returned lease."""

    def __init__(self):
        self._pixels = None
        self._identity = None
        self._serial = None
        self._frame_id = None
        self._rectangles = ()
        self._seeded = False
        self.bytes_written = 0
        self.last_update_bytes = 0

    @property
    def size_bytes(self) -> int:
        return 0 if self._pixels is None else self._pixels.nbytes

    def clear(self) -> None:
        """Forget a failed update so the next image establishes a sound baseline."""
        self._pixels = None
        self._identity = None
        self._serial = None
        self._rectangles = ()
        self.last_update_bytes = 0

    def update(
        self, pixels, *, source, serial, region, output_size, dirty_rects,
        move_rects, accumulated_frames, present_time_qpc=None, rotation=0, tight_rectangles=False,
        frame_id=None,
    ) -> ChangeSet:
        """Compare and retain an image before the caller gains write access."""
        if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("Exact tiles require a CPU BGRA8 array")
        height, width, _ = pixels.shape
        identity = (source, region, output_size, rotation, width, height)
        self.last_update_bytes = 0
        bounds = None
        if self._pixels is None or self._identity != identity:
            reason = "reset" if self._seeded else "initial"
            if self._pixels is None or self._pixels.shape != pixels.shape:
                self._pixels = np.empty((height, width, 4), dtype=np.uint8)
            np.copyto(self._pixels, pixels)
            self._rectangles = _rectangles(width, height)
            self.last_update_bytes = pixels.nbytes
            changed = tuple(range(len(self._rectangles)))
            if tight_rectangles:
                bounds = self._rectangles
            fallback = "baseline"
            since = None
        else:
            since = self._frame_id
            fallback = self._fallback(source, serial, dirty_rects, move_rects, accumulated_frames, rotation)
            candidates = None
            if fallback is None:
                candidates = _valid_candidates(dirty_rects, region, output_size, width)
                if candidates is None:
                    fallback = "invalid_dirty_rects"
            if candidates is None:
                candidates = range(len(self._rectangles))
            if tight_rectangles:
                changed, bounds = self._patch_changed_with_bounds(pixels, candidates)
            else:
                changed = tuple(self._patch_changed(pixels, candidates))
            reason = "changed" if changed else "identical"

        self._identity = identity
        self._serial = serial
        self._frame_id = frame_id
        self._seeded = True
        self.bytes_written += self.last_update_bytes
        return ChangeSet(
            indices=changed,
            rectangles=tuple(self._rectangles[index] for index in changed),
            size=(width, height),
            reason=reason,
            present_time_qpc=present_time_qpc,
            accumulated_frames=accumulated_frames,
            fallback_reason=fallback,
            tight_rectangles=bounds,
            frame_id=frame_id,
            since=since,
        )

    def _fallback(self, source, serial, dirty, moves, accumulated, rotation):
        return _metadata_fallback(self._serial, source, serial, dirty, moves, accumulated, rotation)

    def _patch_changed(self, pixels, candidates):
        for index in candidates:
            left, top, right, bottom = self._rectangles[index]
            previous = self._pixels[top:bottom, left:right]
            current = pixels[top:bottom, left:right]
            if previous.tobytes() != current.tobytes():
                np.copyto(previous, current)
                self.last_update_bytes += current.nbytes
                yield index

    def _patch_changed_with_bounds(self, pixels, candidates):
        changed, bounds = [], []
        for index in candidates:
            rect = self._rectangles[index]
            left, top, right, bottom = rect
            previous = self._pixels[top:bottom, left:right]
            current = pixels[top:bottom, left:right]
            before, after = previous.tobytes(), current.tobytes()
            if before != after:
                changed.append(index)
                bounds.append(_tight_rectangle(before, after, rect))
                np.copyto(previous, current)
                self.last_update_bytes += current.nbytes
        return tuple(changed), tuple(bounds)


@dataclass(frozen=True)
class _TilePlan:
    revision: object
    identity: tuple
    serial: Optional[int]
    size: Tuple[int, int]
    rectangles: Tuple[Rectangle, ...]
    read_indices: Tuple[int, ...]
    hinted_indices: Optional[Tuple[int, ...]]
    initial_reason: Optional[str]
    fallback_reason: Optional[str]
    audited: bool
    audit_interval: int
    present_time_qpc: Optional[int]
    accumulated_frames: int
    frame_id: Optional[FrameId]


class _Spares(deque):
    """Memory of whole images, kept for the next ones of the same shape."""

    limit = 1
    shape = None

    def offer(self, memory: np.ndarray) -> None:
        if memory.shape == self.shape and len(self) < self.limit:
            self.append(memory)

    def keep(self, limit: int) -> None:
        self.limit = limit
        while len(self) > limit:
            self.popleft()


class _WholeFrame:
    """The memory of one whole frame, offered for reuse once nothing views it.

    A caller may keep a tile view after releasing its lease. Every view keeps
    this object alive, so its memory is never overwritten under a view.
    """

    __slots__ = ("memory", "reused", "_spares")

    def __init__(self, shape, spares):
        memory = spares.pop() if spares else None
        self._spares = spares
        spares.shape = shape
        self.reused = memory is not None and memory.shape == shape
        self.memory = memory if self.reused else np.empty(shape, dtype=np.uint8)

    @property
    def __array_interface__(self):
        return {"version": 3, "shape": self.memory.shape, "typestr": "|u1",
                "data": (self.memory.ctypes.data, True)}

    def __del__(self):
        memory = getattr(self, "memory", None)
        if memory is not None:
            self._spares.offer(memory)


def _page_sizes(pages: Iterable) -> Dict[int, int]:
    """The bytes of each distinct page, by identity. A whole image counts once."""
    return {id(page): len(page) if isinstance(page, bytes) else page.nbytes
            for page in {id(page): page for page in pages}.values()}


def _shared_bytes(images: Iterable) -> int:
    """How much memory some tiled images take together, their shared pages once."""
    sizes: Dict[int, int] = {}
    for pages in images:
        sizes.update(_page_sizes(pages))
    return sum(sizes.values())


class _TiledHistory:
    """A complete snapshot whose immutable tile pages can be shared with leases."""

    def __init__(self, audit_interval=0):
        self.audit_interval = audit_interval
        self.audit_stats = ChangeAuditStats()
        self.bytes_written = 0
        self._seeded = False
        self._frame_id = None
        self._untrusted_source = None
        # Whole images made for a busy screen, in new memory and in used.
        self.images_allocated = self.images_reused = 0
        # One spare is enough: a busy screen alternates between two frames.
        self._spares = _Spares()
        self.clear()

    def expect_holders(self, count: int) -> None:
        """Say how many older frames may be held at once while capture goes on.

        On a busy screen each held frame is a whole image, and the next capture
        needs memory for another. Filling newly allocated memory took nine times
        as long as filling memory used before (10.2 against 1.1 ms at 4K), so as
        many images as can be given back between two captures are kept for reuse.
        """
        self._spares.keep(1 + count)

    @property
    def size_bytes(self) -> int:
        return _shared_bytes(self.images())

    @property
    def spare_bytes(self) -> int:
        return sum(memory.nbytes for memory in list(self._spares))

    def images(self) -> List:
        """The pages of the image it keeps, if any."""
        return [] if self._pages is None else [self._pages]

    def clear(self) -> None:
        self._pages = None
        self._identity = None
        self._serial = None
        self._rectangles = ()
        self._revision = object()
        self._guided_since_audit = 0
        self._hint_accuracy = 0.0
        self._whole = None
        self._unpacked = ()
        self._spares.clear()
        self.last_update_bytes = 0

    def plan(
        self, *, source, serial, region, output_size, dirty_rects, move_rects,
        accumulated_frames, present_time_qpc=None, rotation=0, force_full=False, audit_every=None,
        frame_id=None,
    ) -> _TilePlan:
        audit_interval = self.audit_interval if audit_every is None else audit_every
        if not isinstance(audit_interval, int) or isinstance(audit_interval, bool) or audit_interval < 0:
            raise ValueError("The audit interval must be a nonnegative integer")

        left, top, right, bottom = region
        size = width, height = (right - left, bottom - top)
        identity = source, region, output_size, rotation
        rectangles = self._rectangles
        initial_reason = None
        hinted = None
        audited = False
        if self._pages is None or self._identity != identity:
            rectangles = _rectangles(width, height)
            initial_reason = "reset" if self._seeded else "initial"
            fallback = "baseline"
        else:
            fallback = _metadata_fallback(self._serial, source, serial, dirty_rects, move_rects,
                                          accumulated_frames, rotation)
            if force_full and fallback is None:
                fallback = force_full if isinstance(force_full, str) else "forced_full"
            if self._untrusted_source is not None and source == self._untrusted_source and fallback is None:
                fallback = "dirty_rects_audit_disabled"
            if fallback is None:
                candidates = _valid_candidates(dirty_rects, region, output_size, width)
                if candidates is None:
                    fallback = "invalid_dirty_rects"
                else:
                    hinted = tuple(candidates)
                    audited = bool(audit_interval and self._guided_since_audit + 1 >= audit_interval)
                    if audited:
                        fallback = "periodic_audit"

        indices = tuple(range(len(rectangles))) if fallback else hinted
        return _TilePlan(self._revision, identity, serial, size, rectangles, indices, hinted,
                         initial_reason, fallback, audited, audit_interval, present_time_qpc, accumulated_frames,
                         frame_id)

    def _update_tiles(self, plan, read_tile, tight_rectangles):
        """Read, compare and keep each tile on its own."""
        initial = plan.initial_reason is not None
        pages = [None] * len(plan.rectangles) if initial else list(self._pages)
        changed, bounds = [], []
        bytes_written = 0
        for index in plan.read_indices:
            rect = plan.rectangles[index]
            left, top, right, bottom = rect
            current = read_tile(index, rect)
            if (not isinstance(current, np.ndarray) or current.dtype != np.uint8
                    or current.shape != (bottom - top, right - left, 4)):
                raise ValueError("Each read tile must provide BGRA8 pixels of the requested size")
            # Packed once, then compared as bytes. A changed tile keeps this
            # copy as its new page, so packing costs it nothing extra.
            page = current.tobytes(order="C")
            if initial:
                if tight_rectangles:
                    bounds.append(rect)
            else:
                previous = _page_bytes(pages[index], rect)
                if previous == page:
                    # A tile of a whole frame moves to its own page here.
                    pages[index] = previous
                    continue
                if tight_rectangles:
                    bounds.append(_tight_rectangle(previous, page, rect))
            pages[index] = page
            bytes_written += len(page)
            changed.append(index)

        # The screen is calm again. Move the rest out of the whole frame a few
        # at a time, so that it does not stay in memory beside the pages.
        self._spares.clear()
        unpacked = [] if initial else [i for i in self._unpacked if not isinstance(pages[i], bytes)]
        for index in unpacked[:PACK_PER_UPDATE]:
            pages[index] = _page_bytes(pages[index], plan.rectangles[index])
            bytes_written += len(pages[index])
        return pages, changed, bounds, bytes_written, None, tuple(unpacked[PACK_PER_UPDATE:])

    def _update_whole(self, plan, pixels, tight_rectangles):
        """Keep one copy of the frame, and read in full only the undecided tiles."""
        width, height = plan.size
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                or pixels.shape != (height, width, 4)):
            raise ValueError("A busy update must provide BGRA8 pixels of the requested size")
        owner = _WholeFrame((height, width, 4), self._spares)
        if owner.reused:
            self.images_reused += 1
        else:
            self.images_allocated += 1
        image = owner.memory
        if len(plan.read_indices) == len(plan.rectangles):
            np.copyto(image, pixels)
        else:
            # Only the planned tiles were read. The others keep their pixels.
            columns = (width + TILE_SIZE - 1) // TILE_SIZE
            for left, top, right, bottom in _merged_boxes(plan.read_indices, plan.rectangles, columns):
                image[top:bottom, left:right] = pixels[top:bottom, left:right]
            planned = set(plan.read_indices)
            kept = [index for index in range(len(plan.rectangles)) if index not in planned]
            if self._whole is not None:
                for left, top, right, bottom in _merged_boxes(kept, plan.rectangles, columns):
                    image[top:bottom, left:right] = self._whole[top:bottom, left:right]
            else:
                for index in kept:
                    left, top, right, bottom = rect = plan.rectangles[index]
                    image[top:bottom, left:right] = _page_array(self._pages[index], rect)

        words = _pixel_words(image)
        proven = filled = None
        if self._whole is not None:
            before = _pixel_words(self._whole)
            proven, filled = _sample_changes(before, words)
        changed, bounds = [], []
        for index in plan.read_indices:
            rect = left, top, right, bottom = plan.rectangles[index]
            if tight_rectangles:
                if filled is not None and filled[index]:
                    bound = rect
                elif proven is not None:
                    bound = _bounds(before[top:bottom, left:right] != words[top:bottom, left:right], rect)
                else:
                    previous, current = _page_bytes(self._pages[index], rect), image[top:bottom, left:right].tobytes()
                    bound = None if previous == current else _tight_rectangle(previous, current, rect)
                if bound is None:
                    continue
                bounds.append(bound)
            elif not (proven is not None and proven[index]):
                if _page_bytes(self._pages[index], rect) == image[top:bottom, left:right].tobytes():
                    continue
            changed.append(index)

        whole = np.asarray(owner)
        count = len(plan.rectangles)
        return [whole] * count, changed, bounds, image.nbytes, whole, tuple(range(count))

    def update(
        self, plan: _TilePlan, read_tile, *, tight_rectangles=False, release_token=None, pixels=None,
    ) -> TiledFrame:
        """Compare and own the needed pixels before atomically replacing the baseline.

        ``pixels`` is the staged frame that ``read_tile`` reads from. With it, a
        busy screen is kept as one whole frame. The change map is the same.
        """
        if plan.revision is not self._revision:
            raise OperationFailedError("The tile plan no longer matches the frame history")
        initial = plan.initial_reason is not None
        many = len(plan.read_indices) >= BUSY_SHARE * len(plan.rectangles)
        if many and not initial and pixels is not None and self._hint_accuracy >= BUSY_ACCURACY:
            result = self._update_whole(plan, pixels, tight_rectangles)
        else:
            result = self._update_tiles(plan, read_tile, tight_rectangles)
        pages, changed, bounds, bytes_written, whole, unpacked = result
        hint_accuracy = self._hint_accuracy
        if many:
            hint_accuracy = 0.0 if initial else len(changed) / len(plan.read_indices)

        fallback = plan.fallback_reason
        stats = self.audit_stats
        guided_since_audit = self._guided_since_audit
        source = plan.identity[0]
        untrusted_source = self._untrusted_source if self._untrusted_source == source else None
        if plan.audited:
            misses = len(set(changed).difference(plan.hinted_indices))
            stats = ChangeAuditStats(stats.audited_frames + 1, stats.miss_frames + bool(misses),
                                     stats.missed_tiles + misses)
            guided_since_audit = 0
            if misses:
                untrusted_source = source
                fallback = "dirty_rects_audit_miss"
        elif initial:
            guided_since_audit = 0
        elif plan.hinted_indices is not None and plan.audit_interval:
            guided_since_audit += 1

        changes = ChangeSet(
            indices=tuple(changed),
            rectangles=tuple(plan.rectangles[index] for index in changed),
            size=plan.size,
            reason=plan.initial_reason or ("changed" if changed else "identical"),
            present_time_qpc=plan.present_time_qpc,
            accumulated_frames=plan.accumulated_frames,
            fallback_reason=fallback,
            tight_rectangles=tuple(bounds) if tight_rectangles else None,
            frame_id=plan.frame_id,
            since=None if initial else self._frame_id,
        )
        pages = tuple(pages)
        next_revision = object()
        frame = TiledFrame(pages, changes, release_token=release_token)
        self._pages = pages
        self._identity = plan.identity
        self._serial = plan.serial
        self._frame_id = plan.frame_id
        self._rectangles = plan.rectangles
        self._revision = next_revision
        self._seeded = True
        self._untrusted_source = untrusted_source
        self._guided_since_audit = guided_since_audit
        self._hint_accuracy = hint_accuracy
        self._whole = whole
        self._unpacked = unpacked
        self.audit_stats = stats
        self.last_update_bytes = bytes_written
        self.bytes_written += bytes_written
        return frame
