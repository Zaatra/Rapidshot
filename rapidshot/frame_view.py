"""Captured pixels to look at, without a copy of them.

``grab()`` copies the image from the texture it arrives in to an array of the caller's.
``grab_view()`` hands out the texture's own memory, which pays when only a few pixels are
read. That memory goes away when the texture is unmapped, and reading it then ends the
program. So a texture stays mapped for as long as any array still looks into it, whatever
was released, and is unmapped when the camera next needs one.
"""
import ctypes
import weakref
from collections import deque
from typing import Optional, Tuple

import numpy as np

from rapidshot.identity import FrameId
from rapidshot.memory_pool import BufferReleasedError, PoolExhaustedError


class FrameView:
    """One captured image, to read but not to write. From ``camera.grab_view()``.

    ``release()`` it, or use ``with``, so that the camera can use its memory again. An
    array cut out of :attr:`pixels` stays readable after that and never changes, but the
    memory is only free once it is gone too: ``copy()`` what you keep.
    """

    __slots__ = ("_pixels", "_region", "_frame_id", "__weakref__")

    def __init__(self, pixels: np.ndarray, region: Tuple[int, int, int, int], frame_id: Optional[FrameId]):
        self._pixels: Optional[np.ndarray] = pixels
        self._region = region
        self._frame_id = frame_id

    @property
    def pixels(self) -> np.ndarray:
        """``(height, width, 4)`` BGRA, 8-bit and read-only."""
        if self._pixels is None:
            raise BufferReleasedError("This view has been released. Copy the pixels you need before that.")
        return self._pixels

    @property
    def region(self) -> Tuple[int, int, int, int]:
        """What part of the display or window this is: left, top, right, bottom."""
        return self._region

    @property
    def frame_id(self) -> Optional[FrameId]:
        """Which capture this is. Readable after the release too."""
        return self._frame_id

    @property
    def released(self) -> bool:
        return self._pixels is None

    def release(self) -> None:
        """Give the memory back. Releasing twice has no effect."""
        self._pixels = None

    def __enter__(self) -> "FrameView":
        if self.released:
            raise BufferReleasedError("This view has been released.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()

    def __repr__(self) -> str:
        left, top, right, bottom = self._region
        return f"<FrameView {right - left}x{bottom - top}{' released' if self.released else ''}>"


class _Surface:
    """A staging texture, and the image in it."""

    __slots__ = ("stage", "mapped", "holds")

    def __init__(self, stage):
        self.stage = stage
        self.mapped = False
        #: ``(series, number)`` of the image in it, or None for nothing of use.
        self.holds: Optional[tuple] = None

    def unmap(self) -> None:
        if self.mapped:
            self.mapped = False
            self.stage.unmap()

    def map(self, free: deque) -> np.ndarray:
        """Its pixels. It goes to ``free``, still mapped, once no array shows them."""
        width, height = self.stage.width, self.stage.height
        mapped = self.stage.map()
        self.mapped = True
        pitch = int(mapped.Pitch)
        if not mapped.pBits or pitch < width * 4:
            raise ValueError("Invalid mapped BGRA surface")
        memory = (ctypes.c_ubyte * (pitch * (height - 1) + width * 4)).from_address(
            ctypes.cast(mapped.pBits, ctypes.c_void_p).value)
        # NumPy lets a caller undo writeable=False, but not where the buffer itself is
        # read-only. Given to np.ndarray() directly, it would look behind the memoryview.
        flat = np.frombuffer(memoryview(memory).toreadonly(), np.uint8)
        pixels = np.ndarray((height, width, 4), np.uint8, flat, strides=(pitch, 4, 1))
        # Runs on whatever thread drops the last array, so it does nothing with Direct3D.
        weakref.finalize(memory, free.append, self).atexit = False
        return pixels


class _ViewSurfaces:
    """The textures behind a camera's views, until the camera rebuilds itself. One grab at
    a time takes one; any thread may give one back."""

    def __init__(self, count: int):
        self.count = count
        self.made: list = []
        self.free: deque = deque()
        # What changed in the last images, so that a texture can skip a few: a program
        # that compares two views, or keeps one pixel of the last, uses two in turn.
        self._series: Optional[tuple] = None    # duplicator, area and format
        self._number = 0                        # of the newest image
        self._changes: deque = deque(maxlen=4)  # its boxes last; None for "anything"

    def check_available(self) -> None:
        if not self.free and len(self.made) >= self.count:
            raise PoolExhaustedError(
                f"All {self.count} views are in use. Release them, and drop or copy() arrays cut out of "
                "their pixels; or raise pool_size_frames.")

    def note(self, series: tuple, number: int, boxes: Optional[list]) -> None:
        """Image ``number`` came, and this is where it differs from the one before."""
        if series != self._series or number != self._number + 1:
            self._changes.clear()
        self._series, self._number = series, number
        self._changes.append(boxes)

    def missing(self, surface: _Surface, size: Tuple[int, int]) -> list:
        """The boxes to bring from the GPU for the newest image."""
        width, height = size
        everything = [(0, 0, width, height)]
        behind = self._behind(surface)
        if not 0 < behind <= len(self._changes):
            return everything
        changes = list(self._changes)[-behind:]
        if any(boxes is None for boxes in changes):
            return everything
        boxes = list(dict.fromkeys(box for some in changes for box in some))
        covered = sum((right - left) * (bottom - top) for left, top, right, bottom in boxes)
        # Past a few boxes, the calls cost more than they save.
        return boxes if len(boxes) <= 16 and covered < width * height else everything

    def _behind(self, surface: _Surface) -> int:
        """How many images ago it was filled, or -1 if what it holds is of no use."""
        if surface.holds is None or surface.holds[0] != self._series:
            return -1
        return self._number - surface.holds[1]

    def take(self, make_stage) -> _Surface:
        """A free texture, if possible the one with the fewest changes to bring."""
        self.check_available()
        waiting = []
        while self.free:
            waiting.append(self.free.popleft())
        useful = [one for one in waiting if self._behind(one) > 0]
        chosen = min(useful, key=self._behind) if useful else waiting[-1] if waiting else None
        self.free.extend(one for one in waiting if one is not chosen)
        if chosen is None:
            chosen = _Surface(make_stage())
            self.made.append(chosen)
        return chosen

    def close(self) -> None:
        """Free what no view uses. The rest is freed with its last array."""
        while self.free:
            surface = self.free.popleft()
            surface.unmap()
            surface.stage.release()
        self.made = []
