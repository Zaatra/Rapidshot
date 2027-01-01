"""What a camera captured, in a file, and that file as a source to capture from.

::

    with camera.record("bug.rsrec"):            # everything the camera captures meanwhile
        ...
    camera = rapidshot.create(source=rapidshot.Recording("bug.rsrec"))

A recording is made between the capture backend and the camera: the pixels as Windows
delivered them, and everything told about them (changed rectangles, times, the pointer,
errors). Played back, it takes the place of the backend, and all of RapidShot above that is
the real thing. So a bug in the driver or in Windows is in the recording as what it did, and
does not happen again by itself.

**A recording contains what was on the screen.**

The file (``.rsrec``, version 1) is a magic number and then chunks: a kind, the length of a
JSON description and of a payload, and a checksum of both. Images name the boxes that differ
from the image before, whatever Windows said had changed, and their payload is the pixels of
those boxes. Nothing at the end of the file is needed to read it, so that a recording whose
program crashed can be read up to there. Unknown kinds are skipped.
"""
import atexit
import base64
import binascii
import ctypes
import json
import logging
import math
import os
import platform
import struct
import time
import weakref
import zlib
from collections import deque
from dataclasses import dataclass
from threading import Condition, Thread, current_thread
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np

from rapidshot.changes import TILE_SIZE, _merged_boxes, _rectangles
from rapidshot.util.errors import RapidShotError, RapidShotSourceClosedError, UnavailableError

logger = logging.getLogger(__name__)

__all__ = ["Recorder", "Recording", "RecordedImage"]

Box = Tuple[int, int, int, int]

_MAGIC = b"RSREC\0"
_VERSION = 1
_START = struct.Struct("<6sH")
_CHUNK = struct.Struct("<4sIII")
_HEAD, _SIZE, _IMAGE, _POINTER, _ERROR, _END = b"HEAD", b"SIZE", b"IMAG", b"PNTR", b"FAIL", b"ENDS"

_QUEUE_BYTES = 128 << 20            # images that wait for the disk
_LARGEST_TEXT = 32 << 20
_LARGEST_SIDE = 16384               # of a Direct3D 11 texture


def _ticks() -> Tuple[int, int]:
    from rapidshot.frame import _qpc_freq, _qpc_now

    return _qpc_now(), _qpc_freq()


# --------------------------------------------------------------------------
# recording
# --------------------------------------------------------------------------

def _changed_boxes(previous: Optional[np.ndarray], current: np.ndarray) -> Tuple[Box, ...]:
    """The boxes, in whole tiles, outside which the two images are the same."""
    height, width = current.shape
    if not current.size:
        return ()
    if previous is None or previous.shape != current.shape or previous.dtype != current.dtype:
        return ((0, 0, width, height),)
    lefts, tops = np.arange(0, width, TILE_SIZE), np.arange(0, height, TILE_SIZE)
    differs = np.logical_or.reduceat(previous != current, lefts, axis=1)
    tiles = np.logical_or.reduceat(differs, tops, axis=0)
    return _merged_boxes(np.flatnonzero(tiles).tolist(), _rectangles(width, height), len(lefts))


def _cursor_state(inner) -> Optional[dict]:
    """The pointer as JSON can hold it."""
    cursor = getattr(inner, "cursor", None)
    state: Dict[str, Any] = {"visible": bool(getattr(inner, "cursor_visible", False))}
    place = getattr(getattr(cursor, "PointerPositionInfo", None), "Position", None)
    if place is not None:
        state["position"] = [int(place.x), int(place.y)]
    shape, about = getattr(cursor, "Shape", None), getattr(cursor, "PointerShapeInfo", None)
    if shape and hasattr(about, "HotSpot"):
        state["shape"] = base64.b64encode(bytes(shape)).decode("ascii")
        state["about"] = [int(about.Type), int(about.Width), int(about.Height), int(about.Pitch),
                          int(about.HotSpot.x), int(about.HotSpot.y)]
    return state


class _Tap:
    """A duplicator whose frames are also recorded. All else is the duplicator's."""

    def __init__(self, inner, recorder):
        self.__dict__.update(_inner=inner, _recorder=recorder, _noted=None, _serial=None, _stage=None)

    def __getattr__(self, name):
        return getattr(self.__dict__["_inner"], name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)

    def update_frame(self) -> bool:
        try:
            healthy = self._inner.update_frame()
        except RapidShotError as error:
            self._recorder._note_error(self, error)
            raise
        if self._inner._frame_acquired:
            self._recorder._note_frame(self, self._inner)
        return healthy

    def release(self) -> None:
        self.__dict__["_stage"] = None
        self._inner.release()

    def __repr__(self) -> str:
        return f"<recorded {self._inner!r}>"


class Recorder:
    """
    Writes what a camera captures to a file. From :meth:`ScreenCapture.record
    <rapidshot.ScreenCapture.record>`; use ``with``, or call :meth:`stop`.
    """

    def __init__(self, camera, path, region, stage_surface):
        #: The file.
        self.path: str = os.path.abspath(os.fspath(path))
        #: How many images have been recorded.
        self.images = 0
        #: How many images the camera got that could not be recorded.
        self.images_missed = 0
        #: How long the camera has waited for the disk, in ms. Above 0, recording has made capture slower.
        self.waited_ms = 0.0
        self._camera = weakref.ref(camera)
        self._region = region
        self._stage_surface = stage_surface
        self._start, self._frequency = _ticks()
        self._first = True
        self._cursor: Optional[dict] = None
        self._changed = Condition()
        self._queue: deque = deque()
        self._spare: List[np.ndarray] = []
        self._waiting = 0           # images in the queue
        self._error: Optional[BaseException] = None
        self._stopped = False
        self._previous: Optional[np.ndarray] = None
        self._previous_format = None
        self._size = 0
        self._file = open(self.path, "xb")
        try:
            self._file.write(_START.pack(_MAGIC, _VERSION))
            self._write_chunk(_HEAD, _about(camera), b"")
        except BaseException:
            self._file.close()
            os.remove(self.path)
            raise
        self._thread = Thread(target=self._work, name="rapidshot-recorder", daemon=True)
        self._thread.start()
        _open_recorders.add(self)

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def size_bytes(self) -> int:
        """The size of the file so far."""
        return self._size

    def stop(self) -> None:
        """
        Finish the file. Stopping twice has no effect.

        Raises:
            OSError: the recording ended early because it could not be written, for example with
                a full disk. What was written before can be played.
        """
        if self._stopped:
            return
        camera = self._camera()
        if camera is not None:
            camera._end_recording(self)
        self._stopped = True
        with self._changed:
            self._queue.append((_END, {"at": self._since(_ticks()[0])}, None))
            self._changed.notify_all()
        if self._thread is not current_thread():
            self._thread.join()
        _open_recorders.discard(self)
        self._spare.clear()
        self._previous = None
        if self._error is not None:
            raise self._error

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def __repr__(self) -> str:
        return (f"<Recorder {self.path!r}, {self.images} images, {self._size / 1e6:.1f} MB"
                f"{' stopped' if self._stopped else ''}>")

    # -- on the thread that captures, under the camera's lock -----------------

    def _tap(self, duplicator):
        return _Tap(duplicator, self)

    def _since(self, ticks: int) -> int:
        """Microseconds since the recording began."""
        return (ticks - self._start) * 1_000_000 // self._frequency

    def _put(self, kind, about, pixels=None) -> None:
        with self._changed:
            if self._error is None:
                self._queue.append((kind, about, pixels))
                self._waiting += pixels is not None
                self._changed.notify_all()

    def _limit(self, size: int) -> int:
        return max(3, _QUEUE_BYTES // max(1, size))

    def _memory(self, shape, dtype) -> Optional[np.ndarray]:
        """Memory for an image, once there is room for it in the queue."""
        size = shape[0] * shape[1] * dtype().itemsize
        with self._changed:
            if self._error is None and self._waiting >= self._limit(size):
                start = time.perf_counter()
                while self._error is None and self._waiting >= self._limit(size):
                    self._changed.wait(1.0)
                self.waited_ms += (time.perf_counter() - start) * 1000
            if self._error is not None:
                return None
            while self._spare:
                memory = self._spare.pop()
                if memory.shape == shape and memory.dtype == dtype:
                    return memory
        return np.empty(shape, dtype)

    def _note_geometry(self, tap, camera) -> Box:
        """Say where the images are from, if that is new. Returns the box of the surface to save."""
        output = camera._output
        width, height = output.surface_size
        rotation = int(camera.rotation_angle)
        across, down = (height, width) if rotation in (90, 270) else (width, height)
        left, top, right, bottom = self._region or camera.region
        region = max(0, left), max(0, top), min(across, right), min(down, bottom)
        if region[0] >= region[2] or region[1] >= region[3]:
            region = box = (0, 0, 0, 0)
        else:
            box = tuple(camera.region_to_memory_region(region, rotation, output))
        origin = output.screen_origin()
        size = {"width": int(width), "height": int(height), "rotation": rotation}
        if tap._noted is None or tap._noted[0] != (size, region):
            self._put(_SIZE, {**size, "region": list(region), "box": list(box), "new": tap._noted is None,
                              "origin": None if origin is None else [int(origin[0]), int(origin[1])]})
        tap.__dict__["_noted"] = (size, region), box
        return box

    def _note_cursor(self, inner, about: dict) -> bool:
        state = _cursor_state(inner)
        if state == self._cursor:
            return False
        self._cursor = state
        about["cursor"] = state
        return True

    def _note_error(self, tap, error) -> None:
        if self._error is None:
            self._put(_ERROR, {"at": self._since(_ticks()[0]), "error": type(error).__name__,
                               "message": getattr(error, "message", None) or str(error),
                               "hresult": getattr(error, "hresult", None)})

    def _note_frame(self, tap, inner) -> None:
        camera = self._camera()
        if self._error is not None or camera is None:
            return
        about: Dict[str, Any] = {"at": self._since(_ticks()[0])}
        if not inner.updated:
            if self._note_cursor(inner, about):
                self._put(_POINTER, about)
            return
        try:
            box = self._note_geometry(tap, camera)
            pixels = self._read(tap, camera, inner.texture, box, about)
        except Exception as error:  # noqa: BLE001 -- capture goes on, whatever happens to the recording
            self.images_missed += 1
            logger.warning("An image could not be recorded: %s", error)
            return
        if pixels is None:
            return
        serial = inner.frame_serial
        before, tap.__dict__["_serial"] = tap._serial, serial
        dirty, moves = inner.dirty_rects, inner.move_rects
        if self._first:
            # Of what was before it, a player knows nothing either.
            width, height = camera._output.surface_size
            dirty, moves = None if dirty is None else [(0, 0, width, height)], None if moves is None else []
            self._first = False
        shown = int(inner.last_present_time or 0)
        about.update(
            shown=self._since(shown) if shown else None,
            dirty=_plain(dirty), moves=_plain(moves), coalesced=bool(inner.rects_coalesced),
            updates=int(inner.accumulated_frames or 0), step=1 if before is None else max(1, serial - before),
            protected=bool(inner.protected_content_detected))
        self._note_cursor(inner, about)
        self._put(_IMAGE, about, pixels)
        self.images += 1

    def _read(self, tap, camera, texture, box, about) -> Optional[np.ndarray]:
        """The pixels of ``box`` in memory of our own, in the format Windows delivered."""
        from rapidshot._libs.d3d11 import D3D11_BOX
        from rapidshot.core import hdr

        left, top, right, bottom = box
        width, height = right - left, bottom - top
        if tap._stage is None:
            tap.__dict__["_stage"] = self._stage_surface(output=camera._output, device=camera._device)
        stage = tap._stage
        source_format = int(stage.format_of(texture))
        if not hdr.is_supported(source_format):
            raise RapidShotError(f"DXGI format {source_format} cannot be recorded")
        color = camera._color_for(source_format)
        about["format"] = source_format
        about["color"] = None if color is None else [bool(color.hdr), float(color.sdr_white_nits)]
        dtype = np.uint64 if hdr.bytes_per_pixel(source_format) == 8 else np.uint32
        pixels = self._memory((height, width), dtype)
        if pixels is None or not pixels.size:
            return pixels
        stage.ensure(camera._output, camera._device, (width, height), source_format)
        source = D3D11_BOX(left=left, top=top, right=right, bottom=bottom, front=0, back=1)
        camera._device.im_context.CopySubresourceRegion(stage.texture, 0, 0, 0, 0, texture, 0, ctypes.byref(source))
        mapped = stage._map_raw()
        try:
            row = width * pixels.itemsize
            if not mapped.pBits or mapped.Pitch < row:
                raise RapidShotError("the image could not be read from the GPU")
            rows = np.ctypeslib.as_array(ctypes.cast(mapped.pBits, ctypes.POINTER(ctypes.c_uint8)),
                                         shape=(height, int(mapped.Pitch)))
            # Not rows[:, :row].view(dtype): NumPy before 1.23 refuses that.
            np.copyto(pixels, np.ndarray((height, width), dtype, rows, strides=(int(mapped.Pitch), pixels.itemsize)))
        finally:
            stage._unmap_raw()
        return pixels

    # -- on the thread that writes --------------------------------------------

    def _work(self) -> None:
        try:
            while True:
                with self._changed:
                    while not self._queue:
                        self._changed.wait()
                    kind, about, pixels = self._queue.popleft()
                    behind = self._waiting
                if kind == _IMAGE:
                    self._write_image(about, pixels, behind)
                else:
                    if kind == _SIZE:
                        self._previous = None       # a player starts again with black
                    self._write_chunk(kind, about, b"")
                if kind == _END:
                    break
        except BaseException as error:  # noqa: BLE001 -- raised by stop()
            logger.error("The recording has ended early: %s", error)
            with self._changed:
                self._error = error
                self._queue.clear()
                self._waiting = 0
                self._changed.notify_all()
        finally:
            try:
                self._file.close()
            except OSError as error:
                self._error = self._error or error

    def _write_image(self, about, pixels, behind) -> None:
        previous, known = self._previous, self._previous_format == about["format"]
        self._previous_format = about["format"]
        boxes = _changed_boxes(previous if known else None, pixels)
        payload = b"".join([pixels[top:bottom, left:right].tobytes() for left, top, right, bottom in boxes])
        about["boxes"], about["bytes"] = _plain(boxes), len(payload)
        # Compressing a whole image takes 20 ms, and noise ten times that. Writing it does not.
        if payload and behind * 2 <= self._limit(pixels.nbytes):
            packed = zlib.compress(payload, 1)
            if len(packed) < len(payload):
                payload, about["packed"] = packed, True
        self._write_chunk(_IMAGE, about, payload)
        self._previous = pixels
        with self._changed:
            self._waiting -= 1
            if previous is not None and previous.shape == pixels.shape:
                self._spare.append(previous)
            self._changed.notify_all()

    def _write_chunk(self, kind, about, payload) -> None:
        text = json.dumps(about, separators=(",", ":")).encode("utf-8")
        self._file.write(_CHUNK.pack(kind, len(text), len(payload), zlib.crc32(payload, zlib.crc32(text))))
        self._file.write(text)
        self._file.write(payload)
        self._file.flush()
        self._size = self._file.tell()


def _plain(rects) -> Optional[list]:
    return None if rects is None else [[int(side) for side in rect] for rect in rects]


def _about(camera) -> dict:
    import rapidshot
    from rapidshot import native

    return {"rapidshot": getattr(rapidshot, "__version__", None), "native": native.extension_version(),
            "windows": platform.version(), "backend": camera.backend,
            "gpu": str(getattr(getattr(camera._device, "desc", None), "Description", "") or "")}


_open_recorders: "weakref.WeakSet[Recorder]" = weakref.WeakSet()


@atexit.register
def _stop_open_recorders() -> None:
    for recorder in list(_open_recorders):
        try:
            recorder.stop()
        except Exception as error:  # noqa: BLE001 -- the program is ending
            logger.warning("%r could not be finished: %s", recorder, error)


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

class _Damaged(RapidShotError, UnavailableError):
    """The file does not hold what it says. It may come from anybody."""


class _Chunks:
    """The chunks of a file, in order."""

    def __init__(self, path):
        self._file = open(path, "rb")
        #: The file ends in the middle of something, as where a program was ended by force.
        self.cut_off = False
        try:
            self._length = os.fstat(self._file.fileno()).st_size
            start = self._file.read(_START.size)
            magic, version = _START.unpack(start) if len(start) == _START.size else (b"", 0)
            if magic != _MAGIC:
                raise _Damaged(f"{path} is not a RapidShot recording")
            if version != _VERSION:
                raise _Damaged(f"{path} is a recording of version {version}; this RapidShot reads {_VERSION}. "
                               "Upgrade RapidShot.")
        except BaseException:
            self._file.close()
            raise

    def next(self, *, payload: bool = True) -> Optional[Tuple[bytes, dict, bytes]]:
        """``(kind, description, payload)``, or ``None`` at the end."""
        start = self._file.read(_CHUNK.size)
        if len(start) < _CHUNK.size:
            self.cut_off = bool(start)
            return None
        kind, text_size, size, check = _CHUNK.unpack(start)
        if text_size + size > self._length - self._file.tell():
            self.cut_off = True
            return None
        if text_size > _LARGEST_TEXT:
            raise _Damaged("a description is too long")
        text = self._file.read(text_size)
        data = b""
        if payload:
            data = self._file.read(size)
            if zlib.crc32(data, zlib.crc32(text)) != check:
                raise _Damaged("a checksum is wrong")
        else:
            self._file.seek(size, os.SEEK_CUR)
        try:
            about = json.loads(text)
        except (ValueError, RecursionError) as error:
            raise _Damaged(f"a description cannot be read: {error}") from error
        if not isinstance(about, dict):
            raise _Damaged("a description is not one")
        return kind, about, data

    def close(self) -> None:
        self._file.close()


def _whole(value, low, high) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise _Damaged(f"{value!r} is not a number from {low} to {high}")
    return value


def _rects(value, sides: int) -> Optional[list]:
    """Rectangles as Windows gave them. They may be wrong, which may be what the recording is
    about; they are only what they should be made of."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise _Damaged("rectangles are not a list")
    out = []
    for rect in value:
        if not isinstance(rect, list) or len(rect) != sides:
            raise _Damaged("a rectangle is not one")
        out.append(tuple(_whole(side, -2**31, 2**31) for side in rect))
    return out


def _box(value, width: int, height: int) -> Box:
    (left, top, right, bottom), = _rects([value], 4)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise _Damaged(f"box {value} is outside an image of {width}x{height}")
    return left, top, right, bottom


@dataclass(frozen=True)
class _Geometry:
    width: int                      # of the surface
    height: int
    rotation: int
    origin: Optional[Tuple[int, int]]
    region: Box                     # what was saved, as it is looked at
    box: Box                        # the same in the surface

    @classmethod
    def read(cls, about: dict) -> "_Geometry":
        width, height = (_whole(about.get(side), 1, _LARGEST_SIDE) for side in ("width", "height"))
        rotation = about.get("rotation")
        if rotation not in (0, 90, 180, 270):
            raise _Damaged(f"{rotation!r} is not a rotation")
        origin = about.get("origin")
        if origin is not None:
            origin, = _rects([origin], 2)
        empty = [0, 0, 0, 0]
        across, down = (height, width) if rotation in (90, 270) else (width, height)
        region, box = about.get("region"), about.get("box")
        return cls(width, height, int(rotation), origin,
                   (0, 0, 0, 0) if region == empty else _box(region, across, down),
                   (0, 0, 0, 0) if box == empty else _box(box, width, height))

    @property
    def surface(self) -> Tuple[int, int, int]:
        return self.width, self.height, self.rotation


class _Image:
    """What a recorded surface holds, as the chunks are read."""

    def __init__(self):
        self.geometry: Optional[_Geometry] = None
        self.format = 0
        self.color: Optional[tuple] = None
        self.pixels: Optional[np.ndarray] = None        # (height, width) of uint32 or uint64
        self.cursor: Optional[dict] = None

    def set_geometry(self, geometry: _Geometry) -> None:
        self.pixels = None
        self.geometry = geometry

    def add(self, about: dict, payload: bytes) -> Tuple[Box, ...]:
        """Apply an image. Returns the boxes of the surface that were written."""
        from rapidshot.core import hdr

        geometry = self.geometry
        if geometry is None:
            raise _Damaged("an image has no size")
        source_format = about.get("format")
        if not isinstance(source_format, int) or not hdr.is_supported(source_format):
            raise _Damaged(f"{source_format!r} is not a format that can be captured")
        color = about.get("color")
        if color is not None:
            if (not isinstance(color, list) or len(color) != 2 or not isinstance(color[1], (int, float))
                    or not math.isfinite(color[1]) or not 0 < color[1] < 1e6):
                raise _Damaged("the brightness of the display is not one")
            color = bool(color[0]), float(color[1])
        x, y, right, bottom = geometry.box
        boxes = about.get("boxes")
        if not isinstance(boxes, list):
            raise _Damaged("an image has no boxes")
        boxes = [_box(box, right - x, bottom - y) for box in boxes]
        size = hdr.bytes_per_pixel(source_format)
        expected = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) * size
        if expected > (right - x) * (bottom - y) * size or about.get("bytes") != expected:
            raise _Damaged("an image has more or fewer pixels than it says")
        if about.get("packed"):
            unpack = zlib.decompressobj()
            try:
                payload = unpack.decompress(payload, expected + 1)
            except zlib.error as error:
                raise _Damaged(f"an image cannot be unpacked: {error}") from error
        if len(payload) != expected:
            raise _Damaged("an image has more or fewer pixels than it says")
        if self.pixels is None or self.format != source_format:
            self.pixels = np.zeros((geometry.height, geometry.width), np.uint64 if size == 8 else np.uint32)
        self.format, self.color = source_format, color
        position, written = 0, []
        for left, top, end_x, end_y in boxes:
            shape = end_y - top, end_x - left
            count = shape[0] * shape[1]
            part = np.frombuffer(payload, self.pixels.dtype, count, position).reshape(shape)
            self.pixels[y + top:y + end_y, x + left:x + end_x] = part
            position += count * size
            written.append((x + left, y + top, x + end_x, y + end_y))
        self.set_cursor(about)
        return tuple(written)

    def set_cursor(self, about: dict) -> None:
        if "cursor" not in about:
            return
        cursor = about["cursor"]
        if not isinstance(cursor, dict):
            raise _Damaged("the pointer is not described")
        state = {"visible": bool(cursor.get("visible")), "position": None, "shape": None, "about": None}
        if cursor.get("position") is not None:
            state["position"], = _rects([cursor["position"]], 2)
        if cursor.get("shape") is not None:
            try:
                state["shape"] = base64.b64decode(cursor["shape"], validate=True)
            except (TypeError, ValueError, binascii.Error) as error:
                raise _Damaged("the shape of the pointer cannot be read") from error
            state["about"], = _rects([cursor.get("about")], 6)
        self.cursor = state

    def upright(self) -> np.ndarray:
        """The saved part, as it was looked at. BGRA."""
        from rapidshot.core import hdr

        left, top, right, bottom = self.geometry.box
        part = np.ascontiguousarray(self.pixels[top:bottom, left:right])
        color = hdr.DisplayColor(*self.color) if self.color is not None else None
        rows = part.view(np.uint8).reshape(bottom - top, (right - left) * part.itemsize)
        image = hdr.to_bgra8(rows, right - left, bottom - top, self.format, color)
        return np.ascontiguousarray(np.rot90(image, k=-(self.geometry.rotation // 90)))


class RecordedImage(NamedTuple):
    """An image of a recording. From :meth:`Recording.images`."""

    #: Counted from 0.
    number: int
    #: When the camera got it, in ms since the recording began.
    time_ms: float
    #: ``(height, width, 4)`` BGRA, of the part that was recorded. Yours to keep.
    pixels: np.ndarray


@dataclass(frozen=True)
class Recording:
    """A file from :meth:`ScreenCapture.record <rapidshot.ScreenCapture.record>`, to capture from
    as if it were a screen. ::

        camera = rapidshot.create(source=rapidshot.Recording("bug.rsrec"))

    The camera works as any other, on every path: NumPy, tiles, GPU frames and video. After the
    last image it stops as it does for a window that was closed.

    Args:
        path: The file. It may come from another PC.
        realtime: Off, every capture gets the next image at once, so that a program sees all of
            them, in the same order each time. On, the images come when they came in the
            recording, and who is slow misses some, as on a real screen.
    """

    path: str
    realtime: bool = False

    def __post_init__(self):
        object.__setattr__(self, "path", os.path.abspath(os.fspath(self.path)))

    def images(self) -> Iterator[RecordedImage]:
        """
        The images themselves, without a camera or a GPU.

        Raises:
            RapidShotError: the file is not a recording, or is damaged from here on.
        """
        chunks, image, number = _Chunks(self.path), _Image(), 0
        try:
            while True:
                chunk = chunks.next()
                if chunk is None:
                    return
                kind, about, payload = chunk
                if kind == _SIZE:
                    image.set_geometry(_Geometry.read(about))
                elif kind == _IMAGE:
                    image.add(about, payload)
                    if image.geometry.box != (0, 0, 0, 0):
                        at = _whole(about.get("at"), -2**62, 2**62)
                        yield RecordedImage(number, at / 1000, image.upright())
                    number += 1
        finally:
            chunks.close()

    def info(self) -> dict:
        """
        What is in it: ``images``, ``seconds``, ``size``, ``errors``, whether it is ``complete``, and
        the ``backend``, ``gpu``, ``windows``, ``rapidshot`` and ``native`` versions it was made with.

        Raises:
            RapidShotError: the file is not a recording, or is damaged.
        """
        chunks = _Chunks(self.path)
        made: Dict[str, Any] = {}
        images, last, size, errors, complete = 0, 0, None, [], False
        try:
            while True:
                chunk = chunks.next(payload=False)
                if chunk is None:
                    break
                kind, about, _ = chunk
                if kind == _HEAD:
                    made = {name: about.get(name) for name in ("backend", "gpu", "windows", "rapidshot", "native")}
                elif kind == _SIZE and size is None:
                    region = _Geometry.read(about).region
                    size = region[2] - region[0], region[3] - region[1]
                elif kind == _IMAGE:
                    images += 1
                elif kind == _ERROR:
                    errors.append(str(about.get("message")))
                complete = complete or kind == _END
                if "at" in about:
                    last = max(last, _whole(about["at"], -2**62, 2**62))
        finally:
            chunks.close()
        return {"images": images, "seconds": last / 1e6, "size": size, "errors": errors, "complete": complete, **made}

    def __str__(self) -> str:
        return f"Recording({self.path!r}{', realtime=True' if self.realtime else ''})"


# --------------------------------------------------------------------------
# playing
# --------------------------------------------------------------------------

class _Ended(RapidShotSourceClosedError):
    pass


class _Player:
    """Reads a recording for one camera, and is the display it is captured from
    (``core.backend.SourceGeometry``)."""

    #: Nothing about this PC's desktop matters to it.
    recorded = True
    connected = True

    def __init__(self, recording: Recording):
        self.recording = recording
        self.chunks = _Chunks(recording.path)
        self.image = _Image()
        self.backend = "dxgi"
        self.made: Dict[str, Any] = {}
        self.base: Optional[Tuple[int, int]] = None     # (ticks here, µs there) of the first image
        self.number = 0             # images played
        self.size_is_new = False    # no image since the size was read
        self._next = None
        try:
            while self.image.geometry is None:
                chunk = self.peek()
                if chunk is None:
                    raise RapidShotError(f"{recording.path} holds no image")
                self.take()
                if chunk[0] == _HEAD:
                    self.made = chunk[1]
                    self.backend = "wgc" if chunk[1].get("backend") == "wgc" else "dxgi"
                elif chunk[0] == _SIZE:
                    self.set_geometry(_Geometry.read(chunk[1]))
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.chunks.close()

    # -- the file ------------------------------------------------------------

    def peek(self):
        if self._next is None:
            self._next = self.chunks.next()
        return self._next

    def take(self):
        chunk, self._next = self.peek(), None
        return chunk

    def set_geometry(self, geometry: _Geometry) -> None:
        self.image.set_geometry(geometry)
        self.size_is_new = True

    def rects(self, about: dict, name: str, sides: int) -> Optional[list]:
        return _rects(about.get(name), sides)

    # -- the clock -----------------------------------------------------------

    def now(self) -> float:
        """The time in the recording, in µs, once its clock runs."""
        ticks, frequency = _ticks()
        return (ticks - self.base[0]) * 1_000_000 / frequency + self.base[1]

    def ticks(self, at: int) -> int:
        """A time in the recording on this PC's clock. Without ``realtime``, images are as old
        as their delivery: theirs was another day, and a program may ask how old they are."""
        ticks, frequency = _ticks()
        return ticks if self.base is None else max(1, self.base[0] + (at - self.base[1]) * frequency // 1_000_000)

    # -- the display ---------------------------------------------------------

    @property
    def devicename(self) -> str:
        return f"the recording {os.path.basename(self.recording.path)}"

    @property
    def rotation_angle(self) -> int:
        return self.image.geometry.rotation

    @property
    def surface_size(self) -> Tuple[int, int]:
        return self.image.geometry.width, self.image.geometry.height

    @property
    def resolution(self) -> Tuple[int, int]:
        width, height = self.surface_size
        return (height, width) if self.rotation_angle in (90, 270) else (width, height)

    def screen_origin(self) -> Optional[Tuple[int, int]]:
        return self.image.geometry.origin

    def display_color(self):
        from rapidshot.core import hdr

        color = self.image.color
        return hdr.DisplayColor() if color is None else hdr.DisplayColor(*color)

    def update_desc(self) -> None:
        """The camera rebuilds: now the display has the size it had after that."""
        chunk = self.peek()
        if chunk is not None and chunk[0] == _SIZE:
            self.take()
            self.set_geometry(_Geometry.read(chunk[1]))

    def unavailable_reason(self) -> None:
        return None

    def open_duplicator(self, device, timeout_ms):
        from rapidshot.core.replay import ReplayDuplicator

        return ReplayDuplicator(self, device, timeout_ms)

    def __repr__(self) -> str:
        return f"<{self.recording}>"
