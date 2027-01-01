"""The mouse pointer, drawn into what Desktop Duplication captures (``create(cursor=True)``).

Desktop Duplication leaves the pointer out of its image and describes it beside it.
``CursorOverlay`` stands between a duplicator and the camera and meets the same contract
(``core/backend.py``), so every way to take a frame gets the pointer without knowing of it.
The drawing is native and on the GPU (``native/core/src/pointer_overlay.rs``).

A pointer that moves over a still screen is a new image here, where Desktop Duplication
alone reports none. The dirty rectangles name where it was and where it is. A mouse can move
1000 times a second, which nobody would see: such images come as often as the display is
refreshed, and the last place of the pointer always comes.

Windows.Graphics.Capture draws the pointer itself; see ``core/wgc.py``.
"""
from __future__ import annotations

import logging
import math
import time

from rapidshot.core import hdr
from rapidshot.core.duplicator import _duplicator_ids
from rapidshot.core.native_duplicator import _address, _texture_from_address
from rapidshot.core.stagesurf import StageSurface
from rapidshot.util.errors import CaptureRefusedError, RapidShotDeviceError, RapidShotError

logger = logging.getLogger(__name__)

_COLOR_SECONDS = 1.0        # as often as the camera asks


def _require():
    from rapidshot import native

    ext = native._ext
    if not hasattr(ext, "PointerOverlay"):
        raise CaptureRefusedError(
            "cursor=True with Desktop Duplication needs rapidshot-native >= 0.10.0; the loaded "
            f"extension is {native.extension_version() or 'absent'}. backend='wgc' draws the "
            "cursor with any version.")
    return ext


def _refresh_seconds(output) -> float:
    from rapidshot.planner import _display_mode

    return 1 / (_display_mode(output)[2] or 60)


class CursorOverlay:
    """``inner``, with the pointer in its image. Releases it when released."""

    def __init__(self, inner, output, device):
        ext = _require()
        self._device_lost = ext.DeviceLost
        self._inner = inner
        self._output = output
        try:
            self._native = ext.PointerOverlay(_address(device.device))
        except RuntimeError as error:
            raise RapidShotError(f"could not prepare to draw the cursor: {error}") from error
        self.instance_id = next(_duplicator_ids)
        self.timeout_ms = inner.timeout_ms
        self._refresh = _refresh_seconds(output)
        self._pending = False       # the pointer may be elsewhere than in the last image
        self._due = 0.0             # when an image for the pointer alone may come
        self._address = 0
        self.texture = None
        self.updated = False
        self._frame_acquired = False
        self.frame_serial = 0
        self.last_present_time = 0
        self.accumulated_frames = 0
        self.dirty_rects = None
        self.move_rects = None
        self.rects_coalesced = False
        self._visible = False       # the pointer is in the last image
        self._undrawable = None     # the shape that was warned about
        self._white = None          # SDR white of an image in linear light
        self._white_at = None

    # -- what the duplicator knows -------------------------------------------

    @property
    def cursor(self):
        return self._inner.cursor

    @property
    def cursor_visible(self) -> bool:
        return self._inner.cursor_visible

    @property
    def protected_content_detected(self) -> bool:
        return self._inner.protected_content_detected

    @property
    def last_error(self) -> str:
        return self._inner.last_error

    def get_last_error(self) -> str:
        return self._inner.last_error

    # -- CaptureBackend ------------------------------------------------------

    def update_frame(self) -> bool:
        """``CaptureBackend.update_frame``. The duplicator's frame goes back at once: the
        image with the pointer is a copy."""
        self.release_frame()
        self.updated = False
        inner = self._inner
        now = time.perf_counter()
        end = now + self.timeout_ms / 1000
        while True:
            until = min(end, self._due) if self._pending else end
            inner.timeout_ms = math.ceil(max(0.0, until - now) * 1000)
            serial = inner.frame_serial
            healthy = inner.update_frame()
            try:
                # An image that came and could not be read leaves a gap in the numbers.
                self.frame_serial += inner.frame_serial - serial
                self._pending = self._pending or inner._frame_acquired
                now = time.perf_counter()
                if inner.updated or (self._pending and now >= self._due):
                    self._pending = False
                    self._draw(inner)
            finally:
                inner.release_frame()
            if self.updated:
                # Where images come with every refresh, the pointer waits for the next.
                self._due = now + self._refresh * (1.5 if inner.updated else 1)
            if self.updated or not healthy or now >= end:
                return healthy

    def _draw(self, inner) -> None:
        image = inner.texture if inner.updated else None
        if image is None:
            if not self._native.texture_address:
                return      # a pointer, and no screen yet
            self.frame_serial += 1
        else:
            self._white = self._linear_white(image)
        pointer = self._pointer(inner)
        try:
            try:
                changed = self._show(image, pointer)
            except ValueError as error:
                if self._undrawable != pointer[2:]:
                    self._undrawable = pointer[2:]
                    logger.warning("Windows described a cursor that cannot be drawn: %s", error)
                pointer, changed = None, self._show(image, None)
        except self._device_lost as error:
            raise RapidShotDeviceError(f"the GPU was lost while the cursor was drawn: {error}") from error
        except RuntimeError as error:
            raise RapidShotError(f"the cursor could not be drawn: {error}") from error
        if image is None:
            if not changed:
                self.frame_serial -= 1
                return
            self.last_present_time = max(self.last_present_time, inner.last_mouse_update_time)
            self.accumulated_frames = 1
            self.dirty_rects, self.move_rects, self.rects_coalesced = changed, [], False
        else:
            self.last_present_time = inner.last_present_time
            self.accumulated_frames = inner.accumulated_frames
            self.rects_coalesced = inner.rects_coalesced
            self.dirty_rects, self.move_rects = self._with_the_pointer(
                inner.dirty_rects, inner.move_rects, changed, pointer is not None)
        self._visible = pointer is not None
        address = self._native.texture_address
        if address != self._address:
            # Converters know a surface by its address and instance_id, and an address can
            # come back for another surface.
            if self._address:
                self.instance_id = next(_duplicator_ids)
            self._address = address
        self.texture = _texture_from_address(address)
        self.updated = self._frame_acquired = True

    def _show(self, image, pointer):
        return self._native.draw(
            0 if image is None else _address(image), pointer,
            rotation=self._output.rotation_angle, linear_white=self._white)

    def _with_the_pointer(self, dirty, moves, changed, visible):
        if dirty is None:
            return None, moves
        dirty = [*dirty, *changed]
        if moves and (visible or self._visible):
            # Windows moved a part of the screen without the pointer that we drew on it.
            dirty += [tuple(move[2:]) for move in moves]
            moves = []
        return dirty, moves

    @staticmethod
    def _pointer(inner):
        cursor = inner.cursor
        if not inner.cursor_visible or cursor is None:
            return None
        shape, about, place = cursor.Shape, cursor.PointerShapeInfo, cursor.PointerPositionInfo
        if not shape or about is None or place is None:
            return None
        return (place.Position.x, place.Position.y, about.Type, about.Width, about.Height,
                about.Pitch, bytes(shape))

    def _linear_white(self, image):
        if StageSurface.format_of(image) in (hdr.DXGI_FORMAT_B8G8R8A8_UNORM, hdr.DXGI_FORMAT_R8G8B8A8_UNORM):
            return None
        now = time.monotonic()
        if self._white_at is None or now - self._white_at > _COLOR_SECONDS:
            self._white_at = now
            color = hdr.display_color(self._output.devicename)
            return color.sdr_white_scale if color.hdr else None
        return self._white

    def release_frame(self) -> None:
        """``CaptureBackend.release_frame``. Idempotent."""
        self.texture = None
        self._frame_acquired = False

    def release(self) -> None:
        """``CaptureBackend.release``. Idempotent."""
        self.release_frame()
        self._inner.release()

    def __repr__(self) -> str:
        return f"<CursorOverlay id={self.instance_id} over {self._inner!r}>"
