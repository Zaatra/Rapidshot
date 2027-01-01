"""A recording as a capture backend (``core/backend.py``). See :mod:`rapidshot.recording`.

The recorded pixels go into a Direct3D texture on this PC's GPU, where Desktop Duplication
or Windows.Graphics.Capture would have put theirs, and everything above runs as it is.
"""
import ctypes
import time
from typing import Dict, List, Optional, Type

from rapidshot._libs.d3d11 import (
    D3D11_BOX,
    D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT,
    ID3D11Texture2D,
)
from rapidshot.core.duplicator import Cursor, _duplicator_ids
from rapidshot.recording import (
    _END,
    _ERROR,
    _IMAGE,
    _POINTER,
    _SIZE,
    _Damaged,
    _Ended,
    _Geometry,
    _ticks,
    _whole,
)
from rapidshot.util import errors

_BIND_AS_WINDOWS_DOES = 0x8 | 0x20      # shader resource, render target
_SHARED_AS_WINDOWS_DOES = 0x2 | 0x800   # with Direct3D 12

_ERRORS: Dict[str, Type[errors.RapidShotError]] = {kind.__name__: kind for kind in (
    errors.RapidShotReinitError, errors.RapidShotDeviceError, errors.RapidShotProtectedContentError,
    errors.RapidShotDXGIError, errors.RapidShotConfigError, errors.RapidShotSourceClosedError,
    errors.CaptureRefusedError, errors.DesktopAwayError)}


def _recorded_error(about: dict) -> Exception:
    kind = _ERRORS.get(about.get("error"), errors.RapidShotError)
    message, hresult = f"{about.get('message')} (recorded)", about.get("hresult")
    if issubclass(kind, errors.RapidShotDXGIError) and isinstance(hresult, int):
        return kind(message, hresult=hresult)
    return kind(message)


class ReplayDuplicator:
    """Delivers what a recording holds, by the rules of ``CaptureBackend``."""

    def __init__(self, player, device, timeout_ms: int = 10):
        self.player = player
        self.device = device
        self.timeout_ms = timeout_ms
        self.instance_id = next(_duplicator_ids)
        self.frame_serial = 0
        self.texture = None
        self.updated = False
        self._frame_acquired = False
        self.last_present_time = 0
        self.accumulated_frames = 0
        self.dirty_rects = None
        self.move_rects = None
        self.rects_coalesced = False
        self.protected_content_detected = False
        self.cursor_visible = False
        self.cursor = Cursor()
        self.last_error = ""
        self._surface = None            # the texture, kept for the next image
        self._described = None          # its width, height and format
        self._released = False

    # -- CaptureBackend ------------------------------------------------------

    def update_frame(self) -> bool:
        """``CaptureBackend.update_frame``."""
        self.release_frame()
        self.updated = False
        if self._released:
            return False
        try:
            return self._acquire_live() if self.player.recording.realtime else self._acquire_next()
        except _Damaged as error:
            self.last_error = str(error)
            raise _Ended(f"{self.player.devicename} is damaged after image {self.player.number}: {error}") from error

    def release_frame(self) -> None:
        """``CaptureBackend.release_frame``. Idempotent."""
        self.texture = None
        self._frame_acquired = False

    def release(self) -> None:
        """``CaptureBackend.release``. Idempotent."""
        self.release_frame()
        self._surface = self._described = None
        self._released = True

    # -- every image, one for each call ----------------------------------------

    def _acquire_next(self) -> bool:
        while True:
            self._check_the_end()
            kind, about, payload = self._take()
            if kind == _IMAGE:
                self._deliver([about], list(self.player.image.add(about, payload)))
                return True
            if kind == _ERROR:
                raise _recorded_error(about)

    def _take(self):
        """The next chunk, with sizes and the pointer already dealt with."""
        kind, about, payload = self.player.peek()
        if kind == _SIZE:
            geometry = _Geometry.read(about)
            if geometry.surface != self.player.image.geometry.surface:
                raise errors.RapidShotReinitError("the display has changed (recorded)")     # read again by update_desc()
            self.player.set_geometry(geometry)
            self._surface = None
        self.player.take()
        if kind == _POINTER:
            self.player.image.set_cursor(about)
            self._show_cursor()
        return kind, about, payload

    def _check_the_end(self) -> None:
        chunk = self.player.peek()
        if chunk is None or chunk[0] == _END:
            raise _Ended(f"{self.player.devicename} has ended after {self.player.number} images")

    # -- by the clock ------------------------------------------------------------

    def _acquire_live(self) -> bool:
        player = self.player
        if player.base is None:
            self._start_the_clock()
        deadline = player.now() + self.timeout_ms * 1000
        images, boxes = [], []
        while True:
            chunk = player.peek()
            kind, about = (None, {}) if chunk is None else chunk[:2]
            at = _whole(about["at"], -2**62, 2**62) if "at" in about else None
            if at is None or at <= player.now():
                # What came before the end, an error or another size is delivered first.
                if images and kind in (None, _END, _ERROR, _SIZE):
                    break
                self._check_the_end()
                kind, about, payload = self._take()
                if kind == _ERROR:
                    raise _recorded_error(about)
                if kind == _IMAGE:
                    images.append(about)
                    boxes += player.image.add(about, payload)
                self._frame_acquired = self._frame_acquired or kind == _POINTER
                continue
            if images or self._frame_acquired:
                break
            wait = min(at, deadline) - player.now()
            if wait <= 0:
                return True
            time.sleep(wait / 1e6)
        if images:
            self._deliver(images, boxes)
        return True

    def _start_the_clock(self) -> None:
        """The first image comes at once."""
        player = self.player
        while True:
            self._check_the_end()
            if player.peek()[0] == _IMAGE:
                player.base = _ticks()[0], _whole(player.peek()[1].get("at"), -2**62, 2**62)
                return
            kind, about, _ = self._take()
            if kind == _ERROR:
                raise _recorded_error(about)

    # -- an image ------------------------------------------------------------------

    def _deliver(self, images: List[dict], boxes) -> None:
        player = self.player
        geometry = player.image.geometry
        whole = [(0, 0, geometry.width, geometry.height)]
        dirty: Optional[list] = []
        moves: Optional[list] = []
        for about in images:
            dirty = self._joined(dirty, player.rects(about, "dirty", 4))
            moves = self._joined(moves, player.rects(about, "moves", 6))
        if len(images) > 1 and moves:
            # Of several images only the newest is here: what was moved may have been drawn on since.
            dirty, moves = None if dirty is None else dirty + [move[2:] for move in moves], []
        if not self.frame_serial and not player.size_is_new:
            # A second duplicator for the same screen, which knows nothing of the first.
            dirty, moves = None if dirty is None else whole, None if moves is None else []
        player.size_is_new = False
        newest = images[-1]
        self._upload(whole if len(images) > 8 else boxes)
        steps = [_whole(about.get("step"), 1, 2**31) for about in images]
        self.frame_serial += 1 + sum(steps) - len(steps)
        self.accumulated_frames = sum(_whole(about.get("updates"), 0, 2**31) for about in images)
        self.dirty_rects, self.move_rects = dirty, moves
        self.rects_coalesced = any(about.get("coalesced") for about in images)
        self.protected_content_detected = bool(newest.get("protected"))
        shown = newest.get("shown")
        self.last_present_time = player.ticks(newest["at"] if shown is None else _whole(shown, -2**62, 2**62))
        self._show_cursor()
        player.number += len(images)
        self.texture = self._surface
        self.updated = self._frame_acquired = True

    @staticmethod
    def _joined(rects, more):
        return None if rects is None or more is None else rects + more

    def _upload(self, boxes) -> None:
        image = self.player.image
        height, width = image.pixels.shape
        if self._surface is None or self._described != (width, height, image.format):
            desc = D3D11_TEXTURE2D_DESC()
            desc.Width, desc.Height, desc.Format = width, height, image.format
            desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1
            desc.Usage, desc.BindFlags = D3D11_USAGE_DEFAULT, _BIND_AS_WINDOWS_DOES
            desc.MiscFlags = _SHARED_AS_WINDOWS_DOES
            surface = ctypes.POINTER(ID3D11Texture2D)()
            self.device.device.CreateTexture2D(ctypes.byref(desc), None, ctypes.byref(surface))
            if self._described is not None:
                # Converters know a surface by its address, and that may come back.
                self.instance_id = next(_duplicator_ids)
            self._surface, self._described = surface, (width, height, image.format)
            boxes = [(0, 0, width, height)]
        row = width * image.pixels.itemsize
        for left, top, right, bottom in boxes:
            box = D3D11_BOX(left=left, top=top, right=right, bottom=bottom, front=0, back=1)
            address = image.pixels.ctypes.data + top * row + left * image.pixels.itemsize
            self.device.im_context.UpdateSubresource(self._surface, 0, ctypes.byref(box), address, row, 0)

    def _show_cursor(self) -> None:
        state = self.player.image.cursor
        if state is None:
            return
        cursor = Cursor()
        self.cursor_visible = cursor.PointerPositionInfo.Visible = state["visible"]
        if state["position"] is not None:
            cursor.PointerPositionInfo.Position.x, cursor.PointerPositionInfo.Position.y = state["position"]
        if state["shape"] is not None:
            about = cursor.PointerShapeInfo
            about.Type, about.Width, about.Height, about.Pitch, about.HotSpot.x, about.HotSpot.y = state["about"]
            cursor.Shape = state["shape"]
        self.cursor = cursor

    def __repr__(self) -> str:
        return f"<ReplayDuplicator id={self.instance_id} of {self.player.devicename}>"
