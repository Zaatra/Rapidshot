"""Where a tensor's pixels are on the screen (ROADMAP § 7.7, 2.11).

A model answers in the pixels of the image it was given. Between that image and
the screen are the letterbox or stretch, the crop, the camera's region, the
rotation of the display, and where the display or the window is on the desktop.
:class:`TensorGeometry` holds all of it for one region of one conversion, so
that nobody has to undo it by hand.

Plain arithmetic, with no GPU and no Windows in it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Tuple

import numpy as np

from rapidshot.util.errors import StateError

__all__ = ["TensorGeometry"]

Rect = Tuple[int, int, int, int]


class Surface(NamedTuple):
    """A captured texture on the desktop: the desktop position of the upper left
    corner of what it shows, its own size, and the rotation of the display. A
    rotated display's texture is stored unrotated."""

    left: int
    top: int
    width: int
    height: int
    rotation: int = 0

    def upright(self) -> Surface:
        """The same place, for a texture that has been turned."""
        size = (self.height, self.width) if self.rotation in (90, 270) else (self.width, self.height)
        return Surface(self.left, self.top, *size)


def letterbox_target(source: Tuple[int, int], size: Tuple[int, int]) -> Rect:
    """``(x, y, width, height)`` of a ``source``-sized image in a ``size``-sized
    output: as large as fits, and in the middle.

    Rounded as Ultralytics rounds it, so that a model trained with its
    letterboxing gets the padding it is used to: of an odd number of padding
    pixels, the extra one goes to the right or the bottom.
    """
    scale = min(size[0] / source[0], size[1] / source[1])
    width = min(size[0], max(1, round(source[0] * scale)))
    height = min(size[1], max(1, round(source[1] * scale)))
    return (round((size[0] - width) / 2 - 0.1), round((size[1] - height) / 2 - 0.1), width, height)


@dataclass(frozen=True)
class TensorGeometry:
    """How one region of the screen lies in a tensor.

    Immutable, and independent of the tensor: keep it when the model's answer
    comes after the next frame was converted. From :attr:`GpuTensor.geometry`.
    """

    #: ``(width, height)`` of the tensor's image.
    size: Tuple[int, int]
    #: ``(left, top, right, bottom)`` the picture fills in the tensor. Outside
    #: it is padding.
    content: Rect
    #: ``(left, top, right, bottom)`` that was converted, in pixels of the
    #: display or window.
    source: Rect
    #: Where the surface is on the desktop, or ``None`` if the frame did not say.
    surface: Optional[Surface] = None

    @property
    def scale(self) -> Tuple[float, float]:
        """Tensor pixels per screen pixel, across and down. The two differ
        slightly in a letterbox, because the picture is a whole number of pixels."""
        c, s = self.content, self.source
        return (c[2] - c[0]) / (s[2] - s[0]), (c[3] - c[1]) / (s[3] - s[1])

    @property
    def padding(self) -> Rect:
        """Pixels of padding ``(left, top, right, bottom)`` of the picture."""
        c = self.content
        return c[0], c[1], self.size[0] - c[2], self.size[1] - c[3]

    def to_screen(self, boxes: Any, *, clip: bool = True) -> Any:
        """Boxes in tensor pixels to boxes on the desktop. See
        :meth:`GpuTensor.to_screen`, which calls this."""
        if self.surface is None:
            raise StateError(
                "this frame does not say where on the desktop it was captured, so boxes "
                "cannot be mapped to the screen. Frames from ScreenCapture.grab_frame() do, "
                "except of a minimised window")
        out, limit = _float_copy(boxes)
        x_scale, y_scale = self.scale
        left, top, right, bottom = self.source

        def x_of(value):
            value = (value - self.content[0]) / x_scale + left
            return limit(value, left, right) if clip else value

        def y_of(value):
            value = (value - self.content[1]) / y_scale + top
            return limit(value, top, bottom) if clip else value

        x1, y1, x2, y2 = x_of(out[..., 0]), y_of(out[..., 1]), x_of(out[..., 2]), y_of(out[..., 3])
        # The inverse of ScreenCapture.region_to_memory_region().
        surface = self.surface
        width, height = surface.width, surface.height
        if surface.rotation == 90:
            x1, y1, x2, y2 = height - y2, x1, height - y1, x2
        elif surface.rotation == 180:
            x1, y1, x2, y2 = width - x2, height - y2, width - x1, height - y1
        elif surface.rotation == 270:
            x1, y1, x2, y2 = y1, width - x2, y2, width - x1
        out[..., 0], out[..., 1] = x1 + surface.left, y1 + surface.top
        out[..., 2], out[..., 3] = x2 + surface.left, y2 + surface.top
        return out


def _float_copy(boxes: Any):
    """``(copy, limit)``: a copy that can hold screen coordinates, of the same
    library and on the same device, and that library's clip function.

    Half precision cannot: above 2048 it holds only even numbers, above 4096
    only multiples of four.
    """
    library = type(boxes).__module__.partition(".")[0]
    if library == "torch":
        out = boxes.clone() if boxes.is_floating_point() and boxes.element_size() >= 4 else boxes.float()

        def limit(value, low, high):
            return value.clamp(low, high)
    else:
        if library == "cupy":
            import cupy as xp
        else:
            xp = np
        array = xp.asarray(boxes)
        if array.size == 0 and array.ndim == 1:
            array = array.reshape(0, 4)      # An empty list: nothing was found
        dtype = array.dtype if array.dtype.kind == "f" and array.dtype.itemsize >= 4 else (
            np.float32 if array.dtype.kind == "f" else np.float64)
        out, limit = array.astype(dtype), xp.clip
    if out.ndim < 1 or out.shape[-1] < 4:
        raise ValueError(
            "boxes must be (left, top, right, bottom) in the last dimension, which may go "
            f"on with other columns; got shape {tuple(out.shape)}")
    return out, limit
