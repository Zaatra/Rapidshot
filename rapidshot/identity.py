"""Which capture an image came from.

Pixels do not say when they were taken, whether the caller has seen them before,
or how many images went by in between. A :class:`FrameId` does, and every way of
capturing gives one, so results from different calls can be matched up.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FrameId"]


@dataclass(frozen=True)
class FrameId:
    """The identity of one captured image. Equal ids are the same image.

    Attributes:
        camera: Which camera, as a number unique in this process. Compare the
            other fields only between ids of one camera.
        sequence: 1 for the first image Windows delivered to the camera, and one
            more for each after it, whichever call took it. It keeps counting
            across ``stop()``, ``start()`` and recoveries. Two ids whose
            sequences are ``n`` apart have ``n - 1`` captured images between
            them that this reader did not get. Screen updates Windows merged
            before delivering them are not counted.
        generation: ``camera.generation`` when it was captured. A different one
            means capture was interrupted in between, and that the size,
            rotation or format may have changed.
        timestamp_qpc: When Windows presented it, in QPC ticks, or 0 if it did
            not say. The same clock as :attr:`rapidshot.frame.Frame.timestamp_qpc`.
    """

    camera: int
    sequence: int
    generation: int
    timestamp_qpc: int
