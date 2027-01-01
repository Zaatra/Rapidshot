"""`PictureCheck` — is this frame the same picture as the last one? (ROADMAP § 7.7)."""

from __future__ import annotations

from typing import Optional, Tuple

from . import native
from .util.errors import NativeExtensionError, RapidShotDeviceError

__all__ = ["PictureCheck"]

_NATIVE_SINCE = "0.10.0"


class PictureCheck:
    """Tells whether a frame shows anything new, before you convert or encode it.

    Windows can deliver frame after frame of the same picture: a window that is left out of
    the capture makes one each time it repaints, for example, and :attr:`Frame.dirty_rects
    <rapidshot.Frame.dirty_rects>` marks an area where nothing changed. ::

        check = rapidshot.PictureCheck()
        while streaming:
            frame = camera.grab_frame()
            if frame is None:
                continue
            with frame:
                if check.changed(frame):
                    send(encoder.encode(frame).data)

    The comparison is exact, one bit of one pixel is a change, and it runs on the GPU. The
    mouse pointer is in the picture only with ``create(cursor=True)``; without, see
    :attr:`Frame.cursor <rapidshot.Frame.cursor>`.

    On an Intel GPU an unchanged picture takes 0.5 ms at 1080p and 1.3 ms at 4K, a changed
    one 0.9 and 2.6. It costs nothing until the first :meth:`changed`, which makes a copy of
    the picture, 8 MB at 1080p. Use one for each camera, on the thread that takes the frames. Needs
    rapidshot-native 0.10.0.
    """

    @native.raises_ours
    def __init__(self) -> None:
        ext = native.require()
        if not hasattr(ext, "PictureCheck"):
            installed = native.extension_version() or "an unknown version"
            raise NativeExtensionError(
                f"PictureCheck requires rapidshot-native >= {_NATIVE_SINCE}; the installed extension "
                f"is {installed}. Upgrade it, or rebuild it if you build it yourself.")
        self._device_lost = ext.DeviceLost
        self._impl = ext.PictureCheck()
        self._light = None

    @native.raises_ours
    def changed(self, frame, crop: Optional[Tuple[int, int, int, int]] = None) -> bool:
        """Whether ``frame`` differs from the one given last time.

        The first frame is a change. So is the first after another camera, size, rotation,
        ``crop``, GPU or HDR setting, after :meth:`forget`, and after an error.

        Args:
            frame: a live frame of :meth:`ScreenCapture.grab_frame
                <rapidshot.ScreenCapture.grab_frame>`, not of a :class:`SharedFrameBus`.
            crop: ``(left, top, right, bottom)`` in frame coordinates: only a change in
                there counts. By default the whole frame, which for a camera with a region
                is that region.

        Raises:
            RapidShotDeviceError: the GPU was reset. Go on with the next frame of the camera.
        """
        try:
            # The same numbers look different when Windows' SDR brightness has moved.
            light = (getattr(frame, "color_space", None), getattr(frame, "sdr_white_nits", None))
            if light != self._light:
                self._impl.forget()
            self._light = light
            if crop is not None:
                crop = native._validate_crop(frame, crop, True)
            return self._impl.changed(
                native._texture_address(frame), source_id=getattr(frame, "source_id", 0),
                crop=native._texture_crop(frame, crop, True),
                rotation=getattr(frame, "rotation_angle", 0))
        except self._device_lost as error:
            self._impl.forget()
            raise RapidShotDeviceError(f"the GPU was lost while comparing pictures: {error}") from error
        except Exception:
            self._impl.forget()
            raise

    def forget(self) -> None:
        """Make the next frame a change, whatever it shows, for example because the last one
        did not reach its receiver. Also frees the copy."""
        self._impl.forget()
