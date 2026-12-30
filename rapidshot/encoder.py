"""`Encoder` — captured frames to H.264 or HEVC, on the GPU they are on (ROADMAP § 7.7).

::

    encoder = rapidshot.Encoder("hevc", bitrate=8_000_000)
    with encoder:
        while streaming:
            frame = camera.grab_frame()
            if frame is not None:
                send(encoder.encode(frame, release=True).data)

The picture is converted to NV12 and encoded without leaving the GPU. Nothing but the packet is read back.

- **One frame in, one packet out, at once.** No frame is held back for the next,
  so there is nothing to flush either.
- **Any packet can be lost up to the next keyframe.** Ask for one with
  :meth:`Encoder.request_keyframe` when somebody joins or data went missing. Each
  carries its parameter sets, so a decoder can start there.
- **It goes on by itself** after a change of size, GPU or display, with a keyframe
  in a stream of the new size.

Intel GPUs encode through oneVPL, from the 11th generation Core on, and NVIDIA GPUs
through NVENC, from driver 471.41 on. The GPU that captured the frame decides which.
Elsewhere :class:`EncoderUnavailable` says why; README has the way through PyAV. This
is an encoder and not a recorder: putting packets into a file is a muxer's work.
"""

from __future__ import annotations

import math
import threading
from typing import Any, NamedTuple, Optional, Tuple

from . import converter as _converter
from . import native
from .util.errors import RapidShotDeviceError

__all__ = ["Encoder", "EncodedPacket", "EncoderUnavailable"]

#: The native release with the encoder. Not in native.py's tables, which set the
#: version everybody has to install.
_NATIVE_SINCE = "0.9.0"
_CODECS = ("h264", "hevc")
#: What the native side counts bits in: 32 bits, in thousands.
_BITRATES = (1000, 4_000_000_000)


class EncoderUnavailable(RuntimeError):
    """This GPU, its driver or this picture size cannot be encoded here.

    Trying again does not help; another path, such as PyAV, may."""


class EncodedPacket(NamedTuple):
    """One encoded frame."""

    #: Annex B: NAL units with start codes, as ``ffplay``, FFmpeg and WebRTC take them.
    data: bytes
    #: Whether a decoder can start here.
    keyframe: bool
    #: :attr:`Frame.timestamp <rapidshot.Frame.timestamp>` of the picture, in seconds.
    timestamp: float


class Encoder:
    """H.264 or HEVC packets from captured frames, without a copy to the CPU.

    Args:
        codec: ``"h264"``, which everything plays, or ``"hevc"``, which is faster
            here and better at the same bitrate.
        bitrate: the most bits a second, at ``fps`` frames a second. A screen where
            little happens takes far less. Can be changed at any time:
            :attr:`bitrate`.
        fps: how many frames a second you expect to encode. It spreads the bitrate
            and is written into the stream; it does not pace anything. With fewer
            frames than that, the stream is smaller in proportion.
        keyframe_interval: seconds between keyframes, measured by when the frames
            were captured. ``None`` for none after the first but those you ask
            for, which suits a live connection.
        size: ``(width, height)`` of the video, both even. By default that of the
            picture, less a last odd row or column, and a new stream begins when
            it changes. With a fixed size every picture is resized to it.
        **options: for the :class:`GpuConverter` in front: ``crop``, ``fit``,
            ``pad_color``, ``sampling``, ``matrix``, ``full_range``, ``tone_map``.
            An HDR desktop is tone mapped to SDR (``"auto"``) unless you say
            otherwise.

    The encoder opens with the first frame, which says what GPU to use and takes
    about 0.15 s. Use it from one thread at a time; :attr:`bitrate`,
    :meth:`request_keyframe` and :meth:`close` may be used from any other
    meanwhile.
    """

    def __init__(self, codec: str = "h264", *, bitrate: int = 8_000_000, fps: float = 60,
                 keyframe_interval: Optional[float] = 2.0,
                 size: Optional[Tuple[int, int]] = None, **options: Any) -> None:
        if codec not in _CODECS:
            raise ValueError(f"codec must be one of {_CODECS}, got {codec!r}")
        if not _is_number(fps) or not 1 <= fps <= 1000:
            raise ValueError(f"fps must be a number from 1 to 1000, got {fps!r}")
        if keyframe_interval is not None and not (
                _is_number(keyframe_interval) and keyframe_interval > 0):
            raise ValueError(
                f"keyframe_interval must be positive seconds or None, got {keyframe_interval!r}")
        if size is not None:
            size = (int(size[0]), int(size[1]))
            if min(size) < 2 or size[0] % 2 or size[1] % 2:
                raise ValueError(f"size must be even and at least 2x2, got {size}")
        for name in ("pixel_format", "output", "batch", "dtype", "layout", "normalize"):
            if name in options:
                raise TypeError(f"{name} is not the caller's to choose: the encoder reads NV12")
        self._ext = _native_encoder()
        self._codec, self._fps, self._size = codec, float(fps), size
        self._bitrate = _checked_bitrate(bitrate)
        self._interval = keyframe_interval
        self._options = {"tone_map": "auto", **options}

        self._lock = threading.Lock()       # held by encode() and close()
        self._closed = False
        self._wants_keyframe = threading.Event()
        self._converter: Optional[_converter.GpuConverter] = None
        self._impl = None
        self._opened_for: tuple = ()        # size and source of the picture
        self._applied_bitrate = 0
        self._last_keyframe = -math.inf     # timestamp of its frame
        self._last_timestamp = 0.0          # of the picture in the converter
        self._packets = self._restarts = 0

    # -- encoding ---------------------------------------------------------

    def encode(self, frame, *, release: bool = False) -> EncodedPacket:
        """Encode one live frame, and return its packet.

        From ``grab_frame()`` or a reader of ``camera.share()``. Everything is done
        with the frame when this returns; other Python threads run meanwhile.

        Args:
            release: Give the frame back as soon as it is converted, and in any case
                before this returns or raises. Say so if nothing else needs the frame:
                capture goes on during the encoding, where a frame held for longer
                than a refresh costs the next one (63 against 133 frames a second at
                2560x1600 on a 165 Hz display).

        Raises:
            EncoderUnavailable: This GPU, driver or size cannot do it.
            RapidShotDeviceError: The GPU device was lost, by a driver crash or an
                update. This frame has no packet. Release it and go on with the
                next: the encoder starts again by itself.
            RuntimeError: The encoder is closed, or something else failed.
        """
        try:
            return self._locked(self._encode, frame, release)
        finally:
            if release:
                frame.release()

    def encode_again(self) -> Optional[EncodedPacket]:
        """Encode the last picture once more; ``None`` if there is none.

        A screen where nothing changes gives no frames, so a keyframe asked for by
        somebody who joins would wait for the next change. After
        :meth:`request_keyframe` this is that keyframe. The packet has the timestamp
        of the picture, which it shares with the one before it. A reader from
        :meth:`bus.encode() <rapidshot.SharedFrameBus.encode>` does this by itself.

        Raises:
            As :meth:`encode`.
        """
        return self._locked(self._encode_converted, self._last_timestamp)

    def _locked(self, encode, *args) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("this Encoder is closed")
            try:
                return encode(*args)
            except self._ext.DeviceLost as error:
                self._let_go()
                raise RapidShotDeviceError(f"The GPU device was lost while encoding: {error}") from error
            except self._ext.EncoderUnsupported as error:
                self._let_go()
                raise EncoderUnavailable(
                    f"cannot encode this on the GPU: {error}. GpuConverter(pixel_format='nv12') and "
                    "PyAV reach other encoders; see README, 'Hardware encoding'.") from error

    def _encode(self, frame, release: bool) -> EncodedPacket:
        source = getattr(frame, "source_id", None)
        shape = (frame.width, frame.height)
        if self._impl is not None and self._size is None and shape != self._opened_for[0]:
            self._let_go()
        if self._impl is None:
            self._open(frame, shape, source)
        try:
            self._converter.process(frame)
        except RuntimeError:
            # As in tensor_stream.py: only a frame from another duplicator is a
            # reason to start again. It may be on another GPU, or the old one's
            # device may be gone.
            if source == self._opened_for[1]:
                raise
            self._let_go()
            self._open(frame, shape, source)
            self._converter.process(frame)

        timestamp = self._last_timestamp = frame.timestamp
        if release:
            frame.release()
        return self._encode_converted(timestamp)

    def _encode_converted(self, timestamp: float) -> Optional[EncodedPacket]:
        """What the converter wrote last."""
        if self._impl is None:
            return None
        bitrate = self._bitrate
        if bitrate != self._applied_bitrate:
            self._impl.set_bitrate(bitrate)
            self._applied_bitrate = bitrate
        # Taken before encoding: a request made meanwhile is for the next frame.
        wanted = self._wants_keyframe.is_set()
        self._wants_keyframe.clear()
        due = self._interval is not None and not (
            0 <= timestamp - self._last_keyframe < self._interval)
        try:
            data, keyframe = self._impl.encode(wanted or due)
        except BaseException:
            if wanted:
                self._wants_keyframe.set()
            raise
        if keyframe:
            self._last_keyframe = timestamp
        self._packets += 1
        return EncodedPacket(data, keyframe, timestamp)

    def _open(self, frame, shape: Tuple[int, int], source) -> None:
        options = dict(self._options)
        size = self._size
        if size is None:
            left, top, right, bottom = options.get("crop") or (0, 0) + shape
            size = ((right - left) & ~1, (bottom - top) & ~1)
            if min(size) < 2:
                raise ValueError(f"a picture of {right - left}x{bottom - top} is too small to encode")
            # Without its last odd row or column, rather than resized by one pixel.
            options["crop"] = (left, top, left + size[0], top + size[1])
        converter = _converter.GpuConverter(
            frame, size, pixel_format="nv12", output="texture", **options)
        bitrate = self._bitrate
        self._impl = self._ext.VideoEncoder(
            converter.output_texture_address, self._codec, fps=self._fps, bitrate=bitrate,
            matrix=converter.matrix, full_range=converter.full_range)
        self._converter = converter
        self._applied_bitrate = bitrate
        self._opened_for = (shape, source)
        self._last_keyframe = -math.inf
        if self._packets:
            self._restarts += 1

    def _let_go(self) -> None:
        """Of the GPU objects: Windows makes no new device on a GPU while anything
        holds the lost one."""
        impl, self._impl = self._impl, None
        converter, self._converter = self._converter, None
        if impl is not None:
            impl.close()
        if converter is not None:
            converter._let_go_of_lost_device()

    # -- control, from any thread -----------------------------------------

    @property
    def bitrate(self) -> int:
        """The most bits a second. Set it to change it from the next frame on; that
        takes no keyframe."""
        return self._bitrate

    @bitrate.setter
    def bitrate(self, value: int) -> None:
        self._bitrate = _checked_bitrate(value)

    def request_keyframe(self) -> None:
        """Make the next frame a keyframe. Several requests before it are one."""
        self._wants_keyframe.set()

    def close(self) -> None:
        """Free the encoder, once a frame being encoded is done. Nothing is left in
        it. Idempotent."""
        self._closed = True
        with self._lock:
            self._let_go()

    def __enter__(self) -> "Encoder":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- description ------------------------------------------------------

    @property
    def codec(self) -> str:
        return self._codec

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def size(self) -> Optional[Tuple[int, int]]:
        """``(width, height)`` of the video; ``None`` before the first frame if none
        was given."""
        converter = self._converter
        return self._size if converter is None else (converter.out_width, converter.out_height)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def packets(self) -> int:
        """Frames encoded so far."""
        return self._packets

    @property
    def restarts(self) -> int:
        """Times a new stream was begun, after a change of size or GPU or a lost
        device. A muxer that wrote the old one's parameters needs a new file."""
        return self._restarts

    def __repr__(self) -> str:
        size = self.size
        shape = f" {size[0]}x{size[1]}" if size else ""
        return (f"<Encoder {self._codec}{shape} {self._bitrate / 1e6:g} Mbit/s "
                f"{'closed' if self._closed else f'{self._packets} packets'}>")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _checked_bitrate(value: Any) -> int:
    low, high = _BITRATES
    if not _is_number(value) or not low <= value <= high:
        raise ValueError(f"bitrate must be {low} to {high} bits a second, got {value!r}")
    return int(value)


def _native_encoder():
    ext = native.require()
    if not hasattr(ext, "VideoEncoder"):
        installed = native.extension_version() or "an unknown version"
        raise RuntimeError(
            f"Encoder requires rapidshot-native >= {_NATIVE_SINCE}; the installed extension is "
            f"{installed}. Upgrade it, or rebuild it if you build it yourself.")
    return ext
