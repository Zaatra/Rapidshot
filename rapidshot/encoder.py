"""`Encoder` — captured frames to H.264, HEVC or AV1, on the GPU they are on (ROADMAP § 7.7).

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
Where that is missing, as on older Intel GPUs and AMD's, it is what the GPU's driver gives
to Windows, and last Microsoft's own H.264 encoder on the CPU, both from
rapidshot-native 0.10.0 on; see README, "Hardware encoding", for how they differ.
AV1 is for Intel GPUs that encode it, and never goes to another encoder.
:attr:`Encoder.chosen` says which it was, and :class:`EncoderUnavailable` why there is
none. This is an encoder and not a recorder: putting packets into a file is a muxer's
work.

The environment variable ``RAPIDSHOT_ENCODER`` set to ``maker``, ``windows`` or
``software`` allows only that kind, to try one out. ``RAPIDSHOT_CONVERTER`` set to
``d3d11`` or ``d3d12`` does the same for the converter in front of it.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Dict, NamedTuple, Optional, Tuple

from . import converter as _converter
from . import native
from .util.errors import (
    NativeExtensionError, RapidShotDeviceError, StateError, TryAgainError, UnavailableError,
)

logger = logging.getLogger("rapidshot.encoder")

__all__ = ["Encoder", "EncodedPacket", "EncoderChoice", "EncoderTimeout", "EncoderUnavailable"]

#: The native release with the encoder. Not in native.py's tables, which set the
#: version everybody has to install.
_NATIVE_SINCE = "0.9.0"
#: The one with ``timeout=`` and :attr:`Encoder.chosen`.
_CHOICE_SINCE = "0.10.0"
#: The one with ``quantiser=``.
_QUANTISER_SINCE = "0.10.0"
_CODECS = ("h264", "hevc", "av1")
#: The one with ``"av1"`` and ``finest_quantiser=``.
_AV1_SINCE = "0.10.0"
#: What the native side counts bits in: 32 bits, in thousands.
_BITRATES = (1000, 4_000_000_000)
_PRESETS = ("fast", "balanced", "quality")
#: What ``RAPIDSHOT_ENCODER`` may ask for, instead of the best that opens.
_KINDS = ("maker", "windows", "software")
_DEFAULT_BITRATE = 8_000_000
#: From the finest to the coarsest. A number does not mean the same in AV1.
_QUANTISERS = {"h264": (1, 51), "hevc": (1, 51), "av1": (1, 255)}


class EncoderUnavailable(UnavailableError, RuntimeError):
    """This GPU, its driver or this picture size cannot be encoded here.

    Trying again does not help; another path, such as PyAV, may."""


class EncoderTimeout(TryAgainError, RuntimeError):
    """The GPU did not encode this frame within ``timeout=``.

    The frame has no packet. Go on with the next one, which becomes a keyframe, or call
    :meth:`Encoder.encode_again` if the screen stands still."""


class EncoderChoice(NamedTuple):
    """The encoder that was opened, for logs and bug reports."""

    #: ``"oneVPL, low power"``, ``"oneVPL"``, ``"NVENC"``, ``"Media Foundation"`` for the
    #: GPU's encoder through Windows, or ``"Media Foundation, on the CPU"``.
    engine: str
    gpu: str
    #: As the driver took them, by name. The names depend on the engine.
    settings: Dict[str, str]
    #: What would have been better, with the reason each was not used: engines, and
    #: ``"Direct3D 12"`` for converting the picture.
    refused: Dict[str, str]


class _VideoProcessor:
    """What Encoder uses of a GpuConverter, for a GPU or Windows without the Direct3D 12
    it needs. The colours are always BT.709, limited range."""

    matrix, full_range = "bt709", False

    def __init__(self, ext, frame, size: Tuple[int, int], options: Dict[str, Any], instead_of: str) -> None:
        if not hasattr(ext, "VideoProcessor"):
            raise _too_old("RAPIDSHOT_CONVERTER=d3d11", _CHOICE_SINCE)
        same = {"tone_map": ("auto", "none"), "fit": ("stretch",), "matrix": ("bt709",),
                "full_range": (False,), "sampling": ("bilinear",), "pad_color": (None,)}
        for name, value in options.items():
            if name != "crop" and value not in same.get(name, ()):
                raise ValueError(f"{name}={value!r} needs Direct3D 12")
        self.instead_of = instead_of
        self.out_width, self.out_height = size
        crop = options.get("crop")
        self._crop = None if crop is None else native._validate_crop(frame, crop, True)
        self._impl = ext.VideoProcessor(native._texture_address(frame), *size)
        self.output_texture_address = self._impl.output_texture_address

    def process(self, frame) -> None:
        if self._crop is not None:
            native._validate_crop(frame, self._crop, True)
        self._impl.process(
            native._texture_address(frame), crop=native._texture_crop(frame, self._crop, True),
            rotation=getattr(frame, "rotation_angle", 0))

    def _let_go_of_lost_device(self) -> None:
        self._impl = None


class EncodedPacket(NamedTuple):
    """One encoded frame."""

    #: H.264 and HEVC: Annex B, NAL units with start codes, as ``ffplay``, FFmpeg and WebRTC
    #: take them. AV1: one temporal unit, as FFmpeg's ``obu`` format and WebRTC take them.
    data: bytes
    #: Whether a decoder can start here.
    keyframe: bool
    #: :attr:`Frame.timestamp <rapidshot.Frame.timestamp>` of the picture, in seconds.
    timestamp: float


class Encoder:
    """H.264, HEVC or AV1 packets from captured frames, without a copy to the CPU.

    Args:
        codec: ``"h264"``, which everything plays, ``"hevc"``, which is faster
            here and better at the same bitrate, or ``"av1"``, which is
            finer than H.264 where the screen moves. AV1 is encoded on Intel GPUs from the Core Ultra on, and on Arc;
            anywhere else it raises :class:`EncoderUnavailable`. It needs rapidshot-native
            0.10.0.
        bitrate: the most bits a second, at ``fps`` frames a second. A screen where
            little happens takes far less. 8,000,000 unless given. Can be changed at any
            time: :attr:`bitrate`. Microsoft's encoder on the CPU goes over it: scrolling
            text took 1.4 Mbit/s of 1, and full-screen motion never less than 7.
        quantiser: instead of a bitrate, how coarse each picture is (QP), from 1, the
            finest, to 51, or to 255 for AV1, whose numbers mean something else. In H.264 and
            HEVC, text is clean at about 20 and readable at 35. A packet is
            as large as that takes, so **nothing limits the data rate**: for a program
            that watches its connection and sets :attr:`quantiser` for each picture.
            H.264 is High profile then, not Main. On the CPU, 12 is the finest. Needs
            rapidshot-native 0.10.0.
        preset: ``"fast"``, ``"balanced"`` or ``"quality"``: the least time for a frame, or
            the best picture for the bytes. On an Intel GPU ``"quality"`` took 1.7 ms more
            at 1080p and 6 ms more at 4K, for up to 14% fewer bytes and up to 1 dB more.
            By default ``"fast"`` with a bitrate and ``"quality"`` with a quantiser, where
            4K takes 30 ms a frame: choose ``"fast"`` if that is too long. For AV1 it is
            ``"balanced"``, 8 ms at 1080p and 24 at 4K, where ``"fast"`` takes 17. Needs
            rapidshot-native 0.10.0.
        buffer: how far the packets may run ahead of ``bitrate``, as the seconds it takes
            to catch up. With less, a video on a connection that carries just the bitrate
            is less late, and a new picture is coarser at first and for longer. 0.5 suits
            remote control of a moving screen; for reading, leave it alone. By default 2 s
            on Intel GPUs and 1 s on NVIDIA's. On Intel GPUs it is that long at the
            bitrate given here, and at a quarter of it four times as long. On the CPU it
            is never less than 4 MB. Needs rapidshot-native 0.10.0.
        finest_quantiser: with a bitrate, never spend bytes on a finer picture than this
            quantiser gives. AV1 at 8 Mbit/s with 60 sent half as much for scrolling text and
            was 5 ms behind instead of 102, with no difference to see. On Intel GPUs through oneVPL
            only; elsewhere it does nothing, and is missing from ``chosen.settings``. Needs
            rapidshot-native 0.10.0.
        fps: how many frames a second you expect to encode. It spreads the bitrate
            and is written into the stream; it does not pace anything. With fewer
            frames than that, the stream is smaller in proportion.
        keyframe_interval: seconds between keyframes, measured by when the frames
            were captured. ``None`` for none after the first but those you ask
            for, which suits a live connection.
        size: ``(width, height)`` of the video, both even. By default that of the
            picture, less a last odd row or column, and a new stream begins when
            it changes. With a fixed size every picture is resized to it.
        timeout: seconds :meth:`encode` may wait for the GPU, before it raises
            :class:`EncoderTimeout`. Make it several times what a frame takes: with
            less, no frame is ever ready in time. By default, a GPU that takes 10 s
            is treated as lost. Needs rapidshot-native 0.10.0.
        **options: for the :class:`GpuConverter` in front: ``crop``, ``fit``,
            ``pad_color``, ``sampling``, ``matrix``, ``full_range``, ``tone_map``.
            An HDR desktop is tone mapped to SDR (``"auto"``) unless you say
            otherwise. Where Direct3D 12 cannot do it, the GPU's video processor
            converts instead, which takes ``crop`` only, from an SDR display. Needs
            rapidshot-native 0.10.0.

    The encoder opens with the first frame, which says what GPU to use and takes
    0.15 to 0.4 s. Use it from one thread at a time; :attr:`bitrate`,
    :meth:`request_keyframe` and :meth:`close` may be used from any other
    meanwhile.
    """

    def __init__(self, codec: str = "h264", *, bitrate: Optional[int] = None, fps: float = 60,
                 keyframe_interval: Optional[float] = 2.0,
                 size: Optional[Tuple[int, int]] = None, timeout: Optional[float] = None,
                 quantiser: Optional[int] = None, preset: Optional[str] = None,
                 buffer: Optional[float] = None, finest_quantiser: Optional[int] = None,
                 **options: Any) -> None:
        if codec not in _CODECS:
            raise ValueError(f"codec must be one of {_CODECS}, got {codec!r}")
        if bitrate is not None and quantiser is not None:
            raise ValueError("give a bitrate or a quantiser, not both")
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
        if timeout is not None and not (_is_number(timeout) and 0 < timeout <= 10):
            raise ValueError(f"timeout must be more than 0 and at most 10 seconds, or None, got {timeout!r}")
        if preset is not None and preset not in _PRESETS:
            raise ValueError(f"preset must be one of {_PRESETS}, got {preset!r}")
        if buffer is not None and quantiser is not None:
            raise ValueError("buffer goes with a bitrate, not with a quantiser")
        if buffer is not None and not (_is_number(buffer) and 0.05 <= buffer <= 10):
            raise ValueError(f"buffer must be 0.05 to 10 seconds, or None, got {buffer!r}")
        if finest_quantiser is not None:
            if quantiser is not None:
                raise ValueError("finest_quantiser goes with a bitrate, not with a quantiser")
            _checked_quantiser(finest_quantiser, codec, "finest_quantiser")
        for name in ("pixel_format", "output", "batch", "dtype", "layout", "normalize"):
            if name in options:
                raise TypeError(f"{name} is not the caller's to choose: the encoder reads NV12")
        self._ext = _native_encoder()
        for name, value in (("timeout", timeout), ("preset", preset), ("buffer", buffer),
                            ("finest_quantiser", finest_quantiser)):
            if value is not None and not hasattr(self._ext, "EncodeTimeout"):
                raise _too_old(f"Encoder({name}=...)", _CHOICE_SINCE)
        if codec == "av1" and not hasattr(self._ext, "EncodeTimeout"):
            raise _too_old("Encoder('av1')", _AV1_SINCE)
        #: What the native side gets only if it was given, for 0.9.0 does not know it.
        self._extra = {name: value for name, value in (
            ("timeout", timeout), ("preset", preset), ("buffer", buffer),
            ("finest", finest_quantiser)) if value is not None}
        kind = os.environ.get("RAPIDSHOT_ENCODER", "").strip().lower()
        if kind:
            if kind not in _KINDS:
                raise ValueError(f"RAPIDSHOT_ENCODER must be one of {_KINDS}, got {kind!r}")
            if not hasattr(self._ext, "EncodeTimeout"):
                raise _too_old("RAPIDSHOT_ENCODER", _CHOICE_SINCE)
            self._extra["only"] = kind
        self._by_quantiser = quantiser is not None
        if self._by_quantiser and not hasattr(self._ext.VideoEncoder, "set_quantiser"):
            raise _too_old("Encoder(quantiser=...)", _QUANTISER_SINCE)
        self._codec, self._fps, self._size = codec, float(fps), size
        #: Bits a second or a quantiser, as the encoder was made for.
        self._rate = (_checked_quantiser(quantiser, codec) if self._by_quantiser
                      else _checked_bitrate(_DEFAULT_BITRATE if bitrate is None else bitrate))
        self._interval = keyframe_interval
        self._options = {"tone_map": "auto", **options}

        self._lock = threading.Lock()       # held by encode() and close()
        self._closed = False
        self._wants_keyframe = threading.Event()
        self._converter: Any = None         # a GpuConverter or a _VideoProcessor
        self._impl = None
        self._opened_for: tuple = ()        # size and source of the picture
        self._applied_rate = 0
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
            EncoderTimeout: It took longer than ``timeout=``. Go on with the next frame.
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

    @native.raises_ours
    def _locked(self, encode, *args) -> Any:
        with self._lock:
            if self._closed:
                raise StateError("this Encoder is closed")
            try:
                return encode(*args)
            except self._ext.DeviceLost as error:
                self._let_go()
                raise RapidShotDeviceError(f"The GPU device was lost while encoding: {error}") from error
            except getattr(self._ext, "EncodeTimeout", ()) as error:
                raise EncoderTimeout(
                    f"the GPU took more than {self._extra.get('timeout')} s for a frame") from error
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
        except RuntimeError as error:
            # As in tensor_stream.py: only a frame from another duplicator is a
            # reason to start again. It may be on another GPU, or the old one's
            # device may be gone. The video processor is for one kind of surface, and
            # grab_frame(now=True) on a rotated display gives another.
            another = isinstance(self._converter, _VideoProcessor) and not isinstance(
                error, self._ext.DeviceLost)
            if source == self._opened_for[1] and not another:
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
        rate = self._rate
        if rate != self._applied_rate:
            if self._by_quantiser:
                self._impl.set_quantiser(rate)
            else:
                self._impl.set_bitrate(rate)
            self._applied_rate = rate
        # Taken before encoding: a request made meanwhile is for the next frame.
        wanted = self._wants_keyframe.is_set()
        self._wants_keyframe.clear()
        due = self._interval is not None and not (
            0 <= timestamp - self._last_keyframe < self._interval)
        try:
            encoded = self._impl.encode(wanted or due)
        except BaseException:
            if wanted:
                self._wants_keyframe.set()
            raise
        if encoded is None:     # it wants more pictures first; none of today's does
            return None
        data, keyframe = encoded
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
        converter = self._new_converter(frame, size, options)
        rate = self._rate
        extra = {"quantiser" if self._by_quantiser else "bitrate": rate, **self._extra}
        self._impl = self._ext.VideoEncoder(
            converter.output_texture_address, self._codec, fps=self._fps,
            matrix=converter.matrix, full_range=converter.full_range, **extra)
        self._converter = converter
        self._applied_rate = rate
        self._opened_for = (shape, source)
        self._last_keyframe = -math.inf
        if self._packets:
            self._restarts += 1

    def _new_converter(self, frame, size: Tuple[int, int], options: Dict[str, Any]) -> Any:
        kind = os.environ.get("RAPIDSHOT_CONVERTER", "").strip().lower()
        if kind not in ("", "d3d11", "d3d12"):
            raise ValueError(f"RAPIDSHOT_CONVERTER must be 'd3d11' or 'd3d12', got {kind!r}")
        if kind == "d3d11":
            try:
                return _VideoProcessor(self._ext, frame, size, options, "RAPIDSHOT_CONVERTER is d3d11")
            except self._ext.DeviceLost:
                raise
            except RuntimeError as error:
                raise EncoderUnavailable(f"cannot convert the picture on this GPU: {error}") from error
        try:
            return _converter.GpuConverter(frame, size, pixel_format="nv12", output="texture", **options)
        except self._ext.DeviceLost:
            raise
        except RuntimeError as error:
            if kind == "d3d12" or not hasattr(self._ext, "VideoProcessor"):
                raise
            try:
                converter = _VideoProcessor(self._ext, frame, size, options, str(error))
            except self._ext.DeviceLost:
                raise
            except (RuntimeError, TypeError, ValueError) as other:
                raise EncoderUnavailable(
                    f"cannot convert the picture on this GPU. With Direct3D 12: {error}. "
                    f"With the video processor: {other}") from error
        logger.warning("Encoder converts with the GPU's video processor, for Direct3D 12 cannot: %s",
                       converter.instead_of)
        return converter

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
    def bitrate(self) -> Optional[int]:
        """The most bits a second. Set it to change it from the next frame on; that
        takes no keyframe. ``None``, and not to be set, with a :attr:`quantiser`."""
        return None if self._by_quantiser else self._rate

    @bitrate.setter
    def bitrate(self, value: int) -> None:
        if self._by_quantiser:
            raise StateError("this Encoder was made with quantiser=, so it takes no bitrate")
        self._rate = _checked_bitrate(value)

    @property
    def quantiser(self) -> Optional[int]:
        """How coarse the pictures are, from 1 to 51. Set it before any picture, for that
        one and those after it; that takes no keyframe. ``None``, and not to be set,
        unless the encoder was made with ``quantiser=``.

        On a slow connection, send a new picture coarse, so that it is there soon, and
        when the screen stands still, send it again finer::

            encoder.quantiser = 35
            send(encoder.encode(frame).data)
            for encoder.quantiser in (30, 24, 20):
                send(encoder.encode_again().data)
        """
        return self._rate if self._by_quantiser else None

    @quantiser.setter
    def quantiser(self, value: int) -> None:
        if not self._by_quantiser:
            raise StateError("this Encoder was made for a bitrate; give quantiser= when making it")
        self._rate = _checked_quantiser(value, self._codec)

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
    def chosen(self) -> Optional[EncoderChoice]:
        """Which encoder was opened, its settings as the driver took them, and why not
        a better one. ``None`` before the first frame. Needs rapidshot-native 0.10.0."""
        with self._lock:
            if self._impl is None:
                return None
            if not hasattr(self._impl, "chosen"):
                raise _too_old("Encoder.chosen", _CHOICE_SINCE)
            engine, gpu, settings, refused = self._impl.chosen
            instead_of = getattr(self._converter, "instead_of", None)
            if instead_of:
                refused = [("Direct3D 12", instead_of), *refused]
        return EncoderChoice(engine, gpu, dict(settings), dict(refused))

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
        rate = f"quantiser {self._rate}" if self._by_quantiser else f"{self._rate / 1e6:g} Mbit/s"
        return (f"<Encoder {self._codec}{shape} {rate} "
                f"{'closed' if self._closed else f'{self._packets} packets'}>")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _checked_bitrate(value: Any) -> int:
    low, high = _BITRATES
    if not _is_number(value) or not low <= value <= high:
        raise ValueError(f"bitrate must be {low} to {high} bits a second, got {value!r}")
    return int(value)


def _checked_quantiser(value: Any, codec: str, name: str = "quantiser") -> int:
    low, high = _QUANTISERS[codec]
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high} for {codec}, got {value!r}")
    return value


def _native_encoder():
    ext = native.require()
    if not hasattr(ext, "VideoEncoder"):
        raise _too_old("Encoder", _NATIVE_SINCE)
    return ext


def _too_old(what: str, since: str) -> NativeExtensionError:
    installed = native.extension_version() or "an unknown version"
    return NativeExtensionError(
        f"{what} requires rapidshot-native >= {since}; the installed extension is "
        f"{installed}. Upgrade it, or rebuild it if you build it yourself.")
