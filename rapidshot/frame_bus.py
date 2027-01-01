"""One GPU capture for several GPU consumers (ROADMAP § 7.5).

::

    with camera.share() as bus:
        detector = bus.tensors((640, 640), dtype="float16", fit="letterbox")
        video = bus.encode("hevc", bitrate=8_000_000, max_rate=60)
        # then, each on a thread of its own:
        for tensor in detector:
            boxes = tensor.to_screen(model(tensor.to_torch()))

``grab_frame()`` hands out the surface the screen is captured into, so capture
waits until it is released, and there is one reader at a time.
:class:`SharedFrameBus` copies each captured surface into a ring of textures
instead, on the GPU, and any number of readers use those, each at its own pace.
Nothing is read back to the CPU.

- **The newest frame, once.** A reader that is slow skips frames.
- **A stalled reader stalls nobody.** Each may occupy ``max_in_use`` textures,
  in its hands or in GPU work that has not finished, and gets no more until it
  lets go. ``slots`` has to hold all of them and one for the capture.
- **Memory as needed, up to a limit.** The ring has one texture more than are in
  use, so readers that keep up need one or two between them. It makes more when
  readers hold on to theirs, never more than ``slots``, and lets go of those it
  did not need for 300 frames. After a mode change or a device loss a reader can
  hold textures of the old ring beside the new; those count against its
  ``max_in_use`` too.
- **No stale frame after a loss.** Once capture is interrupted nothing is handed
  out until a new frame was captured.
- **A lost GPU device** (a driver crash or update) is reported to each reader of
  frames once, by ``RapidShotDeviceError``. Windows makes no new device until the
  process has let go of everything on the old one, so frames come again when all
  readers have released theirs and dropped their converters. A
  :class:`TensorReader` and a :class:`PacketReader` do that by themselves.

It costs one copy of the surface on the GPU. With a single consumer,
``grab_frame()`` or :class:`~rapidshot.TensorStream` is faster.

The logic of slots and fences is in ``native/core/src/frame_ring.rs``.
"""
from __future__ import annotations

import ctypes
import logging
import time
from collections import Counter
from threading import Condition, Event, Thread, current_thread
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rapidshot import native
from rapidshot._libs.d3d11 import ID3D11Texture2D
from rapidshot.encoder import EncodedPacket, Encoder, EncoderTimeout, EncoderUnavailable
from rapidshot.frame import Frame
from rapidshot.memory_pool import PoolExhaustedError
from rapidshot.tensor_stream import _Converting
from rapidshot.tile_stream import WAIT_S
from rapidshot.util.failure import reported_here
from rapidshot.util.errors import (
    NativeExtensionError, OperationFailedError, RapidShotDeviceError, StateError, StreamEndedError,
)

logger = logging.getLogger(__name__)

__all__ = ["SharedFrameBus", "FrameReader", "TensorReader", "PacketReader"]

#: The native release whose converters any thread may free, as the readers of a bus
#: need: older ones refuse and leak them. Not in native.py's tables, which set the
#: version everybody has to install.
_NATIVE_SINCE = "0.8.0"
#: How often a consumer whose own GPU work fills its share looks again. Nothing
#: else tells it, because its fence is not one this thread waits on.
_GPU_POLL_S = 0.001
#: As in tensor_stream.py: yield if grab_frame() did not block by itself.
_BLOCKING_THRESHOLD_S, _SPIN_YIELD_S = 0.0005, 0.001
#: A lost device fails the copy before grab_frame() finds out and recovers.
#: More failures in a row than this are something else.
_FAILURES_IN_A_ROW = 5
#: How often, at most, capture starts again for the image of a still screen.
_STILL_SCREEN_S = 0.25
#: As ScreenCapture.stop(): a hung driver must not hang close() too.
_JOIN_TIMEOUT_S = 10.0


def _texture_at(address: int):
    """A comtypes pointer to a texture, with a reference of its own."""
    texture = ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(ID3D11Texture2D))
    texture.AddRef()        # the one comtypes gives back when the pointer goes
    return texture


def _limit(name: str, value: Any, unit: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise ValueError(f"{name} must be a positive number of {unit}, got {value!r}")
    return float(value)


class FrameReader:
    """One consumer of a :class:`SharedFrameBus`, from :meth:`SharedFrameBus.frames`.

    Iterate over it, or call :meth:`latest`. Use one reader from one thread at a
    time. It ends with :meth:`close`, with its ``with`` block, or with the bus::

        for frame in bus.frames(max_rate=30):
            with frame:
                tensor = converter.process(frame)
    """

    def __init__(self, bus: "SharedFrameBus", max_in_use: int, max_rate: Optional[float] = None,
                 max_age_ms: Optional[float] = None):
        self._bus = bus
        self._max_in_use = max_in_use
        self._interval = 0.0 if max_rate is None else 1.0 / max_rate
        self._max_age_s = None if max_age_ms is None else max_age_ms / 1000.0
        self._not_before = 0.0          # max_rate: when the next may be handed out
        self._number = 0                # in the current ring
        self._held: Counter = Counter()     # frames not released, by ring
        self._seen: tuple = (0, 0)      # ring and number of the last frame taken
        self._losses = bus._losses      # of the GPU device, that it was told of
        self._closed = False
        self._nudged = False            # wants to know that the screen is still the same
        self._unchanged = False         # and it is
        self._taken = self._skipped = 0

    def _in_use(self) -> int:
        """Textures occupied: in this ring, and held from earlier ones."""
        ring = self._bus._ring
        return ring.in_use(self._number) + sum(self._held.values()) - self._held[ring.id]

    def _handed_out(self, now: float) -> None:
        if self._interval:      # Being a little late does not add up
            on_time = now - self._not_before < self._interval / 2
            self._not_before = (self._not_before if on_time else now) + self._interval

    def latest(self, timeout: Optional[float] = 0) -> "Optional[Frame]":
        """The newest frame this reader has not had, as a :class:`rapidshot.Frame`.

        Waits up to ``timeout`` seconds for one, None for as long as it takes.
        Returns None if there was none, or the bus was closed. Release the frame
        when done. :meth:`GpuConverter.process <rapidshot.GpuConverter.process>`
        takes it like any other; the older GPU classes do not. It has no
        ``dirty_rects``, because what changed since this reader's last frame is
        not known.

        Raises:
            PoolExhaustedError: This reader has not released ``max_in_use`` frames.
            RapidShotDeviceError: The GPU device was lost. Raised once: release the
                frames, close the converter, and go on calling this.
            RuntimeError: Capture failed for good; or this reader is closed.
        """
        return self._bus._take(self, timeout)

    def __iter__(self) -> "FrameReader":
        return self

    def __next__(self) -> Frame:
        """Waits for as long as it takes. Ends when the reader or the bus is closed."""
        if not self._closed:
            try:
                frame = self.latest(None)
            except RuntimeError:
                if not self._closed:        # by another thread, while this one waited
                    raise
                frame = None
            if frame is not None:
                return frame
        raise StopIteration

    @property
    def max_in_use(self) -> int:
        return self._max_in_use

    @property
    def closed(self) -> bool:
        return self._closed or self._bus.closed

    @property
    def stats(self) -> Dict[str, int]:
        """``frames_consumed``, and ``frames_skipped``: captured between two of
        them, and never seen by this reader."""
        return {"frames_consumed": self._taken, "frames_skipped": self._skipped}

    def close(self) -> None:
        """Its frames stay valid until they are released."""
        self._bus._remove(self)

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<FrameReader {'closed' if self.closed else f'{self._taken} frames'}>"


class TensorReader(_Converting):
    """Model input from a :class:`SharedFrameBus`, from :meth:`SharedFrameBus.tensors`.

    Iterate over it, or call :meth:`latest`, on one thread at a time. Each
    :class:`~rapidshot.GpuTensor` is valid until the next one is asked for: the
    buffer is reused, and work CUDA still does on it is waited for first
    (``sync``). It has a converter of its own, which it makes again after a change
    of GPU, a driver crash or a driver update; :attr:`rebuilds` counts that. If you
    use :attr:`converter`, for a :class:`~rapidshot.TensorTransfer` say, make yours
    again when it has changed. After
    a crash, frames come again once nothing uses the old GPU memory any more, so
    let go of arrays from ``to_cupy()`` and ``to_torch()`` with each iteration.
    """

    def __init__(self, reader: FrameReader, size, *, regions, sync: bool, options: Dict[str, Any]):
        super().__init__(size, regions=regions, sync=sync, options=options)
        self._reader = reader

    def latest(self, timeout: Optional[float] = 0) -> "Optional[Any]":
        """The newest frame this reader has not had, converted.

        Waits up to ``timeout`` seconds for one, None for as long as it takes.
        Returns None if there was none, or the bus was closed. The last tensor is
        no longer valid either way.

        Raises:
            RuntimeError: Capture failed for good; or this reader is closed.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        self._finish_last()
        while True:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                frame = self._reader.latest(left)
            except RapidShotDeviceError:
                self._let_go()
                continue
            if frame is None:
                return None
            try:
                with frame:
                    tensor = self._convert(frame)
            except RuntimeError:
                if not self._reader._bus._device_is_lost():
                    raise
                self._let_go()
                continue
            self._frame = frame
            self._frames += 1
            return tensor

    def _let_go(self) -> None:
        """Of a lost device. The caller may still have the tensor, so not just of
        the converter: of what is in it."""
        if self._converter is not None:
            self._converter._let_go_of_lost_device()
            self._converter = None
            self._rebuilds += 1

    def __iter__(self) -> "TensorReader":
        return self

    def __next__(self):
        """Waits for as long as it takes. Ends when the reader or the bus is closed."""
        if not self._reader._closed:
            try:
                tensor = self.latest(None)
            except RuntimeError:
                if not self._reader._closed:
                    raise
                tensor = None
            if tensor is not None:
                return tensor
        raise StopIteration

    @property
    def closed(self) -> bool:
        return self._reader.closed

    @property
    def stats(self) -> Dict[str, int]:
        """As of :attr:`FrameReader.stats`."""
        return self._reader.stats

    def close(self) -> None:
        """Stop, and drop the converter. A tensor keeps its memory until it is dropped."""
        self._reader.close()
        self._converter = None

    def __enter__(self) -> "TensorReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (f"<TensorReader {self._size[0]}x{self._size[1]} "
                f"{'closed' if self.closed else f'{self._frames} tensors'}>")


class PacketReader:
    """Video of a :class:`SharedFrameBus`, from :meth:`SharedFrameBus.encode`.

    Iterate over it, or call :meth:`latest`, on one thread at a time. Every packet
    counts: a decoder needs each one since the last keyframe. A reader that is slow
    skips frames before they are encoded, never packets.

    It goes on by itself, with a keyframe, after a change of size or GPU and after a
    driver crash; :attr:`encoder` counts that in ``restarts``.
    """

    def __init__(self, reader: FrameReader, encoder: Encoder):
        self._reader, self._encoder = reader, encoder
        self._repeated = 0
        self._late = False      # the last picture timed out, and nobody has seen it

    def latest(self, timeout: Optional[float] = 0) -> Optional[EncodedPacket]:
        """The newest frame this reader has not had, encoded.

        Waits up to ``timeout`` seconds for one, None for as long as it takes.
        Returns None if there was none, or the bus was closed. When a keyframe was
        requested and the screen has not changed, that is the last picture again,
        with the same timestamp. So is a picture that took longer than the encoder's
        ``timeout=``, unless there is a newer one.

        Raises:
            EncoderUnavailable: This GPU, driver or size cannot do it.
            RuntimeError: Capture failed for good; or this reader is closed.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                frame = self._reader.latest(0 if self._late else left)
                if frame is not None:
                    self._late = False
                    return self._encoder.encode(frame, release=True)
                if self._reader.closed:
                    self._encoder.close()       # NVIDIA limits how many there may be
                    return None
                unchanged, self._reader._unchanged = self._reader._unchanged, False
                late, self._late = self._late, False
                if late or unchanged and self._encoder._wants_keyframe.is_set():
                    packet = self._encoder.encode_again()
                    if packet is not None:
                        self._repeated += 1
                        return packet
            except EncoderUnavailable:
                raise
            except EncoderTimeout:
                self._late = True               # a newer picture, or else this one again
            except RapidShotDeviceError:
                self._let_go()
            except RuntimeError:
                if not self._reader._bus._device_is_lost():
                    raise
                self._let_go()
            if deadline is not None and time.monotonic() >= deadline:
                return None

    def _let_go(self) -> None:
        """Of a lost device."""
        with self._encoder._lock:
            self._encoder._let_go()

    def request_keyframe(self) -> None:
        """Make the next packet a keyframe, for somebody who joins or lost data.
        From any thread. If the screen stands still, it is encoded again for that."""
        self._encoder.request_keyframe()
        bus = self._reader._bus
        with bus._changed:
            self._reader._nudged = True
            bus._changed.notify_all()

    @property
    def bitrate(self) -> Optional[int]:
        """The most bits a second. Can be set at any time, from any thread."""
        return self._encoder.bitrate

    @bitrate.setter
    def bitrate(self, value: int) -> None:
        self._encoder.bitrate = value

    @property
    def quantiser(self) -> Optional[int]:
        """How coarse the pictures are, if made with ``quantiser=``. Can be set at any
        time, from any thread, for the next picture on."""
        return self._encoder.quantiser

    @quantiser.setter
    def quantiser(self, value: int) -> None:
        self._encoder.quantiser = value

    @property
    def encoder(self) -> Encoder:
        """The :class:`~rapidshot.Encoder` behind it, for its ``size``, ``codec``,
        ``packets`` and ``restarts``. Leave encoding to the reader."""
        return self._encoder

    def __iter__(self) -> "PacketReader":
        return self

    def __next__(self) -> EncodedPacket:
        """Waits for as long as it takes. Ends when the reader or the bus is closed."""
        if not self._reader._closed:
            try:
                packet = self.latest(None)
            except RuntimeError:
                if not self._reader._closed:
                    raise
                packet = None
            if packet is not None:
                return packet
        raise StopIteration

    @property
    def closed(self) -> bool:
        return self._reader.closed

    @property
    def stats(self) -> Dict[str, int]:
        """As of :attr:`FrameReader.stats`, and ``frames_repeated``: encoded again on
        a still screen, for a keyframe or because the first try took too long."""
        return {**self._reader.stats, "frames_repeated": self._repeated}

    def close(self) -> None:
        """Stop, and free the encoder."""
        self._reader.close()
        self._encoder.close()

    def __enter__(self) -> "PacketReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<PacketReader {self._encoder!r}>"


class SharedFrameBus:
    """One GPU capture for several consumers. Open it with
    :meth:`camera.share() <rapidshot.ScreenCapture.share>`.

    It captures on a thread of its own until :meth:`close`, and the camera cannot
    be used for anything else meanwhile. Add readers with :meth:`tensors`,
    :meth:`encode` and :meth:`frames`, before or while others run. See the module's description for
    what is promised to them.

    Args:
        camera: A :class:`rapidshot.ScreenCapture` that nothing else captures from.
        slots: The most textures the ring may have: the sum of all ``max_in_use``,
            and 1 for the capture. A reader that would need more is refused.
    """

    def __init__(self, camera, *, slots: int = 9):
        native.require()
        installed = native.extension_version()
        if installed is not None and native._version_tuple(installed) < native._version_tuple(_NATIVE_SINCE):
            raise NativeExtensionError(
                f"The shared frame bus requires rapidshot-native >= {_NATIVE_SINCE}; the installed "
                f"extension is {installed}. Upgrade it, or rebuild it if you build it yourself.")
        self._ring_type = native.require_feature("FrameRing")
        self._lost_error = native.require_feature("DeviceLost")
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 2:
            raise ValueError(f"slots must be a whole number of at least 2, got {slots!r}")
        self._camera, self._slots = camera, slots
        self._changed = Condition()
        self._ring = None
        self._generation = 0            # of the camera, when the newest was captured
        self._newest: Optional[dict] = None     # what the ring's newest frame shows
        self._confirmed = 0.0           # when capture last saw the screen showing it
        self._too_old = False           # a reader waits because that was too long ago
        self._consumers: List[FrameReader] = []
        self._thread: Optional[Thread] = None
        self._stopping = Event()        # ends the camera's waits between recoveries
        self._error: Optional[BaseException] = None
        self._closed = False
        self._failures = 0
        self._lost, self._losses = False, 0     # the GPU device: now, and how often
        self._rings = 0
        self._ask_again = 0.0           # when the still screen may be asked for next

    # -- the producer ------------------------------------------------------

    def _pump(self) -> bool:
        """Capture once and publish what changed. True if there was a new frame.
        What the bus's thread does in a loop."""
        with reported_here():
            frame = self._camera.grab_frame()
        if self._ring is not None and self._ring.lost:
            self._lose_device()
        if frame is None:
            if self._interrupted():
                self._drop_ring()
            elif self._newest is not None and self._camera._last_grab_unchanged:    # the screen still shows it
                with self._changed:
                    self._confirmed = time.monotonic()
                    if self._too_old:
                        self._too_old = False
                        self._changed.notify_all()
            return False
        with frame:
            try:
                self._publish(frame)
            except self._lost_error:
                self._lose_device()
                return False
            except RuntimeError as error:
                self._drop_ring()
                self._failures += 1
                if self._failures >= _FAILURES_IN_A_ROW:
                    raise
                logger.warning("The frame bus could not copy a frame, and starts again: %s", error)
                return False
        self._failures = 0
        return True

    def _lose_device(self) -> None:
        """Not a failure to give up on: it lasts until the consumers let go."""
        self._drop_ring()
        with self._changed:
            if not self._lost:
                logger.warning("The GPU device was lost. The frame bus goes on when its consumers have let go of it.")
                self._lost, self._losses = True, self._losses + 1
                self._changed.notify_all()

    def _interrupted(self) -> bool:
        """Whether what was captured last may no longer be what the screen shows."""
        camera = self._camera
        return (camera._needs_reinit or camera._gap_suspended or camera._capture_permanently_failed
                or camera.generation != self._generation)

    def _publish(self, frame: Frame) -> None:
        address = native._texture_address(frame)
        if self._ring is None or not self._ring.fits(address):      # another device, size or format
            self._drop_ring()
            ring = self._ring_type(address, self._slots)
            with self._changed:
                if self._closed:
                    return
                for consumer in self._consumers:
                    consumer._number = ring.add_consumer(consumer._max_in_use)
                self._ring, self._lost = ring, False
                self._rings += 1
        with self._changed:
            if self._closed:
                return
            sequence = self._ring.publish(address)
            if sequence is None:        # frames() has ruled this out
                raise OperationFailedError("the frame bus found no free texture")
            self._generation, self._confirmed = frame.generation, time.monotonic()
            self._newest = {
                "sequence": sequence, "cursor": frame._cursor,
                "frame": dict(
                    region=frame.region, rotation_angle=frame.rotation_angle,
                    present_time_qpc=frame._present_time_qpc, accumulated_frames=frame.accumulated_frames,
                    protected_content=frame.protected_content, cursor_visible=frame.cursor_visible,
                    sequence=frame.sequence, generation=frame.generation, dxgi_format=frame.dxgi_format,
                    color=frame._color, backend=frame.backend, source=frame.source, camera_id=frame._camera_id,
                    surface=frame._surface),
            }
            self._changed.notify_all()

    def _drop_ring(self) -> None:
        with self._changed:
            ring, self._ring, self._newest = self._ring, None, None
            if ring is not None:
                ring.close()

    def _device_is_lost(self) -> bool:
        ring = self._ring
        return self._lost or (ring is not None and ring.lost)

    def _start(self) -> "SharedFrameBus":
        """Capture on a thread of its own until :meth:`close`."""
        if self._thread is not None or self._closed:
            raise StateError("this frame bus was started or closed before")
        self._thread = Thread(target=self._run, name="rapidshot-frame-bus", daemon=True)
        self._thread.start()
        return self

    def _uses_the_camera(self) -> bool:
        """Whether the calling thread has to leave the camera to the bus."""
        thread = self._thread
        return thread is not None and thread is not current_thread() and thread.is_alive()

    def _run(self) -> None:
        camera = self._camera
        try:
            while not self._closed:
                started = time.perf_counter()
                if self._pump():
                    continue
                if camera._capture_permanently_failed:
                    raise StreamEndedError(f"capture has permanently failed: {camera._last_capture_error_message}")
                if (self._newest is None and started >= self._ask_again
                        and not (camera._needs_reinit or camera._gap_suspended)):
                    # Windows delivers each change once. An earlier grab() had the
                    # last, or it came while readers still held a lost device.
                    camera._show_the_still_screen()
                    self._ask_again = started + _STILL_SCREEN_S
                if time.perf_counter() - started < _BLOCKING_THRESHOLD_S:
                    time.sleep(_SPIN_YIELD_S)
        except BaseException as error:  # noqa: B036 - for the consumers, who would wait forever
            with self._changed:
                self._error = error
                self._changed.notify_all()
            self._drop_ring()

    # -- the consumers -----------------------------------------------------

    def frames(self, *, max_in_use: int = 1, max_rate: Optional[float] = None,
               max_age_ms: Optional[float] = None) -> FrameReader:
        """A reader of the captured frames themselves, on the GPU.

        Args:
            max_in_use: How many frames it may occupy at once, in its hands or in
                GPU work of its converter that has not finished.
            max_rate: At most this many frames a second. The newest is handed out
                when the next one is allowed, so the last change before the screen
                goes still is never left out.
            max_age_ms: Hand out no frame unless capture has seen the screen showing
                it within this many milliseconds. On a still screen that is renewed
                with every poll, so its frame stays usable however old it is.

        Raises:
            ValueError: ``slots`` leaves no room for it, or a limit is not positive.
            RuntimeError: The bus is closed.
        """
        if isinstance(max_in_use, bool) or not isinstance(max_in_use, int) or max_in_use < 1:
            raise ValueError(f"max_in_use must be a whole number of at least 1, got {max_in_use!r}")
        max_rate = _limit("max_rate", max_rate, "frames a second")
        max_age_ms = _limit("max_age_ms", max_age_ms, "milliseconds")
        with self._changed:
            if self._closed:
                raise StateError("this frame bus is closed")
            reserved = sum(consumer._max_in_use for consumer in self._consumers)
            if reserved + max_in_use + 1 > self._slots:
                raise ValueError(
                    f"slots={self._slots} leaves no room for this reader: {reserved} are reserved for others and "
                    f"1 for the capture, and it wants {max_in_use}. Pass more slots to share().")
            consumer = FrameReader(self, max_in_use, max_rate, max_age_ms)
            if self._ring is not None:
                consumer._number = self._ring.add_consumer(max_in_use)
            self._consumers.append(consumer)
            return consumer

    def tensors(self, size: Tuple[int, int], *, regions: Optional[Sequence[Tuple[int, int, int, int]]] = None,
                max_rate: Optional[float] = None, max_age_ms: Optional[float] = None, sync: bool = True,
                **options: Any) -> TensorReader:
        """A reader of model-ready tensors. ::

            detector = bus.tensors((640, 640), dtype="float16", fit="letterbox")
            for tensor in detector:
                boxes = tensor.to_screen(model(tensor.to_torch()))

        Args:
            size: ``(width, height)`` of each converted region.
            regions: As for :class:`~rapidshot.TensorStream`.
            max_rate, max_age_ms: As for :meth:`frames`.
            sync: Wait for CUDA work on the last tensor before it is overwritten.
            **options: As for :class:`~rapidshot.GpuConverter`: ``dtype``,
                ``layout``, ``fit``, ``normalize``, ``crop``, and so on.

        Raises:
            ValueError, RuntimeError: As for :meth:`frames`.
        """
        regions = None if regions is None else list(regions)
        _Converting(size, regions=regions, sync=sync, options=dict(options))    # refused before a slot is taken
        reader = self.frames(max_rate=max_rate, max_age_ms=max_age_ms)
        return TensorReader(reader, size, regions=regions, sync=sync, options=options)

    def encode(self, codec: str = "h264", *, bitrate: Optional[int] = None, max_rate: Optional[float] = None,
               fps: Optional[float] = None, max_age_ms: Optional[float] = None, **options: Any) -> PacketReader:
        """A reader of video packets, encoded on the GPU. ::

            video = bus.encode("hevc", bitrate=8_000_000, max_rate=60)
            for packet in video:
                send(packet.data, packet.keyframe)

        Args:
            codec, bitrate: As for :class:`~rapidshot.Encoder`.
            max_rate, max_age_ms: As for :meth:`frames`.
            fps: What the bitrate is spread over: ``max_rate`` unless given, or 60.
            **options: As for :class:`~rapidshot.Encoder`: ``quantiser``,
                ``keyframe_interval``, ``timeout``, ``size``, ``crop``, ``fit``, and so on.

        Raises:
            ValueError, RuntimeError: As for :meth:`frames`.
        """
        if fps is None:
            fps = 60 if max_rate is None else _limit("max_rate", max_rate, "frames a second")
            fps = min(1000.0, max(1.0, fps))
        encoder = Encoder(codec, bitrate=bitrate, fps=fps, **options)     # refused before a slot is taken
        return PacketReader(self.frames(max_rate=max_rate, max_age_ms=max_age_ms), encoder)

    def _remove(self, consumer: FrameReader) -> None:
        with self._changed:
            if consumer._closed:
                return
            consumer._closed = True
            self._consumers.remove(consumer)
            if self._ring is not None:
                self._ring.remove_consumer(consumer._number)
            self._changed.notify_all()

    def _take(self, consumer: FrameReader, timeout: Optional[float]) -> Optional[Frame]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            while True:
                if self._error is not None:
                    raise StreamEndedError("the frame bus stopped") from self._error
                if consumer._closed:
                    raise StateError("this reader is closed")
                if self._closed:
                    return None
                if consumer._losses != self._losses:
                    consumer._losses = self._losses
                    if consumer._taken:     # else it has nothing of the old device
                        raise RapidShotDeviceError(
                            "The GPU device was lost. Release this reader's frames and close its GpuConverter, then "
                            "go on: frames come again when every reader has done so.")
                held = sum(consumer._held.values())
                if held >= consumer._max_in_use:
                    raise PoolExhaustedError(
                        f"This reader holds {held} frames of at most {consumer._max_in_use}. Release one.")
                wait, now = None, time.monotonic()
                if now < consumer._not_before:
                    wait = consumer._not_before - now
                elif consumer._max_age_s is not None and now - self._confirmed > consumer._max_age_s:
                    self._too_old = True        # until capture has seen the screen again
                elif self._ring is not None:
                    if consumer._in_use() < consumer._max_in_use:
                        after = consumer._seen[1] if consumer._seen[0] == self._ring.id else 0
                        lease, _ = self._ring.acquire(consumer._number, after)
                        if lease is not None:
                            consumer._nudged = False
                            consumer._handed_out(now)
                            return self._frame_of(consumer, lease)
                        if consumer._nudged:    # and the screen still shows what it had last
                            consumer._nudged, consumer._unchanged = False, True
                            consumer._handed_out(now)
                            return None
                    else:
                        wait = _GPU_POLL_S
                if deadline is not None:
                    left = deadline - now
                    if left <= 0:
                        return None
                    wait = left if wait is None else min(wait, left)
                # In steps: Windows does not let Ctrl+C end a wait.
                self._changed.wait(WAIT_S if wait is None else min(wait, WAIT_S))

    def _frame_of(self, consumer: FrameReader, lease) -> Frame:
        newest = self._newest

        def give_back():
            with self._changed:
                if lease.give_back():
                    consumer._held[lease.ring_id] -= 1

        # What changed since the previous capture is not known to be what changed
        # since this consumer's last frame, so no rectangles.
        frame = Frame(texture=_texture_at(lease.pointer), on_release=give_back,
                      source_id=lease.ring_id, **newest["frame"])
        frame._cursor = newest["cursor"]
        frame._ring_lease = lease       # for GpuConverter
        consumer._held[lease.ring_id] += 1
        if consumer._seen[0] == lease.ring_id:
            consumer._skipped += lease.sequence - consumer._seen[1] - 1
        consumer._seen = lease.ring_id, lease.sequence
        consumer._taken += 1
        return frame

    # -- the rest ----------------------------------------------------------

    @property
    def slots(self) -> int:
        return self._slots

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def gpu_bytes(self) -> int:
        """What the ring's textures take now."""
        ring = self._ring
        return 0 if ring is None else ring.byte_size

    def close(self) -> None:
        """Stop, and wake every reader. Frames in use stay valid until released.
        The camera stays open, and can be used again."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._stopping.set()
        thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join(_JOIN_TIMEOUT_S)
            if thread.is_alive():
                logger.error("The frame bus's thread did not stop within %s s and is still running. The camera "
                             "cannot be used until it ends.", _JOIN_TIMEOUT_S)
        self._drop_ring()
        if not self._uses_the_camera() and getattr(self._camera, "_shared_bus", None) is self:
            self._camera._shared_bus = None     # A loop would keep the camera until the cyclic collector runs

    def __enter__(self) -> "SharedFrameBus":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<SharedFrameBus {'closed' if self._closed else f'{len(self._consumers)} readers'}>"
