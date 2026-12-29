"""One GPU capture for several GPU consumers. A prototype, not public. (ROADMAP § 7.5)

``grab_frame()`` hands out the surface the screen is captured into, so capture
waits until it is released, and there is one reader at a time. :class:`FrameBus`
copies each captured surface into a ring of textures instead, on the GPU, and any
number of consumers read those, each at its own pace. Nothing is read back to
the CPU.

    with FrameBus(camera) as bus:
        detector, encoder = bus.add_consumer(), bus.add_consumer(max_in_use=2)
        ...                                     # on each consumer's own thread:
        frame = detector.latest(timeout=1)
        if frame is not None:
            with frame:
                tensor = converter.process(frame)

- **The newest frame, once.** A consumer that is slow skips frames.
- **A stalled consumer stalls nobody.** Each may occupy ``max_in_use`` textures,
  in its hands or in GPU work that has not finished, and gets no more until it
  lets go. ``slots`` has to hold all of them and one for the capture.
- **Memory as needed, up to a limit.** The ring has one texture more than are in
  use, so consumers that keep up need one or two between them. It makes more when
  consumers hold on to theirs, never more than ``slots``, and lets go of those it
  did not need for 300 frames. After a mode change or a device loss a consumer can
  hold textures of the old ring beside the new; those count against its
  ``max_in_use`` too.
- **No stale frame after a loss.** Once capture is interrupted nothing is handed
  out until a new frame was captured.
- **A lost GPU device** (a driver crash or update) is reported to each consumer
  once, by ``RapidShotDeviceError`` from ``latest()``. Windows makes no new device
  until the process has let go of everything on the old one, so frames come again
  when all consumers have released theirs and dropped their converters.

The logic of slots and fences is in ``native/core/src/frame_ring.rs``.
"""
from __future__ import annotations

import ctypes
import logging
import time
from collections import Counter
from threading import Condition, Thread
from typing import Any, List, Optional

from rapidshot import native
from rapidshot._libs.d3d11 import ID3D11Texture2D
from rapidshot.frame import Frame
from rapidshot.memory_pool import PoolExhaustedError
from rapidshot.util.errors import RapidShotDeviceError

logger = logging.getLogger(__name__)

#: How often a consumer whose own GPU work fills its share looks again. Nothing
#: else tells it, because its fence is not one this thread waits on.
_GPU_POLL_S = 0.001
#: As in tensor_stream.py: yield if grab_frame() did not block by itself.
_BLOCKING_THRESHOLD_S, _SPIN_YIELD_S = 0.0005, 0.001
#: A lost device fails the copy before grab_frame() finds out and recovers.
#: More failures in a row than this are something else.
_FAILURES_IN_A_ROW = 5


def _texture_at(address: int):
    """A comtypes pointer to a texture, with a reference of its own."""
    texture = ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(ID3D11Texture2D))
    texture.AddRef()        # the one comtypes gives back when the pointer goes
    return texture


class BusConsumer:
    """One reader of a :class:`FrameBus`. Use it from one thread at a time."""

    def __init__(self, bus: "FrameBus", max_in_use: int):
        self._bus = bus
        self.max_in_use = max_in_use
        self._number = 0                # in the current ring
        self._held: Counter = Counter()     # frames not released, by ring
        self._seen: tuple = (0, 0)      # ring and number of the last frame taken
        self._losses = bus._losses      # of the GPU device, that it was told of
        self.closed = False
        self.taken = 0

    def _in_use(self) -> int:
        """Textures occupied: in this ring, and held from earlier ones."""
        ring = self._bus._ring
        return ring.in_use(self._number) + sum(self._held.values()) - self._held[ring.id]

    def latest(self, timeout: Optional[float] = 0) -> "Optional[Frame]":
        """The newest frame this consumer has not had, as a :class:`rapidshot.Frame`.

        Waits up to ``timeout`` seconds for one, None for as long as it takes.
        Returns None if there was none, or the bus was closed. Release the frame
        when done; :meth:`GpuConverter.process <rapidshot.GpuConverter.process>`
        takes it like any other.

        Raises:
            PoolExhaustedError: This consumer has not released ``max_in_use`` frames.
            RapidShotDeviceError: The GPU device was lost. Raised once: release the
                frames, drop the converter, and go on calling this.
            RuntimeError: Capture failed for good; or this consumer is closed.
        """
        return self._bus._take(self, timeout)

    def close(self) -> None:
        self._bus._remove(self)

    def __enter__(self) -> "BusConsumer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class FrameBus:
    """See the module's description.

    Args:
        camera: A :class:`rapidshot.ScreenCapture` that nothing else captures from.
        slots: The most textures the ring may have: the sum of all ``max_in_use``,
            and 1 for the capture. A consumer that would need more is refused.
    """

    def __init__(self, camera, *, slots: int = 9):
        self._ring_type = native.require_feature("FrameRing")
        self._lost_error = native.require_feature("DeviceLost")
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 2:
            raise ValueError(f"slots must be a whole number of at least 2, got {slots!r}")
        self._camera, self.slots = camera, slots
        self._changed = Condition()
        self._ring = None
        self._generation = 0            # of the camera, when the newest was captured
        self._newest: Optional[dict] = None     # what the ring's newest frame shows
        self._consumers: List[BusConsumer] = []
        self._thread: Optional[Thread] = None
        self._error: Optional[BaseException] = None
        self.closed = False
        self._failures = 0
        self._lost, self._losses = False, 0     # the GPU device: now, and how often
        self.rings = 0

    # -- the producer ------------------------------------------------------

    def pump(self) -> bool:
        """Capture once and publish what changed. True if there was a new frame.
        What :meth:`start` does in a loop."""
        frame = self._camera.grab_frame()
        if self._ring is not None and self._ring.lost:
            self._lose_device()
        if frame is None:
            if self._interrupted():
                self._drop_ring()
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
            ring = self._ring_type(address, self.slots)
            with self._changed:
                if self.closed:
                    return
                for consumer in self._consumers:
                    consumer._number = ring.add_consumer(consumer.max_in_use)
                self._ring, self._lost = ring, False
                self.rings += 1
        with self._changed:
            if self.closed:
                return
            sequence = self._ring.publish(address)
            if sequence is None:        # add_consumer() has ruled this out
                raise RuntimeError("the frame bus found no free texture")
            self._generation = frame.generation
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

    def start(self) -> "FrameBus":
        """Capture on a thread of its own until :meth:`close`."""
        if self._thread is not None or self.closed:
            raise RuntimeError("this frame bus was started or closed before")
        self._thread = Thread(target=self._run, name="rapidshot-frame-bus", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            while not self.closed:
                started = time.perf_counter()
                if self.pump():
                    continue
                if self._camera._capture_permanently_failed:
                    raise RuntimeError(f"capture has permanently failed: {self._camera._last_capture_error_message}")
                if time.perf_counter() - started < _BLOCKING_THRESHOLD_S:
                    time.sleep(_SPIN_YIELD_S)
        except BaseException as error:  # noqa: B036 - for the consumers, who would wait forever
            with self._changed:
                self._error = error
                self._changed.notify_all()
            self._drop_ring()

    # -- the consumers -----------------------------------------------------

    def add_consumer(self, max_in_use: int = 1) -> BusConsumer:
        """Another reader, which may occupy ``max_in_use`` textures at once.

        Raises:
            ValueError: ``slots`` leaves no room for it.
        """
        if isinstance(max_in_use, bool) or not isinstance(max_in_use, int) or max_in_use < 1:
            raise ValueError(f"max_in_use must be a whole number of at least 1, got {max_in_use!r}")
        with self._changed:
            if self.closed:
                raise RuntimeError("this frame bus is closed")
            reserved = sum(consumer.max_in_use for consumer in self._consumers)
            if reserved + max_in_use + 1 > self.slots:
                raise ValueError(
                    f"slots={self.slots} leaves no room for this consumer: {reserved} are reserved for others and "
                    f"1 for the capture, and it wants {max_in_use}")
            consumer = BusConsumer(self, max_in_use)
            if self._ring is not None:
                consumer._number = self._ring.add_consumer(max_in_use)
            self._consumers.append(consumer)
            return consumer

    def _remove(self, consumer: BusConsumer) -> None:
        with self._changed:
            if consumer.closed:
                return
            consumer.closed = True
            self._consumers.remove(consumer)
            if self._ring is not None:
                self._ring.remove_consumer(consumer._number)
            self._changed.notify_all()

    def _take(self, consumer: BusConsumer, timeout: Optional[float]) -> Optional[Frame]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            while True:
                if self._error is not None:
                    raise RuntimeError("the frame bus stopped") from self._error
                if consumer.closed:
                    raise RuntimeError("this consumer is closed")
                if self.closed:
                    return None
                if consumer._losses != self._losses:
                    consumer._losses = self._losses
                    if consumer.taken:      # else it has nothing of the old device
                        raise RapidShotDeviceError(
                            "The GPU device was lost. Release this consumer's frames and drop its GpuConverter, then "
                            "go on: frames come again when every consumer has done so.")
                held = sum(consumer._held.values())
                if held >= consumer.max_in_use:
                    raise PoolExhaustedError(
                        f"This consumer holds {held} frames of at most {consumer.max_in_use}. Release one.")
                wait = None
                if self._ring is not None:
                    if consumer._in_use() < consumer.max_in_use:
                        after = consumer._seen[1] if consumer._seen[0] == self._ring.id else 0
                        lease, _ = self._ring.acquire(consumer._number, after)
                        if lease is not None:
                            return self._frame_of(consumer, lease)
                    else:
                        wait = _GPU_POLL_S
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return None
                    wait = left if wait is None else min(wait, left)
                self._changed.wait(wait)

    def _frame_of(self, consumer: BusConsumer, lease) -> Frame:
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
        consumer._seen = lease.ring_id, lease.sequence
        consumer.taken += 1
        return frame

    # -- the rest ----------------------------------------------------------

    @property
    def gpu_bytes(self) -> int:
        """What the ring's textures take now."""
        ring = self._ring
        return 0 if ring is None else ring.byte_size

    def close(self) -> None:
        """Stop, and wake every consumer. Frames in use stay valid until released.
        The camera stays open."""
        with self._changed:
            self.closed = True
            self._changed.notify_all()
        if self._thread is not None:
            self._thread.join()
        self._drop_ring()

    def __enter__(self) -> "FrameBus":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
