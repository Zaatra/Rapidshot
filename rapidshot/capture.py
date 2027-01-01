import itertools
import math
import numbers
import time
import ctypes
import warnings
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple, Optional, Union, List, Any, Callable
from threading import Thread, Event, Lock, current_thread
import comtypes  # type: ignore[import-untyped]
import numpy as np
import logging
from rapidshot.util.logging import get_logger
from rapidshot.memory_pool import (
    BufferReleasedError,
    NumpyMemoryPool,
    CupyMemoryPool,
    OwnedFrame,
    PooledBuffer,
    PoolExhaustedError,
)
from rapidshot.changes import (
    TILE_SIZE, ChangeAuditStats, ChangedFrame, TiledFrame, _ChangeHistory, _LeaseSlots, _merged_boxes, _moved_to,
    _shared_bytes, _TiledHistory,
)
from rapidshot.util.errors import (
    CaptureArgumentError,
    CaptureFailedError,
    CaptureInterruptedError,
    NativeExtensionError,
    NotSupportedError,
    RapidShotError,
    RapidShotDXGIError,
    RapidShotReinitError,
    RapidShotDeviceError,
    RapidShotConfigError,
    RapidShotProtectedContentError,
    RapidShotSourceClosedError,
    StateError,
    UnavailableError,
)
from rapidshot.frame_view import FrameView, _ViewSurfaces
from rapidshot.recording import Recorder
from rapidshot.geometry import Surface
from rapidshot.identity import FrameId
from rapidshot.recovery import CaptureGap, DuplicationLock
from rapidshot.change_tracker import ChangeTracker, _TrackedScreen
from rapidshot.tile_stream import ChangeSubscription, TileReader, _TileStream
from rapidshot.util.desktop import describe_desktop_access
from rapidshot.util.failure import FailureReport, warn_caller
from rapidshot.core.device import Device
from rapidshot.core.output import Output
from rapidshot.core.stagesurf import StageSurface
from rapidshot.core import hdr
from rapidshot.core.duplicator import Duplicator
from rapidshot import native
from rapidshot.core import native_duplicator


_PYTHON_DUPLICATOR = Duplicator
_camera_ids = itertools.count(1)


class _TileCaptureValueError(UnavailableError, ValueError):
    """The current capture geometry or texture cannot supply exact tiles."""


def _duplicator_class():
    """``Duplicator``, or the native port when ``RAPIDSHOT_DUPLICATOR=native``.

    Read per build rather than at import, so a test (or a rebuild after the
    variable changes) gets what the environment says now. The switch replaces
    the real Python class only: a stand-in put in its place (the tests' fakes)
    is used as it is.
    """
    if Duplicator is not _PYTHON_DUPLICATOR:
        return Duplicator
    return native_duplicator.NativeDuplicator if native_duplicator.selected() else Duplicator
from rapidshot._libs.dxgi import (
    DXGI_ERROR_UNSUPPORTED,
    DXGI_ERROR_INVALID_CALL,
    DXGI_MAPPED_RECT,
)
from rapidshot.util.topology import probe_topology
from rapidshot._libs.d3d11 import D3D11_BOX
from rapidshot.processor import Processor
from rapidshot.util.ctypes_helpers import describe_destination, pointer_to_address
import collections # Added for deque

if TYPE_CHECKING:
    from rapidshot.frame_bus import SharedFrameBus
from rapidshot.util.timer import (
    create_high_resolution_timer,
    set_timer,
    wait_for_timer,
    cancel_timer,
    close_timer,
    Pacer,
    INFINITE,
    WAIT_FAILED,
)

# Set up logger
logger = logging.getLogger(__name__)

# CuPy is imported on first use, not at import time.
#
# Importing it costs **178.8 MB** resident (measured 2026-09-14, ROADMAP § 7.0)
# and every caller paid that merely for `import rapidshot` -- including on
# machines with no NVIDIA GPU, and for callers who only ever touch `grab()`.
# It was 185 of the 217 MB the package cost before its first camera existed;
# the native extension, by comparison, is 1.3 MB.
#
# Nothing here needs CuPy unless `nvidia_gpu=True`, so every use below is
# reached through `_require_cupy()` behind that flag. `CUPY_AVAILABLE` and `cp`
# remain readable as module attributes for anything outside that imported them,
# and resolve the same way -- lazily, via `__getattr__` at the end of this
# module.
_cupy = None
_cupy_import_attempted = False


def _require_cupy():
    """The CuPy module, or None if it is not installed. Imported once."""
    global _cupy, _cupy_import_attempted
    if not _cupy_import_attempted:
        _cupy_import_attempted = True
        try:
            import cupy  # type: ignore[import-not-found]
            _cupy = cupy
        except ImportError:
            _cupy = None
    return _cupy


def _require_positive_int(name: str, value) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def cupy_available() -> bool:
    """Whether CuPy can be imported. Imports it to find out, so call it behind
    ``nvidia_gpu`` rather than as a general capability probe."""
    return _require_cupy() is not None


#: What continuous mode does with frames the consumer has not taken yet; see
#: :meth:`ScreenCapture.start`.
QUEUE_POLICIES = ("drop_oldest", "latest", "block")

#: The counters :attr:`ScreenCapture.stream_stats` reports, all reset by
#: ``start()``. Kept apart because one number cannot carry them: a consumer
#: that is too slow, a producer that is held back, and frames that arrive too
#: old to use each call for a different fix.
_STREAM_COUNTERS = (
    "frames_captured",
    "frames_duplicated",
    "frames_consumed",
    "stale_frames_replaced",
    "consumer_drops",
    "frames_expired",
    "capture_drops",
    "capture_gaps",
)


#: What is known of a queued frame nothing was recorded for: when its pixels were
#: presented, when they were last confirmed current, and its FrameId.
_NO_TIMES = (0, 0, None)


def _wait_or_stop(event: Optional[Event], seconds: float) -> bool:
    """Wait, or until *event* is set, which is what stop() does. True if it was."""
    if event is None:
        time.sleep(seconds)
        return False
    return event.wait(seconds)


def _new_stream_counters() -> dict:
    counters = dict.fromkeys(_STREAM_COUNTERS, 0)
    counters.update(capture_gap_ms=0.0, _age_sum_ms=0.0, _age_count=0, _age_last_ms=None)
    return counters


def default_queue_policy(video_mode: bool) -> str:
    """The policy ``start()`` uses when given none.

    ``"latest"`` since 2.8: behind a consumer slower than the screen -- most
    inference -- the old default held up to ``max_buffer_len`` converted
    frames (764 MB at 2560x1600) and allocated one per capture, and after a
    pause handed back frames hundreds of milliseconds old, newest first.
    ``video_mode`` keeps ``"drop_oldest"``: it repeats frames to hold a rate,
    which needs a queue, and ``"latest"`` refuses it.
    """
    return "drop_oldest" if video_mode else "latest"


def _validate_queue_policy(policy, max_age_ms, video_mode) -> None:
    if policy == "all":
        # Named in ROADMAP § 7.4c. Unbounded, it would hold pool buffers until
        # capture ran out of them; bounded, it is "block".
        raise ValueError(
            "policy='all' is not offered: a queue that keeps every frame "
            "without bound runs out of memory behind a slow consumer. "
            "policy='block' keeps every queued frame and holds capture back "
            "instead.")
    if policy not in QUEUE_POLICIES:
        raise ValueError(
            f"policy must be one of {', '.join(map(repr, QUEUE_POLICIES))}; "
            f"got {policy!r}")
    if max_age_ms is not None and (
            isinstance(max_age_ms, bool)
            or not isinstance(max_age_ms, (int, float))
            or not max_age_ms > 0):
        raise ValueError(
            f"max_age_ms must be a positive number of milliseconds or None; "
            f"got {max_age_ms!r}")
    if policy == "latest" and video_mode:
        raise ValueError(
            "policy='latest' cannot be combined with video_mode: video_mode "
            "repeats the last frame to hold a frame rate, and 'latest' hands "
            "each frame out once.")


#: How far a video_mode stream may fall behind and still make up for it with repeats.
_VIDEO_CATCH_UP_S = 1.0
#: What streams are paced by.
_clock = time.perf_counter


@dataclass
class _Repeat:
    """The image that ``video_mode`` repeats, with its times and id."""

    pixels: Any
    pixels_qpc: int
    confirmed_qpc: int
    frame_id: Optional[FrameId]


def _require_target_fps(value) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"target_fps must be a number of frames a second, or 0 for no limit; got {value!r}")


def _int_attr(obj, name: str) -> int:
    """``obj.name`` as an int, or 0 when it is missing or not a number."""
    try:
        return int(getattr(obj, name, 0) or 0)
    except (TypeError, ValueError):
        return 0

class ScreenCapture:
    #: How long stop() waits for the capture thread before giving up on it.
    #: An abandoned thread still owns its timer handle and the frame queue, so
    #: this is also the point past which stop() stops tidying up after it.
    _stop_join_timeout_s = 10.0
    #: Seconds between looks while capture is suspended. The last one repeats,
    #: so it is also the longest a camera takes to notice the desktop is back.
    _suspend_backoff_seconds = (0.25, 0.5, 1.0)
    # In a MonitorGroup a camera does not wait before a rebuild, which would hold up the
    # other displays. It notes when to try, and every call until then returns None.
    _waits_to_retry = True
    _recorder = None
    _retry_at: Optional[float] = None
    #: Finished gaps kept in :attr:`capture_gaps`.
    _GAP_HISTORY = 64
    #: Called with a :class:`~rapidshot.CaptureGap` when capture is suspended,
    #: when it recovers and when it gives up. It runs on the thread that was
    #: capturing, so return quickly; an exception is logged and ignored.
    on_capture_gap: Optional[Callable[[CaptureGap], None]] = None
    # Class-level, for the test doubles built with object.__new__.
    _camera_id = 0
    _sequence = 0
    _last_frame_id: Optional[FrameId] = None
    _last_recovery_reason: Optional[str] = None
    _suspended_reason: Optional[str] = None
    _suspend_polls = 0
    _gap_started_qpc: Optional[int] = None
    _gap_reason: Optional[str] = None
    _gap_suspended = False
    _gap_frames_dropped = 0

    #: What ``__init__`` sets for a camera built straight from an output.
    #: Class-level as well so an instance assembled without ``__init__`` -- as
    #: several tests do -- still reports a backend and stamps its frames.
    _backend_name = "dxgi"
    _source = None
    _generation = 0

    #: Continuous mode's queue policy and freshness bound, which ``start()``
    #: sets. Class-level for the same reason as the attributes above: a camera
    #: assembled without ``__init__`` behaves as ``start()`` did before either
    #: existed.
    _queue_policy = "drop_oldest"
    _max_age_ms: Optional[float] = None
    #: What the last start(tiles=True) began, closed once it has stopped. None
    #: when the last start() was for frames.
    _tile_stream: Optional[_TileStream] = None
    #: Whether the last grab saw the screen unchanged, as opposed to returning
    #: None because it could not see it; set by `_grab_locked`.
    _last_grab_unchanged = False
    # Options of create(), for a camera built without them.
    cursor = border = False
    _report_failure = FailureReport(None)
    _capture_permanently_failed = _source_is_gone = False
    _last_capture_error_message = ""
    _view_surfaces = _ViewSurfaces(0)       # each camera has its own
    # What the trackers of track_changes() share, while there are any.
    _tracked_screen: Optional["weakref.ref[_TrackedScreen]"] = None

    def __init__(
        self,
        output: Output,
        device: Device,
        region: Optional[Tuple[int, int, int, int]] = None,
        output_color: str = "RGB",
        nvidia_gpu: bool = False,
        max_buffer_len: int = 64, # This is for the continuous mode ring buffer
        pool_size_frames: int = 2,
        pool_output: bool = True,
        timeout_ms: int = 10,
        candidate_devices: Optional[List[Device]] = None,
        backend: str = "dxgi",
        source=None,
        cursor: bool = False,
        border: bool = False,
        raise_on_failure: bool = False,
    ) -> None:
        """
        Initialize a ScreenCapture instance.

        Args:
            output: Output device to capture from
            device: Device interface
            region: Region to capture (left, top, right, bottom)
            output_color: Color format (RGB, RGBA, BGR, BGRA, GRAY)
            nvidia_gpu: Deliver CuPy arrays; ``output_memory`` of :func:`rapidshot.create`
            max_buffer_len: Maximum buffer length for continuous mode capture
            pool_size_frames: Buffers kept for ``grab()`` to hand out. Each one
                is a full frame (8.3 MB at 1080p BGRA), which makes this the
                main tunable part of the process footprint: measured per-camera
                cost is 114 MB at 10 buffers, 85 MB at 4 and 81 MB at 2, against
                75 MB with no pool at all. The default dropped 10 -> 4 for 29 MB
                with no measurable change in frame rate, and **4 -> 2 on
                2026-09-14** for the same reason: at 2560x1600 the process was
                196.3 MB at 4 and 171.7 MB at 2 -- one 12.3 MB RGB buffer per
                step, exactly linear -- at 134.4 and 139.1 fps, a difference
                inside the run-to-run spread. Holding a rolling window of 1, 3
                and 6 frames did not separate them either (140.8/134.5/132.6 at
                2 against 136.5/130.7/134.9 at 4), and neither size could be
                made to exhaust: 25 frames were held at both. Raise it only if
                you genuinely hold several frames at once. Running dry is not an
                error for a converting mode: it falls back to allocating, which
                is slower but always correct.
                ``BGRA`` has no such fallback -- the frame is the staging
                buffer -- so ``grab()`` returns None until a buffer is
                released.
            pool_output: Reuse buffers for the converted frame instead of
                allocating one per frame. Saves ~1.6 ms on a 1080p RGB frame --
                the page faults on first touch cost more than the conversion.
                ``grab()`` then returns a ``PooledBuffer``, which behaves like
                the array for indexing and ``np.asarray`` but **must** be
                released when done. Pass False for the pre-2.0 behaviour of
                returning a freshly allocated array that needs no release.
            timeout_ms: How long each acquire waits for the compositor to
                present a new frame. 0 polls, which costs roughly 4x the CPU for
                about 7% more frames; the default blocks. See
                :attr:`timeout_ms` for the measured curve.
            backend: The capture backend, already resolved -- ``"dxgi"``
                (Desktop Duplication) or ``"wgc"`` (Windows.Graphics.Capture,
                which needs rapidshot-native >= 0.3.0). ``"auto"`` is resolved
                by the factory, not here. With ``"wgc"``, ``output`` is a
                ``core.wgc`` geometry rather than a DXGI output.
            cursor: Draw the mouse pointer into every image. With ``"dxgi"``, needs
                rapidshot-native >= 0.10.0.
            border: With ``"wgc"`` only, have Windows draw its yellow border on the
                screen around what is captured.
            raise_on_failure: See :func:`rapidshot.create`.
            source: The :mod:`rapidshot.sources` value this camera was created
                for, reported on the camera and on every frame. ``None`` for a
                camera built directly from an output.

        Raises:
            ValueError: If timeout_ms is negative.
            RapidShotConfigError: If ``backend`` is not one this build can run.
        """
        if backend not in ("dxgi", "wgc"):
            raise CaptureArgumentError(
                f"Capture backend must be 'dxgi' or 'wgc', got {backend!r}; "
                "'auto' is resolved by rapidshot.create().")
        if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms < 0:
            raise ValueError(
                f"timeout_ms must be a non-negative int, got {timeout_ms!r}"
            )
        if (not isinstance(pool_size_frames, int) or isinstance(pool_size_frames, bool)
                or pool_size_frames < 1):
            raise ValueError(
                f"pool_size_frames must be a positive int, got {pool_size_frames!r}"
            )
        _require_positive_int("max_buffer_len", max_buffer_len)

        self._report_failure = FailureReport(bool(raise_on_failure))
        # Initialize basic attributes first to prevent errors during cleanup if initialization fails
        self._output = output
        self._device = device
        self._backend_name = backend
        self._source = source
        self._init_error: Optional[Exception] = None
        # Every adapter that could duplicate this output, in preference order
        # as the factory ranked it. On a hybrid system the adapter that owns
        # the output is not necessarily the one Desktop Duplication accepts,
        # and with prefer_integrated the iGPU may deliberately rank ahead of
        # `device` -- so this order is honoured rather than overridden.
        #
        # `device` is included even when the caller omits it: _build_duplicator
        # reassigns self._device to whichever adapter wins, so a set missing one
        # would shrink on every fallback and strand that adapter.
        candidates = list(candidate_devices or [])
        if not any(d is device for d in candidates):
            candidates.insert(0, device)
        self._all_devices = candidates
        self._timeout_ms = timeout_ms
        self._duplicator = None
        self._stagesurf = None
        # HDR state and SDR white for the CPU paths' conversion; queried only
        # when the desktop duplicates as something other than BGRA8.
        self._display_color = None
        self._display_color_at = 0.0
        # (duplicator instance, surface format) the held colour was read for,
        # and since when the display has reported the other HDR state for it.
        self._display_color_key = None
        self._display_color_flip_since = None
        self._warned_hdr_clip = False
        self._processor = None
        self._pool_output = pool_output
        self._output_pool = None
        self._output_pool_size = pool_size_frames
        # Outstanding GPU frame handed out by grab_frame(). Capture cannot
        # acquire again until it is released, so this is tracked explicitly to
        # give a clear error instead of an opaque DXGI_ERROR_INVALID_CALL.
        self._live_frame = None
        self.is_capturing = False
        self._capture_thread = None
        self._capture_lock = Lock()
        # Serialises every use of the duplicator, staging surface and immediate
        # context: acquire, copy, map, release, rebuild. `_capture_lock` guards
        # only the continuous-mode deque, so two threads could otherwise call
        # AcquireNextFrame on one duplication (DXGI_ERROR_INVALID_CALL), or
        # have a rebuild null the context mid-copy. Re-entrant because a grab
        # can trigger a rebuild on the same thread.
        self._duplication_lock = DuplicationLock()
        self._stop_capture_event = Event() 
        self._frame_available_event = Event() 
        
        # For continuous mode buffer using PooledBuffer wrappers
        self._pooled_frames_deque: Optional[collections.deque] = None 
        self.max_buffer_len = max_buffer_len 
        # The newest frame captured, while it is still queued: what an unchanged
        # screen confirms. Guarded by _capture_lock.
        self._newest_queued = None
        # What video_mode repeats while the screen is still: a copy that no reader
        # ever gets, so none can take it away or draw on it. Only the capture thread
        # writes into it; the reference is guarded by _capture_lock.
        self._repeat: Optional[_Repeat] = None
        # When each queued frame's pixels were presented, in QPC ticks, keyed by
        # id(): Windows' own present time where the backend reports one, the
        # moment it was queued where it does not. Beside the deque rather than
        # in it, so the queue still holds the frames themselves. An entry
        # leaves with its frame. Guarded by _capture_lock.
        self._queued_qpc: dict = {}
        self._stream_counters = _new_stream_counters()

        self._timer_handle = None
        self._frame_count = 0 
        self._capture_start_time = 0 
        self.rotation_angle = 0
        self.width = 0
        self.height = 0
        self.region = None
        self._region_set_by_user = False
        self._sourceRegion = None
        self.shot_w = 0
        self.shot_h = 0
        self.max_buffer_len = max_buffer_len
        self.buffer = False
        self._buffer_lock = Lock() 
        #: The mouse pointer is drawn into the images.
        self.cursor = bool(cursor)
        #: Windows draws its yellow border around what is captured.
        self.border = bool(border)
        self.memory_pool = None 
        # Reused staging buffer for off-pool grab(region=...) shapes. See
        # _scratch_staging_buffer().
        self._scratch_staging = None
        self._view_surfaces = _ViewSurfaces(pool_size_frames)
        # For now=True: a Processor, and (duplicator id, native ScreenTexture).
        self._now_processor = None
        self._now_texture = None
        
        # Phase 2: Re-initialization state variables
        self._is_initialized = False
        self._needs_reinit = False
        self._released = False
        # Recovery is observable, not just survivable. A consumer caching
        # anything derived from a frame -- a GPU preprocessor, a cross-adapter
        # transfer, a resize table -- needs to know the duplicator underneath it
        # was replaced, because the replacement may differ in size, rotation or
        # format. `Frame.generation` stamps each frame with the value current
        # when it was taken.
        self._generation = 0
        self._change_history: Optional[_ChangeHistory] = None
        self._told_of_two_histories = False
        self._tile_history: Optional[_TiledHistory] = None
        self._tile_lease_slots = _LeaseSlots(pool_size_frames)
        self._tile_protected = False
        self._last_tile_capture_cost = None
        self._sequence = 0
        # Which camera a FrameId belongs to. Not id(self): that is reused.
        self._camera_id = next(_camera_ids)
        self._recovery_count = 0
        self._last_recovery_reason = None
        self._reinit_attempts = 0
        self._max_reinit_attempts = 5
        self._reinit_backoff_seconds = [0.5, 1.0, 2.0, 3.0, 5.0] # Or generate dynamically
        # Exclusive-fullscreen / mode-switch transitions can refuse duplication
        # for a few hundred ms. Bound the retries so a permanent refusal fails
        # loudly instead of spinning forever.
        self._max_output_change_retries = 12
        self._capture_permanently_failed = False
        self._last_capture_error_message = ""
        
        # "Nothing is arriving" is a question about elapsed time, not about how
        # many times we asked. Counting consecutive empty acquires made the
        # answer depend on `timeout_ms`: with the 10 ms default, 100 misses mean
        # a second of genuinely still screen, but with a polling timeout of 0 the
        # same 100 misses take under 20 ms. That fired the warning seven times
        # while capture was running at 117 fps -- a message that is not merely
        # noisy but the opposite of true.
        self._last_frame_time = None            # set on the first successful grab
        self._quiet_warning_after_s = 2.0
        self._last_quiet_warning = 0.0
        
        # Store initial constructor arguments for re-initialization
        self._init_args = {
            "output": output, # This is an object, direct use might be tricky if it becomes invalid
            "device": device, # Same as output
            "region": region, # Value type, safe
            "output_color": output_color, # Value type, safe
            "nvidia_gpu": nvidia_gpu, # Value type, safe
            "pool_size_frames": pool_size_frames # Value type, safe
        }
        # For re-creating device and output, we might need display_idx/output_idx if original objects become stale.
        # This part needs careful thought if Device/Output objects themselves can become invalid.
        # Assuming for now that the passed device/output objects are stable or re-creatable from stored indices.
        # Storing original indices if available from device/output objects:
        self._display_idx = device.display_idx if hasattr(device, 'display_idx') else 0 # Example
        self._output_idx = output.output_idx if hasattr(output, 'output_idx') else 0 # Example
        
        if getattr(output, "recorded", False) and not output.recording.realtime:
            self._reinit_backoff_seconds = [0.0]

        try:
            if not self._initialize_resources():
                # Prefer the specific cause _initialize_resources recorded; the
                # generic message is only for the case where nothing was.
                raise self._init_error or RapidShotError(
                    "Initial resource initialization failed. Check logs for details.")

        except Exception as e: # Catch errors from _initialize_resources or other __init__ steps
            logger.error(f"Critical error during ScreenCapture __init__: {e}")
            # Ensure cleanup of any partially initialized resources
            self.release() # Call release to clean up whatever was set up
            raise # Re-raise the exception to signal construction failure
            
    @property
    def backend(self) -> str:
        """The capture backend in use: ``"dxgi"`` (Desktop Duplication) or
        ``"wgc"`` (Windows.Graphics.Capture)."""
        return self._backend_name

    @property
    def source(self):
        """The :mod:`rapidshot.sources` value this camera captures, or None
        for a camera built directly from an output."""
        return self._source

    def _device_label(self, device: Device) -> str:
        """Adapter description, for messages. Never raises."""
        try:
            return str(device.desc.Description)
        except Exception:
            return repr(device)

    def _build_duplicator(self) -> Duplicator:
        if getattr(self._output, "recorded", False):
            self._device = self._all_devices[0]
            duplicator = self._output.open_duplicator(self._device, self._timeout_ms)
        else:
            duplicator = self._open_duplicator()
        return duplicator if self._recorder is None else self._recorder._tap(duplicator)

    def _open_duplicator(self) -> Duplicator:
        """Create a Duplicator, trying each candidate adapter in turn.

        Which adapter Desktop Duplication will accept cannot be deduced from
        which adapter enumerates the output. On a hybrid system the adapter
        owning the display can refuse while another succeeds, so the working
        pairing is found by trying rather than by assuming -- previously the
        display-owning adapter was assumed and a refusal ended capture.

        ``self._device`` is updated to whichever adapter worked, because the
        stage surface must be built on the same device as the duplicated
        texture; the two cannot be chosen independently.

        Raises:
            RapidShotConfigError: every candidate refused. The message names
                the likely system-level cause, which the raw HRESULT did not.
        """
        if self._backend_name == "wgc":
            return self._build_wgc_backend()

        # Try in the stored preference order. Not "current device first":
        # `self._device` starts as the adapter that owns the output, and with
        # prefer_integrated the iGPU is deliberately ranked ahead of it, so
        # promoting the current device would silently override the request.
        # The winner is moved to the front *after* it succeeds, which keeps
        # rebuilds cheap without pre-empting the preference on the first
        # attempt. The set is never reduced -- an adapter that refuses once may
        # be the only valid one after a MUX or output change.
        candidates = list(self._all_devices)
        refusals = []
        for device in candidates:
            try:
                duplicator = _duplicator_class()(
                    output=self._output, device=device,
                    timeout_ms=self._timeout_ms,
                )
                if self.cursor:
                    duplicator = self._with_cursor(duplicator, device)
            except RapidShotConfigError as e:
                # Only an adapter-specific refusal is worth retrying elsewhere.
                # A desktop refusal is also a RapidShotConfigError, but applies
                # to every adapter equally and already carries an actionable
                # message, so it propagates untouched instead of being retried
                # against adapters that will refuse it for the same reason.
                if getattr(e, "hresult", None) not in (
                    DXGI_ERROR_UNSUPPORTED,
                    DXGI_ERROR_INVALID_CALL,
                ):
                    raise
                label = self._device_label(device)
                refusals.append(f"  {label}: {e}")
                logger.info(
                    f"{label} refused to duplicate {self._output.devicename}; "
                    "trying the next adapter."
                )
                continue
            if device is not self._device:
                logger.warning(
                    f"Duplication is running on {self._device_label(device)}, "
                    f"which does not own {self._output.devicename} "
                    f"({self._device_label(self._device)} does)."
                )
                self._device = device
            # Winner first for the next rebuild: cheap, and it can only
            # reorder, never hide an adapter. Identity, not equality -- Device
            # defines no __eq__ and two adapters must never compare equal here.
            self._all_devices = [device] + [
                d for d in self._all_devices if d is not device
            ]
            return duplicator

        error = RapidShotConfigError(
            probe_topology().duplication_failure_help()
            + "\n\nWhat each adapter reported:\n"
            + "\n".join(refusals)
        )
        # Every adapter refused for adapter-specific reasons -- the one failure
        # Windows.Graphics.Capture can route around, since it does not need
        # the process on the display's adapter. A desktop or protected-content
        # refusal is raised above, unmarked, because WGC would meet it too.
        error.duplication_refused = True
        raise error

    def _with_cursor(self, duplicator, device):
        from rapidshot.core.cursor_overlay import CursorOverlay

        try:
            return CursorOverlay(duplicator, self._output, device)
        except BaseException:
            duplicator.release()
            raise

    def _build_wgc_backend(self):
        """A Windows.Graphics.Capture session for this camera's source.

        No adapter search: WGC captures from any adapter (measured on the one
        without the display too, at about +7 ms), so it runs on the first
        candidate -- the display's adapter, or the integrated one first with
        ``prefer_integrated``. ``self._device`` follows it, because the stage
        surface and every copy share that device.
        """
        from rapidshot.core.wgc import WgcBackend

        device = self._all_devices[0]
        options = {name: True for name in ("cursor", "border") if getattr(self, name)}
        backend = WgcBackend(output=self._output, device=device,
                             timeout_ms=self._timeout_ms, **options)
        self._device = device
        return backend

    def _source_closed(self, error) -> None:
        """The source is gone for good -- a closed window. Stop here instead of
        entering the rebuild loop, which would retry something that cannot
        come back."""
        logger.error(f"Capture source closed: {error}")
        self._last_capture_error_message = str(error)
        self._source_is_gone = True         # First: another thread may look for it once the next is set
        self._capture_permanently_failed = True
        self._open_gap()
        self._close_gap("failed", str(error))

    def _failure(self) -> RapidShotError:
        """Why there will be no image again, once capture has failed for good."""
        if self._source_is_gone:
            return RapidShotSourceClosedError(self._last_capture_error_message)
        return CaptureFailedError(f"Capture has failed for good: {self._last_capture_error_message}")

    def _no_image(self, call: str, *instead: str) -> None:
        """Before ``call`` returns without an image: say so if none will come again."""
        if self.released:
            self._report_failure(call, StateError(f"{call} called on a released camera"), *instead)
        elif self._capture_permanently_failed:
            self._report_failure(call, self._failure(), *instead)

    def _initialize_resources(self, is_reinit=False) -> bool:
        """
        Initializes or re-initializes DXGI/D3D resources (Device, Output, Duplicator).
        Also re-initializes StageSurface, Processor, and MemoryPool if needed.

        **Not safe to call from outside the capture thread while capture is
        running.** It sets ``_duplicator`` to None part-way through, and a
        concurrent ``_grab_locked`` dereferences it: calling this from another
        thread mid-capture raises ``AttributeError: 'NoneType' object has no
        attribute '_frame_acquired'`` in the capture thread. Nothing in the
        library does that -- the capture thread reaches this through ``_grab``
        via ``_needs_reinit``, and ``_on_output_change`` holds the duplication
        lock -- but it is not a constraint the code states anywhere else.
        """
        # While suspended this runs every second for as long as it takes, and a
        # refusal is the expected answer rather than an error.
        waiting = self._suspended_reason is not None
        logger.log(logging.DEBUG if waiting else logging.INFO,
                   f"{'Re-initializing' if is_reinit else 'Initializing'} capture resources...")
        frames_dropped = 0
        
        # 1. Clean up existing resources (if any)
        self._now_texture = None
        self._forget_view_surfaces()
        if hasattr(self, '_duplicator') and self._duplicator:
            self._duplicator.release()
            self._duplicator = None
        if hasattr(self, '_stagesurf') and self._stagesurf:
            self._stagesurf.release()
            self._stagesurf = None
        # Device and Output are more complex. If they are passed in, re-getting them might be needed.
        # For now, assume self._device and self._output are either still valid or are re-created.
        # If they are from initial args, and can become stale, this needs more robust handling
        # (e.g. re-calling rapidshot.get_device, rapidshot.get_output based on stored indices).
        
        # For simplicity in this phase, let's assume self._device and self._output are either:
        # a) The initially provided valid objects (if not is_reinit)
        # b) Re-acquired if is_reinit (this part is complex if original handles are stale)
        # Let's simulate re-acquiring for reinit, assuming we have stored indices.
        if is_reinit:
            try:
                logger.debug(f"Re-creating device and output for display {self._display_idx}, output {self._output_idx}")
                # These get_device/get_output calls might not exist in this class directly.
                # This implies ScreenCapture needs access to the global factory functions.
                # For now, this is a placeholder for how Device/Output might be refreshed.
                # If the original device/output objects are stateful and become invalid,
                # they MUST be recreated.
                # Let's assume for now the stored self._device and self._output are updated externally or are robust.
                # If not, this is a major point of failure for re-initialization.
                # For now, we'll proceed assuming self._device and self._output are valid/refreshed.
                # This part of re-initialization (Device/Output) might need to live higher up,
                # e.g. in a factory that creates ScreenCapture, or ScreenCapture needs display_idx.
                
                # A pragmatic approach for now: if re-init, we trust the existing self._device, self._output
                # have been externally managed/updated or are somehow still valid for re-creating Duplicator.
                # This is a known simplification.
                if not self._reconnect_output():
                    raise RapidShotError(self._disconnected_reason())
                self._output.update_desc() # Try to update the existing output object
                self.width, self.height = self._output.resolution
                logger.info(f"Output description updated. New resolution: {self.width}x{self.height}")

            except Exception as e:
                logger.log(logging.DEBUG if waiting else logging.ERROR,
                           f"Failed to re-acquire/update device/output during re-initialization: {e}")
                self._is_initialized = False
                self._init_error = e
                return False

        try:
            # Use init_args for properties that don't change or are value types
            current_region = self._init_args['region']
            output_color = self._init_args['output_color']
            nvidia_gpu = self._init_args['nvidia_gpu'] # self.nvidia_gpu should be set from this
            pool_size_frames = self._init_args['pool_size_frames']

            self.nvidia_gpu = nvidia_gpu # Ensure it's set before processor/pool

            # Check if GPU acceleration is requested but CuPy is not available
            if self.nvidia_gpu and not cupy_available():
                logger.warning("NVIDIA GPU acceleration requested but CuPy is not available. Falling back to CPU mode for re-init.")
                self.nvidia_gpu = False # Fallback for this attempt

            self.width, self.height = self._output.resolution # Get current resolution
            
            # A rebuild keeps the region the caller asked for -- including one
            # given to start(), which is not in _init_args. This used to reset
            # to the constructor's region, so continuous capture of a region
            # came back from a device loss capturing the whole screen.
            if not is_reinit:
                self._requested_region = current_region
            self.region = self._fit_requested_region()
            self._validate_region(self.region) # This updates self.region and shot_w, shot_h

            logger.debug(f"Creating Duplicator for output: {self._output.devicename}")
            self._duplicator = self._build_duplicator()
            
            logger.debug(f"Creating StageSurface for output: {self._output.devicename}")
            self._stagesurf = StageSurface(output=self._output, device=self._device)
            
            logger.debug(f"Creating Processor with color: {output_color}, GPU: {self.nvidia_gpu}")
            self._processor = Processor(output_color=output_color, nvidia_gpu=self.nvidia_gpu)
            
            self._sourceRegion = D3D11_BOX(
                left=0, top=0, right=self.width, bottom=self.height, front=0, back=1
            )
            self.rotation_angle = self._output.rotation_angle
            self.output_color = output_color 

            # Re-initialize Memory Pool
            if self.memory_pool: # Destroy existing pool before creating a new one
                # Queued frames go back *first*. They are sized for the old
                # resolution and belong to the pool about to be destroyed, and a
                # wrapper that outlives its pool releases into a dead one, which
                # refuses the check-in and drops the buffer instead.
                #
                # This used to happen after the new pool was already in place,
                # and only when `continuous_mode` was True -- a flag nothing
                # ever set. So it never ran: frames from before the display
                # change stayed queued, and get_latest_frame() handed them out
                # as though they were current.
                frames_dropped = self._drain_frame_queue()
                logger.debug("Destroying existing memory pool before re-initialization.")
                self.memory_pool.destroy_pool()
            
            buffer_shape = self._staging_shape(self.region)
            dtype = np.uint8

            staging_buffers = self._staging_pool_size(pool_size_frames)
            logger.debug(f"Initializing new memory pool with shape {buffer_shape}, {staging_buffers} buffers.")
            if self.nvidia_gpu:
                self.memory_pool = CupyMemoryPool(buffer_shape, dtype, staging_buffers)
            else:
                self.memory_pool = NumpyMemoryPool(buffer_shape, dtype, staging_buffers)
            
            self._is_initialized = True
            self._needs_reinit = False # Successfully re-initialized (or initialized)
            if is_reinit: # Only reset attempts if this was a re-initialization
                self._reinit_attempts = 0
                # Counted only on success. A failed attempt that will be retried
                # has not replaced anything, so stamping frames with a new
                # generation for it would invalidate consumers' caches for no
                # reason.
                self._generation += 1
                self._recovery_count += 1
                logger.info(
                    f"Capture recovered (generation {self._generation}, "
                    f"reason: {self._last_recovery_reason or 'unspecified'})")
                self._gap_frames_dropped += frames_dropped
                self._recovered()
            logger.info("Capture resources successfully initialized.")
            return True

        except (RapidShotConfigError, RapidShotDeviceError, RapidShotDXGIError, RapidShotError) as e:
            logger.log(logging.DEBUG if waiting else logging.ERROR,
                       f"Failed to {'re-initialize' if is_reinit else 'initialize'} resources: {e}")
            self._is_initialized = False
            if isinstance(e, RapidShotSourceClosedError):
                self._source_closed(e)
            # Keep the real cause. This used to be logged and dropped, and the
            # caller then raised "Check logs for details" -- which discarded a
            # diagnosis that had already been made, in the one situation where
            # the caller most needs it.
            self._init_error = e
            # self.release() # Clean up anything that might have been created
            return False
        except Exception as e: # Catch any other unexpected error
            logger.error(f"Unexpected error during resource {'re-initialization' if is_reinit else 'initialization'}: {e}")
            self._is_initialized = False
            self._init_error = e
            # self.release()
            return False

    def _attempt_reinitialization(self) -> bool:
        """
        Waits, then tries once to rebuild the capture resources.

        There are two reasons for a rebuild to fail, and they are treated
        differently. When Windows says why capture is impossible for now -- the
        display is asleep, the session locked, the monitor unplugged -- the
        camera suspends: it keeps looking, at most a second apart, for as long
        as that lasts. A failure with no such explanation is counted, and after
        ``_max_reinit_attempts`` of them capture has failed for good.
        """
        if self.released:
            return False        # It would take the display from the camera made next
        if self._capture_permanently_failed:
            logger.warning("Re-initialization attempt skipped: Capture is permanently failed.")
            return False

        if self._retry_at is not None:
            if time.monotonic() < self._retry_at:
                return False
            self._retry_at = None
        else:
            if self._suspended_reason is not None:
                waits = self._suspend_backoff_seconds
                wait_time = waits[min(self._suspend_polls, len(waits) - 1)]
                self._suspend_polls += 1
            else:
                waits = self._reinit_backoff_seconds
                wait_time = waits[min(self._reinit_attempts, len(waits) - 1)]
                logger.warning(
                    f"Re-initialization attempt {self._reinit_attempts + 1} of "
                    f"{self._max_reinit_attempts} in {wait_time:.1f} seconds.")
            if not self._waits_to_retry:
                self._retry_at = time.monotonic() + wait_time
                return False
            if self._pause(wait_time):
                return False  # stop() was called; nothing was tried

        if self._initialize_resources(is_reinit=True):
            return True
        if self._capture_permanently_failed:
            return False  # The source closed

        reason = self._unavailable_reason() or getattr(self._output, "unavailable_reason", lambda: None)()
        if reason is not None:
            self._suspend(reason)
            return False

        # Unexplained. Also the state of a display that is going to sleep, for
        # the seconds before Windows says so, and the budget outlasts those.
        self._suspended_reason = None
        self._reinit_attempts += 1
        logger.warning(f"Re-initialization attempt {self._reinit_attempts} failed.")
        if self._reinit_attempts >= self._max_reinit_attempts:
            self._capture_permanently_failed = True
            self._last_capture_error_message = (
                f"Re-initialization failed after {self._max_reinit_attempts} attempts: "
                f"{self._init_error}")
            logger.error(self._last_capture_error_message)
            self._close_gap("failed", self._last_capture_error_message)
        return False

    def _pause(self, seconds: float) -> bool:
        """Wait. True if stop() cut it short, which it can on the capture thread."""
        thread, bus = current_thread(), self.__dict__.get("_shared_bus")
        if thread is getattr(self, "_capture_thread", None):
            return _wait_or_stop(self._stop_capture_event, seconds)
        return _wait_or_stop(bus._stopping if bus is not None and thread is bus._thread else None, seconds)

    def _reconnect_output(self) -> bool:
        """Find the display again. True for a source that is not a display."""
        reconnect = getattr(self._output, "reconnect", None)
        return True if reconnect is None else reconnect()

    def _disconnected_reason(self) -> str:
        return f"the display {getattr(self._output, 'devicename', '')} is disconnected"

    def _unavailable_reason(self) -> Optional[str]:
        """Why nothing could be captured at the moment, if Windows can say."""
        if getattr(self._output, "recorded", False):
            return None
        if not getattr(self._output, "connected", True):
            return self._disconnected_reason()
        return describe_desktop_access().blocked_reason

    def _rebuild_if_unavailable(self) -> None:
        """After an acquire was refused: the desktop may be why, and a rebuild
        is then what brings capture back."""
        reason = self._unavailable_reason()
        if reason is not None:
            self._note_recovery_needed(reason)

    def _suspend_if_unavailable(self) -> bool:
        reason = self._unavailable_reason()
        if reason is None:
            return False
        self._note_recovery_needed("output change")
        self._suspend(reason)
        return True

    def _suspend(self, reason: str) -> None:
        """Wait for the desktop to come back instead of counting failures."""
        if self._suspended_reason is None:
            self._suspend_polls = 0
        self._suspended_reason = reason
        self._reinit_attempts = 0
        self._last_capture_error_message = f"Capture is suspended: {reason}"
        if self._gap_suspended:
            return  # Already announced; only the reason may have changed
        self._gap_suspended = True
        logger.warning(f"{self._last_capture_error_message} It resumes by itself.")
        if self.is_capturing:
            # What waits there is no longer what the screen shows. The ordered
            # policies keep theirs: those frames did happen.
            if self._tile_stream is not None:
                self._gap_frames_dropped += self._tile_stream.interrupt(only_latest=True)
            elif self._queue_policy == "latest":
                self._gap_frames_dropped += self._drain_frame_queue()
        self._open_gap()
        self._report_gap("suspended", reason, None)

    def _recovered(self) -> None:
        """Capture works again: forget the outage and report it."""
        reason = self._suspended_reason or self._gap_reason
        # The quiet spell was the outage, not a still screen.
        self._last_frame_time = None
        self._close_gap("recovered", reason or self._last_recovery_reason or "unspecified")

    def _open_gap(self) -> None:
        if self._gap_started_qpc is None:
            from rapidshot.frame import _qpc_now
            self._gap_started_qpc = _qpc_now()

    def _close_gap(self, state: str, reason: str) -> None:
        self._suspended_reason = None
        if self._gap_started_qpc is None:
            return
        from rapidshot.frame import _qpc_now
        gap = self._report_gap(state, reason, _qpc_now())
        history = self.__dict__.setdefault(
            "_capture_gaps", collections.deque(maxlen=self._GAP_HISTORY))
        with self._capture_lock:
            history.append(gap)
            counters = self._stream_counter_state()
            counters["capture_gaps"] += 1
            counters["capture_gap_ms"] += gap.duration_ms
        self._gap_started_qpc = None
        self._gap_reason = None
        self._gap_suspended = False
        self._gap_frames_dropped = 0

    def _report_gap(self, state: str, reason: str, ended_qpc: Optional[int]) -> CaptureGap:
        """Describe the current gap, and queue the user's callback for it."""
        from rapidshot.frame import _qpc_freq
        started = self._gap_started_qpc
        if state == "suspended":
            self._gap_reason = reason
        gap = CaptureGap(
            state=state, reason=reason, started_qpc=started, ended_qpc=ended_qpc,
            duration_ms=None if ended_qpc is None else (ended_qpc - started) * 1000.0 / _qpc_freq(),
            suspended=self._gap_suspended, frames_dropped=self._gap_frames_dropped,
            generation=self._generation)
        callback = self.on_capture_gap
        if callback is not None:
            self._dup_lock().pending.append((callback, gap))
        return gap

    def region_to_memory_region(self, region: Tuple[int, int, int, int], rotation_angle: int, output: Output):
        """
        Convert a screen region to memory region based on rotation angle.
        
        Args:
            region: Region to convert (left, top, right, bottom)
            rotation_angle: Rotation angle (0, 90, 180, 270)
            output: Output device
            
        Returns:
            Converted region
        """
        left, top, right, bottom = region

        if rotation_angle != output.rotation_angle:
            raise AssertionError(
                f"Rotation mismatch: capture reports {rotation_angle} but output is {output.rotation_angle}"
            )

        # `region` is in desktop coordinates, which follow the rotation; the
        # duplicated texture is in the panel's native orientation and is
        # `surface_size` big. At 90/270 the two are transposed, so each formula
        # must reverse an axis by that axis's own extent: at 90 the texture's
        # rows run along the desktop's width (= surface_height), at 270 its
        # columns run along the desktop's height (= surface_width).
        #
        # These used to subtract the other dimension. On any non-square panel
        # a full-screen region then mapped outside the texture -- 1080x1920
        # desktop at 270 gave left = -840 -- and CopySubresourceRegion silently
        # skipped the copy, handing back a stale frame.
        surface_width, surface_height = output.surface_size

        if rotation_angle == 0:
            return (left, top, right, bottom)
        if rotation_angle == 90:
            return (top, surface_height - right, bottom, surface_height - left)
        if rotation_angle == 180:
            return (
                surface_width - right,
                surface_height - bottom,
                surface_width - left,
                surface_height - top,
            )
        if rotation_angle == 270:
            return (
                surface_width - bottom,
                left,
                surface_width - top,
                right,
            )

        raise ValueError(f"Invalid rotation angle: {rotation_angle}. Must be 0, 90, 180, or 270.")

    def grab(self, region: Optional[Tuple[int, int, int, int]] = None, *,
             with_id: bool = False, now: bool = False) -> Optional[Union[np.ndarray, Any]]: # Any can be PooledBuffer
        """
        Grab a single frame from the screen.
        Uses the memory pool if the requested region matches the pool's buffer configuration.
        
        Args:
            region: Region to capture (left, top, right, bottom). 
                    If None, uses self.region.
            with_id: Return ``(frame, frame_id)`` instead, the second a
                :class:`~rapidshot.FrameId`, or ``(None, None)`` when there is
                no frame.
            now: Copy what is on the screen at this moment, changed or not, rather
                than wait for something to change. Never ``None``: it raises if it
                cannot. For the first picture of a still screen, say, or one after
                a pause. Slower than a normal grab, so not for every frame. Always
                8-bit SDR and without the mouse pointer; protected video is black.
                Not for a camera on a window. Needs rapidshot-native 0.10.0.
            
        Raises:
            RapidShotError: with ``now=True``, there is no picture of now: the PC is
                locked, the display is asleep or gone.

        Returns:
            None if there was no update, or on error; see ``raise_on_failure`` of
            :func:`rapidshot.create`. Otherwise a
            :class:`~rapidshot.memory_pool.PooledBuffer`, or an
            :class:`~rapidshot.memory_pool.OwnedFrame` where no pooled buffer
            can serve: a rotated display, a ``BGRA`` region, or every buffer
            still held. Both have ``release()``. A plain NumPy array with
            ``pool_output=False``, and a CuPy one with ``output_memory="gpu"``,
            have none.
        """
        # Checked here rather than inside _grab(): that method has a catch-all
        # handler which would swallow this into a None return, hiding a caller
        # bug that stalls capture.
        self._ensure_no_live_frame("grab()")
        self._refuse_while_capturing("grab()")

        # None goes down as None: the camera's region is read inside the lock,
        # after any rebuild that call performs. Read here, a grab that rebuilt
        # for a new resolution or window size cropped the new frame to the old
        # region.
        if region is not None:
            region = self._normalize_region(region)
        if now:
            frame, frame_id = self._grab_now(region)
            return (self._releasable(frame), frame_id) if with_id else self._releasable(frame)
        frame, frame_id = self._grab_identified(region) if with_id else (self._grab(region), None)
        if frame is None:
            self._no_image("grab()")
        frame = self._releasable(frame)
        return (frame, frame_id) if with_id else frame

    def grab_view(self, region: Optional[Tuple[int, int, int, int]] = None) -> Optional[FrameView]:
        """
        Look at the newest image without copying it. ::

            view = camera.grab_view()
            if view is not None:                    # None when nothing has changed
                with view:
                    blue, green, red, _ = view.pixels[y, x]

        For a program that reads some pixels of an image. To read all of them,
        :meth:`grab` is faster. Only what Windows reports as changed is brought
        from the GPU, as long as no other method took an image in between.

        ``pixels`` is read-only BGRA, whatever the camera's ``output_color``, upright on a
        rotated display, and 8-bit: an HDR picture is converted whole, so there a view
        saves little. The camera can go on capturing while views are held.

        Args:
            region: Region to capture (left, top, right, bottom). If None, uses
                ``self.region``.

        Returns:
            A :class:`~rapidshot.FrameView` to release, or None if there was no update, or
            on an error, as for :meth:`grab`.

        Raises:
            PoolExhaustedError: ``pool_size_frames`` views are in use.
        """
        self._ensure_no_live_frame("grab_view()")
        self._refuse_while_capturing("grab_view()")
        if region is not None:
            region = self._normalize_region(region)
        with self._dup_lock():
            self._view_surfaces.check_available()       # before the acquire, which uses up an update
            view = self._grab_locked(region, view=True)
            if view is None:
                self._no_image("grab_view()")
            return view

    def _view_locked(self, region) -> FrameView:
        """A view of the image just acquired."""
        duplicator, device = self._duplicator, self._device
        area = self.region_to_memory_region(region, self.rotation_angle, self._output)
        size = area[2] - area[0], area[3] - area[1]
        source_format = self._stagesurf.format_of(duplicator.texture)
        if not hdr.is_supported(source_format):
            raise RapidShotError(f"the desktop duplicated as DXGI format {source_format}, which a view cannot show")
        instance, number = (getattr(duplicator, name, None) for name in ("instance_id", "frame_serial"))
        known = instance is not None and number is not None
        protected = bool(duplicator.protected_content_detected)
        series = (instance, area, source_format)
        surfaces = self._view_surfaces
        if known:
            # No rectangle at all is no information.
            usable = duplicator.dirty_rects and not protected
            surfaces.note(series, number, self._dirty_rects_for(area) if usable else None)
        surface = surfaces.take(lambda: StageSurface(output=self._output, device=device))
        try:
            boxes = surfaces.missing(surface, size) if known else [(0, 0, *size)]
            surface.holds = None
            surface.unmap()
            stage = surface.stage
            stage.ensure(self._output, device, size, source_format)
            stage.color = self._color_for(source_format)
            stage.copy_bgra_regions(device.im_context, duplicator.texture, area, boxes)
            duplicator.release_frame()
            pixels = surface.map(surfaces.free)
        except BaseException:
            surfaces.free.append(surface)
            raise
        if known and not protected:
            surface.holds = (series, number)
        if self.rotation_angle:
            pixels = np.rot90(pixels, k=-(self.rotation_angle // 90))
        return FrameView(pixels, region, self._last_frame_id)

    def _forget_view_surfaces(self) -> None:
        self._view_surfaces.close()
        self._view_surfaces = _ViewSurfaces(self._view_surfaces.count)

    def _releasable(self, frame):
        """``frame``, with a ``release()`` where ``pool_output`` promises one."""
        if getattr(self, "_pool_output", True) and type(frame) is np.ndarray:
            return frame.view(OwnedFrame)
        return frame

    def grab_with_changes(
        self, region: Optional[Tuple[int, int, int, int]] = None, *, tight_rectangles: bool = False,
    ) -> Optional[ChangedFrame]:
        """Grab a CPU BGRA8 SDR image and lease it with its exact changed tiles.

        The first image for this camera or coordinate space reports all tiles.
        An acquired byte-identical image has an empty change map. A call that
        delivers no image returns None, as in :meth:`grab`.

        Release the returned frame when its pixels and views are no longer
        used. Calls are serialized per camera. The caller serializes camera
        start, stop and release with one-shot capture.
        """
        with self._dup_lock():
            self._require_exact_capture("grab_with_changes()")
            self._warn_of_two_histories(self._tile_history)
            if region is not None:
                region = self._normalize_region(region)
            frame = self._grab_locked(region)
            if frame is None:
                return self._no_image("grab_with_changes()")

            history = self._change_history
            try:
                source_format = self._stagesurf.dxgi_format
                if source_format != hdr.DXGI_FORMAT_B8G8R8A8_UNORM:
                    raise ValueError("Exact tiles require a BGRA8 SDR capture surface")
                if history is None:
                    history = self._change_history = _ChangeHistory()
                duplicator = self._duplicator
                instance_id = getattr(duplicator, "instance_id", None)
                source = (instance_id, self._generation, source_format) if instance_id is not None else None
                changes = history.update(
                    frame.array if isinstance(frame, PooledBuffer) else frame,
                    source=source,
                    serial=getattr(duplicator, "frame_serial", None),
                    region=self.region if region is None else region,
                    output_size=(self.width, self.height),
                    dirty_rects=duplicator.dirty_rects,
                    move_rects=duplicator.move_rects,
                    accumulated_frames=int(duplicator.accumulated_frames),
                    present_time_qpc=int(duplicator.last_present_time) or None,
                    rotation=self.rotation_angle,
                    tight_rectangles=tight_rectangles,
                    frame_id=self._last_frame_id,
                )
                return ChangedFrame(frame, changes)
            except BaseException:
                if history is not None:
                    history.clear()
                if isinstance(frame, PooledBuffer):
                    frame.release()
                raise

    def _warn_of_two_histories(self, other) -> None:
        if other is None or self._told_of_two_histories:
            return
        self._told_of_two_histories = True
        warn_caller(
            "This program calls both grab_tiles() and grab_with_changes() of one camera. Each tells what changed "
            "since its own last image; in RapidShot 3.0 both tell what changed since the last image of either. "
            "To keep them apart, make two trackers with camera.track_changes(), and call one method on each.",
            FutureWarning)

    def _require_exact_capture(self, operation):
        if self.released:
            raise StateError("A released camera cannot capture exact tiles")
        self._refuse_while_shared(operation)
        capture_thread = getattr(self, "_capture_thread", None)
        if self.is_capturing or (capture_thread is not None and capture_thread.is_alive()):
            raise ValueError(
                f"{operation} is for one-shot capture only. A running stream delivers exact tiles with "
                "start(tiles=True) and get_latest_tiles().")
        self._require_exact_source()
        self._ensure_no_live_frame(operation)

    def _require_exact_source(self):
        if self.nvidia_gpu or self.output_color != "BGRA":
            raise ValueError("Exact tiles require CPU BGRA8 SDR output")

    def grab_tiles(
        self, region: Optional[Tuple[int, int, int, int]] = None, *,
        tight_rectangles: bool = False, audit_every: int = 0,
    ) -> Optional[TiledFrame]:
        """Grab exact CPU BGRA tiles with an on-demand snapshot of the entire region.

        Only candidate tiles are staged when DXGI metadata is usable. When most
        of the screen changes, the frame is copied once and kept whole. Returned
        tile pixels are read-only. Materialize a crop or full image for an
        independently owned array. Release each lease to free its slot.
        ``audit_every`` counts eligible metadata-guided acquisitions, with zero
        disabling audits. An acquired identical image still returns a lease.
        """
        if not isinstance(audit_every, int) or isinstance(audit_every, bool) or audit_every < 0:
            raise ValueError("audit_every must be a non-negative integer")
        with self._dup_lock():
            self._require_exact_capture("grab_tiles()")
            self._warn_of_two_histories(self._change_history)
            if region is not None:
                region = self._normalize_region(region)
            self._last_tile_capture_cost = None
            # Refused before the acquire, so exhausted slots never consume an
            # update. The slot itself is taken once a frame has arrived.
            if not self._tile_lease_slots.has_available():
                raise PoolExhaustedError("No tile snapshot slots available. Release a tiled frame.")

            if self._tile_history is None:
                self._tile_history = _TiledHistory()
            frame = self._grab_tiled_locked(self._tile_history, region, tight_rectangles, audit_every)
            if frame is None:
                self._no_image("grab_tiles()")
            return frame

    def track_changes(self, region: Optional[Tuple[int, int, int, int]] = None) -> ChangeTracker:
        """
        A change history of its own for one part of the program. ::

            with camera.track_changes() as ocr, camera.track_changes((0, 800, 600, 1080)) as chat:
                while running:
                    frame = ocr.grab_tiles()            # or ocr.grab_with_changes()
                    ...

        :meth:`grab_tiles` and :meth:`grab_with_changes` each compare with the last
        image that method returned, whoever asked for it. Both methods of a
        :class:`~rapidshot.ChangeTracker` compare with the last image that
        *tracker* returned. So they can be mixed, and several trackers do not
        take changes away from each other.

        All trackers share one private image. What one of them captured, the
        others get without another capture. Each is first given what the screen
        shows, with every tile listed. That can restart the capture of the display
        once, if another call already had the last image of a still screen.

        Other calls on the camera, such as :meth:`grab`, still take updates: an
        image they took is not offered to a tracker, and its next map covers it.
        While a stream runs, use :meth:`add_reader` instead.

        Args:
            region: The part of the screen it reads, ``(left, top, right, bottom)``,
                inside the region the camera captures. Tiles are counted from its
                corner. To capture less, give :func:`~rapidshot.create` a region.

        Raises:
            ValueError: If the camera does not deliver CPU BGRA images, or the
                region is not inside the captured one.
            RuntimeError: If the camera was released.
        """
        with self._dup_lock():
            if self.released:
                raise StateError("track_changes() called on a released camera")
            self._require_exact_source()
            if region is not None:
                region = self._region_of_the_stream(region)
            screen = self._tracked()
            if screen is None:
                screen = _TrackedScreen()
                self._tracked_screen = weakref.ref(screen)
            return ChangeTracker(self, screen, region, self._tile_lease_slots.count)

    def _tracked(self) -> Optional[_TrackedScreen]:
        return None if self._tracked_screen is None else self._tracked_screen()

    def _tile_histories(self) -> list:
        """The one behind :meth:`grab_tiles` and the one the trackers share, if they exist."""
        tracked = self._tracked()
        return [history for history in (self._tile_history, tracked and tracked.history) if history is not None]

    def _grab_tiled_locked(self, history, region=None, tight_rectangles=False, audit_every=0, lease=True):
        """One tiled grab. A failed one says nothing about the screen, so the
        history starts over with a whole image."""
        frame = None
        try:
            frame = self._grab_locked(region, tiled=(history, tight_rectangles, audit_every, lease))
            return frame
        finally:
            if frame is None and not self._last_grab_unchanged:
                history.clear()

    def change_audit_stats(self) -> ChangeAuditStats:
        """Return cumulative audit counts for this camera's tiled capture history."""
        with self._dup_lock():
            history = self._tile_history
            return ChangeAuditStats() if history is None else history.audit_stats

    def _lease_tiles_locked(self, region, history, tight_rectangles, audit_every, lease):
        """Take a lease slot for the acquired frame, and keep it only if one is returned."""
        if not lease:       # A stream takes one when a reader takes the frame
            return self._read_tiled_locked(region, history, tight_rectangles, audit_every, None)
        release_slot = self._tile_lease_slots.take()
        delivered = False
        try:
            frame = self._read_tiled_locked(region, history, tight_rectangles, audit_every, release_slot)
            delivered = True
            return self._tile_lease_slots.note(frame)
        finally:
            if not delivered:
                release_slot()

    def _read_tiled_locked(self, region, history, tight_rectangles, audit_every, release_slot):
        duplicator = self._duplicator
        stage = self._stagesurf
        mapped = None
        try:
            source_format = stage.format_of(duplicator.texture)
            if source_format != hdr.DXGI_FORMAT_B8G8R8A8_UNORM:
                raise _TileCaptureValueError("Exact tiles require a BGRA8 SDR capture surface")
            instance_id = getattr(duplicator, "instance_id", None)
            source = (instance_id, self._generation, source_format) if instance_id is not None else None
            protected = bool(getattr(duplicator, "protected_content_detected", False))
            plan = history.plan(
                source=source, serial=getattr(duplicator, "frame_serial", None),
                region=region, output_size=(self.width, self.height),
                dirty_rects=duplicator.dirty_rects, move_rects=duplicator.move_rects,
                accumulated_frames=int(duplicator.accumulated_frames),
                present_time_qpc=int(duplicator.last_present_time) or None,
                rotation=self.rotation_angle, audit_every=audit_every,
                force_full="protected_content" if protected or self._tile_protected else False,
                frame_id=self._last_frame_id,
            )
            self._tile_protected = protected
            copied = ()
            pixels = None
            if plan.read_indices:
                memory_region = self.region_to_memory_region(region, self.rotation_angle, self._output)
                width = memory_region[2] - memory_region[0]
                height = memory_region[3] - memory_region[1]
                stage.ensure(self._output, self._device, (width, height), source_format)
                if len(plan.read_indices) == len(plan.rectangles):
                    copied = ((0, 0, width, height),)
                else:
                    columns = (plan.size[0] + TILE_SIZE - 1) // TILE_SIZE
                    copied = _merged_boxes(plan.read_indices, plan.rectangles, columns)
                stage.copy_bgra_regions(self._device.im_context, duplicator.texture, memory_region, copied)

            if duplicator._frame_acquired:
                duplicator.release_frame()

            if copied:
                mapped = stage.map()
                pixels = stage.bgra_view(mapped)
                if self.rotation_angle:
                    pixels = np.rot90(pixels, k=-(self.rotation_angle // 90))

            def read_tile(index, rect):
                left, top, right, bottom = rect
                return pixels[top:bottom, left:right]

            frame = history.update(plan, read_tile, tight_rectangles=tight_rectangles, release_token=release_slot,
                                   pixels=pixels)
            self._last_tile_capture_cost = {
                "gpu_readback_bytes": sum((r - l) * (b - t) * 4 for l, t, r, b in copied),
                "gpu_copy_operations": len(copied),
                "history_bytes_written": history.last_update_bytes,
                "history_bytes_retained": frame.changes.size[0] * frame.changes.size[1] * 4,
            }
            return frame
        finally:
            try:
                if mapped is not None:
                    stage.unmap()
            finally:
                if duplicator._frame_acquired:
                    duplicator.release_frame()

    def _checkout_output_buffer(self, width: int, height: int):
        """A pooled buffer for the converted frame, or None if not in use.

        On by default since 2.0. The buffer must be released by whoever receives
        it; ``rapidshot.create(pool_output=False)`` restores the pre-2.0
        behaviour of allocating a fresh array per frame, which costs ~1.6 ms on
        a 1080p RGB frame but needs no release.
        """
        if (not self._pool_output or not self._processor.converts_output
                or not getattr(self._processor, "accepts_output_target", False)):
            # A backend that cannot write into a target (CuPy) allocates its
            # own result. Checking a buffer out anyway allocated a host pool of
            # pool_size_frames full frames and took and returned one per frame
            # for nothing.
            return None

        shape = (height, width, self._processor.output_channels)
        pool = self._output_pool
        if pool is None or tuple(pool.buffer_shape) != shape:
            if pool is not None:
                pool.destroy_pool()
            from rapidshot.memory_pool import NumpyMemoryPool
            pool = NumpyMemoryPool(shape, np.uint8, self._output_pool_size)
            self._output_pool = pool
        try:
            return pool.checkout()
        except PoolExhaustedError:
            # Every buffer is still out with a caller. Fall back to allocating,
            # which is slower but always correct -- far better than blocking
            # capture or recycling a buffer somebody is still reading.
            logger.debug("Output pool exhausted; allocating for this frame.")
            return None

    def _staging_pool_size(self, pool_size_frames: int) -> int:
        """How many BGRA staging buffers the pool actually needs.

        A **converting** mode releases its staging buffer inside the same
        ``grab()``: the caller receives the *output* buffer and the staging one
        is, in `_grab_locked`'s own words, "finished with either way".
        `_grab_locked` runs under the duplication lock, so exactly one staging
        buffer is ever in flight and the other ``pool_size_frames - 1`` are
        unreachable. At 2560x1600 that was **49.2 MB** of buffers nothing could
        hand out, allocated at ``create()`` for every RGB camera.

        **BGRA is the exception, and the reason the pool is sized this way at
        all.** It converts nothing, so the staging buffer *is* the frame the
        caller receives and holds until release -- and in video mode the
        capture thread checks out more of them to fill
        ``_pooled_frames_deque``. Those need the full count, and
        ``pool_size_frames`` keeps meaning exactly what it documents there.

        This is the argument already made for :meth:`_scratch_staging_buffer`,
        which is one buffer for one reason: only one grab runs at a time.
        """
        processor = getattr(self, "_processor", None)
        converts = getattr(processor, "converts_output", None)
        if converts is None:
            # Sized before a processor exists, or one that cannot say. Assume
            # the worst case rather than guess: guessing high wastes buffers,
            # guessing low exhausts the pool at runtime.
            return pool_size_frames
        if getattr(self, "_pool_output", True) and not converts:
            return pool_size_frames
        return 1

    def _fit_requested_region(self) -> Tuple[int, int, int, int]:
        """The region to capture after a rebuild, at the current resolution.

        The caller's explicit request -- ``create(region=...)`` or
        ``start(region=...)`` -- when it still fits; otherwise the full screen.
        The request itself is kept either way, so a resolution that drops and
        comes back restores it instead of forgetting it.

        Previously a rebuild reset the region to the constructor's, which lost
        any region given to ``start()``, and an ``_on_output_change`` whose
        user region no longer fit raised ``ValueError`` out of the rebuild.
        """
        full = (0, 0, self.width, self.height)
        requested = self.__dict__.get("_requested_region")
        if requested is None and getattr(self, "_region_set_by_user", False):
            # Flagged as the user's without a recorded request: the region
            # currently set is the request.
            requested = self.region
        self._region_set_by_user = requested is not None
        if requested is None:
            return full
        left, top, right, bottom = requested
        if right <= self.width and bottom <= self.height:
            return tuple(requested)
        logger.warning(
            f"Requested region {tuple(requested)} does not fit the new "
            f"{self.width}x{self.height} resolution; capturing the full screen "
            "until it does.")
        return full

    def _staging_shape(self, region: Tuple[int, int, int, int]) -> Tuple[int, int, int]:
        """(rows, columns, 4) of the BGRA staging read for a desktop *region*.

        The staging surface holds the region in the **panel's** orientation --
        ``region_to_memory_region`` of it -- and the processor rotates to the
        desktop's afterwards. At 90 and 270 degrees those are transposed.

        Every staging buffer used to be sized from the desktop region instead.
        The processor refuses a buffer of the wrong shape, so on a rotated
        portrait display every grab() failed: silently, as a black BGRA frame,
        until processing errors were made to raise; after that, as None and a
        recovery that failed the same way until capture gave up.
        """
        left, top, right, bottom = region
        # Only the extent, which depends on the rotation alone: every formula in
        # region_to_memory_region keeps it at 0 and 180 degrees and transposes it
        # at 90 and 270. Going through that method read the output's descriptor
        # on every grab(), an idle poll included.
        if self.rotation_angle in (90, 270):
            return (right - left, bottom - top, 4)
        return (bottom - top, right - left, 4)

    def _scratch_staging_buffer(self, height: int, width: int):
        """A BGRA staging buffer for a region the pool does not cover.

        ``grab(region=...)`` whose shape differs from the pool's allocated a
        fresh buffer on every call. The allocation itself is cheap; filling it
        is not, because every page faults on first touch -- measured here at
        0.15 ms for a 400x400 region and 1.9 ms at 2560x1600, which is 77-94%
        of the cost of writing the buffer at all. It is the same effect
        ``pool_output`` exists to avoid, on the path that was still paying it.

        Reused **only when the processor converts the frame**. Then this buffer
        is a pure intermediate and the caller receives a different array. BGRA
        does no conversion, so this buffer *is* the frame that goes back to the
        caller, and reusing it would hand successive callers the same memory --
        the aliasing the pooled path raises ``BufferReleasedError`` to prevent.
        So BGRA keeps allocating per frame, which for that mode is the price of
        a frame the caller owns.

        One buffer rather than a pool: ``_grab_locked`` runs under the
        duplication lock, so only one grab can be using it at a time. It costs
        one region-sized buffer, held until the shape changes or the camera is
        released, and nothing at all for a camera that never grabs off-pool.
        """
        shape = (height, width, 4)

        if not self._processor.converts_output:
            if self.nvidia_gpu:
                cp = _require_cupy()
                return cp.empty(shape, dtype=cp.uint8)
            return np.empty(shape, dtype=np.uint8)

        scratch = getattr(self, "_scratch_staging", None)
        if scratch is None or scratch.shape != shape:
            if self.nvidia_gpu:
                cp = _require_cupy()
                scratch = cp.empty(shape, dtype=cp.uint8)
            else:
                scratch = np.empty(shape, dtype=np.uint8)
            self._scratch_staging = scratch
        return scratch

    def _sync_accumulator(self, memory_region):
        """Drop the accumulated frame unless this frame directly follows it.

        Returns the identity of the current frame, which the caller records
        with :meth:`_record_accumulator_frame` once the processor has actually
        folded it in.

        The accumulator is a converted copy of the last frame ``grab()``
        processed, and this frame's dirty rects describe the change since the
        *previous frame the duplicator acquired*. The two are the same frame
        only if nothing else acquired one in between. ``shot()`` and
        ``grab_frame()`` both do, and patching onto the accumulator after them
        produced a frame that was 99.5% the older image: every pixel changed in
        the frame they consumed was missed, with nothing to show for it.

        Checking the sequence rather than invalidating at each of those call
        sites covers every consumer at once, including ones added later. A new
        duplicator (an output change or a recovery) has a new ``instance_id``,
        so it can never be taken for a continuation of the old one either.

        Shape alone is not identity for the region, too. Alternating between
        two same-sized regions would otherwise patch one region's dirty rects
        onto the other region's pixels.
        """
        duplicator = self._duplicator
        serial = getattr(duplicator, "frame_serial", None)
        frame = None if serial is None else (getattr(duplicator, "instance_id", None), serial)
        follows = (frame is not None
                   and getattr(self, "_accumulator_frame", None) == (frame[0], frame[1] - 1))
        # A duplicator that cannot say which frame this is gets no benefit of
        # the doubt: an unnecessary full conversion is slow, a wrong patch is
        # silently wrong.
        if getattr(self, "_accumulator_region", None) != memory_region or not follows:
            invalidate = getattr(self._processor, "invalidate_accumulator", None)
            if invalidate is not None:
                invalidate()
            self._accumulator_region = memory_region
        # Forgotten until the processor has absorbed this frame. If anything
        # between here and there fails, the accumulator still holds the older
        # frame, and it must not be recorded as holding this one.
        self._accumulator_frame = None
        return frame

    def _record_accumulator_frame(self, frame) -> None:
        """Note that the accumulator now reflects ``frame``, as returned by
        :meth:`_sync_accumulator`."""
        self._accumulator_frame = frame

    def _dirty_rects_for(self, memory_region) -> Optional[list]:
        """This frame's dirty rects, translated into the staging surface.

        DXGI reports them in desktop coordinates, but the staging surface holds
        only ``memory_region`` — ``CopySubresourceRegion`` already cropped it.
        So the rects have to be clipped to that region and rebased to its
        top-left, or they would address the wrong pixels whenever a region is in
        use, and outside the buffer entirely when it is off-origin.

        Returns None when the metadata is unavailable, which the processor
        reads as "convert everything".

        A frame whose move rects are **unknown** is treated the same way, for
        the same reason: `None` from the duplicator means the metadata could
        not be read, not that there was none of it -- that is `[]`. Since every
        `None` is a genuine error rather than an ordinary empty frame, the
        full convert it forces is rare.

        A frame carrying **move** rects is treated the same way. The compositor
        satisfied part of it by copying pixels already on screen, and DXGI does
        not repeat those regions in the dirty rects -- so patching by dirty rect
        alone would leave the moved region showing the previous frame. Redrawing
        everything is the only answer that is right without implementing the
        copy, and it costs nothing where move rects never appear.

        Measured on this machine (Windows 11, 2560x1600): across 3,768 frames of
        window dragging and page scrolling, DWM reported **zero** move rects,
        with the metadata readable on every frame. With everything composited
        into per-window surfaces there is nothing left for a screen-to-screen
        blit to optimise. This branch is correctness insurance for the
        configurations where that is not true, not a path this hardware takes.
        """
        # `[]` is "the frame carried no move metadata"; `None` is "it could
        # not be read". The duplicator distinguishes them deliberately, and a
        # truthiness check collapsed the two -- so an unreadable frame was
        # patched by dirty rect alone, leaving any moved region showing the
        # previous contents with nothing to say so. Unknown is treated as
        # "there may have been moves", which is how unreadable *dirty*
        # metadata is already treated three lines below.
        moves = getattr(self._duplicator, "move_rects", None)
        if moves is None or moves:
            return None

        rects = getattr(self._duplicator, "dirty_rects", None)
        if not rects:
            return rects if rects is None else []

        left, top, right, bottom = memory_region
        clipped = []
        for rl, rt, rr, rb in rects:
            nl, nt = max(rl, left), max(rt, top)
            nr, nb = min(rr, right), min(rb, bottom)
            if nl < nr and nt < nb:
                clipped.append((nl - left, nt - top, nr - left, nb - top))
        return clipped

    def _dup_lock(self) -> DuplicationLock:
        """The duplication lock, created on first use if __init__ did not run.

        Test doubles are built with object.__new__ and never see __init__.
        """
        lock = self.__dict__.get("_duplication_lock")
        if lock is None:
            lock = self._duplication_lock = DuplicationLock()
        return lock

    def _refuse_while_capturing(self, caller: str) -> None:
        """Single-shot capture is not available while start() is running.

        The capture thread owns the duplicator for as long as it runs. A
        concurrent grab() would compete with it for frames, and grab_frame()
        would hold a DXGI frame the thread then cannot acquire past.

        grab() used to be meant to redirect to get_latest_frame() here, but the
        flag it tested was never set, so it raced the capture thread instead.
        A clear error is better than a redirect: the latest frame is a plain
        array with no release(), which code written for grab() would call.
        """
        self._refuse_while_shared(caller)
        if (getattr(self, "is_capturing", False)
                and current_thread() is not getattr(self, "_capture_thread", None)):
            raise StateError(
                f"{caller} called while continuous capture is running. The "
                "capture thread owns the duplicator until stop(); read frames "
                "with get_latest_frame(), or call stop() first."
            )

    def _refuse_while_shared(self, caller: str) -> None:
        bus = self.__dict__.get("_shared_bus")
        if bus is not None and bus._uses_the_camera():
            raise StateError(
                f"{caller} called while the camera is shared. The frame bus from share() captures "
                "until it is closed; read from it with bus.tensors() or bus.frames(), or close it first.")

    def share(self, *, slots: int = 9) -> "SharedFrameBus":
        """
        Capture once, on the GPU, for several consumers. ::

            with camera.share() as bus:
                detector = bus.tensors((640, 640), dtype="float16", fit="letterbox")
                recorder = bus.frames(max_in_use=2, max_rate=30)

        Each reader runs on a thread of its own, at its own pace, and gets the
        newest frame. One that is slow or stopped holds up neither capture nor
        the others. Until the bus is closed the camera cannot be used otherwise.

        It costs one copy of the surface on the GPU, so with a single consumer
        :meth:`grab_frame` or :class:`~rapidshot.TensorStream` is faster.

        Args:
            slots: The most frames kept on the GPU: one for the capture, one for
                each reader of tensors, and ``max_in_use`` for each reader of
                frames. They are only made when needed.

        Returns:
            A running :class:`~rapidshot.SharedFrameBus`. Close it when done.

        Raises:
            RuntimeError: The camera is capturing, shared or released, a frame of
                :meth:`grab_frame` is not released, or ``rapidshot-native`` is
                missing or older than 0.8.0.
        """
        from rapidshot.frame_bus import SharedFrameBus
        bus = SharedFrameBus(self, slots=slots)
        with self._dup_lock():
            if self.released:
                raise StateError("share() called on a released camera")
            self._refuse_while_capturing("share()")
            self._ensure_no_live_frame("share()")
            previous = getattr(self, "_capture_thread", None)
            if previous is not None and previous.is_alive():
                raise StateError("share() called while the thread of a stopped stream is still running")
            self._shared_bus = bus
            return bus._start()

    def _ensure_no_live_frame(self, caller: str) -> None:
        """
        Refuse to start a capture while a Frame still holds the desktop texture.

        DXGI would fail the acquire with DXGI_ERROR_INVALID_CALL, which gives no
        hint about the actual cause. Failing here names the problem instead.
        """
        live = self._live_frame
        if live is not None and not live.released:
            raise StateError(
                f"{caller} cannot start: a Frame from grab_frame() has not been "
                "released. DXGI cannot acquire the next frame while a reference "
                "to the previous desktop surface is outstanding. Use `with "
                "camera.grab_frame() as frame:` so release happens automatically."
            )
        self._live_frame = None

    def grab_frame(self, region: Optional[Tuple[int, int, int, int]] = None, *, now: bool = False):
        """
        Capture a frame and hand back its GPU texture, skipping the CPU copy.

        This is the GPU-resident path. Unlike :meth:`grab`, no staging read and
        no color conversion happen — the caller receives the ``ID3D11Texture2D``
        DXGI produced, ready to pass to a GPU consumer (inference runtime,
        hardware encoder).

        The returned :class:`~rapidshot.frame.Frame` owns that texture for a
        bounded window and **must be released**. DXGI cannot acquire the next
        frame while a reference to the previous surface is outstanding, so a
        frame that is never released stalls capture completely. Use it as a
        context manager::

            with camera.grab_frame() as frame:
                do_gpu_work(frame.d3d11_texture)

        Args:
            region: Region metadata for the frame (left, top, right, bottom).
                Note the texture is the full desktop surface; the region is
                recorded on the frame rather than applied to the texture, since
                cropping would require a GPU copy this path exists to avoid.
            now: What is on the screen at this moment, changed or not, as for
                :meth:`grab`. The frame is ``B8G8R8A8_UNORM`` and upright, with
                ``rotation_angle`` 0, on every display, and has no dirty rectangles.
                Its :attr:`~rapidshot.Frame.cursor` is that of the last normal frame.

        Returns:
            A Frame, or None if no new content was available.

        Raises:
            RuntimeError: If a previous Frame has not been released yet.
            RapidShotError: with ``now=True``, there is no picture of now.
        """
        self._refuse_while_shared("grab_frame()")     # whose live frame is no mistake of the caller
        self._ensure_no_live_frame("grab_frame()")
        self._refuse_while_capturing("grab_frame()")

        if region is not None:
            region = self._normalize_region(region)

        with self._dup_lock():
            frame = self._grab_frame_now(region) if now else self._grab_frame_locked(region)
        if frame is None:
            self._no_image("grab_frame()")
        return frame

    # -- the screen as it is now, through native/core/src/screen.rs ---------

    def _now(self, region) -> Tuple[Tuple[int, int, int, int], Tuple[int, int]]:
        """The region, and where the display is on the desktop."""
        if getattr(self._output, "recorded", False):
            raise ValueError("now=True copies the screen of this PC; this camera plays a recording")
        if hasattr(self._output, "hwnd"):
            raise ValueError("now=True copies the screen, where other windows may cover this one; "
                             "it needs a camera on a display")
        ext = native.require()
        if not hasattr(ext, "ScreenTexture"):
            raise NativeExtensionError(
                "now=True requires rapidshot-native >= 0.10.0; the installed extension is "
                f"{native.extension_version() or 'an unknown version'}. Upgrade it, or rebuild it "
                "if you build it yourself.")
        if self.released:
            raise StateError("now=True: the camera was released")
        if self._capture_permanently_failed:
            raise self._failure()
        try:
            left, top, *size = ext.display_area(self._output.devicename)
        except RuntimeError as error:
            raise RapidShotError(str(error)) from error
        if tuple(size) != (self.width, self.height):
            # Nobody has told us yet: only the next normal frame would.
            self._note_recovery_needed(f"the display is {size[0]}x{size[1]} now")
        if self._needs_reinit and not self._attempt_reinitialization():
            raise CaptureInterruptedError(f"capture is interrupted: {self._suspended_reason or self._init_error}")
        if tuple(size) != (self.width, self.height):
            raise CaptureInterruptedError(f"the display is changing to {size[0]}x{size[1]}")
        return self.region if region is None else self._normalize_region(region), (left, top)

    def _now_options(self) -> dict:
        return {"cursor": True} if self.cursor else {}

    def _grab_now(self, region):
        from rapidshot.frame import _qpc_now

        with self._dup_lock():
            region, origin = self._now(region)
            width, height = region[2] - region[0], region[3] - region[1]
            asked = _qpc_now()
            try:
                pixels = native.require().screen_pixels(origin[0] + region[0], origin[1] + region[1], width, height,
                                                        **self._now_options())
            except RuntimeError as error:
                raise RapidShotError(f"cannot copy the screen: {error}") from error
            # One of its own: the camera's keeps the last frame, to update it in part.
            if self._now_processor is None:
                self._now_processor = Processor(output_color=self.output_color, nvidia_gpu=self.nvidia_gpu)
            mapped = DXGI_MAPPED_RECT(width * 4, np.frombuffer(pixels, np.uint8).ctypes.data)
            frame, _ = self._now_processor.process(mapped, width, height, (0, 0, width, height), 0)
            self._sequence += 1
            return frame, FrameId(self._camera_id, self._sequence, self._generation, asked)

    def _grab_frame_now(self, region):
        from rapidshot.frame import Frame, _qpc_now
        from rapidshot.frame_bus import _texture_at

        region, origin = self._now(region)
        # The converters know a surface by its address and source_id. One texture for
        # each duplicator keeps that true, and the caller holds one frame at a time.
        source_id = self._duplicator.instance_id
        asked = _qpc_now()
        try:
            if self._now_texture is None or self._now_texture[0] != source_id:
                self._now_texture = source_id, native.require().ScreenTexture(
                    pointer_to_address(self._device.device), self.width, self.height)
            texture = self._now_texture[1]
            texture.update(*origin, **self._now_options())
        except native.require().DeviceLost as error:
            self._now_texture = None
            self._note_recovery_needed("device lost during grab_frame(now=True)")
            raise RapidShotDeviceError(f"the GPU was lost: {error}") from error
        except RuntimeError as error:
            raise RapidShotError(f"cannot copy the screen: {error}") from error
        self._sequence += 1
        frame = Frame(
            texture=_texture_at(texture.texture_address), on_release=lambda: None, region=region,
            present_time_qpc=asked, source_id=source_id, sequence=self._sequence,
            generation=self._generation, cursor=self._cursor_info(), backend=self._backend_name,
            source=self._source, camera_id=self._camera_id,
            surface=Surface(*origin, self.width, self.height, 0))
        self._live_frame = frame
        return frame

    def _grab_frame_locked(self, region):
        """grab_frame() once the duplication lock is held."""
        from rapidshot.frame import Frame

        self._last_grab_unchanged = False

        if self.released:
            return None
        if self._capture_permanently_failed:
            logger.error(f"Capture permanently failed: {self._last_capture_error_message}")
            return None

        if self._needs_reinit and not self._attempt_reinitialization():
            return None

        if not self._is_initialized or self._duplicator is None:
            logger.error("grab_frame() called but capture resources are not initialized.")
            self._note_recovery_needed("capture resources not initialized")
            return None

        # As it stands after any rebuild above, which may have found another size.
        region = self.region if region is None else self._normalize_region(region)

        try:
            self._duplicator.update_frame()
        except RapidShotProtectedContentError as e:
            logger.error(f"Protected content blocks capture: {e}")
            self._last_capture_error_message = str(e)
            self._rebuild_if_unavailable()
            return None
        except (RapidShotReinitError, RapidShotDeviceError) as e:
            logger.warning(f"grab_frame(): {e}. Flagging for re-initialization.")
            self._note_recovery_needed("device or re-init error during grab_frame")
            return None
        except RapidShotSourceClosedError as e:
            self._source_closed(e)
            return None
        except RapidShotError as e:
            logger.error(f"grab_frame(): {e}")
            self._rebuild_if_unavailable()
            return None

        if not self._duplicator.updated:
            # No new content. Any frame that was acquired still has to go back.
            if self._duplicator._frame_acquired:
                self._duplicator.release_frame()
            self._last_grab_unchanged = True
            return None

        duplicator = self._duplicator
        dxgi_format = self._stagesurf.format_of(duplicator.texture)
        frame = Frame(
            texture=duplicator.texture,
            on_release=duplicator.release_frame,
            region=region,
            rotation_angle=self.rotation_angle,
            present_time_qpc=duplicator.last_present_time,
            accumulated_frames=duplicator.accumulated_frames,
            source_id=duplicator.instance_id,
            protected_content=duplicator.protected_content_detected,
            cursor_visible=duplicator.cursor_visible,
            dirty_rects=duplicator.dirty_rects,
            move_rects=duplicator.move_rects,
            rects_coalesced=duplicator.rects_coalesced,
            sequence=self._identify_frame().sequence,
            generation=self._generation,
            cursor=self._cursor_info(),
            dxgi_format=dxgi_format,
            color=self._color_for(dxgi_format),
            backend=self._backend_name,
            source=self._source,
            camera_id=self._camera_id,
            surface=self._surface_on_screen(),
        )
        self._live_frame = frame
        return frame

    def _surface_on_screen(self) -> Optional[Surface]:
        """Where the captured surface is on the desktop. A window's position is
        asked for with each frame, because windows move without a rebuild."""
        origin = self._output.screen_origin()
        if origin is None:
            return None
        return Surface(*origin, *self._output.surface_size, self.rotation_angle)

    def _identify_frame(self) -> FrameId:
        """Number the image just acquired. Called once for each, by every path.

        At the acquire rather than on delivery: an image that is then lost, to
        an exhausted pool or a failed copy, leaves a gap that shows it existed.
        """
        self._sequence += 1
        return FrameId(self._camera_id, self._sequence, self._generation,
                       _int_attr(self._duplicator, "last_present_time"))

    def _cursor_info(self):
        """Snapshot the duplicator's cursor state into a plain CursorInfo.

        Copied rather than referenced because the duplicator mutates its Cursor
        in place on the next acquire, so a frame holding the live object would
        silently start describing a later cursor.
        """
        from rapidshot.frame import CursorInfo

        duplicator = self._duplicator
        cursor = getattr(duplicator, "cursor", None)
        if cursor is None:
            return CursorInfo(visible=bool(getattr(duplicator, "cursor_visible", False)))
        position = getattr(cursor, "PointerPositionInfo", None)
        shape_info = getattr(cursor, "PointerShapeInfo", None)
        point = getattr(position, "Position", None) if position is not None else None

        shape = getattr(cursor, "Shape", None)
        shape_type = int(getattr(shape_info, "Type", 0) or 0) if shape_info is not None else 0
        shape_size = ((int(shape_info.Width), int(shape_info.Height))
                      if shape_info is not None and hasattr(shape_info, "Width") else None)
        shape_pitch = int(getattr(shape_info, "Pitch", 0) or 0) if shape_info is not None else 0

        # `Pitch`, `Width` and `Height` are the driver's, and they are handed
        # to the caller beside the shape bytes -- so this is vouching for a
        # description it has not checked. Nothing inside RapidShot indexes the
        # buffer with them, which is exactly why a mismatch is invisible here
        # and a crash in whoever walks the buffer by `shape_pitch`.
        #
        # A description that does not fit its buffer is not handed out at all:
        # "no shape available" is something a consumer already handles, and
        # half-describing a buffer is what produces the over-read.
        if shape is not None and shape_size is not None and shape_pitch:
            if shape_pitch * shape_size[1] > len(shape):
                logger.warning(
                    "cursor shape metadata does not fit its buffer "
                    "(pitch %d x height %d > %d bytes); reporting no shape",
                    shape_pitch, shape_size[1], len(shape))
                shape, shape_pitch, shape_size = None, 0, None

        return CursorInfo(
            visible=bool(getattr(duplicator, "cursor_visible", False)),
            position=((int(point.x), int(point.y)) if point is not None else None),
            hotspot=((int(shape_info.HotSpot.x), int(shape_info.HotSpot.y))
                     if shape_info is not None and hasattr(shape_info, "HotSpot") else None),
            shape=shape,
            shape_type=shape_type,
            shape_size=shape_size,
            shape_pitch=shape_pitch,
        )

    @property
    def generation(self) -> int:
        """How many times this camera has rebuilt its capture resources.

        0 until the first recovery. Compare against :attr:`Frame.generation` to
        detect that a held frame predates a rebuild.
        """
        return self._generation

    @property
    def last_capture_error(self) -> str:
        """Why the most recent capture failed, or ``""`` if none has.

        ``grab()`` returns None and ``shot()`` returns False both when nothing
        changed on screen and when capture failed; this is what tells the two
        apart. Kept until the next failure replaces it.
        """
        return self._last_capture_error_message

    @property
    def last_present_time(self) -> int:
        """QPC ticks when the compositor presented the newest captured frame.

        0 before the first frame, and again after a rebuild until the new
        duplicator delivers one. ``dxcam_compat`` reads this for DXcam's
        ``latest_frame_time``; it looked for it here, found nothing -- the value
        only ever lived on the duplicator -- and so reported 0 on every real
        camera. Its test passed because the fake camera it used defined the
        attribute.
        """
        return int(getattr(self._duplicator, "last_present_time", 0) or 0)

    @property
    def recovery_count(self) -> int:
        """Successful recoveries so far.

        Equal to :attr:`generation`; kept as a separate name because one reads
        as an identity for frames and the other as a health counter for the
        camera. A steadily climbing value on an otherwise idle machine is worth
        investigating -- capture is being torn down and rebuilt repeatedly.
        """
        return self._recovery_count

    @property
    def last_recovery_reason(self) -> "Optional[str]":
        """Why the most recent rebuild happened, or None if there has been none.

        A short human-readable cause -- access lost, mode change, device
        removed. Recorded when the rebuild is *scheduled*, so it survives to be
        read after the rebuild succeeds.
        """
        return self._last_recovery_reason

    def _note_recovery_needed(self, reason: str) -> None:
        """Record why a rebuild was scheduled. Does not itself rebuild."""
        self._last_recovery_reason = reason
        self._needs_reinit = True
        self._open_gap()

    @property
    def suspended_reason(self) -> Optional[str]:
        """Why capture is waiting for the desktop to come back, or None if it is not.

        Set while the display is asleep, the session locked or the monitor
        unplugged. ``grab()`` returns None and a stream delivers nothing until
        then; both carry on by themselves.
        """
        return self._suspended_reason

    @property
    def capture_gaps(self) -> Tuple[CaptureGap, ...]:
        """The last 64 finished stretches the camera could not capture, oldest first.

        Every rebuild after a loss is one, however short. Set
        :attr:`on_capture_gap` to be told as they happen, and see
        :attr:`stream_stats` for totals.
        """
        with self._capture_lock:
            return tuple(self.__dict__.get("_capture_gaps", ()))

    def record(self, path, *, region: Optional[Tuple[int, int, int, int]] = None) -> Recorder:
        """
        Write everything this camera captures to a file, until the recording is stopped. ::

            with camera.record("bug.rsrec"):
                camera.start()
                time.sleep(10)
                camera.stop()

        What is written are the images as Windows delivers them, before any conversion, and what it
        says about them. :class:`~rapidshot.Recording` plays the file back, on this PC or another.
        Recording captures nothing by itself: capture as usual meanwhile, in any way except
        ``now=True``, which goes past it.

        **The file contains what was on the screen**, passwords and messages included.

        Args:
            path: The file to make, usually ``.rsrec``. It must not exist.
            region: The only part to save, in the camera's coordinates. The camera's own by default.

        Returns:
            A :class:`~rapidshot.Recorder`, to ``stop()`` or use with ``with``. Releasing the camera
            stops it too.

        Raises:
            FileExistsError: there is such a file.
            RuntimeError: the camera is already recorded, or released.
        """
        with self._dup_lock():
            if self.released:
                raise StateError("record() called on a released camera")
            if self._recorder is not None:
                raise StateError(f"this camera is already recorded, to {self._recorder.path}")
            if region is not None:
                region = self._normalize_region(region)
            recorder = Recorder(self, path, region, StageSurface)
            self._recorder = recorder
            if self._duplicator is not None:
                self._duplicator = recorder._tap(self._duplicator)
            return recorder

    def _end_recording(self, recorder) -> None:
        with self._dup_lock():
            if self._recorder is recorder:
                self._recorder = None
                if getattr(self._duplicator, "_recorder", None) is recorder:
                    self._duplicator = self._duplicator._inner

    def grab_cursor(self):
        """
        Get cursor information.
        
        Returns:
            Cursor information
        """
        return self._duplicator.cursor

    def shot(
        self,
        image_ptr: Any,
        region: Optional[Tuple[int, int, int, int]] = None,
        buffer_size: Optional[int] = None,
    ) -> bool:
        """
        Capture directly into a caller-provided memory buffer.

        The buffer receives pixels in this instance's ``output_color`` format,
        matching what :meth:`grab` returns. Size it as
        ``width * height * channels`` where ``channels`` is 4 for BGRA/RGBA,
        3 for RGB/BGR and 1 for GRAY -- :attr:`bytes_per_frame` computes this
        for you.

        Prefer passing a NumPy array (or any sized buffer object): its size is
        read directly and validated before anything is written. A bare pointer
        carries no size, so one is only accepted together with ``buffer_size``.

        Args:
            image_ptr: Destination buffer -- a NumPy array, ctypes array,
                bytearray/memoryview, or a raw pointer plus ``buffer_size``
            region: Region to capture (left, top, right, bottom)
            buffer_size: Destination size in bytes; required only for raw pointers

        Returns:
            True if a new frame was written, False if there was no new content
            or the capture failed

        Raises:
            ValueError: If the destination is too small or its size is unknowable
            NotImplementedError: On the GPU backend (``output_memory="gpu"``)
        """
        if image_ptr is None:
            raise ValueError("image_ptr cannot be None")
        self._refuse_while_capturing("shot()")
        processor = getattr(self, "_processor", None)
        if processor is not None and not processor.supports_direct_output:
            # Refused before capturing. Found later, the backend's error was a
            # capture failure: False, and a rebuild scheduled that cannot help.
            raise NotSupportedError(
                "shot() writes into host memory, which the GPU backend "
                "(output_memory='gpu') does not support; use grab() instead"
            )

        if region is None:
            region = self.region
        else:
            # Validate without adopting it. _validate_region() also assigns
            # self.region, so a one-off shot(region=...) used to change the
            # region every later grab() and start() captured.
            region = self._normalize_region(region)

        # Validate the destination up front, before any capture work. Deferring
        # this to the processor would make it fire only on the calls that
        # actually receive new frame content -- so an undersized buffer would
        # quietly return False on a static desktop and only raise later, once
        # something on screen happened to change.
        self._validate_destination(image_ptr, region, buffer_size)

        written = self._shot(image_ptr, region, buffer_size)
        if not written:
            self._no_image("shot()", "returned False, as if nothing were new")
        return written

    def _validate_destination(self, image_ptr, region, buffer_size) -> int:
        """
        Check that a shot() destination is large enough, before capturing.

        Args:
            image_ptr: Destination buffer or pointer
            region: Region that will be captured
            buffer_size: Caller-declared size in bytes, if any

        Returns:
            The required size in bytes

        Raises:
            ValueError: If the destination is too small, or its size is unknown
        """
        required = self.bytes_per_frame(region)
        address, detected_size = describe_destination(image_ptr)
        # 0 is an address as far as pointer_to_address is concerned, so
        # checks for None let `shot(0, buffer_size=n)` through to a memmove
        # into address 0: an access violation that ends the process.
        if not address:
            raise ValueError("shot() destination pointer is null")

        known_sizes = [s for s in (detected_size, buffer_size) if s is not None]
        if not known_sizes:
            raise ValueError(
                f"Cannot verify destination size for shot(): {region[2] - region[0]}x"
                f"{region[3] - region[1]} in {self.output_color} needs {required} "
                "bytes. Pass a NumPy array (or any sized buffer), or supply "
                "buffer_size explicitly -- writing through an unsized pointer "
                "risks corrupting memory."
            )

        smallest = min(known_sizes)
        if smallest < required:
            raise ValueError(
                f"Destination buffer is too small for shot(): {smallest} bytes "
                f"provided, {required} needed for {region[2] - region[0]}x"
                f"{region[3] - region[1]} in {self.output_color} "
                f"({self.channels} channel(s))."
            )
        return required

    @property
    def output_memory(self) -> str:
        """Where :meth:`grab` puts the pixels: ``"cpu"`` (NumPy) or ``"gpu"`` (CuPy).

        What it is, also where ``create(nvidia_gpu=True)`` could not be had."""
        return "gpu" if self.nvidia_gpu else "cpu"

    @property
    def channels(self) -> int:
        """Number of channels frames from this instance carry."""
        return self._processor.output_channels

    @property
    def timeout_ms(self) -> int:
        """
        How long each acquire waits for the compositor to present a new frame.

        This trades CPU against throughput, and the trade is steep in one
        direction only. Measured on a 100 Hz output against a source presenting
        at ~610 updates/s:

        =========  ======  ======  ======
        timeout      fps    hit%    CPU%
        =========  ======  ======  ======
        0           127.8    2.4%   68.6
        1           119.2   74.5%   19.5
        5           118.2   95.3%   18.9
        10          118.9  100.0%   15.7
        =========  ======  ======  ======

        Frame rate barely moves across that range; CPU moves by more than 4x.
        Polling at ``0`` is what DXcam does -- it reached 134 fps at 66% CPU in
        the same comparison, so the extra frames are real, they are just
        expensive. Set ``0`` if capture is the only thing the machine is doing
        and you want every frame the compositor produces; leave the default if
        capture is one stage of a pipeline that needs its cores.

        Note that frames beyond the display's refresh rate were never shown as
        distinct images: useful as extra temporal samples for a model, redundant
        for a recorder.

        Reproduce with ``benchmarks/compare_libraries.py``.
        """
        return self._timeout_ms

    @timeout_ms.setter
    def timeout_ms(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(
                f"timeout_ms must be a non-negative int, got {value!r}"
            )
        self._timeout_ms = value
        # Apply to the live duplicator too, so the change takes effect on the
        # next acquire rather than at the next rebuild.
        if self._duplicator is not None:
            self._duplicator.timeout_ms = value

    def bytes_per_frame(self, region: Optional[Tuple[int, int, int, int]] = None) -> int:
        """
        Size in bytes that :meth:`shot` writes for *region*.

        Use this to allocate a destination buffer that is guaranteed to fit.

        Args:
            region: Region to measure; defaults to this instance's region

        Returns:
            Required buffer size in bytes
        """
        if region is None:
            region = self.region
        else:
            region = self._normalize_region(region)
        width = region[2] - region[0]
        height = region[3] - region[1]
        return width * height * self.channels

    def _shot(self, image_ptr, region, buffer_size=None) -> bool:
        """shot() under the duplication lock."""
        with self._dup_lock():
            return self._shot_locked(image_ptr, region, buffer_size)

    def _shot_locked(
        self,
        image_ptr,
        region: Tuple[int, int, int, int],
        buffer_size: Optional[int] = None,
    ) -> bool:
        """
        Internal implementation of shot.

        Args:
            image_ptr: Destination buffer or pointer to one
            region: Region to capture (left, top, right, bottom)
            buffer_size: Destination size in bytes, if known

        Returns:
            True if successful, False otherwise
        """
        self._ensure_no_live_frame("shot()")

        # The same contract as grab(): a capture that cannot happen returns
        # False and says why in last_capture_error; only a caller's mistake --
        # an unusable destination, rejected before this point -- raises. This
        # used to handle access loss and let everything else escape, so
        # protected content made shot() raise where grab() returned None, and a
        # camera that had given up or was mid-recovery was used as if healthy.
        if self.released:
            return False
        if self._capture_permanently_failed:
            logger.error(f"shot(): capture permanently failed: {self._last_capture_error_message}")
            return False
        if self._needs_reinit and not self._attempt_reinitialization():
            return False
        if not self._is_initialized or self._duplicator is None:
            self._note_recovery_needed("capture resources not initialized")
            return False

        try:
            duplication_healthy = self._duplicator.update_frame()
        except (RapidShotReinitError, RapidShotDeviceError) as e:
            # Access lost / device reset: rebuild, then let the caller retry.
            logger.warning(f"shot(): {e}. Rebuilding capture resources.")
            self._last_capture_error_message = str(e)
            self._open_gap()
            self._on_output_change()
            return False
        except RapidShotSourceClosedError as e:
            self._source_closed(e)
            return False
        except RapidShotError as e:
            # Protected content included: no rebuild can fix that while the
            # content is on screen.
            logger.error(f"shot(): {e}")
            self._last_capture_error_message = str(e)
            return False

        if duplication_healthy:
            frame_needs_release = self._duplicator._frame_acquired
            mapped_rect = None
            try:
                if not self._duplicator.updated:
                    # No new content within the acquire timeout. That is the
                    # normal state of a static desktop, not an output change --
                    # rebuilding here used to stall every idle shot() call.
                    return False

                self._identify_frame()  # Numbered like any other, though shot() cannot say so
                _region = self.region_to_memory_region(region, self.rotation_angle, self._output)
                _width = _region[2] - _region[0]
                _height = _region[3] - _region[1]

                self._prepare_stage((_width, _height))

                source_region = D3D11_BOX(
                    left=_region[0],
                    top=_region[1],
                    right=_region[2],
                    bottom=_region[3],
                    front=0,
                    back=1,
                )

                self._device.im_context.CopySubresourceRegion(
                    self._stagesurf.texture,
                    0,
                    0,
                    0,
                    0,
                    self._duplicator.texture,
                    0,
                    ctypes.byref(source_region),
                )

                if frame_needs_release and self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
                    frame_needs_release = False

                mapped_rect = self._stagesurf.map()
                try:
                    if self.rotation_angle == 0:
                        self._processor.process2(
                            image_ptr,
                            mapped_rect,
                            _width,
                            _height,
                            buffer_size,
                        )
                    else:
                        self._shot_rotated(image_ptr, mapped_rect, _width, _height)
                finally:
                    self._stagesurf.unmap()
                return True
            except Exception as e:
                # The destination was validated before capturing, so a failure
                # from here on is the capture's -- a device that stopped
                # answering, a mapping with no pointer -- and handled as grab()
                # handles it: logged, recorded, recovery scheduled.
                logger.error(f"shot(): capture failed: {e}")
                self._last_capture_error_message = f"shot() failed: {e}"
                self._note_recovery_needed("unhandled error during shot")
                return False
            finally:
                if frame_needs_release and self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
        else:
            self._on_output_change()
            return False

    def _prepare_stage(self, dim) -> None:
        """Size the staging surface for this copy, in the captured format.

        On an HDR desktop the duplicated texture is FP16 or R10G10B10A2, not
        BGRA8. The staging surface follows it and converts to BGRA8 on map,
        through the display's SDR white level (rapidshot.core.hdr); copying
        into a BGRA8 surface instead failed silently and returned black.
        """
        source_format = self._stagesurf.format_of(self._duplicator.texture)
        if not hdr.is_supported(source_format):
            raise RapidShotError(
                f"the desktop duplicated as DXGI format {source_format}, which the "
                "CPU capture paths cannot convert")
        self._stagesurf.ensure(self._output, self._device, dim, source_format)
        color = self._color_for(source_format)
        if color is not None:
            self._stagesurf.color = color

    def _color_for(self, source_format: int):
        """The display's HDR state and SDR white, for a non-BGRA8 surface.

        None for BGRA8: an ordinary desktop is never asked. Refreshed about
        once a second otherwise, as the SDR white slider can move mid-capture.
        """
        if source_format == hdr.DXGI_FORMAT_B8G8R8A8_UNORM:
            return None
        now = time.monotonic()
        if getattr(self._output, "recorded", False):
            self._display_color = self._output.display_color()
        elif self._display_color is None or now - self._display_color_at > 1.0:
            fresh = hdr.display_color(self._output.devicename)
            key = (getattr(self._duplicator, "instance_id", None), source_format)
            held = self._display_color
            # Windows reports an HDR switch before the duplication stops
            # delivering the old mode's frames: on an RTX 4060 an FP16 frame
            # came back labelled sRGB half a second before HDR went off.
            # Every switch so far has also invalidated the duplication, and a
            # new one is read afresh; so a flip reported for the same
            # duplication and surface format describes frames still to come,
            # not this one. Held for at most 5 s, in case a switch ever leaves
            # the duplication alive. An SDR white change is not a flip, and
            # applies at once.
            if (held is not None and fresh.hdr != held.hdr
                    and key == getattr(self, "_display_color_key", None)):
                if getattr(self, "_display_color_flip_since", None) is None:
                    self._display_color_flip_since = now
                if now - self._display_color_flip_since < 5.0:
                    fresh = None
            if fresh is not None:
                self._display_color = fresh
                self._display_color_key = key
                self._display_color_flip_since = None
            self._display_color_at = now
        if (hdr.clipped_at_nominal_white(source_format, self._display_color)
                and not self._warned_hdr_clip):
            self._warned_hdr_clip = True
            message = (
                "HDR is on, but this display duplicates as R10G10B10A2 clipped at "
                f"80 nits: everything brighter -- SDR white at "
                f"{self._display_color.sdr_white_nits:.0f} nits included -- comes back "
                "clipped before RapidShot sees it. Seen on platforms without full "
                "Windows HDR support (Intel Comet Lake, for one); turn HDR off for "
                "exact colours.")
            logger.warning(message)
            # Also a warning proper: the "rapidshot" logger has only a
            # NullHandler, so without logging configured the record above is
            # never seen -- which is how the HDR test desktop ran.
            warnings.warn(message, hdr.HdrClippedWarning, stacklevel=2)
        return self._display_color

    def _shot_rotated(self, image_ptr, mapped_rect, width: int, height: int) -> None:
        """shot() on a rotated display: turn the frame, then copy it across.

        The direct path converts straight into the caller's memory, but it
        writes the staging surface as-is -- the panel's orientation. On a
        rotated display that is not what grab() returns, which is the promise
        shot() makes: at 180 degrees every pixel was in the wrong place, and at
        90 and 270 the bytes were a transposed image the caller's
        ``(height, width, channels)`` view would shear.

        Rotating in place is not possible (90 and 270 change the shape), so
        this takes the processor's rotated frame and copies it. One frame-sized
        allocation, on a path that was producing wrong pixels without it.

        The size is re-checked rather than assumed. ``_validate_destination``
        sizes the buffer before capturing and the rotated frame should have
        exactly that many bytes -- but "should" was the whole argument, and
        ``describe_destination`` was already returning the size this then threw
        away. Getting it wrong writes past the end of the caller's memory,
        which is the failure `shot()` itself refuses two checks earlier.
        """
        frame, _ = self._processor.process(
            mapped_rect, width, height, (0, 0, width, height),
            self.rotation_angle, None)
        frame = np.ascontiguousarray(frame)
        address, detected_size = describe_destination(image_ptr)
        if not address:
            raise ValueError("Invalid destination pointer for shot copy")
        if detected_size is not None and detected_size < frame.nbytes:
            raise ValueError(
                f"Destination buffer is too small for shot() on a rotated "
                f"display: {detected_size} bytes provided, {frame.nbytes} "
                f"needed for the rotated {frame.shape} frame."
            )
        ctypes.memmove(address, frame.ctypes.data, frame.nbytes)

    def _grab(self, region: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        """_grab_locked() under the duplication lock.

        The capture thread and grab() both land here, so this is the one place
        that has to serialise them.
        """
        with self._dup_lock():
            return self._grab_locked(region)

    def _grab_identified(self, region: Optional[Tuple[int, int, int, int]] = None):
        """``_grab()`` and the frame's id, read before another grab replaces it."""
        with self._dup_lock():
            frame = self._grab(region)
            return (None, None) if frame is None else (frame, self._last_frame_id)

    def _grab_locked(self, region: Optional[Tuple[int, int, int, int]] = None, *, tiled=None, view=False):
        """
        Grab a frame with a specific region with improved error handling.

        Args:
            region: Region to capture (left, top, right, bottom)

        Returns:
            ndarray: Captured frame
        """
        # Set only where the duplicator says the screen did not change. Every
        # other None -- protected content, a DXGI error, a pending rebuild --
        # saw nothing, so it confirms nothing (see _confirm_newest).
        self._last_grab_unchanged = False
        if self.released:
            return None         # Going on would rebuild it, and take the display from the next camera
        try:
            if self._capture_permanently_failed:
                logger.error(f"Capture is permanently failed: {self._last_capture_error_message}")
                return None

            if self._needs_reinit:
                if not self._attempt_reinitialization():
                    if self._suspended_reason is None and self._retry_at is None:
                        logger.error(
                            "Re-initialization failed, current grab cannot proceed. "
                            f"Permanent failure: {self._capture_permanently_failed}"
                        )
                    return None

            if not self._is_initialized or self._duplicator is None:
                logger.error("Attempted to grab frame but capture resources are not initialized.")
                self._note_recovery_needed("capture resources not initialized")
                return None

            # The camera's region, as it stands after any rebuild above.
            if region is None:
                region = self.region
            elif tiled is not None or view:
                # A recovery can have replaced the output since the public
                # method validated this explicit region.
                try:
                    region = self._normalize_region(region)
                except ValueError as error:
                    raise _TileCaptureValueError(str(error)) from error

            pooled_buffer_wrapper = None
            output_wrapper = None
            output_array_for_region = None
            can_use_pool = False

            if tiled is None and not view:
                staging_shape = self._staging_shape(region)
                can_use_pool = bool(self.memory_pool and tuple(self.memory_pool.buffer_shape) == staging_shape)
                # Refused before the acquire, so an exhausted pool never consumes
                # an update. The buffer itself is taken once a frame has arrived:
                # most calls on a still screen find none, and taking a buffer and
                # giving it back was a tenth of what such a call cost.
                if can_use_pool and not self.memory_pool.has_available():
                    raise PoolExhaustedError("No buffers available in the pool.")

            try:
                self._duplicator.update_frame()
            except RapidShotReinitError as e:
                logger.warning(f"DXGI Re-init error during update_frame: {e}. Flagging for re-initialization.")
                self._note_recovery_needed("DXGI re-init error during update_frame")
                if self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
                return None
            except RapidShotDeviceError as e:
                logger.error(f"DXGI Device error during update_frame: {e}. Flagging for re-initialization.")
                self._note_recovery_needed("DXGI device error during update_frame")
                if self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
                return None
            except RapidShotProtectedContentError as e:
                # Not recoverable by retrying: the OS is refusing while the
                # protected surface is on screen. Do not enter the re-init loop.
                logger.error(f"Protected content blocks capture: {e}")
                self._last_capture_error_message = str(e)
                if self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
                self._rebuild_if_unavailable()
                return None
            except RapidShotDXGIError as e:
                logger.error(f"DXGI error during update_frame: {e}")
                if self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
                self._rebuild_if_unavailable()
                return None
            except RapidShotSourceClosedError as e:
                self._source_closed(e)
                return None
            except RapidShotError as e:
                logger.error(f"RapidShot error during update_frame: {e}")
                if self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
                self._rebuild_if_unavailable()
                return None

            now = time.perf_counter()
            if self._duplicator.updated:
                self._last_frame_time = now
                self._last_frame_id = self._identify_frame()
            else:
                if tiled is not None:
                    protected = bool(getattr(self._duplicator, "protected_content_detected", False))
                    if protected != self._tile_protected:
                        for history in {id(one): one for one in (tiled[0], *self._tile_histories())}.values():
                            history.clear()
                    self._tile_protected = protected
                # Warn about a screen that has actually been still for a while,
                # and say so in seconds. A run of empty acquires is normal at any
                # timeout and says nothing on its own.
                if self._last_frame_time is None:
                    self._last_frame_time = now
                quiet_for = now - self._last_frame_time
                if (quiet_for >= self._quiet_warning_after_s
                        and now - self._last_quiet_warning >= self._quiet_warning_after_s):
                    logger.warning(
                        f"No screen updates for {quiet_for:.1f}s. Desktop "
                        "Duplication only reports changed content, so a still "
                        "screen produces no frames by design."
                    )
                    self._last_quiet_warning = now

                if self._duplicator._frame_acquired:
                    self._duplicator.release_frame()

                self._last_grab_unchanged = True
                return None

            if tiled is not None:
                return self._lease_tiles_locked(region, *tiled)
            if view:
                try:
                    return self._view_locked(region)
                finally:
                    if self._duplicator._frame_acquired:
                        self._duplicator.release_frame()

            frame_needs_release = self._duplicator._frame_acquired
            mapped_rect = None
            try:
                if can_use_pool:
                    pooled_buffer_wrapper = self.memory_pool.checkout()
                    output_array_for_region = pooled_buffer_wrapper.array
                else:
                    logger.debug(
                        f"Region {region} not matching pool config. Using temporary buffer for this grab."
                    )
                    output_array_for_region = self._scratch_staging_buffer(staging_shape[0], staging_shape[1])

                memory_region = self.region_to_memory_region(region, self.rotation_angle, self._output)
                region_width = memory_region[2] - memory_region[0]
                region_height = memory_region[3] - memory_region[1]

                self._prepare_stage((region_width, region_height))

                source_region = D3D11_BOX(
                    left=memory_region[0],
                    top=memory_region[1],
                    right=memory_region[2],
                    bottom=memory_region[3],
                    front=0,
                    back=1,
                )

                self._device.im_context.CopySubresourceRegion(
                    self._stagesurf.texture,
                    0,
                    0,
                    0,
                    0,
                    self._duplicator.texture,
                    0,
                    ctypes.byref(source_region),
                )

                if frame_needs_release and self._duplicator._frame_acquired:
                    self._duplicator.release_frame()
                    frame_needs_release = False

                accumulator_frame = self._sync_accumulator(memory_region)
                output_wrapper = self._checkout_output_buffer(region_width, region_height)
                mapped_rect = self._stagesurf.map()
                final_array, is_pooled_buffer_still_valid = self._processor.process(
                    mapped_rect,
                    region_width,
                    region_height,
                    (0, 0, region_width, region_height),
                    self.rotation_angle,
                    output_array_for_region,
                    dirty_rects=self._dirty_rects_for(memory_region),
                    output_target=None if output_wrapper is None else output_wrapper.array,
                )
                self._record_accumulator_frame(accumulator_frame)
            finally:
                if mapped_rect is not None:
                    self._stagesurf.unmap()
                if frame_needs_release and self._duplicator._frame_acquired:
                    self._duplicator.release_frame()

            if output_wrapper is not None:
                # The converted frame went into a pooled output buffer. The BGRA
                # staging buffer is finished with either way; the output buffer
                # is the caller's until they release it.
                if pooled_buffer_wrapper:
                    pooled_buffer_wrapper.release()
                if is_pooled_buffer_still_valid and final_array is output_wrapper.array:
                    return output_wrapper
                # The processor declined the target (rotation, or a shape it
                # would not write). Hand the buffer straight back rather than
                # leaking it, and return whatever was actually produced.
                output_wrapper.release()
                return final_array

            if can_use_pool and pooled_buffer_wrapper:
                if is_pooled_buffer_still_valid:
                    if not self._pool_output:
                        # `pool_output=False` promises a plain ndarray the
                        # caller owns and never releases. Every converting mode
                        # gets one for free, because conversion allocates. BGRA
                        # converts nothing, so the frame *is* the staging
                        # buffer -- and this used to hand that buffer over
                        # anyway, still pooled.
                        #
                        # Two failures from one line: the caller got a
                        # PooledBuffer where the documentation says ndarray,
                        # and, having been told no release was needed, never
                        # released it. BGRA has no allocating fallback, so
                        # capture stopped after exactly pool_size_frames frames
                        # and returned None from then on, silently.
                        try:
                            return self._frame_array(pooled_buffer_wrapper).copy()
                        finally:
                            pooled_buffer_wrapper.release()
                    return pooled_buffer_wrapper
                pooled_buffer_wrapper.release()
                return final_array

            return final_array

        except _TileCaptureValueError:
            raise
        except PoolExhaustedError:
            logger.warning("Memory pool exhausted during grab. Consider increasing pool_size_frames.")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in _grab: {e}")
            import traceback

            logger.error(traceback.format_exc())
            # Both buffers: the converted-output one is checked out before the
            # processor runs, so a processor that raises would otherwise leak
            # one output buffer per failed frame.
            for wrapper in (locals().get('pooled_buffer_wrapper'),
                            locals().get('output_wrapper')):
                if wrapper and wrapper.state == 'IN_USE':
                    try:
                        wrapper.release()
                    except Exception as rel_e:
                        logger.error(f"Error releasing buffer during exception handling in _grab: {rel_e}")
            self._note_recovery_needed("unhandled error during grab")
            self._last_capture_error_message = f"Unexpected error in _grab: {str(e)}"
            return None

    def _on_output_change(self) -> bool:
        """_on_output_change_locked() under the duplication lock.

        A rebuild replaces the duplicator and staging surface, so it must not
        overlap a grab that is copying out of them.
        """
        if self.released:
            return False
        with self._dup_lock():
            return self._on_output_change_locked()

    def _on_output_change_locked(self) -> bool:
        """
        Rebuild duplication after a display mode change or access loss.

        This is the exclusive-fullscreen path: when a game takes or releases
        exclusive fullscreen, DXGI invalidates the duplication object and
        refuses to hand out a new one until the mode switch settles. Retrying
        immediately in a tight loop (the previous behaviour) either spins the
        CPU or hangs the caller forever, and the surviving stale stage surface
        is what surfaced as the "black screen in fullscreen" symptom.

        Returns:
            True if duplication was rebuilt, False if it could not be within
            the retry budget (caller should treat capture as degraded).
        """
        time.sleep(0.1)  # Wait for Display mode change (Access Lost)

        if self._duplicator is not None:
            self._duplicator.release()
            self._duplicator = None
        self._forget_view_surfaces()
        if self._stagesurf is not None:
            # Must be released, not just rebuilt: after a mode switch the old
            # staging texture is still sized for the previous resolution, and
            # StageSurface.rebuild() keeps an existing texture as-is.
            self._stagesurf.release()
        # Toggling HDR is itself a mode change: ask again rather than convert
        # the new surface with the old SDR white.
        self._display_color = None
        self._display_color_key = None
        self._display_color_flip_since = None

        try:
            if not self._reconnect_output():
                self._note_recovery_needed("display disconnected")
                self._suspend(self._disconnected_reason())
                return False
            self._output.update_desc()
        except RapidShotSourceClosedError as e:
            # A window source that closed: nothing to rebuild against.
            self._source_closed(e)
            return False
        self.width, self.height = self._output.resolution
        self.region = self._fit_requested_region()
        self._validate_region(self.region)
        self.rotation_angle = self._output.rotation_angle
        if self.is_capturing:
            self._rebuild_frame_buffer(self.region)

        for attempt in range(self._max_output_change_retries):
            try:
                # Duplicator first: _build_duplicator may settle on a
                # different adapter, and the stage surface must be created on
                # whichever device ended up owning the duplicated texture.
                # The caller's timeout is carried across the rebuild -- dropping
                # it would silently reset the setting on the first resolution
                # change or display reconnect, a regression that only shows up
                # as "it got slower after I unplugged a monitor".
                candidate = self._build_duplicator()
                try:
                    self._stagesurf.rebuild(
                        output=self._output, device=self._device)
                except Exception:
                    # The duplication interface is live as soon as
                    # _build_duplicator returns. Do not publish it until its
                    # matching stage surface also exists, and never carry a
                    # partial pair into the next retry: DXGI permits only one
                    # active duplication interface per output/process.
                    try:
                        candidate.release()
                    except Exception as cleanup_error:
                        logger.warning(
                            "Failed to release partial duplicator after stage "
                            f"surface rebuild failure: {cleanup_error}"
                        )
                    try:
                        self._stagesurf.release()
                    except Exception as cleanup_error:
                        logger.warning(
                            "Failed to release partial stage surface after "
                            f"rebuild failure: {cleanup_error}"
                        )
                    raise
                self._duplicator = candidate
                # A rebuild like any other: the new duplicator may differ in
                # size, rotation or format, which is what `generation` exists
                # to signal. Only _initialize_resources used to count, so a
                # consumer comparing Frame.generation missed every rebuild made
                # here -- mode changes, access loss in shot(), start(delay).
                self._generation += 1
                logger.info(
                    f"Duplication rebuilt after output change "
                    f"(attempt {attempt + 1}, resolution {self.width}x{self.height})."
                )
                self._recovered()
                return True
            except RapidShotProtectedContentError as e:
                if self._suspend_if_unavailable():
                    return False
                # Retrying cannot help while the protected surface is on screen.
                logger.error(f"Cannot rebuild duplication: {e}")
                self._last_capture_error_message = str(e)
                return False
            except RapidShotSourceClosedError as e:
                self._source_closed(e)
                return False
            except (comtypes.COMError, RapidShotError) as e:
                if self._suspend_if_unavailable():
                    return False
                # DXGI commonly reports UNSUPPORTED/ACCESS_DENIED for a short
                # window while the mode switch is in flight. Back off instead of
                # busy-waiting, and give up rather than hang if it persists.
                wait = min(0.05 * (2 ** attempt), 1.0)
                logger.debug(
                    f"Duplication rebuild attempt {attempt + 1} failed ({e}); "
                    f"retrying in {wait:.2f}s."
                )
                time.sleep(wait)

        self._last_capture_error_message = (
            f"Failed to rebuild duplication after {self._max_output_change_retries} "
            "attempts following an output change."
        )
        logger.error(self._last_capture_error_message)
        self._note_recovery_needed("output change exhausted retries")
        return False

    def start(
        self,
        region: Optional[Tuple[int, int, int, int]] = None,
        target_fps: int = 60,
        video_mode: bool = False,
        delay: float = 0,
        policy: Optional[str] = None,
        max_age_ms: Optional[float] = None,
        tiles: bool = False,
        max_memory_mb: Optional[float] = None,
    ):
        """
        Start capturing frames.

        Args:
            region: Region to capture (left, top, right, bottom)
            target_fps: How often a second to look for a new frame, 29.97 being as
                good as 30. 0 is as often as possible. A screen that updates more
                often than this has updates merged.
            video_mode: Deliver a frame at every tick of ``target_fps``, for a video
                file: while the screen is still the last one is repeated, with the
                same id and time. A stream held up for less than a second makes up
                for it. Needs one more image of memory.
            delay: Seconds to wait before starting, as in DXcam; fractions
                are fine. Capture resources are rebuilt after the wait, since
                the reason to delay is usually a display change that has to
                settle first.
            policy: What happens to frames the consumer has not taken yet.
                None, the default, means ``"latest"`` -- or ``"drop_oldest"``
                with ``video_mode``, which ``"latest"`` cannot be combined
                with.

                - ``"latest"`` (the default since 2.8): one frame waits, and a
                  new one replaces it (``stale_frames_replaced``).
                  :meth:`get_latest_frame` never returns a frame older than
                  the last one it returned, and waits for the next -- as
                  DXcam's does. For a model that should see the screen as it
                  is now: at 240 fps into 60 fps inference, nothing stale
                  queues up. Measured live behind a 60 fps model at
                  2560x1600: 1 MB held instead of 764 MB, 17-24% less capture
                  CPU a frame, and pixels 2-3 ms fresher
                  (``benchmarks/freshness-policies-live-*.md``).
                - ``"drop_oldest"`` (what ``start()`` did before 2.8, and
                  still does with ``video_mode``): up to ``max_buffer_len``
                  frames wait; when the queue is full the oldest is dropped
                  (``consumer_drops``). :meth:`get_latest_frame` takes the
                  newest and leaves the rest, so a consumer faster than the
                  screen then works back through older frames, in reverse.
                - ``"block"``: up to ``max_buffer_len`` frames wait, and none
                  is ever dropped: while the queue is full the capture thread
                  stops capturing. Screen updates in the meantime are merged
                  by Windows into the next frame captured, and counted as
                  ``capture_drops``. Read it in order with
                  :meth:`get_next_frame`, for recording.
            max_age_ms: Hand out no frame unless capture has seen the screen
                showing it within this many milliseconds. A new frame counts
                from its capture, and every poll that finds the screen
                unchanged renews the newest, so a still screen's frame stays
                usable however long ago it was presented. What expires is a
                frame nobody has confirmed lately: capture held back
                (``"block"``), stalled, or rebuilding, or an old frame left in
                a ``"drop_oldest"`` queue. The readers skip those
                (``frames_expired``) and wait for a fresh one, returning None
                if none arrives in time. None, the default, hands out frames
                of any age.
            tiles: Stream exact changed tiles instead of frames. Read them with
                :meth:`get_latest_tiles` or :meth:`get_next_tiles`; every policy
                and ``max_age_ms`` work as above. Needs DXGI capture with CPU
                BGRA output, like :meth:`grab_tiles`, and cannot be combined
                with ``video_mode``, which repeats frames that did not change.
            max_memory_mb: With ``tiles``, the most memory (in units of 10^6
                bytes) to keep for all readers of this stream together. When the
                next image would not fit, memory kept for reuse goes first, then
                the oldest waiting frames of ``"drop_oldest"`` readers, and for a
                ``"block"`` reader capture waits. Frames in use cannot be taken
                back. A limit below ``2 + readers * (2 + pool_size_frames)``
                images of the captured size leaves no room for them and is
                refused, here and by :meth:`add_reader`. Above that they can
                still exceed it, in rare cases or when consumers keep frames of
                closed readers; :meth:`memory_stats` shows it. None, the default,
                sets no limit beyond the queues' lengths.

        Raises:
            ValueError: If delay is negative or not a number, if ``target_fps``
                is not a finite number, if ``policy`` is
                not one of :data:`QUEUE_POLICIES`, if ``max_age_ms`` is not a
                positive number, for ``policy="latest"`` with ``video_mode``,
                for ``tiles`` on a camera or mode that cannot deliver them, or
                for a ``max_memory_mb`` that is not positive, too small, or
                without ``tiles``.
            RuntimeError: If a previous capture thread that ``stop()`` gave up
                on is still running.
        """
        # This said milliseconds while time.sleep() takes seconds, so
        # delay=500 meant to be half a second waited over eight minutes.
        # Seconds is what the code always did and what DXcam means, and the
        # DXcam shim passes the value straight through, so the docstring was
        # the part that was wrong.
        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or delay < 0:
            raise ValueError(f"delay must be a non-negative number of seconds, got {delay!r}")
        _require_target_fps(target_fps)
        policy = default_queue_policy(video_mode) if policy is None else policy
        _validate_queue_policy(policy, max_age_ms, video_mode)
        if max_memory_mb is not None:
            if (isinstance(max_memory_mb, bool) or not isinstance(max_memory_mb, (int, float))
                    or not 0 < max_memory_mb < float("inf")):
                raise ValueError(f"max_memory_mb must be a positive number, got {max_memory_mb!r}")
            if not tiles:
                raise ValueError("max_memory_mb is for tiles=True. A stream of frames keeps at most max_buffer_len.")
        if tiles:
            if video_mode:
                raise ValueError(
                    "tiles=True cannot be combined with video_mode: video_mode repeats "
                    "frames to hold a frame rate, and a repeat changes nothing.")
            self._require_exact_source()

        self._refuse_while_shared("start()")
        if self.is_capturing:
            logger.debug("start() called while capture is already active; ignoring request.")
            return

        self._no_image("start()", "did not say that there will be no image")
        if self.released:
            return

        # A thread stop() gave up on is still holding the duplicator and still
        # writing into the pool. Starting a second one would put two threads on
        # one duplication, which is the race _refuse_while_capturing() exists to
        # prevent -- and this path reaches it with is_capturing already False.
        previous = getattr(self, '_capture_thread', None)
        if previous is not None and previous.is_alive():
            raise StateError(
                "The previous capture thread has not exited yet, so a second "
                "one would compete with it for the duplicator. This follows a "
                f"stop() that gave up after {self._stop_join_timeout_s}s; the "
                "camera cannot capture again until that thread ends."
            )

        if delay != 0:
            time.sleep(delay)
            self._on_output_change()
        # Checked again here as well as at construction: it is a public
        # attribute, and 0 used to build a zero-length queue whose first
        # eviction raised IndexError inside the thread, failing capture for
        # good with "deque index out of range".
        _require_positive_int("max_buffer_len", self.max_buffer_len)
        if region is None:
            region = self.region
        else:
            # Explicitly requested, so a later rebuild restores it; see
            # _fit_requested_region.
            self._requested_region = self._normalize_region(region)
            self._region_set_by_user = True
        self._validate_region(region)
        counters, stream = _new_stream_counters(), None
        if tiles:       # Before anything is running, because the limit may be refused
            stream = _TileStream(
                counters, leases=self._init_args.get("pool_size_frames", 2),
                handed_out=self._tile_lease_slots, size=(self.shot_w, self.shot_h),
                budget=None if max_memory_mb is None else int(max_memory_mb * 1e6), policy=policy,
                max_age_ms=None if max_age_ms is None else float(max_age_ms), limit=self._tile_queue_limit(policy))
            stream.report_failure = self._report_failure
        self.is_capturing = True
        self._queue_policy = policy
        self._max_age_ms = None if max_age_ms is None else float(max_age_ms)

        # Phase 4: Initialize deque for continuous mode
        self._tile_stream = stream
        # Tiles are queued by each reader for itself.
        self._pooled_frames_deque = None if tiles else collections.deque(maxlen=self._queue_limit())
        self._queued_qpc = {}
        self._stream_counters = counters
        self._newest_queued = self._repeat = None
        self._frame_available_event.clear() # Clear before starting
        self._stop_capture_event.clear()

        # region is already validated and is self.region if None was passed
        # The capture thread will use self.region by default if grab is called with None
        
        self._capture_thread = Thread( # Renamed from self.__thread
            target=self._capture_thread_func, # Renamed from __capture
            name="ScreenCaptureThread", # More descriptive name
            args=(region, target_fps, video_mode),
        )
        self._capture_thread.daemon = True
        self._capture_thread.start()

    def _queue_limit(self) -> int:
        """How many frames the continuous-mode queue may hold.

        Normally ``max_buffer_len``. But when the queue holds buffers from the
        *staging* pool -- which is BGRA, the one mode that does no conversion
        and so hands its staging buffer straight to the caller -- the queue
        cannot be allowed to hold more than the pool can spare, or the producer
        runs out of buffers to check out and capture stops dead.

        That is what used to happen: the queue was bounded at 64 while the pool
        held 4, nothing was returned until the queue reached 64, and it never
        could. Continuous BGRA capture produced exactly `pool_size_frames`
        frames and then froze, logging a pool-exhaustion warning per attempt.
        Every other colour mode was unaffected, because its queued frames come
        from the output pool, which falls back to allocating when it runs dry.

        One buffer is always left free for the next grab, which is why this is
        ``pool_size - 1``.

        ``policy="latest"`` holds one frame, whatever ``max_buffer_len`` says.
        """
        if self._queue_policy == "latest":
            return 1
        limit = self.max_buffer_len
        processor = getattr(self, "_processor", None)
        if (processor is None or getattr(processor, "converts_output", True)
                or not getattr(self, "_pool_output", True)):
            # No processor means a half-built camera in a test; a converting
            # one queues output-pool buffers, which fall back to allocating.
            # Without pool_output each frame is an array of its own.
            return limit

        pool = getattr(self, "memory_pool", None)
        pool_size = (pool.num_buffers if pool is not None
                     else self._init_args.get("pool_size_frames", 2))
        if pool_size < 2:
            logger.warning(
                f"pool_size_frames={pool_size} leaves no buffer free while a "
                "frame is queued, so continuous BGRA capture cannot keep "
                "running. Use pool_size_frames=2 or more.")
            return 1

        spare = pool_size - 1
        if spare < limit:
            logger.debug(
                f"Continuous-mode queue limited to {spare} frames by "
                f"pool_size_frames={pool_size}, not max_buffer_len={limit}: "
                "BGRA queues staging-pool buffers, and one must stay free for "
                "the next capture.")
        return min(limit, spare)

    def _tile_queue_limit(self, policy: str, max_buffer_len: Optional[int] = None) -> int:
        """How many tiled frames a reader may have waiting.

        They use no staging buffers, but on a busy screen each is a whole image,
        so by default they are bounded like BGRA frames.
        """
        if policy == "latest":
            return 1
        if max_buffer_len is not None:
            return max_buffer_len
        return min(self.max_buffer_len, max(1, self._init_args.get("pool_size_frames", 2) - 1))

    def add_reader(self, *, region: Optional[Tuple[int, int, int, int]] = None, max_rate: Optional[float] = None,
                   policy: str = "latest", max_age_ms: Optional[float] = None,
                   max_buffer_len: Optional[int] = None) -> TileReader:
        """
        Another consumer of the running ``start(tiles=True)`` stream.

        The screen is still captured once. Each reader queues the same frames
        under its own policy, without copying them, and its change maps are
        relative to the last frame *it* finished. A slow or failing reader does
        not affect the others, with one exception: a ``"block"`` reader is
        promised every frame, so while its queue is full capture waits, for all.

        Add readers after each ``start()``: they end with ``stop()``. The first
        frame is what the screen shows now, and lists every tile. ::

            camera.start(tiles=True)
            ocr = camera.add_reader(region=(0, 800, 600, 1080), max_rate=5)
            log = camera.add_reader(policy="block", max_buffer_len=30)
            # then, each in its own thread: reader.get_latest_tiles(), ...

        Args:
            region: The part of the screen it reads, ``(left, top, right,
                bottom)`` as for :meth:`start` and inside the region captured.
                Its frames have that size, and its tiles are counted from that
                corner, as from ``grab_tiles(region=...)``. It is given a frame
                only when something in the region changed.
            max_rate: At most this many frames a second. With ``"latest"`` the
                newest is handed out when the next one is allowed. The other
                policies queue at most this many. The last change before the
                screen goes still is never left out.
            policy: As for :meth:`start`, which sets it for the camera's own
                :meth:`get_latest_tiles`. If that one is never read, leave it at
                ``"latest"``: with ``"block"`` it would hold capture back.
            max_age_ms: As for :meth:`start`.
            max_buffer_len: How many frames may wait with ``"drop_oldest"`` or
                ``"block"``. One less than ``pool_size_frames`` by default. On a
                busy screen each is a whole image (32 MiB at 4K).

        Returns:
            A :class:`~rapidshot.TileReader`. Close it when done.

        Raises:
            RuntimeError: If no ``start(tiles=True)`` stream is running.
            ValueError: For an unknown policy, a limit that is not positive, or
                a region that is not inside the captured one.
        """
        _validate_queue_policy(policy, max_age_ms, False)
        if max_rate is not None and (isinstance(max_rate, bool) or not isinstance(max_rate, (int, float))
                                     or not 0 < max_rate < float("inf")):
            raise ValueError(f"max_rate must be a positive number of frames a second, got {max_rate!r}")
        if max_buffer_len is not None:
            _require_positive_int("max_buffer_len", max_buffer_len)
        stream = self._running_tile_stream("add_reader()")
        if region is not None:
            region = self._region_of_the_stream(region)
        return stream.add_reader(region=region, max_rate=max_rate, policy=policy, max_age_ms=None if max_age_ms is None else float(max_age_ms),
                                 limit=self._tile_queue_limit(policy, max_buffer_len))

    def on_change(self, callback: Callable[[TiledFrame], Any], *, region: Optional[Tuple[int, int, int, int]] = None,
                  max_rate: Optional[float] = None, policy: str = "latest", max_age_ms: Optional[float] = None,
                  max_buffer_len: Optional[int] = None, tight_rectangles: bool = False) -> ChangeSubscription:
        """
        Call ``callback(frame)`` whenever the screen, or a region of it, changes.

        Needs a running ``start(tiles=True)``, and ends with its ``stop()``. ::

            def read(frame):
                recognise(frame.changes.rectangles, frame.tiles)

            camera.start(tiles=True)
            text = camera.on_change(read, region=(0, 800, 600, 1080), max_rate=5)
            ...
            text.close()

        **The first call is not a change:** it has what the screen shows now,
        with every tile listed, and ``frame.changes.since`` is None. The same
        goes for the first one after capture was interrupted.

        Each subscription has its own thread, which makes one call at a time, and
        its own :meth:`add_reader`. A slow callback therefore delays neither
        capture nor other callbacks. With ``"latest"`` it is next called with the
        newest frame, whose map covers everything since the last call.

        The frame is released when the callback returns, so copy what is needed
        longer. If the callback raises, that is logged and the subscription goes
        on. It is not called again for that frame, but the map of the next one
        includes its changes.

        Args:
            callback: Called with a :class:`~rapidshot.changes.TiledFrame`.
            region, max_rate, max_age_ms, max_buffer_len: As for :meth:`add_reader`.
            policy: ``"latest"``, or ``"drop_oldest"`` to be called for each frame
                captured as long as no more than ``max_buffer_len`` wait. Not
                ``"block"``, with which a slow callback would hold up capture. Use
                :meth:`add_reader` for that.
            tight_rectangles: As for :meth:`get_latest_tiles`.

        Returns:
            A :class:`~rapidshot.ChangeSubscription`, to close it.

        Raises:
            RuntimeError: If no ``start(tiles=True)`` stream is running.
            ValueError: As :meth:`add_reader`, and for ``policy="block"``.
        """
        if not callable(callback):
            raise TypeError(f"callback must be callable, got {type(callback).__name__}")
        if policy == "block":
            raise ValueError('policy="block" would let a slow callback hold up capture, for every reader. '
                             "Use add_reader(policy=\"block\") if each frame is needed.")
        reader = self.add_reader(region=region, max_rate=max_rate, policy=policy, max_age_ms=max_age_ms,
                                 max_buffer_len=max_buffer_len)
        return ChangeSubscription(reader, callback, tight_rectangles)

    def wait_for_change(self, region: Optional[Tuple[int, int, int, int]] = None, *, after: Optional[TiledFrame],
                        timeout: Optional[float] = None, tight_rectangles: bool = False) -> Optional[TiledFrame]:
        """
        Wait until the screen, or a region of it, differs from an earlier frame.

        For scripts that act on the screen and then have to wait for the result,
        instead of ``time.sleep()``. Needs a running ``start(tiles=True)``. ::

            camera.start(tiles=True)
            before = camera.wait_for_change(after=None)     # what it shows now
            click_save()
            dialog = camera.wait_for_change((600, 300, 1300, 800), after=before, timeout=5)
            before.release()
            if dialog is None:
                raise TimeoutError("The dialog did not open")

        ``after`` is what makes this reliable. The dialog may open before the
        call does, and is then returned at once: the comparison is with that
        frame, not with the moment of the call. It is exact, pixel by pixel, also
        when capture was interrupted in between. Something that appeared and was
        gone again before capture looked is not a difference.

        Capture has to run for this to notice anything. If the camera's own
        policy is ``"block"``, keep calling :meth:`get_latest_tiles` as well, or
        a full queue holds capture back.

        The first difference is returned, which can be the first step of an
        animation. To go on waiting, call it again with the frame it returned.

        Args:
            region: The part of the screen to watch, ``(left, top, right,
                bottom)`` inside the region captured. All of it by default.
                What happens elsewhere does not end the wait.
            after: The frame to compare with, from this method or from a reader
                of a stream of this camera, and not released yet. It shows the
                whole of what was captured, so ``region`` need not be the region
                that frame is of. None means nothing was seen yet: what the
                screen shows now is returned, with every tile listed.
            timeout: Seconds to wait at most. None waits for as long as it takes,
                and 0 only compares ``after`` with what capture has seen so far.
            tight_rectangles: As for :meth:`get_latest_tiles`.

        Returns:
            The region as a :class:`~rapidshot.changes.TiledFrame`, whose map lists
            the tiles that differ from ``after``. Release it, or use it in a
            ``with`` block. None if nothing changed in time, or if the stream was
            stopped. If the screen has another size than in ``after``, that counts
            as a change of every tile, with the reason ``"reset"``.

            It is independent of the readers: it does not take their frames, and
            their next maps are not relative to it. It counts against
            ``pool_size_frames`` together with the camera's own reader.

        Raises:
            RuntimeError: If no ``start(tiles=True)`` stream is running.
            BufferReleasedError: If ``after`` was released already.
            ValueError: If ``after`` is no frame of a stream of this camera, for
                a region that is not inside the captured one, or if the screen
                cannot be captured as BGRA8 SDR or no longer has the region.
            PoolExhaustedError: If ``pool_size_frames`` tiled frames are out and
                not released.
            RapidShotError: If capture failed for good meanwhile.
        """
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                    or not 0 <= timeout < float("inf")):
            raise ValueError(f"timeout must be a number of seconds, or None to wait forever; got {timeout!r}")
        base = None
        if after is not None:
            if not isinstance(after, TiledFrame):
                raise TypeError(f"after must be a TiledFrame or None, got {type(after).__name__}")
            base = after._snapshot      # Before asking: another thread may release it
            if after.released:
                raise BufferReleasedError(
                    "The frame given as `after` has been released, so there is nothing left to compare the screen "
                    "with. Release it after wait_for_change(), not before.")
            if base is None or after.frame_id.camera != self._camera_id:
                raise ValueError("after must be a frame of a start(tiles=True) stream of this camera.")
        stream = self._running_tile_stream("wait_for_change()")
        if region is not None:
            region = self._region_of_the_stream(region)
        return stream.wait_for_change(base, region, timeout, tight_rectangles)

    def _running_tile_stream(self, what: str) -> _TileStream:
        stream = self._tile_stream
        if stream is None or stream.closed or not self.is_capturing:
            raise StateError(f"{what} needs a running stream: call start(tiles=True) first.")
        return stream

    def _region_of_the_stream(self, region) -> Tuple[int, int, int, int]:
        """A region for a consumer of the stream, which can only be a part of what is captured."""
        region = self._normalize_region(region)
        left, top, right, bottom = self.region
        if region[0] < left or region[1] < top or region[2] > right or region[3] > bottom:
            raise ValueError(f"The region must be inside the captured one, {self.region}; got {region}")
        return region

    def stop(self):
        """
        Stop capturing frames.

        Returns:
            True once the capture thread has finished. False if it was still
            running when the wait ran out, or if ``stop()`` was called from the
            capture thread itself. In both of those cases the thread is still
            on its way out and owns its own cleanup, so this leaves the timer
            handle and the frame queue alone.
        """
        thread_finished = True

        if getattr(self, 'is_capturing', False):
            self._stop_capture_event.set() # Use renamed event
            thread = getattr(self, '_capture_thread', None)
            if thread is not None:
                if current_thread() is thread:
                    # stop() from inside the capture thread. It is about to
                    # unwind into the cleanup at the end of
                    # _capture_thread_func, so its resources are not ours.
                    thread_finished = False
                else:
                    thread.join(timeout=self._stop_join_timeout_s)
                    if thread.is_alive():
                        thread_finished = False
                        logger.error(
                            "Capture thread did not stop within "
                            f"{self._stop_join_timeout_s}s and is still running. "
                            "Its timer handle and queued frames are left to it; "
                            "start() will refuse until it exits."
                        )
                    else:
                        self._capture_thread = None

        self.is_capturing = False
        self._frame_count = 0
        self._frame_available_event.clear()
        # self._stop_capture_event is already set, clear if restartable, but usually not needed

        if not thread_finished:
            # Everything below belongs to a thread that is still running.
            #
            # The timer handle is created and closed inside the capture thread;
            # closing it here as well is a second CloseHandle on a handle
            # Windows may already have reissued to something unrelated -- and
            # this used to happen on both the abandoned path and the
            # stop-from-the-capture-thread path.
            #
            # Emptying the queue is no safer: the thread appends to it, and
            # setting it to None underneath faults the thread into the
            # catch-all that marks the camera permanently failed.
            return False

        if self._timer_handle:
            try:
                cancel_timer(self._timer_handle)
            except Exception as timer_error:
                logger.warning(f"Failed to cancel timer during stop(): {timer_error}")
            finally:
                try:
                    close_timer(self._timer_handle)
                except Exception as close_error:
                    logger.warning(f"Failed to close timer handle during stop(): {close_error}")
                self._timer_handle = None

        # Phase 4/5: Release any remaining buffers in the deque
        self._drain_frame_queue()
        self._pooled_frames_deque = None
        if self._tile_stream is not None:
            self._tile_stream.close()
        return True

    def get_latest_frame(self, as_numpy: bool = True, *, with_id: bool = False):
        """
        Get the latest captured frame, as an array that is the caller's to keep.

        Args:
            as_numpy: If True, always return a NumPy array even when using GPU
                acceleration. If False and using GPU acceleration, return a
                CuPy array for better performance.
            with_id: Return ``(frame, frame_id)`` instead, the second a
                :class:`~rapidshot.FrameId`, or ``(None, None)`` when there is
                no frame.

        Returns:
            The latest captured frame, or None if none arrived within a second.

        The frame is copied out of the capture queue. That queue holds pooled
        buffers, and the producer hands an evicted one straight back to the pool
        for the next capture to write into -- so returning the pooled array
        itself, which this used to do, meant the caller's frame could change
        under it at any moment with nothing raising. ``stop()`` did the same, by
        returning every queued buffer to the pool.

        Use :meth:`get_latest_frame_buffer` to skip the copy; it hands over the
        buffer itself, and with it the duty to release it.

        With ``start(max_age_ms=...)``, frames older than that are skipped and
        this waits for a fresh one; see :meth:`start`.
        """
        frame, frame_id = self._take_frame("get_latest_frame()", newest=True)
        frame = self._copy_out(frame, as_numpy)
        return (frame, frame_id) if with_id else frame

    def get_next_frame(self, as_numpy: bool = True, *, with_id: bool = False):
        """
        The oldest frame waiting in the queue, as an array that is the
        caller's to keep: frames in the order they were captured.

        The in-order counterpart of :meth:`get_latest_frame`, for consumers
        that want every frame rather than the newest -- recording, chiefly,
        with ``start(policy="block")`` so that none is dropped before it is
        read. Copied for the same reason; :meth:`get_next_frame_buffer` hands
        over the buffer instead. ``with_id`` is as there.

        Returns:
            The oldest queued frame, or None if none arrived within a second.
        """
        frame, frame_id = self._take_frame("get_next_frame()", newest=False)
        frame = self._copy_out(frame, as_numpy)
        return (frame, frame_id) if with_id else frame

    def _copy_out(self, frame, as_numpy: bool):
        """A copy of a frame taken from the queue, which is then released."""
        if frame is None:
            return None

        try:
            frame_array = self._frame_array(frame)

            # Guarded by the flag first: probing CuPy on a CPU camera would
            # import it, which is the cost this module defers.
            cp = _require_cupy() if self.nvidia_gpu else None
            if cp is not None and isinstance(frame_array, cp.ndarray):
                # asnumpy() already copies to the host; only the stay-on-device
                # path still needs one.
                return cp.asnumpy(frame_array) if as_numpy else frame_array.copy()

            if isinstance(frame_array, np.ndarray):
                return frame_array.copy()

            logger.error(f"Unexpected array type in deque: {type(frame_array)}")
            return None
        finally:
            self._discard_frame(frame)

    def get_latest_frame_buffer(self, *, with_id: bool = False):
        """
        The latest captured frame, handed over without a copy.

        Ownership transfers to the caller. The frame leaves the capture queue,
        so the producer will not recycle it, and the caller must ``release()``
        it -- until then that buffer is unavailable to capture.
        ``with_id`` is as in :meth:`get_latest_frame`.

        Returns:
            What :meth:`grab` does, or None if no frame arrived within a second.

        Prefer :meth:`get_latest_frame` unless the copy shows up in a profile.
        """
        frame, frame_id = self._take_frame("get_latest_frame_buffer()", newest=True)
        frame = self._releasable(frame)
        return (frame, frame_id) if with_id else frame

    def get_next_frame_buffer(self, *, with_id: bool = False):
        """
        The oldest queued frame, handed over without a copy.

        :meth:`get_next_frame` without the copy, on the same terms as
        :meth:`get_latest_frame_buffer`: the frame leaves the queue and the
        caller must ``release()`` it. ``with_id`` is as in
        :meth:`get_latest_frame`.

        Returns:
            What :meth:`grab` does, or None if no frame arrived within a second.
        """
        frame, frame_id = self._take_frame("get_next_frame_buffer()", newest=False)
        frame = self._releasable(frame)
        return (frame, frame_id) if with_id else frame

    def get_latest_tiles(self, *, tight_rectangles: bool = False) -> Optional[TiledFrame]:
        """
        The newest frame of a ``start(tiles=True)`` stream, with exactly the
        tiles that changed since the last frame you *finished*.

        Use it in a ``with`` block. Leaving the block normally finishes the
        frame. If it raises, the frame does not count as handled: the next call
        offers it again, or a newer one whose map covers the same changes. ::

            camera.start(tiles=True)
            while running:
                frame = camera.get_latest_tiles()
                if frame is None:
                    continue
                with frame:
                    update(frame.changes.rectangles, frame.tiles)

        Without ``with``, call :meth:`TiledFrame.finish`. ``release()`` alone
        only gives the pixels back.

        However many frames were replaced, dropped or expired unread, the map is
        exact: it lists every tile that differs from the last frame finished, and
        no tile that changed and changed back. The first map, and the first after
        capture was interrupted, reports every tile (``changes.since`` is None).

        Finish each frame before taking the next. For several consumers, give
        each its own :meth:`add_reader`.

        Args:
            tight_rectangles: Also find the bounding box of what changed inside
                each tile. Compares the pixels of every tile listed.

        Returns:
            A :class:`~rapidshot.changes.TiledFrame`, or None if none arrived
            within a second. Nothing having changed is a reason for that.

        Raises:
            RuntimeError: If the stream was not started with ``tiles=True``.
            ValueError: If the screen cannot be captured as BGRA8 SDR just now,
                as with HDR on. The stream goes on, and recovers if that ends.
            PoolExhaustedError: If ``pool_size_frames`` tiled frames are out and
                not released.
        """
        return self._main_reader().get_latest_tiles(tight_rectangles=tight_rectangles)

    def get_next_tiles(self, *, tight_rectangles: bool = False) -> Optional[TiledFrame]:
        """
        The oldest frame waiting in a ``start(tiles=True)`` stream: frames in the
        order they were captured, as with ``policy="block"``.

        Otherwise as :meth:`get_latest_tiles`. A frame that was not finished is
        offered again before any later one.
        """
        return self._main_reader().get_next_tiles(tight_rectangles=tight_rectangles)

    def _main_reader(self) -> TileReader:
        if self._tile_stream is None:
            raise StateError("Exact tiles need a stream started with start(tiles=True).")
        return self._tile_stream.main

    def _take_frame(self, call: str, newest: bool):
        # What capture queued before it failed is still handed out.
        if self._report_failure.raises and not self._pooled_frames_deque and self._tile_stream is None:
            self._no_queued_frame(call)
        frame, frame_id = self._wait_for_a_frame(newest)
        if frame is None:
            self._no_queued_frame(call)
        return frame, frame_id

    def _no_queued_frame(self, call: str) -> None:
        if not self.released:       # That stops the stream, and after stop() there simply is no frame
            self._no_image(call)

    def _wait_for_a_frame(self, newest: bool):
        """Take one frame and its id out of the queue: the newest, or the oldest.

        Waits up to a second in all, including any time spent skipping frames
        older than ``max_age_ms``.
        """
        if self._tile_stream is not None:
            raise StateError(
                "This stream was started with tiles=True. Read it with get_latest_tiles() or get_next_tiles().")
        deadline = time.monotonic() + 1.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._frame_available_event.wait(timeout=remaining):
                logger.debug("Timed out waiting for a frame from continuous capture.")
                return None, None

            expired = []
            frame = frame_id = None
            with self._capture_lock:
                queue = self._pooled_frames_deque
                if not queue:
                    self._frame_available_event.clear()  # A stale signal
                    return None, None

                now_qpc = self._qpc_now_if_needed()
                while queue:
                    # Taken out of the queue rather than peeked at. While a
                    # frame sits there the producer may evict and release it,
                    # and a caller reading the array it wrapped would then be
                    # looking at a buffer the next capture is writing into.
                    candidate = queue.pop() if newest else queue.popleft()
                    frame_id = self._queued_times().get(id(candidate), _NO_TIMES)[2]
                    age_ms, unconfirmed_ms = self._forget_queued(candidate, now_qpc)
                    if self._is_expired(unconfirmed_ms):
                        expired.append(candidate)
                        if newest:
                            # Everything behind the newest is older still.
                            for older in queue:
                                self._forget_queued(older)
                            expired.extend(queue)
                            queue.clear()
                        continue
                    frame = candidate
                    self._note_consumed(age_ms)
                    break

                newest_queued = self._newest_queued
                if newest_queued is not None and (
                        newest_queued is frame or any(f is newest_queued for f in expired)):
                    self._newest_queued = None

                if expired:
                    self._stream_counter_state()["frames_expired"] += len(expired)
                if not queue:
                    # Nothing left to hand out: the next call waits for a new
                    # frame, which is what "blocks until a new frame arrives"
                    # promises.
                    self._frame_available_event.clear()

            for stale in expired:  # Outside the lock, as the producer does
                self._discard_frame(stale)
            if frame is not None:
                return frame, frame_id
            # Every waiting frame was too old: wait for a fresh one.

    # ------------------------------------------------------------------
    # Continuous-mode bookkeeping. Everything here runs under _capture_lock.
    # ------------------------------------------------------------------

    def _queued_times(self) -> dict:
        times = getattr(self, "_queued_qpc", None)
        if times is None:
            times = self._queued_qpc = {}
        return times

    def _stream_counter_state(self) -> dict:
        counters = getattr(self, "_stream_counters", None)
        if counters is None:
            counters = self._stream_counters = _new_stream_counters()
        return counters

    def _queue_frame(self, frame, pixels_qpc: int, confirmed_qpc: Optional[int] = None,
                     frame_id: Optional[FrameId] = None):
        """Append a frame, record its times and id; return the frame it evicted.

        ``pixels_qpc`` is when its pixels were presented, which the reported
        age runs from. ``confirmed_qpc`` is the last time capture saw the screen
        still showing them, which ``max_age_ms`` runs from; it defaults to
        ``pixels_qpc``. The evicted frame, if any, is the caller's to discard
        outside the lock.
        """
        queue = self._pooled_frames_deque
        evicted = None
        if len(queue) == queue.maxlen:
            evicted = queue[0]
            self._forget_queued(evicted)
            counter = ("stale_frames_replaced" if self._queue_policy == "latest"
                       else "consumer_drops")
            self._stream_counter_state()[counter] += 1
        queue.append(frame)
        if pixels_qpc:
            self._queued_times()[id(frame)] = (pixels_qpc, confirmed_qpc or pixels_qpc, frame_id)
        return evicted

    def _confirm_newest(self, now_qpc: int) -> None:
        """A poll found nothing new: the newest queued frame is still what the
        screen shows.

        Desktop Duplication and WGC deliver a frame only when the screen
        changes, so on an idle screen the newest frame may have been presented
        long ago and still be exactly current. Without this, ``max_age_ms``
        would refuse it for as long as the screen stayed still. Older queued
        frames are superseded by it whatever the screen does, so only the
        newest is renewed.
        """
        queue = self._pooled_frames_deque
        # Only while the newest frame captured is still queued. Once a reader
        # has taken it, the last frame left in a drop_oldest queue is an older
        # one the screen no longer shows, and renewing it would let it pass
        # max_age_ms as current.
        if not queue or queue[-1] is not self._newest_queued:
            return
        times = self._queued_times()
        entry = times.get(id(queue[-1]))
        if entry is not None:
            times[id(queue[-1])] = (entry[0], now_qpc, entry[2])

    def _forget_queued(self, frame, now_qpc: Optional[int] = None):
        """Drop a frame's recorded times.

        Returns ``(pixel_age_ms, unconfirmed_ms)`` -- how old its pixels are,
        and how long since capture last saw the screen showing them -- or
        ``(None, None)`` if it had no times or ``now_qpc`` was not given.
        """
        entry = self._queued_times().pop(id(frame), None)
        if entry is None or now_qpc is None:
            return None, None
        from rapidshot.frame import _qpc_freq
        scale = 1000.0 / _qpc_freq()
        pixels_qpc, confirmed_qpc, _ = entry
        return (max(0.0, (now_qpc - pixels_qpc) * scale),
                max(0.0, (now_qpc - confirmed_qpc) * scale))

    def _qpc_now_if_needed(self) -> Optional[int]:
        """The QPC time now, if there is any recorded time to measure against.

        Skipped when nothing is recorded, so a camera assembled for a test with
        plain frames never touches the clock.
        """
        if not self._queued_times():
            return None
        from rapidshot.frame import _qpc_now
        return _qpc_now()

    def _is_expired(self, age_ms: Optional[float]) -> bool:
        limit = self._max_age_ms
        return limit is not None and age_ms is not None and age_ms > limit

    def _note_consumed(self, age_ms: Optional[float]) -> None:
        counters = self._stream_counter_state()
        counters["frames_consumed"] += 1
        if age_ms is not None:
            counters["_age_sum_ms"] += age_ms
            counters["_age_count"] += 1
            counters["_age_last_ms"] = age_ms

    def _queue_is_full(self) -> bool:
        with self._capture_lock:
            queue = self._pooled_frames_deque
            return queue is not None and len(queue) == queue.maxlen

    def _pixels_qpc(self, captured_qpc: int) -> int:
        """When the frame just grabbed was presented, in QPC ticks.

        Both backends report it (Desktop Duplication's ``LastPresentTime``,
        WGC's arrival time). Where none is reported, ``captured_qpc`` -- which
        undercounts the frame's age by however long capture took, rather than
        inventing one.
        """
        present = _int_attr(getattr(self, "_duplicator", None), "last_present_time")
        return present or captured_qpc

    def memory_stats(self) -> dict:
        """
        What this camera keeps in memory now, in bytes. Works whether it is
        capturing or not, and costs the capture nothing until it is called.

        - ``total_bytes``: the sum of the entries below it.
        - ``staging_bytes``: the textures pixels are read back through, those of
          :meth:`grab_view` included. The graphics driver holds them, in system memory.
        - ``pool_bytes``: the frame buffers made in advance.
        - ``queued_bytes``: frames waiting in a ``start()`` stream that are not
          in one of those buffers.
        - ``history_bytes``: the private image :meth:`grab_with_changes` compares
          with.
        - ``tile_bytes``: tiled images: the newest, and all that readers and
          consumers hold. Pixels they share are counted once.
        - ``spare_bytes``: whole images kept for reuse on a busy screen.

        Also ``pool_in_use_bytes``, the part of ``pool_bytes`` that is handed out;
        ``images_allocated`` and ``images_reused``, how many whole images a busy
        screen has needed from new and from used memory; and ``max_memory_mb``.

        Not included: copies you made, tiles you still use after releasing their
        frame, the textures of :meth:`grab_frame` and
        :class:`~rapidshot.GpuConverter`, and what Windows and the driver keep.
        With ``output_memory="gpu"`` the buffers are in GPU memory. Which reader holds
        what: :meth:`TileReader.memory_stats <rapidshot.TileReader.memory_stats>`.
        """
        # No duplication lock: the capture thread holds it while it waits for the
        # screen. Everything read here is replaced as a whole, never edited.
        stage, stream = self._stagesurf, self._tile_stream
        texture_bytes = 0
        if stage is not None:
            texture_bytes = stage.width * stage.height * hdr.bytes_per_pixel(stage.dxgi_format)
        for surface in list(self._view_surfaces.made):
            stage = surface.stage
            texture_bytes += stage.width * stage.height * hdr.bytes_per_pixel(stage.dxgi_format)
        buffers = [buffer for pool in (self.memory_pool, self._output_pool) if pool is not None
                   for buffer in list(pool._buffers)]
        pooled = {id(buffer.array) for buffer in buffers}
        with self._capture_lock:
            waiting = [self._frame_array(frame) for frame in self._pooled_frames_deque or ()]
        tracked = self._tracked()
        histories = self._tile_histories() + ([stream.history] if stream else [])
        # Every frame a consumer has, whether its reader or stream still exists.
        images = self._tile_lease_slots.pages_in_hand() + (stream.images() if stream else [])
        if self._tile_history is not None:
            images += self._tile_history.images()
        if tracked is not None:
            images += tracked.images()
        compared = self._change_history
        kept = {
            "staging_bytes": texture_bytes,
            "pool_bytes": sum(buffer.nbytes for buffer in buffers),
            "queued_bytes": sum(array.nbytes for array in waiting if id(array) not in pooled),
            "history_bytes": 0 if compared is None else compared.size_bytes,
            "tile_bytes": _shared_bytes(images),
            "spare_bytes": sum(history.spare_bytes for history in histories),
        }
        return {
            "total_bytes": sum(kept.values()), **kept,
            "pool_in_use_bytes": sum(buffer.nbytes for buffer in buffers if buffer.state == "IN_USE"),
            "images_allocated": sum(history.images_allocated for history in histories),
            "images_reused": sum(history.images_reused for history in histories),
            "max_memory_mb": None if stream is None or stream.budget is None else stream.budget / 1e6,
        }

    @property
    def stream_stats(self) -> dict:
        """What continuous capture has done since the last ``start()``.

        - ``frames_captured``: new frames the capture thread queued.
        - ``frames_duplicated``: repeats ``video_mode`` queued while the
          screen was idle.
        - ``frames_consumed``: frames the ``get_*_frame`` readers handed out.
        - ``stale_frames_replaced``: frames replaced unread by a newer one
          (``policy="latest"``).
        - ``consumer_drops``: frames dropped unread because the queue was full
          (``policy="drop_oldest"``): the consumer is not keeping up.
        - ``frames_expired``: frames the readers skipped because capture had
          not seen the screen showing them within ``max_age_ms``.
        - ``capture_drops``: screen updates Windows merged into a later frame
          instead of delivering separately -- frames the capture never saw,
          because it was held back (``policy="block"``) or slower than the
          screen. From DXGI's ``AccumulatedFrames`` or WGC's skipped count.
        - ``capture_gaps``, ``capture_gap_ms``: how many times capture was
          interrupted, and for how long in all: by a mode change, a sleeping
          display, an unplugged monitor. A gap counts once it is over. What the
          screen showed meanwhile was never seen, so it is in no other counter.
          See :attr:`capture_gaps`.
        - ``age_ms_last``, ``age_ms_mean``: how old handed-out frames' pixels
          were when they were taken, from Windows' present time; None until
          one has been. On a still screen this grows with the time since the
          last change, which is what it is: the pixels' age, not staleness.

        Counters stay readable after ``stop()``. On a ``start(tiles=True)``
        stream what was consumed, replaced, dropped or expired is counted for
        this camera's own :meth:`get_latest_tiles`; every
        :class:`~rapidshot.TileReader` counts its own.
        """
        if self._tile_stream is not None:
            return self._tile_stream.main.stream_stats
        with self._capture_lock:
            counters = dict(self._stream_counter_state())
        count = counters.pop("_age_count")
        total = counters.pop("_age_sum_ms")
        counters["age_ms_last"] = counters.pop("_age_last_ms")
        counters["age_ms_mean"] = total / count if count else None
        counters["policy"] = self._queue_policy
        counters["max_age_ms"] = self._max_age_ms
        return counters

    def _capture_thread_func( # Renamed from __capture
        self, region: Tuple[int, int, int, int], target_fps: int = 60, video_mode: bool = False
    ):
        """
        Internal capture thread implementation for continuous mode.
        
        Args:
            region: Region to capture (left, top, right, bottom). This is the default region.
            target_fps: Target frame rate.
            video_mode: Whether to operate in video mode (duplicates last frame if no new one).
        """
        pacer = None                # As fast as possible
        self._timer_handle = None
        if target_fps > 0:
            # A video plays for as long as it was recorded only if no tick is missing.
            pacer = Pacer(target_fps, _clock, catch_up_s=_VIDEO_CATCH_UP_S if video_mode else 0.0)
            self._timer_handle = create_high_resolution_timer()

        self._capture_start_time = time.perf_counter()
        capture_error = None
        tile_stream = self._tile_stream

        while not self._stop_capture_event.is_set():
            if pacer is not None:
                if not self._wait_until(pacer.next()): # Timer error
                    self._stop_capture_event.set()
                    capture_error = ctypes.WinError()
                    logger.error(f"High-resolution timer wait failed: {capture_error}")
                    continue
            
            grab_result = None
            try:
                if self._capture_permanently_failed: # Check before each grab attempt in loop
                    logger.error(f"Capture permanently failed. Stopping capture thread. Last error: {self._last_capture_error_message}")
                    self._stop_capture_event.set() # Signal thread to stop
                    break # Exit while loop

                if (self._queue_policy == "block" and self._queue_is_full() if tile_stream is None
                        else tile_stream.held_back()):
                    # Hold capture back rather than drop a queued frame. The
                    # screen updates meanwhile are not lost silently: Windows
                    # merges them into the next frame acquired, whose
                    # accumulated count turns them into capture_drops.
                    if video_mode and pacer is not None:
                        pacer.undo()
                    if video_mode or pacer is None:
                        self._stop_capture_event.wait(0.001)
                    continue

                if video_mode and pacer is not None and self._duplicator is not None:
                    # Waiting for a change would take time from the ticks after this.
                    self._duplicator.timeout_ms = 0

                # The camera's region, which start() set. Resolved inside
                # _grab, after any rebuild it performs, so a rebuild for a new
                # size is not cropped to the old one.
                if tile_stream is None:
                    grab_result, frame_id = self._grab_identified()
                else:
                    grab_result, frame_id = self._grab_for_tile_stream(tile_stream)

                if grab_result is not None:
                    self._frame_count += 1
                    duplicator = getattr(self, "_duplicator", None)
                    from rapidshot.frame import _qpc_now
                    captured_qpc = _qpc_now()
                    pixels_qpc = self._pixels_qpc(captured_qpc)
                    accumulated = _int_attr(duplicator, "accumulated_frames")
                    # grab_result is a PooledBuffer only when the processor could
                    # write the result in place, i.e. BGRA output. Every other
                    # color mode changes the channel count and yields a freshly
                    # allocated array -- which is equally valid to queue, and
                    # rejecting it (as this used to) left the deque permanently
                    # empty for RGB/BGR/RGBA/GRAY consumers.
                    if video_mode:      # Before a reader can get at it
                        self._keep_for_repeats(grab_result, pixels_qpc, captured_qpc, frame_id)
                    with self._capture_lock:
                        counters = self._stream_counter_state()
                        if counters["frames_captured"]:
                            # Not on the first frame: what Windows accumulated
                            # before start() is not a frame this run dropped.
                            counters["capture_drops"] += max(0, accumulated - 1)
                        counters["frames_captured"] += 1
                        evicted_buffer = None
                        if tile_stream is None:
                            evicted_buffer = self._queue_frame(
                                grab_result, pixels_qpc, captured_qpc, frame_id)
                            self._newest_queued = grab_result
                    if tile_stream is not None:
                        tile_stream.deliver(grab_result, pixels_qpc, captured_qpc)
                        continue
                    # Check the evicted buffer back in outside the capture
                    # lock: release() takes the pool's own lock, and holding
                    # both here stalls every get_latest_frame() consumer for
                    # the duration of the pool round-trip.
                    self._discard_frame(evicted_buffer)
                    self._frame_available_event.set()
                
                elif self._needs_reinit: # _grab returned None and might have set _needs_reinit
                    if self._suspended_reason is None:
                        logger.info("Continuous mode: Grab failed, re-initialization pending or in progress.")
                        self._pause(0.1)
                    continue  # _grab waits, then tries again

                if tile_stream is not None:
                    if self._last_grab_unchanged:   # As below, for whichever reader has a limit
                        tile_stream.confirm()
                        if tile_stream.lacks_an_image():
                            self._show_the_still_screen(tile_stream)
                    continue

                if (grab_result is None and self._last_grab_unchanged
                        and not self._stream_counter_state()["frames_captured"]):
                    # A grab() before start() had the only image of a still screen.
                    self._show_the_still_screen()

                if (grab_result is None and self._max_age_ms is not None
                        and self._last_grab_unchanged):
                    # The poll saw the screen and it had not changed, so it
                    # still shows the newest frame captured. A None that saw
                    # nothing (protected content, a DXGI error) confirms
                    # nothing. Only worth the clock read when something
                    # measures against it.
                    from rapidshot.frame import _qpc_now
                    with self._capture_lock:
                        self._confirm_newest(_qpc_now())

                if grab_result is None and video_mode:
                    self._queue_a_repeat()

            # _grab_locked turns every exception into a None return and a
            # scheduled rebuild, so what reaches here is a fault in this loop
            # itself. The RapidShotReinitError/DeviceError clauses that sat
            # above this could not be reached.
            except Exception as e: 
                import traceback
                logger.error(f"Error in capture thread: {e}\n{traceback.format_exc()}")
                self._last_capture_error_message = f"Runtime error in capture thread: {str(e)}"
                self._capture_permanently_failed = True # Assume critical error
                with self._dup_lock():  # Reported when it is released
                    self._open_gap()
                    self._close_gap("failed", self._last_capture_error_message)
                self._stop_capture_event.set() 
                capture_error = e
                
        if video_mode and pacer is not None and self._duplicator is not None:
            self._duplicator.timeout_ms = self._timeout_ms
        # Clean up timer
        if self._timer_handle:
            try:
                cancel_timer(self._timer_handle)
            except Exception as timer_error:
                logger.warning(f"Failed to cancel capture timer: {timer_error}")
            finally:
                try:
                    close_timer(self._timer_handle)
                except Exception as close_error:
                    logger.warning(f"Failed to close capture timer handle: {close_error}")
                self._timer_handle = None
        
        if capture_error is not None or self._capture_permanently_failed:
            logger.error(f"Capture thread terminated. Error: {capture_error}. Permanent failure: {self._capture_permanently_failed}. Last message: {self._last_capture_error_message}")
            if tile_stream is not None:
                tile_stream.fail(self._failure())
            if self._report_failure.raises:     # Otherwise a reader that polls would no longer be slowed down
                self._frame_available_event.set()

        capture_duration = time.perf_counter() - self._capture_start_time
        if capture_duration > 0 and self._frame_count > 0: 
            actual_fps = self._frame_count / capture_duration
            logger.info(f"ScreenCapture continuous mode stopped. Captured {self._frame_count} frames in {capture_duration:.2f}s (FPS: {actual_fps:.2f}).")
        else:
            logger.info(f"ScreenCapture continuous mode stopped. No frames captured or capture time was zero.")

    def _show_the_still_screen(self, stream: Optional[_TileStream] = None) -> None:
        """Get the stream, or the frame bus, its first image although nothing changes.

        Windows delivers each update once. If an earlier grab() or stream had
        the last one, a still screen would stay unknown until it changes. A new
        duplication starts with the whole image.
        """
        with self._dup_lock():
            if not _int_attr(self._duplicator, "frame_serial"):
                return      # It has not delivered its first image yet, and will
            if stream is not None:
                stream.restarted = True
            device, old = self._device, self._duplicator
            old.release()
            try:
                self._duplicator = self._build_duplicator()
                failure = None if self._device is device else "another adapter duplicates the display now"
            except RapidShotError as error:
                failure = str(error)
            if failure is not None:     # Then everything is built again, with the usual retries
                logger.warning(f"Could not restart duplication for the first image of a stream: {failure}")
                self._note_recovery_needed("no image of a still screen")
                return
            # What grab_tiles() and grab_with_changes() return after the stream
            # is still relative to what they returned before it.
            for history in (*self._tile_histories(), self._change_history):
                _moved_to(history, getattr(old, "instance_id", None), getattr(self._duplicator, "instance_id", None))

    def _grab_for_tile_stream(self, stream: _TileStream):
        """The next tile snapshot and its id, or ``(None, None)``."""
        stream.prepare()
        with self._dup_lock():
            stream.look()
            try:
                frame = self._grab_tiled_locked(stream.history, lease=False)
            except _TileCaptureValueError as error:
                # HDR was switched on. It may go off again, so the stream goes
                # on, and meanwhile the readers raise this.
                if stream.refused is None:
                    logger.error(f"The stream cannot deliver exact tiles: {error}")
                stream.refused = self._last_capture_error_message = str(error)
                return None, None
            if frame is None:
                return None, None
            stream.refused = None
            return stream.publish(frame, self.region), frame.frame_id

    def _wait_until(self, due: float) -> bool:
        """Wait for a time on the clock, or for stop(). False if the timer fails."""
        while not self._stop_capture_event.is_set():
            left = due - _clock()
            if left < 1e-6:
                break
            set_timer(self._timer_handle, min(left, 0.5))       # stop() does not wait longer
            if wait_for_timer(self._timer_handle, INFINITE) == WAIT_FAILED:
                return False
        return True

    def _keep_for_repeats(self, frame, pixels_qpc: int, confirmed_qpc: int, frame_id: Optional[FrameId]) -> None:
        """Copy a new frame, to repeat while the screen stays as it is."""
        image, kept = self._frame_array(frame), self._repeat
        pixels = kept.pixels if kept is not None else None
        if pixels is None or pixels.shape != image.shape:
            pixels = image.copy()
        elif self.nvidia_gpu:
            pixels[:] = image
        else:
            np.copyto(pixels, image)
        if self.nvidia_gpu:
            # Only queued so far, and a reader may draw on the frame once it has it.
            self._wait_for_device_copy()
        with self._capture_lock:
            self._repeat = _Repeat(pixels, pixels_qpc, confirmed_qpc, frame_id)

    def _queue_a_repeat(self) -> None:
        """The screen has not changed: queue the last image once more, so that the stream
        keeps its rate. It has that image's time and id, being the same and no newer."""
        kept = self._repeat
        if kept is None:
            return              # Nothing captured yet, or not since a rebuild
        if self._last_grab_unchanged:
            from rapidshot.frame import _qpc_now
            kept.confirmed_qpc = _qpc_now()
        try:
            frame = self._copy_to_hand_out(kept.pixels)
        except Exception as error:
            logger.error(f"video_mode could not repeat the last frame: {error}")
            return
        with self._capture_lock:
            if self._repeat is not kept:        # A rebuild has just dropped it
                evicted = frame
            else:
                evicted = self._queue_frame(frame, kept.pixels_qpc, kept.confirmed_qpc, kept.frame_id)
                self._newest_queued = frame
                self._stream_counter_state()["frames_duplicated"] += 1
                self._frame_count += 1
                self._frame_available_event.set()
        self._discard_frame(evicted)

    def _copy_to_hand_out(self, image):
        """A copy of an image in the kind of buffer that a captured frame comes in."""
        buffer = None
        if self._pool_output and self._processor.converts_output:
            buffer = self._checkout_output_buffer(image.shape[1], image.shape[0])
        elif self._pool_output and self.memory_pool is not None:
            try:
                buffer = self.memory_pool.checkout()
            except PoolExhaustedError:
                pass            # Readers hold them all
        if buffer is not None and buffer.array.shape != image.shape:
            buffer.release()
            buffer = None
        if buffer is None:
            frame = image.copy()
        else:
            frame = buffer
            buffer.array[:] = image
        if self.nvidia_gpu:
            self._wait_for_device_copy()
        return frame

    @staticmethod
    def _wait_for_device_copy() -> None:
        """Block until work queued on the current CUDA stream has run."""
        cp = _require_cupy()
        get_stream = getattr(getattr(cp, "cuda", None), "get_current_stream", None)
        if get_stream is not None:
            get_stream().synchronize()

    def _drain_frame_queue(self) -> int:
        """Return every queued frame to its pool, empty the queue, and say how
        many there were.

        Call this before destroying the pool those buffers came from: a
        wrapper outliving its pool releases into a dead one, which refuses the
        check-in, so the buffer is dropped rather than recycled.

        Safe to call when there is no queue -- outside continuous mode there is
        nothing to drain.
        """
        if self._tile_stream is not None:
            return self._tile_stream.interrupt(only_latest=False)
        queue = getattr(self, "_pooled_frames_deque", None)
        if queue is None:
            self._newest_queued = self._repeat = None
            return 0

        with self._capture_lock:
            # Copy then clear under the lock; the pool check-ins happen outside
            # it so a slow pool cannot block the producer.
            stale_frames = list(queue)
            queue.clear()
            self._queued_times().clear()
            self._newest_queued = self._repeat = None
        for frame in stale_frames:
            self._discard_frame(frame)
        self._frame_available_event.clear()
        return len(stale_frames)

    @staticmethod
    def _discard_frame(frame) -> None:
        """
        Drop a queued frame, returning it to the pool if it came from one.

        The continuous-mode deque holds PooledBuffer wrappers for BGRA output
        and plain arrays for every other color mode, so callers must not assume
        a ``release()`` method exists.
        """
        if frame is None:
            return
        release = getattr(frame, "release", None)
        if release is None:
            return  # Plain array: ordinary garbage collection owns it
        try:
            release()
        except Exception as e:
            logger.debug(f"Ignoring error releasing pooled frame: {e}")

    @staticmethod
    def _frame_array(frame):
        """Return the underlying array for a queued frame (pooled or plain)."""
        return getattr(frame, "array", frame)

    def _rebuild_frame_buffer(self, region: Tuple[int, int, int, int]):
        """
        Rebuild the continuous-mode frame buffer after a resolution change.

        Drops every buffer still queued (they are sized for the old resolution)
        and rebuilds the memory pool to the new region shape.

        Args:
            region: Region to capture (left, top, right, bottom)
        """
        if region is None:
            region = self.region

        frame_shape = self._staging_shape(region)  # BGRA, panel orientation

        # Return queued buffers to the pool before it is torn down, otherwise
        # the wrappers outlive their pool and their release() targets a dead one.
        self._drain_frame_queue()

        # 2, matching the constructor. This read 10 -- the default two
        # releases ago -- so a rebuilt pool was five times the size of the one
        # it replaced, for any camera that did not pass the argument.
        pool_size = self._staging_pool_size(
            self._init_args.get("pool_size_frames", 2))
        if self.memory_pool is not None:
            if tuple(self.memory_pool.buffer_shape) == frame_shape:
                return  # Shape unchanged, existing pool is still correct
            self.memory_pool.destroy_pool()
            self.memory_pool = None

        logger.debug(f"Rebuilding memory pool for new frame shape {frame_shape}.")
        if self.nvidia_gpu and cupy_available():
            self.memory_pool = CupyMemoryPool(frame_shape, np.uint8, pool_size)
        else:
            self.memory_pool = NumpyMemoryPool(frame_shape, np.uint8, pool_size)

    def _normalize_region(self, region: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Validate *region* without mutating capture state."""
        if region is None:
            raise ValueError("Region cannot be None")

        if not hasattr(self, 'width') or not hasattr(self, 'height'):
            raise ValueError("Capture dimensions are not initialized")

        try:
            l, t, r, b = map(int, region)
        except (TypeError, ValueError) as conversion_error:
            raise ValueError(f"Region must be a tuple of four integers: {conversion_error}") from conversion_error

        if l < 0 or t < 0:
            raise ValueError(f"Region start ({l}, {t}) is outside the capture bounds (0, 0)")

        if r > self.width or b > self.height:
            raise ValueError(
                f"Region end ({r}, {b}) exceeds capture bounds ({self.width}, {self.height})"
            )

        if l >= r or t >= b:
            raise ValueError(f"Region coordinates must form a positive area, got {region}")

        return (l, t, r, b)

    def _validate_region(self, region: Tuple[int, int, int, int]):
        """
        Validate region coordinates.

        Args:
            region: Region to validate (left, top, right, bottom)

        Raises:
            ValueError: If region is invalid
        """
        validated_region = self._normalize_region(region)
        l, t, r, b = validated_region
        self.region = validated_region

        if hasattr(self, '_sourceRegion') and self._sourceRegion is not None:
            self._sourceRegion.left = l
            self._sourceRegion.top = t
            self._sourceRegion.right = r
            self._sourceRegion.bottom = b

        self.shot_w, self.shot_h = r - l, b - t

    @property
    def released(self) -> bool:
        """True once :meth:`release` has run. A released camera never captures
        again; :func:`rapidshot.create` builds a new one rather than return it."""
        return getattr(self, "_released", False)

    def release(self):
        """
        Release all resources.
        """
        # Set first, so a teardown that raises part-way still marks the camera
        # as unusable rather than leaving the factory to hand it out again.
        self._released = True
        locked = False
        try:
            bus = self.__dict__.get("_shared_bus")
            if bus is not None:
                bus.close()
            if hasattr(self, 'is_capturing') and self.is_capturing: # Check is_capturing before calling stop
                if not self.stop():
                    # Say so once, here: the teardown below frees the
                    # duplicator, stage surface and pool that the surviving
                    # thread is still using. Releasing anyway remains the right
                    # call -- the alternative is a release() that never returns
                    # -- but it is not a clean one.
                    logger.warning(
                        "release(): the capture thread is still running. "
                        "Tearing down resources it is still using.")

            if self._recorder is not None:
                try:
                    self._recorder.stop()
                except Exception as error:
                    logger.error(f"The recording ended early: {error}")

            # Tear down only once no grab is mid-copy on another thread. Bounded,
            # because stop() gives up on a capture thread after 10 s and that
            # thread may still hold the lock; waiting forever would turn a hung
            # thread into a hung release().
            locked = self._dup_lock().acquire(timeout=5)
            if not locked:
                logger.warning("release(): a capture call still holds the duplicator "
                               "after 5 s; releasing resources anyway.")

            self._change_history = None
            self._tile_history = None
            tracked = self._tracked()
            for tracker in tracked.trackers() if tracked is not None else ():
                tracker._end()      # Not close(): the lock may not be ours
            if self._tile_stream is not None:
                self._tile_stream.close()

            # A Frame still holding the desktop texture would keep DXGI's
            # surface pinned past the duplicator's own teardown.
            live = getattr(self, '_live_frame', None)
            if live is not None and not live.released:
                live.release()
            self._live_frame = None
            self._now_texture = None
            self._forget_view_surfaces()

            if hasattr(self, '_duplicator') and self._duplicator:
                self._duplicator.release()
                
            if hasattr(self, '_stagesurf') and self._stagesurf:
                self._stagesurf.release()
            if getattr(getattr(self, "_output", None), "recorded", False):
                self._output.close()

            # Phase 5: Destroy memory pool
            if hasattr(self, 'memory_pool') and self.memory_pool:
                logger.info("Destroying memory pool.")
                self.memory_pool.destroy_pool()
                self.memory_pool = None
            # Held for as long as the camera is; on the CuPy path it is device
            # memory, so dropping it here rather than at collection matters.
            self._scratch_staging = None

        except Exception as e:
            logger.warning(f"Error during release: {e}")
        finally:
            if locked:
                self._dup_lock().release()

    def __del__(self):
        """
        Destructor to ensure resources are released.
        """
        try:
            self.release()
        except Exception as e:
            logger.warning(f"Error during destruction: {e}")

    def __repr__(self) -> str:
        """
        String representation.
        
        Returns:
            String representation of the ScreenCapture instance
        """
        try:
            return "<{}:\n\t{},\n\t{},\n\t{},\n\t{}\n>".format(
                "ScreenCapture",
                self._device if hasattr(self, '_device') else "No device",
                self._output if hasattr(self, '_output') else "No output",
                self._stagesurf if hasattr(self, '_stagesurf') else "No stage surface",
                self._duplicator if hasattr(self, '_duplicator') else "No duplicator",
            )
        except Exception:
            return "<ScreenCapture: initialization incomplete>"


def __getattr__(name):
    """Keep `capture.CUPY_AVAILABLE` and `capture.cp` working.

    Both were module-level names until CuPy's import was deferred. Reading
    either still answers correctly; it just pays for the import at that
    point rather than at `import rapidshot`.
    """
    if name == "CUPY_AVAILABLE":
        return cupy_available()
    if name == "cp":
        return _require_cupy()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
