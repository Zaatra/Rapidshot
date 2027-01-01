import threading
import weakref
import time
from rapidshot.util.logging import get_logger
import platform
import sys
from typing import Optional, Tuple, Dict, Any
# Screen capture relies on Windows-specific COM technology. Attempt to import it lazily so
# that other modules (e.g., memory pools) remain usable on non-Windows platforms.
try:
    from rapidshot.capture import ScreenCapture  # Updated import: now from rapidshot.capture
    _capture_import_error = None
except ImportError as exc:
    ScreenCapture = None
    _capture_import_error = exc
# DXGI device discovery also relies on COM, so guard those imports as well.
try:
    from rapidshot.core import Output, Device
    _core_import_error = None
except ImportError as exc:
    Output = Device = None
    _core_import_error = exc

try:
    from rapidshot.util.io import (
        enum_dxgi_adapters,
        get_output_metadata,
    )
    _io_import_error = None
except ImportError as exc:
    enum_dxgi_adapters = get_output_metadata = None
    _io_import_error = exc
from rapidshot.util.logging import setup_logging, get_logger
from rapidshot.util.topology import (
    AdapterInfo,
    GpuTopology,
    classify,
    probe_topology,
)

# Pure NumPy, so it imports on any platform even though capture does not.
from rapidshot.preprocess import to_nchw

# Plain values with no OS dependency, so they import everywhere (§ 9).
from rapidshot.geometry import TensorGeometry
from rapidshot.identity import FrameId
from rapidshot.recovery import CaptureGap
from rapidshot.change_tracker import ChangeTracker
from rapidshot.tile_stream import ChangeSubscription, TileReader
from rapidshot.changes import ChangeAuditStats, ChangedFrame, ChangeSet, TiledFrame
from rapidshot.frame_view import FrameView
from rapidshot.recording import RecordedImage, Recorder, Recording
from rapidshot.monitor_group import BundlePart, FrameBundle, MonitorGroup
from rapidshot.memory_pool import BufferReleasedError, PoolExhaustedError
from rapidshot.sources import Monitor, Window, Region

# The GPU transform path is optional in exactly the way the native extension
# is: importing it must not make `import rapidshot` fail on a no-toolchain
# install (§ 11, "optional means optional"). The names are bound to None and
# `capabilities()` reports why, rather than raising at import time.
try:
    from rapidshot.converter import (
        GpuConverter, GpuTensor, TensorTransfer, CrossAdapterRequired,
    )
    from rapidshot.tensor_stream import TensorStream
    from rapidshot.frame_bus import FrameReader, PacketReader, SharedFrameBus, TensorReader
    from rapidshot.encoder import (
        EncodedPacket, Encoder, EncoderChoice, EncoderTimeout, EncoderUnavailable,
    )
    from rapidshot.picture_check import PictureCheck
except Exception:  # pragma: no cover - only when the extension is absent
    GpuConverter = None
    GpuTensor = None
    TensorTransfer = None
    CrossAdapterRequired = None
    TensorStream = None
    SharedFrameBus = FrameReader = TensorReader = PacketReader = None
    Encoder = EncodedPacket = EncoderChoice = EncoderTimeout = EncoderUnavailable = None
    PictureCheck = None

try:
    from rapidshot.core.hdr import HdrClippedWarning
except Exception:  # pragma: no cover - capture itself is unavailable then
    class HdrClippedWarning(RuntimeWarning):
        """HDR is on, but this display's capture is clipped at 80 nits."""

from rapidshot.util.errors import (
    MisuseError, NotPossibleError, RapidshotError, SourceGoneError, TryAgainError, UnavailableError,
)
from rapidshot.util.dpi import set_process_dpi_aware
from rapidshot.util.failure import warn_caller
from rapidshot.util.topology import SoftwareGpuWarning

# Initialize logging
logger = get_logger("init")

# Define explicitly what's exposed from this module
__all__ = [
    "capabilities",
    "diagnose",
    "create", "device_info", "output_info", "topology_info",
    "clean_up", "reset", "ScreenCapture",
    "RapidshotError", "TryAgainError", "SourceGoneError", "UnavailableError", "MisuseError",
    "HeadlessError", "ConfigurationError", "DeviceError", "OutputError", "get_version_info",
    "probe_topology", "GpuTopology", "AdapterInfo",
    "to_nchw",
    "GpuConverter", "GpuTensor", "TensorTransfer", "CrossAdapterRequired", "TensorGeometry",
    "TensorStream", "SharedFrameBus", "FrameReader", "TensorReader", "PacketReader", "HdrClippedWarning", "SoftwareGpuWarning",
    "Encoder", "EncodedPacket", "EncoderChoice", "EncoderTimeout", "EncoderUnavailable", "PictureCheck",
    "Monitor", "Window", "Region", "plan", "ChangedFrame", "ChangeSet", "TiledFrame", "FrameView", "MonitorGroup", "FrameBundle", "BundlePart",
    "Recorder", "Recording", "RecordedImage", "ChangeAuditStats",
    "CaptureGap", "FrameId", "TileReader", "ChangeSubscription", "ChangeTracker",
    "BufferReleasedError", "PoolExhaustedError", "set_process_dpi_aware",
]

class DeviceError(UnavailableError):
    """There is no such GPU, or none that can be used."""

class HeadlessError(DeviceError):
    """Raised when no adapter drives a display, so there is nothing to duplicate.

    Carries the probed topology so a caller can report which adapters exist.
    Subclasses DeviceError: code that already handles "no usable device" keeps
    working, it just gets a message it can act on.
    """
    def __init__(self, message, topology=None):
        super().__init__(message)
        self.topology = topology


class OutputError(UnavailableError):
    """There is no such display."""

class ConfigurationError(MisuseError):
    """The settings given are wrong, do not go together, or not with what exists already."""

class Singleton(type):
    """
    Singleton metaclass to ensure only one instance of RapidshotFactory exists.

    Constructing the factory enumerates DXGI adapters and opens a D3D11 device
    per adapter, so a check-then-act race here does not merely waste work: two
    threads calling :func:`create` at once both built a factory, one of them was
    thrown away, and the devices it had opened stayed open. Reentrant because
    the constructor runs while the lock is held.
    """
    _instances = {}
    _lock = threading.RLock()

    def __call__(cls, *args, **kwargs):
        instance = cls._instances.get(cls)
        if instance is None:
            with cls._lock:
                instance = cls._instances.get(cls)
                if instance is None:
                    instance = super(Singleton, cls).__call__(*args, **kwargs)
                    cls._instances[cls] = instance
                    return instance
        logger.debug(f"Using existing instance of {cls.__name__}")
        return instance

class RapidshotFactory(metaclass=Singleton):
    """
    Factory class for creating ScreenCapture instances.
    Maintains a registry of created screencapture instances to avoid duplicates.
    """
    _screencapture_instances = weakref.WeakValueDictionary()

    def __init__(self) -> None:
        """
        Initialize the factory by enumerating all available devices and outputs.
        """
        logger.info("Initializing RapidshotFactory")
        if _core_import_error is not None or _io_import_error is not None:
            raise RapidshotError(
                "DXGI device enumeration is not available on this platform."
            ) from (_core_import_error or _io_import_error)
        try:
            # Probe the topology before opening any device. An adapter with no
            # outputs is dropped below, but it is exactly the signal that
            # distinguishes a headless machine from a hybrid GPU one — so the
            # classification has to happen while that information still exists.
            self.topology = probe_topology()

            p_adapters = enum_dxgi_adapters()
            if not p_adapters:
                logger.error("No DXGI adapters found")
                raise HeadlessError(self.topology.help_text(), topology=self.topology)

            self.devices, self.outputs = [], []
            self.device_failures = []
            # Every adapter that opened, whether or not it owns an output.
            #
            # These used to be dropped, on the assumption that the adapter
            # owning the display is the one that can duplicate it. That is not
            # true on a hybrid system: which adapter DDA will accept depends on
            # where the desktop is actually composed, not on which adapter
            # enumerates the output. Keeping render-only adapters gives
            # _select_duplication_device something to fall back to, and is also
            # what makes `prefer_integrated` reachable -- on the machine this
            # was found on, the iGPU had zero outputs, so it was discarded here
            # and `prefer_integrated=True` had nothing left to select.
            self.all_devices = []

            for p_adapter in p_adapters:
                try:
                    device = Device(p_adapter)
                    p_outputs = device.enum_outputs()
                    self.all_devices.append(device)
                    if len(p_outputs) != 0:
                        self.devices.append(device)
                        self.outputs.append([Output(p_output) for p_output in p_outputs])
                except Exception as e:
                    logger.warning(f"Failed to initialize device: {e}")
                    self.device_failures.append(str(e))

            if not self.devices:
                # Every adapter either has no output or refused to open. The
                # topology says which, and only one of the two is fixable by
                # the user.
                logger.error(f"No capture-capable device ({self.topology.kind})")
                raise HeadlessError(
                    self._no_device_message(), topology=self.topology
                )

            self.output_metadata = get_output_metadata()
            if self.topology.is_hybrid:
                logger.warning(
                    "Hybrid GPU system: capture is bound to the display adapter. "
                    "See rapidshot.topology_info() for detail."
                )
            logger.info(f"RapidshotFactory initialized with {len(self.devices)} devices")
        except RapidshotError:
            raise
        except Exception as e:
            error_msg = f"Failed to initialize RapidshotFactory: {e}"
            logger.error(error_msg)
            raise RapidshotError(error_msg) from e

    def _no_device_message(self) -> str:
        """Explain why no adapter could be used, without guessing."""
        help_text = self.topology.help_text()
        if not help_text:
            # Outputs exist, so this is not a headless machine: every device
            # creation failed instead. Report that, not a display problem.
            help_text = (
                "No usable graphics device. Adapters with displays attached were "
                "found, but none could be opened as a Direct3D 11 device."
            )
        if self.device_failures:
            failures = "\n".join(f"  {f}" for f in self.device_failures)
            help_text += f"\n\nDevice creation errors:\n{failures}"
        return help_text

    @staticmethod
    def _is_integrated(device) -> bool:
        """Best-effort "is this an iGPU", for candidate ordering only.

        Deliberately not a capability check -- see util/topology.py: vendor is
        not a capability and nothing branches capture behaviour on it. This
        only decides which adapter to *try* first, and trying is what settles
        the question.
        """
        desc = getattr(getattr(device, "desc", None), "Description", "") or ""
        return "intel" in str(desc).lower()

    def _duplication_candidates(self, chosen, prefer_integrated: bool):
        """Every adapter that could duplicate this output, in preference order.

        Includes `chosen` -- the caller does not prepend it separately. That
        matters for `prefer_integrated`: on a hybrid laptop the iGPU usually
        owns no output, so it is not in `self.devices` and cannot be `chosen`.
        Ordering it merely ahead of the *other* fallbacks would put it behind
        the display-owning adapter, which on a working system duplicates
        successfully -- so the integrated adapter would never be tried and the
        flag would do nothing in exactly the topology it exists for.

        Includes adapters with no outputs of their own: which adapter Desktop
        Duplication accepts depends on where the desktop is composed, not on
        which adapter enumerates the output.
        """
        candidates = [chosen] + [d for d in self.all_devices if d is not chosen]
        if prefer_integrated:
            # Stable, so this reorders without dropping or shuffling anything.
            candidates.sort(key=lambda d: not self._is_integrated(d))
        return candidates

    def _displays(self):
        """Every display as ``(device_idx, output_idx, output)``, in the order
        ``Monitor(index)`` counts them: adapter by adapter, as enumerated."""
        return [(d, o, output)
                for d, outputs in enumerate(self.outputs)
                for o, output in enumerate(outputs)]

    def _place(self, device_idx, output_idx) -> Tuple[int, int]:
        """The display that the two older options mean, checked."""
        # Negative too: Python indexing would make -1 the last device under a
        # cache key distinct from its positive index, so one output could get
        # two cameras competing for its duplication.
        if not 0 <= device_idx < len(self.devices):
            error_msg = f"Invalid device index: {device_idx}, max index is {len(self.devices)-1}"
            logger.error(error_msg)
            raise DeviceError(error_msg)
        if output_idx is None:
            for idx, output in enumerate(self.outputs[device_idx]):
                if self._is_primary(output):
                    logger.info(f"Using primary monitor (output index {idx})")
                    return device_idx, idx
            logger.info("No primary monitor found, using first available output.")
            return device_idx, 0
        if not 0 <= output_idx < len(self.outputs[device_idx]):
            error_msg = f"Invalid output index: {output_idx}, max index is {len(self.outputs[device_idx])-1}"
            logger.error(error_msg)
            raise OutputError(error_msg)
        return device_idx, output_idx

    def _is_primary(self, output) -> bool:
        metadata = self.output_metadata.get(output.devicename)
        return bool(metadata and metadata[1])

    def _monitor_at(self, device_idx, output_idx):
        """The ``Monitor`` for the two older options."""
        from rapidshot.sources import Monitor

        place = self._place(device_idx, output_idx)
        return Monitor([(d, o) for d, o, _ in self._displays()].index(place))

    def _warn_of_old_options(self, given, source, device_idx, output_idx, backend) -> None:
        """Say what ``create()`` has to be given in 3.0 for the same camera."""
        from rapidshot import planner
        from rapidshot.sources import Monitor

        here = self.outputs[device_idx][output_idx]
        primary = [index for index, (_, _, output) in enumerate(self._displays()) if self._is_primary(output)]
        monitor = self._monitor_at(device_idx, output_idx)
        name = f"Monitor({monitor.index})"
        new = []
        # prefer_integrated can have led to another device.
        if source is None and (device_idx or "device_idx" in given or "output_idx" in given):
            if given.get("output_idx") is None and self._is_primary(here):
                monitor, name = Monitor(), "Monitor()"
            new.append(f"source=rapidshot.{name}")
            if backend == "auto" and planner.cached_backend(self, monitor) not in (None, "dxgi"):
                # With a source, "auto" goes by what was measured here.
                new.append('backend="dxgi"')
        elif source is None and primary and not self._is_primary(here):
            warn_caller(
                f"create() captures {name}, the first display of the first graphics adapter. RapidShot 3.0 "
                f"captures the primary one, Monitor({primary[0]}). Name the one you want: "
                f"create(source=rapidshot.{name}).", FutureWarning)
        _warn_of_old_options(given, new)

    def _resolve_source(self, source, device_idx, output_idx, region):
        """Map a ``rapidshot.sources`` value onto ``(device_idx, output_idx, region)``.

        The source replaces the index arguments, so passing both is refused
        rather than letting one silently win.
        """
        from rapidshot.sources import Monitor, Region, Window

        if device_idx or output_idx is not None:
            raise ConfigurationError(
                f"source={source} names the display; leave device_idx and "
                f"output_idx at their defaults (got device_idx={device_idx}, "
                f"output_idx={output_idx}).")
        displays = self._displays()

        if isinstance(source, Monitor):
            if source.index is None:
                for d, o, output in displays:
                    metadata = self.output_metadata.get(output.devicename)
                    if metadata and metadata[1]:
                        return d, o, region
                logger.info("No primary monitor found, using the first display.")
                return displays[0][0], displays[0][1], region
            if source.index >= len(displays):
                raise OutputError(
                    f"{source} does not exist: {len(displays)} display(s) found "
                    "(rapidshot.output_info() lists them).")
            d, o, _ = displays[source.index]
            return d, o, region

        if isinstance(source, Region):
            if region is not None:
                raise ConfigurationError(
                    f"source={source} is already a region; do not pass region= too.")
            touching = []
            for d, o, output in displays:
                bounds = output.desc.DesktopCoordinates
                left, top, right, bottom = (bounds.left, bounds.top,
                                            bounds.right, bounds.bottom)
                if (source.left < right and source.right > left
                        and source.top < bottom and source.bottom > top):
                    touching.append((d, o, output, (left, top, right, bottom)))
            if not touching:
                raise OutputError(f"{source} is not on any display.")
            if len(touching) > 1:
                names = ", ".join(t[2].devicename for t in touching)
                raise ConfigurationError(
                    f"{source} spans more than one display ({names}); one "
                    "camera delivers one display's pixels. Use rapidshot.MonitorGroup(source).")
            d, o, output, (left, top, right, bottom) = touching[0]
            if (source.left < left or source.top < top
                    or source.right > right or source.bottom > bottom):
                raise ConfigurationError(
                    f"{source} extends past the edge of {output.devicename} "
                    f"({left}, {top}, {right}, {bottom}).")
            return d, o, (source.left - left, source.top - top,
                          source.right - left, source.bottom - top)

        if isinstance(source, Window):
            # The window's display picks the adapter its capture runs on, and
            # whose HDR state applies. Which window is in the camera key.
            name = _window_display_name(source.handle)
            for d, o, output in displays:
                if output.devicename == name:
                    return d, o, region
            logger.info(f"{source} is on no enumerated display; using the first.")
            return displays[0][0], displays[0][1], region

        raise ConfigurationError(
            f"source must be rapidshot.Monitor, Window or Region, got {source!r}")

    def _indices_for_group(self, source) -> list:
        """The displays of a ``MonitorGroup``, as ``Monitor(index)`` counts them."""
        from rapidshot.sources import Monitor, Region

        displays = self._displays()
        if source is None:
            return list(range(len(displays)))
        if isinstance(source, Region):
            found = []
            for index, (_, _, output) in enumerate(displays):
                bounds = output.desc.DesktopCoordinates
                if (source.left < bounds.right and source.right > bounds.left
                        and source.top < bounds.bottom and source.bottom > bounds.top):
                    found.append(index)
            if not found:
                raise OutputError(f"{source} is not on any display.")
            return found
        monitors = [source] if isinstance(source, Monitor) else list(source)
        if not monitors or not all(isinstance(monitor, Monitor) for monitor in monitors):
            raise ConfigurationError("source must be a rapidshot.Region, a list of rapidshot.Monitor, or None, "
                                     f"got {source!r}")
        places = [(d, o) for d, o, _ in displays]
        found = [places.index(self._resolve_source(monitor, None, None, None)[:2]) for monitor in monitors]
        if len(set(found)) != len(found):
            raise ConfigurationError("source names a display twice: " + ", ".join(map(str, monitors)))
        return found

    def _create_for_group(self, index, *, backend, cursor) -> "ScreenCapture":
        """A camera that only its ``MonitorGroup`` uses: another user would take images from it."""
        from rapidshot.sources import Monitor

        existing = {id(camera) for camera in self._screencapture_instances.values()}
        camera = self.create(source=Monitor(index), output_color="BGRA", backend=backend, cursor=cursor,
                             timeout_ms=0, pool_size_frames=1)
        if id(camera) in existing:
            raise ConfigurationError(f"Monitor({index}) already has a camera. Release it before making a "
                                     "MonitorGroup with this display, or use another backend.")
        camera._factory_config = {"group": True}
        return camera

    def _resolve_backend(self, backend, source) -> str:
        """The concrete backend for ``backend`` and ``source``.

        A window can only be captured through Windows.Graphics.Capture, so
        ``"auto"`` means WGC for one. For a display named by ``source``,
        ``"auto"`` follows the planner's cached measurement
        (``rapidshot.plan(calibrate=True)``); otherwise it is Desktop
        Duplication, and WGC only if every adapter refuses duplication.
        """
        from rapidshot.core.backend import BACKENDS
        from rapidshot.sources import Window

        if backend not in BACKENDS:
            raise ConfigurationError(
                f"backend must be one of {', '.join(map(repr, BACKENDS))}, "
                f"got {backend!r}")
        if isinstance(source, Window):
            if backend == "dxgi":
                raise ConfigurationError(
                    f"source={source}: Desktop Duplication captures displays, "
                    "not windows. Use backend='wgc' or 'auto'.")
            backend = "wgc"
        if backend == "auto" and source is not None and not isinstance(source, Window):
            # The planner's measured choice, if this machine has one cached.
            # Only for an explicit source: a call without one keeps its 2.6
            # behaviour exactly, whatever has been measured since.
            from rapidshot import planner

            backend = planner.cached_backend(self, source) or "auto"
        if backend == "wgc":
            from rapidshot.core import wgc

            if not wgc.is_available():
                raise ConfigurationError(
                    "Windows.Graphics.Capture (backend='wgc') needs "
                    "rapidshot-native >= 0.3.0 on a Windows build that supports "
                    "it; this process has neither or not both. "
                    'pip install --upgrade "rapidshot[native]"')
            return "wgc"
        return "dxgi"

    def create(
        self,
        device_idx: Optional[int] = None,
        output_idx: Optional[int] = None,
        region: tuple = None,
        output_color: str = "RGB",
        nvidia_gpu: Optional[bool] = None,
        max_buffer_len: int = 64,
        prefer_integrated: Optional[bool] = None,
        pool_output: bool = True,
        timeout_ms: int = 10,
        pool_size_frames: int = 2,
        *,
        source=None,
        backend: str = "auto",
        cursor: bool = False,
        border: bool = False,
        client_area: bool = False,
        raise_on_failure: bool = False,
        output_memory: Optional[str] = None,
    ) -> "ScreenCapture":
        """
        Create a ScreenCapture instance.

        Args:
            source: What to capture -- ``rapidshot.Monitor``, ``Window``,
                ``Region`` or ``Recording``. When given, it replaces ``device_idx`` and
                ``output_idx`` (leave those at their defaults); ``region``
                still crops within a ``Monitor`` and must not be combined with
                a ``Region``. None keeps the 2.6 behaviour exactly.
            backend: ``"auto"``, ``"dxgi"`` (Desktop Duplication) or ``"wgc"``
                (Windows.Graphics.Capture).
            cursor: Draw the mouse pointer into every image, on both backends. Off,
                RapidShot does not draw it, and :attr:`Frame.cursor` tells where it is
                (Desktop Duplication only). Needs rapidshot-native >= 0.10.0 with
                Desktop Duplication.
            border: Have Windows draw its yellow border on the screen around what is
                captured, so that the person in front of it can see. Only
                Windows.Graphics.Capture can.
            client_area: Of a ``Window``, capture only what is inside its title bar,
                menu and frame. Needs rapidshot-native >= 0.10.0.
            raise_on_failure, output_memory: See :func:`rapidshot.create`.
            device_idx, output_idx: The older form of ``source=``. Gone in 3.0.
            region: Region to capture (left, top, right, bottom)
            output_color: Color format (RGB, RGBA, BGR, BGRA, GRAY)
            nvidia_gpu: The older form of ``output_memory="gpu"``. Gone in 3.0.
            max_buffer_len: Maximum buffer length for capture
            prefer_integrated: Try an Intel GPU first. Gone in 3.0: every adapter is
                tried anyway.
            pool_output: Reuse converted-frame buffers instead of allocating one
                per frame (default since 2.0). grab() then returns a
                PooledBuffer the caller must release. Pass False for the
                pre-2.0 behaviour.
            timeout_ms: How long each acquire waits for a new frame. 0 polls,
                costing ~4x the CPU for ~7% more frames; the default blocks.
                See ScreenCapture.timeout_ms for the measured curve.
            pool_size_frames: Buffers kept for grab() to hand out. Each is a
                full frame, so this is the main tunable part of the process
                footprint. The default is 2; raising it costs one full frame per
                step and bought no measurable throughput when measured (see
                ``ScreenCapture.__init__``). Raise it only if you hold several
                frames at once.

        Returns:
            ScreenCapture instance
        """
        if ScreenCapture is None:
            raise RapidshotError(
                "ScreenCapture is not available on this platform."
            ) from _capture_import_error
        if isinstance(source, Recording):
            return create(device_idx, output_idx, region, output_color, nvidia_gpu, max_buffer_len,
                          prefer_integrated, pool_output, timeout_ms, pool_size_frames, source=source,
                          backend=backend, cursor=cursor, border=border, client_area=client_area,
                          raise_on_failure=raise_on_failure, output_memory=output_memory)
        given = _old_options(device_idx, output_idx, nvidia_gpu, prefer_integrated)
        asked_for = backend
        nvidia_gpu = _wants_gpu_memory(output_memory, nvidia_gpu)
        logger.debug(f"Creating ScreenCapture with device_idx={device_idx}, output_idx={output_idx}, nvidia_gpu={nvidia_gpu}, prefer_integrated={prefer_integrated}, source={source}, backend={backend}")

        if source is not None:
            device_idx, output_idx, region = self._resolve_source(
                source, device_idx, output_idx, region)
        device_idx = device_idx or 0
        auto = backend == "auto"
        backend = self._resolve_backend(backend, source)
        window = getattr(source, "handle", None) if backend == "wgc" else None
        if client_area and window is None:
            raise ConfigurationError(
                "client_area=True is for a window; it needs source=rapidshot.Window(...).")
        if border and backend != "wgc":
            raise ConfigurationError(
                "border=True: Desktop Duplication has no border to show. Use backend='wgc'.")

        # If the user prefers an integrated GPU, try to find one automatically.
        # Not for an explicit source: that names the display, and switching
        # device_idx here would capture a different one. The preference still
        # orders the adapters tried for duplication below.
        if prefer_integrated and source is None:
            for idx, device in enumerate(self.devices):
                desc = device.desc.Description if device.desc and hasattr(device.desc, "Description") else ""
                if "intel" in desc.lower():
                    device_idx = idx
                    logger.info(f"Selecting integrated GPU: {desc} at index {idx}")
                    break
            else:
                # Not necessarily absent -- on a hybrid system the iGPU often
                # owns no output, so it is not in self.devices at all. It is
                # still a valid duplication target, and the candidate ordering
                # below puts it first so the pairing search reaches it before
                # the discrete adapter.
                logger.info(
                    "No integrated GPU owns an output; keeping the default "
                    "device index and trying integrated adapters first when "
                    "duplication is set up."
                )
        
        device_idx, output_idx = self._place(device_idx, output_idx)
        device = self.devices[device_idx]

        # Validate color format
        valid_color_formats = ["RGB", "RGBA", "BGR", "BGRA", "GRAY"]
        if output_color not in valid_color_formats:
            error_msg = f"Invalid color format: {output_color}. Must be one of {valid_color_formats}"
            logger.error(error_msg)
            raise ConfigurationError(error_msg)
        self._warn_of_old_options(given, source, device_idx, output_idx, asked_for)

        # Check if instance already exists
        # The duplication preference is part of the capture configuration, not
        # merely a hint used during construction. On an Optimus system whose
        # iGPU owns no output, both calls below have the same public device and
        # output indices but deliberately reverse the adapter candidate order.
        # Reusing the first instance would silently make the second call's
        # preference inert.
        # The backend is part of the key: one camera per output is a Desktop
        # Duplication rule (one duplication per output per process), not a
        # rule about outputs.
        instance_key = (device_idx, output_idx, bool(prefer_integrated), backend,
                        window)
        # Everything else the caller chose, as requested -- recorded before the
        # CuPy fallback below can rewrite nvidia_gpu, so the same request always
        # compares equal. The key above picks the output; this decides whether
        # the camera already on it is the one being asked for.
        requested = {
            "region": tuple(region) if region is not None else None,
            "output_color": output_color,
            "output_memory": "gpu" if nvidia_gpu else "cpu",
            "max_buffer_len": max_buffer_len,
            "pool_output": bool(pool_output),
            "timeout_ms": timeout_ms,
            "pool_size_frames": pool_size_frames,
            "cursor": bool(cursor),
            "border": bool(border),
            "client_area": bool(client_area),
            "raise_on_failure": bool(raise_on_failure),
        }
        existing = self._screencapture_instances.get(instance_key)
        # A released camera stays in this weak cache for as long as anything
        # still references it -- including the variable about to be rebound in
        # `camera.release(); camera = rapidshot.create()`. Returning it would
        # hand back a camera that silently yields None forever.
        if existing is not None and not getattr(existing, "released", False):
            built_with = getattr(existing, "_factory_config", None)
            if built_with is not None and "group" in built_with:
                raise ConfigurationError(
                    f"The camera for device {device_idx}, output {output_idx} belongs to a MonitorGroup. "
                    "Release the group first, or use another backend.")
            if getattr(existing, "_capture_permanently_failed", False):
                # It can never capture again, and would hold on to the display.
                logger.info("The camera there has failed for good. Releasing it and making a new one.")
                existing.release()
                existing = None
        if existing is not None and not getattr(existing, "released", False):
            built_with = getattr(existing, "_factory_config", None)
            if built_with is not None and built_with != requested:
                # Returning it anyway handed the caller frames in the wrong
                # format, region or processor, with nothing to say so.
                differing = ", ".join(
                    f"{name}={built_with.get(name)!r} (asked for {value!r})"
                    for name, value in requested.items()
                    if built_with.get(name) != value)
                raise ConfigurationError(
                    f"A camera for device {device_idx}, output {output_idx} "
                    f"already exists with different settings: {differing}. "
                    "RapidShot keeps one camera per output; call release() on "
                    "the existing camera before creating one with other settings."
                )
            logger.info(f"Found existing ScreenCapture instance for Device {device_idx}--Output {output_idx}")
            return existing

        try:
            output = self.outputs[device_idx][output_idx]
            output.update_desc()
            if backend == "wgc":
                # WGC frames come in the source's displayed orientation and at
                # its own size, so the camera lays regions out against WGC's
                # geometry rather than the DXGI output's.
                from rapidshot.core import wgc

                inside = {"client_area": True} if client_area else {}
                output = (wgc.WindowGeometry(window, **inside) if window is not None
                          else wgc.WgcMonitorGeometry(output))
            
            if nvidia_gpu:
                try:
                    import cupy  # type: ignore[import-not-found]
                    logger.info("Using NVIDIA GPU acceleration with CuPy")
                except ImportError:
                    nvidia_gpu = False
                    logger.warning("NVIDIA GPU acceleration requested but CuPy not available. Falling back to CPU mode.")
            
            def build(output, backend):
                return ScreenCapture(
                    output=output,
                    device=device,
                    candidate_devices=self._duplication_candidates(
                        device, prefer_integrated
                    ),
                    region=region,
                    output_color=output_color,
                    nvidia_gpu=nvidia_gpu,
                    max_buffer_len=max_buffer_len,
                    pool_output=pool_output,
                    timeout_ms=timeout_ms,
                    pool_size_frames=pool_size_frames,
                    backend=backend,
                    source=source,
                    cursor=cursor,
                    border=border,
                    raise_on_failure=raise_on_failure,
                )

            try:
                screencapture = build(output, backend)
            except Exception as e:
                # backend="auto" chose Desktop Duplication and every adapter
                # refused it: the process is not where the desktop is
                # composed. WGC does not need to be, so that is what "auto"
                # means here -- said out loud, not done silently.
                from rapidshot.core import wgc

                if not (auto and backend == "dxgi"
                        and getattr(e, "duplication_refused", False)
                        and wgc.is_available()):
                    raise
                logger.warning(
                    "Desktop Duplication was refused on every adapter; capturing "
                    f"{source or f'device {device_idx}, output {output_idx}'} "
                    "through Windows.Graphics.Capture instead.")
                backend = "wgc"
                instance_key = instance_key[:3] + ("wgc", None)
                screencapture = build(wgc.WgcMonitorGeometry(output), backend)
            screencapture._factory_config = requested
            self._screencapture_instances[instance_key] = screencapture

            # Small delay to ensure initialization is complete
            time.sleep(0.1)
            logger.info(f"Created new ScreenCapture instance for Device {device_idx}--Output {output_idx}")
            return screencapture
        except RapidshotError as e:
            # As it is: its class says whether to try again, or what else to do.
            logger.error(f"Failed to create ScreenCapture instance: {e}")
            raise
        except Exception as e:
            error_msg = f"Failed to create ScreenCapture instance: {e}"
            logger.error(error_msg)
            # An empty region, for example.
            wrong = isinstance(e, (TypeError, ValueError))
            raise (ConfigurationError if wrong else RapidshotError)(error_msg) from e

    def device_info(self) -> str:
        """
        Get information about available devices.
        
        Returns:
            String with device information
        """
        ret = ""
        for idx, device in enumerate(self.devices):
            ret += f"Device[{idx}]:{device}\n"
        # Devices only cover adapters that drive a display. Adapters that do
        # not are invisible here otherwise, which is what makes a hybrid
        # system look like a plain single-GPU one.
        ret += self.topology.describe() + "\n"
        return ret

    def topology_info(self) -> str:
        """
        Get the GPU/display topology: which adapters exist, which drive a
        display, and what that implies for capture.

        Returns:
            Multi-line string
        """
        return self.topology.describe()

    def output_info(self) -> str:
        """
        Get information about available outputs.
        
        Returns:
            String with output information
        """
        ret = ""
        for number, (didx, idx, output) in enumerate(self._displays()):
            ret += f"Device[{didx}] Output[{idx}]: "
            ret += f"Resolution:{output.resolution} Rotation:{output.rotation_angle} "
            # An output attached after the metadata was read has no entry;
            # create() already tolerates that, and this raised TypeError.
            metadata = self.output_metadata.get(output.devicename)
            ret += f"Primary:{metadata[1] if metadata else 'unknown'} "
            bounds = output.desc.DesktopCoordinates
            ret += f"Position:({bounds.left}, {bounds.top}) Source:Monitor({number})\n"
        return ret

    def clean_up(self) -> None:
        """
        Release all created screencapture instances.
        """
        logger.info("Cleaning up all ScreenCapture instances")
        for _, screencapture in self._screencapture_instances.items():
            try:
                screencapture.release()
            except Exception as e:
                logger.warning(f"Error releasing ScreenCapture instance: {e}")

    def reset(self) -> None:
        """
        Reset the factory, releasing all resources.
        """
        logger.info("Resetting RapidshotFactory")
        self.clean_up()
        self._screencapture_instances.clear()
        Singleton._instances.clear()


# Global factory instance
__factory = None
# Guards __factory. Separate from Singleton._lock: this one also covers reset(),
# which has to clear the global and the instance registry together.
__factory_lock = threading.RLock()

def _window_display_name(hwnd: int) -> str:
    """GDI name of the display a window is on (``\\\\.\\DISPLAY1``), or ""."""
    import ctypes
    from ctypes import wintypes

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                    ("szDevice", wintypes.WCHAR * 32)]

    try:
        user32 = ctypes.WinDLL("user32")   # private handle; see util/io.py
        user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.MonitorFromWindow.restype = wintypes.HMONITOR
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR,
                                           ctypes.POINTER(MONITORINFOEXW)]
        user32.GetMonitorInfoW.restype = wintypes.BOOL
        monitor = user32.MonitorFromWindow(hwnd, 2)   # MONITOR_DEFAULTTONEAREST
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(info)
        if monitor and user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return info.szDevice
    except (OSError, AttributeError):  # pragma: no cover - non-Windows
        pass
    return ""


def get_factory() -> "RapidshotFactory":
    """
    Get the global factory instance, initializing it if necessary.

    Returns:
        RapidshotFactory instance
    """
    global __factory
    if __factory is not None:
        return __factory
    with __factory_lock:
        if __factory is None:
            try:
                __factory = RapidshotFactory()
            except Exception as e:
                logger.error(f"Failed to initialize RapidshotFactory: {e}")
                raise
        return __factory

def _any_device():
    """A GPU to play a recording on. It needs no display, so Windows' software one will do."""
    try:
        return get_factory().devices[0]
    except RapidshotError as error:
        for adapter in enum_dxgi_adapters() if _io_import_error is None else ():
            try:
                return Device(adapter)
            except Exception as why:
                logger.debug(f"An adapter could not be opened: {why}")
        raise error


def _old_options(device_idx, output_idx, nvidia_gpu, prefer_integrated) -> Dict[str, Any]:
    """Those the caller gave. ``output_idx=None`` cannot be told from leaving it out."""
    options = {"device_idx": device_idx, "output_idx": output_idx, "nvidia_gpu": nvidia_gpu,
               "prefer_integrated": prefer_integrated}
    return {name: value for name, value in options.items() if value is not None}


def _warn_of_old_options(given, new) -> None:
    """``new`` is what stands for the display, if the old options named one."""
    if not given:
        return
    notes = []
    if given.get("nvidia_gpu"):
        new = [*new, 'output_memory="gpu"']
        notes.append("It raises an error where CuPy or an NVIDIA GPU is missing, instead of falling back to NumPy.")
    if "prefer_integrated" in given:
        notes.append("prefer_integrated has no successor: every graphics adapter is tried.")
    old = ", ".join(f"{name}={value!r}" for name, value in given.items())
    instead = (f"Use create({', '.join(new)}), and give other options by name."
               if new else f"Leave {'it' if len(given) == 1 else 'them'} out.")
    warn_caller(" ".join([f"RapidShot 3.0 removes these options of create(): {old}. {instead}", *notes]),
                DeprecationWarning)


def _wants_gpu_memory(output_memory, nvidia_gpu) -> bool:
    """Whether the camera is to deliver GPU arrays, from either form of that option."""
    if output_memory is None:
        return bool(nvidia_gpu)
    if nvidia_gpu:
        raise ConfigurationError("output_memory= replaces nvidia_gpu=; leave nvidia_gpu out.")
    if output_memory not in ("cpu", "gpu"):
        raise ConfigurationError(f"output_memory must be 'cpu' or 'gpu', got {output_memory!r}")
    if output_memory == "gpu":
        # Unlike nvidia_gpu=True: the caller would get arrays of another library.
        try:
            import cupy  # type: ignore[import-not-found]
            found = cupy.cuda.runtime.getDeviceCount()
        except Exception as error:
            why: Optional[Exception] = error
        else:
            why = None if found else RuntimeError("no CUDA device")
        if why is not None:
            raise NotPossibleError(
                "output_memory='gpu' delivers CuPy arrays, which need CuPy and an NVIDIA GPU: "
                f"{why}. On any GPU, grab_frame() with GpuConverter keeps the image there.") from why
    return output_memory == "gpu"


def _play(recording, *, region, output_color, **options) -> "ScreenCapture":
    from rapidshot.recording import _Player

    valid_color_formats = ["RGB", "RGBA", "BGR", "BGRA", "GRAY"]
    if output_color not in valid_color_formats:
        raise ConfigurationError(f"Invalid color format: {output_color}. Must be one of {valid_color_formats}")
    device = _any_device()
    player = _Player(recording)
    try:
        saved = player.image.geometry.region
        if region is None and saved not in ((0, 0, 0, 0), (0, 0, *player.resolution)):
            region = saved
        return ScreenCapture(output=player, device=device, region=region, output_color=output_color,
                             backend=player.backend, source=recording, **options)
    except BaseException:
        player.close()
        raise


def create(
    device_idx: Optional[int] = None,
    output_idx: Optional[int] = None,
    region: tuple = None,
    output_color: str = "RGB",
    nvidia_gpu: Optional[bool] = None,
    max_buffer_len: int = 64,
    prefer_integrated: Optional[bool] = None,
    pool_output: bool = True,
    timeout_ms: int = 10,
    pool_size_frames: int = 2,
    *,
    source=None,
    backend: str = "auto",
    cursor: bool = False,
    border: bool = False,
    client_area: bool = False,
    raise_on_failure: bool = False,
    output_memory: Optional[str] = None,
) -> "ScreenCapture":
    """
    Create a ScreenCapture instance.
    
    Args:
        source: What to capture: ``rapidshot.Monitor(index)``,
            ``rapidshot.Window(handle)``, ``rapidshot.Region(l, t, r, b)`` or
            ``rapidshot.Recording(path)``.
            Replaces ``device_idx``/``output_idx``, with which it cannot be
            combined: :func:`output_info` shows which ``Monitor`` each pair is.
            None keeps the 2.6 behaviour exactly.
        backend: ``"auto"``, ``"dxgi"`` (Desktop Duplication) or ``"wgc"``
            (Windows.Graphics.Capture).
        cursor: Draw the mouse pointer into every image, on both backends. Off,
            RapidShot does not draw it, and :attr:`Frame.cursor` tells where it is
            (Desktop Duplication only). Needs rapidshot-native >= 0.10.0 with
            Desktop Duplication.
        border: Have Windows draw its yellow border on the screen around what is
            captured, so that the person in front of it can see. Only
            Windows.Graphics.Capture can.
        client_area: Of a ``Window``, capture only what is inside its title bar,
            menu and frame. Needs rapidshot-native >= 0.10.0.
        output_memory: Where :meth:`~ScreenCapture.grab` puts the pixels: ``"cpu"``,
            the default, for NumPy arrays, or ``"gpu"`` for arrays in GPU memory,
            converted there. Those are CuPy arrays, so that needs an NVIDIA GPU
            today, and raises an :class:`~rapidshot.UnavailableError` without. On
            any GPU, :meth:`~ScreenCapture.grab_frame` with ``GpuConverter`` keeps
            the image on the GPU.
        raise_on_failure: When there will never be another image, have every call
            that returns one raise, as from RapidShot 3.0: a
            :class:`~rapidshot.SourceGoneError` once the window was closed or
            capture has failed for good, a :class:`~rapidshot.MisuseError` once the
            camera was released. Off, they return None (``shot()`` False), the same
            as when nothing is new, and the first one gives a ``FutureWarning``. What
            passes by itself, such as a locked PC, is None either way; see
            :attr:`ScreenCapture.suspended_reason`.
        device_idx, output_idx: The older form of ``source=``. Gone in 3.0. Without an
            ``output_idx``, the primary display if it is on that device, or else its
            first one.
        region: Region to capture (left, top, right, bottom)
        output_color: Color format (RGB, RGBA, BGR, BGRA, GRAY)
        nvidia_gpu: The older form of ``output_memory="gpu"``. Where that cannot be
            had it logs a warning and delivers NumPy arrays instead. Gone in 3.0.
        max_buffer_len: Maximum buffer length for capture
        prefer_integrated: Try an Intel GPU first. Gone in 3.0: every adapter is tried
            anyway.
        pool_output: Reuse converted-frame buffers (default since 2.0); grab()
            then returns a PooledBuffer the caller must release. Pass False
            for the pre-2.0 behaviour of a freshly allocated array.
        
    Returns:
        ScreenCapture instance
    """
    if isinstance(source, Recording):
        named = {"device_idx": device_idx, "output_idx": output_idx or 0, "prefer_integrated": prefer_integrated,
                 "backend": backend != "auto", "cursor": cursor, "border": border, "client_area": client_area}
        if any(named.values()):
            raise ConfigurationError(
                f"{', '.join(name for name, value in named.items() if value)}: what is in a recording was "
                "decided when it was made.")
        _warn_of_old_options(_old_options(device_idx, output_idx, nvidia_gpu, prefer_integrated), [])
        return _play(source, region=region, output_color=output_color,
                     nvidia_gpu=_wants_gpu_memory(output_memory, nvidia_gpu),
                     max_buffer_len=max_buffer_len, pool_output=pool_output, timeout_ms=timeout_ms,
                     pool_size_frames=pool_size_frames, raise_on_failure=raise_on_failure)
    factory = get_factory()
    return factory.create(
        device_idx=device_idx,
        output_idx=output_idx,
        region=region,
        output_color=output_color,
        nvidia_gpu=nvidia_gpu,
        max_buffer_len=max_buffer_len,
        prefer_integrated=prefer_integrated,
        pool_output=pool_output,
        timeout_ms=timeout_ms,
        pool_size_frames=pool_size_frames,
        source=source,
        backend=backend,
        cursor=cursor,
        border=border,
        client_area=client_area,
        raise_on_failure=raise_on_failure,
        output_memory=output_memory,
    )

def plan(source=None, consumer=None, size=None, calibrate=False, seconds=2.0):
    """How ``source`` would be captured here, and why -- see :mod:`rapidshot.planner`.

    Returns a :class:`rapidshot.planner.CapturePlan`; ``print()`` it for the
    decision and its evidence. ``calibrate=True`` measures every available
    backend now (a few seconds each) and caches the result, which
    ``create(source=..., backend="auto")`` then follows.
    """
    from rapidshot.planner import plan as _plan

    return _plan(source=source, consumer=consumer, size=size,
                 calibrate=calibrate, seconds=seconds)


def device_info() -> str:
    """
    Get information about available devices.
    
    Returns:
        String with device information
    """
    factory = get_factory()
    return factory.device_info()

def output_info() -> str:
    """
    Get information about available outputs.

    Returns:
        A line for each display: its indices, size and rotation, whether it is the
        primary one, its top left corner on the desktop, and the ``Monitor`` to give
        ``create(source=...)`` for it.
    """
    factory = get_factory()
    return factory.output_info()

def topology_info() -> str:
    """
    Get the GPU/display topology.

    Unlike device_info(), this reports adapters that cannot capture too — a
    render-only dGPU on a hybrid laptop, or a software adapter. Safe to call on
    a machine where capture itself is unavailable: it probes DXGI directly
    rather than going through the factory.

    Returns:
        String describing the topology
    """
    global __factory
    if __factory is not None:
        return __factory.topology_info()
    return probe_topology().describe()

def clean_up() -> None:
    """
    Release all created screencapture instances.
    """
    with __factory_lock:
        factory = __factory
    # Outside the lock: releasing cameras is slow, and holding the lock across
    # it would block every concurrent create() for the duration.
    if factory is not None:
        factory.clean_up()

def reset() -> None:
    """
    Reset the library, releasing all resources.
    """
    global __factory
    # Held across the whole teardown, not just the swap. `RapidshotFactory.reset`
    # also clears `Singleton._instances`, and between clearing the global and
    # clearing that registry a concurrent get_factory() would be handed back the
    # very factory being torn down. reset() is not on any hot path, and it calls
    # nothing that reaches get_factory().
    with __factory_lock:
        factory, __factory = __factory, None
        if factory is not None:
            factory.reset()

def capabilities(probe_gpu: bool = False) -> Dict[str, Any]:
    """Everything about this machine that decides what RapidShot can do.

    One call, one shape, never raises. Every section is independent and a
    failure in one is reported inside that section rather than aborting the
    report -- the machine where this matters most is the one where something is
    already broken.

    ``probe_gpu`` additionally runs the native cross-adapter probe, which
    creates D3D devices and allocates a shared heap. That is real GPU work and
    is off by default so a diagnostic cannot itself destabilise the thing being
    diagnosed.

    Sections:

    ``rapidshot``
        Version, and whether the optional native extension is loaded and from
        where (a local build and the wheel can both be present and differ).
    ``platform``
        OS, Python, and the packages whose versions change behaviour.
    ``capture``
        Adapter topology: how many adapters, which drive displays, and whether
        this is a hybrid system where the GPU tensor needs a cross-adapter hop.
    ``gpu``
        What the native extension can actually do here, rather than what it was
        compiled with.
    ``dependencies``
        Optional consumers -- CuPy, OpenCV, PIL, ONNX Runtime -- and their
        versions where importable.

    For a printable version see :func:`diagnose`.
    """
    import platform as _platform
    import sys as _sys

    report: Dict[str, Any] = {}

    report["rapidshot"] = {"version": __version__}
    try:
        from rapidshot import native as _native
        report["rapidshot"]["native_extension"] = _native.is_available()
        report["rapidshot"]["native_build"] = _native.build_info()
    except Exception as exc:
        report["rapidshot"]["native_extension"] = False
        report["rapidshot"]["error"] = f"{type(exc).__name__}: {exc}"

    report["platform"] = {
        "os": _platform.platform(),
        "python": _platform.python_version(),
        "machine": _platform.machine(),
        "processor": _platform.processor(),
    }

    # Topology, as text and as counts. The text is what a user pastes into an
    # issue; the counts are what code branches on.
    capture: Dict[str, Any] = {}
    try:
        from rapidshot.util.topology import probe_topology

        topology = probe_topology()
        capture["kind"] = getattr(topology, "kind", None)
        adapters = getattr(topology, "adapters", []) or []
        capture["adapter_count"] = len(adapters)
        capture["display_adapters"] = sum(
            1 for a in adapters if getattr(a, "output_count", 0))
        capture["adapters"] = [
            {"description": getattr(a, "description", None),
             "vendor": getattr(a, "vendor", None),
             "outputs": getattr(a, "output_count", None),
             "dedicated_vram_mb": (getattr(a, "dedicated_video_memory", 0) or 0) // (1024 * 1024),
             "software": getattr(a, "is_software", None)}
            for a in adapters
        ]
        capture["cross_adapter_required_for_gpu_tensor"] = (
            getattr(topology, "kind", None) == "hybrid")
        # Every display on a software adapter: no GPU at all, as in a virtual
        # machine without GPU passthrough or a CI runner. Capture works; the GPU
        # paths run on the CPU, emulated (rapidshot.SoftwareGpuWarning).
        displays = [a for a in adapters if getattr(a, "output_count", 0)]
        capture["display_on_software_gpu"] = bool(displays) and all(
            getattr(a, "is_software", False) for a in displays)
        # A display connected to one GPU and listed under the one this
        # process runs on: Desktop Duplication is refused, and the fix is the
        # per-app GPU setting, not anything in firmware.
        capture["render_offloads"] = [
            {"output": o.output, "wired_to": o.wired_to,
             "listed_under": o.listed_under}
            for o in getattr(topology, "render_offloads", ()) or ()
        ]
    except Exception as exc:
        capture["error"] = f"{type(exc).__name__}: {exc}"
    report["capture"] = capture

    gpu: Dict[str, Any] = {}
    try:
        from rapidshot import native as _native

        gpu["available"] = _native.is_available()
        if _native.is_available():
            for name, probe in (("shareable_buffers", _native.probe_shareable_buffers),
                                ("onnxruntime", _native.probe_onnxruntime)):
                try:
                    gpu[name] = probe()
                except Exception as exc:
                    gpu[name] = {"error": f"{type(exc).__name__}: {exc}"}
            if probe_gpu:
                try:
                    gpu["cross_adapter"] = _native.probe_cross_adapter()
                except Exception as exc:
                    gpu["cross_adapter"] = {"error": f"{type(exc).__name__}: {exc}"}
            else:
                gpu["cross_adapter"] = "not probed (pass probe_gpu=True)"
    except Exception as exc:
        gpu["error"] = f"{type(exc).__name__}: {exc}"
    report["gpu"] = gpu

    dependencies: Dict[str, Any] = {}
    for module in ("numpy", "comtypes", "cupy", "cv2", "PIL", "onnxruntime"):
        try:
            imported = __import__(module)
            dependencies[module] = getattr(imported, "__version__", "unknown")
        except Exception:
            dependencies[module] = None
    report["dependencies"] = dependencies

    return report


def diagnose(probe_gpu: bool = False) -> str:
    """:func:`capabilities` rendered for a human, and for an issue report.

    The text is the point: most "it does not work" reports are answerable from
    this output alone, and asking a user to run one command beats asking them
    to run six and paste the results in the right order.
    """
    from rapidshot.util.dpi import awareness_name, process_awareness

    report = capabilities(probe_gpu=probe_gpu)
    lines = ["RapidShot diagnostics", "=" * 21, ""]

    shot = report["rapidshot"]
    lines.append(f"rapidshot {shot.get('version')}")
    build = shot.get("native_build") or {}
    if shot.get("native_extension"):
        lines.append(f"  native extension : yes ({build.get('source', 'unknown source')})")
        lines.append(f"  native version   : {build.get('version')} / {build.get('stage')}")
    else:
        lines.append("  native extension : NO -- GPU tensor and cross-adapter "
                     "transfer unavailable")
        lines.append("                     install with: pip install rapidshot-native")

    plat = report["platform"]
    lines += ["", f"platform : {plat.get('os')}",
              f"python   : {plat.get('python')}",
              f"cpu      : {plat.get('processor')}",
              f"scaling  : this program is {awareness_name(process_awareness())}"]

    capture = report["capture"]
    lines += ["", "capture"]
    if "error" in capture:
        lines.append(f"  topology unavailable: {capture['error']}")
    else:
        lines.append(f"  topology  : {capture.get('kind')} "
                     f"({capture.get('adapter_count')} adapters, "
                     f"{capture.get('display_adapters')} driving a display)")
        offloads = capture.get("render_offloads") or []
        listing_only = {o["listed_under"] for o in offloads}
        for adapter in capture.get("adapters", []):
            outputs = adapter.get("outputs")
            listed = (", listed for this process, not connected"
                      if adapter.get("description") in listing_only else "")
            lines.append(f"    - {adapter.get('description')} "
                         f"({adapter.get('vendor')}, {outputs} output"
                         f"{'' if outputs == 1 else 's'}{listed})")
        if offloads:
            lines.append("  NOTE: this process runs on a different GPU from the one "
                         "the display is connected to,")
            lines.append("        so Desktop Duplication is refused (Windows.Graphics."
                         "Capture still works).")
            for o in offloads:
                lines.append(f"        {o['output']}: connected to {o['wired_to']}, "
                             f"listed under {o['listed_under']}")
            program = getattr(sys, "_base_executable", None) or sys.executable
            lines.append("        Fix: Settings > System > Display > Graphics, set")
            lines.append(f"        {program}")
            lines.append("        to the GPU the display is connected to "
                         "('Power saving' for an integrated one).")
        elif capture.get("cross_adapter_required_for_gpu_tensor"):
            lines.append("  NOTE: hybrid system. Capture runs on the display "
                         "adapter, so a GPU tensor")
            lines.append("        must cross adapters before CUDA can import it.")
        if capture.get("display_on_software_gpu"):
            lines.append("  NOTE: the display is driven by a software GPU (no GPU here,")
            lines.append("        e.g. a virtual machine or server). Capture works, but")
            lines.append("        GpuConverter and TensorStream would run on the CPU,")
            lines.append("        emulated, at many times the cost of grab(): use grab(),")
            lines.append("        with to_nchw() for a tensor.")

    deps = report["dependencies"]
    lines += ["", "optional dependencies"]
    for name, version in deps.items():
        lines.append(f"  {name:12} {version if version else '-- not installed'}")

    gpu = report["gpu"]
    if isinstance(gpu.get("cross_adapter"), str):
        lines += ["", f"cross-adapter    : {gpu['cross_adapter']}"]
    elif isinstance(gpu.get("cross_adapter"), dict):
        probe = gpu["cross_adapter"]
        lines += ["", f"cross-adapter    : {probe.get('source')} -> "
                      f"{probe.get('destination')} "
                      f"(representative={probe.get('representative')})"]
    return "\n".join(lines)


def get_version_info() -> Dict[str, Any]:
    """
    Get version information about RapidShot and its dependencies.
    
    Returns:
        Dictionary with version information
    """
    info = {
        "rapidshot": {
            "version": __version__,
            "author": __author__,
            "description": __description__,
        },
        "system": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "dependencies": {}
    }
    
    # Check numpy
    try:
        import numpy
        info["dependencies"]["numpy"] = numpy.__version__
    except ImportError:
        info["dependencies"]["numpy"] = "not installed"
    
    # Check cupy
    try:
        import cupy  # type: ignore[import-not-found]
        info["dependencies"]["cupy"] = cupy.__version__
    except ImportError:
        info["dependencies"]["cupy"] = "not installed"
    
    # Check pillow
    try:
        from PIL import __version__ as pil_version  # type: ignore[import-not-found]
        info["dependencies"]["pillow"] = pil_version
    except ImportError:
        info["dependencies"]["pillow"] = "not installed"
    
    # Check opencv
    try:
        import cv2  # type: ignore[import-not-found]
        info["dependencies"]["opencv"] = cv2.__version__
    except ImportError:
        info["dependencies"]["opencv"] = "not installed"
    
    # Check comtypes
    try:
        import comtypes  # type: ignore[import-untyped]
        info["dependencies"]["comtypes"] = comtypes.__version__
    except (ImportError, AttributeError):
        info["dependencies"]["comtypes"] = "version unknown"
    
    return info

# Version information. Single source in rapidshot/_version.py -- see the note
# there for why it is not written out again here.
from rapidshot._version import __version__
__author__ = "Rapidshot Contributors"
__description__ = "Windows screen and window capture for Python: NumPy frames, or model-ready FP16 GPU tensors for PyTorch, CuPy and DLPack without a CPU round trip"

