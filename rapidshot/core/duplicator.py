import ctypes
import itertools
import logging
import os
import comtypes  # type: ignore[import-untyped]
from rapidshot.util.logging import get_logger
from time import sleep
from dataclasses import dataclass, field, InitVar
from typing import List, Tuple, Optional, Union
from rapidshot._libs.d3d11 import *
from rapidshot._libs.dxgi import (
    DXGI_ERROR_ACCESS_LOST,
    DXGI_ERROR_MORE_DATA,
    DXGI_ERROR_WAIT_TIMEOUT,
    DXGI_ERROR_DEVICE_REMOVED,
    DXGI_ERROR_DEVICE_RESET,
    DXGI_ERROR_INVALID_CALL,
    DXGI_ERROR_UNSUPPORTED,
    DXGI_ERROR_NOT_FOUND, # For cursor shape
    DXGI_ERROR_SESSION_DISCONNECTED,
    DXGI_RECOVERABLE_ERRORS,
    DXGI_DEVICE_ERRORS,
    DXGI_PROTECTED_CONTENT_ERRORS,
    DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
    ABANDONED_MUTEX_EXCEPTION, # Already used
    IDXGIOutputDuplication,
    IDXGIOutput5,
    DXGI_OUTDUPL_POINTER_POSITION,
    DXGI_OUTDUPL_POINTER_SHAPE_INFO,
    DXGI_OUTDUPL_FRAME_INFO,
    DXGI_OUTDUPL_MOVE_RECT,
    IDXGIResource,
    RECT,
)
from rapidshot._libs.dxgi import E_ACCESSDENIED
from rapidshot.core.device import Device
from rapidshot.core.output import Output
from rapidshot.util.desktop import describe_desktop_access
from rapidshot.util.errors import (
    RapidShotError,
    RapidShotDXGIError,
    RapidShotReinitError,
    RapidShotDeviceError,
    RapidShotConfigError,
    RapidShotProtectedContentError,
    RapidShotTimeoutError # Though timeout is handled locally, good to have if needed
)

# Configure logging
logger = logging.getLogger(__name__)

# Error constants for better reporting
# Upper bounds on the buffer sizes the driver reports. These fields are
# allocated from directly, so a corrupt value -- a garbage frame info after a
# driver fault -- would otherwise become a multi-gigabyte ctypes allocation on
# the capture thread. Real values are orders of magnitude smaller: metadata is
# 16-24 bytes per rect, and the largest cursor Windows draws is a few hundred
# kilobytes of pixels.
MAX_METADATA_BUFFER_BYTES = 16 * 1024 * 1024
MAX_POINTER_SHAPE_BUFFER_BYTES = 16 * 1024 * 1024

CURSOR_ERRORS = {
    "NO_SHAPE": "No cursor shape available",
    "SHAPE_BUFFER_EMPTY": "Cursor shape buffer is empty",
    "BUFFER_TOO_SMALL": "Provided buffer is too small for cursor shape",
    "QUERY_FAILED": "Failed to query cursor shape information",
    "INTERFACE_ERROR": "Failed to access cursor interface"
}

# Formats offered to DuplicateOutput1, in preference order. The desktop is
# normally BGRA8; the wider formats are listed so an HDR or 10-bit desktop
# duplicates instead of failing outright.
DUPLICATE_OUTPUT1_FORMATS = (
    DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
)

# Env var escape hatch: set RAPIDSHOT_DUPLICATE_OUTPUT=legacy to force the
# pre-1.5 DuplicateOutput path if a driver misbehaves on DuplicateOutput1.
_DUPLICATE_OUTPUT_ENV = "RAPIDSHOT_DUPLICATE_OUTPUT"

# Process-unique id per Duplicator. Consumers that cache anything keyed on a
# captured texture's address need this: COM addresses are recycled, so a
# released surface and a later unrelated one can share a pointer. Pairing the
# pointer with the duplicator that produced it makes the identity sound,
# because a recycled address necessarily belongs to a different duplicator.
_duplicator_ids = itertools.count(1)

# AcquireNextFrame refusals with DXGI_ERROR_INVALID_CALL, in a row and with no
# frame held, after which the duplication is treated as lost. One is the call
# DXGI documents for "a frame is still outstanding"; with none outstanding, a
# run of them means DXGI invalidated the duplication somewhere this class did
# not see. On an RTX 4060 (driver 32.0.16.2101, 2026-11-12) that is what
# followed an HDR switch whose ACCESS_LOST surfaced on ReleaseFrame: 360,694
# refusals over 48 s, and grab_frame() returning None for all of them.
_INVALID_CALL_LIMIT = 3


def _format_hresult(hresult) -> str:
    """Render an HRESULT as 0x-prefixed hex, tolerating non-integer values."""
    if isinstance(hresult, int):
        return f"{hresult & 0xFFFFFFFF:#010x}"
    return str(hresult)


# `last_error` after a timed-out acquire. Built once: it is the same every time,
# and on a still screen it is recorded on every call.
WAIT_TIMEOUT_MESSAGE = (
    "AcquireNextFrame timed out with no new frame "
    f"(HRESULT: {_format_hresult(DXGI_ERROR_WAIT_TIMEOUT)})"
)


def _protected_refusal(hresult) -> str:
    """What to say about a refusal that nothing about the desktop explains."""
    if hresult == E_ACCESSDENIED:
        # The generic code does not say why, so neither does this. A display
        # going to sleep is refused for about 4 s before Windows reports it.
        return ("Desktop duplication was denied, and no locked session, secure "
                "desktop or sleeping display was found to explain it. Protected "
                "(HDCP/DRM) content on screen is a possible cause: close or move "
                "the protected player window and retry. A display that is just "
                "going to sleep is refused in the same way.")
    return ("Desktop duplication was denied because protected (HDCP/DRM) content "
            "is on screen. Close or move the protected player window and retry.")


def _desktop_refusal(hresult, detail: str = "") -> Optional[RapidShotError]:
    """Return a desktop-specific error if that is what a refusal really means.

    ``DuplicateOutput`` reports "protected content is on screen", "you are not
    on the input desktop" and "the display is asleep" as a bare
    ``E_ACCESSDENIED``. Reporting the others as the first is actively
    misleading: a locked workstation, an open UAC prompt, and a Session 0
    service all told the user to close a protected player window that does not
    exist. Measured 2026-08-06 by moving a thread
    to a fresh desktop with ``CreateDesktop``, which reproduces the HRESULT
    exactly.

    Only plain ``E_ACCESSDENIED`` is ambiguous. ``DXGI_ERROR_ACCESS_DENIED``
    and ``DXGI_ERROR_CANNOT_PROTECT_CONTENT`` are specific to protected
    content, so they are left alone.

    Returns:
        A ``RapidShotConfigError`` naming the real cause, or None to let the
        caller report protected content.
    """
    if hresult != E_ACCESSDENIED:
        return None
    state = describe_desktop_access()
    if state.blocked_reason is None:
        return None
    prefix = f"{detail} — " if detail else ""
    return RapidShotConfigError(
        f"{prefix}Desktop duplication was denied: {state.blocked_reason}",
        hresult=hresult,
    )


# DuplicateOutput1 answers DXGI_ERROR_UNSUPPORTED (0x887A0004) to a thread that
# is not per-monitor DPI aware. Measured 2026-11-11 on an Intel UHD (7d67) PC:
# an unaware or system-aware process was refused every time, per-monitor v1
# and v2 accepted, and so did a thread-only v2 context in an otherwise unaware
# process. `core/output.py` asks for per-monitor awareness process-wide, but a
# host that fixed a different awareness first (its manifest, or an earlier
# call) keeps it, and every such process silently got the legacy path with no
# 10-bit or HDR formats. So the call is made with the calling thread raised,
# and the thread's own setting is put back after, exactly as rapidshot-core
# does it. Context handles are the documented negative pseudo-handles.
_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE = -3
_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
_DPI_AWARENESS_PER_MONITOR = 2
_DPI_AWARENESS_NAMES = {
    0: "DPI unaware",
    1: "system DPI aware",
    2: "per-monitor DPI aware",
}
_thread_dpi_api = None


def _thread_dpi():
    """user32's thread DPI calls on a private handle, or None where Windows
    predates them (10 1607)."""
    global _thread_dpi_api
    if _thread_dpi_api is None:
        try:
            user32 = ctypes.WinDLL("user32")  # private handle; see util/io.py
            get = user32.GetThreadDpiAwarenessContext
            set_ = user32.SetThreadDpiAwarenessContext
            awareness = user32.GetAwarenessFromDpiAwarenessContext
        except (OSError, AttributeError):
            _thread_dpi_api = False
            return None
        get.restype, get.argtypes = ctypes.c_void_p, []
        set_.restype, set_.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        awareness.restype, awareness.argtypes = ctypes.c_int, [ctypes.c_void_p]
        _thread_dpi_api = (get, set_, awareness)
    return _thread_dpi_api or None


def _thread_dpi_awareness() -> int:
    """0 unaware, 1 system, 2 per-monitor; -1 when it cannot be read."""
    api = _thread_dpi()
    if api is None:
        return -1
    get, _, awareness = api
    return awareness(get())


def _dpi_awareness_name(awareness: int) -> str:
    return _DPI_AWARENESS_NAMES.get(awareness, "of unknown DPI awareness")


class _PerMonitorDpiForThisThread:
    """The calling thread made per-monitor DPI aware inside the ``with``, then
    put back. A process-wide change is the host's business: it also moves
    every coordinate the process reads."""

    def __enter__(self):
        self.before = _thread_dpi_awareness()
        self.previous = None
        api = _thread_dpi()
        if api is None or self.before == _DPI_AWARENESS_PER_MONITOR:
            return self
        _, set_, _ = api
        # V2 needs Windows 10 1703; V1 is the fallback before that.
        for context in (
            _DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
            _DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE,
        ):
            previous = set_(ctypes.c_void_p(context))
            if previous:
                self.previous = previous
                break
        return self

    def __exit__(self, *exc):
        if self.previous is not None:
            _thread_dpi()[1](ctypes.c_void_p(self.previous))
        return False


def _legacy_duplication_forced() -> bool:
    """True if the env var asks for the pre-DuplicateOutput1 code path."""
    return os.environ.get(_DUPLICATE_OUTPUT_ENV, "").strip().lower() in (
        "legacy",
        "0",
        "duplicateoutput",
    )


@dataclass
class Cursor:
    """
    Dataclass for cursor information.
    """
    PointerPositionInfo: DXGI_OUTDUPL_POINTER_POSITION = field(
        default_factory=DXGI_OUTDUPL_POINTER_POSITION
    )
    PointerShapeInfo: DXGI_OUTDUPL_POINTER_SHAPE_INFO = field(
        default_factory=DXGI_OUTDUPL_POINTER_SHAPE_INFO
    )
    Shape: bytes = None


@dataclass
class Duplicator:
    """
    Desktop Duplicator implementation.
    Handles frame and cursor acquisition from the Desktop Duplication API.
    """
    texture: ctypes.POINTER(ID3D11Texture2D) = None
    duplicator: ctypes.POINTER(IDXGIOutputDuplication) = None
    updated: bool = False
    output: InitVar[Output] = None
    device: InitVar[Device] = None
    # How long AcquireNextFrame blocks waiting for the compositor to present.
    #
    # This one number is the whole difference in behaviour between this library
    # and the poll-based ones. Measured on the dev machine's 100 Hz output
    # against a source presenting at ~610 updates/s:
    #
    #     timeout   fps    hit%     calls     cpu%
    #           0  127.8    2.4%    26,224    68.6
    #           1  119.2   74.5%       801    19.5
    #           2  124.2   86.4%       719    16.9
    #           5  118.2   95.3%       621    18.9
    #          10  118.9  100.0%       595    15.7      <- default
    #          16  116.9  100.0%       585    16.9
    #
    # Throughput barely moves; CPU moves by 4x. Polling at 0 buys ~7% more
    # frames for ~4.4x the CPU, which is what DXcam does -- it calls
    # AcquireNextFrame(0) and reached 134 fps at 66% CPU in the same
    # comparison. 10 ms is the default because a capture stage in a pipeline
    # usually wants its cores back more than it wants the last 7% of frames.
    #
    # Exposed publicly as `ScreenCapture.timeout_ms`; see
    # `benchmarks/compare_libraries.py`.
    timeout_ms: int = 10
    cursor: Cursor = field(default_factory=Cursor)
    last_error: str = ""
    cursor_visible: bool = False
    protected_content_detected: bool = False
    used_duplicate_output1: bool = False
    # QPC timestamp of the most recent frame with new content, and how many
    # display updates DXGI coalesced into it. Both come straight from
    # DXGI_OUTDUPL_FRAME_INFO and are what Stage 3's Frame metadata is built on.
    last_present_time: int = 0
    accumulated_frames: int = 0
    # Counts acquired frames that carried new content, whoever consumed them:
    # grab(), shot(), grab_frame() or the capture thread. A frame's dirty rects
    # describe the change since the *previous* such frame, so anything that
    # patches a converted copy by dirty rect needs to know that no frame went
    # by in between -- and a frame taken by a different entry point is exactly
    # that. Paired with instance_id, (instance_id, frame_serial) names a frame.
    frame_serial: int = 0
    # Regions the compositor redrew, in desktop coordinates. None means the
    # metadata could not be read, which is not the same as an empty list.
    dirty_rects: Optional[List[Tuple[int, int, int, int]]] = None
    # Regions the compositor *moved* rather than redrew, as
    # (source_x, source_y, left, top, right, bottom) in desktop coordinates.
    # DXGI reports these separately from dirty rects and they are not repeated
    # there, so anything patching by dirty rect alone leaves them stale.
    move_rects: Optional[List[Tuple[int, int, int, int, int, int]]] = None
    # True when the driver merged rects rather than reporting them individually,
    # so the regions are an over-estimate of what actually changed.
    rects_coalesced: bool = False
    # See _duplicator_ids: identifies which duplicator a texture came from.
    instance_id: int = field(default_factory=lambda: next(_duplicator_ids))
    _frame_acquired: bool = False
    # Why the duplication was dropped where no caller could be told at once
    # (ReleaseFrame, or the INVALID_CALL run above), as (exception class,
    # HRESULT, message). update_frame() raises it on every call from then on,
    # so each capture path rebuilds as it does for access lost on acquire,
    # instead of reading "released" as "nothing new on screen" for ever.
    _lost: Optional[Tuple[type, Optional[int], str]] = None
    _invalid_call_streak: int = 0

    def __post_init__(self, output: Output, device: Device) -> None:
        """
        Initialize the duplicator.

        Args:
            output: Output to duplicate
            device: Device to use
        """
        self.output = output
        self.device = device
        self.texture = ctypes.POINTER(ID3D11Texture2D)()

        try:
            self.duplicator, self.used_duplicate_output1 = self._create_duplication(
                output, device
            )
            logger.info(
                f"Duplicator initialized for output: {output.devicename} "
                f"(DuplicateOutput1={self.used_duplicate_output1})"
            )

            # Store output dimensions and rotation
            self._output_width, self._output_height = self.output.resolution
            self._rotation_angle = self.output.rotation_angle

        except comtypes.COMError as ce:
            error_msg = f"Failed to initialize duplicator: {ce}"
            logger.error(error_msg)
            self.last_error = error_msg
            raise self._map_com_error(ce, "Failed to initialize duplicator") from ce

    def _create_duplication(
        self, output: Output, device: Device
    ) -> Tuple[ctypes.POINTER(IDXGIOutputDuplication), bool]:
        """
        Create the output duplication object.

        Prefers ``IDXGIOutput5.DuplicateOutput1``, which accepts an explicit
        list of formats the caller can consume (needed for HDR/10-bit desktops)
        and reports protected-content refusals distinguishably. Falls back to
        the legacy ``IDXGIOutput1.DuplicateOutput`` when IDXGIOutput5 is not
        available (pre-Windows 10 1607 / older drivers) or when
        ``RAPIDSHOT_DUPLICATE_OUTPUT=legacy`` is set.

        Returns:
            Tuple of (duplication interface, whether DuplicateOutput1 was used)
        """
        if _legacy_duplication_forced():
            logger.info(
                f"{_DUPLICATE_OUTPUT_ENV} requests the legacy path; "
                "skipping DuplicateOutput1."
            )
        else:
            try:
                output5 = output.output.QueryInterface(IDXGIOutput5)
            except comtypes.COMError as ce:
                logger.info(
                    "IDXGIOutput5 unavailable "
                    f"(HRESULT {_format_hresult(ce.args[0] if ce.args else None)}); "
                    "falling back to legacy DuplicateOutput."
                )
            else:
                formats = (ctypes.c_uint * len(DUPLICATE_OUTPUT1_FORMATS))(
                    *DUPLICATE_OUTPUT1_FORMATS
                )
                duplicator = ctypes.POINTER(IDXGIOutputDuplication)()
                failure = None
                with _PerMonitorDpiForThisThread() as dpi:
                    during = _thread_dpi_awareness()
                    try:
                        output5.DuplicateOutput1(
                            device.device,
                            0,  # Flags: reserved, must be zero
                            len(DUPLICATE_OUTPUT1_FORMATS),
                            formats,
                            ctypes.byref(duplicator),
                        )
                    except comtypes.COMError as ce:
                        failure = ce
                if dpi.previous is not None:
                    logger.info(
                        f"This thread is {_dpi_awareness_name(dpi.before)}; it was "
                        "made per-monitor DPI aware for DuplicateOutput1, which "
                        "requires it, and put back afterwards."
                    )
                if failure is None:
                    return duplicator, True
                hresult = failure.args[0] if failure.args else None
                if hresult in DXGI_PROTECTED_CONTENT_ERRORS:
                    # A bare E_ACCESSDENIED means one of two unrelated
                    # things, and blaming protected content for both sends
                    # people hunting for a player window that is not there.
                    # Ask the window station before deciding.
                    desktop_error = _desktop_refusal(hresult)
                    if desktop_error is not None:
                        raise desktop_error from failure
                    # Protected surfaces are a permanent refusal for this
                    # output, not something the legacy path can work around.
                    self.protected_content_detected = True
                    raise RapidShotProtectedContentError(
                        _protected_refusal(hresult), hresult=hresult) from failure
                # Say whether DPI awareness can be the reason, so a refusal is
                # not blamed on it when it is not.
                why = ""
                if during != _DPI_AWARENESS_PER_MONITOR:
                    why = (
                        f" The calling thread is {_dpi_awareness_name(during)} "
                        "and could not be made per-monitor DPI aware, which "
                        "DuplicateOutput1 requires."
                    )
                logger.warning(
                    "DuplicateOutput1 failed (HRESULT "
                    f"{_format_hresult(hresult)}); falling back to legacy "
                    f"DuplicateOutput, which offers no 10-bit or HDR formats.{why}"
                )

        duplicator = ctypes.POINTER(IDXGIOutputDuplication)()
        output.output.DuplicateOutput(device.device, ctypes.byref(duplicator))
        return duplicator, False

    def _map_com_error(self, ce: "comtypes.COMError", context: str) -> RapidShotError:
        """
        Translate a COMError into the matching RapidShot exception type.

        Centralised so every DXGI entry point classifies the same HRESULT the
        same way: recoverable (rebuild duplication), device (rebuild device),
        protected content, or configuration.
        """
        hresult = ce.args[0] if ce.args else None
        detail = f"{context}: {ce}"

        if hresult in DXGI_PROTECTED_CONTENT_ERRORS:
            desktop_error = _desktop_refusal(hresult, detail)
            if desktop_error is not None:
                return desktop_error
            self.protected_content_detected = True
            return RapidShotProtectedContentError(
                f"{detail} — {_protected_refusal(hresult)}",
                hresult=hresult,
            )
        if hresult in DXGI_DEVICE_ERRORS:
            return RapidShotDeviceError(detail, hresult=hresult)
        if hresult in DXGI_RECOVERABLE_ERRORS:
            return RapidShotReinitError(detail, hresult=hresult)
        if hresult in (DXGI_ERROR_INVALID_CALL, DXGI_ERROR_UNSUPPORTED):
            # Carry the HRESULT. Callers need it to tell "this adapter will not
            # duplicate this output, try another" (UNSUPPORTED) apart from a
            # desktop refusal, which is also a RapidShotConfigError but is not
            # adapter-specific and must not trigger a retry on other adapters.
            return RapidShotConfigError(detail, hresult=hresult)
        return RapidShotDXGIError(detail, hresult=hresult)

    def update_frame(self) -> bool:
        """
        Update the frame and cursor state.

        Sets ``self.updated`` to True if new frame content is available, False
        otherwise (timeout, or an acquire that carried only a cursor move).

        Returns:
            True if the duplication object is still healthy — including the
            timeout case, which is normal on a static desktop. Callers must read
            ``self.updated`` to know whether a frame is actually present; a
            False return means duplication is degraded and the frame path should
            be skipped.

        Raises:
            RapidShotReinitError: duplication must be rebuilt (access lost,
                session disconnected, display mode change).
            RapidShotDeviceError: the D3D device is gone and must be recreated.
            RapidShotProtectedContentError: protected content blocks capture.
            RapidShotDXGIError: any other unexpected DXGI failure.
        """
        # Whether the caller still held the previous frame: the one case in
        # which INVALID_CALL from AcquireNextFrame is the documented answer.
        frame_was_held = self._frame_acquired
        # Reset state for this update attempt
        self.updated = False
        self.last_error = ""
        self._frame_acquired = False

        info = DXGI_OUTDUPL_FRAME_INFO()
        res = ctypes.POINTER(IDXGIResource)()
        frame_acquired = False

        if self._lost is not None:
            error_class, hresult, message = self._lost
            self.last_error = message
            raise error_class(message, hresult=hresult)

        if self.duplicator is None:
            self.last_error = "update_frame called on a released duplicator"
            logger.debug(self.last_error)
            return False

        try:
            # Acquire the next frame with a short timeout. This method returns
            # its HRESULT rather than raising (see its declaration in
            # _libs/dxgi.py), so the ordinary "nothing new" costs no exception.
            acquired = self.duplicator.AcquireNextFrame(
                self.timeout_ms,
                ctypes.byref(info),
                ctypes.byref(res),
            )
            if acquired == DXGI_ERROR_WAIT_TIMEOUT:
                # Normal on a static desktop, not an error worth warning about.
                self._invalid_call_streak = 0
                self.last_error = WAIT_TIMEOUT_MESSAGE
                logger.debug("Frame acquisition timed out.")
                return True
            if acquired is not None and acquired < 0:
                # The COMError comtypes would have raised, classified below.
                raise comtypes.COMError(
                    acquired, ctypes.FormatError(acquired).strip(),
                    (None, None, None, 0, None))
            frame_acquired = True
            self._frame_acquired = True
            self._invalid_call_streak = 0
            logger.debug("Frame acquired successfully")

            # Protected (HDCP/DRM) content is blanked out by the compositor
            # rather than failing the acquire. Surface it once so callers can
            # tell "black frame" apart from "protected content was masked out".
            if info.ProtectedContentMaskedOut:
                if not self.protected_content_detected:
                    logger.warning(
                        "Protected (HDCP/DRM) content is on screen; the affected "
                        "region is blanked out by the OS in captured frames."
                    )
                self.protected_content_detected = True
            else:
                self.protected_content_detected = False

            # LARGE_INTEGER is declared as wintypes.LARGE_INTEGER, a c_longlong,
            # so ctypes hands these fields back as plain ints. The QuadPart
            # branches that used to sit here could not run.
            mouse_update_time = info.LastMouseUpdateTime
            
            # Update cursor information if available
            if mouse_update_time > 0:
                cursor_result = self.get_frame_pointer_shape(info)
                if isinstance(cursor_result, tuple) and len(cursor_result) == 3:
                    new_pointer_info, new_pointer_shape, error_msg = cursor_result
                    if new_pointer_shape is not False:
                        self.cursor.Shape = new_pointer_shape
                        self.cursor.PointerShapeInfo = new_pointer_info
                    elif error_msg:
                        logger.debug(f"Cursor shape not updated: {error_msg}")
                self.cursor.PointerPositionInfo = info.PointerPosition
                self.cursor_visible = info.PointerPosition.Visible
            
            last_present_time = info.LastPresentTime

            # No new frames
            if last_present_time == 0:
                logger.debug("No new frame content")
                self.updated = False
                return True

            self.last_present_time = last_present_time
            self.accumulated_frames = info.AccumulatedFrames
            # Counted here, before anything below can fail: once acquired, this
            # frame's dirty rects are consumed whether or not the texture is
            # usable, so a later frame's rects no longer chain to the one before.
            self.frame_serial += 1
            # Read while the frame is still acquired: the metadata belongs to
            # this frame and is gone after ReleaseFrame. Move rects first, the
            # order Microsoft's Desktop Duplication sample uses -- they occupy
            # the front of the same metadata buffer.
            self.move_rects = self.get_frame_move_rects(info)
            self.dirty_rects = self.get_frame_dirty_rects(info)
            self.rects_coalesced = bool(info.RectsCoalesced)

            # Process the frame
            try:
                # Drop the previous desktop image before taking a new reference.
                # DXGI refuses the next AcquireNextFrame with
                # DXGI_ERROR_INVALID_CALL while any reference to the prior
                # frame's surface is still outstanding, so a stale self.texture
                # stalls capture after the first couple of frames.
                self.texture = None
                self.texture = res.QueryInterface(ID3D11Texture2D)
                self.updated = True
                return True
            except comtypes.COMError as ce:
                error_msg = f"Failed to query texture interface: {ce}"
                logger.warning(error_msg)
                self.last_error = error_msg
                self.updated = False
                return True

        except comtypes.COMError as ce:
            hresult = ce.args[0] if ce.args else None
            self.last_error = (
                f"COMError in update_frame: {ce} "
                f"(HRESULT: {_format_hresult(hresult)})"
            )

            logger.warning(self.last_error)

            if hresult == DXGI_ERROR_INVALID_CALL and not frame_was_held:
                self._invalid_call_streak += 1
                if self._invalid_call_streak >= _INVALID_CALL_LIMIT:
                    message = (
                        f"AcquireNextFrame refused {self._invalid_call_streak} times in "
                        "a row with no frame held: the duplication is no longer "
                        f"usable, re-initialization needed: {ce}"
                    )
                    self._mark_lost(RapidShotReinitError, hresult, message)
                    raise RapidShotReinitError(message, hresult=hresult) from ce
            else:
                self._invalid_call_streak = 0

            if hresult in DXGI_RECOVERABLE_ERRORS:
                # Access lost / session disconnected / mode change in progress.
                # The duplication object is dead: drop it here so the caller
                # cannot keep issuing calls against a stale interface, and so a
                # rebuild starts from a clean slate.
                if hresult == DXGI_ERROR_SESSION_DISCONNECTED:
                    reason = "Session disconnected (RDP/fast user switch)"
                else:
                    reason = "Access lost"
                self._release_duplication()
                raise RapidShotReinitError(
                    f"{reason}, re-initialization needed: {ce}", hresult=hresult
                ) from ce

            if hresult in DXGI_DEVICE_ERRORS:
                self._release_duplication()
                raise RapidShotDeviceError(
                    f"Device error, re-initialization needed: {ce}", hresult=hresult
                ) from ce

            raise self._map_com_error(ce, "Unexpected DXGI error in update_frame") from ce

        except Exception as e:
            # Catch any other unexpected Python exceptions to ensure cleanup
            self.last_error = f"Python exception in update_frame: {e}"
            logger.error(self.last_error)
            self.updated = False # Ensure updated is False on other exceptions
            raise RapidShotError(f"Unhandled Python exception in update_frame: {e}") from e # Wrap in RapidShotError
        
        finally:
            # The intermediate IDXGIResource is a comtypes COM pointer, so its
            # reference is dropped automatically when `res` goes out of scope.
            # Calling Release() by hand here (as this used to) decremented the
            # count a second time and corrupted the desktop surface's refcount.
            res = None

    # Add this method to provide compatibility with capture.py
    def get_frame(self):
        """
        Get the current frame - wrapper for update_frame for API compatibility
        
        Returns:
            Frame information or None if no update
        """
        if self.update_frame():
            try:
                if not self.updated:
                    return None

                # Create a simple frame information object with expected attributes
                class FrameInfo:
                    def __init__(self, rect, width, height, cursor_visible=False):
                        self.rect = rect
                        self.width = width
                        self.height = height
                        self.cursor_visible = cursor_visible

                return FrameInfo(
                    rect=self.texture,  # Use texture directly as rect
                    width=self._output_width,
                    height=self._output_height,
                    cursor_visible=self.cursor_visible
                )
            finally:
                if self._frame_acquired:
                    self.release_frame()
        return None
        
    def get_output_dimensions(self):
        """
        Get the dimensions of the output device
        
        Returns:
            Tuple of (width, height)
        """
        return (self._output_width, self._output_height)
        
    def get_rotation_angle(self):
        """
        Get the rotation angle of the output device
        
        Returns:
            Rotation angle in degrees (0, 90, 180, or 270)
        """
        return self._rotation_angle

    def release_frame(self) -> None:
        """
        Release the current frame.
        """
        # Release frame warning fix applied
        if not self._frame_acquired:
            logger.debug("ReleaseFrame called with no active frame")
            return

        # The acquired texture is only valid between AcquireNextFrame and
        # ReleaseFrame. Drop our reference first so DXGI sees no outstanding
        # references to the desktop image; comtypes issues the COM Release.
        self.texture = None

        if self.duplicator is None:
            self._frame_acquired = False
            return

        try:
            self.duplicator.ReleaseFrame()
            logger.debug("Frame released")
        except comtypes.COMError as ce:
            hresult = ce.args[0] if ce.args else None
            # Don't log as warning for specific known error code
            if hresult == DXGI_ERROR_INVALID_CALL:
                logger.debug(f"Frame already released: {ce}")
            elif hresult in DXGI_RECOVERABLE_ERRORS or hresult in DXGI_DEVICE_ERRORS:
                # DXGI invalidated the duplication while the frame was out --
                # an HDR switch does this on NVIDIA, where it surfaces here
                # about as often as on the next acquire. Dropping the frame
                # and keeping the duplication left every later acquire
                # answering INVALID_CALL. Not raised: this runs as cleanup,
                # often in a finally. The next update_frame() raises it.
                device = hresult in DXGI_DEVICE_ERRORS
                message = (
                    f"{'Device error' if device else 'Access lost'} on ReleaseFrame, "
                    f"re-initialization needed: {ce}"
                )
                logger.warning(f"{message} (HRESULT: {_format_hresult(hresult)})")
                self._mark_lost(
                    RapidShotDeviceError if device else RapidShotReinitError,
                    hresult, message)
            else:
                logger.warning(
                    f"Failed to release frame: {ce} "
                    f"(HRESULT: {_format_hresult(hresult)})"
                )
                # Not raising custom error here as it's a cleanup step, but logging is important.
                # If specific HRESULTs here are critical, they could be mapped.
                self.last_error = f"Failed to release frame: {ce}" # Keep last_error for simple errors
        except Exception as e: # Catch non-COM errors during ReleaseFrame
            logger.warning(f"Unexpected Python error releasing frame: {e}")
            self.last_error = f"Unexpected Python error releasing frame: {e}"
        finally:
            # Always clear the flag: if ReleaseFrame failed we must not retry it
            # against the same frame, and holding the flag would make every
            # later acquire look like a leak.
            self._frame_acquired = False

    def _mark_lost(self, error_class: type, hresult: Optional[int], message: str) -> None:
        """Drop the duplication and have every later update_frame() raise."""
        self._release_duplication()
        self._lost = (error_class, hresult, message)
        self.last_error = message

    def _release_duplication(self) -> None:
        """
        Drop the duplication interface without touching device/output state.

        Used on access-lost style failures so no further calls are issued
        against an interface DXGI has already invalidated.
        """
        self.duplicator = None
        self._frame_acquired = False
        self.updated = False
        self.texture = None
        # Dropping the reference *is* the release: comtypes releases the COM
        # pointer when the Python object goes away. Calling Release() here as
        # well decremented the count twice for one reference -- the same fault
        # this file already fixed on the intermediate IDXGIResource in
        # update_frame(). See Device.release().


    def release(self) -> None:
        """
        Release all duplicator resources.
        """
        if self.duplicator is not None:
            # Drop any frame still held, otherwise DXGI can keep the desktop
            # surface pinned after the duplication object goes away.
            if self._frame_acquired:
                self.release_frame()
            # Dropping the reference is the release; comtypes issues the COM
            # Release when the Python object goes away, and doing it by hand
            # here as well decremented the count twice for one reference. See
            # Device.release(). There is nothing left to fail, so the error
            # handling that used to wrap this call has gone with it.
            self.duplicator = None
            self._frame_acquired = False
            logger.info("Duplicator resources released.")

    def get_frame_move_rects(self, frame_info):
        """
        Regions the compositor moved rather than redrew, in desktop coordinates.

        A scroll or a window drag can be satisfied by copying pixels that are
        already on screen. DXGI reports those as *move* rects and does not
        repeat them in the dirty rects, so anything that patches a frame by
        dirty rect alone leaves the moved region showing the previous contents.

        Must be called while the frame is acquired, and before
        :meth:`get_frame_dirty_rects` -- both read from one metadata buffer
        whose size ``TotalMetadataBufferSize`` bounds, and the move rects sit at
        the front of it.

        Returns:
            A list of ``(source_x, source_y, left, top, right, bottom)``: where
            the content came from, and the rectangle it now occupies. Empty
            means the frame carried no move metadata; None means it could not
            be read, so callers can tell the two apart.
        """
        if self.duplicator is None or not self._frame_acquired:
            return None

        capacity = getattr(frame_info, "TotalMetadataBufferSize", 0)
        if not capacity:
            return []

        rect_size = ctypes.sizeof(DXGI_OUTDUPL_MOVE_RECT)

        try:
            for _ in range(2):
                if capacity > MAX_METADATA_BUFFER_BYTES:
                    return self._refuse_metadata_size("move", capacity)
                count = max(1, capacity // rect_size)
                buffer = (DXGI_OUTDUPL_MOVE_RECT * count)()
                used = ctypes.c_uint(0)
                try:
                    self.duplicator.GetFrameMoveRects(
                        count * rect_size,
                        ctypes.cast(buffer, ctypes.POINTER(DXGI_OUTDUPL_MOVE_RECT)),
                        ctypes.byref(used),
                    )
                except comtypes.COMError as ce:
                    hresult = ce.args[0] if ce.args else None
                    if hresult == DXGI_ERROR_MORE_DATA:
                        capacity = used.value
                        if capacity == 0:
                            return None
                        continue
                    raise

                return [
                    (m.SourcePoint.x, m.SourcePoint.y,
                     m.DestinationRect.left, m.DestinationRect.top,
                     m.DestinationRect.right, m.DestinationRect.bottom)
                    for m in buffer[: used.value // rect_size]
                ]
            return None
        except comtypes.COMError as ce:
            hresult = ce.args[0] if ce.args else None
            self.last_error = (
                f"COMError in get_frame_move_rects: {ce} "
                f"(HRESULT: {_format_hresult(hresult)})"
            )
            logger.debug(self.last_error)
            if hresult in DXGI_RECOVERABLE_ERRORS or hresult in DXGI_DEVICE_ERRORS:
                raise
            return None

    def _refuse_metadata_size(self, kind: str, capacity: int) -> None:
        """Record a metadata size too large to be real; the rects are unknown."""
        self.last_error = (
            f"{kind} rect metadata of {capacity} bytes exceeds the "
            f"{MAX_METADATA_BUFFER_BYTES}-byte limit; treating it as unreadable"
        )
        logger.warning(self.last_error)
        return None

    def get_frame_dirty_rects(self, frame_info) -> Optional[List[Tuple[int, int, int, int]]]:
        """
        Regions the compositor redrew in this frame, in desktop coordinates.

        Must be called while the frame is acquired — between AcquireNextFrame
        and ReleaseFrame — because the metadata belongs to that frame.

        ``TotalMetadataBufferSize`` is an upper bound covering move rects *and*
        dirty rects together, so sizing the buffer from it is always safe; DXGI
        reports how much it actually used.

        Returns:
            A list of ``(left, top, right, bottom)`` tuples. Empty means the
            frame carried no dirty-rect metadata, which is not the same as
            "nothing changed": a mode change or a driver that coalesces
            aggressively can report none while the whole screen differs. None is
            returned when the metadata could not be read at all, so callers can
            tell "no rects" from "unknown".
        """
        if self.duplicator is None or not self._frame_acquired:
            return None

        capacity = getattr(frame_info, "TotalMetadataBufferSize", 0)
        if not capacity:
            return []

        rect_size = ctypes.sizeof(RECT)

        try:
            for _ in range(2):
                if capacity > MAX_METADATA_BUFFER_BYTES:
                    return self._refuse_metadata_size("dirty", capacity)
                count = max(1, capacity // rect_size)
                buffer = (RECT * count)()
                used = ctypes.c_uint(0)
                try:
                    self.duplicator.GetFrameDirtyRects(
                        count * rect_size,
                        ctypes.cast(buffer, ctypes.POINTER(RECT)),
                        ctypes.byref(used),
                    )
                except comtypes.COMError as ce:
                    hresult = ce.args[0] if ce.args else None
                    if hresult == DXGI_ERROR_MORE_DATA:
                        # DXGI wrote nothing and told us the size it needs.
                        # Retry once at that size rather than looping blindly.
                        capacity = used.value
                        if capacity == 0:
                            return None
                        continue
                    raise

                return [
                    (r.left, r.top, r.right, r.bottom)
                    for r in buffer[: used.value // rect_size]
                ]
            return None
        except comtypes.COMError as ce:
            hresult = ce.args[0] if ce.args else None
            self.last_error = (
                f"COMError in get_frame_dirty_rects: {ce} "
                f"(HRESULT: {_format_hresult(hresult)})"
            )
            logger.debug(self.last_error)
            if hresult in DXGI_RECOVERABLE_ERRORS or hresult in DXGI_DEVICE_ERRORS:
                # These mean the duplicator is dead; update_frame's handler owns
                # the recovery, so do not swallow them here.
                raise
            return None

    def get_frame_pointer_shape(self, frame_info) -> Union[Tuple[DXGI_OUTDUPL_POINTER_SHAPE_INFO, bytes, str], Tuple[bool, bool, str]]:
        """
        Get pointer shape information from the current frame.
        
        Args:
            frame_info: Frame information
            
        Returns:
            Tuple of (pointer shape info, pointer shape buffer, error_message) or (False, False, error_message) if error
        """
        # Skip if no pointer shape
        if frame_info.PointerShapeBufferSize == 0:
            return False, False, CURSOR_ERRORS["NO_SHAPE"]
        if frame_info.PointerShapeBufferSize > MAX_POINTER_SHAPE_BUFFER_BYTES:
            # Refused before allocating. The caller keeps the shape it holds.
            error_msg = (
                f"pointer shape of {frame_info.PointerShapeBufferSize} bytes exceeds the "
                f"{MAX_POINTER_SHAPE_BUFFER_BYTES}-byte limit"
            )
            logger.warning(error_msg)
            self.last_error = error_msg
            return False, False, error_msg
            
        # Allocate buffer for pointer shape
        pointer_shape_info = DXGI_OUTDUPL_POINTER_SHAPE_INFO()  
        buffer_size_required = ctypes.c_uint()
        
        try:
            # Allocate buffer
            pointer_shape_buffer = (ctypes.c_byte * frame_info.PointerShapeBufferSize)()
            
            # Get pointer shape
            hr = self.duplicator.GetFramePointerShape(
                frame_info.PointerShapeBufferSize, 
                ctypes.byref(pointer_shape_buffer), 
                ctypes.byref(buffer_size_required), 
                ctypes.byref(pointer_shape_info)
            ) 
            
            if hr >= 0:  # Success
                logger.debug(f"Cursor shape acquired: {pointer_shape_info.Width}x{pointer_shape_info.Height}, Type: {pointer_shape_info.Type}")
                return pointer_shape_info, pointer_shape_buffer, ""
            else:
                error_msg = f"GetFramePointerShape returned error code: {hr}"
                logger.warning(error_msg)
                self.last_error = error_msg
                return False, False, error_msg
                
        except comtypes.COMError as ce:
            hresult = ce.args[0] if ce.args else None
            self.last_error = (
                f"COMError in get_frame_pointer_shape: {ce} "
                f"(HRESULT: {_format_hresult(hresult)})"
            )
            logger.warning(self.last_error)

            if hresult == DXGI_ERROR_ACCESS_LOST:
                # This specific error should propagate as it requires re-initialization.
                # Caller (update_frame) will handle this by raising RapidShotReinitError.
                # For now, let this COMError propagate up to update_frame's handler.
                raise # Re-raise to be caught by update_frame's COMError handler
            elif hresult == DXGI_ERROR_NOT_FOUND:
                # This is a common case, not necessarily a critical error for the duplicator itself.
                return False, False, (
                    f"Cursor shape not found (HRESULT: {_format_hresult(hresult)})"
                )
            # Other errors are logged and returned as failure.
            return False, False, self.last_error
            
        except Exception as e:
            # Handle any other Python exceptions
            self.last_error = f"Python exception in get_frame_pointer_shape: {e}"
            logger.warning(self.last_error)
            return False, False, self.last_error # Return error message

    def get_last_error(self) -> str:
        """
        Get the last error message.
        
        Returns:
            Last error message
        """
        return self.last_error

    def __repr__(self) -> str:
        """
        String representation.
        
        Returns:
            String representation
        """
        cursor_status = "not available" if self.cursor.Shape is None else "available"
        return "<{} Initialized:{} Cursor:{}>".format(
            self.__class__.__name__,
            self.duplicator is not None,
            cursor_status
        )