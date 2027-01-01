"""How much of Windows' display scaling this program sees, and who decides that.

To a program that is not per-monitor DPI aware, Windows reports a scaled display as
smaller than it is, and enlarges the program's windows. Desktop Duplication still
delivers every pixel, so RapidShot needs the real positions.

Two ways lead there. RapidShot makes only its own thread aware, for as long as one call
to Windows takes (:class:`PerMonitorDpiForThisThread`); nobody else notices. Since
before 2.13 it also makes the whole program aware when it first looks at the displays,
which changes what the program reads and how its windows look, even those already open.
:func:`set_process_dpi_aware` makes that the program's decision.
"""
import ctypes
import logging
import threading
from ctypes import wintypes
from typing import Optional, Tuple

from rapidshot.util.errors import NotPossibleError, StateError
from rapidshot.util.failure import warn_caller

logger = logging.getLogger(__name__)

PER_MONITOR = 2
_NAMES = {0: "DPI unaware", 1: "system DPI aware", 2: "per-monitor DPI aware"}
# The documented pseudo-handles. V2 needs Windows 10 1703.
_CONTEXT_V1, _CONTEXT_V2 = -3, -4
_E_ACCESSDENIED = -2147024891

_lock = threading.Lock()
_thread_api = None
_settled = False            # The program has been changed, or is not going to be
_changed_by_us = False


def awareness_name(awareness: int) -> str:
    return _NAMES.get(awareness, "of unknown DPI awareness")


# --------------------------------------------------------------------------
# One thread, for one call
# --------------------------------------------------------------------------

def _thread_dpi():
    """user32's thread DPI calls on a private handle, or None where Windows
    predates them (10 1607)."""
    global _thread_api
    if _thread_api is None:
        try:
            user32 = ctypes.WinDLL("user32")  # private handle; see util/io.py
            get = user32.GetThreadDpiAwarenessContext
            set_ = user32.SetThreadDpiAwarenessContext
            awareness = user32.GetAwarenessFromDpiAwarenessContext
        except (OSError, AttributeError):
            _thread_api = False
            return None
        get.restype, get.argtypes = ctypes.c_void_p, []
        set_.restype, set_.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        awareness.restype, awareness.argtypes = ctypes.c_int, [ctypes.c_void_p]
        _thread_api = (get, set_, awareness)
    return _thread_api or None


def thread_awareness() -> int:
    """0 unaware, 1 system, 2 per-monitor; -1 when it cannot be read."""
    api = _thread_dpi()
    if api is None:
        return -1
    get, _, awareness = api
    return awareness(get())


class PerMonitorDpiForThisThread:
    """The calling thread made per-monitor DPI aware inside the ``with``, then
    put back."""

    def __enter__(self):
        self.before = thread_awareness()
        self.previous = None
        api = _thread_dpi()
        if api is None or self.before == PER_MONITOR:
            return self
        _, set_, _ = api
        for context in (_CONTEXT_V2, _CONTEXT_V1):
            previous = set_(ctypes.c_void_p(context))
            if previous:
                self.previous = previous
                break
        return self

    def __exit__(self, *exc):
        if self.previous is not None:
            _thread_dpi()[1](ctypes.c_void_p(self.previous))
        return False


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]


def monitor_bounds(hmonitor) -> Optional[Tuple[int, int, int, int]]:
    """Left, top, right and bottom of a display in the units of the calling thread, or
    ``None`` if it is gone."""
    if not hmonitor:
        return None
    try:
        get = ctypes.WinDLL("user32").GetMonitorInfoW
    except (OSError, AttributeError):  # pragma: no cover - not Windows
        return None
    get.argtypes, get.restype = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)], wintypes.BOOL
    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
    if not get(hmonitor, ctypes.byref(info)):
        return None
    bounds = info.rcMonitor
    return bounds.left, bounds.top, bounds.right, bounds.bottom


# --------------------------------------------------------------------------
# The whole program
# --------------------------------------------------------------------------

def process_awareness() -> int:
    """0 unaware, 1 system, 2 per-monitor; -1 when it cannot be read."""
    current = ctypes.c_int(-1)
    try:
        get = ctypes.WinDLL("shcore").GetProcessDpiAwareness
        get.argtypes, get.restype = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)], ctypes.c_long
        get(None, ctypes.byref(current))
    except (OSError, AttributeError) as error:
        logger.debug(f"Could not read the program's DPI awareness: {error}")
    return current.value


def _make_process_aware() -> int:
    """The HRESULT. Windows allows this once per process."""
    try:
        make = ctypes.WinDLL("shcore").SetProcessDpiAwareness
    except (OSError, AttributeError) as error:
        logger.debug(f"Could not set the program's DPI awareness: {error}")
        return -1
    make.argtypes, make.restype = [ctypes.c_int], ctypes.c_long
    return make(PER_MONITOR)


def set_process_dpi_aware(aware: bool) -> None:
    """Decide whether RapidShot makes your whole program per-monitor DPI aware.

    Without this call, RapidShot does so when it first looks at the displays, as in
    ``create()`` and ``output_info()``. On a display with scaling that changes what your
    program gets from Windows, from then on: real pixels for positions and sizes, and
    windows that Windows no longer enlarges, including those already open.

    Call it before anything else of RapidShot, and before you open a window.

    Args:
        aware: ``False`` leaves your program as it is. RapidShot's positions, sizes and
            regions are still in real pixels; those your program asks Windows for are
            not, if it is not DPI aware. ``True`` makes your program aware now.

    Raises:
        StateError: ``False``, but RapidShot has already made the program aware. Windows
            cannot undo that.
        NotPossibleError: ``True``, but the program has already chosen something else.
    """
    global _settled, _changed_by_us
    with _lock:
        if not aware:
            if _changed_by_us:
                raise StateError(
                    "RapidShot has already made this program per-monitor DPI aware, which Windows cannot undo. "
                    "Call set_process_dpi_aware(False) before create(), output_info() and the like.")
            _settled = True
            return
        if process_awareness() != PER_MONITOR:
            hresult = _make_process_aware()
            if hresult != 0:
                raise NotPossibleError(
                    f"This program is already {awareness_name(process_awareness())}, by its manifest or an earlier "
                    f"call, and Windows allows that to be set only once (0x{hresult & 0xFFFFFFFF:08X}).")
            _changed_by_us = True
        _settled = True


def a_display_is_scaled() -> bool:
    """Only a per-monitor DPI aware program gets the truth."""
    dots = []
    try:
        get = ctypes.WinDLL("shcore").GetDpiForMonitor
        enumerate_ = ctypes.WinDLL("user32").EnumDisplayMonitors
    except (OSError, AttributeError):  # pragma: no cover - not Windows
        return False
    get.argtypes, get.restype = [wintypes.HMONITOR, ctypes.c_int] + [ctypes.POINTER(wintypes.UINT)] * 2, ctypes.c_long
    visit = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    @visit
    def look(monitor, *_):
        x, y = wintypes.UINT(96), wintypes.UINT(96)
        get(monitor, 0, ctypes.byref(x), ctypes.byref(y))
        dots.append(x.value)
        return True

    enumerate_.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), visit, wintypes.LPARAM]
    enumerate_(None, None, look, 0)
    return any(value != 96 for value in dots)


def settle_process_awareness(quiet: bool = False) -> None:
    """What 2.x does to a program that has not decided, once, and says so."""
    if _settle() and not quiet and a_display_is_scaled():
        warn_caller(
            "RapidShot has made this whole program DPI aware, so on a scaled display its windows and the positions "
            "it reads are in real pixels. RapidShot 3.0 no longer does. To keep it, call "
            "rapidshot.set_process_dpi_aware(True) first; for what 3.0 does, call it with False.", FutureWarning)


def _settle() -> bool:
    """Whether this call changed the program."""
    global _settled, _changed_by_us
    with _lock:
        if _settled:
            return False
        _settled = True
        hresult = _make_process_aware()
        if hresult == 0:
            _changed_by_us = True
            logger.info(
                "RapidShot made this whole program per-monitor DPI aware. On displays with scaling, positions and "
                "windows of the program change with that. rapidshot.set_process_dpi_aware(False), called first, "
                "leaves it alone.")
            return True
        if hresult != _E_ACCESSDENIED:
            logger.debug(f"SetProcessDpiAwareness returned 0x{hresult & 0xFFFFFFFF:08X}.")
            return False
        # Set before, by a manifest or the program itself.
        current = process_awareness()
        if current == PER_MONITOR:
            return False
        if _thread_dpi() is None:
            logger.warning(
                f"This program is {awareness_name(current)}, which cannot be changed any more. On a display with "
                "scaling, RapidShot's positions may not match the captured image.")
        else:
            logger.info(
                f"This program is {awareness_name(current)}. On displays with scaling, positions it gets from "
                "Windows are not in real pixels; RapidShot's are.")
        return False
