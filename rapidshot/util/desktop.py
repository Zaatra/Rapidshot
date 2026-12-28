"""Which desktop is this thread on, and is it the one receiving input?

``DuplicateOutput`` refuses with a bare ``E_ACCESSDENIED`` for two unrelated
reasons: protected (HDCP/DRM) content, and the calling thread not being on the
input desktop. RapidShot used to report both as protected content, so a locked
workstation, an open UAC prompt, or a Session-0 service all told the user to
"close or move the protected player window" -- a window that does not exist.

Measured 2026-08-06: a thread moved to a fresh desktop with ``CreateDesktop``
gets exactly ``0x80070005`` from ``DuplicateOutput``, indistinguishable from the
protected-content refusal by HRESULT alone. It has to be told apart by asking
the window station directly, which is what this module does.

The window station does not know everything. Measured 2026-12-28 by locking a
Windows 11 26300 PC: the lock screen is drawn on ``Default``, this thread's own
desktop, and can be captured. About 26 s later the locked display went to sleep
and ``DuplicateOutput`` was refused with ``E_ACCESSDENIED``, still with
``Default`` as the input desktop. Only the sign-in box moved it. So when the
desktops match, Windows is also asked whether the session is locked and whether
the display is off. The refusal began 4 s before Windows reported the display
off; the lock covers that gap, and an unlocked PC has nothing that does.

Only the *generic* ``E_ACCESSDENIED`` is ambiguous. ``DXGI_ERROR_ACCESS_DENIED``
and ``DXGI_ERROR_CANNOT_PROTECT_CONTENT`` are specific to protected content and
need none of this.
"""
from __future__ import annotations

import ctypes
import threading
import uuid
from ctypes import wintypes
from typing import Optional

__all__ = ["DesktopState", "describe_desktop_access"]

_UOI_NAME = 2
_GENERIC_READ = 0x80000000

try:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.GetThreadDesktop.restype = ctypes.c_void_p
    _user32.GetThreadDesktop.argtypes = [ctypes.c_ulong]
    _user32.OpenInputDesktop.restype = ctypes.c_void_p
    _user32.OpenInputDesktop.argtypes = [ctypes.c_ulong, ctypes.c_int,
                                         ctypes.c_ulong]
    _user32.CloseDesktop.argtypes = [ctypes.c_void_p]
    _user32.GetUserObjectInformationW.restype = ctypes.c_int
    _user32.GetUserObjectInformationW.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetCurrentThreadId.restype = ctypes.c_ulong
except (OSError, AttributeError):  # pragma: no cover - non-Windows import
    _user32 = None
    _kernel32 = None


_WTS_CURRENT_SESSION = 0xFFFFFFFF
_WTS_SESSION_INFO_EX = 25
_WTS_SESSIONSTATE_LOCK = 0
#: WTSINFOEXW: DWORD Level, then an 8-aligned union whose first members are
#: SessionId, SessionState and SessionFlags, four bytes each.
_SESSION_FLAGS_OFFSET = 16

_GUID_CONSOLE_DISPLAY_STATE = uuid.UUID("6fe69556-704a-47a0-8f24-c28d936fda47")
_DEVICE_NOTIFY_CALLBACK = 2
#: POWERBROADCAST_SETTING: a 16-byte GUID and a DWORD length before the data.
_POWER_SETTING_DATA_OFFSET = 20
_DISPLAY_OFF = 0


def _session_locked() -> Optional[bool]:
    """Whether this process's session is locked, or None when Windows does not say."""
    try:
        wtsapi32 = ctypes.WinDLL("wtsapi32")  # private handle; see util/io.py
        query, free = wtsapi32.WTSQuerySessionInformationW, wtsapi32.WTSFreeMemory
        query.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_int,
                          ctypes.POINTER(ctypes.c_void_p),
                          ctypes.POINTER(wintypes.DWORD)]
        query.restype = wintypes.BOOL
        free.argtypes, free.restype = [ctypes.c_void_p], None
        info, size = ctypes.c_void_p(), wintypes.DWORD()
        if not query(None, _WTS_CURRENT_SESSION, _WTS_SESSION_INFO_EX,
                     ctypes.byref(info), ctypes.byref(size)):
            return None
        try:
            if size.value < _SESSION_FLAGS_OFFSET + 4:
                return None
            flags = wintypes.DWORD.from_address(info.value + _SESSION_FLAGS_OFFSET).value
        finally:
            free(info)
    except Exception:
        return None
    # 1 is unlocked; anything else is WTS_SESSIONSTATE_UNKNOWN.
    return {_WTS_SESSIONSTATE_LOCK: True, 1: False}.get(flags)


class _DisplayState:
    """Asks Windows for the console display state.

    There is no call that returns it. Subscribing does: the current value is
    delivered at once, on another thread (0.3 ms at most, measured).
    """

    _instance = None
    _guard = threading.Lock()

    def __init__(self):
        prototype = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p,
                                       wintypes.ULONG, ctypes.c_void_p)

        class Subscription(ctypes.Structure):
            _fields_ = [("callback", prototype), ("context", ctypes.c_void_p)]

        self._powrprof = ctypes.WinDLL("powrprof")
        self._powrprof.PowerSettingRegisterNotification.argtypes = [
            ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p)]
        self._powrprof.PowerSettingUnregisterNotification.argtypes = [ctypes.c_void_p]
        self._arrived = threading.Event()
        self._value = None
        # This object is kept for the life of the process, so Windows can never
        # call back into a callback that Python has freed.
        self._subscription = Subscription(prototype(self._receive), None)
        self._setting = (ctypes.c_ubyte * 16).from_buffer_copy(
            _GUID_CONSOLE_DISPLAY_STATE.bytes_le)

    def _receive(self, context, kind, setting):
        if setting:
            self._value = wintypes.DWORD.from_address(
                setting + _POWER_SETTING_DATA_OFFSET).value
            self._arrived.set()
        return 0

    def read(self) -> Optional[int]:
        self._arrived.clear()
        handle = ctypes.c_void_p()
        if self._powrprof.PowerSettingRegisterNotification(
                self._setting, _DEVICE_NOTIFY_CALLBACK,
                ctypes.byref(self._subscription), ctypes.byref(handle)):
            return None
        try:
            return self._value if self._arrived.wait(0.25) else None
        finally:
            self._powrprof.PowerSettingUnregisterNotification(handle)


def _display_off() -> Optional[bool]:
    """Whether the display is asleep, or None when Windows does not say."""
    try:
        with _DisplayState._guard:
            if _DisplayState._instance is None:
                _DisplayState._instance = _DisplayState()
            state = _DisplayState._instance.read()
    except Exception:
        return None
    return None if state is None else state == _DISPLAY_OFF


def _session_blocked_reason() -> Optional[str]:
    """Why capture is refused on what is, by name, the right desktop."""
    if _session_locked():
        return ("the workstation is locked, and Windows refuses Desktop "
                "Duplication once the locked display goes to sleep. Unlock it "
                "and retry.")
    if _display_off():
        return ("the display is asleep, and Windows refuses Desktop Duplication "
                "until it wakes. Keep the display awake for unattended capture.")
    return None


class DesktopState:
    """What the desktop situation is, and whether it explains a refusal.

    Attributes:
        thread_desktop: Name of the desktop this thread is attached to, or None.
        input_desktop: Name of the desktop currently receiving input, or None
            when it could not be opened -- which is itself meaningful, since
            the secure desktop refuses to be opened at all.
        is_input_desktop: True only when the two are known and equal.
        blocked_reason: A one-line explanation when capture cannot work from
            here, otherwise None.
    """

    __slots__ = ("thread_desktop", "input_desktop", "is_input_desktop",
                 "blocked_reason")

    def __init__(self, thread_desktop, input_desktop, is_input_desktop,
                 blocked_reason):
        self.thread_desktop = thread_desktop
        self.input_desktop = input_desktop
        self.is_input_desktop = is_input_desktop
        self.blocked_reason = blocked_reason

    def __repr__(self) -> str:
        return (f"<DesktopState thread={self.thread_desktop!r} "
                f"input={self.input_desktop!r} "
                f"is_input={self.is_input_desktop}>")


def _desktop_name(handle) -> Optional[str]:
    if not handle:
        return None
    needed = ctypes.c_ulong(0)
    _user32.GetUserObjectInformationW(handle, _UOI_NAME, None, 0,
                                      ctypes.byref(needed))
    if not needed.value:
        return None
    buf = ctypes.create_unicode_buffer(needed.value // 2 + 1)
    if not _user32.GetUserObjectInformationW(handle, _UOI_NAME, buf,
                                             needed.value,
                                             ctypes.byref(needed)):
        return None
    return buf.value


def describe_desktop_access() -> DesktopState:
    """Report whether this thread can see the desktop it is trying to capture.

    Never raises: this runs while building an error message, and a diagnostic
    that can itself fail would replace a misleading message with no message.
    """
    if _user32 is None or _kernel32 is None:  # pragma: no cover - non-Windows
        return DesktopState(None, None, None, None)

    thread_handle = None
    input_handle = None
    try:
        thread_handle = _user32.GetThreadDesktop(
            _kernel32.GetCurrentThreadId())
        thread_name = _desktop_name(thread_handle)

        # OpenInputDesktop fails outright when the input desktop is the secure
        # one (lock screen, UAC prompt, Ctrl+Alt+Del), which is exactly the
        # case worth naming.
        input_handle = _user32.OpenInputDesktop(0, False, _GENERIC_READ)
        input_name = _desktop_name(input_handle) if input_handle else None

        if not input_handle:
            return DesktopState(
                thread_name, None, False,
                "the input desktop cannot be opened, which means the secure "
                "desktop is active — the workstation is locked, a UAC prompt "
                "is open, or Ctrl+Alt+Del is showing. Desktop Duplication "
                "cannot capture the secure desktop.")

        if thread_name and input_name and thread_name != input_name:
            return DesktopState(
                thread_name, input_name, False,
                f"this thread is attached to desktop {thread_name!r} but "
                f"{input_name!r} is receiving input. Desktop Duplication only "
                f"works on the input desktop — a Session 0 service or a "
                f"thread moved with SetThreadDesktop cannot capture the user's "
                f"screen directly.")

        # Only a confirmed match. If either name could not be read the
        # situation is unknown, and reporting unknown as "yes, this is the
        # input desktop" is the failure mode this whole module exists to
        # avoid -- a diagnostic that guesses is worse than one that abstains.
        is_input = (thread_name == input_name
                    if thread_name is not None and input_name is not None
                    else None)
        return DesktopState(thread_name, input_name, is_input,
                            _session_blocked_reason())
    except Exception:  # pragma: no cover - diagnostic must never raise
        return DesktopState(None, None, None, None)
    finally:
        if input_handle:
            try:
                _user32.CloseDesktop(ctypes.c_void_p(input_handle))
            except Exception:
                pass
