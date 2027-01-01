"""RapidShot's errors.

Everything RapidShot raises by itself is a :class:`RapidshotError`, except ``ValueError`` and
``TypeError`` for a wrong argument, ``OSError`` for a file, and ``ImportError`` for a package
that is not installed. Four groups below it say what a program can do:

===========================  ==============================================================
:class:`TryAgainError`       The same call can succeed later.
:class:`SourceGoneError`     It is over for this camera or stream. Make a new one.
:class:`UnavailableError`    This PC cannot do it. Use another way.
:class:`MisuseError`         The program has to change: a wrong setting, or a wrong moment.
===========================  ==============================================================

An error in none of them is one nobody can tell that about, such as a failure in a driver.

Code written for 2.12 must go on working: an error that was a ``RuntimeError`` still is, and
none that was not has become one. ``tests/test_errors.py`` holds both lists.
"""


class RapidshotError(Exception):
    """Every error of RapidShot, except a wrong argument (``ValueError``, ``TypeError``), a file
    that cannot be used (``OSError``) and a missing package (``ImportError``)."""


class TryAgainError(RapidshotError):
    """The same call can succeed later. If something has to be released first, the message
    says so."""


class SourceGoneError(RapidshotError):
    """What was captured is gone, or the camera or stream on it has failed for good. Trying
    again does not help: make a new one."""


class UnavailableError(RapidshotError):
    """This PC cannot do it: its GPU, driver, displays, settings or installed packages. The
    same call fails again; another way may work."""


class MisuseError(RapidshotError):
    """The program has to change: settings that do not go together, or a call at the wrong
    moment, such as on a released camera."""


class RapidShotError(RapidshotError):
    """An error while capturing. To catch every error, use :class:`RapidshotError`."""

class RapidShotDXGIError(RapidShotError):
    """
    Wrapper for DXGI/COM errors.
    """
    def __init__(self, message, hresult=None):
        super().__init__(message)
        self.hresult = hresult
        self.message = message

    def __str__(self):
        if self.hresult is not None:
            try:
                # Unsigned: comtypes reports HRESULTs as signed ints, which
                # printed as -0x7785ffda instead of the 0x887a0026 people look up.
                hresult_str = f" (HRESULT: {self.hresult & 0xFFFFFFFF:#010x})"
            except (TypeError, ValueError):
                hresult_str = f" (HRESULT: {self.hresult})"
            return f"{self.message}{hresult_str}"
        return self.message

class RapidShotReinitError(RapidShotDXGIError, TryAgainError):
    """
    Indicates that re-initialization of capture resources is needed,
    typically due to DXGI_ERROR_ACCESS_LOST.
    """
    pass

class RapidShotDeviceError(RapidShotDXGIError, TryAgainError):
    """
    Indicates a critical device error (e.g., DEVICE_REMOVED, DEVICE_RESET)
    that requires re-initialization.
    """
    pass

class RapidShotProtectedContentError(RapidShotDXGIError, UnavailableError):
    """
    Indicates the desktop could not be duplicated because protected
    (HDCP/DRM) content is on screen.

    This is a refusal by the OS, not a transient fault: retrying with the same
    content on screen will fail identically, so callers should surface it to the
    user (or skip/blank the affected region) rather than entering a re-init loop.
    """
    pass

class RapidShotSourceClosedError(RapidShotError, SourceGoneError):
    """
    The captured source is gone for good -- a window that was closed.

    Like protected content, this is not something a rebuild can fix, so the
    camera stops instead of entering its re-init loop: there is nothing left
    to capture.
    """
    pass

class RapidShotConfigError(RapidShotError):
    """
    Capture cannot start like this. Why decides what to do, so the group is that of the
    error itself, one of the three below.
    """
    def __init__(self, message, hresult=None):
        super().__init__(message)
        self.hresult = hresult
        self.message = message

class RapidShotTimeoutError(RapidShotError, TryAgainError):
    """
    Indicates a timeout error, typically for frame acquisition.
    """
    pass


class CaptureRefusedError(RapidShotConfigError, UnavailableError):
    """Windows, the GPU or the installed extension does not allow this capture here."""


class DesktopAwayError(RapidShotConfigError, TryAgainError):
    """The display is asleep, the PC is locked or the window is minimised."""


class CaptureArgumentError(RapidShotConfigError, MisuseError):
    """There is no such way to capture."""


class CaptureInterruptedError(RapidShotError, TryAgainError):
    """The display is asleep, locked, unplugged or changing."""


class CaptureFailedError(RapidShotError, SourceGoneError):
    """The camera has given up."""


# What was raised as a plain built-in error before 2.13, and still is one.

class StreamEndedError(SourceGoneError, RuntimeError):
    """A stream or frame bus has stopped, because its camera has."""


class StateError(MisuseError, RuntimeError):
    """This object cannot do that now: it is released or closed, or something else is running."""


class NotSupportedError(MisuseError, NotImplementedError):
    """This camera cannot do that with its settings."""


class NotPossibleError(UnavailableError, RuntimeError):
    """Windows or a missing driver does not allow this here."""


class NativeExtensionError(UnavailableError, RuntimeError):
    """The package ``rapidshot-native`` is missing or too old."""


class OperationFailedError(RapidshotError, RuntimeError):
    """Windows, the GPU or its driver has failed or refused."""


class FrameTimeoutError(TryAgainError, TimeoutError):
    """No new image came in time. A still screen gives none."""


class WindowNotFoundError(TryAgainError, LookupError):
    """There is no such window now."""
