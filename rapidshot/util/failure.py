"""What a call says that has no image to give, when there will never be one again.

Until 3.0 such a call returns None, the same as "nothing is new", and warns once.
``create(raise_on_failure=True)`` has it raise already, as 3.0 will.
"""
import sys
import threading
import warnings
from contextlib import contextmanager
from typing import Iterator, Optional, Type

__all__ = ["FailureReport", "reported_here", "warn_caller"]

_this_thread = threading.local()


@contextmanager
def reported_here() -> Iterator[None]:
    """For a loop of our own, which looks for a failure itself: calls return None without a word."""
    _this_thread.quiet = True
    try:
        yield
    finally:
        _this_thread.quiet = False


def warn_caller(message: str, category: Type[Warning]) -> None:
    """Warn about the line outside this package that led here."""
    package, level, frame = __name__.partition(".")[0], 1, sys._getframe()
    while frame.f_back is not None and frame.f_globals.get("__name__", "").partition(".")[0] == package:
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


class FailureReport:
    """One for each camera, which its stream shares. With ``raises`` None it says nothing."""

    def __init__(self, raises: Optional[bool]):
        self.raises = raises
        self._warned = False

    def __call__(self, call: str, error: Exception, instead: str = "returned None, as if nothing were new") -> None:
        if getattr(_this_thread, "quiet", False):
            return
        if self.raises:
            raise error
        if self.raises is None or self._warned:
            return
        self._warned = True
        warn_caller(f"{error}. {call} {instead}. RapidShot 3.0 raises {type(error).__name__} here; "
                    "create(raise_on_failure=True) does so now.", FutureWarning)
