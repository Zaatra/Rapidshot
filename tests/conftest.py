"""Shared fixtures.

The only thing here is a single Tk root for the whole session. Two test files
need real on-screen windows — `test_protected_content.py` and
`test_exclusive_fullscreen.py` — and Tkinter does not tolerate a second
``Tk()`` after the first has been destroyed: the later call raises ``TclError``
and the test skips itself with "no desktop session", which is both wrong and
quiet. Run either file alone and it passes; run the suite and the second one
vanishes.

A skip that only appears in a full run is worse than a failure, so the root is
created once, kept withdrawn, and handed out for ``Toplevel`` windows.

``motion`` runs ``benchmarks/motion_source.py`` for tests that need a stream of
*changed* frames. Module-scoped on purpose: its window is topmost over part of
the primary display, and leaving it up for the whole session would change what
every later live test captures.
"""
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from _github_failures import pytest_terminal_summary  # noqa: F401

try:
    import tkinter as tk
except ImportError:  # pragma: no cover - tkinter is optional
    tk = None


def first_image(camera, seconds=5):
    """Of a new camera. Windows delivers it at once, whether or not anything changes."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        image = camera.grab()
        if image is not None:
            return image
    raise AssertionError(f"no image in {seconds} s: {camera.last_capture_error}")


@pytest.fixture(scope="session")
def tk_root():
    """One hidden Tk root for the session; tests make Toplevels from it."""
    if tk is None:
        pytest.skip("tkinter not available")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no desktop session")
    root.withdraw()
    try:
        yield root
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("old_form"):
            item.add_marker(pytest.mark.filterwarnings(r"ignore:(?s).*RapidShot 3\.0"))


@pytest.fixture(scope="session", autouse=True)
def decided_dpi():
    """What RapidShot 2.x does to a program anyway; on a scaled display it would warn."""
    if sys.platform == "win32":
        from rapidshot.util.dpi import settle_process_awareness
        settle_process_awareness(quiet=True)


@pytest.fixture(autouse=True)
def rapidshot_log_level():
    """The benchmarks' ``main()`` turns RapidShot's warnings off, for every test after it too."""
    logger = logging.getLogger("rapidshot")
    level = logger.level
    yield
    logger.setLevel(level)


@pytest.fixture(autouse=True)
def isolated_result_history(tmp_path_factory, monkeypatch):
    """No test may write to the real benchmark history.

    The runners default to ``build/performance-history``, and a test that calls
    one of their ``main()`` functions would otherwise leave run directories in
    the working tree -- indistinguishable, later, from runs that measured
    something. Autouse rather than opt-in: the failure mode is silent, and a
    test author has no reason to think about it.
    """
    # Inserted once, not once per test. This fixture is autouse, so appending
    # unconditionally added a duplicate entry for every test in the suite --
    # about 1900 of them by the end, each one lengthening every import lookup
    # that follows.
    benchmarks = str(Path(__file__).resolve().parent.parent / "benchmarks")
    if benchmarks not in sys.path:
        sys.path.insert(0, benchmarks)
    try:
        import result_store
    except ImportError:  # pragma: no cover - benchmarks deps absent
        return
    monkeypatch.setattr(result_store, "DEFAULT_ROOT",
                        tmp_path_factory.mktemp("history"))


@pytest.fixture(autouse=True)
def no_machine_cpu_exclusion(monkeypatch):
    """Tests see the CPU policy as it is on a machine without an exclusion.

    RAPIDSHOT_BENCH_EXCLUDE_CPUS is per-machine configuration; left in place it
    would make every pinning test's expected mask depend on which machine ran
    the suite. Tests of the exclusion set it themselves.
    """
    monkeypatch.delenv("RAPIDSHOT_BENCH_EXCLUDE_CPUS", raising=False)


#: Asks, in a child process, whether this machine will duplicate its primary
#: display. A child so the probe leaves nothing behind in the suite's process:
#: no cached camera in the factory, no change to DPI awareness.
_DUPLICATION_PROBE = r"""
import json, logging, sys
sys.path.insert(0, %(root)r)
logging.disable(logging.CRITICAL)
import rapidshot
try:
    rapidshot.create(backend="dxgi").release()
    print(json.dumps({"refused": None}))
except BaseException as error:
    seen, refused = error, False
    while seen is not None:
        refused = refused or bool(getattr(seen, "duplication_refused", False))
        seen = seen.__cause__ or seen.__context__
    print(json.dumps({"refused": str(error).splitlines()[0] if refused else None}))
"""


@pytest.fixture(scope="session")
def desktop_duplication():
    """Skips a test that needs Desktop Duplication on a machine that refuses it.

    ``create()`` falls back to Windows.Graphics.Capture when every adapter
    refuses to duplicate, so on such a machine a test that means to drive
    Desktop Duplication drives WGC instead and fails for a reason that has
    nothing to do with what it tests. A muxless hybrid laptop with Python on
    its discrete GPU is one (measured on a ThinkPad E580: every output, every
    device, ``DXGI_ERROR_UNSUPPORTED``). Only a refusal skips; any other
    failure is left to the test, which reports it as it always did.
    """
    if sys.platform != "win32":
        pytest.skip("Desktop Duplication is Windows only")
    root = str(Path(__file__).resolve().parent.parent)
    proc = subprocess.run([sys.executable, "-c", _DUPLICATION_PROBE % {"root": root}],
                          capture_output=True, text=True, timeout=120)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("{")), None)
    refused = json.loads(line)["refused"] if line else None
    if refused:
        pytest.skip(f"this machine refuses Desktop Duplication: {refused}")


MOTION_SOURCE = Path(__file__).resolve().parent.parent / "benchmarks" / "motion_source.py"
#: A rectangle inside the motion window (900x700 at +200+120 on the primary
#: display), as (left, top, right, bottom).
MOTION_INSIDE = (240, 160, 1080, 780)

#: The motion window is 900x700 at +200+120, so a display smaller than this
#: cannot host it and Tk clips the window to fit. Everything derived from
#: MOTION_INSIDE then addresses pixels outside the frame, and the converter
#: refuses the crop -- correctly, and with an error that describes the symptom
#: rather than the cause. A CI runner's virtual display is 1024x768, which is
#: how this was found.
MOTION_MIN_DISPLAY = (200 + 900, 120 + 700)


def _primary_display_size():
    """Physical pixels of the primary display, or None if it cannot be asked."""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()      # report pixels, not scaled units
        except Exception:                     # noqa: BLE001 - already aware
            pass
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:                         # noqa: BLE001 - not Windows
        return None


@pytest.fixture(scope="module")
def motion():
    """An animating window, or a skip when there is no desktop to draw on."""
    size = _primary_display_size()
    if size is not None and (size[0] < MOTION_MIN_DISPLAY[0]
                             or size[1] < MOTION_MIN_DISPLAY[1]):
        pytest.skip(
            f"primary display is {size[0]}x{size[1]}; the motion window needs "
            f"at least {MOTION_MIN_DISPLAY[0]}x{MOTION_MIN_DISPLAY[1]} or it is "
            "clipped and MOTION_INSIDE falls outside the frame")
    # --window explicitly: the source covers the whole screen by default now,
    # which is right for a benchmark and wrong for a test suite that would
    # then run behind a topmost full-screen window. MOTION_INSIDE below is
    # defined against this rectangle.
    proc = subprocess.Popen(
        [sys.executable, str(MOTION_SOURCE), "--parent-controlled",
         "--window", "900x700+200+120"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    deadline = time.monotonic() + 15
    ready = False
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        try:
            event = json.loads(line).get("event")
        except ValueError:
            continue
        if event in ("ready", "error"):
            ready = event == "ready"
            break
    if not ready:
        proc.kill()
        pytest.skip("motion source did not start (no desktop session?)")
    # It keeps reporting its rate; an undrained pipe fills and blocks it, and a
    # blocked source can neither animate nor notice the stop signal.
    threading.Thread(target=proc.stdout.read, daemon=True).start()
    try:
        yield MOTION_INSIDE
    finally:
        try:
            proc.stdin.close()          # closing the pipe is its stop signal
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
