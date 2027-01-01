"""Whether RapidShot makes the whole program DPI aware, and what it reads when it does not.

The setting can be made once per process, so what it really does is checked in programs of
their own. What a display with scaling reports is checked only where there is one."""
import ctypes
import json
import logging
import subprocess
import sys

import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import MisuseError, UnavailableError  # noqa: E402
from rapidshot.core import output as output_module  # noqa: E402
from rapidshot.util import dpi  # noqa: E402

from test_support_modules import FakeDxgiOutput  # noqa: E402

REFUSED = -2147024891       # E_ACCESSDENIED


class Windows:
    """The process setting: it can be set once."""

    def __init__(self, awareness=0, chosen=False, answer=None):
        self.awareness, self.chosen, self.answer, self.calls = awareness, chosen, answer, 0

    def make(self):
        self.calls += 1
        if self.answer is not None or self.chosen:
            return REFUSED if self.answer is None else self.answer
        self.awareness, self.chosen = 2, True
        return 0


@pytest.fixture
def program(monkeypatch, caplog):
    def made(**state):
        windows = Windows(**state)
        for name, value in {"_settled": False, "_changed_by_us": False}.items():
            monkeypatch.setattr(dpi, name, value)
        monkeypatch.setattr(dpi, "_make_process_aware", windows.make)
        monkeypatch.setattr(dpi, "process_awareness", lambda: windows.awareness)
        return windows

    caplog.set_level(logging.DEBUG, logger=dpi.logger.name)
    return made


# --------------------------------------------------------------------------
# the decision
# --------------------------------------------------------------------------

def test_without_a_decision_the_program_is_changed_once_and_told(program, caplog):
    windows = program()
    for _ in range(3):
        output_module.Output(FakeDxgiOutput())
    assert (windows.calls, windows.awareness) == (1, 2)
    (record,) = [r for r in caplog.records if "whole program" in r.getMessage()]
    assert record.levelno == logging.INFO and "set_process_dpi_aware(False)" in record.getMessage()


@pytest.mark.parametrize("scaled, state, quiet, warned", [
    (True, {}, False, True),                        # 3.0 behaves differently here
    (False, {}, False, False),
    (True, {"chosen": True, "awareness": 1}, False, False),
    (True, {}, True, False)])
def test_it_warns_only_where_3_0_will_differ(program, monkeypatch, recwarn, scaled, state, quiet, warned):
    windows = program(**state)
    monkeypatch.setattr(dpi, "a_display_is_scaled", lambda: scaled)
    dpi.settle_process_awareness(quiet=quiet)
    output_module.Output(FakeDxgiOutput())
    assert windows.calls == 1
    assert [w.category for w in recwarn] == [FutureWarning] * warned
    if warned:
        assert "set_process_dpi_aware(True)" in str(recwarn[0].message) and recwarn[0].filename == __file__


@pytest.mark.parametrize("aware", [True, False])
def test_a_program_that_decided_is_not_warned(program, monkeypatch, recwarn, aware):
    program()
    monkeypatch.setattr(dpi, "a_display_is_scaled", lambda: True)
    rapidshot.set_process_dpi_aware(aware)
    output_module.Output(FakeDxgiOutput())
    assert not recwarn.list


@pytest.mark.parametrize("dots, scaled", [((96, 96), False), ((96, 144), True), ((120,), True), ((), False)])
def test_whether_a_display_is_scaled(monkeypatch, dots, scaled):
    def each(_dc, _clip, look, data):
        for monitor in range(1, len(dots) + 1):
            look(monitor, None, None, data)
        return 1

    def read(monitor, kind, x, y):
        x._obj.value = y._obj.value = dots[monitor - 1]
        return 0

    class Call:
        def __init__(self, function):
            self.function = function

        def __call__(self, *args):
            return self.function(*args)

    library = type("Library", (), {"GetDpiForMonitor": Call(read), "EnumDisplayMonitors": Call(each)})()
    monkeypatch.setattr(dpi.ctypes, "WinDLL", lambda name: library)
    assert dpi.a_display_is_scaled() is scaled


def test_a_program_can_keep_what_it_has(program, caplog):
    windows = program()
    rapidshot.set_process_dpi_aware(False)
    output_module.Output(FakeDxgiOutput())
    assert (windows.calls, windows.awareness) == (0, 0)
    assert not caplog.records
    rapidshot.set_process_dpi_aware(True)
    assert windows.awareness == 2, "it may change its mind in this direction"


def test_too_late_to_keep_it(program):
    windows = program()
    output_module.Output(FakeDxgiOutput())
    with pytest.raises(MisuseError, match="cannot undo"):
        rapidshot.set_process_dpi_aware(False)
    rapidshot.set_process_dpi_aware(True)
    assert windows.calls == 1, "it is already"


def test_a_program_that_was_aware_before_has_nothing_to_undo(program, caplog):
    program(awareness=2, chosen=True)
    output_module.Output(FakeDxgiOutput())
    rapidshot.set_process_dpi_aware(False)
    assert not caplog.records


@pytest.mark.parametrize("state, name", [(0, "DPI unaware"), (1, "system DPI aware"), (-1, "unknown DPI awareness")])
def test_a_program_that_chose_something_else(program, caplog, monkeypatch, state, name):
    program(awareness=state, chosen=True)
    with pytest.raises(UnavailableError, match=f"{name}.*0x80070005"):
        rapidshot.set_process_dpi_aware(True)
    output_module.Output(FakeDxgiOutput())
    (record,) = caplog.records
    assert name in record.getMessage() and record.levelno == logging.INFO, "RapidShot's own positions are right"

    program(awareness=state, chosen=True)
    monkeypatch.setattr(dpi, "_thread_dpi", lambda: None)       # before Windows 10 1607
    output_module.Output(FakeDxgiOutput())
    assert caplog.records[-1].levelno == logging.WARNING, "and here they may not be"


def test_another_answer_is_only_logged(program, caplog):
    program(answer=-2147467259)
    output_module.Output(FakeDxgiOutput())
    (record,) = caplog.records
    assert "0x80004005" in record.getMessage() and record.levelno == logging.DEBUG


def test_without_shcore(monkeypatch, caplog):
    def refuse(name):
        raise OSError(f"{name} is missing")

    monkeypatch.setattr(dpi.ctypes, "WinDLL", refuse, raising=False)
    with caplog.at_level(logging.DEBUG, logger=dpi.logger.name):
        assert dpi._make_process_aware() == -1
        assert dpi.process_awareness() == -1
    assert "Could not set" in caplog.text and "Could not read" in caplog.text


# --------------------------------------------------------------------------
# a display's position
# --------------------------------------------------------------------------

def test_a_display_is_read_by_an_aware_thread(program, monkeypatch):
    """DXGI and GetMonitorInfo answer as Windows does at 150 %."""
    api = dpi._thread_dpi()
    if api is None:
        pytest.skip("this Windows has no per-thread DPI awareness (before 10 1607)")
    program(chosen=True)
    seen = []

    class Scaled(FakeDxgiOutput):
        def GetDesc(self, desc):
            seen.append(dpi.thread_awareness())
            self.width, self.height = 1707, 1067
            result = super().GetDesc(desc)
            desc._obj.Monitor = 77
            return result

    def bounds(monitor):
        assert monitor == 77
        return (-2560, 0, 0, 1600) if dpi.thread_awareness() == 2 else (-1707, 0, 0, 1067)

    monkeypatch.setattr(dpi, "monitor_bounds", bounds)
    _, set_, _ = api
    before = set_(ctypes.c_void_p(-1))
    try:
        display = output_module.Output(Scaled())
        display.update_desc()
        assert dpi.thread_awareness() == 0, "the thread was not put back"
    finally:
        set_(ctypes.c_void_p(before))
    assert seen == [2, 2]
    assert display.resolution == (2560, 1600) and display.screen_origin() == (-2560, 0)
    monkeypatch.setattr(dpi, "monitor_bounds", lambda _: None)      # it has just been unplugged
    display.update_desc()
    assert display.resolution == (1707, 1067), "what DXGI says, when Windows says nothing"


def test_no_such_display():
    assert dpi.monitor_bounds(None) is None and dpi.monitor_bounds(0x7FFFFFF1) is None


# --------------------------------------------------------------------------
# real programs
# --------------------------------------------------------------------------

_PROGRAM = """
import ctypes, json, sys, time
import tkinter
user32, shcore = ctypes.WinDLL("user32"), ctypes.WinDLL("shcore")
user32.GetThreadDpiAwarenessContext.restype = user32.GetWindowDpiAwarenessContext.restype = ctypes.c_void_p
user32.GetWindowDpiAwarenessContext.argtypes = user32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
named = user32.GetAwarenessFromDpiAwarenessContext
case, backend = sys.argv[1:]
if case == "chose system":
    shcore.SetProcessDpiAwareness(1)
root = tkinter.Tk()
root.withdraw()
root.update()
window = int(root.wm_frame(), 16)

def state():
    process = ctypes.c_int(-1)
    shcore.GetProcessDpiAwareness(None, ctypes.byref(process))
    return [process.value, named(user32.GetWindowDpiAwarenessContext(window)),
            named(user32.GetThreadDpiAwarenessContext())]

out = {"start": state()}
import rapidshot
if case in ("leave", "make"):
    rapidshot.set_process_dpi_aware(case == "make")
    out["decided"] = state()

class Mode(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar * 32), ("versions", ctypes.c_ushort * 2), ("size", ctypes.c_ushort),
                ("extra", ctypes.c_ushort), ("fields", ctypes.c_ulong), ("position", ctypes.c_long * 2),
                ("a", ctypes.c_ulong * 2), ("b", ctypes.c_short * 5), ("form", ctypes.c_wchar * 32),
                ("log", ctypes.c_ushort), ("bits", ctypes.c_ulong), ("width", ctypes.c_ulong),
                ("height", ctypes.c_ulong), ("rest", ctypes.c_ulong * 10)]

out["displays"] = []
for display in [o for outputs in rapidshot.get_factory().outputs for o in outputs]:
    mode = Mode()
    mode.size = ctypes.sizeof(mode)
    assert user32.EnumDisplaySettingsW(ctypes.c_wchar_p(display.devicename), -1, ctypes.byref(mode))
    out["displays"].append([list(display.resolution), [mode.width, mode.height],
                            list(display.screen_origin()), list(mode.position)])
camera = rapidshot.create(source=rapidshot.Monitor(), backend=backend)
end = time.monotonic() + 5
image = None
while image is None and time.monotonic() < end:
    image = camera.grab()
image = getattr(image, "array", image)
out["image"] = [image.shape[1], image.shape[0]]
out["camera"] = [camera.width, camera.height]
camera.release()
out["end"] = state()
if case == "default":
    try:
        rapidshot.set_process_dpi_aware(False)
    except rapidshot.MisuseError:
        out["too late"] = True
print(json.dumps(out))
"""

live = pytest.mark.skipif(sys.platform != "win32", reason="captures the desktop; Windows-only")


@live
@pytest.mark.parametrize("case, backend", [("default", "dxgi"), ("leave", "dxgi"), ("leave", "wgc"),
                                           ("make", "dxgi"), ("chose system", "dxgi")])
def test_a_program_of_its_own(case, backend):
    try:
        rapidshot.create(source=rapidshot.Monitor(), backend=backend).release()
    except rapidshot.RapidshotError as error:
        pytest.skip(f"no capture here: {error}")
    done = subprocess.run([sys.executable, "-c", _PROGRAM, case, backend], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.splitlines()[-1])
    if out["start"][0] == 2:
        pytest.skip("this Python is DPI aware from its start")
    changed = [2, 2, 2]
    assert out["end"] == (changed if case in ("default", "make") else out["start"])
    if case == "make":
        assert out["decided"] == changed, "at once"
    assert ("too late" in out) is (case == "default")
    assert out["image"] == out["camera"] and out["image"] in [display[0] for display in out["displays"]]
    for size, real_size, position, real_position in out["displays"]:
        assert size == real_size and position == real_position, "real pixels, whatever the program is"
