"""Boxes mapped back to the real screen: a mark is drawn, captured, converted, found
in the tensor, mapped back, and compared with where Windows says it is.

Each capture API, a display and a window, on every display there is, whatever its
rotation: rotate one in Windows' display settings and run this again to check that.
"""
import ctypes
import time
from ctypes import wintypes

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import Window, native  # noqa: E402
from rapidshot.converter import _takes_letterbox  # noqa: E402
from rapidshot.core import wgc  # noqa: E402
from rapidshot.core.output import Output  # noqa: E402
from rapidshot.util.io import enum_dxgi_adapters, enum_dxgi_outputs  # noqa: E402
from test_letterbox import found  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or not _takes_letterbox(native.require().GpuConverter12),
    reason="native extension not built, or without letterboxing")

MARK, OTHER = "#ff00ff", "#103010"
GWL_EXSTYLE, WS_EX_TOOLWINDOW = -20, 0x80
_user32 = ctypes.WinDLL("user32")
_user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]


def displays():
    """The bounds of each, in the order of Monitor()."""
    found = []
    for adapter in enum_dxgi_adapters():
        for output in enum_dxgi_outputs(adapter):
            bounds = Output(output).desc.DesktopCoordinates
            found.append((bounds.left, bounds.top, bounds.right, bounds.bottom))
    return found


@pytest.fixture(params=[0, 1], ids=["first", "second"])
def display(request):
    """(index, bounds)"""
    every = displays()
    if request.param >= len(every):
        pytest.skip("there is no such display")
    return request.param, every[request.param]


class MarkedWindow:
    """A window with a mark in it. ``mark`` is where that is, from Windows."""

    def __init__(self, root, bare):
        import tkinter as tk
        self.top = tk.Toplevel(root, background=OTHER)
        self.top.overrideredirect(bare)
        self.top.attributes("-topmost", True)
        self.inner = tk.Frame(self.top, background=MARK, width=90, height=50)
        self.inner.place(x=61, y=37)
        # What changes, at the lower edge. Not the background: captured a moment
        # late, that is a picture in another colour.
        self.strip = tk.Frame(self.top, background=OTHER)
        self.strip.place(x=0, rely=1.0, relwidth=1.0, height=8, anchor="sw")
        self.shade = 0
        self.bare = bare

    def move(self, x, y, width=300, height=200):
        self.top.geometry(f"{width}x{height}+{x}+{y}")
        for _ in range(5):
            self.top.update()
            time.sleep(0.02)
        if self.bare:
            # Tk makes these tool windows, which Windows Server 2025 seems not to capture.
            style = _user32.GetWindowLongW(self.handle, GWL_EXSTYLE)
            _user32.SetWindowLongW(self.handle, GWL_EXSTYLE, style & ~WS_EX_TOOLWINDOW)

    def redraw(self):
        """Something else changes, so that there is a new frame."""
        self.shade ^= 1
        self.strip.configure(background=(OTHER, "#104010")[self.shade])
        self.top.update()

    @property
    def handle(self):
        return int(self.top.wm_frame(), 16)

    @property
    def mark(self):
        rect = wintypes.RECT()
        assert ctypes.WinDLL("user32").GetWindowRect(wintypes.HWND(self.inner.winfo_id()), ctypes.byref(rect))
        return rect.left, rect.top, rect.right, rect.bottom


@pytest.fixture
def window(tk_root):
    made = []

    def make(bare=True):
        made.append(MarkedWindow(tk_root, bare))
        return made[-1]
    yield make
    for one in made:
        one.top.destroy()
    tk_root.update()


def check(camera, window, convert, tolerance, tries=60):
    """Frames can be from before the window was there or was moved, so it may take a
    few; a wrong mapping is wrong in all of them."""
    last = None
    for _ in range(tries):
        window.redraw()
        frame = camera.grab_frame()
        if frame is None:
            continue
        with frame:
            tensor = convert(frame)
        try:
            box = found(tensor)
        except ValueError:       # no such colour in it yet
            continue
        last = tensor.to_screen([box])[0]
        if abs(last - window.mark).max() <= tolerance:
            return
    if last is None:
        pytest.skip("the window was never captured: is something covering it?")
    raise AssertionError(f"mapped to {last}, and it is at {window.mark}")


@pytest.mark.parametrize("backend", ["dxgi", "wgc"])
def test_on_a_display(window, backend, display):
    index, bounds = display
    if backend == "wgc" and not wgc.is_available():
        pytest.skip("Windows.Graphics.Capture is not available")
    marked = window()
    marked.move(bounds[0] + 211, bounds[1] + 133)
    camera = rapidshot.create(source=rapidshot.Monitor(index), backend=backend, output_color="BGRA")
    try:
        converters = {}

        def convert(size, **options):
            def run(frame):
                key = size, tuple(options)
                if key not in converters:
                    converters[key] = rapidshot.GpuConverter(frame, size, fit="letterbox")
                return converters[key].process(frame, **options)
            return run
        width = bounds[2] - bounds[0]
        # The whole display in a model's input. Bilinear filtering reads one or two of
        # the pixels that each tensor pixel stands for, so an edge is only known to half
        # a tensor pixel. The mapping adds nothing: see test_gpu_converter_rotation.py.
        check(camera, marked, convert((640, 640)), tolerance=max(1, 0.5 * max(width, bounds[3] - bounds[1]) / 640))
        # A part of it, enlarged
        check(camera, marked, convert((640, 640), crop=(200, 120, 540, 350)), tolerance=1)
    finally:
        camera.release()


@pytest.mark.parametrize("backend", ["dxgi", "wgc"])
def test_a_tensor_is_what_grab_returns(window, backend, display):
    """The right way up, on a rotated display too."""
    if backend == "wgc" and not wgc.is_available():
        pytest.skip("Windows.Graphics.Capture is not available")
    index, bounds = display
    marked = window()
    marked.move(bounds[0] + 211, bounds[1] + 133)
    crop = 215, 137, 500, 320       # inside the window, above the strip, with the mark off its middle
    # A wait longer than one refresh. grab() returns right after one, so with the usual
    # 10 ms grab_frame() gave up before the next, every time, on GitHub's still desktop.
    camera = rapidshot.create(source=rapidshot.Monitor(index), backend=backend, output_color="BGRA",
                              pool_output=False, timeout_ms=100)
    try:
        converter, seen = None, "no frame came"
        for _ in range(60):
            marked.redraw()
            image = camera.grab()
            if image is None:
                continue
            expected = image[crop[1]:crop[3], crop[0]:crop[2]]
            marked.redraw()         # for a new frame, the same inside the crop
            frame = camera.grab_frame()
            if frame is None:
                continue
            with frame:
                converter = converter or rapidshot.GpuConverter(
                    frame, (crop[2] - crop[0], crop[3] - crop[1]), dtype="uint8", layout="nhwc", sampling="nearest")
                got = converter.process(frame, crop=crop).numpy()[0]
            colours = len(np.unique(expected.reshape(-1, 4), axis=0))
            wrong = (got[..., :3] != expected[..., :3]).any(axis=2)
            if colours == 2 and not wrong.any():
                return
            seen = f"{wrong.sum()} of {wrong.size} pixels differ, and grab() saw {colours} colours"
        pytest.fail(f"never the same as grab(); last, {seen}")
    finally:
        camera.release()


def test_with_a_region(window, display):
    bounds = display[1]
    marked = window()
    marked.move(bounds[0] + 211, bounds[1] + 133)
    camera = rapidshot.create(source=rapidshot.Region(
        bounds[0] + 190, bounds[1] + 101, bounds[0] + 590, bounds[1] + 401), output_color="BGRA")
    try:
        converters = []

        def convert(frame):
            if not converters:
                converters.append(rapidshot.GpuConverter(frame, (640, 640), fit="letterbox"))
            return converters[0].process(frame)
        check(camera, marked, convert, tolerance=1)
    finally:
        camera.release()


@pytest.mark.skipif(not wgc.is_available(), reason="Windows.Graphics.Capture is not available")
@pytest.mark.parametrize("bare", [True, False])
def test_a_window_that_moves(window, bare):
    """With a title bar and invisible borders, and without. On every display."""
    marked = window(bare)
    first = displays()[0]
    marked.move(first[0] + 150, first[1] + 90)
    camera = rapidshot.create(source=Window(marked.handle), output_color="BGRA")
    try:
        converters = {}

        def convert(frame):
            if frame.source_id not in converters:
                converters[frame.source_id] = rapidshot.GpuConverter(frame, (640, 640), fit="letterbox")
            return converters[frame.source_id].process(frame)
        for bounds in displays():
            for x, y in [(77, 55), (403, 211)]:
                marked.move(bounds[0] + x, bounds[1] + y)
                check(camera, marked, convert, tolerance=1)
    finally:
        camera.release()


@pytest.mark.skipif(not wgc.is_available(), reason="Windows.Graphics.Capture is not available")
def test_a_refused_window_says_why(window):
    marked = window()
    marked.move(200, 200)
    with pytest.raises(rapidshot.RapidshotError, match="part of another window"):
        rapidshot.create(source=Window(marked.inner.winfo_id()))

    style = _user32.GetWindowLongW(marked.handle, GWL_EXSTYLE)
    _user32.SetWindowLongW(marked.handle, GWL_EXSTYLE, style | WS_EX_TOOLWINDOW)
    try:        # Windows 11 captures it, Windows Server 2025 seems not to
        rapidshot.create(source=Window(marked.handle)).release()
    except rapidshot.RapidshotError as error:
        assert "tool window" in str(error)


@pytest.mark.skipif(not wgc.is_available(), reason="Windows.Graphics.Capture is not available")
def test_a_minimised_window_is_nowhere(window):
    marked = window(bare=False)
    marked.move(200, 200)
    geometry = wgc.WindowGeometry(marked.handle)
    assert geometry.screen_origin() is not None
    marked.top.iconify()
    marked.top.update()
    time.sleep(0.3)
    marked.top.update()
    assert geometry.screen_origin() is None
