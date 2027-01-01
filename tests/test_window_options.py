"""``create(client_area=, border=, cursor=)``: options of window capture."""
import ctypes
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("comtypes")

import rapidshot  # noqa: E402
from rapidshot import Monitor, Region, Window, native  # noqa: E402
from rapidshot.core import wgc  # noqa: E402
from rapidshot.util.errors import RapidShotConfigError, RapidShotReinitError  # noqa: E402

from _replay import FakeDuplicator, pipeline  # noqa: E402,F401
from test_sources import two_displays  # noqa: E402

WINDOW = Window(0x1234)


@pytest.fixture
def factory(monkeypatch):
    monkeypatch.setattr(wgc, "is_available", lambda: True)
    monkeypatch.setattr(wgc, "WindowGeometry", lambda hwnd, **options: (hwnd, options))
    monkeypatch.setattr(wgc, "WgcMonitorGeometry", lambda output: output)
    monkeypatch.setattr(rapidshot, "_window_display_name", lambda hwnd: "DISPLAY2")
    return two_displays(monkeypatch)[0]


def test_the_options_reach_the_camera(factory):
    camera = factory.create(source=WINDOW, client_area=True, border=True, cursor=True)
    assert camera.kwargs["output"] == (0x1234, {"client_area": True})
    assert camera.kwargs["border"] and camera.kwargs["cursor"]
    plain = factory.create(source=Monitor(0))
    assert not plain.kwargs["border"] and not plain.kwargs["cursor"]


@pytest.mark.parametrize("source", [None, Monitor(0), Region(0, 0, 10, 10)])
@pytest.mark.parametrize("backend", ["auto", "wgc", "dxgi"])
def test_only_a_window_has_a_client_area(factory, source, backend):
    with pytest.raises(rapidshot.ConfigurationError, match="client_area=True is for a window"):
        factory.create(source=source, backend=backend, client_area=True)


def test_desktop_duplication_has_no_border(factory):
    for backend in ("auto", "dxgi"):
        with pytest.raises(rapidshot.ConfigurationError, match="backend='wgc'"):
            factory.create(source=Monitor(0), backend=backend, border=True)
    assert factory.create(source=Monitor(0), backend="wgc", border=True).kwargs["border"]


@pytest.mark.parametrize("option", ["cursor", "border", "client_area"])
def test_another_option_on_the_same_window_is_refused(factory, option):
    camera = factory.create(source=WINDOW)
    with pytest.raises(rapidshot.ConfigurationError, match=f"{option}=False .asked for True"):
        factory.create(source=WINDOW, **{option: True})
    assert factory.create(source=WINDOW) is camera


def test_the_camera_passes_them_to_windows(pipeline, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(wgc, "WgcBackend", lambda output, device, timeout_ms, **options:
                        seen.append(options) or FakeDuplicator(output, device, timeout_ms))
    pipeline(backend="wgc", source=WINDOW)
    pipeline(backend="wgc", source=WINDOW, cursor=True, border=True)
    assert seen == [{}, {"cursor": True, "border": True}]


# -- the backend --------------------------------------------------------------

class Session:
    unsupported = ()

    def __init__(self, device, **options):
        Session.options, self.results = options, []

    def acquire(self, timeout):
        return self.results.pop(0)

    def close(self):
        pass


@pytest.fixture
def window(monkeypatch):
    """A window of 300x200 whose client area, at 110, 130, is `area`."""
    state = SimpleNamespace(area=(110, 130, 280, 160), minimised=False)
    monkeypatch.setattr(native, "_ext", SimpleNamespace(
        WgcSession=Session, wgc_item_size=lambda window: (300, 200), window_client_area=lambda window: state.area))
    monkeypatch.setattr(native, "require_feature", lambda name: None)
    monkeypatch.setattr(wgc, "_user32", SimpleNamespace(
        IsWindow=lambda hwnd: True, MonitorFromWindow=lambda *_: 0, IsIconic=lambda hwnd: state.minimised))
    monkeypatch.setattr(wgc, "pointer_to_address", lambda pointer: 1)
    monkeypatch.setattr(wgc, "_texture_from_address", lambda address: address)
    return state


def backend(**options):
    client_area = options.pop("client_area", False)
    geometry = wgc.WindowGeometry(7, client_area=client_area)
    return wgc.WgcBackend(geometry, SimpleNamespace(device=None), pixel_format="bgra", **options)


def frame(width, height):
    return dict(status="frame", width=width, height=height, texture=5, serial=1, acquired_qpc=1, skipped=0)


def test_the_geometry_is_that_of_the_client_area(window):
    geometry = wgc.WindowGeometry(7, client_area=True)
    assert geometry.resolution == geometry.surface_size == (280, 160)
    assert geometry.screen_origin() == (110, 130)
    window.area = (500, 600, 280, 160)
    assert geometry.screen_origin() == (500, 600), "the window moved"
    window.area = None
    assert geometry.screen_origin() is None
    with pytest.raises(RapidShotConfigError, match="minimised"):
        geometry.update_desc()


def test_a_minimised_window_is_waited_for(window):
    inside, whole = (wgc.WindowGeometry(7, client_area=c) for c in (True, False))
    assert inside.unavailable_reason() is None
    window.minimised = True
    assert "minimised" in inside.unavailable_reason()
    assert whole.unavailable_reason() is None, "Windows still gives its size"


def test_a_camera_whose_window_is_minimised_does_not_give_up(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(wgc, "WgcBackend", FakeDuplicator)
    camera, output, *_ = pipeline(backend="wgc", source=WINDOW, script=["frame", RapidShotReinitError("resized"), "frame"])
    camera.grab().release()
    output.unavailable_reason = lambda: "the window is minimised"
    FakeDuplicator.construct_errors = [RapidShotConfigError("no client area")] * 20
    for _ in range(21):
        assert camera.grab() is None
    assert not FakeDuplicator.construct_errors
    assert "minimised" in camera.last_capture_error
    image = camera.grab()
    assert image is not None
    image.release()


def test_an_extension_without_client_areas_is_named(window, monkeypatch):
    monkeypatch.delattr(native._ext, "window_client_area")
    with pytest.raises(RapidShotConfigError, match="rapidshot-native >= 0.10.0"):
        wgc.WindowGeometry(7, client_area=True)
    assert wgc.WindowGeometry(7).resolution == (300, 200)


def test_what_the_session_is_asked_for(window):
    backend()
    assert not {"client_area", "border"} & set(Session.options), "an old extension may not know them"
    assert not Session.options["cursor"]
    backend(client_area=True, cursor=True, border=True)
    assert Session.options["client_area"] and Session.options["cursor"] and Session.options["border"]


def test_a_setting_windows_does_not_have_is_told_only_if_it_matters(window, monkeypatch, caplog):
    monkeypatch.setattr(Session, "unsupported", ("cursor", "border"))
    backend(cursor=True, border=True)
    assert not caplog.text, "without the setting both are drawn, as asked"
    backend()
    assert "the cursor may be drawn" in caplog.text and "yellow border" in caplog.text


@pytest.mark.parametrize("result", [
    frame(281, 160), dict(status="resized", width=281, height=160)], ids=["an image", "told"])
def test_another_size_than_expected_is_a_rebuild(window, result):
    made = backend(client_area=True)
    made._session.results = [frame(280, 160), result]
    assert made.update_frame() and made.updated
    made.release_frame()
    with pytest.raises(RapidShotReinitError, match="281x160"):
        made.update_frame()
    assert not made.updated


# -- on a real screen ---------------------------------------------------------

def _why_not():
    if not hasattr(native._ext, "window_client_area") or not wgc.is_available():
        return "needs a rapidshot-native with client areas"
    try:
        rapidshot.create(source=Monitor(), backend="wgc").release()
    except Exception as error:  # noqa: BLE001
        return f"cannot capture here: {error}"
    return None


REASON = _why_not()
live = pytest.mark.skipif(REASON is not None, reason=REASON or "")
PAINT = (51, 102, 204)


def _newest(camera, update, seconds=0.5):
    image, end = None, time.monotonic() + seconds
    while time.monotonic() < end or (image is None and time.monotonic() < end + 4):
        update()
        new = camera.grab()
        if new is not None:
            image = np.array(new)
            new.release()
    return image


@live
def test_the_client_area_of_a_real_window(tk_root):
    """All of it and nothing else, through a resize and a menu, and where it says it is."""
    import tkinter as tk

    window = tk.Toplevel(tk_root)
    window.geometry("400x250+150+150")
    window.attributes("-topmost", True)
    canvas = tk.Canvas(window, bd=0, highlightthickness=0, bg="#3366cc")
    canvas.pack(fill="both", expand=True)

    def frame_it(event):
        canvas.delete("all")
        canvas.create_rectangle(0, 0, event.width - 1, event.height - 1, outline="#ff0000")

    canvas.bind("<Configure>", frame_it)
    tk_root.update()
    camera = rapidshot.create(source=Window(int(window.wm_frame(), 16)), client_area=True)
    menu = tk.Menu(window)
    menu.add_command(label="File")
    try:
        for change in [lambda: None, lambda: window.geometry("523x311"), lambda: window.config(menu=menu)]:
            change()
            image = _newest(camera, tk_root.update, 1.0)
            assert image.shape[:2] == (canvas.winfo_height(), canvas.winfo_width())
            assert camera._output.screen_origin() == (canvas.winfo_rootx(), canvas.winfo_rooty())
            # Windows 11 rounds the corners.
            for side in (image[0], image[-1], image[:, 0], image[:, -1]):
                assert (side[12:-12] == (255, 0, 0)).all()
            assert (image[1:-12, 1:-1] == PAINT).mean() > 0.99
    finally:
        camera.release()
        window.destroy()
        tk_root.update()


_PAINTED = """
import ctypes, sys, tkinter
ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(int(sys.argv[1])))
root = tkinter.Tk()
root.geometry("400x250+150+150")
root.attributes("-topmost", True)
root.configure(background="#3366cc")
root.update()
print(int(root.wm_frame(), 16), flush=True)
root.after(8000, root.destroy)
root.mainloop()
"""


@live
@pytest.mark.parametrize("awareness", [-1, -2, -4], ids=["unaware", "system", "per monitor"])
def test_a_window_that_windows_scales(awareness):
    """On a scaled display, a program that knows nothing of it is enlarged by Windows, and
    neither its title bar nor a strip of its content may be off by that."""
    program = subprocess.Popen([sys.executable, "-c", _PAINTED, str(awareness)], stdout=subprocess.PIPE, text=True)
    camera = None
    try:
        handle = int(program.stdout.readline())
        camera = rapidshot.create(source=Window(handle), client_area=True)
        image = _newest(camera, lambda: time.sleep(0.005))
        scale = {-1: ctypes.windll.user32.GetDpiForSystem() / 96}.get(awareness, 1)
        assert abs(image.shape[0] - 250 * scale) <= 1 and abs(image.shape[1] - 400 * scale) <= 1
        # Enlarging blurs the outermost pixels.
        off = np.abs(image.astype(int) - PAINT).max(-1)
        assert (off[2:-12, 2:-2] <= 2).all() and (off[0, 12:-12] < 80).all()
    finally:
        if camera is not None:
            camera.release()
        program.kill()
        program.wait()
