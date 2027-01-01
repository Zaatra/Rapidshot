"""``create(cursor=True)``: the mouse pointer drawn into what Desktop Duplication captures.

What a drawn pointer looks like is tested in ``native/core/src/pointer_overlay.rs``, in every
format and rotation. Here: what ``CursorOverlay`` tells the camera about its images, and at
the end, on a real screen, whether each kind of pointer looks as Windows draws it.
"""
import ctypes
import struct
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("comtypes")

import rapidshot  # noqa: E402
from rapidshot import native  # noqa: E402
from rapidshot.core import cursor_overlay, hdr  # noqa: E402
from rapidshot.core.cursor_overlay import CursorOverlay  # noqa: E402
from rapidshot.util.errors import (  # noqa: E402
    RapidShotConfigError, RapidShotDeviceError, RapidShotError, RapidShotReinitError)

from _replay import FakeDuplicator, pipeline  # noqa: E402,F401

OLD, NEW = (0, 0, 32, 32), (5, 0, 37, 32)


class DeviceLost(RuntimeError):
    pass


class FakeNative:
    """What the extension answers, in order; it says that nothing changed when it has run out."""

    def __init__(self, device):
        self.calls, self.answers, self.texture_address = [], [], 0

    def draw(self, image, pointer=None, *, rotation=0, linear_white=None):
        self.calls.append((image, pointer, rotation, linear_white))
        answer = self.answers.pop(0) if self.answers else []
        if isinstance(answer, Exception):
            raise answer
        if image:
            self.texture_address = self.texture_address or 77
        return answer


class Inner:
    """A duplicator that is told what each acquire brings."""

    def __init__(self):
        self.updated = self._frame_acquired = False
        self.texture = None
        self.frame_serial = 0
        self.last_present_time = self.last_mouse_update_time = 0
        self.accumulated_frames, self.rects_coalesced = 0, False
        self.dirty_rects, self.move_rects = None, None
        self.protected_content_detected, self.last_error, self.timeout_ms = False, "", 10
        self.cursor_visible, self.cursor = False, None
        self.held = self.released = False
        self.next, self.waits, self.clock = [], [], [0.0]

    def point(self, x, y=0, shape=b"s" * 4096, kind=2):
        self.cursor_visible = True
        self.cursor = SimpleNamespace(
            Shape=shape, PointerPositionInfo=SimpleNamespace(Position=SimpleNamespace(x=x, y=y)),
            PointerShapeInfo=SimpleNamespace(Type=kind, Width=32, Height=32, Pitch=128))

    def update_frame(self):
        assert not self.held, "the last frame was not given back"
        self.updated = self._frame_acquired = False
        what, more = self.next.pop(0) if self.next else ("timeout", {})
        self.waits.append(self.timeout_ms)
        if isinstance(what, Exception):
            raise what
        if what == "timeout":
            self.clock[0] += self.timeout_ms / 1000
            return True
        self.held = self._frame_acquired = True
        if what in ("image", "unreadable"):
            self.frame_serial += 1
            self.accumulated_frames = 1
        self.updated = what == "image"
        self.texture = "image" if self.updated else None
        vars(self).update(more)
        return True

    def release_frame(self):
        self.held = self._frame_acquired = False
        self.texture = None

    def release(self):
        self.released = True


@pytest.fixture
def overlay(monkeypatch):
    monkeypatch.setattr(native, "_ext", SimpleNamespace(PointerOverlay=FakeNative, DeviceLost=DeviceLost))
    monkeypatch.setattr(cursor_overlay, "_address", lambda what: 1)
    monkeypatch.setattr(cursor_overlay, "_texture_from_address", lambda address: f"at {address}")
    monkeypatch.setattr(cursor_overlay.StageSurface, "format_of", staticmethod(lambda texture: 87))
    monkeypatch.setattr(cursor_overlay, "_refresh_seconds", lambda output: 0.01)
    inner = Inner()
    monkeypatch.setattr(cursor_overlay.time, "perf_counter", lambda: inner.clock[0])
    made = CursorOverlay(inner, SimpleNamespace(rotation_angle=90, devicename="D"), SimpleNamespace(device=None))

    def step(what, answer=(), **more):
        made._inner.next.append((what, more))
        if answer != ():
            made._native.answers.append(answer)
        inner.clock[0] += 0.02      # unless a test is about that, there is no hurry
        healthy = made.update_frame()
        assert healthy and not made._inner.held
        return made.updated

    made.step = step
    return made


def test_an_image_comes_with_the_pointer_in_it(overlay):
    overlay._inner.point(40, 50)
    assert overlay.step("image", [NEW], dirty_rects=[(1, 2, 3, 4)], move_rects=[], last_present_time=9)
    assert (overlay.texture, overlay._frame_acquired) == ("at 77", True)
    assert overlay._native.calls == [(1, (40, 50, 2, 32, 32, 128, b"s" * 4096), 90, None)]
    assert (overlay.dirty_rects, overlay.move_rects) == ([(1, 2, 3, 4), NEW], [])
    assert (overlay.frame_serial, overlay.accumulated_frames, overlay.last_present_time) == (1, 1, 9)
    overlay.release_frame()
    assert (overlay.texture, overlay._frame_acquired) == (None, False)


def test_a_pointer_that_moves_over_a_still_screen_is_a_new_image(overlay):
    overlay._inner.point(0)
    overlay.step("image", [OLD], dirty_rects=[], move_rects=[], last_present_time=9)
    assert overlay.step("pointer", [OLD, NEW], last_mouse_update_time=15)
    assert overlay._native.calls[-1][0] == 0, "drawn over the image that is there"
    assert (overlay.dirty_rects, overlay.move_rects) == ([OLD, NEW], [])
    assert (overlay.frame_serial, overlay.accumulated_frames, overlay.last_present_time) == (2, 1, 15)


def test_a_fast_mouse_makes_as_many_images_as_the_display_shows(overlay):
    inner, native_calls = overlay._inner, overlay._native.calls
    overlay._native.draw, draw = (lambda image, pointer=None, **more: draw(image, pointer, **more) or [NEW]), overlay._native.draw
    inner.point(0)
    overlay.step("image", dirty_rects=[], move_rects=[])
    start = inner.clock[0]
    moves, real = [], inner.update_frame

    def every_millisecond():
        """100 moves, and then the mouse stands still."""
        if len(moves) < 100 and inner.timeout_ms >= 1:
            inner.clock[0] += 0.001
            moves.append(1)
            inner.point(len(moves))
            inner.next.append(("pointer", {}))
        return real()

    inner.update_frame = every_millisecond
    images = []
    while inner.clock[0] < start + 0.2:
        overlay.update_frame()
        if overlay.updated:
            images.append((inner.clock[0] - start, native_calls[-1][1][0]))
    assert len(images) == 10
    times = [at for at, _ in images]
    assert times[0] == pytest.approx(0.015), "after an image, half a refresh more"
    assert np.diff(times) == pytest.approx(0.01, abs=0.0011)
    assert images[-1][1] == 100, "where the mouse stopped is not lost"


def test_without_a_wait_it_does_not_wait(overlay):
    overlay._inner.point(0)
    overlay.step("image", dirty_rects=[], move_rects=[])
    overlay.timeout_ms = 0
    overlay._inner.next.append(("pointer", {}))
    at = overlay._inner.clock[0]
    assert overlay.update_frame() and not overlay.updated, "too soon"
    assert overlay._inner.clock[0] == at and overlay._inner.waits[-1] == 0
    overlay._inner.clock[0] += 0.016
    overlay._native.answers.append([NEW])
    assert overlay.update_frame() and overlay.updated, "due, with nothing new from Windows"


def test_what_changes_nothing_is_no_image(overlay):
    assert not overlay.step("pointer"), "there is no screen yet"
    assert overlay.step("image", dirty_rects=[], move_rects=[])
    assert not overlay.step("pointer", [])
    assert not overlay.step("timeout")
    assert (overlay.frame_serial, overlay.texture, overlay._frame_acquired) == (1, None, False)


def test_a_hidden_pointer_is_not_drawn(overlay):
    overlay._inner.point(0)
    overlay._inner.cursor_visible = False
    overlay.step("image", dirty_rects=[], move_rects=[])
    assert overlay._native.calls[-1][1] is None


def test_an_image_that_could_not_be_read_leaves_a_gap_in_the_numbers(overlay):
    overlay.step("image", dirty_rects=[], move_rects=[])
    assert not overlay.step("unreadable")
    overlay.step("image", dirty_rects=[], move_rects=[])
    assert overlay.frame_serial == 3


def test_what_windows_moved_had_our_pointer_on_it(overlay):
    move = (0, 0, 100, 100, 300, 200)
    overlay.step("image", dirty_rects=[], move_rects=[move])
    assert overlay.move_rects == [move], "no pointer, nothing in the way"
    overlay._inner.point(0)
    for visible in (True, True, False):
        overlay._inner.cursor_visible = visible
        overlay.step("image", dirty_rects=[OLD], move_rects=[move])
        assert (overlay.dirty_rects, overlay.move_rects) == ([OLD, move[2:]], [])
    overlay.step("image", dirty_rects=[], move_rects=[move])
    assert overlay.move_rects == [move]


@pytest.mark.parametrize("dirty, moves", [(None, []), ([], None), (None, None)])
def test_unknown_changes_stay_unknown(overlay, dirty, moves):
    overlay._inner.point(0)
    overlay.step("image", [NEW], dirty_rects=dirty, move_rects=moves)
    assert (overlay.dirty_rects is None) == (dirty is None)
    assert (overlay.move_rects is None) == (moves is None)


def test_a_pointer_that_cannot_be_drawn_is_told_once_and_left_out(overlay, caplog):
    overlay._inner.point(0, kind=3)
    for _ in range(3):
        overlay._native.answers = [ValueError("there is no kind 3 of pointer"), []]
        assert overlay.step("image", dirty_rects=[], move_rects=[])
        assert overlay._native.calls[-1][1] is None
    assert caplog.text.count("no kind 3") == 1


@pytest.mark.parametrize("error, kind", [(DeviceLost("gone"), RapidShotDeviceError), (RuntimeError("no"), RapidShotError)])
def test_a_failure_to_draw_is_an_error_and_leaves_a_gap(overlay, error, kind):
    overlay.step("image", dirty_rects=[], move_rects=[])
    with pytest.raises(kind):
        overlay.step("pointer", error)
    assert not overlay._inner.held and not overlay.updated
    overlay.step("image", dirty_rects=[], move_rects=[])
    assert overlay.frame_serial == 3


def test_errors_of_the_duplicator_pass(overlay):
    with pytest.raises(RapidShotReinitError):
        overlay.step(RapidShotReinitError("access lost"))
    assert not overlay.updated


def test_another_surface_is_another_source(overlay):
    overlay.step("image", dirty_rects=[], move_rects=[])
    first = overlay.instance_id
    overlay.step("image", dirty_rects=[], move_rects=[])
    assert overlay.instance_id == first
    overlay._native.texture_address = 78
    overlay.step("image", dirty_rects=[], move_rects=[])
    assert overlay.instance_id != first


def test_an_hdr_image_is_drawn_on_in_linear_light(overlay, monkeypatch):
    colours = [hdr.DisplayColor(True, 240.0)]
    monkeypatch.setattr(cursor_overlay.hdr, "display_color", lambda name: colours[0])
    monkeypatch.setattr(cursor_overlay.StageSurface, "format_of", staticmethod(lambda texture: 10))
    clock = [100.0]
    monkeypatch.setattr(cursor_overlay.time, "monotonic", lambda: clock[0])
    white = lambda: overlay.step("image", dirty_rects=[], move_rects=[]) and overlay._native.calls[-1][3]  # noqa: E731
    assert white() == 3.0
    colours[0] = hdr.DisplayColor(False)
    assert white() == 3.0, "asked once a second"
    clock[0] += 1.1
    assert white() is None, "the same format holds sRGB values with HDR off"


def test_the_rest_is_the_duplicators(overlay):
    overlay.timeout_ms = 25
    overlay.step("timeout")
    assert overlay._inner.waits == [25]
    overlay._inner.protected_content_detected, overlay._inner.last_error = True, "e"
    assert overlay.protected_content_detected and overlay.last_error == overlay.get_last_error() == "e"
    overlay.release()
    assert overlay._inner.released


def test_an_extension_without_it_is_named(monkeypatch):
    monkeypatch.setattr(native, "_ext", SimpleNamespace())
    with pytest.raises(RapidShotConfigError, match="rapidshot-native >= 0.10.0"):
        CursorOverlay(None, None, None)


# -- in the camera ------------------------------------------------------------

def test_the_camera_puts_it_over_each_duplicator(pipeline, monkeypatch):  # noqa: F811
    made = []

    def over(duplicator, output, device):
        made.append((duplicator, output, device))
        return duplicator

    monkeypatch.setattr(cursor_overlay, "CursorOverlay", over)
    camera, output, _, device = pipeline(cursor=True, script=["frame", RapidShotReinitError("lost"), "frame"])
    assert camera.cursor
    for _ in range(4):
        image = camera.grab()
        if image is not None:
            image.release()
    assert made == [(duplicator, output, device) for duplicator in FakeDuplicator.built]
    assert len(made) == 2


def test_the_camera_has_none_unless_asked(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cursor_overlay, "CursorOverlay", None)
    camera, *_ = pipeline()
    assert not camera.cursor and not camera.border
    camera.grab().release()


def test_a_duplicator_that_cannot_be_drawn_on_is_given_back(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(native, "_ext", SimpleNamespace())
    with pytest.raises(RapidShotConfigError, match="rapidshot-native"):
        pipeline(cursor=True)
    assert FakeDuplicator.built[-1].released


# -- on a real screen ---------------------------------------------------------

def _cursor_file(path, bits, colour, mask):
    rows = lambda a: np.packbits(a[::-1].astype(np.uint8), axis=1).tobytes()  # noqa: E731
    palette = bytes([0, 0, 0, 0, 255, 255, 255, 0]) if bits == 1 else b""
    picture = rows(colour) if bits == 1 else colour[::-1].astype(np.uint8).tobytes()
    dib = struct.pack("<IiiHHIIiiII", 40, 32, 64, 1, bits, 0, 0, 0, 0, len(palette) // 4, 0)
    dib += palette + picture + rows(mask)
    path.write_bytes(struct.pack("<HHHBBBBHHII", 0, 2, 1, 32, 32, 0, 0, 3, 5, len(dib), 22) + dib)
    return "@" + str(path).replace("\\", "/")


def _cursors(folder):
    y, x = np.mgrid[:32, :32]
    none = np.zeros_like(x)
    yield 1, "xterm"
    yield 1, _cursor_file(folder / "mono.cur", 1, (x // 4 + y // 8) % 2, (y // 4) % 2)
    yield 2, "arrow"
    yield 2, _cursor_file(folder / "alpha.cur", 32, np.dstack([x * 8, none + 200, y * 8, (x + y) * 4]), none)
    yield 4, _cursor_file(folder / "flip.cur", 32, np.dstack([x * 8, y * 8, 255 * (x > 15), none]), (x // 8 + y // 8) % 2)


def test_every_kind_of_pointer_looks_as_windows_draws_it(tk_root, tmp_path):
    """Against ``now=True``, where GDI draws it. Needs a pointer on a screen, and shows a
    window under it for two seconds; the pointer is not moved."""
    import tkinter as tk

    if not hasattr(native._ext, "PointerOverlay"):
        pytest.skip("needs a rapidshot-native that draws the pointer")
    user32, at = ctypes.windll.user32, ctypes.wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(at))
    factory = rapidshot.get_factory()
    for device, output in [(d, o) for d, found in enumerate(factory.outputs) for o in range(len(found))]:
        found = factory.outputs[device][output]
        (left, top), (width, height) = found.screen_origin(), found.resolution
        if 0 <= at.x - left < width and 0 <= at.y - top < height:
            break
    else:
        pytest.skip("the pointer is on no display")
    size = 240
    x, y = (min(max(p - s - size // 2, 0), whole - size) for p, s, whole in ((at.x, left, width), (at.y, top, height)))
    squares = np.random.default_rng(1).integers(0, 256, (size // 6, size // 6, 3), np.uint8)
    screen = np.kron(squares, np.ones((6, 6, 1), np.uint8))
    window = tk.Toplevel(tk_root)
    window.overrideredirect(True)
    window.attributes("-topmost", True)
    window.geometry(f"{size}x{size}+{left + x}+{top + y}")
    picture = tk.PhotoImage(master=window, data=b"P6 %d %d 255 " % (size, size) + screen.tobytes())
    label = tk.Label(window, image=picture, bd=0)
    label.pack()
    camera = None
    try:
        camera = rapidshot.create(device, output, backend="dxgi", cursor=True, region=(x, y, x + size, y + size))
        kinds = set()
        for kind, name in _cursors(tmp_path):
            label.config(cursor=name)
            tk_root.update()
            user32.mouse_event(1, 0, 0, 0, 0)       # MOUSEEVENTF_MOVE by nothing: ask for the cursor again
            image, end = None, time.monotonic() + 0.35
            while time.monotonic() < end:
                tk_root.update()
                new = camera.grab()
                if new is not None:
                    image = np.array(new)
                    new.release()
            drawn = camera._duplicator.cursor
            if image is None or not camera._duplicator.cursor_visible or drawn.PointerShapeInfo.Type != kind:
                continue        # no mouse, a touch screen, a remote session, or somebody uses this PC
            windows = np.array(camera.grab(now=True))
            under = (windows != screen).any(-1)
            if not 10 < under.sum() <= 1024:
                continue
            kinds.add(kind)
            assert np.abs(image.astype(int) - windows).max() <= 1, name
        if not kinds:
            pytest.skip("Windows showed no pointer that Desktop Duplication tells of")
    finally:
        if camera is not None:
            camera.release()
        window.destroy()
        tk_root.update()
