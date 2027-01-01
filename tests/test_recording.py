"""``camera.record()`` and ``rapidshot.Recording``.

Recordings are made from simulated screens, and played on a real Direct3D device, which needs
no display. What counts: a camera that plays a recording returns what the recorded one did,
also where Windows told it something wrong.
"""
import itertools
import json
import random
import time
import zlib

import numpy as np
import pytest

pytest.importorskip("comtypes")

import rapidshot  # noqa: E402
from rapidshot import Recording, recording as module  # noqa: E402
from rapidshot import frame as frame_module  # noqa: E402
from rapidshot.core import hdr  # noqa: E402
from rapidshot.util.errors import RapidShotDXGIError, RapidShotError, RapidShotReinitError  # noqa: E402

from _replay import QPC_PER_MS, Timeline, pipeline, replay  # noqa: E402,F401


@pytest.fixture
def play(monkeypatch):
    """play(path, realtime=..., **create options) -> a camera, on a real GPU without the fakes."""
    cameras = []

    def make(path, realtime=False, **options):
        monkeypatch.undo()
        try:
            rapidshot._any_device()
        except Exception as error:  # noqa: BLE001
            pytest.skip(f"no Direct3D here: {error}")
        cameras.append(rapidshot.create(source=Recording(path, realtime), **options))
        return cameras[-1]

    yield make
    for camera in cameras:
        camera.release()


def take(camera):
    """A copy of the next image, or None."""
    frame = camera.grab()
    if frame is None:
        return None
    image = np.array(frame)
    if hasattr(frame, "release"):
        frame.release()
    return image


def until_the_end(camera, get=take):
    out = []
    for _ in range(10_000):
        image = get(camera)
        if image is not None:
            out.append(image)
        elif "ended" in camera.last_capture_error:
            return out
    raise AssertionError("it does not end")


def test_the_end_raises_if_asked_to(pipeline, play, tmp_path):  # noqa: F811
    camera, *_ = pipeline(script=["frame"] * 3 + ["timeout"])
    with camera.record(tmp_path / "three.rsrec"):
        for _ in range(4):
            take(camera)
    camera = play(tmp_path / "three.rsrec", raise_on_failure=True)
    images = []
    with pytest.raises(rapidshot.SourceGoneError, match="has ended after 3 images"):
        while True:
            images.append(take(camera))
    assert sum(image is not None for image in images) == 3


def same(one, two):
    return len(one) == len(two) and all(np.array_equal(a, b) for a, b in zip(one, two))


# -- made by hand ------------------------------------------------------------

class File:
    """Writes the chunks of a recording, right or wrong."""

    def __init__(self, path, width=40, height=30, rotation=0, **size):
        self.path, self.at, self.memory = path, 0, None
        self.out = open(path, "wb")
        self.out.write(module._START.pack(module._MAGIC, module._VERSION))
        self.chunk(module._HEAD, {"backend": "dxgi"})
        self.size(width, height, rotation, **size)

    def chunk(self, kind, about, payload=b""):
        text = about if isinstance(about, bytes) else json.dumps(about).encode()
        self.out.write(module._CHUNK.pack(kind, len(text), len(payload), zlib.crc32(text + payload)))
        self.out.write(text + payload)

    def size(self, width, height, rotation=0, **more):
        across, down = (height, width) if rotation in (90, 270) else (width, height)
        self.width, self.height = width, height
        self.chunk(module._SIZE, {"width": width, "height": height, "rotation": rotation, "origin": [0, 0],
                                  "region": [0, 0, across, down], "box": [0, 0, width, height], **more})

    def image(self, at_ms, value=None, *, pixels=None, boxes=None, **more):
        """A whole image of one value, or with the ``pixels`` given."""
        if pixels is None:
            pixels = np.full((self.height, self.width, 4), value, np.uint8)
        payload = pixels.tobytes()
        whole = [[0, 0, self.width, self.height]]
        about = {"at": int(at_ms * 1000), "shown": int(at_ms * 1000) - 100, "format": 87, "color": None,
                 "boxes": whole, "bytes": len(payload), "dirty": whole, "moves": [], "coalesced": False,
                 "updates": 1, "step": 1, "protected": False, **more}
        if boxes is not None:
            about["boxes"] = boxes
        self.chunk(module._IMAGE, about, payload)

    def close(self, at_ms=None):
        if at_ms is not None:
            self.chunk(module._END, {"at": int(at_ms * 1000)})
        self.out.close()
        return self.path


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "one.rsrec")


# -- what is recorded is what is played ---------------------------------------

@pytest.mark.parametrize("seed", range(10))
@pytest.mark.old_form
def test_a_played_camera_returns_what_the_recorded_one_did(replay, play, path, seed):  # noqa: F811
    """Random screens with moves, pointers, lost duplications, other sizes and rotations."""
    rng = random.Random(seed)
    color = rng.choice(["RGB", "BGRA", "GRAY", "BGR"])
    rotation = rng.choice([0, 0, 90, 180, 270])
    timeline, at = Timeline(rng.choice([300, 129, 64]), rng.choice([200, 131]), rotation, seed=seed), 0
    for _ in range(40):
        at += rng.choice([1, 4, 30])
        height, width = timeline.image.shape[:2]
        what = rng.random()
        if what < 0.1:
            change = {} if rng.random() < 0.5 else {"size": (rng.randrange(40, 320), rng.randrange(40, 320))}
            timeline.lose(at, rotation=rng.choice([0, 90, 180, 270]) if change else None, **change)
        elif what < 0.2:
            timeline.move_cursor(at)
        else:
            rects = []
            for _ in range(rng.randrange(1, 4)):
                left, top = rng.randrange(width - 1), rng.randrange(height - 1)
                rects.append((left, top, rng.randrange(left + 1, width + 1), rng.randrange(top + 1, height + 1)))
            if rng.random() < 0.2:
                # Windows forgets a rectangle: the recorded camera may show the old pixels there.
                image = timeline.image.copy()
                for left, top, right, bottom in rects:
                    image[top:bottom, left:right] ^= 255
                timeline.show(at, image, rects[:-1])
            else:
                timeline.draw(at, *rects)
    camera, player = replay(timeline, output_color=color)
    camera._reinit_backoff_seconds = [0.002]        # or most of it happens while the camera waits
    recorder = camera.record(path)
    got = []
    while player.now < at + 50:
        image = take(camera)
        if image is not None:
            got.append(image)
    recorder.stop()
    generation = camera.generation
    assert recorder.images == len(got) > 5 and not recorder.images_missed

    again = play(path, output_color=color)
    assert same(until_the_end(again), got)
    assert again.generation == generation


@pytest.mark.old_form
def test_a_rectangle_windows_forgot_is_forgotten_again(replay, play, path):  # noqa: F811
    """The recorded camera kept old pixels where it was told that nothing had changed. So
    does the one that plays, and the recording has what was really there."""
    timeline = Timeline(256, 256)
    image = timeline.image.copy()
    image[10:20, 10:20] ^= 255
    image[200:210, 200:210] ^= 255
    timeline.show(20, image, [(10, 10, 20, 20)])
    camera, player = replay(timeline)
    with camera.record(path):
        camera.grab_with_changes().release()
        player.skip_to(30)
        with camera.grab_tiles() as frame:
            whole = frame.materialize()
        player.skip_to(30)
    del whole
    truth = [shown.pixels for shown in Recording(path).images()]
    assert np.array_equal(truth[1], image)
    camera = play(path, output_color="RGB")
    frames = []
    while (frame := camera.grab_frame()) is not None:
        with frame:
            frames.append((frame.dirty_rects, frame.move_rects, frame.accumulated_frames))
    assert frames[1] == ([(10, 10, 20, 20)], [], 1)


@pytest.mark.old_form
def test_everything_told_about_an_image(replay, play, path):  # noqa: F811
    timeline = Timeline(200, 100)
    timeline.draw(10, (0, 0, 9, 9))
    timeline.draw(20, (5, 5, 50, 50))
    timeline.show(30, timeline.image, [(1, 1, 2, 2)], moves=[(0, 0, 5, 5, 9, 9)], protected=True)
    camera, player = replay(timeline)
    told = []

    def tell(camera):
        frame = camera.grab_frame()
        if frame is None:
            return None
        with frame:
            return (frame.dirty_rects, frame.move_rects, frame.accumulated_frames, frame.protected_content,
                    frame.rects_coalesced, frame.frame_id.sequence, frame.region, frame.rotation_angle)

    import _replay
    with camera.record(path) as recorder:
        for ms in (0, 20, 30):
            player.skip_to(ms)
            # The fake texture has no Direct3D description, which grab_frame() does not need here.
            assert _replay.FakeStageSurface.format_of(None) == 87
            told.append(tell(camera))
    assert recorder.images == 3 and told[1][2] == 2 and told[2][3]
    assert until_the_end(play(path), tell) == told


@pytest.mark.old_form
def test_the_pointer(path, play):
    file = File(path)
    shape = bytes(range(256))
    import base64
    pointer = {"visible": True, "position": [-3, 7], "shape": base64.b64encode(shape).decode(),
               "about": [2, 8, 8, 32, 1, 2]}
    file.image(0, 1, cursor=pointer)
    file.image(5, 2)
    file.chunk(module._POINTER, {"at": 6000, "cursor": {**pointer, "position": [9, 9]}})
    file.image(7, 3, cursor={"visible": False})
    camera = play(file.close(8))
    seen = []
    while (frame := camera.grab_frame()) is not None:
        with frame:
            seen.append(frame.cursor)
    first = seen[0]
    assert (first.visible, first.position, first.hotspot, bytes(first.shape)) == (True, (-3, 7), (1, 2), shape)
    assert (first.shape_type, first.shape_size, first.shape_pitch) == (2, (8, 8), 32)
    assert seen[1].position == (-3, 7) and not seen[2].visible


# -- only a part ----------------------------------------------------------------

@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.old_form
def test_only_the_region_is_in_the_file(replay, play, path, rotation):  # noqa: F811
    timeline = Timeline(200, 160, rotation)
    timeline.draw(10, (0, 0, 200, 160))
    camera, player = replay(timeline, region=(20, 30, 90, 70))
    with camera.record(path):
        first = take(camera)
        player.skip_to(10)
        second = take(camera)
    assert first.shape == (40, 70, 4)
    assert same([image.pixels for image in Recording(path).images()], [first, second])
    assert Recording(path).info()["size"] == (70, 40)
    camera = play(path, output_color="BGRA")
    assert camera.region == (20, 30, 90, 70) and same(until_the_end(camera), [first, second])
    whole = until_the_end(play(path, output_color="BGRA", region=(0, 0, *camera._output.resolution)))[1]
    assert np.array_equal(whole[30:70, 20:90], second)
    whole[30:70, 20:90] = 0
    assert not whole.any(), "something outside the region is in the file"


def test_a_region_of_its_own_and_a_smaller_display(replay, path):  # noqa: F811
    timeline = Timeline(200, 160)
    timeline.lose(10, size=(100, 100))
    timeline.lose(20, size=(50, 50))
    camera, player = replay(timeline)
    camera._reinit_backoff_seconds = [0.0]
    with camera.record(path, region=(60, 60, 180, 150)) as recorder:
        for ms in (0, 10, 11, 20, 21):
            player.skip_to(ms)
            take(camera)
    sizes = [image.pixels.shape[:2] for image in Recording(path).images()]
    assert sizes == [(90, 120), (40, 40)] and recorder.images == 3, "the last display has nothing of it"


def test_a_recording_that_starts_later(replay, play, path):  # noqa: F811
    """Its first image is a whole one: nothing before it is known. After a rebuild it is what
    Windows said, which may be less."""
    timeline = Timeline(100, 80)
    timeline.draw(10, (0, 0, 9, 9))
    timeline.draw(20, (5, 5, 50, 50))
    timeline.show(30, timeline.image, [(1, 1, 2, 2)], moves=[(0, 0, 5, 5, 9, 9)])
    camera, player = replay(timeline)
    for ms in (0, 10):
        player.skip_to(ms)
        take(camera)
    with camera.record(path):
        for ms in (20, 30):
            player.skip_to(ms)
            take(camera)
    camera = play(path)
    assert told(camera)[:2] == ([(0, 0, 100, 80)], [])
    assert told(camera)[:2] == ([(1, 1, 2, 2)], [(0, 0, 5, 5, 9, 9)])


def test_rectangles_after_a_rebuild(path, play):
    file = File(path)
    file.image(0, 1)
    file.chunk(module._ERROR, {"at": 1, "error": "RapidShotReinitError", "message": "lost"})
    file.size(40, 30)
    file.image(2, 2, dirty=[[1, 1, 2, 2]])
    file.image(3, 3, dirty=[[4, 4, 5, 5]])
    camera = play(file.close(4))
    take(camera)
    assert take(camera) is None
    assert told(camera)[0] == [(1, 1, 2, 2)], "as Windows said"
    camera._note_recovery_needed("somebody here wants a new one")
    assert told(camera)[0] == [(0, 0, 40, 30)], "one that the recording knows nothing of"


# -- errors ----------------------------------------------------------------------

@pytest.mark.old_form
def test_errors_happen_again(pipeline, play, path):  # noqa: F811
    camera, *_ = pipeline(script=["frame", RapidShotDXGIError("odd", hresult=-2005270524), "frame",
                                  RapidShotReinitError("lost", hresult=-2005270490), "frame", "timeout"],
                          output_color="BGRA")
    with camera.record(path):
        pattern = [take(camera) is not None for _ in range(6)]
    assert camera.generation == 1
    info = Recording(path).info()
    assert info["errors"] == ["odd", "lost"] and info["images"] == 3 and info["complete"]
    start = time.monotonic()
    camera = play(path)
    assert [take(camera) is not None for _ in range(5)] == pattern[:5]
    assert camera.generation == 1 and camera.suspended_reason is None
    assert time.monotonic() - start < 0.5, "it waits before a rebuild that is sure to work"
    assert take(camera) is None and "ended after 3 images" in camera.last_capture_error


# -- the recorder ------------------------------------------------------------------

def test_the_life_of_a_recorder(pipeline, path, tmp_path):  # noqa: F811
    camera, *_ = pipeline(script=["frame"])
    plain = camera._duplicator
    take(camera)
    recorder = camera.record(path)
    with pytest.raises(RuntimeError, match="already recorded"):
        camera.record(str(tmp_path / "two.rsrec"))
    take(camera)
    assert not recorder.stopped
    recorder.stop()
    recorder.stop()
    assert recorder.stopped and camera._duplicator is plain and recorder.images == 1 and recorder.size_bytes > 100
    take(camera)
    assert recorder.images == 1
    with pytest.raises(FileExistsError):
        camera.record(path)
    take(camera)
    with pytest.raises(ValueError):
        camera.record(str(tmp_path / "three.rsrec"), region=(0, 0, 9999, 9999))
    assert not (tmp_path / "three.rsrec").exists()
    last = camera.record(str(tmp_path / "four.rsrec"))
    take(camera)
    camera.release()
    assert last.stopped and Recording(last.path).info()["complete"]
    with pytest.raises(RuntimeError, match="released"):
        camera.record(str(tmp_path / "five.rsrec"))


def test_a_stream_is_recorded(replay, path):  # noqa: F811
    timeline = Timeline(64, 64)
    for number in range(1, 30):
        timeline.draw(number * 20, (0, 0, 30, 30))
    camera, player = replay(timeline)
    with camera.record(path) as recorder:
        player.start(tiles=True)
        player.play_to(600)
        camera.stop()
    images = [image.pixels for image in Recording(path).images()]
    assert recorder.images == len(images) == 30
    assert [player.number_of(image) for image in images] == list(range(30))


def test_a_slow_disk_holds_capture_up_and_loses_nothing(pipeline, path, monkeypatch):  # noqa: F811
    camera, _, desktop, _ = pipeline(script=["frame"], width=100, height=100, output_color="BGRA")
    monkeypatch.setattr(module, "_QUEUE_BYTES", 40_000 * 4)
    write, raw = module.Recorder._write_chunk, []

    def slowly(self, kind, about, payload):
        import threading
        threading.Event().wait(0.01)
        raw.append("packed" not in about)
        write(self, kind, about, payload)

    monkeypatch.setattr(module.Recorder, "_write_chunk", slowly)
    shown = []
    with camera.record(path) as recorder:
        for seed in range(20):
            desktop.refresh(seed)
            desktop.image[:50] = 0      # worth packing
            shown.append(desktop.image.copy())
            take(camera)
            assert recorder._waiting <= 4
    assert recorder.waited_ms > 20 and True in raw[2:-1]
    assert same([image.pixels for image in Recording(path).images()], shown)


def test_a_full_disk_ends_the_recording_and_not_the_capture(pipeline, path):  # noqa: F811
    camera, _, desktop, _ = pipeline(script=["frame"], output_color="BGRA")
    recorder = camera.record(path)
    take(camera)
    while recorder._waiting:
        time.sleep(0)
    real = recorder._file

    class Full:
        def write(self, data):
            real.write(data[:5])
            raise OSError(28, "No space left on device")

        def __getattr__(self, name):
            return getattr(real, name)

    recorder._file = Full()
    for _ in range(50):
        assert take(camera) is not None
    with pytest.raises(OSError, match="No space"):
        recorder.stop()
    assert take(camera) is not None and recorder.stopped
    info = Recording(path).info()
    assert info["images"] == 1 and not info["complete"]


def test_memory_is_used_again_and_not_too_early(pipeline, path):  # noqa: F811
    camera, _, desktop, _ = pipeline(script=["frame"], width=100, height=100, output_color="BGRA")
    shown, used = [], set()
    with camera.record(path) as recorder:
        for seed in range(12):
            desktop.refresh(seed)
            shown.append(desktop.image.copy())
            take(camera)
            deadline = time.monotonic() + 5
            while recorder._waiting and time.monotonic() < deadline:
                pass
            used.add(recorder._previous.ctypes.data)
    assert len(used) == 2
    assert same([image.pixels for image in Recording(path).images()], shown)


def test_an_image_that_cannot_be_read_is_missed(pipeline, path):  # noqa: F811
    from _replay import FakeStageSurface

    camera, *_ = pipeline(script=["frame"])
    with camera.record(path) as recorder:
        take(camera)
        FakeStageSurface.null_bits = True
        take(camera)
        FakeStageSurface.null_bits = False
        camera._needs_reinit = False
        take(camera)
    assert recorder.images_missed == 1 and recorder.images == 2
    steps = []
    chunks = module._Chunks(path)
    while (chunk := chunks.next()) is not None:
        if chunk[0] == module._IMAGE:
            steps.append(chunk[1]["step"])
    chunks.close()
    assert steps == [1, 2], "the gap shows"


# -- by the clock --------------------------------------------------------------------

class Clock:
    def __init__(self, monkeypatch):
        from rapidshot.core import replay as replay_module

        self.ms, self.slept = 5000.0, []
        monkeypatch.setattr(frame_module, "_qpc_now", lambda: round(self.ms * QPC_PER_MS))
        monkeypatch.setattr(frame_module, "_qpc_freq", lambda: QPC_PER_MS * 1000)
        monkeypatch.setattr(replay_module.time, "sleep", self.sleep)

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.ms += seconds * 1000


def told(camera):
    with camera.grab_frame() as frame:
        return frame.dirty_rects, frame.move_rects, frame.accumulated_frames, frame._present_time_qpc / QPC_PER_MS


@pytest.mark.old_form
def test_by_the_clock(path, play, monkeypatch):
    file = File(path)
    file.image(100, 1)
    file.image(120, 2, dirty=[[1, 1, 2, 2]])
    file.image(125, 3, dirty=[[3, 3, 4, 4]], moves=[[0, 0, 5, 5, 6, 6]], updates=2)
    file.image(200, 4, dirty=[[7, 7, 8, 8]], moves=[[0, 0, 1, 1, 2, 2]])
    file.chunk(module._ERROR, {"at": 205_000, "error": "RapidShotReinitError", "message": "lost", "hresult": 5})
    file.size(20, 10)
    file.image(206, 5)
    camera = play(file.close(300), realtime=True, output_color="BGRA")
    clock = Clock(monkeypatch)
    whole = [(0, 0, 40, 30)]
    assert told(camera) == (whole, [], 1, pytest.approx(4999.9))
    assert take(camera) is None and clock.ms == pytest.approx(5010), "no image in the 10 ms it waits"
    clock.ms = 5050.0
    # Two images in one: the rectangles of both, and where something was moved to.
    assert told(camera) == ([(1, 1, 2, 2), (3, 3, 4, 4), (5, 5, 6, 6)], [], 3, pytest.approx(5024.9))
    clock.ms = 5095.0
    assert told(camera) == ([(7, 7, 8, 8)], [(0, 0, 1, 1, 2, 2)], 1, pytest.approx(5099.9))
    assert clock.ms == pytest.approx(5100), "it came while the camera waited"
    clock.ms = 5150.0
    monkeypatch.setattr(camera, "_pause", lambda seconds: None)
    assert take(camera) is None and camera._needs_reinit
    image = take(camera)
    assert image.shape == (10, 20, 4) and (image == 5).all() and camera.generation == 1
    clock.ms = 5180.0
    assert take(camera) is None and not camera.last_capture_error, "a still screen until the recording was stopped"
    clock.ms = 5201.0
    assert take(camera) is None and "has ended after 5 images" in camera.last_capture_error


def test_images_before_an_error_are_not_lost(path, play, monkeypatch):
    file = File(path)
    file.image(0, 1)
    file.image(1, 2)
    file.chunk(module._ERROR, {"at": 2000, "error": "RapidShotDXGIError", "message": "odd"})
    file.image(3, 3)
    camera = play(file.close(4), realtime=True, output_color="BGRA")
    clock = Clock(monkeypatch)
    assert take(camera)[0, 0, 0] == 1
    clock.ms += 50
    assert take(camera)[0, 0, 0] == 2
    assert take(camera) is None
    assert take(camera)[0, 0, 0] == 3


@pytest.mark.old_form
def test_a_late_start_is_not_late(path, play, monkeypatch):
    file = File(path)
    for number in range(5):
        file.image(1000 + number * 20, number + 1)
    camera = play(file.close(1100), realtime=True, output_color="BGRA")
    clock = Clock(monkeypatch)
    got = [image[0, 0, 0] for image in until_the_end(camera)]
    assert got == [1, 2, 3, 4, 5] and clock.ms == pytest.approx(5100, abs=11)


def test_every_image_is_new_when_it_is_delivered(path, play):
    """Whoever drops old frames must not drop all of a recording from last week."""
    file = File(path)
    file.image(0, 1)
    file.image(60_000, 2)
    camera = play(file.close(60_001))
    for _ in range(2):
        with camera.grab_frame() as frame:
            assert 0 <= frame.age_ms < 1000


# -- what the image is made of ---------------------------------------------------------

@pytest.mark.parametrize("source_format, size", [(10, 8), (24, 4), (28, 4)])
@pytest.mark.old_form
def test_other_formats(path, play, source_format, size):
    """HDR: as Windows delivered it, with the brightness of the display that it was."""
    rng = np.random.default_rng(source_format)
    file = File(path)
    images = []
    for number in range(3):
        if size == 8:
            pixels = np.abs(rng.normal(1, 1, (30, 40, 4))).astype(np.float16)
        else:
            pixels = rng.integers(0, 2**32, (30, 40), np.uint32)
        color = None if source_format == 28 else [True, 240.0]
        file.image(number, pixels=pixels, format=source_format, color=color)
        rows = pixels.view(np.uint8).reshape(30, -1)
        images.append(hdr.to_bgra8(rows, 40, 30, source_format, hdr.DisplayColor(True, 240.0) if color else None))
    file.close(4)
    assert same([image.pixels for image in Recording(path).images()], images)
    assert same(until_the_end(play(path, output_color="BGRA")), images)
    with play(path).grab_frame() as frame:
        assert frame.dxgi_format == source_format
        assert frame.hdr == (color is not None) and frame.sdr_white_nits == (None if color is None else 240.0)


def test_a_change_of_format_starts_a_new_image(pipeline, path, monkeypatch):  # noqa: F811
    """BGRA8 and R10G10B10A2 are both four bytes: equal bytes are not an equal picture."""
    from _replay import FakeStageSurface

    camera, *_ = pipeline(script=["frame"])
    with camera.record(path):
        take(camera)
        monkeypatch.setattr(FakeStageSurface, "format_of", staticmethod(lambda texture: 24))
        camera.grab_frame().release()
    chunks, boxes = module._Chunks(path), []
    while (chunk := chunks.next()) is not None:
        if chunk[0] == module._IMAGE:
            boxes.append(chunk[1]["boxes"])
    chunks.close()
    assert boxes == [[[0, 0, 64, 48]]] * 2


def test_only_what_differs_is_written(replay, path):  # noqa: F811
    timeline = Timeline(400, 300)
    timeline.draw(10, (130, 130, 140, 140), (300, 10, 310, 20))
    timeline.show(20, timeline.image, [(0, 0, 400, 300)])
    camera, player = replay(timeline)
    with camera.record(path):
        for ms in (0, 10, 20):
            player.skip_to(ms)
            take(camera)
    chunks, boxes = module._Chunks(path), []
    while (chunk := chunks.next()) is not None:
        if chunk[0] == module._IMAGE:
            boxes.append(chunk[1]["boxes"])
    chunks.close()
    assert boxes == [[[0, 0, 400, 300]], [[256, 0, 384, 128], [128, 128, 256, 256]], []]


# -- files that are not as they should be ------------------------------------------------

def read_all(path):
    """What is in it, by every way to read it. Raises only what it may."""
    images = 0
    try:
        for _ in Recording(path).images():
            images += 1
    except RapidShotError:
        pass
    try:
        Recording(path).info()
    except RapidShotError:
        pass
    return images


def three_images(path):
    file = File(path)
    for number in range(3):
        file.image(number, number + 1, cursor={"visible": True, "position": [1, 2]})
    return file.close(5)


@pytest.mark.old_form
def test_a_file_cut_off_anywhere(path, play):
    """A program that was ended by force, or a download that stopped."""
    with open(three_images(path), "rb") as file:
        data = file.read()
    counts = []
    for length in [*range(0, len(data), 11), len(data)]:
        with open(path, "wb") as file:
            file.write(data[:length])
        counts.append(read_all(path))
    assert counts == sorted(counts) and set(counts) == {0, 1, 2, 3}
    with open(path, "wb") as file:
        file.write(data[:len(data) // 2])
    assert not Recording(path).info()["complete"]
    camera = play(path, output_color="BGRA")
    assert [image[0, 0, 0] for image in until_the_end(camera)] == list(range(1, read_all(path) + 1))


@pytest.mark.old_form
def test_a_changed_byte_is_noticed(path, play):
    with open(three_images(path), "rb") as file:
        data = file.read()
    rng = random.Random(1)
    for _ in range(300):
        place = rng.randrange(len(data))
        with open(path, "wb") as file:
            file.write(data[:place] + bytes([data[place] ^ (1 << rng.randrange(8))]) + data[place + 1:])
        try:
            for image in Recording(path).images():
                assert (image.pixels == image.number + 1).all(), "wrong pixels, and nothing said"
        except RapidShotError:
            pass
    place = data.rindex(b"ENDS") - 3
    with open(path, "wb") as file:
        file.write(data[:place] + b"\x77" + data[place + 1:])
    camera = play(path)
    assert take(camera) is not None and take(camera) is not None and take(camera) is None
    assert "damaged after image 2: a checksum is wrong" in camera.last_capture_error


WRONG = [None, -1, 0, 3, 2**31, 2**70, 1.5, True, "x", "", [], {}, [1], [[1, 2]], [[0, 0, 0, 0]], [[-1, 0, 5, 5]],
         [[0, 0, 41, 30]], [[0, 0, 40, 30], [0, 0, 40, 30]], [None, None, None, None], [2**40] * 4, [5, 5, 1, 1],
         [True, float("inf")], [True, 0]]


@pytest.mark.old_form
def test_wrong_descriptions_with_right_checksums(path, play):
    """A file somebody made to do harm. It may be refused or played, and nothing else."""
    play(three_images(path))
    size = {"width": 40, "height": 30, "rotation": 0, "origin": [0, 0], "region": [0, 0, 40, 30],
            "box": [0, 0, 40, 30]}
    payload = bytes(40 * 30 * 4)
    image = {"at": 1, "shown": 0, "format": 87, "color": None, "boxes": [[0, 0, 40, 30]], "bytes": len(payload),
             "dirty": [[0, 0, 40, 30]], "moves": [], "coalesced": False, "updates": 1, "step": 1,
             "protected": False, "cursor": {"visible": True, "position": [0, 0], "shape": "AAAA",
                                            "about": [1, 8, 8, 1, 0, 0]}}
    played = 0
    names = [("size", name) for name in size] + [("image", name) for name in image]
    for (which, name), wrong in itertools.product(names, WRONG):
        file = File(path)
        file.chunk(module._SIZE, {**size, name: wrong} if which == "size" else size)
        file.chunk(module._IMAGE, {**image, name: wrong} if which == "image" else image, payload)
        file.close(3)
        read_all(path)
        for realtime in (False, True):
            try:
                camera = rapidshot.create(source=Recording(path, realtime), timeout_ms=1)
            except (RapidShotError, rapidshot.RapidshotError):
                continue
            try:
                for _ in range(4):
                    frame = camera.grab()
                    played += frame is not None
                    if hasattr(frame, "release"):
                        frame.release()
                assert "Unexpected" not in camera.last_capture_error, (which, name, wrong, camera.last_capture_error)
            finally:
                camera.release()
    assert played > 50


@pytest.mark.parametrize("about, payload", [
    (b"[1]", b""), (b"{", b""), (b"\xff", b""), (b"[" * 100_000, b""),
], ids=["a list", "half", "no text", "very deep"])      # Python 3.9 cannot take the last one as a name
def test_a_description_that_is_none(path, about, payload):
    file = File(path)
    file.chunk(module._IMAGE, about, payload)
    with pytest.raises(RapidShotError):
        list(Recording(file.close(1)).images())


def test_a_bomb_is_not_unpacked(path):
    file = File(path)
    bomb = zlib.compress(bytes(200_000_000), 9)
    file.chunk(module._IMAGE, {"at": 1, "format": 87, "boxes": [[0, 0, 40, 30]], "bytes": 4800, "packed": True}, bomb)
    file.close(1)
    import tracemalloc
    tracemalloc.start()
    try:
        with pytest.raises(RapidShotError, match="more or fewer"):
            list(Recording(path).images())
        assert tracemalloc.get_traced_memory()[1] < 5_000_000
    finally:
        tracemalloc.stop()


def test_what_is_no_recording(path, tmp_path):
    with pytest.raises(FileNotFoundError):
        rapidshot.create(source=Recording(path))
    for data, message in ((b"", "not a RapidShot recording"), (b"RIFF1234567890", "not a RapidShot recording"),
                          (module._START.pack(module._MAGIC, 2), "version 2"),
                          (module._START.pack(module._MAGIC, 1), "holds no image")):
        with open(path, "wb") as file:
            file.write(data)
        with pytest.raises(RapidShotError, match=message):
            module._Player(Recording(path))
    import os
    os.remove(path)     # and none of them is still open


@pytest.mark.old_form
def test_unknown_chunks_are_skipped(path, play):
    file = File(path)
    file.chunk(b"NEWS", {"at": 0, "what": "ever"}, b"123")
    file.image(1, 7)
    file.chunk(b"NEWS", {}, b"")
    camera = play(file.close(2), output_color="BGRA")
    assert [image[0, 0, 0] for image in until_the_end(camera)] == [7]
    assert read_all(path) == 1


# -- as a source ------------------------------------------------------------------------

def test_what_cannot_be_asked_of_a_recording(path, play):
    camera = play(three_images(path))
    assert camera.source == Recording(path) and camera.backend == "dxgi"
    for get in (camera.grab, camera.grab_frame):
        with pytest.raises(ValueError, match="plays a recording"):
            get(now=True)
    for options in ({"cursor": True}, {"border": True}, {"client_area": True}, {"backend": "wgc"}, {"device_idx": 1},
                    {"output_idx": 1}, {"prefer_integrated": True}):
        with pytest.raises(rapidshot.ConfigurationError, match=next(iter(options))):
            rapidshot.create(source=Recording(path), **options)
    with pytest.raises(rapidshot.ConfigurationError, match="color"):
        rapidshot.create(source=Recording(path), output_color="CMYK")


def test_two_cameras_play_one_file(path, play):
    one, two = play(three_images(path), output_color="BGRA"), play(path, output_color="BGRA")
    assert one is not two
    assert [take(one)[0, 0, 0], take(one)[0, 0, 0], take(two)[0, 0, 0]] == [1, 2, 1]


def test_without_a_display(path, play, monkeypatch):
    play(three_images(path))

    def none():
        raise rapidshot.HeadlessError("no display")

    monkeypatch.setattr(rapidshot, "get_factory", none)
    camera = rapidshot.create(source=Recording(path), output_color="BGRA")
    try:
        assert take(camera)[0, 0, 0] == 1
    finally:
        camera.release()


@pytest.mark.old_form
def test_every_way_to_capture(path, play):
    """Tiles, views, GPU frames, streams: all get the same pixels."""
    rng = np.random.default_rng(5)
    file, images = File(path, 300, 200), []
    for number in range(8):
        images.append(rng.integers(0, 256, (200, 300, 4), np.uint8))
        file.image(number, pixels=images[-1])
    file.close(9)

    def tiles(camera):
        frame = camera.grab_tiles()
        if frame is None:
            return None
        with frame:
            return frame.materialize()

    def view(camera):
        view = camera.grab_view()
        if view is None:
            return None
        with view:
            return view.pixels.copy()

    assert same(until_the_end(play(path, output_color="BGRA"), tiles), images)
    assert same(until_the_end(play(path), view), images)
    camera = play(path, output_color="BGRA")
    camera.start(target_fps=0, policy="block")
    got = []
    for _ in images:
        got.append(np.array(camera.get_next_frame()))
    camera.stop()
    assert same(got, images)
    # Recorded again, it is the same recording.
    camera = play(path)
    with camera.record(path + "2"):
        until_the_end(camera)
    assert same([image.pixels for image in Recording(path + "2").images()], images)


@pytest.mark.old_form
def test_on_the_gpu(path, play):
    """The first picture must not be black: nothing waits for an upload by itself."""
    rng = np.random.default_rng(6)
    file, images = File(path, 640, 480), []
    for number in range(6):
        images.append(rng.integers(0, 256, (480, 640, 4), np.uint8))
        file.image(number, pixels=images[-1])
    camera = play(file.close(9))
    if rapidshot.GpuConverter is None:
        pytest.skip("needs the native extension")
    converter, got = None, []
    while (frame := camera.grab_frame()) is not None:
        with frame:
            try:
                converter = converter or rapidshot.GpuConverter(frame, (640, 480), dtype="uint8", layout="nhwc")
            except RuntimeError as error:
                if "shareable" in str(error):
                    raise
                pytest.skip(str(error))
            got.append(converter.process(frame).numpy().reshape(480, 640, 4)[..., :3])
    assert same(got, [image[..., :3] for image in images])


# -- a real screen ------------------------------------------------------------------------

@pytest.mark.old_form
def test_live_a_recording_of_this_screen(path, tk_root):
    import tkinter as tk

    window = tk.Toplevel(tk_root)
    window.overrideredirect(True)
    window.attributes("-topmost", True)
    window.geometry("300x200+100+100")
    try:
        try:
            camera = rapidshot.create(output_color="BGRA")
        except Exception as error:  # noqa: BLE001
            pytest.skip(f"cannot capture here: {error}")
        got = []
        try:
            with camera.record(path) as recorder:
                for number in range(40):
                    window.config(bg=f"#{number * 99991 % 0xffffff:06x}")
                    tk_root.update()
                    image = take(camera)
                    if image is not None:
                        got.append(image)
        finally:
            camera.release()
        assert len(got) > 5 and recorder.images == len(got) and not recorder.images_missed
        assert same([image.pixels for image in Recording(path).images()], got)
        camera = rapidshot.create(source=Recording(path), output_color="BGRA")
        try:
            assert same(until_the_end(camera), got)
        finally:
            camera.release()
    finally:
        window.destroy()
        tk_root.update()
