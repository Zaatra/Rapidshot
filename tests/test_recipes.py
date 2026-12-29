"""The recipes in examples/, on a replayed screen."""
import importlib.util
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from _replay import Timeline, as_desktop, replay, wait_until  # noqa: E402,F401


def recipe(name):
    path = Path(__file__).resolve().parent.parent / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# read_changed_text.py
# --------------------------------------------------------------------------

#: Two fields in one tile, one across a tile border, one far away.
FIELDS = {"name": (10, 10, 60, 30), "price": (70, 10, 120, 30), "total": (100, 40, 160, 60),
          "status": (200, 250, 300, 280)}


class Texts:
    """An OCR engine that reads pixels, and what was reported."""

    def __init__(self):
        self.read, self.reported, self.fail = 0, [], 0

    def recognise(self, image):
        self.read += 1
        if self.fail:
            self.fail -= 1
            raise OSError("the engine is busy")
        return image.tobytes()

    def on_text(self, name, text):
        self.reported.append((name, text))

    @property
    def names(self):
        return [name for name, _ in self.reported]


def shown(player, box):
    image = as_desktop(player.timeline.on_screen(player.now).image, 0)
    return image[box[1]:box[3], box[0]:box[2]].tobytes()


@pytest.fixture
def reading(replay):  # noqa: F811
    def make(timeline):
        camera, player = replay(timeline)
        texts = Texts()
        player.start(tiles=True)
        texts.subscription = recipe("read_changed_text").read_fields(
            camera, FIELDS, texts.recognise, texts.on_text, max_rate=None)
        player.play_to(50)
        assert wait_until(lambda: len(texts.reported) == 4)
        assert dict(texts.reported) == {name: shown(player, box) for name, box in FIELDS.items()}
        texts.reported.clear()
        texts.read = 0
        return player, texts
    return make


def test_only_the_field_that_changed_is_read(reading):
    timeline = Timeline()
    timeline.draw(100, (20, 15, 30, 20))                # name
    timeline.draw(200, (60, 10, 70, 30))                # exactly between two of them
    timeline.draw(300, (0, 100, 320, 200))              # below them
    timeline.draw(400, (110, 20, 111, 50))              # price and total
    player, texts = reading(timeline)
    for at, names in ((150, ["name"]), (250, []), (350, []), (450, ["price", "total"])):
        player.play_to(at)
        assert wait_until(lambda: len(texts.reported) >= len(names))
        threading.Event().wait(0.05)
        assert texts.names == names and texts.read == len(names)
        assert all(text == shown(player, FIELDS[name]) for name, text in texts.reported)
        texts.reported.clear()
        texts.read = 0


def test_a_field_is_read_again_after_the_engine_failed(reading, caplog):
    timeline = Timeline()
    timeline.draw(100, (20, 15, 30, 20))
    timeline.draw(200, (210, 255, 220, 260))
    player, texts = reading(timeline)
    texts.fail = 1
    player.play_to(150)
    assert wait_until(lambda: "engine is busy" in caplog.text)
    player.play_to(250)
    assert wait_until(lambda: texts.names == ["name", "status"])


# --------------------------------------------------------------------------
# wait_until_it_appears.py
# --------------------------------------------------------------------------

DIALOG = (90, 120, 210, 200)
BUTTON = (150, 170, 190, 190)


def with_a_dialog():
    """Noise at 100, the dialog at 200, gone at 300. And a picture of its button."""
    timeline = Timeline()
    timeline.draw(100, (0, 0, 50, 50))
    before = timeline.image
    image = before.copy()
    image[DIALOG[1]:DIALOG[3], DIALOG[0]:DIALOG[2]] = 240
    image[BUTTON[1]:BUTTON[3], BUTTON[0]:BUTTON[2]] = (200, 120, 0, 255)
    image[BUTTON[1] + 5:BUTTON[3] - 5, BUTTON[0] + 15:BUTTON[2] - 10] = 255
    timeline.show(200, image, [DIALOG])
    timeline.show(300, before, [DIALOG])
    return timeline, image[BUTTON[1] - 3:BUTTON[3] + 3, BUTTON[0] - 3:BUTTON[2] + 3].copy()


def waiting(camera, picture, **options):
    """wait_until() on a thread: (thread, results)."""
    module, results = recipe("wait_until_it_appears"), []
    thread = threading.Thread(target=lambda: results.append(
        module.wait_until(camera, lambda image: module.find(image, picture), **options)))
    thread.start()
    return thread, results


@pytest.mark.parametrize("region, place", [(None, (147, 167)), ((50, 60, 250, 260), (97, 107))])
def test_it_waits_for_the_dialog(replay, region, place):  # noqa: F811
    timeline, picture = with_a_dialog()
    camera, player = replay(timeline)
    player.start(tiles=True)
    player.play_to(50)
    thread, results = waiting(camera, picture, region=region)
    player.play_to(150)
    thread.join(0.1)
    assert thread.is_alive() and not results
    started = time.perf_counter()
    player.play_to(250)
    thread.join(5)
    assert results == [place] and time.perf_counter() - started < 1
    assert len(camera._tile_stream._readers) == 1
    assert camera._tile_lease_slots.pages_in_hand() == []


def test_a_dialog_that_is_there_already(replay):  # noqa: F811
    timeline, picture = with_a_dialog()
    camera, player = replay(timeline)
    player.start(tiles=True)
    player.play_to(250)
    thread, results = waiting(camera, picture)
    thread.join(5)
    assert results == [(147, 167)]


def test_it_gives_up_in_time(replay):  # noqa: F811
    timeline, picture = with_a_dialog()
    camera, player = replay(timeline)
    player.start(tiles=True)
    player.play_to(50)
    started = time.perf_counter()
    thread, results = waiting(camera, picture, timeout=0.2)
    thread.join(5)
    assert results == [None] and 0.15 < time.perf_counter() - started < 0.9


def test_find():
    find, rng = recipe("wait_until_it_appears").find, np.random.default_rng(3)
    image = np.zeros((60, 90, 4), np.uint8)
    picture = np.zeros((7, 9, 4), np.uint8)
    assert find(image, picture) == (0, 0)
    picture[3, 4] = 200, 10, 10, 255
    assert find(image, picture) is None
    for left, top in ((0, 0), (81, 53), (40, 20)):
        image[:] = rng.integers(0, 3, image.shape) * 5
        image[top:top + 7, left:left + 9, :3] = picture[:, :, :3]       # whatever the alpha
        assert find(image, picture) == (left, top)
    assert find(image[:5], picture) is None and find(image[:, :5], picture) is None
