"""examples/detect_read_record.py: what it does without a model, OCR or an encoder."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or not hasattr(native.require().GpuConverter12, "changed"),
    reason="native extension not built, or without change detection")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import detect_read_record as example  # noqa: E402


class Tensor:
    def to_screen(self, boxes):
        return np.asarray(boxes) * 2


def test_boxes_of_one_thing_are_one_box():
    output = np.zeros((1, 84, 5))
    #                       x    y   w   h  class score
    for i, (x, y, w, h, kind, score) in enumerate([(100, 100, 40, 40, 3, .7), (104, 98, 40, 42, 3, .9),
                                                   (100, 100, 40, 40, 5, .6), (300, 300, 20, 20, 3, .8),
                                                   (400, 400, 20, 20, 3, .4)]):
        output[0, :4, i], output[0, 4 + kind, i] = (x, y, w, h), score
    found = example.best_boxes(output, Tensor())
    assert [(kind, round(score, 1)) for kind, score, _ in found] == [(3, .9), (3, .8), (5, .6)]
    assert found[1][2].tolist() == [580, 580, 620, 620]


def run(tmp_path, **options):
    try:
        rapidshot.create().release()
    except Exception as error:      # noqa: BLE001 - no display, as on CI
        pytest.skip(f"capture unavailable: {error}")
    path = tmp_path / "screen.h264"
    return (*example.main(1.5, video=str(path), quiet=True, **options), path)


def test_it_runs_with_nothing_else_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(example, "find_ocr", lambda: None)
    counts, problems, path = run(tmp_path)
    assert set(problems) <= {"record"}      # a GPU without an encoder
    assert counts["detect"] >= 1 and counts["read"] >= 1
    if not problems:
        assert counts["record"] >= 1 and path.read_bytes()[:3] in (b"\0\0\0", b"\0\0\1")


def test_a_consumer_that_fails_does_not_end_the_others(tmp_path, monkeypatch):
    def fail(video, path, say):
        raise rapidshot.EncoderUnavailable("no encoder here")
    monkeypatch.setattr(example, "record", fail)
    counts, problems, _ = run(tmp_path)
    assert list(problems) == ["record"]
    assert counts["detect"] >= 1 and counts["read"] >= 1 and counts["record"] == 0
