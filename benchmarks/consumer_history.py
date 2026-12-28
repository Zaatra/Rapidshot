"""What it costs to give several consumers of one capture their own change maps.

Each update goes through the real history behind ``grab_tiles()``. Four readers
then take the newest frame, each at its own pace, and every strategy answers the
same question for them: which tiles differ from the last frame *you* took?

own copy   each reader keeps its own image and compares all of it. What a program
           has to do today.
pages      readers share the tile snapshots; a page that is the same object is
           skipped, the rest are copied out and compared (ROADMAP § 7.7).
merged     the published change lists are joined, nothing compared. Cheapest, but
           it also reports tiles that changed and changed back.
steps      ``rapidshot/_consumers.py``: only tiles that changed at least twice are
           compared, in place, and readers at the same frame share the answer.

Every exact answer is checked against the others. Times are of the readers only,
in milliseconds per published frame for all four together; ``capture`` is what
the shared history itself costs, for scale. Synthetic images, no display needed.

    python benchmarks/consumer_history.py [--seconds 1.0] [--out result.json]
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rapidshot._consumers import ConsumerHistory  # noqa: E402
from rapidshot.changes import _page_bytes, _rectangles, _TiledHistory  # noqa: E402
from rapidshot.identity import FrameId  # noqa: E402

SIZES = {"1080p": (1920, 1080), "4K": (3840, 2160)}
PACES = {"in step": (1, 1, 1, 1), "mixed": (1, 2, 5, 17)}


def content(kind, width, height):
    """Images to cycle through, and the rectangles that differ between neighbours.

    Seven of them, so that no reader's pace meets the same image every time.
    """
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
    if kind == "dense":         # a video: every pixel, every frame
        images = [base] + [rng.integers(0, 256, base.shape, dtype=np.uint8) for _ in range(6)]
        return images, [(0, 0, width, height)]
    if kind == "dense, small":  # the whole screen redrawn, one line of each tile different
        images = [base.copy() for _ in range(7)]
        for n, image in enumerate(images):
            image[60::128] = n
        return images, [(0, 0, width, height)]
    if kind == "flicker":       # the whole screen alternates: every change is undone
        return [base, base ^ 255], [(0, 0, width, height)]
    rects = [(0, 0, 90, 30), (width // 2, height // 2, width // 2 + 200, height // 2 + 60)]
    images = [base.copy() for _ in range(7 if kind == "sparse" else 2)]
    for n, image in enumerate(images):
        for left, top, right, bottom in rects:
            image[top:bottom, left:right] = n
    return images, rects        # "caret" alternates between two images


class OwnCopy:
    def __init__(self, count):
        self.images = [None] * count

    def publish(self, frame, image):
        self.image = image

    def read(self, i):
        old, new = self.images[i], self.image
        rects = _rectangles(new.shape[1], new.shape[0])
        if old is None:
            self.images[i] = new.copy()
            return tuple(range(len(rects)))
        changed = []
        for index, (left, top, right, bottom) in enumerate(rects):
            before, after = old[top:bottom, left:right], new[top:bottom, left:right]
            if before.tobytes() != after.tobytes():
                before[...] = after
                changed.append(index)
        return tuple(changed)


class Pages:
    def __init__(self, count):
        self.bases = [None] * count

    def publish(self, frame, image):
        self.pages, self.rects = frame._pages, _rectangles(*frame.changes.size)

    def read(self, i):
        base, self.bases[i] = self.bases[i], self.pages
        if base is None:
            return tuple(range(len(self.rects)))
        return tuple(index for index, (old, new) in enumerate(zip(base, self.pages))
                     if old is not new and _page_bytes(old, self.rects[index]) != _page_bytes(new, self.rects[index]))


class Merged:
    def __init__(self, count):
        self.pending = [set() for _ in range(count)]

    def publish(self, frame, image):
        for pending in self.pending:
            pending.update(frame.changes.indices)

    def read(self, i):
        changed, self.pending[i] = tuple(sorted(self.pending[i])), set()
        return changed


class Steps:
    def __init__(self, count):
        self.history = ConsumerHistory()
        self.readers = [self.history.reader() for _ in range(count)]

    def publish(self, frame, image):
        self.history.publish(frame)

    def read(self, i):
        frame = self.readers[i].take()
        self.readers[i].finish(frame)
        return frame.changes.indices


STRATEGIES = {"own copy": OwnCopy, "pages": Pages, "merged": Merged, "steps": Steps}


def run(kind, size, paces, seconds, spares):
    width, height = size
    images, dirty = content(kind, width, height)
    source = _TiledHistory()
    source.expect_holders(spares)
    strategies = {name: make(len(paces)) for name, make in STRATEGIES.items()}
    times = {name: [] for name in STRATEGIES}
    capture, extra, reported = [], 0, 0
    clock, updates = time.perf_counter, 0
    # Whole cycles of 170 frames, so that every pace is weighed fairly.
    end = clock() + seconds
    while updates < 34 or (clock() < end and updates < 340):
        image = images[updates % len(images)]
        updates += 1
        started = clock()
        plan = source.plan(source=1, serial=updates, region=(0, 0, width, height), output_size=size,
                           dirty_rects=dirty, move_rects=[], accumulated_frames=1,
                           frame_id=FrameId(1, updates, 0, updates))
        frame = source.update(plan, lambda index, r: image[r[1]:r[3], r[0]:r[2]], pixels=image)
        capture.append(clock() - started)
        due = [i for i, pace in enumerate(paces) if updates % pace == 0]
        answers = {}
        # Rotated, so that no strategy always finds the images in the cache.
        names = list(STRATEGIES)
        names = names[updates % 4:] + names[:updates % 4]
        for name in names:
            strategy = strategies[name]
            started = clock()
            strategy.publish(frame, image)
            answers[name] = [strategy.read(i) for i in due]
            times[name].append(clock() - started)
        assert answers["own copy"] == answers["pages"] == answers["steps"], "the exact strategies disagree"
        for exact, loose in zip(answers["steps"], answers["merged"]):
            if updates > max(paces):
                assert set(exact) <= set(loose)
                extra += len(loose) - len(exact)
                reported += len(loose)
        frame.release()
    skip = max(paces) + 3           # first reads, and the history settling on whole frames

    def summary(values):
        values = np.array(values[skip:]) * 1000
        return {"mean": float(values.mean()), "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95))}

    return {"content": kind, "updates": updates, "capture": summary(capture),
            "readers": {name: summary(values) for name, values in times.items()},
            "merged_false_share": extra / reported if reported else 0.0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=2.5, help="for each of the 20 cases")
    parser.add_argument("--spares", type=int, default=4, help="frames kept for reuse beyond the usual one")
    parser.add_argument("--only", help="one content, for a longer look")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args(argv)
    results = []
    print(f"{'':30}{'capture':>9}" + "".join(f"{name:>18}" for name in STRATEGIES) + "   merged, false")
    print(f"{'ms, mean and (p95)':30}{'':9}" + f"{'':>18}" * len(STRATEGIES))
    for label, size in SIZES.items():
        for kind in ("sparse", "caret", "dense", "dense, small", "flicker"):
            if options.only not in (None, kind):
                continue
            for pace, paces in PACES.items():
                result = dict(run(kind, size, paces, options.seconds, options.spares), size=label, pace=pace)
                results.append(result)
                cells = "".join(f"{r['mean']:>9.3f} ({r['p95']:.3f})".rjust(18) for r in result["readers"].values())
                print(f"{label + ' ' + kind + ', ' + pace:30}{result['capture']['mean']:>9.3f}{cells}"
                      f"{result['merged_false_share']:>12.0%}", flush=True)
    if options.out:
        options.out.write_text(json.dumps({
            "what": "readers' time per published frame, 4 readers, ms", "python": platform.python_version(),
            "numpy": np.__version__, "spares": options.spares, "processor": platform.processor(), "results": results}, indent=1) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
