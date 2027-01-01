"""Random screen updates against an independent pixel scan.

The hand-written tests in test_exact_tiles.py check the cases somebody thought
of. This one looks for the ones nobody did. Each sequence is a random display
with a random crop, fed update by update to both change histories. After every
update the change map, the tight rectangles, the stored pixels and the stated
fallback reason must equal what a plain scan of the two images says.

A sequence depends only on the seed and its own number, so a failure names the
two values that reproduce it. A longer hunt than CI runs:

    RAPIDSHOT_FUZZ_CASES=500000 RAPIDSHOT_FUZZ_SEED=7 python -m pytest tests/test_change_map_fuzz.py
"""

from collections import Counter
import os

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from rapidshot.changes import _ChangeHistory, _TiledHistory  # noqa: E402
from _replay import FakeDuplicator, pipeline  # noqa: E402,F401
from test_tiled_capture import tiled_pipeline  # noqa: E402,F401

CASES = int(os.environ.get("RAPIDSHOT_FUZZ_CASES", 10_000))
SEED = int(os.environ.get("RAPIDSHOT_FUZZ_SEED", 29))
STEPS = 40          # updates in one sequence
TILE = 128          # stated here rather than imported: it is part of the contract
JUNK = 0xAD         # what staging memory holds where nothing was copied


# --------------------------------------------------------------------------
# what a correct answer is, worked out without rapidshot.changes
# --------------------------------------------------------------------------

def tile_grid(width, height):
    return [(x, y, min(x + TILE, width), min(y + TILE, height))
            for y in range(0, height, TILE) for x in range(0, width, TILE)]


def scan(before, after):
    """{tile: bounding box of its differing pixels}, from a full comparison."""
    differs = np.any(before != after, axis=2)
    found = {}
    for index, (left, top, right, bottom) in enumerate(tile_grid(after.shape[1], after.shape[0])):
        ys, xs = np.nonzero(differs[top:bottom, left:right])
        if len(ys):
            found[index] = (left + int(xs.min()), top + int(ys.min()),
                            left + int(xs.max()) + 1, top + int(ys.max()) + 1)
    return found


def touched_tiles(rects, region, size):
    """The tiles of a crop that hold at least one pixel of the given rectangles."""
    left, top, right, bottom = region
    painted = np.zeros((size[1], size[0]), dtype=bool)
    for x0, y0, x1, y1 in rects:
        painted[y0:y1, x0:x1] = True
    painted = painted[top:bottom, left:right]
    return {index for index, (x0, y0, x1, y1) in enumerate(tile_grid(right - left, bottom - top))
            if painted[y0:y1, x0:x1].any()}


# --------------------------------------------------------------------------
# a random display
# --------------------------------------------------------------------------

def random_length(rng):
    """Mostly around tile boundaries, where the arithmetic can be off by one."""
    if rng.random() < 0.6:
        return max(1, TILE * int(rng.integers(0, 4)) + int(rng.integers(-2, 3)))
    return int(rng.integers(1, 400))


class Screen:
    """A display that changes at random and says truthfully where it did."""

    def __init__(self, rng):
        self.rng = rng
        self.resize()

    def resize(self):
        self.size = random_length(self.rng), random_length(self.rng)
        self.image = self.noise(self.size[1], self.size[0])
        self.older = self.image.copy()
        self.crop()

    def crop(self):
        width, height = self.size
        if self.rng.random() < 0.5:
            self.region = 0, 0, width, height
            return
        left, top = int(self.rng.integers(width)), int(self.rng.integers(height))
        self.region = (left, top, int(self.rng.integers(left, width)) + 1, int(self.rng.integers(top, height)) + 1)

    def slide(self):
        """Move the crop and keep its size: other pixels in the same tile grid."""
        left, top, right, bottom = self.region
        width, height = right - left, bottom - top
        left = int(self.rng.integers(self.size[0] - width + 1))
        top = int(self.rng.integers(self.size[1] - height + 1))
        self.region = left, top, left + width, top + height

    def noise(self, height, width):
        return self.rng.integers(0, 256, (height, width, 4), dtype=np.uint8)

    def visible(self):
        left, top, right, bottom = self.region
        return self.image[top:bottom, left:right].copy()

    def _point(self):
        """A pixel anywhere, on a tile corner of the crop, or on the last row or column."""
        points = []
        for low, high, limit in zip(self.region[:2], self.region[2:], self.size):
            place = self.rng.integers(4)
            if place == 0:
                value = low + TILE * int(self.rng.integers(0, 4)) + int(self.rng.integers(-1, 2))
            elif place == 1:
                value = high - 1
            else:
                value = int(self.rng.integers(limit))
            points.append(min(max(value, 0), limit - 1))
        return points

    def _rectangle(self, largest):
        x, y = self._point()
        return (x, y, min(x + int(self.rng.integers(1, largest + 1)), self.size[0]),
                min(y + int(self.rng.integers(1, largest + 1)), self.size[1]))

    def edit(self, busy=False):
        """Change some pixels, or none, and return rectangles which cover them all."""
        rng, (width, height) = self.rng, self.size
        kind = "flood" if busy else rng.choice(
            ["pixel", "pixel", "alpha", "scatter", "block", "block", "restore", "rewrite", "row", "flood"])
        if kind in ("pixel", "alpha"):
            x, y = self._point()
            channel = 3 if kind == "alpha" else int(rng.integers(4))
            self.image[y, x, channel] ^= 1 << int(rng.integers(8))
            return [(x, y, x + 1, y + 1)]
        if kind == "scatter":
            points = [self._point() for _ in range(int(rng.integers(2, 30)))]
            for x, y in points:
                self.image[y, x, int(rng.integers(4))] ^= 1 << int(rng.integers(8))
            if rng.random() < 0.5:
                return [(x, y, x + 1, y + 1) for x, y in points]
            xs, ys = zip(*points)
            return [(min(xs), min(ys), max(xs) + 1, max(ys) + 1)]
        if kind == "row":
            _, y = self._point()
            self.image[y, :, int(rng.integers(4))] ^= 1
            return [(0, y, width, y + 1)]
        if kind == "flood":
            # Most of the screen, but often not all of it, and not every pixel.
            cut = int(height * rng.choice([0.0, 0.0, 0.2, 0.4]))
            area = self.image[cut:]
            if rng.random() < 0.5:
                area[...] = self.noise(*area.shape[:2])
            else:
                area[rng.random(area.shape[:2]) < rng.choice([0.0005, 0.01, 1.0])] ^= 1
            return [(0, cut, width, height)]
        left, top, right, bottom = rect = self._rectangle(200)
        area = self.image[top:bottom, left:right]
        if kind == "block":
            area[...] = self.noise(bottom - top, right - left) if rng.random() < 0.5 else rng.integers(0, 256, 4)
        elif kind == "restore":
            area[...] = self.older[top:bottom, left:right]
        return [rect]      # "rewrite" drew the same pixels again

    def widen(self, rects):
        """The same hint, less precise, as the compositor often reports it."""
        grown = []
        for left, top, right, bottom in rects:
            by = int(self.rng.integers(0, 150))
            grown.append((max(left - by, 0), max(top - by, 0),
                          min(right + by, self.size[0]), min(bottom + by, self.size[1])))
        return grown


# --------------------------------------------------------------------------
# the two histories
# --------------------------------------------------------------------------

def check(changes, before, after, *, tight, known=None):
    """Compare a change map with the scan. `known` limits it to the hinted tiles."""
    height, width = after.shape[:2]
    grid = tile_grid(width, height)
    if before is None:
        expected = dict(enumerate(grid))
        assert changes.reason in ("initial", "reset")
        assert changes.fallback_reason == "baseline"
    else:
        expected = scan(before, after)
        if known is not None:
            expected = {index: box for index, box in expected.items() if index in known}
        assert changes.reason == ("changed" if expected else "identical")
    assert changes.indices == tuple(expected)
    assert changes.rectangles == tuple(grid[index] for index in expected)
    assert changes.size == (width, height)
    assert changes.tight_rectangles == (tuple(expected.values()) if tight else None)


class WholeImages:
    """Drives the history behind grab_with_changes()."""

    def __init__(self):
        self.history = _ChangeHistory()
        self.before = None

    def update(self, image, metadata, tight, fallback):
        pixels = image.copy()
        changes = self.history.update(pixels, tight_rectangles=tight, **metadata)
        pixels[...] = JUNK      # the caller owns this array and may write to it
        check(changes, self.before, image, tight=tight)
        if self.before is not None:
            assert changes.fallback_reason == fallback
        self.before = image


class Tiles:
    """Drives the history behind grab_tiles(), as capture.py does."""

    def __init__(self, rng, audit_every=0):
        self.history = _TiledHistory()
        self.audit_every = audit_every
        self.rng = rng
        self.stored = None      # the pixels this history has been shown
        self.leases = []
        self.guided = 0
        self.routes = Counter()

    def update(self, image, metadata, tight, fallback, *, honest=True):
        plan = self.history.plan(audit_every=self.audit_every, **metadata)
        initial = self.stored is None
        hinted = None
        if initial:
            self.guided, fallback = 0, "baseline"
        elif fallback is None:
            hinted = touched_tiles(metadata["dirty_rects"], metadata["region"], metadata["output_size"])
            if self.audit_every:
                self.guided += 1
                if self.guided == self.audit_every:
                    self.guided, hinted, fallback = 0, None, "periodic_audit"
        assert set(plan.read_indices) == (set(range(len(plan.rectangles))) if hinted is None else hinted)

        staged = np.full_like(image, JUNK)
        for index in plan.read_indices:
            left, top, right, bottom = plan.rectangles[index]
            staged[top:bottom, left:right] = image[top:bottom, left:right]

        def read_tile(index, rect):
            assert index in plan.read_indices, "read a tile that was never staged"
            left, top, right, bottom = rect
            return staged[top:bottom, left:right]

        if plan.read_indices and self.rng.random() < 0.05:
            self._fail_once(plan, read_tile, tight)

        route = Counter()
        whole = self.history._update_whole
        self.history._update_whole = lambda *args: route.update(busy=1) or whole(*args)
        try:
            frame = self.history.update(plan, read_tile, tight_rectangles=tight, pixels=staged)
        finally:
            del self.history._update_whole
        staged[...] = JUNK      # the staging surface is reused by the next frame
        self.routes.update(route or ["tiles"])
        self.routes[fallback] += 1

        check(frame.changes, self.stored, image, tight=tight, known=hinted)
        if honest:
            assert frame.changes.fallback_reason == fallback
        stored = image.copy()
        if hinted is not None:
            stored = self.stored.copy()
            for index in hinted:
                left, top, right, bottom = plan.rectangles[index]
                stored[top:bottom, left:right] = image[top:bottom, left:right]
        self.stored = stored
        if honest:
            assert np.array_equal(stored, image)
        assert np.array_equal(frame.materialize(), stored)
        for tile, (left, top, right, bottom) in zip(frame.tiles, frame.changes.rectangles):
            assert np.array_equal(tile, stored[top:bottom, left:right])
        self._keep(frame, stored)
        return frame.changes

    def _fail_once(self, plan, read_tile, tight):
        """A readback that fails part-way must leave the baseline as it was."""
        fails_at = int(self.rng.choice(plan.read_indices))

        def broken(index, rect):
            if index == fails_at:
                raise OSError("lost the device")
            return read_tile(index, rect)

        with pytest.raises(OSError):
            self.history.update(plan, broken, tight_rectangles=tight)
        self.routes["failed read"] += 1

    def _keep(self, frame, pixels):
        """Hold a few old frames, and tile views of released ones, and recheck them."""
        rects = frame.changes.rectangles
        views = frame.tiles
        if self.rng.random() < 0.5:
            frame.release()
        self.leases.append((frame, views, rects, pixels))
        if len(self.leases) > 3:
            frame, views, rects, pixels = self.leases.pop(int(self.rng.integers(3)))
            if not frame.released:
                assert np.array_equal(frame.materialize(), pixels)
            for view, (left, top, right, bottom) in zip(views, rects):
                assert np.array_equal(view, pixels[top:bottom, left:right])
            frame.release()


# --------------------------------------------------------------------------
# sequences
# --------------------------------------------------------------------------

UNUSABLE = ["frame_gap", "accumulated_frames", "metadata_unavailable", "move_rects",
            "empty_dirty_rects", "invalid_dirty_rects"]


def unusable_metadata(rng, reason, metadata, size):
    """Metadata which must not be believed. What it says about the pixels is wrong."""
    metadata["dirty_rects"] = [(0, 0, 1, 1)]
    if reason == "frame_gap":
        metadata["serial"] += int(rng.integers(1, 5))
    elif reason == "accumulated_frames":
        metadata["accumulated_frames"] = int(rng.choice([0, 2, 7]))
    elif reason == "metadata_unavailable":
        metadata[str(rng.choice(["dirty_rects", "move_rects"]))] = None
    elif reason == "move_rects":
        metadata["move_rects"] = [(0, 0, 0, 0, 1, 1)]
    elif reason == "empty_dirty_rects":
        metadata["dirty_rects"] = []
    else:
        width, height = size
        metadata["dirty_rects"].append(
            [(-1, 0, 1, 1), (0, 0, width + 1, 1), (0, 0, 1, height + 1), (0, 0, 0, 1), (0, 0, 1), 3][rng.integers(6)])


def run_sequence(number, seen):
    rng = np.random.default_rng([SEED, number])
    screen = Screen(rng)
    whole, tiles = WholeImages(), Tiles(rng, audit_every=int(rng.choice([0, 0, 1, 2, 5])))
    source, serial, rotation, busy = 1, 1, 0, False
    for step in range(STEPS):
        if rng.random() < 0.15:
            busy = not busy
        if rng.random() < 0.1:
            screen.older = screen.image.copy()
        reset = str(rng.choice(["source", "region", "size", "rotation"])) if rng.random() < 0.04 else None
        if reset == "source":
            source += 1
        elif reset == "region":
            old = screen.region
            screen.slide() if rng.random() < 0.5 else screen.crop()
            reset = None if screen.region == old else reset
        elif reset == "size":
            old = screen.size, screen.region
            screen.resize()
            reset = None if (screen.size, screen.region) == old else reset
            if reset is None:
                source, reset = source + 1, "source"
        elif reset == "rotation":
            rotation = 0 if rotation else int(rng.choice([90, 180, 270]))
        if reset:
            whole.before = tiles.stored = None
            seen[f"reset: {reset}"] += 1

        serial += 1
        dirty = screen.edit(busy)
        for _ in range(int(rng.integers(0, 3))):
            dirty += screen.edit()
        metadata = dict(source=source, serial=serial, region=screen.region, output_size=screen.size,
                        dirty_rects=screen.widen(dirty) if rng.random() < 0.3 else dirty,
                        move_rects=[], accumulated_frames=1, rotation=rotation)
        fallback = None
        if rng.random() < 0.2:
            fallback = str(rng.choice(UNUSABLE))
            unusable_metadata(rng, fallback, metadata, screen.size)
            serial = metadata["serial"]
        if rotation:
            fallback = "rotation"
        image, tight = screen.visible(), bool(rng.integers(2))
        try:
            whole.update(image, metadata, tight, fallback)
            tiles.update(image, metadata, tight, fallback)
        except Exception as problem:
            raise AssertionError(f"RAPIDSHOT_FUZZ_SEED={SEED}, sequence {number}, step {step}: "
                                 f"{screen.size} cropped to {screen.region}, {metadata}") from problem
    assert tiles.history.audit_stats.missed_tiles == 0
    seen.update(tiles.routes)


def test_random_updates_match_a_full_pixel_scan():
    seen = Counter()
    sequences = max(1, -(-CASES // STEPS))
    for number in range(sequences):
        run_sequence(number, seen)
    # A fuzzer that quietly stops reaching a path would still pass.
    if CASES >= 10_000:
        for route in ["tiles", "busy", "failed read", "baseline", "periodic_audit", "rotation", None, *UNUSABLE,
                      "reset: source", "reset: region", "reset: size", "reset: rotation"]:
            assert seen[route] >= 25, (route, seen)


def test_random_omitted_hints_are_found_by_the_next_audit():
    """Hints that leave a change out. Until an audit, the map follows the hint.

    The audit must then report every omitted tile and nothing else, and the
    source must not be believed again until it is replaced.
    """
    missed = 0
    for number in range(max(1, CASES // 400)):
        rng = np.random.default_rng([SEED, 1, number])
        screen = Screen(rng)
        tiles = Tiles(rng, audit_every=int(rng.integers(1, 6)))
        source, distrusted, misses = 1, False, 0
        for serial in range(1, STEPS + 1):
            if rng.random() < 0.05:
                source, distrusted, tiles.stored = source + 1, False, None
            dirty = screen.edit()
            if rng.random() < 0.3:
                screen.edit()       # drawn, and never mentioned
            image, tight = screen.visible(), bool(rng.integers(2))
            before, guided = tiles.stored, tiles.guided
            metadata = dict(source=source, serial=serial, region=screen.region, output_size=screen.size,
                            dirty_rects=dirty, move_rects=[], accumulated_frames=1)
            changes = tiles.update(image, metadata, tight, "dirty_rects_audit_disabled" if distrusted else None,
                                   honest=False)
            if before is None:
                expected, misses_now = "baseline", 0
            elif distrusted:
                expected, misses_now = "dirty_rects_audit_disabled", 0
            elif guided + 1 < tiles.audit_every:
                expected, misses_now = None, 0
            else:
                hinted = touched_tiles(dirty, screen.region, screen.size)
                misses_now = len(set(scan(before, image)) - hinted)
                expected = "dirty_rects_audit_miss" if misses_now else "periodic_audit"
                distrusted = bool(misses_now)
            assert changes.fallback_reason == expected, (SEED, number, serial)
            misses += misses_now
            assert tiles.history.audit_stats.missed_tiles == misses, (SEED, number, serial)
        missed += misses
    if CASES >= 10_000:
        assert missed >= 25


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.old_form
def test_random_public_calls_match_a_full_pixel_scan(tiled_pipeline, rotation):  # noqa: F811
    """grab_tiles(), grab_with_changes() and grab() in any order on one camera.

    The two exact calls keep separate histories, so each map is relative to the
    last image that same call returned, however many frames the others took.
    """
    rng = np.random.default_rng([SEED, 2, rotation])
    camera, desktop, _ = tiled_pipeline(width=300, height=270, rotation=rotation)
    width, height = camera.width, camera.height
    regions = [None, (0, 0, width, height), (5, 9, 5 + TILE, 9 + TILE), (17, 11, width - 3, height), (40, 30, 41, 31)]
    before, kept = {}, None
    for step in range(max(20, CASES // 50)):
        where = f"RAPIDSHOT_FUZZ_SEED={SEED}, rotation {rotation}, step {step}"
        FakeDuplicator.script, FakeDuplicator.position = [str(rng.choice(["frame"] * 6 + ["idle", "timeout"]))], 0
        arrives = FakeDuplicator.script == ["frame"]
        if arrives:
            screen = Screen.__new__(Screen)
            screen.rng, screen.image, screen.older = rng, desktop.image, np.zeros_like(desktop.image)
            screen.size = desktop.image.shape[1], desktop.image.shape[0]
            screen.region = 0, 0, *screen.size
            camera._duplicator.dirty_rects = screen.edit()
        region = regions[rng.choice(len(regions), p=[0.7, 0.1, 0.1, 0.05, 0.05])]
        left, top, right, bottom = region or (0, 0, width, height)
        image = desktop.as_desktop("BGRA")[top:bottom, left:right].copy()
        call, tight = str(rng.choice(["grab_tiles", "grab_with_changes", "grab"])), bool(rng.integers(2))
        if call == "grab":
            frame = camera.grab(region)
            assert (frame is not None) == arrives, where
            if kept is not None:
                assert np.array_equal(*kept), f"{where}: a later capture wrote to an array the caller owns"
            kept = (frame, image) if isinstance(frame, np.ndarray) else kept
            if hasattr(frame, "release"):       # an odd-sized region bypasses the pool
                frame.release()
            continue
        frame = getattr(camera, call)(region, tight_rectangles=tight)
        assert (frame is not None) == arrives, where
        if not arrives:
            continue
        last_area, last_image = before.get(call, (None, None))
        area = left, top, right, bottom
        with frame:
            pixels = frame.pixels if call == "grab_with_changes" else frame.materialize()
            assert np.array_equal(pixels, image), where
            check(frame.changes, last_image if last_area == area else None, image, tight=tight)
            pixels[...] = JUNK
        before[call] = area, image
    assert set(before) == {"grab_tiles", "grab_with_changes"}
