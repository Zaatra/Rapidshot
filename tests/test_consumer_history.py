"""Several consumers of one capture each get exact changes (rapidshot/_consumers.py).

Whatever a reader skipped or failed to handle, its next map is compared with an
independent scan of the two images: the last it finished with, and the new one.
"""
import gc
import threading
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot._consumers as consumers  # noqa: E402
from _replay import Timeline, replay  # noqa: E402,F401
from rapidshot._consumers import ConsumerHistory  # noqa: E402
from rapidshot.changes import TILE_SIZE, _TiledHistory  # noqa: E402
from rapidshot.identity import FrameId  # noqa: E402
from test_change_map_fuzz import SEED, Screen, scan, tile_grid  # noqa: E402

A, B = (0, 0, 40, 40), (200, 200, 260, 290)


class Source:
    """Feeds images through the history behind grab_tiles()."""

    def __init__(self):
        self.history, self.serial = _TiledHistory(), 0

    def capture(self, image, dirty, source=1, region=None, size=None):
        height, width = image.shape[:2]
        self.serial += 1
        plan = self.history.plan(
            source=source, serial=self.serial, region=region or (0, 0, width, height),
            output_size=size or (width, height), dirty_rects=dirty, move_rects=[], accumulated_frames=1,
            frame_id=FrameId(1, self.serial, source, self.serial * 10))
        return self.history.update(
            plan, lambda index, r: image[r[1]:r[3], r[0]:r[2]], pixels=image)


class Consumer:
    """A reader, the image it last finished with, and the full-scan check."""

    def __init__(self, history):
        self.reader, self.image, self.id = history.reader(), None, None

    def take(self, now, *, comparable=True, snapshot=None, tight=False):
        frame = self.reader.take(snapshot, tight_rectangles=tight)
        if frame is None:
            return None
        changes = frame.changes
        assert np.array_equal(frame.materialize(), now)
        assert changes.size == now.shape[1::-1]
        if self.image is None or not comparable:
            assert changes.fallback_reason == "baseline" and changes.since is None
            assert changes.reason == ("initial" if self.image is None else "reset")
            expected = dict(enumerate(tile_grid(*changes.size)))
        else:
            assert changes.since == self.id
            expected = scan(self.image, now)
            assert changes.reason == ("changed" if expected else "identical")
        assert changes.indices == tuple(expected)
        grid = tile_grid(*changes.size)
        assert changes.rectangles == tuple(grid[index] for index in expected)
        if tight:
            assert changes.tight_rectangles == tuple(expected.values())
        return frame

    def finish(self, frame, now):
        frame.finish()
        assert frame.released
        self.image, self.id = now, frame.frame_id


def noise(rng, width=320, height=312):
    return rng.integers(0, 256, (height, width, 4), dtype=np.uint8)


def drawn(image, rect, value):
    image = image.copy()
    left, top, right, bottom = rect
    image[top:bottom, left:right] = value
    return image


# --------------------------------------------------------------------------
# exactness
# --------------------------------------------------------------------------

def run_sequence(number, seen):
    rng = np.random.default_rng([SEED, 77, number])
    screen, source, history = Screen(rng), Source(), ConsumerHistory()
    readers = [Consumer(history) for _ in range(4)]
    chances = [1.0, 0.6, 0.25, 0.08]
    where, epoch, busy, published = 1, 0, False, False
    epochs = [None] * 4
    recent = []                                 # frames a queue could still hold
    for _ in range(50):
        busy ^= rng.random() < 0.15
        if rng.random() < 0.15:
            screen.older = screen.image.copy()
        if rng.random() < 0.04:                 # a rebuild, or another crop
            where += 1
            screen.resize() if rng.random() < 0.5 else screen.crop()
            published = False
        dirty = screen.edit(busy) + (screen.edit() if rng.random() < 0.5 else [])
        now = screen.visible()
        frame = source.capture(now, dirty, where, screen.region, screen.size)
        if rng.random() < 0.05:                 # someone else's grab_tiles()
            published = False
            seen["never published"] += 1
            continue
        epoch += not published
        published = True
        recent = recent[-4:] + [(history.publish(frame), now, epoch)]
        frame.release()
        for i, reader in enumerate(readers):
            if rng.random() > chances[i]:
                continue
            snapshot, image, its_epoch = None, now, epoch
            if rng.random() < 0.3:
                snapshot, image, its_epoch = recent[rng.integers(len(recent))]
                if snapshot is reader.reader._base:
                    continue
                if reader.image is not None and snapshot.step < reader.reader._base.step:
                    seen["backwards"] += its_epoch == epochs[i]
            tight = rng.random() < 0.3
            taken = reader.take(image, comparable=epochs[i] == its_epoch, snapshot=snapshot, tight=tight)
            seen[taken.changes.reason] += 1
            seen["tight"] += tight and taken.changes.since is not None
            if rng.random() < 0.8:
                reader.finish(taken, image)
                epochs[i] = its_epoch
                assert snapshot is not None or reader.reader.take() is None
            else:
                seen["failed"] += 1


@pytest.mark.parametrize("part", range(4))
def test_random_readers_match_a_full_pixel_scan(part, monkeypatch):
    seen = Counter()
    # These screens are small: compare whole frames from the first tile on.
    monkeypatch.setattr(consumers, "WHOLE_FRAME_TILES", 1)
    by_rows = consumers._changed_back_in_frame
    monkeypatch.setattr(consumers, "_changed_back_in_frame", lambda *a: seen.update(whole=1) or by_rows(*a))
    for number in range(part * 30, part * 30 + 30):
        try:
            run_sequence(number, seen)
        except Exception as problem:
            raise AssertionError(f"RAPIDSHOT_FUZZ_SEED={SEED}, sequence {number}") from problem
    assert min(seen[kind] for kind in ("changed", "identical", "reset", "initial", "failed", "never published", "whole", "backwards", "tight")) > 10, seen


@pytest.mark.parametrize("whole", [False, True])
def test_a_temporary_change_is_not_reported_to_whoever_missed_it(whole):
    """A caret that blinked twice. A reader who saw the middle is told of both."""
    rng = np.random.default_rng(1)
    first = noise(rng)
    everything = [(0, 0, 320, 312)]
    source, history = Source(), ConsumerHistory()
    if whole:       # two full redraws make the source keep whole frames
        source.capture(noise(rng), everything)
        source.capture(noise(rng), everything)
        history.publish(source.capture(first, everything))
        assert consumers._whole_frame(source.history._pages) is not None
    else:
        history.publish(source.capture(first, everything))
    quick, slow = Consumer(history), Consumer(history)
    for reader in (quick, slow):
        reader.finish(reader.take(first), first)
    changed = drawn(first, A, 7)
    history.publish(source.capture(changed, everything if whole else [A]))
    quick.finish(quick.take(changed), changed)
    history.publish(source.capture(first, everything if whole else [A]))
    assert quick.take(first).changes.indices == (0,)
    assert slow.take(first).changes.reason == "identical"


# --------------------------------------------------------------------------
# through the camera
# --------------------------------------------------------------------------

def test_readers_of_a_replayed_desktop(replay):  # noqa: F811
    """Different speeds, one that keeps failing, other calls on the same camera,
    and a rebuild in the middle."""
    timeline = Timeline()
    for n in range(1, 60):
        timeline.draw(n * 10, A if n % 2 else B, *([(130, 0, 180, 50)] if n % 7 == 0 else []))
    timeline.lose(600)
    for n in range(20):
        timeline.draw(3000 + n * 10, A if n % 2 else B)
    camera, player = replay(timeline)
    history = ConsumerHistory()
    readers = [Consumer(history) for _ in range(4)]
    generation, maps, published = [None] * 4, Counter(), 0
    while player.now < 3300:
        if published % 5 == 4 and player.now < 550:
            other = camera.grab()               # takes an image nobody publishes
            if other is not None:
                other.release()
        frame = camera.grab_tiles()
        if frame is None:
            continue
        published += 1
        history.publish(frame)
        now = frame.materialize()
        now_generation = frame.frame_id.generation
        frame.release()
        for i, (reader, every) in enumerate(zip(readers, (1, 2, 5, 17))):
            if published % every:
                continue
            taken = reader.take(now, comparable=generation[i] == now_generation)
            maps[i, taken.changes.reason] += 1
            if i != 1 or published % 3:         # the second one sometimes fails
                reader.finish(taken, now)
                generation[i] = now_generation
    assert published > 60
    for i in range(4):
        assert maps[i, "initial"] == 1 and maps[i, "reset"] == 1, "one baseline each, and one after the rebuild"


def test_a_gap_in_the_numbers_is_not_a_gap_in_the_changes(replay):  # noqa: F811
    timeline = Timeline()
    timeline.draw(10, A)
    timeline.draw(20, B)
    camera, _ = replay(timeline)
    history, frames = ConsumerHistory(), []
    reader = history.reader()

    def step():
        frame = None
        while frame is None:
            frame = camera.grab_tiles()
        history.publish(frame)
        taken = reader.take()
        taken.finish()
        frames.append(taken)

    step()
    camera.grab().release()
    step()
    assert [f.frame_id.sequence for f in frames] == [1, 3]
    assert frames[1].changes.since == frames[0].frame_id
    assert frames[1].changes.indices == (0, 4, 5, 7, 8), "both edits, the skipped one included"


# --------------------------------------------------------------------------
# readers do not get in each other's way
# --------------------------------------------------------------------------

def test_reader_threads_can_rebuild_every_image_from_their_changes():
    rng = np.random.default_rng(3)
    source, history = Source(), ConsumerHistory()
    image, images, errors, taken = noise(rng), {}, [], Counter()
    done = threading.Event()

    def publish(image, dirty):
        frame = source.capture(image, dirty)
        images[frame.frame_id] = image
        history.publish(frame)

    def consume(number):
        reader, own = history.reader(), None
        try:
            while True:
                last = done.is_set()
                frame = reader.take()
                if frame is None:
                    if last:
                        break
                    threading.Event().wait(0.0005)      # spinning would starve the publisher
                    continue
                own = np.zeros((312, 320, 4), np.uint8) if own is None else own
                for tile, (left, top, right, bottom) in zip(frame.tiles, frame.changes.rectangles):
                    own[top:bottom, left:right] = tile
                assert np.array_equal(own, images[frame.frame_id])
                frame.finish()
                taken[number] += 1
                threading.Event().wait(number * 0.002)
        except BaseException as error:
            errors.append(error)

    publish(image, [])
    threads = [threading.Thread(target=consume, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for n in range(400):
        rect = [(0, 0, 320, 312), A, B][n % 3 if n % 40 < 20 else 1 + n % 2]
        image = drawn(image, rect, int(rng.integers(3)))
        publish(image, [rect])
        threading.Event().wait(0.0005)
    done.set()
    for thread in threads:
        thread.join(30)
    assert not errors, errors[0]
    assert all(taken[n] > 5 for n in range(4)), taken


def test_a_stopped_reader_costs_two_snapshots_at_most():
    """And dropping it gives them back. The history itself keeps only the newest."""
    rng = np.random.default_rng(4)
    source, history = Source(), ConsumerHistory()
    everything = [(0, 0, 320, 312)]
    reader = history.reader()

    def frames_alive():
        gc.collect()
        return sum(isinstance(o, consumers._Snapshot) for o in gc.get_objects())

    history.publish(source.capture(noise(rng), everything))
    reader.take().finish()
    for _ in range(5):
        history.publish(source.capture(noise(rng), everything))
    reader.take()
    for _ in range(50):
        history.publish(source.capture(noise(rng), everything))
    assert frames_alive() == 3
    del reader
    assert frames_alive() == 1


# --------------------------------------------------------------------------
# where the time goes
# --------------------------------------------------------------------------

def test_only_a_tile_that_changed_twice_is_compared(monkeypatch):
    rng = np.random.default_rng(5)
    source, history = Source(), ConsumerHistory()
    image = noise(rng)
    history.publish(source.capture(image, []))
    slow, twin = Consumer(history), Consumer(history)
    for reader in (slow, twin):
        reader.finish(reader.take(image), image)
    for rect, value in ((A, 1), (B, 2), (A, 3)):
        image = drawn(image, rect, value)
        history.publish(source.capture(image, [rect]))
    compared = []
    real = consumers._same_tile
    monkeypatch.setattr(consumers, "_same_tile",
                        lambda before, after, rect: compared.append(rect) or real(before, after, rect))
    assert slow.take(image).changes.indices == (0, 4, 5, 7, 8)
    assert compared == [(0, 0, TILE_SIZE, TILE_SIZE)]
    assert twin.take(image).changes is slow.take(image).changes, "worked out once for both"
    assert len(compared) == 1
    history.publish(source.capture(image, []))
    assert not history._known, "answers about an older frame are not kept"


@pytest.mark.parametrize("pixel", [(0, 0), (127, 127), (7, 50), (8, 50), (60, 3)])
@pytest.mark.parametrize("channel", [0, 3])
def test_one_differing_byte_is_enough(pixel, channel):
    rng = np.random.default_rng(6)
    before = noise(rng, 128, 128)
    after = before.copy()
    rect = 0, 0, 128, 128
    pages = [before.tobytes(), before], [after.tobytes(), after]
    assert all(consumers._same_tile(a, b, rect) for a in pages[0] for b in pages[1])
    after[pixel][channel] ^= 1
    pages = pages[0], [after.tobytes(), after]
    assert not any(consumers._same_tile(a, b, rect) for a in pages[0] for b in pages[1])


# --------------------------------------------------------------------------
# misuse
# --------------------------------------------------------------------------

def test_only_the_frame_taken_last_can_be_finished():
    rng = np.random.default_rng(7)
    source, history = Source(), ConsumerHistory()
    reader = history.reader()
    assert reader.take() is None and reader.last_finished is None
    history.publish(source.capture(noise(rng), []))
    old = reader.take()
    history.publish(source.capture(noise(rng), [(0, 0, 320, 312)]))
    new = reader.take()
    with pytest.raises(RuntimeError, match="Another frame was taken"):
        old.finish()
    assert old.released and reader.last_finished is None
    new.finish()
    assert reader.last_finished == new.frame_id
    new.finish()                                # once is enough, twice is harmless
    assert reader.last_finished == new.frame_id


def test_a_frame_without_an_id_cannot_be_published():
    history = _TiledHistory()
    image = noise(np.random.default_rng(8))
    plan = history.plan(source=1, serial=1, region=(0, 0, 320, 312), output_size=(320, 312),
                        dirty_rects=[], move_rects=[], accumulated_frames=1)
    frame = history.update(plan, lambda index, r: image[r[1]:r[3], r[0]:r[2]])
    with pytest.raises(ValueError):
        ConsumerHistory().publish(frame)


@pytest.mark.parametrize("size", [(512, 384), (500, 300), (129, 257), (1, 200)])
def test_whole_frames_compared_by_rows_agree_with_a_scan(size):
    """Every mix of tiles that changed a little, a lot or not at all."""
    rng = np.random.default_rng(9)
    grid = tile_grid(*size)
    for _ in range(60):
        before = noise(rng, *size)
        after = before.copy()
        for left, top, right, bottom in grid:
            kind = rng.integers(3)
            if kind == 1:
                after[rng.integers(top, bottom), rng.integers(left, right), rng.integers(4)] ^= 1
            elif kind == 2:
                after[top:bottom, left:right] ^= 255
        asked = sorted(rng.choice(len(grid), rng.integers(1, len(grid) + 1), replace=False).tolist())
        same = consumers._changed_back_in_frame(
        consumers._pixel_words(before), consumers._pixel_words(after), asked, grid)
        assert same == set(asked) - set(scan(before, after))


def test_held_frames_do_not_make_capture_allocate_each_time():
    """Memory given back by one reader serves a later frame, within a limit."""
    rng = np.random.default_rng(10)
    images = [noise(rng) for _ in range(3)]

    def allocations(holders):
        source, held, memories = Source(), {}, {}
        source.history.expect_holders(holders)
        for n in range(1, 60):
            frame = source.capture(images[n % 3], [(0, 0, 320, 312)])
            for pace in (2, 5):
                if n % pace == 0:
                    held[pace] = frame._pages
            whole = consumers._whole_frame(frame._pages)
            if whole is not None:       # kept here, so no address is used twice
                memories[id(whole.base.memory)] = whole.base.memory
            frame.release()
            del frame, whole
        return len(memories)

    assert allocations(0) > 10
    assert allocations(2) <= 5, "two held, one current, and what was given back"


def test_memory_kept_for_reuse_is_limited():
    rng = np.random.default_rng(11)
    source = Source()
    source.history.expect_holders(2)
    held = [source.capture(noise(rng), [(0, 0, 320, 312)]) for _ in range(12)]
    held.clear()
    assert len(source.history._spares) == 3


def test_only_pages_of_one_image_count_as_a_whole_frame():
    image, other = noise(np.random.default_rng(12)), noise(np.random.default_rng(13))
    assert consumers._whole_frame((image, image)) is image
    assert consumers._whole_frame((image, other)) is None
    assert consumers._whole_frame((image, b"")) is None
    assert consumers._whole_frame((b"", image)) is None
