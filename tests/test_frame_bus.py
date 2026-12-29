"""One GPU capture for several GPU consumers (rapidshot/_frame_bus.py, a prototype).

The screen is played by one texture whose every byte is the number of the frame,
so a consumer that reads another frame, a mixture of two, or an empty texture is
found out. It works on WARP, so CI runs it too. The last tests use the real
screen.
"""
import gc
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

import rapidshot  # noqa: E402
from rapidshot import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.is_available() or not hasattr(native.require(), "FrameRing"),
    reason="native extension not built, or without FrameRing")

from rapidshot._frame_bus import FrameBus, _texture_at  # noqa: E402
from rapidshot.frame import Frame  # noqa: E402
from rapidshot.geometry import Surface  # noqa: E402
from rapidshot.memory_pool import PoolExhaustedError  # noqa: E402

WIDTH, HEIGHT = 256, 128


class Screen:
    """As much of a camera as the bus uses. Each show() is a present."""

    def __init__(self, width=WIDTH, height=HEIGHT):
        self.generation = self.number = self.grabs = 0
        self._needs_reinit = self._gap_suspended = self._capture_permanently_failed = False
        self._last_capture_error_message = "for good"
        self._waiting = self._live = False
        self.make(width, height)

    def make(self, width, height):
        self.size = width, height
        self.texture = native.require().TestTexture(width, height, self.pixels(0), shared=True,
                                                     keyed_mutex=False, unkeyed=True)
        self.pointer = self.texture.pointer     # the object itself stays on this thread

    def pixels(self, number):
        return bytes([number % 256]) * (self.size[0] * self.size[1] * 4)

    def show(self, number=None):
        self.number = self.number + 1 if number is None else number
        self.texture.update(self.pixels(self.number))
        self._waiting = True

    def recover(self, *size):
        """Capture comes back on a new device, as after a device loss."""
        self.generation += 1
        self._needs_reinit = False
        self.make(*(size or self.size))

    def grab_frame(self):
        assert not self._live, "one frame at a time"
        if self._needs_reinit or not self._waiting:
            return None
        self._waiting, self._live, self.grabs = False, True, self.grabs + 1
        return Frame(texture=_texture_at(self.pointer), on_release=self._back,
                     region=(0, 0, *self.size), rotation_angle=0, present_time_qpc=self.number,
                     sequence=self.number, generation=self.generation, source_id=1000 + self.generation,
                     surface=Surface(-300, 40, *self.size))

    def _back(self):
        self._live = False


class Reader:
    """Converts frames to their own pixels, and checks that they are one frame."""

    def __init__(self, consumer=None):
        self.consumer, self.converter = consumer, None

    def number(self, frame):
        if self.converter is None:
            self.converter = rapidshot.GpuConverter(frame, (frame.width, frame.height), dtype="uint8", layout="nhwc",
                                                    sampling="nearest")
        image = self.converter.process(frame).numpy()
        found = np.unique(image)
        assert len(found) == 1, f"a mixture of {found}"
        return int(found[0])

    def next(self, timeout=0):
        frame = self.consumer.latest(timeout)
        if frame is None:
            return None
        with frame:
            number = self.number(frame)
            assert number == frame.sequence % 256, "another frame's pixels"
        return number


@pytest.fixture
def screen():
    yield Screen()
    gc.collect()        # A test texture must go on the thread that made it


@pytest.fixture
def bus(screen):
    with FrameBus(screen, slots=5) as made:
        yield made


def show(screen, bus, count=1):
    for _ in range(count):
        screen.show()
        assert bus.pump()


def test_everybody_gets_every_frame_from_one_capture(screen, bus):
    readers = [Reader(bus.add_consumer()) for _ in range(4)]
    for number in range(1, 40):
        show(screen, bus)
        assert [reader.next() for reader in readers] == [number] * 4
        assert [reader.next() for reader in readers] == [None] * 4, "each frame once"
    assert screen.grabs == 39 and bus.rings == 1


def test_a_consumer_skips_to_the_newest(screen, bus):
    reader = Reader(bus.add_consumer())
    show(screen, bus, 9)
    assert reader.next() == 9 and reader.next() is None


def test_a_frame_in_use_is_never_written_to(screen, bus):
    holding, quick = bus.add_consumer(max_in_use=2), Reader(bus.add_consumer(max_in_use=2))
    show(screen, bus)
    first = holding.latest()
    show(screen, bus)
    second = holding.latest()
    for number in range(3, 60):
        show(screen, bus)
        assert quick.next() == number
    late = Reader()
    assert [late.number(first), late.number(second)] == [1, 2]
    with pytest.raises(PoolExhaustedError, match="holds 2 frames of at most 2"):
        holding.latest()
    first.release()
    assert Reader(holding).next() == 59
    assert late.number(second) == 2


def test_a_released_frame_waits_for_the_consumers_own_gpu_work(screen, bus):
    """Each consumer's fence counts for its own frames, in any order."""
    consumers = [bus.add_consumer() for _ in range(3)]
    show(screen, bus)
    fences = [native.require().TestFence(screen.pointer) for _ in consumers]
    copies = []
    for consumer, fence in zip(consumers, fences):
        frame = consumer.latest()
        frame._ring_lease.used_until(fence, 7)
        copies.append(frame._ring_lease)
        frame.release()
    show(screen, bus, 30)
    checker = bus.add_consumer()
    frame = checker.latest()
    addresses = set()
    for _ in range(20):
        frame.release()
        show(screen, bus)
        frame = checker.latest()
        addresses.add(frame._ring_lease.pointer)
    assert copies[0].pointer not in addresses, "the GPU was still reading it"
    assert [consumer.latest() for consumer in consumers] == [None] * 3, "their share is used up"

    fences[1].signal(6)
    assert consumers[1].latest() is None
    fences[1].signal(7)
    got = consumers[1].latest()
    assert got is not None and Reader().number(got) == screen.number
    assert consumers[0].latest() is None and consumers[2].latest() is None
    fences[0].signal(8)
    fences[2].signal(7)
    frame.release()
    for _ in range(20):
        show(screen, bus)
        with checker.latest() as frame:
            addresses.add(frame._ring_lease.pointer)
    assert copies[0].pointer in addresses, "it is used again now"


def test_waiting_ends_when_the_gpu_work_does(screen, bus):
    consumer = bus.add_consumer()
    show(screen, bus)
    fence = native.require().TestFence(screen.pointer)
    with consumer.latest() as frame:
        frame._ring_lease.used_until(fence, 1)
    show(screen, bus)
    assert consumer.latest(0.02) is None
    threading.Timer(0.05, fence.signal, [1]).start()
    started = time.monotonic()
    frame = consumer.latest(5)
    assert Reader().number(frame) == 2 and time.monotonic() - started < 1


def test_unfinished_gpu_work_counts_together_with_frames_of_an_old_ring(screen, bus):
    consumer, other = bus.add_consumer(max_in_use=2), Reader(bus.add_consumer())
    show(screen, bus)
    held = consumer.latest()
    screen.recover()
    show(screen, bus)
    fence = native.require().TestFence(screen.pointer)
    with consumer.latest() as frame:
        frame._ring_lease.used_until(fence, 1)
    show(screen, bus)
    assert consumer.latest() is None and other.next() == 3
    held.release()
    with consumer.latest():
        pass


def test_what_a_converter_submits_counts_until_it_is_done(screen, bus):
    consumer, busy = bus.add_consumer(), 0
    show(screen, bus)
    with consumer.latest() as frame:
        converter = rapidshot.GpuConverter(frame, (4096, 2048), dtype="uint8", layout="nhwc")
    for _ in range(20):
        show(screen, bus)
        with consumer.latest(5) as frame:
            converter._impl.process(0, 1.0, 0.0, False, lease=frame._ring_lease, wait=False)
        busy += consumer._in_use()
    assert busy > 5, "8 million pixels cannot be done at once"


def test_the_ring_keeps_to_the_limits_itself(screen):
    ring = native.require().FrameRing(screen.pointer, 4)
    consumer = ring.add_consumer(2)
    with pytest.raises(ValueError, match="no room"):
        ring.add_consumer(2)
    assert ring.acquire(consumer) == (None, "new")
    leases = []
    for number in (1, 2):
        assert ring.publish(screen.pointer) == number
        leases.append(ring.acquire(consumer, number - 1)[0])
        assert ring.acquire(consumer, number) == (None, "new")
    assert ring.publish(screen.pointer) == 3 and ring.in_use(consumer) == 2
    assert ring.acquire(consumer, 2) == (None, "room")
    ring.remove_consumer(consumer)
    with pytest.raises(ValueError, match="2 are reserved"):
        ring.add_consumer(2)
    with pytest.raises(RuntimeError, match="not registered"):
        ring.acquire(consumer)
    assert leases[0].give_back() and not leases[0].give_back()
    other = ring.add_consumer(2)
    ring.close()
    assert ring.acquire(other) == (None, "closed") and ring.byte_size == 0
    with pytest.raises(RuntimeError, match="given back"):
        leases[0].used_until(native.require().TestFence(screen.pointer), 1)


def test_real_gpu_work_need_not_be_waited_for(screen, bus):
    """Submit, release at once, and let later frames come: the result is right."""
    consumer, other = bus.add_consumer(), Reader(bus.add_consumer())
    show(screen, bus)
    with consumer.latest() as frame:
        converter = rapidshot.GpuConverter(frame, (WIDTH, HEIGHT), dtype="uint8", layout="nhwc", sampling="nearest")
        converter.process(frame)
    for _ in range(100):
        show(screen, bus)
        frame = consumer.latest(5)
        number = frame.sequence
        converter._impl.process(0, 1.0, 0.0, False, lease=frame._ring_lease, wait=False)
        frame.release()
        show(screen, bus, 3)
        other.next()
        assert set(converter._impl.read_back()) == {number % 256}


@pytest.mark.parametrize("stalled", [0, 3])
def test_stalled_consumers_stop_nobody(screen, stalled):
    with FrameBus(screen, slots=5) as bus:
        held = []
        consumers = [bus.add_consumer() for _ in range(stalled)]
        reader = Reader(bus.add_consumer())
        for consumer in consumers:
            show(screen, bus)
            held.append(consumer.latest())
        for _ in range(50):
            show(screen, bus)
            assert reader.next() == screen.number
        assert bus._ring.counters[1] == 0


def test_there_is_always_room_for_the_capture(screen):
    """With one texture to spare, everything else taken in every order."""
    rng = np.random.default_rng(3)
    with FrameBus(screen, slots=6) as bus:
        consumers = [bus.add_consumer(max_in_use=n) for n in (1, 2, 2)]
        reader, held = Reader(), []
        for _ in range(400):
            show(screen, bus)
            for consumer in consumers:
                if rng.random() < 0.6 and sum(owner is consumer for owner, _ in held) < consumer.max_in_use:
                    frame = consumer.latest()
                    if frame is not None:
                        held.append((consumer, frame))
            while held and rng.random() < 0.5:
                _, frame = held.pop(int(rng.integers(len(held))))
                assert reader.number(frame) == frame.sequence % 256
                frame.release()
        assert bus._ring.counters == (400, 0)


def one(screen):
    """Bytes of one texture."""
    return screen.size[0] * screen.size[1] * 4


def test_the_ring_has_one_texture_more_than_are_in_use(screen):
    with FrameBus(screen, slots=6) as bus:
        quick, slow = Reader(bus.add_consumer()), bus.add_consumer(max_in_use=4)
        for _ in range(20):
            show(screen, bus)
            assert quick.next() == screen.number
        assert bus.gpu_bytes == one(screen), "consumers that keep up need no second one"
        held = []
        for count in range(1, 5):
            held.append(slow.latest())
            show(screen, bus, 3)
            assert quick.next() == screen.number
            assert bus.gpu_bytes == (count + 1) * one(screen)
        assert [Reader().number(frame) for frame in held] == [frame.sequence for frame in held]


def test_the_ring_gives_back_what_it_does_not_need(screen):
    with FrameBus(screen, slots=6) as bus:
        quick, slow = Reader(bus.add_consumer()), bus.add_consumer(max_in_use=4)
        held = []
        for _ in range(4):
            show(screen, bus)
            held.append(slow.latest())
        show(screen, bus)
        assert bus.gpu_bytes == 5 * one(screen)
        for frame in held[1:3]:
            frame.release()         # The first and the last stay in use, and the last moves up
        for _ in range(700):
            show(screen, bus)
        assert bus.gpu_bytes == 3 * one(screen)
        assert quick.next() == screen.number % 256
        assert [Reader().number(held[index]) for index in (0, 3)] == [1, 4]
        assert slow._in_use() == 2
        held[0].release()
        assert slow._in_use() == 1
        held[3].release()
        assert slow._in_use() == 0, "its slot is known by more than its place"
        show(screen, bus)
        assert slow.latest().sequence == screen.number


def test_a_texture_needed_now_and_then_is_kept(screen, bus):
    consumer = bus.add_consumer(max_in_use=3)
    for number in range(900):
        show(screen, bus)
        if number % 100 == 0:       # rarely, but in every stretch of 300
            held = [consumer.latest()]
            for _ in range(2):
                show(screen, bus)
                held.append(consumer.latest())
            show(screen, bus)
            for frame in held:
                frame.release()
        assert number < 300 or bus.gpu_bytes == 4 * one(screen)


@pytest.mark.parametrize("seed", range(3))
def test_gpu_work_that_ends_in_any_order(screen, seed):
    """Released at once, and read by the GPU until much later: no texture may be
    written before every reader of it is done, whoever that is."""
    rng = np.random.default_rng(seed)
    with FrameBus(screen, slots=7) as bus:
        consumers = [bus.add_consumer(max_in_use=2) for _ in range(3)]
        fences = [native.require().TestFence(screen.pointer) for _ in consumers]
        issued, reached, reading = [0] * 3, [0] * 3, []
        checker = Reader()
        for _ in range(300):
            show(screen, bus)
            for index, consumer in enumerate(consumers):
                if rng.random() < 0.7:
                    frame = consumer.latest()
                    if frame is not None:
                        issued[index] += 1
                        lease = frame._ring_lease
                        lease.used_until(fences[index], issued[index])
                        reading.append((index, issued[index], frame.sequence, lease.pointer))
                        frame.release()
                if rng.random() < 0.4 and reached[index] < issued[index]:
                    reached[index] += int(rng.integers(1, issued[index] - reached[index] + 1))
                    fences[index].signal(reached[index])
            reading = [work for work in reading if work[1] > reached[work[0]]]
            for index in range(3):
                assert len({work[3] for work in reading if work[0] == index}) <= 2
            for _, _, sequence, pointer in reading:
                now = Frame(texture=_texture_at(pointer), on_release=lambda: None, region=(0, 0, *screen.size),
                            rotation_angle=0, source_id=pointer)
                with now:
                    assert checker.number(now) == sequence % 256
        assert bus._ring.counters == (300, 0) and min(reached) > 50
        for index in range(3):
            fences[index].signal(issued[index])


def test_more_consumers_than_there_is_room_for_are_refused(screen, bus):
    first = bus.add_consumer(max_in_use=3)
    show(screen, bus)
    bus.add_consumer()
    with pytest.raises(ValueError, match="4 are reserved for others and 1 for the capture"):
        bus.add_consumer()
    first.close()
    bus.add_consumer(max_in_use=3)
    with pytest.raises(ValueError):
        bus.add_consumer(max_in_use=0)
    with pytest.raises(ValueError):
        FrameBus(screen, slots=1)


def test_nothing_from_before_a_loss_is_handed_out(screen, bus):
    reader, slow = Reader(bus.add_consumer()), Reader(bus.add_consumer(max_in_use=2))
    show(screen, bus, 3)
    held = slow.consumer.latest()
    assert reader.next() == 3
    show(screen, bus)                   # nobody has seen it, and nobody may any more
    screen._needs_reinit = True
    assert not bus.pump()
    assert reader.next() is None and slow.next() is None
    assert bus.gpu_bytes == 0, "and its memory is let go"

    screen.recover()
    assert not bus.pump() and reader.next() is None
    show(screen, bus)
    assert reader.next() == 5 == slow.next()
    assert bus.rings == 2
    # The old one stays as it was, and counts against its consumer's share.
    late = Reader()
    assert late.number(held) == 3
    show(screen, bus)
    with slow.consumer.latest():
        with pytest.raises(PoolExhaustedError):
            slow.consumer.latest()
    held.release()


def test_a_recovery_between_two_polls_is_noticed(screen, bus):
    """The camera can lose and restore capture within one call."""
    reader = Reader(bus.add_consumer())
    show(screen, bus)
    screen.recover()
    assert not bus.pump()
    assert reader.next() is None, "it is from before"
    show(screen, bus)
    assert not bus.pump() and not bus.pump()
    assert reader.next() == 2, "a still screen is no loss"
    assert bus.rings == 2


def test_a_converter_follows_from_ring_to_ring_and_back_to_the_camera(screen, bus):
    """Textures of another ring may have the addresses of the last one's."""
    reader = Reader(bus.add_consumer())
    for size in [(256, 128), (128, 128), (256, 128), (256, 128), (512, 64)] * 4:
        screen.recover(*size)
        for _ in range(3):
            show(screen, bus)
            frame = reader.consumer.latest()
            assert frame.width == size[0]
            with frame:
                if reader.converter is None:
                    reader.converter = rapidshot.GpuConverter(frame, (64, 64), dtype="uint8", layout="nhwc", sampling="nearest")
                assert set(np.unique(reader.converter.process(frame).numpy())) == {screen.number % 256}
        screen.show()
        with screen.grab_frame() as frame:      # not through the bus
            assert set(np.unique(reader.converter.process(frame).numpy())) == {screen.number % 256}
    assert bus.rings == 20


def test_the_cameras_own_surface_between_frames_of_the_bus(screen, bus):
    """It is the same texture every time, and the converter keeps it open."""
    consumer, reader = bus.add_consumer(), Reader()
    for _ in range(5):
        screen.show()
        with screen.grab_frame() as frame:
            assert reader.number(frame) == screen.number
        show(screen, bus)
        with consumer.latest() as frame:
            assert reader.number(frame) == screen.number


def test_a_suspended_capture_withdraws_the_newest(screen, bus):
    reader = Reader(bus.add_consumer())
    show(screen, bus)
    screen._gap_suspended = True        # locked, or asleep
    bus.pump()
    assert reader.next() is None
    screen._gap_suspended = False
    show(screen, bus)
    assert reader.next() == 2


def test_memory_does_not_grow(screen, bus):
    from rapidshot.util.gpu_memory import process_gpu_memory_mb
    readers = [Reader(bus.add_consumer(max_in_use=n)) for n in (1, 1, 2)]

    def rounds(count):
        gc.disable()        # The textures must go without its help
        try:
            for number in range(count):
                if number % 10 == 0:
                    screen.recover()
                show(screen, bus, 2)
                for reader in readers:
                    reader.next()
            return sum(process_gpu_memory_mb().values())
        finally:
            gc.enable()

    before = rounds(60)
    after = rounds(300)
    assert after - before < 2, "30 more rings, of 0.6 MiB each"


def test_consumers_on_threads_of_their_own(screen):
    """Fast, slow and stalled at once, with the capture on a thread as well."""
    failures, seen, stop = [], {}, threading.Event()

    def consume(name, consumer, pause):
        reader, seen[name] = Reader(consumer), []
        try:
            while not stop.is_set():
                number = reader.next(timeout=0.05)
                if number is not None:
                    seen[name].append(number)
                    time.sleep(pause)
        except Exception as error:
            failures.append(error)
        reader.converter = None

    with FrameBus(screen, slots=7) as bus:
        stalled = bus.add_consumer()
        threads = [threading.Thread(target=consume, args=(pause, bus.add_consumer(), pause))
                   for pause in (0, 0.001, 0.02)]
        for thread in threads:
            thread.start()
        show(screen, bus)
        held = stalled.latest()
        until = time.monotonic() + 3
        while time.monotonic() < until:
            show(screen, bus)
            time.sleep(0.001)
        stop.set()
        for thread in threads:
            thread.join(10)
        assert Reader().number(held) == 1
        assert bus._ring.counters[1] == 0
    assert not failures, failures[0]
    assert len(seen[0]) > len(seen[0.02]) > 20
    assert all(earlier < later for numbers in seen.values() for earlier, later in zip(numbers, numbers[1:])
               if later > 60), "never an older frame, but for the numbers that wrap around at 256"


def test_closing_wakes_a_consumer_and_keeps_its_frame(screen):
    bus = FrameBus(screen, slots=4).start()
    consumer, waiting = bus.add_consumer(), bus.add_consumer()
    screen.show()
    frame = consumer.latest(5)
    waiting.latest(5).release()
    result = []
    thread = threading.Thread(target=lambda: result.append(waiting.latest(None)))
    thread.start()
    time.sleep(0.05)
    bus.close()
    thread.join(5)
    assert result == [None] and consumer.latest(1) is None
    assert Reader().number(frame) == 1
    frame.release()
    bus.close()


def test_an_error_reaches_the_consumers(screen):
    with FrameBus(screen, slots=4) as bus:
        consumer = bus.add_consumer()
        bus.start()
        screen._capture_permanently_failed = True
        with pytest.raises(RuntimeError, match="stopped") as caught:
            consumer.latest(5)
        assert "for good" in str(caught.value.__cause__)


def test_a_failed_copy_starts_a_new_ring(screen, bus, monkeypatch):
    reader = Reader(bus.add_consumer())
    show(screen, bus)

    class Broken:
        id, lost = 0, False

        def fits(self, address):
            return True

        def publish(self, address):
            raise RuntimeError("device removed")

        def close(self):
            pass

    good, bus._ring = bus._ring, Broken()
    screen.show()
    assert not bus.pump()
    good.close()
    show(screen, bus)
    assert reader.next() == 3
    monkeypatch.setattr(bus, "_ring_type", lambda *args: (_ for _ in ()).throw(RuntimeError("no memory")))
    screen.recover()
    for _ in range(4):
        screen.show()
        assert not bus.pump()
    screen.show()
    with pytest.raises(RuntimeError, match="no memory"):
        bus.pump()


def test_bus_frames_reach_cuda(screen, bus):
    """Two consumers' tensors as CuPy arrays, on the GPU they were made on."""
    cp = pytest.importorskip("cupy", reason="CuPy not installed")
    from rapidshot.converter import CrossAdapterRequired
    readers = [Reader(bus.add_consumer()) for _ in range(2)]
    for number in range(1, 30):
        show(screen, bus)
        for reader in readers:
            with reader.consumer.latest() as frame:
                assert reader.number(frame) == number
                try:
                    tensor = reader.converter.process(frame).to_cupy()
                except CrossAdapterRequired:
                    pytest.skip("no CUDA device on the adapter that captures")
                assert int(cp.min(tensor)) == int(cp.max(tensor)) == number


def test_boxes_from_a_bus_frame_go_back_to_the_screen(screen, bus):
    consumer = bus.add_consumer()
    show(screen, bus)
    with consumer.latest() as frame:
        tensor = rapidshot.GpuConverter(frame, (64, 64), crop=(20, 10, 84, 74)).process(frame)
    assert tensor.to_screen([[1, 2, 3, 4]]).tolist() == [[-279, 52, -277, 54]]


def test_paths_that_need_the_capture_context_refuse_these_frames(screen, bus):
    consumer = bus.add_consumer()
    show(screen, bus)
    with consumer.latest() as frame:
        with pytest.raises(TypeError, match="only be used with GpuConverter"):
            native._texture_address(frame)
        with pytest.raises(ValueError, match="needs a lease"):
            rapidshot.GpuConverter(frame, (64, 64))._impl.process(1, wait=False)


# --------------------------------------------------------------------------
# on the real screen
# --------------------------------------------------------------------------

@pytest.fixture
def camera(motion):
    camera = rapidshot.create(output_color="BGRA")
    yield camera
    camera.release()


def test_live_first_reads_are_not_stale(camera):
    """Read at once, and again later while still held: the same picture."""
    with FrameBus(camera, slots=4) as bus:
        bus.start()
        consumer, converter, checked = bus.add_consumer(), None, 0
        until = time.monotonic() + 30
        while checked < 100 and time.monotonic() < until:
            frame = consumer.latest(1)
            if frame is None:
                continue
            with frame:
                if converter is None:
                    converter = rapidshot.GpuConverter(frame, (640, 360), dtype="uint8", layout="nhwc", sampling="nearest")
                first = converter.process(frame).numpy().copy()
                time.sleep(0.01)
                assert np.array_equal(first, converter.process(frame).numpy())
            checked += 1
        if checked < 100:
            pytest.skip(f"the screen changed only {checked} times")


def test_live_nothing_is_read_back(camera, monkeypatch):
    def never(*args, **options):
        raise AssertionError("pixels were read back to the CPU")

    monkeypatch.setattr(type(camera._stagesurf), "map", never)
    with FrameBus(camera, slots=4) as bus:
        consumers = [bus.add_consumer() for _ in range(3)]
        until, taken = time.monotonic() + 10, 0
        while taken < 30 and time.monotonic() < until:
            bus.pump()
            for consumer in consumers:
                frame = consumer.latest()
                if frame is not None:
                    frame.release()
                    taken += 1
        assert taken >= 30


LOSS = """
import gc, sys
sys.path[:0] = sys.argv[1:]
from test_frame_bus import FrameBus, Reader, Screen, native
from rapidshot.util.errors import RapidShotDeviceError

def capture(count):
    got = []
    for _ in range(count):
        screen.show()
        got.append(bus.pump())
    return got

screen = Screen()
bus = FrameBus(screen)
readers, idle = [Reader(bus.add_consumer()) for _ in range(2)], bus.add_consumer()
capture(1)
assert [reader.next() for reader in readers] == [1, 1]
capture(1)
held = readers[1].consumer.latest()
fence = native.require().TestFence(screen.pointer)
fence.lose_device()
del fence
assert capture(20) == [False] * 20, "not an error, however long it lasts"
for reader in readers:
    try:
        reader.consumer.latest()
    except RapidShotDeviceError:
        reader.converter = None
    else:
        raise AssertionError("a consumer was not told")
assert readers[0].consumer.latest() is None, "told once"
assert idle.latest() is None, "it has nothing to let go of"
assert capture(3) == [False] * 3, "one frame is still held"
held.release()          # and stays referenced
assert capture(2) == [True, True]
assert [reader.next() for reader in readers] == [screen.number] * 2
assert idle.latest().sequence == screen.number
assert bus.rings == 2 and bus._losses == 1

# Again, with every texture free: copying into one still works, but nobody can read it.
fence = native.require().TestFence(screen.pointer)
fence.lose_device()
del fence
assert capture(1) == [False] and bus._losses == 2
for reader in readers:
    reader.converter = None
assert capture(2) == [True, True] and bus.rings == 3
print("recovered")
"""


def test_a_real_loss_of_the_gpu_device(screen):
    """In a process of its own: the device is the whole process's."""
    here = Path(__file__).resolve().parent
    done = subprocess.run([sys.executable, "-c", LOSS, str(here.parent), str(here)],
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip().endswith("recovered"), done.stderr[-2000:]
