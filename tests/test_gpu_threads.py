"""The GPU classes on more than one thread: built on one, used and released on others.

Until rapidshot-native 0.8.0 an object released on another thread than its own was
refused, with an error nobody receives, and its GPU memory and handles leaked:
24 to 49 MB each at 1024x1024.
"""
import ctypes
import gc
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

pytest.importorskip("comtypes", reason="COM is Windows-only")

from rapidshot import GpuConverter, native  # noqa: E402
from rapidshot.util.gpu_memory import process_gpu_memory_mb  # noqa: E402
from test_letterbox import frame_of, noise  # noqa: E402,F401


def on_another_thread(work):
    """What ``work`` returned on a thread of its own, or its exception, raised here."""
    result = []

    def run():
        try:
            result.append((work(), None))
        except BaseException as error:
            result.append((None, error))
    thread = threading.Thread(target=run)
    thread.start()
    thread.join(30)
    assert result, "still running after 30 s"
    value, error = result.pop()
    if error is not None:
        raise error
    return value


@pytest.fixture
def refused(monkeypatch):
    """Errors that no caller receives, such as a refused drop's."""
    errors = []
    monkeypatch.setattr(sys, "unraisablehook", lambda info: errors.append(str(info.exc_value)))
    return errors


@pytest.fixture
def ext(refused):
    if not native.is_available():
        pytest.skip("native extension not built")
    ext = native.require()
    box = [ext.TestTexture(8, 8, bytes(256))]
    on_another_thread(box.clear)
    if refused:
        pytest.skip("this native extension ties its objects to the thread that made them")
    return ext


def texture(ext, width=1920, height=1080):
    pixels = noise(height, width, seed=width)
    return ext.TestTexture(width, height, pixels.tobytes(), shared=True, keyed_mutex=False, unkeyed=True)


def converted(ext, source, *size, **options):
    converter = ext.GpuConverter12(source.pointer, *size, **options)
    converter.process(source.pointer)
    converter.read_back()
    return converter


def preprocessed(cls, source):
    preprocessor = cls(source.pointer, 1024, 1024)
    preprocessor.process(source.pointer)
    preprocessor.read_back()        # also runs what D3D11 has queued, frees included
    return preprocessor


def tensor_moved(ext, source):
    converter = converted(ext, source, 1024, 1024)
    transfer = ext.TensorTransfer(converter)
    transfer.transfer(converter)
    return transfer


def frame_moved(ext, source):
    transfer = ext.CrossAdapterTransfer(source.pointer)
    transfer.wait_shared_fence(transfer.transfer_async(source.pointer))
    return transfer


MAKERS = {
    "GpuConverter12": lambda ext, source: converted(ext, source, 1024, 1024),
    "GpuConverter12-nv12_texture": lambda ext, source: converted(ext, source, 1920, 1080, dtype="nv12_texture"),
    "GpuPreprocessor": lambda ext, source: preprocessed(ext.GpuPreprocessor, source),
    "GpuPreprocessor12": lambda ext, source: preprocessed(ext.GpuPreprocessor12, source),
    "TensorTransfer": tensor_moved,
    "CrossAdapterTransfer": frame_moved,
    "TestTexture": lambda ext, source: texture(ext),
}


@pytest.fixture(params=MAKERS)
def make(ext, request):
    source = texture(ext)

    def make():
        return MAKERS[request.param](ext, source)
    try:
        make()
    except RuntimeError as error:
        pytest.skip(f"not on this machine: {error}")
    return make


def open_handles():
    kernel32 = ctypes.WinDLL("kernel32")
    count = ctypes.c_ulong()
    kernel32.GetProcessHandleCount(ctypes.c_void_p(-1), ctypes.byref(count))
    return count.value


def held():
    gc.collect()
    return open_handles(), sum(process_gpu_memory_mb().values())


def test_released_on_another_thread_nothing_leaks(make, refused):
    """Against the same on this thread. Three tries, because a driver also opens
    handles once, at a time of its own; a leak comes back in each."""
    def grown(release):
        handles, memory = held()
        for _ in range(12):
            release([make()])
        make()      # GpuPreprocessor: the last one is freed when the next is built
        handles_after, memory_after = held()
        return handles_after - handles, memory_after - memory

    for _ in range(3):
        make()
    tries = []
    for _ in range(3):
        # NVIDIA's driver leaves two handles for every D3D11 device that had a
        # texture, without RapidShot too, and TestTexture has a device of its own.
        here, _ = grown(lambda box: box.clear())
        handles, memory = grown(lambda box: on_another_thread(box.clear))
        tries.append((handles - here, memory))
        # Leaking, each object left at least 4 handles (one in GpuPreprocessor's
        # case) and 15 MB.
        if handles - here < 10 and memory < 60:
            break
    else:
        pytest.fail(f"handles and MB left by 12 objects, three times: {tries}")
    assert refused == []


def test_built_and_released_on_a_thread_that_is_gone(make, refused):
    """The thread that made it has ended before anyone uses it."""
    thing = on_another_thread(make)
    del thing
    assert refused == []


def test_the_garbage_collector_may_run_on_any_thread(ext, make, refused):
    """An object in a reference loop is freed by whoever triggers a collection."""
    gc.collect()
    gc.disable()
    try:
        loop = {"native": make()}
        loop["itself"] = loop
        del loop
        assert on_another_thread(gc.collect) > 0
    finally:
        gc.enable()
    assert refused == []


@pytest.mark.parametrize("options", [dict(), dict(pixel_format="nv12"),
                                     dict(pixel_format="nv12", output="texture")], ids=str)
def test_used_on_another_thread_it_gives_the_same(ext, frame_of, options):  # noqa: F811
    frames = [frame_of(noise(96, 128, seed=n)) for n in range(3)]
    try:
        expected = [GpuConverter(f, (64, 48), **options).process(f).numpy() for f in frames]
    except RuntimeError as error:
        pytest.skip(f"not on this machine: {error}")
    converter = GpuConverter(frames[0], (64, 48), **options)
    for f, right in zip(frames, expected):
        assert np.array_equal(on_another_thread(lambda: converter.process(f).numpy()), right)
        assert np.array_equal(converter.process(f).numpy(), right)
    on_another_thread(converter.close)


@pytest.mark.parametrize("use", ["process", "read_back", "transfer"])
def test_a_second_thread_is_refused_while_one_converts(ext, refused, use):
    """Not queued: it would overwrite, or read, what the first is still writing."""
    source = texture(ext)
    converter = ext.GpuConverter12(source.pointer, 1024, 1024)
    converter.process(source.pointer)
    expected = converter.read_back()
    try:
        calls = {"process": lambda: converter.process(source.pointer), "read_back": converter.read_back,
                 "transfer": (lambda t: lambda: t.transfer(converter))(ext.TensorTransfer(converter))
                 if use == "transfer" else None}
    except RuntimeError as error:
        pytest.skip(f"not on this machine: {error}")
    stop, unexpected = threading.Event(), []

    def keep_converting():
        while not stop.is_set():
            try:
                converter.process(source.pointer)
            except RuntimeError as error:
                if "in use on another thread" not in str(error):
                    unexpected.append(error)
                    return
    thread = threading.Thread(target=keep_converting)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        with pytest.raises(RuntimeError, match="in use on another thread"):
            while time.monotonic() < deadline:
                calls[use]()
    finally:
        stop.set()
        thread.join(30)
    assert not thread.is_alive() and unexpected == [] and refused == []
    converter.process(source.pointer)
    assert converter.read_back() == expected, "usable afterwards"


def test_closed_while_another_thread_converts(ext, frame_of, refused):  # noqa: F811
    """The conversion finishes; the next one says that the converter is closed."""
    f = frame_of(noise(1080, 1920))
    for _ in range(15):
        converter = GpuConverter(f, (1024, 1024))
        started = threading.Event()

        def work():
            try:
                while True:
                    converter.process(f)
                    started.set()
            except RuntimeError as error:
                return str(error)
        closer = threading.Thread(target=lambda: started.wait(30) and converter.close())
        closer.start()
        assert "closed" in on_another_thread(work)
        closer.join(30)
    assert refused == []


def test_passed_around_between_threads(ext, make, refused):
    """Four threads build, hand on and release at once."""
    handed_on = queue.Queue()
    failures = []

    def work():
        try:
            for _ in range(6):
                handed_on.put(make())
                handed_on.get(timeout=30)       # and dropped: often another thread's
        except Exception as error:
            failures.append(error)
    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
        assert not thread.is_alive()
    assert failures == [] and refused == []


WAITS_FOR_ITS_CONSUMER = """
import sys, threading, time
call = sys.argv[1]
from rapidshot import native
ext = native.require()
source = ext.TestTexture(64, 64, bytes(64 * 64 * 4), shared=True, keyed_mutex=False, unkeyed=True)
try:
    transfer, consumer = (ext.CrossAdapterTransfer(source.pointer) for _ in range(2))
except RuntimeError as error:
    sys.exit(f"not on this machine: {error}")
transfer.set_consumer_fence(consumer.shared_fence_handle)
transfer.wait_for_consumer(1)
if not call.startswith("transfer"):
    transfer.transfer_async_with_reference(source.pointer)
def signal():
    time.sleep(0.1)
    consumer.transfer_async(source.pointer)
threading.Thread(target=signal).start()
if call == "release":
    del transfer
elif call.startswith("read_back"):
    getattr(transfer, call)()
elif call == "probe_transfer_phases":
    transfer.probe_transfer_phases(source.pointer, 1, True, 0)
else:
    getattr(transfer, call)(source.pointer)
    if call == "transfer_async":        # the next one waits for this one
        transfer.transfer_async(source.pointer)
assert consumer.shared_fence_submitted == 1, "it did not wait"
print("done")
"""


@pytest.mark.parametrize("call", [
    "release", "transfer", "transfer_with_reference", "transfer_async",
    "read_back_source", "read_back_destination", "probe_transfer_phases"])
def test_a_wait_for_the_gpu_lets_python_run(ext, call):
    """The copy waits for a consumer that signals from another Python thread. In
    a process of its own, because failing means hanging: these held the
    interpreter while they waited, so that thread never ran."""
    done = subprocess.run([sys.executable, "-c", WAITS_FOR_ITS_CONSUMER, call],
                          capture_output=True, text=True, timeout=15)
    if "not on this machine" in done.stderr:
        pytest.skip(done.stderr.strip())
    assert done.stdout.strip() == "done", done.stderr
