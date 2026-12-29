"""Does converting the next frame while CUDA reads the last one give younger results?

The open experiment of ROADMAP 2.11. A GpuTensor is one buffer: before the next
process(), its reader calls tensor.sync(), which waits for all CUDA work. Five ways:

sync        today: process() waits for the conversion, tensor.sync() for CUDA.
fence       one buffer. CUDA waits for the conversion on the GPU, through a shared
            D3D12 fence, so the CPU does not sit between the two.
two         two converters in turn, no fence. The next frame is converted while CUDA
            reads the last. Any application can do this today.
two-fence   both.
timed       both, but the next frame is taken only when CUDA is about to finish. A frame
            taken earlier waits its turn, and gets older meanwhile.

There is no fence for the other direction. A conversion that waited on the GPU for
CUDA to leave the buffer would have to keep a frame chosen before the buffer was
free, which is older than one chosen afterwards.

First a check, on frames that hold their own number: every way, 10,000 frames, each
value of the tensor compared at the start and at the end of the CUDA work. Two ways
broken on purpose must be caught, or the check proves nothing. Then the pixel age of
finished results, with a stand-in for a model that keeps CUDA busy for 2, 8 and 20 ms.
A window covers the display meanwhile; leave the PC alone.

It ships only if results are younger and no frame is wrong. "Younger" here: p50 lower
in every pass than in any pass of sync, and p95 no higher.

Needs CuPy, the native extension from this branch, and capture on the NVIDIA GPU
(NVIDIA-only mode on a hybrid laptop).

    python benchmarks/cuda_overlap.py --out cuda-overlap-rtx4060.json

--stand-in runs the same loops without CUDA, to test this script. Its numbers mean
nothing.
"""
import argparse
import collections
import concurrent.futures
import ctypes
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SIZE = 640
CELLS = slice(4, 384, 8)        # the middles of the marker's 48 cells
Way = collections.namedtuple("Way", "buffers fence timed", defaults=[False])
WAYS = {"sync": Way(1, False), "fence": Way(1, True), "two": Way(2, False), "two-fence": Way(2, True),
        "timed": Way(2, True, timed=True)}
BROKEN = ("stale", "overwritten")
WARM_UP_S = 0.5


class Cuda:
    """The work on the tensor: read it, be busy, read it again, bring both to the CPU."""
    name = "cuda"

    def __init__(self):
        import cupy as cp
        self.cp = cp
        self.busy_work = cp.linspace(0, 1, 4_000_000, dtype=cp.float32)
        self.outputs = collections.deque()
        for _ in range(8):
            memory = cp.cuda.alloc_pinned_memory(2 * 48 * 4)
            self.outputs.append((cp.empty((2, 48), cp.float32), memory,
                                 np.frombuffer(memory, np.float32, 96).reshape(2, 48)))
        self.step_ms = None

    def attach(self, buffer):
        from cuda_semaphore import CudaFence
        buffer.array = buffer.tensor.to_cupy()
        buffer.fence = CudaFence(buffer.converter._impl, self.cp)

    def calibrate(self):
        """How long one step of the busy work takes, once the GPU has clocked up."""
        for steps in (200, 200):
            begin, end = self.cp.cuda.Event(), self.cp.cuda.Event()
            begin.record()
            self._work(steps)
            end.record()
            end.synchronize()
            self.step_ms = self.cp.cuda.get_elapsed_time(begin, end) / steps

    def _work(self, steps):
        for _ in range(steps):
            self.cp.sin(self.busy_work, out=self.busy_work)

    def _look(self, array, whole, out):
        if whole:
            out[0], out[1] = array.min(), array.max()
        else:
            out[:] = array[1, 1, 8, CELLS]

    def launch(self, buffer, value, busy_ms, whole):
        """Returns at once. ``value`` is what the fence must reach first, or None."""
        cp = self.cp
        out, memory, seen = self.outputs[0]
        self.outputs.rotate(-1)
        if value is not None:
            buffer.fence.wait(value)
        begin, end = cp.cuda.Event(), cp.cuda.Event()
        begin.record()
        self._look(buffer.array, whole, out[0])
        looked = cp.cuda.Event()
        looked.record()
        self._work(round(busy_ms / self.step_ms))
        self._look(buffer.array, whole, out[1])
        end.record()
        out.data.copy_to_host_async(ctypes.c_void_p(memory.ptr), out.nbytes)
        ready = cp.cuda.Event()
        ready.record()
        return SimpleNamespace(
            done=lambda: ready.done, wait=ready.synchronize, looked=looked.synchronize, seen=lambda: seen.copy(),
            work_ms=lambda: cp.cuda.get_elapsed_time(begin, end))

    def sync(self, buffer):
        buffer.tensor.sync()

    def close(self, buffers):
        self.cp.cuda.runtime.deviceSynchronize()
        for buffer in buffers:
            buffer.fence.close()
            buffer.array = None

    def describe(self):
        cp = self.cp
        return {"gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
                "cuda_driver": cp.cuda.runtime.driverGetVersion(), "cupy": cp.__version__}


class StandIn:
    """One thread for the CUDA stream, reading through read_back(). That is queued behind
    the conversion, so it does not show whether waiting for the fence is needed."""
    name = "stand-in"

    def __init__(self):
        self.stream = concurrent.futures.ThreadPoolExecutor(1)

    def attach(self, buffer):
        buffer.converter._impl.shared_fence_handle

    def calibrate(self):
        pass

    def _look(self, buffer, whole):
        pixels = patiently(buffer.converter._impl.read_back)
        array = np.frombuffer(pixels, np.float16).reshape(buffer.converter._capacity_shape)
        out = np.zeros(48, np.float32)
        if whole:
            some = array[..., ::16, ::16]       # NumPy is slow with float16
            out[:2] = some.min(), some.max()
        else:
            out[:] = array[1, 1, 8, CELLS]
        return out

    def launch(self, buffer, value, busy_ms, whole):
        looked = threading.Event()

        def work():
            while value is not None and buffer.converter._impl.shared_fence_completed < value:
                time.sleep(0)
            begun = time.perf_counter()
            first = self._look(buffer, whole)
            looked.set()
            time.sleep(busy_ms / 1000)
            seen = np.stack([first, self._look(buffer, whole)])
            return seen, (time.perf_counter() - begun) * 1000
        future = self.stream.submit(work)
        return SimpleNamespace(done=future.done, wait=future.result, looked=looked.wait, seen=lambda: future.result()[0],
                               work_ms=lambda: future.result()[1])

    def sync(self, buffer):
        self.stream.submit(int).result()

    def close(self, buffers):
        self.sync(None)

    def describe(self):
        return {"gpu": None}


def patiently(call, *args, **kwargs):
    """Only a way broken on purpose uses one converter from two threads at once."""
    while True:
        try:
            return call(*args, **kwargs)
        except RuntimeError as error:
            if "in use on another thread" not in str(error):
                raise
            time.sleep(0)


class Buffer:
    """A converter, its tensor, and what the engine attached to them."""

    def __init__(self, engine, frame, regions):
        import rapidshot
        self.converter = rapidshot.GpuConverter(frame, (SIZE, SIZE), dtype="float16", batch=len(regions))
        self.regions = regions
        self.tensor = self.converter.process(frame, regions=regions)
        engine.attach(self)

    def convert(self, frame, wait):
        """The fence value to wait for, or None if the conversion is finished."""
        impl = self.converter._impl
        if wait:
            patiently(self.converter.process, frame, regions=self.regions)
            return None
        # GpuConverter.process() has no such option, and gets none unless this
        # experiment succeeds.
        self.converter._impl = NotWaiting(impl)
        try:
            patiently(self.converter.process, frame, regions=self.regions)
        finally:
            self.converter._impl = impl
        return impl.shared_fence_submitted

    def finish(self):
        """The captured frame may be released after this."""
        self.converter._impl.wait_submitted()


class NotWaiting:
    def __init__(self, impl):
        self.impl = impl

    def __getattr__(self, name):
        return getattr(self.impl, name)

    def process(self, *args, **kwargs):
        return self.impl.process(*args, wait=False, held=True, **kwargs)


# -- are the frames right? ----------------------------------------------------

def numbered_frames(count=8, width=1920, height=1080):
    """Frames of one colour each, and that colour as the tensor has it."""
    from rapidshot import native
    from rapidshot._frame_bus import _texture_at
    from rapidshot.frame import Frame
    made = []
    for index in range(count):
        level = 20 + index * 30
        image = np.full((height, width, 4), level, np.uint8)
        texture = native.require().TestTexture(width, height, image.tobytes(), shared=True,
                                               keyed_mutex=False, unkeyed=True)
        frame = Frame(texture=_texture_at(texture.pointer), on_release=lambda: None,
                      region=(0, 0, width, height), rotation_angle=0, source_id=index + 1)
        made.append((frame, level / 255, texture))
    return made


def check(engine, buffers, frames, name, count):
    """How many of ``count`` results held anything but their own frame."""
    broken = name in BROKEN
    way = WAYS["fence" if broken else name]
    free, flying, wrong = collections.deque(buffers[:way.buffers]), collections.deque(), 0

    def collect():
        nonlocal wrong
        buffer, job, level = flying.popleft()
        job.wait()
        wrong += bool((np.abs(job.seen()[:, :2] - level) > 0.002).any())
        if name != "overwritten":
            free.append(buffer)

    for index in range(count):
        frame, level, _ = frames[index % len(frames)]
        buffer = free[0] if name == "overwritten" else free.popleft()
        busy_ms = (0, 0.3, 1.0)[index % 3]
        if name == "stale":     # read before the conversion, which not waiting may do
            job = engine.launch(buffer, None, busy_ms, whole=True)
            job.looked()
            buffer.convert(frame, wait=False)
        else:
            value = buffer.convert(frame, wait=not way.fence)
            job = engine.launch(buffer, value, busy_ms, whole=True)
        flying.append((buffer, job, level))
        if name == "sync":
            engine.sync(buffer)
        while flying and (not free or len(flying) > 2):
            collect()
    while flying:
        collect()
    for buffer in buffers:
        buffer.finish()
    return wrong


def check_all(engine, count):
    frames = numbered_frames()
    buffers = [Buffer(engine, frames[0][0], [(0, 0, 1920, 1080)] * 4) for _ in range(2)]
    result = {"frames": count, "wrong": {}, "caught_when_broken": {}}
    for name in WAYS:
        result["wrong"][name] = check(engine, buffers, frames, name, count)
        print(f"  {name:10} {result['wrong'][name]} wrong of {count}", flush=True)
    for name in BROKEN:
        tried = min(count, 300)
        caught = check(engine, buffers, frames, name, tried)
        result["caught_when_broken"][name] = caught
        print(f"  {name:10} {caught} of {tried} caught (broken on purpose)"
              + ("" if caught else ": THE CHECK CANNOT SEE THIS MISTAKE"), flush=True)
    engine.close(buffers)
    return result


# -- how old are the results? -------------------------------------------------

def decode(cells):
    """The frame number in a row of the tensor, by the reader the harness uses."""
    from rapidshot.util.pixel_age import CELL, MARKER_BITS, MARKER_HEIGHT, decode_marker
    pixels = np.repeat(np.rint(cells * 255), CELL).astype(np.uint8)[None, :, None]
    return decode_marker(np.broadcast_to(pixels, (MARKER_HEIGHT, MARKER_BITS * CELL, 3)), np)


def measure(engine, buffers, camera, name, busy_ms, seconds, now):
    """(frame number, when its result was there) for each new frame, and the rest."""
    way = WAYS[name]
    free, flying = collections.deque(buffers[:way.buffers]), collections.deque()
    ready, wrong, unreadable, convert_ms, work_ms, seen = [], 0, 0, [], [], set()
    launched = finished = 0.0
    start = time.perf_counter()
    cpu = time.process_time()

    def collect():
        nonlocal wrong, unreadable, cpu, finished
        at = now()
        finished = time.perf_counter()
        buffer, job, begun = flying.popleft()
        first, last = (decode(cells) for cells in job.seen())
        free.append(buffer)
        if begun < WARM_UP_S:
            cpu = time.process_time()
            seen.add(first)
        elif first is None or last is None:
            unreadable += 1
        elif first != last:
            wrong += 1
        elif first not in seen:
            seen.add(first)
            ready.append((first, at))
        work_ms.append(job.work_ms())

    while time.perf_counter() - start < WARM_UP_S + seconds:
        if flying and flying[0][1].done():
            collect()
            continue
        if not free:
            flying[0][1].wait()
            continue
        if way.timed and flying and work_ms:
            # Its end, from the ones before it, less the time a conversion takes.
            early = statistics.median(convert_ms[-15:]) + 0.3
            if (time.perf_counter() - max(launched, finished)) * 1000 < statistics.median(work_ms[-15:]) - early:
                time.sleep(0)
                continue
        camera.timeout_ms = 0 if flying else 8
        frame = camera.grab_frame()
        if frame is None:
            continue
        with frame:
            buffer = free.popleft()
            begun = time.perf_counter()
            value = buffer.convert(frame, wait=not way.fence)
            if value is not None:
                job = engine.launch(buffer, value, busy_ms, whole=False)
                buffer.finish()
            convert_ms.append((time.perf_counter() - begun) * 1000)
        if value is None:
            job = engine.launch(buffer, None, busy_ms, whole=False)
        flying.append((buffer, job, begun - start))
        launched = time.perf_counter()
        if name == "sync":
            engine.sync(buffer)
            job.wait()
            collect()
    while flying:
        flying[0][1].wait()
        collect()
    return SimpleNamespace(ready=ready, grabbed=len(convert_ms), wrong=wrong, unreadable=unreadable, seconds=seconds,
                           cpu_ms=1000 * (time.process_time() - cpu) / max(1, len(ready)),
                           convert_ms=statistics.median(convert_ms or [0]), work_ms=statistics.median(work_ms or [0]))


class EmptyPass(RuntimeError):
    pass


def summary(run, log):
    ages = sorted(age for age in (log.age(number, at) for number, at in run.ready) if age is not None)
    if not ages:
        raise EmptyPass(f"{run.grabbed} frames captured, {len(run.ready)} of them new and readable, "
                        f"{run.unreadable} unreadable, {run.wrong} wrong")
    return {"p50_ms": round(ages[len(ages) // 2], 2), "p95_ms": round(ages[int(len(ages) * .95)], 2),
            "frames_per_s": round(len(run.ready) / run.seconds, 1), "wrong": run.wrong,
            "unreadable": run.unreadable, "cpu_ms_per_frame": round(run.cpu_ms, 2),
            "convert_ms": round(run.convert_ms, 2), "work_ms": round(run.work_ms, 2)}


def compare(passes, base):
    """Each number of sync's passes against each of this way's; no averages."""
    ours, theirs = ([one["p50_ms"] for one in some] for some in (passes, base))
    tail = statistics.median(one["p95_ms"] for one in passes) <= statistics.median(one["p95_ms"] for one in base)
    if max(ours) < min(theirs):
        return "younger" if tail else "younger, with a worse p95"
    return "older" if min(ours) > max(theirs) else "no clear difference"


def live(engine, args):
    import rapidshot
    from rapidshot._bench.ai_ingestion import HealthGuard, RunLogs
    from rapidshot._bench.section7 import VisualSource, display_mode
    from rapidshot.util.pixel_age import PresentLog, qpc_clock
    now, frequency = qpc_clock()
    mode = display_mode()
    logs = RunLogs(out=args.logs / "run.json")
    source = VisualSource(logs, SimpleNamespace(motion_fps=float(min(240, mode["refresh_hz"])), workload="motion",
                                                width=mode["width"], height=mode["height"], scene=None),
                          HealthGuard(logs))
    camera = log = None
    buffers, rows, empty = [], [], []
    try:
        source.start()
        log = PresentLog(source.present_log, frequency)
        camera = rapidshot.create(output_color="BGRA")
        frame = None
        while frame is None:
            source.check()
            frame = camera.grab_frame()
        with frame:
            regions = [(0, 0, frame.width, frame.height), (0, 0, SIZE, SIZE)]
            buffers = [Buffer(engine, frame, regions) for _ in range(2)]
        for busy_ms in args.busy:
            passes = {name: [] for name in WAYS}
            for number in range(args.passes):
                names = list(WAYS)
                for name in names[number % len(names):] + names[:number % len(names)]:
                    while True:
                        source.check()
                        run = measure(engine, buffers, camera, name, busy_ms, args.seconds, now)
                        try:
                            passes[name].append(summary(run, log))
                            break
                        except EmptyPass as error:      # seen once in ten runs, cause unknown
                            empty.append(f"{name} at {busy_ms:g} ms: {error}")
                            print(f"  nothing to time, repeated: {empty[-1]}", flush=True)
                            if len(empty) == 3:
                                raise RuntimeError("three passes with nothing to time; is the test window covered, "
                                                   "or on another display than the captured one?") from None
            print(f"\nCUDA busy for {busy_ms:g} ms")
            for name, some in passes.items():
                verdict = None if name == "sync" else compare(some, passes["sync"])
                rows.append({"busy_ms": busy_ms, "way": name, "against_sync": verdict, "passes": some})
                p50, p95, fps = ([one[key] for one in some] for key in ("p50_ms", "p95_ms", "frames_per_s"))
                print(f"  {name:10} p50 {min(p50):6.2f}-{max(p50):.2f} ms   p95 {statistics.median(p95):6.2f}   "
                      f"{statistics.median(fps):6.1f} frames/s   {sum(one['wrong'] for one in some)} wrong   "
                      f"{verdict or ''}", flush=True)
    finally:
        engine.close(buffers)
        for resource in (camera, log, source):
            if resource is not None:
                getattr(resource, "release", None) and resource.release()
                getattr(resource, "close", None) and resource.close()
    return {"display": mode, "source_frames_per_s": source.rates, "empty_passes": empty, "rows": rows}


def conclusion(payload):
    if payload["engine"] != "cuda":
        return "a stand-in for CUDA: this says nothing about CUDA"
    checked, rows = payload.get("check"), (payload.get("live") or {}).get("rows", [])
    wrong = sum(one["wrong"] + one["unreadable"] for row in rows for one in row["passes"])
    if checked and any(checked["wrong"].values()) or wrong:
        return "wrong or unreadable frames: do not ship"
    if not checked or not all(checked["caught_when_broken"].values()) or checked["frames"] < 10_000 or \
            not rows or min(len(row["passes"]) for row in rows) < 5:
        return "incomplete: run both parts, with 10,000 frames and 5 passes, and see that both broken ways are caught"
    best = [name for name, way in WAYS.items()
            if way.fence and all(row["against_sync"] == "younger" for row in rows if row["way"] == name)]
    if best:
        return f"younger at every load, no wrong frame: {', '.join(best)} may ship"
    return "no way with a fence is younger at every load: leave it out, and drop the shared fence"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stand-in", action="store_true", help="no CUDA; tests this script only")
    parser.add_argument("--frames", type=int, default=10_000, help="frames of the check, for each way; 0 skips it")
    parser.add_argument("--busy", type=float, nargs="+", default=[2, 8, 20], help="ms of CUDA work for each frame")
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--passes", type=int, default=5, help="0 skips the live part")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--logs", type=Path, default=Path("build/cuda-overlap"))
    args = parser.parse_args(argv)
    from rapidshot import CrossAdapterRequired, native
    if not hasattr(native.require().GpuConverter12, "shared_fence_handle"):
        parser.exit(2, "this rapidshot-native has no shared fence; build native/ from this branch\n")
    if args.stand_in:
        engine = StandIn()
    else:
        try:
            engine = Cuda()
        except ImportError as error:
            parser.exit(2, f"needs CuPy, as in pip install cupy-cuda12x ({error})\n")
    engine.calibrate()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    payload = {"engine": engine.name, "date": time.strftime("%Y-%m-%d"), "commit": commit,
               "windows": platform.version(), "native": native.extension_version(), **engine.describe()}
    print(f"{payload['engine']}, {payload['gpu']}, commit {commit}", flush=True)
    try:
        if args.frames:
            print("frames that hold their own number:", flush=True)
            payload["check"] = check_all(engine, args.frames)
        if args.passes:
            payload["live"] = live(engine, args)
    except CrossAdapterRequired as error:
        parser.exit(2, f"{error}\nSwitch the laptop to NVIDIA-only mode for this one.\n")
    payload["conclusion"] = conclusion(payload)
    print(f"\n{payload['conclusion']}")
    if args.out:
        args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
