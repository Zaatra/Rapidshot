"""What it costs to share one GPU capture between several GPU consumers.

A window redraws the whole screen about 60 times a second. Each consumer turns
frames into a 640x640 float16 tensor, the GPU's result complete.

turn:N      grab_frame(), and N converters one after the other on one thread.
bus:N       camera.share(), and N readers of tensors on a thread each.
stalled:N   One reader of tensors, and N that took a frame and never gave it back.
inline:1    The bus captured from and read by one thread: its cost without threads.

Reported per way: how old the pixels are when a consumer has its tensor (over all
consumers), the same for the last one of each frame, frames a second per
consumer, the process's CPU time per captured frame, and its GPU memory.

N converters cost N conversions of GPU time whoever starts them, so compare
bus:N with turn:N, not with bus:1.

ROADMAP § 7.5. Needs the native extension and a display.

    python benchmarks/frame_bus.py [--ways turn:4 bus:4] [--seconds 2] [--rounds 3] [--out result.json]
    python benchmarks/frame_bus.py --paused 3 [--blocks 48] [--out result.json]

The second asks one question only: what does a reader that took a frame and stopped
cost N others? ROADMAP § 7.7 allows 10% more pixel age at the 95th percentile. It
comes and goes in one process, because runs of separate processes differ by more.
"""
import argparse
import json
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_stream import WINDOW  # noqa: E402

COUNTS = (1, 2, 3, 4, 8)
WAYS = [f"{kind}:{count}" for count in COUNTS for kind in ("turn", "bus")] + ["inline:1", "stalled:3"]
SIZE = (640, 640)
WARM_UP_S = 0.5


class Consumer:
    def __init__(self):
        self.converter, self.ages = None, {}

    def take(self, frame):
        import rapidshot
        if self.converter is None:
            self.converter = rapidshot.GpuConverter(frame, SIZE, dtype="float16")
        self.converter.process(frame)
        self.note(frame)

    def note(self, frame):
        self.ages[frame.sequence] = frame.age_ms


def percentile(values, share):
    return sorted(values)[int(len(values) * share)]


def measure(way, seconds):
    import rapidshot
    from rapidshot.frame_bus import SharedFrameBus
    from rapidshot.util.gpu_memory import process_gpu_memory_mb

    kind, count = way.split(":")
    count = int(count)
    camera = rapidshot.create(output_color="BGRA")
    before = sum(process_gpu_memory_mb().values())
    consumers = [Consumer() for _ in range(1 if kind == "stalled" else count)]
    stop, failures, held = threading.Event(), [], []

    def follow(consumer, reader):
        try:
            while not stop.is_set():
                if reader.latest(0.1) is not None:
                    consumer.note(reader.frame)
        except BaseException as error:
            failures.append(error)

    def timed(step=None):
        """Run for the warm-up and the measured time; what the latter used."""
        def run(length):
            end = time.perf_counter() + length
            while time.perf_counter() < end:
                step() if step is not None else time.sleep(0.02)
        run(WARM_UP_S)
        for consumer in consumers:
            consumer.ages = {}
        cpu = time.process_time()
        run(seconds)
        return time.process_time() - cpu, sum(process_gpu_memory_mb().values()) - before

    try:
        if kind == "turn":
            def step():
                frame = camera.grab_frame()
                if frame is not None:
                    with frame:
                        for consumer in consumers:
                            consumer.take(frame)
            cpu, memory = timed(step)
        else:
            slots = len(consumers) + 1 + (count if kind == "stalled" else 0)
            with SharedFrameBus(camera, slots=slots) if kind == "inline" else camera.share(slots=slots) as bus:
                paused = [bus.frames() for _ in range(slots - 1 - len(consumers))]
                if kind == "inline":
                    reader = bus.frames()

                    def step():
                        if bus._pump():
                            with reader.latest() as frame:
                                consumers[0].take(frame)
                    cpu, memory = timed(step)
                else:
                    readers = [bus.tensors(SIZE, dtype="float16") for _ in consumers]
                    held = [reader.latest(5) for reader in paused]
                    threads = [threading.Thread(target=follow, args=pair) for pair in zip(consumers, readers)]
                    for thread in threads:
                        thread.start()
                    cpu, memory = timed()
                    stop.set()
                    for thread in threads:
                        thread.join()
                for frame in held:
                    frame.release()
        if failures:
            raise failures[0]
    finally:
        stop.set()
        camera.release()
    every = [age for consumer in consumers for age in consumer.ages.values()]
    common = set.intersection(*(set(consumer.ages) for consumer in consumers))
    last = [max(consumer.ages[number] for consumer in consumers) for number in common]
    captured = len(set.union(*(set(consumer.ages) for consumer in consumers)))
    return {"age_p50_ms": percentile(every, .5), "age_p95_ms": percentile(every, .95),
            "last_p50_ms": percentile(last, .5), "last_p95_ms": percentile(last, .95),
            "fps": len(every) / len(consumers) / seconds, "cpu_ms": cpu / captured * 1e3, "gpu_mb": memory}


def with_and_without_a_paused_reader(count, blocks, length=1.5, settle=0.3):
    """``(paused, ages)`` of each block, in the order without, with, with, without."""
    import rapidshot
    camera, seen, spans = rapidshot.create(output_color="BGRA"), [[] for _ in range(count)], []

    def follow(reader, ages):
        for _ in reader:
            ages.append((time.monotonic(), reader.frame.age_ms))

    try:
        with camera.share(slots=count + 2) as bus:
            threads = [threading.Thread(target=follow, args=(bus.tensors(SIZE, dtype="float16"), ages)) for ages in seen]
            for thread in threads:
                thread.start()
            time.sleep(length)
            for number in range(blocks):
                paused = bus.frames() if number % 4 in (1, 2) else None
                frame = paused and paused.latest(5)
                time.sleep(settle)
                started = time.monotonic()
                time.sleep(length)
                spans.append((paused is not None, started, time.monotonic()))
                if paused is not None:
                    frame.release()
                    paused.close()
        for thread in threads:
            thread.join()
    finally:
        camera.release()
    return [(paused, [age for ages in seen for at, age in ages if started <= at < ended])
            for paused, started, ended in spans]


def report_paused(count, blocks, out):
    window = subprocess.Popen([sys.executable, "-c", WINDOW, "dense", str(blocks * 2 + 15)])
    try:
        time.sleep(1.5)
        measured = with_and_without_a_paused_reader(count, blocks)
    finally:
        window.terminate()

    def compare(parts, share):
        without, paused = ([age for on, ages in parts if on is which for age in ages] for which in (False, True))
        return percentile(without, share), percentile(paused, share)

    fours, result = [measured[i:i + 4] for i in range(0, len(measured) // 4 * 4, 4)], {}
    for name, share in (("p50", .5), ("p95", .95)):
        without, paused = compare(measured, share)
        ratios = []
        for _ in range(1000):
            one, other = compare([part for four in random.choices(fours, k=len(fours)) for part in four], share)
            ratios.append(other / one)
        low, high = percentile(ratios, .025), percentile(ratios, .975)
        result[name] = {"without_ms": without, "paused_ms": paused, "ratio": paused / without, "ratio_95": [low, high]}
        print(f"age {name}: {without:.2f} ms without, {paused:.2f} ms with a paused reader, "
              f"ratio {paused / without:.3f} (95% {low:.3f} to {high:.3f})")
    if out:
        out.write_text(json.dumps({"platform": platform.platform(), "size": SIZE, "readers": count, "blocks": blocks,
                                   "tensors": sum(len(ages) for _, ages in measured), **result}, indent=2) + "\n",
                       encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ways", nargs="+", default=WAYS, help=f"of {' '.join(WAYS)}, with any number")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--paused", type=int, metavar="N", help="N readers, with and without a paused one")
    parser.add_argument("--blocks", type=int, default=48)
    options = parser.parse_args()
    if options.paused:
        report_paused(options.paused, options.blocks, options.out)
        return
    if options.one:
        print(json.dumps(measure(options.one, options.seconds)))
        return
    ways = list(options.ways)
    rows = {way: [] for way in ways}
    total = (options.seconds + WARM_UP_S + 3) * len(ways) * options.rounds
    window = subprocess.Popen([sys.executable, "-c", WINDOW, "dense", str(total + 10)])
    try:
        time.sleep(1.5)
        for number in range(options.rounds):
            for way in ways if number % 2 == 0 else reversed(ways):
                done = subprocess.run([sys.executable, __file__, "--one", way, "--seconds", str(options.seconds)],
                                      capture_output=True, text=True, timeout=60)
                if done.returncode:
                    raise SystemExit(done.stderr)
                rows[way].append(json.loads(done.stdout.splitlines()[-1]))
    finally:
        window.terminate()
    print(f"{'':10}{'age p50':>9}{'p95':>7}{'last p50':>10}{'p95':>7}{'fps':>6}{'CPU ms/frame':>14}{'GPU MB':>8}")
    for way, runs in rows.items():
        mid = {name: statistics.median(run[name] for run in runs) for name in runs[0]}
        print(f"{way:10}{mid['age_p50_ms']:9.2f}{mid['age_p95_ms']:7.2f}{mid['last_p50_ms']:10.2f}"
              f"{mid['last_p95_ms']:7.2f}{mid['fps']:6.0f}{mid['cpu_ms']:14.2f}{mid['gpu_mb']:8.0f}")
    if options.out:
        options.out.write_text(json.dumps({"platform": platform.platform(), "size": SIZE,
                                           "seconds": options.seconds, "runs": rows}, indent=2) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
