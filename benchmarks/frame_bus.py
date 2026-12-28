"""What it costs to share one GPU capture between several GPU consumers.

A window redraws the whole screen about 60 times a second. Each consumer turns
frames into a 640x640 float16 tensor on a thread of its own, the GPU's result
complete. Reported for the measured consumer: how old the pixels are by then,
frames a second, and for the process its CPU time per captured frame and its GPU
memory.

direct        grab_frame() and convert, one consumer: no copy, no sharing.
in turn       the same loop converting each frame four times, for four models.
bus alone     FrameBus with one consumer.
bus with 3    ... and three more that convert every frame.
bus stalled   ... and three that took a frame and never gave it back.

A prototype (ROADMAP § 7.5). Needs the native extension and a display.

    python benchmarks/frame_bus.py [--seconds 3] [--rounds 3] [--out result.json]
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_stream import WINDOW  # noqa: E402

WAYS = ("direct", "in turn", "bus alone", "bus with 3", "bus stalled")
SIZE = (640, 640)


def converted(converter, frame):
    import rapidshot
    if converter is None:
        converter = rapidshot.GpuConverter(frame, SIZE, dtype="float16")
    converter.process(frame)
    return converter


def measure(way, seconds):
    import rapidshot
    from rapidshot._frame_bus import FrameBus
    from rapidshot.util.gpu_memory import process_gpu_memory_mb

    camera = rapidshot.create(output_color="BGRA")
    before = sum(process_gpu_memory_mb().values())
    ages, stop, held, others = [], threading.Event(), [], []
    captured = 0

    def follow(consumer):
        converter = None
        while not stop.is_set():
            frame = consumer.latest(0.1)
            if frame is not None:
                with frame:
                    converter = converted(converter, frame)

    try:
        if way in ("direct", "in turn"):
            converters = [None] * (1 if way == "direct" else 4)
            warm = time.perf_counter() + 0.5
            started = cpu = None
            while started is None or time.perf_counter() < started + seconds:
                if started is None and time.perf_counter() > warm:
                    started, cpu = time.perf_counter(), time.process_time()
                    ages.clear()
                frame = camera.grab_frame()
                if frame is None:
                    continue
                with frame:
                    for index in range(len(converters)):
                        converters[index] = converted(converters[index], frame)
                    ages.append(frame.age_ms)
            cpu, captured = time.process_time() - cpu, len(ages)
        else:
            with FrameBus(camera, slots=6) as bus:
                measured = bus.add_consumer()
                more = [bus.add_consumer() for _ in range(3 if way != "bus alone" else 0)]
                bus.start()
                if way == "bus stalled":
                    held = [consumer.latest(5) for consumer in more]
                else:
                    others = [threading.Thread(target=follow, args=(consumer,)) for consumer in more]
                    for thread in others:
                        thread.start()
                converter, warm = None, time.perf_counter() + 0.5
                started = cpu = None
                while started is None or time.perf_counter() < started + seconds:
                    if started is None and time.perf_counter() > warm:
                        started, cpu = time.perf_counter(), time.process_time()
                        captured = bus._ring.counters[0]
                        ages.clear()
                    frame = measured.latest(0.1)
                    if frame is not None:
                        with frame:
                            converter = converted(converter, frame)
                            ages.append(frame.age_ms)
                cpu, captured = time.process_time() - cpu, bus._ring.counters[0] - captured
                assert bus._ring.counters[1] == 0
                memory = sum(process_gpu_memory_mb().values()) - before
                stop.set()
                for thread in others:
                    thread.join()
                for frame in held:
                    frame.release()
        if way in ("direct", "in turn"):
            memory = sum(process_gpu_memory_mb().values()) - before
    finally:
        stop.set()
        camera.release()
    ages.sort()
    return {"age_p50_ms": ages[len(ages) // 2], "age_p95_ms": ages[int(len(ages) * 0.95)],
            "fps": len(ages) / seconds, "captured_fps": captured / seconds,
            "cpu_ms": cpu / max(1, captured) * 1e3, "gpu_mb": memory}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=WAYS)
    parser.add_argument("--one", choices=WAYS, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.one:
        print(json.dumps(measure(options.one, options.seconds)))
        return
    ways = tuple(options.ways)
    rows = {way: [] for way in ways}
    total = (options.seconds + 3) * len(ways) * options.rounds
    window = subprocess.Popen([sys.executable, "-c", WINDOW, "dense", str(total + 10)])
    try:
        time.sleep(1.5)
        for number in range(options.rounds):
            for way in ways[number % len(ways):] + ways[:number % len(ways)]:
                done = subprocess.run([sys.executable, __file__, "--one", way, "--seconds", str(options.seconds)],
                                      capture_output=True, text=True, timeout=60)
                if done.returncode:
                    raise SystemExit(done.stderr)
                rows[way].append(json.loads(done.stdout.splitlines()[-1]))
    finally:
        window.terminate()
    print(f"{'':13}{'age p50':>9}{'p95':>7}{'fps':>7}{'captured':>10}{'CPU ms/frame':>14}{'GPU MB':>8}")
    for way, runs in rows.items():
        mid = {name: statistics.median(run[name] for run in runs) for name in runs[0]}
        print(f"{way:13}{mid['age_p50_ms']:9.2f}{mid['age_p95_ms']:7.2f}{mid['fps']:7.0f}{mid['captured_fps']:10.0f}"
              f"{mid['cpu_ms']:14.2f}{mid['gpu_mb']:8.0f}")
    if options.out:
        options.out.write_text(json.dumps({"platform": platform.platform(), "size": SIZE,
                                           "seconds": options.seconds, "runs": rows}, indent=2) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
