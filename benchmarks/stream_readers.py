"""Whether consumers of one ``start(tiles=True)`` stream slow each other down.

Measures one reader (the same work each time: take a frame, note its age, finish
it) in different company, on the real screen:

alone        no other reader
with 3       three more readers doing the same, each on its own thread
3 stalled    three more readers that each took one frame and never came back
3 regions    three more readers, each of a region that lines up with no
             captured tile
a region     the measured reader itself has one, nearly the whole screen: the most
             comparing a region can cost
copying      for comparison, without tile streaming: one frame stream, and four
             threads that each compare every frame with their own copy

Age is how old the pixels were once the reader knew what had changed. CPU is the
whole process, per captured frame. Needs a display; shows a full-screen window.

    python benchmarks/stream_readers.py [--seconds 3] [--rounds 2]
        [--only alone "a region"] [--out result.json]
"""
import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tile_stream import WINDOW, changed_tiles, held_mb  # noqa: E402

COMPANY = ("alone", "with 3", "3 stalled", "3 regions", "a region", "copying")


def measure(company, seconds):
    import rapidshot
    from rapidshot.frame import _qpc_freq, _qpc_now
    before = held_mb()
    camera = rapidshot.create(output_color="BGRA")
    camera.start(target_fps=0, tiles=company != "copying")
    stop, ages, threads, stalled = threading.Event(), [], [], []

    def age(frame_id):
        return (_qpc_now() - frame_id.timestamp_qpc) / _qpc_freq() * 1000

    def read(source, note):
        while not stop.is_set():
            frame = source.get_latest_tiles()
            if frame is not None:
                with frame:
                    len(frame.changes.indices)
                if note:
                    ages.append(age(frame.frame_id))

    # One hands each frame to the others, as a program has to do for itself.
    newest, arrived = [None, None], threading.Condition()

    def distribute():
        while not stop.is_set():
            image, frame_id = camera.get_latest_frame(with_id=True)
            with arrived:
                if image is not None:
                    newest[:] = image, frame_id
                arrived.notify_all()

    def compare(note):
        last = seen = None
        while not stop.is_set():
            with arrived:
                arrived.wait_for(lambda: newest[1] != seen or stop.is_set(), 1)
                image, frame_id = newest
            if image is None or frame_id == seen:
                continue
            if last is not None:
                changed_tiles(last, image)
            last, seen = image, frame_id
            if note:
                ages.append(age(frame_id))

    if company == "copying":
        jobs = [(distribute, ())] + [(compare, (n == 0,)) for n in range(4)]
    else:
        width, height = camera.width, camera.height
        measured = camera if company != "a region" else camera.add_reader(region=(3, 5, width - 4, height - 6))
        jobs = [(read, (measured, True))]
        if company == "3 regions":
            regions = (3, 5, 400, 300), (width // 3, height // 3, width - 50, height - 50), (70, 70, 135, 135)
            jobs += [(read, (camera.add_reader(region=region), False)) for region in regions]
        if company == "with 3":
            jobs += [(read, (camera.add_reader(), False)) for _ in range(3)]
        if company == "3 stalled":
            for _ in range(3):
                reader = camera.add_reader()
                stalled.append((reader, reader.get_latest_tiles()))
    for job, arguments in jobs:
        threads.append(threading.Thread(target=job, args=arguments))
        threads[-1].start()
    time.sleep(0.4)
    ages.clear()
    captured, cpu = camera.stream_stats["frames_captured"], time.process_time()
    time.sleep(seconds)
    captured, cpu = camera.stream_stats["frames_captured"] - captured, time.process_time() - cpu
    noted, held = list(ages), held_mb() - before
    stop.set()
    for thread in threads:
        thread.join()
    camera.release()
    return {"captured": captured, "read": len(noted), "cpu_ms_per_frame": cpu * 1000 / max(1, captured), "held_mb": held,
            "age_ms_p50": float(np.percentile(noted, 50)), "age_ms_p95": float(np.percentile(noted, 95))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--only", nargs="+", choices=COMPANY, default=COMPANY, metavar="COMPANY")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--one", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if options.one:
        print(json.dumps(measure(options.one, options.seconds)))
        return
    results = []
    for kind in ("sparse", "dense"):
        for number in range(options.rounds):
            turn = number % len(options.only)
            for company in (*options.only[turn:], *options.only[:turn]):
                window = subprocess.Popen([sys.executable, "-c", WINDOW, kind, str(options.seconds + 4)])
                try:
                    time.sleep(0.8)
                    output = subprocess.run([sys.executable, __file__, "--one", company, "--seconds",
                                             str(options.seconds)], capture_output=True, text=True, check=True)
                finally:
                    window.terminate()
                    window.wait()
                results.append(dict(json.loads(output.stdout.splitlines()[-1]), company=company, content=kind))
        for company in options.only:
            runs = [r for r in results if r["company"] == company and r["content"] == kind]

            def show(key, digits):
                return ", ".join(f"{r[key]:.{digits}f}" for r in runs)

            print(f"{kind:7} {company:10} age p50 {show('age_ms_p50', 2)}  p95 {show('age_ms_p95', 2)} ms   "
                  f"CPU/frame {show('cpu_ms_per_frame', 2)} ms   holds {show('held_mb', 0)} MB   "
                  f"captured {show('captured', 0)}  read {show('read', 0)}", flush=True)
    if options.out:
        options.out.write_text(json.dumps({
            "python": platform.python_version(), "numpy": np.__version__, "processor": platform.processor(),
            "seconds": options.seconds, "results": results}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
