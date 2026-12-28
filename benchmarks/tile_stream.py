"""What exact changed tiles from a running stream cost, on the real screen.

Shows a window that changes about 60 times a second, and reads it three ways:

frames       ``start()``, and the consumer keeps the last frame and compares it
             with the new one tile by tile. What a program has to do without
             ``tiles=True``.
tile stream  ``start(tiles=True)`` and ``get_latest_tiles()``.
one-shot     a ``grab_tiles()`` loop, for the cost of streaming itself.

Each finds the same thing: which tiles changed. Reported per delivered frame:
CPU of the whole process, how old the pixels were once the answer was known, and
the memory the process holds. ``still`` is CPU while nothing changes, as a share
of one core. Full screen, so other changes on it count too. Needs a display.

    python benchmarks/tile_stream.py [--seconds 3] [--rounds 2] [--out result.json]
"""
import argparse
import ctypes
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WINDOW = """
import sys, tkinter as tk
kind, seconds = sys.argv[1], float(sys.argv[2])
r = tk.Tk(); r.overrideredirect(1); r.attributes("-topmost", 1)
w, h = r.winfo_screenwidth(), r.winfo_screenheight()
r.geometry(f"{w}x{h}+0+0")
c = tk.Canvas(r, width=w, height=h, highlightthickness=0, bg="#203040"); c.pack()
box = c.create_rectangle(10, 10, 90, 50, fill="#c0c0c0"); n = 0
def step():
    global n; n += 1
    if kind == "sparse": c.move(box, 6 if n % 200 < 100 else -6, 0)
    if kind == "dense": c.configure(bg=("#203040", "#213040", "#203140", "#203041")[n % 4])   # no flicker to see
    r.after(16, step)
step(); r.after(int(seconds * 1000), r.destroy); r.mainloop()
"""


def held_mb():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in "peak_ws ws qpp qp qpnp qnp pagefile peak_pagefile private".split()]
    counters = Counters(cb=ctypes.sizeof(Counters))
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(counters), counters.cb)
    return counters.private / 2 ** 20


def changed_tiles(old, new):
    height, width = new.shape[:2]
    return [(x, y) for y in range(0, height, 128) for x in range(0, width, 128)
            if old[y:y + 128, x:x + 128].tobytes() != new[y:y + 128, x:x + 128].tobytes()]


def measure(way, seconds):
    import rapidshot
    from rapidshot.frame import _qpc_freq, _qpc_now
    before = held_mb()
    camera = rapidshot.create(output_color="BGRA")
    if way != "one-shot":
        camera.start(target_fps=0, tiles=way == "tile stream")
    last, frames, tiles, ages, held = None, 0, 0, [], 0.0

    def step():
        nonlocal last, frames, tiles
        if way == "frames":
            image, frame_id = camera.get_latest_frame(with_id=True)
            if image is None:
                return
            tiles += len(changed_tiles(last, image)) if last is not None else 0
            last = image
        else:
            frame = camera.get_latest_tiles() if way == "tile stream" else camera.grab_tiles()
            if frame is None:
                return
            with frame:
                tiles += len(frame.changes.indices)
                frame_id = frame.frame_id
        frames += 1
        ages.append((_qpc_now() - frame_id.timestamp_qpc) / _qpc_freq() * 1000)

    warm = time.perf_counter() + 0.4
    while time.perf_counter() < warm:
        step()
    frames, tiles, ages = 0, 0, []
    cpu, started = time.process_time(), time.perf_counter()
    while time.perf_counter() < started + seconds:
        step()
    cpu, wall = time.process_time() - cpu, time.perf_counter() - started
    held = held_mb() - before
    camera.release()
    return {"frames": frames, "tiles_per_frame": tiles / max(1, frames), "cpu_ms_per_frame": cpu * 1000 / max(1, frames),
            "cpu_share": cpu / wall, "held_mb": held,
            "age_ms_p50": float(np.percentile(ages, 50)) if ages else None,
            "age_ms_p95": float(np.percentile(ages, 95)) if ages else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if options.one:
        print(json.dumps(measure(options.one[0], options.seconds)))
        return
    ways, results = ["frames", "tile stream", "one-shot"], []
    for kind in ("sparse", "dense", "still"):
        for number in range(options.rounds):
            # In turn, each in its own process, so none inherits another's memory.
            for way in ways[number % 3:] + ways[:number % 3]:
                window = subprocess.Popen([sys.executable, "-c", WINDOW, kind, str(options.seconds + 3.5)])
                try:
                    time.sleep(0.8)
                    output = subprocess.run([sys.executable, __file__, "--one", way, kind, "--seconds",
                                             str(options.seconds)], capture_output=True, text=True, check=True)
                finally:
                    window.terminate()
                    window.wait()
                results.append(dict(json.loads(output.stdout.splitlines()[-1]), way=way, content=kind))
        for way in ways:
            runs = [r for r in results if r["way"] == way and r["content"] == kind]
            if kind == "still":
                print(f"still   {way:12} CPU " + ", ".join(f"{r['cpu_share']:.2%}" for r in runs))
                continue
            print(f"{kind:7} {way:12} CPU/frame " + ", ".join(f"{r['cpu_ms_per_frame']:.2f}" for r in runs)
                  + " ms   age p50 " + ", ".join(f"{r['age_ms_p50']:.1f}" for r in runs)
                  + "  p95 " + ", ".join(f"{r['age_ms_p95']:.1f}" for r in runs)
                  + " ms   holds " + ", ".join(f"{r['held_mb']:.0f}" for r in runs)
                  + " MB   frames " + ", ".join(str(r["frames"]) for r in runs)
                  + f"   {np.mean([r['tiles_per_frame'] for r in runs]):.0f} tiles", flush=True)
    if options.out:
        options.out.write_text(json.dumps({
            "python": platform.python_version(), "numpy": np.__version__, "processor": platform.processor(),
            "seconds": options.seconds, "results": results}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
