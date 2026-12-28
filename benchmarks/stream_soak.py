"""Does a running tile stream keep growing, and does its memory limit hold?

Streams the primary screen to three readers at once: one that keeps up, one that
wants a region twice a second, and one that never reads. Once per interval it
writes a line with what ``camera.memory_stats()`` says and what Windows says about the
process: private memory, handles and GDI/USER objects. The end is a slope for
each, from a straight line through the second half.

If private memory grows and ``total_bytes`` does not, the growth is outside what
the library keeps: the driver, Windows, the allocator or Python.

    python benchmarks/stream_soak.py --hours 24 --out soak.jsonl     # use the PC as usual
    python benchmarks/stream_soak.py --hours 0.01 --busy             # a busy screen of its own

Ctrl+C ends it early and still reports. The display has to stay on: nothing is
captured while it sleeps, and the recovery from that is part of the run.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_stream import WINDOW, held_mb  # noqa: E402


def process_numbers():
    kernel, user = ctypes.windll.kernel32, ctypes.windll.user32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    process, handles = ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_ulong()
    kernel.GetProcessHandleCount(process, ctypes.byref(handles))
    return {"private_mb": held_mb() * 2 ** 20 / 1e6, "handles": handles.value,
            "gdi": user.GetGuiResources(process, 0), "user": user.GetGuiResources(process, 1)}


def slope_per_hour(rows, name):
    half = rows[len(rows) // 2:]
    if len(half) < 3:
        return None
    return round(float(np.polyfit([row["s"] / 3600 for row in half], [row[name] for row in half], 1)[0]), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--every", type=float, help="Seconds between lines. Default: 60, or 200 lines in all.")
    parser.add_argument("--limit", type=float, help="max_memory_mb for the stream")
    parser.add_argument("--busy", action="store_true", help="Show a window that redraws the whole screen")
    parser.add_argument("--out", type=Path, help="Write each line as JSON here, too")
    options = parser.parse_args()
    seconds = options.hours * 3600
    every = options.every or min(60, seconds / 200)

    import rapidshot
    window = None
    if options.busy:
        window = subprocess.Popen([sys.executable, "-c", WINDOW, "dense", str(seconds + 3)])
        time.sleep(1)
    camera = rapidshot.create(output_color="BGRA")
    rows, out = [], options.out and options.out.open("w", encoding="utf-8")
    try:
        before = process_numbers()["private_mb"], camera.memory_stats()["total_bytes"]
        camera.start(tiles=True, max_memory_mb=options.limit)
        stalled = camera.add_reader(policy="drop_oldest", max_buffer_len=30)
        slow = camera.add_reader(region=(0, 0, 640, 360), max_rate=2)
        started, most, due = time.perf_counter(), 0, 0.0
        while (now := time.perf_counter() - started) < seconds:
            for reader in (camera, slow):
                frame = reader.get_latest_tiles()
                if frame is not None:
                    frame.finish()
            stats = camera.memory_stats()
            most = max(most, stats["tile_bytes"] + stats["spare_bytes"])
            if now < due:
                time.sleep(0.002)
                continue
            due = now + every
            row = {"s": round(now, 1), **process_numbers(), "kept_mb": stats["total_bytes"] / 1e6, **stats,
                   "frames": camera.stream_stats["frames_captured"],
                   "dropped": stalled.stream_stats["consumer_drops"]}
            rows.append(row)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        if window is not None:
            window.terminate()
        if out:
            out.close()
    if not rows:
        return
    last = rows[-1]
    print(f"{last['s'] / 3600:.2f} h, {last['frames']} frames, {last['dropped']} dropped for the reader that never reads, "
          f"images from new/used memory: {last['images_allocated']}/{last['images_reused']}")
    print(f"tiles and spares: at most {most / 1e6:.1f} MB (limit: {options.limit})")
    grown = max(rows, key=lambda row: row["kept_mb"])
    print(f"at its largest: statistics +{grown['kept_mb'] - before[1] / 1e6:.1f} MB, "
          f"process +{grown['private_mb'] - before[0]:.1f} MB")
    print("change per hour, second half:", {name: slope_per_hour(rows, name)
                                            for name in ("private_mb", "kept_mb", "handles", "gdi", "user")})


if __name__ == "__main__":
    main()
