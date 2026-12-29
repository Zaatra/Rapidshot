"""Where RapidShot's capture CPU goes, against Windows Capture's DXGI binding.

The cost matrix showed Windows Capture's DXGI binding using about half
RapidShot's CPU at 30 updates/s, and a quarter at idle. Its `to_numpy()` is a
zero-copy view of the mapped staging texture, while RapidShot copies each frame
into its own buffer, so this probe separates the two effects on one thread
pinned to one core:

- idle: CPU per poll with nothing changing (per-call overhead only);
- frames: CPU per delivered frame with a full-screen animation running, for
  RapidShot `grab()`, Windows Capture's view, and Windows Capture's view
  followed by one full read of the frame (what a consumer that reads every
  pixel pays).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from clock_probe import POLL_CPU, pin_thread, thread_cycles

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def calibrate(seconds=0.3):
    best = 0
    for _ in range(3):
        c, t = thread_cycles(), time.perf_counter()
        while time.perf_counter() - t < seconds:
            pass
        best = max(best, (thread_cycles() - c) / (time.perf_counter() - t))
    return best


def make(kind, target):
    if kind in ("rapidshot", "rapidshot_native_dup"):  # the parent sets RAPIDSHOT_DUPLICATOR for the second
        import rapidshot

        cam = rapidshot.create(device_idx=target["device_index"], output_idx=target["output_index"],
                               backend="dxgi", output_color="BGRA", timeout_ms=5, pool_output=True)

        def poll():
            frame = cam.grab()
            if frame is None:
                return None
            pixels = getattr(frame, "array", frame)
            marker = int(pixels[40, 40, 0])  # what the harness reads: a small crop
            if hasattr(frame, "release"):
                frame.release()
            return marker

        return poll, cam.release
    from windows_capture import DxgiDuplicationSession
    from cost_adapters import wgc_monitor_index

    session = DxgiDuplicationSession(wgc_monitor_index(target["output"]))
    full_read = kind == "wc_read"

    def poll():
        frame = session.acquire_frame(timeout_ms=5)
        if frame is None:
            return None
        pixels = frame.to_numpy()
        if full_read:
            np.copyto(scratch, pixels)  # one pass over every byte, as RapidShot's copy does
        return int(pixels[40, 40, 0])

    scratch = np.empty((target["height"], target["width"], 4), np.uint8)
    return poll, (lambda: None)


def worker(kind, seconds):
    import psutil
    from monitor_target import select_monitor

    target = select_monitor()
    psutil.Process().cpu_affinity([POLL_CPU])
    pin_thread(POLL_CPU)
    rate = calibrate()
    poll, close = make(kind, target)
    if kind == "rapidshot_native_dup":
        import rapidshot.capture as capture_module
        from rapidshot.core import native_duplicator

        if not native_duplicator.selected():
            raise RuntimeError("RAPIDSHOT_DUPLICATOR=native did not select the native duplicator")
    for _ in range(5):
        poll()
    polls = frames = 0
    frame_cycles = empty_cycles = 0
    start_c, start_t = thread_cycles(), time.perf_counter()
    end = start_t + seconds
    while time.perf_counter() < end:
        c = thread_cycles()
        got = poll()
        spent = thread_cycles() - c
        polls += 1
        if got is None:
            empty_cycles += spent
        else:
            frames += 1
            frame_cycles += spent
    elapsed = time.perf_counter() - start_t
    total = thread_cycles() - start_c
    close()
    us = lambda cycles: cycles / rate * 1e6
    print("RESULT " + json.dumps({
        "kind": kind, "seconds": elapsed, "polls": polls, "frames": frames,
        "cpu_percent_of_core": us(total) / elapsed / 1e4,
        "cpu_us_per_empty_poll": us(empty_cycles) / max(polls - frames, 1),
        "cpu_us_per_frame": us(frame_cycles) / frames if frames else None,
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.seconds)

    from downstream_benchmark import dpi_aware
    from downstream_scene import ScenePlayer, scenes
    from monitor_target import select_monitor, target_size

    dpi_aware()
    target = select_monitor()
    idle = scenes(*target_size(target), visible_steps=1, passive_steps=1)["idle"][0]
    rows = []

    def run(kind, condition):
        import os

        env = dict(os.environ)
        env.pop("RAPIDSHOT_DUPLICATOR", None)
        if kind == "rapidshot_native_dup":
            env["RAPIDSHOT_DUPLICATOR"] = "native"
        done = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker", kind,
                               "--seconds", str(args.seconds)], capture_output=True, text=True, encoding="utf8",
                              errors="replace", cwd=str(HERE), timeout=args.seconds + 60, env=env)
        line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
        row = json.loads(line[7:]) if line else {"kind": kind, "error": (done.stdout + done.stderr)[-400:]}
        row["condition"] = condition
        rows.append(row)
        print(json.dumps(row), flush=True)

    kinds = ("rapidshot", "rapidshot_native_dup", "wc_view", "wc_read")
    with ScenePlayer(tuple(target["bounds"])) as player:
        player.present(idle, restart=True)
        time.sleep(1)
        for repeat in range(2):
            for kind in kinds:
                run(kind, "idle")
    motion = subprocess.Popen([sys.executable, str(REPO / "benchmarks" / "motion_source.py"),
                               str(args.seconds * len(kinds) * 2 + 60), "--fps", "30"], cwd=str(REPO))
    try:
        time.sleep(3)
        for repeat in range(2):
            for kind in kinds:
                run(kind, "motion 30 fps")
    finally:
        motion.terminate()
        motion.wait(10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"target": target, "rows": rows}, indent=1), encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
