"""Where the CPU of an idle grab() goes, piece by piece, for each duplicator.

capture_cost_probe.py measured ~465 us per empty poll with the Python duplicator
and ~265 us with the Rust one, against ~165 us for windows-capture's native call.
This probe wraps each step of ScreenCapture._grab_locked on a live camera and
times it with the polling thread's own CPU cycles, on one pinned core, while an
idle full-screen scene keeps the desktop still. Inclusive times per empty poll.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from clock_probe import POLL_CPU, pin_thread, thread_cycles
from acquire_probe import TimedDuplication, calibrate

HERE = Path(__file__).resolve().parent
spent = defaultdict(int)
calls = defaultdict(int)


def timed(name, fn):
    def wrapper(*args, **kwargs):
        start = thread_cycles()
        try:
            return fn(*args, **kwargs)
        finally:
            spent[name] += thread_cycles() - start
            calls[name] += 1
    return wrapper


class NativeProxy:
    """Forwards to the pyo3 duplicator object; times its update_frame."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)

    def update_frame(self):
        return timed("native update_frame (Rust, incl. AcquireNextFrame)", self._inner.update_frame)()

    def take_log(self, *args):
        return timed("native take_log", self._inner.take_log)(*args)


def worker(seconds):
    import psutil
    import rapidshot
    from rapidshot.memory_pool import PooledBuffer
    from monitor_target import select_monitor

    target = select_monitor()
    psutil.Process().cpu_affinity([POLL_CPU])
    pin_thread(POLL_CPU)
    rate = calibrate()
    cam = rapidshot.create(device_idx=target["device_index"], output_idx=target["output_index"],
                           backend="dxgi", output_color="BGRA", timeout_ms=5, pool_output=True)
    dup = cam._duplicator
    native = type(dup).__name__ == "NativeDuplicator"
    for name in ("_ensure_no_live_frame", "_refuse_while_capturing", "_staging_shape", "_dup_lock"):
        setattr(cam, name, timed(name, getattr(cam, name)))
    cam.memory_pool.checkout = timed("memory_pool.checkout", cam.memory_pool.checkout)
    PooledBuffer.release = timed("PooledBuffer.release", PooledBuffer.release)
    dup.update_frame = timed("duplicator.update_frame (whole)", dup.update_frame)
    if native:
        dup._native = NativeProxy(dup._native)
        dup._drain_log = timed("duplicator._drain_log", dup._drain_log)
    else:
        log = []
        dup.duplicator = TimedDuplication(dup.duplicator, log)
    for _ in range(5):
        cam.grab()
    spent.clear(); calls.clear()
    grab = timed("grab() total", cam.grab)
    polls = frames = 0
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if grab() is not None:
            frames += 1
        polls += 1
    if not native:
        idle = [c for c in log if c[2] != "frame"]
        spent["AcquireNextFrame (COM via comtypes)"] = sum(c[1] for c in log[-polls:])
        calls["AcquireNextFrame (COM via comtypes)"] = len(log[-polls:])
    cam.release()
    per_poll = {k: spent[k] / rate * 1e6 / max(polls, 1) for k in spent}
    print("RESULT " + json.dumps({"duplicator": "Rust" if native else "Python", "polls": polls, "frames": frames,
                                  "us_per_poll": per_poll, "calls": dict(calls)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.seconds)
    from downstream_benchmark import dpi_aware
    from downstream_scene import ScenePlayer, scenes
    from monitor_target import select_monitor, target_size

    dpi_aware()
    target = select_monitor()
    idle = scenes(*target_size(target), visible_steps=1, passive_steps=1)["idle"][0]
    rows = []
    with ScenePlayer(tuple(target["bounds"])) as player:
        player.present(idle, restart=True)
        time.sleep(1)
        for repeat in range(2):
            for mode in ("python", "native"):
                env = dict(os.environ)
                env.pop("RAPIDSHOT_DUPLICATOR", None)
                if mode == "native":
                    env["RAPIDSHOT_DUPLICATOR"] = "native"
                done = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker",
                                       "--seconds", str(args.seconds)], capture_output=True, text=True,
                                      encoding="utf8", errors="replace", cwd=str(HERE), env=env,
                                      timeout=args.seconds + 60)
                line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
                row = json.loads(line[7:]) if line else {"mode": mode, "error": (done.stdout + done.stderr)[-500:]}
                rows.append(row)
                print(json.dumps(row), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=1), encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
