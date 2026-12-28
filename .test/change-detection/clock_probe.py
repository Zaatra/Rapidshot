"""Does the idle-poll cycle cost track the core's clock speed?

The hybrid quiet-cycle gate showed two clusters of idle cost per window
(~136 and ~218 Mcycles/s) with the same number of polls, and pinning to
performance cores did not remove them. Hypothesis: the core runs at different
clocks in different windows, so the same instructions take longer.

Each worker process pins itself to one logical CPU, polls an idle full-screen
scene with RapidShot's plain grab() at the gate's 5 ms timeout, and for each
10 s window records process cycles, the polling thread's cycles, the poll count
and that CPU's clock, sampled every 200 ms from a thread on another core via the
"Processor Information" performance counters.
"""

from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
POLL_CPU, SAMPLER_CPU = 4, 8
kernel = ct.WinDLL("kernel32", use_last_error=True)
# Pseudo-handles (-1, -2) must stay 64-bit, or the cycle and affinity calls get an invalid handle.
kernel.GetCurrentThread.restype = wt.HANDLE
kernel.GetCurrentProcess.restype = wt.HANDLE
kernel.QueryThreadCycleTime.argtypes = [wt.HANDLE, ct.POINTER(ct.c_ulonglong)]
kernel.QueryProcessCycleTime.argtypes = [wt.HANDLE, ct.POINTER(ct.c_ulonglong)]
pdh = ct.WinDLL("pdh")


class PdhValue(ct.Structure):
    _fields_ = [("status", wt.DWORD), ("pad", wt.DWORD), ("value", ct.c_double)]


def thread_cycles():
    value = ct.c_ulonglong()
    kernel.QueryThreadCycleTime(kernel.GetCurrentThread(), ct.byref(value))
    return value.value


def pin_thread(cpu):
    kernel.SetThreadAffinityMask.restype = ct.c_size_t
    kernel.SetThreadAffinityMask.argtypes = [wt.HANDLE, ct.c_size_t]
    previous = kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), 1 << cpu)
    if not previous:
        raise ct.WinError(ct.get_last_error())
    return previous


def process_cycles():
    value = ct.c_ulonglong()
    kernel.QueryProcessCycleTime(kernel.GetCurrentProcess(), ct.byref(value))
    return value.value


class ClockSampler(threading.Thread):
    COUNTERS = ("% Processor Performance", "Processor Frequency", "% Processor Utility")

    def __init__(self, cpu):
        super().__init__(daemon=True)
        self.query = wt.HANDLE()
        if pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            raise RuntimeError("PdhOpenQueryW failed")
        self.handles = {}
        for name in self.COUNTERS:
            handle = wt.HANDLE()
            path = f"\\Processor Information(0,{cpu})\\{name}"
            if pdh.PdhAddEnglishCounterW(self.query, path, 0, ct.byref(handle)):
                raise RuntimeError(f"PdhAddEnglishCounterW failed for {path}")
            self.handles[name] = handle
        pdh.PdhCollectQueryData(self.query)
        self.samples = []
        self.stop = threading.Event()

    def run(self):
        pin_thread(SAMPLER_CPU)
        while not self.stop.wait(0.2):
            pdh.PdhCollectQueryData(self.query)
            row = {"t": time.perf_counter()}
            for name, handle in self.handles.items():
                value = PdhValue()
                pdh.PdhGetFormattedCounterValue(handle, 0x200, None, ct.byref(value))  # PDH_FMT_DOUBLE
                row[name] = value.value
            self.samples.append(row)


def worker(windows, seconds):
    import psutil
    import rapidshot
    from monitor_target import select_monitor

    target = select_monitor()
    me = psutil.Process()
    me.cpu_affinity([POLL_CPU, SAMPLER_CPU])
    pin_thread(POLL_CPU)  # the polling (main) thread; the sampler pins itself to SAMPLER_CPU
    sampler = ClockSampler(POLL_CPU)
    camera = rapidshot.create(device_idx=target["device_index"], output_idx=target["output_index"],
                              backend="dxgi", output_color="BGRA", timeout_ms=5)
    sampler.start()
    time.sleep(0.5)
    for _ in range(5):
        camera.grab()
    rows = []
    for window in range(windows):
        start_t, start_tc, start_pc = time.perf_counter(), thread_cycles(), process_cycles()
        polls = delivered = 0
        end = start_t + seconds
        while time.perf_counter() < end:
            frame = camera.grab()
            polls += 1
            if frame is not None:
                delivered += 1
        stop_t = time.perf_counter()
        elapsed = stop_t - start_t
        clocks = [s for s in sampler.samples if start_t <= s["t"] <= stop_t]
        mean = lambda key: sum(s[key] for s in clocks) / len(clocks) if clocks else None
        rows.append({
            "window": window, "elapsed_s": elapsed, "polls": polls, "delivered": delivered,
            "thread_mcycles_per_s": (thread_cycles() - start_tc) / elapsed / 1e6,
            "process_mcycles_per_s": (process_cycles() - start_pc) / elapsed / 1e6,
            "perf_percent": mean("% Processor Performance"), "frequency_mhz": mean("Processor Frequency"),
            "utility_percent": mean("% Processor Utility"), "clock_samples": len(clocks),
            "affinity": me.cpu_affinity(),
        })
    sampler.stop.set()
    camera.release()
    print("RESULT " + json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.windows, args.seconds)

    from downstream_benchmark import dpi_aware
    from downstream_scene import ScenePlayer, scenes
    from monitor_target import select_monitor, target_size

    dpi_aware()
    target = select_monitor()
    idle = scenes(*target_size(target), visible_steps=1, passive_steps=1)["idle"][0]
    results = []
    with ScenePlayer(tuple(target["bounds"])) as player:
        player.present(idle, restart=True)
        time.sleep(1)
        for number in range(args.workers):
            done = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker",
                                   "--windows", str(args.windows), "--seconds", str(args.seconds)],
                                  capture_output=True, text=True, encoding="utf8", errors="replace",
                                  cwd=str(HERE), timeout=args.windows * args.seconds + 60)
            line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
            if line is None:
                results.append({"worker": number, "error": (done.stdout + done.stderr)[-600:]})
                print(f"worker {number}: no result", flush=True)
                continue
            for row in json.loads(line[7:]):
                row["worker"] = number
                results.append(row)
                print(f"worker {number} w{row['window']}: {row['process_mcycles_per_s']:6.1f} proc Mcyc/s "
                      f"{row['thread_mcycles_per_s']:6.1f} thread, {row['polls']} polls, "
                      f"perf {row['perf_percent'] or 0:5.1f}% freq {row['frequency_mhz'] or 0:6.0f} MHz", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"target": target, "poll_cpu": POLL_CPU, "rows": results}, indent=1),
                           encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
