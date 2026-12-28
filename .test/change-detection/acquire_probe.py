"""Does AcquireNextFrame spin while it waits in the costly idle windows?

clock_probe.py showed that costly idle windows run at a higher clock with a
busier core and fewer polls, so the cost is work, not a slow core. This probe
wraps the duplicator's COM pointer in a forwarding proxy and times every
AcquireNextFrame call: its wall time and the polling thread's cycles during it.
Cycles are converted to busy time with a calibration loop, giving each call a
busy fraction (1.0 spins for the whole wait, ~0 sleeps). The same is recorded
for the rest of each poll outside the call.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from clock_probe import POLL_CPU, SAMPLER_CPU, ClockSampler, pin_thread, process_cycles, thread_cycles

HERE = Path(__file__).resolve().parent


def calibrate(seconds=0.3):
    """Thread cycles counted per second of pure busy time on this core."""
    rates = []
    for _ in range(3):
        start_c, start_t = thread_cycles(), time.perf_counter()
        while time.perf_counter() - start_t < seconds:
            pass
        rates.append((thread_cycles() - start_c) / (time.perf_counter() - start_t))
    return max(rates)


class TimedDuplication:
    """Forwards everything to the real IDXGIOutputDuplication; times AcquireNextFrame."""

    def __init__(self, inner, log):
        self._inner, self._log = inner, log

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def AcquireNextFrame(self, *args):
        start_c, start_t = thread_cycles(), time.perf_counter_ns()
        outcome = "frame"
        try:
            return self._inner.AcquireNextFrame(*args)
        except Exception as error:
            text = str(error)
            outcome = "timeout" if "887A0027" in text.upper() or "-2005270489" in text else "error"
            raise
        finally:
            self._log.append((time.perf_counter_ns() - start_t, thread_cycles() - start_c, outcome))


def worker(windows, seconds):
    import psutil
    import rapidshot
    from monitor_target import select_monitor

    target = select_monitor()
    psutil.Process().cpu_affinity([POLL_CPU, SAMPLER_CPU])
    pin_thread(POLL_CPU)
    rate = calibrate()
    sampler = ClockSampler(POLL_CPU)
    camera = rapidshot.create(device_idx=target["device_index"], output_idx=target["output_index"],
                              backend="dxgi", output_color="BGRA", timeout_ms=5)
    duplicator = camera._duplicator
    log = []
    duplicator.duplicator = TimedDuplication(duplicator.duplicator, log)
    sampler.start()
    time.sleep(0.5)
    for _ in range(5):
        camera.grab()
    rows = []
    for window in range(windows):
        del log[:]
        start_t, start_tc, start_pc = time.perf_counter(), thread_cycles(), process_cycles()
        polls = 0
        end = start_t + seconds
        while time.perf_counter() < end:
            camera.grab()
            polls += 1
        stop_t = time.perf_counter()
        elapsed = stop_t - start_t
        total_cycles = thread_cycles() - start_tc
        calls = list(log)
        call_wall = sum(c[0] for c in calls) / 1e9
        call_cycles = sum(c[1] for c in calls)
        busy = sorted(c[1] / rate / (c[0] / 1e9) for c in calls if c[0] > 0)
        clocks = [s for s in sampler.samples if start_t <= s["t"] <= stop_t]
        rows.append({
            "window": window, "elapsed_s": elapsed, "polls": polls, "calls": len(calls),
            "outcomes": {k: sum(c[2] == k for c in calls) for k in ("frame", "timeout", "error")},
            "thread_mcycles_per_s": total_cycles / elapsed / 1e6,
            "process_mcycles_per_s": (process_cycles() - start_pc) / elapsed / 1e6,
            "acquire_share_of_cycles": call_cycles / total_cycles if total_cycles else None,
            "acquire_wall_share": call_wall / elapsed,
            "acquire_mean_wall_ms": call_wall / len(calls) * 1e3 if calls else None,
            "acquire_busy_fraction_mean": call_cycles / rate / call_wall if call_wall else None,
            "acquire_busy_fraction_p10_p50_p90": [busy[int(len(busy) * q)] for q in (0.1, 0.5, 0.9)] if busy else None,
            "outside_busy_fraction": ((total_cycles - call_cycles) / rate) / max(elapsed - call_wall, 1e-9),
            "perf_percent": sum(s["% Processor Performance"] for s in clocks) / len(clocks) if clocks else None,
            "busy_cycles_per_s": rate,
            "proxy_still_installed": isinstance(duplicator.duplicator, TimedDuplication),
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
                                  cwd=str(HERE), timeout=args.windows * args.seconds + 90)
            line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
            if line is None:
                results.append({"worker": number, "error": (done.stdout + done.stderr)[-600:]})
                print(f"worker {number}: no result: {(done.stdout + done.stderr)[-300:]}", flush=True)
                continue
            for row in json.loads(line[7:]):
                row["worker"] = number
                results.append(row)
                print(f"w{number}.{row['window']}: {row['thread_mcycles_per_s']:6.1f} Mcyc/s, {row['calls']} calls "
                      f"{row['outcomes']}, wait {row['acquire_mean_wall_ms']:.2f} ms busy {row['acquire_busy_fraction_mean']:.2f}, "
                      f"outside busy {row['outside_busy_fraction']:.2f}, acquire {row['acquire_share_of_cycles']:.0%} of cycles",
                      flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"target": target, "poll_cpu": POLL_CPU, "rows": results}, indent=1),
                           encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
