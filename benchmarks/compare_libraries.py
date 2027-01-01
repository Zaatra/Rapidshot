"""Compare RapidShot against other Windows capture libraries, honestly.

Most capture-library comparisons on the internet are wrong in the same few ways.
This one tries not to be, and states its limits rather than hiding them.

**Every library runs in its own process.** This is not tidiness, it is a
correctness requirement discovered the hard way: RapidShot, DXcam and BetterCam
all declare the same DXGI COM interfaces, and comtypes keeps a process-global
registry keyed by IID, so whichever imports first wins and the others get
mismatched argtypes. `import rapidshot` followed by `import dxcam` raises
`ArgumentError: expected LP_c_ulong instance`. Measuring two of these libraries
in one interpreter measures the collision, not the libraries.

**Stale frames are labelled, not hidden.** Desktop Duplication returns a frame
only when the screen changed. A tight `grab()` loop against a still desktop
therefore reports enormous FPS for doing nothing, which is how "1000+ FPS"
numbers get published. Runs are tagged `motion=True/False`; compare only within
a tag, and treat the still-desktop numbers as a measure of what a library does
when there is nothing to do -- useful, but not a capture rate.

**The motion source is part of the apparatus, so calibrate it.** Run
`benchmarks/motion_source.py` alongside this and read the updates/s it prints. A
source slower than the display's refresh rate silently becomes the ceiling, and
every library converges on *its* rate rather than their own. That is not
hypothetical: a 30 Hz generator made all four libraries look tied at 40-50 fps on
a 100 Hz panel, which read exactly like a hardware limit. At ~610 updates/s the
same libraries spread across 114-169 fps. Check the display's real refresh rate
too (`EnumDisplaySettingsW`) rather than assuming it.

**Colour format is held equal.** mss returns BGRA and performs no conversion,
while the DXGI libraries can convert during capture. Comparing mss-BGRA against
RapidShot-RGB measures a conversion that only one side performed. Each scenario
therefore runs in BGRA (no conversion anywhere) and again in RGB, so the
conversion cost is visible as the difference rather than smuggled into a total.

    python benchmarks/compare_libraries.py                # run everything
    python benchmarks/compare_libraries.py --seconds 8
    python benchmarks/compare_libraries.py --worker rapidshot fullscreen BGRA
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import machine_inventory
import result_store
from result_store import CaseIdentity
import result_validation
from result_validation import should_stop

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

LIBRARIES = ("rapidshot", "rapidshot-poll", "rapidshot-numpy", "rapidshot-gpu",
             "rapidshot-unpooled", "dxcam", "dxcam-numpy", "bettercam",
             "bettercam-gpu", "mss")
SCENARIOS = ("fullscreen", "region")
COLOURS = ("BGRA", "RGB")

#: The region scenario's rectangle, in physical pixels.
REGION_SIZE = 400


def capture_region(size: int = REGION_SIZE):
    """A square centred on the primary display.

    It used to be the literal `(760, 340, 1160, 740)`, commented as "centred on
    a 1080p display" -- which it was, and on nothing else. On a 2560x1600 panel
    it sat up and to the left of centre, and it overlapped the old 900x700
    motion window only partly, so roughly 15% of the region was never
    animated. The overlap changed with the monitor, which means two machines
    running this identical command were not running the same benchmark. That
    is precisely the comparison ROADMAP section 3 keeps Machine A and Machine B
    apart for.

    Computed rather than stored so the parent and each worker subprocess derive
    the same rectangle on the same machine without having to pass it.
    """
    user32 = ctypes.windll.user32
    width, height = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    size = min(size, width, height)
    left = (width - size) // 2
    top = (height - size) // 2
    return (left, top, left + size, top + size)


#: Resolved on first use rather than at import. `capture_region()` calls
#: `ctypes.windll`, and evaluating it at module scope made importing this
#: module fail outright anywhere that attribute does not exist -- which is a
#: much larger blast radius than the region itself deserves, and turned a
#: Windows-only *benchmark* into a Windows-only *import*.
_REGION = None


def active_region():
    global _REGION
    if _REGION is None:
        _REGION = capture_region()
    return _REGION


# ---------------------------------------------------------------------------
# resource sampling
# ---------------------------------------------------------------------------

class ResourceMonitor:
    """CPU from cumulative counters, RSS from a daemon thread.

    **CPU is not sampled.** It was, at 20 Hz, and averaging those point
    estimates produced a column too noisy to quote: spreads reached 54.9% across
    repeats while frame rate held to 0.5%, on cells where nothing about the
    workload had changed. That noise is the instrument, not the library --
    `cpu_percent()` reports utilisation over the gap since the last call, so a
    short window landing between two bursts of work reads low and one landing on
    a burst reads high, and averaging a hundred of those still leaves the window
    boundaries in the answer.

    `cpu_times()` is a cumulative counter of CPU seconds the process has
    actually consumed. Taking it once at each end and dividing the difference by
    wall time gives the true average utilisation over the window with no
    sampling error at all -- the same reason a benchmark counts total frames over
    a period rather than averaging instantaneous frame rates.

    RSS still needs sampling, since it is a level rather than a total, and that
    stays on a separate thread: an in-thread `psutil` call between grabs would
    add itself to the frame time it is meant to observe.
    """

    def __init__(self, hz: float = 20.0):
        self.interval = 1.0 / hz
        self._stop = threading.Event()
        self.rss: List[int] = []
        self._thread: Optional[threading.Thread] = None
        self._cpu_start = None
        self._cpu_end = None
        self._t0 = 0.0
        self._elapsed = 0.0
        try:
            import psutil
            self._proc = psutil.Process()
        except Exception:
            self._proc = None

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.rss.append(self._proc.memory_info().rss)
            except Exception:
                break

    def __enter__(self):
        if self._proc is not None:
            self.rss.append(self._proc.memory_info().rss)
            self._cpu_start = self._proc.cpu_times()
            self._t0 = time.perf_counter()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._proc is not None:
            self._elapsed = time.perf_counter() - self._t0
            try:
                self._cpu_end = self._proc.cpu_times()
            except Exception:
                self._cpu_end = None
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def summary(self) -> dict:
        empty = {"cpu_percent_mean": None, "cpu_seconds": None,
                 "rss_mb_start": None, "rss_mb_end": None, "rss_mb_growth": None}
        if not self.rss or self._cpu_start is None or self._cpu_end is None:
            return empty
        busy = ((self._cpu_end.user - self._cpu_start.user)
                + (self._cpu_end.system - self._cpu_start.system))
        return {
            # >100 means more than one core: this counts every thread the
            # process ran, which is the point when comparing a library that
            # polls against one that waits.
            "cpu_percent_mean": (round(busy / self._elapsed * 100, 1)
                                 if self._elapsed > 0 else None),
            "cpu_seconds": round(busy, 4),
            "rss_mb_start": round(self.rss[0] / 1e6, 1),
            "rss_mb_end": round(self.rss[-1] / 1e6, 1),
            "rss_mb_growth": round((self.rss[-1] - self.rss[0]) / 1e6, 1),
        }


# ---------------------------------------------------------------------------
# per-library adapters, each returning a zero-argument grab callable
# ---------------------------------------------------------------------------

def _adapter_rapidshot(scenario: str, colour: str, timeout_ms: int = 10):
    sys.path.insert(0, str(REPO))
    import rapidshot
    from rapidshot import native

    cam = rapidshot.create(output_color=colour, timeout_ms=timeout_ms)
    region = active_region() if scenario == "region" else None

    def grab():
        frame = cam.grab(region=region) if region else cam.grab()
        if frame is None:
            return None
        # Pooled buffers must be handed back or the pool starves; releasing is
        # part of this library's per-frame cost and belongs inside the timing.
        release = getattr(frame, "release", None)
        if release:
            release()
        return True

    return grab, cam, {"native_extension": native.is_available(),
                       "timeout_ms": timeout_ms}


def _adapter_dxcam(scenario: str, colour: str):
    import dxcam
    cam = dxcam.create(output_color=colour)
    region = active_region() if scenario == "region" else None

    def grab():
        frame = cam.grab(region=region) if region else cam.grab()
        return None if frame is None else True

    return grab, cam, {}


def _adapter_bettercam(scenario: str, colour: str):
    import bettercam
    cam = bettercam.create(output_color=colour)
    region = active_region() if scenario == "region" else None

    def grab():
        frame = cam.grab(region=region) if region else cam.grab()
        return None if frame is None else True

    return grab, cam, {}


def _adapter_mss(scenario: str, colour: str):
    import numpy as np
    from rapidshot._bench.benchmark_contract import open_mss, primary_monitor

    sct = open_mss()
    if scenario == "region":
        left, top, right, bottom = active_region()
        target = {"left": left, "top": top,
                  "width": right - left, "height": bottom - top}
    else:
        target = primary_monitor(sct.monitors)

    def grab():
        shot = sct.grab(target)
        arr = np.asarray(shot)           # BGRA view over the raw buffer
        if colour == "RGB":
            # mss cannot convert during capture, so the conversion every other
            # library did internally has to happen here or the comparison is
            # not measuring the same work.
            arr = arr[..., 2::-1]
            arr = np.ascontiguousarray(arr)
        return arr.shape is not None

    return grab, sct, {}


def _adapter_rapidshot_numpy(scenario: str, colour: str):
    """RapidShot with the native kernels switched off.

    Not a handicap row -- it is what `pip install rapidshot` does on a machine
    with no Rust toolchain, which is most of them. Quoting only the AVX2
    numbers would advertise a build most users will not have.

    Forced by setting the processor's cached lookups to False rather than by
    hiding the extension: the cache is what the per-frame path actually reads,
    and each cell runs in its own process, so nothing leaks between rows.
    """
    sys.path.insert(0, str(REPO))
    from rapidshot.processor import numpy_processor as _proc
    _proc._NATIVE_SWIZZLE = False
    _proc._NATIVE_GRAY = False
    grab, cam, extra = _adapter_rapidshot(scenario, colour)
    return grab, cam, {**extra, "native_extension": False, "forced_numpy": True}


def _adapter_rapidshot_gpu(scenario: str, colour: str):
    """RapidShot converting on the GPU through CuPy.

    Returns a bare `cupy.ndarray` rather than a pooled buffer, so there is no
    release to pay for -- CuPy's allocator owns it.
    """
    sys.path.insert(0, str(REPO))
    import rapidshot
    from rapidshot import native

    cam = rapidshot.create(output_color=colour, output_memory="gpu")
    region = active_region() if scenario == "region" else None

    def grab():
        frame = cam.grab(region=region) if region else cam.grab()
        return None if frame is None else True

    return grab, cam, {"native_extension": native.is_available(),
                       "output_memory": "gpu"}


def _adapter_dxcam_numpy(scenario: str, colour: str):
    """DXcam with its NumPy processor instead of its cv2 one.

    DXcam ships both. Measuring only the cv2 default would compare RapidShot's
    best conversion path against one of DXcam's two and call it the library.
    """
    import dxcam
    cam = dxcam.create(output_color=colour, processor_backend="numpy")
    region = active_region() if scenario == "region" else None

    def grab():
        frame = cam.grab(region=region) if region else cam.grab()
        return None if frame is None else True

    return grab, cam, {"processor_backend": "numpy"}


def _adapter_bettercam_gpu(scenario: str, colour: str):
    """BetterCam converting on the GPU, which it supports and DXcam does not."""
    import bettercam
    cam = bettercam.create(output_color=colour, nvidia_gpu=True)
    region = active_region() if scenario == "region" else None

    def grab():
        frame = cam.grab(region=region) if region else cam.grab()
        return None if frame is None else True

    return grab, cam, {"nvidia_gpu": True}


def _adapter_rapidshot_unpooled(scenario: str, colour: str):
    """RapidShot returning plain ndarrays instead of pooled buffers.

    `pool_output=False` is the documented escape hatch for code that needs a
    true `ndarray`, and it is also the 1.x behaviour. Pooling is claimed to be
    worth 1.3-2.1x on `grab()`; that claim was measured synthetically and never
    against a live capture loop, which is what this row is for.
    """
    sys.path.insert(0, str(REPO))
    import rapidshot
    from rapidshot import native

    cam = rapidshot.create(output_color=colour, pool_output=False)
    region = active_region() if scenario == "region" else None

    def grab():
        frame = cam.grab(region=region) if region else cam.grab()
        return None if frame is None else True

    return grab, cam, {"native_extension": native.is_available(),
                       "pool_output": False}


ADAPTERS = {
    "rapidshot": _adapter_rapidshot,
    # The same library polling like DXcam does. Without this row the comparison
    # conflates two different things -- how fast a library can capture, and
    # whether it chose to spend a core finding out -- and reads as a throughput
    # deficit when it is mostly a scheduling policy.
    "rapidshot-poll": lambda s, c: _adapter_rapidshot(s, c, timeout_ms=0),
    # Each library's own alternative conversion path, so the comparison is
    # between libraries at their best rather than between one library's best
    # and another's default. DXcam ships a NumPy processor beside its cv2 one;
    # BetterCam has a CuPy path; RapidShot has both a CuPy path and the
    # toolchain-free NumPy one most installs actually get.
    "rapidshot-numpy": _adapter_rapidshot_numpy,
    "rapidshot-gpu": _adapter_rapidshot_gpu,
    "rapidshot-unpooled": _adapter_rapidshot_unpooled,
    "dxcam": _adapter_dxcam,
    "dxcam-numpy": _adapter_dxcam_numpy,
    "bettercam": _adapter_bettercam,
    "bettercam-gpu": _adapter_bettercam_gpu,
    "mss": _adapter_mss,
}


# ---------------------------------------------------------------------------
# control
# ---------------------------------------------------------------------------

def control_ms() -> float:
    """A fixed workload every process runs, so runs can be compared to runs.

    Without this the suite can rank libraries within one sitting and nothing
    more: two runs of untouched code drifted 20-35% apart, which swamps any
    change worth measuring. The control's code never changes, so its movement is
    the machine -- the same calibration perf_suite.py applies.
    """
    import numpy as np
    src = np.zeros((1080, 1920, 4), np.uint8)
    dst = np.empty_like(src)
    best = float("inf")
    for _ in range(20):
        t0 = time.perf_counter()
        np.copyto(dst, src)
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return round(best, 4)


# ---------------------------------------------------------------------------
# worker: one library, one scenario, one process
# ---------------------------------------------------------------------------

def run_worker(library: str, scenario: str, colour: str,
               seconds: float, warmup: int) -> dict:
    grab, handle, extra = ADAPTERS[library](scenario, colour)

    for _ in range(warmup):
        grab()

    deltas: List[float] = []
    misses = 0
    with ResourceMonitor() as monitor:
        start = time.perf_counter()
        deadline = start + seconds
        previous = time.perf_counter()
        while time.perf_counter() < deadline:
            got = grab()
            now = time.perf_counter()
            if got is None:
                misses += 1
            else:
                deltas.append((now - previous) * 1000.0)
                # Only on a frame. This used to advance on every call, so a
                # delta was the duration of the one call that returned a frame
                # rather than the time since the previous frame: a polling
                # library, whose misses are cheap, reported ms_p50 1.59 ms at
                # ~100 fps while the blocking default reported 9.96 ms at the
                # same rate. p50, p99 and jitter describe frame intervals, as
                # the jitter comment below says they do.
                previous = now
        elapsed = time.perf_counter() - start

    try:
        del handle
    except Exception:
        pass

    if not deltas:
        return {"library": library, "scenario": scenario, "colour": colour,
                "frames": 0, "error": "no frames returned", **extra}

    ordered = sorted(deltas)

    def pct(p: float) -> float:
        return round(ordered[min(int(len(ordered) * p), len(ordered) - 1)], 3)

    return {
        "library": library,
        "scenario": scenario,
        "colour": colour,
        "control_ms": control_ms(),
        "seconds": round(elapsed, 3),
        "frames": len(deltas),
        "misses": misses,
        "fps_mean": round(len(deltas) / elapsed, 1),
        # Records made before the fix above carry no such field, and their
        # ms_* values are per-call durations; do not compare the two.
        "ms_basis": "frame_interval",
        "ms_mean": round(statistics.fmean(deltas), 3),
        "ms_p50": pct(0.50),
        "ms_p95": pct(0.95),
        "ms_p99": pct(0.99),
        "ms_min": round(ordered[0], 3),
        "ms_max": round(ordered[-1], 3),
        # Jitter as the stdev of inter-frame deltas: a high mean FPS with high
        # jitter still stutters, which an average alone never shows.
        "ms_jitter_stdev": round(statistics.pstdev(deltas), 3) if len(deltas) > 1 else 0.0,
        **monitor.summary(),
        **extra,
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def environment(motion: bool) -> dict:
    info = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "motion_on_screen": motion,
        "region": list(active_region()),
    }
    # cv2 and cupy belong here as much as the capture libraries do. DXcam and
    # BetterCam convert colour through OpenCV, whose default thread count sets
    # how much CPU that conversion costs -- OpenCV 5.0 defaults to one thread
    # per logical core, so the same code reports wildly different CPU on a
    # 32-thread machine than on an 8-thread one. A run that does not record the
    # version cannot be compared against one that does, which is exactly the
    # position the 2026-08-06 recording left us in.
    for module in ("numpy", "cv2", "cupy", "dxcam", "bettercam", "mss",
                   "psutil", "comtypes"):
        try:
            imported = __import__(module)
        except Exception as exc:
            info[module] = f"unavailable ({type(exc).__name__})"
            continue
        # Present but unversioned is not the same as absent. DXcam 0.3.0 ships
        # no `__version__`, and reading the attribute straight into the table
        # recorded it as "unavailable (AttributeError)" in a results file --
        # next to twenty-four rows of DXcam measurements.
        version = getattr(imported, "__version__", None)
        if version is None:
            try:
                from importlib.metadata import version as dist_version
                version = dist_version(module)
            except Exception:
                version = "installed, version unknown"
        info[module] = version
    try:
        import cv2
        info["cv2_threads"] = cv2.getNumThreads()
    except Exception as exc:
        info["cv2_threads"] = f"unavailable ({type(exc).__name__})"
    try:
        sys.path.insert(0, str(REPO))
        import rapidshot
        info["rapidshot"] = rapidshot.__version__
    except Exception as exc:
        info["rapidshot"] = f"unavailable ({exc})"
    return info


def spawn(library: str, scenario: str, colour: str, seconds: float,
          warmup: int) -> dict:
    """One library, one fresh interpreter. See the module docstring."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
           library, scenario, colour, "--seconds", str(seconds),
           "--warmup", str(warmup)]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=seconds + 120)
    for line in proc.stdout.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    return {"library": library, "scenario": scenario, "colour": colour,
            "frames": 0,
            "error": (proc.stderr.strip().splitlines() or ["no output"])[-1][:200]}


#: What a capture row must contain to be a measurement. `fps_mean` rather than
#: a rate derived from a window: this harness times inter-frame deltas, not one
#: interval, so there is no `elapsed_seconds` for the throughput check to use.
COMPARE_REQUIRED = ("frames", "fps_mean")


def uncontrolled_desktop(args):
    """Flag a run with nothing known to be moving on screen.

    Desktop Duplication only returns changed frames, so without motion these
    numbers describe an idling desktop rather than a capture path. The harness
    already prints this warning; recording it against each result is what stops
    the number being quoted later without it.
    """
    if args.motion or args.with_motion:
        return []
    return ["neither --motion nor --with-motion was given; Desktop Duplication "
            "only returns changed frames, so this measures idling, not capture"]


def aggregate(samples: List[dict]) -> dict:
    """Median across independent runs of one cell.

    Median rather than mean: one scheduling hiccup in one repeat should not move
    the reported figure, and with an odd repeat count the median is a value that
    was actually observed rather than a blend of runs.

    The spread is kept and printed, because a cell whose repeats disagree cannot
    support a verdict no matter how tidy its median looks.

    Every *measured* quantity carries its own spread. Frame rate alone is not
    enough: CPU percentage moved between runs by considerably more than frame
    rate did -- RapidShot's fullscreen RGB read 16-20% in earlier runs and 35%
    in a later one, with frame rate steady at 99.5 throughout -- so a CPU column
    without an error bar invites exactly the false conclusion the frame-rate
    spread exists to prevent.
    """
    good = [s for s in samples if s.get("frames")]
    if not good:
        return samples[0]
    merged = dict(good[0])
    merged["repeats"] = len(good)
    for key in ("fps_mean", "ms_p50", "ms_p95", "ms_p99", "ms_jitter_stdev",
                "cpu_percent_mean", "cpu_seconds", "rss_mb_end", "control_ms",
                "frames", "misses"):
        values = [s[key] for s in good if isinstance(s.get(key), (int, float))]
        if values:
            merged[key] = round(statistics.median(values), 3)

    for key, label in (("fps_mean", "fps"),
                       ("cpu_percent_mean", "cpu"),
                       ("rss_mb_end", "rss")):
        values = [s[key] for s in good if isinstance(s.get(key), (int, float))]
        mid = statistics.median(values) if values else 0
        merged[f"{label}_spread_pct"] = (
            round((max(values) - min(values)) / mid * 100, 1)
            if len(values) > 1 and mid else 0.0)

    # One number for "is this cell worth reading at all".
    merged["worst_spread_pct"] = max(
        merged["fps_spread_pct"], merged["cpu_spread_pct"],
        merged["rss_spread_pct"])
    return merged


SPREAD_LIMIT = 10.0     # above this a cell is reported but should not be argued from


def _with_spread(value: float, spread: float, width: int, decimals: int) -> str:
    """A measurement and its uncertainty, together.

    Printed adjacent rather than in a distant column: an error bar three columns
    away from the number it qualifies gets read as decoration.
    """
    return f"{value:>{width}.{decimals}f} ±{spread:>4.1f}%"


def table(rows: List[dict]) -> str:
    head = (f"{'library':<16}{'scenario':<12}{'fmt':<6}"
            f"{'fps':>13}{'':<2}{'p50':>7}{'p99':>8}{'jitter':>8}"
            f"{'cpu%':>13}{'':<2}{'rssMB':>14}{'':<2}{'ok':>4}")
    out = [head, "-" * len(head)]
    for r in rows:
        if r.get("error") or not r.get("frames"):
            out.append(f"{r['library']:<16}{r['scenario']:<12}{r['colour']:<6}"
                       f"  {r.get('error', 'no frames')[:60]}")
            continue
        worst = r.get("worst_spread_pct", 0.0)
        out.append(
            f"{r['library']:<16}{r['scenario']:<12}{r['colour']:<6}"
            f"{_with_spread(r['fps_mean'], r.get('fps_spread_pct', 0), 7, 1)}"
            f"{r['ms_p50']:>7.2f}{r['ms_p99']:>8.2f}{r['ms_jitter_stdev']:>8.2f}"
            f"{_with_spread(r.get('cpu_percent_mean') or 0, r.get('cpu_spread_pct', 0), 7, 1)}"
            f"{_with_spread(r.get('rss_mb_end') or 0, r.get('rss_spread_pct', 0), 8, 1)}"
            f"{'  ' if worst <= SPREAD_LIMIT else '  <<':>4}")
    return "\n".join(out)


def launch_motion(seconds: float):
    """Run the motion source for the whole measurement, and own its lifetime.

    Coordinating it by hand does not work. Twice now a run outlived a
    fixed-duration motion source and the final cells measured a still desktop:
    libraries that wait returned almost nothing, libraries that poll returned
    stale buffers, and the only clue was a frame-rate spread of 20% in cells
    whose earlier repeats had agreed to within 1%. Estimating the duration here
    and killing it afterwards removes the failure entirely.
    """
    script = HERE / "motion_source.py"
    if not script.exists():
        print("  motion_source.py missing; run it yourself or results are void")
        return None
    proc = subprocess.Popen(
        [sys.executable, str(script), str(seconds)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)                     # let it paint before anything measures
    return proc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", nargs=3, metavar=("LIB", "SCENARIO", "COLOUR"),
                    help="internal: run one measurement in this process")
    ap.add_argument("--seconds", type=float, default=10.0,
                    help="measurement window per run. Longer windows steady "
                         "CPU attribution and cost nothing but time.")
    ap.add_argument("--warmup", type=int, default=120,
                    help="frames discarded before timing; DXGI has a real "
                         "first-acquire cost and every library needs it")
    ap.add_argument("--libraries", nargs="*", default=list(LIBRARIES))
    ap.add_argument("--motion", action="store_true",
                    help="assert that something is moving on screen; recorded "
                         "in the output so still-desktop runs cannot be "
                         "mistaken for capture rates")
    ap.add_argument("--repeats", type=int, default=3,
                    help="independent runs per cell; the median is reported and "
                         "the spread shown. One 6-second sample cannot tell a "
                         "change from scheduling noise -- untouched libraries "
                         "drifted 20-35%% between single-sample runs.")
    ap.add_argument("--with-motion", action="store_true",
                    help="launch benchmarks/motion_source.py for the duration "
                         "of the run and stop it afterwards, instead of relying "
                         "on one having been started by hand for long enough")
    ap.add_argument("--checkpoint", type=Path,
                    help="SUPERSEDED by the durable store, which resumes by "
                         "default and checksums what it commits. Still written "
                         "and still read, so a run interrupted before the store "
                         "existed is not stranded; a torn line here can only be "
                         "skipped, where the store can tell a torn tail from "
                         "damage in the middle.")
    ap.add_argument("--seed", type=int, default=20260913,
                    help="ordering seed. Cells are run in a shuffled order so "
                         "a library's position cannot become its result.")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--continue-on-failure", action="store_true")
    machine_inventory.add_policy_arguments(ap)
    result_store.add_history_arguments(ap)
    args = ap.parse_args()

    if args.worker:
        library, scenario, colour = args.worker
        print(json.dumps(run_worker(library, scenario, colour,
                                    args.seconds, args.warmup)))
        return 0

    workload = "motion" if args.motion else "uncontrolled-desktop"
    # `environment()` below is this module's own summary of the libraries under
    # test; `machine` is the machine snapshot. Different things, and the name
    # collision is why this one is not called `environment`.
    policy, machine = machine_inventory.prepare_run(args, announce=False)
    # The source covers the screen now, so both scenarios are fully animated.
    # Recorded rather than assumed: this is the check that would have caught
    # the old hardcoded region sitting partly outside the old motion window.
    screen = (0, 0, ctypes.windll.user32.GetSystemMetrics(0),
              ctypes.windll.user32.GetSystemMetrics(1))
    animated = screen if (args.motion or args.with_motion) else None
    coverage = {scenario: result_validation.coverage_reasons(
        animated, screen if scenario == "fullscreen" else active_region())
        for scenario in SCENARIOS}
    store = result_store.open_for_runner(
        "compare_libraries", root=args.history_root, resume=args.resume,
        disabled=args.no_history,
        metadata={"workload": workload, "seconds": args.seconds, "warmup": args.warmup,
                  "repeats": args.repeats, "seed": args.seed, "argv": sys.argv,
                  "machine_id": machine["machine_id"],
                  "display_fingerprint": machine["display_fingerprint"],
                  "cpu_policy": policy.as_dict(), "environment": machine})
    env = environment(args.motion)
    print("Capture library comparison")
    print(f"  cpu policy         {policy.policy} on a {policy.topology} CPU")
    print(f"  machine            {machine['machine_id']}")
    if store is not None:
        print(f"  history            {store.run_dir}")
    for key in ("timestamp", "platform", "processor", "python", "rapidshot",
                "dxcam", "bettercam", "mss", "motion_on_screen"):
        print(f"  {key:<18} {env[key]}")
    if not args.motion:
        print("\n  WARNING: --motion not set. Desktop Duplication only returns")
        print("  changed frames, so these numbers describe idling, not capture.")
    print()

    cells = [(scenario, colour, library)
             for scenario in SCENARIOS
             for colour in COLOURS
             for library in args.libraries]
    total = len(cells) * args.repeats
    # Every cell drives the GPU and loads the CPU, so a hardware error during
    # one is a machine fault, not a slow library. Imported here rather than at
    # module scope so that importing this file for its helpers stays cheap.
    from ai_ingestion import HealthGuard
    guard = HealthGuard()
    motion = None
    if args.with_motion:
        # Startup dominates for short windows, so budget per run rather than
        # per second, and add half again so a slow cell cannot outlive it.
        budget = total * (args.seconds + 3.0) * 1.5
        print(f"  starting motion source for ~{budget:.0f}s")
        motion = launch_motion(budget)
    # Each repeat is a full pass over every cell, in a shuffled order.
    #
    # Running a cell's repeats back to back, library after library, makes a
    # library's *position in the run* part of its result: the machine warms up
    # and clocks drop, so whoever goes last is measured on a slower computer.
    # That is not hypothetical -- an A/B of this repository on 2026-09-13 moved
    # by 15% in whichever direction put a version second, which is larger than
    # most differences anyone would want to report from this table.
    #
    # Interleaving spreads that drift across every library instead of letting it
    # accumulate on the last one, and it makes the per-cell spread honest: the
    # repeats are now separated by minutes and by other libraries' work, so the
    # error bar covers drift instead of hiding it.
    samples_by_cell = {cell: [] for cell in cells}

    # Resume anything a previous run already measured.
    resumed = 0
    if args.checkpoint and args.checkpoint.exists():
        with args.checkpoint.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue        # a line torn in half by a hard stop
                cell = (record["scenario"], record["colour"], record["library"])
                if cell in samples_by_cell:
                    samples_by_cell[cell].append(record["sample"])
                    resumed += 1
        if resumed:
            print(f"  resuming: {resumed} samples already recorded in "
                  f"{args.checkpoint}")

    done = resumed
    order = list(cells)
    rng = random.Random(args.seed)
    for rep in range(args.repeats):
        rng.shuffle(order)
        for cell in order:
            scenario, colour, library = cell
            if len(samples_by_cell[cell]) > rep:
                continue            # this pass of this cell is already recorded
            identity = CaseIdentity(
                benchmark="compare_libraries", path=library,
                configuration=(f"{scenario}-{colour}-{args.seconds:g}s"
                               f"-warmup{args.warmup}"
                               + ("-unpinned" if args.no_pin else "-pinned")),
                workload=workload, repeat=rep + 1)
            action, status = result_store.resume_decision(
                store, identity, retry_failed=args.retry_failed)
            if action == "skip":
                committed = store.committed_result(identity)
                if committed is not None:
                    samples_by_cell[cell].append(committed)
                    done += 1
                continue
            done += 1
            print(f"  [{done}/{total}] pass {rep + 1}: "
                  f"{library}/{scenario}/{colour}", end=chr(13), flush=True)
            with result_store.case_context(store, identity, retry=action == "retry",
                                           required=COMPARE_REQUIRED) as case:
                sample = spawn(library, scenario, colour, args.seconds, args.warmup)
                guard.after_case(sample)
                sample["region"] = list(active_region()) if scenario == "region" else None
                sample["screen"] = list(screen)
                case.result = sample
                case.contamination = (uncontrolled_desktop(args)
                                      + coverage[scenario])
            samples_by_cell[cell].append(sample)
            if case.record is not None and should_stop(
                    case.record.status, case.record.reasons,
                    continue_on_failure=args.continue_on_failure):
                raise RuntimeError(f"{library}/{scenario}/{colour} recorded "
                                   f"{case.record.status}: "
                                   f"{'; '.join(case.record.reasons)}")
            if args.checkpoint:
                # Flushed per sample. Buffering would reintroduce exactly the
                # loss this exists to prevent.
                with args.checkpoint.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"scenario": scenario,
                                         "colour": colour,
                                         "library": library,
                                         "sample": sample}) + chr(10))
                    fh.flush()
    print(" " * 70, end=chr(13))
    rows = [aggregate(samples_by_cell[cell]) for cell in cells if samples_by_cell[cell]]

    print(table(rows))
    print(f"\n± is the spread across {args.repeats} independent runs of that cell,")
    print("as a percentage of the median. A row marked << has some measurement")
    print(f"disagreeing by more than {SPREAD_LIMIT:.0f}%: read it, do not argue from it.")
    print("p50/p99/jitter are inter-frame deltas in ms and carry no error bar;")
    print("they are within-run distributions already. Compare only within one")
    print("scenario+format.")

    if motion is not None:
        motion.terminate()
        try:
            motion.wait(timeout=10)
        except Exception:
            motion.kill()

    payload = {"environment": env, "machine": machine,
               "cpu_policy": policy.as_dict(), "results": rows,
               # Reaching here means every case passed its after-case check.
               "health": "no new WHEA records",
               "screen": list(screen), "region": list(active_region()),
               "coverage_warnings": coverage}
    out = args.out or (HERE / "library-comparison.json")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
