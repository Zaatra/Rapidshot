"""Is the Python duplicator's extra ~200 us per idle poll comtypes' timeout exception?

Times the same timed-out IDXGIOutputDuplication::AcquireNextFrame call three ways
on one pinned core: through comtypes (raises COMError on DXGI_ERROR_WAIT_TIMEOUT),
through a raw ctypes call on the COM vtable (returns the HRESULT, no exception),
and the raw call plus raising and catching an equivalent Python exception. Also
measures the timing wrapper's own floor, to correct grab_breakdown_probe.py.
"""

import ctypes
import json
import statistics
import time

from clock_probe import POLL_CPU, pin_thread, thread_cycles
from acquire_probe import calibrate

WAIT_TIMEOUT = ctypes.c_long(0x887A0027).value
ACQUIRE_INDEX = 8  # IUnknown (3) + IDXGIObject (4) + GetDesc, then AcquireNextFrame


def main():
    import psutil
    import rapidshot
    from rapidshot._libs.dxgi import DXGI_OUTDUPL_FRAME_INFO, IDXGIResource
    from monitor_target import select_monitor

    target = select_monitor()
    psutil.Process().cpu_affinity([POLL_CPU])
    pin_thread(POLL_CPU)
    rate = calibrate()
    cam = rapidshot.create(device_idx=target["device_index"], output_idx=target["output_index"],
                           backend="dxgi", output_color="BGRA", timeout_ms=5)
    dup = cam._duplicator
    if type(dup).__name__ != "Duplicator":
        raise SystemExit("run with the Python duplicator (unset RAPIDSHOT_DUPLICATOR)")
    for _ in range(5):
        cam.grab()
    com = dup.duplicator
    this = ctypes.cast(com, ctypes.c_void_p).value
    vtable = ctypes.cast(ctypes.c_void_p.from_address(this).value, ctypes.POINTER(ctypes.c_void_p))
    raw_acquire = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint,
                                     ctypes.POINTER(DXGI_OUTDUPL_FRAME_INFO),
                                     ctypes.POINTER(ctypes.POINTER(IDXGIResource)))(vtable[ACQUIRE_INDEX])
    info = DXGI_OUTDUPL_FRAME_INFO()
    res = ctypes.POINTER(IDXGIResource)()
    results = {}

    def measure(name, call, n=300):
        cycles, timeouts = [], 0
        for _ in range(n):
            start = thread_cycles()
            outcome = call()
            spent = thread_cycles() - start
            if outcome == "timeout":
                timeouts += 1
                cycles.append(spent)
            elif outcome == "frame":
                com.ReleaseFrame()
        results[name] = {"timeouts": timeouts, "us_median": statistics.median(cycles) / rate * 1e6 if cycles else None}

    def via_comtypes():
        try:
            com.AcquireNextFrame(5, ctypes.byref(info), ctypes.byref(res))
            return "frame"
        except Exception as error:  # comtypes raises on the timeout HRESULT
            return "timeout" if (getattr(error, "hresult", None) == WAIT_TIMEOUT or "887A0027" in str(error).upper()) else "error"

    def via_raw():
        hr = raw_acquire(this, 5, ctypes.byref(info), ctypes.byref(res))
        return "timeout" if hr == WAIT_TIMEOUT else ("frame" if hr >= 0 else "error")

    class Timeout(Exception):
        pass

    def via_raw_with_exception():
        hr = raw_acquire(this, 5, ctypes.byref(info), ctypes.byref(res))
        try:
            if hr == WAIT_TIMEOUT:
                raise Timeout(hr)
        except Timeout:
            return "timeout"
        return "frame" if hr >= 0 else "error"

    for _ in range(2):
        measure("comtypes AcquireNextFrame (raises COMError)", via_comtypes)
        measure("raw vtable AcquireNextFrame (returns HRESULT)", via_raw)
        measure("raw vtable + Python raise/catch", via_raw_with_exception)

    def nothing():
        return None
    floor = []
    for _ in range(2000):
        start = thread_cycles()
        nothing()
        floor.append(thread_cycles() - start)
    results["timing wrapper floor (empty call)"] = {"us_median": statistics.median(floor) / rate * 1e6}
    cam.release()
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
