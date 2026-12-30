"""Does a change gate on the GPU beat one on the CPU? (ROADMAP § 7.7)

A model need not run when its input is what it was. Who finds that out, and what does
it cost? Everything here is one loop: capture, decide, a 640x640 tensor, a model on
CUDA, its result on the CPU. The screen shows a new state 5 times a second.

none      every captured frame goes to the model
metadata  Windows' list of changed rectangles touches the watched region
cpu       grab_with_changes(): the region is read back and compared exactly
torch     the tensor is made on the GPU, and torch.equal() compares it with the last
gpu       GpuConverter(detect_changes=True): the conversion compares its own output

repeat    between two states the same picture is presented again, 60 times a second
beside    something moves beside the watched region
sparse    nothing is presented

The model is a stack of convolutions about as expensive as a small detector. It also
reads the state's number from the tensor, so a result says which state it is of.
Latency is from the state's Present() to that result. "Before the model" is that less the
model's own time, which says more about the GPU's clock than about a gate: an RTX 4060
that is asked for something 5 times a second runs at 350 MHz instead of 2,600.

On a hybrid laptop the tensor is made on the GPU that captures and moved to the CUDA
GPU with TensorTransfer: for `torch` before it can compare, for `gpu` only if it changed.

    python benchmarks/change_gate.py [--rounds 8] [--seconds 3] [--out result.json]

Needs the native extension, PyTorch with CUDA (and CuPy on a hybrid laptop), and a display.
"""
import argparse
import ctypes
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GATES = ("none", "metadata", "cpu", "torch", "gpu")
SCENES = ("repeat", "beside", "sparse")
SIZE = 640


def _cycles(of, call):
    count = ctypes.c_ulonglong()
    if not call(ctypes.c_void_p(of), ctypes.byref(count)):
        raise ctypes.WinError()
    return count.value


def cpu_cycles():
    """Of this process, all threads. time.process_time() counts in steps of 15.6 ms."""
    return _cycles(-1, ctypes.windll.kernel32.QueryProcessCycleTime)


def cycles_a_second():
    """What one busy core counts."""
    def here():
        return _cycles(-2, ctypes.windll.kernel32.QueryThreadCycleTime)
    rates = []
    for _ in range(5):
        began, count = time.perf_counter(), here()
        while time.perf_counter() < began + 0.02:
            pass
        rates.append((here() - count) / (time.perf_counter() - began))
    return max(rates)


class Source:
    """The test source, in a process of its own; see native/src/bin/latency_source.rs."""

    def __init__(self, width, height, fps=60):
        from rapidshot._bench.section7 import SOURCE
        from rapidshot.util.pixel_age import PresentLog

        self.folder = tempfile.TemporaryDirectory()
        path = Path(self.folder.name) / "presents.jsonl"
        self.process = subprocess.Popen(
            [str(SOURCE), str(width), str(height), str(fps), "repeat", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.wait_for("ready")
        self.log = PresentLog(path, self.frequency)

    def wait_for(self, event):
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("the test source ended")
            row = json.loads(line)
            if row["event"] == "ready":
                self.frequency = row["qpc_frequency"]
            if row["event"] == event:
                return

    def show(self, scene):
        self.process.stdin.write(scene + "\n")
        self.process.stdin.flush()
        self.wait_for("workload")

    def close(self):
        self.process.stdin.close()
        self.process.wait(10)
        self.log.close()
        self.folder.cleanup()


class Model:
    def __init__(self, square):
        import torch
        from rapidshot.util import pixel_age

        self.torch, self.clock = torch, pixel_age
        layers, channels = [], 3
        for out, stride in ((48, 2), (96, 2), (128, 1), (128, 1), (256, 2), (256, 1), (256, 1), (512, 2), (512, 1), (128, 1)):
            layers += [torch.nn.Conv2d(channels, out, 3, stride, 1), torch.nn.SiLU()]
            channels = out
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(*layers).cuda().half().eval()
        cells = (np.arange(pixel_age.MARKER_BITS) + 0.5) * pixel_age.CELL * SIZE / square
        self.x = torch.tensor(cells.astype(int), device="cuda")
        self.y = int(pixel_age.MARKER_HEIGHT / 2 * SIZE / square)
        self.calls, self.seconds = 0, []

    def __call__(self, tensor):
        """The number of the state in the picture, once the model is done with it."""
        started = time.perf_counter()
        with self.torch.inference_mode():
            score = self.net(tensor).float().mean().reshape(1)
            answer = self.torch.cat((score, tensor[0, 0, self.y, self.x].float())).cpu().numpy()
        self.seconds.append(time.perf_counter() - started)
        bits = sum(int(bit > 0.5) << place for place, bit in enumerate(answer[1:]))
        number = (bits >> 8) & 0xFFFFFFFF
        whole = bits & 255 == self.clock.MAGIC and bits >> 40 == self.clock.checksum(number)
        return number if whole else None


def touches(rects, region):
    if rects is None:       # not known, so it may have
        return True
    left, top, right, bottom = region
    return any(x0 < right and x1 > left and y0 < bottom and y1 > top for x0, y0, x1, y1 in rects)


class Crossing:
    """The converter's tensor on the CUDA GPU, which is not the one that captures."""

    def __init__(self, converter):
        import rapidshot
        from types import SimpleNamespace
        from rapidshot._bench.gpu_tensor_to_cupy import CudaTensor

        self.transfer = rapidshot.TensorTransfer(converter)
        if self.transfer.destination_is_software:
            raise RuntimeError("there is no second GPU to run the model on")
        self.view = CudaTensor(SimpleNamespace(
            shared_output_handle=self.transfer.shared_destination_handle, transfer=self.transfer,
            output_byte_size=self.transfer.total_bytes, cuda_handle_type=4, cuda_dedicated=False),
            (self.transfer.total_bytes // 4,), device=0)
        self.array = self.view.array.view("float16").reshape(1, 3, SIZE, SIZE)

    def bring(self, torch):
        self.transfer.transfer()
        return torch.from_dlpack(self.array)


def on_gpu(gate, camera, model, region, note):
    """Loops that take their tensor from GpuConverter."""
    import rapidshot

    torch, converter, last, first, crossing = model.torch, None, None, True, None

    def step():
        nonlocal converter, last, first, crossing
        frame = camera.grab_frame()
        if frame is None:
            return
        with frame:
            if gate == "metadata" and not first and not touches(frame.dirty_rects, region):
                return
            if converter is None:
                options = {"detect_changes": True} if gate == "gpu" else {}
                converter = rapidshot.GpuConverter(frame, (SIZE, SIZE), dtype="float16", crop=region, **options)
            tensor = converter.process(frame)
        first = False
        if gate == "gpu" and not tensor.changed:
            return
        if crossing is None:
            try:
                tensor.to_torch()
                crossing = False
            except rapidshot.CrossAdapterRequired:
                crossing = Crossing(converter)
        value = crossing.bring(torch) if crossing else tensor.to_torch()
        if gate == "torch":
            if last is not None and torch.equal(value, last):
                return
            last = value.clone()
        note(model(value))
    return step


def on_cpu(camera, model, region, note):
    torch = model.torch

    def step():
        got = camera.grab_with_changes(region)
        if got is None:
            return
        with got:
            if not got.changes.indices:
                return
            # All four channels: taking three makes PyTorch repack them on every core.
            pixels = torch.from_numpy(got.pixels).cuda()
        value = pixels[..., :3].permute(2, 0, 1)[None].flip(1).half().div_(255)
        note(model(torch.nn.functional.interpolate(value, (SIZE, SIZE), mode="bilinear")))
    return step


def measure(gate, scene, seconds, source, model, region, core):
    import rapidshot
    from rapidshot.frame import _qpc_now

    source.show(scene)
    camera = rapidshot.create(output_color="BGRA")
    results = {}        # state: when the model was done with it first

    def note(number):
        if number not in results:
            results[number] = _qpc_now()
    try:
        step = on_cpu(camera, model, region, note) if gate == "cpu" else on_gpu(gate, camera, model, region, note)
        end = time.perf_counter() + 0.6
        while time.perf_counter() < end:
            step()
        results.clear()
        model.seconds.clear()
        started, cpu = _qpc_now(), cpu_cycles()
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            step()
        cpu, ended = cpu_cycles() - cpu, _qpc_now()
    finally:
        camera.release()
    source.log.refresh()
    shown = {number: row["qpc_before"] for number, row in source.log.frames.items()}
    margin = source.frequency // 8      # a state just before either end may be missing
    due = [number for number, at in shown.items() if started < at < ended - margin]
    ages = [(results[number] - shown[number]) * 1000 / source.frequency for number in due if number in results]
    return {"gate": gate, "scene": scene, "states": len(due), "missed": len(due) - len(ages),
            "unreadable": int(None in results), "calls": len(model.seconds),
            "calls_per_state": len(model.seconds) / max(1, len(results)),
            "latency_ms_p50": float(np.median(ages)), "latency_ms_p95": float(np.percentile(ages, 95)),
            "model_ms_p50": float(np.median(model.seconds) * 1000), "cpu_percent": cpu / core / seconds * 100}


def compare(runs, scene, gate, against, metric, rng):
    """Median of the paired differences in percent, with a 95% interval."""
    pick = {(r["round"], r["gate"]): r[metric] for r in runs if r["scene"] == scene}
    rounds = sorted({number for number, _ in pick})
    change = np.array([pick[n, gate] / pick[n, against] - 1 for n in rounds
                       if (n, gate) in pick and pick.get((n, against))]) * 100
    if not len(change):
        return "-"
    medians = np.median(change[rng.integers(0, len(change), (10000, len(change)))], 1)
    low, high = np.percentile(medians, (2.5, 97.5))
    return f"{np.median(change):+.1f}% [{low:+.1f}, {high:+.1f}]"


def report(runs):
    rng = np.random.default_rng(0)
    for run in runs:
        run["before_ms_p50"] = run["latency_ms_p50"] - run["model_ms_p50"]
    print("| scene | gate | model calls a state | before the model, ms | model, ms | latency p50 ms | p95 ms | CPU, % of a core | missed |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for scene in SCENES:
        for gate in GATES:
            some = [r for r in runs if r["scene"] == scene and r["gate"] == gate]
            if some:
                middle = {k: np.median([r[k] for r in some]) for k in some[0] if k not in ("scene", "gate")}
                print(f"| {scene} | {gate} | {middle['calls_per_state']:.2f} | {middle['before_ms_p50']:.1f} | "
                      f"{middle['model_ms_p50']:.1f} | {middle['latency_ms_p50']:.1f} | "
                      f"{middle['latency_ms_p95']:.1f} | {middle['cpu_percent']:.1f} | "
                      f"{sum(r['missed'] for r in some)} of {sum(r['states'] for r in some)} |")
    print("\n| scene | gpu against | before the model | latency p50 | CPU |\n| --- | --- | ---: | ---: | ---: |")
    for scene in SCENES:
        for against in GATES[:-1]:
            if not any(r["scene"] == scene and r["gate"] == against for r in runs):
                continue
            print(f"| {scene} | {against} | {compare(runs, scene, 'gpu', against, 'before_ms_p50', rng)} | "
                  f"{compare(runs, scene, 'gpu', against, 'latency_ms_p50', rng)} | "
                  f"{compare(runs, scene, 'gpu', against, 'cpu_percent', rng)} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--gates", nargs="+", choices=GATES, default=GATES)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import rapidshot
    camera = rapidshot.create()
    width, height = camera.width, camera.height
    camera.release()
    square = min(height, width * 3 // 4)
    region, model = (0, 0, square, square), Model(square)
    core = cycles_a_second()
    source, runs = Source(width, height), []
    try:
        for number in range(args.rounds):
            jobs = [(gate, scene) for gate in args.gates for scene in args.scenes]
            random.shuffle(jobs)
            for gate, scene in jobs:
                runs.append({"round": number, **measure(gate, scene, args.seconds, source, model, region, core)})
            print(f"round {number + 1} of {args.rounds}", file=sys.stderr, flush=True)
    finally:
        source.close()
    if args.out:
        args.out.write_text(json.dumps({"screen": [width, height], "region": region, "seconds": args.seconds,
                                        "runs": runs}, indent=1) + "\n", encoding="utf-8", newline="\r\n")
    report(runs)


if __name__ == "__main__":
    main()
