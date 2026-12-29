"""A converted frame's way into ONNX Runtime's DirectML provider (ROADMAP 7.3a).

    python benchmarks/ort_bridge.py [--model model.onnx] [--source 1920x1080] [--json out.json]

Four routes from the same captured texture to the same model's outputs in NumPy:

- bound: ``GpuConverter.process()``, then ``rapidshot_ort.Session.run()``;
- read back: ``process()``, ``numpy()``, then onnxruntime's own DirectML session,
  which uploads the tensor again;
- OpenCV: colour, resize and scale on the CPU, from a frame that is already in
  memory, then the same session: what a CPU capture library leads to;
- the model alone, on a tensor in memory: what no route can beat by much.

Without ``--model`` it makes a small one, of two strided convolutions, so that the
route is most of the time. On a PC with two GPUs onnxruntime may choose another than
the one that captures, and the routes then compare GPUs: ``--device-id`` says which it
uses, and 0 is the one with the main display. It needs rapidshot-native, an ONNX Runtime with DirectML,
onnx and opencv, but no changing screen. Routes take turns, pass by pass.
"""
import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ort")]


def small_model(path, size):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weights = {"w1": rng.standard_normal((16, 3, 3, 3)) * 0.2, "w2": rng.standard_normal((32, 16, 3, 3)) * 0.1}
    strided = {"pads": [1, 1, 1, 1], "strides": [2, 2]}
    graph = helper.make_graph(
        [helper.make_node("Conv", ["images", "w1"], ["c1"], **strided),
         helper.make_node("Relu", ["c1"], ["r1"]),
         helper.make_node("Conv", ["r1", "w2"], ["c2"], **strided),
         helper.make_node("Relu", ["c2"], ["r2"]),
         helper.make_node("GlobalAveragePool", ["r2"], ["features"])],
        "small", [helper.make_tensor_value_info("images", TensorProto.FLOAT16, [1, 3, size, size])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT16, [1, 32, 1, 1])],
        [numpy_helper.from_array(w.astype(np.float16), name) for name, w in weights.items()])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), str(path))
    return path


def picture(width, height):
    """A desktop-like BGRA picture: flat areas, edges and some detail."""
    rng = np.random.default_rng(1)
    image = np.full((height, width, 4), 235, np.uint8)
    for _ in range(60):
        x, y = rng.integers(0, width - 40), rng.integers(0, height - 40)
        image[y:y + rng.integers(20, 300), x:x + rng.integers(20, 500), :3] = rng.integers(0, 256, 3)
    image[height // 2:, width // 2:, :3] = rng.integers(0, 256, (height - height // 2, width - width // 2, 3))
    image[..., 3] = 255
    return image


def measure(routes, runs, passes):
    """For each route and pass: p50 and p95 in ms, and CPU ms of this process per run."""
    for route in routes.values():
        for _ in range(15):
            route()
    rows = {name: [] for name in routes}
    for _ in range(passes):
        for name, route in routes.items():
            samples, cpu = [], time.process_time()
            for _ in range(runs):
                start = time.perf_counter()
                route()
                samples.append((time.perf_counter() - start) * 1e3)
            cpu = (time.process_time() - cpu) * 1e3 / runs
            rows[name].append([float(np.percentile(samples, 50)), float(np.percentile(samples, 95)), cpu])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, help="a model with one square NCHW input of RGB from 0 to 1")
    parser.add_argument("--source", default="1920x1080", help="size of the captured picture")
    parser.add_argument("--runs", type=int, default=150)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--device-id", type=int, help="the GPU of onnxruntime's own session; default: its choice")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    import cv2
    import onnxruntime

    import rapidshot
    import rapidshot_ort
    from rapidshot import native
    from rapidshot._frame_bus import _texture_at
    from rapidshot.frame import Frame
    from rapidshot_ort import _capi

    model = args.model or small_model(Path(tempfile.mkdtemp(prefix="rapidshot-ort-")) / "small.onnx", 640)
    options = {} if args.device_id is None else {"device_id": args.device_id}
    uploading = onnxruntime.InferenceSession(str(model), providers=[("DmlExecutionProvider", options)])
    on_cpu = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    (given,) = uploading.get_inputs()
    size, dtype = given.shape[-1], {"tensor(float16)": "float16", "tensor(float)": "float32"}[given.type]

    width, height = map(int, args.source.split("x"))
    bgra = picture(width, height)
    texture = native.require().TestTexture(width, height, bgra.tobytes(), shared=True, keyed_mutex=False, unkeyed=True)
    frame = Frame(texture=_texture_at(texture.pointer), on_release=lambda: None, region=(0, 0, width, height),
                  source_id=1)
    converter = rapidshot.GpuConverter(frame, (size, size), dtype=dtype)
    session = rapidshot_ort.Session(model, converter)
    tensor = converter.process(frame)
    in_memory = tensor.numpy().copy()

    differences = {"a copy, on DirectML": session.verify(tensor)}
    bound = session.run(tensor)
    names = [output.name for output in uploading.get_outputs()]
    differences["onnxruntime's CPU provider"] = max(
        float(np.abs(bound[name].astype(np.float64) - other).max())
        for name, other in zip(names, on_cpu.run(None, {given.name: in_memory})))

    def with_opencv():
        rgb = cv2.resize(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB), (size, size), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None].astype(dtype)
        uploading.run(None, {given.name: np.ascontiguousarray(x)})

    routes = {
        "bound (rapidshot-ort)": lambda: session.run(converter.process(frame)),
        "read back, uploaded again": lambda: uploading.run(None, {given.name: converter.process(frame).numpy()}),
        "OpenCV on the CPU, uploaded": with_opencv,
        "the model alone": lambda: uploading.run(None, {given.name: in_memory}),
    }
    rows = measure(routes, args.runs, args.passes)

    result = {
        "model": args.model.name if args.model else "small (two convolutions)",
        "input": f"{given.shape} {dtype}", "source": args.source, "onnxruntime": _capi.api().version,
        "rapidshot": rapidshot.__version__, "machine": platform.processor(), "device_id": args.device_id, "runs": args.runs,
        "largest_difference_from": differences, "p50_p95_cpu_ms_per_pass": rows,
    }
    print(f"{result['model']}, {result['input']}, from {args.source}, ONNX Runtime {result['onnxruntime']}")
    for name, value in differences.items():
        print(f"  largest difference from {name}: {value:.2g}")
    for name, passes in rows.items():
        p50, p95, cpu = zip(*passes)
        print(f"  {name:28s} p50 {min(p50):6.2f}-{max(p50):.2f} ms   p95 {np.median(p95):6.2f}   CPU {np.median(cpu):5.1f}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
