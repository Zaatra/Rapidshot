# rapidshot-ort

Run an ONNX model on what [RapidShot](https://github.com/Zaatra/Rapidshot) captures,
on an Intel, AMD or NVIDIA GPU, without the picture ever being copied to the CPU.

```bash
pip install "rapidshot-ort[windowsml]"
```

```python
import rapidshot
import rapidshot_ort

camera = rapidshot.create()
session = None
while True:
    frame = camera.grab_frame()
    if frame is None:                           # nothing changed on the screen
        continue
    with frame:
        if session is None:
            converter = rapidshot.GpuConverter(frame, (640, 640), dtype="float16",
                                               fit="letterbox")
            session = rapidshot_ort.Session("model.onnx", converter)
        tensor = converter.process(frame)
    outputs = session.run(tensor)               # {output name: numpy.ndarray}
```

Boxes the model finds are in tensor pixels. `tensor.to_screen(boxes)` puts them back
on the desktop. The best one of a YOLO11 model, as Ultralytics exports it (`dtype="float32"`):

```python
found = outputs["output0"][0].T                 # (8400, 84): x, y, w, h, then 80 scores
x, y, w, h = found[found[:, 4:].max(axis=1).argmax()][:4]
box = tensor.to_screen([[x - w / 2, y - h / 2, x + w / 2, y + h / 2]])
```

For all of them, keep the scores you trust and drop overlapping boxes first (NMS).

- **The model reads the converter's own buffer.** Build the converter with the size
  and `dtype` of the model's input; a mismatch is refused and says which one it is.
  A batch works too: one `process(frame, regions=[...])`, one `run()`.
- **Models with one input only.** Outputs come back as NumPy arrays.
- **Convert and run in turn.** `run()` returns when the model has finished. Calling
  `process()` on another thread while it runs overwrites what the model is reading.
- **`session.verify(tensor)`** runs the model on the bound buffer and on an ordinary
  copy of it, and raises if the results differ. ONNX Runtime does not check what it is
  given, so a session that runs is no proof. Worth one call on a GPU or driver that is
  new to you.

## Which ONNX Runtime

| extra | package | |
| --- | --- | --- |
| `[windowsml]` | `onnxruntime-windowsml`, 1.30 and later | recommended |
| `[directml]` | `onnxruntime-directml` | ends at 1.24.4 |

Plain `onnxruntime` has no DirectML and is refused. All of them install the same
`onnxruntime` folder, and one put over another leaves a mixture. Uninstall every one of
them before you change to another. Python 3.11 to 3.14.

## Measured

From a captured picture to the model's results in NumPy, on an Intel desktop
(Core Ultra 5 235, its integrated GPU), with ONNX Runtime 1.30.0. Median of each of
5 passes.

**YOLO11n**, 640x640 FP32, without NMS:

| | from 1080p | from 4K | CPU time a frame |
| --- | ---: | ---: | ---: |
| **bound by this package** | **15.8-17.2 ms** | **15.5-15.9 ms** | **1.0-2.6 ms** |
| tensor read back, then uploaded by onnxruntime | 17.9-19.8 ms | 17.5-20.4 ms | 17 ms |
| prepared with OpenCV on the CPU, then uploaded | 22.7-25.3 ms | 24.1-26.6 ms | 30-42 ms |
| the model alone | 14.7-15.5 ms | 14.6-14.9 ms | 15 ms |

**A very small model**, 640x640 FP16, to show the route itself:

| | from 1080p | from 4K | CPU time a frame, 1080p |
| --- | ---: | ---: | ---: |
| **bound by this package** | **1.6-2.1 ms** | **1.9-2.1 ms** | **0.4 ms** |
| tensor read back, then uploaded by onnxruntime | 3.5-4.3 ms | 4.2-5.3 ms | 3.5 ms |
| prepared with OpenCV on the CPU, then uploaded | 10.5-11.4 ms | 13.6-13.8 ms | 23.1 ms |
| the model alone | 1.2-1.5 ms | 1.2-1.4 ms | 1.4 ms |

The saving is a fixed time a frame, about 2 ms, so a smaller share with a larger model.
`benchmarks/ort_bridge.py --model your.onnx` measures yours.

**Correct, too.** The results are those of an ordinary copy of the tensor, bit for bit.
On photos in six desktop sizes and four rotations, YOLO11n found the same objects as
ONNX Runtime's CPU provider and as the original model in PyTorch, with edges at most
1.7 screen pixels from PyTorch's. In a window moved about two displays, with both
capture APIs, it found the bus where Windows had the photo.

**On an RTX 4060 laptop** that shows its screen with the RTX, ONNX Runtime 1.30.1, from
1080p:

| | YOLO11n | CPU time | very small model | CPU time |
| --- | ---: | ---: | ---: | ---: |
| **bound by this package** | **4.3 ms** | **1.6 ms** | **0.5-0.6 ms** | **0.2 ms** |
| tensor read back, then uploaded by onnxruntime | 6.6-6.7 ms | 6.2 ms | 1.9 ms | 1.7 ms |
| prepared with OpenCV on the CPU, then uploaded | 9.6-10.0 ms | 25.8 ms | 7.0-7.2 ms | 24.2 ms |
| the model alone | 3.9-4.0 ms | 4.1 ms | 0.5 ms | 0.5 ms |

**On a laptop with two GPUs** the model runs on the one that shows the screen, since that
is where the tensor is: usually the integrated one. If the other is much faster, use
it instead. With this laptop in hybrid mode YOLO11n took 38 ms bound, on its Intel UHD,
and 8 to 15 ms when the tensor was read back and given to an ordinary
`onnxruntime.InferenceSession` on the RTX.

**Not tested:** AMD GPUs.

## Why not an `onnxruntime.InferenceSession`

The `onnxruntime` Python package has ONNX Runtime built into its extension module. The
`onnxruntime.dll` beside it is a second copy, which Python never loads, and the only one
whose DirectML functions can be reached. What is bound in one means nothing to the
other. So this package makes its own session through that DLL's C API, with `ctypes`:
nothing to compile. Functions are found by their fixed place in a table that ONNX
Runtime only ever extends. Those places were checked against the published headers of
1.24.4, 1.30.0, 1.30.1 and 1.32.0, and each function has to lie inside the DLL before it
is called.
