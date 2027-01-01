# RapidShot

[![CI](https://github.com/Zaatra/Rapidshot/actions/workflows/ci.yml/badge.svg)](https://github.com/Zaatra/Rapidshot/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/rapidshot)](https://pypi.org/project/rapidshot/)
[![Python](https://img.shields.io/pypi/pyversions/rapidshot)](https://pypi.org/project/rapidshot/)
[![License](https://img.shields.io/pypi/l/rapidshot)](https://github.com/Zaatra/Rapidshot/blob/main/LICENSE)

**The Windows desktop, in Python, fresher than DXcam and mss on every PC we
measured: a NumPy array when you want one, a model-ready GPU tensor when you
don't (letterboxed and normalized, with the model's boxes mapped back to the screen),
H.264 or HEVC encoded on the GPU (new in 2.12), or AV1 on newer Intel GPUs, and only the tiles that actually changed,
verified byte for byte and delivered as a stream, a callback or an `async for`. Python 3.9 to 3.15.**

```text
Windows desktop ─┬─ native GPU frame → fused preprocessing → Torch / CuPy / DLPack
                 └─ exact changed tiles → the 1.5 MiB that moved, not the 7.9 MiB frame
```

## Measured, not claimed

Same benchmark, same build, on three PCs and four graphics configurations. Each
library was timed by **pixel age**: how old the screen's pixels were, from
Windows' own `Present()` of the frame, by the time they were a
`(1, 3, 640, 640)` FP16 tensor ready for a model. Medians of five passes.

| PC | screen | RapidShot `GpuConverter` | DXcam | fresher by | CPU per frame, RapidShot vs DXcam |
| --- | --- | ---: | ---: | ---: | ---: |
| Intel desktop, Core Ultra 5 235 | 1080p, 100 Hz | **22.4 ms** at 100.0 fps | 37.2 ms at 86.5 fps | **14.8 ms** | **0.4** vs 11.9 ms |
| Lunar Lake laptop, Core Ultra 5 226V | 1200p, 60 Hz | **36.3 ms** at 59.5 fps | 47.4 ms at 51.2 fps | **11.0 ms** | **1.1** vs 20.3 ms |
| RTX 4060 laptop, Optimus | 1600p, 165 Hz | **15.4 ms** at 162.7 fps | 24.2 ms at 108.2 fps | **8.8 ms** | **1.2** vs 8.9 ms |
| RTX 4060 laptop, NVIDIA only | 1600p, 165 Hz | **13.9 ms** at 164.6 fps | 22.3 ms at 135.1 fps | **8.4 ms** | **0.9** vs 9.2 ms |

On every one of them RapidShot's GPU path delivered the **freshest pixels, at
the screen's full refresh rate, for 4-14% of DXcam's CPU**. And you do not need
the GPU path to come out ahead: plain `grab()` into NumPy also beat DXcam's
default backend on frames, pixel age and CPU on all four.

![Pixel age and CPU per frame on four configurations](https://raw.githubusercontent.com/Zaatra/Rapidshot/main/images/benchmark-2.7.svg)

The full tables, memory included, are in [Performance](#performance), and
[`rapidshot benchmark`](#run-it-on-your-machine) runs the same harness on your
machine. **No AMD GPU has run it yet.** If you have one, or an HDR display, or
any setup unlike the four above, [your numbers are the most useful thing you
can send](#help-wanted-amd-gpus-hdr-displays-and-unusual-setups).

### And since 2.9: only the pixels that changed

A second claim, on its own fixture. `grab_tiles()` stages only the tiles
Desktop Duplication reports dirty, then checks **every byte of them** against a
private history — so what comes back is exactly what changed, not what the
compositor hinted at. A scripted desktop presents 1,530 known states at
30 updates/s; a consumer must find a marker in each and finish inside the
33.33 ms frame budget. **Both libraries run the same OpenCV search**, and DXcam
is handed change bounds from an independent full-frame byte scan, so this
compares libraries rather than algorithms:

| Same search, both sides | correct and on time | result pixel age p50/p95 | CPU, % of one core | GPU readback per result |
| --- | ---: | ---: | ---: | ---: |
| **RapidShot `grab_tiles()`** | **1,517/1,530** | **5.09 / 9.07 ms** | **14.09%** | **1.51 MiB** |
| DXcam 0.3.0 `grab_view()` + full byte scan | 1,514/1,530 | 7.30 / 10.28 ms | 24.81% | 7.91 MiB |

Three updates apart on the deadline, so the deadline is not the story — the
**cost** is. Identical answers, zero wrong detections on either side, for
**43% less CPU**, **2.2 ms fresher pixels** and **5.2× fewer bytes off the GPU**
per result. Against DXcam's *best* waiting strategy the CPU gap narrows but
does not close: still a third less. And against the pipeline most projects
actually write — a stock full-frame search — the same fixture finishes **0 of
1,530** inside the deadline, because that search alone takes 68.89 ms.

The tables, the crossover where this stops paying, the ~8 MiB it costs and the
one-hour soak behind it are in [Only what changed](#only-what-changed).
The table is **Intel graphics, 1080p, 100 Hz**. An RTX 4060 laptop at 2560×1600
passed the same correctness checks; AMD has not run it.

## Why RapidShot

- **Fresher frames.** A frame is converted where it was captured, in one GPU
  dispatch, and handed over without a readback. The figures above are that path.
- **Only what changed, and it is exact.** `grab_tiles()` copies just the dirty
  tiles off the GPU and then verifies them byte for byte against a private
  history, alpha included, so the change map is the truth rather than the
  compositor's hint — with a scheduled full-frame audit to prove it. Of the
  libraries we checked, none exposes a *verified* change map: DXcam 0.3.0
  exposes no change metadata at all, and `windows-capture` 2.0.1 has dirty
  regions in its Rust API but not in its Python frame wrapper. Either way, a
  hint is not a check. When most of the screen changes, it switches to one
  whole-frame copy by itself.
- **Model-ready tensors in one line.** Crop, resize, colour order,
  normalisation, FP16 and layout in a single Direct3D 12 dispatch, then
  `to_torch()`, `to_cupy()` or `to_dlpack()`, zero-copy. No `ctypes`.
- **Hybrid laptops handled.** Optimus-style machines capture on the integrated
  GPU and run CUDA on the discrete one. RapidShot converts first and moves the
  2.46 MB tensor rather than a 16 MB frame, and was verified byte-exact on a
  real Intel UHD → RTX 4060 pair.
- **Any source.** Whole displays, regions or single windows, through DXGI
  Desktop Duplication or Windows.Graphics.Capture, with a planner that
  measures which backend is fresher on *your* machine instead of guessing.
- **Still a screenshot library.** `pip install rapidshot`, `camera.grab()`, a
  NumPy array. No GPU knowledge, no compiler, no native extension.
- **Correct before fast.** Every conversion is checked against an independent
  reference before it is timed. A fast wrong answer is worthless.

RapidShot began as a merge of [DXcam](https://github.com/ra1nty/DXcam) forks
and keeps a familiar API; the capture path, the colour pipeline and the GPU
interop have since been rewritten.

## Quick start

A screenshot, as a NumPy array. No GPU knowledge, no native extension:

```python
import rapidshot

camera = rapidshot.create()          # primary output, RGB
frame = camera.grab()                # (H, W, 3) uint8, or None if nothing changed
if frame is not None:
    print(frame.shape)
    frame.release()                  # return the pooled buffer
camera.release()
```

A model-ready FP16 tensor on the GPU, never touching the CPU. Needs
`rapidshot[native]`:

```python
import rapidshot

camera = rapidshot.create()
stream = rapidshot.TensorStream(camera, size=(640, 640),
                                dtype="float16", layout="NCHW")

for tensor in stream:
    prediction = model(tensor.to_torch())
```

Use `TensorStream` rather than writing that loop by hand. It closes the four
ways a hand-written loop goes quietly wrong: a held frame stalls capture, the
reused output buffer races the model, `None` means both "nothing changed" and
"capture has died", and a rebuilt capture can land on a new adapter.

> **On a hybrid laptop, `to_torch()` above raises `CrossAdapterRequired`.** That
> is not a bug. On an Optimus-style machine the display, and therefore capture,
> lives on the integrated GPU while CUDA only sees the discrete one, so there is
> nothing for CUDA to import until the tensor has crossed. Add one object:
> [Hybrid GPU laptops](#hybrid-gpu-laptops). `rapidshot.diagnose()` tells you
> which kind of machine you are on before you write any of this.

For explicit control, drive the converter yourself:

```python
camera = rapidshot.create()

with camera.grab_frame() as frame:            # GPU texture, no CPU copy
    converter = rapidshot.GpuConverter(       # build once, reuse every frame
        frame, (640, 640), dtype="float16", layout="NCHW",
    )
    tensor = converter.process(frame)
    x = tensor.to_torch()                     # zero-copy
    prediction = model(x)
```

`GpuConverter` takes the frame first: it needs the source surface to size its
resources. Build it once outside your loop and call `process()` per frame; the
output buffer is reused, which is why `TensorStream` synchronises before
overwriting it.

`to_cupy()` and `to_dlpack()` are the same tensor by other routes:

```python
array   = tensor.to_cupy()     # cupy.ndarray, zero-copy
capsule = tensor.to_dlpack()   # any framework implementing DLPack
```

All three alias the converter's buffer, so the next `process()` overwrites them.
Clone if you need one to outlive the next frame.

## Choose your path

| Goal | API | CPU pixels? | Native required? |
| --- | --- | --- | --- |
| NumPy screenshot | `camera.grab()` | Yes | No |
| A few pixels of each image | `camera.grab_view()` | Yes, uncopied | No |
| Several displays, or a region across them | `rapidshot.MonitorGroup()` | Yes | No |
| Record what is captured, and play it back as a camera | `camera.record()`, `rapidshot.Recording` | Either | No |
| Which tiles changed, exactly | `camera.grab_with_changes()` | Yes | No |
| Only the changed tiles' pixels | `camera.grab_tiles()` | Yes | No |
| Either, in several parts of a program | `camera.track_changes()` for each | Yes | No |
| The same, from a running stream | `camera.start(tiles=True)` | Yes | No |
| Several consumers of one capture | `camera.add_reader()` on that stream | Yes | No |
| Wait for the screen to change, instead of `sleep()` | `camera.wait_for_change()` on that stream | Yes | No |
| Be called when the screen changes | `camera.on_change(callback)` on that stream | Yes | No |
| The same in `asyncio` | `async for frame in camera.add_reader()` | Yes | No |
| Remote desktop, screen sharing | `camera.grab_tiles()`; for long video, `grab_frame()` and a GPU encoder | Either | For the encoder path |
| One window | `create(source=Window.find(...))` | Either | **Yes** (WGC) |
| Which backend, measured | `rapidshot.plan(calibrate=True)` | -- | No |
| GPU frame, no readback | `camera.grab_frame()` | No | No |
| Model-ready FP16 tensor | `rapidshot.GpuConverter` | No | **Yes** |
| Capture-to-model loop | `rapidshot.TensorStream` | No | **Yes** |
| Several GPU consumers of one capture | `camera.share()` | No | **Yes** |
| PyTorch | `tensor.to_torch()` | No | **Yes** |
| CuPy | `tensor.to_cupy()` | No | **Yes** |
| Any DLPack framework | `tensor.to_dlpack()` | No | **Yes** |
| Encoder input (NV12 / P010) | `GpuConverter(pixel_format=…)`, `output="texture"` for NV12 | No | **Yes** |
| Hybrid GPU (Optimus) | `GpuConverter` + `TensorTransfer` | No | **Yes** |

## Installation

```bash
pip install rapidshot
```

That is the whole library for CPU and D3D11 capture: `grab()`, `grab_frame()`,
regions, colour conversion, dirty rects, exact changed tiles, video recording.
**No toolchain, no compiler, no GPU requirement.** Windows 10 or 11, and Python
3.9 to 3.15.

The GPU tensor, window capture and the hybrid-GPU transfer need the prebuilt
native extension:

```bash
pip install "rapidshot[native]"
```

This needs **`rapidshot-native >= 0.5.0`**: 0.2.0 is the minimum that exports
`GpuConverter` and `TensorTransfer`, 0.3.0 adds the Windows.Graphics.Capture
session behind `backend="wgc"` and window capture, 0.3.1 makes NV12/P010
chroma left-sited, as H.264 and HEVC expect, 0.4.0 tone-maps HDR into NV12,
0.5.0 adds NV12 written straight into a texture for a hardware encoder and
stops `GpuConverter` blocking other Python threads while the GPU works,
0.6.0 makes an idle poll of the optional native duplicator
(`RAPIDSHOT_DUPLICATOR=native`) cheaper, 0.7.0 has it name a locked PC or a
sleeping display when capture is refused, 0.8.0 adds letterboxing, a mean and
std per colour, upright tensors from rotated displays, and GPU objects that any
thread may release, and 0.9.0 adds `Encoder` on Intel and
NVIDIA GPUs and change detection on the GPU. With
an older extension, RapidShot names the version a feature needs instead of
failing obscurely:

```text
rapidshot.util.errors.NativeExtensionError: GpuConverter12 requires rapidshot-native >= 0.2.0; the installed
extension is version 0.1.0, from rapidshot-native wheel.

Upgrade the prebuilt wheel:
    pip install --upgrade 'rapidshot-native>=0.2.0'
```

Other extras: `rapidshot[gpu_cuda12]` or `[gpu_cuda13]` for CuPy (pick one;
the `cupy-cudaNNx` wheels are mutually exclusive), `rapidshot[benchmark]` for
the [benchmark command](#run-it-on-your-machine), and `rapidshot[all]` for
everything that is not CUDA-version-specific.

Check what your machine actually has:

```python
import rapidshot
print(rapidshot.diagnose())
```

It reports the adapters, outputs, which GPU drives each display, whether the
native extension loaded and from where, and which optional dependencies are
present, before you write any capture code.

## The pipeline

```text
                              ┌── NumPy / OpenCV        grab()
                              │
   DXGI / WGC ──→ GPU frame ──┼── raw GPU texture       grab_frame()
                              │
                              └── GpuConverter
                                       │
                          crop · resize · RGB/BGR
                          normalize · FP16 · layout
                              (one GPU dispatch)
                                       │
                          ┌────────────┼────────────┐
                          ↓            ↓            ↓
                       Torch         CuPy        DLPack
```

On a hybrid laptop the tensor crosses adapters *after* preprocessing, so what
moves is a small tensor rather than a full frame; see
[Hybrid GPU laptops](#hybrid-gpu-laptops).

## Capturing to NumPy

```python
camera = rapidshot.create(output_color="BGR")          # RGB, BGR, RGBA, BGRA, GRAY
frame  = camera.grab(region=(0, 0, 1920, 1080))        # left, top, right, bottom
```

`create(output_memory="gpu")` has `grab()` convert on the GPU and return CuPy arrays, which
stay there. That needs CuPy and an NVIDIA GPU, and raises an `UnavailableError` without. On
any GPU, use [`grab_frame()`](#gpu-resident-frames).

`grab()` returns `None` when nothing has changed: Desktop Duplication reports
only *changed* content, so an idle desktop legitimately produces no frames. To
have the screen as it is at this moment, changed or not:

```python
picture = camera.grab(now=True)             # never None; raises if it cannot
with camera.grab_frame(now=True) as frame:  # the same, as a GPU texture
    ...
```

That is for the first picture of a still screen, or after a pause, not for every
frame: it takes about 25 ms at 1080p. It is always 8-bit SDR, without the mouse
pointer unless the camera has `cursor=True`, and not for a camera on a window.
Needs `rapidshot-native` 0.10.0.

To look at some pixels of each image, there is no need to copy all of them:

```python
view = camera.grab_view()
if view is not None:                        # None when nothing has changed, like grab()
    with view:
        blue, green, red, _ = view.pixels[540, 960]
```

`view.pixels` is the captured image itself: read-only, always BGRA. Only what changed is
brought from the GPU. On an Intel GPU at 1080p, reading 144 pixels took 0.75 ms an image
instead of 1.89 with a small window changing, and 1.8 instead of 2.5 with a big one. To
read all of an image, `grab()` is faster, and for one spot `grab(region=...)` is as
cheap. On an HDR display every image is converted whole, so a view saves little there.

Capture goes on while you hold views, up to `pool_size_frames` of them (2 unless you
say otherwise in `create()`). An array cut out
of `view.pixels` stays valid after the release, but it keeps the whole image in memory:
`copy()` what you keep.

Continuous capture runs on a background thread:

```python
camera.start(target_fps=60, video_mode=True)
for _ in range(120):
    frame = camera.get_next_frame()
    ...
camera.stop()
```

With `video_mode=True` there is a frame for every tick of `target_fps`, so that a video
written from them plays at the right speed: while the screen stands still, the last frame
is repeated, with the same id. Read them in order with `get_next_frame()`. If the stream is
held up for less than a second, it makes up for it; a longer gap, as when the display
sleeps, is missing from the video and counted in `camera.stream_stats`. The rate need not
be a whole number: `target_fps=29.97`.

`target_fps` describes the capture side. What a model or an agent cares about
is how old its frame is, so say that instead:

```python
camera.start(target_fps=240, policy="latest", max_age_ms=12)
frame = camera.get_latest_frame()   # the newest frame, never older than 12 ms
print(camera.stream_stats)          # what was replaced, dropped or too old
```

| `policy=` | Frames waiting for the consumer | Read with |
| --- | --- | --- |
| `"latest"` (default) | One, replaced by each new frame, so nothing stale queues up | `get_latest_frame()` |
| `"drop_oldest"` (default with `video_mode=True`) | Up to `max_buffer_len`; when full, the oldest is dropped | `get_latest_frame()`, or `get_next_frame()` in order |
| `"block"` | Up to `max_buffer_len`, none dropped: capture waits for the consumer | `get_next_frame()`, in order |

`max_age_ms` makes the readers skip any frame capture has not seen on screen
within that time, and wait for a fresh one. A still screen's frame stays
usable, since every poll that finds nothing new confirms it; what expires is a
frame left behind while capture was stalled or held back. `stream_stats`
keeps the reasons apart: `stale_frames_replaced`, `consumer_drops`,
`frames_expired`, and `capture_drops` (screen updates Windows merged into a
later frame), plus the age of the frames handed out.

**Every image has an identity.** Ask for it, and a consumer can tell a repeat
from a new image, and count what it missed:

```python
frame, frame_id = camera.get_latest_frame(with_id=True)   # (None, None) if none came
missed = frame_id.sequence - previous.sequence - 1        # captured, but not read here
```

`grab()` and the other readers take `with_id=True` too, and the frames from
`grab_frame()`, `grab_with_changes()` and `grab_tiles()` have a `frame_id`.
Numbers go on across `stop()`, `start()` and recoveries; a new
`frame_id.generation` means capture was interrupted. `changes.since` is the id of
the frame a change map is relative to.

**Capture outlasts a sleeping display.** While the display is asleep, the PC
locked or the monitor unplugged, Windows refuses capture. The camera then waits,
looking about once a second, and carries on by itself with a fresh image.
`stop()` works at any time. To know what was missed:

```python
def report(gap):                    # a rapidshot.CaptureGap
    print(gap.state, gap.reason, gap.duration_ms)

camera.on_capture_gap = report      # "suspended", then "recovered" (or "failed")
print(camera.suspended_reason)      # why it is waiting now, or None
print(camera.capture_gaps)          # the last 64 that are over
```

The callback runs on the capturing thread, so return quickly. A failure Windows
gives no reason for still ends capture after five attempts.

**`policy="latest"` is the default since 2.8**, because it is what anything
live wants. It stops a slow consumer from paying for frames it will never
use, and a paused one from waking up to a backlog. `video_mode=True` keeps
`drop_oldest`, which repeating frames to hold a rate needs. Measured live with
[`benchmarks/freshness_policies.py --live`](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/freshness_policies.py):
a real camera on a 2560x1600, 165 Hz display under the frame-ID test source,
RGB output, pixel age from each frame's own `Present()`. Medians of 5 runs per
case in shuffled order, the RTX 4060 laptop
([DXGI](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/freshness-policies-live-dxgi.md),
[WGC](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/freshness-policies-live-wgc.md)):

| Consumer | `drop_oldest` (the default before 2.8) | `latest` (the default now) |
| --- | --- | --- |
| Model at 60 fps, Desktop Duplication | +764 MB, 5.50 ms capture CPU a frame, 112 frames captured a second, age p50 28.4 ms | +1 MB, **4.55 ms**, **132 fps**, **26.0 ms** |
| Model at 60 fps, WGC | +765 MB, 4.75 ms, 117 fps, 29.7 ms | +0 MB, **3.62 ms**, **144 fps**, **26.3 ms** |
| Agent that pauses 250 ms every second, Desktop Duplication | age p95 **352 ms**, max 502 ms, 117 frames older than the one before | age p95 23.9 ms, max 29.5 ms, none out of order |

The old default, `drop_oldest`, holds up to `max_buffer_len` (64) converted
frames behind a slow consumer, and once its two pooled buffers are out every
new frame is a fresh allocation: 1.9 million page faults in 6 s against 171. `latest` holds
one and recycles it, and the capture time it frees goes into capturing more
of the screen's frames, which is why its pixels are also 2-3 ms fresher here.
`block` only moves where frames are lost: behind a 30 fps writer it captured
40 frames a second where `drop_oldest` captured 111 and dropped the surplus,
and the frames it handed over were older (p50 2.2 s against 0.6 s). A
simulated-screen run of the same harness, which isolates the queue from
capture cost, gives the same picture
([1080p](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/freshness-policies-1080p.md),
[1600p](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/freshness-policies-1600p.md)).

One Desktop Duplication camera per output: DXGI allows one duplication per
display per process, so create several for several monitors.
`rapidshot.create()` returns the same camera for the same output if you ask
twice. WGC cameras have no such limit.

### Several displays

`MonitorGroup` captures several displays, or a `Region` that lies on more than
one, and makes one NumPy array of them when you ask for it:

```python
import rapidshot

with rapidshot.MonitorGroup() as group:       # or MonitorGroup(rapidshot.Region(...))
    bundle = group.capture(timeout_ms=1000)   # None when nothing has changed
    if bundle is not None:
        with bundle:
            picture = bundle.compose()        # the whole desktop, RGB
            print(bundle.skew_ms, bundle.missing)
```

Pixel `[y, x]` of the picture is the desktop's `(bundle.area[0] + x,
bundle.area[1] + y)`; what no display covers is 0. `bundle.parts` has each
display's own image, uncopied, with its place and its times.

**This is not synchronisation.** Windows updates each display separately.
`bundle.skew_ms` is 0 if there was a moment when all the images were on the
screen, and otherwise how long the first was gone before the last appeared. A
display that has not changed for a minute is not behind: its old image is still
what it shows. The times are those at which Windows presented the images, and a
panel can show them later.

After a change, the other displays get 1 ms to show the same update. With one
window over two displays (1080p at 100 and 75 Hz, one Intel GPU), all 557
bundles showed the same update on both; without that wait, 12 to 17% did not. A
bundle was 2.5 ms old at the median, and `compose(out)` took another 1.2 ms.

A display that is asleep or unplugged does not hold up the others: it is in
`bundle.missing`, with the reason, until it is back. A display in a group cannot
have a Desktop Duplication camera of its own at the same time. For tensors or
video, use a camera for each display.

### Recording and replay

To repeat a bug, or to test a program without its screen, record what a camera
captures and play it back later, on this PC or another:

```python
import rapidshot

camera = rapidshot.create()
with camera.record("bug.rsrec") as recorder:    # the file must not exist yet
    for _ in range(300):
        frame = camera.grab()                   # capture as usual meanwhile
camera.release()

camera = rapidshot.create(source=rapidshot.Recording("bug.rsrec"))
while (frame := camera.grab()) is not None:     # the same images again
    ...
print(camera.last_capture_error)                # "... has ended after N images"
camera.release()
```

> **A recording contains your screen**, with every password, message and name that
> was on it. It is not encrypted. Record only the part you need, with
> `record(path, region=...)`, and look at it before you give it to anybody:
> `for image in rapidshot.Recording(path).images()` gives its pixels as BGRA arrays.

The file holds the images without loss, as Windows delivered them, with their
changed rectangles, times, pointer, and the errors, rotations and changes of size
in between. The camera that plays it works in every way a live one does: NumPy,
tiles, GPU frames, tensors and video. It needs no display. Each capture gets the
next image at once, so every run sees the same; with `Recording(path,
realtime=True)` they come when they came then, and a slow program misses some.
`None` is not always the end: a recorded error gives it too, and so does a still
screen in real time. At the end, `last_capture_error` says so, or `grab()` raises with
`create(raise_on_failure=True)`.

`record()` captures nothing by itself, and `grab(now=True)` is not in the file. At
1080p on an Intel GPU, with one window changing, `grab()` took 8.1 ms instead of 7.8
at the median, and 4 s made 2 MB. A whole screen of noise made 8 MB an image. If the
disk cannot follow, capture waits for it (`recorder.waited_ms`).

It is for finding bugs, not for making videos. For those, see
[Hardware encoding](#hardware-encoding).

### Frame buffers and who owns them

`grab()` returns a `PooledBuffer`: a reused buffer, not a fresh array.
Allocating per frame costs about 1.6 ms on a 1080p RGB frame, because
first-touch page faults cost more than the conversion.

```python
frame = camera.grab()
if frame is not None:
    frame.shape, frame.dtype, frame.ndim
    pixel = frame[y, x]
    arr = np.asarray(frame)             # zero-copy, for cv2 / PIL / a model
    frame.release()                     # the one new line
```

**Release when you are done.** The buffer goes back to the pool and on to the
next capture. Reading it after release raises `BufferReleasedError` rather than
returning stale pixels. To keep the data, use `frame.copy()` or
`np.array(frame, copy=True)`.

On a rotated display, and for a `BGRA` region, no reused buffer fits: you get an
array of your own, whose `release()` does nothing. The same code handles both.

Forgetting to release is never *corrupting*: the pool will not hand out a
buffer someone is still reading. With a conversion (`RGB`, `BGR`, `RGBA`,
`GRAY`) an exhausted pool falls back to allocating. `BGRA` converts nothing, so
the frame you hold *is* the staging buffer and there is nothing to fall back to:
`grab()` returns `None` until one comes back.

Prefer plain arrays? `rapidshot.create(pool_output=False)`.

### Exact changed tiles

Opt-in, and the one thing here that no other Windows capture
library we checked offers at all. Two methods, both CPU BGRA8 SDR, both
keeping a **private byte-for-byte history** so the change map is verified
rather than trusted:

```python
import rapidshot

camera = rapidshot.create(output_color="BGRA")
try:
    frame = camera.grab_tiles(tight_rectangles=True, audit_every=120)
    if frame is not None:
        with frame:                                  # a lease: released on exit
            for rect in frame.changes.tight_rectangles:
                patch = frame.materialize(rect)      # owned array, just this box
                search(patch)
finally:
    camera.release()
```

- **`grab_with_changes()`** hands back the whole frame plus the change map. Use
  it when the consumer wants a full image anyway.
- **`grab_tiles()`** stages only the candidate tiles off the GPU — 1.51 MiB
  instead of 7.91 on a sparse 1080p frame — and exposes them as read-only views
  through `frame.tiles`, or as an owned crop through `materialize(rect)`. When
  most of the screen changes it switches to one whole-frame copy by itself.
- **`camera.track_changes()`** gives one part of the program a history of its own,
  with both methods on it. The camera's two methods each compare with the last image
  *that method* returned, so two callers take changes away from each other. An image
  one tracker captured is there for the others without another capture, and they
  share the image they compare with. Not in the released version yet.

```python
with camera.track_changes() as ocr, camera.track_changes((0, 800, 600, 1080)) as chat:
    tiles = ocr.grab_tiles()            # what changed since ocr's last image
    whole = chat.grab_with_changes()    # since chat's last image, in its region
```

**Why the hint is not the answer.** Desktop Duplication's dirty rectangles say
which tiles *may* have changed. RapidShot compares those candidate tiles
against its history byte for byte, **all four BGRA bytes including alpha**, and
reports only the tiles that genuinely differ. Where the metadata cannot be
trusted — a frame gap, a move rectangle, rotation, accumulated frames, missing
or invalid rectangles — it falls back to a full exact comparison and names the
case in `changes.fallback_reason`.

| What you get | What it means |
| --- | --- |
| `None` | No image was delivered; the same reporting as `grab()` |
| `reason="initial"` / `"reset"` | First frame, or the source, geometry or region changed: every tile marked |
| `reason="changed"` | These tiles differ, byte for byte |
| `reason="identical"` | A frame arrived and **nothing** changed: an empty tile set, not `None` |

`changes` also carries `indices` (row-major 128×128 tile IDs), `rectangles`
(clipped tile bounds), `tight_rectangles` (the bounding box of the actual byte
changes inside each tile, when `tight_rectangles=True`), `size`,
`present_time_qpc` (DXGI's own `LastPresentTime`) and `accumulated_frames`.
The change map stays readable after the frame is released.

#### From a running stream

`start(tiles=True)` delivers the same from a capture thread, under any
[queue policy](#capturing-to-numpy) and `max_age_ms`:

```python
import rapidshot

camera = rapidshot.create(output_color="BGRA")
camera.start(tiles=True)
try:
    for _ in range(600):
        frame = camera.get_latest_tiles()
        if frame is None:                            # nothing changed for a second
            continue
        with frame:
            for rect, tile in zip(frame.changes.rectangles, frame.tiles):
                update(rect, tile)
finally:
    camera.release()
```

**Each map is relative to the last frame you finished**, not the last one
captured. Frames replaced or dropped while your code was busy lose nothing: the
next map lists every tile that differs, and none that changed and changed back.

**Leaving the `with` block normally finishes the frame. An exception does not**,
so what you failed to handle is offered again, even if the screen stays still.
Without `with`, call `frame.finish()`; `frame.release()` alone only gives the
pixels back. Finish each frame before taking the next. `get_next_tiles()` reads
in order, as with `policy="block"`, and both take `tight_rectangles=True`.

On a 1080p Intel desktop, finding the changed tiles took 0.5-0.6 ms of CPU a
frame when little changed and 1.5-2.0 ms when everything did, against 3.9-5.0 ms
for streaming whole frames and comparing them
(`benchmarks/tile-stream-2026-12-28.json`).

#### Several consumers of one capture

`camera.add_reader()` gives each consumer its own place in the same stream: its
own region, `max_rate`, policy, `max_age_ms`, statistics, and maps relative to
the last frame *it* finished. The screen is captured once for all of them.

```python
import threading
import rapidshot

camera = rapidshot.create(output_color="BGRA")
camera.start(tiles=True)
ocr = camera.add_reader(region=(0, 0, 600, 300), max_rate=5)     # newest only
log = camera.add_reader(policy="block", max_buffer_len=30)       # every frame

def read_text():
    while not ocr.closed:                                        # until stop()
        frame = ocr.get_latest_tiles()
        if frame is not None:
            with frame:
                recognise(frame.changes.rectangles, frame.tiles)

def record():
    while not log.closed:
        frame = log.get_next_tiles()
        if frame is not None:
            with frame:
                write(frame.frame_id, frame.materialize())

for job in (read_text, record):
    threading.Thread(target=job).start()
```

**A reader with a `region` is given a frame only when something in it changed.**
Its tiles and rectangles are counted from the region's own corner, as with
`grab_tiles(region=...)`. On a 1080p Intel desktop a region cost 0.2-0.3 ms
of pixel age (`benchmarks/reader-regions-2026-12-28.json`).

**`max_rate` limits frames a second.** With `"latest"` you get the newest frame
each time the next one is allowed. `"drop_oldest"` and `"block"` queue at most
that many. The last change before the screen goes still always arrives.

**A slow, failing or stopped reader does not hold up the others.** Three stalled
readers changed a fourth's 95th-percentile pixel age by no more than it varies
between runs (1.3 ms with little changing, 5.5 ms with everything changing, at
1080p on an Intel desktop; `benchmarks/stream-readers-2026-12-28.json`). The one exception
is `"block"`, which is promised every frame: **while its queue is full, capture
waits, for everyone.** Close a reader you no longer need, and leave `start()`'s own
`policy` at `"latest"` if you never call `camera.get_latest_tiles()`.

Readers end with `stop()`; add them again after the next `start()`.

**Memory can be limited, and looked at.** On a busy screen every frame that is
kept is a whole image (8 MiB at 1080p, 32 MiB at 4K).
`start(tiles=True, max_memory_mb=300)` bounds all readers together: when it gets
tight, the oldest waiting frames of `"drop_oldest"` readers go, and for a
`"block"` reader capture waits. `camera.memory_stats()` says what is kept and
why, on any camera, and `reader.memory_stats()` how much of it one reader is
responsible for. With 257 MB kept, that was within 6 MB of what Windows counted
for the process.

**`camera.wait_for_change()` replaces `time.sleep()` in a script** that acts on
the screen and then needs the result:

```python
import rapidshot

camera = rapidshot.create(output_color="BGRA")
camera.start(tiles=True)

before = camera.wait_for_change(after=None)          # what the screen shows now
click_save()
dialog = camera.wait_for_change((600, 300, 1300, 800), after=before, timeout=5)
before.release()

if dialog is None:
    print("Nothing changed there within 5 seconds")
else:
    with dialog:
        read(dialog.materialize())
```

It returns as soon as that region differs from the `before` frame, so a dialog
that opened before the call is found at once, and changes elsewhere on the screen
do not end the wait. Neither does the PC being locked in between, unless the
region looks different afterwards. It returns the *first* difference, which can
be the start of an animation: call it again with the frame it returned to go on
waiting.

**`camera.on_change(callback)` calls you instead.** Each callback has its own
thread, so a slow one holds up neither capture nor the others: it is next called
with the newest frame, whose map covers everything since its last call.

```python
import rapidshot

camera = rapidshot.create(output_color="BGRA")
camera.start(tiles=True)

def read_text(frame):                    # released when this returns
    recognise(frame.changes.rectangles, frame.tiles)

text = camera.on_change(read_text, region=(0, 0, 600, 300), max_rate=5)
...
text.close()                             # waits for a call that is running
```

The first call has what the screen shows now, with every tile listed. If the
callback raises, that is logged, and the next call includes the changes it
missed.

**In `asyncio`, iterate over a reader.** This uses no extra thread, and a task
that is cancelled leaves nothing behind.

```python
import asyncio
import rapidshot

async def share(camera, send):
    with camera.add_reader(max_rate=30) as reader:
        async for frame in reader:                    # until stop()
            with frame:
                await send(frame.changes.rectangles, frame.tiles)
```

**It works for a single window too**, covered or not:
`rapidshot.create(source=Window.find("Notepad"), output_color="BGRA")`. Every
image of a window is read and compared whole, because the changed areas Windows
reports for windows leave some changes out. That took about 2 ms of CPU a frame
more than `grab()` at 1482x1041 and at 2560x1528 (RTX 4060 laptop).

Two complete examples: `examples/read_changed_text.py` runs OCR only on the
fields that changed, and `examples/wait_until_it_appears.py` waits for a dialog.

**It adapts to the screen.** While little changes, `grab_tiles()` works tile by
tile. When most of the screen changes, as in a game or full-screen video, it
copies the frame once and settles most tiles from a few rows, and the map stays
exact. CPU per delivered frame on an RTX 4060 laptop at 2560×1600, where a
plain `grab()` takes about 1.55 ms:

| Tiles that changed | `grab_tiles()` | with `tight_rectangles=True` |
| --- | ---: | ---: |
| 2%, such as typing or a cursor | **0.79 ms** | **0.93 ms** |
| 23% | 2.02 ms | 2.77 ms |
| 48% | 2.99 ms | 4.13 ms |
| 68% | 3.06 ms | 4.33 ms |
| All of them | 1.93 ms | 4.42 ms |

So it suits a remote desktop, where most frames change little. Leave tight
rectangles off for video and games. For long stretches of full-screen motion,
`grab_frame()` with a [GPU encoder](#hardware-encoding) avoids the CPU copy
altogether.

**Trust, measured rather than asserted.** `audit_every=N` runs a full pixel
comparison on every Nth hint-guided capture, corrects the map if the hints ever
under-reported, and disables hint-guided copies for that capture generation;
`camera.change_audit_stats()` reports the running totals. In a one-hour soak
through the public API this found **zero missed tiles in 187 full audits**,
beside 29,985 change maps each checked against an independent full scan.

**Leases, not copies.** `frame.pixels`, the tile views and a tiled snapshot are
leased until `release()`. Use the frame as a context manager or call `release()`
yourself; reading afterwards raises `BufferReleasedError`, and running out of
tiled snapshot slots raises `PoolExhaustedError` — both importable from
`rapidshot`. `pixels.copy()` and `materialize(rect)` give you an array that
outlives the lease. Editing a live lease is allowed: the history is updated
*before* the lease is exposed, so your edits cannot corrupt the next comparison.

**The search is yours.** RapidShot gives you the rectangles; it does not ship a
search planner or an OpenCV wrapper, because the right strategy depends on the
task. That also means the downstream saving only arrives if your consumer
really does restrict its work to those rectangles. What it saves, where it
stops paying, and what it costs to run are in
[Only what changed](#only-what-changed); the full contract, every fallback
reason and the concurrency rules are in
[`docs/EXACT_TILES.md`](https://github.com/Zaatra/Rapidshot/blob/main/docs/EXACT_TILES.md).

## Sources and backends

A *source* is what to capture; a *backend* is how its pixels are delivered.

```python
import rapidshot
from rapidshot import Monitor, Region, Window

camera = rapidshot.create(source=Monitor())                    # the primary display
camera = rapidshot.create(source=Monitor(1), backend="wgc")    # a display, through WGC
camera = rapidshot.create(source=Region(0, 0, 1280, 720))      # virtual-desktop coordinates
camera = rapidshot.create(source=Window.find("Notepad"))       # one window: always WGC
```

`print(rapidshot.output_info())` lists the displays, on all adapters, with the number of
each. It also shows which `device_idx` and `output_idx` a `Monitor` replaces:

```text
Device[0] Output[0]: Resolution:(1920, 1080) Rotation:0 Primary:True Position:(0, 0) Source:Monitor(0)
Device[0] Output[1]: Resolution:(1920, 1080) Rotation:0 Primary:False Position:(1920, 0) Source:Monitor(1)
```

| | Desktop Duplication (`"dxgi"`) | Windows.Graphics.Capture (`"wgc"`) |
| --- | --- | --- |
| Captures | a whole display | a display or a single window |
| Needs | nothing extra | `rapidshot-native >= 0.3.0` |
| Process on the display's adapter | required (RapidShot tries every adapter) | not required |
| Dirty / move rectangles, cursor shape | reported | `None` |
| Cameras per display | one | as many as you like |
| Frame time | DXGI's present time | arrival from the compositor (WGC's own timestamp is not a capture time) |

`backend="auto"` is the default. For a window it means WGC, the only backend
that can capture one. For a display named by `source` it follows the planner's
cached measurement, and without one it uses Desktop Duplication, falling back
to WGC with a warning only when every adapter refuses duplication. A call that
names no `source` keeps its 2.6 behaviour: Desktop Duplication, and the primary display only
if that is on the first adapter.

**Display scaling, and what RapidShot does to your program.** Positions, sizes and regions
are in real pixels, also on a display set to, say, 150 %. Windows gives those only to a
*per-monitor DPI aware* program, which plain `python.exe` is not (checked with 3.13 and
3.15). So when RapidShot first looks at the displays, in `create()` or `output_info()`, it
makes your whole program DPI aware. Windows cannot undo that. On a scaled display your
program then reads real pixels everywhere, and Windows stops enlarging its windows, even
those already open: they get smaller and sharper.

Decide that yourself before you use anything else of RapidShot, and before you open a
window:

```python
import rapidshot

rapidshot.set_process_dpi_aware(False)   # leave my program as it is
```

With `False`, RapidShot still works in real pixels, but positions your program asks
Windows for, such as the mouse's, may be in scaled ones. With `True` the program is made
DPI aware at once. It raises an `UnavailableError` if the program has already chosen
something else. 3.0 will leave your program alone unless you call it with `True`.

**What is in the picture:**

```python
camera = rapidshot.create(cursor=True)                                      # the mouse pointer too
camera = rapidshot.create(source=Window.find("Notepad"), client_area=True)  # no title bar, menu or frame
camera = rapidshot.create(source=Monitor(), backend="wgc", border=True)     # Windows marks it on the screen
```

`cursor=True` works on both backends. With Desktop Duplication RapidShot draws the
pointer itself, on the GPU, so it is in everything made from the frame: arrays, tiles,
tensors and video. A pointer that moves over a still screen then gives new images, at
most as many as the display shows, with its old and new place as the changed
rectangles. `client_area=True` follows the window when it is resized or its menu
changes. Both need `rapidshot-native` 0.10.0, except `cursor=True` through WGC.

**Which backend is better here?** Ask, and measure:

```python
plan = rapidshot.plan(Monitor(), consumer="torch", size=(640, 640), calibrate=True)
print(plan)
```

`calibrate=True` covers the primary display with RapidShot's test source for a
few seconds and times each backend's `grab()` at the size the source captures:
pixel age from the source's `Present()` to your code, frames delivered, CPU per
frame. The freshest wins; within 1 ms, the one delivering more frames; within
3% of those too, the cheaper one. The plan says which criterion decided, which
adapter the consumer is on, whether frames cross adapters and where the
preprocessing belongs. Results are cached per machine
(`%LOCALAPPDATA%\rapidshot\plans.json`), keyed on adapters, drivers, display
mode, the adapter driving the display, the power source and versions, so an
upgrade, a MUX switch or unplugging the charger is measured afresh.
`python -m rapidshot plan --calibrate` does the same from a terminal.

A calibration times the CPU path, `grab()` into NumPy. A GPU consumer uses
`grab_frame()` and `GpuConverter` instead, which it does not time, and the plan
says so rather than presenting the CPU result as the answer for both.

**A window's lifetime is part of the capture.** Resized: the camera rebuilds at
the new size and `camera.generation` increments. Minimised: each `grab()`
waits its timeout and returns `None`, without spinning. Closed: capture stops,
and `camera.last_capture_error` says the window was closed. With
`create(raise_on_failure=True)` the call raises that.

`examples/window_to_numpy.py` and `examples/window_to_tensor.py` are both paths
end to end, a window into NumPy and a window into a 640x640 FP16 tensor without
a CPU copy, and show each of those transitions as it happens.

## GPU-resident frames

`grab_frame()` hands back the Direct3D texture itself. Nothing is copied to
system memory.

```python
with camera.grab_frame() as frame:      # the context manager is the safe form
    tex = frame.d3d11_texture           # ID3D11Texture2D, valid until release
    print(frame.width, frame.height, frame.timestamp_qpc)
```

**A held frame blocks capture.** DXGI will not produce the next frame while a
reference is outstanding, so release promptly; `with` does it for you.

Frames also carry the compositor's metadata: `dirty_rects` and `move_rects` in
frame coordinates, `changed_fraction`, `accumulated_frames`, `cursor`,
`rotation_angle`, `protected_content` and `timestamp_qpc`. With Desktop
Duplication that is the present itself; with WGC it is when the frame arrived
from the compositor, taken on WGC's own thread, so `frame.age_ms` includes the
time a frame waited for you.

## Model-ready tensors

`GpuConverter` is one compute dispatch that does all of it:

| Option | Values |
| --- | --- |
| `size` | output `(width, height)` |
| `dtype` | `"float32"`, `"float16"`, `"uint8"` |
| `layout` | `"nchw"` (default), `"nhwc"` |
| `sampling` | `"bilinear"` (default), `"nearest"` |
| `normalize` | `True` → 0..1, `False` → 0..255, `"imagenet"` / `"clip"` → 0..1 with that mean and std (2.11) |
| `mean`, `std` | any others: one number, or `(red, green, blue)` whatever `bgr` is (2.11) |
| `bgr` | channel order |
| `crop` | `(left, top, right, bottom)`, frame coordinates, applied before resize |
| rotated displays | upright, as from `grab()`, in the same dispatch; `crop` and `regions` too (2.11, `rapidshot-native` 0.8.0) |
| `fit` | `"stretch"` (default), `"letterbox"`: keeps the shape and pads (2.11) |
| `pad_color` | the padding, 0 to 255; 114 by default, black for encoder input |
| `batch` / `regions=` | multi-ROI, **one dispatch**, returns `(N, …)` |
| `pixel_format` | `"nv12"` / `"p010"` for encoder input |
| `output` | `"buffer"` (default) or `"texture"`: NV12 written into a texture a hardware encoder reads |

Multi-ROI in a single dispatch:

```python
converter = rapidshot.GpuConverter(frame, (224, 224), batch=4)
tensor = converter.process(frame, regions=[
    (0, 0, 400, 300), (800, 40, 1000, 240),
])                                          # (2, 3, 224, 224)
```

**Letterbox, and boxes back to the screen** (2.11; the letterbox needs
`rapidshot-native` 0.8.0). `fit="letterbox"` resizes and pads as Ultralytics' YOLO
does, in the same dispatch; on the Intel GPU it was measured on, at no extra cost. `to_screen()` maps what the model
found back to desktop pixels, whichever way the tensor was made:

```python
converter = rapidshot.GpuConverter(frame, (640, 640), fit="letterbox")
tensor = converter.process(frame)
boxes = model(tensor.to_torch())            # (left, top, right, bottom, ...) in tensor pixels
on_screen = tensor.to_screen(boxes)         # the same, in desktop pixels
```

It adds no error of its own: at 1080p and 4K it names the exact pixel that was sampled.
It undoes the letterbox or stretch, the crop, the camera's region, the rotation of
the display, and the position of the display or window. It takes lists, NumPy and
CuPy arrays and Torch tensors, and leaves further columns such as the confidence
alone. With a batch, say which region: `to_screen(boxes, 1)`. If the answer comes
after the next frame was converted, keep `tensor.geometry` from before: it does not
change, and has the scale, the padding and a `to_screen()` of its own.

**Mean and std** (2.11) are applied in the same dispatch, and to the padding too:

```python
converter = rapidshot.GpuConverter(frame, (224, 224), normalize="imagenet")
converter = rapidshot.GpuConverter(frame, (224, 224), mean=0.5, std=0.5)    # -1..1
```

They are in the range `normalize` gives, so 0..1, or 0..255 with `normalize=False`; a
mean that is plainly for the other range is refused. Values that differ between the
colours need `rapidshot-native` 0.8.0. The resize stays bilinear, where CLIP's own
preprocessing is bicubic and crops the middle: `crop=` does the second.

**Skip the model when nothing changed** (2.12). The
same input gives the same answer, so there is no need to ask again:

```python
converter = rapidshot.GpuConverter(frame, (640, 640), fit="letterbox", detect_changes=True)
tensor = converter.process(frame)
if tensor.changed:                          # in any bit, from the one before
    boxes = model(tensor.to_torch())
```

The GPU compares the tensors in the same dispatch, and nothing is copied to the CPU. It
sees through a full-screen program that draws the same picture again, and ignores what
moves outside `crop`, where Windows' own list of changed areas often reports everything.
`TensorStream` and `bus.tensors()` take the option too. On an RTX 4060 laptop it took
0.01 ms for a 640×640 tensor, and against comparing on the CPU (`grab_with_changes()`)
67-83% less CPU time and about 70% less time before the model starts; in hybrid mode,
30-52% and 56-61%. **It saves work, not time.** A GPU that is asked rarely lowers its
clock: in hybrid mode, where the RTX only ran the model, the answer to a change came
after 42 ms instead of 10.5. Where the first answer has to be fast, run the model on every frame
([report](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/change-gate-2026-12-29.md)). Needs
`rapidshot-native` 0.9.0.

**Threads.** Any thread may use and release a converter or a `TensorTransfer`, one
at a time: converting with, reading or transferring from a converter that another
thread is using raises. It has one output buffer, so give threads that work side by
side a converter each. Before
`rapidshot-native` 0.8.0, only the thread that created one may use or release it:
released anywhere else, its GPU memory leaks.

Payload sizes at 640², which is what crosses a bus if anything has to:

| dtype | shape | bytes |
| --- | --- | --- |
| `uint8` (resized BGRA) | `(1, 640, 640, 4)` | 1.64 MB |
| `float16` | `(1, 3, 640, 640)` | **2.46 MB** |
| `float32` | `(1, 3, 640, 640)` | 4.92 MB |

against 8.29 MB for a 1080p frame or 16.38 MB at 2560×1600.

**Encoder input.** `pixel_format="nv12"` (8-bit) and `"p010"` (10-bit) write
BT.709 4:2:0 for a hardware video encoder, with left-sited chroma as H.264 and
HEVC expect, checked against a CPU reference and the published inverse
matrices. `output="texture"` writes NV12 into a `DXGI_FORMAT_NV12` texture on
the capture device instead of a buffer: the same bytes, by a kernel measured 5x
faster on an Intel UHD at 2560x1600 (2.9 against 7.5 ms), and
`converter.output_texture_address` hands it to native code.

### Hardware encoding

New in 2.12. `Encoder` turns captured frames into H.264 or
HEVC on the Intel or NVIDIA GPU that captured them. Only the finished packets reach the CPU:

```python
import rapidshot

camera = rapidshot.create()
with rapidshot.Encoder("hevc", bitrate=8_000_000, fps=60) as encoder:
    while encoder.packets < 600:
        frame = camera.grab_frame()
        if frame is not None:
            packet = encoder.encode(frame, release=True)
            send(packet.data, packet.keyframe, packet.timestamp)
```

- **One frame in, one packet out, at once**, H.264 and HEVC as Annex B, which FFmpeg, `ffplay` and
  WebRTC take.
- **`bitrate` is a limit, not a target**, and can be changed while running, without a
  keyframe. On Intel, an increase to about three times the rate it was opened with, or
  more, can take one, and through Windows (below) any change can. A quiet screen takes
  far less.
- **Keyframes** come every 2 seconds (`keyframe_interval=`), or only when you call
  `request_keyframe()` with `keyframe_interval=None`, for a live connection. Each one
  carries all a decoder needs to start there.
- **`release=True`** gives the frame back once it is converted, so that capture goes on
  during the encoding. Leave it out if you use the frame for something else as well.
- **`crop`, `size`, `fit`** and the colour options are those of `GpuConverter`. An HDR
  desktop is tone mapped to SDR.
- After a change of resolution or GPU, or a driver crash, it goes on with a new stream.
  A driver crash first raises `RapidShotDeviceError` once.
- **`quantiser=35` instead of a bitrate** says how coarse each picture is, from 1, the
  finest, to 51, and `encoder.quantiser` changes it for any picture without a keyframe.
  For a program that watches its own connection: send a new page coarse, so that it is
  there soon, then finer with `encode_again()` while the screen stands still. Nothing
  limits the data rate then. Needs `rapidshot-native` 0.10.0.
- **`"av1"`** is for Intel GPUs that encode it, from the Core Ultra on and on Arc. On the
  one tested it is finer than H.264 where the screen moves (at 2 Mbit/s 3 dB for scrolling
  text, 5 for video), and about as fast. A new page arrives sooner but coarser
  ([measured](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/av1-encoder-intel-only-2026-12-30.md)).
  Each packet is one temporal unit, and a quantiser goes up to 255. **On any other GPU,
  NVIDIA's included, it raises `EncoderUnavailable`** and is not left to another encoder.
  Needs `rapidshot-native` 0.10.0.
- **`finest_quantiser=60`** with a bitrate: no bytes for a finer picture than that. AV1 at
  8 Mbit/s then sent half as much for scrolling text and was 5 ms behind instead of 102.
  For H.264 and HEVC the number is a smaller one, such as 20. Intel GPUs through oneVPL
  only; elsewhere it does nothing. Needs `rapidshot-native` 0.10.0.
- **`preset="fast"`, `"balanced"` or `"quality"`** is time against picture. Default:
  `"fast"` with a bitrate, `"quality"` with a quantiser, and `"balanced"` for AV1, where 4K
  at 60 frames a second needs `"fast"`. **`buffer=0.5`** keeps a moving
  screen closer to live on a slow connection, for a coarser picture after each change
  ([measured](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/encoder-settings-intel-only-2026-12-30.md)).
  Both need `rapidshot-native` 0.10.0.
- **Leave out frames that show nothing new** with `PictureCheck`. Windows can deliver the
  same picture again and again, for example while a window that is hidden from capture
  repaints. `if check.changed(frame):` before `encode()` is exact, one pixel is a change,
  and takes 0.5 ms for an unchanged 1080p picture on an Intel GPU, where encoding it takes
  5 ms. The mouse pointer counts only with `cursor=True`. Needs `rapidshot-native` 0.10.0.
- **Without Direct3D 12**, or on a GPU where it cannot write NV12, `Encoder` converts with
  the GPU's video processor. That takes 3 ms instead of 1 at 1080p, and only an SDR picture
  and `crop`: no letterbox, tone mapping or BT.601. `encoder.chosen.refused` says when it
  is so. `RAPIDSHOT_CONVERTER=d3d11` tries it anywhere. Needs `rapidshot-native` 0.10.0.
- **`timeout=0.5`** puts a limit on the wait for one frame. One that takes longer raises
  `EncoderTimeout` and is dropped; the next becomes a keyframe. **`encoder.chosen`** says
  which encoder was opened, with which settings, and why not a better one. Both need
  `rapidshot-native` 0.10.0.

**The GPU that drives the captured display does the encoding**, without a setting:
an NVIDIA GPU through NVENC (driver 471.41 or newer), an Intel GPU from the 11th
generation Core on through oneVPL. On most hybrid laptops that is the Intel GPU.
HEVC on a PC whose driver does not offer it raises `EncoderUnavailable`; use `"h264"`
there. NVIDIA limits how many
encoders run at once on GeForce GPUs, over all programs: 12 on the one tested. Needs
`rapidshot-native` 0.9.0.

**On older Intel GPUs and AMD's** it goes on through Windows (Media Foundation), from
`rapidshot-native` 0.10.0 on. Tried only on a newer Intel PC so far, told to do without
oneVPL ([report](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/windows-encoders-intel-only-2026-12-30.md));
**no AMD GPU and no older Intel GPU has run it**:

| H.264 at 1080p, 8 Mbit/s | `chosen.engine` | A frame | |
| --- | --- | ---: | --- |
| 1. The GPU maker's | `oneVPL, low power` | 6.0 ms | |
| 2. The GPU's, through Windows | `Media Foundation` | 7.6 ms | Less fine at a high bitrate: 37 dB for scrolling text at 11 Mbit/s, where oneVPL has 48. **While it is open your whole program has a 1 ms Windows timer**, which costs some power; without it a frame takes 15 ms |
| 3. Microsoft's, on the CPU | `Media Foundation, on the CPU` | 3.9 ms | H.264 only, and about 12 ms of CPU a frame over several cores. A last resort, and not for connections below about 10 Mbit/s: full-screen motion takes 7 or more, whatever you ask for |

`RAPIDSHOT_ENCODER=windows`, `software` or `maker` allows only that kind, to try it. Before
0.10.0, and where none opens, the first `encode()` raises `EncoderUnavailable`.

Measured on one RTX 4060 laptop at 2560×1600 and 165 Hz, with every timed frame
identified in the decoded video (reports:
[NVIDIA](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/encoder-class-nvidia-2026-12-29.md),
[Intel](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/encoder-class-hybrid-2026-12-29.md)):

| Medians of 8 runs | Screen to packet | Frames a second | CPU a frame |
| --- | ---: | ---: | ---: |
| *NVIDIA-only mode, on the RTX 4060* | | | |
| **`Encoder`, HEVC** | **15.6 ms** | **163** | **0.8 ms** |
| PyAV and HEVC NVENC, from CUDA memory | 18.9 ms | 156 | 1.3 ms |
| NV12 read back, then PyAV and HEVC NVENC | 25.1 ms | 143 | 4.8 ms |
| **`Encoder`, H.264** | **15.9 ms** | **164** | **0.8 ms** |
| PyAV and H.264 NVENC, from CUDA memory | 22.8 ms | 137 | 1.4 ms |
| NV12 read back, then PyAV and H.264 NVENC | 29.6 ms | 104 | 6.3 ms |
| *Hybrid mode, on the Intel UHD* | | | |
| **`Encoder`, HEVC** | **19.1 ms** | **134** | **2.5 ms** |
| NV12 read back, then PyAV and HEVC NVENC | 26.3 ms | 70 | 6.3 ms |
| **`Encoder`, H.264** | **22.0 ms** | **96** | **3.9 ms** |
| NV12 read back, then PyAV and H.264 NVENC | 26.5 ms | 73 | 6.5 ms |

On Intel, prefer HEVC where the viewer can play it: it is faster.

**A game on the same GPU slows it down.** On the Intel UHD, HEVC went from 21.7 ms and 110
frames a second to 41.9 ms and 40 beside a load that took all it could get. On the RTX 4060
the encode call alone went from 2.9 to 4.8 ms
([report](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/busy-gpu-priority-2026-12-30.md)).

It writes no files. [`examples/record_screen.py`](https://github.com/Zaatra/Rapidshot/blob/main/examples/record_screen.py)
records an MP4 with PyAV, which only packs the finished packets.

**For any other encoder**, feed `GpuConverter`'s NV12 to FFmpeg's encoders through PyAV
(installed separately; its FFmpeg build includes GPL x264/x265, which is why RapidShot
does not depend on it). The ways to do that, and what each costs, are in
[`benchmarks/encode_latency.py`](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/encode_latency.py)
and ROADMAP § 7.3a. No AMD encoder has been run.

### Several GPU consumers of one capture

New in 2.12. A detector, a recorder and a preview can
use the same capture, each at its own pace. `camera.share()` captures on a thread
of its own and keeps the newest frames on the GPU:

```python
import threading
import rapidshot

camera = rapidshot.create()

def detect(tensors):
    for tensor in tensors:                       # until the bus is closed
        boxes = tensor.to_screen(model(tensor.to_torch()))

def stream(video):
    for packet in video:
        send(packet.data, packet.keyframe)

with camera.share() as bus:
    detector = bus.tensors((640, 640), dtype="float16", fit="letterbox", max_age_ms=50)
    video = bus.encode("hevc", bitrate=8_000_000, max_rate=60)
    threading.Thread(target=detect, args=(detector,)).start()
    threading.Thread(target=stream, args=(video,)).start()
    wait_until_done()
```

- **`bus.tensors(size, ...)`** takes the options of `GpuConverter` and `regions`,
  and gives a `GpuTensor` of the newest frame. It has a converter of its own, and
  makes it again after a change of GPU or a driver crash.
- **`bus.encode(codec, ...)`** takes the options of [`Encoder`](#hardware-encoding),
  and gives a packet of each frame. `video.request_keyframe()` lets a viewer join: on
  a still screen it encodes the last picture again. `video.bitrate` can be changed.
- **`bus.frames(...)`** gives the frames themselves, for a `GpuConverter` you
  drive. `max_in_use` is how many it may occupy at once.
- **Each reader gets the newest frame, once.** A slow one skips frames, and one
  that has stopped holds up neither the capture nor the others. Use each from one
  thread at a time, in a `for` loop or with `latest(timeout)`.
- **`max_rate`** limits a reader to so many frames a second, and never loses the
  last change before the screen goes still. **`max_age_ms`** refuses a frame that
  capture has not seen on the screen for so long.
- **Memory is limited** by `share(slots=9)`: one frame for the capture and
  `max_in_use` for each reader. They are only made when needed; one is 8.3 MB at
  1080p and 16.4 MB at 2560×1600.

While it is shared, the camera's other methods refuse, by name. It costs one copy
of the frame on the GPU, so with a single consumer `TensorStream` is faster. Video costs
next to nothing extra: on an RTX 4060 laptop at 2560×1600, HEVC took 15.7 ms from screen
to packet at 164 frames a second beside a reader of every frame, against 15.6 ms for an
`Encoder` alone. On its Intel GPU, in hybrid mode, sharing adds 1 to 3 ms (reports:
[NVIDIA](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/bus-encode-nvidia-2026-12-29.md),
[Intel](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/bus-encode-hybrid-2026-12-29.md)).
Needs `rapidshot-native` 0.8.0, and 0.9.0 for `encode()`. For consumers that want pixels on the CPU, use
[`add_reader()`](#several-consumers-of-one-capture). Complete examples:
`examples/share_one_capture.py`, and `examples/detect_read_record.py`, a detector, a
text reader and a recorder.

On a hybrid laptop, build the `TensorTransfer` of the next section from
`detector.converter` once the first tensor is there, and again whenever
`detector.rebuilds` has changed.

## Hybrid GPU laptops

On an Optimus-style laptop the display is driven by the integrated GPU, so
capture happens there, while CUDA lives on the discrete GPU. Something has to
cross, and RapidShot moves the converted tensor rather than the frame:

```text
move the frame, convert on arrival
   2560×1600 BGRA (16.38 MB) → cross-adapter transfer → resize/RGB/normalize → model

convert first, move the result
   2560×1600 capture → crop/resize/RGB/normalize/FP16 → 2.46 MB tensor
                     → cross-adapter transfer → model
```

```python
converter = rapidshot.GpuConverter(frame, (640, 640), dtype="float16")
transfer  = rapidshot.TensorTransfer(converter)
converter.process(frame)
transfer.transfer()
```

This is also the answer to `CrossAdapterRequired` from the quick start: once the
tensor is on the CUDA adapter, the consumer imports it there.

**Verified on real hybrid hardware**, Intel UHD Graphics capture and an RTX 4060
destination at 2560×1600:

- Frames arrive byte-exact on the other GPU, by both the waiting and the
  asynchronous copy, and the CUDA consumer handshake prevents a stale read:
  the 32 live cross-adapter tests all passed there on 2026-11-12.
- The converted-tensor path was verified end to end with **CUDA importing the
  transferred buffer** from the shared D3D12 heap on the discrete GPU, max
  deviation **1 RGB8 level**, the documented bilinear rounding tolerance.
- Measured on that laptop: **162.7 fps, pixels 15.4 ms old, 1.2 ms of CPU per
  frame**, against DXcam's 108.2 fps, 24.2 ms and 8.9 ms. Moving the whole
  frame across instead manages 81.2 fps; convert first.

A WARP result is not evidence for this path. `TensorTransfer` once handed the
consumer the *source* device's handle, and against a WARP destination that
still "passed": CUDA imported the capture GPU's own memory and reported a
crossing that never happened. The checks above need two real GPUs.

**When a hybrid laptop refuses capture altogether.** On a muxless laptop where
Windows runs Python on the discrete GPU, DXGI lists the screen under that GPU
and refuses every duplication with `DXGI_ERROR_UNSUPPORTED`, whichever adapter
is tried (Microsoft KB3019314).
RapidShot compares the GPU each display is wired to with the GPU DXGI lists it
under; where they differ, the error, `describe()` and `diagnose()` name both
GPUs and the interpreter to set to **Power saving** in Settings > System >
Display > Graphics. Found on a ThinkPad E580 (Intel UHD 620 + Radeon 500).

## Performance

Unless a section says otherwise, the figures here were recorded on 11-12
November 2026 by `rapidshot benchmark --full` with RapidShot 2.7.1 and a
pre-release build of `rapidshot-native` 0.4.0, whose additions none of the
measured paths use. On the RTX 4060 laptop, 2.9.0 delivered frames at the same
speed, pixel age and memory as 2.8.0, within run-to-run spread. Each machine's report
is in [`benchmarks/`](https://github.com/Zaatra/Rapidshot/tree/main/benchmarks) as Markdown and as JSON with every pass.

**How it measures.** A test source draws a frame ID into the image and records
the time of every `Present()`. Each library then turns the desktop into the
same `(1, 3, 640, 640)` FP16 tensor, on CUDA where there is an NVIDIA GPU and
in system memory or on the capture GPU where there is not, and each frame's
pixel age is read off its ID against that one clock. Every path is verified to
produce the right tensor before it is timed. *Unique frames/s* counts frames
with a new ID, so a library cannot score by handing back the same picture
twice, and it cannot exceed the screen's refresh rate: a value marked \* reached
the test source's own rate in at least one pass, so it is a floor.

### Screen to tensor

**Intel desktop**: Core Ultra 5 235, Intel graphics only, 1920×1080 at 100 Hz
([report](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/rapidshot-benchmark-machineA-2026-11-11.md)). No CUDA, so
the tensor ends in system memory, or on the capture GPU through Direct3D 12 for
`GpuConverter`.

| | unique frames/s | pixel age p50 / p95 | CPU per frame |
| --- | ---: | ---: | ---: |
| mss | 33.3 | 42.4 / 45.4 ms | 15.8 ms |
| DXcam (DXGI) | 86.5 | 37.2 / 42.5 ms | 11.9 ms |
| DXcam (WGC) | 85.8 | 37.9 / 42.9 ms | 11.7 ms |
| RapidShot `grab()` | 100.0\* | 31.1 / 32.5 ms | 9.6 ms |
| RapidShot `grab()`, WGC | 99.0\* | 30.8 / 31.8 ms | 9.6 ms |
| RapidShot `grab()` of a window, WGC | 98.7 | 30.8 / 32.0 ms | 9.4 ms |
| **RapidShot `GpuConverter`** | **100.0** | **22.4 / 22.9 ms** | **0.4 ms** |

**Lunar Lake laptop**: HP OmniBook X Flip 16, Core Ultra 5 226V, Arc 130V,
1920×1200 at 60 Hz, on charger in Best performance
([report](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/rapidshot-benchmark-lunarlake-2026-11-11.md)). No CUDA.

| | unique frames/s | pixel age p50 / p95 | CPU per frame |
| --- | ---: | ---: | ---: |
| mss | 29.9 | 58.8 / 75.3 ms | 17.6 ms |
| DXcam (DXGI) | 51.2 | 47.4 / 57.4 ms | 20.3 ms |
| DXcam (WGC) | 59.8 | 46.6 / 55.6 ms | 13.5 ms |
| RapidShot `grab()` | 59.1 | 44.3 / 45.0 ms | 10.6 ms |
| RapidShot `grab()`, WGC | 53.4 | 44.6 / 48.9 ms | 11.4 ms |
| RapidShot `grab()` of a window, WGC | 53.0 | 44.5 / 48.0 ms | 10.4 ms |
| **RapidShot `GpuConverter`** | **59.5** | **36.3 / 37.1 ms** | **1.1 ms** |

On this 60 Hz panel DXcam's WGC backend also kept up with the screen; its
pixels were still 10.3 ms older than `GpuConverter`'s, at twelve times the CPU.

**RTX 4060 laptop, Optimus**: Acer Predator PHN16-72, i9-14900HX; the Intel UHD
drives the 2560×1600 165 Hz screen and CUDA runs on the RTX
([report](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/rapidshot-benchmark-machineB-optimus-2026-11-12.md)).

| | unique frames/s | pixel age p50 / p95 | CPU per frame |
| --- | ---: | ---: | ---: |
| mss | 33.1 | 39.2 / 41.8 ms | 13.8 ms |
| DXcam (DXGI) | 108.2 | 24.2 / 27.3 ms | 8.9 ms |
| DXcam (WGC) | 107.6 | 28.8 / 32.6 ms | 8.9 ms |
| RapidShot `grab()` | 132.7 | 21.9 / 23.2 ms | 7.1 ms |
| RapidShot `grab()`, WGC | 122.1 | 24.4 / 27.8 ms | 7.5 ms |
| RapidShot `grab()` of a window, WGC | 122.0 | 24.3 / 27.8 ms | 7.2 ms |
| RapidShot `grab()`, `output_memory="gpu"` | 119.3 | 22.4 / 23.7 ms | 4.5 ms |
| RapidShot, full frame across adapters | 81.2 | 22.2 / 24.8 ms | 4.6 ms |
| **RapidShot `GpuConverter` + `TensorTransfer`** | **162.7**\* | **15.4 / 15.9 ms** | **1.2 ms** |

**RTX 4060 laptop, NVIDIA only**: the same laptop with its MUX giving the
screen to the RTX, so capture and CUDA share one GPU
([report](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/rapidshot-benchmark-machineB-nvidia-only-2026-11-12.md)).

| | unique frames/s | pixel age p50 / p95 | CPU per frame |
| --- | ---: | ---: | ---: |
| mss | 40.6 | 33.7 / 36.5 ms | 13.6 ms |
| DXcam (DXGI) | 135.1 | 22.3 / 25.9 ms | 9.2 ms |
| DXcam (WGC) | 135.3 | 22.7 / 26.0 ms | 9.2 ms |
| RapidShot `grab()` | 162.0\* | 18.4 / 21.0 ms | 8.0 ms |
| RapidShot `grab()`, WGC | 162.0 | 18.5 / 23.5 ms | 7.7 ms |
| RapidShot `grab()` of a window, WGC | 162.5 | 18.5 / 21.6 ms | 7.5 ms |
| RapidShot `grab()`, `output_memory="gpu"` | 148.7 | 22.0 / 22.9 ms | 6.6 ms |
| RapidShot direct, single adapter | 87.1 | 19.1 / 20.1 ms | 6.2 ms |
| **RapidShot `GpuConverter`** | **164.6**\* | **13.9 / 14.4 ms** | **0.9 ms** |

The *direct, single adapter* row is held back by the benchmark rather than by
capture: to read the frame ID it converts each full 2560×1600 frame back to
BGRA in CuPy.

### Memory

Working set of the capturing process with the screen in motion, and in
brackets what capture added over the same process before its first frame:

| | Intel desktop | Lunar Lake laptop | RTX laptop, Optimus | RTX laptop, NVIDIA only |
| --- | ---: | ---: | ---: | ---: |
| mss | 71.5 MB (+20.5) | 66.3 MB (+18.5) | 83.7 MB (+32.8) | 84.1 MB (+32.8) |
| DXcam | 95.1 MB (+9.9) | 94.9 MB (+9.5) | 103.9 MB (+23.8) | 105.4 MB (+25.6) |
| RapidShot `grab()` | 119.9 MB (+29.1) | 123.3 MB (+31.1) | 175.2 MB (+70.5) | 155.3 MB (+70.5) |
| **RapidShot `grab_frame()`** | **92.5 MB (+1.7)** | **92.9 MB (+0.9)** | 105.9 MB (+1.1) | **86.2 MB (+1.6)** |

The GPU path holds about what DXcam does, and capture itself adds 1-2 MB to it.
`grab()` is the one place DXcam stays lighter: it keeps converted output buffers
DXcam has no equivalent of, 20-70 MB more depending on the screen. No library's
working set grew by more than 0.09 MB/s over a run.

### When nothing changes

New in 2.9: a `grab()` that finds no new frame no longer raises and catches a
Windows error inside. CPU per such call on the RTX 4060 laptop, 5 ms timeout,
old and new code interleaved on a still screen:

| | 2.8 | 2.9 |
| --- | ---: | ---: |
| Default duplicator | 443 µs | **167 µs** |
| `RAPIDSHOT_DUPLICATOR=native`, with `rapidshot-native` 0.6.0 | 189 µs | **150 µs** |

That takes idle capture from 2.9% to 1.1% of one core. A delivered frame costs
what it did.

### Through a detector

The same pixel-age clock carried on to *usable detections*: YOLO11n on the RTX
4060 through ONNX Runtime's CUDA provider, NMS included, on the RTX laptop.
Re-recorded on RapidShot 2.9.0 (2026-11-27) with the same model, scene and CPU
mask as the 2.6 recordings. Compare the rows within a table, not the
milliseconds with the tables above or with 2.6: absolute ready latency moved
~12.6 ms for every path, mss included, so that shift is in the test source or
the latency origin, not in RapidShot.

| Optimus | unique frames/s | detections ready p50 | CPU per frame |
| --- | ---: | ---: | ---: |
| DXcam (DXGI) | 47.5 | 36.2 ms | 19.9 ms |
| RapidShot `grab()` | 52.9 | 33.8 ms | 18.6 ms |
| **RapidShot `GpuConverter` + `TensorTransfer`** | **72.5** | **28.5 ms** | **12.5 ms** |

| NVIDIA only | unique frames/s | detections ready p50 | CPU per frame |
| --- | ---: | ---: | ---: |
| DXcam (DXGI) | 37.6 | 41.2 ms | 28.0 ms |
| RapidShot `grab()` | 40.8 | 38.9 ms | 25.6 ms |
| **RapidShot `GpuConverter`** | **51.2** | **34.1 ms** | **19.0 ms** |

1.53× and 1.36× DXcam's frames through the model, detections 7-8 ms sooner,
with a third less CPU; every path found the same scene. The ratios match the
2.6 recordings (1.55× and 1.34×). A rerun of the NVIDIA-only table on the final
2.9.0 code, on 27 December 2026, gave 1.31×, 6.1 ms sooner, with 34% less CPU.
Full tables:
[`section7-inference-machineB-hybrid-2.9.0.json`](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/section7-inference-machineB-hybrid-2.9.0.json),
[`section7-inference-machineB-dgpu-2.9.0.json`](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/section7-inference-machineB-dgpu-2.9.0.json);
the 2.6 recordings they replace are
[`hybrid-2.6.1`](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/section7-inference-machineB-hybrid-2.6.1.json) and
[`dgpu-2.6.0`](https://github.com/Zaatra/Rapidshot/blob/main/benchmarks/section7-inference-machineB-dgpu-2.6.0.json).

### Only what changed

New in 2.9, measured on its own fixture rather than the five-pass benchmark
above, and scoped more narrowly than anything else in this section:
**Intel graphics, 1920×1080, 100 Hz** on an HP 324pe. A scripted desktop
presents 1,530 known states at 30 updates/s; a consumer must find a marker in
each and finish inside the 33.33 ms frame budget. Pixel age is counted from
DXGI's `LastPresentTime`; the deadline from submission. Five shuffled trials
per arm, cold starts included. Every pass/fail limit below was written down
*before* the runs that scored it.
[Full report and protocols](https://github.com/Zaatra/Rapidshot/blob/main/docs/change-detection/report.md)
— the readable half; the 61 MB of per-trial JSON behind it is not in the repo.
The live arms were **re-run after the 2.9.0 version bump** and came out equal or
better in every arm:
[reproduction](https://github.com/Zaatra/Rapidshot/blob/main/docs/change-detection/release-2.9.0-reproduction.md).
**A second machine, an RTX 4060 laptop at 2560×1600 and 165 Hz,** passed the
correctness checks and gates in both MUX modes, and confirmed that staging only
the dirty tiles matters more where the copy crosses PCIe (delivery age 11.4 →
2.3 ms against 6.3 → 5.1 ms here); comparing on the GPU still does not beat the
CPU-side comparison there:
[RTX 4060 report](https://github.com/Zaatra/Rapidshot/blob/main/docs/change-detection/rtx-4060-2.9.0.md).

**Same search on both sides.** Both libraries feed the same OpenCV search, and
DXcam is handed change bounds from an independent full-frame byte scan in the
harness — so this compares libraries, not algorithms:

| Pipeline | correct and on time | result pixel age p50/p95 | CPU, % of one core | GPU readback per result |
| --- | ---: | ---: | ---: | ---: |
| **RapidShot `grab_tiles(tight_rectangles=True)`** | **1,517/1,530** | **5.09 / 9.07 ms** | **14.09%** | **1.51 MiB** |
| DXcam 0.3.0 `grab_view()` + full byte scan | 1,514/1,530 | 7.30 / 10.28 ms | 24.81% | 7.91 MiB |

Three updates apart on the deadline, so the deadline is not the story — the
cost is. Same answers, zero wrong detections on either side, for **43% less
CPU**, pixels **2.2 ms fresher**, and **5.2× fewer bytes** pulled off the GPU
per result.

**DXcam, given every advantage.** Part of that CPU gap was the harness's 0.5 ms
retry loop, so all four waiting strategies were re-run in one 20-trial block,
again with the same search:

| Arm | correct on time | result age p50/p95 | CPU, % of one core | Mcycles/s | GPU readback |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RapidShot `grab_tiles()`** | **1,517/1,530** | **4.60 / 8.38 ms** | **13.79%** | **467.48** | **1.51 MiB** |
| DXcam one-shot, 0.5 ms retry | 1,517/1,530 | 7.05 / 9.21 ms | 24.66% | 838.06 | 7.91 MiB |
| DXcam one-shot, 2 ms retry | 1,511/1,530 | 7.86 / 10.57 ms | 20.83% | 691.00 | 7.91 MiB |
| DXcam streaming, 100 fps target | 1,177/1,530 | 15.41 / 18.13 ms | 22.21% | 820.23 | 7.91 MiB |

A 2 ms retry cut DXcam's empty calls from 38,660 to 16,584 and its CPU by 3.83
points — so some of the original gap really was the loop. **Against DXcam's
best wait setting the gap is still about 7 points, roughly a third less CPU**,
with pixels 3.3 ms fresher. (7.04 points in the run tabled here, 6.89 in the
2.9.0 re-run below — the point is the third, not the decimal.) Logical CPU pixel writes per result: **0.72 MiB** for
RapidShot's tiled path against **15.82 MiB** for streamed DXcam with owned
frames. Streaming changes pacing, ownership and frame selection all at once, so
read that row as a configuration, not as a verdict on streaming.

**And the pipeline most projects actually write.** Stock DXcam `grab_view()`
into a stock full-frame OpenCV search, on the same fixture:

| Pipeline | correct and on time | completed | search p50 | pixel age at result p50/p95 | CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RapidShot tiles + rectangle-limited search** | **1,517/1,530** | 1,525 | **1.99 ms** | **5.09 / 9.07 ms** | **14.09%** |
| Stock DXcam + full-frame OpenCV search | **0/1,530** | 696 | 68.89 ms | 89.75 / 111.94 ms | 96.65% |

Both had zero wrong detections. **That gap is the search, not the capture**, and
these two rows come from separate campaigns. It is stated here because it is the
reason the feature exists: no library can make a 68.89 ms full-frame search fit
in a 33.33 ms budget — it can only tell you precisely enough what moved that
you stop running one.

**What the rectangles buy the consumer.** On six timed sparse pairs, tight
rectangles covered **15.9-43.4× fewer pixels** than the frame and cut
detector-plus-search time by **95.4-96.4%**, with matched detections. Offline at
4K: **10.7-11.2 ms against 277-281 ms**, and 37-39M CPU cycles per frame
against 942-951M, again with identical detections.

**And skipping work entirely.** The point of a verified change map is that you
can not run the next stage at all. With a real detector — YOLOX-S through
OpenCV's DNN module on the CPU — running it only when the change map reported a
change agreed with running it on **every** frame on **20 of 20 frames**,
including all 13 positive detections. Gating cost nothing on that fixture.

Replayed over three *recorded* desktop traces, the detector time it saves comes
out equal to the share of frames that are byte-identical, to within a twentieth
of a percent:

| Recorded trace | Frames byte-identical | Detector time saved |
| --- | ---: | ---: |
| Spreadsheet | 69.0% | **69.13%** |
| Browser | 33.6% | **33.62%** |
| Game | 13.3% | **13.28%** |

Detections matched always-infer on every frame of all three. Read that table
both ways: **the saving is a property of how still your screen is, not of
RapidShot.** A caller willing to pay a full-frame compare on every frame lands
within 0.7 points of the same number. What RapidShot changes is what the
decision costs — **0.001 ms against 2.0–2.6 ms** of full-frame compare, live,
with 608 of its verdicts checked against an independent compare and none
disagreeing. On a busy screen there is little to skip and little to gain.

**What that is worth to a whole pipeline.** With duplicate frames deliberately
presented — 401 frames delivered, 300 of them byte-identical — every arm went
from **401 detector calls to 101, 74.8% eliminated, with none of the 100 screen
states missed.** CPU seconds for the consumer process over the same 20 s
workload, three rounds, median:

| Consumer policy | Cheap consumer (15 ms) | Real model (YOLOX-S, 75 ms) |
| --- | ---: | ---: |
| Infer on every delivered frame | 7.28 s | 67.47 s |
| Skip after a full-frame compare | 3.70 s | 28.70 s |
| **Skip on RapidShot's change metadata** | **2.67 s** | **28.22 s** |
| Full-frame compare on a native DXGI binding with no metadata | 2.91 s | 29.81 s |

**Gating is the win: it cuts consumer CPU 64% with a cheap consumer and 58%
with a real detector**, eliminating 60% of inference calls without missing one
of 100 screen states.

**Which gating mechanism you use is almost irrelevant once the detector is
real.** RapidShot's metadata beats a full-frame compare by 28% at a 15 ms
consumer but only **1.7% at a 75 ms model**, and beats the metadata-free native
DXGI binding by 12% and **5.3%** respectively. A 2 ms compare is a quarter of a
15 ms detector and under 3% of a 75 ms one. The sub-millisecond decision
figures above are the decision in isolation and **do not carry over to a
pipeline with a real model.** The dirty-rectangle hint is also Windows', not
RapidShot's; what RapidShot adds is verifying it byte for byte inside capture.

Against the *other libraries* at 75 ms the gap is wider than any of that:
**28.22 s against DXcam's 39.25 s and MSS's 33.88 s**, with detections 77.9 ms
old at the median against DXcam's 85.1 ms. And past roughly 200 ms per
inference every library saturates, misses 7–14 states of 100, and gating stops
helping at all.
[The full inference measurements, including what they failed to establish](https://github.com/Zaatra/Rapidshot/blob/main/docs/change-detection/inference-2.9.0.md).

**RapidShot against itself.** With the same rectangle-limited search on both
exact paths, staging only candidate tiles beat reading the full frame:

| RapidShot path | correct and on time | result age p50 | GPU readback per result |
| --- | ---: | ---: | ---: |
| `grab_tiles()` | **1,517/1,530** | **5.09 ms** | **1.51 MiB** |
| `grab_with_changes()` | 1,504/1,530 | 6.33 ms | 7.91 MiB |

**Where it stops paying.** Measured on identical pixels against a full search,
using whole-tile regions rather than tight bounds:

| Change layout | still saving at | first loss at | saving at 8.1% of tiles changed |
| --- | ---: | ---: | ---: |
| Clustered | 75.6% of tiles changed | 90.4% | **81.6%** |
| Scattered | 30.4% of tiles changed | 40.0% | **57.7%** |

So this is a feature for **sparse and local** change. Dense *scattered* change
can cost you: −18.3% at the first losing point. **There is deliberately no
scrolling claim.** Chrome's scroll frames change about 59% of tiles, scattered,
which is past that crossover, and Desktop Duplication reported no usable move
rectangles in 690 trace frames.

**What it costs to run**, against matched plain RapidShot capture with the same
lease policy:

| Cost | Measured | Pre-set limit |
| --- | ---: | ---: |
| Steady private commit | one history frame, **7.91 MiB** at 1080p | ≤ 12 MiB |
| At 4K | **31.64 MiB** of history | no 4K gate was set |
| History writes per sparse result | **~0.7 MiB** (7.91 MiB when the whole frame changed) | — |
| Idle CPU, `grab_with_changes()` | **+1.15%** of process cycles/s, 95% CI −0.82% to +2.84%, 38 pairs | ≤ +5% |
| Idle CPU, `grab_tiles()` | **−1.40%**, 95% CI −3.03% to +1.13%, 39 pairs | ≤ +5% |
| GPU memory | unchanged | — |

The idle result has a mechanism behind it, not only statistics: across **3,818
confirmed `AcquireNextFrame` timeouts** an instrumented probe counted **zero GPU
copies, zero surface maps, zero processor calls and zero history writes** on
both exact paths. With nothing on screen, the exact path does nothing.

**Reliability.** One process ran the public API for 3,600 seconds: **29,985
change maps**, each checked against an independent comparison of consecutive
delivered frames, **1,033 retained-lease checks**, **zero missed tiles in 187
full audits**, two capture-resource generations rebuilt and zero restarts.
Private commit ended 2.92 MiB above the first post-warm-up block and below the
previous four, with a +8.48 MiB/hour median block-pair slope that this trace
does not attribute to a source — [disclosed rather than explained](#known-limitations).

### Run it on your machine

```bash
pip install "rapidshot[benchmark]"
rapidshot benchmark
```

The same harness as the tables above: every installed library and every
RapidShot path this hardware supports, verified first, then timed by pixel age.
About five minutes; a test pattern fills the screen. With an NVIDIA GPU, add
`cupy-cuda12x` or `cupy-cuda13x` so the tensor is finished on CUDA as above.
`--full` adds CPU per tensor and memory (about ten minutes), and `--check` shows
what would run without running it. It writes a Markdown report and a JSON file
with no hostname, username or device IDs in them; please post both in the
[Benchmark results discussion](https://github.com/Zaatra/Rapidshot/discussions/categories/show-and-tell),
or [open a benchmark issue](https://github.com/Zaatra/Rapidshot/issues/new?template=benchmark.md)
if something failed. An AMD result would be especially welcome; see
[Help wanted](#help-wanted-amd-gpus-hdr-displays-and-unusual-setups).

### What this does not show

- **Three PCs, each at one resolution, one refresh rate and one driver.** The
  columns are different screens, so compare libraries within a machine; across
  machines, compare the gaps. No AMD GPU has captured in these tables.
- **Background load.** On the Intel desktop other programs used more than 15%
  of the CPU in 10 of 35 timed cases; the other machines had none.
- **The detector tables use the older test source**, which let up to three
  frames queue behind `Present()`, adding a 0-3 frame offset to every path at
  once. The ranking and the within-table comparisons hold; the absolute
  milliseconds do not. The tables above use the newer source, which queues one.
- **The change-detection comparisons with DXcam are one machine, one panel, one
  rate.** Intel
  graphics at 1080p and 100 Hz, and a synthetic fixture rather than a real
  application. At the same 60 updates/s a 60 Hz panel delivered 93 of 96
  offered states and got 88 of them right, against 96/96 on the 100 Hz panel —
  more captured frames mix two desktop updates at the lower refresh rate.
  An RTX 4060 laptop at 2560×1600 has since run the feature
  ([report](https://github.com/Zaatra/Rapidshot/blob/main/docs/change-detection/rtx-4060-2.9.0.md));
  AMD and native 4K have not.
- **`grab()` is not the cheapest way to look at a few pixels**;
  [`grab_view()`](#capturing-to-numpy) is. `grab()` copies the
  whole frame into a buffer you own. `windows-capture` 2.0.1 hands out a view of
  the staging texture instead, which cost about 500 µs a frame against 1,770 µs
  on the RTX 4060 laptop, and the same 1,770 µs once the whole frame was read.
  `grab_view()` has not been timed against it on that laptop yet.
- **Older capture-only comparisons** (RapidShot 2.1-2.4, a call-rate loop
  rather than pixel age) are kept as history in
  [`docs/BENCHMARKS.md`](https://github.com/Zaatra/Rapidshot/blob/main/docs/BENCHMARKS.md), with their methodology.

## Correctness guarantees

These are the disciplines the code actually enforces:

- **An independent reference comes before any performance claim.** Conversion
  kernels are checked byte-for-byte against NumPy; the GPU converter against a
  D3D11 staging readback of the same texture (`tests/test_gpu_converter.py`);
  NV12/P010 against a CPU reference *and* the published inverse matrices, so
  the kernel and its reference cannot share a wrong constant.
- **Frame lifetime is enforced, not documented.** Reading a released frame or a
  released buffer raises rather than returning stale pixels. Generation
  tracking invalidates frames from a duplicator that has been rebuilt.
- **GPU reads are ordered on the GPU.** `AcquireNextFrame` returns when the
  copy is *submitted*, not complete. Every D3D12 path that reads the capture
  surface waits on a shared fence; without it, measured stale-frame rates ran
  from 7/150 to 65/150.
- **Producer and consumer both have a barrier.** `GpuTensor.sync()` blocks
  until CUDA work on the buffer is done, and `set_consumer_fence()` stops the
  producer overwriting a buffer a consumer is still reading.
- **A change map is checked, not inferred.** The exact paths compare candidate
  tiles byte for byte against a private history rather than trusting the
  compositor's dirty rectangles, fall back to a full comparison whenever the
  metadata is uncertain, and will audit themselves on a schedule
  (`audit_every=N`) so a driver that under-reports shows up as a counter rather
  than as silently missing pixels. The audit caught a deliberately injected
  omission, and found zero real ones in 187 audits over an hour.
- **WARP is not a GPU.** A software adapter proves an API works and nothing
  about what it costs, and every table and message that uses one says so.

## Tested hardware

Nothing in RapidShot branches on GPU vendor. This is what has actually been
run, which is a different claim:

**Verified**

| Configuration | Notes |
| --- | --- |
| Intel desktop iGPU (Core Ultra 5 235) | Full suite and five-pass benchmark, 2026-11-11 |
| Intel Lunar Lake laptop (Arc 130V) | Full suite, rotation at 0/90/180/270°, five-pass benchmark, 2026-11-11 |
| NVIDIA dGPU driving the display (MUX, RTX 4060) | Capture and CUDA on one GPU; full suite and benchmark, 2026-11-12 |
| Hybrid Intel UHD → RTX 4060 (Optimus) | Capture on Intel, CUDA on the RTX; full suite, 32 live cross-adapter tests, benchmark, 2026-11-12 |
| Cross-adapter **tensor** transfer + CUDA import | `TensorTransfer` on real Optimus, CUDA reading the transferred buffer |
| Hybrid, capture to YOLO11n detections | All six hybrid paths verified, then timed |
| HP 324pe, Intel iGPU, 1080p 100 Hz | The exact-change feature: 2,192 cost-matrix windows, a one-hour public-API soak, the frozen release gates |
| Python 3.9 – 3.15 | CI matrix |

**Partly verified, or not at all**

| Configuration | Status |
| --- | --- |
| AMD Radeon hybrid (ThinkPad E580, Intel UHD 620 + Radeon 500) | Found the refused-capture case above. Capture there runs on the Intel GPU: no screen is wired to the Radeon |
| AMD GPU capturing | **Not run.** The BGRA swizzle rule is confirmed on Intel and NVIDIA and follows from the DXGI format, but it is the one rule a silent mismatch would corrupt rather than crash |
| HDR panel with full Windows HDR support | **One machine**: Lunar Lake (Arc 130V) on a Samsung TU7100 4K TV over HDMI 2.0, FP16 scRGB, 2026-11-12; see below. Not yet on NVIDIA or AMD, or on a 10-bit HDR surface |
| Exact changed tiles on a non-Intel GPU | **One machine**: the RTX 4060 laptop at 2560×1600 and 165 Hz, both MUX modes, 2026-11-27. Correctness, soak, rotation and the frozen gates pass (idle CPU for tiled and tight is inconclusive in hybrid mode; the tight-ROI memory margin is thin). Staging only the dirty tiles cut delivery age from 11.4 to 2.3 ms across PCIe, confirming the prediction. Not run: AMD. [Report](https://github.com/Zaatra/Rapidshot/blob/main/docs/change-detection/rtx-4060-2.9.0.md) |
| Exact changed tiles at native 4K | **Offline replay only.** The 4K search figures are a replay from captured pixels, not a live 4K capture, and the history grows to 31.64 MiB there |
| Capture through a real sleep, lock or monitor unplug | **Not run by hand.** Tests simulate them, and 457 rebuilds on a real desktop each recovered. A report from any PC is welcome |
| Headless / virtual display (IDD) | Diagnostics exist; capture on one has not been run |
| Hardware encoding of RapidShot's NV12 | **Mostly one machine**: the RTX 4060 laptop, hybrid. NVENC and Intel Quick Sync through FFmpeg, and Intel Quick Sync through Media Foundation, each stream decoded and checked. `rapidshot.Encoder` on its Intel UHD (hybrid) and its RTX 4060 (NVIDIA-only), and in H.264 on an Intel-only desktop (Core Ultra 5 235), whose driver offers no HEVC. NVIDIA's Media Foundation encoder refused to start in hybrid mode. The encoders Windows offers, for GPUs without oneVPL or NVENC, ran only on that desktop, in H.264. Not run: AMD, Intel GPUs before the 11th generation, HEVC on an Intel-only machine, and HDR |

### Help wanted: AMD GPUs, HDR displays and unusual setups

Every number in this README comes from Intel and NVIDIA hardware belonging to
one developer. Two gaps can only be closed by people with other machines:

- **AMD GPUs. No AMD GPU has captured with RapidShot yet.** Nothing in the
  code branches on vendor, but the BGRA swizzle rule is the one place where a
  mismatch would quietly produce wrong colours instead of an error. The
  benchmark checks every path against an independent reference before timing
  it, so a wrong colour shows up as a failed check: exactly what is worth
  knowing.
- **HDR displays. HDR has been checked on one panel** (Intel Lunar Lake on a
  Samsung TV; see [Known limitations](#known-limitations)). A report from an
  NVIDIA or AMD GPU, a desktop that duplicates as 10-bit, another SDR white
  level, or Windows.Graphics.Capture with HDR on would each be a first.

The same goes for anything else unusual: an older Windows 10 build, a desktop
with two GPUs, a virtual display, a very high refresh rate. With the setup you
want to report, run:

```bash
pip install "rapidshot[benchmark]"
rapidshot benchmark
python -c "import rapidshot; print(rapidshot.diagnose())"
```

and post the benchmark's Markdown report and JSON, plus the `diagnose()`
output, in the
[Benchmark results discussion](https://github.com/Zaatra/Rapidshot/discussions/categories/show-and-tell).
For HDR, say whether Windows HDR was on and whether the capture looked like
the screen. If a path fails or a colour check does not pass,
[open a benchmark issue](https://github.com/Zaatra/Rapidshot/issues/new?template=benchmark.md)
instead, so it can be tracked as a bug.

## Known limitations

**Exact changed tiles: what the contract does and does not promise.** The
feature is opt-in and still marked provisional — its evidence comes from one
Intel integrated GPU and one RTX 4060 laptop, and AMD capture is untested, so
the API may still change before it is considered settled.

- **A captured frame can mix two desktop updates**, and the change map reports
  that faithfully. Desktop Duplication hands over whatever the compositor had
  at the moment of the copy; at high update rates part of the image can belong
  to the previous present. This is not a detector error, it happened with DXcam
  too, and a full-frame search agreed with every case. **It is more common on a
  60 Hz panel**: 88 of 96 states correct at 60 Hz against 96 of 96 at 100 Hz
  with the same 60 updates/s offered. If your consumer cannot tolerate a
  half-drawn screen, it must settle frames itself; a two-acquisition
  confirmation rule was measured and delivered 0 of 128 states at 100/s, which
  is why none ships.
- **CPU BGRA8, SDR.** A GPU output, another colour mode or an HDR surface raises
  `ValueError`. So do the two one-shot methods while a stream runs. The two methods and a `start(tiles=True)` stream each
  keep their own history.
- **It costs a frame of memory** — 7.91 MiB of private history at 1080p,
  31.64 MiB at 4K — and `tight_rectangles=True` spends extra CPU finding which
  pixels differ inside a tile. In a capture-only run with no search afterwards
  that was 0.93 against 0.79 ms a frame for small changes and 4.42 against
  1.93 ms when the whole screen changed (RTX 4060 laptop, 2560×1600), so leave
  it off unless a later stage uses the rectangles. After most of the screen has
  changed, `grab_tiles()` can hold one more frame until the screen calms down.
- **A partly busy screen costs more than `grab()`**: about twice as much CPU
  when half to two thirds of the tiles change.
  `grab_with_changes()` does not have the whole-frame mode; it reads and
  compares the full frame.
- **Dense scattered change is slower than a full search**, by up to 18% at the
  crossover; see [Only what changed](#only-what-changed). There is no scrolling
  claim: DXGI reported no usable move rectangles in 690 trace frames.
- **Private commit drifted +8.48 MiB/hour** across the one-hour soak's
  five-minute blocks, ending 2.92 MiB above the first block and below the
  previous four, with the histories themselves fixed at 7.91 MiB each. The slope
  is not monotonic and the trace does not identify a source, so it is reported
  rather than explained. No leak was demonstrated; neither was its absence.
- **The audit samples the stream.** `audit_every=N` can miss a change that
  appears and reverts between samples, and pool exhaustion raises
  `PoolExhaustedError` rather than silently reusing a buffer.

**HDR desktops: converted to SDR, not captured as HDR.** With Windows HDR on,
the desktop is duplicated as linear light (scRGB, 1.0 = 80 nits) in a 10-bit or
FP16 surface rather than 8-bit sRGB:

- **`grab()` and `start()` return sRGB**, converted the way OBS and RustDesk
  convert HDR display capture: divide by the display's SDR white level, clip,
  apply the sRGB curve. SDR content comes back as the bytes it was drawn with;
  anything brighter than SDR white clips to white. That is SDR normalisation,
  not tone mapping.
- **`grab_frame()` says what it holds**: `frame.hdr`, `frame.sdr_white_nits`,
  `frame.pixel_format` and `frame.color_space`, which is `"scrgb"` for linear
  light. **`GpuConverter` converts it to sRGB by default** (`tone_map="auto"`),
  inside the same dispatch: identical to `grab()` for everything up to SDR
  white, and above it the pixel is scaled by its brightest channel rather than
  clipped channel by channel, so a highlight keeps its hue. `tone_map="clip"`
  is exactly what `grab()` returns; `tone_map="none"` refuses an HDR frame
  rather than put linear light into a tensor shaped for sRGB; and
  `allow_linear=True` passes scRGB through for float output. NV12 converts an
  HDR frame only when given a tone map (rapidshot-native 0.4.0); P010 refuses
  linear light.
- **Checked on one HDR panel**: an Intel Core Ultra 5 226V (Arc 130V) driving
  a Samsung TU7100 4K TV, HDR on, SDR white 240 nits, the desktop duplicated
  as FP16 scRGB. On the desktop and over 45 s of HDR video with highlights to
  3,460 nits and up to 42% of a frame above SDR white, `clip` matched `grab()`
  on every pixel and `auto` matched the test suite's reference to within one
  code (at least 99.9999% exact). A bright blue that `clip` turns cyan stays
  blue under `auto`. Colours outside sRGB's gamut are clamped per channel by
  both, as `grab()` does; there is no gamut mapping. That run was Desktop
  Duplication at one SDR white level, through `grab_frame()`. Not yet run:
  Windows.Graphics.Capture, NV12's tone map, `start()` across an HDR toggle,
  other SDR white levels, NVIDIA or AMD, or a desktop that duplicates as
  10-bit `R10G10B10A2`.
- **Samsung TVs need "Input Signal Plus"** (Settings > General > External
  Device Manager) on the HDMI port in use. Without it the TV offers HDMI 1.4
  bandwidth -- 4K at 30 Hz, no HDR -- and Windows reports the display as not
  supporting HDR.
- **On platforms without full Windows HDR support the capture is clipped at
  80 nits** before RapidShot sees it, and a warning says so. On an Intel Core
  i5-10500 (Comet Lake, UHD 630) driving a 4K HDR TV, everything brighter than
  80 nits, including ordinary SDR white at the usual 200-240 nit setting, came
  back flat. [Microsoft lists Comet Lake](https://learn.microsoft.com/en-us/windows/win32/direct3darticles/high-dynamic-range#graphics-processor-gpu)
  as not providing full HDR functionality. Turn HDR off (Win+Alt+B) there for
  exact colours.

**Task Manager overstates GPU memory for programs that create many
converters.** Each `GpuConverter` opens the captured surface once, and Windows
charges the process the surface's full size for every such opening without
taking it back when the converter is closed: 15.6 MiB per converter at
2560x1600, in Task Manager's per-process GPU memory and the
`\GPU Process Memory(*)` counters. The memory itself is released: adapter-wide
GPU memory, available RAM and commit stay flat. A program that keeps one
converter per camera never sees it. To measure a process's GPU memory, use
`rapidshot.util.gpu_memory.process_gpu_memory_mb()`, which reads DXGI's
`IDXGIAdapter3::QueryVideoMemoryInfo`.

**No GPU, as in a virtual machine: use `grab()`.** Without a GPU -- a VM
without GPU passthrough or partitioning, a server, a CI runner -- Windows
renders with WARP, a software GPU that emulates GPU work on CPU threads.
Capture still works, but RapidShot's GPU paths then run on the CPU, emulated,
across most cores. Measured with the same conversions on a laptop's Intel UHD
and on WARP: a 640x640 FP16 tensor from a 2560x1600 frame took 9.6 ms of CPU
against about none, and a 2560x1600 NV12 frame **322 ms of CPU** against 0.8
ms. `grab()` converts on one core instead (about 0.2 ms for 1080p RGB), so
there it is far cheaper. `GpuConverter` raises `rapidshot.SoftwareGpuWarning`
on a software adapter (`converter.on_software_gpu` says so too),
`rapidshot.plan(consumer=...)` recommends the CPU path, and `diagnose()` notes
a display driven by a software GPU. A VM with a real GPU passed through or
partitioned behaves like any other PC.

**Windows.Graphics.Capture has limits of its own.** Its frames carry no dirty
or move rectangles and no cursor shape, so those are `None` rather than
guessed. It costs one GPU copy per frame, 0.75 ms at 2560x1600 on an Intel
UHD, because reading WGC's own surface is only safe while the frame is held,
and holding it delivers older frames. With `cursor=True` Windows draws the
pointer, and leaves out the part of a pointer that inverts what is under it.
Settings this Windows build does not support, such
as `MinUpdateInterval` before Windows 11 24H2 (which leaves WGC at 55 fps on a
165 Hz display), are a logged warning naming what you get instead.

**The mouse pointer can be in the picture without `cursor=True`.** While any program
captures a display through Windows.Graphics.Capture with the pointer, Windows draws the
pointer into what Desktop Duplication delivers for that display too, and reports it as
hidden. RapidShot then does not draw it a second time. Seen on Windows 11 build 26300.

## Diagnostics and troubleshooting

```python
import rapidshot
print(rapidshot.diagnose())                 # adapters, outputs, extension, deps
print(rapidshot.diagnose(probe_gpu=True))   # also probe D3D12 sharing
```

From a shell, `rapidshot diagnose` prints the same report.

Every error RapidShot raises is a `rapidshot.RapidshotError`. What to do about it is in
the four groups below that, which you can catch too:

| Group | What to do | For example |
| --- | --- | --- |
| `TryAgainError` | The same call can work later. | Too many images held, the PC is locked, the GPU was reset |
| `SourceGoneError` | Make a new camera or stream. | The window was closed, capture has failed for good |
| `UnavailableError` | Use another way: this PC cannot do it. | No such encoder, no display, `rapidshot-native` too old |
| `MisuseError` | Change the program. | A released camera, settings that do not go together |

```python
import rapidshot

try:
    camera = rapidshot.create(source=rapidshot.Window.find("Notepad"))
except rapidshot.TryAgainError as error:        # no such window yet, for example
    print("later:", error)
except rapidshot.RapidshotError as error:       # everything else
    print(error)
```

A wrong argument is still a `ValueError` or `TypeError` (from `create()` a
`ConfigurationError`, which is a `MisuseError`), a file that cannot be used an
`OSError`, and a missing package such as CuPy an `ImportError`. A failure nobody can say
more about, such as one in a driver, is in no group.

**When capture is over for good**, `grab()` and every other call for an image return
`None`, the same as when nothing has changed, and `shot()` returns `False`. The first one
gives a `FutureWarning`. Ask for an error instead, which RapidShot 3.0 always raises:

```python
import rapidshot

camera = rapidshot.create(raise_on_failure=True)
try:
    while True:
        frame = camera.grab()               # None now only means: nothing new
        if frame is None:
            continue
        with frame:
            ...
        break
except rapidshot.SourceGoneError as error:  # the window was closed, a recording is over,
    print(error)                            # or five attempts to recover have failed
finally:
    camera.release()
```

A stream hands out the images it still has first. Using a released camera raises a
`MisuseError` in the same way. What passes by itself, such as a locked PC, stays `None`:
`camera.suspended_reason` tells.

| Symptom | Cause |
| --- | --- |
| `grab()` returns `None` | Nothing changed on screen. This is normal, not an error. `grab(now=True)` gives the picture all the same. |
| `grab()` returns `None` for ever, after a `FutureWarning` | Capture is over, or the camera was released; the warning says why. Use `create(raise_on_failure=True)`. |
| `None` forever in `BGRA` | Pool exhausted: release your frames, or raise `pool_size_frames`. |
| "spans more than one display" | One camera captures one display. Use `rapidshot.MonitorGroup(region)`. |
| `last_capture_error` says a recording "has ended" | All its images were played. `create()` another camera to play it again. |
| `PoolExhaustedError` from `grab_view()` | That many views, or arrays cut out of them, are still in use: release them and `copy()` what you keep, or raise `pool_size_frames`. |
| `PoolExhaustedError` from `grab_tiles()` | Tiled snapshot slots are all leased: release a `TiledFrame`, or raise `pool_size_frames`. |
| `BufferReleasedError` | A lease was read after `release()`. Copy with `pixels.copy()` or `materialize(rect)` before releasing. |
| `ValueError` from `grab_with_changes()` / `grab_tiles()` | They are CPU, BGRA8, SDR, one-shot only, and refuse an active `start()` stream. For a stream use `start(tiles=True)`. |
| The same tiles come back from `get_latest_tiles()` | The frame was released but not finished. Use `with`, or call `frame.finish()`. |
| `wait_for_change()` never returns | Nothing changed in the region, and no `timeout` was given. Or `start(policy="block")` holds capture back because `get_latest_tiles()` is not called. |
| `AttributeError` on `GpuConverter` | Native extension older than 0.2.0. Upgrade it. |
| `CrossAdapterRequired` | Capture is on the iGPU and CUDA is on the dGPU: the hybrid case. |
| `DXGI_ERROR_UNSUPPORTED` on every adapter of a laptop | Python is running on the discrete GPU of a muxless laptop; the error names the setting. See [Hybrid GPU laptops](#hybrid-gpu-laptops). |
| `RapidShotProtectedContentError` | HDCP/DRM content; the OS blanks the region. |
| Capture stops after a resolution change | Handled automatically; see `on_output_change`. |
| No frames while the display is asleep, locked or unplugged | Capture is suspended and resumes by itself. `camera.suspended_reason` says why. |
| Nothing captures at all | No desktop session (a CI runner, a service, an RDP session with no console). |
| `SoftwareGpuWarning`, or `GpuConverter` slow and every core busy | No GPU (a VM without passthrough, a server): the GPU path is emulated on the CPU. Use `grab()`, with `to_nchw()` for a tensor. See [Known limitations](#known-limitations). |
| A Media Foundation encoder (FFmpeg's `h264_mf`) fails to open after `import rapidshot` | `comtypes` makes the importing thread a single-threaded COM apartment, which Media Foundation refuses ("COM must not be in STA mode"). Set `sys.coinit_flags = 0` before the first import, or run the encoder on a thread of its own. |

## Advanced: native interop

For consumers that bind GPU resources directly, such as DirectML, ONNX Runtime
or a custom CUDA kernel, the underlying handles are reachable:

- [`rapidshot-ort`](ort/README.md), a package of its own, runs an ONNX model on a
  converter's tensor through DirectML, on an Intel, AMD or NVIDIA GPU, without a copy
  through the CPU.
- `converter.output_resource_address`: the `ID3D12Resource` address, the
  vendor-neutral route for DirectML and ONNX Runtime. It is on the converter,
  not the tensor, and covers the whole buffer including every batch slot;
  `converter.output_byte_size` is its size.
- `native.CrossAdapterTransfer`: move a whole *frame* across adapters, with
  `transfer_async()`, `shared_fence_handle`, `set_consumer_fence()` and
  `wait_for_consumer()`.
- `native.probe_d3d12_sharing()`, `probe_shareable_buffers()`,
  `texture_sharing_info()`: capability probes.
- `GpuPreprocessor12`: the 2.3-era NCHW float32 preprocessor. Gone in 3.0.

`examples/gpu_tensor_to_cupy.py` and `examples/verify_cross_adapter.py` are the
worked, commented versions. You should not need any of this to use
`GpuConverter`.

## Preparing for 3.0

3.0 removes the older of two ways to say the same thing. Since 2.13 each old form gives a
warning that names its replacement, at the line of your program that uses it. Python hides
some of these in imported modules; `python -W default your_program.py` shows them all.

| Until 2.x | Write this, in 2.13 and 3.0 |
| --- | --- |
| `create(device_idx=0, output_idx=1)`, `create(0, 1)` | `create(source=Monitor(1))`; the warning gives the number |
| `create(nvidia_gpu=True)` | `create(output_memory="gpu")`, which raises an error where it cannot be had |
| `create(prefer_integrated=True)` | Leave it out: every graphics adapter is tried |
| `native.GpuPreprocessor`, `native.GpuPreprocessor12` | `GpuConverter`, with `sampling="nearest"` for the same pixels |

Four things stay but behave differently, so check whether you depend on them:

| In 2.x | In 3.0 |
| --- | --- |
| A grab returns `None` once the window is gone, or the camera released or failed for good | It raises. `create(raise_on_failure=True)` does so now |
| `grab_tiles()` and `grab_with_changes()` of a camera each compare with their own last image | They share one. `camera.track_changes()` gives you separate ones |
| RapidShot makes your whole program DPI aware | It leaves your program alone. `set_process_dpi_aware()` decides it now; the warning comes only where a display is scaled |
| `create()` takes the primary display only if it is on the first graphics adapter | It takes the primary one |

The `dxcam_compat` module keeps its `device_idx` and `output_idx`, as DXcam has them.

## What's new

- **2.12** (with rapidshot-native 0.9.0): **capture once, on the GPU.**
  `camera.share()` gives any number of consumers the newest frame on the GPU, and a slow
  one holds up nobody. `rapidshot.Encoder` and `bus.encode()` make H.264 or HEVC on the
  Intel or NVIDIA GPU that captured the frame, with no copy to the CPU.
  `GpuConverter(detect_changes=True)` says whether a tensor differs from the last, so a
  model can skip it.
- **2.11** (with rapidshot-native 0.8.0): **model-ready tensors.**
  `GpuConverter(fit="letterbox")` keeps the shape and pads as Ultralytics does, and
  `tensor.to_screen(boxes)` puts a model's boxes back on the desktop.
  `normalize="imagenet"`, `"clip"` or your own `mean=` and `std=` are applied in the
  same dispatch. Tensors from rotated displays are upright, any thread may use and
  release a converter, and every `grab()` frame has a `release()`.
  [`rapidshot-ort`](ort/README.md), a package of its own, runs ONNX models on the
  tensor through DirectML. **Fixed:** a converter read with `to_cupy()` or
  `to_torch()` never gave its CUDA memory back, in every release since 2.6.0.
- **2.10** (with rapidshot-native 0.7.0): **screen changes as a stream.**
  `start(tiles=True)` streams exact changed tiles, and `camera.add_reader()`
  gives each consumer its own region, rate and change map from one capture.
  `camera.wait_for_change()` replaces `sleep()` in a script,
  `camera.on_change(callback)` calls you, and `async for frame in reader` does it
  in `asyncio`. Exact changes work for single windows. Streams now outlast a
  sleeping display, a locked PC or an unplugged monitor instead of ending;
  every image has a `frame_id`; `camera.memory_stats()` says what is kept, and
  `max_memory_mb` limits it. GPU textures are released at once: programs that
  make and release cameras no longer hold up to 119 MB until Python's garbage
  collector runs.
- **2.9**: **exact changed tiles**, opt-in and provisional.
  `grab_with_changes()` returns a frame plus a byte-verified map of which
  128×128 tiles changed; `grab_tiles()` stages only the candidate tiles off the
  GPU — 1.51 MiB instead of 7.91 on a sparse 1080p frame — and hands them over
  as views or as an owned crop. Both take `tight_rectangles=True` for the
  bounding box of the real byte changes inside each tile, and `audit_every=N`
  to verify the compositor's hints on a schedule. With the same search on both
  sides, this finished 1,517 of 1,530 scripted updates inside a 33.33 ms budget
  against DXcam's 1,514, on 43% less CPU with pixels 2.2 ms fresher (Intel
  graphics, 1080p, 100 Hz). `grab_tiles()` switches to one whole-frame copy by
  itself when most of the screen changes.
  Also: a `grab()` that finds nothing new costs about a third of what it did;
  `GpuConverter` warns when it runs on a software GPU, and the planner then
  recommends the CPU path; Python 3.15 is supported; and `rapidshot-native`
  0.6.0 builds on current `pyo3` and `windows`.
- **2.8** (with rapidshot-native 0.5.0): continuous capture keeps only the
  newest frame by default (`policy="latest"`), with `max_age_ms`, in-order
  reads through `get_next_frame()` and `stream_stats`; measured live, a slow
  consumer no longer pays hundreds of MB and a fifth to a third more capture
  CPU for frames it never reads. `GpuConverter(output="texture")` writes NV12 straight
  into an encoder's texture, and `GpuConverter` no longer blocks other Python
  threads while the GPU works.
- **2.7.4** (with rapidshot-native 0.4.1): switching Windows HDR on or off no
  longer leaves `grab_frame()` returning `None` for good on NVIDIA; the frame
  captured during a switch keeps its own colour space.
- **2.7.3** (with rapidshot-native 0.4.0): `GpuConverter` converts HDR frames
  to sRGB by default, checked on an HDR panel; NV12 for an encoder from an HDR
  desktop; a WGC camera left open at exit no longer crashes the process.
- **2.7.2**: a hybrid laptop that refuses capture on every GPU now names the
  GPU setting that fixes it; Desktop Duplication keeps its 10-bit and HDR
  formats whatever DPI awareness the host process set; the measurements above.
- **2.7**: window capture and Windows.Graphics.Capture, `Monitor` / `Window` /
  `Region` sources, a measuring planner (`rapidshot.plan`), and an HDR tone map
  in `GpuConverter`. 2.7.1 makes NV12/P010 chroma left-sited.
- **2.6**: fused GPU preprocessing with native FP16, one-call `to_torch()` /
  `to_cupy()` / `to_dlpack()`, convert-before-transfer on hybrid GPUs, 58% less
  memory than 2.5 for `grab()`, and `rapidshot benchmark`.

Every change, with the measurement behind it, is in
[`CHANGELOG.md`](https://github.com/Zaatra/Rapidshot/blob/main/CHANGELOG.md).

**Upgrading from 2.11:** no code needs to change. The new features need
`rapidshot-native` 0.9.0, and an installed older one stays until you run
`pip install --upgrade rapidshot-native`.

**Upgrading from 2.10:** no code needs to change unless you turned the tensors of a
rotated display yourself: with `rapidshot-native` 0.8.0 they are upright already. The
native floor is still `rapidshot-native >= 0.5.0`, so an installed older one stays
until you run `pip install --upgrade rapidshot-native`.

**Upgrading from 2.9:** no code needs to change, and the native floor is still
`rapidshot-native >= 0.5.0`. While the display is asleep, the PC locked or the
monitor gone, `grab()` now returns `None` for as long as that lasts, where it
raised after 11.5 seconds; `camera.suspended_reason` says why. A refusal for one
of those reasons at `create()` raises `RapidShotConfigError`, no longer
`RapidShotProtectedContentError`. `Frame.sequence` counts the images taken by
every call on the camera, not only by `grab_frame()`.

**Upgrading from 2.8:** no code needs to change. 2.9 adds
`camera.grab_with_changes()`, `camera.grab_tiles()`,
`camera.change_audit_stats()`, the `ChangedFrame` / `TiledFrame` / `ChangeSet` /
`ChangeAuditStats` types and the `BufferReleasedError` / `PoolExhaustedError`
names at the top level. `grab()` and `start()` return what they did, for less
CPU while the screen is still; the wording of `last_error` after a timeout is
new. `GpuConverter` now raises `SoftwareGpuWarning` on a software adapter. The
native floor is still `rapidshot-native >= 0.5.0`, and the exact paths need no
extension. The two new APIs are **provisional**: their evidence is one Intel
GPU and one RTX 4060 laptop, with AMD untested, and they may change before being
treated as settled.

**Upgrading from 2.7:** `camera.start()` without a `policy` now keeps one
frame, so `get_latest_frame()` waits for a newer frame instead of handing back
older queued ones; pass `policy="drop_oldest"` for the old queue, which
`video_mode=True` still uses. `rapidshot[native]` now installs
`rapidshot-native >= 0.5.0`. Nothing was renamed or removed.

**Upgrading from 2.5:** `rapidshot-native >= 0.2.0` is required for the GPU
tensor features (`pip install --upgrade "rapidshot[native]"`); `GpuConverter`
replaces `GpuPreprocessor12` as the recommended transform, and
`sampling="nearest"` reproduces the old one bit for bit; `to_torch()` /
`to_cupy()` / `to_dlpack()` replace the `ctypes` recipe; and
`pool_size_frames` now defaults to 2 (pass `4` for the old behaviour). Nothing
was renamed or removed.

## Contributing

See [CONTRIBUTING.md](https://github.com/Zaatra/Rapidshot/blob/main/CONTRIBUTING.md). The one rule worth stating here:
**a correctness check against an independent reference comes before any
performance claim.** A fast wrong answer is worthless.

Plans and their reasoning are in [ROADMAP.md](https://github.com/Zaatra/Rapidshot/blob/main/ROADMAP.md); older measurements
and their methodology in [`docs/BENCHMARKS.md`](https://github.com/Zaatra/Rapidshot/blob/main/docs/BENCHMARKS.md).

## License

MIT; see [LICENSE](https://github.com/Zaatra/Rapidshot/blob/main/LICENSE).

## Acknowledgments

[DXcam](https://github.com/ra1nty/DXcam) and
[BetterCam](https://github.com/RootKit-Org/BetterCam), whose forks RapidShot
began as a merge of. DXcam is also the yardstick every table above is measured
against.
