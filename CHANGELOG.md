# Changelog

All notable changes to Rapidshot are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Entries are grouped by the [ROADMAP.md](ROADMAP.md) stage that motivated them, so
each release can be traced back to the plan it implements.

## [Unreleased]

Needs rapidshot-native 0.10.0, which is not released yet; with 0.9.0 everything else
works as before.

**Added**

- `camera.track_changes()`: a change history for each part of a program that grabs on
  demand. Both methods of a `ChangeTracker`, `grab_tiles()` and `grab_with_changes()`,
  compare with the last image that tracker returned, so they can be mixed, and several
  trackers do not take changes away from each other. They share one capture and one
  private image. At 1080p on Intel graphics a whole image with its map took 1.58 ms
  instead of 1.98, and tiles 0.82 instead of 0.70. The camera's own two methods work
  as before; in 3.0 they will share one history.
- `camera.grab_view()`: the captured image to look at, read-only and without a copy, for
  programs that read some of its pixels. Only what changed is brought from the GPU. Reading
  144 pixels at 1080p on an Intel GPU took 0.75 ms an image instead of 1.89 with a small
  window changing, and 1.8 instead of 2.5 with a big one. An array that outlives its view,
  a rebuild or the camera stays valid. Needs no native extension.
- `MonitorGroup`: several displays, or a `Region` across them. `capture()` returns a
  `FrameBundle` with the image of each, `skew_ms`, and which displays are missing and why;
  `compose()` makes one array. Displays are not synchronised: after a change the others get
  1 ms to follow, and the skew says whether all the images were ever on the screen
  together. One that sleeps or is unplugged does not hold up the others. For NumPy; needs
  no native extension. Tried live on two displays of one Intel GPU without scaling or
  rotation.
- One base for every error, `rapidshot.RapidshotError`, and four groups below it that say
  what to do: `TryAgainError`, `SourceGoneError`, `UnavailableError` and `MisuseError`.
  What the native extension raises has the same base now. An `except` written for 2.12
  still catches what it did: for example `BufferReleasedError`, `PoolExhaustedError` and
  `EncoderUnavailable` are still `RuntimeError`s too. Three things differ.
  `except RapidshotError` now also catches the `RapidShot…Error`s of
  `rapidshot.util.errors` and the three just named. `create()` raises the error itself,
  such as `RapidShotSourceClosedError`, where it raised a plain `RapidshotError` with its
  text. And a wrong argument to `create()`, such as an empty region, raises
  `ConfigurationError`, which is a `RapidshotError` as before.
- `set_process_dpi_aware(False)` stops RapidShot from making your whole program per-monitor
  DPI aware, which it does when it first looks at the displays and which changes the
  program's own windows on a scaled display. RapidShot's positions stay in real pixels.
  `True` asks for the change. Without the call nothing is different, except that it is now
  logged at the INFO level. `diagnose()` shows the program's DPI awareness.
- `create(output_memory="gpu")`, or `"cpu"`: where `grab()` puts the pixels, without naming a
  vendor. It does what `nvidia_gpu=True` does, which still works, but raises an
  `UnavailableError` where CuPy or an NVIDIA GPU is missing, instead of delivering NumPy
  arrays. `camera.output_memory` tells where the pixels are.
- `output_info()` shows the position of each display and its `Monitor(n)`, so that
  `source=` can replace any `device_idx` and `output_idx`.
- `create(raise_on_failure=True)`: when there will never be another image, `grab()` and every
  other call for one raise, instead of returning `None` as if nothing were new. That is a
  `SourceGoneError` once the window was closed, a recording is over or capture has failed
  for good, and a `MisuseError` once the camera was released. 3.0 always does so. Without
  the option the first such call now gives a `FutureWarning`, once for each camera.
- `camera.record("bug.rsrec")` and `create(source=Recording("bug.rsrec"))`: record what a
  camera captures, without loss, and play it back as a camera, on this PC or another, to
  repeat a bug or to test without a screen. Errors, rotations and changes of size happen
  again too. `Recording.images()` reads the pixels without a GPU. **The file contains what
  was on the screen**, and is not encrypted; `region=` saves only a part. Needs no native
  extension. So far played back only on the PC that recorded it.
- `create(cursor=True)`: the mouse pointer in every image, on both backends. With Desktop
  Duplication it is drawn on the GPU before anything reads the frame, and a pointer that
  moves over a still screen gives new images, at most one for each refresh of the display.
  All three kinds of pointer match what Windows draws. Tried live on SDR displays without
  rotation; HDR and rotation only in tests with made-up images.
- `create(source=Window(...), client_area=True)`: a window without its title bar, menu and
  frame. Tried at 100% display scaling only so far.
- `create(backend="wgc", border=True)`: Windows' border around what is captured.
- `Encoder(timeout=...)`, also through `bus.encode()`: how long one frame may take. A
  frame that takes longer raises `EncoderTimeout`, has no packet, and the next is a
  keyframe. Until now an NVIDIA GPU could block for ever and an Intel GPU for 10 s.
  `bus.encode()` raises nothing: it sends a newer picture, or the same one again.
- `Encoder(quantiser=...)`, also through `bus.encode()`: how coarse each picture is (1 to
  51), instead of a bitrate. `encoder.quantiser` changes it for any picture, without a
  keyframe. On a simulated 1 Mbit/s link and an Intel GPU, with a program that picks each
  picture's quantiser, a new page is at about 40 dB when it arrives after 353 ms; with a bitrate
  it arrives after 176 ms at 32 dB and reaches 40 dB after about a second.
- `Encoder("av1")`, also through `bus.encode()`: AV1 on Intel GPUs that encode it. On the
  one tested (Core Ultra 5 235) at 2 Mbit/s it is 3 dB finer than H.264 for scrolling text and
  5 for video, at 8 ms a frame at 1080p. A new page is coarser than in H.264. On any other GPU,
  NVIDIA's included, it raises `EncoderUnavailable`.
- `Encoder(finest_quantiser=...)`: no bytes for a finer picture than that. On Intel GPUs
  through oneVPL only.
- `Encoder(preset=...)`: `"fast"`, `"balanced"` or `"quality"`. On an Intel GPU `"quality"`
  took 1.7 ms more a frame at 1080p, for up to 14% fewer bytes and up to 1 dB more.
- `Encoder(buffer=...)`: how many seconds the packets may run ahead of the bitrate. At
  3 Mbit/s on an Intel GPU, half a second instead of its own two brought scrolling text from
  493 to 153 ms behind, and cost 3 dB. The defaults have not changed.
- `Encoder` works where oneVPL and NVENC are missing, as on Intel GPUs before the 11th
  generation Core and AMD's: through the encoder the GPU's driver gives to Windows, and last
  Microsoft's own on the CPU (H.264 only). Tried on one newer Intel PC; no AMD GPU and no
  older Intel GPU has run it. While the first of them is open, the whole program has a 1 ms
  Windows timer. `RAPIDSHOT_ENCODER` = `maker`, `windows` or `software` allows only one kind.
- `grab(now=True)` and `grab_frame(now=True)`: the screen as it is, changed or not, where a
  normal grab returns `None` for as long as nothing moves. They raise rather than return
  `None` or an old picture. About 25 ms at 1080p.
- `Encoder` works without Direct3D 12, through the GPU's video processor.
- `PictureCheck`: whether a frame shows anything new, before it is converted or encoded.
  Exact, on the GPU, also for a part of the frame; 0.5 ms for an unchanged 1080p picture on
  an Intel GPU. While a window hidden from capture repainted, Windows delivered 41 frames
  in 2.5 s, and only the first was a change. Not for frames of a `SharedFrameBus`.
- `Encoder.chosen`: which encoder was opened, its settings as the driver took them, and
  why a better one was not used.

**Deprecated**

Each of these gives a warning at the line that uses it, with what to write instead. The
README lists them under "Preparing for 3.0".

- Removed in 3.0 (`DeprecationWarning`): `device_idx`, `output_idx`, `nvidia_gpu` and
  `prefer_integrated` of `create()`, also given by position; `native.GpuPreprocessor` and
  `native.GpuPreprocessor12`.
- Different in 3.0 (`FutureWarning`): `grab_tiles()` and `grab_with_changes()` of one camera
  will share a history; RapidShot will not make your program DPI aware, said only where a
  display is scaled; `create()` will take the primary display on any graphics adapter, said
  only where that is another one; and the calls that return `None` after a permanent failure.
- `rapidshot.dxcam_compat` gives none of them for DXcam's own options.

**Fixed**

- `start(video_mode=True)` did not repeat frames for a program that read them, so a video
  played too fast wherever the screen had stood still. A repeat was copied from the newest
  frame in the queue, and reading took that away. In the default setup it failed without a
  reader too: `RGB`, `BGR` and `GRAY` with a logged error, and `RGBA` until it ran out of
  buffers. The stream now keeps its own copy to repeat, one image more of memory.
- `target_fps` was rounded to whole milliseconds: 60 gave 62.5 looks at the screen a second,
  144 gave 166.7, and above 1000 the stream stopped. The rate is now exact and may be a
  fraction, and with `video_mode` it also holds above 100 on a still screen. Four seconds
  recorded at 30, 60 and 144 gave files that long, to within two frames.
- A stream started on a still screen after a `grab()`, or for a second time, delivered
  nothing until something changed. It now starts with what is on the screen.
- `BGRA` with `pool_output=False` kept only one frame waiting, whatever `max_buffer_len`.
- Two examples read video frames with `get_latest_frame()`, which mixes up their order when
  the writer falls behind.
- In a program that had chosen another DPI awareness first, RapidShot took the scaled size
  of a display for the real one: 1707x1067 for 2560x1600 at 150 %. It now reads the real
  one. Not yet checked on a display with scaling.
- `create()` no longer returns a camera whose capture has failed for good: it releases that
  one and makes a new one.
- `Encoder` raises `EncoderUnavailable` where the graphics driver has no video support, such
  as Windows' basic display driver. It was a general error, which a program could not tell
  from one that passes.
- A released camera stays released. `shot()` or `start()` on one could open the display
  again, and keep it from the next camera.

**Changed, for Rust callers of `rapidshot-core`**

- `Encoder::encode()` returns an `Output`: a packet, "not yet" or "timed out", within
  `Settings::wait`. A packet carries the number of its picture.
- `Settings` is made with `Settings::new()`, and `bitrate` became
  `rate: Rate::Bitrate(...)` or `Rate::Quantiser(...)`, the latter with
  `Encoder::set_quantiser()`. `preset` and `buffer` are fields of it. `Encoder` is a type
  of its own instead of one case for each GPU maker, and `chosen()` tells which it is.
- `Codec`, `Settings`, `Rate`, `Error`, `Packet` and `Output` can grow without breaking
  callers again (`#[non_exhaustive]`).
- New: `Codec::Av1` and `Settings::finest`.
- New: `picture_check::PictureCheck`, which needs no Direct3D 12.
- New: `pointer_overlay::PointerOverlay`, which draws the pointer into a copy of the image,
  and `wgc::WgcSession::with_options()` with `client_area`, and `wgc::client_area()`.
- New: `screen::pixels()`, `texture()` and `update()`, the screen as it is now, from the
  calling thread's desktop.
- `VideoProcessorNv12::process()` waits for what was drawn into its input. It could overtake
  an upload, and the first picture was black. It also refuses a texture of another size,
  format or device.
- `Encoder::new()` goes on to Windows' own encoders (`Kind::Windows`, `Kind::Software`)
  where it used to return `Error::Unsupported`. `Settings::only` allows one kind.
- An NVIDIA encoder runs on a thread of its own, since its driver cannot be told to stop
  waiting.
- `VideoProcessorNv12`, the conversion that needs no Direct3D 12, turns a rotated display's
  picture upright (`process_turned()`), and `Encoder` can read its output. Both are up to the
  driver: `can_turn()` and `shareable()` tell. A crop outside the picture is refused now.

**Fixed, for Rust callers of `rapidshot-core`**

- `VideoProcessorNv12::wait()` returned before the picture was finished. Now that another
  device can read the output, it would mostly have got the picture before: 1,705 of 1,800
  times on an Intel GPU, and none with the fix. The wait is as long as the conversion: about
  3 ms at 1080p and 9 ms at 4K. Reading on the same device was not affected in our tests.

## [2.12.0] - 2026-12-30: Capture once, on the GPU, with rapidshot-native 0.9.0

One capture can now feed a detector, a video encoder and more at the same time, and
none of them holds up the others. Frames are encoded as H.264 or HEVC on the GPU that
captured them, and the GPU says whether a model's input changed, so the model can rest
while nothing does.

The native floor stays at `rapidshot-native >= 0.5.0`; what needs 0.8.0 or 0.9.0 says so
below, and `pip install --upgrade "rapidshot[native]" rapidshot-native` brings both. No
existing code needs to change. AMD GPUs cannot encode yet, and nothing here has run on one.

### Added — one GPU capture for several consumers

- **`camera.share()`** returns a running **`SharedFrameBus`**. It captures once and
  gives any number of readers the newest frame on the GPU, each on a thread of its
  own. A reader that is slow, or has stopped, holds up neither the capture nor the
  others. Nothing is read back to the CPU. Needs `rapidshot-native` 0.8.0.
- **`bus.tensors(size, ...)`**, a **`TensorReader`**: model-ready tensors, with the
  options of `GpuConverter`. It makes its converter again after a change of GPU, a
  driver crash or a driver update.
- **`bus.frames(...)`**, a **`FrameReader`**: the frames themselves, for a
  `GpuConverter` of your own.
- **`bus.encode(codec, ...)`**, a **`PacketReader`**: H.264 or HEVC packets, with the
  options of `Encoder`. `request_keyframe()` works on a still screen too, where it
  encodes the last picture again. Needs `rapidshot-native` 0.9.0.
- All take `max_rate` and `max_age_ms`, end their `for` loop when the bus or the
  camera is closed, and count what they skipped in `stats`.
- `examples/share_one_capture.py`, and `examples/detect_read_record.py`: a detector, a
  text reader and a video recorder from one capture. It leaves out what is not installed.

### Added — run a model only when its input changed

- **`GpuConverter(..., detect_changes=True)`** and **`tensor.changed`**: whether a tensor
  differs from the one before, in any bit. The GPU compares them in the same dispatch
  and nothing is read back. Also for `TensorStream` and `bus.tensors()`. Needs
  `rapidshot-native` 0.9.0.
- On an RTX 4060 laptop: 0.01 ms for a 640×640 tensor, and against comparing on the CPU
  67-83% less CPU time. No change was missed (`benchmarks/change_gate.py`).

### Added — hardware encoding on Intel and NVIDIA GPUs

- **`rapidshot.Encoder`**: H.264 or HEVC from captured frames, on the GPU that
  captured them, with no copy to the CPU. `encode(frame)` returns one
  **`EncodedPacket`** for each frame, at once. The bitrate can be changed while it
  runs, `request_keyframe()` makes the next frame a keyframe, and it goes on after a
  change of size or GPU. The GPU that captured the frame encodes it: NVIDIA through
  NVENC, with driver 471.41 or newer, and Intel through oneVPL, from the 11th
  generation Core on. Elsewhere it raises **`EncoderUnavailable`**. Needs
  `rapidshot-native` 0.9.0.
- Screen to packet at 2560×1600 in HEVC, against reading NV12 back and encoding it
  through PyAV: 15.6 ms and 163 frames a second against 25.1 ms and 143 on an
  RTX 4060 laptop, 19.1 ms and 134 against 26.3 ms and 70 on its Intel GPU.
- On a desktop with only an Intel GPU (Core Ultra 5 235), H.264 is 22% sooner from screen
  to packet than reading back into Quick Sync, with 75% less CPU. **That PC's driver
  offers no HEVC**, which `Encoder` reports as `EncoderUnavailable`; use `"h264"` there.
- **`encoder.encode_again()`** encodes the last picture once more, for a keyframe while
  nothing changes.
- **`encode(frame, release=True)`** gives the frame back before it is encoded, so that
  capture goes on meanwhile.
- `examples/record_screen.py`: an MP4 of the screen, with PyAV as the muxer.
- `native/NOTICE.md`: the licences of the oneVPL and NVENC interfaces.

### Changed — rapidshot-native 0.9.0

- `VideoEncoder` is new: H.264 and HEVC through oneVPL on Intel and NVENC on NVIDIA.
- `GpuConverter12` can compare each tensor with the one before.

### Fixed

- **`grab_frame()` returned the old region with the first frame after a size
  change**, of a window or a display. When it had become smaller, `GpuConverter`
  and `TensorStream` failed with "crop … does not fit"; when larger, one tensor
  showed only the part that was there before. `grab()` was right already.

## [2.11.0] - 2026-12-29: Model-ready tensors, with rapidshot-native 0.8.0

A tensor from `GpuConverter` can now be exactly what a model was trained on:
letterboxed, normalized per colour and upright on a rotated display. The boxes the
model finds go back to the screen with one call. It also ends a leak of CUDA memory
that every release since 2.6.0 has.

The native floor stays at `rapidshot-native >= 0.5.0`; what needs 0.8.0 says so below,
and `pip install --upgrade "rapidshot[native]" rapidshot-native` brings both. Three
things differ for programs that do not use the new options:

- With `rapidshot-native` 0.8.0, a tensor from a rotated display is upright. If you
  turned it yourself, stop.
- `normalize` with a text other than `"imagenet"` or `"clip"` is an error. It used to
  count as `True`.
- `grab()` returns an `OwnedFrame`, which is a NumPy array, in the few cases where it
  returned a plain one.

### Added — letterboxing, and a model's boxes back on the screen

- **`GpuConverter(..., fit="letterbox")`** keeps the shape of what it converts and
  pads the rest, in the same dispatch. Layout and rounding are Ultralytics', and
  each region of a batch gets its own. `pad_color` is 114 by default, and black for
  NV12 and P010. Works with every output format, `TensorStream` included. Needs
  `rapidshot-native` 0.8.0; everything else goes on working with 0.5.0.
- **`tensor.to_screen(boxes)`** maps boxes from tensor pixels to physical pixels of
  the desktop: through letterbox or stretch, crop, the camera's region, rotation,
  and the position of the display or window. Lists, NumPy, CuPy and Torch; further
  columns are kept. Boxes are cut off where the picture ends, unless `clip=False`.
- **`tensor.geometry`** has the same for each region, with `scale` and `padding`,
  and stays valid after the next frame.

Against a CPU reference the picture is at most 0.72 of one 8-bit level off, on
random noise, as a stretched one is. On an Intel GPU a letterboxed 640x640 tensor
took 0.34 ms from 1080p and 0.47 ms from 4K, a stretched one 0.35 and 0.56 ms. On
two real displays, with both capture APIs, and for windows that move, a mark found
in the tensor was mapped to within one pixel of where Windows says it is.

**The mapping itself is exact.** On pictures whose pixels hold their own position,
1080p and 4K in 640x640, `to_screen()` named the point that was sampled with no
measurable error. What is left is finding an edge in a smaller picture: bilinear
filtering reads only one or two of the pixels a tensor pixel stands for. In 120
random boxes each, edges were at most 1 pixel off from 1080p and 1440p and 2 from 4K.

On an RTX 4060 the picture is at most 1.35 levels off, because NVIDIA's own
bilinear filter rounds more coarsely; stretched tensors did not change from 2.10.0.
Torch and CuPy boxes on the GPU are checked there too.

**Not tested:** AMD, and displays with different scaling.

### Added — a mean and std per colour

- **`GpuConverter(..., normalize="imagenet")`** and `"clip"`, with the numbers
  torchvision and OpenAI publish, and **`mean=`, `std=`** for any others: one number,
  or `(red, green, blue)` whatever `bgr` is. Applied in the same dispatch, in both
  float types and both layouts, to every region of a batch, and to the padding.
  Values that differ between the colours need `rapidshot-native` 0.8.0.
- A mean for 0 to 255 with `normalize=True`, or one for 0 to 1 with
  `normalize=False`, is refused.
- `normalize` with any other text is now an error. It used to count as `True`.

Within 0.000002 of `(rgb / 255 - mean) / std` in `float32`. On an Intel GPU, 640x640
FP16 took 0.373 ms from 1080p, against 0.359 without; from 4K 0.594 and 0.592. The
resize is still bilinear, not the bicubic one of CLIP's own preprocessing.

### Added — `rapidshot-ort`, ONNX models on any DirectX 12 GPU

- **A package of its own, in [`ort/`](ort/README.md)**: `rapidshot_ort.Session(model,
  converter)` makes an ONNX Runtime DirectML session whose input is the converter's
  buffer, and `run(tensor)` returns NumPy arrays. RapidShot itself still does not
  depend on ONNX Runtime. It has version numbers and releases of its own, from 0.1.0.
- **`benchmarks/ort_bridge.py`** compares it with reading the tensor back and with
  preparing it on the CPU, for any model.
- GitHub tests it on every change, with both ONNX Runtime packages it accepts, on
  Windows' software renderer.

On an Intel integrated GPU, YOLO11n took 15.8-17.2 ms a frame from 1080p against
17.9-19.8 ms through a read-back, and 1.0-2.6 ms of CPU time against 17. It found what
the original model in PyTorch finds, at most 1.7 screen pixels off, in six desktop
sizes. On an RTX 4060 it took 4.3 ms against 6.6 through a read-back, and 1.6 ms of
CPU time against 6.2. **Not tested:** AMD.

### Fixed — tensors from rotated displays

- **`GpuConverter` turns the picture of a display rotated by 90, 180 or 270 degrees**,
  in the same dispatch and in every output format, NV12 and P010 included. `crop` and
  `regions` are of the upright picture, as for `grab()`; they used to be refused, and
  the tensor lay on its side. If you turned it yourself, stop. Needs
  `rapidshot-native` 0.8.0; an older one does as before, and now warns.
- `native.GpuPreprocessor` and `GpuPreprocessor12` still do not turn it.

With nearest sampling the result is byte for byte that of an unrotated display showing
the same. It costs nothing measurable, and tensors from unrotated displays did not
change by a bit (420 conversions). Checked on a real display turned by 90, 180 and 270
degrees, with both capture APIs, against `grab()` and against where Windows says a
window is.

### Fixed — GPU objects tied to the thread that made them

- **Any thread may now use and release** `GpuConverter`, `TensorTransfer`, and the
  native `GpuPreprocessor`, `GpuPreprocessor12` and `CrossAdapterTransfer`. Released
  on another thread they used to leak 24 to 49 MB of GPU memory each at 1024x1024,
  with an error that no caller receives. Needs `rapidshot-native` 0.8.0.
- **One thread at a time**: converting with, reading back or transferring from a
  converter that another thread is using raises. It used to be refused on any thread
  but the first.
- **Releasing a cross-adapter transfer could hang the program** when its last copy
  waited for a consumer that signals from another Python thread: the release kept
  Python from running while it waited.
- The CUDA mapping behind `to_cupy()` is undone on its own device whichever thread
  does it. Checked on an RTX 4060 with CuPy and Torch.
- **`native.GpuPreprocessor` on NVIDIA** kept the memory of released ones, 12 MB each
  at 1024x1024, until something flushed the capture device. Building the next one now
  does. Needs `rapidshot-native` 0.8.0.

### Fixed — CUDA memory was never given back

- **Every `GpuConverter` read with `to_cupy()` or `to_torch()` left its whole tensor in
  GPU memory when it was closed**, 18.75 MB for 1280x1280 FP32, since 2.6.0. A program
  with one converter lost it once; one that builds converters again and again could run
  out. RapidShot unmapped the memory with `cuMemFree`, which the driver
  still exports for programs from before 64-bit device pointers, and which always
  fails for others. It is `cuMemFree_v2` now: 0 MB and 0 handles left after 40
  converters on an RTX 4060, released on the same thread or on another.
- `examples/gpu_tensor_to_cupy.py` had the same call. If you copied it, change yours.

### Fixed — `CrossAdapterTransfer` could hang

- **`transfer()`, and any call that waits for the last copy, now lets other Python
  threads run.** A copy queued behind a consumer (`wait_for_consumer()`) that signals
  from another Python thread never finished, because the wait kept that thread from
  running. This also affected a second `transfer_async()`, `transfer_with_reference()`
  and the two read-backs. Needs `rapidshot-native` 0.8.0.

### Changed — a window that Windows will not capture

- The error for one now says what is unusual about the window: hidden, part of another
  window, or a tool window, which Windows 11 captures and Windows Server 2025 seems not
  to. It used to be "invalid argument" only.

### Changed — rapidshot-native 0.8.0

- `GpuConverter12` letterboxes, takes a mean and std per colour, and turns the picture
  of a rotated display, as above.
- Any thread may use and release the GPU classes, and waiting for a copy lets other
  Python threads run.
- `GpuPreprocessor` gives back the memory of released ones on NVIDIA.

### Fixed — frames without `release()`

- **Every frame of `grab()` has a `release()`.** On a rotated display, for a `BGRA`
  region, and while every buffer was held, `grab()` returned a plain array, so the
  README's own `frame.release()` raised `AttributeError`. It is now an `OwnedFrame`: a
  NumPy array that is yours, with a `release()` that does nothing. The same goes for
  `get_latest_frame_buffer()` and `get_next_frame_buffer()`. `pool_output=False` still
  returns plain arrays.

## [2.10.0] - 2026-12-29: Screen changes as a stream, with rapidshot-native 0.7.0

Exact changed tiles now come from a running stream, for any number of consumers,
as a wait, a callback or an `async for`, and for single windows too. Capture
outlasts a sleeping display, and GPU textures are released at once. That last fix
was prepared as 2.9.1, which was never published on its own.

No code needs to change, and the native floor stays at
`rapidshot-native >= 0.5.0`. Four things differ for programs that do not use the
new calls:

- While the display is asleep, the PC locked or the monitor gone, `grab()`
  returns `None` for as long as that lasts. It used to raise after 11.5 seconds.
- A refusal because of a locked session or a sleeping display raises
  `RapidShotConfigError`, not `RapidShotProtectedContentError`.
- `Frame.sequence` counts the images taken by every call on the camera.
- GPU memory no longer waits for Python's garbage collector.

The exact-change calls stay **provisional**, and so do the new ones built on them.

**Tested** on an RTX 4060 laptop at 2560x1600 and 165 Hz, in NVIDIA-only and
hybrid mode, with both duplicators: 3,039 and 3,034 tests passed, none failed.
Most of the measurements below are from an Intel PC at 1080p. **Not tested:** a
display that really sleeps, a real lock and a monitor really unplugged, which
were only simulated, and AMD.

### Added — exact changed tiles from a running stream

`start()` and the exact-change calls refused each other. `start(tiles=True)` now
streams tile snapshots under any policy, and `get_latest_tiles()` and
`get_next_tiles()` read them. Provisional, like the rest of the feature.

- **Each change map is relative to the last frame the consumer finished**, so
  frames it skipped lose no change, and a tile that changed and changed back is
  not reported.
- **`TiledFrame.finish()`** marks a frame as handled, and so does leaving its
  `with` block normally. After an exception the frame is offered again, on a
  still screen too. `release()` alone does not finish it.
- `tight_rectangles=True` is an option of the two readers, and is exact across
  skipped frames as well.
- The error from `grab_tiles()` during a stream now names `start(tiles=True)`.

Measurements: `benchmarks/tile_stream.py`, `benchmarks/consumer_history.py`.

### Added — several consumers of one capture

`camera.add_reader()` returns a `rapidshot.TileReader`: another consumer of a
running `start(tiles=True)` stream, with its own region, `max_rate`, policy,
`max_age_ms`, queue length and statistics, and change maps relative to the last
frame it finished.

- The screen is captured once however many readers there are, and they share the
  pixels. A slow, failing or stopped reader does not hold up the others.
- **`region`**: the reader's frames are that region, with the map
  `grab_tiles(region=...)` would give, and arrive only when it changed.
- **`max_rate`**: at most that many frames a second. The last change before the
  screen goes still is always delivered.
- **The exception is `policy="block"`:** it is promised every frame, so while its
  queue is full capture waits, for all readers.
- A reader that joins late is given what the screen shows now.
- Readers end with `stop()`, and a waiting call then returns `None` at once.
- `stream_stats` of a tile stream also has `frames_unchanged`, `frames_skipped`
  and `max_rate`.

CPU only. Measurements: `benchmarks/stream_readers.py`.

### Added — wait for the screen to change

`camera.wait_for_change(region, after=frame, timeout=5)` replaces `sleep()` in a
script that acts on the screen and then needs the result. It needs a running
`start(tiles=True)` stream, and returns the region as a `TiledFrame` as soon as
it differs from `after`.

- **A change made before the call is not missed**, because the comparison is with
  a frame and not with the moment of the call. `after` has no default for that
  reason; `after=None` returns what the screen shows now, to start from.
- Changes elsewhere, changes that were undone and interruptions of capture do not
  end the wait.
- It takes nothing from the readers of the stream.

### Added — changes as callbacks and in `asyncio`

- **`camera.on_change(callback, region=..., max_rate=...)`** calls back for each
  change, on a thread of its own. A slow callback delays neither capture nor
  other callbacks, and its next map covers everything since its last call. It
  returns a `rapidshot.ChangeSubscription` to close.
- **`async for frame in camera.add_reader()`** does it in an event loop, without
  a thread. `reader.frames(tight_rectangles=True)` takes the option. Cancelling
  the task leaves no thread and no lease behind.

### Added — exact changes for single windows

- `grab_tiles()`, `grab_with_changes()` and `start(tiles=True)`, with everything
  built on it, accept `source=Window(...)` and `backend="wgc"`. They raised
  `ValueError`. Every image is compared in full, because the dirty regions
  Windows reports there turned out to leave changes out.

### Added — two examples

- `examples/read_changed_text.py`: OCR only for the fields that changed.
- `examples/wait_until_it_appears.py`: wait until a dialog is on the screen.

### Fixed — a stream on a still screen could have no first image

Windows delivers each screen update once. When a `grab()` or an earlier stream
had taken the last one, `start(tiles=True)` delivered nothing until the screen
changed. It now opens a new duplication, once, which starts with the whole image.

### Added — what a camera keeps in memory, and a limit on it

- **`camera.memory_stats()`**: bytes kept now, by what they are for: staging
  texture, frame buffers, queue, history, tiled images (shared pixels counted
  once) and spares. Also how many whole images came from new and from reused
  memory. **`reader.memory_stats()`** has one reader's share.
- **`start(tiles=True, max_memory_mb=...)`** limits what all readers of a stream
  keep together. The oldest waiting frames of `"drop_oldest"` readers go first,
  and capture waits for a `"block"` reader. A limit too small for frames in use
  is refused.
- `benchmarks/stream_soak.py` logs both beside what Windows counts for the
  process, for runs of any length.
- Images in use when a reader was added or closed went back to a list of spares
  that was no longer used, and stayed there until the last of them was released.
- CI also runs on the oldest supported NumPy, 1.19.5, with Python 3.9.

### Added — every captured image has an identity

Only `grab_frame()` said which capture it returned. Pixels from `grab()`, a
stream or the exact-change calls could not be told apart, counted or matched up.
`rapidshot.FrameId` holds the camera, a sequence number, the generation and
Windows' present time, and equal ids are the same image.

- `Frame`, `ChangedFrame` and `TiledFrame` have `frame_id`.
- `grab()` and the four `get_*_frame*` readers take `with_id=True` and return
  `(frame, frame_id)`, or `(None, None)` when there is no frame. Without it they
  return what they did.
- `ChangeSet.since` is the id of the frame a change map is relative to, or None
  for a baseline.

One numbering covers every call on a camera, and goes on across `stop()`,
`start()` and recoveries, so a jump counts the captured images a reader did not
get. Repeats from `video_mode` keep the id of the image they repeat.

**`Frame.sequence` now counts images from every call**, not only from
`grab_frame()`. A program that mixes calls on one camera sees gaps where the
other calls took an image; one that uses only `grab_frame()` sees no difference.

### Fixed — a stream ended for good when the display went to sleep

After losing the display, capture tried five times over 11.5 seconds and then
failed permanently. A display asleep, a locked PC or an unplugged monitor
outlasts that, so an unattended stream, or a plain `grab()` loop, was dead by the
time anyone came back. `stop()` also had to sit out the current wait.

- **Capture now suspends and resumes by itself.** When a rebuild fails and
  Windows says why (display asleep, session locked, sign-in box, monitor gone),
  the camera keeps looking for as long as it lasts, after 0.25 s, 0.5 s and then
  once a second. `grab()` returns `None` and a stream delivers nothing meanwhile.
- **A failure nobody can explain is still bounded:** five attempts, as before.
  The final error now includes the last cause.
- **`stop()` interrupts any wait** on the capture thread.
- **An unplugged monitor is found again** by its device name when it returns.
  This also applies to a WGC display, which used to be treated as closed.
- **Nothing stale:** a suspended `policy="latest"` stream drops its waiting frame
  at once. `drop_oldest` and `block` keep theirs readable until capture
  recovers. Exact change maps restart from a whole image.

### Added — capture gaps

`camera.suspended_reason` says why capture is waiting. `camera.capture_gaps`
lists the last 64 interruptions, short rebuilds included, each a
`rapidshot.CaptureGap` with its reason, start, end and frames dropped.
`camera.on_capture_gap = fn` is called when capture suspends, recovers or gives
up. `stream_stats` gains `capture_gaps` and `capture_gap_ms`.

`tests/test_stream_recovery.py` replays sleeps of 30 seconds, 5 minutes and an
hour, 100 lock and unlock cycles, an unplugged monitor that returns the same,
resized or rotated, and stopping while suspended. All 31 bugs planted in the new
code to check these tests were caught. On a real desktop, 457 rebuilds with the
display hidden from enumeration, over both duplicators and WGC, each gave a new
image with no handle or memory growth.

**Not tested on real hardware:** a display that really sleeps, a real lock and
unlock, and a monitor really unplugged.

### Fixed — a sleeping display was reported as protected content

On a locked PC whose display had gone to sleep, `create()` said "protected
(HDCP/DRM) content is on screen. Close or move the protected player window".
Windows gives the same `E_ACCESSDENIED` for both, and the check that tells them
apart looked only at which desktop has the input. The lock screen is drawn on
the ordinary one.

RapidShot now also asks Windows whether the session is locked and whether the
display is off, and says so. These refusals raise `RapidShotConfigError`, as the
sign-in box and UAC prompts already did, instead of
`RapidShotProtectedContentError`. An `E_ACCESSDENIED` that none of this explains
still raises the latter, but names protected content as a possible cause, not as
a fact. The native duplicator has the same fix, from `rapidshot-native` 0.7.0.

### Changed — rapidshot-native 0.7.0

- A refused capture names a locked session or a sleeping display, as above. This
  is what `RAPIDSHOT_DUPLICATOR=native` reports.
- The prototype of a GPU frame bus, which lets several GPU consumers share one
  copy of a frame (ROADMAP § 7.5). It is internal: RapidShot has no public call
  for it yet.

### Added — the change map is fuzzed against a full pixel scan

`tests/test_change_map_fuzz.py` drives both exact-change histories with 10,000
random updates per CI run and compares every map, tight rectangle, stored pixel
and fallback reason with an independent scan of the two images. It covers crops,
rotation, frame gaps, unusable or incomplete hints, readbacks that fail
part-way, and frames kept after later captures. Shorter runs do the same for
omitted hints and for `grab_tiles()`, `grab_with_changes()` and `grab()` called
in any order over the fake capture pipeline.

No defect was found, in CI's 10,000 updates or in 300,000 more on six other
seeds. The fuzzer itself was checked with 22 bugs planted in `changes.py`: it
caught all of them, and the existing tile tests caught 16.
`RAPIDSHOT_FUZZ_CASES` and `RAPIDSHOT_FUZZ_SEED` run a longer hunt or repeat a
failure.

### Added — a replayed desktop for the tests

`tests/_replay.py` runs the real capture code over a timeline of screen updates,
pointer moves, access losses and mode changes, on a clock the test controls. It
needs no display. `tests/test_replay.py` uses it for exact tiles across merged
frames and rebuilds, the three stream policies, frame age, video mode and
recovery, and checks each frame's pixels against the image that was on screen.

The fake capture pipeline that eight test files shared now lives there too, with
one fake staging texture where there were two. This is test code: nothing in the
package changed, and there is no public replay API. It models Desktop
Duplication's delivery rules, not a driver's own behaviour, so the live tests
remain necessary.

No defect was found. All 18 bugs planted in `capture.py` to check the new tests
were caught, as they were by the existing tests.

### Fixed — GPU textures were released late

Reading the address of a captured texture made Python's pointer to it refer to
itself. `GpuConverter` and `TensorStream` do that for every frame, and so does
the rest of `rapidshot.native`. The texture, and what it keeps alive, then
stayed in GPU memory until Python's garbage collector ran, and sometimes longer.
One camera kept for the whole run was hardly affected; programs that make and
release cameras were.

20 cameras made, used with a `GpuConverter` for 0.1 s and released, 1080p, Intel:

| GPU memory held by the process | 2.9.0 | Now |
| --- | --- | --- |
| Desktop Duplication, cameras 6 to 20 | 10 to 116 MB | 1 MB |
| Windows.Graphics.Capture, all 20 | 60 to 119 MB | 52 to 60 MB |

What is left with Windows.Graphics.Capture are its own buffers, which Windows
gives back several cameras later. It does not grow with their number: 100
cameras of a small window stayed under 24 MB. The live test that compared two
moments of that, and so failed or passed by the tests before it, now compares
the lowest points.

## [2.9.0] - 2026-12-28: Exact changed tiles, and staging only the tiles that moved (ROADMAP § 7.4b)

Exact changed tiles are opt-in, reached only through two new methods. They need
no extension, and the native floor stays at `rapidshot-native >= 0.5.0`. The
release comes with **`rapidshot-native` 0.6.0**, which makes the optional native
duplicator cheaper when idle and builds on current dependencies.

No code needs to change. Outside the new methods, three things differ: a
`grab()` that finds no new frame costs about a third of what it did and leaves
new wording in `last_error`; on a software adapter (no GPU, as in a VM)
`GpuConverter` raises `SoftwareGpuWarning` and the planner recommends the CPU
path; and Python 3.15 is supported.

Both new APIs are **provisional**. Their release gates were set and scored on one
Intel integrated GPU at 1920x1080 and 100 Hz (an HP 324pe), and every figure in
this entry carries that scope unless it says otherwise. A second machine, an RTX
4060 laptop at 2560x1600 and 165 Hz, was measured afterwards in both MUX modes
(below). AMD is untested, so the shape of the contract may still change before
it is treated as settled.

### Changed — a grab() that finds no new frame costs about a third of what it did

Measured on an RTX 4060 laptop at 2560x1600, 5 ms timeout, one pinned core, old
and new code interleaved on a still screen (median of three rounds each):

| CPU per call that finds nothing | before | after |
| --- | ---: | ---: |
| Default duplicator | 443 us | **167 us** |
| `RAPIDSHOT_DUPLICATOR=native` | 189 us | **150 us** |
| `windows-capture` 2.0.1, for scale | 141 us | |

Idle CPU falls from 2.9% to 1.1% of a core. A delivered frame costs what it did
(about 1.6 ms, nearly all of it the 15.6 MiB copy).

- **A timed-out acquire no longer raises.** "Nothing new" is
  `AcquireNextFrame`'s ordinary answer, and comtypes turned it into a
  `COMError`, looking up error info and formatting a message each time: 339 us
  against 129 us for the same call returning its HRESULT. The method is now
  declared to return the code. Real failures raise the same classes, with the
  same `COMError` as their cause. `last_error` after a timeout has new wording;
  it still ends with the HRESULT.
- **A buffer is taken from the pool once a frame has arrived**, not before every
  wait. An exhausted pool is still refused before the wait, so it never consumes
  an update.
- **The staging shape comes from the region and rotation alone**, without
  reading the output's descriptor on every call.
- **The native duplicator answers in one call.** `DesktopDuplicator.poll()`
  returns what Python read back one property at a time, a timeout writes no log
  note, and it builds no Windows error object. Needs `rapidshot-native` 0.6.0;
  0.4.0 to 0.5.0 keep working as they did, so the floor does not move.

### Changed — exact changed tiles cost less CPU, most of all with tight rectangles

`grab_with_changes()` and `grab_tiles()` return the same change maps and pixels
as before for less work. Every candidate byte is still compared.

- **Tight rectangles compare whole pixels.** The old search compared each
  channel, then reduced the channels, for every changed tile.
- **Tiles are compared as packed bytes** instead of through a general array
  comparison. In `grab_tiles()` the packed copy becomes the new tile page, so a
  changed tile is copied once, as it was before.
- **Neighbouring candidate tiles are staged with one GPU copy.** The boxes cover
  exactly the same tiles, so the bytes read back do not change.

CPU time per delivered frame on an RTX 4060 laptop at 2560x1600, medians of
alternating runs, all 260 tiles changing in the dense scene:

| Call | Sparse before | Sparse after | Dense before | Dense after |
|---|---|---|---|---|
| `grab_tiles(tight_rectangles=True)` | 1,819 µs | 904 µs | 45,423 µs | 8,393 µs |
| `grab_tiles()` | 1,016 µs | 782 µs | 8,745 µs | 5,705 µs |
| `grab_with_changes(tight_rectangles=True)` | 3,010 µs | 2,177 µs | 41,176 µs | 6,552 µs |
| `grab_with_changes()` | 2,254 µs | 2,199 µs | 5,371 µs | 4,617 µs |

The sparse difference for `grab_with_changes()` without tight rectangles is
within the run-to-run spread.

An idle `grab_tiles()` no longer reserves a lease slot it will not use. Against
the now cheaper `grab()`, idle process cycles stay inside the 5% limit for all
three calls (48 pairs each, medians and 95% intervals): `grab_with_changes()`
-0.6% (-2.5% to +3.8%), `grab_tiles()` -3.0% (-7.6% to +1.9%) and
`grab_tiles(tight_rectangles=True)` +0.4% (-6.7% to +4.4%). The first 24 pairs
left `grab_with_changes()` inconclusive, so one extension was declared in
advance and pooled for all three.

### Changed — grab_tiles() adapts by itself when most of the screen changes

Working tile by tile suits small changes. When the whole screen changed, as in
a game or full-screen video, it cost several times a plain `grab()`.
`grab_tiles()` now copies such a frame once and keeps it whole. One differing
pixel proves that a tile changed, so a few rows settle most tiles and only the
undecided ones are compared in full. The change maps, rectangles and pixels are
the same as before, and nothing needs to be configured.

CPU time per delivered frame on an RTX 4060 laptop at 2560x1600, medians of
alternating runs. "Before" already includes the entry above:

| Tiles that changed | `grab_tiles()` before | after | with tight rectangles before | after |
|---|---|---|---|---|
| All of them | 5,228 µs | **1,927 µs** | 7,510 µs | **4,422 µs** |
| 68% | 4,686 µs | **3,063 µs** | 6,383 µs | **4,332 µs** |
| 48% | 3,626 µs | **2,985 µs** | 4,709 µs | **4,127 µs** |
| 23% | 2,142 µs | 2,016 µs | 2,763 µs | 2,768 µs |
| 2% | 830 µs | 791 µs | 954 µs | 929 µs |

A plain `grab()` took 1,512 to 1,558 µs in the same runs. The last two rows stay
in tile-by-tile mode, and their differences are run-to-run spread.

- **The switch follows what really changed.** It needs at least half of
  the tiles to be read, and at least half of the last such read to have changed.
  The dirty hint alone is not enough: on the sparse scene a quarter of the
  frames hinted 140 of 260 tiles for 8 that had changed.
- **Memory:** a busy spell can hold one more frame between calls, 15.6 MiB at
  2560x1600. It is given back over the next calm frames.
- Large changes still cost more than a plain `grab()`, and tight rectangles add
  most of it. Leave those off for such content.
- `grab_with_changes()` is unchanged.

### Changed — dependencies at their current releases, and Python 3.15

- **The native extension builds on `pyo3` 0.30.1 and `windows` 0.101**, from
  0.29 and 0.62. `TimeSpan` lost its public `Duration` field, so the
  Windows.Graphics.Capture session goes through its 100 ns tick methods. The
  new `windows` no longer clears a `VARIANT` on drop; the only ones built here
  hold a boolean or an integer, which own nothing.
- **CI uses `actions/checkout@v7` and `actions/setup-python@v7`**, and tests
  Python 3.15.
- **The Python minimums do not move.** They are the oldest versions that work,
  not the ones installed: pip already takes the newest each Python allows. Both
  ends were run: comtypes 1.5.1, NumPy 2.5.5 and OpenCV 5.1 through the whole
  suite, and comtypes 1.1.0 with NumPy 1.19.3 on Python 3.9 through a live
  capture and the capture tests. Python 3.9 stays supported: nothing here needs
  it gone.

### Added — `grab_with_changes()`: which tiles changed, verified byte for byte

- **`ScreenCapture.grab_with_changes(region=None, *, tight_rectangles=False)`**
  returns a `ChangedFrame` lease — CPU BGRA8 pixels plus an immutable
  `ChangeSet` naming the 128x128 tiles that differ from the previous delivered
  frame — or `None` when no image was delivered.
- **Desktop Duplication's dirty rectangles are treated as a hint, not an
  answer.** They narrow which tiles are *candidates*; RapidShot then compares
  those candidates against a private history **byte for byte, all four BGRA
  bytes including alpha**, and reports only tiles that genuinely differ. The
  history is private per camera and updated *before* a lease is handed out, so a
  caller editing live pixels cannot corrupt the next comparison.
- **Four outcomes, told apart deliberately.** `None` for no image; an empty
  change set with `reason="identical"` for a frame that arrived and changed
  nothing; `reason="changed"` for the real case; and `reason="initial"` or
  `"reset"` marking every tile on the first frame or after a source, geometry,
  format or region change. An earlier design returned `None` for both of the
  first two, which the benchmarks showed was the distinction that mattered most.
- **When the metadata cannot be trusted, a full exact comparison runs instead**,
  and `changes.fallback_reason` names which case it was: `baseline`, `rotation`,
  `frame_gap`, `accumulated_frames`, `move_rects`, `metadata_unavailable`,
  `empty_dirty_rects` or `invalid_dirty_rects`.
- `ChangeSet` also carries `indices` (ascending row-major tile IDs),
  `rectangles` (edge-clipped tile bounds), `size`, `present_time_qpc` (DXGI's
  `LastPresentTime` in QPC ticks, or `None`) and `accumulated_frames`. The map
  stays readable after the frame is released.

### Added — `grab_tiles()`: copy only the tiles that moved off the GPU

- **`ScreenCapture.grab_tiles(region=None, *, tight_rectangles=False, audit_every=0)`**
  returns a `TiledFrame` lease. When the dirty hints are usable it stages *only*
  the candidate tiles with `CopySubresourceRegion` instead of the whole frame:
  **1.51 MiB of requested GPU readback per result against 7.91 MiB**, on the
  sparse 30 updates/s fixture.
- `frame.tiles` yields read-only BGRA views in `changes.indices` order;
  `frame.materialize(rect=None)` assembles the whole snapshot or one half-open
  frame-coordinate rectangle into a writable, C-contiguous array the caller
  owns. A materialized snapshot keeps its pixels even after the camera is
  released.
- A complete immutable CPU baseline is kept behind the snapshots, and unchanged
  pages are shared between them: holding an earlier tiled snapshot through an
  hour-long soak added **at most 19 pages and 1.12 MiB**. A reset, frame gap,
  move, rotation, missing metadata or protected masking falls back to a full
  readback for that acquisition.
- `pool_size_frames` bounds live tiled snapshots. Exhausting them raises
  **`PoolExhaustedError` before acquiring an update**, rather than silently
  reusing a buffer a caller still holds.
- **Measured against the full-frame exact path**, with the same
  rectangle-limited search on both: 1,517 of 1,530 scripted updates correct and
  inside a 33.33 ms budget against 1,504, median result pixel age 5.09 ms
  against 6.33 ms, and 1.51 MiB of readback against 7.91 MiB.

### Added — tight change rectangles, and a self-audit

- **`tight_rectangles=True`** on either method populates
  `ChangeSet.tight_rectangles`: one frame-local bounding rectangle per changed
  tile, enclosing the actual byte changes inside it, alpha-only changes
  included. `None` when disabled, `()` for an identical frame when enabled, and
  full clipped tile bounds on initial and reset frames.
  **On six timed sparse pairs this covered 15.9-43.4x fewer pixels than the
  frame and cut the consumer's detector-plus-search time by 95.4-96.4%**, with
  matched detections. It is off by default because it costs capture-side CPU
  with nothing in return when no search follows: 7.55 against 3.56 Mcycles per
  state in a capture-only run, before the speed-up described above.
- **`audit_every=N`** on `grab_tiles()` schedules a full pixel comparison on
  every Nth hint-guided capture. An audit that finds a changed tile outside the
  hints reports the corrected pixels and map and disables hint-guided copies for
  that capture generation. **`camera.change_audit_stats()`** returns a
  `ChangeAuditStats` with cumulative audited frames, frames with omissions and
  omitted tile counts. The audit caught a deliberately injected omission and
  found **zero real omissions in 217 unique eligible trace pairs** offline and
  **zero missed tiles in 187 audits** across the one-hour soak. It samples the
  stream, so a change that appears and reverts between samples can still be
  missed.

### Added — exported types

- `rapidshot.ChangedFrame`, `rapidshot.TiledFrame`, `rapidshot.ChangeSet` and
  `rapidshot.ChangeAuditStats` are importable from the top level, and
  **`rapidshot.BufferReleasedError` and `rapidshot.PoolExhaustedError` now are
  too** — the contract tells callers to catch them by name, so they belong in
  the public namespace rather than only in `rapidshot.memory_pool`.

### Measured — against DXcam 0.3.0, with the same search on both sides

Earlier rounds of this work produced two comparisons that were retracted,
because they measured an algorithm difference and reported it as a library
difference. The headline below is the matched one. HP 324pe, Intel integrated
graphics, 1920x1080 at 100 Hz; 1,530 scripted desktop states at 30 updates/s
against a 33.33 ms deadline; five shuffled trials per arm; cold starts included.
DXcam is handed change bounds from an independent full-frame byte scan so that
both sides run the identical OpenCV search.

| Pipeline | correct and on time | result pixel age p50/p95 | CPU, % of one core | GPU readback per result |
| --- | ---: | ---: | ---: | ---: |
| RapidShot `grab_tiles(tight_rectangles=True)` | **1,517/1,530** | **5.09 / 9.07 ms** | **14.09%** | **1.51 MiB** |
| DXcam `grab_view()` + full CPU byte scan | 1,514/1,530 | 7.30 / 10.28 ms | 24.81% | 7.91 MiB |

- Zero wrong detections on either side. **Three updates apart on the deadline**
  — the deadline is not where the difference is. The cost is: 43% less CPU,
  pixels 2.2 ms fresher, 5.2x fewer bytes off the GPU per result.
- **DXcam's CPU, given every advantage.** All four waiting strategies were
  re-run in one 20-trial block with the same search. A 2 ms retry cut DXcam's
  empty calls from 38,660 to 16,584 and its CPU by 3.83 points, to 20.83%
  against RapidShot's 13.79% — so some of the gap was the harness's retry loop,
  and **about a third of it was not**. Streaming DXcam at a 100 fps target
  finished 1,177 of 1,530 at 22.21% with a 15.41 ms median result age; pacing,
  ownership and frame selection all change there, so that row is a
  configuration rather than a verdict on streaming.
- Logical CPU pixel writes per result: **0.72 MiB** for the tiled path against
  **15.82 MiB** for streamed DXcam with owned frames.
- **The comparison most code will actually hit**, from a separate campaign:
  stock DXcam `grab_view()` into a stock full-frame OpenCV search finished
  **0 of 1,530** inside the deadline and completed 696 at all, with a 68.89 ms
  median search and 96.65% of one core, against 1.99 ms and 14.09%. **That gap
  is the search, not the capture** — and it is the reason this feature exists.

### Measured — reproduced after the version bump

The campaign above ran while the tree read `2.8.1.dev0`. The live arms were
re-run on the same machine with the same fixture seed after the bump to 2.9.0:
**pixel age and search time came out equal or better in all five RapidShot
arms**, the 1.51 against 7.91 MiB staging split and the pool counters were
identical, and `grab_tiles()` measured 13.79-14.25% of a core across three
separate runs of the same path. One arm's deadline count fell by 19 states; all
19 were traced to a single ~800 ms window in one round of five where capture
stayed healthy (pixel age 1.7-7.7 ms) but an on-screen overlay made the
fixture's marker unreadable, which the harness classifies as *undelivered*.
No published figure changed as a result. See
`docs/change-detection/release-2.9.0-reproduction.md`.

### Measured — what it costs, against gates set before the runs

| Cost | Measured | Pre-set limit |
| --- | ---: | ---: |
| Steady private commit | one history frame, **7.91 MiB** at 1080p | <= 12 MiB |
| History writes per sparse result | **~0.7 MiB** (7.91 MiB when the whole frame changed) | — |
| Idle CPU, `grab_with_changes()` | **+1.15%** of process cycles/s, 95% CI -0.82% to +2.84%, 38 pairs | <= +5% |
| Idle CPU, `grab_tiles()` | **-1.40%**, 95% CI -3.03% to +1.13%, 39 pairs | <= +5% |
| Idle CPU, `grab_tiles(tight_rectangles=True)` | **-1.90%**, 95% CI -3.97% to +2.06%, 18 pairs | <= +5% |
| GPU memory | unchanged | — |

- **The idle gate has a mechanism behind it, not only a confidence interval.**
  Across **3,818 confirmed `AcquireNextFrame` timeouts** an instrumented probe
  counted zero GPU copy calls, zero surface maps, zero processor calls and zero
  history-update calls or bytes written, on both exact paths. With nothing on
  screen the exact path does nothing, by construction.
- The idle gate was first scored as *inconclusive* on two paths — medians of
  +0.62% and -0.95% with intervals reaching +5.77% and +5.07% on about 20 pairs
  each. The ceiling was **not** moved. More pairs were collected under the same
  frozen rule, declared before the new data existed, and the pooled intervals
  closed below it. The original inconclusive result is preserved in the report.
- **The CPU-percentage counter was dropped for per-pair work** and kept only for
  whole-window shares. Windows process-time ticks move in steps of about
  0.155 percentage points on this host, which is coarser than the threshold
  being tested; process cycles per second is the counter the gate uses.

### Measured — correctness and endurance

- **One hour through the public API**, one process: `grab_with_changes` for
  1,950 s and `grab_tiles(audit_every=60)` for 1,650 s, every reported change
  map checked against an independent comparison of consecutive delivered BGRA
  arrays. **29,985 map matches, 1,033 retained-lease checks, zero missed tiles
  in 187 full audits**, two capture-resource generations rebuilt, zero process
  restarts, longest loop gap 2.02 s.
- **Fault injection**: forced pool exhaustion, access loss, a locked desktop,
  protected content, source resets, rotation, DPI changes, crop and region
  resets, alpha-only changes, edge tiles, frame gaps, and mutation of a live
  lease.
- **0 failed** on the Intel machine at this version, across four runs of the same
  code: 2,486 / 2,484 / 2,474 passed with 25 / 27 / 37 skipped, in 2m44s–3m10s
  (2,508 collected, plus three modules skipped whole at collection, for 2,511
  outcomes every time). The skip count is a property of the machine and the
  screen rather than of the code: the spread is almost entirely
  `test_cross_adapter.py` and `test_memory_bounds.py` reporting *no frame
  captured — the screen must be changing*, which skip when the desktop is idle
  and pass when something is repainting it. Installing `onnxruntime` 1.32.0
  partway through changed none of it; all 167 tests that touch it pass. That
  includes the new
  `tests/test_exact_tiles.py` and `tests/test_tiled_capture.py`, and eight new
  blocks in
  `tests/test_readme_examples.py` that run the README's exact-change examples as
  printed.

### Measured — through a real detector, and what that did not settle

Full detail, including the limits, in
[`docs/change-detection/inference-2.9.0.md`](docs/change-detection/inference-2.9.0.md).

- **The published YOLOX frame-gate figure reproduced**: 49.13% of detector time
  saved against the published 48.94%, with a tighter p95 (262.97 ms against
  336.64 ms) on a quieter host.
- **The same detector over three recorded desktop traces** — new, never run at
  any previous version. Detector time saved equals the share of byte-identical
  frames to within a twentieth of a percent: spreadsheet 69.0% → **69.13%**,
  browser 33.6% → **33.62%**, game 13.3% → **13.28%**. Detections matched
  always-infer on every frame of all three.
- **The skip decision itself**, over 762 recorded frame pairs: candidate tiles
  cost **257× / 25× / 21×** less than a whole-frame compare as a pure gate, and
  134× / 6× / 27× less as a gate that also returns the changed-tile list. The
  native comparator reads slower than a NumPy tile loop on two traces because it
  cannot exit early — it computes the complete list, which the loop does not.
- **Live, five libraries through one CPU detector**, one worker process each so
  the fixture's own cost lands on nobody. `grab_with_changes()` reached its
  verdict in **0.001 ms against 2.0–2.6 ms**, and **608 of its verdicts were
  checked against an independent full-frame compare outside the timed path, none
  disagreeing**. RapidShot cost 15–20 MiB more memory than DXcam and 37 MiB more
  than MSS.
- **Inference avoided, with duplicates controlled and a native DXGI control.**
  The first attempt could not measure this — duplicate delivery was never
  controlled and swung from 214 identical frames of 255 to 3 of 65 to 0 of 61
  across three runs of one configuration, and the no-filter baseline ran the
  detector exactly as often as the gated arm because Desktop Duplication rarely
  delivers a duplicate at all. With a fixture that **re-presents identical states
  deliberately** (401 frames delivered, 300 byte-identical, three rounds, every
  numeric runtime pinned to one thread), all arms went from **401 detector calls
  to 101 — 74.8% eliminated, 0 of 100 states missed**. CPU seconds for the 20 s
  workload, medians: unfiltered 7.28, full-frame compare 3.70, **change metadata
  2.67**. Gating cuts consumer CPU **64%**; the metadata verdict beats a full
  compare by **28%** at 15 ms, 41% at 5 ms, 20% at 50 ms and nothing at 250 ms.
- **The honest ceiling on that claim.** `windows-capture` 2.0.1 — a native Rust
  Desktop Duplication binding whose Python wrapper exposes no dirty rectangles —
  reached **2.91 s** with a full compare against RapidShot's **2.67 s** with
  metadata. Non-overlapping ranges, so the advantage is real, but it is **12% at
  the median, not a different league.** The dirty-rectangle information is
  Windows'; what RapidShot adds is verifying it byte for byte inside capture.
  **The 257× and 2,000× decision-cost figures are measurements of the decision in
  isolation and do not survive contact with a whole pipeline.**
- **Repeated with a real model, which revises the mechanism claim.** The
  verified YOLOX-S model through ONNX Runtime 1.32.0 CPU, with
  `intra_op_num_threads` as the cost dial (210.1 / 117.1 / 75.5 ms). Gating still
  pays well — **58% of consumer CPU at 75.5 ms**, 67.47 s to 28.22 s, 253
  detector calls to 101, zero of 100 states missed. But the *metadata* verdict
  beats a full-frame compare on the same library by only **1.7%** there (1.4% at
  117.1 ms), against 28% with a 15 ms synthetic consumer, and beats the
  metadata-free native DXGI binding by **5.3%** rather than 12%. A 2 ms compare
  is a quarter of a 15 ms detector and under 3% of a 75 ms one, so the decision
  mechanism matters in inverse proportion to what the detector costs. What
  RapidShot still wins at 75.5 ms is the rest of the capture path: **28.22 s
  against DXcam's 39.25 s and MSS's 33.88 s**, detections 77.9 ms old at the
  median against DXcam's 85.1 ms. At 210.1 ms every arm saturates and misses
  7–14 of 100 states.
- **INT8 was measured and rejected.** Dynamic quantization of the same model is
  **1.91× faster at one intra-op thread** (232.2 ms to 121.4 ms) and a quarter of
  the size (35.9 MB to 9.1 MB), but only **1.09× at four threads** — dynamic
  quantization does not touch convolution, and YOLOX-S is convolution-heavy. More
  to the point it is **not detection-equivalent**: on the frame gate's own
  fixtures it drops one of four detections when the dog photo moves (classes 1,
  2, 16 against FP32's 1, 2, 7, 16) and never matches FP32 boxes and scores
  within the 0.01 px / 0.00001 tolerance on a positive fixture. Running
  `quant_pre_process` first, as ONNX Runtime's warning advises, changed the
  accuracy outcome not at all. So INT8 is not an arm in any comparison above;
  recovering that detection would need static quantization against a calibration
  dataset.
- **One confound caught, because it inverted a result.** ONNX Runtime's intra-op
  thread pool spin-waits between runs by default, burning cycles whether or not
  an inference is in flight. With spinning on, gating appeared to save **14%** of
  CPU; with `session.intra_op.allow_spinning` set to `0`, the identical
  configuration showed **59%**.
- **Still not settled.** A saturated consumer hid every library difference at 5,
  10 and 30 updates a second, and at a 250 ms detector every arm missed 21–30 of
  100 states while gating bought nothing. The avoidance detector is calibrated
  arithmetic, not a model. Three rounds, not five. No `onnxruntime`, so no
  YOLO11n, MobileNetV3, INT8 or multi-threaded real model was tried. And
  RapidShot's CPU lead at 2 updates a second is
  its **blocking wait**, not its change detection — a no-filter control
  reproduced the whole gap, caused by 899 empty reads against DXcam's 333,403.
- **No GPU inference was measured at this version.** The README's "Through a
  detector" table remains a 2.6.0/2.6.1 measurement recorded 2026-09-25 on the
  RTX 4060 host; this release does not refresh it.

### Measured — a second machine: an RTX 4060 laptop, both MUX modes

Measured 2026-11-27 at the panel's native 2560x1600 and 165 Hz, with the memory
limits carried over as one history frame plus the 1080p allowance (+19.71 MiB
steady, +27.71 MiB peak). [Report](docs/change-detection/rtx-4060-2.9.0.md)

- **Correctness held everywhere**: the live oracle and an 8-minute soak passed
  in both modes with 0 missed tiles in 77 and 81 audits, and in discrete mode
  both exact paths were correct at 90, 180 and 270 degrees of rotation.
- **Tile staging matters more across PCIe, as predicted.** Median pixel age to
  delivery fell from 11.43 to 2.33 ms on the RTX (15.62 to 2.57 MiB of readback
  per state), against 6.33 to 5.09 ms on the Intel host.
- **Gates.** Discrete-only: memory passed (one excursion in eight tight-ROI
  pairs at sparse 100/s, ~0.3 MiB margin at worst) and idle CPU passed for every
  arm. Hybrid: memory passed 12/12; idle CPU passed for exact and stayed
  inconclusive for tiled and tight, because the Intel driver's idle frame wait
  costs a variable amount of CPU per call for every capture library alike.
- **The README detector tables were re-recorded on 2.9.0**
  (`benchmarks/section7-inference-machineB-{dgpu,hybrid}-2.9.0.json`); the
  ratios match 2.6.

### Known limits, stated rather than discovered later

- **A captured frame can mix two desktop updates**, and the change map reports
  that faithfully rather than hiding it. All 63 saved mismatches from a 100
  updates/s rerun contained an exact mix of two consecutive intended states;
  this happened with DXcam too, and a full-frame search agreed with every saved
  detection. **It is more common at 60 Hz**: 88 of 96 states correct against
  96 of 96 at 100 Hz with the same 60 updates/s offered. A two-acquisition
  settling rule was measured and delivered 0 of 128 states at 100/s, so none
  ships.
- **Dense scattered change is slower than a full search.** With whole-tile
  regions the crossover is 75.6-90.4% of tiles changed for clustered change but
  only 30.4-40.0% for scattered change, with an 18.3% loss past it. At 8.1%
  changed tiles the saving was 81.6% clustered and 57.7% scattered.
  **There is no scrolling claim**: Chrome's scroll frames change about 59% of
  tiles, scattered, and DXGI reported no usable move rectangles in 690 trace
  frames.
- **At 4K the history is 31.64 MiB**, and the 4K search figures (10.7-11.2 ms
  against 277-281 ms for a full search, identical detections) are an offline
  replay from captured pixels, not a live 4K capture. No 4K memory gate was set.
- **Private commit drifted +8.48 MiB/hour** across the soak's five-minute
  blocks, ending 2.92 MiB above the first block and below the previous four,
  with the histories themselves fixed at 7.91 MiB each. The slope is not
  monotonic and the trace does not identify a source. Disclosed, not explained:
  no leak was demonstrated, and neither was its absence. The 115 MiB
  working-set step at the midpoint is Windows trimming, not RapidShot releasing
  anything.
- **DXGI, CPU BGRA8, SDR, one-shot only.** A GPU output, another colour mode,
  another backend, an HDR surface or an active `start()` stream raises
  `ValueError`; a released camera raises `RuntimeError`. The two methods keep
  separate histories, so alternating between them can hold two baselines and
  force a full readback after a frame gap.
- **No AMD, no native 4K, no HDR.** NVIDIA was measured on one RTX 4060 laptop
  (above); the prediction that staging only the dirty tiles matters more where
  the copy crosses PCIe held there. In hybrid mode the idle-CPU gate for tiled
  and tight stayed inconclusive, and the tight-ROI memory margin at sparse 100/s
  on the RTX is thin.

### Not shipped, and why — ideas measured and rejected

Recorded so they are not re-proposed. Each was built far enough to measure.

- **GPU-side comparison**: 0.77 ms against 0.48 ms for the CPU candidate
  comparison on Intel, where the frame is going to the CPU anyway. Retested on
  the RTX 4060 across PCIe: the ~7 ms full-frame readback dominates, and the
  CPU-side comparison still won three of four workloads (7.01 against 7.48 ms
  on sparse updates). Not shipped.
- **Two-slot staging**: no more states delivered, and median pixel age rose from
  4-5 ms to 12-13 ms. The ~75 states/s ceiling at 80-100 updates/s also appears
  with a bare DXGI loop, so it is the compositor and the fixture, not the copy.
- **Settled frames** (report a tile only once it is stable across acquisitions):
  0 of 128 states delivered at 100/s. Mixed frames only appear at the rates
  where waiting cannot deliver.
- **Metadata risk flags**: flagged too many correct frames.
- **Dropping and reseeding history at 25% changed**: slower, with more writes.
- **Lazy history pages**: only looked cheaper while assuming a separate complete
  baseline stayed available.
- **Scroll offset inference**: faster on sampled Chrome traces, slower on Word,
  and no usable shift found in Excel.
- **An adaptive search planner and OpenCV helpers**: measured as prototypes and
  genuinely better than a fixed strategy (+8% against a full search at 59%
  scattered change, where the fixed planner lost 18%), but they still missed
  the 2% worst-case target in 10 of 52 pairs. **RapidShot ships the rectangles,
  not the search.** The right strategy depends on the task, and a half-right
  planner inside the capture library is harder to opt out of than to write.
- **An adaptive idle wait** (5 ms while frames arrive, backing off to 50 ms when
  quiet) cut idle cycles by 69-73%, but stop-through-release rose from a 7.22 ms
  median and 15.30 ms maximum to 23.60 ms and 62.12 ms. Shutdown latency is a
  more visible complaint than half a percent of an idle core, so the fixed 5 ms
  wait remains the only one shipped and the controller stays in the benchmark.


### Added — a GPU path on a software adapter says so, and the planner avoids it

- **Measured why RapidShot is slow without a GPU.** WARP ("Microsoft Basic
  Render Driver"), what Windows renders with in a VM without GPU passthrough,
  on a server or a CI runner, emulates GPU work on CPU threads. The same
  conversions on one laptop's Intel UHD and on WARP: a 640x640 FP16 tensor
  from a 2560x1600 frame 9.6 ms of CPU against about none, a 2560x1600 NV12
  frame 322 ms of CPU (12 ms of wall time, spread over most cores) against
  0.8 ms. `grab()` is the cheaper path there by far. Nothing said so.
- **`GpuConverter` raises `rapidshot.SoftwareGpuWarning`** on a software
  adapter, and `converter.on_software_gpu` reports it. Decided in Python, by
  the converter's adapter LUID against DXGI's list, so `rapidshot-native`
  0.5.0 needs no new release for it.
- **`rapidshot.plan(consumer="torch" | "cupy")` recommends `grab()` and
  `to_nchw()`** when the capture adapter is software, and says why.
- **`diagnose()` notes a display driven by a software GPU**, and
  `capabilities()["capture"]["display_on_software_gpu"]` reports it.
- **`tests/test_converter_releases_gil.py` skips on a software adapter and
  keeps its 0.6 bound.** PR #15 lowered the bound to 0.36 to pass on a CI
  runner, where WARP's emulated work occupies the cores and another thread's
  share measures core contention, not the GIL -- and 0.36 is level with the
  bug itself (0.34-0.36). Each new check was removed in turn and a test in
  `tests/test_software_gpu.py` failed.

## [2.8.0] - 2026-11-22: Continuous capture keeps the newest frame, and NV12 goes straight to an encoder's texture, with rapidshot-native 0.5.0

Published together with `rapidshot-native` 0.5.0, which the `native`,
`benchmark` and `all` extras now require: `GpuConverter(output="texture")`
needs it, and it is the build that stops `GpuConverter` holding the GIL
through its GPU waits. Tag `native-v0.5.0` first (`RELEASING.md`).

### Changed — continuous capture keeps only the newest frame by default

- **`start()` now defaults to `policy="latest"`**, and to `"drop_oldest"`, the
  old behaviour, only with `video_mode=True`, which repeats frames to hold a
  rate and which `"latest"` refuses. So `start(video_mode=True)`, as the
  examples call it, behaves exactly as before. What changes for everything
  else: `get_latest_frame()` waits for a frame newer than the last one it
  returned instead of handing back older queued frames, newest first, and
  `max_buffer_len` no longer applies. The DXcam shim passes no policy, so it
  now matches DXcam, whose `get_latest_frame()` also waits for a newer frame.
  Code that read a backlog through `get_latest_frame()` should pass
  `policy="drop_oldest"`, or read in order with `get_next_frame()`.
- **Why, measured live** (below): behind a 60 fps model at 2560x1600, the old
  default held 764 MB of queued frames, spent 21-31% more capture CPU a frame
  allocating them, captured 15-19% fewer of the screen's frames and so
  delivered pixels 2-3 ms older; after a 250 ms pause it handed back frames up
  to 502 ms old, out of order.

### Added — a freshness contract for continuous capture (ROADMAP § 7.4c)

- **`start(policy=...)`** says what happens to frames the consumer has not
  taken. `"latest"` (the default, above) keeps one frame and replaces it, so
  `get_latest_frame()` never
  returns a frame older than the last one it returned. At 240 fps into 60 fps
  inference that is the difference between the newest frame and a stale
  backlog. `"block"` drops nothing that was queued and holds capture back
  instead. `policy="all"` is refused with the reason: without a bound it runs
  out of memory behind a slow consumer, and with one it is `"block"`.
- **`start(max_age_ms=...)`**: the readers skip any frame capture has not seen
  on screen within this time, and wait for a fresh one. A new frame counts from
  its capture, and each poll that finds the screen unchanged renews the newest
  frame captured -- only that one, and only a poll that saw the screen: a
  grab that failed (protected content, a DXGI error) confirms nothing, and a
  frame left in a `drop_oldest` queue after a newer one was read is not what
  the screen shows (both caught in review, each pinned by a test that fails
  without its fix).
  A first version measured from the present time instead, and would have
  refused a still screen's only frame for as long as the screen stayed still,
  although that frame is exactly what the screen shows
  (`test_an_idle_screen_keeps_its_frame_fresh`). The reported ages still run
  from Windows' present time (Desktop Duplication's `LastPresentTime`, WGC's
  arrival time).
- **`get_next_frame()` / `get_next_frame_buffer()`** read the queue oldest
  first, for recording with `policy="block"`.
- **`stream_stats`** counts, separately, `frames_captured`,
  `frames_duplicated`, `frames_consumed`, `stale_frames_replaced`,
  `consumer_drops`, `frames_expired` and `capture_drops` (screen updates
  Windows merged into a later frame: DXGI's `AccumulatedFrames`, WGC's skipped
  count), plus `age_ms_last` and `age_ms_mean` for the frames handed out.
- **`"drop_oldest"`, kept for `video_mode` and on request:**
  `get_latest_frame()` takes the newest frame and leaves older ones queued, so
  a consumer faster than the screen then receives older frames than the one it
  just had -- in reverse order. That, measured, is why it is no longer the
  default.
- **Measured, `benchmarks/freshness_policies.py`**: RapidShot's capture
  thread, timer, queue and readers against a simulated screen that presents at
  a fixed rate and reports merged updates as DXGI does; RGB, 6 s per run, the
  RTX 4060 laptop's CPU. Medians of 5 runs per case, every
  run of every case in one shuffled order so neither position nor the run
  before lines up with a policy (`benchmarks/freshness-policies-1080p.md`,
  `-1600p.md`, seeds recorded). The min-max ranges of the two policies do not
  overlap on any figure below except the 1080p pixel age, where they do and
  the difference is noise. `latest` makes nothing faster per se.
  What it removes is the default queue's cost behind a slow consumer: at
  2560x1600, a 60 fps model on a 240 Hz screen held **764 MB** of queued
  frames under `drop_oldest` and none under `latest`, and capture spent
  **1.66 against 0.66 ms** a frame, because once the two pooled output buffers
  are queued every frame is a fresh allocation (4.1 million page faults in
  6 s against 6,000). Pixel age at handover moved little (p50 6.0 against
  4.7 ms at 1600p, 4.7 against 4.5 ms at 1080p). For a consumer that pauses
  250 ms every second, `drop_oldest` handed out frames up to 454 ms old (p95
  317 ms), 115 of them older than the frame before; `latest` kept p95 at
  8.7 ms with none out of order. `max_age_ms=20` brought `drop_oldest`'s p95
  down to 8.8 ms by discarding 112 frames, but kept its memory. `block`
  behind a 30 fps writer on a 60 Hz screen captured 40 frames a second
  instead of 60 and handed out older frames (p50 1.5 s against 1.1 s): it
  moves the loss, it does not reduce it.
- **Measured live, `freshness_policies.py --live`**: a real camera on the RTX
  4060 laptop's 2560x1600, 165 Hz panel under the frame-ID test source, RGB,
  pixel age from each frame's own `Present()`, medians of 5 shuffled runs per
  case, Desktop Duplication (50 runs) and WGC (30). The source held 159-165
  presents a second in every run and every frame's marker decoded. Behind a
  60 fps model, `latest` against `drop_oldest`: 1 MB against 764 MB held;
  capture CPU 4.55 against 5.50 ms a frame (WGC 3.62 against 4.75); 132
  against 112 frames captured a second (WGC 144 against 117), because the
  capture thread no longer allocates; and so pixel age p50 26.0 against
  28.4 ms (WGC 26.3 against 29.7). No min-max ranges overlap. A consumer that
  pauses 250 ms a second got frames up to 502 ms old, 117 of them older than
  the one before, from `drop_oldest`; p95 23.9 ms and none out of order from
  `latest`. On a screen presenting twice a second, `max_age_ms=20` expired
  nothing and every update arrived: real `AcquireNextFrame` timeouts confirm
  the frame as the simulated ones did.
- Verified by `tests/test_stream_policy.py`, headless, with the clock patched:
  each of the queue limit, the hold-back, the age check and the idle
  confirmation was removed in turn and the tests failed;
  `tests/test_readme_examples.py` runs the README's block against a real
  camera.

### Fixed — `GpuConverter` held the GIL through its GPU waits (rapidshot-native)

- **`GpuConverter.process()` and `GpuTensor.numpy()` now release the GIL while
  the GPU works.** They held it for the whole wait: on an Intel UHD at
  2560x1600 NV12, a second Python thread made 36% of its idle progress during
  `process()` (33% with readback), and in a capture thread beside an encoder
  thread, NVENC's 4.2 ms call took 13.5 ms. Any multi-threaded caller paid it
  -- `TensorStream` beside a model, a web server, an encoder. Now 100% and
  96%. `Converter12` gained `process_deferred` / `read_back_deferred`, which
  submit and hand back an event; the binding drops its lock, then waits with
  the interpreter released (the pattern `GpuPreprocessor12` adopted in
  2026-08 for the same reason). `tests/test_converter_releases_gil.py` fails
  against a build that waits holding the GIL (34%) and passes against this
  one. The texture output's readback (below) waits the same way.

### Added — NV12 straight into a texture an encoder reads (rapidshot-native)

- **`GpuConverter(frame, size, pixel_format="nv12", output="texture")`**
  writes NV12 into a `DXGI_FORMAT_NV12` texture on the capture device, by the
  core's texture kernel, instead of a linear buffer. The bytes are the
  buffer's (`tests/test_gpu_converter_texture.py`, full frame and scaled, two
  matrices); `GpuTensor.numpy()` returns the same array; the new
  `output_texture_address` hands the texture to native code. The CUDA exports
  refuse it (no linear array to import), and it is refused for anything but
  NV12. `output="buffer"` stays the default.
- **Why, measured** on an Intel UHD at 2560x1600: `process()` 2.9 against
  7.5 ms p50 on live frames -- the buffer kernel is the slow one, 9.69 ms on
  a held frame, more than FP32 NCHW writing 8x the bytes (3.53 ms); why is
  not yet established. In the encode pipeline (`benchmarks/encode_latency.py`,
  80 shuffled runs, `encode-latency-nv12-texture.md`), NVENC with the
  pipelined handoff went from 28.1-28.8 to **25.7-26.5 ms** screen to packet
  and 77-79 to 80 fps; Quick Sync, which shares the Intel GPU with the
  conversion, from 42.4 to 38.0 ms and 52 to 65 fps pipelined, 35.7 to
  32.6 ms reused. No min-max ranges overlap.
- **Texture readback keeps its copy queue.** It made a queue, allocator, list
  and fence per call, which cost 12.05 ms p50 per 2560x1600 readback; kept
  and reused, 6.5 ms, and it now waits with the GIL released like the buffer
  readback. Still slower than the buffer's 3.0 ms, for a reason not yet
  established (a direct queue measured the same). The readback is the PyAV
  path's cost; an encoder reading the texture in place skips it.

### Added — `mf_encode`, in-place hardware encoding measured (ROADMAP § 7.3a step 4)

- **`native/core/src/bin/mf_encode.rs`** encodes captured frames with the
  hardware H.264 Media Foundation encoder on the capture adapter, fed the
  converter's NV12 texture directly (no readback, no CPU copy), and writes
  the stream and per-frame QPC times for the harness to judge. Correct (every
  frame decoded and identified, 36.9 dB against its input) and slower than
  the readback path: 45.2 ms screen to packet on Machine B's Intel UHD,
  because its MFT needs 14.9 ms a frame at 2560x1600 whatever it is told
  (`benchmarks/mf-encode-inplace-qsv.md`). Two things it took to get there,
  both documented in the source: an asynchronous MFT refuses every call until
  `MF_TRANSFORM_ASYNC_UNLOCK` is set, including the D3D manager message; and
  in windows-rs 0.62 `ICodecAPI::SetValue` needs the `Win32_System_Ole`
  feature and a raw `VARIANT`. The core crate gains the Media Foundation and
  COM features for it; nothing in the library uses them yet.

### Added — hardware-encoding measurements (ROADMAP § 7.3a)

- **`benchmarks/encode_latency.py`**: a real camera under the frame-ID test
  source into FFmpeg encoders through PyAV, timed from the source's
  `Present()` to the encoded packet, every timed frame identified by decoding
  the stream and reading its ID back, fidelity as luma PSNR against what the
  encoder was given, each encoder refused if FFmpeg left a low-latency option
  unused. Results in `benchmarks/encode-latency-baseline.md` and
  `encode-latency-handoff.md`; findings in ROADMAP § 7.3a.

### Fixed — the pixel-age clock and the planner's test source, found measuring the above

- **`PresentLog.refresh()` was quadratic.** It split one line off the buffer
  at a time, copying the rest each time: 4.3 s to catch up on 24,000 lines
  (2.4 min at 165 Hz), all of it holding the GIL. A reader opened late in a
  long run -- every `rapidshot benchmark` worker opens its own -- paid that
  inside its timed window, starving any capture thread beside it. One split
  now: 0.031 s for the same log
  (`test_present_log_catches_up_on_a_long_log_in_one_pass`, which fails
  against the old code).
- **The capture planner's test source froze after 146 s.** It prints a rate
  line every 2 s from its present loop, and `_Source` stopped reading stdout
  after "ready": the 4 KB pipe filled and the next print blocked the loop.
  Two sources stopped presenting at exactly 146.4 s. Calibration runs for
  seconds, so the planner itself never reached it; `_Source` now drains
  stdout for as long as the source runs.

### Changed — package metadata and documentation

- **The PyPI description says what RapidShot is now**: Windows screen and
  window capture to NumPy frames or model-ready FP16 GPU tensors, rather than
  the 1.x "screencapture library using Desktop Duplication API". Keywords,
  classifiers and project links (changelog, discussions) are updated to match.
- **The README asks for hardware reports**: a Help wanted section for AMD GPUs,
  HDR displays and unusual setups, pointing at a Benchmark results discussion;
  the benchmark issue template now points clean results there.
- **ROADMAP § 1 and the release status are current**: 2.7.1-2.7.4 are listed,
  `v2.7.0` is recorded as never tagged, and the 2.7 evidence that was run is
  separated from what is still open.

## [2.7.4] - 2026-11-12: HDR switches no longer stop grab_frame() on NVIDIA, with rapidshot-native 0.4.1

Published together with `rapidshot-native` 0.4.1, which carries the same
duplicator fix for `RAPIDSHOT_DUPLICATOR=native` and changes nothing else.
The install floor stays at 0.3.1: the default Python duplicator holds the fix
on its own.

### Fixed — `grab_frame()` could go dead for good after an HDR switch (NVIDIA)

- **A capture lost on `ReleaseFrame` now rebuilds.** Switching HDR ends the
  desktop duplication with `DXGI_ERROR_ACCESS_LOST` ("the keyed mutex was
  abandoned"). On an RTX 4060 Laptop GPU (driver 32.0.16.2101, HDR TV, 2.7.3
  with native 0.4.0) it surfaced on `ReleaseFrame` in 2 of 3 runs, where
  `Duplicator.release_frame()` logged it and kept the dead duplication. Every
  acquire after that answered `DXGI_ERROR_INVALID_CALL`, which `update_frame()`
  reported as a configuration error, and `grab_frame()` returned `None`: 360,694
  times over 48 s in the logged run, through HDR off and back on, with no
  rebuild ever attempted. The caller saw what a static screen looks like.
  `release_frame()` now drops the duplication on a rebuild-class or
  device-class error, and every later `update_frame()` raises
  `RapidShotReinitError` (or `RapidShotDeviceError`) until the camera has
  replaced it -- the path an access loss on `AcquireNextFrame` already took,
  and which recovered in about 0.5 s on the same machine. It still does not
  raise from `release_frame()` itself, which runs as cleanup.
- **Backstop:** three `INVALID_CALL`s in a row from `AcquireNextFrame` with no
  frame held are treated the same way. One, with a frame still held, is DXGI's
  documented answer to a caller that never released it, and is still a
  configuration error.
- **The native duplicator** (`RAPIDSHOT_DUPLICATOR=native`,
  `native/core/src/duplicator.rs`) had the same fault and has the same fix,
  in `rapidshot-native` 0.4.1. `cargo fmt --check`, `cargo clippy` and
  `cargo test --lib` pass; the Rust type calls real DXGI, so the new branches
  have no Rust unit test -- `tests/test_native_duplicator.py` and the NVIDIA
  run cover them.
- **Tests:** `tests/test_duplicator_paths.py` drives a `ReleaseFrame` that
  fails with each rebuild- and device-class HRESULT, the `INVALID_CALL` run,
  and the two cases that must not trip it; `tests/test_capture_paths.py` puts
  a real `Duplicator` that lost its duplication on release into a camera and
  checks `grab_frame()` rebuilds and returns a frame. Seven of them fail
  without the fix. Run B of `hdr-checks/toggle_check.py` reported a 0.22 s
  longest gap for a capture that had died; it now counts the time from the
  last frame to the end of the run.
- **Confirmed on the same NVIDIA laptop** with this build, HDR switched off
  and on twice per try: 5 valid tries through the Python duplicator and 3
  through the native one all passed. The loss surfaced on `ReleaseFrame` 7
  times across them, and capture recovered every time, 0.50-0.56 s later;
  the longest gap between frames was 0.95-1.12 s, as on Intel (1.0-1.1 s),
  with the colours identical before, between and after the switches. On
  Intel (Arc 130V) the loss always surfaced on `AcquireNextFrame`, so that
  machine cannot reproduce the fault.

### Fixed — a frame captured just before an HDR switch could be labelled with the new mode

- **Windows reports an HDR switch before the duplication stops delivering
  the old mode's frames.** On the RTX 4060 an FP16 frame came back as
  `color_space="srgb"`, `sdr_white_nits=None` half a second before HDR went
  off (1 frame in 9 runs): `ScreenCapture` re-reads the display's HDR state
  about once a second and gave the new state to a surface still in the old
  mode. A converter or `grab()` handed that frame would have treated linear
  scRGB as sRGB. Every switch measured also ends the duplication, and the
  rebuilt one reads the display afresh; so a flip reported while the same
  duplication delivers the same surface format now keeps the colour that
  surface was read with, for at most 5 s in case a switch ever leaves the
  duplication alive. An SDR white change is not a flip and applies at once,
  as before. Four tests in `tests/test_hdr_capture.py`; two fail without it.

### Tests

- `test_planner.py::test_the_key_changes_with_what_a_measurement_depends_on`
  set the power source to `"battery"` to show the key changes with it, which
  is no change on a laptop running on battery; it failed there. It now flips
  to whichever source is not the current one.

## [2.7.3] - 2026-11-12: HDR desktops convert by default, with rapidshot-native 0.4.0

Published together with `rapidshot-native` 0.4.0, now that both have run on
an HDR panel. The install floor stays at 0.3.1: what here needs 0.4.0 (NV12's
tone map, `RAPIDSHOT_DUPLICATOR=native`) is asked for explicitly and says so
against an older build. One default changes, and only on an HDR desktop: a
`GpuConverter` that used to refuse an HDR frame now converts it to sRGB
(below). Nothing else here changes what a 2.7.2 call does unless it asks for
it.

### Changed — `GpuConverter` tone-maps HDR frames by default

- **`tone_map` defaults to `None`, which is `"auto"` for tensor and `uint8`
  output.** A converter given no tone map used to refuse every frame from an
  HDR desktop with a `ValueError` naming `tone_map="auto"`; it now applies that
  map, so `camera.stream()` tensors, the benchmark's converter routes and the
  examples work with Windows HDR on. SDR frames are untouched, as they were
  under an explicit `"auto"`. Where a tone map cannot apply as the call stands,
  the default is `"none"` and the call behaves as in 2.7.2: with
  `allow_linear=True` (an explicit tone map there is refused as
  contradictory), with any `pixel_format` (P010 has no tone map, NV12's needs
  native 0.4.0 and is still asked for explicitly), and on a native build too
  old to tone map. `tone_map="none"` keeps the refusal for anyone who wants it,
  and `converter.tone_map` says which map was chosen. On the HDR desktop
  below, the whole suite was run on this branch with and without the change:
  nothing that passed before fails after, and 104 tests that failed with HDR
  on now pass -- all nine `test_tensor_stream.py` tests among them, so
  `camera.stream()` had been unusable on an HDR desktop.
- **Live tests that only hold on an SDR desktop skip on an HDR one, naming
  why** (`tests/_hdr_desktop.py`), instead of failing as they all did before.
  Four reasons, each a property of the test or of a path, never of the code
  under test: the reference is the surface as 8-bit sRGB bytes (a
  `B8G8R8A8_UNORM` staging copy, or bytes compared exactly with float
  output); the converter filters an HDR frame in linear light and the
  reference filters sRGB bytes; NV12/P010 without a tone map refuse scRGB by
  design; and `GpuPreprocessor` / `GpuPreprocessor12` take BGRA8 only. 27 call
  sites, covering 46 of the 51 failures on the HDR run above.
  The region tests' reference now applies the default tone map instead, so
  those three keep running on an HDR desktop; and
  `test_an_hdr_frame_is_refused_without_a_tone_map` checks the NV12/P010
  refusal on the live surface, which the YUV file used to list as not
  verifiable. `test_preprocess_cache.py`'s fixture skips before the
  preprocessor runs, with the frame released: the refusal escaping with it
  held had made all five of that file's tests fail, four of them only
  because the next frame could not be acquired.
- **Still failing on that HDR run, and not a skip**:
  `test_planner_live.py::test_calibration_measures_both_backends_and_auto_follows_it`
  (both backends "delivered 14 timed frames in 1.5 s" at 4K). It failed the
  same way without this change; it is about timing at that size, not about
  HDR references.
- **Intermittent on the HDR desktop**:
  `test_gpu_converter_capture_order.py::test_the_motion_source_actually_moves`,
  2 failures in 5 runs on its own ("assert 2 >= 3": too few of five
  consecutive crops differed). It can only run on an HDR desktop now that the
  converter tone-maps by default; before, the converter refused the frame.
  The stale-read test it guards passed every time. Not yet explained.
- **The release tree on the HDR desktop** (main at 2.7.2 with these changes,
  native 0.4.0 built from it, 2026-11-12): 2304 passed, 90 skipped, and the
  two above failed.
- **On the HDR desktop with these skips**, the edited test files ran 107
  passed and 71 skipped -- the 46 above, by name -- with the WGC exit crash
  fixed below as the only failure. On SDR the whole suite passed (2368
  passed, 24 skipped).
- **The panel run the 2.7.0 entry waited for.** On an Intel Core Ultra 5 226V
  (Arc 130V) driving a Samsung TU7100 4K TV, HDR on, SDR white 240 nits,
  Desktop Duplication handing back FP16 scRGB: `tests/test_gpu_converter_hdr.py`
  passed, and `clip` matched `grab()` on 100% of pixels (max difference 0).
  Over 45 s of HDR video, 9 of 12 sampled frames had highlights above SDR
  white (to 3,460 nits, up to 42% of a frame); in every frame `auto` matched
  `tests/test_tone_map.py`'s float32 transcription of the shader to within one
  code, at least 99.9999% exact, highlights included, and kept hue where `clip`
  did not -- a bright blue `clip` returned as cyan (0, 255, 255) came back
  azure (0, 145, 255). Colours outside sRGB's gamut (negative scRGB channels)
  are clamped per channel by both maps, as `grab()` clamps them.
  **Not covered by that run:** WGC, NV12's tone map, `start()` across an HDR
  toggle, other SDR white levels, non-Intel GPUs, and a desktop that
  duplicates as 10-bit `R10G10B10A2`. The README says so.
- **The TV first reported no HDR at all**: 4K at 30 Hz, a 297 MHz pixel clock,
  HDMI 1.4 bandwidth. Samsung TVs keep each HDMI port in that mode until
  "Input Signal Plus" is turned on for it; with it on, the link came up at
  594 MHz, 4K 60 Hz, and Windows offered HDR. The README's HDR section notes it.

### Fixed — a WGC camera open at exit could still crash the process

- **`GraphicsCapture.dll` is pinned once a WGC session has loaded it**
  (`core/wgc.py`, `_pin_graphics_capture`), so it stays mapped until the
  process ends. The atexit hook that closes open sessions and `close()`'s
  wait for WGC's teardown narrowed the crash but did not end it:
  WGC finishes a session on its own threads, comtypes' `CoUninitialize` at
  exit unloads in-process WinRT servers, and work WGC still had queued then
  ran in an unmapped DLL. Every crash Windows recorded (Event 1000) faulted
  in `GraphicsCapture.dll_unloaded` at one offset, 0x1106c, code
  `0xC0000005`. Measured on the HDR desktop above, 120 fresh processes per
  case: a camera left open after one `grab()` crashed 6 times and one left
  open before its first frame 74 times; a camera released before exit, 0.
  With the DLL pinned -- first by the test script, then by the library --
  0 and 0, and Windows logged no crash. A failed pin is logged at debug
  level, not raised.
- **The live test now covers the case that crashed most.**
  `test_an_open_wgc_camera_does_not_crash_interpreter_exit` runs with and
  without a grab; three runs of the no-grab case caught the old behaviour
  with about 95% probability where the grab case caught it about 15% of the
  time -- which is why it had looked like a rare flake (3 of about 16 HDR
  runs). Three headless tests pin it down in `tests/test_wgc_backend.py`;
  without the pin call two of them fail.
- **Rust callers get the same pin** (native 0.4.0). The remote-support
  helper drives `WgcSession` from Rust, without Python's atexit hook or the
  Python pin, so a helper exiting with a session tearing down could meet the
  same crash. `rapidshot_core::wgc::pin_graphics_capture()` makes the same
  `GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, "GraphicsCapture.dll")`
  call, once, and `WgcSession::new` calls it as soon as capture has started;
  `graphics_capture_is_pinned_once_it_is_loaded` tests it. `cargo fmt
  --check`, `cargo clippy --release -- -D warnings`, `cargo clippy
  --all-targets -- -D warnings` and `cargo test --lib` (70 core, 1 binding)
  pass. Measured on the same machine with the **Python pin disabled**, so
  only the native one could act, a camera left open at exit: with the Rust
  pin, 0 crashes in 120 processes before a first frame and 0 in 60 after
  one, and the DLL stayed mapped through 64 `FreeLibrary` calls; the same
  build with the call removed, 85 crashes in 120, all at
  `GraphicsCapture.dll_unloaded` +0x1106c, and the DLL unloaded. The Python
  pin stays either way: it covers extensions built without this.

### Added — NV12 from an HDR desktop, tone-mapped for an encoder

- **`GpuConverter(pixel_format="nv12", tone_map="clip" | "auto")`** turns an
  HDR desktop's linear scRGB into the SDR picture `grab()` returns, then
  BT.709 NV12, in the same dispatch. NV12 is 8-bit SDR for an encoder, so a
  tone map to sRGB is exactly the decision it needed; it was refused only
  because none had been made. **P010 still refuses a tone map** - a 10-bit
  input is where HDR10 (PQ + BT.2020) belongs, which is not built - and NV12
  without one still refuses linear light. Needs native 0.4.0, checked where it
  is asked for rather than as an install floor. In Rust, `Converter12` takes a
  `ToneMap` with `OutputFormat::Nv12` / `Nv12Texture`. Checked on WARP against
  a reference worked out in the test (Y and chroma codes within one), with the
  old shader line as the negative control.
- **Not yet run on an HDR panel.** The kit that does it, against colours drawn
  on the display on purpose, is `kits/rapidshot-hdr-tv-2026-11-11`
  (`kit/rapidshot_hdr_check.py`). The README's HDR limitation stands until it
  passes.

### Changed — the native crate is two crates

- **`rapidshot-core` holds the implementation, `rapidshot-native` is the Python
  binding over it.** Capture, conversion and transfer have no pyo3 in them now,
  so a Rust program -- the remote-support helper -- links the same code the
  package wraps. The kernels and probes that mixed Python in return plain
  results; their Python signatures, messages and dict keys are unchanged.

### Added — Desktop Duplication in Rust (opt-in)

- **`native/core/src/duplicator.rs` is a behaviour-for-behaviour port of
  `core/duplicator.py`**, with the desktop-access diagnosis (`desktop.rs`) that
  tells a locked screen or UAC prompt from protected content. Its header lists
  the nine behaviours it keeps. `RAPIDSHOT_DUPLICATOR=native` makes
  `ScreenCapture` duplicate through it (`core/native_duplicator.py`); the
  Python class stays the default, and whether the native one replaces it is
  undecided -- doing so would make the native wheel necessary for a plain
  screenshot. With the switch on, the whole suite passes (2318 passed, 46
  skipped, against 2319 and 45 without it on the same machine; the difference
  is a screen-dependent skip). COM errors read the way windows-rs renders them
  rather than comtypes' tuple; classes and HRESULTs are the same.
- **The duplicator holds at most 512 notes between two `take_log` calls**
  (`LOG_CAPACITY`). A frame writes two or three, and the remote-support helper
  never drained them, so its memory grew about 1 MB a minute: measured by
  driving the duplicator without draining, 15,644 notes and 2.4 MB of private
  memory in one minute at ~100 frames a second. Past the cap the oldest go and
  `take_log` leads with a warning naming how many. The Python adapter drains
  after every call, so nothing it logs changes.
- **`DuplicateOutput1` is called with the calling thread per-monitor DPI
  aware, and the thread's own setting is put back after.** It answers
  `DXGI_ERROR_UNSUPPORTED` (0x887A0004) to anything less: measured on an
  Intel UHD (7d67) PC, an unaware or system-aware process was refused every
  time, per-monitor v1 and v2 accepted, and so was a thread-only v2 context
  in an otherwise unaware process. The remote-support helper is unaware, so
  every helper had silently been on legacy `DuplicateOutput`, which offers no
  10-bit or HDR formats. Raising the thread rather than the process leaves the
  caller's coordinates alone. When the call is still refused, the warning says
  whether DPI awareness can be the reason. The Python `Duplicator` does the
  same (`_PerMonitorDpiForThisThread`), with the same messages: it relied on
  the process-wide per-monitor request in `core/output.py`, so a host that had
  fixed a different awareness first got the legacy path there too.
  `tests/test_duplicate_output1_dpi.py` makes its own thread DPI unaware and
  checks both against a fake that refuses as Windows does and on the real
  screen.
  **It had a side effect on Rust callers, found the same day.** Legacy
  `DuplicateOutput` from an unaware process succeeds and *Windows makes the
  whole process per-monitor aware*, then records `HIGHDPIAWARE` for that exe
  under `AppCompatFlags\Layers` so later runs start aware (measured with a
  probe at 125%: unaware 1536x864 before, aware 1920x1080 on the next run;
  `DuplicateOutput1` from an unaware thread does neither). The old fallback
  was therefore quietly fixing every unaware caller's desktop coordinates.
  With the thread raised only for the call, that stops, and an unaware Rust
  caller that sizes from `DXGI_OUTPUT_DESC.DesktopCoordinates` gets the scaled
  size while the texture is physical: the remote helper's converter route
  then encoded black frames. Python is unaffected (`core/output.py` asks for
  per-monitor awareness first, and `python.exe`'s manifest already has it).
  A Rust caller must make its own process per-monitor aware; the helper now
  does.
- **A duplicator error says when it is a desktop switch** (`DupError::desktop_switch`).
  Lock, sign-in, UAC and Ctrl+Alt+Del end a duplication with a different
  HRESULT each time -- access lost, the abandoned keyed mutex, `INVALID_CALL`,
  `E_ACCESSDENIED` were all seen on real PCs -- so the class could not tell a
  switch to follow from a fault to report, and a caller had to treat every
  error as "start again". Any error but a device error now carries the thread's
  desktop and the input desktop when the two differ as it happens. `kind` is
  unchanged, so the Python exception is too; the field is for Rust callers.
- **Following the input desktop is in core**: `desktop::attach_thread_to_input_desktop`,
  `desktop_switch`, `thread_desktop_name`, `input_desktop_name`. It was a copy
  in the remote-support helper, which also kept every desktop handle it ever
  opened; core closes the previous one once the thread has moved off it.
  Tested by moving a test thread onto a desktop of its own, which any user may
  create: the switch is seen, the thread follows back, and a `Duplicator`
  started there reports the switch. Three mutations (never noting a switch,
  noting device errors, `new` not noting) each fail a test.

### Added — NV12 as a texture, by two routes

- **`OutputFormat::Nv12Texture`**: the converter's left-sited NV12, written into
  a real `DXGI_FORMAT_NV12` texture that D3D11 owns on the source texture's
  device -- where a hardware encoder reads -- instead of a buffer. Same bytes as
  `Nv12` (pinned by a test). Refused clearly on a GPU without typed UAV writes
  to NV12. Not exposed to Python yet.
- **`video_processor.rs`**: the same conversion through the GPU's fixed-function
  video processor, one blit from the desktop surface, crop and scale included.
- **`nv12_routes`** (a binary in the core crate) measures the two on one held
  frame. On an Intel Core Ultra 5 235's integrated GPU at 1920x1080, median /
  p95 submit-to-done: converter 1.08 / 1.29 ms including the copy into the
  shareable texture its input needs (0.62 / 0.80 without it), video processor
  2.08 / 2.20 ms; cropped and scaled to 1280x720, 0.90 / 1.10 (0.40 / 0.57)
  against 0.64 / 1.81 ms with one 22 ms outlier. Against an exact reference the
  converter is 100% exact; the video processor's luma is exact and 97.8% of its
  chroma, up to 37 codes off at coloured edges, though the driver reports
  support for the BT.709 limited left-sited conversion asked for. One machine,
  wall time not GPU-engine time, no power measurement.

### Driver behaviour found on the way (Intel, 2026-11-03)

- Recording a copy of a planar NV12 texture on a D3D12 **compute** command list
  crashed the process, so the texture readback uses a copy queue of its own.
- Opening a **D3D12-made** NV12 texture on D3D11 (`OpenSharedResource1`)
  crashed the process; D3D11 makes the texture and D3D12 opens it instead,
  which is also the direction the converter already used for its input.

### Fixed — Rust core tests


- **The Rust core tests no longer crash in parallel.** The access violation
  (0xC0000005, about one run in ten) is inside WARP's shader JIT
  (`D3D10Warp!FeCleanup::Pass1`): the `converter12` WARP tests compiled compute
  pipelines on several D3D12 WARP devices at once, which WARP does not survive.
  It showed where Desktop Duplication fails, because the duplicator tests then
  stop holding the machine and the WARP tests overlap; reproduced on Intel by
  running the suite on a desktop that is not the input one (3 crashes in 30),
  and gone with the WARP tests taking turns (0 in 60, none under a debugger).
  The library itself does not serialise WARP, so two converters on two threads
  of a GPU-less machine could still meet it.

### Tests

- **`test_the_transcription_matches_the_shader_text` runs again.** It read
  `native/src/converter12.rs`, which the crate split moved to
  `native/core/src/converter12.rs`, and skipped whenever that file was absent
  -- so since the split it skipped everywhere ("native source not in this
  checkout"), and nothing checked that `tests/test_tone_map.py`'s float32
  transcription of `to_display()` is still the shader's. It reads the new path,
  and skips only where there is no `native/` directory at all (an sdist); with
  the source present and the shader gone it fails, naming the path. The
  transcription still matches: all 33 tests in the file pass.

## [2.7.2] - 2026-11-12: Hybrid laptops that refuse screen capture now say why, and how to fix it

The Python package only: `rapidshot-native` stays at 0.3.1 on PyPI and the
install floor is unchanged. Two additions in this source need native 0.4.0,
which ships with 2.7.3, and say so when they are asked for:
`GpuConverter(pixel_format="nv12", tone_map=...)` and
`RAPIDSHOT_DUPLICATOR=native`.

### Fixed — found by the AMD test kit (ThinkPad E580, 2026-11-11)

- **A display connected to one GPU and listed under another is named, with the
  fix.** On a muxless hybrid laptop with Python on the discrete GPU, DXGI lists
  the screen under that GPU and refuses every duplication with
  `DXGI_ERROR_UNSUPPORTED` (Microsoft KB3019314); the cure is the per-app GPU
  setting. The error said the OS hybrid path was not running and pointed at the
  MUX and firmware, and `rapidshot diagnose` called the discrete GPU the one
  driving the display. `probe_topology()` now compares the adapter GDI says
  each display is connected to (PCI vendor and device) with the one DXGI lists
  it under (`GpuTopology.render_offloads`); where they differ, the error,
  `describe()` and `diagnose()` name both GPUs and the interpreter to set in
  Settings > System > Display > Graphics. Where they cannot be compared the
  hybrid text still applies, now with the GPU setting as its first check.
- **Desktop Duplication asks for `DuplicateOutput1` with the calling thread
  per-monitor DPI aware.** Windows answers `DXGI_ERROR_UNSUPPORTED` to an
  unaware or system-aware caller, and the duplicator then fell back to legacy
  `DuplicateOutput`, which offers no 10-bit or HDR formats. RapidShot relied
  on the process-wide per-monitor request in `core/output.py`, so a host that
  had fixed a different awareness first got the legacy path. The thread is
  raised only for the call and its own setting put back
  (`_PerMonitorDpiForThisThread`), so the host's coordinates are untouched,
  and a refusal that persists says whether DPI awareness can be the reason.
  Measured on an Intel UHD (7d67) PC; `tests/test_duplicate_output1_dpi.py`
  makes its own thread DPI unaware and checks it against a fake that refuses as
  Windows does and against the real screen.

- **Tests that need Desktop Duplication skip where the machine refuses it**,
  instead of failing. `create()` falls back to Windows.Graphics.Capture there,
  so those tests drove WGC. Python: a `desktop_duplication` fixture asks a child
  process once per session and skips on a refusal only. Rust: the four
  duplicator tests return with a note on `DXGI_ERROR_UNSUPPORTED` only; any
  other error still fails.

### Measured — three PCs, four configurations

- **`rapidshot benchmark --full` on three PCs**, RapidShot 2.7.1 with a
  pre-release `rapidshot-native` 0.4.0 build whose additions none of the
  measured paths use: Machine A (Core Ultra 5 235, Intel graphics, 1080p
  100 Hz), a Lunar Lake laptop (Core Ultra 5 226V, Arc 130V, 1200p 60 Hz) and
  Machine B (i9-14900HX, RTX 4060, 2560x1600 165 Hz) in both MUX modes.
  `GpuConverter` delivered the freshest pixels on all four, 8.4-14.8 ms
  younger than DXcam's, at 4-14% of its CPU per frame and the panel's full
  refresh rate; `grab()` beat DXcam's default backend on frames, pixel age
  and CPU on all four. The reports are in `benchmarks/` and the tables in the
  README.
- **The README is rewritten around those measurements.** It no longer says
  DXcam wins the frame-rate column: that came from a 2.1-2.4 capture-only loop
  (`docs/BENCHMARKS.md`, kept as history), and the 2.7 harness shows the
  opposite on every machine. Where DXcam still leads -- `grab()` holds 20-70 MB
  more than DXcam because it keeps converted output buffers -- it says so.
- **Machine A's run had background load**: other programs used more than 15%
  of the CPU in 10 of 35 timed cases (median 22.9%), and a first run the same
  morning was discarded at a median 27% with all 35 flagged. The other three
  configurations had none.

### Tests

- **`test_duplication_get_desc_declares_its_parameter` failed under comtypes
  1.5.0**, which keeps a method's argument types as a tuple where 1.4 kept a
  list. The declaration was right in both; the test compared the container. It
  compares the types now, and passes under 1.4.17 and 1.5.0. `comtypes>=1.1.0`
  is unpinned, so every fresh install, CI's included, gets 1.5.0.

- **`test_cleanup_failures_after_a_bad_stage_surface_still_surface_the_cause`
  counted another test's stage surface.** A camera from an earlier test
  finalised mid-test released its surface through the patched `release`,
  used up the "ordinary teardown" and made the cleanup's error reach the
  caller instead of the build failure. Seen once, on the RTX laptop in Optimus.
  It now counts only the camera's own surface, as its duplicator check
  already did.

### Release tooling

- **A release can be titled from its changelog heading.**
  `## [x.y.z] - YYYY-MM-DD: Title` names the GitHub Release
  "RapidShot vx.y.z: Title"; without a title it stays "RapidShot vx.y.z".

## [2.7.1] - 2026-11-03

### Changed

- **NV12 and P010 output bytes change: chroma is now left-sited.** H.264 and
  HEVC read 4:2:0 chroma as left-sited unless the stream says otherwise
  (`chroma_sample_loc_type` 0, MPEG-2 style): on the even luma column
  horizontally, between the two rows vertically. `GpuConverter` averaged each
  2x2 block instead, which is centre-sited, so an encoder fed its output placed
  colour half a pixel to the right of where it belongs -- visible as a fringe
  on coloured edges and text. Each chroma sample is now a `[1 2 1] / 4` filter
  centred on its even column (the column left of 0 repeats column 0), averaged
  over the two rows. The luma plane is unchanged; the chroma plane of every
  NV12/P010 frame differs from 2.7.0's. Anything comparing those frames byte
  for byte across versions will see the difference.
- **`rapidshot-native` floor raised to 0.3.1**, which carries the shader
  change. A 0.3.0 build exports the same `GpuConverter12`, so the symbol table
  could not tell the two apart: `native._BEHAVIOUR_SINCE` now records behaviour
  by the version that introduced it, and an NV12/P010 converter on an older
  extension is refused with the version it needs (`native.require_behaviour`)
  rather than quietly writing centre-sited chroma.

### Tests

- The CPU reference in `tests/test_gpu_converter_yuv.py` is left-sited, and the
  decode check filters luma the same way before comparing. A new test,
  `test_chroma_is_left_sited`, names the siting: on a frame where the two
  differ, the chroma plane must match the left-sited reference and not the
  centre-sited one. Run against 0.3.0's centre-sited kernel, 16 of the file's
  tests fail; against 0.3.1 they pass.
- `test_the_native_floor_is_stated_consistently` floors at the newest entry of
  either table.
- `test_matrix_and_range_options_match_reference[True-bt709]` failed on a screen
  with a lot of pure colour, with every code still within one. In full range a
  saturated colour has Cb or Cr of exactly +-0.5, so `128 +- 127.5` is a
  rounding tie the GPU's float32 may break either way, and the 99%-exact rule
  counted those. Ties (within 1e-4 of a code of .5) are now held to the
  one-code bound and left out of the exact count; a chroma plane deliberately
  off by one still fails. This was in 2.7.0 too, and only showed with that
  kind of screen.
- `test_the_key_changes_with_what_a_measurement_depends_on` set the native
  version to "0.3.0" to prove the planner's key changes with it, which made it
  fail against the 0.3.0 extension itself. It uses a version no build reports.

## [2.7.0] - 2026-11-03

### Added — capture sources (ROADMAP § 7.3)

- **`rapidshot.Monitor`, `Window` and `Region` name what to capture, apart
  from how.** `rapidshot.create(source=...)` takes one; every 2.6 call without
  it behaves exactly as before. `Monitor(index)` counts displays across all
  adapters, and `Monitor()` is the primary display wherever it is -- where
  `output_idx=None` only ever searched adapter 0. `Region(left, top, right,
  bottom)` is in virtual-desktop coordinates and resolves to the one display
  containing it; a rectangle that spans two displays or runs off the desktop is
  refused with the reason. `Window(handle)` or `Window.find(title)` captures a
  single window (below).
- **`backend="auto" | "dxgi" | "wgc"` on `create()`.** For a window, `"auto"`
  is Windows.Graphics.Capture, the only backend that can capture one; for a
  display it is the planner's measured choice (below). The camera reports its
  choice as `camera.backend` and every frame as `frame.backend`, alongside
  `camera.source` / `frame.source`.
- **`rapidshot.core.backend.CaptureBackend` and `SourceGeometry`** write down
  what `ScreenCapture` relies on from Desktop Duplication -- the acquire and
  release lifetime, the errors that trigger a rebuild, frame identity, and
  which metadata may be `None` -- so a second backend has a contract to meet.
  `Duplicator` and `Output` are checked against them.
- **The DXcam shim understands DXcam's `backend`.** `"winrt"` maps to `"wgc"`,
  and a DXcam caller who names no backend gets DXcam's default, `"dxgi"`.

### Added — HDR tone map in `GpuConverter`

- **`GpuConverter(tone_map="clip" | "auto")` turns an HDR desktop's linear
  scRGB into sRGB inside the existing single dispatch**, so an HDR frame no
  longer needs `allow_linear=True` or a trip through `grab()`. `"clip"` is
  exactly what `grab()` does -- divide by the display's SDR white, clip, apply
  the sRGB curve. `"auto"` is identical for every pixel at or below SDR white
  and, above it, scales the whole pixel by its brightest channel, so a bright
  highlight keeps its hue instead of clipping toward yellow or white. Neither
  darkens SDR white, which a highlight-preserving curve such as Reinhard or
  BT.2390 would have to. The conversion runs before resizing, so bilinear
  filtering averages linear light.
- **Decided per frame, from `frame.color_space`**, so SDR frames through the
  same converter are untouched and one converter survives an HDR toggle. The
  default, `tone_map="none"`, keeps 2.6's behaviour: linear input is refused
  unless `allow_linear=True` passes it through. NV12/P010 still refuse linear
  input, and a tone map is refused together with `pixel_format` or
  `allow_linear`, on an 8-bit surface, or with an SDR white that is not
  positive. An extension too old to tone map is refused when the converter is
  built, not on the first HDR frame.
- **Checked against `core/hdr.py`, not yet on an HDR panel.** On WARP every
  FP16 bit pattern and every 10-bit code comes out of the real shader as the
  byte `hdr.py` computes, and the tests fail if the sRGB exponent moves from
  2.4 to 2.39. The live comparisons against `grab()` skip unless the desktop
  is HDR. `"auto"` becomes the default only after that run.

### Added — the capture planner

- **`rapidshot.plan(source, consumer=None, size=None, calibrate=False)`**
  says how a source would be captured on this machine and why: the backend,
  the evidence behind it, the capture adapter, which adapter the consumer is
  on, whether frames must cross between them, where preprocessing belongs,
  and whether the display is HDR. `print()` the result, or run
  `python -m rapidshot plan [--calibrate] [--monitor N | --window TITLE]
  [--consumer cpu|torch|cupy]`.
- **The choice is measured, not assumed.** `calibrate=True` times every
  backend this process can run against the benchmark's own test source --
  pixel age from `Present()` to the caller, frames delivered, CPU per frame --
  and picks the freshest. Within 1 ms of pixel age (the run-to-run spread) the
  one delivering more frames wins, and within 3% of frames too, the cheaper
  one. The reason printed names the criterion that decided, and only that one.
- **It measures at the size the camera captures.** The answer depends on it:
  on Machine B, reading the whole 2560x1600 display back, Desktop Duplication
  was 2.4 ms fresher with 12 more frames a second, while cropped to a small
  region the two were level and WGC came out 0.4 ms ahead (twice each). A
  `Monitor` is calibrated at full size and a `Region` at its own, each with
  its own cached answer; a capture too small to carry the test source's
  frame-ID marker (384x16) cannot be calibrated and says so.
- **`create(source=..., backend="auto")` follows a cached measurement.**
  Results are kept in `%LOCALAPPDATA%\rapidshot\plans.json` (or
  `$RAPIDSHOT_PLAN_CACHE`), keyed on the adapters and their drivers, the
  display mode, the adapter driving the display, the power source (AC or
  battery) and the RapidShot and rapidshot-native versions, so an upgrade, a
  MUX switch or unplugging the charger has no cached answer until it is
  measured again. Nothing is measured
  implicitly. Without a measurement a display uses Desktop Duplication, and
  falls back to WGC only when every adapter refuses duplication -- the case
  WGC exists to cover, said in a warning rather than done silently. A call
  that names no `source` keeps its 2.6 behaviour whatever has been measured.
- The frame-ID marker decoder, present-log reader and percentiles that both
  the benchmark and the planner measure with moved to
  `rapidshot/util/pixel_age.py`; `_bench.benchmark_contract` re-exports them
  under the same names.
- **A plan says what it measured.** Calibration times `grab()` into NumPy at
  the capture size, from the test source's `Present()`; the printed plan says
  exactly that, and for a `torch` or `cupy` consumer adds that the GPU path
  (`grab_frame()` and `GpuConverter`) was not timed.

### Added — Windows.Graphics.Capture (`rapidshot-native` 0.3.0)

- **Window capture, and WGC for displays.** `create(source=Window(hwnd))`
  captures one window wherever it is, at its own size and in its displayed
  orientation; `create(source=Monitor(i), backend="wgc")` captures a display
  through WGC instead of Desktop Duplication, and the two can run on one
  display at once. Everything downstream is unchanged: `grab()`, `shot()`,
  `start()`, `grab_frame()`, `GpuConverter`, `TensorStream` and the
  cross-adapter transfer all take WGC frames as they take DDA ones. Requires
  `rapidshot-native` >= 0.3.0, so the `native` and `all` extras now floor
  there.
- **Built on measurements, not defaults** (Machine B, 2026-10-22; the numbers
  are in `native/src/wgc.rs`):
  - WGC's thread takes every frame from the pool as it arrives and keeps only
    the newest, and the pool has three buffers. A frame left in the pool holds
    a buffer, and with every buffer held WGC drops new frames for good: with
    two buffers and frames taken only on request, a window changed three times
    between grabs came back showing its second state and stayed there.
  - Each frame is copied into one RapidShot-owned shareable texture and the WGC
    frame goes straight back to its pool. Reading WGC's own surface directly
    was only safe while the frame stayed open -- WGC rewrote it within 40 ms of
    `Close()` -- and holding frames open to cover a consumer delivered older
    frames (+25 ms at a 30 ms hold). The copy costs 0.75 ms of GPU time at
    2560x1600. One texture rather than a ring keeps its address, so a
    `GpuConverter` does not reopen it every frame.
  - D3D12 readers of that copy are ordered behind it with the existing
    capture-order fence; without it, 7 reads in 150 returned the previous
    frame. `GpuConverter` output on a WGC frame matches an independent D3D11
    readback in the live tests.
  - `MinUpdateInterval` is set to 1 ms: WGC's default held a 165 Hz display
    to 55 fps.
  - A frame's time (`frame.timestamp_qpc`, and so `age_ms`) is the QPC at
    which it arrived from the compositor, read on WGC's thread -- not when
    the caller acquired it, which made a frame that waited look fresher.
    WGC's `SystemRelativeTime` lands 3.4 ms *after* acquisition and is not a
    capture time.
  - Each capture item is created once per display or window and reused:
    every `GraphicsCaptureItem` from `CreateForMonitor` keeps one handle
    Windows never returns, about 2.2 handles per camera before. Cached items
    are checked for liveness, capped at 64 and released at exit; handles were
    flat over 1018 create/destroy cycles, as was GPU memory by
    `QueryVideoMemoryInfo` for both backends.
  - `close()` waits, at most 1 s, until WGC's own threads have let go of the
    capture device: its reference count rises after `Close()` and settles
    2-6 ms later, and a process that exited inside that window crashed (7-10
    runs in 10 with a camera still open at exit). It now waits for ten
    settled 1 ms samples in a row, because the count does not fall in one
    step.
  - A setting this Windows build refuses -- `MinUpdateInterval` before
    Windows 11 24H2, the border toggle, cursor capture -- is a logged warning
    that names what happens instead, not a debug line.
  - The cursor is not drawn into the image, matching Desktop Duplication, and
    the capture border is off. An HDR display is captured as linear FP16, as
    Desktop Duplication delivers it, so the CPU paths convert it and
    `GpuConverter` sees `frame.color_space == "scrgb"`.
- **A window's life is part of the contract.** Resized: the camera rebuilds
  at the new size (`generation` increments). Minimised: each grab waits its
  timeout and returns None, without spinning. Closed: capture stops with
  `RapidShotSourceClosedError` in `last_capture_error` instead of entering the
  re-init loop -- WGC's `Closed` event needs a message pump a capture thread
  does not run, so closure is detected from the window itself.
- Not reported by WGC, and so `None` on its frames rather than guessed:
  `dirty_rects`, `move_rects` and the cursor shape.

### Added — benchmark

- **`rapidshot benchmark` measures RapidShot through WGC**: `rapidshot-wgc`
  (the display) and `rapidshot-wgc-window` (the test source's own window,
  which covers it -- a per-window capture with the same marker and tensor
  contract). Both are CPU paths, so they run with or without CuPy, and they
  are skipped, with the fix named, without `rapidshot-native >= 0.3.0`.
  `CPU_PATHS` is now spelled out instead of sliced from `PATHS`, which would
  have shifted silently with every inserted path.

### Added — measuring memory, and examples

- **`rapidshot.util.gpu_memory.process_gpu_memory_mb()`** reads this
  process's GPU memory from `IDXGIAdapter3::QueryVideoMemoryInfo`, summed over
  adapters -- the number to watch instead of Task Manager's (Documented,
  below).
- **`examples/window_to_numpy.py` and `examples/window_to_tensor.py`**: one
  window into NumPy, and one window into a 640x640 FP16 tensor on the GPU,
  each reporting resize, minimise and close as they happen.

### Changed

- **The `native` and `all` extras require `rapidshot-native>=0.3.0`**, the
  first version with the Windows.Graphics.Capture session.
- **`camera.generation` now counts every rebuild of the capture resources.**
  The output-change path -- a display mode change, access loss in `shot()`,
  `start(delay=...)` -- rebuilt the duplicator without counting it, so a
  consumer comparing `Frame.generation` against the camera missed exactly the
  rebuilds most likely to change size, rotation or format.

### Fixed

- **The grab that performs a rebuild captured at the old size.** `grab()` and
  the capture thread read the camera's region *before* `_grab` ran a pending
  rebuild, so the first frame after a resolution change -- or now a resized
  window -- was cropped to the region of the old size, or ran past the edge of
  a smaller one. A still window sends no second frame, so that crop was all a
  caller got. The default region is now resolved after any rebuild.

### Fixed — `rapidshot-native`

- **Every D3D12 resource barrier leaked a reference.** The `transition`
  helpers in the converter, the preprocessor and the cross-adapter transfer
  built each barrier from `resource.clone()` inside a `ManuallyDrop` that was
  never dropped, and the converter and preprocessor did the same with the root
  signature in their pipeline description. They now borrow the pointer, as
  windows-rs's own D3D12 samples do.

### Documented

- **`GpuConverter` does not leak GPU memory; Windows' per-process counter
  says it does.** A 30-minute soak on Machine B saw a process's shared GPU
  memory grow 15.6 MiB -- one 2560x1600 BGRA surface -- for every converter
  that processed a frame (+5.4 GB/h), surviving `close()`, camera release and
  `clean_up()`. An earlier draft of this entry called that a leak. It is
  accounting. Windows charges a process the full size of a shared resource
  each time the process opens it, through D3D12 `OpenSharedHandle` or D3D11
  `OpenSharedResource1` alike, and does not take the charge back when the
  opening is released. Every converter opens the captured surface once. A
  standalone probe, run beneath RapidShot on Intel and NVIDIA adapters,
  reproduced it with nothing but open and release. 2,000 opens of the desktop
  surface drove the counter to about 30 GB while adapter-wide GPU memory,
  DXGI's own per-process usage (`QueryVideoMemoryInfo`), available RAM,
  commit, kernel pool and handles all stayed flat. A 256 MiB texture opened
  four times and then freed charged 1 GB and returned 256 MiB to the counter,
  while the adapter got all of it back. The counter is the one behind Task
  Manager's per-process "Shared GPU memory" and
  `\GPU Process Memory(*)\Shared Usage` (dedicated on a discrete GPU); the
  README's Known limitations now say so.

### Fixed — benchmark harness

- **A wrapped event log is not a hardware error.** The WHEA guard compared the
  count of WHEA records as well as the newest, so the System log dropping its
  oldest record (132 -> 131, newest unchanged) stopped a Machine B pass with no
  fault at all. A lower count with the same newest record now moves the
  baseline; a new record still stops the run.

## [2.6.3] - 2026-09-30

### Fixed

- **A dropped `GpuConverter` leaked its GPU memory.** The converter and its
  `GpuTensor` referred to each other, as did the tensor and its cached CUDA
  import, so dropping them left a loop only the cyclic garbage collector could
  free -- on whichever thread ran it. The native converter may only be dropped
  on the thread that created it, so from any other thread PyO3 refused the
  drop, printed an unraisable `RuntimeError: ... is unsendable, but is being
  dropped on another thread`, and skipped the destructor: the D3D12 resources
  leaked. Reproduced every time on an Intel desktop, and unprompted on a
  `start()` capture thread. The loops are gone -- the tensor keeps its
  converter alive, the converter holds the tensor weakly and caches the CUDA
  import itself -- so the last owner to let go (converter, tensor, or a CuPy or
  Torch array over it) frees everything at once on its own thread.
  `GpuConverter.close()`, or `with GpuConverter(...) as converter:`, releases it
  explicitly.
- **On an HDR desktop, `grab()` and `start()` returned black frames.** With
  Windows HDR on, the desktop duplicates as linear scRGB in FP16 or
  R10G10B10A2, and the CPU paths copied it into an 8-bit BGRA staging texture:
  a copy between those formats fails without an error and left zeros. The
  staging surface now follows the captured format and converts to 8-bit sRGB
  the way OBS and RustDesk do -- divide by the display's SDR white level, clip,
  apply the sRGB curve -- through lookup tables, so SDR content on an HDR
  desktop comes back as the bytes it was drawn with and anything brighter than
  SDR white clips to white. The SDR white level is read from the display and
  refreshed about once a second; an ordinary BGRA8 desktop never asks.
  Checked on the HDR test desktop: `grab()` no longer black, and capture
  recovers across HDR switched off and back on mid-stream.
- **A capture clipped at 80 nits says so.** Where the desktop duplicates as
  R10G10B10A2 while HDR is on -- an Intel Comet Lake desktop did, a platform
  Microsoft lists as lacking full HDR support -- everything above 80 nits,
  SDR white included, is clipped before RapidShot sees it. The first such frame
  raises `rapidshot.HdrClippedWarning`, once per camera, naming the cause
  instead of passing flat whites off as exact -- a warning rather than only a
  log record, since the library's logger has only a `NullHandler` and the
  HDR test desktop, with logging unconfigured, never saw the record.
- **`GpuConverter` no longer turns HDR input into wrong numbers.** Its tensors
  treated linear scRGB as sRGB-encoded, and NV12/P010 put a 10-bit HDR surface
  through the Y'CbCr matrix with no error. A frame from an HDR desktop is now
  refused with the reason; `allow_linear=True` passes scRGB through for float
  output, and YUV refuses it regardless.

### Added

- **Frames say what they hold.** `Frame.pixel_format`, `dxgi_format`, `hdr`,
  `sdr_white_nits` and `color_space` (`"srgb"`, or `"scrgb"` for linear light
  from an HDR desktop) on every `grab_frame()` frame.

### Added — `rapidshot benchmark`

- **Pixel age without CUDA.** Every published row finishes the (1, 3, 640, 640)
  FP16 tensor on CUDA, so a machine without an NVIDIA GPU measured nothing.
  Without CuPy the benchmark now runs the harness's new `no-cuda` category: the
  same tensor, finished in system memory for mss, DXcam and `grab()`, and on
  the capture GPU for `GpuConverter`, whose `process()` returns once its D3D12
  fence has signalled; its frame ID is read from a 24 kB marker crop, timed.
  These rows get a table of their own, labelled by where each tensor ends, and
  are not comparable with the CUDA table. The call-duration harness still ends
  on CUDA and is skipped. Prototyped and verified on an Intel Core Ultra 5 235
  desktop with no CUDA: every path within 1 RGB8 level of the reference. Its
  five-pass run before release put `GpuConverter` at 43.5 ms p50 and 0.6 ms of
  CPU per frame, against 53.0 ms and 9.6 ms for `grab()` and 58.1 ms and
  12.2 ms for DXcam -- one machine, until its report is filed.

### Fixed — `rapidshot benchmark`

- **A memory row measured while the test pattern had stopped now says so.**
  The test source exits on any `Present()` that is not `S_OK` -- when it is
  occluded, for one -- and nothing noticed: the libraries measured after it saw
  a still desktop. On an Intel desktop running 2.6.2, DXcam, `grab()` and
  `grab_frame()` each got one frame in eight seconds of the scroll workload
  while mss, which re-grabs regardless, reported ordinary numbers. The harness
  now counts the source's presents during every case, fails a case whose source
  exited or presented under half its rate with that reason and a request to
  rerun, restarts a source that exited so the rest of the workload is still
  measured, and keeps the source's stderr across the restart.
- **Unusable rows give their reasons.** The report printed a bare `invalid`;
  it now prints the status with the reasons the harness recorded.
- **A low frame count is no longer rejected as an arithmetic error.** The
  memory harness rounded fps to one decimal, so one frame in eight seconds
  (0.125) became 0.1 and failed the 5% throughput check -- which is what
  flagged the stalled rows above, by accident. It now keeps three decimals.
- **A test source that stops presenting is relaunched before anything is
  measured against it.** On the Intel desktop about 15% of sources launched
  after an earlier one presented 3 frames, after which the display stopped
  completing their flips: every `Present()` still returned `S_OK`, 2 s late,
  with the window visible and uncloaked, and it never recovered. First launches
  never did it (0 of 57) and the trigger is still unknown. The memory harness
  and section 7 now require 20 presents within a second of "ready" (half the
  source's rate when that is lower), relaunching up to three times and logging
  each `source-unhealthy`. On trial there it caught all four stalls that
  occurred, each on the first relaunch, and lost no case.
- **The display is held on for the run.** Left alone, as a benchmark must be,
  the display timeout turned the panel off partway, and every source launched
  after that exited occluded. `rapidshot benchmark` now asks Windows to keep
  the display on until it finishes.
- **A flagged pass says what flagged it.** Every contaminated pass got the same
  `*` and "read as fast as the test source presented, so the frame rate is a
  floor" -- on the Intel desktop, mss at 33 fps and DXcam at 84 against a
  100 fps source, where seven of the eight flagged passes were other programs
  on the CPU. The pixel-age and call-duration rows now carry the harness's
  reasons, and the report marks source-limited passes `*`, background CPU `†`
  and anything else `‡` with the reason spelled out, and says how many of a
  row's passes were flagged.
- **DXcam is compared at 0.3.0 or later.** Every DXcam since 0.1.0 needs
  Python 3.10, so on 3.9 the `dxcam>=0.0.5` floor resolved to 0.0.5, from 2022,
  without the WinRT backend the WGC row uses. The extra now asks for 0.3.0 on
  3.10 and later, and an older DXcam already installed is skipped with the
  reason rather than measured as if it were current.
- **mss is opened through `mss.MSS` where it exists.** mss 10.2 deprecates
  `mss.mss()` for removal after the 10.x series; the harnesses fall back to it
  only on older mss.
- **mss captures the primary display.** Every harness took `monitors[1]`, which
  is the first display Windows enumerates, not the primary -- on an Intel
  desktop with two, it was the secondary. mss's pixel-age verification failed
  there, and its memory rows were measured on a screen the test source was not
  drawing on. The harnesses now use the display mss marks as primary (10.2 and
  later), or the one at the desktop origin. Published mss rows are unaffected:
  they were recorded on single-display machines and passed verification.
- **The memory run keeps one test source and switches its workload.**
  Replacing the source between workloads was what stalled: on an Intel desktop
  about 15% of replacement launches presented three frames and then had every
  flip held for 2 s. With rapidshot-native 0.2.2 the memory harness switches
  the running source instead of relaunching it: 48 of 48 switches acknowledged
  in place and 0 case errors in 112 there. A source that does not acknowledge,
  as 0.2.1's does not, is replaced as before -- 36 such relaunches, 0 stalls --
  and the health check still guards every launch and switch: a first launch
  stalled once too, and was caught.
- **A source is stopped with EOF, not killed.** The memory harness terminated
  its sources; it now closes their stdin and waits, forcing them only if they
  do not exit. Sources that exited on their own were followed by 0 stalls in
  36 relaunches, against about 15% after `terminate()` -- not proven to be the
  cause, and free.
- **Reports made with the older test source say their pixel ages carry an
  offset.** See `rapidshot-native` 0.2.2 below: a report whose source queues up
  to three frames now says its absolute ages cannot be compared with one made
  with 0.2.2 or later.
- **`rapidshot[benchmark]` installs `dxcam[winrt]`**, so a fresh install has the
  DXcam (WGC) row.

### Changed — `rapidshot-native` 0.2.2 (released 2026-09-29)

- **The test source queues one frame, not three.** Pixel age is timed from just
  before `Present()`, and the source let up to three frames queue behind it, so
  each launch added its own whole-frame offset to every path at once. Confirmed
  on the Intel desktop over five passes: GpuConverter's p50 read 42, 13, 10, 27
  and 17 ms with 0.2.1's source and 22.2-22.3 ms with this one; `grab()`,
  DXcam and mss steadied the same way. Every pixel age recorded with the older
  source, including the README's tables, carries a 0-3 frame offset: compare
  within a run, and re-record with this one.
- **The test source switches workload over stdin.** A line naming a workload
  switches the pattern in place and is acknowledged on stdout; EOF, or any
  other line, still stops it, so every existing harness behaves as before.
- The extension itself is unchanged from 0.2.1.

### Documentation

- **HDR capture is described as it now works.** The README's known limitation
  says HDR desktops are converted to SDR rather than captured as HDR, that
  `GpuConverter` refuses linear input, and that platforms without full Windows
  HDR support clip at 80 nits. ROADMAP § 7.3's claim that an HDR desktop
  always duplicates as FP16 is corrected with the measurements from the first
  HDR display, an Intel Core i5-10500 (UHD 630) on an LG 4K TV.
- **The README's pixel ages carry a test-source offset**, which it now says:
  they were recorded with rapidshot-native 0.2.1's source and are to be
  re-recorded with 0.2.2's.

## [2.6.2] - 2026-09-27

### Fixed — `rapidshot benchmark`

- **Without CuPy it no longer promises paths that cannot run.** Every path,
  mss and DXcam included, ends in the same FP16 tensor on CUDA, but 2.6.1 only
  skipped the three GPU paths when CuPy was missing: `--check` listed mss,
  DXcam and `grab()`, each then failed importing CuPy, and an Intel-only
  machine reported two empty tables. Now every tensor path is skipped with the
  reason, a run that would measure nothing stops before starting and points to
  `--full`, and `--full` measures memory, HDR state and the captured format
  without the tensor harnesses. The report takes the machine's description from
  the memory run when no timing pass recorded one.
- **OpenCV is part of `rapidshot[benchmark]`.** The CPU paths resize with it
  and DXcam's default colour conversion needs it; without it the DXcam memory
  rows failed. The planner now says so instead of running them.
- **Windows 11 is reported as Windows 11**, not by its `10.0.26200` kernel
  version alone.

### Changed — benchmark harness

- **`RAPIDSHOT_BENCH_EXCLUDE_CPUS` keeps named cores out of every run.** Set to
  logical processor numbers (`0,1` or `0-1`), it is removed from the
  performance-core mask every runner pins to -- `perf_suite`, the § 7.0
  harness, memory and ingestion -- and from `--no-pin` runs too, and each
  recording's CPU policy names it. Unset, nothing changes. A malformed value
  stops the run rather than being ignored. `perf_suite --compare auto` now
  treats a baseline taken on a different core set as a different machine, so a
  run with cores withheld never gates against one taken without.

### Documentation

- **The detector table now has its hybrid half.** YOLO11n through ONNX Runtime
  CUDA, capture on the Intel iGPU, recorded 2026-09-25 against 2.6.1 and the
  `rapidshot-native` 0.2.1 wheel, all six paths verified then timed over three
  passes: `GpuConverter` + `TensorTransfer` reaches **69.5 fps with detections
  41.4 ms after `Present()` and 12.9 ms of CPU per frame, against DXcam's 45.0
  fps, 49.2 ms and 20.9 ms**. In
  `benchmarks/section7-inference-machineB-hybrid-2.6.1.json`, and in the README
  beside the discrete-only table.

### Fixed

- A capture-path test counted duplicator releases from any earlier test's
  leftover camera, so it failed when the collector happened to run mid-test.

## [2.6.1] - 2026-09-25

### Added — `rapidshot benchmark`

- **One command reproduces the README's desktop-to-model table on any
  machine.** `pip install "rapidshot[benchmark]"` then `rapidshot benchmark`
  (also `python -m rapidshot benchmark`): it finds which capture libraries are
  installed and which RapidShot paths the hardware supports, verifies each one
  produces the correct tensor, times three 8-second passes by pixel age, and
  writes a Markdown report plus a JSON file for a GitHub issue. `--check` says
  what would run and why without capturing; `--full` adds CPU per tensor and
  memory.
  Every path it does not measure is listed with the command that would enable
  it, rather than left out.
- **Capabilities beside the timings.** Every report records whether each
  display supports and has on HDR -- the Windows 11 24H2 query, which tells
  HDR apart from SDR auto colour management -- next to the DXGI format a
  capture actually received, and whether a frame can cross to a second
  adapter, flagged when the only second adapter is WARP and the copy time
  therefore says nothing about real hardware. `--full` adds memory: working
  set, what capture adds over the same process before its first frame, and
  growth as a slope, per library, on a static, a scrolling and a full-motion
  screen. Every harness recording now carries the display's advanced-colour
  state too.
- **The report is sanitised for posting.** No hostname hash, username, profile
  paths, or device instance IDs -- the first live run found the adapter device
  path carrying the same per-machine instance ID as the PnP ID, and both are
  cut to vendor, device and subsystem. GPU and driver names, laptop model,
  resolution and refresh stay, because they are what a hardware matrix needs.
- **The `benchmark` extra** installs everything the comparison needs:
  `rapidshot-native>=0.2.1` (for the test source), `psutil`, `mss` and `dxcam`.
- **The harness moved into the package**, as the private `rapidshot._bench`,
  because `benchmarks/` never reaches a wheel. Every moved module keeps a
  stand-in in `benchmarks/`, so `python benchmarks/section7.py ...` and the
  tests' `import section7` work unchanged; the stand-in *is* the moved module,
  so monkeypatching it patches what the harness uses. In a wheel the harness
  writes to `%LOCALAPPDATA%\rapidshot\benchmark` and records a content
  fingerprint instead of asking git, which in site-packages could report the
  commit of whatever project contains the environment.
- A `rapidshot` console script with `benchmark` and `diagnose` commands.

### Added — `rapidshot-native` 0.2.1

- **The wheel ships the benchmark's test source.** `latency_source.exe`, the
  controlled source that stamps a frame ID into every `Present()` so that every
  capture library is timed on one clock, was only available to someone who
  could build it with Cargo. It is now in the wheel, found through
  `rapidshot_native.latency_source_path()`, and the benchmark harnesses use it
  when no local build exists. The extension itself is unchanged from 0.2.0.
- **Recordings name the extension that ran.** Results now carry
  `native_loaded` — `rapidshot.native.build_info()`, including which route
  provided it — alongside the installed-package list, which reports the wheel
  even when an in-tree development build is what actually loads.

### Documentation

- **2.6.0's performance is now measured, and the README quotes it.** 2.6.0
  shipped claiming correctness but no hybrid throughput, because the only
  recording was 2.5-era. Re-recorded 2026-09-25 against 2.6.0 and the
  `rapidshot-native` 0.2.0 wheel on Machine B, in both MUX modes, three passes
  per path, every path verified first. On the hybrid laptop,
  `GpuConverter` + `TensorTransfer` reaches **162.2 fps to a CUDA tensor, pixels
  27.6 ms old, 2.0 ms CPU per frame, against DXcam's 95.6 fps, 37.7 ms and
  11.2 ms**; the full-frame cross-adapter path it replaces still runs at 80.9
  fps. Through YOLO11n with NMS, discrete-only: 50.5 fps and detections 46.9 ms
  after `Present()`, against DXcam's 37.7 fps and 53.8 ms. Five recordings in
  `benchmarks/*-machineB-*-2.6.0.json`; the README's Desktop to model section
  replaces the 2026-09-11 table, which stays in `docs/BENCHMARKS.md` as the
  2.5-era record.

## [2.6.0] - 2026-09-20

### Highlights

Four things, each with the measurement behind it:

- **~58% lower `grab()` memory** — 416.0 -> 174.8 MB at 2560x1600.
- **~63% lower `grab_frame()` memory** — 282.1 -> 104.4 MB, which is 1.01x
  DXcam's 103.1 MB. Both figures are the measured Machine B configuration
  (RTX 4060 laptop, Intel UHD capture, 2560x1600 at 165 Hz), recorded three
  times in `benchmarks/memory-baseline-machineB.json`, at unchanged throughput.
  Neither came from a redesign: a lazy CuPy import, a staging pool sized to what
  a converting `grab()` can use, and `pool_size_frames` 4 -> 2.
- **Fused one-dispatch GPU preprocessing with FP16** — crop, resize, colour
  conversion, normalisation and layout in a single D3D12 dispatch, emitting
  native `float16` as well as `float32` and `uint8`. Multi-ROI batches in one
  dispatch too. This is a fused *kernel*, not a chainable pipeline builder;
  the `.crop().resize()` graph in ROADMAP § 7.2 is still unbuilt.
- **One-call Torch / CuPy / DLPack interop** — `tensor.to_torch()`,
  `.to_cupy()`, `.to_dlpack()`, zero-copy, replacing roughly sixty lines of
  `ctypes` in `examples/gpu_tensor_to_cupy.py`. Verified byte-equal against a
  readback on hardware where capture and CUDA share an adapter.
- **Convert-before-transfer on hybrid GPUs** — preprocess on the capture
  adapter, then move the finished tensor instead of the whole frame: **2.46 MB
  rather than 16.38 MB** at 2560×1600. Verified on real Optimus hardware
  (Intel UHD Graphics → RTX 4060) on 2026-09-20, including **CUDA importing
  the transferred buffer** from the shared D3D12 heap on the discrete GPU.

**Correctness is claimed; a hybrid throughput figure is not.** The hybrid
performance recording is 2.5-era and will be re-recorded, so no latency or
frames-per-second number for this path appears in this release.

### Stage 7.2 — GPU transform and framework interop (2.6)

**Capture to model input, or to encoder input, without leaving the GPU — and
without silently handing back the previous frame.** 2.6 adds a general
transform (`GpuConverter`), a way to move its result to another adapter
(`TensorTransfer`), and an iterator over the whole path (`TensorStream`).
Building the last of those exposed a race that 2.3.0–2.5.0 users of
`GpuPreprocessor12` and `CrossAdapterTransfer` have been hitting: see
**Fixed**, which matters more than anything added here.

Everything below was verified against live capture on the Intel-only
development machine (Core Ultra 5 235, Intel iGPU, no discrete GPU). **Two
things could not be, and were release gates:** the CUDA exports, and any
transfer to a *hardware* second adapter — this machine's only second adapter is
WARP.

**Both were taken to an RTX 4060 laptop (Machine B).** The transfer gate is met
(2026-09-14): a converted tensor crosses from the Intel iGPU to the discrete
GPU, and the stale-read fix holds on a hardware destination. The CUDA gate found
a bug that had made the exports dead on every machine — see **Fixed**.

**The CUDA gate is now met too** (2026-09-20). It needed capture and CUDA on the
same adapter, and an earlier revision of this section said Optimus never gives
that — true of Optimus, but Machine B has a MUX. In discrete-only mode the RTX
4060 drives the display, so capture and CUDA share an adapter and
`test_to_cupy_is_byte_equal_to_the_readback` runs: the exported CuPy array is
byte-equal to a readback of the same tensor. `to_torch()` and `to_dlpack()` pass
alongside it, and `to_cupy()` works as a process's first CUDA call, which is the
bug **Fixed** records.

**The last gate closed on 2026-09-20.** `TensorTransfer`'s consumer handle is
minted on the destination device, and that change had faced only `cargo test
--lib` and a WARP destination — precisely the configuration that hid the bug it
fixes, since with WARP the consumer imported the *capture* GPU's own memory and
the path reported a crossing that never happened. Re-run in hybrid mode on real
hardware: Intel UHD Graphics capture, RTX 4060 destination, CUDA importing the
transferred tensor, verified against an independent reference at a maximum
deviation of 1 RGB8 level — the documented bilinear rounding tolerance. The four
cross-adapter tests that skip on a single-GPU machine all ran and passed.

#### Added

**`GpuConverter` — a D3D12 transform path, added alongside `GpuPreprocessor12`
rather than replacing it.** The old path samples with `Texture2D.Load()`, which
scaling 2560×1600 to 640² discards roughly fifteen of every sixteen pixels
rather than filtering them — aliasing exactly the small text and thin borders
desktop capture is usually pointed at. `GpuConverter` defaults to bilinear
through a static sampler; `sampling="nearest"` reproduces the old path **bit for
bit**, asserted against it on live capture. Kept separate on purpose: bilinear
changes the numbers `tests/test_gpu_preprocess.py` pins, and an A/B that cannot
say which sampling it timed is not a measurement.

- **Outputs.** `float32` and `float16` tensors in `layout="nchw"` or `"nhwc"`,
  and `uint8` as a resized BGRA frame — the cheapest thing to put on a
  cross-adapter bus. FP16 is half the bytes and what production inference
  mostly consumes. NHWC is the NCHW values in the other order and is asserted
  bit-identical to the transposed NCHW output. `normalize=` and `bgr=` as
  before; note `normalize` is not a division — the capture format is UNORM, so
  0..1 arrives free and 0..255 is what has to be reconstructed.
- **`pixel_format="nv12"` / `"p010"`** — 4:2:0 in the standard planar layout,
  what an encoder takes, returned as `(H*3/2, W)`. P010 carries the value in
  the high ten bits. `matrix="bt709"` (default) or `"bt601"`, limited range by
  default or `full_range=True`. Chroma is centre-sited (the 2×2 block mean);
  H.264/HEVC default to left-sited, a half-pixel shift that matters for video
  quality and not for ML. Verified against a CPU reference and, separately, by
  decoding with the *published* inverse coefficients so the kernel and the
  reference cannot share a wrong constant.
- **`crop=(left, top, right, bottom)`**, in frame coordinates — the convention
  of `Frame.region` and `dirty_rects` — at construction and per call. Applied
  before the resize. With bilinear sampling the filter is clamped to the crop's
  edge texels, so upscaling a small crop does not blend in the pixels beyond
  it. A crop outside the frame is refused rather than clamped. Refused on
  rotated displays, which are not handled.
- **Multi-ROI.** `process(frame, regions=[...])` converts every region in **one
  dispatch** into an `(N, …)` batch; `batch=` sets the capacity, and each call
  may pass fewer. Every slot is asserted bit-identical to converting that region
  alone. One batched call against N single-region calls, float16 bilinear:

  | Regions × size | batched | N × single |
  | --- | --- | --- |
  | 4 × 224² | 0.20 ms | 0.51 ms |
  | 16 × 224² | 0.43 ms | 2.11 ms |
  | 8 × 640² | 1.15–1.20 ms | 2.02–2.43 ms |

- **All four `DuplicateOutput1` formats accepted as input** — `B8G8R8A8`,
  `R8G8B8A8`, `R10G10B10A2` and `R16G16B16A16_FLOAT` — where the first draft
  refused everything but BGRA8. The view follows the surface format; declaring
  BGRA8 over a 10-bit surface reinterprets the bits rather than converting
  them. Float outputs pass scRGB values above 1.0 through; `uint8` saturates;
  NV12/P010 refuse the linear-light HDR format rather than put it through a
  gamma-domain matrix. `converter.source_format` reports which one arrived.
  **Only BGRA8 has actually been exercised** — this is an SDR desktop.

**`GpuTensor` — one-call framework export.** `to_torch()`, `to_cupy()` and
`to_dlpack()` replace the ~60 lines of `ctypes` in
`examples/gpu_tensor_to_cupy.py`, which stays as the worked version. The import
is cached, so a capture loop pays nothing per frame to keep the view. Deliberately
**not** on `Frame`: a frame is a captured surface, not a tensor. **Unverified —
no CUDA device on this machine.**

**`TensorTransfer` — convert first, then move the small result.** § 6.1
measured that converting before crossing adapters wins at 2560×1600 and at
1080p up to 640² FP16, but there was no way to do it: the converter writes a
buffer and the frame transfer takes a texture. At 640² FP16 this moves
2,457,600 bytes instead of the frame's 8,294,400. Asserted **byte-equal** across
the boundary rather than within a tolerance. The destination adapter is matched
by LUID, not index. **Exercised only against WARP.**

**`TensorStream` — the whole path as an iterator.**

```python
for tensor in rapidshot.TensorStream(camera, (640, 640), dtype="float16"):
    model(tensor.to_torch())
```

The value is in what it closes, each of which is quietly wrong when written by
hand: the frame goes back to DXGI before the tensor is yielded, so holding a
tensor cannot stall capture; `tensor.sync()` runs before the buffer is
overwritten; a permanently failed or released camera raises instead of looking
like an idle screen, since `grab_frame()` returns `None` for both; and a frame
from a new duplicator rebuilds the converter once, while any other failure is
raised rather than retried. Takes every converter option, including `regions`,
which may change between iterations. Its control flow is tested without a GPU;
its output is tested against an independent conversion of the same live frame.

**`cross_adapter_ordering_v3.py` removes v2's stated caveat, and finds the
ordering is resolution-dependent.** v2 charged every row FP32's conversion cost
because that was the only kernel that existed. The cheap representations are
genuinely cheaper to produce (640²: BGRA8 0.27 ms, FP16 0.31 ms, FP32 0.38 ms),
but at **1080p** convert-first wins only up to 640² FP16, where v2's 2560×1600
measurement had it winning everywhere. Both tables are right about their own
resolution. See ROADMAP § 6.1.

#### Changed

- **`rapidshot-native` 0.2.0 is now required, and 2.6 will not install against
  0.1.0.** `GpuConverter12` and `TensorTransfer` were both added to the Rust
  crate *after* the `native-v0.1.0` tag, so 0.1.0 exports neither — while
  `pyproject.toml` floored the `native` extra at `>=0.1.0`. The resolver was
  happy and the transform path then died on `AttributeError: module
  '_rapidshot_native' has no attribute 'GpuConverter12'`, which names neither
  the cause nor the cure. Three changes, because one was not enough:

  - the `native` extra floors at `rapidshot-native>=0.2.0`;
  - `rapidshot-native` joins the `all` extra, held back until now only because
    naming an unpublished distribution there would have broken
    `pip install rapidshot[all]` for everyone. It carries a
    `platform_system == 'Windows'` marker, without which `rapidshot[all]` would
    be uninstallable on Linux and macOS;
  - `native.require_feature()` gates every version-dependent symbol and reports
    *"GpuConverter12 requires rapidshot-native >= 0.2.0; the installed
    extension is version 0.1.0"* plus the upgrade command, for anyone who gets
    an old wheel past the floor by pinning it or by leaving a stale local build
    in the package directory — which `native.py` prefers over the wheel by
    design. A test asserts the table never gates a symbol the built extension
    lacks, so the backstop cannot itself invent an upgrade demand.

  **`native-v0.2.0` must be published before the RapidShot tag that floors
  against it**, or `pip install rapidshot[all]` resolves to nothing for as long
  as the gap lasts. `RELEASING.md` records that ordering.

- **`to_dlpack()` and `to_torch()` no longer emit a deprecation warning.** Both
  went through CuPy's `toDlpack()`, which is deprecated and raised a
  `VisibleDeprecationWarning` on every call — a library should not ship a
  warning it can avoid. `to_dlpack()` now uses `__dlpack__()` and returns the
  same PyCapsule as before; `to_torch()` hands Torch the array itself and lets
  it call `__dlpack__`, which also avoids a single-use capsule. Checked against
  CuPy 14.1.1 and Torch 2.11: `cupy.from_dlpack` and `torch.from_dlpack` accept
  both forms, so this is not an API change for callers.

- **CuPy `GRAY` is 6-9x faster, and byte-identical.** The Q8 luma was a chain
  of CuPy expressions: a kernel launch per line and a full-size uint16
  temporary for each, roughly six passes over an 8 MB frame to do arithmetic
  that needs one. It is now a single `ElementwiseKernel`. Measured on an RTX
  4060 against the form it replaces: **0.262 -> 0.042 ms** at 1080p, **0.629 ->
  0.068** at 1600p, **1.601 -> 0.190** at 4K.

  End to end the gain is small and worth stating plainly: `grab()` on that
  machine is capped by the 165 Hz panel, so GRAY capture went 162.8 -> 164.8
  fps, about 1%. What this buys is headroom -- for higher-rate sources, for
  more than one display, and for a GPU that is also running inference -- not
  frame rate.

  The portable array-expression form is kept as `_gray_chained` and is still
  what runs under any module without `ElementwiseKernel`. `CupyProcessor` is
  deliberately NumPy-substitutable so it can be tested without a GPU, and the
  fused kernel had broken that. The two are asserted byte-equal on a real
  device, at odd sizes as well as round ones.


- **`import rapidshot` no longer configures logging.** It used to attach a
  stdout handler and a DEBUG-level rotating file under `~/.rapidshot/logs` in
  every process that imported it -- per-frame debug messages included, 55 MB in
  two days on the development machine. The package now adds only a
  `NullHandler`, as a library should; warnings still reach stderr through
  Python's default handler. Call `rapidshot.util.logging.setup_logging()` to get
  the old console and file output back.

- **Removed unused DXGI factory wrappers** from `rapidshot._libs.dxgi`
  (`CreateDXGIFactory1`, `CreateDXGIFactory6`, `CreateLatestDXGIFactory`).
  Nothing called them, `dxgi.dll` does not export `CreateDXGIFactory6`, and
  binding them at import changed `restype` on `ctypes.windll`'s process-wide
  function object. `core/device.py` and `core/output.py` now load their DLLs on
  private handles for the same reason.

- **Device creation no longer falls back to another adapter.** If
  `D3D11CreateDevice` failed on an adapter, `Device` retried on the *default*
  adapter and then on WARP, REFERENCE and SOFTWARE, while still reporting the
  original adapter's description -- a device living on one adapter under
  another's name, which the factory then offered for duplication. Creation now
  stays on the adapter, varying only what that adapter may legitimately refuse
  (the debug layer, and feature level 11.1 on a runtime that predates it). An
  adapter that will not open is recorded in `RapidshotFactory.device_failures`
  and named in the `HeadlessError`, with its HRESULT -- now printed as
  `0x80004005` rather than `-0x7fffbffb`.

- **Removed code nothing could reach.** `PillowProcessor` (selectable only if
  importing NumPy failed, which the package cannot survive) with the PIL
  backend enum member and the Pillow version warning; the uncalled
  `NumpyProcessor.process_cvtcolor`; `Device.create()`; and
  `util.io.enum_dxgi_adapters_with_preference()`. **The `pil` extra is gone and
  `all` no longer installs Pillow** -- nothing in the library imports it.
  `pip install rapidshot[pil]` now warns that the extra does not exist rather
  than failing. `capabilities()` still reports a Pillow install, as an optional
  consumer of frames.

- **Memory: a RapidShot process is 58% smaller, and none of it was a
  redesign.** At 2560x1600 the RGB `grab()` path went from 416.0 MB to
  174.8 MB, and `grab_frame()` from 282.1 MB to 104.4 MB -- **1.01x DXcam's
  103.1 MB**, against the 1.25x that ROADMAP § 7.2 sets as the target. Three
  changes, each measured on its own with `benchmarks/memory_profile.py` and
  each recorded in `benchmarks/memory-baseline-machineB.json`:

  | | `grab()` | `grab_frame()` |
  | --- | ---: | ---: |
  | before | 416.0 MB | 282.1 MB |
  | CuPy imported on first use | 238.1 MB | 104.6 MB |
  | staging pool sized to what a converting grab can use | 199.3 MB | 104.5 MB |
  | `pool_size_frames` 4 -> 2 | **174.8 MB** | **104.4 MB** |

  Throughput is unchanged throughout: 165 fps for `grab_frame()` and ~100-139
  for `grab()` before and after, every difference inside the run-to-run spread.

- **CuPy is imported on first use rather than at `import rapidshot`.**
  `rapidshot/capture.py` imported it at module scope to set `CUPY_AVAILABLE`,
  so **every** caller paid **178.8 MB** resident for it -- including on
  machines with no NVIDIA GPU, and for callers who only ever touch `grab()`.
  `import rapidshot` now costs 20.3 MB rather than 184.8 MB. Nothing in that
  module needs CuPy unless `nvidia_gpu=True`, and `capture.CUPY_AVAILABLE` and
  `capture.cp` still read correctly for anything that imported them; they just
  pay for the import at that point. For scale, the native extension is 1.3 MB.

- **`pool_size_frames` defaults to 2, from 4.** Each buffer is a full frame, so
  the step is 12.3 MB at 2560x1600 and the scaling is exactly linear. Measured
  before changing it: 196.3 MB at 4 against 171.7 MB at 2, at 134.4 and 139.1
  fps -- a difference inside the run-to-run spread. Holding a rolling window of
  1, 3 and 6 frames did not separate them either, and **neither size could be
  made to exhaust**: 25 frames were held at both, because a converting mode
  falls back to allocating rather than refusing. Pass `pool_size_frames=4` to
  restore the old sizing; raise it only if you genuinely hold several frames at
  once. This is the second time the default has moved on a measurement, after
  10 -> 4 in 2.4.0.

#### Fixed

- **The only test checking `GpuConverter` against a CPU reference had never run,
  on any machine.** `test_nearest_output_matches_a_cpu_reference` fetched its
  source pixels from `live_frame.frame_buffer` and skipped when that was absent
  — and `Frame` has no `frame_buffer`. It is a GPU texture wrapper; the
  attribute has never existed on it. So the check skipped silently every time,
  everywhere, while reading as coverage in the suite.

  It now reads the frame's own `ID3D11Texture2D` back through a D3D11 staging
  surface, which is independent of everything under test: no D3D12, no compute
  shader, no cross-adapter machinery. On Machine B the converter's nearest
  output matches that reference **exactly** (max deviation 0.0), and a
  negative control confirms the assertion still fires — a channel-swapped
  reference is rejected at 1.0. Given how many silent wrong-pixel paths this
  area has produced (§ 10, and four more closed in this release), a correctness
  test that cannot fail was worse than none.

- **A corrupt surface pitch crashed the process rather than raising.** `pitch`
  sizes a ctypes array over the mapped surface, and only its lower bound was
  checked -- so a value larger than the mapping described a region the surface
  could not contain. This is not a clean failure: the test written for it took
  the interpreter down with a **Windows fatal exception: access violation** in
  `_read_rows` before the fix, which is what moved this off the "hardening
  against values that cannot occur" list.

  Both bounds now live in one place, `processor.base.check_surface_pitch`, used
  by `shot()` and by `process()` in both processors. Padding beyond 64 KiB is
  refused: drivers pad a row to an alignment boundary -- tens of bytes,
  occasionally a few hundred -- and a 4K BGRA row is 30,720 bytes, so the bound
  clears any real one by orders of magnitude. It completes a set: the other two
  driver-reported sizes, `MAX_METADATA_BUFFER_BYTES` and
  `MAX_POINTER_SHAPE_BUFFER_BYTES`, were already capped.

- **Cursor shape metadata was handed out without being checked against its
  buffer.** `Pitch`, `Width` and `Height` are the driver's, and `CursorInfo`
  reports them beside the shape bytes -- so the library was vouching for a
  description it had never verified. Nothing inside RapidShot indexes the
  buffer with them, which is exactly why a mismatch was invisible here and a
  crash in whoever walked the buffer by `shape_pitch`. A description that does
  not fit is no longer handed out at all: "no shape available" is something a
  consumer already handles, where a half-described buffer is what produces the
  over-read.

- **A missing CUDA driver was reported as a missing DLL.** `ctypes.WinDLL("nvcuda.dll")`
  on a machine with no NVIDIA driver raises `OSError: [WinError 126] The
  specified module could not be found`, which names a file rather than the
  situation. `rapidshot.converter` already separates the two answers a caller
  must tell apart -- `CrossAdapterRequired`, routine on a hybrid laptop, and an
  import failure, which is a bug -- and a driver that is simply not installed
  is a third case that was getting the least useful message of the three.


- **`shot()` on a rotated display trusted its own docstring about the
  destination size.** The direct path validates the caller's buffer before
  capturing; the rotated path then wrote `frame.nbytes` into it on the strength
  of a comment saying the two must match. They do while nothing else is wrong,
  and `describe_destination` was already returning the size -- which this threw
  away into `_`. The size is now re-checked, and a mismatch is refused the way
  `shot()` refuses one two checks earlier.

- **A rotated 1-pixel region handed back the pooled buffer itself.**
  `np.ascontiguousarray` returns its argument unchanged when the view is
  already contiguous, and every rotation of a 1x1 region is a no-op view -- so
  the caller received the pool's own memory while `is_still_pooled_buffer` said
  `False`, which is precisely the aliasing the pool exists to prevent. It now
  copies. `CupyProcessor` documents this exact case and has always used
  `.copy()`; the NumPy path had the bug its comment describes.


- **`process()` did not refuse a pitch narrower than a row; `shot()` always
  had.** The guard existed on the path almost nobody takes and was missing from
  the one every `grab()` goes through. A pitch smaller than a row makes the
  strided view span past the end of the mapped surface, so the last rows read
  whatever follows it -- with nothing in the result's shape, dtype or range to
  show it. Added to both the NumPy and CuPy processors, with the same message
  `shot()` uses.

- **`process()` read rows one at a time whenever a region was offset.** The
  vectorised branch was guarded by `pitch == row_bytes and start == 0`, and
  everything else fell to a Python loop. Padding is one way to miss that
  condition; the other is `start`, the byte offset of a region's left edge --
  so **every region camera took the loop, whatever the pitch**. One strided
  slice covers all of it: where `pitch == row_bytes` and `start == 0`,
  `start:end` *is* `:row_bytes`, so the special case was subsumed rather than
  removed. The CuPy path did the same thing and also allocated a fresh buffer
  per frame.

  Measured on the read in isolation, 2560x1600: full frame padded **1.662 ->
  0.797 ms**, region at origin **0.396 -> 0.170**, region offset **0.385 ->
  0.152**, region offset and padded **0.368 -> 0.167**. The contiguous
  full-frame fast path is unchanged at 0.59 ms.

  **It does not move end-to-end capture on this machine, and that is worth
  saying rather than burying.** Instrumented over 400 frames of a 1280x800
  region capture, `_read_patch` ran 399 times: with dirty rects available the
  frame is patched a band at a time, so the loop was running over a handful of
  rows rather than 800, and `grab()` is refresh-capped at 165 fps regardless.
  CPU per frame measured 1.17 / 1.14 / 1.04 ms across before-and-after runs --
  all noise. The change is kept because it is strictly less work, simpler than
  the branch it replaces, and faster on the full-read path that runs whenever
  dirty-rect metadata is unavailable; not on an end-to-end claim the numbers
  here do not support.


- **Unreadable move metadata patched the frame anyway, showing stale pixels.**
  The duplicator distinguishes two answers deliberately: `[]` means the frame
  carried no move rects, `None` means they could not be *read*. `_dirty_rects_for`
  collapsed both with a truthiness check, so an unreadable frame was patched by
  dirty rect alone -- and since DXGI does not repeat moved regions in the dirty
  rects, any region the compositor had moved kept showing the previous frame,
  with nothing anywhere to indicate it.

  Unknown now means "there may have been moves", so the whole frame is
  converted. That is already how unreadable *dirty* metadata was handled three
  lines below; the same uncertainty was being answered two opposite ways inside
  one function.

  **This reverses a previously tested decision.** The old behaviour was
  asserted by `test_unreadable_move_metadata_does_not_force_a_full_convert`, on
  the reasoning that the dirty rects are probably still usable. What settled it
  is the cost: an ordinary frame with no move metadata returns `[]`, so every
  `None` is a genuine metadata error and rare, and the full convert it now
  forces is correspondingly rare. Measured on Windows 11 at 2560x1600, across
  3,768 frames of window dragging and page scrolling, DWM reported zero move
  rects with the metadata readable on every frame.

  One test fake had to be corrected with it: `FakeDuplicator` left `move_rects`
  at `None` for its lifetime, where a real duplicator reassigns it on every
  acquire. It was modelling a display whose move metadata failed on every
  frame.


- **`shot()` copied a padded surface one row at a time.** When the driver pads
  a row -- common on non-power-of-two widths, and on modes this machine's
  display does not happen to use -- the BGRA path ran a `ctypes.memmove` per
  row inside a Python loop: 1600 calls a frame at 1600p against one for the
  contiguous case. It is now a single strided copy. Measured: **0.775 -> 0.313
  ms** at 1080p (padding now costs nothing at all, 0.98x the contiguous case,
  from 2.38x), **1.833 -> 1.036** at 1600p, **4.082 -> 3.235** at 4K. The
  converting modes already worked this way, which is why *they* showed no
  padding penalty while BGRA showed 2.4-2.7x.

- **`TensorStream` burned a core waiting on a still screen.** What paces its
  wait loop is the camera blocking inside `AcquireNextFrame` for `timeout_ms`.
  With `timeout_ms=0` -- documented and supported -- it does not block, and the
  loop measured **10,302,950 `grab_frame()` calls per second**, one core fully
  consumed re-asking a question whose answer had not changed. It now yields
  after a call that returned without blocking: **1,804 calls/s**, a 5,710x
  reduction, CPU per wall-second **1.0 -> 0.078**.

  The blocking default is untouched and pays nothing, because the yield is
  reached only when the call came back in under a millisecond. Windows rounds
  any non-zero sleep up to about half a millisecond, so a polling caller waits
  ~0.5 ms rather than 10 -- still 18x tighter than the default it opted out of.


- **`grab()` could return a frame that was almost entirely the previous one,
  after a `shot()` or `grab_frame()`.** Converting modes keep an accumulator and
  patch only each frame's dirty rects onto it. Those rects describe the change
  since the last frame the duplicator acquired, so a frame taken by `shot()` or
  `grab_frame()` in between -- whose rects were never applied -- left the next
  `grab()` 99.5% out of date in the reproduction, with no error. The duplicator
  now numbers every frame with new content, and `grab()` patches only onto an
  accumulator holding exactly the previous frame from the same duplicator;
  anything else converts in full. That covers both entry points, a duplicator
  rebuilt after an output change, and a grab that failed after acquiring.

- **`video_mode` could copy a frame it no longer owned into the queue.** When the
  screen is idle the capture thread duplicates the last frame, copying outside
  the capture lock. A consumer calling `get_latest_frame_buffer()` in that
  window takes ownership of the frame, and anything it drew on it could come
  back out of the queue as a captured frame. The copy is now checked, under the
  lock that publishes it, against the frame still being the producer's to copy,
  and dropped if not; on the CuPy path only after the device copy has actually
  run. Not a torn frame from recycling -- only the capture thread writes
  staging buffers, and it is the one copying.

- **`MemoryPool.release_all_buffers()` gave a held buffer to a second owner.** It
  marked every buffer available, including ones a caller still held, so the
  next checkout returned memory that caller was still reading. Held buffers are
  now detached and replaced with new allocations, atomically.

- **`shot()` raised for failures `grab()` reports as None.** Its contract is
  False on a failed capture, but only access loss was handled: protected
  content, other DXGI errors and a failed copy or map escaped as exceptions, and
  a camera that had given up or was waiting on recovery was used as though
  healthy. `shot()` now handles each case as `grab()` does -- recovery first,
  rebuild on access loss, False with the reason recorded otherwise -- and only
  an unusable destination still raises. The new `last_capture_error` property
  says why the last capture failed, for either call.

- **`max_buffer_len=0` failed capture for good.** It built a zero-length queue
  whose first eviction raised `IndexError` inside the capture thread. It is now
  rejected as a positive int, at construction and again at `start()`.

- **A CUDA driver failure was reported as the hybrid-laptop case.** `cuInit`'s
  return code was ignored, and a device the driver could not describe counted
  as "not on this adapter", so a broken driver raised `CrossAdapterRequired`
  and told the caller to transfer the frame. Both now raise `RuntimeError`
  naming the call and code; a device that fails does not hide a matching one
  after it. Every call through `nvcuda.dll` declares its argument types, and
  `close()` logs a failed `cuMemFree` or `cuDestroyExternalMemory` rather than
  dropping the code.

- **Driver-reported buffer sizes were allocated from unchecked.** A corrupt
  `TotalMetadataBufferSize`, `PointerShapeBufferSize` or `MORE_DATA` size would
  have been a multi-gigabyte allocation on the capture thread. Sizes over
  16 MiB are refused before allocating: the rects count as unknown, and the
  cursor keeps the shape it has.

- **The CuPy path allocated a host output pool it never used.** With
  `pool_output`, a pool of `pool_size_frames` full frames was built and a buffer
  checked out and returned every frame, though that backend allocates its own
  result. The pool is now used only by a backend that can write into it.

- **`shot()` on the GPU backend failed quietly, over and over.** The CuPy
  backend cannot write into caller memory, which `shot()` discovered only after
  acquiring a frame -- then returned False and scheduled a rebuild that could
  never help. It now raises `NotImplementedError` before capturing, pointing
  at `grab()`.

- **Releasing a pooled buffer twice raised.** A second `release()` raised
  `ValueError` from the pool, or `RuntimeError` if the pool had since been
  destroyed; it is now a no-op. A release through a stale reference after the
  buffer was checked out again is still not detectable, since the wrapper is
  the same object.

- **`repr()` of a GPU pooled buffer raised `AttributeError`.** It read the
  address through `.ctypes`, which CuPy arrays do not have.

- **`version_below()` treated `"4.5"` as older than `"4.5.0"`.** Missing
  components now count as zero, so a two-part version string no longer
  triggers the too-old warning.

- **A frame held across a capture rebuild broke.** A resolution change or
  device loss destroys the staging pool, which deleted the array out of every
  buffer -- including ones a caller still held from `grab()`. Reading such a
  frame raised `AttributeError` and releasing it raised `RuntimeError`. Held
  buffers are now detached: still readable, and released without error.

- **DXGI error messages printed HRESULTs signed**, as `-0x7785ffda` rather than
  the `0x887a0026` people search for.

- **`_create_dxgi_factory1()` ignored `CreateDXGIFactory1`'s result**, so a
  failure surfaced later as an unexplained "NULL COM pointer access".

- **Every `StageSurface` shared one `D3D11_TEXTURE2D_DESC`**: a ctypes struct
  used as a dataclass default is created once.

- **`pointer_to_address()` raised for a NULL typed pointer** instead of
  returning None, because `hasattr` does not swallow ctypes'
  `ValueError("NULL pointer access")`.

- **CuPy's install hint recommended `cupy-cuda10x`**, plus Linux and macOS
  variants of a Windows-only library. It now names this package's
  `gpu_cuda13` / `gpu_cuda12` / `gpu` extras.

- **`benchmarks/compare_libraries.py` reported per-call time as per-frame
  time.** The interval clock advanced on every `grab()`, hit or miss, so a
  polling library showed `ms_p50` 1.59 ms at ~100 fps while RapidShot's blocking
  default showed 9.96 ms at the same rate. Intervals now run frame to frame and
  records carry `"ms_basis": "frame_interval"`. **The `ms_p50`, `ms_p99` and
  `ms_jitter_stdev` columns in the committed `library-comparison*.json` predate
  this and are per-call times**; README quotes only frame rate, CPU and memory
  from those runs, which were correct.

- **The native extension's Rust formatting had drifted**, so CI's
  `cargo fmt --check` failed on the committed code before reaching anything
  else. CI also never ran `cargo test`: clippy and build do not compile
  `#[cfg(test)]` code, so the Rust unit tests had never executed. There is now a
  `cargo test --lib` step, and new tests pin the shader constant layouts, output
  byte sizes and DXGI format names.

- **`shot(0, buffer_size=n)` crashed the process.** `pointer_to_address(0)`
  returns 0 rather than None, and every null check was `is None`, so a null
  destination passed validation and reached `ctypes.memmove` into address 0 --
  an access violation, not an exception. `shot()` now refuses it before any
  capture work, and both copy paths below it check for 0 as well.
  `pointer_to_address()` also no longer lets `ctypes.ArgumentError` escape for
  objects it cannot read.

- **`grab()` failed on every display rotated 90 or 270 degrees.** Staging
  buffers were sized from the desktop region, but the staging surface holds the
  panel's orientation, and the processor refuses a buffer of the wrong shape.
  Until processing errors were made to raise (below) that refusal came back as
  a black frame; afterwards it would have been `None` and a recovery loop.
  Buffers are now sized by `ScreenCapture._staging_shape()`.

- **Rotated frames were turned the wrong way.** `region_to_memory_region`
  followed Microsoft's Desktop Duplication sample, where 90 degrees is
  clockwise; both processors rotated counter-clockwise with `rot90(k=1)`. So a
  full-screen grab on a 90/270 display came back upside down and a region grab
  read the wrong part of the screen. Both now turn clockwise. The tests that
  pinned the old direction compared against `np.rot90` itself; they now build
  the expected image pixel by pixel from Microsoft's mapping.

- **`shot()` ignored rotation.** It wrote the staging surface as-is, so on a
  rotated display it did not match `grab()`, which is what it documents: every
  pixel misplaced at 180 degrees, a transposed image at 90 and 270.

- **A processing error returned a black frame.** `NumpyProcessor.process()`
  zeroed the staging buffer and returned it flagged as a fresh array, so an RGB
  or GRAY caller received a 4-channel BGRA frame that aliased a buffer already
  back in the pool, and no recovery was scheduled. It now raises, as
  `CupyProcessor` already did, and invalidates a half-patched dirty-rect
  accumulator. `grab()`'s handler also returns the converted-output buffer it
  had checked out, which would otherwise have leaked once per failed frame.

- **A recovery forgot the region given to `start()`.** Both rebuild paths reset
  to the constructor's region, so continuous capture of a region came back from
  a device loss or resolution change capturing the whole screen; and a
  constructor region that no longer fit made `_on_output_change` raise
  `ValueError`. The requested region is now restored whenever it fits, with the
  full screen used -- and the request kept -- while it does not.

- **`dxcam_compat` reported `latest_frame_time` as 0 on every real camera.** It
  read `last_present_time` from the `ScreenCapture`, which never had one; its
  test passed because the fake camera did. `ScreenCapture.last_present_time`
  now exists.

- **`create()` accepted negative device and output indices.** `-1` selected the
  last one under a cache key different from its positive index, so one output
  could be given two cameras.

- **`output_info()` raised `TypeError`** for an output missing from the display
  metadata, such as one attached after the factory was built. `create()`
  already tolerated that case.

- **`grab()` held three BGRA staging buffers it could never reach.** A
  converting mode releases its staging buffer inside the same `grab()` -- the
  caller receives the *output* buffer -- and `_grab_locked` runs under the
  duplication lock, so exactly one staging buffer is ever in flight. The pool
  held `pool_size_frames` of them regardless: **4 x 16.4 MB at 2560x1600, three
  of them unreachable**, allocated at `create()` for every RGB camera.
  `ScreenCapture._staging_pool_size()` now sizes that pool to 1 when the frame
  the caller receives is not the staging buffer. **BGRA is unchanged and keeps
  the full count** -- it converts nothing, so the staging buffer *is* the
  returned frame, and in video mode the capture thread checks out more to fill
  `_pooled_frames_deque`. Throughput is unchanged, because serialised grabs
  never used the other three.

- **A rebuilt memory pool used a default two releases stale.** The rebuild path
  read `pool_size_frames` with a fallback of **10** -- the default before 2.4.0
  -- so any camera that did not pass the argument explicitly got a pool five
  times the size of the one it replaced when the frame shape changed.


- **`GpuPreprocessor12` and `CrossAdapterTransfer` sometimes returned the
  previous frame.** `AcquireNextFrame` returns once the copy into the
  duplication surface has been *submitted* on the capture device's D3D11 queue,
  not once it has run. A D3D12 queue reading that surface is a different queue
  with no implied order, and could overtake the copy. No error, correct shape,
  plausible content. Measured against a moving source, first read immediately
  after acquisition against a settled re-read of the same held frame:

  | Path | Stale, before | After |
  | --- | --- | --- |
  | `GpuPreprocessor12` | 7–15 / 150 | **0 / 150** |
  | `CrossAdapterTransfer` (to WARP) | 65 / 150 | **0 / 150** |
  | `GpuConverter` (never released with it) | 7–11 / 100 | **0 / 150** |

  Fixed by ordering, not waiting: a fence shared with the capture device is
  signalled into its D3D11 command stream behind the copy, and the reading
  queue waits on it on the GPU. `ID3D11DeviceContext::Flush` alone does not
  help (13–14 / 100 stale) because it submits without waiting. `transfer_async`
  stays non-blocking. Cost, same build with and without, 640², P-core-pinned:
  `GpuPreprocessor12.process` 0.44–0.48 → 0.40–0.41 ms, `GpuConverter.process`
  0.38–0.41 → 0.36–0.37 ms, `CrossAdapterTransfer.transfer` 0.50–0.51 →
  0.52–0.53 ms. One shared implementation, `native/src/capture_order.rs`.

  **Why the "byte-exact" verification never caught it.** `transfer_with_reference`
  compares the destination with a source-side copy taken from *the same
  snapshot*, so a stale read is stale on both sides and the comparison passes.
  The ~2,000 differing bytes that motivated that snapshot were this race,
  recorded at the time as a surface DXGI keeps writing to. The new regression
  tests compare a first read with a settled re-read instead, and each fails
  when its ordering call is removed. **The cross-adapter half was measured only
  against WARP**; a hardware destination is a release gate.

- **`GpuPreprocessor12` and `GpuPreprocessor` resized the entire monitor on a region camera.** A
  camera created with `region=` hands back frames whose texture is still the
  whole output, and the preprocessor sized its sampling from the texture — so
  its tensor was the whole monitor, correctly shaped. Verified before the fix:
  on a `(101, 51, 421, 291)` region camera the output was bit-identical to the
  whole 1920×1080 surface resized, and matched the region not at all. It now
  converts the region. **Full-frame output is unchanged bit for bit** — the
  shader's crop reduces to the old expression — and `tests/test_gpu_preprocess.py`
  passes unmodified. **This changes the output for anyone using it with a
  region camera**, which is the fix: that output was never the region. The raw
  extension (`native.require().GpuPreprocessor12`) works in texels and still
  converts the whole surface unless given `crop=`; the `native.GpuPreprocessor12`
  wrapper passes the region. On a rotated display the region is still not
  translated. `GpuConverter` had the same bug and was fixed before release.

  **The D3D11 `native.GpuPreprocessor` had the same bug, fixed the same way** —
  verified before the fix, bit-identical to the whole monitor on the same region
  camera. Its constant buffer grew from 32 to 48 bytes to carry the crop, which
  keeps it on the 16-byte boundary D3D11 requires. Whole-texture output is
  unchanged: the existing exact-reference tests pass unmodified, and new tests on
  synthetic textures pin the crop against a known pattern with no screen needed.
  On a region frame the D3D11 and D3D12 preprocessors now produce one tensor.

- **`to_cupy()`, `to_torch()` and `to_dlpack()` never worked, on any machine.**
  Never released — the bug and the feature are both new in 2.6 — but it is
  recorded here because of how it hid. Choosing the CUDA device is an equality
  test between the tensor's adapter LUID and the device's, and the device side
  was read from CuPy's `getDeviceProperties()["luid"]`. CuPy converts that
  fixed-size `char luid[8]` field as though it were a C string, so the value
  stops at the first zero byte — and a LUID almost always has several. The
  RTX 4060 here reports `3234010000000000` and CuPy returns three bytes, so
  **the comparison could never succeed on any adapter.** Every export raised
  `CrossAdapterRequired`, whose message advises transferring the frame to the
  CUDA adapter — impossible to act on when the tensor is already on it, as it
  is on any single-adapter NVIDIA desktop.

  Fixed by asking the driver instead: `cuDeviceGetLuid` from `nvcuda.dll`
  returns the whole 8-byte field. `examples/gpu_tensor_to_cupy.py` had always
  done this correctly, and `TensorTransfer.destination_luid` already documented
  it as the thing to pair with; the regression was in re-implementing the
  example rather than calling it. `tests/test_gpu_tensor_export.py` now pins
  the library's comparison against the example's, so the two cannot diverge
  unnoticed again, and two of its tests fail against the shipped version.


## [2.5.0] - 2026-09-13

**Everything that made RapidShot worth choosing, without the toolchain.** 2.4.0
made the hybrid path work end to end; this release makes it reachable. The GPU
tensor, cross-adapter transfer and AVX2 kernels -- every figure in ROADMAP
section 3 that justifies choosing this library -- sat behind a Rust toolchain
and the MSVC build tools, which most users will never install. Now:

- `pip install rapidshot[native]` -- one prebuilt `abi3` wheel for Python 3.9
  onward, no Rust.
- `import rapidshot.dxcam_compat as dxcam` -- an existing DXcam project
  switches by changing one import.
- `rapidshot.diagnose()` -- one command that answers most "it does not work"
  reports.

**Recovery you can observe.** Capture has long survived mode changes, monitors
coming and going and device resets, but never said so. `camera.generation`,
`recovery_count` and `last_recovery_reason` now do, and every frame is stamped
with the generation it came from, so a cached preprocessor knows when to
rebuild.

**The first measurement of what the GPU work is for.** Screen pixels to a
model-ready CUDA tensor, every library timed against one clock by decoding a
frame ID out of the captured pixels. On a hybrid 2560x1600 laptop, medians of
three passes: `grab()` returns 30% more unique frames than DXcam with pixels 8%
younger, and `nvidia_gpu=True` does it at half DXcam's CPU -- having lost the
capture-only frame-rate comparison to it. The cross-adapter path is a trade on
that hardware: 45% less CPU, but capped near 80 frames a second, fewer than
DXcam. Carried on through a trained YOLO11n on the RTX 4060, the lead narrows
but holds: every RapidShot path beat DXcam on every one of three passes, with up
to 20% more frames, pixels up to 9% younger when inference completes, and up to
a third less CPU per frame. One machine; ROADMAP section 7.0 carries the
caveats.

**A silent-corruption fix for anyone on NumPy 2.** `np.array(frame, copy=True)`
returned a view of a pooled buffer that the next capture overwrote.

### Fixed

- **The cursor position was reported in desktop coordinates.** DXGI reports the
  pointer against the whole duplicated output, and `Frame.cursor.position`
  passed that through unchanged — so on any off-origin region capture it named
  a point somewhere else entirely, wrong in exactly the case nobody checks by
  hand. It is now in frame coordinates, the same rule `dirty_rects` follows. A
  position outside the frame is kept and shifted, not dropped or clamped: a
  cursor whose hotspot sits just past the edge still draws pixels inside the
  region, and clamping would claim the pointer is somewhere it is not.
  `position is None` still means DXGI reported no position, which is a
  different answer from `visible=False`. Verified live against `GetCursorPos`:
  a full-output capture returns the desktop position unchanged, and a
  `(300, 200, 900, 700)` region turns a pointer at `(1328, 784)` into
  `(1028, 584)`.

- **Moved regions were invisible to the dirty-rect path.** DXGI reports regions
  the compositor *moved* -- a scroll, a window drag -- separately from the ones
  it redrew, and does not repeat them in the dirty rects. `GetFrameMoveRects`
  was declared but never called, so patching a frame by dirty rect alone could
  leave a moved region showing the previous contents, and `changed_fraction`
  reported a scroll as no change at all. Move rects are now read alongside the
  dirty rects, exposed as `frame.move_rects`, counted in `changed_fraction`,
  and a frame carrying any of them falls back to converting the whole frame
  rather than patching.

  **Measured first, as the review asked.** On Windows 11 at 2560x1600, across
  3,768 frames of window dragging and real page scrolling, DWM reported **zero**
  move rects, with the metadata readable on every frame -- a fully composited
  desktop leaves nothing for a screen-to-screen blit to optimise. So the
  full-convert fallback is correctness insurance for configurations where that
  is not true, not a path this hardware takes. The extra metadata read costs
  7.9 us, 0.13% of a 6.05 ms `grab()`.

- **Continuous BGRA capture stopped after `pool_size_frames` frames.** The
  frame queue was bounded by `max_buffer_len` (64) while backed by a pool of 4,
  and nothing returned a buffer until the queue reached 64 -- which it could
  never do. The queue is now bounded by what the pool can spare, leaving one
  buffer free for the next capture. Other colour modes are unaffected and keep
  the full `max_buffer_len`: their frames come from the output pool, which falls
  back to allocating. Verified live with nobody reading at all: 173 frames in
  three seconds at `pool_size_frames=4` where it previously produced 4 and
  froze, and 116 at `pool_size_frames=2`.

- **`grab()` on BGRA has no allocating fallback**, which the README claimed it
  did. With a conversion the output pool running dry falls back to allocating;
  BGRA hands back the staging buffer itself, so once every buffer is out
  `grab()` returns None until one is released. Measured: 30 unreleased BGRA
  grabs at `pool_size_frames=2` gave 2 frames and then None, where RGB kept
  going. Documented rather than changed -- the fallback would have to hand back
  an unpooled array, which is the aliasing hazard pooling exists to prevent.

- **A failing timer wait looked like a normal tick.** `util/timer.py` declared
  none of its Windows functions, so ctypes read `WaitForSingleObject`'s DWORD
  return as a signed 32-bit int: `WAIT_FAILED` is `0xFFFFFFFF`, which comes
  back as `-1`, so the capture thread's `res == WAIT_FAILED` check could never
  be true. `CreateWaitableTimerExW` returns a pointer-sized HANDLE that the
  same default would truncate. Both are now declared, on a privately opened
  `kernel32` rather than `ctypes.windll`, whose per-DLL cache is shared with
  every other library in the process -- `util/io.py` was setting `argtypes` on
  that shared object on every call, and now declares its functions once on its
  own handles. The dead `get_monitor_name_by_handle` is gone.

- **`IDXGIOutputDuplication::GetDesc` was declared without its parameter**, so
  calling it would have let DXGI write a 36-byte `DXGI_OUTDUPL_DESC` through
  whatever the argument register happened to hold. The vtable slot was the
  right size, so nothing else was affected, and nothing calls it yet -- which
  is the only reason this never fired. `DXGI_OUTDUPL_DESC`, `DXGI_MODE_DESC`
  and `DXGI_RATIONAL` are now declared and the call works: verified live,
  returning 2560x1600 at 165 Hz for this display.

- **`grab(region=...)` allocated a staging buffer per frame** whenever the
  region's shape did not match the pool's. The allocation is cheap but filling
  it is not: every page faults on first touch, measured at 0.15 ms for a
  400x400 region and 1.9 ms at 2560x1600 -- 77-94% of the cost of writing the
  buffer at all, the same effect `pool_output` exists to avoid. The buffer is
  now reused across grabs, but **only for converting colour modes**, where it
  is a pure intermediate. BGRA does no conversion, so that buffer *is* the
  frame handed back, and reusing it would give successive callers the same
  memory; BGRA keeps allocating.

- **Library warnings went to stdout.** `processor/base.py` and
  `memory_pool.py` used `print()` for stale-dependency warnings, backend
  fallbacks and pool errors, which no application can silence or route. They
  use the module logger now, and a test parses the package with `ast` to keep
  `print()` out of it.

- **`Output.__post_init__` claimed process-wide DPI awareness silently**, on
  every `Output` constructed, discarding the result. RapidShot does need it --
  a DPI-unaware process is fed virtualised desktop coordinates, which would
  disagree with the size of the texture Desktop Duplication hands back -- but
  it is a process-wide setting that Windows allows to be set once, and
  claiming it is the host application's decision. It is now attempted once per
  process, and says what happened: a host that has already set a different
  awareness gets a warning naming the consequence instead of silently wrong
  coordinates on a scaled display. A Python process is already per-monitor
  aware from `python.exe`'s manifest, so this has always been a no-op there;
  it matters for an embedded interpreter.

- **`examples/verify_cross_adapter.py` described a check it no longer makes.**
  Its docstring said the comparison was against the CPU capture path, and that
  it took two CPU frames per attempt and compared only when they matched. It
  actually compares the destination readback against a source-side readback
  from the same command list, and uses a CPU capture only for a mean-colour
  sanity check it prints rather than asserts. The docstring now says that.

- **Every COM pointer was released twice.** `Device.release()`,
  `StageSurface.release()` and `Duplicator.release()` each called `.Release()`
  on a comtypes pointer and then dropped it -- but comtypes issues `Release`
  itself when the Python object goes away, so one reference produced two
  decrements. Measured on this machine against a real D3D11 device: an explicit
  `Release()` followed by dropping the pointer took the refcount down by two,
  dropping it alone by one, and `Device.release()` as a whole moved it by three
  where two is correct. Over-releasing frees the object while other holders
  still have valid pointers, so what happens next depends on who touches it
  first -- which is why this survived. The duplicator had the same fault on the
  intermediate `IDXGIResource` in `update_frame()`, where it corrupted the
  desktop surface's refcount outright; that one was fixed in 2.4.0, this is the
  rest of them. Dropping the reference is now the release. Verified live: 25
  create/grab/release cycles left the process handle count flat.

- **The factory could be built more than once.** `get_factory()` and the
  `Singleton` metaclass both tested for an existing instance and then created
  one, with nothing in between. Constructing `RapidshotFactory` enumerates DXGI
  adapters and opens a D3D11 device per adapter, so the losing thread's devices
  stayed open: with eight threads calling `create()` at once, eight factories
  were built and seven discarded. Both are now double-checked under a lock, and
  `reset()` holds it across the teardown so a concurrent `get_factory()` cannot
  be handed the factory being reset.

- **`Frame.release()` is now serialised.** Two threads could both pass the
  released check, run every drain twice and hand the same DXGI frame back
  twice. This is a real race in the language, but not one that could be
  provoked here: 24,000 concurrent releases with the GIL switch interval at a
  nanosecond produced no double release, because CPython's swap-and-take made
  the hand-off effectively atomic. The lock makes it correct by construction
  rather than by accident of the GIL -- which is what a free-threaded build
  removes. It costs 0.68 us per construct-and-release, against the 7.6 ms CPU
  path this type exists to avoid.

- **`stop()` tidied up after a capture thread that was still running.** It
  waited ten seconds for the thread and then carried on regardless: closing the
  timer handle that thread closes again on its way out -- a second
  `CloseHandle` on a handle Windows may already have reissued to something
  unrelated -- and setting the frame queue to `None` underneath a thread still
  appending to it, which faults it into the catch-all that marks the camera
  permanently failed. The same double close happened whenever `stop()` was
  called *from* the capture thread, where the join is skipped entirely.
  `stop()` now leaves both to the thread in those cases and returns `False`
  rather than `None`, `start()` refuses to launch a second thread alongside a
  surviving one, and `release()` says out loud that it is tearing down
  resources still in use. Verified live: a capture thread wedged behind the
  duplication lock left the timer handle and queue untouched, refused a
  restart, and exited cleanly once unblocked.

- **Queued frames survived a mid-capture rebuild.** `_initialize_resources()`
  cleared the continuous-mode queue only when `continuous_mode` was True -- a
  flag nothing has ever set, so the block never ran -- and did it after the
  pool those buffers belong to had already been destroyed, so the check-ins
  would have been refused and the buffers dropped rather than recycled. Frames
  captured before a display change therefore stayed queued, and
  `get_latest_frame()` handed them out as current. The drain now happens before
  the pool is destroyed, is shared with `stop()` and `_rebuild_frame_buffer()`,
  and no longer consults the dead flag, which is removed. Verified live on a
  real rebuild: every check-in preceded the pool's destruction.

- **`get_latest_frame()` handed back memory the pool could recycle.** It
  returned the newest queued buffer's array without taking the frame out of the
  queue, so the producer stayed free to evict that entry and release it, and
  the next capture then wrote over the frame the caller was still reading --
  silently, with nothing raising. `stop()` did the same to every queued buffer
  at once. The frame is now copied out of the queue and is the caller's to
  keep. `get_latest_frame_buffer()` is the zero-copy alternative: it hands over
  the buffer itself, along with the duty to `release()` it, and the DXcam
  shim's `get_latest_frame_view()` now uses it -- which also makes that view's
  retirement real, where before it held a plain array whose absent `release()`
  made `_retire_view()` a no-op.

  This also unblocks continuous BGRA capture, which stalled after
  `pool_size_frames` frames: the queue is bounded by `max_buffer_len` (64) but
  backed by a pool of 4, and nothing returned a buffer until the queue reached
  64, which it could never do. Verified live -- twelve reads at
  `pool_size_frames=2` gave two distinct frames before and twelve after, and no
  frame changed while capture kept running or after `stop()`. A consumer that
  stops reading can still fill the queue and stall the producer; the queue
  bound itself is not fixed.

- **A rotated display corrupted frames on the CuPy path.** `cp.rot90` returns a
  view, and `process()` passed it on two different wrong ways. At 180° the
  shape is unchanged, so the pooled buffer was assigned from a view of itself
  -- an overlapping device copy, which CuPy's elementwise kernel tears, unlike
  NumPy's overlap-safe assignment. At 90° and 270° the view was returned with
  the pooled flag cleared, so `_grab()` checked the buffer back in while the
  caller still pointed into it. Rotation now copies, as the NumPy path does.
  `.copy()` rather than `ascontiguousarray`, which hands a contiguous view
  straight back -- true of a 1x1 region, where both flips are no-ops. Covered
  by tests that run NumPy in CuPy's place, so they need no GPU; not yet
  verified on a physically rotated display or a real device.

- **`native.probe_onnxruntime()` no longer loads a DLL by bare name.** With no
  argument it passed `"onnxruntime.dll"` to `LoadLibraryW`, which walks the DLL
  search path. On Windows 11 that found the OS's own System32 copy (1.17), not
  the installed package's, and printed a line per unsupported API version; on
  machines without that copy the search reaches the working directory and
  `PATH`, where a planted DLL would run. `capabilities()` and `diagnose()` call
  it, so any diagnostic did that search. It now probes the DLL shipped with the
  installed `onnxruntime` package, loads nothing if there is none, and only
  loads an explicit path that names an existing file, resolved to an absolute
  one. Verified live: the report now shows 1.30.0 from the package.

- **`shot(region=...)` changed the camera's region for good.** It validated the
  region with the method that also assigns it, so a one-off shot of a corner
  became the region every later `grab()` and `start()` captured. `shot()` now
  validates without adopting it, as `grab()` already did.

- **`start(delay=...)` documented milliseconds and slept seconds.**
  `time.sleep(delay)` takes seconds, so `delay=500` meant as half a second
  waited over eight minutes. The code is unchanged -- seconds is what it always
  did, what DXcam means, and what the DXcam shim passes through -- and the
  docstring now says so. A negative or non-numeric delay raises `ValueError`.

- **Single-shot capture raced the capture thread.** `grab()` was meant to
  redirect to `get_latest_frame()` while `start()` ran, but the flag it tested,
  `continuous_mode`, was never set anywhere -- so it called `AcquireNextFrame`
  on the same duplication as the capture thread. `shot()` and `grab_frame()`
  had no check at all, and nothing serialised duplicator use between threads:
  `_capture_lock` guarded only the frame deque. All three now raise
  `RuntimeError` while continuous capture runs (a redirect would hand code
  written for `grab()` a plain array with no `release()`), and every use of the
  duplicator, staging surface and context -- grab, shot, `grab_frame`,
  rebuild, `release()` -- goes through one re-entrant lock. Verified live: two
  threads grabbing at once captured ~280 frames with no errors and no rebuilds.

- **Rotated displays mapped the capture region outside the texture.**
  `region_to_memory_region` reversed the 90° and 270° axes by the wrong
  dimension of the native-orientation texture. On any non-square panel a
  full-screen region became a box with a negative or out-of-range edge -- a
  1080x1920 portrait desktop at 270° gave a left edge of -840 -- and
  `CopySubresourceRegion` silently skipped the copy, so capture returned a
  stale frame. The existing test used only interior regions, where the error
  stays in bounds, and took its expected values from the same formula. New
  tests check that a full-screen region maps to the whole texture, that every
  valid region stays inside it, and that every texel round-trips through the
  texture-to-desktop mapping Microsoft's Desktop Duplication sample uses. Not
  yet verified on a physically rotated display.

- **`create()` returned a camera built with different settings.** Cameras were
  cached by device, output and `prefer_integrated` alone, so
  `create(output_color="BGRA")` after an RGB camera on the same output got the
  RGB camera back, as did a different region, `nvidia_gpu`, pool or timeout
  setting. A repeat request with the same settings still shares the camera; a
  different one now raises `ConfigurationError` naming what differs.

- **`rapidshot.create()` could return a camera that had already been released**,
  which never captures again: every `grab()` returned `None`, with no error. The
  factory caches cameras weakly, so a released one stayed cached for as long as
  anything referenced it -- and in `camera.release(); camera = rapidshot.create()`
  the old object is still bound when `create()` runs. `clean_up()` released
  cameras without evicting them either. Any second camera in a process was
  affected, including one made through the DXcam shim. Present in 2.4.0 and
  earlier; found by a live smoke test of the shim. `ScreenCapture.released` now
  says whether `release()` has run, and `create()` builds a new camera in place
  of a released one.

- **Pillow 12 triggered a warning that Pillow was too old.** The processor's
  dependency checks compared version strings, and `"12.3.0" < "9.0.0"` is True
  as text. NumPy, Pillow, OpenCV and CuPy versions are now compared
  numerically; OpenCV 10 would have hit the same false alarm.

- **`np.array(frame, copy=True)` returned a view of a pooled buffer.**
  `PooledBuffer.__array__` accepted NumPy's `copy` argument and ignored it.
  NumPy 2 forwards `copy` and trusts the answer, so an explicit copy request
  handed back a view of a buffer the pool was about to reuse: the caller held
  what looked like its own array, the next capture overwrote it, and nothing
  raised -- exactly the failure pooling is documented to prevent. Verified
  aliasing on numpy 2.5.1.

  It predates everything else in this release and affects anyone who has
  written `np.array(frame, copy=True)` against a pooled buffer since NumPy 2.
  `frame.copy()` and `np.asarray(frame).copy()` were always correct. Found by
  the DXcam compatibility layer's tests, whose whole safety story is copying a
  frame out before releasing it. Regression tests cover the copy, the
  zero-copy default and dtype conversion.

- **The release performance gate had stopped gating anything.**
  `RELEASING.md` step 4 named `benchmarks/baseline.json`, which is Machine A.
  Run on Machine B the suite compared correctly, detected the hardware
  mismatch, and declined to gate -- so the release step printed a full table in
  which every verdict was indicative and no result could fail. The suite was
  right each time; the instructions pointed it at the wrong file. Nothing was
  broken and nothing was verified, which is the failure mode worth naming: a
  gate that always passes still gets quoted as evidence that it passed.

  `--compare auto` now selects the committed baseline recorded on the current
  host and **exits non-zero if there is none**, rather than falling back to
  another machine's file. `RELEASING.md` and the pull request template point at
  it. Matching an explicit path still works and still reports indicative
  verdicts, which is the right behaviour for a deliberate cross-machine look.

### Added

- **`rapidshot-native`, the prebuilt extension.** `pip install
  rapidshot[native]` and the GPU tensor, cross-adapter transfer and AVX2
  kernels are present, with no Rust toolchain and no MSVC build tools.

  This was the largest gap between what the library can do and what a `pip
  install` could reach: every headline measurement sat behind a build step most
  users will not perform, so the features they justify went unused.

  **One wheel, not a matrix.** The crate already carried `pyo3/abi3-py39`, so a
  single `cp39-abi3-win_amd64` wheel serves Python 3.9 and every later version
  -- including CPython releases that do not exist yet. A per-version matrix
  would have produced six near-identical wheels and a maintenance burden that
  grows with each Python release; CI fails the build if the abi3 tag is ever
  lost, because a version-locked wheel installs happily and breaks silently on
  the next interpreter.

  **A separate distribution on a separate tag** (`native-v*`, published by
  `release-native.yml`). `rapidshot` stays `py3-none-any`, so the guard that
  fails the main release if a compiled artefact appears inside it is preserved
  rather than argued with -- that guard exists because a `*.pyd` glob once
  swept a locally built extension into a platform-neutral wheel. The two
  version independently: the Rust changes on its own schedule, and lockstep
  would republish an identical binary under a new number every release.

  **A local build takes precedence over an installed wheel.** Both present is
  the normal state for a contributor who installed the wheel first and later
  built from source; if the wheel won, every `cargo build` would appear to do
  nothing. `native.build_info()` reports which is loaded under `source`.

  `BUILD_HINT` now leads with the wheel. It previously offered only "install
  Rust and the MSVC build tools", which is part of why the extension went
  unused -- the easy route was not mentioned because it did not exist.

  Verified by installing both wheels into a clean environment **outside the
  repository**: `rapidshot.native.is_available()` returns True, the AVX2
  swizzle is byte-exact against NumPy, and `probe_cross_adapter()` reports
  `representative: true` from the Intel iGPU to the RTX 4060.

  **Published 2026-09-13 as `native-v0.1.0`**, after this release was drafted:
  PyPI serves `rapidshot_native-0.1.0-cp39-abi3-win_amd64.whl`, verified by
  installing it from PyPI into a clean environment. It stays out of the `all`
  extra for now -- adding it only takes effect on a `rapidshot` release, so it
  rides with the next one. Note the wheel needs **this** release: discovery
  lives in `rapidshot.native`, which 2.4.0 predates, so the wheel reports
  `is_available() == False` against the previously published RapidShot.

- **`rapidshot.dxcam_compat`: DXcam code runs by changing one import.**
  `import rapidshot.dxcam_compat as dxcam` provides `create()`,
  `device_info()`, `output_info()`, `reset()`, `clean_up()`, and a camera with
  DXcam's methods and the attributes DXcam code reads.

  `grab()` returns a plain `ndarray`, which costs one copy per frame, on
  purpose: DXcam callers never release a frame, and a pooled buffer must be
  released, so the shim copies out and releases at once. `grab_view()` and
  `get_latest_frame_view()` are genuinely zero-copy, because DXcam's "valid
  until the next grab" contract is exactly a pooled buffer's lifetime. As with
  DXcam, a view kept past the next grab silently shows whatever frame its
  buffer holds next; measured against live capture, not assumed. `camera.rapidshot_camera`
  exposes the camera underneath, so a project can migrate one call site at a
  time.

- **`rapidshot.capabilities()` and `rapidshot.diagnose()`.** One report --
  version, where the native extension was loaded from, adapter topology and
  whether it is hybrid, what the extension can do here, optional dependency
  versions -- in place of six scattered probes a user had to run and paste in
  the right order. `capabilities()` returns a dict; `diagnose()` renders it for
  an issue report.

  Neither raises. Each section is independent and reports its own failure,
  because the machine where this matters most is the one where something is
  already broken. The cross-adapter probe is opt-in (`probe_gpu=True`): it
  creates D3D devices and allocates a shared heap, and a diagnostic should not
  be able to destabilise the machine it is diagnosing.

- **Recovery is observable, not only survivable.** The rebuild machinery --
  bounded retries, backoff -- already existed, but nothing told a caller it had
  run. A consumer holding a `GpuPreprocessor12` or `CrossAdapterTransfer` built
  from an earlier frame had no signal that the duplicator underneath had been
  replaced and might now differ in size, rotation or format.

  `camera.generation` and `camera.recovery_count` count successful rebuilds,
  `camera.last_recovery_reason` says why the latest one was scheduled, and all
  seven rebuild triggers record a cause. The generation moves only on success,
  so a failed attempt that will be retried does not invalidate anyone's cache
  for nothing.

- **`Frame` gains `sequence`, `generation`, `changed_fraction`, `age_ms` and
  `cursor`.** `generation` pins each frame to one side of a rebuild, and
  `sequence` identifies it for the camera's whole life, continuing across
  recoveries.

  `changed_fraction` unions the dirty rects rather than summing them. Drivers
  do report overlapping regions, and a summed area can exceed the frame --
  sending a consumer that thresholds on "more than 90% changed" down the
  full-frame path for a frame that barely moved. An empty list reads as `1.0`,
  because no rects is no information.

  `age_ms` is measured from the present timestamp, so it is how old the pixels
  are rather than how long a call took. `cursor` is a `CursorInfo` snapshot --
  position, hotspot, raw shape and its encoding -- where only visibility was
  surfaced before, and anything more meant the raw COM structures from
  `grab_cursor()`.

- **`rapidshot.profiling.Profiler`.** Stage timings and frame health from a
  capture loop, as `report()` for a human, `summary()` for asserting on, and
  `json()` for storing beside a baseline. It reports percentiles and a minimum,
  never a mean -- background load can only make a sample slower, so the
  minimum is the least contaminated estimate and the tail is what a real-time
  consumer feels. Any stage under 30 samples is labelled `low_confidence`. It
  also records `coalesced_updates_missed` and mid-run recoveries, because a
  loop can look fast while dropping most of what it was meant to capture, and
  wall clock alone cannot tell the two apart.

- **`CrossAdapterTransfer` exposes what the extension already exported:**
  `transfer_async_with_reference()` with `read_back_source()`,
  `probe_transfer_phases()`, and `submission_quarantined`. The Python wrapper
  listed its methods explicitly with no passthrough, so an async transfer's
  pixels could not be verified from Python at all.
  `transfer_async_with_reference()` defers the frame's release until its fence
  completes, as `transfer_async()` does.

- **The version number is declared once**, in `rapidshot/_version.py`.
  `pyproject.toml` reads it through `[tool.setuptools.dynamic]`, `setup.py`
  parses it out of the AST, and `rapidshot.__version__` re-exports it. It was
  previously written out in all three; the release workflow checked each
  against the git tag but never against each other, so two could agree while
  the third drifted, and nothing failed until a release was being cut.

  `_version.py` is deliberately import-free, so the build backend can read the
  literal without importing `rapidshot` -- which needs Windows COM, and would
  turn a version read into a release-day failure with no local reproduction.
  `tests/test_version.py` fails if a second declaration appears anywhere in the
  package, if `pyproject.toml` or `setup.py` goes back to repeating it, or if
  `_version.py` grows an import.

- **`native_extension` in the recorded machine block.** `baseline.json` is
  recorded with the optional native extension and `baseline-nonative.json`
  without it, and comparing across that line reports every conversion row
  6-20x slower on every run -- the hazard `ci.yml` already routes around by
  hand. Nothing in a recording said which side it came from, so the two were
  distinguishable only by filename, and a chooser cannot read a naming
  convention. Absent on older recordings, which is treated as unknown: it
  cannot disqualify a baseline on its own, and it cannot break a tie either.

  Ambiguity fails loudly rather than picking one. Two equally valid baselines
  resolved by directory order would make a verdict depend on `glob()`, which is
  the kind of invisible coupling this suite exists to remove.

### Documentation

- **The 2.5 APIs are in the README.** None of `capabilities()` /
  `diagnose()`, the DXcam shim, the profiler, observable recovery or the new
  `Frame` fields appeared there. Each now has a section or a row, with the
  behaviour that matters when using it: the shim's one copy per frame and why
  `grab_view()` avoids it, the generation check that decides when to rebuild a
  cached preprocessor, and why the profiler will not report a mean.

- **The README compares libraries past `grab()` for the first time.** A new
  *Desktop to model* section carries the pixel-age table, and the introduction
  no longer says only that RapidShot loses the frame-rate column -- true of
  capture alone, and not of the workload the GPU paths exist for. It keeps the
  caveats that bound it: one hybrid machine, submission age rather than photon
  age, and nothing yet past the tensor.

- **ROADMAP section 7.0 agreed with itself only in places.** Its open-items
  list still named the DXcam WGC backend, the GPU-side semaphore path, the
  per-stage breakdown and the QPC frequency as missing, when the pixel-age
  recording contains all four; it called the agent benchmark unbuilt when
  `section7.py --category agent` exists; and it gave the inference table's
  stand-in model as the harness default after the fallback had been removed.
  The list now matches the recordings, the call-duration caveats sit with the
  tables they describe, and the source rate is given as a recorded median
  rather than a single figure.

- **The README's CUDA loop could never run its own `None` check.** It sat
  inside `with camera.grab_frame() as frame:`, but `grab_frame()` returns
  `None` when nothing changed and `with None` raises `TypeError`, so the loop
  crashed on the first still frame. The examples now check before the `with`,
  and the GPU-resident section says why.

- **ROADMAP sections 7.0 and 7.1 record what was measured and delivered**,
  including one correction made in the open: an earlier revision claimed no
  `cuImportExternalSemaphore` glue existed and made building it the top
  follow-up, when `tests/test_cross_adapter.py` already had working producer
  and consumer implementations and section 6.1 had verified the mechanism a
  fortnight earlier.

- **`ROADMAP.md` section 7 rewritten as a staged 2.5 → 3.0 plan.** It was a flat
  bullet list of "later stages" with no ordering rationale, which is how a
  roadmap turns into a wish list.

  The plan now leads with **section 7.0: build the AI-ingestion benchmark before
  any of the features below it.** The only cross-library benchmark this project
  has measures `grab()` — OS pixels to a CPU array — which is the path where
  RapidShot's advantage is smallest and where it loses the frame-rate column
  outright. Nothing measures *present → model-ready CUDA tensor*, which is what
  the GPU work exists for. Until that number exists, ordering `GpuConverter`,
  Torch interop, FP16, multi-ROI and DLPack against each other is guesswork.

  Also recorded: measure pixel *age* rather than call duration, via a controlled
  visual latency source that encodes a frame ID into the pixels so every library
  can be timed against one clock — `Frame.timestamp_qpc` gives RapidShot an
  advantage the others cannot match, which makes it useless for a fair
  comparison without one.

  Several proposals were corrected rather than adopted as written: the hardware
  encoder cannot branch off `GpuPreprocessor12` (it emits an NCHW float32 ML
  tensor, not an encoder input); ROI scheduling does not reduce DXGI capture
  work, only downstream processing; dirty rects carry no window identity, so
  they cannot track windows; multi-monitor "synchronisation" is alignment within
  a tolerance, since monitors present independently; a Windows `HANDLE` cannot
  be sent over a socket; and QPC is a sub-microsecond interval timer, not a
  nanosecond-accurate synchronised clock.

  The native C ABI is recorded as a **reversal with its reason stated**: section
  8 rejected a native core on the measurement that the Python/COM binding costs
  0.003 ms/frame. That measurement stands. The new argument is embedding, not
  speed — a C/C++ host such as OBS cannot put Python in its capture path at any
  speed. Section 8 gained explicit rejections for a YAML/DSL pipeline layer, A/V
  production features, Game Capture-style API injection, and adaptive
  backpressure.

- **`README.md` rewritten.** It carried numbers that were never in the files it
  cited, and claims nothing measured supported.

  The worst was the compatibility table: it listed **hybrid / switchable
  graphics as "Not tested"**, disclaiming the configuration 2.4.0 exists to
  serve, six days after `verify_cross_adapter.py` moved five frames Intel to
  RTX 4060 byte-exact on exactly that hardware.

  The "Second machine, RTX 4060" table attributed four of its six figures to
  `baseline-rtx4060.json`, which never contained them at any point in its
  history -- BGRA to RGB quoted 0.198 ms against a recorded 0.235, and the GPU
  dispatch row quoted 0.070 ms for a benchmark that measures *submission* cost
  and recorded 0.001. Elsewhere: "6 recordings, 0.17-0.77 ms" in one paragraph
  and "seven recordings, 0.17-0.83 ms" in another; "9.4 ms" for a no-extension
  GRAY conversion the file records as 6.878; conversion described as "pure
  NumPy" two sections after the AVX2 kernels it actually uses; a cursor example
  that could not run, referencing undefined constants and returning a variable
  it never assigns; and benchmarking instructions still teaching
  `--compare baseline.json`, the pattern that stopped the release gate gating.

  Cut: "built for feeding models, not for saving screenshots", "comprehensive
  cursor capture capabilities", "designed to provide objective performance
  measurements", "colour conversion is essentially free" (it is 0.30 ms), and
  the inherited fork boilerplate that advertised "NVIDIA GPU acceleration" two
  bullets below the entry explaining what that actually is.

  Every figure now names the committed file it came from.


- **`ROADMAP.md` still said 2.3.0 was the tagged release** and listed the
  asynchronous shared fence as the piece of section 6.1 still outstanding,
  which 2.4.0 shipped. It also described Machine B as being in discrete-only
  mode, which stopped being true on 2026-08-22 when the MUX was switched to
  Optimus -- the change the section 6.1 verification depended on. Release
  status, the per-release table, section 6.1's state and the machine
  description are now current, and 2.4.0 is recorded as confirmed live rather
  than as unverifiable from the tree.

- **`README.md` documented `transfer()` and nothing after it.** The async path,
  the GPU-side wait through `shared_fence_handle`, and the consumer handshake
  were all shipped and none appeared, so the front page described a blocking
  copy as the whole story. Added, with the measurements attached: 7-14% for the
  GPU-side wait, and 28 of 60 frames wrong without the handshake.

- **Recorded the one thing not to do next.** Section 6.1 now says that another
  round of D3D12 synchronisation work needs a measurement or a user report
  first, and names prebuilt native wheels as the larger return -- every figure
  in section 3 that makes this library worth choosing sits behind an extension
  a `pip install` cannot currently reach.

### Measured

- **The direct single-adapter GPU path, which had never run.** Every ingestion
  figure in the README was taken on a hybrid laptop, where the direct path fails
  with `CrossAdapterRequired` -- no CUDA device owns the adapter the frame was
  captured on. Re-measured with the MUX in discrete-only mode so the RTX 4060
  drives the display: verified byte-exact, then **31.4 ms pixel age p50, 6.7 ms
  CPU per frame, zero host-to-device bytes**. That is the youngest pixel age
  measured anywhere in this project -- 2.2 ms ahead of the best hybrid path and
  5.2 ms ahead of DXcam. One 8-second pass in a different machine configuration,
  so its frame-rate column is not comparable with the hybrid table; pixel age
  and CPU per frame are.

- **The hybrid ingestion figures reproduced.** A single 8-second pass per path
  landed within a few percent of the committed medians of three: `grab()` at
  +37% unique frames over DXcam against the recorded 30%, pixel age 7.4% younger
  against the recorded 8%, and the cross-adapter path at 59% less CPU against
  the recorded 45%.

### Benchmarks

- **Pixel age, measured against one clock.** `native/src/bin/latency_source.rs`
  is a D3D11 source that encodes an incrementing frame ID into the image and
  records `frame_id -> QPC` at every `Present()`. Each path decodes the ID from
  what it captured, so latency is how old the pixels were -- not how long a
  call took -- and every library is timed on the same clock. `Frame`'s own
  present timestamp would have given RapidShot an advantage no other library
  could match. Run through `benchmarks/section7.py`; recorded in
  `benchmarks/section7-ingestion-machineB.json`.

  Machine B, 2560x1600 at 165 Hz, pixels to a `(1, 3, 640, 640)` FP16 tensor on
  CUDA, medians across 3 passes of 8 s per path. `grab()` returns **140.5**
  unique frames per second against DXcam's 108.2 (+30%) with pixels **3.0 ms
  (8%) younger**, and `nvidia_gpu=True` returns 128.8 at **4.4 ms of CPU per
  frame against 8.9**; both beat DXcam on frames, age and CPU on every pass.
  The cross-adapter paths are capped near **80 frames a second**, 25% fewer
  than DXcam, while costing 45% less CPU and still returning younger pixels;
  the GPU-side semaphore variant gains no latency there and costs more CPU than
  DXcam.

  A single 5 s pass the day before had the cross-adapter paths level with
  DXcam and the semaphore path as the lowest-latency one. The cross-adapter
  paths reproduced within 2%; everything reading frames back to the CPU ran
  38-56% faster in the second session, for reasons not established. The 3-pass
  recording replaces it, and the claims that did not survive were withdrawn.

- **Call duration from capture to tensor, and through inference**
  (`benchmarks/ai_ingestion.py`, `benchmarks/ai_pipeline.py`). Every path is
  verified against a float64 NumPy reference taken from the same frame, and the
  GPU paths feed ONNX Runtime through `io_binding` so they are not charged a
  round trip they exist to avoid. Capture is **80-96% of the end-to-end
  budget**, which settles that capture-path work is worth doing. Cross-adapter
  costs 0.45x DXcam's CPU per frame and moves zero bytes host-to-device, at
  2.7 ms more latency than RapidShot's CPU path; `transfer_async()` does not
  close that gap, as section 6.1 predicted.

  These are call durations, so they are lower bounds on present-to-inference
  latency, and the inference figures use a FLOP-calibrated stand-in rather than
  a trained model -- superseded by the YOLO11n measurement below.

- **Present to inference with a trained YOLO11n, measured as pixel age**
  (`benchmarks/section7-inference-machineB.json`). The official Ultralytics
  weights, exported with Ultralytics' own exporter and run entirely on the RTX
  4060; age is taken when the forward pass completes. Medians across 3 passes of
  8 s per path, every path verified before timing.

  Every RapidShot path beat DXcam on every pass: **10-20% more unique frames,
  pixels 2.6-3.9 ms (6-9%) younger, 5-33% less CPU per frame**, and each path's
  worst pass still beats DXcam's best. Against DXcam's WGC backend and mss the
  frame and age leads hold on every pass too; on CPU one pair's pass ranges
  overlap, and the medians still favour RapidShot. The lead is smaller than at
  the tensor (20% more frames, against 30%) because the loop is synchronous and
  the model's 4-5 ms paces every path. RapidShot's own paths finish within
  1.3 ms of each other, inside their spread.

  The published `yolo11n.onnx` was tried first and is not the recorded model:
  it targets opset 22, for which ONNX Runtime 1.30 has no CUDA `MaxPool`
  kernel, so 7 of its nodes run on the CPU and ORT's spinning thread pool
  dominates the CPU column. It ranked the paths the same way in a trial pass.

  Three harness bugs meant the inference category had never completed a run:
  a provider check no ONNX Runtime session could pass, an input-shape check
  that rejected the published model's symbolic axes, and a verify step that
  still demanded bit-identical tensors after the loop moved to the idiomatic
  resize, failing every CPU path. All three are fixed, and the relaxations are
  recorded in every result.

- **Two apparatus bugs found on the way, both of which flattered or hid a
  result.** The motion source defaulted to 60 fps on a 165 Hz panel, so every
  path reported about 60 unique frames a second and looked like a tie;
  `section7.py` now follows the display's physical refresh and prints the
  achieved rate. And to make every path emit a bit-identical tensor, the CPU
  arms ran an exact rational resize costing 76-86 ms in NumPy against 0.72 ms
  for the `cv2` call a real caller writes -- charging mss, DXcam and RapidShot's
  own CPU path roughly seventy times their true conversion cost, in the GPU
  paths' favour. Each backend now uses its idiomatic resize, within 1/255 of
  the exact reference every path is still verified against.

- **Each library now competes in its best configuration, not its default.**
  `compare_libraries.py` measured RapidShot with its native kernels against
  DXcam and BetterCam on their cv2 path, which is one library's best against
  another's default. Added `rapidshot-numpy` (what a toolchain-free
  `pip install` actually gets), `rapidshot-gpu`, `rapidshot-unpooled`,
  `dxcam-numpy` (DXcam ships a NumPy processor beside its cv2 one) and
  `bettercam-gpu`.

- **The environment block records `cv2`, `cupy` and `cv2_threads`.** It did not,
  and without them a CPU figure is uninterpretable: OpenCV 5.0 defaults to one
  thread per logical core, so `cvtColor` reports ~450% CPU on this 32-thread
  machine while finishing *faster* in wall-clock than the single-threaded
  alternative. The 2026-08-06 recording cannot be reconciled with the current
  one for exactly this reason -- it never recorded which OpenCV it ran.

- **Recorded `benchmarks/library-comparison-machineB.json`**, Machine B at
  2560x1600 on 2.4.0, pooled across five independent full-matrix runs. Kept
  separate from `library-comparison.json` (Machine A, 1080p/100 Hz, 2.1.0)
  because the panels differ and most of the frame-rate gap between them is the
  panel, not the code.

  Pooling changed a conclusion, which is the argument for doing it: on one run
  the AVX2 and NumPy builds were indistinguishable end to end, and across five
  the extension is consistently worth **1.10x** -- real, and nothing like the
  **6.4x** it shows on the synthetic conversion benchmark. At 2560x1600 the
  staging read dominates `grab()`, so making conversion six times cheaper moves
  the total by a tenth. Quoting the synthetic ratio as a user-facing number was
  overselling it.

- **Buffer pooling measured against live capture for the first time**, at
  **1.21x** on fullscreen RGB for about 50 MB -- and nothing at all at region
  size, where both sit at the compositor ceiling. The 1.3-2.1x quoted elsewhere
  came from a synthetic benchmark and does not reproduce in a capture loop.


- **Re-recorded `benchmarks/baseline-rtx4060-hybrid.json` at 2.4.0.** It was
  recorded at 2.3.0, so the only same-machine baseline this host had was a
  version stale. 2.4.0 measured against the old recording was `~ same` on every
  synthetic row, and for the first time with **no NOT COMPARABLE rows** -- both
  sides now sit after the 2.3.0 redefinitions, where the 2.1.0 `baseline.json`
  suppressed two.

  Noise floor verified on the host first: `--self-test` reported 0 of 16
  benchmarks exceeding 1.30x with no code change, max drift 8%, so the default
  threshold clears the measurement error here.

- `baseline-rtx4060.json` (same machine, discrete-only) is **still at 2.3.0**.
  Re-recording it needs the MUX switched out of hybrid, which is a firmware
  change, not a benchmark flag.

## [2.4.0] - 2026-08-22

**The hybrid path works end to end.** Capture runs on the integrated GPU, the
frame crosses to the discrete one, and a CUDA consumer reads it there without
the CPU touching the pixels or the synchronisation. That was the point of
ROADMAP section 6.1 and it had never run on real hardware; a MUX switch on the
development machine made it testable, and the configuration promptly broke
capture entirely, which is where most of this release came from.

**Capture no longer gives up when the display-owning adapter refuses.**
Duplication now tries every adapter rather than assuming the one that owns the
output can duplicate it, keeps adapters with no outputs as candidates, and
explains an all-adapter refusal instead of printing an HRESULT. None of those
four defects would have surfaced without a machine in a state nobody had seen.

**Measurements that had been carried forward stopped being true.** Two entries
in the roadmap said not to bother with things worth ~10% and ~14%, both
recorded accurately on hardware where they were noise and both wrong here. The
harness gained a matching correction: rows whose meaning changed between
releases are no longer compared across that change, and caveats now apply to
improvements as well as regressions, because nobody investigates good news.

### Added

- **`CrossAdapterTransfer.transfer_async()` and the cross-adapter shared
  fence.** `transfer()` blocks until the copy completes, which on a hybrid
  laptop is 85% of it. The async path submits and returns, leaving
  synchronisation to `wait_shared_fence(value)` or to a GPU-side wait on
  `shared_fence_handle` from the destination adapter.

  Measured against a real GPU consumer (BGRA to float32, normalise, reduce over
  the 16.4 MB frame in CuPy), Intel iGPU to RTX 4060 at 2560x1600, two
  interleaved runs:

  | strategy | run 1 | run 2 |
  | --- | --- | --- |
  | blocking + CPU wait | 16.57 ms | 14.81 ms |
  | async + CPU fence wait | -0.9% | +2.5% |
  | async + **GPU semaphore** | **+14.2%** | **+7.5%** |

  **The CPU-side async wait buys nothing against a GPU consumer.** The gain is
  in `shared_fence_handle`: CUDA imports the D3D12 fence with
  `cuImportExternalSemaphore` and waits on it in a stream, so no CPU is
  involved in the handoff. Verified 6/6 frames byte-exact through a GPU-side
  wait, with the fence created on the Intel device and imported by CUDA on the
  NVIDIA one.

  Quote 7-14%, not a point estimate: live capture varies and two runs disagreed
  by a factor of two on the margin. An earlier synthetic benchmark reported 42%
  using a CPU busy-loop as the consumer; that is real for a CPU-bound caller
  and does not survive a GPU-bound one, which is what this feature exists for.

  `transfer()` still blocks and remains the default. The async path pipelines
  to depth one: the command allocator cannot be reset while the GPU reads it,
  so it waits for the previous submission before recording.
- **`set_consumer_fence()` / `wait_for_consumer()`** let the producer wait for
  an asynchronous consumer before reusing the shared destination buffer. Every
  transfer writes the same buffer and `shared_fence` only reports that the copy
  finished, so a consumer still reading frame N could be overwritten by the
  copy for N+1. The wait is queued on the source queue, so it orders ahead of
  the next copy without blocking the caller.

  Feasibility was the open question and is now measured: CUDA on an NVIDIA
  dGPU can signal a D3D12 fence created by an Intel iGPU's device, and the
  producer observes it.

  Measured at scale over a 60-frame loop whose consumer was slower than the
  producer: **28 of 60 frames wrong without the handshake, 0 with it.** With a
  consumer that keeps up the same loop is clean either way over 100 frames,
  which is why the hazard stays invisible until a real workload arrives.

  `transfer_async()` and `shared_fence_handle` now carry that warning and name
  the remedy -- the mechanism existed but said nothing at the API a caller
  actually reads.

  **Reproduced deterministically**, after four failed attempts: gate the
  consumer's read behind a semaphore, let frame B's copy complete while the
  read is provably still pending, then open the gate. Unguarded, the consumer
  read frame B after waiting for frame A -- 3/3 runs. With the handshake it
  reads A. Covered by a test.

  The earlier attempts all failed for one reason worth recording: CuPy's
  allocator synchronises the calling thread, so anything allocating inside the
  gated region either hides the race or self-deadlocks. Making the consumer
  slower was the wrong axis -- a 527 ms consumer showed nothing.

  A buffer ring was rejected as the alternative: it widens the window rather
  than closing it, since the producer wraps after N frames.
- `shared_fence_submitted` / `shared_fence_completed` expose what was queued
  versus what the GPU has reached. Diagnostic, and the instrument the
  handshake was built with.
- **`wait_shared_fence()` releases the GIL.** It previously held the
  interpreter for the entire wait, so the calling thread it handed back could
  not run Python -- a second thread made zero progress across a 7 ms wait.
  Armed under the GIL, waited with it released; the longest stall fell to ~1 ms
  and the other thread ran throughout. `transfer()` still holds the GIL for its
  copy (~2.7 ms): its wait sits between COM calls on interior-mutable state and
  cannot be released without restructuring resource lifetimes.
- **`probe_transfer_phases()`**, splitting a transfer into open / record /
  submit / signal / wait / close, as `probe_dispatch_phases` already did for
  the Stage 6 preprocessor. It takes a `use_cache` flag so the handle cache
  below can be A/B'd inside one harness rather than across two runs.

### Changed

- **The captured texture is opened once per texture, not once per frame.**
  `CreateSharedHandle` + `OpenSharedHandle` + `CloseHandle` ran on every
  transfer, costing 268 us + 114 us -- **10.3% of a transfer**, removed. Keyed
  on the raw pointer, so a changed surface reopens rather than reusing a stale
  resource. Output is byte-identical either way, which is why
  `cached_texture_address` is exposed and the test asserts on the key rather
  than on pixels.

  ROADMAP 6.1 previously said not to chase this, on three runs where the
  overhead was indistinguishable from noise. That was accurate for the hardware
  it was measured on and wrong as a general instruction.


- **`CrossAdapterTransfer.shared_destination_handle`** completes the Optimus
  path. Capture runs on the integrated GPU, so the Stage 6 tensor lands on an
  adapter CUDA cannot see; the frame already crossed adapters, and this NT
  handle is how a consumer on the destination adapter reaches it. Verified end
  to end 2026-08-22 on an Intel iGPU to RTX 4060 pair: capture on the iGPU,
  transfer, one CUDA import, then 8/8 frames read byte-exact through the
  imported view with no re-import and no CPU round-trip of the frame.

  **Import it as a heap, not a resource.** The transferred buffers are *placed*
  resources, and `CreateSharedHandle` refuses those with E_INVALIDARG on both
  devices -- so the shared object is the heap, imported as
  `CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP` (4). That differs from
  `GpuPreprocessor12.shared_output_handle`, a committed resource imported as
  type 5, and the difference is not cosmetic: copying the Stage 6 pattern here
  does not work. The handle is borrowed -- created once, closed when the
  transfer is dropped -- matching the Stage 6 convention.
- **`CrossAdapterTransfer.probe_shared_handles()`**, a diagnostic for bringing
  up a new adapter pairing. Which objects can be shared is a property of the
  driver pair and this project has verified exactly one, so the decision above
  is re-checkable rather than folklore. It leaks nothing: every handle it mints
  is closed before returning, which a test asserts by process handle count.

### Verified

- **Cross-adapter transfer verified on a real Optimus laptop, Intel to NVIDIA.**
  `examples/verify_cross_adapter.py` carried 5 captured frames from an Intel
  iGPU to an RTX 4060 -- 16,384,000 bytes each at 2560x1600, every one
  byte-exact against a source-side readback. `probe_cross_adapter()` reports
  `representative: true` with hardware on both ends for the first time. This
  had been open since the project began; the mechanism was previously verified
  only against WARP as the destination. Copy cost is 1.39 ms min / 5.68 GB/s,
  roughly half the reverse direction's throughput -- the iGPU is the weaker
  part and is also driving the display, so quote this figure for Optimus rather
  than the NVIDIA-to-Intel one.

  In this direction NVIDIA is the *destination* and reports
  `destination_row_major_texture: false`, so the row-major branch that was
  avoided on principle would have been the one that broke, in the exact
  configuration the feature exists for.

### Changed

- `examples/gpu_tensor_to_cupy.py` raises `CrossAdapterRequired` rather than a
  bare `RuntimeError` when no CUDA device owns the capturing adapter. A caller
  needs to tell "this frame is on the wrong GPU, transfer it first" -- routine
  on any Optimus laptop -- apart from "the import is broken", which is a bug.
- `tests/test_cuda_interop.py`'s four example tests skip when CUDA cannot see
  the capturing adapter, instead of failing. They assumed capture and CUDA
  always share an adapter, which was true of every machine this project had
  run on and is false on the hybrid systems it targets. The check runs through
  the shipped example rather than reimplementing the LUID comparison.

### Benchmarks

- **Recorded `benchmarks/baseline-rtx4060-hybrid.json`**, Machine B in Optimus
  with capture on the Intel iGPU. Kept separate from `baseline-rtx4060.json`
  (same machine, discrete-only): the recorded `gpu` differs, so the two refuse
  to gate against each other, which is correct -- they measure different
  capture adapters.
- **A caveat now applies in both directions.** `live`, `duty-cycle sensitive`
  and `sub-ms` were attached only to regressions, so a live row could print a
  bare `FASTER 8.70x` -- observed on identical code that read `SLOWER 2.26x`
  on the next run. The FASTER branch carried a comment claiming the qualifiers
  applied "in both directions on purpose" while implementing two of five. A
  spurious improvement is as misleading as a spurious regression and harder to
  notice, because nobody investigates good news.

- **The suite reported a landed code change as a performance win.** Comparing a
  2.3.0 run against the 2.1.0 `baseline.json` showed
  `pipeline.gpu_plus_readback` as **FASTER 6.08x**, which reads as a hardware
  result. It is not: 2.3.0 made `read_back` return bytes rather than a
  `Vec<f32>` that PyO3 expanded into 1.2 million Python floats per call, so the
  row measures something different than it did when that baseline was recorded.
  `perf_suite.py` now knows which rows were redefined in which release, marks
  them `NOT COMPARABLE` against any older baseline, and excludes them from the
  verdict **in both directions** -- a spurious improvement is the dangerous one,
  because nobody investigates good news. `pipeline.cpu_to_nchw` (redefined in
  2.2.0) is covered by the same table. A baseline with no version stamp fails
  closed and is treated as older.

### Fixed

- **Capture gave up when the display-owning adapter refused to duplicate.**
  RapidShot picked the adapter that enumerates the output, called
  `DuplicateOutput`, and failed if that refused. Which adapter Desktop
  Duplication accepts depends on where the desktop is actually composed, not on
  which adapter enumerates the output, so on hybrid systems this failed on
  machines that had a working adapter available. Duplication now tries every
  adapter and uses the first that succeeds, carrying the stage surface onto
  whichever device won. A refusal that is not adapter-specific -- a desktop
  refusal, protected content -- still propagates immediately rather than being
  retried against adapters that would refuse it for the same reason.
- **Adapters with no outputs were discarded during enumeration**, so they could
  neither be selected nor tried. On a hybrid laptop the integrated GPU often
  owns no output, which made `prefer_integrated=True` unable to find it and
  `device_idx` unable to name it -- the parameter was unreachable in exactly
  the configuration it exists for. They are retained now, and
  `prefer_integrated` orders them first when duplication is set up.
- **`DXGI_ERROR_UNSUPPORTED` surfaced as a raw COM string.** A hybrid system
  where no adapter can duplicate reported "The specified device interface or
  feature level is not supported on this system", which names neither the
  cause nor a fix. It now explains that the OS-level hybrid graphics path is
  not running, lists what to check (GPU mode set consistently and rebooted,
  current iGPU driver, control panel not forcing every app onto the discrete
  GPU), and prints the adapters it tried with what each reported. Same
  treatment `HeadlessError` already gave the no-display case.
- **Initialisation failures replaced their own diagnosis with "Check logs for
  details."** `_initialize_resources` logged the real exception and returned
  False; the caller then raised a generic error. The specific cause is now
  re-raised, so a diagnosis that had already been made reaches the caller
  instead of only the log.
- **`topology_info()` asserted that capture works on the display-owning
  adapter.** It printed "Capture runs on <adapter>" -- a prediction stated as
  fact, and false on a machine where that adapter refuses. It now describes the
  arrangement and says outright that whether capture works is only known once
  it has been tried.
- **The `gpu` extras installed OpenCV, which the GPU path stopped using in
  2.3.0.** `CupyProcessor` converted colour by copying the frame off the device
  and running `cv2` on the CPU; that was replaced with pure CuPy, but the extras
  still pulled 60+ MB of OpenCV that nothing on the path calls. `[cv2]` still
  exists for callers who want it.
- **Added `gpu_cuda13`.** The extras stopped at CUDA 12 while development runs
  CUDA 13.2 / CuPy 14.1.1, so there was no extra that matched the machine the
  CUDA interop was verified on. `gpu` still means CUDA 11 rather than being
  repointed, so existing installs do not silently change wheels.
- `setup.py`'s `extras_require` had drifted from `pyproject.toml` — it was
  missing `gpu_cuda12` entirely. Both are release artifacts (`RELEASING.md`
  tracks the version in three places), so a stale copy is not harmless.
- `ROADMAP.md` § 1 still announced 2.2.0 as the current release, and the README
  steered every NVIDIA user to the CUDA 11 extra without saying so.

## [2.3.0] - 2026-08-06

**First release verified on NVIDIA hardware.** Development had been on an Intel
iGPU with no CUDA-capable GPU, so every CuPy and CUDA path shipped untested. Run
on an RTX 4060, the suite went from 273 passed / 9 skipped to **323 passed / 1 skipped**, and two shipped bugs turned up — one of them silently returning
wrong pixels.

**Capture can now feed CUDA directly.** The GPU tensor exposes a shared NT
handle, so CuPy or PyTorch can map it with `cudaImportExternalMemory` and read
it in place: `grab_frame()` → `cupy.ndarray` with no CPU round-trip.
`examples/gpu_tensor_to_cupy.py` is a complete working consumer.

### Fixed

- **`create(nvidia_gpu=True)` returned wrong pixels for every colour mode
  except BGRA.** Conversion went through OpenCV, which is not a dependency; the
  resulting failure was logged and the *unconverted* 4-channel BGRA buffer
  returned as success. Callers asking for RGB got the wrong shape and the wrong
  channel order with no exception. Conversion is now pure CuPy, runs on the
  device, and is byte-identical to the NumPy path.
- **Every `E_ACCESSDENIED` from `DuplicateOutput` was reported as
  protected content.** A locked workstation, an open UAC prompt, a non-input
  desktop and a Session 0 service all advised closing a protected player window
  that did not exist. The real cause is now identified and named.
- `CupyProcessor.process()` no longer swallows failures and returns a
  possibly-invalid buffer; it raises. Unsupported colour modes are rejected at
  construction rather than on the first frame that arrives.

### Added

- `GpuPreprocessor12.shared_output_handle` and `.output_byte_size` for
  importing the tensor into CUDA or another D3D12 device.
- `GpuPreprocessor12.probe_dispatch_phases()` — per-phase dispatch timing.
- `examples/gpu_tensor_to_cupy.py`, verified byte-identical to a readback.
- `rapidshot/util/desktop.py` — reports which desktop is receiving input.
- 42 tests, including five paths previously reachable only by fault injection:
  protected content, the `DuplicateOutput` refusal, real exclusive fullscreen,
  the access-loss rebuild, and the preprocessor's cache-miss branch.
- `benchmarks/baseline-rtx4060.json`.

### Changed

- **`to_nchw()` is 1.6–1.8× faster at 640×640, bit-identical.** Its gather ran
  at ~1% of memory bandwidth and was 73% of the call; two sequential `take`
  calls replace two-dimensional advanced indexing.
- **D3D12 dispatch is 2.4× faster.** Opening the captured texture is cached per
  texture instead of repeated per frame, and the UAV moved to construction.
  Keyed on the texture pointer, so a changed surface reopens.
- **`read_back()` is 6.3× faster.** It returns bytes rather than a `Vec<f32>`
  that PyO3 turned into 1.2 million Python floats per call.
- The GPU tensor's output heap is `D3D12_HEAP_FLAG_SHARED`.
- `benchmarks/perf_suite.py` pins itself to the performance cores on a hybrid
  CPU and records the fact. Unpinned, it reported false regressions up to 2.57×
  against unchanged code.

### Notes

- `pip install cupy-cuda13x[ctk]` installs no CUDA headers against
  `cuda-toolkit` 13.3.x. Use `pip install "cuda-toolkit[cudart,nvrtc]==13.2.*"`.
- Cross-adapter transfer with an NVIDIA source: 0.68 ms per 1080p frame. NVIDIA
  does **not** support cross-adapter row-major textures, confirming the buffer
  path was required rather than merely safe.
- Hybrid (Optimus) topology remains unverified: the test machine's MUX is set
  to discrete-only, so it reports as a single-adapter system.

## [2.2.0] - 2026-08-06

**Capture that gets out of your way.** No library beats the compositor -- every
DXGI capture library lands at ~100 fps on a 100 Hz display, RapidShot included.
What separates them is the bill. RapidShot delivers those frames on **13.6% CPU
against DXcam's 79.7% and BetterCam's 74.4%**, and converts colour for about a
**third** of what they spend, which is the AVX2 kernels rather than a scheduling
choice. If capture is one stage of a pipeline that needs its cores for inference,
that difference is the whole point.

**The last mile got shorter.** `to_nchw()` turns a frame into model input in one
call -- `(1, 3, H, W)` float32, correct channel order, **7.20 ms → 4.05 ms**
against the version most people write, bit-identical output. And two knobs that
were previously ours to assume are now yours to set: `timeout_ms` picks your
point on the CPU-versus-latency curve, and `pool_size_frames` your memory
footprint.

**Memory dropped 60 MB per camera**, from 174 MB to 114 MB, at no measurable cost
in frame rate. It remains roughly 40 MB above DXcam's, and `pool_size_frames`
takes it lower still if that matters more to you than buffer reuse.

**And you can now check all of it yourself.** This release adds a reproducible
cross-library comparison against DXcam, BetterCam and mss -- error bars, isolated
processes, a calibrated motion source -- along with the two results that do not
flatter us. Nobody should take a performance claim on trust, including ours.

Pick DXcam or BetterCam if capture is your whole program and you want the lowest
possible per-call latency. Pick RapidShot if it is one stage of something larger.

No breaking changes. The `pool_size_frames` default drops from 10 to 4; pass 10
explicitly to restore the previous behaviour.

### Benchmarks

- **The CPU arm of the preprocess comparison was a strawman; fixing it cost the
  GPU path 1.78× of its apparent win.** `pipeline.cpu_to_nchw` is not library
  code — RapidShot ships no CPU preprocess — it is the reference the GPU tensor
  path is measured against, and Stage 6 was promoted on that comparison. It
  widened the 640×640×4 gather to float32 *before* scaling (6.55 MB of traffic
  where 1.6 MB suffices), divided in a second pass, stacked channels into a
  fresh array in a third, and allocated ~11 MB per call. Writing each channel
  once into a preallocated destination is **6.84 → 3.90 ms, bit-identical**.
  The conclusion holds — GPU dispatch is 2 µs against 3.90 ms — but the margin
  was overstated for as long as the control arm was the first implementation
  rather than the best one. Both baselines re-recorded, since this changes what
  the row measures; recordings before 2026-08-05 are not comparable on it.
  A variant that looked 7× faster was discarded for sampling the wrong pixels:
  the resize indices are not a uniform stride (1080/640 = 1.6875), so a strided
  slice silently reads a different image. Caught only because every variant is
  checked against the original's output before its timing is believed.

### Added

- **`rapidshot.to_nchw()` converts a frame to model input** — `(1, 3, H, W)`
  float32 scaled to 0-1 — in one call, with the fast implementation rather than
  the obvious one. Measured at 1920x1080 to 640x640: hand-written naive
  **7.20 ms**, `to_nchw()` **5.18 ms**, `to_nchw(out=buf)` **4.05 ms** reusing a
  destination. Output is bit-identical to the hand-written version, so this is
  purely about which implementation you end up with.

  Deliberately narrow: output size and channel order, nothing else. No mean/std
  normalisation, no float16, no NHWC, no letterboxing — those are dictated by the
  model rather than chosen for speed, and measured within ~1.5x of each other
  (2.5-5.1 ms), so there is nothing to gain by guessing. Two costs are documented
  rather than hidden: `source_order` is **required**, because an `(H, W, 3)`
  array cannot say whether it holds RGB or BGR and feeding a model the wrong one
  fails silently; and the resize is nearest-neighbour, not the bilinear most
  detection models were trained with.

- **`pool_size_frames` is now public, and its default drops from 10 to 4.** It
  was settable on `ScreenCapture` but the factory never forwarded it, so the
  largest tunable part of the process footprint was unreachable through
  `rapidshot.create()`. Measured per-camera cost, one configuration per process
  (measuring several in one interpreter cannot work — CPython does not return
  freed arenas, so each config inherits the previous one's):

  | `pool_size_frames` | camera cost | fps |
  | --- | --- | --- |
  | 10 (old default) | 173.6 MB | 97.1 |
  | **4 (new default)** | **113.6 MB** | 95.4 |
  | 2 | 84.3 MB | 98.8 |

  **60 MB saved for −1.8% frame rate**, which is inside run-to-run noise. This
  closes most of the memory gap against DXcam (87 MB) measured in
  `benchmarks/compare_libraries.py`. Running the pool dry remains safe rather
  than an error — verified by holding six frames against a two-buffer pool, all
  readable and all carrying different content, so it falls back to allocating
  rather than recycling a buffer someone is still reading. `0` and `bool` are
  rejected: an empty pool is a permanent fallback, not a smaller pool.

- **`timeout_ms` is now public** — as `rapidshot.create(timeout_ms=...)` and as a
  settable `ScreenCapture.timeout_ms` property that takes effect on the next
  acquire. It controls how long each acquire waits for the compositor, and it is
  the single parameter separating this library's behaviour from the poll-based
  ones. Measured on a 100 Hz output against a source presenting at ~610
  updates/s:

  | timeout | fps | hit rate | CPU |
  | --- | --- | --- | --- |
  | 0 (poll) | 127.8 | 2.4% | 68.6% |
  | 10 (default) | 118.9 | 100% | 15.7% |

  Frame rate barely moves; CPU moves 4×. Polling is what DXcam does — it calls
  `AcquireNextFrame(0)` and reached 134 fps at 66% CPU in the same comparison, so
  the extra frames are real but expensive. The default stays at 10 ms because a
  capture stage in a pipeline usually wants its cores back more than it wants the
  last 7% of frames. Negative, non-integer and `bool` values are rejected —
  `bool` explicitly, since it is a subclass of `int` and would otherwise silently
  configure a 1 ms wait. The setting is carried across a duplication rebuild, so
  a resolution change or display reconnect no longer resets it.

### Fixed

- **The "no screen updates" warning fired while capture was running at 117 fps.**
  It counted *consecutive empty acquires*, which makes the threshold depend on
  `timeout_ms`: at the 10 ms default, 100 misses mean a second of still screen,
  but while polling with `timeout_ms=0` the same 100 misses take under 20 ms and
  are entirely normal at a 97% miss rate. It now measures how long it has
  actually been since a frame, reports that in seconds, and is rate-limited —
  false warnings during a 6 s polling capture went from 7 to 0.

### Documentation

- **ROADMAP.md § 4 corrected: capture rate is bounded by the compositor's present
  rate, not the display's refresh rate.** The entry claimed "at most one frame
  per display refresh"; § 6.2 already contradicted it ("DDA is driven by presents,
  not refresh") and the two sat in the same document. Measured on a 100 Hz panel:
  705 frames in 6 s, **705 distinct `LastPresentTime` values** (zero repeats),
  inter-present gaps down to **1.01 ms**, and `AccumulatedFrames` showing the
  compositor produced ~188 presents/s while the capture loop caught 117.5. A
  library reporting more frames per second than the refresh rate is not
  necessarily lying. README claims updated to match.

- ROADMAP.md § 4 records that **DWM does not emit move rects** — 2,205 frames of
  live capture under a workload built to produce them returned zero, so
  `move_rects` is deferred rather than pending, and the latent correctness hole
  it would close is documented instead of lost.
- ROADMAP.md § 6.1 records that the cross-adapter **CPU-side wait is not the
  cost** (0.83 ms min / 1.01 ms median copy at 9.5 GB/s, indistinguishable from
  `transfer()`), so a shared fence is a latency change, not a throughput one —
  and cannot be validated against WARP.
- ROADMAP.md § 6.3 records the **dirty-fraction distribution**, which is
  workload-dependent: 0.7–0.8% for a small animated window, but median 68% for a
  dragged and scrolling one, where the optimisation decays toward 1.0×.

### Benchmarks

- **A cross-library comparison against DXcam, BetterCam and mss**
  (`benchmarks/compare_libraries.py`), with each library in its own process --
  a correctness requirement, not tidiness: all three DXGI libraries declare the
  same COM interfaces and whichever imports first breaks the others.
  `benchmarks/motion_source.py` supplies on-screen motion and reports its own
  achieved rate, because a source slower than the display silently becomes the
  ceiling and every library then reports *it* rather than themselves.
- **Every measured quantity carries an error bar**, taken across repeated runs
  and printed next to the value. Frame rate alone was not enough: CPU moved
  between runs by far more than frame rate did, and CPU is the column the
  headline claim rests on. CPU is now derived from `cpu_times()` rather than
  sampled, which removes the sampling error entirely -- though the remaining
  variation is the machine rather than the instrument, so the column is
  directional and the README says so.
- **`benchmarks/compare_recordings.py`** diffs stored recordings against each
  other, normalising each by its own control row first.

### Documentation

- **The README now states where RapidShot loses.** It is not faster than DXcam
  or BetterCam -- every DXGI library sits at ~100 fps because the compositor is
  the ceiling -- and it uses the most memory of the four (124 MB against
  BetterCam's 80 MB). Most of the CPU advantage is a default rather than an
  achievement, which the `timeout_ms=0` row in the table makes unavoidable. What
  survives as engineering is the colour conversion, which costs about a third of
  DXcam's CPU for the same work.

## [2.1.0] - 2026-08-05

**Colour conversion stops being the CPU bottleneck.** It was the dominant cost in
every capture that leaves the GPU; all five modes now run at 69–100% of what the
dev machine's memory system can move, so there is little left to win there.

**Read the two figures separately, because they differ by a lot.** A plain
`pip install rapidshot` needs no toolchain and gains **GRAY 1.5–1.8×** — the other
modes are unchanged, deliberately. The large numbers below (6–37×) need the
*optional* native extension, which requires Rust plus the MSVC build tools. Both
paths produce byte-identical output, so the extension is purely a speed choice and
never a behaviour one.

No breaking changes. `grab()` still returns a `PooledBuffer` as it has since 2.0.0.

### Performance — Stage 1b (pixel path)

- **GRAY is 1.5–1.8× faster with no toolchain, and 24× faster with the optional
  native extension.** Output is byte-identical in both cases, asserted over all
  16,777,216 BGR combinations. GRAY had been the one colour mode that could not
  keep up with a 60 Hz display at 1080p (13.7–14.9 ms against a 16.67 ms frame);
  it now costs 8.5–11 ms in pure NumPy and 0.70 ms through the native kernel.
  - The NumPy path stopped allocating. The previous formulation built a
    full-frame `uint16` temporary per channel, and those page faults cost more
    than the arithmetic they carried; intermediates are now reused across frames.
  - **An AVX2 kernel takes GRAY to 0.26 ms** — 37× the NumPy path, 59× the 2.0.0
    formulation, and 96% of the memory system's 33.2 GB/s limit. It beats
    single-threaded OpenCV (0.34 ms) while being byte-exact, where OpenCV differs
    by up to 1 LSB. GRAY went from the slowest colour mode to the fastest.
    The obvious instruction, `_mm256_maddubs_epi16`, is unusable: it saturates as
    signed i16 while `b*29 + g*150` reaches 45,645, so it would clamp and corrupt
    bright pixels silently. Widening to u16 and using `_mm256_madd_epi16`
    accumulates into i32 where nothing can overflow. Because that failure mode
    hides in highlights, the correctness test is **exhaustive over all 2²⁴ BGR
    triples through the vector path**, not sampled.
  - `native/src/luma.rs` adds a byte-exact Rust kernel, used automatically by
    `NumpyProcessor.convert_into` when the extension is present and silently
    declined when it is not — so `pip install rapidshot` is unaffected, per the
    "optional means optional" principle in ROADMAP.md § 11. It releases the GIL
    for the duration of the conversion, and addresses both source and
    destination by their own row pitches, so dirty-rect patches into the
    accumulator go through it without being copied first.
  - New `benchmarks/gray_kernel.py` compares four NumPy formulations and the
    native kernel against a hand-written SIMD reference, and records two
    negative results worth keeping: a lookup-table formulation is **1.5× slower**
    than the multiplies it replaces, and a `uint32` SWAR formulation that reads
    contiguously is no better than the strided `uint16` one.

- **Native kernels for RGB, BGR and RGBA too** (`native/src/swizzle.rs`), byte-exact
  and used automatically when the optional extension is present: **RGB 6.4×,
  BGR 6.5×, RGBA 7.5×** at 1920x1080, putting all three at 69–79% of the memory
  system's measured 33.2 GB/s limit. BGRA is untouched — a straight copy already
  running at that limit, and the control proving the old 2–3 ms figures were never
  a memory constraint but three strided passes doing one pass's work.
  - The reorder modes use an AVX2 `pshufb` permutation, detected at runtime with
    the scalar loops as fallback (x86_64 guarantees only SSE2). The
    autovectorised loops alone reached just 2.5–7.2×, and RGB was the worst
    because reversing each triple defeats the vectoriser — `pshufb` took it from
    0.82 ms to 0.32 ms.
  - The 3-byte kernels store **exactly 24 bytes**, not a full vector. The usual
    store-32-and-overwrite trick would run past a row end, which for a
    dirty-rect patch is the next row of live pixels — silent corruption rather
    than a crash.
  - Correctness is asserted over every distinct BGRA quad per mode, on odd shapes
    down to 1×1, on strided sub-rectangles that must leave the rest of the
    accumulator intact, and vector-against-scalar at every width from 1 to 64 —
    which covers all eight tail lengths, where such a bug would otherwise hide.
  - The NumPy fallbacks are unchanged, so a toolchain-free install performs
    exactly as before.

### Benchmarks

- **Two committed recordings instead of one**, both taken 2026-08-05 back-to-back
  so they are comparable to each other rather than separated by machine drift:
  - `benchmarks/baseline.json` — **with** the native extension. What the library
    can do on stated hardware; feeds the README badges.
  - `benchmarks/baseline-nonative.json` — **without** it. What a plain
    `pip install rapidshot` gets, and what CI's compare step now points at, since
    the runner builds no extension. Aimed at `baseline.json` it would report a
    6–20× "regression" on every conversion row forever.
  - The 07-30 recording is preserved as `benchmarks/baseline-2026-07-30.json`.
- **New `benchmarks/compare_recordings.py`** diffs stored recordings against each
  other, normalising each by its own `control.memcopy` row first so a recording
  taken on a cold machine is not credited for it. Measured gains against 07-30:
  **GRAY 20.8×, RGBA 7.0×, RGB 6.2×, BGR 6.0×**; BGRA unchanged (it is a copy),
  and `pipeline.cpu_to_nchw` unchanged (untouched).
- **Badges now come from deterministic synthetic rows only.** `BGRA→RGB`,
  `BGRA→GRAY` and `shot()→buffer` replace the former `grab()` and
  `grab_frame()` badges, which were fed from live capture and could not be
  trusted: across seven recordings on code that only ever got faster,
  `live.grab_frame_gpu` spanned 0.17–0.83 ms — a 4.9× swing on a path that
  performs no conversion at all, so the badge reported the desktop rather than
  the library. The live figures are still measured and still in ROADMAP.md § 3
  with their range stated; they are simply no longer advertised as if stable.
- **A cross-machine comparison no longer reports verdicts as if they were real.**
  `control.memcopy` measures memory bandwidth, so drift-normalising by it only
  works for benchmarks that are also bandwidth-bound. On a CI runner it reported
  `pipeline.cpu_to_nchw` (float32 resize/normalise/transpose, compute-bound) as a
  1.34× regression against untouched code, while calling every conversion row
  1.4× *faster* on a machine that was uniformly slower — one control standing in
  for workloads it does not resemble, wrong in both directions at once.
  `print_comparison` now detects a baseline recorded on different hardware, marks
  every verdict indicative, and gates nothing. Improvements are flagged as
  loudly as regressions.
- The regression summary claimed "the 10% threshold" while the default was 1.30,
  telling anyone reading a failure that a change had to be 10% to count when it
  actually had to be 30%. It now quotes the threshold in force.
- Also recorded there: a minimum is monotonically non-increasing in sample count,
  so raising `--live-seconds` makes live numbers look better on unchanged code.
  Live rows are comparable only at the same setting.

### Documentation

- ROADMAP.md § 4 records that **DWM does not emit move rects** — 2,205 frames of
  live capture under a workload built to produce them returned zero, so
  `move_rects` is deferred rather than pending, and the latent correctness hole
  it would close is documented instead of lost.
- ROADMAP.md § 6.1 records that the cross-adapter **CPU-side wait is not the
  cost** (0.83 ms min / 1.01 ms median copy at 9.5 GB/s, indistinguishable from
  `transfer()`), so a shared fence is a latency change, not a throughput one —
  and cannot be validated against WARP.
- ROADMAP.md § 6.3 records the **dirty-fraction distribution**, which is
  workload-dependent: 0.7–0.8% for a small animated window, but median 68% for a
  dragged and scrolling one, where the optimisation decays toward 1.0×.

## [2.0.0] - 2026-08-02

**Upgrade if you are on any earlier version.** rapidshot 1.1.0 does not import
at all on Python 3.11 or newer — `cursor: Cursor = Cursor()` trips the dataclass
mutable-default check that was broadened in 3.11 — and patching that one line
only gets it to return all-black frames, because the processor is handed a
texture where it expects a mapped staging surface. 2.0.0 is the first version
that captures a frame on a current Python.

**One breaking change:** `grab()` now returns a `PooledBuffer` you must
`release()`. It indexes and converts like the array it wraps
(`frame[y, x]`, `np.asarray(frame)`, `.shape`, `.dtype`), so migration is
usually one added line — or pass `pool_output=False` to keep 1.x behaviour
exactly. Details under *BREAKING* below.

Also the first release published through PyPI Trusted Publishing with signed
Sigstore attestations, so the artifacts can be verified back to the workflow
that built them.

Everything below is the detail.

### Fixed — SBOM generation was broken and would have been misleading

- The release workflow used `--outfile`, which `cyclonedx-py` does not accept —
  the flag is `--output-file`/`-o`. The step failed outright, so no release
  could complete.
- The deeper problem was what it would have produced once fixed. `cyclonedx_py
  environment` documents *everything installed*, and at that point the build
  environment also holds `build`, `twine`, `cyclonedx-bom` and its ~30
  dependencies. The SBOM would have listed `lxml`, `jsonschema` and `arrow` as
  though rapidshot depended on them — worse than no SBOM, because a consumer
  would scan it for vulnerabilities in packages the library never touches.
- Now generated against the verification venv, which holds the built wheel and
  its runtime dependencies only: **rapidshot, numpy, comtypes, pip**. A check
  fails the release if build tooling appears.

### Added — Python 3.14 declared and tested

- The package already installed and worked on 3.14 (`requires-python` has no
  upper bound), but claimed only 3.9–3.13, so anyone checking the classifiers
  would have concluded it was unsupported. Verified before claiming it: the full
  suite passes on 3.14.6, live capture works, dirty rects come through, and the
  `abi3-py39` native extension loads — which is the point of abi3, now
  demonstrated across five minor versions.
- Classifiers, README and the CI matrix all updated together; CI now tests
  3.9, 3.11, 3.13 and 3.14.

### Fixed — CI lint gates were reporting success while failing

- **`cargo clippy -- -D warnings` was failing on 13 lints and had been all
  along.** Both it and `cargo fmt --check` were marked `continue-on-error`, so
  the job reported success and the failure surfaced only as an annotation. A
  gate that cannot fail is not a gate; both now gate, and all 13 lints are
  fixed rather than silenced:
  - `unwrap_err()` after `is_err()` in both shader compilers — now binds the
    error with `if let Err(error) = &result`
  - five `PCSTR(b"...\0".as_ptr())` byte strings — now `c"..."` literals, which
    is what makes the nul termination a property of the type rather than of
    remembering to type it
  - two `D3D11_*_VIEW_DESC::default()` followed by field assignment — now
    struct-literal initialisation
  - four hand-rolled `(x + 7) / 8` — now `div_ceil(8)`
- Verified the shader path still works after the string changes: all 21 GPU
  preprocessing tests pass, and those compare exact pixel output against a
  NumPy reference, so a broken entry-point or target string would fail them.
- **Actions bumped off deprecated Node 20**: `checkout@v4→v5`,
  `setup-python@v5→v6`, `upload-artifact@v4→v5`, `download-artifact@v4→v5`.
  GitHub was already force-running them on Node 24 and warning about it.

### Added — performance badges that cannot drift

- README now carries CI status, PyPI version, supported Python versions and
  licence badges (all live from their own sources), plus per-frame cost badges
  for `grab()` and `grab_frame()` and one naming the hardware they were
  measured on.
- **The performance badges are generated from `benchmarks/baseline.json`, and
  CI fails if they disagree with it** (`benchmarks/make_badges.py --check`).
  Re-recording the baseline without regenerating them breaks the build rather
  than leaving the front page quietly wrong — which is exactly how "240Hz+" and
  "Python 3.7+" survived in the README long after both stopped being true.
- **They are deliberately not measured in CI.** GitHub runners have no desktop
  session, so Desktop Duplication does not run and the two figures worth
  showing do not exist there; what a runner *can* time is synthetic conversion
  work on a shared VM of unknown generation. A badge fed from that would report
  the runner rather than the library, and this project has recorded 1.9x swings
  on identical code even on dedicated hardware. The source of truth is a
  measurement on stated hardware, committed and re-recorded deliberately.

### Fixed — README claimed things that were not true

- **The cross-library FPS table is gone.** It reported RapidShot at "240+" and
  "300+ GPU-accelerated" against DXCam 210, MSS 75 and D3DShot 118, with no
  hardware, method or date attached. Both RapidShot figures were unsupportable:
  Desktop Duplication returns at most one frame per display refresh, so 300 fps
  needs a 300 Hz monitor, and CuPy acceleration changes the conversion cost
  rather than the rate frames arrive. ROADMAP.md section 4 already records that
  published FPS claims in this space contradict each other — the README was
  producing exactly that. Replaced with the reproducible per-frame costs from
  `benchmarks/baseline.json`, the hardware they were measured on, and a note
  that `grab_frame()`'s 0.21 ms is what the calling thread pays, not a capture
  rate.
- The Contributing section now links `CONTRIBUTING.md` instead of saying
  "feel free to submit a Pull Request".

- **"Python: 3.7+" in System Requirements.** `requires-python` is `>=3.9`, so
  pip refuses to install on 3.7 or 3.8 — the README was promising an install
  that cannot happen. Now 3.9+, matching `pyproject.toml`, `setup.py`, the CI
  matrix and the classifiers, which are all cross-checked.
- **"Ultra-fast capture: 240Hz+ capturing capability."** Desktop Duplication
  returns at most one frame per display refresh (ROADMAP.md section 4), so
  exceeding the refresh rate is not possible and the `+` claimed something the
  API cannot do. Replaced with what is actually true: RapidShot keeps up with
  that ceiling, and no capture library can beat it.
- The feature list omitted the headline 2.0 capabilities — GPU-resident frames,
  dirty-rect metadata, cross-adapter transfer, topology diagnostics — which are
  the reasons to choose this library over a plain DXcam fork.

### Added — community health files

- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), and a pull
  request template, completing GitHub's community standards checklist.
- `CONTRIBUTING.md` is deliberately specific rather than boilerplate. It leads
  with the traps that have each cost someone a session — live tests need
  something moving on screen, synthetic textures cannot exercise the D3D12 path,
  two Python interpreters are often on PATH — and with the measurement rules:
  run `--self-test` before trusting a comparison, never benchmark per-frame work
  back-to-back, interleave when comparing two implementations.
- The PR template asks for the things that are expensive to catch in review:
  whether live capture was checked on real hardware (CI cannot), the benchmark
  comparison table when performance is touched, and what keeps the buffer
  lifetime sound when `frame.py` or `memory_pool.py` is touched.

### Security — CI workflow now runs with least-privilege permissions

- `ci.yml` set no `permissions:` block, so its `GITHUB_TOKEN` inherited the
  repository default — which for repositories created before February 2023 is
  **read-write**. Every step in all four jobs could therefore have pushed
  commits or opened issues on the strength of a checkout. Now scoped to
  `contents: read`, which is all any of them need;
  `actions/upload-artifact` uses its own artifact service rather than this
  token. Found by CodeQL (`actions/missing-workflow-permissions`), four alerts,
  one per job. `release.yml` already set it.

### Changed — dependencies brought to current

- **`windows` crate 0.58 -> 0.62.2.** One breaking change across four minor
  versions: `D3D11CreateDevice`'s software-rasteriser parameter went from
  `Option<HMODULE>` to a bare `HMODULE`, so `None` becomes `HMODULE::default()`
  — the same null handle, meaning "no software module".
- **Build requirements trimmed** to `setuptools>=64`. `setuptools_scm` was
  declared but never configured; the version is static in `pyproject.toml`, so
  it was downloaded on every build and did nothing. `wheel` has not been needed
  since PEP 517 builds became the default.
- **`pip install rapidshot[all]` no longer forces CUDA 11.** The `all` extra
  pulled `cupy-cuda11x`, which conflicts with `cupy-cuda12x` and cannot be
  installed alongside it — so a CUDA 12 user asking for "everything" got the
  wrong CuPy. `all` now covers only what is not CUDA-version-specific; `gpu`
  and `gpu_cuda12` remain the explicit choices.
- Runtime dependency lower bounds are unchanged. `numpy>=1.19`,
  `comtypes>=1.1`, `pillow>=8.0` and `opencv-python>=4.5` are minimums, not
  pins: raising them without a reason would force every downstream user to
  upgrade for nothing. The only OpenCV API used is a handful of colour-code
  constants, which are stable from 4.5 through 5.0.
- **No measurable performance change.** The full suite reports `~ same` on
  every benchmark against the 2026-07-30 baseline, which is the expected
  result: PyO3 and windows-rs are compile-time bindings and do not sit in the
  per-frame path.

### Security — PyO3 upgraded 0.23.5 to 0.29.0

- Clears three Dependabot advisories against the optional native extension:
  an out-of-bounds read in `nth`/`nth_back` for `PyList`/`PyTuple` iterators,
  a missing `Sync` bound on `PyCFunction::new_closure`, and a buffer overflow
  risk in `PyString::from_object`.
- **Rapidshot used none of the affected APIs**, and the iterator bug was
  introduced in PyO3 0.24.0 — which 0.23.5 predates — so the practical exposure
  was nil and the advisories matched on version range alone. Upgraded anyway:
  the alerts are otherwise permanent, and the crate's API surface here is small
  enough that staying current is cheap.
- No source changes were needed; the crate compiles unmodified across six minor
  versions. Verified by rebuilding, running the suite, and re-running the
  byte-exact cross-adapter transfer check on live capture.
- The abi3 target moves from `abi3-py38` to `abi3-py39`, matching
  `requires-python = ">=3.9"`. Python 3.8 is end-of-life.

### BREAKING — `grab()` returns a pooled buffer (2.0.0)

`grab()` now returns a `PooledBuffer` for every colour mode, not a freshly
allocated `ndarray`. **Callers must call `release()` when done with a frame.**

Why: allocating the output array costs ~1.6 ms per 1080p frame in page faults on
first touch — more than the colour conversion it feeds. Reusing buffers makes
`grab()` **1.3–2.1× faster** across RGB, RGBA and GRAY, with pixels verified
byte-identical.

**What still works.** `PooledBuffer` behaves like the array it wraps:
`frame[y, x]`, `frame.shape`, `frame.dtype`, `frame.ndim`, `frame.size`,
`len(frame)`, and `np.asarray(frame)` — the last is zero-copy, so OpenCV, PIL
and model input paths keep working at no cost.

**What breaks.**

- Code that never released frames now needs `frame.release()`. Without it the
  pool drains and capture falls back to allocating: slower, never incorrect.
- `isinstance(frame, np.ndarray)` is False. Use `np.asarray(frame)`.
- APIs that require a true `ndarray` — `Image.fromarray(frame)` — need
  `np.asarray(frame)` first.
- Reading a frame after `release()` raises `BufferReleasedError` instead of
  returning stale pixels. That is deliberate: the buffer belongs to a later
  frame by then, and silently reading it is the failure this replaces.

**Opting out.** `rapidshot.create(pool_output=False)` restores the 1.x
behaviour exactly.

BGRA is unaffected — it did no conversion and already returned a pooled buffer.

Added `PooledBuffer.copy()` for data that must outlive the release, and
`BufferReleasedError` in `rapidshot.memory_pool`.

### Added — Topology detection: headless and hybrid GPU (Stages 6.1, 6.2)

- **`rapidshot.topology_info()`** reports which adapters exist, which drive a
  display, and what that implies for capture. Unlike `device_info()` it includes
  adapters that *cannot* capture — that is the whole point, since those are the
  ones that explain the failure.
- **Headless machines now get an actionable error.** With no monitor attached
  there is no desktop to duplicate, and the old message was
  `"No usable graphics devices found. Check your display configuration."` — true
  but unactionable, and identical to the message shown when devices exist but
  fail to open. The new `HeadlessError` (a subclass of `DeviceError`, so existing
  handlers keep working) names the fix: install a virtual display driver (IDD).
  It also carries the caveat that a virtual display's advertised refresh rate
  does **not** raise capture rate — Desktop Duplication is driven by presents,
  not refresh.
- **Hybrid GPU systems are detected and reported.** On an Optimus laptop the
  dGPU has no outputs, so Desktop Duplication cannot run against it
  (`DXGI_ERROR_UNSUPPORTED`) and capture is bound to the iGPU. Nothing was
  broken before, but nothing said so either: a GPU-resident frame produced on
  the capture adapter cannot be consumed on the inference adapter without a
  cross-adapter copy, and that mismatch was invisible until it failed.
- **A software adapter is not a second GPU.** The Microsoft Basic Render Driver
  (WARP) has zero outputs exactly like an Optimus dGPU, so the naive check
  reports every ordinary desktop as hybrid. `DXGI_ADAPTER_FLAG_SOFTWARE`
  separates them; a test pins this.
- Adapters that fail `D3D11CreateDevice` are recorded rather than logged and
  discarded, so "no usable device" can distinguish *no display* from *every
  device refused to open*.
- New `rapidshot/util/topology.py`. The classification is pure data over
  already-read adapter descriptions, so headless and hybrid machines are tested
  without owning either; one live test asserts the real machine agrees with raw
  DXGI enumeration.

### Fixed — the benchmark suite measured per-frame work as a burn loop (Stage 0)

- **`perf_suite.py` sampled back-to-back, which is not how capture runs.**
  Sustained heavy vector work holds the CPU in a lower-power state, and GRAY has
  two modes because of it. Measured on identical code: **16.27 ms back-to-back,
  9.16 ms with a 16 ms idle gap, 9.91 ms in bursts with a 200 ms gap.** The
  suite reported whichever mode a run happened to land in — GRAY read 8.75,
  13.48, 15.08 and 15.70 ms across four runs of unchanged code, a 1.8x spread
  that flagged `SLOWER 1.65x`.
- **Reps are now paced to a frame period, not to a fixed idle gap.** A fixed gap
  is wrong in both directions, because a benchmark's real duty cycle follows
  from its own cost: RGB takes 1.8 ms of a 16.7 ms frame (~11% duty cycle,
  mostly idle) while GRAY takes 15.9 ms (~95%, effectively sustained). Sleeping
  out the remainder of a 60 Hz frame reproduces both from one rule. A 16 ms
  fixed gap handed GRAY a 50% duty cycle and reported 9.16 ms — a number a
  capture loop never achieves. Sub-millisecond benchmarks (the memcpy control,
  COM call overhead) stay unpaced: pacing them would cost more than they measure.
- **Duty-cycle sensitivity is measured, not assumed.** Each paced benchmark is
  also run back-to-back and the ratio recorded; above 1.25x it is annotated in
  the JSON, warned about on stdout, and **excluded from the regression gate** —
  the same treatment live benchmarks get, for the same reason. The comparison
  honours the *baseline's* flag as well as the current run's, because the
  detector only fires when a paced sample reached the fast mode: a run stuck in
  the slow mode looks self-consistent, goes unflagged, and would otherwise be
  gated against a baseline that got lucky. That exact case failed a run at
  `SLOWER 1.65x` before the fix.
- The control benchmark cannot detect any of this and reported "machine state
  comparable" throughout, because a memcpy is not heavy enough to trigger the
  power state that causes it.
- New `tests/test_perf_harness.py` — 14 tests driving the harness with a fake
  clock, since this logic decides whether a regression is believed.

### Changed — `benchmarks/baseline.json` re-recorded (2026-07-30)

- Numbers from the old and new pacing models are not comparable, so the baseline
  was re-recorded and verified with an immediate second run reading all
  `~ same`. The previous recording is preserved as
  `benchmarks/baseline-2026-07-27.json`.
- **GRAY's honest cost is 13.7–14.9 ms, not 9.16 ms.** The fast mode is a
  transient the CPU sustains for a second or two, and a capture loop never sees
  it. This means GRAY cannot keep up with a 60 Hz display at 1080p — a real
  limitation the old harness concealed.
- Other figures also moved (RGB 1.45 → 1.76 ms, `grab()` 4.82 → 4.53 ms,
  `grab_frame()` 0.17 → 0.21 ms). How much is the harness correction and how
  much is machine state three days apart cannot be separated after the fact,
  which is the argument for re-recording whenever the harness changes.

### Added — pooled output buffers, `rapidshot.create(pool_output=True)`

- **`grab()` gets 1.3–2.1× faster** for converted colour modes (RGB, RGBA,
  GRAY), measured by interleaved A/B on one camera instance. Never slower.
  Pixels verified byte-identical to the allocating path across all 6,220,800
  values of a 1080p RGB frame.
- The win is not the conversion, it is the allocation. A fresh output array
  costs ~1.6 ms per 1080p frame in page faults on first touch — more than the
  conversion it feeds. Reusing a buffer removes it.
- **Off by default, on purpose.** With it on, `grab()` returns a `PooledBuffer`
  that must be released, exactly as BGRA already does. Turning that on silently
  would hand existing callers a buffer they never give back, which the pool
  would then recycle underneath them — the same class of bug as the recycled
  pool buffers fixed in Stage 1b. Making it the default belongs in a major
  version.
- BGRA is untouched: there is no conversion, so the staging buffer is already
  returned with no copy and nothing to pool.
- Pool exhaustion falls back to allocating for that frame. Blocking capture, or
  recycling a buffer a caller is still reading, would both be worse. Verified by
  holding 25 frames without releasing: capture degrades to plain arrays and
  keeps running.
- Two bugs found by the tests before release: a mis-shaped `output_target` was
  swallowed by `process()`'s catch-all and silently ignored (it now validates
  before that handler, since it is a caller bug rather than a capture fault),
  and BGRA was checking out pool buffers it never used — the wrapper keeps the
  validated colour string while backends set theirs to `None` for BGRA, so the
  obvious `color_mode is None` test never matched.
- Interleaving matters: separate runs put GRAY at 0.93× and BGRA at 0.63×, both
  pure cross-run noise on a machine that has swung 50% between consecutive
  measurements. Only the interleaved comparison is trustworthy.

### Measured — dirty-rect read strategy, and where the time actually goes

- **Reading each dirty rect's columns instead of its whole rows makes no
  difference.** New `benchmarks/dirty_rect_read_strategy.py` compares the two
  against a real mapped staging surface with fixed rect shapes; they land within
  noise at tall-and-narrow (0.8% area, 11.5% rows), square, and wide-and-short.
  `_read_patch_columns` is kept only so the comparison can be reproduced.
- **A live `grab()` comparison was tried first and had to be thrown out.** The
  same two implementations measured 2.26×, 1.56× and 0.87× on three consecutive
  runs, because each frame's cost depends on what happened to change on screen
  at that moment. Timing live capture measures the desktop, not the code; the
  benchmark now holds one captured frame's staging surface mapped and drives
  fixed rects over it.
- **The read was never the bottleneck: allocating the output array is.**
  `np.empty` for a 1080p RGB frame is free (0.010 ms — pages are not committed),
  but filling it costs 1.785 ms against 0.158 ms for a buffer that already
  exists. **~1.6 ms per frame is page-fault overhead**, paid in every converted
  colour mode whether dirty rects are used or not, and larger than the
  conversion it feeds. Recorded in ROADMAP.md § 10 as the biggest remaining CPU
  win.

### Added — dirty-rect accumulated conversion (Stage 6.3)

- `grab()` now converts only the regions DXGI marked dirty, taking the rest of
  the frame from a persistent accumulator. **`grab()` goes from 4.56 ms to
  2.97 ms — 1.5× — on live capture** with `output_color="RGB"`.
- **The 12–15× projected from `dirty_rect_pipeline.py` did not materialise, and
  the reasons are recorded rather than buried.** `process()` is only 69% of
  `grab()`, so Amdahl caps the result; the staging read shrinks with dirty
  *rows* (11.5% live) rather than dirty *area* (0.8% live); and the pipeline
  benchmark modelled the mapped staging surface with an ordinary RAM buffer,
  which understated precisely the component that shrinks least.
- Falls back to a full conversion when the metadata is missing, the rect list is
  empty, the dirty area exceeds 90%, a rect is out of range, rotation is in
  play, or the output is BGRA (which returns the pool buffer with no copy at
  all, and would only be made slower by an accumulator).
- The accumulator is invalidated whenever the previous frame stops being a sound
  base: shape change, captured region moving, or any frame that bypassed it.
  Region identity is tracked separately from shape, because two same-sized
  regions would otherwise blend.
- The returned frame is a copy, never a view into the accumulator — a view would
  be rewritten by the next capture, aliasing exactly like the recycled pool
  buffers fixed in Stage 1b.
- 18 tests covering the correctness properties, plus live verification that the
  fast path engages, that consecutive frames differ, and that untouched regions
  stay byte-identical.
- **Fixed a regression introduced by this change before release:** adding
  `dirty_rects` to the NumPy backend alone broke `grab()` completely, because
  the `Processor` wrapper it actually dispatches through has its own fixed
  signature. `_grab()`'s catch-all turned the TypeError into a silent `None`
  plus a re-init loop, and **the entire test suite still passed** — nothing
  exercised that seam. The wrapper now forwards the argument only to backends
  that accept it, and three tests cover the dispatch path.

### Added — `frame.dirty_rects` (Stage 6.3)

- **The compositor already computes which regions changed, and Rapidshot was
  discarding it.** `GetFrameDirtyRects` was declared in `_libs/dxgi.py` with no
  argtypes, which made it callable but unusable — comtypes cannot marshal the
  out-parameters without them — and nothing ever called it.
- `frame.dirty_rects` returns `(left, top, right, bottom)` tuples **in frame
  coordinates**. DXGI reports them relative to the whole duplicated output, so
  passing them through unchanged would index outside the frame whenever a
  region is in use. `Frame` clips to the region and translates; rects that miss
  it entirely are dropped, rects that straddle its edge are clipped. Verified on
  live capture with an off-origin region.
- **`[]` and `None` mean different things.** Empty means no rects were reported;
  `None` means the metadata could not be read. A consumer that skips unchanged
  regions has to tell them apart, or it silently skips everything on a frame
  whose metadata failed. An empty list is *not* a claim that nothing changed —
  a mode change or a coalescing driver can report none while the image differs
  completely.
- `frame.rects_coalesced` reports when the driver merged rects rather than
  listing them, which makes the regions an over-estimate and a weaker basis for
  skipping work.
- The buffer-growth path is handled: `GetFrameDirtyRects` writes nothing and
  reports the size it needs, so it retries once at that size and then gives up
  rather than looping on a driver that always asks for more.
- Measured on real capture: an animated window on an otherwise still desktop
  reports **one rect covering 0.7–0.8% of the frame**.
- 15 new tests covering the coordinate mapping and, by fault injection, the
  buffer growth and error paths.

### Measured — does region-limited conversion pay? (Stage 6.3)

- **Yes, and there is no losing regime.** New `benchmarks/dirty_rect_savings.py`
  measures converting only the dirty rects against converting the whole frame,
  1080p BGRA→RGB: **168× faster** at the 0.8% dirty figure live capture
  produces, 9.9× at 15%, and still 1.3× at 80% dirty.
- Cost scales linearly with dirty area — the strided-view penalty that could
  have eaten the saving never materialises. Per-rect overhead is ~1 µs, so
  hundreds of rects remain affordable (64 rects at 0.8% dirty is still 27×).
- Output is verified against the full-frame conversion inside every rect and
  confirmed to touch nothing outside them, before any timing is reported.
- **The blocker is design, not performance.** Converting part of a frame
  requires the rest of the destination to already hold the previous frame, but
  `grab()` fills a fresh pool buffer and the pool recycles — a partially written
  buffer would carry another frame's pixels, which is the Stage 1b aliasing bug
  by another route. The fix is a persistent accumulator plus a copy-out, which
  is full-frame work the current path never pays.
- **So the accumulator was measured end to end too**, in
  `benchmarks/dirty_rect_pipeline.py`: staging read plus conversion plus
  copy-out, against the current path. **12–15× faster** at the 0.8% dirty figure
  live capture produces, 6.8–7.2× at 10%, 1.8× at 50%, and **1.05–1.09× slower**
  at 100% dirty. The copy-out alone is 0.14–0.17 ms, so ~15× is the floor no
  dirty-rect scheme can beat on this path.
- The only losing case is a fully dirty frame — video, a fullscreen game — and
  it costs under 10%. A fallback to the current path when metadata is missing or
  the dirty area exceeds ~90% removes it. Output verified byte-identical to the
  current path.
- Recorded caveat: the staging-read half was measured against a ctypes buffer in
  ordinary RAM, matching `perf_suite.py`'s fixture. A real mapped staging
  surface is uncached and reads ~10× slower, and it is the component that
  shrinks with dirty rows — so this measurement probably *understates* the gain
  on real hardware.

### Measured — convert-then-transfer vs transfer-then-convert (Stage 6.1)

- **Settled in favour of transferring the frame.** New
  `benchmarks/cross_adapter_ordering.py` measures the capture-side cost of both
  orderings against real capture, across six model input sizes.
- Transferring the 8.29 MB frame costs **0.70–0.98 ms** regardless of model
  size. Converting first and transferring the tensor costs 0.52–0.59 ms at 320²,
  0.90–0.99 ms at 640², and 2.83–3.03 ms at 1280².
- So converting first wins only below 416², **640² is a tie**, and transferring
  the frame wins clearly above it. The tie breaks toward transferring the frame
  for three reasons the timings do not capture: the conversion then runs on the
  consumer's GPU (the faster one on a hybrid system), it leaves the
  display-driving iGPU free, and it keeps the model's preprocessing with the
  model's owner.
- New `native.probe_cross_adapter_buffer(size_bytes)` times a cross-adapter copy
  of an arbitrary buffer. The frame probe copies a *texture*; the tensor is a
  buffer, so deciding this needed that shape measured too.
- **A single run suggested a ~0.8 ms per-frame shared-handle overhead. It was
  noise.** `transfer()` measured 1.48 ms against a 0.66 ms raw copy in one run,
  then 0.70–0.98 ms in three more. Recorded because the false conclusion was
  attractive and would have sent someone optimising a cost that does not exist.

### Added — cross-adapter frame transfer (Stage 6.1)

- **`native.cross_adapter_transfer(frame)`** carries a captured frame from the
  capture adapter to a second GPU through a shared cross-adapter heap, and
  exposes the `ID3D12Resource` it lands in via
  `destination_resource_address`. On a hybrid laptop this is the missing link:
  Desktop Duplication only runs against the adapter driving the display, so a
  GPU-resident frame was previously stranded on the iGPU while the model lived
  on the dGPU.
- The heap, shared handle and both placed resources are allocated once in the
  constructor; only the copy is per-frame work.
- Shareability is validated at construction, not on the first frame — a texture
  that cannot reach D3D12 will never work on this path, and finding out during
  setup is far easier to act on than a failure mid-session. A test pins this.
- **The duplicated surface is live, and that is not a detail.** Rapidshot does
  not hold its keyed mutex during the copy, so two copies of "the same" frame
  observe different pixels — even when recorded into a single command list,
  because they execute in sequence on the copy engine. This showed up as ~2,100
  bytes differing in one screen region, reproducibly at the same offset. The
  verification path therefore snapshots the surface once and feeds both
  comparands from the snapshot.
- **Verified byte-exact on real capture.** `examples/verify_cross_adapter.py`
  transfers frames and compares all 8,294,400 bytes against a source-side
  readback of the same snapshot, then sanity-checks the result against an
  independent CPU capture so a self-consistent artefact cannot pass. Comparing
  against a CPU capture *directly* does not work at all: Desktop Duplication
  reports only changed content, so two consecutive frames differ by
  construction and no stable screen exists to compare with.
- Synchronisation is CPU-side: `transfer` blocks until the source GPU has
  finished. Correct, but it serialises the two adapters; a shared fence
  (`D3D12_FENCE_FLAG_SHARED | SHARED_CROSS_ADAPTER`) is the later optimisation.
- Verified Intel → WARP only, since the dev machine has no second hardware GPU.
  `destination_is_software` reports this so a caller cannot mistake it for a
  real iGPU-to-dGPU result.

### Added — `native.probe_cross_adapter()` (Stage 6.1)

- Verifies the whole cross-adapter chain rather than assuming any link:
  `CreateHeap` with `D3D12_HEAP_FLAG_SHARED | SHARED_CROSS_ADAPTER` →
  `CreateSharedHandle` → `OpenSharedHandle` on the second device →
  `CreatePlacedResource` on both sides. Each step is reported, so a "supported"
  verdict cannot come from a probe that stopped early.
- **Measured: 0.87 ms** to copy a 1080p BGRA frame (8.29 MB) into the shared
  heap, including copy-queue submission and the fence wait — roughly a third of
  the 2.27 ms it costs to read the same frame to the CPU. Moving a frame between
  adapters is cheaper than taking it off the GPU.
- Measured Intel iGPU → WARP, because the dev machine has no second hardware
  GPU. The result carries `representative: false` when the destination is a
  software adapter, so the number cannot be quoted as an iGPU→dGPU cost by
  accident. The *source* side is representative: an Optimus iGPU has no
  dedicated VRAM either, so it is the same system-memory copy.
- Uses a cross-adapter **buffer**, not a row-major texture:
  `CrossAdapterRowMajorTextureSupported` is an optional capability, and the
  buffer path works without branching on it. Both devices' capability is
  reported regardless.

### Fixed — `pip install rapidshot` shipped a broken package

- **The published wheel contained 5 modules instead of 25.** `pyproject.toml`
  declared `packages = ["rapidshot"]`, which names only the top-level package —
  `rapidshot.core`, `.processor`, `.util` and `._libs` were all omitted. A clean
  install failed on import:

  ```
  ModuleNotFoundError: No module named 'rapidshot.util'
  ```

  Replaced with `[tool.setuptools.packages.find] include = ["rapidshot*"]`.
  Verified by building a wheel, installing it into a fresh virtualenv, and
  importing **from outside the source tree** — the only way to see this, since
  from a checkout the subpackages are simply on `sys.path` and everything works.
- `setup.py` used `find_packages()` and was therefore correct, which is precisely
  why the bug survived: the two build configurations disagreed, and the wrong one
  is the one modern tooling uses.
- Added `[tool.setuptools.package-data]` so a built native extension ships
  alongside the package when present.

### Added — Continuous integration (Stage 0)

- **`.github/workflows/ci.yml`** with four jobs, split so a failure names its own
  cause:
  - **tests** — Python 3.9 / 3.11 / 3.13, **without** the native extension, and
    asserting `native.is_available()` is False. If this job ever needs Rust, the
    "optional extension" promise has been broken.
  - **native** — builds the Rust crate, runs the tests it unlocks, plus `fmt`
    and `clippy`.
  - **benchmarks** — measures the runner's noise floor with `--self-test` before
    reporting numbers, publishes JSON as an artifact, and runs the interleaved
    A/B as a *correctness* gate (it fails if the optimised conversions stop
    matching the originals bit for bit).
  - **quality** — README code blocks must parse, distributions build, `twine
    check` passes, and the built wheel is installed into a clean virtualenv and
    imported from outside the source tree. That last step is what catches the
    packaging bug above.
- **WARP fallback** for the test device: `TestTexture` and the buffer probe now
  fall back to Microsoft's software rasteriser when no GPU adapter is present, so
  the 18 shader-correctness tests run on GPU-less CI runners. WARP is slow but
  functionally complete, so correctness is genuinely checked; timings are not.

  **What CI cannot check**, stated in the workflow so results are read correctly:
  live desktop capture. GitHub runners have no desktop session, so Desktop
  Duplication has nothing to duplicate. Those tests skip themselves and must be
  run on real hardware before a release.

### Stage 6 delivered — GPU-resident capture to a DirectML-ready tensor

Rapidshot now takes a captured frame from the desktop to a **model-ready NCHW
float32 tensor on the DirectML device, without the CPU touching it**. The CPU
path for the same work measures ~8 ms per 1080p frame.

Documented in the README, with the ONNX Runtime call sequence a caller needs.

**Scope decision: the ORT session binding is deliberately not included.** Every
route to `OrtDmlApi` costs something permanent — vendoring ~5000 lines of header
plus hand-counted struct offsets, adding libclang via bindgen, or requiring ONNX
Runtime built from source for the `ort` crate. All of them couple Rapidshot's
core to ONNX Runtime's ABI and release cadence: a standing maintenance cost paid
by every user for one optional feature. The capture library's job is to produce
the frame in the right place and format. `output_resource_address` is the
documented contract; binding it is roughly fifteen lines on the consumer's side.

If demand appears, a separate `rapidshot-directml` package or a Python-side
`ctypes` binding both preserve that boundary — neither needs deciding now.

### Added — ONNX Runtime reachability probe

- **`native.probe_onnxruntime(dll_path)`** loads `onnxruntime.dll` at runtime
  (rather than linking against it, keeping ORT optional) and reports its version
  and supported C API versions. Confirms ORT 1.24.4 with C API versions 1–24 is
  reachable from the native shim.
- **`native.onnxruntime_dll_path()`** locates the DLL that ships with the
  installed Python package. Use it — resolving by name goes through the DLL
  search path, which on this machine finds an unrelated **1.17.1** installed by
  another application while the Python package ships **1.24.4**. The ONNX Runtime
  C API's struct layout is version-dependent, so silently binding to the wrong
  runtime is a genuine hazard rather than a cosmetic mismatch.
- Only `OrtApiBase` is traversed, which has exactly two members and a layout
  fixed by contract. The much larger `OrtApi` struct is deliberately left alone —
  see the roadmap for the open decision on reaching `GetExecutionProviderApi`
  safely, which needs the header the Python package does not ship.

### Added — D3D12 conversion shader: the tensor now lands on the DirectML device

- **`native.GpuPreprocessor12`** — the same BGRA -> NCHW float32 conversion,
  running on **D3D12** instead of D3D11. This is the step that makes the tensor
  reachable by DirectML at all: D3D11 can share only 2D textures, never buffers,
  so a D3D11-written tensor had no route to a D3D12 device. Running the shader on
  D3D12 removes the problem rather than working around it — the captured
  *texture* does share, and the output buffer is then already resident where
  DirectML binds.
- Verified against **real captured frames**: output is non-empty (76.9% non-zero)
  and **matches the exhaustively-unit-tested D3D11 path exactly** (max difference
  0.00e+00), with 411 sustained dispatches and no errors. `output_gpu_address`
  and `output_resource_address` expose exactly what
  `OrtDmlApi::CreateGPUAllocationFromD3DResource` will consume.
- Uses root constants rather than a constant buffer, removing a resource and an
  upload per frame. Command allocator, list, fence, PSO, root signature and
  descriptor heap are built once and reused.
- Shareability is validated **at construction**, not on the first dispatch, so an
  unusable texture is reported immediately with a message naming the missing flag.

  **A trap worth recording:** the synthetic `TestTexture` fixture cannot exercise
  this path. D3D11 refuses `SHARED_NTHANDLE` unless paired with
  `SHARED_KEYEDMUTEX`, and a keyed-mutex resource reads as zeros until its mutex
  is acquired — on *both* APIs. That briefly looked like a D3D12 porting bug; the
  giveaway was the already-verified D3D11 path failing on the same texture. The
  real duplicated desktop surface has its mutex managed by DXGI and needs no
  explicit acquire, so D3D12 correctness is established against live capture plus
  exact agreement with the D3D11 path, and the synthetic tests stay on D3D11.

### Added — Buffer-sharing probe, and the finding that redirected milestone 3b

- **`native.probe_shareable_buffers()`** — tests six D3D11 buffer configurations
  (structured / raw / plain, each with NT-handle and legacy sharing) for whether
  a compute shader can write them *and* D3D12 can open them.

  **Result: none of them.** Every NT-handle variant fails at creation with
  `E_INVALIDARG`; every legacy variant creates but cannot produce a shared
  handle. This is documented behaviour rather than a flag mistake —
  [only 2D non-mipmapped textures can be shared in D3D11](https://learn.microsoft.com/en-us/windows/win32/api/d3d11/nf-d3d11-id3d11device-opensharedresource).

  So milestone 3a's assumption — write the tensor in D3D11, share it to D3D12
  for DirectML — is impossible, and so is the reverse direction. **The
  conversion shader has to run on the D3D12 device instead**, which milestone 2
  already showed the captured texture can reach. That removes the sharing step
  entirely rather than working around it.

  Found by a 15-minute probe rather than partway through the ONNX Runtime FFI
  work, which is the entire argument for building this in milestones.

### Added — GPU preprocessing shader, milestone 3a (Stage 6 + 6b)

- **`native.GpuPreprocessor`** — a D3D11 compute shader converting the captured
  BGRA8 texture into a linear **NCHW float32** tensor, with resize and
  normalisation folded into the same pass. This is what DirectML consumes, and
  it collapses three CPU stages (staging read, color conversion, resize/
  normalise/transpose) into one dispatch that never leaves the GPU.
- Because the shader already touches every pixel, folding the resize and
  normalisation in costs essentially nothing — **Stage 6b is therefore delivered
  as part of Stage 6 rather than as separate work.**
- Options: `scale`/`bias` for arbitrary normalisation ranges (default 0..1, pass
  `scale=2, bias=-1` for -1..1) and `bgr` for channel order. Buffers are
  allocated once and reused, so the per-frame path allocates nothing.

  **A silent correctness bug, caught only because the output was checked against
  a reference:** the shader originally reversed the channels by hand, assuming a
  BGRA texture presents blue in `.x`. It does not — the hardware swizzles
  `DXGI_FORMAT_B8G8R8A8_UNORM` so `.x` is *red*. The result was a tensor labelled
  RGB that actually contained BGR. Nothing about its speed, stability or shape
  would have revealed this; it would simply have corrupted every model's input.
  Diagnosis: 46% of pixels matched exactly, which turned out to be precisely the
  greyscale fraction of the screen (where R==G==B), and per-channel correlation
  then showed plane 0 matching blue at 99.99%.

- **18 deterministic correctness tests** (`tests/test_gpu_preprocess.py`) using a
  new `TestTexture` with contents the test chooses, comparing against a NumPy
  reference to within 1e-5. Live capture was tried first and rejected as a
  verification basis: Desktop Duplication only reports *changed* content, so an
  idle screen produces no frames at all, and consecutive captures are not
  guaranteed identical.
- Benchmarks `pipeline.cpu_to_nchw`, `pipeline.gpu_dispatch` and
  `pipeline.gpu_plus_readback` added to the suite, using a synthetic texture so
  they are deterministic and need no desktop session.

  **Reported honestly:** dispatch submission is ~1.4 us, but the GPU executes
  asynchronously, so that is what the calling thread pays — not total work.
  Forcing a readback costs *more* than the CPU arm. That is the real lesson and
  it is printed alongside the numbers: this path wins only when the tensor is
  consumed on the GPU. Pulling it back to the CPU gives up the entire advantage.

### Changed — GRAY conversion, rounding folded

- The `+128` round-to-nearest term is now folded into the first channel's
  accumulation instead of running as its own `luma += 128` pass, avoiding a full
  read-modify-write over a 4 MB intermediate. **Bit-identical output, 1.20x
  faster**; GRAY's overall speedup against the original implementation rises
  from 1.48x to **1.85x**. Found by re-running the interleaved A/B after the
  rounding term was added and noticing the speedup had dropped.

### Added — Native GPU interop, milestone 2: D3D12 sharing confirmed (Stage 6)

- **`native.probe_d3d12_sharing(frame)`** — and it answers the question Stage 6
  hinged on. The full chain succeeds on real capture:

  | Step | Result |
  | --- | --- |
  | `QueryInterface(IDXGIResource1)` | OK |
  | `CreateSharedHandle` | OK |
  | Recover capture adapter | OK |
  | `D3D12CreateDevice` on that adapter | OK |
  | **`ID3D12Device::OpenSharedHandle`** | **OK — D3D12 sees 1920x1080, B8G8R8A8** |

  **The duplicated desktop surface opens directly on a D3D12 device.** DirectML
  runs on D3D12, so this is the precondition for zero-copy inference — and it is
  met without an intermediate copy. `RESTRICT_SHARED_RESOURCE`, which was the
  main risk to this approach, does not block a cross-API open in-process.
  Milestone 3 can bind the captured surface itself rather than a copy of it.
- Each step of the probe reports separately, with an `interpretation` naming the
  fallback, so a failure on other hardware identifies which link broke rather
  than just that the chain did.
- The shared NT handle is closed on every path, including early returns —
  leaking one per probe would exhaust the process handle table.
- Verified stable across 30 repeated probes with capture healthy afterwards.

### Changed — Benchmark harness trustworthiness

- **Live benchmarks no longer gate a change.** They depend on what is happening
  on screen, which is not a controlled input: three consecutive runs of identical
  code produced minimums of 0.346, 0.174 and 0.141 ms — a 2.5x swing. They are
  still reported, marked `(live: informational)`.
- **Sub-millisecond benchmarks no longer gate either.** Below ~0.5 ms the OS
  scheduler's granularity dominates the code under test, and drift normalisation
  amplifies it; these swing ~1.15x between back-to-back runs of identical code
  while millisecond-scale benchmarks hold within 1.02x. Marked
  `(sub-ms: informational)`.
- Both changes exist so the suite does not cry wolf. A harness that reports
  regressions that are not real gets ignored, which is worse than having none.

### Added — Native GPU interop shim, milestone 1 (Stage 6)

- **`native/` — a Rust + PyO3 extension crate**, deliberately scoped to the one
  thing Python cannot do. Profiling put the Python/COM capture loop at
  ~0.003 ms/frame, so it stays in Python; the extension exists solely because
  ONNX Runtime's `CreateGPUAllocationFromD3DResource` has no Python binding.
- **The extension is optional.** `pip install rapidshot` needs no Rust toolchain,
  and everything except GPU-tensor interop is unaffected. `rapidshot.native`
  reports availability rather than raising on import, and `require()` explains
  how to build it instead of surfacing a bare `ImportError`.
- **Milestone 1 proves the plumbing end to end**: a comtypes `ID3D11Texture2D`
  from `frame.d3d11_texture` crosses the FFI boundary and D3D11 COM calls
  succeed from Rust. Verified against live capture — Rust read back the correct
  1920x1080 / `B8G8R8A8_UNORM` description, and **401 FFI crossings in 4 s with
  zero errors** confirmed the borrow does not disturb COM reference counts.
- API: `native.describe_texture(frame)`, `native.texture_sharing_info(frame)`,
  `native.device_address(frame)`, `native.build_info()`. All take a live `Frame`
  and refuse a released one, so a dangling pointer can never reach native code.
- `native/install_dev.py` copies the built artifact into the package and
  verifies it imports, rather than reporting success on a copy Python cannot load.
- Built with `abi3-py39`, so one wheel will cover every supported Python version.

  **Finding that shapes milestone 2:** the duplicated desktop surface already
  carries `SHARED_NTHANDLE | SHARED_KEYEDMUTEX | RESTRICT_SHARED_RESOURCE`
  (`misc_flags = 0x2900`). It is therefore *already shareable*, which was not
  assumed — the interop may be able to open it on the DirectML device via its NT
  handle instead of staging through an intermediate shared resource.
  `RESTRICT_SHARED_RESOURCE` narrows who may open that handle, so this needs
  verifying rather than relying on; it is a promising lead, not a settled design.

### Added — Frame object with explicit GPU texture lifetime (Stage 3, first slice)

- **`ScreenCapture.grab_frame(region=None)`** returns a
  `rapidshot.frame.Frame` holding the `ID3D11Texture2D` DXGI produced, with **no
  staging read and no color conversion**. Measured against the CPU path on real
  capture at 1920x1080:

  | Path | Per frame | Ceiling |
  | --- | --- | --- |
  | `grab()` — CPU staging read + convert | 4.82 ms | ~208 FPS |
  | `grab_frame()` — texture stays on GPU | 0.17 ms | ~5879 FPS |

  **28x faster, 4.65 ms/frame saved.** That gap is the CPU round-trip Stage 6
  exists to eliminate — and it is already available today to consumers that want
  the frame on the GPU (inference runtimes, hardware encoders).

- **The texture lifetime is explicit, because it has to be.** DXGI refuses the
  next `AcquireNextFrame` with `DXGI_ERROR_INVALID_CALL` while any reference to
  the previous desktop surface is outstanding — this stalls capture completely
  rather than degrading. `Frame` is therefore a context manager:

  ```python
  with camera.grab_frame() as frame:
      run_model(frame.d3d11_texture)   # valid only inside the block
  ```

  - Touching `d3d11_texture` after release raises `FrameReleasedError` naming the
    cause, instead of letting DXGI fail opaquely on a later call.
  - `grab()`, `shot()` and `grab_frame()` all refuse to start while a Frame is
    outstanding, with a message that says what to do about it.
  - Garbage collection releases as a safety net and logs a warning; by then
    capture has already been blocked for an unbounded period.
  - `release()` is idempotent, and runs on exception via the context manager.

- **Frame metadata**, readable before and after release: `timestamp_qpc` /
  `timestamp` (the compositor's `LastPresentTime`, so it measures capture latency
  rather than call time), `accumulated_frames` (>1 means the OS dropped frames
  because the consumer fell behind), `protected_content`, `cursor_visible`,
  `region`, `width`, `height`, `rotation_angle`.

- `Duplicator` now records `last_present_time` and `accumulated_frames` from
  `DXGI_OUTDUPL_FRAME_INFO`; both were computed and discarded before.

- 13 tests covering the lifetime contract, plus 14 live checks including a
  sustained loop (401 frames, 0 errors) that would have stalled under the
  pre-Stage-1 texture handling.

### Added — Performance measurement (Stage 0)

- **`benchmarks/perf_suite.py`** — reproducible performance suite with JSON
  output and before/after comparison (`--compare baseline.json`). Every change
  from here on is measured rather than asserted.
  - **Minimum-sample comparison.** Background load can only make a benchmark
    slower, never faster, so the minimum is the least-contaminated statistic.
  - **`control.memcopy`** — a benchmark whose implementation never changes. Any
    movement in it between runs is machine drift, which is divided back out of
    every other comparison.
  - **`--rounds N`** pools samples across repeated runs of the whole suite, so a
    benchmark only needs one quiet moment in the session rather than one quiet
    run. This mattered: the first methodology reported **11 false regressions of
    up to 1.9x when comparing identical code to itself** on this machine (55%
    background CPU). With pooled rounds the false-positive count is **0** at the
    1.30x threshold.
  - **`--self-test`** measures that noise floor on demand, so the significance
    threshold can be justified rather than guessed.
- **`benchmarks/ab_conversion.py`** — interleaved A/B harness holding the old and
  new implementations in one process and alternating between them, so machine
  drift hits both arms equally. This is the measurement of record for the
  conversion speedups below, and it verifies output equivalence alongside timing.
- `benchmarks/baseline.json` — reference numbers for future comparison.

### Fixed — Frame aliasing (data corruption)

- **`grab()` returned a view into a buffer it had already recycled.** For every
  color mode except BGRA, the converter returned a lazy NumPy slice
  (`src[..., 2::-1]`) rather than a materialised array. `process()` then reported
  `is_still_pooled_buffer=False`, which makes `_grab()` check that pooled buffer
  straight back into the pool — while the caller was still holding a view into
  it. **The next capture silently rewrote the caller's frame in place.**
  Confirmed with a direct reproduction: a frame captured as all-10 pixels became
  all-200 after the following capture. `process()` now materialises into a
  freshly owned, C-contiguous array whenever the result is not the pooled buffer.
- The same aliasing applied to rotated output: `np.rot90` returns a view, which
  was returned directly. It is now materialised with `np.ascontiguousarray`.
- This bug is also why `process.RGB` previously benchmarked at 0.23 ms while the
  conversion alone cost 4 ms — the work was deferred to whoever read the array.
  The honest figure is ~3 ms; the old number measured nothing.

### Changed — Pixel conversion performance

Measured by interleaved A/B at 1920x1080, outputs verified identical:

| Mode | Before | After | Speedup |
| --- | --- | --- | --- |
| RGBA | 9.02 ms | 2.72 ms | **3.31x** |
| BGR | 4.11 ms | 1.61 ms | **2.55x** |
| RGB | 4.15 ms | 1.83 ms | **2.26x** |
| GRAY | 17.28 ms | 11.67 ms | **1.48x** |

- **RGB/BGR/RGBA**: replaced reversed-stride and fancy-index gathers
  (`src[..., 2::-1]`, `src[..., [2,1,0,3]]`) with per-channel contiguous copies.
- **GRAY**: moved the Rec. 601 luma from Q14/uint32 to Q8/uint16 fixed point
  (`(R*77 + G*150 + B*29 + 128) >> 8`), halving memory traffic. The whole
  intermediate stays in uint16 — the maximum is 65408, just inside the limit. Max
  deviation is one level, the same approximation OpenCV uses for 8-bit input, and
  the added rounding term removes the darkening bias that plain truncation causes.
- GRAY remains by far the slowest mode (~11.7 ms/frame). Still the strided-gather
  pattern; a candidate for a SIMD kernel if it ever matters.

### Added — Color pipeline correctness

- **`ScreenCapture.channels`** and **`ScreenCapture.bytes_per_frame(region)`**,
  so callers can size a `shot()` destination buffer correctly instead of
  guessing at the pixel format.
- **`shot()` accepts sized buffer objects.** NumPy arrays, `ctypes` arrays,
  `bytearray` and `memoryview` all report their own length, which is validated
  before any write. Raw pointers carry no size and are now only accepted
  together with the new `buffer_size` argument.
- `processor.base.COLOR_MODE_CHANNELS`, `validate_color_mode()` and
  `channels_for_color_mode()` as the single source of truth for how many
  channels each output mode produces.
- `util.ctypes_helpers.describe_destination()` resolves any supported
  destination object to `(address, size_in_bytes)`.
- Test suite for the color pipeline (`tests/test_color_modes.py`, 29 tests),
  including a sentinel-guard test that fails if `shot()` writes a single byte
  past the destination.

### Fixed — Color pipeline correctness

- **`shot()` overran the caller's buffer and crashed the process.** It always
  wrote `width * height * 4` bytes of raw BGRA regardless of the instance's
  `output_color` and regardless of the real buffer size. A capture created with
  `output_color="RGB"` writing into a correctly-sized 3-channel buffer overran
  it by a third of a frame — an access violation (`0xC0000005`), with no bounds
  check anywhere on the path. `shot()` now writes in the configured color mode
  and validates the destination size *before* capturing.
- **The size check runs up front, not opportunistically.** Validating inside the
  processor would only have caught bad buffers on calls that happened to receive
  new frame content, so on a static desktop an undersized buffer returned
  `False` for a while and only raised once something on screen changed.
  `ScreenCapture.shot()` validates before doing any capture work, so the error is
  deterministic.
- **`output_color="GRAY"` did not convert.** The GRAY branch routed through
  OpenCV, an optional dependency; when `cv2` was missing the `ImportError` was
  swallowed and the converter was replaced with an identity function, so callers
  silently received unconverted `(H, W, 4)` BGRA frames labelled as grayscale.
  GRAY is now implemented in pure NumPy using Rec. 601 luma in Q14 fixed point
  (matching OpenCV's `COLOR_BGRA2GRAY` to within one level) and returns
  `(H, W, 1)`. No conversion path depends on OpenCV any more.
- **`output_color="RGBA"` returned BGRA data.** The converter was
  `lambda img: img.copy()` on the premise that "OpenCV's BGRA2RGBA also just
  copies" — it does not; it swaps red and blue. RGBA output had its red and blue
  channels transposed.
- **Unsupported color modes failed silently.** An unrecognised `output_color`
  fell through to an identity converter deep in the pipeline and produced
  unconverted BGRA. `Processor` now validates at construction and raises
  `ValueError` listing the supported modes.
- `shot()` used `self.shot_w`/`self.shot_h` for the copy dimensions, which are
  only refreshed when a region is passed explicitly and are in screen space
  rather than the surface's memory space. It now uses the mapped region's own
  dimensions, so a rotated display no longer reads with the wrong row stride.
- `NumpyProcessor.shot()` swallowed every exception and logged it, while
  `_shot()` returned `True` regardless — a failed capture reported success.
  Errors now propagate.
- `shot()` validates that the mapped surface pitch is at least one full row
  wide before reading, rather than trusting it.

### Changed — Color pipeline correctness

- `Processor.process2()` takes an optional `buffer_size` and returns the
  backend's success flag instead of discarding it.
- README documents the channel count of each color mode and the `shot()` buffer
  contract.
- Known gap: the CuPy backend still routes RGBA/GRAY through OpenCV (with a
  device-to-host copy). Unlike the NumPy path it raises a clear `ImportError`
  when `cv2` is missing rather than failing silently, and it has no `shot()`
  implementation — `process2()` raises `NotImplementedError` there.

### Added — Stage 1: DXGI engine correctness

- **`IDXGIOutput5.DuplicateOutput1` is now the default duplication path.** The
  duplicator queries `IDXGIOutput5` and calls `DuplicateOutput1` with an explicit
  supported-format list (`B8G8R8A8_UNORM`, `R8G8B8A8_UNORM`, `R10G10B10A2_UNORM`,
  `R16G16B16A16_FLOAT`), which is what allows HDR and 10-bit desktops to be
  duplicated instead of failing. Falls back automatically to the legacy
  `IDXGIOutput1.DuplicateOutput` when `IDXGIOutput5` is unavailable.
- **`RAPIDSHOT_DUPLICATE_OUTPUT` environment variable.** Set it to `legacy` (or
  `0`, or `duplicateoutput`) to force the pre-1.5 `DuplicateOutput` path when a
  driver misbehaves on `DuplicateOutput1`.
- **Protected-content (HDCP/DRM) handling.** New
  `RapidShotProtectedContentError` is raised when duplication is denied because
  protected content is on screen, instead of surfacing an opaque COM error. The
  per-frame `ProtectedContentMaskedOut` flag is also read and logged once, so a
  blanked region is distinguishable from a genuinely black frame. Because this is
  an OS refusal rather than a transient fault, it deliberately does *not* trigger
  the re-initialization retry loop.
- `IDXGIOutput2` through `IDXGIOutput5` interface definitions.
- `Duplicator.used_duplicate_output1` and `Duplicator.protected_content_detected`
  attributes for callers and tests that need to know which path is active.

### Fixed — Stage 1: DXGI engine correctness

- **The package could not be imported at all.** `rapidshot/core/duplicator.py`
  imported `DXGI_ERROR_DEVICE_REMOVED`, `DXGI_ERROR_DEVICE_RESET`,
  `DXGI_ERROR_INVALID_CALL`, `DXGI_ERROR_UNSUPPORTED` and `ID3D11Texture2D` from
  `rapidshot._libs.dxgi`, where none of them were defined, and referenced the
  `logging` module without importing it. Any `import rapidshot` that reached the
  capture path raised `ImportError`.
- **Every DXGI error comparison silently failed.** HRESULT constants were written
  as unsigned literals (`0x887A0026`) while `comtypes` reports
  `COMError.args[0]` as a *signed* 32-bit int (`-2005270522`), so no constant
  ever compared equal to a real error code. Access-lost detection, device-loss
  detection, and timeout detection were all dead code. All constants now go
  through a `_hresult()` normalizer and are grouped into
  `DXGI_RECOVERABLE_ERRORS`, `DXGI_DEVICE_ERRORS`, and
  `DXGI_PROTECTED_CONTENT_ERRORS`.
- **Capture stalled permanently after the second frame.** The duplicator kept the
  previous frame's `ID3D11Texture2D` reference alive across acquisitions. DXGI
  refuses `AcquireNextFrame` with `DXGI_ERROR_INVALID_CALL` while any reference
  to the prior desktop surface is outstanding, so the third and every subsequent
  grab failed. The stale reference is now dropped before the next acquire and in
  `release_frame()`.
- **Double-release of the acquired desktop resource.** `update_frame()` called
  `res.Release()` by hand on a `comtypes` COM pointer, which already releases on
  scope exit — corrupting the surface's reference count. The manual call is gone.
- **The error-reporting paths crashed with `ValueError`.** Four f-strings used
  `{hresult:#010x if isinstance(hresult, int) else hresult}`, which Python parses
  as an invalid *format specifier*, not a conditional. Any DXGI error that
  reached these lines raised `ValueError` on top of the original failure. Replaced
  with a `_format_hresult()` helper.
- **`ScreenCapture` never assigned `self._output` / `self._device`,** so
  `_initialize_resources()` failed with `AttributeError` and no instance could
  ever be constructed.
- **A 10 ms acquire timeout was treated as a display-mode change.** `shot()`
  triggered a full `_on_output_change()` rebuild whenever no new frame arrived
  within the acquire timeout — the normal state of a static desktop. It now
  distinguishes "duplication is healthy but there is no new content" from
  "duplication is broken".
- **Exclusive-fullscreen transitions could hang the caller forever.**
  `_on_output_change()` retried duplication creation in an unbounded
  `while True` loop with no backoff, spinning the CPU until the mode switch
  settled or hanging indefinitely if it never did. It now retries with
  exponential backoff up to a bounded budget and returns a success flag. The
  stale stage surface — still sized for the pre-switch resolution, which is what
  produced the black-screen-in-fullscreen symptom — is now released before the
  rebuild rather than being reused.
- **Continuous mode never delivered a single frame.** `capture.py` referenced
  `PooledBuffer` without importing it, so the capture thread raised `NameError`
  on its first frame and marked capture permanently failed. Additionally, the
  deque only accepted `PooledBuffer` instances, but `_grab()` correctly returns a
  plain array whenever color conversion changes the channel count — i.e. for
  every mode except `BGRA`. Both are fixed; the deque now holds either, and
  `get_latest_frame()`, `stop()`, and the `video_mode` duplication path handle
  both shapes.
- **`_rebuild_frame_buffer()` was dead code** referencing four attributes that do
  not exist on the class (`self.__lock`, `self.channel_size`,
  `self.__frame_buffer`, `self.__head`). It now actually drains queued buffers
  and resizes the memory pool for the new resolution.
- Access-lost, session-disconnect (`DXGI_ERROR_SESSION_DISCONNECTED`, i.e. RDP
  and fast user switching) and mode-change-in-progress failures now release the
  invalidated duplication interface before raising, so no further calls are
  issued against a dead interface.
- `release_frame()` clears its acquired-frame flag in a `finally` block, so a
  failed `ReleaseFrame` no longer leaves the duplicator permanently convinced a
  frame is outstanding.
- `release()` drops any still-held frame before releasing the duplication object,
  so DXGI no longer keeps the desktop surface pinned afterwards.
- `Duplicator`'s `cursor` and `texture` fields used mutable dataclass defaults,
  which are shared across *all* instances. Replaced with `default_factory`.

### Changed — Stage 1: DXGI engine correctness

- **Reduced lock hold time in continuous mode.** The capture thread no longer
  checks evicted buffers back into the memory pool while holding
  `_capture_lock`. `PooledBuffer.release()` takes the pool's own lock, so the
  previous nesting stalled every `get_latest_frame()` consumer for the duration
  of a pool round-trip. The same change applies to `stop()` and to the
  re-initialization path.
- `Duplicator.update_frame()` now has a documented `bool` return meaning
  "duplication is still healthy" (a timeout counts as healthy). Callers must read
  `.updated` to learn whether a frame is actually present. Previously it returned
  `True`/`None` inconsistently, which is what made the timeout path look like a
  fatal error to `shot()`.
- `RapidShotConfigError` accepts an `hresult` argument, matching the other
  DXGI error types.
- `ScreenCapture.shot()` documents that it always writes raw **BGRA** regardless
  of `output_color`, and that an undersized buffer is overrun without a bounds
  check. *(Superseded within this same Unreleased block — `shot()` now honors
  `output_color` and validates the destination; see "Color pipeline
  correctness" above.)*

### Notes

- Region-aware `CopySubresourceRegion` — listed under Stage 1 in the roadmap —
  was already implemented in `_grab()` and `_shot()`; verified working rather
  than rewritten.
- The gap noted here during Stage 1 — `output_color="GRAY"` returning
  unconverted 4-channel BGRA — has since been fixed; see "Color pipeline
  correctness" above.

---

## [1.1.0]

Baseline release. This changelog was empty before Stage 1; earlier history is not
reconstructed here.
