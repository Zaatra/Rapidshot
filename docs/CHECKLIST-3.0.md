# Everything left before 3.0.0

Written 2026-12-30 against `dev` at `ba1add2` (2.12.0 and `rapidshot-native` 0.9.0
released). Sources: `ROADMAP.md` (§ 7.7 decides the order), five outside reviews of
2.12.0, the remote-support agent's own list of what it still needs, six reviews of that
list, and the code of both. `ROADMAP.md` stays the source of truth; this is the working
list.

**Scope:** Windows only. AMD, more HDR work and other systems wait until after 3.0.

**The shape of it:** build everything in 2.13, test it **once** as a release
candidate, publish 2.13, give users time with the warnings, then 3.0 only deletes
things and needs a short check.

**Order inside 2.13:** part R and D5 first, then the rest of D, then C.

Size: S, M or L, relative effort. † is a target from the roadmap, not a measurement.

---

## How testing works on this list

1. **While building:** run only the test files for the thing being changed, once,
   on one PC. No full suite, no benchmark campaign, no second PC.
2. **Push in batches.** Every push to `dev` starts 11 CI jobs, the longest about
   11 minutes. Carry on working meanwhile.
3. **All full suites, hardware runs and benchmarks are in part F**, done once.
4. **After a fix in part F,** repeat only the row that failed and the test files of
   what was changed. Repeat a benchmark only if the fix touches what it times.

**Exceptions, because their answer changes what gets built:** the soak in A1, which
runs unattended; the before/after timing of the read-only view (C3); the slow-link
comparison (R3), which runs offline; the Media Foundation tuning (R5a); and one try of
the fallback encoder on an older Intel PC (R5b), since none of the development PCs is one.

---

## A. Start now, unattended

- [ ] **A1. Run the 24-hour soak on 2.12.0** (S to start). The one-hour soak drifted
  +8.48 MiB an hour with no known source. If that is a leak, the fix belongs in 2.13.
  `python benchmarks/stream_soak.py --hours 24 --out soak.jsonl`, display kept awake.
- [ ] **A2. Name the cause of any growth, and fix it** (S to M, depends on A1).

## B. Decide before writing code

Whatever 2.13 does not warn about stays until 4.0, so these come first.

- [x] **B1. Several monitors: in** (2026-12-30), from "all the features must be
  implemented in 2.13".
- [x] **B2. Old options the 3.0 table does not mention** (2027-01-01): retire
  `prefer_integrated`, warning in 2.13. Keep `pool_output=False`, `video_mode`,
  `target_fps`, and `RAPIDSHOT_DUPLICATOR` for diagnosis and benchmarks.
- [x] **B3. The stream rules stay** (2027-01-01): `finish()` apart from `release()`, and
  `policy="block"` holding capture back for every reader (roadmap § 7.5).
- [x] **B4. Native version policy** (2027-01-01): `rapidshot-native` 0.10.0 with 2.13, and
  1.0.0 with 3.0, which also asks for more than 0.5.0. **Constraint:** published 2.x releases ask for
  `rapidshot-native>=0.5.0` with no upper limit, so a new wheel that drops the old
  classes would break them. Remove `GpuPreprocessor` and `GpuPreprocessor12` from
  the Python API only, and keep them in the wheel.
- [x] **B5. Protect `main`: yes** (2027-01-01), by requiring CI to pass.
  - [ ] Still to be set on GitHub, by the owner.
- [x] **B6. At least 30 days between 2.13 and 3.0** (2027-01-01).
- [x] **B7. One release** (2026-12-30). Every feature on this list goes into 2.13, and
  testing starts when all of them are built. The agent builds from a RapidShot commit, so
  it can still try each piece of part R as it lands.
- [x] **B8. AV1 is in 2.13** (2026-12-30), and does not wait for 3.x.
- [x] **B9. Media Foundation: measure it and find its best settings first** (2026-12-30),
  the way x264 and HEVC were measured. See R5a. The roadmap's reason for closing it does
  not hold: that run used Windows' default timer.
- [x] **B10. The Rust core's public functions stay compatible throughout 3.x**
  (2027-01-01). New ones can still be added at any time.
- [x] **B11. No more features for 3.0** (2027-01-01). What is not on this list waits.

## R. Build: capture and encoding gaps (2.13)

These came from a program that uses the Rust core, but **each has to be useful to
RapidShot's own users**, in Python too (decided 2026-12-30). What only that program would
use is not built here. **Part R is finished when R1 to R10 are built or dropped.**

In build order:

- [ ] **R1. Settle the encoder's interface** (M). **Built 2026-12-30;** left: run it once
  on an NVIDIA GPU (new thread, `chosen`, HEVC) in the test pass.
  - *A limit on the wait:* `Settings::wait`, in Python `timeout=`. NVIDIA's driver call
    cannot be stopped, so it waits on a thread that owns the encoder. Without a limit, a
    GPU that takes 10 s counts as lost, on both.
  - *Three answers:* `Output::Packet`, `NotYet`, `TimedOut`. A late packet is thrown away
    and the next picture is a keyframe. With 2 ms on Intel, 57 of 120 frames were late, and
    each of the 63 packets was the right picture and decoded.
  - *Say what was chosen:* `Encoder::chosen()`, in Python `encoder.chosen`.
  - *Room to grow:* the types are `non_exhaustive`, and a new encoder is one `Engine`.
  - *Prepared, not built:* `Rate` gets its quantiser in R2; the speed preset is a field of
    `Settings` in R3; pictures from system memory come with R5b, codecs with R10.
  - *At the release:* the native version becomes 0.10.0, which the messages already name.
- [ ] **R2. A quantiser per picture** (M). **Built 2026-12-30** for H.264 and HEVC; left:
  run it once on an NVIDIA GPU (constant quantiser through a reconfigure), and HEVC.
  `Rate::Quantiser` and `set_quantiser()`; in Python `quantiser=` and
  `encoder.quantiser`. Bitrate stays the default, unchanged.

  | `still-refine`, 1 Mbit/s, 1080p H.264 | new page there | moving area, end | encode |
  | --- | ---: | ---: | ---: |
  | target | 364 ms | 39.5 dB | |
  | **RapidShot, quantiser** | **353 ms** | **39.7 dB** | 4-5 ms |
  | the agent's own, target usage 1 | 353 ms | 39.7 dB | 3-4 ms |
  | RapidShot, bitrate | 176 ms, but at 32 dB | 32.7 dB | 3-4 ms |

  - *Two things were needed besides the quantiser:* High profile (0.3 dB) and target usage
    1 (0.4 dB), only in this mode. With Main and 7 it is 376 ms and 39.0 dB.
  - *The needs list says 611 ms for our bitrate;* that did not come out again. By arrival
    alone the bitrate is sooner, but blurred: 40 dB takes it 983 ms.
  - *It costs speed on large screens:* 14 ms a frame at 1440p against 9, 30 at 4K against
    19. `preset="fast"` (R3) is the way out.
- [ ] **R3. Buffer length and speed preset as settings** (S). **Built 2026-12-30;** left:
  run it once on an NVIDIA GPU (P1, P4, P7; P7's time with a quantiser), and HEVC.
  `Settings::preset` and `buffer`; in Python `preset=` and `buffer=`.
  *Compared once* at 1, 3, 6 and 11 Mbit/s:
  `benchmarks/encoder-settings-intel-only-2026-12-30.md`. **The defaults stay:**
  - *Buffer:* the driver's 2 s. Half a second at 3 Mbit/s is 153 ms behind, not 493, but 3
    to 5 dB coarser, and a new page is still at 23 dB after 8 more frames, not 30.
  - *Preset:* fast with a bitrate; quality with a quantiser. Quality is up to 14% fewer bytes
    and up to 1 dB, for 1.7 ms at 1080p and 6 ms at 4K.
  - *High profile* with a bitrate: mixed, so Main stays.
  - *Mind:* on Intel the buffer keeps its bytes when the bitrate changes. The agent opens at
    12 Mbit/s; its half second is 6 s at 1 Mbit/s.
- [ ] **R4. The Direct3D 11 converter: rotation, and an output that can be shared**
  (M). **Built 2026-12-30;** left: a PC without Direct3D 12, where the driver may
  refuse either (`can_turn()`, `shareable()`), and an NVIDIA GPU.
  - *In Python:* `Encoder` uses it by itself where Direct3D 12 cannot convert, and says so in
    `chosen.refused`. SDR and `crop` only. The encoder's tests pass through it here, with
    `RAPIDSHOT_CONVERTER=d3d11`, but for four that need Direct3D 12.
  - *Found on the way:* it overtook an upload that had not been sent to the GPU yet, so the
    first picture was black. Fixed: it waits first. Whole `encode()`: 8.9 ms against 6.1 at
    1080p, 28 against 19 at 4K.
  - Turned pictures and parts of them match `Converter12`'s, less than 0.1 of 255 apart on
    average. Encoded and decoded, each corner is where it belongs.
  - *Found on the way:* `wait()` came back too early, so an encoder on another device read the
    picture before. Fixed. In 2.12 no other device could read the output, so it did not show.
  - *Cost:* about 3 ms at 1080p and 9 ms at 4K here; `Converter12` stays the first choice.
- [ ] **R5a. Find Media Foundation's best settings** (M). **Done on this PC, 2026-12-30;**
  left: one older Intel PC, and HEVC (this PC has none). Microsoft's software encoder is
  done too, in `benchmarks/av1-and-software-encoder-intel-only-2026-12-30.md`.
  Numbers and limits: `benchmarks/mf-tuning-intel-only-2026-12-30.md`.

  | 1080p H.264, 20 Mbit/s, medians | screen to packet | frames a second | CPU a frame |
  | --- | ---: | ---: | ---: |
  | oneVPL (`rapidshot.Encoder`) | 14.4 ms | 99.9 | 1.3 ms |
  | **Media Foundation, tuned** | **16.2 ms** | **100.1** | **1.1 ms** |
  | x264 | 17.1 ms | 96.3 | 10.1 ms |
  | Media Foundation as the roadmap judged it | 43.5 ms | 64.4 | 0.6 ms |

  - *It needs two things:* a 1 ms Windows timer, and a graphics device of its own, because
    the capture blocks a shared one while it waits for the next frame.
  - *Rate control:* constant bitrate, with the zero bytes it pads frames with cut off each
    packet. Pictures stay identical. A still picture costs 458 bytes a frame, not 17,860.
  - *Not peak-limited:* it stops at a quality, so it never went above 10.6 Mbit/s and was
    4 dB behind oneVPL at 20. Constant is 1.1 dB behind.
  - *Open:* at 2 Mbit/s full-screen motion takes 5.5, through oneVPL too.
  - *Mind:* the timer changes the whole host program, and Windows 11 ignores the request
    from a program without a visible window unless it opts out of that first. So it has to
    be documented, and undone when the encoder closes.
- [ ] **R5b. Windows' own encoders as the fallback** (L). **Built 2026-12-30,** tested on
  this PC with oneVPL switched off (`RAPIDSHOT_ENCODER`). Left: one older Intel PC, NVIDIA's
  through Windows on the laptop, HEVC, AMD. The order: oneVPL or NVENC, then the
  GPU's through Media Foundation, then Microsoft's H.264 on the CPU.
  Numbers: `benchmarks/windows-encoders-intel-only-2026-12-30.md`.
  - *Changed from R5a:* peak-limited, not constant. Intel's says yes to a new constant
    bitrate and keeps the old one; Microsoft's sends 60 Mbit/s for 12, then freezes the
    picture for seconds. *Price:* less fine at high bitrates.
  - *Found:* neither writes the colours into the stream, so `sps.rs` does. Microsoft's
    decodes wrong below quantiser 12, so that is its finest, and it is opened again for a
    new bitrate (24 ms). Intel's sometimes stops for good going down from 200 Mbit/s, and
    is then opened again. Intel's driver leaves 3 to 4 handles for each encoder opened.
  - *The agent's lessons:* tested are the encoder that holds a picture back, the one listed
    twice, the order for each GPU maker, the 4 MB buffer and the timer put back. Settings are given
    before and after the media types. Only the encoders of the capturing GPU are listed, so
    NVIDIA's is not tried for Intel's screen; not run. AV1 through Windows is not offered.
- [ ] **R6. "Is this the same picture?" for the captured texture** (M). **Built
  2026-12-30:** `PictureCheck`, in Rust and Python. Left: an NVIDIA GPU and a real HDR
  display (HDR formats are tested with made-up pictures).
  - It compares **before** conversion, so the conversion is saved too, and NV12's halved
    colours cannot hide a change. One bit of one pixel is a change, in all four formats a
    capture can have; only which NaN an HDR value is gets lost.
  - Another source, size, format, rotation, crop or GPU is a change. Only the crop counts.
  - *The case it is for:* a window hidden from capture repainted 40 times. Windows
    delivered 41 frames there; 1 was a change. With the window visible, 41 were.
  - *Cost on this PC:* 0.5 ms unchanged and 0.9 changed at 1080p, 1.3 and 2.6 at 4K;
    converting and encoding take 5 and 17. Nothing, and no memory, until first used.
  - *Not for frames of a `SharedFrameBus`:* those belong to the capture thread's device.
- [x] **R7. HDR state and SDR white in Rust.** **Dropped 2026-12-30:** Python has it.
- [ ] **R8. The screen as it is now** (S). **Built 2026-12-30:** `grab(now=True)` and
  `grab_frame(now=True)`; in Rust `screen`. For a still screen, where Windows' capture gives
  nothing. Left: a rotated display, an HDR display, a second display, and a lock screen.
  - *Never an older picture:* a window changed colour 40 times and each copy had the new
    one. Its pixels equal a normal grab's. It raises on the wrong desktop, with the display
    asleep, outside the displays, and after a change of resolution.
  - *Cost on this PC:* 25 ms for a frame at 1080p, 11 for a small region.
- [x] **R9. `make_process_per_monitor_aware()` in Rust.** **Dropped 2026-12-30.** What
  Python does about it is D6.
- [ ] **R10. AV1** (L). **Built 2026-12-30** on Intel through oneVPL, in Rust and Python;
  left: **NVENC's AV1**, on the RTX laptop. It needs a newer interface than the 11.1 used
  today; keep 11.1 for older drivers. Until then NVIDIA GPUs refuse AV1 and say so.
  Numbers: `benchmarks/av1-encoder-intel-only-2026-12-30.md`.
  - `Encoder("av1")`, and `finest_quantiser=` for every codec, through oneVPL only. One
    temporal unit a call; a new bitrate takes no keyframe up to 2.5 times the first one.
    A quantiser per picture works too, up to 255.
  - *Changed from the measurement:* constant bitrate. Variable took 2 to 3 seconds to follow a
    new one, and with the fast preset sent up to four times too much. The zeros that
    constant fills packets up with are cut off (`obu.rs`).
  - *Preset:* balanced. 8 ms at 1080p, 11 at 1440p, 24 at 4K, where fast takes 17.
  - *Against H.264:* 3 to 5 dB finer on motion at 2 Mbit/s, but a new page is coarser.
  - *Never handed on:* Windows' and the software encoder are not tried for AV1.
  - Not run: Arc, or any other Intel GPU.
**Not RapidShot's:** decoding, packet parsing, pacing, and choosing when to send what at
which quality. Switching the program over that uses the core (was R11) is work in its own
repository, and 3.0 does not wait for it.

## C. Build: the last features (2.13)

- [x] **C1. Window options in `create()`** (M): `client_area=`, `cursor=`, `border=`.
  - Checked at 100% scaling: a real window through resizes, a menu, maximising and
    minimising; its edges and place exact.
  - **Not yet met:** "correct on scaled and mixed-DPI displays". Both displays here are at
    100%. `tests/test_window_options.py` also checks scaled displays, when it runs on a PC
    that has one (F5).
- [x] **C2. Cursor drawn into the image** on Desktop Duplication (M):
  `create(cursor=True)`, in `rapidshot/core/cursor_overlay.py`.
  - Checked: all three kinds against a reference in Rust, in six combinations of format
    and white level and four rotations; live against Windows' own drawing, at most 1 step
    of 255 apart; 275 images with a moving pointer, no change left untold.
  - Not run: a real HDR or rotated display, NVIDIA.
- [x] **C3. Read-only view of the captured frame** for consumers that read a few
  pixels (M): `camera.grab_view()`, in `rapidshot/frame_view.py`.
  - Checked: 12 random runs with other calls, rotations and lost displays in between, and
    views held meanwhile; 1,199 images on a real screen against a full copy, 901 of them
    brought only in part, 401 with the drawn pointer; 0 wrong. Arrays dropped on other threads after their camera.
  - Intel, 1080p, 144 pixels read: 0.75 ms against 1.89 for `grab()` with a small window
    changing, 1.8 against 2.5 with a big one. A whole image costs what the bare Windows
    calls do (2.02 against 2.08 ms).
  - **Not yet met:** "within 20%† of 500 µs" is a figure from the RTX laptop, where
    `windows-capture` was timed (F23). Not run either: a real HDR or rotated display.
- [x] **C4. Public recording and replay, `.rsrec`** (M): `camera.record(path)` and
  `create(source=Recording(path))`, in `rapidshot/recording.py` and
  `rapidshot/core/replay.py`. The README says plainly that a recording contains the screen.
  - Live at 1080p on Intel: what is played back equals what was captured, with `grab()`,
    `grab_tiles()` and `GpuConverter`, also for a window (WGC) and under the shared bus.
    `grab()` 8.1 ms at the median while recording, 7.8 without.
  - The whole image is read back each time, so a recording also shows where Windows'
    rectangles were wrong.
  - **Not yet run:** a file from one PC played on another (the point of it: do it with the
    RTX laptop), and recording a real HDR or rotated display (only made-up images so far).
- [x] **C5. Several monitors**, with the time skew shown, and regions across displays
  (M): `rapidshot.MonitorGroup`, in `rapidshot/monitor_group.py`.
  - `skew_ms` is 0 if all images were on the screen at one moment. A plain difference of
    present times would call a display that stands still "behind".
  - Live, one window over two displays (100 and 75 Hz, one Intel GPU): 557 of 557 bundles
    showed the same update on both. In all 555 that could be checked the skew was 0, and
    said so; a skew above 0 was only tested with made-up displays. Without the 1 ms wait after a change, 12 to 17% mixed two updates.
  - NumPy only. GPU frames of several displays still need a camera each.
  - **Not yet run:** displays on different GPUs, with different scaling, or rotated, and a
    real display that sleeps or is unplugged (only with made-up displays so far).

## D. Build: the new API, next to the old one (2.13)

A warning has to name a replacement, so each replacement has to exist in 2.13.

- [x] **D1. One exported base error** (M): `RapidshotError`, in `rapidshot/util/errors.py`,
  with `TryAgainError`, `SourceGoneError`, `MisuseError` and, added, `UnavailableError`
  for what this PC cannot do, which is none of the three.
  - No old error gained or lost a built-in parent, checked against the real 2.12 classes.
    `tests/test_errors.py` holds the list, and fails if the package raises a plain
    `RuntimeError` anywhere again.
  - `capture has failed for good` has its own class now, `CaptureFailedError`, for D2.
  - For 3.0: whether `RapidShotError`, one letter from `RapidshotError`, should go.
- [x] **D2. Calls on permanent failure** (S). All of them returned `None`, the same as
  "nothing new", and `shot()` `False`. 2.13 has `create(raise_on_failure=True)` and, without
  it, one `FutureWarning` for each camera. In `rapidshot/util/failure.py`.
  - A released camera was as silent, and is treated the same.
  - For H1: always raise. Keep accepting `raise_on_failure=True`, which then says nothing
    new; `False` has to go.
  - For D7: `warn_caller()` there warns about the caller's line, however deep the call.
  - For D8: `dxcam_compat` passes the option on. Whether its `grab()` should go on
    returning `None` in 3.0, as DXcam's does, is open.
- [x] **D3. `source=` does everything** `device_idx` and `output_idx` can (S). `Monitor(n)`
  could already name every display; what was missing is how to find `n`. `output_info()`
  now shows it, with the display's position.
  - For D7 and H1: two calls do not become quite the same. `create()` takes the primary
    display only if it is on the first adapter, `Monitor()` on any. And without `source`
    the backend is always Desktop Duplication, with it what the planner measured.
  - For D7: name the exact `Monitor(n)` in the warning.
- [x] **D4. A GPU output choice that names no vendor** (S): `output_memory="gpu"`, and
  `camera.output_memory`. It raises where `nvidia_gpu=True` falls back to NumPy.
  - Not run: with CuPy on an NVIDIA GPU, `test_create_options.py::test_the_pixels_are_there`.
  - For H1: `ScreenCapture(nvidia_gpu=)` and the attribute of that name go too.
  - For D8: with it `get_latest_frame()` still gives NumPy unless `as_numpy=False`.
- [x] **D5. One change history per consumer** (L), shared by `grab_with_changes()` and
  `grab_tiles()`. Built as `camera.track_changes()`, in `rapidshot/change_tracker.py`.
  The camera's own two methods are unchanged in 2.x.
  - Checked: 12 random runs, about 6,000 maps against a pixel scan, with other calls,
    failures, rotations and lost displays in between; 843 images on a real screen; 0
    wrong. Eight deliberate faults were each caught. Cost as before or lower, except
    0.1 ms more for tiles on a calm screen.
  - For 3.0: put `camera.grab_tiles()` and `camera.grab_with_changes()` on one shared
    history. For D7: warn when a program mixes the two, and name `track_changes()`.
  - Not run: NVIDIA, a rotated or second real display, a window source, several threads.
- [x] **D6. DPI awareness explicit and documented** (S): `set_process_dpi_aware(False)`.
  RapidShot now reads display positions with only its own thread DPI aware, so it no longer
  needs the program to be.
  - It concerns nearly everyone: `python.exe` 3.13 and 3.15 are DPI *unaware*, unlike what
    the code said. The change reaches windows that are already open.
  - Not checked: a display with scaling (both here are at 100 %). On the 150 % laptop run
    `tests/test_process_dpi.py`, and compare the pointer's position with `False`.
  - For D7: warn when RapidShot changes a program that did not decide, perhaps only if a
    display is scaled, since otherwise nothing changes.
  - For H1: 3.0 leaves the program alone unless it calls `set_process_dpi_aware(True)`. The
    README already says so.
- [x] **D6b. Repair `video_mode` and `target_fps`** (M), found while deciding B2. Repeats
  come from a copy the stream keeps for itself, and ticks are counted from the start.
  - Checked: 5 colours, with and without the pool, 4 ways to read, each taking every frame;
    live on both backends and the native duplicator; real video files of 4 s.
  - Not run: CuPy frames on an NVIDIA GPU, only a stand-in.
- [x] **D7. Deprecation warnings** for every old form (S), each naming its replacement:
  `DeprecationWarning` for what 3.0 removes, `FutureWarning` for what it changes silently.
  In `tests/test_old_forms.py`; the table is in the README, "Preparing for 3.0".
  - Also for `create()` on a PC whose primary display is not on the first adapter: 3.0
    should take the primary one there, as `Monitor()` does.
  - `dxcam_compat` is off the old forms already, and keeps making the program DPI aware, as
    DXcam does. It has to in 3.0 too.
  - Cannot be seen by a warning: `create(output_idx=None)` and `raise_on_failure=False`.
    For H1: refuse them with a message that names the replacement.
  - For H1: `create()` in 3.0 should refuse options given by position.
  - Not run: a really scaled display (RTX laptop), only made-up ones.
- [x] **D8. Move our own code off the old forms** (M): README, examples, benchmarks,
  `rapidshot/_bench` (which ships, so its users would see the warnings), tests. Our own
  deprecation warnings now fail the tests, here and on GitHub.
  - A test that uses an old form on purpose carries the `old_form` marker. For H1: those
    are the tests to delete or change.
  - Only a warning still: plain `create()` where the primary display is on another adapter.
    It depends on the PC, not on our code.
  - For H1: `perf_suite.py`, `cross_adapter_ordering*.py` and `test_gpu_preprocess.py` use
    the native `GpuPreprocessor` classes directly, which give no warning.
  - Not run: `examples/gpu_tensor_to_cupy.py` and the benchmark's `rapidshot-direct` path
    on an NVIDIA GPU, since both moved to `GpuConverter`.

## E. Clean up, document and prepare

**Repository**

- [x] **E1. Merge `main` back into `dev`** (S): the RTX harness fixes in `.test/`.
- [ ] **E2. Delete `deps/windows-0.101` and its worktree** (S). Nothing to merge: `dev`
  already uses `windows` 0.101.
- [ ] **E3. Correct `ROADMAP.md`** (S). Out of date: "2.9.0 is the current release"; the
  RTX fixes "not in the pushed branch"; `Protocol` interfaces "not started"; the DPI
  result "unchecked"; `test_nearest_output_matches_a_cpu_reference`, which is gone; the
  exit table, still scored for 2.9.0; and the 3.0 example, which uses `bus.changes()`,
  left out on purpose. Add part R to § 7.7, and drop its "cut in this order" list (B7).
  Reopen Media Foundation there and in § 7.3a: the 45.2 ms was measured with the default
  timer (R5a).
- [ ] **E4. Remove leftovers** (S): `diagnostic_script.py` and
  `rapidshot_diagnostics_results.txt` (April 2025), merged branches, dead worktrees.
- [ ] **E5. Shorten CI on `dev`** (S): the oldest and newest Python plus the native
  job; the full matrix on `main`, pull requests and releases.
- [ ] **E6. Mark live tests** (S), so the rest can run without a screen.

**Documentation**

- [ ] **E7. Hosted docs with an API reference** (M).
- [ ] **E8. Migration guide, 2.x to 3.0** (M): before and after for every changed call.
- [ ] **E9. Compatibility policy** (S): what stays stable, and which native versions
  work with which release.
- [ ] **E10. Correct what `Encoder.bitrate` promises** (S). It says a change "takes no
  keyframe". On Intel it takes one when the driver refuses the change.
- [ ] **E11. Say what 3.0 will not do** (S): capture games before Windows composes them,
  show protected video, prevent mixed frames, promise AMD, return HDR as HDR, share
  frames between processes.

**Write the test tools, but do not run the campaign yet**

- [ ] **E12. One recovery script** (M) that watches both backends at once, with tiles,
  a shared bus, a detector and an encoder running. Each event below is then done by
  hand once per PC, not once per feature.
- [ ] **E13. Add `wc-cuda` to `rapidshot benchmark`** (S). The nearest rival, still
  missing.
- [ ] **E14. Write down every pass limit** before anything in part F runs (S).

---

## F. Test everything, once (2.13 release candidate)

Start when R, C, D and E are finished and nothing else is planned to change.

**Any PC**

- [ ] **F1.** Full suite, without and with the native extension; `cargo test`; full CI.
- [ ] **F2.** Change-map fuzzing: 0 missed tiles in 10,000† cases.
- [ ] **F3.** The agent as released, built against the new Rust core: it compiles, or the
  changelog says what to change.

**Intel PC**

- [ ] **F4.** Full live suite, on both displays and both backends.
- [ ] **F5.** Mixed display scaling: window options, `to_screen()`, regions, and several
  monitors at once with their time skew.
- [ ] **F6.** 24-hour soak, with an encoder running, and 1,000† camera create/destroy
  cycles: no unexplained growth. Unattended.
  - The same for opening and closing each encoder. Intel's Windows encoder is known to
    leave 3 to 4 handles each time; a program that does it for days must still run.
- [ ] **F7.** The agent before and after, on one screen, one run. Hold what 2.12 gave it:
  at most 1.0 Mbit/s and 7.9 ms from capture to send while scrolling at 60 fps, 1.2 Mbit/s
  and 4.7 ms for a new page each second. Include the privacy cover (no needless frames),
  a still lock screen (a first picture appears) and a stalled encoder (reported in time).
- [ ] **F8.** A display that is really rotated, through both converters.

**Older Intel PCs: one visit each**

- [ ] **F9.** The UHD 630 PC with the 4K screen: fallback encoder, and F24.
- [ ] **F10.** A PC whose graphics have no Direct3D 12: the Direct3D 11 converter, and the
  move away from an encoder that holds frames back.

**RTX 4060 laptop: one visit per MUX mode**

- [ ] **F11.** Full live suite, CUDA tests included, in each mode.
- [ ] **F12.** 0 wrong GPU frames with a slow consumer.
- [ ] **F13.** A session of the agent on NVIDIA, never tried, and one with HEVC on the
  Intel chip. Make NVENC refuse once: the fallback must take over.
- [ ] **F14.** Idle cost of the exact paths at most 5% over `grab()`. The hybrid run
  was inconclusive for tiles last time.

**Recovery by hand, with E12, on both PCs**

- [ ] **F15.** Display sleep: 30 seconds, 5 minutes, 1 hour.
- [ ] **F16.** Lock and unlock, several times. A UAC prompt.
- [ ] **F17.** Monitor unplugged and plugged back in.
- [ ] **F18.** Fullscreen in and out. Resolution and refresh rate change.
- [ ] **F19.** Adapter change. Remote desktop, connecting and disconnecting.

**Benchmarks, on an otherwise idle PC**

- [ ] **F20.** Nothing over 5%† slower than 2.9.
- [ ] **F21.** Paused reader adds at most 10%† to the others' p95. Passed in 2.12;
  repeat only if the bus changed.
- [ ] **F22.** Encoder against the read-back path. Passed in 2.12, but **must be repeated**:
  part R changes the encoder.
- [ ] **F23.** Fresher pixels than DXcam, `windows-capture` and `wc-cuda` at equal
  correctness. Refresh the README tables from this run.
- [ ] **F24.** Full-screen 4K: tiles, bus and encoder. The HDR test PC has a 4K screen
  (Intel; HDR off). Never run live. Its GPU is too old for oneVPL, so the encoder part
  needs R5b.

## G. Release 2.13

- [ ] **G1.** Publish 2.13 and its native wheel; put `dev` on the next version.
- [ ] **G2.** Announce what 3.0 removes, and wait as decided in B6.
- [ ] **G3.** Fix what users report. No new features.

## H. 3.0.0

- [ ] **H1. Delete what 2.13 deprecated** (M): D1 to D4 and D6, and the two old
  preprocessors.
- [ ] **H2. Remove "provisional"** from the exact-change APIs: README, three places (S).
- [ ] **H3. Raise the native floor** and make the Rust core's promise, as decided in B4 and
  B10 (S).
- [ ] **H4. Rewrite the README's opening** around what was measured (M).
- [ ] **H5. Changelog, `SECURITY.md`, migration guide** brought to 3.0 (S).
- [ ] **H6. Short final check:** full suite once per PC, full CI, F20 once, and the
  migration guide's examples run as printed. Part F is not repeated, because 3.0 only
  deletes. If it turns out to change behaviour, repeat the rows it touches.
- [ ] **H7. Publish.**

---

## Not needed for 3.0

| Idea from the reviews | Why not now |
| --- | --- |
| 4:4:4, intra-refresh, sharper regions inside a frame, RTP or WebRTC | New features nobody waits for. AV1 and the quantiser moved to part R |
| B-frames for HEVC | They hold frames back, which is what a live session cannot have |
| A tuned AMD encoder | After 3.0. AMD gets the fallback (R5b) |
| A size limit per frame, or bandwidth estimation, in RapidShot | The agent already decides that, and should |
| Bus between processes, C interface, other languages | First 3.x candidates (roadmap §§ 7.6, 7.7) |
| Tolerance in `tensor.changed` | New feature. A crop or region already keeps a clock or cursor out |
| GPU JPEG and PNG, presets, ML helpers beyond `rapidshot-ort` | New features |
| Memory parity with BetterCam | `grab()` holds 20-70 MB more than DXcam because it reuses buffers; `grab_frame()` adds 1-2 MB. Document it |
| AMD, HDR on NVIDIA, 10-bit HDR | After 3.0, by your decision |
| Older Windows build, headless display | Asked of users since 2026-11-09; not a gate |
| Comparisons with RustDesk, AnyDesk, TeamViewer | They compare whole products, so they belong to the agent, not to this release |
| `GOVERNANCE.md`, OpenSSF Scorecard | Optional, any time |

## What the reviews got wrong

- **"No encoder, no shared bus, no async API":** all three shipped, in 2.12 and 2.10.
- **"`shot()` can overrun its buffer":** fixed, with tests.
- **"Is the CUDA leak fixed?":** yes, in 2.11 (`cuMemFree_v2`), as are the NV12 shader
  split for rotated displays and the `GpuPreprocessor` flush.
- **"Six commits after 2.12.0 to reconcile":** four merges and two harness commits. The
  library code on `main` is identical to the release.
- **"Confirm it installs from PyPI":** `rapidshot` 2.12.0, `rapidshot-native` 0.9.0 and
  `rapidshot-ort` 0.1.0 are all listed there. CI passed on the release commit.
- **"A 2.14 for validation":** not needed if part F is done once on the 2.13 candidate.

About the agent, checked in its source and its report:

- **"Four in five of its PCs cannot be encoded for":** not by RapidShot. They work today
  through the agent's own Windows encoder. R5b removes duplicate code; it repairs nothing.
- **"3 Mbit/s got worse, fix it first":** true in the offline test (371 ms against 291 to
  reach 48 dB), but it hardly shows. The one page that never got there stopped at 47.9 dB,
  and above about 45 text looks clean. On Intel a session also leaves RapidShot's encoder
  after 5 seconds under 5 Mbit/s. R2 and R3 cover it; it is a goal, not a gate.
- **"The one-second buffer and two-second keyframes cause it":** neither applies. One
  second is NVENC's setting, and this was measured on Intel. The keyframe interval exists
  only in the Python class, which the agent does not use. The cause is not known; R3 looks.
- **"What made scrolling twelve times smaller?":** the agent's old encoder ran at a constant
  bitrate and filled the rest with padding. RapidShot's does not.
- **"Covers every PC":** a count of processor models, not a test. Only F9, F10 and F13 show it.
