# RapidShot: the road to 3.0

Written 2026-12-28 against `origin/main` at `7c20cad` (2.9.0 released, tree at
2.9.1.dev0). It combines five outside proposals for 3.0 with what this
repository has already shipped, measured and rejected. `ROADMAP.md` remains the
source of truth; this is a proposal to fold into it, and the places where it
disagrees with the roadmap are marked.

**Scope set by the maintainer:** Windows only. Other operating systems, AMD
work and further HDR work wait until after 3.0.

---

## 1. The short version

**What 3.0 should be:**

> Capture the screen once, and give every consumer exactly the pixels it needs:
> whole, changed-only, as a model tensor, or as encoded video. No consumer slows
> another down, and every result can be checked.

**What has to be built.** Most of what the five proposals ask for already
exists. Six real gaps remain:

1. Exact changed tiles work for one-shot capture only, not for a running stream.
2. One capture cannot feed several consumers.
3. There is no async or event-driven API.
4. Tensors lack letterboxing, per-channel mean/std and mapping boxes back to the screen.
5. There is no encoder, only the NV12 texture an encoder needs.
6. The public API has inconsistencies that only a major version can fix.

**The order:**

| Release | Theme | Why here |
| --- | --- | --- |
| **2.9.x** | Settle and prove | Closes open evidence and gives later releases a way to test without a live desktop |
| **2.10** | Changes as a stream | Extends the feature nobody else has, on the CPU, where it is already proven |
| **2.11** | Model-ready tensors | Small, independent, and the most common need of ML users |
| **2.12** | Capture once, on the GPU | The shared frame bus, with the encoder as its first demanding consumer |
| **2.13** | Windows edges and API freeze | Finishes sources and recovery, and warns about everything 3.0 removes |
| **3.0** | The contract | Removes what 2.13 deprecated. No new features |

3.0 itself should be dull. Every feature ships and gets used in a 2.x release
first, so the major version carries only the breaking changes.

---

## 2. What the five proposals got right and wrong

| | Proposal | Best contribution | Main problem |
| --- | --- | --- | --- |
| A | Generic NVIDIA capture library | Numeric exit criteria; keep vendor and pixel format out of the API | Written without seeing the repo. Assumes NVFBC and a CUDA core |
| B | Encoder, bus, preprocessing graph | Names the encoder and the bus as the missing pieces | Reads an older roadmap; the "graph" is already one dispatch |
| C | Correctness, compute, differentiation | Error taxonomy, letterbox metadata, CUDA semaphores, a replay source for CI | Lists the `shot()` overrun as open; it is fixed |
| D | Prove, promote, extend, polish | Closest to the project's evidence: change stream, fuzzing, long soak | Predates the final 2.9.0, and wants to ship ideas that lost their measurements |
| E | 74-task Windows roadmap | Per-consumer change history, `wait_for_change()`, targets for a paused consumer | Too wide for one release line; its files were not available (below) |

**Proposal E's files could not be reviewed.** Its roadmap and engineering kit
were linked as `sandbox:/mnt/data/...`, which only existed in that chat. The 74
tasks and the 18-test prototype are therefore not assessed here. The prototype
covers the same ground as 2.10 and is worth a look if you still have the zip.

### Where they agree

| Idea | Proposals | Decision |
| --- | --- | --- |
| One capture, many consumers | A, B, E (D as multi-region) | **Yes.** 2.10 on the CPU, 2.12 on the GPU |
| Hardware encoder | A, B, C, E | **Yes, behind a gate.** 2.12 |
| Async or callback API | A, B, C, D, E | **Yes.** 2.10 |
| Letterbox and normalisation | C, D, E | **Yes.** 2.11 |
| Continuous exact changes | D, E | **Yes.** 2.10, first |
| Rotation on the GPU path | B, C, E | **Yes.** 2.11 |
| Record and replay | C, E | **Yes.** Test tool in 2.9.x, public in 2.13 |
| Long soak, fuzzing | A, D, E | **Yes.** 2.9.x |

### Proposed as missing, but already shipped

| Proposed | What exists today |
| --- | --- |
| Fused crop, resize, colour, normalise, FP16, NCHW | `GpuConverter`, one dispatch (2.6) |
| Several regions from one capture | `process(frame, regions=[...])`, one dispatch (2.6) |
| Torch, CuPy and DLPack export | `to_torch()`, `to_cupy()`, `to_dlpack()` (2.6) |
| Latest-only, drop-oldest and block policies | `start(policy=..., max_age_ms=...)` (2.8) |
| Drop and age counters | `stream_stats` (2.8) |
| Dirty and move rectangles, timestamps, sequence IDs | `Frame` metadata (2.5) |
| Automatic recovery, observable | `generation`, `recovery_count`, `last_recovery_reason` (2.5) |
| Backend selection | `plan()` and `backend="auto"` (2.7) |
| `bench` and `doctor` commands | `rapidshot benchmark` and `rapidshot diagnose` |
| `shot()` bounds and colour mode | Fixed and tested, including a one-byte overrun guard |
| Type stubs, SBOM, attestations, abi3 wheel | Shipped with 2.0 and the native wheel |
| "The NVIDIA trip" (D's first priority) | **Done 2026-11-27**, both MUX modes (`rtx-4060-2.9.0.md`) |

### Proposed, but already measured and rejected

These stay rejected unless a new measurement contradicts the old one.

| Proposed | Evidence against it |
| --- | --- |
| NVFBC backend (A) | NVIDIA lists it as deprecated on Windows 10 and later, last supported on version 1803 |
| Native core for speed (A) | Binding overhead is 0.003 ms of an ~8 ms frame |
| GPU-side change comparison with readback (B, D) | Lost on Intel (0.77 against 0.48 ms), and lost three of four workloads on the RTX 4060 |
| Adaptive idle wait as default (D) | Saves idle cycles, but stopping rises from 7.2 to 23.6 ms median and 62 ms worst case |
| Carrying detections across scrolls (D) | Faster in Chrome, slower in Word, nothing usable in Excel |
| Priority ranking and repeat cache (D) | Consumer-side helpers at best; keep as recipes |
| Encoding through Media Foundation | Slowest route tried: 45 ms screen to packet against 25.7 ms for NVENC |
| Consumer policy that adapts itself | Behaviour nobody can reason about; `max_age_ms` covers the need |
| Audio, scenes, injected game hooks | Outside the product (roadmap § 8) |

**One nuance.** Proposal E's GPU-only gate is *not* the rejected experiment. The
rejected one read the frame back to the CPU, and that readback dominated the
cost. Deciding on the GPU and never reading back is untested, so it gets one
bounded experiment in 2.12.

---

## 3. Facts that shape the plan

- **The lead is change detection plus GPU delivery, not raw `grab()`.** For a
  consumer that looks at a few pixels, `windows-capture` costs about 500 µs a
  frame against 1,770 µs here, because it hands out a view instead of a copy.
- **Staging only changed tiles matters most on a discrete GPU.** Delivery age
  fell from 11.43 to 2.33 ms across PCIe.
- **Skipping inference is not free on a laptop.** On the RTX 4060 it removed 75%
  of the model calls, but first detection went from about 21 to 37-41 ms because
  the GPU clocks down between calls. Event-driven features must report latency,
  not only work saved.
- **CI has no desktop.** Everything in 2.10 and 2.12 is about ordering and
  dropped frames, which live capture cannot reproduce. A replay source has to
  come first. The roadmap ranks replay 12th; this plan moves it up.
- **There is a direct rival now.** `wc-cuda` 0.1.4 (2026-12-01) wraps
  `windows-capture` and delivers PyTorch CUDA tensors, with sister packages for
  AMD and Intel. It belongs in the benchmark. `CudaGrab` does not: it has had no
  push since May 2025.
- **Very few people use RapidShot yet.** About 293 downloads last month, 7
  stars, and one issue ever opened by someone else. More features alone will
  not change that, so each release below includes something that helps adoption.

---

## 4. The work, release by release

Size is relative effort: S, M or L. "Done when" is the acceptance test. Limits
marked † are targets proposed here, not measurements.

### 2.9.x: settle and prove

| # | Work | Size | Done when |
| --- | --- | :-: | --- |
| 1 | **Replay source (internal).** Feeds recorded or synthetic frames with timestamps, dirty rects, gaps and resets through the normal capture path | M | Exact tiles, stream policies and recovery run in CI with no desktop |
| 2 | **Fuzz the change map.** Random edits: scattered, alpha-only, edge-clipped, sub-tile, with frame gaps | S | 10,000† cases per CI run agree with a full pixel scan |
| 3 | **Explain the memory drift.** The one-hour soak drifted +8.48 MiB/hour with no known source | S | A 24-hour run is flat, or the growth has a named cause |
| 4 | **Add `wc-cuda` to `rapidshot benchmark`** | S | It appears in the published tables, verified like every other path |
| 5 | **Correct `SECURITY.md`** and fold this plan into `ROADMAP.md` | S | 2.9.x is listed as supported (it still says 2.8.x) |
| 6 | **Rescue the RTX harness fixes** before deleting `bench/rtx-harness` (section 8) | S | The fixed scripts are pushed, or known to be gone |

### 2.10: changes as a stream

| # | Work | Size | Done when |
| --- | --- | :-: | --- |
| 1 | **Exact changes from a running stream.** Today `start()` and exact tiles refuse each other | L | Every change map matches an independent comparison, under every policy |
| 2 | **Change history per consumer.** Each consumer's map is relative to the last frame *it* took, not the last one captured | L | A slow consumer misses no change on frames it skipped |
| 3 | **Subscriptions.** Several regions on one camera, each with its own `max_rate`, `policy` and `max_age_ms` | M | Four consumers cause one acquisition per frame, not four |
| 4 | **`wait_for_change(region, after, timeout)`** | S | Replaces `sleep()` in an automation script and never misses a change made before the call |
| 5 | **`async for` and `on_change(callback)`** | M | Cancelling leaves no thread or lease behind; a slow callback never blocks capture |
| 6 | **Exact changes for single windows** | M | Works on WGC, using its dirty regions where Windows offers them and a full comparison otherwise |
| 7 | Recipes: change-gated OCR, "wait until the dialog appears" | S | Run in CI against the replay source |

**The design decision that matters is item 2.** When a consumer skips frames,
merging the skipped change lists is cheap but reports a tile that changed and
changed back. `grab_tiles()` already shares unchanged tile pages between
snapshots, so a consumer can hold its own page list, skip every page that is
the same object, and compare only the rest. That keeps the word "exact" true.
Prototype this first; if it is too slow, ship the merged list and document it.

### 2.11: model-ready tensors

| # | Work | Size | Done when |
| --- | --- | :-: | --- |
| 1 | **Letterbox** with scale and padding on the tensor | M | Same dispatch as today; matches a CPU reference within 1/255† |
| 2 | **`tensor.to_screen(boxes)`**, covering crop, letterbox, region, window and rotation | S | Round trip within 1 physical pixel† |
| 3 | **Per-channel mean and std** | S | Matches the usual ImageNet and CLIP preprocessing |
| 4 | **Rotated displays in `GpuConverter`**; crops are refused there today | M | 90, 180 and 270° match `grab()` |
| 5 | **Overlap with CUDA** through a shared fence, instead of `sync()` blocking the whole stream | L | 0 wrong frames in 10,000† with a consumer slower than capture |
| 6 | **Remove the "drop on the creating thread" rule** from the five public GPU classes | M | Build on one thread, release on another, nothing leaks |
| 7 | **`rapidshot-ort`**, a separate package for ONNX Runtime and DirectML | M | Rebuilt and published; see section 7 |

Item 7 serves Intel GPUs, which have no CUDA. It measured 1.47 ms against
3.6-3.8 ms for reading back and uploading again. It stays outside the core, as
roadmap § 8 requires.

### 2.12: capture once, on the GPU

| # | Work | Size | Done when |
| --- | --- | :-: | --- |
| 1 | **`SharedFrameBus`, inside one process.** A fixed ring of GPU frames; each consumer signals its own fence | L | One paused consumer adds at most 10%† to the others' p95 pixel age, and memory does not grow |
| 2 | **Encoder experiment.** Feed the NV12 texture to NVENC, and to Intel's oneVPL, without a CPU copy | M | Measured on hybrid, NVIDIA-only and Intel-only machines |
| 3 | **`rapidshot.Encoder`**, H.264 and HEVC, bitrate and keyframe control, packets out | L | Beats today's best path: 25.7 ms screen to packet, 80 fps, 5.0 ms CPU a frame |
| 4 | **GPU-only gate experiment.** Decide on the GPU, never read back | M | Ships only if it beats the CPU gate on both CPU use and detection latency |
| 5 | Example: detector, OCR and recorder from one capture | S | Runs on the three test machines |

**The encoder gate is real.** If direct NVENC does not beat the read-back path,
ship a documented PyAV recipe rather than an `Encoder` class. Writing MP4 files
stays with FFmpeg or PyAV either way, and the licence of any encoder header has
to be checked before it is included.

### 2.13: Windows edges and API freeze

| # | Work | Size | Done when |
| --- | --- | :-: | --- |
| 1 | **Window options:** client area only, cursor, border. The native code has cursor and border; `create()` does not expose them | M | Correct on scaled and mixed-DPI displays |
| 2 | **Cursor drawn into the image**, as an option on Desktop Duplication | M | All three cursor types match a reference |
| 3 | **Leased read-only view** of the captured frame, for consumers that read a few pixels | M | Within 20%† of `windows-capture`'s 500 µs |
| 4 | **Several monitors:** aligned frames with the time skew shown, and regions that cross displays | M | Skew is always reported, never hidden |
| 5 | **Live recovery table:** unplug, adapter change, fullscreen, lock, UAC, sleep, remote desktop | M | Every row run on real hardware for both backends |
| 6 | **Public record and replay** (`.rsrec`) | M | A bug recorded on one PC replays on another |
| 7 | **Deprecation warnings** for everything in section 5 | S | Each names its replacement |
| 8 | **Hosted docs and a migration guide** | M | Every 2.x call that changes has a before and after |

### 3.0: the contract

Remove what 2.13 deprecated, mark the exact-change and bus APIs stable, and pass
section 6. **No new features.** Leave time between 2.13 and 3.0 for users to hit
the warnings; the 2.6 freeze found real bugs that way.

---

## 5. What only 3.0 can break

| Today | In 3.0 |
| --- | --- |
| Two unrelated base errors, `RapidshotError` and `RapidShotError`, while released-buffer errors are plain `RuntimeError` | One exported base class, with separate errors for "try again", "source is gone" and "misuse" |
| `grab_frame()` returns `None` both for "nothing changed" and for "capture has permanently failed" | `None` means nothing new. A permanent failure raises |
| `device_idx`, `output_idx` and `source` all choose what to capture | `source=` only |
| `nvidia_gpu=True` | An output choice that does not name a vendor |
| `grab_with_changes()` and `grab_tiles()` keep separate histories, so mixing them costs a second baseline | One history per consumer |
| `GpuPreprocessor` and `GpuPreprocessor12`, which skip pixels when shrinking | `GpuConverter` only |
| Creating a camera changes DPI awareness for the whole host program | Explicit and documented |

The `dxcam_compat` layer and Python 3.9 both stay; nothing here needs them gone.

Pixel format, colour space, backend and source are already separate in the API,
so AMD, HDR output and other systems can arrive in 3.x without another break.

---

## 6. When 3.0 is ready

Freeze these limits before the runs that score them, as 2.9 did.

| Area | Requirement | Where it stands |
| --- | --- | --- |
| Exactness | 0 missed tiles in fuzzing, the soak, and every consumer | 0 in 187 audits, one-shot only |
| GPU frames | 0 wrong frames with a slow consumer | Without the handshake 28 of 60 were wrong; with it, 0 |
| Isolation | A paused consumer adds ≤10%† to the others' p95 | No bus yet |
| Endurance | 24 hours, 1,000 camera create/destroy cycles, no unexplained growth | 1 hour, with unexplained drift |
| Idle cost | Exact paths ≤5% above plain `grab()` | Passes on Intel and NVIDIA capture; the hybrid-mode run was inconclusive for the tile paths |
| Coordinates | Boxes map back within 1 pixel† | Not built |
| Encoding | Beats 25.7 ms, 80 fps, 5.0 ms CPU | Not built |
| Recovery | Every row of the live table passes | Partly run |
| Regressions | Nothing over 5%† slower than 2.9 | Harness exists |
| Rivals | Fresher pixels than DXcam, `windows-capture` and `wc-cuda` at equal correctness | Measured against the first two; `wc-cuda` not yet |

---

## 7. What to expect from 3.0

**For a user, in one example.** This is proposed API; none of it exists yet:

```python
camera = rapidshot.create(source=rapidshot.Monitor(0))

with camera.share() as bus:
    detector = bus.tensors(size=(640, 640), fit="letterbox",
                           dtype="float16", max_age_ms=12)
    chat     = bus.changes(region=(0, 800, 600, 1080), max_rate=5)
    video    = bus.encode("hevc", bitrate=8_000_000, max_rate=60)

    for tensor in detector:
        boxes = tensor.to_screen(model(tensor.to_torch()))
```

One capture feeds a detector at full speed, OCR that wakes only when the chat
changes, and a video stream. If OCR stalls, the detector does not notice.

| Who | 2.9 today | 3.0 |
| --- | --- | --- |
| Automation and AI agents | Poll, or sleep and hope | Wait for a real change in a region |
| Computer vision | A tensor, then hand-written letterbox and box maths | Tensor in, screen coordinates out |
| Remote support and streaming | Convert to NV12 and bring your own encoder | Encoded packets from the GPU |
| Several tools on one screen | One capture each | One capture shared |
| Anyone reporting a bug | "It happened on my screen" | A recording that replays it |

**What 3.0 will still not do**, and should say so:

- Capture games before Windows composes them, or show protected video.
- Prevent a frame from mixing two desktop updates. Windows delivers those.
- Claim AMD support until an AMD GPU has captured with it.
- Return HDR as HDR; it is converted to SDR.
- Share frames between processes. That is the first 3.x candidate.

---

## 8. Decisions and loose ends

Two are choices about scope, two are about work that may be lost.

**1. What does "3.0" mean?** Roadmap § 7.6 defines it as a native C boundary for
other platforms. With other systems parked, that boundary has no second platform
to serve and no known user asking to embed it. **Recommended:** make 3.0 the
release described here, and move the native boundary to the release that starts
Linux.

**2. Is the encoder required for 3.0?** **Recommended:** yes, because the remote
support work downstream depends on it, but only if it passes its gate in 2.12.
Dropping it shortens the road more than any other single cut.

**3. The ONNX Runtime bridge has to be rebuilt.** Its source was never committed.
It lived in a worktree under `Rapidshot-local-backup-2026-11-22`, and that folder
is gone from `Projects`. It was not found in the git history, the stashes, or the
places searched on `C:` and `D:`. If you have another copy of that folder, keep
it. Otherwise the project notes still record the approach and the measurements.

**4. The RTX benchmark fixes look unpushed.** `rtx-4060-2.9.0.md` says the
harness defects are fixed on `bench/rtx-harness`. The pushed branch stops at
`a7d9d88` (2026-11-27, 13:00) and contains none of the fixes checked for: the
cursor, the DPI awareness, `preload_dlls()` and `capture_cost_probe.py`. They
are probably only on the RTX laptop. **Push them from there before deleting the
branch or cleaning that machine**; 2.12's measurements need them.

---

## 9. If time runs short

Cut in this order: several monitors, drawn cursor, the GPU-only gate, the
encoder, the leased view. **Do not cut** the replay source, per-consumer change
history, the shared bus, letterboxing with `to_screen()`, or the API cleanup.
Those five are what make it a 3.0.
