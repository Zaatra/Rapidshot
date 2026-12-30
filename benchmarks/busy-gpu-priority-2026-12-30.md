# A game on the same GPU, and whether priority helps, 2026-12-30

Machine B in hybrid mode, native 0.9.0 from `07b07e2`. The load draws 60 heavy
full-screen passes a frame off screen, two frames in flight, at normal priority.
**Priority helps nowhere by the limits, so nothing of it was kept.**

## What a game costs

At normal priority, medians of 5 runs of 2 s. On Intel, 2560x1600 @ 165 Hz, the capture,
the test picture and the game share the UHD; the time is from the screen to the packet.

| Intel UHD | no game | game at 30 fps | game without a limit |
| --- | ---: | ---: | ---: |
| `Encoder`, HEVC: p50 / p95 | 21.7 / 31.4 ms | 31.3 / 43.3 ms | 41.9 / 56.6 ms |
| frames a second | 110 | 65 | 40 |
| `Encoder`, H.264: p50 / p95 | 25.1 / 35.0 ms | 33.3 / 45.7 ms | 44.7 / 61.7 ms |
| frames a second | 90 | 58 | 37 |
| `bus.encode()`, HEVC: p50 / p95 | 25.8 / 37.3 ms | 39.2 / 55.6 ms | 51.1 / 74.0 ms |
| frames a second | 95 | 46 | 31 |

On the RTX 4060 only the encode call is timed, with 2560x1600 pictures made there 120
times a second, since the Intel GPU shows the screen. Medians of 6 runs of 1.5 s:

| RTX 4060 | no game | game at 60 fps | game without a limit |
| --- | ---: | ---: | ---: |
| HEVC: p50 / p95 | 2.9 / 3.3 ms | 4.6 / 4.9 ms | 4.8 / 5.0 ms |
| H.264: p50 / p95 | 3.4 / 3.8 ms | 5.0 / 5.4 ms | 5.2 / 5.5 ms |

No frame was wrong or out of order in 568 runs.

## Priority

Limits, written first: p95 at least 15% lower under a load, with the interval below 0; p50
nowhere over 5% higher; the game at most 5% slower; frames a second at most 5% fewer; CPU a
frame at most 10% higher. A fourth load, `crowded CPU`, was added after trial rounds: the
capped game, and 12 busy workers on the 8 logical CPUs our process was kept to.

- **GPU priority** (`SetGPUThreadPriority(7)` on both D3D11 devices, a high-priority D3D12
  queue): no effect on the RTX. On Intel its best was `bus.encode()` beside the unlimited
  game, p50 -11% [-20, -5] but p95 -12% [-16, +2]. Missed.
- **Thread priority** (MMCSS "Games", critical), Intel: no gain, and with a crowded CPU some
  runs lost over 80% of their frames.
- **`THREAD_PRIORITY_HIGHEST` without MMCSS**, Intel, added afterwards: p95 0% [-4, +7] with a
  crowded CPU.
- **Thread priority on the RTX looked good and bad, and both came from the test.** With a
  crowded CPU p95 fell 51% [-78, -4]; with a free one the frame rate fell 21 to 31%. The
  calling thread spun until the next picture was due. With one that waits for a signal, as
  a program should, p95 is 0% [-5, +1] and frames a second -1% [-3, +5] with a crowded CPU,
  and nothing changes under the other loads.

**What helps instead: do not spin.** With a crowded CPU, the waiting caller had a p95 of
5.1 ms at normal priority; the spinning one had 11.2. The two were timed in separate runs,
and the first counts from the signal, so it includes waking up.

The threads that encode belong to the program, not to RapidShot. One that wants another
priority can set it itself.

## Not measured

A real game, one in exclusive full screen, NVIDIA-only mode, AMD, a PC with only an
Intel GPU. Another program was capturing the screen during all of it, with about 15% of
the Intel GPU.

Raw: `benchmarks/busy-gpu-priority-2026-12-30.json`.
