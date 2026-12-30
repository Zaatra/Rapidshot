# `bus.encode()` on NVIDIA, 2026-12-29

What does encoding from a shared capture cost against an `Encoder` that has the capture
to itself? RTX 4060 laptop, 2560x1600 @ 165 Hz, MUX on discrete, driver 621.47. 6 cases x
8 rounds x 3 s, every round shuffled (seed 884846353); none failed, none had a slowed test
source. Made with

    python benchmarks/encode_latency.py --case encoder/OUTPUT/reuse/ENCODER ... --seconds 3 --repeats 8

`release` is `Encoder` alone, `bus` is `bus.encode()`, and `bus+detector` has a second
reader beside it, which takes 640x640 tensors as fast as they come: 162 to 165 a second.

| | screen to packet p50 | p95 | frames a second | CPU a frame |
| --- | ---: | ---: | ---: | ---: |
| HEVC, `release` | 15.6 ms | 17.4 ms | 163.1 | 0.8 ms |
| HEVC, `bus` | 15.7 ms | 17.5 ms | 163.6 | 0.9 ms |
| HEVC, `bus+detector` | 15.7 ms | 17.5 ms | 163.8 | 1.0 ms |
| H.264, `release` | 15.8 ms | 17.3 ms | 163.6 | 0.7 ms |
| H.264, `bus` | 16.0 ms | 17.8 ms | 162.5 | 0.8 ms |
| H.264, `bus+detector` | 16.1 ms | 17.7 ms | 162.6 | 1.2 ms |

- **Sharing costs next to nothing.** Paired, p50 against `release`: HEVC +0.0%
  [-0.5, +1.2], with a detector +1.0% [-0.4, +1.2]; H.264 +1.1% [+0.5, +1.6] and +1.3%
  [+0.6, +1.8].
- **No frame was wrong or out of order**: 15,671 from the bus, each identified in the
  decoded video.

Not measured: Intel, other GPUs, and a detector that runs a model on the same GPU.
