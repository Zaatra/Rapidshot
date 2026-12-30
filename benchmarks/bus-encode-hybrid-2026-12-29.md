# `bus.encode()` on Intel, hybrid laptop, 2026-12-29

The same comparison as `benchmarks/bus-encode-nvidia-2026-12-29.md`, with the Intel UHD
driving the 2560x1600 @ 165 Hz panel, capturing, converting and encoding. 6 cases x 8
rounds x 3 s, every round shuffled; none failed. Made with

    python benchmarks/encode_latency.py --case encoder/OUTPUT/reuse/ENCODER ... --seconds 3 --repeats 8

| | screen to packet p50 | p95 | frames a second | CPU a frame |
| --- | ---: | ---: | ---: | ---: |
| HEVC, `release` | 19.1 ms | 40.3 ms | 121.7 | 2.9 ms |
| HEVC, `bus` | 20.0 ms | 44.2 ms | 130.1 | 3.4 ms |
| HEVC, `bus+detector` | 20.3 ms | 40.4 ms | 127.8 | 4.4 ms |
| H.264, `release` | 22.0 ms | 51.5 ms | 86.7 | 4.7 ms |
| H.264, `bus` | 24.5 ms | 40.1 ms | 99.1 | 4.3 ms |
| H.264, `bus+detector` | 24.8 ms | 54.0 ms | 87.9 | 7.4 ms |

- **Sharing costs 1 to 3 ms.** Paired, p50 against `release`: HEVC +4.7% [+4.1, +5.1],
  with a detector +6.4% [+5.9, +7.4]; H.264 +11.3% [+10.0, +12.9] and +12.6%
  [+11.6, +13.9]. On NVIDIA it was at most 0.3 ms.
- **It takes no frame rate**: HEVC +3% [-1, +18] and +4% [-6, +21], H.264 +12% [+7, +21]
  and +0% [-4, +2]. The detector's reader took 114 to 146 tensors a second beside it.
- **No frame was wrong or out of order**: 10,663 from the bus, each identified in the
  decoded video.
- **33 of 48 runs had the test source below 90% of its rate**, since the same small GPU
  draws it. p95 is unsteady for that reason; read little into it.
