# `rapidshot.Encoder` on Intel, hybrid laptop, 2026-12-29

The class of ROADMAP § 7.7 against the prototype it was built from and against
reading NV12 back. Machine B in hybrid mode: the Intel UHD drives the 2560x1600 @
165 Hz panel. 8 cases x 8 rounds x 3 s, every round shuffled (seed 603489515); made with

    python benchmarks/encode_latency.py --case PATH/OUTPUT/MODE/ENCODER ... --seconds 3 --repeats 8

`encoder/release` gives the frame back once it is converted, `encoder/held` keeps it
until the packet is there.

## Against the limits, which were written before the class

Median of the paired differences, with 95% intervals. The reference is
`gpu-nv12/texture`, pipelined, into NVENC with the same codec.

| | limit | HEVC | H.264 |
| --- | --- | ---: | ---: |
| p50 against the reference | at least 5% lower, interval below 0 | **-27.6% [-27.8, -25.3]** | **-17.4% [-19.0, -16.5]** |
| p95 | at most 5% higher | **-24.1% [-47.7, -4.9]** | **+15.3% [-4.1, +41.9]: missed** |
| frames a second | at most 5% fewer | **+90% [+66, +107]** | **+33% [+19, +42]** |
| CPU a frame | not higher | **-62% [-65, -35]** | **-43% [-51, -17]** |
| p50 against the prototype | within 5% | -4.3% [-5.5, -3.4] | -6.2% [-9.2, -3.6] |
| PSNR against the prototype | within 1 dB | 49.6 against 47.6 dB | 39.8 against 38.7 dB |
| Frames wrong or out of order | 0 | 0 of 3,143 timed | 0 of 2,312 timed |

- **HEVC passes all of them.**
- **H.264 misses the p95 limit.** Its prototype does no better (+12.1% [-13.4, +43.4]),
  so the class did not cause it. The interval is wide. It did not come back the next
  day: see "The H.264 miss, looked into".
- **Give the frame back early.** Held until the packet is there, HEVC does 64 frames
  a second instead of 134, and fails the frame rate limit as well. A frame that is
  held for longer than a refresh (6.06 ms here) costs the next one.
- PSNR is from 2 runs of each with `--verify`, whose times do not count.
- **29 of 64 runs had the test source below 90% of its rate**, most of them while the
  Intel GPU, which draws the source too, was encoding.

## The H.264 miss, looked into, 2026-12-30

**It did not repeat.** The same pair again, 5 blocks x 2 rounds x 3 s each way, with
and without an idle-priority loop that keeps two other cores awake:

| p95, screen to packet | H.264 | reference | paired |
| --- | ---: | ---: | ---: |
| as before | 34.3 ms | 39.0 ms | **-14.3% [-18.1, -9.4]** |
| two cores kept awake | 32.3 ms | 37.6 ms | **-15.1% [-17.0, -12.8]** |

- **The first day's machine held up the whole chain.** Over its 8 H.264 runs the test
  source reached 126 to 152 of its 165 frames a second, and the slower it ran, the
  higher the p95 (correlation -0.91). In the repeat it ran at 164.
- **It depends on how the benchmark runs.** Kept to 30 of the 32 logical CPUs, as all
  runs here are, the encode p95 was 21 to 30 ms in 6 runs and the source ran at 135 to
  149. Without that, in turn with them: 9 ms in all 6, and 165.
- **Not the GPU's clock**, which stays at its 1,650 MHz maximum while busy, and not the
  way the CPUs are set: a mask and CPU sets give the same.
- **Cores that sleep between frames are the likely reason, not a proven one.** Keeping
  two awake lowered the encode p95 in each of 3 rounds (17-22 to 15-17 ms).
- During the repeat another program was capturing the screen, with 15% of the Intel
  GPU, so its times do not compare with the first day's. Both sides of a pair had it.
  A repeat without it is open.

Raw: `benchmarks/encoder-h264-tail-hybrid-2026-12-30.json`.

## The other limits

- One packet for each frame, the first and every requested one a keyframe that
  decodes on its own: `tests/test_encoder.py`.
- 600 open and close cycles of each codec, and 60 s of encoding (26,000 frames):
  private memory levels off, GPU memory and handles stay.
- 20 to 5 Mbit/s without a keyframe: HEVC 4.9, H.264 5.5 Mbit/s afterwards.
- Refused with a reason: pictures on the NVIDIA GPU and the software adapter, no
  oneVPL library, below 32x32 (H.264) and 128x128 (HEVC), 16384x16384.

## Found on the way

- **Constant bitrate pads with zeros**: 16.7 KB a frame at 8 Mbit/s and 60 fps for a
  blinking block, against 0.1 to 0.2 KB with variable bitrate and the same maximum.
- **oneVPL accepts HEVC at 2x2, and never finishes the frame.** Intel's driver says
  its minimum is 128x128. After such a hang, closing the session waits forever, so
  the class leaves it behind; the next encoder in the same process works.

Not measured: NVIDIA-only mode, a machine with only an Intel GPU, AMD, HDR.

## All cases

| path | mode | encoder | fps | latency p50 ms | latency p95 ms | present->capture ms | capture->NV12 ms | encode p50 / p95 ms | CPU ms/frame | Mbps | PSNR median / min dB | frames replaced unencoded |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| encoder/release | reuse | `hevc_qsv` | 133.7 (103.3-147.8) | 19.1 (19.0-19.3) | 34.7 (24.8-48.2) | 1.1 (1.0-1.4) | 0.0 | 5.9 (5.9-5.9) / 11.9 (7.5-32.2) | 2.5 (2.0-4.0) | 15.7 (12.1-17.4) | - / - | - |
| encoder/held | reuse | `hevc_qsv` | 63.8 (58.6-68.6) | 19.5 (19.4-24.8) | 50.0 (47.2-55.2) | 0.3 (0.3-5.9) | 0.0 | 6.9 (6.8-7.1) / 32.6 (28.8-35.7) | 5.4 (4.0-6.9) | 7.4 (6.8-8.0) | - / - | - |
| vpl/--low-power | reuse | `hevc_qsv` | 126.2 (117.2-138.8) | 19.9 (19.8-20.3) | 37.5 (26.6-44.3) | 1.8 (1.7-1.9) | 2.4 (2.4-2.5) | 3.4 (3.4-3.5) / 6.2 (5.6-8.4) | 2.7 (1.9-3.2) | 15.0 (13.9-16.5) | - / - | - |
| encoder/release | reuse | `h264_qsv` | 96.2 (82.5-105.9) | 22.0 (21.8-22.4) | 47.8 (40.2-53.6) | 3.0 (2.8-3.1) | 0.0 | 7.9 (7.7-8.0) / 25.9 (16.0-37.3) | 3.9 (2.9-6.0) | 14.2 (12.4-15.5) | - / - | - |
| vpl/--low-power | reuse | `h264_qsv` | 91.2 (84.4-102.1) | 23.4 (22.4-24.8) | 48.4 (27.6-51.5) | 2.9 (2.8-3.0) | 2.7 (2.5-3.4) | 5.0 (4.9-5.4) / 13.5 (7.1-25.9) | 3.3 (1.9-4.4) | 13.3 (12.1-14.9) | - / - | - |
| gpu-cuda/frame | pipelined | `hevc_nvenc` | 94.7 (82.0-112.4) | 24.6 (23.8-26.2) | 35.8 (30.0-50.3) | 3.1 (2.7-3.3) | 8.0 (6.7-9.2) | 2.2 (2.1-2.8) / 4.8 (2.6-6.9) | 5.8 (4.0-6.7) | 11.9 (10.4-14.2) | 47.8 (47.8-47.9) / 47.0 (46.7-47.2) | 0 |
| gpu-nv12/texture | pipelined | `hevc_nvenc` | 70.1 (63.7-78.9) | 26.3 (25.5-26.6) | 50.6 (31.9-52.9) | 0.2 (0.2-0.3) | 9.8 (9.7-9.9) | 3.3 (3.3-3.4) / 7.6 (3.7-15.5) | 6.3 (5.2-8.4) | 9.0 (8.2-9.9) | 48.0 (47.8-48.2) / 47.3 (47.0-47.5) | 0 |
| gpu-nv12/texture | pipelined | `h264_nvenc` | 72.6 (57.2-80.2) | 26.5 (26.3-27.4) | 40.2 (31.9-62.9) | 0.2 (0.2-0.3) | 9.9 (9.8-10.4) | 4.1 (4.1-4.2) / 5.8 (4.6-29.5) | 6.5 (5.5-10.6) | 8.9 (7.1-10.3) | 39.0 (37.5-40.7) / 36.5 (35.5-37.9) | 0 |
