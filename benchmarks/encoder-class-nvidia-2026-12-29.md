# `rapidshot.Encoder` on NVIDIA, 2026-12-29

The class of ROADMAP § 7.7 against the prototype it was built from, reading NV12 back,
and PyAV's CUDA input. Machine B with its MUX on discrete: the RTX 4060 Laptop drives
the 2560x1600 @ 165 Hz panel, driver 621.47. 8 cases x 8 rounds x 3 s, every round
shuffled (seed 1003903899); no run failed and none had a slowed test source. Made with

    python benchmarks/encode_latency.py --case PATH/OUTPUT/MODE/ENCODER ... --seconds 3 --repeats 8

`encoder/release` gives the frame back once it is converted.

## Against the limits, which were written before the class

Median of the paired differences, with 95% intervals. The reference is
`gpu-nv12/texture`, pipelined, into NVENC with the same codec.

| | limit | HEVC | H.264 |
| --- | --- | ---: | ---: |
| p50 against the reference | at least 5% lower, interval below 0 | **-38.2% [-38.3, -37.5]** | **-46.1% [-46.7, -45.5]** |
| p95 | at most 5% higher | **-44.1% [-45.4, -42.3]** | **-49.9% [-50.4, -49.3]** |
| frames a second | at most 5% fewer | **+15% [+14, +17]** | **+57% [+55, +59]** |
| CPU a frame | not higher | **-84% [-86, -80]** | **-87% [-88, -85]** |
| p50 against PyAV with CUDA memory | lower, interval below 0 | **-17.6% [-17.9, -16.8]** | **-30.5% [-30.7, -29.8]** |
| p50 against the prototype | within 5% | -0.5% [-1.1, +1.0] | -0.4% [-0.9, -0.2] |
| PSNR against the prototype | within 1 dB | 48.4 against 47.7 dB | 42.5 against 42.6 dB |
| Frames wrong or out of order | 0 | 0 of 3,925 timed | 0 of 3,930 timed |

- **Both codecs pass all of them.**
- Python costs 0.1 to 0.3 ms of CPU a frame more than the prototype (0.8 against 0.6
  ms), and no time from screen to packet that shows here.
- PSNR is from one run of each with `--verify`, whose times do not count.
- The class uses a variable bitrate with 20 Mbit/s as its limit, the others a constant
  20.

## The other limits

- One packet for each frame, the first and every requested one a keyframe that
  decodes on its own: `tests/test_encoder.py`, 76 tests, none skipped.
- 60 s of encoding (37,400 frames) and 450 open and close cycles of each codec:
  private memory and GPU memory level off, handles stay. They did not at first: NVIDIA's
  driver leaves two behind for each D3D11 device that had an encoder on it, so a closed
  encoder's device now goes to the next one (ROADMAP § 7.3a step 8).
- Several at once at 2560x1440: 470 frames a second from one encoder, 568 from two or
  three together. The 13th open one was refused, with a reason; closing one made room.
- 20 to 5 Mbit/s without a keyframe: HEVC 5.3, H.264 4.8 Mbit/s afterwards.
- A still picture takes 75 (H.264) and 136 bytes (HEVC) a frame, without padding.
- Refused with a reason: the software adapter, no NVENC library, below 145x49 (H.264)
  and 129x33 (HEVC), above 4096x4096 (H.264) and 8192x8192 (HEVC), as the GPU reports.

Not measured: another NVIDIA GPU or driver, HDR, 4K.

## All cases

| path | mode | encoder | fps | latency p50 ms | latency p95 ms | present->capture ms | capture->NV12 ms | encode p50 / p95 ms | CPU ms/frame | Mbps | PSNR median / min dB | frames replaced unencoded |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| encoder/release | reuse | `hevc_nvenc` | 163.4 (161.3-164.5) | 15.6 (15.5-15.8) | 17.1 (16.6-19.6) | 0.2 (0.1-0.2) | 0.0 | 3.2 (3.2-3.4) / 4.8 (3.6-6.8) | 0.8 (0.6-1.0) | 19.8 (19.5-19.9) | - / - | - |
| nvenc/texture | reuse | `hevc_nvenc` | 163.7 (162.2-164.6) | 15.6 (15.6-15.7) | 17.2 (16.9-17.5) | 0.1 (0.1-0.1) | 0.7 (0.7-0.8) | 2.7 (2.6-2.7) / 3.9 (3.7-4.0) | 0.6 (0.4-0.7) | 20.6 (20.4-20.6) | - / - | - |
| encoder/release | reuse | `h264_nvenc` | 163.5 (162.7-164.7) | 15.9 (15.8-16.1) | 17.3 (16.5-17.7) | 0.2 (0.2-0.2) | 0.0 | 3.5 (3.5-3.6) / 4.9 (4.0-5.0) | 0.8 (0.6-1.1) | 19.8 (19.7-19.9) | - / - | - |
| nvenc/texture | reuse | `h264_nvenc` | 164.3 (161.2-165.0) | 16.0 (15.9-16.0) | 17.4 (17.2-19.5) | 0.1 (0.1-0.1) | 0.8 (0.7-0.8) | 3.0 (2.9-3.0) / 4.1 (4.0-5.0) | 0.6 (0.4-0.8) | 19.9 (19.6-20.0) | - / - | - |
| gpu-cuda/buffer | pipelined | `hevc_nvenc` | 156.1 (155.2-157.1) | 18.9 (18.8-19.0) | 20.0 (19.8-21.3) | 0.1 (0.1-0.2) | 1.9 (1.9-2.1) | 4.7 (4.7-4.7) / 4.9 (4.9-5.0) | 1.3 (1.0-1.5) | 19.4 (19.3-19.6) | 47.8 (47.2-47.9) / 47.0 (45.8-47.3) | 0 (0-1) |
| gpu-cuda/buffer | pipelined | `h264_nvenc` | 137.0 (135.4-138.7) | 22.8 (22.7-22.9) | 26.8 (26.7-26.9) | 0.1 (0.1-0.2) | 1.9 (1.9-2.0) | 6.6 (6.6-6.6) / 8.4 (8.3-8.6) | 1.4 (1.2-1.6) | 16.7 (16.4-16.9) | 42.4 (42.3-42.7) / 39.1 (38.5-41.3) | 56 (55-60) |
| gpu-nv12/texture | pipelined | `hevc_nvenc` | 142.6 (135.0-145.2) | 25.1 (25.0-25.3) | 30.6 (30.2-30.7) | 0.1 (0.1-0.1) | 4.8 (4.7-4.8) | 6.1 (6.1-6.5) / 8.6 (7.7-9.1) | 4.8 (4.5-5.2) | 17.8 (16.9-18.2) | 47.9 (47.9-48.0) / 47.3 (46.9-47.6) | 51 (44-75) |
| gpu-nv12/texture | pipelined | `h264_nvenc` | 104.4 (102.1-106.7) | 29.6 (28.8-29.9) | 34.5 (34.3-34.6) | 0.1 (0.1-0.1) | 4.6 (4.5-4.6) | 9.2 (8.6-9.5) / 11.8 (11.3-12.0) | 6.3 (5.5-6.7) | 12.6 (12.4-12.9) | 41.7 (41.4-42.1) / 40.0 (38.5-40.6) | 166 (153-170) |

Verification: every timed frame's ID was read back from the decoded stream, in order, and 162 sampled frames (medians, summed over cases) were each the frame sent.
