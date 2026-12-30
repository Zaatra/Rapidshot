# Encoding without a CPU copy, hybrid laptop, 2026-12-29

ROADMAP § 7.7's encoder experiment. Machine B in hybrid mode: the Intel UHD
drives the 2560x1600 @ 165 Hz panel, the RTX 4060 has no display. 11 cases x 8
rounds x 3 s, every round shuffled; made with

    python benchmarks/encode_latency.py --case PATH/OUTPUT/MODE/ENCODER ... --seconds 3 --repeats 8

- `gpu-nv12/texture`: NV12 read back to system memory, through PyAV. `pipelined`
  into HEVC NVENC is the **reference**, the best path before today.
- `gpu-cuda/frame`: the captured picture crosses to the RTX, is converted there,
  and PyAV hands NVENC the CUDA memory. No code of ours beyond the crossing.
- `vpl`: the NV12 texture stays on the Intel GPU and oneVPL encodes it there
  (`native/core/src/bin/vpl_encode.rs`). `--low-power` is Quick Sync's
  fixed-function engine; `texture` is the driver's own choice, the
  shader-assisted one.

## Limits, set before measuring

A direct path passes on one machine configuration if its screen-to-packet p50 is
at least 5% lower than the reference, with the 95% interval of the paired
difference below zero; p95 and frames a second are not worse by more than 5%; CPU
a frame is not higher; every frame decodes to the one that was sent, in order; and
PSNR is within 1 dB. `rapidshot.Encoder` is worth building if a path that needs
our own native code passes **and** beats what PyAV does without a CPU copy.

## Verdict

Median of the paired differences against the reference, with 95% intervals:

| | screen to packet p50 | p95 | frames a second | CPU a frame |
| --- | ---: | ---: | ---: | ---: |
| **oneVPL in place, HEVC, low power** | **-23.0% [-23.5, -22.2]** | -9.9% [-29.9, +1.5] | **+73% [+64, +81]** | -59% [-63, -44] |
| PyAV, CUDA memory, HEVC | -5.9% [-6.5, -5.1] | -4.6% [-10.3, +13.6] | +29% [+24, +41] | -10% [-13, +3] |
| oneVPL in place, H.264, low power, against H.264 NVENC | -11.3% [-14.3, -8.7] | -5.8% [-9.6, +51.7] | +37% [+12, +39] | -44% [-54, -9] |

**On hybrid, both direct HEVC paths pass, and oneVPL in place beats PyAV's CUDA
input by 18.0% [16.9, 19.1] in latency and 33% in frame rate.** The p95 of all
paths is noisy: their medians pass, their intervals reach above zero.

- **It is the missing copy, not the engine.** FFmpeg on the same low-power engine
  through system memory: 32.0 ms and 50 fps, against 20.0 ms and 133 fps.
- **But the engine matters as well.** The driver's own choice encodes HEVC in
  9.6 ms instead of 3.4 and only equals the reference. An encoder must ask for low
  power and check what it got.
- **One frame at a time is best.** Converting the next frame while the last is
  encoded gave 27.2 ms against 20.5 (single runs): the picture ages while it waits.
  An async depth of two makes this driver hold one frame back.
- **PSNR**, from separate runs that read the encoder's input back: HEVC 47.8 dB
  (reference 48.1), H.264 39.4 dB (its reference 38.9). 0 of 66 sampled frames wrong.
- **The prototype has no Python in it, the reference does.** `grab_frame()` and the
  same conversion from Python took 2.45 ms a frame against the prototype's 2.3-2.5,
  and 1.2-1.4 ms of CPU, so a Python class would keep most of the CPU gain and
  nearly all of the latency.
- **14 of 88 runs** had the test source below 90% of its rate, 6 of them H.264 on
  the Intel GPU, which the source shares. Without them HEVC in place is -22.8%
  [-23.1, -22.2]; H.264 has only 2 clean pairs left, so its row is weaker.

Not measured: NVIDIA-only mode, a machine with only an Intel GPU, AMD, HDR.

## All cases

Each case ran 8 times for 3 s, in rounds of every case once, each round shuffled (seed 28128180). Medians, with the min-max range in brackets where runs differed. Latency is from the test source's Present() to the packet in hand, for frames identified by decoding the stream. 20 Mbps CBR, no B-frames.

| path | mode | encoder | fps | latency p50 ms | latency p95 ms | present->capture ms | capture->NV12 ms | encode p50 / p95 ms | CPU ms/frame | Mbps | PSNR median / min dB | frames replaced unencoded |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vpl/--low-power | reuse | `hevc_qsv` | 133.3 (117.8-140.2) | 20.0 (19.9-20.2) | 31.5 (25.9-43.3) | 1.8 (1.7-2.0) | 2.4 (2.4-2.5) | 3.4 (3.4-3.4) / 5.6 (5.4-7.1) | 2.5 (2.2-3.2) | 15.8 (14.0-16.7) | - / - | - |
| vpl/--low-power | reuse | `h264_qsv` | 91.8 (82.9-99.3) | 23.6 (22.7-24.4) | 46.6 (40.0-52.3) | 2.9 (2.8-3.0) | 2.7 (2.6-2.8) | 5.0 (5.0-5.2) / 16.3 (7.6-30.5) | 4.1 (2.9-5.2) | 13.5 (12.0-14.5) | - / - | - |
| gpu-cuda/frame | pipelined | `hevc_nvenc` | 98.0 (87.8-109.1) | 24.4 (23.9-26.0) | 36.4 (29.9-48.8) | 2.8 (0.4-3.5) | 7.9 (6.7-8.8) | 2.2 (2.1-2.8) / 5.1 (2.5-11.9) | 5.4 (5.0-8.0) | 12.3 (11.2-13.7) | 47.9 (47.6-48.0) / 47.1 (47.0-47.3) | 0 |
| gpu-cuda/frame | reuse | `hevc_nvenc` | 63.1 (46.1-72.3) | 25.3 (25.1-36.4) | 46.3 (37.6-52.6) | 1.3 (1.0-3.2) | 8.7 (8.5-14.1) | 3.5 (3.4-3.8) / 5.5 (4.4-6.2) | 8.1 (6.4-11.7) | 8.0 (6.5-9.2) | 48.0 (46.5-48.2) / 46.6 (46.2-47.1) | - |
| gpu-nv12/texture | pipelined | `hevc_nvenc` | 77.4 (68.9-79.1) | 25.9 (25.7-26.3) | 35.8 (32.1-50.8) | 0.2 (0.2-0.3) | 9.9 (9.8-10.0) | 3.3 (3.3-3.4) / 4.2 (3.8-13.2) | 5.9 (5.1-7.8) | 9.8 (8.7-10.0) | 48.1 (47.9-48.4) / 47.5 (47.2-47.7) | 0 |
| gpu-cuda/frame | pipelined | `h264_nvenc` | 87.0 (76.9-91.8) | 26.2 (25.1-27.9) | 52.6 (39.3-61.8) | 2.6 (1.6-3.2) | 9.1 (8.1-9.5) | 3.1 (2.7-4.1) / 9.1 (5.7-20.9) | 6.9 (5.7-8.1) | 10.5 (9.2-11.1) | 41.2 (40.9-41.8) / 38.2 (37.3-38.8) | 0 |
| vpl/texture | reuse | `hevc_qsv` | 66.3 (61.7-74.3) | 26.5 (26.1-28.7) | 44.2 (32.5-49.8) | 2.1 (1.9-2.2) | 2.5 (2.4-2.7) | 9.6 (9.3-9.8) / 15.0 (11.9-26.2) | 3.7 (2.6-5.3) | 7.9 (7.4-8.9) | - / - | - |
| gpu-nv12/texture | pipelined | `h264_nvenc` | 70.6 (66.8-79.0) | 26.6 (26.4-27.0) | 48.4 (33.4-53.5) | 0.2 (0.2-0.3) | 9.9 (9.8-10.0) | 4.1 (4.1-4.2) / 6.8 (4.6-13.3) | 7.1 (5.3-8.2) | 8.8 (8.2-9.8) | 38.9 (37.9-40.9) / 36.6 (36.3-37.5) | 0 |
| gpu-nv12/texture | reuse | `hevc_qsv:low-power` | 49.5 (47.1-53.6) | 32.0 (31.8-32.3) | 52.0 (37.4-58.6) | 2.2 (2.0-2.4) | 9.9 (9.7-10.0) | 7.4 (7.2-8.2) / 9.7 (9.2-13.7) | 8.0 (5.8-9.0) | 6.0 (5.7-6.5) | 47.4 (46.9-48.0) / 43.5 (42.9-43.8) | - |
| gpu-nv12/texture | reuse | `h264_qsv:low-power` | 39.5 (36.3-42.4) | 36.9 (36.7-37.4) | 60.2 (42.5-66.8) | 2.6 (2.3-3.2) | 10.1 (10.0-10.4) | 11.6 (11.4-11.9) / 13.7 (13.3-16.8) | 8.5 (6.3-9.9) | 6.4 (6.0-6.8) | 31.1 (30.9-31.4) / 30.1 (30.0-30.7) | - |
| gpu-nv12/texture | reuse | `hevc_qsv` | 39.1 (36.9-42.0) | 37.0 (36.7-37.5) | 60.1 (48.0-67.7) | 2.6 (2.3-4.3) | 9.9 (9.7-10.2) | 11.5 (11.3-11.6) / 14.4 (13.5-18.1) | 9.3 (5.8-10.1) | 4.5 (4.2-4.9) | 43.4 (43.2-43.6) / 42.4 (41.1-43.1) | - |

Verification: every timed frame's ID was read back from the decoded stream, in order, and 158 sampled frames (medians, summed over cases) were each the frame sent.

**Not trustworthy: the test source fell below 90% of its rate in:**
- run 3 (gpu-cuda reuse hevc_nvenc): source 141.7 fps of 165
- run 13 (gpu-nv12 reuse hevc_qsv): source 143.6 fps of 165
- run 16 (vpl reuse h264_qsv): source 138.9 fps of 165
- run 36 (gpu-nv12 reuse hevc_qsv:low-power): source 147.2 fps of 165
- run 37 (vpl reuse h264_qsv): source 145.3 fps of 165
- run 42 (gpu-nv12 pipelined h264_nvenc): source 147.7 fps of 165
- run 45 (gpu-cuda reuse hevc_nvenc): source 136.8 fps of 165
- run 46 (vpl reuse h264_qsv): source 138.1 fps of 165
- run 47 (gpu-nv12 reuse h264_qsv:low-power): source 143.7 fps of 165
- run 50 (vpl reuse hevc_qsv): source 143.3 fps of 165
- run 54 (vpl reuse hevc_qsv): source 144.6 fps of 165
- run 60 (vpl reuse h264_qsv): source 144.3 fps of 165
- run 74 (vpl reuse h264_qsv): source 147.6 fps of 165
- run 88 (vpl reuse h264_qsv): source 135.8 fps of 165
