# `rapidshot.Encoder` on an Intel-only PC, 2026-12-30

Machine A: Core Ultra 5 235, its Intel graphics alone, driver
32.0.101.9261, 1920x1080 @ 100 Hz. The limits are those of
`benchmarks/encoder-class-hybrid-2026-12-29.md`. The reference is the faster of the two
ways to read NV12 back into Quick Sync through PyAV here (one trial round); there is no
NVENC. 6 cases x 8 rounds x 3 s, every round shuffled (seed 666722591); no run failed and
the test source kept its rate in all of them.

    python benchmarks/encode_latency.py --case PATH/OUTPUT/MODE/ENCODER ... --seconds 3 --repeats 8

## HEVC: not on this PC

The driver refuses HEVC at every size and rate tried, and `Encoder` raises
`EncoderUnavailable`. FFmpeg's `hevc_qsv` and `hevc_mf` fail here as well, while its
`h264_qsv` and `av1_qsv` work, so it is not RapidShot's doing. **HEVC on an Intel-only PC
is therefore still open.**

## H.264: passed

Median of the paired differences, with 95% intervals.

| | limit | `Encoder` against the reference |
| --- | --- | ---: |
| p50, screen to packet | at least 5% lower, interval below 0 | **-22.2% [-31.6, -7.4]** |
| p95 | at most 5% higher | **-21.5% [-32.2, -10.3]** |
| frames a second | at most 5% fewer | **+4.3% [+3.7, +4.5]** |
| CPU a frame | not higher | **-75.3% [-78.9, -71.3]** |
| PSNR against the prototype | within 1 dB | 54.0 against 53.3 dB |
| Frames wrong or out of order | 0 | 0 of 2,355 timed |

- **Against x264 it saves CPU, not surely time**: CPU -88.7% [-92.4, -85.2], p50 -6.9%
  [-20.8, +0.7].
- **p50 against the prototype is not settled**: -5.5% [-22.8, +35.4].
- **Sharing costs nothing measurable in latency**: `bus` -11.4% [-41.3, +7.9] and
  `bus+detector` -7.2% [-13.2, +3.7] against `release`. CPU +23% and +56%, to 1.3 and
  1.6 ms a frame.
- **The latencies of single runs spread from 11 to 28 ms** in every case: source and
  display both run at 100 Hz, and where one falls in the other's cycle differs by run.
  That is why the intervals are wide.
- **45 frames of one `release` run had no readable number**, and are not among the 2,355.
  It did not come back in 20 more runs (6,000 frames). A small window put over the number
  for 0.45 s gives the same trace, 43 or 44 frames and then readable again, and with no
  keyframe to follow a damaged stream would not have recovered. So something was
  probably in front of it; what, is not known.
- **H.264 needs at least 64x64 here**, against 32x32 on the laptop's Intel UHD. Smaller
  ones are refused, not hung.

## Shared capture, one paused reader

`benchmarks/frame_bus.py --paused 3`: p95 of the pixel age 3.99 ms with it and 3.97
without, ratio 1.004 (95% 0.982 to 1.030), limit 1.10. That is with `--blocks 144`; the
usual 48 gave 1.031 (0.963 to 1.121), too wide to say.

## The rest of 2.12

- All tests pass with both duplicators, after two tests were corrected: one assumed the
  laptop's smallest H.264 size, the other failed on a slow GitHub machine.
- `examples/detect_read_record.py` ran for 10 s with YOLO11n: 47 detections, 3 changes of
  the text area, 70 frames of video, which decode. Tesseract is not installed here, so
  no text was read.

Not measured: the change gate's benchmark, which needs CUDA (its tests pass), and HDR.

## All cases

| path | mode | encoder | fps | latency p50 ms | latency p95 ms | present->capture ms | capture->NV12 ms | encode p50 / p95 ms | CPU ms/frame | Mbps | PSNR median / min dB | frames replaced unencoded |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| encoder/bus+detector | reuse | `h264_qsv` | 100.3 (99.4-100.4) | 17.3 (13.6-27.9) | 19.3 (14.7-29.5) | 0.0 | 0.0 | 6.9 (6.5-7.0) / 8.1 (7.2-9.0) | 1.6 (1.3-2.1) | 18.3 (18.1-18.3) | - / - | - |
| encoder/bus | reuse | `h264_qsv` | 100.2 (99.5-100.3) | 18.3 (11.4-27.2) | 19.8 (12.6-29.0) | 0.0 | 0.0 | 6.5 (6.2-6.9) / 7.7 (7.3-8.8) | 1.3 (1.1-1.6) | 18.3 (18.2-18.3) | - / - | - |
| encoder/release | reuse | `h264_qsv` | 99.9 (99.4-100.1) | 19.4 (15.4-27.0) | 20.8 (17.3-28.8) | 0.2 (0.2-0.3) | 0.0 | 6.0 (5.8-6.4) / 7.2 (6.8-7.7) | 1.1 (0.6-1.4) | 18.2 (16.6-18.3) | - / - | - |
| gpu-nv12/texture | pipelined | `libx264` | 95.8 (94.3-96.7) | 23.9 (19.3-28.0) | 25.8 (20.5-29.5) | 0.3 (0.2-0.3) | 5.1 (4.4-5.2) | 1.4 (1.4-1.9) / 1.8 (1.6-2.2) | 10.1 (7.9-11.6) | 20.0 (19.8-20.2) | 47.3 (47.2-47.6) / 46.5 (45.9-46.7) | 0 |
| vpl/--low-power | reuse | `h264_qsv` | 100.2 (100.0-100.6) | 24.5 (10.9-28.1) | 25.8 (16.4-32.1) | 0.1 (0.1-0.1) | 1.9 (1.8-1.9) | 4.3 (4.2-4.6) / 5.4 (5.2-5.8) | 1.1 (1.0-1.4) | 19.1 (19.0-19.1) | - / - | - |
| gpu-nv12/texture | pipelined | `h264_qsv` | 95.6 (95.6-96.3) | 26.0 (17.5-31.7) | 28.2 (18.9-34.0) | 0.3 (0.2-0.3) | 4.9 (4.5-5.1) | 5.5 (5.3-6.1) / 6.6 (6.3-7.7) | 4.4 (4.2-4.8) | 18.4 (18.4-18.5) | 53.9 (52.4-54.2) / 44.8 (40.1-52.3) | 1 (0-1) |
