# Encoding without a CPU copy, NVIDIA-only, 2026-12-29

ROADMAP § 7.7's encoder experiment, second configuration. Machine B with its MUX on
discrete: the RTX 4060 Laptop drives the 2560x1600 @ 165 Hz panel, driver 621.47, no
Intel GPU present. 9 cases x 8 rounds x 3 s, every round shuffled (seed 557848393);
no run failed and none had a slowed test source. Made with

    python benchmarks/encode_latency.py --case PATH/OUTPUT/MODE/ENCODER ... --seconds 3 --repeats 8

- `gpu-nv12/texture`, pipelined: NV12 read back, through PyAV. The **reference**.
- `gpu-cuda/buffer`: the NV12 reaches PyAV's NVENC as CUDA memory. The best that is
  possible without native code of ours.
- `nvenc`: a prototype without Python (`native/core/src/bin/nvenc_encode.rs`), NVENC
  reading a D3D11 texture where it is: our NV12 (`texture`), or the captured picture
  itself, which NVENC converts (`bgra`).

## Verdict, by the limits of the hybrid run

They are in `encode-in-place-hybrid-2026-12-29.md`. Median of the paired differences
against the reference with the same codec, with 95% intervals:

| | screen to packet p50 | p95 | frames a second | CPU a frame |
| --- | ---: | ---: | ---: | ---: |
| **NVENC on our NV12 texture, HEVC** | **-44.3% [-46.8, -42.6]** | **-53.4% [-61.3, -50.2]** | **+37% [+34, +56]** | **-89% [-92, -86]** |
| **NVENC on our NV12 texture, H.264** | **-47.7% [-48.5, -47.0]** | **-58.6% [-62.4, -52.7]** | **+73% [+68, +77]** | **-90% [-92, -89]** |
| PyAV, CUDA memory, HEVC, pipelined | -31.6% [-34.8, -27.9] | -30.8% [-43.5, -29.2] | +28% [+24, +48] | -77% [-80, -70] |
| PyAV, CUDA memory, H.264, pipelined | -24.9% [-26.2, -23.5] | -36.2% [-44.0, -26.8] | +38% [+36, +46] | -77% [-83, -73] |

**The NV12 texture passes every limit with both codecs, and beats PyAV's CUDA input**
by 17.7% [17.3, 22.9] in HEVC and 30.5% [29.8, 30.9] in H.264. It encodes every frame
of a 165 Hz display.

- **Python will cost some of that.** `grab_frame()` and the conversion took 1.8 to
  2.3 ms from Python, which waits for the GPU, against the prototype's 0.7, and 0.3
  to 0.8 ms of CPU. That suggests about 17 ms for a class, against 19.1 (HEVC) and
  23.0 (H.264) through PyAV, whose figures include Python. An estimate until built.
- **NVENC on the captured picture is no better**: 0.2 to 0.3 ms less, without
  cropping, resizing or tone mapping. Its colours were not checked, so it is not
  judged here.
- **PSNR**, from one separate run each: HEVC 48.2 dB (reference 47.9), H.264 42.7 dB
  (41.8). No frame was wrong or out of order: 0 of 3,939 and 0 of 3,942 timed.

Not measured: a machine with only an Intel GPU, AMD, HDR.

## The shared capture in the same mode

`python benchmarks/frame_bus.py --paused 3`: a reader that took a frame and stopped
changes the others' p95 pixel age by a ratio of 0.973 (95% 0.833 to 1.076). The limit
is 1.10.

## All cases

| path | mode | encoder | fps | latency p50 ms | latency p95 ms | present->capture ms | capture->NV12 ms | encode p50 / p95 ms | CPU ms/frame | Mbps | PSNR median / min dB | frames replaced unencoded |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nvenc/bgra | reuse | `hevc_nvenc` | 163.9 (161.3-164.7) | 15.5 (15.3-15.6) | 17.1 (16.8-18.4) | 0.1 (0.1-0.1) | 0.2 (0.2-0.2) | 2.9 (2.8-3.0) / 4.5 (4.2-4.7) | 0.6 (0.4-0.8) | 20.8 (20.5-20.9) | - / - | - |
| nvenc/texture | reuse | `hevc_nvenc` | 164.0 (163.2-164.4) | 15.7 (15.6-15.8) | 17.5 (17.3-17.9) | 0.1 (0.1-0.1) | 0.7 (0.7-0.8) | 2.7 (2.7-2.7) / 3.9 (3.6-4.0) | 0.7 (0.5-0.8) | 20.6 (20.5-20.6) | - / - | - |
| nvenc/bgra | reuse | `h264_nvenc` | 164.4 (155.8-164.8) | 15.7 (15.6-16.2) | 17.3 (16.8-20.1) | 0.1 (0.1-0.2) | 0.2 (0.2-0.3) | 3.2 (3.1-3.5) / 4.5 (3.8-5.7) | 0.7 (0.5-0.9) | 19.9 (18.9-20.0) | - / - | - |
| nvenc/texture | reuse | `h264_nvenc` | 164.2 (162.7-164.6) | 16.0 (16.0-16.1) | 17.7 (17.3-18.4) | 0.1 (0.1-0.1) | 0.7 (0.7-0.8) | 2.9 (2.9-3.0) / 4.1 (3.9-4.1) | 0.7 (0.6-0.9) | 19.9 (19.8-20.0) | - / - | - |
| gpu-cuda/buffer | pipelined | `hevc_nvenc` | 153.3 (142.1-155.6) | 19.1 (19.0-20.7) | 25.1 (24.8-26.7) | 0.2 (0.2-0.3) | 1.9 (1.8-2.0) | 4.8 (4.7-5.1) / 6.4 (6.0-7.2) | 1.6 (1.3-2.7) | 19.1 (17.8-19.4) | 47.8 (47.8-47.9) / 47.0 (46.7-47.2) | 4 (1-12) |
| gpu-cuda/buffer | reuse | `hevc_nvenc` | 138.2 (127.6-146.3) | 20.6 (19.7-21.0) | 24.5 (24.1-25.4) | 2.3 (1.8-2.6) | 1.4 (1.1-1.4) | 4.8 (4.7-4.8) / 5.9 (5.3-6.5) | 1.4 (0.9-1.9) | 17.3 (16.0-18.2) | 47.8 (47.7-47.9) / 47.1 (46.8-47.4) | - |
| gpu-cuda/buffer | pipelined | `h264_nvenc` | 131.8 (121.0-135.7) | 23.0 (22.7-23.3) | 27.0 (26.8-27.5) | 0.2 (0.2-0.3) | 1.8 (1.7-1.9) | 6.7 (6.6-7.0) / 8.4 (8.2-8.6) | 1.7 (1.2-2.3) | 16.0 (14.7-16.5) | 42.4 (42.3-42.6) / 39.3 (38.4-40.1) | 64 (60-82) |
| gpu-nv12/texture | pipelined | `hevc_nvenc` | 119.3 (99.4-124.3) | 28.2 (26.5-29.8) | 37.4 (34.4-45.4) | 0.3 (0.2-0.3) | 4.8 (4.8-6.3) | 6.8 (6.6-7.8) / 11.2 (10.5-13.4) | 6.2 (5.7-8.2) | 15.0 (12.5-15.5) | 47.9 (47.8-48.1) / 47.3 (46.9-47.5) | 59 (28-71) |
| gpu-nv12/texture | pipelined | `h264_nvenc` | 94.8 (80.8-98.8) | 30.6 (30.1-31.8) | 42.7 (36.5-49.4) | 0.2 (0.2-0.3) | 4.7 (4.6-4.9) | 9.7 (9.1-9.9) / 12.9 (12.1-14.9) | 7.6 (6.9-9.3) | 11.5 (9.8-11.9) | 41.4 (40.9-41.7) / 38.6 (37.8-40.1) | 134 (98-153) |
