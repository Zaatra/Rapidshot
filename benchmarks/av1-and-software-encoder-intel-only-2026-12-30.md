# AV1, and Microsoft's software H.264 encoder, on an Intel-only PC

2026-12-30. Core Ultra 5 235, Intel graphics only, driver 32.0.101.9261, 1920x1080.
Both are planned for 2.13 (checklist R10 and R5). Measured before the encoder interface is
settled, because what they need decides what it must allow.

## Limits, written before measuring

**AV1 through oneVPL, against H.264 through `rapidshot.Encoder`.** Worth having if:

- PSNR on full-screen motion is at least 1 dB higher at 2 or 5 Mbit/s, and nowhere more
  than 0.5 dB lower (2, 5, 20 Mbit/s);
- it sends at most 10% over the bitrate asked for, or no more than H.264 does;
- p50 and p95 screen to packet at most 15% higher, frames a second at most 5% fewer, CPU at
  most 2 ms a frame;
- a nearly still picture costs at most twice H.264's bytes;
- 0 frames wrong, unreadable or out of order.

**Microsoft's software encoder, as the last resort.** Good enough if:

- it keeps up with 60 frames a second at 1920x1080, encoding in at most 8 ms at p95;
- some setting keeps it within 25% of the bitrate asked for, at 2, 5 and 20 Mbit/s;
- a nearly still picture costs at most 1,000 bytes a frame;
- 0 frames wrong, unreadable or out of order.

CPU and quality are reported against x264, without a limit: nothing else is left where it
is used.

## Speed

1920x1080 at 100 Hz, full-screen motion, 20 Mbit/s asked for, 8 shuffled rounds of 2 s, seed
20261231. Medians, with the range over runs:

| | fps | p50 ms | p95 ms | to NV12 ms | encode p50 / p95 ms | CPU ms a frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H.264, `rapidshot.Encoder` | 100.0 | 16.7 (11.5-26.9) | 17.7 | in the next | 5.9 / 6.8 | 0.9 |
| AV1, usage 7 (fastest) | 100.3 | 17.9 (9.8-25.6) | 19.2 | 1.9 | 3.5 / 4.5 | 1.4 |
| **AV1, usage 4** | 100.1 | 16.1 (10.5-28.8) | 17.3 | 1.9 | 5.5 / 6.6 | 1.3 |
| **Microsoft's, tuned** | 100.0 | 18.1 (10.3-28.1) | 18.8 | 4.3, to memory | 1.9 / 2.2 | 12.2 |
| x264 | 94.4 | 16.9 (10.9-27.8) | 18.5 | 5.1, to memory | 1.5 / 1.7 | 10.2 |

Paired against H.264, with 95% intervals: AV1 usage 4 p50 +0.9% [-5.1, +11.6], p95 +2.4%
[-4.7, +11.6]; usage 7 p50 +2.2% [-11.1, +12.1], p95 +2.2% [-9.2, +13.4]; Microsoft's p50
+3.4% [-4.8, +15.5], p95 +0.7% [-9.5, +12.7].

## Quality

Median PSNR in dB, and Mbit/s really sent. 100 Hz, 2 rounds of 1.2 s each, so the first
picture weighs heavily in what was sent. "Text" is a page of small print moving 3 rows a
frame (`--picture scroll`).

| asked for | H.264 | AV1, usage 7 | AV1, usage 4 | Microsoft's, tuned | x264 |
| --- | ---: | ---: | ---: | ---: | ---: |
| motion, 2 | 28.6, 5.3 | 40.2, 2.1 | **43.8, 2.1** | 31.4, 12.5 | 13.9, 2.0 |
| motion, 5 | 32.4, 5.3 | 49.1, 5.1 | **49.5, 5.0** | 31.4, 12.6 | 26.9, 6.1 |
| motion, 20 | 53.8, 17.1 | 55.2, 13.1 | **56.0, 13.0** | 43.6, 19.2 | 47.6, 19.7 |
| text, 1 | 21.7, 1.0 | 24.9, 1.2 | **26.7, 1.3** | 28.0, 3.7 | 16.5, 1.0 |
| text, 2 | 26.0, 1.9 | 33.6, 2.5 | **34.3, 2.4** | 28.7, 3.7 | 16.8, 2.1 |
| text, 5 | 34.2, 4.5 | 38.1, 4.8 | **38.9, 4.8** | 40.3, 6.0 | 23.5, 3.7 |

Mean bytes a frame on a nearly still picture, 60 fps, 5 Mbit/s asked for (H.264: 20), one
run: H.264 109, AV1 usage 7 383, AV1 usage 4 319, Microsoft's 451.

## AV1: what the settings do

- **Usage 4, not 7:** 0.4 to 3.6 dB better for 2 ms more. Usage 1 took 9.3 ms and fell to 88-90
  frames a second. At 5.5 ms for 1080p, usage 4
  would take about 22 for 4K, too slow for 60 frames a second, so 7 is for that (not measured).
- **Variable or constant makes no difference** to the quality. **Corrected when it was
  built:** it does to the bitrate, which only constant keeps to. See
  `av1-encoder-intel-only-2026-12-30.md`. Nor does the fixed-function engine: this
  encoder has only that one.
- **A finest quantiser of 60** (of 255) changed nothing on text at 2 and 5 Mbit/s, and more
  than halved full-screen motion at 20 (14.2 to 6.5 Mbit/s, 60 fps).
- **Changing the bitrate mid-stream** works without a keyframe, and a keyframe comes when
  asked for.
- **Windows lists no AV1 encoder here,** so oneVPL is the only way to it.

## Microsoft's: what the settings do

- **It does not ignore its bitrate. Two things look like it.** At 1 Mbit/s its own default
  buffer is too small, and it sends *more*: 15.9 Mbit/s of scrolling text at 100 fps after the
  first second. With 4 MB (`AVEncCommonBufferSize`) it is 1.6. Then there is a floor: at its
  coarsest quantiser, 51, full-screen motion still takes 7.4 Mbit/s at 60 fps.
- **Buffer and quantiser must be set before the media types.** Afterwards it accepts them and
  does nothing. (The quantiser is also a 64-bit number; 32 bits are refused.)
- **Its first picture is about 310 KB** on the text page, at any bitrate.
- **The four rate modes give the same stream**, and quality-vs-speed changes nothing.
- **Low latency has to be on:** without it a packet takes 250 ms.
- **Threads:** its own choice is best, 2.3 ms; four 3.2, one 9.4, for about the same CPU.
- Bitrate, quantiser and keyframe can all be changed mid-stream. **Corrected when it was
  built:** a new bitrate is accepted and hardly followed, the rate modes do differ, and
  below quantiser 12 its pictures decode wrong. See
  `windows-encoders-intel-only-2026-12-30.md`.

## Against the limits

| AV1, usage 4 | |
| --- | --- |
| 1 dB better at 2 or 5, never 0.5 worse, on motion | **met**, by 15 and 17 dB |
| at most 10% over the bitrate | met on motion; on text 20-30% over at 1 and 2, first picture included |
| p50, p95, frames a second, CPU | **met** |
| still picture at most twice H.264's | **missed**, 2.9 times; it is 0.15 Mbit/s |
| 0 frames wrong or unreadable | **met**, 0 of 1,603 |

| Microsoft's, tuned | |
| --- | --- |
| 60 frames a second, 8 ms at p95 | **met** here: 100 and 2.2 ms. An older CPU is not measured |
| within 25% of the bitrate at 2, 5 and 20 | **missed** on full-screen motion at 2 and 5; met at 20, and on text once the first picture is out |
| still picture at most 1,000 bytes | **met**, 451 |
| 0 frames wrong or unreadable | met at 20, 0 of 1,602; **missed on text at 2:** 1 of 119 unreadable in each run |

**AV1 is worth having**, usage 4. **Microsoft's encoder is a last resort that works**, for
about 13 times the CPU of H.264 on the GPU.

## What the encoder interface has to allow for

1. **Bitrate or quantiser is chosen when opening.** Microsoft's takes a quantiser only then.
   Bitrate, quantiser and keyframe change while it runs.
2. **The quantiser's range depends on the codec:** 0-51 for H.264, up to 255 for AV1. One number
   must not be passed from one codec to another.
3. **A choice between speed and quality**, because the right AV1 setting depends on the size.
4. **Pictures in system memory** for the software encoder, 4.3 ms to bring there.
5. **A bitrate is a request.** What was sent has to be visible, so a caller can leave frames
   out when an encoder is at its floor.
6. **Zero bytes may be cut off H.264 and HEVC packets only.** AV1 packets here end in one.

**Not measured:** a quantiser that changes per frame on AV1 (only a fixed one); the colour
description in the AV1 stream, which this tool does not write; NVIDIA's AV1; 4K; older PCs.

    python benchmarks/encode_latency.py --case vpl/vbr-u4/reuse/av1_qsv \
        --case mf/software-tuned/reuse/h264_mf --case encoder/release/reuse/h264_qsv

`--picture page` and `scroll` need Pillow. Every run is in the `.json` next to this.
