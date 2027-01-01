# AV1 in `rapidshot.Encoder`, on an Intel-only PC

2026-12-30. Core Ultra 5 235, Intel graphics only, driver 32.0.101.9261. Drawn pictures
through the real converter and encoder and a real decoder (dav1d); only the link is
simulated. What was measured before it was built is in
`av1-and-software-encoder-intel-only-2026-12-30.md`.

## Constant bitrate, with its zeros cut off

Mbit/s sent for noise that changes in every frame, 1280x720 at 60 fps, one run. Each number is
20 frames; the bitrate goes from 30 to 15 (preset balanced):

| | at 30 | at 15 |
| --- | --- | --- |
| variable | 84, 35, 27, 25, 27 | 37, 29, 25, 21, 18, 16, 14, 13, 13, 13 |
| **constant** | 47, 25, 25, 27, 27 | **13, 13, 13, 13, 14, 14, 14, 14, 14, 14** |

With the fast preset, variable never got there: 62 for 30, and 44 for 15. So **AV1 is encoded at
a constant bitrate**, unlike H.264 and HEVC here. The earlier note said the two make no
difference; it had looked at quality only.

Constant fills a still picture up to 41,668 bytes a frame at 20 Mbit/s, with zeros at the end of
the last tile. They follow the bit that ends the tile, so they mean nothing to a decoder.
`obu.rs` cuts them off and corrects the size in front, and the pictures decode as before.

## Presets

PSNR in dB, and Mbit/s sent after the first half second:

| | H.264, fast | AV1, fast | **AV1, balanced** | AV1, quality |
| --- | ---: | ---: | ---: | ---: |
| scrolling text, 2 asked for | 29.7, 2.0 | 31.6, 2.2 | **32.8, 2.3** | 34.2, 2.2 |
| a video window, 2 | 35.5, 1.8 | 33.9, 2.1 | **40.3, 1.9** | 41.8, 2.0 |
| scrolling text, 8 | 47.1, 5.0 | 53.1, 7.4 | **53.8, 6.5** | 54.2, 5.9 |
| a video window, 8 | 53.2, 6.7 | 51.4, 7.9 | **55.7, 8.2** | 57.5, 8.3 |
| a new page, 2: there after | 133 ms, 22.4 | 54 ms, 19.5 | **53 ms, 19.6** | 56 ms, 19.8 |
| the same, 8 frames later | 25.9 | 22.7 | **23.5** | 23.3 |
| a new page, 8: there after | 173 ms, 34.7 | 112 ms, 28.0 | **118 ms, 31.0** | 117 ms, 32.0 |
| the same, 8 frames later | 40.7 | 31.3 | **34.7** | 35.7 |

**AV1 is finer where the screen moves. A new page comes sooner, but coarser,** and stays coarser
for at least 8 frames.

`encode()` with conversion, ms, medians of 3 shuffled rounds with nothing else running, at 8
Mbit/s. A constant quantiser of 120 takes the same, within 2 ms:

| | fast | balanced | quality |
| --- | ---: | ---: | ---: |
| 1920x1080 | 6.0 | **7.8** | 11.9 |
| 2560x1440 | 8.1 | **11.3** | 19.1 |
| 3840x2160 | 16.8 | **23.9** | 40.9 |

**The default is balanced**, with a bitrate or a quantiser. For 4K at 60 fps it takes
`preset="fast"`, which only just fits.

## A finest quantiser

At 8 Mbit/s, balanced, on a link that carries just that:

| `finest_quantiser` | scrolling text | behind | a video window | behind |
| --- | ---: | ---: | ---: | ---: |
| none | 53.8 dB, 6.5 Mbit/s | 102 ms | 55.7 dB, 8.2 | 287 ms |
| **60** | **45.7 dB, 3.5** | **5 ms** | **53.5 dB, 5.2** | **11 ms** |
| 100 | 41.5 dB, 2.7 | 4 ms | 51.0 dB, 3.1 | 6 ms |

A new page is the same with all three. It is not on by default: how fine is fine enough is the
caller's to say.

## Limits

- **Sizes:** from 114x82, which is 128x96 in whole blocks. Smaller ones are refused.
- **A new bitrate** takes no keyframe up to 2.5 times what it was opened with; 3 times does.
- **The largest packet:** noise at quantiser 1 is 1.13 times the size of the NV12 picture.
- **Every keyframe** has its sequence header, and with it the colours.

**Not measured:** NVIDIA's AV1, which is not built; Arc and other Intel GPUs; HEVC beside it,
which this PC does not have; AV1 with a constant bitrate against variable, for quality.

    python benchmarks/encoder_settings.py --codec av1 --mbit 8 --set preset=balanced
    python benchmarks/encoder_settings.py --codec av1 --mbit 8 --set finest_quantiser=60
