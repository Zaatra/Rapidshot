# Buffer length, preset and profile of `Encoder` on an Intel GPU, 2026-12-30

`rapidshot.Encoder` with H.264 on a Core Ultra 5 235 (Intel graphics only, driver
32.0.101.9261), 1920x1080 at 60 frames a second. Made with `encoder_settings.py`: real
encoder and decoder, simulated link that carries exactly the bitrate. "Behind" is how much
later than its picture a packet has arrived. One run each: bytes and quality do not depend
on timing. The data is in the `.json` beside this.

**Result: the defaults stay.** No setting is better at everything.

## Buffer

| Mbit/s | setting | scrolling: behind, median | scrolling, dB | small video: behind, median | small video, dB | rate drops to a quarter: worst behind | new page: there after | dB then | dB after 8 more |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | driver's (2 s) | 870 ms | 24.8 | 891 ms | 23.2 | 2455 ms | 147 ms | 20.5 | 21.0 |
| 1 | 1 s | 455 ms | 23.6 | 683 ms | 22.1 | 2082 ms | 85 ms | 19.3 | 20.9 |
| 1 | 0.5 s | 650 ms | 23.8 | 607 ms | 22.0 | 2519 ms | 81 ms | 19.1 | 20.3 |
| 1 | 0.25 s | 1194 ms | 25.7 | 607 ms | 22.0 | 2714 ms | 80 ms | 19.0 | 22.0 |
| 3 | driver's (2 s) | 493 ms | 35.4 | 271 ms | 41.5 | 1177 ms | 190 ms | 26.4 | 30.4 |
| 3 | 1 s | 365 ms | 33.9 | 213 ms | 39.1 | 627 ms | 103 ms | 22.9 | 25.1 |
| 3 | 0.5 s | 153 ms | 32.2 | 81 ms | 36.6 | 516 ms | 69 ms | 21.3 | 22.9 |
| 3 | 0.25 s | 176 ms | 31.9 | 130 ms | 36.5 | 878 ms | 56 ms | 20.5 | 23.5 |
| 6 | driver's (2 s) | 88 ms | 43.8 | 101 ms | 51.1 | 1485 ms | 165 ms | 31.0 | 37.9 |
| 6 | 1 s | 63 ms | 43.3 | 66 ms | 49.5 | 1413 ms | 120 ms | 28.0 | 31.1 |
| 6 | 0.5 s | 50 ms | 42.5 | 40 ms | 44.7 | 923 ms | 86 ms | 25.3 | 28.8 |
| 6 | 0.25 s | 43 ms | 41.7 | 33 ms | 46.2 | 516 ms | 45 ms | 21.9 | 25.3 |
| 11 | driver's (2 s) | 5 ms | 48.3 | 19 ms | 55.9 | 1928 ms | 148 ms | 37.1 | 42.6 |
| 11 | 1 s | 5 ms | 48.3 | 19 ms | 55.9 | 1873 ms | 148 ms | 37.1 | 41.6 |
| 11 | 0.5 s | 6 ms | 48.0 | 20 ms | 51.5 | 1701 ms | 100 ms | 31.5 | 37.0 |
| 11 | 0.25 s | 6 ms | 47.9 | 20 ms | 51.5 | 1007 ms | 62 ms | 26.5 | 33.4 |

- **Shorter is closer to live and coarser.** At 3 Mbit/s, 0.5 s is three times closer than
  the driver's 2 s, and 3 dB (scrolling) to 5 dB (video) worse.
- **A new page suffers most:** there sooner, but it stays blurred. That is what a shared
  screen shows most, and why 2 s stays the default.
- **0.25 s is not better than 0.5 s** at 1 and 3 Mbit/s: the encoder is at its coarsest and
  sends more than it should either way.
- **After a drop in bitrate** the shorter buffer helps at 3 and 6 Mbit/s. The buffer keeps its
  size in bytes, so an encoder opened at 11 Mbit/s with 0.5 s has 2 s at 2.75. "Worst behind"
  goes on for all of the 3 s: a link that carries just the bitrate has nothing left to catch up with.
- With 0.25, 0.5 or 2 s, bitrate changes from a twentieth to six times the first took no
  keyframe, and ten times took one.

## Preset

Scrolling text, with the driver's buffer:

| Mbit/s asked | fast | balanced | quality |
| ---: | ---: | ---: | ---: |
| 1 | 1.1 Mbit/s, 24.8 dB | 1.0 Mbit/s, 25.0 dB | 1.0 Mbit/s, 25.0 dB |
| 3 | 2.8 Mbit/s, 35.4 dB | 2.7 Mbit/s, 36.0 dB | 2.5 Mbit/s, 36.5 dB |
| 6 | 4.7 Mbit/s, 43.8 dB | 4.5 Mbit/s, 44.6 dB | 4.1 Mbit/s, 44.8 dB |
| 11 | 5.0 Mbit/s, 48.3 dB | 4.6 Mbit/s, 48.6 dB | 4.3 Mbit/s, 49.3 dB |

Time in `encode()`, median, conversion included, one run at a time, 11 Mbit/s:

| | fast | balanced | quality |
| --- | ---: | ---: | ---: |
| 1920x1080 | 6.1 ms | 7.2 ms | 7.8 ms |
| 2560x1440 | 9.1 ms | 11.0 ms | 12.0 ms |
| 3840x2160 | 19.1 ms | 23.4 ms | 25.1 ms |

The default stays `fast`: at 4K the others are further from 60 frames a second, and what
they save is little. With a quantiser it is `quality`, since each byte counts there.

## H.264 High instead of Main

| Mbit/s asked | Main | High | Main, 0.5 s | High, 0.5 s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1 Mbit/s, 24.8 dB | 1.0 Mbit/s, 24.3 dB | 1.2 Mbit/s, 23.8 dB | 1.1 Mbit/s, 24.4 dB |
| 3 | 2.8 Mbit/s, 35.4 dB | 2.6 Mbit/s, 34.9 dB | 2.8 Mbit/s, 32.2 dB | 2.7 Mbit/s, 32.4 dB |
| 6 | 4.7 Mbit/s, 43.8 dB | 4.7 Mbit/s, 44.0 dB | 5.0 Mbit/s, 42.5 dB | 5.0 Mbit/s, 42.9 dB |
| 11 | 5.0 Mbit/s, 48.3 dB | 5.1 Mbit/s, 48.9 dB | 5.4 Mbit/s, 48.0 dB | 5.5 Mbit/s, 48.6 dB |

Mixed with the driver's buffer, a little better with 0.5 s. Not worth changing the streams
that existing users get. With a quantiser it is High.

## Limits

One GPU, one codec, drawn pictures, one run. HEVC does not encode on this PC. Not measured on
an NVIDIA GPU, where the presets are P1, P4 and P7 and the default buffer is 1 s.
