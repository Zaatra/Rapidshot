# `Encoder` through Windows, without the GPU maker's interface, 2026-12-30

`rapidshot.Encoder` with H.264 on a Core Ultra 5 235 (Intel graphics only, driver
32.0.101.9261). This PC has oneVPL; `RAPIDSHOT_ENCODER=windows` and `=software` switched it
off. **It is a stand-in:** the PCs this is for, with older Intel GPUs or AMD's, have not
run it, and neither has NVIDIA's encoder through Windows or HEVC.

## Time

1920x1080, 600 pictures, 8 Mbit/s, encode call with the conversion. Two runs each, taken in
turns; the runs differ by at most 0.1 ms in the median.

| | open | median | p95 | worst | unasked keyframes |
| --- | ---: | ---: | ---: | ---: | ---: |
| oneVPL | 371-387 ms | 6.0 ms | 9.0 ms | 11.5 ms | 0 |
| Intel's through Windows | 341-356 ms | 7.6 ms | 11.3 ms | 13.2 ms | 0 |
| Microsoft's, on the CPU | 162-164 ms | 3.9 ms | 5.0 ms | 5.7 ms | 0 |

All pictures came out right and in order. Microsoft's is the fastest call but takes about
12 ms of CPU a frame over several cores (measured in
`av1-and-software-encoder-intel-only-2026-12-30.md`), and sent 7.7 Mbit/s where the others
sent 0.3.

## Delay and quality on a slow connection

`encoder_settings.py`, 1080p at 60 frames a second: real encoder and decoder, simulated
link that carries exactly the bitrate. "Behind" is how much later than its picture a packet
has arrived. One run each.

| Mbit/s | | scrolling: behind, median | dB | small video: behind, median | dB | new page: there after | dB then |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | oneVPL | 870 ms | 24.8 | 891 ms | 23.2 | 147 ms | 20.5 |
| 1 | Intel's through Windows | **79 ms** | 22.2 | 597 ms | 22.0 | 139 ms | 19.9 |
| 1 | the same, constant bitrate | 1295 ms | 23.9 | 1584 ms | 22.9 | 268 ms | 22.5 |
| 1 | Microsoft's | 4057 ms | 20.8 | 4902 ms | 22.7 | 2755 ms | 39.6 |
| 3 | oneVPL | 493 ms | 35.4 | 271 ms | 41.5 | 190 ms | 26.4 |
| 3 | Intel's through Windows | **69 ms** | 31.4 | 37 ms | 35.3 | 152 ms | 23.7 |
| 3 | the same, constant bitrate | 504 ms | 34.5 | 191 ms | 40.0 | 142 ms | 24.5 |
| 3 | Microsoft's | 517 ms | 27.0 | 370 ms | 24.6 | 918 ms | 39.6 |
| 11 | oneVPL | 5 ms | 48.3 | 19 ms | 55.9 | 148 ms | 37.1 |
| 11 | Intel's through Windows | 3 ms | 36.8 | 6 ms | 46.3 | 59 ms | 27.0 |
| 11 | the same, constant bitrate | 12 ms | 50.1 | 17 ms | 51.4 | 52 ms | 26.3 |
| 11 | Microsoft's | 8 ms | 44.3 | 21 ms | 40.8 | 250 ms | 39.6 |

- **Intel's through Windows is a real replacement.** On a slow connection it is closer to
  live than oneVPL and 1 to 6 dB coarser. With bits to spare it does not use them.
- **Microsoft's is a last resort**, not for connections below about 10 Mbit/s: seconds
  behind at 1, and a new page always arrives fine and late.

## What building it found

1. **A constant bitrate is not used,** though the tuning chose it. Intel's encoder accepts a
   new one, keeps the old one, and `GetValue` says so. Opening it again takes about 280 ms.
   Limited ("peak-constrained"), it follows at once; the driver sometimes makes a keyframe,
   mostly for an increase, at no extra time. The price is in the table: 37 dB against 50
   for scrolling at 11 Mbit/s.
2. **Microsoft's with a constant bitrate freezes.** On moving noise at 12 Mbit/s it sent 66
   and 51 in the first two thirds of a second, then 0.1 to pay it back, for as long as was
   watched. Limited, it does not. It takes a new bitrate and hardly follows, so it is opened
   again: one picture of 24 ms, a keyframe.
3. **Microsoft's writes wrong pictures at quantisers below 12:** at 11 the first picture
   decodes to something else from a third of the way down (mean square error 932), at 12 it
   is right (0.0). On noise at 4 and below it gives up. So 12 is the finest it gets.
4. **Neither writes the colours into the stream.** Both ignore the attributes on the media
   types. The SPS is rewritten instead. For HEVC that is not done, so only BT.709 in limited
   range is accepted there.
5. **Intel's stops for good** now and then when its bitrate goes down from 200 Mbit/s: 4 of
   45 times to 150, and 0 of 45 from 60 to 40. It is opened again and the picture sent as a
   keyframe: 60 of 60 streams were right.
6. **Intel's driver leaves 3 to 4 handles** for each encoder opened, even for one that
   refuses its size. Shutting it down in other ways changed nothing. oneVPL leaves none.

Every run is in `windows-encoders-intel-only-2026-12-30.json`.
