# Media Foundation, tuned, against oneVPL and x264: Intel-only PC, 2026-12-30

Machine A: Core Ultra 5 235, its Intel graphics alone, driver 32.0.101.9261, 1920x1080.

## Limits, written before the comparison ran

`mf/tuned` is `mf_encode --timer-1ms --own-device --wait-packet --remoting`, H.264.

**Good enough to be the fallback** (checklist R5b), against `rapidshot.Encoder`, which is
oneVPL here, in medians of the paired differences:

| | limit |
| --- | --- |
| p50, screen to packet | at most 15% higher |
| p95 | at most 15% higher |
| frames a second | at most 5% fewer |
| CPU a frame | at most 2 ms |
| PSNR at 2, 5 and 20 Mbit/s | at most 2 dB lower at each |
| bitrate | at most 10% over the one asked for |
| frames wrong or out of order | 0 |

**Worth having at all**, against x264 (ultrafast, zero latency, the pipelined read-back
route): CPU a frame at least 50% lower, and p95 not higher.

## What made it slow, and what fixes it

November's 14.9 ms a frame (`mf-encode-inplace-qsv.md`) came from two things, neither of
them the encoder's speed:

1. **Intel's encoder waits on the Windows clock**, which ticks every 15.6 ms unless a
   program asks for 1 ms. Windows 11 ignores that request from a program without a visible
   window, unless it opts out of that first.
2. **The capture blocked the encoder.** Both used one D3D11 device, and
   `AcquireNextFrame` appears to hold it while it waits for the next screen frame, so a
   packet came out only when that frame arrived. An encoder device of its own fixes it,
   as `rapidshot.Encoder` already has on Intel and NVIDIA. So does waiting for the packet
   before capturing again.

A 1280x720 source at 60 fps, two runs each, p50 (one run where marked):

| | encoder, live | screen to packet |
| --- | ---: | ---: |
| as in November | 14.9 ms | 26.5 ms |
| own device only (one run) | 14.7 ms | 18.6 ms |
| 1 ms timer only | 18.6 ms | 20.9 ms |
| **both** | **6.1 ms** | **8.7 ms** |

With nothing else running (`--encode-only`), the timer alone takes it from 14.9 to 3.6 ms.
No difference from: the "display remoting" scenario, `AVEncCommonQualityVsSpeed`, flushing.

## Against oneVPL and x264

1920x1080 at 100 Hz, full-screen motion, 20 Mbit/s, constant bitrate. 8 shuffled rounds of
3 s, seed 20261230. Medians, with the range over runs:

| | fps | p50 ms | p95 ms | encode p50 ms | CPU ms a frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rapidshot.Encoder` (oneVPL) | 99.9 | 14.4 (11.3-22.5) | 15.9 | 5.9, with conversion | 1.3 |
| **Media Foundation, tuned** | 100.1 | 16.2 (11.4-21.1) | 17.8 | 5.2, and 2.0 to convert | 1.1 |
| x264 | 96.3 | 17.1 (10.6-21.9) | 18.5 | 1.5, and 5.0 to convert and read back | 10.1 |
| Media Foundation as in November | 64.4 | 43.5 (39.9-47.2) | 48.0 | 14.9 | 0.6 |

Paired differences of the tuned one, with 95% intervals:

| | against oneVPL | against x264 |
| --- | ---: | ---: |
| p50 | +12.6% [-13.5, +41.3] | -2.7% [-21.3, +31.8] |
| p95 | +12.7% [-13.5, +42.3] | -2.5% [-18.2, +23.5] |
| fps | +0.2% [-0.1, +0.3] | +4.0% [+3.8, +4.2] |
| CPU a frame | -4.4% [-33.6, +34.8] | -88.4% [-90.7, -86.3] |

The latency intervals are wide because source and display both run at 100 Hz, and where one
falls in the other's cycle differs by run. Converting and encoding is the steadier
measure: about 7.2 ms against 5.9.

## Quality and bitrate, by rate control

Full-screen motion; median PSNR and what was really sent, 3 rounds of 2 s:

| asked for | oneVPL | MF constant | MF peak-limited | x264 |
| --- | ---: | ---: | ---: | ---: |
| 2 Mbit/s | 28.4 dB, 5.4 | 28.5 dB, 5.5 | 28.3 dB, 5.7 | 14.3 dB, 2.0 |
| 5 Mbit/s | 30.4 dB, 5.3 | 29.7 dB, 5.4 | 28.4 dB, 5.6 | 22.4 dB, 5.6 |
| 20 Mbit/s | 53.9 dB, 17.2 | 52.7 dB, 18.5 | 49.9 dB, 10.6 | 47.4 dB, 20.0 |

- **Low-delay variable is refused** by this encoder, which then stays at constant.
- **No hardware H.264 here goes under about 5.4 Mbit/s on this picture.** x264 does, by
  becoming unreadable.

## Why peak-limited stopped at 10.6 Mbit/s, and the fix

**The encoder stops at a quality, not at a bitrate.** On the same motion, 100 fps, it sent
10.6 Mbit/s whether asked for 20, 40 or 80, with a median quantiser of 27 and seldom one
below 24. At a declared 30, 60 or 100 fps every frame was still about 13 KB, so it is not
a misread frame rate. Variable behaves the same. Constant bitrate goes on: quantiser 23,
16 and 13 for the same three.

Tried on peak-limited at 20 Mbit/s, one at a time:

| | sent, Mbit/s |
| --- | ---: |
| higher peak, larger or smaller buffer, minimum quantiser 10, quality-vs-speed 100 | 10.6 |
| maximum quantiser 22 | 16.5 |
| maximum quantiser 18 | 20.9 |

A maximum quantiser does lift it, but takes away the coarse end that a low bitrate needs.

**The fix is constant bitrate without its padding.** The padding is zero bytes after the
picture. H.264 and HEVC forbid a NAL unit to end in a zero byte, so cutting them off a
packet never touches the picture (`--strip-padding`). Five streams of 121 or 122 frames
decoded to identical pictures with and without them.

Mean bytes a frame, 1920x1080 at 60 fps, 20 Mbit/s asked for, one run each:

| | nearly still | scrolling |
| --- | ---: | ---: |
| constant | 17,860 | 18,018 |
| **constant, padding cut off** | **458** | **1,333** |
| peak-limited | 222 | 493 |
| `rapidshot.Encoder` (oneVPL, no constant bitrate) | 106 | 1,026 |

It stays above peak-limited because it also spends bits on a finer picture: quantiser 16
against 27.

Speed again with the padding cut off, 8 shuffled rounds of 2 s, seed 31, paired against
oneVPL: p50 +5.7% [+4.9, +6.7], p95 +8.0% [+7.0, +9.1], fps -0.1% [-2.1, +0.2], CPU a
frame -20.8% [-49.0, +13.7]. At 20 Mbit/s: 52.7 dB against 53.8, and 18.5 Mbit/s sent.
Latencies from the runs that also check pictures are not used; the checking disturbs them.

## Verdict

| limit | constant, padding cut off | peak-limited |
| --- | --- | --- |
| p50 and p95 within 15% of oneVPL | **met**, +5.7% and +8.0% | not compared by rounds |
| frames a second, CPU | met | met |
| PSNR within 2 dB | met, at most 1.2 dB lower | 20 Mbit/s missed, 4.0 dB |
| at most 10% over the bitrate | met at 5 and 20; **missed at 2, as by oneVPL** | missed at 2, and at 5 by 2 points |
| 0 wrong frames | met, 0 of 4,000 in the two speed runs | met |
| x264: half the CPU, p95 not higher | CPU met; p95 by the median only | CPU met |

**Good enough to be the fallback:** constant bitrate, padding cut off. oneVPL stays first
where it exists. An earlier version of this note chose peak-limited.

**Changed again when it was built:** `Encoder` uses peak-limited after all. A constant
bitrate cannot be changed while the encoder runs, which this test never tried. See
`windows-encoders-intel-only-2026-12-30.md`.

**Not measured:** older Intel PCs, which are who this is for; NVIDIA's and AMD's; HEVC,
which this PC has no hardware for; Microsoft's software encoder; sharp text at low bitrates.

    python benchmarks/encode_latency.py --case mf/tuned/reuse/h264_mf \
        --case encoder/release/reuse/h264_qsv --case gpu-nv12/texture/pipelined/libx264

Every run is in `mf-tuning-intel-only-2026-12-30.json`.
