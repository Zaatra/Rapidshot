# A change gate on the GPU, 2026-12-29

The experiment of ROADMAP § 7.7: `GpuConverter(detect_changes=True)` compares each tensor
with the one before in the same GPU submission, and only 4 bytes come back. Does that
beat a gate on the CPU? The limits were written before the gate. RTX 4060 laptop,
2560x1600 @ 165 Hz, MUX on discrete, driver 621.47, native 0.9.0 (development build).

    python benchmarks/change_gate.py --rounds 10 --seconds 2
    python benchmarks/change_gate.py --rounds 12 --seconds 4 --scenes sparse --gates none metadata torch gpu

Every round shuffled. The screen shows a new state 5 times a second; in between, `repeat`
presents the same picture 60 times a second, `beside` moves something beside the watched
region, and `sparse` presents nothing. The model is a stack of convolutions about as
expensive as a small detector, not a real one: ONNX Runtime's CUDA provider does not load
on this machine now. The arms are described in the script.

The numbers up to "Hybrid mode" are from NVIDIA-only mode.

## Against the limits

Medians of the paired differences, with 95% intervals.

| Limit | Result |
| --- | --- |
| Against the CPU gate: less CPU | **passed**: -83% [-87, -77], -83% [-84, -78], -67% [-80, -46] (`repeat`, `beside`, `sparse`) |
| and sooner from Present to the result | **passed**: -64% [-68, -37], -67% [-68, -46], -72% [-75, -55] |
| No real change missed | **passed**: 0 of 280 in the first set, 0 of 231 in the second |
| Model calls within 5% of the real changes | **passed**: 1.00 a change; 10.9 without a gate |
| Latency at most 5% above Windows' rectangles, where those work | medians +2.4% and +0.4%, but the intervals reach +10% and +35%: not shown to differ, not shown to be equal |
| Not worse than `torch.equal()` | **passed** with a busy screen: CPU -28% [-35, -13] and -29% [-33, -16], latency the same. No difference shown on a quiet one |
| CPU not above no gate at all | **passed**: -83% and -84% with a busy screen, -1.8% [-6, +13] on a quiet one |
| Less than 0.2 ms a conversion | **passed**: 0.01 ms for a 640x640 tensor, 0.02 ms for 1080p BGRA. A 4K float32 tensor, 100 MB, takes 0.9 ms |

The rectangles only work in `sparse`: a full-screen window that presents is reported as
changed all over, so in the other two scenes that gate lets everything through.

## The model's own time is the GPU's clock

The same model took 9 ms in some runs and 20 to 38 ms in others. The reason, tested by
itself: called without a pause it takes 2.7 ms, at 2,595 MHz. Called every 200 ms it
takes 15 to 17 ms, at about 350 MHz. A gate that works leaves the GPU idle, so the
result of a rare change can come later than from a GPU kept busy: 12.3 ms against
10.6 ms in `repeat`.

The CPU gate's runs were hit more often, which flatters the GPU gate in the row above.
Without the model's time:

| before the model, ms | no gate | rectangles | CPU gate | `torch.equal()` | GPU gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `repeat` | 1.8 | 1.8 | 12.9 | 3.9 | **3.4** |
| `beside` | 1.9 | 1.9 | 12.5 | 3.5 | **3.3** |
| `sparse` | 5.3 | 5.1 | 17.4 | 5.3 | **5.0** |

GPU gate against CPU gate: -71% [-76, -65], -73% [-79, -58], -71% [-81, -44]. **The
conclusion stands without the clock's help.**

## Hybrid mode

The Intel UHD captures, converts and compares; the model runs on the RTX. Only a changed
tensor crosses. `torch.equal()` has to bring every tensor over first. 10 rounds x 2 s.

| | no gate | rectangles | CPU gate | `torch.equal()` | GPU gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| before the model, ms: `repeat` | 5.8 | 6.3 | 17.5 | 8.3 | **8.0** |
| `beside` | 6.0 | 6.1 | 18.7 | 8.7 | **7.6** |
| `sparse` | 9.1 | 9.1 | 22.7 | 11.8 | **10.1** |
| Present to the result, ms: `repeat` | **10.5** | 10.1 | 42.4 | 42.4 | 42.3 |
| `beside` | **11.0** | 10.2 | 50.9 | 43.4 | 24.6 |
| `sparse` | 46.4 | 47.2 | 59.1 | 46.3 | 41.7 |
| CPU, % of a core: `repeat` | 31.2 | 31.3 | 41.3 | 36.5 | **23.3** |
| `beside` | 36.1 | 30.9 | 41.7 | 35.2 | **20.4** |
| `sparse` | 21.2 | 21.7 | 27.4 | 21.7 | 20.4 |

- **Exact here too**: 0 of 284 changes missed, 1.00 model calls a change.
- **The gate's own part beats the CPU gate**: before the model -56% [-60, -52], -61%
  [-63, -52], -56% [-60, -52]; CPU -43% [-49, -35], -52% [-68, -47], -30% [-63, -17].
- **One limit is missed in one scene.** From Present to the result it is 14% sooner than
  the CPU gate in `repeat`, but the interval, [-21, +41], is not below 0. In the others it
  is (-32% [-58, -13], -29% [-59, -17]). The model's time decides that, not the gate.
- **With any gate the answer comes later than without one**, about four times in
  `repeat`. The RTX does nothing but the model here, so once most calls are skipped it
  falls to its lowest clock, and the model takes 32 ms instead of 4. In NVIDIA-only
  mode the capture keeps it awake. A gate saves work; where the first answer has to be
  fast, run the model on every frame.

## Not measured

AMD GPUs, a model on the Intel GPU, a real detector, HDR. The first set's CPU times come
from a clock with steps of 15.6 ms, too coarse for `sparse`; the others count CPU cycles.
