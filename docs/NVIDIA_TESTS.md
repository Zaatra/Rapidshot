# What to test on the NVIDIA laptop

For the RTX 4060 laptop (Machine B), on branch `dev`. **2.11 comes first**: it was
built and measured on one PC with Intel graphics. **Run on 2026-12-29 in both modes;
the results are in ROADMAP § 7.7.** What each part is, and what it
measured there, is in ROADMAP § 7.7 and the CHANGELOG. The parts from 2.10 follow.

Record for every result: the MUX mode, resolution, refresh rate and driver. Commit
results on `dev`. Commit messages carry no co-author or "generated with" lines.

## Set up

Needs Python 3.9 or later, Git, and Rust with the MSVC build tools.

```powershell
git fetch origin
git switch dev
git pull
python -m pip install -e ".[dev]"
cargo build --release --manifest-path native/Cargo.toml
python native/install_dev.py
python -c "from rapidshot import native; print('rotation' in native.require().GpuConverter12.process.__text_signature__)"
python -m rapidshot diagnose
```

**The second to last line must print `True`.** With an older `rapidshot-native` the
new tests skip without failing. CUDA tests also need CuPy (`pip install
cupy-cuda12x`), and some need a Torch with CUDA.

Keep the display awake, and leave the screen alone during live tests and
benchmarks. Look at what was skipped, and why: `-rs` prints it.

## 2.11, in NVIDIA-only mode (MUX discrete)

| | Run | What it answers |
| --- | --- | --- |
| 1 | `python -m pytest tests -q -rs` | Does everything hold on this GPU? |
| 2 | `python -m pytest tests/test_cuda_model_ready.py -v -rs` | Letterbox, mean/std and rotation through CuPy and Torch, boxes on the GPU, release on another thread. **None may skip here** |

The overlap experiment with CUDA is done: no fence. Its script went with the fence.

`rapidshot-ort` needs an environment of its own, because its ONNX Runtime and the one
for CUDA install the same folder:

```powershell
python -m venv build/venv-ort
build/venv-ort/Scripts/python -m pip install -e . "onnxruntime-windowsml>=1.30" onnx opencv-python pytest
build/venv-ort/Scripts/python -m pip install --no-deps -e ort
build/venv-ort/Scripts/python -m pytest ort/tests -v -rs
build/venv-ort/Scripts/python benchmarks/ort_bridge.py --model build/section7/model/yolo11n.onnx --json benchmarks/ort-bridge-rtx4060.json
```

The YOLO11n test skips if `build/section7/model/yolo11n.onnx` is missing;
`benchmarks/prepare_model.py` makes it. Python 3.11 to 3.14 only.

## 2.11, in hybrid mode

Run number 1 again, and the last two lines of `rapidshot-ort`: Intel captures here, so
the model runs on the Intel GPU. Give `ort_bridge.py` the option `--device-id 0`, or its
other routes run on the NVIDIA GPU. Number 2 cannot run, since CUDA cannot read a tensor
on the other GPU; `TensorTransfer` tests must not skip.

If a display can be turned: rotate it in Windows' settings and run
`python -m pytest tests/test_letterbox_live.py -v -rs`. The same with two displays at
different scaling, which no PC has checked yet.

## 1. NVIDIA-only mode (MUX discrete)

| | Run | What it answers |
| --- | --- | --- |
| 1 | `python -m pytest tests -q -rs` | Does everything hold on this GPU, at its own resolution? |
| 2 | `python -m pytest tests/test_frame_bus.py -v -rs` | Are the bus's rules kept by NVIDIA's driver? `test_bus_frames_reach_cuda` has never run anywhere, and must not skip here |
| 3 | `python benchmarks/frame_bus.py --out frame-bus-rtx4060.json` | Is the copy cheaper than Intel's 0.39 ms? Do three stalled consumers (`stalled:3`) raise p95 by less than 10% against `bus:1`? |
| 4 | `cargo run --release --manifest-path native/Cargo.toml -p rapidshot-core --bin mf_encode -- --list` | Does the NVIDIA H.264 encoder activate? In hybrid mode it did not |
| 5 | `cargo run --release --manifest-path native/Cargo.toml -p rapidshot-core --bin mf_encode -- --seconds 5 --out run.h264 --times run.json` | If it does: time from submission to packet. Intel's took 14.9 ms on this laptop |
| 6 | `python benchmarks/encode_latency.py --case gpu-nv12/texture/pipelined/hevc_nvenc --case gpu-cuda/buffer/pipelined/hevc_nvenc --case gpu-cuda/buffer/reuse/hevc_nvenc --case nvenc/bgra/reuse/hevc_nvenc --case nvenc/texture/reuse/hevc_nvenc --case nvenc/texture/reuse/h264_nvenc --seconds 3 --repeats 8 --json encode-nvidia.json`, after `cargo build --release --manifest-path native/Cargo.toml -p rapidshot-core --bin nvenc_encode` | Does NVENC reading the captured texture beat read-back, and PyAV's CUDA input? About 7 minutes. Limits: `benchmarks/encode-in-place-hybrid-2026-12-29.md`. **Done 2026-12-29 on the RTX 4060 laptop: yes to both** (`benchmarks/encode-in-place-nvidia-2026-12-29.md`) |
| 7 | `python -m pytest tests/test_encoder.py -v -rs`, then number 6 with `--case encoder/release/reuse/hevc_nvenc` and `--case encoder/release/reuse/h264_nvenc` added | Does `rapidshot.Encoder` hold on this GPU, and is it as fast as the prototype? **Done 2026-12-29 on the RTX 4060 laptop: yes to both** (`benchmarks/encoder-class-nvidia-2026-12-29.md`). A second NVIDIA GPU, or an older driver, would tell more than a repeat |
| 8 | `python -m pytest tests/test_bus_encode.py tests/test_detect_changes.py tests/test_detect_read_record_example.py -v -rs`, then `python benchmarks/change_gate.py`, and number 6 with only `--case encoder/release/reuse/hevc_nvenc --case encoder/bus/reuse/hevc_nvenc --case encoder/bus+detector/reuse/hevc_nvenc` | Video from a shared capture, and the change gate. The gate needs a Torch with CUDA. **Done 2026-12-29 on the RTX 4060 laptop: both hold** (`benchmarks/bus-encode-nvidia-2026-12-29.md`, `benchmarks/change-gate-2026-12-29.md`) |

Number 4 decides whether Media Foundation goes back into the plan. It was rejected
on this laptop's hybrid mode alone. Do 4 and 5 before any work on NVENC.

## 2. Hybrid mode

Run 1 to 3 again. Intel captures here, so the CUDA test of the bus skips: frames of
the bus cannot cross to the other GPU yet. The cross-adapter tests must not skip.

## 3. Things only a person can do

None of these has been done on any PC. Start this, do them one after the other,
and then end it with Ctrl+C:

```powershell
python benchmarks/stream_soak.py --hours 1 --every 5 --out recovery.jsonl
```

- Let the display sleep for a minute, and wake it.
- Lock with Win+L, wait, and unlock.
- Unplug an external monitor, and plug it in again.
- Change the resolution, and change it back.

It should go on by itself each time. The bus has only seen these from a stand-in
camera and is not part of this script.

## 4. The long run

```powershell
python benchmarks/stream_soak.py --hours 24 --out soak.jsonl
```

Use the PC as usual meanwhile. It ends with a slope for memory and handles.

## Stays on the Intel PC

The Intel numbers in the ROADMAP, which this laptop cannot repeat, and HDR, which
needs the HDR monitor.
