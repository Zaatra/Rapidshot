"""Screen to encoded packet: how long, at what cost, and is the video right.

    python benchmarks/encode_latency.py                     # every encoder, 5 shuffled runs
    python benchmarks/encode_latency.py --encoder h264_nvenc --path gpu-nv12
    python benchmarks/encode_latency.py --seconds 5 --repeats 5 --json out.json

ROADMAP § 7.3a's first step: measure before building ``rapidshot.Encoder``.
A real RapidShot camera captures the primary display under the frame-ID test
source (``latency_source.exe``, as ``rapidshot benchmark`` uses it), and every
frame goes through one of two paths into an FFmpeg encoder through PyAV:

- ``gpu-nv12``: ``grab_frame()`` -> ``GpuConverter(pixel_format="nv12")`` on
  the capture GPU -> read back to system memory -> encoder. RapidShot's own
  route today: the colour conversion never touches the CPU.
- ``encoder``: `rapidshot.Encoder`, on an Intel GPU. Its encode column holds the
  conversion too. ``release`` gives each frame back once it is converted, ``held``
  after it is encoded.
- ``gpu-cuda``: the same, but the NV12 never enters system memory the CPU
  touches: it reaches NVENC as CUDA memory (PyAV's ``VideoFrame.from_dlpack``).
  Where capture and CUDA are different GPUs, ``--nv12-output buffer`` converts
  on the capture GPU and moves the NV12 across (``TensorTransfer``), and
  ``frame`` moves the captured picture across (``CrossAdapterTransfer``) and
  converts it on the CUDA GPU. NVENC encoders only; needs CuPy.
- ``vpl``: ``native/core/src/bin/vpl_encode.rs``, a prototype outside the
  library: the NV12 texture stays on the Intel GPU and is encoded there through
  oneVPL. ``--mode reuse`` keeps one frame in the encoder, ``pipelined`` two.
  Quick Sync encoders only. It is its own process, so its CPU time leaves out
  Python's; PSNR comes from ``--verify`` runs, which time nothing.
- ``nvenc``: ``native/core/src/bin/nvenc_encode.rs``, the same for a machine
  whose NVIDIA GPU drives the display: NVENC reads the captured picture
  (``--nv12-output bgra``) or its NV12 (``texture``) where it is.
- ``cpu-bgra``: ``grab()`` BGRA -> FFmpeg's swscale to NV12 on the CPU ->
  encoder. What a program without RapidShot's converter writes.

Every encoder is opened with a low-latency configuration (no B-frames, CBR,
the encoder's own low-delay switches) and **refused if FFmpeg left any of
those options unused** -- PyAV accepts an unknown option silently, so a
misspelled ``zerolatency`` would otherwise measure the default.

What it measures, per frame, on one QPC clock:

- **latency**: from the test source's ``Present()`` of the pixels to the
  encoded packet in hand. The frame is identified by decoding the *encoded
  stream* afterwards and reading the frame-ID marker out of the decoded
  picture, then looking that ID up in the source's own present log. A frame
  that is not in the stream, or is not the frame we think, cannot count.
- the stages: present -> captured (Windows' ``LastPresentTime``), captured ->
  NV12 in system memory, and encoder in -> packet out.
- **fidelity**: luma PSNR of the decoded stream against exactly the NV12 the
  encoder was given, on every 10th frame. A fast encoder that produces the
  wrong picture loses here, not in a footnote.
- frames encoded a second, process CPU per frame, bitrate.

Software decoders do the verification (h264, hevc, libdav1d), outside the
timed loop.

Licensing note, checked rather than assumed: PyAV 19.0.2's wheel bundles an
FFmpeg that reports LGPL-3.0 but ships ``libx264`` and ``libx265``, which are
GPL. Fine for running this benchmark; not a dependency RapidShot can take on
without a licence review.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

# Before anything imports comtypes. `import rapidshot` imports comtypes, which
# initialises COM on this thread as a single-threaded apartment, and FFmpeg's
# Media Foundation encoder refuses one ("COM must not be in STA mode"):
# h264_mf's first open fails, and its error path uninitialises COM on the
# thread, so later opens succeed and the camera's COM state is gone. Measured:
# STA 1 of 3 opens fail; MTA (this flag) 3 of 3 succeed; an encoder on its own
# thread, which is MTA, succeeds. rapidshot.Encoder must give Media Foundation
# an MTA thread of its own; this harness runs everything MTA instead.
sys.coinit_flags = 0  # COINIT_MULTITHREADED

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: Low-latency configuration per encoder. Every key is checked against what
#: FFmpeg actually consumed when the encoder opened.
ENCODERS = {
    "h264_nvenc": {"preset": "p1", "tune": "ull", "zerolatency": "1",
                   "delay": "0", "rc": "cbr"},
    "hevc_nvenc": {"preset": "p1", "tune": "ull", "zerolatency": "1",
                   "delay": "0", "rc": "cbr"},
    "av1_nvenc": {"preset": "p1", "tune": "ull", "zerolatency": "1",
                  "delay": "0", "rc": "cbr"},
    "h264_qsv": {"preset": "veryfast", "async_depth": "1",
                 "look_ahead_depth": "0", "low_delay_brc": "1"},
    "hevc_qsv": {"preset": "veryfast", "async_depth": "1",
                 "look_ahead_depth": "0", "low_delay_brc": "1"},
    "h264_mf": {"hw_encoding": "1", "scenario": "display_remoting",
                "rate_control": "cbr"},
    "libx264": {"preset": "ultrafast", "tune": "zerolatency"},
}
ENCODERS["hevc_mf"] = ENCODERS["h264_mf"]
ENCODERS["av1_qsv"] = {"preset": "veryfast", "async_depth": "1", "low_power": "1"}
# The same two on Quick Sync's fixed-function engine, which FFmpeg leaves to the
# driver, and this driver answers with the shader-assisted one.
for _name in ("h264_qsv", "hevc_qsv"):
    ENCODERS[_name + ":low-power"] = {**ENCODERS[_name], "low_power": "1"}
DECODERS = {"h264": "h264", "hevc": "hevc", "av1": "libdav1d", "libx264": "h264"}
PATHS = ("gpu-nv12", "gpu-cuda", "vpl", "nvenc", "mf", "encoder", "cpu-bgra")
GPU_PATHS = ("gpu-nv12", "gpu-cuda", "vpl", "nvenc", "mf", "encoder")
#: Built with: cargo build --release --manifest-path native/Cargo.toml
#: -p rapidshot-core --bin vpl_encode --bin nvenc_encode --bin mf_encode
PROTOTYPES = Path(__file__).resolve().parents[1] / "native" / "target" / "release"
#: The oneVPL prototype's cases: the driver's own choice of encoder engine, the
#: fixed-function one, or the shader-assisted one.
VPL_OUTPUTS = {"texture": [], "--low-power": ["--low-power"], "--no-low-power": ["--no-low-power"],
               # As rapidshot.Encoder sets it, and AV1's own choices on top.
               "vbr": ["--low-power", "--rate", "vbr"],
               **{f"vbr-u{u}": ["--low-power", "--rate", "vbr", "--usage", str(u)]
                  for u in (1, 4)},
               **{f"vbr-q{q}": ["--low-power", "--rate", "vbr", "--min-qp", str(q)]
                  for q in (40, 60, 80)}}
#: Media Foundation's: as measured in November, and with what makes it fast.
_MF_TUNED = ["--timer-1ms", "--own-device", "--wait-packet", "--remoting", "--strip-padding"]
MF_OUTPUTS = {"texture": [], "tuned": _MF_TUNED,
              **{f"tuned-{rate}": [*_MF_TUNED, "--rate", rate]
                 for rate in ("vbr", "peak", "low-delay")},
              **{f"tuned-q{q}": [*_MF_TUNED, "--quality-vs-speed", str(q)] for q in (0, 50, 100)},
              # Microsoft's own encoder, on the CPU.
              "software": ["--software"],
              "software-tuned": ["--software", "--settings-first", "--buffer", "4000000"]}
NEEDS = {"gpu-cuda": "_nvenc", "vpl": "_qsv", "nvenc": "_nvenc", "mf": "_mf",
         "encoder": ("_qsv", "_nvenc")}
MODES = ("sync", "reuse", "pipelined")
BITRATE = 20_000_000
PSNR_EVERY = 10


def decode_marker_luma(luma):
    """The frame ID from a *decoded* picture's luma plane, or None.

    ``pixel_age.decode_marker`` wants each cell above 240 or below 15 in all
    three channels, which suits an uncompressed capture. Measured on this
    harness: every marker was readable in what the encoders were given, and
    AV1 and HEVC then softened up to a third of them past those thresholds.
    So read the cell centres at the midpoint instead -- the cells are only
    ever black or white -- and keep what makes a misread impossible to pass:
    the magic byte and the checksum over the ID.
    """
    from rapidshot.util.pixel_age import CELL, MAGIC, MARKER_BITS, checksum

    if luma.shape[0] <= 8 or luma.shape[1] < MARKER_BITS * CELL:
        return None
    cells = luma[8, np.arange(MARKER_BITS) * CELL + CELL // 2]
    bits = sum(int(v > 128) << i for i, v in enumerate(cells))
    frame_id = (bits >> 8) & 0xFFFFFFFF
    if bits & 255 != MAGIC or bits >> 40 != checksum(frame_id):
        return None
    return frame_id


def _process_cpu_seconds() -> float:
    return time.process_time()


def _decoder_for(encoder: str) -> str:
    return DECODERS["libx264" if encoder == "libx264" else encoder.split("_")[0]]


def _open_encoder(name, width, height, hz, first=None):
    """The encoder, open. ``first`` is a CUDA frame: NVENC takes its memory
    context from the first frame it is sent, so that one is sent here."""
    import av

    ctx = av.CodecContext.create(name.split(":")[0], "w")
    ctx.width, ctx.height = width, height
    ctx.pix_fmt = "nv12" if first is None else "cuda"
    ctx.time_base = Fraction(1, hz)
    ctx.framerate = Fraction(hz, 1)
    ctx.bit_rate = BITRATE
    ctx.max_b_frames = 0
    ctx.gop_size = hz * 2
    ctx.options = dict(ENCODERS[name])
    packets = []
    if first is None:
        ctx.open()
    else:
        first.pts = 0
        packets = list(ctx.encode(first))
    unused = dict(ctx.options)
    if unused:
        raise RuntimeError(f"{name} did not use {unused}: refusing to measure "
                           "a configuration other than the one named")
    return ctx, packets


#: Pre-allocated encoder frames for the ``reuse`` and ``pipelined`` modes. A
#: frame goes back to the pool one encode after it was sent, and the decode
#: check would show it if an encoder still read one being refilled.
POOL = 6


def _frame_pool(width, height):
    """PyAV NV12 frames allocated once, with NumPy views of their planes.

    Measured on this harness: ``VideoFrame.from_ndarray`` for a 2560x1600 NV12
    frame is 2.32 ms p50, copying the same bytes into a frame allocated once
    is 0.21 ms -- the cost is first-touching fresh memory, not copying.
    """
    import av

    pool = []
    for _ in range(POOL):
        frame = av.VideoFrame(width, height, "nv12")
        y, uv = frame.planes[0], frame.planes[1]
        pool.append((frame,
                     np.frombuffer(y, np.uint8).reshape(height, y.line_size)[:, :width],
                     np.frombuffer(uv, np.uint8).reshape(height // 2, uv.line_size)[:, :width]))
    return pool


def _fill(slot, nv12, height):
    _frame, y, uv = slot
    np.copyto(y, nv12[:height])
    np.copyto(uv, nv12[height:])


class _SystemMemory:
    """NV12 read back and copied into PyAV frames allocated once."""

    def __init__(self, width, height, output):
        self.width, self.height, self.output = width, height, output
        self.pool = _frame_pool(width, height)
        self.converter = None

    def convert(self, frame):
        import rapidshot

        if self.converter is None:
            self.converter = rapidshot.GpuConverter(
                frame, (self.width, self.height), pixel_format="nv12", output=self.output)
        nv12 = self.converter.process(frame).numpy()
        return nv12.reshape(self.height * 3 // 2, self.width)

    def store(self, index, nv12):
        _fill(self.pool[index], nv12, self.height)

    def frame(self, index):
        return self.pool[index][0]

    def luma(self, index):
        return self.pool[index][0].to_ndarray()[:self.height].copy()

    def close(self):
        self.converter = None


# BGRA8 to limited-range BT.709 NV12 with left-sited chroma: the arithmetic of
# GpuConverter's shader (native/core/src/converter12.rs), checked against it.
_NV12_KERNEL = r"""
__device__ __forceinline__ float3 rgb(const uchar4* s, int p, int x, int y) {
    uchar4 c = s[y * p + x];
    return make_float3(c.z / 255.0f, c.y / 255.0f, c.x / 255.0f);
}
__device__ __forceinline__ float luma(float3 c) {
    return 0.2126f * c.x + (1.0f - 0.2126f - 0.0722f) * c.y + 0.0722f * c.z;
}
__device__ __forceinline__ unsigned char code(float v) {
    return (unsigned char)fminf(fmaxf(floorf(v + 0.5f), 0.0f), 255.0f);
}
extern "C" __global__ void nv12(const uchar4* src, int pitch, unsigned char* dst, int w, int h) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x, cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= w / 2 || cy >= h / 2) return;
    int x = cx * 2, y = cy * 2, l = x ? x - 1 : 0;
    float3 sum = make_float3(0, 0, 0);
    for (int r = 0; r < 2; ++r) {
        float3 a = rgb(src, pitch, l, y + r), b = rgb(src, pitch, x, y + r),
               c = rgb(src, pitch, x + 1, y + r);
        dst[(y + r) * w + x] = code(16.0f + 219.0f * luma(b));
        dst[(y + r) * w + x + 1] = code(16.0f + 219.0f * luma(c));
        sum.x += 0.25f * a.x + 0.5f * b.x + 0.25f * c.x;
        sum.y += 0.25f * a.y + 0.5f * b.y + 0.25f * c.y;
        sum.z += 0.25f * a.z + 0.5f * b.z + 0.25f * c.z;
    }
    float3 m = make_float3(0.5f * sum.x, 0.5f * sum.y, 0.5f * sum.z);
    float Y = luma(m);
    dst[h * w + cy * w + x] = code(128.0f + 224.0f * (m.z - Y) / (2.0f * (1.0f - 0.0722f)));
    dst[h * w + cy * w + x + 1] = code(128.0f + 224.0f * (m.x - Y) / (2.0f * (1.0f - 0.2126f)));
}
"""


class _CudaMemory:
    """NV12 in CUDA memory, which NVENC reads where it is."""

    def __init__(self, width, height, output):
        import av
        import cupy as cp
        from av.video.frame import CudaContext

        self.cp, self.width, self.height, self.output = cp, width, height, output
        cp.cuda.Device(0).use()
        self.arrays = [cp.full((height * 3 // 2, width), 128, cp.uint8) for _ in range(POOL)]
        context = CudaContext(device_id=0, primary_ctx=False, current_ctx=True)
        self.pool = [av.VideoFrame.from_dlpack(
            (a[:height], a[height:]), format="nv12", cuda_context=context) for a in self.arrays]
        cp.cuda.Device(0).synchronize()
        self.converter = self.transfer = self.view = self.kernel = None

    def _heap(self, transfer):
        """The transfer's destination heap, as CUDA sees it."""
        from types import SimpleNamespace

        from rapidshot._bench.gpu_tensor_to_cupy import CudaTensor

        return CudaTensor(SimpleNamespace(
            shared_output_handle=transfer.shared_destination_handle,
            output_byte_size=transfer.total_bytes, transfer=transfer,
            cuda_handle_type=4, cuda_dedicated=False), (transfer.total_bytes // 4,), device=0)

    def convert(self, frame):
        import rapidshot
        from rapidshot import native

        if self.output == "frame":
            if self.transfer is None:
                self.transfer = native.cross_adapter_transfer(frame)
                self.view = self._heap(self.transfer)
                self.kernel = self.cp.RawModule(code=_NV12_KERNEL).get_function("nv12")
            self.transfer.transfer(frame)
            return None
        if self.converter is None:
            self.converter = rapidshot.GpuConverter(
                frame, (self.width, self.height), pixel_format="nv12")
        tensor = self.converter.process(frame)
        if self.view is None:
            try:
                return tensor.to_cupy().reshape(self.height * 3 // 2, self.width)
            except rapidshot.CrossAdapterRequired:
                self.transfer = rapidshot.TensorTransfer(self.converter)
                self.view = self._heap(self.transfer)
        self.transfer.transfer()
        return self.view.array.view(self.cp.uint8)[:self.height * 3 // 2 * self.width].reshape(
            self.height * 3 // 2, self.width)

    def store(self, index, nv12):
        cp, target = self.cp, self.arrays[index]
        if nv12 is None:
            grid = ((self.width // 2 + 15) // 16, (self.height // 2 + 15) // 16)
            self.kernel((grid[0] * 16, grid[1] * 16), (16, 16),
                        (self.view.array, cp.int32(self.transfer.row_pitch // 4), target,
                         cp.int32(self.width), cp.int32(self.height)))
        else:
            cp.copyto(target, nv12)
        # The next crossing overwrites what this read, and NVENC reads this.
        cp.cuda.get_current_stream().synchronize()

    def frame(self, index):
        return self.pool[index]

    def luma(self, index):
        return self.cp.asnumpy(self.arrays[index][:self.height])

    def close(self):
        if self.view is not None:
            self.view.close()
        self.view = self.transfer = self.converter = None


def _run_pipelined(camera, memory, deadline, send, now):
    """Capture, convert and read back on one thread; encode on this one.

    One slot between them, newest wins -- what ``policy="latest"`` does for a
    consumer -- so a slow encoder costs dropped frames, never a queue of stale
    ones. A pool slot returns one encode after it was sent. Returns how many
    frames were replaced unencoded.
    """
    import queue
    import threading

    handoff = queue.Queue(maxsize=1)
    free = queue.Queue()
    for index in range(POOL):
        free.put(index)
    stop = threading.Event()
    state = {"drops": 0, "error": None}

    def produce():
        try:
            while not stop.is_set():
                frame = camera.grab_frame()
                if frame is None:
                    continue
                captured = now()
                with frame:
                    present = frame.timestamp_qpc
                    nv12 = memory.convert(frame)
                try:
                    index = free.get(timeout=0.5)
                except queue.Empty:
                    continue
                memory.store(index, nv12)
                item = (index, present, captured, now())
                try:
                    handoff.put_nowait(item)
                except queue.Full:
                    try:
                        replaced = handoff.get_nowait()
                        free.put(replaced[0])
                        state["drops"] += 1
                    except queue.Empty:
                        pass
                    handoff.put_nowait(item)
        except Exception as exc:  # noqa: BLE001 - surfaced below
            state["error"] = exc

    producer = threading.Thread(target=produce, name="capture-convert", daemon=True)
    producer.start()
    held = None
    try:
        while time.monotonic() < deadline and state["error"] is None:
            try:
                index, present, captured, ready = handoff.get(timeout=0.5)
            except queue.Empty:
                continue
            send(memory.frame(index), present, captured, ready, index)
            if held is not None:
                free.put(held)
            held = index
    finally:
        stop.set()
        producer.join(5)
    if state["error"] is not None:
        raise state["error"]
    return state["drops"]


def run_case(path, encoder, seconds, log, hz, mode="sync", nv12_output="buffer"):
    import av
    import rapidshot
    from rapidshot.frame import _qpc_freq, _qpc_now

    if mode != "sync" and path not in GPU_PATHS:
        raise ValueError(f"mode {mode!r} is measured on the GPU paths only")
    if path == "gpu-cuda" and (mode == "sync" or not encoder.endswith("_nvenc")):
        raise ValueError("gpu-cuda feeds NVENC from frames allocated once: reuse or pipelined")
    freq = _qpc_freq()
    camera = rapidshot.create(output_color="BGRA")
    width, height = camera.width, camera.height
    memory = None
    if mode != "sync":
        memory = (_CudaMemory if path == "gpu-cuda" else _SystemMemory)(width, height, nv12_output)
    ctx, packets = _open_encoder(encoder, width, height, hz,
                                 memory.frame(0) if path == "gpu-cuda" else None)
    first_pts = 1 if path == "gpu-cuda" else 0
    converter = None
    sent = {}            # pts -> (present_qpc, captured_qpc, ready_qpc, send_qpc)
    out_qpc = {}         # pts -> packet-out qpc
    references = {}      # pts -> luma the encoder was given (every Nth)
    flushed = 0
    pipeline_drops = 0
    try:
        for _ in range(10):                       # warm-up: pools, first frames
            warm = camera.grab()
            if warm is not None and hasattr(warm, "release"):
                warm.release()
        log.refresh()
        first_present = max(log.frames, default=0)
        pts = first_pts
        cpu0 = _process_cpu_seconds()
        start = time.monotonic()
        deadline = start + seconds

        def send(vframe, present, captured, ready, index=None):
            nonlocal pts
            vframe.pts = pts
            if pts % PSNR_EVERY == 0:
                references[pts] = (vframe.to_ndarray()[:height].copy() if index is None
                                   else memory.luma(index))
            sent_at = _qpc_now()
            emitted = ctx.encode(vframe)
            done = _qpc_now()
            for packet in emitted:
                out_qpc[packet.pts] = done
                packets.append(packet)
            sent[pts] = (present, captured, ready, sent_at)
            pts += 1

        if mode == "pipelined":
            pipeline_drops = _run_pipelined(camera, memory, deadline, send, _qpc_now)
        while mode != "pipelined" and time.monotonic() < deadline:
            index = None
            if path in GPU_PATHS:
                frame = camera.grab_frame()
                if frame is None:
                    continue
                captured = _qpc_now()
                with frame:
                    present = frame.timestamp_qpc
                    if memory is not None:
                        nv12 = memory.convert(frame)
                    else:
                        if converter is None:
                            converter = rapidshot.GpuConverter(
                                frame, (width, height), pixel_format="nv12",
                                output=nv12_output)
                        nv12 = converter.process(frame).numpy()
                        nv12 = nv12.reshape(height * 3 // 2, width)
                if memory is not None:
                    index = pts % POOL
                    memory.store(index, nv12)
                    vframe = memory.frame(index)
                else:
                    vframe = av.VideoFrame.from_ndarray(nv12, format="nv12")
                ready = _qpc_now()
            else:
                buffer = camera.grab()
                if buffer is None:
                    continue
                captured = _qpc_now()
                present = camera.last_present_time
                bgra = np.asarray(getattr(buffer, "array", buffer))
                vframe = av.VideoFrame.from_ndarray(bgra, format="bgra")
                if hasattr(buffer, "release"):
                    buffer.release()
                vframe = vframe.reformat(format="nv12")     # swscale, on the CPU
                ready = _qpc_now()
            send(vframe, present, captured, ready, index)
        wall = time.monotonic() - start
        cpu = _process_cpu_seconds() - cpu0
        for packet in ctx.encode(None):                 # flush: not timed
            packets.append(packet)
            flushed += 1
        log.refresh()
        source_fps = (max(log.frames, default=0) - first_present) / wall
    finally:
        converter = None
        if memory is not None:
            memory.close()
        camera.release()

    return _judge(
        encoder, sent, out_qpc, packets, references, log, freq, height, wall, cpu,
        {"path": path, "encoder": encoder, "mode": mode, "nv12_output": nv12_output,
         "pipeline_drops": pipeline_drops, "width": width, "height": height,
         "flushed_packets": flushed, "source_fps": source_fps})


def run_prototype(path, encoder, seconds, log, hz, mode, output, verify=False):
    """One run of a native prototype, judged like the others."""
    import subprocess
    import tempfile

    import av

    if path == "vpl":
        options = ["--depth", "1" if mode == "reuse" else "2", *VPL_OUTPUTS[output]]
    elif path == "mf":
        options = MF_OUTPUTS[output]
    elif mode == "reuse":
        options = ["--input", "bgra" if output == "bgra" else "nv12"]
    else:
        raise ValueError("the NVENC prototype holds one frame at a time: --mode reuse")
    codec = encoder.split("_")[0]
    with tempfile.TemporaryDirectory(prefix="encode-") as folder:
        stream, times = Path(folder) / "run.bin", Path(folder) / "run.json"
        log.refresh()
        first_present, start = max(log.frames, default=0), time.monotonic()
        done = subprocess.run(
            [str(PROTOTYPES / f"{path}_encode.exe"), "--seconds", str(seconds),
             "--fps", str(hz), "--codec", codec,
             "--bitrate", str(BITRATE), *options, "--out", str(stream), "--times", str(times),
             *(["--verify", str(Path(folder) / "nv12")] if verify else [])],
            capture_output=True, text=True, timeout=seconds + 30)
        if done.returncode:
            raise RuntimeError(f"{path}_encode: {done.stderr.strip()[-400:]}")
        elapsed = time.monotonic() - start
        log.refresh()
        source_fps = (max(log.frames, default=0) - first_present) / elapsed
        run, data = json.loads(times.read_text()), stream.read_bytes()
        width, height = run["width"], run["height"]
        references = {}
        if verify:
            for file in (Path(folder) / "nv12").glob("frame_*.nv12"):
                references[int(file.stem.split("_")[1])] = np.fromfile(
                    file, np.uint8)[:width * height].reshape(height, width)
    if run["error"] or run["failure"]:
        raise RuntimeError(f"{path}_encode: {run['error'] or run['failure']}")
    if path == "mf":            # its packets carry their time, in 100 ns, not a number
        run["packets"] = [(round(at * hz / 1e7), out, size) for at, out, size in run["packets"]]
    packets, at = [], 0
    for pts, _out, size in run["packets"]:
        packet = av.Packet(data[at:at + size])
        packet.pts, packet.time_base = pts, Fraction(1, hz)
        packets.append(packet)
        at += size
    result = _judge(
        encoder, {row[0]: tuple(row[1:]) for row in run["frames"]},
        {pts: out for pts, out, _size in run["packets"]}, packets, references, log,
        run["qpc_frequency"], height, run["wall_s"], run["cpu_s"],
        {"path": path, "encoder": encoder, "mode": mode, "nv12_output": output,
         "pipeline_drops": 0, "width": width, "height": height, "flushed_packets": 0,
         "source_fps": source_fps})
    result["applied"] = run["applied"]
    return result


def run_encoder(encoder, seconds, log, hz, mode, output, verify=False):
    """rapidshot.Encoder. It converts and encodes in one call, so the time of both is
    in the encode column."""
    import av
    import rapidshot
    from rapidshot.frame import _qpc_freq, _qpc_now

    if mode != "reuse":
        raise ValueError("rapidshot.Encoder holds one frame at a time: --mode reuse")
    camera = rapidshot.create(output_color="BGRA")
    width, height = camera.width, camera.height
    sent, out_qpc, references, results, reader = {}, {}, {}, [], None
    try:
        with rapidshot.Encoder(encoder.split("_")[0], bitrate=BITRATE, fps=hz,
                               keyframe_interval=None) as encode:
            while not encode.packets:               # which opens it
                frame = camera.grab_frame()
                if frame is not None:
                    with frame:
                        encode.encode(frame)
                        if verify:
                            reader = rapidshot.GpuConverter(
                                frame, (width, height), pixel_format="nv12")
            encode.request_keyframe()               # the stream that is judged starts here
            log.refresh()
            first_present, cpu0 = max(log.frames, default=0), _process_cpu_seconds()
            start = time.monotonic()
            while time.monotonic() < start + seconds:
                frame = camera.grab_frame()
                if frame is None:
                    continue
                captured, pts = _qpc_now(), len(results)
                present, check = frame.timestamp_qpc, verify and pts % PSNR_EVERY == 0
                with frame:
                    packet = encode.encode(frame, release=output == "release" and not check)
                    out_qpc[pts] = _qpc_now()
                    sent[pts] = (present, captured, captured, captured)
                    if check:
                        references[pts] = reader.process(frame).numpy().reshape(
                            -1, width)[:height].copy()
                results.append(packet)
            wall, cpu = time.monotonic() - start, _process_cpu_seconds() - cpu0
        log.refresh()
        source_fps = (max(log.frames, default=0) - first_present) / wall
    finally:
        reader = None
        camera.release()
    packets = []
    for pts, result in enumerate(results):
        packet = av.Packet(result.data)
        packet.pts, packet.time_base = pts, Fraction(1, hz)
        packets.append(packet)
    return _judge(
        encoder, sent, out_qpc, packets, references, log, _qpc_freq(), height, wall, cpu,
        {"path": "encoder", "encoder": encoder, "mode": mode, "nv12_output": output,
         "pipeline_drops": 0, "width": width, "height": height, "flushed_packets": 0,
         "source_fps": source_fps})


def run_shared(encoder, seconds, log, hz, mode, output):
    """bus.encode(), alone or beside a consumer that takes every frame as a 640x640
    tensor. The bus captures and converts by itself, so all is in the encode column."""
    import threading
    import av
    import rapidshot
    from rapidshot.frame import _qpc_freq, _qpc_now

    camera = rapidshot.create(output_color="BGRA")
    width, height = camera.width, camera.height
    sent, out_qpc, results, tensors = {}, {}, [], None
    try:
        with camera.share() as bus:
            if output == "bus+detector":
                tensors = bus.tensors((640, 640), dtype="float16", fit="letterbox")
                threading.Thread(target=lambda: [None for _ in tensors], daemon=True).start()
            video = bus.encode(encoder.split("_")[0], bitrate=BITRATE, fps=hz, keyframe_interval=None)
            video.latest(5)                         # which opens it
            video.request_keyframe()                # the stream that is judged starts here
            log.refresh()
            first_present, cpu0 = max(log.frames, default=0), _process_cpu_seconds()
            taken = tensors.stats["frames_consumed"] if tensors else 0
            start = time.monotonic()
            while time.monotonic() < start + seconds:
                packet = video.latest(0.1)
                if packet is None:
                    continue
                out_qpc[len(results)] = _qpc_now()
                present = round(packet.timestamp * _qpc_freq())
                sent[len(results)] = (present,) * 4
                results.append(packet)
            wall, cpu = time.monotonic() - start, _process_cpu_seconds() - cpu0
            taken = tensors.stats["frames_consumed"] - taken if tensors else 0
        log.refresh()
        source_fps = (max(log.frames, default=0) - first_present) / wall
    finally:
        camera.release()
    packets = []
    for pts, result in enumerate(results):
        packet = av.Packet(result.data)
        packet.pts, packet.time_base = pts, Fraction(1, hz)
        packets.append(packet)
    return _judge(
        encoder, sent, out_qpc, packets, {}, log, _qpc_freq(), height, wall, cpu,
        {"path": "encoder", "encoder": encoder, "mode": mode, "nv12_output": output,
         "pipeline_drops": 0, "width": width, "height": height, "flushed_packets": 0,
         "source_fps": source_fps, "detector_fps": taken / wall})


def _judge(encoder, sent, out_qpc, packets, references, log, freq, height, wall, cpu, facts):
    """Decode the stream, find every frame's ID in it, and work out the times."""
    import av

    # ---- verification, outside the timed loop -------------------------------
    decoder = av.CodecContext.create(_decoder_for(encoder), "r")
    decoded = []
    for packet in packets:
        decoded.extend(decoder.decode(packet))
    decoded.extend(decoder.decode(None))
    by_pts = {}
    for index, picture in enumerate(decoded):
        key = picture.pts if picture.pts is not None else index
        by_pts[key] = picture

    latencies, psnrs, marker_ids = [], [], []
    undecodable = order_errors = identity_errors = identity_checked = 0
    for p in sorted(sent):
        picture = by_pts.get(p)
        if picture is None:
            continue
        luma = picture.to_ndarray(format="nv12")[:height]
        if p in references:
            mse = float(np.mean((luma.astype(np.float64) - references[p]) ** 2))
            psnrs.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
            # The decoded picture must be the frame that went in as this pts.
            given, got = decode_marker_luma(references[p]), decode_marker_luma(luma)
            if given is not None and got is not None:
                identity_checked += 1
                identity_errors += given != got
        if p not in out_qpc:
            continue                                     # came out in the flush
        frame_id = decode_marker_luma(luma)
        if frame_id is None:
            undecodable += 1
            continue
        if marker_ids and frame_id < marker_ids[-1]:
            order_errors += 1
        marker_ids.append(frame_id)
        row = log.frames.get(frame_id)
        if row is not None:
            latencies.append((out_qpc[p] - row["qpc_before"]) * 1000.0 / freq)

    def ms(a, b):
        return [(b_ - a_) * 1000.0 / freq for a_, b_ in zip(a, b)]

    stages = [sent[p] for p in sorted(sent) if p in out_qpc]
    # Windows' LastPresentTime; 0 where the backend reported none.
    present_to_capture = [(s[1] - s[0]) * 1000.0 / freq for s in stages if s[0]]
    capture_to_ready = ms([s[1] for s in stages], [s[2] for s in stages])
    encode = [(out_qpc[p] - sent[p][3]) * 1000.0 / freq for p in sorted(sent) if p in out_qpc]
    frames = len(sent)
    total_bytes = sum(packet.size for packet in packets)

    def pct(values, q):
        if not values:
            return None
        values = sorted(values)
        return values[min(len(values) - 1, int(q * len(values)))]

    return {
        **facts,
        "frames": frames, "fps": frames / wall,
        "latency_ms_p50": pct(latencies, .5), "latency_ms_p95": pct(latencies, .95),
        "latency_ms_max": max(latencies) if latencies else None,
        "present_to_capture_ms_p50": pct(present_to_capture, .5),
        "capture_to_nv12_ms_p50": pct(capture_to_ready, .5),
        "encode_ms_p50": pct(encode, .5), "encode_ms_p95": pct(encode, .95),
        "cpu_ms_per_frame": cpu * 1000.0 / frames if frames else None,
        "mbps": total_bytes * 8 / wall / 1e6,
        "psnr_db_median": statistics.median(psnrs) if psnrs else None,
        "psnr_db_min": min(psnrs) if psnrs else None,
        "decoded_frames": len(decoded), "timed_frames_identified": len(latencies),
        "undecodable_markers": undecodable, "order_errors": order_errors,
        "identity_checked": identity_checked, "identity_errors": identity_errors,
    }


# --------------------------------------------------------------------------
# Runner and report
# --------------------------------------------------------------------------

METRICS = ("fps", "latency_ms_p50", "latency_ms_p95", "latency_ms_max",
           "present_to_capture_ms_p50", "capture_to_nv12_ms_p50",
           "encode_ms_p50", "encode_ms_p95", "cpu_ms_per_frame", "mbps",
           "psnr_db_median", "psnr_db_min", "undecodable_markers",
           "order_errors", "source_fps", "timed_frames_identified",
           "identity_checked", "identity_errors", "pipeline_drops")


def _page(width, height, step):
    """A page of small text for latency_source.exe to show, as its scene arguments."""
    import tempfile

    from PIL import Image, ImageDraw, ImageFont

    tall = 2 * height
    image = Image.new("RGB", (width, tall), "white")
    draw, words = ImageDraw.Draw(image), random.Random(5)
    fonts = [ImageFont.truetype(f"C:/Windows/Fonts/{name}", 15)
             for name in ("segoeui.ttf", "consola.ttf")]
    for column in range(3):
        left = column * width // 3
        if column == 2:
            draw.rectangle((left, 0, width, tall), fill=(30, 34, 42))
        for y in range(24, tall - 20, 22):
            line = " ".join("".join(words.choices("abcdefghijklmnoprstuvwxyz0123456789", k=words.randint(2, 9)))
                            for _ in range(words.randint(3, 11)))
            ink = words.choice([(224, 108, 117), (152, 195, 121), (220, 223, 228)]) \
                if column == 2 else words.choice([(0, 0, 0), (0, 0, 0), (60, 60, 60), (0, 80, 190)])
            draw.text((left + 14, y), line, fill=ink, font=fonts[column % 2])
    path = Path(tempfile.gettempdir()) / f"encode-page-{width}x{tall}.bgra"
    # Always the same picture, and another run may be reading it.
    if not path.exists() or path.stat().st_size != width * tall * 4:
        path.write_bytes(image.convert("RGBA").tobytes("raw", "BGRA"))
    return str(path), str(width), str(tall), "0", str(step)


def aggregate(runs):
    out = {"path": runs[0]["path"], "encoder": runs[0]["encoder"], "mode": runs[0]["mode"],
           "nv12_output": runs[0].get("nv12_output", "buffer"),
           "runs": len(runs), "range": {}}
    for key in METRICS:
        values = [r[key] for r in runs if r.get(key) is not None]
        out[key] = statistics.median(values) if values else None
        out["range"][key] = (min(values), max(values)) if values else None
    return out


def _cell(row, key, digits=1):
    value, bounds = row[key], row["range"].get(key)
    if value is None:
        return "-"
    text = f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    if bounds and bounds[0] != bounds[1]:
        lo, hi = bounds
        text += f" ({lo:.{digits}f}-{hi:.{digits}f})"
    return text


def report(rows, meta):
    lines = [
        f"# Screen to encoded packet, {meta['width']}x{meta['height']} @ {meta['hz']} Hz",
        "",
        f"Each case ran {meta['repeats']} times for {meta['seconds']:g} s, in rounds "
        f"of every case once, each round shuffled (seed {meta['seed']}). "
        "Medians, with the min-max range in brackets where runs differed. Latency is from the test source's Present() "
        "to the packet in hand, for frames identified by decoding the stream. "
        f"{BITRATE / 1e6:g} Mbps, no B-frames.",
        "",
        "| path | mode | encoder | fps | latency p50 ms | latency p95 ms | present->capture ms "
        "| capture->NV12 ms | encode p50 / p95 ms | CPU ms/frame | Mbps | PSNR median / min dB | frames replaced unencoded |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(rows, key=lambda r: (r["latency_ms_p50"] is None, r["latency_ms_p50"] or 0)):
        lines.append(
            f"| {r['path']}{'/' + r['nv12_output'] if r['path'] != 'cpu-bgra' else ''} | {r['mode']} | `{r['encoder']}` | {_cell(r, 'fps')} "
            f"| {_cell(r, 'latency_ms_p50')} | {_cell(r, 'latency_ms_p95')} "
            f"| {_cell(r, 'present_to_capture_ms_p50')} | {_cell(r, 'capture_to_nv12_ms_p50')} "
            f"| {_cell(r, 'encode_ms_p50')} / {_cell(r, 'encode_ms_p95')} "
            f"| {_cell(r, 'cpu_ms_per_frame')} | {_cell(r, 'mbps')} "
            f"| {_cell(r, 'psnr_db_median')} / {_cell(r, 'psnr_db_min')} "
            f"| {_cell(r, 'pipeline_drops', 0) if r['mode'] == 'pipelined' else '-'} |")
    problems = [f"- {r['path']} {r['mode']} `{r['encoder']}`: {r['undecodable_markers']} undecodable "
                f"markers, {r['order_errors']} out of order, {r['identity_errors']} of "
                f"{r['identity_checked']} checked frames not the frame sent"
                for r in rows if (r["undecodable_markers"] or 0) or (r["order_errors"] or 0)
                or (r["identity_errors"] or 0)]
    checked = sum(int(r["identity_checked"] or 0) for r in rows)
    lines += ["", (f"Verification: every timed frame's ID was read back from the decoded "
                   f"stream, in order, and {checked} sampled frames (medians, summed "
                   "over cases) were each the frame sent.") if not problems else
              "Verification problems (medians):\n" + "\n".join(problems)]
    if meta["unhealthy"]:
        lines += ["", "**Not trustworthy: the test source fell below 90% of its rate in:**",
                  *[f"- {u}" for u in meta["unhealthy"]]]
    if meta["failed"]:
        lines += ["", "Cases that could not run:", *[f"- {f}" for f in meta["failed"]]]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--encoder", choices=sorted(ENCODERS), action="append")
    parser.add_argument("--path", choices=PATHS, action="append")
    parser.add_argument("--nv12-output", choices=("buffer", "texture", "frame", "bgra"), action="append",
                        help="GpuConverter output for gpu-nv12, or how gpu-cuda crosses "
                             "(buffer, frame); default buffer")
    parser.add_argument("--mode", choices=MODES, action="append",
                        help="GPU paths' handoff: sync (step 1), reuse, pipelined; default sync")
    parser.add_argument("--vpl-power", choices=VPL_OUTPUTS, action="append",
                        help="vpl: which encoder engine; default the driver's choice")
    parser.add_argument("--verify", action="store_true",
                        help="vpl, nvenc, mf, encoder: read back every 10th input for PSNR; "
                             "its times do not count")
    parser.add_argument("--case", action="append", metavar="PATH/OUTPUT/MODE/ENCODER",
                        help="exactly these cases, instead of every combination")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--picture", choices=("motion", "page", "scroll"), default="motion",
                        help="what is on the screen: coloured motion, or a page of text (needs "
                             "Pillow), still or scrolling")
    parser.add_argument("--bitrate", type=int, default=BITRATE, help="bits a second")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    globals()["BITRATE"] = args.bitrate

    from rapidshot.planner import _Source
    from rapidshot.util.pixel_age import PresentLog
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from freshness_policies import _primary_mode

    width, height, hz = _primary_mode()
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
    modes = args.mode or ["sync"]
    outputs = args.nv12_output or ["buffer"]
    takes = {"gpu-nv12": ("buffer", "texture"), "gpu-cuda": ("buffer", "frame"),
             "vpl": VPL_OUTPUTS, "mf": MF_OUTPUTS, "nvenc": ("texture", "bgra"), "encoder": ("release", "held", "bus", "bus+detector"),
             "cpu-bgra": ("buffer",)}
    cases = [(p, e, m, o) for p in (args.path or PATHS) for e in (args.encoder or ENCODERS)
             for m in modes if m == "sync" or p in GPU_PATHS
             if p not in NEEDS or (m != "sync" and e.endswith(NEEDS[p]))
             for o in ((args.vpl_power or ["texture"]) if p == "vpl"
                       else ["release"] if p == "encoder"
                       else ["tuned"] if p == "mf"
                       else outputs if p in GPU_PATHS else ["buffer"]) if o in takes[p]]
    if args.case:
        cases = [(p, e, m, o) for p, o, m, e in (c.split("/") for c in args.case)]
        for p, e, m, o in cases:
            if p not in PATHS or m not in MODES or e not in ENCODERS or o not in takes[p]:
                parser.error(f"no such case: {p}/{o}/{m}/{e}")
    # Every round holds every case once, in its own order, so two cases can be
    # compared round by round and a slow change of the machine cancels out.
    shuffler, jobs = random.Random(seed), []
    for r in range(args.repeats):
        jobs += [(*case, r) for case in shuffler.sample(cases, len(cases))]
    print(f"{len(jobs)} runs, {width}x{height} @ {hz} Hz, seed {seed}",
          file=sys.stderr, flush=True)

    import logging

    import av.logging
    libav = []

    class _Keep(logging.Handler):
        def emit(self, record):
            libav.append(record.getMessage())

    av.logging.set_level(av.logging.VERBOSE)
    logging.getLogger("libav").addHandler(_Keep())
    logging.getLogger("libav").setLevel(logging.DEBUG)
    logging.getLogger("libav").propagate = False

    runs, failed, unhealthy = {}, [], []
    scene = _page(width, height, 0 if args.picture == "page" else 3) \
        if args.picture != "motion" else ()
    source = _Source(width, height, hz, scene)
    log = PresentLog(source.log_path, source.frequency)
    try:
        for index, (path, encoder, mode, output, repeat) in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}] {path}/{output} {mode} {encoder} (run {repeat + 1})",
                  file=sys.stderr, flush=True)
            libav.clear()
            try:
                if path in ("vpl", "nvenc", "mf"):
                    result = run_prototype(path, encoder, args.seconds, log, hz, mode, output,
                                           args.verify)
                elif path == "encoder":
                    result = (run_shared(encoder, args.seconds, log, hz, mode, output)
                              if output.startswith("bus") else
                              run_encoder(encoder, args.seconds, log, hz, mode, output, args.verify))
                else:
                    result = run_case(path, encoder, args.seconds, log, hz, mode, output)
            except Exception as exc:  # noqa: BLE001 - a refusing encoder is a result
                # Keep FFmpeg's own account of it: h264_mf failed its first
                # open in a process 2 times in about 30 while this was
                # written, and did not reproduce in 5 fresh processes.
                evidence = [m for m in libav if "MFT" in m or "activate" in m
                            or "rror" in m or "ail" in m][-12:]
                failed.append(f"run {index} {path} {mode} {encoder}: {type(exc).__name__}: {exc}"
                              + "".join(f"\n  - libav: {m.strip()}" for m in evidence))
                print("FAILED " + failed[-1], file=sys.stderr, flush=True)
                continue
            result.update(run=repeat + 1, order=index)
            if result["source_fps"] < 0.9 * hz:
                unhealthy.append(f"run {index} ({path} {mode} {encoder}): source "
                                 f"{result['source_fps']:.1f} fps of {hz}")
                print("WARNING " + unhealthy[-1], file=sys.stderr, flush=True)
            runs.setdefault((path, encoder, mode, output), []).append(result)
            gc.collect()
            time.sleep(args.pause)
    finally:
        log.close()
        source.close()

    rows = [aggregate(rs) for rs in runs.values()]
    meta = {"width": width, "height": height, "hz": hz, "seconds": args.seconds,
            "repeats": args.repeats, "seed": seed, "unhealthy": unhealthy,
            "failed": failed}
    print(report(rows, meta))
    if args.json:
        args.json.write_text(json.dumps({
            **meta, "encoders": ENCODERS, "bitrate": BITRATE, "medians": rows,
            "runs": {f"{p}|{e}|{m}|{o}": r for (p, e, m, o), r in runs.items()},
        }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
