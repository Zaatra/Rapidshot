"""A GPU path on a software adapter (WARP) says so, and the planner avoids it.

WARP is what Windows renders with when there is no GPU: a VM without GPU
passthrough, a server, a CI runner. It emulates GPU work on CPU threads.
Measured 2026-11-22 with the same conversions on one laptop's Intel UHD and on
WARP: a 640x640 FP16 tensor took 9.6 ms of CPU against about none, a 2560x1600
NV12 frame 322 ms of CPU against 0.8 ms. Nothing warned, and the planner
recommended GpuConverter there regardless.

The live test runs on whatever adapter captures: the hardware branch on a
developer machine, the software branch on a CI runner, whose only adapter is
WARP. The rest needs no display.
"""

import struct
import warnings
from types import SimpleNamespace

import pytest

rapidshot = pytest.importorskip("rapidshot")
from rapidshot import native, planner  # noqa: E402
from rapidshot import converter as converter_module  # noqa: E402
from rapidshot._libs.dxgi import DXGI_ADAPTER_FLAG_SOFTWARE  # noqa: E402
from rapidshot.util import topology  # noqa: E402


# --------------------------------------------------------------------------
# Live: whichever adapter this machine captures on
# --------------------------------------------------------------------------

@pytest.mark.skipif(not native.is_available() or rapidshot.GpuConverter is None,
                    reason="native extension not built")
def test_a_converter_warns_exactly_when_its_gpu_is_software():
    try:
        camera = rapidshot.create(output_color="BGRA")
    except Exception as exc:  # noqa: BLE001 - no capture on this machine
        pytest.skip(f"capture unavailable: {type(exc).__name__}: {exc}")
    try:
        frame = None
        for _ in range(600):
            frame = camera.grab_frame()
            if frame is not None:
                break
        if frame is None:
            pytest.skip("no frame captured -- the screen must be changing")
        software = bool(camera._device.desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
        with frame:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                converter = rapidshot.GpuConverter(frame, (64, 64), dtype="float16")
            converter.close()
    finally:
        camera.release()

    assert converter.on_software_gpu is software
    raised = [w for w in seen if issubclass(w.category, rapidshot.SoftwareGpuWarning)]
    assert len(raised) == (1 if software else 0), [str(w.message) for w in seen]
    if software:
        assert "grab()" in str(raised[0].message)


@pytest.mark.skipif(not native.is_available() or rapidshot.GpuConverter is None,
                    reason="native extension not built")
def test_the_warning_path_on_real_capture(monkeypatch):
    """The software branch on a machine with a GPU: DXGI is told this
    camera's own adapter is the software one, and a real converter must say
    so and warn -- the wiring the CI runner exercises for real."""
    try:
        camera = rapidshot.create(output_color="BGRA")
    except Exception as exc:  # noqa: BLE001 - no capture on this machine
        pytest.skip(f"capture unavailable: {type(exc).__name__}: {exc}")
    try:
        frame = None
        for _ in range(600):
            frame = camera.grab_frame()
            if frame is not None:
                break
        if frame is None:
            pytest.skip("no frame captured -- the screen must be changing")
        own = topology.luid_bytes(camera._device.desc.AdapterLuid)
        monkeypatch.setattr(topology, "software_adapter_luids", lambda: frozenset({own}))
        with frame:
            with pytest.warns(rapidshot.SoftwareGpuWarning, match="grab()"):
                converter = rapidshot.GpuConverter(frame, (64, 64), dtype="float16")
            assert converter.on_software_gpu is True
            converter.close()
    finally:
        camera.release()


# --------------------------------------------------------------------------
# The pieces, without a display
# --------------------------------------------------------------------------

def test_luid_bytes_match_what_the_native_converter_reports():
    """LowPart then HighPart, each 4 little-endian bytes, HighPart signed."""
    luid = SimpleNamespace(LowPart=0x15523, HighPart=-2)
    assert topology.luid_bytes(luid) == struct.pack("<Ii", 0x15523, -2)
    assert len(topology.luid_bytes(SimpleNamespace(LowPart=0, HighPart=0))) == 8


def test_dxgi_lists_its_software_adapter():
    """Windows lists WARP among the adapters on every machine with DXGI."""
    try:
        found = topology.software_adapter_luids()
    except Exception as exc:  # noqa: BLE001 - no DXGI at all
        pytest.skip(f"DXGI unavailable: {exc}")
    if not found:
        pytest.skip("DXGI listed no software adapter here")
    assert all(isinstance(luid, bytes) and len(luid) == 8 for luid in found)


def test_the_check_compares_the_converters_adapter_with_dxgis_list(monkeypatch):
    warp, hardware = b"W" * 8, b"H" * 8
    monkeypatch.setattr(topology, "software_adapter_luids", lambda: frozenset({warp}))
    assert converter_module._on_software_adapter(SimpleNamespace(adapter_luid=lambda: warp))
    assert not converter_module._on_software_adapter(
        SimpleNamespace(adapter_luid=lambda: hardware))


def test_an_extension_that_cannot_say_is_not_called_software(monkeypatch):
    monkeypatch.setattr(topology, "software_adapter_luids", lambda: frozenset({b"W" * 8}))

    def no_getter():
        raise AttributeError("adapter_luid")

    assert not converter_module._on_software_adapter(SimpleNamespace(adapter_luid=no_getter))


def _device(flags):
    return SimpleNamespace(desc=SimpleNamespace(Flags=flags))


def _plan():
    return planner.CapturePlan(source="Monitor()", backend="dxgi", candidates=[], measured={})


@pytest.mark.parametrize("consumer", ["torch", "cupy"])
def test_the_planner_preprocesses_on_the_cpu_on_a_software_adapter(consumer):
    plan = _plan()
    planner._describe_consumer(plan, consumer, _device(DXGI_ADAPTER_FLAG_SOFTWARE), (640, 640))
    assert plan.preprocessing.startswith("on the CPU: grab(), then to_nchw()")
    assert "GpuConverter would run emulated on the CPU" in plan.preprocessing
    assert any("software GPU" in reason for reason in plan.reasons)


def test_the_planner_is_unchanged_for_a_cpu_consumer_on_a_software_adapter():
    plan = _plan()
    planner._describe_consumer(plan, "numpy", _device(DXGI_ADAPTER_FLAG_SOFTWARE), None)
    assert plan.preprocessing.startswith("on the CPU: grab() converts colour")
    assert not plan.reasons


def test_the_planner_still_uses_the_gpu_on_a_hardware_adapter(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "cupy", None)   # CUDA unknown
    plan = _plan()
    planner._describe_consumer(plan, "torch", _device(0), (640, 640))
    assert "GpuConverter" in plan.preprocessing
    assert "software GPU" not in plan.preprocessing


def _topology(*adapters):
    return topology.classify([topology.AdapterInfo(index=i, description=d, is_software=s,
                                                   output_count=o)
                              for i, (d, s, o) in enumerate(adapters)])


@pytest.mark.parametrize("adapters, expected", [
    ((("Microsoft Basic Render Driver", True, 1),), True),                  # a VM, a CI runner
    ((("Intel(R) UHD Graphics", False, 1),
      ("Microsoft Basic Render Driver", True, 0)), False),                 # a PC: WARP is listed too
    ((("NVIDIA GeForce RTX 4060", False, 0),
      ("Microsoft Basic Render Driver", True, 0)), False),                 # no display at all
])
def test_diagnose_notes_a_display_driven_by_a_software_gpu(monkeypatch, adapters, expected):
    monkeypatch.setattr(topology, "probe_topology", lambda: _topology(*adapters))
    report = rapidshot.capabilities()
    assert report["capture"]["display_on_software_gpu"] is expected
    text = rapidshot.diagnose()
    assert ("driven by a software GPU" in text) is expected
