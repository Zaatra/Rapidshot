"""Every error has one base and says what to do, and whoever caught it in 2.12 still does."""
import ast
import builtins
import importlib
import pathlib

import pytest

pytest.importorskip("comtypes")

import rapidshot  # noqa: E402
from rapidshot import native  # noqa: E402
from rapidshot.util import errors  # noqa: E402
from rapidshot.util.errors import (  # noqa: E402
    MisuseError, RapidshotError, RapidShotDeviceError, SourceGoneError, TryAgainError, UnavailableError,
)

GROUPS = (TryAgainError, SourceGoneError, UnavailableError, MisuseError)
PACKAGE = pathlib.Path(rapidshot.__file__).parent

#: The errors of 2.12: all they were, and the group they are in now.
OLD = {
    "rapidshot.RapidshotError": ("", None),
    "rapidshot.DeviceError": ("RapidshotError", UnavailableError),
    "rapidshot.HeadlessError": ("DeviceError RapidshotError", UnavailableError),
    "rapidshot.OutputError": ("RapidshotError", UnavailableError),
    "rapidshot.ConfigurationError": ("RapidshotError", MisuseError),
    "rapidshot.converter.CrossAdapterRequired": ("RuntimeError", UnavailableError),
    "rapidshot.encoder.EncoderUnavailable": ("RuntimeError", UnavailableError),
    "rapidshot.encoder.EncoderTimeout": ("RuntimeError", TryAgainError),      # newer, as its neighbour
    "rapidshot.capture._TileCaptureValueError": ("ValueError", UnavailableError),
    "rapidshot.memory_pool.PoolExhaustedError": ("RuntimeError", TryAgainError),
    "rapidshot.memory_pool.BufferReleasedError": ("RuntimeError", MisuseError),
    "rapidshot.frame.FrameReleasedError": ("RapidShotError", MisuseError),
    "rapidshot.frame.FrameQuarantinedError": ("RapidShotError", MisuseError),
    "rapidshot.util.errors.RapidShotError": ("", None),
    "rapidshot.util.errors.RapidShotDXGIError": ("RapidShotError", None),
    "rapidshot.util.errors.RapidShotReinitError": ("RapidShotDXGIError RapidShotError", TryAgainError),
    "rapidshot.util.errors.RapidShotDeviceError": ("RapidShotDXGIError RapidShotError", TryAgainError),
    "rapidshot.util.errors.RapidShotProtectedContentError": ("RapidShotDXGIError RapidShotError", UnavailableError),
    "rapidshot.util.errors.RapidShotSourceClosedError": ("RapidShotError", SourceGoneError),
    "rapidshot.util.errors.RapidShotConfigError": ("RapidShotError", None),
    "rapidshot.util.errors.RapidShotTimeoutError": ("RapidShotError", TryAgainError),
}
OLD_NAMES = {name.rpartition(".")[2] for name in OLD}


def find(name):
    module, _, name = name.rpartition(".")
    return getattr(importlib.import_module(module), name)


@pytest.mark.parametrize("name", OLD)
def test_an_old_error_is_all_it_was_and_no_other_old_one(name):
    """One that gained RuntimeError would be taken by another ``except`` than before."""
    parents, group = OLD[name]
    now = find(name)
    known = {c.__name__ for c in now.__mro__[1:] if c.__name__ in OLD_NAMES or hasattr(builtins, c.__name__)}
    known -= {"Exception", "BaseException", "object"}
    assert known - {"RapidshotError"} == set(parents.split()) - {"RapidshotError"}
    assert issubclass(now, RapidshotError)
    assert [g for g in GROUPS if issubclass(now, g)] == ([group] if group else [])
    assert str(now("what happened")) == "what happened"


def test_the_groups_are_exported_and_apart():
    for group in GROUPS:
        assert getattr(rapidshot, group.__name__) is group and group.__name__ in rapidshot.__all__
        assert group.__bases__ == (RapidshotError,)
    assert rapidshot.RapidshotError is errors.RapidshotError
    for value in vars(errors).values():
        if isinstance(value, type) and value not in GROUPS:
            assert sum(issubclass(value, group) for group in GROUPS) <= 1, value


# -- the rule, for all there is and all that will be -----------------------------

#: For wrong arguments, files and packages, and what Python itself expects.
BUILT_IN = {"ValueError", "TypeError", "ImportError", "AttributeError", "StopIteration", "StopAsyncIteration",
            "SystemExit"}
#: Seen by nobody: caught in this package, or a fault in it.
INSIDE = {
    "capture.py": {"AssertionError"},
    "memory_pool.py": {"NotImplementedError"},          # of a class to derive from
    "processor/base.py": {"NotImplementedError"},
    "recording.py": {"OSError", "FileExistsError"},     # the file
    "util/gpu_memory.py": {"OSError"},
    "util/io.py": {"COMError"},
    "util/pixel_age.py": {"OSError"},
    "util/timer.py": {"WinError"},
    "util/windows.py": {"OSError"},
    "core/device.py": {"COMError"},
    "core/duplicator.py": {"COMError"},
}


def raised():
    for path in sorted(PACKAGE.rglob("*.py")):
        where = path.relative_to(PACKAGE).as_posix()
        if where.startswith("_bench/"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                called = node.exc.func
                name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", "")
                yield where, node.lineno, name


def test_nothing_raises_a_plain_error():
    wrong, count = [], 0
    for where, line, name in raised():
        count += 1
        builtin = getattr(builtins, name, None)
        foreign = name in ("COMError", "WinError") or isinstance(builtin, type) and issubclass(builtin, BaseException)
        if foreign and name not in BUILT_IN | INSIDE.get(where, set()):
            wrong.append(f"{where}:{line} {name}")
    assert count > 300 and not wrong, "use a class of util/errors.py: " + ", ".join(wrong)


def test_every_error_class_has_the_one_base():
    for path in PACKAGE.rglob("*.py"):
        where = path.relative_to(PACKAGE)
        if where.parts[0] == "_bench":
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ClassDef) and node.bases:
                module = ".".join(("rapidshot", *where.with_suffix("").parts)).replace(".__init__", "")
                if module.endswith("__main__"):
                    continue
                made = getattr(importlib.import_module(module), node.name)
                if issubclass(made, Exception) and not issubclass(made, Warning):
                    assert issubclass(made, RapidshotError), made


# -- what the extension raises ------------------------------------------------------

class Lost(RuntimeError):
    pass


class OfAnotherPackage(RuntimeError):
    """As CuPy's are."""


@pytest.fixture
def extension(monkeypatch):
    class Extension:
        DeviceLost = Lost

    monkeypatch.setattr(native, "_ext", Extension)

    @native.raises_ours
    def call(error):
        raise error

    return call


def test_a_native_error_is_ours_and_what_it_was(extension):
    with pytest.raises(RapidshotError, match="^the driver said no$") as caught:
        extension(RuntimeError("the driver said no"))
    assert isinstance(caught.value, RuntimeError) and not isinstance(caught.value, GROUPS)
    assert caught.value.__suppress_context__ and caught.value.__cause__ is None, "the same message would be printed twice"
    with pytest.raises(TryAgainError, match="^gone$") as caught:
        extension(Lost("gone"))
    assert isinstance(caught.value, (RapidShotDeviceError)) and isinstance(caught.value, Lost)
    assert isinstance(caught.value, RuntimeError) and caught.value.hresult is None


def test_a_lost_gpu_is_let_go_of_with_its_error(extension):
    """Direct3D 12 gives no new device while anything of the lost one is alive, so the error,
    whose traceback holds the converter, must not wait for the garbage collector."""
    import gc
    import weakref

    class Converter:
        @native.raises_ours
        def process(self):
            raise Lost("gone")

    converter = Converter()
    gone = weakref.ref(converter)
    gc.disable()
    try:
        try:
            converter.process()
        except RapidShotDeviceError:
            pass
        del converter
        assert gone() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("why, group", [
    ("the input desktop cannot be opened", TryAgainError), ("the display is asleep", TryAgainError),
    ("this thread is attached to desktop 'a' but 'b' is receiving input", UnavailableError)])
def test_a_locked_pc_is_worth_another_try_and_a_service_is_not(monkeypatch, why, group):
    from types import SimpleNamespace

    from rapidshot.core import duplicator

    monkeypatch.setattr(duplicator, "describe_desktop_access", lambda: SimpleNamespace(blocked_reason=why))
    error = duplicator._desktop_refusal(duplicator.E_ACCESSDENIED)
    assert isinstance(error, group) and isinstance(error, errors.RapidShotConfigError)
    assert isinstance(duplicator._config_error("unsupported", hresult=-2005270524), UnavailableError)


@pytest.mark.parametrize("error", [
    ValueError("x"), OfAnotherPackage("x"), NotImplementedError("x"), rapidshot.PoolExhaustedError("x"),
    KeyboardInterrupt()])
def test_other_errors_pass_as_they_are(extension, error):
    with pytest.raises(type(error)) as caught:
        extension(error)
    assert caught.value is error


def test_without_the_extension(monkeypatch):
    monkeypatch.setattr(native, "_ext", None)
    with pytest.raises(UnavailableError) as caught:
        native.require()
    assert isinstance(caught.value, RuntimeError)


def test_an_old_extension_knows_no_lost_device(monkeypatch):
    monkeypatch.setattr(native, "_ext", object())

    @native.raises_ours
    def call():
        raise RuntimeError("x")

    with pytest.raises(errors.OperationFailedError):
        call()


# -- create() -------------------------------------------------------------------------

@pytest.mark.parametrize("error, group", [
    (errors.RapidShotSourceClosedError("it was closed"), SourceGoneError),
    (errors.RapidShotProtectedContentError("protected", hresult=5), UnavailableError),
    (errors.RapidShotReinitError("not now", hresult=5), TryAgainError),
])
def test_create_says_which_kind_of_failure(monkeypatch, error, group):
    """It made them all a RapidshotError and nothing else."""
    from test_sources import two_displays

    factory = two_displays(monkeypatch)[0]

    def refuse(**options):
        raise error

    monkeypatch.setattr(rapidshot, "ScreenCapture", refuse)
    with pytest.raises(group) as caught:
        factory.create(source=rapidshot.Monitor(0))
    assert caught.value is error


@pytest.mark.parametrize("error, kind", [
    (ValueError("wrong region"), rapidshot.ConfigurationError), (OSError("odd"), RapidshotError)])
def test_create_wraps_the_others(monkeypatch, error, kind):
    from test_sources import two_displays

    factory = two_displays(monkeypatch)[0]

    def refuse(**options):
        raise error

    monkeypatch.setattr(rapidshot, "ScreenCapture", refuse)
    with pytest.raises(RapidshotError, match=f"Failed to create ScreenCapture instance: {error}") as caught:
        factory.create(source=rapidshot.Monitor(0))
    assert type(caught.value) is kind and caught.value.__cause__ is error


# -- as a program sees them -------------------------------------------------------------

def test_a_released_camera_and_a_missing_window(pipeline):
    camera, *_ = pipeline(script=["frame"])
    camera.release()
    with pytest.raises(MisuseError) as caught:
        camera.record("never.rsrec")
    assert isinstance(caught.value, RuntimeError)
    with pytest.raises(TryAgainError) as caught:
        rapidshot.Window.find("no window has this title 8c1f")
    assert isinstance(caught.value, LookupError)


def test_capture_that_has_failed_for_good(replay):
    from _replay import Timeline

    camera, player = replay(Timeline(64, 64))
    player.start(tiles=True)
    player.play_to(50)
    before = camera.wait_for_change(after=None)
    camera._tile_stream.fail(errors.RapidShotSourceClosedError("the window was closed"))
    with pytest.raises(SourceGoneError, match="the window was closed"):
        camera.wait_for_change(after=before, timeout=5)
    before.release()
    camera.stop()


from _replay import pipeline, replay  # noqa: E402,F401
