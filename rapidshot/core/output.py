import ctypes
import logging
from typing import Tuple
from dataclasses import dataclass, field
import comtypes  # type: ignore[import-untyped]
from rapidshot._libs.d3d11 import *
from rapidshot._libs.dxgi import *
from rapidshot.util import dpi
from rapidshot.util.io import enum_dxgi_adapters, enum_dxgi_outputs

logger = logging.getLogger(__name__)


def _read_desc(output) -> DXGI_OUTPUT_DESC:
    """A DXGI output's description, in real pixels whatever this program's DPI awareness."""
    desc = DXGI_OUTPUT_DESC()
    with dpi.PerMonitorDpiForThisThread():
        output.GetDesc(ctypes.byref(desc))
        # This one is documented to answer in the units of the calling thread.
        bounds = dpi.monitor_bounds(desc.Monitor)
    if bounds is not None:
        desc.DesktopCoordinates = wintypes.RECT(*bounds)
    return desc


@dataclass
class Output:
    output: ctypes.POINTER(IDXGIOutput1)
    rotation_mapping: tuple = (0, 0, 90, 180, 270)
    desc: DXGI_OUTPUT_DESC = None
    #: False once reconnect() has looked for this display and not found it.
    connected: bool = field(default=True, compare=False)

    def __post_init__(self):
        dpi.settle_process_awareness()
        self.update_desc()

    def update_desc(self):
        self.desc = _read_desc(self.output)

    def reconnect(self) -> bool:
        """Look this display up again, by device name. False if it is not there.

        A DXGI output describes the desktop as it was when it was enumerated.
        One held across a monitor being unplugged and plugged back in goes on
        describing the old one, so recovery asks a new factory.
        """
        try:
            for adapter in enum_dxgi_adapters():
                for candidate in enum_dxgi_outputs(adapter):
                    desc = _read_desc(candidate)
                    if desc.DeviceName == self.devicename and desc.AttachedToDesktop:
                        self.output, self.desc, self.connected = candidate, desc, True
                        return True
        except (comtypes.COMError, OSError) as e:
            # Not knowing is not the same as not there: keep what we have.
            logger.warning(f"Could not enumerate displays to find {self.devicename}: {e}")
            return True
        self.connected = False
        return False

    @property
    def hmonitor(self) -> wintypes.HMONITOR:
        return self.desc.Monitor

    @property
    def devicename(self) -> str:
        return self.desc.DeviceName

    @property
    def resolution(self) -> Tuple[int, int]:
        return (
            (self.desc.DesktopCoordinates.right - self.desc.DesktopCoordinates.left),
            (self.desc.DesktopCoordinates.bottom - self.desc.DesktopCoordinates.top),
        )

    def screen_origin(self) -> Tuple[int, int]:
        """Desktop position of this display's upper left corner."""
        bounds = self.desc.DesktopCoordinates
        return bounds.left, bounds.top

    @property
    def surface_size(self) -> Tuple[int, int]:
        if self.rotation_angle in (90, 270):
            return self.resolution[1], self.resolution[0]
        else:
            return self.resolution

    @property
    def attached_to_desktop(self) -> bool:
        return bool(self.desc.AttachedToDesktop)

    @property
    def rotation_angle(self) -> int:
        return self.rotation_mapping[self.desc.Rotation]

    def __repr__(self) -> str:
        return "<{} Name:{} Resolution:{} Rotation:{}>".format(
            self.__class__.__name__,
            self.devicename,
            self.resolution,
            self.rotation_angle,
        )