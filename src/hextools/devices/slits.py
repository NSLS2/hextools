"""Slit device for the photon delivery system."""

from enum import StrEnum

from ophyd_async.core import (
    AsyncMovable,
    StandardReadable,
    WatchableAsyncStatus,
    derived_signal_r,
    forward_watcher_updates,
)
from ophyd_async.core import StandardReadableFormat as Format
from ophyd_async.epics.core import EpicsDevice
from ophyd_async.epics.motor import Motor as AsyncEpicsMotor

from hextools.bl_constants import fetch_beamline_constants


class SlitAperture(StrEnum):
    """Apertures of front-end Slit1; the values are what the GUI offers."""

    FULLY_OPEN = "Fully open (24 x 4.55 mm)"
    LARGE = "Large (7.13 x 3.56 mm)"
    FULLY_CLOSED = "Fully closed"
    SMALL = "Small (3.56 x 3.56 mm)"
    PINHOLE = "Pinhole (0.89 mm)"


class FrontEndSlit(StandardReadable, EpicsDevice, AsyncMovable[SlitAperture]):
    """A front-end slit whose aperture is chosen by moving its Y axis.

    Parameters
    ----------
    prefix : str
        Axis PV prefix, e.g. ``"FE:C27A-OP{Slt:1-Ax:Y}"``; the motor record is
        ``<prefix>Mtr``.
    name : str
        Device name.
    """

    def __init__(self, prefix: str, name: str = ""):
        self._settings = {
            SlitAperture[k.upper()]: v
            for k, v in fetch_beamline_constants("fe_aperture").items()
        }
        with self.add_children_as_readables():
            self.y = AsyncEpicsMotor(prefix + "Mtr")
        with self.add_children_as_readables(Format.CONFIG_SIGNAL):
            self.aperture = derived_signal_r(self._aperture, y=self.y.user_readback)
            self.in_position = derived_signal_r(
                self._in_position, y=self.y.user_readback, aperture=self.aperture
            )
        super().__init__(name=name)

    def _aperture(self, y: float) -> str:
        return min(self._settings, key=lambda a: abs(self._settings[a] - y)).value

    def _in_position(self, y: float, aperture: str) -> bool:
        return abs(y - self._settings[SlitAperture(aperture)]) < 1e-2

    @WatchableAsyncStatus.wrap
    async def set(self, value: SlitAperture):
        """Move Y to the position of an aperture.

        Parameters
        ----------
        value : SlitAperture
            The aperture, or its value as a string.
        """
        if value not in self._settings:
            raise ValueError(
                f"Aperture setting not found for {value}, "
                f"available settings: {list(self._settings.keys())}"
            )
        move_status = self.y.set(self._settings[value])
        async for update in forward_watcher_updates(
            [move_status], self.name, combine=False
        ):
            yield update

    async def stop(self, success: bool = False):
        """Stop Y, so pausing or aborting the RunEngine stops a move."""
        await self.y.stop(success=success)
