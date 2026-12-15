"""areaDetector plugins that ophyd-async doesn't provide.

To be removed once ophyd-async provides support for the PVA plugin.
"""

from typing import Annotated as A

import numpy as np
from ophyd_async.core import SignalR, default_mock_class, set_mock_value
from ophyd_async.epics.adcore import NDPluginBaseIO
from ophyd_async.epics.core import PvSuffix, epics_signal_r

from hextools.devices.mocks import PluginMock


class NDPluginPvaIO(NDPluginBaseIO):
    """areaDetector's PVA plugin, which serves the arrays it gets as an NTNDArray.

    Mirrors ADCore/db/NDPva.template. ``image`` is the NTNDArray PV, always read
    over PV Access, whatever protocol ``prefix`` names.

    Parameters
    ----------
    prefix : str
        The plugin's PV prefix, e.g. ``"XF:27ID1-BI{Kinetix-Det:1}Pva1:"``.
    name : str, optional
        Device name.
    image_suffix : str, optional
        Suffix of the NTNDArray PV, after ``prefix``.
    """

    pv_name: A[SignalR[str], PvSuffix("PvName_RBV")]

    def __init__(self, prefix: str = "", name: str = "", image_suffix: str = "Image"):
        pv_prefix = prefix.split("://", 1)[-1]
        self.image = epics_signal_r(np.ndarray, f"pva://{pv_prefix}{image_suffix}")
        super().__init__(prefix, name=name)


class PvaPluginMock(PluginMock[NDPluginPvaIO]):
    """Mock of a PVA plugin, serving what it takes as its ``image``.

    It passes nothing on.
    """

    async def process(self, frame: np.ndarray) -> None:
        set_mock_value(self.device.image, frame)


default_mock_class(PvaPluginMock)(NDPluginPvaIO)
