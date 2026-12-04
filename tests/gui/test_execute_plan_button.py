import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

import bluesky.plan_stubs as bps  # noqa: E402
from ophyd_async.sim import SimMotor  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui import _ipython  # noqa: E402
from hextools.gui.execute_plan_button import QtExecutePlanButton  # noqa: E402
from hextools.gui.run_engine_clients import (  # noqa: E402
    DeviceName,
    InProcessRunEngineClient,
)


def park(motor, position: float = 0.0, *, fast: bool = False):
    """Move the motor to its parking position."""
    yield from bps.mv(motor, position)


def test_click_runs_the_plan_with_its_arguments(RE, monkeypatch):
    app = QApplication.instance() or QApplication([])
    motor = SimMotor(name="motor")
    client = InProcessRunEngineClient({"park": park, "motor": motor, "RE": RE})
    commands: list[str] = []
    monkeypatch.setattr(_ipython, "run_in_ipython", commands.append)
    button = QtExecutePlanButton(
        client, "park", [DeviceName("motor"), 2.5], {"fast": True}
    )
    try:
        assert button.text() == "park"
        assert button.toolTip() == "Move the motor to its parking position."
        assert button.isEnabled()
        button.click()
        assert not button.isEnabled()  # until the plan has run
        app.processEvents()
        assert commands == ["RE(park(motor, 2.5, fast=True))"]
        assert button.isEnabled()
    finally:
        button.close()


def test_plan_name_must_be_a_name(RE):
    _app = QApplication.instance() or QApplication([])
    client = InProcessRunEngineClient({"RE": RE})
    with pytest.raises(ValueError):
        QtExecutePlanButton(client, "park(); import os", label="Park")
