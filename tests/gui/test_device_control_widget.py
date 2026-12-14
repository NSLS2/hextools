import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from bluesky import RunEngine  # noqa: E402
from ophyd_async.core import (  # noqa: E402
    Array1D,
    StandardReadable,
    StandardReadableFormat,
    init_devices,
    soft_signal_r_and_setter,
    soft_signal_rw,
)
from ophyd_async.sim import SimMotor  # noqa: E402
from qtpy.QtWidgets import QApplication, QGroupBox, QWidget  # noqa: E402

from hextools.gui.device_control_widget import QtDeviceControlWidget  # noqa: E402
from hextools.gui.movable_control import QtMovableControl  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.signal_status import QtSignalStatus  # noqa: E402


class _Stage(StandardReadable):
    def __init__(self, name=""):
        with self.add_children_as_readables(StandardReadableFormat.HINTED_SIGNAL):
            self.position = soft_signal_rw(float)
        with self.add_children_as_readables(StandardReadableFormat.CONFIG_SIGNAL):
            self.temperature, _ = soft_signal_r_and_setter(float)
            self.trace = soft_signal_rw(Array1D[np.float64])
        # Neither hinted nor config: not shown.
        self.internal = soft_signal_rw(float)
        self.motor = SimMotor()
        super().__init__(name)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def client():
    RE = RunEngine()
    with init_devices(mock=True):
        stage = _Stage()
    return InProcessRunEngineClient({"RE": RE, "stage": stage})


def _rows(box: QGroupBox) -> dict[str, type]:
    """Each row directly in ``box``, by label, to its kind."""
    return {
        row.label_widget.text().rstrip(":"): type(row)
        for row in box.findChildren(QWidget)
        if isinstance(row, QtMovableControl | QtSignalStatus)
        and row.parent() is box
        and row.label_widget is not None
    }


def _box(widget: QtDeviceControlWidget, title: str) -> QGroupBox:
    (box,) = [b for b in widget.findChildren(QGroupBox) if b.title() == title]
    return box


def test_signals_get_controls_or_statuses_and_sub_devices_get_groups(app, client):
    widget = QtDeviceControlWidget("stage", client)
    try:
        stage = _box(widget, "stage")
        assert _rows(stage) == {
            "position": QtMovableControl,
            "temperature": QtSignalStatus,
            # An array can't be set from a field, so it's only shown.
            "trace": QtSignalStatus,
        }
        motor = _box(widget, "motor")
        assert motor.parent() is stage
        motor_rows = _rows(motor)
        # SimMotor hints its readback and configures its velocity.
        assert motor_rows["user_readback"] is QtSignalStatus
        assert motor_rows["velocity"] is QtMovableControl
        assert "user_setpoint" not in motor_rows
        assert len(widget.rows) == len(_rows(stage)) + len(motor_rows)
    finally:
        widget.close()
        app.processEvents()


def test_a_signal_is_shown_on_its_own(app, client):
    widget = QtDeviceControlWidget("stage.position", client)
    try:
        assert _rows(_box(widget, "position")) == {"position": QtMovableControl}
    finally:
        widget.close()
        app.processEvents()


def test_an_unknown_device_is_refused(app, client):
    with pytest.raises(KeyError):
        QtDeviceControlWidget("nothing", client)
