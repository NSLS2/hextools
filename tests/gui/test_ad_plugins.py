import os
from typing import Annotated as A

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from bluesky import RunEngine  # noqa: E402
from bluesky.run_engine import call_in_bluesky_event_loop  # noqa: E402
from ophyd_async.core import (  # noqa: E402
    Device,
    EnableDisable,
    SignalR,
    SignalRW,
    init_devices,
    set_mock_value,
)
from ophyd_async.epics.adcore import ADBaseIO, NDPluginBaseIO, NDProcessIO  # noqa: E402
from ophyd_async.epics.core import PvSuffix  # noqa: E402
from qtpy.QtWidgets import QApplication, QLabel  # noqa: E402

from hextools.gui.ad_plugins import (  # noqa: E402
    QtADPluginRow,
    QtADPluginsWidget,
    plugin_paths,
)
from hextools.gui.device_control_widget import QtDeviceControlWidget  # noqa: E402
from hextools.gui.movable_control import QtMovableControl  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.signal_status import QtSignalStatus  # noqa: E402


class _FullPluginIO(NDPluginBaseIO):
    """A plugin with the signals bluesky/ophyd-async#1546 adds."""

    plugin_type: A[SignalR[str], PvSuffix("PluginType_RBV")]
    blocking_callbacks: A[SignalRW[bool], PvSuffix.rbv("BlockingCallbacks")]
    dropped_arrays: A[SignalRW[int], PvSuffix.rbv("DroppedArrays")]
    queue_free: A[SignalR[int], PvSuffix("QueueFree")]


class _Detector(Device):
    def __init__(self, name: str = "") -> None:
        self.driver = ADBaseIO("DET:cam1:")
        self.stats = _FullPluginIO("DET:Stats1:")
        self.trans = NDPluginBaseIO("DET:Trans1:")
        self.proc = NDProcessIO("DET:Proc1:", tiff_suffix="TIFF:")
        super().__init__(name)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def RE():
    return RunEngine()


@pytest.fixture
def det(RE):
    with init_devices(mock=True):
        det = _Detector()
    set_mock_value(det.stats.plugin_type, "NDPluginStats")
    set_mock_value(det.stats.queue_free, 18)
    set_mock_value(det.stats.enable_callbacks, EnableDisable.ENABLE)
    return det


@pytest.fixture
def client(RE, det):
    return InProcessRunEngineClient({"RE": RE, "det": det})


def _text(status: QtSignalStatus) -> str:
    value = status.value_widget
    assert isinstance(value, QLabel)
    return value.text()


def _wait(app, condition):
    for _ in range(200):
        app.processEvents()
        if condition():
            return
        call_in_bluesky_event_loop(_noop())
    assert condition()


async def _noop():
    pass


def _count(det, value: int) -> None:
    """Set the plugin's array counter on the event loop, as the IOC's updates come."""

    async def set_it():
        set_mock_value(det.stats.array_counter, value)

    call_in_bluesky_event_loop(set_it())


def test_plugins_are_found_in_order_with_nested_ones_after_their_parent(client):
    assert plugin_paths(client.device_registry, "det") == [
        "det.stats",
        "det.trans",
        "det.proc",
        "det.proc.tiff",
    ]


def test_a_row_shows_each_column_and_dashes_the_signals_a_plugin_lacks(app, client):
    full = QtADPluginRow("det.stats", client)
    plain = QtADPluginRow("det.trans", client)
    try:
        _wait(
            app,
            lambda: (
                "NDPluginStats" in [_text(s) for s in full.findChildren(QtSignalStatus)]
            ),
        )
        texts = [_text(s) for s in full.findChildren(QtSignalStatus)]
        assert "D_STATS" in texts and "NDPluginStats" in texts and "18" in texts
        paths = {c.path for c in full.findChildren(QtMovableControl)}
        assert paths == {
            "det.stats.nd_array_port",
            "det.stats.enable_callbacks",
            "det.stats.blocking_callbacks",
        }
        dashes = [
            label.toolTip()
            for label in plain.findChildren(QLabel)
            if label.text() == "\u2014"
        ]
        assert dashes == [
            "det.trans has no plugin_type signal",
            "det.trans has no blocking_callbacks signal",
            "det.trans has no dropped_arrays signal",
            "det.trans has no queue_free signal",
        ]
    finally:
        full.close()
        plain.close()
        app.processEvents()


def test_the_rate_is_arrays_per_second_from_the_array_counter(
    app, client, det, monkeypatch
):
    row = QtADPluginRow("det.stats", client)
    clock = iter([10.0, 12.0])
    monkeypatch.setattr("hextools.gui.ad_plugins.monotonic", lambda: next(clock))
    try:
        _count(det, 5)
        _wait(app, lambda: row._counter == 5)
        row.update_rate()
        _count(det, 25)
        _wait(app, lambda: row._counter == 25)
        row.update_rate()
        assert row._rate.text() == "10.0"
    finally:
        row.close()
        app.processEvents()


def test_more_shows_every_signal_of_the_plugin(app, client):
    row = QtADPluginRow("det.trans", client)
    try:
        window = row.open_details()
        assert isinstance(window, QtDeviceControlWidget)
        paths = {
            r.path if isinstance(r, QtMovableControl) else r.name for r in window.rows
        }
        # Plugins mark no signals hinted or config, so these show only with all.
        assert {"det.trans.nd_array_port", "det.trans.queue_size"} <= paths
        assert row.open_details() is window
    finally:
        row.close()
        app.processEvents()


def test_the_widget_lists_every_plugin_of_a_detector(app, client):
    widget = QtADPluginsWidget("det", client)
    try:
        assert [row.path for row in widget.rows] == plugin_paths(
            client.device_registry, "det"
        )
    finally:
        widget.close()
        app.processEvents()
