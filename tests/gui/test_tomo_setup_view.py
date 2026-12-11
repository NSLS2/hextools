import logging
import os
import time
from typing import cast

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

import bluesky.plan_stubs as bps  # noqa: E402
from bluesky.run_engine import call_in_bluesky_event_loop  # noqa: E402
from ophyd_async.core import init_devices  # noqa: E402
from ophyd_async.sim import SimMotor  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QApplication,
    QGroupBox,
    QLabel,
    QPushButton,
    QWidget,
)

from hextools.gui import _ipython  # noqa: E402
from hextools.gui.device_progress_viewer import QtReWaitingHookMonitor  # noqa: E402
from hextools.gui.job_form_widget import QtJobFormWidget  # noqa: E402
from hextools.gui.movable_control import QtMovableControl  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.tomo_centering import AxisCentering  # noqa: E402
from hextools.gui.tomo_setup_view import AxisAligner, QtTomoSetupView  # noqa: E402


def take_axis_images(camera: str, exposure_time: float):
    """Take images at 0 and 180 degrees."""


def take_projections(
    exposure_time: float = 0.1,
    num_projections: int = 37,
    init_angle: float = 0.0,
    stop_angle: float = 360.0,
):
    """Take projections over a rotation."""
    yield from bps.null()


def _view(RE, **kwargs) -> QtTomoSetupView:
    with init_devices():
        rot = SimMotor(name="rot")
        x1 = SimMotor(name="x1")
    namespace = {
        "rot": rot,
        "x1": x1,
        "mv": bps.mv,
        "mvr": bps.mvr,
        "take_projections": take_projections,
        "RE": RE,
    }
    client = InProcessRunEngineClient(namespace)
    return QtTomoSetupView(client, kwargs.pop("rotation_motor", "rot"), {}, **kwargs)


def _rotation(view: QtTomoSetupView) -> float:
    """The rotation stage's readback, read through the view's client."""
    client = cast(InProcessRunEngineClient, view._re_client)  # noqa: SLF001
    rot = client._namespace["rot"]  # noqa: SLF001
    return call_in_bluesky_event_loop(rot.user_readback.get_value())


def _box(widget, title: str) -> QGroupBox:
    (box,) = [b for b in widget.findChildren(QGroupBox) if b.title() == title]
    return box


def test_tabs_move_the_rotation_stage_through_the_client(RE, monkeypatch):
    app = QApplication.instance() or QApplication([])
    commands: list[str] = []
    monkeypatch.setattr(_ipython, "run_in_ipython", commands.append)
    view = _view(
        RE,
        axis_centering_motors={"Sample X1": "x1"},
        sample_centering_motors={"Sample X1": "x1", "Missing": "no_such_motor"},
        axis_centering=AxisCentering(take_axis_images, offset_motor="x1"),
    )
    try:
        tabs = view.tabs
        assert [tabs.tabText(i) for i in range(tabs.count())] == [
            "Center Axis",
            "Center Sample",
            "Align Axis",
        ]
        rotation = _box(view, "Rotation Stage")
        assert [c.path for c in rotation.findChildren(QtMovableControl)] == ["rot"]
        buttons = {b.text(): b for b in rotation.findChildren(QPushButton)}
        assert [t for t in buttons if t.endswith("\u00b0")] == [
            f"{a}\u00b0" for a in (0, 90, 180, 270, 360)
        ]
        buttons["180\u00b0"].click()
        deadline = time.monotonic() + 5
        while _rotation(view) != 180.0:
            assert time.monotonic() < deadline, "timed out"
            app.processEvents()
            time.sleep(0.01)
        assert commands == []  # set directly, not by plan

        # Only the motor in the registry gets a row.
        sample = _box(_tab_widget(tabs, 1), "Sample Position")
        assert [c.path for c in sample.findChildren(QtMovableControl)] == ["x1"]
        assert view.axis_box is not None and view.axis_form is not None
        assert _tab_widget(tabs, 0).findChildren(QtJobFormWidget)
        assert "Take Images" in [
            b.text() for b in view.axis_form.findChildren(QPushButton)
        ]
        # No alignment plan or motors given.
        assert not _tab_widget(tabs, 2).findChildren(QWidget)
        assert view.findChildren(QtReWaitingHookMonitor)
    finally:
        view.close()


def test_moves_run_plans_unless_direct(RE, monkeypatch):
    app = QApplication.instance() or QApplication([])
    commands: list[str] = []
    monkeypatch.setattr(_ipython, "run_in_ipython", commands.append)
    view = _view(RE, direct=False)
    try:
        rotation = _box(view, "Rotation Stage")
        (button,) = [
            b for b in rotation.findChildren(QPushButton) if b.text() == "90\u00b0"
        ]
        button.click()
        app.processEvents()
        assert commands == ["RE(mv(rot, 90.0))"]
    finally:
        view.close()


def test_a_missing_rotation_stage_is_shown_as_unavailable(RE):
    _app = QApplication.instance() or QApplication([])
    view = _view(RE, rotation_motor="no_such_stage")
    try:
        box = _box(view, "Rotation Stage")
        assert [lbl.text() for lbl in box.findChildren(QLabel)] == [
            "no_such_stage is not available"
        ]
        assert not box.findChildren(QPushButton)
    finally:
        view.close()


def _tab_widget(tabs, index: int):
    widget = tabs.widget(index)
    assert widget is not None
    return widget


def test_align_runs_the_aligner_with_the_shown_camera(RE, monkeypatch):
    app = QApplication.instance() or QApplication([])
    params: list[tuple] = []
    shown: list[object] = []

    def align(camera: str, exposure_time: float, auto_adjust: bool = False):
        params.append((camera, exposure_time, auto_adjust))
        logging.getLogger("hextools_test.align").warning("scanning %s", camera)
        return "results"

    aligner = AxisAligner(align, logger="hextools_test.align", on_exit=shown.append)
    view = _view(RE, aligner=aligner)
    form = view.alignment_form
    assert form is not None
    try:
        form.fields["exposure_time"].set_value(0.25)
        assert form.run() is None  # no camera shown
        monkeypatch.setattr(view.cameras, "selected_detectors", lambda: ["kinetix1"])
        form.fields["auto_adjust"].set_value(True)
        form.button.click()
        deadline = time.monotonic() + 5
        while not shown:
            assert time.monotonic() < deadline
            app.processEvents()
            time.sleep(0.01)
        assert shown == ["results"]
        assert params == [("kinetix1", 0.25, True)]
        assert form.log_view is not None
        assert "scanning kinetix1" in form.log_view.text()
    finally:
        view.close()
