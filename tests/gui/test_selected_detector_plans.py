import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("ntnda_qt_viewer")

from ophyd_async.core import Device, init_devices  # noqa: E402
from ophyd_async.epics.adkinetix import KinetixDriverIO  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.__main__ import _plan_tabs  # noqa: E402
from hextools.gui.misc.tabbed_detectors_widget import (  # noqa: E402
    QtTabbedDetectorsWidget,
)
from hextools.gui.plan_form_widget import QtPlanFormWidget  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.type_fields import CallbackField  # noqa: E402


class Camera(Device):
    def __init__(self, prefix: str, name: str = ""):
        self.driver = KinetixDriverIO(prefix + "cam1:")
        super().__init__(name=name)


def scan_many(detectors: list[Camera], num: int = 1):
    yield from []


def scan_one(det: Camera, num: int = 1):
    yield from []


@pytest.fixture
def setup(RE, monkeypatch):
    _app = QApplication.instance() or QApplication([])
    ran: list[str] = []
    monkeypatch.setattr("hextools.gui._ipython.run_in_ipython", ran.append)
    with init_devices(mock=True):
        cam1 = Camera("CAM1:")
        cam2 = Camera("CAM2:")
    client = InProcessRunEngineClient(
        {
            "RE": RE,
            "cam1": cam1,
            "cam2": cam2,
            "scan_many": scan_many,
            "scan_one": scan_one,
        }
    )
    detectors = QtTabbedDetectorsWidget(client)
    for name in ("cam1", "cam2"):
        detectors.add_detector(name, name.upper(), push_frame=lambda push: None)
    detectors.add_combined("Both", ["cam1", "cam2"])
    tabs = _plan_tabs(client, {"Many": "scan_many", "One": "scan_one"}, detectors)
    yield detectors, tabs, ran
    tabs.close()
    detectors.close()


def _form(tabs, index: int) -> QtPlanFormWidget:
    widget = tabs.widget(index)
    assert isinstance(widget, QtPlanFormWidget)
    return widget


def _select(detectors: QtTabbedDetectorsWidget, label: str) -> None:
    for i in range(detectors.count()):
        if detectors.tabText(i) == label:
            detectors.setCurrentIndex(i)
            return
    raise KeyError(label)


def test_plans_take_the_selected_viewers_detectors(setup):
    detectors, tabs, ran = setup
    many, one = _form(tabs, 0), _form(tabs, 1)
    assert isinstance(many.fields["detectors"], CallbackField)
    assert isinstance(one.fields["det"], CallbackField)

    _select(detectors, "Both")
    assert detectors.selected_detectors() == ["cam1", "cam2"]
    many._on_submit_clicked()
    QApplication.processEvents()
    assert "detectors=[cam1, cam2]" in ran[-1]

    _select(detectors, "cam2")
    one._on_submit_clicked()
    QApplication.processEvents()
    assert "det=cam2" in ran[-1]


def test_a_single_detector_plan_refuses_a_combined_viewer(setup):
    detectors, tabs, ran = setup
    _select(detectors, "Both")
    one = _form(tabs, 1)
    one._on_submit_clicked()
    QApplication.processEvents()
    assert ran == []
    assert "select a single detector's viewer" in one._status_label.text()
