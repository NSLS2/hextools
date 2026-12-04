import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("ntnda_qt_viewer")

from bluesky.run_engine import call_in_bluesky_event_loop  # noqa: E402
from ntnda_qt_viewer import CameraPV  # noqa: E402
from ophyd_async.core import Device, init_devices, set_mock_value  # noqa: E402
from ophyd_async.epics.adcore import ADImageMode  # noqa: E402
from ophyd_async.epics.adkinetix import KinetixDriverIO  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.misc.tabbed_detectors_widget import (  # noqa: E402
    QtTabbedDetectorsWidget,
)
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402


class Camera(Device):
    def __init__(self, prefix: str, name: str = ""):
        self.driver = KinetixDriverIO(prefix + "cam1:")
        super().__init__(name=name)


def _widget(RE, *, mock: bool) -> tuple[QtTabbedDetectorsWidget, Camera]:
    with init_devices(mock=True):
        cam = Camera("CAM:")
    client = InProcessRunEngineClient({"RE": RE, "cam": cam}, mock=mock)
    widget = QtTabbedDetectorsWidget(client)
    # Callback mode: the viewer never touches the image PV.
    widget.add_detector("cam", "CAM:", push_frame=lambda push: None)
    return widget, cam


def _callback(controls, key: str):
    source = controls.source(key)
    assert callable(source)
    return source


def _wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        QApplication.processEvents()
        time.sleep(0.01)


def test_mock_camera_controls_go_through_the_client(RE, monkeypatch):
    _app = QApplication.instance() or QApplication([])
    widget, cam = _widget(RE, mock=True)
    try:
        viewer = widget._viewers["cam"]  # noqa: SLF001
        controls = viewer.camera_controls
        for key in ("exposure_time", "image_mode", "trigger_mode", "num_images"):
            assert callable(controls.source(key))
        assert controls.trigger_modes == ("Internal", "Rising Edge", "Exp. Gate")
        assert controls.source("num_images_counter") is None

        readbacks: list[dict] = []
        monkeypatch.setattr(
            viewer, "set_camera_readbacks", lambda **kw: readbacks.append(kw)
        )
        _callback(controls, "exposure_time")(0.25)
        _callback(controls, "image_mode")("Multiple")

        def value(signal):
            return call_in_bluesky_event_loop(signal.get_value())

        _wait_for(lambda: value(cam.driver.acquire_time) == 0.25)
        _wait_for(lambda: value(cam.driver.image_mode) == ADImageMode.MULTIPLE)
        set_mock_value(cam.driver.num_images, 7)
        _wait_for(lambda: {"num_images": 7} in readbacks)
        assert {"exposure_time": 0.25} in readbacks
        assert {"image_mode": "Multiple"} in readbacks  # an enum's value
    finally:
        widget.close()


def test_real_cameras_keep_their_pv_controls(RE):
    _app = QApplication.instance() or QApplication([])
    widget, _ = _widget(RE, mock=False)
    try:
        controls = widget._viewers["cam"].camera_controls  # noqa: SLF001
        assert isinstance(controls.source("exposure_time"), CameraPV)
    finally:
        widget.close()
