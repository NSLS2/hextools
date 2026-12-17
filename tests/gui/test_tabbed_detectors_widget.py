import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("ntnda_qt_viewer")

from bluesky.run_engine import call_in_bluesky_event_loop  # noqa: E402
from ntnda_qt_viewer import CameraPV, ViewerColors  # noqa: E402
from ophyd_async.core import (  # noqa: E402
    Device,
    init_devices,
    set_mock_put_proceeds,
    set_mock_value,
)
from ophyd_async.epics.adcore import ADImageMode  # noqa: E402
from ophyd_async.epics.adkinetix import KinetixDriverIO  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.devices.detectors.plugins import NDPluginPvaIO  # noqa: E402
from hextools.gui.misc.tabbed_detectors_widget import (  # noqa: E402
    QtTabbedDetectorsWidget,
)
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402


class Camera(Device):
    def __init__(self, prefix: str, name: str = ""):
        self.driver = KinetixDriverIO(prefix + "cam1:")
        self.pva = NDPluginPvaIO(prefix + "Pva1:")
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


def test_a_mock_detector_shows_the_images_in_its_image_signal(RE, monkeypatch):
    _app = QApplication.instance() or QApplication([])
    with init_devices(mock=True):
        cam = Camera("CAM:")
    client = InProcessRunEngineClient({"RE": RE, "cam": cam}, mock=True)
    widget = QtTabbedDetectorsWidget(client)
    widget.add_detector("cam", "CAM:", image_signal="pva.image")
    try:
        viewer = widget._viewers["cam"]  # noqa: SLF001
        shown: list[np.ndarray] = []
        monkeypatch.setattr(viewer, "push_frame", shown.append)
        frame = np.arange(12, dtype=np.uint16).reshape(3, 4)
        set_mock_value(cam.pva.image, frame)
        _wait_for(lambda: any(f.shape == (3, 4) for f in shown))
        np.testing.assert_array_equal(shown[-1], frame)
        # The signal's empty value before the first frame isn't shown.
        assert all(f.size for f in shown)
    finally:
        widget.close()
        QApplication.processEvents()


def test_a_viewer_shows_the_image_published_before_it_started(RE, monkeypatch):
    _app = QApplication.instance() or QApplication([])
    with init_devices(mock=True):
        cam = Camera("CAM:")
    frame = np.arange(12, dtype=np.uint16).reshape(3, 4)
    set_mock_value(cam.pva.image, frame)
    client = InProcessRunEngineClient({"RE": RE, "cam": cam}, mock=True)
    widget = QtTabbedDetectorsWidget(client)
    widget.add_detector("cam", "CAM:", image_signal="pva.image")
    try:
        viewer = widget._viewers["cam"]  # noqa: SLF001
        shown: list[np.ndarray] = []
        push_frame = viewer.push_frame

        def record_shown(f):
            if viewer._running:  # noqa: SLF001
                shown.append(f)
            push_frame(f)

        monkeypatch.setattr(viewer, "push_frame", record_shown)
        # Delivered on subscribing, while the hidden widget's viewer is stopped.
        _wait_for(lambda: "cam" in widget._latest_frames)  # noqa: SLF001
        assert shown == []

        widget.show()
        QApplication.processEvents()
        assert len(shown) == 1
        np.testing.assert_array_equal(shown[0], frame)
    finally:
        widget.close()
        QApplication.processEvents()


def test_viewers_follow_the_theme(RE):
    from hextools.gui._theme import THEMES, apply_bnl_theme, current_theme
    from hextools.gui.theme_switch import _notifier

    app = QApplication.instance() or QApplication([])
    before = current_theme()
    apply_bnl_theme(app, "light")
    widget, _ = _widget(RE, mock=True)
    try:
        viewer = widget._viewers["cam"]  # noqa: SLF001
        assert viewer.colors.background == THEMES["light"]["BACKGROUND"]

        apply_bnl_theme(app, "dark")
        _notifier().changed.emit("dark")
        assert viewer.colors == ViewerColors()
    finally:
        apply_bnl_theme(app, before)
        _notifier().changed.emit(before)
        widget.close()
        QApplication.processEvents()


def _put_proceeds(cam: Camera, proceeds: bool) -> None:
    """Let acquire puts complete, or not, on the event loop that owns them."""

    async def set_proceeds():
        set_mock_put_proceeds(cam.driver.acquire, proceeds)

    call_in_bluesky_event_loop(set_proceeds())


def test_mock_acquire_does_not_wait_for_acquisition_to_end(RE, monkeypatch):
    _app = QApplication.instance() or QApplication([])
    widget, cam = _widget(RE, mock=True)
    client = widget._re_client  # noqa: SLF001
    # As an IOC's in continuous mode: the put completes only when stopped.
    _put_proceeds(cam, False)
    calls: list[tuple[str, object, bool]] = []
    set_value = client.set_value

    def recording(path, value, wait=True):
        calls.append((path, value, wait))
        return set_value(path, value, wait=wait)

    monkeypatch.setattr(client, "set_value", recording)
    try:
        viewer = widget._viewers["cam"]  # noqa: SLF001
        _callback(viewer.camera_controls, "acquiring")(True)
        assert calls == [("cam.driver.acquire", True, False)]
        # Started, though the put hasn't completed: no timeout to wait out.
        _wait_for(lambda: call_in_bluesky_event_loop(cam.driver.acquire.get_value()))
        future = client.set_value("cam.driver.acquire", True, wait=False)
        assert future.result(timeout=2) is None
    finally:
        _put_proceeds(cam, True)
        widget.close()
        QApplication.processEvents()
