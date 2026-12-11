import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

import bluesky.plan_stubs as bps  # noqa: E402
from bluesky.run_engine import call_in_bluesky_event_loop  # noqa: E402
from ntnda_qt_viewer import DragState, NTNDAViewerWidget  # noqa: E402
from ophyd_async.core import init_devices  # noqa: E402
from ophyd_async.sim import SimMotor  # noqa: E402
from qtpy.QtCore import QPointF  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.image_overlays import (  # noqa: E402
    AxisOverlay,
    DragPreview,
    estimate_axis_shift,
)
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.tomo_centering import (  # noqa: E402
    AxisImages,
    QtAxisCenteringBox,
    SampleDrag,
)
from hextools.gui.tomo_setup_view import QtTomoSetupView  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        QApplication.processEvents()
        time.sleep(0.01)


def _viewer(frame: np.ndarray) -> NTNDAViewerWidget:
    viewer = NTNDAViewerWidget("NOPV:", push_frame=lambda push: None)
    viewer.connect_stream()  # Pushed frames are shown only while running.
    viewer.push_frame(frame)
    _wait_for(lambda: viewer.current_image is not None)
    return viewer


def _drag(viewer: NTNDAViewerWidget, start, *moves) -> None:
    """Drag from ``start`` through ``moves``, releasing at the last, as a mouse."""
    x, y = start
    begin = QPointF(x + 0.5, y + 0.5)
    states = [DragState.START] + [DragState.MOVE] * (len(moves) - 2)
    for state, (dx, dy) in zip([*states, DragState.FINISH], moves, strict=True):
        viewer._on_image_drag(state, begin, QPointF(x + dx + 0.5, y + dy + 0.5))  # noqa: SLF001


def _mirrored(width: int, axis2: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """A random image, and it turned 180 degrees about column ``axis2 / 2``."""
    image0 = rng.random((40, width))
    image180 = rng.random((40, width))
    for x in range(width):
        mirror = axis2 - x
        if 0 <= mirror < width:
            image180[:, x] = image0[:, mirror]
    return image0, image180


def test_the_shift_puts_the_axis_where_the_images_mirror(app):
    width, axis2 = 200, 221  # the axis at column 110.5
    image0, image180 = _mirrored(width, axis2, np.random.default_rng(0))
    shift = estimate_axis_shift(image0, image180)
    assert shift == axis2 - (width - 1)
    assert (width - 1) / 2 + shift / 2 == axis2 / 2


def test_the_overlay_covers_the_image_and_follows_sideways_drags(app):
    viewer = _viewer(np.zeros((40, 200)))
    image0, image180 = _mirrored(200, 221, np.random.default_rng(1))
    overlay = AxisOverlay(viewer, image0, image180, shift=22)
    shifts: list[int] = []
    overlay.shift_changed.connect(shifts.append)
    try:
        scene = viewer.image_view_box.scene()
        assert overlay._top.scene() is scene  # noqa: SLF001
        _drag(viewer, (50, 10), (2, 0), (-1, 7))
        assert shifts == [24, 21]  # vertical movement is ignored
        assert overlay.axis_column == 199 / 2 + 21 / 2
    finally:
        overlay.remove()
    assert overlay._top.scene() is None  # noqa: SLF001
    shifts.clear()
    _drag(viewer, (50, 10), (2, 0), (5, 0))
    assert not shifts  # no longer hooked
    viewer.close()


def test_a_drag_preview_locks_its_direction_and_reports_the_drop(app):
    viewer = _viewer(np.arange(40 * 60, dtype=float).reshape(40, 60))
    preview = DragPreview(viewer, lock_pixels=3)
    dragged: list[tuple[int, int]] = []
    dropped: list[tuple[int, int]] = []
    preview.dragged.connect(lambda dx, dy: dragged.append((dx, dy)))
    preview.dropped.connect(lambda dx, dy: dropped.append((dx, dy)))
    try:
        _drag(viewer, (10, 10), (1, 1), (2, 8), (5, 12))
        assert dragged == [(0, 0), (0, 8)]  # locked vertical at the second move
        assert dropped == [(0, 12)]
        assert preview._item is None  # noqa: SLF001
        preview.blocked = True
        _drag(viewer, (10, 10), (8, 0), (9, 0))
        assert dropped == [(0, 12)]
    finally:
        preview.remove()
        viewer.close()


def test_a_sideways_drag_moves_the_motor_for_the_rotation_angle():
    drag = SampleDrag({0.0: ("x2", -1), 90.0: ("z2", -1)}, ("y", -1), 1.0)
    assert drag.horizontal_motor(359.5) == ("x2", -1)
    assert drag.horizontal_motor(90.8) == ("z2", -1)
    assert drag.horizontal_motor(45.0) is None


def test_the_axis_box_moves_by_half_the_shift_in_mm(app):
    viewer = _viewer(np.zeros((40, 200)))
    moves: list[tuple[str, float]] = []
    box = QtAxisCenteringBox(
        lambda camera: viewer,
        lambda camera: 2.0,  # um
        lambda path, offset: moves.append((path, offset)),
        "X1",
        "x1",
    )
    try:
        image0, image180 = _mirrored(200, 221, np.random.default_rng(2))
        box.show_images(AxisImages("cam", image0, image180))
        assert box.overlay is not None and box.overlay.shift == 22
        assert box.offset_value() == pytest.approx(22 / 2 * 2.0 / 1000)
        box.move_axis()
        assert moves == [("x1", pytest.approx(0.022))]
        assert box.overlay is None  # back to live
    finally:
        box.clear()
        viewer.close()


def _view(RE, **kwargs) -> tuple[QtTomoSetupView, dict]:
    with init_devices():
        rot = SimMotor(name="rot")
        x2 = SimMotor(name="x2")
        y = SimMotor(name="y")
    motors = {"rot": rot, "x2": x2, "y": y}
    client = InProcessRunEngineClient(
        {**motors, "RE": RE, "mv": bps.mv, "mvr": bps.mvr}
    )
    return QtTomoSetupView(client, "rot", {}, **kwargs), motors


def _position(motor) -> float:
    return call_in_bluesky_event_loop(motor.user_readback.get_value())


def test_dropping_a_drag_moves_the_sample_by_its_length(RE, app, monkeypatch):
    view, motors = _view(
        RE,
        pixel_sizes={"cam": (2.0, 4.0)},
        sample_drag=SampleDrag({0.0: ("x2", -1)}, ("y", -1)),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        "hextools.gui.tomo_setup_view.QMessageBox.warning",
        lambda parent, title, text: warnings.append(text),
    )
    try:
        view._on_sample_dropped("cam", 250, 0)  # noqa: SLF001
        _wait_for(lambda: _position(motors["x2"]) != 0)
        assert _position(motors["x2"]) == pytest.approx(-0.5)  # -1 * 250 * 2 um
        _wait_for(lambda: not view._drag_moving)  # noqa: SLF001
        view._on_sample_dropped("cam", 0, -100)  # noqa: SLF001
        _wait_for(lambda: _position(motors["y"]) != 0)
        assert _position(motors["y"]) == pytest.approx(0.2)
        _wait_for(lambda: not view._drag_moving)  # noqa: SLF001

        RE(bps.mv(motors["rot"], 45.0))
        view._on_sample_dropped("cam", 10, 0)  # noqa: SLF001
        assert warnings and "45.000 degrees" in warnings[0]
        assert _position(motors["x2"]) == pytest.approx(-0.5)  # not moved
    finally:
        view.close()


def test_the_pixel_size_is_chosen_per_camera(RE, app, monkeypatch):
    view, _ = _view(RE, pixel_sizes={"cam": (2.0, 4.0), "other": (6.5,)})
    try:
        assert view.pixel_size_of("cam") == 2.0
        assert view.pixel_size_of("none") is None
        monkeypatch.setattr(view.cameras, "selected_detectors", lambda: ["cam"])
        view._show_pixel_sizes()  # noqa: SLF001
        assert view.pixel_size_combo.count() == 2
        view.pixel_size_combo.setCurrentIndex(1)
        assert view.pixel_size_of("cam") == 4.0
        assert view.pixel_size_of("other") == 6.5
    finally:
        view.close()
