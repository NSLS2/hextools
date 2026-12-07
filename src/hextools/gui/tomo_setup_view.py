"""A view for tomography setup: centering the rotation axis and sample, alignment.

Mirrors a standalone tomography setup tool using only existing widgets: live
camera views, movable controls and plan buttons and forms that run through the
RunEngine client, and a scan browser that reads the runs back from Tiled.
Everything beamline-specific (cameras, rotation motor, shutters, centering and
correction motors, plans, run specs and actions) is given at construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from qtpy import shiboken
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from tiled.structures.core import Spec

from hextools.gui.device_progress_viewer import QtReWaitingHookMonitor
from hextools.gui.misc.tabbed_detectors_widget import QtTabbedDetectorsWidget
from hextools.gui.movable_control import QtMovableControl
from hextools.gui.movable_group import QtMovableGroup
from hextools.gui.plan_widget import QtPlanWidget
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.scan_browser import QtScanBrowser, ScanAction, ScanCallback
from hextools.gui.shutter_status import QtShutterStatus, ShutterPlanBuilder

#: Rotation angles with a "Move to" button, in degrees.
ROTATION_ANGLES = (0.0, 90.0, 180.0, 270.0, 360.0)

#: An action offered on runs with its spec: a :class:`ScanAction`, or
#: ``(spec, label, callback)`` for one that shows everything logged.
RunAction = ScanAction | tuple[Spec, str, ScanCallback]


class QtTomoSetupView(QWidget):
    """Live cameras beside the controls that center the rotation axis and sample.

    The cameras fill the left, above a scan browser that reads back the runs
    the scans write. The right column holds the rotation stage with a button
    per angle, and tabs for centering the rotation axis, centering the sample,
    and aligning the axis, each with its motors and plan. Progress bars of the
    moves and scans run along the bottom, beside the shutters. Every move and
    scan goes through ``re_client``; by default the moves set the motors
    directly rather than running plans (see ``direct``).

    Parameters
    ----------
    re_client : RunEngineClient
        Runs the moves and scans, and reads the motors.
    rotation_motor : str
        Registry path of the rotation stage, e.g. ``"sample_stage.rotation"``.
    cameras : Mapping[str, str]
        Registry name of each camera to show live, to its PV prefix.
    camera_image_signal : str, optional
        For a mock client, each camera's image signal, relative to it; see
        :meth:`QtTabbedDetectorsWidget.add_detector`.
    shutters : Sequence[str], optional
        Registry names of shutters to show and toggle with ``shutter_plan``.
    shutter_plan : ShutterPlanBuilder, optional
        Plan and keyword arguments that open or close a shutter; see
        :class:`QtShutterStatus`. Shutters are only shown with one.
    rotation_angles : Sequence[float], optional
        Angles, in degrees, to offer a "Move to" button for.
    axis_centering_motors : Mapping[str, str], optional
        Row label to registry path of the motors that center the rotation axis
        in the image (e.g. the stage under the rotation stage). Motors missing
        from the registry are left out, here and below.
    sample_centering_motors : Mapping[str, str], optional
        Row label to registry path of the motors that center the sample on the
        rotation axis, and set its height.
    alignment_motors : Mapping[str, str], optional
        Row label to registry path of the motors that correct the axis roll and
        tilt (e.g. a camera rotation and the stage pitch).
    axis_centering_plan : str, optional
        Plan that takes the images at 0 and 180 degrees, shown as a form.
    axis_centering_values : Mapping[str, Any], optional
        Values to fill ``axis_centering_plan``'s form with.
    alignment_plan : str, optional
        Plan that scans a dense sphere over a full rotation, shown as a form.
    alignment_values : Mapping[str, Any], optional
        Values to fill ``alignment_plan``'s form with.
    tiled_client : tiled client, optional
        Catalog the scans' runs are read back from.
    run_specs : Sequence[Spec], optional
        Specs of the runs the scan browser finds; it is shown only with some
        and a ``tiled_client``.
    run_actions : Sequence[RunAction], optional
        Actions offered on runs with their spec, as :class:`ScanAction` or
        ``(spec, label, callback)``; callbacks get the run's uid.
    move_plan, tweak_plan : str, optional
        Absolute and relative move plans, called as ``plan(device, value)``,
        used without ``direct``.
    direct : bool, optional
        Move the motors with :meth:`RunEngineClient.set_value`, bypassing the
        RunEngine, so the many small centering moves leave no plans or
        documents; see :class:`QtMovableControl`. Default: True.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        rotation_motor: str,
        cameras: Mapping[str, str],
        *,
        camera_image_signal: str | None = None,
        shutters: Sequence[str] = (),
        shutter_plan: ShutterPlanBuilder | None = None,
        rotation_angles: Sequence[float] = ROTATION_ANGLES,
        axis_centering_motors: Mapping[str, str] | None = None,
        sample_centering_motors: Mapping[str, str] | None = None,
        alignment_motors: Mapping[str, str] | None = None,
        axis_centering_plan: str | None = None,
        axis_centering_values: Mapping[str, Any] | None = None,
        alignment_plan: str | None = None,
        alignment_values: Mapping[str, Any] | None = None,
        tiled_client: Any = None,
        run_specs: Sequence[Spec] = (),
        run_actions: Sequence[RunAction] = (),
        move_plan: str = "mv",
        tweak_plan: str = "mvr",
        direct: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._re_client = re_client
        self._rotation_motor = rotation_motor
        self._move_plan = move_plan
        self._tweak_plan = tweak_plan
        self._direct = direct

        # Left: the cameras, above the runs read back from Tiled.
        self.cameras = QtTabbedDetectorsWidget(re_client)
        for name, prefix in cameras.items():
            self.cameras.add_detector(
                name,
                prefix,
                show_profile_lines=True,
                preserve_aspect_ratio=True,
                image_signal=camera_image_signal,
            )
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.cameras)
        self.scan_browser: QtScanBrowser | None = None
        if tiled_client is not None and run_specs:
            self.scan_browser = QtScanBrowser(tiled_client, list(run_specs), re_client)
            for action in run_actions:
                if not isinstance(action, ScanAction):
                    action = ScanAction(*action)
                self.scan_browser.add_action(action)
            left.addWidget(self.scan_browser)

        # Right: the rotation stage, and a tab per step.
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self._rotation_box(rotation_angles))
        self.tabs = QTabWidget()
        self.tabs.addTab(
            self._tab(
                self._motors_box("Axis Position", axis_centering_motors),
                self._plan_form(
                    "0/180 Degree Images", axis_centering_plan, axis_centering_values
                ),
            ),
            "Center Axis",
        )
        self.tabs.addTab(
            self._tab(self._motors_box("Sample Position", sample_centering_motors)),
            "Center Sample",
        )
        self.tabs.addTab(
            self._tab(
                self._motors_box("Roll and Tilt Correction", alignment_motors),
                self._plan_form("Alignment Scan", alignment_plan, alignment_values),
            ),
            "Align Axis",
        )
        column.addWidget(self.tabs, stretch=1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        # Proportions, not pixels: QSplitter scales them to its width.
        splitter.setSizes([700, 300])
        if self.scan_browser is not None:
            left.setSizes([750, 250])

        # Bottom: progress of the moves and scans, beside the shutters.
        bottom = QHBoxLayout()
        bottom.addWidget(QtReWaitingHookMonitor(re_client), stretch=1)
        if shutters and shutter_plan is not None:
            bottom.addWidget(QtShutterStatus(re_client, shutters, shutter_plan))

        vbox = QVBoxLayout(self)
        vbox.addWidget(splitter, stretch=1)
        vbox.addLayout(bottom)

    def closeEvent(self, event):
        # Children get no closeEvent of their own when a window is deleted on
        # close, so stop their subscriptions and viewers here.
        for widget in self.findChildren(QWidget):
            # Closing one widget can delete others (pyqtgraph deletes its viewport).
            if shiboken.isValid(widget):
                widget.close()
        super().closeEvent(event)

    def _is_movable(self, path: str) -> bool:
        try:
            node = self._re_client.device_registry.node(path)
        except KeyError:
            return False
        return node is not None and "Movable" in node.protocols

    @staticmethod
    def _tab(*parts: QWidget | None) -> QWidget:
        """Return a tab stacking ``parts``; a plan form there takes spare height."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        shown = [part for part in parts if part is not None]
        for part in shown:
            layout.addWidget(part, stretch=int(isinstance(part, QtPlanWidget)))
        if not any(isinstance(part, QtPlanWidget) for part in shown):
            layout.addStretch(1)
        return tab

    def _rotation_box(self, angles: Sequence[float]) -> QGroupBox:
        """Return the rotation stage's readback and setpoint, and its angle buttons."""
        box = QGroupBox("Rotation Stage")
        layout = QVBoxLayout(box)
        if not self._is_movable(self._rotation_motor):
            layout.addWidget(QLabel(f"{self._rotation_motor} is not available"))
            return box
        rotation = QtMovableControl(
            self._rotation_motor,
            self._re_client,
            label="Angle",
            move_plan=self._move_plan,
            tweak_plan=self._tweak_plan,
            direct=self._direct,
        )
        layout.addWidget(rotation)
        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("Move to:"))
        for angle in angles:
            buttons.addWidget(rotation.preset_button(angle, f"{angle:g}\u00b0"))
        layout.addLayout(buttons)
        return box

    def _motors_box(
        self, title: str, motors: Mapping[str, str] | None
    ) -> QGroupBox | None:
        """Return live controls, with relative tweaks, for the ``motors`` there are."""
        available = {
            label: path
            for label, path in (motors or {}).items()
            if self._is_movable(path)
        }
        if not available:
            return None
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        layout.addWidget(
            QtMovableGroup(
                available,
                self._re_client,
                precision=4,
                tweak=0.01,
                move_plan=self._move_plan,
                tweak_plan=self._tweak_plan,
                direct=self._direct,
            )
        )
        return box

    def _plan_form(
        self, title: str, plan: str | None, values: Mapping[str, Any] | None
    ) -> QWidget | None:
        """Return a form titled ``title`` that runs ``plan``, filled with ``values``."""
        if plan is None:
            return None
        if plan not in self._re_client.plan_catalog:
            return QLabel(f"{plan} is not available")
        form = QtPlanWidget(self._re_client, plan, title=title)
        if values:
            form.set_values(values)
        return form
