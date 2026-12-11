"""A view for tomography setup: centering the rotation axis and sample, alignment.

Mirrors a standalone tomography setup tool: live camera views, movable
controls and forms that run through the RunEngine client, an overlay of the 0
and 180 degree images to center the rotation axis, and dragging the live image
to center the sample. Everything beamline-specific (cameras and their pixel
sizes, rotation motor, shutters, centering and correction motors, and the jobs
that take images and align) is given at construction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from qtpy import shiboken
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from hextools.gui.device_progress_viewer import QtReWaitingHookMonitor
from hextools.gui.image_overlays import DragPreview
from hextools.gui.job_form_widget import QtJobFormWidget
from hextools.gui.misc.tabbed_detectors_widget import QtTabbedDetectorsWidget
from hextools.gui.movable_control import QtMovableControl, call_when_done
from hextools.gui.movable_group import QtMovableGroup
from hextools.gui.plan_errors import show_plan_error
from hextools.gui.run_engine_clients import DeviceName, RunEngineClient
from hextools.gui.shutter_status import QtShutterStatus, ShutterPlanBuilder
from hextools.gui.tomo_centering import (
    AxisCentering,
    QtAxisCenteringBox,
    SampleDrag,
)
from hextools.gui.typed_form_widget import QtTypedFormWidget

#: Rotation angles with a "Move to" button, in degrees.
ROTATION_ANGLES = (0.0, 90.0, 180.0, 270.0, 360.0)


@dataclass(eq=False)
class AxisAligner:
    """How the "Align Axis" tab scans a sphere and aligns the rotation axis.

    The tab shows a :class:`QtJobFormWidget` for the parameters of ``align``,
    but ``camera_parameter``, which is given the name of the camera whose tab
    is shown. Its Align button calls ``align`` with them, by keyword, in a
    background thread, while the log below the form shows what is logged to
    ``logger`` (default: everything). Then ``on_exit``, if given, is called on
    the GUI thread with what ``align`` returned, e.g. to show the results.
    """

    align: Callable[..., Any]
    logger: str | None = None
    on_exit: Callable[[Any], Any] | None = None
    #: Parameter of ``align`` that is given the shown camera; None for none.
    camera_parameter: str | None = "camera"


class QtTomoSetupView(QWidget):
    """Live cameras beside the controls that center the rotation axis and sample.

    The cameras fill the left. The right column holds the rotation stage with
    a button per angle, beside the shutters, the shown camera's pixel size,
    and tabs for centering the rotation axis, centering the sample, and
    aligning the axis, each with its motors:

    - **Center Axis** takes 0 and 180 degree images (see ``axis_centering``),
      overlays them on the camera, and moves the axis by the offset found.
    - **Center Sample**: while shown, dragging a camera's live image sideways
      or up and down moves the sample by as much (see ``sample_drag``).
    - **Align Axis** scans a sphere and corrects the roll and tilt (see
      ``aligner``).

    Progress bars of the moves and scans run along the bottom. Every move and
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
    pixel_sizes : Mapping[str, Sequence[float]], optional
        Camera name to its pixel sizes at the sample, in micrometers, e.g. one
        per objective; one is chosen for the shown camera, the first at first.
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
    axis_centering : AxisCentering, optional
        Takes the images at 0 and 180 degrees, and which motor centers the
        rotation axis.
    sample_drag : SampleDrag, optional
        Which motors dragging the live image moves, by rotation angle.
    aligner : AxisAligner, optional
        Scans a dense sphere with the shown camera and finds, and optionally
        corrects, the rotation axis roll and tilt, from an Align button.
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
        pixel_sizes: Mapping[str, Sequence[float]] | None = None,
        axis_centering_motors: Mapping[str, str] | None = None,
        sample_centering_motors: Mapping[str, str] | None = None,
        alignment_motors: Mapping[str, str] | None = None,
        axis_centering: AxisCentering | None = None,
        sample_drag: SampleDrag | None = None,
        aligner: AxisAligner | None = None,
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
        self._pixel_sizes = {k: tuple(v) for k, v in (pixel_sizes or {}).items()}
        self._chosen_pixel_sizes: dict[str, float] = {}
        self._sample_drag = sample_drag
        self._drag_previews: list[DragPreview] = []
        self._drag_moving = False

        # Left: the cameras.
        self.cameras = QtTabbedDetectorsWidget(re_client)
        for name, prefix in cameras.items():
            self.cameras.add_detector(
                name,
                prefix,
                show_profile_lines=True,
                preserve_aspect_ratio=True,
                image_signal=camera_image_signal,
            )

        # Right: the rotation stage beside the shutters, and a tab per step.
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        top.addWidget(self._rotation_box(rotation_angles), stretch=1)
        if shutters and shutter_plan is not None:
            top.addWidget(QtShutterStatus(re_client, shutters, shutter_plan))
        column.addLayout(top)
        self.pixel_size_combo = QComboBox()
        self.pixel_size_combo.setToolTip(
            "Pixel size of the shown camera at the sample, e.g. by objective; "
            "converts image drags and shifts to moves"
        )
        self.pixel_size_combo.currentIndexChanged.connect(self._on_pixel_size_chosen)
        pixel_row = QHBoxLayout()
        pixel_row.addWidget(QLabel("Pixel Size:"))
        pixel_row.addWidget(self.pixel_size_combo)
        pixel_row.addStretch()
        column.addLayout(pixel_row)

        #: The axis offset from 0/180 images; None without ``axis_centering``.
        self.axis_box: QtAxisCenteringBox | None = None
        #: The form that takes 0/180 images; None without ``axis_centering``.
        self.axis_form: QtJobFormWidget | None = None
        if axis_centering is not None:
            self.axis_box = QtAxisCenteringBox(
                self.viewer_for,
                self.pixel_size_of,
                self.move_by,
                axis_centering.offset_motor.rsplit(".", 1)[-1].upper(),
                axis_centering.offset_motor,
                axis_centering.offset_sign,
            )
            callbacks = {}
            if axis_centering.camera_parameter is not None:
                callbacks[axis_centering.camera_parameter] = self.shown_camera
            self.axis_form = QtJobFormWidget(
                re_client,
                axis_centering.take_images,
                title="0/180 Degree Images",
                button_text="Take Images",
                logger=axis_centering.logger,
                on_exit=self.axis_box.show_images,
                value_callbacks=callbacks,
            )
        self._sample_status = QLabel()
        self._sample_status.setWordWrap(True)
        sample_box = None
        if sample_drag is not None:
            sample_box = QGroupBox("Drag to Center")
            QVBoxLayout(sample_box).addWidget(self._sample_status)
            self._set_sample_status(
                "Drag a camera's image sideways at 0, 90, 180 or 270 degrees to "
                "move the sample across the beam, or up and down to move it "
                "vertically."
            )
        #: The alignment parameters, Align button and log; None without an aligner.
        self.alignment_form = self._alignment_form(aligner)
        self.tabs = QTabWidget()
        self._axis_tab = self.tabs.addTab(
            self._tab(
                self._motors_box("Axis Position", axis_centering_motors),
                self.axis_box,
                self.axis_form,
            ),
            "Center Axis",
        )
        self._sample_tab = self.tabs.addTab(
            self._tab(
                self._motors_box("Sample Position", sample_centering_motors),
                sample_box,
            ),
            "Center Sample",
        )
        self.tabs.addTab(
            self._tab(
                self._motors_box("Roll and Tilt Correction", alignment_motors),
                self.alignment_form,
            ),
            "Align Axis",
        )
        column.addWidget(self.tabs, stretch=1)
        self.tabs.currentChanged.connect(self._sync_tab_tools)
        self.cameras.viewers_changed.connect(self._sync_tab_tools)
        self.cameras.currentChanged.connect(self._show_pixel_sizes)
        self._show_pixel_sizes()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.cameras)
        splitter.addWidget(right)
        # Proportions, not pixels: QSplitter scales them to its width.
        splitter.setSizes([700, 300])

        vbox = QVBoxLayout(self)
        vbox.addWidget(splitter, stretch=1)
        # Bottom: progress of the moves and scans.
        vbox.addWidget(QtReWaitingHookMonitor(re_client))

    def closeEvent(self, event):
        # Tab widgets emit currentChanged as they're destroyed, when these
        # slots' widgets may already be gone.
        for signal, slot in (
            (self.tabs.currentChanged, self._sync_tab_tools),
            (self.cameras.viewers_changed, self._sync_tab_tools),
            (self.cameras.currentChanged, self._show_pixel_sizes),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass  # Already disconnected.
        self._remove_drag_previews()
        if self.axis_box is not None:
            self.axis_box.clear()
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
        """Return a tab stacking ``parts``; a form takes spare height."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        shown = [part for part in parts if part is not None]
        growing = [isinstance(part, QtTypedFormWidget) for part in shown]
        for part, grows in zip(shown, growing, strict=True):
            layout.addWidget(part, stretch=int(grows))
        if not any(growing):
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

    def _alignment_form(self, aligner: AxisAligner | None) -> QtJobFormWidget | None:
        """Return the form of the alignment parameters, its Align button and log."""
        if aligner is None:
            return None
        callbacks = {}
        if aligner.camera_parameter is not None:
            callbacks[aligner.camera_parameter] = self.shown_camera
        return QtJobFormWidget(
            self._re_client,
            aligner.align,
            title="Alignment",
            button_text="Align",
            logger=aligner.logger,
            on_exit=aligner.on_exit,
            value_callbacks=callbacks,
        )

    def shown_camera(self) -> str:
        """Return the name of the camera whose tab is shown.

        Raises
        ------
        ValueError
            If none is, or a tab of several cameras is.
        """
        cameras = self.cameras.selected_detectors()
        if len(cameras) != 1:
            raise ValueError("show a single camera's tab to use it")
        return cameras[0]

    # -- Pixel sizes -----------------------------------------------------------

    def pixel_size_of(self, camera: str) -> float | None:
        """Return ``camera``'s chosen pixel size at the sample, in um, if it has any."""
        sizes = self._pixel_sizes.get(camera)
        if not sizes:
            return None
        return self._chosen_pixel_sizes.get(camera, sizes[0])

    def _show_pixel_sizes(self, *_) -> None:
        """Offer the shown camera's pixel sizes, with its chosen one selected."""
        if not shiboken.isValid(self.pixel_size_combo):
            return  # Being destroyed.
        cameras = self.cameras.selected_detectors()
        camera = cameras[0] if len(cameras) == 1 else None
        sizes = self._pixel_sizes.get(camera, ()) if camera else ()
        combo = self.pixel_size_combo
        combo.blockSignals(True)
        combo.clear()
        for size in sizes:
            combo.addItem(f"{size:g} \u00b5m", size)
        if camera is not None and sizes:
            combo.setCurrentIndex(sizes.index(self.pixel_size_of(camera)))
        combo.blockSignals(False)
        combo.setEnabled(bool(sizes))

    def _on_pixel_size_chosen(self, index: int) -> None:
        cameras = self.cameras.selected_detectors()
        size = self.pixel_size_combo.itemData(index)
        if len(cameras) == 1 and size is not None:
            self._chosen_pixel_sizes[cameras[0]] = float(size)
        if self.axis_box is not None:
            self.axis_box.refresh()

    # -- Moves -----------------------------------------------------------------

    def viewer_for(self, camera: str):
        """Return the viewer in ``camera``'s tab, or None if it has none."""
        viewers = self.cameras.viewers(camera)
        return viewers[0] if viewers else None

    def move_by(
        self,
        path: str,
        offset: float,
        on_done: Callable[[], Any] | None = None,
    ) -> None:
        """Move motor ``path`` by ``offset``, then call ``on_done``; show errors.

        Directly, from its readback, or with the tweak plan (see ``direct``).

        Raises
        ------
        RuntimeError
            If the RunEngine is busy, without ``direct``.
        """

        def done(errors: list[BaseException]) -> None:
            if errors:
                show_plan_error(self, f"Moving {path} failed", errors[0])
            if on_done is not None:
                on_done()

        if self._direct:
            current = float(self._re_client.get_value(path).result(timeout=5))
            future = self._re_client.set_value(path, current + offset)
            call_when_done([future], self, done)
            return
        if self._re_client.state != "idle":
            raise RuntimeError("The RunEngine is busy")

        def run() -> None:
            errors: list[BaseException] = []
            try:
                self._re_client.execute_plan(self._tweak_plan, DeviceName(path), offset)
            except Exception as error:
                errors.append(error)
            done(errors)

        # Deferred, so the caller returns before the plan runs.
        QTimer.singleShot(0, self, run)

    # -- Dragging the live image -------------------------------------------------

    def _sync_tab_tools(self, *_) -> None:
        """Take image drags only on the Center Sample tab; overlay only on its own."""
        if not shiboken.isValid(self.tabs):
            return  # Being destroyed.
        if self.axis_box is not None and self.tabs.currentIndex() != self._axis_tab:
            self.axis_box.clear()
        self._remove_drag_previews()
        if self._sample_drag is None or self.tabs.currentIndex() != self._sample_tab:
            return
        # Every camera's viewers, so popped-out ones take drags too.
        for camera in self.cameras.detector_names():
            for viewer in self.cameras.viewers(camera):
                preview = DragPreview(viewer)
                preview.blocked = self._drag_moving
                preview.dragged.connect(
                    lambda dx, dy, c=camera: self._on_sample_dragged(c, dx, dy)
                )
                preview.dropped.connect(
                    lambda dx, dy, c=camera: self._on_sample_dropped(c, dx, dy)
                )
                self._drag_previews.append(preview)

    def _remove_drag_previews(self) -> None:
        for preview in self._drag_previews:
            preview.remove()
        self._drag_previews = []

    def _on_sample_dragged(self, camera: str, dx: int, dy: int) -> None:
        pixel_size = self.pixel_size_of(camera)
        pixels = dx or dy
        direction = "sideways" if dx else "vertically"
        mm = "" if pixel_size is None else f" = {pixels * pixel_size / 1000:+.4f} mm"
        self._set_sample_status(f"Dragged {direction}: {pixels:+d} px{mm}")

    def _on_sample_dropped(self, camera: str, dx: int, dy: int) -> None:
        drag = self._sample_drag
        pixel_size = self.pixel_size_of(camera)
        if drag is None or (dx == 0 and dy == 0):
            return
        if pixel_size is None:
            self._set_sample_status(f"{camera} has no pixel size set.", error=True)
            return
        if dy:
            if drag.vertical is None:
                self._set_sample_status("No motor moves the sample vertically.")
                return
            (path, sign), pixels = drag.vertical, dy
        else:
            angle = float(
                self._re_client.get_value(self._rotation_motor).result(timeout=5)
            )
            motor = drag.horizontal_motor(angle)
            if motor is None:
                angles = ", ".join(f"{a:g}" for a in drag.horizontal)
                QMessageBox.warning(
                    self,
                    "Rotation stage not at a centering angle",
                    f"The rotation stage is at {angle:.3f} degrees. Move it to "
                    f"{angles} degrees (within {drag.angle_tolerance:g}) to center "
                    "the sample by dragging sideways.",
                )
                return
            (path, sign), pixels = motor, dx
        offset = sign * pixels * pixel_size / 1000
        self._set_drag_moving(True)
        try:
            self.move_by(path, offset, on_done=lambda: self._set_drag_moving(False))
        except Exception as error:
            self._set_drag_moving(False)
            self._set_sample_status(f"Not moved: {error}", error=True)
            return
        self._set_sample_status(f"Moving {path} by {offset:+.4f} mm")

    def _set_drag_moving(self, moving: bool) -> None:
        """Ignore drags while a drag's move runs."""
        self._drag_moving = moving
        for preview in self._drag_previews:
            preview.blocked = moving

    def _set_sample_status(self, message: str, *, error: bool = False) -> None:
        self._sample_status.setText(message)
        self._sample_status.setStyleSheet("color: #DB3526;" if error else "")
