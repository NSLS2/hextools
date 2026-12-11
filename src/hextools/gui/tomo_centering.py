"""Centering the rotation axis and the sample with a tomography setup's cameras.

:class:`QtAxisCenteringBox` shows the 0 and 180 degree images overlaid on the
camera that took them, finds how far the rotation axis is off the image
center, and moves the stage under the rotation stage by that much. A
:class:`SampleDrag` says which motor dragging the live image moves, by
rotation angle.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, Slot
from qtpy.QtGui import QDoubleValidator
from qtpy.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from hextools.gui.image_overlays import AxisOverlay, estimate_axis_shift


@dataclass(frozen=True, eq=False)
class AxisImages:
    """Images of the sample at 0 and 180 degrees, taken with ``camera``."""

    camera: str
    image0: np.ndarray
    image180: np.ndarray


@dataclass(eq=False)
class AxisCentering:
    """How the "Center Axis" tab takes images and centers the rotation axis.

    The tab shows a job form for the parameters of ``take_images``, but
    ``camera_parameter``, which is given the camera whose tab is shown. It is
    called with them in a background thread, showing what is logged to
    ``logger``, and returns the :class:`AxisImages`; they're overlaid on the
    camera, and ``offset_motor`` (the stage under the rotation stage) moves the
    rotation axis to the image center.
    """

    take_images: Callable[..., AxisImages]
    offset_motor: str
    logger: str | None = None
    camera_parameter: str | None = "camera"
    #: Sign of the offset move; the move is ``sign * shift / 2 * pixel size``.
    offset_sign: int = 1


@dataclass(eq=False)
class SampleDrag:
    """Which motor dragging a camera's live image moves, to center the sample.

    A sideways drag moves ``horizontal[angle]``'s motor, for the rotation
    ``angle`` the stage is at (within ``angle_tolerance`` degrees, modulo
    360), by ``sign * pixels * pixel size``; an up or down drag moves
    ``vertical``'s, at any angle. Each is ``(registry path, sign)``.
    """

    horizontal: Mapping[float, tuple[str, int]] = field(default_factory=dict)
    vertical: tuple[str, int] | None = None
    angle_tolerance: float = 1.0

    def horizontal_motor(self, angle: float) -> tuple[str, int] | None:
        """Return the motor and sign for a sideways drag at ``angle``, if any."""
        for reference, motor in self.horizontal.items():
            difference = (angle - reference + 180.0) % 360.0 - 180.0
            if abs(difference) <= self.angle_tolerance:
                return motor
        return None


class QtAxisCenteringBox(QGroupBox):
    """The rotation axis offset found from 0/180 images, and a button to fix it.

    :meth:`show_images` overlays the images on a camera viewer (see
    :class:`AxisOverlay`) with the shift estimated; dragging the red image
    sideways refines it. The box shows the shift, where the rotation axis is,
    and the offset move that centers it (editable), which **Move** makes.

    Parameters
    ----------
    viewer_for : callable
        Returns the viewer to draw over for a camera name, or None.
    pixel_size : callable
        Returns a camera's pixel size at the sample, in micrometers, or None.
    move_by : callable
        Moves a motor, by registry path, by an offset.
    motor_label : str
        Name of the offset motor, for the button.
    offset_motor : str
        Registry path of the offset motor.
    offset_sign : int, optional
        Sign of the offset move.
    """

    def __init__(
        self,
        viewer_for: Callable[[str], Any],
        pixel_size: Callable[[str], float | None],
        move_by: Callable[[str, float], Any],
        motor_label: str,
        offset_motor: str,
        offset_sign: int = 1,
        parent=None,
    ):
        super().__init__("Rotation Axis Offset", parent)
        self._viewer_for = viewer_for
        self._pixel_size = pixel_size
        self._move_by = move_by
        self._offset_motor = offset_motor
        self._offset_sign = offset_sign
        #: The overlay shown, if any, and the camera it's on.
        self.overlay: AxisOverlay | None = None
        self._camera: str | None = None

        #: The shift and where it puts the rotation axis, on one line.
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.offset = QLineEdit()
        validator = QDoubleValidator(self.offset)
        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.offset.setValidator(validator)
        self.offset.setToolTip(
            "Move that centers the rotation axis: half the shift times the pixel "
            "size. Editable."
        )
        self.move_button = QPushButton(f"Move {motor_label} by Offset")
        self.move_button.clicked.connect(self.move_axis)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.setToolTip("Opacity of the flipped 180 degree image (red)")
        self.opacity.valueChanged.connect(self._on_opacity)
        self._opacity_value = QLabel()
        self.live_button = QPushButton("Back to Live")
        self.live_button.setToolTip("Remove the overlay, showing the live image")
        self.live_button.clicked.connect(self.clear)
        self._status = QLabel(
            "Take the 0/180 degree images, then drag the red image sideways to "
            "line it up with the grey one."
        )
        self._status.setWordWrap(True)

        # Labels, inputs, their units or values, then each row's button.
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.addWidget(self.summary, 0, 0, 1, 4)
        grid.addWidget(QLabel("Offset:"), 1, 0)
        grid.addWidget(self.offset, 1, 1)
        grid.addWidget(QLabel("mm"), 1, 2)
        grid.addWidget(self.move_button, 1, 3)
        grid.addWidget(QLabel("Overlay:"), 2, 0)
        grid.addWidget(self.opacity, 2, 1)
        grid.addWidget(self._opacity_value, 2, 2)
        grid.addWidget(self.live_button, 2, 3)
        layout = QVBoxLayout(self)
        layout.addLayout(grid)
        layout.addWidget(self._status)
        self._on_opacity(self.opacity.value())
        self._update()

    def show_images(self, images: AxisImages) -> None:
        """Overlay ``images`` on their camera, with the shift estimated."""
        self.clear()
        viewer = self._viewer_for(images.camera)
        if viewer is None:
            self._set_status(f"No viewer shows {images.camera}.", error=True)
            return
        try:
            shift = estimate_axis_shift(images.image0, images.image180)
        except ValueError as error:
            self._set_status(str(error), error=True)
            return
        self.overlay = AxisOverlay(
            viewer,
            images.image0,
            images.image180,
            shift,
            opacity=self.opacity.value() / 100,
            parent=self,
        )
        self.overlay.shift_changed.connect(self._update)
        self._camera = images.camera
        self._set_status(
            f"Overlay on {images.camera}: drag the red image sideways to refine "
            "the shift."
        )
        self._update()

    @Slot()
    def clear(self) -> None:
        """Remove the overlay, if any, showing the live image again."""
        if self.overlay is not None:
            self.overlay.remove()
            self.overlay.deleteLater()
            self.overlay = None
        self._update()

    def offset_for(self, shift: int) -> float | None:
        """Return the move, in mm, that centers the axis for ``shift``, if known."""
        pixel_size = self._camera_pixel_size()
        if pixel_size is None:
            return None
        return self._offset_sign * shift / 2 * pixel_size / 1000

    def _camera_pixel_size(self) -> float | None:
        return None if self._camera is None else self._pixel_size(self._camera)

    @Slot()
    def _update(self, *_) -> None:
        overlay = self.overlay
        for widget in (self.offset, self.move_button, self.opacity, self.live_button):
            widget.setEnabled(overlay is not None)
        if overlay is None:
            self.summary.setText("Shift: \u2014")
            self.offset.clear()
            return
        pixel_size = self._camera_pixel_size()
        microns = ""
        if pixel_size is not None:
            microns = f" ({overlay.shift * pixel_size:g} \u00b5m)"
        center = (overlay.width - 1) / 2
        self.summary.setText(
            f"Shift: {overlay.shift} px{microns}  \u00b7  Rotation axis at column "
            f"{overlay.axis_column:.1f} (center {center:.1f})"
        )
        offset = self.offset_for(overlay.shift)
        if offset is not None:
            self.offset.setText(f"{offset:.4f}")

    def offset_value(self) -> float | None:
        """Return the offset entered, in mm, or None if it isn't a number."""
        try:
            return float(self.offset.text())
        except ValueError:
            return None

    def refresh(self) -> None:
        """Show the offset again, e.g. after the pixel size changed."""
        self._update()

    def _on_opacity(self, value: int) -> None:
        self._opacity_value.setText(f"{value}%")
        if self.overlay is not None:
            self.overlay.set_opacity(value / 100)

    @Slot()
    def move_axis(self) -> None:
        """Move the offset motor by the offset shown."""
        if self.overlay is None:
            return
        if self._camera_pixel_size() is None:
            self._set_status(f"{self._camera} has no pixel size set.", error=True)
            return
        offset = self.offset_value()
        if offset is None:
            self._set_status("The offset isn't a number.", error=True)
            return
        try:
            self._move_by(self._offset_motor, offset)
        except Exception as error:
            self._set_status(f"Not moved: {error}", error=True)
            return
        self._set_status(
            f"Moving {self._offset_motor} by {offset:+.4f} mm; take the images "
            "again to check."
        )
        self.clear()

    def _set_status(self, message: str, *, error: bool = False) -> None:
        self._status.setText(message)
        self._status.setStyleSheet("color: #DB3526;" if error else "")
