"""An interactive plot of a tomography rotation-axis alignment check."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QLabel, QVBoxLayout, QWidget

from hextools.plans.tomography.alignment import AlignmentResult, draw_alignment


class QtAlignmentPlot(QWidget):
    """A window showing an alignment result, with matplotlib's zoom and pan.

    The projections' overlay with the sphere centers and fitted path on it,
    beside the numbered centers and the path, under the fitted roll and tilt.

    Parameters
    ----------
    result : AlignmentResult
        What :func:`~hextools.plans.tomography.alignment.check_alignment` found.
    parent : QWidget, optional
        Kept above, though it's its own window.
    title : str, optional
        Window title; default: "Rotation Axis Alignment: <detector>".
    """

    def __init__(
        self,
        result: AlignmentResult,
        parent: QWidget | None = None,
        title: str | None = None,
    ):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(title or f"Rotation Axis Alignment: {result.detector}")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.result = result

        summary = QLabel(
            f"{result.detector}: roll {result.roll_angle:.4f} deg, "
            f"tilt {result.tilt_angle:.4f} deg, maximum y-difference "
            f"{result.max_y_difference:.2f} px ({result.method} fit, "
            f"{len(result.x_centers)} projections)"
        )
        summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.figure = Figure(figsize=(12, 5), layout="constrained")
        overlay_ax, centers_ax = self.figure.subplots(1, 2)
        draw_alignment(result, overlay_ax, centers_ax)
        canvas = FigureCanvasQTAgg(self.figure)

        layout = QVBoxLayout(self)
        layout.addWidget(summary)
        layout.addWidget(NavigationToolbar2QT(canvas, self))
        layout.addWidget(canvas, stretch=1)
        self.resize(1200, 600)
