import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.alignment_plot import QtAlignmentPlot  # noqa: E402
from hextools.plans.tomography import alignment  # noqa: E402
from hextools.sim import AlignmentBallRenderer  # noqa: E402


@pytest.fixture(scope="module")
def result() -> alignment.AlignmentResult:
    renderer = AlignmentBallRenderer(np.random.default_rng(0))
    projections = np.stack(
        [
            renderer.render(1.0, 0.0, 1.0, -0.5, angle, 5.0, True, None, xsize=512)
            for angle in np.linspace(0, 360, 37)
        ]
    )[:, np.newaxis]
    return alignment.check_alignment(
        projections, top_crop=0, bottom_crop=0, show_plots=False
    )


def test_the_plot_shows_the_centers_and_fit(result):
    _app = QApplication.instance() or QApplication([])
    plot = QtAlignmentPlot(result)
    try:
        overlay_ax, centers_ax = plot.figure.axes
        # The overlay image, then the 37 centers and the fitted path, on both.
        assert overlay_ax.images
        for ax in (overlay_ax, centers_ax):
            x, y = ax.lines[0].get_data()
            np.testing.assert_allclose(x, result.x_centers)
            assert len(ax.lines[-1].get_xdata()) > 2  # the fitted path
        assert f"{result.roll_angle:.4f}" in centers_ax.get_title()
    finally:
        plot.close()
