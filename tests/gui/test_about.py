import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication  # noqa: E402

import hextools  # noqa: E402
from hextools.gui.about import QtAboutDialog  # noqa: E402
from hextools.gui.logo import bnl_logo  # noqa: E402


def test_about_describes_the_package_and_shows_the_logo():
    _app = QApplication.instance() or QApplication([])
    dialog = QtAboutDialog(
        "HEX Data Acquisition",
        "hextools",
        ("not-a-real-distribution",),
        logo=bnl_logo(),
    )
    try:
        assert "Tools for NSLS-II HEX beamline" in dialog.description.text()
        assert "not installed" in dialog.versions.text()
        assert hextools.__version__ in dialog.versions.text()
        assert dialog.logo is not None and dialog.logo.parent() is dialog
    finally:
        dialog.deleteLater()


def test_about_without_a_logo_or_docstring():
    _app = QApplication.instance() or QApplication([])
    dialog = QtAboutDialog("Nothing", "not_a_real_module")
    try:
        assert dialog.logo is None
        assert dialog.description.text() == ""
    finally:
        dialog.deleteLater()
