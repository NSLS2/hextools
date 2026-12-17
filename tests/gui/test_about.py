import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication  # noqa: E402

import hextools  # noqa: E402
from hextools.gui.about import QtAboutDialog  # noqa: E402
from hextools.gui.logo import bnl_logo  # noqa: E402


def test_about_describes_the_package_and_shows_the_logo():
    app = QApplication.instance() or QApplication([])
    dialog = QtAboutDialog(
        "HEX Data Acquisition",
        "hextools",
        ("not-a-real-distribution",),
        logo=bnl_logo(),
    )
    try:
        # The docstring's "hextools:" prefix and copyright are split off.
        assert dialog.description.text() == "Tools for NSLS-II HEX beamline"
        assert dialog.notice.text().startswith("Copyright")
        assert dialog.logo is not None and dialog.logo.parent() is dialog

        info = dialog.version_info()
        assert info.splitlines()[0] == f"HEX Data Acquisition {hextools.__version__}"
        assert "not installed" in info
        dialog.copy_version_info()
        assert app.clipboard().text() == info  # type: ignore[union-attr]
    finally:
        dialog.deleteLater()


def test_about_without_a_logo_or_docstring():
    _app = QApplication.instance() or QApplication([])
    dialog = QtAboutDialog("Nothing", "not_a_real_module")
    try:
        assert dialog.logo is None
        assert dialog.description.text() == ""
        assert dialog.notice.text() == ""
    finally:
        dialog.deleteLater()
