import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.logo import bnl_logo  # noqa: E402
from hextools.gui.theme_switch import _notifier  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_a_logo_follows_the_theme_unless_on_an_accent_background(app):
    logo = bnl_logo()
    on_bar = bnl_logo(on_accent=True)
    try:
        # Emitted directly: set_theme would also save the choice.
        _notifier().changed.emit("light")
        assert logo.image.name == "bnl-logo.svg"
        _notifier().changed.emit("dark")
        assert logo.image.name == "bnl-logo-white.svg"
        _notifier().changed.emit("light")
        assert on_bar.image.name == "bnl-logo-white.svg"
    finally:
        logo.close()
        on_bar.close()


def test_a_logo_is_as_tall_as_asked_and_keeps_its_aspect_ratio(app):
    logo = bnl_logo(height=40)
    try:
        hint = logo.sizeHint()
        assert hint.height() == 40
        # The BNL logo's SVG is 570.5 x 142.9.
        assert abs(hint.width() - 40 * 570.5 / 142.9) <= 1.5
        logo.setContentsMargins(0, 0, 8, 0)
        assert logo.sizeHint().width() == hint.width() + 8
    finally:
        logo.close()
