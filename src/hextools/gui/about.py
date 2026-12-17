"""An About dialog: a title, a package's description, versions, and a logo."""

from __future__ import annotations

import html
import importlib
import inspect
import platform
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


def package_description(package: str) -> str:
    """Return the docstring of module ``package``, or ``""`` if it has none."""
    try:
        module = importlib.import_module(package)
    except ImportError:
        return ""
    return inspect.cleandoc(module.__doc__ or "")


def package_version(package: str) -> str:
    """Return the installed version of ``package``, or ``"not installed"``."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


class QtAboutDialog(QDialog):
    """Describes an application: its title, description, versions and logo.

    Parameters
    ----------
    title : str
        The application's name, shown as the heading and in the window title.
    package : str
        Importable package whose docstring is the description; its version is
        listed first.
    versions : Sequence[str], optional
        Other distributions whose versions are listed, after Python's.
    logo : QWidget, optional
        Shown to the left of the text, e.g. a :class:`~hextools.gui.logo.QtLogo`.
        The dialog takes ownership of it.
    """

    def __init__(
        self,
        title: str,
        package: str,
        versions: Sequence[str] = (),
        *,
        logo: QWidget | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"About {title}")

        self.description = QLabel(package_description(package))
        self.description.setWordWrap(True)
        self.description.setTextFormat(Qt.TextFormat.PlainText)

        rows = [("python", platform.python_version())]
        rows += [(name, package_version(name)) for name in (package, *versions)]
        self.versions = QLabel(
            "<h3>Software Versions</h3>"
            + "<table>"
            + "".join(
                f"<tr><td><b>{html.escape(name)}</b></td>"
                f"<td>&nbsp;&nbsp;{html.escape(ver)}</td></tr>"
                for name, ver in rows
            )
            + "</table>"
        )
        self.versions.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        text = QVBoxLayout()
        text.addWidget(QLabel(f"<h3>{html.escape(title)}</h3>"))
        if self.description.text():
            text.addWidget(self.description)
        text.addWidget(self.versions)
        text.addStretch()

        body = QHBoxLayout()
        self.logo = logo
        if logo is not None:
            body.addWidget(logo, alignment=Qt.AlignmentFlag.AlignTop)
            body.addSpacing(12)
        body.addLayout(text, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addLayout(body)
        layout.addWidget(buttons)
