"""An About dialog: a title, a package's description, versions, and a logo."""

from __future__ import annotations

import importlib
import inspect
import platform
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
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


def _split_description(package: str, doc: str) -> tuple[str, str]:
    """Split ``doc`` into its description and its copyright notice.

    Paragraphs starting "Copyright" are the notice; a leading ``"package:"``
    on the others, as in ``"hextools: Tools for ..."``, is dropped.
    """
    description, notice = [], []
    for paragraph in (p.strip() for p in doc.split("\n\n")):
        if not paragraph:
            continue
        if paragraph.lower().startswith("copyright"):
            notice.append(paragraph)
            continue
        prefix = f"{package}:"
        if paragraph.startswith(prefix):
            paragraph = paragraph[len(prefix) :].strip()
        description.append(paragraph)
    return "\n\n".join(description), "\n".join(notice)


def _separator() -> QFrame:
    line = QFrame()
    line.setObjectName("aboutSeparator")
    line.setFrameShape(QFrame.Shape.NoFrame)
    return line


class QtAboutDialog(QDialog):
    """Describes an application: its title, description, versions and logo.

    Parameters
    ----------
    title : str
        The application's name, shown as the heading and in the window title.
    package : str
        Importable package whose docstring is the description, and whose
        version is the application's. A docstring paragraph starting
        "Copyright" is shown as a notice at the bottom instead.
    versions : Sequence[str], optional
        Other distributions whose versions are listed, after Python's.
    logo : QWidget, optional
        Shown to the right of the title, e.g. a :class:`~hextools.gui.logo.QtLogo`.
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
        self.setObjectName("aboutDialog")
        self.setWindowTitle(f"About {title}")
        self._title = title
        self._version = package_version(package)
        self._components = [("Python", platform.python_version())] + [
            (name, package_version(name)) for name in versions
        ]
        text, notice = _split_description(package, package_description(package))

        # Header: the title over the version, then the logo on the right.
        self.logo = logo
        title_label = QLabel(title)
        title_label.setObjectName("aboutTitle")
        version_label = QLabel(f"Version {self._version}")
        version_label.setObjectName("aboutSubtitle")
        version_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        heading = QVBoxLayout()
        heading.setSpacing(2)
        heading.addWidget(title_label)
        heading.addWidget(version_label)
        header = QHBoxLayout()
        header.setSpacing(20)
        header.addLayout(heading, stretch=1)
        if logo is not None:
            header.addWidget(logo, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.description = QLabel(text)
        self.description.setWordWrap(True)
        self.description.setTextFormat(Qt.TextFormat.PlainText)

        # Components and their versions, aligned in two columns.
        section = QLabel("Software")
        section.setObjectName("aboutSectionHeader")
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(4)
        for row, (name, ver) in enumerate(self._components):
            name_label = QLabel(name)
            name_label.setObjectName("aboutFieldLabel")
            value = QLabel(ver)
            value.setObjectName("aboutFieldValue")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(name_label, row, 0)
            grid.addWidget(value, row, 1)
        grid.setColumnStretch(1, 1)

        self.notice = QLabel(notice)
        self.notice.setObjectName("aboutNotice")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)

        copy = QPushButton("Copy Version Info")
        copy.setToolTip("Copy the versions, e.g. for a bug report")
        copy.setAutoDefault(False)
        copy.clicked.connect(self.copy_version_info)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addWidget(copy)
        buttons.addStretch()
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(14)
        layout.addLayout(header)
        if text:
            layout.addWidget(self.description)
        layout.addWidget(_separator())
        layout.addWidget(section)
        layout.addLayout(grid)
        layout.addWidget(_separator())
        if notice:
            layout.addWidget(self.notice)
        layout.addLayout(buttons)
        self.setMinimumWidth(480)

    def version_info(self) -> str:
        """Return the title, version and component versions, one per line."""
        width = max(len(name) for name, _ in self._components)
        return "\n".join(
            [f"{self._title} {self._version}"]
            + [f"{name:<{width}}  {ver}" for name, ver in self._components]
        )

    def copy_version_info(self) -> None:
        """Copy :meth:`version_info` to the clipboard."""
        QApplication.clipboard().setText(self.version_info())
