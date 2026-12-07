"""A Qt view of log records, color-coded by level."""

from __future__ import annotations

import html
import logging
from datetime import datetime

from qtpy.QtCore import Slot
from qtpy.QtGui import QFont, QFontDatabase
from qtpy.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

from hextools.gui.log_watcher import LogWatcher, level_color


def monospace_font() -> QFont:
    """Return the system's fixed-width font, for logs and tables of values."""
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)


def record_html(
    created: float, levelno: int, levelname: str, message: str, datefmt: str
) -> str:
    """Return one log line as HTML, with only the level name colored."""
    color = level_color(levelno).name()
    return (
        f"[{datetime.fromtimestamp(created):{datefmt}}] "
        f'<span style="color:{color}">{html.escape(levelname)}</span>: '
        f"{html.escape(message)}"
    )


class QtLogView(QWidget):
    """The records logged to a Python logger, or its children, color-coded by level.

    New lines are followed unless the view is scrolled up to read earlier ones.

    Parameters
    ----------
    logger : str, optional
        Name of the logger to watch, e.g. ``"hextools.plans"``; None, the
        default, watches the root logger: everything logged in the process.
    parent : QWidget, optional
        Parent widget.
    level : int, optional
        Least severe level shown. Default: everything the logger passes on.
    watch : bool, optional
        Whether to watch ``logger``. A subclass that shows records from
        elsewhere passes False, and adds them with :meth:`add_record`.
    datefmt : str, optional
        Format of each line's timestamp.
    max_lines : int, optional
        Oldest lines are dropped beyond this many.
    """

    def __init__(
        self,
        logger: str | None = None,
        parent=None,
        *,
        level: int = logging.NOTSET,
        watch: bool = True,
        datefmt: str = "%Y-%m-%d %H:%M:%S",
        max_lines: int = 20000,
    ):
        super().__init__(parent)
        self.logger = logger
        self._datefmt = datefmt
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setFont(monospace_font())
        self._log.setMaximumBlockCount(max_lines)
        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(self._log)
        if watch:
            self._watcher = LogWatcher(logger, level, self)
            self._watcher.record.connect(self.add_record)

    def text(self) -> str:
        """Return every line shown, as plain text."""
        return self._log.toPlainText()

    @Slot(float, int, str, str)
    def add_record(
        self, created: float, levelno: int, levelname: str, message: str
    ) -> None:
        """Show a record, given as ``(created, levelno, levelname, message)``."""
        self._append(record_html(created, levelno, levelname, message, self._datefmt))

    def add_heading(self, text: str) -> None:
        """Show a line of ``text`` among the records, e.g. what follows is from."""
        self._append(html.escape(text))

    def _append(self, line: str) -> None:
        scrollbar = self._log.verticalScrollBar()
        at_bottom = scrollbar.value() == scrollbar.maximum()
        self._log.appendHtml(line)
        # Only follow new lines if the user hasn't scrolled up to read history.
        if at_bottom:
            scrollbar.setValue(scrollbar.maximum())
