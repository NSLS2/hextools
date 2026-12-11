"""Forward records from a Python logger to Qt widgets."""

from __future__ import annotations

import logging
import weakref

from qtpy.QtCore import QObject, Signal
from qtpy.QtGui import QColor

#: Text color for each log level in the GUI.
LEVEL_QCOLORS: dict[int, QColor] = {
    logging.DEBUG: QColor("#3a9bd9"),
    logging.INFO: QColor("#27ae60"),
    logging.WARNING: QColor("#e0a800"),
    logging.ERROR: QColor("#e74c3c"),
    logging.CRITICAL: QColor("#c0392b"),
}


def level_color(levelno: int) -> QColor:
    """Color for ``levelno``, using the nearest standard level at or below it."""
    for level in sorted(LEVEL_QCOLORS, reverse=True):
        if levelno >= level:
            return LEVEL_QCOLORS[level]
    return LEVEL_QCOLORS[logging.DEBUG]


class _SignalHandler(logging.Handler):
    def __init__(self, watcher: LogWatcher, level: int):
        super().__init__(level)
        # Weakly, so the watcher, which keeps this handler, isn't in a cycle.
        self._watcher = weakref.ref(watcher)

    def emit(self, record: logging.LogRecord) -> None:
        watcher = self._watcher()
        if watcher is None:
            return
        try:
            watcher.record.emit(
                record.created, record.levelno, record.levelname, record.getMessage()
            )
        except RuntimeError:
            pass  # The watcher's Qt object was deleted.


class LogWatcher(QObject):
    """Emit ``record`` for each record logged to ``logger_name`` or its children.

    The signal carries ``(created, levelno, levelname, message)``. Records may be
    logged from any thread; Qt delivers the signal on the watcher's thread.
    ``logger_name`` None (or ``""``) watches the root logger: every record.
    """

    record = Signal(float, int, str, str)

    def __init__(
        self, logger_name: str | None = None, level: int = logging.NOTSET, parent=None
    ):
        super().__init__(parent)
        logger = logging.getLogger(logger_name or None)
        handler = _SignalHandler(self, level)
        logger.addHandler(handler)
        self._logger = logger
        self._handler = handler
        self.destroyed.connect(lambda *_: logger.removeHandler(handler))

    def close(self) -> None:
        """Stop watching now, rather than once deleted."""
        self._logger.removeHandler(self._handler)
