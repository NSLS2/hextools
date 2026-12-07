"""Run a function in a background thread while a window shows what it logs."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import QApplication, QMessageBox, QVBoxLayout, QWidget

from hextools.gui._threading import create_worker
from hextools.gui.log_view import QtLogView

_log = logging.getLogger(__name__)


class QtLoggedJob(QObject):
    """Run ``func(*args, **kwargs)`` in a background thread, showing its log.

    While the job runs the mouse shows a busy cursor, and a window titled
    ``title`` shows the records logged to ``logger`` (or its children). When the
    job ends the window closes and the cursor is restored; then ``on_exit`` is
    called with the job's result, or an error dialog shows what it raised.
    Finally ``finished`` is emitted, either way.

    Parameters
    ----------
    func : callable
        The job. Runs in a worker thread, so must not touch Qt widgets.
    *args, **kwargs
        Passed to ``func``.
    title : str
        Title of the log window, and of the error dialog if the job fails.
    logger : str, optional
        Name of the logger the window shows. None, the default, shows
        everything logged while the job runs.
    parent : QWidget, optional
        Parent of the log window and error dialog. The job is kept alive by it,
        so a job without a parent must be referenced by the caller until it ends.
    on_exit : callable, optional
        Called on the GUI thread with ``func``'s return value if it succeeds,
        e.g. to show the result.
    """

    #: Emitted once the job has ended and been cleaned up after; carries whether
    #: it succeeded.
    finished = Signal(bool)

    def __init__(
        self,
        func: Callable[..., Any],
        *args: Any,
        title: str,
        logger: str | None = None,
        parent: QWidget | None = None,
        on_exit: Callable[[Any], Any] | None = None,
        **kwargs: Any,
    ):
        super().__init__(parent)
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self.title = title
        self.logger = logger
        self._parent_widget = parent
        self._on_exit = on_exit
        self._worker = None
        self._window: QWidget | None = None
        self._log_view: QtLogView | None = None

    @property
    def running(self) -> bool:
        """Whether the job has started and not yet finished."""
        return self._worker is not None

    @property
    def window(self) -> QWidget | None:
        """The log window, while the job runs."""
        return self._window

    def start(self) -> None:
        """Open the log window and start the job; does nothing if it is running."""
        if self.running:
            return
        window = QWidget(self._parent_widget, Qt.WindowType.Window)
        window.setWindowTitle(self.title)
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        # Watch before the job starts, so none of its records are missed.
        self._log_view = QtLogView(self.logger, window, datefmt="%H:%M:%S")
        QVBoxLayout(window).addWidget(self._log_view)
        window.resize(700, 300)
        window.show()
        self._window = window
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.BusyCursor))
        _log.debug("Started job %r", self.title)
        self._worker = create_worker(
            self._func,
            *self._args,
            **self._kwargs,
            _connect={"returned": self._on_returned, "errored": self._on_errored},
        )

    def _end(self) -> None:
        QApplication.restoreOverrideCursor()
        if self._window is not None:
            self._window.close()
        self._window = None
        self._log_view = None
        self._worker = None

    def _on_returned(self, result: Any) -> None:
        self._end()
        _log.debug("Job %r finished", self.title)
        success = True
        if self._on_exit is not None:
            try:
                self._on_exit(result)
            except Exception as ex:
                success = False
                self._report(ex)
        self.finished.emit(success)

    def _on_errored(self, error: BaseException) -> None:
        self._end()
        self._report(error)
        self.finished.emit(False)

    def _report(self, error: BaseException) -> None:
        _log.error("Job %r failed: %s", self.title, error)
        QMessageBox.critical(
            self._parent_widget,
            f"{self.title} failed",
            f"{type(error).__name__}: {error}",
        )


def run_logged_job(
    func: Callable[..., Any],
    *args: Any,
    title: str,
    logger: str | None = None,
    parent: QWidget | None = None,
    on_exit: Callable[[Any], Any] | None = None,
    **kwargs: Any,
) -> QtLoggedJob:
    """Start a :class:`QtLoggedJob`, and return it; arguments are the same."""
    job = QtLoggedJob(
        func,
        *args,
        title=title,
        logger=logger,
        parent=parent,
        on_exit=on_exit,
        **kwargs,
    )
    job.start()
    return job
