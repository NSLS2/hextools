"""Run a function in a background thread while a window shows what it logs."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from qtpy.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import QApplication, QMessageBox, QVBoxLayout, QWidget

from hextools.gui._threading import create_worker
from hextools.gui.log_view import QtLogView
from hextools.gui.log_watcher import LogWatcher

_log = logging.getLogger(__name__)


class _GuiCaller(QObject):
    """Runs the calls it is sent on the thread it lives on: the GUI thread."""

    call = Signal(object)

    def __init__(self):
        super().__init__()
        self.call.connect(self._run)

    @Slot(object)
    def _run(self, request: tuple[Callable[..., Any], tuple, dict, Future]) -> None:
        func, args, kwargs, future = request
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(func(*args, **kwargs))
        except BaseException as error:
            future.set_exception(error)


_gui_caller: _GuiCaller | None = None
_gui_caller_lock = threading.Lock()


def run_in_gui_thread(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``func(*args, **kwargs)`` on the GUI thread, wait, and return its result.

    For a job's worker thread, e.g. to run a plan, as the in-process RunEngine
    runs plans on the GUI thread. On the GUI thread, ``func`` is just called.
    Raises what ``func`` raised.
    """
    global _gui_caller
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("No QApplication to run on")
    if QThread.currentThread() == app.thread():
        return func(*args, **kwargs)
    with _gui_caller_lock:
        if _gui_caller is None:
            caller = _GuiCaller()
            caller.moveToThread(app.thread())
            _gui_caller = caller
        gui_caller = _gui_caller
    future: Future = Future()
    gui_caller.call.emit((func, args, kwargs, future))
    return future.result()


#: Jobs started and not yet ended, kept alive here.
_ACTIVE_JOBS: set[QtLoggedJob] = set()


class QtLoggedJob(QObject):
    """Run ``func(*args, **kwargs)`` in a background thread, showing its log.

    While the job runs the mouse shows a busy cursor, and a window titled
    ``title`` shows the records logged to ``logger`` (or its children); or,
    given a ``log_view``, it is cleared and they are added to it. When the job
    ends the cursor is restored, and ``on_exit`` is called with the job's
    result; if it (or ``on_exit``) raised, the error is added to the log and an
    error dialog shows it. The window closes, unless the job failed, so its log
    can be read. Finally ``finished`` is emitted, either way.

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
        Parent of the log window and error dialog. Once started, the job keeps
        itself alive until it has ended and emitted ``finished``; it is not
        a Qt child of ``parent``, so callers needn't delete it.
    on_exit : callable, optional
        Called on the GUI thread with ``func``'s return value if it succeeds,
        e.g. to show the result.
    log_view : QtLogView, optional
        An existing view to add the job's records to, instead of a window;
        e.g. one with ``watch=False`` beside the controls that start the job.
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
        log_view: QtLogView | None = None,
        **kwargs: Any,
    ):
        super().__init__()
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self.title = title
        self.logger = logger
        self._parent_widget = parent
        self._on_exit = on_exit
        self._worker = None
        #: What the job (or ``on_exit``) raised, once it has failed.
        self.error: BaseException | None = None
        self._window: QWidget | None = None
        self._given_log_view = log_view
        self._log_view: QtLogView | None = None
        self._watcher: LogWatcher | None = None

    @property
    def running(self) -> bool:
        """Whether the job has started and not yet finished."""
        return self._worker is not None

    @property
    def window(self) -> QWidget | None:
        """The log window, while the job runs; None with a ``log_view``."""
        return self._window

    @property
    def log_view(self) -> QtLogView | None:
        """The view the job's records are shown in, while it runs."""
        return self._log_view

    def start(self) -> None:
        """Start showing the log and start the job; does nothing if it is running."""
        if self.running:
            return
        self.error = None
        # Watch before the job starts, so none of its records are missed.
        if self._given_log_view is not None:
            self._log_view = self._given_log_view
            self._log_view.clear()
            self._watcher = LogWatcher(self.logger, parent=self)
            self._watcher.record.connect(self._log_view.add_record)
        else:
            window = QWidget(self._parent_widget, Qt.WindowType.Window)
            window.setWindowTitle(self.title)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self._log_view = QtLogView(self.logger, window, datefmt="%H:%M:%S")
            QVBoxLayout(window).addWidget(self._log_view)
            window.resize(700, 300)
            window.show()
            self._window = window
        _ACTIVE_JOBS.add(self)
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.BusyCursor))
        _log.debug("Started job %r", self.title)
        self._worker = create_worker(
            self._func,
            *self._args,
            **self._kwargs,
            _connect={"returned": self._on_returned, "errored": self._on_errored},
        )

    def _end(self, keep_window: bool = False) -> None:
        QApplication.restoreOverrideCursor()
        if self._window is not None and not keep_window:
            self._window.close()
        if self._watcher is not None:
            # Closed now; deleted with the job, its Qt parent.
            self._watcher.close()
        self._window = None
        self._watcher = None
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
                self.error = ex
                self._log_error(self._given_log_view, ex)
                self._report(ex)
        self._finish(success)

    def _on_errored(self, error: BaseException) -> None:
        self.error = error
        self._log_error(self._log_view, error)
        self._end(keep_window=True)
        self._report(error)
        self._finish(False)

    def _finish(self, success: bool) -> None:
        self.finished.emit(success)
        # Released once the emission is over, so it isn't deleted mid-signal.
        QTimer.singleShot(0, lambda: _ACTIVE_JOBS.discard(self))

    def _log_error(self, view: QtLogView | None, error: BaseException) -> None:
        if view is None:
            return
        view.add_record(
            time.time(),
            logging.ERROR,
            "ERROR",
            f"{self.title} failed: {type(error).__name__}: {error}",
        )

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
