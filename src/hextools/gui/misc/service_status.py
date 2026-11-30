"""A Qt widget showing a service's status and logs, with optional controls.

The widget is backend-agnostic: a :class:`ServiceBackend` reports the status,
streams the logs, and optionally starts, stops and restarts the service. The
widget polls the status, follows the logs, and enables only the buttons that
both the backend supports and make sense for the current state. Backends are
plain (blocking) Python, called on worker threads, so they need no Qt.

See :mod:`hextools.gui.misc.systemd_service` for a systemd backend.
"""

from __future__ import annotations

import abc
import enum
import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

from qtpy.QtCore import QObject, Qt, QTimer, Signal, Slot
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from hextools.gui._theme import CRIMSON, GOLDENROD, JADE, MID_GRAY
from hextools.gui._threading import FunctionWorker

logger = logging.getLogger(__name__)


class ServiceState(enum.Enum):
    """Coarse state of a service, which decides the actions offered."""

    RUNNING = "running"
    STARTING = "starting"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"
    UNKNOWN = "unknown"


class ServiceAction(enum.Enum):
    """Something a backend may be able to do to its service."""

    START = "start"
    STOP = "stop"
    RESTART = "restart"


@dataclass(frozen=True)
class ServiceMetrics:
    """Optional uptime and resource usage of a service; ``None`` if unknown.

    Parameters
    ----------
    started_at : float, optional
        When it last started, as a Unix time; the widget shows the uptime.
    pid : int, optional
        Main process id.
    cpu_seconds : float, optional
        Total CPU time used since it started; the widget also shows the
        usage between refreshes, as a percentage of one core.
    memory_bytes : int, optional
        Memory in use.
    memory_peak_bytes : int, optional
        Most memory used since it started.
    tasks : int, optional
        Number of processes and threads.
    restarts : int, optional
        Number of automatic restarts.
    """

    started_at: float | None = None
    pid: int | None = None
    cpu_seconds: float | None = None
    memory_bytes: int | None = None
    memory_peak_bytes: int | None = None
    tasks: int | None = None
    restarts: int | None = None


@dataclass(frozen=True)
class ServiceStatus:
    """A snapshot of a service's status.

    Parameters
    ----------
    state : ServiceState
        Coarse state.
    summary : str, optional
        One line for beside the state indicator, e.g. ``"active (running)"``.
        Defaults to the state's name.
    details : str, optional
        Everything else known about the service, shown verbatim.
    description : str, optional
        What the service is, shown as a tooltip.
    metrics : ServiceMetrics, optional
        Uptime and resource usage, if the backend knows them.
    """

    state: ServiceState
    summary: str = ""
    details: str = ""
    description: str = ""
    metrics: ServiceMetrics | None = None


class ServiceActionError(Exception):
    """An action failed.

    Parameters
    ----------
    message : str
        Why, for the user.
    not_authorized : bool, optional
        The user may not control the service, so the widget stops offering
        actions. Default: False.
    """

    def __init__(self, message: str, *, not_authorized: bool = False):
        super().__init__(message)
        self.not_authorized = not_authorized


class ServiceBackend(abc.ABC):
    """What a :class:`QtServiceStatus` needs to know about, and do to, a service.

    Every method may block; the widget calls them on worker threads.
    Only :meth:`status` is required. Override :attr:`actions` and
    :meth:`run_action` to offer controls, and :meth:`follow_logs` and
    :meth:`stop_following_logs` to show logs.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Name of the service."""

    @abc.abstractmethod
    def status(self) -> ServiceStatus:
        """Return the current status."""

    @property
    def actions(self) -> frozenset[ServiceAction]:
        """Actions :meth:`run_action` supports; none by default."""
        return frozenset()

    def run_action(self, action: ServiceAction) -> None:
        """Do ``action``, returning once it is done.

        Raises
        ------
        ServiceActionError
            If it failed.
        """
        raise ServiceActionError(f"{self.name} can't {action.value}.")

    def follow_logs(self, lines: int) -> Iterator[str]:
        """Yield the last ``lines`` log lines, then new ones as they are written.

        Called once, on a dedicated thread; it should keep yielding until
        :meth:`stop_following_logs` is called. Yields nothing by default.
        """
        return iter(())

    def stop_following_logs(self) -> None:  # noqa: B027 (optional hook)
        """Make :meth:`follow_logs` return soon; called from another thread."""


# Actions that make sense in each state.
_ACTIONS_BY_STATE: dict[ServiceState, frozenset[ServiceAction]] = {
    ServiceState.RUNNING: frozenset({ServiceAction.STOP, ServiceAction.RESTART}),
    # Stopping cancels a start that hangs, or a pending automatic restart.
    ServiceState.STARTING: frozenset({ServiceAction.STOP}),
    ServiceState.STOPPED: frozenset({ServiceAction.START}),
    ServiceState.FAILED: frozenset({ServiceAction.START}),
}

_STATE_COLORS = {
    ServiceState.RUNNING: JADE,
    ServiceState.STARTING: GOLDENROD,
    ServiceState.STOPPING: GOLDENROD,
    ServiceState.FAILED: CRIMSON,
}

_PROGRESS = {
    ServiceAction.START: "Starting\u2026",
    ServiceAction.STOP: "Stopping\u2026",
    ServiceAction.RESTART: "Restarting\u2026",
}


def format_duration(seconds: float) -> str:
    """``seconds`` as e.g. ``"3d 4h"``, ``"2h 05m"``, ``"4m 09s"`` or ``"12s"``."""
    seconds = max(0, int(seconds))
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_bytes(size: float) -> str:
    """``size`` in bytes with a binary prefix, e.g. ``"3.2 MiB"``."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024 or unit == "TiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


class _CpuRate:
    """CPU usage between successive cumulative CPU-time readings."""

    def __init__(self):
        self._last: tuple[float, float] | None = None

    def percent(self, cpu_seconds: float | None) -> float | None:
        now = time.monotonic()
        last, self._last = (
            self._last,
            (None if cpu_seconds is None else (cpu_seconds, now)),
        )
        if cpu_seconds is None or last is None or cpu_seconds < last[0]:
            return None  # first reading, or it restarted
        elapsed = now - last[1]
        return 100 * (cpu_seconds - last[0]) / elapsed if elapsed > 0 else None


class _LogFollower(QObject):
    """Runs a backend's ``follow_logs`` on its own thread, emitting each line."""

    line = Signal(str)
    ended = Signal(str)

    def __init__(self, backend: ServiceBackend, lines: int):
        super().__init__()
        self._backend = backend
        self._thread = threading.Thread(
            target=self._follow,
            args=(lines,),
            name=f"service-logs-{backend.name}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def _follow(self, lines: int) -> None:
        try:
            for text in self._backend.follow_logs(lines):
                self.line.emit(text)
        except Exception as error:
            logger.exception("Failed to follow the logs of %s", self._backend.name)
            self.ended.emit(f"[Stopped following the logs: {error}]")

    def stop(self) -> None:
        try:
            self._backend.stop_following_logs()
        except Exception:
            logger.exception("Failed to stop following the logs")
        self._thread.join(timeout=2)


class QtServiceStatus(QWidget):
    """A service's status and logs, with Start/Stop/Restart buttons.

    A button is enabled only if the backend supports its action and the
    action makes sense in the current state (e.g. Stop and Restart while
    running, Start once stopped or failed). If the backend supports no
    actions, or reports the user isn't authorized, all buttons stay disabled.

    Parameters
    ----------
    backend : ServiceBackend
        The service.
    confirm : bool, optional
        Ask before stopping or restarting. Default: True.
    poll_period : float, optional
        Seconds between status refreshes. Default: 2.
    log_lines : int, optional
        Log lines shown when the widget opens. Default: 200.
    max_log_lines : int, optional
        Older lines are dropped beyond this many. Default: 5000.
    show_metrics : bool, optional
        Show the uptime and resource usage the backend reports, in a row
        under the state. Default: True.
    start_if_stopped : bool, optional
        Start the service, without asking, if it is found stopped or failed
        when the widget opens and the backend can start it. Default: False.
    title : str, optional
        Group box title. Default: the backend's name.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        backend: ServiceBackend,
        *,
        confirm: bool = True,
        poll_period: float = 2.0,
        log_lines: int = 200,
        max_log_lines: int = 5000,
        show_metrics: bool = True,
        start_if_stopped: bool = False,
        title: str | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._backend = backend
        self._actions = backend.actions
        self._disabled_reason = (
            "" if self._actions else f"{backend.name} can only be monitored here."
        )
        self._confirm = confirm
        self._start_pending = start_if_stopped
        self._show_metrics = show_metrics
        self._cpu_rate = _CpuRate()
        self._cpu_percent: float | None = None
        self._status = ServiceStatus(ServiceState.UNKNOWN)
        self._action: ServiceAction | None = None
        self._status_worker: FunctionWorker | None = None
        self._action_worker: FunctionWorker | None = None
        self._closed = False

        self._indicator = QLabel("\u25cf")
        self._summary = QLabel("\u2014")
        self._summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        font = self._summary.font()
        font.setBold(True)
        self._summary.setFont(font)
        header = QHBoxLayout()
        header.addWidget(self._indicator)
        header.addWidget(self._summary, stretch=1)
        self._buttons: dict[ServiceAction, QPushButton] = {}
        for action in ServiceAction:
            button = QPushButton(action.value.capitalize())
            button.setEnabled(False)
            button.clicked.connect(lambda _=False, a=action: self._on_clicked(a))
            header.addWidget(button)
            self._buttons[action] = button

        self._error = QLabel()
        self._error.setWordWrap(True)
        self._error.setStyleSheet(f"color: {CRIMSON}")
        self._error.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._error.hide()

        self._metrics = QLabel()
        self._metrics.setWordWrap(True)
        self._metrics.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._metrics.hide()

        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self._details = QPlainTextEdit()
        self._details.setReadOnly(True)
        self._details.setFont(mono)
        self._details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setFont(mono)
        self._log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._log.setMaximumBlockCount(max_log_lines)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(_labelled("Status", self._details))
        splitter.addWidget(_labelled("Logs", self._log))
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        box_layout = QVBoxLayout()
        box_layout.addLayout(header)
        box_layout.addWidget(self._metrics)
        box_layout.addWidget(self._error)
        box_layout.addWidget(splitter, stretch=1)
        group_box = QGroupBox(title if title is not None else backend.name)
        group_box.setLayout(box_layout)
        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(group_box)

        self._show_status(self._status)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(int(poll_period * 1000))
        self._poll_timer.timeout.connect(self.refresh)
        self._poll_timer.start()
        self.refresh()

        # The uptime ticks between status refreshes.
        self._uptime_timer = QTimer(self)
        self._uptime_timer.setInterval(1000)
        self._uptime_timer.timeout.connect(self._show_metrics_row)
        if show_metrics:
            self._uptime_timer.start()

        self._logs = _LogFollower(backend, log_lines)
        self._logs.line.connect(self._append_log)
        self._logs.ended.connect(self._append_log)
        self._logs.start()

    @property
    def status(self) -> ServiceStatus:
        """The latest status."""
        return self._status

    @Slot()
    def refresh(self) -> None:
        """Fetch the status again, unless a fetch is already under way."""
        if self._closed or self._status_worker is not None:
            return
        worker = FunctionWorker(self._backend.status)
        worker.returned.connect(self._on_status)
        worker.errored.connect(self._on_status_error)
        self._status_worker = worker
        worker.start()

    def _on_status(self, status: ServiceStatus) -> None:
        self._status_worker = None
        if not self._closed:
            metrics = status.metrics
            self._cpu_percent = self._cpu_rate.percent(
                None if metrics is None else metrics.cpu_seconds
            )
            self._show_status(status)
            # Decide once the state is known; an unknown one may be transient.
            if self._start_pending and status.state is not ServiceState.UNKNOWN:
                self._start_pending = False
                if status.state in (ServiceState.STOPPED, ServiceState.FAILED):
                    self.run_action(ServiceAction.START)

    def _on_status_error(self, error: Exception) -> None:
        self._status_worker = None
        if not self._closed:
            self._show_status(
                ServiceStatus(
                    ServiceState.UNKNOWN, details=f"Status unavailable: {error}"
                )
            )

    def _show_status(self, status: ServiceStatus) -> None:
        self._status = status
        summary = status.summary or status.state.value
        if self._action is not None:
            summary = f"{_PROGRESS[self._action]} ({summary})"
        self._summary.setText(summary)
        self._summary.setToolTip(status.description)
        color = _STATE_COLORS.get(status.state, MID_GRAY)
        self._indicator.setStyleSheet(f"color: {color}")
        if status.details != self._details.toPlainText():
            self._details.setPlainText(status.details)
        self._show_metrics_row()

        sensible = _ACTIONS_BY_STATE.get(status.state, frozenset())
        for action, button in self._buttons.items():
            button.setEnabled(
                self._action is None and action in sensible & self._actions
            )
            button.setToolTip(self._disabled_reason)

    @Slot()
    def _show_metrics_row(self) -> None:
        metrics = self._status.metrics
        if not self._show_metrics or metrics is None:
            self._metrics.hide()
            return
        items = []
        if metrics.started_at is not None:
            items.append(f"Uptime {format_duration(time.time() - metrics.started_at)}")
        if metrics.cpu_seconds is not None:
            total = format_duration(metrics.cpu_seconds)
            items.append(
                f"CPU {total}"
                if self._cpu_percent is None
                else f"CPU {self._cpu_percent:.1f}% ({total} total)"
            )
        if metrics.memory_bytes is not None:
            memory = f"Memory {format_bytes(metrics.memory_bytes)}"
            if metrics.memory_peak_bytes is not None:
                memory += f" (peak {format_bytes(metrics.memory_peak_bytes)})"
            items.append(memory)
        if metrics.tasks is not None:
            items.append(f"Tasks {metrics.tasks}")
        if metrics.pid is not None:
            items.append(f"PID {metrics.pid}")
        if metrics.restarts is not None:
            items.append(f"Restarts {metrics.restarts}")
        self._metrics.setText("  \u00b7  ".join(items))
        self._metrics.setVisible(bool(items))

    def _on_clicked(self, action: ServiceAction) -> None:
        if self._confirm and action is not ServiceAction.START:
            verb = action.value.capitalize()
            answer = QMessageBox.question(
                self, f"{verb} {self._backend.name}", f"{verb} {self._backend.name}?"
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.run_action(action)

    def run_action(self, action: ServiceAction) -> None:
        """Start, stop or restart the service, if the backend supports it."""
        if action not in self._actions or self._action is not None or self._closed:
            return
        self._action = action
        self._error.hide()
        self._show_status(self._status)
        worker = FunctionWorker(self._backend.run_action, action)
        worker.returned.connect(lambda _: self._on_action_done(action, None))
        worker.errored.connect(lambda error: self._on_action_done(action, error))
        self._action_worker = worker
        worker.start()

    def _on_action_done(self, action: ServiceAction, error: Exception | None) -> None:
        self._action = None
        self._action_worker = None
        if self._closed:
            return
        if error is not None:
            if isinstance(error, ServiceActionError) and error.not_authorized:
                self._actions = frozenset()
                self._disabled_reason = str(error)
            self._error.setText(
                f"Could not {action.value} {self._backend.name}: {error}"
            )
            self._error.show()
        self._show_status(self._status)
        self.refresh()

    @Slot(str)
    def _append_log(self, line: str) -> None:
        scrollbar = self._log.verticalScrollBar()
        at_bottom = scrollbar.value() == scrollbar.maximum()
        self._log.appendPlainText(line)
        # Only follow new lines if the user hasn't scrolled up to read history.
        if at_bottom:
            scrollbar.setValue(scrollbar.maximum())

    def closeEvent(self, event):
        if not self._closed:
            self._closed = True
            self._poll_timer.stop()
            self._uptime_timer.stop()
            self._logs.stop()
        super().closeEvent(event)


def _labelled(text: str, widget: QWidget) -> QWidget:
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(QLabel(text))
    layout.addWidget(widget, stretch=1)
    return container
