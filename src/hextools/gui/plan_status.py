"""Widgets showing the running plan, its natural-language narration, and history."""

from __future__ import annotations

import atexit
import html
import logging
import threading
import weakref
from datetime import datetime
from typing import Any

from bluesky_tiled_plugins.streaming import TiledBestEffortStreamer
from bluesky_tiled_plugins.streaming.best_effort import (
    PeakResults,
    _LinePlotter,  # noqa: PLC2701
    _ScatterPlotter,  # noqa: PLC2701
    _TablePrinter,  # noqa: PLC2701
)
from bluesky_tiled_plugins.streaming.hints import SEQ_NUM, TIME
from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import Qt, QTimer, Slot
from qtpy.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from qtpy.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from hextools.gui._client_signals import (
    QtCurrentPlan,
    QtLogRecords,
    QtPlanHistoryChanges,
    QtQueueStatus,
    QtRunEngineState,
)
from hextools.gui._elided_label import ElidedLabel
from hextools.gui.log_watcher import level_color
from hextools.gui.plan_errors import show_plan_error
from hextools.gui.plan_summary import QtPlanSummary
from hextools.gui.plan_widget import QtPlanWidget
from hextools.gui.run_engine_clients import (
    HistoryItem,
    PlanInfo,
    QueueError,
    QueueItem,
    RunEngineClient,
)

_NO_PLAN = "\u2014"  # em dash
_NOT_APPLICABLE = "N/A"

logger = logging.getLogger(__name__)


def _monospace_font() -> QFont:
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)


_STATE_COLORS = {
    "running": QColor("#2e9e44"),
    "paused": QColor("#e0a000"),
    "panicked": QColor("#d32f2f"),
}
_TRANSITION_COLOR = QColor(
    "#e0a000"
)  # pausing, stopping, aborting, halting, suspending


class _RunEngineStateIndicator(QWidget):
    """Spinning arc while the RunEngine works, pause bars when paused.

    Nothing is drawn when idle.
    """

    def __init__(self, size: int = 18, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._state = "idle"
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._advance)

    def set_state(self, state: str):
        self._state = state
        spinning = state not in ("idle", "paused", "panicked")
        if spinning and not self._timer.isActive():
            self._timer.start()
        elif not spinning:
            self._timer.stop()
        self.update()

    def _advance(self):
        self._angle = (self._angle + 12) % 360
        self.update()

    def paintEvent(self, event):
        if self._state == "idle":
            return
        color = _STATE_COLORS.get(self._state, _TRANSITION_COLOR)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(color, 2.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        rect = self.rect().adjusted(3, 3, -3, -3)
        if self._state == "paused":
            x1, x2 = rect.left() + 2, rect.right() - 2
            painter.drawLine(x1, rect.top(), x1, rect.bottom())
            painter.drawLine(x2, rect.top(), x2, rect.bottom())
        elif self._state == "panicked":
            painter.drawEllipse(rect)
        else:
            painter.drawArc(rect, -self._angle * 16, 270 * 16)


class QtPlanStatus(QWidget):
    """Compact summary: plan name, scan ids, and the latest INFO-or-above log message.

    When the plan runs another plan that opens a run under a different name, that inner
    plan and the current run's scan id are shown too, updating with each new run.
    Log messages are the RunEngine client's.
    """

    def __init__(self, re_client: RunEngineClient, parent=None):
        super().__init__(parent)
        # Single lines that never resize the header; long values show on hover.
        self._plan = ElidedLabel(_NO_PLAN)
        self._inner_plan = ElidedLabel(_NO_PLAN)
        self._scan_id = ElidedLabel(_NO_PLAN)
        self._inner_scan_id = ElidedLabel(_NO_PLAN)
        self._last = ElidedLabel(_NO_PLAN, max_lines=2)
        self._last.setMinimumWidth(240)
        self._outer_name = ""
        self._start_time: float | None = None

        self._indicator = _RunEngineStateIndicator()
        self._state = QLabel()
        state_row = QHBoxLayout()
        state_row.setContentsMargins(0, 0, 0, 0)
        state_row.addWidget(self._indicator)
        state_row.addWidget(self._state, stretch=1)

        # Inner plan and scan ID share the outer ones' rows, so nesting adds none.
        self._inner_plan_caption = QLabel("Inner plan:")
        self._inner_scan_id_caption = QLabel("Inner scan ID:")
        plan_row = QHBoxLayout()
        plan_row.setContentsMargins(0, 0, 0, 0)
        plan_row.addWidget(self._plan, stretch=1)
        plan_row.addWidget(self._inner_plan_caption)
        plan_row.addWidget(self._inner_plan, stretch=1)
        scan_id_row = QHBoxLayout()
        scan_id_row.setContentsMargins(0, 0, 0, 0)
        scan_id_row.addWidget(self._scan_id, stretch=1)
        scan_id_row.addWidget(self._inner_scan_id_caption)
        scan_id_row.addWidget(self._inner_scan_id, stretch=1)

        form = QFormLayout()
        form.setContentsMargins(8, 6, 8, 6)
        form.addRow("RunEngine:", state_row)
        form.addRow("Plan:", plan_row)
        form.addRow("Scan ID:", scan_id_row)
        form.addRow("Last step:", self._last)
        self._set_inner_visible(False)

        group_box = QGroupBox("Plan Status")
        group_box.setLayout(form)
        vbox = QVBoxLayout()
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(group_box)
        self.setLayout(vbox)

        self._re_state = QtRunEngineState(re_client, self)
        self._re_state.changed.connect(self._on_state_changed)
        self._current_plan = QtCurrentPlan(re_client, self)
        self._current_plan.changed.connect(self._on_plan_changed)
        self._on_state_changed(re_client.state)
        self._on_plan_changed(re_client.current_plan())
        self._logs = QtLogRecords(re_client, self)
        self._logs.record.connect(self._on_record)

    def _set_inner_visible(self, visible: bool):
        for widget in (
            self._inner_plan_caption,
            self._inner_plan,
            self._inner_scan_id_caption,
            self._inner_scan_id,
        ):
            widget.setVisible(visible)

    @Slot(object)
    def _on_plan_changed(self, plan: PlanInfo | None):
        # Keep showing the last plan once it finishes.
        if plan is None:
            return
        if plan.start_time != self._start_time or plan.name != self._outer_name:
            self._start_time = plan.start_time
            self._outer_name = plan.name
            self._last.setText(_NO_PLAN)
        self._plan.setText(plan.name)
        scan_ids = [
            _NO_PLAN if r.scan_id is None else str(r.scan_id) for r in plan.runs
        ]
        self._scan_id.setText(", ".join(scan_ids) or _NO_PLAN)
        inner = [r for r in plan.runs if r.plan_name and r.plan_name != plan.name]
        if inner:
            run = inner[-1]
            self._inner_plan.setText(run.plan_name or _NO_PLAN)
            self._inner_scan_id.setText(
                _NO_PLAN if run.scan_id is None else str(run.scan_id)
            )
        else:
            self._inner_plan.setText(_NO_PLAN)
            self._inner_scan_id.setText(_NO_PLAN)
        self._set_inner_visible(bool(inner))

    @Slot(str)
    def _on_state_changed(self, state: str):
        self._indicator.set_state(state)
        self._indicator.setVisible(state != "idle")
        self._state.setText(state.capitalize())
        font = self._state.font()
        font.setBold(state != "idle")
        self._state.setFont(font)

    @Slot(float, int, str, str)
    def _on_record(self, created: float, levelno: int, levelname: str, message: str):
        if levelno >= logging.INFO:
            self._last.setText(message)

    def closeEvent(self, event):
        self._re_state.stop()
        self._current_plan.stop()
        self._logs.stop()
        super().closeEvent(event)


class _QtTable(_TablePrinter):
    """A ``_TablePrinter`` that fills a table widget instead of printing text."""

    def __init__(
        self, columns: list[str], data_keys: dict[str, Any], table: QTableWidget
    ):
        super().__init__(columns, data_keys, out=lambda _line: None)
        self._table = table

    def header(self) -> None:
        headers = [SEQ_NUM, TIME, *self.columns]
        self._table.setColumnCount(len(headers))
        self._table.setHorizontalHeaderLabels(headers)

    def row(self, row: Any) -> None:
        when = datetime.fromtimestamp(row[TIME]).strftime("%H:%M:%S.%f")[:10]
        cells = [
            str(int(row[SEQ_NUM])),
            when,
            *(self._format(c, row.get(c)) for c in self.columns),
        ]
        scrollbar = self._table.verticalScrollBar()
        at_bottom = scrollbar.value() == scrollbar.maximum()
        index = self._table.rowCount()
        self._table.insertRow(index)
        for column, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self._table.setItem(index, column, item)
        if at_bottom:
            self._table.scrollToBottom()

    def footer(self) -> None:
        pass


class _QtLinePlotter(_LinePlotter):
    """``_LinePlotter`` drawing on a given figure instead of a pyplot one."""

    def __init__(
        self,
        fig: Figure,
        x_key: str,
        y_keys: list[str],
        label: str,
        x_offset: float,
    ):
        self.x_key, self.y_keys, self.x_offset = x_key, y_keys, x_offset
        self.fig = fig
        # Overplot on a figure with the same layout, as the streamer does.
        if len(fig.axes) != len(y_keys):
            fig.clf()
            fig.subplots(len(y_keys), 1, sharex=True, squeeze=False)
        self.axes = fig.axes
        self.x = []
        self.y = {k: [] for k in y_keys}
        self.lines = {}
        for ax, key in zip(self.axes, y_keys, strict=False):
            ax.set_ylabel(key)
            (self.lines[key],) = ax.plot([], [], "o-", label=label)
            ax.legend(loc="best")
        self.axes[-1].set_xlabel(x_key)


class _QtScatterPlotter(_ScatterPlotter):
    """``_ScatterPlotter`` drawing on a given figure instead of a pyplot one."""

    def __init__(
        self, fig: Figure, x_key: str, y_key: str, z_keys: list[str], label: str
    ):
        self.x_key, self.y_key, self.z_keys = x_key, y_key, z_keys
        self.fig = fig
        fig.clf()
        axes = fig.subplots(1, len(z_keys), squeeze=False)[0]
        self.xy = []
        self.z = {k: [] for k in z_keys}
        self.collections = {}
        for ax, key in zip(axes, z_keys, strict=False):
            self.collections[key] = ax.scatter([], [], c=[], cmap="viridis")
            ax.set(title=f"{key} [{label}]", xlabel=x_key, ylabel=y_key)
            fig.colorbar(self.collections[key], ax=ax)


class _QtBestEffortStreamer(TiledBestEffortStreamer):
    """``TiledBestEffortStreamer`` that renders into a ``QtPlanProgressView``."""

    def __init__(self, container: Any, view: QtPlanProgressView):
        # The view shows tables and plots, not the text the streamer would print.
        super().__init__(container, out=lambda _line: None)
        self._view = view

    def _handle_start(self, run_uid: str, start: dict[str, Any]) -> None:
        self._view.clear_tables()
        super()._handle_start(run_uid, start)

    def _new_stream(self, run: Any, update: Any) -> Any:
        # Let the streamer do everything but the text table, then add a Qt one.
        table_enabled, self._table_enabled = self._table_enabled, False
        try:
            stream = super()._new_stream(run, update)
        finally:
            self._table_enabled = table_enabled
        if table_enabled and update.stream_name not in self.noplot_streams:
            stream.table = _QtTable(
                list(update.fields),
                update.descriptor.get("data_keys", {}),
                self._view.add_table(update.stream_name),
            )
            stream.table.header()
        return stream

    def _make_plotter(self, run: Any, dim_fields: list[str], y_keys: list[str]):
        if not y_keys:
            return None
        label = str(run.start.get("scan_id", run.uid[:8]))
        names = " ".join(sorted(y_keys))
        if len(dim_fields) == 1:
            x_key = dim_fields[0]
            x_offset = run.start.get("time", 0.0) if x_key == TIME else 0.0
            figure = self._view.figure(f"{names} vs {x_key}")
            return _QtLinePlotter(figure, x_key, y_keys, label, x_offset)
        if len(dim_fields) == 2:
            x_key, y_key = dim_fields
            figure = self._view.figure(f"{names} vs {x_key} {y_key}")
            return _QtScatterPlotter(figure, x_key, y_key, y_keys, label)
        return None


def _disconnect_before_tiled_servers_stop(streamer: TiledBestEffortStreamer) -> None:
    """Disconnect ``streamer`` at exit, before in-process Tiled servers stop.

    ``tiled.client.simple`` (used in mock mode) stops its server in a threading
    atexit hook, which runs before the regular atexit hook that closes the GUI.
    Disconnecting after that makes Tiled's reconnecting subscription threads
    raise ``RuntimeError: Cannot be restarted once stopped``. These hooks run
    last-registered first, and the server is started before the GUI, so this
    one runs first.
    """
    streamer_ref = weakref.ref(streamer)

    def disconnect():
        if (alive := streamer_ref()) is not None:
            try:
                alive.disconnect()
            except Exception:
                logger.exception("Failed to disconnect from Tiled")

    # Private, but the hook tiled itself uses; fall back to a regular atexit hook.
    register = getattr(threading, "_register_atexit", atexit.register)
    register(disconnect)


class QtPlanProgressView(QWidget):
    """Live tables and plots of each run, streamed from Tiled.

    The Qt counterpart of bluesky-tiled-plugins' ``TiledBestEffortStreamer``:
    the same live table, plots and peak statistics, rebuilt from what
    ``TiledWriter`` writes into ``tiled_client``. Each stream's table is a tab
    (the tab bar shows only with several), replaced when a new run starts.
    Figures are tabs beside the tables, hidden until the first one is drawn,
    and are reused (overplotted) like pyplot figures. Rows appear as soon as
    ``TiledWriter`` writes them, so give it ``batch_size=1``.

    Parameters
    ----------
    tiled_client : tiled.client.container.Container
        Direct parent of the ``BlueskyRun`` nodes that ``TiledWriter`` creates.
    """

    _POLL_INTERVAL_MS = 100

    def __init__(self, tiled_client: Any, parent=None):
        super().__init__(parent)
        self._tables = QTabWidget()
        self._tables.setTabBarAutoHide(True)
        self._error = QLabel()
        self._error.setWordWrap(True)
        self._error.hide()

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self._error)
        left_layout.addWidget(self._tables, stretch=1)

        self._figure_tabs = QTabWidget()
        self._figure_tabs.setTabsClosable(True)
        self._figure_tabs.tabCloseRequested.connect(self._close_figure)
        self._figure_tabs.hide()
        self._figures: dict[str, tuple[Figure, QWidget]] = {}

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.addWidget(left)
        self._splitter.addWidget(self._figure_tabs)

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(self._splitter)

        self._timer = QTimer(self)
        self._timer.setInterval(self._POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._process_events)
        self._streamer: _QtBestEffortStreamer | None = _QtBestEffortStreamer(
            tiled_client, self
        )
        try:
            self._streamer.start()
        except Exception as error:
            logger.exception("Could not subscribe to live runs in Tiled")
            self._error.setText(f"Could not subscribe to live runs in Tiled: {error}")
            self._error.show()
            self._streamer = None
        else:
            self._timer.start()
            _disconnect_before_tiled_servers_stop(self._streamer)

    @property
    def peaks(self) -> PeakResults | None:
        """Peak statistics of the last finished run's line plots, like ``bec.peaks``."""
        return None if self._streamer is None else self._streamer.peaks

    def clear_tables(self) -> None:
        """Remove every stream's table."""
        while self._tables.count():
            widget = self._tables.widget(0)
            self._tables.removeTab(0)
            if widget is not None:
                widget.deleteLater()

    def add_table(self, stream_name: str) -> QTableWidget:
        """Return a new, empty table for a stream, shown in its own tab."""
        table = QTableWidget(0, 0)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        table.setFont(_monospace_font())
        self._tables.addTab(table, stream_name)
        return table

    def figure(self, name: str) -> Figure:
        """Return the figure called ``name``, creating its tab if needed."""
        if name not in self._figures:
            figure = Figure(layout="constrained")
            figure.set_label(name)
            canvas = FigureCanvasQTAgg(figure)
            plot = QWidget()
            plot_layout = QVBoxLayout(plot)
            plot_layout.setContentsMargins(0, 0, 0, 0)
            plot_layout.addWidget(NavigationToolbar2QT(canvas, plot))
            plot_layout.addWidget(canvas, stretch=1)
            self._figure_tabs.addTab(plot, name)
            self._figures[name] = (figure, plot)
            if self._figure_tabs.isHidden():
                self._figure_tabs.show()
                half = max(1, self._splitter.width() // 2)
                self._splitter.setSizes([half, half])
        figure, plot = self._figures[name]
        self._figure_tabs.setCurrentWidget(plot)
        return figure

    @Slot(int)
    def _close_figure(self, index: int):
        plot = self._figure_tabs.widget(index)
        self._figures = {
            name: entry for name, entry in self._figures.items() if entry[1] is not plot
        }
        self._figure_tabs.removeTab(index)
        if plot is not None:
            plot.deleteLater()
        if not self._figure_tabs.count():
            self._figure_tabs.hide()

    @Slot()
    def _process_events(self):
        if self._streamer is None:
            return
        try:
            self._streamer.process_events()
        except Exception:
            logger.exception("Failed to show live run data from Tiled")

    def closeEvent(self, event):
        self._timer.stop()
        if self._streamer is not None:
            try:
                self._streamer.disconnect()
            except Exception:
                logger.exception("Failed to disconnect from Tiled")
            self._streamer = None
        super().closeEvent(event)


class QtPlanExecutionView(QWidget):
    """The running plan's call, above its live progress and log records.

    Parameters
    ----------
    re_client : RunEngineClient
        Runs the plans whose call and log records are shown.
    tiled_client : tiled.client.container.Container, optional
        Where ``TiledWriter`` writes the runs; with one, a Progress tab streams
        their live tables and plots.
    """

    def __init__(
        self, re_client: RunEngineClient, tiled_client: Any = None, parent=None
    ):
        super().__init__(parent)
        self._call = QLabel("No plan has run yet.")
        self._call.setFont(_monospace_font())
        self._call.setWordWrap(True)
        self._call.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        call_box = QGroupBox("Current Plan")
        call_layout = QVBoxLayout()
        call_layout.addWidget(self._call)
        call_box.setLayout(call_layout)

        self._messages = QPlainTextEdit()
        self._messages.setReadOnly(True)
        self._messages.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._messages.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        progress_tabs = QTabWidget()
        self.progress: QtPlanProgressView | None = None
        if tiled_client is not None:
            self.progress = QtPlanProgressView(tiled_client)
            progress_tabs.addTab(self.progress, "Progress")
        progress_tabs.addTab(self._messages, "Debug")
        self._tabs = progress_tabs

        vbox = QVBoxLayout()
        vbox.addWidget(call_box)
        vbox.addWidget(progress_tabs, stretch=1)
        self.setLayout(vbox)

        self._item_uid: str | None = None
        self._current_plan = QtCurrentPlan(re_client, self)
        self._current_plan.changed.connect(self._on_plan_changed)
        self._on_plan_changed(re_client.current_plan())
        self._logs = QtLogRecords(re_client, self)
        self._logs.record.connect(self._on_record)

    def add_tab(self, widget: QWidget, label: str) -> None:
        """Add a tab beside Debug."""
        self._tabs.addTab(widget, label)

    @Slot(object)
    def _on_plan_changed(self, plan: PlanInfo | None):
        # Keep showing the last plan once it finishes.
        if plan is None:
            return
        self._call.setText(plan.call)
        if plan.item_uid != self._item_uid:
            self._item_uid = plan.item_uid
            self._messages.clear()

    @Slot(float, int, str, str)
    def _on_record(self, created: float, levelno: int, levelname: str, message: str):
        scrollbar = self._messages.verticalScrollBar()
        at_bottom = scrollbar.value() == scrollbar.maximum()
        self._messages.appendHtml(
            _record_html(created, levelno, levelname, message, "%H:%M:%S")
        )
        # Only follow new lines if the user hasn't scrolled up to read history.
        if at_bottom:
            scrollbar.setValue(scrollbar.maximum())


def _record_html(
    created: float, levelno: int, levelname: str, message: str, datefmt: str
) -> str:
    """One log line as HTML, with only the level name colored."""
    color = level_color(levelno).name()
    return (
        f"[{datetime.fromtimestamp(created):{datefmt}}] "
        f'<span style="color:{color}">{html.escape(levelname)}</span>: '
        f"{html.escape(message)}"
    )


class QtPlanLogView(QWidget):
    """Every record the client logs this session, color-coded by level.

    Each plan's records follow a line with its call.
    """

    _MAX_LINES = 20000

    def __init__(self, re_client: RunEngineClient, parent=None):
        super().__init__(parent)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setFont(_monospace_font())
        self._log.setMaximumBlockCount(self._MAX_LINES)
        vbox = QVBoxLayout()
        vbox.addWidget(self._log)
        self.setLayout(vbox)

        self._item_uid: str | None = None
        self._current_plan = QtCurrentPlan(re_client, self)
        self._current_plan.changed.connect(self._on_plan_changed)
        self._logs = QtLogRecords(re_client, self)
        self._logs.record.connect(self._on_record)

    @Slot(object)
    def _on_plan_changed(self, plan: PlanInfo | None):
        if plan is None or plan.item_uid == self._item_uid:
            return
        self._item_uid = plan.item_uid
        stamp = datetime.fromtimestamp(plan.start_time or 0)
        self._log.appendHtml(
            html.escape(f"[{stamp:%Y-%m-%d %H:%M:%S}] === {plan.call} ===")
        )

    @Slot(float, int, str, str)
    def _on_record(self, created: float, levelno: int, levelname: str, message: str):
        self._log.appendHtml(
            _record_html(created, levelno, levelname, message, "%Y-%m-%d %H:%M:%S")
        )


def _scan_id_ranges(scan_ids: list[int]) -> str:
    """``[2, 3, 4, 5, 6, 9]`` -> ``"2 - 6, 9"``: consecutive runs as ranges."""
    runs: list[list[int]] = []
    for scan_id in scan_ids:
        if runs and scan_id == runs[-1][-1] + 1:
            runs[-1].append(scan_id)
        else:
            runs.append([scan_id])
    return ", ".join(
        str(run[0]) if len(run) == 1 else f"{run[0]} - {run[-1]}" for run in runs
    )


class QtPlanHistory(QWidget):
    """Table of a RunEngine client's plan history, newest first.

    A selected plan can be re-run, unless the queue is running, or added to the
    queue, and the history cleared. Consecutive scan IDs
    are shown as ranges, e.g. ``2 - 6``; hovering a cell shows it all.
    Double-clicking a plan opens its :class:`QtPlanSummary`.

    Parameters
    ----------
    re_client : RunEngineClient
        Keeps the history, and re-runs plans.
    max_uids : int, optional
        Most run uids listed for a plan; more are shown as a count, e.g.
        ``10 UIDs``. Default: 3.
    """

    _COLUMNS = ("Start", "Stop", "Plan", "Arguments", "Status", "Scan ID", "UID")
    _ARGUMENTS_COLUMN = 3
    # Wrapped to these widths, in average characters, rather than widening the table.
    _WRAPPED_WIDTHS = {4: 28, 5: 14}

    def __init__(self, re_client: RunEngineClient, parent=None, *, max_uids: int = 3):
        super().__init__(parent)
        self._re_client = re_client
        self._max_uids = max_uids
        self._items: list[HistoryItem] = []  # same order as table rows
        self._summaries: dict[str, QtPlanSummary] = {}
        self._editors: dict[str, QtPlanWidget] = {}

        self._table = QTableWidget(0, len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels(self._COLUMNS)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # Long cells wrap onto more lines, and rows grow to show them whole.
        self._table.setWordWrap(True)
        self._table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(
            self._ARGUMENTS_COLUMN, QHeaderView.ResizeMode.Stretch
        )
        char_width = self._table.fontMetrics().averageCharWidth()
        for column, chars in self._WRAPPED_WIDTHS.items():
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(column, chars * char_width)
        self._table.itemSelectionChanged.connect(self._update_button)
        self._table.cellDoubleClicked.connect(
            lambda row, _: self.show_summary(self._items[row])
        )

        self._rerun_button = QPushButton("Re-run Selected Plan")
        self._rerun_button.setEnabled(False)
        self._rerun_button.clicked.connect(self._on_rerun_clicked)
        self._edit_button = QPushButton("Edit and Re-run\u2026")
        self._edit_button.setEnabled(False)
        self._edit_button.clicked.connect(self._on_edit_clicked)
        self._queue_button = QPushButton("Add to Queue")
        self._queue_button.setEnabled(False)
        self._queue_button.clicked.connect(self._on_queue_clicked)
        self._clear_button = QPushButton("Clear History")
        self._clear_button.setEnabled(False)
        self._clear_button.clicked.connect(self._on_clear_clicked)
        buttons = QHBoxLayout()
        buttons.addWidget(self._clear_button)
        buttons.addStretch()
        buttons.addWidget(self._edit_button)
        buttons.addWidget(self._queue_button)
        buttons.addWidget(self._rerun_button)

        vbox = QVBoxLayout()
        vbox.addWidget(self._table, stretch=1)
        vbox.addLayout(buttons)
        self.setLayout(vbox)

        self._history = QtPlanHistoryChanges(re_client, self)
        self._history.changed.connect(self._show)
        self._queue_status = QtQueueStatus(re_client, self)
        self._queue_status.changed.connect(self._update_button)
        self._show(re_client.plan_history())

    @staticmethod
    def _fmt_time(timestamp: float | None) -> str:
        if timestamp is None:
            return _NOT_APPLICABLE
        return f"{datetime.fromtimestamp(timestamp):%Y-%m-%d %H:%M:%S}"

    @Slot(object)
    def _show(self, history: tuple[HistoryItem, ...]):
        selected = self._selected_item()
        self._items = list(reversed(history))
        self._table.setRowCount(len(self._items))
        for row, item in enumerate(self._items):
            result = item.result
            scan_ids = [s for s in result.scan_ids if s is not None]
            uids = result.run_uids
            status = result.exit_status.capitalize()
            status = f"{status}: {result.msg}" if result.msg else status
            # (shown, on hover) for each column.
            cells = (
                (self._fmt_time(result.time_start),) * 2,
                (self._fmt_time(result.time_stop),) * 2,
                (item.name,) * 2,
                (item.arguments,) * 2,
                (status,) * 2,
                (
                    _scan_id_ranges(scan_ids) or _NOT_APPLICABLE,
                    ", ".join(str(s) for s in scan_ids) or _NOT_APPLICABLE,
                ),
                (
                    # A uid can't wrap, so the column is one uid wide, one per line.
                    f"{len(uids)} UID{'s' if len(uids) != 1 else ''}"
                    if len(uids) > self._max_uids
                    else "\n".join(uids) or _NOT_APPLICABLE,
                    "\n".join(uids) or _NOT_APPLICABLE,
                ),
            )
            for column, (text, tooltip) in enumerate(cells):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
                )
                cell.setToolTip(tooltip)
                self._table.setItem(row, column, cell)
            if selected is not None and item.item_uid == selected.item_uid:
                self._table.selectRow(row)
        self._update_button()

    def clear(self):
        """Remove every plan from the client's history."""
        self._re_client.clear_history()

    def show_summary(self, item: HistoryItem) -> QtPlanSummary:
        """Open the summary window of ``item``, or raise it if already open."""
        key = item.item_uid or str(id(item))
        summary = self._summaries.get(key)
        if summary is None:
            # No parent: a parented window is kept above the main window.
            summary = QtPlanSummary(item, self._re_client.plan_catalog.get(item.name))
            summary.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            summary.destroyed.connect(lambda *_: self._summaries.pop(key, None))
            self._summaries[key] = summary
        summary.show()
        summary.raise_()
        summary.activateWindow()
        return summary

    def edit_and_rerun(self, item: HistoryItem) -> QtPlanWidget:
        """Open ``item``'s plan form, filled in as it ran, or raise it if open.

        Raises
        ------
        KeyError
            If the plan is no longer in the catalog.
        TypeError
            If its arguments can't all be given by name.
        """
        key = item.item_uid or str(id(item))
        editor = self._editors.get(key)
        if editor is None:
            values = self._re_client.plan_catalog[item.name].bind(
                item.args, item.kwargs
            )
            # No parent: a parented window is kept above the main window.
            editor = QtPlanWidget(self._re_client, item.name)
            editor.set_values(values)
            editor.setWindowTitle(f"Edit and Re-run \u2014 {item.name}")
            editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            editor.destroyed.connect(lambda *_: self._editors.pop(key, None))
            editor.resize(max(editor.sizeHint().width(), 480), 600)
            self._editors[key] = editor
        editor.show()
        editor.raise_()
        editor.activateWindow()
        return editor

    def _on_clear_clicked(self):
        answer = QMessageBox.question(
            self,
            "Clear plan history",
            "Remove all plans from the history? This can't be undone.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.clear()

    def _selected_item(self) -> HistoryItem | None:
        rows = self._table.selectionModel().selectedRows()
        return self._items[rows[0].row()] if rows else None

    def _rerun_problem(self, item: HistoryItem) -> str | None:
        """Why ``item`` can't be re-run, or None if it can."""
        if item.name not in self._re_client.plan_catalog:
            return f"'{item.name}' is not an available plan."
        try:
            self._re_client.serialize_plan(item.name, *item.args, **item.kwargs)
        except (TypeError, ValueError):
            return "Some of this plan's arguments can't be passed to it again."
        return None

    def _edit_problem(self, item: HistoryItem) -> str | None:
        """Why ``item`` can't be edited and re-run, or None if it can."""
        plan = self._re_client.plan_catalog.get(item.name)
        if plan is None:
            return f"'{item.name}' is not an available plan."
        try:
            plan.bind(item.args, item.kwargs)
        except TypeError:
            return "This plan's positional arguments can't be edited in a form."
        return None

    @Slot()
    def _update_button(self, *_):
        self._clear_button.setEnabled(bool(self._items))
        item = self._selected_item()
        problem = self._rerun_problem(item) if item is not None else None
        self._queue_button.setEnabled(item is not None and problem is None)
        self._queue_button.setToolTip(
            problem or "Add the plan, with the same arguments, to the queue"
        )
        if problem is None and self._re_client.queue_status().running:
            problem = "The queue is running: add the plan to the queue instead."
        self._rerun_button.setEnabled(item is not None and problem is None)
        self._rerun_button.setToolTip(problem or "")
        problem = self._edit_problem(item) if item is not None else None
        self._edit_button.setEnabled(item is not None and problem is None)
        self._edit_button.setToolTip(
            problem or "Open the plan's form, filled in as it ran, to change and run it"
        )

    def _on_edit_clicked(self):
        item = self._selected_item()
        if item is not None and self._edit_problem(item) is None:
            self.edit_and_rerun(item)

    def _on_queue_clicked(self):
        item = self._selected_item()
        if item is None or self._rerun_problem(item) is not None:
            return
        try:
            self._re_client.item_add(QueueItem(item.name, item.args, item.kwargs))
        except QueueError as error:
            QMessageBox.warning(self, "Not added to the queue", str(error))

    def _on_rerun_clicked(self):
        item = self._selected_item()
        if item is None or self._rerun_problem(item) is not None:
            return
        if self._re_client.state != "idle":
            QMessageBox.warning(
                self, "RunEngine busy", "Wait for the current plan to finish."
            )
            return
        # Defer so the click handler returns before the plan runs.
        QTimer.singleShot(0, lambda: self._execute(item))

    def _execute(self, item: HistoryItem):
        try:
            self._re_client.execute_plan(item.name, *item.args, **item.kwargs)
        except Exception as error:
            show_plan_error(self, "Re-run failed", error)

    def closeEvent(self, event):
        self._history.stop()
        self._queue_status.stop()
        for summary in list(self._summaries.values()):
            summary.close()
        for editor in list(self._editors.values()):
            editor.close()
        super().closeEvent(event)
