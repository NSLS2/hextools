"""Browse finished runs in a Tiled catalog by spec and date, and act on them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any

from qtpy.QtCore import QDate, QPoint, Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QComboBox,
    QDateEdit,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QVBoxLayout,
    QWidget,
)
from tiled.queries import Key, SpecQuery
from tiled.structures.core import Spec

from hextools.gui._threading import create_worker
from hextools.gui.jobs import QtLoggedJob
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.run_viewer import QtRunViewer, fill_metadata_tree

#: Called with the uid of the run it was invoked on.
ScanCallback = Callable[[str], Any]


@dataclass(eq=False)
class ScanAction:
    """Something to do with a finished run that has ``spec``, offered as a button.

    ``callback`` is called with the run's uid in a background thread, while a
    window titled ``title`` (default: ``label``) shows what is logged to
    ``logger`` (default: everything). Then ``on_exit``, if given, is called on
    the GUI thread with what ``callback`` returned, e.g. to show it.
    """

    spec: Spec
    label: str
    callback: ScanCallback
    logger: str | None = None
    title: str | None = None
    on_exit: Callable[[Any], Any] | None = field(default=None, repr=False)


_EXIT_STATUS_COLORS = {
    "success": QColor("#27ae60"),
    "abort": QColor("#e67e22"),
    "fail": QColor("#e74c3c"),
}


@dataclass
class RunSummary:
    """Summary of a Bluesky run shown in the scan browser."""

    uid: str
    scan_id: int | None
    time: float
    plan_name: str | None
    #: ``None`` if the run has no stop document (still running or crashed).
    exit_status: str | None
    specs: list[str]
    metadata: dict[str, Any]


def search_runs(
    client: Any,
    spec: Spec,
    since: float,
    until: float,
    data_session: str | None,
    detector: str | None = None,
) -> list[RunSummary]:
    """Find runs with ``spec`` started in ``[since, until)``, newest first.

    ``detector`` keeps only runs with a detector whose name contains it, ignoring
    case, so "kinetix" finds runs with any of the Kinetix detectors.
    """
    results = client.search(SpecQuery(spec.name))
    results = results.search(Key("start.time") >= since).search(
        Key("start.time") < until
    )
    if data_session:
        results = results.search(Key("start.data_session") == data_session)
    wanted = detector.strip().lower() if detector else ""
    runs = []
    for uid, run in results.items():
        metadata = dict(run.metadata)
        start = metadata.get("start", {})
        if wanted and not any(
            wanted in str(name).lower() for name in start.get("detectors") or []
        ):
            continue
        runs.append(
            RunSummary(
                uid=uid,
                scan_id=start.get("scan_id"),
                time=start.get("time", 0.0),
                plan_name=start.get("plan_name"),
                exit_status=(metadata.get("stop") or {}).get("exit_status"),
                specs=[s.name for s in getattr(run, "specs", [])],
                metadata=metadata,
            )
        )
    runs.sort(key=lambda r: r.time, reverse=True)
    return runs


class QtScanBrowser(QWidget):
    """Search a Tiled catalog for this proposal's runs by spec and date range.

    Selecting a run shows its metadata, plus a button for each action attached
    (with :meth:`add_callback` or :meth:`add_action`) to one of the run's specs.
    The same actions are offered in the run's right-click menu. An action runs
    as a :class:`QtLoggedJob`, and its button is disabled until it ends. Any run
    opens in a :class:`QtRunViewer` from its button or menu, or by
    double-clicking it.
    """

    _COLUMNS = ["Time", "Scan ID", "Plan", "Status", "UID"]

    def __init__(
        self,
        tiled_client: Any,
        specs: list[Spec],
        re_client: RunEngineClient,
        parent=None,
    ):
        super().__init__(parent)
        self._client = tiled_client
        self._specs = list(specs)
        self._re_client = re_client
        self._actions: dict[str, list[ScanAction]] = {}
        self._jobs: dict[ScanAction, QtLoggedJob] = {}
        self._action_buttons: list[tuple[ScanAction, QPushButton]] = []
        self._runs: list[RunSummary] = []
        self._worker = None

        self._spec_combo = QComboBox()
        for spec in self._specs:
            self._spec_combo.addItem(spec.name)
        today = QDate.currentDate()
        self._since = QDateEdit(today.addDays(-7))
        self._until = QDateEdit(today)
        for date_edit in (self._since, self._until):
            date_edit.setCalendarPopup(True)
            date_edit.setDisplayFormat("yyyy-MM-dd")
        self._detector = QLineEdit()
        self._detector.setPlaceholderText("any")
        self._detector.setToolTip(
            "Only runs with a detector whose name contains this, e.g. kinetix"
        )
        self._detector.returnPressed.connect(self.search)
        self._search_button = QPushButton("Search")
        self._search_button.clicked.connect(self.search)
        self._status = QLabel()
        # Long or multi-line errors must not grow the window.
        # Full text is in the tooltip.
        self._status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Spec:"))
        controls.addWidget(self._spec_combo)
        controls.addWidget(QLabel("From:"))
        controls.addWidget(self._since)
        controls.addWidget(QLabel("To:"))
        controls.addWidget(self._until)
        controls.addWidget(QLabel("Detector:"))
        controls.addWidget(self._detector)
        controls.addWidget(self._search_button)
        controls.addWidget(self._status, stretch=1)

        self._table = QTableWidget(0, len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels(self._COLUMNS)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSizeAdjustPolicy(
            QAbstractScrollArea.SizeAdjustPolicy.AdjustIgnored
        )
        self._table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._table.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        header = self._table.horizontalHeader()
        for col in range(len(self._COLUMNS) - 1):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._table.cellDoubleClicked.connect(self._on_double_click)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_context_menu)

        self._callback_bar = QHBoxLayout()
        self._metadata = QTreeWidget()
        self._metadata.setHeaderLabels(["Key", "Value"])
        self._metadata.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addLayout(self._callback_bar)
        right_layout.addWidget(self._metadata, stretch=1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._table)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(splitter, stretch=1)

    def add_callback(
        self,
        spec: Spec,
        label: str,
        callback: ScanCallback,
        *,
        logger: str | None = None,
        title: str | None = None,
        on_exit: Callable[[Any], Any] | None = None,
    ) -> ScanAction:
        """Offer ``callback`` (called with the run's uid) for runs with ``spec``.

        The arguments are those of :class:`ScanAction`; return the action added.
        """
        action = ScanAction(spec, label, callback, logger, title, on_exit)
        self.add_action(action)
        return action

    def add_action(self, action: ScanAction) -> None:
        """Offer ``action`` for runs with its spec."""
        self._actions.setdefault(action.spec.name, []).append(action)
        self._on_selection_changed()

    def is_running(self, action: ScanAction) -> bool:
        """Whether ``action`` is running, on any run."""
        return action in self._jobs

    def run_action(self, action: ScanAction, uid: str) -> QtLoggedJob | None:
        """Start ``action`` on run ``uid``; return its job, or None if it is running."""
        if self.is_running(action):
            return None
        job = QtLoggedJob(
            action.callback,
            uid,
            title=action.title or action.label,
            logger=action.logger,
            parent=self,
            on_exit=action.on_exit,
        )
        self._jobs[action] = job
        job.finished.connect(lambda _ok, a=action: self._on_action_finished(a))
        self._update_action_buttons()
        job.start()
        return job

    def _on_action_finished(self, action: ScanAction) -> None:
        job = self._jobs.pop(action, None)
        if job is not None:
            job.deleteLater()
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        for action, button in self._action_buttons:
            button.setEnabled(not self.is_running(action))

    def search(self) -> None:
        """Search the catalog in a background thread using the current filters."""
        if self._worker is not None:
            return
        spec = self._specs[self._spec_combo.currentIndex()]
        since_date = self._since.date().toPython()
        until_date = self._until.date().toPython()
        if since_date > until_date:  # type: ignore
            self._status.setText("'From' must not be after 'To'.")
            return
        since = datetime.combine(since_date, time.min).timestamp()  # type: ignore
        until = datetime.combine(until_date + timedelta(days=1), time.min).timestamp()  # type: ignore

        self._search_button.setEnabled(False)
        self._status.setText("Searching…")
        self._status.setToolTip("")
        self._worker = create_worker(
            self._search_runs,
            spec,
            since,
            until,
            self._detector.text(),
            _connect={
                "returned": self._on_results,
                "errored": self._on_search_error,
                "finished": self._on_search_finished,
            },
        )

    def _search_runs(
        self, spec: Spec, since: float, until: float, detector: str
    ) -> list[RunSummary]:
        # Runs in the worker so the queueserver metadata request doesn't block the GUI.
        data_session = self._re_client.metadata().get("data_session")
        return search_runs(self._client, spec, since, until, data_session, detector)

    def _on_results(self, runs: list[RunSummary]) -> None:
        self._runs = runs
        self._table.setRowCount(0)
        for run in runs:
            row = self._table.rowCount()
            self._table.insertRow(row)
            values = [
                datetime.fromtimestamp(run.time).strftime("%Y-%m-%d %H:%M:%S"),
                "" if run.scan_id is None else str(run.scan_id),
                run.plan_name or "",
                run.exit_status or "running",
                run.uid,
            ]
            for col, value in enumerate(values):
                self._table.setItem(row, col, QTableWidgetItem(value))
            color = _EXIT_STATUS_COLORS.get(run.exit_status or "")
            if color is not None:
                self._table.item(row, 3).setForeground(color)  # type: ignore
        self._status.setText(f"{len(runs)} run(s) found.")
        self._on_selection_changed()

    def _on_search_error(self, error: Exception) -> None:
        message = f"Search failed: {error}"
        self._status.setText(message.splitlines()[0])
        self._status.setToolTip(message)

    def _on_search_finished(self) -> None:
        self._worker = None
        self._search_button.setEnabled(True)

    def _selected_run(self) -> RunSummary | None:
        rows = self._table.selectionModel().selectedRows()
        return self._runs[rows[0].row()] if rows else None

    def _actions_for(self, run: RunSummary) -> list[ScanAction]:
        return [a for spec in run.specs for a in self._actions.get(spec, [])]

    def _on_selection_changed(self) -> None:
        while self._callback_bar.count():
            item = self._callback_bar.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()  # type: ignore
        self._action_buttons = []
        self._metadata.clear()

        run = self._selected_run()
        if run is None:
            return
        viewer_button = QPushButton("Open in viewer")
        viewer_button.clicked.connect(
            lambda _=False, uid=run.uid: self._invoke(self.open_viewer, uid)
        )
        self._callback_bar.addWidget(viewer_button)
        for action in self._actions_for(run):
            button = QPushButton(action.label)
            button.clicked.connect(
                lambda _=False, a=action, uid=run.uid: self.run_action(a, uid)
            )
            self._action_buttons.append((action, button))
            self._callback_bar.addWidget(button)
        self._update_action_buttons()
        self._callback_bar.addStretch()
        fill_metadata_tree(self._metadata.invisibleRootItem(), run.metadata)
        for i in range(self._metadata.topLevelItemCount()):
            self._metadata.topLevelItem(i).setExpanded(True)  # type: ignore

    def _on_context_menu(self, pos: QPoint) -> None:
        row = self._table.rowAt(pos.y())
        if row < 0:
            return
        self._table.selectRow(row)
        run = self._runs[row]
        menu = QMenu(self)
        menu.addAction(
            "Open in viewer", lambda uid=run.uid: self._invoke(self.open_viewer, uid)
        )
        for action in self._actions_for(run):
            item = menu.addAction(
                action.label, lambda a=action, uid=run.uid: self.run_action(a, uid)
            )
            item.setEnabled(not self.is_running(action))  # type: ignore
        menu.exec(self._table.viewport().mapToGlobal(pos))  # type: ignore

    def _on_double_click(self, row: int, _column: int) -> None:
        self._invoke(self.open_viewer, self._runs[row].uid)

    def open_viewer(self, uid: str) -> QtRunViewer:
        """Open run ``uid`` in a new viewer window, reading it from the catalog."""
        # Parented so Qt keeps it alive; it is still its own window.
        viewer = QtRunViewer(self._client, uid, parent=self)
        viewer.show()
        return viewer

    def _invoke(self, callback: ScanCallback, uid: str) -> None:
        try:
            callback(uid)
        except Exception as ex:
            QMessageBox.critical(self, "Action failed", f"{type(ex).__name__}: {ex}")
