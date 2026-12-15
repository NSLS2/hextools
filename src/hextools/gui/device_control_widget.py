"""Live controls for every signal of a device, grouped by sub-device."""

from __future__ import annotations

import math

from qtpy.QtCore import QSize
from qtpy.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QScrollArea,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from hextools.catalog.model import DeviceNode
from hextools.gui.movable_control import QtMovableControl, align_controls
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.signal_status import QtSignalStatus

#: Rows per column; a device with more signals shows them in more columns.
MAX_ROWS = 10
# Space between a row's label and its value, as in align_controls.
_LABEL_PADDING = 12
_ROW_SPACING = 4
# The registry read formats of the signals shown: hinted and configuration.
_SHOWN_FORMATS = ("hinted", "config")
# The width each value is given before its first reading.
_TYPICAL_VALUE = "-00000.000 mm"


class QtDeviceControlWidget(QWidget):
    """A row for each hinted or config signal of a device, grouped by sub-device.

    Only the signals a device reads as hinted or configuration signals are shown,
    as its other signals are internal or low level. Shown signals that are
    read-write get a :class:`QtMovableControl`, which by default sets them
    directly, without a plan; read-only ones get a :class:`QtSignalStatus`. A
    read-write signal of a type the control can't set, e.g. an array, is shown
    read-only. Write-only and executable signals, which have no value to show,
    are left out, as are sub-devices with no signals shown.

    Each device's own signals come first, in columns of at most
    :data:`MAX_ROWS` rows, then a group per sub-device, nested as deep as the
    device is, in the order the device defines them.

    Parameters
    ----------
    name : str
        The device, as named in the client's device registry, e.g.
        ``"sample_tower"``.
    re_client : RunEngineClient
        Describes the device, reads its signals and moves them.
    precision : int, optional
        Decimal places shown for float values.
    direct : bool, optional
        Set read-write signals directly, rather than through ``mv`` and ``mvr``
        plans; see :class:`QtMovableControl`. Default: True.
    all_signals : bool, optional
        Show every signal, not only the hinted and configuration ones, e.g. for
        an areaDetector plugin, which marks none. Default: False.

    Raises
    ------
    KeyError
        If there is no device called ``name``.
    """

    def __init__(
        self,
        name: str,
        re_client: RunEngineClient,
        precision: int = 3,
        direct: bool = True,
        all_signals: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._re_client = re_client
        self._precision = precision
        self._direct = direct
        self._all_signals = all_signals
        self._rows: list[QtMovableControl | QtSignalStatus] = []

        node = re_client.device_registry.node(name)
        if node.signal:
            content = self._signals_box(_last_part(name), {name: node})
        else:
            content = self._device_box(name, node)
        if content is None:
            content = QLabel(f"{name} has no signals to show")
        # Every row as tall as the tallest, a control's, so they're evenly spaced.
        height = max((row.sizeHint().height() for row in self._rows), default=0)
        for row in self._rows:
            row.setFixedHeight(height)

        self._content = QWidget()
        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(8, 6, 8, 6)
        content_layout.addWidget(content)
        content_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(self._content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    @property
    def rows(self) -> list[QtMovableControl | QtSignalStatus]:
        """The row of each signal shown, in order."""
        return list(self._rows)

    def _device_box(self, path: str, node: DeviceNode) -> QGroupBox | None:
        """Group ``node``'s signals, then its sub-devices; None if nothing is shown."""
        signals: dict[str, DeviceNode] = {}
        sub_boxes: list[QGroupBox] = []
        for key, child in node.children.items():
            child_path = node.child_path(path, key)
            if child.signal:
                if self._all_signals or child.read_format in _SHOWN_FORMATS:
                    signals[child_path] = child
            elif (sub := self._device_box(child_path, child)) is not None:
                sub_boxes.append(sub)
        rows = self._rows_for(signals)
        if not rows and not sub_boxes:
            return None
        return self._group(_last_part(path), rows, sub_boxes)

    def _signals_box(
        self, title: str, signals: dict[str, DeviceNode]
    ) -> QGroupBox | None:
        """Group rows for ``signals`` under ``title``; None if none are shown."""
        rows = self._rows_for(signals)
        return self._group(title, rows, []) if rows else None

    def _group(
        self,
        title: str,
        rows: list[QtMovableControl | QtSignalStatus],
        sub_boxes: list[QGroupBox],
    ) -> QGroupBox:
        """Lay ``rows`` out in columns of at most ``MAX_ROWS``, then ``sub_boxes``."""
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        if rows:
            columns = math.ceil(len(rows) / MAX_ROWS)
            per_column = math.ceil(len(rows) / columns)
            grid = QGridLayout()
            grid.setHorizontalSpacing(24)
            grid.setVerticalSpacing(_ROW_SPACING)
            for col in range(columns):
                column = rows[col * per_column : (col + 1) * per_column]
                _align_column(column)
                if col:
                    # A divider in the grid column between each pair of columns.
                    grid.addWidget(_divider(), 0, 2 * col - 1, per_column, 1)
                for i, row in enumerate(column):
                    grid.addWidget(row, i, 2 * col)
            grid.setColumnStretch(2 * columns - 1, 1)
            layout.addLayout(grid)
        for sub in sub_boxes:
            layout.addWidget(sub)
        return box

    def _rows_for(
        self, signals: dict[str, DeviceNode]
    ) -> list[QtMovableControl | QtSignalStatus]:
        """Make a row for each of the ``signals`` that can be shown."""
        rows = [
            row
            for path, node in signals.items()
            if (row := self._row(path, node)) is not None
        ]
        self._rows.extend(rows)
        return rows

    def _row(
        self, path: str, node: DeviceNode
    ) -> QtMovableControl | QtSignalStatus | None:
        label = _last_part(path)
        if node.access == "rw":
            try:
                return QtMovableControl(
                    path,
                    self._re_client,
                    label=label,
                    precision=self._precision,
                    direct=self._direct,
                )
            except (TypeError, ValueError):
                pass  # Not settable from a field, e.g. an array: show it read-only.
        if node.access in ("r", "rw"):
            return QtSignalStatus(
                self._re_client, path, label=label, precision=self._precision
            )
        return None

    def sizeHint(self) -> QSize:
        # A scroll area's own hint ignores its content; fit the content instead,
        # with room for a vertical scroll bar so no horizontal one is needed.
        # Styled as shown, as a stylesheet can make the rows wider.
        self._content.ensurePolished()
        scroll_bar = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        content = self._content.sizeHint().expandedTo(self._content.minimumSizeHint())
        return content + QSize(scroll_bar + 4, 4)

    def closeEvent(self, event):
        for row in self._rows:
            row.close()
        super().closeEvent(event)


def _last_part(path: str) -> str:
    """Return the last attribute of a registry path, e.g. ``x`` of ``stage.x``."""
    return path.rsplit(".", 1)[-1]


def _align_column(rows: list[QtMovableControl | QtSignalStatus]) -> None:
    """Line up a column's labels, so values and setpoints start together."""
    controls = [row for row in rows if isinstance(row, QtMovableControl)]
    align_controls(controls, label_padding=_LABEL_PADDING)
    labels = [row.label_widget for row in rows if row.label_widget is not None]
    if labels:
        width = max(label.sizeHint().width() for label in labels) + _LABEL_PADDING
        for label in labels:
            label.setFixedWidth(width)
    # Room for a typical value up front, so rows don't widen as readings arrive.
    for row in rows:
        statuses = [row] if isinstance(row, QtSignalStatus) else []
        statuses += row.findChildren(QtSignalStatus)
        for status in statuses:
            value = status.value_widget
            value.setMinimumWidth(value.fontMetrics().horizontalAdvance(_TYPICAL_VALUE))


def _divider() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setFrameShadow(QFrame.Shadow.Sunken)
    return line
