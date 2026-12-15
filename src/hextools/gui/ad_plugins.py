"""areaDetector plugins at a glance, as ADCore's ``commonPlugins`` screen shows them.

:class:`QtADPluginRow` is one plugin: its port name and type, the port it takes
arrays from, whether its callbacks are enabled and blocking, and the arrays it
has dropped, its free queue and its array rate, with **More** for all its
signals. :class:`QtADPluginsWidget` lists every plugin of a detector.

Columns whose signal a plugin's device class doesn't have show a dash.
"""

from __future__ import annotations

from collections.abc import Iterator
from time import monotonic
from typing import Any

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from hextools.catalog.model import DeviceNode, DeviceRegistry
from hextools.gui.device_control_widget import QtDeviceControlWidget
from hextools.gui.movable_control import QtMovableControl
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.signal_status import QtSignalStatus

#: Each column's header and width, in pixels, as on ``commonPlugins``.
COLUMNS = (
    ("Plugin name", 140),
    ("Plugin type", 150),
    ("Port", 230),
    ("Enable", 220),
    ("Blocking", 200),
    ("Dropped", 80),
    ("Free", 70),
    ("Rate", 80),
    ("", 70),
)
# Seconds between array rate updates, as the IOC's ArrayRate_RBV is computed.
_RATE_PERIOD = 1.0
_MISSING = "\u2014"


def _is_plugin(node: DeviceNode) -> bool:
    return not node.signal and {"nd_array_port", "enable_callbacks"} <= set(
        node.children
    )


def plugin_paths(registry: DeviceRegistry, detector: str) -> list[str]:
    """Return the registry path of every plugin of ``detector``, in its order.

    A plugin is a device with ``nd_array_port`` and ``enable_callbacks``
    signals; plugins within plugins, e.g. a process plugin's TIFF file IO,
    follow their parent.

    Raises
    ------
    KeyError
        If there is no device called ``detector``.
    """

    def walk(path: str, node: DeviceNode) -> Iterator[str]:
        for key, child in node.children.items():
            child_path = node.child_path(path, key)
            if _is_plugin(child):
                yield child_path
            if not child.signal:
                yield from walk(child_path, child)

    return list(walk(detector, registry.node(detector)))


class QtADPluginRow(QWidget):
    """One areaDetector plugin, in :data:`COLUMNS`.

    The input port, enable and blocking settings are set directly, without
    plans; see :class:`QtMovableControl`. The array rate is counted from
    ``array_counter``, each second. **More** opens a window of all the
    plugin's signals.

    Parameters
    ----------
    path : str
        The plugin, as named in the client's device registry, e.g.
        ``"perkin_elmer.proc"``.
    re_client : RunEngineClient
        Describes the plugin, reads its signals and sets them.
    """

    def __init__(self, path: str, re_client: RunEngineClient, parent=None):
        super().__init__(parent)
        self.path = path
        self._re_client = re_client
        self._registry = re_client.device_registry
        self._closables: list[QWidget] = []
        self._details: QtDeviceControlWidget | None = None
        self._rate = QLabel("--")
        self._rate_timer = QTimer(self)
        self._rate_timer.timeout.connect(self.update_rate)
        self._counter: int | None = None
        self._last: tuple[float, int] | None = None

        name = self._value("port_name")
        name.setToolTip(path)
        cells = [
            name,
            self._value("plugin_type"),
            self._control("nd_array_port"),
            self._control("enable_callbacks"),
            self._control("blocking_callbacks"),
            self._value("dropped_arrays"),
            self._value("queue_free"),
            self._rate_cell(),
            self._more_button(),
        ]
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for cell, (_, width) in zip(cells, COLUMNS, strict=True):
            cell.setFixedWidth(width)
            layout.addWidget(cell)
        layout.addStretch(1)

    def _has(self, signal: str) -> bool:
        try:
            self._registry.node(f"{self.path}.{signal}")
        except KeyError:
            return False
        return True

    def _missing(self, signal: str) -> QLabel:
        label = QLabel(_MISSING)
        label.setEnabled(False)
        label.setToolTip(f"{self.path} has no {signal} signal")
        return label

    def _value(self, signal: str) -> QWidget:
        """Make a read-only cell showing ``signal``'s value, without a label."""
        if not self._has(signal):
            return self._missing(signal)
        status = QtSignalStatus(self._re_client, f"{self.path}.{signal}", label="")
        status.label_widget.hide()
        self._closables.append(status)
        return status

    def _control(self, signal: str) -> QWidget:
        """Make a cell that sets ``signal`` and shows its readback, unlabelled."""
        if not self._has(signal):
            return self._missing(signal)
        try:
            control = QtMovableControl(
                f"{self.path}.{signal}",
                self._re_client,
                label=signal,
                tweak_plan=None,
                direct=True,
            )
        except (TypeError, ValueError):
            return self._value(signal)
        if control.label_widget is not None:
            control.label_widget.hide()
        self._closables.append(control)
        return control

    def _rate_cell(self) -> QWidget:
        """Make a cell of arrays per second, counted from ``array_counter``."""
        if not self._has("array_counter"):
            return self._missing("array_counter")
        # Never shown: it only reads the counter, on the Qt thread.
        counter = QtSignalStatus(
            self._re_client, f"{self.path}.array_counter", label="", parent=self
        )
        counter.hide()
        counter.value_changed.connect(self._on_counter)
        self._closables.append(counter)
        self._rate_timer.start(int(_RATE_PERIOD * 1000))
        return self._rate

    def _on_counter(self, value: Any) -> None:
        self._counter = int(value)

    def update_rate(self) -> None:
        """Show the arrays per second since the last update."""
        if self._counter is None:
            return
        now = monotonic()
        if self._last is not None:
            then, count = self._last
            # The counter can be reset; count from 0 again then.
            arrays = self._counter - count if self._counter >= count else 0
            if now > then:
                self._rate.setText(f"{arrays / (now - then):.1f}")
        self._last = (now, self._counter)

    def _more_button(self) -> QPushButton:
        button = QPushButton("More")
        button.setToolTip(f"Show all of {self.path}'s signals")
        button.clicked.connect(lambda *_: self.open_details())
        return button

    def open_details(self) -> QtDeviceControlWidget:
        """Show every signal of the plugin in its own window, and return it."""
        if self._details is None:
            # No parent: a parented window is kept above the main window.
            window = QtDeviceControlWidget(self.path, self._re_client, all_signals=True)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.setWindowTitle(self.path)
            window.destroyed.connect(lambda *_: setattr(self, "_details", None))
            self._details = window
        self._details.show()
        self._details.raise_()
        return self._details

    def closeEvent(self, event):
        self._rate_timer.stop()
        for widget in self._closables:
            widget.close()
        if self._details is not None:
            self._details.close()
        super().closeEvent(event)


class QtADPluginsWidget(QWidget):
    """Every plugin of an areaDetector, a :class:`QtADPluginRow` each.

    Parameters
    ----------
    detector : str
        The detector, as named in the client's device registry.
    re_client : RunEngineClient
        Describes the plugins, reads their signals and sets them.

    Raises
    ------
    KeyError
        If there is no device called ``detector``.
    """

    def __init__(self, detector: str, re_client: RunEngineClient, parent=None):
        super().__init__(parent)
        self.rows = [
            QtADPluginRow(path, re_client)
            for path in plugin_paths(re_client.device_registry, detector)
        ]

        box = QGroupBox(f"{detector} Plugins")
        box_layout = QVBoxLayout(box)
        box_layout.setSpacing(2)
        if self.rows:
            header = QHBoxLayout()
            for text, width in COLUMNS:
                label = QLabel(text)
                label.setObjectName("statusSectionHeader")
                label.setFixedWidth(width)
                header.addWidget(label)
            header.addStretch(1)
            box_layout.addLayout(header)
            for row in self.rows:
                box_layout.addWidget(row)
        else:
            box_layout.addWidget(QLabel(f"{detector} has no plugins"))
        box_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(box)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    def closeEvent(self, event):
        for row in self.rows:
            row.close()
        super().closeEvent(event)
