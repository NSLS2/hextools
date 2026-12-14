"""Qt widget listing beamline devices and their connection status.

Devices and their connection status come from a RunEngine client's device
registry, and are listed again whenever it changes. Each device's **Open**
button shows a :class:`QtDeviceControlWidget` of it in a window of its own.
"""

from __future__ import annotations

from qtpy.QtCore import Qt, Slot
from qtpy.QtWidgets import (
    QGridLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from hextools.gui._client_signals import QtCatalog
from hextools.gui.device_control_widget import QtDeviceControlWidget
from hextools.gui.run_engine_clients import RunEngineClient

_CONNECTED_STYLE = "color: #2e7d32; font-weight: bold;"
_DISCONNECTED_STYLE = "color: #c62828; font-weight: bold;"


class QtAvailableDevices(QWidget):
    """Table of device name, type, and connection status, with controls to open.

    A device's **Open** button, enabled while it is connected, shows a
    :class:`QtDeviceControlWidget` of it in a window of its own, or raises the
    one already open. The windows close with this widget.

    Parameters
    ----------
    re_client : RunEngineClient
        Whose device registry is listed.
    """

    def __init__(self, re_client: RunEngineClient, *, parent=None):
        super().__init__(parent)
        self._re_client = re_client
        self._rows: list[tuple[str, str, str]] = []
        self._status_labels: dict[str, QLabel] = {}
        self._open_buttons: dict[str, QPushButton] = {}
        self._controls: dict[str, QtDeviceControlWidget] = {}

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)

        vbox = QVBoxLayout()
        vbox.addWidget(self._scroll)
        self.setLayout(vbox)

        self._catalog = QtCatalog(re_client, self)
        self._catalog.changed.connect(lambda *_: self._refresh())
        self._refresh()

    def _entries(self) -> list[tuple[str, str, str, bool]]:
        """``(name, label, type name, connected)`` for each row to show."""
        entries = []
        for name, node in self._re_client.device_registry.items():
            if node.signal:
                continue
            label = f"{name} ({', '.join(node.aliases)})" if node.aliases else name
            type_name = node.classes[0].rpartition(".")[2] if node.classes else ""
            entries.append((name, label, type_name, bool(node.connected)))
        return sorted(entries, key=lambda entry: entry[1])

    def _rebuild(self, rows: list[tuple[str, str, str]]):
        grid = QGridLayout()
        for col, header in enumerate(("Name", "Type", "Status", "Controls")):
            grid.addWidget(QLabel(f"<b>{header}</b>"), 0, col)
        self._status_labels = {}
        self._open_buttons = {}
        for row, (name, label, type_name) in enumerate(rows, start=1):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(QLabel(type_name), row, 1)
            status = QLabel()
            self._status_labels[label] = status
            grid.addWidget(status, row, 2)
            button = QPushButton("Open")
            button.setToolTip(f"Open the controls of {name}")
            button.clicked.connect(lambda *_, name=name: self.open_controls(name))
            self._open_buttons[name] = button
            grid.addWidget(button, row, 3)
        grid.setColumnStretch(4, 1)
        grid.setRowStretch(len(rows) + 1, 1)
        content = QWidget()
        content.setLayout(grid)
        self._scroll.setWidget(content)  # deletes the previous content widget
        self._rows = rows

    @Slot()
    def _refresh(self):
        entries = self._entries()
        rows = [(name, label, type_name) for name, label, type_name, _ in entries]
        if rows != self._rows:
            self._rebuild(rows)
        for name, label, _, connected in entries:
            status = self._status_labels[label]
            status.setText("Connected" if connected else "Disconnected")
            status.setStyleSheet(_CONNECTED_STYLE if connected else _DISCONNECTED_STYLE)
            self._open_buttons[name].setEnabled(connected)

    def open_controls(self, name: str) -> QtDeviceControlWidget:
        """Show the controls of device ``name`` in their own window, and return it."""
        window = self._controls.get(name)
        if window is None:
            # No parent: a parented window is kept above the main window.
            window = QtDeviceControlWidget(name, self._re_client)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.setWindowTitle(f"{name} Controls")
            # Wide enough for every column, and its scroll bar, if the screen is.
            screen = window.screen().availableGeometry()
            hint = window.sizeHint()
            window.resize(
                min(hint.width(), int(screen.width() * 0.9)),
                min(hint.height(), int(screen.height() * 0.85)),
            )
            window.destroyed.connect(
                lambda *_, name=name: self._controls.pop(name, None)
            )
            self._controls[name] = window
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def closeEvent(self, event):
        self._catalog.stop()
        for window in list(self._controls.values()):
            window.close()
        super().closeEvent(event)
