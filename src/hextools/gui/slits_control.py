"""Controls for the four blades and the gap/center motions of a set of slits."""

from __future__ import annotations

from collections.abc import Mapping

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from hextools.gui.movable_group import QtMovableGroup
from hextools.gui.run_engine_clients import RunEngineClient

# Gaps and centers drive the same blades, so each is its own batch group, as in
# move_slits, which moves gaps before centers.
# (title, ((attribute, label), ...))
_GROUPS = (
    (
        "Blades",
        (
            ("inboard", "Inboard"),
            ("outboard", "Outboard"),
            ("bottom", "Bottom"),
            ("top", "Top"),
        ),
    ),
    ("Gap", (("horizontal_gap", "H Gap"), ("vertical_gap", "V Gap"))),
    (
        "Center",
        (("horizontal_center", "H Center"), ("vertical_center", "V Center")),
    ),
)

# (row, column, row span) of the blades, gap, and center groups.
_SIDE_BY_SIDE = ((0, 0, 2), (0, 1, 1), (1, 1, 1))
_STACKED = ((0, 0, 1), (1, 0, 1), (2, 0, 1))


class QtSlitsControl(QWidget):
    """Group box of batchable movable groups for one set of slits.

    The four real blade motors are beside (or above, if ``stacked``) the derived
    gap and center motions, which are in separate groups so a batch never mixes
    them.

    Parameters
    ----------
    path : str
        Device name of the slits, e.g. ``"a_slits"``.
    re_client : RunEngineClient
        Runs the moves, and describes and reads the slits.
    title : str, optional
        Group box title. Defaults to ``path``.
    precision : int, optional
        Decimal places shown for readbacks.
    tweak : float, optional
        Initial tweak step for every motion.
    stacked : bool, optional
        Put the blades above the gap and center motions instead of beside them.
    slits_class : str, optional
        Qualified class name the device at ``path`` must have, as in the device
        registry. Without it, any device at ``path`` is accepted.
    """

    def __init__(
        self,
        path: str,
        re_client: RunEngineClient,
        title: str | None = None,
        precision: int = 3,
        tweak: float = 0.1,
        stacked: bool = False,
        slits_class: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        try:
            classes = re_client.device_registry.node(path).classes
        except KeyError as ex:
            raise ValueError(f"No slits called {path!r}") from ex
        if slits_class is not None and slits_class not in classes:
            raise ValueError(f"No slits called {path!r}")

        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(12)
        self.groups: list[QtMovableGroup] = []
        positions = _STACKED if stacked else _SIDE_BY_SIDE
        for (group_title, motions), (row, col, span) in zip(
            _GROUPS, positions, strict=True
        ):
            group = QtMovableGroup(
                {label: f"{path}.{attr}" for attr, label in motions},
                re_client,
                title=group_title,
                precision=precision,
                tweak=tweak,
            )
            grid.addWidget(group, row, col, span, 1, Qt.AlignmentFlag.AlignTop)
            self.groups.append(group)
        grid.setRowStretch(grid.rowCount(), 1)
        labels = [
            c.label_widget for g in self.groups for c in g.controls if c.label_widget
        ]
        width = max((lbl.sizeHint().width() for lbl in labels), default=0)
        for lbl in labels:
            lbl.setFixedWidth(width)

        group_box = QGroupBox(title if title is not None else path)
        group_box.setLayout(grid)
        vbox = QVBoxLayout()
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(group_box)
        self.setLayout(vbox)

    def closeEvent(self, event):
        for group in self.groups:
            group.close()
        super().closeEvent(event)


class QtSlitsSelector(QWidget):
    """Dropdown of slits, with the :class:`QtSlitsControl` of the selected one below.

    Each control is built the first time its slits are selected, then kept.

    Parameters
    ----------
    slits : Mapping[str, str]
        Device name of each set of slits to its display title, in order.
    re_client : RunEngineClient
        Runs the moves, and describes and reads the slits.
    stacked, slits_class : optional
        Passed to each :class:`QtSlitsControl`.
    """

    def __init__(
        self,
        slits: Mapping[str, str],
        re_client: RunEngineClient,
        stacked: bool = True,
        slits_class: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._re_client = re_client
        self._stacked = stacked
        self._slits_class = slits_class
        self.controls: dict[str, QtSlitsControl] = {}

        self._combo = QComboBox()
        for path, title in slits.items():
            self._combo.addItem(title, path)
        self._pages = QStackedWidget()
        vbox = QVBoxLayout()
        vbox.addWidget(self._combo)
        vbox.addWidget(self._pages)
        vbox.addStretch(1)
        self.setLayout(vbox)

        if not slits:
            self._combo.setEnabled(False)
            self._pages.addWidget(QLabel("No slits found"))
            return
        self._combo.currentIndexChanged.connect(self._show)
        self._show(0)

    def select(self, path: str):
        """Show the control for the slits at ``path``."""
        self._combo.setCurrentIndex(self._combo.findData(path))

    def _show(self, index: int):
        path = self._combo.itemData(index)
        control = self.controls.get(path)
        if control is None:
            control = QtSlitsControl(
                path,
                self._re_client,
                title=self._combo.itemText(index),
                stacked=self._stacked,
                slits_class=self._slits_class,
            )
            self.controls[path] = control
            self._pages.addWidget(control)
        self._pages.setCurrentWidget(control)

    def closeEvent(self, event):
        for control in self.controls.values():
            control.close()
        super().closeEvent(event)
