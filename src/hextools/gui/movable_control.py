"""One-line control for a movable, after the Phoebus motor widget."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from hextools.catalog.model import TypeExpr
from hextools.gui._client_signals import QtRunEngineState
from hextools.gui.plan_errors import show_plan_error
from hextools.gui.run_engine_clients import (
    DeviceName,
    PlanPausedError,
    RunEngineClient,
    check_plan_name,
)
from hextools.gui.signal_status import QtSignalStatus

_INVALID_STYLE = "border: 1px solid #c62828;"
_STAGED_STYLE = "border: 1px solid #e0a800;"
_SCALAR_KINDS: dict[str, type] = {
    "boolean": bool,
    "integer": int,
    "number": float,
    "string": str,
}

#: Called with ``(control, value)`` to stage a setpoint, or ``value=None`` to unstage.
StageHandler = Callable[["QtMovableControl", Any], None]


def set_enabled_keep_focus(widget: QWidget, enabled: bool):
    """Enable or disable ``widget`` without Qt passing its focus to the next one."""
    if not enabled and widget.hasFocus():
        widget.clearFocus()
    widget.setEnabled(enabled)


class _SelectOnClickLineEdit(QLineEdit):
    """Line edit whose value is selected by the click that focuses it.

    So a new value can be typed straight over it; later clicks place the cursor.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._select_on_release = False

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._select_on_release = event.reason() == Qt.FocusReason.MouseFocusReason

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        # The press placed the cursor; select now unless the user dragged a range.
        if self._select_on_release and not self.hasSelectedText():
            self.selectAll()
        self._select_on_release = False


def _enum_choices(expr: TypeExpr | None) -> list[tuple[str, Any]] | None:
    """``(text, value)`` of each choice of an ``enum`` type, or None for others."""
    if expr is None or expr.get("kind") != "enum":
        return None
    return [(str(c.get("label", c["value"])), c["value"]) for c in expr["choices"]]


class QtMovableControl(QWidget):
    """``label  [setpoint]  [<] [tweak] [>]  readback  [Stop]`` for a movable.

    Entering a setpoint runs ``move_plan(path, value)`` through the RunEngine
    client, and the tweak buttons run ``tweak_plan(path, -tweak)`` /
    ``tweak_plan(path, tweak)``. Tweaks are offered only for int and float
    movables with a ``tweak_plan``; enum and bool movables get a dropdown
    setpoint. The setpoint starts at the first readback value.

    With ``direct``, moves bypass the RunEngine: the setpoint is set with
    :meth:`RunEngineClient.set_value`, and a tweak sets the movable to its
    latest readback plus or minus the step, so there is no plan, history entry
    or documents. Moves are still only offered while the RunEngine is idle, so
    they can't fight a plan's.

    A ``Stoppable`` movable gets a **Stop** button, enabled only while the row's
    own move (or its group's, see :meth:`set_busy`) is under way. With
    ``direct``, it stops the movable with :meth:`RunEngineClient.stop_device`.
    Otherwise it pauses the RunEngine, which stops the movables the plan moved,
    then stops the paused plan.

    Parameters
    ----------
    path : str
        Name of the movable in the client's device registry, e.g.
        ``"sample_tower.y"``.
    re_client : RunEngineClient
        Runs the moves, describes the movable, and reads its readback.
    label : str, optional
        Row label. Defaults to ``path``.
    readback : str, optional
        Name of what the readback shows. Defaults to ``path`` if the movable is
        subscribable.
    value_type : TypeExpr, optional
        The type ``set`` takes, e.g. an ``enum`` type for a dropdown. Defaults
        to the registry's ``set_type`` of the movable, which most ophyd v1
        devices lack.
    precision : int, optional
        Decimal places shown for a float readback.
    tweak : float, optional
        Initial tweak step.
    move_plan : str, optional
        Name of a plan called as ``move_plan(device, value, device, value, ...)``
        that returns once the move is complete.
    tweak_plan : str or None, optional
        Name of the relative-move plan, with the same signature. None disables
        tweaking.
    direct : bool, optional
        Set the movable directly instead of running ``move_plan`` and
        ``tweak_plan``; tweaks then need a readback. Default: False.
    """

    def __init__(
        self,
        path: str,
        re_client: RunEngineClient,
        label: str | None = None,
        readback: str | None = None,
        precision: int = 3,
        tweak: float = 1.0,
        value_type: TypeExpr | None = None,
        move_plan: str = "mv",
        tweak_plan: str | None = "mvr",
        direct: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        try:
            node = re_client.device_registry.node(path)
        except KeyError:
            node = None
        if node is None or "Movable" not in node.protocols:
            raise ValueError(f"No movable called {path!r}")
        self._path = path
        self._re_client = re_client
        self._move_plan = check_plan_name(move_plan)
        self._tweak_plan = check_plan_name(tweak_plan) if tweak_plan else None
        self._direct = direct
        self._last_readback: Any = None
        self._pending = False
        self._moving = False
        self._stop_requested = False
        self._tweak_space = False  # placeholders added by align()
        self._stop_space = False
        self._busy = False
        self._stage: StageHandler | None = None
        self._original: Any = None
        self._precision = precision
        expr = value_type if value_type is not None else node.set_type
        self._enum_choices = _enum_choices(expr)
        self._type = _SCALAR_KINDS.get(expr.get("kind", "")) if expr else None
        if self._type is None and self._enum_choices is None:
            kind = expr.get("kind") if expr else "an unknown type"
            raise TypeError(
                f"{path!r} takes {kind}; "
                "only bool, int, float, str, and enum setpoints are supported"
            )

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        if readback is None and "Subscribable" in node.protocols:
            readback = path
        self._readback = (
            QtSignalStatus(
                re_client,
                readback,
                label=label or path,
                precision=precision,
            )
            if readback is not None
            else None
        )
        if self._readback is not None:
            # The label leads the row; the readback's value follows the controls.
            row.addWidget(self._readback.label_widget)

        self._controls: list[QWidget] = []
        self._setpoint = self._make_setpoint()
        row.addWidget(self._setpoint)
        if self._readback is not None:
            self._readback.value_changed.connect(self._init_setpoint)
            self._readback.value_changed.connect(self._on_readback)
        self._tweak: QLineEdit | None = None
        self._tweak_widgets: list[QWidget] = []
        # A direct tweak is relative to the readback, so needs one.
        can_tweak = self._readback is not None or not direct
        if self._is_numeric and self._tweak_plan is not None and can_tweak:
            left, tweak_edit, right = _tweak_widgets(tweak, self._type)
            self._tweak = tweak_edit
            for button, sign in ((left, -1), (right, 1)):
                button.clicked.connect(lambda *_, s=sign: self._on_tweak(s))
            for widget in (left, self._tweak, right):
                row.addWidget(widget)
                self._controls.append(widget)
                self._tweak_widgets.append(widget)
        if self._readback is not None:
            row.addWidget(self._readback, stretch=1)
        self._stop_button: QPushButton | None = None
        if "Stoppable" in node.protocols:
            self._stop_button = _stop_button()
            self._stop_button.setToolTip(
                f"Stop {path}"
                if direct
                else f"Stop {path}'s move by pausing the RunEngine, then end the plan"
            )
            self._stop_button.clicked.connect(lambda *_: self._on_stop())
            row.addWidget(self._stop_button)
        self._row = row
        self.setLayout(row)

        self._state = QtRunEngineState(re_client, self)
        self._state.changed.connect(lambda *_: self._update_enabled())
        self._update_enabled()

    @property
    def _is_numeric(self) -> bool:
        return self._type in (int, float)

    @property
    def label_widget(self) -> QLabel | None:
        """The row label, e.g. for aligning several rows; None without a readback."""
        return self._readback.label_widget if self._readback is not None else None

    @property
    def path(self) -> str:
        """Validated namespace path of the movable."""
        return self._path

    @property
    def has_tweak(self) -> bool:
        """Whether the row has tweak buttons."""
        return self._tweak is not None

    @property
    def has_stop(self) -> bool:
        """Whether the row has a **Stop** button, as the movable is ``Stoppable``."""
        return self._stop_button is not None

    @property
    def setpoint_width(self) -> int:
        """The width the setpoint field needs."""
        return max(self._setpoint.sizeHint().width(), self._setpoint.minimumWidth())

    def align(self, setpoint_width: int, tweak: bool, stop: bool) -> None:
        """Line up with other rows.

        Fixes the setpoint's width, and keeps space for tweak buttons and a
        **Stop** button where this row has none but others do, at the end of the
        row so the readback stays next to the setpoint.
        """
        self._setpoint.setFixedWidth(setpoint_width)
        if tweak and not self.has_tweak and not self._tweak_space:
            # After the readback, which then stays next to the setpoint.
            after = self._readback if self._readback is not None else self._setpoint
            index = self._row.indexOf(after) + 1
            for widget in reversed(_tweak_widgets(1.0, self._type)):
                self._row.insertWidget(index, _placeholder(widget))
            self._tweak_space = True
        if stop and not self.has_stop and not self._stop_space:
            self._row.addWidget(_placeholder(_stop_button()))
            self._stop_space = True

    def consume_stop_request(self) -> bool:
        """Return whether **Stop** paused the RunEngine since last asked, and forget it.

        For whoever ran the paused plan, e.g. a group's batch move, to stop it.
        """
        requested, self._stop_requested = self._stop_requested, False
        return requested

    def preset_button(self, value: Any, text: str | None = None) -> QPushButton:
        """Return a button that moves to ``value`` as the setpoint would.

        It moves the same way (by plan, or directly), is enabled only when the
        setpoint is, and in batch mode stages ``value``. Place it anywhere.
        """
        button = QPushButton(text if text is not None else str(value))
        button.setToolTip(f"Move {self._path} to {value}")
        button.clicked.connect(lambda *_: self._move(value))
        self._controls.append(button)
        self._update_enabled()
        return button

    def set_batch(self, handler: StageHandler | None):
        """Stage setpoints with ``handler`` instead of moving; None moves again.

        Tweaks are disabled while staging. A setpoint changed back to the value it
        had when staging began (see :meth:`capture_original`) is unstaged.
        """
        self._stage = handler
        if handler is not None:
            self.capture_original()
        self.mark_staged(False)
        self._update_enabled()

    def capture_original(self):
        """Remember the current setpoint as the value that needs no move."""
        self._original = self._current_value()

    def _current_value(self) -> Any:
        """Return the setpoint's value, or None if it is empty or invalid."""
        setpoint = self._setpoint
        if isinstance(setpoint, QComboBox):
            index = setpoint.currentIndex()
            return setpoint.itemData(index) if index >= 0 else None
        try:
            return self._parse(setpoint.text().strip())  # type: ignore[attr-defined]
        except ValueError:
            return None

    def _is_original(self, value: Any) -> bool:
        if self._original is None:
            return False
        if self._type is float:
            # Compare as displayed, so re-typing the shown value counts as unchanged.
            return self._format(value) == self._format(self._original)
        return value == self._original

    def mark_staged(self, staged: bool):
        """Highlight the setpoint while it holds a staged value."""
        self._setpoint.setStyleSheet(_STAGED_STYLE if staged else "")
        self._setpoint.setToolTip("Staged for the batch move" if staged else "")

    def set_busy(self, busy: bool):
        """Disable the inputs while an outside move, e.g. a batch, is running."""
        self._busy = busy
        self._update_enabled()

    def _init_setpoint(self, value: Any):
        """Start the setpoint at the first readback, unless the user got there first."""
        if self._readback is not None:
            self._readback.value_changed.disconnect(self._init_setpoint)
        setpoint = self._setpoint
        if isinstance(setpoint, QComboBox):
            if setpoint.currentIndex() == -1:
                for i in range(setpoint.count()):
                    if setpoint.itemData(i) == value:
                        setpoint.setCurrentIndex(i)
                        break
        elif isinstance(setpoint, QLineEdit) and not setpoint.text():
            text = self._format(value)
            if text is not None:
                setpoint.setText(text)
        if self._stage is not None and self._original is None:
            self._original = value

    def _format(self, value: Any) -> str | None:
        """Setpoint text for a readback ``value``, or None if it doesn't fit."""
        if isinstance(value, bool):
            return None
        if self._type is float and isinstance(value, int | float | np.number):
            return f"{float(value):.{self._precision}f}"
        if self._type is int and isinstance(value, int | np.integer):
            return str(int(value))
        if self._type is str and isinstance(value, str):
            return value
        return None

    def _make_setpoint(self) -> QWidget:
        choices = self._choices()
        if choices is not None:
            combo = QComboBox()
            combo.setPlaceholderText("Select\u2026")
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            combo.setMinimumWidth(100)
            for text, value in choices:
                combo.addItem(text, value)
            combo.setCurrentIndex(-1)
            combo.activated.connect(lambda i: self._move(combo.itemData(i)))
            self._controls.append(combo)
            return combo
        edit = _SelectOnClickLineEdit()
        edit.setFixedWidth(100)
        edit.setPlaceholderText("Setpoint")
        edit.returnPressed.connect(lambda: self._on_setpoint_entered(edit))
        edit.editingFinished.connect(lambda: self._on_setpoint_finished(edit))
        edit.textEdited.connect(lambda *_: self._on_setpoint_edited(edit))
        self._controls.append(edit)
        return edit

    def _on_setpoint_edited(self, edit: QLineEdit):
        edit.setStyleSheet("")
        # A staged value no longer matches the text, so drop it until re-staged.
        if self._stage is not None:
            self._stage(self, None)

    def _on_setpoint_finished(self, edit: QLineEdit):
        """In batch mode, stage an edited setpoint once focus leaves it."""
        if self._stage is None or not edit.isModified():
            return
        edit.setModified(False)
        self._on_setpoint_entered(edit)

    def _choices(self) -> list[tuple[str, Any]] | None:
        """``(text, value)`` options for a dropdown setpoint, or None for free text."""
        if self._type is bool:
            return [("True", True), ("False", False)]
        return self._enum_choices

    def _parse(self, text: str) -> Any:
        if self._type in (int, float):
            return self._type(text)
        return text

    def _on_setpoint_entered(self, edit: QLineEdit):
        try:
            value = self._parse(edit.text().strip())
        except ValueError:
            edit.setStyleSheet(_INVALID_STYLE)
            edit.setToolTip(f"Not a valid {self._type.__name__}")  # type: ignore[union-attr]
            return
        edit.setToolTip("")
        self._move(value)

    def _on_readback(self, value: Any):
        self._last_readback = value

    def _on_tweak(self, sign: int):
        if self._tweak is None or self._tweak_plan is None:
            return
        try:
            step = self._parse(self._tweak.text().strip())
        except ValueError:
            self._tweak.setStyleSheet(_INVALID_STYLE)
            return
        self._tweak.setStyleSheet("")
        if not self._direct:
            self._run(self._tweak_plan, sign * step)
        elif isinstance(self._last_readback, int | float | np.number):
            self._run_direct(self._type(self._last_readback + sign * step))  # type: ignore[misc]

    def _move(self, value: Any):
        if self._stage is not None:
            self._stage(self, None if self._is_original(value) else value)
            return
        if self._direct:
            self._run_direct(value)
        else:
            self._run(self._move_plan, value)

    def _run_direct(self, value: Any):
        """Set the movable to ``value`` without the RunEngine."""
        if self._pending or self._busy or self._re_client.state != "idle":
            return
        try:
            future = self._re_client.set_value(self._path, value)
        except Exception as error:
            show_plan_error(self, f"Moving {self._path} failed", error)
            return
        self._pending = True
        self._update_enabled()
        call_when_done([future], self, self._on_direct_done)

    def _on_direct_done(self, errors: list[BaseException]):
        self._pending = False
        self._update_enabled()
        if errors:
            show_plan_error(self, f"Moving {self._path} failed", errors[0])

    def _run(self, plan_name: str, value: Any):
        if self._pending or self._busy or self._re_client.state != "idle":
            return
        self._pending = True
        self._update_enabled()
        # Defer so the click handler returns before the plan runs.
        QTimer.singleShot(0, lambda: self._execute(plan_name, value))

    def _execute(self, plan_name: str, value: Any):
        self._stop_requested = False
        try:
            # Another plan may have started since the click.
            if self._re_client.state != "idle":
                raise RuntimeError("RunEngine is busy!")
            self._moving = True
            self._update_enabled()
            self._re_client.execute_plan(plan_name, DeviceName(self._path), value)
        except PlanPausedError as error:
            if self.consume_stop_request():
                stop_paused_plan(self, self._re_client, f"Stopping {self._path}")
            else:
                show_plan_error(self, f"Moving {self._path} failed", error)
        except Exception as error:
            show_plan_error(self, f"Moving {self._path} failed", error)
        finally:
            self._moving = False
            self._pending = False
            self._update_enabled()

    def _on_stop_done(self, errors: list[BaseException]):
        if errors:
            show_plan_error(self, f"Stopping {self._path} failed", errors[0])

    def _on_stop(self):
        if self._direct:
            try:
                future = self._re_client.stop_device(self._path)
            except Exception as error:
                show_plan_error(self, f"Stopping {self._path} failed", error)
                return
            call_when_done([future], self, self._on_stop_done)
            return
        if not (self._moving or self._busy):
            return
        self._stop_requested = True
        try:
            # An immediate pause stops every movable the plan moved.
            self._re_client.pause(defer=False)
        except Exception as error:
            # e.g. the plan finished first, so there is nothing to stop.
            self._stop_requested = False
            if self._re_client.state != "idle":
                show_plan_error(self, f"Stopping {self._path} failed", error)

    def _update_enabled(self):
        enabled = (
            not self._pending and not self._busy and self._re_client.state == "idle"
        )
        for widget in self._controls:
            batching = self._stage is not None and widget in self._tweak_widgets
            set_enabled_keep_focus(widget, enabled and not batching)
        if self._stop_button is not None:
            state = self._re_client.state
            # Only while this row's move (or its group's) is under way.
            if self._direct:
                can_stop = self._pending or self._busy
            else:
                can_stop = (self._moving or self._busy) and state == "running"
            set_enabled_keep_focus(self._stop_button, can_stop)

    def closeEvent(self, event):
        self._state.stop()
        if self._readback is not None:
            self._readback.close()
        super().closeEvent(event)


class _FuturesWatcher(QObject):
    """Calls back on the Qt thread once some futures, done on another, are."""

    _done = Signal(object)

    def __init__(
        self,
        futures: Sequence[Future[Any]],
        parent: QObject,
        callback: Callable[[list[BaseException]], None],
    ):
        super().__init__(parent)
        self._left = len(futures)
        self._errors: list[BaseException] = []
        self._callback = callback
        self._done.connect(self._on_done)
        if not futures:
            QTimer.singleShot(0, lambda: callback([]))
        for future in futures:
            future.add_done_callback(self._emit_done)

    def _emit_done(self, future: Future[Any]):
        try:
            self._done.emit(future)
        except RuntimeError:
            pass  # Deleted with its parent before the future was done.

    def _on_done(self, future: Future[Any]):
        if future.exception() is not None:
            self._errors.append(future.exception())  # type: ignore[arg-type]
        self._left -= 1
        if self._left == 0:
            self._callback(self._errors)
            self.deleteLater()


def call_when_done(
    futures: Sequence[Future[Any]],
    parent: QObject,
    callback: Callable[[list[BaseException]], None],
) -> None:
    """Call ``callback`` with the errors of ``futures`` once all are done.

    ``callback`` runs on the Qt thread of ``parent``, however the futures
    finish; nothing is called if ``parent`` is deleted first.
    """
    _FuturesWatcher(futures, parent, callback)


def stop_paused_plan(parent: QWidget, re_client: RunEngineClient, what: str) -> None:
    """End a plan that a **Stop** paused, so the RunEngine is idle again."""
    try:
        re_client.stop()
    except Exception as error:
        show_plan_error(parent, f"{what} failed", error)


def align_controls(controls: Sequence[QtMovableControl], label_padding: int = 12):
    """Line up rows' labels, setpoints, tweak buttons and **Stop** buttons."""
    labels = [c.label_widget for c in controls if c.label_widget]
    # Padding keeps the readback clear of the longest label.
    width = max((lbl.sizeHint().width() for lbl in labels), default=0) + label_padding
    for lbl in labels:
        lbl.setFixedWidth(width)
    setpoint = max((c.setpoint_width for c in controls), default=0)
    tweak = any(c.has_tweak for c in controls)
    stop = any(c.has_stop for c in controls)
    for control in controls:
        control.align(setpoint, tweak, stop)


def _tweak_widgets(
    step: float, datatype: type | None
) -> tuple[QPushButton, QLineEdit, QPushButton]:
    """``[<] [step] [>]``, unconnected."""
    left = QPushButton("\u25c0")
    right = QPushButton("\u25b6")
    edit = _SelectOnClickLineEdit(_format_number(step, datatype))
    edit.setFixedWidth(70)
    edit.setAlignment(Qt.AlignmentFlag.AlignRight)
    edit.setToolTip("Tweak step")
    for button, sign in ((left, -1), (right, 1)):
        button.setFixedWidth(28)
        button.setToolTip(f"Tweak by {'-' if sign < 0 else '+'}step")
    return left, edit, right


def _stop_button() -> QPushButton:
    button = QPushButton("Stop")
    button.setObjectName("stopButton")
    return button


def _placeholder(widget: QWidget) -> QWidget:
    """Hide ``widget`` but keep its space, to line a row up with others."""
    policy = widget.sizePolicy()
    policy.setRetainSizeWhenHidden(True)
    widget.setSizePolicy(policy)
    widget.setEnabled(False)
    widget.hide()
    return widget


def _format_number(value: float, datatype: type | None) -> str:
    return str(int(value)) if datatype is int else f"{value:g}"
