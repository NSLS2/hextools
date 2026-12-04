"""A Qt widget that builds a plan-submission form from a plan's catalog entry.

:class:`QtPlanWidget` looks a plan up by name in a RunEngine client's
:class:`~hextools.catalog.model.PlanCatalog` and builds an input field for each
parameter from its type with :func:`~hextools.gui.type_fields.build_field`, so
fields nest as the types do: devices get dropdowns, lists of numbers or strings
a comma-separated text field, other lists growable rows of their item type
(unique for devices), records a sub-form of their fields, and so on. Fields are
laid out in the order of the plan's parameters.

Parameters can instead take their values from callbacks, called on submission
(see ``value_callbacks``); the form has no entry for them.

A *single* device parameter that defaults to ``None`` is treated as auto-resolved
by the plan at run time and is omitted from the form, and a required parameter
whose type no form can build offers any device.

Device fields are offered and validated from the client's
:class:`~hextools.catalog.model.DeviceRegistry`, and offered again whenever it
changes. **Run Now** runs the plan through the client, unless the queue is
running, and **Add to Queue** adds it to the client's plan queue.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from qtpy.QtCore import QEvent, QSize, Qt, QTimer, Slot
from qtpy.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from hextools.catalog.generate import hint_mismatch
from hextools.catalog.model import NO_DEFAULT, Parameter, PlanDescription
from hextools.gui._client_signals import QtCatalog, QtQueueStatus
from hextools.gui.plan_errors import show_plan_error
from hextools.gui.run_engine_clients import (
    PlanError,
    PlanPausedError,
    QueueError,
    QueueItem,
    QueueStatus,
    RunEngineClient,
    _source,
    serialize,
)
from hextools.gui.type_fields import (
    UNSET,
    CallbackField,
    DeviceField,
    TypeField,
    build_field,
    field_form,
)


def _auto_resolved(param: Parameter) -> bool:
    """Whether the plan finds this optional device itself when it is None."""
    expr = param.type
    return (
        expr.get("kind") == "optional"
        and expr["of"].get("kind") == "device"
        and param.has_default
        and param.default is None
    )


def _check_value_callbacks(
    plan: PlanDescription, callbacks: Mapping[str, Callable[[], Any]]
) -> None:
    """Check each callback is for a parameter, and its return hint fits its type.

    Raises
    ------
    ValueError
        If a callback is for no parameter, or ``*args``/``**kwargs``.
    TypeError
        If a callback's return type hint doesn't fit its parameter's type.
    """
    params = {p.name: p for p in plan.parameters}
    for name, callback in callbacks.items():
        param = params.get(name)
        if param is None or param.kind in ("var_positional", "var_keyword"):
            raise ValueError(f"Plan {plan.name!r} has no parameter {name!r} to set")
        if not callable(callback):
            raise TypeError(f"The value callback for {name!r} is not callable")
        hint = _return_hint(callback, name)
        if hint is inspect.Signature.empty:
            continue
        reason = hint_mismatch(hint, param.type)
        if reason is not None:
            raise TypeError(
                f"The value callback for {name!r} returns {_hint_name(hint)}, "
                f"which may not fit the parameter: {reason}"
            )


def _return_hint(callback: Callable[[], Any], name: str) -> Any:
    try:
        signature = inspect.signature(callback, eval_str=True)
    except (TypeError, ValueError):
        return inspect.Signature.empty  # e.g. a builtin with no signature
    except NameError as error:
        raise TypeError(
            f"The value callback for {name!r} has hints that can't be resolved: {error}"
        ) from None
    return signature.return_annotation


def _hint_name(hint: Any) -> str:
    return getattr(hint, "__name__", None) or repr(hint).replace("typing.", "")


class _VerticalScrollArea(QScrollArea):
    """Scroll vertically only, always wide enough for content plus the scrollbar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def setWidget(self, widget: QWidget):
        super().setWidget(widget)
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):
        # Content width changes (e.g. devices populated, rows added) must re-size
        # the area.
        if obj is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().eventFilter(obj, event)

    def _content_width(self) -> int:
        widget = self.widget()
        if widget is None:
            return 0
        return (
            widget.minimumSizeHint().width()
            + self.verticalScrollBar().sizeHint().width()
            + 2 * self.frameWidth()
        )

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(max(hint.width(), self._content_width()), hint.height())

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(max(hint.width(), self._content_width()), hint.height())


class QtPlanWidget(QWidget):
    """Build and run a plan from its entry in a RunEngine client's plan catalog.

    Parameters
    ----------
    re_client : RunEngineClient
        Describes and runs the plan, and offers and validates its devices.
    plan_name : str
        Name of the plan in the client's plan catalog.
    parent : QWidget, optional
        Parent widget.
    title : str, optional
        Group box title. Default: derived from the plan name.
    on_save : Callable, optional
        Show a **Save** button, instead of **Add to Queue** and **Run Now**, that
        calls ``on_save`` with the plan's arguments by name, then closes the
        form. If it raises, the form stays open and shows why.
    value_callbacks : Mapping[str, Callable[[], Any]], optional
        Parameters to take from a callback instead of the form, by name. Each
        callback is called with no arguments when the plan is run, queued or
        saved, and its value checked against the parameter's type (devices may
        be given as objects, and records as dataclass instances). A callback
        with a return type hint must return values of the parameter's type.

    Raises
    ------
    KeyError
        If the client has no plan called ``plan_name``.
    ValueError
        If a value callback is for a parameter the plan doesn't have.
    TypeError
        If a value callback's return type hint doesn't fit its parameter's type.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        plan_name: str,
        parent=None,
        *,
        title: str | None = None,
        on_save: Callable[[dict[str, Any]], None] | None = None,
        value_callbacks: Mapping[str, Callable[[], Any]] | None = None,
    ):
        super().__init__(parent)
        self._re_client = re_client
        self._plan_name = plan_name
        self._on_save = on_save
        self._value_callbacks = dict(value_callbacks or {})
        try:
            self._plan = re_client.plan_catalog[plan_name]
        except KeyError:
            raise KeyError(
                f"No plan called {plan_name!r} in the RunEngine client's plan "
                "catalog; is it defined or imported in the profile namespace?"
            ) from None
        _check_value_callbacks(self._plan, self._value_callbacks)
        #: Each parameter's input field, by name, in signature order.
        self.fields: dict[str, TypeField] = {}

        if title is None:
            title = plan_name.replace("_", " ").title()

        outer = QVBoxLayout()
        group_box = QGroupBox(title)
        vbox = QVBoxLayout()

        # Inputs scroll instead of growing the window; the button and status stay
        # visible.
        fields = QWidget()
        fields_layout = QVBoxLayout(fields)
        fields_layout.setContentsMargins(0, 0, 0, 0)
        self._build_fields(fields_layout)
        fields_layout.addStretch()
        scroll = _VerticalScrollArea()
        scroll.setWidget(fields)
        vbox.addWidget(scroll, stretch=1)

        self._submit_button = QPushButton("Run Now")
        self._submit_button.clicked.connect(self._on_submit_clicked)
        self._queue_button = QPushButton("Add to Queue")
        self._queue_button.setToolTip("Add the plan to the back of the queue")
        self._queue_button.clicked.connect(self._on_queue_clicked)
        self._extra_kwargs: dict[str, Any] = {}
        self._extras_label = QLabel()
        self._extras_label.setWordWrap(True)
        self._extras_label.hide()
        vbox.addWidget(self._extras_label)
        buttons = QHBoxLayout()
        buttons.addWidget(self._queue_button)
        buttons.addWidget(self._submit_button)
        self._save_button = QPushButton("Save")
        self._save_button.clicked.connect(self._on_save_clicked)
        buttons.addWidget(self._save_button)
        self._queue_button.setVisible(on_save is None)
        self._submit_button.setVisible(on_save is None)
        self._save_button.setVisible(on_save is not None)
        vbox.addLayout(buttons)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        self._status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        vbox.addWidget(self._status_label)

        group_box.setLayout(vbox)
        outer.addWidget(group_box)
        self.setLayout(outer)

        self._catalog = QtCatalog(re_client, self)
        self._catalog.changed.connect(lambda *_: self._refresh_devices())
        self._refresh_devices()

        self._queue_status = QtQueueStatus(re_client, self)
        self._queue_status.changed.connect(self._update_run_button)
        self._update_run_button(re_client.queue_status())

    @Slot(object)
    def _update_run_button(self, status: QueueStatus):
        self._submit_button.setEnabled(not status.running)
        self._submit_button.setToolTip(
            "The queue is running: add the plan to the queue instead."
            if status.running
            else "Run the plan now, outside the queue"
        )

    # -- Pre-filling -----------------------------------------------------------

    def set_values(self, values: Mapping[str, Any]) -> None:
        """Fill the form with ``values``, by parameter name.

        Values the form has no field for, e.g. of devices the plan otherwise
        finds itself, are listed under the form and passed unchanged on **Run**,
        unless a plan call can't carry them (e.g. a ``dict``); those are left
        to the plan's defaults, and listed too.
        """
        remaining = dict(values)
        for name, field in self.fields.items():
            if name in remaining:
                field.set_value(remaining.pop(name))
        passed, dropped = {}, []
        for name, value in remaining.items():
            try:
                serialize(value)
            except TypeError:
                dropped.append(name)
            else:
                passed[name] = value
        self._extra_kwargs = passed
        notes = []
        if passed:
            notes.append(
                "Also passed as before: "
                + ", ".join(f"{k}={_source(v)}" for k, v in passed.items())
            )
        if dropped:
            notes.append(
                "Left to the plan's defaults (can't be passed from here): "
                + ", ".join(dropped)
            )
        self._extras_label.setText("\n".join(notes))
        self._extras_label.setVisible(bool(notes))

    # -- Form construction -----------------------------------------------------

    def _build_fields(self, vbox: QVBoxLayout):
        descriptions = {}
        for param in self._plan.parameters:
            if param.name in self._value_callbacks:
                self.fields[param.name] = CallbackField(
                    param.type, self._value_callbacks[param.name], self._re_client
                )
                continue
            if param.kind in ("var_positional", "var_keyword") or _auto_resolved(param):
                continue
            field = build_field(
                param.type,
                self._re_client,
                required=param.required,
                default=param.default if param.has_default else NO_DEFAULT,
            )
            if field is None:
                if not param.required:
                    continue  # Left to the plan's default.
                # No form can build this type; offer any device.
                field = DeviceField(None, self._re_client, required=True)
            self.fields[param.name] = field
            if param.description:
                descriptions[param.name] = param.description
        if not self.fields:
            return
        vbox.addWidget(field_form(self.fields, descriptions))

    # -- Device availability ---------------------------------------------------

    @Slot()
    def _refresh_devices(self):
        for field in self.fields.values():
            field.refresh()

    # -- Submission ------------------------------------------------------------

    def _plan_kwargs(self) -> dict | None:
        """Return the plan's arguments from the form, or None if they're invalid."""
        kwargs: dict[str, Any] = {}
        for name, field in self.fields.items():
            try:
                value = field.value()
            except ValueError as error:
                self._set_status(f"'{name}' {error}", error=True)
                return None
            if value is not UNSET:
                kwargs[name] = value
        return {**self._extra_kwargs, **kwargs}

    def _on_submit_clicked(self):
        kwargs = self._plan_kwargs()
        if kwargs is None:
            return
        self._set_status("Running\u2026")
        # Defer so the click handler returns before the plan runs.
        QTimer.singleShot(0, lambda: self._execute(kwargs))

    def _on_queue_clicked(self):
        kwargs = self._plan_kwargs()
        if kwargs is None:
            return
        try:
            self._re_client.item_add(QueueItem(self._plan_name, (), kwargs))
        except QueueError as error:
            self._set_status(f"Not added to the queue: {error}", error=True)
            return
        queued = len(self._re_client.queue_get().items)
        self._set_status(f"Added to the queue ({queued} queued).")

    def _on_save_clicked(self):
        kwargs = self._plan_kwargs()
        if kwargs is None or self._on_save is None:
            return
        try:
            self._on_save(kwargs)
        except Exception as error:
            self._set_status(f"Not saved: {error}", error=True)
            return
        self.close()

    def _execute(self, kwargs: dict):
        try:
            self._re_client.execute_plan(self._plan_name, **kwargs)
        except PlanPausedError as error:
            self._set_status("Plan paused.")
            show_plan_error(self, "Plan execution failed", error)
        except PlanError as error:
            self._set_status(f"Plan failed: {error}", error=True)
            show_plan_error(self, "Plan execution failed", error)
        else:
            self._set_status("Plan complete.")

    def _set_status(self, message: str, *, error: bool = False):
        self._status_label.setText(message)
        self._status_label.setStyleSheet("color: #DB3526;" if error else "")

    def closeEvent(self, event):
        self._catalog.stop()
        self._queue_status.stop()
        super().closeEvent(event)
