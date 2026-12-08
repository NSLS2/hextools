"""A Qt widget that builds a plan-submission form from a plan's catalog entry.

:class:`QtPlanFormWidget` looks a plan up by name in a RunEngine client's
:class:`~hextools.catalog.model.PlanCatalog` and builds an input field for each
parameter from its type, as every
:class:`~hextools.gui.typed_form_widget.QtTypedFormWidget` does: devices get
dropdowns (unique in lists), records a sub-form of their fields, and so on.
Fields are laid out in the order of the plan's parameters.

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

from collections.abc import Callable, Mapping
from typing import Any

from qtpy.QtCore import QTimer, Slot
from qtpy.QtWidgets import QLabel, QWidget

from hextools.catalog.model import Parameter
from hextools.gui._client_signals import QtQueueStatus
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
from hextools.gui.type_fields import DeviceField, TypeField
from hextools.gui.typed_form_widget import QtTypedFormWidget


def _auto_resolved(param: Parameter) -> bool:
    """Whether the plan finds this optional device itself when it is None."""
    expr = param.type
    return (
        expr.get("kind") == "optional"
        and expr["of"].get("kind") == "device"
        and param.has_default
        and param.default is None
    )


class QtPlanFormWidget(QtTypedFormWidget):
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
        parent: QWidget | None = None,
        *,
        title: str | None = None,
        on_save: Callable[[dict[str, Any]], None] | None = None,
        value_callbacks: Mapping[str, Callable[[], Any]] | None = None,
    ):
        try:
            plan = re_client.plan_catalog[plan_name]
        except KeyError:
            raise KeyError(
                f"No plan called {plan_name!r} in the RunEngine client's plan "
                "catalog; is it defined or imported in the profile namespace?"
            ) from None
        super().__init__(
            re_client,
            plan.parameters,
            title=title or plan_name.replace("_", " ").title(),
            owner=f"Plan {plan_name!r}",
            value_callbacks=value_callbacks,
            parent=parent,
        )
        self._plan_name = plan_name
        self._plan = plan
        self._on_save = on_save
        self._extra_kwargs: dict[str, Any] = {}
        self._extras_label = QLabel()
        self._extras_label.setWordWrap(True)
        self._extras_label.hide()
        self._notes.addWidget(self._extras_label)

        self._queue_button = self.add_button(
            "Add to Queue",
            self._on_queue_clicked,
            "Add the plan to the back of the queue",
        )
        self._submit_button = self.add_button("Run Now", self._on_submit_clicked)
        self._save_button = self.add_button("Save", self._on_save_clicked)
        self._queue_button.setVisible(on_save is None)
        self._submit_button.setVisible(on_save is None)
        self._save_button.setVisible(on_save is not None)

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

    # -- Form construction -----------------------------------------------------

    def _skip(self, param: Parameter) -> bool:
        # A single device defaulting to None is found by the plan at run time.
        return _auto_resolved(param)

    def _unbuildable(self, param: Parameter) -> TypeField | None:
        if not param.required:
            return None  # Left to the plan's default.
        # No form can build this type; offer any device.
        return DeviceField(None, self._re_client, required=True)

    # -- Pre-filling -----------------------------------------------------------

    def set_values(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Fill the form with ``values``, by parameter name.

        Values the form has no field for, e.g. of devices the plan otherwise
        finds itself, are listed under the form and passed unchanged on **Run**,
        unless a plan call can't carry them (e.g. a ``dict``); those are left
        to the plan's defaults, and listed too.

        Returns
        -------
        dict
            The values the form has no field for.
        """
        remaining = super().set_values(values)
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
        return remaining

    # -- Submission ------------------------------------------------------------

    def _plan_kwargs(self) -> dict | None:
        """Return the plan's arguments from the form, or None if they're invalid."""
        values = self.values()
        if values is None:
            return None
        return {**self._extra_kwargs, **values}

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

    def closeEvent(self, event):
        self._queue_status.stop()
        super().closeEvent(event)
