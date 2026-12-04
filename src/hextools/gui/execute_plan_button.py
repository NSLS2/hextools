"""A button that runs one plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QPushButton

from hextools.gui._client_signals import QtRunEngineState
from hextools.gui.movable_control import set_enabled_keep_focus
from hextools.gui.plan_errors import show_plan_error
from hextools.gui.run_engine_clients import RunEngineClient, check_plan_name


class QtExecutePlanButton(QPushButton):
    """Runs ``plan(*args, **kwargs)`` through the RunEngine client when clicked.

    Enabled only while the RunEngine is idle. The tooltip shows the plan's
    description from the client's plan catalog, if it has one.

    Parameters
    ----------
    re_client : RunEngineClient
        Runs the plan.
    plan : str
        Namespace name of the plan, e.g. ``"reset_scan_id"``.
    args : Sequence, optional
        Positional arguments of the plan. Pass devices as
        :class:`~hextools.gui.run_engine_clients.DeviceName`; see
        :meth:`RunEngineClient.execute_plan`.
    kwargs : Mapping, optional
        Keyword arguments of the plan.
    label : str, optional
        Button text. Defaults to ``plan``.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        plan: str,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        label: str | None = None,
        parent=None,
    ):
        super().__init__(label if label is not None else plan, parent)
        self._re_client = re_client
        self._plan = check_plan_name(plan)
        self._args = tuple(args)
        self._kwargs = dict(kwargs or {})
        self._pending = False
        description = re_client.plan_catalog.get(plan)
        self.setToolTip((description.description or "") if description else "")
        self.clicked.connect(self._on_clicked)

        self._state = QtRunEngineState(re_client, self)
        self._state.changed.connect(lambda *_: self._update_enabled())
        self._update_enabled()

    @property
    def plan(self) -> str:
        """Namespace name of the plan the button runs."""
        return self._plan

    def _update_enabled(self):
        set_enabled_keep_focus(
            self, not self._pending and self._re_client.state == "idle"
        )

    def _on_clicked(self):
        if self._pending or self._re_client.state != "idle":
            return
        self._pending = True
        self._update_enabled()
        # Defer so the click handler returns before the plan runs.
        QTimer.singleShot(0, self._execute)

    def _execute(self):
        try:
            self._re_client.execute_plan(self._plan, *self._args, **self._kwargs)
        except Exception as error:
            show_plan_error(self, f"{self.text()} failed", error)
        finally:
            self._pending = False
            self._update_enabled()

    def closeEvent(self, event):
        self._state.stop()
        super().closeEvent(event)
