"""A form for a dataclass's fields that runs a job with what is entered."""

from __future__ import annotations

import dataclasses
import enum
import types
import typing
from collections.abc import Callable, Mapping
from typing import Any, Generic, TypeVar

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hextools.catalog.generate import type_expr
from hextools.catalog.model import NO_DEFAULT
from hextools.gui.jobs import QtLoggedJob
from hextools.gui.log_view import QtLogView
from hextools.gui.run_engine_clients import RecordValue, RunEngineClient
from hextools.gui.type_fields import (
    UNSET,
    CallbackField,
    TypeField,
    build_field,
    check_value_callbacks,
    field_form,
)

ParamsT = TypeVar("ParamsT")


class QtJobForm(QWidget, Generic[ParamsT]):
    """A form for the fields of dataclass ``parameters``, and a button that runs a job.

    Each field gets an input as a plan's parameter does in a plan form, from its
    type hint, with its default and its description (from the dataclass
    docstring's Attributes section) as a tooltip; a dataclass field annotated
    with :class:`~hextools.catalog.Inline` has its inputs on one line. The
    button builds an instance of ``parameters`` from the form and calls ``job``
    with it in a background thread (see :class:`QtLoggedJob`), showing what is
    logged to ``logger`` below the form; the button is disabled until the job
    ends. Devices are given by their registry names.

    Parameters
    ----------
    re_client : RunEngineClient
        Whose device registry offers and validates devices.
    parameters : type
        A dataclass whose fields are the job's parameters.
    job : callable
        Called with an instance of ``parameters``, in a worker thread.
    title : str, optional
        Title of the form; default: ``parameters``'s name.
    button_text : str, optional
        Text of the button that runs the job.
    logger : str, optional
        Name of the logger whose records are shown while the job runs;
        default: everything.
    on_exit : callable, optional
        Called on the GUI thread with what ``job`` returned, if it succeeded.
    value_callbacks : Mapping[str, Callable[[], Any]], optional
        Field name to a callable returning its value, called each time the job
        is run, e.g. from what's selected elsewhere; these fields get no input.
    show_log : bool, optional
        Show the job's log below the form; else in a window while it runs.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        parameters: type[ParamsT],
        job: Callable[[ParamsT], Any],
        *,
        title: str | None = None,
        button_text: str = "Run",
        logger: str | None = None,
        on_exit: Callable[[Any], Any] | None = None,
        value_callbacks: Mapping[str, Callable[[], Any]] | None = None,
        show_log: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        if not dataclasses.is_dataclass(parameters):
            raise TypeError(f"{parameters!r} is not a dataclass")
        self._re_client = re_client
        self.parameters = parameters
        self._job_func = job
        self._logger = logger
        self._on_exit = on_exit
        self._title = title or parameters.__name__
        self._job: QtLoggedJob | None = None
        expr = type_expr(parameters)
        callbacks = dict(value_callbacks or {})
        check_value_callbacks(
            {f["name"]: f["type"] for f in expr["fields"]},
            callbacks,
            f"{parameters.__name__}",
        )
        #: Each field's input, by name, in the dataclass's order.
        self.fields: dict[str, TypeField] = {}
        descriptions: dict[str, str] = {}
        for f in expr["fields"]:
            name = f["name"]
            if name in callbacks:
                self.fields[name] = CallbackField(f["type"], callbacks[name], re_client)
                continue
            field = build_field(
                f["type"],
                re_client,
                required=f["required"],
                default=f.get("default", NO_DEFAULT),
            )
            if field is None:
                if f["required"]:
                    raise TypeError(
                        f"No form field can be built for {parameters.__name__}."
                        f"{name}; give it a value callback"
                    )
                continue  # Left to its default.
            self.fields[name] = field
            if f.get("description"):
                descriptions[name] = f["description"]

        box = QGroupBox(title or parameters.__name__)
        box_layout = QVBoxLayout(box)
        box_layout.addWidget(field_form(self.fields, descriptions))
        self.button = QPushButton(button_text)
        self.button.clicked.connect(self.run)
        # The status beside the button, to save a row.
        self._status = QLabel()
        self._status.setWordWrap(True)
        self._status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        buttons = QHBoxLayout()
        buttons.addWidget(self._status, stretch=1)
        buttons.addWidget(self.button)
        box_layout.addLayout(buttons)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(box)
        #: The log of the most recent run, below the form; None with a window.
        self.log_view: QtLogView | None = None
        if show_log:
            self.log_view = QtLogView(
                watch=False, datefmt="%H:%M:%S", title=f"{self._title} Log"
            )
            self.log_view.setMinimumHeight(120)
            layout.addWidget(self.log_view, stretch=1)
        else:
            layout.addStretch()

    @property
    def running(self) -> bool:
        """Whether the job is running."""
        return self._job is not None

    def set_values(self, values: Mapping[str, Any]) -> None:
        """Fill the form with ``values``, by field name."""
        for name, value in values.items():
            if name in self.fields:
                self.fields[name].set_value(value)

    def value(self) -> ParamsT | None:
        """Return the parameters entered, or None, saying why, if they're invalid."""
        kwargs: dict[str, Any] = {}
        hints = typing.get_type_hints(self.parameters, include_extras=True)
        for name, field in self.fields.items():
            try:
                value = field.value()
            except ValueError as error:
                self._set_status(f"'{name}' {error}", error=True)
                return None
            if value is not UNSET:
                kwargs[name] = python_value(hints.get(name, Any), value)
        try:
            return self.parameters(**kwargs)
        except Exception as error:
            self._set_status(f"{type(error).__name__}: {error}", error=True)
            return None

    def run(self) -> QtLoggedJob | None:
        """Run the job with the form's parameters; return it, or None if not run."""
        if self.running:
            return None
        params = self.value()
        if params is None:
            return None
        job = QtLoggedJob(
            self._job_func,
            params,
            title=self._title,
            logger=self._logger,
            parent=self,
            on_exit=self._on_exit,
            log_view=self.log_view,
        )
        job.finished.connect(self._on_finished)
        self._job = job
        self.button.setEnabled(False)
        self._set_status("Running\u2026")
        job.start()
        return job

    def _on_finished(self, success: bool) -> None:
        error = self._job.error if self._job is not None else None
        self._job = None
        self.button.setEnabled(True)
        if success:
            self._set_status("Done.")
        elif error is not None:
            self._set_status(f"Failed: {type(error).__name__}: {error}", error=True)
        else:
            self._set_status("Failed.", error=True)

    def _set_status(self, message: str, *, error: bool = False) -> None:
        self._status.setText(message)
        self._status.setStyleSheet("color: #DB3526;" if error else "")


def python_value(hint: Any, value: Any) -> Any:
    """Return a field's ``value`` as type ``hint`` holds it.

    Records become their dataclass and enum values their member; containers
    are converted item by item. Devices stay registry names.
    """
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is typing.Annotated:
        return python_value(args[0], value)
    if value is None:
        return None
    if origin in (typing.Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        return python_value(options[0], value) if len(options) == 1 else value
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        return value if isinstance(value, hint) else hint(value)
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        fields = value.fields if isinstance(value, RecordValue) else value
        if isinstance(fields, Mapping):
            hints = typing.get_type_hints(hint, include_extras=True)
            return hint(
                **{k: python_value(hints.get(k, Any), v) for k, v in fields.items()}
            )
        return value
    if origin is tuple and isinstance(value, list | tuple):
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(python_value(args[0], v) for v in value)
        return tuple(python_value(a, v) for a, v in zip(args, value, strict=False))
    if origin is list and isinstance(value, list | tuple) and args:
        return [python_value(args[0], v) for v in value]
    if origin is dict and isinstance(value, Mapping) and len(args) == 2:
        return {k: python_value(args[1], v) for k, v in value.items()}
    return value
