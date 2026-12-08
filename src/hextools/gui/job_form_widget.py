"""A form for a function's parameters, built from its type hints, that runs it.

:class:`QtJobFormWidget` builds an input for each parameter of a function, as
every :class:`~hextools.gui.typed_form_widget.QtTypedFormWidget` does, from its
annotation, default and docstring, as for a plan in the plan catalog. Its
button calls the function with them in a background thread, showing its log.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import inspect
import types
import typing
from collections.abc import Callable, Mapping
from typing import Any

from qtpy.QtWidgets import QVBoxLayout, QWidget

from hextools.catalog.generate import describe_plan
from hextools.catalog.model import PlanDescription
from hextools.gui.jobs import QtLoggedJob
from hextools.gui.log_view import QtLogView
from hextools.gui.run_engine_clients import RecordValue, RunEngineClient
from hextools.gui.typed_form_widget import QtTypedFormWidget


def _unwrapped(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return the function under any partials and decorators."""
    while True:
        if isinstance(function, functools.partial):
            function = function.func
        elif hasattr(function, "__wrapped__"):
            function = inspect.unwrap(function)
        else:
            return function


class QtJobFormWidget(QtTypedFormWidget):
    """A form for a function's parameters, and a button that calls it with them.

    Each parameter gets an input as a plan's does in a plan form: from its type
    hint, with its default, and its description from the docstring's Parameters
    section as a tooltip. A dataclass parameter annotated with
    :class:`~hextools.catalog.Inline` has its inputs on one line. Arguments
    bound with :func:`functools.partial` get no input. The button calls ``job``
    with the values entered, by keyword and converted to their hinted types, in
    a background thread (see :class:`QtLoggedJob`), showing what is logged to
    ``logger`` below the form; the button is disabled until the job ends.
    Devices are given by their registry names.

    Parameters
    ----------
    re_client : RunEngineClient
        Whose device registry offers and validates devices.
    job : callable
        Called with the parameters by keyword, in a worker thread.
    title : str, optional
        Title of the form; default: from ``job``'s name.
    button_text : str, optional
        Text of the button that runs the job.
    logger : str, optional
        Name of the logger whose records are shown while the job runs;
        default: everything.
    on_exit : callable, optional
        Called on the GUI thread with what ``job`` returned, if it succeeded.
    value_callbacks : Mapping[str, Callable[[], Any]], optional
        Parameter name to a callable returning its value, called each time the
        job is run, e.g. from what's selected elsewhere; these get no input.
    show_log : bool, optional
        Show the job's log below the form; else in a window while it runs.
    parent : QWidget, optional
        Parent widget.

    Raises
    ------
    TypeError
        If a required parameter's type has no input, and no value callback; or
        it can only be passed by position.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        job: Callable[..., Any],
        *,
        title: str | None = None,
        button_text: str = "Run",
        logger: str | None = None,
        on_exit: Callable[[Any], Any] | None = None,
        value_callbacks: Mapping[str, Callable[[], Any]] | None = None,
        show_log: bool = True,
        parent: QWidget | None = None,
    ):
        function = _unwrapped(job)
        name = getattr(function, "__name__", "job")
        description = PlanDescription.from_dict(describe_plan(name, job, {}))
        for param in description.parameters:
            if param.kind == "positional_only" and param.required:
                raise TypeError(f"{name}() takes {param.name!r} by position only")
        form_title: str = title or name.replace("_", " ").strip().title()
        super().__init__(
            re_client,
            description.parameters,
            title=form_title,
            owner=f"{name}()",
            value_callbacks=value_callbacks,
            parent=parent,
        )
        self._job_func = job
        self._hints = typing.get_type_hints(function, include_extras=True)
        self._logger = logger
        self._on_exit = on_exit
        self._title = form_title
        self._job: QtLoggedJob | None = None
        self.button = self.add_button(button_text, self.run)
        #: The log of the most recent run, below the form; None with a window.
        self.log_view: QtLogView | None = None
        if show_log:
            self.log_view = QtLogView(
                watch=False, datefmt="%H:%M:%S", title=f"{form_title} Log"
            )
            self.log_view.setMinimumHeight(120)
            layout = typing.cast(QVBoxLayout, self.layout())
            # The form keeps its height; the log takes the rest.
            layout.setStretch(0, 0)
            layout.addWidget(self.log_view, stretch=1)

    @property
    def running(self) -> bool:
        """Whether the job is running."""
        return self._job is not None

    def arguments(self) -> dict[str, Any] | None:
        """Return the job's arguments from the form, or None, saying why, if invalid.

        Each is converted to its parameter's hinted type: records become their
        dataclass and enum values their member.
        """
        values = self.values()
        if values is None:
            return None
        return {
            name: python_value(self._hints.get(name, Any), value)
            for name, value in values.items()
        }

    def run(self) -> QtLoggedJob | None:
        """Run the job with the form's values; return it, or None if not run."""
        if self.running:
            return None
        kwargs = self.arguments()
        if kwargs is None:
            return None
        job = QtLoggedJob(
            # Bound here, so the job's arguments can't clash with the job's own.
            functools.partial(self._job_func, **kwargs),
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
