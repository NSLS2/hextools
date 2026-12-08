"""A form of input fields built from the type hints of a callable's parameters.

:class:`QtTypedFormWidget` builds an input field for each parameter from its
type with :func:`~hextools.gui.type_fields.build_field`, so fields nest as the
types do: devices get dropdowns, lists of numbers or strings a comma-separated
text field, other lists growable rows of their item type, records a sub-form of
their fields, and so on. Subclasses say what the form is for:
:class:`~hextools.gui.plan_form_widget.QtPlanFormWidget` runs or queues a plan,
:class:`~hextools.gui.job_form_widget.QtJobFormWidget` calls a function.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from qtpy.QtCore import QEvent, QSize, Qt, Slot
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

from hextools.catalog.model import NO_DEFAULT, Parameter
from hextools.gui._client_signals import QtCatalog
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.type_fields import (
    UNSET,
    CallbackField,
    TypeField,
    build_field,
    check_value_callbacks,
    field_form,
)

_VARIADIC = ("var_positional", "var_keyword")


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

    def _content_height(self, lines: int) -> int:
        """Return the content's height, up to ``lines`` lines of text."""
        widget = self.widget()
        if widget is None:
            return 0
        content = widget.sizeHint().height() + 2 * self.frameWidth()
        return min(content, lines * self.fontMetrics().height())

    def minimumSizeHint(self) -> QSize:
        # A short form keeps its height, so what's beside it (e.g. a log) gives
        # way first; a long one scrolls once squeezed to some lines.
        hint = super().minimumSizeHint()
        return QSize(
            max(hint.width(), self._content_width()),
            max(hint.height(), self._content_height(16)),
        )

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(
            max(hint.width(), self._content_width()),
            max(hint.height(), self._content_height(36)),
        )


class QtTypedFormWidget(QWidget):
    """A titled form with an input for each of a callable's parameters, by type.

    Fields are laid out in the parameters' order, in an area that scrolls
    rather than growing the window, above a row of the subclass's buttons
    (see :meth:`add_button`) beside a status line. ``*args`` and ``**kwargs``
    get no field. Device fields are offered and validated from the client's
    device registry, and offered again whenever it changes.

    Parameters
    ----------
    re_client : RunEngineClient
        Whose device registry offers and validates devices.
    parameters : Sequence[Parameter]
        The parameters, as the plan catalog describes them.
    title : str
        Title of the form's box.
    owner : str
        What the parameters are of, for errors, e.g. ``"Plan 'count'"``.
    value_callbacks : Mapping[str, Callable[[], Any]], optional
        Parameters to take from a callback instead of the form, by name. Each
        callback is called with no arguments when the values are read, and its
        value checked against the parameter's type (devices may be given as
        objects, and records as dataclass instances). A callback with a return
        type hint must return values of the parameter's type.
    parent : QWidget, optional
        Parent widget.

    Raises
    ------
    ValueError
        If a value callback is for a parameter there isn't.
    TypeError
        If a value callback's return type hint doesn't fit its parameter's type.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        parameters: Sequence[Parameter],
        *,
        title: str,
        owner: str,
        value_callbacks: Mapping[str, Callable[[], Any]] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._re_client = re_client
        self._value_callbacks = dict(value_callbacks or {})
        check_value_callbacks(
            {p.name: p.type for p in parameters if p.kind not in _VARIADIC},
            self._value_callbacks,
            owner,
        )
        #: Each parameter's input field, by name, in the parameters' order.
        self.fields: dict[str, TypeField] = {}
        descriptions = self._build_fields(parameters)

        # Inputs scroll instead of growing the window; the buttons and status
        # stay visible.
        fields = QWidget()
        fields.setObjectName("TypeFieldContainer")
        fields_layout = QVBoxLayout(fields)
        fields_layout.setContentsMargins(0, 0, 0, 0)
        if self.fields:
            fields_layout.addWidget(field_form(self.fields, descriptions))
        fields_layout.addStretch()
        scroll = _VerticalScrollArea()
        # Transparent, with its viewport, so the fields take the box's colour.
        scroll.setObjectName("TypeFieldScroll")
        scroll.setWidget(fields)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        self._status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        #: Below the fields, above the buttons: for notes about the form.
        self._notes = QVBoxLayout()
        self._buttons = QHBoxLayout()
        self._buttons.addWidget(self._status_label, stretch=1)

        self._group_box = QGroupBox(title)
        box_layout = QVBoxLayout(self._group_box)
        box_layout.addWidget(scroll, stretch=1)
        box_layout.addLayout(self._notes)
        box_layout.addLayout(self._buttons)
        outer = QVBoxLayout(self)
        outer.addWidget(self._group_box, stretch=1)

        self._catalog = QtCatalog(re_client, self)
        self._catalog.changed.connect(lambda *_: self._refresh_devices())
        self._refresh_devices()

    # -- Form construction -----------------------------------------------------

    def _build_fields(self, parameters: Sequence[Parameter]) -> dict[str, str]:
        """Fill :attr:`fields`; return the parameters' descriptions, by name."""
        descriptions = {}
        for param in parameters:
            if param.name in self._value_callbacks:
                self.fields[param.name] = CallbackField(
                    param.type, self._value_callbacks[param.name], self._re_client
                )
                continue
            if param.kind in _VARIADIC or self._skip(param):
                continue
            field = build_field(
                param.type,
                self._re_client,
                required=param.required,
                default=param.default if param.has_default else NO_DEFAULT,
            )
            if field is None:
                field = self._unbuildable(param)
                if field is None:
                    continue
            self.fields[param.name] = field
            if param.description:
                descriptions[param.name] = param.description
        return descriptions

    def _skip(self, param: Parameter) -> bool:
        """Whether ``param`` gets no field, e.g. as it's found otherwise."""
        return False

    def _unbuildable(self, param: Parameter) -> TypeField | None:
        """Return a field for ``param``, whose type none can be built for.

        By default none: an optional parameter is left to its default, and a
        required one is an error.

        Raises
        ------
        TypeError
            If ``param`` is required.
        """
        if param.required:
            raise TypeError(
                f"No form field can be built for {param.name!r}; give it a "
                "value callback"
            )
        return None

    def add_button(
        self, text: str, slot: Callable[[], Any], tooltip: str | None = None
    ) -> QPushButton:
        """Add a button calling ``slot`` to the row beside the status line."""
        button = QPushButton(text)
        button.clicked.connect(lambda *_: slot())
        if tooltip:
            button.setToolTip(tooltip)
        self._buttons.addWidget(button)
        return button

    # -- Values ----------------------------------------------------------------

    def set_values(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Fill the form with ``values``, by parameter name.

        Returns
        -------
        dict
            The values the form has no field for.
        """
        remaining = dict(values)
        for name, field in self.fields.items():
            if name in remaining:
                field.set_value(remaining.pop(name))
        return remaining

    def values(self) -> dict[str, Any] | None:
        """Return the values entered, by name, or None, saying why, if invalid.

        Empty optional fields are left out, so their parameters' defaults are
        used.
        """
        values: dict[str, Any] = {}
        for name, field in self.fields.items():
            try:
                value = field.value()
            except ValueError as error:
                self._set_status(f"'{name}' {error}", error=True)
                return None
            if value is not UNSET:
                values[name] = value
        return values

    def _set_status(self, message: str, *, error: bool = False) -> None:
        self._status_label.setText(message)
        self._status_label.setStyleSheet("color: #DB3526;" if error else "")

    # -- Device availability ---------------------------------------------------

    @Slot()
    def _refresh_devices(self) -> None:
        for field in self.fields.values():
            field.refresh()

    def closeEvent(self, event):
        self._catalog.stop()
        super().closeEvent(event)
