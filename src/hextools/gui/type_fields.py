"""Qt input fields built from catalog type expressions, nested as the types are.

:func:`build_field` returns a :class:`TypeField` for a type expression (see
``docs/plan_device_schema.md``):

* ``boolean``, ``integer``, ``number`` and ``string`` get a checkbox or a
  validated text field, checked against the type's bounds and lengths;
* ``enum`` and ``literal`` get a dropdown, and ``device`` a dropdown of the
  matching devices in the client's registry;
* a ``sequence`` of integers, numbers or strings gets one comma-separated text
  field; any other ``sequence`` gets growable rows, each a field of the item
  type, optionally with unique values (the default for devices): a dropdown row
  then offers only what the other rows haven't chosen. Multi-line items, such
  as records, are each drawn in a box;
* a ``tuple`` gets a field per item, a ``mapping`` growable key/value rows, and a
  ``record`` a sub-form with a field per record field, marked by a bar along
  its left;
* a ``union`` offers a choice of its options, each with its own field, or if
  every option is a dropdown (e.g. devices of several types), one dropdown of
  all their choices; an ``optional`` type is its inner field, left empty for
  None.

Types no form can build (``any``) get no field.
"""

from __future__ import annotations

import dataclasses
import enum
import html
import inspect
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QDoubleValidator, QIntValidator
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hextools.catalog.generate import hint_mismatch, qualified_name
from hextools.catalog.model import NO_DEFAULT, TypeExpr, type_mismatch
from hextools.gui.run_engine_clients import DeviceName, RecordValue, RunEngineClient


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"


#: What :meth:`TypeField.value` returns for a field left empty that may be.
UNSET: Any = _Unset()

NO_SELECTION = "\u2014"  # em dash placeholder for an unset dropdown

_SCALAR_KINDS: dict[str, type] = {
    "boolean": bool,
    "integer": int,
    "number": float,
    "string": str,
}


def field_tooltip(description: str | None) -> str | None:
    """Rich-text tooltip for a description, wrapping long lines."""
    if not description:
        return None
    return f"<p style='white-space:normal'>{html.escape(description)}</p>"


def field_label(name: str) -> str:
    """``snake_case`` name as a label, e.g. ``"Exposure Time"``."""
    return name.replace("_", " ").title()


class TypeField(QWidget):
    """An input for a value of one type.

    Parameters
    ----------
    expr : TypeExpr
        The type.
    required : bool
        Whether the field must be filled. An empty field that needn't be gives
        :data:`UNSET`, or None if the type is optional.
    """

    #: Emitted whenever the input changes.
    changed = Signal()

    #: Whether the field is laid out on its own, rather than in a form row.
    wide = False

    #: Whether forms leave the field out, e.g. as its value isn't entered.
    hidden = False

    def __init__(self, expr: TypeExpr, required: bool, parent=None):
        super().__init__(parent)
        self.expr = expr
        self.required = required
        #: Whether the type allows None, which an empty field then means.
        self.optional = False

    def value(self) -> Any:
        """Return the value entered, or :data:`UNSET` if empty and allowed.

        Raises
        ------
        ValueError
            With a phrase saying why, e.g. ``"is required"``, if the input is
            invalid, or empty but required.
        """
        raise NotImplementedError

    def set_value(self, value: Any) -> None:
        """Show ``value``; None or :data:`UNSET` empties the field."""
        raise NotImplementedError

    def refresh(self) -> None:
        """Offer the client's devices again, e.g. after its registry changed."""

    def is_blank(self) -> bool:
        """Whether nothing has been entered, so an optional field is left out."""
        return False

    def _empty(self) -> Any:
        if self.required:
            raise ValueError("is required")
        return UNSET

    def _check(self, value: Any) -> Any:
        reason = type_mismatch(self.expr, _plain(value))
        if reason is not None:
            raise ValueError(reason.replace(repr(value), "", 1).strip() or reason)
        return value


def _plain(value: Any) -> Any:
    """Return ``value`` with each :class:`RecordValue` as the mapping of its fields."""
    if isinstance(value, RecordValue):
        return {k: _plain(v) for k, v in value.fields.items()}
    if isinstance(value, list | tuple):
        return type(value)(_plain(v) for v in value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def build_field(
    expr: TypeExpr,
    re_client: RunEngineClient,
    *,
    required: bool = True,
    default: Any = NO_DEFAULT,
) -> TypeField | None:
    """Return a field for values of type ``expr``, or None if none can be built.

    Parameters
    ----------
    expr : TypeExpr
        The type.
    re_client : RunEngineClient
        Whose device registry offers and validates devices.
    required : bool, optional
        Whether the field must be filled. Default: True.
    default : Any, optional
        Catalog value to start with, e.g. a parameter's default.
    """
    if expr.get("kind") == "optional":
        field = build_field(expr["of"], re_client, required=False, default=default)
        if field is not None:
            field.optional = True
        return field
    field = _build(expr, re_client, required)
    if field is not None and default is not NO_DEFAULT and default is not None:
        field.set_value(form_value(default))
    return field


def form_value(value: Any) -> Any:
    """Convert a catalog value (e.g. a default) to the form a field holds.

    ``{"$device": path}`` becomes a :class:`DeviceName`, and a ``$record`` the
    mapping of its fields.
    """
    if isinstance(value, Mapping):
        if "$device" in value:
            return DeviceName(value["$device"])
        return {k: form_value(v) for k, v in value.items() if k != "$record"}
    if isinstance(value, list):
        return [form_value(v) for v in value]
    return value


def _build(
    expr: TypeExpr, re_client: RunEngineClient, required: bool
) -> TypeField | None:
    kind = expr.get("kind")
    if kind in _SCALAR_KINDS:
        return ScalarField(expr, required)
    if kind in ("enum", "literal"):
        return ChoiceField(expr, required)
    if kind == "device":
        return DeviceField(expr, re_client, required)
    if kind == "sequence":
        if build_field(expr["items"], re_client) is None:
            return None
        items = expr["items"]
        if items.get("kind") in _TEXT_LIST_KINDS:
            return ScalarListField(expr, required)
        inner = items["of"] if items.get("kind") == "optional" else items
        # Choosing the same device twice is never meant.
        unique = inner.get("kind") == "device"
        return ListField(expr, re_client, required, unique=unique)
    if kind == "tuple":
        fields = [
            build_field(item, re_client, required=required) for item in expr["items"]
        ]
        if any(f is None for f in fields):
            return None
        return TupleField(expr, fields, required)  # type: ignore[arg-type]
    if kind == "mapping":
        if build_field(expr["values"], re_client) is None:
            return None
        return MappingField(expr, re_client, required)
    if kind == "record":
        return RecordField.build(expr, re_client, required)
    if kind == "union":
        return UnionField.build(expr, re_client, required)
    return None


def _child_field(expr: TypeExpr, re_client: RunEngineClient) -> TypeField:
    """Build an optional field for a row of a container already checked buildable."""
    field = build_field(expr, re_client, required=False)
    if field is None:
        raise TypeError(f"no field can be built for {expr!r}")
    return field


def _nested_value(field: TypeField) -> Any:
    """Return a child's value in a container: None for an empty optional field."""
    value = field.value()
    return None if value is UNSET and field.optional else value


# -- Scalars ---------------------------------------------------------------------


class ScalarField(TypeField):
    """A checkbox for a boolean, else a validated text field."""

    def __init__(self, expr: TypeExpr, required: bool, parent=None):
        super().__init__(expr, required, parent)
        self.kind = _SCALAR_KINDS[expr["kind"]]
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if self.kind is bool:
            box = QCheckBox()
            box.toggled.connect(lambda *_: self.changed.emit())
            self.editor: QCheckBox | QLineEdit = box
        else:
            edit = QLineEdit()
            if self.kind is int:
                edit.setValidator(QIntValidator(edit))
            elif self.kind is float:
                validator = QDoubleValidator(edit)
                validator.setNotation(QDoubleValidator.Notation.StandardNotation)
                edit.setValidator(validator)
            edit.setPlaceholderText("required" if required else "optional")
            edit.textChanged.connect(lambda *_: self.changed.emit())
            self.editor = edit
        layout.addWidget(self.editor)

    def value(self) -> Any:
        if isinstance(self.editor, QCheckBox):
            return self.editor.isChecked()
        text = self.editor.text().strip()
        if not text:
            return self._empty()
        try:
            value = self.kind(text)
        except ValueError:
            raise ValueError(f"is not a valid {self.kind.__name__}") from None
        return self._check(value)

    def is_blank(self) -> bool:
        return isinstance(self.editor, QLineEdit) and not self.editor.text().strip()

    def set_value(self, value: Any) -> None:
        if isinstance(self.editor, QCheckBox):
            self.editor.setChecked(bool(value) if value is not UNSET else False)
        else:
            empty = value is None or value is UNSET
            self.editor.setText("" if empty else str(value))


_TEXT_LIST_KINDS = ("integer", "number", "string")


class ScalarListField(TypeField):
    """One text field of comma-separated values, for a list of numbers or strings.

    Parameters
    ----------
    expr : TypeExpr
        The ``sequence`` type, of ``integer``, ``number`` or ``string`` items.
    required : bool
        Whether at least one item must be given.
    unique : bool, optional
        Whether items must differ.
    """

    def __init__(
        self, expr: TypeExpr, required: bool, unique: bool = False, parent=None
    ):
        super().__init__(expr, required, parent)
        self.kind = _SCALAR_KINDS[expr["items"]["kind"]]
        self.unique = unique
        self.editor = QLineEdit()
        self.editor.setPlaceholderText("required" if required else "optional")
        self.editor.textChanged.connect(lambda *_: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.editor)

    def value(self) -> Any:
        text = self.editor.text().strip()
        if not text:
            return self._empty()
        values: list[Any] = []
        for i, part in enumerate(text.split(","), start=1):
            part = part.strip()
            if not part:
                raise ValueError(f"item {i} is empty")
            try:
                value = self.kind(part)
            except ValueError:
                raise ValueError(
                    f"item {i} {part!r} is not a valid {self.kind.__name__}"
                ) from None
            if self.unique and value in values:
                raise ValueError(f"has {value!r} more than once")
            values.append(value)
        return self._check(values)

    def is_blank(self) -> bool:
        return not self.editor.text().strip()

    def set_value(self, value: Any) -> None:
        if value is None or value is UNSET:
            self.editor.setText("")
        else:
            self.editor.setText(", ".join(str(v) for v in value))


# -- Dropdowns -----------------------------------------------------------------------


class ComboField(TypeField):
    """A dropdown of fixed choices, some of which can be hidden.

    A unique :class:`ListField` hides from each row the values other rows chose.
    """

    def __init__(self, expr: TypeExpr, required: bool, parent=None):
        super().__init__(expr, required, parent)
        self.combo = QComboBox()
        self.combo.currentIndexChanged.connect(lambda *_: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.combo)
        self._choices: list[tuple[str, Any]] = []
        self._excluded: list[Any] = []
        #: Whether to offer a blank "—" entry for no value.
        self.blank = True

    @property
    def choices(self) -> list[Any]:
        """Every value that can be chosen, hidden or not."""
        return [value for _, value in self._choices]

    def set_choices(self, choices: Sequence[tuple[str, Any]]) -> None:
        """Offer ``(text, value)`` choices, keeping the current one if still there."""
        self._choices = list(choices)
        self._fill()

    def exclude(self, values: Sequence[Any]) -> None:
        """Hide the choices with ``values``, other than the current one."""
        self._excluded = list(values)
        self._fill()

    def _current(self) -> Any:
        index = self.combo.currentIndex()
        return self.combo.itemData(index) if index >= 0 else UNSET

    def _fill(self) -> None:
        current = self._current()
        self.combo.blockSignals(True)
        self.combo.clear()
        if self.blank:
            self.combo.addItem(NO_SELECTION, UNSET)
        for text, value in self._choices:
            if value == current or value not in self._excluded:
                self.combo.addItem(text, value)
        self.combo.setCurrentIndex(max(self._index_of(current), 0))
        self.combo.blockSignals(False)

    def _index_of(self, value: Any) -> int:
        start = 1 if self.blank else 0
        if value is UNSET:
            return 0 if self.blank else -1
        for i in range(start, self.combo.count()):
            if self.combo.itemData(i) == value:
                return i
        return -1

    def is_blank(self) -> bool:
        return self._current() is UNSET

    def value(self) -> Any:
        value = self._current()
        return self._empty() if value is UNSET else value

    def set_value(self, value: Any) -> None:
        if isinstance(value, enum.Enum):
            value = value.value
        if value is None or value is UNSET:
            index = 0 if self.blank else -1
        else:
            index = self._index_of(DeviceName(value) if self._is_device else value)
        if index >= 0:
            self.combo.setCurrentIndex(index)

    _is_device = False


class ChoiceField(ComboField):
    """A dropdown of an enum's choices or a literal's values.

    A required one has no blank entry, so it starts on the first choice.
    """

    def __init__(self, expr: TypeExpr, required: bool, parent=None):
        super().__init__(expr, required, parent)
        self.blank = not required
        if expr["kind"] == "enum":
            choices = [
                (str(c.get("label", c["value"])), c["value"]) for c in expr["choices"]
            ]
        else:
            choices = [(str(value), value) for value in expr["values"]]
        self.set_choices(choices)


class MergedChoiceField(ComboField):
    """One dropdown of every choice of a union's options, all of them dropdowns.

    E.g. a union of device types offers the devices of each, and a union of
    an enum and a literal the values of both. A choice is checked by the
    option that offers it. Devices start blank, as a :class:`DeviceField` does.
    """

    def __init__(
        self,
        expr: TypeExpr,
        options: Sequence[ComboField],
        required: bool,
        parent=None,
    ):
        super().__init__(expr, required, parent)
        self.options = list(options)
        for option in self.options:
            option.setParent(self)  # Kept to offer and check choices; not shown.
            option.hide()
        self.blank = not required or any(isinstance(o, DeviceField) for o in options)
        self.refresh()

    def refresh(self) -> None:
        choices: list[tuple[str, Any]] = []
        for option in self.options:
            option.refresh()
            for text, value in option._choices:  # noqa: SLF001
                if all(value != v for _, v in choices):
                    choices.append((text, value))
        self.set_choices(choices)

    def value(self) -> Any:
        value = self._current()
        if value is UNSET:
            return self._empty()
        reasons = []
        for option in self.options:
            if value not in option.choices:
                continue
            option.set_value(value)
            try:
                return option.value()
            except ValueError as error:
                reasons.append(str(error))
        raise ValueError(reasons[0] if reasons else f"can't be {value!r}")

    def set_value(self, value: Any) -> None:
        if isinstance(value, enum.Enum):
            value = value.value
        index = self._index_of(UNSET if value is None else value)
        if index >= 0:
            self.combo.setCurrentIndex(index)


def device_options(re_client: RunEngineClient, expr: TypeExpr | None) -> list[str]:
    """Sorted paths of the devices of type ``expr``; None means any device."""
    registry = re_client.device_registry
    if expr is None:
        return sorted(path for path, _ in registry.walk(signals=False))
    return sorted(registry.find(expr))


def check_device(re_client: RunEngineClient, name: str, expr: TypeExpr | None) -> str:
    """Return ``name`` if it is a device of type ``expr`` (any device if None).

    Raises
    ------
    ValueError
        If it isn't.
    """
    registry = re_client.device_registry
    try:
        node = registry.node(name)
    except KeyError:
        node = None
    valid = node is not None and (
        not node.signal if expr is None else registry.satisfies(name, expr)
    )
    if not valid:
        raise ValueError(f"has no device {name!r} of the right type")
    return name


class DeviceField(ComboField):
    """A dropdown of the registry's devices of a type (any device if None)."""

    _is_device = True

    def __init__(
        self,
        expr: TypeExpr | None,
        re_client: RunEngineClient,
        required: bool,
        parent=None,
    ):
        super().__init__(expr or {"kind": "device"}, required, parent)
        self._device_type = expr
        self._re_client = re_client
        self.refresh()

    def refresh(self) -> None:
        options = device_options(self._re_client, self._device_type)
        self.set_choices([(name, DeviceName(name)) for name in options])

    def value(self) -> Any:
        name = self._current()
        if name is UNSET:
            if self.required:
                raise ValueError("needs a device")
            return UNSET
        return DeviceName(check_device(self._re_client, name, self._device_type))


# -- Lists, tuples and mappings ------------------------------------------------------


def _container() -> QWidget:
    """Return a plain widget to lay fields out in, in its box's colour.

    The theme paints plain widgets the window colour; it leaves these
    transparent, by name.
    """
    widget = QWidget()
    widget.setObjectName("TypeFieldContainer")
    return widget


class _Rows(QWidget):
    """Growable rows, each holding a widget, with ``+`` and ``-`` buttons.

    The first row can't be removed, later rows show ``-``, and the last row shows
    ``+`` to append a row, unless adding is turned off. ``changed`` is emitted
    when a row is added or removed.
    """

    changed = Signal()

    def __init__(self, make_row: Callable[[], QWidget], parent=None):
        super().__init__(parent)
        # Weakly, as make_row is usually a method of the field owning these rows.
        make_row_ref = weakref.WeakMethod(make_row)
        self._make_row = lambda: make_row_ref()()  # type: ignore[misc]
        self._can_add = True
        self.rows: list[QWidget] = []
        self._containers: list[tuple[QWidget, QToolButton, QToolButton]] = []
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self.add_row()

    def add_row(self) -> QWidget:
        row = self._make_row()
        container = _container()
        hbox = QHBoxLayout(container)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(4)
        hbox.addWidget(_boxed(row) if getattr(row, "wide", False) else row, 1)
        plus, minus = QToolButton(), QToolButton()
        for button, text in ((plus, "+"), (minus, "\u2212")):
            button.setText(text)
            button.setFixedWidth(24)
            # Hidden buttons keep their space, so every row is as wide.
            policy = button.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            button.setSizePolicy(policy)
            hbox.addWidget(button, 0, Qt.AlignmentFlag.AlignTop)
        plus.clicked.connect(lambda *_: self.add_row())
        minus.clicked.connect(lambda *_, r=row: self.remove_row(r))
        self.rows.append(row)
        self._containers.append((container, plus, minus))
        self._layout.addWidget(container)
        self._update_buttons()
        self.changed.emit()
        return row

    def remove_row(self, row: QWidget) -> None:
        index = self.rows.index(row)
        if index == 0:
            return
        container, _, _ = self._containers.pop(index)
        self.rows.pop(index)
        container.setParent(None)
        container.deleteLater()
        self._update_buttons()
        self.changed.emit()

    def set_count(self, count: int) -> None:
        """Keep exactly ``count`` rows (at least one), adding or removing at the end."""
        while len(self.rows) > max(count, 1):
            self.remove_row(self.rows[-1])
        while len(self.rows) < count:
            self.add_row()

    def set_can_add(self, can_add: bool) -> None:
        """Show or hide the ``+`` button."""
        self._can_add = can_add
        self._update_buttons()

    def _update_buttons(self) -> None:
        last = len(self._containers) - 1
        for i, (_, plus, minus) in enumerate(self._containers):
            plus.setVisible(i == last and self._can_add)
            minus.setVisible(i > 0)


class ListField(TypeField):
    """Growable rows of fields of the item type, for a sequence.

    Parameters
    ----------
    expr : TypeExpr
        The ``sequence`` type.
    re_client : RunEngineClient
        Offers and validates devices.
    required : bool
        Whether at least one item must be given.
    unique : bool, optional
        Whether items must differ. Dropdown rows then offer only what the
        other rows haven't chosen. Rows start blank either way, so nothing is
        chosen for the user.
    """

    wide = True

    def __init__(
        self,
        expr: TypeExpr,
        re_client: RunEngineClient,
        required: bool,
        unique: bool = False,
        parent=None,
    ):
        super().__init__(expr, required, parent)
        self._re_client = re_client
        self.unique = unique
        self._updating = False
        self.rows = _Rows(self._new_item)
        self.rows.changed.connect(self._on_items_changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.rows)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._on_items_changed()

    @property
    def items(self) -> list[TypeField]:
        """The field of each row, in order."""
        return self.rows.rows  # type: ignore[return-value]

    def _new_item(self) -> TypeField:
        field = _child_field(self.expr["items"], self._re_client)
        if isinstance(field, ComboField) and self.unique:
            field.exclude(self._chosen())
        field.changed.connect(self._on_items_changed)
        return field

    @property
    def rows_started(self) -> bool:
        return hasattr(self, "rows") and bool(self.rows.rows)

    def _chosen(self, skip: TypeField | None = None) -> list[Any]:
        chosen = []
        for item in self.items if self.rows_started else []:
            if item is skip or not isinstance(item, ComboField):
                continue
            value = item._current()  # noqa: SLF001
            if value is not UNSET:
                chosen.append(value)
        return chosen

    def _on_items_changed(self) -> None:
        if self._updating or not hasattr(self, "rows"):
            return
        self._updating = True
        try:
            if self.unique:
                combos = [i for i in self.items if isinstance(i, ComboField)]
                for item in combos:
                    item.exclude(self._chosen(skip=item))
                if combos:
                    self.rows.set_can_add(len(self._chosen()) < len(combos[0].choices))
        finally:
            self._updating = False
        self.changed.emit()

    def refresh(self) -> None:
        for item in self.items:
            item.refresh()
        self._on_items_changed()

    def is_blank(self) -> bool:
        return all(item.is_blank() for item in self.items)

    def value(self) -> Any:
        values: list[Any] = []
        for i, item in enumerate(self.items, start=1):
            try:
                value = _nested_value(item)
            except ValueError as error:
                raise ValueError(f"item {i} {error}") from None
            if value is UNSET:
                continue
            if self.unique and value in values:
                raise ValueError(f"has {value!r} more than once")
            values.append(value)
        if not values:
            return self._empty()
        return self._check(values)

    def set_value(self, value: Any) -> None:
        values = [] if value is None or value is UNSET else list(value)
        self._updating = True
        try:
            self.rows.set_count(len(values))
            for item in self.items:
                if isinstance(item, ComboField):
                    item.exclude([])  # Free every choice while filling.
            for item, item_value in zip(self.items, values, strict=False):
                item.set_value(item_value)
            if not values:
                self.items[0].set_value(UNSET)
        finally:
            self._updating = False
        self._on_items_changed()


class TupleField(TypeField):
    """A field per item, side by side, for a fixed-length tuple."""

    def __init__(
        self, expr: TypeExpr, fields: Sequence[TypeField], required: bool, parent=None
    ):
        super().__init__(expr, required, parent)
        self.items = list(fields)
        self.wide = any(f.wide for f in self.items)
        # Multi-line items, e.g. records, are boxed one above another.
        layout = QVBoxLayout(self) if self.wide else QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6 if self.wide else 4)
        for field in self.items:
            field.changed.connect(self.changed)
            layout.addWidget(_boxed(field) if self.wide else field)

    def refresh(self) -> None:
        for item in self.items:
            item.refresh()

    def is_blank(self) -> bool:
        return all(item.is_blank() for item in self.items)

    def value(self) -> Any:
        values = []
        for i, item in enumerate(self.items, start=1):
            try:
                values.append(_nested_value(item))
            except ValueError as error:
                raise ValueError(f"item {i} {error}") from None
        if all(v is UNSET for v in values):
            return self._empty()
        if any(v is UNSET for v in values):
            raise ValueError("needs every item")
        return self._check(tuple(values))

    def set_value(self, value: Any) -> None:
        values = [] if value is None or value is UNSET else list(value)
        for i, item in enumerate(self.items):
            item.set_value(values[i] if i < len(values) else UNSET)


class MappingField(TypeField):
    """Growable key/value rows, for a mapping with string keys."""

    wide = True

    def __init__(
        self, expr: TypeExpr, re_client: RunEngineClient, required: bool, parent=None
    ):
        super().__init__(expr, required, parent)
        self._re_client = re_client
        self.rows = _Rows(self._new_entry)
        self.rows.changed.connect(self.changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.rows)

    def _new_entry(self) -> QWidget:
        entry = _container()
        hbox = QHBoxLayout(entry)
        hbox.setContentsMargins(0, 0, 0, 0)
        key = QLineEdit()
        key.setPlaceholderText("key")
        key.textChanged.connect(lambda *_: self.changed.emit())
        value = _child_field(self.expr["values"], self._re_client)
        value.changed.connect(self.changed)
        hbox.addWidget(key, 0, Qt.AlignmentFlag.AlignTop)
        hbox.addWidget(value, 1)
        entry.key, entry.field = key, value  # type: ignore[attr-defined]
        entry.wide = value.wide  # type: ignore[attr-defined]
        return entry

    def refresh(self) -> None:
        for entry in self.rows.rows:
            entry.field.refresh()  # type: ignore[attr-defined]

    def is_blank(self) -> bool:
        return all(
            not entry.key.text().strip() and entry.field.is_blank()  # type: ignore[attr-defined]
            for entry in self.rows.rows
        )

    def value(self) -> Any:
        values: dict[str, Any] = {}
        for entry in self.rows.rows:
            key = entry.key.text().strip()  # type: ignore[attr-defined]
            try:
                value = _nested_value(entry.field)  # type: ignore[attr-defined]
            except ValueError as error:
                raise ValueError(f"entry {key!r} {error}") from None
            if not key:
                if value is UNSET:
                    continue
                raise ValueError("has a value with no key")
            if key in values:
                raise ValueError(f"has the key {key!r} twice")
            values[key] = value
        if not values:
            return self._empty()
        return self._check(values)

    def set_value(self, value: Any) -> None:
        items = [] if value is None or value is UNSET else list(value.items())
        self.rows.set_count(len(items))
        for entry, (key, item) in zip(self.rows.rows, items, strict=False):
            entry.key.setText(key)  # type: ignore[attr-defined]
            entry.field.set_value(item)  # type: ignore[attr-defined]
        if not items:
            first = self.rows.rows[0]
            first.key.setText("")  # type: ignore[attr-defined]
            first.field.set_value(UNSET)  # type: ignore[attr-defined]


# -- Records and unions ------------------------------------------------------------


class RecordField(TypeField):
    """A sub-form with a field per record field, giving a :class:`RecordValue`."""

    wide = True

    def __init__(
        self,
        expr: TypeExpr,
        fields: Mapping[str, TypeField],
        required: bool,
        parent=None,
    ):
        super().__init__(expr, required, parent)
        self.fields = dict(fields)
        self._defaults = {
            f["name"]: form_value(f["default"])
            for f in expr.get("fields", [])
            if f.get("default", NO_DEFAULT) is not NO_DEFAULT
        }
        for field in self.fields.values():
            field.changed.connect(self.changed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        # A bar along the left marks which fields are the record's.
        self.bar = QFrame()
        self.bar.setObjectName("TypeFieldBar")
        self.bar.setFrameShape(QFrame.Shape.VLine)
        self.bar.setFixedWidth(2)
        layout.addWidget(self.bar)
        self._layout = layout
        self._form = field_form(self.fields, _descriptions(expr), nested=True)
        layout.addWidget(self._form, 1)

    def set_inline(self) -> None:
        """Lay the fields out on one line, each after its label, not as a form.

        For a record of a few short fields, e.g. a crop's four edges; a record
        type with ``inline`` (from ``Annotated[..., Inline()]``) is built so.
        Call it before the field is put in a form, as it then takes one row.
        """
        descriptions = _descriptions(self.expr)
        row = _container()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(6)
        for name, field in self.fields.items():
            if field.hidden:
                continue
            label = QLabel(f"{field_label(name)}:")
            tooltip = field_tooltip(descriptions.get(name))
            if tooltip:
                label.setToolTip(tooltip)
                field.setToolTip(tooltip)
            line.addWidget(label)
            line.addWidget(field, 1)  # Moves it out of the form.
        self._layout.replaceWidget(self._form, row)
        # Only its labels are left; owned by Python, it's deleted when dropped.
        self._form.hide()
        self._form.setParent(None)  # type: ignore[call-overload]
        self._form = row
        self.bar.hide()
        self.wide = False

    @classmethod
    def build(
        cls, expr: TypeExpr, re_client: RunEngineClient, required: bool
    ) -> RecordField | None:
        fields: dict[str, TypeField] = {}
        for f in expr.get("fields", []):
            field_required = f.get("required", True)
            field = build_field(
                f["type"],
                re_client,
                required=field_required,
                default=f.get("default", NO_DEFAULT),
            )
            if field is None:
                if field_required:
                    return None
                continue  # Left to the record's default.
            fields[f["name"]] = field
        record = cls(expr, fields, required)
        if expr.get("inline"):
            record.set_inline()
        return record

    def refresh(self) -> None:
        for field in self.fields.values():
            field.refresh()

    def is_blank(self) -> bool:
        """Whether every required field is blank (every field, if none is)."""
        required = [f for f in self.fields.values() if f.required]
        return all(f.is_blank() for f in required or self.fields.values())

    def value(self) -> Any:
        if not self.required and self.is_blank():
            return UNSET
        values: dict[str, Any] = {}
        for name, field in self.fields.items():
            try:
                value = _nested_value(field)
            except ValueError as error:
                raise ValueError(f"field {name!r} {error}") from None
            if value is not UNSET:
                values[name] = value
        return RecordValue(self.expr["name"], values)

    def set_value(self, value: Any) -> None:
        """Show ``value``'s fields; a field it lacks, or all if empty, its default."""
        if isinstance(value, RecordValue):
            value = value.fields
        for name, field in self.fields.items():
            default = self._defaults.get(name, UNSET)
            if value is None or value is UNSET:
                field.set_value(default)
            elif isinstance(value, Mapping):
                field.set_value(value.get(name, default))
            else:
                field.set_value(getattr(value, name, default))


def _descriptions(expr: TypeExpr) -> dict[str, str]:
    return {
        f["name"]: f["description"]
        for f in expr.get("fields", [])
        if f.get("description")
    }


class UnionField(TypeField):
    """A choice of a union's options, each with its own field."""

    def __init__(
        self,
        expr: TypeExpr,
        options: Sequence[tuple[str, TypeExpr, TypeField]],
        required: bool,
        parent=None,
    ):
        super().__init__(expr, required, parent)
        self.options = list(options)
        self.wide = any(field.wide for _, _, field in self.options)
        self.choice = QComboBox()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.choice, 0, Qt.AlignmentFlag.AlignTop)
        # Only the chosen option's field is shown, so the row sizes to it alone.
        for label, _, field in self.options:
            self.choice.addItem(label)
            layout.addWidget(field, 1, Qt.AlignmentFlag.AlignTop)
            field.changed.connect(self.changed)
        self.choice.currentIndexChanged.connect(self._show_option)
        self._show_option(0)

    def _show_option(self, index: int) -> None:
        for i, (_, _, field) in enumerate(self.options):
            field.setVisible(i == index)
        self.changed.emit()

    @classmethod
    def build(
        cls, expr: TypeExpr, re_client: RunEngineClient, required: bool
    ) -> TypeField | None:
        options = []
        for option in expr.get("options", []):
            field = build_field(option, re_client, required=required)
            if field is not None:
                options.append((_option_label(option), option, field))
        if not options:
            return None
        if len(options) == 1:
            return options[0][2]
        fields = [field for _, _, field in options]
        if all(isinstance(f, ComboField) for f in fields):
            # e.g. devices of either of two types: one dropdown of them all.
            return MergedChoiceField(expr, fields, required)  # type: ignore[arg-type]
        return cls(expr, options, required)

    @property
    def current(self) -> TypeField:
        """The field of the chosen option."""
        return self.options[self.choice.currentIndex()][2]

    def refresh(self) -> None:
        for _, _, field in self.options:
            field.refresh()

    def is_blank(self) -> bool:
        return self.current.is_blank()

    def value(self) -> Any:
        return self.current.value()

    def set_value(self, value: Any) -> None:
        if value is None or value is UNSET:
            self.current.set_value(UNSET)
            return
        for i, (_, option, field) in enumerate(self.options):
            if _fits(option, value):
                self.choice.setCurrentIndex(i)
                field.set_value(value)
                return


def _fits(expr: TypeExpr, value: Any) -> bool:
    """Whether ``value``, as a form would hold it, is of type ``expr``."""
    kind = expr.get("kind")
    if kind == "optional":
        return value is None or _fits(expr["of"], value)
    if kind == "device":
        return isinstance(value, str)
    if kind == "sequence":
        return isinstance(value, list | tuple) and all(
            _fits(expr["items"], v) for v in value
        )
    if kind == "record":
        if isinstance(value, RecordValue):
            return value.name == expr.get("name")
        if not isinstance(value, Mapping):
            return False
        fields = expr.get("fields", [])
        names = {f["name"] for f in fields}
        required = {f["name"] for f in fields if f.get("required", True)}
        return set(value) - {"$record"} <= names and required <= set(value)
    return type_mismatch(expr, value) is None


_KIND_LABELS = {
    "boolean": "True/False",
    "integer": "Integer",
    "number": "Number",
    "string": "Text",
    "device": "Device",
    "mapping": "Mapping",
    "tuple": "Tuple",
    "literal": "Value",
}


def _option_label(expr: TypeExpr) -> str:
    """Return a short name for a union option, e.g. ``"List of devices"``."""
    kind = expr.get("kind")
    if kind == "optional":
        return _option_label(expr["of"])
    if kind in ("enum", "record"):
        return str(expr.get("name", kind)).rpartition(".")[2]
    if kind == "sequence":
        item = _option_label(expr["items"]).lower()
        return f"List of {item}" if item.endswith("s") else f"List of {item}s"
    return _KIND_LABELS.get(str(kind), str(kind).title())


# -- Values from callbacks -------------------------------------------------------------


class CallbackField(TypeField):
    """A parameter whose value comes from a callback, called when it is read.

    It has no input, so forms leave it out. The value is converted as
    :func:`form_value_of` does, and checked against the type.

    Parameters
    ----------
    expr : TypeExpr
        The parameter's type.
    callback : Callable[[], Any]
        Returns the value; called with no arguments.
    re_client : RunEngineClient
        Whose device registry names and validates devices.
    """

    hidden = True

    def __init__(
        self,
        expr: TypeExpr,
        callback: Callable[[], Any],
        re_client: RunEngineClient,
        parent=None,
    ):
        super().__init__(expr, required=True, parent=parent)
        self.callback = callback
        self._re_client = re_client

    def value(self) -> Any:
        try:
            value = form_value_of(self.callback(), self._re_client)
        except Exception as error:
            raise ValueError(f"could not be found: {error}") from error
        reason = value_mismatch(self.expr, value, self._re_client)
        if reason is not None:
            raise ValueError(f"was given a bad value: {reason}")
        return value

    def set_value(self, value: Any) -> None:
        """Ignore ``value``: the callback provides it."""


def check_value_callbacks(
    types: Mapping[str, TypeExpr],
    callbacks: Mapping[str, Callable[[], Any]],
    owner: str,
) -> None:
    """Check each callback is for one of ``types``, and its return hint fits it.

    For the ``value_callbacks`` of a form whose fields have ``types``, by name;
    ``owner`` names the form's subject in errors, e.g. ``"Plan 'count'"``.

    Raises
    ------
    ValueError
        If a callback is for no field.
    TypeError
        If a callback isn't callable, or its return type hint doesn't fit its
        field's type.
    """
    for name, callback in callbacks.items():
        expr = types.get(name)
        if expr is None:
            raise ValueError(f"{owner} has no parameter {name!r} to set")
        if not callable(callback):
            raise TypeError(f"The value callback for {name!r} is not callable")
        hint = _return_hint(callback, name)
        if hint is inspect.Signature.empty:
            continue
        reason = hint_mismatch(hint, expr)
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


def form_value_of(value: Any, re_client: RunEngineClient) -> Any:
    """Return a Python value as a field would give it, for a plan call.

    Devices become :class:`DeviceName`, by their name in the client's registry,
    dataclass instances :class:`RecordValue`, and numpy scalars Python ones;
    containers are converted item by item.

    Raises
    ------
    ValueError
        If ``value`` is a device the registry doesn't have.
    """
    if isinstance(value, DeviceName | RecordValue | enum.Enum):
        return value
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        return value.item()  # numpy scalar
    if isinstance(value, list | tuple):
        return type(value)(form_value_of(v, re_client) for v in value)
    if isinstance(value, Mapping):
        return {k: form_value_of(v, re_client) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        cls = type(value)
        fields = {
            f.name: form_value_of(getattr(value, f.name), re_client)
            for f in dataclasses.fields(value)
            if f.init
        }
        # Named as the catalog names record types, so they match.
        name = qualified_name(cls) or f"{cls.__module__}.{cls.__qualname__}"
        return RecordValue(name, fields)
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        try:
            return DeviceName(re_client.device_registry.canonical(name))
        except KeyError:
            raise ValueError(f"{name!r} is not in the device registry") from None
    return value


def value_mismatch(
    expr: TypeExpr, value: Any, re_client: RunEngineClient
) -> str | None:
    """Return why a field-form ``value`` doesn't fit ``expr``, or None if it does.

    Unlike :func:`~hextools.catalog.model.type_mismatch`, devices are checked
    too: each must be a :class:`DeviceName` of a registry device of its type.
    """
    reason = type_mismatch(expr, _plain(value))
    return reason if reason is not None else _devices_mismatch(expr, value, re_client)


def _devices_mismatch(
    expr: TypeExpr, value: Any, re_client: RunEngineClient
) -> str | None:
    kind = expr.get("kind")
    if kind == "device":
        if not isinstance(value, DeviceName):
            return f"{value!r} is not a device"
        try:
            check_device(re_client, value, expr)
        except ValueError as error:
            return str(error).replace("has no", "there is no", 1)
        return None
    if kind == "optional":
        return (
            None if value is None else _devices_mismatch(expr["of"], value, re_client)
        )
    if kind == "union":
        if any(
            value_mismatch(option, value, re_client) is None
            for option in expr.get("options", [])
        ):
            return None
        return f"{value!r} fits none of its types"
    if kind == "sequence":
        items = [(expr["items"], v) for v in value]
    elif kind == "tuple":
        items = list(zip(expr["items"], value, strict=False))
    elif kind == "mapping":
        items = [(expr["values"], v) for v in value.values()]
    elif kind == "record":
        fields = value.fields if isinstance(value, RecordValue) else value
        types = {f["name"]: f["type"] for f in expr.get("fields", [])}
        items = [(types[k], v) for k, v in fields.items() if k in types]
    else:
        return None
    for item_expr, item in items:
        if (reason := _devices_mismatch(item_expr, item, re_client)) is not None:
            return reason
    return None


# -- Forms -----------------------------------------------------------------------------


def _boxed(field: QWidget) -> QFrame:
    """Draw a multi-line item, e.g. a list's record, in a box of its own."""
    box = QFrame()
    box.setObjectName("TypeFieldItem")
    box.setFrameShape(QFrame.Shape.StyledPanel)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(6, 6, 6, 6)
    layout.addWidget(field)
    if isinstance(field, RecordField):
        field.bar.hide()  # The box already marks the record's fields.
    return box


def field_form(
    fields: Mapping[str, TypeField],
    descriptions: Mapping[str, str] | None = None,
    nested: bool = False,
) -> QWidget:
    """Lay out named fields in order, one labelled row each, except hidden ones.

    Labels of fields taller than a line, such as lists, sit at their first line.
    A line between fields makes clear where each starts and ends; in a
    ``nested`` form, e.g. a record's, it runs from the record's bar. A nested
    form has no margins of its own.
    """
    descriptions = descriptions or {}
    widget = _container()
    form = QFormLayout(widget)
    if nested:
        form.setContentsMargins(0, 0, 0, 0)
    else:
        form.setContentsMargins(8, 6, 8, 6)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(6)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    shown = 0
    for name, field in fields.items():
        if field.hidden:
            field.setParent(widget)  # Owned by the form, but never shown.
            field.hide()
            continue
        shown += 1
        if shown > 1:
            line = QFrame()
            line.setObjectName("TypeFieldSeparator")
            line.setFrameShape(QFrame.Shape.HLine)
            line.setFrameShadow(QFrame.Shadow.Sunken)
            form.addRow(line)
        label = QLabel(f"{field_label(name)}:")
        if field.wide:
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            # Line the label up with the text of the field's first row.
            label.setContentsMargins(0, 4, 0, 0)
        tooltip = field_tooltip(descriptions.get(name))
        if tooltip:
            label.setToolTip(tooltip)
            field.setToolTip(tooltip)
        form.addRow(label, field)
    return widget
