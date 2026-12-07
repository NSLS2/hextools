import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy.QtWidgets")

from bluesky.plans import count  # noqa: E402
from ophyd_async.core import init_devices  # noqa: E402
from ophyd_async.sim import PatternGenerator, SimPointDetector  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.run_engine_clients import (  # noqa: E402
    DeviceName,
    InProcessRunEngineClient,
    RecordValue,
    serialize,
)
from hextools.gui.type_fields import (  # noqa: E402
    UNSET,
    ChoiceField,
    DeviceField,
    ListField,
    MergedChoiceField,
    RecordField,
    ScalarField,
    ScalarListField,
    UnionField,
    build_field,
)

_INT = {"kind": "integer"}
_POINT = {
    "kind": "record",
    "name": "tests.Point",
    "fields": [
        {"name": "x", "type": {"kind": "number"}, "required": True},
        {"name": "label", "type": {"kind": "string"}, "required": False},
    ],
}


@pytest.fixture
def client(RE):
    if QApplication.instance() is None:
        QApplication([])
    with init_devices():
        det1 = SimPointDetector(PatternGenerator())
        det2 = SimPointDetector(PatternGenerator())
    return InProcessRunEngineClient(
        {"RE": RE, "det1": det1, "det2": det2, "count": count}
    )


def _detectors_type(client):
    (param,) = [
        p for p in client.plan_catalog["count"].parameters if p.name == "detectors"
    ]
    return param.type


def test_list_of_numbers_or_strings_is_one_comma_separated_field(client):
    field = build_field({"kind": "sequence", "items": _INT}, client)
    assert isinstance(field, ScalarListField)
    field.set_value([1, 2, 1])
    assert field.editor.text() == "1, 2, 1"
    assert field.value() == [1, 2, 1]

    field.editor.setText("1, x")
    with pytest.raises(ValueError, match="item 2 'x' is not a valid int"):
        field.value()
    field.unique = True
    field.editor.setText("3,3")
    with pytest.raises(ValueError, match="has 3 more than once"):
        field.value()


def test_list_of_other_types_grows_rows_of_the_item_field(client):
    expr = {"kind": "sequence", "items": {"kind": "boolean"}}
    field = build_field(expr, client)
    assert isinstance(field, ListField) and not field.unique
    field.set_value([True, False])
    assert all(isinstance(item, ScalarField) for item in field.items)
    assert field.value() == [True, False]


def test_unique_list_offers_each_row_only_unchosen_values(client):
    field = build_field(_detectors_type(client), client)
    assert isinstance(field, ListField) and field.unique
    first = field.items[0]
    assert isinstance(first, DeviceField)
    # Nothing is chosen for the user, even in a required list.
    assert first.is_blank()
    first.set_value("det1")
    second = field.rows.add_row()
    assert isinstance(second, DeviceField)
    assert second.is_blank()
    # A row offers only what the others haven't chosen.
    assert second.combo.findData(DeviceName("det1")) == -1
    second.set_value("det2")
    assert first.combo.findData(DeviceName("det2")) == -1
    assert field.value() == [DeviceName("det1"), DeviceName("det2")]


def test_unique_list_hides_plus_once_every_choice_is_taken(client):
    expr = {"kind": "sequence", "items": {"kind": "literal", "values": ["a", "b"]}}
    field = ListField(expr, client, required=True, unique=True)
    field.set_value(["a", "b"])
    _, plus, _ = field.rows._containers[-1]
    assert plus.isHidden()


def test_unique_list_rejects_repeated_values(client):
    expr = {"kind": "sequence", "items": {"kind": "boolean"}}
    field = ListField(expr, client, required=True, unique=True)
    field.set_value([True, True])
    with pytest.raises(ValueError, match="has True more than once"):
        field.value()


def test_required_list_left_empty_is_required(client):
    field = build_field({"kind": "sequence", "items": _POINT}, client)
    with pytest.raises(ValueError, match="is required"):
        field.value()
    optional = build_field(
        {"kind": "optional", "of": {"kind": "sequence", "items": _POINT}}, client
    )
    assert optional.value() is UNSET


def test_record_builds_a_field_per_record_field(client):
    field = build_field(_POINT, client, default={"$record": "tests.Point", "x": 1.5})
    assert isinstance(field, RecordField)
    assert set(field.fields) == {"x", "label"}
    assert field.value() == RecordValue("tests.Point", {"x": 1.5})

    field.fields["x"].set_value(None)
    field.fields["label"].set_value("a")
    with pytest.raises(ValueError, match="field 'x' is required"):
        field.value()


def test_optional_record_with_its_required_fields_blank_is_left_out(client):
    field = build_field({"kind": "optional", "of": _POINT}, client)
    assert field.value() is UNSET
    field.fields["x"].set_value(2.0)
    assert field.value() == RecordValue("tests.Point", {"x": 2.0})


def test_list_of_records(client):
    field = build_field({"kind": "sequence", "items": _POINT}, client)
    field.set_value([{"x": 1.0}, RecordValue("tests.Point", {"x": 2.0, "label": "b"})])
    assert all(isinstance(item, RecordField) for item in field.items)
    assert field.value() == [
        RecordValue("tests.Point", {"x": 1.0}),
        RecordValue("tests.Point", {"x": 2.0, "label": "b"}),
    ]


def test_union_switches_to_the_option_a_value_fits(client):
    device = _detectors_type(client)["items"]
    expr = {"kind": "union", "options": [device, {"kind": "sequence", "items": device}]}
    field = build_field(expr, client)
    assert isinstance(field, UnionField)
    field.set_value(["det1", "det2"])
    assert isinstance(field.current, ListField)
    assert field.value() == [DeviceName("det1"), DeviceName("det2")]
    field.set_value("det2")
    assert isinstance(field.current, DeviceField)
    assert field.value() == DeviceName("det2")


def test_required_choice_has_no_blank_entry(client):
    expr = {"kind": "literal", "values": ["a", "b"]}
    required = build_field(expr, client)
    assert isinstance(required, ChoiceField)
    assert required.value() == "a"
    optional = build_field(expr, client, required=False)
    assert optional.value() is UNSET


def test_tuple_of_records_and_partial_records_keep_defaults(client):
    point = {
        **_POINT,
        "fields": [
            *_POINT["fields"][:1],
            {**_POINT["fields"][1], "default": "origin"},
        ],
    }
    field = build_field({"kind": "tuple", "items": [point, point]}, client)
    assert field.wide
    field.set_value([{"x": 1.0}, {"x": 2.0, "label": "b"}])
    assert field.value() == (
        RecordValue("tests.Point", {"x": 1.0, "label": "origin"}),
        RecordValue("tests.Point", {"x": 2.0, "label": "b"}),
    )


def test_tuple_and_mapping_fields(client):
    pair = build_field({"kind": "tuple", "items": [_INT, {"kind": "string"}]}, client)
    pair.set_value((1, "a"))
    assert pair.value() == (1, "a")

    mapping = build_field({"kind": "mapping", "values": _INT}, client)
    mapping.set_value({"a": 1, "b": 2})
    assert mapping.value() == {"a": 1, "b": 2}


def test_serialize_records_by_their_imported_class_name():
    record = RecordValue("pkg.mod.Point", {"x": 1.0, "tags": {"a": None}})
    assert serialize(record) == "Point(x=1.0, tags={'a': None})"


def test_a_union_of_dropdowns_is_one_dropdown_of_all_choices(client):
    readable = {"kind": "device", "protocols": ["Readable"]}
    expr = {
        "kind": "union",
        "options": [readable, {"kind": "literal", "values": ["auto"]}],
    }
    field = build_field(expr, client)
    assert isinstance(field, MergedChoiceField)
    texts = [field.combo.itemText(i) for i in range(field.combo.count())]
    assert texts[0] == "\u2014" and {"det1", "det2", "auto"} <= set(texts)
    assert field.is_blank()  # devices are never chosen for the user
    field.set_value("auto")
    assert field.value() == "auto"
    field.set_value("det2")
    assert field.value() == DeviceName("det2")
    field.set_value(None)
    with pytest.raises(ValueError, match="is required"):
        field.value()
