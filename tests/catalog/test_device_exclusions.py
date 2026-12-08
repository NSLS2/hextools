import dataclasses
import json
from pathlib import Path
from typing import Annotated

import bluesky.plan_stubs as bps
import pytest
from ophyd_async.core import Device
from ophyd_async.core._standard_base import _StandardBase

from hextools.catalog import (
    DeviceRegistry,
    Excluding,
    Including,
    Inline,
    PlanCatalog,
    hint_mismatch,
    plan_catalog,
    type_expr,
)


class Stage(Device):
    pass


class Slit(Stage):
    pass


class FineSlit(Slit):
    pass


class Holder(Device):
    def __init__(self, name: str = ""):
        self.slit = Slit()
        super().__init__(name=name)


def align(
    stage: Annotated[Stage, Excluding(Slit)],
    stages: list[Annotated[Stage, Excluding(Slit), Including(FineSlit)]],
    target: Annotated[
        Stage | None, Excluding(Slit), Including("slit2", "holder.slit")
    ] = None,
):
    yield from bps.null()


@pytest.fixture
def namespace():
    return {
        "align": align,
        "stage": Stage(name="stage"),
        "slit1": Slit(name="slit1"),
        "slit2": Slit(name="slit2"),
        "fine": FineSlit(name="fine"),
        "holder": Holder(name="holder"),
    }


def _types(namespace):
    plan = PlanCatalog.from_namespace(namespace)["align"]
    return {p.name: p.type for p in plan.parameters}


def test_excluded_devices_are_offered_only_if_included(namespace):
    registry = DeviceRegistry.from_namespace(namespace, describe=False)
    types = _types(namespace)
    assert registry.find(types["stage"]) == ["stage"]
    # A list's items, and an optional device.
    assert sorted(registry.find(types["stages"]["items"])) == ["fine", "stage"]
    # A nested device can be included by its path, too.
    assert sorted(registry.find(types["target"]["of"])) == [
        "holder.slit",
        "slit2",
        "stage",
    ]

    catalog = PlanCatalog.from_namespace(namespace)
    assert catalog.plans_taking("slit1", registry) == []
    ((_, param),) = catalog.plans_taking("slit2", registry)
    assert param.name == "target"


def test_restricted_device_types_fit_the_schema(namespace):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(
        (
            Path(__file__).parents[2]
            / "docs/_static/schemas/plan_device_catalog.schema.json"
        ).read_text()
    )
    document = plan_catalog(namespace)
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(document))
    assert not errors, [e.message for e in errors[:3]]


@pytest.mark.parametrize(
    ("hint", "reason"),
    [
        (Slit, "Slit is excluded"),
        (Stage, "a Stage may be an excluded Slit"),
        (FineSlit, None),
    ],
)
def test_return_hints_respect_exclusions(hint, reason):
    target = type_expr(Annotated[Stage, Excluding(Slit), Including(FineSlit)])
    mismatch = hint_mismatch(hint, target)
    assert mismatch == reason if reason is None else reason in (mismatch or "")


def bad_plan(gap: Annotated[float, Excluding(Slit)]):
    yield from bps.null()


@pytest.mark.parametrize(
    "hint",
    [
        Annotated[float, Excluding(Slit)],
        Annotated[list[Stage], Excluding(Slit)],
        Annotated[Stage | int, Including("slit2")],
    ],
)
def test_restrictions_apply_only_to_devices_unions_and_optionals(hint):
    with pytest.raises(TypeError, match="only applies to a device"):
        type_expr(hint)


def test_a_union_or_optional_of_devices_can_be_restricted():
    expr = type_expr(Annotated[Stage | Holder | None, Excluding("slit1")])
    assert expr["kind"] == "optional"
    assert expr["of"]["exclude_devices"] == ["slit1"]


def test_a_misannotated_plan_is_left_out_of_the_catalog(namespace, caplog):
    document = plan_catalog({**namespace, "bad_plan": bad_plan})
    assert "bad_plan" not in document["plans"] and "align" in document["plans"]
    assert "bad_plan" in caplog.text


def test_devices_can_be_excluded_by_path(namespace):
    registry = DeviceRegistry.from_namespace(namespace, describe=False)
    expr = type_expr(Annotated[Stage, Excluding("slit1", "holder.slit")])
    assert sorted(registry.find(expr)) == ["fine", "slit2", "stage"]


@pytest.mark.parametrize("bad", [int, _StandardBase])
def test_only_public_device_classes_can_be_excluded(bad):
    with pytest.raises(TypeError, match="Excluding"):
        Excluding(bad)


def test_including_takes_device_names_too():
    assert Including("slit2", FineSlit).items == ("slit2", FineSlit)
    with pytest.raises(TypeError):
        Including(1)  # type: ignore[arg-type]


@dataclasses.dataclass
class _Crop:
    top: int = 0
    left: int = 0


def _crop_plan(crop: Annotated[_Crop, Inline()] = _Crop()):  # noqa: B008
    yield from bps.null()


def test_inline_marks_a_record_to_show_on_one_line():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(
        (
            Path(__file__).parents[2]
            / "docs/_static/schemas/plan_device_catalog.schema.json"
        ).read_text()
    )
    assert type_expr(Annotated[_Crop, Inline()])["inline"] is True
    assert "inline" not in type_expr(_Crop)
    document = plan_catalog({"crop_plan": _crop_plan})
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(document))
    assert not errors, [e.message for e in errors[:3]]
    with pytest.raises(TypeError, match="only for dataclasses"):
        type_expr(Annotated[int, Inline()])
