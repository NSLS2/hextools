"""Example plans with nested parameter types, for checking generated GUI forms.

Each plan only logs the arguments it was given, so they are safe to run
anywhere. The profile loads them in CI/mock mode only.
"""

import dataclasses
import enum
import logging
from typing import Annotated, Literal

import bluesky.plan_stubs as bps
from annotated_types import Ge, Gt
from bluesky.protocols import Movable, Readable

from hextools.catalog.generate import Units

__all__ = [
    "Axis",
    "Exposure",
    "ExampleMode",
    "Region",
    "ScanSpec",
    "example_deeply_nested",
    "example_list_of_records",
    "example_records",
    "example_simple_lists",
    "example_unions",
]

logger = logging.getLogger(__name__)


class ExampleMode(enum.Enum):
    """How an example scan moves."""

    STEP = "Step"
    FLY = "Fly"


@dataclasses.dataclass(frozen=True)
class Region:
    """A range of positions.

    Parameters
    ----------
    start : float
        First position.
    stop : float
        Last position.
    num : int
        Number of points.
    """

    start: Annotated[float, Units("mm")]
    stop: Annotated[float, Units("mm")]
    num: Annotated[int, Ge(2)] = 10


@dataclasses.dataclass(frozen=True)
class Exposure:
    """How to expose a detector.

    Parameters
    ----------
    time : float
        Exposure time.
    frames : int
        Frames to sum or average per point.
    combine : {"Average", "Sum"}
        How frames are combined.
    """

    time: Annotated[float, Gt(0), Units("s")]
    frames: Annotated[int, Ge(1)] = 1
    combine: Literal["Average", "Sum"] = "Average"


@dataclasses.dataclass(frozen=True)
class Axis:
    """A motor and the region it scans.

    Parameters
    ----------
    motor : Movable
        The motor to scan.
    region : Region
        Where it scans.
    snake : bool
        Whether alternate passes run backwards.
    """

    motor: Movable
    region: Region
    snake: bool = False


@dataclasses.dataclass(frozen=True)
class ScanSpec:
    """A complete grid scan.

    Parameters
    ----------
    detectors : list[Readable]
        Detectors to read at each point.
    axes : list[Axis]
        Axes of the grid, outermost first.
    exposure : Exposure
        How to expose the detectors.
    mode : ExampleMode
        How the scan moves.
    tags : dict[str, str]
        Free-form labels for the scan.
    """

    detectors: list[Readable]
    axes: list[Axis]
    exposure: Exposure
    mode: ExampleMode = ExampleMode.STEP
    tags: dict[str, str] = dataclasses.field(default_factory=dict)


def _log(name: str, **kwargs):
    logger.info("%s(%s)", name, ", ".join(f"{k}={v!r}" for k, v in kwargs.items()))
    yield from bps.null()


def example_simple_lists(
    positions: list[float],
    counts: list[int] | None = None,
    labels: list[str] | None = None,
    shape: tuple[int, int] = (2, 3),
):
    """Take lists of numbers and strings, each one comma-separated field.

    Parameters
    ----------
    positions : list[float]
        Positions to visit.
    counts : list[int], optional
        Counts per position.
    labels : list[str], optional
        A label per position.
    shape : tuple[int, int]
        Grid shape, rows by columns.
    """
    yield from _log(
        "example_simple_lists",
        positions=positions,
        counts=counts,
        labels=labels,
        shape=shape,
    )


def example_records(
    detectors: list[Readable],
    exposure: Exposure,
    region: Region | None = None,
    mode: ExampleMode = ExampleMode.STEP,
):
    """Take records, an optional record, a device list and an enum.

    Parameters
    ----------
    detectors : list[Readable]
        Detectors to read; each can be chosen once.
    exposure : Exposure
        How to expose the detectors.
    region : Region, optional
        Where to scan, if anywhere.
    mode : ExampleMode
        How the scan moves.
    """
    yield from _log(
        "example_records",
        detectors=detectors,
        exposure=exposure,
        region=region,
        mode=mode,
    )


def example_list_of_records(
    motor: Movable,
    regions: list[Region],
    exposures: dict[str, Exposure] | None = None,
):
    """Take a list of records and a mapping of records.

    Parameters
    ----------
    motor : Movable
        Motor to scan over each region.
    regions : list[Region]
        Regions to scan, in order.
    exposures : dict[str, Exposure], optional
        Exposure per named region.
    """
    yield from _log(
        "example_list_of_records", motor=motor, regions=regions, exposures=exposures
    )


def example_unions(
    target: Movable | list[Movable],
    value: float | list[float],
    setting: Literal["Low", "High"] | int = "Low",
    note: str | None = None,
):
    """Take unions, offering a choice of how to give each value.

    Parameters
    ----------
    target : Movable or list[Movable]
        One motor, or several.
    value : float or list[float]
        One position for every motor, or one each.
    setting : {"Low", "High"} or int
        A named setting or a raw level.
    note : str, optional
        Anything worth noting.
    """
    yield from _log(
        "example_unions", target=target, value=value, setting=setting, note=note
    )


def example_deeply_nested(spec: ScanSpec, repeats: Annotated[int, Ge(1)] = 1):
    """Take a record holding lists of records holding records.

    Parameters
    ----------
    spec : ScanSpec
        The scan: detectors, axes (each a motor and region), exposure and tags.
    repeats : int
        Times to run the scan.
    """
    yield from _log("example_deeply_nested", spec=spec, repeats=repeats)
