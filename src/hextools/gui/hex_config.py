"""HEX-specific policy adapters for generic GUI extension points."""

from collections.abc import Callable
from typing import Any

from hextools.catalog.model import DeviceRegistry, PlanCatalog, TypeExpr
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.signal_status_group import QtDeviceStatus, QtStatusGroup

# Qualified names of the device classes, as in the device registry: by defining
# module, as only private modules are named by the package re-exporting them.
_STORAGE_RING = "nslsii.ophyd_async.devices.machine.NSLS2StorageRing"
_DCLM = "hextools.devices.dclm.DCLM"
_FILTER = "hextools.devices.filters.Filter"
_SHUTTER = "nslsii.ophyd_async.devices.shutter.Shutter"
_FRONT_END_SLIT = "hextools.devices.slits.FrontEndSlit"
_SLITS = "nslsii.ophyd_async.devices.slits.Slits"

# Upstream to downstream, with their section titles.
_TOWER_TITLES: dict[str, str] = {
    "hextools.devices.motors.OpticsTable": "Optics Table",
    "hextools.devices.motors.SampleTower": "Sample Tower",
    "hextools.devices.motors.SampleSmall": "Sample Small",
    "hextools.devices.motors.CollimatorTable": "Collimator Table",
    "hextools.devices.motors.EDXDTable": "EDXD Table",
}

# Filters offered in the filter controls, by device name.
CONTROLLED_FILTERS = ("filter1_upstream", "filter1_downstream", "filter2")
# The plan whose ``<filter name>_setting`` parameters list each filter's materials.
_SET_FILTERS = "set_filters"


def _find(registry: DeviceRegistry, class_name: str) -> list[str]:
    """Sorted names of the top-level devices of qualified class ``class_name``."""
    return sorted(key for key, node in registry.items() if class_name in node.classes)


def _slits_title(name: str) -> str:
    """``a_slits`` -> ``A Slits``, ``edxd_slits`` -> ``EDXD Slits``."""
    first, *rest = name.split("_")
    return " ".join([first.upper(), *(word.title() for word in rest)])


def slits_entries(registry: DeviceRegistry) -> list[tuple[str, str]]:
    """``(device name, display title)`` for each set of slits in ``registry``."""
    return [(name, _slits_title(name)) for name in _find(registry, _SLITS)]


def _filter_label(name: str) -> str:
    """``filter1_upstream`` -> ``1 Upstream``, ``filter2`` -> ``2``."""
    return name.removeprefix("filter").replace("_", " ").strip().title() or name


def _filters(registry: DeviceRegistry) -> list[str]:
    """Name of each filter, upstream before downstream."""
    return sorted(
        _find(registry, _FILTER),
        key=lambda name: name.replace("upstream", "0").replace("downstream", "1"),
    )


def filter_rows(
    registry: DeviceRegistry, catalog: PlanCatalog
) -> tuple[dict[str, str], dict[str, TypeExpr]]:
    """Row label to path, and path to position type, for each controlled filter.

    Only :data:`CONTROLLED_FILTERS` are included, and only if ``set_filters`` in
    ``catalog`` has a setting parameter for them, whose type gives the materials.
    """
    rows: dict[str, str] = {}
    value_types: dict[str, TypeExpr] = {}
    set_filters = catalog.get(_SET_FILTERS)
    if set_filters is None:
        return rows, value_types
    for path in _filters(registry):
        name = registry[path].name or path
        if name not in CONTROLLED_FILTERS:
            continue
        try:
            setting = set_filters.parameter(f"{name}_setting").type
        except KeyError:
            continue
        rows[f"Filter {_filter_label(path)}"] = path
        value_types[path] = (
            setting["of"] if setting.get("kind") == "optional" else setting
        )
    return rows, value_types


def status_sections(re_client: RunEngineClient) -> list[QtStatusGroup]:
    """Status sections for the HEX storage ring, apertures, optics, and towers.

    Devices are found by class in the client's device registry and read through
    the client; any that are missing are skipped.
    """
    registry = re_client.device_registry
    sections: list[QtStatusGroup] = []
    for name in _find(registry, _STORAGE_RING):
        sections.append(
            QtStatusGroup(
                "Storage Ring",
                {"Current": f"{name}.beam_current", "Mode": f"{name}.operating_mode"},
                re_client,
            )
        )
    fe_slits = _find(registry, _FRONT_END_SLIT)
    for name in fe_slits:
        title = f"Front-End Slit ({name})" if len(fe_slits) > 1 else "Front-End Slit"
        sections.append(
            QtStatusGroup(title, {"Aperture": f"{name}.aperture"}, re_client)
        )
    filters = _filters(registry)
    if filters:
        sections.append(
            QtStatusGroup(
                "Filters",
                {_filter_label(name): f"{name}.description" for name in filters},
                re_client,
            )
        )
    for name in _find(registry, _DCLM):
        sections.append(
            QtStatusGroup(
                "Monochromator",
                {"Beam Mode": f"{name}.beam_mode", "Energy": f"{name}.energy"},
                re_client,
            )
        )
    for name in _find(registry, _SLITS):
        sections.append(
            QtStatusGroup(
                _slits_title(name),
                {
                    "H Gap": f"{name}.horizontal_gap",
                    "H Center": f"{name}.horizontal_center",
                    "V Gap": f"{name}.vertical_gap",
                    "V Center": f"{name}.vertical_center",
                },
                re_client,
            )
        )
    for tower_class, title in _TOWER_TITLES.items():
        towers = _find(registry, tower_class)
        for name in towers:
            display_name = f"{title} ({name})" if len(towers) > 1 else title
            sections.append(QtDeviceStatus(name, re_client, display_name=display_name))
    return sections


def shutter_controls(
    registry: DeviceRegistry,
) -> tuple[list[str], Callable[[str, bool], tuple[str, dict[str, Any]]]]:
    """Select HEX shutters and supply the manual, zero-settling plan policy."""

    def shutter_plan(name: str, open_shutter: bool) -> tuple[str, dict[str, Any]]:
        plan = "ensure_shutter_open" if open_shutter else "ensure_shutter_closed"
        return plan, {"allow_actuation": True, "sleep_time": 0.0}

    return _find(registry, _SHUTTER), shutter_plan


# Cameras the tomography setup views, by registry name, with their PV prefixes.
_TOMO_SETUP_CAMERAS = {
    "kinetix1": "XF:27ID1-BI{Kinetix-Det:1}",
    "kinetix3": "XF:27ID1-BI{Kinetix-Det:3}",
}
_TOMO_ALIGNMENT_PLAN = "tomo_alignment_scan"


def tomo_setup_view(
    re_client: RunEngineClient, tiled_client: Any = None, *, show_shutters: bool = False
):
    """Build the tomography setup view for HEX's sample tower and Kinetix cameras.

    0/180 degree images and the sphere alignment scan are both taken with
    ``tomo_alignment_scan``; the scan browser offers to find the rotation
    axis roll and tilt from an alignment run, in the background, and plots
    the result in its own window. Shutters are only shown with
    ``show_shutters``, as the main window already has them.
    """
    from functools import partial

    from hextools.gui.alignment_plot import QtAlignmentPlot
    from hextools.gui.scan_browser import ScanAction
    from hextools.gui.tomo_setup_view import QtTomoSetupView
    from hextools.plans.tomography import alignment
    from hextools.specs import TOMO_ALIGNMENT_SCAN_V1

    check_alignment = ScanAction(
        TOMO_ALIGNMENT_SCAN_V1,
        "Check Alignment",
        partial(
            alignment.check_alignment_from_run,
            tiled_client=tiled_client,
            show_plots=False,
        ),
        logger=alignment.__name__,
        title="Checking Alignment",
        # ``view`` is looked up when a check ends, so the plot is parented to it.
        on_exit=lambda result: QtAlignmentPlot(result, view).show(),
    )

    shutters, shutter_plan = shutter_controls(re_client.device_registry)
    view = QtTomoSetupView(
        re_client,
        "sample_tower.ry2",
        _TOMO_SETUP_CAMERAS,
        # A Kinetix's PVA plugin image, which a mock Kinetix's viewers show.
        camera_image_signal="pva.image",
        shutters=shutters if show_shutters else (),
        shutter_plan=shutter_plan,
        axis_centering_motors={"Sample X1": "sample_tower.x1"},
        sample_centering_motors={
            "Sample X2": "sample_tower.x2",
            "Sample Z2": "sample_tower.z2",
            "Sample Y": "sample_tower.y",
        },
        alignment_motors={
            "Kinetix 1 Camera Rotation": "double_obj_camera.rotation",
            "Kinetix 3 Camera Rotation": "wide_fov_camera.rotation",
            "Sample Tower Pitch": "sample_tower.pitch",
        },
        axis_centering_plan=_TOMO_ALIGNMENT_PLAN,
        axis_centering_values={
            "num_projections": 2,
            "init_angle": 0.0,
            "stop_angle": 180.0,
        },
        alignment_plan=_TOMO_ALIGNMENT_PLAN,
        alignment_values={
            "num_projections": 37,
            "init_angle": 0.0,
            "stop_angle": 360.0,
        },
        tiled_client=tiled_client,
        run_specs=[TOMO_ALIGNMENT_SCAN_V1],
        run_actions=[check_alignment],
    )
    return view
