"""HEX's configuration of the generic data-acquisition GUI.

Everything HEX-specific the GUI shows lives here, outside :mod:`hextools.gui`: the
technique tabs and their cameras and plans, the slits and filters controls, the
shutters, the Beamline Status window, the NSLS-II proposal client, and the
profiles and state files. :data:`HEX_SPEC` hands it to the generic window
(:mod:`hextools.gui.window`); ``python -m hextools.gui`` launches it.
"""

from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Any

import numpy as np
from bluesky.protocols import Reading
from qtpy.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from hextools.catalog.model import DeviceRegistry, PlanCatalog, TypeExpr
from hextools.gui.misc import QtTabbedDetectorsWidget
from hextools.gui.movable_group import QtMovableGroup
from hextools.gui.plan_widget import QtPlanWidget
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.signal_status_group import QtDeviceStatus, QtStatusGroup
from hextools.gui.slits_control import QtSlitsSelector
from hextools.gui.spec import GuiSpec, Technique
from hextools.gui.window import plan_tabs as _plan_tabs
from hextools.specs import ALL_SPECS
from hextools.utils import is_running_in_ci
from hextools.utils.proposals import (
    MockProposalClient,
    NSLS2ProposalClient,
    ProposalClient,
)

# Qualified names of the device classes, as in the device registry.
_STORAGE_RING = "hextools.devices.machine.NSLS2StorageRing"
_DCLM = "hextools.devices.dclm.DCLM"
_FILTER = "hextools.devices.filters.Filter"
_SHUTTER = "hextools.devices.shutter.Shutter"
_FRONT_END_SLIT = "hextools.devices.slits.FrontEndSlit"
_SLITS = "hextools.devices.slits.Slits"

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


class QtTomographyView(QWidget):
    """Tomography controls arranged around the live detector viewers.

    Detector viewers fill the majority of the tab and the tomography plan
    selector sits in a side column. The shared RE controls and progress bars
    live outside the tab in :class:`~hextools.gui.window.QtTabbedTechniqueSelector`.
    """

    def __init__(self, re_client: RunEngineClient, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._re_client = re_client

        vbox = QVBoxLayout()

        top = QHBoxLayout()
        # Detector viewers take the majority of the screen.
        detectors = QtTabbedDetectorsWidget(re_client)
        for i in range(1, 5):
            detectors.add_detector(
                f"kinetix{i}",
                "XF:27ID1-BI{Kinetix-Det:" + str(i) + "}",
                show_profile_lines=True,
                preserve_aspect_ratio=True,
            )
        detectors.add_combined("Dual Cam", ["kinetix1", "kinetix3"])
        detectors.add_detector(
            "phantom",
            "XF:27ID1-ES{Phantom-Det:1}",
            show_profile_lines=True,
            preserve_aspect_ratio=True,
        )
        top.addWidget(detectors, stretch=3)

        # Side column: a tabbed selector offering the tomography plans.
        plan_tabs = _plan_tabs(
            re_client,
            {
                "Dark/Flat": "tomo_dark_flat",
                "Flyscan": "tomo_flyscan",
                "Flyscan Loop": "tomo_flyscan_loop",
                "1D Step": "tomo_1d_step_scan",
                "2D Step": "tomo_2d_step_scan",
                "Radiography": "take_radiograph",
                "Alignment": "tomo_alignment_scan",
            },
        )

        side = QVBoxLayout()
        side.addWidget(plan_tabs, stretch=1)
        top.addLayout(side, stretch=1)

        vbox.addLayout(top, stretch=1)

        self.setLayout(vbox)


#: Strips and energy bins of a GeRM frame; ``mca`` holds it flattened.
GERM_IMAGE_SHAPE = (192, 4096)
#: The registry path of the signal the mock GeRM publishes its frames to.
GERM_MCA = "germ.driver.mca"


def germ_viewer_options(mock: bool) -> dict[str, Any]:
    """Options for the live GeRM viewer.

    A mock viewer is in callback mode, so it never subscribes to the real GeRM
    PV; the mock's frames reach it through ``show_frame``.
    """
    options: dict[str, Any] = {
        "raw_waveform": True,
        "image_shape": GERM_IMAGE_SHAPE,
        "colormap": "JET",
        "roi_suffix_pattern": "1:ROI{}:",
        "auto_scale_method": "minmax",
        "log_scale": True,
        "use_ca": True,
        "show_profile_lines": True,
    }
    if mock:
        options["push_frame"] = lambda push: None
    return options


class QtEDXDView(QWidget):
    """Energy-dispersive X-ray diffraction view: the live GeRM viewer and EDXD plans."""

    def __init__(self, re_client: RunEngineClient, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._re_client = re_client

        top = QHBoxLayout()
        detectors = QtTabbedDetectorsWidget(re_client)
        mock = re_client.mock
        detectors.add_detector(
            "germ", "XF:27ID1-ES{GeRM-Det:1}MCA", **germ_viewer_options(mock=mock)
        )
        top.addWidget(detectors, stretch=3)

        plan_tabs = _plan_tabs(
            re_client,
            {
                "2Theta Tilt": "edxd_2theta_tilt",
                "Calibration": "edxd_calib_scan",
                "Scan": "edxd_scan",
                "Grid Scan": "edxd_grid_scan",
                "Custom Pos List Grid": "edxd_custom_pos_list_grid",
                "Count": "edxd_count",
                "Configure Test Pulses": "configure_test_pulses",
            },
        )
        side = QVBoxLayout()
        side.addWidget(plan_tabs, stretch=1)
        top.addLayout(side, stretch=1)

        vbox = QVBoxLayout()
        vbox.addLayout(top, stretch=1)
        self.setLayout(vbox)

        self._germ_token: Hashable | None = None
        if mock:
            self._show_mock_germ(detectors)

    def _show_mock_germ(self, detectors: QtTabbedDetectorsWidget) -> None:
        """Show each frame the mock GeRM puts in its ``mca`` signal."""

        def show(reading: Reading) -> None:
            frame = np.asarray(reading["value"])
            if frame.size == np.prod(GERM_IMAGE_SHAPE):
                detectors.show_frame("germ", frame.reshape(GERM_IMAGE_SHAPE))

        try:
            self._germ_token = self._re_client.subscribe_reading(GERM_MCA, show)
        except KeyError:
            pass  # no GeRM in this session

    def closeEvent(self, event):  # noqa: N802 (Qt's name)
        if self._germ_token is not None:
            self._re_client.unsubscribe_reading(self._germ_token)
            self._germ_token = None
        super().closeEvent(event)


class QtXRDView(QWidget):
    """X-ray diffraction view: the live Perkin Elmer viewer and XRD plans."""

    def __init__(self, re_client: RunEngineClient, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._re_client = re_client

        top = QHBoxLayout()
        detectors = QtTabbedDetectorsWidget(re_client)
        detectors.add_detector(
            "perkin_elmer", "XF:27ID1-ES{PE-Det:1}", preserve_aspect_ratio=True
        )
        top.addWidget(detectors, stretch=3)

        plan_tabs = _plan_tabs(
            re_client,
            {
                "Dark Reference": "dark_reference",
                "Calibration": "xrd_calibration",
                "Scan": "xrd_scan",
                "2D Scan": "xrd_scan_2d",
                "Radiography": "take_radiograph",
            },
        )
        side = QVBoxLayout()
        side.addWidget(plan_tabs, stretch=1)
        top.addLayout(side, stretch=1)

        vbox = QVBoxLayout()
        vbox.addLayout(top, stretch=1)
        self.setLayout(vbox)


class QtBeamlineView(QWidget):
    """Beamline controls arranged around the visible-light camera viewers.

    Mirrors :class:`QtTomographyView`: the visible-light camera viewers fill the
    majority of the tab and a side column offers the motor and energy plans. The
    shared RE controls and progress bars live outside the tab in
    :class:`QtTabbedTechniqueSelector`.
    """

    def __init__(self, re_client: RunEngineClient, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._re_client = re_client

        vbox = QVBoxLayout()

        top = QHBoxLayout()
        # Visible-light camera viewers take the majority of the screen.
        cameras = QtTabbedDetectorsWidget(re_client)
        for name, prefix in (
            ("fs_window_cam", "XF:27IDA-BI{FS:1-Cam:1}"),
            ("diamond_window_cam", "XF:27IDA-BI{FAM:1-Cam:1}"),
            ("sample_cam", "XF:27ID1-ES{Sample-Cam:1}"),
            ("f_hutch_cam", "XF:27ID1-ES{GigE-Cam:5}"),
        ):
            cameras.add_detector(name, prefix, preserve_aspect_ratio=True)
        top.addWidget(cameras, stretch=3)

        # Side column: a tabbed selector offering the beamline plans.
        plan_tabs = QTabWidget()
        plan_tabs.addTab(QtPlanWidget(re_client, "move_motor"), "Motors")
        plan_tabs.addTab(self._slits_tab(re_client), "Slits")
        plan_tabs.addTab(
            QtPlanWidget(re_client, "set_fe_aperture"), "Frontend Aperture"
        )
        plan_tabs.addTab(self._filters_tab(re_client), "Filters")
        for label, plan in {
            "Change Beam Mode": "change_beam_mode",
            "Change Energy": "change_energy",
            "Reset Scan ID": "reset_scan_id",
            "Settings Snapshot": "store_device_settings_snapshot",
            "Store Settings": "store_device_settings",
            "Apply Settings": "apply_device_settings",
        }.items():
            plan_tabs.addTab(QtPlanWidget(re_client, plan), label)

        side = QVBoxLayout()
        side.addWidget(plan_tabs, stretch=1)
        top.addLayout(side, stretch=1)

        vbox.addLayout(top, stretch=1)

        self.setLayout(vbox)

    @staticmethod
    def _slits_tab(re_client: RunEngineClient) -> QWidget:
        """Live controls for each set of slits."""
        return QtSlitsSelector(
            dict(slits_entries(re_client.device_registry)),
            re_client,
            slits_class=_SLITS,
        )

    @staticmethod
    def _filters_tab(re_client: RunEngineClient) -> QWidget:
        """Live controls for the filters."""
        rows, value_types = filter_rows(
            re_client.device_registry, re_client.plan_catalog
        )
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        if rows:
            box = QGroupBox("Filters")
            box_layout = QVBoxLayout(box)
            # Batch by default: each move trips the front-end shutter interlock.
            box_layout.addWidget(
                QtMovableGroup(
                    rows,
                    re_client,
                    value_types=value_types,
                    move_plan="move_filters",
                    tweak_plan=None,
                    batch=True,
                )
            )
            vbox.addWidget(box)
        else:
            vbox.addWidget(QLabel("No filters found"))
        vbox.addStretch(1)
        return tab


def default_proposal_client(re_client: RunEngineClient) -> ProposalClient:
    """Made-up proposals if the client's devices are mocked, else HEX's from NSLS-II."""
    return MockProposalClient() if re_client.mock else NSLS2ProposalClient("HEX")


#: HEX's GUI: technique tabs, shutters, status window, proposals and profiles.
HEX_SPEC = GuiSpec(
    name="HEX",
    techniques=(
        Technique("Beamline", QtBeamlineView),
        Technique("Tomography", QtTomographyView),
        Technique("EDXD", QtEDXDView),
        Technique("XRD", QtXRDView),
    ),
    shutter_controls=shutter_controls,
    status_sections=status_sections,
    proposal_client=default_proposal_client,
    run_specs=tuple(ALL_SPECS),
    logger_name="hextools",
    profile_dir=Path(__file__).resolve().parent / "profiles",
    default_profile="collection",
    environment={"BEAMLINE_ACRONYM": "HEX"},
    mock_environment={"HEXTOOLS_RUNNING_IN_CI": "YES"},
    is_mock=is_running_in_ci,
    state_dir="hextools",
    plan_history_env="HEXTOOLS_PLAN_HISTORY_FILE",
    plan_queue_env="HEXTOOLS_PLAN_QUEUE_FILE",
    about_packages=(
        "hextools",
        "bluesky",
        "ophyd-async",
        "tiled",
        "bluesky-tiled-plugins",
    ),
)
