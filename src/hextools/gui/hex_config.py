"""HEX-specific policy adapters for generic GUI extension points."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

from annotated_types import Ge, Gt

from hextools.catalog.generate import Inline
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
_TOMO_AXIS_IMAGES_PLAN = "tomo_0_180_images"
# Each camera's rotation motor, which corrects the axis roll, and the sign of
# the sample tower pitch correction of the axis tilt it sees.
_TOMO_ALIGNMENT_CORRECTIONS = {
    "kinetix1": ("double_obj_camera.rotation", 1),
    "kinetix3": ("wide_fov_camera.rotation", -1),
}
_TOMO_ALIGNMENT_PITCH = "sample_tower.pitch"
# Each camera's pixel sizes at the sample, in um: with each objective, or zoom.
_TOMO_PIXEL_SIZES = {"kinetix1": (0.65, 1.3), "kinetix3": (6.5, 13.0)}
# Motors, and signs, that dragging a camera's image sideways moves at each
# rotation angle, and up or down at any.
_TOMO_SAMPLE_DRAG_MOTORS = {
    0.0: ("sample_tower.x2", -1),
    180.0: ("sample_tower.x2", 1),
    90.0: ("sample_tower.z2", -1),
    270.0: ("sample_tower.z2", 1),
}
_TOMO_SAMPLE_DRAG_VERTICAL = ("sample_tower.y", -1)
# Seconds to wait for a finished scan's run to be readable from Tiled.
_TILED_RUN_TIMEOUT = 30.0


@dataclass(frozen=True)
class TomoAlignmentCrop:
    """Pixels cropped from each edge of the projections before fitting.

    Attributes
    ----------
    top : int
        Pixels cropped from the top.
    bottom : int
        Pixels cropped from the bottom.
    left : int
        Pixels cropped from the left.
    right : int
        Pixels cropped from the right.
    """

    top: Annotated[int, Ge(0)] = 500
    bottom: Annotated[int, Ge(0)] = 500
    left: Annotated[int, Ge(0)] = 0
    right: Annotated[int, Ge(0)] = 0


DEFAULT_TOMO_ALIGNMENT_CROP = TomoAlignmentCrop()


def _when_in_tiled(read: Callable[[], Any]) -> Any:
    """Return ``read()``, retrying while Tiled doesn't have the run yet."""
    import time

    deadline = time.monotonic() + _TILED_RUN_TIMEOUT
    while True:
        try:
            return read()
        except KeyError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def take_axis_images(
    re_client: RunEngineClient,
    tiled_client: Any,
    *,
    camera: str,
    exposure_time: Annotated[float, Gt(0)],
):
    """Take images at 0 and 180 degrees, to center the rotation axis.

    Runs ``tomo_0_180_images`` (in the GUI thread, as the in-process RunEngine
    needs), and reads the images back from ``tiled_client``. Called in a
    worker thread, with the clients bound; the rest are the form's fields.

    Parameters
    ----------
    re_client : RunEngineClient
        Runs the scan.
    tiled_client : tiled container
        Where the scan's run is read back from.
    camera : str
        Registry name of the camera to take the images with.
    exposure_time : float
        Exposure time of each image, in seconds.

    Returns
    -------
    AxisImages
        The images at 0 and 180 degrees.
    """
    from hextools.gui.jobs import run_in_gui_thread
    from hextools.gui.run_engine_clients import DeviceName
    from hextools.gui.tomo_centering import AxisImages
    from hextools.plans.tomography import alignment

    uids = run_in_gui_thread(
        re_client.execute_plan,
        _TOMO_AXIS_IMAGES_PLAN,
        DeviceName(camera),
        exposure_time=exposure_time,
    )
    if not uids:
        raise RuntimeError("The scan wrote no run.")
    _, image0, image180 = _when_in_tiled(
        lambda: alignment.fetch_0_180_images(uids[-1], tiled_client)
    )
    return AxisImages(camera, image0, image180)


def align_tomo_axis(
    re_client: RunEngineClient,
    tiled_client: Any,
    *,
    camera: str,
    exposure_time: Annotated[float, Gt(0)],
    auto_adjust: bool = False,
    num_projections: Annotated[int, Ge(37)] = 37,
    crop: Annotated[TomoAlignmentCrop, Inline()] = DEFAULT_TOMO_ALIGNMENT_CROP,
    threshold_ratio: Annotated[float, Gt(0)] = 1.0,
    on_result: Callable[[Any, str], Any] | None = None,
):
    """Align HEX's rotation axis, from a tomography setup view's Align button.

    Runs ``tomo_alignment_scan`` with ``camera`` (in the GUI thread, as the
    in-process RunEngine needs), and finds the roll and tilt from the run in
    ``tiled_client``; with ``auto_adjust``, corrects them with the camera's
    rotation and the sample tower pitch, and scans again to check. Called in a
    worker thread, with the clients and ``on_result`` bound; the rest are the
    Align form's fields. See
    :func:`~hextools.plans.tomography.alignment.align_rotation_axis`.

    Parameters
    ----------
    re_client : RunEngineClient
        Runs the scans and moves the motors.
    tiled_client : tiled container
        Where the scans' runs are read back from.
    camera : str
        Registry name of the camera to scan with.
    exposure_time : float
        Exposure time of each projection, in seconds.
    auto_adjust : bool
        Correct the roll (with the camera rotation) and tilt (with the sample
        tower pitch) found, then scan again to check.
    num_projections : int
        Projections over the full rotation.
    crop : TomoAlignmentCrop
        Pixels cropped from each edge before fitting.
    threshold_ratio : float
        Factor on the threshold that picks the sphere out of the background.
    on_result : callable, optional
        Called with each result as soon as it's found, and what it is of.

    Returns
    -------
    list[AlignmentResult]
        The first scan's result, and with a correction, the check scan's.
    """
    from hextools.gui.jobs import run_in_gui_thread
    from hextools.gui.run_engine_clients import DeviceName
    from hextools.plans.tomography import alignment

    if auto_adjust and camera not in _TOMO_ALIGNMENT_CORRECTIONS:
        raise ValueError(
            f"Auto adjust isn't set up for {camera}: only "
            f"{', '.join(_TOMO_ALIGNMENT_CORRECTIONS)}."
        )

    def scan() -> str:
        uids = run_in_gui_thread(
            re_client.execute_plan,
            _TOMO_ALIGNMENT_PLAN,
            DeviceName(camera),
            exposure_time=exposure_time,
            num_projections=num_projections,
        )
        if not uids:
            raise RuntimeError("The alignment scan wrote no run.")
        return uids[-1]

    def check(uid: str) -> alignment.AlignmentResult:
        return _when_in_tiled(
            lambda: alignment.check_alignment_from_run(
                uid,
                tiled_client,
                left_crop=crop.left,
                right_crop=crop.right,
                top_crop=crop.top,
                bottom_crop=crop.bottom,
                ratio=threshold_ratio,
                show_plots=False,
            )
        )

    camera_rotation, pitch_sign = _TOMO_ALIGNMENT_CORRECTIONS.get(camera, ("", 1))
    return alignment.align_rotation_axis(
        scan,
        check,
        auto_adjust=auto_adjust,
        get_position=lambda name: re_client.get_value(name).result(timeout=10),
        move=lambda name, value: re_client.set_value(name, value).result(),
        camera_rotation=camera_rotation,
        pitch=_TOMO_ALIGNMENT_PITCH,
        pitch_sign=pitch_sign,
        on_result=on_result,
    )


def check_alignment_action(tiled_client: Any, parent: Any = None):
    """Return a scan browser action that checks a tomography alignment run.

    It finds the run's rotation axis roll and tilt in the background, showing
    the alignment log, then plots the result in its own window, kept above
    ``parent`` if given.
    """
    from functools import partial

    from hextools.gui.alignment_plot import QtAlignmentPlot
    from hextools.gui.scan_browser import ScanAction
    from hextools.plans.tomography import alignment
    from hextools.specs import TOMO_ALIGNMENT_SCAN_V1

    return ScanAction(
        TOMO_ALIGNMENT_SCAN_V1,
        "Check Alignment",
        partial(
            alignment.check_alignment_from_run,
            tiled_client=tiled_client,
            show_plots=False,
        ),
        logger=alignment.__name__,
        title="Checking Alignment",
        on_exit=lambda result: QtAlignmentPlot(result, parent).show(),
    )


def tomo_setup_view(
    re_client: RunEngineClient, tiled_client: Any = None, *, show_shutters: bool = False
):
    """Build the tomography setup view for HEX's sample tower and Kinetix cameras.

    0/180 degree images, taken with ``tomo_0_180_images``, are overlaid on
    their camera to center the rotation axis with sample tower X1 (see
    :func:`take_axis_images`); the sphere alignment scan is
    ``tomo_alignment_scan``.
    Dragging a camera's image moves X2/Z2 (by rotation angle) or Y, to center
    the sample. The Align button scans with the shown camera and finds the
    rotation axis roll and tilt, and with Auto adjust corrects them (see
    :func:`align_tomo_axis`), logging below its controls; the results are
    plotted in their own windows. ``tiled_client`` is where the scans' runs
    are read back from. Shutters are only shown with ``show_shutters``, as the
    main window already has them.
    """
    from functools import partial

    from hextools.gui.alignment_plot import QtAlignmentPlot
    from hextools.gui.jobs import run_in_gui_thread
    from hextools.gui.tomo_centering import AxisCentering, SampleDrag
    from hextools.gui.tomo_setup_view import AxisAligner, QtTomoSetupView
    from hextools.plans.tomography import alignment

    # Each result is plotted as soon as it's found, e.g. the first while an
    # auto adjust corrects and scans again; ``view`` is looked up then.
    def show_result(result: alignment.AlignmentResult, title: str) -> None:
        def show() -> None:
            QtAlignmentPlot(result, view, f"{title}: {result.detector}").show()

        run_in_gui_thread(show)

    aligner = AxisAligner(
        partial(align_tomo_axis, re_client, tiled_client, on_result=show_result),
        logger=alignment.__name__,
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
        pixel_sizes=_TOMO_PIXEL_SIZES,
        axis_centering=AxisCentering(
            partial(take_axis_images, re_client, tiled_client),
            offset_motor="sample_tower.x1",
            logger=alignment.__name__,
        ),
        sample_drag=SampleDrag(_TOMO_SAMPLE_DRAG_MOTORS, _TOMO_SAMPLE_DRAG_VERTICAL),
        aligner=aligner,
    )
    return view
