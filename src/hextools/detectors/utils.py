"""Detector utility functions for HEX beamline."""

import logging
from collections.abc import Sequence
from typing import cast

import bluesky.plan_stubs as bps
from ophyd_async.core import EnableDisable, OnOff
from ophyd_async.epics.adcore import (
    ADImageMode,
    AreaDetector,
    NDPluginBaseIO,
    NDProcessFilterType,
    NDProcessIO,
)
from ophyd_async.epics.adkinetix import (
    KinetixDetector,
    KinetixReadoutMode,
    KinetixTriggerMode,
)
from ophyd_async.epics.advimba import (
    VimbaDetector,
    VimbaExposeOutMode,
    VimbaTriggerSource,
)

from hextools.detectors.perkin_elmer import PerkinElmerDetector
from hextools.detectors.phantom import PhantomDetector

logger = logging.getLogger("hextools")

# Default for the plans' filter_type. A plain string at run time: the Queue Server
# refuses to open its environment if a plan's default is not a Python literal.
DEFAULT_FILTER_TYPE = cast(NDProcessFilterType, NDProcessFilterType.AVERAGE.value)

_KINETIX_MAX_SENSOR_SIZE = 3200
_KINETIX_VALID_BINNING = {1, 2, 4}

# Max frame rates (Hz) for PCIe connection, indexed by ROI height.
# Each list is sorted by height ascending, with (height, framerate) tuples.
_KINETIX_FRAMERATES: dict[KinetixReadoutMode, list[tuple[int, float]]] = {
    KinetixReadoutMode.DYNAMIC_RANGE: [
        (2, 88900),
        (4, 53300),
        (8, 29600),
        (16, 15700),
        (32, 8100),
        (64, 4100),
        (1600, 166),
        (2048, 130),
        (2304, 115),
        (3200, 83),
    ],
    KinetixReadoutMode.SPEED: [
        (2, 107200),
        (4, 99400),
        (8, 80000),
        (16, 57100),
        (32, 36400),
        (64, 21100),
        (1600, 996),
        (2048, 778),
        (2304, 691),
        (3200, 498),
    ],
    KinetixReadoutMode.SENSITIVITY: [
        (2, 77200),
        (4, 47200),
        (8, 28300),
        (16, 15700),
        (32, 8300),
        (64, 4300),
        (1600, 176),
        (2048, 138),
        (2304, 122),
        (3200, 88),
    ],
    KinetixReadoutMode.SUB_ELECTRON: [
        (2, 2700),
        (4, 2100),
        (8, 1400),
        (16, 800),
        (32, 500),
        (64, 200),
        (1600, 10.4),
        (2048, 8.1),
        (2304, 7.2),
        (3200, 5.2),
    ],
}


def _interpolate_framerate(data: list[tuple[int, float]], height: int) -> float:
    """Linearly interpolate the max framerate for a given ROI height."""
    if height <= data[0][0]:
        return data[0][1]
    if height >= data[-1][0]:
        return data[-1][1]

    for i in range(len(data) - 1):
        h0, f0 = data[i]
        h1, f1 = data[i + 1]
        if h0 <= height <= h1:
            t = (height - h0) / (h1 - h0)
            return f0 + t * (f1 - f0)

    return data[-1][1]


def compute_max_kinetix_framerate(
    readout_mode: KinetixReadoutMode,
    roi_height: int = _KINETIX_MAX_SENSOR_SIZE,
) -> float:
    """Return the Kinetix maximum framerate in Hz for the given mode and ROI.

    The Kinetix uses digital binning (post-readout), so binning does not affect
    the readout speed. The frame rate is determined by roi_height (rows read from
    the sensor). Width does not affect frame rate due to column-parallel readout.
    """
    if readout_mode not in _KINETIX_FRAMERATES:
        raise ValueError(f"Unknown readout mode: {readout_mode}")
    if not 1 <= roi_height <= _KINETIX_MAX_SENSOR_SIZE:
        raise ValueError(
            f"roi_height must be between 1 and "
            f"{_KINETIX_MAX_SENSOR_SIZE}, got {roi_height}"
        )

    return _interpolate_framerate(_KINETIX_FRAMERATES[readout_mode], roi_height)


def calculate_scan_time(
    num_images: int,
    exposure_time: float,
    acquire_period: float = 0.0,
    overhead: float = 0.005,
    max_framerate: float | None = None,
    max_velocity: float | None = None,
    travel_distance: float | None = None,
) -> float:
    """Calculate the total scan time from image count, exposure, and period.

    Parameters
    ----------
    num_images : int
        The total number of images to be acquired.
    exposure_time : float
        The exposure time for each image in seconds.
    acquire_period : float, optional
        The time between the start of one acquisition and the start of the next,
        in seconds. If 0, it will be set to exposure_time + overhead.

    Returns
    -------
    float
        The total scan time in seconds.
    """
    if (max_velocity is None) == (travel_distance is None):
        raise ValueError(
            "Both max_velocity and travel_distance must be provided"
            " together or not at all."
        )
    elif max_velocity is not None and travel_distance is not None:
        scan_time_max_velocity = travel_distance / max_velocity
    else:
        scan_time_max_velocity = 0

    if (acquire_period + overhead) < exposure_time or acquire_period == 0.0:
        acquire_period = exposure_time + overhead

    base_scan_time = (num_images - 1) * acquire_period + exposure_time

    scan_time_max_framerate = (
        (num_images - 1) / max_framerate if max_framerate is not None else 0
    )

    return max(base_scan_time, scan_time_max_velocity, scan_time_max_framerate)


def calculate_zero_encoder_value(
    current_encoder: int, current_deg: float, counts_per_rev: int
):
    """Calculate the zero encoder value from encoder, degree, and counts/rev.

    Parameters
    ----------
    current_encoder : int
        The current encoder value.
    current_deg : float
        The current degree position of the motor.
    counts_per_rev : int
        The number of encoder counts per revolution.

    Returns
    -------
    int
        The calculated zero encoder value.
    """
    zero_encoder = (
        current_encoder - (current_deg / 360.0) * counts_per_rev
    ) % counts_per_rev
    return int(zero_encoder)


def enable_preview_mode(
    cam: KinetixDetector | VimbaDetector | PerkinElmerDetector | PhantomDetector,
):
    """Enable preview mode for the Camera.

    This sets the image mode to continuous and starts acquisition. A Phantom
    instead stops any recording and turns on its live preview.

    Parameters
    ----------
    cam : KinetixDetector | VimbaDetector | PerkinElmerDetector | PhantomDetector
        The camera to enable preview mode for.
    """
    if isinstance(cam, PhantomDetector):
        acquiring = yield from bps.rd(cam.driver.acquire)
        if acquiring:
            yield from bps.abs_set(cam.driver.acquire, False, wait=True)
        yield from bps.mv(cam.driver.preview, 1)
        return
    # In the case of a PE, we want to keep the proc plugin on, and instead switch away
    # from having the CB plugin be the source of the image viewing
    if isinstance(cam, PerkinElmerDetector):
        driver_array_port = yield from bps.rd(cam.driver.port_name)
        trans_plugin = cam.get_plugin("trans", NDPluginBaseIO)
        yield from bps.mv(trans_plugin.nd_array_port, driver_array_port)
        return

    acquiring = yield from bps.rd(cam.driver.acquire)
    if acquiring:
        yield from bps.abs_set(cam.driver.acquire, False, wait=True)

    if hasattr(cam, "proc"):
        proc_plugin = cam.get_plugin("proc", NDProcessIO)
        yield from bps.mv(proc_plugin.enable_callbacks, EnableDisable.DISABLE)

    yield from bps.mv(cam.driver.image_mode, ADImageMode.CONTINUOUS)
    if isinstance(cam, KinetixDetector):
        yield from bps.mv(cam.driver.trigger_mode, KinetixTriggerMode.INTERNAL)
    elif isinstance(cam, VimbaDetector):
        yield from bps.mv(
            cam.driver.trigger_mode,
            OnOff.OFF,
            cam.driver.trigger_source,
            VimbaTriggerSource.FREERUN,
            cam.driver.exposure_mode,
            VimbaExposeOutMode.TIMED,
        )
    yield from bps.sleep(0.1)

    # Since this is a busy record, wait=True will block till
    # the acquisition completes
    yield from bps.abs_set(cam.driver.acquire, True, wait=False)


def set_proc_filter_type(
    dets: Sequence[AreaDetector], filter_type: NDProcessFilterType | str
):
    """Set the Proc plugin's filter type on every detector that has one.

    ophyd-async's prepare leaves the filter type to the IOC, so without this an
    averaged acquisition uses whatever the Proc plugin was last left on.

    Parameters
    ----------
    dets : Sequence[AreaDetector]
        The detectors; those without a ``proc`` plugin are skipped.
    filter_type : NDProcessFilterType | str
        The filter type, or its EPICS name (e.g. ``"Average"``).
    """
    filter_type = NDProcessFilterType(filter_type)
    sigs = []
    for det in dets:
        if hasattr(det, "proc"):
            proc_plugin = det.get_plugin("proc", NDProcessIO)
            sigs.extend([proc_plugin.filter_type, filter_type])
    if sigs:
        yield from bps.mv(*sigs)


def set_plugin_queue_sizes(
    dets: AreaDetector | Sequence[AreaDetector], queue_size: int
):
    """Set the queue size of all plugins known to ophyd to a given value.

    Parameters
    ----------
    dets : AreaDetector | Sequence[AreaDetector]
        The detector or list of detectors whose plugin queue sizes are to be set.
    queue_size : int
        The desired queue size for all plugins.
    """
    sigs = []
    if isinstance(dets, AreaDetector):
        dets = [dets]

    for det in dets:
        for _, child in det.children():
            if isinstance(child, NDPluginBaseIO):
                sigs.extend([child.queue_size, queue_size])

    yield from bps.mv(*sigs)


def enable_background_subtraction(det: AreaDetector):
    """Enable background subtraction on the given detector's Proc plugin.

    Parameters
    ----------
    det : AreaDetector
        The detector whose Proc plugin will have background subtraction enabled.
    """
    proc_plugin = det.get_plugin("proc", NDProcessIO)
    yield from bps.abs_set(proc_plugin.save_background, True, wait=True)
    yield from bps.mv(proc_plugin.enable_background, True)
