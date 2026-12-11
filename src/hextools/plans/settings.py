"""Plans for storing and applying device settings."""

import logging
import re
from collections.abc import Iterator
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from bluesky.run_engine import call_in_bluesky_event_loop
from bluesky.utils import RunEngineControlException
from IPython.core.getipython import get_ipython
from ophyd_async.core import (
    Device,
    Settings,
    SettingsProvider,
    SignalRW,
    YamlSettingsProvider,
    set_mock_value,
    walk_config_signals,
    walk_devices,
)
from ophyd_async.epics.motor import Motor
from ophyd_async.fastcs.panda import HDFPanda, apply_panda_settings
from ophyd_async.plan_stubs import (
    apply_settings,
    apply_settings_if_different,
    retrieve_snapshot,
    store_snapshot,
)

logger = logging.getLogger(__name__)

# Saved settings are data in hextools/settings/, one directory per device.
_SETTINGS_ROOT = Path(__file__).parents[1] / "settings"
_SNAPSHOT_DIR = _SETTINGS_ROOT / "snapshots"
# Snapshot directories are named <name>_<date>, e.g. snapshot_20261014_133945.
_SNAPSHOT_TIME_FORMAT = "%Y%m%d_%H%M%S"
_SNAPSHOT_TIME = re.compile(r"_(\d{8}_\d{6})$")


def _snapshot_time(path: Path) -> datetime | None:
    """When the snapshot in ``path`` was taken, from its name; None if undated."""
    match = _SNAPSHOT_TIME.search(path.name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), _SNAPSHOT_TIME_FORMAT)
    except ValueError:
        return None


def _get_most_recent_snapshot(snapshot_dir: Path | None = None) -> Path | None:
    """Return the snapshot directory whose name has the latest date, or None.

    Directories without a ``_YYYYmmdd_HHMMSS`` suffix are ignored, and the
    snapshot name before the date doesn't affect the order. ``snapshot_dir``
    defaults to where :func:`store_device_settings_snapshot` stores them.
    """
    snapshot_dir = _SNAPSHOT_DIR if snapshot_dir is None else snapshot_dir
    dated = [
        (time, path)
        for path in snapshot_dir.glob("*")
        if path.is_dir() and (time := _snapshot_time(path)) is not None
    ]
    return max(dated)[1] if dated else None


def _saved_settings_enum() -> type[StrEnum]:
    """Build an enum of the settings files saved per device, by file stem."""
    stems = sorted(
        {
            path.stem
            for path in _SETTINGS_ROOT.glob("*/*.yaml")
            if path.parent != _SNAPSHOT_DIR and not path.stem.startswith("_")
        }
    )
    return cast(
        type[StrEnum], StrEnum("SavedDeviceSettings", {stem: stem for stem in stems})
    )


# Built at import, so settings stored afterwards appear after a reload/restart.
if TYPE_CHECKING:
    SavedDeviceSettings = str
else:
    SavedDeviceSettings = _saved_settings_enum()


def _is_connected(device: Device) -> bool:
    """Return True only if ``device`` has completed a successful connection."""
    if _is_mock(device):
        return True
    task = getattr(device, "_connect_task", None)
    return bool(
        task is not None
        and task.done()
        and not task.cancelled()
        and task.exception() is None
    )


def _session_devices() -> Iterator[Device]:
    """Each connected device with settings in the IPython session, once."""
    ipython = get_ipython()
    if ipython is None:
        raise RuntimeError("Could not establish IPython environment")
    seen: set[int] = set()
    for obj in list(ipython.user_ns.values()):
        if (
            isinstance(obj, Device)
            and id(obj) not in seen
            and _is_connected(obj)
            and walk_devices(obj, match=SignalRW)
        ):
            seen.add(id(obj))
            yield obj


def _retrieve_settings(
    provider: SettingsProvider, name: str, device: Device, only_config: bool = False
):
    """Retrieve the signal values stored as ``name``, without readable formats."""
    snapshot = yield from retrieve_snapshot(provider, name, device)
    if not only_config:
        return snapshot.settings
    config_signals = walk_config_signals(device).values()
    config, _ = snapshot.settings.partition(lambda signal: signal in config_signals)
    return config


def _stored_values(data: dict[str, Any]) -> dict[str, Any]:
    """Signal values by path from stored data, of either snapshot layout."""
    # Since ophyd-async 0.23, values are under "settings", beside the formats.
    return data["settings"] if "version" in data else data


def _apply_plan(device: Device):
    """Return the plan that applies ``device``'s settings in a working order."""
    return apply_panda_settings if isinstance(device, HDFPanda) else apply_settings


def _is_mock(device: Device) -> bool:
    return getattr(device, "_mock", None) is not None


def store_device_settings_snapshot(name: str = "snapshot"):
    """Store a snapshot of the settings for all devices."""
    snapshot_dir = _SNAPSHOT_DIR / f"{name}_{datetime.now():{_SNAPSHOT_TIME_FORMAT}}"

    provider = YamlSettingsProvider(snapshot_dir)
    for device in _session_devices():
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        yield from store_snapshot(provider, device.name, device)


def _snapshot_dir(snapshot: str | None) -> Path:
    """Return the directory of snapshot ``snapshot``, or of the most recent one."""
    if snapshot is None:
        snapshot_dir = _get_most_recent_snapshot()
        if snapshot_dir is None:
            raise FileNotFoundError(f"No settings snapshots in '{_SNAPSHOT_DIR}'")
        return snapshot_dir
    snapshot_dir = _SNAPSHOT_DIR / snapshot
    if snapshot_dir.parent != _SNAPSHOT_DIR or not snapshot_dir.is_dir():
        raise FileNotFoundError(
            f"No settings snapshot '{snapshot}' in '{_SNAPSHOT_DIR}'"
        )
    return snapshot_dir


def _retrieve_snapshot(snapshot: str | None = None, only_config: bool = False):
    """Retrieve a snapshot's settings of the devices in the session.

    By default from the most recent snapshot: the one stored by
    :func:`store_device_settings_snapshot` whose directory name has the latest
    date. Devices in the session the snapshot has no settings for are left
    out, as are settings for devices not in the session. A device whose
    settings can't be read, e.g. because its signals have changed since the
    snapshot, is left out with a warning.

    Parameters
    ----------
    snapshot : str, optional
        Directory name of the snapshot, e.g. ``"snapshot_20261014_133945"``.
        If None, the most recent one.
    only_config : bool, optional
        If True, only the configuration settings of each device.

    Returns
    -------
    list[Settings]
        One per device.

    Raises
    ------
    FileNotFoundError
        If there is no such snapshot, or no snapshots at all.
    """
    snapshot_dir = _snapshot_dir(snapshot)
    logger.info("Reading the settings in snapshot '%s'", snapshot_dir.name)
    provider = YamlSettingsProvider(snapshot_dir)
    retrieved: list[Settings] = []
    for device in _session_devices():
        if not (snapshot_dir / f"{device.name}.yaml").exists():
            continue
        try:
            retrieved.append(
                (
                    yield from _retrieve_settings(
                        provider, device.name, device, only_config=only_config
                    )
                )
            )
        except RunEngineControlException:
            raise  # a stop or abort from the RunEngine, not this device
        except Exception as error:
            logger.warning("Skipped the settings of %s: %s", device.name, error)
    return retrieved


def apply_device_settings_snapshot(
    snapshot: str | None = None, only_config: bool = False
):
    """Apply a snapshot's settings to the devices in the session.

    By default the most recent snapshot is applied: the one stored by
    :func:`store_device_settings_snapshot` whose directory name has the latest
    date. Devices the snapshot has no settings for are left alone, and a device
    whose settings can't be read (e.g. its signals have changed since the
    snapshot) is skipped with a warning. Only settings that differ from the
    current values are applied.

    Parameters
    ----------
    snapshot : str, optional
        Directory name of the snapshot to apply, e.g.
        ``"snapshot_20261014_133945"``. If None, the most recent one.
    only_config : bool, optional
        If True, only the configuration settings of each device are applied.

    Raises
    ------
    FileNotFoundError
        If there is no such snapshot, or no snapshots at all.
    """
    retrieved = yield from _retrieve_snapshot(snapshot, only_config)
    for settings in retrieved:
        yield from apply_settings_if_different(
            settings, apply_plan=_apply_plan(settings.device)
        )


def set_mock_settings() -> None:
    """Give the session's mock devices their values in the most recent snapshot.

    For making mock devices look like the real ones. Unlike applying the
    settings, nothing is put: a put to a mock motor's setpoint simulates the
    move, so its readback is set to the setpoint instead, as if it had arrived.
    Devices that aren't mocks are left alone, and a device whose settings don't
    match its signals is skipped with a warning.

    Raises
    ------
    FileNotFoundError
        If there are no snapshots.
    """
    snapshot_dir = _snapshot_dir(None)
    logger.info("Setting mock devices from snapshot '%s'", snapshot_dir.name)
    provider = YamlSettingsProvider(snapshot_dir)
    for device in _session_devices():
        if not _is_mock(device) or not (snapshot_dir / f"{device.name}.yaml").exists():
            continue
        values = _stored_values(
            call_in_bluesky_event_loop(provider.retrieve(device.name))
        )
        signals = walk_devices(device, match=SignalRW)
        unknown = sorted(set(values) - set(signals))
        if unknown:
            # Debug rather than warning, since we're in mock mode.
            logger.debug(
                "Skipped the settings of %s: unknown signal names %s",
                device.name,
                unknown,
            )
            continue
        for name, value in values.items():
            if value is None:
                continue
            signal = signals[name]
            set_mock_value(signal, value)
            motor = signal.parent
            if isinstance(motor, Motor) and signal is motor.user_setpoint:
                set_mock_value(motor.user_readback, value)


def store_device_settings(
    device: Device,
    name: str | None = None,
    only_config: bool = False,
    overwrite: bool = False,
):
    """Store the settings for a device into a yml file.

    Parameters
    ----------
    device : Device
        The device whose settings are to be stored.
    name : str | None, optional
        The name of the settings file. If None, the device's name is used.
    only_config : bool, optional
        If True, only the configuration settings of the device are stored.
    overwrite : bool, optional
        If True, overwrite the existing settings file if it exists.
    """
    settings_dir = _SETTINGS_ROOT / device.name
    settings_dir.mkdir(parents=True, exist_ok=True)
    provider = YamlSettingsProvider(settings_dir)

    filename = name or device.name
    if (settings_dir / f"{filename}.yaml").exists() and not overwrite:
        filename = filename + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")

    yield from store_snapshot(provider, filename, device, only_config=only_config)


def apply_device_settings(
    device: Device, name: SavedDeviceSettings | None = None, only_config: bool = False
):
    """Apply the settings for a device from a yml file.

    Parameters
    ----------
    device : Device
        The device whose settings are to be applied.
    name : SavedDeviceSettings | None, optional
        The name of the saved settings file. If None, the device's name is used.
    only_config : bool, optional
        If True, only the configuration settings of the device are applied.
    """
    settings_dir = _SETTINGS_ROOT / device.name
    provider = YamlSettingsProvider(settings_dir)

    filename = name or device.name
    if not (settings_dir / f"{filename}.yaml").exists():
        raise FileNotFoundError(
            f"Settings file '{filename}.yaml' not found in '{settings_dir}'"
        )

    settings = yield from _retrieve_settings(
        provider, filename, device, only_config=only_config
    )
    yield from apply_settings_if_different(settings, apply_plan=_apply_plan(device))
