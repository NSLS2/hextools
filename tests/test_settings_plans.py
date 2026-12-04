from pathlib import Path
from types import SimpleNamespace

import bluesky.plan_stubs as bps
import pytest
from bluesky.run_engine import RunEngine
from ophyd_async.core import (
    YamlSettingsProvider,
    callback_on_mock_put,
    init_devices,
    set_mock_value,
)
from ophyd_async.epics.motor import Motor
from ophyd_async.plan_stubs import store_settings
from ophyd_async.sim import SimMotor

from hextools.plans import settings
from hextools.plans.settings import (
    _get_most_recent_snapshot,
    apply_device_settings_snapshot,
    set_mock_settings,
)


def test_most_recent_snapshot_goes_by_the_date_in_its_name(tmp_path: Path):
    for name in ("zzz_20250101_000000", "aaa_20260101_000000", "undated"):
        (tmp_path / name).mkdir()
    (tmp_path / "notes_20270101_000000.txt").touch()  # not a directory
    assert _get_most_recent_snapshot(tmp_path) == tmp_path / "aaa_20260101_000000"
    assert _get_most_recent_snapshot(tmp_path / "undated") is None


@pytest.fixture
def motors(RE: RunEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Two motors in a fake IPython session, ``x`` also as alias ``x2``."""
    with init_devices():
        x = SimMotor(name="x")
        y = SimMotor(name="y")
    session = SimpleNamespace(user_ns={"x": x, "x2": x, "y": y})
    monkeypatch.setattr(settings, "get_ipython", lambda: session)
    monkeypatch.setattr(settings, "_SNAPSHOT_DIR", tmp_path)
    return x, y


def _set(RE: RunEngine, motor: SimMotor, velocity: float):
    RE(bps.abs_set(motor.velocity, velocity, wait=True))


def _store(RE: RunEngine, snapshot: Path, *motors_and_velocities):
    snapshot.mkdir()
    provider = YamlSettingsProvider(snapshot)
    for motor, velocity in motors_and_velocities:
        _set(RE, motor, velocity)
        RE(store_settings(provider, motor.name, motor))


async def test_applies_the_most_recent_snapshot_once_per_device(
    RE: RunEngine, motors, tmp_path: Path
):
    x, y = motors
    _store(RE, tmp_path / "new_20260102_000000", (x, 5.0))
    _store(RE, tmp_path / "old_20260101_000000", (x, 1.0), (y, 1.0))
    _set(RE, x, 2.0)
    _set(RE, y, 3.0)

    sets: list[str] = []

    def record_sets(msg):
        if msg.command == "set":
            sets.append(msg.obj.name)

    RE.msg_hook = record_sets  # type: ignore[assignment]
    RE(apply_device_settings_snapshot())

    assert await x.velocity.get_value() == 5.0
    assert await y.velocity.get_value() == 3.0  # not in the newest snapshot
    assert sets == ["x-velocity"]  # once, despite the alias


async def test_applies_a_named_snapshot(RE: RunEngine, motors, tmp_path: Path):
    x, y = motors
    _store(RE, tmp_path / "new_20260102_000000", (x, 5.0))
    _store(RE, tmp_path / "old_20260101_000000", (x, 1.0), (y, 1.0))
    _set(RE, x, 2.0)

    RE(apply_device_settings_snapshot("old_20260101_000000"))

    assert await x.velocity.get_value() == 1.0
    assert await y.velocity.get_value() == 1.0


@pytest.mark.parametrize("snapshot", [None, "missing_20260101_000000", "../x"])
def test_a_snapshot_that_does_not_exist_is_an_error(RE: RunEngine, motors, snapshot):
    with pytest.raises(FileNotFoundError):
        RE(apply_device_settings_snapshot(snapshot))


async def test_a_device_whose_settings_are_stale_is_skipped(
    RE: RunEngine, motors, tmp_path: Path
):
    x, y = motors
    snapshot = tmp_path / "snapshot_20260101_000000"
    _store(RE, snapshot, (x, 5.0), (y, 6.0))
    (snapshot / "x.yaml").write_text("x-no-such-signal: 1\n")
    _set(RE, x, 1.0)
    _set(RE, y, 1.0)

    RE(apply_device_settings_snapshot())
    assert await x.velocity.get_value() == 1.0
    assert await y.velocity.get_value() == 6.0


async def test_set_mock_settings_gives_mocks_the_latest_values_without_moving(
    RE: RunEngine, motors, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    x, _ = motors  # a real device
    with init_devices(mock=True):
        m = Motor("M:", name="m")
        stale = Motor("S:", name="stale")
    session = SimpleNamespace(user_ns={"m": m, "stale": stale, "x": x})
    monkeypatch.setattr(settings, "get_ipython", lambda: session)
    _store(RE, tmp_path / "old_20260101_000000", (x, 9.0))
    snapshot = tmp_path / "new_20260102_000000"
    snapshot.mkdir()
    set_mock_value(m.velocity, 0.5)
    set_mock_value(m.user_setpoint, 40.0)
    RE(store_settings(YamlSettingsProvider(snapshot), "m", m))
    RE(store_settings(YamlSettingsProvider(snapshot), "x", x))
    (snapshot / "stale.yaml").write_text("stale-no-such-signal: 1\n")
    set_mock_value(m.velocity, 3.0)
    set_mock_value(m.user_setpoint, 0.0)
    _set(RE, x, 1.0)
    puts: list[float] = []
    callback_on_mock_put(m.user_setpoint, puts.append)

    set_mock_settings()

    assert puts == []  # a put would simulate the move
    assert await m.velocity.get_value() == 0.5
    assert await m.user_setpoint.get_value() == 40.0
    assert await m.user_readback.get_value() == 40.0  # as if it had arrived
    assert await x.velocity.get_value() == 1.0  # not a mock, left alone
