import asyncio

import bluesky.plan_stubs as bps
import numpy as np
import pytest
from bluesky.run_engine import RunEngine
from ophyd_async.core import (
    callback_on_mock_put,
    init_devices,
    set_mock_value,
)
from ophyd_async.epics.adcore import (
    ADState,
    NDStatsIO,
    PluginSignalDataLogic,
)
from ophyd_async.epics.advimba import VimbaDetector
from ophyd_async.epics.motor import Motor as AsyncEpicsMotor

from hextools.devices.dclm import (
    DCLM,
    BeamMode,
)
from hextools.plans import photon_delivery
from hextools.plans.photon_delivery import change_beam_mode, change_energy


@pytest.fixture
def dclm() -> DCLM:
    with init_devices(mock=True, child_name_separator="_"):
        dclm = DCLM("TEST:{")

    # Make DCLM motors very fast for tests
    for _, child in dclm.children():
        if isinstance(child, AsyncEpicsMotor):
            set_mock_value(child.velocity, 10000)
            set_mock_value(child.acceleration_time, 0.0001)
    return dclm


@pytest.mark.parametrize(
    "mode, expected_xtal1, expected_bs",
    [
        (BeamMode.WHITE, "xtal1_out", "beam_stop_out"),
        (BeamMode.MONOCHROMATIC, "xtal1_in", "beam_stop_in"),
    ],
)
async def test_monochromator_beam_mode_switch(
    RE: RunEngine,
    dclm: DCLM,
    mode: BeamMode,
    expected_xtal1: str,
    expected_bs: str,
):
    RE(bps.mv(dclm, mode))

    xtal1_pos = await dclm.xtal1_vertical_trans.user_readback.get_value()
    bs_pos = await dclm.cooled_beam_stop.user_readback.get_value()
    assert xtal1_pos == pytest.approx(getattr(dclm.constants, expected_xtal1))
    assert bs_pos == pytest.approx(getattr(dclm.constants, expected_bs))

    beam_mode = await dclm.beam_mode.get_value()
    assert beam_mode == mode


@pytest.mark.parametrize("energy", [8.0, 10.0, 12.0])
async def test_change_energy_moves_motors(RE: RunEngine, dclm: DCLM, energy: float):
    bragg_angle = np.arcsin(1.977 / energy)
    expected_angle = 35.2544 - np.rad2deg(bragg_angle)
    expected_z = 25.0 / np.tan(2 * bragg_angle)

    RE(change_energy(dclm, _make_fs_camera(), energy, auto_tune=False))

    assert await dclm.xtal1_pitch.user_readback.get_value() == pytest.approx(
        expected_angle
    )
    assert await dclm.xtal2_pitch.user_readback.get_value() == pytest.approx(
        expected_angle
    )
    assert await dclm.xtal2_z.user_readback.get_value() == pytest.approx(expected_z)
    # The reset finalizer moves the fluorescence screen out at the end.
    assert await dclm.flourescence_screen.user_readback.get_value() == pytest.approx(
        dclm.constants.fs_out
    )
    assert await dclm.xtal1_vertical_trans.user_readback.get_value() == pytest.approx(
        dclm.constants.xtal1_in
    )
    assert await dclm.cooled_beam_stop.user_readback.get_value() == pytest.approx(
        dclm.constants.beam_stop_in
    )


def test_change_energy_checkpoints_before_moving(RE: RunEngine, dclm: DCLM):
    commands: list[str] = []
    RE.msg_hook = lambda msg: commands.append(msg.command)  # type: ignore[assignment]
    RE(change_energy(dclm, _make_fs_camera(), 10.0, auto_tune=False))
    assert commands.index("checkpoint") < commands.index("set")


async def test_stopping_the_dclm_passes_success_to_its_motors(
    RE: RunEngine, dclm: DCLM, monkeypatch
):
    calls: list[bool] = []

    async def stop(motor, success: bool = False):
        calls.append(success)

    monkeypatch.setattr(AsyncEpicsMotor, "stop", stop)
    await dclm.stop(success=True)
    assert calls == [True, True]


async def test_change_energy_raises_if_not_monochromatic(RE: RunEngine, dclm: DCLM):
    set_mock_value(dclm.xtal1_vertical_trans.user_readback, dclm.constants.xtal1_out)
    set_mock_value(dclm.cooled_beam_stop.user_readback, dclm.constants.beam_stop_out)

    with pytest.raises(RuntimeError, match="not in monochromatic mode"):
        RE(change_energy(dclm, _make_fs_camera(), 10.0, auto_tune=False))


def _make_fs_camera() -> VimbaDetector:
    with init_devices(mock=True, child_name_separator="_"):
        stats1 = NDStatsIO("TEST:CAM:Stats1:")
        fs_camera = VimbaDetector("TEST:CAM:", plugins={"stats1": stats1})
    fs_camera.add_detector_logics(
        PluginSignalDataLogic(fs_camera.driver, stats1.mean_value)
    )
    set_mock_value(fs_camera.driver.detector_state, ADState.IDLE)
    return fs_camera


async def test_change_energy_with_auto_tune(RE: RunEngine, dclm: DCLM):
    energy = 10.0
    bragg_angle = np.arcsin(1.977 / energy)
    expected_angle = 35.2544 - np.rad2deg(bragg_angle)
    sigma = 0.05

    fs_camera = _make_fs_camera()
    driver = fs_camera.driver
    stats1 = fs_camera.get_plugin("stats1", NDStatsIO)

    # Simulate a Gaussian peak: read motor position when acquire fires.
    async def on_acquire(value, **_):
        if value:
            pos = await dclm.xtal2_pitch.user_readback.get_value()
            intensity = float(np.exp(-((pos - expected_angle) ** 2) / (2 * sigma**2)))
            set_mock_value(stats1.mean_value, intensity)

    callback_on_mock_put(driver.acquire, on_acquire)

    RE(change_energy(dclm, fs_camera, energy, auto_tune=True))

    # Auto-tune should converge on the peak center.
    assert await dclm.xtal2_pitch.user_readback.get_value() == pytest.approx(
        expected_angle, abs=0.01
    )
    # Fluorescence screen moved out after tuning.
    assert await dclm.flourescence_screen.user_readback.get_value() == pytest.approx(
        dclm.constants.fs_out
    )


def _mock_peak_stats(mocker, *centers):
    """Patch PeakStats so each auto-tune scan gets the next center (None = no peak)."""
    instances = [mocker.MagicMock(cen=cen, x_data=None) for cen in centers]
    mocker.patch("hextools.plans.photon_delivery.PeakStats", side_effect=instances)


async def test_change_energy_no_peak_coarse_scan(RE: RunEngine, dclm: DCLM, mocker):
    fs_camera = _make_fs_camera()
    _mock_peak_stats(mocker, None)

    with pytest.raises(RuntimeError, match="No peak found in coarse scan"):
        RE(change_energy(dclm, fs_camera, 10.0, auto_tune=True))


async def test_change_energy_no_peak_fine_scan(RE: RunEngine, dclm: DCLM, mocker):
    fs_camera = _make_fs_camera()
    _mock_peak_stats(mocker, 5.0, None)

    with pytest.raises(RuntimeError, match="No peak found in fine scan"):
        RE(change_energy(dclm, fs_camera, 10.0, auto_tune=True))


@pytest.mark.parametrize("energy", [8.0, 10.0, 12.0])
async def test_energy_derived_signal(RE: RunEngine, dclm: DCLM, energy: float):
    bragg_angle = np.arcsin(1.977 / energy)
    pitch_angle = 35.2544 - np.rad2deg(bragg_angle)
    set_mock_value(dclm.xtal1_pitch.user_readback, pitch_angle)

    result = await dclm.energy.get_value()
    assert result == pytest.approx(energy)


async def test_change_beam_mode_takes_a_device_and_mode_value(
    RE: RunEngine, dclm: DCLM, monkeypatch
):
    shutter_moves = []

    def record(name):
        def plan(shutter, **kwargs):
            shutter_moves.append((name, shutter))
            yield from bps.null()

        return plan

    monkeypatch.setattr(photon_delivery, "ensure_shutter_closed", record("close"))
    monkeypatch.setattr(photon_delivery, "ensure_shutter_open", record("open"))
    fe_shutter = object()

    RE(change_beam_mode(dclm, "White", fe_shutter=fe_shutter))  # type: ignore[arg-type]

    assert await dclm.beam_mode.get_value() == BeamMode.WHITE
    assert shutter_moves == [("close", fe_shutter), ("open", fe_shutter)]


async def test_dclm_readings_give_beam_mode_then_energy(RE: RunEngine, dclm: DCLM):
    updates: list[dict] = []
    dclm.subscribe_reading(updates.append)
    await asyncio.sleep(0.1)
    assert list(updates[-1]) == [dclm.beam_mode.name, dclm.energy.name]
    assert updates[-1][dclm.beam_mode.name]["value"] == BeamMode.MONOCHROMATIC

    set_mock_value(dclm.xtal1_vertical_trans.user_readback, dclm.constants.xtal1_out)
    set_mock_value(dclm.cooled_beam_stop.user_readback, dclm.constants.beam_stop_out)
    await asyncio.sleep(0.1)
    assert updates[-1][dclm.beam_mode.name]["value"] == BeamMode.WHITE

    dclm.clear_sub(updates.append)
    count = len(updates)
    set_mock_value(dclm.xtal1_pitch.user_readback, 1.0)
    await asyncio.sleep(0.1)
    assert len(updates) == count
