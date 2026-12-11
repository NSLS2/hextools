"""Devices whose set() moves motors stop those motors when the RunEngine stops them."""

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from bluesky.protocols import Stoppable
from bluesky.run_engine import RunEngine
from bluesky.utils import maybe_await
from nslsii.ophyd_async.devices import Slits
from ophyd_async.core import (
    AsyncStatus,
    Device,
    StoppedError,
    callback_on_mock_put,
    get_mock_put,
    init_devices,
    set_mock_value,
)
from ophyd_async.epics.motor import Motor

from hextools.devices.dclm import DCLM
from hextools.devices.filters import Filter
from hextools.devices.motors import (
    CameraObjective,
    FOV_2_4_mm_Camera,
    HomeStatus,
)


def _mock_slits() -> Slits:
    with init_devices(mock=True):
        slits = Slits("TEST:SLT:", 1)  # type: ignore
    return slits


def _slits() -> tuple[Device, list[Motor]]:
    slits = _mock_slits()
    return slits, [slits.inboard, slits.outboard, slits.bottom, slits.top]


def _filter() -> tuple[Device, list[Motor]]:
    with init_devices(mock=True):
        filt = Filter("TEST:FLT:MTR", "TEST:FLT:IN_POS", name="filter2")
    return filt, [filt.filter_motor]


def _dclm() -> tuple[Device, list[Motor]]:
    with init_devices(mock=True, child_name_separator="_"):
        dclm = DCLM("TEST:DCLM{")
    return dclm, [dclm.xtal1_vertical_trans, dclm.cooled_beam_stop]


def _mock_camera() -> FOV_2_4_mm_Camera:
    with init_devices(mock=True):
        camera = FOV_2_4_mm_Camera("TEST:CAM:")
    return camera


def _camera() -> tuple[Device, list[Motor]]:
    camera = _mock_camera()
    return camera, [camera.obj_selector]


@pytest.mark.parametrize("make", [_slits, _filter, _dclm, _camera])
async def test_stop_stops_the_motors_set_moves(
    RE: RunEngine,
    make: Callable[[], tuple[Device, list[Motor]]],
    start_slow_move: Callable[[Motor], Awaitable[AsyncStatus]],
):
    device, motors = make()
    # The RunEngine stops only what it moved, and only if it is Stoppable.
    assert isinstance(device, Stoppable)
    moves = [await start_slow_move(motor) for motor in motors]

    await maybe_await(device.stop(success=False))

    for motor, move in zip(motors, moves, strict=True):
        get_mock_put(motor.motor_stop).assert_called_once()
        with pytest.raises(StoppedError):
            await move


async def _start_objective_change(camera: FOV_2_4_mm_Camera) -> AsyncStatus:
    set_mock_value(camera._obj_selector_home_sts, HomeStatus.HOMED)
    status = camera.set(CameraObjective.LEFT_4MM)
    await asyncio.sleep(0.01)
    set_mock_value(camera.obj_selector.motor_done_move, 0)
    await asyncio.sleep(0.01)
    return status


# Copilot and Jakub on #118: set() waited on the objective readback with no
# timeout, so a selector stopped between objectives left its status pending.
async def test_stop_during_an_objective_change_fails_its_status(
    RE: RunEngine, start_slow_move: Callable[[Motor], Awaitable[AsyncStatus]]
):
    camera = _mock_camera()
    set_mock_value(camera._obj_selector_home_sts, HomeStatus.HOMED)
    status = camera.set(CameraObjective.LEFT_4MM)
    await asyncio.sleep(0.01)
    # The IOC moves the selector to the objective.
    move = await start_slow_move(camera.obj_selector)

    await camera.stop()

    with pytest.raises(StoppedError):
        await move
    with pytest.raises(RuntimeError, match="stopped"):
        await asyncio.wait_for(status, timeout=5)


async def test_selector_stopping_short_of_the_objective_fails_the_set(RE: RunEngine):
    camera = _mock_camera()
    camera._arrival_grace = 0.1
    status = await _start_objective_change(camera)

    set_mock_value(camera.obj_selector.motor_done_move, 1)

    with pytest.raises(RuntimeError, match="stopped"):
        await asyncio.wait_for(status, timeout=5)


async def test_objective_reported_just_after_the_move_ends_completes_the_set(
    RE: RunEngine,
):
    camera = _mock_camera()
    status = await _start_objective_change(camera)

    set_mock_value(camera.obj_selector.motor_done_move, 1)
    await asyncio.sleep(0.05)
    set_mock_value(camera._at_left_objective, True)

    await asyncio.wait_for(status, timeout=5)
    assert status.success


async def test_stop_in_the_gap_phase_fails_the_slits_move_before_the_centers(
    RE: RunEngine,
):
    slits = _mock_slits()
    blades = [slits.inboard, slits.outboard, slits.bottom, slits.top]
    for blade in blades:
        set_mock_value(blade.velocity, 1.0)
        set_mock_value(blade.acceleration_time, 0.0)
    status = slits.set((4.0, 1.0, 4.0, 1.0))
    await asyncio.sleep(0.2)

    await slits.stop()

    with pytest.raises(RuntimeError, match="stopped"):
        await asyncio.wait_for(status, timeout=5)
    for blade in blades:
        assert get_mock_put(blade.user_setpoint).call_count == 1


def _move_on_objective_put(camera: FOV_2_4_mm_Camera, arrive: bool) -> None:
    def move(value, **_):
        set_mock_value(camera.obj_selector.motor_done_move, 0)
        set_mock_value(camera._at_left_objective, arrive)
        set_mock_value(camera.obj_selector.motor_done_move, 1)

    callback_on_mock_put(camera.objective, move)


# Copilot on #118: a move that ends before the objective put completes was
# never seen moving, so set() waited forever.
@pytest.mark.parametrize("arrive", [True, False])
async def test_objective_move_that_ends_before_its_put_completes(
    RE: RunEngine, arrive: bool
):
    camera = _mock_camera()
    camera._arrival_grace = 0.1
    set_mock_value(camera._obj_selector_home_sts, HomeStatus.HOMED)
    _move_on_objective_put(camera, arrive)

    status = camera.set(CameraObjective.LEFT_4MM)

    if arrive:
        await asyncio.wait_for(status, timeout=5)
    else:
        with pytest.raises(RuntimeError, match="stopped"):
            await asyncio.wait_for(status, timeout=5)


async def test_objective_change_that_never_starts_moving_fails(RE: RunEngine):
    camera = _mock_camera()
    camera._start_timeout = 0.1
    set_mock_value(camera._obj_selector_home_sts, HomeStatus.HOMED)

    with pytest.raises(RuntimeError, match="stopped"):
        await asyncio.wait_for(camera.set(CameraObjective.LEFT_4MM), timeout=5)


# Copilot on #118 (f07a001): a stop() that came before the objective put did not
# prevent it, so the selector could start moving after being stopped.
@pytest.mark.parametrize("ticks_before_stop", [0, 1, 2, 3])
async def test_no_objective_command_is_sent_after_stop(
    RE: RunEngine, ticks_before_stop: int
):
    camera = _mock_camera()
    set_mock_value(camera._obj_selector_home_sts, HomeStatus.HOMED)
    set_mock_value(camera.obj_selector.motor_done_move, 1)
    command = get_mock_put(camera.objective)
    motor_stop = get_mock_put(camera.obj_selector.motor_stop)
    puts: list[str] = []
    command.side_effect = lambda *_, **__: puts.append("objective")
    motor_stop.side_effect = lambda *_, **__: puts.append("stop")

    status = camera.set(CameraObjective.LEFT_4MM)
    for _ in range(ticks_before_stop):
        await asyncio.sleep(0)
    await camera.stop()

    with pytest.raises(RuntimeError, match="stopped"):
        await asyncio.wait_for(status, timeout=5)
    # An objective command, even one in flight during stop(), is followed by a
    # motor stop, as the IOC ignores a stop that comes before the move starts.
    last_stop = len(puts) - 1 - puts[::-1].index("stop")
    assert "objective" not in puts[last_stop:]
