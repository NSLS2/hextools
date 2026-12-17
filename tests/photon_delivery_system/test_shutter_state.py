import bluesky.plan_stubs as bps
from bluesky.run_engine import call_in_bluesky_event_loop
from nslsii.ophyd_async.devices import Shutter, ShutterStatus
from ophyd_async.core import (
    callback_on_mock_execute,
    init_devices,
    set_mock_put_proceeds,
    set_mock_value,
)
from ophyd_async.epics.core import epics_signal_rw

from hextools.plans.photon_delivery import ensure_shutter_closed


# xrd_scan's cleanup timed out closing the photon shutter: the shutter's wait
# without a group also waited for the detector's ungrouped acquire put, which
# only completes when acquisition stops.
def test_closing_the_shutter_does_not_wait_for_ungrouped_moves(RE):
    with init_devices(mock=True):
        shutter = Shutter("SH:")
        acquire = epics_signal_rw(bool, "DET:Acquire")
    set_mock_value(shutter.status, ShutterStatus.OPEN)
    callback_on_mock_execute(
        shutter.close_cmd,
        lambda: set_mock_value(shutter.status, ShutterStatus.CLOSED),
    )
    set_mock_put_proceeds(acquire, False)

    def plan():
        yield from bps.abs_set(acquire, True, wait=False, timeout=None)
        yield from ensure_shutter_closed(shutter, sleep_time=0)

    try:
        RE(plan())
        assert call_in_bluesky_event_loop(shutter.status.get_value()) == (
            ShutterStatus.CLOSED
        )
    finally:
        # On the loop that owns the pending put.
        async def release():
            set_mock_put_proceeds(acquire, True)

        call_in_bluesky_event_loop(release())
