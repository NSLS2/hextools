import asyncio
import time
from pathlib import Path

import h5py
import numpy as np
import pytest
from bluesky import RunEngine
from bluesky import plans as bp
from bluesky.run_engine import call_in_bluesky_event_loop
from nslsii.ophyd_async.devices import Slits
from ophyd_async.core import (
    StaticPathProvider,
    init_devices,
    set_mock_value,
    soft_signal_rw,
)
from ophyd_async.epics.adcore import ADImageMode, NDFileHDF5IO

from hextools.devices.detectors.kinetix import KinetixDetectorMock, kinetix_factory
from hextools.devices.mocks import _get_mock, create_directories

_SIZE = 256


@pytest.fixture
def kinetix(RE: RunEngine, static_path_provider: StaticPathProvider):
    with init_devices(mock=True):
        kinetix = kinetix_factory(1, static_path_provider, name="kinetix")
    # Small frames keep the simulation quick.
    for signal in (kinetix.driver.array_size_x, kinetix.driver.array_size_y):
        set_mock_value(signal, _SIZE)
    return kinetix


def _mock(kinetix) -> KinetixDetectorMock:
    return _get_mock(kinetix, KinetixDetectorMock)


def _set(device, value) -> None:
    """Set ``device`` on the bluesky event loop, which its status needs."""

    async def set_it():
        await device.set(value)

    call_in_bluesky_event_loop(set_it())


def _ball_column(image: np.ndarray) -> int:
    """The column of the darkest smoothed pixel: the ball's middle."""
    columns = np.convolve(image.astype(float).min(axis=0), np.ones(5) / 5, "same")
    return int(np.argmin(columns[3:-3])) + 3


@pytest.mark.parametrize(
    ("depth", "existing", "created"),
    [
        (0, 1, False),
        (-2, 1, True),  # the last two levels may be created
        (-1, 1, False),  # only the last may be, but two are missing
        (2, 2, True),  # two levels must exist, the rest are created
        (2, 1, False),
    ],
)
def test_create_directories_follows_create_directory_depth(
    tmp_path: Path, depth: int, existing: int, created: bool
):
    levels = [tmp_path / "a", tmp_path / "a" / "b", tmp_path / "a" / "b" / "c"]
    root_depth = len(tmp_path.parts) - 1
    for level in levels[:existing]:
        level.mkdir()
    # Depths are counted from the root, so shift positive ones past tmp_path.
    depth = depth + root_depth if depth > 0 else depth
    assert create_directories(levels[-1], depth) is created
    assert levels[-1].is_dir() is created


def test_a_path_that_cannot_be_created_does_not_exist(kinetix, RE, tmp_path: Path):
    hdf = kinetix.get_plugin("hdf", NDFileHDF5IO)

    async def set_path(path: str):
        await hdf.create_directory.set(0)
        await hdf.file_path.set(path)
        return await hdf.file_path_exists.get_value()

    assert call_in_bluesky_event_loop(set_path(str(tmp_path / "new"))) is False
    assert call_in_bluesky_event_loop(set_path(str(tmp_path))) is True


def test_the_ball_follows_the_attached_motors(kinetix, RE, two_shutters):
    x = soft_signal_rw(float, initial_value=0.0)
    mock = _mock(kinetix)
    mock.set_shutters(*two_shutters)
    mock.attach_motors(x=x, z=0.0, pixel_size=10.0)
    generate = lambda: call_in_bluesky_event_loop(mock.generate_image(kinetix))  # noqa: E731

    closed = generate()
    assert closed.max() < 500  # the noise floor only

    for shutter in two_shutters:
        _set(shutter, True)
    assert abs(_ball_column(generate()) - _SIZE // 2) <= 2
    _set(x, 0.5)  # 50 pixels left at rotation 0, as HEX's x2 moves it
    assert abs(_ball_column(generate()) - (_SIZE // 2 - 50)) <= 2


def test_the_narrowest_slits_bound_the_beam(kinetix, RE):
    with init_devices(mock=True):
        wide = Slits("WIDE:", name="wide")
        narrow = Slits("NARROW:", name="narrow")
    # Blades at -half/+half of each gap: wide is 2 x 0.5 mm, narrow 1 x 2 mm.
    for slits, (h, v) in ((wide, (2.0, 0.5)), (narrow, (1.0, 2.0))):
        for blade, position in (
            (slits.inboard, -h / 2),
            (slits.outboard, h / 2),
            (slits.bottom, -v / 2),
            (slits.top, v / 2),
        ):
            set_mock_value(blade.user_readback, position)
            set_mock_value(blade.user_setpoint, position)
    mock = _mock(kinetix)
    mock.set_slits(wide, narrow)
    mock.attach_motors(pixel_size=10.0)

    async def gaps(slits):
        return (
            abs((await slits.horizontal_gap.locate())["readback"]),
            abs((await slits.vertical_gap.locate())["readback"]),
        )

    (wide_h, wide_v), (narrow_h, narrow_v) = (
        call_in_bluesky_event_loop(gaps(s)) for s in (wide, narrow)
    )
    width, height = call_in_bluesky_event_loop(mock.slit_size())
    assert (width, height) == (min(wide_h, narrow_h), min(wide_v, narrow_v))
    assert (width, height) == pytest.approx((1.0, 0.5))

    image = call_in_bluesky_event_loop(mock.generate_image(kinetix)).astype(float)
    lit = image > 5000
    # 1 x 0.5 mm at 10 um: 100 x 50 pixels, give or take the soft edges.
    assert abs(lit.any(axis=0).sum() - 100) <= 4
    assert abs(lit.any(axis=1).sum() - 50) <= 4


def test_a_count_saves_the_frame(kinetix, RE, tmp_path: Path):
    set_mock_value(kinetix.driver.acquire_time, 0.01)
    hdf = kinetix.get_plugin("hdf", NDFileHDF5IO)
    set_mock_value(hdf.array_size0, _SIZE)
    set_mock_value(hdf.array_size1, _SIZE)
    RE(bp.count([kinetix]))
    (path,) = tmp_path.glob("*.h5")
    with h5py.File(path) as f:
        data = f["/entry/data/data"]
        assert isinstance(data, h5py.Dataset)
        assert data.shape == (1, _SIZE, _SIZE)


@pytest.mark.parametrize(
    ("mode", "num_images", "expected"),
    [(ADImageMode.SINGLE, 5, 1), (ADImageMode.MULTIPLE, 3, 3)],
)
def test_single_and_multiple_modes_take_their_images(
    kinetix, RE, mode, num_images, expected
):
    driver = kinetix.driver
    for signal, value in (
        (driver.image_mode, mode),
        (driver.num_images, num_images),
        (driver.acquire_time, 0.01),
        (driver.acquire_period, 0.01),
    ):
        set_mock_value(signal, value)

    async def acquire():
        await driver.acquire.set(True)  # returns once acquisition ends

    call_in_bluesky_event_loop(acquire())
    assert call_in_bluesky_event_loop(driver.array_counter.get_value()) == expected
    # The PVA plugin serves the latest frame, e.g. to live viewers.
    image = call_in_bluesky_event_loop(kinetix.pva.image.get_value())
    assert image.shape == (_SIZE, _SIZE)


def test_continuous_mode_acquires_until_stopped(kinetix, RE):
    driver = kinetix.driver
    set_mock_value(driver.image_mode, ADImageMode.CONTINUOUS)
    set_mock_value(driver.acquire_time, 0.01)
    set_mock_value(driver.acquire_period, 0.01)

    async def run_then_stop():
        started = asyncio.ensure_future(driver.acquire.set(True))
        while await driver.array_counter.get_value() < 3:
            await asyncio.sleep(0.01)
        assert not started.done()  # still acquiring
        await driver.acquire.set(False)
        await asyncio.wait_for(started, timeout=2.0)
        return await driver.acquire.get_value()

    assert call_in_bluesky_event_loop(run_then_stop()) is False


def test_origins_make_working_positions_nearly_centered(kinetix, RE, two_shutters):
    # A tower at beamline positions, nowhere near 0.
    axis_x = soft_signal_rw(float, initial_value=755.0)
    y = soft_signal_rw(float, initial_value=77.3)
    mock = _mock(kinetix)
    mock.set_shutters(*two_shutters)
    mock.attach_motors(axis_x=axis_x, y=y, pixel_size=10.0)
    for shutter in two_shutters:
        _set(shutter, True)

    # Off center by the misalignment: 0.1 mm is 10 pixels left.
    call_in_bluesky_event_loop(mock.zero_at_current_positions({"axis_x": 0.1}))
    image = call_in_bluesky_event_loop(mock.generate_image(kinetix))
    assert abs(_ball_column(image) - (_SIZE // 2 - 10)) <= 2

    _set(axis_x, 755.0 - 0.1)  # centering it
    image = call_in_bluesky_event_loop(mock.generate_image(kinetix))
    assert abs(_ball_column(image) - _SIZE // 2) <= 2

    with pytest.raises(ValueError, match="No positions called"):
        mock.attach_motors(origins={"height": 1.0})


def test_counts_run_again_save_their_own_frames(kinetix, RE, tmp_path: Path):
    set_mock_value(kinetix.driver.acquire_time, 0.01)
    hdf = kinetix.get_plugin("hdf", NDFileHDF5IO)
    set_mock_value(hdf.array_size0, _SIZE)
    set_mock_value(hdf.array_size1, _SIZE)
    # Each capture counts from 0, so a second run's events index its own frames.
    RE(bp.count([kinetix], num=2))
    RE(bp.count([kinetix], num=2))
    files = sorted(tmp_path.glob("*.h5"))
    assert len(files) == 2
    for path in files:
        with h5py.File(path) as f:
            data = f["/entry/data/data"]
            assert isinstance(data, h5py.Dataset)
            assert data.shape[0] == 2


def test_the_frame_period_follows_the_exposure(kinetix, RE):
    driver = kinetix.driver

    async def expose(seconds):
        await driver.acquire_time.set(seconds)
        return await driver.acquire_period.get_value()

    # Faster as well as slower, so continuous mode speeds up with the exposure.
    assert call_in_bluesky_event_loop(expose(2.0)) == pytest.approx(2.0, abs=1e-3)
    assert call_in_bluesky_event_loop(expose(0.2)) == pytest.approx(0.2, abs=1e-3)


def test_the_ball_sweeps_most_of_the_image_in_a_turn(kinetix, RE, two_shutters):
    rotation = soft_signal_rw(float, initial_value=90.0)
    mock = _mock(kinetix)
    mock.set_shutters(*two_shutters)
    mock.attach_motors(rotation=rotation, pixel_size=10.0)
    for shutter in two_shutters:
        _set(shutter, True)
    columns = []
    for angle in (90.0, 270.0):
        _set(rotation, angle)
        columns.append(
            _ball_column(call_in_bluesky_event_loop(mock.generate_image(kinetix)))
        )
    # 40% of the image either side of the axis: 80% of the width apart.
    assert abs(abs(columns[0] - columns[1]) - 0.8 * _SIZE) <= 4


def test_preview_starts_acquiring_without_a_timeout(kinetix, RE):
    from hextools.plans.detectors import enable_preview_mode

    driver = kinetix.driver
    set_mock_value(driver.acquire_time, 0.01)
    messages = []
    RE.msg_hook = messages.append
    try:
        RE(enable_preview_mode(kinetix))
    finally:
        RE.msg_hook = None
    (start,) = [
        m
        for m in messages
        if m.command == "set" and m.obj is driver.acquire and m.args == (True,)
    ]
    # Continuous acquisition's put never completes, so its status mustn't time out.
    assert start.kwargs.get("timeout", "unset") is None
    image_mode = call_in_bluesky_event_loop(driver.image_mode.get_value())
    assert image_mode == ADImageMode.CONTINUOUS
    deadline = time.monotonic() + 5
    while call_in_bluesky_event_loop(driver.array_counter.get_value()) < 2:
        assert time.monotonic() < deadline, "not acquiring"
        time.sleep(0.02)
    _set(driver.acquire, False)


def test_an_initial_image_is_published_before_acquiring(kinetix):
    mock = _mock(kinetix)

    call_in_bluesky_event_loop(mock.publish_initial_image(kinetix))

    image = np.asarray(call_in_bluesky_event_loop(kinetix.pva.image.get_value()))
    assert image.shape == (_SIZE, _SIZE)
    assert not call_in_bluesky_event_loop(kinetix.driver.acquire.get_value())
    assert call_in_bluesky_event_loop(kinetix.driver.array_counter.get_value()) == 0
