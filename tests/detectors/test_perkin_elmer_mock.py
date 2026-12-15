from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import cast

import h5py
import numpy as np
import pytest
import tifffile
from bluesky import RunEngine
from bluesky import plans as bp
from bluesky.run_engine import call_in_bluesky_event_loop
from nslsii.ophyd_async.devices import Shutter, ShutterStatus
from ophyd_async.core import (
    Device,
    EnableDisable,
    StaticPathProvider,
    init_devices,
    set_mock_value,
)
from ophyd_async.epics.adcore import (
    ADBaseIO,
    NDFileHDF5IO,
    NDPluginBaseIO,
    NDPluginFileIO,
    NDProcessFilterCallbacks,
    NDProcessFilterType,
    NDProcessIO,
)

from hextools.devices.detectors.perkin_elmer import (
    PerkinElmerDetector,
    PerkinElmerDetectorMock,
)
from hextools.devices.mocks import (
    ArraySourceMock,
    PluginMock,
    ProcessPluginMock,
    TiffWriterMock,
    _get_mock,
    link_plugins,
)
from hextools.plans.xrd import dark_reference

_SIZE = 256


def _frame(value: float) -> np.ndarray:
    return np.full((4, 4), value, dtype=np.uint16)


@pytest.fixture
def proc(RE: RunEngine) -> NDProcessIO:
    with init_devices(mock=True):
        proc = NDProcessIO("PROC:", tiff_suffix="TIFF:")
    set_mock_value(proc.enable_callbacks, EnableDisable.ENABLE)
    return proc


async def test_the_filter_passes_on_the_average_of_every_n_frames(proc):
    sim = _get_mock(proc, ProcessPluginMock)
    await proc.enable_filter.set(True)
    await proc.num_filter.set(3)
    await proc.filter_type.set(NDProcessFilterType.AVERAGE)
    await proc.filter_callbacks.set(NDProcessFilterCallbacks.ARRAY_N_ONLY)
    await proc.auto_reset_filter.set(True)

    outputs = [await sim.process(_frame(v)) for v in (10, 20, 30, 40)]

    assert outputs[0] is None and outputs[1] is None
    assert outputs[2] is not None and np.all(outputs[2] == 20)
    # Reset after the third: the fourth starts the next average.
    assert outputs[3] is None
    assert await proc.num_filtered.get_value() == 1


async def test_a_saved_background_is_subtracted_once_enabled(proc):
    sim = _get_mock(proc, ProcessPluginMock)
    await proc.save_background.set(True)
    first = await sim.process(_frame(5))
    assert first is not None and np.all(first == 5)
    assert await proc.valid_background.get_value()
    assert not await proc.save_background.get_value()

    await proc.enable_background.set(True)
    subtracted = await sim.process(_frame(12))
    assert subtracted is not None and np.all(subtracted == 7)
    # Clipped at 0, as an unsigned frame can't go negative.
    clipped = await sim.process(_frame(2))
    assert clipped is not None and np.all(clipped == 0)


async def test_the_background_is_read_from_the_tiff_a_windows_ioc_would_see(
    proc, tmp_path: Path
):
    sim = _get_mock(proc, ProcessPluginMock)
    tifffile.imwrite(tmp_path / "dark.tiff", _frame(3))
    assert proc.tiff is not None
    # As dark_reference names it, for the Windows IOC.
    await proc.tiff.file_path.set(str(PureWindowsPath(tmp_path)))
    await proc.tiff.file_name.set("dark.tiff")

    await proc.read_background_tiff_seq.trigger()
    await proc.enable_background.set(True)

    assert await proc.valid_background.get_value()
    output = await sim.process(_frame(10))
    assert output is not None and np.all(output == 7)


class _Stage(Device):
    """A driver with two plugins, the second recording what it takes."""

    def __init__(self, name: str = "") -> None:
        self.driver = ADBaseIO("DRV:")
        self.middle = NDPluginBaseIO("MID:")
        self.end = NDPluginBaseIO("END:")
        super().__init__(name)


async def test_each_plugin_takes_frames_from_the_port_it_names(RE: RunEngine):
    with init_devices(mock=True):
        stage = _Stage()
    link_plugins(stage)
    driver = _get_mock(stage.driver, ArraySourceMock)
    middle = _get_mock(stage.middle, PluginMock)
    end = _get_mock(stage.end, PluginMock)
    taken: list[int] = []

    async def record(frame: np.ndarray) -> None:
        taken.append(int(frame[0, 0]))

    end.process = record  # type: ignore[method-assign]
    await middle.take_from(driver)
    await end.take_from(middle)

    assert [await mock.port() for mock in (driver, middle, end)] == [
        "S_DRV",
        "S_MIDDLE",
        "S_END",
    ]

    await driver.output(_frame(1))
    assert taken == [1]
    assert await stage.middle.array_counter.get_value() == 1

    # Disabled callbacks pass nothing on.
    await stage.middle.enable_callbacks.set(EnableDisable.DISABLE)
    await driver.output(_frame(2))
    assert taken == [1]

    # Pointed at the driver instead, as plans re-point plugins, it takes its frames.
    await end.take_from(driver)
    await driver.output(_frame(3))
    assert taken == [1, 3]


@pytest.mark.parametrize("auto_increment", [True, False])
async def test_a_tiff_writer_names_files_from_its_template(
    RE: RunEngine, tmp_path: Path, auto_increment: bool
):
    with init_devices(mock=True):
        writer = NDPluginFileIO("TIFF:")
    mock = _get_mock(writer, TiffWriterMock)
    # No trailing separator: the IOC adds one.
    await writer.file_path.set(str(tmp_path))
    await writer.file_name.set("dark")
    await writer.file_template.set("%s%s_%3.3d.tif")
    await writer.auto_increment.set(auto_increment)
    await writer.capture.set(True)

    for value in (1, 2):
        await mock.process(_frame(value))

    names = ["dark_000.tif", "dark_001.tif"] if auto_increment else ["dark_000.tif"]
    assert sorted(p.name for p in tmp_path.iterdir()) == names
    assert await writer.full_file_name.get_value() == str(tmp_path / names[-1])
    assert await writer.num_captured.get_value() == 2
    assert int(tifffile.imread(tmp_path / names[-1])[0, 0]) == 2


@pytest.fixture
def perkin_elmer(RE: RunEngine, static_path_provider: StaticPathProvider):
    with init_devices(mock=True):
        perkin_elmer = PerkinElmerDetector("PE:", static_path_provider)
    # Small, quick frames keep the simulation quick.
    for signal in (perkin_elmer.driver.array_size_x, perkin_elmer.driver.array_size_y):
        set_mock_value(signal, _SIZE)
    yield perkin_elmer

    async def stop():
        await perkin_elmer.driver.acquire.set(False)

    call_in_bluesky_event_loop(stop())


def _image(perkin_elmer) -> np.ndarray:
    mock = _get_mock(perkin_elmer, PerkinElmerDetectorMock)
    return call_in_bluesky_event_loop(mock.generate_image(perkin_elmer))


def test_beam_adds_rings_to_the_dark_offset(
    perkin_elmer, shutter_factory: Callable[[str], Shutter]
):
    shutter = shutter_factory("photon_shutter")
    mock = _get_mock(perkin_elmer, PerkinElmerDetectorMock)
    mock.set_shutters(shutter)
    set_mock_value(perkin_elmer.driver.acquire_time, 0.1)

    set_mock_value(shutter.status, ShutterStatus.CLOSED)
    dark = _image(perkin_elmer).astype(float)
    set_mock_value(shutter.status, ShutterStatus.OPEN)
    beam = _image(perkin_elmer).astype(float)

    assert dark.shape == (_SIZE, _SIZE)
    assert 4000 < np.median(dark) < 5000
    # The brightest ring is the strongest difference, far above the noise.
    assert (beam - dark).max() > 1000 > np.abs(np.median(beam - dark))


def test_dark_reference_averages_and_then_subtracts_the_dark(
    RE: RunEngine,
    perkin_elmer,
    shutter_factory: Callable[[str], Shutter],
    tmp_path: Path,
):
    photon_shutter = shutter_factory("photon_shutter")
    set_mock_value(photon_shutter.status, ShutterStatus.CLOSED)
    exposure = 0.01

    async def start():
        await perkin_elmer.driver.acquire_time.set(exposure)
        # Acquire's put completes when acquisition stops.
        perkin_elmer.driver.acquire.set(True, timeout=None)

    call_in_bluesky_event_loop(start())
    RE(
        dark_reference(
            perkin_elmer, exposure, 3, frames_to_wait=1, photon_shutter=photon_shutter
        )
    )

    proc = perkin_elmer.get_plugin("proc", NDProcessIO)

    async def state():
        return (
            await proc.valid_background.get_value(),
            await proc.enable_background.get_value(),
            await perkin_elmer.tiff.full_file_name.get_value(),
        )

    valid, enabled, dark_file = call_in_bluesky_event_loop(state())
    assert valid and enabled
    assert Path(dark_file).is_file()
    # The averaged dark, saved, is about the panel's offset.
    assert 4000 < np.median(tifffile.imread(dark_file)) < 5000

    # Later frames, still dark, are saved with it subtracted.
    RE(bp.count([perkin_elmer]))
    hdf = perkin_elmer.get_plugin("hdf", NDFileHDF5IO)
    path = call_in_bluesky_event_loop(hdf.full_file_name.get_value())
    with h5py.File(path) as f:
        frames = np.asarray(cast(h5py.Dataset, f["/entry/data/data"])[()])
    assert np.median(frames) < 50
