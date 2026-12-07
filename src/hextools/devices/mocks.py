"""Mock behaviour for HEX detectors that sees the beamline's shutters and slits.

:class:`ShutterSlitAwareDetectorMock` is the base for detector mocks whose images
depend on whether the shutters are open and how far the slits are open; the
images themselves come from :mod:`hextools.sim`.
"""

import inspect
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
from bluesky.protocols import Locatable
from nslsii.ophyd_async.devices import Shutter, Slits
from ophyd_async.core import (
    Device,
    DeviceMock,
    SignalR,
    StandardDetector,
    callback_on_mock_put,
    set_mock_value,
)
from ophyd_async.epics.adcore import NDFileHDF5IO, NDPluginFileIO

DeviceMockT = TypeVar("DeviceMockT", bound=DeviceMock)
DetectorT = TypeVar("DetectorT", bound=StandardDetector)

#: A motor or signal to read a position from, or a fixed position.
Position = Locatable | SignalR | float


async def read_position(source: Position) -> float:
    """Return the readback of a motor, the value of a signal, or a fixed number."""
    if isinstance(source, int | float):
        return float(source)
    if isinstance(source, SignalR):
        return float(await source.get_value())
    location: Any = source.locate()
    if inspect.isawaitable(location):  # ophyd-async; ophyd's is synchronous
        location = await location
    return float(location["readback"])


class ShutterSlitAwareDetectorMock(DeviceMock[DetectorT], ABC):
    """A detector mock whose images depend on the shutters and slits.

    Give it the shutters in the beam with :meth:`set_shutters`, and the slits
    defining the beam with :meth:`set_slits`; subclasses make each image with
    :meth:`generate_image`. :meth:`mock_file_writer` makes a file plugin create
    its directories as the IOC would, and :meth:`write_frame` saves an image.
    """

    def __init__(self, name: str = "", parent: DeviceMock | None = None) -> None:
        super().__init__(name, parent)
        self._shutters: tuple[Shutter, ...] = ()
        self._slits: tuple[Slits, ...] = ()

    def set_shutters(self, *shutters: Shutter) -> None:
        """Only let beam reach the detector while all of ``shutters`` are open."""
        self._shutters = shutters

    def set_slits(self, *slits: Slits) -> None:
        """Limit the beam to the window of every set of ``slits``; none for none."""
        self._slits = slits

    async def shutters_open(self) -> bool:
        """Return whether every shutter given is open; True with none given."""
        for shutter in self._shutters:
            if not await shutter.is_open.get_value():
                return False
        return True

    async def slit_size(self) -> tuple[float, float] | None:
        """Return the beam window's width and height, or None without slits.

        Every set of slits is centered on the beam, so the window is the
        narrowest gap each way.
        """
        if not self._slits:
            return None
        widths = [await read_position(s.horizontal_gap) for s in self._slits]
        heights = [await read_position(s.vertical_gap) for s in self._slits]
        return min(widths), min(heights)

    @abstractmethod
    async def generate_image(self, device: DetectorT) -> np.ndarray:
        """Return the image ``device`` would take now."""

    @staticmethod
    def mock_file_writer(writer: NDPluginFileIO) -> None:
        """Make ``writer``'s file path and capture behave as the IOC's would.

        Setting the path creates as many levels of directories as
        ``create_directory`` allows, and sets ``file_path_exists`` to whether
        the directory then exists. Starting capture resets ``num_captured``.
        """

        async def on_file_path(value: str) -> None:
            depth = await writer.create_directory.get_value()
            exists = create_directories(Path(value), depth)
            set_mock_value(writer.file_path_exists, exists)

        def on_capture(value: bool) -> None:
            # Each capture counts its frames from 0, as the IOC's does.
            if value:
                set_mock_value(writer.num_captured, 0)

        callback_on_mock_put(writer.file_path, on_file_path)
        callback_on_mock_put(writer.capture, on_capture)

    @staticmethod
    async def write_frame(writer: NDPluginFileIO, frame: np.ndarray) -> None:
        """Save ``frame`` as ``writer``'s IOC would, if it is capturing.

        Appended to ``<file_path><file_name>.h5`` at ``/entry/data/data`` for an
        HDF5 plugin, else as ``<file_path><file_name>_NNNNNN.tiff``; either way
        counted in ``num_captured``. Nothing is saved if the directory doesn't
        exist, as the IOC couldn't.
        """
        if not await writer.capture.get_value():
            return
        directory = Path(await writer.file_path.get_value())
        if not directory.is_dir():
            return
        file_name = await writer.file_name.get_value()
        if isinstance(writer, NDFileHDF5IO):
            # Imported here so detectors don't require h5py unless mocked.
            import h5py

            with h5py.File(directory / f"{file_name}.h5", "a") as f:
                if "/entry/data/data" in f:
                    dataset = cast(h5py.Dataset, f["/entry/data/data"])
                    dataset.resize(dataset.shape[0] + 1, axis=0)
                    dataset[-1] = frame
                else:
                    f.create_dataset(
                        "/entry/data/data",
                        data=frame[np.newaxis],
                        maxshape=(None, *frame.shape),
                        chunks=(1, *frame.shape),
                    )
        else:
            import tifffile

            file_number = await writer.file_number.get_value()
            tifffile.imwrite(directory / f"{file_name}_{file_number:06d}.tiff", frame)
            set_mock_value(writer.file_number, file_number + 1)
        captured = await writer.num_captured.get_value()
        set_mock_value(writer.num_captured, captured + 1)


def create_directories(path: Path, depth: int) -> bool:
    """Create ``path``'s directories as areaDetector's ``CreateDirectory`` allows.

    ``depth`` 0 creates none; a positive one is how many levels, from the root,
    must already exist, the rest being created; a negative one is how many of
    the last levels may be created. Returns whether ``path`` then exists.
    """
    if path.is_dir():
        return True
    if depth == 0:
        return False
    # Shallowest first: /a, /a/b, /a/b/c for /a/b/c.
    levels = [*reversed(path.parents), path][1:]
    must_exist = depth if depth > 0 else len(levels) + depth
    must_exist = min(max(must_exist, 0), len(levels))
    if must_exist and not levels[must_exist - 1].is_dir():
        return False
    try:
        for level in levels[must_exist:]:
            level.mkdir(exist_ok=True)
    except OSError:
        return False
    return path.is_dir()


def _get_mock(device: Device, mock_cls: type[DeviceMockT]) -> DeviceMockT:
    """Return the mock device corresponding to the given device."""
    if not isinstance(device._mock, mock_cls):  # noqa: SLF001
        raise TypeError(f"Device mock is not of type {mock_cls}")
    return device._mock  # noqa: SLF001


def configure_mock_shutter_behavior(
    detectors: Sequence[StandardDetector],
    fe_shutter: Shutter,
    photon_shutter: Shutter,
    slits: Sequence[Slits] = (),
) -> None:
    """Make mocked ``detectors`` see beam only through both shutters and ``slits``.

    Raises
    ------
    TypeError
        If a detector isn't mocked with a :class:`ShutterSlitAwareDetectorMock`.
    """
    for detector in detectors:
        mock = _get_mock(detector, ShutterSlitAwareDetectorMock)
        mock.set_shutters(fe_shutter, photon_shutter)
        mock.set_slits(*slits)
