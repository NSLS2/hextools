"""Mock behaviour for HEX detectors that sees the beamline's shutters and slits.

:class:`ShutterSlitAwareDetectorMock` is the base for detector mocks whose images
depend on whether the shutters are open and how far the slits are open; the
images themselves come from :mod:`hextools.sim`.

:class:`ArraySourceMock`, the default mock of every driver, and
:class:`PluginMock` and its subclasses, the default mocks of the plugins, pass
frames along a mocked detector's plugin chain as the IOC would, each plugin
taking them from the port its ``nd_array_port`` names; :func:`link_plugins`
lets a detector's plugins find each other.

:func:`setup_mock_devices` wires up the mock beamline of the collection profile.
"""

import asyncio
import inspect
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
from bluesky.protocols import Locatable
from nslsii.ophyd_async.devices import Shutter, Slits
from ophyd_async.core import (
    AsyncStatus,
    Device,
    DeviceMock,
    EnableDisable,
    SignalR,
    StandardDetector,
    callback_on_mock_execute,
    callback_on_mock_put,
    default_mock_class,
    set_mock_value,
    walk_devices,
)
from ophyd_async.epics.adcore import (
    ADBaseDataType,
    ADBaseIO,
    AreaDetector,
    NDCircularBuffIO,
    NDFileHDF5IO,
    NDPluginBaseIO,
    NDPluginFileIO,
    NDProcessFilterCallbacks,
    NDProcessFilterType,
    NDProcessIO,
)

from hextools.sim import numpy_dtype

if TYPE_CHECKING:
    from hextools.devices.detectors.kinetix import KinetixDetector
    from hextools.devices.detectors.perkin_elmer import PerkinElmerDetector
    from hextools.devices.motors import SampleTower

logger = logging.getLogger(__name__)

DeviceMockT = TypeVar("DeviceMockT", bound=DeviceMock)
SourceT = TypeVar("SourceT", bound=ADBaseIO | NDPluginBaseIO)
PluginT = TypeVar("PluginT", bound=NDPluginBaseIO)
FileT = TypeVar("FileT", bound=NDPluginFileIO)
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
    :meth:`generate_image`.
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

    async def publish_image(self, device: DetectorT, frame: np.ndarray) -> None:
        """Serve ``frame`` to live viewers, as ``device``'s PVA plugin would.

        Nothing is served without a PVA plugin, as ``pva``.
        """
        pva = getattr(device, "pva", None)
        image = getattr(pva, "image", None)
        if isinstance(image, SignalR):
            set_mock_value(image, frame)

    async def publish_initial_image(self, device: DetectorT) -> None:
        """Serve the image ``device`` would take now, before any acquisition.

        So live viewers show the scene from the start rather than nothing.
        """
        await self.publish_image(device, await self.generate_image(device))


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


class ArraySourceMock(DeviceMock[SourceT]):
    """Mock of something that outputs areaDetector arrays on a port.

    The default mock of every driver (:class:`ADBaseIO`) and, through
    :class:`PluginMock`, plugin. Connected, it names its port with
    :func:`mock_port_name` unless ``port_name`` is already set.
    :meth:`output` passes a frame to every plugin it has been told about with
    :meth:`connect_to`, or
    :func:`link_plugins`; each takes it only if its ``nd_array_port`` names
    this one's port.
    """

    def __init__(self, name: str = "", parent: DeviceMock | None = None) -> None:
        super().__init__(name, parent)
        self._device: SourceT | None = None
        self._receivers: list[PluginMock[Any]] = []

    @property
    def device(self) -> SourceT:
        """The mocked driver or plugin, once connected."""
        if self._device is None:
            raise RuntimeError(f"Mock {self.name!r} is not connected")
        return self._device

    async def connect(self, device: SourceT) -> None:
        self._device = device
        if not await device.port_name.get_value():
            set_mock_value(device.port_name, mock_port_name(device))

    async def port(self) -> str:
        """Return the port this one outputs on."""
        return await self.device.port_name.get_value()

    def connect_to(self, *plugins: "PluginMock[Any]") -> None:
        """Offer this one's output to ``plugins``, which take it if they point here."""
        for plugin in plugins:
            if plugin is not self and plugin not in self._receivers:
                self._receivers.append(plugin)

    async def output(self, frame: np.ndarray) -> None:
        """Pass ``frame`` to every plugin taking this one's output."""
        port = await self.port()
        for plugin in self._receivers:
            await plugin.input(frame, port)


def mock_port_name(device: Device) -> str:
    """Return a port name for a mocked driver or plugin, like an IOC's.

    The initials of its top-level device's name, then the rest of its own name,
    in capitals with ``_`` between the parts: ``PE_PROC_TIFF`` for the
    ``perkin-elmer-proc-tiff`` of ``perkin-elmer``. A driver's ends in ``DRV``
    instead, e.g. ``PE_DRV``.
    """
    root = device
    while root.parent is not None:
        root = root.parent
    initials = "".join(part[0] for part in re.split(r"[-_]", root.name) if part)
    rest = device.name.removeprefix(root.name).lstrip("-_")
    if isinstance(device, ADBaseIO):
        rest = "_".join([*re.split(r"[-_]", rest)[:-1], "DRV"])
    return "_".join(filter(None, (initials, rest))).upper().replace("-", "_")


class PluginMock(ArraySourceMock[PluginT]):
    """Mock of an areaDetector plugin, passing frames along a detector's chain.

    The default mock of every plugin (:class:`NDPluginBaseIO`). It takes the
    frames output on the port its ``nd_array_port`` names, while its callbacks
    are enabled, counting them in ``array_counter``. Each goes through
    :meth:`process`, and whatever that returns is output to the plugins
    downstream. As is, it passes every frame on, as a plugin that changes
    nothing would; subclasses override :meth:`process`.
    """

    async def take_from(self, source: ArraySourceMock[Any]) -> None:
        """Take ``source``'s frames, with callbacks enabled, as the IOC is set up.

        Put, so the setpoints match the readbacks, as an IOC's do.
        """
        await asyncio.gather(
            self.device.nd_array_port.set(await source.port()),
            self.device.enable_callbacks.set(EnableDisable.ENABLE),
        )

    async def input(self, frame: np.ndarray, port: str) -> None:
        """Receive ``frame`` output on ``port``; process it if this plugin takes it."""
        plugin = self.device
        if await plugin.nd_array_port.get_value() != port:
            return
        if await plugin.enable_callbacks.get_value() != EnableDisable.ENABLE:
            return
        counter = await plugin.array_counter.get_value()
        set_mock_value(plugin.array_counter, counter + 1)
        processed = await self.process(frame)
        if processed is not None:
            await self.output(processed)

    async def process(self, frame: np.ndarray) -> np.ndarray | None:
        """Return what the plugin outputs for ``frame``; None for nothing."""
        return frame


def link_plugins(device: Device) -> None:
    """Let every driver and plugin of ``device`` output to each of its plugins.

    Each plugin then takes frames from whichever one its ``nd_array_port``
    names, even after it is pointed elsewhere. Those not mocked with an
    :class:`ArraySourceMock` are left out.
    """
    mocks = [
        mock
        for child in (device, *walk_devices(device).values())
        if isinstance(mock := child._mock, ArraySourceMock)  # noqa: SLF001
    ]
    plugins = [mock for mock in mocks if isinstance(mock, PluginMock)]
    for mock in mocks:
        mock.connect_to(*plugins)


class CircularBuffMock(PluginMock[NDCircularBuffIO]):
    """Mock of a circular buffer plugin, gating continuous acquisition.

    While capturing, setting ``trigger_`` passes on the next ``post_count``
    frames, then clears ``trigger_``. Clearing it, or stopping capture, passes
    no more.
    """

    def __init__(self, name: str = "", parent: DeviceMock | None = None) -> None:
        super().__init__(name, parent)
        self._frames_left = 0

    async def connect(self, device: NDCircularBuffIO) -> None:
        await super().connect(device)

        async def on_trigger(value: bool) -> None:
            self._frames_left = await device.post_count.get_value() if value else 0

        def on_capture(value: bool) -> None:
            if not value:
                self._frames_left = 0

        callback_on_mock_put(device.trigger_, on_trigger)
        callback_on_mock_put(device.capture, on_capture)

    async def process(self, frame: np.ndarray) -> np.ndarray | None:
        if self._frames_left <= 0 or not await self.device.capture.get_value():
            return None
        self._frames_left -= 1
        if self._frames_left == 0:
            set_mock_value(self.device.trigger_, False)
        return frame


class FileWriterMock(PluginMock[FileT]):
    """Mock of a file plugin, saving what it takes while capturing.

    Setting the path creates as many levels of directories as
    ``create_directory`` allows, and sets ``file_path_exists`` to whether the
    directory then exists. Starting capture resets ``num_captured``. Each frame
    it takes is saved with :meth:`write_frame`, which each file format's mock
    implements; it passes nothing on. :meth:`file_name_for` names files from
    ``file_template``, as the IOC does.
    """

    #: The template used while ``file_template`` is unset.
    default_template = ""

    async def connect(self, device: FileT) -> None:
        await super().connect(device)

        async def on_file_path(value: str) -> None:
            depth = await device.create_directory.get_value()
            exists = create_directories(Path(value), depth)
            set_mock_value(device.file_path_exists, exists)

        def on_capture(value: bool) -> None:
            # Each capture counts its frames from 0, as the IOC's does.
            if value:
                set_mock_value(device.num_captured, 0)

        callback_on_mock_put(device.file_path, on_file_path)
        callback_on_mock_put(device.capture, on_capture)

    async def process(self, frame: np.ndarray) -> None:
        if await self.directory() is not None:
            await self.write_frame(frame)

    async def write_frame(self, frame: np.ndarray) -> None:
        """Save ``frame`` as the IOC would; :meth:`saved` once it is."""
        raise NotImplementedError(f"{type(self).__name__} can't write frames")

    async def directory(self) -> Path | None:
        """Return the directory frames go to; None if not capturing, or missing.

        Nothing is saved if the directory doesn't exist, as the IOC couldn't.
        """
        writer = self.device
        if not await writer.capture.get_value():
            return None
        directory = Path(await writer.file_path.get_value())
        return directory if directory.is_dir() else None

    async def file_name_for(self, number: int) -> Path:
        """Return the file ``file_template`` names, for file number ``number``.

        Formatted as the IOC's ``sprintf(FileTemplate, FilePath, FileName,
        FileNumber)``, with a separator after the path if it has none, as the
        IOC adds.
        """
        writer = self.device
        path = await writer.file_path.get_value()
        if not path.endswith(("/", "\\")):
            path += "/"
        name = await writer.file_name.get_value()
        template = await writer.file_template.get_value() or self.default_template
        try:
            return Path(template % (path, name, number))
        except TypeError:  # A template without the number
            return Path(template % (path, name))

    async def saved(self, path: Path) -> None:
        """Count a frame saved to ``path``, as the IOC does."""
        writer = self.device
        set_mock_value(writer.full_file_name, str(path))
        captured = await writer.num_captured.get_value()
        set_mock_value(writer.num_captured, captured + 1)


class TiffWriterMock(FileWriterMock[NDPluginFileIO]):
    """Mock of a TIFF file plugin: one file per frame.

    The default mock of :class:`NDPluginFileIO`, which ophyd-async uses for
    TIFF plugins, and so far for every file plugin without a class of its own:
    a JPEG plugin's mock needs its own plugin class to tell it apart. With
    ``auto_increment``, each file takes the next file number.
    """

    default_template = "%s%s_%6.6d.tiff"

    async def write_frame(self, frame: np.ndarray) -> None:
        import tifffile

        writer = self.device
        number = await writer.file_number.get_value()
        path = await self.file_name_for(number)
        tifffile.imwrite(path, frame)
        if await writer.auto_increment.get_value():
            set_mock_value(writer.file_number, number + 1)
        await self.saved(path)


class HDF5WriterMock(FileWriterMock[NDFileHDF5IO]):
    """Mock of an HDF5 file plugin: frames appended to one file per capture.

    Each frame is appended to the ``/entry/data/data`` dataset.
    """

    default_template = "%s%s.h5"

    async def write_frame(self, frame: np.ndarray) -> None:
        # Imported here so detectors don't require h5py unless mocked.
        import h5py

        path = await self.file_name_for(await self.device.file_number.get_value())
        with h5py.File(path, "a") as f:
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
        await self.saved(path)


class ProcessPluginMock(PluginMock[NDProcessIO]):
    """Mock of an NDProcess plugin, processing frames as the IOC's would.

    It simulates:

    - Background subtraction: ``save_background`` saves the next frame as the
      background, and ``read_background_tiff_seq`` reads it from the TIFF file
      that the plugin's ``tiff`` file IO names. Either sets ``valid_background``,
      and while ``enable_background`` is set, the background is subtracted.
    - Offset and scale, while ``enable_offset_scale`` is set.
    - Filtering, while ``enable_filter`` is set: each ``filter_type`` combines
      up to ``num_filter`` frames, counted in ``num_filtered``. With
      ``filter_callbacks`` of ``Array N only``, only the ``num_filter``-th frame
      is passed on, and ``auto_reset_filter`` then starts over; ``reset_filter``
      starts over at any time.
    - ``data_type_out``, clipping to its range; ``Automatic`` keeps the input's.
    """

    def __init__(self, name: str = "", parent: DeviceMock | None = None) -> None:
        super().__init__(name, parent)
        self._background: np.ndarray | None = None
        self._save_next_background = False
        self._filter: np.ndarray | None = None
        self._count = 0

    async def connect(self, device: NDProcessIO) -> None:
        await super().connect(device)
        # As the IOC starts.
        set_mock_value(device.data_type_out, ADBaseDataType.AUTOMATIC)
        callback_on_mock_execute(device.reset_filter, self.reset_filter)
        callback_on_mock_execute(
            device.read_background_tiff_seq, self._read_background_tiff
        )

        def on_save_background(value: bool) -> None:
            self._save_next_background = bool(value)

        callback_on_mock_put(device.save_background, on_save_background)

    def reset_filter(self) -> None:
        """Start filtering over, as the plugin's ``ResetFilter`` does."""
        self._filter = None
        self._count = 0
        set_mock_value(self.device.num_filtered, 0)

    async def _read_background_tiff(self) -> None:
        tiff = self.device.tiff
        if tiff is None:
            return
        file_path, file_name = (
            await tiff.file_path.get_value(),
            await tiff.file_name.get_value(),
        )
        # Plans name it as the Windows IOC sees it: read it from here.
        path = Path(file_path.replace("\\", "/")) / file_name
        try:
            import tifffile

            self._background = np.asarray(tifffile.imread(path), dtype=np.float64)
        except Exception as error:
            logger.warning(
                "Mock %s couldn't read %s: %s", self.device.name, path, error
            )
            self._background = None
        set_mock_value(self.device.valid_background, self._background is not None)

    async def process(self, frame: np.ndarray) -> np.ndarray | None:
        plugin = self.device
        data = frame.astype(np.float64)
        if self._save_next_background:
            self._background = data.copy()
            self._save_next_background = False
            set_mock_value(plugin.save_background, False)
            set_mock_value(plugin.valid_background, True)
        if (
            await plugin.enable_background.get_value()
            and self._background is not None
            and self._background.shape == data.shape
        ):
            data -= self._background
        if await plugin.enable_offset_scale.get_value():
            offset, scale = (
                await plugin.offset.get_value(),
                await plugin.scale.get_value(),
            )
            data = (data + offset) * scale
        if await plugin.enable_filter.get_value():
            data = await self._filtered(data)
            if data is None:
                return None
        return _convert(data, frame.dtype, await plugin.data_type_out.get_value())

    async def _filtered(self, data: np.ndarray) -> np.ndarray | None:
        plugin = self.device
        num_filter = max(await plugin.num_filter.get_value(), 1)
        filter_type = await plugin.filter_type.get_value()
        previous = self._filter
        self._count = min(self._count + 1, num_filter)
        n = self._count
        if previous is None or filter_type == NDProcessFilterType.COPY_TO_FILTER:
            self._filter = data.copy()
        elif filter_type == NDProcessFilterType.SUM:
            self._filter = previous + data
        elif filter_type == NDProcessFilterType.DIFFERENCE:
            self._filter = data.copy()
        else:
            # Average and the recursive average: a running mean of the last n.
            self._filter = previous + (data - previous) / n
        if filter_type == NDProcessFilterType.DIFFERENCE:
            output = data - previous if previous is not None else np.zeros_like(data)
        elif filter_type == NDProcessFilterType.RECURSIVE_AVG_DIFFERENCE:
            output = data - self._filter
        else:
            output = self._filter.copy()
        set_mock_value(plugin.num_filtered, n)
        callbacks = await plugin.filter_callbacks.get_value()
        if callbacks == NDProcessFilterCallbacks.ARRAY_N_ONLY and n < num_filter:
            return None
        if n >= num_filter and await plugin.auto_reset_filter.get_value():
            self.reset_filter()
        return output


def _convert(
    data: np.ndarray, input_dtype: np.dtype, data_type: ADBaseDataType
) -> np.ndarray:
    """Convert ``data`` to ``data_type``, or ``input_dtype`` for ``Automatic``."""
    dtype = (
        input_dtype if data_type == ADBaseDataType.AUTOMATIC else numpy_dtype(data_type)
    )
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        data = np.clip(np.rint(data), info.min, info.max)
    return data.astype(dtype)


# The chain's mocks, by default, for every driver and plugin. Plugin classes
# without their own inherit their base's.
default_mock_class(ArraySourceMock)(ADBaseIO)
default_mock_class(PluginMock)(NDPluginBaseIO)
default_mock_class(CircularBuffMock)(NDCircularBuffIO)
default_mock_class(TiffWriterMock)(NDPluginFileIO)
default_mock_class(HDF5WriterMock)(NDFileHDF5IO)
default_mock_class(ProcessPluginMock)(NDProcessIO)


def setup_mock_devices(
    *,
    fe_shutter: Shutter,
    photon_shutter: Shutter,
    beam_slits: Sequence[Slits],
    sample_tower: "SampleTower",
    kinetixes: Sequence["KinetixDetector"],
    double_obj_camera_rotation: Position,
    wide_fov_camera_rotation: Position,
    perkin_elmer: "PerkinElmerDetector",
) -> None:
    """Make the mock beamline behave like the real one, from the session's prompt.

    Call it once the devices are connected in mock mode, with the RunEngine's
    event loop running and the devices in the IPython namespace:

    1. The devices start from the beamline's most recent settings snapshot
       (see :func:`~hextools.plans.settings.set_mock_settings`).
    2. The Kinetixes, 1 to 4, image an alignment ball on ``sample_tower``,
       through both shutters and ``beam_slits``, at each one's optics: pixel
       size, camera rotation, and the sign of the pitch correction of the axis
       tilt it sees. The snapshot's positions leave the ball a little off
       center and misaligned, for the alignment to find.
    3. The Perkin Elmer sees diffraction through both shutters and
       ``beam_slits``, and acquires continuously, as the real one always does.
    4. Every Kinetix and the Perkin Elmer publish an image of their scene, so
       live viewers show it before anything is acquired.
    """
    from bluesky.run_engine import call_in_bluesky_event_loop

    from hextools.devices.detectors.kinetix import KinetixDetectorMock
    from hextools.plans.settings import set_mock_settings

    try:
        set_mock_settings()
    except Exception:
        logger.exception("Could not apply the most recent settings snapshot")

    configure_mock_shutter_behavior(
        [*kinetixes, perkin_elmer], fe_shutter, photon_shutter, slits=beam_slits
    )

    # Pixel size at the sample (um), camera rotation, and pitch sign of each.
    optics: list[tuple[float, Position, int]] = [
        (0.65, double_obj_camera_rotation, 1),
        (6.5, 0.0, 1),
        (6.5, wide_fov_camera_rotation, -1),
        (6.5, 0.0, 1),
    ]
    for kinetix, (pixel_size, camera_rotation, pitch_sign) in zip(
        kinetixes, optics, strict=True
    ):
        mock = _get_mock(kinetix, KinetixDetectorMock)
        mock.attach_motors(
            x=sample_tower.x2,
            y=sample_tower.y,
            z=sample_tower.z2,
            axis_x=sample_tower.x1,
            pitch=sample_tower.pitch,
            roll=sample_tower.roll,
            camera_rotation=camera_rotation,
            rotation=sample_tower.ry2,
            pixel_size=pixel_size,
            pitch_sign=pitch_sign,
        )
        call_in_bluesky_event_loop(
            mock.zero_at_current_positions(
                {"axis_x": 0.12, "y": -0.05, "pitch": 0.5, "roll": -0.3}
            )
        )

    # Live viewers show each detector's scene before it acquires anything.
    async def publish_initial_images() -> None:
        await asyncio.gather(
            *(
                _get_mock(detector, ShutterSlitAwareDetectorMock).publish_initial_image(
                    detector
                )
                for detector in (*kinetixes, perkin_elmer)
            )
        )

    call_in_bluesky_event_loop(publish_initial_images())
    _start_acquiring(perkin_elmer)


# Puts left running, e.g. to a busy record, kept until done: the event loop
# only holds tasks weakly.
_RUNNING_PUTS: set[AsyncStatus] = set()


def _start_acquiring(detector: AreaDetector) -> None:
    """Start ``detector``'s driver acquiring, without waiting for it to stop."""
    from bluesky.run_engine import call_in_bluesky_event_loop

    driver = detector.driver

    async def start() -> AsyncStatus:
        # Acquire's put completes only when acquisition stops: don't time out.
        return driver.acquire.set(True, timeout=None)

    status = call_in_bluesky_event_loop(start())
    _RUNNING_PUTS.add(status)
    status.add_callback(_RUNNING_PUTS.discard)
