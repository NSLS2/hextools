"""PerkinElmer detector support for HEX beamline."""

import asyncio
from collections.abc import Sequence
from typing import Annotated as A
from typing import Any

import numpy as np
from ophyd_async.core import (
    DeviceMock,
    EnableDisable,
    PathProvider,
    SignalR,
    SignalRW,
    StrictEnum,
    TriggerableCommand,
    callback_on_mock_put,
    default_mock_class,
    set_mock_put_proceeds,
    set_mock_value,
)
from ophyd_async.epics.adcore import (
    ADBaseDataType,
    ADBaseIO,
    ADContAcqAcquireLogic,
    ADContAcqTriggerLogic,
    ADHDFDataLogic,
    ADImageMode,
    ADMultipartDataLogic,
    ADWriterFactory,
    AreaDetector,
    NDArrayDescription,
    NDCircularBuffIO,
    NDFileHDF5IO,
    NDPluginBaseIO,
    NDPluginFileIO,
    NDProcessIO,
)
from ophyd_async.epics.core import PvSuffix

from hextools.devices.mocks import (
    ArraySourceMock,
    PluginMock,
    ShutterSlitAwareDetectorMock,
    _get_mock,
    link_plugins,
)
from hextools.sim import PerkinElmerRenderer


class PerkinElmerTriggerMode(StrictEnum):
    """Trigger mode for ADPerkinElmer detector."""

    INTERNAL = "Internal"
    EXTERNAL = "External"
    FREE_RUNNING = "Free Running"
    SOFT_TRIGGER = "Soft Trigger"


class PerkinElmerSyncMode(StrictEnum):
    """Sync mode for ADPerkinElmer detector."""

    DDD_CLEAR = "DDD Clear"
    DDD_NO_CLEAR = "DDD No Clear"
    LINEWISE = "Linewise"
    FRAMEWISE = "Framewise"
    AUTO_TRIGGER = "AutoTrigger"


class PerkinElmerGain(StrictEnum):
    """Gain mode for ADPerkinElmer detector."""

    PF_0_25 = "0.25pF"
    PF_0_5 = "0.5pF"
    PF_1 = "1pF"
    PF_2 = "2pF"
    PF_4 = "4pF"
    PF_8 = "8pF"


class PerkinElmerIO(ADBaseIO):
    """Mirrors the interface provided by ADPerkinElmer/db/PerkinElmer.template."""

    trigger_mode: A[SignalRW[PerkinElmerTriggerMode], PvSuffix.rbv("TriggerMode")]

    corrections_directory: A[SignalRW[str], PvSuffix("PECorrectionsDir")]

    num_offset_frames: A[SignalRW[int], PvSuffix("PENumOffsetFrames")]
    offset_constant: A[SignalRW[int], PvSuffix("PEOffsetConstant")]
    offset_available: A[SignalR[bool], PvSuffix("PEOffsetAvailable")]
    use_offset: A[SignalRW[EnableDisable], PvSuffix("PEUseOffset")]
    gain: A[SignalRW[PerkinElmerGain], PvSuffix.rbv("PEGain")]

    gain_available: A[SignalR[bool], PvSuffix("PEGainAvailable")]
    acquire_gain: A[TriggerableCommand, PvSuffix("PEAcquireGain")]
    num_gain_frames: A[SignalRW[int], PvSuffix("PENumGainFrames")]
    use_gain: A[SignalRW[EnableDisable], PvSuffix("PEUseGain")]
    gain_file: A[SignalRW[str], PvSuffix("PEGainFile")]
    load_gain_file: A[TriggerableCommand, PvSuffix("PELoadGainFile")]

    use_pixel_correction: A[SignalRW[EnableDisable], PvSuffix("PEUsePixelCorrection")]
    bad_pixel_file: A[SignalRW[str], PvSuffix("PEPixelCorrectionFile")]
    load_bad_pixel_file: A[TriggerableCommand, PvSuffix("PELoadPixelCorrection")]

    skip_frames: A[SignalRW[EnableDisable], PvSuffix.rbv("PESkipFrames")]
    num_frames_to_skip: A[SignalRW[int], PvSuffix.rbv("PENumFramesToSkip")]
    num_frame_buffers: A[SignalRW[int], PvSuffix.rbv("PENumFrameBuffers")]
    sync_mode: A[SignalRW[PerkinElmerSyncMode], PvSuffix.rbv("PESyncMode")]


class PerkinElmerDetector(AreaDetector[PerkinElmerIO]):
    """Continuously acquiring ADPerkinElmer detector using a circular buffer plugin.

    :param prefix: EPICS PV prefix for the detector
    :param writer_factories: Factories for file writer plugins and their data logics
    :param driver_suffix: Suffix for the driver PV, defaults to "cam1:"
    :param cb_suffix: Suffix for the circular buffer plugin PV, defaults to "CB1:"
    :param proc_suffix: If provided, an NDProcessIO plugin is created at this suffix
    :param plugins: Additional areaDetector plugins to include
    :param config_sigs: Additional signals to include in configuration
    :param name: Name for the detector device
    """

    def __init__(
        self,
        prefix: str,
        path_provider: PathProvider,
        driver_suffix: str = "cam1:",
        cb_suffix: str = "CB1:",
        proc_suffix: str = "Proc1:",
        tiff_suffix: str = "TIFF1:",
        plugins: dict[str, NDPluginBaseIO] | None = None,
        config_sigs: Sequence[SignalR] = (),
        name: str = "",
    ) -> None:
        self._path_provider = path_provider
        driver = PerkinElmerIO(prefix + driver_suffix)
        cb_plugin = NDCircularBuffIO(prefix + cb_suffix)
        proc_plugin = NDProcessIO(prefix + proc_suffix, tiff_suffix="TIFF:")
        trans_plugin = NDPluginBaseIO(prefix + "Trans1:")
        tiff_plugin = NDPluginFileIO(prefix + tiff_suffix)

        self._array_description = NDArrayDescription(
            shape_signals=[
                driver.array_size_z,
                driver.array_size_y,
                driver.array_size_x,
            ],
            data_type_signal=driver.data_type,
            color_mode_signal=driver.color_mode,
        )

        super().__init__(
            driver,
            prefix,
            ADWriterFactory.hdf(path_provider, hinted=False),
            acquire_logic=ADContAcqAcquireLogic(driver, cb_plugin),
            trigger_logic=ADContAcqTriggerLogic(driver, cb_plugin, proc_plugin),
            plugins=(plugins or {})
            | {"cb": cb_plugin}
            | {"proc": proc_plugin}
            | {"trans": trans_plugin}
            | {"tiff": tiff_plugin},
            config_sigs=config_sigs,
            name=name,
        )

    def save_as_tiff(self) -> None:
        if self._data_logics and isinstance(self._data_logics[0], ADMultipartDataLogic):
            return
        sans_writer = self._data_logics[1:]
        self._data_logics = ()
        self.add_detector_logics(
            ADMultipartDataLogic(
                self._array_description,
                self._path_provider,
                self.get_plugin("tiff", NDPluginFileIO),
                ".tiff",
                "multipart/related;type=image/tiff",
                hinted=False,
            )
        )
        self.add_detector_logics(*sans_writer)

    def save_as_hdf(self) -> None:
        if self._data_logics and isinstance(self._data_logics[0], ADHDFDataLogic):
            return
        sans_writer = self._data_logics[1:]
        self._data_logics = ()
        self.add_detector_logics(
            ADHDFDataLogic(
                self._array_description,
                self._path_provider,
                self.get_plugin("hdf", NDFileHDF5IO),
                hinted=False,
            )
        )
        self.add_detector_logics(*sans_writer)


class PerkinElmerDetectorMock(ShutterSlitAwareDetectorMock[PerkinElmerDetector]):
    """Mock behaviour that simulates a Perkin Elmer's continuous acquisition.

    While ``acquire`` is set, the driver takes a frame every ``acquire_time``
    (see :class:`~hextools.sim.PerkinElmerRenderer`): the panel's dark offset,
    with diffraction rings while the shutters given to :meth:`set_shutters`
    are open, scaled by how far the slits given to :meth:`set_slits` let the
    beam through. Each frame goes through the plugins as the IOC's would, each
    taking its frames from the plugin its ``nd_array_port`` names:

    - The circular buffer passes on the ``post_count`` frames after its
      ``trigger_`` is set, while capturing, then clears ``trigger_``.
    - The process plugin filters and subtracts backgrounds; see
      :class:`~hextools.devices.mocks.ProcessPluginMock`.
    - The HDF5 and TIFF plugins save what they get while capturing.
    - A PVA plugin (:class:`NDPluginPvaIO`, as ``pva``) serves what the
      ``trans`` plugin gets as its ``image``, e.g. to live viewers.

    By default the circular buffer and ``trans`` take the driver's frames, the
    process plugin the circular buffer's, and the file writers the process
    plugin's. Each plugin is mocked by its class's default mock; see
    :class:`~hextools.devices.mocks.PluginMock`.
    """

    #: The panel's size, in pixels.
    size = (2048, 2048)
    #: The slit gaps, in mm, that let the whole beam through.
    full_beam = (0.5, 0.5)

    def __init__(self, name: str = "", parent: DeviceMock | None = None) -> None:
        super().__init__(name, parent)
        # Kept, so frames after the first reuse the panel's patterns.
        self._renderer = PerkinElmerRenderer()

    async def beam_fraction(self) -> float:
        """Return the fraction of the beam reaching the sample: 0 if shut out."""
        if not await self.shutters_open():
            return 0.0
        gaps = await self.slit_size()
        if gaps is None:
            return 1.0
        fractions = [
            np.clip(gap / full, 0, 1)
            for gap, full in zip(gaps, self.full_beam, strict=True)
        ]
        return float(np.prod(fractions))

    async def generate_image(self, device: PerkinElmerDetector) -> np.ndarray:
        """Return the frame ``device`` would take now."""
        driver = device.driver
        xsize, ysize = (
            await driver.array_size_x.get_value(),
            await driver.array_size_y.get_value(),
        )
        kwargs = {
            "xsize": xsize or self.size[1],
            "ysize": ysize or self.size[0],
            "exposure_time": await driver.acquire_time.get_value(),
            "beam": await self.beam_fraction(),
            "data_type": await driver.data_type.get_value(),
        }
        # A full frame takes a moment; don't hold up the event loop meanwhile.
        return await asyncio.to_thread(self._renderer.render, **kwargs)

    async def connect(self, device: PerkinElmerDetector) -> None:
        """Mock signals to simulate the detector and its plugins."""
        driver = device.driver
        ysize, xsize = self.size
        set_mock_value(driver.array_size_x, xsize)
        set_mock_value(driver.array_size_y, ysize)
        set_mock_value(driver.data_type, ADBaseDataType.UINT16)
        set_mock_value(driver.serial_number, "Mock Perkin Elmer")

        # The plugin chain: driver -> CB -> proc -> file writers, and
        # driver -> trans -> PVA, until the plans point trans at the CB. Each
        # plugin is already mocked by its class's default PluginMock.
        source = _get_mock(driver, ArraySourceMock)
        cb = _get_mock(device.get_plugin("cb", NDCircularBuffIO), PluginMock)
        proc = _get_mock(device.get_plugin("proc", NDProcessIO), PluginMock)
        trans = _get_mock(device.get_plugin("trans", NDPluginBaseIO), PluginMock)
        chain: list[tuple[PluginMock[Any], ArraySourceMock[Any]]] = [
            (cb, source),
            (proc, cb),
            (trans, source),
        ]
        for name, upstream in (("tiff", proc), ("hdf", proc), ("pva", trans)):
            try:
                plugin = device.get_plugin(name, NDPluginBaseIO)
            except (AttributeError, TypeError):
                continue
            chain.append((_get_mock(plugin, PluginMock), upstream))
            if isinstance(plugin, NDFileHDF5IO):
                set_mock_value(plugin.array_size0, ysize)
                set_mock_value(plugin.array_size1, xsize)
        link_plugins(device)

        # Writable ones are put, so their setpoints match their readbacks, as an
        # IOC's do (and plans restore setpoints).
        await asyncio.gather(
            driver.acquire_time.set(1.0),
            driver.acquire_period.set(1.0),
            # Continuously acquiring, as the real one always is.
            driver.image_mode.set(ADImageMode.CONTINUOUS),
            *(plugin.take_from(upstream) for plugin, upstream in chain),
        )

        # A Perkin Elmer's frame time is its exposure.
        def on_acquire_time(value: float) -> None:
            set_mock_value(driver.acquire_period, value)

        callback_on_mock_put(driver.acquire_time, on_acquire_time)

        async def acquire() -> None:
            try:
                while True:
                    acquire_time = await driver.acquire_time.get_value()
                    try:
                        frame, _ = await asyncio.gather(
                            self.generate_image(device), asyncio.sleep(acquire_time)
                        )
                    except RuntimeError as error:
                        # Python is exiting, with the acquisition still running.
                        if "after shutdown" in str(error):
                            return
                        raise
                    counter = await driver.array_counter.get_value()
                    set_mock_value(driver.array_counter, counter + 1)
                    await source.output(frame)
            finally:
                set_mock_value(driver.acquire, False)
                set_mock_put_proceeds(driver.acquire, True)

        acquisition: list[asyncio.Task] = []

        def on_acquire(value: bool) -> None:
            running = acquisition and not acquisition[-1].done()
            if value and not running:
                # Acquire is a busy record: its put completes when acquisition ends.
                set_mock_put_proceeds(driver.acquire, False)
                acquisition[:] = [asyncio.ensure_future(acquire())]
            elif not value and running:
                acquisition[-1].cancel()

        callback_on_mock_put(driver.acquire, on_acquire)


# Make every Perkin Elmer simulate its dark offset and diffraction in mock mode.
default_mock_class(PerkinElmerDetectorMock)(PerkinElmerDetector)
