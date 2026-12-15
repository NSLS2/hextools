"""Kinetix detector support for HEX beamline."""

import asyncio
from collections.abc import Mapping

import numpy as np
from ophyd_async.core import (
    DeviceMock,
    callback_on_mock_put,
    default_mock_class,
    set_mock_put_proceeds,
    set_mock_value,
)
from ophyd_async.epics.adcore import (
    ADBaseDataType,
    ADImageMode,
    ADWriterFactory,
    NDFileHDF5IO,
)
from ophyd_async.epics.adkinetix import KinetixDetector, KinetixTriggerMode

from hextools.devices.detectors.plugins import NDPluginPvaIO
from hextools.devices.mocks import (
    HDF5WriterMock,
    Position,
    ShutterSlitAwareDetectorMock,
    _get_mock,
    read_position,
)
from hextools.sim import AlignmentBallRenderer


class KinetixDetectorMock(ShutterSlitAwareDetectorMock[KinetixDetector]):
    """Mock behaviour that simulates Kinetix internal series acquisition.

    Each image is a radiograph of a tomography alignment ball (see
    :func:`~hextools.sim.generate_alignment_ball_img`), placed by the motors
    given to :meth:`attach_motors`, behind the shutters and slits given to
    :meth:`set_shutters` and :meth:`set_slits`. The HDF5 plugin saves it while
    capturing, as the IOC would, and a PVA plugin (:class:`NDPluginPvaIO`, as
    ``pva``) serves it as its ``image``, e.g. to live viewers.
    """

    #: Detector pixel size at the sample, in µm.
    pixel_size = 6.5
    #: The ball's diameter, in mm; None for a twentieth of the image.
    ball_diameter: float | None = None
    #: Where the ball is mounted on the rotation stage, off its axis, in mm:
    #: across and along the beam at rotation 0. Off-axis, so it traces an
    #: ellipse; None for along the beam by 40% of the image, so over a turn it
    #: sweeps most of its width.
    ball_offset: tuple[float, float] | None = None
    #: Seconds between frames beyond the exposure, as a Kinetix reads out.
    readout_time = 0.0001

    def __init__(self, name: str = "", parent: DeviceMock | None = None) -> None:
        super().__init__(name, parent)
        # Kept, so frames after the first reuse what doesn't change.
        self._renderer = AlignmentBallRenderer()
        self._positions: dict[str, Position] = dict.fromkeys(_GEOMETRY, 0.0)
        self._origins: dict[str, float] = dict.fromkeys(_GEOMETRY, 0.0)
        self._pitch_sign = 1

    def attach_motors(
        self,
        *,
        x: Position | None = None,
        y: Position | None = None,
        z: Position | None = None,
        axis_x: Position | None = None,
        pitch: Position | None = None,
        roll: Position | None = None,
        camera_rotation: Position | None = None,
        rotation: Position | None = None,
        pixel_size: float | None = None,
        pitch_sign: int | None = None,
        origins: Mapping[str, float] | None = None,
    ) -> None:
        """Place the ball from these motors, signals or fixed positions.

        Unset ones keep their previous source; at first, all are 0. See
        :func:`~hextools.sim.generate_alignment_ball_img` for the geometry:
        ``x``, ``y`` and ``z`` (mm) on the rotation stage, ``axis_x`` (mm) below
        it, the ``rotation`` (degrees) itself, and the axis ``pitch`` and
        ``roll`` (degrees). As HEX's stages do, a larger ``x`` or ``axis_x``
        moves the sample left in the image at rotation 0, and a larger ``z``
        left at 90 degrees; a larger ``y`` moves it up. ``camera_rotation``
        (degrees) turns the image, so
        the axis appears at ``roll + camera_rotation``. The camera sees a pitch
        ``p`` as an axis tilt of ``-pitch_sign * p``: ``pitch_sign`` is the
        sign of the pitch correction of the tilt it sees, which depends on which
        way it looks. ``pixel_size`` is the detector pixel size at the sample,
        in µm.

        ``origins`` are, by those names, the readings at which the ball (before
        its :attr:`ball_offset`) is on the beam center, the axis upright and the
        camera square to it; at a real beamline, the stages aren't at 0 then.
        Unnamed ones keep theirs. See :meth:`zero_at_current_positions`.
        """
        given = {
            "x": x,
            "y": y,
            "z": z,
            "axis_x": axis_x,
            "pitch": pitch,
            "roll": roll,
            "camera_rotation": camera_rotation,
            "rotation": rotation,
        }
        self._positions.update({k: v for k, v in given.items() if v is not None})
        if pixel_size is not None:
            self.pixel_size = pixel_size
        if pitch_sign is not None:
            self._pitch_sign = pitch_sign
        if origins is not None:
            _check_geometry_names(origins)
            self._origins.update(origins)

    async def zero_at_current_positions(
        self, misalignment: Mapping[str, float] | None = None
    ) -> None:
        """Set origins so the attached motors are now off by ``misalignment``.

        Every attached motor's origin, but the rotation's, becomes its current
        reading less its ``misalignment`` (0 if not given), so that's how far
        it is from centered and aligned. E.g. after the mocks are given a
        beamline's working positions: nearly, but not quite, aligned, to test
        the alignment against.
        """
        misalignment = misalignment or {}
        _check_geometry_names(misalignment)
        for key, source in self._positions.items():
            if key != "rotation" and not isinstance(source, int | float):
                reading = await read_position(source)
                self._origins[key] = reading - misalignment.get(key, 0.0)

    async def generate_image(self, device: KinetixDetector) -> np.ndarray:
        positions = {
            k: await read_position(v) - self._origins[k]
            for k, v in self._positions.items()
        }
        driver = device.driver
        xsize = await driver.array_size_x.get_value()
        ysize = await driver.array_size_y.get_value()
        offset_x, offset_z = self.ball_offset or (
            0.0,
            0.4 * min(xsize, ysize) * self.pixel_size / 1000,
        )
        # HEX's x2, z2 and x1 move the sample the other way to the image's
        # columns (see attach_motors); negating x and z together just turns the
        # ball's mount half a turn about the axis.
        kwargs = {
            "x": -positions["x"] + offset_x,
            "y": positions["y"],
            "pitch": -self._pitch_sign * positions["pitch"],
            "roll": positions["roll"] + positions["camera_rotation"],
            "rotation": positions["rotation"],
            "pixel_size": self.pixel_size,
            "shutter_open": await self.shutters_open(),
            "slit_size": await self.slit_size(),
            "z": -positions["z"] + offset_z,
            "axis_x": -positions["axis_x"],
            "xsize": xsize,
            "ysize": ysize,
            "ball_diameter": self.ball_diameter,
            "data_type": await driver.data_type.get_value(),
        }
        # A full frame takes a moment; don't hold up the event loop meanwhile.
        return await asyncio.to_thread(self._renderer.render, **kwargs)

    async def connect(self, device: KinetixDetector) -> None:
        """Mock signals to simulate Kinetix detector acquisition."""
        # Set default array sizes on driver
        set_mock_value(device.driver.array_size_x, 3200)
        set_mock_value(device.driver.array_size_y, 3200)
        set_mock_value(device.driver.data_type, ADBaseDataType.UINT16)

        # Set default array sizes on HDF plugin if present
        hdf: HDF5WriterMock | None
        try:
            hdf_io = device.get_plugin("hdf", NDFileHDF5IO)
            set_mock_value(hdf_io.array_size0, 3200)
            set_mock_value(hdf_io.array_size1, 3200)
            hdf = _get_mock(hdf_io, HDF5WriterMock)
        except (AttributeError, TypeError):
            hdf = None
        try:
            pva: NDPluginPvaIO | None = device.get_plugin("pva", NDPluginPvaIO)
        except (AttributeError, TypeError):
            pva = None

        # Set default signal values. Writable ones are put, so their setpoints
        # match their readbacks, as an IOC's do (and plans restore setpoints).
        await asyncio.gather(
            device.driver.acquire_time.set(1.0),
            device.driver.acquire_period.set(1.0001),
            device.driver.num_images.set(1),
            device.driver.trigger_mode.set(KinetixTriggerMode.INTERNAL),
        )
        set_mock_value(device.driver.serial_number, "Mock Kinetix")

        # The frame period follows the exposure, as a free-running Kinetix's
        # does: the exposure plus its readout.
        def _on_acquire_time_write(value: float) -> None:
            set_mock_value(device.driver.acquire_period, value + self.readout_time)

        callback_on_mock_put(device.driver.acquire_time, _on_acquire_time_write)

        # Simulate acquisition on acquire=True: one image in Single mode,
        # num_images in Multiple, and until acquire is set False in Continuous.
        async def _do_acquisition():
            driver = device.driver
            trigger_mode = await driver.trigger_mode.get_value()
            if trigger_mode != KinetixTriggerMode.INTERNAL:
                set_mock_put_proceeds(driver.acquire, True)
                return

            image_mode = await driver.image_mode.get_value()
            count: int | None  # None: until stopped
            if image_mode == ADImageMode.CONTINUOUS:
                count = None
            elif image_mode == ADImageMode.SINGLE:
                count = 1
            else:
                count = await driver.num_images.get_value()
            acquire_time = await driver.acquire_time.get_value()
            acquire_period = await driver.acquire_period.get_value()

            try:
                taken = 0
                while count is None or taken < count:
                    # The image is of the scene as the exposure starts.
                    frame, _ = await asyncio.gather(
                        self.generate_image(device), asyncio.sleep(acquire_time)
                    )
                    if hdf is not None:
                        await hdf.process(frame)
                    if pva is not None:
                        set_mock_value(pva.image, frame)
                    taken += 1
                    counter = await driver.array_counter.get_value()
                    set_mock_value(driver.array_counter, counter + 1)
                    if count is None or taken < count:
                        await asyncio.sleep(max(acquire_period - acquire_time, 0.0))
            finally:
                set_mock_value(driver.acquire, False)
                set_mock_put_proceeds(driver.acquire, True)

        acquisition: list[asyncio.Task] = []

        def _on_acquire_write(value: bool) -> None:
            running = acquisition and not acquisition[-1].done()
            if value and not running:
                set_mock_put_proceeds(device.driver.acquire, False)
                acquisition[:] = [asyncio.ensure_future(_do_acquisition())]
            elif not value and running:
                # Stopping, e.g. continuous acquisition: end after this put.
                acquisition[-1].cancel()

        callback_on_mock_put(device.driver.acquire, _on_acquire_write)


#: The positions that place the alignment ball.
_GEOMETRY = ("x", "y", "z", "axis_x", "pitch", "roll", "camera_rotation", "rotation")


def _check_geometry_names(values: Mapping[str, float]) -> None:
    unknown = sorted(set(values) - set(_GEOMETRY))
    if unknown:
        raise ValueError(f"No positions called {unknown}; expected some of {_GEOMETRY}")


# Make every Kinetix simulate alignment ball radiographs in mock mode.
default_mock_class(KinetixDetectorMock)(KinetixDetector)


def kinetix_factory(num: int, path_provider, name: str):
    """Create a KinetixDetector with HDF writer.

    Parameters
    ----------
    num : int
        The detector number.
    path_provider : PathProvider
        The path provider for the HDF writer.

    The detector also has its PVA plugin, as ``pva``, whose ``image`` is the
    NTNDArray PV live viewers show.
    name : str
        The name of the detector.

    Returns
    -------
    KinetixDetector
        The created Kinetix detector with HDF writer; mocked, it is a
        :class:`KinetixDetectorMock`.
    """
    prefix = f"XF:27ID1-BI{{Kinetix-Det:{num}}}"
    return KinetixDetector(
        prefix,
        ADWriterFactory.hdf(path_provider, hinted=False),
        proc_suffix="Proc1:",
        plugins={"pva": NDPluginPvaIO(prefix + "Pva1:")},
        name=name,
    )
