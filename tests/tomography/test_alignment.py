import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from bluesky import Msg, RunEngine
from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp
from bluesky.run_engine import RunEngineResult
from nslsii.ophyd_async.devices import Shutter, ShutterStatus
from ophyd_async.core import (
    StaticPathProvider,
    UUIDFilenameProvider,
    callback_on_mock_execute,
    init_devices,
    set_mock_value,
)
from ophyd_async.epics.adkinetix import KinetixDetector
from ophyd_async.epics.motor import Motor as AsyncEpicsMotor
from pytest_mock import MockerFixture

from hextools.devices.motors import RotationMotor
from hextools.plans.tomography.alignment import (
    AlignmentResult,
    TomoAlignMethod,
    align_rotation_axis,
    ensure_run_is_valid,
    fit_points_to_ellipse,
    flatfield_from_projections,
    identify_sign_tilt_angle,
    tomo_0_180_images,
    tomo_alignment_scan,
)


@pytest.mark.parametrize(
    "x, y, expected_sign",
    [
        # Horizontal arc curving below -> positive sign
        (
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            np.array([0.0, -1.0, -2.0, -1.0, 0.0]),
            1,
        ),
        # Horizontal arc curving above -> negative sign
        (
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            np.array([0.0, 1.0, 2.0, 1.0, 0.0]),
            -1,
        ),
        # Tilted line with points sagging below -> positive sign
        (
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            np.array([0.0, 0.0, 0.0, 1.5, 2.0]),
            1,
        ),
        # Tilted line with points bulging above -> negative sign
        (
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            np.array([0.0, 1.0, 2.0, 2.5, 2.0]),
            -1,
        ),
        # Upper semicircle -> negative sign
        (
            np.cos(np.linspace(0, np.pi, 7)),
            np.sin(np.linspace(0, np.pi, 7)),
            -1,
        ),
        # Lower semicircle -> positive sign
        (
            np.cos(np.linspace(0, np.pi, 7)),
            -np.sin(np.linspace(0, np.pi, 7)),
            1,
        ),
    ],
)
def test_identify_sign_tilt_angle(x, y, expected_sign):
    assert identify_sign_tilt_angle(x, y) == expected_sign


@pytest.mark.parametrize(
    (
        "available_streams",
        "det_names",
        "motor_name",
        "proj_stream",
        "ff_stream",
        "expected_valid",
        "expected_msg",
    ),
    [
        (
            {},
            ["det"],
            "motor",
            "primary",
            None,
            False,
            "Stream 'primary' not found in the run",
        ),
        (
            {"primary": ["motor"]},
            ["det"],
            "motor",
            "primary",
            None,
            False,
            "Detector 'det' not found in the stream",
        ),
        (
            {"primary": ["det"]},
            ["det"],
            "motor",
            "primary",
            None,
            False,
            "Motor 'motor' not found in the stream",
        ),
        (
            {"primary": ["det", "motor"]},
            ["det"],
            "motor",
            "primary",
            "ff",
            False,
            "Stream 'ff' not found in the run",
        ),
        (
            {"primary": ["det", "motor"]},
            ["det"],
            "motor",
            "primary",
            None,
            True,
            "Detector 'det' not found in the stream",
        ),
        (
            {"primary": ["det", "motor"], "ff": ["det"]},
            ["det"],
            "motor",
            "primary",
            "ff",
            True,
            "Detector 'det' not found in the stream",
        ),
    ],
)
def test_ensure_run_is_valid(
    mocker: MockerFixture,
    available_streams: dict[str, list[str]],
    det_names: list[str],
    motor_name: str,
    proj_stream: str,
    ff_stream: str,
    expected_valid: bool,
    expected_msg: str,
):

    mock_run = mocker.MagicMock()
    mock_run.__getitem__.side_effect = available_streams.__getitem__
    mock_run.get.side_effect = available_streams.get
    mock_run.__contains__.side_effect = available_streams.__contains__
    mock_run.keys.side_effect = available_streams.keys

    if not expected_valid:
        with pytest.raises(KeyError, match=expected_msg):
            ensure_run_is_valid(
                mock_run,
                det_names,
                motor_name,
                proj_stream=proj_stream,
                ff_stream=ff_stream,
            )
    else:
        ensure_run_is_valid(
            mock_run,
            det_names,
            motor_name,
            proj_stream=proj_stream,
            ff_stream=ff_stream,
        )


# @pytest.mark.parametrize(
#     ("input_image", "size_threshold", "expected_output"),
#     [
#         # All-zero image returns all-zero
#         (
#             np.zeros((50, 50), dtype=bool),
#             100,
#             np.zeros((50, 50), dtype=bool),
#         ),
#         # Single large blob in center survives cleaning
#         (
#             np.pad(
#                 np.ones((30, 30), dtype=bool),
#                 pad_width=10,
#                 constant_values=False,
#             ),
#             100,
#             np.pad(
#                 np.ones((30, 30), dtype=bool),
#                 pad_width=10,
#                 constant_values=False,
#             ),
#         ),
#         # Small object below threshold is removed
#         (
#             np.pad(
#                 np.ones((3, 3), dtype=bool),
#                 pad_width=10,
#                 constant_values=False,
#             ),
#             100,
#             np.zeros((23, 23), dtype=bool),
#         ),
#         # Object touching border is removed
#         (
#             np.pad(
#                 np.ones((20, 20), dtype=bool),
#                 pad_width=((0, 10), (10, 10)),
#                 constant_values=False,
#             ),
#             10,
#             np.zeros((30, 40), dtype=bool),
#         ),
#     ],
# )
# def test_clean_image(input_image, size_threshold: int, expected_output: BinaryImage):
#     result = clean_image(input_image, size_threshold=size_threshold)
#     np.testing.assert_array_equal(result, expected_output)


# @pytest.mark.parametrize(
#     ("width", "height", "left", "right", "top", "bottom"),
#     [
#         (100, 100, 10, 10, 10, 10),
#         (1000, 2000, 0, 0, 500, 500),
#         (200, 200, 99, 0, 0, 99),
#     ],
# )
# def test_check_crop_values_valid(width, height, left, right, top, bottom):
#     assert check_crop_values_valid(width, height, left, right, top, bottom)


# @pytest.mark.parametrize(
#     ("width", "height", "left", "right", "top", "bottom", "match"),
#     [
#         (100, 100, -1, 0, 0, 0, "non-negative"),
#         (100, 100, 0, -5, 0, 0, "non-negative"),
#         (100, 100, 0, 0, -1, 0, "non-negative"),
#         (100, 100, 0, 0, 0, -1, "non-negative"),
#         (100, 100, 50, 50, 0, 0, "less than the projection width"),
#         (100, 100, 0, 0, 60, 50, "less than the projection height"),
#     ],
# )
# def test_check_crop_values_invalid(width, height, left, right, top, bottom, match):
#     with pytest.raises(ValueError, match=match):
#         check_crop_values_valid(width, height, left, right, top, bottom)


@pytest.mark.parametrize(
    ("x", "y", "expected_error_msg"),
    [
        # Mismatched lengths
        (np.array([1.0, 2.0]), np.array([1.0]), "same length"),
        # Collinear points -> denom == 0 (parabola/degenerate conic)
        (np.linspace(-5, 5, 20), np.linspace(-5, 5, 20), "Can't fit to an ellipse"),
        # Hyperbola branch -> a_term < 0
        (
            np.cosh(np.linspace(-2, 2, 50)),
            np.sinh(np.linspace(-2, 2, 50)),
            "Can't fit to an ellipse",
        ),
        # Opposite hyperbola orientation -> b_term < 0
        (
            np.sinh(np.linspace(-2, 2, 50)),
            np.cosh(np.linspace(-2, 2, 50)),
            "Can't fit to an ellipse",
        ),
    ],
)
def test_fit_points_to_ellipse_invalid(x, y, expected_error_msg):
    with pytest.raises(ValueError, match=expected_error_msg):
        fit_points_to_ellipse(x, y)


def test_fit_points_to_ellipse_on_circle():
    theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    x = 10.0 * np.cos(theta) + 50.0
    y = 10.0 * np.sin(theta) + 50.0
    roll_angle, a_major, b_minor, xc, yc = fit_points_to_ellipse(x, y)
    np.testing.assert_allclose(xc, 50.0, atol=0.1)
    np.testing.assert_allclose(yc, 50.0, atol=0.1)
    np.testing.assert_allclose(a_major, b_minor, atol=0.5)


def test_fit_points_to_ellipse_on_known_ellipse():
    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    a, b = 20.0, 10.0
    x = a * np.cos(theta)
    y = b * np.sin(theta)
    roll_angle, a_major, b_minor, xc, yc = fit_points_to_ellipse(x, y)
    np.testing.assert_allclose(a_major, 2 * a, atol=0.5)
    np.testing.assert_allclose(b_minor, 2 * b, atol=0.5)
    np.testing.assert_allclose(xc, 0.0, atol=0.1)
    np.testing.assert_allclose(yc, 0.0, atol=0.1)


def test_identify_sign_tilt_angle_parabolas():
    # Downward-opening parabola: points bulge above the chord -> negative sign
    x = np.array([-2, -1, 0, 1, 2])
    y = -(x**2)
    sign = identify_sign_tilt_angle(x, y)
    assert sign == -1

    # Upward-opening parabola: points sag below the chord -> positive sign
    y = x**2
    sign = identify_sign_tilt_angle(x, y)
    assert sign == 1


@pytest.fixture
def shutter_factory() -> Callable[[str], Shutter]:
    def _factory(name: str) -> Shutter:
        with init_devices(mock=True):
            shutter = Shutter(name, name=name)
        callback_on_mock_execute(
            shutter.open_cmd,
            lambda: set_mock_value(shutter.status, ShutterStatus.OPEN),
        )
        callback_on_mock_execute(
            shutter.close_cmd,
            lambda: set_mock_value(shutter.status, ShutterStatus.CLOSED),
        )
        set_mock_value(shutter.status, ShutterStatus.CLOSED)
        return shutter

    return _factory


@pytest.fixture
def two_shutters(shutter_factory: Callable[[str], Shutter]) -> tuple[Shutter, Shutter]:
    fe_shutter = shutter_factory("front_end_shutter")
    photon_shutter = shutter_factory("photon_shutter")
    return fe_shutter, photon_shutter


@pytest.fixture
def motors() -> tuple[RotationMotor, AsyncEpicsMotor]:
    with init_devices(mock=True):
        rotation_motor = RotationMotor("ROT")
        sample_stage_x = AsyncEpicsMotor("X")
    for motor in (rotation_motor, sample_stage_x):
        set_mock_value(motor.velocity, 10000)
        set_mock_value(motor.acceleration_time, 0.0001)
    return rotation_motor, sample_stage_x


@pytest.fixture
def static_path_provider(tmp_path: Path) -> StaticPathProvider:
    return StaticPathProvider(UUIDFilenameProvider(), tmp_path)


async def test_tomo_alignment_scan_fails_if_fe_shutter_closed(
    RE: RunEngine,
    kinetix_det_factory: Callable[[int], KinetixDetector],
    two_shutters: tuple[Shutter, Shutter],
    motors: tuple[RotationMotor, AsyncEpicsMotor],
):

    fe_shutter, photon_shutter = two_shutters
    rotation_motor, _ = motors
    assert all(
        status is ShutterStatus.CLOSED
        for status in await asyncio.gather(
            fe_shutter.status.get_value(), photon_shutter.status.get_value()
        )
    )

    with pytest.raises(
        ValueError,
        match=f"Shutter {fe_shutter.name} is closed, but the desired state is open",
    ):
        RE(
            tomo_alignment_scan(
                kinetix_det_factory(1),
                0.1,
                fe_shutter=fe_shutter,
                photon_shutter=photon_shutter,
                rot_motor=rotation_motor,
            )
        )


@pytest.mark.parametrize(
    ("exposure_time", "num_projections", "init_angle", "stop_angle"),
    [
        (0.1, 37, 0.0, 360.0),
        (0.4, 11, 0.0, 360.0),
        (1.0, 21, -50.0, 50.0),
    ],
)
async def test_tomo_alignment_scan(
    RE: RunEngine,
    kinetix_det_factory: Callable[[int], KinetixDetector],
    two_shutters: tuple[Shutter, Shutter],
    motors: tuple[RotationMotor, AsyncEpicsMotor],
    exposure_time: float,
    num_projections: int,
    init_angle: float,
    stop_angle: float,
):
    rotation_motor, _ = motors
    fe_shutter, photon_shutter = two_shutters
    ktx1 = kinetix_det_factory(1)
    RE(bps.mv(fe_shutter, True))

    set_mock_value(rotation_motor.max_velocity, 10000)
    # A real stage never sits at zero velocity, and the restore reads the setpoint.
    await rotation_motor.velocity.set(10)
    initial_velocity = await rotation_motor.velocity.get_value()
    initial_position = await rotation_motor.user_readback.get_value()
    initial_acquire_time = await ktx1.driver.acquire_time.get_value()
    assert await photon_shutter.status.get_value() is ShutterStatus.CLOSED

    docs: dict[str, list[dict[str, Any]]] = {}

    def cache_docs(name: str, doc: dict[str, Any]):
        docs.setdefault(name, []).append(doc)

    messages: list[Msg] = []
    RE.msg_hook = messages.append  # type: ignore

    runs: RunEngineResult = RE(
        # the shutter settle sleeps are only for hardware
        bpp.msg_mutator(
            tomo_alignment_scan(
                ktx1,
                exposure_time,
                num_projections=num_projections,
                init_angle=init_angle,
                stop_angle=stop_angle,
                fe_shutter=fe_shutter,
                photon_shutter=photon_shutter,
                rot_motor=rotation_motor,
            ),
            lambda msg: msg._replace(args=(0,)) if msg.command == "sleep" else msg,
        ),
        cache_docs,  # type: ignore
    )  # type: ignore

    # One run with only a primary stream: one event per projection.
    assert len(runs.run_start_uids) == 1
    for doc_type in ["start", "stop"]:
        assert len(docs[doc_type]) == 1
    assert [d["name"] for d in docs["descriptor"]] == ["primary"]
    assert len(docs["event"]) == num_projections
    assert docs["start"][0]["plan_name"] == "tomo_alignment_scan"

    # Before the run: max velocity, exposure settings and one image per trigger.
    open_run = next(i for i, msg in enumerate(messages) if msg.command == "open_run")
    setup = {
        msg.obj: msg.args[0] for msg in messages[:open_run] if msg.command == "set"
    }
    assert setup[rotation_motor.velocity] == 10000
    assert setup[ktx1.driver.acquire_time] == exposure_time
    assert setup[ktx1.driver.num_images] == 1
    first_rotation = next(
        msg
        for msg in messages[open_run:]
        if msg.command == "set" and msg.obj == rotation_motor
    )
    assert first_rotation.args == np.float64(init_angle)

    # Afterwards: photon shutter closed, motor and detector settings restored.
    assert await photon_shutter.status.get_value() is ShutterStatus.CLOSED
    assert await rotation_motor.velocity.get_value() == initial_velocity
    assert await rotation_motor.user_readback.get_value() == initial_position
    assert await ktx1.driver.acquire_time.get_value() == initial_acquire_time
    # The stage returns at full speed, and only then slows back down.
    close_run = next(i for i, msg in enumerate(messages) if msg.command == "close_run")
    restores = [
        msg.obj
        for msg in messages[close_run:]
        if msg.command == "set" and msg.obj in (rotation_motor, rotation_motor.velocity)
    ]
    assert restores == [rotation_motor, rotation_motor.velocity]


@pytest.mark.parametrize("photon_open", [False, True])
async def test_tomo_0_180_images_leaves_the_photon_shutter_as_found(
    RE: RunEngine,
    kinetix_det_factory: Callable[[int], KinetixDetector],
    two_shutters: tuple[Shutter, Shutter],
    motors: tuple[RotationMotor, AsyncEpicsMotor],
    photon_open: bool,
):
    rotation_motor, _ = motors
    fe_shutter, photon_shutter = two_shutters
    ktx1 = kinetix_det_factory(1)
    RE(bps.mv(fe_shutter, True))
    if photon_open:
        RE(bps.mv(photon_shutter, True))
    initial_acquire_time = await ktx1.driver.acquire_time.get_value()
    messages: list[Msg] = []
    RE.msg_hook = messages.append  # type: ignore
    events: list[dict[str, Any]] = []

    RE(
        # the shutter settle sleeps are only for hardware
        bpp.msg_mutator(
            tomo_0_180_images(
                ktx1,
                0.2,
                fe_shutter=fe_shutter,
                photon_shutter=photon_shutter,
                rot_motor=rotation_motor,
            ),
            lambda msg: msg._replace(args=(0,)) if msg.command == "sleep" else msg,
        ),
        lambda name, doc: events.append(doc) if name == "event" else None,
    )

    assert len(events) == 2
    angles = [
        float(msg.args[0])
        for msg in messages
        if msg.command == "set" and msg.obj is rotation_motor
    ]
    assert angles == [0.0, 180.0]
    assert await rotation_motor.user_readback.get_value() == 180.0  # left there
    expected = ShutterStatus.OPEN if photon_open else ShutterStatus.CLOSED
    assert await photon_shutter.status.get_value() is expected
    assert await ktx1.driver.acquire_time.get_value() == initial_acquire_time


def _disc(shape: tuple[int, int], center: tuple[float, float], radius: int):
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    return (rows - center[0]) ** 2 + (cols - center[1]) ** 2 < radius**2


def test_flatfield_from_projections_removes_the_sphere():
    rng = np.random.default_rng(0)
    beam = 20000 + 5000 * np.linspace(0, 1, 200)[np.newaxis, :] * np.ones((150, 1))
    angles = np.radians(np.linspace(0, 360, 37))
    # A sphere circling the axis: across the image and back.
    projections = np.stack(
        [
            beam * np.where(_disc(beam.shape, (75, 100 + 60 * np.cos(a)), 12), 0.1, 1)
            + rng.normal(0, 100, beam.shape)
            for a in angles
        ]
    )[:, np.newaxis]

    flat = flatfield_from_projections(projections, rows_per_chunk=40)

    # The sphere is gone everywhere, and the noise is well below one image's.
    assert np.abs(flat - beam).max() < 300
    assert np.std(flat - beam) < 40


def _result(roll: float, tilt: float, gap: float) -> AlignmentResult:
    x = np.linspace(0.0, 100.0, 37)
    return AlignmentResult(
        "cam",
        roll,
        tilt,
        TomoAlignMethod.ELLIPSE,
        x,
        np.linspace(0.0, gap, 37),
        np.zeros((2, 2)),
        (1.0,),
    )


@pytest.mark.parametrize("pitch_sign", [1, -1])
def test_auto_adjust_corrects_the_roll_and_tilt_then_checks(pitch_sign):
    positions = {"cam_rot": 10.0, "pitch": 1.0}
    found = iter([_result(0.3, 0.5, 4.0), _result(0.0, 0.0, 0.1)])
    scans: list[str] = []

    shown: list[tuple[str, dict[str, float]]] = []

    def move(name: str, value: float) -> None:
        positions[name] = value

    results = align_rotation_axis(
        lambda: scans.append("uid") or "uid",
        lambda uid: next(found),
        on_result=lambda result, title: shown.append((title, dict(positions))),
        auto_adjust=True,
        get_position=positions.__getitem__,
        move=move,
        camera_rotation="cam_rot",
        pitch="pitch",
        pitch_sign=pitch_sign,
    )
    assert len(results) == 2 and len(scans) == 2
    # The first result is reported before anything moves.
    assert shown[0] == ("Alignment Scan", {"cam_rot": 10.0, "pitch": 1.0})
    assert [title for title, _ in shown] == ["Alignment Scan", "After Correction"]
    assert positions["cam_rot"] == pytest.approx(10.0 - 0.3)
    assert positions["pitch"] == pytest.approx(1.0 + pitch_sign * 0.5)


@pytest.mark.parametrize("auto_adjust, gap", [(False, 4.0), (True, 0.5)])
def test_alignment_is_left_alone_unless_adjusting_a_large_gap(auto_adjust, gap):
    def move(name: str, value: float) -> None:
        raise AssertionError("moved")

    results = align_rotation_axis(
        lambda: "uid",
        lambda uid: _result(0.3, 0.5, gap),
        auto_adjust=auto_adjust,
        get_position=lambda name: 0.0,
        move=move,
    )
    assert len(results) == 1
    assert results[0].max_y_difference == pytest.approx(gap)
