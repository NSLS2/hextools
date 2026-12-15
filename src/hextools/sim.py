"""Simulated detector images, for mocked detectors and tests.

:func:`generate_noise_img` makes a noise floor, with an out-of-focus scene in
color modes, and :func:`generate_alignment_ball_img` a radiograph of a
tomography alignment ball, placed by the sample stage, rotation stage and slits.
:class:`PerkinElmerRenderer` makes a flat panel's frames: its dark offset
pattern, and powder diffraction rings while beam reaches it.
"""

import numpy as np
from ophyd_async.epics.adcore import ADBaseColorMode, ADBaseDataType

#: Dark brown -> ochre -> pale yellow, as RGB fractions at 0, 0.5 and 1.
_YELLOW_BROWN = np.array([[0.22, 0.13, 0.05], [0.62, 0.42, 0.14], [0.96, 0.86, 0.52]])


def numpy_dtype(data_type: ADBaseDataType) -> np.dtype:
    """Return the numpy dtype of an AreaDetector data type; ``UInt16`` if unset."""
    if data_type in (ADBaseDataType.UNDEFINED, ADBaseDataType.AUTOMATIC):
        return np.dtype(np.uint16)
    return np.dtype(data_type.value.lower())


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2D ``image`` by ``sigma`` pixels, wrapping at the edges."""
    ky = np.fft.fftfreq(image.shape[0])[:, np.newaxis]
    kx = np.fft.rfftfreq(image.shape[1])[np.newaxis, :]
    kernel = np.exp(-2.0 * (np.pi * sigma) ** 2 * (kx**2 + ky**2))
    return np.fft.irfft2(np.fft.rfft2(image) * kernel, s=image.shape)


def _normalized(image: np.ndarray) -> np.ndarray:
    """``image`` scaled to span [0, 1]; zeros if it is flat."""
    span = image.max() - image.min()
    return (image - image.min()) / span if span > 0 else np.zeros_like(image)


def _defocused_field(xsize: int, ysize: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth structure in [0, 1], like an out-of-focus scene with soft highlights."""
    scale = min(xsize, ysize)
    # Broad, soft blotches: the defocused scene itself.
    scene = _normalized(_blur(rng.random((ysize, xsize)), sigma=max(scale / 10, 1.0)))
    # A few bright discs, which blur into bokeh-like highlights.
    y, x = np.mgrid[0:ysize, 0:xsize]
    discs = np.zeros((ysize, xsize))
    for _ in range(rng.integers(3, 7)):
        cy, cx = rng.uniform(0, ysize), rng.uniform(0, xsize)
        radius = rng.uniform(0.04, 0.12) * scale
        discs += rng.uniform(0.5, 1.0) * ((y - cy) ** 2 + (x - cx) ** 2 < radius**2)
    highlights = _normalized(_blur(discs, sigma=max(scale / 40, 1.0)))
    return np.clip(0.75 * scene + 0.45 * highlights, 0.0, 1.0)


def generate_noise_img(
    xsize: int,
    ysize: int,
    max_value: int = 100,
    color_mode: ADBaseColorMode = ADBaseColorMode.MONO,
    data_type: ADBaseDataType = ADBaseDataType.UINT16,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return a mock detector frame, as AreaDetector would lay it out.

    Every pixel gets a Gaussian noise floor at about 4% of ``max_value``. A
    ``MONO`` frame is just that floor; a color frame adds an out-of-focus scene
    in yellowish browns underneath it.

    Parameters
    ----------
    xsize, ysize : int
        Frame width and height, in pixels.
    max_value : int, optional
        Largest pixel value; also capped at what ``data_type`` can hold.
    color_mode : ADBaseColorMode, optional
        ``MONO`` gives ``(ysize, xsize)``; ``BAYER`` an RGGB mosaic of the color
        scene, also ``(ysize, xsize)``; ``RGB1``, ``RGB2`` and ``RGB3`` the color
        scene pixel-, row- and plane-interleaved: ``(ysize, xsize, 3)``,
        ``(ysize, 3, xsize)`` and ``(3, ysize, xsize)``.
    data_type : ADBaseDataType, optional
        The frame's dtype; ``UInt16`` if undefined or automatic.
    rng : numpy.random.Generator, optional
        Source of randomness, e.g. seeded for repeatable frames.

    Raises
    ------
    ValueError
        For a YUV color mode, or a ``max_value`` below 1.
    """
    if max_value < 1:
        raise ValueError(f"max_value must be at least 1, not {max_value}")
    rng = rng if rng is not None else np.random.default_rng()
    dtype = numpy_dtype(data_type)
    if np.issubdtype(dtype, np.integer):
        max_value = min(max_value, int(np.iinfo(dtype).max))

    if color_mode == ADBaseColorMode.MONO:
        signal = np.zeros((ysize, xsize))
    elif color_mode in (
        ADBaseColorMode.BAYER,
        ADBaseColorMode.RGB1,
        ADBaseColorMode.RGB2,
        ADBaseColorMode.RGB3,
    ):
        field = _defocused_field(xsize, ysize, rng)
        # Each channel interpolated along the palette: (ysize, xsize, 3).
        signal = np.stack(
            [
                np.interp(field, [0.0, 0.5, 1.0], _YELLOW_BROWN[:, channel])
                for channel in range(3)
            ],
            axis=-1,
        ) * (0.85 * max_value)
        if color_mode == ADBaseColorMode.BAYER:
            mosaic = signal[..., 1].copy()  # green, then the red and blue sites
            mosaic[0::2, 0::2] = signal[0::2, 0::2, 0]
            mosaic[1::2, 1::2] = signal[1::2, 1::2, 2]
            signal = mosaic
    else:
        raise ValueError(f"Color mode {color_mode.value} is not supported")

    floor = rng.normal(0.04 * max_value, 0.015 * max_value, size=signal.shape)
    image = np.clip(signal + floor, 0, max_value)
    if np.issubdtype(dtype, np.integer):
        image = np.rint(image)
    image = image.astype(dtype)
    if color_mode == ADBaseColorMode.RGB2:
        return np.ascontiguousarray(image.transpose(0, 2, 1))
    if color_mode == ADBaseColorMode.RGB3:
        return np.ascontiguousarray(image.transpose(2, 0, 1))
    return image


def _rotation_matrix(axis: int, degrees: float) -> np.ndarray:
    """Right-handed rotation by ``degrees`` about lab axis 0 (x), 1 (y) or 2 (z)."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    matrix = np.eye(3)
    matrix[i, i] = matrix[j, j] = c
    matrix[i, j], matrix[j, i] = -s, s
    return matrix


def generate_alignment_ball_img(
    x: float,
    y: float,
    pitch: float,
    roll: float,
    rotation: float,
    pixel_size: float,
    shutter_open: bool,
    slit_size: tuple[float, float] | None,
    *,
    z: float = 0.3,
    axis_x: float = 0.0,
    xsize: int = 1024,
    ysize: int = 1024,
    ball_diameter: float | None = None,
    slit_blur: float = 4.0,
    noise_max: int = 1000,
    data_type: ADBaseDataType = ADBaseDataType.UINT16,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return a mock radiograph of a tomography alignment ball on its holder.

    The geometry is HEX's sample tower, as the tomography alignment plans see
    it: parallel beam along lab ``z``, lab ``x`` horizontal and ``y`` up in the
    image, whose center is the beam center. ``axis_x`` (``sample_tower.x1``,
    below the rotation stage) moves the rotation axis across the beam; ``x``
    and ``z`` (``x2`` and ``z2``, above it) move the ball off the axis, so it
    traces an ellipse as the stage rotates; ``y`` is its height.

    ``roll`` is the angle of the rotation axis from the image columns, in the
    image plane (corrected with the camera rotation), and ``pitch`` its tilt
    toward the beam (corrected with ``sample_tower.pitch``). They are what
    :func:`~hextools.plans.tomography.alignment.check_alignment` finds as the
    roll and tilt from a ``tomo_alignment_scan`` of these images.

    The flat field is about 20000-30000 counts, brightest in the middle, with
    photon noise; the ball absorbs strongly and its holder, a post below it
    along the rotation axis, slightly. A Gaussian noise floor, averaging about
    4% of ``noise_max``, is everywhere: alone with the shutter closed, and
    outside the slit window, whose edges are soft.

    For many frames, e.g. a mock detector's, an :class:`AlignmentBallRenderer`
    is much faster.

    Parameters
    ----------
    x, y : float
        Ball position on the rotation stage, in mm: across the beam at rotation
        0, and up.
    pitch, roll : float
        Rotation axis tilts, in degrees: toward the beam, and in the image plane.
    rotation : float
        Rotation stage angle, in degrees.
    pixel_size : float
        Detector pixel size at the sample, in µm.
    shutter_open : bool
        Whether beam reaches the detector.
    slit_size : tuple of float, or None
        Horizontal and vertical slit gaps, in mm, centered on the beam; None for
        no slits.
    z : float, optional
        Ball position on the rotation stage along the beam at rotation 0, in mm.
    axis_x : float, optional
        Rotation axis position across the beam, in mm.
    xsize, ysize : int, optional
        Image width and height, in pixels.
    ball_diameter : float, optional
        In mm. Default: a twentieth of the smaller image dimension.
    slit_blur : float, optional
        Width of the slit edges' penumbra, in pixels.
    noise_max : int, optional
        ``max_value`` of the noise floor; it averages about 4% of this.
    data_type : ADBaseDataType, optional
        The image's dtype.
    rng : numpy.random.Generator, optional
        Source of randomness, e.g. seeded for repeatable images.
    """
    return AlignmentBallRenderer(rng).render(
        x,
        y,
        pitch,
        roll,
        rotation,
        pixel_size,
        shutter_open,
        slit_size,
        z=z,
        axis_x=axis_x,
        xsize=xsize,
        ysize=ysize,
        ball_diameter=ball_diameter,
        slit_blur=slit_blur,
        noise_max=noise_max,
        data_type=data_type,
    )


class AlignmentBallRenderer:
    """Renders :func:`generate_alignment_ball_img`'s radiographs, fast.

    What stays the same between frames of one size and pixel size is kept: the
    pixel coordinates, the flat field, and a block of Gaussian noise, of which
    each frame uses a randomly shifted window. The ball and holder are only
    computed where they are, and everything in float32, so a frame takes tens
    of milliseconds rather than a second.

    Parameters
    ----------
    rng : numpy.random.Generator, optional
        Source of randomness, e.g. seeded for repeatable images.
    """

    def __init__(self, rng: np.random.Generator | None = None):
        self._rng = rng if rng is not None else np.random.default_rng()
        self._key: tuple[int, int, float] | None = None
        self._u: np.ndarray = np.empty(0, np.float32)
        self._v: np.ndarray = np.empty(0, np.float32)
        self._flat: np.ndarray = np.empty((0, 0), np.float32)
        self._noise: np.ndarray = np.empty(0, np.float32)

    def _prepare(self, xsize: int, ysize: int, pixel_size: float) -> None:
        key = (xsize, ysize, pixel_size)
        if key == self._key:
            return
        mm = pixel_size / 1000
        # Lab coordinates of the pixel centers, in mm; rows run downward.
        self._u = ((np.arange(xsize) - xsize / 2 + 0.5) * mm).astype(np.float32)
        self._v = ((ysize / 2 - np.arange(ysize) - 0.5) * mm).astype(np.float32)
        # Brightest in the middle, ~30000 falling to ~20000; separable.
        across = np.exp(-2 * (self._u / (0.8 * xsize * mm)) ** 2)
        down = np.exp(-2 * (self._v / (0.8 * ysize * mm)) ** 2)
        self._flat = (20000 + 10000 * np.outer(down, across)).astype(np.float32)
        # Twice a frame, so any window of a frame's length fits.
        self._noise = self._rng.standard_normal(2 * xsize * ysize, dtype=np.float32)
        self._key = key

    def _normal(self) -> np.ndarray:
        """Return a frame of standard normal noise: a window of the kept block."""
        ysize, xsize = self._flat.shape[0], self._flat.shape[1]
        start = int(self._rng.integers(0, xsize * ysize))
        return self._noise[start : start + xsize * ysize].reshape(ysize, xsize)

    def render(
        self,
        x: float,
        y: float,
        pitch: float,
        roll: float,
        rotation: float,
        pixel_size: float,
        shutter_open: bool,
        slit_size: tuple[float, float] | None,
        *,
        z: float = 0.3,
        axis_x: float = 0.0,
        xsize: int = 1024,
        ysize: int = 1024,
        ball_diameter: float | None = None,
        slit_blur: float = 4.0,
        noise_max: int = 1000,
        data_type: ADBaseDataType = ADBaseDataType.UINT16,
    ) -> np.ndarray:
        """Return a frame; see :func:`generate_alignment_ball_img`."""
        self._prepare(xsize, ysize, pixel_size)
        image = (0.04 * noise_max) + (0.015 * noise_max) * self._normal()
        if shutter_open:
            image += self._beam(
                x,
                y,
                pitch,
                roll,
                rotation,
                slit_size,
                z,
                axis_x,
                ball_diameter,
                slit_blur,
            )
        dtype = numpy_dtype(data_type)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            np.clip(image, max(info.min, 0), info.max, out=image)
            np.rint(image, out=image)
        return image.astype(dtype)

    def _beam(
        self,
        x: float,
        y: float,
        pitch: float,
        roll: float,
        rotation: float,
        slit_size: tuple[float, float] | None,
        z: float,
        axis_x: float,
        ball_diameter: float | None,
        slit_blur: float,
    ) -> np.ndarray:
        u, v = self._u, self._v
        ysize, xsize = self._flat.shape[0], self._flat.shape[1]
        mm = float(u[1] - u[0]) if xsize > 1 else 1e-3
        beam = self._flat.copy()

        # Stage rotation about the axis, then the axis tilts, then its offset.
        tilt = _rotation_matrix(2, roll) @ _rotation_matrix(0, -pitch)
        ball = tilt @ _rotation_matrix(1, rotation) @ np.array([x, y, z])
        cu, cv = ball[0] + axis_x, ball[1]
        radius = (ball_diameter or min(xsize, ysize) * mm / 20) / 2

        def columns(lo: float, hi: float) -> slice:
            first = int(np.floor(lo / mm + xsize / 2 - 0.5))
            last = int(np.ceil(hi / mm + xsize / 2 - 0.5)) + 1
            return slice(min(max(first, 0), xsize), min(max(last, 0), xsize))

        def rows(lo: float, hi: float) -> slice:
            first = int(np.floor(ysize / 2 - 0.5 - hi / mm))
            last = int(np.ceil(ysize / 2 - 0.5 - lo / mm)) + 1
            return slice(min(max(first, 0), ysize), min(max(last, 0), ysize))

        # The holder: a post down from the ball, along the tilted rotation axis.
        down = tilt @ np.array([0.0, -1.0, 0.0])
        axis = down[:2] / np.hypot(*down[:2])
        post_radius = 0.35 * radius
        rr = (
            rows(float(v[-1]), cv + post_radius)
            if axis[1] < 0
            else rows(cv - post_radius, float(v[0]))
        )
        if rr.start < rr.stop:
            # The post's columns over those rows, as it slants with the axis.
            span = [float(v[rr.start]), float(v[rr.stop - 1])]
            ends = (
                [cu + (vv - cv) * axis[0] / axis[1] for vv in span]
                if abs(axis[1]) > 1e-6
                else [float(u[0]), float(u[-1])]
            )
            margin = post_radius / max(abs(axis[1]), 1e-6)
            cc = columns(min(ends) - margin, max(ends) + margin)
            if cc.start < cc.stop:
                du = u[cc][np.newaxis, :] - cu
                dv = v[rr][:, np.newaxis] - cv
                along = du * axis[0] + dv * axis[1]
                across = du * axis[1] - dv * axis[0]
                chord = 2 * np.sqrt(np.clip(post_radius**2 - across**2, 0, None))
                chord[along < 0] = 0
                # Transmits ~97% through its middle: slightly shaded, but light
                # enough that the alignment analysis finds the ball alone.
                beam[rr, cc] *= np.exp(-np.log(1 / 0.97) / (2 * post_radius) * chord)

        # The ball: the X-ray path through a sphere is a chord.
        rr, cc = rows(cv - radius, cv + radius), columns(cu - radius, cu + radius)
        if rr.start < rr.stop and cc.start < cc.stop:
            d2 = (u[cc][np.newaxis, :] - cu) ** 2 + (v[rr][:, np.newaxis] - cv) ** 2
            chord = 2 * np.sqrt(np.clip(radius**2 - d2, 0, None))
            # Transmits ~8% through its middle.
            beam[rr, cc] *= np.exp(-np.log(1 / 0.08) / (2 * radius) * chord)

        beam += self._normal() * np.sqrt(beam)  # photon noise

        if slit_size is not None:
            h_gap, v_gap = slit_size
            # Soft edges: how far inside the window, in pixels, through a ramp.
            width = max(slit_blur / 2, 1e-9)
            beam *= (0.5 * (1 + np.tanh((v_gap / 2 - np.abs(v)) / mm / width)))[
                :, np.newaxis
            ]
            beam *= 0.5 * (1 + np.tanh((h_gap / 2 - np.abs(u)) / mm / width))
        return beam


class PerkinElmerRenderer:
    """Renders a Perkin Elmer flat panel's frames, fast.

    Without beam a frame is the panel's dark offset, about 4500 counts: each
    half of the panel and each band of rows read out at its own offset, rising
    slightly down the band and dipping at its first row, with column-to-column
    variation, a few bright columns and hot pixels, and a roll-off at the right
    edge. With beam, powder diffraction rings around a beamstop shadow, and
    air scatter falling away from the beam, add to it in proportion to the
    exposure and to how much of the beam gets through. Every frame adds read
    and shot noise.

    The patterns are computed once per frame size and kept, along with a block
    of Gaussian noise of which each frame uses a randomly shifted window.

    Parameters
    ----------
    rng : numpy.random.Generator, optional
        Source of randomness, e.g. seeded for repeatable images.
    """

    #: Mean dark offset, in counts.
    dark_level = 4500.0
    #: Read noise, in counts.
    read_noise = 20.0
    #: Dark current, in counts per second of exposure.
    dark_current = 200.0
    #: The rings' radii, as fractions of half the frame's width, and their
    #: peak brightness, in counts per second of exposure through the full beam.
    rings = (
        (0.17, 20000.0),
        (0.25, 12000.0),
        (0.29, 16000.0),
        (0.41, 7000.0),
        (0.48, 10000.0),
        (0.58, 5000.0),
        (0.67, 6000.0),
        (0.74, 3000.0),
        (0.86, 3600.0),
        (0.93, 2000.0),
    )

    def __init__(self, rng: np.random.Generator | None = None):
        self._rng = rng if rng is not None else np.random.default_rng()
        self._shape: tuple[int, int] | None = None
        self._dark: np.ndarray = np.empty((0, 0), np.float32)
        self._diffraction: np.ndarray = np.empty((0, 0), np.float32)
        self._noise: np.ndarray = np.empty(0, np.float32)

    def _prepare(self, xsize: int, ysize: int) -> None:
        if (ysize, xsize) == self._shape:
            return
        self._dark = self._dark_pattern(xsize, ysize)
        self._diffraction = self._diffraction_pattern(xsize, ysize)
        # Twice a frame, so any window of a frame's length fits.
        self._noise = self._rng.standard_normal(2 * xsize * ysize, dtype=np.float32)
        self._shape = (ysize, xsize)

    def _dark_pattern(self, xsize: int, ysize: int) -> np.ndarray:
        rng = self._rng
        bands = 16
        band_rows = max(ysize // bands, 1)
        rows = np.arange(ysize)
        band = rows // band_rows
        right = np.arange(xsize) >= xsize // 2
        # Each half of each band of rows reads out at its own offset.
        offsets = rng.normal(0.0, 40.0, (band.max() + 1, 2)).astype(np.float32)
        dark = offsets[band][:, right.astype(int)]
        dark += self.dark_level + 120.0 * right
        # Rising down each band, with a dip at its first row.
        within = (rows % band_rows) / band_rows
        dark += (60.0 * within - 150.0 * (rows % band_rows == 0))[:, np.newaxis]
        dark += rng.normal(0.0, 15.0, xsize).astype(np.float32)
        for fraction in (0.125, 0.5, 0.68):
            dark[:, int(fraction * xsize)] += 1500.0
        # Brighter along the left edge, rolling off along the right.
        cols = np.arange(xsize)
        dark += np.clip(1 - cols / (0.01 * xsize), 0, 1) * 300.0
        dark -= np.clip((cols - 0.97 * xsize) / (0.03 * xsize), 0, 1) * 1500.0
        hot = rng.integers(0, (ysize, xsize), size=(max(xsize * ysize // 20000, 1), 2))
        dark[hot[:, 0], hot[:, 1]] += 3000.0
        return dark.astype(np.float32)

    def _diffraction_pattern(self, xsize: int, ysize: int) -> np.ndarray:
        """Return the counts per second of exposure through the full beam."""
        rng = self._rng
        cx, cy = 0.52 * xsize, 0.48 * ysize
        x = np.arange(xsize, dtype=np.float32) - cx
        y = np.arange(ysize, dtype=np.float32)[:, np.newaxis] - cy
        r = np.hypot(x, y)
        theta = np.arctan2(y, x)
        half = xsize / 2
        pattern = 3000.0 * np.exp(-r / (0.4 * half))
        for fraction, peak in self.rings:
            radius = fraction * half
            width = 2.5 + 0.004 * radius
            # Texture: brighter and dimmer arcs around the ring.
            phases = rng.uniform(0, 2 * np.pi, 3)
            texture = 1 + 0.15 * sum(
                np.cos(k * theta + phase)
                for k, phase in zip((2, 3, 7), phases, strict=True)
            )
            pattern += peak * texture * np.exp(-0.5 * ((r - radius) / width) ** 2)
        # The beamstop and the arm holding it, from the top edge.
        shadow = (r < 0.03 * half) | ((np.abs(x) < 0.008 * half) & (y < 0))
        pattern[shadow] *= 0.02
        return pattern.astype(np.float32)

    def render(
        self,
        xsize: int,
        ysize: int,
        exposure_time: float,
        beam: float = 0.0,
        data_type: ADBaseDataType = ADBaseDataType.UINT16,
    ) -> np.ndarray:
        """Return a frame of ``exposure_time`` seconds.

        ``beam`` is the fraction of the full beam reaching the sample: 0 with a
        shutter closed, 1 with the slits wide open.
        """
        self._prepare(xsize, ysize)
        size = xsize * ysize
        start = int(self._rng.integers(0, size))
        noise = self._noise[start : start + size].reshape(ysize, xsize)
        frame = self._dark + np.float32(self.dark_current * exposure_time)
        variance = np.float32(self.read_noise**2)
        if beam > 0:
            signal = self._diffraction * np.float32(beam * exposure_time)
            frame = frame + signal
            # Shot noise: the signal's variance is its count.
            frame += noise * np.sqrt(variance + signal)
        else:
            frame += noise * np.sqrt(variance)
        dtype = numpy_dtype(data_type)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            frame = np.clip(np.rint(frame), info.min, info.max)
        return frame.astype(dtype)
