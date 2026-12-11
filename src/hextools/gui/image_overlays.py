"""Interactive images drawn over a camera viewer's live image.

Both use a viewer's ``image_view_box``, where items are in image pixel
coordinates, and its drag hooks, which take left-drags on the image instead of
panning it while registered.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from ntnda_qt_viewer import DragState, NTNDAViewerWidget
from qtpy.QtCore import QObject, Signal

#: Draw over the viewer's image, its ROIs and crosshairs.
_Z = 1000

_RED = np.zeros((256, 3), dtype=np.uint8)
_RED[:, 0] = np.arange(256)


def _mono(image: np.ndarray) -> np.ndarray:
    """Return ``image`` as floats, averaging the channels of a color image."""
    image = np.asarray(image, dtype=np.float32)
    return image.mean(axis=2) if image.ndim == 3 else image


def _levels(image: np.ndarray) -> tuple[float, float]:
    """Return display levels that leave out the brightest and darkest pixels."""
    low, high = np.percentile(image, (0.5, 99.5))
    return float(low), float(max(high, low + 1e-6))


def _image_item(image: np.ndarray, z: int) -> pg.ImageItem:
    item = pg.ImageItem(axisOrder="row-major")
    item.setImage(image, levels=_levels(image))
    item.setZValue(z)
    return item


def estimate_axis_shift(image0: np.ndarray, image180: np.ndarray) -> int:
    """Return how far right the flipped 180 degree image must move to match the 0.

    That is the ``shift`` for which ``image0[:, x]`` best matches
    ``fliplr(image180)[:, x - shift]``, found by cross-correlating the images'
    horizontal edges, so an even background doesn't bias it. The rotation axis
    is then at column ``(width - 1) / 2 + shift / 2``.
    """
    a = np.diff(_mono(image0), axis=1)
    b = np.diff(_mono(np.fliplr(image180)), axis=1)
    if a.shape != b.shape:
        raise ValueError(f"The images differ in shape: {a.shape} and {b.shape}")
    width = a.shape[1]
    n = 2 * width  # zero-padded, so shifts don't wrap around
    spectrum = np.fft.rfft(a, n=n, axis=1) * np.conj(np.fft.rfft(b, n=n, axis=1))
    correlation = np.fft.irfft(spectrum, n=n, axis=1).sum(axis=0)
    lag = int(np.argmax(correlation))
    return lag if lag < width else lag - n


class AxisOverlay(QObject):
    """The 0 degree image, with the flipped 180 degree one over it in red.

    Both cover a viewer's live image until :meth:`remove`; the red one is moved
    by :meth:`set_shift`, or by dragging it sideways. When it matches the grey
    one, :attr:`shift` places the rotation axis (see
    :func:`estimate_axis_shift`).

    Parameters
    ----------
    viewer : NTNDAViewerWidget
        The viewer to draw over.
    image0, image180 : np.ndarray
        The images at 0 and 180 degrees, as the viewer shows them.
    shift : int, optional
        Initial shift of the flipped 180 degree image, in pixels.
    opacity : float, optional
        Opacity of the red image.
    """

    #: The shift, in pixels, whenever it changes, e.g. while dragging.
    shift_changed = Signal(int)

    def __init__(
        self,
        viewer: NTNDAViewerWidget,
        image0: np.ndarray,
        image180: np.ndarray,
        shift: int = 0,
        opacity: float = 0.5,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self._viewer = viewer
        #: The width of the images, in pixels.
        self.width = int(np.shape(image0)[1])
        self._base = _image_item(_mono(image0), _Z)
        self._top = _image_item(np.fliplr(_mono(image180)), _Z + 1)
        self._top.setLookupTable(_RED)
        self._top.setOpacity(opacity)
        view_box = viewer.image_view_box
        view_box.addItem(self._base, ignoreBounds=True)
        view_box.addItem(self._top, ignoreBounds=True)
        self.shift = int(shift)
        self._drag_start = self.shift
        self.set_shift(shift)
        viewer.add_drag_hook(self._on_drag)

    @property
    def axis_column(self) -> float:
        """The image column the rotation axis is at, for the current shift."""
        return (self.width - 1) / 2 + self.shift / 2

    def set_shift(self, shift: int) -> None:
        """Move the red image ``shift`` pixels right of where it would be flipped."""
        self.shift = int(shift)
        self._top.setPos(self.shift, 0)
        self.shift_changed.emit(self.shift)

    def set_opacity(self, opacity: float) -> None:
        """Set how opaque the red image is, from 0 to 1."""
        self._top.setOpacity(opacity)

    def _on_drag(self, state: DragState, x: int, y: int, dx: int, dy: int) -> None:
        if state is DragState.START:
            self._drag_start = self.shift
        self.set_shift(self._drag_start + dx)

    def remove(self) -> None:
        """Take the images off the viewer, showing its live image again."""
        try:
            self._viewer.remove_drag_hook(self._on_drag)
            view_box = self._viewer.image_view_box
            view_box.removeItem(self._base)
            view_box.removeItem(self._top)
        except (RuntimeError, ValueError):
            pass  # The viewer was closed, or the hook already removed.


class DragPreview(QObject):
    """Drag a viewer's image sideways or up and down, with a copy following.

    While it exists, left-drags on the image show a copy of the frame that
    follows the mouse, locked to the direction it first moves in by
    ``lock_pixels``. Then ``dropped`` gives the drag: ``(dx, 0)`` or
    ``(0, dy)``, in pixels, positive right and down.

    Parameters
    ----------
    viewer : NTNDAViewerWidget
        The viewer whose image is dragged.
    lock_pixels : int, optional
        Pixels the mouse moves before the drag's direction is chosen.
    """

    #: The locked drag, ``(dx, dy)``, as the mouse moves.
    dragged = Signal(int, int)
    #: The locked drag, ``(dx, dy)``, when the button is released.
    dropped = Signal(int, int)

    def __init__(
        self,
        viewer: NTNDAViewerWidget,
        lock_pixels: int = 3,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self._viewer = viewer
        self._lock_pixels = lock_pixels
        self._item: pg.ImageItem | None = None
        self._axis: str | None = None
        #: Ignore drags, e.g. while a move is running; they don't pan either.
        self.blocked = False
        viewer.add_drag_hook(self._on_drag)

    def _on_drag(self, state: DragState, x: int, y: int, dx: int, dy: int) -> None:
        if state is DragState.START:
            self._remove_item()
            self._axis = None
            image = self._viewer.current_image
            if self.blocked or image is None:
                return
            self._item = _image_item(_mono(image), _Z)
            self._viewer.image_view_box.addItem(self._item, ignoreBounds=True)
        if self._item is None:
            return
        if self._axis is None and max(abs(dx), abs(dy)) >= self._lock_pixels:
            self._axis = "x" if abs(dx) >= abs(dy) else "y"
        dx = dx if self._axis == "x" else 0
        dy = dy if self._axis == "y" else 0
        self._item.setPos(dx, dy)
        if state is DragState.FINISH:
            self._remove_item()
            if self._axis is not None:
                self.dropped.emit(dx, dy)
        else:
            self.dragged.emit(dx, dy)

    def _remove_item(self) -> None:
        if self._item is not None:
            try:
                self._viewer.image_view_box.removeItem(self._item)
            except RuntimeError:
                pass  # The viewer was closed.
            self._item = None

    def remove(self) -> None:
        """Stop taking drags, so they pan the image again."""
        self._remove_item()
        try:
            self._viewer.remove_drag_hook(self._on_drag)
        except (RuntimeError, ValueError):
            pass  # The viewer was closed, or the hook already removed.
