"""Logos, drawn on whatever is behind them.

:class:`QtLogo` shows an image at a given height, keeping its aspect ratio, and
paints nothing else, so its parent's background shows around and through it.
It picks the version of the image for the current theme, or a white one on an
accent background such as the menu bar, and follows theme changes.
:func:`bnl_logo` makes the Brookhaven one.
"""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import QRectF, QSize, Qt
from qtpy.QtGui import QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import QSizePolicy, QWidget

from hextools.gui._theme import current_theme
from hextools.gui.theme_switch import _notifier

_ASSETS = Path(__file__).parent / "assets"


class QtLogo(QWidget):
    """An SVG or raster image, ``height`` pixels tall, on a clear background.

    Parameters
    ----------
    light : Path
        The image for the light theme.
    dark : Path, optional
        The image for the dark theme. Default: ``light``.
    accent : Path, optional
        The image on an accent background, e.g. a white version. Default:
        ``dark``.
    height : int, optional
        Height, in pixels; the width follows the image's aspect ratio.
    on_accent : bool, optional
        Whether it sits on an accent background, such as the menu bar, which
        doesn't change with the theme.
    tooltip : str, optional
        Shown on hovering.
    """

    def __init__(
        self,
        light: Path,
        dark: Path | None = None,
        accent: Path | None = None,
        *,
        height: int = 32,
        on_accent: bool = False,
        tooltip: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._images = {"light": light, "dark": dark or light}
        self._accent = accent or self._images["dark"]
        self._on_accent = on_accent
        self._height = height
        self._svg: QSvgRenderer | None = None
        self._pixmap: QPixmap | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Its size hint, which includes any contents margins.
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip(tooltip)
        self.set_theme(current_theme())
        _notifier().changed.connect(self.set_theme)

    @property
    def image(self) -> Path:
        """The image shown now."""
        return self._image

    def set_theme(self, theme: str) -> None:
        """Show the image for ``theme``, or the accent one on an accent background."""
        image = (
            self._accent if self._on_accent else self._images.get(theme, self._accent)
        )
        self._image = image
        if image.suffix.lower() == ".svg":
            self._svg, self._pixmap = QSvgRenderer(str(image)), None
        else:
            self._svg, self._pixmap = None, QPixmap(str(image))
        self.updateGeometry()
        self.update()

    def _aspect(self) -> float:
        if self._svg is not None:
            size = self._svg.viewBoxF().size()
        elif self._pixmap is not None and not self._pixmap.isNull():
            size = self._pixmap.size()
        else:
            return 1.0
        return size.width() / size.height() if size.height() else 1.0

    def sizeHint(self) -> QSize:
        margins = self.contentsMargins()
        return QSize(
            round(self._height * self._aspect()) + margins.left() + margins.right(),
            self._height + margins.top() + margins.bottom(),
        )

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        target = QRectF(self.contentsRect())
        if self._svg is not None:
            self._svg.render(painter, target)
        elif self._pixmap is not None:
            painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        painter.end()


def bnl_logo(height: int = 32, on_accent: bool = False, parent=None) -> QtLogo:
    """Return the Brookhaven National Laboratory logo.

    In color on the light theme; white on the dark theme and on an accent
    background, where its teal wouldn't show.
    """
    white = _ASSETS / "bnl-logo-white.svg"
    return QtLogo(
        _ASSETS / "bnl-logo.svg",
        white,
        white,
        height=height,
        on_accent=on_accent,
        tooltip="Brookhaven National Laboratory",
        parent=parent,
    )
