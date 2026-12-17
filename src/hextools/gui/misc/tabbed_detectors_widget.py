"""Tabbed live viewers for area detector NTNDArray streams."""

import functools
import logging
from collections.abc import Mapping
from enum import Enum
from typing import Any

import numpy as np
from ntnda_qt_viewer import CameraControls, NTNDAViewerWidget, ViewerColors
from qtpy.QtCore import Qt, Signal, Slot
from qtpy.QtWidgets import QHBoxLayout, QTabWidget, QToolButton, QWidget

from hextools.gui._client_signals import QtCatalog
from hextools.gui._theme import CRIMSON, TEAL, THEMES, current_theme
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui.theme_switch import _notifier

logger = logging.getLogger(__name__)


def viewer_colors(theme: str) -> ViewerColors:
    """Return the viewers' plot colors for ``theme``.

    On the light theme, the background and axes follow the theme's, the
    profiles are teal, as the default cyan doesn't show on light backgrounds,
    and the profile lines crimson: dark enough to show against the light
    background when at the image's edge, where they start, and still bright
    enough on the image. ROIs keep their colors.
    """
    if theme != "light":
        return ViewerColors()
    palette = THEMES["light"]
    return ViewerColors(
        background=palette["BACKGROUND"],
        axes=palette["TEXT_MUTED"],
        profile_curves=TEAL,
        profile_lines=CRIMSON,
    )


#: Viewer camera control to the signal behind it, under an ophyd-async
#: areaDetector; used by mock detectors, whose controls go through the client.
AREA_DETECTOR_CAMERA_SIGNALS: Mapping[str, str] = {
    "exposure_time": "driver.acquire_time",
    "image_mode": "driver.image_mode",
    "trigger_mode": "driver.trigger_mode",
    "num_images": "driver.num_images",
    "acquiring": "driver.acquire",
}

# Viewer camera control -> CameraControls field; the counter is a readback only.
_CAMERA_FIELDS = {
    "exposure_time": "exposure_time",
    "image_mode": "image_mode",
    "trigger_mode": "trigger_mode",
    "num_images": "num_images",
    "acquiring": "acquire",
}
_READBACK_ONLY = "num_images_counter"
_CAMERA_CHOICES = {"image_mode": "image_modes", "trigger_mode": "trigger_modes"}


class _DetectorWindow(QWidget):
    """Top-level window holding popped-out viewers; tells its owner when closed."""

    closed = Signal()

    def __init__(self, content: QWidget, title: str):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(content)

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)


class QtTabbedDetectorsWidget(QTabWidget):
    """Tabbed NTNDArray live viewers, one tab per available detector.

    Detectors are registered with :meth:`add_detector`, and side-by-side tabs
    with :meth:`add_combined`. Any tab can be popped out into its own window
    with the **Pop Out** button or :meth:`pop_out`; that window keeps showing
    the detectors whichever tab, here or elsewhere in the GUI, is shown.

    With a mock ``re_client``, the viewers' camera controls (exposure, modes,
    image count, acquire) set and read back the detector's signals through
    the client, as there are no camera PVs, and a detector's ``image_signal``,
    if given, supplies the images; see :meth:`add_detector`.

    Parameters
    ----------
    re_client : RunEngineClient
        Whose device registry says which detectors are available.
    """

    _signal_frame = Signal(str, object)
    #: Emitted when viewers are made or removed, e.g. a tab popped out.
    viewers_changed = Signal()

    def __init__(self, re_client: RunEngineClient, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._detectors: dict[str, dict[str, Any]] = {}
        self._combined: dict[str, list[str]] = {}
        self._viewers: dict[str, NTNDAViewerWidget] = {}
        self._viewers_by_name: dict[str, list[NTNDAViewerWidget]] = {}
        self._viewer_names: dict[NTNDAViewerWidget, str] = {}
        self._combined_tabs: dict[str, QWidget] = {}
        self._tab_viewers: dict[QWidget, list[NTNDAViewerWidget]] = {}
        self._tab_names: dict[QWidget, list[str]] = {}
        self._windows: dict[str, _DetectorWindow] = {}
        self._window_viewers: dict[str, list[NTNDAViewerWidget]] = {}
        self._running: set[NTNDAViewerWidget] = set()
        self._camera_signals: dict[str, Mapping[str, str]] = {}
        self._camera_subscriptions: dict[NTNDAViewerWidget, list[Any]] = {}
        self._image_signals: dict[str, str | None] = {}
        self._image_subscriptions: dict[str, Any] = {}
        # Each detector's latest image, shown by its viewers when they start:
        # they drop frames while stopped, and a mock's may come only once.
        self._latest_frames: dict[str, np.ndarray] = {}
        self._re_client = re_client

        self._pop_out_button = QToolButton()
        self._pop_out_button.setText("Pop Out")
        self._pop_out_button.setToolTip(
            "Show this view in its own window, which stays visible in any tab"
        )
        self._pop_out_button.clicked.connect(
            lambda *_: self.pop_out(self.tabText(self.currentIndex()))
        )
        self.setCornerWidget(self._pop_out_button, Qt.Corner.TopRightCorner)

        self.currentChanged.connect(self._sync_running)
        self._catalog = QtCatalog(re_client, self)
        self._catalog.changed.connect(lambda *_: self._refresh())
        self._signal_frame.connect(self._on_frame)
        _notifier().changed.connect(self._set_theme)
        self._update_pop_out_button()

    def add_detector(
        self,
        name: str,
        prefix: str,
        *,
        show_roi_controls: bool = False,
        camera_signals: Mapping[str, str] = AREA_DETECTOR_CAMERA_SIGNALS,
        image_signal: str | None = None,
        **viewer_kwargs: Any,
    ) -> None:
        """Register a detector, shown in its own tab while it is available.

        Parameters
        ----------
        name : str
            Device name; the tab is only shown while a device with this name
            is available. Also used as the tab label.
        prefix : str
            PV prefix passed to :class:`NTNDAViewerWidget` (the full array PV
            when ``raw_waveform=True``).
        show_roi_controls : bool, optional
            Whether to show the viewer's ROI controls.
        camera_signals : Mapping[str, str], optional
            For a mock client, the signal, relative to the detector, behind
            each viewer camera control: ``exposure_time``, ``image_mode``,
            ``trigger_mode``, ``num_images``, ``acquiring``, and the
            readback-only ``num_images_counter``. Controls whose signal isn't
            in the device registry are disabled. Defaults to
            :data:`AREA_DETECTOR_CAMERA_SIGNALS`.
        image_signal : str, optional
            For a mock client, the signal, relative to the detector, holding
            its latest image, e.g. ``"pva.image"``; the viewers show each one
            through the client, instead of reading ``prefix``. Without one, or
            if it isn't in the device registry, a mock detector shows nothing.
        **viewer_kwargs
            Any other keyword arguments accepted by :class:`NTNDAViewerWidget`.
        """
        if name in self._detectors:
            raise ValueError(f"Detector {name!r} already added")
        unknown = set(camera_signals) - {*_CAMERA_FIELDS, _READBACK_ONLY}
        if unknown:
            raise ValueError(f"Unknown camera controls {sorted(unknown)}")
        self._detectors[name] = {
            "prefix": prefix,
            "show_roi_controls": show_roi_controls,
            **viewer_kwargs,
        }
        self._camera_signals[name] = dict(camera_signals)
        self._image_signals[name] = image_signal
        self._refresh()

    def add_combined(self, label: str, names: list[str]) -> None:
        """Add a tab showing already-added detectors side by side.

        Shown after the individual tabs, only while all of its detectors are
        available.
        """
        unknown = [name for name in names if name not in self._detectors]
        if unknown:
            raise ValueError(f"Unknown detectors {unknown}; add them first")
        self._combined[label] = list(names)
        self._refresh()

    def pop_out(self, label: str) -> None:
        """Show tab ``label`` in its own window, or raise it if already shown.

        While popped out, the window's viewers run instead of the tabs' viewers
        of the same detectors. Any other window showing one of those detectors
        is closed, so each detector streams to one window at a time.

        Raises
        ------
        KeyError
            If no available tab is called ``label``.
        """
        window = self._windows.get(label)
        if window is not None:
            window.raise_()
            window.activateWindow()
            return
        tab = self._tab(label)
        names = self._tab_names[tab]
        for other, viewers in list(self._window_viewers.items()):
            if any(self._viewer_names[v] in names for v in viewers):
                self._windows[other].close()

        content, viewers = self._viewer_row(names)
        # No parent: a parented window is kept above the main window.
        window = _DetectorWindow(content, label)
        window.closed.connect(lambda: self._on_window_closed(label))
        window.resize(tab.size())
        self._windows[label] = window
        self._window_viewers[label] = viewers
        window.show()
        self._sync_running()

    def selected_detectors(self) -> list[str]:
        """Return the names of the detectors in the current tab, if one is shown.

        A combined tab gives each of its detectors, in order.
        """
        index = self.currentIndex()
        if index < 0 or not self.isTabVisible(index):
            return []
        return list(self._tab_names.get(self.currentWidget(), []))

    def detector_names(self) -> list[str]:
        """Return the names of the detectors added, in order."""
        return list(self._detectors)

    def viewers(self, name: str) -> list[NTNDAViewerWidget]:
        """Return the viewers showing detector ``name``: its tab's, popped out ones."""
        return list(self._viewers_by_name.get(name, []))

    def _tab(self, label: str) -> QWidget:
        for tab in self._tab_names:
            index = self.indexOf(tab)
            if self.tabText(index) == label and self.isTabVisible(index):
                return tab
        raise KeyError(label)

    def _on_window_closed(self, label: str) -> None:
        self._windows.pop(label)
        for viewer in self._window_viewers.pop(label):
            if viewer in self._running:
                viewer.disconnect_stream()
                self._running.discard(viewer)
            self._unsubscribe_camera_readbacks(viewer)
            self._viewers_by_name[self._viewer_names.pop(viewer)].remove(viewer)
        self._sync_running()
        self.viewers_changed.emit()

    @Slot(str)
    def _set_theme(self, theme: str) -> None:
        """Recolor the viewers for ``theme``, except those given their own colors."""
        colors = viewer_colors(theme)
        for name, viewers in self._viewers_by_name.items():
            if "colors" in self._detectors[name]:
                continue
            for viewer in viewers:
                viewer.set_colors(colors)

    def show_frame(self, name: str, frame: np.ndarray) -> None:
        """Display ``frame`` in detector ``name``'s viewers, as if read from its PV.

        Safe to call from any thread. Shown now by the running viewers, and by
        the others when they start, unless a newer frame comes first.
        """
        self._signal_frame.emit(name, frame)

    @Slot(str, object)
    def _on_frame(self, name: str, frame: np.ndarray) -> None:
        if frame.size == 0:
            return  # No image yet, e.g. a mock camera's before its first frame.
        self._latest_frames[name] = frame
        for viewer in self._viewers_by_name.get(name, []):
            viewer.push_frame(frame)

    @Slot()
    def _refresh(self):
        registry = self._re_client.device_registry
        available = [name for name in self._detectors if name in registry]

        for name in self._detectors:
            viewer = self._viewers.get(name)
            if viewer is None:
                if name not in available:
                    continue
                # Created lazily so unavailable detectors open no PV connections.
                viewer = self._make_viewer(name)
                self._viewers[name] = viewer
                self._tab_viewers[viewer] = [viewer]
                self._tab_names[viewer] = [name]
                self.insertTab(self._tab_position(name), viewer, name)
            self.setTabVisible(self.indexOf(viewer), name in available)

        for label, names in self._combined.items():
            all_available = all(name in available for name in names)
            tab = self._combined_tabs.get(label)
            if tab is None:
                if not all_available:
                    continue
                # Separate viewer instances: a widget can only live in one tab.
                tab, viewers = self._viewer_row(names)
                self._combined_tabs[label] = tab
                self._tab_viewers[tab] = viewers
                self._tab_names[tab] = list(names)
                self.addTab(tab, label)
            self.setTabVisible(self.indexOf(tab), all_available)

        self._sync_running()

    def _viewer_row(self, names: list[str]) -> tuple[QWidget, list[NTNDAViewerWidget]]:
        """Return new viewers of ``names`` side by side, and the widget holding them."""
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        viewers = []
        for i, name in enumerate(names):
            # Put the rightmost viewer's vertical profile on its outer edge.
            kwargs = (
                {"v_profile_position": "right"} if i == len(names) - 1 and i > 0 else {}
            )
            viewer = self._make_viewer(name, **kwargs)
            viewers.append(viewer)
            row.addWidget(viewer, stretch=1)
        return widget, viewers

    def _update_pop_out_button(self):
        index = self.currentIndex()
        self._pop_out_button.setEnabled(index >= 0 and self.isTabVisible(index))

    @Slot()
    def _sync_running(self, *_):
        """Run the popped-out viewers, and the current tab's while shown.

        A tab's viewer of a popped-out detector doesn't run.
        """
        self._update_pop_out_button()
        popped_out = {v for viewers in self._window_viewers.values() for v in viewers}
        popped_names = {self._viewer_names[v] for v in popped_out}
        current = self.currentWidget() if self.isVisible() else None
        wanted = {
            viewer
            for viewer in (self._tab_viewers.get(current, []) if current else [])
            if self._viewer_names[viewer] not in popped_names
        } | popped_out
        # Stop before starting so the same PV is never subscribed twice at once.
        for viewer in self._running - wanted:
            try:
                viewer.disconnect_stream()
            except RuntimeError:
                # Hidden during teardown, after the viewer's Qt children were deleted.
                pass
        for viewer in wanted - self._running:
            viewer.connect_stream()
            latest = self._latest_frames.get(self._viewer_names[viewer])
            if latest is not None:
                viewer.push_frame(latest)
        self._running = wanted

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_running()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._sync_running()

    def _make_viewer(self, name: str, **overrides: Any) -> NTNDAViewerWidget:
        kwargs = {**self._detectors[name], **overrides}
        kwargs.setdefault("colors", viewer_colors(current_theme()))
        signals: dict[str, tuple[str, Any]] = {}
        if self._re_client.mock:
            signals = self._mock_camera_signals(name)
            kwargs["camera_controls"] = self._mock_camera_controls(signals)
            if self._subscribe_images(name):
                # Callback mode: the frames come from show_frame, not the PV.
                kwargs.setdefault("push_frame", lambda push: None)
        viewer = NTNDAViewerWidget(**kwargs)
        self._viewers_by_name.setdefault(name, []).append(viewer)
        self._viewer_names[viewer] = name
        self.viewers_changed.emit()
        if signals:
            self._subscribe_camera_readbacks(viewer, signals)
        return viewer

    def _subscribe_images(self, name: str) -> bool:
        """Show each image in ``name``'s image signal; whether there is one."""
        if name in self._image_subscriptions:
            return True
        relative = self._image_signals.get(name)
        if relative is None:
            return False
        path = f"{name}.{relative}"
        try:
            token = self._re_client.subscribe_reading(
                path,
                lambda reading: self.show_frame(name, np.asarray(reading["value"])),
            )
        except KeyError:
            return False  # not in the device registry
        self._image_subscriptions[name] = token
        return True

    def _mock_camera_signals(self, name: str) -> dict[str, tuple[str, Any]]:
        """Each camera control's signal path and registry node, if registered."""
        registry = self._re_client.device_registry
        found = {}
        for key, relative in self._camera_signals[name].items():
            path = f"{name}.{relative}"
            try:
                node = registry.node(path)
            except KeyError:
                continue
            if node is not None:
                found[key] = (path, node)
        return found

    def _mock_camera_controls(
        self, signals: Mapping[str, tuple[str, Any]]
    ) -> CameraControls:
        """Camera controls that set their signals through the client."""
        fields: dict[str, Any] = {}
        for key, (path, node) in signals.items():
            if key not in _CAMERA_FIELDS or "Movable" not in node.protocols:
                continue
            # Acquire's put completes only when acquisition ends: don't wait.
            wait = key != "acquiring"
            fields[_CAMERA_FIELDS[key]] = functools.partial(
                self._set_camera, path, wait=wait
            )
            set_type = node.set_type or {}
            if key in _CAMERA_CHOICES and set_type.get("kind") == "enum":
                choices = tuple(str(c["value"]) for c in set_type["choices"])
                if choices:
                    fields[_CAMERA_CHOICES[key]] = choices
        return CameraControls(**fields)

    def _set_camera(self, path: str, value: Any, wait: bool = True) -> None:
        try:
            future = self._re_client.set_value(path, value, wait=wait)
        except (KeyError, TypeError) as error:
            logger.warning("Can't set %s to %r: %s", path, value, error)
            return

        def report(done):
            if done.exception() is not None:
                logger.warning(
                    "Setting %s to %r failed: %s", path, value, done.exception()
                )

        future.add_done_callback(report)

    def _subscribe_camera_readbacks(
        self, viewer: NTNDAViewerWidget, signals: Mapping[str, tuple[str, Any]]
    ) -> None:
        tokens = []
        for key, (path, node) in signals.items():
            if "Subscribable" not in node.protocols:
                continue
            callback = functools.partial(_show_camera_readback, viewer, key)
            tokens.append(self._re_client.subscribe_reading(path, callback))
        self._camera_subscriptions[viewer] = tokens

    def _unsubscribe_camera_readbacks(self, viewer: NTNDAViewerWidget) -> None:
        for token in self._camera_subscriptions.pop(viewer, []):
            self._re_client.unsubscribe_reading(token)

    def _tab_position(self, name: str) -> int:
        """Index that keeps tabs in the order the detectors were given."""
        order = list(self._detectors)
        return sum(1 for other in order[: order.index(name)] if other in self._viewers)

    def closeEvent(self, event):
        self._catalog.stop()
        for window in list(self._windows.values()):
            window.close()
        for viewer in self._running:
            viewer.disconnect_stream()
        self._running.clear()
        for viewer in list(self._camera_subscriptions):
            self._unsubscribe_camera_readbacks(viewer)
        for token in self._image_subscriptions.values():
            self._re_client.unsubscribe_reading(token)
        self._image_subscriptions.clear()
        super().closeEvent(event)


def _show_camera_readback(
    viewer: NTNDAViewerWidget, key: str, reading: Mapping[str, Any]
) -> None:
    """Show a camera signal's reading in ``viewer``; called from any thread."""
    value = reading["value"]
    if isinstance(value, Enum):
        value = value.value
    try:
        viewer.set_camera_readbacks(**{key: value})
    except RuntimeError:
        pass  # The viewer was deleted before its subscription ended.
