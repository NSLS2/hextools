"""The generic data-acquisition window, built from a beamline's :class:`GuiSpec`.

A beamline package defines a spec (its technique tabs, shutters, status window,
proposal system and profiles) and launches the GUI with
:func:`main`, e.g. ``main("mybeamline.gui_config:SPEC")``. Nothing here may
import a beamline package; ``tests/gui/test_gui_is_generic.py`` checks that.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import os
import time as ttime
from pathlib import Path
from typing import Any

import IPython
from IPython.terminal.interactiveshell import TerminalInteractiveShell
from qtpy import shiboken
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from tiled.structures.core import Spec

from hextools.gui._client_signals import QtRunEngineState
from hextools.gui._theme import apply_bnl_theme, saved_theme
from hextools.gui.available_devices import QtAvailableDevices
from hextools.gui.device_progress_viewer import QtReWaitingHookMonitor
from hextools.gui.misc import QtWeatherWidget
from hextools.gui.plan_status import (
    QtPlanExecutionView,
    QtPlanHistory,
    QtPlanLogView,
    QtPlanStatus,
)
from hextools.gui.plan_widget import QtPlanWidget
from hextools.gui.proposal_info import QtProposalInfo
from hextools.gui.queue_controls import QtQueueControls
from hextools.gui.queue_editor import QtQueuePage
from hextools.gui.re_execution_controls import QtReExecutionControls
from hextools.gui.run_engine_clients import (
    InProcessRunEngineClient,
    RunEngineClient,
)
from hextools.gui.scan_browser import QtScanBrowser
from hextools.gui.shutter_status import QtShutterStatus
from hextools.gui.signal_status_group import QtBeamlineStatus
from hextools.gui.spec import GuiSpec, load_spec
from hextools.gui.theme_switch import QtThemeAction
from hextools.utils.proposals import MockProposalClient, ProposalClient

from ._event_loop import get_our_app_name
from ._threading import wait_for_workers_to_quit


def state_file(spec: GuiSpec, stem: str) -> Path:
    """``$XDG_STATE_HOME/<spec.state_dir>/<stem>[_mock].json``."""
    state_home = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    name = f"{stem}_mock.json" if spec.is_mock() else f"{stem}.json"
    return Path(state_home) / spec.state_dir / name


def plan_tabs(re_client: RunEngineClient, plans: dict[str, str]) -> QTabWidget:
    """Tabs of :class:`QtPlanWidget`, by tab label to plan name."""
    tabs = QTabWidget()
    for label, plan in plans.items():
        tabs.addTab(QtPlanWidget(re_client, plan), label)
    return tabs


class QtTabbedTechniqueSelector(QWidget):
    """Container with shared RE controls, technique tabs, and progress bars.

    The shared RE controls are on top, the spec's technique tabs then the generic
    tabs in the middle, and the shared live progress bars along the bottom.
    ``proposal_client`` defaults to the spec's, else made-up proposals.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        spec: GuiSpec,
        tiled_client: Any = None,
        *args,
        proposal_client: ProposalClient | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._re_client = re_client

        vbox = QVBoxLayout()

        # Shared top row: weather, metadata, RE and queue controls, plan status and
        # shutters.
        controls = QHBoxLayout()
        controls.addWidget(QtWeatherWidget())
        if proposal_client is None:
            proposal_client = (
                spec.proposal_client(re_client)
                if spec.proposal_client is not None
                else MockProposalClient()
            )
        assert proposal_client is not None
        self.proposal_info = QtProposalInfo(re_client, proposal_client)
        # Wide enough for long titles without stretching across a full screen.
        self.proposal_info.setMaximumWidth(800)
        # Spare width goes to the proposal first, then to the gap before shutters.
        controls.addWidget(self.proposal_info, stretch=100)
        controls.addWidget(QtReExecutionControls(re_client))
        controls.addWidget(QtQueueControls(re_client))
        controls.addWidget(QtPlanStatus(re_client))
        controls.addStretch(1)
        if spec.shutter_controls is not None:
            shutters, shutter_plan = spec.shutter_controls(re_client.device_registry)
            controls.addWidget(QtShutterStatus(re_client, shutters, shutter_plan))
        vbox.addLayout(controls)

        # Technique tabs, then the generic ones.
        tabs = QTabWidget()
        tabs.setObjectName("mainViewerTabs")
        tabs.setTabPosition(QTabWidget.TabPosition.West)
        self.technique_views: dict[str, QWidget] = {}
        for technique in spec.techniques:
            view = technique.factory(re_client)
            self.technique_views[technique.title] = view
            tabs.addTab(view, technique.title)
        self._available_devices = QtAvailableDevices(re_client)
        tabs.addTab(self._available_devices, "Available Devices")
        execution_view = QtPlanExecutionView(re_client)
        tabs.addTab(execution_view, "Plan Execution")
        self.scan_browser: QtScanBrowser | None = None
        if tiled_client is not None:
            # Every run has the BlueskyRun spec, so selecting it finds all runs.
            self.scan_browser = QtScanBrowser(
                tiled_client,
                [Spec("BlueskyRun", version="3.0"), *spec.run_specs],
                re_client,
            )
            tabs.addTab(self.scan_browser, "Scan Browser")
        self.plan_history = QtPlanHistory(re_client)
        tabs.addTab(self.plan_history, "History")
        tabs.addTab(QtQueuePage(re_client), "Queue")
        tabs.addTab(QtPlanLogView(re_client), "Log")

        vbox.addWidget(tabs, stretch=1)

        # Shared live per-device progress bars pinned to the bottom.
        vbox.addWidget(QtReWaitingHookMonitor(re_client))

        self.setLayout(vbox)


def _end_ipython_session() -> None:
    """Make the attached IPython shell exit, without waiting for a keypress."""
    ipython = IPython.get_ipython()
    # Only a terminal session; a Jupyter kernel's shell has ask_exit too, and
    # is left running.
    if not isinstance(ipython, TerminalInteractiveShell):
        return
    ipython.ask_exit()
    pt_app = getattr(ipython, "pt_app", None)
    if pt_app is None or not pt_app.app.is_running:
        return
    # Qt runs inside prompt_toolkit's input hook, which only returns when its
    # event loop is woken; call_soon_threadsafe wakes it.
    asyncio.get_running_loop().call_soon_threadsafe(pt_app.app.exit, "")


class _MainWindow(QMainWindow):
    """A ``QMainWindow`` that calls ``on_close`` before Qt deletes its children."""

    def __init__(self, on_close):
        super().__init__()
        self._on_close = on_close

    def closeEvent(self, event):
        self._on_close()
        super().closeEvent(event)


class QtDataAcquisitionWindow:
    """Application window that contains the menu bar and viewer.

    Parameters
    ----------
    re_client : RunEngineClient
        Drives the RunEngine and reads the devices.
    spec : GuiSpec
        What is specific to the beamline.
    tiled_client : tiled client, optional
        Where the Scan Browser finds runs; without one, it isn't shown.
    proposal_client : ProposalClient, optional
        Lists and looks up the proposals offered by Change Proposal. Default:
        the spec's, else made-up proposals.

    Attributes
    ----------
    file_menu : qtpy.QtWidgets.QMenu
        File menu.
    help_menu : qtpy.QtWidgets.QMenu
        Help menu.
    main_menu : qtpy.QtWidgets.QMainWindow.menuBar
        Main menubar.
    qt_widget : QtViewer
        Contained viewer widget.
    view_menu : qtpy.QtWidgets.QMenu
        View menu.
    window_menu : qtpy.QtWidgets.QMenu
        Window menu.
    """

    def __init__(
        self,
        re_client: RunEngineClient,
        spec: GuiSpec,
        tiled_client: Any = None,
        *,
        proposal_client: ProposalClient | None = None,
        show: bool = True,
        end_ipython_on_close: bool = False,
    ):
        self.spec = spec
        self.qt_widget = QtTabbedTechniqueSelector(
            re_client, spec, tiled_client, proposal_client=proposal_client
        )

        self._torn_down = False
        self._end_ipython_on_close = end_ipython_on_close
        self._qt_window = _MainWindow(on_close=self._teardown)
        self._qt_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._qt_window.setWindowTitle(spec.title)
        self._qt_window.setUnifiedTitleAndToolBarOnMac(True)
        self._qt_center = QWidget(self._qt_window)

        self._qt_window.setCentralWidget(self._qt_center)
        self._qt_center.setLayout(QHBoxLayout())
        self._status_bar = QStatusBar()
        self._qt_window.setStatusBar(self._status_bar)

        self._re_client = re_client
        # A label, not showMessage(): hovering menu items clears the status bar's
        # message.
        self._re_state_label = QLabel(self._re_state_text())
        self._status_bar.addWidget(self._re_state_label)
        self._help = QLabel("")
        self._status_bar.addPermanentWidget(self._help)
        self._build_menus()
        self._re_state = QtRunEngineState(re_client, self._qt_window)
        self._re_state.changed.connect(lambda *_: self._update_re_state())

        layout = self._qt_center.layout()
        if layout is not None:
            layout.addWidget(self.qt_widget)
        else:
            raise RuntimeError("Failed to get layout for central widget.")

        # self._add_viewer_dock_widget(self.qt_widget.dockConsole)
        # self._add_viewer_dock_widget(self.qt_widget.dockLayerControls)
        # self._add_viewer_dock_widget(self.qt_widget.dockLayerList)

        # self.qt_widget.viewer.events.status.connect(self._status_changed)
        # self.qt_widget.viewer.events.help.connect(self._help_changed)
        # self.qt_widget.viewer.events.title.connect(self._title_changed)
        # self.qt_widget.viewer.events.palette.connect(self._update_palette)

        # In IPython the session can end with the window still open.
        atexit.register(self._close_at_exit)

        if show:
            self.show()

    def _close_at_exit(self):
        # IPython is already exiting; don't ask it again.
        self._end_ipython_on_close = False
        self._qt_window.close()

    def _teardown(self):
        """Undo what the GUI attached outside itself: RunEngine hooks, child process."""
        if self._torn_down:
            return
        self._torn_down = True
        atexit.unregister(self._close_at_exit)
        self._re_state.stop()
        if self._beamline_status is not None:
            self._beamline_status.close()
        # WA_DeleteOnClose deletes the children without sending them closeEvent.
        for widget in self._qt_window.findChildren(QWidget):
            # Closing one widget can delete others (pyqtgraph deletes its viewport).
            if shiboken.isValid(widget):
                widget.close()
        if self._end_ipython_on_close:
            _end_ipython_session()

    def _build_menus(self):
        menu_bar = self._qt_window.menuBar()

        self.file_menu = menu_bar.addMenu("&File")
        change_proposal = self.file_menu.addAction("Change Proposal…")
        change_proposal.triggered.connect(self.qt_widget.proposal_info.change_proposal)
        self.file_menu.addSeparator()
        save_history = self.file_menu.addAction("Save Plan History As…")
        save_history.triggered.connect(self._on_save_history_as)
        screenshot = self.file_menu.addAction("Take Screenshot…")
        screenshot.triggered.connect(self._on_take_screenshot)

        self.view_menu = menu_bar.addMenu("&View")
        self._beamline_status: QtBeamlineStatus | None = None
        if self.spec.status_sections is not None:
            beamline_status = self.view_menu.addAction("Beamline Status")
            beamline_status.triggered.connect(self._on_show_beamline_status)

        self.settings_menu = menu_bar.addMenu("&Settings")
        self.settings_menu.addAction(QtThemeAction(self._qt_window))

        self.help_menu = menu_bar.addMenu("&Help")
        self.help_menu.addAction("About", self._on_about)

    def _on_show_beamline_status(self):
        status_sections = self.spec.status_sections
        if status_sections is None:
            return
        if self._beamline_status is None:
            re_client = self._re_client
            # No parent: a parented window is kept above the main window.
            window = QtBeamlineStatus(
                status_sections(re_client),
                re_client,
                title=None,
            )
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.setWindowTitle(f"{self.spec.name} Beamline Status")
            window.destroyed.connect(self._on_beamline_status_destroyed)
            screen = self._qt_window.screen().availableGeometry()
            window.resize(
                min(max(window.sizeHint().width(), 1400), screen.width()),
                min(max(window.sizeHint().height(), 700), screen.height()),
            )
            self._beamline_status = window
        self._beamline_status.show()
        self._beamline_status.raise_()
        self._beamline_status.activateWindow()

    def _on_beamline_status_destroyed(self, *_):
        self._beamline_status = None

    def _on_about(self):
        import platform
        from importlib.metadata import PackageNotFoundError, version

        rows = [
            f"<tr><td><b>python</b></td><td>&nbsp;&nbsp;{platform.python_version()}</td></tr>"
        ]
        for package in self.spec.about_packages:
            try:
                ver = version(package)
            except PackageNotFoundError:
                ver = "not installed"
            rows.append(f"<tr><td><b>{package}</b></td><td>&nbsp;&nbsp;{ver}</td></tr>")
        box = QMessageBox(
            QMessageBox.Icon.Information,
            f"About {self.spec.title}",
            f"<h3>{self.spec.title}</h3><table>{''.join(rows)}</table>",
            QMessageBox.StandardButton.Ok,
            self._qt_window,
        )
        box.exec()

    def _on_save_history_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self._qt_window,
            "Save Plan History As",
            str(Path.home() / "plan_history.json"),
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return
        try:
            self._re_client.save_history(path)
        except OSError as ex:
            QMessageBox.critical(
                self._qt_window, "Save failed", f"Couldn't save plan history:\n{ex}"
            )
            return
        self._status_bar.showMessage(f"Plan history saved to {path}", 5000)

    def _on_take_screenshot(self):
        # Grab before the file dialog opens, so it isn't in the picture.
        pixmap = self._qt_window.grab()
        stamp = ttime.strftime("%Y%m%d_%H%M%S")
        default = Path.home() / f"{self.spec.name.lower()}_daq_screenshot_{stamp}.png"
        path, _ = QFileDialog.getSaveFileName(
            self._qt_window, "Save Screenshot", str(default), "PNG images (*.png)"
        )
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        if not pixmap.save(path, "PNG"):
            QMessageBox.critical(
                self._qt_window, "Save failed", f"Couldn't save screenshot to:\n{path}"
            )
            return
        self._status_bar.showMessage(f"Screenshot saved to {path}", 5000)

    def _update_re_state(self):
        self._re_state_label.setText(self._re_state_text())

    def _re_state_text(self) -> str:
        return f"RunEngine: {self._re_client.state.capitalize()}"

    def resize(self, width, height):
        """Resize the window.

        Parameters
        ----------
        width : int
            Width in logical pixels.
        height : int
            Height in logical pixels.
        """
        self._qt_window.resize(width, height)

    def show(self):
        """Resize, show, and bring forward the window."""
        self._qt_window.resize(1650, 1280)
        self._qt_window.show()

        # We want to call Window._qt_window.raise_() in every case *except*
        # when instantiating a viewer within a gui_qt() context for the
        # _first_ time within the Qt app's lifecycle.
        #
        # `app_name` will be ours iff the application was instantiated in
        # gui_qt(). isActiveWindow() will be True if it is the second time a
        # _qt_window has been created. See #732
        app = QApplication.instance()
        if app is None:
            raise RuntimeError("Failed to get QApplication instance.")
        app_name = app.applicationName()
        if app_name != get_our_app_name() or self._qt_window.isActiveWindow():
            self._qt_window.raise_()  # for macOS
            self._qt_window.activateWindow()  # for Windows

    def _status_changed(self, event):
        """Update status bar.

        Parameters
        ----------
        event : qtpy.QtCore.QEvent
            Event from the Qt context.
        """
        self._status_bar.showMessage(event.text)

    def _title_changed(self, event):
        """Update window title.

        Parameters
        ----------
        event : qtpy.QtCore.QEvent
            Event from the Qt context.
        """
        self._qt_window.setWindowTitle(event.text)

    def _help_changed(self, event):
        """Update help message on status bar.

        Parameters
        ----------
        event : qtpy.QtCore.QEvent
            Event from the Qt context.
        """
        self._help.setText(event.text)

    def close(self):
        """Close the viewer window and cleanup sub-widgets."""
        # on some versions of Darwin, exiting while fullscreen seems to tickle
        # some bug deep in NSWindow.  This forces the fullscreen keybinding
        # test to complete its draw cycle, then pop back out of fullscreen.
        if self._qt_window.isFullScreen():
            self._qt_window.showNormal()
            for _i in range(8):
                ttime.sleep(0.1)
                QApplication.processEvents()
        self.qt_widget.close()
        self._qt_window.close()
        wait_for_workers_to_quit()
        del self._qt_window


def launch_local_viewer(spec: GuiSpec | str, end_ipython_on_close: bool = False):
    """Create and return the GUI in in-process (local) mode.

    Intended to be run from within an IPython session that already has the
    RunEngine (``RE``) and devices loaded, so the plan widget can execute plans
    via ``RE(plan(...))``. ``spec`` is a :class:`GuiSpec` or its
    ``"package.module:NAME"``. With ``end_ipython_on_close``, closing the window
    also ends that IPython session (what :func:`main` does, since it started it).
    """
    if isinstance(spec, str):
        spec = load_spec(spec)
    # IPython's Qt event loop hook runs after startup, so create the
    # QApplication now to build widgets safely.
    app = QApplication.instance() or QApplication([])
    apply_bnl_theme(app, saved_theme())
    user_ns = IPython.get_ipython().user_ns
    history_file = os.environ.get(spec.plan_history_env) or state_file(
        spec, "plan_history"
    )
    queue_file = os.environ.get(spec.plan_queue_env) or state_file(spec, "plan_queue")
    return QtDataAcquisitionWindow(
        InProcessRunEngineClient(
            user_ns,
            logger_name=spec.logger_name,
            history_file=history_file,
            queue_file=queue_file,
            mock=spec.is_mock(),
        ),
        spec,
        user_ns.get("tiled_reading_client") or user_ns.get("c"),
        end_ipython_on_close=end_ipython_on_close,
    )


def main(spec_ref: str, argv: list[str] | None = None) -> None:
    """Start IPython on one of the spec's profiles with the GUI attached.

    ``spec_ref`` names the :class:`GuiSpec` as ``"package.module:NAME"``, so the
    IPython session can load it again after the profile has run.
    """
    spec = load_spec(spec_ref)
    parser = argparse.ArgumentParser(description=spec.title)
    parser.add_argument(
        "--profile",
        default=spec.default_profile,
        help="Profile to start IPython on, with the GUI attached, running plans"
        " via RE(plan(...)).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run devices in mock/simulation mode.",
    )
    parser.add_argument(
        "--history-file",
        default=None,
        help="JSON file to save plan history to as plans finish, and to load it"
        f" from on startup (default: ~/.local/state/{spec.state_dir}/"
        "plan_history.json, or plan_history_mock.json with --mock). Can also be"
        f" set with {spec.plan_history_env}.",
    )
    parser.add_argument(
        "--queue-file",
        default=None,
        help="JSON file to save the plan queue to as it changes, and to load it"
        f" from on startup (default: ~/.local/state/{spec.state_dir}/"
        "plan_queue.json, or plan_queue_mock.json with --mock). Can also be set"
        f" with {spec.plan_queue_env}.",
    )
    parser.add_argument(
        "--keep-ipython",
        action="store_true",
        help="Keep the IPython session open when the GUI window is closed"
        " (by default, closing the window also ends it).",
    )
    args = parser.parse_args(argv)

    os.environ.update(spec.environment)
    if args.mock:
        os.environ.update(spec.mock_environment)
    if args.history_file:
        # An env var, so it reaches the GUI built later inside the IPython session.
        os.environ[spec.plan_history_env] = args.history_file
    if args.queue_file:
        os.environ[spec.plan_queue_env] = args.queue_file

    if spec.profile_dir is None:
        raise ValueError(f"{spec_ref} names no profile_dir to start a profile from")
    profile_path = Path(spec.profile_dir) / f"{args.profile}.py"
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_path}")

    from IPython import start_ipython
    from traitlets.config import Config

    # Mirror the environment tweaks from the pixi `start` task.
    for var in ("SESSION_MANAGER", "PYTHONPATH", "PYTHONUSERBASE"):
        os.environ.pop(var, None)
    os.environ["MPLBACKEND"] = "qtagg"

    config = Config()
    config.InteractiveShellApp.gui = "qt"
    # Run the profile first (defining RE and devices), then attach the GUI.
    # exec_lines run in order, before any command-line files.
    config.InteractiveShellApp.exec_lines = [
        f"get_ipython().run_line_magic('run', {f'-i {profile_path}'!r})",
        "from hextools.gui.window import launch_local_viewer",
        f"launch_local_viewer({spec_ref!r},"
        f" end_ipython_on_close={not args.keep_ipython})",
    ]
    config.TerminalIPythonApp.display_banner = False
    start_ipython(argv=[], config=config)
