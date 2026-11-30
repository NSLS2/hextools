import os
import threading
import time
from collections.abc import Iterable

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.misc.service_status import (  # noqa: E402
    QtServiceStatus,
    ServiceAction,
    ServiceActionError,
    ServiceBackend,
    ServiceMetrics,
    ServiceState,
    ServiceStatus,
)


class FakeService(ServiceBackend):
    def __init__(
        self,
        *,
        actions: Iterable[ServiceAction] = tuple(ServiceAction),
        refuse: bool = False,
        state: ServiceState = ServiceState.RUNNING,
    ):
        self.state = state
        self._actions = frozenset(actions)
        self._refuse = refuse
        self._stop_logs = threading.Event()
        self._started = time.time() - 3700
        self._cpu = 0.0

    @property
    def name(self) -> str:
        return "fake"

    @property
    def actions(self):
        return self._actions

    def status(self) -> ServiceStatus:
        self._cpu += 0.01
        metrics = ServiceMetrics(
            started_at=self._started,
            cpu_seconds=self._cpu,
            memory_bytes=3 * 1024**2,
            memory_peak_bytes=5 * 1024**2,
            tasks=4,
        )
        return ServiceStatus(
            self.state, details=f"Fake is {self.state.value}", metrics=metrics
        )

    def run_action(self, action):
        if self._refuse:
            raise ServiceActionError("Access denied", not_authorized=True)
        self.state = (
            ServiceState.STOPPED
            if action is ServiceAction.STOP
            else ServiceState.RUNNING
        )

    def follow_logs(self, lines):
        yield "hello from fake"
        self._stop_logs.wait()

    def stop_following_logs(self):
        self._stop_logs.set()


@pytest.fixture(autouse=True)
def _app():
    if QApplication.instance() is None:
        QApplication([])


def _wait_for(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        QApplication.processEvents()
        time.sleep(0.01)


def _enabled(widget: QtServiceStatus) -> set[ServiceAction]:
    buttons = widget._buttons  # noqa: SLF001
    return {action for action, button in buttons.items() if button.isEnabled()}


def test_offers_only_the_actions_that_fit_the_state():
    service = FakeService()
    widget = QtServiceStatus(service, confirm=False, poll_period=0.05)
    try:
        _wait_for(
            lambda: _enabled(widget) == {ServiceAction.STOP, ServiceAction.RESTART}
        )
        _wait_for(lambda: "hello from fake" in widget._log.toPlainText())  # noqa: SLF001
        assert widget._details.toPlainText() == "Fake is running"  # noqa: SLF001

        widget.run_action(ServiceAction.STOP)
        _wait_for(lambda: widget.status.state is ServiceState.STOPPED)
        _wait_for(lambda: _enabled(widget) == {ServiceAction.START})
    finally:
        widget.close()


def test_monitor_only_service_shows_status_and_logs_with_buttons_greyed_out():
    widget = QtServiceStatus(FakeService(actions=()), poll_period=0.05)
    try:
        _wait_for(lambda: widget.status.state is ServiceState.RUNNING)
        _wait_for(lambda: "hello from fake" in widget._log.toPlainText())  # noqa: SLF001
        assert _enabled(widget) == set()
    finally:
        widget.close()


def test_refused_action_greys_out_the_buttons():
    widget = QtServiceStatus(FakeService(refuse=True), confirm=False)
    try:
        _wait_for(
            lambda: _enabled(widget) == {ServiceAction.STOP, ServiceAction.RESTART}
        )
        widget.run_action(ServiceAction.RESTART)
        _wait_for(lambda: not widget._error.isHidden())  # noqa: SLF001
        assert "Access denied" in widget._error.text()  # noqa: SLF001
        _wait_for(lambda: _enabled(widget) == set())
    finally:
        widget.close()


@pytest.mark.parametrize(
    ("start_if_stopped", "actions", "expected"),
    [
        (True, tuple(ServiceAction), ServiceState.RUNNING),
        (False, tuple(ServiceAction), ServiceState.STOPPED),
        (True, (), ServiceState.STOPPED),  # monitor-only: can't start it
    ],
)
def test_starts_a_stopped_service_on_opening_only_if_asked(
    start_if_stopped, actions, expected
):
    service = FakeService(state=ServiceState.STOPPED, actions=actions)
    widget = QtServiceStatus(
        service, start_if_stopped=start_if_stopped, poll_period=0.05
    )
    try:
        _wait_for(lambda: widget.status.state is not ServiceState.UNKNOWN)
        _wait_for(lambda: widget._action is None)  # noqa: SLF001
        time.sleep(0.2)
        QApplication.processEvents()
        assert service.state is expected
    finally:
        widget.close()
