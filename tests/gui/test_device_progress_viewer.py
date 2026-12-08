import os
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.device_progress_viewer import QtReWaitingHookMonitor  # noqa: E402


class _Client:
    def subscribe_progress(self, callback):
        return 0

    def unsubscribe_progress(self, token):
        pass


def _height_with_bars(monitor: QtReWaitingHookMonitor, count: int) -> int:
    for i in range(count):
        monitor._handle_progress_msg({"name": f"m{i}", "current": 0.5})  # noqa: SLF001
    # Bars added to a shown widget are shown on a queued event.
    QApplication.processEvents()
    height = monitor.sizeHint().height()
    monitor._handle_progress_msg({"completed": True})  # noqa: SLF001
    QApplication.processEvents()
    return height


@pytest.mark.parametrize(("reserved_bars", "steady_up_to"), [(0, 0), (1, 1), (2, 2)])
def test_reserves_space_for_progress_bars(reserved_bars, steady_up_to):
    if QApplication.instance() is None:
        QApplication([])
    client: Any = _Client()
    monitor = QtReWaitingHookMonitor(client, reserved_bars=reserved_bars)
    monitor.show()
    try:
        heights = [_height_with_bars(monitor, n) for n in range(4)]
        # No resizing while at most reserved_bars bars are shown, growth after.
        assert len(set(heights[: steady_up_to + 1])) == 1
        assert heights[steady_up_to] < heights[steady_up_to + 1]
    finally:
        monitor.close()


def test_finished_bars_are_hidden_at_once():
    if QApplication.instance() is None:
        QApplication([])
    client: Any = _Client()
    monitor = QtReWaitingHookMonitor(client)
    monitor.show()
    try:
        monitor._handle_progress_msg({"name": "pitch", "current": 0.5})  # noqa: SLF001
        QApplication.processEvents()
        (bar,) = monitor._progress_bars.values()  # noqa: SLF001
        assert bar.isVisible()
        monitor._handle_progress_msg({"completed": True})  # noqa: SLF001
        # Without returning to the event loop, as while the next plan runs.
        assert not bar.isVisible()
    finally:
        monitor.close()
