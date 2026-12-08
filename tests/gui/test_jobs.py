import logging
import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402
from tiled.structures.core import Spec  # noqa: E402

from hextools.gui.jobs import QtLoggedJob, run_in_gui_thread  # noqa: E402
from hextools.gui.log_view import QtLogView  # noqa: E402
from hextools.gui.scan_browser import QtScanBrowser, RunSummary  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        QApplication.processEvents()
        time.sleep(0.01)


def test_a_log_view_shows_its_logger_and_children_only(app):
    view = QtLogView("hextools_test.jobs")
    logging.getLogger("hextools_test.jobs.child").warning("from the child")
    logging.getLogger("hextools_test.other").warning("from elsewhere")
    _wait_for(lambda: "from the child" in view.text())
    assert "WARNING" in view.text()
    assert "from elsewhere" not in view.text()
    view.deleteLater()


def test_a_log_view_watches_everything_by_default(app):
    view = QtLogView()
    logging.getLogger("hextools_test.anywhere").warning("seen by root")
    _wait_for(lambda: "seen by root" in view.text())
    view.deleteLater()


def test_a_job_shows_its_log_while_it_runs_then_calls_on_exit(app):
    gate = threading.Event()
    log = logging.getLogger("hextools_test.job")

    def work(x, scale):
        log.warning("working on %s", x)
        gate.wait(5)
        return x * scale

    results, finished = [], []
    parent = QWidget()
    job = QtLoggedJob(
        work,
        2,
        scale=3,
        title="Working",
        logger="hextools_test.job",
        parent=parent,
        on_exit=results.append,
    )
    job.finished.connect(finished.append)
    try:
        job.start()
        window = job.window
        assert window is not None and window.isVisible()
        assert window.windowTitle() == "Working"
        assert QApplication.overrideCursor() is not None
        assert job.log_view is not None
        _wait_for(lambda: "working on 2" in job.log_view.text())  # type: ignore
        assert job.running and not results

        gate.set()
        _wait_for(lambda: finished)
        assert results == [6]
        assert finished == [True]
        assert not window.isVisible()
        assert job.window is None and not job.running
        assert QApplication.overrideCursor() is None
    finally:
        gate.set()
        parent.close()


def test_a_failed_job_is_reported_and_skips_on_exit(app, monkeypatch):
    def fail():
        raise ValueError("no sphere")

    reported, results, finished = [], [], []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda parent, title, text: reported.append(text)
    )
    job = QtLoggedJob(fail, title="Failing", on_exit=results.append)
    job.finished.connect(finished.append)
    job.start()
    _wait_for(lambda: finished)
    assert finished == [False]
    assert "ValueError: no sphere" in reported[0]
    assert not results
    assert QApplication.overrideCursor() is None


def test_a_scan_action_button_is_disabled_while_it_runs(app):
    gate = threading.Event()
    calls, exits = [], []

    def action(uid):
        calls.append(uid)
        gate.wait(5)
        return uid.upper()

    spec = Spec("AlignmentScan")
    browser = QtScanBrowser(object(), [spec], re_client=None)  # type: ignore
    scan_action = browser.add_callback(
        spec, "Check", action, logger="hextools_test.scan", on_exit=exits.append
    )
    browser._on_results([RunSummary("abc", 1, 0.0, "scan", "success", [spec.name], {})])
    browser._table.selectRow(0)
    (action_ref, button) = browser._action_buttons[0]
    assert action_ref is scan_action
    try:
        assert button.text() == "Check" and button.isEnabled()
        button.click()
        assert not button.isEnabled()
        assert browser.run_action(scan_action, "abc") is None  # one at a time
        gate.set()
        _wait_for(lambda: exits)
        assert exits == ["ABC"]
        assert calls == ["abc"]
        assert button.isEnabled()
    finally:
        gate.set()
        browser.close()


def test_a_job_can_run_calls_on_the_gui_thread(app):
    gui_thread = threading.current_thread()
    seen, finished = [], []

    def work():
        seen.append(threading.current_thread())
        return run_in_gui_thread(lambda x: (threading.current_thread(), x * 2), 21)

    job = QtLoggedJob(work, title="GUI calls", on_exit=seen.append)
    job.finished.connect(finished.append)
    job.start()
    _wait_for(lambda: finished)
    assert finished == [True]
    worker_thread, (called_on, value) = seen
    assert worker_thread is not gui_thread
    assert called_on is gui_thread and value == 42


def test_a_job_logging_to_a_view_shows_only_its_latest_run_and_errors(app, monkeypatch):
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    view = QtLogView(watch=False)

    def fail():
        logging.getLogger("hextools_test.view_job").warning("first run")
        raise ValueError("no sphere")

    def succeed():
        logging.getLogger("hextools_test.view_job").warning("second run")

    def run(func) -> None:
        finished: list[bool] = []
        job = QtLoggedJob(
            func, title="Viewed", logger="hextools_test.view_job", log_view=view
        )
        job.finished.connect(finished.append)
        job.start()
        assert job.window is None  # no popup
        _wait_for(lambda: finished)

    run(fail)
    text = view.text()
    assert "first run" in text
    assert "Viewed failed: ValueError: no sphere" in text
    assert "Traceback" not in text
    assert "===" not in text  # the view shows just this job: no heading
    run(succeed)
    assert "first run" not in view.text()
    assert "second run" in view.text()
    view.deleteLater()
