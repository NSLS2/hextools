import enum
import functools
import os
import time
from dataclasses import dataclass
from typing import Annotated

import pytest
from annotated_types import Ge

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication, QLabel  # noqa: E402

from hextools.catalog import Inline  # noqa: E402
from hextools.gui.job_form_widget import QtJobFormWidget  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402


class Method(enum.Enum):
    ELLIPSE = "ellipse"
    LINEAR = "linear"


@dataclass(frozen=True)
class Crop:
    """Pixels cropped.

    Attributes
    ----------
    top : int
        From the top.
    """

    top: int = 500
    left: int = 0


def scan(
    camera: str,
    exposure_time: float,
    method: Method = Method.ELLIPSE,
    num: Annotated[int, Ge(37)] = 37,
    crop: Annotated[Crop, Inline()] = Crop(),  # noqa: B008
) -> dict:
    """Scan.

    Parameters
    ----------
    camera : str
        Which camera.
    exposure_time : float
        Seconds per frame.
    """
    return {
        "camera": camera,
        "exposure_time": exposure_time,
        "method": method,
        "num": num,
        "crop": crop,
    }


def _args(camera="cam1", exposure_time=0.1, **kwargs) -> dict:
    return scan(camera, exposure_time, **kwargs)


@pytest.fixture
def client(RE):
    QApplication.instance() or QApplication([])
    return InProcessRunEngineClient({"RE": RE})


def _form(client, results, job=scan, **kwargs) -> QtJobFormWidget:
    return QtJobFormWidget(
        client,
        job,
        on_exit=results.append,
        value_callbacks={"camera": lambda: "cam1"},
        **kwargs,
    )


def _run(form: QtJobFormWidget, results: list) -> None:
    assert form.run() is not None
    assert not form.button.isEnabled()
    deadline = time.monotonic() + 5
    while not results or form.running:
        assert time.monotonic() < deadline
        QApplication.processEvents()
        time.sleep(0.01)


def test_the_form_has_a_field_per_parameter_with_defaults(client):
    form = _form(client, [])
    assert list(form.fields) == ["camera", "exposure_time", "method", "num", "crop"]
    assert form.fields["camera"].hidden  # from its callback
    assert form.log_view is not None and form.log_view.title() == "Scan Log"
    assert "Seconds per frame." in form.fields["exposure_time"].toolTip()
    assert form.arguments() is None  # the exposure is required
    form.fields["exposure_time"].set_value(0.1)
    assert form.arguments() == {
        "camera": "cam1",
        "exposure_time": 0.1,
        "method": Method.ELLIPSE,
        "num": 37,
        "crop": Crop(),
    }
    form.fields["num"].set_value(5)
    assert form.arguments() is None  # below the minimum


def test_running_passes_the_parameters_as_their_types(client):
    results: list[dict] = []
    form = _form(client, results)
    form.set_values(
        {"exposure_time": 0.5, "method": "linear", "crop": {"top": 10, "left": 2}}
    )
    _run(form, results)
    assert results == [_args(exposure_time=0.5, method=Method.LINEAR, crop=Crop(10, 2))]
    assert form.button.isEnabled()


def test_bound_arguments_get_no_input_and_names_dont_clash(client):
    def job(context: object, title: str, logger: str = "") -> tuple:
        return context, title, logger

    results: list[tuple] = []
    form = QtJobFormWidget(
        client, functools.partial(job, "ctx"), on_exit=results.append
    )
    assert list(form.fields) == ["title", "logger"]
    form.set_values({"title": "hello", "logger": "x"})
    _run(form, results)
    assert results == [("ctx", "hello", "x")]


def test_a_callback_for_no_field_is_refused(client):
    with pytest.raises(ValueError, match="no parameter 'detector'"):
        QtJobFormWidget(client, scan, value_callbacks={"detector": lambda: "x"})


def test_a_failure_is_shown_beside_the_button(client, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)

    def fail(camera: str, exposure_time: float):
        raise ValueError("no sphere detected")

    form = QtJobFormWidget(client, fail, value_callbacks={"camera": lambda: "c"})
    form.set_values({"exposure_time": 0.1})
    assert form.run() is not None
    deadline = time.monotonic() + 5
    while form.running:
        assert time.monotonic() < deadline
        QApplication.processEvents()
        time.sleep(0.01)
    status = form._status_label.text()  # noqa: SLF001
    assert status == "Failed: ValueError: no sphere detected"


def test_an_inline_dataclass_field_is_on_one_line(client):
    form = _form(client, [])
    crop = form.fields["crop"]
    assert not crop.wide  # one row of the form
    labels = [w.text() for w in crop.findChildren(QLabel) if w.isVisibleTo(crop)]
    assert labels == ["Top:", "Left:"]
    form.set_values({"exposure_time": 0.1, "crop": {"top": 7, "left": 3}})
    assert form.arguments() == _args(crop=Crop(7, 3))
