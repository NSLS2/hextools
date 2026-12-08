import enum
import os
import time
from dataclasses import dataclass, field
from typing import Annotated

import pytest
from annotated_types import Ge

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtWidgets import QApplication, QLabel  # noqa: E402

from hextools.catalog import Inline  # noqa: E402
from hextools.gui.job_form import QtJobForm  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402


class Method(enum.Enum):
    ELLIPSE = "ellipse"
    LINEAR = "linear"


@dataclass
class Crop:
    """Pixels cropped.

    Attributes
    ----------
    top : int
        From the top.
    """

    top: int = 500
    left: int = 0


@dataclass
class Params:
    """Scan parameters.

    Attributes
    ----------
    exposure_time : float
        Seconds per frame.
    """

    camera: str
    exposure_time: float
    method: Method = Method.ELLIPSE
    num: Annotated[int, Ge(37)] = 37
    crop: Annotated[Crop, Inline()] = field(default_factory=Crop)


@pytest.fixture
def client(RE):
    QApplication.instance() or QApplication([])
    return InProcessRunEngineClient({"RE": RE})


def _form(client, results, **kwargs) -> QtJobForm:
    return QtJobForm(
        client,
        Params,
        lambda p: p,
        on_exit=results.append,
        value_callbacks={"camera": lambda: "cam1"},
        **kwargs,
    )


def _run(form: QtJobForm, results: list) -> None:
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
    assert form.log_view is not None and form.log_view.title() == "Params Log"
    assert "Seconds per frame." in form.fields["exposure_time"].toolTip()
    assert form.value() is None  # the exposure is required
    form.fields["exposure_time"].set_value(0.1)
    assert form.value() == Params("cam1", 0.1)
    form.fields["num"].set_value(5)
    assert form.value() is None  # below the minimum


def test_running_passes_the_parameters_as_their_types(client):
    results: list[Params] = []
    form = _form(client, results)
    form.set_values(
        {"exposure_time": 0.5, "method": "linear", "crop": {"top": 10, "left": 2}}
    )
    _run(form, results)
    assert results == [Params("cam1", 0.5, Method.LINEAR, 37, Crop(10, 2))]
    assert form.button.isEnabled()


def test_a_callback_for_no_field_is_refused(client):
    with pytest.raises(ValueError, match="no parameter 'detector'"):
        QtJobForm(client, Params, print, value_callbacks={"detector": lambda: "x"})


def test_a_failure_is_shown_under_the_button(client, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)

    def fail(p: Params):
        raise ValueError("no sphere detected")

    form = QtJobForm(client, Params, fail, value_callbacks={"camera": lambda: "c"})
    form.set_values({"exposure_time": 0.1})
    assert form.run() is not None
    deadline = time.monotonic() + 5
    while form.running:
        assert time.monotonic() < deadline
        QApplication.processEvents()
        time.sleep(0.01)
    assert form._status.text() == "Failed: ValueError: no sphere detected"  # noqa: SLF001


def test_an_inline_dataclass_field_is_on_one_line(client):
    form = _form(client, [])
    crop = form.fields["crop"]
    assert not crop.wide  # one row of the form
    labels = [w.text() for w in crop.findChildren(QLabel) if w.isVisibleTo(crop)]
    assert labels == ["Top:", "Left:"]
    form.set_values({"exposure_time": 0.1, "crop": {"top": 7, "left": 3}})
    assert form.value() == Params("cam1", 0.1, crop=Crop(7, 3))
