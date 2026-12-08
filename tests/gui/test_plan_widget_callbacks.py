import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy.QtWidgets")

from bluesky.plans import count  # noqa: E402
from ophyd_async.core import init_devices  # noqa: E402
from ophyd_async.sim import PatternGenerator, SimPointDetector  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

import hextools.plans.examples as examples  # noqa: E402
from hextools.gui.plan_form_widget import QtPlanFormWidget  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.type_fields import CallbackField  # noqa: E402
from hextools.plans.examples import Exposure, Region  # noqa: E402


@pytest.fixture
def client(RE):
    if QApplication.instance() is None:
        QApplication([])
    with init_devices():
        det = SimPointDetector(PatternGenerator())
    names = {name: getattr(examples, name) for name in examples.__all__}
    return InProcessRunEngineClient({"RE": RE, "det": det, "count": count, **names})


@pytest.fixture
def ran(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr("hextools.gui._ipython.run_in_ipython", calls.append)
    return calls


def _submit(widget):
    widget._on_submit_clicked()
    QApplication.processEvents()


def test_callback_values_are_taken_on_submission(client, ran):
    det = client._namespace["det"]
    calls = []

    def detectors():
        calls.append(1)
        return [det]  # a device object, named by the registry

    widget = QtPlanFormWidget(client, "count", value_callbacks={"detectors": detectors})
    try:
        field = widget.fields["detectors"]
        assert isinstance(field, CallbackField)
        widget.show()
        QApplication.processEvents()
        assert not field.isVisible()
        assert calls == []
        widget.fields["num"].set_value(3)
        _submit(widget)
        assert calls == [1]
        (call,) = ran
        assert "detectors=[det]" in call and "num=3" in call
    finally:
        widget.close()


def test_a_dataclass_from_a_callback_is_passed_as_a_record(client, ran):
    def exposure() -> Exposure:
        return Exposure(time=0.5, frames=2)

    widget = QtPlanFormWidget(
        client, "example_records", value_callbacks={"exposure": exposure}
    )
    try:
        widget.fields["detectors"].set_value(["det"])
        _submit(widget)
        (call,) = ran
        assert "exposure=Exposure(time=0.5, frames=2, combine='Average')" in call
    finally:
        widget.close()


def test_a_return_hint_that_doesnt_fit_is_refused_at_init(client):
    def region() -> Region:
        return Region(0, 1)

    with pytest.raises(TypeError, match="returns Region, which may not fit"):
        QtPlanFormWidget(
            client, "example_records", value_callbacks={"exposure": region}
        )

    def maybe() -> int | None:
        return None

    with pytest.raises(TypeError, match="may be None"):
        QtPlanFormWidget(
            client, "example_deeply_nested", value_callbacks={"repeats": maybe}
        )


def test_a_callback_for_no_parameter_is_refused(client):
    with pytest.raises(ValueError, match="no parameter 'nope'"):
        QtPlanFormWidget(client, "count", value_callbacks={"nope": lambda: 1})


@pytest.mark.parametrize(
    ("callback", "status"),
    [
        (lambda: "lots", "'num' was given a bad value"),
        (lambda: 1 / 0, "'num' could not be found: division by zero"),
    ],
)
def test_a_bad_callback_value_is_reported_and_not_run(client, ran, callback, status):
    widget = QtPlanFormWidget(client, "count", value_callbacks={"num": callback})
    try:
        widget.fields["detectors"].set_value(["det"])
        _submit(widget)
        assert ran == []
        assert status in widget._status_label.text()
    finally:
        widget.close()
