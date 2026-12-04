import logging
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy.QtWidgets")

from ophyd_async.core import init_devices  # noqa: E402
from ophyd_async.sim import PatternGenerator, SimMotor, SimPointDetector  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

import hextools.plans.examples as examples  # noqa: E402
from hextools.gui.plan_widget import QtPlanWidget  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402

_PLANS = [name for name in examples.__all__ if name.startswith("example_")]


@pytest.fixture
def namespace(RE):
    if QApplication.instance() is None:
        QApplication([])
    with init_devices():
        det = SimPointDetector(PatternGenerator())
        motor = SimMotor()
    # As the profile star-imports them, records included.
    names = {name: getattr(examples, name) for name in examples.__all__}
    return {"RE": RE, "det": det, "motor": motor, **names}


@pytest.mark.parametrize("plan", _PLANS)
def test_every_example_plan_gets_a_form_in_parameter_order(namespace, plan):
    client = InProcessRunEngineClient(namespace)
    entry = client.plan_catalog[plan]
    assert entry.gui_supported
    widget = QtPlanWidget(client, plan)
    try:
        assert list(widget.fields) == [p.name for p in entry.parameters]
    finally:
        widget.close()


def test_a_filled_nested_form_runs_the_plan(namespace, monkeypatch, caplog):
    ran: list[str] = []
    monkeypatch.setattr("hextools.gui._ipython.run_in_ipython", ran.append)
    client = InProcessRunEngineClient(namespace)
    widget = QtPlanWidget(client, "example_deeply_nested")
    try:
        spec = widget.fields["spec"]
        spec.fields["detectors"].set_value(["det"])
        spec.fields["axes"].set_value(
            [{"motor": "motor", "region": {"start": 0.0, "stop": 1.0, "num": 3}}]
        )
        spec.fields["exposure"].fields["time"].set_value(0.5)
        widget._on_submit_clicked()
        QApplication.processEvents()
        (call,) = ran
        assert "Axis(motor=motor, region=Region(start=0.0, stop=1.0, num=3)" in call

        with caplog.at_level(logging.INFO, logger=examples.__name__):
            exec(call, namespace)
        assert "Exposure(time=0.5, frames=1, combine='Average')" in caplog.text
    finally:
        widget.close()
