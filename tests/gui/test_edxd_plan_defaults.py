import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import inspect

import pytest

pytest.importorskip("qtpy")

from bluesky import RunEngine
from qtpy.QtWidgets import QApplication, QCheckBox, QLineEdit

from hextools.gui.plan_form_widget import QtPlanFormWidget
from hextools.gui.run_engine_clients import InProcessRunEngineClient
from hextools.gui.type_fields import ScalarField
from hextools.plans.edxd import (
    edxd_custom_pos_list_grid,
    edxd_scan,
)


def _plan_widget(plan) -> QtPlanFormWidget:
    client = InProcessRunEngineClient({"RE": RunEngine({}), plan.__name__: plan})
    return QtPlanFormWidget(client, plan.__name__)


@pytest.mark.parametrize("plan", [edxd_scan, edxd_custom_pos_list_grid])
def test_tiff_checkbox_follows_plan_default(plan):
    app = QApplication.instance() or QApplication([])
    widget = _plan_widget(plan)
    try:
        default = inspect.signature(plan).parameters["save_as_tiff"].default
        assert default is True
        checkbox = widget.fields["save_as_tiff"].editor
        assert isinstance(checkbox, QCheckBox)
        assert checkbox.isChecked() is default
        checkbox.setChecked(False)
        assert not checkbox.isChecked()
    finally:
        widget.close()
        app.processEvents()


@pytest.mark.parametrize("plan", [edxd_scan, edxd_custom_pos_list_grid])
def test_iteration_fields_offered_with_defaults(plan):
    app = QApplication.instance() or QApplication([])
    widget = _plan_widget(plan)
    try:
        fields = {
            name: (field.kind, field.editor)
            for name, field in widget.fields.items()
            if isinstance(field, ScalarField)
        }
        iterations_kind, iterations = fields["num_iterations"]
        delay_kind, delay = fields["time_between_iterations"]
        assert isinstance(iterations, QLineEdit)
        assert isinstance(delay, QLineEdit)
        assert iterations_kind is int
        assert iterations.text() == "1"
        assert delay_kind is float
        assert delay.text() == "0.0"
    finally:
        widget.close()
        app.processEvents()
