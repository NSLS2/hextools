import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from bluesky import RunEngine  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.gui.plan_form_widget import QtPlanFormWidget  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.type_fields import ChoiceField  # noqa: E402
from hextools.plans.radiography import take_radiograph  # noqa: E402
from hextools.plans.tomography.flyscans import (
    tomo_1d_step_scan,
    tomo_2d_step_scan,
    tomo_flyscan,
    tomo_flyscan_loop,
)


@pytest.mark.parametrize(
    "plan",
    [
        tomo_flyscan,
        tomo_flyscan_loop,
        tomo_1d_step_scan,
        tomo_2d_step_scan,
        take_radiograph,
    ],
)
def test_plan_form_offers_the_proc_filter_type_defaulting_to_average(plan):
    app = QApplication.instance() or QApplication([])
    namespace = {"RE": RunEngine({}, call_returns_result=True), plan.__name__: plan}
    widget = QtPlanFormWidget(InProcessRunEngineClient(namespace), plan.__name__)
    try:
        combos = {
            name: field.combo
            for name, field in widget.fields.items()
            if isinstance(field, ChoiceField)
        }
        combo = combos["filter_type"]
        options = [combo.itemText(i) for i in range(combo.count())]
        assert "Sum" in options
        assert combo.currentText() == "Average"

        combo.setCurrentIndex(combo.findText("Sum"))
        assert combo.currentData() == "Sum"
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()
