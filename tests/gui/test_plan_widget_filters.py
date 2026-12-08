import os
from functools import partial

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from bluesky import RunEngine  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.devices.filters import (
    Filter1DownstreamPosition,
    Filter1UpstreamPosition,
    Filter2Position,
)
from hextools.gui.plan_form_widget import QtPlanFormWidget  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.type_fields import ChoiceField, DeviceField  # noqa: E402
from hextools.plans.photon_delivery import set_filters


def test_filters_form_has_one_dropdown_per_filter_and_no_device_pickers():
    app = QApplication.instance() or QApplication([])
    namespace = {
        "RE": RunEngine({}, call_returns_result=True),
        # As the profile binds it, with the filters and shutter filled in.
        "set_filters": partial(set_filters, *(object() for _ in range(4))),
    }
    widget = QtPlanFormWidget(InProcessRunEngineClient(namespace), "set_filters")
    try:
        combos = {
            name: field.combo
            for name, field in widget.fields.items()
            if isinstance(field, ChoiceField)
        }
        expected = {
            "filter1_upstream_setting": Filter1UpstreamPosition,
            "filter1_downstream_setting": Filter1DownstreamPosition,
            "filter2_setting": Filter2Position,
        }
        assert set(combos) == set(expected)
        for name, combo in combos.items():
            options = [combo.itemText(i) for i in range(1, combo.count())]
            assert options == [p.value for p in expected[name]]
        assert not any(isinstance(f, DeviceField) for f in widget.fields.values())

        combo = combos["filter2_setting"]
        combo.setCurrentIndex(combo.findText("1 mm Cu"))
        assert combo.currentData() == "1 mm Cu"
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()
