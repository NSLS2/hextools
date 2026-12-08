import os
from functools import partial

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from bluesky import RunEngine  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from hextools.devices.slits import SlitAperture
from hextools.gui.plan_form_widget import QtPlanFormWidget  # noqa: E402
from hextools.gui.run_engine_clients import InProcessRunEngineClient  # noqa: E402
from hextools.gui.type_fields import ChoiceField, DeviceField  # noqa: E402
from hextools.plans.photon_delivery import set_fe_aperture


def test_fe_slit1_form_is_one_aperture_dropdown_and_no_device_picker():
    app = QApplication.instance() or QApplication([])
    namespace = {
        "RE": RunEngine({}, call_returns_result=True),
        # As the profile binds it, with the slit filled in.
        "set_fe_aperture": partial(set_fe_aperture, object()),  # type: ignore
    }
    widget = QtPlanFormWidget(InProcessRunEngineClient(namespace), "set_fe_aperture")
    try:
        combos = {
            name: field.combo
            for name, field in widget.fields.items()
            if isinstance(field, ChoiceField)
        }
        assert list(combos) == ["aperture"]
        combo = combos["aperture"]
        # A required choice gets no blank entry, so the form starts on the first.
        options = [combo.itemText(i) for i in range(combo.count())]
        assert options == [a.value for a in SlitAperture]
        assert not any(isinstance(f, DeviceField) for f in widget.fields.values())

        combo.setCurrentIndex(combo.findText("Pinhole (0.89 mm)"))
        assert combo.currentData() == "Pinhole (0.89 mm)"
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()
