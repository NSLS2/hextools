"""The generic GUI (``hextools.gui`` without its HEX launcher) stays beamline-neutral.

Everything HEX-specific reaches it through a :class:`~hextools.gui.spec.GuiSpec`
(``hextools.gui_config:HEX_SPEC``), so another beamline package can launch the same
window with its own spec.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import hextools.gui

GUI_DIR = Path(hextools.gui.__file__).parent
LAUNCHER = GUI_DIR / "__main__.py"
GENERIC_MODULES = [p for p in sorted(GUI_DIR.rglob("*.py")) if p != LAUNCHER]

# Non-GUI hextools modules with no beamline policy, which the GUI may use: the
# plan/device catalog, the NSLS-II proposal clients, and a status helper.
ALLOWED = (
    "hextools.gui",
    "hextools.catalog",
    "hextools.utils.proposals",
    "hextools.log",
)

# HEX identities that belong in hextools.gui_config, not in the generic GUI.
FORBIDDEN_STRINGS = (
    "XF:27",
    "27-ID",
    "HEXTOOLS_",
    "BEAMLINE_ACRONYM",
    "hextools.devices.",
    "hextools.gui_config",
    "edxd_scan",
    "move_slits",
    "tomo_flyscan",
)


def _hextools_imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return {n for n in names if n == "hextools" or n.startswith("hextools.")}


def _allowed(name: str) -> bool:
    return any(name == a or name.startswith(a + ".") for a in ALLOWED)


@pytest.mark.parametrize(
    "path", GENERIC_MODULES, ids=lambda p: str(p.relative_to(GUI_DIR))
)
def test_generic_modules_import_no_beamline_modules(path: Path):
    bad = sorted(n for n in _hextools_imports(path) if not _allowed(n))
    assert not bad, f"{path.name} imports beamline modules: {bad}"


@pytest.mark.parametrize(
    "path", GENERIC_MODULES, ids=lambda p: str(p.relative_to(GUI_DIR))
)
def test_generic_modules_embed_no_hex_identities(path: Path):
    strings = [
        node.value
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    found = sorted({s for s in FORBIDDEN_STRINGS for v in strings if s in v})
    assert not found, f"{path.name} embeds HEX identities: {found}"


def test_a_synthetic_spec_builds_the_window_without_hex_modules():
    """A non-HEX spec builds the window, and no HEX module is imported to do it."""
    code = """
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from bluesky import RunEngine
from qtpy.QtWidgets import QApplication, QLabel
from hextools.gui.run_engine_clients import InProcessRunEngineClient
from hextools.gui.spec import GuiSpec, Technique
from hextools.gui.window import QtDataAcquisitionWindow

app = QApplication.instance() or QApplication([])
spec = GuiSpec(
    name="Test Beamline",
    techniques=(Technique("Acquisition", lambda c: QLabel("x")),),
)
window = QtDataAcquisitionWindow(
    InProcessRunEngineClient({"RE": RunEngine({})}), spec, show=False
)
assert window._qt_window.windowTitle() == "Test Beamline Data Acquisition"
assert list(window.qt_widget.technique_views) == ["Acquisition"]
assert [a.text() for a in window.view_menu.actions()] == []
window.close()
app.processEvents()
hex_modules = sorted(
    m for m in sys.modules
    if m.startswith(("hextools.gui_config", "hextools.devices", "hextools.plans",
                     "hextools.profiles", "hextools.specs", "hextools.exporters"))
)
assert not hex_modules, hex_modules
print("OK")
"""
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-3000:]
