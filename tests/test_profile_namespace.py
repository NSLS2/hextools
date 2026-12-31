"""Names the startup profile gives operators at the IPython prompt."""

import ast
import inspect
from pathlib import Path

import pytest

PROFILE = Path(__file__).parents[1] / "src/hextools/profiles/collection.py"

# Imported for the prompt, not used in the file, so ruff --fix (F401) deletes them.
OPERATOR_NAMES = [
    "reset_scan_id",
    "show_docs",
    "bp",
    "bps",
    "bpp",
    "move_motor",
    "move_slits",
    "set_fe_aperture",
    "set_filters",
    "edxd_grid_scan",
    "GeRMStatsDataLogic",
    "ProgressBarManager",
    "call_in_bluesky_event_loop",
    "KinetixDetector",
    "Path",
]


def _profile_import_namespace() -> dict:
    """Run only the profile's import statements, without building any devices."""
    namespace: dict = {}
    for node in ast.parse(PROFILE.read_text()).body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            code = compile(ast.Module([node], type_ignores=[]), str(PROFILE), "exec")
            exec(code, namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_profile_imports_operator_name(name: str):
    assert name in _profile_import_namespace()


def test_profile_plan_defaults_are_literals():
    """The Queue Server opens no environment if a plan default is not a literal."""
    plans = {
        name: obj
        for name, obj in _profile_import_namespace().items()
        if inspect.isgeneratorfunction(obj)
    }
    assert "tomo_flyscan" in plans

    not_literal = []
    for name, plan in plans.items():
        for param in inspect.signature(plan).parameters.values():
            if param.default is inspect.Parameter.empty:
                continue
            try:
                ast.literal_eval(repr(param.default))
            except (SyntaxError, ValueError):
                not_literal.append(f"{name}({param.name}={param.default!r})")
    assert not_literal == []
