"""HEX data acquisition GUI.

Run with::

    python -m hextools.gui

This starts IPython on a HEX profile (``--profile``, default ``collection``) with the
generic GUI (:mod:`hextools.gui.window`) attached, configured by
:data:`hextools.gui_config.HEX_SPEC`, running plans in-process via
``RE(plan(...))``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hextools.gui import window
from hextools.gui.run_engine_clients import RunEngineClient
from hextools.gui_config import (  # noqa: F401  (re-exported for existing callers)
    GERM_IMAGE_SHAPE,
    GERM_MCA,
    HEX_SPEC,
    QtBeamlineView,
    QtEDXDView,
    QtTomographyView,
    QtXRDView,
    default_proposal_client,
    germ_viewer_options,
)

SPEC_REF = "hextools.gui_config:HEX_SPEC"
PLAN_HISTORY_FILE_ENV = HEX_SPEC.plan_history_env
PLAN_QUEUE_FILE_ENV = HEX_SPEC.plan_queue_env


def default_plan_history_file() -> Path:
    """``$XDG_STATE_HOME/hextools/plan_history[_mock].json``."""
    return window.state_file(HEX_SPEC, "plan_history")


def default_plan_queue_file() -> Path:
    """``$XDG_STATE_HOME/hextools/plan_queue[_mock].json``."""
    return window.state_file(HEX_SPEC, "plan_queue")


class QtDataAcquisitionWindow(window.QtDataAcquisitionWindow):
    """The generic window, configured for HEX."""

    def __init__(self, re_client: RunEngineClient, tiled_client: Any = None, **kwargs):
        super().__init__(re_client, HEX_SPEC, tiled_client, **kwargs)


def launch_local_viewer(end_ipython_on_close: bool = False):
    """Create and return the HEX GUI in in-process (local) mode."""
    return window.launch_local_viewer(HEX_SPEC, end_ipython_on_close)


def main(argv: list[str] | None = None):
    """Launch the HEX Data Acquisition GUI."""
    window.main(SPEC_REF, argv)


if __name__ == "__main__":
    main()
