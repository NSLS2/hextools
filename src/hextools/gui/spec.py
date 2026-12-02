"""What a beamline supplies to the data-acquisition GUI.

The GUI itself is generic; everything specific to one beamline (its technique
tabs, shutters, status window, proposal system, profiles and state files) is
described by a :class:`GuiSpec`. A beamline package defines one spec and launches
the GUI with it, e.g. ``mybeamline.gui_config:SPEC``.

This module imports no Qt, so a spec can be defined and tested without a display.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Technique:
    """One tab on the left of the main window.

    ``factory`` builds the tab's widget from the :class:`RunEngineClient`.
    """

    title: str
    factory: Callable[[Any], Any]


@dataclass(frozen=True)
class GuiSpec:
    """Everything beamline-specific about the data-acquisition GUI.

    Parameters
    ----------
    name : str
        Short beamline name, used in window titles and the About box.
    techniques : sequence of Technique
        The technique tabs, in order, before the generic tabs.
    shutter_controls : callable, optional
        ``shutter_controls(device_registry)`` returns the shutter device names and
        the ``(name, open) -> (plan, kwargs)`` policy for the Shutters box. Without
        it, the Shutters box is omitted.
    status_sections : callable, optional
        ``status_sections(re_client)`` returns the sections of the Beamline Status
        window. Without it, the View menu has no Beamline Status entry.
    proposal_client : callable, optional
        ``proposal_client(re_client)`` returns the proposal client offered by
        Change Proposal. Default: made-up proposals.
    run_specs : sequence
        Tiled specs the Scan Browser offers besides ``BlueskyRun``.
    logger_name : str
        Logger whose records the Plan Status and Log views show.
    profile_dir : Path, optional
        Folder holding the IPython profiles the launcher can start.
    default_profile : str
        Profile started when none is named.
    environment : mapping
        Environment variables set before the profile starts.
    mock_environment : mapping
        Environment variables set for ``--mock``.
    is_mock : callable
        Whether this session's devices are mocked (e.g. reads an environment
        variable that ``mock_environment`` sets).
    state_dir : str
        Folder under ``$XDG_STATE_HOME`` for the plan history and queue files.
    plan_history_env, plan_queue_env : str
        Environment variables naming the plan-history and plan-queue files.
    about_packages : sequence of str
        Packages whose versions the About box lists.
    """

    name: str
    techniques: Sequence[Technique] = ()
    shutter_controls: Callable[[Any], tuple[list[str], Callable[..., Any]]] | None = (
        None
    )
    status_sections: Callable[[Any], list[Any]] | None = None
    proposal_client: Callable[[Any], Any] | None = None
    run_specs: Sequence[Any] = ()
    logger_name: str = "bluesky"
    profile_dir: Path | None = None
    default_profile: str = "collection"
    environment: Mapping[str, str] = field(default_factory=dict)
    mock_environment: Mapping[str, str] = field(default_factory=dict)
    is_mock: Callable[[], bool] = lambda: False
    state_dir: str = "bluesky-gui"
    plan_history_env: str = "BLUESKY_GUI_PLAN_HISTORY_FILE"
    plan_queue_env: str = "BLUESKY_GUI_PLAN_QUEUE_FILE"
    about_packages: Sequence[str] = (
        "bluesky",
        "ophyd-async",
        "tiled",
        "bluesky-tiled-plugins",
    )

    @property
    def title(self) -> str:
        """Window title."""
        return f"{self.name} Data Acquisition"


def load_spec(ref: str) -> GuiSpec:
    """Import a spec named ``"package.module:NAME"``."""
    module_name, _, attr = ref.partition(":")
    spec = getattr(import_module(module_name), attr)
    if not isinstance(spec, GuiSpec):
        raise TypeError(f"{ref} is a {type(spec).__name__}, not a GuiSpec")
    return spec
