"""A :class:`~hextools.gui.misc.service_status.ServiceBackend` for systemd services.

The status is what ``systemctl status`` reports, plus the uptime, CPU and
memory use, task count, main PID and restart count from ``systemctl show``;
the logs are the unit's journal (``journalctl --follow``).

Actions run ``systemctl --no-ask-password``, so they never prompt for a
password: they succeed only if the user may already control the service. That
is the case for a user service (``user=True``, i.e. ``systemctl --user``), or
for a system service a polkit rule lets them manage without authentication,
for example ``/etc/polkit-1/rules.d/50-myioc.rules``::

    polkit.addRule(function(action, subject) {
        if (action.id == "org.freedesktop.systemd1.manage-units" &&
            action.lookup("unit") == "myioc.service" &&
            ["start", "stop", "restart"].indexOf(action.lookup("verb")) >= 0 &&
            subject.isInGroup("operators")) {
            return polkit.Result.YES;
        }
    });

Whether such a rule allows an action can't be checked in advance (polkit only
passes the unit and verb details to trusted callers), so pass
``controllable=False`` for a service the user can only watch. If systemd
refuses an action anyway, the widget stops offering actions.

Reading a system service's logs needs journal access, e.g. membership of the
``systemd-journal`` or ``wheel`` group; otherwise ``journalctl``'s own
explanation appears in the log.

Example::

    QtServiceStatus(SystemdService("myioc"))
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Iterator

from hextools.gui.misc.service_status import (
    ServiceAction,
    ServiceActionError,
    ServiceBackend,
    ServiceMetrics,
    ServiceState,
    ServiceStatus,
)

_STATES = {
    "active": ServiceState.RUNNING,
    "reloading": ServiceState.RUNNING,
    "refreshing": ServiceState.RUNNING,
    "activating": ServiceState.STARTING,
    "deactivating": ServiceState.STOPPING,
    "inactive": ServiceState.STOPPED,
    "failed": ServiceState.FAILED,
}

# What systemctl prints when polkit refuses an action.
_NOT_AUTHORIZED = ("Access denied", "Interactive authentication required")

_SHOW_PROPERTIES = ",".join(
    (
        "Description",
        "LoadState",
        "ActiveState",
        "SubState",
        "UnitFileState",
        # Monotonic rather than wall-clock: --timestamp=unix needs systemd 248.
        "ActiveEnterTimestampMonotonic",
        "MainPID",
        "CPUUsageNSec",
        "MemoryCurrent",
        "MemoryPeak",
        "TasksCurrent",
        "NRestarts",
    )
)

# systemd reports an unknown counter as UINT64_MAX or "[not set]".
_UNSET = 2**64 - 1

_STATUS_TIMEOUT = 10.0

# What journalctl --show-cursor and --follow print besides log lines.
_CURSOR_PREFIX = "-- cursor: "
_NO_ENTRIES = "-- No entries --"
_NO_WATCHES = "Insufficient watch descriptors available. Reverting to -n."
_JOURNAL_POLL_PERIOD = 2.0


def _number(value: str | None) -> int | None:
    if value is None or not value.isdigit():
        return None
    number = int(value)
    return None if number == _UNSET else number


def _metrics(properties: dict[str, str], state: ServiceState) -> ServiceMetrics:
    running = state in (ServiceState.RUNNING, ServiceState.STOPPING)
    started_at = None
    entered = _number(properties.get("ActiveEnterTimestampMonotonic"))
    if running and entered:
        # Python's monotonic clock is CLOCK_MONOTONIC, as is systemd's.
        started_at = time.time() - (time.monotonic() - entered / 1e6)
    cpu = _number(properties.get("CPUUsageNSec"))
    return ServiceMetrics(
        started_at=started_at,
        pid=_number(properties.get("MainPID")) or None,
        cpu_seconds=None if cpu is None else cpu / 1e9,
        memory_bytes=_number(properties.get("MemoryCurrent")),
        memory_peak_bytes=_number(properties.get("MemoryPeak")),
        tasks=_number(properties.get("TasksCurrent")),
        restarts=_number(properties.get("NRestarts")),
    )


def _environment() -> dict[str, str]:
    return {**os.environ, "SYSTEMD_COLORS": "0", "SYSTEMD_PAGER": ""}


class SystemdService(ServiceBackend):
    """A systemd service.

    Parameters
    ----------
    unit : str
        Unit name; ``.service`` is added if it has no suffix.
    user : bool, optional
        Whether it is one of the user's own services (``systemctl --user``)
        rather than a system service. Default: False.
    controllable : bool, optional
        Whether to offer Start, Stop and Restart. Default: True.
    """

    def __init__(self, unit: str, *, user: bool = False, controllable: bool = True):
        self._unit = unit if "." in unit else f"{unit}.service"
        self._user = user
        self._scope = ["--user"] if user else []
        self._controllable = controllable
        self._journal: subprocess.Popen[str] | None = None
        self._journal_lock = threading.Lock()
        self._stop = threading.Event()

    @property
    def name(self) -> str:
        return self._unit

    @property
    def actions(self) -> frozenset[ServiceAction]:
        return frozenset(ServiceAction) if self._controllable else frozenset()

    def _systemctl(self, *args: str, timeout: float | None = _STATUS_TIMEOUT):
        return subprocess.run(
            ["systemctl", *self._scope, *args],
            capture_output=True,
            text=True,
            env=_environment(),
            timeout=timeout,
            check=False,
        )

    def status(self) -> ServiceStatus:
        show = self._systemctl("show", f"--property={_SHOW_PROPERTIES}", self._unit)
        properties = dict(
            line.split("=", 1) for line in show.stdout.splitlines() if "=" in line
        )
        # systemctl status exits non-zero for inactive or missing units, but
        # still prints what it knows.
        status = self._systemctl(
            "status", "--no-pager", "--full", "--lines=0", self._unit
        )
        details = (status.stdout + status.stderr).rstrip()

        load_state = properties.get("LoadState", "")
        active_state = properties.get("ActiveState", "")
        if load_state != "loaded":
            return ServiceStatus(
                ServiceState.UNKNOWN,
                summary=load_state or "unknown",
                details=details or show.stderr.strip(),
            )
        sub_state = properties.get("SubState")
        summary = f"{active_state} ({sub_state})" if sub_state else active_state
        if enabled := properties.get("UnitFileState"):
            summary += f", {enabled}"
        state = _STATES.get(active_state, ServiceState.UNKNOWN)
        return ServiceStatus(
            state,
            summary=summary,
            details=details,
            description=properties.get("Description", ""),
            metrics=_metrics(properties, state),
        )

    def run_action(self, action: ServiceAction) -> None:
        if action not in self.actions:
            raise ServiceActionError(f"{self._unit} can only be monitored here.")
        result = self._systemctl(
            "--no-ask-password", action.value, self._unit, timeout=None
        )
        if result.returncode == 0:
            return
        message = (result.stderr or result.stdout).strip()
        message = message or f"systemctl exited with code {result.returncode}"
        if any(reason in message for reason in _NOT_AUTHORIZED):
            raise ServiceActionError(
                f"{message}\nNot allowed to control {self._unit} without a "
                "password; it needs a polkit rule, or to be a user service.",
                not_authorized=True,
            )
        raise ServiceActionError(message)

    def _journalctl(self, args: list[str]) -> subprocess.Popen[str] | None:
        """Start journalctl, unless following has been stopped."""
        with self._journal_lock:
            if self._stop.is_set():
                return None
            # journalctl explains on stderr when it can't read the journal.
            self._journal = subprocess.Popen(
                ["journalctl", *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                errors="replace",
                env=_environment(),
            )
            return self._journal

    def follow_logs(self, lines: int) -> Iterator[str]:
        unit = f"--user-unit={self._unit}" if self._user else f"--unit={self._unit}"
        base = [unit, "--no-pager", "--output=short-iso", "--show-cursor"]
        follow = True
        cursor = None
        said_no_entries = False
        while not self._stop.is_set():
            since = (
                [f"--lines={lines}"] if cursor is None else [f"--after-cursor={cursor}"]
            )
            journal = self._journalctl(
                [*base, *since, *(["--follow"] if follow else [])]
            )
            if journal is None or journal.stdout is None:
                return
            with journal:
                for raw in journal.stdout:
                    line = raw.rstrip("\n")
                    if line.startswith(_CURSOR_PREFIX):
                        cursor = line.removeprefix(_CURSOR_PREFIX)
                    elif line == _NO_WATCHES:
                        # Out of inotify watches, so it can't follow; poll instead.
                        follow = False
                        yield (
                            f"[{line} Checking for new lines every "
                            f"{_JOURNAL_POLL_PERIOD:g} s instead.]"
                        )
                    elif line == _NO_ENTRIES:
                        # Say so once, not on every poll of an empty journal.
                        if not said_no_entries:
                            said_no_entries = True
                            yield line
                    else:
                        yield line
            if self._stop.is_set():
                return
            if follow:
                yield f"[journalctl exited with code {journal.returncode}]"
                return
            self._stop.wait(_JOURNAL_POLL_PERIOD)

    def stop_following_logs(self) -> None:
        with self._journal_lock:
            self._stop.set()
            journal = self._journal
        if journal is not None and journal.poll() is None:
            journal.kill()


if __name__ == "__main__":
    import argparse

    from qtpy.QtWidgets import QApplication

    from hextools.gui.misc.service_status import QtServiceStatus

    parser = argparse.ArgumentParser(description="Show a systemd service's status.")
    parser.add_argument("unit", help="Unit name, e.g. sshd or myioc.service")
    parser.add_argument("--user", action="store_true", help="A user service.")
    parser.add_argument(
        "--monitor-only", action="store_true", help="Disable Start/Stop/Restart."
    )
    parser.add_argument(
        "--start-if-stopped",
        action="store_true",
        help="Start the service if it is stopped when the window opens.",
    )
    args = parser.parse_args()

    app = QApplication([])
    widget = QtServiceStatus(
        SystemdService(args.unit, user=args.user, controllable=not args.monitor_only),
        start_if_stopped=args.start_if_stopped,
    )
    widget.resize(900, 700)
    widget.show()
    app.exec_()
