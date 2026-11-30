import os
import sys
import threading
import time
from pathlib import Path

import pytest

from hextools.gui.misc.service_status import (
    ServiceAction,
    ServiceActionError,
    ServiceState,
)
from hextools.gui.misc.systemd_service import SystemdService

_SYSTEMCTL = """\
import sys, time
from pathlib import Path
here = Path(__file__).parent
args = [a for a in sys.argv[1:] if a != "--user"]
with open(here / "calls", "a") as calls:
    calls.write(" ".join(sys.argv[1:]) + "\\n")
state = (here / "state").read_text()
if args[0] == "show":
    sub = "running" if state == "active" else "dead"
    print(f"Description=Fake\\nLoadState=loaded\\nActiveState={state}")
    print(f"SubState={sub}\\nUnitFileState=enabled")
    # Started a minute ago; memory peak unknown, as systemd reports it.
    print(f"ActiveEnterTimestampMonotonic={int((time.monotonic() - 60) * 1e6)}")
    print("MainPID=1234\\nCPUUsageNSec=2500000000\\nMemoryCurrent=3145728")
    print("MemoryPeak=[not set]\\nTasksCurrent=18446744073709551615\\nNRestarts=2")
elif args[0] == "status":
    print(f"* fake.service - Fake\\n     Active: {state}")
    sys.exit(0 if state == "active" else 3)
elif args[0] == "--no-ask-password":
    if (here / "deny").exists():
        print(f"Failed to {args[1]} {args[2]}: Access denied", file=sys.stderr)
        sys.exit(1)
    (here / "state").write_text("inactive" if args[1] == "stop" else "active")
"""

_JOURNALCTL = """\
import sys, time
from pathlib import Path
here = Path(__file__).parent
with open(here / "calls", "a") as calls:
    calls.write("journalctl " + " ".join(sys.argv[1:]) + "\\n")
if (here / "no-watches").exists():
    # Like journalctl when it is out of inotify watches: no following.
    if any(a.startswith("--after-cursor=") for a in sys.argv):
        print("2026-11-30T10:00:01 host fake[1]: polled line\\n-- cursor: c2")
    else:
        print("Insufficient watch descriptors available. Reverting to -n.")
        print("2026-11-30T10:00:00 host fake[1]: hello from fake\\n-- cursor: c1")
    sys.exit(0)
print("2026-11-30T10:00:00 host fake[1]: hello from fake", flush=True)
time.sleep(60)
"""


@pytest.fixture
def fake_systemd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fake systemctl and journalctl on PATH, with the service running."""
    for name, source in (("systemctl", _SYSTEMCTL), ("journalctl", _JOURNALCTL)):
        script = tmp_path / name
        script.write_text(f"#!{sys.executable}\n{source}")
        script.chmod(0o755)
    (tmp_path / "state").write_text("active")
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return tmp_path


def test_status_and_actions_of_a_user_service(fake_systemd):
    service = SystemdService("fake", user=True)
    assert service.name == "fake.service"
    status = service.status()
    assert status.state is ServiceState.RUNNING
    assert status.summary == "active (running), enabled"
    assert status.details == "* fake.service - Fake\n     Active: active"
    assert status.description == "Fake"

    service.run_action(ServiceAction.STOP)
    assert service.status().state is ServiceState.STOPPED
    calls = (fake_systemd / "calls").read_text()
    assert "--user --no-ask-password stop fake.service" in calls


def test_reports_uptime_and_resource_usage(fake_systemd):
    service = SystemdService("fake")
    metrics = service.status().metrics
    assert metrics is not None
    assert metrics.started_at == pytest.approx(time.time() - 60, abs=5)
    assert metrics.pid == 1234
    assert metrics.cpu_seconds == 2.5
    assert metrics.memory_bytes == 3 * 1024**2
    assert metrics.memory_peak_bytes is None
    assert metrics.tasks is None
    assert metrics.restarts == 2

    service.run_action(ServiceAction.STOP)
    stopped = service.status().metrics
    assert stopped is not None and stopped.started_at is None


def test_refused_action_is_reported_as_not_authorized(fake_systemd):
    (fake_systemd / "deny").touch()
    with pytest.raises(ServiceActionError, match="Access denied") as info:
        SystemdService("fake").run_action(ServiceAction.RESTART)
    assert info.value.not_authorized


def test_monitor_only_service_offers_no_actions(fake_systemd):
    service = SystemdService("fake", controllable=False)
    assert service.actions == frozenset()
    with pytest.raises(ServiceActionError):
        service.run_action(ServiceAction.STOP)
    calls = fake_systemd / "calls"
    assert not calls.exists() or "stop" not in calls.read_text()


def test_follows_the_journal_until_stopped(fake_systemd):
    service = SystemdService("fake", user=True)
    lines = []
    logs = service.follow_logs(10)
    lines.append(next(logs))
    follower = threading.Thread(target=lambda: lines.extend(logs))
    follower.start()
    service.stop_following_logs()
    follower.join(timeout=5)
    assert not follower.is_alive()
    assert lines == ["2026-11-30T10:00:00 host fake[1]: hello from fake"]
    calls = (fake_systemd / "calls").read_text()
    assert "journalctl --user-unit=fake.service" in calls
    assert "--lines=10 --follow" in calls
