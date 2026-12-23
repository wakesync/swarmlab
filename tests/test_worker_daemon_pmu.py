"""Worker opt-in for PMU sampling: constructor, CLI and /v1/health compatibility."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from swarmlab.cluster import worker_daemon as wd
from swarmlab.cluster.portfolio_daemon import WorkerHealthPoller
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.harness.live_agent import RemoteWorkerClient
from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool

TEST_TOKEN = "t" * 32


def _daemon(tmp_path: Path, enable_pmu: bool | None) -> wd.ClusterWorkerDaemon:
    pool = FirecrackerSnapshotPool(ramdisk=tmp_path)
    if enable_pmu is None:
        return wd.ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=pool, repo_root=tmp_path)
    return wd.ClusterWorkerDaemon(
        port=0, token=TEST_TOKEN, pool=pool, repo_root=tmp_path, enable_pmu=enable_pmu
    )


@pytest.mark.parametrize(("setting", "expected"), [(None, False), (False, False), (True, True)])
def test_health_reports_pmu_and_existing_parsers_accept_it(
    tmp_path: Path, setting: bool | None, expected: bool
) -> None:
    daemon = _daemon(tmp_path, setting)
    assert daemon.enable_pmu is expected
    # Serve the real handler without daemon.start(), which needs Firecracker assets.
    thread = threading.Thread(
        target=daemon.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        url = f"http://127.0.0.1:{daemon.port}"
        payload = daemon._health()  # pyright: ignore[reportPrivateUsage]
        assert payload["pmu_enabled"] is expected

        health = RemoteWorkerClient(url, token=TEST_TOKEN, timeout_s=5.0).health()
        assert health.ok and health.daemon_id == daemon.daemon_id

        registry = WorkerRegistry()
        registry.register(
            WorkerRecord(worker_id="w", url=url, hardware="cpu_firecracker", max_slots=1), now=0.0
        )
        poller = WorkerHealthPoller(registry, worker_token=TEST_TOKEN, timeout_s=5.0)
        assert poller.poll(now=1.0) == 1
    finally:
        daemon.server.shutdown()
        daemon.server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(("flags", "expected"), [([], False), (["--enable-pmu"], True)])
def test_cli_threads_enable_pmu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: bool
) -> None:
    seen: list[object] = []

    class _FakeDaemon:
        def __init__(self, *_args: object, **kwargs: object) -> None:
            seen.append(kwargs["enable_pmu"])

        def start(self) -> None: ...

        def close(self) -> None: ...

        def wait_closed(self) -> None: ...

    class _StoppedEvent:
        def set(self) -> None: ...

        def wait(self) -> None: ...

    def _noop(*_args: object) -> None: ...

    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", TEST_TOKEN)
    monkeypatch.setattr(wd, "ClusterWorkerDaemon", _FakeDaemon)
    monkeypatch.setattr(wd.threading, "Event", _StoppedEvent)
    monkeypatch.setattr(wd.signal, "signal", _noop)
    assert wd.main(["--ramdisk", str(tmp_path), *flags]) == 0
    assert seen == [expected]


def test_cli_help_documents_default(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        wd.main(["--help"])
    assert exc.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "--enable-pmu" in text and "Off by default" in text
