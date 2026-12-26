import errno
import logging
import os
import struct
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from swarmlab.cluster import worker_daemon as worker
from swarmlab.contracts.hashing import compute_receipt_id
from swarmlab.contracts.models import HostTelemetry, VerificationReceipt
from swarmlab.sandbox import host_telemetry as ht


@pytest.mark.parametrize(
    "bad",
    [
        {"schema_version": True},
        {"cycles": True},
        {"instructions": -1},
        {"ipc": True},
        {"ipc": float("nan")},
        {"ipc": float("inf")},
        {"branch_miss_rate": 1.01},
        {"pmu_min_coverage": 2},
        {"extra": 0},
    ],
)
def test_contract(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        HostTelemetry.model_validate(bad)


def test_content_id() -> None:
    receipt = VerificationReceipt.model_construct()
    observed = receipt.model_copy(update={"host_telemetry": HostTelemetry(cycles=12)})
    assert compute_receipt_id(receipt) == compute_receipt_id(observed)


def test_scaling() -> None:
    events = list(zip(ht._EVENTS, range(6), strict=True))
    samples = [struct.pack("=QQQ", n, 10, 5) for n in (500, 250, 2, 4, 50, 1)]
    with patch.object(os, "read", side_effect=samples):
        t = HostTelemetry.model_validate(ht._metrics(events))
    assert t.pmu_multiplexed and t.pmu_min_coverage == 0.5
    assert (t.instructions, t.ipc, t.l1i_mpki, t.llc_mpki) == (1000, 2, 4, 8)
    assert t.branch_miss_rate == 0.02
    with patch.object(os, "read", return_value=struct.pack("=QQQ", 10, 10, 0)):
        assert ht._metrics(events)["instructions"] is None


def test_idle_sibling() -> None:
    samples = [struct.pack("=QQQ", 42, 100, 100), bytes(24)]
    with patch.object(os, "read", side_effect=samples):
        t = HostTelemetry.model_validate(ht._metrics([("instructions", 1), ("instructions", 2)]))
    assert t.instructions == 42 and t.pmu_available
    assert t.pmu_min_coverage == 1.0 and not t.pmu_multiplexed


def test_idle_guest() -> None:
    with patch.object(os, "read", return_value=bytes(24)):
        t = HostTelemetry.model_validate(ht._metrics([("instructions", 1)]))
    assert t.instructions == 0 and t.pmu_available
    assert t.pmu_min_coverage == 1.0 and not t.pmu_multiplexed
    assert ht.detect_telemetry_anomalies(t, verdict_passed=True) == ("zero_guest_instructions",)


def test_starved_event() -> None:
    with patch.object(os, "read", return_value=struct.pack("=QQQ", 0, 100, 0)):
        t = HostTelemetry.model_validate(ht._metrics([("instructions", 1)]))
    assert t.instructions is None and not t.pmu_available
    assert t.pmu_scope == "none" and t.pmu_unavailable_reason == "not scheduled"
    assert t.pmu_min_coverage == 0.0 and t.pmu_multiplexed


@pytest.fixture
def target(tmp_path: Path) -> ht.Target:
    task = tmp_path / "42/task/43"
    task.mkdir(parents=True)
    (task / "comm").write_text("fc_vcpu 0")
    (tmp_path / "42/stat").write_text("42 (a ) b) S " + "0 " * 18 + "123")
    cg = tmp_path / "group/vm"
    cg.mkdir(parents=True)
    (cg / "cgroup.procs").write_text("42\n")
    return 42, 123, cg, tmp_path, "group", "vm"


def test_first_io(target: ht.Target, tmp_path: Path) -> None:
    io = target[2] / "io.stat"
    io.touch()
    with (
        patch.object(ht, "_open_event", side_effect=PermissionError),
        ht.HostTelemetryCollector(target, proc=tmp_path) as collector,
    ):
        io.write_text("1:0 rbytes=12 wbytes=34")
    t = collector.telemetry
    assert (t.io_read_bytes, t.io_write_bytes) == (12, 34)


def test_partial_open_and_deltas(target: ht.Target, tmp_path: Path) -> None:
    cg = target[2]
    (cg / "cpu.stat").write_text("usage_usec 10\nuser_usec 5")
    (cg / "memory.events").write_text("oom_kill 0")
    (cg / "cpu.pressure").write_text("some total=10")
    (cg / "io.stat").write_text("1:0 rbytes=2 wbytes=3")
    fd = os.open(os.devnull, os.O_RDONLY)
    with (
        patch.object(ht, "_open_event", side_effect=[fd, PermissionError(errno.EPERM, "perf")]),
        ht.HostTelemetryCollector(target, proc=tmp_path) as collector,
    ):
        (cg / "cpu.stat").write_text("usage_usec 23\nuser_usec 4")
        (cg / "memory.events").write_text("oom_kill 1")
        (cg / "memory.current").write_text("987")
        (cg / "cpu.pressure").write_text("some total=33 avg10=0.00\nfull total=99")
        (cg / "io.stat").write_text("1:0 rbytes=5 wbytes=3\n1:1 rbytes=6 wbytes=2")
    with pytest.raises(OSError):
        os.fstat(fd)
    t = collector.telemetry
    assert not t.pmu_available and t.pmu_unavailable_reason == "EPERM"
    assert t.cgroup_available and (t.cpu_usage_usec, t.cpu_user_usec) == (13, 0)
    assert (t.memory_peak_bytes, t.memory_oom_kill_events) == (987, 1)
    assert (t.io_read_bytes, t.io_write_bytes) == (9, 2)
    assert t.psi_cpu_some_usec == 23 and t.psi_io_some_usec is None


@pytest.mark.parametrize("failure", ["reuse", "membership", "symlink", "missing"])
@pytest.mark.parametrize("enable_pmu", [False, True])
def test_invalid_target(target: ht.Target, tmp_path: Path, failure: str, enable_pmu: bool) -> None:
    cg = target[2]
    if failure == "reuse":
        (tmp_path / "42/stat").write_text("42 (other) S " + "0 " * 18 + "124")
    elif failure == "membership":
        (cg / "cgroup.procs").write_text("142")
    elif failure == "symlink":
        cg.symlink_to(cg.rename(tmp_path / "other"))
    else:
        (cg / "cgroup.procs").unlink()
    with (
        patch.object(ht, "_open_event") as opened,
        ht.HostTelemetryCollector(target, proc=tmp_path, enable_pmu=enable_pmu) as collector,
    ):
        opened.assert_not_called()
    assert not collector.telemetry.cgroup_available
    # The attach error stays visible even when PMU sampling is disabled.
    assert collector.telemetry.pmu_unavailable_reason not in (None, "disabled", "unavailable")


def _write_cgroup(cg: Path, n: int) -> None:
    (cg / "cpu.stat").write_text(
        f"usage_usec {n}\nuser_usec {n}\nsystem_usec {n}\nnr_throttled {n}\nthrottled_usec {n}"
    )
    (cg / "memory.events").write_text(f"oom {n}\noom_kill 0")
    (cg / "memory.peak").write_text(str(n))
    (cg / "io.stat").write_text(f"1:0 rbytes={n} wbytes={n}")
    for resource in ("cpu", "memory", "io"):
        (cg / f"{resource}.pressure").write_text(f"some avg10=0.00 total={n}")


def test_pmu_disabled_keeps_cgroup_telemetry(target: ht.Target, tmp_path: Path) -> None:
    cg = target[2]

    def collect(enable_pmu: bool) -> HostTelemetry:
        _write_cgroup(cg, 10)
        with ht.HostTelemetryCollector(target, proc=tmp_path, enable_pmu=enable_pmu) as collector:
            _write_cgroup(cg, 25)
        return collector.telemetry

    with patch.object(ht, "_open_event", side_effect=PermissionError(errno.EPERM, "perf")):
        baseline = collect(True)
    # Removing the task tree proves the disabled path never scans vCPU threads.
    (tmp_path / "42/task/43/comm").unlink()
    (tmp_path / "42/task/43").rmdir()
    (tmp_path / "42/task").rmdir()
    with (
        patch.object(ht, "_open_event") as opened,
        patch.object(ht, "_control") as control,
        patch.object(ht, "_metrics") as metrics,
    ):
        t = collect(False)
    for unused in (opened, control, metrics):
        unused.assert_not_called()

    assert not t.pmu_available and t.pmu_unavailable_reason == "disabled"
    assert t.pmu_scope == "none" and t.pmu_vcpu_threads == 0
    assert t.pmu_min_coverage is None and not t.pmu_multiplexed
    assert t.instructions is None and t.cycles is None and t.ipc is None
    assert t.cgroup_available and t.memory_peak_bytes == 25
    assert (t.cpu_usage_usec, t.io_read_bytes, t.memory_oom_events) == (15, 15, 15)
    assert (t.psi_cpu_some_usec, t.psi_mem_some_usec, t.psi_io_some_usec) == (15, 15, 15)
    # Everything outside the PMU fields matches a PMU-enabled collection.
    pmu = {"pmu_unavailable_reason", "pmu_vcpu_threads"}
    assert t.model_dump(exclude=pmu) == baseline.model_dump(exclude=pmu)
    assert HostTelemetry.model_validate(t.model_dump()) == t
    assert ht.detect_telemetry_anomalies(t, vm_wall_ms=1000, verdict_passed=True) == ()


def test_pmu_disabled_without_target() -> None:
    with (
        patch.object(ht, "_open_event") as opened,
        ht.HostTelemetryCollector(None, enable_pmu=False) as collector,
    ):
        pass
    opened.assert_not_called()
    assert collector.telemetry.pmu_unavailable_reason == "ENODEV"
    assert not collector.telemetry.cgroup_available


def test_pmu_disabled_survives_collection_failure(target: ht.Target, tmp_path: Path) -> None:
    with (
        patch.object(ht, "_snapshot", side_effect=[{}, RuntimeError("boom")]),
        ht.HostTelemetryCollector(target, proc=tmp_path, enable_pmu=False) as collector,
    ):
        pass
    assert collector.telemetry == HostTelemetry(pmu_unavailable_reason="disabled")


def test_anomalies() -> None:
    t = HostTelemetry(
        pmu_available=True,
        instructions=0,
        memory_oom_kill_events=1,
        psi_cpu_some_usec=900,
        pmu_min_coverage=0.1,
    )
    assert ht.detect_telemetry_anomalies(t, vm_wall_ms=1, verdict_passed=True) == (
        "zero_guest_instructions",
        "cgroup_oom_kill",
        "high_host_cpu_psi",
        "pmu_low_coverage",
    )
    assert not ht.detect_telemetry_anomalies(HostTelemetry())


@pytest.mark.parametrize("enable_pmu", [False, True])
def test_window(tmp_path: Path, enable_pmu: bool) -> None:
    daemon = MagicMock(stage_mib=0, cores=(), active_verifies=1, node="test", enable_pmu=enable_pmu)
    daemon._acquire.return_value = None
    daemon._reserve_resources.return_value = (1, 1)
    daemon._workspace.return_value = nullcontext((tmp_path, "a" * 40, True))
    daemon._jailed_setup.return_value = 30
    vm = daemon.pool.create.return_value
    vm.artifact_digest = "a" * 64
    vm.vm_id = "vm"
    vm.exec.return_value = MagicMock(
        exit_code=0, stdout="", stderr="", elapsed_ms=1.0, guest_uid=1000
    )
    daemon._sign_verify_reply.return_value = {}
    req = worker._Verify(repo_path=str(tmp_path), patch="test", verify_cmd="true")
    with (
        patch.object(worker, "inspect_unified_diff", return_value=MagicMock(ok=True)),
        patch.object(worker, "_vm_isolation", return_value=(True, 0)),
        patch.object(worker, "_guest_timed_out", return_value=False),
        patch.object(ht, "HostTelemetryCollector") as collector,
    ):
        order = MagicMock()
        order.attach_mock(daemon._jailed_setup, "setup")
        order.attach_mock(collector, "collector")
        order.attach_mock(vm.exec, "execute")
        collector.return_value.__enter__.return_value.telemetry = HostTelemetry(cycles=12)
        response = worker.ClusterWorkerDaemon._verify_jailed(daemon, req)
    collector.assert_called_once_with(vm.telemetry_target, enable_pmu=enable_pmu)
    names = [call[0] for call in order.mock_calls]
    assert names == [
        "setup",
        "collector",
        "collector().__enter__",
        "execute",
        "collector().__exit__",
    ]
    receipt = response["runner_receipt"]
    assert isinstance(receipt, dict)
    expected = HostTelemetry(cycles=12).model_dump()
    assert receipt["host_telemetry"] == response["host_telemetry"] == expected


@pytest.mark.skipif(sys.platform != "linux", reason="Linux perf")
def test_real_perf() -> None:
    try:
        fd = ht._open_event(0, 0, 1)
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.EACCES, errno.ENOENT, errno.EOPNOTSUPP, errno.ENOSYS):
            pytest.skip(str(exc))
        raise
    try:
        for command in (ht._RESET, ht._ENABLE, ht._DISABLE):
            ht._control(fd, command)
        assert len(os.read(fd, 24)) == 24
    finally:
        os.close(fd)


def test_exit_logs_warning_and_stays_nonfatal_on_collection_and_cleanup_errors(
    target: ht.Target,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="swarmlab.sandbox.host_telemetry")

    with (
        patch.object(ht, "_open_event", side_effect=PermissionError(errno.EPERM, "perf")),
        patch.object(ht, "_snapshot", side_effect=[{}, RuntimeError("cgroup read boom")]),
        ht.HostTelemetryCollector(target, proc=tmp_path) as collector,
    ):
        pass

    assert collector.telemetry.pmu_unavailable_reason == "unavailable"
    assert any(
        "host telemetry collection failed during __exit__" in rec.message for rec in caplog.records
    )

    caplog.clear()
    with (
        pytest.raises(ValueError, match="guest boom"),
        patch.object(ht, "_open_event", side_effect=PermissionError(errno.EPERM, "perf")),
        patch.object(ht.HostTelemetry, "model_validate", side_effect=RuntimeError("validate boom")),
        ht.HostTelemetryCollector(target, proc=tmp_path),
    ):
        raise ValueError("guest boom")

    assert any(
        "host telemetry collection failed during __exit__" in rec.message for rec in caplog.records
    )


def test_exit_logs_warning_on_pmu_and_fd_cleanup_errors(
    target: ht.Target,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="swarmlab.sandbox.host_telemetry")
    fds = [os.open(os.devnull, os.O_RDONLY) for _ in ht._EVENTS]

    def _fail_on_disable(_fd: int, op: int) -> None:
        if op == ht._DISABLE:
            raise OSError(errno.EIO, "ioctl boom")

    with (
        patch.object(ht, "_open_event", side_effect=fds),
        patch.object(ht, "_control", side_effect=_fail_on_disable),
        ht.HostTelemetryCollector(target, proc=tmp_path) as collector,
    ):
        collector.stack.callback(
            lambda: (_ for _ in ()).throw(OSError(errno.EBADF, "bad fd on close"))
        )

    assert collector.telemetry.pmu_unavailable_reason == "EIO"
    messages = [rec.message for rec in caplog.records]
    assert any("host telemetry PMU disable/read failed" in msg for msg in messages)
    assert any("host telemetry FD cleanup failed during __exit__" in msg for msg in messages)
    assert any("cgroup telemetry read skipped" in msg for msg in messages)
