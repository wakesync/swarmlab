"""Offline GPU inventory, lease and wire contract tests."""

import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from swarmlab.cluster.portfolio_daemon import WorkerHealthPoller
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon, main
from swarmlab.sandbox.firecracker import (
    FirecrackerBackend,
    FirecrackerInteractiveSession,
    GuestTimeoutError,
    GuestTransportError,
)
from swarmlab.sandbox.gpu_slot_pool import (
    GpuDiscoveryError,
    GpuPoolExhausted,
    GpuSlotPool,
    discover_nvidia_gpus,
    parse_gpu_device_specs,
    parse_nvidia_smi_csv,
)
from test_firecracker_cluster import TEST_TOKEN, api, backend, pool


def test_inventory() -> None:
    row = '0, GPU-0, "RTX, 6000", 49152, 8.9, 00000000:01:00.0'
    assert parse_nvidia_smi_csv(row)[0].name == "RTX, 6000"
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=row))
    assert discover_nvidia_gpus(runner) == parse_nvidia_smi_csv(row)
    assert 0 < runner.call_args.kwargs["timeout"] <= 10
    for bad in (
        "",
        row + "\n" + row,
        "0, GPU-0",
        row.replace("49152", "0"),
        row.replace("RTX", "R\x00TX"),
        row.replace("8.9", "N/A"),
    ):
        with pytest.raises(GpuDiscoveryError):
            parse_nvidia_smi_csv(bad)
    with pytest.raises(GpuDiscoveryError):
        discover_nvidia_gpus(Mock(side_effect=FileNotFoundError()))
    for control in "\n\r\t\x7f":
        for spec in (control + "0", "0" + control):
            with pytest.raises(ValueError):
                parse_gpu_device_specs([spec])
    for bad in ("0,0", "1:GPU-a:A:5,2:GPU-a:B:4", "-1", "0:X:A:1::\u06601:00.0"):
        with pytest.raises(ValueError):
            parse_gpu_device_specs([bad])


def test_lease_ownership() -> None:
    g = GpuSlotPool(parse_gpu_device_specs(["1:GPU-1:H100:81920:9.0", "0"]))
    for reason in ("", "  ", "oops\n"):
        with pytest.raises(ValueError):
            g.quarantine(0, reason)
    with pytest.raises(ValueError):
        g.health_snapshot(min_vram_mib=True)
    lease = g.reserve(min_vram_mib=1000)
    assert g.isolation_env(lease)["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert g.isolation_env(lease)["CUDA_VISIBLE_DEVICES"] == "GPU-1"
    assert g.oci_cdi_devices(lease) == ("nvidia.com/gpu=GPU-1",)
    with pytest.raises(ValueError):
        g.release(replace(lease))
    with pytest.raises(ValueError):
        g.clear_quarantine(1)
    g.release(lease, dirty=True, fault_reason="timeout")
    with pytest.raises(ValueError):
        g.release(lease)
    with pytest.raises(GpuPoolExhausted):
        g.reserve(2)
    assert g.health_snapshot()["quarantined_gpus"] == {1: "timeout"}
    g.clear_quarantine(1)
    both = g.reserve(2)
    assert g.isolation_env(both)["NVIDIA_VISIBLE_DEVICES"] == "0,GPU-1"
    g.release(both)


def test_concurrent_reservations() -> None:
    g = GpuSlotPool(parse_gpu_device_specs(["0,1,2,3"]))
    barrier = threading.Barrier(4, timeout=5)

    def run(_: int) -> int:
        lease = g.reserve()
        try:
            barrier.wait()
            with pytest.raises(GpuPoolExhausted):
                g.reserve()
            barrier.wait()
            return lease.devices[0].index
        finally:
            g.release(lease)

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert sorted(workers.map(run, range(4))) == list(range(4))
    assert g.health_snapshot()["available_gpu_slots"] == 4


@pytest.mark.parametrize("mode", ["cpu", "timeout", "shutdown", "transport"])
def test_gpu_http(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    g = GpuSlotPool(parse_gpu_device_specs(["0"]))
    with tempfile.TemporaryDirectory(prefix="gpu-") as tmp:
        root = Path(tmp)
        d = ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=pool(root, monkeypatch),
            backend=backend(root),
            repo_root=root,
            max_sessions=2,
            gpu_pool=None if mode == "cpu" else g,
            hardware="cpu_firecracker" if mode == "cpu" else "gpu_h100",
            tags=("triton", "cuda"),
        )
        d.start()
        try:
            health = api(d, "GET", "/v1/health")[1]
            assert health["witness_only"] is health["draining"] is False
            if mode == "cpu":
                assert (
                    health["hardware"] == "cpu_firecracker"
                    and health["max_slots"] == 2
                    and "gpu_slots" not in health
                )
                return
            assert health["hardware"] == "gpu_h100" and health["tags"] == ["cuda", "triton"]
            verify: dict[str, object] = {"verify_cmd": "true"}
            if mode == "transport":
                status, response = api(d, "POST", "/v1/verify", verify)
                assert status == 200 and "CUDA_VISIBLE_DEVICES=0" in str(response["runner_receipt"])
                assert g.health_snapshot()["available_gpu_slots"] == 1
                monkeypatch.setattr(
                    FirecrackerBackend,
                    "run_verified_receipt",
                    Mock(side_effect=GuestTransportError("lost")),
                )
                assert api(d, "POST", "/v1/verify", verify)[0] == 502
            else:
                status, data = api(d, "POST", "/v1/sessions", {})
                assert status == 200, data
                registry = WorkerRegistry()
                registry.register(WorkerRecord("gpu", f"http://127.0.0.1:{d.port}", "gpu_h100"))
                poller = WorkerHealthPoller(registry, worker_token=TEST_TOKEN)
                try:
                    assert poller.poll() == 1
                    w = registry.get("gpu")
                    assert w and w.active_slots == w.max_slots == 1
                finally:
                    poller.close()
                assert api(d, "POST", "/v1/sessions", {})[0] == 503
                assert api(d, "POST", "/v1/verify", verify)[0] == 503
                if mode == "shutdown":
                    return
                execute = Mock(side_effect=GuestTimeoutError("timeout"))
                monkeypatch.setattr(FirecrackerInteractiveSession, "exec", execute)
                assert (
                    api(d, "POST", f"/v1/sessions/{data['session_id']}/exec", {"cmd": "true"})[0]
                    == 504
                )
                assert "CUDA_VISIBLE_DEVICES=0" in execute.call_args.args[0]
            health = api(d, "GET", "/v1/health")[1]
            if mode == "timeout":
                assert health["available_gpu_slots"] == 1
                return
            assert health["max_slots"] == health["active_slots"] == 0
            assert health["quarantined_gpu_slots"] == 1
        finally:
            d.close()
            assert d.wait_closed(10)
            assert g.health_snapshot()["active_gpu_slots"] == 0
            if mode == "shutdown":
                assert g.health_snapshot()["available_gpu_slots"] == 1


@pytest.mark.parametrize(
    "args",
    [
        ["--gpu-discover", "--gpu-devices", "0"],
        ["--gpu-devices", "0", "--hardware", "gpu_a", "--gpu-min-vram-mib", "2"],
        ["--worker-tag", "bad\t"],
        ["--gpu-devices", "0"],
    ],
)
def test_invalid_cli(args: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("mode", ["delete", "dirty", "reap", "abort", "exclusive", "legacy"])
def test_gpu_lifecycle(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    g = GpuSlotPool(parse_gpu_device_specs(["0,1,2"]))
    with tempfile.TemporaryDirectory(prefix="gpu-") as tmp:
        root = Path(tmp)
        d = ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=pool(root, monkeypatch),
            backend=backend(root),
            repo_root=root,
            max_sessions=2,
            gpu_pool=g,
            hardware="gpu_test",
            jailed_verify=mode != "legacy",
            exclusive_verify=mode == "exclusive",
        )
        close = FirecrackerInteractiveSession.close

        def dirty_close(vm: FirecrackerInteractiveSession) -> None:
            close(vm)
            vm.teardown_clean = False

        d.start()
        try:
            assert d.pool.jailer is None
            expected = 1 if mode == "exclusive" else 2
            assert api(d, "GET", "/v1/health")[1]["max_slots"] == expected
            for path in ("sessions", "verify"):
                payload: dict[str, object] = {"repo_url": "https://invalid.example/no.git"}
                if path == "verify":
                    payload["verify_cmd"] = "true"
                assert api(d, "POST", f"/v1/{path}", payload)[0] == 400
                assert g.health_snapshot()["available_gpu_slots"] == 3
            if mode == "legacy":
                monkeypatch.setattr(FirecrackerBackend, "is_available", Mock(return_value=False))
                assert api(d, "POST", "/v1/verify", {"verify_cmd": "true"})[0] >= 500
                assert g.health_snapshot()["available_gpu_slots"] == 3
                return
            if mode in ("dirty", "abort"):
                monkeypatch.setattr(FirecrackerInteractiveSession, "close", dirty_close)
            if mode == "abort":
                monkeypatch.setattr(d.stop_event, "is_set", lambda: True)
                assert api(d, "POST", "/v1/sessions", {})[0] == 503
                assert g.health_snapshot()["quarantined_gpu_slots"] == 1
                monkeypatch.undo()
                return
            status, data = api(d, "POST", "/v1/sessions", {})
            assert status == 200, data
            sid = str(data["session_id"])
            health = api(d, "GET", "/v1/health")[1]
            assert health["active_slots"] == 1 and health["max_slots"] == expected
            if mode == "exclusive":
                assert api(d, "POST", "/v1/verify", {"verify_cmd": "true"})[0] == 429
            if mode == "reap":
                d.sessions[sid].touched -= d.idle_seconds + 1
                d._reap_once()
            else:
                assert api(d, "DELETE", f"/v1/sessions/{sid}")[0] == 200
            assert g.health_snapshot()["available_gpu_slots"] == (2 if mode == "dirty" else 3)
            if mode == "reap":
                monkeypatch.setattr(
                    FirecrackerInteractiveSession,
                    "exec",
                    Mock(side_effect=[Mock(exit_code=0), GuestTimeoutError()]),
                )
            status, data = api(d, "POST", "/v1/verify", {"verify_cmd": "true"})
            assert status == 200 and data["security_acceptance"] is False, data
            receipt = data["runner_receipt"]
            assert isinstance(receipt, dict) and receipt["timed_out"] is (mode == "reap")
            assert g.health_snapshot()["available_gpu_slots"] == (1 if mode == "dirty" else 3)
        finally:
            d.close()
            assert d.wait_closed(10)
