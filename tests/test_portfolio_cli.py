from __future__ import annotations

import http.client
import http.server
import json
import os
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.portfolio_cli import (
    MAX_CONTROL_BODY_BYTES,
    MAX_MANIFEST_BYTES,
    DryRunDispatchRunner,
    HillConfig,
    PortfolioControlServer,
    PortfolioDaemonApp,
    PortfolioManifest,
    SubprocessDispatchRunner,
    WorkerBootstrap,
    _default_fleet_argv,
    build_parser,
    load_manifest,
    main,
)
from swarmlab.cluster.portfolio_daemon import WorkerHealthPoller
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.core.portfolio import PoolHeadroom


def _write_json(path: Path, data: Mapping[str, object]) -> Path:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        req_headers = dict(headers) if headers else {}
        if body is not None:
            req_headers.setdefault("Content-Type", "application/json")
            req_headers.setdefault("Content-Length", str(len(body)))
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        parsed = cast(dict[str, Any], json.loads(raw.decode("utf-8"))) if raw else {}
        return resp.status, parsed
    finally:
        conn.close()


def _sample_manifest_dict() -> dict[str, object]:
    return {
        "router_url": "http://127.0.0.1:18999/status",
        "worker_ttl_s": 45.0,
        "poll_interval_s": 10.0,
        "tick_interval_s": 2.5,
        "safety_margin": 1,
        "hills": [
            {
                "hill_id": "hill-a",
                "problem_id": "prob-a",
                "required_hardware": "cpu",
                "required_tags": ["linux", "avx2"],
                "inference_tier": "frontier",
                "max_slots": 4,
                "priority": 10,
                "problem_path": "/srv/problems/a.yaml",
                "repo_path": "/srv/repos/a",
                "ledger_dir": "/srv/ledgers/a",
                "extra_args": ["--model", "claude-opus"],
            },
            {
                "hill_id": "hill-b",
                "problem_id": "prob-b",
                "required_tags": [],
                "inference_tier": "oss",
                "max_slots": 2,
                "priority": 5,
            },
        ],
        "workers": [
            {
                "worker_id": "w1",
                "url": "http://127.0.0.1:18910",
                "hardware": "cpu",
                "tags": ["linux", "avx2"],
                "max_slots": 4,
                "witness_only": False,
            },
            {
                "worker_id": "w2",
                "url": "http://127.0.0.1:18911",
                "tags": ["linux"],
                "max_slots": 2,
                "witness_only": True,
            },
        ],
    }


def _noop_poller(registry: WorkerRegistry) -> WorkerHealthPoller:
    return WorkerHealthPoller(registry, probe=lambda _w: {"ok": True})


# ---------------------------------------------------------------------------
# 1. Manifest loading tests
# ---------------------------------------------------------------------------


def test_load_manifest_valid(tmp_path: Path) -> None:
    manifest_file = _write_json(tmp_path / "portfolio.json", _sample_manifest_dict())
    manifest = load_manifest(manifest_file)

    assert manifest.router_url == "http://127.0.0.1:18999/status"
    assert manifest.worker_ttl_s == 45.0
    assert manifest.poll_interval_s == 10.0
    assert manifest.tick_interval_s == 2.5
    assert manifest.safety_margin == 1
    assert len(manifest.hills) == 2
    assert len(manifest.workers) == 2

    hill_a = manifest.hills[0]
    assert hill_a.hill_id == "hill-a"
    assert hill_a.required_tags == frozenset({"linux", "avx2"})
    assert hill_a.inference_tier == "frontier"
    assert hill_a.extra_args == ("--model", "claude-opus")
    spec_a = hill_a.to_hill_spec()
    assert spec_a.hill_id == "hill-a"
    assert spec_a.max_slots == 4
    assert spec_a.priority == 10

    w2 = manifest.workers[1]
    assert w2.worker_id == "w2"
    assert w2.witness_only is True
    assert w2.hardware == "cpu"


def test_load_manifest_rejects_symlink_directory_and_oversize(tmp_path: Path) -> None:
    target = _write_json(tmp_path / "real.json", _sample_manifest_dict())
    link = tmp_path / "link.json"
    os.symlink(target, link)
    with pytest.raises(ValueError, match="symlink"):
        load_manifest(link)

    subdir = tmp_path / "subdir"
    subdir.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        load_manifest(subdir)

    big = tmp_path / "big.json"
    big.write_bytes(b" " * (MAX_MANIFEST_BYTES + 1))
    with pytest.raises(ValueError, match="maximum size"):
        load_manifest(big)


def test_load_manifest_rejects_duplicates_and_bad_types(tmp_path: Path) -> None:
    dup_hills = _sample_manifest_dict()
    dup_hills["hills"] = [
        {"hill_id": "dup", "problem_id": "p1"},
        {"hill_id": "dup", "problem_id": "p2"},
    ]
    with pytest.raises(ValueError, match="duplicate hill_id"):
        load_manifest(_write_json(tmp_path / "dup_h.json", dup_hills))

    dup_workers = _sample_manifest_dict()
    dup_workers["workers"] = [
        {"worker_id": "w1", "url": "http://127.0.0.1:18910"},
        {"worker_id": "w1", "url": "http://127.0.0.1:18911"},
    ]
    with pytest.raises(ValueError, match="duplicate worker_id"):
        load_manifest(_write_json(tmp_path / "dup_w.json", dup_workers))

    bad_bool_slots = {
        "hills": [{"hill_id": "h1", "problem_id": "p1", "max_slots": True}],
    }
    with pytest.raises(ValueError, match="integer"):
        load_manifest(_write_json(tmp_path / "bad_bool.json", bad_bool_slots))

    bad_extra_args = {
        "hills": [{"hill_id": "h1", "problem_id": "p1", "extra_args": [123]}],
    }
    with pytest.raises(ValueError, match="string"):
        load_manifest(_write_json(tmp_path / "bad_args.json", bad_extra_args))

    bad_scheme = {
        "hills": [],
        "workers": [{"worker_id": "w1", "url": "file:///etc/passwd"}],
    }
    with pytest.raises(ValueError, match="http or https"):
        load_manifest(_write_json(tmp_path / "bad_url.json", bad_scheme))

    unknown_key: dict[str, object] = {"hills": [], "bogus_field": 1}
    with pytest.raises(ValueError, match="unsupported keys"):
        load_manifest(_write_json(tmp_path / "unknown.json", unknown_key))


@pytest.mark.parametrize(
    ("field_name", "raw_value"),
    [
        ("tick_interval_s", "-1.0"),
        ("tick_interval_s", "0"),
        ("poll_interval_s", "-5"),
        ("worker_ttl_s", "0"),
        ("tick_interval_s", "NaN"),
        ("poll_interval_s", "Infinity"),
        ("worker_ttl_s", "-Infinity"),
        ("safety_margin", "-1"),
        ("safety_margin", "true"),
    ],
)
def test_load_manifest_rejects_invalid_intervals_and_margin(
    tmp_path: Path, field_name: str, raw_value: str
) -> None:
    path = tmp_path / f"bad_{field_name}.json"
    path.write_text(f'{{"hills": [], "{field_name}": {raw_value}}}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(path)


# ---------------------------------------------------------------------------
# 2. Control HTTP API tests
# ---------------------------------------------------------------------------


def test_control_server_refuses_non_loopback_without_token() -> None:
    manifest = PortfolioManifest(hills=(HillConfig("h1", "p1"),))
    app = PortfolioDaemonApp(manifest, dry_run=True, health_poller=_noop_poller(WorkerRegistry()))
    try:
        with pytest.raises(ValueError, match="non-loopback"):
            PortfolioControlServer(app, host="0.0.0.0", port=0, control_token=None)
        with pytest.raises(ValueError, match="non-loopback"):
            PortfolioControlServer(app, host="10.77.0.1", port=0, control_token=None)
        # Non-loopback WITH a valid token passes validation (no bind performed until start()).
        srv = PortfolioControlServer(app, host="0.0.0.0", port=0, control_token="cluster-secret-42")
        assert srv.host == "0.0.0.0"
    finally:
        app.close()


def test_control_api_full_lifecycle_and_auth() -> None:
    token = "super-secret-control-token-99"
    registry = WorkerRegistry()
    manifest = PortfolioManifest(
        hills=(
            HillConfig("h1", "p1", max_slots=2, priority=5, inference_tier="frontier"),
            HillConfig("h2", "p2", max_slots=1, priority=2, inference_tier="oss"),
        ),
        workers=(),
    )
    app = PortfolioDaemonApp(
        manifest,
        dry_run=True,
        registry=registry,
        health_poller=_noop_poller(registry),
        headroom_probe=lambda: PoolHeadroom(4, 4),
        bind_host="127.0.0.1",
        control_port=0,
        control_token=token,
    )
    with app:
        assert app.control_server is not None
        host = app.control_server.host
        port = app.control_server.port
        hdr_x = {"X-Swarmlab-Control-Token": token}
        hdr_bearer = {"Authorization": f"Bearer {token}"}

        # /v1/health is unauthenticated and does not leak the token.
        code, health = _http_request(host, port, "GET", "/v1/health")
        assert code == 200
        assert health == {"ok": True, "ticks": 0, "healthy_workers": 0, "active_slots": 0}
        assert token not in json.dumps(health)

        # Auth enforcement on /v1/status and POST routes.
        assert _http_request(host, port, "GET", "/v1/status")[0] == 401
        assert (
            _http_request(
                host, port, "GET", "/v1/status", headers={"X-Swarmlab-Control-Token": "wrong"}
            )[0]
            == 401
        )
        assert (
            _http_request(
                host, port, "GET", "/v1/status", headers={"Authorization": "Bearer wrong"}
            )[0]
            == 401
        )
        assert (
            _http_request(
                host,
                port,
                "GET",
                "/v1/status",
                headers={
                    "X-Swarmlab-Control-Token": token,
                    "Authorization": "Bearer wrong",
                },
            )[0]
            == 401
        )

        # Both X-Swarmlab-Control-Token and Authorization: Bearer succeed.
        code, status0 = _http_request(host, port, "GET", "/v1/status", headers=hdr_x)
        assert code == 200
        assert status0["last_tick"] is None
        assert len(status0["hills"]) == 2
        assert _http_request(host, port, "GET", "/v1/status", headers=hdr_bearer)[0] == 200

        # Unknown route -> 404; wrong method -> 405.
        assert _http_request(host, port, "GET", "/v1/does-not-exist", headers=hdr_x)[0] == 404
        assert _http_request(host, port, "POST", "/v1/health", headers=hdr_x)[0] == 405

        # Wrong Content-Type -> 415.
        code, _ = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/register",
            body=b'{"worker_id":"w1","url":"http://127.0.0.1:18910"}',
            headers={**hdr_x, "Content-Type": "text/plain"},
        )
        assert code == 415

        # Oversize body -> 413.
        oversize = b"{" + (b" " * (MAX_CONTROL_BODY_BYTES + 10)) + b"}"
        code, _ = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/register",
            body=oversize,
            headers=hdr_x,
        )
        assert code == 413

        # Register worker via control API (reject bad scheme first).
        bad_reg = json.dumps({"worker_id": "bad", "url": "ftp://example.com"}).encode()
        assert (
            _http_request(host, port, "POST", "/v1/workers/register", body=bad_reg, headers=hdr_x)[
                0
            ]
            == 400
        )

        good_reg = json.dumps(
            {
                "worker_id": "w1",
                "url": "http://127.0.0.1:18910",
                "hardware": "cpu",
                "tags": ["linux"],
                "max_slots": 3,
                "witness_only": False,
            }
        ).encode()
        code, reg_resp = _http_request(
            host, port, "POST", "/v1/workers/register", body=good_reg, headers=hdr_bearer
        )
        assert code == 200
        assert reg_resp["ok"] is True
        assert reg_resp["worker_id"] == "w1"
        epoch1 = int(reg_resp["epoch"])
        assert epoch1 >= 1

        # Run a tick so slots get allocated to h1 (2) and h2 (1).
        tick_res = app.run_tick()
        assert len(tick_res.dispatched) == 3

        code, status1 = _http_request(host, port, "GET", "/v1/status", headers=hdr_x)
        assert code == 200
        assert status1["ticks"] == 1
        assert status1["last_tick"]["dispatched_count"] == 3
        assert status1["last_tick"]["headroom"] == {"frontier_slots": 4, "oss_slots": 4}
        workers_by_id = {w["worker_id"]: w for w in status1["workers"]}
        assert workers_by_id["w1"]["epoch"] == epoch1
        assert workers_by_id["w1"]["healthy"] is True

        # Drain unknown worker -> 404; drain & undrain w1 -> 200 preserving heartbeat ts.
        assert (
            _http_request(
                host,
                port,
                "POST",
                "/v1/workers/drain",
                body=json.dumps({"worker_id": "ghost", "draining": True}).encode(),
                headers=hdr_x,
            )[0]
            == 404
        )
        hb_before = registry.get("w1")
        assert hb_before is not None
        code, drain_resp = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/drain",
            body=json.dumps({"worker_id": "w1", "draining": True}).encode(),
            headers=hdr_x,
        )
        assert code == 200
        assert drain_resp["draining"] is True
        w1_drained = registry.get("w1")
        assert w1_drained is not None and w1_drained.draining is True

        code, undrain_resp = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/drain",
            body=json.dumps({"worker_id": "w1", "draining": False}).encode(),
            headers=hdr_x,
        )
        assert code == 200
        assert undrain_resp["draining"] is False
        w1_undrained = registry.get("w1")
        assert w1_undrained is not None
        assert w1_undrained.draining is False
        assert w1_undrained.last_heartbeat_s == hb_before.last_heartbeat_s

        # Pause & resume hill; unknown hill -> 404.
        assert (
            _http_request(
                host,
                port,
                "POST",
                "/v1/hills/pause",
                body=json.dumps({"hill_id": "unknown", "paused": True}).encode(),
                headers=hdr_x,
            )[0]
            == 404
        )
        code, pause_resp = _http_request(
            host,
            port,
            "POST",
            "/v1/hills/pause",
            body=json.dumps({"hill_id": "h2", "paused": True}).encode(),
            headers=hdr_x,
        )
        assert code == 200 and pause_resp["paused"] is True
        assert app.supervisor.get_hill("h2").paused is True

        code, resume_resp = _http_request(
            host,
            port,
            "POST",
            "/v1/hills/pause",
            body=json.dumps({"hill_id": "h2", "paused": False}).encode(),
            headers=hdr_x,
        )
        assert code == 200 and resume_resp["paused"] is False
        assert app.supervisor.get_hill("h2").paused is False

        # /v1/episodes/complete with wrong worker_epoch does NOT release active slot,
        # while matching worker_epoch releases exactly 1 slot.
        code, stale_ep = _http_request(
            host,
            port,
            "POST",
            "/v1/episodes/complete",
            body=json.dumps(
                {
                    "hill_id": "h1",
                    "improved": False,
                    "worker_id": "w1",
                    "worker_epoch": epoch1 + 99,
                }
            ).encode(),
            headers=hdr_x,
        )
        assert code == 200
        assert stale_ep["active_slots"] == 2
        assert stale_ep["consecutive_stalls"] == 1

        code, good_ep = _http_request(
            host,
            port,
            "POST",
            "/v1/episodes/complete",
            body=json.dumps(
                {
                    "hill_id": "h1",
                    "improved": True,
                    "worker_id": "w1",
                    "worker_epoch": epoch1,
                }
            ).encode(),
            headers=hdr_bearer,
        )
        assert code == 200
        assert good_ep["active_slots"] == 1
        assert good_ep["consecutive_stalls"] == 0
        assert good_ep["recent_improvements"] == 1

        # Deregister w1 releases all remaining slots (1 on h1 + 1 on h2 = 2).
        code, dereg = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/deregister",
            body=json.dumps({"worker_id": "w1"}).encode(),
            headers=hdr_x,
        )
        assert code == 200
        assert dereg["deregistered"] is True
        assert dereg["released_slots"] == 2
        assert app.supervisor.get_hill("h1").active_slots == 0
        assert app.supervisor.get_hill("h2").active_slots == 0

        # Deregistering again -> 404.
        assert (
            _http_request(
                host,
                port,
                "POST",
                "/v1/workers/deregister",
                body=json.dumps({"worker_id": "w1"}).encode(),
                headers=hdr_x,
            )[0]
            == 404
        )


# ---------------------------------------------------------------------------
# 3. End-to-end daemon loop, CLI, state persistence, and subprocess dispatch
# ---------------------------------------------------------------------------


def test_cli_once_and_state_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Start a tiny local worker health HTTP server so real polling succeeds fast.
    class _WorkerHealthHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            body = json.dumps({"ok": True, "max_slots": 2, "active_slots": 0}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    worker_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _WorkerHealthHandler)
    worker_thread = threading.Thread(target=worker_srv.serve_forever, daemon=True)
    worker_thread.start()
    try:
        worker_port = int(worker_srv.server_address[1])
        manifest_path = _write_json(
            tmp_path / "manifest.json",
            {
                "tick_interval_s": 0.05,
                "poll_interval_s": 0.05,
                "worker_ttl_s": 30.0,
                "hills": [
                    {"hill_id": "h1", "problem_id": "p1", "max_slots": 1, "priority": 4},
                ],
                "workers": [
                    {
                        "worker_id": "w1",
                        "url": f"http://127.0.0.1:{worker_port}",
                        "max_slots": 2,
                    }
                ],
            },
        )
        state_path = tmp_path / "portfolio-state.json"
        monkeypatch.setenv("SWARMLAB_CONTROL_TOKEN", "cli-test-token")

        rc = main(
            [
                "--manifest",
                str(manifest_path),
                "--state-path",
                str(state_path),
                "--control-port",
                "0",
                "--once",
                "--dry-run",
            ]
        )
        assert rc == 0
        assert state_path.exists()

        saved = json.loads(state_path.read_text(encoding="utf-8"))
        assert saved["version"] == 1
        assert saved["hills"][0]["hill_id"] == "h1"
        assert saved["hills"][0]["active_slots"] == 1

        # Restart with an updated manifest that adds hill h2; h1's saved state must load.
        manifest2 = load_manifest(
            _write_json(
                tmp_path / "manifest2.json",
                {
                    "tick_interval_s": 0.05,
                    "poll_interval_s": 0.05,
                    "hills": [
                        {"hill_id": "h1", "problem_id": "p1", "max_slots": 1, "priority": 4},
                        {"hill_id": "h2", "problem_id": "p2", "max_slots": 1, "priority": 2},
                    ],
                    "workers": [
                        {
                            "worker_id": "w1",
                            "url": f"http://127.0.0.1:{worker_port}",
                            "max_slots": 2,
                        }
                    ],
                },
            )
        )
        app2 = PortfolioDaemonApp(
            manifest2,
            state_path=state_path,
            dry_run=True,
        )
        try:
            assert app2.supervisor.get_hill("h1").active_slots == 1
            assert app2.supervisor.get_hill("h2").active_slots == 0
            assert app2.run(max_ticks=2) == 0
            assert app2.ticks == 2
            assert isinstance(app2.dispatcher, DryRunDispatchRunner)
            assert any(rec.hill_id == "h2" for rec in app2.dispatcher.records)
        finally:
            app2.close()
    finally:
        worker_srv.shutdown()
        worker_thread.join(timeout=3.0)
        worker_srv.server_close()


def test_real_subprocess_dispatch_triggers_epoch_outcome_and_frees_slot(tmp_path: Path) -> None:
    completed_events: list[tuple[str, bool, str, int | None]] = []
    registry = WorkerRegistry()
    hill_cfg = HillConfig(
        hill_id="h-sub",
        problem_id="p-sub",
        max_slots=1,
        priority=5,
        problem_path="/tmp/p.yaml",
        repo_path="/tmp/repo",
        ledger_dir="/tmp/ledger",
        extra_args=("--max-turns", "4"),
    )
    # Also verify default fleet_runner argv shape without running it.
    default_argv = _default_fleet_argv(hill_cfg, "w1", "http://127.0.0.1:18910")
    assert default_argv[:6] == [
        sys.executable,
        "-m",
        "swarmlab.cluster.fleet_runner",
        "--worker",
        "http://127.0.0.1:18910",
        "--episodes",
    ]
    assert "--problem" in default_argv and "/tmp/p.yaml" in default_argv
    assert "--repo-path" in default_argv and "/tmp/repo" in default_argv
    assert "--ledger" in default_argv and "/tmp/ledger" in default_argv
    assert default_argv[-2:] == ["--max-turns", "4"]

    manifest = PortfolioManifest(
        hills=(HillConfig("h-sub", "p-sub", max_slots=1, priority=5),),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=1),),
        tick_interval_s=0.05,
        poll_interval_s=60.0,
    )
    state_path = tmp_path / "sub-state.json"

    app_ref: list[PortfolioDaemonApp] = []

    def on_complete(hill_id: str, improved: bool, worker_id: str, worker_epoch: int | None) -> None:
        completed_events.append((hill_id, improved, worker_id, worker_epoch))
        app_ref[0]._on_subprocess_complete(hill_id, improved, worker_id, worker_epoch)

    runner = SubprocessDispatchRunner(
        {"h-sub": manifest.hills[0]},
        on_complete,
        command_template=(
            sys.executable,
            "-c",
            "import sys; assert sys.argv[1] == 'h-sub'; sys.exit(0)",
            "{hill_id}",
        ),
        epoch_resolver=registry.epoch,
    )
    app = PortfolioDaemonApp(
        manifest,
        state_path=state_path,
        registry=registry,
        health_poller=_noop_poller(registry),
        headroom_probe=lambda: PoolHeadroom(2, 2),
        dispatcher=runner,
    )
    app_ref.append(app)
    try:
        expected_epoch = registry.epoch("w1")
        assert expected_epoch is not None

        res1 = app.run_tick()
        assert len(res1.dispatched_slots) == 1
        assert res1.dispatched_slots[0].worker_epoch == expected_epoch

        # Wait for the real child process to exit and reaper to report outcome.
        assert runner.wait_all(timeout_s=5.0) is True
        assert completed_events == [("h-sub", True, "w1", expected_epoch)]

        hill_after = app.supervisor.get_hill("h-sub")
        assert hill_after.active_slots == 0
        assert hill_after.recent_improvements == 1

        # Slot is free again, so a second tick dispatches a fresh episode!
        res2 = app.run_tick()
        assert len(res2.dispatched_slots) == 1
        assert runner.wait_all(timeout_s=5.0) is True
        assert len(completed_events) == 2
        assert app.supervisor.get_hill("h-sub").recent_improvements == 2
        assert app.supervisor.get_hill("h-sub").active_slots == 0
    finally:
        app.close()


def test_subprocess_epoch_isolation_across_worker_reregistration(tmp_path: Path) -> None:
    gate_file = tmp_path / "release_epoch1.flag"
    registry = WorkerRegistry()
    manifest = PortfolioManifest(
        hills=(HillConfig("h1", "p1", max_slots=1),),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=1),),
    )

    seen: list[tuple[str, bool, str, int | None]] = []
    app_ref: list[PortfolioDaemonApp] = []

    def on_complete(hill_id: str, improved: bool, worker_id: str, worker_epoch: int | None) -> None:
        seen.append((hill_id, improved, worker_id, worker_epoch))
        app_ref[0]._on_subprocess_complete(hill_id, improved, worker_id, worker_epoch)

    call_num = 0

    def cmd_builder(_hill: HillConfig, _wid: str, _url: str) -> list[str]:
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            # Wait until gate_file appears, then exit 0.
            return [
                sys.executable,
                "-c",
                (
                    "import pathlib, time, sys; "
                    f"p = pathlib.Path({str(gate_file)!r}); "
                    "deadline = time.monotonic() + 5.0\n"
                    "while not p.exists() and time.monotonic() < deadline:\n"
                    "    time.sleep(0.02)\n"
                    "sys.exit(0)"
                ),
            ]
        # Second episode stays running until shutdown.
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    runner = SubprocessDispatchRunner(
        {"h1": manifest.hills[0]},
        on_complete,
        command_builder=cmd_builder,
        epoch_resolver=registry.epoch,
    )
    app = PortfolioDaemonApp(
        manifest,
        registry=registry,
        health_poller=_noop_poller(registry),
        headroom_probe=lambda: PoolHeadroom(2, 2),
        dispatcher=runner,
    )
    app_ref.append(app)
    try:
        ep1 = registry.epoch("w1")
        assert ep1 == 1
        res1 = app.run_tick()
        assert len(res1.dispatched_slots) == 1
        assert res1.dispatched_slots[0].worker_epoch == 1

        # Worker restarts on a new URL -> epoch bumps to 2.
        registry.register(
            WorkerRecord("w1", "http://127.0.0.1:18920", "cpu", max_slots=1),
            now=time.time(),
        )
        ep2 = registry.epoch("w1")
        assert ep2 == 2

        # Next tick reclaims stale epoch-1 slot and dispatches epoch-2 episode.
        res2 = app.run_tick()
        assert len(res2.dispatched_slots) == 1
        assert res2.dispatched_slots[0].worker_epoch == 2
        assert app.supervisor.get_hill("h1").active_slots == 1

        # Now let the old epoch-1 subprocess finish; it must NOT release epoch-2's slot!
        gate_file.write_text("go", encoding="utf-8")
        deadline = time.monotonic() + 5.0
        while not seen and time.monotonic() < deadline:
            time.sleep(0.02)
        assert seen == [("h1", True, "w1", 1)]
        assert app.supervisor.get_hill("h1").active_slots == 1
    finally:
        app.close()


# ---------------------------------------------------------------------------
# 4. Shutdown cleanup tests
# ---------------------------------------------------------------------------


def test_shutdown_reaps_inflight_subprocesses_cleanly() -> None:
    registry = WorkerRegistry()
    manifest = PortfolioManifest(
        hills=(HillConfig("h-long", "p-long", max_slots=2),),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=2),),
    )
    completions: list[tuple[str, bool, str, int | None]] = []

    runner = SubprocessDispatchRunner(
        {"h-long": manifest.hills[0]},
        lambda h, imp, w, ep: completions.append((h, imp, w, ep)),
        command_template=(sys.executable, "-c", "import time; time.sleep(60)"),
        epoch_resolver=registry.epoch,
    )
    app = PortfolioDaemonApp(
        manifest,
        registry=registry,
        health_poller=_noop_poller(registry),
        headroom_probe=lambda: PoolHeadroom(2, 2),
        dispatcher=runner,
    )

    res = app.run_tick()
    assert len(res.dispatched) == 2
    assert runner.in_flight_count() == 2

    started = time.monotonic()
    app.close()
    elapsed = time.monotonic() - started

    assert elapsed < 4.0
    assert runner.in_flight_count() == 0
    assert completions == []
    # Further dispatches after shutdown are rejected.
    with pytest.raises(RuntimeError, match="shutting down"):
        runner.dispatch("h-long", "w1", "http://127.0.0.1:18910")


def test_main_runs_safely_off_main_thread_and_parser_defaults(tmp_path: Path) -> None:
    parser = build_parser()
    parsed = parser.parse_args(["--manifest", "m.json"])
    assert parsed.bind_host == "127.0.0.1"
    assert parsed.control_port is None
    assert parsed.once is False
    assert parsed.dry_run is False

    manifest_path = _write_json(tmp_path / "m.json", {"hills": []})
    rc_box: list[int] = []

    def target() -> None:
        rc_box.append(main(["--manifest", str(manifest_path), "--once", "--dry-run"]))

    t = threading.Thread(target=target)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert rc_box == [0]

    # Invalid --max-ticks returns exit code 2.
    assert main(["--manifest", str(manifest_path), "--max-ticks", "0"]) == 2


def test_router_probe_integration_and_nonzero_subprocess_stall() -> None:
    class _RouterHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            payload = {
                "pool_limits": {"anthropic": 3, "oss-qwen": 2},
                "pool_inflight": {"anthropic": 1, "oss-qwen": 0},
                "oss_backends": {"qwen": {"limit": 2, "inflight": 0, "cooldown_s": 0.0}},
            }
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    router_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RouterHandler)
    router_thread = threading.Thread(target=router_srv.serve_forever, daemon=True)
    router_thread.start()
    try:
        router_port = int(router_srv.server_address[1])
        registry = WorkerRegistry()
        manifest = PortfolioManifest(
            hills=(HillConfig("h-fail", "p-fail", max_slots=2, inference_tier="frontier"),),
            workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=2),),
            router_url=f"http://127.0.0.1:{router_port}/status",
            safety_margin=1,
        )
        app_ref: list[PortfolioDaemonApp] = []
        runner = SubprocessDispatchRunner(
            {"h-fail": manifest.hills[0]},
            lambda h, imp, w, ep: app_ref[0]._on_subprocess_complete(h, imp, w, ep),
            command_template=(sys.executable, "-c", "import sys; sys.exit(3)"),
            epoch_resolver=registry.epoch,
        )
        app = PortfolioDaemonApp(
            manifest,
            registry=registry,
            health_poller=_noop_poller(registry),
            dispatcher=runner,
        )
        app_ref.append(app)
        try:
            # anthropic limit 3 - inflight 1 - safety_margin 1 = 1 frontier slot.
            res = app.run_tick()
            assert res.headroom == PoolHeadroom(1, 2)
            assert len(res.dispatched_slots) == 1
            assert runner.wait_all(timeout_s=5.0) is True
            hill = app.supervisor.get_hill("h-fail")
            assert hill.active_slots == 0
            assert hill.consecutive_stalls == 1
            assert hill.recent_improvements == 0
        finally:
            app.close()
    finally:
        router_srv.shutdown()
        router_thread.join(timeout=3.0)
        router_srv.server_close()
