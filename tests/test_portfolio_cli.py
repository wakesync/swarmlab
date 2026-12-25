from __future__ import annotations

import http.client
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster import fleet_runner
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
    build_parser,
    load_manifest,
    main,
    parse_episode_improved,
    validate_default_fleet_argv,
)
from swarmlab.cluster.portfolio_daemon import WorkerHealthPoller
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.cluster.witness_admission import WitnessAdmissionGate
from swarmlab.core.portfolio import (
    HillSpec,
    PoolHeadroom,
    WorkerCapability,
    allocate_portfolio,
)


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
        dry_run=False,
        registry=registry,
        health_poller=_noop_poller(registry),
        headroom_probe=lambda: PoolHeadroom(4, 4),
        dispatcher=DryRunDispatchRunner(epoch_resolver=registry.epoch),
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
        for _ in range(app.supervisor.get_hill("h2").infra_error_pause_threshold):
            app.supervisor.record_episode_outcome(
                "h2", improved=False, errored=True, release_slot=False
            )
        assert app.supervisor.get_hill("h2").circuit_open

        code, resume_resp = _http_request(
            host,
            port,
            "POST",
            "/v1/hills/pause",
            body=json.dumps({"hill_id": "h2", "paused": False}).encode(),
            headers=hdr_x,
        )
        assert code == 200 and resume_resp["paused"] is False
        assert app.supervisor.get_hill("h2").pause_reason is None

        # Matching dispatch_id + epoch completes once, then duplicate dispatch_id -> 409.
        h1_slots = [s for s in tick_res.dispatched_slots if s.hill_id == "h1"]
        assert len(h1_slots) == 2 and h1_slots[0].dispatch_id is not None
        first_did = h1_slots[0].dispatch_id

        # /v1/status exposes active reservation dispatch_ids for callers.
        status_dids = {r["dispatch_id"] for r in status1["reservations"]}
        assert first_did in status_dids
        assert len(status1["reservations"]) == 3

        # /v1/episodes/complete with wrong worker_epoch returns 409 Conflict and
        # does NOT release active slot or mutate hill stats.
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
                    "dispatch_id": first_did,
                }
            ).encode(),
            headers=hdr_x,
        )
        assert code == 409
        assert stale_ep["ok"] is False
        assert app.supervisor.get_hill("h1").active_slots == 2
        assert app.supervisor.get_hill("h1").consecutive_stalls == 0

        # Missing required worker_id, worker_epoch, or dispatch_id returns 400.
        code, _ = _http_request(
            host,
            port,
            "POST",
            "/v1/episodes/complete",
            body=json.dumps({"hill_id": "h1", "improved": True}).encode(),
            headers=hdr_x,
        )
        assert code == 400
        code, _ = _http_request(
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
            headers=hdr_x,
        )
        assert code == 400
        assert app.supervisor.get_hill("h1").active_slots == 2
        assert app.supervisor.get_hill("h1").recent_improvements == 0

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
                    "dispatch_id": first_did,
                }
            ).encode(),
            headers=hdr_bearer,
        )
        assert code == 200
        assert good_ep["active_slots"] == 1
        assert good_ep["consecutive_stalls"] == 0
        assert good_ep["recent_improvements"] == 1

        code, dup_ep = _http_request(
            host,
            port,
            "POST",
            "/v1/episodes/complete",
            body=json.dumps(
                {
                    "hill_id": "h1",
                    "improved": False,
                    "worker_id": "w1",
                    "worker_epoch": epoch1,
                    "dispatch_id": first_did,
                }
            ).encode(),
            headers=hdr_bearer,
        )
        assert code == 409
        assert dup_ep["ok"] is False
        assert app.supervisor.get_hill("h1").active_slots == 1
        assert app.supervisor.get_hill("h1").consecutive_stalls == 0
        assert app.supervisor.get_hill("h1").recent_improvements == 1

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
        monkeypatch.setenv("SWARMLAB_CONTROL_TOKEN", "cli-test-token-123456")

        # Dry-run CLI --once must NOT create or pollute state_path.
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
        assert not state_path.exists()

        # Multi-tick --dry-run releases simulated slots each tick so tick 2 never starves.
        manifest2 = load_manifest(
            _write_json(
                tmp_path / "manifest2.json",
                {
                    "tick_interval_s": 0.01,
                    "poll_interval_s": 0.01,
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
            assert app2.run(max_ticks=3) == 0
            assert app2.ticks == 3
            assert isinstance(app2.dispatcher, DryRunDispatchRunner)
            # 2 slots per tick x 3 ticks = 6 simulated dispatches (zero starvation).
            assert len(app2.dispatcher.records) == 6
            assert app2.supervisor.get_hill("h1").active_slots == 0
            assert app2.supervisor.get_hill("h2").active_slots == 0
            assert app2.supervisor.get_hill("h1").consecutive_stalls == 0
            assert app2.supervisor.get_hill("h1").recent_improvements == 0
            assert not state_path.exists()
        finally:
            app2.close()
    finally:
        worker_srv.shutdown()
        worker_thread.join(timeout=3.0)
        worker_srv.server_close()


def test_real_subprocess_dispatch_triggers_epoch_outcome_and_frees_slot(tmp_path: Path) -> None:
    completed_events: list[tuple[str, bool, str, int | None, str | None]] = []
    registry = WorkerRegistry()
    hill_cfg = HillConfig(
        hill_id="h-sub",
        problem_id="p-sub",
        max_slots=1,
        priority=5,
        problem_path="/tmp/p.yaml",
        repo_path="/tmp/repo",
        ledger_dir="/tmp/ledger",
        model="openai/gpt-5",
        max_budget_usd=2.5,
        extra_args=("--max-turns", "4"),
    )
    # Verify default fleet_runner argv parses cleanly against real fleet_runner.build_parser().
    default_argv = validate_default_fleet_argv(hill_cfg)
    assert default_argv[:6] == [
        sys.executable,
        "-m",
        "swarmlab.cluster.fleet_runner",
        "--worker",
        "http://127.0.0.1:18910",
        "--episodes",
    ]
    parsed_fleet = fleet_runner.build_parser().parse_args(default_argv[3:])
    assert parsed_fleet.model == ["openai/gpt-5"]
    assert parsed_fleet.max_budget_usd == 2.5
    assert parsed_fleet.max_turns == 4
    assert str(parsed_fleet.problem[0]) == "/tmp/p.yaml"
    assert str(parsed_fleet.ledger) == "/tmp/ledger"

    manifest = PortfolioManifest(
        hills=(HillConfig("h-sub", "p-sub", max_slots=1, priority=5),),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=1),),
        tick_interval_s=0.05,
        poll_interval_s=60.0,
    )
    state_path = tmp_path / "sub-state.json"

    app_ref: list[PortfolioDaemonApp] = []

    def on_complete(
        hill_id: str,
        improved: bool,
        worker_id: str,
        worker_epoch: int | None,
        dispatch_id: str | None,
    ) -> None:
        completed_events.append((hill_id, improved, worker_id, worker_epoch, dispatch_id))
        app_ref[0]._on_subprocess_complete(hill_id, improved, worker_id, worker_epoch, dispatch_id)

    runner = SubprocessDispatchRunner(
        {"h-sub": manifest.hills[0]},
        on_complete,
        command_template=(
            sys.executable,
            "-c",
            (
                "import json, sys; assert sys.argv[1] == 'h-sub'; "
                "print(json.dumps({'episodes_finished': 1, 'promoted': 1}))"
            ),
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
        did1 = res1.dispatched_slots[0].dispatch_id
        assert did1 is not None

        # Wait for the real child process to exit and reaper to report outcome.
        assert runner.wait_all(timeout_s=5.0) is True
        assert completed_events == [("h-sub", True, "w1", expected_epoch, did1)]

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

    seen: list[tuple[str, bool, str, int | None, str | None]] = []
    app_ref: list[PortfolioDaemonApp] = []

    def on_complete(
        hill_id: str,
        improved: bool,
        worker_id: str,
        worker_epoch: int | None,
        dispatch_id: str | None,
    ) -> None:
        seen.append((hill_id, improved, worker_id, worker_epoch, dispatch_id))
        app_ref[0]._on_subprocess_complete(hill_id, improved, worker_id, worker_epoch, dispatch_id)

    call_num = 0

    def cmd_builder(_hill: HillConfig, _wid: str, _url: str) -> list[str]:
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            # Wait until gate_file appears, then emit promoted=1 summary and exit 0.
            return [
                sys.executable,
                "-c",
                (
                    "import json, pathlib, time, sys; "
                    f"p = pathlib.Path({str(gate_file)!r}); "
                    "deadline = time.monotonic() + 5.0\n"
                    "while not p.exists() and time.monotonic() < deadline:\n"
                    "    time.sleep(0.02)\n"
                    "print(json.dumps({'promoted': 1}))\n"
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
        did1 = res1.dispatched_slots[0].dispatch_id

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

        # Now let the old epoch-1 subprocess finish; it must NOT release epoch-2's slot
        # or mutate hill stats!
        gate_file.write_text("go", encoding="utf-8")
        deadline = time.monotonic() + 5.0
        while not seen and time.monotonic() < deadline:
            time.sleep(0.02)
        assert seen == [("h1", True, "w1", 1, did1)]
        assert app.supervisor.get_hill("h1").active_slots == 1
        assert app.supervisor.get_hill("h1").recent_improvements == 0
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
    completions: list[tuple[str, bool, str, int | None, str | None]] = []

    runner = SubprocessDispatchRunner(
        {"h-long": manifest.hills[0]},
        lambda h, imp, w, ep, did: completions.append((h, imp, w, ep, did)),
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
    # Cancelled reservations are released cleanly without fabricating stalls/improvements.
    hill = app.supervisor.get_hill("h-long")
    assert hill.active_slots == 0
    assert hill.consecutive_stalls == 0
    assert hill.recent_improvements == 0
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


def test_router_probe_integration_and_nonzero_subprocess_circuit() -> None:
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
            hills=(
                HillConfig(
                    "h-fail", "p-fail", inference_tier="frontier", infra_error_pause_threshold=1
                ),
            ),
            workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=2),),
            router_url=f"http://127.0.0.1:{router_port}/status",
            safety_margin=1,
        )
        app_ref: list[PortfolioDaemonApp] = []
        runner = SubprocessDispatchRunner(
            {"h-fail": manifest.hills[0]},
            lambda h, imp, w, ep, did: app_ref[0]._on_subprocess_complete(h, imp, w, ep, did),
            on_error=lambda h, w, e, d, t: app_ref[0]._on_subprocess_error(h, w, e, d, t),
            command_template=(
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('x'*2000+'\\x1bboom-stderr\\n'); sys.exit(3)",
            ),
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
            assert hill.consecutive_stalls == 0
            assert hill.recent_improvements == 0
            status = cast(list[dict[str, Any]], app.status_snapshot()["hills"])[0]
            assert status["consecutive_infra_errors"] == status["infra_error_count"] == 1
            assert status["circuit_open"] and status["effective_paused"]
            assert status["pause_reason"] == "infra_circuit_open"
            tail = status["recent_stderr_tails"][0]
            assert len(tail) == 1024 and tail.isprintable() and tail.endswith("boom-stderr")
            assert not app.run_tick().dispatched
            for i in range(250):
                runner._completion_errors.append(str(i))
            assert len(runner.completion_errors) == 50
            expected = list(map(str, range(200, 250)))
            assert app.status_snapshot()["recent_completion_errors"] == expected
            assert runner.recent_stderr_tails
            assert "boom-stderr" in runner.recent_stderr_tails[-1][3]
        finally:
            app.close()
    finally:
        router_srv.shutdown()
        router_thread.join(timeout=3.0)
        router_srv.server_close()


# ---------------------------------------------------------------------------
# 5. R2 hardening & contract regression tests
# ---------------------------------------------------------------------------


def test_default_fleet_argv_validation_and_startup_fail_fast(tmp_path: Path) -> None:
    # Valid hill with model + max_budget_usd parses against real fleet_runner.build_parser().
    valid = HillConfig(
        hill_id="h-valid",
        problem_id="p1",
        problem_path="/srv/p1.yaml",
        ledger_dir="/srv/ledger1",
        model="anthropic/claude-opus",
        max_budget_usd=3.5,
        extra_args=("--max-turns", "12"),
    )
    argv = validate_default_fleet_argv(valid)
    parsed = fleet_runner.build_parser().parse_args(argv[3:])
    assert parsed.model == ["anthropic/claude-opus"]
    assert parsed.max_budget_usd == 3.5
    assert parsed.episodes == 1
    assert parsed.concurrency == 1
    assert parsed.max_turns == 12

    # extra_args can supply/override --model and --max-budget-usd cleanly.
    via_extra = HillConfig(
        hill_id="h-extra",
        problem_id="p2",
        problem_path="/srv/p2.yaml",
        ledger_dir="/srv/ledger2",
        extra_args=("--model", "openai/gpt-5", "--max-budget-usd", "7.25"),
    )
    argv_extra = validate_default_fleet_argv(via_extra)
    parsed_extra = fleet_runner.build_parser().parse_args(argv_extra[3:])
    assert parsed_extra.model == ["openai/gpt-5"]
    assert parsed_extra.max_budget_usd == 7.25

    # HillConfig rejects invalid model / max_budget_usd eagerly.
    with pytest.raises(ValueError, match="model"):
        HillConfig("h-bad", "p1", model="   ")
    for bad_budget in (0, -1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_budget_usd"):
            HillConfig("h-bad", "p1", max_budget_usd=bad_budget)  # type: ignore[arg-type]

    # Missing required flags fail fast at startup for non-dry-run default dispatch.
    missing_cases = [
        HillConfig("h-no-prob", "p1", ledger_dir="/l", model="m", max_budget_usd=1.0),
        HillConfig("h-no-ledger", "p1", problem_path="/p", model="m", max_budget_usd=1.0),
        HillConfig("h-no-model", "p1", problem_path="/p", ledger_dir="/l", max_budget_usd=1.0),
        HillConfig("h-no-budget", "p1", problem_path="/p", ledger_dir="/l", model="m"),
        HillConfig(
            "h-bad-flag",
            "p1",
            problem_path="/p",
            ledger_dir="/l",
            model="m",
            max_budget_usd=1.0,
            extra_args=("--unknown-fleet-flag",),
        ),
    ]
    for bad_hill in missing_cases:
        with pytest.raises(ValueError):
            PortfolioDaemonApp(PortfolioManifest(hills=(bad_hill,)), dry_run=False)

    # CLI returns exit code 2 immediately on invalid non-dry-run manifest.
    bad_manifest_path = _write_json(
        tmp_path / "bad-default.json",
        {"hills": [{"hill_id": "h1", "problem_id": "p1"}]},
    )
    assert main(["--manifest", str(bad_manifest_path), "--once"]) == 2


def test_structured_outcome_parsing_and_subprocess_stall_vs_improve() -> None:
    # Direct unit matrix on parse_episode_improved.
    assert parse_episode_improved(0, b'{"promoted": 1, "episodes_finished": 1}\n') is True
    assert parse_episode_improved(0, b'{"promoted": 0, "episodes_finished": 1}\n') is False
    assert parse_episode_improved(0, b'{"improved": true}\n') is True
    assert parse_episode_improved(0, b'{"improved": false}\n') is False
    assert parse_episode_improved(0, b'{"summary": {"promoted": 2}}\n') is True
    assert parse_episode_improved(0, b'{"summary": {"promoted": 0}}\n') is False
    assert parse_episode_improved(0, b'{"promoted": true}\n') is False
    assert parse_episode_improved(0, b"plain text ok\n") is False
    assert parse_episode_improved(0, b"") is False
    assert parse_episode_improved(1, b'{"promoted": 5, "improved": true}\n') is False

    # End-to-end subprocess checks:
    # 1) rc == 0 with promoted == 0 -> improved=False (increments stall counter)
    # 2) rc == 0 with promoted == 1 -> improved=True (resets stall counter)
    # 3) rc != 0 even with promoted == 1 -> infra failure
    registry = WorkerRegistry()
    manifest = PortfolioManifest(
        hills=(HillConfig("h1", "p1", max_slots=1),),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=1),),
    )
    scripts = [
        "import json; print(json.dumps({'episodes_finished': 1, 'promoted': 0}))",
        "import json; print(json.dumps({'episodes_finished': 1, 'promoted': 1}))",
        "import json, sys; print(json.dumps({'promoted': 1})); sys.exit(2)",
    ]
    idx = 0
    app_ref: list[PortfolioDaemonApp] = []

    def cmd_builder(_hill: HillConfig, _wid: str, _url: str) -> list[str]:
        nonlocal idx
        code = scripts[idx]
        idx += 1
        return [sys.executable, "-c", code]

    runner = SubprocessDispatchRunner(
        {"h1": manifest.hills[0]},
        lambda h, imp, w, ep, did: app_ref[0]._on_subprocess_complete(h, imp, w, ep, did),
        on_error=lambda h, w, e, d, t: app_ref[0]._on_subprocess_error(h, w, e, d, t),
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
        # Episode 1: rc=0, promoted=0 -> stall=1.
        app.run_tick()
        assert runner.wait_all(timeout_s=5.0) is True
        h = app.supervisor.get_hill("h1")
        assert h.active_slots == 0 and h.consecutive_stalls == 1 and h.recent_improvements == 0

        # Episode 2: rc=0, promoted=1 -> stall reset to 0, recent_improvements=1.
        app.run_tick()
        assert runner.wait_all(timeout_s=5.0) is True
        h = app.supervisor.get_hill("h1")
        assert h.active_slots == 0 and h.consecutive_stalls == 0 and h.recent_improvements == 1

        # Episode 3: rc=2 overrides the promotion marker without changing progress.
        app.run_tick()
        assert runner.wait_all(timeout_s=5.0) is True
        h = app.supervisor.get_hill("h1")
        assert h.active_slots == h.consecutive_stalls == 0
        assert h.recent_improvements == h.consecutive_infra_errors == 1
    finally:
        app.close()


def test_restart_resets_active_slots_reconciles_manifest_and_worker_mutations(
    tmp_path: Path,
) -> None:
    state_path = tmp_path / "state.json"
    token = "restart-control-secret-1234"
    reg1 = WorkerRegistry()
    manifest1 = PortfolioManifest(
        hills=(
            HillConfig("h-keep", "p1", max_slots=1, priority=2, inference_tier="oss"),
            HillConfig("h-drop", "p2", max_slots=1, priority=1),
        ),
        workers=(
            WorkerBootstrap("w-manifest", "http://127.0.0.1:18910", max_slots=2),
            WorkerBootstrap("w-dereg", "http://127.0.0.1:18911", max_slots=2),
        ),
    )
    rec1 = DryRunDispatchRunner(epoch_resolver=reg1.epoch)
    app1 = PortfolioDaemonApp(
        manifest1,
        state_path=state_path,
        registry=reg1,
        health_poller=_noop_poller(reg1),
        headroom_probe=lambda: PoolHeadroom(6, 6),
        dispatcher=rec1,
        control_token=token,
    )
    try:
        # Tick 1 dispatches active slots on both hills.
        t1 = app1.run_tick()
        assert app1.supervisor.get_hill("h-keep").active_slots == 1
        assert app1.supervisor.get_hill("h-drop").active_slots == 1

        # Complete h-keep with stall=1, then dispatch again so active_slots=1 is saved on disk!
        slot_keep = next(s for s in t1.dispatched_slots if s.hill_id == "h-keep")
        app1.control_complete_episode(
            {
                "hill_id": "h-keep",
                "improved": False,
                "worker_id": slot_keep.worker_id,
                "worker_epoch": slot_keep.worker_epoch,
                "dispatch_id": slot_keep.dispatch_id,
            }
        )
        assert app1.supervisor.get_hill("h-keep").consecutive_stalls == 1
        app1.run_tick()
        assert app1.supervisor.get_hill("h-keep").active_slots == 1

        # Apply HTTP worker mutations: register w-dyn, drain w-manifest, deregister w-dereg.
        app1.control_register_worker(
            {
                "worker_id": "w-dyn",
                "url": "http://127.0.0.1:18920",
                "max_slots": 4,
            }
        )
        app1.control_drain_worker({"worker_id": "w-manifest", "draining": True, "reason": "maint"})
        app1.control_deregister_worker({"worker_id": "w-dereg"})

        # Simulate crash persistence with active_slots=1 still saved in state_path.
        app1._persist_state_if_needed(force=True)
    finally:
        app1.close()

    # Overwrite saved state with active_slots=1 on h-keep to simulate hard crash before close.
    raw_state = json.loads(state_path.read_text(encoding="utf-8"))
    for h_entry in raw_state["hills"]:
        h_entry["active_slots"] = 1 if h_entry["hill_id"] == "h-keep" else 0
    raw_state["slots"] = [["h-keep", "w-manifest", 1, 1]]
    raw_state["reservations"] = [["d-99-99", "h-keep", "w-manifest", 1]]
    state_path.write_text(json.dumps(raw_state), encoding="utf-8")

    # Restart with updated manifest: h-drop removed, h-keep policy updated, h-new added,
    # w-manifest max_slots updated to 6, w-added added.
    manifest2 = PortfolioManifest(
        hills=(
            HillConfig("h-keep", "p1", max_slots=4, priority=9, inference_tier="frontier"),
            HillConfig("h-new", "p3", max_slots=2, priority=5),
        ),
        workers=(
            WorkerBootstrap("w-manifest", "http://127.0.0.1:18910", max_slots=6),
            WorkerBootstrap("w-dereg", "http://127.0.0.1:18911", max_slots=2),
            WorkerBootstrap("w-added", "http://127.0.0.1:18912", max_slots=3),
        ),
    )
    reg2 = WorkerRegistry()
    rec2 = DryRunDispatchRunner(epoch_resolver=reg2.epoch)
    app2 = PortfolioDaemonApp(
        manifest2,
        state_path=state_path,
        registry=reg2,
        health_poller=_noop_poller(reg2),
        headroom_probe=lambda: PoolHeadroom(10, 10),
        dispatcher=rec2,
    )
    try:
        # 1) Removed hill dropped; updated policy applied; active_slots reset to 0; stalls kept!
        assert [h.hill_id for h in app2.supervisor.list_hills()] == ["h-keep", "h-new"]
        hk = app2.supervisor.get_hill("h-keep")
        assert hk.active_slots == 0
        assert hk.consecutive_stalls == 1
        assert hk.max_slots == 4
        assert hk.priority == 9
        assert hk.inference_tier == "frontier"

        # 2) Worker mutations reconciled alongside manifest updates:
        # - w-dereg remains deregistered
        assert reg2.get("w-dereg") is None
        # - w-manifest has updated max_slots=6 from manifest AND stays draining from HTTP mutation
        wm = reg2.get("w-manifest")
        assert wm is not None and wm.max_slots == 6 and wm.draining is True
        # - w-dyn survived restart from HTTP register
        wd = reg2.get("w-dyn")
        assert wd is not None and wd.max_slots == 4
        # - w-added bootstrapped from updated manifest
        wa = reg2.get("w-added")
        assert wa is not None and wa.max_slots == 3

        # 3) Next tick dispatches cleanly onto healthy non-draining workers (active_slots reset).
        res_after = app2.run_tick()
        assert len(res_after.dispatched_slots) == 6
        assert app2.supervisor.get_hill("h-keep").active_slots == 4
        assert app2.supervisor.get_hill("h-new").active_slots == 2
    finally:
        app2.close()


def test_dead_manifest_worker_awaits_first_health_probe_before_tick1() -> None:
    # A manifest worker whose probe fails must NOT receive tick-1 dispatches.
    registry = WorkerRegistry()
    manifest = PortfolioManifest(
        hills=(HillConfig("h1", "p1", max_slots=2),),
        workers=(WorkerBootstrap("w-dead", "http://127.0.0.1:1", max_slots=2),),
        worker_ttl_s=30.0,
    )

    def failing_probe(_w: WorkerRecord) -> dict[str, object]:
        raise ConnectionRefusedError("worker down")

    poller = WorkerHealthPoller(registry, probe=failing_probe, timeout_s=0.5)
    runner = DryRunDispatchRunner(epoch_resolver=registry.epoch)
    app = PortfolioDaemonApp(
        manifest,
        registry=registry,
        health_poller=poller,
        headroom_probe=lambda: PoolHeadroom(4, 4),
        dispatcher=runner,
    )
    try:
        assert app.health_snapshot()["healthy_workers"] == 0
        res = app.run_tick()
        assert res.healthy_workers == 0
        assert res.dispatched == ()
        assert runner.records == ()
    finally:
        app.close()


def test_bounded_once_drains_real_child_and_forced_shutdown_releases_slots(
    tmp_path: Path,
) -> None:
    # Part A: --once drains a short real child so its outcome is recorded and persisted.
    state_a = tmp_path / "drain-ok.json"
    reg_a = WorkerRegistry()
    manifest_a = PortfolioManifest(
        hills=(HillConfig("h-drain", "p1", max_slots=1),),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=1),),
    )
    app_a_ref: list[PortfolioDaemonApp] = []
    runner_a = SubprocessDispatchRunner(
        {"h-drain": manifest_a.hills[0]},
        lambda h, imp, w, ep, did: app_a_ref[0]._on_subprocess_complete(h, imp, w, ep, did),
        command_template=(
            sys.executable,
            "-c",
            "import json, time; time.sleep(0.15); print(json.dumps({'promoted': 1}))",
        ),
        epoch_resolver=reg_a.epoch,
    )
    app_a = PortfolioDaemonApp(
        manifest_a,
        state_path=state_a,
        drain_timeout_s=5.0,
        registry=reg_a,
        health_poller=_noop_poller(reg_a),
        headroom_probe=lambda: PoolHeadroom(2, 2),
        dispatcher=runner_a,
    )
    app_a_ref.append(app_a)
    assert app_a.run(once=True) == 0
    saved_a = json.loads(state_a.read_text(encoding="utf-8"))
    assert saved_a["hills"][0]["active_slots"] == 0
    assert saved_a["hills"][0]["recent_improvements"] == 1
    assert saved_a["hills"][0]["consecutive_stalls"] == 0
    assert saved_a["slots"] == []

    # Part B: Forced shutdown (short drain timeout on slow child) terminates child and
    # releases its cancelled reservation BEFORE saving state, with ZERO fabricated stalls.
    state_b = tmp_path / "drain-timeout.json"
    reg_b = WorkerRegistry()
    manifest_b = PortfolioManifest(
        hills=(HillConfig("h-slow", "p1", max_slots=1),),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=1),),
        tick_interval_s=0.01,
    )
    app_b_ref: list[PortfolioDaemonApp] = []
    runner_b = SubprocessDispatchRunner(
        {"h-slow": manifest_b.hills[0]},
        lambda h, imp, w, ep, did: app_b_ref[0]._on_subprocess_complete(h, imp, w, ep, did),
        command_template=(sys.executable, "-c", "import time; time.sleep(60)"),
        epoch_resolver=reg_b.epoch,
    )
    app_b = PortfolioDaemonApp(
        manifest_b,
        state_path=state_b,
        drain_timeout_s=0.1,
        registry=reg_b,
        health_poller=_noop_poller(reg_b),
        headroom_probe=lambda: PoolHeadroom(2, 2),
        dispatcher=runner_b,
    )
    app_b_ref.append(app_b)
    assert app_b.run(max_ticks=1) == 0
    saved_b = json.loads(state_b.read_text(encoding="utf-8"))
    assert saved_b["hills"][0]["active_slots"] == 0
    assert saved_b["hills"][0]["consecutive_stalls"] == 0
    assert saved_b["hills"][0]["recent_improvements"] == 0
    assert saved_b["slots"] == []
    assert saved_b["reservations"] == []


def test_reaper_thread_start_failure_cleans_up_child_and_preserves_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = WorkerRegistry()
    registry.register(WorkerRecord("w1", "http://127.0.0.1:18910", "cpu", max_slots=2), now=100.0)
    manifest = PortfolioManifest(
        hills=(HillConfig("h1", "p1", max_slots=2),),
        workers=(),
    )
    spawned_procs: list[subprocess.Popen[Any]] = []
    real_popen = subprocess.Popen

    def spy_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        proc: subprocess.Popen[Any] = real_popen(*args, **kwargs)
        spawned_procs.append(proc)
        return proc

    real_start = threading.Thread.start
    start_calls = 0

    def fail_first_reaper_start(self: threading.Thread) -> None:
        nonlocal start_calls
        if self.name.startswith("swarmlab-reaper-"):
            start_calls += 1
            if start_calls == 1:
                raise RuntimeError("simulated thread exhaustion")
        real_start(self)

    monkeypatch.setattr(subprocess, "Popen", spy_popen)
    monkeypatch.setattr(threading.Thread, "start", fail_first_reaper_start)

    completions: list[tuple[str, bool, str, int | None, str | None]] = []
    app_ref: list[PortfolioDaemonApp] = []
    runner = SubprocessDispatchRunner(
        {"h1": manifest.hills[0]},
        lambda h, imp, w, ep, did: (
            completions.append((h, imp, w, ep, did)),
            app_ref[0]._on_subprocess_complete(h, imp, w, ep, did),
        )[-1],
        command_template=(
            sys.executable,
            "-c",
            "import json, time; time.sleep(0.05); print(json.dumps({'promoted': 1}))",
        ),
        epoch_resolver=registry.epoch,
    )
    app = PortfolioDaemonApp(
        manifest,
        registry=registry,
        health_poller=_noop_poller(registry),
        headroom_probe=lambda: PoolHeadroom(2, 2),
        dispatcher=runner,
        clock=lambda: 100.0,
    )
    app_ref.append(app)
    try:
        res = app.run_tick()
        # Slot 1 failed reaper.start(), slot 2 succeeded.
        assert len(res.dispatch_errors) == 1
        assert "simulated thread exhaustion" in res.dispatch_errors[0]
        assert len(res.dispatched_slots) == 1
        assert len(spawned_procs) == 2
        # First child must already be terminated & reaped (no unmanaged survivor!).
        assert spawned_procs[0].poll() is not None

        # Second child completes cleanly with its exact dispatch_id (no positional shift!).
        assert runner.wait_all(timeout_s=5.0) is True
        assert runner.in_flight_count() == 0
        assert len(completions) == 1
        assert completions[0][4] == res.dispatched_slots[0].dispatch_id
        assert app.supervisor.get_hill("h1").active_slots == 0
        assert app.supervisor.get_hill("h1").recent_improvements == 1
    finally:
        app.close()


def _raw_http_status(host: str, port: int, raw_request: bytes) -> tuple[int, dict[str, Any]]:
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            part = sock.recv(4096)
            if not part:
                break
            chunks.append(part)
    data = b"".join(chunks)
    head, _, body = data.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii")
    status_code = int(status_line.split(" ", 2)[1])
    parsed = cast(dict[str, Any], json.loads(body.decode("utf-8"))) if body else {}
    return status_code, parsed


def test_http_framing_duplicate_keys_safe_bind_and_loop_resilience(tmp_path: Path) -> None:
    # 1) Duplicate JSON keys rejected recursively in load_manifest.
    dup_top = tmp_path / "dup_top.json"
    dup_top.write_text('{"hills": [], "hills": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_manifest(dup_top)

    dup_nested = tmp_path / "dup_nested.json"
    dup_nested.write_text(
        '{"hills": [{"hill_id": "h1", "problem_id": "p1", "priority": 1, "priority": 2}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_manifest(dup_nested)

    # 2) Short token (<16 bytes) rejected via service_guard.require_safe_bind.
    manifest = PortfolioManifest(hills=(HillConfig("h1", "p1"),))
    reg = WorkerRegistry()
    token = "valid-control-token-123456"
    app = PortfolioDaemonApp(
        manifest,
        dry_run=True,
        registry=reg,
        health_poller=_noop_poller(reg),
        bind_host="127.0.0.1",
        control_port=0,
        control_token=token,
    )
    with pytest.raises(ValueError, match="at least 16 bytes"):
        PortfolioControlServer(app, host="0.0.0.0", port=0, control_token="short-tok")
    with pytest.raises(ValueError, match="at least 16 bytes"):
        PortfolioControlServer(app, host="127.0.0.1", port=0, control_token="too-short")

    with app:
        assert app.control_server is not None
        host = app.control_server.host
        port = app.control_server.port

        # 3) Missing Content-Length -> 411.
        code, _ = _raw_http_status(
            host,
            port,
            (
                f"POST /v1/hills/pause HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Authorization: Bearer {token}\r\n"
                f"Content-Type: application/json\r\n"
                f"Connection: close\r\n\r\n"
            ).encode(),
        )
        assert code == 411

        # 4) Transfer-Encoding: chunked -> 400.
        code, _ = _raw_http_status(
            host,
            port,
            (
                f"POST /v1/hills/pause HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Authorization: Bearer {token}\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"Connection: close\r\n\r\n"
                f'16\r\n{{"hill_id":"h1"}}\r\n0\r\n\r\n'
            ).encode(),
        )
        assert code == 400

        # 5) Invalid Content-Length ("5_0", "+5") -> 400.
        for bad_cl in ("5_0", "+5", "-1"):
            code, _ = _raw_http_status(
                host,
                port,
                (
                    f"POST /v1/hills/pause HTTP/1.1\r\n"
                    f"Host: {host}:{port}\r\n"
                    f"Authorization: Bearer {token}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {bad_cl}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode(),
            )
            assert code == 400

        # 6) Duplicate JSON keys in HTTP body -> 400.
        code, err = _http_request(
            host,
            port,
            "POST",
            "/v1/hills/pause",
            body=b'{"hill_id": "h1", "paused": true, "paused": false}',
            headers={"Authorization": f"Bearer {token}"},
        )
        assert code == 400
        assert "duplicate JSON key" in err["error"]

    # 7) Dirty flag stays set until save_state() succeeds AND daemon run loop retries transient
    # tick exceptions rather than crashing.
    state_path = tmp_path / "retry-state.json"
    reg2 = WorkerRegistry()
    app2 = PortfolioDaemonApp(
        PortfolioManifest(
            hills=(HillConfig("h1", "p1", max_slots=1),),
            workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=1),),
            tick_interval_s=0.01,
        ),
        state_path=state_path,
        registry=reg2,
        health_poller=_noop_poller(reg2),
        headroom_probe=lambda: PoolHeadroom(2, 2),
        dispatcher=DryRunDispatchRunner(epoch_resolver=reg2.epoch),
    )
    real_save = app2.supervisor.save_state
    save_attempts = 0

    def flaky_save(path: Path | str, *, extra: Mapping[str, object] | None = None) -> Path:
        nonlocal save_attempts
        save_attempts += 1
        if save_attempts == 1:
            raise OSError("transient disk error")
        return real_save(path, extra=extra)

    app2.supervisor.save_state = flaky_save  # type: ignore[method-assign]
    assert app2.run(max_ticks=2) == 0
    assert app2.tick_errors == 1
    assert app2.ticks == 2
    assert save_attempts >= 2
    assert state_path.exists()
    assert not app2.is_state_dirty


def test_http_r3_replay_idempotency_immediate_epoch_invalidation_and_first_probe_gate() -> None:
    token = "r3-control-secret-token-1234"
    registry = WorkerRegistry()
    reachable: dict[str, bool] = {"w1": True, "w-dead": False}

    def selective_probe(worker: WorkerRecord) -> dict[str, object]:
        if not reachable.get(worker.worker_id, False):
            raise OSError("worker unreachable")
        return {"ok": True}

    manifest = PortfolioManifest(
        hills=(HillConfig("h1", "p1", max_slots=2, priority=5, inference_tier="frontier"),),
        workers=(),
    )
    app = PortfolioDaemonApp(
        manifest,
        dry_run=False,
        registry=registry,
        health_poller=WorkerHealthPoller(registry, probe=selective_probe),
        headroom_probe=lambda: PoolHeadroom(4, 4),
        dispatcher=DryRunDispatchRunner(epoch_resolver=registry.epoch),
        bind_host="127.0.0.1",
        control_port=0,
        control_token=token,
    )
    with app:
        assert app.control_server is not None
        host = app.control_server.host
        port = app.control_server.port
        hdr = {"X-Swarmlab-Control-Token": token}

        # 1) Register unreachable worker via HTTP -> must stay unhealthy and receive 0 dispatches.
        code, dead_reg = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/register",
            body=json.dumps(
                {
                    "worker_id": "w-dead",
                    "url": "http://127.0.0.1:18990",
                    "max_slots": 2,
                }
            ).encode(),
            headers=hdr,
        )
        assert code == 200 and dead_reg["ok"] is True
        code, st_dead = _http_request(host, port, "GET", "/v1/status", headers=hdr)
        assert code == 200
        dead_entry = next(w for w in st_dead["workers"] if w["worker_id"] == "w-dead")
        assert dead_entry["healthy"] is False
        tick0 = app.run_tick()
        assert tick0.dispatched == ()
        assert app.supervisor.get_hill("h1").active_slots == 0

        # 2) Register reachable w1 -> tick allocates 2 slots on same (h1, w1, epoch1).
        code, reg1 = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/register",
            body=json.dumps(
                {
                    "worker_id": "w1",
                    "url": "http://127.0.0.1:18991",
                    "max_slots": 2,
                    "metadata": {"daemon_id": "d-1"},
                }
            ).encode(),
            headers=hdr,
        )
        assert code == 200
        epoch1 = int(reg1["epoch"])
        tick1 = app.run_tick()
        assert len(tick1.dispatched_slots) == 2

        code, st1 = _http_request(host, port, "GET", "/v1/status", headers=hdr)
        assert code == 200
        res_list = st1["reservations"]
        assert len(res_list) == 2
        did0 = str(res_list[0]["dispatch_id"])
        did1 = str(res_list[1]["dispatch_id"])
        assert did0 != did1

        # Omitting dispatch_id returns 400 and touches neither slot.
        code, _ = _http_request(
            host,
            port,
            "POST",
            "/v1/episodes/complete",
            body=json.dumps(
                {"hill_id": "h1", "improved": True, "worker_id": "w1", "worker_epoch": epoch1}
            ).encode(),
            headers=hdr,
        )
        assert code == 400
        assert app.supervisor.get_hill("h1").active_slots == 2

        # Completing did0 once succeeds; replaying did0 returns 409 without consuming did1 or
        # double-updating stats!
        payload_did0 = json.dumps(
            {
                "hill_id": "h1",
                "improved": True,
                "worker_id": "w1",
                "worker_epoch": epoch1,
                "dispatch_id": did0,
            }
        ).encode()
        code, ok_resp = _http_request(
            host, port, "POST", "/v1/episodes/complete", body=payload_did0, headers=hdr
        )
        assert code == 200 and ok_resp["active_slots"] == 1
        assert app.supervisor.get_hill("h1").recent_improvements == 1

        code, replay_resp = _http_request(
            host, port, "POST", "/v1/episodes/complete", body=payload_did0, headers=hdr
        )
        assert code == 409 and replay_resp["ok"] is False
        assert app.supervisor.get_hill("h1").active_slots == 1
        assert app.supervisor.get_hill("h1").recent_improvements == 1

        # 3) Replace w1 with a new URL (bumping epoch to epoch2) -> IMMEDIATELY before another
        # tick runs, stale epoch1 completion for did1 MUST return 409 and leave stats intact.
        code, reg2 = _http_request(
            host,
            port,
            "POST",
            "/v1/workers/register",
            body=json.dumps(
                {
                    "worker_id": "w1",
                    "url": "http://127.0.0.1:18992",
                    "max_slots": 2,
                    "metadata": {"daemon_id": "d-2"},
                }
            ).encode(),
            headers=hdr,
        )
        assert code == 200
        epoch2 = int(reg2["epoch"])
        assert epoch2 > epoch1
        assert app.supervisor.get_hill("h1").active_slots == 0

        code, stale_resp = _http_request(
            host,
            port,
            "POST",
            "/v1/episodes/complete",
            body=json.dumps(
                {
                    "hill_id": "h1",
                    "improved": False,
                    "worker_id": "w1",
                    "worker_epoch": epoch1,
                    "dispatch_id": did1,
                }
            ).encode(),
            headers=hdr,
        )
        assert code == 409 and stale_resp["ok"] is False
        assert app.supervisor.get_hill("h1").consecutive_stalls == 0
        assert app.supervisor.get_hill("h1").recent_improvements == 1

        # 4) Even if registry.register() replaces a worker directly (bypassing HTTP) before the
        # next tick, record_episode_outcome checks the live registry epoch and rejects stale epoch2.
        tick2 = app.run_tick()
        assert len(tick2.dispatched_slots) == 2
        epoch2_did = tick2.dispatched_slots[0].dispatch_id
        assert epoch2_did is not None
        registry.register(
            WorkerRecord(
                worker_id="w1",
                url="http://127.0.0.1:18993",
                hardware="cpu",
                max_slots=2,
                metadata={"daemon_id": "d-3"},
            ),
            now=0.0,
        )
        assert (
            app.supervisor.record_episode_outcome(
                "h1",
                improved=False,
                worker_id="w1",
                worker_epoch=epoch2,
                dispatch_id=epoch2_did,
            )
            is False
        )
        assert app.supervisor.get_hill("h1").active_slots == 0
        assert app.supervisor.get_hill("h1").consecutive_stalls == 0
        assert app.supervisor.get_hill("h1").recent_improvements == 1


# ---------------------------------------------------------------------------
# Track identity, track floors, and Witness fairness by track (Blueprint PR #3)
# ---------------------------------------------------------------------------


def test_legacy_manifest_and_saved_state_without_track_fields_load_identically(
    tmp_path: Path,
) -> None:
    # 1) Legacy manifest JSON with no track_id and no track_floors loads cleanly.
    manifest_path = _write_json(tmp_path / "legacy-manifest.json", _sample_manifest_dict())
    manifest = load_manifest(manifest_path)
    assert manifest.track_floors == {}
    hill_a = manifest.hills[0]
    assert hill_a.track_id is None
    assert hill_a.effective_track_id == "hill-a"
    spec_a = hill_a.to_hill_spec()
    assert spec_a.track_id is None
    assert spec_a.effective_track_id == "hill-a"

    # Default Witness admission group falls back to hill_id for legacy manifests.
    adm_dir = str(tmp_path / "adm")
    legacy_hill_with_budget = HillConfig(
        hill_id="hill-a",
        problem_id="prob-a",
        problem_path="/srv/problems/a.yaml",
        ledger_dir="/srv/ledgers/a",
        model="openai/gpt-5",
        max_budget_usd=2.0,
    )
    assert legacy_hill_with_budget.track_id is None
    assert legacy_hill_with_budget.effective_track_id == "hill-a"
    argv_a = validate_default_fleet_argv(legacy_hill_with_budget, witness_admission_dir=adm_dir)
    parsed_a = fleet_runner.build_parser().parse_args(argv_a[3:])
    assert parsed_a.witness_admission_group == "hill-a"

    # 2) Legacy v1 saved state JSON (missing "track_id" on hills) loads cleanly and
    # preserves runtime progress counters.
    legacy_state_path = tmp_path / "legacy-state.json"
    legacy_state: dict[str, object] = {
        "version": 1,
        "hills": [
            {
                "hill_id": "hill-a",
                "problem_id": "prob-a",
                "required_hardware": "cpu",
                "required_tags": ["avx2", "linux"],
                "min_slots": 0,
                "max_slots": 4,
                "priority": 10,
                "paused": False,
                "consecutive_stalls": 2,
                "recent_improvements": 3,
                "stall_pause_threshold": 12,
                "active_slots": 0,
                "inference_tier": "frontier",
                "infra_error_pause_threshold": 5,
                "consecutive_infra_errors": 0,
                "infra_error_count": 0,
                "backpressure_count": 0,
                "backpressure_streak": 0,
                "backpressure_reason": "",
                "recent_stderr_tails": [],
            },
            {
                "hill_id": "hill-b",
                "problem_id": "prob-b",
                "required_hardware": "cpu",
                "required_tags": [],
                "min_slots": 0,
                "max_slots": 2,
                "priority": 5,
                "paused": True,
                "consecutive_stalls": 0,
                "recent_improvements": 1,
                "stall_pause_threshold": 12,
                "active_slots": 0,
                "inference_tier": "oss",
                "infra_error_pause_threshold": 5,
                "consecutive_infra_errors": 0,
                "infra_error_count": 0,
                "backpressure_count": 0,
                "backpressure_streak": 0,
                "backpressure_reason": "",
                "recent_stderr_tails": [],
            },
        ],
        "slots": [],
        "reservations": [],
        "worker_daemon_ids": {},
        "worker_epochs": {},
    }
    _write_json(legacy_state_path, legacy_state)

    reg = WorkerRegistry()
    app = PortfolioDaemonApp(
        manifest,
        state_path=legacy_state_path,
        registry=reg,
        health_poller=_noop_poller(reg),
        headroom_probe=lambda: PoolHeadroom(4, 4),
        dispatcher=DryRunDispatchRunner(epoch_resolver=reg.epoch),
    )
    try:
        restored_a = app.supervisor.get_hill("hill-a")
        restored_b = app.supervisor.get_hill("hill-b")
        assert restored_a.track_id is None
        assert restored_a.effective_track_id == "hill-a"
        assert restored_a.consecutive_stalls == 2
        assert restored_a.recent_improvements == 3
        assert restored_b.paused is True
        assert restored_b.recent_improvements == 1

        # Rollback compatibility: saving state for default-track hills omits "track_id".
        app.supervisor.save_state(legacy_state_path)
        saved_raw = cast(dict[str, Any], json.loads(legacy_state_path.read_text(encoding="utf-8")))
        for hill_entry in cast(list[dict[str, Any]], saved_raw["hills"]):
            assert "track_id" not in hill_entry
    finally:
        app.close()

    # 3) Explicit track_id equal to hill_id also omits track_id on save for rollback safety;
    # distinct explicit track_id persists and reloads cleanly, and manifest stays authoritative.
    tracked_state = tmp_path / "tracked-state.json"
    tracked_manifest = PortfolioManifest(
        hills=(
            HillConfig("hill-a", "prob-a", track_id="track-alpha", max_slots=4, priority=10),
            HillConfig("hill-b", "prob-b", track_id="hill-b", max_slots=2, priority=5),
        ),
        workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=4),),
    )
    reg2 = WorkerRegistry()
    app2 = PortfolioDaemonApp(
        tracked_manifest,
        state_path=tracked_state,
        registry=reg2,
        health_poller=_noop_poller(reg2),
        headroom_probe=lambda: PoolHeadroom(4, 4),
        dispatcher=DryRunDispatchRunner(epoch_resolver=reg2.epoch),
    )
    try:
        app2.supervisor.record_episode_outcome("hill-a", improved=True, release_slot=False)
        app2.supervisor.save_state(tracked_state)
        saved_tracked = cast(dict[str, Any], json.loads(tracked_state.read_text(encoding="utf-8")))
        by_id = {h["hill_id"]: h for h in cast(list[dict[str, Any]], saved_tracked["hills"])}
        assert by_id["hill-a"]["track_id"] == "track-alpha"
        assert "track_id" not in by_id["hill-b"]
    finally:
        app2.close()

    # Reload with manifest updating hill-a back to default track_id=None: preserves stats.
    reg3 = WorkerRegistry()
    app3 = PortfolioDaemonApp(
        PortfolioManifest(
            hills=(
                HillConfig("hill-a", "prob-a", max_slots=4, priority=10),
                HillConfig("hill-b", "prob-b", max_slots=2, priority=5),
            ),
            workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=4),),
        ),
        state_path=tracked_state,
        registry=reg3,
        health_poller=_noop_poller(reg3),
        headroom_probe=lambda: PoolHeadroom(4, 4),
        dispatcher=DryRunDispatchRunner(epoch_resolver=reg3.epoch),
    )
    try:
        reloaded_a = app3.supervisor.get_hill("hill-a")
        assert reloaded_a.track_id is None
        assert reloaded_a.effective_track_id == "hill-a"
        assert reloaded_a.recent_improvements == 1
    finally:
        app3.close()


def test_allocate_portfolio_track_floors_under_scarcity_and_determinism() -> None:
    hill_fast = HillSpec(
        "h-fast",
        "p-fast",
        "cpu",
        max_slots=8,
        priority=10,
        recent_improvements=10,
        track_id="track-a",
    )
    hill_flat = HillSpec(
        "h-flat",
        "p-flat",
        "cpu",
        max_slots=8,
        priority=1,
        recent_improvements=0,
        consecutive_stalls=3,
        track_id="track-b",
    )
    workers = [
        WorkerCapability("w1", "cpu", frozenset(), max_slots=3, active_slots=0),
        WorkerCapability("w2", "cpu", frozenset(), max_slots=2, active_slots=0),
    ]
    headroom = PoolHeadroom(frontier_slots=5, oss_slots=0)

    # Without track_floors, the rapidly improving track starves the flat track.
    legacy_plan = allocate_portfolio([hill_fast, hill_flat], workers, headroom)
    assert legacy_plan.slots_by_hill == {"h-fast": 5, "h-flat": 0}

    # With track_floors, BOTH tracks reach their guaranteed floor of 2 and slack goes to track-a.
    floors = {"track-a": 2, "track-b": 2}
    plan = allocate_portfolio([hill_fast, hill_flat], workers, headroom, track_floors=floors)
    assert plan.slots_by_hill == {"h-fast": 3, "h-flat": 2}
    assert plan.total_allocated == 5
    assert all(slots >= 0 for slots in plan.slots_by_hill.values())
    assert sum(plan.slots_by_hill.values()) <= headroom.total_slots

    # Determinism across input permutations.
    plan_rev = allocate_portfolio(
        [hill_flat, hill_fast],
        list(reversed(workers)),
        headroom,
        track_floors={"track-b": 2, "track-a": 2},
    )
    assert plan_rev == plan

    # Within a multi-hill track, per-hill min_slots is satisfied first, then marginal gain.
    hills_multi = [
        HillSpec("a-min", "p1", "cpu", min_slots=1, max_slots=4, priority=1, track_id="track-a"),
        HillSpec("a-top", "p2", "cpu", min_slots=0, max_slots=4, priority=20, track_id="track-a"),
        HillSpec("b-one", "p3", "cpu", min_slots=0, max_slots=4, priority=1, track_id="track-b"),
    ]
    multi_plan = allocate_portfolio(
        hills_multi,
        [WorkerCapability("w1", "cpu", frozenset(), max_slots=4, active_slots=0)],
        PoolHeadroom(frontier_slots=4, oss_slots=0),
        track_floors={"track-a": 2, "track-b": 2},
    )
    assert multi_plan.slots_by_hill == {"a-min": 1, "a-top": 1, "b-one": 2}

    # Multi-tick active_slots accounting: track-a already has 2 active slots (at its floor),
    # so 2 newly free slots go to track-b to reach its floor of 2.
    hills_tick2 = [
        HillSpec(
            "h-fast",
            "p-fast",
            "cpu",
            max_slots=8,
            priority=10,
            recent_improvements=10,
            active_slots=2,
            track_id="track-a",
        ),
        HillSpec(
            "h-flat",
            "p-flat",
            "cpu",
            max_slots=8,
            priority=1,
            active_slots=0,
            track_id="track-b",
        ),
    ]
    plan_tick2 = allocate_portfolio(
        hills_tick2,
        [WorkerCapability("w1", "cpu", frozenset(), max_slots=4, active_slots=2)],
        PoolHeadroom(frontier_slots=2, oss_slots=0),
        track_floors={"track-a": 2, "track-b": 2},
    )
    assert plan_tick2.slots_by_hill == {"h-fast": 0, "h-flat": 2}


def test_portfolio_daemon_app_enforces_track_floors_and_reports_status(tmp_path: Path) -> None:
    manifest_path = _write_json(
        tmp_path / "tracked-portfolio.json",
        {
            "track_floors": {"track-a": 2, "track-b": 2},
            "hills": [
                {
                    "hill_id": "a1",
                    "track_id": "track-a",
                    "problem_id": "prob-a1",
                    "max_slots": 6,
                    "priority": 10,
                },
                {
                    "hill_id": "a2",
                    "track_id": "track-a",
                    "problem_id": "prob-a2",
                    "max_slots": 6,
                    "priority": 5,
                },
                {
                    "hill_id": "b1",
                    "track_id": "track-b",
                    "problem_id": "prob-b1",
                    "max_slots": 6,
                    "priority": 1,
                },
            ],
            "workers": [
                {"worker_id": "w1", "url": "http://127.0.0.1:18910", "max_slots": 5},
            ],
        },
    )
    manifest = load_manifest(manifest_path)
    assert manifest.track_floors == {"track-a": 2, "track-b": 2}

    reg = WorkerRegistry()
    runner = DryRunDispatchRunner(epoch_resolver=reg.epoch)
    app = PortfolioDaemonApp(
        manifest,
        registry=reg,
        health_poller=_noop_poller(reg),
        headroom_probe=lambda: PoolHeadroom(5, 0),
        dispatcher=runner,
        clock=lambda: 100.0,
    )
    try:
        # Make a1 improve rapidly while b1 stalls.
        for _ in range(6):
            app.supervisor.record_episode_outcome("a1", improved=True, release_slot=False)
        for _ in range(3):
            app.supervisor.record_episode_outcome("b1", improved=False, release_slot=False)

        tick = app.run_tick()
        assert tick.plan.total_allocated == 5
        track_a_slots = tick.plan.slots_by_hill["a1"] + tick.plan.slots_by_hill["a2"]
        track_b_slots = tick.plan.slots_by_hill["b1"]
        assert track_a_slots == 3
        assert track_b_slots == 2

        status = app.status_snapshot()
        assert "\u2014" not in json.dumps(status)
        assert status["track_floors"] == {"track-a": 2, "track-b": 2}
        assert status["tracks"] == [
            {
                "track_id": "track-a",
                "floor_slots": 2,
                "active_slots": 3,
                "hill_ids": ["a1", "a2"],
                "witness_admission_group": "track-a",
            },
            {
                "track_id": "track-b",
                "floor_slots": 2,
                "active_slots": 2,
                "hill_ids": ["b1"],
                "witness_admission_group": "track-b",
            },
        ]
        hills_status = {h["hill_id"]: h for h in cast(list[dict[str, Any]], status["hills"])}
        assert hills_status["a1"]["track_id"] == "track-a"
        assert hills_status["a2"]["track_id"] == "track-a"
        assert hills_status["b1"]["track_id"] == "track-b"
    finally:
        app.close()


def test_witness_fairness_by_track_four_hills_vs_one_hill(tmp_path: Path) -> None:
    adm_dir = tmp_path / "witness-adm"
    hills = [
        HillConfig(
            hill_id=f"a{i}",
            track_id="track-a",
            problem_id=f"p-a{i}",
            problem_path=f"/tmp/a{i}.yaml",
            ledger_dir=f"/tmp/ledger-a{i}",
            model="openai/gpt-5",
            max_budget_usd=2.0,
        )
        for i in range(1, 5)
    ] + [
        HillConfig(
            hill_id="b1",
            track_id="track-b",
            problem_id="p-b1",
            problem_path="/tmp/b1.yaml",
            ledger_dir="/tmp/ledger-b1",
            model="openai/gpt-5",
            max_budget_usd=2.0,
        )
    ]

    # 1) Dispatcher passes --witness-admission-group <track_id> for every hill.
    groups_by_hill: dict[str, str] = {}
    for hill in hills:
        argv = validate_default_fleet_argv(hill, witness_admission_dir=str(adm_dir))
        parsed = fleet_runner.build_parser().parse_args(argv[3:])
        assert parsed.witness_admission_group == hill.effective_track_id
        groups_by_hill[hill.hill_id] = str(parsed.witness_admission_group)

    assert groups_by_hill == {
        "a1": "track-a",
        "a2": "track-a",
        "a3": "track-a",
        "a4": "track-a",
        "b1": "track-b",
    }

    # 2) SubprocessDispatchRunner command_template also renders {track_id}.
    sub_runner = SubprocessDispatchRunner(
        {h.hill_id: h for h in hills},
        lambda _h, _imp, _w, _ep, _did: None,
        command_template=("echo", "{hill_id}", "{track_id}"),
    )
    assert sub_runner._build_argv("a3", "w1", "http://127.0.0.1:18910") == [
        "echo",
        "a3",
        "track-a",
    ]

    # 3) Real WitnessAdmissionGate fairness: 4 hills in track-a share 1 admission group,
    # so track-a gets 1 turn per cycle against track-b instead of 4 turns to 1.
    gate = WitnessAdmissionGate(adm_dir, limit=1, default_timeout_s=10.0, poll_interval_s=0.005)
    host = "witness-host-1"
    order: list[tuple[str, str]] = []
    order_lock = threading.Lock()
    enrolled = threading.Barrier(6)

    def wait_one(hill_id: str, group: str) -> None:
        enrolled.wait(timeout=5.0)
        with gate.acquire(host, group=group, timeout_s=5.0):
            with order_lock:
                order.append((hill_id, group))
            time.sleep(0.015)

    # Hold the single Witness slot initially as track-a so track-a has a fresher grant mtime
    # than track-b, then enroll all 4 track-a hills + track-b simultaneously.
    threads: list[threading.Thread] = []
    with gate.acquire(host, group="track-a", timeout_s=5.0):
        for hill in hills:
            t = threading.Thread(
                target=wait_one,
                args=(hill.hill_id, groups_by_hill[hill.hill_id]),
                daemon=True,
            )
            t.start()
            threads.append(t)
        enrolled.wait(timeout=5.0)
        # Allow all 5 waiters to enroll their ticket files under the held slot.
        host_dir = gate.host_dir(host)
        deadline = time.monotonic() + 3.0
        while len(list(host_dir.glob("wait-*"))) < 5 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(list(host_dir.glob("wait-*"))) == 5

    # Track B must run FIRST after Track A's initial turn even though 4 Track A hills are queued.
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()
    assert len(order) == 5
    assert order[0] == ("b1", "track-b")

    # Second cycle: track-b contends again while multiple track-a hills wait; they alternate 1:1.
    cycle_order: list[str] = []

    def track_b_loop(turns: int) -> None:
        for _ in range(turns):
            with gate.acquire(host, group="track-b", timeout_s=5.0):
                with order_lock:
                    cycle_order.append("track-b")
                time.sleep(0.02)

    def track_a_hill(hill_id: str) -> None:
        with gate.acquire(host, group=groups_by_hill[hill_id], timeout_s=5.0):
            with order_lock:
                cycle_order.append("track-a")
            time.sleep(0.02)

    with gate.acquire(host, group="track-a", timeout_s=5.0):
        tb = threading.Thread(target=track_b_loop, args=(3,), daemon=True)
        ta = [
            threading.Thread(target=track_a_hill, args=(f"a{i}",), daemon=True) for i in range(1, 5)
        ]
        tb.start()
        for t in ta:
            t.start()
        deadline = time.monotonic() + 3.0
        while len(list(host_dir.glob("wait-*"))) < 5 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(list(host_dir.glob("wait-*"))) == 5

    tb.join(timeout=5.0)
    for t in ta:
        t.join(timeout=5.0)
    assert len(cycle_order) == 7
    # First 6 turns alternate strictly 1:1 between track-b and track-a before the 4th track-a runs.
    assert cycle_order[:6] == ["track-b", "track-a", "track-b", "track-a", "track-b", "track-a"]


def test_track_identity_and_track_floors_edge_cases(tmp_path: Path) -> None:
    # 1) Invalid track_id values rejected everywhere (HillSpec, HillConfig, load_manifest, floors).
    for bad_tid in ("", "   ", "../escape", "bad track", "a/b", "a..b", ".leading", 123):
        with pytest.raises(ValueError, match="track_id"):
            HillSpec("h1", "p1", "cpu", track_id=cast(str, bad_tid))
        with pytest.raises(ValueError, match="track_id"):
            HillConfig("h1", "p1", track_id=cast(str, bad_tid))

    bad_manifest_path = _write_json(
        tmp_path / "bad-track-id.json",
        {"hills": [{"hill_id": "h1", "problem_id": "p1", "track_id": "../bad"}]},
    )
    with pytest.raises(ValueError, match="track_id"):
        load_manifest(bad_manifest_path)

    # 2) Negative, boolean, or non-int track_floors rejected (manifest and allocate_portfolio).
    h1 = HillSpec("h1", "p1", "cpu", max_slots=4, track_id="track-a")
    h2 = HillSpec("h2", "p2", "cpu", max_slots=4, track_id="track-b")
    w1 = WorkerCapability("w1", "cpu", frozenset(), max_slots=4, active_slots=0)
    for bad_floor in (-1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            allocate_portfolio(
                [h1, h2],
                [w1],
                PoolHeadroom(4, 0),
                track_floors={"track-a": cast(int, bad_floor)},
            )
        bad_floor_manifest = _write_json(
            tmp_path / "bad-floor.json",
            {
                "hills": [{"hill_id": "h1", "problem_id": "p1", "track_id": "track-a"}],
                "track_floors": {"track-a": bad_floor},
            },
        )
        with pytest.raises(ValueError):
            load_manifest(bad_floor_manifest)

    # 3) Unknown track_id in track_floors rejected.
    with pytest.raises(ValueError, match="unknown track_id"):
        allocate_portfolio(
            [h1],
            [w1],
            PoolHeadroom(4, 0),
            track_floors={"track-missing": 1},
        )
    with pytest.raises(ValueError, match="unknown track_id"):
        PortfolioManifest(
            hills=(HillConfig("h1", "p1", track_id="track-a"),),
            track_floors={"track-missing": 1},
        )

    # 4) Infeasible track_floors: sum(floors) > total_slots fails closed.
    # Headroom-scarce:
    with pytest.raises(ValueError, match="exceeds available total slots"):
        allocate_portfolio(
            [h1, h2],
            [WorkerCapability("w1", "cpu", frozenset(), max_slots=8, active_slots=0)],
            PoolHeadroom(frontier_slots=3, oss_slots=0),
            track_floors={"track-a": 2, "track-b": 2},
        )
    # Worker-scarce:
    with pytest.raises(ValueError, match="exceeds available total slots"):
        allocate_portfolio(
            [h1, h2],
            [WorkerCapability("w1", "cpu", frozenset(), max_slots=3, active_slots=0)],
            PoolHeadroom(frontier_slots=8, oss_slots=0),
            track_floors={"track-a": 2, "track-b": 2},
        )
    # Manifest worker capacity infeasible:
    with pytest.raises(ValueError, match="exceeds total rollout worker slots"):
        PortfolioManifest(
            hills=(
                HillConfig("h1", "p1", track_id="track-a", max_slots=4),
                HillConfig("h2", "p2", track_id="track-b", max_slots=4),
            ),
            workers=(WorkerBootstrap("w1", "http://127.0.0.1:18910", max_slots=3),),
            track_floors={"track-a": 2, "track-b": 2},
        )
    # Manifest total hill max_slots infeasible:
    with pytest.raises(ValueError, match="exceeds total hill max_slots"):
        PortfolioManifest(
            hills=(
                HillConfig("h1", "p1", track_id="track-a", max_slots=1),
                HillConfig("h2", "p2", track_id="track-b", max_slots=1),
            ),
            track_floors={"track-a": 2, "track-b": 2},
        )

    # 5) Paused track releases its unused floor cleanly to slack.
    h_paused = HillSpec("h-paused", "p1", "cpu", max_slots=4, paused=True, track_id="track-a")
    h_active = HillSpec("h-active", "p2", "cpu", max_slots=4, track_id="track-b")
    plan_paused = allocate_portfolio(
        [h_paused, h_active],
        [WorkerCapability("w1", "cpu", frozenset(), max_slots=4, active_slots=0)],
        PoolHeadroom(frontier_slots=4, oss_slots=0),
        track_floors={"track-a": 2, "track-b": 2},
    )
    assert plan_paused.slots_by_hill == {"h-paused": 0, "h-active": 4}
    assert plan_paused.paused_hills == ("h-paused",)

    # 6) Exhausted track (max_slots < floor) releases unused floor cleanly to slack.
    h_capped = HillSpec("h-capped", "p1", "cpu", max_slots=1, track_id="track-a")
    h_open = HillSpec("h-open", "p2", "cpu", max_slots=6, track_id="track-b")
    plan_capped = allocate_portfolio(
        [h_capped, h_open],
        [WorkerCapability("w1", "cpu", frozenset(), max_slots=5, active_slots=0)],
        PoolHeadroom(frontier_slots=5, oss_slots=0),
        track_floors={"track-a": 3, "track-b": 2},
    )
    assert plan_capped.slots_by_hill == {"h-capped": 1, "h-open": 4}

    # 7) Single-track default compatibility (track_id omitted defaults to hill_id).
    solo = HillSpec("solo-hill", "p-solo", "cpu", max_slots=4)
    assert solo.effective_track_id == "solo-hill"
    w_solo = WorkerCapability("w1", "cpu", frozenset(), max_slots=4, active_slots=0)
    plan_solo_legacy = allocate_portfolio([solo], [w_solo], PoolHeadroom(3, 0))
    plan_solo_floor = allocate_portfolio(
        [solo],
        [w_solo],
        PoolHeadroom(3, 0),
        track_floors={"solo-hill": 2},
    )
    assert plan_solo_legacy.slots_by_hill == {"solo-hill": 3}
    assert plan_solo_floor.slots_by_hill == {"solo-hill": 3}
