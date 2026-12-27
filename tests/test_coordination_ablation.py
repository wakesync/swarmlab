"""Scripted FleetRunner with real status, telemetry, ledger and signed receipts."""

import argparse
import fcntl
import importlib
import json
import signal
import subprocess
import sys
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster.fleet_runner import (
    FleetRunner,
    FleetTask,
    NodePool,
    build_parser,
    config_from_args,
)
from swarmlab.contracts import (
    Attempt,
    ProblemSpec,
    VerificationReceipt,
    canonical_sha256,
    compute_attempt_id,
    ed25519,
)
from swarmlab.contracts.fp2 import FP2_INDEX
from swarmlab.contracts.hashing import sha256_text
from swarmlab.harness.live_agent import RemoteWorkerClient
from swarmlab.telemetry import TelemetryStore
from test_two_stage_witness import StubWorker
from witness_signing import WITNESS_KEY, seal, sign_receipt

a: Any = importlib.import_module("scripts.run_coordination_ablation")

type Row = dict[str, Any]
ZERO = "0" * 64
NOW = "2026-01-01T00:00:00Z"
BOARD = "af" * 32


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Row:
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", BOARD)
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "w" * 32)
    path = tmp_path / "problem.json"
    path.write_text(build_fp2_problem(FP2_INDEX).model_dump_json())
    return dict(
        study="trial01",
        problem=str(path),
        baseline=2,
        arms=["PScNM", "PScNMP"],
        seed=11,
        blocks=1,
        models=["m"],
        fleet={
            "worker": ["https://worker.example"],
            "llm-url": ["https://router.example"],
            "price": ["m=1,2"],
            "hostile-cmd": [
                "python3 check.py --mutant zero",
                "python3 check.py --mutant 'bad proof'",
            ],
            "witness-pubkey": [WITNESS_KEY.public_key_hex],
        },
    )


def test_arms(study: Row, tmp_path: Path) -> None:
    study.update(arms=["S", "P", "PSc", "PScN", "PScNM", "PScNMR", "PScNMP"], blocks=2)
    s = a.Study.model_validate(study)
    _, jobs, design = a.plan(s, tmp_path)
    assert a.plan(s, tmp_path)[2] == design
    assert design["total_usd"] == "1120.00" and BOARD not in json.dumps(design)
    assert len({j.run_id for j in jobs}) == 14
    assert [j.arm for j in jobs[:7]] != [j.arm for j in jobs[7:]]
    for j in jobs:
        opts = build_parser().parse_args(j.argv[4:])
        cfg = config_from_args(opts)
        notes = j.arm not in ("P", "PSc")
        assert opts.board_db == j.directory / "board.sqlite" and not opts.board_db.exists()
        assert opts.board_scope == ("shared_notes" if notes else "isolated")
        assert cfg.handoff == ("code+notes" if notes else "code")
        assert cfg.require_note_delivery is notes
        assert cfg.concurrency == (1 if j.arm == "S" else 4)
        assert cfg.scout_episodes == (2 if "Sc" in j.arm else 0)
        assert cfg.niche_archive == ("M" in j.arm)
        assert cfg.stale_patch_policy == {"PScNMR": "rebase", "PScNMP": "port"}.get(j.arm, "reject")
        assert cfg.stale_patch_threshold == (0.05 if cfg.stale_patch_policy != "reject" else 0)
        assert cfg.witness_screen and cfg.witness_futility_stop and cfg.referee_hook_factory
        assert cfg.min_witness_replicates == 3 and cfg.episodes == 12 and cfg.max_budget_usd == 80
        assert (
            opts.max_tokens == 8192
            and opts.harness_profile == "v2"
            and opts.per_run_budget_usd == 12
        )
        assert opts.evidence_floor == "limited" and opts.model == ["m"]
        assert (
            opts.max_turns == 24 and opts.max_tokens_field == "auto" and opts.tool_mode == "native"
        )
        assert (opts.noise_floor_pct, opts.noise_floor_ratio) == (1.0, 0.01)
        assert (opts.witness_concurrency, opts.vcpus, opts.mem_mib, opts.work_mib) == (
            1,
            2,
            8192,
            4096,
        )
        assert opts.witness_screen_margin_ratio == 0 and opts.witness_pubkey == [
            WITNESS_KEY.public_key_hex
        ]
        assert opts.referee_enabled and (
            opts.referee_min_turns,
            opts.referee_min_tool_calls,
            opts.referee_stall_window,
        ) == (12, 8, 6)
        assert not (
            opts.allow_unpinned_witness
            or opts.allow_same_node_witness
            or opts.allow_same_host_witness
        )
    assert design["srps_exportable"] and "hostile-cmd" in design["export_requires"]
    for legacy in ("PR", "PRN", "PRNM"):
        with pytest.raises(ValueError, match="unknown"):
            a.plan(s.model_copy(update=dict(arms=("S", legacy))), tmp_path)
    with pytest.raises(ValueError):
        a.Study.model_validate(dict(study, scouts=0))


def test_asr(study: Row, tmp_path: Path) -> None:
    path = Path(study["problem"])
    p = ProblemSpec.model_validate_json(path.read_bytes()).model_copy(
        update=dict(
            problem_id="asr-turn-taking-pack-v1.example", tags=(a.ASR,), baseline_metric=2.0
        )
    )
    path.write_text(p.model_dump_json())
    s = a.Study.model_validate(study)
    with pytest.raises(ValueError, match="FP2 Witness screening"):
        a.plan(s, tmp_path)
    s = s.model_copy(update=dict(arms=("S", "P")))
    _, jobs, design = a.plan(s, tmp_path)
    with pytest.raises(ValueError, match="reference policies"):
        a.run(s, jobs, design, tmp_path, Decimal(160), allow_non_exportable=True)
    for invalid in (dict(tags=()), dict(problem_id=a.ASR + "-other")):
        path.write_text(p.model_copy(update=invalid).model_dump_json())
        with pytest.raises(ValueError, match="unsupported hill"):
            a.plan(s, tmp_path)
    assert all(j.argv.count("--problem") == 1 and "--witness-screen-cmd" in j.argv for j in jobs)


def signed(
    problem: ProblemSpec, run: str, metric: float | None, delta: str, hostile: tuple[str, ...]
) -> tuple[Attempt, VerificationReceipt]:
    attempt = Attempt.model_validate(
        dict(
            attempt_id=ZERO,
            problem_id=problem.problem_id,
            base_sha=problem.base_sha,
            contributor_id="test",
            model=dict(family="test", model_name="m"),
            hypothesis=run,
            patch_diff=delta,
            created_at=NOW,
        )
    )
    attempt = attempt.model_copy(update=dict(attempt_id=compute_attempt_id(attempt)))
    receipt = VerificationReceipt.model_validate(
        dict(
            receipt_id=ZERO,
            attempt_id=attempt.attempt_id,
            problem_id=problem.problem_id,
            verdict="timeout" if metric is None else "pass",
            metric_value=metric,
            evidence_level=0 if metric is None else (3 if hostile else 2),
            sandbox_kind="openswarm_firecracker",
            security_acceptance=True,
            stdout_sha256=ZERO,
            stderr_sha256=ZERO,
            duration_seconds=1,
            environment_digest=ZERO,
            replayed_from_base_sha=problem.base_sha,
            verified_at=NOW,
        )
    )
    return attempt, sign_receipt(receipt, problem, attempt, hostile=hostile)


def fleet(
    argv: list[str], *, timeout_patch: bool = False, **kwargs: object
) -> subprocess.CompletedProcess[str]:
    opts = build_parser().parse_args(argv[4:])
    p = ProblemSpec.model_validate_json(opts.problem[0].read_bytes())
    rid = opts.run_id
    root: Path = opts.ledger
    for name in ("attempts", "transcripts", "receipts", "problems", "relay"):
        (root / name).mkdir(parents=True)
    attempt, r = signed(
        p,
        rid,
        None if timeout_patch else (1.0 if opts.stale_patch_policy == "port" else 1.5),
        rid if opts.model == ["m", "m"] else "patch",
        config_from_args(opts).tasks[0].gate.hostile_commands,
    )
    aid = attempt.attempt_id
    key = r.receipt_id
    (root / "attempts" / f"{aid}.json").write_text(attempt.model_dump_json())
    (root / "receipts" / f"{key}.json").write_text(r.model_dump_json())
    (root / "problems" / f"{p.problem_id}.json").write_text(p.model_dump_json())
    (root / "relay" / f"{p.problem_id}.json").write_text(json.dumps([[key]]))
    a.create(
        root / "transcripts" / f"{aid}.json",
        dict(
            schema="swarmlab.live-transcript.v2",
            trajectory_id=aid,
            attempt_id=aid,
            receipt_id=key,
            problem_id=p.problem_id,
            replicates=1,
            transcript=dict(
                usage=dict(prompt_tokens=4, completion_tokens=5, cost_usd=1),
                witness_runs=[dict(run_id=r.run_id, receipt_id=key, metric=r.metric_value)],
            ),
        ),
    )
    summary = dict(
        episodes_finished=1,
        stop_reason="episodes complete",
        submitted=1,
        legs=[dict(attempt_id=aid, spent_usd=1)],
        cost_usd=1,
        **dict.fromkeys(a.COUNTERS, 0),
    )
    summary["stale_port_attempted"] = int(opts.stale_patch_policy == "port")
    a.create(
        opts.status_path,
        dict(
            run_id=rid,
            problem_digest=canonical_sha256(p.model_dump(mode="json")),
            budget=dict(spent_usd=1, cap_usd=80),
            episodes_target=1,
            started_at=NOW,
            updated_at="2026-01-01T00:00:05Z",
            summary=summary,
        ),
    )
    rollout = rid + "-1234abcd-000000"
    usage = dict(prompt_tokens=4, completion_tokens=5)
    events: list[tuple[str, Row]] = [
        ("vm.lifecycle", dict(phase="started")),
        ("llm.turn", dict(cost_usd=1, **usage)),
        (
            "oracle.verdict",
            dict(
                attempt_id=aid,
                receipt_id=key,
                verdict=r.verdict.value,
                metric_value=r.metric_value,
                evidence_level=int(r.evidence_level),
                security_acceptance=True,
                replicates=1,
            ),
        ),
        ("vm.lifecycle", dict(phase="deleted")),
    ]
    with TelemetryStore(opts.telemetry_db) as db:
        for i, (kind, data) in enumerate(events):
            db.append(
                rid,
                kind=kind,
                tick=i,
                ts_ms=1767225600000 + i * 1000,
                model_id="m",
                vm_id=rollout + "-vm",
                payload=dict(rollout_id=rollout, problem_id=p.problem_id, **data),
            )
    with (root.parents[1] / "router.jsonl").open("a") as out:
        out.write(
            json.dumps(
                dict(
                    run_id=rid, served_model="m", http=200, equiv_cost_usd=1, paid_nusd=42, **usage
                )
            )
            + "\n"
        )
    return subprocess.CompletedProcess(argv, 0)


@pytest.mark.parametrize("distinct", [False, True])
def test_offline(
    study: Row, tmp_path: Path, capsys: pytest.CaptureFixture[str], distinct: bool
) -> None:
    if distinct:
        study["models"] = ["m", "m"]
    config = tmp_path / "study.json"
    a.create(config, dict(study, episodes=1, replicates=1))
    alias = tmp_path / "linked"
    (tmp_path / "actual").mkdir()
    alias.symlink_to(tmp_path / "actual", target_is_directory=True)
    root = alias / "study"
    cmd = [str(config), "--root", str(root)]
    with patch.object(subprocess, "run", side_effect=fleet) as launch:
        assert a.main(cmd) == 0 and not root.exists()
        plan = json.loads(capsys.readouterr().out)
        assert plan["srps_exportable"]
        assert (
            str(root.resolve())
            in plan["order"][0]["argv"][plan["order"][0]["argv"].index("--ledger") + 1]
        )
        assert len(plan["order"]) == 2 and "--stale-patch-policy" in plan["order"][0]["argv"]
        for extra in ([], ["--total-budget", "159"]):
            with pytest.raises(SystemExit):
                a.main([*cmd, "--live", *extra])
        assert not launch.called
        for _ in range(2):
            assert a.main([*cmd, "--live", "--total-budget", "160"]) == 0
        assert launch.call_count == 2
    cmd.extend(["--router-events", str(root / "router.jsonl")])
    reported = subprocess.run(
        [sys.executable, "-B", "scripts/run_coordination_ablation.py", *cmd, "--report"],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(reported.stdout)
    assert report["paired"]["PScNMP"]["quality"]["variant_minus_control"] == [-0.5]
    assert not report["paired"]["PScNMP"]["quality"]["exploratory_win"]
    for row in report["runs"]:
        assert row["time_to_best_s"] == 2 and row["wall_s"] == 5
        assert row["spend"]["paid_nusd"] == 42
        assert row["stale_port_attempted"] == (row["arm"] == "PScNMP")
    seed = tmp_path / "seed"
    publisher = ed25519.keypair_from_seed(b"a" * 32)
    seed.write_text(publisher.seed.hex())
    seed.chmod(0o600)
    baseline = tmp_path / "base.json"
    commands = (
        config_from_args(build_parser().parse_args(plan["order"][0]["argv"][4:]))
        .tasks[0]
        .gate.hostile_commands
    )
    base = signed(build_fp2_problem(FP2_INDEX), "base", 2.001 if distinct else 2.0, "", commands)[1]
    baseline.write_text(base.model_dump_json())
    hashes = [m.command_sha256 for m in base.hostile_attestations or ()]
    assert plan["hostile_mutants"] == hashes and hashes != list(
        map(sha256_text, study["fleet"]["hostile-cmd"])
    )
    dest = tmp_path / "srps"
    export = [
        *cmd,
        "--export",
        str(dest),
        "--publisher-seed",
        str(seed),
        "--baseline-receipt",
        str(baseline),
        "--code-commit",
        "b" * 40,
    ]
    with pytest.raises(SystemExit):
        a.main([*export, *(f"--hostile-mutant={d}" for d in reversed(hashes))])
    assert not dest.exists() and "in order" in capsys.readouterr().err
    baseline.write_text(
        signed(build_fp2_problem(FP2_INDEX), "base", 2.03, "", commands)[1].model_dump_json()
    )
    with pytest.raises(SystemExit):
        a.main([*export, *(f"--hostile-mutant={d}" for d in hashes)])
    assert not dest.exists() and "invalid signed baseline" in capsys.readouterr().err
    baseline.write_text(base.model_dump_json())
    assert a.main([*export, *(f"--hostile-mutant={d}" for d in hashes)]) == 0
    bundles = list(dest.iterdir()) if distinct else [dest]
    assert len(bundles) == (2 if distinct else 1)
    for bundle in bundles:
        verified = subprocess.run(
            [
                sys.executable,
                "-B",
                "scripts/srps.py",
                "verify",
                str(bundle),
                "--trusted-publisher-key",
                publisher.public_key_hex,
                "--trusted-witness-key",
                WITNESS_KEY.public_key_hex,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(verified.stdout)["verdict"] == "VALID"
        swarm = a.read(bundle / "publication_manifest.json")["swarm"]
        assert Decimal(swarm["spend_usd"]) == 2 and "not cash paid" in swarm["spend_basis"]
        for path in root.glob("*/ledger/receipts/*.json"):
            if not distinct or a.read(path)["patch_sha256"] == bundle.name:
                assert a.read(path) == a.read(bundle / "witness_receipts" / path.name)
    first = root / plan["order"][0]["run_id"]
    path = next((first / "ledger/transcripts").glob("*.json"))
    data = a.read(path)
    data["transcript"]["usage"]["cost_usd"] = 2
    path.write_text(json.dumps(data))
    capsys.readouterr()
    assert a.main([*cmd, "--report"]) == 1
    assert json.loads(capsys.readouterr().out)["runs"][0]["spend"] is None
    next((first / "ledger/receipts").glob("*.json")).unlink()
    assert a.main([*cmd, "--report"]) == 1
    assert "missing receipt" in json.loads(capsys.readouterr().out)["missing_cells"][0]["reason"]
    (first / "finished.json").unlink()
    with patch.object(subprocess, "run") as launch:
        assert a.main([*cmd, "--live", "--total-budget", "160"]) == 1
    assert "interrupted" in capsys.readouterr().err
    assert not launch.called


def test_spend(tmp_path: Path) -> None:
    router = tmp_path / "events.jsonl"
    status = dict(
        run_id="mine", budget=dict(spent_usd=1), summary=dict(cost_usd=1, legs=[dict(spent_usd=1)])
    )
    turn = dict(cost_usd=1, prompt_tokens=1, completion_tokens=2)
    row = dict(**turn, http=200, run_id="mine", equiv_cost_usd=1, paid_nusd=4)
    for price in (0.99, 1.2):
        cached = a.spend([dict(row, equiv_cost_usd=price)], status, [turn], 1)
        assert cached and cached["equiv_usd"] == price and cached["held_usd"] == 0
    assert a.spend([row], status, [turn], 0.5) is None
    held = dict(status, budget=dict(spent_usd=2))
    assert a.spend([row], held, [turn], 2) is None
    assert a.spend([row, dict(UNAVAILABLE, run_id="mine", paid_nusd=1)], held, [turn], 2) is None
    late = a.spend([row, dict(row, prompt_tokens=7)], held, [turn], 2)
    assert late and late["lost_replies"] == 1 and late["held_usd"] == 1 and late["equiv_usd"] == 2
    router.write_text("{}\n" + json.dumps(row) + '\n{"http":')
    assert a.router_rows(router, {"mine"}) == {"mine": [row]}
    router.write_text("bad\n" + json.dumps(row) + "\n")
    assert a.router_rows(router, {"mine"}) == {}
    for events in (
        [],
        [dict(row, run_id="other")],
        [dict(row, paid_nusd=None)],
        [dict(row, completion_tokens=1)],
        [dict(row, equiv_cost_usd=-0.01)],
        [row, row],
        [dict(row, paid_nusd=-1)],
    ):
        router.write_text("\n".join(map(json.dumps, events)))
        assert a.spend(a.router_rows(router, {"mine"}).get("mine", []), status, [turn], 2) is None


def test_paired_controls(study: Row, tmp_path: Path) -> None:
    s = a.Study.model_validate(
        dict(study, arms=["S", "P", "PSc", "PScN", "PScNM", "PScNMR", "PScNMP"], blocks=8)
    )
    _, jobs, design = a.plan(s, tmp_path)
    rows: list[Row] = [
        dict(
            **j.identity,
            quality=1 if j.arm == "PScNMP" else 2,
            time_to_best_s=None,
            wall_s=5,
            spend=dict(equiv_usd=1, paid_nusd=2),
            **dict.fromkeys(a.COUNTERS, 0),
        )
        for j in jobs
    ]
    report = a.paired(s, design, rows, "minimize")
    assert {"concurrency", "notes"} <= set(report["paired"]["P"]["changed"])
    assert report["paired"]["PSc"]["changed"] == ["scouts"]
    assert report["paired"]["PScNM"]["changed"] == ["niches"]
    assert report["paired"]["PScNMP"]["control"] == "PScNM"
    assert report["paired"]["PScNMP"]["quality"]["exploratory_win"]
    assert not report["promote"]
    variant = "PScNMP"
    # Eight complete winning pairs cannot support a claim in a nine-block design.
    control = next(r for r in rows if r["arm"] == "PScNM")
    incomplete = a.paired(
        s.model_copy(update={"blocks": 9}),
        design,
        [*rows, dict(control, seed=s.seed + 8)],
        "minimize",
    )
    quality = incomplete["paired"][variant]["quality"]
    assert quality["pairs"] == 8 and quality["incomplete"] and not quality["exploratory_win"]
    assert not a.paired(s, design, rows, "maximize")["paired"][variant]["quality"][
        "exploratory_win"
    ]
    backwards = s.model_copy(update={"arms": tuple(reversed(s.arms))})
    assert a.paired(backwards, design, rows, "minimize") == report
    for r in rows:
        if r["arm"] == "PScNM" or (r["arm"] == variant and r["seed"] < s.seed + 2):
            r["time_to_best_s"] = 1
    times = a.paired(s, design, rows, "minimize")["paired"][variant]["time_to_best_s"]
    assert (
        times["pairs"] == 2
        and times["never_improved"][variant] == 6
        and "both arms improved" in times["note"]
    )
    # Five positive differences and three ties: nominal p=1/32, not below .05/6.
    ties = [dict(r, quality=2) if r["seed"] < s.seed + 3 else r for r in rows]
    assert not a.paired(s, design, ties, "minimize")["paired"][variant]["quality"][
        "exploratory_win"
    ]
    next(r for r in rows if r["arm"] == variant)["spend"] = None
    assert not a.paired(s, design, rows, "minimize")["paired"][variant]["quality"][
        "exploratory_win"
    ]


# Public router examples: no usage fields on a clean rejection or a pool failure.
REFUSED: Row = {
    "ts": 1798313755.1238027,
    "backend": "pool-anthropic",
    "id": 29012,
    "http": 400,
    "paid_nusd": 0,
    "latency_ms": 869,
    "inflight": 11,
    "limit": 24,
    "reservation_nusd": 0,
    "request_id": "swr-95ef89ce08a94cbc96cb5f6135d43b4d",
    "run_id": "burst-20261226-vliw-opus",
    "attempt_id": "0a05c7adcc894e3fa2b615bd3fb4e583",
    "episode_id": "0a05c7adcc894e3fa2b615bd3fb4e583",
    "routed_target": "pool-claude-opus-5-6",
}
UNAVAILABLE: Row = {
    "ts": 1798313797.2831562,
    "backend": "pool-openai",
    "id": 29079,
    "http": 503,
    "paid_nusd": 0,
    "latency_ms": 142,
    "inflight": 16,
    "limit": 16,
    "reservation_nusd": 0,
    "request_id": "swr-5b486f2bbb734240a3ddef51694681e9",
    "run_id": "burst-20261226-algo-astra",
    "attempt_id": "c314c67f420643fcb82d2cd530858f47",
    "episode_id": "c314c67f420643fcb82d2cd530858f47",
    "routed_target": "pool-gpt-6.3-astra",
}


def test_holds_and_local_rejection() -> None:
    for event in (REFUSED, UNAVAILABLE, dict(REFUSED, http=429), dict(REFUSED, http=529)):
        booked = 2 if event["http"] >= 500 else 0
        status = dict(
            run_id=event["run_id"],
            budget=dict(spent_usd=booked),
            summary=dict(cost_usd=0, legs=[dict(spent_usd=0, stop_reason="llm_error")]),
        )
        costs = a.spend([event], status, [], 2)
        assert costs and costs["equiv_usd"] == costs["paid_nusd"] == 0
        assert costs["held_usd"] == costs["booked_usd"] == booked
        assert a.spend([event, event], status, [], 2) is None
        assert a.spend([dict(event, paid_nusd=None)], status, [], 2) is None
        assert a.spend([dict(event, run_id="foreign")], status, [], 2) is None
        local = a.spend([], status, [], 2)
        if booked:
            assert local is None  # a held reservation needs an explaining router row
        else:
            assert local and local["paid_nusd"] == 0


def scripted(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    opts = build_parser().parse_args(argv[4:])
    root = opts.ledger.parents[1]
    attempts = root / "launched.txt"
    with attempts.open("a") as log:
        log.write(opts.run_id + "\n")
    number = len(attempts.read_text().splitlines())
    fleet(argv)
    status = a.read(opts.status_path)
    summary = status["summary"]
    status["episodes_target"] = opts.episodes
    if number == 1:
        summary["stop_reason"] = "cluster budget exhausted"
        status["budget"]["spent_usd"] = 80
        with (root / "router.jsonl").open("a") as out:
            out.write(json.dumps(dict(UNAVAILABLE, run_id=opts.run_id)) + "\n")
    else:
        summary.update(errors=1, episodes_finished=2)
        summary["legs"].append(dict(attempt_id=None, spent_usd=0, stop_reason="llm_error"))
        with (root / "router.jsonl").open("a") as out:
            out.write(
                json.dumps(dict(REFUSED, run_id=opts.run_id, http=429, request_id=opts.run_id))
                + "\n"
            )
    opts.status_path.write_text(json.dumps(status))
    return subprocess.CompletedProcess(argv, int(number == 2))


def test_partial_cli_retry(study: Row, tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    a.create(config, dict(study, blocks=3, episodes=2, replicates=1))
    root = tmp_path / "test"

    def cli(*args: str, code: int = 0) -> subprocess.CompletedProcess[str]:
        # Use the actual script entry point, replacing only the fleet process.
        start = "import sys,runpy,subprocess; sys.path.insert(0,'tests'); import test_coordination_ablation as t; subprocess.run=t.scripted; runpy.run_path('scripts/run_coordination_ablation.py',run_name='__main__')"
        result = subprocess.run(
            [sys.executable, "-B", "-c", start, str(config), "--root", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == code, result.stderr
        return result

    report = ["--report", "--router-events", str(root / "router.jsonl")]
    live = ["--live", "--total-budget", "480"]
    order = json.loads(cli().stdout)["order"]
    failed = order[1]["run_id"]
    assert failed in cli(*live, code=1).stderr
    assert failed in cli(*live, code=1).stderr
    assert (root / "launched.txt").read_text().splitlines() == [j["run_id"] for j in order]
    partial = json.loads(cli(*report, code=1).stdout)
    assert len(partial["runs"]) == 5 and partial["missing_cells"][0]["run_id"] == failed
    assert partial["failed_attempts"][0]["spend"]["paid_nusd"] == 42
    quality = partial["paired"]["PScNMP"]["quality"]
    assert quality["pairs"] == 2 and not quality["exploratory_win"]
    assert quality["note"] == "insufficient blocks for win claim"
    assert "560" in cli(*live, "--retry-failed", code=2).stderr
    retry = ["--live", "--retry-failed", "--total-budget", "560"]
    with (root / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert "still running" in cli(*retry, code=2).stderr
    cli(*retry)
    cli(*retry)
    launched = (root / "launched.txt").read_text().splitlines()
    assert len(set(launched)) == len(launched) == 7 and launched[-1] == failed + "-r1"
    done = json.loads(cli(*report).stdout)
    assert done["study_spend"]["known_paid_nusd"] == 7 * 42
    costs = done["arm_totals"][order[1]["arm"]]
    assert costs["retries"] == costs["failed_runs"] == 1 and costs["known_paid_nusd"] == 4 * 42
    assert costs["failed_episodes"] == 4
    assert abs(done["paired"]["PScNMP"]["equiv_usd"]["variant_minus_control"][0]) == 1
    capped, retried = done["runs"][:2]
    assert capped["budget_capped"] and capped["episodes_finished"] == 1
    assert capped["spend"]["held_usd"] == 79 and capped["spend"]["equiv_usd"] == 1
    assert (
        retried["failed_episodes"] == 1 and retried["started_at"] > done["runs"][-1]["started_at"]
    )
    assert not done["missing_cells"] and len(done["failed_attempts"]) == 1
    path = root / "router.jsonl"
    with path.open("a") as out:
        out.write(json.dumps(dict(UNAVAILABLE, run_id=launched[-1], paid_nusd=None)) + "\n")
    assert json.loads(cli(*report, code=1).stdout)["runs"][1]["spend"] is None
    root = tmp_path / "pilot"
    pilot = ["--blocks", "2"]
    cli(*pilot, *live, code=1)
    cli(*pilot, *live, "--retry-failed")
    result = json.loads(
        cli(*pilot, "--report", "--router-events", str(root / "router.jsonl")).stdout
    )
    pair = result["paired"]["PScNMP"]
    assert pair["complete"] and pair["quality"]["pairs"] == 2
    assert pair["quality"]["note"] == "insufficient blocks for win claim"
    assert not pair["quality"]["exploratory_win"]


def test_real_fleet_cached_rejection_and_cap(
    study: Row, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only workers, the FP2 mirror preflight and the router upstream are scripted."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "t" * 20)
    log = tmp_path / "router.jsonl"

    class Router(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rid = self.headers["X-SwarmLab-Run-Id"]
            first = not any(m["role"] == "assistant" for m in body["messages"])
            usage = dict(prompt_tokens=9000, completion_tokens=300)
            with log.open("a") as out:
                out.write(
                    json.dumps(
                        dict(
                            run_id=rid,
                            http=200,
                            paid_nusd=1,
                            served_model="m",
                            cache_read=8000,
                            equiv_cost_usd=0.0116,
                            **usage,
                        )
                    )
                    + "\n"
                )
            tool = dict(
                name="bash" if first else "finish",
                arguments=json.dumps({"cmd": "true"} if first else {"summary": "done"}),
            )
            msg = dict(
                role="assistant",
                content=None,
                tool_calls=[dict(id="c1" if first else "c2", type="function", function=tool)],
            )
            raw = json.dumps(
                dict(
                    model="m",
                    choices=[dict(finish_reason="tool_calls", message=msg)],
                    usage=dict(**usage, total_tokens=9300, cost=1e-9),
                )
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), Router) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        study["fleet"].update(
            {
                "worker": ["http://work", "http://wit"],
                "witness-host": ["wit"],
                "price": ["m=4,20"],
                "llm-url": [f"http://127.0.0.1:{server.server_port}/v1/chat/completions"],
            }
        )
        s = a.Study.model_validate(dict(study, parallel=2, budget="0.60"))
        root = tmp_path / "study"
        problem, jobs, design = a.plan(s, root)

        def execute(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            cfg = config_from_args(build_parser().parse_args(argv[4:]))
            diff = "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-a\n+b\n"
            clients = {
                "http://work": StubWorker("work", "d1", problem.base_sha, diff_text=diff),
                "http://wit": StubWorker("wit", "d2", problem.base_sha),
            }
            pool = NodePool(
                list(clients),
                witness_host="wit",
                client_factory=lambda u: cast(RemoteWorkerClient, clients[u]),
            )
            FleetRunner(cfg, pool=pool).run()
            return subprocess.CompletedProcess(argv, 0)

        try:
            with (
                patch.object(FleetTask, "preflight"),
                patch.object(subprocess, "run", side_effect=execute),
            ):
                failed = a.run(s, jobs, design, root, Decimal(2))
        finally:
            server.shutdown()
            worker.join()
    report, evidence = a.evaluate(s, problem, jobs, design, log)
    assert not failed and not report["missing_cells"], (failed, report["missing_cells"])
    assert len(report["runs"]) == 2 and not evidence
    for row in report["runs"]:
        assert row["unsigned_rejections"] and row["budget_capped"]
        assert row["quality"] == 2 and not row["gains"]
        cost = row["spend"]
        assert cost["booked_usd"] > cost["equiv_usd"] > 0 and cost["held_usd"] == 0


def test_interruption_and_resume_pins(study: Row, tmp_path: Path) -> None:
    root = tmp_path / "runs"
    s = a.Study.model_validate(dict(study, episodes=1, replicates=1))
    problem, jobs, design = a.plan(s, root)

    def interrupt(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        signal.raise_signal(signal.SIGINT)
        return fleet(argv)

    with patch.object(subprocess, "run", side_effect=interrupt) as launch:
        errors = a.run(s, jobs, design, root, Decimal(160))
        assert errors[0]["reason"] == "stopped by hand" and launch.call_count == 1
        assert (jobs[0].directory / "status.json").is_file()
        with pytest.raises(ValueError, match="plan changed"):
            a.run(s, jobs, dict(design, base="b" * 40), root, Decimal(240))
        with patch.object(a, "code_digest", return_value=dict(source_sha256=ZERO)):
            with pytest.raises(ValueError, match="source or script changed"):
                a.run(s, jobs, design, root, Decimal(240), retry_failed=True)
            report, _ = a.evaluate(s, problem, jobs, design, root / "router.jsonl")
            assert len(report["missing_cells"]) == 2
        s.problem.write_text(problem.model_copy(update=dict(title="changed")).model_dump_json())
        with pytest.raises(ValueError, match="problem changed"):
            a.run(s, jobs, design, root, Decimal(240), retry_failed=True)
        assert launch.call_count == 1


def test_unsigned_pass_and_terminal_failures(study: Row, tmp_path: Path) -> None:
    s = a.Study.model_validate(dict(study, episodes=1, replicates=1))
    problem, jobs, design = a.plan(s, tmp_path)
    original = signed

    def unsigned(*args: Any) -> tuple[Attempt, VerificationReceipt]:
        attempt, r = original(*args)
        return attempt, seal(
            r.model_copy(update={"signature_hex": None, "signer_pubkey_hex": None})
        )

    with (
        patch.object(subprocess, "run", side_effect=fleet),
        patch(__name__ + ".signed", side_effect=unsigned),
    ):
        a.run(s, jobs, design, tmp_path, Decimal(160))
    report, evidence = a.evaluate(s, problem, jobs, design, tmp_path / "router.jsonl")
    assert not evidence and not report["runs"] and len(report["missing_cells"]) == 2
    assert all("unsigned" in r["reason"] for r in report["missing_cells"])
    job = jobs[0]
    status = a.read(job.directory / "status.json")
    status["summary"]["infra_error"] = True
    assert a.terminal_error(job, status, design)
    status["summary"]["infra_error"] = False
    (job.directory / "events.jsonl").write_text("")
    assert a.terminal_error(job, status, design) == "no recorded model turn"


def test_exportability_gate(study: Row, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    del study["fleet"]["hostile-cmd"]
    study.update(episodes=1, replicates=1)
    config = tmp_path / "study.json"
    a.create(config, study)
    root = tmp_path / "runs"
    cmd = [str(config), "--root", str(root)]
    live = [*cmd, "--live", "--total-budget", "160"]
    opt = "--allow-non-exportable"
    with patch.object(subprocess, "run", side_effect=fleet) as launch:
        assert a.main(cmd) == 0 and not json.loads(capsys.readouterr().out)["srps_exportable"]
        with pytest.raises(SystemExit):
            a.main([*cmd, opt])
        with pytest.raises(SystemExit):
            a.main(live)
        assert not root.exists() and not launch.called
        assert "SRPS export requires hostile-cmd" in capsys.readouterr().err
        assert a.main([*live, opt]) == 0 and launch.call_count == 2
        assert not a.read(root / "plan.json")["srps_exportable"]
        with pytest.raises(SystemExit):
            a.main(live)
        assert a.main([*cmd, "--report", "--router-events", str(root / "router.jsonl")]) == 0
        assert not json.loads(capsys.readouterr().out)["srps_exportable"]
    for stub in (" ", "false", "exit 1", "exit 0"):
        study["fleet"]["hostile-cmd"] = [stub]
        with pytest.raises(ValueError, match="stub"):
            a.plan(a.Study.model_validate(study), root)


def test_known_zero_retry_and_timeout_export(study: Row, tmp_path: Path) -> None:
    # One preflight failure and one complete outage, both before any billable call.
    root = tmp_path / "runs"
    s = a.Study.model_validate(dict(study, models=["m", "m"], episodes=1, replicates=1))
    problem, jobs, design = a.plan(s, root)
    log = tmp_path / "events.jsonl"
    log.touch()

    def fail(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        opts = build_parser().parse_args(argv[4:])
        if opts.run_id == jobs[0].run_id:
            return subprocess.CompletedProcess(argv, 1)
        with TelemetryStore(opts.telemetry_db):
            pass
        a.create(
            opts.status_path,
            dict(
                run_id=opts.run_id,
                problem_digest=design["problem_digest"],
                episodes_target=1,
                budget=dict(cap_usd=80, spent_usd=0),
                summary=dict(episodes_finished=1, errors=1, stop_reason="episodes complete"),
            ),
        )
        return subprocess.CompletedProcess(argv, 0)

    with patch.object(subprocess, "run", side_effect=fail):
        assert len(a.run(s, jobs, design, root, Decimal(160))) == 2
    partial, _ = a.evaluate(s, problem, jobs, design, log)
    assert [r["spend"]["equiv_usd"] for r in partial["failed_attempts"]] == [0, 0]
    free = s.model_copy(update={"models": ("m:free",)})
    assert not a.never_called(jobs[1], free)
    status = jobs[1].directory / "status.json"
    saved = status.read_bytes()
    status.write_text(json.dumps(dict(a.read(status), updated_at=NOW)))
    assert not a.never_called(jobs[1], s)
    status.write_bytes(saved)
    log.write_text("corrupt\n")
    assert a.evaluate(s, problem, jobs, design, log)[0]["study_spend"]["unknown_attempts"] == 2

    def retry(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return fleet(
            argv, timeout_patch=build_parser().parse_args(argv[4:]).stale_patch_policy == "port"
        )

    with patch.object(subprocess, "run", side_effect=retry):
        assert not a.run(s, jobs, design, root, Decimal(320), retry_failed=True)
    report, receipts = a.evaluate(s, problem, jobs, design, root / "router.jsonl")
    assert {r.verdict.value for r in receipts} == {"pass", "timeout"}
    publisher = tmp_path / "seed"
    publisher.write_text((b"a" * 32).hex())
    publisher.chmod(0o600)
    commands = (
        config_from_args(build_parser().parse_args(jobs[0].argv[4:])).tasks[0].gate.hostile_commands
    )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(signed(problem, "base", s.baseline, "", commands)[1].model_dump_json())
    dest = tmp_path / "bundle"
    args = argparse.Namespace(
        root=root,
        publisher_seed=publisher,
        baseline_receipt=baseline,
        code_commit="b" * 40,
        export=dest,
        hostile_mutant=s.hostile_mutants,
    )
    with pytest.raises(ValueError, match="no publishable"):
        a.export(s, problem, report, [r for r in receipts if r.verdict == "timeout"], args)
    a.export(s, problem, report, receipts, args)
    limitations = " ".join(a.read(dest / "publication_manifest.json")["limitations"])
    assert "PASS or FAIL receipt: 1" in limitations and "episode ledger: 2" in limitations
    for r in receipts:
        assert (dest / "witness_receipts" / f"{r.receipt_id}.json").exists() == (
            r.verdict == "pass"
        )
