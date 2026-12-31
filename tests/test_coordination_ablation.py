"""Scripted FleetRunner with real status, telemetry, ledger and signed receipts."""

import argparse
import fcntl
import importlib.util
import json
import math
import re
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from runpy import run_path
from typing import Any, cast
from unittest.mock import patch

import pytest

from swarmlab.adapters import asr_standalone, asr_turn_taking_pack
from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster import live_gate
from swarmlab.cluster.fleet_runner import (
    FleetRunner,
    FleetTask,
    NodePool,
    build_parser,
    config_from_args,
)
from swarmlab.cluster.gateway_lease import GatewayRoute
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
from swarmlab.harness import live_agent as live
from swarmlab.harness.live_agent import RemoteWorkerClient
from swarmlab.telemetry import TelemetryStore
from test_fp2_packs import PATHS, real_output_data
from test_fp2_packs import patch as fp2_patch
from test_gateway_lease import FakeAuthority
from test_ledger_transactions import writer_holds
from test_live_agent_and_rlvr import _git
from test_map_elites_fleet import _make_outcome, _PassGate
from test_two_stage_witness import ScriptedChatClient, StubWorker, _tool_turn
from witness_signing import WITNESS_KEY, seal, sign_receipt, sign_reply

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_coordination_ablation.py"
FP2_HOSTILE_RENDER = cast(
    Callable[[str, str | None], str],
    run_path(str(SCRIPT.with_name("make_fp2_hostile_command.py")))["render"],
)
spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
assert spec and spec.loader
a: Any = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = a
spec.loader.exec_module(a)

type Row = dict[str, Any]
ZERO = "0" * 64
NOW = "2026-01-01T00:00:00Z"
BOARD = "af" * 32


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Row:
    # Real Git provenance without requiring the developer checkout to be clean.
    checkout = tmp_path / "checkout"
    script = checkout / "scripts" / SCRIPT.name
    script.parent.mkdir(parents=True)
    script.write_bytes(SCRIPT.read_bytes())
    (checkout / "src").mkdir()
    (checkout / "src/fixture.py").write_text("x=1\n")
    for args in (
        ("init", "-q"),
        ("add", "src", "scripts"),
        ("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture"),
    ):
        subprocess.run(["git", *args], cwd=checkout, check=True)
    monkeypatch.setattr(a, "__file__", str(script))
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
                FP2_HOSTILE_RENDER(FP2_INDEX, "merkle"),
                FP2_HOSTILE_RENDER(FP2_INDEX, "pow"),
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
        assert j.argv[j.argv.index("--witness-screen-timeout-s") + 1] == "300"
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


@pytest.mark.parametrize("seconds", [1, 1200, 86400])
def test_screen_timeout(study: Row, tmp_path: Path, seconds: int) -> None:
    _, original, _ = a.plan(a.Study.model_validate(study), tmp_path)
    custom = a.Study.model_validate(dict(study, witness_screen_timeout_s=seconds))
    _, jobs, design = a.plan(custom, tmp_path)
    assert design["study"]["witness_screen_timeout_s"] == seconds
    for old, job in zip(original, jobs, strict=True):
        assert old.run_id.split("-")[1] != job.run_id.split("-")[1]  # design digest prefix
        cfg = config_from_args(build_parser().parse_args(job.argv[4:]))
        assert cfg.witness_screen and cfg.witness_screen.timeout_seconds == seconds


@pytest.mark.parametrize("seconds", [0, -1, 86401, True, 300.0, "300", math.nan, math.inf])
def test_invalid_screen_timeout(study: Row, seconds: object) -> None:
    with pytest.raises(ValueError, match="witness_screen_timeout_s"):
        a.Study.model_validate(dict(study, witness_screen_timeout_s=seconds))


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
        None
        if timeout_patch
        else opts.baseline_metric * (0.5 if opts.stale_patch_policy == "port" else 0.75),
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
            budget=dict(spent_usd=1, cap_usd=80, held_calls=0),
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
        db.append(
            rid, kind="run.lifecycle", tick=9, ts_ms=1767225609000, payload=dict(phase="finished")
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
        report["code"]["commit"],
    ]
    assert report["code"]["commit"] == a.read(root / "code.json")["commit"]
    with pytest.raises(SystemExit):
        a.main([*export[:-1], "b" * 40, *(f"--hostile-mutant={d}" for d in hashes)])
    assert not dest.exists() and "--code-commit" in capsys.readouterr().err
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
        assert swarm["code_commit"] == report["code"]["commit"]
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
        run_id="mine",
        budget=dict(spent_usd=1, held_calls=0),
        summary=dict(cost_usd=1, legs=[dict(spent_usd=1)]),
    )
    turn = dict(cost_usd=1, prompt_tokens=1, completion_tokens=2)
    row = dict(**turn, http=200, run_id="mine", equiv_cost_usd=1, paid_nusd=4)
    for price in (0.99, 1.2):
        cached = a.spend([dict(row, equiv_cost_usd=price)], status, [turn], 1)
        assert cached and cached["equiv_usd"] == price and cached["held_usd"] == 0
    assert a.spend([row], status, [turn], 0.5) is None
    for invalid in (None, False, -1, 0.0):
        assert (
            a.spend([row], dict(status, budget=dict(spent_usd=1, held_calls=invalid)), [turn], 2)
            is None
        )
    assert (
        a.spend(
            [row, dict(row, prompt_tokens=7)],
            dict(status, budget=dict(spent_usd=1, held_calls=1)),
            [turn],
            2,
        )
        is None
    )
    assert a.spend([row], status, [dict(turn, cost_source="held")], 2) is None
    held = dict(status, budget=dict(spent_usd=2, held_calls=1))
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
        booked = 2 if event["http"] in (503, 529) else 0
        status = dict(
            run_id=event["run_id"],
            budget=dict(spent_usd=booked, held_calls=int(booked > 0)),
            summary=dict(cost_usd=0, legs=[dict(spent_usd=0, stop_reason="llm_error")]),
        )
        costs = a.spend([event], status, [], 2)
        if event["http"] == 529:
            # A pool can hold this, but the same log on another route can mean 429.
            assert costs is None
        else:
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
        status["budget"].update(spent_usd=80, held_calls=1)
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
        start = f"import sys,runpy,subprocess; sys.path.insert(0,'tests'); import test_coordination_ablation as t; subprocess.run=t.scripted; runpy.run_path({a.__file__!r},run_name='__main__')"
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
    assert partial["study_spend"]["attempts"] == 6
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
    claimed = {p.stem for p in (root / "attempts").glob("*.jsonl")}
    accounted = [r["run_id"] for r in done["runs"] + done["failed_attempts"]]
    assert (
        set(accounted) == claimed
        and len(accounted) == len(claimed) == done["study_spend"]["attempts"]
    )
    assert sum(r["attempts"] for r in done["arm_totals"].values()) == len(claimed)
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
    assert report["study_spend"]["known_equiv_usd"] == 2
    assert report["study_spend"]["unknown_attempts"] == 0
    assert all(item["known_equiv_usd"] == 1 for item in report["arm_totals"].values())
    assert {item["run_id"] for item in report["failed_attempts"]} == {j.run_id for j in jobs}
    assert report["study_spend"]["attempts"] == 2
    changed = jobs[0].directory / "status.json"
    changed.write_text(json.dumps(dict(a.read(changed), updated_at=NOW)))
    audited, _ = a.evaluate(s, problem, jobs, design, tmp_path / "router.jsonl")
    assert audited["study_spend"]["known_equiv_usd"] == 1
    assert (
        audited["study_spend"]["unknown_attempts"] == 1 and audited["study_spend"]["attempts"] == 2
    )
    job = jobs[0]
    status = a.read(job.directory / "status.json")
    status["summary"]["infra_error"] = True
    assert a.terminal_error(job, status, design)
    status["summary"]["infra_error"] = False
    (job.directory / "events.jsonl").write_text("")
    assert a.terminal_error(job, status, design) is None  # The database decides.
    (job.directory / "telemetry.sqlite").unlink()
    assert "no finish" in (a.terminal_error(job, status, design) or "")
    whole = [
        dict(run_id=job.run_id, seq=seq, kind="run.lifecycle", payload=dict(phase=phase))
        for seq, phase in enumerate(("started", "finished"), 1)
    ]
    (job.directory / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in whole))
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
    for stub in (
        " ",
        "false",
        "exit 1",
        "exit 0",
        "python3 old.py",
        "false --swarmlab-hostile-v1",
        "check; exit 42 --swarmlab-hostile-v1",
    ):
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
                budget=dict(cap_usd=80, spent_usd=0, held_calls=0),
                summary=dict(episodes_finished=1, errors=1, stop_reason="episodes complete"),
            ),
        )
        return subprocess.CompletedProcess(argv, 0)

    with patch.object(subprocess, "run", side_effect=fail):
        assert len(a.run(s, jobs, design, root, Decimal(160))) == 2
    partial, _ = a.evaluate(s, problem, jobs, design, log)
    assert [r["spend"]["equiv_usd"] for r in partial["failed_attempts"]] == [0, 0]
    (jobs[0].directory / "journals").mkdir()
    assert not a.never_called(jobs[0], s)
    (jobs[0].directory / "journals").rmdir()
    free = s.model_copy(update={"models": ("m:free",)})
    assert not a.never_called(jobs[1], free)
    status = jobs[1].directory / "status.json"
    saved = status.read_bytes()
    status.write_text(json.dumps(dict(a.read(status), updated_at=NOW)))
    assert not a.never_called(jobs[1], s)
    status.write_bytes(saved)
    finish = jobs[1].directory / "finished.json"
    saved_finish = finish.read_bytes()
    finish.unlink()
    assert not a.never_called(jobs[1], s)
    for reason, booked in (("", 0), ("episodes complete", 1)):
        invalid = json.loads(saved)
        invalid["summary"]["stop_reason"] = reason
        invalid["budget"].update(spent_usd=booked, held_calls=int(booked > 0))
        status.write_text(json.dumps(invalid))
        finish.write_text(
            json.dumps(dict(json.loads(saved_finish), status_digest=canonical_sha256(invalid)))
        )
        assert not a.never_called(jobs[1], s)
    finish.write_bytes(saved_finish)
    status.write_bytes(saved)
    log.write_text('{"unfinished":')
    torn, _ = a.evaluate(s, problem, jobs, design, log)
    assert torn["study_spend"]["unknown_attempts"] == 2 and torn["router_log_unfinished"]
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
        code_commit=report["code"]["commit"],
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


def test_failed_spend_requires_reconciliation(study: Row, tmp_path: Path) -> None:
    s = a.Study.model_validate(dict(study, episodes=1, replicates=1))
    p, jobs, design = a.plan(s, tmp_path)

    def crash(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        fleet(argv)
        return subprocess.CompletedProcess(argv, 1)

    with patch.object(subprocess, "run", side_effect=crash):
        assert len(a.run(s, jobs, design, tmp_path, Decimal(160))) == 2
    log = tmp_path / "router.jsonl"
    good = log.read_text().splitlines()[1] + "\n"
    for tail in (json.dumps(dict(REFUSED, run_id=jobs[0].run_id)) + "\n", '{"run_id":'):
        log.write_text(good + tail)
        report, _ = a.evaluate(s, p, jobs, design, log)
        assert report["failed_attempts"][0]["spend"] is None
        assert (
            report["study_spend"]["known_equiv_usd"] == 1
            and report["study_spend"]["unknown_attempts"] == 1
        )
        assert report["router_log_unfinished"] == (not tail.endswith("\n"))
    (jobs[0].directory / "telemetry.sqlite").unlink()
    log.write_text(good)
    assert a.evaluate(s, p, jobs, design, log)[0]["study_spend"]["unknown_attempts"] == 1
    (jobs[1].directory / "finished.json").unlink()
    interrupted = a.evaluate(s, p, jobs, design, log)[0]["failed_attempts"][1]
    assert interrupted["spend"] is None and interrupted["router_lower_bound"]["equiv_usd"] == 1


def test_source_changes_before_next_claim(study: Row, tmp_path: Path) -> None:
    s = a.Study.model_validate(dict(study, episodes=1, replicates=1))
    root = tmp_path / "study"
    p, jobs, design = a.plan(s, root)
    changed = Path(a.__file__).parents[1] / "src/added.py"

    def change(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        changed.write_text("y=1\\n")
        return fleet(argv)

    with patch.object(subprocess, "run", side_effect=change) as launch:
        with pytest.raises(ValueError, match="source or script changed"):
            a.run(s, jobs, design, root, Decimal(160))
        assert launch.call_count == 1 and not jobs[1].manifest.exists()
    report, _ = a.evaluate(s, p, jobs, design, root / "router.jsonl")
    assert not report["same_code"] and len(report["runs"]) == 1
    assert report["code"] == a.read(root / "code.json") and report["code"]["clean"]
    other = tmp_path / "other"
    _, jobs, design = a.plan(s, other)
    with patch.object(subprocess, "run", side_effect=fleet) as launch:
        with pytest.raises(ValueError, match="clean"):
            a.run(s, jobs, design, other, Decimal(160))
        assert not launch.called
        assert not a.run(s, jobs, design, other, Decimal(160), allow_non_exportable=True)
    assert not a.read(other / "code.json")["clean"]
    assert not a.evaluate(s, p, jobs, design, other / "router.jsonl")[0]["srps_exportable"]


@pytest.mark.parametrize("direction,sign", [("maximize", 1), ("minimize", -1)])
def test_between_arm_floor(study: Row, tmp_path: Path, direction: str, sign: int) -> None:
    s = a.Study.model_validate(dict(study, blocks=8, noise_floor_ratio=0.01))
    _, jobs, design = a.plan(s, tmp_path)
    for improvement in (0.001, 0.02, 0.03):
        rows = [
            dict(
                **j.identity,
                quality=2 + (sign * improvement if j.arm == "PScNMP" else 0),
                time_to_best_s=None,
                wall_s=1,
                spend=dict(equiv_usd=1, paid_nusd=1),
                **dict.fromkeys(a.COUNTERS, 0),
            )
            for j in jobs
        ]
        q = a.paired(s, design, rows, direction)["paired"]["PScNMP"]["quality"]
        assert q["exploratory_win"] == (improvement > 0.02)
        assert q["noise_floor"] == 0.02 and q["direction_only"]["p_value"] == 1 / 256
        assert "significant" not in q["direction_only"] and "mean_delta" not in q["test"]
        assert math.isclose(q["test"]["mean_delta_above_floor"], improvement - 0.02, abs_tol=1e-12)


def test_commit_only_change_refuses_resume(study: Row, tmp_path: Path) -> None:
    s = a.Study.model_validate(dict(study, episodes=1, replicates=1))
    _, jobs, design = a.plan(s, tmp_path)
    with patch.object(subprocess, "run", side_effect=fleet):
        assert not a.run(s, jobs, design, tmp_path, Decimal(160))
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "docs",
            "--allow-empty",
        ],
        cwd=Path(a.__file__).parents[1],
        check=True,
    )
    with pytest.raises(ValueError, match="commit changed"):
        a.run(s, jobs, design, tmp_path, Decimal(160))


@pytest.mark.parametrize(
    "success,failed,ports,logged,known",
    [
        (False, 3, 0, 3, True),  # complete outage
        (False, 3, 0, 2, False),  # one 503 missing
        (True, 1, 0, 1, True),  # a single large reservation alongside a completed turn
        (True, 3, 0, 1, False),  # one row cannot cover three unanswered calls
        (True, 1, 1, 1, False),  # the finished episode also lost a port call
    ],
)
def test_holds_per_call(
    study: Row, tmp_path: Path, success: bool, failed: int, ports: int, logged: int, known: bool
) -> None:
    s = a.Study.model_validate(dict(study, episodes=failed + int(success)))
    _, jobs, _ = a.plan(s, tmp_path)
    job = next(j for j in jobs if j.arm == "PScNMP")
    d = job.directory
    d.mkdir()
    # The count distinguishes one large hold from several smaller holds.
    held = 0.04 * (failed + ports)
    legs = [dict(attempt_id=None, spent_usd=0, stop_reason="llm_error") for _ in range(failed)]
    usage = dict(prompt_tokens=12, completion_tokens=7)
    calls = [dict(run_id=job.run_id, http=503, paid_nusd=0, id=i) for i in range(logged)]
    with TelemetryStore(d / "telemetry.sqlite") as db:
        for i in range(s.episodes):
            rollout = f"{job.run_id}-1234abcd-{i:06d}"
            db.append(
                job.run_id,
                kind="vm.lifecycle",
                tick=i,
                ts_ms=i,
                payload=dict(rollout_id=rollout, phase="started"),
            )
            if i < failed:
                continue
            db.append(
                job.run_id,
                kind="llm.turn",
                tick=i,
                ts_ms=i,
                payload=dict(rollout_id=rollout, cost_usd=1, **usage),
            )
            db.append(
                job.run_id,
                kind="tool.exec",
                tick=i,
                ts_ms=i,
                payload=dict(rollout_id=rollout, tool="finish", ok=True),
            )
            calls.append(
                dict(run_id=job.run_id, http=200, paid_nusd=1, equiv_cost_usd=0.75, **usage)
            )
            legs.append(dict(attempt_id=None, spent_usd=1, stop_reason="no_patch"))
    status = dict(
        run_id=job.run_id,
        budget=dict(spent_usd=int(success) + held, held_calls=failed + ports),
        summary=dict(
            stop_reason="episodes complete",
            episodes_finished=s.episodes,
            stale_port_attempted=ports,
            cost_usd=int(success),
            legs=legs,
        ),
    )
    a.create(d / "status.json", status)
    a.create(
        d / "finished.json",
        dict(run_id=job.run_id, status_digest=canonical_sha256(status), returncode=0),
    )
    cost = a.reconcile(job, s, calls, False)
    if known:
        assert cost and math.isclose(cost["held_usd"], held)
        assert cost["equiv_usd"] == (0.75 if success else 0) and cost["paid_nusd"] == int(success)
    else:
        assert cost is None


def test_fleet_status_counts_held_calls(study: Row, tmp_path: Path) -> None:
    _, jobs, _ = a.plan(a.Study.model_validate(study), tmp_path)
    cfg = config_from_args(build_parser().parse_args(jobs[0].argv[4:]))
    with patch.object(FleetTask, "preflight"):
        runner = FleetRunner(cfg)
    assert cast(Row, runner.status()["budget"])["held_calls"] == 0
    assert runner.budget.reserve(0.558)
    runner.budget.hold(0.558)
    assert cast(Row, runner.status()["budget"])["held_calls"] == 1


@pytest.mark.parametrize(
    "other", ["cap", "local429", "lost", "port", "missing", "zero_count", "answered_hold"]
)
def test_late_503(study: Row, tmp_path: Path, other: str) -> None:
    # The eleventh request failed after a long conversation. Its single
    # reservation exceeds three times the cost of 8192 output tokens.
    study["fleet"]["price"] = ["m=4,20"]
    s = a.Study.model_validate(study)
    _, jobs, _ = a.plan(s, tmp_path)
    job = next(j for j in jobs if j.arm == "PScNMP")
    d = job.directory
    d.mkdir()
    calls: list[Row] = [dict(UNAVAILABLE, run_id=job.run_id)]
    with TelemetryStore(d / "telemetry.sqlite") as db:
        rollout = f"{job.run_id}-1234abcd-000001"
        for i in range(2):
            db.append(
                job.run_id,
                kind="vm.lifecycle",
                tick=i,
                ts_ms=i,
                payload=dict(rollout_id=f"{job.run_id}-1234abcd-{i:06d}", phase="started"),
            )
        for i in range(10):
            usage = dict(prompt_tokens=5500 + 2000 * i, completion_tokens=300)
            source = "held" if other == "answered_hold" and i == 0 else "pricing"
            db.append(
                job.run_id,
                kind="llm.turn",
                tick=2 + i,
                ts_ms=2 + i,
                payload=dict(rollout_id=rollout, **usage, cost_usd=0.1, cost_source=source),
            )
            calls.append(
                dict(run_id=job.run_id, http=200, id=i, paid_nusd=0, equiv_cost_usd=0.05, **usage)
            )
        if other == "port":
            db.append(
                job.run_id,
                kind="tool.exec",
                tick=12,
                ts_ms=12,
                payload=dict(rollout_id=rollout, tool="finish", ok=True),
            )
    lost = other in ("lost", "port")
    budget: Row = dict(
        spent_usd=1.558 + 0.4 * lost, held_calls=1 + int(lost or other == "answered_hold")
    )
    if other == "missing":
        del budget["held_calls"]
    if other == "zero_count":
        budget["held_calls"] = 0
    status = dict(
        run_id=job.run_id,
        budget=budget,
        summary=dict(
            stop_reason="cluster budget exhausted" if other == "cap" else "episodes complete",
            episodes_finished=2,
            stale_port_attempted=int(other == "port"),
            cost_usd=1,
            legs=[dict(attempt_id=None, spent_usd=n) for n in (0, 1)],
        ),
    )
    a.create(d / "status.json", status)
    a.create(
        d / "finished.json",
        dict(run_id=job.run_id, status_digest=canonical_sha256(status), returncode=0),
    )
    cost = a.reconcile(job, s, calls, False)
    if lost or other in ("missing", "zero_count"):
        assert cost is None
    else:
        assert cost and math.isclose(cost["held_usd"], 0.558) and cost["equiv_usd"] == 0.5


@pytest.mark.parametrize("route", ["free-model", ":free", "mixed"])
@pytest.mark.parametrize("tail", ["missing", "torn", "clean", "503", "late"])
def test_zero_value_holds(study: Row, tmp_path: Path, route: str, tail: str) -> None:
    if route == "free-model":
        study["fleet"]["free-model"] = ["m"]
    else:
        study["models"] = ["m:free", "m"] if route == "mixed" else ["m:free"]
    s = a.Study.model_validate(study)
    _, jobs, _ = a.plan(s, tmp_path)
    j = jobs[0]
    d = j.directory
    d.mkdir()
    usage = dict(prompt_tokens=10, completion_tokens=5)
    with TelemetryStore(d / "telemetry.sqlite") as db:
        db.append(
            j.run_id,
            kind="llm.turn",
            tick=1,
            ts_ms=1,
            model_id=j.models[0],
            payload=dict(
                rollout_id=j.run_id + "-1234abcd-000000", cost_usd=0, cost_source="free", **usage
            ),
        )
    status = dict(
        run_id=j.run_id,
        budget=dict(spent_usd=0.0, held_calls=int(tail != "clean")),
        summary=dict(
            stop_reason="episodes complete", cost_usd=0, legs=[dict(attempt_id=None, spent_usd=0)]
        ),
    )
    a.create(d / "status.json", status)
    a.create(d / "finished.json", dict(run_id=j.run_id, status_digest=canonical_sha256(status)))
    event = dict(run_id=j.run_id, id=1, http=200, paid_nusd=0, equiv_cost_usd=0.25, **usage)
    extra = {
        "torn": '{"http":',
        "503": json.dumps(dict(UNAVAILABLE, run_id=j.run_id)),
        "late": json.dumps(dict(event, id=2, prompt_tokens=12)),
    }
    log = tmp_path / "router.jsonl"
    log.write_text(json.dumps(event) + "\n" + extra.get(tail, ""))
    calls = a.router_rows(log, {j.run_id})
    assert calls.unfinished == (tail == "torn")
    cost = a.reconcile(j, s, calls[j.run_id], calls.unfinished)
    if tail in ("missing", "torn") or (tail == "late" and route == "mixed"):
        assert cost is None
    else:
        assert cost and cost["held_usd"] == 0 and cost["lost_replies"] == int(tail == "late")
        assert cost["equiv_usd"] == (0.5 if tail == "late" else 0.25)
        if tail == "late":
            # One zero-value hold cannot explain two lost replies.
            assert a.reconcile(j, s, [*calls[j.run_id], dict(event, id=3)], False) is None


class AsrFleet:
    """Replace only the Fleet process. Git still runs, so mirrors are really verified."""

    def __init__(self, *, failing: bool = False, after: Path | None = None) -> None:
        self.real: Any = subprocess.run
        self.launched: list[str] = []
        self.failing = failing
        self.after = after

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if "swarmlab.cluster.fleet_runner" not in argv:
            return self.real(argv, **kwargs)
        opts = build_parser().parse_args(argv[4:])
        task = config_from_args(opts).tasks[0]
        task.preflight()
        assert task.source.repo_url == task.problem.repo_url
        self.launched.append(opts.run_id)
        fleet(argv)
        if self.after:
            self.after.write_text("changed during the study")
        return subprocess.CompletedProcess(argv, int(self.failing))


@pytest.fixture
def asr(study: Row, tmp_path: Path) -> Row:
    export, mirror = tmp_path / "export", tmp_path / "mirror"
    sha = asr_standalone.export(export)
    _git(tmp_path, "clone", "-q", export.as_uri(), str(mirror))
    _git(mirror, "checkout", "-q", "--detach", sha)
    problem = asr_standalone.build_problem(
        task_id="train_joint_turn_policy_0",
        base_sha=sha,
        repo_url="https://git.example.org/asr.git",
        replay_seeds=(31, 32),
    )
    Path(study["problem"]).write_text(problem.model_dump_json())
    study.update(arms=["S", "P"], baseline=problem.baseline_metric, episodes=1, replicates=1)
    study["fleet"].update(
        {"hostile-cmd": [asr_standalone.hostile_command(problem)], "gate-mirror": [str(mirror)]}
    )
    return study


@pytest.mark.slow
def test_standalone_offline_study(
    asr: Row, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, root, dest = tmp_path / "study.json", tmp_path / "runs", tmp_path / "srps"
    a.create(config, asr)
    cmd = [str(config), "--root", str(root)]
    mirror = Path(asr["fleet"]["gate-mirror"][0])
    # Planning does not need the local mirror.
    mirror.rename(tmp_path / "moved")
    assert a.main(cmd) == 0
    design = json.loads(capsys.readouterr().out)
    (tmp_path / "moved").rename(mirror)
    problem = ProblemSpec.model_validate_json(Path(asr["problem"]).read_bytes())
    # Fleet tells a screen from a primary replay by its text.
    assert design["screen"] == (
        "python3 -I -S -B bench.py --replay-seeds 31 32 --task train_joint_turn_policy_0"
    )
    fake = AsrFleet()
    with patch.object(subprocess, "run", side_effect=fake):
        for _ in range(2):
            assert a.main([*cmd, "--live", "--total-budget", "160"]) == 0
    assert fake.launched == [j["run_id"] for j in design["order"]]
    cmd.extend(["--router-events", str(root / "router.jsonl")])
    assert a.main([*cmd, "--report"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["direction"] == "minimize" and not report["missing_cells"]
    for row in report["runs"]:
        assert row["quality"] == 0.75 * asr["baseline"] and len(row["gains"]) == 1
    assert report["paired"]["P"]["quality"]["noise_floor"] == 0.01 * asr["baseline"]
    seed, base = tmp_path / "seed", tmp_path / "base.json"
    publisher = ed25519.keypair_from_seed(b"a" * 32)
    seed.write_text(publisher.seed.hex())
    seed.chmod(0o600)
    hostile = _hostile(design)
    base.write_text(signed(problem, "base", asr["baseline"], "", hostile)[1].model_dump_json())
    args = ["--publisher-seed", seed, "--baseline-receipt", base]
    args += ["--code-commit", report["code"]["commit"]]
    args += ["--hostile-mutant", *design["hostile_mutants"]]
    assert a.main([*cmd, "--export", str(dest), *map(str, args)]) == 0
    keys = ["--trusted-publisher-key", publisher.public_key_hex]
    keys += ["--trusted-witness-key", WITNESS_KEY.public_key_hex]
    verified = subprocess.run(
        [sys.executable, "-B", "scripts/srps.py", "verify", str(dest), *keys],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(verified.stdout)["verdict"] == "VALID"


def _hostile(design: Row) -> tuple[str, ...]:
    opts = build_parser().parse_args(design["order"][0]["argv"][4:])
    return config_from_args(opts).tasks[0].gate.hostile_commands


@pytest.mark.slow
@pytest.mark.parametrize(
    "case,message",
    [
        ("other-hostile", "exact generated hostile-cmd"),
        ("extra-hostile", "exact generated hostile-cmd"),
        ("repo-path", "refuses repo-path"),
        ("no-mirror", "exactly one gate-mirror"),
        ("two-mirrors", "exactly one gate-mirror"),
        ("absent-mirror", "gate-mirror refused"),
        ("other-commit", "HEAD differs"),
        ("dirty", "checkout differs"),
        ("staged", "index differs"),
        ("no-refs", "refs or history"),
        ("in-repo", "reference policies"),
    ],
)
def test_standalone_live_refusals(asr: Row, tmp_path: Path, case: str, message: str) -> None:
    options = asr["fleet"]
    mirror = Path(options["gate-mirror"][0])
    path = Path(asr["problem"])
    if case == "other-hostile":
        options["hostile-cmd"] = [options["hostile-cmd"][0].replace("31 32", "32 31")]
    elif case == "extra-hostile":
        options["hostile-cmd"] *= 2
    elif case == "repo-path":
        options["repo-path"] = [str(mirror)]
    elif case == "no-mirror":
        del options["gate-mirror"]
    elif case == "two-mirrors":
        options["gate-mirror"] *= 2
    elif case == "absent-mirror":
        options["gate-mirror"] = [str(tmp_path / "absent")]
    elif case == "other-commit":
        _git(mirror, "commit", "-q", "--allow-empty", "-m", "child")
    elif case == "dirty":
        (mirror / "bench.py").write_text("changed")
    elif case == "staged":
        blob = _git(mirror, "rev-parse", "HEAD:README.md").strip()
        _git(mirror, "update-index", "--cacheinfo", f"100644,{blob},bench.py")
    elif case == "no-refs":
        for ref in _git(mirror, "for-each-ref", "--format=%(refname)").split():
            _git(mirror, "update-ref", "--no-deref", "-d", ref)
    else:
        problem = asr_turn_taking_pack.build_asr_turn_taking_problem(
            base_sha=_git(mirror, "rev-parse", "HEAD").strip(), replay_seeds=(31, 32)
        )
        path.write_text(problem.model_dump_json())
    root = tmp_path / "runs"
    s = a.Study.model_validate(asr)
    fake = AsrFleet()
    with (
        patch.object(subprocess, "run", side_effect=fake),
        pytest.raises(ValueError, match=message),
    ):
        _, jobs, design = a.plan(s, root)
        a.run(s, jobs, design, root, Decimal(160), allow_non_exportable=True)
    assert not fake.launched and not root.exists()


@pytest.mark.parametrize(
    "change",
    [
        dict(allowed_paths=("target.py", "bench.py")),
        dict(frozen_paths=()),
        dict(description="changed"),
        dict(title="changed"),
        dict(tags=(asr_standalone.PREFIX,)),
        dict(baseline_metric=None),
        dict(problem_id=asr_standalone.PREFIX + ".train_unknown_0"),
        dict(repo_url=asr_turn_taking_pack.DEFAULT_REPO_URL),
        dict(repo_url="https://github.com:443/wakesync/SwarmLab.git/"),
        dict(repo_url="https://github.com/wakesync/swarmlab/.git"),
        dict(repo_url="https://github.com/wakesync/%73warmlab%2Egit"),
        dict(repo_url="https://github.com/wakesync%2F%2573warmlab"),
        dict(repo_url="https://github.com//wakesync//swarmlab.git//"),
        dict(repo_url="https://github.com/wakesync/other/%2E%2E/./swarmlab"),
        "command",
        "timeout",
    ],
    ids=str,
)
def test_standalone_changed_problem(asr: Row, tmp_path: Path, change: Row | str) -> None:
    path = Path(asr["problem"])
    problem = ProblemSpec.model_validate_json(path.read_bytes())
    a.plan(a.Study.model_validate(asr), tmp_path)
    if isinstance(change, str):
        verifier = problem.verifier
        update: Row = dict(timeout_seconds=verifier.timeout_seconds + 1)
        if change == "command":
            update = dict(command=("python3", "-B", *verifier.command[4:]))
        change = dict(verifier=verifier.model_copy(update=update))
    path.write_text(problem.model_copy(update=change).model_dump_json())
    with pytest.raises(ValueError, match="standalone ASR"):
        a.plan(a.Study.model_validate(asr), tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(
    "url,accepted",
    [
        ("https://git.example.org/team/asr+study.git", True),
        ("https://git.example.org/org/ASR%20Study/_git/train", True),
        ("https://[2001:db8::1]:8443/~team/asr.git", True),
        ("/srv/asr.git", False),
        ("http://git.example.org/asr.git", False),
        ("HTTPS://git.example.org/asr.git", False),
        ("https:///asr.git", False),
        ("https://user:pass@git.example.org/asr.git", False),
        ("https://@git.example.org/asr.git", False),
        ("https://git.example.org/asr.git?ref=other", False),
        ("https://git.example.org/asr.git?", False),
        ("https://git.example.org/asr.git#other", False),
        ("https://git.example.org/asr study.git", False),
        ("https://git.example.org/asr.git\n", False),
        ("https://git.example.org/asr%0A.git", False),
        ("https://git.example.org\\asr.git", False),
    ],
)
def test_standalone_live_urls(asr: Row, tmp_path: Path, url: str, accepted: bool) -> None:
    path = Path(asr["problem"])
    problem = ProblemSpec.model_validate_json(path.read_bytes())
    path.write_text(problem.model_copy(update=dict(repo_url=url)).model_dump_json())
    s, root, fake = a.Study.model_validate(asr), tmp_path / "runs", AsrFleet()
    _, jobs, design = a.plan(s, root)
    with patch.object(subprocess, "run", side_effect=fake):
        if accepted:
            assert not a.run(s, jobs, design, root, Decimal(160)) and len(fake.launched) == 2
        else:
            with pytest.raises(ValueError, match="HTTPS repo_url"):
                a.run(s, jobs, design, root, Decimal(160))
            assert not fake.launched and not root.exists()


@pytest.mark.slow
def test_standalone_mirror_checked_before_every_launch(asr: Row, tmp_path: Path) -> None:
    s = a.Study.model_validate(asr)
    root = tmp_path / "runs"
    _, jobs, design = a.plan(s, root)
    extra = Path(asr["fleet"]["gate-mirror"][0]) / "extra.txt"
    fake = AsrFleet(failing=True, after=extra)

    def live(**options: bool) -> list[Row]:
        with patch.object(subprocess, "run", side_effect=fake):
            return a.run(s, jobs, design, root, Decimal(320), **options)

    for options in ({}, {}, dict(retry_failed=True)):
        with pytest.raises(ValueError, match="gate-mirror refused"):
            live(**options)
        assert len(fake.launched) == 1 and not jobs[1].manifest.exists()
    extra.unlink()
    fake.failing, fake.after = False, None
    assert not live(retry_failed=True) and len(fake.launched) == 3


def test_standalone_without_hostile_needs_opt_out(asr: Row, tmp_path: Path) -> None:
    del asr["fleet"]["hostile-cmd"]
    s = a.Study.model_validate(asr)
    root = tmp_path / "runs"
    _, jobs, design = a.plan(s, root)
    with patch.object(subprocess, "run", side_effect=AsrFleet()):
        with pytest.raises(ValueError, match="requires hostile-cmd"):
            a.run(s, jobs, design, root, Decimal(160))
        assert not a.run(s, jobs, design, root, Decimal(160), allow_non_exportable=True)
    with pytest.raises(ValueError, match="FP2 Witness screening"):
        a.plan(s.model_copy(update=dict(arms=("PScNM", "PScNMR"))), root)


def settle(
    study: Row, root: Path, rows: list[Row], held: int, *, free: bool = False, tail: str = ""
) -> Row | None:
    """Reconcile one recorded turn and the given number of holds with a router log."""
    if free:
        study["fleet"]["free-model"] = ["m"]
    s = a.Study.model_validate(study)
    job = a.plan(s, root)[1][0]
    job.directory.mkdir(parents=True)
    cost = 0 if free else 1
    with TelemetryStore(job.directory / "telemetry.sqlite") as db:
        db.append(
            job.run_id,
            kind="llm.turn",
            tick=1,
            ts_ms=1,
            payload=dict(rollout_id="r", cost_usd=cost, prompt_tokens=10, completion_tokens=5),
        )
    status = dict(
        run_id=job.run_id,
        budget=dict(spent_usd=cost + (0 if free else 0.5 * held), held_calls=held),
        summary=dict(
            stop_reason="episodes complete",
            cost_usd=cost,
            legs=[dict(attempt_id=None, spent_usd=cost)],
        ),
    )
    a.create(job.directory / "status.json", status)
    a.create(
        job.directory / "finished.json",
        dict(run_id=job.run_id, status_digest=canonical_sha256(status)),
    )
    log = root / "router.jsonl"
    log.write_text("".join(json.dumps(dict(run_id=job.run_id) | r) + "\n" for r in rows) + tail)
    router = a.router_rows(log, {job.run_id})
    assert router.unfinished == bool(tail)
    return a.accounting(a.Attempt(job, NOW, None), s, router)["spend"]


def tries(request: str, first: int, *codes: int, prompt: int = 10, tier: bool = True) -> list[Row]:
    """Router rows of one client request, one per backend it tried."""
    answer = dict(
        paid_nusd=7, equiv_cost_usd=0.75, prompt_tokens=prompt, completion_tokens=5, http=200
    )
    return [
        dict(id=first + i, request_id=request)
        | (dict(routed_target=f"backend-{i}") if tier else {})
        | (answer if code == 200 else dict(http=code, paid_nusd=0))
        for i, code in enumerate(codes)
    ]


TORN = '{"id":99,"http":'


@pytest.mark.parametrize("tier", [False, True], ids=["direct", "tier"])
@pytest.mark.parametrize(
    "codes,direct_hold,tier_hold",
    [
        ((429,), 0, 0),
        ((503,), 1, 1),
        ((529,), 0, 0),
        ((429, 429), 0, 0),
        ((429, 529), 0, 0),
        ((529, 429), 0, 0),
        ((529, 529), 0, 0),
        ((429, 503), 1, 1),
        ((529, 499), 1, 1),
        # A direct router would not retry 503. Without tier evidence,
        # these rows must still be judged by the last status alone.
        ((503, 429), 0, 1),
        ((503, 529), 0, 1),
        ((503, 400), 0, 0),
        ((503, 408), 1, 1),
    ],
)
def test_failed_route_holds(
    study: Row, tmp_path: Path, tier: bool, codes: tuple[int, ...], direct_hold: int, tier_hold: int
) -> None:
    held = tier_hold if tier else direct_hold
    rows = [*tries("ok", 1, 200, tier=tier), *tries("failed", 2, *codes, tier=tier)]
    cost = settle(study, tmp_path / "own", rows, held)
    assert cost and cost["may_hold"] is bool(held) and cost["held_usd"] == 0.5 * held
    assert settle(study, tmp_path / "extra", rows, held + 1) is None


def test_incomplete_tier_evidence(study: Row, tmp_path: Path) -> None:
    for i, target in enumerate((None, "", True)):
        rows = [*tries("ok", 1, 200), *tries("failed", 2, 503, 429)]
        rows[1]["routed_target"] = target
        assert settle(study, tmp_path / str(i), rows, 1, free=True) is None


@pytest.mark.parametrize("free", [False, True])
@pytest.mark.parametrize(
    "requests,held,tail,expected",
    [
        # expected: calls, rejected, lost replies; None is unknown spend
        ([(429, 200)], 0, "", (1, 0, 0)),
        ([(502, 200)], 0, "", (1, 0, 0)),
        ([(503, 200)], 0, "", (1, 0, 0)),
        ([(503, 429, 200)], 0, "", (1, 0, 0)),
        ([(503, 200)], 1, "", None),  # another call was lost without a row
        ([(200,), (503, 200)], 1, "", (2, 0, 1)),  # the answer after a failover was lost
        ([(200,), (503, 200)], 2, "", None),
        ([(200,), (503, 502)], 1, "", (2, 1, 0)),
        ([(200,), (503, 429)], 1, "", (2, 1, 0)),
        ([(200,), (503, 502)], 2, "", None),
        ([(200,), (429, 429)], 0, "", (2, 1, 0)),
        ([(200,), (429, 429)], 1, "", None),
        # A cut-off row may be the charged answer to the request that looks failed.
        ([(200,), (503,)], 1, TORN, None),
        ([(200,), (503, 502)], 1, TORN, None),
        ([(503, 200)], 0, TORN, (1, 0, 0)),
        ([(200,), (503, 200)], 1, TORN, (2, 0, 1)),
    ],
)
def test_router_failover(
    study: Row,
    tmp_path: Path,
    free: bool,
    requests: list[tuple[int, ...]],
    held: int,
    tail: str,
    expected: tuple[int, int, int] | None,
) -> None:
    rows = [
        row
        for i, codes in enumerate(requests)
        for row in tries(f"q{i}", 10 * i, *codes, prompt=10 + i)
    ]
    cost = settle(study, tmp_path, rows, held, free=free, tail=tail)
    if expected is None:
        assert cost is None
        return
    assert cost and (cost["calls"], cost["rejected"], cost["lost_replies"]) == expected
    answers = sum(200 in codes for codes in requests)
    assert cost["equiv_usd"] == 0.75 * answers and cost["paid_nusd"] == 7 * answers
    assert cost["held_usd"] == (0 if free else 0.5 * held)
    assert cost["may_hold"] == any(c in ((503, 502), (503, 429)) for c in requests)


@pytest.mark.parametrize("route", ["free-model", ":free", "mixed"])
def test_zero_turn_outage(study: Row, tmp_path: Path, route: str) -> None:
    if route == "free-model":
        study["fleet"]["free-model"] = ["m"]
    else:
        study["models"] = ["m:free", "m"] if route == "mixed" else ["m:free"]
    s = a.Study.model_validate(study)
    job = a.plan(s, tmp_path)[1][0]
    d = job.directory
    d.mkdir()
    with TelemetryStore(d / "telemetry.sqlite"):
        pass

    def finish(**budget: object) -> None:
        status = dict(
            run_id=job.run_id,
            budget=dict(spent_usd=0, **budget),
            summary=dict(stop_reason="episodes complete", cost_usd=0, legs=[]),
        )
        (d / "status.json").write_text(json.dumps(status))
        record = dict(run_id=job.run_id, status_digest=canonical_sha256(status))
        (d / "finished.json").write_text(json.dumps(record))
        assert not a.never_called(job, s)

    # Concurrent requests may interleave. Only tries of the same request are ordered.
    rows = [dict(r, run_id=job.run_id) for r in [*tries("a", 2, 503, 503), *tries("b", 1, 503)]]
    finish(held_calls=2)
    cost = a.reconcile(job, s, rows, False)
    assert cost and cost["calls"] == cost["rejected"] == 2
    assert cost["paid_nusd"] == cost["equiv_usd"] == cost["booked_usd"] == 0
    assert a.reconcile(job, s, rows[:-1], False) is None
    assert a.reconcile(job, s, rows, True) is None
    assert a.reconcile(job, s, [*rows[:-1], dict(rows[-1], paid_nusd=None)], False) is None
    finish()
    assert a.reconcile(job, s, rows, False) is None
    for invalid in (True, -1, 2.0):
        finish(held_calls=invalid)
        assert a.reconcile(job, s, rows, False) is None
    finish(held_calls=1)
    direct = [dict(r, run_id=job.run_id) for r in tries("direct", 1, 529, 429, tier=False)]
    assert a.reconcile(job, s, direct, False) is None
    finish(held_calls=0)
    for http in (401, 429):
        assert a.reconcile(job, s, [dict(r, http=http) for r in rows], False) is None


def test_contradictory_failover(study: Row, tmp_path: Path) -> None:
    failed, answer = good = tries("q", 1, 503, 200)
    late = dict(failed, id=3)
    unpriced = {k: v for k, v in failed.items() if k != "paid_nusd"}
    unordered = {k: v for k, v in failed.items() if k != "id"}
    cases = [
        [failed, dict(answer, id=1)],  # repeated id
        [*good, *tries("p", 2, 429)],  # repeated id in another request
        [failed, answer, dict(answer, id=3)],  # two answers
        [answer, failed],  # after the answer in the file
        [late, answer],  # after the answer by id
        [late, failed, dict(answer, id=4)],  # failures reversed before a final answer
        [answer, late],
        [unordered, answer],
        [dict(answer, request_id=None)],
        [unpriced, answer],
        *([dict(failed, paid_nusd=paid), answer] for paid in (None, 0.0, False, "0")),
        # The same request under another run, or under none.
        [dict(failed, run_id="other"), answer],
        [failed, answer, dict(late, run_id="other")],
        [dict(failed, run_id=None), answer],
    ]
    assert settle(study, tmp_path / "good", good, 0)
    foreign = tries("other", 5, 503, 200)
    assert settle(study, tmp_path / "foreign", [*good, *(dict(r, run_id="x") for r in foreign)], 0)
    for i, rows in enumerate(cases):
        assert settle(study, tmp_path / str(i), rows, 0) is None, rows


class _Fp2PassGate(_PassGate):
    """Fleet refuses any hostile command that is not a reviewed FP2 control."""

    hostile_commands = (shlex.join(("bash", "-c", FP2_HOSTILE_RENDER(FP2_INDEX, "merkle"))),)


class SigningWitness(StubWorker):
    """Signs a faster FP2 time for every patch and rejects the hostile mutants."""

    def verify(
        self, source: object, base_sha: str | None, patch: str, verify_cmd: str, **kwargs: object
    ) -> live.RemoteVerifyResult:
        params = live._VERIFY_CONTEXT.get()
        assert params
        hostile = params.hostile_parent_nonce is not None
        data = real_output_data(FP2_INDEX)
        times = ("verify_wall_s", "verify_wall_min_s", "verify_wall_max_s")
        data.update(dict.fromkeys((*times, build_fp2_problem(FP2_INDEX).verifier.metric_key), 1.5))
        if reps := re.search(r"--reps (\d+)", verify_cmd):
            data["bench_reps"] = int(reps[1])
        envelope: Row = dict(
            node=self.node,
            daemon_id=self.daemon_id,
            environment_digest=ZERO,
            base_sha=base_sha,
            patch_sha256=sha256_text(patch),
            verify_cmd_sha256=sha256_text(verify_cmd),
            security_acceptance=True,
            mirror_tree_sha256=build_fp2_problem(FP2_INDEX).tags[-1],
            runner_receipt=dict(
                run_id=uuid.uuid4().hex,
                node=self.node,
                exit_code=42 if hostile else 0,
                stdout="SWARMLAB-HOSTILE-V1 REJECT\n" if hostile else json.dumps(data) + "\n",
                stderr="",
                vm_wall_ms=5.0,
                total_ms=6.0,
                timed_out=False,
                network_mode="none",
                rootfs_read_only=True,
                guest_uid=1000,
                network_interfaces=0,
                firecracker_rc=0,
            ),
        )
        sign_reply(dict(verify_cmd=verify_cmd, **asdict(params)), envelope)
        return live.parse_verify_envelope(envelope)


@pytest.mark.parametrize("retry", [False, True])
def test_real_fleet_failover_live_to_export(
    retry: bool,
    study: Row,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every request fails over; only workers, mirror and router upstream are scripted."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "t" * 20)

    # Reconstructing the patched sources needs the FP2 mirror.
    def sources(*args: object, **kwargs: object) -> dict[str, str]:
        return {}

    def inline(fn: Callable[..., object], *args: object) -> object:
        return fn(*args)

    monkeypatch.setattr(live_gate, "_patched_index_files", sources)
    monkeypatch.setattr(live_gate, "bounded", inline)
    log = tmp_path / "router.jsonl"
    outage = retry
    if retry:
        del study["fleet"]["price"]
        study["fleet"]["free-model"] = ["m"]
    failures = [(429,), (502,), (503,), (503, 429)]
    lock = threading.Lock()
    served: list[str] = []

    class Router(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            first = not any(m["role"] == "assistant" for m in body["messages"])
            with lock:
                run, n = self.headers["X-SwarmLab-Run-Id"], len(served)
                served.append(run)
                with log.open("a") as out:
                    codes = (503,) if outage else (*failures[n % 4], 200)
                    for row in tries(f"swr-{n}", 10 * n, *codes, prompt=9000 + n):
                        if retry:
                            row["paid_nusd"] = 0
                        out.write(json.dumps(dict(row, run_id=run, served_model="m")) + "\n")
            if outage:
                self.send_error(503)
                return
            tool = dict(
                name="bash" if first else "finish",
                arguments=json.dumps({"cmd": "true"} if first else {"summary": "done"}),
            )
            call = dict(id=f"c{n}", type="function", function=tool)
            msg = dict(role="assistant", content=None, tool_calls=[call])
            usage = dict(prompt_tokens=9000 + n, completion_tokens=5, total_tokens=9005 + n)
            raw = json.dumps(
                dict(
                    model="m", choices=[dict(finish_reason="tool_calls", message=msg)], usage=usage
                )
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    def execute(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cfg = config_from_args(build_parser().parse_args(argv[4:]))
        diff = fp2_patch(PATHS[FP2_INDEX], "fn faster() {}")
        base = build_fp2_problem(FP2_INDEX).base_sha
        clients = {
            "http://work": StubWorker("work", "d1", base, diff_text=diff),
            "http://wit": SigningWitness("wit", "d2", base),
        }
        pool = NodePool(
            list(clients),
            witness_host="wit",
            client_factory=lambda u: cast(RemoteWorkerClient, clients[u]),
        )
        FleetRunner(cfg, pool=pool).run()
        return subprocess.CompletedProcess(argv, 0)

    config = tmp_path / "study.json"
    root = tmp_path / "study"
    cmd = [str(config), "--root", str(root)]
    with ThreadingHTTPServer(("127.0.0.1", 0), Router) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        study["fleet"].update(
            {
                "worker": ["http://work", "http://wit"],
                "witness-host": ["wit"],
                "llm-url": [f"http://127.0.0.1:{server.server_port}/v1/chat/completions"],
            }
        )
        a.create(config, dict(study, episodes=2, parallel=2, replicates=1))
        try:
            with patch.object(subprocess, "run", side_effect=execute):
                failed_calls = 0
                if retry:
                    assert a.main([*cmd, "--live", "--total-budget", "160"]) == 1
                    failed_calls = len(served)
                    assert failed_calls >= 4
                    outage = False
                    assert a.main([*cmd, "--live", "--total-budget", "320", "--retry-failed"]) == 0
                else:
                    assert a.main([*cmd, "--live", "--total-budget", "160"]) == 0
        finally:
            server.shutdown()
            worker.join()
    cmd.extend(["--router-events", str(log)])
    capsys.readouterr()
    code = a.main([*cmd, "--report"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0, (report["missing_cells"], report["study_spend"])
    if retry:
        assert len(report["failed_attempts"]) == 2
        for row in report["failed_attempts"]:
            cost = row["spend"]
            assert cost["rejected"] == cost["calls"] == served.count(row["run_id"]) > 0
            assert cost["booked_usd"] == cost["equiv_usd"] == cost["paid_nusd"] == 0
    assert len(report["runs"]) == 2 and len(served) - failed_calls >= 8
    for row in report["runs"]:
        cost, count = row["spend"], served.count(row["run_id"])
        assert (cost["calls"], cost["rejected"], cost["may_hold"]) == (count, 0, False)
        assert (cost["equiv_usd"], cost["paid_nusd"]) == (0.75 * count, 0 if retry else 7 * count)
    seed = tmp_path / "seed"
    seed.write_text((b"a" * 32).hex())
    seed.chmod(0o600)
    mutants = tuple(shlex.join(("bash", "-c", c)) for c in study["fleet"]["hostile-cmd"])
    baseline = tmp_path / "base.json"
    receipt = signed(build_fp2_problem(FP2_INDEX), "base", 2.0, "", mutants)[1]
    baseline.write_text(receipt.model_dump_json())
    dest = tmp_path / "bundle"
    export = ["--export", str(dest), "--publisher-seed", str(seed)]
    export += ["--baseline-receipt", str(baseline), "--code-commit", report["code"]["commit"]]
    export += [f"--hostile-mutant={sha256_text(m)}" for m in mutants]
    assert a.main([*cmd, *export]) == 0
    swarm = a.read(dest / "publication_manifest.json")["swarm"]
    assert Decimal(swarm["spend_usd"]) == Decimal("0.75") * (len(served) - failed_calls)


@pytest.mark.parametrize(
    "case",
    [
        "rebase",
        "port",
        "cap",
        "conflict",
        "drop",
        "failed_port",
        "slow_merge",
        "slower",
        "no_metric",
        "reference_failure",
        "round_two_incomparable",
        "cancel",
        "budget",
        "model",
        "worker",
        "busy",
        "refresh_error",
        "seed_busy",
    ],
)
def test_inline_salvage_after_witness_queue(
    study: Row,
    tmp_path: Path,
    case: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = case in {"port", "drop", "failed_port", "model", "budget"}
    arm = "PScNMP" if port else "PScNMR"
    study.update(arms=["PScNM", arm], replicates=3 if case in ("rebase", "port") else 1)
    study["fleet"].update({"worker": ["http://work", "http://wit"], "witness-host": ["wit"]})
    problem, jobs, _ = a.plan(a.Study.model_validate(study), tmp_path)
    job = next(j for j in jobs if j.arm == arm)
    cfg = config_from_args(build_parser().parse_args(job.argv[4:]))
    assert not cfg.async_witness and cfg.witness_concurrency == 1 and cfg.concurrency == 4
    path = "verifier/src/a.rs"
    original, merged = fp2_patch(path, "mine"), fp2_patch(path, "merged")
    finish = _tool_turn("finish", {"summary": "done"})
    edits = json.dumps([dict(path=path, old="parent", new="merged")])

    class Chat(ScriptedChatClient):
        def complete(self, *args: Any, **kwargs: Any) -> live.ChatCompletion:
            if self.calls:
                if case == "model":
                    raise live.LLMClientError("model error")
                if case == "budget":
                    raise live.BudgetExceededError("budget")
            return super().complete(*args, **kwargs)

    reply = "DROP" if case == "drop" else edits
    chat = Chat([finish, replace(finish, content=reply, tool_calls=())])

    def client_factory(*_: object) -> Chat:
        return chat

    cfg = replace(
        cfg,
        tasks=(replace(cfg.tasks[0], gate=_Fp2PassGate()),),
        gateway=GatewayRoute(FakeAuthority(), client_factory, turn_retries=0),
        board=None,
        require_note_delivery=False,
        referee_hook_factory=None,
    )
    fallback = case in {
        "conflict",
        "drop",
        "failed_port",
        "model",
        "budget",
        "slow_merge",
        "reference_failure",
        "seed_busy",
    }
    first = 0.9 if fallback or case in ("cancel", "worker") else 1.04
    conflict = port or case in ("conflict", "slower")
    sessions: set[str] = set()
    rounds: list[str] = []
    releases: list[tuple[str | None, str | None, str | None, float | None]] = []
    winners: list[str] = []

    class Witness(SigningWitness):
        def health(self) -> live.WorkerHealth:
            key = WITNESS_KEY.public_key_hex if self.daemon_id == "d3" else None
            return replace(super().health(), witness_pubkey_hex=key)

    witness = Witness("wit", "d2", problem.base_sha)

    class Worker(StubWorker):
        def create_session(self, *args: Any, **kwargs: Any) -> live.SessionInfo:
            session = super().create_session(*args, **kwargs)
            sessions.add(session.session_id)
            return session

        def delete_session(self, session_id: str) -> None:
            sessions.remove(session_id)

        def exec(self, session_id: str, cmd: str, *, timeout_s: int = 120) -> live.ExecResult:
            assert not pool.lane_busy(), "salvage must not hold the Witness lane"
            assert runner._gateway_slots and runner._gateway_slots.active_leases()
            if session_id not in rounds:
                rounds.append(session_id)
                assert len(rounds) <= 2
                # Another slot takes the real lane. Change identity before reacquisition.
                other = pool.acquire_pair(timeout_s=1)
                assert other and other[1]
                pool.release(other[1], witness=True)
                pool.release(other[0])
                witness.daemon_id = "d3"
                pool.refresh(force=True)
                if case == "cap" or (case == "round_two_incomparable" and len(rounds) == 1):
                    winners.append(publish(1.7 - 0.05 * len(rounds)))
                self.exec_calls.clear()
            self.exec_calls.append(cmd)
            step = len(self.exec_calls)
            if step == 3 and (
                case == "reference_failure"
                or (case == "round_two_incomparable" and len(rounds) == 2)
            ):
                return live.ExecResult(1, "", "reference failed", 1)
            if step == 4:
                if case == "cancel":
                    raise live.ReplayDeferred
                if case == "worker":
                    raise live.WorkerError("unavailable")
            self.diff_text = merged if len(rounds) == 1 else fp2_patch(path, "twice")
            if step in (1, 3) or step == (6 if port else 5):
                value = first if step == 1 else 1 if step == 3 or case == "slow_merge" else 0.95
                text = (
                    "missing"
                    if case == "no_metric"
                    else f"current core 0 n 3 median_s {value} spread_s 0"
                )
            else:
                text = "{}" if step == 4 and conflict else "OK"
            return live.ExecResult(int(case == "failed_port" and step == 5), text, "", 1)

    clients = {
        "http://work": Worker("work", "d1", problem.base_sha, original),
        "http://wit": witness,
    }
    pool = NodePool(
        list(clients),
        witness_host="wit",
        client_factory=lambda u: cast(RemoteWorkerClient, clients[u]),
    )
    runner = FleetRunner(cfg, pool=pool)

    def publish(metric: float) -> str:
        other = _make_outcome(runner, path, metric, replicates=cfg.min_witness_replicates)
        runner._account(problem, other)
        assert other.attempt
        return other.attempt.attempt_id

    seed = publish(1.9)
    if case == "seed_busy":
        verify = live.LiveMicroVMAgent._verified_niche_seed_patch

        def busy(agent: live.LiveMicroVMAgent, attempt_id: str, expected_patch: str) -> str | None:
            if attempt_id != seed:
                raise live.LedgerUnavailableError("busy")
            return verify(agent, attempt_id, expected_patch)

        monkeypatch.setattr(live.LiveMicroVMAgent, "_verified_niche_seed_patch", busy)
    pair = pool.acquire_pair(timeout_s=5)
    assert pair and pair[1]
    waiting = threading.Event()
    # The pool already has a healthy research slot. Signal when the agent actually
    # blocks on the occupied Witness lane, not on a timer or a guessed turn count.
    wait = pool._cond.wait

    def signal_wait(timeout: float | None = None) -> bool:
        if list((cfg.ledger_root / "submitted-patches").glob("*.json")):
            waiting.set()
        return wait(timeout)

    release = runner._release_witness

    def record_release(own: Any, *, failed: bool) -> None:
        if own.witness:
            assert not failed
            r = own.reservation
            h = runner.frontier_hint(problem.problem_id)
            releases.append((r.host, r.daemon_id, r.pubkey_hex, h.best_metric if h else None))
        release(own, failed=failed)

    refresh = runner._refresh_frontier
    early_failed = False

    def refresh_frontier(*args: Any, **kwargs: Any) -> Any:
        nonlocal early_failed
        if kwargs.get("timeout") == 0:
            if case == "busy":
                # Another writer commits after this holder, then briefly locks
                # the ledger only for the opportunistic pre-release refresh.
                _make_outcome(runner, path, 1.3, replicates=cfg.min_witness_replicates)
                with writer_holds(cfg.ledger_root):
                    return refresh(*args, **kwargs)
            early_failed = case == "refresh_error"
        if early_failed:
            raise RuntimeError("refresh failed: stored text")
        return refresh(*args, **kwargs)

    with (
        patch.object(pool._cond, "wait", signal_wait),
        patch.object(runner, "_release_witness", record_release),
        patch.object(runner, "_refresh_frontier", refresh_frontier),
        ThreadPoolExecutor(1) as executor,
    ):
        future = executor.submit(runner.run_episode, 1, "slot-01")
        try:
            assert waiting.wait(10) and pool.lane_busy()
            best = publish(1.7)
        finally:
            pool.release(pair[1], witness=True)
            pool.release(pair[0])
        if case == "refresh_error":
            with pytest.raises(RuntimeError, match="refresh failed"):
                future.result(timeout=15)
            out = None
        else:
            out = future.result(timeout=15)
    assert not pool.lane_busy() and not sessions
    assert runner._gateway_slots and not runner._gateway_slots.active_leases()
    assert all(not n.inflight and not n.witness_retry_at for n in pool.nodes)
    assert releases[0] == ("wit", "d2", None, 1.7)
    if case == "refresh_error":
        assert "Early frontier refresh failed: RuntimeError" in caplog.text
        assert "stored text" not in caplog.text and "Traceback" not in caplog.text
        # As before inline salvage, accounting precedes the raising refresh;
        # the third leg would only be recorded after it.
        assert runner.summary.episodes_finished == runner.summary.submitted == 3
        assert math.isclose(runner.summary.cost_usd, 0.02 + chat.calls * 0.001)
        assert len(runner.summary.legs) == 2
        return
    if case == "busy":
        latest = runner.frontier_hint(problem.problem_id)
        assert latest and latest.best_metric == 1.3
    assert out and runner.summary.stale_patches_saved == 1
    assert runner.summary.stale_port_attempted == int(port)
    assert runner.summary.stale_port_succeeded == int(case == "port")
    assert runner.summary.stale_rebase_merged == (
        2
        if case == "cap"
        else int(case in ("rebase", "busy", "slow_merge", "round_two_incomparable"))
    )
    assert runner.summary.stale_skipped_dominated == int(case == "slow_merge")
    if case in ("slower", "no_metric", "cancel", "worker"):
        assert len(releases) == 1 and not out.attempt
        assert out.status == ("worker_error" if case == "worker" else "no_patch")
        return
    if case == "seed_busy":
        assert not rounds and len(releases) == 2 and releases[-1] == ("wit", "d2", None, 1.5)
        assert runner._relay[problem.problem_id].stalls == 0
    else:
        assert len(releases) == len(rounds) + 1
        assert releases[-1] == ("wit", "d3", WITNESS_KEY.public_key_hex, 1.5)
    assert out.attempt and out.verdict and out.verdict.value == "pass", out.error
    assert out.leg_hint
    if case == "round_two_incomparable":
        assert len(rounds) == 2 and len(winners) == 1
        assert out.attempt.parent_attempt_id != winners[0]
    if case == "cap":
        assert len(rounds) == 2 and len(winners) == 2
        best = winners[0]
        merged = fp2_patch(path, "twice")
    assert out.attempt.patch_diff == (original if fallback else merged)
    assert (
        out.attempt.parent_attempt_id
        == out.leg_hint.seed_attempt_id
        == (seed if fallback else best)
    )
    assert ("seed_niche_key" in out.attempt.metadata) == fallback
    assert ("seed_primary_path" in out.attempt.metadata) == fallback


@pytest.mark.parametrize("case", ["rejected", "moved", "admission"])
def test_inline_lane_not_needed(study: Row, tmp_path: Path, case: str) -> None:
    study["fleet"].update({"worker": ["http://work", "http://wit"], "witness-host": ["wit"]})
    problem, jobs, _ = a.plan(a.Study.model_validate(study), tmp_path)
    job = next(j for j in jobs if j.arm == "PScNMP")
    cfg = config_from_args(build_parser().parse_args(job.argv[4:]))
    path = "verifier/src/a.rs"
    patch_text = fp2_patch(path, "mine")

    class Reject(_Fp2PassGate):
        def inspect(self, problem: ProblemSpec, patch_diff: str) -> live.GateDecision:
            if patch_diff == patch_text:
                return live.GateDecision(False, live.Verdict.REJECTED_HOSTILE, "policy")
            return super().inspect(problem, patch_diff)

    class Chat(ScriptedChatClient):
        def complete(self, *args: Any, **kwargs: Any) -> live.ChatCompletion:
            if case == "moved" and not self.calls:
                runner._account(
                    problem, _make_outcome(runner, path, 1.7, replicates=cfg.min_witness_replicates)
                )
            return super().complete(*args, **kwargs)

    def factory(_: int) -> Chat:
        return Chat([_tool_turn("finish", {"summary": "done"})])

    cfg = replace(
        cfg,
        tasks=(replace(cfg.tasks[0], gate=Reject()),),
        llm_factory=factory,
        board=None,
        require_note_delivery=False,
        referee_hook_factory=None,
        witness_admission_dir=tmp_path / "permits" if case == "admission" else None,
    )
    clients = {
        "http://work": StubWorker("work", "d1", problem.base_sha, patch_text),
        "http://wit": SigningWitness("wit", "d2", problem.base_sha),
    }
    pool = NodePool(
        list(clients),
        witness_host="wit",
        client_factory=lambda u: cast(RemoteWorkerClient, clients[u]),
    )
    runner = FleetRunner(cfg, pool=pool)
    pair = pool.acquire_pair(timeout_s=5)
    assert pair and pair[1]
    original_run = live.LiveMicroVMAgent.run
    offered: list[bool] = []

    def run(agent: live.LiveMicroVMAgent, hint: live.FrontierHint | None) -> live.LiveRunOutcome:
        offered.append(agent.witness_reservation.inline_lane is not None)
        return original_run(agent, hint)

    with patch.object(live.LiveMicroVMAgent, "run", run), ThreadPoolExecutor(1) as executor:
        try:
            out = executor.submit(runner.run_episode, 1, "slot-01").result(timeout=10)
            assert pair[1].witness_inflight == 1
        finally:
            pool.release(pair[1], witness=True)
            pool.release(pair[0])
    assert offered == [case != "admission"]
    assert out and out.attempt and out.attempt.patch_diff == patch_text
    assert out.verdict == live.Verdict.REJECTED_HOSTILE
    assert runner.summary.rejected == 1 and runner.summary.stale_patches_saved == 1


@pytest.mark.parametrize("end", ["rejoin", "cancel", "budget", "worker", "stop", "force"])
def test_salvage_keeps_the_place_in_the_witness_queue(study: Row, tmp_path: Path, end: str) -> None:
    """Three real episodes: the first one yields the lane, and keeps its place.

    If it ends during the salvage instead, or the run stops, nothing of it stays behind.
    """
    study["fleet"].update({"worker": ["http://work", "http://wit"], "witness-host": ["wit"]})
    problem, jobs, _ = a.plan(a.Study.model_validate(study), tmp_path)
    job = next(j for j in jobs if j.arm == "PScNMP")
    cfg = config_from_args(build_parser().parse_args(job.argv[4:]))
    path, quorum = "verifier/src/a.rs", cfg.min_witness_replicates

    def factory(_: int) -> ScriptedChatClient:
        return ScriptedChatClient([_tool_turn("finish", {"summary": "done"})])

    cfg = replace(
        cfg,
        tasks=(replace(cfg.tasks[0], gate=_Fp2PassGate()),),
        llm_factory=factory,
        board=None,
        require_note_delivery=False,
        referee_hook_factory=None,
    )
    clients = {
        "http://work": StubWorker("work", "d1", problem.base_sha, fp2_patch(path, "mine")),
        "http://wit": SigningWitness("wit", "d2", problem.base_sha),
    }
    pool = NodePool(
        list(clients),
        witness_host="wit",
        client_factory=lambda u: cast(RemoteWorkerClient, clients[u]),
    )
    runner = FleetRunner(cfg, pool=pool)
    runner._account(problem, _make_outcome(runner, path, 1.9, replicates=quorum))
    pair = pool.acquire_pair(timeout_s=5)
    assert pair and pair[1]
    held = pair[1]
    parked = {n: threading.Event() for n in ("ep1", "ep2", "ep3")}
    salvaging, resume = threading.Event(), threading.Event()
    grants: list[str] = []
    first: str | None = None
    # Who looks at the lane first after each release. The third time it is ep3,
    # which came before ep1 rejoined but after ep1 first arrived.
    looks = iter(("ep1", "ep2", "ep3"))
    wait, wait_for_lane, release = pool._cond.wait, pool.wait_for_lane, pool.release

    def scripted_release(node: Any, *, failed: bool = False, witness: bool = False) -> None:
        nonlocal first
        with pool._lock:
            if witness:
                first = next(looks, None)
            release(node, failed=failed, witness=witness)

    def me() -> str:
        return threading.current_thread().name

    def ordered_wait(timeout: float | None = None) -> bool:
        nonlocal first
        if me() in parked:
            parked[me()].set()
        woken = wait(timeout)
        while me() in parked and first not in (None, me()):
            woken = wait(timeout)
        if first == me():
            first = None
            pool._cond.notify_all()
        return woken

    def traced_lane(*args: Any, **kwargs: Any) -> Any:
        parked[me()].clear()
        lane = wait_for_lane(*args, **kwargs)
        grants.append(me())
        if grants.count(me()) == 1 or me() != "ep1":
            holding[me()].set()
            assert go[me()].wait(20)
        return lane

    def salvage(*_: Any) -> str:
        assert me() == "ep1"
        salvaging.set()
        assert resume.wait(20)
        if end in errors:
            raise errors[end]
        return "original"

    errors: dict[str, Exception] = {
        "cancel": live.ReplayDeferred(),
        "budget": live.BudgetExceededError("budget"),
        "worker": live.WorkerError("unavailable"),
    }
    holding = {n: threading.Event() for n in parked}
    go = {n: threading.Event() for n in parked}
    results: dict[str, Any] = {}

    def episode(name: str, index: int) -> None:
        results[name] = runner.run_episode(index, f"slot-0{index}")

    threads = [
        threading.Thread(target=episode, args=(n, i), name=n, daemon=True)
        for i, n in enumerate(parked, 1)
    ]
    with (
        patch.object(pool._cond, "wait", ordered_wait),
        patch.object(pool, "wait_for_lane", traced_lane),
        patch.object(pool, "release", scripted_release),
        patch.object(live.LiveMicroVMAgent, "_salvage", side_effect=salvage),
    ):
        try:
            for thread in threads:
                thread.start()
                assert parked[thread.name].wait(20)
                if thread is threads[0]:
                    # Only ep1 started from the old best. No screen here beats the new one.
                    winner = _make_outcome(runner, path, 1.4, replicates=quorum)
                    runner._account(problem, winner)
            pool.release(held, witness=True)
            assert holding["ep1"].wait(20)
            go["ep1"].set()
            assert salvaging.wait(20) and holding["ep2"].wait(20)
            parked["ep1"].clear()
            if end in ("stop", "force"):
                # ep2 has the lane, ep3 waits for it and ep1 salvages.
                runner.stop("signal", cancel_replays=end == "force")
                threads[2].join(20)
                assert not threads[2].is_alive() and pool.lane_busy()
            resume.set()
            if end == "rejoin":
                assert parked["ep1"].wait(20)
            else:
                threads[0].join(20)
                assert not threads[0].is_alive() and pool.lane_busy()
            go["ep2"].set()
            go["ep3"].set()
            for thread in threads:
                thread.join(20)
        finally:
            runner.stop("test over", cancel_replays=True)
            resume.set()
            for event in go.values():
                event.set()
            pool.release(pair[0])
    assert not any(t.is_alive() for t in threads)
    waited = {"rejoin": ["ep1", "ep3"], "stop": [], "force": []}.get(end, ["ep3"])
    assert grants == ["ep1", "ep2", *waited]
    # Every grant that was used ended in a real screen on the Witness.
    screened = {n for n in parked if results[n].status == "screen_rejected"}
    assert screened == {*waited, *(() if end == "force" else ("ep2",))}
    assert not pool._line and not pool.lane_busy()
    assert not any(n.inflight or n.bookings for n in pool.nodes)


# Lost telemetry ------------------------------------------------------------


@pytest.mark.parametrize("what", ["nothing", "vm.lifecycle", "llm.turn", "finish", "foreign"])
def test_lost_telemetry_fails_the_launch_and_never_reruns_by_itself(
    study: Row,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    what: str,
) -> None:
    config, root = tmp_path / "study.json", tmp_path / "runs"
    a.create(config, dict(study, episodes=1, replicates=1))
    real = TelemetryStore.append
    hurt: list[str] = []  # Only the first run loses its first such event.
    skipped = 0

    def append(self: TelemetryStore, run: str, **fields: Any) -> Any:
        nonlocal skipped
        name = "finish" if fields["kind"] == "run.lifecycle" else fields["kind"]
        if not hurt and name == ("finish" if what == "foreign" else what):
            hurt.append(run)
            skipped = 1
            return None
        fields["lost"], skipped = skipped, 0
        return real(self, run, **fields)

    launched: list[str] = []

    def launch(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        nonlocal skipped
        opts = build_parser().parse_args(argv[4:])
        launched.append(opts.run_id)
        skipped = 0
        done = fleet(argv)
        if what == "foreign" and hurt == [opts.run_id]:
            # The next free number, but in another run.
            events = [json.loads(line) for line in stored_events(opts.telemetry_db)]
            finish = dict(events[-1], run_id="other", seq=len(events) + 1, kind="run.lifecycle")
            finish["payload"] = {"phase": "finished"}
            export = opts.telemetry_db.with_name("events.jsonl")
            export.write_text("".join(json.dumps(e) + "\n" for e in [*events, finish]))
            opts.telemetry_db.unlink()
        return done

    monkeypatch.setattr(TelemetryStore, "append", append)
    command = [str(config), "--root", str(root)]
    live = [*command, "--live", "--total-budget"]

    def report() -> Row:
        capsys.readouterr()
        a.main([*command, "--report", "--router-events", str(root / "router.jsonl")])
        return json.loads(capsys.readouterr().out)

    with patch.object(subprocess, "run", side_effect=launch):
        assert a.main([*live, "160"]) == (what != "nothing")
        assert len(launched) == 2
        first = report()
        if what == "nothing":
            assert not first["failed_attempts"]
            assert first["warnings"][0].startswith("2 of 2 attempts: ")
            return
        (failed,) = first["failed_attempts"]
        reasons = {"finish": "no finish at the end", "foreign": "mixed or corrupt telemetry"}
        assert reasons.get(what, "events are missing") in failed["reason"]
        # Evidence and billing are judged apart: the money is known if the turns still add up.
        unknown = what in ("llm.turn", "foreign")
        assert (failed["spend"] is None) is unknown
        assert first["study_spend"]["unknown_attempts"] == unknown
        assert first["warnings"][0].startswith("2 of 2 attempts: ")  # The failed one too.

        # The money for a retry is there. Only the missing flag stops it.
        assert (a.main([*live, "240"]), len(launched)) == (1, 2)
        with pytest.raises(SystemExit):  # The caps of all earlier attempts stay reserved.
            a.main([*live, "160", "--retry-failed"])
        assert len(launched) == 2
        capsys.readouterr()
        assert a.main([*live, "240", "--retry-failed"]) == 0
        said = json.loads(capsys.readouterr().err.splitlines()[0])
        assert said["retrying"] == [dict(run_id=hurt[0], reason=failed["reason"])]
        assert said["cap_usd_each"] == 80 and "does not restore unknown spend" in said["note"]
        assert launched[2:] == [hurt[0] + "-r1"]
        last = report()
        assert not last["missing_cells"]
        assert last["study_spend"]["unknown_attempts"] == unknown
        assert last["warnings"][0].startswith("3 of 3 attempts: ")


def stored_events(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as db:
        return [row[0] for row in db.execute("SELECT event_json FROM events ORDER BY seq")]
