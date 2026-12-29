"""Offline tests for the yukon-commit-golf runner and rootfs readiness checker."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from swarmlab.adapters.yukon_commit_golf import (
    DEFAULT_TRACK,
    PINNED_BASE_SHA,
    get_track,
    list_tracks,
)
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    compute_attempt_id,
    compute_receipt_id,
)
from witness_signing import REJECT_CMD, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
TRACKS = [track.track_name for track in list_tracks()]
E2FS_PATH = os.environ.get("PATH", "") + ":/usr/sbin:/sbin"
ELF = b"\x7fELF fake"
WRAPPER = b"# wrapper\n"
PACKAGE_REV = "a" * 40


def _load(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


# The runner imports the checker by name, so load the checker first.
checker: Any = _load("check_commit_golf_rootfs")
runner: Any = _load("run_commit_golf_swarm")


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network or process use")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


# Runner: plan --------------------------------------------------------------


@pytest.mark.parametrize("name", TRACKS)
def test_dry_run_plan_is_offline_and_deterministic(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], no_network: None
) -> None:
    out = tmp_path / "out"
    argv = ["--track", name, "--dry-run-plan", "--out-dir", str(out)]
    assert runner.main(argv) == 0
    first = capsys.readouterr().out
    assert runner.main(argv) == 0
    assert capsys.readouterr().out == first
    assert not out.exists()

    plan = json.loads(first)
    track = get_track(name)
    assert plan["track"]["track_name"] == name
    assert plan["base_sha"] == PINNED_BASE_SHA
    assert plan["allowed_paths"] == [f"{track.submission_dir}/**"]
    assert plan["baseline_metric"] == track.baseline_product_score
    for other in list_tracks():
        assert (f"{other.submission_dir}/**" in plan["frozen_paths"]) == (other != track)
    assert plan["launch_ready"] is False


def test_six_tracks_and_untouched_pareto_default() -> None:
    assert len(TRACKS) == 6
    assert runner.build_parser().parse_args([]).track == DEFAULT_TRACK == "commit-golf-64-32-pareto"


@pytest.mark.parametrize("name", ["", "submission", "../product", "commit-golf-128-32-pareto"])
def test_unknown_track_fails_closed(name: str) -> None:
    with pytest.raises(SystemExit) as caught:
        runner.main(["--track", name, "--dry-run-plan"])
    assert caught.value.code == 2


def test_worker_limits_include_the_fleet_vm_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = runner.build_problem(DEFAULT_TRACK)
    assert runner.worker_limit_errors(problem) == []
    monkeypatch.setattr(runner, "WITNESS_MEM_MIB", 32768)
    assert runner.worker_limit_errors(problem) == []
    monkeypatch.setattr(runner, "WITNESS_MEM_MIB", 32769)
    errors = runner.worker_limit_errors(problem)
    assert any("VMShape" in error for error in errors)
    assert any("/v1/verify rejects mem_mib" in error for error in errors)
    assert set(errors) <= set(_blockers())


def _blockers(*extra: str) -> list[str]:
    plan = runner.build_plan(runner.build_parser().parse_args(["--dry-run-plan", *extra]))
    assert plan["launch_ready"] is not bool(plan["blockers"])
    return plan["blockers"]


TWO_WORKERS = ("--worker", "http://10.77.0.1:18910", "--worker", "http://10.77.0.6:18910")


@pytest.mark.parametrize(
    ("hosts", "blocked"),
    [
        ([], True),
        ([""], True),
        ([" "], True),
        (["robot-swarm-6,"], True),
        (["robot-swarm-6"], False),
    ],
)
def test_a_named_witness_host_is_required(hosts: list[str], blocked: bool) -> None:
    extra = [item for host in hosts for item in ("--witness-host", host)]
    found = [item for item in _blockers(*TWO_WORKERS, *extra) if "--witness-host" in item]
    assert bool(found) is blocked


@pytest.mark.parametrize(
    ("workers", "blocked"),
    [
        ([], True),
        (["http://node-a:18910"], True),
        (["http://node-a:18910", "http://node-a:18910"], True),
        (["http://node-a:18910", "http://NODE-A.:18910/"], True),
        (["http://node-a", "http://node-a:80"], True),
        (["http://10.77.0.1:18910", "http://[::ffff:10.77.0.1]:18910"], True),
        (["http://node-a:18910", "http://node-b:18910"], False),
    ],
)
def test_two_distinct_workers_are_required(workers: list[str], blocked: bool) -> None:
    extra = [item for url in workers for item in ("--worker", url)]
    found = [item for item in _blockers(*extra) if "distinct --worker" in item]
    assert bool(found) is blocked


@pytest.mark.parametrize(
    ("total", "per_run", "expected"),
    [
        ("nan", "1", ["--max-budget-usd must be"]),
        ("inf", "1", ["--max-budget-usd must be"]),
        ("0", "1", ["--max-budget-usd must be"]),
        ("-1", "1", ["--max-budget-usd must be"]),
        ("5", "nan", ["--per-run-budget-usd must be"]),
        ("5", "inf", ["--per-run-budget-usd must be"]),
        ("5", "0", ["--per-run-budget-usd must be"]),
        ("5", "-1", ["--per-run-budget-usd must be"]),
        ("nan", "nan", ["--max-budget-usd must be", "--per-run-budget-usd must be"]),
        ("1", "1.01", ["--per-run-budget-usd must not exceed"]),
        ("1", "1", []),
    ],
)
def test_invalid_budgets_block_the_launch(total: str, per_run: str, expected: list[str]) -> None:
    blockers = _blockers(f"--max-budget-usd={total}", f"--per-run-budget-usd={per_run}")
    found = [item for item in blockers if "budget" in item]
    assert len(found) == len(expected)
    assert all(item.startswith(start) for item, start in zip(found, expected, strict=True))


@pytest.mark.parametrize(
    "error",
    [subprocess.TimeoutExpired("debugfs", 600), subprocess.SubprocessError("debugfs broke")],
)
def test_rootfs_check_subprocess_error_is_a_blocker(
    error: Exception, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(runner, "build_report", fail)
    assert f"--rootfs cannot be checked: {error}" in _blockers("--rootfs", str(tmp_path))


def test_fleet_command_parses_and_carries_the_options(tmp_path: Path) -> None:
    args = runner.build_parser().parse_args(
        [
            *("--worker", "http://10.0.0.1:18910", "--witness-host", "node-b"),
            *("--router-url", "http://127.0.0.1:9/v1", "--model", "m", "--free-model", "m"),
            *("--episodes", "7", "--concurrency", "3", "--board-scope", "isolated"),
            *("--niche-archive", "--out-dir", str(tmp_path)),
        ]
    )
    parsed = runner.fleet_runner.build_parser().parse_args(runner.build_fleet_argv(args))
    assert (parsed.episodes, parsed.concurrency, parsed.model) == (7, 3, ["m"])
    assert parsed.llm_url == "http://127.0.0.1:9/v1"
    assert parsed.board_scope == "isolated"
    assert parsed.niche_archive is True
    assert parsed.witness_mem_mib == 24576


@pytest.mark.parametrize("supported", [True, False])
def test_harness_policy_is_forwarded_or_blocks(
    supported: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}")

    def supports(_option: str) -> bool:
        return supported

    monkeypatch.setattr(runner, "fleet_supports", supports)
    plan = runner.build_plan(
        runner.build_parser().parse_args(["--dry-run-plan", "--harness-policy", str(policy)])
    )
    assert ("--harness-policy" in plan["fleet_command"]) is supported
    assert any("--harness-policy" in item for item in plan["blockers"]) is not supported


# Runner: safety ------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        ["--router-url", "https://api.yukon.org/v1"],
        ["--router-url", "https://GitHub.com./x"],
        ["--worker", "https://api.github.com"],
        ["--worker", "http://robot-swarm-5:18910"],
        ["--witness-host", "node-a,robot-swarm-5"],
        ["--router-url", "https://commit.golf/api"],
        ["--router-url", "https://api.Commit.Golf./v1"],
        ["--worker", "https://commit.golf"],
        ["--worker", "https://www.commit.golf:443"],
        ["--worker", "http://10.77.0.5:18910"],
        ["--worker", "http://10.77.0.5.:18910"],
        ["--worker", "http://[::ffff:10.77.0.5]:18910"],
        ["--worker", "http://[::ffff:a4d:5]:18910"],
        ["--worker", "http://[0:0:0:0:0:FFFF:0A4D:0005]:18910"],
        ["--router-url", "http://10.77.0.5/v1"],
        ["--witness-host", "10.77.0.5"],
        ["--witness-host", "node-a, ::ffff:10.77.0.5"],
        ["--witness-host", "[::ffff:10.77.0.5]"],
        # Other spellings that resolvers or HTTP clients turn into the same node.
        ["--worker", "http://10.77.5:18910"],
        ["--worker", "http://172818437:18910"],
        ["--worker", "http://0x0a4d0005:18910"],
        ["--worker", "http://012.77.0.5:18910"],
        ["--worker", "http://robot-swarm-%35:18910"],
        ["--worker", "http://10\u300277\u30020\u30025:18910"],
        ["--router-url", "http://user:pw@127.0.0.1"],
        ["--router-url", "file:///etc/passwd"],
    ],
)
def test_forbidden_endpoints_are_refused(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert runner.main(["--dry-run-plan", *extra]) == 2
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "host", ["10.77.0.6", "10.77.0.50", "[::ffff:10.77.0.6]", "robot-swarm-6", "notcommit.golf"]
)
def test_other_endpoints_are_accepted(host: str) -> None:
    assert _blockers("--worker", f"http://{host}:18910", "--witness-host", host)


def test_no_external_submission_path_in_source() -> None:
    source = (ROOT / "scripts" / "run_commit_golf_swarm.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert not imported & {"subprocess", "socket", "http", "requests", "httpx", "ctypes", "pty"}
    calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert not {
        call for call in calls if call.startswith(("os.system", "os.exec", "os.spawn", "os.popen"))
    }
    assert "urlopen" not in source
    options = runner.build_parser().format_help()
    assert "--submit" not in options and "--publish" not in options


def test_token_file_must_be_private_and_never_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    token = tmp_path / "token"
    token.write_text("router-secret-value\n")
    token.chmod(0o644)
    assert runner.main(["--dry-run-plan", "--token-file", str(token)]) == 2
    token.chmod(0o600)
    assert runner.main(["--dry-run-plan", "--token-file", str(token)]) == 0
    link = tmp_path / "link"
    link.symlink_to(token)
    assert runner.main(["--dry-run-plan", "--token-file", str(link)]) == 2
    captured = capsys.readouterr()
    assert "router-secret-value" not in captured.out + captured.err


def test_blocked_launch_never_starts_the_fleet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(_argv: object) -> int:
        raise AssertionError("fleet started")

    monkeypatch.setattr(runner.fleet_runner, "main", refuse)
    assert runner.main(["--out-dir", str(tmp_path / "out")]) == 1
    assert "blocked: " in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_ready_launch_drops_submission_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}

    def fake_fleet(argv: list[str]) -> int:
        seen["argv"] = argv
        seen["leaked"] = [name for name in runner.REMOVED_ENV if name in os.environ]
        seen["key"] = os.environ[runner.ROUTER_KEY_ENV]
        return 0

    def ready(_args: object) -> dict[str, object]:
        return {"launch_ready": True}

    for name in (*runner.REMOVED_ENV, runner.ROUTER_KEY_ENV):
        monkeypatch.setenv(name, "x")
    token = tmp_path / "token"
    token.write_text("abc")
    token.chmod(0o600)
    monkeypatch.setattr(runner, "build_plan", ready)
    monkeypatch.setattr(runner.fleet_runner, "main", fake_fleet)
    assert runner.main(["--out-dir", str(tmp_path / "out"), "--token-file", str(token)]) == 0
    assert seen["leaked"] == [] and seen["key"] == "abc"
    problem = json.loads((tmp_path / "out" / DEFAULT_TRACK / "problem.json").read_text())
    assert problem["base_sha"] == PINNED_BASE_SHA
    assert json.loads(capsys.readouterr().out)["exported"] == []


# Runner: export ------------------------------------------------------------


def _record(
    store: LedgerStore,
    track_name: str,
    label: str,
    cycles: int,
    size: int,
    *,
    path: str | None = None,
    accepted: bool = True,
    replicate: int = 0,
    bits: int = 120,
    metric: float | None = None,
    edit: Callable[[VerificationReceipt, ProblemSpec, Attempt], VerificationReceipt] | None = None,
) -> str:
    problem = runner.build_problem(track_name)
    file = path or f"{get_track(track_name).submission_dir}/README.md"
    now = datetime(2026, 12, 24, tzinfo=UTC)
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="test", inference_mode="unknown"),
        hypothesis=label,
        patch_diff=f"--- /dev/null\n+++ b/{file}\n@@ -0,0 +1,1 @@\n+{label}\n",
        changed_paths=(file,),
        created_at=now,
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=Verdict.PASS,
        metric_value=float(cycles * size) if metric is None else metric,
        metrics={
            "prover_cycles": float(cycles),
            "proof_bytes": float(size),
            "binding_security_bits": float(bits),
            "hiding_security_bits": 120.0,
        },
        evidence_level=EvidenceLevel.LIMITED,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=accepted,
        stdout_sha256=f"{replicate:064x}",
        stderr_sha256="0" * 64,
        duration_seconds=1.0,
        environment_digest="0" * 64,
        replayed_from_base_sha=problem.base_sha,
        verified_at=now,
    )
    if edit is not None:
        receipt = edit(receipt, problem, attempt)
    store.save_attempt(attempt)
    store.save_receipt(receipt.model_copy(update={"receipt_id": compute_receipt_id(receipt)}))
    return attempt.attempt_id


def test_export_keeps_the_pareto_frontier(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path / "ledger")
    base = get_track(DEFAULT_TRACK)
    cycles, size = base.baseline_prover_cycles, base.baseline_proof_bytes
    fast = _record(store, DEFAULT_TRACK, "fast", cycles // 2, size)
    # A worse product still counts on a Pareto track if one axis improves.
    small = _record(store, DEFAULT_TRACK, "small", cycles * 3, size // 2)
    dominated = _record(store, DEFAULT_TRACK, "dominated", cycles // 2 + 1, size)
    same = _record(store, DEFAULT_TRACK, "same", cycles, size)
    unsafe = _record(store, DEFAULT_TRACK, "unsafe", cycles // 4, size, accepted=False)
    frozen = _record(store, DEFAULT_TRACK, "frozen", 5, size, path="verifier/verify.py")

    result = runner.export_bundles(tmp_path / "ledger", tmp_path / "bundles", DEFAULT_TRACK)
    assert {Path(item).name for item in result["exported"]} == {fast, small}
    assert set(result["skipped"]) == {dominated, same, unsafe, frozen}
    assert "patch policy" in result["skipped"][frozen]

    folder = tmp_path / "bundles" / fast
    bundle = json.loads((folder / "bundle.json").read_text())
    assert bundle["result"]["prover_cycles"] == cycles // 2
    assert "human approval" in bundle["external_submission"]
    for name, digest in bundle["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest


def test_scalar_export_needs_a_lower_product(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path / "ledger")
    base = get_track("product")
    cycles, size = base.baseline_prover_cycles, base.baseline_proof_bytes
    better = _record(store, "product", "better", cycles - 1, size)
    worse = _record(store, "product", "worse", cycles * 3, size // 2)
    result = runner.export_bundles(tmp_path / "ledger", tmp_path / "bundles", "product")
    assert [Path(item).name for item in result["exported"]] == [better]
    assert set(result["skipped"]) == {worse}
    bundle = json.loads((tmp_path / "bundles" / better / "bundle.json").read_text())
    assert bundle["result"]["product_below_claimed_best"] is False


def test_export_rejects_replicates_that_disagree(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path / "ledger")
    base = get_track("product")
    cycles, size = base.baseline_prover_cycles // 4 * 2, base.baseline_proof_bytes // 2 * 2

    def pair(label: str, *second: int, **options: Any) -> str:
        first = _record(store, "product", label, cycles, size)
        assert _record(store, "product", label, *second, replicate=1, **options) == first
        assert len(store.list_receipts(attempt_id=first)) == 2
        return first

    agree = pair("agree", cycles, size)
    # An ineligible receipt is not a replicate.
    ignored = pair("ignored", cycles - 2, size, accepted=False)
    disagree = {
        pair("cycles", cycles - 2, size),
        pair("bytes", cycles, size - 2),
        # Same product, different factors.
        pair("factors", cycles // 2, size * 2),
        pair("score", cycles, size, metric=1.0),
    }
    weak = pair("weak", cycles, size, bits=119)

    result = runner.export_bundles(tmp_path / "ledger", tmp_path / "bundles", "product")
    assert {Path(item).name for item in result["exported"]} == {agree, ignored}
    assert set(result["skipped"]) == disagree | {weak}
    assert all("replicates disagree" in result["skipped"][name] for name in disagree)
    assert "security" in result["skipped"][weak]
    assert {path.name for path in (tmp_path / "bundles").iterdir()} == {agree, ignored}


@pytest.mark.parametrize(
    "level", [EvidenceLevel.LIMITED, EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE]
)
def test_export_labels_only_proven_evidence(tmp_path: Path, level: EvidenceLevel) -> None:
    store = LedgerStore(tmp_path / "ledger")
    base = get_track("product")
    cycles, size = base.baseline_prover_cycles // 2, base.baseline_proof_bytes

    def sign(
        r: VerificationReceipt, p: ProblemSpec, a: Attempt, **options: Any
    ) -> VerificationReceipt:
        high = r.model_copy(update={"evidence_level": level})
        return sign_receipt(high, p, a, hostile=(REJECT_CMD,), **options)

    def moved(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return sign(r, p, a.model_copy(update={"patch_diff": "another patch"}))

    def weaker(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        verifier = p.verifier.model_copy(update={"command": ("true",)})
        return sign(r, p.model_copy(update={"verifier": verifier}), a)

    def legacy(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return sign(r, p, a, legacy=True)

    def tampered(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return seal(sign(r, p, a).model_copy(update={"signature_hex": "1" * 128}))

    def unsigned(r: VerificationReceipt, _p: ProblemSpec, _a: Attempt) -> VerificationReceipt:
        return r.model_copy(update={"evidence_level": level})

    def relabelled(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return seal(sign_receipt(r, p, a, hostile=()).model_copy(update={"evidence_level": level}))

    def add(
        label: str,
        edit: Callable[[VerificationReceipt, ProblemSpec, Attempt], VerificationReceipt],
    ) -> str:
        return _record(store, "product", label, cycles, size, edit=edit)

    good = add("good", sign)
    unproven = {add("legacy", legacy), add("tampered", tampered)}
    plain = add("unsigned", unsigned)
    if level is not EvidenceLevel.LIMITED:
        unproven |= {plain, add("relabelled", relabelled)}
    foreign = {add("moved", moved), add("weaker", weaker)}

    result = runner.export_bundles(tmp_path / "ledger", tmp_path / "bundles", "product")
    exported = {Path(item).name for item in result["exported"]}
    assert exported == {good} | ({plain} - unproven)
    assert set(result["skipped"]) == unproven | foreign
    assert all("accepted Firecracker Witness" in result["skipped"][name] for name in unproven)
    assert all("another patch" in result["skipped"][name] for name in foreign)
    bundle = json.loads((tmp_path / "bundles" / good / "bundle.json").read_text())
    assert bundle["evidence_level"] == level.name


def test_only_eligible_replicates_can_refuse_an_export(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path / "ledger")
    base = get_track("product")
    cycles, size = base.baseline_prover_cycles // 2, base.baseline_proof_bytes
    high = {"evidence_level": EvidenceLevel.VERIFIED_ORACLE}

    def sign(
        r: VerificationReceipt, p: ProblemSpec, a: Attempt, **options: Any
    ) -> VerificationReceipt:
        return sign_receipt(r.model_copy(update=high), p, a, hostile=(REJECT_CMD,), **options)

    def patch(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return sign(r, p, a.model_copy(update={"patch_diff": "another patch"}))

    def command(
        r: VerificationReceipt, p: ProblemSpec, a: Attempt, **options: Any
    ) -> VerificationReceipt:
        verifier = p.verifier.model_copy(update={"command": ("true",)})
        return sign(r, p.model_copy(update={"verifier": verifier}), a, **options)

    def legacy_command(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return command(r, p, a, legacy=True)

    def unsigned_command(
        r: VerificationReceipt, _p: ProblemSpec, _a: Attempt
    ) -> VerificationReceipt:
        return r.model_copy(update={"command_sha256": "0" * 64})

    def pair(
        label: str,
        edit: Callable[[VerificationReceipt, ProblemSpec, Attempt], VerificationReceipt],
        accepted: bool = True,
    ) -> str:
        first = _record(store, "product", label, cycles, size, edit=sign)
        second = _record(
            store, "product", label, cycles, size, replicate=1, accepted=accepted, edit=edit
        )
        assert first == second and len(store.list_receipts(attempt_id=first)) == 2
        return first

    exported = {
        pair("unaccepted", unsigned_command, accepted=False),
        pair("unproven", legacy_command),
    }
    refused = {
        pair("patch", patch),
        pair("command", command),
        pair("unsigned", unsigned_command),
    }
    result = runner.export_bundles(tmp_path / "ledger", tmp_path / "bundles", "product")
    assert {Path(item).name for item in result["exported"]} == exported
    assert set(result["skipped"]) == refused
    assert all("another patch" in result["skipped"][name] for name in refused)
    for name in exported:
        kept = json.loads((tmp_path / "bundles" / name / "receipt.json").read_text())
        assert kept["stdout_sha256"] == "0" * 64  # The valid first replicate.


def test_export_only_needs_a_ledger(tmp_path: Path) -> None:
    assert runner.main(["--export-only", "--out-dir", str(tmp_path)]) == 2


# Checker -------------------------------------------------------------------


def _write(path: Path, data: str | bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    path.chmod(mode)


def _mock_rootfs(root: Path) -> Any:
    """Small rootfs that satisfies every static check, plus the pins that match it."""
    repo = root / "srv/commit-benchmark"
    package = repo / ".lake/packages/mathlib"
    toolchain = root / "srv/golf/.elan/toolchains/leanprover--lean4---v4.35.0"
    manifest = {"packages": [{"name": "mathlib", "rev": PACKAGE_REV}]}
    sources = {
        "lean-toolchain": "leanprover/lean4:v4.35.0\n",
        "lake-manifest.json": json.dumps(manifest),
        "CommitGolf.lean": "import CommitGolf.Parameters\n",
        "CommitGolf/Parameters.lean": "import Mathlib.Data.Foo\nnamespace CommitGolf\n",
        "CommitGolfTests.lean": "import CommitGolf\n",
        "verifier/verify.py": "# verify\n",
    }
    for rel, text in sources.items():
        _write(repo / rel, text)
    _write(repo / ".git/HEAD", PINNED_BASE_SHA + "\n")
    for track in list_tracks():
        for name in ("Solution.lean", "claim.json", "programs.json"):
            _write(repo / track.submission_dir / name, "x\n")
    build = ".lake/build/lib/lean"
    for rel in ("CommitGolf", "CommitGolf/Parameters", "CommitGolfTests"):
        _write(repo / build / f"{rel}.olean", "olean")
    _write(package / ".git/HEAD", PACKAGE_REV + "\n")
    _write(package / "Mathlib/Data/Foo.lean", "module\n\npublic import Init.Data\n\ndef a := 1\n")
    _write(package / build / "Mathlib/Data/Foo.olean", "olean")

    _write(
        toolchain / "include/lean/version.h",
        "#define LEAN_VERSION_MAJOR 4\n#define LEAN_VERSION_MINOR 35\n"
        "#define LEAN_VERSION_PATCH 0\n#define LEAN_VERSION_IS_RELEASE 1\n",
    )
    _write(toolchain / "lib/lean/Init/Data.olean", "olean")
    for path in (toolchain / "bin/lean", toolchain / "bin/lake", root / "srv/golf/.elan/bin/lake"):
        _write(path, ELF, 0o755)

    tools = repo / "verifier/.tools"
    guest_tools = "/srv/commit-benchmark/verifier/.tools"
    binaries = {
        "COMPARATOR_BIN": "comparator/.lake/build/bin/comparator",
        "COMPARATOR_LEAN4EXPORT": (
            "comparator/.lake/packages/lean4export/.lake/build/bin/lean4export"
        ),
        "COMPARATOR_LANDRUN": "landrun/landrun",
    }
    for rel in binaries.values():
        _write(tools / rel, ELF, 0o755)
    _write(
        tools / "env.sh",
        "".join(f'export {name}="{guest_tools}/{rel}"\n' for name, rel in binaries.items()),
    )
    _write(tools / "comparator/lean-toolchain", sources["lean-toolchain"])
    _write(tools / "comparator/.git/HEAD", checker.COMPARATOR_REV + "\n")
    _write(tools / "landrun/.git/HEAD", checker.LANDRUN_REV + "\n")

    _write(root / "etc/passwd", "golf:x:1000:1000::/srv/golf:/bin/bash\n")
    _write(
        root / "var/lib/dpkg/status",
        "Package: systemd\nStatus: install ok installed\nVersion: 259.1-1ubuntu1\n",
    )
    _write(root / "usr/bin/python3.14", ELF, 0o755)
    (root / "usr/bin/python3").symlink_to("python3.14")
    (root / "usr/sbin").mkdir(parents=True)
    # Absolute link: it must resolve inside the rootfs, not on the host.
    (root / "sbin").symlink_to("/usr/sbin")
    for guest_path, source, needs_exec in checker.RUNTIME_FILES:
        real = guest_path.replace("/sbin/", "/usr/sbin/")
        _write(root / real.lstrip("/"), source.read_bytes(), 0o755 if needs_exec else 0o644)
    (root / "work").mkdir()
    (root / "srv/commit-benchmark-stage").mkdir()
    _write(root / "srv/swarmlab-verifier/verify_wrapper.py", WRAPPER, 0o555)
    return checker.Pins(
        wrapper_sha256=hashlib.sha256(WRAPPER).hexdigest(),
        wrapper_uid=os.getuid(),
        runtime_uid=os.getuid(),
        blobs={
            rel: hashlib.sha1(b"blob %d\0" % len(text.encode()) + text.encode()).hexdigest()
            for rel, text in sources.items()
        },
    )


def _failed(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {check["name"]: check for check in report["checks"] if check["status"] == "fail"}


def test_complete_rootfs_is_ready(tmp_path: Path) -> None:
    pins = _mock_rootfs(tmp_path)
    report = checker.build_report(tmp_path, pins=pins)
    assert _failed(report) == {}
    assert report["ready"] is True and report["target_kind"] == "rootfs_directory"
    assert report == checker.build_report(tmp_path, pins=pins)
    assert report["not_checked"]


REPO = "srv/commit-benchmark"
MATHLIB = f"{REPO}/.lake/packages/mathlib"


@pytest.mark.parametrize(
    ("path", "content", "expected"),
    [
        (f"{REPO}/.git/HEAD", "b" * 40, "base_sha"),
        (f"{REPO}/verifier/verify.py", "# changed\n", "trusted_sources"),
        (f"{REPO}/verifier/extra.py", "x", "trusted_sources"),
        (f"{REPO}/submission/claim.json", None, "trusted_sources"),
        ("srv/golf/.elan/bin/lake", None, "lean_toolchain"),
        (f"{REPO}/verifier/.tools/comparator/.git/HEAD", "b" * 40, "comparator"),
        (f"{REPO}/verifier/.tools/landrun/landrun", None, "landrun"),
        (f"{REPO}/verifier/.tools/landrun/landrun", "#!/bin/sh\n", "landrun"),
        (f"{MATHLIB}/.git/HEAD", "b" * 40, "lake_packages"),
        (f"{MATHLIB}/.lake/build/lib/lean/Mathlib/Data/Foo.olean", None, "offline_olean_cache"),
        ("etc/passwd", "golf:x:1001:1001::/srv/golf:/bin/bash\n", "judge_user"),
        ("srv/swarmlab-verifier/verify_wrapper.py", None, "locked_wrapper"),
        ("var/lib/dpkg/status", "Package: systemd\nVersion: 255.4\n", "guest_system"),
        ("usr/sbin/swarm-guest-init", None, "guest_runtime"),
        ("usr/local/bin/swarm-vsock-agent", None, "guest_runtime"),
        ("usr/local/bin/swarm-vsock-agent", "#!/bin/sh\n", "guest_runtime"),
        ("etc/swarmlab-guest.env", "HOME=/root\n", "guest_runtime"),
        ("srv/golf/.netrc", "x", "no_credentials"),
        ("etc/environment", "GH_TOKEN=x\n", "no_credentials"),
    ],
)
def test_each_defect_is_named_with_a_fix(
    path: str, content: str | None, expected: str, tmp_path: Path
) -> None:
    pins = _mock_rootfs(tmp_path)
    target = tmp_path / path
    if content is None:
        target.unlink()
    else:
        _write(target, content, 0o755)
    report = checker.build_report(tmp_path, pins=pins)
    failed = _failed(report)
    assert list(failed) == [expected]
    assert failed[expected]["remediation"] and failed[expected]["missing"]
    assert report["ready"] is False
    assert report["remediation"][0].startswith(f"{expected}: ")


@pytest.mark.parametrize(
    ("path", "check"),
    [
        ("usr/sbin/swarm-guest-init", "guest_runtime"),
        ("usr/local/bin/swarm-vsock-agent", "guest_runtime"),
        ("usr/bin/python3.14", "guest_system"),
    ],
)
def test_guest_programs_must_be_executable(path: str, check: str, tmp_path: Path) -> None:
    pins = _mock_rootfs(tmp_path)
    (tmp_path / path).chmod(0o644)
    failed = _failed(checker.build_report(tmp_path, pins=pins))
    assert list(failed) == [check]
    assert "not executable" in failed[check]["detail"]


@pytest.mark.parametrize(
    ("status", "ready"),
    [
        ("Status: install ok installed\n", True),
        ("Status: hold ok installed\n", True),
        ("Status: deinstall ok config-files\n", False),
        ("Status: install ok unpacked\n", False),
        ("Status: install ok half-configured\n", False),
        ("Status: install reinstreq installed\n", False),
        ("", False),
    ],
)
def test_systemd_must_be_installed(status: str, ready: bool, tmp_path: Path) -> None:
    pins = _mock_rootfs(tmp_path)
    # The status of a neighboring package must not count for systemd.
    other = "Package: {}\nStatus: install ok installed\nVersion: 259.1\n"
    _write(
        tmp_path / "var/lib/dpkg/status",
        f"{other.format('libsystemd0')}\nPackage: systemd\n{status}Version: 259.1-1ubuntu1\n\n"
        f"{other.format('systemd-sysv')}",
    )
    failed = _failed(checker.build_report(tmp_path, pins=pins))
    assert list(failed) == ([] if ready else ["guest_system"])


@pytest.mark.parametrize(
    "char", ["\x00", "\x01", "\t", "\n", "\r", "\x7f", "\x85", "\u2028", '"', "\\"]
)
def test_image_paths_with_control_characters_are_not_quotable(char: str) -> None:
    quotable = checker.ImageTree._quotable
    assert not quotable(f"/srv/a{char}b")
    assert quotable("/srv/a b-é.olean")


def test_empty_rootfs_and_real_pins_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "srv").mkdir()
    assert checker.main([str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert "checkout" in _failed(report)
    assert report["pinned_base_sha"] == PINNED_BASE_SHA
    assert checker.main([str(tmp_path / "absent")]) == 2


def test_plain_checkout_skips_guest_checks(tmp_path: Path) -> None:
    _write(tmp_path / "lean-toolchain", "leanprover/lean4:v4.14.0\n")
    report = checker.build_report(tmp_path, elan_home=tmp_path / "elan")
    assert report["target_kind"] == "checkout"
    assert {"base_sha", "lean_toolchain", "comparator", "landrun"} <= set(_failed(report))
    assert "judge_user" not in _failed(report)


def test_parse_imports_reads_only_the_header() -> None:
    source = (
        "/- a /- nested -/ import No -/\nmodule\n-- import No\npublic import A.B\n"
        "import all C\npublic meta import D\n/-! doc -/\ndef x := 1\nimport Late\n"
    )
    assert checker.parse_imports(source) == ("A.B", "C", "D")


@pytest.mark.slow
def test_ext4_image_matches_directory_result(tmp_path: Path) -> None:
    mke2fs = shutil.which("mke2fs", path=E2FS_PATH)
    if mke2fs is None or shutil.which("debugfs", path=E2FS_PATH) is None:
        pytest.skip("e2fsprogs is not installed")
    root, image = tmp_path / "root", tmp_path / "rootfs.ext4"
    root.mkdir()
    pins = _mock_rootfs(root)

    def bake() -> dict[str, Any]:
        image.unlink(missing_ok=True)
        subprocess.run(
            [mke2fs, "-q", "-t", "ext4", "-d", str(root), str(image), "16M"],
            check=True,
            capture_output=True,
        )
        return checker.build_report(image, pins=pins)

    report = bake()
    assert _failed(report) == {}
    assert report["target_kind"] == "rootfs_image"
    digest = checker.build_report(image, pins=pins, expected_image_sha256="0" * 64)
    assert list(_failed(digest)) == ["image_sha256"]

    (root / MATHLIB / ".lake/build/lib/lean/Mathlib/Data/Foo.olean").unlink()
    assert list(_failed(bake())) == ["offline_olean_cache"]


def test_non_image_file_is_refused(tmp_path: Path) -> None:
    _write(tmp_path / "x.ext4", "junk")
    assert checker.main([str(tmp_path / "x.ext4")]) == 2
