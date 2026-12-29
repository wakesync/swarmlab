"""Tests for the read-only static frontier explorer export (Wave 3E)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, cast

import pytest

import swarmlab.dashboard.static_export as static_export_mod
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_attempt_id,
    compute_frontier,
    compute_receipt_id,
)
from swarmlab.dashboard import (
    StaticExportError,
    StaticExportLeakError,
    build_frontier_payload,
    export_static_frontier,
    scan_export_for_leaks,
    verify_static_bundle,
)
from witness_signing import REJECT_CMD, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
BASE = "a1b2c3d4e5f6"
DIGEST = "0" * 64
ENV = "env-digest-0000000000"
CLAUDE = ModelInfo(family="claude", model_name="opus-x", inference_mode="api")
GPT = ModelInfo(family="gpt", model_name="gpt-x", inference_mode="api")
LOCAL = ModelInfo(family="qwen", model_name="qwen-local", inference_mode="local_gpu")
# Built by concatenation so repository hygiene lint never sees a literal.
FAKE_HOME_PATH = "/" + "home" + "/" + "alice" + "/secret.txt"
FAKE_API_KEY = "s" + "k-" + "ant-" + "abcdefghijklmnop"


class _CliModule(Protocol):
    main: Callable[[list[str] | None], int]


def _load_cli() -> _CliModule:
    name = "swarmlab_test_build_frontier_site"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_CliModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "build_frontier_site.py")
    assert spec is not None and spec.loader is not None
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return cast(_CliModule, mod)


def _problem(pid: str, direction: MetricDirection, baseline: float | None) -> ProblemSpec:
    return ProblemSpec(
        problem_id=pid,
        title=f"Problem {pid}",
        description=f"Synthetic {direction.value} problem",
        repo_url="https://example.invalid/repo.git",
        base_sha=BASE,
        allowed_paths=("src/",),
        verifier=VerifierSpec(
            command=("python", "verify.py"), metric_key="score", direction=direction
        ),
        baseline_metric=baseline,
        tags=("synthetic", direction.value),
    )


def _attempt(
    pid: str,
    contributor: str,
    model: ModelInfo,
    minute: int,
    hypothesis: str,
    parent: str | None = None,
) -> Attempt:
    draft = Attempt(
        attempt_id="x" * 16,
        problem_id=pid,
        parent_attempt_id=parent,
        base_sha=BASE,
        contributor_id=contributor,
        model=model,
        hypothesis=hypothesis,
        patch_diff=f"--- a/src/m.py\n+++ b/src/m.py\n@@\n+# {contributor} {minute}\n",
        changed_paths=("src/m.py",),
        created_at=T0 + timedelta(minutes=minute),
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _receipt(
    attempt: Attempt,
    verdict: Verdict,
    minute: int,
    *,
    metric: float | None = None,
    sandbox: SandboxKind = SandboxKind.DOCKER,
    accepted: bool = False,
    failure: str | None = None,
) -> VerificationReceipt:
    if verdict is not Verdict.PASS:
        level = EvidenceLevel.UNTESTED
    elif accepted:
        level = EvidenceLevel.VERIFIED_ORACLE
    else:
        level = EvidenceLevel.LIMITED
    draft = VerificationReceipt(
        receipt_id="x" * 16,
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        verdict=verdict,
        metric_value=metric,
        metrics={"score": metric} if metric is not None else {},
        evidence_level=level,
        sandbox_kind=sandbox,
        security_acceptance=accepted,
        allow_unsandboxed_reason="trusted local CI fixture"
        if sandbox is SandboxKind.LOCAL_PROCESS
        else None,
        stdout_sha256=DIGEST,
        stderr_sha256=DIGEST,
        duration_seconds=1.5 + minute / 10,
        environment_digest=ENV,
        replayed_from_base_sha=BASE,
        verified_at=T0 + timedelta(minutes=minute + 1),
        failure_reason=failure,
    )
    if level is EvidenceLevel.VERIFIED_ORACLE:
        return _signed(draft, attempt)
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _signed(draft: VerificationReceipt, attempt: Attempt) -> VerificationReceipt:
    """E4 needs a signed hostile proof. Every problem here has the same command."""
    problem = _problem(attempt.problem_id, MetricDirection.MINIMIZE, None)
    return sign_receipt(draft, problem, attempt, hostile=(REJECT_CMD,))


FC = SandboxKind.OPENSWARM_FIRECRACKER


def build_ledger(root: Path, *, hypothesis_override: str | None = None) -> LedgerStore:
    store = LedgerStore(root)
    mini = _problem("latency-min", MetricDirection.MINIMIZE, 100.0)
    maxi = _problem("score-max", MetricDirection.MAXIMIZE, None)
    store.save_problem(mini)
    store.save_problem(maxi)

    a1 = _attempt(mini.problem_id, "alice", CLAUDE, 1, hypothesis_override or "cache the parser")
    a2 = _attempt(mini.problem_id, "bob", GPT, 2, "vectorize hot loop", parent=a1.attempt_id)
    a3 = _attempt(mini.problem_id, "mallory", GPT, 3, "copy of bob's patch")
    a4 = _attempt(mini.problem_id, "carol", LOCAL, 4, "unsandboxed tweak")
    a5 = _attempt(mini.problem_id, "dave", CLAUDE, 5, "edit the verifier")
    a6 = _attempt(mini.problem_id, "erin", CLAUDE, 6, "vacuous proof")
    a7 = _attempt(mini.problem_id, "bob", GPT, 7, "huge unroll")
    a8 = _attempt(mini.problem_id, "carol", LOCAL, 8, "segfaulting build")
    a9 = _attempt(mini.problem_id, "alice", CLAUDE, 9, "regression attempt")
    receipts = [
        _receipt(a1, Verdict.PASS, 1, metric=90.0, sandbox=FC, accepted=True),
        _receipt(a2, Verdict.PASS, 2, metric=80.0, sandbox=SandboxKind.DOCKER),
        _receipt(a3, Verdict.PASS, 3, metric=80.0, sandbox=FC, accepted=True),
        _receipt(a4, Verdict.PASS, 4, metric=70.0, sandbox=SandboxKind.LOCAL_PROCESS),
        _receipt(a5, Verdict.REJECTED_HOSTILE, 5, sandbox=FC, failure="touched frozen path"),
        _receipt(a6, Verdict.REJECTED_VACUOUS, 6, sandbox=FC, failure="hostile mutant admitted"),
        _receipt(a7, Verdict.TIMEOUT, 7, sandbox=FC, failure="exceeded 300s"),
        _receipt(a8, Verdict.ERROR, 8, sandbox=SandboxKind.DOCKER, failure="build crashed"),
        _receipt(a9, Verdict.FAIL, 9, sandbox=FC, failure="tests failed"),
    ]
    b1 = _attempt(maxi.problem_id, "alice", CLAUDE, 10, "seed solution")
    b2 = _attempt(maxi.problem_id, "bob", GPT, 11, "better heuristic")
    b3 = _attempt(maxi.problem_id, "frank", GPT, 12, "docker-only improvement")
    receipts += [
        _receipt(b1, Verdict.PASS, 10, metric=0.5, sandbox=FC, accepted=True),
        _receipt(b2, Verdict.PASS, 11, metric=0.75, sandbox=FC, accepted=True),
        _receipt(b3, Verdict.PASS, 12, metric=0.9, sandbox=SandboxKind.DOCKER),
    ]
    for attempt in (a1, a2, a3, a4, a5, a6, a7, a8, a9, b1, b2, b3):
        store.save_attempt(attempt)
    for receipt in receipts:
        store.save_receipt(receipt)
    return store


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    root = tmp_path / "ledger"
    build_ledger(root)
    return root


def _tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _problem_payload(payload: dict[str, Any], pid: str) -> dict[str, Any]:
    return next(p for p in payload["problems"] if p["problem_id"] == pid)


def test_export_is_byte_identical(ledger: Path, tmp_path: Path) -> None:
    first = export_static_frontier(ledger, tmp_path / "out1")
    second = export_static_frontier(ledger, tmp_path / "out2")
    tree1, tree2 = _tree(tmp_path / "out1"), _tree(tmp_path / "out2")
    assert tree1 == tree2
    assert set(tree1) == {
        "index.html",
        "styles.css",
        "explorer.js",
        "data/frontier.json",
        "manifest.json",
    }
    assert first.manifest_sha256 == second.manifest_sha256 == tree1["manifest.json"]
    # Rebuild in place is also identical.
    export_static_frontier(ledger, tmp_path / "out1")
    assert _tree(tmp_path / "out1") == tree1
    raw = (tmp_path / "out1" / "data" / "frontier.json").read_text(encoding="utf-8")
    assert raw.endswith("}\n")
    assert raw == json.dumps(json.loads(raw), sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert "patch_diff" not in raw and "+++ b/" not in raw


def test_verify_static_bundle(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_static_frontier(ledger, out)
    assert verify_static_bundle(out) == []
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest["files"]) == [
        "data/frontier.json",
        "explorer.js",
        "index.html",
        "styles.css",
    ]

    css = out / "styles.css"
    css.write_bytes(css.read_bytes() + b"/* tampered */")
    assert any("styles.css" in p for p in verify_static_bundle(out))

    export_static_frontier(ledger, out)
    (out / "explorer.js").unlink()
    assert any("explorer.js: missing" in p for p in verify_static_bundle(out))

    out_extra = tmp_path / "out-extra"
    export_static_frontier(ledger, out_extra)
    (out_extra / "extra.html").write_text("x", encoding="utf-8")
    assert any("unexpected" in p for p in verify_static_bundle(out_extra))

    (out_extra / "manifest.json").unlink()
    assert verify_static_bundle(out_extra) == [
        "manifest.json: missing",
        "extra.html: unexpected file",
    ]


def test_trust_tier_separation(ledger: Path) -> None:
    payload = build_frontier_payload(ledger)
    assert payload["default_trust_tier"] == "all"
    mini = _problem_payload(payload, "latency-min")
    every = mini["tiers"]["all"]
    verified = mini["tiers"]["verified_oracle"]
    assert every["best_metric"] == 70.0
    assert verified["best_metric"] == 80.0
    assert every["passed_attempts"] == 4
    assert verified["passed_attempts"] == 2
    assert all(p["security_acceptance"] for p in verified["points"])
    assert any(not p["security_acceptance"] for p in every["points"])
    assert verified["verified_oracle_passes"] == 2

    maxi = _problem_payload(payload, "score-max")
    assert maxi["direction"] == "maximize"
    assert maxi["tiers"]["all"]["best_metric"] == 0.9
    assert maxi["tiers"]["verified_oracle"]["best_metric"] == 0.75

    strict = build_frontier_payload(ledger, require_security_acceptance=True)
    assert strict["default_trust_tier"] == "verified_oracle"
    assert all(p["default_trust_tier"] == "verified_oracle" for p in strict["problems"])

    scoped = build_frontier_payload(ledger, problem_ids=["score-max"])
    assert [p["problem_id"] for p in scoped["problems"]] == ["score-max"]
    assert scoped["verification"]["problems_checked"] == ["score-max"]


def test_accepted_limited_never_counts_as_verified_oracle(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    problem = _problem("mixed", MetricDirection.MINIMIZE, 100.0)
    attempt = _attempt(problem.problem_id, "alice", GPT, 1, "fast path")
    store.save_problem(problem)
    store.save_attempt(attempt)
    draft = _receipt(attempt, Verdict.PASS, 1, metric=50.0, sandbox=FC, accepted=True)
    limited = draft.model_copy(update={"evidence_level": EvidenceLevel.LIMITED})
    store.save_receipt(limited.model_copy(update={"receipt_id": compute_receipt_id(limited)}))
    store.save_receipt(_receipt(attempt, Verdict.FAIL, 2, sandbox=FC, accepted=True, failure="bad"))

    payload = build_frontier_payload(tmp_path, require_security_acceptance=True)
    view = _problem_payload(payload, problem.problem_id)
    every = view["tiers"]["all"]
    verified = view["tiers"]["verified_oracle"]
    assert every["verified_oracle_passes"] == verified["verified_oracle_passes"] == 0
    assert every["passed_attempts"] == 1 and every["best_metric"] == 50.0
    assert every["points"][0]["is_verified_oracle"] is False
    assert verified["receipts_considered"] == verified["passed_attempts"] == 0
    assert verified["points"] == verified["frontier_history"] == []
    assert verified["best_metric"] == 100.0
    assert view["rows"][0]["marginal_delta"] == 50.0
    for row in view["rows"]:
        assert row["security_acceptance"] is True and row["is_verified_oracle"] is False
        assert row["marginal_delta_verified"] == 0.0

    # A later E4 replay of the same attempt starts from the original baseline.
    oracle = _receipt(attempt, Verdict.PASS, 3, metric=80.0, sandbox=FC, accepted=True)
    store.save_receipt(oracle)
    view = _problem_payload(build_frontier_payload(tmp_path), problem.problem_id)
    verified = view["tiers"]["verified_oracle"]
    assert verified["receipts_considered"] == verified["verified_oracle_passes"] == 1
    assert verified["points"][0]["receipt_id"] == oracle.receipt_id
    assert view["rows"][2]["is_verified_oracle"] is True
    assert [r["marginal_delta_verified"] for r in view["rows"]] == [0.0, 0.0, 20.0]


def test_anti_sybil_credit(ledger: Path) -> None:
    payload = build_frontier_payload(ledger)
    mini = _problem_payload(payload, "latency-min")
    view = mini["tiers"]["all"]
    by_contrib = {c["contributor_id"]: c for c in view["contributors"]}
    mallory = by_contrib["mallory"]
    assert mallory["passed_attempts"] == 1
    assert mallory["frontier_advances"] == 0
    assert mallory["zero_credit_passes"] == 1
    assert mallory["total_marginal_delta"] == 0.0
    copied = next(r for r in mini["rows"] if r["contributor_id"] == "mallory")
    assert copied["marginal_delta"] == 0.0 and copied["frontier_advance"] is False
    assert view["zero_credit_passes"] >= 1

    assert by_contrib["alice"]["total_marginal_delta"] == 10.0
    assert by_contrib["bob"]["total_marginal_delta"] == 10.0
    assert by_contrib["carol"]["total_marginal_delta"] == 10.0

    for tier in ("all", "verified_oracle"):
        tv = mini["tiers"][tier]
        contrib_sum = math.fsum(c["total_marginal_delta"] for c in tv["contributors"])
        family_sum = math.fsum(f["total_marginal_delta"] for f in tv["model_families"])
        assert math.isclose(contrib_sum, family_sum)
        assert math.isclose(contrib_sum, tv["total_marginal_delta"])
        assert sum(f["total_attempts"] for f in tv["model_families"]) == tv["total_attempts"]
        assert sum(f["passed_attempts"] for f in tv["model_families"]) == tv["passed_attempts"]
    families = {f["model_family"]: f for f in view["model_families"]}
    assert families["gpt"]["zero_credit_passes"] == 1
    assert families["gpt"]["contributors"] == 2

    # MAXIMIZE without a baseline: the first pass sets best and earns no credit.
    maxi = _problem_payload(payload, "score-max")["tiers"]["all"]
    maxi_credit = {c["contributor_id"]: c for c in maxi["contributors"]}
    assert maxi_credit["alice"]["zero_credit_passes"] == 1
    assert math.isclose(maxi_credit["bob"]["total_marginal_delta"], 0.25)


def test_negative_results_surfaced(ledger: Path) -> None:
    payload = build_frontier_payload(ledger)
    mini = _problem_payload(payload, "latency-min")
    counts = mini["verdict_counts"]
    for verdict in ("fail", "rejected_vacuous", "rejected_hostile", "timeout", "error"):
        assert counts[verdict] == 1
        assert any(r["verdict"] == verdict for r in mini["rows"])
        assert any(n["verdict"] == verdict for n in mini["negative_results"])
    assert counts["pass"] == 4
    assert len(mini["negative_results"]) == 5
    assert payload["global"]["verdict_counts"]["pass"] == 7
    assert payload["global"]["negative_results"] == 5
    row = next(r for r in mini["rows"] if r["verdict"] == "timeout")
    assert row["failure_reason"] == "exceeded 300s"
    assert row["evidence_level"] == 0 and row["evidence_name"] == "UNTESTED"
    required = {
        "receipt_id",
        "attempt_id",
        "parent_attempt_id",
        "contributor_id",
        "model_family",
        "model_name",
        "inference_mode",
        "verdict",
        "metric_value",
        "marginal_delta",
        "evidence_level",
        "evidence_name",
        "sandbox_kind",
        "security_acceptance",
        "verified_at",
        "duration_seconds",
        "failure_reason",
        "changed_paths",
        "hypothesis",
    }
    assert all(required <= set(r) for r in mini["rows"])
    assert any(r["parent_attempt_id"] for r in mini["rows"])
    assert all(r["verified_at"].endswith("Z") for r in mini["rows"])
    v = payload["verification"]
    assert v["invariants_ok"] is True and v["determinism_verified"] is True
    assert v["attempts_checked"] == 12 and v["receipts_checked"] == 12


def test_huge_hypothesis_is_truncated(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    build_ledger(root, hypothesis_override="h" * 10000)
    mini = _problem_payload(build_frontier_payload(root), "latency-min")
    row = next(r for r in mini["rows"] if r["contributor_id"] == "alice" and r["verdict"] == "pass")
    assert len(row["hypothesis"]) <= 2000
    assert row["hypothesis"].endswith("[truncated]")


def test_tampered_ledger_fails_closed(ledger: Path, tmp_path: Path) -> None:
    receipt_file = sorted((ledger / "receipts").glob("*.json"))[0]
    data = json.loads(receipt_file.read_text(encoding="utf-8"))
    data["duration_seconds"] = 999.0
    data["failure_reason"] = "edited after the fact"
    receipt_file.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(StaticExportError):
        export_static_frontier(ledger, out)
    assert not out.exists()
    assert not any(p.name.startswith(".out") for p in tmp_path.iterdir())


def test_missing_ledger_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(StaticExportError):
        export_static_frontier(tmp_path / "nope", tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("secret", [FAKE_HOME_PATH, FAKE_API_KEY])
def test_leak_fails_closed(tmp_path: Path, secret: str) -> None:
    root = tmp_path / "ledger"
    build_ledger(root, hypothesis_override=f"see {secret} for details")
    out = tmp_path / "out"
    with pytest.raises(StaticExportLeakError) as info:
        export_static_frontier(root, out)
    assert secret not in str(info.value)
    assert not out.exists()


def test_scan_export_for_leaks_patterns() -> None:
    assert scan_export_for_leaks("all clear, src/m.py changed") == []
    hits = [
        "/" + "Users" + "/bob/.ssh/id",
        "/" + "root/.bashrc",
        "g" + "hp_" + "A" * 36,
        "AK" + "IA" + "ABCDEFGHIJKLMNOP",
        "xo" + "xb-" + "1234",
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        "Authorization: Bear" + "er abcdefghijklmnop",
    ]
    for text in hits:
        found = scan_export_for_leaks("ok\n" + text, source="x")
        assert found and found[0].startswith("x:2:")
    # URLs that merely contain a path segment named root or home are not host paths.
    assert scan_export_for_leaks("https://example.invalid" + "/root/" + "x") == []


def test_static_ui_hygiene(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_static_frontier(ledger, out, title="Lab <Frontier> & Co")
    html = (out / "index.html").read_text(encoding="utf-8")
    css = (out / "styles.css").read_text(encoding="utf-8")
    js = (out / "explorer.js").read_text(encoding="utf-8")
    assert html.strip() and css.strip() and js.strip()
    assert "<title>Lab &lt;Frontier&gt; &amp; Co</title>" in html
    assert "__SWARMLAB_TITLE__" not in html
    for tag in re.findall(r"<(?:script|link)\b[^>]*>", html):
        assert "http://" not in tag and "https://" not in tag
    assert 'src="./explorer.js?v=' in html and 'href="./styles.css"' in html
    assert "@import" not in css and "url(http" not in css
    assert "./data/frontier.json" in js
    for banned in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "Function(",
        "javascript:",
    ):
        assert banned not in js
    assert js.count("{") == js.count("}") and js.count("(") == js.count(")")
    assert css.count("{") == css.count("}")
    assert "\u2014" not in html + css + js


def test_cli_smoke(ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli = _load_cli()
    out = tmp_path / "site"
    code = cli.main(["--ledger", str(ledger), "--out", str(out), "--verify", "--json"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["bundle_verified"] is True
    assert summary["problems"] == ["latency-min", "score-max"]
    assert (
        summary["manifest_sha256"]
        == hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
    )

    code = cli.main(
        [
            "--ledger",
            str(ledger),
            "--out",
            str(out),
            "--require-security-acceptance",
            "--problem",
            "score-max",
            "--json",
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["default_trust_tier"] == "verified_oracle"
    assert summary["problems"] == ["score-max"]

    leaky = tmp_path / "leaky"
    build_ledger(leaky, hypothesis_override="key " + FAKE_API_KEY)
    assert cli.main(["--ledger", str(leaky), "--out", str(tmp_path / "s2")]) == 3

    receipt_file = sorted((ledger / "receipts").glob("*.json"))[0]
    data = json.loads(receipt_file.read_text(encoding="utf-8"))
    data["failure_reason"] = "tampered"
    receipt_file.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    assert cli.main(["--ledger", str(ledger), "--out", str(tmp_path / "s3")]) == 2
    assert not (tmp_path / "s3").exists()


# ---------------------------------------------------------------------------
# Cross-family review fixes (PR #22): publish safety, bundle confinement,
# canonical receipt ordering, leak scanner coverage, UI tier consistency.
# ---------------------------------------------------------------------------

FAKE_USERS_PATH = "/" + "Users" + "/alice/notes.txt"
FAKE_HOME_DIR = "/" + "home" + "/alice"


def _hidden_siblings(parent: Path, name: str) -> list[str]:
    return sorted(p.name for p in parent.iterdir() if p.name.startswith(f".{name}."))


def test_refuses_foreign_dir_with_arbitrary_manifest(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    out.mkdir()
    (out / "manifest.json").write_text('{"name": "someone else"}\n', encoding="utf-8")
    (out / "important.txt").write_text("keep me", encoding="utf-8")
    before = _tree(out)
    with pytest.raises(StaticExportError, match="not a clean swarmlab frontier bundle"):
        export_static_frontier(ledger, out)
    assert _tree(out) == before
    assert _hidden_siblings(tmp_path, "site") == []

    # A valid exporter manifest does not authorize deleting foreign extra files either.
    clean = tmp_path / "clean"
    export_static_frontier(ledger, clean)
    (clean / "notes.txt").write_text("user data", encoding="utf-8")
    snapshot = _tree(clean)
    with pytest.raises(StaticExportError, match="unexpected file"):
        export_static_frontier(ledger, clean)
    assert _tree(clean) == snapshot


def test_empty_output_dir_is_replaced_with_web_modes(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    out.mkdir(mode=0o700)
    export_static_frontier(ledger, out)
    assert verify_static_bundle(out) == []
    assert out.stat().st_mode & 0o777 == 0o755
    assert (out / "data").stat().st_mode & 0o777 == 0o755
    for rel in ("index.html", "styles.css", "explorer.js", "data/frontier.json", "manifest.json"):
        assert (out / rel).stat().st_mode & 0o777 == 0o644
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bundle_kind"] == "swarmlab.frontier_static_explorer"


def test_refuses_symlinked_output_or_manifest(ledger: Path, tmp_path: Path) -> None:
    real = tmp_path / "real"
    export_static_frontier(ledger, real)
    good = _tree(real)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(StaticExportError, match="symlink"):
        export_static_frontier(ledger, link)
    assert link.is_symlink() and _tree(real) == good
    assert verify_static_bundle(link) == ["bundle directory is a symlink"]

    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_bytes((real / "manifest.json").read_bytes())
    (real / "manifest.json").unlink()
    (real / "manifest.json").symlink_to(elsewhere)
    with pytest.raises(StaticExportError, match="symlink"):
        export_static_frontier(ledger, real)
    assert (real / "manifest.json").is_symlink()
    problems = verify_static_bundle(real)
    assert "manifest.json: is a symlink" in problems


def test_refuses_ledger_output_overlap(ledger: Path, tmp_path: Path) -> None:
    receipts_before = _tree(ledger)
    for out in (ledger, ledger / "site", tmp_path):
        with pytest.raises(StaticExportError, match="overlap"):
            export_static_frontier(ledger, out)
    assert _tree(ledger) == receipts_before
    assert not (ledger / "site").exists()


def test_publish_exchange_failure_preserves_previous_release(
    ledger: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "site"
    export_static_frontier(ledger, out)
    previous = _tree(out)
    observed_present_during_fail: list[bool] = []

    def flaky_exchange(first: Path, second: Path) -> None:
        observed_present_during_fail.append(second.exists())
        raise OSError(28, "simulated publish failure")

    monkeypatch.setattr(static_export_mod, "_atomic_exchange", flaky_exchange)
    with pytest.raises(StaticExportError, match="failed to publish"):
        export_static_frontier(ledger, out, title="New Title")
    monkeypatch.undo()
    assert observed_present_during_fail == [True]
    assert _tree(out) == previous
    assert verify_static_bundle(out) == []
    assert _hidden_siblings(tmp_path, "site") == []


def test_atomic_publish_never_exposes_absent_output_to_concurrent_readers(
    ledger: Path, tmp_path: Path
) -> None:
    out = tmp_path / "site"
    initial = export_static_frontier(ledger, out, title="Release 0")
    initial_ino = os.lstat(out).st_ino
    started = threading.Event()
    stop = threading.Event()
    errors: list[str] = []
    seen_inodes: set[int] = set()
    lookups = 0

    def reader() -> None:
        nonlocal lookups
        while not stop.is_set():
            try:
                st = os.lstat(out)
            except OSError as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                started.set()
                return
            if not stat.S_ISDIR(st.st_mode):
                errors.append(f"output path not a directory: {oct(st.st_mode)}")
                started.set()
                return
            seen_inodes.add(st.st_ino)
            lookups += 1
            started.set()

    worker = threading.Thread(target=reader, daemon=True)
    worker.start()
    last = initial
    prev_ino = initial_ino
    published_inodes: set[int] = {initial_ino}
    try:
        assert started.wait(timeout=5.0)
        for i in range(1, 13):
            last = export_static_frontier(ledger, out, title=f"Release {i}")
            current_ino = os.lstat(out).st_ino
            assert current_ino != prev_ino
            published_inodes.add(current_ino)
            prev_ino = current_ino
    finally:
        stop.set()
        worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert errors == []
    assert lookups > 0
    assert seen_inodes <= published_inodes
    assert len(seen_inodes) >= 2
    assert verify_static_bundle(out) == []
    assert _hidden_siblings(tmp_path, "site") == []
    assert hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest() == last.manifest_sha256


def test_unsupported_platform_atomic_rename_fails_closed(
    ledger: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "existing"
    export_static_frontier(ledger, existing, title="Before")
    previous = _tree(existing)
    fresh = tmp_path / "fresh"

    monkeypatch.setattr(static_export_mod.sys, "platform", "freebsd14")
    with pytest.raises(StaticExportError, match="failed to publish"):
        export_static_frontier(ledger, fresh, title="New")
    with pytest.raises(StaticExportError, match="failed to publish"):
        export_static_frontier(ledger, existing, title="After")
    monkeypatch.undo()

    assert not os.path.lexists(fresh)
    assert _tree(existing) == previous
    assert verify_static_bundle(existing) == []
    assert _hidden_siblings(tmp_path, "fresh") == []
    assert _hidden_siblings(tmp_path, "existing") == []


def test_incomplete_and_nonregular_trees_rejected_before_reading_assets(
    ledger: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _assert_rejected_and_no_reads(target: Path, expected_fragment: str) -> None:
        opened: list[Path] = []
        real_read = static_export_mod._read_regular_bytes

        def spy_read(path: Path) -> bytes:
            opened.append(path)
            return real_read(path)

        monkeypatch.setattr(static_export_mod, "_read_regular_bytes", spy_read)
        try:
            problems = verify_static_bundle(target)
            assert any(expected_fragment in p for p in problems), problems
            assert opened == [], f"verify opened files despite invalid layout: {opened}"

            with pytest.raises(StaticExportError, match="not a clean swarmlab frontier bundle"):
                export_static_frontier(ledger, target, title="Should Not Overwrite")
            assert opened == [], f"publish opened files despite invalid layout: {opened}"
        finally:
            monkeypatch.undo()
        assert _hidden_siblings(target.parent, target.name) == []

    # 1. Incomplete bundle (valid manifest, missing expected asset).
    missing_asset = tmp_path / "missing-asset"
    export_static_frontier(ledger, missing_asset)
    (missing_asset / "styles.css").unlink()
    before_missing = _tree(missing_asset)
    _assert_rejected_and_no_reads(missing_asset, "styles.css: missing")
    assert _tree(missing_asset) == before_missing

    # 2. Non-regular file (FIFO) at an expected asset path.
    fifo_bundle = tmp_path / "fifo-bundle"
    export_static_frontier(ledger, fifo_bundle)
    (fifo_bundle / "styles.css").unlink()
    os.mkfifo(fifo_bundle / "styles.css")
    manifest_before = (fifo_bundle / "manifest.json").read_bytes()
    _assert_rejected_and_no_reads(fifo_bundle, "styles.css: not a regular file")
    assert (fifo_bundle / "styles.css").is_fifo()
    assert (fifo_bundle / "manifest.json").read_bytes() == manifest_before

    # 3. Directory at an expected regular asset path.
    dir_at_asset = tmp_path / "dir-at-asset"
    export_static_frontier(ledger, dir_at_asset)
    (dir_at_asset / "explorer.js").unlink()
    (dir_at_asset / "explorer.js").mkdir()
    (dir_at_asset / "explorer.js" / "keep.txt").write_text("keep", encoding="utf-8")
    _assert_rejected_and_no_reads(dir_at_asset, "explorer.js: not a regular file")
    assert (dir_at_asset / "explorer.js" / "keep.txt").read_text(encoding="utf-8") == "keep"

    # 4. Regular file at an expected directory path.
    file_at_dir = tmp_path / "file-at-dir"
    export_static_frontier(ledger, file_at_dir)
    (file_at_dir / "data" / "frontier.json").unlink()
    (file_at_dir / "data").rmdir()
    (file_at_dir / "data").write_text("not a dir", encoding="utf-8")
    _assert_rejected_and_no_reads(file_at_dir, "data: not a directory")
    assert (file_at_dir / "data").read_text(encoding="utf-8") == "not a dir"


def test_preflight_lstat_oserror_translates_to_static_export_error(
    ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permission bits")
    locked_parent = tmp_path / "locked"
    locked_parent.mkdir()
    target = locked_parent / "site"
    locked_parent.chmod(0)
    try:
        with pytest.raises(StaticExportError, match="cannot inspect output directory"):
            export_static_frontier(ledger, target)
        cli = _load_cli()
        assert cli.main(["--ledger", str(ledger), "--out", str(target)]) == 2
        assert "export failed: cannot inspect output directory" in capsys.readouterr().err
    finally:
        locked_parent.chmod(0o755)


def test_parent_creation_oserror_is_static_export_error(
    ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(StaticExportError, match="cannot create output parent"):
        export_static_frontier(ledger, blocker / "site")
    cli = _load_cli()
    assert cli.main(["--ledger", str(ledger), "--out", str(blocker / "site")]) == 2
    assert "export failed" in capsys.readouterr().err


def test_verify_rejects_symlink_inside_bundle(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_static_frontier(ledger, out)
    secret = tmp_path / "secret.txt"
    secret.write_text("private", encoding="utf-8")
    (out / "data" / "peek.txt").symlink_to(secret)
    assert "data/peek.txt: symlink inside bundle" in verify_static_bundle(out)

    export_static_frontier(tmp_path / "ledger", tmp_path / "out2")
    css = tmp_path / "out2" / "styles.css"
    target = tmp_path / "styles-copy.css"
    target.write_bytes(css.read_bytes())
    css.unlink()
    css.symlink_to(target)
    problems = verify_static_bundle(tmp_path / "out2")
    assert "styles.css: symlink inside bundle" in problems


def test_verify_rejects_manifest_traversal_and_extra_entries(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_static_frontier(ledger, out)
    secret = tmp_path / "secret"
    secret.write_text("do not read", encoding="utf-8")
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(secret.read_bytes()).hexdigest()
    manifest["files"]["../secret"] = {"bytes": secret.stat().st_size, "sha256": digest}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    problems = verify_static_bundle(out)
    assert "manifest.json: file table does not match the bundle file set" in problems

    del manifest["files"]["../secret"]
    del manifest["files"]["styles.css"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert "manifest.json: file table does not match the bundle file set" in verify_static_bundle(
        out
    )

    manifest = json.loads(json.dumps(manifest))
    manifest["files"]["styles.css"] = {"bytes": 1, "sha256": DIGEST}
    manifest["bundle_kind"] = "something.else"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert "manifest.json: not a swarmlab frontier bundle" in verify_static_bundle(out)


def test_verify_handles_missing_dir_and_unreadable_files(ledger: Path, tmp_path: Path) -> None:
    assert verify_static_bundle(tmp_path / "absent") == ["bundle directory does not exist"]
    plain = tmp_path / "plain.txt"
    plain.write_text("x", encoding="utf-8")
    assert verify_static_bundle(plain) == ["bundle path is not a directory"]

    out = tmp_path / "out"
    export_static_frontier(ledger, out)
    (out / "data" / "frontier.json").unlink()
    assert "data/frontier.json: missing" in verify_static_bundle(out)

    if os.geteuid() == 0:
        pytest.skip("root ignores file permission bits")
    out2 = tmp_path / "out2"
    export_static_frontier(ledger, out2)
    js = out2 / "explorer.js"
    manifest = out2 / "manifest.json"
    js.chmod(0)
    try:
        assert any(p.startswith("explorer.js: unreadable") for p in verify_static_bundle(out2))
    finally:
        js.chmod(0o644)
    manifest.chmod(0)
    try:
        assert verify_static_bundle(out2) == ["manifest.json: unreadable (PermissionError)"]
    finally:
        manifest.chmod(0o644)


def _replay_ledger(
    root: Path,
) -> tuple[ProblemSpec, Attempt, VerificationReceipt, VerificationReceipt]:
    store = LedgerStore(root)
    problem = _problem("replay-order", MetricDirection.MINIMIZE, 100.0)
    store.save_problem(problem)
    attempt = _attempt(problem.problem_id, "alice", CLAUDE, 1, "replay order")
    store.save_attempt(attempt)
    base = _receipt(attempt, Verdict.PASS, 1, metric=90.0, sandbox=FC, accepted=True)

    def at(stamp: datetime, metric: float) -> VerificationReceipt:
        draft = base.model_copy(
            update={"verified_at": stamp, "metric_value": metric, "metrics": {"score": metric}}
        )
        return _signed(draft, attempt)

    exact = at(datetime(2026, 12, 9, 0, 0, 1, tzinfo=UTC), 90.0)
    fractional = at(datetime(2026, 12, 9, 0, 0, 1, 250000, tzinfo=UTC), 50.0)
    store.save_receipt(fractional)
    store.save_receipt(exact)
    return problem, attempt, exact, fractional


def test_plotted_metric_uses_canonical_replay_order(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    problem, attempt, exact, fractional = _replay_ledger(root)
    # ISO strings misorder these: ".250000Z" sorts before "Z" in the same second.
    assert _iso_str(fractional) < _iso_str(exact)
    canonical = compute_frontier(problem, [attempt], [exact, fractional])
    assert canonical.best_metric == 90.0
    assert canonical.frontier_history[0].receipt_id == exact.receipt_id

    payload = build_frontier_payload(root)
    view = _problem_payload(payload, "replay-order")["tiers"]["all"]
    assert [p["receipt_id"] for p in view["points"]] == [exact.receipt_id]
    assert view["points"][0]["metric_value"] == canonical.best_metric == view["best_metric"]
    assert view["frontier_history"][0]["receipt_id"] == exact.receipt_id
    rows = _problem_payload(payload, "replay-order")["rows"]
    assert [r["receipt_id"] for r in rows] == [exact.receipt_id, fractional.receipt_id]


def _iso_str(receipt: VerificationReceipt) -> str:
    return receipt.verified_at.astimezone(UTC).isoformat().replace("+00:00", "Z")


@pytest.mark.parametrize(
    "text",
    [
        "file:" + "///" + "Users/alice/report.pdf",
        "FILE:" + "//" + "/etc/passwd",
        "err:" + FAKE_HOME_DIR + " not found",
        "(" + FAKE_HOME_DIR + ")",
        "trace=" + FAKE_USERS_PATH,
        "C:" + "\\" + "Users" + "\\alice\\key.txt",
        "cwd:" + "/" + "root",
        "authorization: bear" + "er abcdefghijklmnop",
        "BEAR" + "ER\tabcdefghijklmnop",
        "Bear" + "er\nsecret_tok_123456",
        "Bear" + "er\\nsecret_tok_123456",
        "Authorization: Basic dXNlcjpwYXNzd29yZA==",
    ],
)
def test_scan_flags_local_paths_and_auth_variants(text: str) -> None:
    assert scan_export_for_leaks(text, source="s"), text


def test_scan_keeps_remote_urls_and_relative_paths_clean() -> None:
    clean = [
        "https://example.invalid" + "/" + "home" + "/alice/x",
        "http://example.invalid" + "/Users" + "/bob/y",
        "src/" + "home/alice/m.py",
        "./" + "root/config",
        "a bearer of good news",
        "data:image/png;base64,AAAA",
    ]
    for text in clean:
        assert scan_export_for_leaks(text) == [], text


@pytest.mark.parametrize(
    "secret",
    [
        "Bear" + "er\nsecret_tok_123456",
        "bear" + "er secret_tok_123456",
        "file:" + "///" + "Users/alice/x",
        "error:" + FAKE_HOME_DIR + "/x",
    ],
)
def test_payload_values_are_scanned_before_json_escaping(tmp_path: Path, secret: str) -> None:
    root = tmp_path / "ledger"
    build_ledger(root, hypothesis_override=f"context {secret} tail")
    out = tmp_path / "out"
    with pytest.raises(StaticExportLeakError) as info:
        export_static_frontier(root, out)
    assert "data/frontier.json.problems[" in str(info.value)
    assert secret not in str(info.value)
    assert not out.exists()


def test_display_metadata_is_bounded_but_ids_are_not(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    store = LedgerStore(root)
    problem = _problem("bounded", MetricDirection.MAXIMIZE, None).model_copy(
        update={"title": "T" * 5000, "tags": tuple(f"tag{i}" for i in range(300))}
    )
    store.save_problem(problem)
    model = ModelInfo(family="claude", model_name="m" * 5000, inference_mode="api")
    attempt = _attempt(problem.problem_id, "alice", model, 1, "x")
    store.save_attempt(attempt)
    receipt = _receipt(attempt, Verdict.FAIL, 1, failure="f" * 9000)
    store.save_receipt(receipt)
    payload = build_frontier_payload(root, title="S" * 5000)
    p = _problem_payload(payload, "bounded")
    assert len(payload["title"]) <= 200 and payload["title"].endswith("[truncated]")
    assert len(p["title"]) <= 200 and p["title"].endswith("[truncated]")
    assert len(p["tags"]) == 201 and p["tags"][-1] == "... 100 more"
    row = p["rows"][0]
    assert len(row["model_name"]) <= 200
    assert len(row["failure_reason"]) <= 2000
    assert row["attempt_id"] == attempt.attempt_id
    assert row["receipt_id"] == receipt.receipt_id
    assert p["problem_id"] == "bounded"


HARNESS = ROOT / "tests" / "js" / "explorer_harness.cjs"
EXPLORER_JS = ROOT / "src" / "swarmlab" / "dashboard" / "static_explorer" / "explorer.js"


def _run_explorer(tmp_path: Path, data: dict[str, Any], *tiers: str) -> list[dict[str, Any]]:
    """Execute the real explorer.js against ``data`` in node with a DOM shim."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    data_path = tmp_path / "frontier-under-test.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run(
        [node, str(HARNESS), str(EXPLORER_JS), str(data_path), *tiers],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return cast(list[dict[str, Any]], json.loads(proc.stdout))


def _mixed_tier_ledger(root: Path) -> tuple[str, str]:
    """One attempt with an accepted LIMITED PASS, another with an E4 PASS."""
    store = LedgerStore(root)
    problem = _problem("mixed", MetricDirection.MINIMIZE, 100.0)
    limited_attempt = _attempt(problem.problem_id, "alice", GPT, 1, "fast path")
    oracle_attempt = _attempt(problem.problem_id, "bob", CLAUDE, 2, "slow path")
    store.save_problem(problem)
    store.save_attempt(limited_attempt)
    store.save_attempt(oracle_attempt)
    draft = _receipt(limited_attempt, Verdict.PASS, 1, metric=50.0, sandbox=FC, accepted=True)
    limited = draft.model_copy(update={"evidence_level": EvidenceLevel.LIMITED})
    limited = limited.model_copy(update={"receipt_id": compute_receipt_id(limited)})
    oracle = _receipt(oracle_attempt, Verdict.PASS, 2, metric=80.0, sandbox=FC, accepted=True)
    store.save_receipt(limited)
    store.save_receipt(oracle)
    return limited.receipt_id, oracle.receipt_id


def test_explorer_tier_widgets_never_read_problem_wide_counts() -> None:
    js = EXPLORER_JS.read_text(encoding="utf-8")
    assert "p.verdict_counts" not in js
    assert "p.negative_results" not in js


def _kpi(snap: dict[str, Any], label: str) -> list[str]:
    return next(k for k in snap["kpis"] if k[0] == label)


def test_explorer_executes_v2_bundle_and_verified_tier_excludes_accepted_limited(
    tmp_path: Path,
) -> None:
    limited_id, oracle_id = _mixed_tier_ledger(tmp_path / "ledger")
    payload = build_frontier_payload(tmp_path / "ledger")
    assert payload["schema_version"] == static_export_mod.SCHEMA_VERSION == 2
    initial, verified, back = _run_explorer(tmp_path, payload, "verified_oracle", "all")

    assert initial["status"] == "LEDGER VERIFIED"
    assert initial["banner_hidden"] is True and initial["main_hidden"] is False
    # All tier: both PASS rows, limited point styled as limited, oracle as E4.
    assert len(initial["ledger_rows"]) == 2
    styles = {p["receipt_id"]: (p["tag"], p["cls"].split()) for p in initial["points"]}
    assert styles[limited_id][0] == "rect" and "pt-lim" in styles[limited_id][1]
    assert "pt-e4" not in styles[limited_id][1]
    assert styles[oracle_id][0] == "circle" and "pt-e4" in styles[oracle_id][1]

    # Verified tier: the security-accepted LIMITED receipt is gone everywhere.
    assert len(verified["ledger_rows"]) == 1
    assert all(limited_id[:10] not in " ".join(row) for row in verified["ledger_rows"])
    assert [p["receipt_id"] for p in verified["points"]] == [oracle_id]
    assert verified["pills"][0] == "ALL1"

    # N2: the E4 KPI reads the same in both tiers for the same ledger.
    label = "Verified oracle E4 attempts"
    assert _kpi(initial, label)[1] == _kpi(verified, label)[1] == _kpi(back, label)[1] == "1"
    assert back == initial


def test_explorer_point_styling_requires_verified_oracle_flag(tmp_path: Path) -> None:
    """An E4-level, security-accepted point still renders as limited without the flag."""
    _mixed_tier_ledger(tmp_path / "ledger")
    payload = build_frontier_payload(tmp_path / "ledger")
    points = payload["problems"][0]["tiers"]["all"]["points"]
    oracle = next(p for p in points if p["is_verified_oracle"])
    # The old rule (evidence_level >= 4 and security_acceptance) would call this E4.
    oracle["is_verified_oracle"] = False
    assert oracle["evidence_level"] == 4 and oracle["security_acceptance"] is True
    (snap,) = _run_explorer(tmp_path, payload)
    styles = {p["receipt_id"]: (p["tag"], p["cls"]) for p in snap["points"]}
    tag, cls = styles[oracle["receipt_id"]]
    assert tag == "rect" and "pt-lim" in cls.split() and "pt-e4" not in cls.split()


@pytest.mark.parametrize("version", [1, None, 3, "2"])
def test_explorer_refuses_other_schema_versions(tmp_path: Path, version: object) -> None:
    _mixed_tier_ledger(tmp_path / "ledger")
    payload = build_frontier_payload(tmp_path / "ledger")
    if version is None:
        del payload["schema_version"]
    else:
        payload["schema_version"] = version
    if version == 1:
        # A real v1 bundle: no is_verified_oracle on rows or points.
        for problem in payload["problems"]:
            for row in problem["rows"]:
                del row["is_verified_oracle"]
            for tier in problem["tiers"].values():
                for point in tier["points"]:
                    del point["is_verified_oracle"]
    (snap,) = _run_explorer(tmp_path, payload)
    assert snap["status"] == "VERSION MISMATCH"
    assert snap["main_hidden"] is True and snap["banner_hidden"] is False
    assert "Re-export" in snap["banner"] and "hard-refresh" in snap["banner"]
    assert snap["kpis"] == [] and snap["ledger_rows"] == [] and snap["points"] == []


def test_all_and_verified_tier_e4_counts_agree_after_replay(tmp_path: Path) -> None:
    """A limited PASS later replayed at E4 counts once in both tiers."""
    store = LedgerStore(tmp_path)
    problem = _problem("replayed", MetricDirection.MINIMIZE, 100.0)
    attempt = _attempt(problem.problem_id, "alice", GPT, 1, "fast path")
    store.save_problem(problem)
    store.save_attempt(attempt)
    store.save_receipt(_receipt(attempt, Verdict.PASS, 1, metric=50.0, sandbox=SandboxKind.DOCKER))
    store.save_receipt(_receipt(attempt, Verdict.PASS, 3, metric=80.0, sandbox=FC, accepted=True))
    view = _problem_payload(build_frontier_payload(tmp_path), problem.problem_id)
    every, verified = view["tiers"]["all"], view["tiers"]["verified_oracle"]
    assert every["verified_oracle_passes"] == verified["verified_oracle_passes"] == 1
    # The All tier still counts and plots the earliest PASS, which is not E4.
    assert [p["is_verified_oracle"] for p in every["points"]] == [False]


def test_index_html_cache_busts_explorer_js(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_static_frontier(ledger, out)
    html = (out / "index.html").read_text(encoding="utf-8")
    js = (out / "explorer.js").read_bytes()
    token = f"2-{hashlib.sha256(js).hexdigest()[:16]}"
    assert static_export_mod.asset_version(js) == token
    assert f'<script src="./explorer.js?v={token}" defer></script>' in html
    assert "__SWARMLAB_ASSET_VERSION__" not in html
    assert re.findall(r'explorer\.js[^"]*', html) == [f"explorer.js?v={token}"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    data = json.loads((out / "data" / "frontier.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 2


def _rewrite_bundle(out: Path, rel: str, data: bytes) -> None:
    """Replace one bundle file and re-sign the manifest so only consistency can fail."""
    (out / rel).write_bytes(data)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"][rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_verify_rejects_mixed_version_bundles(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_static_frontier(ledger, out)
    raw = {rel: (out / rel).read_bytes() for rel in ("index.html", "explorer.js", DATA)}

    old_data = json.loads(raw[DATA])
    old_data["schema_version"] = 1
    _rewrite_bundle(out, DATA, json.dumps(old_data).encode())
    assert verify_static_bundle(out) == [f"{DATA}: unsupported schema_version"]

    flagless = json.loads(raw[DATA])
    del flagless["problems"][0]["rows"][0]["is_verified_oracle"]
    _rewrite_bundle(out, DATA, json.dumps(flagless).encode())
    assert verify_static_bundle(out) == [f"{DATA}: rows or points lack is_verified_oracle"]
    _rewrite_bundle(out, DATA, raw[DATA])

    old_js = raw["explorer.js"].replace(
        b"var EXPECTED_SCHEMA_VERSION = 2;", b"var EXPECTED_SCHEMA_VERSION = 1;"
    )
    _rewrite_bundle(out, "explorer.js", old_js)
    problems = verify_static_bundle(out)
    assert "explorer.js: viewer schema version does not match the exporter" in problems
    assert "index.html: script tag is not cache-busted for this explorer.js" in problems
    _rewrite_bundle(out, "explorer.js", raw["explorer.js"])

    stale_html = re.sub(rb'explorer\.js\?v=[^"]+', b"explorer.js", raw["index.html"])
    _rewrite_bundle(out, "index.html", stale_html)
    assert verify_static_bundle(out) == [
        "index.html: script tag is not cache-busted for this explorer.js"
    ]
    _rewrite_bundle(out, "index.html", raw["index.html"])
    assert verify_static_bundle(out) == []


DATA = "data/frontier.json"


def test_exporter_refuses_to_write_mismatched_bundle(
    ledger: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = tmp_path / "assets"
    shutil.copytree(static_export_mod.ASSET_DIR, assets)
    js = assets / "explorer.js"
    js.write_text(
        js.read_text(encoding="utf-8").replace(
            "var EXPECTED_SCHEMA_VERSION = 2;", "var EXPECTED_SCHEMA_VERSION = 1;"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(static_export_mod, "ASSET_DIR", assets)
    with pytest.raises(StaticExportError, match="viewer schema version"):
        export_static_frontier(ledger, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_v1_bundle_is_replaceable_but_not_current(ledger: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_static_frontier(ledger, out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = 1
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_static_bundle(out) == ["manifest.json: unsupported schema_version"]
    export_static_frontier(ledger, out)
    assert verify_static_bundle(out) == []


def test_cli_verify_only(ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli = _load_cli()
    out = tmp_path / "site"
    export_static_frontier(ledger, out)
    before = _tree(out)
    assert cli.main(["--verify-only", "--out", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"bundle_verified": True, "problems": []}
    assert _tree(out) == before

    css = out / "styles.css"
    tampered = css.read_bytes() + b"/* tampered */"
    css.write_bytes(tampered)
    assert cli.main(["--verify-only", "--out", str(out)]) == 2
    assert "styles.css: sha256 mismatch" in capsys.readouterr().err
    assert css.read_bytes() == tampered
    assert cli.main(["--verify-only", "--out", str(tmp_path / "missing")]) == 2

    with pytest.raises(SystemExit) as info:
        cli.main(["--out", str(out)])
    assert info.value.code == 2
    assert css.read_bytes() == tampered
