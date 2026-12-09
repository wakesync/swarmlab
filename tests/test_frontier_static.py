"""Tests for the read-only static frontier explorer export (Wave 3E)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, cast

import pytest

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
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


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

    export_static_frontier(ledger, out)
    (out / "extra.html").write_text("x", encoding="utf-8")
    assert any("unexpected" in p for p in verify_static_bundle(out))

    (out / "manifest.json").unlink()
    assert verify_static_bundle(out) == ["manifest.json: missing"]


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
    assert 'src="./explorer.js"' in html and 'href="./styles.css"' in html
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
