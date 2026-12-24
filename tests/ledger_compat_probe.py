"""Use one ledger with whichever swarmlab is on PYTHONPATH. Run by test_ledger_stops.py.

    python tests/ledger_compat_probe.py LEDGER read
    python tests/ledger_compat_probe.py LEDGER publish PATCH_VALUE SCORE...

Prints one JSON object. It only uses names that exist at 69dea1f.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import swarmlab
from swarmlab.contracts import (
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_receipt_id,
)
from swarmlab.core.relay import Policy
from swarmlab.harness.live_agent import (
    DiffResult,
    build_live_attempt,
    guarded_frontier,
    record_live_attempt,
)

POLICY = Policy(noise_floor_ratio=0.01, quorum=5)
FLOOR = EvidenceLevel.LIMITED
PROBLEM = ProblemSpec(
    problem_id="compat",
    title="compat",
    description="compat",
    repo_url="https://example.invalid/repo.git",
    base_sha="a" * 40,
    allowed_paths=("app.py",),
    frozen_paths=("check.py",),
    verifier=VerifierSpec(
        command=("check",),
        timeout_seconds=60,
        metric_key="score",
        direction=MetricDirection.MINIMIZE,
    ),
    baseline_metric=1.0,
)


def patch(value: str) -> str:
    return (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
        f"@@ -1 +1 @@\n-VALUE = 1\n+VALUE = {value}\n"
    )


def publish(root: Path, value: str, scores: list[float], **kwargs: object) -> bool:
    attempt = build_live_attempt(
        PROBLEM,
        contributor_id="compat",
        model=ModelInfo(family="t", model_name="t"),
        hypothesis="compat",
        diff=DiffResult(patch(value), ("app.py",), PROBLEM.base_sha),
        metadata={},
    )
    receipts: list[VerificationReceipt] = []
    for score in scores:
        draft = VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id=attempt.attempt_id,
            problem_id=PROBLEM.problem_id,
            verdict=Verdict.PASS,
            metric_value=score,
            metrics={"score": score},
            evidence_level=FLOOR,
            sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
            security_acceptance=True,
            stdout_sha256="0" * 64,
            stderr_sha256="0" * 64,
            duration_seconds=1.0,
            environment_digest="d" * 64,
            replayed_from_base_sha=PROBLEM.base_sha,
            verified_at=datetime.now(UTC),
        )
        receipts.append(draft.model_copy(update={"receipt_id": compute_receipt_id(draft)}))
    return record_live_attempt(
        root,
        PROBLEM,
        attempt,
        receipts[0],
        [],
        "prompt",
        {},
        evidence_floor=FLOOR,
        policy=POLICY,
        additional=receipts[1:],
        timeout=2.0,
        **kwargs,  # pyright: ignore[reportArgumentType]
    ).promoted


def read(root: Path) -> dict[str, object]:
    seed, _, batches, seen = guarded_frontier(root, PROBLEM, FLOOR, POLICY)
    return {
        "best": seed.metric if seed else None,
        "batches": [len(b) for b in batches],
        "seen": sorted(p.rsplit("= ", 1)[1].strip() for p in seen),
    }


def main() -> None:
    root, action, *rest = sys.argv[1:]
    out: dict[str, object] = {"source": str(swarmlab.__file__)}
    try:
        if action == "publish":
            out["promoted"] = publish(Path(root), rest[0], [float(s) for s in rest[1:]])
        out.update(read(Path(root)))
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(out))


if __name__ == "__main__":
    main()
