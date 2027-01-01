"""Replay sampled Quint inputs in Python and Python transitions in Quint."""

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from swarmlab.cluster.worker_daemon import _Create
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
from swarmlab.core import relay
from swarmlab.harness.live_agent import (
    DiffResult,
    FrontierHint,
    LostQuorum,
    build_live_attempt,
    build_live_task_prompt,
    guarded_frontier,
    record_live_attempt,
)

SPEC = Path("specs/quint/relay_lineage.qnt")


def quint() -> str:
    program = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert program, "Quint is required for relay conformance"
    return program


def patch_text(number: int) -> str:
    return f"diff --git a/file b/file\n--- a/file\n+++ b/file\n@@ -1 +1 @@\n-base\n+{number}\n"


def advance(
    root: Path,
    state: relay.RelayState,
    ledger: int,
    fault: int,
    gain: int,
    mode: int,
    partial: int = 0,
) -> tuple[relay.RelayState, int, str]:
    """Run one leg. ``partial`` is the patch that fault 12 submits again."""
    score = state.incumbent.metric if state.incumbent else 0
    seed = state.incumbent if mode != 2 else None
    if seed:
        patch = seed.patch_diff
        digest = hashlib.sha256(patch.encode()).hexdigest()
        try:
            _Create(
                repo_path="repo",
                base_sha="7" * 40,
                seed_patch=patch,
                seed_patch_sha256="0" * 64 if fault == 8 else digest,
                allowed_paths=("file",),
            )
        except ValueError:
            assert fault == 8
            seed = None
    if seed and not relay.parent_matches_seed(
        "-1" if fault == 9 else seed.attempt_id, seed.attempt_id
    ):
        seed = None
    parent = seed.attempt_id if seed else "0"
    problem = ProblemSpec(
        problem_id="toy",
        baseline_metric=0,
        title="toy",
        description="toy",
        repo_url="repo",
        base_sha="7" * 40,
        allowed_paths=("file",),
        frozen_paths=("check.py",),
        verifier=VerifierSpec(
            command=("check",),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
    )
    hint = FrontierHint(
        score,
        parent,
        board_notes="BOARD_SENTINEL",
        handoff="code" if mode == 0 else "code+summary" if mode == 1 else "none",
    )
    board = "BOARD_SENTINEL" in build_live_task_prompt(problem, hint)
    assert board == (mode == 1)
    tier = relay.select_stretch_tier(2, state.stalls)
    candidate = relay.SeedCandidate(
        str(ledger + 1),
        "2" if fault == 4 else "1",
        "8" if fault == 5 else "7",
        patch_text(partial if fault == 12 and partial else ledger + 1),
        score + gain,
        fault != 1,
        fault != 2,
        1 if fault == 3 else 2,
        2 if fault in (7, 11) else 3,
    )
    eligible = relay.select_seed(candidate, "1", "7", 2)
    policy = relay.Policy(min_delta=1, quorum=3)
    prior, _, _, _ = guarded_frontier(root, problem, EvidenceLevel.LIMITED, policy)
    assert (prior.metric if prior else 0) == score
    win = None
    if eligible and fault != 6:
        attempt = build_live_attempt(
            problem,
            contributor_id="itf",
            model=ModelInfo(family="test", model_name="test"),
            hypothesis="leg",
            diff=DiffResult(candidate.patch_diff, ("file",), problem.base_sha),
            metadata={},
            parent_attempt_id=prior.attempt_id if seed and prior else None,
        )
        samples: list[VerificationReceipt] = []
        for index in range(candidate.witness_replicates):
            value = candidate.metric + (0, 1, -1)[index]
            draft = VerificationReceipt(
                receipt_id="0" * 64,
                attempt_id=attempt.attempt_id,
                problem_id=problem.problem_id,
                verdict=Verdict.PASS,
                metric_value=value,
                metrics={"score": value},
                evidence_level=EvidenceLevel.LIMITED,
                sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
                security_acceptance=True,
                stdout_sha256="0" * 64,
                stderr_sha256="0" * 64,
                duration_seconds=1,
                environment_digest="d" * 64,
                replayed_from_base_sha=problem.base_sha,
                verified_at=datetime.now(UTC),
            )
            samples.append(draft.model_copy(update={"receipt_id": compute_receipt_id(draft)}))
        recorded = record_live_attempt(
            root,
            problem,
            attempt,
            samples[0],
            [],
            "prompt",
            {},
            policy=policy,
            additional=samples[1:],
            evidence_floor=EvidenceLevel.LIMITED,
            lost=LostQuorum() if fault == 11 else None,
        )
        assert recorded.reference_best == score
        current, _, _, seen = guarded_frontier(root, problem, EvidenceLevel.LIMITED, policy)
        # Judged: a full quorum, or a stop that its two samples (gain, gain + 1) support.
        assert (candidate.patch_diff in seen) == (fault != 7 and (fault != 11 or gain <= 0))
        if recorded.promoted:
            assert (
                current
                and current.attempt_id == attempt.attempt_id
                and current.metric == candidate.metric
            )
            win = eligible
        else:
            assert current == prior
    return (
        relay.record_leg_outcome(state, win),
        ledger + int(fault != 6),
        f"s.parent == {parent} and s.tier == {tier.value} and s.board=={str(board).lower()}",
    )


def decode(obj: dict[str, Any]) -> Any:
    return int(obj["#bigint"]) if "#bigint" in obj else obj


def test_quint_to_python(tmp_path: Path) -> None:
    subprocess.run(
        [
            quint(),
            "run",
            str(SPEC),
            "--invariant=safety",
            "--max-samples=20",
            "--max-steps=20",
            "--n-traces=20",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=60,
    )
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 20
    for path in paths:
        state = relay.RelayState()
        ledger = partial = 0
        for row in json.loads(path.read_text(), object_hook=decode)["states"][1:]:
            s = row["s"]
            assert s["tier"] == relay.select_stretch_tier(2, state.stalls)
            seed = (
                state.incumbent if s["inputMode"] != 2 and s["inputFault"] not in (8, 9) else None
            )
            assert s["board"] == (s["inputMode"] == 1)
            assert s["parent"] == (int(seed.attempt_id) if seed else 0)
            state, ledger, _ = advance(
                path.with_suffix(""),
                state,
                ledger,
                s["inputFault"],
                s["inputGain"],
                s["inputMode"],
                partial,
            )
            partial = s["partial"]
            assert (s["ledger"], s["stalls"]) == (ledger, state.stalls)
            assert s["score"] == (state.incumbent.metric if state.incumbent else 0)
            assert s["best"]["id"] == (int(state.incumbent.attempt_id) if state.incumbent else 0)


def test_python_to_quint(tmp_path: Path) -> None:
    state = relay.RelayState()
    ledger = partial = 0
    final = False
    run = "run pythonTraceTest = init"
    for fault, gain, mode in [
        (0, 3, 0),
        (6, 3, 1),
        (7, 3, 0),
        (8, 3, 0),
        (9, 1, 1),
        (0, 1, 0),
        (0, 2, 2),
        (3, 3, 0),
        (0, 3, 1),
        # A recorded stop refuses the redraw. An interrupted or unsupported one does not.
        (11, 0, 0),
        (12, 3, 0),
        (7, 0, 0),
        (12, 2, 0),
        (11, 1, 0),
        (12, 3, 0),
    ]:
        promoted = state.incumbent
        state, ledger, checks = advance(tmp_path, state, ledger, fault, gain, mode, partial)
        if fault in (7, 11):
            partial, final = ledger, fault == 11 and gain <= 0
        elif fault == 12:
            assert (state.incumbent == promoted) == final
            partial, final = 0, False
        checks += f" and s.partial == {partial} and s.final == {str(final).lower()}"
        score = state.incumbent.metric if state.incumbent else 0
        run += f".then(advance({fault},{gain},{mode})).expect({checks} and s.score == {score} and s.stalls == {state.stalls} and s.ledger == {ledger} and safety)"
    spec = tmp_path / SPEC.name
    spec.write_text(SPEC.read_text().rstrip()[:-1] + run + "\n}\n")
    subprocess.run([quint(), "test", str(spec)], check=True, timeout=60)
