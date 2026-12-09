"""End-to-end check that hashing, ledger, frontier, Witness, and loop agree.

One real git fixture is verified by the Witness through the research loop. Every
attempt, receipt, and trajectory is persisted into a strict
``LedgerStore(verify_content_ids=True)`` and the frontier is rebuilt from disk
with ``replay_frontier``. The replay must match what the loop promoted, and
every identifier must equal the single Layer 0 content hash.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from swarmlab.contracts import (
    Attempt,
    LedgerIntegrityError,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    attempt_id_matches_content,
    compute_attempt_id,
    compute_frontier,
    compute_receipt_id,
    compute_trajectory_id,
    receipt_id_matches_content,
    replay_frontier,
    trajectory_id_matches_content,
)
from swarmlab.contracts.hashing import (
    ATTEMPT_ID_DOMAIN,
    RECEIPT_ID_DOMAIN,
    TRAJECTORY_ID_DOMAIN,
)
from swarmlab.harness import (
    IterationOutcome,
    ResearchLoop,
    ScriptedAdapter,
    TrajectoryStore,
)
from swarmlab.harness.model_adapter import ModelProposal
from swarmlab.sandbox import LocalProcessBackend, verify_attempt, verify_receipt_integrity

MODEL = ModelInfo(family="scripted", model_name="reconcile-e2e")
CHECK_SCRIPT = (
    "import json,pathlib\nprint(json.dumps({'score': int(pathlib.Path('value').read_text())}))\n"
)


def _patch(path: str, old: str, new: str) -> str:
    return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{old}\n+{new}\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()


@pytest.fixture
def fixture_repo(tmp_path: Path) -> tuple[Path, ProblemSpec]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "value").write_text("0\n")
    (repo / "check.py").write_text(CHECK_SCRIPT)
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "f")
    problem = ProblemSpec(
        problem_id="reconcile-e2e",
        title="reconcile e2e",
        description="maximize the integer in value",
        repo_url="fixture",
        base_sha=_git(repo, "rev-parse", "HEAD"),
        allowed_paths=("value",),
        verifier=VerifierSpec(
            command=(sys.executable, "check.py"),
            timeout_seconds=10,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=0.0,
    )
    return repo, problem


def _proposal(hypothesis: str, patch_diff: str) -> ModelProposal:
    return ModelProposal(
        hypothesis=hypothesis,
        patch_diff=patch_diff,
        steps=(),
        prompt_text=f"prompt for {hypothesis}",
        model=MODEL,
    )


def _run(repo: Path, problem: ProblemSpec) -> list[IterationOutcome]:
    backend = LocalProcessBackend("trusted e2e fixture")

    def verifier(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        return verify_attempt(spec, attempt, repo, backend)

    adapter = ScriptedAdapter(
        [
            _proposal("raise to one", _patch("value", "0", "1")),
            _proposal("break parsing", _patch("value", "0", "x")),
            _proposal("edit the verifier", _patch("check.py", "import json,pathlib", "pass")),
            _proposal("resubmit one", _patch("value", "0", "1")),
            _proposal("raise to three", _patch("value", "0", "3")),
        ]
    )
    return ResearchLoop(verifier).run_budget(
        problem=problem, adapter=adapter, contributor_id="alice", max_iterations=5
    )


def test_loop_witness_ledger_frontier_agree(
    fixture_repo: tuple[Path, ProblemSpec], tmp_path: Path
) -> None:
    repo, problem = fixture_repo
    outcomes = _run(repo, problem)
    assert len(outcomes) == 5

    verdicts = [o.receipt.verdict for o in outcomes]
    assert verdicts[0] is Verdict.PASS
    assert verdicts[1] is not Verdict.PASS
    assert verdicts[2] is Verdict.REJECTED_HOSTILE
    assert verdicts[3] is Verdict.PASS
    assert verdicts[4] is Verdict.PASS
    assert [o.promoted for o in outcomes] == [True, False, False, False, True]
    assert [o.marginal_delta for o in outcomes] == [1.0, 0.0, 0.0, 0.0, 2.0]

    # Rewards: clipped relative improvement, non-PASS <= 0, duplicate PASS earns 0.0.
    rewards = [o.trajectory.reward_scalar for o in outcomes]
    assert rewards[0] == 2.0
    assert rewards[1] <= 0.0
    assert rewards[2] == -1.0
    assert rewards[3] == 0.0
    assert rewards[4] == 2.0
    assert all(-1.0 <= r <= 2.0 for r in rewards)

    for outcome in outcomes:
        attempt, receipt, trajectory = outcome.attempt, outcome.receipt, outcome.trajectory
        # One canonical hash definition shared by loop, Witness, and ledger.
        assert attempt.attempt_id == compute_attempt_id(attempt)
        assert receipt.receipt_id == compute_receipt_id(receipt)
        assert trajectory.trajectory_id == compute_trajectory_id(trajectory)
        assert attempt_id_matches_content(attempt)
        assert receipt_id_matches_content(receipt)
        assert trajectory_id_matches_content(trajectory)
        assert verify_receipt_integrity(receipt)
        # Trajectories are bound to the exact receipt that produced the reward.
        assert trajectory.receipt_id == receipt.receipt_id
        assert trajectory.attempt_id == attempt.attempt_id == receipt.attempt_id
        assert trajectory.scrubbed is True

    # The resubmitted patch is a distinct attempt (created_at is hashed).
    assert outcomes[0].attempt.patch_diff == outcomes[3].attempt.patch_diff
    assert outcomes[0].attempt.attempt_id != outcomes[3].attempt.attempt_id

    ledger = LedgerStore(tmp_path / "ledger")
    assert ledger.save_problem(problem).exists()
    for outcome in outcomes:
        ledger.save_attempt(outcome.attempt)
        ledger.save_receipt(outcome.receipt)
    trajectories = TrajectoryStore(ledger)
    for outcome in outcomes:
        trajectories.save(outcome.trajectory)
        # Re-saving identical content is an idempotent no-op.
        trajectories.save(outcome.trajectory)

    assert {t.trajectory_id for t in trajectories.load_all(problem.problem_id)} == {
        o.trajectory.trajectory_id for o in outcomes
    }
    assert trajectories.trajectories_dir == ledger.trajectory_path("0" * 64).parent

    snapshot = replay_frontier(ledger, problem.problem_id, permutations=6, seed=7)
    assert snapshot.best_metric == 3.0
    assert snapshot.best_attempt_id == outcomes[4].attempt.attempt_id
    assert [e.attempt_id for e in snapshot.frontier_history] == [
        outcomes[0].attempt.attempt_id,
        outcomes[4].attempt.attempt_id,
    ]
    assert snapshot.total_attempts == 5
    assert snapshot.passed_attempts == 3
    (credit,) = snapshot.credits
    assert credit.contributor_id == "alice"
    assert credit.frontier_advances == 2
    assert credit.total_marginal_delta == sum(o.marginal_delta for o in outcomes)

    # In-memory replay over the loop outcomes matches the durable replay.
    in_memory = compute_frontier(
        problem, [o.attempt for o in outcomes], [o.receipt for o in outcomes]
    )
    assert in_memory == snapshot


def test_witness_replay_is_idempotent_in_ledger(
    fixture_repo: tuple[Path, ProblemSpec], tmp_path: Path
) -> None:
    repo, problem = fixture_repo
    outcome = _run(repo, problem)[0]
    backend = LocalProcessBackend("trusted e2e fixture")
    replayed = verify_attempt(problem, outcome.attempt, repo, backend)
    # Observational timestamps are excluded, so a replay reproduces the same id.
    assert replayed.receipt_id == outcome.receipt.receipt_id

    ledger = LedgerStore(tmp_path / "ledger")
    ledger.save_attempt(outcome.attempt)
    ledger.save_receipt(outcome.receipt)
    if replayed.verified_at != outcome.receipt.verified_at:
        # First verified record wins; a later replay is a conflicting write.
        with pytest.raises(LedgerIntegrityError):
            ledger.save_receipt(replayed)
    assert ledger.load_receipt(outcome.receipt.receipt_id) == outcome.receipt


def test_tampered_records_break_every_consumer(
    fixture_repo: tuple[Path, ProblemSpec], tmp_path: Path
) -> None:
    repo, problem = fixture_repo
    outcomes = _run(repo, problem)
    ledger = LedgerStore(tmp_path / "ledger")
    ledger.save_problem(problem)
    for outcome in outcomes:
        ledger.save_attempt(outcome.attempt)
        ledger.save_receipt(outcome.receipt)
        ledger.save_trajectory(outcome.trajectory)

    # Inflate the losing hostile receipt into a winning PASS on disk.
    hostile = outcomes[2].receipt
    path = ledger.receipt_path(hostile.receipt_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["verdict"] = Verdict.PASS.value
    payload["metric_value"] = 100.0
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")

    forged = VerificationReceipt.model_validate(payload)
    assert not verify_receipt_integrity(forged)
    assert not receipt_id_matches_content(forged)
    with pytest.raises(LedgerIntegrityError):
        ledger.load_receipt(hostile.receipt_id)
    with pytest.raises(LedgerIntegrityError):
        replay_frontier(ledger, problem.problem_id)

    # Trajectory reward tampering is caught through the facade as well.
    traj = outcomes[0].trajectory
    tpath = ledger.trajectory_path(traj.trajectory_id)
    tpayload = json.loads(tpath.read_text(encoding="utf-8"))
    tpayload["reward_scalar"] = 2.0 if traj.reward_scalar != 2.0 else 1.5
    tpath.write_text(json.dumps(tpayload, sort_keys=True, separators=(",", ":")) + "\n")
    with pytest.raises(ValueError):
        TrajectoryStore(ledger).load(traj.trajectory_id)


def test_identifier_domains_are_separated() -> None:
    assert len({ATTEMPT_ID_DOMAIN, RECEIPT_ID_DOMAIN, TRAJECTORY_ID_DOMAIN}) == 3
    assert all(
        d.startswith("swarmlab:") and d.endswith(":v1")
        for d in (ATTEMPT_ID_DOMAIN, RECEIPT_ID_DOMAIN, TRAJECTORY_ID_DOMAIN)
    )
