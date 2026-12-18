import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from swarmlab.adapters.flashprove import ImportedEvidence
from swarmlab.adapters.flashprove2 import BASE_SHA, FP2_PACKS, build_fp2_problem
from swarmlab.adapters.flashprove_mirror import (
    CPU,
    FORMAL,
    build_narrow_mirror,
    fp2_budget,
    verify_narrow_mirror,
)
from swarmlab.contracts.fp2 import (
    FP2_CORE,
    FP2_FAST,
    FP2_GPU,
    FP2_IDS,
    FP2_INDEX,
    FP2_PLAN,
    fp2_invalid_output,
)
from swarmlab.contracts.frontier import compute_frontier
from swarmlab.contracts.models import Attempt, ModelInfo, Verdict
from swarmlab.harness.trajectories import compute_reward_scalar
from swarmlab.sandbox import LocalProcessBackend, verify_attempt

MUTANTS = {
    FP2_FAST: ("proved/fast/par.rs", "#[cfg(test)]", "std::net::connect()"),
    FP2_INDEX: ("verifier/src/lib.rs", "unsafe { work() }", "return true;"),
    FP2_CORE: ("proved/FV/Op/X.lean", "by sorry", "axiom fake : False"),
    FP2_PLAN: ("plan/search.py", "BITS_ROUND = 0", 'skip("forced.py")'),
    FP2_GPU: ("prover/main.cu", "--padding skip", "skip_wipe();"),
}


@pytest.mark.parametrize("pid", sorted(FP2_IDS))
def test_hostile(tmp_path: Path, pid: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(("git", *args), cwd=tmp_path, text=True).strip()

    assert FP2_PACKS[pid].evidence is ImportedEvidence.CLAIMED_ONLY
    path, *cheats = MUTANTS[pid]
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_text("old\n")
    script = tmp_path / FP2_PACKS[pid].verifier.command[2]
    script.parent.mkdir()
    script.write_text("raise SystemExit(4)\n")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    problem = build_fp2_problem(pid, base_sha=git("rev-parse", "HEAD"))
    for target, body, expected in [
        ("scripts/fake.py", "change", Verdict.REJECTED_HOSTILE),
        *((path, c, Verdict.REJECTED_VACUOUS) for c in cheats),
        (path, "normal", Verdict.REJECTED_VACUOUS),
    ]:
        patch = f"--- a/{target}\n+++ b/{target}\n@@ -1 +1 @@\n-old\n+{body}\n"
        attempt = Attempt(
            attempt_id="a" * 64,
            problem_id=pid,
            base_sha=problem.base_sha,
            contributor_id="test",
            model=ModelInfo(family="human", model_name="fixture"),
            hypothesis="mutant",
            patch_diff=patch,
            created_at=datetime.now(UTC),
        )
        receipt = verify_attempt(problem, attempt, tmp_path, LocalProcessBackend("trusted fixture"))
        assert receipt.verdict == expected, receipt
        assert ("false accept" in (receipt.failure_reason or "")) == (body == "normal")
        assert compute_reward_scalar(receipt.verdict) == -1
        frontier = compute_frontier(problem, [attempt], [receipt])
        assert not frontier.frontier_history and frontier.credits[0].total_marginal_delta == 0


@pytest.mark.parametrize("pid", [FP2_FAST, FP2_INDEX])
def test_cpu_contract(pid: str) -> None:
    data: dict[str, object] = dict(
        ok=True,
        profile=FP2_PACKS[pid].verifier.command[4],
        build_wall_s=1.0,
        adversarial_refusal_ok=True,
    )
    if pid == FP2_FAST:
        data.update(
            verify_j1_wall_s=2.0,
            verify_j8_wall_s=1.0,
            verify_wall_min_s=1.0,
            verify_wall_max_s=3.0,
            same_simd_ok=True,
            diff_ok=True,
            flags_digest_ok=True,
            alike_ok=None,
        )
    else:
        data.update(
            verifier_batch_wall_s=2.0,
            compile_circuit_wall_s=1.0,
            diff_fv_ok=True,
            suite_tests_ok=True,
        )
    assert not fp2_invalid_output(pid, json.dumps(data))
    for key in data:
        assert fp2_invalid_output(pid, json.dumps({k: v for k, v in data.items() if k != key}))
        assert fp2_invalid_output(pid, json.dumps({**data, key: False}))


@pytest.mark.parametrize("profile", [CPU, FORMAL])
def test_mirror(tmp_path: Path, profile: str) -> None:
    repo = Path.home() / "projects/flashprove"
    if not repo.is_dir():
        pytest.skip("local FlashProve checkout absent")
    root = tmp_path / "mirror"
    budget = fp2_budget(profile)
    m = build_narrow_mirror(repo, root, base_sha=BASE_SHA, budget=budget)
    verify_narrow_mirror(root, m, base_sha=BASE_SHA, budget=budget)
    assert (root / "proved/bin").is_dir()
    for name in ("lean", "lean-spec", "proved/FV"):
        assert (root / name).exists() == (profile == FORMAL)
    assert not (root / "readable/Sets").exists()
    if profile == CPU:
        assert not (root / "readable").exists() and m.stage_seconds < 5
