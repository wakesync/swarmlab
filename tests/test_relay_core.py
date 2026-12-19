import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon, _Create
from swarmlab.core import relay
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession

GOOD = relay.SeedCandidate("a", "p", "base", "patch", 97, True, True, 2, 3)


def test_eligibility() -> None:
    assert relay.select_seed(GOOD, "p", "base", 2) == GOOD
    for bad in (
        replace(GOOD, passed=False),
        replace(GOOD, security_accepted=False),
        replace(GOOD, evidence=1),
        replace(GOOD, problem_id="foreign"),
        replace(GOOD, base_sha="foreign"),
        replace(GOOD, metric=float("nan")),
    ):
        assert relay.select_seed(bad, "p", "base", 2) is None


def test_noise_and_stalls() -> None:
    assert not relay.can_promote_frontier(GOOD, 100, minimize=True, noise_floor_ratio=0.03)
    assert not relay.can_promote_frontier(GOOD, 100, minimize=True, min_witness_replicates=4)
    assert relay.can_promote_frontier(
        GOOD, 100, minimize=True, min_witness_replicates=3, noise_floor_ratio=0.02
    )
    state = relay.RelayState()
    for target in (91, 95, 98, 98):
        tier = relay.select_stretch_tier(2, state.stalls)
        assert relay.compute_stretch_target(100, tier, minimize=True) == target
        state = relay.record_leg_outcome(state, None)
    assert relay.record_leg_outcome(state, GOOD) == relay.RelayState(GOOD)


def test_seed_guest_cumulative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True)

    git("init", "-q")
    path = tmp_path / "file"
    path.write_text("base\n")
    git("add", "file")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    path.write_text("seed\n")
    patch = git("diff")
    git("restore", "file")
    with pytest.raises(ValueError, match="digest mismatch"):
        _Create(
            repo_path="repo",
            base_sha=git("rev-parse", "HEAD").strip(),
            seed_patch=patch,
            seed_patch_sha256=hashlib.sha256(b"bad").hexdigest(),
        )

    def setup(vm: object, cmd: str, timeout: int) -> int:
        subprocess.run(["bash", "-c", cmd], cwd=tmp_path, check=True, timeout=timeout)
        return 1

    monkeypatch.setattr(ClusterWorkerDaemon, "_jailed_setup", staticmethod(setup))
    vm = cast(FirecrackerInteractiveSession, object())
    ClusterWorkerDaemon._seed_guest(vm, patch)
    assert git("diff", "--cached") == patch
    path.write_text("seed\nchild\n")
    assert "+seed\n+child" in git("diff", "HEAD")


def test_seed_pair_and_paths() -> None:
    patch = "diff --git a/file b/file\n--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+new\n"
    digest = hashlib.sha256(patch.encode()).hexdigest()
    for text, sha, paths in [
        (patch, None, ("file",)),
        ("", digest, ("file",)),
        (patch, digest, ("other",)),
    ]:
        with pytest.raises(ValueError):
            _Create(
                repo_path="repo",
                base_sha="7" * 40,
                seed_patch=text,
                seed_patch_sha256=sha,
                allowed_paths=paths,
            )


def test_leg_export() -> None:
    from swarmlab.telemetry.schema import DetailLevel, EventKind, build_event
    from swarmlab.telemetry.scrubber import project_event_for_export

    event = build_event(
        run_id="run-1",
        seq=1,
        tick=1,
        ts_ms=1,
        kind=EventKind.LEG_COMPLETED,
        payload={
            "leg_id": "a",
            "problem_id": "private-problem",
            "attempt_id": "private-parent",
            "handoff": "code",
            "stretch_tier": "bold",
            "promoted": True,
            "metric": 2,
            "replicates": 3,
            "seed_patch": "private",
            "summary": "private",
            "notes": "private",
        },
    )
    for level in DetailLevel:
        payload = project_event_for_export(event, level).payload
        assert payload["metric"] == 2 and payload["promoted"] and payload["replicates"] == 3
        assert payload["handoff"] == "code" and payload["stretch_tier"] == "bold"
        child = event.model_copy(
            update={
                "payload": {
                    **event.payload,
                    "attempt_id": "private-child",
                    "parent_attempt_id": "private-parent",
                    "seed_attempt_id": "private-parent",
                }
            }
        )
        exported = project_event_for_export(child, level).payload
        assert exported["parent_attempt_id"] == payload["attempt_id"] == exported["seed_attempt_id"]
        assert exported["problem_id"] == payload["problem_id"]
        assert "private" not in str(exported)
        assert "private" not in str(payload)


def test_conservative_witnessed_median() -> None:
    assert relay.witnessed_median([9, 1, 3, 6], minimize=True) == 6
    assert relay.witnessed_median([9, 1, 3, 6], minimize=False) == 3
