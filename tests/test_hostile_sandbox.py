from datetime import UTC, datetime
from pathlib import Path

import pytest

from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    Verdict,
    VerifierSpec,
)
from swarmlab.sandbox import (
    ExecutionOutput,
    ExecutionRequest,
    LocalProcessBackend,
    inspect_unified_diff,
    verify_attempt,
    verify_receipt_integrity,
)


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "/tmp/pwn",
        "verifier/check.py",
        "Verifier/check.py",
        "other/file",
        "C:/test",
        "src/\0",
        "",
    ],
)
def test_path(path: str, tmp_path: Path) -> None:
    patch = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"
    assert not inspect_unified_diff(patch, ("src", "verifier"), ("verifier/*",)).ok
    assert_rejection(patch, tmp_path)


@pytest.mark.parametrize(
    "meta",
    [
        "new file mode 120000",
        "old mode 120000",
        "new mode 120000",
        "GIT binary patch",
        "Binary files a/src/a and b/src/a differ",
        "rename from ../file",
        "copy to /escape",
        "+++",
    ],
)
def test_metadata(meta: str, tmp_path: Path) -> None:
    assert not inspect_unified_diff("diff --git a/src/a b/src/a\n" + meta + "\n", ("src",), ()).ok
    assert_rejection("diff --git a/src/a b/src/a\n" + meta + "\n", tmp_path)


def test_policy_edges() -> None:
    patch = "--- a/src/a\n+++ b/src/a\n@@ -1 +1 @@\n-a\n+b\n"
    assert not inspect_unified_diff(patch, (), ()).ok
    assert not inspect_unified_diff(patch * 2, ("src",), ()).ok
    # Empty context lines must include the unified diff space marker.
    assert not inspect_unified_diff(patch.replace("-a\n+b", ""), ("src",), ()).ok
    assert inspect_unified_diff(
        "diff --git a/src/a b/src/a\nindex 1200000..abc1234 100644\n" + patch, ("src",), ()
    ).ok
    for bad in ("a/../b", "/src", "./src", "a//b", "a\\b", "a\0", "a\n"):
        assert inspect_unified_diff(patch, ("src", bad), ()).reason == "invalid path pattern"
        assert inspect_unified_diff(patch, ("src",), (bad,)).reason == "invalid path pattern"


def test_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRET_API_KEY", "leaked")
    output = LocalProcessBackend("fixture").run(ExecutionRequest(tmp_path, ("env",), 3, {}))
    assert output.returncode == 0 and "SECRET_API_KEY" not in output.stdout
    with pytest.raises(ValueError):
        LocalProcessBackend()


class RejectOnly(LocalProcessBackend):
    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        raise AssertionError("hostile patch reached verifier")


def assert_rejection(patch: str, tmp_path: Path) -> None:
    problem = ProblemSpec(
        problem_id="test",
        title="test",
        description="test",
        repo_url="fixture",
        base_sha="1" * 40,
        allowed_paths=("src", "verifier"),
        frozen_paths=("verifier/*",),
        verifier=VerifierSpec(
            command=("false",), metric_key="score", direction=MetricDirection.MAXIMIZE
        ),
    )
    attempt = Attempt(
        attempt_id="a" * 64,
        problem_id="test",
        base_sha=problem.base_sha,
        contributor_id="test",
        model=ModelInfo(family="human", model_name="test"),
        hypothesis="test",
        patch_diff=patch,
        created_at=datetime.now(UTC),
    )
    receipt = verify_attempt(problem, attempt, tmp_path, RejectOnly("trusted fixture"))
    assert (
        receipt.verdict == Verdict.REJECTED_HOSTILE
        and receipt.evidence_level == EvidenceLevel.UNTESTED
    )
    assert not verify_receipt_integrity(receipt.model_copy(update={"receipt_id": "0" * 64}))
