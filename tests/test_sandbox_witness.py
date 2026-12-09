import subprocess
import sys
import tomllib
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
    ExecutionRequest,
    LocalProcessBackend,
    OpenSwarmBackend,
    Witness,
    build_docker_command,
    render_openswarm_spec,
    verify_attempt,
    verify_receipt_integrity,
)


def test_replay(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(("git", *args), cwd=tmp_path, text=True).strip()

    git("init", "-q")
    (tmp_path / "value").write_text("0\n")
    (tmp_path / "check.py").write_text(
        "import json,pathlib\nassert not pathlib.Path('.git').exists()\nprint(json.dumps({'score':int(pathlib.Path('value').read_text()),'other':3}))\n"
    )
    (tmp_path / ".gitattributes").write_text("value export-ignore\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture")
    sha = git("rev-parse", "HEAD")
    spec = VerifierSpec(
        command=(sys.executable, "check.py"),
        timeout_seconds=3,
        direction=MetricDirection.MAXIMIZE,
        metric_key="score",
    )
    problem = ProblemSpec(
        problem_id="test",
        title="test",
        description="test",
        repo_url="fixture",
        base_sha=sha,
        allowed_paths=("value",),
        verifier=spec,
    )
    attempt = Attempt(
        attempt_id="a" * 64,
        problem_id="test",
        base_sha=sha,
        contributor_id="test",
        model=ModelInfo(family="human", model_name="test"),
        hypothesis="increment",
        patch_diff="--- a/value\n+++ b/value\n@@ -1 +1 @@\n-0\n+1\n",
        created_at=datetime.now(UTC),
    )
    (tmp_path / "value").write_text("99\n")
    backend = LocalProcessBackend("trusted fixture")
    receipt = verify_attempt(problem, attempt, tmp_path, backend)
    assert (
        receipt.verdict == Verdict.PASS
        and receipt.metrics == {"score": 1, "other": 3}
        # Unsandboxed local PASS is capped below the oracle level.
        and receipt.evidence_level == EvidenceLevel.LIMITED
    )
    assert verify_receipt_integrity(receipt) and not verify_receipt_integrity(
        receipt.model_copy(update={"metric_value": 99})
    )
    assert verify_attempt(problem, attempt, tmp_path, backend).receipt_id == receipt.receipt_id
    assert Witness.verify(problem, attempt, tmp_path, backend).receipt_id == receipt.receipt_id
    for script, outcome in [
        ("pass", Verdict.PASS),
        ("raise SystemExit(1)", Verdict.FAIL),
        ("import time;time.sleep(10)", Verdict.TIMEOUT),
    ]:
        updated = spec.model_copy(
            update={
                "command": (sys.executable, "-c", script),
                "timeout_seconds": 1,
                "parse_mode": "exit_code",
            }
        )
        graded = verify_attempt(
            problem.model_copy(update={"verifier": updated}), attempt, tmp_path, backend
        )
        assert graded.verdict == outcome
        expected = EvidenceLevel.LIMITED if outcome is Verdict.PASS else EvidenceLevel.UNTESTED
        assert graded.evidence_level == expected
    wide = problem.model_copy(update={"allowed_paths": ("*",)})
    target = attempt.model_copy(
        update={"patch_diff": attempt.patch_diff.replace("value", "check.py")}
    )
    assert verify_attempt(wide, target, tmp_path, backend).verdict == Verdict.REJECTED_HOSTILE
    spoof = spec.model_copy(
        update={"command": (sys.executable, "-c", """print('{"score":0}');print('{"score":9}')""")}
    )
    assert (
        verify_attempt(
            problem.model_copy(update={"verifier": spoof}), attempt, tmp_path, backend
        ).verdict
        == Verdict.ERROR
    )
    short = {"base_sha": sha[:12]}
    assert (
        verify_attempt(
            problem.model_copy(update=short), attempt.model_copy(update=short), tmp_path, backend
        ).verdict
        == Verdict.ERROR
    )
    broken = attempt.model_copy(update={"patch_diff": attempt.patch_diff.replace("-0", "-9")})
    assert verify_attempt(problem, broken, tmp_path, backend).verdict == Verdict.ERROR
    hostile = attempt.model_copy(
        update={"patch_diff": attempt.patch_diff.replace("value", "../other")}
    )
    assert (
        verify_attempt(problem, hostile, tmp_path / "absent", backend).verdict
        == Verdict.REJECTED_HOSTILE
    )


def test_backends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    req = ExecutionRequest(tmp_path, ("true",), 3, {})
    cmd = build_docker_command(req)
    assert {
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
        "--memory=2g",
        "--memory-swap=2g",
        "--user=65532:65532",
        "--cpus=2",
        "/tmp:rw,noexec,nosuid,size=256m",
    } <= set(cmd)
    assert tomllib.loads(render_openswarm_spec(req))["sandbox"]["kind"] == "firecracker"
    monkeypatch.setenv("PATH", "")
    backend = OpenSwarmBackend()
    assert not backend.is_available()
    with pytest.raises(RuntimeError):
        backend.run(req)
