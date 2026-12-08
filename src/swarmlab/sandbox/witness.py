import hashlib
import io
import json
import math
import os
import re
import subprocess
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
)

from .patch_guard import inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _identity(receipt: VerificationReceipt) -> str:
    # Replay identity excludes observational wall time, not execution evidence.
    fields = receipt.model_dump(
        mode="json", exclude={"receipt_id", "verified_at", "duration_seconds"}
    )
    return _sha(json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False))


def verify_receipt_integrity(receipt: VerificationReceipt) -> bool:
    return receipt.receipt_id == _identity(receipt)


def _metrics(stdout: str) -> dict[str, float]:
    for line in reversed(stdout.splitlines()):
        try:
            obj: object = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return {
                k: float(v)
                for k, v in cast(dict[str, object], obj).items()
                if type(v) in (int, float) and isinstance(v, (float, int)) and math.isfinite(v)
            }
    return {}


def _git(cwd: Path, *args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ("git", *args),
        cwd=cwd,
        input=data,
        capture_output=True,
        check=True,
        timeout=60,
        env={
            "PATH": os.defpath,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CEILING_DIRECTORIES": str(cwd.parent),
        },
    ).stdout


def verify_attempt(
    problem: ProblemSpec, attempt: Attempt, repo_path: Path, backend: ExecutionBackend
) -> VerificationReceipt:
    guard = inspect_unified_diff(attempt.patch_diff, problem.allowed_paths, problem.frozen_paths)
    output: ExecutionOutput | None = None
    metric = None
    metrics: dict[str, float] = {}
    failure = None
    if not guard.ok:
        verdict = Verdict.REJECTED_HOSTILE
        failure = guard.reason
    else:
        try:
            if (
                attempt.problem_id != problem.problem_id
                or attempt.base_sha != problem.base_sha
                or not re.fullmatch("[0-9a-f]{7,64}", problem.base_sha)
            ):
                raise ValueError("attempt base mismatch")
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                archive = _git(repo_path, "archive", "--format=tar", problem.base_sha)
                with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
                    for member in tar:
                        if (
                            not (member.isfile() or member.isdir())
                            or ".git" in Path(member.name).parts
                        ):
                            raise ValueError("unsupported checkout entry")
                        tar.extract(member, root, filter="data")
                patch = attempt.patch_diff.encode()
                _git(root, "apply", "--check", "-", data=patch)
                _git(root, "apply", "--whitespace=nowarn", "-", data=patch)
                spec = problem.verifier
                output = backend.run(ExecutionRequest(root, spec.command, spec.timeout_seconds, {}))
            if (
                output.sandbox_kind != backend.sandbox_kind
                or output.security_acceptance != backend.security_acceptance
            ):
                raise ValueError("backend label mismatch")
            if output.timed_out:
                verdict = Verdict.TIMEOUT
                failure = "verifier timed out"
            elif output.returncode:
                verdict = Verdict.FAIL
                failure = "verifier exited nonzero"
                metric = 0.0 if spec.parse_mode == "exit_code" else None
            else:
                metrics = (
                    {spec.metric_key: 1.0}
                    if spec.parse_mode == "exit_code"
                    else _metrics(output.stdout)
                )
                metric = metrics.get(spec.metric_key)
                if metric is None:
                    raise ValueError("missing numeric metric")
                verdict = Verdict.PASS
        except (
            ValueError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            tarfile.TarError,
            OverflowError,
        ) as exc:
            verdict = Verdict.ERROR
            failure = "replay error: " + type(exc).__name__
    receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric,
        metrics=metrics,
        evidence_level=EvidenceLevel.VERIFIED_ORACLE
        if verdict == Verdict.PASS
        else EvidenceLevel.UNTESTED,
        sandbox_kind=backend.sandbox_kind,
        security_acceptance=bool(
            output and output.security_acceptance and backend.security_acceptance
        ),
        allow_unsandboxed_reason=output.allow_unsandboxed_reason
        if output
        else getattr(backend, "allow_unsandboxed_reason", None),
        stdout_sha256=_sha(output.stdout if output else ""),
        stderr_sha256=_sha(output.stderr if output else ""),
        duration_seconds=output.duration_seconds if output else 0,
        environment_digest=output.environment_digest if output else _sha("not executed"),
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=failure,
    )
    return receipt.model_copy(update={"receipt_id": _identity(receipt)})


class Witness:
    verify_attempt = staticmethod(verify_attempt)
