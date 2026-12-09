import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
)

from .patch_guard import inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest

_SANDBOX_TRUST_RANK: dict[SandboxKind, int] = {
    SandboxKind.LOCAL_PROCESS: 0,
    SandboxKind.DOCKER: 1,
    SandboxKind.OPENSWARM_FIRECRACKER: 2,
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _identity(receipt: VerificationReceipt) -> str:
    # receipt_id is an unkeyed deterministic content hash, not a signature.
    # Replay identity excludes observational wall time, not execution evidence.
    fields = receipt.model_dump(
        mode="json", exclude={"receipt_id", "verified_at", "duration_seconds"}
    )
    return _sha(json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False))


def verify_receipt_integrity(receipt: VerificationReceipt) -> bool:
    return receipt.receipt_id == _identity(receipt)


def _metrics(stdout: str) -> dict[str, float]:
    # The protocol allows one JSON object, not a stream of competing results.
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    obj: object = json.loads(stdout, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected metrics object")
    return {
        k: float(v)
        for k, v in cast(dict[str, object], obj).items()
        if not isinstance(v, bool) and isinstance(v, (float, int)) and math.isfinite(v)
    }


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
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CEILING_DIRECTORIES": str(cwd.parent),
        },
    ).stdout


def verify_attempt(
    problem: ProblemSpec, attempt: Attempt, repo_path: Path, backend: ExecutionBackend
) -> VerificationReceipt:
    command_paths = tuple(
        os.path.normpath(arg.split("=", 1)[-1]) for arg in problem.verifier.command
    )
    guard = inspect_unified_diff(
        attempt.patch_diff,
        problem.allowed_paths,
        problem.frozen_paths,
        verifier_targets=command_paths,
    )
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
                or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", problem.base_sha)
            ):
                raise ValueError("attempt base mismatch")
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "work"
                root.mkdir(mode=0o755)
                # Read committed blobs directly: no archive attributes, checkout
                # filters, symlinks, submodules, or repository metadata in replay.
                if (
                    _git(repo_path, "rev-parse", "--verify", problem.base_sha + "^{commit}").strip()
                    != problem.base_sha.encode()
                ):
                    raise ValueError("expected full commit object ID")
                entries = _git(repo_path, "ls-tree", "-rz", problem.base_sha)
                for entry in entries.split(b"\0")[:-1]:
                    header, name = entry.split(b"\t", 1)
                    mode, kind, oid = header.split()
                    parts = os.fsdecode(name).split("/")
                    if (
                        kind != b"blob"
                        or mode not in (b"100644", b"100755")
                        or any(p.casefold() in ("", ".", "..", ".git") for p in parts)
                    ):
                        raise ValueError("unsupported checkout entry")
                    dest = root.joinpath(*parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(_git(repo_path, "cat-file", "blob", oid.decode("ascii")))
                    dest.chmod(int(mode, 8) & 0o777)
                patch = attempt.patch_diff.encode()
                _git(root, "apply", "--check", "-", data=patch)
                _git(root, "apply", "--whitespace=nowarn", "-", data=patch)
                spec = problem.verifier
                output = backend.run(ExecutionRequest(root, spec.command, spec.timeout_seconds, {}))
            if (
                _SANDBOX_TRUST_RANK[output.sandbox_kind] > _SANDBOX_TRUST_RANK[backend.sandbox_kind]
                or (output.security_acceptance and not backend.security_acceptance)
                or (
                    output.security_acceptance
                    and output.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER
                )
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
        sandbox_kind=output.sandbox_kind if output is not None else backend.sandbox_kind,
        security_acceptance=bool(
            output
            and output.security_acceptance
            and backend.security_acceptance
            and output.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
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
