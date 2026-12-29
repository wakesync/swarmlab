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

from swarmlab.contracts.fp2 import (
    FP2_CORE,
    FP2_FAST,
    FP2_IDS,
    FP2_INDEX,
    fp2_bound,
    fp2_extract_timing_samples,
    fp2_invalid_output,
    fp2_rejection_reason,
)
from swarmlab.contracts.hashing import compute_receipt_id
from swarmlab.contracts.invariants import max_evidence_level
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
)

from .anti_vacuity import (
    AntiVacuityConfig,
    AntiVacuityReport,
    bound_diagnostic,
    check_static_anti_vacuity,
    check_workspace_anti_vacuity,
    evaluate_expected_targets,
    fast_policy_preserved,
    fp2_rust_policy_preserved,
    inline_tests_changed,
    parse_target_verdicts,
    rust_tests_preserved,
)
from .flashprove_mirror import build_narrow_mirror, fp2_budget
from .openswarm import scrub_credentials
from .patch_guard import OVERSIZED_PATCH, PatchGuardResult, inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest
from .scan import ScanError, ScanRejection, bounded

_SANDBOX_TRUST_RANK: dict[SandboxKind, int] = {
    SandboxKind.LOCAL_PROCESS: 0,
    SandboxKind.DOCKER: 1,
    SandboxKind.OPENSWARM_FIRECRACKER: 2,
}


# SIGKILL, directly or as a shell or docker reports it. Usually the OOM killer.
_KILLED = (-9, 137)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def verify_receipt_integrity(receipt: VerificationReceipt) -> bool:
    # receipt_id is an unkeyed deterministic content hash, not a signature. The
    # one canonical definition lives in Layer 0 so the Witness and
    # LedgerStore(verify_content_ids=True) always agree.
    return receipt.receipt_id == compute_receipt_id(receipt)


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


class _Hostile(ScanRejection):
    pass


class _Vacuous(ScanRejection):
    """Internal signal: an anti-vacuity gate rejected the candidate."""


def _vacuous_reason(config: AntiVacuityConfig, detail: str) -> str:
    return bound_diagnostic(
        "anti-vacuity: " + scrub_credentials(detail), config.max_diagnostic_bytes
    )


def _read_dafny_files(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.suffix.casefold() == ".dfy":
            files[path.relative_to(root).as_posix()] = path.read_text(errors="replace")
    return files


def _check_label(output: ExecutionOutput, backend: ExecutionBackend) -> None:
    if (
        _SANDBOX_TRUST_RANK[output.sandbox_kind] > _SANDBOX_TRUST_RANK[backend.sandbox_kind]
        or (output.security_acceptance and not backend.security_acceptance)
        or (
            output.security_acceptance
            and output.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER
        )
    ):
        raise ValueError("backend label mismatch")


def _run_hostile_mutants(
    root: Path,
    config: AntiVacuityConfig,
    timeout: int,
    backend: ExecutionBackend,
    primary: ExecutionOutput,
) -> str | None:
    """Run Surface C hostile commands; return a rejection detail or None if all held.

    A hostile run must carry at least the isolation of the ``primary`` verifier
    run. If the primary ran security-accepted inside Firecracker, a mutant that
    ran anywhere weaker proves nothing about the oracle, so it fails closed
    instead of letting ``VERIFIED_ORACLE`` be stamped.
    """
    for index, command in enumerate(config.hostile_commands):
        hostile = backend.run(ExecutionRequest(root, command, timeout, {}))
        _check_label(hostile, backend)
        if primary.security_acceptance and (
            not hostile.security_acceptance
            or hostile.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER
        ):
            return (
                f"hostile mutant #{index} ran without the primary run's security "
                "acceptance (failing closed)"
            )
        if hostile.timed_out:
            return f"hostile mutant #{index} timed out (inconclusive, failing closed)"
        # Backends turn a cut exit 0 into 1, so its code says nothing about the mutant.
        if hostile.is_truncated:
            return f"hostile mutant #{index} output was cut (inconclusive, failing closed)"
        if hostile.returncode == 0:
            return f"hostile mutant #{index} was accepted (exit 0)"
        if hostile.returncode in _KILLED:
            return f"hostile mutant #{index} was killed (inconclusive, failing closed)"
    return None


def _static_checks(
    problem: ProblemSpec, patch: str, config: AntiVacuityConfig | None, paths: tuple[str, ...]
) -> tuple[PatchGuardResult, AntiVacuityReport | None, bool]:
    guard = inspect_unified_diff(
        patch, problem.allowed_paths, problem.frozen_paths, verifier_targets=paths
    )
    if guard.reason == OVERSIZED_PATCH:
        return guard, None, False
    static = check_static_anti_vacuity(patch, config) if config else None
    return guard, static, inline_tests_changed(problem.problem_id, patch)


def _apply_checks(
    root: Path,
    patch: bytes,
    problem_id: str,
    paths: tuple[str, ...],
    originals: dict[str, str],
    config: AntiVacuityConfig | None,
) -> None:
    _git(root, "apply", "--check", "-", data=patch)
    _git(root, "apply", "--whitespace=nowarn", "-", data=patch)
    if problem_id in (FP2_INDEX, FP2_CORE, FP2_FAST):
        for name in paths:
            if not name.endswith(".rs"):
                continue
            before = originals.get(name, "")
            path = root / name
            after = path.read_bytes().decode("utf-8") if path.exists() else ""
            policy_ok = fp2_rust_policy_preserved(problem_id, name, before, after)
            if problem_id == FP2_FAST:
                if not fast_policy_preserved(name, before, after):
                    raise _Vacuous("FP2 fast policy violation in post-patch source")
            elif not rust_tests_preserved(before, after) and policy_ok:
                raise _Hostile
            if not policy_ok:
                raise _Vacuous("FP2 Rust policy violation in post-patch source")
    if config is not None:
        workspace = check_workspace_anti_vacuity(_read_dafny_files(root), config)
        if not workspace.ok:
            raise _Vacuous(workspace.diagnostics)


def verify_attempt(
    problem: ProblemSpec,
    attempt: Attempt,
    repo_path: Path,
    backend: ExecutionBackend,
    *,
    anti_vacuity: AntiVacuityConfig | None = None,
) -> VerificationReceipt:
    """Replay ``attempt`` on a clean checkout and emit a content-addressed receipt.

    With ``anti_vacuity`` set, the Witness also rejects the candidate as
    ``REJECTED_VACUOUS`` when Surface B static checks fail on the patch or the
    post-patch Dafny sources, when an expected target is not reported as
    passed, or when any Surface C hostile command exits 0 after the primary
    verifier passed. ``evidence_level`` is always capped by
    :func:`swarmlab.contracts.invariants.max_evidence_level`, and
    ``VERIFIED_ORACLE`` is only stamped when ``anti_vacuity`` ran at least one
    hostile command.
    """
    if problem.problem_id in FP2_IDS:
        from dataclasses import replace

        anti_vacuity = replace(
            anti_vacuity or AntiVacuityConfig(forbid_dafny_cheats=False),
            fp2_problem=problem.problem_id,
        )
    command_paths = tuple(
        os.path.normpath(arg.split("=", 1)[-1]) for arg in problem.verifier.command
    )
    output: ExecutionOutput | None = None
    metric = None
    metrics: dict[str, float] = {}
    failure = None
    try:
        guard, static, changed = bounded(
            _static_checks, problem, attempt.patch_diff, anti_vacuity, command_paths
        )
    except ScanError as exc:
        failure = str(exc)
        guard, static, changed = PatchGuardResult(False, ()), None, False
    if failure:
        verdict = Verdict.ERROR
    elif changed:
        verdict = Verdict.REJECTED_HOSTILE
        failure = "protected inline tests"
    elif not guard.ok:
        verdict = Verdict.REJECTED_HOSTILE
        failure = guard.reason
    elif anti_vacuity is not None and static is not None and not static.ok:
        verdict = Verdict.REJECTED_VACUOUS
        failure = _vacuous_reason(anti_vacuity, static.diagnostics)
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
                if problem.problem_id in FP2_IDS:
                    if not fp2_bound(problem):
                        raise ValueError("unreviewed FP2 pin")
                    manifest = build_narrow_mirror(
                        repo_path,
                        root,
                        base_sha=problem.base_sha,
                        budget=fp2_budget(problem.tags[-2]),
                    )
                    if manifest.tree_sha256 != problem.tags[-1]:
                        raise ValueError("FP2 mirror mismatch")
                else:
                    root.mkdir(mode=0o755)
                    # Read committed blobs directly: no archive attributes, checkout
                    # filters, symlinks, submodules, or repository metadata in replay.
                    if (
                        _git(
                            repo_path, "rev-parse", "--verify", problem.base_sha + "^{commit}"
                        ).strip()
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
                originals = {
                    name: (root / name).read_bytes().decode("utf-8")
                    for name in guard.touched_paths
                    if problem.problem_id in (FP2_INDEX, FP2_CORE, FP2_FAST)
                    and name.endswith(".rs")
                    and (root / name).is_file()
                }
                bounded(
                    _apply_checks,
                    root,
                    attempt.patch_diff.encode(),
                    problem.problem_id,
                    guard.touched_paths,
                    originals,
                    anti_vacuity,
                )
                spec = problem.verifier
                output = backend.run(ExecutionRequest(root, spec.command, spec.timeout_seconds, {}))
                _check_label(output, backend)
                if (
                    anti_vacuity is not None
                    and anti_vacuity.hostile_commands
                    and not output.timed_out
                    and not output.returncode
                    and not output.is_truncated
                ):
                    hostile_reason = _run_hostile_mutants(
                        root, anti_vacuity, spec.timeout_seconds, backend, output
                    )
                else:
                    hostile_reason = None
            if output.timed_out:
                verdict = Verdict.TIMEOUT
                failure = "verifier timed out"
            elif problem.problem_id in FP2_IDS and output.returncode == 4:
                raise _Vacuous("FP2 adversarial false accept")
            elif output.returncode or output.is_truncated:
                verdict = Verdict.FAIL
                failure = "verifier exited nonzero" if output.returncode else "verifier output cut"
                metric = 0.0 if spec.parse_mode == "exit_code" else None
            else:
                if fp2_invalid_output(problem.problem_id, output.stdout, command=spec.command):
                    raise _Vacuous(fp2_rejection_reason(problem.problem_id))
                metrics = (
                    {spec.metric_key: 1.0}
                    if spec.parse_mode == "exit_code"
                    else _metrics(output.stdout)
                )
                metric = metrics.get(spec.metric_key)
                if metric is None:
                    raise ValueError("missing numeric metric")
                if anti_vacuity is not None and anti_vacuity.expected_targets:
                    targets_ok, reasons = evaluate_expected_targets(
                        anti_vacuity.expected_targets, parse_target_verdicts(output.stdout)
                    )
                    if not targets_ok:
                        raise _Vacuous("; ".join(reasons))
                if hostile_reason is not None:
                    raise _Vacuous(hostile_reason)
                verdict = Verdict.PASS
        except ScanError as exc:
            verdict = Verdict.ERROR
            failure = str(exc)
        except _Hostile:
            verdict = Verdict.REJECTED_HOSTILE
            failure = "protected inline tests"
        except _Vacuous as exc:
            assert anti_vacuity is not None
            verdict = Verdict.REJECTED_VACUOUS
            failure = _vacuous_reason(anti_vacuity, str(exc))
            metric = None
            metrics = {}
        except (
            ValueError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            OverflowError,
        ) as exc:
            verdict = Verdict.ERROR
            failure = "replay error: " + type(exc).__name__
            metric = None
            metrics = {}
    sandbox_kind = output.sandbox_kind if output is not None else backend.sandbox_kind
    security_acceptance = bool(
        output
        and output.security_acceptance
        and backend.security_acceptance
        and output.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
    )
    timing_samples_s: tuple[float, ...] | None = None
    warmup_samples_s: tuple[float, ...] | None = None
    if output is not None and verdict is Verdict.PASS and problem.problem_id in FP2_IDS:
        timing_samples_s, warmup_samples_s = fp2_extract_timing_samples(output.stdout)
    receipt = VerificationReceipt(
        patch_sha256=_sha(attempt.patch_diff),
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric,
        metrics=metrics,
        evidence_level=_evidence_level(
            verdict,
            sandbox_kind,
            security_acceptance,
            anti_vacuity_enforced=bool(anti_vacuity and anti_vacuity.hostile_commands),
        ),
        sandbox_kind=sandbox_kind,
        security_acceptance=security_acceptance,
        allow_unsandboxed_reason=output.allow_unsandboxed_reason
        if output
        else getattr(backend, "allow_unsandboxed_reason", None),
        stdout_sha256=_sha(output.stdout if output else ""),
        stderr_sha256=_sha(output.stderr if output else ""),
        duration_seconds=output.duration_seconds if output else 0,
        host_telemetry=output.host_telemetry if output else None,
        environment_digest=output.environment_digest if output else _sha("not executed"),
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=failure,
        timing_samples_s=timing_samples_s,
        warmup_samples_s=warmup_samples_s,
    )
    return receipt.model_copy(update={"receipt_id": compute_receipt_id(receipt)})


def _evidence_level(
    verdict: Verdict,
    sandbox_kind: SandboxKind,
    security_acceptance: bool,
    *,
    anti_vacuity_enforced: bool,
) -> EvidenceLevel:
    """Evidence level the Witness stamps, never above the Layer 0 ceiling.

    :func:`max_evidence_level` is the ceiling the ledger auditor enforces, so a
    Witness receipt always passes the audit. The Witness is stricter still:
    ``VERIFIED_ORACLE`` additionally requires that the anti-vacuity policy ran
    with at least one Surface C hostile mutant. A security-accepted PASS that
    was never challenged by a mutant is capped at ``LIMITED``.
    """
    ceiling = max_evidence_level(verdict, sandbox_kind, security_acceptance)
    if ceiling is EvidenceLevel.VERIFIED_ORACLE and not anti_vacuity_enforced:
        return EvidenceLevel.LIMITED
    return ceiling


class Witness:
    verify_attempt = staticmethod(verify_attempt)
    verify = staticmethod(verify_attempt)
