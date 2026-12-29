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
from swarmlab.contracts.witness_output import hostile_observation
from swarmlab.core.sandbox_witness import Attempt as State
from swarmlab.core.sandbox_witness import attempt_step, run_observation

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


_EVIDENCE = {
    "untested": EvidenceLevel.UNTESTED,
    "limited": EvidenceLevel.LIMITED,
}
_MUTANT_REASONS = {
    "weaker": "ran without the primary run's security acceptance (failing closed)",
    "timeout": "timed out (inconclusive, failing closed)",
    "cut": "output was cut (inconclusive, failing closed)",
    "accepted": "was accepted (exit 0)",
    "inconclusive": "inconclusive",
    "killed": "was killed (inconclusive, failing closed)",
}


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


def _report(
    s: State,
    output: ExecutionOutput,
    problem: ProblemSpec,
    backend: ExecutionBackend,
    command: tuple[str, ...],
) -> State:
    """Report how the primary verifier or a hostile mutant ended.

    A hostile run must carry at least the isolation of the primary verifier run. If the
    primary ran security-accepted inside Firecracker, a mutant that ran anywhere weaker
    proves nothing about the oracle, so it fails closed.
    """
    _check_label(output, backend)
    seen = run_observation(
        returncode=output.returncode, timed_out=output.timed_out, truncated=output.is_truncated
    )
    if s.phase == "mutant" and seen in ("zero", "nonzero"):
        # Preserve the specific cut, timeout and killed observations for diagnostics.
        seen = hostile_observation(
            command,
            output.stdout,
            stderr=output.stderr,
            exit_code=output.returncode,
            timed_out=output.timed_out,
            truncated=output.is_truncated,
            clean=True,
        )
    if (
        s.phase == "primary"
        and problem.problem_id in FP2_IDS
        and output.returncode == 4
        and not output.timed_out
    ):
        seen = "falseAccept"
    # _check_label allows acceptance only for Firecracker.
    return attempt_step(s, seen, "strong" if output.security_acceptance else "weak")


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
) -> str:
    """Apply ``patch``, check the result and return the digest of the applied bytes."""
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
    return hashlib.sha256(patch).hexdigest()


def _check_identity(problem: ProblemSpec, attempt: Attempt) -> None:
    if (
        attempt.problem_id != problem.problem_id
        or attempt.base_sha != problem.base_sha
        or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", problem.base_sha)
    ):
        raise ValueError("attempt base mismatch")


def _checkout(problem: ProblemSpec, repo_path: Path, root: Path) -> None:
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


def _judge(
    problem: ProblemSpec, output: ExecutionOutput, config: AntiVacuityConfig | None
) -> dict[str, float]:
    """Metrics of a primary run that exited 0. Raises if its output cannot support a pass."""
    spec = problem.verifier
    if fp2_invalid_output(problem.problem_id, output.stdout, command=spec.command):
        raise _Vacuous(fp2_rejection_reason(problem.problem_id))
    metrics = {spec.metric_key: 1.0} if spec.parse_mode == "exit_code" else _metrics(output.stdout)
    if metrics.get(spec.metric_key) is None:
        raise ValueError("missing numeric metric")
    if config is not None and config.expected_targets:
        targets_ok, reasons = evaluate_expected_targets(
            config.expected_targets, parse_target_verdicts(output.stdout)
        )
        if not targets_ok:
            raise _Vacuous("; ".join(reasons))
    return metrics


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
    passed, or when a Surface C judge explicitly admits a mutant. Inconclusive
    checks give ERROR. These unsigned receipts never exceed LIMITED, even when
    every configured mutant was proven rejected inside a security-accepted jail.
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
    hostile = anti_vacuity.hostile_commands if anti_vacuity else ()
    # core.sandbox_witness decides each next step, the verdict and the evidence.
    s = attempt_step(State(_sha(attempt.patch_diff)), "begin", str(len(hostile)))
    output: ExecutionOutput | None = None
    metric = None
    mutant_exit: int | None = None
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
        s = attempt_step(s, "scan")
    elif changed:
        s = attempt_step(s, "hostile")
        failure = "protected inline tests"
    elif not guard.ok:
        s = attempt_step(s, "hostile")
        failure = guard.reason
    elif anti_vacuity is not None and static is not None and not static.ok:
        s = attempt_step(s, "policy")
        failure = _vacuous_reason(anti_vacuity, static.diagnostics)
    else:
        s = attempt_step(s, "ok")
    try:
        if s.phase == "bind":
            _check_identity(problem, attempt)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "work"

                def run(command: tuple[str, ...]) -> ExecutionOutput:
                    seconds = problem.verifier.timeout_seconds
                    return backend.run(ExecutionRequest(root, command, seconds, {}))

                while s.phase not in ("judge", "done"):
                    match s.phase:
                        case "bind":
                            _checkout(problem, repo_path, root)
                            s = attempt_step(s, "ok")
                        case "apply":
                            originals = {
                                name: (root / name).read_bytes().decode("utf-8")
                                for name in guard.touched_paths
                                if problem.problem_id in (FP2_INDEX, FP2_CORE, FP2_FAST)
                                and name.endswith(".rs")
                                and (root / name).is_file()
                            }
                            applied = bounded(
                                _apply_checks,
                                root,
                                attempt.patch_diff.encode(),
                                problem.problem_id,
                                guard.touched_paths,
                                originals,
                                anti_vacuity,
                            )
                            s = attempt_step(s, "ok", applied)
                            if s.cause == "mismatch":
                                failure = "replay error: another patch was applied"
                        case "primary":
                            output = run(problem.verifier.command)
                            s = _report(s, output, problem, backend, problem.verifier.command)
                        case _:
                            command = hostile[s.held]
                            mutant = run(command)
                            mutant_exit = mutant.returncode
                            s = _report(s, mutant, problem, backend, command)
        if s.phase == "judge":
            assert output is not None
            passing = _judge(problem, output, anti_vacuity) if s.primary == "zero" else {}
            s = attempt_step(s, "ok")
            if s.verdict == "pass":
                metrics = passing
                metric = metrics[problem.verifier.metric_key]
            elif s.verdict == "error":
                failure = (
                    f"hostile mutant #{s.held} {_MUTANT_REASONS[s.mutant]} (exit {mutant_exit})"
                )
            elif s.verdict == "timeout":
                failure = "verifier timed out"
            elif s.verdict == "fail":
                failure = "verifier exited nonzero" if output.returncode else "verifier output cut"
                metric = 0.0 if problem.verifier.parse_mode == "exit_code" else None
            else:
                assert anti_vacuity is not None
                failure = _vacuous_reason(
                    anti_vacuity,
                    f"hostile mutant #{s.held} {_MUTANT_REASONS[s.mutant]}"
                    if s.refused
                    else "FP2 adversarial false accept",
                )
    except ScanError as exc:
        s = attempt_step(s, "scan" if s.phase == "apply" else "raised")
        failure = str(exc)
    except _Hostile:
        s = attempt_step(s, "hostile")
        failure = "protected inline tests"
    except _Vacuous as exc:
        assert anti_vacuity is not None
        s = attempt_step(s, "policy")
        failure = _vacuous_reason(anti_vacuity, str(exc))
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        OverflowError,
    ) as exc:
        if s.phase != "done":  # else only the temporary folder could not be removed
            s = attempt_step(s, "raised")
        failure = "replay error: " + type(exc).__name__
    verdict = Verdict(s.verdict)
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
        patch_sha256=s.patch,
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric,
        metrics=metrics,
        # Never above the ceiling that the ledger auditor enforces.
        evidence_level=min(
            _EVIDENCE[s.evidence], max_evidence_level(verdict, sandbox_kind, security_acceptance)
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


class Witness:
    verify_attempt = staticmethod(verify_attempt)
    verify = staticmethod(verify_attempt)
